"""Stage 1 整帧表的相对判定（预登记 unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.0，首版 12:01 UTC、
12:14 UTC 冻结，都在任何 Stage 1 结果之前；docs/segments/STAGE1.md §5.1）。只读评测行，不需要 GPU，不导入 torch。

  python tools/judge_stage1.py --results <正式方法的根> --results <带 dg 的根> --results <-mr1 根> --version full|min --output <目录>

版本（预登记 v1.0 补注，12:23 UTC）：full = 双井、单摆加一个第三场景，A1–A7；min = 只用双井、单摆和 A1–A5（12:20 UTC 暂定的最小版），
推断只覆盖这两个场景。完整版的结果根里也能出最小版的判定（只取那两个场景、五个臂），两份都报（补注 (4)，12:30 UTC 补主次）：
跑了完整版时 full 是主结论，min 那份加 --supplement，输出标“范围受限补充（仅双井、单摆）”；只跑了最小版时 min 就是正式结论，不加标签。

准入和分数口径照 tools/summarize_ladder.py（root_summary 准入的格子；LSCORE 主分数 = 列 direct，LROLL 滚动分数 = 列 rollout；
测试段、单点、16×16、T = 1/2/4/8，分母是同根 identity 的直接距离窗口平均）。本工具按预登记：
- §2.2 重采样：每个场景内取所有臂、种子和 identity 都有的测试轨迹，SeedSequence(20261215).spawn(场景数)，场景按数据集名排序依次取
  子流建 default_rng，抽 2000 组 rng.multinomial(n, 均匀)；同一场景里所有臂、种子、identity、各列、各比较共用这一组计数。
  每次抽样重算窗口平均 → gain_T → 场景分数 → 场景等权的表分数 → 每个种子的 Δ → 种子平均 Δ_b。
- §2.3 判定：前项胜出 ⇔ 每个种子在全测试集上的 Δ > 0，且 p = #{Δ_b ≤ 0}/2000 在本族 Holm（α = 0.05）后通过；落后是镜像
  （每个种子 Δ < 0，#{Δ_b ≥ 0}/2000 Holm 后通过）；其余“分不出”。族 = 两列（A1 对 A5 只有滚动一列）。判定只用单侧界
  （p 和 Holm 阈值比）；双侧 95% 区间只作描述。种子：正式主张要 1703、1704、1705 三个种子（§1）；别的种子组合照算，标“探索性”。
- §3：A1 对 A3、A1 对 A6、A1 对 A5（只 DW，只滚动）判；A7 对 A1 按 dg 预登记（8×8 直接 Δ8 ≥ +2.0 且 16×16 直接 Δ16 ≥ −1.0，读种子平均）；
  其余配对只描述（逐种子、合并、95% 区间）。
- §4：2×2 估计量（σ_L = A1 对 A4，σ_0 = A2 对 A3，λ_LF = A1 对 A2，λ_TF = A4 对 A3，结构主效应、损失主效应、交互，恒等式
  结构主效应 − 损失主效应 = A2 对 A4 每次抽样都核）；功劳归属 v1.0 定为 A（默认），B、C 留作备查（--credit）。
  §4.3：A4 对 A3 单独一族（两列）跑落后检验；某列落后、或 A4 训练发散 = 该列“A4 被拖垮”：判据 A 不用，只出 σ_0 的结论。
  A4 另报：标定记录、训练中各一致性项的梯度占比和损失占比、验证曲线、是否发散（读已有的 report.json / calibration-*.json）。
写法规则 §2.3 (i)(ii)：同向场景数和 DW 在不在里面、|合并 Δ| < 2.0 的标记，照出，不改判定。
§2.5 的另报（换步长、换网格、留出参数段的同抽样区间）没做，见 STAGE1.md §7。
"""
import argparse
import json
import math
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import summarize_ladder as sl  # noqa: E402
import make_stage1_jobs as jobs  # noqa: E402
import summarize_stage1 as ss  # noqa: E402

DRAWS = 2000
SEED = 20261215
ALPHA = .05
TIE = 2.0                                  # 写法规则 (ii)：阶梯的 2 点分辨线
DG_RULE = dict(coarse=2.0, fine=-1.0)      # dg 预登记：Δ8 ≥ +2.0，Δ16 ≥ −1.0
EQUIVALENCE = 2.0                          # 写法 C 的整帧等价界 δ（点）
COLUMNS = dict(direct=(sl.SCORE_METRIC, 16), rollout=(sl.ROLLOUT_METRIC, 16), direct8=(sl.SCORE_METRIC, 8))
FAMILY = ("direct", "rollout")
JUDGED = (("A1", "A3", FAMILY), ("A1", "A6", FAMILY), ("A1", "A5", ("rollout",)))
DESCRIBED = (("A2", "A1"), ("A4", "A3"), ("A1", "A4"), ("A2", "A3"), ("A2", "A4"), ("A7", "A1"))
DW = "double_well"
FIXED = jobs.FIXED_SCENES
FORMAL_SEEDS = tuple(jobs.SEEDS["full"])   # 预登记 §1：正式主张要这三个种子
A4_CONDITION = jobs.ARMS["A4"].condition
NOT_RECORDED = "未记录"
DIVERGED = ("nonfinite", "non-finite", "nan", "inf", "发散", "diverg")


def holm(pvalues, alpha=ALPHA):
    """{名字: p} → {名字: 通过}。从小到大排，第 i 个（从 0 数）和 α/(m − i) 比，第一个不过就停（之后都不过）。"""
    order = sorted(pvalues, key=lambda k: (pvalues[k], k))
    m, out, going = len(order), {}, True
    for i, k in enumerate(order):
        going = going and pvalues[k] <= alpha/(m-i)
        out[k] = going
    return out


def holm_thresholds(pvalues, alpha=ALPHA):
    """{名字: 这一项在 Holm 下比的阈值}（从小到大第 i 个，从 1 数，是 α/(m − i + 1)）。"""
    order = sorted(pvalues, key=lambda k: (pvalues[k], k))
    return {k: alpha/(len(order)-i) for i, k in enumerate(order)}


def diverged(message) -> bool:
    text = str(message or "").lower()
    return any(w in text for w in DIVERGED)


def scene_draws(scenes, sizes, draws=DRAWS, seed=SEED):
    """场景按数据集名排序，依次取 SeedSequence(seed).spawn(场景数) 的子流；每个场景 [draws, n] 的多项计数（float64）。"""
    import numpy as np
    order = sorted(scenes)
    streams = np.random.SeedSequence(seed).spawn(len(order))
    out = {}
    for scene, stream in zip(order, streams):
        n = sizes[scene]
        out[scene] = np.random.default_rng(stream).multinomial(n, np.full(n, 1./n), size=draws).astype(np.float64)
    return out


def trajectory_sums(job, metric, grid, ids):
    """{T: (每条轨迹的距离和, 每条轨迹的窗口数)}，按 ids 的顺序；只用登记的单点、该网格、T ∈ {1, 2, 4, 8} 的窗口。"""
    import numpy as np
    index = {tid: i for i, tid in enumerate(ids)}
    out = {}
    for t in sl.SCORE_TIMES:
        sums, counts = np.zeros(len(ids)), np.zeros(len(ids))
        for k in job["expected_keys"] or ():
            if k[0] == "point" and k[4] == grid and k[3] == t and k[1] in index:
                x = job["rows"][k]["values"].get(metric)
                if not sl._valid_distance(x):
                    raise ValueError(f"{metric} 在窗口 {k} 缺失或不是有限非负数")
                sums[index[k[1]]] += x
                counts[index[k[1]]] += 1
        out[t] = (sums, counts)
    return out


def trajectories(job, grid=16):
    return {k[1] for k in job["expected_keys"] or () if k[0] == "point" and k[4] == grid and k[3] in sl.SCORE_TIMES}


def scores(job, identity, column, ids, weights):
    """weights [1 + draws, n]（第 0 行全 1 = 全测试集）→ 每行的场景分数（点）。分母是 identity 的直接距离（LSCORE、LROLL 同一个）。"""
    import numpy as np
    metric, grid = COLUMNS[column]
    model, ref = trajectory_sums(job, metric, grid, ids), trajectory_sums(identity, sl.SCORE_METRIC, grid, ids)
    gains = []
    for t in sl.SCORE_TIMES:
        if not np.array_equal(model[t][1], ref[t][1]):
            raise ValueError(f"T={t:g} 条件和 identity 的窗口数不同")
        if not ref[t][1].sum():
            raise ValueError(f"T={t:g} 没有登记的 {grid}×{grid} 窗口")
        gains.append(1-(weights@model[t][0])/(weights@ref[t][0]))
    return 100*np.mean(gains, axis=0)


class Data:
    """准入后的格子：cells[(场景, 臂, 种子)] = 评测行，identity[(场景, 根)] = 评测行；
    failed[(场景, 臂, 种子)] = 失败记录（FAILED.json 的 error_type、message）；a4_calibration[场景] = calibrate-addon 的记录。"""
    def __init__(self, cells, identity, problems=None, failed=None, a4_calibration=None):
        self.cells, self.identity, self.problems = cells, identity, list(problems or [])
        self.failed, self.a4_calibration = dict(failed or {}), dict(a4_calibration or {})


def load(roots):
    """用 summarize_stage1 / summarize_ladder 的准入读格子；滚动距离不全的格子只缺滚动列（记进 problems）。"""
    summary = ss.summarize(roots)          # 准入、根的种类、跨根 identity 核对都在这里
    problems = list(summary["problems"])
    by_label = {res["label"]: res for res in summary["results"]}
    cells, identity = {}, {}
    for res in by_label.values():
        kind = ss.root_kind(res["label"])
        if kind is None:
            continue
        for scene, entry in res["scenes"].items():
            ref = entry.get("identity")
            if ref:
                identity[(scene, kind)] = sl.load(ref["folder"])[0]
            for seed, by_c in entry.get("cells", {}).items():
                for c, x in by_c.items():
                    arm = next((a for a in jobs.ARMS.values() if a.root == kind and a.condition == c), None)
                    if arm is not None:
                        j = sl.load(Path(x["folder"]))[0]
                        j["_rollout_ok"] = "rollout_score" in x
                        cells[(scene, arm.name, int(seed))] = j
    roots_by_label = {Path(r).name: Path(r) for r in roots}
    failed = {}
    for m in summary.get("missing", []):
        kind = ss.root_kind(m.get("root", ""))
        arm = next((a for a in jobs.ARMS.values() if a.root == kind and a.condition == m.get("condition")), None)
        if arm is None or not str(m.get("reason", "")).startswith("failed"):
            continue
        base = roots_by_label.get(m["root"], Path(m["root"]))/m["scene"]/f"seed{m['seed']}"
        records = []
        for path in sorted(base.glob(f"{m['condition']}*/**/FAILED.json")):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        failed[(m["scene"], arm.name, int(m["seed"]))] = dict(
            error_type="；".join(str(r.get("error_type")) for r in records if r.get("error_type")) or None,
            message="；".join(str(r.get("message") or r.get("error")) for r in records) or None)
    calib = {}
    method = next((roots_by_label[l] for l in roots_by_label if ss.root_kind(l) == "method"), None)
    if method is not None:
        for path in sorted((method/"calibrate-addon").glob(f"*/**/calibration-{A4_CONDITION}.json")):
            scene = path.relative_to(method/"calibrate-addon").parts[0]
            try:
                calib[scene] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                problems.append(f"{path}：读不了 A4 的标定记录（{error}）")
    return Data(cells, identity, problems, failed, calib), summary


def _find(record, key):
    """在标定记录（嵌套 dict）里找第一个叫 key 的字段；没有就是“未记录”。"""
    if isinstance(record, dict):
        if key in record:
            return record[key]
        for v in record.values():
            got = _find(v, key)
            if got != NOT_RECORDED:
                return got
    return NOT_RECORDED


def a4_training(job) -> dict:
    """A4 另报（§4.3）：从一条 A4 训练的 report.json 读出一致性梯度占比（逐项和两项合起来）、损失占比、过强标记、验证曲线和早停，
    另从 updates/NNNN.json 读两项合起来的梯度比曲线。合梯度比的键（TIERB 加，2026-12-16 定）：
    updates 的 consistency_gradient.share_combined、report.json 的 training_monitors.consistency.median_share_combined，
    share_combined = ‖a_t·g_t + a_s·g_s‖ / ‖g_jepa‖，a = λ·w(s)。读不到写“未记录”，不报错。"""
    report = job.get("report") or {}
    found = [report]
    folder = Path(job.get("folder", "."))
    for path in sorted(folder.rglob("report.json")) if folder.is_dir() else ():
        try:
            found.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    train = next((r for r in found if r.get("training_monitors") or r.get("consistency_monitor")), {})
    tm, cm = train.get("training_monitors") or {}, train.get("consistency_monitor") or {}
    consistency = tm.get("consistency") or {}
    vals = train.get("validations") or []
    curve = [dict(step=v.get("step"), value=v.get("value", v.get("future_error"))) for v in vals if isinstance(v, dict)]
    combined = []
    for path in sorted(folder.rglob("updates/*.json")) if folder.is_dir() else ():
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        x = (row.get("consistency_gradient") or {}).get("share_combined")
        if x is not None:
            combined.append(dict(step=row.get("completed_updates"), share_combined=x))
    return dict(gradient_share_median=consistency.get("median_share", cm.get("median_share")),
                combined_share_median=consistency.get("median_share_combined", NOT_RECORDED),
                combined_share_curve=combined or NOT_RECORDED,
                loss_share_median=consistency.get("median_loss_share"), too_strong=consistency.get("too_strong"),
                consistency_active=cm.get("active"), validation_curve=curve or None,
                best_step=(train.get("best") or {}).get("step"), early_stopping=train.get("early_stopping"),
                completed_updates=train.get("completed_updates"))


def _base(scene):
    return scene.partition("~")[0]


def _writing(e, credit, a1_a3):
    """预登记 §4.3 的写法（只对写法 A）；探索性的加前缀。"""
    c = e["contrasts"]
    won = {k: c[k].get("verdict") == "胜出" for k in c}
    if e["a4_dragged"]:
        text = (f"A4 在这一列被一致性正则拖差（{e['a4_dragged_reason']}）：判据 A 不用来支持结构优势，σ_L 不作证据；"
                f"只写 σ_0：不加损失时 LF {'胜' if won['sigma_0'] else '不胜'}")
    elif credit != "A":
        text = f"写法 {credit}（备查，v1.0 定的是 A）：" + ("归结构" if e.get("credit", {}).get("structure_credited") else "不归结构")
    elif "credit" not in e:
        text = "2×2 不全，不出功劳归属：" + e.get("reason", "")
    elif e["credit"]["sign_rule"] and e["credit"]["holm"]:
        text = ("这一项上 LF 的优势在有、无一致性损失时都存在，不能只用一致性损失解释；"
                + ("结构有独立优势，一致性损失也有贡献" if won["lambda_LF"] else "结构有独立优势；不能据此说损失的贡献为零"))
    elif won["sigma_L"] and not won["sigma_0"]:
        text = "优势要 LF 和一致性损失一起才出现（交互），不单归结构"
    elif won["sigma_0"] and not won["sigma_L"]:
        text = "不加损失时 LF 胜，但给 TF 加上一致性损失后追平：结构的好处可以被损失替代，不归结构"
    else:
        text = "这一项没有能归给结构的优势"
    if a1_a3.get("verdict") != "胜出":
        text += "；A1 对 A3 这一列没有胜出：照报，论文不写这一项的优势"
    formal = e.get("credit", {}).get("formal", all(c[k].get("formal", True) for k in c))
    return text if formal else "探索性（不是正式的三个种子）：" + text


def restrict(data, version):
    """按版本取格子：min 只留双井、单摆和 A1–A5；full 全留（第三场景在 delta 里核）。"""
    if version == "full":
        return data
    arms = set(jobs.VERSION_ARMS[version])
    keep = lambda s: _base(s) in FIXED     # noqa: E731
    return Data({k: v for k, v in data.cells.items() if keep(k[0]) and k[1] in arms},
                {k: v for k, v in data.identity.items() if keep(k[0])}, data.problems,
                {k: v for k, v in data.failed.items() if keep(k[0]) and k[1] in arms},
                {k: v for k, v in data.a4_calibration.items() if keep(k)})


SUPPLEMENT = ("范围受限补充（仅双井、单摆）：完整版的三场景判定是主结论；三场景那份没过时，不能拿这份两场景的写不加限定的主张；"
              "两份不一致时都如实写（预登记 v1.0 补注 (4)）")


def judge(data, credit="A", draws=DRAWS, seed=SEED, version="full", supplement=False):
    import numpy as np
    if version not in jobs.VERSION_ARMS:
        raise ValueError(f"版本只能是 {tuple(jobs.VERSION_ARMS)}")
    if supplement and version != "min":
        raise ValueError("只有最小版那份能标为完整版的补充")
    data = restrict(data, version)
    problems = data.problems
    scenes = sorted({s for s, _ in data.identity} | {s for s, _, _ in data.cells})
    # §2.2：每个场景取所有臂、种子和 identity 都有的轨迹（16×16 和 8×8 都要有）
    ids, sizes = {}, {}
    for scene in scenes:
        members = [j for (s, _, _), j in data.cells.items() if s == scene]+[j for (s, _), j in data.identity.items() if s == scene]
        sets = [trajectories(j, g) for j in members for g in (16, 8)]
        common = set.intersection(*sets) if sets else set()
        if any(x != common for x in sets):
            problems.append(f"{scene}：各臂、种子、identity 的测试轨迹不完全相同，只用共同的 {len(common)} 条")
        ids[scene], sizes[scene] = sorted(common), len(common)
    counts = scene_draws([s for s in scenes if sizes[s]], sizes, draws, seed)
    weights = {s: np.vstack([np.ones((1, sizes[s])), counts[s]]) for s in counts}
    table = {}       # (臂, 种子, 场景, 列) → [1 + draws]
    for (scene, arm, sd), j in sorted(data.cells.items()):
        if scene not in weights:
            continue
        ref = data.identity.get((scene, jobs.ARMS[arm].root))
        if ref is None:
            problems.append(f"{scene}/seed{sd}/{arm}：{jobs.ARMS[arm].root} 根这个场景没有准入的 identity，不出分数")
            continue
        for column in COLUMNS:
            if column == "rollout" and not j.get("_rollout_ok", True):
                continue
            try:
                table[(arm, sd, scene, column)] = scores(j, ref, column, ids[scene], weights[scene])
            except ValueError as error:
                problems.append(f"{scene}/seed{sd}/{arm} 列 {column} 不出：{error}")

    comparable = {}

    def failure(scene, arm, sd):
        f = data.failed.get((scene, arm, sd))
        if not f:
            return ""
        return "（训练发散）" if diverged(f.get("message")) or diverged(f.get("error_type")) else f"（失败：{f.get('error_type') or '原因没写'}）"

    def designed(arm):
        a = jobs.ARMS[arm]
        return [s for s in scenes if a.scenes is None or _base(s) in a.scenes]

    def delta(a, b, column, only=None):
        """表分数差：全测试集逐种子 Δ、每次抽样的种子平均 Δ_b、逐场景（种子平均）Δ；缺东西返回 (None, 原因)。"""
        shared = [s for s in designed(a) if s in designed(b) and (only is None or _base(s) == only)]
        if not shared:
            return None, "没有两臂都设计在内的场景"
        if a not in jobs.VERSION_ARMS[version] or b not in jobs.VERSION_ARMS[version]:
            return None, f"{version} 版不含 {a if a not in jobs.VERSION_ARMS[version] else b}（预登记 §3：没跑的比较不出，不用别的顶替）"
        bases = {_base(s) for s in shared}
        both = jobs.ARMS[a].scenes is None and jobs.ARMS[b].scenes is None
        want = ({only} if only else set(FIXED) if both
                else set(jobs.ARMS[a].scenes or jobs.ARMS[b].scenes) & set(jobs.ARMS[b].scenes or jobs.ARMS[a].scenes))
        third = bases & set(jobs.THIRD_SCENES)
        thirds = 1 if version == "full" else 0
        if not want <= bases or (not only and both and len(third) != thirds) or len(bases) != len(shared):
            return None, (f"场景不全或重复：有 {sorted(shared)}，{version} 版的表分数要 {sorted(want)}"
                          + ("加一个第三场景（三个场景等权）" if version == "full" else "（最小版两个场景等权）"))
        seeds_a = {sd for (x, sd, s, c) in table if x == a and c == column and s in shared}
        seeds_b = {sd for (x, sd, s, c) in table if x == b and c == column and s in shared}
        seeds = sorted(seeds_a | seeds_b)
        gone = [f"{x}/seed{sd}/{s}" + failure(s, x, sd) for x in (a, b) for sd in seeds for s in shared if (x, sd, s, column) not in table]
        if not seeds or gone:
            return None, f"缺分数：{'、'.join(gone) or '没有种子'}（先补跑；补不上这一对不出判定）"
        ka, kb = jobs.ARMS[a].root, jobs.ARMS[b].root
        if ka != kb:
            for s in shared:
                if sl.identity_agree(data.identity[(s, ka)], data.identity[(s, kb)]):
                    return None, f"{s}：两根的 identity 主分数窗口不相等"
        allowed = () if ka == kb else tuple(sorted(set(ss.ROOT_KEYS[ka]) | set(ss.ROOT_KEYS[kb])))
        for s in shared:          # 训练可比（同 summarize_stage1：split_pair_problems，不核初值）
            for sd in seeds:
                key = (a, b, s, sd)
                if key not in comparable:
                    comparable[key] = sl.split_pair_problems(data.cells[(s, a, sd)], data.cells[(s, b, sd)],
                                                             allowed_variant_keys=allowed, check_init=False)
                if comparable[key]:
                    return None, f"{s}/seed{sd} 训练不可比：{'；'.join(comparable[key])}"
        per = np.array([np.mean([table[(a, sd, s, column)]-table[(b, sd, s, column)] for s in shared], axis=0) for sd in seeds])
        by_scene = {s: np.mean([table[(a, sd, s, column)]-table[(b, sd, s, column)] for sd in seeds], axis=0) for s in shared}
        return dict(seeds=seeds, scenes=shared, per_seed=per[:, 0], draws=per[:, 1:].mean(axis=0), by_scene=by_scene), None

    def describe(d):
        lo, hi = np.quantile(d["draws"], [.025, .975])
        out = dict(seeds=d["seeds"], scenes=d["scenes"], per_seed=[float(x) for x in d["per_seed"]],
                   merged=float(d["per_seed"].mean()), ci95=[float(lo), float(hi)],
                   p_ahead=float(np.mean(d["draws"] <= 0)), p_behind=float(np.mean(d["draws"] >= 0)))
        out["by_scene"] = {s: dict(delta=float(v[0]), ci95=[float(x) for x in np.quantile(v[1:], [.025, .975])])
                           for s, v in d["by_scene"].items()}
        return out

    def verdicts(a, b, columns, only=None):
        got, rows = {}, {}
        for column in columns:
            d, why = delta(a, b, column, only)
            if d is None:
                rows[column] = dict(verdict="不出", reason=why)
            else:
                got[column], rows[column] = d, describe(d)
        ahead = holm({c: rows[c]["p_ahead"] for c in got}) if got else {}
        behind = holm({c: rows[c]["p_behind"] for c in got}) if got else {}
        th_ahead = holm_thresholds({c: rows[c]["p_ahead"] for c in got}) if got else {}
        th_behind = holm_thresholds({c: rows[c]["p_behind"] for c in got}) if got else {}
        for column, d in got.items():
            r = rows[column]
            if all(x > 0 for x in d["per_seed"]) and ahead[column]:
                r["verdict"] = "胜出"
            elif all(x < 0 for x in d["per_seed"]) and behind[column]:
                r["verdict"] = "落后"
            else:
                r["verdict"] = "分不出"
            r["holm_threshold"] = dict(ahead=th_ahead[column], behind=th_behind[column])
            r["decision_bound"] = "单侧：p 和 Holm 阈值比；ci95 只作描述"
            r["formal"] = tuple(d["seeds"]) == FORMAL_SEEDS
            if not r["formal"]:
                r["label"] = f"{len(d['seeds'])} 个种子，探索性（正式主张要种子 {'、'.join(map(str, FORMAL_SEEDS))}）"
            sign = 1 if r["verdict"] == "胜出" else -1 if r["verdict"] == "落后" else None
            if sign is not None:      # 写法规则 (i)(ii)
                same = [s for s, v in r["by_scene"].items() if sign*v["delta"] > 0]
                r["same_direction_scenes"] = f"{len(same)}/{len(r['by_scene'])}"
                r["dw_same_direction"] = any(_base(s) == DW for s in same)
                r["driven_by_one_scene"] = len(same) == 1
            r["below_ladder_resolution"] = abs(r["merged"]) < TIE
        return rows

    judged = {f"{a} − {b}": verdicts(a, b, cols, DW if b == "A5" else None) for a, b, cols in JUDGED}
    described = {}
    for a, b in DESCRIBED:
        for column in FAMILY:
            d, why = delta(a, b, column)
            described.setdefault(f"{a} − {b}", {})[column] = describe(d) if d else dict(reason=why)

    # A7 对 A1：dg 预登记（种子平均，不做检验）
    dg = {}
    for name, column, line in (("delta8", "direct8", DG_RULE["coarse"]), ("delta16", "direct", DG_RULE["fine"])):
        d, why = delta("A7", "A1", column)
        dg[name] = dict(describe(d), threshold=line, meets=bool(d["per_seed"].mean() >= line)) if d else dict(reason=why)
    dg["formal"] = all(tuple(dg[k].get("seeds", ())) == FORMAL_SEEDS for k in ("delta8", "delta16"))
    dg["passes"] = all(dg[k].get("meets") for k in ("delta8", "delta16")) if all("meets" in dg[k] for k in ("delta8", "delta16")) else None

    # §4：2×2。四个对比各按 2.3 单独判（族 = 两列）；A4 对 A3 的落后检验就是 §4.3“A4 被拖垮”的预定义
    contrasts = {name: verdicts(x, y, FAMILY) for name, (x, y) in dict(
        sigma_L=("A1", "A4"), sigma_0=("A2", "A3"), lambda_LF=("A1", "A2"), lambda_TF=("A4", "A3")).items()}
    a4_failed = {k: v for k, v in data.failed.items() if k[1] == "A4"}
    a4_diverged = sorted(f"{s}/seed{sd}" for (s, _, sd), v in a4_failed.items()
                         if diverged(v.get("message")) or diverged(v.get("error_type")))
    two = {}
    for column in FAMILY:
        why = []
        if contrasts["lambda_TF"][column].get("verdict") == "落后":
            why.append("A4 对 A3 判落后（λ_TF 显著为负）")
        if a4_diverged:
            why.append(f"A4 训练发散（{'、'.join(a4_diverged)}）")
        two[column] = dict(contrasts={k: v[column] for k, v in contrasts.items()}, a4_dragged=bool(why), a4_dragged_reason="；".join(why) or None)
        parts = {name: delta(a, b, column) for name, (a, b) in dict(sigma_L=("A1", "A4"), sigma_0=("A2", "A3"), lambda_LF=("A1", "A2"),
                                                                       lambda_TF=("A4", "A3"), A2_vs_A4=("A2", "A4")).items()}
        missing = {k: why for k, (d, why) in parts.items() if d is None}
        if missing:
            two[column]["reason"] = "；".join(f"{k}：{v}" for k, v in missing.items())
            continue
        d = {k: v[0] for k, v in parts.items()}
        if not all(d[k]["seeds"] == d["sigma_L"]["seeds"] for k in d):
            two[column]["reason"] = "四个臂的种子不一致"
            continue
        full = {k: np.concatenate([[v["per_seed"].mean()], v["draws"]]) for k, v in d.items()}
        structure, loss = (full["sigma_L"]+full["sigma_0"])/2, (full["lambda_LF"]+full["lambda_TF"])/2
        if not np.allclose(structure-loss, full["A2_vs_A4"], rtol=0, atol=1e-9):
            raise AssertionError("2×2 恒等式 结构主效应 − 损失主效应 = A2 对 A4 不成立")
        if not np.allclose(full["lambda_LF"]-full["lambda_TF"], full["sigma_L"]-full["sigma_0"], rtol=0, atol=1e-9):
            raise AssertionError("2×2 恒等式 λ_LF − λ_TF = σ_L − σ_0 不成立")
        est = {k: describe(v) for k, v in d.items()}
        for name, v in (("structure", structure), ("loss", loss), ("interaction", full["lambda_LF"]-full["lambda_TF"])):
            lo, hi = np.quantile(v[1:], [.025, .975])
            est[name] = dict(merged=float(v[0]), ci95=[float(lo), float(hi)])
        two[column].update(estimates=est, note="σ_L 不是纯结构效应；λ_LF、λ_TF 是两种不同正则各自的效果；主效应和交互只作描述（预登记 §4.1）",
                           _d=d)
    credit_rows = {}
    pvals = {}
    for column, entry in two.items():
        if "_d" not in entry:
            continue
        d = entry.pop("_d")
        p = lambda v: float(np.mean(v["draws"] <= 0))     # noqa: E731
        if credit == "A":
            sign = all(x > 0 for x in d["sigma_L"]["per_seed"]) and all(x > 0 for x in d["sigma_0"]["per_seed"])
            pvals[column] = max(p(d["sigma_L"]), p(d["sigma_0"]))
        elif credit == "B":
            sign = all(x > 0 for x in d["sigma_L"]["per_seed"]) and all(x > 0 for x in d["A2_vs_A4"]["per_seed"])
            pvals[column] = max(p(d["sigma_L"]), p(d["A2_vs_A4"]))
        else:
            lam = d["lambda_LF"]["draws"]
            lo, hi = np.quantile(lam, [.05, .95])
            p_eq = max(float(np.mean(lam <= -EQUIVALENCE)), float(np.mean(lam >= EQUIVALENCE)))
            sign = all(x > 0 for x in d["sigma_L"]["per_seed"]) and -EQUIVALENCE < lo and hi < EQUIVALENCE
            pvals[column] = max(p(d["sigma_L"]), p_eq)
            entry["equivalence"] = dict(delta=EQUIVALENCE, ci90=[float(lo), float(hi)], p_eq=p_eq)
        credit_rows[column] = (sign, tuple(d["sigma_L"]["seeds"]) == FORMAL_SEEDS)
    passed = holm(pvals) if pvals else {}          # 族 = 两列（被拖垮的列也留在族里，只是不用）
    thresholds = holm_thresholds(pvals) if pvals else {}
    for column in pvals:
        e = two[column]
        sign, formal = credit_rows[column]
        ok = sign and passed[column]
        e["credit"] = dict(rule=credit, p=pvals[column], holm_threshold=thresholds[column], sign_rule=sign, holm=passed[column],
                           formal=formal, used=not e["a4_dragged"],
                           structure_credited=bool(ok and formal and not e["a4_dragged"]))
        if not formal:
            e["credit"]["label"] = "种子不是正式的三个，探索性"
    for column, e in two.items():
        e["writing"] = _writing(e, credit, judged["A1 − A3"].get(column, {}))
    a4 = dict(calibration=data.a4_calibration or None,
              training={f"{s}/seed{sd}": a4_training(j) for (s, arm, sd), j in sorted(data.cells.items()) if arm == "A4"},
              failed={f"{s}/seed{sd}": dict(v, diverged=diverged(v.get("message")) or diverged(v.get("error_type")))
                      for (s, _, sd), v in sorted(a4_failed.items())},
              lambda_TF={column: contrasts["lambda_TF"][column] for column in FAMILY},
              calibration_combined_share={s: _find(c, "share_combined") for s, c in sorted(data.a4_calibration.items())} or NOT_RECORDED,
              combined_definition="share_combined = ‖a_t·g_t + a_s·g_s‖ / ‖g_jepa‖，a = λ·w(s)，和逐项 share 同一次求导、同一批、同一套参数")
    return dict(stage="stage1-judgement", prereg="unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md",
                prereg_version="v1.0（含 12:23、12:30 UTC 补注）", version=version,
                role="supplement" if supplement else "primary", role_label=SUPPLEMENT if supplement else None,
                coverage=("双井、单摆两个场景（最小版）；推断不外推到碰撞、接触等非光滑动力学" if version == "min"
                          else "双井、单摆和一个第三场景（完整版）"), draws=draws, seed=seed, alpha=ALPHA, credit_rule=credit, formal_seeds=list(FORMAL_SEEDS),
                decision_bound="判定只用单侧界（p 和 Holm 阈值比）；双侧 95% 区间（2.5、97.5 分位）只作描述",
                trajectories=sizes, judged=judged, described=described, dg=dg, two_by_two=two, a4_report=a4, problems=problems)


def markdown(out) -> str:
    f = sl._f
    lines = ["# Stage 1 整帧表相对判定", "", f"预登记 `{out['prereg']}`（{out['prereg_version']}）；抽样 {out['draws']} 次，种子 {out['seed']}；"
             f"功劳归属写法 {out['credit_rule']}；正式主张要种子 {'、'.join(map(str, out['formal_seeds']))}。", "",
             f"版本 {out['version']}：{out['coverage']}。", "",
             *([f"**{out['role_label']}**", ""] if out["role"] == "supplement" else []),
             f"{out['decision_bound']}。", "",
             "| 比较 | 列 | 判定 | 逐种子 Δ | 合并 Δ | 95% 区间（描述） | p（领先） | p（落后） | Holm 阈值 | 同向场景 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, rows in out["judged"].items():
        for column, r in rows.items():
            if "merged" not in r:
                lines.append(f"| {name} | {column} | {r['verdict']}（{r['reason']}） | | | | | | | |")
                continue
            tag = "".join(x for x in ("（< 2 点）" if r["below_ladder_resolution"] else "", f"（{r['label']}）" if r.get("label") else ""))
            lines.append(f"| {name} | {column} | {r['verdict']}{tag} | "
                         f"{', '.join(f(x) for x in r['per_seed'])} | {f(r['merged'])} | [{f(r['ci95'][0])}, {f(r['ci95'][1])}] | "
                         f"{r['p_ahead']:.4f} | {r['p_behind']:.4f} | {r['holm_threshold']['ahead']:.4f} / {r['holm_threshold']['behind']:.4f} | "
                         f"{r.get('same_direction_scenes', '')} |")
    lines += ["", "## dg（A7 − A1，dg 预登记，读种子平均）", ""]
    for k in ("delta8", "delta16"):
        r = out["dg"][k]
        lines.append(f"- {k}：" + (f"{f(r['merged'])}（线 {r['threshold']:+g}，{'过' if r['meets'] else '不过'}）" if "merged" in r else r["reason"]))
    lines += ["", "## 2×2", ""]
    for column, e in out["two_by_two"].items():
        lines.append(f"- {column} 写法：{e['writing']}")
        for k, r in e["contrasts"].items():
            lines.append(f"  - {k}：{r.get('verdict')}" + (f"（{r['reason']}）" if r.get("reason") else f"，合并 {f(r['merged'])}"))
        if "estimates" not in e:
            lines.append(f"  - 估计量不出：{e['reason']}")
            continue
        est = e["estimates"]
        lines.append(f"- {column}：" + "；".join(f"{k} {f(v['merged'])} [{f(v['ci95'][0])}, {f(v['ci95'][1])}]" for k, v in est.items()))
        if "credit" in e:
            c = e["credit"]
            lines.append(f"  - 功劳归属（写法 {c['rule']}）：{'归结构' if c['structure_credited'] else '不归结构'}（同号 {c['sign_rule']}，"
                         f"p {c['p']:.4f}，Holm 阈值 {c['holm_threshold']:.4f}，过 {c['holm']}，正式种子 {c['formal']}，A4 被拖垮 {e['a4_dragged']}）")
    a4 = out["a4_report"]
    lines += ["", "## A4 另报（§4.3）", "", f"- 标定记录：{'有 ' + str(len(a4['calibration'])) + ' 个场景' if a4['calibration'] else '没找到'}",
              f"- 失败 / 发散：{json.dumps(a4['failed'], ensure_ascii=False) if a4['failed'] else '无'}",
              f"- 标定时两项合起来的梯度比：{a4['calibration_combined_share']}", f"- 定义：{a4['combined_definition']}"]
    for k, t in a4["training"].items():
        lines.append(f"- {k}：逐项梯度占比中位数 {t['gradient_share_median']}，合起来 {t['combined_share_median']}，"
                     f"损失占比中位数 {t['loss_share_median']}，过强 {t['too_strong']}，"
                     f"最好验证点第 {t['best_step']} 步，完成 {t['completed_updates']} 步")
    lines += ["", "## 只描述", ""]
    for name, rows in out["described"].items():
        for column, r in rows.items():
            lines.append(f"- {name} {column}：" + (f"{f(r['merged'])} [{f(r['ci95'][0])}, {f(r['ci95'][1])}]，逐种子 {', '.join(f(x) for x in r['per_seed'])}"
                                                  if "merged" in r else r["reason"]))
    if out["problems"]:
        lines += ["", "## 问题", ""] + [f"- {x}" for x in out["problems"]]
    return "\n".join(lines)+"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--version", choices=tuple(jobs.VERSION_ARMS), required=True, help="full 或 min（预登记 v1.0 补注）")
    p.add_argument("--supplement", action="store_true",
                   help="跑了完整版时给最小版那份加：输出标“范围受限补充（仅双井、单摆）”，完整版那份是主结论（补注 (4)）")
    p.add_argument("--credit", choices=("A", "B", "C"), default="A", help="功劳归属写法（预登记 v1.0 定为 A；B、C 备查）")
    a = p.parse_args(argv)
    if len(set(map(str, a.results))) != len(a.results):
        p.error("--results 有重复")
    data, _ = load(a.results)
    if a.supplement and a.version != "min":
        p.error("--supplement 只给 --version min")
    out = judge(data, a.credit, version=a.version, supplement=a.supplement)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/"stage1_judgement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.output/"STAGE1_JUDGEMENT.md").write_text(markdown(out), encoding="utf-8")
    print(f"stage 1 judgement: {len(out['problems'])} problems -> {a.output/'STAGE1_JUDGEMENT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

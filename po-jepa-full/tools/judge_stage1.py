"""Stage 1 整帧表的相对判定（预登记 unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md：v1.0 首版 12:01 UTC、
12:14 UTC 冻结；v1.1 新增 §8，15:26 UTC 冻结；都在任何 Stage 1 结果之前；docs/segments/STAGE1.md §5.1）。
只读评测行和动作检查报告，不需要 GPU，不导入 torch。

  python tools/judge_stage1.py --results <正式方法的根> --results <带 dg 的根> --results <-mr1 根> --version full|min \
      --r-col <…/stage1-s<档>-collapse-<版本>/r_col.json> --output <目录>

版本（预登记 v1.0 补注，12:23 UTC）：full = 双井、单摆加一个第三场景，A1–A7；min = 只用双井、单摆和 A1–A5，加只在双井上的 A6（12:20 UTC 暂定的最小版，15:13 UTC 加 A6），
加只在双井上跑的 A6（Jerry 12-16 15:13 UTC 定；v1.1 §8.4：最小版放开 A1 对 A6，只在双井一个场景上判，句子带“在双井上”），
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
  A4 训练发散只认塌缩表目录里的 diverged.json（--r-col 旁边；预登记 v1.2 补注五第 27 条：发散 = ValueError、报错含 finite、
  失败前至少成功更新过一步，由动作检查工具机械判定），这份分析用到的 A4 运行里任一场景、任一种子都算；原始版只看原始三个
  种子，替补运行的发散不进原始版（补注四 (21)、补注五 (26) 16:59 UTC 更正）。
  不再按失败信息里的字样猜。提前检查停止（ConsistencyTooWeak，stopped_early.json）不算 A4 训练发散。没给 --r-col 时认不出，
  有失败的 A4 运行就在 problems 里说明。
  A4 另报：标定记录、训练中各一致性项的梯度占比和损失占比、验证曲线、是否发散（读已有的 report.json / calibration-*.json）。
写法规则 §2.3 (i)(ii)：同向场景数和 DW 在不在里面、|合并 Δ| < 2.0 的标记，照出，不改判定。
v1.1 §8.2（动作通路塌缩）。塌缩标记读 --r-col：tools/collapse_stage1.py 写的 r_col.json（{场景: {臂: {种子: r_col}}}，
r_col = 验证段总体 relative_shift:swap），和考卷相对判分（PEXAM6）读的是同一个文件。r_col 是有限数且小于 0.01 记塌缩，有限数且
不小于 0.01 记未塌缩，缺失或不是有限数记“未知”（补注二 (6)：既不算塌缩也不算未塌缩，要补算）。
- §2–§4 的判定一字不改，始终用原始三个种子（主分析）。下面几样都是加出来的，放在输出的 collapse 里：
- 8.2.2 标注：和有塌缩运行的臂做的比较，写明“[臂] 在 [场景] 的 k / n 条运行动作通路塌缩”。
- 8.2.2 敏感性表：这样的比较另算一遍“去掉塌缩种子”的版本：去掉塌缩运行所在的种子位（两臂这个种子位在所有场景的运行一起去掉；
  2×2 的估计量和功劳归属按四个臂一起去），同一组抽样；剩两个种子标“两个种子，探索性”，剩一个或不剩不判，只列数值。
- 8.2.4 未塌缩条件版：每个（对照臂，场景）按 1703…1707 的顺序取最先未塌缩的三条，按种子编号从小到大排成第 1、2、3 位，
  依次和我方臂的 1703、1704、1705 配对（按位，不同场景同一位的种子可以不同）；我方臂用原始三条。凑不满三条的比较不出。
  一律标“验证集筛选的未塌缩种子条件分析”，不顶替原始版。
- 8.2.3 前提（整帧这一半管两处）：A5 闸门的肯定结论要 A5 在双井的原始运行全部未塌缩，有塌缩时要原始版和条件版两份都按
  同一规则成立，否则写“没能排除（A5 有塌缩运行）”；功劳归属那句“不能只用一致性损失解释”同样要求 A3、A4。
- 补注二（15:55 UTC）的读法：标注和敏感性表按“进入这一项比较的运行”数塌缩（只在双井上做的比较不看别的场景）；这项比较里有
  “未知”的运行时敏感性表不做；对照的原始运行有“未知”或凑不满三条时不出条件版；句子都要三条运行齐全，两个种子只报数、不写句子。
- 塌缩检查不全（有运行是“未知”，或没给 --r-col）时照算，但输出标明不能用于正式报告（8.2.1：不许跳过任何一条运行）。
§2.5 的另报（换步长、换网格、留出参数段的同抽样区间）没做，见 STAGE1.md §7。
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import summarize_ladder as sl  # noqa: E402
import make_stage1_jobs as jobs  # noqa: E402
import summarize_stage1 as ss  # noqa: E402
import collapse_stage1 as cs  # noqa: E402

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
# 条件版按位配对时两边种子可以不同：预登记里只许这两项不同（种子同时平移模型初值和训练查询序列；验证、测试窗口固定不变）
CROSS_SEED_KEYS = ("model_seed", "query_sequence_sha256")
CONDITIONAL_LABEL = "验证集筛选的未塌缩种子条件分析"
TWO_BY_TWO = ("A1", "A2", "A3", "A4")
CONTRASTS = dict(sigma_L=("A1", "A4"), sigma_0=("A2", "A3"), lambda_LF=("A1", "A2"), lambda_TF=("A4", "A3"))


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


def lost_status(marks, scene, arm, seed):
    """塌缩表给这条运行记的“没有选中的检查点”状态：cs.DIVERGED（训练发散）、cs.STOPPED（提前检查停止），或 None。
    场景键认目录名，也认基本名。只读 diverged.json / stopped_early.json 的记录，不看失败信息的字样（补注五第 27 条）。"""
    mark = (marks or {}).get((scene, arm, seed)) or (marks or {}).get((_base(scene), arm, seed)) or {}
    return mark.get("status") if mark.get("status") in cs.LOST else None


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
    failed[(场景, 臂, 种子)] = 失败记录（FAILED.json 的 error_type、message）；a4_calibration[场景] = calibrate-addon 的记录；
    collapse[(场景, 臂, 种子)] = dict(status=未塌缩 / 塌缩 / 未检查 / r_col 没有定义, r_col=…)，None = 没有读塌缩标记。"""
    def __init__(self, cells, identity, problems=None, failed=None, a4_calibration=None, collapse=None, calibration_code=None):
        self.cells, self.identity, self.problems = cells, identity, list(problems or [])
        self.failed, self.a4_calibration = dict(failed or {}), dict(a4_calibration or {})
        self.collapse = None if collapse is None else dict(collapse)
        # calibration_code[场景] = calibrate-addon 的 COMPLETE.json 登记的 manifest_sha256（读不到 = None）；第 30 条 (b) 用
        self.calibration_code = dict(calibration_code or {})


def read_r_col(path) -> dict:
    """collapse_stage1.py 写的 r_col.json → {(场景键, 臂, 种子): dict(status, r_col)}。场景键是场景目录名或基本名（两种都认）。
    r_col 是有限非负数：小于阈值记塌缩，否则未塌缩；null、缺失、不是有限数：未知（记“未检查”）。
    同一目录里的 diverged.json、stopped_early.json（[[臂, 场景, 种子], …]，预登记 §7 补注四第 20 条、补注五第 27 条）：r_col 是 null
    且列在里面 = 训练发散 / 提前检查停止，塌缩状态不适用；列在里面却有 r_col，或者不在 r_col.json 里，或者两份都列了，报错。"""
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(table, dict) or not all(isinstance(v, dict) and all(isinstance(x, dict) for x in v.values()) for v in table.values()):
        raise ValueError(f"{path} 不是 {{场景: {{臂: {{种子: r_col}}}}}}")
    marks = {}
    for scene, by_arm in table.items():
        for arm, by_seed in by_arm.items():
            if arm not in jobs.ARMS:
                raise ValueError(f"{path}：不认识的臂 {arm}")
            for seed, r in by_seed.items():
                fine = type(r) in (int, float) and math.isfinite(r) and r >= 0
                marks[(scene, arm, int(seed))] = dict(status=(cs.COLLAPSED if r < cs.THRESHOLD else cs.OK) if fine else cs.UNCHECKED,
                                                      r_col=float(r) if fine else None)
    for name, status in (("diverged.json", cs.DIVERGED), ("stopped_early.json", cs.STOPPED)):
        lost = Path(path).with_name(name)
        if not lost.exists():
            continue
        entries = json.loads(lost.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not all(isinstance(x, list) and len(x) == 3 for x in entries):
            raise ValueError(f"{lost} 不是 [[臂, 场景, 种子], …]")
        for arm, scene, seed in entries:
            key = (scene, arm, int(seed))
            if key not in marks:
                raise ValueError(f"{lost}：{arm}/{scene}/seed{seed} 不在 {path} 里")
            if marks[key]["r_col"] is not None:
                raise ValueError(f"{lost}：{arm}/{scene}/seed{seed} 记了没有选中的检查点，可是 {path} 里有它的 r_col")
            if marks[key]["status"] in cs.LOST:
                raise ValueError(f"{lost}：{arm}/{scene}/seed{seed} 同时记了训练发散和提前检查停止")
            marks[key] = dict(status=status, r_col=None)
    return marks


def load(roots, r_col=None):
    """用 summarize_stage1 / summarize_ladder 的准入读格子；滚动距离不全的格子只缺滚动列（记进 problems）。
    r_col：collapse_stage1.py 写的 r_col.json；不给就没有塌缩标记（判定照出，标明不能用于正式报告）。"""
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
    calib, calib_code = {}, {}
    method = next((roots_by_label[l] for l in roots_by_label if ss.root_kind(l) == "method"), None)
    if method is not None:
        for path in sorted((method/"calibrate-addon").glob(f"*/**/calibration-{A4_CONDITION}.json")):
            scene = path.relative_to(method/"calibrate-addon").parts[0]
            try:
                calib[scene] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                problems.append(f"{path}：读不了 A4 的标定记录（{error}）")
                continue
            # calibrate-addon 的输出目录（记录所在目录或它上面几层，到场景目录为止）里的 COMPLETE.json 登记了 manifest_sha256
            calib_code[scene] = None
            for folder in (path.parent, *path.parent.parents):
                done = _read(folder/"COMPLETE.json")
                if isinstance(done, dict) and done.get("command") == "calibrate-addon":
                    calib_code[scene] = done.get("manifest_sha256")
                    break
                if folder == method/"calibrate-addon"/scene:
                    break
    return Data(cells, identity, problems, failed, calib, None if r_col is None else read_r_col(r_col), calib_code), summary


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------- 同一个判定里的运行必须出自同一份代码（预登记 v1.2 补注七第 30 条） ----------
CODE_MISMATCH = "代码不一致"


class CodeMismatch(ValueError):
    """第 30 条 (d)：不出正式判定。report = code_consistency 的输出。"""
    def __init__(self, report):
        super().__init__(f"{CODE_MISMATCH}（预登记 v1.2 补注七第 30 条）：" + "；".join(report["reasons"]))
        self.report = report


def _sha(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def run_code(folder) -> dict:
    """一条运行登记的代码身份：preregistration.json 的 delivery_manifest_sha256、consumer_sha256，和测试评测
    evaluation/<条件>/registration.json 的 sources（训练源码摘要加评测源码摘要）。读不到的项是 None。"""
    folder = Path(folder)
    reg = _read(folder/"preregistration.json") or {}
    job = _read(folder/"job.json") or {}
    evaluation = _read(folder/"evaluation"/str(job.get("condition"))/"registration.json") or {}
    manifest, consumer, sources = reg.get("delivery_manifest_sha256"), reg.get("consumer_sha256"), evaluation.get("sources")
    return dict(manifest=manifest if _sha(manifest) else None, consumer=consumer if isinstance(consumer, dict) and consumer else None,
                evaluation=sources if isinstance(sources, dict) and sources else None)


def _differing(records) -> list:
    """几份 {文件: 摘要}（可以嵌套一层）里不全相同的键。"""
    flat = []
    for r in records:
        row = {}
        for k, v in r.items():
            if isinstance(v, dict):
                row.update({f"{k}:{name}": x for name, x in v.items()})
            else:
                row[k] = v
        flat.append(row)
    return sorted(k for k in set().union(*flat) if len({json.dumps(r.get(k), sort_keys=True) for r in flat}) > 1)


def code_consistency(runs, calibrations=None, manifests=None) -> dict:
    """第 30 条 (b) 的机械判法，加 (c) 里这个工具读得到的那一类（测试评测）。
    runs = {标签: 运行目录}（各臂的运行和 identity）；calibrations = {标签: A4 标定登记的 manifest_sha256 或 None}；
    manifests = 存 MANIFEST 副本的目录（<sha256>.json，任务表每个阶段开头的 --pin-sources 写的）。顺序：
    ① 读不到登记的运行按不同处理；② consumer_sha256 必须全相同；③ delivery_manifest_sha256 全相同算相同，不全相同时逐文件
    比各份 MANIFEST，有差异的文件全在结果相关源码 R 之外才算相同并列出，取不到某份逐文件 MANIFEST 按不同处理；
    ④ 测试评测登记的 sources（评测源码摘要）必须全相同。"""
    codes = {label: run_code(folder) for label, folder in sorted(runs.items())}
    calibrations = dict(sorted((calibrations or {}).items()))
    reasons = []
    unreadable = sorted([f"{label}（缺 {'、'.join(k for k, v in c.items() if v is None)}）" for label, c in codes.items() if None in c.values()]
                        + [f"{label}（缺 manifest_sha256）" for label, m in calibrations.items() if not _sha(m)])
    if unreadable:
        reasons.append("读不到登记的代码身份，按不同处理：" + "、".join(unreadable))
    by_manifest = {}
    for label, m in [(label, c["manifest"]) for label, c in codes.items()] + list(calibrations.items()):
        if _sha(m):
            by_manifest.setdefault(m, []).append(label)

    def groups(key):          # 按内容分组：[(内容, [标签])]，大组在前
        found = {}
        for label, c in codes.items():
            if c[key] is not None:
                found.setdefault(json.dumps(c[key], sort_keys=True), (c[key], []))[1].append(label)
        return sorted(found.values(), key=lambda g: (-len(g[1]), g[1]))

    def split(key, word):
        g = groups(key)
        if len(g) < 2:
            return None
        files = _differing([content for content, _ in g])
        reasons.append(f"{word}不全相同（{len(g)} 种；不同的文件：{'、'.join(files)}；和多数不同的运行："
                       f"{'、'.join(label for _, labels in g[1:] for label in labels)}）")
        return dict(files=files, groups=[labels for _, labels in g])

    consumer = split("consumer", "consumer_sha256 ")
    outside, inside, missing = [], [], []
    if len(by_manifest) > 1:
        listed = {}
        for m in sorted(by_manifest):
            path = None if manifests is None else Path(manifests)/f"{m}.json"
            content = None
            if path is not None and path.is_file():
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() == m:
                    try:
                        content = json.loads(raw).get("files_sha256")
                    except ValueError:
                        content = None
            if isinstance(content, dict) and content:
                listed[m] = content
            else:
                missing.append(m)
        if missing:
            reasons.append("delivery_manifest_sha256 不全相同，而且取不到这几份逐文件 MANIFEST（按不同处理）："
                           + "、".join(f"{m[:12]}…（{'、'.join(by_manifest[m])}）" for m in missing))
        else:
            files = _differing(list(listed.values()))
            inside, outside = [f for f in files if jobs.in_r(f)], [f for f in files if not jobs.in_r(f)]
            if inside:
                major = max(by_manifest, key=lambda m: (len(by_manifest[m]), m))
                reasons.append(f"结果相关源码不同（文件：{'、'.join(inside)}；和多数不同的运行："
                               f"{'、'.join(label for m in sorted(by_manifest) if m != major for label in by_manifest[m])}）")
    evaluation = split("evaluation", "测试评测登记的源码摘要（sources）")
    return dict(rule="预登记 v1.2 补注七第 30 条", checked=True, consistent=not reasons, status="同一份代码" if not reasons else CODE_MISMATCH,
                runs=len(codes)+len(calibrations), reasons=reasons, unreadable=unreadable,
                manifests={m: labels for m, labels in sorted(by_manifest.items())}, missing_manifests=missing,
                differing_outside_sources=outside, differing_sources=inside, consumer=consumer, evaluation=evaluation)


def _code_runs(data) -> tuple:
    runs = {f"{arm}/{scene}/seed{seed}": job.get("folder", "") for (scene, arm, seed), job in data.cells.items()}
    runs.update({f"identity/{scene}/{kind}": job.get("folder", "") for (scene, kind), job in data.identity.items()})
    return runs, {f"A4 标定/{scene}": m for scene, m in data.calibration_code.items()}


# 第 30 条 (c) 里还没有登记摘要的评测输出类别：接上之前，用到它的结论不是正式判定（预登记线程 12-16 17:47 UTC）。
# 动作检查的状态文件现在不登记产出它的代码摘要；r_col.json、diverged.json、stopped_early.json 都出自它。
UNREGISTERED = ("动作检查",)


class CodeCheck:
    """judge() 的 code 参数：对一组运行（Data）做 code_consistency。manifests = MANIFEST 副本目录；
    unregistered = 还没登记摘要的评测输出类别（命令行用 UNREGISTERED）。"""
    def __init__(self, manifests=None, unregistered=UNREGISTERED):
        self.manifests, self.unregistered = manifests, tuple(unregistered)

    def __call__(self, data) -> dict:
        return code_consistency(*_code_runs(data), self.manifests)


def _used_reserve(collapse) -> set:
    """未塌缩条件版实际顶上去的替补运行 {(场景, 臂, 种子)}（第 30 条只核判定用到的运行）。"""
    cond = (collapse or {}).get("conditional") or {}
    used = set()
    for key, entry in (cond.get("seeds") or {}).items():
        arm, _, scene = key.partition("/")
        used.update((scene, arm, sd) for sd in entry.get("seeds") or () if sd in jobs.RESERVE_SEEDS)
    return used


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


def restrict(data, version, reserve=False):
    """按版本取格子：min 只留双井、单摆和最小版的臂（A1–A5，加只双井的 A6）；full 全留（第三场景在 delta 里核）。
    替补种子（1706、1707，预登记 v1.1 §8.2.4）的运行不进原始版分析：原始三个种子始终是主分析，替补不顶替。
    reserve=True 只给未塌缩条件版用：留下对照臂的替补运行。"""
    arms = set(jobs.VERSION_ARMS[version])

    def keep(scene, arm=None, seed=None):
        if seed in jobs.RESERVE_SEEDS and not (reserve and arm in jobs.CONTROL_ARMS):
            return False
        if version == "full":
            return True
        if _base(scene) not in FIXED or (arm is not None and arm not in arms):
            return False
        mine = None if arm is None else jobs.arm_scenes_in(version, arm)
        return mine is None or _base(scene) in mine
    return Data({k: v for k, v in data.cells.items() if keep(*k)},
                {k: v for k, v in data.identity.items() if keep(k[0])}, data.problems,
                {k: v for k, v in data.failed.items() if keep(*k)},
                {k: v for k, v in data.a4_calibration.items() if keep(k)}, data.collapse,
                {k: v for k, v in data.calibration_code.items() if keep(k)})


SUPPLEMENT = ("范围受限补充（仅双井、单摆）：完整版的三场景判定是主结论；三场景那份没过时，不能拿这份两场景的写不加限定的主张；"
              "两份不一致时都如实写（预登记 v1.0 补注 (4)）")


def _core(data, credit, draws, seed, version, slot=None, drop=None):
    """一遍完整的 §2–§4 计算（data 已按版本取过）。slot、drop 都不给 = 原始版，和 v1.0 逐位相同。
    slot(臂, 场景, 位) → 这一位用哪个种子（未塌缩条件版，预登记 §8.2.4；位用 1703、1704、1705 作标签；None = 凑不满）。
    drop(臂的元组, 场景列表) → 要去掉的种子位（敏感性表，§8.2.2）；剩不到两个种子位时不判，只列数值。"""
    import numpy as np
    problems = data.problems
    scenes = sorted({s for s, _ in data.identity} | {s for s, _, _ in data.cells})
    # §2.2：每个场景取所有臂、种子和 identity 都有的轨迹（16×16 和 8×8 都要有）
    # 补注六第 29 条 (1)：不拿交上来的取交集。场景的测试轨迹集合 = 这份分析里各成员（各臂、各种子、identity）轨迹的并集；
    # 谁的轨迹不全（16×16 或 8×8 少了），谁就不进表，涉及它的比较照 §2.1 记缺分数、先补。
    ids, sizes, short = {}, {}, {}
    for scene in scenes:
        members = ({("cell", arm, sd): j for (s, arm, sd), j in data.cells.items() if s == scene}
                   | {("identity", root, None): j for (s, root), j in data.identity.items() if s == scene})
        sets = {k: [trajectories(j, g) for g in (16, 8)] for k, j in members.items()}
        whole = set().union(*(x for v in sets.values() for x in v)) if sets else set()
        for k, v in sets.items():
            if any(x != whole for x in v):
                short[(scene, *k[1:])] = f"测试轨迹不全：{min(len(x) for x in v)} / {len(whole)} 条"
                problems.append(f"{scene}/{k[1]}" + (f"/seed{k[2]}" if k[2] is not None else " 根的 identity")
                                + f"：{short[(scene, *k[1:])]}，不进表（预登记补注六第 29 条：不取交集，先补齐）")
        ids[scene], sizes[scene] = sorted(whole), len(whole)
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
        if (scene, arm, sd) in short or (scene, jobs.ARMS[arm].root, None) in short:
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
        if (scene, arm, sd) in short:
            return f"（{short[(scene, arm, sd)]}）"
        if (scene, jobs.ARMS[arm].root, None) in short:
            return f"（{jobs.ARMS[arm].root} 根的 identity {short[(scene, jobs.ARMS[arm].root, None)]}）"
        f = data.failed.get((scene, arm, sd))
        if not f:
            return ""
        lost = lost_status(data.collapse, scene, arm, sd)
        return f"（{cs.LOST_WORD[lost]}）" if lost else f"（失败：{f.get('error_type') or '原因没写'}；没跑完或还没判）"

    def arm_scenes(arm):          # 这个版本里这条臂设计在哪些系统上（最小版 A6 只双井）；None = 这个版本的全部场景
        return jobs.arm_scenes_in(version, arm) if arm in jobs.VERSION_ARMS[version] else jobs.ARMS[arm].scenes

    def designed(arm):
        mine = arm_scenes(arm)
        return [s for s in scenes if mine is None or _base(s) in mine]

    def shared_scenes(a, b, only=None):
        return [s for s in designed(a) if s in designed(b) and (only is None or _base(s) == only)]

    def delta(a, b, column, only=None, group=None):
        """表分数差：全测试集逐种子 Δ、每次抽样的种子平均 Δ_b、逐场景（种子平均）Δ；缺东西返回 (None, 原因)。
        group：敏感性表里一起决定去掉哪些种子位的臂（默认就是这两臂；2×2 的估计量给四个臂）。"""
        shared = shared_scenes(a, b, only)
        if not shared:
            return None, "没有两臂都设计在内的场景"
        if a not in jobs.VERSION_ARMS[version] or b not in jobs.VERSION_ARMS[version]:
            return None, f"{version} 版不含 {a if a not in jobs.VERSION_ARMS[version] else b}（预登记 §3：没跑的比较不出，不用别的顶替）"
        bases = {_base(s) for s in shared}
        both = arm_scenes(a) is None and arm_scenes(b) is None
        want = ({only} if only else set(FIXED) if both
                else set(arm_scenes(a) or arm_scenes(b)) & set(arm_scenes(b) or arm_scenes(a)))
        third = bases & set(jobs.THIRD_SCENES)
        thirds = 1 if version == "full" else 0
        if not want <= bases or (not only and both and len(third) != thirds) or len(bases) != len(shared):
            return None, (f"场景不全或重复：有 {sorted(shared)}，{version} 版的表分数要 {sorted(want)}"
                          + ("加一个第三场景（三个场景等权）" if version == "full" else "（最小版两个场景等权）"))
        if slot is None:
            seeds_a = {sd for (x, sd, s, c) in table if x == a and c == column and s in shared}
            seeds_b = {sd for (x, sd, s, c) in table if x == b and c == column and s in shared}
            seeds = sorted(seeds_a | seeds_b)
            pick = lambda x, s, sd: sd                                 # noqa: E731
        else:                     # 条件版：三个位都要有；每个（臂，场景）的第 i 位是它留下的第 i 小的种子
            seeds, pick = list(FORMAL_SEEDS), slot
            short = sorted({f"{x}/{s}" for x in (a, b) for s in shared for sd in seeds if slot(x, s, sd) is None})
            if short:
                return None, f"未塌缩条件版凑不满三条（{'、'.join(short)}）：不出（预登记 v1.1 §8.2.3、§8.2.4）"
        if drop is not None:
            dropped = drop(group or (a, b), shared)
            if dropped is None:
                return None, "这项比较里有运行的 r_col 未知：敏感性表不做，先补算（预登记 v1.1 补注二 (6)）；训练发散、不适用的运行同样处理，只是没有可补算的（补注四 (20)）"
            seeds = [sd for sd in seeds if sd not in dropped]
            if not seeds and dropped:
                return None, "去掉塌缩运行所在的种子位后一个不剩：未塌缩的种子位不足两个，不判"
        gone = [f"{x}/seed{pick(x, s, sd)}/{s}" + failure(s, x, pick(x, s, sd)) for x in (a, b) for sd in seeds for s in shared
                if (x, pick(x, s, sd), s, column) not in table]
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
                sa, sb = pick(a, s, sd), pick(b, s, sd)
                key = (a, sa, b, sb, s)
                if key not in comparable:       # 按位配对、两边种子不同时，预登记里只许种子带来的两项不同
                    comparable[key] = sl.split_pair_problems(data.cells[(s, a, sa)], data.cells[(s, b, sb)],
                                                             allowed_variant_keys=allowed, check_init=False,
                                                             **({} if sa == sb else dict(allowed_keys=CROSS_SEED_KEYS)))
                if comparable[key]:
                    return None, f"{s}/seed{sa if sa == sb else f'{sa}↔{sb}'} 训练不可比：{'；'.join(comparable[key])}"

        def diff(sd, s):
            return table[(a, pick(a, s, sd), s, column)]-table[(b, pick(b, s, sd), s, column)]
        per = np.array([np.mean([diff(sd, s) for s in shared], axis=0) for sd in seeds])
        by_scene = {s: np.mean([diff(sd, s) for sd in seeds], axis=0) for s in shared}
        d = dict(seeds=seeds, scenes=shared, per_seed=per[:, 0], draws=per[:, 1:].mean(axis=0), by_scene=by_scene)
        if slot is not None:
            d["pairing"] = {x: {s: [slot(x, s, sd) for sd in seeds] for s in shared} for x in (a, b)}
        if drop is not None:
            d["dropped"] = sorted(dropped)
        return d, None

    def describe(d):
        lo, hi = np.quantile(d["draws"], [.025, .975])
        out = dict(seeds=d["seeds"], scenes=d["scenes"], per_seed=[float(x) for x in d["per_seed"]],
                   merged=float(d["per_seed"].mean()), ci95=[float(lo), float(hi)],
                   p_ahead=float(np.mean(d["draws"] <= 0)), p_behind=float(np.mean(d["draws"] >= 0)))
        out["by_scene"] = {s: dict(delta=float(v[0]), ci95=[float(x) for x in np.quantile(v[1:], [.025, .975])])
                           for s, v in d["by_scene"].items()}
        if [_base(s) for s in d["scenes"]] == [DW]:
            out["scope"] = "在双井上"          # 只在双井一个场景上判的比较（A5；最小版的 A6）：句子都带“在双井上”
        if "pairing" in d:
            out.update(pairing=d["pairing"], analysis=CONDITIONAL_LABEL)
        if "dropped" in d:
            out["dropped_seed_positions"] = d["dropped"]
        return out

    def too_few(d):               # 敏感性表：剩一个种子位不判（一个不剩的在 delta 里已经不出）
        return drop is not None and len(d["seeds"]) < 2

    def verdicts(a, b, columns, only=None):
        got, rows = {}, {}
        for column in columns:
            d, why = delta(a, b, column, only)
            if d is None:
                rows[column] = dict(verdict="不出", reason=why)
            elif too_few(d):
                r = describe(d)
                rows[column] = dict(verdict="不判", reason="未塌缩的种子位不足两个：只列剩下运行的数值", seeds=r["seeds"], scenes=r["scenes"],
                                    per_seed=r["per_seed"], dropped_seed_positions=r["dropped_seed_positions"],
                                    by_scene={s: dict(delta=v["delta"]) for s, v in r["by_scene"].items()})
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
            described.setdefault(f"{a} − {b}", {})[column] = (dict(reason=why) if d is None else describe(d) if not too_few(d) else
                                                              dict(reason="未塌缩的种子位不足两个：只列剩下运行的数值", seeds=d["seeds"],
                                                                   per_seed=[float(x) for x in d["per_seed"]]))

    # A7 对 A1：dg 预登记（种子平均，不做检验）
    dg = {}
    for name, column, line in (("delta8", "direct8", DG_RULE["coarse"]), ("delta16", "direct", DG_RULE["fine"])):
        d, why = delta("A7", "A1", column)
        dg[name] = (dict(reason=why) if d is None else dict(describe(d), threshold=line, meets=bool(d["per_seed"].mean() >= line))
                    if not too_few(d) else dict(reason="未塌缩的种子位不足两个：不判", seeds=d["seeds"], per_seed=[float(x) for x in d["per_seed"]]))
    dg["formal"] = all(tuple(dg[k].get("seeds", ())) == FORMAL_SEEDS for k in ("delta8", "delta16"))
    dg["passes"] = all(dg[k].get("meets") for k in ("delta8", "delta16")) if all("meets" in dg[k] for k in ("delta8", "delta16")) else None

    # §4：2×2。四个对比各按 2.3 单独判（族 = 两列）；A4 对 A3 的落后检验就是 §4.3“A4 被拖垮”的预定义
    contrasts = {name: verdicts(x, y, FAMILY) for name, (x, y) in CONTRASTS.items()}
    a4_failed = {k: v for k, v in data.failed.items() if k[1] == "A4"}
    # 补注四 (21)、补注五 (26)（16:59 UTC 更正）(27)：这份分析实际用到的 A4 运行里任一条训练发散都算（任一场景、任一种子）；
    # 原始版只看原始三个种子，替补运行的发散不进原始版。只认塌缩表记的“训练发散”（和考卷判分读同一份 diverged.json），
    # 不按失败信息的字样猜；提前检查停止不算。范围是这个版本的场景。
    mine = {k[0] for k in (*data.cells, *data.failed, *data.identity)}
    used = {(s, sd) for (s, x, sd) in (*data.cells, *data.failed) if x == "A4"}

    def a4_run(s, sd):            # 塌缩表的场景键（目录名或基本名）→ 这份分析里的场景目录名；不在这份分析里 = None
        scene = next((m for m in sorted(mine) if s in (m, _base(m))), None)
        return scene if scene is not None and (sd in FORMAL_SEEDS or (scene, sd) in used) else None
    a4_diverged = sorted(f"{a4_run(s, sd)}/seed{sd}" for (s, x, sd), v in (data.collapse or {}).items()
                         if x == "A4" and v.get("status") == cs.DIVERGED and a4_run(s, sd))
    a4_unread = sorted(f"{s}/seed{sd}" for (s, _, sd) in a4_failed) if data.collapse is None else []
    note = f"A4 有失败的运行（{'、'.join(a4_unread)}），但没有读塌缩表（--r-col）：认不出是不是训练发散，§4.3 的“A4 训练发散”没有套用"
    if a4_unread and note not in problems:
        problems.append(note)
    two = {}
    for column in FAMILY:
        why = []
        if contrasts["lambda_TF"][column].get("verdict") == "落后":
            why.append("A4 对 A3 判落后（λ_TF 显著为负）")
        if a4_diverged:
            why.append(f"A4 训练发散（{'、'.join(a4_diverged)}）")
        two[column] = dict(contrasts={k: v[column] for k, v in contrasts.items()}, a4_dragged=bool(why), a4_dragged_reason="；".join(why) or None)
        parts = {name: delta(a, b, column, group=TWO_BY_TWO) for name, (a, b) in dict(CONTRASTS, A2_vs_A4=("A2", "A4")).items()}
        missing = {k: why for k, (d, why) in parts.items() if d is None}
        if missing:
            two[column]["reason"] = "；".join(f"{k}：{v}" for k, v in missing.items())
            continue
        d = {k: v[0] for k, v in parts.items()}
        if any(too_few(v) for v in d.values()):
            two[column]["reason"] = "未塌缩的种子位不足两个（四个臂一起去掉塌缩运行所在的种子位）：估计量和功劳归属不判"
            continue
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
              failed={f"{s}/seed{sd}": dict(v, diverged=None if data.collapse is None else lost_status(data.collapse, s, "A4", sd) == cs.DIVERGED,
                                            stopped_early=None if data.collapse is None else lost_status(data.collapse, s, "A4", sd) == cs.STOPPED)
                      for (s, _, sd), v in sorted(a4_failed.items())},
              diverged_runs=a4_diverged,
              lambda_TF={column: contrasts["lambda_TF"][column] for column in FAMILY},
              calibration_combined_share={s: _find(c, "share_combined") for s, c in sorted(data.a4_calibration.items())} or NOT_RECORDED,
              combined_definition="share_combined = ‖a_t·g_t + a_s·g_s‖ / ‖g_jepa‖，a = λ·w(s)，和逐项 share 同一次求导、同一批、同一套参数")
    return dict(trajectories=sizes, judged=judged, described=described, dg=dg, two_by_two=two, a4_report=a4, problems=problems,
                _shared=shared_scenes, _designed=designed)


def _collapse(data, primary, shared, designed, credit, draws, seed, version):
    """预登记 v1.1 §8.2 在整帧这一半要出的东西：每条运行的标记、标注、敏感性表、未塌缩条件版、8.2.3 的前提。
    primary 的判定不改；只往它的行里加 collapse_annotation，往功劳归属里加 precondition_8_2_3。"""
    marks = data.collapse
    if marks is None:
        return dict(provided=False, complete=False, usable_for_formal_report=False,
                    note="没有读塌缩标记：这份判定不带 8.2 的标注、敏感性表和条件版，不能用于正式报告（预登记 v1.1 §8.2.1）")
    base = restrict(data, version)
    OK, BAD = cs.OK, cs.COLLAPSED

    def mark(scene, arm, sd):     # 场景键认目录名，也认基本名
        return marks.get((scene, arm, sd)) or marks.get((_base(scene), arm, sd)) or {}

    def status(scene, arm, sd):   # 没有记录 = 未知（记“未检查”）：既不算塌缩也不算未塌缩（补注二 (6)）
        return mark(scene, arm, sd).get("status", cs.UNCHECKED)

    def row(scene, arm, sd):
        return dict(status=status(scene, arm, sd), r_col=mark(scene, arm, sd).get("r_col"))
    used = sorted(set(base.cells) | set(base.failed), key=lambda k: (k[1], k[0], k[2]))
    table = {f"{arm}/{scene}/seed{sd}": row(scene, arm, sd) for scene, arm, sd in used}
    unjudged = [k for k, v in table.items() if v["status"] not in cs.SETTLED]      # 训练发散（不适用）没有可补算的，不算没判
    with_reserve = restrict(data, version, reserve=True)
    reserve_table = {f"{arm}/{scene}/seed{sd}": row(scene, arm, sd)
                     for scene, arm, sd in sorted(set(with_reserve.cells) | set(with_reserve.failed), key=lambda k: (k[1], k[0], k[2]))
                     if sd in jobs.RESERVE_SEEDS}

    def original(scene, arm):
        return [sd for sd in FORMAL_SEEDS if (scene, arm, sd) in base.cells or (scene, arm, sd) in base.failed]

    def note(arms, scenes):
        out = []
        for x in arms:
            for s in scenes:
                k = sum(status(s, x, sd) == BAD for sd in original(s, x))
                if k:
                    out.append(f"{x} 在 {s} 的 {k} / {len(original(s, x))} 条运行动作通路塌缩")
        return out

    def state(arm, scenes):       # 这条臂在这些场景的原始运行：clear（全部未塌缩）/ collapsed（有塌缩）/ unknown（没判全）
        st = [status(s, arm, sd) for s in scenes for sd in original(s, arm)]      # 有训练记录的原始运行；一条都没有算没判全
        if not st or any(v not in (OK, BAD) for v in st):       # 训练发散（不适用）照“未知”办（补注四第 20 条）
            return "unknown"
        return "collapsed" if BAD in st else "clear"

    def unknown_why(arms, scenes):       # “未知”的原因：有没判的就是检查不全；只剩训练发散的话没有可补算的
        st = [status(s, x, sd) for x in arms for s in scenes for sd in original(s, x)]
        name = "、".join(arms)
        if st and any(v in cs.LOST for v in st) and all(v in cs.SETTLED for v in st):
            return f"{name} 有{'、'.join(cs.LOST_WORD[v] for v in cs.LOST if v in st)}的运行，塌缩状态不适用"
        return f"{name} 的塌缩检查不全"

    pairs = ([(f"{a} − {b}", a, b, DW if b == "A5" else None) for a, b, _ in JUDGED] + [(f"{a} − {b}", a, b, None) for a, b in DESCRIBED]
             + [(name, a, b, None) for name, (a, b) in CONTRASTS.items()])
    annotations = {name: note((a, b), shared(a, b, only)) for name, a, b, only in pairs}
    annotations["2×2"] = note(TWO_BY_TWO, shared("A1", "A4"))
    annotations = {k: v for k, v in annotations.items() if v}
    for name, rows in list(primary["judged"].items())+list(primary["described"].items()):
        for r in rows.values():
            if name in annotations:
                r["collapse_annotation"] = annotations[name]
    for e in primary["two_by_two"].values():
        for name, r in e["contrasts"].items():
            if name in annotations:
                r["collapse_annotation"] = annotations[name]
    if "A7 − A1" in annotations:
        primary["dg"]["collapse_annotation"] = annotations["A7 − A1"]

    # 8.2.2 敏感性表：去掉塌缩运行所在的种子位，同一组抽样
    sensitivity = None
    if annotations:
        def drop(arms, scenes):       # 只看进入这一项比较的运行（补注二 (5)）；有“未知”的运行时不做（补注二 (6)）
            st = {(x, s, sd): status(s, x, sd) for x in arms for s in scenes for sd in original(s, x)}
            if any(v not in (OK, BAD) for v in st.values()):
                return None
            return {sd for (_, _, sd), v in st.items() if v == BAD}
        sens = _core(restrict(data, version), credit, draws, seed, version, drop=drop)
        sensitivity = dict(rule="去掉塌缩运行所在的种子位（两臂这个种子位在所有场景的运行一起去掉；2×2 的估计量和功劳归属按四个臂一起去），"
                                "同一组抽样；剩两个种子位标“两个种子，探索性”；剩一个或不剩不判，只列数值",
                           judged={k: v for k, v in sens["judged"].items() if k in annotations},
                           described={k: v for k, v in sens["described"].items() if k in annotations},
                           dg=sens["dg"] if "A7 − A1" in annotations else None,
                           two_by_two=({c: dict(e, contrasts={k: v for k, v in e["contrasts"].items() if k in annotations})
                                        for c, e in sens["two_by_two"].items()} if "2×2" in annotations else None))

    # 8.2.4 未塌缩条件版：对照臂按 1703…1707 取最先未塌缩的三条，按位和我方臂的 1703、1704、1705 配对
    plans = {}
    for arm in jobs.VERSION_ARMS[version]:
        if arm in jobs.CONTROL_ARMS:
            for scene in designed(arm):
                st = {sd: status(scene, arm, sd) for sd in cs.ORDER
                      if (scene, arm, sd) in with_reserve.cells or (scene, arm, sd) in with_reserve.failed or mark(scene, arm, sd)}
                plans[(arm, scene)] = cs.plan(st, True)
    conditional = None
    if any(x["collapsed_original"] for x in plans.values()):
        def slot(arm, scene, label):
            if arm not in jobs.CONTROL_ARMS:
                return label                                            # 我方臂（和消融臂）用原始三条
            seeds = (plans.get((arm, scene)) or {}).get("conditional_seeds")
            return None if not seeds else seeds[FORMAL_SEEDS.index(label)]
        cond = _core(with_reserve, credit, draws, seed, version, slot=slot)
        extra = [x for x in cond["problems"] if x not in primary["problems"]]
        if cond["trajectories"] != primary["trajectories"]:
            extra.append("条件版用的共同测试轨迹和原始版不同（替补运行的测试轨迹不全）：两份的抽样不是同一组")
        conditional = dict(label=CONDITIONAL_LABEL, reading="原始版比的是“含塌缩在内的对照”，条件版比的是“动作通路没有塌缩的对照”；条件版不解释成对所有随机初始化的"
                           "无条件结论，不顶替原始版（预登记 v1.1 §8.2.4）",
                           pairing="每个（对照臂，场景）留下的三条按种子编号从小到大排成第 1、2、3 位，依次和我方臂的 1703、1704、1705 配对",
                           seeds={f"{arm}/{scene}": dict(seeds=x["conditional_seeds"], collapsed_original=x["collapsed_original"],
                                                         note=x["conditional_note"], why=x["why"]) for (arm, scene), x in sorted(plans.items())},
                           judged=cond["judged"], described=cond["described"], dg=cond["dg"], two_by_two=cond["two_by_two"], problems=extra)

    # 8.2.3 的前提（整帧一半：A5 闸门、功劳归属那句）
    def cond_verdict(name, column):
        return None if conditional is None else (conditional["judged"].get(name, {}).get(column) or {}).get("verdict")
    both_hold = {}
    for name, a, b, only in pairs[:len(JUDGED)]:
        st = state(b, shared(a, b, only))
        both_hold[name] = dict(control=b, control_state=st, columns={
            column: (r.get("verdict") == "胜出" if st == "clear" else None if st == "unknown"
                     else r.get("verdict") == "胜出" and cond_verdict(name, column) == "胜出")
            for column, r in primary["judged"][name].items()})
    r13, r15 = primary["judged"]["A1 − A3"].get("rollout", {}), primary["judged"]["A1 − A5"].get("rollout", {})
    gate = dict(a1_a3_rollout=r13.get("verdict"), a1_a5_rollout=r15.get("verdict"), a5_state=state("A5", shared("A1", "A5", DW)),
                formal=bool(r13.get("formal") and r15.get("formal")),
                rule="A1 对 A3 在滚动一列胜出时，只有在 DW 上 A1 也胜出 A5 才写肯定结论（预登记 §3）；v1.1 §8.2.3：还要 A5 的原始运行"
                     "全部未塌缩，有塌缩时要原始版和未塌缩条件版两份都成立（条件版里 A1 对 A3、A1 对 A5 都按同一规则重判）")
    if r13.get("verdict") != "胜出":
        gate["conclusion"] = "A1 对 A3 在滚动一列没有胜出：闸门不适用"
    elif r15.get("verdict") == "不出":
        gate["conclusion"] = f"A1 对 A5 没出判定（{r15.get('reason')}）：闸门的结论写不了"
    elif r15.get("verdict") != "胜出":
        gate["conclusion"] = "在 DW 上，加了 8×8 监督的 TF 在这一项追平（或领先）"
    elif gate["a5_state"] == "clear":
        gate["conclusion"] = "这个优势不是见过 8×8 带来的"
    elif gate["a5_state"] == "unknown":
        gate["conclusion"] = f"没能排除（{unknown_why(('A5',), shared('A1', 'A5', DW))}）"
    else:
        gate.update(conditional_a1_a3=cond_verdict("A1 − A3", "rollout"), conditional_a1_a5=cond_verdict("A1 − A5", "rollout"))
        if gate["conditional_a1_a3"] == "胜出" and gate["conditional_a1_a5"] == "胜出":
            gate["conclusion"] = (f"这个优势不是见过 8×8 带来的（{'；'.join(note(('A5',), shared('A1', 'A5', DW)))}；"
                                  "原始版和未塌缩条件版两份分析都成立）")
        else:
            gate["conclusion"] = "没能排除（A5 有塌缩运行）"
    if not gate["formal"] and gate["conclusion"].startswith("这个优势"):      # 补注二 (4)：句子要三条运行齐全
        gate["conclusion"] = "两个种子，探索性：数值照报，闸门的肯定句不写（要正式的三个种子）"
    scenes4 = shared("A1", "A4")
    for column, e in primary["two_by_two"].items():
        c = e.get("credit")
        if not c:
            continue
        states = {x: state(x, scenes4) for x in ("A3", "A4")}
        cc = None if conditional is None else (conditional["two_by_two"].get(column) or {}).get("credit")
        if all(v == "clear" for v in states.values()):
            pre = dict(states=states, sentence_allowed=bool(c["structure_credited"]))
        elif "unknown" in states.values():
            pre = dict(states=states, sentence_allowed=False, why=unknown_why(("A3", "A4"), scenes4))
        else:
            ok = bool(c["structure_credited"] and cc and cc["structure_credited"])
            pre = dict(states=states, conditional_structure_credited=None if cc is None else bool(cc["structure_credited"]),
                       sentence_allowed=ok, why=None if ok else "A3 或 A4 有塌缩运行，未塌缩条件版不成立或凑不满三条")
        # 补注六第 29 条 (6)：逐项归因句另要 A1 对 A3 在这一项正式胜出（§4.3 末条）；A3 有塌缩运行时条件版里也要胜出
        a13 = bool(both_hold["A1 − A3"]["columns"].get(column)) and bool(primary["judged"]["A1 − A3"].get(column, {}).get("formal"))
        pre["a1_a3_holds"] = a13
        if pre["sentence_allowed"] and not a13:
            pre.update(sentence_allowed=False, why="A1 对 A3 在这一列没有正式胜出（A3 有塌缩运行时未塌缩条件版里也要胜出；§4.3 末条、补注六第 29 条）")
        c["precondition_8_2_3"] = pre
        if c["structure_credited"] and not pre["sentence_allowed"]:
            e["writing_v10"] = e["writing"]
            e["writing"] = (f"σ_L、σ_0 的分维度判定照写，带标注和敏感性表；但{pre['why']}：不写“不能只用一致性损失解释”这句"
                            "（预登记 v1.1 §8.2.3）")
        elif c["structure_credited"] and "2×2" in annotations:
            e["writing"] += f"（{'；'.join(annotations['2×2'])}；原始版和未塌缩条件版两份分析都成立）"

    def count(names):
        mine = [v["status"] for k, v in table.items() if k.split("/")[0] in names and v["status"] in (OK, BAD)]
        return dict(runs=len(mine), collapsed=sum(v == BAD for v in mine))
    return dict(provided=True, prereg="预登记 v1.1 §8.2", quantity=f"validation overall {cs.KEY}", threshold=cs.THRESHOLD,
                complete=bool(table) and not unjudged, unjudged=unjudged, usable_for_formal_report=bool(table) and not unjudged,
                table=table, reserve_table=reserve_table, annotations=annotations, sensitivity=sensitivity, conditional=conditional,
                both_hold=both_hold, a5_gate=gate,
                observation_reserve=dict(runs=sum(v["status"] in (OK, BAD) for v in reserve_table.values()),
                                         collapsed=sum(v["status"] == BAD for v in reserve_table.values())),
                observation={k: count(v) for k, v in (("TF（A3、A4、A5）", ("A3", "A4", "A5")), ("LF（A1、A2）", ("A1", "A2")),
                                                      ("JEPA-WM（A6）", ("A6",)), ("LF + dg（A7）", ("A7",)))},
                caveat="未塌缩不等于用对了动作：r_col 只排除“几乎零响应”；用得对不对只看考卷的 e*_Δ")


def check_scenes(data, version, third=None):
    """补注六第 29 条 (2)：完整版必须显式给出任务表的绑定场景（第三个场景），和读到的不一致就报错；最小版必须双井、单摆齐全。"""
    if (version == "full") != (third is not None) or (third is not None and third not in jobs.THIRD_SCENES):
        raise ValueError(f"完整版要给第三个场景（{'、'.join(jobs.THIRD_SCENES)}），最小版不给")
    want = sorted({*FIXED, *((third,) if third else ())})
    have = sorted({_base(k[0]) for k in (*data.cells, *data.identity)} if version == "full"
                  else {_base(k[0]) for k in (*data.cells, *data.identity)} & set(FIXED))
    if have != want:
        raise ValueError(f"{version} 版任务表的绑定场景是 {want}，结果根里读到的是 {have}：不一致，不出判定（先补齐，或核对 --third）")


def judge(data, credit="A", draws=DRAWS, seed=SEED, version="full", supplement=False, third=None, check=False, code=None):
    """code：CodeCheck（命令行总是给）。只核每个判定用到的运行（预登记 v1.2 补注七第 30 条，预登记线程 17:47 UTC 的读法）：
    原始版 = 原始种子的全部臂、identity、A4 标定，不一致就抛 CodeMismatch，不出判定（(d)）；
    未塌缩条件版 = 再加实际顶上去的替补运行，不一致就整批不用替补运行、条件版不出，原始版照出；
    没被用到的替补运行代码不同只提示。不给 code = 没核，输出里写明不能用于正式报告。"""
    if version not in jobs.VERSION_ARMS:
        raise ValueError(f"版本只能是 {tuple(jobs.VERSION_ARMS)}")
    if supplement and version != "min":
        raise ValueError("只有最小版那份能标为完整版的补充")
    if check or third is not None:
        check_scenes(data, version, third)
    code_problems, report = [], dict(checked=False)
    if code is None:
        code_problems.append("没有核各运行是不是出自同一份代码（预登记 v1.2 补注七第 30 条）：这份判定不能用于正式报告")
    else:
        report = dict(checked=True, primary=code(restrict(data, version)))
        if not report["primary"]["consistent"]:
            raise CodeMismatch(report["primary"])
    reserve_runs = sorted(f"{arm}/{s}/seed{sd}" for (s, arm, sd) in data.cells if sd in jobs.RESERVE_SEEDS)
    primary = _core(restrict(data, version), credit, draws, seed, version)
    shared, designed = primary.pop("_shared"), primary.pop("_designed")
    pristine = copy.deepcopy(primary)                 # _collapse 会改写作表；要重算时从没改过的那份开始
    collapse = _collapse(data, primary, shared, designed, credit, draws, seed, version)
    if code is not None:
        everything = restrict(data, version, reserve=True)

        def subset(keep):
            return Data({k: v for k, v in everything.cells.items() if k[2] not in jobs.RESERVE_SEEDS or keep(k)}, everything.identity,
                        everything.problems, everything.failed, everything.a4_calibration, everything.collapse, everything.calibration_code)
        used = _used_reserve(collapse)
        report["conditional_reserve_runs"] = sorted(f"{arm}/{s}/seed{sd}" for s, arm, sd in used)
        report["conditional"] = code(subset(lambda k: k in used)) if used else report["primary"]
        if not report["conditional"]["consistent"]:
            code_problems.append(f"{CODE_MISMATCH}（预登记 v1.2 补注七第 30 条）：未塌缩条件版用到的替补运行 "
                                 + "；".join(report["conditional"]["reasons"]) + "。替补运行整批不用，未塌缩条件版不出")
            data = Data({k: v for k, v in data.cells.items() if k[2] not in jobs.RESERVE_SEEDS}, data.identity, data.problems,
                        data.failed, data.a4_calibration, data.collapse, data.calibration_code)
            reserve_runs, primary = [], pristine
            collapse = _collapse(data, primary, shared, designed, credit, draws, seed, version)
        else:
            rest = code(everything)
            report["unused_reserve_runs_differ"] = [] if rest["consistent"] else rest["reasons"]   # 没用到的运行：只提示，不拒判
        report["unregistered"] = list(code.unregistered) if collapse["provided"] else []
        if report["unregistered"]:
            collapse["usable_for_formal_report"] = False
            code_problems.append(f"{CODE_MISMATCH}（这一类输出没有登记摘要）：{'、'.join(report['unregistered'])}。用到它的结论"
                                 "（塌缩标注、敏感性表、未塌缩条件版、功劳句的前提）不是正式判定（预登记 v1.2 补注七第 30 条 (c)(d)）")
    for block in (collapse.get("sensitivity"), collapse.get("conditional")):
        for k in ("_shared", "_designed"):
            (block or {}).pop(k, None)
    problems = primary.pop("problems")+code_problems
    if not collapse["complete"]:
        problems.append("塌缩检查不全：" + ("没有读塌缩标记" if not collapse["provided"] else "、".join(collapse["unjudged"]) or "一条运行都没有")
                        + "。这份判定不能用于正式报告（预登记 v1.1 §8.2.1：每条运行都要有 r_col，不许跳过）")
    return dict(stage="stage1-judgement", prereg="unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md",
                prereg_version="v1.1（15:26 UTC 冻结；§2–§4 同 v1.0，含 12:23、12:30 UTC 补注）", version=version,
                role="supplement" if supplement else "primary", role_label=SUPPLEMENT if supplement else None,
                analysis="原始三个种子（主分析，确认性）；替补种子的运行不进这份分析，只进 collapse.conditional（未塌缩条件版）",
                reserve_runs_not_used=reserve_runs,
                coverage=("双井、单摆两个场景（最小版）；推断不外推到碰撞、接触等非光滑动力学" if version == "min"
                          else "双井、单摆和一个第三场景（完整版）"), draws=draws, seed=seed, alpha=ALPHA, credit_rule=credit, formal_seeds=list(FORMAL_SEEDS),
                decision_bound="判定只用单侧界（p 和 Holm 阈值比）；双侧 95% 区间（2.5、97.5 分位）只作描述",
                code=report, **primary, collapse=collapse, problems=problems)


def mismatch_markdown(report, version) -> str:
    lines = [f"# Stage 1 整帧表相对判定：{CODE_MISMATCH}，不出正式判定", "",
             f"版本 {version}。预登记 v1.2 补注七第 30 条：同一个判定里的运行必须出自同一份代码；不满足就不出正式判定，也不降成探索性照出。", "",
             f"核了 {report['runs']} 条运行和标定。", ""]
    lines += [f"- {x}" for x in report["reasons"]]
    lines += ["", "各运行登记的 MANIFEST 摘要：", ""]
    lines += [f"- `{m}`：{'、'.join(labels)}" for m, labels in report["manifests"].items()]
    lines += ["", "只有两条路（第 30 条 (e)），走哪条不看任何结果来选：全部运行在同一个提交上重跑；或只重跑受影响的臂，"
              "前提是 Codex 逐处确认每处改动都只在被重跑的臂独有的代码路径上。先报“合并思考”线程和 Jerry。", ""]
    return "\n".join(lines)


def _collapse_markdown(out) -> list:
    f = sl._f
    c = out["collapse"]
    lines = ["", "## 动作通路塌缩（预登记 v1.1 §8.2）", ""]
    if not c["provided"]:
        return lines + [f"**{c['note']}**"]
    lines += [f"判定量：验证段总体 `{cs.KEY}`，小于 {c['threshold']:g} 记塌缩。{c['caveat']}。", ""]
    if not c["complete"]:
        lines += [f"**塌缩检查不全，这份判定不能用于正式报告**：{'、'.join(c['unjudged']) or '一条运行都没有'}", ""]
    bad = [f"{k}（r_col {v['r_col']:.3g}）" for k, v in c["table"].items() if v["status"] == cs.COLLAPSED]
    lines += [f"- 塌缩的运行：{'、'.join(bad) if bad else '无'}"]
    lost = [k for k, v in {**c["table"], **c["reserve_table"]}.items() if v["status"] == cs.DIVERGED]
    if lost:
        lines += [f"- 发散的运行（训练发散、没有选中的检查点：r_col 记无，塌缩状态不适用；补注四 (20)）：{'、'.join(lost)}"]
    lost = [k for k, v in {**c["table"], **c["reserve_table"]}.items() if v["status"] == cs.STOPPED]
    if lost:
        lines += [f"- 提前检查停止的运行（一致性项太弱，ConsistencyTooWeak：不重跑，照发散的运行办，但不算 A4 训练发散；补注五 (27)(b)；"
                  f"要报“合并思考”线程和 Jerry）：{'、'.join(lost)}"]
    lines += ["- 观察句（描述，不检验；只数原始三个种子位）：" + "；".join(f"{k} {v['runs']} 条运行里塌缩 {v['collapsed']} 条"
                                                                for k, v in c["observation"].items() if v["runs"])]
    if c["observation_reserve"]["runs"]:
        lines += [f"- 替补运行：{c['observation_reserve']['runs']} 条里塌缩 {c['observation_reserve']['collapsed']} 条"]
    g = c["a5_gate"]
    lines += [f"- A5 闸门（滚动一列）：{g['conclusion']}"]
    if c["annotations"]:
        lines += ["", "### 标注（这些比较的句子都要带上）", ""] + [f"- {k}：{'；'.join(v)}" for k, v in c["annotations"].items()]

    def table(rows_by_name, head):
        out_ = ["", head, "", "| 比较 | 列 | 判定 | 种子位 | 逐种子 Δ | 合并 Δ | p（领先） | p（落后） |", "|---|---|---|---|---|---|---|---|"]
        for name, rows in rows_by_name.items():
            for column, r in rows.items():
                if "per_seed" not in r:
                    out_.append(f"| {name} | {column} | {r.get('verdict', '不出')}（{r.get('reason', '')}） | | | | | |")
                    continue
                tag = f"（{r['reason']}）" if r.get("verdict") == "不判" else f"（{r['label']}）" if r.get("label") else ""
                out_.append(f"| {name} | {column} | {r.get('verdict', '')}{tag} | {'、'.join(map(str, r['seeds']))} | "
                            f"{', '.join(f(x) for x in r['per_seed'])} | {f(r['merged']) if 'merged' in r else ''} | "
                            + (f"{r['p_ahead']:.4f} | {r['p_behind']:.4f} |" if "p_ahead" in r else " | |"))
        return out_
    if c["sensitivity"]:
        sens = c["sensitivity"]
        rows = dict(sens["judged"], **sens["described"])
        for column, e in (sens["two_by_two"] or {}).items():
            for k, r in e["contrasts"].items():
                rows.setdefault(k, {})[column] = r
        lines += table(rows, f"### 敏感性表：去掉塌缩种子（{sens['rule']}）")
        for column, e in (sens["two_by_two"] or {}).items():
            cr = e.get("credit")
            lines.append(f"- 2×2 {column}（四个臂一起去掉塌缩种子位）：" + (f"功劳归属 {'归结构' if cr['structure_credited'] else '不归结构'}"
                         f"（同号 {cr['sign_rule']}，p {cr['p']:.4f}，过 {cr['holm']}，正式种子 {cr['formal']}）" if cr else e.get("reason", "不出")))
    if c["conditional"]:
        cond = c["conditional"]
        lines += table(cond["judged"], f"### 未塌缩条件版（{cond['label']}）")
        lines += ["", f"{cond['reading']}。配对：{cond['pairing']}。", ""]
        lines += [f"- {k}：{v['seeds'] or '凑不满'}（{v['note']}）" for k, v in cond["seeds"].items() if v["collapsed_original"]]
        for column, e in cond["two_by_two"].items():
            cr = e.get("credit")
            lines.append(f"- 2×2 {column}：" + (f"功劳归属 {'归结构' if cr['structure_credited'] else '不归结构'}" if cr else e.get("reason", "不出")))
        lines += [f"- 问题：{x}" for x in cond["problems"]]
    return lines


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
            tag = "".join(x for x in ("（< 2 点）" if r["below_ladder_resolution"] else "", f"（{r['label']}）" if r.get("label") else "",
                                      f"（{r['scope']}）" if r.get("scope") else ""))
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
    lines += _collapse_markdown(out)
    if out["reserve_runs_not_used"]:
        lines += ["", "## 替补种子", "", f"这些替补运行不进原始版分析（{out['analysis']}）：{'、'.join(out['reserve_runs_not_used'])}。"]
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
    p.add_argument("--third", choices=tuple(jobs.THIRD_SCENES), help="完整版必填：任务表的第三个场景（绑定场景要显式给，和结果根里读到的"
                   "不一致就退出；预登记补注六第 29 条）。最小版不收")
    p.add_argument("--r-col", type=Path, help="tools/collapse_stage1.py 写的 r_col.json（和考卷相对判分读同一个文件）；不给就没有塌缩标记，"
                   "判定照出但标明不能用于正式报告")
    p.add_argument("--code", type=Path, help="任务表每个阶段开头 --pin-sources 写的目录（<结果根>/stage1-s<档>-code）：各运行登记的 "
                   "MANIFEST 摘要不全相同时，从它的 manifests/ 取逐文件 MANIFEST 来比（预登记 v1.2 补注七第 30 条）；不给或取不到按代码不一致处理")
    a = p.parse_args(argv)
    if len(set(map(str, a.results))) != len(a.results):
        p.error("--results 有重复")
    data, _ = load(a.results, a.r_col)
    if a.supplement and a.version != "min":
        p.error("--supplement 只给 --version min")
    if (a.version == "full") != (a.third is not None):
        p.error("--version full 必须给 --third，--version min 不收 --third")
    try:
        out = judge(data, a.credit, version=a.version, supplement=a.supplement, third=a.third, check=True,
                    code=CodeCheck(None if a.code is None else a.code/"manifests"))
    except CodeMismatch as error:          # 第 30 条 (d)：不出判定，只写哪几条运行、哪些文件不同
        a.output.mkdir(parents=True, exist_ok=True)
        (a.output/"stage1_code_mismatch.json").write_text(json.dumps(dict(stage="stage1-judgement", status=CODE_MISMATCH, version=a.version,
                                                                         code=error.report), indent=1, ensure_ascii=False), encoding="utf-8")
        (a.output/"STAGE1_CODE_MISMATCH.md").write_text(mismatch_markdown(error.report, a.version), encoding="utf-8")
        stale = [n for n in ("stage1_judgement.json", "STAGE1_JUDGEMENT.md") if (a.output/n).exists()]
        print(f"stage 1 judgement NOT written: {error} -> {a.output/'STAGE1_CODE_MISMATCH.md'}"
              + (f"; STALE files from an earlier run are still there, do not use them: {', '.join(stale)}" if stale else ""), file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"stage 1 judgement NOT written: {error}", file=sys.stderr)
        return 1
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/"stage1_judgement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.output/"STAGE1_JUDGEMENT.md").write_text(markdown(out), encoding="utf-8")
    print(f"stage 1 judgement: {len(out['problems'])} problems -> {a.output/'STAGE1_JUDGEMENT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

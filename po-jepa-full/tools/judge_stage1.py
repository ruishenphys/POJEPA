"""Stage 1 整帧表的相对判定（预登记 unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md，2026-12-16 约 12:05 UTC
写定，在任何 Stage 1 结果之前；docs/segments/STAGE1.md §5）。只读评测行，不需要 GPU，不导入 torch。

  python tools/judge_stage1.py --results <正式方法的根> --results <带 dg 的根> --results <-mr1 根> --output <目录> [--credit A|B|C]

准入和分数口径照 tools/summarize_ladder.py（root_summary 准入的格子；LSCORE 主分数 = 列 direct，LROLL 滚动分数 = 列 rollout；
测试段、单点、16×16、T = 1/2/4/8，分母是同根 identity 的直接距离窗口平均）。本工具按预登记：
- §2.2 重采样：每个场景内取所有臂、种子和 identity 都有的测试轨迹，SeedSequence(20261215).spawn(场景数)，场景按数据集名排序依次取
  子流建 default_rng，抽 2000 组 rng.multinomial(n, 均匀)；同一场景里所有臂、种子、identity、各列、各比较共用这一组计数。
  每次抽样重算窗口平均 → gain_T → 场景分数 → 场景等权的表分数 → 每个种子的 Δ → 种子平均 Δ_b。
- §2.3 判定：前项胜出 ⇔ 每个种子在全测试集上的 Δ > 0，且 p = #{Δ_b ≤ 0}/2000 在本族 Holm（α = 0.05）后通过；落后是镜像
  （每个种子 Δ < 0，#{Δ_b ≥ 0}/2000 Holm 后通过）；其余“分不出”。族 = 两列（A1 对 A5 只有滚动一列）。
- §3：A1 对 A3、A1 对 A6、A1 对 A5（只 DW，只滚动）判；A7 对 A1 按 dg 预登记（8×8 直接 Δ8 ≥ +2.0 且 16×16 直接 Δ16 ≥ −1.0，读种子平均）；
  其余配对只描述（逐种子、合并、95% 区间）。
- §4：2×2 估计量（σ_L = A1 对 A4，σ_0 = A2 对 A3，λ_LF = A1 对 A2，λ_TF = A4 对 A3，结构主效应、损失主效应、交互，恒等式
  结构主效应 − 损失主效应 = A2 对 A4 每次抽样都核）；功劳归属 --credit A（推荐，默认；卡没回来之前按它）、B、C 三种写法都在。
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


def holm(pvalues, alpha=ALPHA):
    """{名字: p} → {名字: 通过}。从小到大排，第 i 个（从 0 数）和 α/(m − i) 比，第一个不过就停（之后都不过）。"""
    order = sorted(pvalues, key=lambda k: (pvalues[k], k))
    m, out, going = len(order), {}, True
    for i, k in enumerate(order):
        going = going and pvalues[k] <= alpha/(m-i)
        out[k] = going
    return out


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
    """准入后的格子：cells[(场景, 臂, 种子)] = 评测行，identity[(场景, 根)] = 评测行。"""
    def __init__(self, cells, identity, problems=None):
        self.cells, self.identity, self.problems = cells, identity, list(problems or [])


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
    return Data(cells, identity, problems), summary


def _base(scene):
    return scene.partition("~")[0]


def judge(data, credit="A", draws=DRAWS, seed=SEED):
    import numpy as np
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

    def designed(arm):
        a = jobs.ARMS[arm]
        return [s for s in scenes if a.scenes is None or _base(s) in a.scenes]

    def delta(a, b, column, only=None):
        """表分数差：全测试集逐种子 Δ、每次抽样的种子平均 Δ_b、逐场景（种子平均）Δ；缺东西返回 (None, 原因)。"""
        shared = [s for s in designed(a) if s in designed(b) and (only is None or _base(s) == only)]
        if not shared:
            return None, "没有两臂都设计在内的场景"
        bases = {_base(s) for s in shared}
        want = ({only} if only else set(FIXED) if jobs.ARMS[a].scenes is None and jobs.ARMS[b].scenes is None
                else set(jobs.ARMS[a].scenes or jobs.ARMS[b].scenes) & set(jobs.ARMS[b].scenes or jobs.ARMS[a].scenes))
        third = bases & set(jobs.THIRD_SCENES)
        if not want <= bases or (not only and jobs.ARMS[a].scenes is None and jobs.ARMS[b].scenes is None and len(third) != 1) \
                or len(bases) != len(shared):
            return None, f"场景不全或重复：有 {sorted(shared)}，表分数要 {sorted(want)} 加一个第三场景（预登记 §2.1，三个场景等权）"
        seeds_a = {sd for (x, sd, s, c) in table if x == a and c == column and s in shared}
        seeds_b = {sd for (x, sd, s, c) in table if x == b and c == column and s in shared}
        seeds = sorted(seeds_a | seeds_b)
        gone = [f"{x}/seed{sd}/{s}" for x in (a, b) for sd in seeds for s in shared if (x, sd, s, column) not in table]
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
        for column, d in got.items():
            r = rows[column]
            if all(x > 0 for x in d["per_seed"]) and ahead[column]:
                r["verdict"] = "胜出"
            elif all(x < 0 for x in d["per_seed"]) and behind[column]:
                r["verdict"] = "落后"
            else:
                r["verdict"] = "分不出"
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
    dg["passes"] = all(dg[k].get("meets") for k in ("delta8", "delta16")) if all("meets" in dg[k] for k in ("delta8", "delta16")) else None

    # §4：2×2
    two = {}
    for column in FAMILY:
        parts = {name: delta(a, b, column) for name, (a, b) in dict(sigma_L=("A1", "A4"), sigma_0=("A2", "A3"), lambda_LF=("A1", "A2"),
                                                                       lambda_TF=("A4", "A3"), A2_vs_A4=("A2", "A4")).items()}
        missing = {k: why for k, (d, why) in parts.items() if d is None}
        if missing:
            two[column] = dict(reason="；".join(f"{k}：{v}" for k, v in missing.items()))
            continue
        d = {k: v[0] for k, v in parts.items()}
        if not all(d[k]["seeds"] == d["sigma_L"]["seeds"] for k in d):
            two[column] = dict(reason="四个臂的种子不一致")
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
        two[column] = dict(estimates=est, _d=d)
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
        credit_rows[column] = sign
    passed = holm(pvals) if pvals else {}
    for column in pvals:
        two[column]["credit"] = dict(rule=credit, p=pvals[column], sign_rule=credit_rows[column],
                                     holm=passed[column], structure_credited=credit_rows[column] and passed[column])
    return dict(stage="stage1-judgement", prereg="unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md",
                draws=draws, seed=seed, alpha=ALPHA, credit_rule=credit, trajectories=sizes, judged=judged,
                described=described, dg=dg, two_by_two=two, problems=problems)


def markdown(out) -> str:
    f = sl._f
    lines = ["# Stage 1 整帧表相对判定", "", f"预登记 `{out['prereg']}`；抽样 {out['draws']} 次，种子 {out['seed']}；功劳归属写法 {out['credit_rule']}。", "",
             "| 比较 | 列 | 判定 | 逐种子 Δ | 合并 Δ | 95% 区间 | p（领先） | p（落后） | 同向场景 |", "|---|---|---|---|---|---|---|---|---|"]
    for name, rows in out["judged"].items():
        for column, r in rows.items():
            if "merged" not in r:
                lines.append(f"| {name} | {column} | {r['verdict']}（{r['reason']}） | | | | | | |")
                continue
            lines.append(f"| {name} | {column} | {r['verdict']}{'（< 2 点）' if r['below_ladder_resolution'] else ''} | "
                         f"{', '.join(f(x) for x in r['per_seed'])} | {f(r['merged'])} | [{f(r['ci95'][0])}, {f(r['ci95'][1])}] | "
                         f"{r['p_ahead']:.4f} | {r['p_behind']:.4f} | {r.get('same_direction_scenes', '')} |")
    lines += ["", "## dg（A7 − A1，dg 预登记，读种子平均）", ""]
    for k in ("delta8", "delta16"):
        r = out["dg"][k]
        lines.append(f"- {k}：" + (f"{f(r['merged'])}（线 {r['threshold']:+g}，{'过' if r['meets'] else '不过'}）" if "merged" in r else r["reason"]))
    lines += ["", "## 2×2", ""]
    for column, e in out["two_by_two"].items():
        if "estimates" not in e:
            lines.append(f"- {column}：{e['reason']}")
            continue
        est = e["estimates"]
        lines.append(f"- {column}：" + "；".join(f"{k} {f(v['merged'])} [{f(v['ci95'][0])}, {f(v['ci95'][1])}]" for k, v in est.items()))
        if "credit" in e:
            c = e["credit"]
            lines.append(f"  - 功劳归属（写法 {c['rule']}）：{'归结构' if c['structure_credited'] else '不归结构'}（同号 {c['sign_rule']}，p {c['p']:.4f}，Holm {c['holm']}）")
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
    p.add_argument("--credit", choices=("A", "B", "C"), default="A", help="功劳归属写法（预登记 §4.2；卡没回来之前按 A）")
    a = p.parse_args(argv)
    if len(set(map(str, a.results))) != len(a.results):
        p.error("--results 有重复")
    data, _ = load(a.results)
    out = judge(data, a.credit)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/"stage1_judgement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.output/"STAGE1_JUDGEMENT.md").write_text(markdown(out), encoding="utf-8")
    print(f"stage 1 judgement: {len(out['problems'])} problems -> {a.output/'STAGE1_JUDGEMENT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

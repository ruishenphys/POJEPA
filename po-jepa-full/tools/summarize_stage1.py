"""Stage 1 的整帧分数汇总（P5，2026-12-16；docs/segments/STAGE1.md）。只读，不需要 GPU，不导入 torch。

  python tools/summarize_stage1.py --results <正式方法的根> --results <带 dg 的根> --results <-mr1 根> --output <目录>

每个结果根的主分数、滚动分数和准入完全照 tools/summarize_ladder.py（root_summary：测试集、16×16、直接预测，T = 1/2/4/8 相对
identity 的增益取平均；同一套准入，同根 identity 做分母）。本工具只多做一件事：把 Stage 1 的臂（make_stage1_jobs.ARMS）对上号，
出方案 §2 要报的配对差和 2×2 效应分解，**只作描述**：不判胜负、不套阶梯的 2 点筛档线。正式判定是物理考卷（规格书 §12.5 分项主表）
和预登记的相对判法，不在这里。

配对（同一场景、同一种子，分数(前) − 分数(后)，主分数和滚动分数各一列）：
  A1 − A3（结构对同预算 TF）、A2 − A1（去掉一致性损失）、A4 − A3（TF 加一致性损失）、A1 − A4（加了同样损失的 TF 对 LF）、
  A1 − A5（TF 多分辨率臂，只 DW）、A1 − A6（JEPA-WM 参数匹配版）、A7 − A1（dg 消融）。
2×2（A1 = LF + 损失，A2 = LF，A4 = TF + 损失，A3 = TF）：结构效应 = ((A1 − A4) + (A2 − A3)) / 2，损失效应 = ((A1 − A2) + (A4 − A3)) / 2，
交互 = (A1 − A2) − (A4 − A3)。种子间只给均值和逐种子值。

跨根的一对要满足：两个根在这个场景上的 identity 主分数窗口逐窗口相等（summarize_ladder.identity_agree），并且训练可比
（summarize_ladder.split_pair_problems：预登记兼容，只许两个根按设计不同的变体键不同，另核冻结缓存、查询列表、窗口集合和逐窗口
manifest；不同条件不核初值）。同根的一对同样核训练可比（不许变体键不同）。核不过不出这一对，原因写进 problems。
"""
import argparse
import json
import re
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import summarize_ladder as sl  # noqa: E402
import make_stage1_jobs as jobs  # noqa: E402

PAIRS = (("A1", "A3"), ("A2", "A1"), ("A4", "A3"), ("A1", "A4"), ("A1", "A5"), ("A1", "A6"), ("A7", "A1"))
# 每种根按设计带的变体键（和 checks.v7_variant 写进 job.json 的键同名）
ROOT_KEYS = dict(method=("structure", "space_structure"), dg=("structure", "space_structure"), mr1=("multires_jepa",))
TIER = re.compile(r"-s(1m|3m|10m|30m)(?=-|$)")
DEFINITION = ("descriptive only: per-root main and rollout scores exactly as tools/summarize_ladder.py; Stage 1 pairs and the 2x2 "
              "decomposition are score differences in points, no calls; the formal verdicts are the physics exam (spec section 12.5) "
              "and the pre-registered relative tests")


def root_kind(label):
    """结果根的名字 → method / dg / mr1（make_stage1_jobs.root_dir 的后缀）。"""
    for kind in ("dg", "method", "mr1"):     # 按后缀结尾认（dg 的后缀 -lf-sinvnyqdg 不以 method 的 -lf-sinvnyq 结尾）
        suffix = jobs.root_dir("", "1m", kind).rsplit("-s1m", 1)[1]
        if label.endswith(suffix):
            return kind
    return None


def summarize(roots):
    problems, missing, roll_problems = [], [], []
    results = [sl.root_summary(r, problems, missing, roll_problems) for r in roots]
    kinds = {}
    for res in results:
        kind = root_kind(res["label"])
        if kind is None:
            problems.append(f"{res['label']}：不是 Stage 1 的结果根（后缀不是正式方法、dg 或 -mr1）")
        elif kind in kinds:
            problems.append(f"{res['label']}：和 {kinds[kind]['label']} 是同一种根，只能给一个")
        else:
            kinds[kind] = res
    tiers = {m.group(1) for res in kinds.values() for m in [TIER.search(res["label"])] if m}
    if len(tiers) > 1:
        problems.append(f"结果根的档位不止一个：{sorted(tiers)}")
    identities = {kind: res.get("_identity") or {} for kind, res in kinds.items()}
    for res in results:
        res.pop("_identity", None)

    def cell(arm, scene, seed):
        res = kinds.get(arm.root)
        return None if res is None else (res["scenes"].get(scene, {}).get("cells", {}).get(str(seed)) or {}).get(arm.condition)

    agree_cache = {}

    def identities_agree(a, b, scene):
        if a == b:
            return True
        key = tuple(sorted((a, b)))+(scene,)
        if key not in agree_cache:
            ra, rb = identities[a].get(scene), identities[b].get(scene)
            if not ra or not rb:
                agree_cache[key] = False
            else:
                differ = sl.identity_agree(sl.load(ra["folder"])[0], sl.load(rb["folder"])[0])
                if differ:
                    problems.append(f"{scene}：{kinds[a]['label']} 和 {kinds[b]['label']} 的 identity 有 {len(differ)} 个主分数窗口不同，"
                                    "跨这两个根的配对不出")
                agree_cache[key] = not differ
        return agree_cache[key]

    scenes = sorted({s for res in kinds.values() for s in res["scenes"]})
    # 替补种子（1706、1707，只有塌缩过的对照臂才有）不配对：单模型分数照出，配对差和分解只用原始种子
    seeds = sorted({int(seed) for res in kinds.values() for e in res["scenes"].values() for seed in e.get("cells", {})}
                   - set(jobs.RESERVE_SEEDS))
    pairs, decomposition = [], []
    for scene in scenes:
        for seed in seeds:
            got = {}
            for a, b in PAIRS:
                arm_a, arm_b = jobs.ARMS[a], jobs.ARMS[b]
                x, y = cell(arm_a, scene, seed), cell(arm_b, scene, seed)
                if x is None or y is None:
                    if (x is None) != (y is None):      # 一边有、一边没有：报缺，不悄悄少一对
                        gone = [arm.name for arm, c in ((arm_a, x), (arm_b, y)) if c is None]
                        missing.append(dict(scene=scene, seed=seed, pair=f"{a} − {b}", reason=f"缺 {'、'.join(gone)} 的分数"))
                    continue
                if not identities_agree(arm_a.root, arm_b.root, scene):
                    continue
                allowed = () if arm_a.root == arm_b.root else tuple(sorted(set(ROOT_KEYS[arm_a.root]) | set(ROOT_KEYS[arm_b.root])))
                bad = sl.split_pair_problems(sl.load(Path(x["folder"]))[0], sl.load(Path(y["folder"]))[0],
                                             allowed_variant_keys=allowed, check_init=False)
                if bad:
                    problems.append(f"{scene}/seed{seed}：{a} − {b} 不出（两条的单模型分数照出）：{'；'.join(bad)}")
                    continue
                rec = dict(scene=scene, seed=seed, a=a, b=b, difference=x["score"]-y["score"], difference_by_duration={
                    t: 100*(x["gain_by_duration"][t]["gain"]-y["gain_by_duration"][t]["gain"]) for t in x["gain_by_duration"]})
                if "rollout_score" in x and "rollout_score" in y:
                    rec["rollout_difference"] = x["rollout_score"]-y["rollout_score"]
                pairs.append(rec)
                got[(a, b)] = rec
            if all(k in got for k in (("A1", "A3"), ("A2", "A1"), ("A4", "A3"), ("A1", "A4"))):
                d = {k: v["difference"] for k, v in got.items()}
                a1_a2 = -d[("A2", "A1")]
                a2_a3 = d[("A1", "A3")]-a1_a2
                decomposition.append(dict(scene=scene, seed=seed, structure=(d[("A1", "A4")]+a2_a3)/2,
                                          loss=(a1_a2+d[("A4", "A3")])/2, interaction=a1_a2-d[("A4", "A3")]))
    means = []
    for a, b in PAIRS:
        for scene in scenes:
            xs = [p["difference"] for p in pairs if p["a"] == a and p["b"] == b and p["scene"] == scene]
            if xs:
                means.append(dict(scene=scene, a=a, b=b, seeds=len(xs), mean=sum(xs)/len(xs), per_seed=xs))
    return dict(stage="stage1-score", definition=DEFINITION, score_definition=sl.SCORE_DEFINITION, results=results,
                pairs=pairs, pair_means=means, decomposition=decomposition, problems=problems, missing=missing,
                rollout_problems=roll_problems)


def markdown(summary) -> str:
    f = sl._f
    lines = ["# Stage 1 整帧分数（只作描述）", "", summary["definition"], "", "## 各结果根", ""]
    lines += ["| 结果根 | 场景 | 种子 | 条件 | 主分数 | 滚动分数 |", "|---|---|---|---|---|---|"]
    for res in summary["results"]:
        for scene, e in sorted(res["scenes"].items()):
            for seed, cells in sorted(e.get("cells", {}).items(), key=lambda kv: int(kv[0])):
                for c, x in sorted(cells.items()):
                    lines.append(f"| {res['label']} | {scene} | {seed} | {c} | {f(x['score'])} | {f(x.get('rollout_score'))} |")
    lines += ["", "## 配对差（分数(前) − 分数(后)，点）", "", "| 场景 | 配对 | 种子数 | 均值 | 逐种子 |", "|---|---|---|---|---|"]
    for m in summary["pair_means"]:
        lines.append(f"| {m['scene']} | {m['a']} − {m['b']} | {m['seeds']} | {f(m['mean'])} | {', '.join(f(x) for x in m['per_seed'])} |")
    lines += ["", "## 2×2 效应分解（点）", "", "| 场景 | 种子 | 结构 | 损失 | 交互 |", "|---|---|---|---|---|"]
    for d in summary["decomposition"]:
        lines.append(f"| {d['scene']} | {d['seed']} | {f(d['structure'])} | {f(d['loss'])} | {f(d['interaction'])} |")
    for title, key in (("问题", "problems"), ("只影响滚动分数的问题", "rollout_problems")):
        if summary[key]:
            lines += ["", f"## {title}", ""] + [f"- {x}" for x in summary[key]]
    if summary["missing"]:
        lines += ["", "## 没完成或缺的", ""] + [f"- {json.dumps(x, ensure_ascii=False)}" for x in summary["missing"]]
    return "\n".join(lines)+"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, action="append", required=True, help="Stage 1 的一个结果根；可写几次")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if len(set(map(str, a.results))) != len(a.results):
        p.error("--results 有重复")
    summary = summarize(a.results)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/"stage1_score.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.output/"STAGE1_SCORE.md").write_text(markdown(summary), encoding="utf-8")
    print(f"stage 1 score: {len(summary['problems'])} problems, {len(summary['missing'])} missing -> {a.output/'STAGE1_SCORE.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

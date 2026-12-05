"""SEGSUP（2026-12-05，AUDIT1 #9）：分段真值监督臂的配对比较，只读已完成任务的评测明细，不需要 GPU。

用法（任务文件 S<档>-STE 段的最后一行就是这样写的）：
  python tools/segment_truth_compare.py --run 0=<阶梯的 po_jepa_full 任务目录> --run 1=<β=1 的任务目录> ... --output <目录>

每个 --run 是 β=<任务目录>（run.py 的 --output），β 必须和任务目录 job.json 里登记的分段真值权重相同（β = 0 的任务的变体里
没有这个键）；同一 (数据集, 种子) 下每个 β 只能有一条，每个 β > 0 的任务都要有 β = 0 的那条。报两类量，都是在 16×16 单点、
同一批测试窗口上逐窗口配对，先在每条轨迹内平均，再在轨迹间算均值、标准误（和 summarize_v7.paired 同一规则）：

1. 分步对直接（同一个模型内）：rollout_future_jepa_distance − future_jepa_distance，即每步 1 个控制周期的多步滚动误差减直接预测
   误差，按时长拆开再给总的；为负 = 分步更准。T = 1 时两者是同一个预测，差恒为 0，所以只用 T > 1 的窗口算总的。
2. 加了分段真值的模型减阶梯的模型（β 对 β = 0）：直接预测和分步滚动各一组；为负 = 加这一项后更准。

不做选择、不挑 β：所有 β 原样列出。结果写 segment_truth_compare.json 和 SUMMARY.md。
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_v7  # noqa: E402

BETAS = ("0", "0.5", "1", "2")   # 和 po_jepa.runtime.checks.SEGMENT_TRUTHS 相同（测试核对）
DIRECT, ROLLOUT = "future_jepa_distance", "rollout_future_jepa_distance"


def _stats(per_traj):
    """{轨迹: [逐窗口差]} → 先轨迹内平均，再轨迹间均值、标准误、“为负”的轨迹数。"""
    diffs = [sum(v)/len(v) for v in per_traj.values() if v]
    if not diffs:
        return None
    se = statistics.stdev(diffs)/math.sqrt(len(diffs)) if len(diffs) > 1 else None
    return dict(mean=sum(diffs)/len(diffs), se=se, trajectories=len(diffs), negative=sum(d < 0 for d in diffs))


def _rolled(job):
    """有滚动指标的单点行（16×16）：{查询键: values}。"""
    return {k: r["values"] for k, r in job["rows"].items()
            if k[0] == "point" and ROLLOUT in r["values"] and DIRECT in r["values"]}


def stepwise_vs_direct(job):
    """同一模型内：滚动 − 直接，按时长和总的（只用 T > 1）。"""
    by_duration, overall = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for k, v in _rolled(job).items():
        d = v[ROLLOUT]-v[DIRECT]
        if not (math.isfinite(v[ROLLOUT]) and math.isfinite(v[DIRECT])):
            raise ValueError(f"{job['folder']}: nonfinite rollout/direct value at {k}")
        by_duration[k[3]][k[1]].append(d)
        if k[3] > 1:
            overall[k[1]].append(d)
    return dict(overall=_stats(overall), by_duration={str(t): _stats(by_duration[t]) for t in sorted(by_duration)})


def arm_vs_base(arm, base, metric):
    """β 的模型 − β = 0 的模型，同一批窗口逐窗口配对；只取两边都有滚动指标的 16×16 单点（直接、滚动同一批窗口）。"""
    a, b = _rolled(arm), _rolled(base)
    if set(a) != set(b):
        raise ValueError(f"{arm['folder']} and {base['folder']} were not evaluated on the same test windows")
    per_traj = defaultdict(list)
    for k in a:
        per_traj[k[1]].append(a[k][metric]-b[k][metric])
    return _stats(per_traj)


def _beta_of(job):
    return (job["job"].get("variant") or {}).get("segment_truth", "0")


def load_runs(pairs):
    runs = {}
    for text in pairs:
        beta, sep, folder = text.partition("=")
        if not sep or beta not in BETAS or not folder:
            raise ValueError(f"--run 要写 β=<任务目录>，β 是 {', '.join(BETAS)} 之一：{text!r}")
        path = Path(folder)
        if not ((path/"job.json").exists() and (path/"COMPLETE.json").exists() and (path/"report.json").exists()):
            raise ValueError(f"{folder} 不是完成的任务目录（要有 job.json、COMPLETE.json、report.json）")
        job = summarize_v7.load_job(path)
        if job["job"]["condition"] != "po_jepa_full":
            raise ValueError(f"{folder} 的条件是 {job['job']['condition']}，这里只比 po_jepa_full")
        if _beta_of(job) != beta:
            raise ValueError(f"{folder} 登记的分段真值权重是 {_beta_of(job)}，--run 写的是 {beta}")
        key = (job["job"]["dataset"], job["job"]["updates"], job["job"]["seed"])
        if beta in runs.setdefault(key, {}):
            raise ValueError(f"{key} 下 β = {beta} 写了两次")
        runs[key][beta] = job
    for key, by_beta in runs.items():
        if "0" not in by_beta:
            raise ValueError(f"{key} 没有 β = 0（阶梯的 po_jepa_full），没法配对")
    return runs


def compare(runs):
    rows = []
    for (dataset, updates, seed), by_beta in sorted(runs.items()):
        base = by_beta["0"]
        for beta in sorted(by_beta, key=float):
            job = by_beta[beta]
            row = dict(dataset=dataset, updates=updates, seed=seed, beta=beta, folder=job["folder"],
                       registration_sha256=job["report"]["registration_sha256"],
                       best_step=(job["report"].get("best") or {}).get("step"),
                       stepwise_minus_direct=stepwise_vs_direct(job))
            if beta != "0":
                row["minus_beta0"] = dict(direct=arm_vs_base(job, base, DIRECT), stepwise=arm_vs_base(job, base, ROLLOUT))
            rows.append(row)
    return rows


def _f(stat):
    if not stat:
        return "—"
    se = f" ± {stat['se']:.4f}" if stat["se"] is not None else ""
    return f"{stat['mean']:+.4f}{se}（{stat['negative']}/{stat['trajectories']}）"


def markdown(rows):
    out = ["# 分段真值监督臂：配对比较", "",
           "16×16 单点、同一批测试窗口逐窗口配对，先轨迹内平均再轨迹间统计；括号里是差为负的轨迹数 / 轨迹数。为负 = 前者更准。", "",
           "## 1. 分步（每步 1 周期滚动）减直接预测，同一模型内，T > 1", "",
           "| 数据集 | 种子 | β | 分步 − 直接 | 选中的步 |", "|---|---|---|---|---|"]
    out += [f"| {r['dataset']} | {r['seed']} | {r['beta']} | {_f(r['stepwise_minus_direct']['overall'])} | {r['best_step']} |" for r in rows]
    out += ["", "## 2. 加分段真值的模型减阶梯的模型（β = 0）", "",
            "| 数据集 | 种子 | β | 直接预测之差 | 分步滚动之差 |", "|---|---|---|---|---|"]
    out += [f"| {r['dataset']} | {r['seed']} | {r['beta']} | {_f(r['minus_beta0']['direct'])} | {_f(r['minus_beta0']['stepwise'])} |"
            for r in rows if "minus_beta0" in r]
    out += ["", "## 3. 分步减直接，按时长", ""]
    for r in rows:
        parts = ", ".join(f"T={t}: {_f(s)}" for t, s in r["stepwise_minus_direct"]["by_duration"].items())
        out.append(f"- {r['dataset']} 种子 {r['seed']} β = {r['beta']}：{parts}")
    shas = {r["registration_sha256"] for r in rows}
    if len(shas) > 1:
        out += ["", "注：各任务的预登记 SHA 不同。β = 0 的任务是阶梯（95ccb7c）跑的，β > 0 的是加了这一臂之后的代码跑的，源码不同，"
                "SHA 本来就不同；分段真值关着时两版代码的训练逐位相同（合入前核过）。"]
    return "\n".join(out)+"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="β=<任务目录>，可写多次")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        rows = compare(load_runs(a.run))
    except ValueError as error:
        p.error(str(error))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/"segment_truth_compare.json").write_text(json.dumps(dict(rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
    (a.output/"SUMMARY.md").write_text(markdown(rows), encoding="utf-8")
    print(f"写好 {a.output}/SUMMARY.md（{len(rows)} 行）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""SEGSUP（2026-12-05，AUDIT1 #9）：分段真值监督臂的配对比较，只读已完成任务的评测明细和 tools/segment_chain_eval.py 的报告，不需要 GPU。

用法（任务文件 S<档>-STE 段的最后一行就是这样写的）：
  python tools/segment_truth_compare.py --run 0=<阶梯 po_jepa_full 的 run.py --output> --chain 0=<它的分段链报告> \\
      --run 1=<β=1 的任务> --chain 1=<它的分段链报告> ... --output <目录>

--run 是 β=<任务目录>（run.py 的 --output，其下的 run/、run/job/ 都认），β 必须和 job.json 登记的分段真值权重相同（β = 0 的任务的
变体里没有这个键）；--chain 是同一个任务的 tools/segment_chain_eval.py 报告（按报告里记的任务目录对上，每个 --run 恰好一份）。
同一 (数据集, 步数, 种子) 下每个 β 只能有一条，每个 β > 0 的任务都要有 β = 0 的那条。

先核（SEGSUP1-fix1，Codex P1–P3），不过就拒绝出结果并说缺什么：
- 任务完成：COMPLETE.json 绑定 report.json 的 SHA，没有 FAILED.json，评测状态是 completed_*；评测明细没有失败行、没有重复查询；
  每个 16×16 单点都有有限的直接和滚动误差，且至少一个。
- 和 β = 0 是同一个实验，只差 β：job.json 的变体除 segment_truth 外相同；预登记的查询序列、模型种子、数据集、步数、参数匹配、
  档位配置摘要相同；初始权重 SHA 相同；分段链报告记的 λ_t、λ_s、σ_z（读回检查点时核过就是训练用的值）相同，β 等于登记值；
  16×16 单点的查询集合相同，每个窗口的数据来源（评测行的 source，含实际清单 SHA）相同；分段链报告的窗口集合相同。
- 预登记 SHA 本身会不同（β 进预登记，β = 0 的又是阶梯那版代码跑的），不核它。

报的量，都在同一批测试窗口上逐窗口配对，先在每条轨迹内平均，再在轨迹间算均值、标准误（和 summarize_v7.paired 同一规则）：
1. 同一模型内，每步 1 周期的滚动（主评测的 rollout_future_jepa_distance）− 直接预测，按时长和 T > 1 的总的（T = 1 两者是同一个预测）。
2. 同一模型内，训练监督的那条分段链（2^k 段，段长 T/2^k，losses.partition_predictions）− 直接预测，每个 k 各一列（分段链报告）。
3. β 的模型 − β = 0 的模型：直接预测、每步 1 周期滚动、每个 k 的分段链。为负 = 前者更准。

不做选择、不挑 β：所有 β 原样列出。结果写 segment_truth_compare.json 和 SUMMARY.md。
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

BETAS = ("0", "0.5", "1", "2")   # 和 po_jepa.runtime.checks.SEGMENT_TRUTHS 相同（测试核对）
DIRECT, ROLLOUT = "future_jepa_distance", "rollout_future_jepa_distance"
SAME_REGISTRATION = ("query_sequence_sha256", "model_seed", "dataset", "updates", "parameter_match", "scale_config_sha256")
SAME_WEIGHTS = ("time_weight", "space_weight", "sigma_z")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def job_dir(path) -> Path:
    """run.py 的 --output、其下的 run/ 或 run/job/ 都接受（和 runtime.v7jobs._job_dir 同一规则）。"""
    path = Path(path).resolve()
    for sub in ("run/job", "job", "run"):
        if (path/sub/"job.json").exists():
            return path/sub
    if (path/"job.json").exists():
        return path
    raise ValueError(f"{path} 不是 run.py 的任务目录（它和 run/、run/job/ 下都没有 job.json）")


def _stats(per_traj):
    """{轨迹: [逐窗口差]} → 先轨迹内平均，再轨迹间均值、标准误、“为负”的轨迹数。"""
    diffs = [sum(v)/len(v) for v in per_traj.values() if v]
    if not diffs:
        return None
    se = statistics.stdev(diffs)/math.sqrt(len(diffs)) if len(diffs) > 1 else None
    return dict(mean=sum(diffs)/len(diffs), se=se, trajectories=len(diffs), negative=sum(d < 0 for d in diffs))


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def load_job(folder):
    """一个完成的任务：job、预登记、报告、16×16 单点评测行 {(轨迹, 起点, T): row}。不完整就报错。"""
    root = job_dir(folder)
    for name in ("job.json", "report.json", "COMPLETE.json", "preregistration.json"):
        if not (root/name).exists():
            raise ValueError(f"{root} 缺 {name}：任务没有完成")
    if (root/"FAILED.json").exists():
        raise ValueError(f"{root} 有 FAILED.json")
    if _read(root/"COMPLETE.json").get("report_sha256") != _sha(root/"report.json"):
        raise ValueError(f"{root}: COMPLETE.json 记的 report.json SHA 和文件不符")
    job, report, registration = _read(root/"job.json"), _read(root/"report.json"), _read(root/"preregistration.json")
    status = (report.get("evaluation") or {}).get("status", "")
    folder = root/"evaluation"/job["condition"]
    if not str(status).startswith("completed") or not (folder/"COMPLETE.json").exists() or (folder/"FAILED.json").exists():
        raise ValueError(f"{root}: 评测没有完成（状态 {status!r}）")
    rows = {}
    for path in sorted((folder/"rows").glob("*.json")):
        row = _read(path)
        q = row["query"]
        if row.get("status") != "ok":
            raise ValueError(f"{root}: 评测行 {path.name} 的状态是 {row.get('status')!r}")
        if q["kind"] != "point" or q["grid_size"] != 16:
            continue
        key = (q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]))
        if key in rows:
            raise ValueError(f"{root}: 16×16 单点查询 {key} 出现两次")
        values = row.get("values") or {}
        if not (_finite(values.get(DIRECT)) and _finite(values.get(ROLLOUT))):
            raise ValueError(f"{root}: 16×16 单点 {key} 缺有限的 {DIRECT} 或 {ROLLOUT}")
        rows[key] = row
    if not rows:
        raise ValueError(f"{root}: 没有 16×16 单点评测行")
    return dict(folder=str(root), job=job, report=report, registration=registration, rows=rows)


def load_chain(path):
    report = _read(path)
    if report.get("kind") != "segment_chain_eval" or report.get("status") != "passed":
        raise ValueError(f"{path} 不是通过了的 tools/segment_chain_eval.py 报告")
    rows = {}
    for r in report["rows"]:
        key = (r["trajectory_id"], r["start_tick"], float(r["duration_cycles"]))
        if key in rows:
            raise ValueError(f"{path}: 窗口 {key} 出现两次")
        rows[key] = r["values"]
    if not rows:
        raise ValueError(f"{path}: 没有窗口")
    return dict(path=str(path), report=report, rows=rows)


def _beta_of(job):
    return (job.get("variant") or {}).get("segment_truth", "0")


def _pairs(texts, flag):
    out = []
    for text in texts:
        beta, sep, path = text.partition("=")
        if not sep or beta not in BETAS or not path:
            raise ValueError(f"{flag} 要写 β=<路径>，β 是 {', '.join(BETAS)} 之一：{text!r}")
        out.append((beta, path))
    return out


def load_runs(run_texts, chain_texts):
    chains = {}
    for beta, path in _pairs(chain_texts, "--chain"):
        chain = load_chain(path)
        target = str(Path(chain["report"]["job_dir"]).resolve())
        if target in chains:
            raise ValueError(f"任务 {target} 有两份分段链报告")
        if chain["report"].get("segment_truth") != beta:
            raise ValueError(f"{path} 记的 β 是 {chain['report'].get('segment_truth')}，--chain 写的是 {beta}")
        chains[target] = chain
    runs, used = {}, set()
    for beta, folder in _pairs(run_texts, "--run"):
        job = load_job(folder)
        if job["job"]["condition"] != "po_jepa_full":
            raise ValueError(f"{folder} 的条件是 {job['job']['condition']}，这里只比 po_jepa_full")
        if _beta_of(job["job"]) != beta:
            raise ValueError(f"{folder} 登记的分段真值权重是 {_beta_of(job['job'])}，--run 写的是 {beta}")
        chain = chains.get(str(Path(job["folder"]).resolve()))
        if chain is None:
            raise ValueError(f"{job['folder']} 没有对应的 --chain 报告（tools/segment_chain_eval.py 的 job_dir 要指向它）")
        if float(chain["report"]["weights"]["segment_truth_weight"]) != float(beta):
            raise ValueError(f"{chain['path']}: 检查点里的 β = {chain['report']['weights']['segment_truth_weight']}，登记的是 {beta}")
        used.add(str(Path(job["folder"]).resolve()))
        job["chain"] = chain
        key = (job["job"]["dataset"], job["job"]["updates"], job["job"]["seed"])
        if beta in runs.setdefault(key, {}):
            raise ValueError(f"{key} 下 β = {beta} 写了两次")
        runs[key][beta] = job
    if set(chains) - used:
        raise ValueError(f"这些分段链报告没有对应的 --run：{sorted(set(chains)-used)}")
    for key, by_beta in runs.items():
        if "0" not in by_beta:
            raise ValueError(f"{key} 没有 β = 0（阶梯的 po_jepa_full），没法配对")
        for beta, job in by_beta.items():
            same_experiment(by_beta["0"], job, beta)
    return runs


def same_experiment(base, arm, beta):
    """arm 和 β = 0 的 base 除 β 外是同一个实验（模块说明列的各项）；不是就报错，说哪一项不同。"""
    where = f"β = {beta}（{arm['folder']}）对 β = 0（{base['folder']}）"
    strip = lambda v: {k: x for k, x in (v or {}).items() if k != "segment_truth"}
    if strip(arm["job"].get("variant")) != strip(base["job"].get("variant")):
        raise ValueError(f"{where}：除 β 外的变体不同")
    for name in SAME_REGISTRATION:
        if arm["registration"].get(name) != base["registration"].get(name):
            raise ValueError(f"{where}：预登记的 {name} 不同")
    if arm["report"].get("initial_model_sha256") is None or arm["report"].get("initial_model_sha256") != base["report"].get("initial_model_sha256"):
        raise ValueError(f"{where}：初始权重 SHA 不同或缺失")
    for name in SAME_WEIGHTS:
        a, b = arm["chain"]["report"]["weights"].get(name), base["chain"]["report"]["weights"].get(name)
        if not (_finite(a) and _finite(b)) or a != b:
            raise ValueError(f"{where}：{name} 不同或缺失（{a} 对 {b}）：不是同一份标定")
    if set(arm["rows"]) != set(base["rows"]):
        raise ValueError(f"{where}：16×16 单点的测试窗口不同")
    for key, row in arm["rows"].items():
        if row.get("source") is None or row.get("source") != base["rows"][key].get("source"):
            raise ValueError(f"{where}：窗口 {key} 的数据来源不同或缺失")
    if set(arm["chain"]["rows"]) != set(base["chain"]["rows"]):
        raise ValueError(f"{where}：分段链报告的窗口不同")


def _chain_names(job):
    return sorted({k for v in job["chain"]["rows"].values() for k in v if k.startswith("chain:")})


def within_model(job):
    """同一模型内：滚动 − 直接（主评测行），chain:k − 直接（分段链报告）；按时长和 T > 1 的总的。"""
    series = defaultdict(lambda: (defaultdict(lambda: defaultdict(list)), defaultdict(list)))
    for key, row in job["rows"].items():
        v = row["values"]
        by_t, overall = series["unit"]
        by_t[key[2]][key[0]].append(v[ROLLOUT]-v[DIRECT])
        if key[2] > 1:
            overall[key[0]].append(v[ROLLOUT]-v[DIRECT])
    for key, v in job["chain"]["rows"].items():
        for name in _chain_names(job):
            if name in v:
                by_t, overall = series[name]
                by_t[key[2]][key[0]].append(v[name]-v["direct"])
                if key[2] > 1:
                    overall[key[0]].append(v[name]-v["direct"])
    return {name: dict(overall=_stats(overall), by_duration={f"{t:g}": _stats(by_t[t]) for t in sorted(by_t)})
            for name, (by_t, overall) in sorted(series.items())}


def arm_vs_base(arm, base):
    """β 的模型 − β = 0 的模型，逐窗口配对：直接、每步 1 周期滚动（主评测行），每个 k 的分段链（分段链报告）。"""
    out = {}
    for name, metric in (("direct", DIRECT), ("unit", ROLLOUT)):
        per_traj = defaultdict(list)
        for key, row in arm["rows"].items():
            per_traj[key[0]].append(row["values"][metric]-base["rows"][key]["values"][metric])
        out[name] = _stats(per_traj)
    for name in _chain_names(arm):
        per_traj = defaultdict(list)
        for key, v in arm["chain"]["rows"].items():
            if name in v:
                per_traj[key[0]].append(v[name]-base["chain"]["rows"][key][name])
        out[name] = _stats(per_traj)
    return out


def compare(runs):
    rows = []
    for (dataset, updates, seed), by_beta in sorted(runs.items()):
        base = by_beta["0"]
        for beta in sorted(by_beta, key=float):
            job = by_beta[beta]
            row = dict(dataset=dataset, updates=updates, seed=seed, beta=beta, folder=job["folder"], chain_report=job["chain"]["path"],
                       registration_sha256=job["report"].get("registration_sha256"),
                       best_step=(job["report"].get("best") or {}).get("step"),
                       weights=job["chain"]["report"]["weights"], minus_direct=within_model(job))
            if beta != "0":
                row["minus_beta0"] = arm_vs_base(job, base)
            rows.append(row)
    return rows


def _f(stat):
    if not stat:
        return "—"
    se = f" ± {stat['se']:.4f}" if stat["se"] is not None else ""
    return f"{stat['mean']:+.4f}{se}（{stat['negative']}/{stat['trajectories']}）"


def markdown(rows):
    names = sorted({n for r in rows for n in r["minus_direct"]}, key=lambda n: (n != "unit", n))
    label = lambda n: "每步 1 周期滚动" if n == "unit" else f"分段链 k={n.split(':')[1]}"
    out = ["# 分段真值监督臂：配对比较", "",
           "16×16 单点、同一批测试窗口逐窗口配对，先轨迹内平均再轨迹间统计；括号里是差为负的轨迹数 / 轨迹数。为负 = 前者更准。",
           "“分段链 k”是训练监督的那条链（2^k 段、段长 T/2^k）；“每步 1 周期滚动”是主评测的 rollout，只在 T = 2^k 时和分段链重合。", "",
           "## 1. 同一模型内：分步减直接预测（T > 1）", "",
           "| 数据集 | 种子 | β | " + " | ".join(label(n) for n in names) + " | 选中的步 |",
           "|---|---|---|" + "---|"*len(names) + "---|"]
    out += [f"| {r['dataset']} | {r['seed']} | {r['beta']} | "
            + " | ".join(_f((r["minus_direct"].get(n) or {}).get("overall")) for n in names) + f" | {r['best_step']} |" for r in rows]
    arm_names = ["direct", *names]
    out += ["", "## 2. 加分段真值的模型减阶梯的模型（β = 0）", "",
            "| 数据集 | 种子 | β | 直接预测 | " + " | ".join(label(n) for n in names) + " |",
            "|---|---|---|---|" + "---|"*len(names)]
    out += [f"| {r['dataset']} | {r['seed']} | {r['beta']} | " + " | ".join(_f(r["minus_beta0"].get(n)) for n in arm_names) + " |"
            for r in rows if "minus_beta0" in r]
    out += ["", "## 3. 同一模型内分步减直接，按时长", ""]
    for r in rows:
        for n in names:
            stats = (r["minus_direct"].get(n) or {}).get("by_duration") or {}
            out.append(f"- {r['dataset']} 种子 {r['seed']} β = {r['beta']}，{label(n)}：" + ", ".join(f"T={t}: {_f(s)}" for t, s in stats.items()))
    out += ["", "选点照阶梯只看验证集上的直接预测，所以这里是“按直接预测选点后的表现”。"]
    out += ["", "各任务的预登记 SHA 不核（β 进预登记，β = 0 的是阶梯那版代码跑的）；除 β 外的变体、查询序列、模型种子、参数匹配、档位配置、"
            "初始权重、λ_t、λ_s、σ_z 和每个窗口的数据来源都已核对相同。"]
    return "\n".join(out)+"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="β=<任务目录>，可写多次")
    p.add_argument("--chain", action="append", required=True, help="β=<tools/segment_chain_eval.py 的报告>，每个 --run 一份")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        rows = compare(load_runs(a.run, a.chain))
    except (ValueError, KeyError) as error:
        p.error(str(error))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/"segment_truth_compare.json").write_text(json.dumps(dict(rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
    (a.output/"SUMMARY.md").write_text(markdown(rows), encoding="utf-8")
    print(f"写好 {a.output}/SUMMARY.md（{len(rows)} 行）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

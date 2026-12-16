"""WMS-c 规划评测的汇总和判定（预登记 docs/segments/WMS-c.md §4，任何规划结果出来之前写定）。

主表：每个环境 × 每个臂的成功率（训练种子平均，96 回合，主代价 ln_l2）。主对比族 = {A1 lf − A3 tf, A1 lf − A6 jepa_wm} × 能跑的环境，
按回合配对 bootstrap（所有种子用同一组重抽的回合），Holm 控制族错误率 0.05；一项对比判“赢”要 Holm 拒绝、差值为正、每个训练种子
各自的差值也为正（“输”对称）。环境要“有信息”（至少一个训练臂显著好于随机动作行）才计入总判定。总判定的五档见 verdict()。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from po_jepa.wms import planning as pl

PRIMARY_COST = "ln_l2"
CONTRASTS = (("lf", "tf"), ("lf", "jepa_wm"))
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20261216
ALPHA = 0.05
MIN_SEEDS = 2


def paired_bootstrap(a: np.ndarray, b: np.ndarray, *, resamples: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> dict:
    """a [Sa, E]、b [Sb, E]（Sa、Sb 是训练种子数，参照行 Sb = 1）：同一回合 e 上的结果，回合是配对单位。
    D = mean_s a − mean_s b（先在种子上平均，再在回合上平均）；重抽 E 个回合（有放回，所有种子同一组下标），
    返回 D、95% 百分位区间、双侧 p = min(1, 2·min(P*(D* ≤ 0), P*(D* ≥ 0)))。区间和 p 只反映回合抽样，以这几个训练好的
    检查点为条件；训练随机性只经 per_seed 的同号要求进入判定（WMS-c.md §4.3）。per_seed 在这里按行号对齐
    （两边种子数相同时）；正式汇总用 per_seed_diffs 按种子编号对齐后覆盖它。"""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or a.shape[1] < 2:
        raise ValueError("need [seeds, episodes] arrays over the same episodes")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("outcomes must be finite")
    per_episode = a.mean(0) - b.mean(0)                     # [E]
    e = per_episode.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, e, size=(resamples, e))
    boot = per_episode[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2*min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0))))
    per_seed = (a - b).mean(1).tolist() if a.shape[0] == b.shape[0] else None
    return {"D": float(per_episode.mean()), "ci95": [float(lo), float(hi)], "p": p, "per_seed": per_seed}


def per_seed_diffs(a: dict, b: dict) -> list:
    """a、b：种子编号 → [E] 结果。只取两边都有的编号（某个种子训练失败时用剩下的），按编号从小到大返回每个种子的 D_s。"""
    common = sorted(set(a) & set(b))
    return [float(np.mean(np.asarray(a[s], dtype=np.float64) - np.asarray(b[s], dtype=np.float64))) for s in common]


def holm(pvalues: dict, alpha: float = ALPHA) -> dict:
    """Holm 逐步下降：按 p 从小到大，第 i 个（从 0 数）和 alpha/(m − i) 比，第一次不拒绝之后全部不拒绝。"""
    keys = sorted(pvalues, key=lambda k: (pvalues[k], str(k)))
    m, out, stop = len(keys), {}, False
    for i, k in enumerate(keys):
        reject = (not stop) and pvalues[k] <= alpha/(m - i)
        stop = stop or not reject
        out[k] = reject
    return out


def contrast_outcome(stat: dict, reject: bool) -> str:
    """赢 / 输 / 不定：Holm 拒绝 + 差值方向 + 每个训练种子同号（种子少于 MIN_SEEDS 时不判赢输）。"""
    seeds = stat["per_seed"]
    if not reject or seeds is None or len(seeds) < MIN_SEEDS:
        return "inconclusive"
    if stat["D"] > 0 and all(s > 0 for s in seeds):
        return "win"
    if stat["D"] < 0 and all(s < 0 for s in seeds):
        return "loss"
    return "inconclusive"


def informative(arms: dict, random_row: np.ndarray, **kw) -> tuple[bool, dict]:
    """环境有信息：至少一个训练臂对随机动作行的配对 bootstrap 95% 区间下界 > 0（不做多重校正）。"""
    stats = {arm: paired_bootstrap(x, random_row, **kw) for arm, x in arms.items()}
    return any(s["ci95"][0] > 0 for s in stats.values()), stats


def verdict(envs: dict) -> str:
    """envs：环境 → {"informative": bool, "outcomes": {(lf, tf): ..., (lf, jepa_wm): ...}}。
    supported：有信息的环境 ≥ 2，其中 ≥ 2 个环境 A1 对两个基线都赢，且任何环境任何对比都没有输；
    partial：没有输，有信息的环境里至少赢一项；not_supported：没有赢也没有输；
    reversed：有输、没有赢；mixed：既有赢又有输；undetermined：没有输，且有信息的环境 < 2（只作描述）。
    检查顺序：先看输（输在任何环境都算，有信息的环境不够也照样判 reversed / mixed，不让“无法判定”盖住输），再看闸门。"""
    infos = [e for e in envs.values() if e["informative"]]
    outcomes = [o for e in envs.values() for o in e["outcomes"].values()]
    wins = [o for e in infos for o in e["outcomes"].values() if o == "win"]
    losses = [o for o in outcomes if o == "loss"]
    both = sum(len(e["outcomes"]) == len(CONTRASTS) and all(o == "win" for o in e["outcomes"].values()) for e in infos)
    if losses and wins:
        return "mixed"
    if losses:
        return "reversed"
    if len(infos) < 2:
        return "undetermined"
    if both >= 2:
        return "supported"
    if wins:
        return "partial"
    return "not_supported"


def wilson(k: float, n: int, z: float = 1.959963984540054) -> list:
    p = k/n
    c = z*math.sqrt(p*(1 - p)/n + z*z/(4*n*n))/(1 + z*z/n)
    m = (p + z*z/(2*n))/(1 + z*z/n)
    return [m - c, m + c]


# ---------------------------------------------------------------- 读结果目录

def outcomes(run: dict, key: str = "success") -> np.ndarray:
    return np.array([float(r[key]) for r in run["episodes"]])


def collect(root: Path, env: str, cost: str = PRIMARY_COST) -> dict:
    """<root>/<env>/<arm>/seed<k>/<cost> 和 <root>/<env>/<random|zero>。缺的臂不收；同一臂各种子的回合表必须一致。"""
    base = Path(root)/env
    arms = {}
    for arm in pl.ARMS:
        seeds = sorted((base/arm).glob(f"seed*/{cost}"), key=lambda p: int(p.parent.name[4:])) if (base/arm).exists() else []
        if seeds:
            arms[arm] = {int(p.parent.name[4:]): pl.read_run(p) for p in seeds}
    refs = {row: pl.read_run(base/row) for row in pl.REFERENCE_ROWS if (base/row/"run.json").exists()}
    seeds_ref = [tuple(r["ep_seed"] for r in run["episodes"]) for runs in arms.values() for run in runs.values()]
    seeds_ref += [tuple(r["ep_seed"] for r in run["episodes"]) for run in refs.values()]
    if len(set(seeds_ref)) > 1:
        raise ValueError(f"{env}: runs use different episode tables")
    return {"arms": arms, "refs": refs}


def _mechanism(runs: dict, block: str, kind: str, key: str) -> dict:
    """种子编号 → [E]：每个回合记录里 record[block][kind][key]。"""
    return {s: np.array([r[block][kind][key] for r in run["episodes"]]) for s, run in runs.items()}


def env_report(found: dict, **kw) -> dict:
    arms = {arm: np.stack([outcomes(runs[s]) for s in sorted(runs)]) for arm, runs in found["arms"].items()}
    by_seed = {arm: {s: outcomes(runs[s]) for s in runs} for arm, runs in found["arms"].items()}
    table = {}
    for arm, x in arms.items():
        k, n = float(x.sum()), x.size
        table[arm] = {"success": k/n, "wilson95": wilson(k, n), "seeds": x.shape[0],
                      "per_seed": x.mean(1).tolist(),
                      "position_diff": float(np.mean([outcomes(found["arms"][arm][s], "position_diff")
                                                      for s in sorted(found["arms"][arm])]))}
    for row, run in found["refs"].items():
        x = outcomes(run)
        table[row] = {"success": float(x.mean()), "wilson95": wilson(float(x.sum()), x.size), "seeds": 1}
    report = {"table": table, "contrasts": {}, "informative": False, "vs_random": None}
    if "random" in found["refs"] and arms:
        report["informative"], report["vs_random"] = informative(arms, outcomes(found["refs"]["random"])[None], **kw)
    for a, b in CONTRASTS:
        if a in arms and b in arms:
            stat = paired_bootstrap(arms[a], arms[b], **kw)
            stat["per_seed"] = per_seed_diffs(by_seed[a], by_seed[b])     # 按种子编号对齐（§4.2）
            report["contrasts"][f"{a}-{b}"] = stat
    # 次要读数（§4.6，不进判定、不做多重校正）：共同动作下的动力学误差（主机制读数）和自选动作下的误差，越小越好；
    # 这里报 D = A1 − 基线，区间整体 < 0 才算 A1 显著更准。
    mech = {}
    for kind in pl.COSTS:
        for block, key in (("common_action", "predicted_to_reached"), ("mechanism", "predicted_to_reached")):
            vals = {arm: _mechanism(runs, block, kind, key) for arm, runs in found["arms"].items()}
            for a, b in CONTRASTS:
                if a in vals and b in vals:
                    sa, sb = vals[a], vals[b]
                    mech[f"{block}/{kind}/{a}-{b}"] = paired_bootstrap(np.stack([sa[s] for s in sorted(sa)]),
                                                                        np.stack([sb[s] for s in sorted(sb)]), **kw)
            for arm, v in vals.items():
                mech[f"{block}/{kind}/{arm}/mean"] = float(np.mean([v[s].mean() for s in v]))
    report["mechanism"] = mech
    return report


def summarize(root: Path, envs=tuple(sorted(pl.ev.ENVS)), cost: str = PRIMARY_COST) -> dict:
    reports = {}
    for env in envs:
        if (Path(root)/env).exists():
            reports[env] = env_report(collect(root, env, cost))
    family = {(env, c): r["contrasts"][c]["p"] for env, r in reports.items() for c in r["contrasts"]}
    rejected = holm(family)
    for (env, c), rej in rejected.items():
        stat = reports[env]["contrasts"][c]
        stat["holm_reject"] = rej
        stat["outcome"] = contrast_outcome(stat, rej)
    judged = {env: {"informative": r["informative"],
                    "outcomes": {c: s["outcome"] for c, s in r["contrasts"].items()}} for env, r in reports.items()}
    return {"cost": cost, "family_size": len(family), "envs": reports, "verdict": verdict(judged)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m po_jepa.wms.planning_report")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--cost", default=PRIMARY_COST, choices=pl.COSTS)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    report = summarize(a.root, cost=a.cost)
    text = json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

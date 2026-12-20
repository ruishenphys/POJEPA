"""WMS-c 规划评测的汇总和判定（预登记 docs/segments/WMS-c.md §4，任何规划结果出来之前写定）。

主表：每个环境 × 每个臂的成功率（训练种子平均，96 回合，主代价 ln_l2）。主对比族 = {A1 lf − A3 tf, A1 lf − A6 jepa_wm} × 能跑的环境，
按回合配对 bootstrap（所有种子用同一组重抽的回合），Holm 控制族错误率 0.05；一项对比判“赢”要 Holm 拒绝、差值为正、每个训练种子
各自的差值也为正（“输”对称）。环境要“有信息”（至少一个训练臂显著好于随机动作行）才计入总判定。总判定的五档见 verdict()。
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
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


def seed_contrast(a: dict, b: dict, **kw) -> dict:
    """两个训练臂的配对比较。a、b：种子编号 → [E]。池化估计和区间按各臂自己的种子平均（paired_bootstrap），
    per_seed 按种子编号对齐（per_seed_diffs），并列出对齐用的编号。主对比之外的所有臂间对比都用它（Codex WMS-c1-fix1 R5、
    WMS-c1-fix2 F3）。"""
    stat = paired_bootstrap(np.stack([a[s] for s in sorted(a)]), np.stack([b[s] for s in sorted(b)]), **kw)
    return {**stat, "per_seed": per_seed_diffs(a, b), "per_seed_ids": sorted(set(a).intersection(b))}


def per_seed_diffs(a: dict, b: dict) -> list:
    """a、b：种子编号 → [E] 结果。只取两边都有的编号（某个种子训练失败时用剩下的），按编号从小到大返回每个种子的 D_s。"""
    common = sorted(set(a) & set(b))
    return [float(np.mean(np.asarray(a[s], dtype=np.float64) - np.asarray(b[s], dtype=np.float64))) for s in common]


def ratio_bootstrap(num: np.ndarray, den: np.ndarray, *, resamples: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> dict:
    """num、den [S, E]（或 [E]），都非负：R = Σ_e mean_s num / Σ_e mean_s den，按回合重抽（分子分母同一组下标）给 95% 区间。
    用在换动作相对误差上：分母是真实差分的大小，逐回合可能是 0（两串动作到了同一个终点），所以比的是总量之比。
    重抽到分母总量为 0 时这次的比值记成 +∞，不丢掉（丢掉会让区间偏窄）；区间端点取“下端向下、上端向上”的次序统计量，
    不做插值。zero_denominator_fraction 是这类重抽的比例，超过 2.5% 上界就是 +∞。总分母为 0 时不可估计：
    estimable = False，R 和区间都是 None，不抛异常（同一份报告里的主判定照常输出）。"""
    n = np.atleast_2d(np.asarray(num, dtype=np.float64)).mean(0)
    d = np.atleast_2d(np.asarray(den, dtype=np.float64)).mean(0)
    if n.shape != d.shape or n.shape[0] < 2 or not (np.isfinite(n).all() and np.isfinite(d).all()) or (n < 0).any() or (d < 0).any():
        raise ValueError("need finite, non-negative per-episode numerators and denominators over the same episodes")
    if d.sum() <= 0:
        return {"R": None, "ci95": None, "estimable": False, "zero_denominator_fraction": 1.0}
    idx = np.random.default_rng(seed).integers(0, n.shape[0], size=(resamples, n.shape[0]))
    num_b, den_b = n[idx].sum(1), d[idx].sum(1)
    zero = den_b <= 0
    boot = np.where(zero, np.inf, num_b/np.where(zero, 1.0, den_b))
    lo = float(np.percentile(boot, 2.5, method="lower"))
    hi = float(np.percentile(boot, 97.5, method="higher"))
    return {"R": float(n.sum()/d.sum()), "ci95": [lo, hi], "estimable": True, "zero_denominator_fraction": float(zero.mean())}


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


SHA256 = re.compile(r"[0-9a-f]{64}")
OPTIONAL_SOURCES = ("src/po_jepa/encoders.py",)   # ENC21 合入前不存在，记 null


def _sha(x) -> bool:
    return isinstance(x, str) and SHA256.fullmatch(x) is not None


def check_head(env: str, name: str, head: dict) -> None:
    """每次运行自己的元数据先过格式验收，再做跨运行比较（相同的坏值不能当成“一致”放行）。Codex WMS-c1-fix2 F1。
    CEM 必须是预登记的上游配置；上游提交必须是 13cf1d9；源码清单必须正好是 planning.SOURCES，值是 SHA（只有
    OPTIONAL_SOURCES 可以是 null）；任务身份里的摘要必须是 SHA。"""
    if head.get("cem") != dataclasses.asdict(pl.UPSTREAM_CEM):
        raise ValueError(f"{env}/{name}: CEM 配置不是预登记的上游配置")
    if head.get("upstream_commit") != pl.ev.UPSTREAM_COMMIT:
        raise ValueError(f"{env}/{name}: 上游提交不是 {pl.ev.UPSTREAM_COMMIT}")
    sources = head.get("sources")
    if not isinstance(sources, dict) or set(sources) != set(pl.SOURCES) or not all(
            _sha(v) or (v is None and k in OPTIONAL_SOURCES) for k, v in sources.items()):
        raise ValueError(f"{env}/{name}: 源码清单不完整或 SHA 格式不对")
    task = head.get("task")
    if not (isinstance(task, dict) and task.get("goal_source") == pl.ev.get(env).goal_source):
        raise ValueError(f"{env}/{name}: run.json 没有记有效的任务身份")
    if task["goal_source"] == "dset" and not (all(_sha(task.get(k)) for k in ("val_npz_sha256", "shapes_sha256", "draws_sha256"))
                                              and (task.get("shapes_source") == "all-T" or _sha(task.get("shapes_source")))):
        raise ValueError(f"{env}/{name}: Push-T 运行没有记 val 数据、形状表和抽样的身份（SHA）")


STATE_TOLERANCE = 1e-6      # 不同运行在同一回合上的起点、目标状态必须相同（容许跨机器的浮点末位差）


def _same(values: dict, what: str, env: str) -> None:
    """values：运行名 → 值；必须全部相同。"""
    kinds = {}
    for name, v in values.items():
        kinds.setdefault(json.dumps(v, sort_keys=True, ensure_ascii=False), []).append(name)
    if len(kinds) > 1:
        groups = " | ".join(", ".join(sorted(names)) for names in kinds.values())
        raise ValueError(f"{env}: runs disagree on {what}: {groups}")


def check_protocol(env: str, cost: str, arms: dict, disabled: dict, refs: dict) -> None:
    """汇总前的验收（read_run 已经核过每次运行内部的一致性和标准回合表）：目录位置和 run.json 一致；所有运行用同一个
    CEM 配置、上游提交、源文件、任务数据；训练臂用同一个编码器、同一档模型规模和训练步数、同一份训练源码和标定（WMS-b 身份里的 sources_sha256、
    calibration_sha256）、同一个 LN eps，检查点不重复；
    干预运行和主运行是同一个检查点；每个回合的起点和目标在所有运行里相同。任何一条不满足都不汇总。"""
    runs = {f"{row}": run for row, run in refs.items()}
    trained = {}
    for group, leaf, actions in ((arms, cost, "own"), (disabled, f"{cost}-actzero", "zero")):
        for arm, by in group.items():
            for seed, run in by.items():
                name = f"{arm}/seed{seed}/{leaf}"
                head, ident = run["head"], run["head"].get("identity") or {}
                model = ident.get("model") or {}
                if head.get("actions") != actions or head.get("cost") != cost:
                    raise ValueError(f"{env}/{name}: run.json 记的 actions、cost 和目录名对不上")
                if head.get("row") != arm or ident.get("row") != arm:                    # Codex WMS-c1-fix1 R3
                    raise ValueError(f"{env}/{name}: run.json 记的行和目录名对不上")
                if not (isinstance(head.get("eps"), float) and math.isfinite(head["eps"]) and head["eps"] > 0):
                    raise ValueError(f"{env}/{name}: run.json 没有记有效的 LN eps")
                if not all(isinstance(model.get(k), int) and not isinstance(model.get(k), bool) for k in ("seed", "updates")) \
                        or not all(isinstance(model.get(k), str) and model.get(k) for k in ("encoder", "scale")):
                    raise ValueError(f"{env}/{name}: run.json 的模型身份缺编码器、规模档或训练步数")
                if not (isinstance(ident.get("encoder"), dict) and ident["encoder"]):
                    raise ValueError(f"{env}/{name}: run.json 没有记规划用的编码器身份")
                if not pl.same_encoder(ident["encoder"], model.get("encoder_identity")):  # Codex WMS-c1-fix1 R2
                    raise ValueError(f"{env}/{name}: 规划用的编码器和检查点训练时的编码器不同（或没有登记）")
                if ident.get("train_seed") != seed or model.get("seed") != seed or model.get("arm") != arm or model.get("env") != env:
                    raise ValueError(f"{env}/{name}: run.json 记的臂、训练种子或训练环境和目录名对不上")
                if not model.get("checkpoint_sha256") or not ident.get("encoder"):
                    raise ValueError(f"{env}/{name}: run.json 没有记检查点或编码器身份")
                if not all(_sha(model.get(k)) for k in ("sources_sha256", "calibration_sha256", "checkpoint_sha256")):
                    raise ValueError(f"{env}/{name}: run.json 没有记训练源码、标定或检查点的 SHA")     # 缺了或格式不对都不放行
                runs[name] = trained[name] = run
    for row, run in refs.items():
        head = run["head"]
        if head.get("row") != row or (head.get("identity") or {}).get("row") != row:
            raise ValueError(f"{env}/{row}: run.json 记的行和目录名对不上")
        if any(k not in head or head[k] is not None for k in ("cost", "actions", "eps")):   # 参照行不看模型，这三项必须是空
            raise ValueError(f"{env}/{row}: 参照行的 cost、actions、eps 必须是 null")
    for name, run in runs.items():
        check_head(env, name, run["head"])
    for name, run in runs.items():
        if run["head"].get("env") != env:
            raise ValueError(f"{env}/{name}: run.json 记的环境是 {run['head'].get('env')}")
    for key in ("cem", "upstream_commit", "sources", "task", "episode_table_sha256"):
        _same({n: r["head"].get(key) for n, r in runs.items()}, key, env)
    _same({n: r["head"].get("eps") for n, r in trained.items()}, "eps", env)
    _same({n: r["head"]["identity"]["encoder"] for n, r in trained.items()}, "encoder identity", env)
    for key in ("encoder", "scale", "updates", "sources_sha256", "calibration_sha256"):      # 三臂同一份训练代码、同一份标定
        _same({n: r["head"]["identity"]["model"].get(key) for n, r in trained.items()}, f"model {key}", env)
    main = {(arm, seed): run["head"]["identity"]["model"]["checkpoint_sha256"] for arm, by in arms.items() for seed, run in by.items()}
    if len(set(main.values())) != len(main):
        raise ValueError(f"{env}: two (arm, seed) directories hold the same checkpoint")
    for arm, by in disabled.items():
        for seed, run in by.items():
            if (arm, seed) not in main:                                                # Codex WMS-c1-fix1 R4
                raise ValueError(f"{env}/{arm}/seed{seed}: an action-disabled run without its main run")
            if run["head"]["identity"]["model"]["checkpoint_sha256"] != main[(arm, seed)]:
                raise ValueError(f"{env}/{arm}/seed{seed}: the action-disabled run used a different checkpoint than the main run")
    names = sorted(runs)
    for key in ("init_state", "goal_state"):
        ref = [np.asarray(r[key], dtype=np.float64) for r in runs[names[0]]["episodes"]]
        for name in names[1:]:
            for i, r in enumerate(runs[name]["episodes"]):
                x = np.asarray(r[key], dtype=np.float64)
                if x.shape != ref[i].shape or not np.allclose(x, ref[i], rtol=0, atol=STATE_TOLERANCE):
                    raise ValueError(f"{env}: {name} and {names[0]} differ in {key} at episode {i}")


def collect(root: Path, env: str, cost: str = PRIMARY_COST) -> dict:
    """<root>/<env>/<arm>/seed<k>/<cost>、<root>/<env>/<random|zero|blind>，以及动作失效干预 <arm>/seed<k>/<cost>-actzero。
    缺的臂不收。每次运行先过 read_run 的验收，再过 check_protocol 的跨运行验收。"""
    base = Path(root)/env

    def by_seed(arm: str, leaf: str) -> dict:
        found = sorted((base/arm).glob(f"seed*/{leaf}"), key=lambda p: int(p.parent.name[4:])) if (base/arm).exists() else []
        return {int(p.parent.name[4:]): pl.read_run(p) for p in found}
    arms = {arm: runs for arm in pl.ARMS if (runs := by_seed(arm, cost))}
    disabled = {arm: runs for arm in pl.ARMS if (runs := by_seed(arm, f"{cost}-actzero"))}
    refs = {row: pl.read_run(base/row) for row in pl.REFERENCE_ROWS if (base/row/"run.json").exists()}
    check_protocol(env, cost, arms, disabled, refs)
    return {"arms": arms, "refs": refs, "disabled": disabled}


def _mechanism(runs: dict, block: str, kind: str, key: str) -> dict:
    """种子编号 → [E]：每个回合记录里 record[block][kind][key]。"""
    return {s: np.array([r[block][kind][key] for r in run["episodes"]]) for s, run in runs.items()}


def secondary(found: dict, arms: dict, **kw) -> dict:
    """§4.6 第 1、7 条（不进判定、不做多重校正）：终点位置差（Push-T 另有角差）的臂间配对比较，越小越好；
    A3 对 A6、各臂对 zero 行的成功率差；CEM 每轮最小代价的平均曲线和截断计数。"""
    out = {"success": {}, "cem": {}}
    keys = ["position_diff"] + (["angle_diff"] if all("angle_diff" in r for runs in found["arms"].values()
                                                       for run in runs.values() for r in run["episodes"]) and found["arms"] else [])
    def contrast(found_a: dict, found_b: dict, key: str = "success") -> dict:
        return seed_contrast({s: outcomes(r, key) for s, r in found_a.items()},
                             {s: outcomes(r, key) for s, r in found_b.items()}, **kw)
    for key in keys:
        vals = {arm: np.stack([outcomes(runs[s], key) for s in sorted(runs)]) for arm, runs in found["arms"].items()}
        out[key] = {**{arm: float(v.mean()) for arm, v in vals.items()},
                    **{f"{a}-{b}": contrast(found["arms"][a], found["arms"][b], key) for a, b in CONTRASTS
                       if a in vals and b in vals}}
    if "tf" in arms and "jepa_wm" in arms:
        out["success"]["tf-jepa_wm"] = contrast(found["arms"]["tf"], found["arms"]["jepa_wm"])
    if "zero" in found["refs"]:
        zero = outcomes(found["refs"]["zero"])[None]
        out["success"].update({f"{arm}-zero": paired_bootstrap(x, zero, **kw) for arm, x in arms.items()})
    for arm, runs in found["arms"].items():
        curves = np.array([[rd["min_cost"] for rd in r["cem_rounds"]] for run in runs.values() for r in run["episodes"]])
        out["cem"][arm] = {"min_cost_by_round": curves.mean(0).tolist(),
                           "clipped_values": int(sum(r["clipped_values"] for run in runs.values() for r in run["episodes"]))}
    return out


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
                    mech[f"{block}/{kind}/{a}-{b}"] = seed_contrast(vals[a], vals[b], **kw)
            for arm, v in vals.items():
                mech[f"{block}/{kind}/{arm}/mean"] = float(np.mean([v[s].mean() for s in v]))
    report["mechanism"] = mech
    report["secondary"] = secondary(found, arms, **kw)
    # 动作对照（§4.6 第 3、4 条，不进判定、不做多重校正）
    actions = {"vs_blind": None, "blind_vs_random": None, "disabled_equals_blind": {}, "swap": {}}
    if "blind" in found["refs"]:
        blind = outcomes(found["refs"]["blind"])[None]
        actions["vs_blind"] = {arm: paired_bootstrap(x, blind, **kw) for arm, x in arms.items()}
        if "random" in found["refs"]:
            actions["blind_vs_random"] = paired_bootstrap(blind, outcomes(found["refs"]["random"])[None], **kw)
        plans = [r["plan_model_units"] for r in found["refs"]["blind"]["episodes"]]
        for arm, runs in found.get("disabled", {}).items():
            # 干预核对：真检查点在动作置零下规划出来的计划必须和 blind 行逐位相同
            actions["disabled_equals_blind"][arm] = {s: [r["plan_model_units"] for r in run["episodes"]] == plans
                                                     for s, run in sorted(runs.items())}
    for kind in pl.COSTS:
        vals = {arm: {q: _mechanism(runs, "action_swap", kind, q) for q in ("error", "real_diff", "pred_diff")}
                for arm, runs in found["arms"].items()}
        stack = lambda v: np.stack([v[s] for s in sorted(v)])          # noqa: E731
        for arm, v in vals.items():
            # 相对误差 = 误差总量 / 真实差分总量：不看动作的模型恰好是 1，完全预测对是 0。响应幅度 = 预测差分 / 真实差分。
            actions["swap"][f"{kind}/{arm}"] = {"relative_error": ratio_bootstrap(stack(v["error"]), stack(v["real_diff"]), **kw),
                                                "response_ratio": ratio_bootstrap(stack(v["pred_diff"]), stack(v["real_diff"]), **kw),
                                                "error_mean": float(stack(v["error"]).mean())}
        for a, b in CONTRASTS:
            if a in vals and b in vals:
                actions["swap"][f"{kind}/{a}-{b}"] = seed_contrast(vals[a]["error"], vals[b]["error"], **kw)
    report["actions"] = actions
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
    return {"cost": cost, "family_size": len(family), "envs": reports, "verdict": verdict(judged),
            "report_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}      # 汇总代码自己的留痕


def json_safe(x):
    """写 JSON 前把无界的区间端点写成字符串 "+inf"、"-inf"（严格 JSON 没有 Infinity）；不可估计仍是 null，两者分开。
    NaN 不应出现，出现就报错。Codex WMS-c1-fix1 R6。"""
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        if math.isnan(x):
            raise ValueError("NaN in the planning report")
        return "+inf" if x == math.inf else "-inf" if x == -math.inf else float(x)
    return x


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m po_jepa.wms.planning_report")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--cost", default=PRIMARY_COST, choices=pl.COSTS)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    report = summarize(a.root, cost=a.cost)
    text = json.dumps(json_safe(report), ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

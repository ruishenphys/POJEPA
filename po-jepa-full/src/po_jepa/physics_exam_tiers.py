"""PEXAM4：物理考卷规格 §12（2026-12-16 第二次更正）——及格线按物理后果分档，主结论改分项主表。只评测，不碰任何模型。

规格书：项目文件夹 unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §12（与 §1–§11 冲突处以 §12 为准）。

本模块只放和数据无关的纯数值部分，供各场景的判分脚本调用：
1. 相对物理后果 D（§12.1）：D(ℓ) = Σ_w d_w(ℓ) / Σ_w m_w，Q-main 的 d_w = ‖y^ℓ_w − y_w‖、m_w = ‖y_w − y_s‖；
   Q-cf 的 d_w = ‖(y^ℓ(u′) − y^ℓ(u)) − (y(u′) − y(u))‖、m_w = ‖y(u′) − y(u)‖。全在仿真器的读数目标空间里，不经读卷器。
2. 三档及格线 θ_k（§12.2）：每个方向的 (D_j(p), e*_j(p)) 曲线前面补 (0, 0)，按 p 从小到大找第一个跨过 r_k 的相邻点对，
   e* 关于 D 线性插值；θ_k = 够得着的方向上的中位数（少于 8 个方向够得着 → 无定义）；重采样里无定义超过 5% → 不稳定。
3. 逐档准入（§12.4）：V1 第二条（θ_k 的 95% 下界 > 0）、V3（四种捷径 e* − θ_k 的 95% 下界 > 0）、V9（θ_轻 ≤ θ_中 ≤ θ_重）。
4. 过档检验（§12.5）：一格 p = 重采样里 e* − θ_k ≥ 0 的比例；一项（维度，场景）的 p = 准入格子 p 的最大值（交并检验）；
   Holm 校正（族 α = 0.05）。相对比较按维度，各维度 p 一起 Holm。
"""
from __future__ import annotations

import math

import numpy as np

TIERS = (("light", .05), ("medium", .15), ("heavy", .30))      # 规格 §12.2：轻、中（主及格线）、重
MAIN_TIER = "medium"
MIN_REACH = 8              # 规格 §12.2：16 个方向里至少 8 个够得着
MAX_UNDEFINED = .05        # 规格 §12.2：重采样里 θ_k 无定义的比例上限
ALPHA = .05
SEEDS = 3                  # 规格 §6.1、§12.5：三个种子分别判
DIMENSIONS = ("accuracy", "causal", "temporal", "spatial", "mechanism")   # 规格 §12.5 的五个维度
DIMENSION_NAMES = {"accuracy": "物理准确性", "causal": "因果响应", "temporal": "时间泛化", "spatial": "空间泛化",
                   "mechanism": "机制检验"}
CAP = 2.                   # 规格 §6.2：每格 e* 截到 2（维度分数、辅助总分）


# —— §12.1 物理后果 ——

def consequences(law_y, true_y, start_y=None, readout="main"):
    """窗口级物理后果和运动幅度。
    readout="main"：law_y [W, L, NT, y]（定律在动作 u 下的读数目标），true_y [W, NT, y]，start_y [W, y]
      → d [W, L, NT] = ‖law_y − true_y‖，m [W, NT] = ‖true_y − start_y‖。
    readout="cf"：law_y [W, 2, L, NT, y]（u、u′），true_y [W, 2, NT, y] → d = ‖Δ^ℓ − Δ‖，m = ‖Δ‖，Δ = y(u′) − y(u)。"""
    law_y = np.asarray(law_y, np.float64); true_y = np.asarray(true_y, np.float64)
    if readout == "main":
        if start_y is None:
            raise ValueError("Q-main needs the start targets y_s")
        d = np.linalg.norm(law_y-true_y[:, None], axis=-1)
        m = np.linalg.norm(true_y-np.asarray(start_y, np.float64)[:, None], axis=-1)
        return d, m
    if readout == "cf":
        dl = law_y[:, 1]-law_y[:, 0]; dt = true_y[:, 1]-true_y[:, 0]
        return np.linalg.norm(dl-dt[:, None], axis=-1), np.linalg.norm(dt, axis=-1)
    raise ValueError(readout)


def relative_consequence(d, m, idx=None):
    """D = Σ_w d_w / Σ_w m_w over the windows idx（可重复，重采样用）。d [W, ...]，m [W] → [...]；Σ m = 0 → nan。"""
    d = np.asarray(d, np.float64); m = np.asarray(m, np.float64)
    if idx is not None:
        d = d[idx]; m = m[idx]
    den = m.sum()
    return d.sum(0)/den if den > 0 else np.full(d.shape[1:], np.nan)


# —— §12.2 三档 θ_k ——

def interpolate_tier(D, E, r):
    """D, E [..., P]：一个方向在剂量 p_1 < … < p_P 上的相对后果和 e*（p = 0 的 (0, 0) 由这里补上）。
    返回 [...] 的 e*(r)：按 p 从小到大第一个 D_a < r ≤ D_b 的点对上 e* 关于 D 线性插值；够不着或有 nan → nan。"""
    D = np.asarray(D, np.float64); E = np.asarray(E, np.float64)
    z = np.zeros(D.shape[:-1]+(1,))
    Dc = np.concatenate([z, D], -1); Ec = np.concatenate([z, E], -1)
    cross = (Dc[..., :-1] < r) & (Dc[..., 1:] >= r)
    has = cross.any(-1)
    i = np.argmax(cross, -1)                                  # 第一个跨点（has 为假时无意义）
    take = lambda a, k: np.take_along_axis(a, k[..., None], -1)[..., 0]
    Da, Db = take(Dc, i), take(Dc, i+1); Ea, Eb = take(Ec, i), take(Ec, i+1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = Ea+(r-Da)/(Db-Da)*(Eb-Ea)
    # 曲线上（到跨点为止）有 nan 的不算够得着
    bad = ~np.isfinite(out)
    return np.where(has & ~bad, out, np.nan)


def tier_theta(D, E, r, min_reach=MIN_REACH):
    """D, E [..., J, P] → (θ [...], 够得着的方向数 [...])：够得着的方向少于 min_reach 时 θ = nan。"""
    v = interpolate_tier(D, E, r)
    n = np.isfinite(v).sum(-1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isfinite(v), v, np.nan), -1) if v.size else np.full(v.shape[:-1], np.nan)
    return np.where(n >= min_reach, med, np.nan), n


def cell_tiers(est_dir, B_dir, D_dir, Db_dir, tiers=TIERS):
    """一格（一个读数、一个 T）的三档及格线。
    est_dir [J, P]、B_dir [R, J, P]：方向定律的 e*（点估计、重采样）；D_dir [J, P]、Db_dir [R, J, P]：相对后果。
    返回 {tier: dict(r, theta, theta_b [R], ci, reach, undefined_frac, defined)}。"""
    out = {}
    for name, r in tiers:
        th, n = tier_theta(D_dir, est_dir, r)
        thb, _ = tier_theta(Db_dir, B_dir, r)
        und = float(np.mean(~np.isfinite(thb))) if thb.size else 1.
        point = bool(np.isfinite(th)); stable = bool(und <= MAX_UNDEFINED)
        ok = point and stable
        ci = [float(np.nanpercentile(thb, 2.5)), float(np.nanpercentile(thb, 97.5))] if np.isfinite(thb).any() else [math.nan]*2
        out[name] = dict(r=r, theta=float(th), theta_b=thb, ci=ci, reach=int(n), undefined_frac=und, point_defined=point,
                         stable=stable, defined=ok)
    return out


def tier_admission(tiers, sc_est, sc_B):
    """规格 §12.4 的逐档检验。tiers：cell_tiers 的结果；sc_est {捷径: e*}，sc_B {捷径: [R]}（四种捷径）。
    返回 {tier: dict(resolved（V1 第二条）, V3 {捷径: (lo, fails)}, V3_pass, V9, admitted_tier)}；admitted_tier 只含本模块的
    逐档条件，V1 第一条、V2、V6、V8 由调用方合上。"""
    # V9 checks every tier whose POINT estimate is defined, stable in the resamples or not (Codex PEXAM4 #5)
    th = {k: v["theta"] for k, v in tiers.items() if v.get("point_defined", math.isfinite(v["theta"]))}
    order = [k for k, _ in TIERS if k in th]
    v9 = all(th[a] <= th[b] for a, b in zip(order, order[1:]))
    out = {}
    for k, t in tiers.items():
        res = bool(t["defined"] and t["ci"][0] > 0)
        v3 = {}
        for n, e in sc_est.items():
            dd = np.asarray(sc_B[n], np.float64)-t["theta_b"]
            lo = float(np.nanpercentile(dd, 2.5)) if np.isfinite(dd).any() else math.nan
            v3[n] = dict(estar=float(e), minus_theta_lo=lo, fails_as_required=bool(math.isfinite(lo) and lo > 0))
        v3p = bool(v3) and all(x["fails_as_required"] for x in v3.values())
        out[k] = dict(resolved=res, V3=v3, V3_pass=v3p, V9=bool(v9), admitted_tier=bool(t["defined"] and res and v3p and v9))
    return out


def v6_tier_agreement(per_T, tau_ok):
    """规格 §12.4 V6（逐档）。per_T {T: (base_same {项: bool}, main_adm, second_adm)}：base_same 是 V1 第一条、V2 两读卷器
    是否一致（None 的项不计）；main_adm / second_adm 是 tier_admission 的结果。一致率的分母里每档的“可判”和“V3”是两项
    （Codex PEXAM4 #1）；某档的格子 V6 通过要：整体一致率 ≥ 90% 且 τ_d 通过、这一格 base 一致、该档两项都一致。"""
    agree = []; per = {}
    for T, (base, m, sec) in per_T.items():
        tiers = {}
        for k, x in m.items():
            y = sec.get(k) if sec else None
            rs = y is not None and x["resolved"] == y["resolved"]; vs = y is not None and x["V3_pass"] == y["V3_pass"]
            tiers[k] = bool(rs and vs); agree += [bool(rs), bool(vs)]
        agree += [bool(v) for v in base.values()]
        per[T] = dict(base_same=all(base.values()), tier_same=tiers)
    frac = float(np.mean(agree)) if agree else math.nan
    overall = bool(agree and frac >= .9 and tau_ok)
    for T in per:
        per[T]["cell_pass"] = {k: bool(overall and per[T]["base_same"] and s_) for k, s_ in per[T]["tier_same"].items()}
    return dict(agree_frac=frac, tau_pass=bool(tau_ok), pass_=overall, cells=per)


# —— §12.5 过档检验、Holm、分项主表 ——

def cell_pass(e_est, e_B, theta, theta_b):
    """模型一格过第 k 档：e* − θ_k 的单侧 95% 上界 ≤ 0（θ_k 在每次重采样里一起重算）。返回 dict(diff, upper, p, pass_)。"""
    eB = np.asarray(e_B, np.float64); tB = np.asarray(theta_b, np.float64)
    # the model's own errors must be finite and paired with the theta draws (Codex PEXAM4 #2); only theta may be undefined in
    # a few resamples (spec §12.2, at most MAX_UNDEFINED), and those draws are dropped
    if (eB.shape != tB.shape or eB.size == 0 or not math.isfinite(e_est) or not np.isfinite(eB).all()
            or not math.isfinite(theta) or np.mean(~np.isfinite(tB)) > MAX_UNDEFINED):
        return dict(diff=math.nan, upper=math.nan, p=1., pass_=False, valid=False)
    dd = (eB-tB)[np.isfinite(tB)]
    up = float(np.percentile(dd, 95))
    return dict(diff=float(e_est-theta), upper=up, p=float(np.mean(dd >= 0)), pass_=bool(up <= 0), valid=True)


def holm(pvals, alpha=ALPHA):
    """Holm 逐步校正：pvals {键: p} → {键: 是否通过}。"""
    keys = sorted(pvals, key=lambda k: (pvals[k], str(k)))
    m = len(keys); out = {k: False for k in keys}
    for i, k in enumerate(keys):
        if pvals[k] <= alpha/(m-i):
            out[k] = True
        else:
            break
    return out


def entry_test(cells):
    """一项（维度，场景）在一档的交并检验。cells：[cell_pass 的结果]（只放这一档准入的格子）。
    返回 dict(n_cells, p, all_cells_pass)；没有准入格子 → n_cells = 0、p = nan（不能判）。"""
    if not cells:
        return dict(n_cells=0, p=math.nan, all_cells_pass=None)
    p = max(float(c["p"]) for c in cells)
    if not math.isfinite(p) or any(c.get("valid") is False for c in cells):
        return dict(n_cells=len(cells), p=1., all_cells_pass=False)
    return dict(n_cells=len(cells), p=p, all_cells_pass=all(c["pass_"] for c in cells))


def main_table(entries, alpha=ALPHA):
    """分项主表的一档：entries {(维度, 场景): [cell_pass 结果]} → {(维度, 场景): dict(verdict, p, n_cells, holm)}。
    verdict ∈ {"pass", "fail", "not_judgeable"}；Holm 的族 = 这一档全部有准入格子的项（规格 §12.5）。
    一项“过”要三条同时成立：每个准入格子的单侧上界 ≤ 0、交并 p 经 Holm 通过（其余项一起校正）。"""
    tests = {k: entry_test(v) for k, v in entries.items()}
    fam = {k: t["p"] for k, t in tests.items() if t["n_cells"] > 0}
    h = holm(fam, alpha)
    out = {}
    for k, t in tests.items():
        if t["n_cells"] == 0:
            out[k] = dict(verdict="not_judgeable", p=math.nan, n_cells=0, holm=None)
        else:
            ok = bool(t["all_cells_pass"] and h[k])
            out[k] = dict(verdict="pass" if ok else "fail", p=t["p"], n_cells=t["n_cells"], holm=h[k])
    return out


def seeds_verdict(per_seed):
    """三个种子分别判，三个都“pass”才写“pass”；有任一“not_judgeable”且没有“fail” → “not_judgeable”。"""
    v = list(per_seed)
    if len(v) != SEEDS:                    # exactly the three registered seeds (Codex PEXAM4 #3)
        return "not_judgeable"
    if all(x == "pass" for x in v):
        return "pass"
    if any(x == "fail" for x in v):
        return "fail"
    return "not_judgeable"


def dimension_score(cell_estars, cap=CAP):
    """维度分数：准入（中档）格子的 e* 截到 cap 后等权平均；没有格子 → nan。"""
    v = [min(float(e), cap) for e in cell_estars if math.isfinite(e)]
    return float(np.mean(v)) if v else math.nan


def contrast(delta_seed, delta_pooled_b, alpha=ALPHA):
    """相对比较（规格 §12.5）：delta_seed {维度: [三个种子的 Δ 点估计]}，delta_pooled_b {维度: [R] 合并三种子的重采样 Δ}。
    Holm 的族固定为 DIMENSIONS 五维（Codex PEXAM4 #4）：缺的、未验卷的或数值无效的维度记 p = 1、不能判，占着族里的位置。
    维度胜出 ⇔ 正好三个种子、Δ 都有限且 < 0，重采样全部有限，且 p = mean(Δ_b ≥ 0) 经五维 Holm 通过。"""
    p = {}; valid = {}
    for k in DIMENSIONS:
        b = np.asarray(delta_pooled_b.get(k, []), np.float64); sd = [float(x) for x in delta_seed.get(k, [])]
        ok = b.size > 0 and bool(np.isfinite(b).all()) and len(sd) == SEEDS and all(math.isfinite(x) for x in sd)
        valid[k] = ok
        p[k] = float(np.mean(b >= 0)) if ok else 1.
    h = holm(p, alpha)
    return {k: dict(p=p[k], holm=h[k], judgeable=valid[k],
                    seeds_negative=bool(valid[k] and all(x < 0 for x in delta_seed[k])),
                    win=bool(valid[k] and h[k] and all(x < 0 for x in delta_seed[k]))) for k in DIMENSIONS}


# —— 规格 §13（PEXAM5）：泛化档（组合留出、分布外）的描述性比较和分层 ——

def tier_contrast(err_id, err_ood, groups_id, groups_ood, reps=2000, seed=20261215):
    """规格 §13.3：一格的 e*_OOD / e*_ID 和 e*_OOD − e*_ID（只作描述，不卡过线）。
    err_id、err_ood：{"model", "floor", "static"} → 窗口误差 [W]（两档各自的感知底、不动，规格 §13.2）；groups_*：窗口的轨迹编号。
    两档用同一批编号（PRAND：初值、动作同编号相同），按轨迹配对重采样：每次抽同一批编号，两档各取这些编号的全部窗口。
    → dict(estar_id, estar_ood, ratio, diff, ratio_ci, diff_ci)；e* 用 §11.1 的感知底归一化。"""
    gi, go = np.asarray(groups_id), np.asarray(groups_ood)
    ids = np.unique(gi)
    if not np.array_equal(ids, np.unique(go)):
        raise ValueError("tier_contrast：两档的轨迹编号要相同（配对）")

    def estar(err, rows):
        f, s, e = (float(np.mean(np.asarray(err[k], np.float64)[rows])) for k in ("floor", "static", "model"))
        return (e-f)/(s-f) if s > f else math.nan
    mi = [np.flatnonzero(gi == g) for g in ids]; mo = [np.flatnonzero(go == g) for g in ids]
    a, b = estar(err_id, np.arange(len(gi))), estar(err_ood, np.arange(len(go)))
    rng = np.random.default_rng(seed); R = []; Dd = []
    for _ in range(reps):
        pick = rng.integers(0, len(ids), len(ids))
        x = estar(err_id, np.concatenate([mi[i] for i in pick])); y = estar(err_ood, np.concatenate([mo[i] for i in pick]))
        R.append(y/x if x != 0 else math.nan); Dd.append(y-x)
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if np.isfinite(v).any() else [math.nan]*2
    R, Dd = np.asarray(R), np.asarray(Dd)
    return dict(estar_id=a, estar_ood=b, ratio=(b/a if a != 0 else math.nan), diff=b-a, ratio_ci=ci(R), diff_ci=ci(Dd))


def strata_consequence(d, m, strata):
    """规格 §13.3 分层（描述）：d [W, L]、m [W]（一格的窗口级物理后果和运动幅度），strata [W] 的分层标记
    （prand_meta：combo:a+b / extrap:a / 空）→ {层: dict(windows, D [L])}。"""
    strata = np.asarray(strata)
    return {str(s): dict(windows=int((strata == s).sum()), D=relative_consequence(d, m, np.flatnonzero(strata == s)))
            for s in sorted(set(strata.tolist()))}

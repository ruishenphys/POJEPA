"""Exam v2 certification statistics and deterministic tier assignment (preregistration v2.0 section 12.4; protocol
addendum r3a T3, T4).

Everything here runs on the certification set (200 trajectories per scene, never trained on, never used to select a
model) before any model output is opened. The measurement chain (stage E2) supplies, per slot, the per-trajectory
numerators of the oracle readout, the reference (SAR) and every applicable null under both readers, the per-window
errors of SAR and N4 (for the T3 proxies), and the tier-independent checks (minimum signal, robustness, second reader).

Monte Carlo (one set of draws shared by all 256 tier vectors): for draw k and each scene, a test set of n_test = 200
trajectories is drawn with replacement from the certification set; inside it the complete decision rule of 12.5 is
applied (studentised cluster bootstrap with `boot` resamples, Holm over the 8-slot family with p = 1 placeholders,
point-estimate condition of the single realisation, R2 point condition).

Per slot and tier vector tau (addendum T4), a slot is admissible iff
1. measurement: P(oracle passes) >= 0.95; minimum signal; robustness (tier independent, from E2);
   a second reader exists (otherwise 'measurement not adequate (single reader)');
2. feasibility: P(SAR passes) >= 0.8;
3. severity: P(null fails) >= 0.8 for every applicable null (QA1: N0, N3, N4, N5; QA2: N1, N4, N5);
4. statistical procedure (T3): for each proxy P1 (SAR errors), P2 (SAR errors with the largest 5% of window errors
   multiplied by 3), P3 (N4 errors), rescaled so that the certification-set D equals r, the marginal one-sided rejection
   rates of H0_pass and H0_fail at nominal 0.05 are both at most 0.075.
Fixed point: start with all eight slots evaluated, replace inadmissible slots by p = 1 placeholders in every family,
re-evaluate, repeat until no slot leaves. Selection: most admissible slots; then most admissible slots at 0.15; then
the lexicographically earliest preference for 0.15 in the fixed slot order. Tier 0.05 is evaluated separately as a
secondary standard and never enters a family.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field

import numpy as np

from . import stats
from .judge import SLOTS, CertifiedSlot, Slot

MAIN_TIERS = (.15, .30)
SECONDARY_TIER = .05
ALL_TIERS = (SECONDARY_TIER,) + MAIN_TIERS
NULLS_BY_QUANTITY = {"QA1": ("N0", "N3", "N4", "N5"), "QA2": ("N1", "N4", "N5")}   # prereg 12.4 item 3
PROXIES = ("P1", "P2", "P3")
ORACLE_MIN, SAR_MIN, SEVERITY_MIN = .95, .80, .80
CALIBRATION_MAX = .075
TAIL_FRACTION, TAIL_FACTOR = .05, 3.
MC_DRAWS, N_TEST = 2000, 200


@dataclass
class Predictor:
    """Per-trajectory numerators of one predictor on the certification set: E1 (R1), E2 (R2, None if no second reader)."""
    E1: np.ndarray
    E2: np.ndarray | None = None
    window_equal_denominator: bool = False

    def __post_init__(self):
        self.E1 = np.asarray(self.E1, np.float64)
        if self.E2 is not None:
            self.E2 = np.asarray(self.E2, np.float64)


@dataclass
class WindowErrors:
    """Per-window R1 errors, denominators, cluster (trajectory position) indices and, when the second reader is
    certified, the R2 errors of the same windows (for the proxies' R2 condition, prereg 12.11)."""
    err: np.ndarray
    den: np.ndarray
    cluster: np.ndarray
    err2: np.ndarray | None = None

    def __post_init__(self):
        self.err = np.asarray(self.err, np.float64)
        self.den = np.asarray(self.den, np.float64)
        self.cluster = np.asarray(self.cluster, np.int64)
        if self.err2 is not None:
            self.err2 = np.asarray(self.err2, np.float64)
        if not (self.err.shape == self.den.shape == self.cluster.shape and self.err.ndim == 1):
            raise ValueError("window arrays must be [W] and equal")
        if self.err2 is not None and self.err2.shape != self.err.shape:
            raise ValueError("R2 window errors must match the R1 window errors")
        for name, a in (("errors", self.err), ("denominators", self.den)) + \
                ((("R2 errors", self.err2),) if self.err2 is not None else ()):
            if not np.isfinite(a).all() or (a < 0).any():
                raise ValueError(f"window {name} must be finite and non-negative")


@dataclass
class SlotInput:
    """One slot on the certification set. trajectory_ids [n] fixes the cluster order; every slot of a scene must use the
    same trajectories in the same order (the Monte Carlo draws one set of trajectory indices per scene)."""
    M: np.ndarray
    oracle: Predictor
    sar: Predictor
    nulls: dict
    sar_windows: WindowErrors | None
    n4_windows: WindowErrors | None
    min_signal_ok: bool
    robustness_ok: bool
    second_reader_ok: bool
    trajectory_ids: np.ndarray

    def __post_init__(self):
        self.M = np.asarray(self.M, np.float64)
        self.trajectory_ids = np.asarray(self.trajectory_ids, np.int64)
        if self.M.ndim != 1 or self.trajectory_ids.shape != self.M.shape:
            raise ValueError("M and trajectory_ids must be [n]")
        if len(set(self.trajectory_ids.tolist())) != self.M.shape[0]:
            raise ValueError("duplicate certification trajectory ids")


def _validate(slot, x, proxies=True):
    n = x.M.shape[0]
    need = set(NULLS_BY_QUANTITY[slot.quantity])
    if set(x.nulls) != need:
        raise ValueError(f"{slot.key}: nulls {sorted(x.nulls)} != applicable {sorted(need)}")
    if not np.isfinite(x.M).all() or (x.M < 0).any():
        raise ValueError(f"{slot.key}: bad denominators")
    for name, p in [("oracle", x.oracle), ("SAR", x.sar)] + sorted(x.nulls.items()):
        for arr in (p.E1, p.E2):
            if arr is not None and (arr.shape != (n,) or not np.isfinite(arr).all() or (arr < 0).any()):
                raise ValueError(f"{slot.key} {name}: numerators must be finite, non-negative and [{n}]")
        if x.second_reader_ok and p.E2 is None:
            raise ValueError(f"{slot.key} {name}: second reader certified but no R2 numerators")
        if p.window_equal_denominator and not np.allclose(p.E1, x.M, rtol=1e-12, atol=0.):
            raise ValueError(f"{slot.key} {name}: flagged constant but numerators differ from M")
    for name, w, p in (("SAR", x.sar_windows, x.sar), ("N4", x.n4_windows, x.nulls["N4"])) if proxies else ():
        if not np.allclose(stats.cluster_sums(w.err, w.cluster, n), p.E1, rtol=1e-9, atol=1e-12):
            raise ValueError(f"{slot.key}: {name} window errors do not sum to its per-trajectory numerators")
        if not np.allclose(stats.cluster_sums(w.den, w.cluster, n), x.M, rtol=1e-9, atol=1e-12):
            raise ValueError(f"{slot.key}: {name} window denominators do not sum to M")
        if x.second_reader_ok and w.err2 is None:
            raise ValueError(f"{slot.key}: {name} R2 window errors are needed for the proxies' R2 condition")
        if w.err2 is not None and not np.allclose(stats.cluster_sums(w.err2, w.cluster, n), p.E2, rtol=1e-9,
                                                  atol=1e-12):
            raise ValueError(f"{slot.key}: {name} R2 window errors do not sum to its R2 numerators")


def _tail_factor(w):
    """P2 window multipliers: the largest 5% of the R1 window errors x 3 (the same windows for R2)."""
    f = np.ones(w.err.size)
    k = int(np.ceil(TAIL_FRACTION*w.err.size))
    if k:
        f[np.argsort(-w.err, kind="stable")[:k]] = TAIL_FACTOR
    return f


def proxy_numerators(x):
    """Unscaled per-trajectory R1 numerators of P1, P2, P3 (addendum T3)."""
    n = x.M.shape[0]
    w = x.sar_windows
    return {"P1": stats.cluster_sums(w.err, w.cluster, n), "P2": stats.cluster_sums(w.err*_tail_factor(w), w.cluster, n),
            "P3": stats.cluster_sums(x.n4_windows.err, x.n4_windows.cluster, n)}


def proxy_numerators_r2(x):
    """Unscaled per-trajectory R2 numerators of the proxies (prereg 12.11): the base predictor's R2 errors of the same
    windows with the same transformation (P2: the windows selected by their R1 errors, x 3); they are later multiplied
    by the same constant c as the R1 proxy (one prediction, read by two readers). None where R2 windows are missing."""
    n = x.M.shape[0]
    w, w4 = x.sar_windows, x.n4_windows
    return {"P1": None if w.err2 is None else stats.cluster_sums(w.err2, w.cluster, n),
            "P2": None if w.err2 is None else stats.cluster_sums(w.err2*_tail_factor(w), w.cluster, n),
            "P3": None if w4.err2 is None else stats.cluster_sums(w4.err2, w4.cluster, n)}


@dataclass
class Simulation:
    """Monte Carlo output. For predictor key (slot index, name) and tier index: p_pass, p_fail [K];
    d1, d2 [K] point estimates; proxy rejections per (slot index, proxy, tier index): (rej_pass, rej_fail) [K];
    proxy_p (p_pass, p_fail) [K] and proxy_d [K] (rescaled point estimate) under the same keys, for the full-rule
    rejection rates that T3 reports in addition."""
    slots: tuple
    draws: int
    p: dict
    d1: dict
    d2: dict
    proxy: dict
    tier_ok: dict
    meta: dict
    proxy_p: dict = field(default_factory=dict)
    proxy_d: dict = field(default_factory=dict)
    proxy_d2: dict = field(default_factory=dict)


def simulate(inputs, mc_seed, draws=MC_DRAWS, n_test=N_TEST, boot=stats.B, p_method="bootstrap", proxies=True):
    """Run the certification Monte Carlo. inputs {Slot: SlotInput} for all eight slots; mc_seed is registered by E2.

    p_method "bootstrap" (studentised cluster bootstrap with `boot` resamples) is the complete rule and the only method
    allowed for frozen probabilities; "normal" (normal approximation of the same studentised statistic) is for
    development scans and the outer certification-set bootstrap of the borderline annotation. proxies=False skips the
    T3 diagnostic (used by that outer bootstrap only)."""
    if p_method not in ("bootstrap", "normal"):
        raise ValueError(p_method)
    slots = tuple(s for s in SLOTS)
    if set(inputs) != set(slots):
        raise ValueError("certification needs all eight headline slots")
    for s in slots:
        _validate(s, inputs[s], proxies)
    scenes = sorted({s.scene for s in slots})
    ncert = {}
    for sc in scenes:
        mine = [s for s in slots if s.scene == sc]
        ref = inputs[mine[0]].trajectory_ids
        for s in mine[1:]:
            if not np.array_equal(inputs[s].trajectory_ids, ref):
                raise ValueError(f"{s.key}: certification trajectories differ from {mine[0].key} (order or membership)")
        ncert[sc] = ref.shape[0]
    children = np.random.SeedSequence(mc_seed).spawn(len(scenes))
    outer, inner = {}, {}
    for sc, child in zip(scenes, children):
        a, b = child.spawn(2)
        outer[sc] = np.random.default_rng(a).integers(0, ncert[sc], size=(draws, n_test))
        inner[sc] = b.spawn(draws)
    p, d1, d2, prox, prox_p, prox_d, prox_d2 = {}, {}, {}, {}, {}, {}, {}
    scale_c = {}
    cols = {}
    for si, s in enumerate(slots):
        x = inputs[s]
        preds = {"oracle": x.oracle, "SAR": x.sar, **x.nulls}
        cols[si] = (preds, proxy_numerators(x) if proxies else {}, proxy_numerators_r2(x) if proxies else {})
        for name, pr in preds.items():
            for ti in range(len(ALL_TIERS)):
                p[(si, name, ti)] = (np.ones(draws), np.ones(draws))
            d1[(si, name)] = np.full(draws, np.nan)
            d2[(si, name)] = np.full(draws, np.nan)
        for pn, num in cols[si][1].items():
            dp = stats.ratio(num, x.M)
            for ti, r in enumerate(ALL_TIERS):
                scale_c[(si, pn, ti)] = r/dp if dp > 0 else np.nan
                prox[(si, pn, ti)] = (np.zeros(draws, bool), np.zeros(draws, bool))
                prox_p[(si, pn, ti)] = (np.ones(draws), np.ones(draws))
                prox_d[(si, pn, ti)] = np.full(draws, np.nan)
                if cols[si][2].get(pn) is not None:
                    prox_d2[(si, pn, ti)] = np.full(draws, np.nan)
    for k in range(draws):
        for sc in scenes:
            idx = outer[sc][k]
            w = stats.multinomial_draws(np.random.default_rng(inner[sc][k]), n_test, boot) \
                if p_method == "bootstrap" else None
            for si, s in enumerate(slots):
                if s.scene != sc:
                    continue
                x = inputs[s]
                m = x.M[idx]
                preds, pnums, pnums2 = cols[si]
                boot_names = [nm for nm, pr in preds.items() if not pr.window_equal_denominator]
                names = list(pnums)
                nums = [preds[nm].E1[idx] for nm in boot_names] + [pnums[pn][idx] for pn in names]
                if w is not None:
                    bs = stats.boot_ratio(np.stack(nums, 1), m, w)
                else:
                    bs = _observed(np.stack(nums, 1), m)
                for nm, pr in preds.items():
                    d1[(si, nm)][k] = stats.ratio(pr.E1[idx], m)
                    if pr.E2 is not None:
                        d2[(si, nm)][k] = stats.ratio(pr.E2[idx], m)
                    for ti, r in enumerate(ALL_TIERS):
                        if pr.window_equal_denominator:
                            pp, pf = stats.exact_constant_pvalues(r, 1.)
                        else:
                            pp, pf = _pvals(bs, boot_names.index(nm), r, 1., w is not None)
                        p[(si, nm, ti)][0][k], p[(si, nm, ti)][1][k] = pp, pf
                for j, pn in enumerate(names):
                    for ti, r in enumerate(ALL_TIERS):
                        c = scale_c[(si, pn, ti)]
                        if not np.isfinite(c):
                            prox[(si, pn, ti)][0][k] = prox[(si, pn, ti)][1][k] = True   # undefined: count as failing
                            continue
                        a, b = _pvals(bs, len(boot_names) + j, r, c, w is not None)
                        prox[(si, pn, ti)][0][k] = stats.rejected(a)
                        prox[(si, pn, ti)][1][k] = stats.rejected(b)
                        prox_p[(si, pn, ti)][0][k], prox_p[(si, pn, ti)][1][k] = a, b
                        prox_d[(si, pn, ti)][k] = c*stats.ratio(pnums[pn][idx], m)
                        if (si, pn, ti) in prox_d2:
                            prox_d2[(si, pn, ti)][k] = c*stats.ratio(pnums2[pn][idx], m)
    tier_ok = {si: {"min_signal": bool(inputs[s].min_signal_ok), "robustness": bool(inputs[s].robustness_ok),
                    "second_reader": bool(inputs[s].second_reader_ok)} for si, s in enumerate(slots)}
    meta = {"mc_seed": int(mc_seed), "draws": int(draws), "n_test": int(n_test), "boot": int(boot),
            "p_method": p_method, "proxies": bool(proxies),
            "n_certification": {sc: int(v) for sc, v in ncert.items()}}
    return Simulation(slots, draws, p, d1, d2, prox, tier_ok, meta, prox_p, prox_d, prox_d2)


def _observed(num, den):
    """Observed ratio and se only (normal approximation path)."""
    n = num.shape[0]
    s_den = den.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        d = num.sum(0)/s_den if s_den > 0 else np.full(num.shape[1], np.nan)
        se = np.sqrt(n/(n-1.)*((num - d*den[:, None])**2).sum(0))/s_den if s_den > 0 else np.full(num.shape[1], np.nan)
    return d, se


def _pvals(bs, j, r, c, full):
    """(p_pass, p_fail) of column j at tier r for numerators scaled by c."""
    if full:
        col = bs.column(j)
        if c != 1.:
            col = col.scaled(c)
        a, b, _ = stats.absolute_pvalues(col, r)
        return float(a[0]), float(b[0])
    d, se = bs[0][j]*c, bs[1][j]*c
    return stats.normal_pvalues(d, se, r, max(np.nan_to_num(d), r))


def _tier_index(r):
    for i, t in enumerate(ALL_TIERS):
        if abs(t - r) < 1e-12:
            return i
    raise ValueError(f"unknown tier {r}")


def _family_prob(sim, name_of, tiers, admissible, direction):
    """Per-slot probability that the predictor named name_of(si) (None = not applicable) is decided in `direction`
    ('pass' or 'fail') under the full rule, with inadmissible slots as p = 1 placeholders. Returns [8] (nan if n/a)."""
    m = len(sim.slots)
    P = np.ones((sim.draws, m))
    for si in range(m):
        nm = name_of(si)
        if nm is None or not admissible[si]:
            continue
        P[:, si] = sim.p[(si, nm, _tier_index(tiers[si]))][0 if direction == "pass" else 1]
    rej = stats.holm_reject(P)
    out = np.full(m, np.nan)
    for si in range(m):
        nm = name_of(si)
        if nm is None:
            continue
        r = tiers[si]
        d1, d2 = sim.d1[(si, nm)], sim.d2[(si, nm)]
        with np.errstate(invalid="ignore"):
            if direction == "pass":
                ok = rej[:, si] & (d1 <= r) & (d2 <= r)
            else:
                ok = rej[:, si] & (d2 > r)
        out[si] = ok.mean()
    return out


PROXY_BASE = {"P1": "SAR", "P2": "SAR", "P3": "N4"}


PROXY_RULE_NOTE = ("T3 'rejection rates under the full decision rule, reported in addition' (full_rule_*): the proxy "
                   "takes the slot's place in the selected 8-slot family of its base predictor (SAR for P1, P2; N4 "
                   "for P3); other certified slots carry that predictor's p-values and uncertified slots, the slot "
                   "itself included, are p = 1 placeholders; Holm; then the single realisation's R1 point estimate "
                   "condition and R2 point estimate condition (pass: both <= r; fail: R2 > r). The proxy's R2 is the "
                   "base predictor's R2 window errors with the same transformation (P2: the same windows x 3) times "
                   "the same constant c as R1. Where R2 windows are missing the rates are family_rule_* (the same "
                   "without the R2 condition). Reported only; admissibility uses the marginal rates.")


def proxy_full_rule(sim, tiers, admissible, si):
    """Per proxy for slot si under the selected tier vector and the selected (final) admissible set: rejection rates
    of the full decision rule, R2 condition included (see PROXY_RULE_NOTE). Returns {proxy: {full_rule_reject_pass_rate,
    full_rule_reject_fail_rate}} ({family_rule_...} where the proxy has no R2), or {}."""
    out = {}
    m = len(sim.slots)
    r = tiers[si]
    for px in PROXIES:
        key = (si, px, _tier_index(r))
        if key not in sim.proxy_p:
            continue
        rates = {}
        for di, direction in enumerate(("pass", "fail")):
            P = np.ones((sim.draws, m))
            for sj in range(m):
                if not admissible[sj]:
                    continue
                if sj == si:
                    P[:, sj] = sim.proxy_p[key][di]
                elif admissible[sj] and (sj, PROXY_BASE[px], _tier_index(tiers[sj])) in sim.p:
                    P[:, sj] = sim.p[(sj, PROXY_BASE[px], _tier_index(tiers[sj]))][di]
            rej = stats.holm_reject(P)[:, si]
            d = sim.proxy_d[key]
            d2 = sim.proxy_d2.get(key)
            with np.errstate(invalid="ignore"):
                if direction == "pass":
                    ok = rej & (d <= r) & (True if d2 is None else (d2 <= r))
                else:
                    ok = rej & (True if d2 is None else (d2 > r))
            rates[f"{'family' if d2 is None else 'full'}_rule_reject_{direction}_rate"] = float(ok.mean())
        out[px] = rates
    return out


def probabilities(sim, tiers, admissible):
    """Per slot: P(oracle passes), P(SAR passes), P(null fails) for each applicable null, under the full rule."""
    po = _family_prob(sim, lambda si: "oracle", tiers, admissible, "pass")
    ps = _family_prob(sim, lambda si: "SAR", tiers, admissible, "pass")
    names = sorted({n for q in NULLS_BY_QUANTITY.values() for n in q})
    pn = {n: _family_prob(sim, lambda si, n=n: n if n in NULLS_BY_QUANTITY[sim.slots[si].quantity] else None,
                          tiers, admissible, "fail") for n in names}
    return [{"oracle_pass_prob": float(po[si]), "sar_pass_prob": float(ps[si]),
             "null_fail_prob": {n: float(pn[n][si]) for n in NULLS_BY_QUANTITY[s.quantity]}}
            for si, s in enumerate(sim.slots)]


def evaluate(sim, tiers, admissible):
    """Conditions of every slot under tier vector `tiers` and the current admissible mask. Returns per-slot dicts."""
    out = probabilities(sim, tiers, admissible)
    for si, s in enumerate(sim.slots):
        ti = _tier_index(tiers[si])
        c = out[si]
        cal = {}
        for px in PROXIES:
            rp, rf = sim.proxy[(si, px, ti)]
            cal[px] = {"reject_pass_rate": float(rp.mean()), "reject_fail_rate": float(rf.mean())}
        c["calibration"] = cal
        fails = []
        ok = sim.tier_ok[si]
        if not ok["second_reader"]:
            fails.append("measurement_single_reader")
        if not ok["min_signal"]:
            fails.append("measurement_min_signal")
        if not ok["robustness"]:
            fails.append("measurement_robustness")
        if not c["oracle_pass_prob"] >= ORACLE_MIN:
            fails.append("measurement_oracle_pass")
        if not c["sar_pass_prob"] >= SAR_MIN:
            fails.append("feasibility_sar")
        for n, v in c["null_fail_prob"].items():
            if not v >= SEVERITY_MIN:
                fails.append(f"severity_{n}")
        for px, v in cal.items():
            if v["reject_pass_rate"] > CALIBRATION_MAX or v["reject_fail_rate"] > CALIBRATION_MAX:
                fails.append(f"statistical_procedure_{px}")
        c["failing"] = fails
        c["admissible"] = not fails
    return out


def fixed_point(sim, tiers):
    """Addendum T4 fixed point for one tier vector. Returns (admissible [8] bool, conditions, reasons): conditions of
    an admissible slot are from the final round, of an excluded slot from the round in which it left."""
    m = len(sim.slots)
    adm = np.ones(m, bool)
    reasons, at_exit = {}, {}
    for _ in range(m + 1):
        cond = evaluate(sim, tiers, adm)
        new = adm & np.array([c["admissible"] for c in cond])
        for si, c in enumerate(cond):
            c["family_mask"] = adm.tolist()          # the admissible set this slot was evaluated with
        for si in np.nonzero(adm & ~new)[0]:
            reasons[int(si)] = cond[si]["failing"]
            at_exit[int(si)] = cond[si]
        if (new == adm).all():
            # an excluded slot keeps the conditions of the round in which it left (later rounds see it as a placeholder)
            return adm, [at_exit.get(si, c) for si, c in enumerate(cond)], reasons
        adm = new
    raise RuntimeError("fixed point did not converge")      # cannot happen: slots only leave


def _mc_intervals(c, draws):
    def w(v):
        return list(stats.wilson(int(round(v*draws)), draws))
    return {"oracle_pass_prob": w(c["oracle_pass_prob"]), "sar_pass_prob": w(c["sar_pass_prob"]),
            "null_fail_prob": {n: w(v) for n, v in c["null_fail_prob"].items()}}


def assign_tiers(sim):
    """Enumerate the 256 tier vectors, take each to its fixed point and select (addendum T4). Returns the record."""
    rows = []
    best = None
    for tau in itertools.product(MAIN_TIERS, repeat=len(sim.slots)):
        adm, cond, reasons = fixed_point(sim, tau)
        n_adm = int(adm.sum())
        n015 = int(sum(1 for i, t in enumerate(tau) if adm[i] and t == MAIN_TIERS[0]))
        rows.append({"tau": list(tau), "admissible": adm.tolist(), "n_admissible": n_adm, "n_admissible_015": n015})
        key = (-n_adm, -n015, tau)
        if best is None or key < best[0]:
            best = (key, tau, adm, cond, reasons)
    _, tau, adm, cond, reasons = best
    slots = []
    for si, s in enumerate(sim.slots):
        c = cond[si]
        full = proxy_full_rule(sim, tau, adm, si)            # selected (final) family
        for px, v in full.items():
            c["calibration"][px].update(v)
        entry = {"slot": s.key, "tier": tau[si], "certified": bool(adm[si]),
                 "failing": reasons.get(si, []) if not adm[si] else [], "conditions": c}
        entry["mc_interval95"] = _mc_intervals(c, sim.draws)     # Monte Carlo error only; not the annotation basis
        entry["borderline"] = None                                  # set by annotate_borderline (certification-set bootstrap)
        slots.append(entry)
    secondary = secondary_tier(sim, tau, adm)
    meta = sim.meta
    formal = (meta.get("p_method") == "bootstrap" and meta.get("draws", 0) >= MC_DRAWS
              and meta.get("boot", 0) >= stats.B and meta.get("n_test") == N_TEST and bool(meta.get("proxies"))
              and all(v == N_TEST for v in meta.get("n_certification", {}).values()))
    record = {"schema": "physics_exam_v2.certification/1", "formal_monte_carlo": bool(formal),
              "selected_tau": list(tau),
              "slots": slots, "secondary_tier_005": secondary, "all_tau": rows, "monte_carlo": sim.meta,
              "rules": {"oracle_min": ORACLE_MIN, "sar_min": SAR_MIN, "severity_min": SEVERITY_MIN,
                        "calibration_max": CALIBRATION_MAX, "alpha": stats.ALPHA,
                        "proxy_rule": PROXY_RULE_NOTE,
                        "borderline_interval": "certification-set cluster bootstrap, 10% and 90% quantiles "
                                               "(r3 3.5 item 7); mc_interval95 is Monte Carlo error only"}}
    record["sha256"] = record_sha256(record)
    return record


def secondary_tier(sim, tau, adm):
    """Tier 0.05 per slot, descriptive: the slot's tier set to 0.05, other slots and placeholders as selected."""
    out = {}
    for si, s in enumerate(sim.slots):
        t = list(tau)
        t[si] = SECONDARY_TIER
        a = adm.copy()
        a[si] = True
        c = evaluate(sim, t, a)[si]
        out[s.key] = {"admissible": c["admissible"], "failing": c["failing"],
                      "oracle_pass_prob": c["oracle_pass_prob"], "sar_pass_prob": c["sar_pass_prob"]}
    return out


def record_sha256(record):
    body = {k: v for k, v in record.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def coverage(slot, crossing_trajectories=None, qa2_windows=None, qa2_trajectories=None):
    """Coverage check of one slot on the test set (prereg 12.4 'coverage'). Returns (ok, reasons).
    DW: barrier-crossing windows from at least 20 distinct trajectories (QA2: either branch);
    QA2: at least 100 qualifying windows from at least 60 distinct trajectories."""
    reasons = []
    if slot.scene == "double_well":
        if crossing_trajectories is None or crossing_trajectories < 20:
            reasons.append("dw_crossing_trajectories<20")
    if slot.quantity == "QA2":
        if qa2_windows is None or qa2_windows < 100:
            reasons.append("qa2_windows<100")
        if qa2_trajectories is None or qa2_trajectories < 60:
            reasons.append("qa2_trajectories<60")
    return not reasons, reasons


def annotate_coverage(record, checks):
    """Freeze the coverage check (prereg 12.4) into the record and re-hash it. checks {slot key: (ok, reasons)} for all
    eight slots, normally from coverage()."""
    keys = {s.key for s in SLOTS}
    if set(checks) != keys:
        raise ValueError(f"coverage needs all eight slots, got {sorted(checks)}")
    rec = json.loads(json.dumps(record))
    rec["coverage"] = {k: {"ok": bool(v[0]), "reasons": list(v[1])} for k, v in sorted(checks.items())}
    rec["sha256"] = record_sha256(rec)
    return rec


def formal_record_problems(record):
    """Why a record cannot be used for formal judgement ([] if it can): the Monte Carlo must use the complete rule
    (studentised bootstrap with B = 10000 inside each of >= 2000 test sets of 200, T3 proxies on, 200 certification
    trajectories per scene), the borderline annotation must be present with >= 200 x 200 resamples, and the coverage
    check must be frozen for all eight slots."""
    out = []
    keys = [e.get("slot") for e in record.get("slots", [])]
    if sorted(keys) != sorted(s.key for s in SLOTS) or len(set(keys)) != len(keys):
        out.append(f"record must hold exactly the eight headline slots once each, has {keys}")
    if not record.get("formal_monte_carlo"):
        out.append("Monte Carlo is not the complete rule (normal approximation, too few draws or resamples, "
                   "proxies off, or not 200 trajectories)")
    bm = record.get("borderline_meta")
    if not bm or bm.get("outer", 0) < BORDERLINE_OUTER or bm.get("inner", 0) < BORDERLINE_INNER:
        out.append("borderline annotation missing or below 200 x 200")
    for e in record.get("slots", []):
        iv = e.get("borderline_interval80")
        ok = isinstance(e.get("borderline"), list) and isinstance(iv, dict)
        if ok:
            need = [("oracle_pass_prob", iv.get("oracle_pass_prob")), ("sar_pass_prob", iv.get("sar_pass_prob"))]
            nulls = iv.get("null_fail_prob")
            slot_q = e["slot"].split("/")[1]
            if not isinstance(nulls, dict) or set(nulls) != set(NULLS_BY_QUANTITY.get(slot_q, ())):
                ok = False
            else:
                need += list(nulls.items())
            for _, v in need:
                if not (isinstance(v, list) and len(v) == 2 and all(isinstance(a, (int, float)) and 0 <= a <= 1
                                                                    for a in v) and v[0] <= v[1]):
                    ok = False
        if not ok:
            out.append(f"{e.get('slot')}: no borderline interval")
    cov = record.get("coverage")
    if not cov or set(cov) != {s.key for s in SLOTS}:
        out.append("coverage check not frozen in the record")
    return out


def certified_slots(record, allow_development=False):
    """Frozen record -> {Slot: CertifiedSlot} for judge.py. A record that is not formal (formal_record_problems) is
    refused unless allow_development, in which case every slot is marked development and judge.py reports every
    result built on it as exploratory. A slot without a frozen coverage check counts as not covered."""
    if record.get("sha256") != record_sha256(record):
        raise ValueError("certification record hash mismatch")
    keys = [e.get("slot") for e in record.get("slots", [])]
    if sorted(keys) != sorted(s.key for s in SLOTS) or len(set(keys)) != len(keys):
        raise ValueError(f"certification record must hold exactly the eight headline slots once each, has {keys}")
    problems = formal_record_problems(record)
    if problems and not allow_development:
        raise ValueError("certification record is not formal: " + "; ".join(problems))
    by_key = {s.key: s for s in SLOTS}
    cov = record.get("coverage") or {}
    out = {}
    for e in record["slots"]:
        s = by_key[e["slot"]]
        out[s] = CertifiedSlot(bool(e["certified"]), float(e["tier"]), ";".join(e["failing"]),
                               bool(cov.get(e["slot"], {}).get("ok", False)), development=bool(problems))
    return out


# ---- borderline annotation: certification-set bootstrap (r3 3.5 item 7; evaluation thread 2026-12-17 01:28 UTC) ----

def _take(x, idx):
    def pr(p):
        return Predictor(p.E1[idx], None if p.E2 is None else p.E2[idx], p.window_equal_denominator)
    # a resampled set: each draw is a distinct cluster, so positions become the ids (identical across a scene's slots)
    return SlotInput(x.M[idx], pr(x.oracle), pr(x.sar), {k: pr(v) for k, v in x.nulls.items()}, None, None,
                     x.min_signal_ok, x.robustness_ok, x.second_reader_ok, np.arange(len(idx)))


BORDERLINE_OUTER, BORDERLINE_INNER, BORDERLINE_LEVEL = 200, 200, .80


def borderline_intervals(inputs, record, outer_seed, outer=BORDERLINE_OUTER, inner=BORDERLINE_INNER,
                         p_method="normal", boot=stats.B):
    """For the selected tau only: resample the certification trajectories (clusters) `outer` times, recompute each
    certification probability on the resampled set with `inner` Monte Carlo test sets, and return the 10% and 90%
    quantiles per slot. Each slot's probabilities are recomputed with the same admissible set it was evaluated with in
    the record (`family_mask`): a certified slot with the selected admissible set, an excluded slot with the set of
    the round in which it left (never re-enabling a slot that had already left). outer_seed is registered by E2
    together with the MC seed."""
    tau = tuple(record["selected_tau"])
    adm = np.array([e["certified"] for e in record["slots"]])
    masks = [np.array(e["conditions"].get("family_mask", adm.tolist()), bool) for e in record["slots"]]
    scenes = sorted({s.scene for s in SLOTS})
    ncert = {sc: next(inputs[s].M.shape[0] for s in SLOTS if s.scene == sc) for sc in scenes}
    res_seq, mc_seq = np.random.SeedSequence(outer_seed).spawn(2)
    rngs = dict(zip(scenes, (np.random.default_rng(c) for c in res_seq.spawn(len(scenes)))))
    mc_seeds = [int(v) for v in mc_seq.generate_state(outer)]
    keys = ("oracle_pass_prob", "sar_pass_prob")
    acc = [dict({k: [] for k in keys}, null_fail_prob={n: [] for n in NULLS_BY_QUANTITY[s.quantity]}) for s in SLOTS]
    for b in range(outer):
        idx = {sc: rngs[sc].integers(0, ncert[sc], ncert[sc]) for sc in scenes}
        sim = simulate({s: _take(inputs[s], idx[s.scene]) for s in SLOTS}, mc_seeds[b], draws=inner,
                       boot=boot, p_method=p_method, proxies=False)
        cache = {}
        for si in range(len(SLOTS)):
            key = tuple(masks[si].tolist())
            if key not in cache:
                cache[key] = probabilities(sim, tau, masks[si])
            c = cache[key][si]
            for k in keys:
                acc[si][k].append(c[k])
            for n, v in c["null_fail_prob"].items():
                acc[si]["null_fail_prob"][n].append(v)
    lo, hi = (1 - BORDERLINE_LEVEL)/2, 1 - (1 - BORDERLINE_LEVEL)/2

    def q(v):
        return [float(x) for x in np.quantile(np.asarray(v, float), [lo, hi])]
    out = {}
    for si, s in enumerate(SLOTS):
        out[s.key] = {k: q(acc[si][k]) for k in keys}
        out[s.key]["null_fail_prob"] = {n: q(v) for n, v in acc[si]["null_fail_prob"].items()}
    meta = {"outer_seed": int(outer_seed), "outer": int(outer), "inner": int(inner), "p_method": p_method,
            "level": BORDERLINE_LEVEL}
    return out, meta


def annotate_borderline(record, intervals, meta):
    """Write the borderline flags into the record (annotation only; decisions unchanged) and re-hash it.
    A probability is borderline iff its interval contains the threshold (0.95 for the oracle, 0.8 otherwise)."""
    rec = json.loads(json.dumps(record))
    for e in rec["slots"]:
        iv = intervals[e["slot"]]
        flags = []

        def hit(v, thr):
            return v[0] <= thr <= v[1]
        if hit(iv["oracle_pass_prob"], ORACLE_MIN):
            flags.append("oracle_pass_prob")
        if hit(iv["sar_pass_prob"], SAR_MIN):
            flags.append("sar_pass_prob")
        for n, v in iv["null_fail_prob"].items():
            if hit(v, SEVERITY_MIN):
                flags.append(f"null_fail_prob_{n}")
        e["borderline"] = flags
        e["borderline_interval80"] = iv
        # a certified slot: probabilities under the selected tau and admissible set (the prescribed annotation); an
        # excluded slot: under the set of the round in which it left (its recorded conditions), a diagnostic of why
        # it left, never a slot re-enabled in the selected family
        e["borderline_basis"] = "selected_admissible_set" if e["certified"] else "exit_round_admissible_set"
    rec["borderline_meta"] = meta
    rec["sha256"] = record_sha256(rec)
    return rec


def run_certification(inputs, mc_seed, outer_seed, draws=MC_DRAWS, boot=stats.B, outer=BORDERLINE_OUTER,
            inner=BORDERLINE_INNER):
    """Complete certification: Monte Carlo with the full rule, 256 tier vectors, selection, borderline annotation.
    Returns the record to be frozen (its sha256 included)."""
    sim = simulate(inputs, mc_seed, draws=draws, boot=boot)
    rec = assign_tiers(sim)
    iv, meta = borderline_intervals(inputs, rec, outer_seed, outer=outer, inner=inner)
    return annotate_borderline(rec, iv, meta)

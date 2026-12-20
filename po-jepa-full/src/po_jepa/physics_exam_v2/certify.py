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

Classical systems (stage E3, 2026-12-20; supplementary prereg t3 sections 1.4, 5, amendment 6): `units` selects the
judgement units (registry.py). Every rule above is applied per Holm family (one family per system; the two Stage 1 main
scenes share one family), so tier vectors are enumerated per family (16 per system, 64 for C) and the fixed point and
selection are per family; families are independent, so this equals the joint enumeration. For a system, each Monte
Carlo test-like set takes exactly the registered allocation n_h of the original strata (SlotInput.strata labels; default
allocation = the certification set's own counts per label), drawn with replacement within the stratum; the inner
bootstrap resamples within the collapsed strata and uses the stratified standard error; Monte Carlo streams are
SeedSequence([mc_seed, k]) with the system's registry stream k. The Stage 1 scenes keep the E1 streams and rules bit
for bit.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field

import numpy as np

from . import registry, stats
from .judge import SCENES, SLOTS, CertifiedSlot, Slot, families_of, slots_of

MAIN_TIERS = (.15, .30)
SECONDARY_TIER = .05
ALL_TIERS = (SECONDARY_TIER,) + MAIN_TIERS
NULLS_BY_QUANTITY = {"QA1": ("N0", "N3", "N4", "N5"), "QA2": ("N1", "N4", "N5"),   # prereg 12.4 item 3
                     "QA1coll": ("N0", "N3", "N4", "N5")}    # supplementary 4.3: same shortcuts as QA1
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
    strata: np.ndarray | None = None      # [n] stratum labels ('K1', 'C2/graph3'); required for a system

    def __post_init__(self):
        self.M = np.asarray(self.M, np.float64)
        self.trajectory_ids = np.asarray(self.trajectory_ids, np.int64)
        if self.strata is not None:
            self.strata = np.asarray([str(x) for x in self.strata])
            if self.strata.shape != self.M.shape:
                raise ValueError("strata must be [n]")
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


def _system_layout(u, x, allocation):
    """Original strata of system u on the certification set and the fixed layout of one test-like set.
    Returns (pools [(label, cert indices, n_h)] in registered order, collapsed stratum ids of the test-like set [n_test])."""
    if x.strata is None:
        raise ValueError(f"{u.name}: certification inputs of a system need stratum labels")
    labels = x.strata
    order = registry.stratum_order(u, labels)
    alloc = dict(allocation) if allocation is not None else {lb: int((labels == lb).sum()) for lb in order}
    if set(alloc) - set(order):
        raise ValueError(f"{u.name}: allocation strata {sorted(set(alloc) - set(order))} have no certification "
                         f"trajectories (sampling support)")
    order = [lb for lb in order if alloc.get(lb, 0) > 0]
    outside = sorted({registry.scene_of_label(lb) for lb in order} - set(u.scenes))
    if outside:
        raise ValueError(f"{u.name}: {outside} are not in the pooled headline mixture {u.scenes}")
    pools = []
    for lb in order:
        idx = np.nonzero(labels == lb)[0]
        if idx.size < 2:
            raise ValueError(f"{u.name}: stratum {lb} has {idx.size} certification trajectories (support needs 2)")
        pools.append((lb, idx, int(alloc[lb])))
    cmap = registry.collapse({lb: n for lb, _, n in pools}, [lb for lb, _, _ in pools])
    cstrata = np.concatenate([np.full(n, cmap[lb], np.int64) for lb, _, n in pools])
    design = {"allocation": {lb: n for lb, _, n in pools}, "allocation_registered": allocation is not None,
              "collapse": {lb: int(cmap[lb]) for lb, _, _ in pools},
              "n_certification_by_scene": {sc: int(sum(1 for x in labels if registry.scene_of_label(x) == sc))
                                           for sc in u.scenes},
              "n_test_by_scene": {sc: int(sum(n for lb, _, n in pools if registry.scene_of_label(lb) == sc))
                                  for sc in u.scenes}}
    return pools, cstrata, design


def simulate(inputs, mc_seed, draws=MC_DRAWS, n_test=N_TEST, boot=stats.B, p_method="bootstrap", proxies=True,
             units=None, allocation=None):
    """Run the certification Monte Carlo. inputs {Slot: SlotInput} for all slots of `units` (default: the two Stage 1
    scenes, i.e. all eight E1 slots); mc_seed is registered by E2. allocation {system: {stratum label: n_h}} is the
    registered test allocation of a system (default: the certification set's own counts per label); n_test applies to
    the Stage 1 scenes only (a system's test-like set is its allocation).

    p_method "bootstrap" (studentised cluster bootstrap with `boot` resamples) is the complete rule and the only method
    allowed for frozen probabilities; "normal" (normal approximation of the same studentised statistic) is for
    development scans and the outer certification-set bootstrap of the borderline annotation. proxies=False skips the
    T3 diagnostic (used by that outer bootstrap only)."""
    if p_method not in ("bootstrap", "normal"):
        raise ValueError(p_method)
    legacy = units is None
    units = tuple(SCENES) if legacy else tuple(units)
    slots = slots_of(units)
    if set(inputs) != set(slots):
        raise ValueError("certification needs all eight headline slots" if legacy else
                         f"certification needs exactly the headline slots of {units}")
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
            a, b = inputs[s].strata, inputs[mine[0]].strata
            if (a is None) != (b is None) or (a is not None and not np.array_equal(a, b)):
                raise ValueError(f"{s.key}: stratum labels differ from {mine[0].key}")
        ncert[sc] = ref.shape[0]
    stage1 = [sc for sc in scenes if registry.unit(sc).kind == "scene"]
    systems = [sc for sc in scenes if registry.unit(sc).kind == "system"]
    outer, inner, cstrata, ntest, designs = {}, {}, {}, {}, {}
    for sc, child in zip(stage1, np.random.SeedSequence(mc_seed).spawn(len(stage1))):
        a, b = child.spawn(2)
        outer[sc] = np.random.default_rng(a).integers(0, ncert[sc], size=(draws, n_test))
        inner[sc] = b.spawn(draws)
        cstrata[sc], ntest[sc] = None, n_test
    for sc in systems:
        u = registry.unit(sc)
        pools, cstrata[sc], designs[sc] = _system_layout(u, inputs[next(s for s in slots if s.scene == sc)],
                                                         (allocation or {}).get(sc))
        a, b = np.random.SeedSequence([int(mc_seed), u.stream]).spawn(2)
        ra = np.random.default_rng(a)
        outer[sc] = np.concatenate([idx[ra.integers(0, idx.size, size=(draws, n))] for _, idx, n in pools], axis=1)
        inner[sc] = b.spawn(draws)
        ntest[sc] = int(cstrata[sc].shape[0])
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
            if p_method != "bootstrap":
                w = None
            elif cstrata[sc] is None:
                w = stats.multinomial_draws(np.random.default_rng(inner[sc][k]), n_test, boot)
            else:
                w = registry.stratified_counts(np.random.default_rng(inner[sc][k]), cstrata[sc], boot)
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
                    bs = stats.boot_ratio(np.stack(nums, 1), m, w, cstrata[sc])
                else:
                    bs = _observed(np.stack(nums, 1), m, cstrata[sc])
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
    if not legacy:
        meta["units"] = list(units)
        meta["n_test_by_unit"] = {sc: int(v) for sc, v in ntest.items()}
        meta["design"] = designs
    return Simulation(slots, draws, p, d1, d2, prox, tier_ok, meta, prox_p, prox_d, prox_d2)


def _observed(num, den, strata=None):
    """Observed ratio and se only (normal approximation path); stratified se when strata has several strata."""
    n = num.shape[0]
    s_den = den.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        d = num.sum(0)/s_den if s_den > 0 else np.full(num.shape[1], np.nan)
        if s_den <= 0:
            return d, np.full(num.shape[1], np.nan)
        res = num - d*den[:, None]
        if strata is None or np.unique(strata).size < 2:
            se = np.sqrt(n/(n-1.)*(res**2).sum(0))/s_den
        else:
            var = np.zeros(num.shape[1])
            for h in np.unique(strata):
                g = res[strata == h]
                var = var + g.shape[0]/(g.shape[0] - 1.)*((g - g.mean(0))**2).sum(0)
            se = np.sqrt(var)/s_den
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
    rej = np.zeros((sim.draws, m), bool)
    for fam in _family_index(sim.slots):
        rej[:, fam] = stats.holm_reject(P[:, fam])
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




def _family_index(slots):
    """Slot indices of each Holm family (judge.families_of), in fixed order."""
    pos = {s: i for i, s in enumerate(slots)}
    return [[pos[s] for s in f] for f in families_of(slots)]


PROXY_RULE_NOTE = ("T3 'rejection rates under the full decision rule, reported in addition' (full_rule_*; prereg "
                   "12.11 item 9): (a) the proxy's R2 is the base predictor's R2 window errors (SAR for P1, P2; N4 "
                   "for P3) with the same transformation (P2: the windows chosen by their R1 errors, x 3) times the "
                   "same constant c, fixed by R1 (for P2 after the x 3); (b) the Holm family is taken in the case "
                   "least favourable to this slot, every other slot already rejected in the same direction, so Holm "
                   "reduces to the marginal one-sided test at 0.05; full rule = studentised p <= 0.05 and the single "
                   "realisation's R1 point estimate <= r (pass) and R2 point estimate <= r (pass) or > r (fail). "
                   "This bounds the slot's error rate whatever the other slots are, so it does not depend on the "
                   "admissible set. Not reported (None) where the proxy has no R2 windows. Reported only; "
                   "admissibility uses the marginal rates.")


def proxy_full_rule(sim, tiers, si):
    """Per proxy for slot si at its selected tier: T3 full-rule rejection rates (PROXY_RULE_NOTE, prereg 12.11 item 9).
    Returns {proxy: {full_rule_reject_pass_rate, full_rule_reject_fail_rate}} (None values where the proxy has no R2),
    or {} when the simulation ran without proxies."""
    out = {}
    r = tiers[si]
    for px in PROXIES:
        key = (si, px, _tier_index(r))
        if key not in sim.proxy_p:
            continue
        d, d2 = sim.proxy_d[key], sim.proxy_d2.get(key)
        if d2 is None:
            out[px] = {"full_rule_reject_pass_rate": None, "full_rule_reject_fail_rate": None}
            continue
        rej_pass = stats.rejected(sim.proxy_p[key][0])
        rej_fail = stats.rejected(sim.proxy_p[key][1])
        with np.errstate(invalid="ignore"):
            ok_pass = rej_pass & (d <= r) & (d2 <= r)
            ok_fail = rej_fail & (d2 > r)
        out[px] = {"full_rule_reject_pass_rate": float(ok_pass.mean()), "full_rule_reject_fail_rate": float(ok_fail.mean())}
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


def fixed_point(sim, tiers, fam=None):
    """Addendum T4 fixed point for one tier vector. Returns (admissible [m] bool, conditions, reasons): conditions of
    an admissible slot are from the final round, of an excluded slot from the round in which it left. fam (slot
    indices of one Holm family, optional): only that family is iterated; the other slots stay admissible and their
    conditions are not meaningful (families are independent)."""
    m = len(sim.slots)
    adm = np.ones(m, bool)
    if fam is not None:
        inside = np.zeros(m, bool)
        inside[list(fam)] = True
    reasons, at_exit = {}, {}
    for _ in range(m + 1):
        cond = evaluate(sim, tiers, adm)
        new = adm & np.array([c["admissible"] for c in cond])
        if fam is not None:
            new = np.where(inside, new, adm)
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
    fams = _family_index(sim.slots)
    if len(fams) == 1:
        rows, (tau, adm, cond, reasons) = _assign_family(sim, fams[0], tuple(MAIN_TIERS[0] for _ in sim.slots))
    else:
        # families are independent (placeholders and Holm stay inside a family): enumerate each family's tier vectors
        # with the other families held at 0.15, and join the per-family selections
        m = len(sim.slots)
        tau, adm, cond, reasons, rows = [None]*m, np.zeros(m, bool), [None]*m, {}, {}
        for fam in fams:
            fr, (t, a, c, rs) = _assign_family(sim, fam, tuple(MAIN_TIERS[0] for _ in sim.slots))
            for si in fam:
                tau[si], adm[si], cond[si] = t[si], a[si], c[si]
                if si in rs:
                    reasons[si] = rs[si]
            rows[registry.unit(sim.slots[fam[0]].scene).family] = fr
        tau = tuple(tau)
    family = {si: [sim.slots[i].key for i in fam] for fam in fams for si in fam}
    slots = []
    for si, s in enumerate(sim.slots):
        c = cond[si]
        full = proxy_full_rule(sim, tau, si)
        for px, v in full.items():
            c["calibration"][px].update(v)
        entry = {"slot": s.key, "tier": tau[si], "certified": bool(adm[si]),
                 "failing": reasons.get(si, []) if not adm[si] else [], "conditions": c,
                 "family": family[si]}       # the Holm family this slot was certified in (Codex E3-fix1 F2)
        entry["mc_interval95"] = _mc_intervals(c, sim.draws)     # Monte Carlo error only; not the annotation basis
        entry["borderline"] = None                                  # set by annotate_borderline (certification-set bootstrap)
        slots.append(entry)
    secondary = secondary_tier(sim, tau, adm)
    meta = sim.meta
    sizes_ok = all(v == registry.unit(sc).n_test for sc, v in meta.get("n_certification", {}).items())
    if "units" in meta:
        sizes_ok = sizes_ok and all(v == registry.unit(sc).n_test for sc, v in meta.get("n_test_by_unit", {}).items())
        # a system is formal only with the registered (frozen) allocation and 200 certification and 200 test
        # trajectories in every pooled scene (supplementary 1.4); system totals alone are not enough (Codex E3-1 P2)
        for sc in meta["units"]:
            if registry.unit(sc).kind != "system":
                continue
            d = meta.get("design", {}).get(sc, {})
            sizes_ok = sizes_ok and bool(d.get("allocation_registered")) and all(
                d.get(k, {}).get(x) == registry.N_PER_SCENE for k in ("n_certification_by_scene", "n_test_by_scene")
                for x in registry.unit(sc).scenes)
    formal = (meta.get("p_method") == "bootstrap" and meta.get("draws", 0) >= MC_DRAWS
              and meta.get("boot", 0) >= stats.B and meta.get("n_test") == N_TEST and bool(meta.get("proxies"))
              and sizes_ok)
    record = {"schema": "physics_exam_v2.certification/1", "formal_monte_carlo": bool(formal),
              "selected_tau": list(tau),
              "slots": slots, "secondary_tier_005": secondary, "all_tau": rows, "monte_carlo": sim.meta,
              "rules": {"oracle_min": ORACLE_MIN, "sar_min": SAR_MIN, "severity_min": SEVERITY_MIN,
                        "calibration_max": CALIBRATION_MAX, "alpha": stats.ALPHA,
                        "proxy_rule": PROXY_RULE_NOTE,
                        "borderline_interval": "certification-set cluster bootstrap, 10% and 90% quantiles "
                                               "(r3 3.5 item 7); mc_interval95 is Monte Carlo error only"}}
    if "units" in meta:
        record["units"] = list(meta["units"])
    record["sha256"] = record_sha256(record)
    return record


def design_problems(record, unit, test_labels):
    """Why the test table of system `unit` does not match the design the record was certified with ([] if it does):
    the record must carry the registered raw allocation (simulate(allocation=...)), and the test table's trajectories
    per original stratum label (test_labels [n], one per test trajectory) must equal it (Codex E3-1 P1 #1)."""
    d = ((record.get("monte_carlo") or {}).get("design") or {}).get(unit)
    if not d or not d.get("allocation_registered"):
        return [f"{unit}: the certification record does not carry the registered test allocation"]
    got = {}
    for lb in test_labels:
        got[str(lb)] = got.get(str(lb), 0) + 1
    want = {str(k): int(v) for k, v in d["allocation"].items()}
    if got != want:
        return [f"{unit}: test-table strata {got} != the registered allocation of the certification record {want}"]
    return []


def slot_family(record, key):
    """Slot keys of the Holm family slot `key` was certified in: the record's per-slot "family" (written since E3-fix2),
    else (older records) the family of the record's own slots that holds it; None if the record lacks the slot. A
    per-slot family that disagrees with the record's own slots is returned as None (not trusted)."""
    derived = next((sorted(x.key for x in f) for f in families_of(_record_slots(record)) if key in {x.key for x in f}),
                   None)
    e = next((e for e in record.get("slots", []) if e.get("slot") == key), None)
    if e is None or derived is None:
        return None
    fam = e.get("family")
    if fam is None:
        return derived
    return sorted(fam) if sorted(fam) == derived else None


def _record_slots(record):
    """Headline slots a record must hold: those of its units (systems), else the eight Stage 1 slots."""
    return slots_of(record["units"]) if record.get("units") else SLOTS


def _assign_family(sim, fam, base):
    """Enumerate the tier vectors of one family (other slots at `base`), fixed point and selection (addendum T4).
    Returns (rows, (tau, admissible, conditions, reasons)) with full-length tau / admissible / conditions."""
    rows = []
    best = None
    for sub in itertools.product(MAIN_TIERS, repeat=len(fam)):
        tau = list(base)
        for si, t in zip(fam, sub):
            tau[si] = t
        tau = tuple(tau)
        adm, cond, reasons = fixed_point(sim, tau) if len(fam) == len(sim.slots) else fixed_point(sim, tau, fam)
        n_adm = int(sum(adm[si] for si in fam))
        n015 = int(sum(1 for si in fam if adm[si] and tau[si] == MAIN_TIERS[0]))
        rows.append({"tau": list(sub), "admissible": [bool(adm[si]) for si in fam], "n_admissible": n_adm,
                     "n_admissible_015": n015})
        key = (-n_adm, -n015, sub)
        if best is None or key < best[0]:
            best = (key, tau, adm, cond, reasons)
    return rows, best[1:]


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


QA1_MIN_WINDOWS, QA1_MIN_TRAJ = 100, 60                 # supplementary 5.3 (QA1, QA2)
COLL_MIN_WINDOWS, COLL_MIN_TRAJ = 100, 50               # supplementary 4.3 (C-QA1coll)
SCENE_MIN_TRAJ, SCENE_MIN_RETENTION = 50, .5            # supplementary 5.3 scene-level coverage


def coverage_system(slot, windows, trajectories, scenes):
    """Coverage of one system slot on the test set, counted after the resolvability filter (supplementary 5.3, 4.3).
    windows / trajectories: filtered (QA2: eligible filtered; QA1coll: qualifying filtered) windows and distinct test
    trajectories with at least one such window, pooled over the slot's training scenes. scenes {scene code: dict(
    applicable: bool, trajectories: distinct test trajectories with a scored window, retained: windows kept after the
    filter, legal: the retention denominator of 5.3)}; a structurally inapplicable scene (declared before certification
    from the generator definition) is skipped and named. Returns (ok, reasons)."""
    u = registry.unit(slot.scene)
    if u.kind != "system":
        raise ValueError(f"{slot.key} is not a system slot")
    reasons = []
    wmin, tmin = (COLL_MIN_WINDOWS, COLL_MIN_TRAJ) if slot.quantity == "QA1coll" else (QA1_MIN_WINDOWS, QA1_MIN_TRAJ)
    if windows is None or windows < wmin:
        reasons.append(f"windows<{wmin}")
    if trajectories is None or trajectories < tmin:
        reasons.append(f"trajectories<{tmin}")
    for sc in u.scenes:
        c = scenes.get(sc)
        if c is None:
            reasons.append(f"scene {sc}: no coverage counts")
            continue
        if not c.get("applicable", True):
            reasons.append(f"scene {sc}: structurally inapplicable (not a failure)")
            continue
        if c.get("trajectories", 0) < SCENE_MIN_TRAJ:
            reasons.append(f"under-covered (scene {sc}): trajectories<{SCENE_MIN_TRAJ}")
        legal = c.get("legal", 0)
        if not legal or c.get("retained", 0)/legal < SCENE_MIN_RETENTION:
            reasons.append(f"under-covered (scene {sc}): retention<{SCENE_MIN_RETENTION}")
    failing = [r for r in reasons if "not a failure" not in r]
    return not failing, reasons


def annotate_coverage(record, checks):
    """Freeze the coverage check (prereg 12.4) into the record and re-hash it. checks {slot key: (ok, reasons)} for all
    eight slots, normally from coverage()."""
    keys = {s.key for s in _record_slots(record)}
    if set(checks) != keys:
        raise ValueError(f"coverage needs all {len(keys)} slots, got {sorted(checks)}")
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
    want = _record_slots(record)
    keys = [e.get("slot") for e in record.get("slots", [])]
    if sorted(keys) != sorted(s.key for s in want) or len(set(keys)) != len(keys):
        out.append(f"record must hold exactly the {len(want)} headline slots once each, has {keys}")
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
    if not cov or set(cov) != {s.key for s in want}:
        out.append("coverage check not frozen in the record")
    return out


def certified_slots(record, allow_development=False):
    """Frozen record -> {Slot: CertifiedSlot} for judge.py. A record that is not formal (formal_record_problems) is
    refused unless allow_development, in which case every slot is marked development and judge.py reports every
    result built on it as exploratory. A slot without a frozen coverage check counts as not covered."""
    if record.get("sha256") != record_sha256(record):
        raise ValueError("certification record hash mismatch")
    want = _record_slots(record)
    keys = [e.get("slot") for e in record.get("slots", [])]
    if sorted(keys) != sorted(s.key for s in want) or len(set(keys)) != len(keys):
        raise ValueError(f"certification record must hold exactly the {len(want)} headline slots once each, has {keys}")
    problems = formal_record_problems(record)
    if problems and not allow_development:
        raise ValueError("certification record is not formal: " + "; ".join(problems))
    by_key = {s.key: s for s in want}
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
                     x.min_signal_ok, x.robustness_ok, x.second_reader_ok, np.arange(len(idx)),
                     None if x.strata is None else x.strata[idx])


BORDERLINE_OUTER, BORDERLINE_INNER, BORDERLINE_LEVEL = 200, 200, .80


def borderline_intervals(inputs, record, outer_seed, outer=BORDERLINE_OUTER, inner=BORDERLINE_INNER,
                         p_method="normal", boot=stats.B, allocation=None):
    """For the selected tau only: resample the certification trajectories (clusters) `outer` times, recompute each
    certification probability on the resampled set with `inner` Monte Carlo test sets, and return the 10% and 90%
    quantiles per slot. Each slot's probabilities are recomputed with the same admissible set it was evaluated with in
    the record (`family_mask`): a certified slot with the selected admissible set, an excluded slot with the set of
    the round in which it left (never re-enabling a slot that had already left). outer_seed is registered by E2
    together with the MC seed."""
    tau = tuple(record["selected_tau"])
    adm = np.array([e["certified"] for e in record["slots"]])
    masks = [np.array(e["conditions"].get("family_mask", adm.tolist()), bool) for e in record["slots"]]
    SL = _record_slots(record)
    units = record.get("units")
    scenes = sorted({s.scene for s in SL})
    ncert = {sc: next(inputs[s].M.shape[0] for s in SL if s.scene == sc) for sc in scenes}
    # a system is resampled within its stratum labels (keeps the sampling support of every stratum) [E3 self-chosen]
    groups = {}
    for sc in scenes:
        lab = next(inputs[s].strata for s in SL if s.scene == sc)
        groups[sc] = None if registry.unit(sc).kind == "scene" or lab is None else \
            [np.nonzero(lab == x)[0] for x in registry.stratum_order(registry.unit(sc), lab)]
    res_seq, mc_seq = np.random.SeedSequence(outer_seed).spawn(2)
    rngs = dict(zip(scenes, (np.random.default_rng(c) for c in res_seq.spawn(len(scenes)))))
    mc_seeds = [int(v) for v in mc_seq.generate_state(outer)]
    keys = ("oracle_pass_prob", "sar_pass_prob")
    acc = [dict({k: [] for k in keys}, null_fail_prob={n: [] for n in NULLS_BY_QUANTITY[s.quantity]}) for s in SL]
    for b in range(outer):
        idx = {sc: rngs[sc].integers(0, ncert[sc], ncert[sc]) if groups[sc] is None else
               np.concatenate([g[rngs[sc].integers(0, g.size, g.size)] for g in groups[sc]]) for sc in scenes}
        sim = simulate({s: _take(inputs[s], idx[s.scene]) for s in SL}, mc_seeds[b], draws=inner,
                       boot=boot, p_method=p_method, proxies=False, units=units, allocation=allocation)
        cache = {}
        for si in range(len(SL)):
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
    for si, s in enumerate(SL):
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
            inner=BORDERLINE_INNER, units=None, allocation=None):
    """Complete certification: Monte Carlo with the full rule, tier vectors per family, selection, borderline
    annotation. units: judgement units (default the two Stage 1 scenes). Returns the record to be frozen."""
    sim = simulate(inputs, mc_seed, draws=draws, boot=boot, units=units, allocation=allocation)
    rec = assign_tiers(sim)
    iv, meta = borderline_intervals(inputs, rec, outer_seed, outer=outer, inner=inner, allocation=allocation)
    return annotate_borderline(rec, iv, meta)

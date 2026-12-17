"""Exam v2 judgement: pass / fail / cannot judge, registered comparisons, the 2x2 and credit rule A, scene-level
sentences (preregistration v2.0 sections 12.5, 12.6; protocol addendum r3a T2 and the hypothesis manifest).

Inputs are already-measured answers summed per test trajectory (cluster); the measurement chain (readers, rendering,
projection, window list, intervention assignment) is stage E2, the answer sheets are stage E3. This module only needs:

- SlotTruth per slot: the test trajectory ids of the scene and the per-trajectory denominator M_i (simulator truth:
  sum over the trajectory's windows of ||y - y_s|| for QA1 or ||y(u') - y(u)|| for QA2; trajectories without a window in
  this slot keep M_i = 0 and stay clusters, so every slot of a scene shares the same n and the same resampling);
- Answer per (arm, slot): per-seed numerators E1 [S, n] under the primary reader R1 and E2 [S, n] under the second
  reader R2, the seed ids, and whether the answer covers every window of the frozen window list;
- the frozen certification record (per slot: certified or not, tier r).

Rules implemented (prereg 12.5, 12.6.1):
- seed pooling: E_i = mean over seeds of E1[s, i]; D_hat = sum E_i / sum M_i;
- pass  <=> Holm (pass family of the arm) rejects H0: D >= r, every seed's point estimate <= r, R2 point estimate <= r;
  fail  <=> Holm (fail family) rejects H0: D <= r, and R2 point estimate > r;
  otherwise cannot judge; a Holm rejection contradicted by R2 is 'cannot judge (reader-sensitive)';
- families: one pass and one fail family per arm over the fixed slots of the scenes the arm is registered to run
  (8, or the 4 DW slots); an uncertified slot or an incomplete answer is a placeholder with p = 1;
- comparisons: Delta = D(second) - D(first), positive favours the first-named arm; paired statistic on the same
  windows; win <=> Holm (win family) rejects H0: Delta <= 0, every seed's Delta > 0 (seeds paired by position after
  sorting each arm's seed ids) and the
  R2 Delta > 0; loss is the mirror; otherwise not separated; uncertified slots are placeholders (no conclusion);
- 2x2: sigma_0 (A2 vs A3), sigma_L (A1 vs A4), lambda_LF (A1 vs A2), lambda_TF (A4 vs A3); one family per direction
  over 4 contrasts x slots; credit rule A per slot: p_IUT = max(Holm-adjusted p_win of sigma_L and sigma_0) <= 0.05,
  every seed > 0 and R2 > 0 for both; contrasts involving an excluded arm (A4 diverged or stopped early) are not
  reported and stay placeholders, and credit is then not reported.
- exploratory (prereg section 1, 12.11 item 7): a result built on fewer than three seeds, or on a development
  certification record, is computed and reported but its status does not hold: the status becomes 'exploratory', the
  status it would have had is kept in `exploratory_status`, and no credit or scene-level sentence is written from it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import stats

SCENES = ("double_well", "pendulum")       # prereg 12.2 / addendum T4: fixed slot order
QUANTITIES = ("QA1", "QA2")                # QA1 position, QA2 action response
HORIZONS = (8, 16)                         # headline horizons
FORMAL_SEEDS = (1703, 1704, 1705)          # prereg section 1: formal claims need these three seeds
N_TEST = 200                               # prereg 12.5: every scene's 200 test trajectories are scored
ARMS_FACTORIAL = ("A1", "A2", "A3", "A4")
CONTRASTS = {                              # name: (first, second); value = D(second) - D(first), positive favours first
    "sigma_0": ("A2", "A3"),
    "sigma_L": ("A1", "A4"),
    "lambda_LF": ("A1", "A2"),
    "lambda_TF": ("A4", "A3"),
}
COMPARISONS = {"A1_vs_A3": ("A1", "A3"), "A1_vs_A6": ("A1", "A6")}   # prereg 12.6.1 registered comparisons

PASS, FAIL, CANNOT, READER = "pass", "fail", "cannot_judge", "cannot_judge_reader_sensitive"
NOT_CERTIFIED, INCOMPLETE = "not_certified", "incomplete_answer"
WIN, LOSS, NOT_SEPARATED, NOT_REPORTED = "win", "loss", "not_separated", "not_reported"
EXPLORATORY = "exploratory"


@dataclass(frozen=True, order=True)
class Slot:
    scene: str
    quantity: str
    horizon: int

    @property
    def key(self):
        return f"{self.scene}/{self.quantity}/T{self.horizon}"


SLOTS = tuple(Slot(s, q, t) for s in SCENES for q in QUANTITIES for t in HORIZONS)


def slots_of(scenes):
    """Fixed-order slots of the given scenes (the family of an arm or comparison run on these scenes)."""
    scenes = set(scenes)
    unknown = scenes - set(SCENES)
    if unknown:
        raise ValueError(f"unknown scenes {sorted(unknown)}")
    return tuple(s for s in SLOTS if s.scene in scenes)


@dataclass
class SlotTruth:
    trajectory_ids: np.ndarray      # [n] test trajectory ids (the cluster order)
    M: np.ndarray                   # [n] per-trajectory denominator (simulator truth)

    def __post_init__(self):
        self.trajectory_ids = np.asarray(self.trajectory_ids, np.int64)
        self.M = np.asarray(self.M, np.float64)
        if self.trajectory_ids.shape != self.M.shape or self.M.ndim != 1:
            raise ValueError("trajectory_ids and M must be [n]")
        if len(set(self.trajectory_ids.tolist())) != len(self.trajectory_ids):
            raise ValueError("duplicate trajectory ids")
        if not np.isfinite(self.M).all() or (self.M < 0).any():
            raise ValueError("M must be finite and non-negative")


@dataclass
class Answer:
    """One arm in one slot. E1, E2: [S, n] per-seed numerators (R1, R2) in the truth's trajectory order."""
    seeds: tuple
    trajectory_ids: np.ndarray
    E1: np.ndarray
    E2: np.ndarray | None
    complete: bool = True                       # covers every window of the frozen window list
    window_equal_denominator: bool = False      # per-window error == per-window denominator in every window (D = 1 exactly)

    def __post_init__(self):
        self.seeds = tuple(int(s) for s in self.seeds)
        self.trajectory_ids = np.asarray(self.trajectory_ids, np.int64)
        self.E1 = np.atleast_2d(np.asarray(self.E1, np.float64))
        if self.E2 is not None:
            self.E2 = np.atleast_2d(np.asarray(self.E2, np.float64))
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("duplicate seeds")
        for name, arr in (("E1", self.E1), ("E2", self.E2)):
            if arr is None:
                continue
            if arr.shape != (len(self.seeds), self.trajectory_ids.shape[0]):
                raise ValueError(f"{name} shape {arr.shape} != (seeds, trajectories)")
            if not np.isfinite(arr).all() or (arr < 0).any():
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass
class CertifiedSlot:
    """Frozen certification outcome of one slot (from certify.py)."""
    certified: bool
    tier: float
    reason: str = ""
    coverage_ok: bool = False       # test-set coverage (prereg 12.4); no evidence means not covered
    development: bool = False       # from a development (not formal) certification record: results are exploratory


@lru_cache(maxsize=1)
def _registered_counts():
    return stats.scene_draws({sc: N_TEST for sc in SCENES})


def _check_scenes(truths, counts, family):
    """Every slot of a scene must use the same test trajectories in the same order (one cluster order per scene, shared
    with the resampling counts). Returns the reasons why the inputs are not at the registered formal scale ([] if they
    are): each scene must have n = 200 test trajectories and use exactly the registered counts (B = 10000 from
    SeedSequence(20261215), prereg 12.5, 12.11 item 4). Results on other inputs are computed but exploratory."""
    first = {}
    for s in family:
        t = truths.get(s)
        if t is None:
            continue
        if s.scene not in first:
            first[s.scene] = (s, t)
        elif not np.array_equal(first[s.scene][1].trajectory_ids, t.trajectory_ids):
            raise ValueError(f"{s.key}: test trajectories differ from {first[s.scene][0].key} (order or membership)")
    for sc, (s, t) in first.items():
        c = counts.get(sc)
        if c is None or np.asarray(c).ndim != 2 or np.asarray(c).shape[1] != t.trajectory_ids.shape[0]:
            raise ValueError(f"{sc}: resampling counts missing or not [B, n] for the scene's trajectories")
    problems = []
    for sc, (s, t) in sorted(first.items()):
        n = t.trajectory_ids.shape[0]
        if n != N_TEST:
            problems.append(f"{sc}: {n} test trajectories, not {N_TEST}")
        elif not np.array_equal(np.asarray(counts[sc]), _registered_counts()[sc]):
            problems.append(f"{sc}: resampling counts are not the registered B = {stats.B} draws of seed {stats.SEED}")
    return problems


def _aligned(answer, truth, slot, arm):
    if not np.array_equal(answer.trajectory_ids, truth.trajectory_ids):
        raise ValueError(f"{arm} {slot.key}: answer trajectories are not in the truth's order")


def _usable(answer, truth, slot, arm):
    """(usable, reason): an answer is usable iff present, complete and read by both readers."""
    if answer is None:
        return False, "no answer"
    _aligned(answer, truth, slot, arm)
    if not answer.complete:
        return False, "answer does not cover the frozen window list"
    if answer.E2 is None:
        return False, "no second-reader answer"
    return True, ""


def _check_constant(answer, truth, slot, arm):
    if answer.window_equal_denominator:
        for arr in (answer.E1, answer.E2):
            if not np.allclose(arr, truth.M[None, :], rtol=1e-12, atol=0.):
                raise ValueError(f"{arm} {slot.key}: flagged window-equal-denominator but cluster sums differ from M")
        return True
    return False


@dataclass
class SlotResult:
    slot: Slot
    status: str
    tier: float | None = None
    d_hat: float | None = None
    d_r2: float | None = None
    seed_d: dict = field(default_factory=dict)
    se: float | None = None
    ci: tuple | None = None
    p_pass: float = 1.
    p_fail: float = 1.
    p_pass_holm: float = 1.
    p_fail_holm: float = 1.
    reason: str = ""
    diagnostics: dict = field(default_factory=dict)
    exploratory: bool = False
    exploratory_status: str | None = None

    def as_dict(self):
        return {"slot": self.slot.key, "status": self.status, "exploratory": self.exploratory,
                "exploratory_status": self.exploratory_status, "tier": self.tier, "D": self.d_hat, "D_R2": self.d_r2,
                "D_by_seed": {str(k): v for k, v in self.seed_d.items()}, "se": self.se,
                "ci95": list(self.ci) if self.ci else None, "p_pass": self.p_pass, "p_fail": self.p_fail,
                "p_pass_holm": self.p_pass_holm, "p_fail_holm": self.p_fail_holm, "reason": self.reason,
                "diagnostics": self.diagnostics}


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


def judge_absolute(arm, answers, truths, cert, counts, scenes):
    """Absolute judgement of one arm (prereg 12.5).

    answers {Slot: Answer}; truths {Slot: SlotTruth}; cert {Slot: CertifiedSlot}; counts {scene: [B, n] counts};
    scenes: the scenes the arm is registered to run (fixes the family before any answer is read).
    Returns (results [SlotResult] in family order, summary dict)."""
    family = slots_of(scenes)
    scale = _check_scenes(truths, counts, family)
    results = []
    for slot in family:
        c = cert[slot]
        res = SlotResult(slot, CANNOT, tier=c.tier)
        if not c.certified:
            res.status, res.reason = NOT_CERTIFIED, c.reason or "slot not certified"
            results.append(res)
            continue
        truth, ans = truths[slot], answers.get(slot)
        ok, why = _usable(ans, truth, slot, arm)
        if not ok:
            res.status, res.reason = INCOMPLETE, why
            results.append(res)
            continue
        r = c.tier
        res.exploratory = len(ans.seeds) < len(FORMAL_SEEDS) or c.development or bool(scale)
        res.seed_d = {sd: stats.ratio(ans.E1[j], truth.M) for j, sd in enumerate(ans.seeds)}
        res.d_r2 = _f(stats.ratio(ans.E2.mean(0), truth.M))
        if _check_constant(ans, truth, slot, arm):
            res.d_hat = 1.
            res.p_pass, res.p_fail = stats.exact_constant_pvalues(r, 1.)
            res.diagnostics = {"exact_constant": True}
        else:
            e = ans.E1.mean(0)
            boot = stats.boot_ratio(e, truth.M, counts[slot.scene])
            p_pass, p_fail, info = stats.absolute_pvalues(boot, r)
            res.d_hat, res.se = _f(boot.d_hat[0]), _f(boot.se_hat[0])
            lo, hi = stats.interval(boot, max(np.nan_to_num(boot.d_hat[0]), r))
            res.ci = (_f(lo[0]), _f(hi[0]))
            res.p_pass, res.p_fail = float(p_pass[0]), float(p_fail[0])
            res.diagnostics = {"exact_constant": False, "zero_se": bool(info["zero_se"][0]),
                               "n_zero_denominator_replicates": int(info["n_zero_den"][0]),
                               "n_zero_se_replicates": int(info["n_zero_se"][0])}
            if not boot.defined[0]:
                res.reason = "denominator sum is zero"
        results.append(res)
    adj_pass = stats.holm_adjust([x.p_pass for x in results])
    adj_fail = stats.holm_adjust([x.p_fail for x in results])
    for x, ap, af in zip(results, adj_pass, adj_fail):
        x.p_pass_holm, x.p_fail_holm = float(ap), float(af)
        if x.status in (NOT_CERTIFIED, INCOMPLETE):
            continue
        r = x.tier
        rej_pass, rej_fail = stats.rejected(ap), stats.rejected(af)
        seeds_ok = all(np.isfinite(v) and v <= r for v in x.seed_d.values())
        r2 = x.d_r2
        if rej_pass and rej_fail:
            x.status, x.reason = CANNOT, "both directions rejected (should not happen)"
        elif rej_pass:
            r2_bad = r2 is None or r2 > r
            if r2_bad:
                x.status, x.reason = READER, "R1 rejects D >= r but the R2 point estimate is above the tier"
                if not seeds_ok:
                    x.reason += "; a seed's point estimate is also above the tier"
            elif not seeds_ok:
                x.status, x.reason = CANNOT, "a seed's point estimate is above the tier"
            else:
                x.status = PASS
        elif rej_fail:
            if r2 is None or r2 <= r:
                x.status, x.reason = READER, "R1 rejects D <= r but the R2 point estimate is within the tier"
            else:
                x.status = FAIL
        else:
            x.status = CANNOT
            x.reason = x.reason or "neither direction rejected after Holm"
    for x in results:
        _mark_exploratory(x)
    seeds = {tuple(a.seeds) for s, a in answers.items() if s in family and a is not None}
    why = list(scale)
    if not seeds or any(len(sd) < len(FORMAL_SEEDS) for sd in seeds):
        why.append("fewer than three seeds")
    if any(cert[s].development for s in family):
        why.append("development certification record")
    if any(x.exploratory for x in results) and not why:
        why.append("exploratory slot results")
    summary = {"arm": arm, "family": [s.key for s in family], "alpha": stats.ALPHA,
               "seeds": sorted({sd for t in seeds for sd in t}), "exploratory": bool(why),
               "exploratory_reasons": why}
    return results, summary


def _mark_exploratory(x):
    if x.exploratory and x.status not in (NOT_CERTIFIED, INCOMPLETE, NOT_REPORTED):
        x.exploratory_status, x.status = x.status, EXPLORATORY


@dataclass
class ContrastResult:
    name: str
    slot: Slot
    status: str
    delta: float | None = None
    delta_r2: float | None = None
    seed_delta: dict = field(default_factory=dict)
    se: float | None = None
    ci: tuple | None = None
    p_win: float = 1.
    p_loss: float = 1.
    p_win_holm: float = 1.
    p_loss_holm: float = 1.
    reason: str = ""
    diagnostics: dict = field(default_factory=dict)
    exploratory: bool = False
    exploratory_status: str | None = None

    def as_dict(self):
        return {"contrast": self.name, "slot": self.slot.key, "status": self.status, "exploratory": self.exploratory,
                "exploratory_status": self.exploratory_status, "Delta": self.delta,
                "Delta_R2": self.delta_r2, "Delta_by_seed": {str(k): v for k, v in self.seed_delta.items()},
                "se": self.se, "ci95": list(self.ci) if self.ci else None, "p_win": self.p_win, "p_loss": self.p_loss,
                "p_win_holm": self.p_win_holm, "p_loss_holm": self.p_loss_holm, "reason": self.reason,
                "diagnostics": self.diagnostics}


def _contrast_raw(name, first, second, slot, answers, truths, cert, counts, excluded, scale=()):
    """Raw (pre-Holm) contrast in one slot. answers {arm: {Slot: Answer}}."""
    res = ContrastResult(name, slot, NOT_SEPARATED)
    if first in excluded or second in excluded:
        res.status, res.reason = NOT_REPORTED, "an arm of this contrast diverged or stopped early"
        return res
    c = cert[slot]
    if not c.certified:
        res.status, res.reason = NOT_CERTIFIED, c.reason or "slot not certified"
        return res
    truth = truths[slot]
    ax, ay = answers.get(first, {}).get(slot), answers.get(second, {}).get(slot)
    for arm, a in ((first, ax), (second, ay)):
        ok, why = _usable(a, truth, slot, arm)
        if not ok:
            res.status, res.reason = INCOMPLETE, f"{arm}: {why}"
            return res
    if len(ax.seeds) != len(ay.seeds):
        res.status, res.reason = INCOMPLETE, "the two arms have different numbers of seeds"
        return res
    res.exploratory = len(ax.seeds) < len(FORMAL_SEEDS) or c.development or bool(scale)
    # seeds are paired by seed position: each arm's seeds sorted by id. In the original analysis both arms have
    # 1703-1705, so this is pairing by seed id; in the conditional version (prereg 8.2.4) a control arm's three kept
    # runs, sorted by id, are positions 1-3 (evaluation thread, 2026-12-17 01:28 UTC).
    ix, iy = np.argsort(ax.seeds, kind="stable"), np.argsort(ay.seeds, kind="stable")
    ex1, ex2, ey1, ey2 = ax.E1[ix], ax.E2[ix], ay.E1[iy], ay.E2[iy]
    res.seed_delta = {f"{ax.seeds[a]}-{ay.seeds[b]}": stats.ratio(ey1[j] - ex1[j], truth.M)
                      for j, (a, b) in enumerate(zip(ix, iy))}
    res.delta_r2 = _f(stats.ratio(ey2.mean(0) - ex2.mean(0), truth.M))
    g = ey1.mean(0) - ex1.mean(0)
    boot = stats.boot_ratio(g, truth.M, counts[slot.scene])
    lx, ly = stats.ratio(ex1.mean(0), truth.M), stats.ratio(ey1.mean(0), truth.M)
    p_win, p_loss, info = stats.paired_pvalues(boot, lx, ly)
    res.delta, res.se = _f(boot.d_hat[0]), _f(boot.se_hat[0])
    lo, hi = stats.interval(boot, max(abs(np.nan_to_num(boot.d_hat[0])), lx, ly))
    res.ci = (_f(lo[0]), _f(hi[0]))
    res.p_win, res.p_loss = float(p_win[0]), float(p_loss[0])
    res.diagnostics = {"zero_se": bool(info["zero_se"][0]), "n_zero_denominator_replicates": int(info["n_zero_den"][0]),
                       "n_zero_se_replicates": int(info["n_zero_se"][0]), "D_first": _f(lx), "D_second": _f(ly)}
    return res


def _decide_contrasts(rows):
    """Holm over one family per direction (rows: all ContrastResults of the family, fixed order) and decide."""
    adj_w = stats.holm_adjust([x.p_win for x in rows])
    adj_l = stats.holm_adjust([x.p_loss for x in rows])
    for x, aw, al in zip(rows, adj_w, adj_l):
        x.p_win_holm, x.p_loss_holm = float(aw), float(al)
        if x.status in (NOT_CERTIFIED, INCOMPLETE, NOT_REPORTED):
            continue
        sd = list(x.seed_delta.values())
        rej_w, rej_l = stats.rejected(aw), stats.rejected(al)
        if rej_w and rej_l:
            x.status, x.reason = NOT_SEPARATED, "both directions rejected (should not happen)"
        elif rej_w:
            if not all(v > 0 for v in sd):
                x.status, x.reason = NOT_SEPARATED, "seeds disagree in sign"
            elif x.delta_r2 is None or not x.delta_r2 > 0:
                x.status, x.reason = NOT_SEPARATED, "R2 does not agree in sign (reader-sensitive)"
            else:
                x.status = WIN
        elif rej_l:
            if not all(v < 0 for v in sd):
                x.status, x.reason = NOT_SEPARATED, "seeds disagree in sign"
            elif x.delta_r2 is None or not x.delta_r2 < 0:
                x.status, x.reason = NOT_SEPARATED, "R2 does not agree in sign (reader-sensitive)"
            else:
                x.status = LOSS
        else:
            x.status = NOT_SEPARATED
    for x in rows:
        _mark_exploratory(x)
    return rows


def judge_comparison(name, first, second, answers, truths, cert, counts, scenes, excluded=()):
    """A registered comparison (prereg 12.6.1). scenes: scenes where both arms are registered to run.
    Returns [ContrastResult] in fixed slot order (one win family and one loss family over these slots)."""
    family = slots_of(scenes)
    scale = _check_scenes(truths, counts, family)
    rows = [_contrast_raw(name, first, second, s, answers, truths, cert, counts, set(excluded), scale) for s in family]
    return _decide_contrasts(rows)


def judge_factorial(answers, truths, cert, counts, scenes=SCENES, excluded=()):
    """The 2x2 (prereg 12.6.1, 12.6.3). One family per direction over the fixed 4 contrasts x 8 slots (contrast-major,
    fixed order); a slot without answers is an incomplete placeholder, so the family never shrinks. `scenes` must be
    both scenes (kept only so that a narrower call fails loudly).
    Returns (rows {contrast: [ContrastResult]}, credit {slot key: dict})."""
    if set(scenes) != set(SCENES):
        raise ValueError("the 2x2 families are fixed at 4 contrasts x 8 slots (prereg 12.6.1); scenes must be both")
    family = SLOTS
    scale = _check_scenes(truths, counts, family)
    excluded = set(excluded)
    rows = [_contrast_raw(c, *CONTRASTS[c], s, answers, truths, cert, counts, excluded, scale)
            for c in CONTRASTS for s in family]
    _decide_contrasts(rows)
    by = {c: [x for x in rows if x.name == c] for c in CONTRASTS}
    credit = {}
    for i, s in enumerate(family):
        sl, s0 = by["sigma_L"][i], by["sigma_0"][i]
        if NOT_REPORTED in (sl.status, s0.status):
            credit[s.key] = {"status": NOT_REPORTED, "p_iut": None,
                             "reason": "A4 diverged or stopped early: credit attribution is not reported"}
            continue
        if NOT_CERTIFIED in (sl.status, s0.status):
            credit[s.key] = {"status": NOT_CERTIFIED, "p_iut": None, "reason": "slot not certified"}
            continue
        if INCOMPLETE in (sl.status, s0.status):
            credit[s.key] = {"status": INCOMPLETE, "p_iut": None, "reason": "an answer is missing or incomplete"}
            continue
        p_iut = max(sl.p_win_holm, s0.p_win_holm)
        seeds_ok = all(v > 0 for v in sl.seed_delta.values()) and all(v > 0 for v in s0.seed_delta.values()) \
            and bool(sl.seed_delta) and bool(s0.seed_delta)
        r2_ok = sl.delta_r2 is not None and s0.delta_r2 is not None and sl.delta_r2 > 0 and s0.delta_r2 > 0
        holds = bool(stats.rejected(p_iut)) and seeds_ok and r2_ok
        status = "holds" if holds else "not_shown"
        entry = {"status": status, "p_iut": p_iut, "seeds_positive": seeds_ok, "r2_positive": r2_ok}
        if sl.exploratory or s0.exploratory:
            entry["status"], entry["exploratory_status"] = EXPLORATORY, status
        credit[s.key] = entry
    return by, credit


# ---- prereg 12.6.2: scene-level sentences ----

def scene_statement(scene, a1, comparison, cert, comparator_ok=True, comparator=None):
    """'A1 learns better dynamics than C in scene S' and its fallbacks (prereg 12.6.2).

    a1: [SlotResult] of A1 (any family containing this scene's slots); comparison: [ContrastResult] of A1 vs C;
    cert {Slot: CertifiedSlot}; comparator_ok: the 8.2.3 premise (C's action pathway did not collapse, or both analyses
    hold after replacement); comparator: optional [SlotResult] of C, for the cell clauses 'C exceeds the tolerance'
    (A1 passes, C fails) and 'both meet the standard, not separated'. Returns a dict with a statement code and the slot
    lists behind it."""
    slots = slots_of([scene])
    a1 = {x.slot: x for x in a1 if x.slot.scene == scene}
    comp = {x.slot: x for x in comparison if x.slot.scene == scene}
    certified = [s for s in slots if cert[s].certified]
    covered = all(cert[s].coverage_ok for s in slots)
    passes = [s for s in slots if a1.get(s) is not None and a1[s].status == PASS]
    wins = [s for s in slots if comp.get(s) is not None and comp[s].status == WIN]
    keys = lambda xs: [s.key for s in xs]
    cres = {x.slot: x for x in (comparator or ()) if x.slot.scene == scene}
    c_fail = [s for s in passes if cres.get(s) is not None and cres[s].status == FAIL]
    both = [s for s in passes if cres.get(s) is not None and cres[s].status == PASS and comp.get(s) is not None
            and comp[s].status == NOT_SEPARATED]
    exploratory = any(x.status == EXPLORATORY for x in list(a1.values()) + list(comp.values()) + list(cres.values()))
    out = {"scene": scene, "certified": keys(certified), "a1_pass": keys(passes), "a1_win": keys(wins),
           "coverage_ok": covered, "comparator_premise_ok": bool(comparator_ok),
           "comparator_exceeds_tolerance": keys(c_fail), "both_meet_not_separated": keys(both),
           "exploratory": exploratory}
    if exploratory:
        out["statement"] = "exploratory_only"      # fewer than three seeds or development certification: no sentence
        return out
    if len(certified) < len(slots) or not covered:
        out["statement"] = "cells_only"            # no scene-level sentence; name the certified cells
        return out
    all_pass, all_win = len(passes) == len(slots), len(wins) == len(slots)
    if all_pass and all_win:
        out["statement"] = "better_dynamics" if comparator_ok else "better_dynamics_withheld_comparator_collapse"
    elif all_win:
        out["statement"] = "more_accurate_all_cells_standard_met_in_some"
    elif all_pass:
        # 'A1 meets the standard; more accurate than C in cells X' only when X is not empty
        out["statement"] = "meets_standard_more_accurate_in_some" if wins else "meets_standard"
    else:
        out["statement"] = "cells_only"
    return out


def not_only_consistency(scene, better_vs_a3, credit, a2, lambda_tf):
    """'This advantage cannot be explained by the consistency loss alone' (prereg 12.6.2 (i)-(iv)).

    better_vs_a3: scene_statement(...) for C = A3; credit: judge_factorial credit dict; a2: [SlotResult] of A2;
    lambda_tf: [ContrastResult] of lambda_TF. Returns dict(holds, conditions, a2_clause)."""
    slots = slots_of([scene])
    a2 = {x.slot: x for x in a2 if x.slot.scene == scene}
    ltf = {x.slot: x for x in lambda_tf if x.slot.scene == scene}
    cond = {
        "i_better_than_A3": better_vs_a3.get("statement") == "better_dynamics",
        "ii_credit_A_all_cells": all(credit.get(s.key, {}).get("status") == "holds" for s in slots),
        "iii_A2_passes_all_cells": all(a2.get(s) is not None and a2[s].status == PASS for s in slots),
        "iv_no_A4_dragged_down_cell": all(ltf.get(s) is None or ltf[s].status != LOSS for s in slots),
    }
    holds = all(cond.values())
    exploratory = any(x.status == EXPLORATORY for x in list(a2.values()) + list(ltf.values())) \
        or any(credit.get(s.key, {}).get("status") == EXPLORATORY for s in slots) \
        or better_vs_a3.get("statement") == "exploratory_only"
    out = {"scene": scene, "holds": holds and not exploratory, "conditions": cond, "a2_clause": False,
           "exploratory": exploratory}
    if exploratory:
        return out
    if cond["i_better_than_A3"] and cond["ii_credit_A_all_cells"] and cond["iv_no_A4_dragged_down_cell"] \
            and not cond["iii_A2_passes_all_cells"]:
        out["a2_clause"] = True   # write: A2 without the consistency loss did not meet the standard; A1 with it did
    return out

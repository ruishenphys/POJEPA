"""Data spec v1.4 dataset path of the law-audit systems (segment V14-integ, 2026-12-18).

A spec=4 dataset string (physlaw.core.V14_SPEC) of a law-audit system means:
  model      the v1.4 model of the system (model(): M1 OscillatorNet.v14() with gamma 35 % zero else U[0, 0.1] (Jerry 2026-12-17
             15:23 UTC card B), M3 UnequalCollisions("v1.4") (tilt g0 and aimed contact speeds of schedule.V14_PHYSICS), the
             V14-new and V14-split scenes as registered);
  actions    the v1.4 schedule row (schedule.SYSTEMS_V14, version "v14", stream 1): per-length floors, rests, M1 reverse pairing
             (Jerry 2026-12-18 09:41 UTC card, option B "同盘来回推"), the projectile's upward-only pushes, M3 prefix aim + suffix;
  protocol   horizon 64, context 32, registered starts 32..56 (time_index.V14_PROTOCOL);
  acceptance every trajectory passes the post-generation acceptance (Jerry 2026-12-17 16:03 UTC; learnability.AcceptRule): a
             full-window segment below 3 sigma (removing it moves no body by 3 sigma within the push and 16 ticks after) rejects
             the whole trajectory, which is regenerated from learnability.retry_entropy (coefficients, initial values, actions;
             the protocol class of attempt 0 kept, so the registered class mix holds); attempt 0 is bit-identical to generation
             without acceptance. Segments cut by the clip end are counted only (Jerry 15:22 UTC card 1, option C).

accepted(system, id, mode, shape) gives the accepted (setup, schedule, attempt, report) of one dataset id; systems.LawSystem and
systems.law_controls read it for spec=4, and record() is the per-trajectory manifest field. Where each system's acceptance lives:
  V14-split pucks   textbook_m2.TextbookPucks.generate_accepted (its own segment check, wall reasons, integrator refusals);
  M3                collisions.UnequalCollisions.accept (attempts kept in the model instance, plan cache per attempt);
  M1, V14-new and   accept_generic() here: the same rule on the event-driven disc models and the rotation scenes (judged
  V14-rotation      points: physlaw.rotation_scenes visible_points; the production integrator,
                    LawModel.trajectory / advance), the M1 class-D drive judged as one action (tools/v14_m1_check.py runs()).
summarize() turns the per-trajectory reports of one dataset into its acceptance summary (reject share and the 1 % alarm, rejects
by class and by class / push length, cut segments, integrator refusals, the selection-bias cells of textbook_m2.acceptance_cells,
and for M1 the rejects per damping bin). Nothing here encodes or trains.
"""
from dataclasses import dataclass, replace
import math

import numpy as np

from . import core, learnability, schedule, textbook
from .core import Setup

HORIZON = schedule.HORIZON
CACHE = 4096                  # accepted() keeps this many ids (FIFO); a pure function of (system, id, mode, shape)

_MODELS = {}
_CACHE = {}


def model(name: str) -> core.LawModel:
    """The v1.4 model of a law-audit system (one instance per process: M3 keeps its accepted attempts and plan cache in it)."""
    if name not in core.V14_SYSTEMS:
        raise ValueError(f"{name!r} has no v1.4 dataset string (v1.4 law systems: {core.V14_SYSTEMS})")
    if name not in _MODELS:
        if name == "oscillator_net":
            from .mechanics import OscillatorNet
            _MODELS[name] = OscillatorNet.v14()
        elif name == "unequal_collisions":
            from .collisions import UnequalCollisions
            _MODELS[name] = UnequalCollisions("v1.4")
        else:
            _MODELS[name] = core.model(name)
    return _MODELS[name]


def kind(name: str) -> str:
    """Which acceptance implementation a system uses: "pucks" (V14-split), "m3" or "generic" (M1, V14-new)."""
    from .textbook_m2 import TextbookPucks
    m = model(name)
    if isinstance(m, TextbookPucks):
        return "pucks"
    if name == "unequal_collisions":
        return "m3"
    return "generic"


@dataclass(frozen=True)
class Accepted:
    system: str
    trajectory_id: int
    mode: str
    shape: str | None
    attempt: int
    setup: Setup
    schedule: schedule.Schedule
    report: dict


# ———————————————————— the generic acceptance (M1, V14-new): the TextbookPucks rule on any disc model ————————————————————
def plan(name: str, trajectory_id: int, attempt: int = 0) -> schedule.Schedule:
    """The v1.4 schedule of an id at an acceptance attempt: attempt 0 = stream 1 (core.rng), attempt a >= 1 = the retry entropy of
    stream 1 with the protocol class of attempt 0 forced (TextbookPucks.plan's rule). Open loop: never reads a state."""
    if attempt == 0:
        return schedule.generate(name, core.rng(name, trajectory_id, core.STREAM_ACTION), HORIZON, version="v14")
    cls = plan(name, trajectory_id).cls
    g = learnability.rng_retry(attempt, *core.entropy(name, trajectory_id, core.STREAM_ACTION))
    return schedule.generate(name, g, HORIZON, cls, version="v14")


def setup_at(name: str, trajectory_id: int, mode: str, shape: str | None, attempt: int, sch: schedule.Schedule) -> Setup:
    """model(name).setup under the streams of an acceptance attempt (every core.rng draw: coefficients 16, initial values 0,
    appearance 14; textbook_m2._attempt), the bodies at rest when the row says a0_rest_start and the class is A0 (M1), and the
    catalog fields and the attempt in meta."""
    from .textbook_m2 import _attempt
    m = model(name)
    with _attempt(attempt):
        st = m.setup(trajectory_id, mode, shape)
    geo = dict(st.geometry)
    at_rest = bool(schedule.schedule_of(name, "v14").a0_rest_start and sch.cls == "A0")
    if at_rest:
        geo["v0"] = np.zeros_like(geo["v0"])
    return Setup(st.system, st.trajectory_id, st.params, {**st.meta, **_catalog(name, st), "at_rest": at_rest,
                                                           "accept_attempt": int(attempt)}, geo, st.appearance)


def _catalog(name: str, st: Setup) -> dict:
    """Catalog fields of the trajectory's scene (textbook.catalog_meta; multi-scene generators by their generator_scene_id)."""
    if name in textbook.SCENE_OF:
        return textbook.catalog_meta(name)
    scene = st.meta["generator_scene_id"].split("/", 1)[1]
    return textbook.catalog_meta(name, scene)


def actions_of(sch: schedule.Schedule) -> list:
    """The judged actions of a schedule: (start, end, phase) of every non-zero segment; class D: the whole drive (t0, H) as one
    action (tools/v14_m1_check.py runs(): the drive is one action, not one segment per tick)."""
    if sch.cls == "D":
        return [(int(sch.drive["t0"]), sch.horizon, "drive")]
    return [(s.start, s.end, s.phase) for s in sch.segments if s.end > s.start and any(s.value)]


def _points(m: core.LawModel, st: Setup, X: np.ndarray) -> np.ndarray:
    """Judged points [F, n, 2] in px: the model's visible_points (rotation scenes: the wheel's marker dot; the cylinder's centre
    and marker dot, V14-rotation) or the 2 n body positions at the start of the state (disc models)."""
    if hasattr(m, "visible_points"):
        return m.visible_points(X, st)
    n = m.n_of(st)
    return X[:, :2*n].reshape(len(X), n, 2)


def segment_report(m: core.LawModel, st: Setup, sch: schedule.Schedule, X: np.ndarray, rule: learnability.AcceptRule) -> dict:
    """Production counterfactual of every judged action (zero on [start, end), every other action as recorded, continued from the
    true state at the start with LawModel.advance), peak of the largest per-body position difference over ticks start ..
    min(end + after, H) (TextbookPucks.segment_report's window; the state starts with the 2 n body positions). A drive is
    always a full window. -> {"fail": [(start, end, peak px, None)], "cut_fail", "n_full", "n_cut", "seg": [(|u|, passes)]}."""
    u = sch.u
    P = _points(m, st, X)                                        # index f = tick f - 1
    out = {"fail": [], "cut_fail": 0, "n_full": 0, "n_cut": 0, "seg": []}
    for a, b, phase in actions_of(sch):
        full = phase == "drive" or b+rule.after <= HORIZON
        w = min(b+rule.after, HORIZON)
        uz = u.copy(); uz[a:b] = 0.
        Y = m.advance(X[a+1], uz, st, a, w-a)
        Q = _points(m, st, Y)
        peak = float(np.linalg.norm(Q-P[a+1:w+2], axis=-1).max())
        ok = peak >= rule.k*rule.sigma
        out["n_full" if full else "n_cut"] += 1
        if full:
            mag = sch.drive["amplitude"] if phase == "drive" else float(np.hypot(*u[a]))
            out["seg"].append((float(mag), bool(ok)))
        if ok:
            continue
        if not full:
            out["cut_fail"] += 1
            continue
        out["fail"].append((a, b, peak, None))
    return out


def accept_generic(name: str, trajectory_id: int, mode: str = "train", shape: str | None = None,
                   rule: learnability.AcceptRule | None = None) -> tuple:
    """TextbookPucks.generate_accepted's loop on a disc model: attempt 0, 1, ... until no full-window action stays under k sigma;
    an integrator refusal of the trajectory or of a counterfactual rejects the attempt (counted under "error"). At most
    rule.max_attempts generations, then raises. -> (setup, schedule, states, report) with the report keys of TextbookPucks."""
    rule = rule or learnability.AcceptRule()
    m = model(name)
    rejected, attempts = [], []
    for a in range(rule.max_attempts):
        sch = plan(name, trajectory_id, a)
        st = setup_at(name, trajectory_id, mode, shape, a, sch)
        coef = {k: float(v) for k, v in st.params.items() if isinstance(v, (int, float))}
        try:
            X = m.trajectory(st, sch.u)
        except RuntimeError as e:     # integrator refusal / divergence: counted, regenerated (as TextbookPucks; a ValueError
            # is a caller error and propagates: V14-integ-fix1, Codex P2-2 one exception policy for all three kinds)
            rejected.append({"attempt": a, "cls": sch.cls, "fail": [], "error": str(e)[:200]})
            attempts.append({"params": coef, "rejected": True, "seg": []})
            continue
        bad = m.inadmissible(X, st) if hasattr(m, "inadmissible") else []
        if bad:                       # V14-rotation fix 1: an inadmissible trajectory (rotation scenes: angle aliasing) is
            rejected.append({"attempt": a, "cls": sch.cls, "fail": bad})       # rejected like a failing segment
            attempts.append({"params": coef, "rejected": True, "seg": []})
            continue
        try:
            rep = segment_report(m, st, sch, X, rule)
        except RuntimeError as e:     # visibility cannot be judged -> rejected, counted
            rejected.append({"attempt": a, "cls": sch.cls, "fail": [], "error": "counterfactual: "+str(e)[:200]})
            attempts.append({"params": coef, "rejected": True, "seg": []})
            continue
        attempts.append({"params": coef, "rejected": bool(rep["fail"]), "seg": rep["seg"]})
        if not rep["fail"]:
            return st, sch, X, {"attempt": a, "rejected": rejected, "cut_fail": rep["cut_fail"], "n_full": rep["n_full"],
                                "n_cut": rep["n_cut"], "attempts": attempts}
        rejected.append({"attempt": a, "cls": sch.cls, "fail": rep["fail"]})
    raise RuntimeError(f"{name} {trajectory_id}: rejected {rule.max_attempts} times; the parameters need revisiting")


# ———————————————————— one entry point for every v1.4 law system ————————————————————
def _m3_schedule(p: dict) -> schedule.Schedule:
    """M3's prefix (stream 1, cut at t_aim) + suffix (stream 21) as one Schedule (segments in time order, covering [0, H))."""
    meta = {**p["schedule"].meta, "t_aim": p["t_aim"], "splice": p["splice"]}
    return schedule.Schedule(p["cls"], HORIZON, list(p["prefix"])+list(p["suffix"]), meta=meta)


def accepted(name: str, trajectory_id: int, mode: str = "train", shape: str | None = None) -> Accepted:
    """The accepted generation of one dataset id of a v1.4 law system (cached). mode = the prand knob (train / combo / extrap),
    shape = the shape knob (None = training mix)."""
    if mode not in core.MODES:
        raise ValueError(f"mode must be one of {core.MODES}")
    key = (name, int(trajectory_id), mode, shape)
    if key in _CACHE:
        return _CACHE[key]
    m = model(name)
    k = kind(name)
    if k == "pucks":
        st, sch, _, rep = m.generate_accepted(trajectory_id, mode, shape)
    elif k == "m3":
        rep = m.accept(trajectory_id, mode=mode, shape=shape)
        st = m.setup(trajectory_id, mode=mode, shape=shape)       # under the accepted attempt (m._attempt)
        st = replace(st, meta={**st.meta, **_catalog(name, st), "accept_attempt": int(rep["attempt"])})
        sch = _m3_schedule(m.plan(trajectory_id))
        err = {e["attempt"]: e["error"] for e in rep.get("errors", [])}
        rep = {**rep, "rejected": [{"attempt": a, "fail": [tuple(f)+(None,) for f in fail],
                                    **({"error": err[a]} if a in err else {})} for a, fail in rep["rejected"]]}
    else:
        st, sch, _, rep = accept_generic(name, trajectory_id, mode, shape)
    if k == "m3" and not np.array_equal(sch.u, m.actions(trajectory_id)):
        raise AssertionError("M3 schedule and plan actions disagree")
    acc = Accepted(name, int(trajectory_id), mode, shape, int(rep["attempt"]), st, sch, rep)
    if len(_CACHE) >= CACHE:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = acc
    return acc


def record(acc: Accepted) -> dict:
    """The per-trajectory manifest field (controls.schedule): schedule.record of the accepted schedule plus "acceptance": the
    accepted attempt, the rejected attempts (failing segments (start, end, peak px, reason) or the integrator error), the
    cut segments below the line (counted only), the judged full / cut segment counts, and the catalog fields."""
    r = schedule.record(acc.schedule)
    rej = []
    for x in acc.report["rejected"]:
        item = {"attempt": int(x["attempt"]), "fail": [[int(a), int(b), float(p), w] for a, b, p, w in x.get("fail", [])]}
        if x.get("error"):
            item["error"] = x["error"]
        rej.append(item)
    cat = {k: acc.setup.meta.get(k) for k in ("physics_system", "system_order", "scene_order", "held_out") if k in acc.setup.meta}
    return {**r, "version": "v14", "spec": core.V14_SPEC,
            "acceptance": {"attempt": acc.attempt, "rejected": rej, "cut_fail": int(acc.report["cut_fail"]),
                           "n_full": int(acc.report["n_full"]), "n_cut": int(acc.report["n_cut"]),
                           "rule": rule_record()},
            "catalog": cat, "generator_scene_id": acc.setup.meta.get("generator_scene_id")}


def rule_record(rule: learnability.AcceptRule | None = None) -> dict:
    rule = rule or learnability.AcceptRule()
    return {"sigma_px": rule.sigma, "k": rule.k, "after": rule.after, "line_px": rule.k*rule.sigma,
            "max_reject": rule.max_reject, "max_cell_reject": rule.max_cell_reject, "min_cell": rule.min_cell,
            "max_attempts": rule.max_attempts, "retry_tag": learnability.RETRY_TAG}


# ———————————————————— dataset summary ————————————————————
# M1 damping bins under v1.4 (V14-integ): gamma is 35 % exactly 0, else U[0, 0.1] (V14_GAMMA_HI); the v1.3 bins {0, (0, 0.2],
# (0.2, 0.4]} (physlaw.contact_audit) become {0, (0, 0.05], (0.05, 0.1]}: zero, the lower and the upper half of the new range
# (self-chosen: the same "zero + two equal halves" rule on the new range). contact_audit.bins_of(params, "v1.4") uses them.
from .contact_audit import GAMMA_EDGES as _GAMMA_EDGES  # noqa: E402  (one table for the contact audit and the summary)
M1_GAMMA_EDGES_V14 = _GAMMA_EDGES["v1.4"]


def gamma_bin(gamma: float, edges: tuple = M1_GAMMA_EDGES_V14) -> int:
    """0: gamma == 0; 1: (0, edges[1]]; 2: above (extrapolation values join the last bin)."""
    return 0 if gamma == 0. else (1 if gamma <= edges[1] else 2)


def summarize(name: str, accs: list, rule: learnability.AcceptRule | None = None) -> dict:
    """The acceptance summary of one dataset (all its ids): generations, rejects, reject share and the max_reject alarm,
    rejects by class and failing segments by class / length, integrator refusals, cut segments below the line (counted only),
    per-scene counts, the selection-bias cells (textbook_m2.acceptance_cells) and for M1 the rejected share per damping bin."""
    from .textbook_m2 import acceptance_cells
    rule = rule or learnability.AcceptRule()
    gen = sum(len(a.report["attempts"]) for a in accs)
    rej = sum(len(a.report["rejected"]) for a in accs)
    by_cls, by_len, errors, reasons, scenes = {}, {}, 0, {}, {}
    first_cls = {}
    for a in accs:
        first_cls[a.trajectory_id] = a.schedule.cls
        sc = a.setup.meta.get("generator_scene_id")
        s = scenes.setdefault(sc, {"trajectories": 0, "regenerated": 0}); s["trajectories"] += 1; s["regenerated"] += a.attempt > 0
        for x in a.report["rejected"]:
            by_cls[a.schedule.cls] = by_cls.get(a.schedule.cls, 0)+1
            if x.get("error"):
                errors += 1
            for f in x.get("fail", []):
                key = f"{a.schedule.cls}/{int(f[1])-int(f[0])}"
                by_len[key] = by_len.get(key, 0)+1
                if f[3] is not None:
                    reasons[f[3]] = reasons.get(f[3], 0)+1
    share = rej/gen if gen else 0.
    out = {"system": name, "spec": core.V14_SPEC, "n": len(accs), "generated": gen, "rejected": rej, "reject_share": share,
           "alarm": bool(share > rule.max_reject), "max_reject": rule.max_reject,
           "regenerated_trajectories": sum(a.attempt > 0 for a in accs), "max_attempt": max((a.attempt for a in accs), default=0),
           "rejected_by_class": by_cls, "failing_by_class_length": by_len, "integrator_refusals": errors,
           "reasons": reasons, "cut_fail_counted": sum(int(a.report["cut_fail"]) for a in accs),
           "segments_full": sum(int(a.report["n_full"]) for a in accs), "segments_cut": sum(int(a.report["n_cut"]) for a in accs),
           "by_scene": scenes, "rule": rule_record(rule)}
    if accs:
        out.update(acceptance_cells([{"attempts": a.report["attempts"]} for a in accs], rule))
    if name == "oscillator_net":
        bins = {}
        for a in accs:
            for g in a.report["attempts"]:
                b = bins.setdefault(f"gamma_bin{gamma_bin(g['params']['gamma'])}", [0, 0]); b[0] += 1; b[1] += g["rejected"]
        out["gamma_bins"] = {"edges": list(M1_GAMMA_EDGES_V14), "v14_gamma_hi": float(model(name).COEFS["gamma"].hi),
                             "cells": {k: {"generated": n, "rejected": r, "share": r/n} for k, (n, r) in sorted(bins.items())}}
    return out


def check_math() -> None:
    """Import-time checks: the v1.4 systems have v1.4 schedule rows; M1's damping bins cover its v1.4 range."""
    from .mechanics import OscillatorNet
    for name in core.V14_SYSTEMS:
        schedule.schedule_of(name, "v14")
    assert M1_GAMMA_EDGES_V14[0] == 0. and math.isclose(2*M1_GAMMA_EDGES_V14[1], OscillatorNet.V14_GAMMA_HI)


check_math()

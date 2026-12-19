"""Data spec v1.4 dataset strings of the main scenes double well, pendulum and bouncing balls (segment V14-integ-dyn, 2026-12-18;
stage 2 of the v1.4 dataset integration, on top of V14-integ-law spec=4 for the law-audit systems).

A dataset string with schedule=v14 (variants.V14_SCHEDULE_SYSTEMS), e.g. `pendulum~horizon=64,prand=train,schedule=v14:2000`, means:
  model      double well: systems.DoubleWell (unchanged physics, RK4 128 substeps per tick, soft wall);
             pendulum: second_order.PendulumTorque (one-dimensional torque tau = u_x, u_y = 0; Jerry 2026-12-17 15:22 UTC);
             bouncing balls: second_order.BouncingBalls.v14() (initial velocity factor from schedule.V14_PHYSICS, n = 3).
             second_order.impl(name, "v14") picks the class; systems.SecondOrderSystem uses it for frames, hidden and draw.
  coefficients  per trajectory from variants.PRAND_V14 (double well drive [3, 12]; pendulum g/l [0.5, 1.3], damping [0, 0.2],
             drive [0.2, 0.6]; bouncing balls drive [1, 2.5], drag [0, 0.15], restitution [0.6, 0.95]), modes train / combo /
             extrap as PRAND (held-out corners, extrapolation ranges).
  actions    the v1.4 schedule row (physlaw.schedule.SYSTEMS_V14, version "v14", stream 1): per-length floors, rests, the
             pendulum's one-dimensional +-|u| torque.
  protocol   horizon 64 (as schedule=v13).
  acceptance every trajectory passes the post-generation acceptance (Jerry 2026-12-17 16:03 UTC; learnability.AcceptRule): a
             non-zero action segment whose window start .. end + 16 lies inside the clip must move the readout by 3 sigma
             (sigma 1.21 px) against the same trajectory with that segment zeroed (all other actions as recorded, continued from
             the true state at its start with the production integrator); one failing segment rejects the whole trajectory,
             which is regenerated from learnability.retry_entropy on every stream that defines it: coefficients (stream 16),
             initial values (stream 0) and actions (stream 1). The protocol class and the PRAND stratum (combo pair /
             extrapolated coefficient) of attempt 0 are kept, so the registered class mix and stratum shares hold. Attempt 0 is
             bit-identical to generation without acceptance. Segments cut by the clip end are counted only (Jerry 15:22 UTC card
             1, option C). Bouncing balls: a failing segment that pushes ball 0 into a wall it touches is labelled "wall" and
             still rejects (as tools/v14_collide_accept.py). Integrator refusals (state leaves the domain, divergence) reject the
             attempt and are counted. Appearance streams (distractors 3, pixel noise 4, occluders 7, movers 8) are not part of
             the physics and stay those of the trajectory id.
  record     manifest controls.schedule = schedule.record + version / knob, the acceptance record (accepted attempt, rejected
             attempts with failing segments or the integrator error, cut-segment count, judged counts, rule) and the accepted
             coefficients with the PRAND stratum.

accepted(system, id, mode) gives the accepted generation of one dataset id (cached, a pure function of its arguments); the
dataset path reads it through variants.trajectory_params ("accept_attempt" picks the initial-value stream in
second_order.initial_rng and systems.DoubleWell.vinitial) and systems._commanded_ticks (the accepted schedule). summarize() turns
the per-id results of one dataset into its acceptance summary (reject share and the 1 % alarm, rejects by class and length,
"wall" count, cut segments, integrator refusals, the selection-bias cells of textbook_m2.acceptance_cells). Nothing here encodes.
"""
from dataclasses import dataclass

import numpy as np

from . import datasets, second_order, systems, variants
from .physlaw import learnability, schedule

SCHEDULE = "v14"
SYSTEMS = variants.V14_SCHEDULE_SYSTEMS
HORIZON = variants.SCHEDULE_HORIZON
CACHE = 4096                  # accepted() keeps this many ids (FIFO)
BB_N = 3                      # bouncing balls: number of balls under v1.4 (PARAMS default; dataset-level params are not accepted)
WALL_GAP = .05                # bouncing balls: ball 0 touches a wall when its centre is within this of the reachable limit W - R
_CACHE = {}


@dataclass(frozen=True)
class Accepted:
    system: str
    trajectory_id: int
    mode: str
    attempt: int
    coefficients: dict        # the accepted PRAND draw {name: value}
    prand_meta: dict          # variants.prand_meta of the accepted draw (combo / extrap stratum)
    schedule: schedule.Schedule
    states: np.ndarray        # states at ticks 0..H of the accepted attempt (systems.DoubleWell / SecondOrder state vector)
    report: dict

    @property
    def params(self) -> dict:
        """The trajectory's physics parameters as variants.trajectory_params gives them: coefficients and the accepted attempt."""
        return {**self.coefficients, "accept_attempt": int(self.attempt)}


# ———————————————————— streams of one attempt ————————————————————
def _entropy(system: str, trajectory_id: int, stream: int) -> list:
    """simulation.seed_entropy of the scene without reading the active dataset: the double well (datasets.DEFAULT_SYSTEM) keeps
    the v6 entropy [1703, id, stream], the other scenes [1703, 1000 + position in datasets.SYSTEMS, id, stream] (second_order.rng
    uses the same numbers: second_order.SYSTEM_INDEX = datasets position)."""
    if system == datasets.DEFAULT_SYSTEM:
        return [1703, int(trajectory_id), int(stream)]
    return [1703, 1000+datasets.SYSTEMS.index(system), int(trajectory_id), int(stream)]


def dw_initial(trajectory_id: int, attempt: int = 0) -> np.ndarray:
    """Double well initial state of an acceptance attempt: simulation.initial_state's draw (|x| ~ U(0.05, 1.5), sign by the
    parity of the id, y ~ U(-1.5, 1.5)) on the retry entropy of stream 0; attempt 0 equals simulation.initial_state(id) under a
    double well dataset."""
    g = learnability.rng_retry(attempt, *_entropy("double_well", trajectory_id, 0))
    x = g.uniform(.05, 1.5)*(1 if trajectory_id % 2 == 0 else -1)
    return np.array([x, g.uniform(-1.5, 1.5)], dtype=np.float64)


def plan(system: str, trajectory_id: int, attempt: int = 0, cls: str | None = None) -> schedule.Schedule:
    """The v1.4 schedule of an id at an acceptance attempt: attempt 0 = stream 1 (as systems.schedule_controls with version v14),
    attempt a >= 1 = the retry entropy of stream 1 with the class of attempt 0 forced (cls; drawn here when not given)."""
    g = learnability.rng_retry(attempt, *_entropy(system, trajectory_id, 1))
    if attempt == 0:
        return schedule.generate(system, g, HORIZON, version=SCHEDULE)
    cls = plan(system, trajectory_id).cls if cls is None else cls
    return schedule.generate(system, g, HORIZON, cls, version=SCHEDULE)


def coefficients(system: str, trajectory_id: int, mode: str, attempt: int = 0, stratum: int | None = None) -> tuple[dict, dict]:
    """The PRAND_V14 draw of an attempt (variants._prand with the retry stream 16) -> (coefficients, meta)."""
    return variants._prand(system, mode, trajectory_id, SCHEDULE, attempt, stratum)


# ———————————————————— production simulation of one attempt ————————————————————
def simulate(system: str, trajectory_id: int, params: dict, u: np.ndarray) -> np.ndarray:
    """States at ticks 0..H with the production integrator (no dataset context needed): double well
    systems.DoubleWell.integrate from vinitial (as System.variant_trajectory), second order impl.start (initial at tick -1 +
    zero-action pre-run tick) then impl.advance (as SecondOrder.trajectory without its tick -1 row). params = Accepted.params."""
    if system == "double_well":
        S = systems.REGISTRY["double_well"]
        vr = variants.Variant(params=tuple(sorted(params.items())))
        return S.integrate(dw_initial(trajectory_id, int(params["accept_attempt"])), u, vr, 0, len(u), trajectory_id)
    impl = second_order.impl(system, SCHEDULE)
    _, q0 = impl.start(trajectory_id, params)
    impl.check(q0, params)
    return impl.advance(q0, u, params, 0, len(u))


def advance(system: str, trajectory_id: int, params: dict, q, u: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Continue the production integrator from the state q at tick start to tick stop -> [stop - start + 1, D]."""
    if system == "double_well":
        S = systems.REGISTRY["double_well"]
        vr = variants.Variant(params=tuple(sorted(params.items())))
        return S.integrate(q, u, vr, start, stop, trajectory_id)
    return second_order.impl(system, SCHEDULE).advance(q, u, params, start, stop-start)


def positions(system: str, X: np.ndarray) -> np.ndarray:
    """Readout positions in px [..., K, 2] (K bodies): double well the rendered spot centre (48 px per unit), pendulum the bob
    80 px * (sin th, -cos th) (Pendulum.ROD_PX), bouncing balls every ball centre (48 px per unit); the same readouts as the
    calibration models (tools/dset_v14_visible.py, tools/dset_v14_pendulum.py, tools/v14_collide_accept.py)."""
    if system == "double_well":
        S = systems.REGISTRY["double_well"]
        return np.stack((128-S.SCALE*X[..., 1], 128+S.SCALE*X[..., 0]), -1)[..., None, :]
    if system == "pendulum":
        th = X[..., 0]
        return (second_order.Pendulum.ROD_PX*np.stack((np.sin(th), -np.cos(th)), -1))[..., None, :]
    B = second_order.BouncingBalls
    return B.SCALE*X[..., :2*BB_N].reshape(*X.shape[:-1], BB_N, 2)


def wall_reason(system: str, X: np.ndarray, u: np.ndarray, a: int, b: int) -> str | None:
    """Bouncing balls: "wall" when, at some tick of the segment, ball 0 touches a wall and the push points into it (the
    tools/v14_collide_accept.bb_wall rule); other scenes: None. A labelled failure still rejects (exempt_rejects)."""
    if system != "bouncing_balls":
        return None
    B = second_order.BouncingBalls
    lim = B.W-B.R-WALL_GAP
    for t in range(a, b):
        x = X[t, :2]
        if any(abs(x[j]) >= lim and u[t, j]*np.sign(x[j]) > .5*np.hypot(*u[t]) for j in (0, 1)):
            return "wall"
    return None


def segment_report(system: str, trajectory_id: int, params: dict, sch: schedule.Schedule, X: np.ndarray,
                   rule: learnability.AcceptRule) -> dict:
    """Every non-zero segment of the schedule (learnability.segments_of: class D is not judged; no v1.4 row of these scenes
    draws D): zero on [start, end), continue from the true state at start, peak of the largest per-body readout difference
    over ticks start+1 .. min(end + after, H) (learnability.segment_effects' window). Full window <=> end + after <= H.
    -> {"fail": [(start, end, peak px, reason)], "cut_fail", "n_full", "n_cut", "seg": [(|u|, passes)]}."""
    u = sch.u
    H = len(u)
    P = positions(system, X)
    out = {"fail": [], "cut_fail": 0, "n_full": 0, "n_cut": 0, "seg": []}
    for _, a, b, *_ in learnability.segments_of([sch], u[None]):
        w = min(b+rule.after, H)
        full = b+rule.after <= H
        uz = u.copy(); uz[a:b] = 0.
        Y = advance(system, trajectory_id, params, X[a], uz, a, w)
        peak = float(np.linalg.norm(positions(system, Y[1:])-P[a+1:w+1], axis=-1).max())
        ok = peak >= rule.k*rule.sigma
        out["n_full" if full else "n_cut"] += 1
        if full:
            out["seg"].append((float(np.hypot(*u[a])), bool(ok)))
        if ok:
            continue
        if not full:
            out["cut_fail"] += 1
            continue
        out["fail"].append((int(a), int(b), peak, wall_reason(system, X, u, a, b)))
    return out


def accept(system: str, trajectory_id: int, mode: str = "train", rule: learnability.AcceptRule | None = None) -> Accepted:
    """Attempt 0, 1, ... until no full-window segment stays under k sigma (uncached; accepted() caches). At most rule.max_attempts
    generations, then raises."""
    if system not in SYSTEMS:
        raise ValueError(f"{system!r} has no schedule=v14 dataset string (v1.4 main scenes: {SYSTEMS})")
    if mode not in variants.PRAND_MODES:
        raise ValueError(f"mode must be one of {variants.PRAND_MODES}")
    if type(trajectory_id) is not int or trajectory_id < 0:
        raise ValueError("trajectory_id must be a non-negative int")
    rule = rule or learnability.AcceptRule()
    rejected, attempts = [], []
    cls0 = stratum = None
    for a in range(rule.max_attempts):
        coef, meta = coefficients(system, trajectory_id, mode, a, stratum)
        sch = plan(system, trajectory_id, a, cls0)
        if a == 0:
            cls0, stratum = sch.cls, meta.get("stratum")
        params = {**coef, "accept_attempt": a}
        try:
            X = simulate(system, trajectory_id, params, sch.u)
            rep = segment_report(system, trajectory_id, params, sch, X, rule)
        except (RuntimeError, ValueError) as e:     # integrator refusal / divergence: counted, regenerated
            rejected.append({"attempt": a, "cls": sch.cls, "fail": [], "error": str(e)[:200]})
            attempts.append({"params": dict(coef), "rejected": True, "seg": []})
            continue
        attempts.append({"params": dict(coef), "rejected": bool(rep["fail"]), "seg": rep["seg"]})
        if not rep["fail"]:
            report = {"attempt": a, "rejected": rejected, "cut_fail": rep["cut_fail"], "n_full": rep["n_full"],
                      "n_cut": rep["n_cut"], "attempts": attempts}
            return Accepted(system, trajectory_id, mode, a, dict(coef), dict(meta), sch, X, report)
        rejected.append({"attempt": a, "cls": sch.cls, "fail": rep["fail"]})
    raise RuntimeError(f"{system} {trajectory_id}: rejected {rule.max_attempts} times; the parameters need revisiting")


def accepted(system: str, trajectory_id: int, mode: str = "train") -> Accepted:
    """The accepted generation of one dataset id (cached; mode = the prand knob)."""
    key = (system, int(trajectory_id), mode)
    if key not in _CACHE:
        acc = accept(system, trajectory_id, mode)
        if len(_CACHE) >= CACHE:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = acc
    return _CACHE[key]


def rule_record(system: str, rule: learnability.AcceptRule | None = None) -> dict:
    """The acceptance rule as written into every manifest (encode_v7.finalize compares it with the current code)."""
    rule = rule or learnability.AcceptRule()
    return {"sigma_px": rule.sigma, "k": rule.k, "after": rule.after, "line_px": rule.k*rule.sigma,
            "max_reject": rule.max_reject, "max_cell_reject": rule.max_cell_reject, "min_cell": rule.min_cell,
            "max_attempts": rule.max_attempts, "retry_tag": learnability.RETRY_TAG,
            "label": "wall" if system == "bouncing_balls" else None, "labelled_rejects": True,
            "retried_streams": [16, 0, 1], "kept_from_attempt_0": ["protocol class", "prand stratum"]}


def record(acc: Accepted) -> dict:
    """The per-trajectory manifest field (controls.schedule)."""
    rej = []
    for x in acc.report["rejected"]:
        item = {"attempt": int(x["attempt"]), "fail": [[int(a), int(b), float(p), w] for a, b, p, w in x.get("fail", [])]}
        if x.get("error"):
            item["error"] = x["error"]
        rej.append(item)
    meta = {k: (list(v) if isinstance(v, tuple) else v) for k, v in acc.prand_meta.items()}
    return {**schedule.record(acc.schedule), "version": SCHEDULE, "knob": "schedule=v14",
            "acceptance": {"attempt": acc.attempt, "rejected": rej, "cut_fail": int(acc.report["cut_fail"]),
                           "n_full": int(acc.report["n_full"]), "n_cut": int(acc.report["n_cut"]),
                           "rule": rule_record(acc.system)},
            "coefficients": {k: float(v) for k, v in acc.coefficients.items()}, "prand": {"mode": acc.mode, **meta}}


# ———————————————————— dataset summary ————————————————————
def summarize(system: str, accs: list, rule: learnability.AcceptRule | None = None) -> dict:
    """Acceptance summary of one dataset (all its ids): generations, rejects, reject share and the max_reject alarm, rejects by
    class and failing segments by class / length, "wall" labels, integrator refusals, cut segments below the line (counted
    only), and the selection-bias cells of textbook_m2.acceptance_cells (coefficient quartile x |u| bin)."""
    from .physlaw.textbook_m2 import acceptance_cells
    rule = rule or learnability.AcceptRule()
    gen = sum(len(a.report["attempts"]) for a in accs)
    rej = sum(len(a.report["rejected"]) for a in accs)
    by_cls, by_len, reasons, errors = {}, {}, {}, 0
    for a in accs:
        for x in a.report["rejected"]:
            by_cls[a.schedule.cls] = by_cls.get(a.schedule.cls, 0)+1
            errors += bool(x.get("error"))
            for f in x.get("fail", []):
                key = f"{a.schedule.cls}/{int(f[1])-int(f[0])}"
                by_len[key] = by_len.get(key, 0)+1
                if f[3] is not None:
                    reasons[f[3]] = reasons.get(f[3], 0)+1
    share = rej/gen if gen else 0.
    out = {"system": system, "schedule": SCHEDULE, "n": len(accs), "modes": sorted({a.mode for a in accs}), "generated": gen,
           "rejected": rej, "reject_share": share, "alarm": bool(share > rule.max_reject), "max_reject": rule.max_reject,
           "regenerated_trajectories": sum(a.attempt > 0 for a in accs), "max_attempt": max((a.attempt for a in accs), default=0),
           "rejected_by_class": by_cls, "failing_by_class_length": by_len, "labels": reasons, "integrator_refusals": errors,
           "cut_fail_counted": sum(int(a.report["cut_fail"]) for a in accs),
           "segments_full": sum(int(a.report["n_full"]) for a in accs), "segments_cut": sum(int(a.report["n_cut"]) for a in accs),
           "rule": rule_record(system, rule)}
    if accs:
        out.update(acceptance_cells([{"attempts": a.report["attempts"]} for a in accs], rule))
    return out


def check() -> None:
    """Import-time checks: every v1.4 main scene has a v1.4 schedule row and a PRAND_V14 table; the pendulum row is
    one-dimensional (the torque model refuses u_y != 0)."""
    for name in SYSTEMS:
        schedule.schedule_of(name, SCHEDULE)
        assert name in variants.PRAND_V14
    assert schedule.schedule_of("pendulum", SCHEDULE).amp.dims == 1
    assert isinstance(second_order.impl("pendulum", SCHEDULE), second_order.PendulumTorque)


check()

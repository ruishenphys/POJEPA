"""The former M2 forced_bodies split into two physics systems of the textbook catalog (dataset spec v1.4 §4, §7 V14-split;
Jerry 2026-12-17 11:32 UTC option 甲 of unified-plan/scene-ladder/2026-12-17_textbook-order-proposal.md §2).

Boundary (plan §2, self-decided there and approved with 甲): in the kinematics system the action gives an acceleration directly
(a tilting table, a = g0 u for every puck, mass plays no role); in the newton system the action is a force (F0 u) and mass
enters (a = F0 u / m). This is exactly the line between M2's "gravity" and "push0" / "uniform" couplings, so nothing is new
physics: the scenes reuse forced_bodies' equations, integrator, walls and collisions (mechanics.ForcedBodies), with the coupling
and the body count fixed per scene instead of drawn as a hidden category.

  system      order  scene (simple -> complex)          coupling   bodies (training; held-out shape)
  kinematics  1      1 tilt_single_puck                   gravity    1
                     2 projectile (V14-new segment)
                     3 tilt_many_pucks                    gravity    2-3   (n4: 4)
  newton      2      1 push_single_puck                   push0      1
                     2 push_all_pucks                     uniform    2-3   (n4: 4)
                     3 push_one_puck_of_many              push0      2-3   (n4: 4)

Changes against forced_bodies (each scene its own random-stream namespace, physlaw.core.ORDER 36–40; forced_bodies itself and
its datasets are untouched):
- coupling and body count fixed per scene (spec §16.1: the visible configuration, the mechanisms and the way the action acts are
  fixed inside a scene); the Choice "mode" is gone from the coefficient table and written into params by setup();
- gains and dissipation ranges from CONFIGS[ACTIVE] (C4: G0 3.0, F0 3.5, mu on 0 (40 %) or U(0, 0.15], extrapolation
  (0.15, 0.3], gamma in [0, 0.2]); every push beats the largest static friction (static_floor_of, Jerry 14:18 UTC);
- extrapolation and combination corners only on coefficients that act on the frames of the scene (a mass the action does not
  touch only shows in the rare disc-disc collisions, so it gets no extrapolation range);
- actions from the v1.4 schedule rows (physlaw.schedule PUCK_SCENES: forced_bodies' shape, per-length floors at sigma 1.21),
  horizon 64, context 32, starts 32..56; an A0 trajectory starts at rest (a0_rest_start); rests of 6-12 ticks after pushes;
- post-generation acceptance (Jerry 16:03 UTC, learnability.AcceptRule): generate_accepted() regenerates a trajectory as a
  whole (every random stream, learnability.retry_entropy; the protocol class kept) while one full-window segment stays under
  3 sigma, a push into a wall included;
- the ring marker is drawn only where one body is singled out by the action (push_one_puck_of_many);
- metadata: generator_scene_id = "<physics system>/<generator>", and physics_system / system_order / scene_order
  (physlaw.textbook.catalog_meta).
"""
import math

import numpy as np

from contextlib import contextmanager

from . import core, learnability, schedule, textbook
from .core import Coef, Setup
from .mechanics import BOX, ForcedBodies
from .render import MARKER_COLOR, Canvas

HORIZON = 64
# Gains and dissipation ranges (spec v1.4 §1: the weakest corner must stay learnable; tools/v14_split_design_scan.py and
# tools/v14_split_calibrate.py). C0 = forced_bodies' gains with the v1.3 friction range; the others are the candidates scanned.
CONFIGS = {
    "C0": {"G0": 1.5, "F0": 1.75, "mu_hi": .3, "gamma_hi": .4},
    "C1": {"G0": 3.0, "F0": 3.5, "mu_hi": .3, "gamma_hi": .4},
    "C3": {"G0": 2.25, "F0": 2.625, "mu_hi": .15, "gamma_hi": .2},
    # C4: the production model keeps the per-tick displacement under the DG6 cap of 48 px with the full mass range [.5, 2]
    # (p99 23-32 px, max 47.9 over 300 ids per scene; the one-puck calibration model, without walls, overestimates it)
    "C4": {"G0": 3.0, "F0": 3.5, "mu_hi": .15, "gamma_hi": .2},
    # C5: "keep the pucks moving" (dry run only): gain x2, friction and drag ranges a sixth / a quarter of C0, no
    # free-evolution class (its weight goes to A)
    "C5": {"G0": 3.0, "F0": 3.5, "mu_hi": .05, "gamma_hi": .1, "no_C": True},
}
ACTIVE = "C4"   # V14-split recommendation after the QA2 donor threshold 0.40 (gain x2, dissipation ranges halved), pending Jerry
_C = CONFIGS[ACTIVE]
MU = Coef(0., _C["mu_hi"], _C["mu_hi"], 2*_C["mu_hi"], log=False, p_zero=.4, term="kinetic friction", unit="px/tick^2")
GAMMA = Coef(0., _C["gamma_hi"], log=False, p_zero=.3, term="linear drag", unit="1/tick")
RATIO = Coef(1., 1.5, log=False, term="static friction", unit="mu_s/mu_k")


M_LO = _C.get("m_lo", .5)       # training mass range [M_LO, 2], extrapolation (2, 3]


def _mass(extrap: bool) -> Coef:
    return Coef(M_LO, 2., 2., 3., term="inertia", unit="mass") if extrap else Coef(M_LO, 2., term="inertia", unit="mass")


# Every push must move the puck (Jerry 2026-12-17 14:18 UTC): the applied acceleration must beat the largest static friction
# mu_s = ratio_hi * mu anywhere in the scene's parameter ranges (training corner and each single-coefficient extrapolation),
# with a margin. The margin is self-decided (V14-split): 1.2 x the threshold (at 1.05 x the puck creeps 1.7 px in 8 ticks).
STATIC_MARGIN = 1.2


def static_floor_of(model, margin: float = STATIC_MARGIN) -> float:
    """Smallest |u| (rounded up to 0.01) whose push breaks static friction for every pushed puck at the worst parameters:
    tilt: G0 |u| > ratio_hi mu; push: F0 |u| / m > ratio_hi mu (push0: puck 0, uniform: every puck). Worst over the training
    corner (every coefficient at its training maximum) and each extrapolation draw (one coefficient at its extrapolation
    maximum, the others at their training maxima; core.draw_params extrapolates one coefficient at a time)."""
    C = model.COEFS
    pushed = [] if model.MODE == "gravity" else (["m0"] if model.MODE == "push0" else [k for k in C if k[0] == "m" and k[1:].isdigit()])
    def need(over: str | None) -> float:
        mu = C["mu"].ext_hi if over == "mu" else C["mu"].hi
        m = max([C[k].ext_hi if over == k else C[k].hi for k in pushed] or [1.])
        gain = model.G0 if model.MODE == "gravity" else model.F0
        return C["ratio"].hi*mu*m/gain
    worst = max(need(k) for k in [None]+[k for k, c in C.items() if c.ext_hi is not None and c.ext_hi != c.hi])
    return math.ceil(round(margin*worst*100, 9))/100


WALL_SLACK = 3.          # px: a disc whose centre is within radius + 3 px of a wall touches it (reason "wall", reported only)


def pushes_into_wall(x: np.ndarray, u, radius: float) -> bool:
    """Some disc (centres x [n, 2]) touches a wall (within radius + WALL_SLACK) and the action has a component into that wall."""
    x = np.asarray(x, float); d = np.asarray(u, float)
    lo = (x <= radius+WALL_SLACK) & (d < 0)
    hi = (x >= BOX-radius-WALL_SLACK) & (d > 0)
    return bool((lo | hi).any())


U_CELL_EDGES = (1/6, 2/6, .5+1e-9)   # |u| bins of learnability.generate_accepted (shared convention): thirds of [0, 0.5]
                                     # (u1-u3) and the corner tier above 0.5 (u4); puck floors are >= 0.16, so u1 stays
                                     # nearly empty and u2 holds the small pushes


def acceptance_cells(reports: list, rule: "learnability.AcceptRule" = None) -> dict:
    """Selection-bias diagnostic over one scene's generate_accepted reports (Codex V14-core 23c996f P2, learnability's
    cells): coefficient quartiles from the first generations; "seg:<c>/q<i>/u<j>" = failing share of the full-window
    segments (all generations) per coefficient quartile x |u| bin (Codex V14-core cd93838 P3: plus "discarded", the
    segments thrown away with their rejected generation), "traj:<c>/q<i>" = rejected share of the generated trajectories
    per quartile; cells with >= rule.min_cell members are judged, worst share > rule.max_cell_reject -> cell_alarm (an
    engineering threshold, not a bound on bias or leakage). No alarm does not prove the absence of leakage: run DG5 on the accepted data."""
    rule = rule or learnability.AcceptRule()
    gens = [g for r in reports for g in r["attempts"]]
    names = sorted(set.intersection(*(set(g["params"]) for g in gens)))
    first = [r["attempts"][0]["params"] for r in reports]
    edges = {c: np.quantile([p[c] for p in first], (.25, .5, .75)) for c in names}
    seg, traj = {}, {}
    for g in gens:
        for c in names:
            q = int(np.digitize(g["params"][c], edges[c]))+1
            t = traj.setdefault(f"{c}/q{q}", [0, 0]); t[0] += 1; t[1] += g["rejected"]
            for u, ok in g["seg"]:
                s = seg.setdefault(f"{c}/q{q}/u{int(np.digitize(u, U_CELL_EDGES))+1}", [0, 0, 0]); s[0] += 1; s[1] += not ok
                s[2] += g["rejected"]                                  # discarded with its generation
    cells = {k: {"segments": n, "failing": f, "share": f/n, "discarded": d, "discard_share": d/n}
             for k, (n, f, d) in sorted(seg.items())}
    tcells = {k: {"generated": n, "rejected": f, "share": f/n} for k, (n, f) in sorted(traj.items())}
    judged = {**{"seg:"+k: v["share"] for k, v in cells.items() if v["segments"] >= rule.min_cell},
              **{"traj:"+k: v["share"] for k, v in tcells.items() if v["generated"] >= rule.min_cell}}
    worst = max(judged.items(), key=lambda kv: kv[1]) if judged else (None, 0.)
    return {"cells_coef_quartile_x_u_bin": cells, "u_bin_edges": [0., 1/6, 2/6, .5, math.sqrt(.5)], "traj_reject_by_coef_quartile": tcells,
            "worst_cell": {"cell": worst[0], "share": worst[1]}, "max_cell_reject": rule.max_cell_reject,
            "cell_alarm": bool(worst[1] > rule.max_cell_reject),
            "note": "no alarm does not prove the absence of leakage: run DG5 on the accepted data"}


@contextmanager
def _attempt(a: int):
    """Inside: every core.rng draw (coefficients 16, initial state 0, appearance 14, actions 1) uses the entropy of acceptance
    attempt a (learnability.retry_entropy: attempt 0 = the plain entropy, bit-identical to generation without acceptance)."""
    if a == 0:
        yield
        return
    plain = core.rng
    core.rng = lambda system, tid, stream, replica=None: learnability.rng_retry(a, *core.entropy(system, tid, stream, replica))
    try:
        yield
    finally:
        core.rng = plain


class TextbookPucks(ForcedBodies):
    """One scene of the kinematics or newton system: forced_bodies with a fixed coupling (MODE) and body count (COUNTS)."""
    MODE = ""
    G0 = _C["G0"]                 # kinematics: tilt acceleration per unit action (px/tick^2)
    F0 = _C["F0"]                 # newton: force per unit action (mass px/tick^2)
    COUNTS = (1,)                 # training body counts (equal shares); the shape "n4" holds out 4 bodies
    MARKER = False
    I1A_READOUT = "ctx32"

    def __init__(self):
        if self.MODE not in ("gravity", "push0", "uniform"):
            raise ValueError("MODE must be gravity, push0 or uniform")
        self.catalog = textbook.catalog_meta(self.name)
        self.physics_system = self.catalog["physics_system"]

    # —— scene ids, catalog metadata ——
    def scene_ids_of(self, geometry, params) -> dict:
        sid = f"{self.physics_system}/{self.name}"
        return {"generator_scene_id": sid, "identifiable_mechanism_id": sid}

    # —— geometry: forced_bodies' layout (stream 0), the scene's own body count ——
    def geometry(self, trajectory_id, shape):
        """Stream 0: count coin, then positions of all 4 slots by rejection (min separation 60 px, 40 px from walls), speeds
        U[0, SPEED_MAX] and directions: the draw order of forced_bodies. n: COUNTS[coin] (training), 4 under shape n4."""
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        coin = g.random()
        while True:
            pos = g.uniform(40., BOX-40., (4, 2))
            d = np.hypot(*(pos[:, None]-pos[None]).transpose(2, 0, 1))+np.eye(4)*1e9
            if d.min() >= 60.:
                break
        speed = g.uniform(0., self.SPEED_MAX, 4); ang = g.uniform(0., 2*math.pi, 4)
        n = 4 if shape == "n4" else self.COUNTS[min(int(coin*len(self.COUNTS)), len(self.COUNTS)-1)]
        vel = np.stack((speed*np.cos(ang), speed*np.sin(ang)), -1)
        return {"n": n, "x0": pos[:n], "v0": vel[:n]}

    # —— actions (v1.3 schedule, stream 1) ——
    def plan(self, trajectory_id, attempt: int = 0) -> schedule.Schedule:
        """The schedule of an id (open loop: drawn from the action stream only, never from a state or a coefficient). attempt
        >= 1 (acceptance retry): the retry entropy, the protocol class of attempt 0 kept (learnability.generate_accepted)."""
        if attempt == 0:
            return schedule.generate(self.name, core.rng(self.name, trajectory_id, core.STREAM_ACTION), HORIZON, version="v14")
        cls = self.plan(trajectory_id).cls
        g = learnability.rng_retry(attempt, *core.entropy(self.name, trajectory_id, core.STREAM_ACTION))
        return schedule.generate(self.name, g, HORIZON, cls, version="v14")

    def actions(self, trajectory_id) -> np.ndarray:
        return self.plan(trajectory_id).u

    def setup(self, trajectory_id: int, mode: str = "train", shape: str | None = None, worlds: int | None = None,
              palette: str = "main", params: dict | None = None, at_rest: bool | None = None, attempt: int = 0) -> Setup:
        """core.LawModel.setup plus: params["mode"] = the scene's coupling, the catalog fields in meta, and the initial velocities
        set to 0 when the trajectory's schedule is A0 (a0_rest_start; at_rest=None reads the id's own schedule class, True /
        False force it, e.g. for an experiment member whose actions come from another id)."""
        if params is not None and "mode" in params:
            raise ValueError(f"{self.name}: the coupling is fixed by the scene ({self.MODE})")
        with _attempt(attempt):
            st = super().setup(trajectory_id, mode, shape, worlds, palette, params)
        geo = dict(st.geometry)
        if at_rest is None:
            at_rest = schedule.schedule_of(self.name, "v14").a0_rest_start and self.plan(trajectory_id).cls == "A0"
        if at_rest:
            geo["v0"] = np.zeros_like(geo["v0"])
        return Setup(st.system, st.trajectory_id, {**st.params, "mode": self.MODE},
                     {**st.meta, **self.catalog, "at_rest": bool(at_rest), "accept_attempt": int(attempt)}, geo, st.appearance)

    # —— post-generation acceptance (Jerry 2026-12-17 16:03 UTC; learnability.AcceptRule) ——
    def segment_report(self, st: Setup, sch: schedule.Schedule, X: np.ndarray, rule: "learnability.AcceptRule" = None) -> dict:
        """Production counterfactual of every non-zero segment (zero on [start, end), the rest as recorded), peak largest-body
        position difference over ticks start .. min(end + after, H) (learnability.segment_effects' window). -> {"fail": [(start,
        end, peak px, "wall" or None)], "cut_fail": n, "n_full": n, "n_cut": n, "seg": [(|u|, passes)] of the full-window
        segments}; "wall": the pushed puck touches a wall
        (centre within radius + 3 px) and the push has a component into it (reported; it still rejects, Jerry 16:03)."""
        rule = rule or learnability.AcceptRule()
        n = self.n_of(st)
        P = X[:, :2*n].reshape(len(X), n, 2)                    # index f = tick f - 1
        out = {"fail": [], "cut_fail": 0, "n_full": 0, "n_cut": 0, "seg": []}
        for seg in sch.segments:
            if seg.end <= seg.start or not any(seg.value):
                continue
            a, full = seg.start, seg.end+rule.after <= HORIZON
            b = min(seg.end+rule.after, HORIZON)
            u2 = sch.u.copy(); u2[seg.start:seg.end] = 0.
            Y = self.advance(X[a+1], u2, st, a, b-a)
            Q = Y[:, :2*n].reshape(len(Y), n, 2)
            peak = float(np.linalg.norm(Q-P[a+1:b+2], axis=-1).max())
            out["n_full" if full else "n_cut"] += 1
            if full:                                            # for the selection-bias cells (acceptance_cells)
                out["seg"].append((float(np.hypot(*seg.value)), bool(peak >= rule.k*rule.sigma)))
            if peak >= rule.k*rule.sigma:
                continue
            if not full:
                out["cut_fail"] += 1
                continue
            out["fail"].append((seg.start, seg.end, peak, "wall" if pushes_into_wall(P[a+1], seg.value, self.RADIUS) else None))
        return out

    def generate_accepted(self, trajectory_id: int, mode: str = "train", shape: str | None = None, worlds: int | None = None,
                          palette: str = "main", params: dict | None = None,
                          rule: "learnability.AcceptRule" = None) -> tuple[Setup, schedule.Schedule, np.ndarray, dict]:
        """setup + plan + trajectory under the acceptance rule: attempt 0, 1, ... until no full-window segment stays under
        k sigma (a push into a wall included) or the integrator refuses the trajectory or one of its counterfactuals (reported
        under "error"); every random
        stream changes with the attempt, the protocol class does not. At most rule.max_attempts generations, the first one
        included (learnability.AcceptRule), then raises. -> (setup, schedule, states, report with "attempt", the failures of
        every rejected attempt, and "attempts": per generation {"params" (numeric coefficients), "rejected", "seg" [(|u|,
        passes)]} for the selection-bias cells, acceptance_cells)."""
        rule = rule or learnability.AcceptRule()
        rejected, attempts = [], []
        for a in range(rule.max_attempts):
            sch = self.plan(trajectory_id, a)
            st = self.setup(trajectory_id, mode, shape, worlds, palette, params, at_rest=(
                schedule.schedule_of(self.name, "v14").a0_rest_start and sch.cls == "A0"), attempt=a)
            coef = {k: float(v) for k, v in st.params.items() if isinstance(v, (int, float))}
            try:
                X = self.trajectory(st, sch.u)
            except RuntimeError as e:          # integrator refusal (e.g. a disc pressed into a disc pressed into a wall):
                rejected.append({"attempt": a, "cls": sch.cls, "fail": [], "error": str(e)[:200]})   # counted, regenerated
                attempts.append({"params": coef, "rejected": True, "seg": []})
                continue
            try:
                rep = self.segment_report(st, sch, X, rule)
            except RuntimeError as e:          # the integrator refuses a counterfactual (Codex V14-split P2): visibility
                rejected.append({"attempt": a, "cls": sch.cls, "fail": [],          # cannot be judged -> rejected, counted
                                 "error": "counterfactual: "+str(e)[:200]})
                attempts.append({"params": coef, "rejected": True, "seg": []})
                continue
            attempts.append({"params": coef, "rejected": bool(rep["fail"]), "seg": rep["seg"]})
            if not rep["fail"]:
                return st, sch, X, {"attempt": a, "rejected": rejected, "cut_fail": rep["cut_fail"], "n_full": rep["n_full"],
                                    "n_cut": rep["n_cut"], "attempts": attempts}
            rejected.append({"attempt": a, "cls": sch.cls, "fail": rep["fail"]})
        raise RuntimeError(f"{self.name} {trajectory_id}: rejected {rule.max_attempts} times; the parameters need revisiting")

    def draw(self, states, setup: Setup, resolution: int = 256, background: str = "grid") -> np.ndarray:
        states = np.asarray(states, dtype=np.float64)
        n = self.n_of(setup)
        canvas = Canvas(len(states), resolution, background)
        colors = setup.appearance["colors"]
        for f, s in enumerate(states):
            x = s[:2*n].reshape(n, 2)
            for i in range(n):
                canvas.disc(f, x[i], self.RADIUS, colors[i])
            if self.MARKER:
                canvas.ring(f, x[0], self.RADIUS-3.5, 1.1, MARKER_COLOR)   # the pushed body (never encodes a coefficient)
        return canvas.finish()


# ———————————————————— kinematics: the action gives the acceleration (tilting table) ————————————————————
class TiltSinglePuck(TextbookPucks):
    """kinematics, scene 1: x'' = g0 u - gamma x' - mu_k v_hat (sticks while |g0 u| <= mu_s). Level table, no friction:
    uniform motion; constant tilt: constant acceleration. The mass is physically absent (kept only for the energy books)."""
    name = "tilt_single_puck"
    MODE = "gravity"
    NMAX = 1
    SHAPES = ()
    COEFS = {"m0": _mass(False), "gamma": GAMMA, "mu": MU, "ratio": RATIO}
    COMBOS = ((("gamma", "hi"), ("mu", "hi")), (("gamma", "hi"), ("mu", "lo")))
    COORDS = {"gamma": "linear drag rate b / m", "mu": "kinetic friction mu_k g_f (px/tick^2)"}
    ACTION_MANIFEST = {"quantity": "table tilt: the same acceleration g0 u on every puck", "gain": {"g0": _C["G0"]},
                       "unit": "px/tick^2", "zero_action": "level table, friction and drag still act"}
    LAWS = ("L1", "L2", "L13", "friction")

    def coordinates(self, setup) -> dict:
        return {"gamma": setup.params["gamma"], "mu": setup.params["mu"]}


class TiltManyPucks(TiltSinglePuck):
    """kinematics, scene 3: 2-3 pucks under one tilt; every puck has the same acceleration g0 u whatever its mass (Galileo).
    Masses only show in the rare elastic disc-disc collisions (flagged, as in forced_bodies)."""
    name = "tilt_many_pucks"
    NMAX = 4
    COUNTS = (2, 3)
    SHAPES = ("n4",)
    COEFS = {**{f"m{i}": _mass(False) for i in range(4)}, "gamma": GAMMA, "mu": MU, "ratio": RATIO}


# ———————————————————— newton: the action is a force ————————————————————
class PushSinglePuck(TextbookPucks):
    """newton, scene 1: m x'' = F0 u - b x' - mu_k g_f m v_hat (sticks while |F0 u| / m <= mu_s): a = F / m; with friction a
    pushed puck slides to a stop."""
    name = "push_single_puck"
    MODE = "push0"
    NMAX = 1
    SHAPES = ()
    COEFS = {"m0": _mass(True), "gamma": GAMMA, "mu": MU, "ratio": RATIO}
    COMBOS = ((("m0", "hi"), ("mu", "hi")), (("gamma", "hi"), ("mu", "lo")))     # forced_bodies' two corners
    COORDS = {"log_m0": "ln m0", "gamma": "linear drag rate b / m", "mu": "kinetic friction mu_k g_f (px/tick^2)"}
    ACTION_MANIFEST = {"quantity": "force on the puck", "gain": {"F0": _C["F0"]}, "unit": "mass*px/tick^2",
                       "zero_action": "no external force, friction and drag still act"}
    LAWS = ("L1", "L2", "friction", "impulse", "superposition")

    def coordinates(self, setup) -> dict:
        p = setup.params
        return {"log_m0": math.log(p["m0"]), "gamma": p["gamma"], "mu": p["mu"]}


class PushAllPucks(PushSinglePuck):
    """newton, scene 2: the same force F0 u on each of 2-3 pucks: a_i = F0 u / m_i, so the lighter puck runs ahead."""
    name = "push_all_pucks"
    MODE = "uniform"
    NMAX = 4
    COUNTS = (2, 3)
    SHAPES = ("n4",)
    # m0, m1 are on screen in every trajectory and get extrapolation ranges; m2 (only with 3 pucks) and m3 (only under n4) do not
    COEFS = {"m0": _mass(True), "m1": _mass(True), "m2": _mass(False), "m3": _mass(False),
             "gamma": GAMMA, "mu": MU, "ratio": RATIO}
    COORDS = {"log_m0": "ln m0", "log_m1": "ln m1", "gamma": "linear drag rate b / m", "mu": "kinetic friction (px/tick^2)"}
    ACTION_MANIFEST = {"quantity": "the same force on every puck", "gain": {"F0": _C["F0"]}, "unit": "mass*px/tick^2",
                       "zero_action": "no external force, friction and drag still act"}

    def coordinates(self, setup) -> dict:
        p = setup.params
        return {"log_m0": math.log(p["m0"]), "log_m1": math.log(p["m1"]), "gamma": p["gamma"], "mu": p["mu"]}


class PushOnePuckOfMany(PushSinglePuck):
    """newton, scene 3: only puck 0 (ring marker) is pushed among 2-3 pucks; the others move on their own (inertia, friction,
    drag) and only feel the push through a collision."""
    name = "push_one_puck_of_many"
    MODE = "push0"
    NMAX = 4
    COUNTS = (2, 3)
    SHAPES = ("n4",)
    MARKER = True
    COEFS = {"m0": _mass(True), **{f"m{i}": _mass(False) for i in range(1, 4)}, "gamma": GAMMA, "mu": MU, "ratio": RATIO}


SCENE_CLASSES = (TiltSinglePuck, TiltManyPucks, PushSinglePuck, PushAllPucks, PushOnePuckOfMany)
MODELS = {c.name: c() for c in SCENE_CLASSES}
assert tuple(MODELS) == core.ORDER[core.ORDER.index("tilt_single_puck"):core.ORDER.index("tilt_single_puck")+5]
for _m in MODELS.values():
    core.check_table(_m.COEFS, _m.COMBOS)
    assert textbook.SCENE_OF[_m.name].owner == "V14-split"

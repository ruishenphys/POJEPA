"""Scene codes -> generators, and per-trajectory access for the measurement chain.

Scene codes (supplementary prereg table 1.1, amendment 6; the judgement-unit registry `physics_exam_v2.registry` owns the
units, slots and families, this module owns the code -> generator mapping):

  K1 tilt_single_puck   K2 projectile           K3 tilt_many_pucks
  N1 push_single_puck   N2 push_all_pucks       N3 push_one_puck_of_many
  C1 unequal_collisions/two_disc   C2 .../wall_return   C3 .../three_disc   C5 .../spin_friction   C4 bouncing_balls
  O1 spring_oscillator  O2 pendulum  O3 oscillator_net/dumbbell  O4 open_chain  O5 oscillator_net/triangle
  R1 fixed_axis_wheel   R2 rolling_incline
  double_well (Stage 1 additional unit)

Multi-scene generators (oscillator_net, unequal_collisions) hold several scenes in one dataset string; a trajectory's scene
is its setup.meta["generator_scene_id"], so the trajectories of one id block are split by scene after generation (never
re-selected). Law-audit generators use their spec=4 dataset string (physlaw.adapter.LawExamAdapter); pendulum,
bouncing_balls and double_well use schedule=v14 (po_jepa.v14_scenes).

Positions are the registered readout target in pixels, bodies in appearance order: law models `readout_target` (discs;
the wheel's marker dot; the incline's centre and marker dot), v14_scenes.positions for the three Stage 1 scenes. Ticks run
0..64; tick t is row t of `Traj.pos`.

Visible group [自定, supplementary 3.3 refined]: f"{code}/n{body count}". The scene is visible from the frames for every
code here (layout, view, markers) and the body count is visible; a scene whose body count varies per trajectory (K3, N2,
N3) gets one reader per count, so every reader has a fixed output width.

Predicted coordinates are drawn by `render_positions`: the admissible projection of addendum section 1 (discs: centre
clipped to the arena [r, 256 - r]; wheel: marker projected radially onto its circle; incline: centre projected onto the
track segment, marker radially onto its circle; pendulum: bob radially onto the rod circle; double well: the soft-wall
box |q| <= WALL; bouncing balls: |x| <= W - R), then the state of the context end (tick s) with its positions replaced
is drawn, so nothing after tick s other than the predicted coordinates enters the picture.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ... import second_order, systems, v14_scenes, variants
from ...physlaw import core as law_core

SCENES = {
    "K1": ("tilt_single_puck", None), "K2": ("projectile", None), "K3": ("tilt_many_pucks", None),
    "N1": ("push_single_puck", None), "N2": ("push_all_pucks", None), "N3": ("push_one_puck_of_many", None),
    "C1": ("unequal_collisions", "two_disc"), "C2": ("unequal_collisions", "wall_return"),
    "C3": ("unequal_collisions", "three_disc"), "C4": ("bouncing_balls", None),
    "C5": ("unequal_collisions", "spin_friction"),
    "O1": ("spring_oscillator", None), "O2": ("pendulum", None), "O3": ("oscillator_net", "dumbbell"),
    "O4": ("open_chain", None), "O5": ("oscillator_net", "triangle"),
    "R1": ("fixed_axis_wheel", None), "R2": ("rolling_incline", None),
    "double_well": ("double_well", None),
}
SYSTEM_SCENES = {"K": ("K1", "K2", "K3"), "N": ("N1", "N2", "N3"), "C": ("C1", "C2", "C3", "C4", "C5"),
                 "O": ("O1", "O2", "O3", "O4", "O5"), "R": ("R1", "R2"), "double_well": ("double_well",)}
LEGACY = ("pendulum", "bouncing_balls", "double_well")
CONTACT_SYSTEM = "O"                     # supplementary 4.4: anti-penetration contact windows are not scored in O
COLLISION_SCENES = ("C1", "C2", "C3", "C5")   # disc-disc collisions (QA1coll); C4 counts only as zero clusters [自定]
LEGACY_KNOBS = "horizon=64,prand=train,schedule=v14"


def system_of(code: str) -> str:
    for s, codes in SYSTEM_SCENES.items():
        if code in codes:
            return s
    raise ValueError(f"unknown scene code {code!r}")


def generators_of(system: str) -> tuple:
    """Distinct generators of a system in scene order."""
    return tuple(dict.fromkeys(SCENES[c][0] for c in SYSTEM_SCENES[system]))


def code_of(generator: str, scene_id: str | None) -> str:
    """generator + generator_scene_id suffix -> scene code."""
    for c, (g, s) in SCENES.items():
        if g == generator and (s is None or (scene_id is not None and scene_id.endswith("/"+s))):
            return c
    raise ValueError(f"{generator} {scene_id}: no scene code")


def dataset_string(generator: str, count: int = 2000) -> str:
    if generator in LEGACY:
        return f"{generator}~{LEGACY_KNOBS},tubelet=pair:{count}"
    return f"{generator}~horizon=64,prand=train,spec={law_core.V14_SPEC}:{count}"


@dataclass
class Traj:
    """Simulator truth of one trajectory, ticks 0..64."""
    generator: str
    trajectory_id: int
    code: str
    group: str
    n_bodies: int
    pos: np.ndarray            # [65, N, 2] px
    states: np.ndarray         # [65, D] continuable states (tick 0..64)
    u: np.ndarray              # [64, 2] executed actions
    earliest_usable_start: int = 0
    contact_ticks: tuple = ()  # anti-penetration contact active during tick t (t -> t+1)
    collision_ticks: tuple = ()  # effective disc-disc collisions: tick interval (t, t+1] containing the event
    radius: np.ndarray | None = None
    coefficients: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


class Generator:
    """Access to one generator's v1.4 trajectories (cached)."""

    def __init__(self, generator: str, cache: int = 512):
        self.name = generator
        self.legacy = generator in LEGACY
        self._cache, self._max = {}, cache
        if self.legacy:
            self.knobs = variants.parse(generator, LEGACY_KNOBS+(",tubelet=pair" if generator != "double_well" else ""))
            self.impl = None if generator == "double_well" else second_order.impl(generator, "v14")
        else:
            from ...physlaw.adapter import LawExamAdapter
            self.adapter = LawExamAdapter(generator, spec=law_core.V14_SPEC)
            self.model = self.adapter.model

    # —— truth ——
    def traj(self, tid: int) -> Traj:
        tid = int(tid)
        if tid not in self._cache:
            if len(self._cache) >= self._max:
                self._cache.pop(next(iter(self._cache)))
            self._cache[tid] = self._legacy(tid) if self.legacy else self._law(tid)
        return self._cache[tid]

    def _law(self, tid):
        a = self.adapter
        tr = a._truth(tid)
        setup = a.setup(tid)
        st = np.asarray(tr["states"])[1:] if a.model.first_tick() == -1 else np.asarray(tr["states"])
        pos = np.asarray(a.model.readout_target(st, setup), np.float64)
        code = code_of(self.name, setup.meta.get("generator_scene_id"))
        coll = ()
        if code in COLLISION_SCENES:
            coll = tuple(_effective_collisions(tr["events"], st, pos.shape[1]))
        radius = None
        if "radii" in setup.geometry:
            radius = np.asarray(setup.geometry["radii"], np.float64)
        elif hasattr(a.model, "RADIUS"):
            radius = np.full(pos.shape[1], float(a.model.RADIUS))
        return Traj(self.name, tid, code, f"{code}/n{pos.shape[1]}", pos.shape[1], pos, st, a.actions(tid),
                    int(tr.get("earliest_usable_start", 0) or 0), tuple(int(t) for t in tr.get("contact_ticks", [])),
                    coll, radius, dict(setup.params), {"setup": setup})

    def _legacy(self, tid):
        acc = v14_scenes.accepted(self.name, tid, "train")
        st = np.asarray(acc.states, np.float64)
        pos = np.asarray(v14_scenes.positions(self.name, st), np.float64)
        code = "double_well" if self.name == "double_well" else code_of(self.name, None)
        return Traj(self.name, tid, code, f"{code}/n{pos.shape[1]}", pos.shape[1], pos, st, acc.schedule.u.copy(), 0, (), (),
                    None, dict(acc.coefficients), {"params": acc.params})

    # —— continuation ——
    def advance(self, tid: int, tick: int, actions: np.ndarray, record: dict | None = None,
                params: dict | None = None, state: np.ndarray | None = None) -> np.ndarray:
        """True (or given) state at `tick`, then `actions` [H, 2] on ticks tick..tick+H-1 -> states [H+1, D].
        params overrides coefficients (SAR / known-form particles); state overrides the start state."""
        T = self.traj(tid)
        a = np.asarray(actions, np.float64)
        H = len(a)
        full = np.zeros((len(T.u), 2)); full[tick:tick+H] = a
        q = T.states[tick] if state is None else np.asarray(state, np.float64)
        if self.legacy:
            p = dict(T.extra["params"]) if params is None else {**T.extra["params"], **params}
            return v14_scenes.advance(self.name, tid, p, q, full, tick, tick+H)
        setup = T.extra["setup"] if params is None else self.adapter.setup(tid, params)
        return self.model.advance(q, full, setup, tick, H, record=record)

    def positions(self, tid: int, states: np.ndarray) -> np.ndarray:
        states = np.atleast_2d(np.asarray(states, np.float64))
        if self.legacy:
            return np.asarray(v14_scenes.positions(self.name, states), np.float64)
        return np.asarray(self.model.readout_target(states, self.traj(tid).extra["setup"]), np.float64)

    # —— rendering ——
    def render_states(self, tid: int, states: np.ndarray, ticks) -> np.ndarray:
        """Draw continuable states at the given ticks (appearance and per-tick pixel noise of the trajectory)."""
        states = np.atleast_2d(np.asarray(states, np.float64))
        ticks = np.asarray(ticks, np.int64)
        if self.legacy:
            if self.name == "double_well":
                return systems.REGISTRY["double_well"].draw(states, tid, self.knobs, ticks)
            return self.impl.draw(states, tid, self.traj(tid).extra["params"], self.knobs, ticks)
        return self.model.draw(states, self.traj(tid).extra["setup"], 256)

    def state_with_positions(self, tid: int, template: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, bool]:
        """Admissible projection of predicted positions [N, 2] and the drawable state built on `template` (the state of
        the context end). -> (state, projected?)."""
        T = self.traj(tid)
        p = np.asarray(pos, np.float64).reshape(T.n_bodies, 2)
        q = np.asarray(template, np.float64).copy()
        n = self.name
        if n == "pendulum":
            th = math.atan2(p[0, 0], -p[0, 1])
            th = template[0]+((th-template[0]+math.pi) % (2*math.pi)-math.pi)
            q[0] = th
            return q, bool(abs(np.hypot(*p[0])-second_order.Pendulum.ROD_PX) > 1e-9)
        if n == "double_well":
            S = systems.REGISTRY["double_well"]
            x, y = (p[0, 1]-128.)/S.SCALE, (128.-p[0, 0])/S.SCALE
            c = np.clip([x, y], -S.WALL, S.WALL)
            q[:2] = c
            return q, bool(c[0] != x or c[1] != y)
        if n == "bouncing_balls":
            B = second_order.BouncingBalls
            X = np.clip(p/B.SCALE, -(B.W-B.R), B.W-B.R)
            q[:2*T.n_bodies] = X.ravel()
            return q, bool(np.any(X != p/B.SCALE))
        setup = T.extra["setup"]
        if n == "fixed_axis_wheel":
            c = np.asarray(setup.geometry["center"], np.float64)
            th = math.atan2(p[0, 1]-c[1], p[0, 0]-c[0])
            q[0] = template[0]+((th-template[0]+math.pi) % (2*math.pi)-math.pi)
            return q, bool(abs(np.hypot(*(p[0]-c))-self.model.MARKER_R) > 1e-9)
        if n == "rolling_incline":
            geo = setup.geometry
            s = float((p[0]-geo["p0"]-geo["radius"]*geo["n"])@geo["e"])
            s_c = float(np.clip(s, geo["s_lo"], geo["s_hi"]))
            centre = geo["p0"]+s_c*geo["e"]+geo["radius"]*geo["n"]
            phi = math.atan2(p[1, 1]-centre[1], p[1, 0]-centre[0])
            q[0] = s_c
            q[2] = template[2]+((phi-template[2]+math.pi) % (2*math.pi)-math.pi)
            return q, bool(s_c != s or np.linalg.norm(p[0]-centre) > 1e-6)
        r = T.radius if T.radius is not None else np.full(T.n_bodies, 10.)
        lo, hi = r[:, None], 256.-r[:, None]
        pc = np.clip(p, lo, hi)
        q[:2*T.n_bodies] = pc.ravel()
        return q, bool(np.any(pc != p))

    def render_positions(self, tid: int, template: np.ndarray, pos_seq: np.ndarray, ticks) -> tuple[np.ndarray, bool]:
        """pos_seq [F, N, 2] predicted coordinates at `ticks` -> frames [F, 256, 256, 3] (and whether any was projected)."""
        out, proj = [], False
        for p in np.asarray(pos_seq):
            q, pr = self.state_with_positions(tid, template, p)
            out.append(q); proj |= pr
        return self.render_states(tid, np.stack(out), ticks), proj


def _effective_collisions(events, states, n):
    """Disc-disc collisions whose relative velocity changes by >= COLLISION_DV px/tick (dataset r10 DG0). The change is
    measured on the tick interval containing the event, from the continuable states (velocities at [2n:4n])."""
    from .constants import COLLISION_DV
    out = []
    for e in events:
        if e[1] != "collision" or e[3]:
            continue
        t = float(e[0]); i, j = e[2]
        a, b = int(math.floor(t)), int(math.floor(t))+1
        if a < 0 or b >= len(states):
            continue
        v = lambda k, s: states[s, 2*n+2*k:2*n+2*k+2]
        dv = (v(i, b)-v(j, b))-(v(i, a)-v(j, a))
        if float(np.linalg.norm(dv)) >= COLLISION_DV:
            out.append(a)
    return sorted(set(out))


_GENERATORS = {}


def generator(name: str) -> Generator:
    if name not in _GENERATORS:
        _GENERATORS[name] = Generator(name)
    return _GENERATORS[name]

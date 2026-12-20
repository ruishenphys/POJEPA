"""DSET1 core: registration order, random streams, per-trajectory coefficients, appearance, actions, family split,
certification records and the LawModel base class (spec v1.0 §3.1, §3.3, §3.4, §3.5, §3.6 item 5, §3.8).

Conventions shared by every law-audit system (spec §3.8, §4 preamble):
- Lengths in canvas pixels (canvas 256 x 256, world y axis up: column = x, row = 256 - y), time in ticks. The model clock stays
  0.25 s / tick (runtime/cache.py is locked); each system records its physical_tick_seconds separately (TT3 convention).
- 32 control ticks, 33 frames (tick 0..32); pair-encoded systems also draw tick -1 (prehistory, time_index.prehistory_generation).
- 2-D action u in [-0.5, 0.5]^2, piecewise constant, segment lengths 1/4/8 ticks, 20 % zero segments (simulation.sample_controls).
- Random entropy [1703, 1000 + system index, trajectory id, stream(, replica)], never routed through the active dataset
  (error list 2026-12-15: the AD streams changed with PO_JEPA_DATASET). For streams 0/1/16 this equals what
  simulation.seed_entropy / variants._prand_rng give once the system is registered, because the index is fixed here.
"""
from dataclasses import dataclass, field
import math

import numpy as np

# ———————————————————— registration order (spec §3.8 "登记顺序"): position = system index in the random streams ————————————————————
ORDER = ("oscillator_net", "forced_bodies", "unequal_collisions", "central_orbit", "rolling_track",      # 13–17
         "cyclotron", "coulomb_bodies", "maxwell_waves",                                                  # 18–20
         "trapped_colloid", "gas_piston", "heat_plate", "ising_lattice",                                  # 21–24
         "wavepacket2d", "lattice_bloch",                                                                 # 25–26
         "double_pendulum", "magnetic_rotors", "eddy_brake", "double_slit", "spin_beam", "dye_flow",       # 27–32
         # v1.4 textbook catalog (physlaw.textbook; Jerry 2026-12-17 11:32 UTC option 甲). Indices agreed between the segments:
         # 33–35 V14-new (new generators), 36–40 V14-split (the former M2 forced_bodies split into kinematics and newton scenes).
         # Not registered in datasets.SYSTEMS yet (its position must equal the index; left to the integration step).
         "projectile", "spring_oscillator", "open_chain",                                                  # 33–35
         "tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks", "push_one_puck_of_many",  # 36–40
         # V14-rotation (2026-12-19; Jerry 12:52 UTC card option 乙): the rotation system's two first-batch scenes. The spec
         # card's rolling_track (17) stays reserved for the full M5 with curved tracks.
         "fixed_axis_wheel", "rolling_incline")                                                            # 41–42
FIRST_INDEX = 13
SYSTEM_INDEX = {name: FIRST_INDEX+i for i, name in enumerate(ORDER)}
# Registered in datasets.SYSTEMS so far (P1). Later phases append the next names of ORDER, in order, never out of order.
# V14-integ (2026-12-18): the V14-new and V14-split generators are registered too (datasets.SYSTEMS positions 16-23). Their
# random-stream index stays SYSTEM_INDEX (33-40), which is no longer their position in datasets.SYSTEMS: law systems take the
# index from here (simulation.seed_entropy), and for M1-M3 the two agree (13-15), so nothing registered before changes.
IMPLEMENTED = ("oscillator_net", "forced_bodies", "unequal_collisions",       # P1: M1, M2; P2 (DSET2): M3
               "projectile", "spring_oscillator", "open_chain",               # V14-new (v1.4 only, spec=4)
               "tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks",
               "push_one_puck_of_many",                                       # V14-split (v1.4 only, spec=4)
               "fixed_axis_wheel", "rolling_incline")                         # V14-rotation (v1.4 only, spec=4)
SPEC_VERSION = 1            # dataset strings carry spec=1 (spec §3.8: the cache checks knob strings, not frame content)
# Data spec v1.4 dataset strings (V14-integ, 2026-12-18): spec=4 = v1.4 model, v1.4 schedule (physlaw.schedule.SYSTEMS_V14), the
# v1.4 time protocol (horizon 64, context 32, starts 32..56) and post-generation acceptance (physlaw.v14_dataset). Systems that
# also have older strings keep them bit-identical (M1 spec=1, M3 spec=2); M2 forced_bodies has no v1.4 string (it is split into
# the five puck scenes); the V14-new and V14-split scenes exist only under spec=4.
V14_SPEC = 4
V14_SYSTEMS = ("oscillator_net", "unequal_collisions", "projectile", "spring_oscillator", "open_chain", "tilt_single_puck",
               "tilt_many_pucks", "push_single_puck", "push_all_pucks", "push_one_puck_of_many",
               "fixed_axis_wheel", "rolling_incline")
PHYSICAL_TICK_SECONDS = {"oscillator_net": .25, "forced_bodies": .25, "unequal_collisions": .25,
                         "projectile": .25, "spring_oscillator": .25, "open_chain": .25,
                         **{n: .25 for n in ("tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks",
                                             "push_one_puck_of_many")},
                         "fixed_axis_wheel": .25, "rolling_incline": .25}
V14_NEW = ("projectile", "spring_oscillator", "open_chain")     # physlaw.textbook_scenes; registered under spec=4 (V14-integ)
V14_ROTATION = ("fixed_axis_wheel", "rolling_incline")          # physlaw.rotation_scenes; spec=4 only (V14-rotation)

# ———————————————————— random streams (spec §3.8) ————————————————————
STREAM_INIT = 0             # initial values, geometry templates, body counts
STREAM_ACTION = 1           # commanded actions
STREAM_POLICY = 9           # collection policy (reserved; law systems use the random policy only)
STREAM_APPEARANCE = 14      # colours, textures, colour maps
STREAM_COUNT = 15           # extra bodies of count extrapolation
STREAM_PARAM = 16           # per-trajectory physical coefficients (PRAND stream)
STREAM_NOISE = 17           # stochastic dynamics noise, with replica r
STREAM_VIOLATION = 18       # violation operators (t_v, operator internals)
STREAM_SYMMETRY = 19        # symmetry transforms (angles, shifts)
STREAM_SHOTS = 20           # quantum single shots and detector hits, with replica r
STREAM_ACTION_SUFFIX = 21   # M3 under dataset v1.3: actions after the aiming prefix (r10 §3.4 item 3), independent of stream 1
RESERVED_STREAMS = tuple(range(2, 14))      # taken by variants.py / timing.py / camera.py knobs; never reused here
ALLOWED_STREAMS = (STREAM_INIT, STREAM_ACTION, STREAM_POLICY, STREAM_APPEARANCE, STREAM_COUNT, STREAM_PARAM,
                   STREAM_NOISE, STREAM_VIOLATION, STREAM_SYMMETRY, STREAM_SHOTS, STREAM_ACTION_SUFFIX)
REPLICA_STREAMS = (STREAM_NOISE, STREAM_SHOTS)


def _system_index(system: str) -> int:
    if system not in SYSTEM_INDEX:
        raise ValueError(f"{system!r} is not a law-audit system; registered order: {ORDER}")
    return SYSTEM_INDEX[system]


def entropy(system: str, trajectory_id: int, stream: int, replica: int | None = None) -> list[int]:
    """[1703, 1000 + index, id, stream] or, for streams 17 and 20, [1703, 1000 + index, id, stream, r] (r = 0 is the dataset's
    own trajectory, r >= 1 are ensemble replicas, spec §3.7)."""
    index = _system_index(system)
    if type(trajectory_id) is not int or trajectory_id < 0:
        raise ValueError("trajectory_id must be a non-negative int")
    if type(stream) is not int or stream not in ALLOWED_STREAMS:
        raise ValueError(f"stream {stream!r} is not a law-system stream {ALLOWED_STREAMS} (2–13 are taken by knobs)")
    if stream in REPLICA_STREAMS:
        if type(replica) is not int or replica < 0:
            raise ValueError(f"stream {stream} needs a replica index r >= 0")
        return [1703, 1000+index, trajectory_id, stream, replica]
    if replica is not None:
        raise ValueError(f"stream {stream} has no replica index")
    return [1703, 1000+index, trajectory_id, stream]


def rng(system: str, trajectory_id: int, stream: int, replica: int | None = None) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy(system, trajectory_id, stream, replica))))


# ———————————————————— per-trajectory coefficients (spec §3.1) ————————————————————
MODES = ("train", "combo", "extrap")
COMBO_QUANTILE = .25        # same corner size as PRAND (variants.COMBO_QUANTILE)
WORLDS = (1, 16, 128)       # worlds=K knob (only for the L-tier data-amount experiment, spec §3.1/§9)


@dataclass(frozen=True)
class Coef:
    """One equation coefficient drawn per trajectory. Training range [lo, hi] (log-uniform for scale coefficients, uniform
    otherwise); extrapolation range adjoins it on one side; p_zero = probability of being exactly 0 (the conservative subset,
    spec §3.1: 30–40 % for damping / friction / tilt / loss terms). term = the equation term it multiplies (spec §3.1: at least
    two coefficients of *different* terms must pass I1a and I1b)."""
    lo: float
    hi: float
    ext_lo: float | None = None
    ext_hi: float | None = None
    log: bool = True
    p_zero: float = 0.
    term: str = ""
    unit: str = ""

    def __post_init__(self):
        if not (math.isfinite(self.lo) and math.isfinite(self.hi)):
            raise ValueError("Coef bounds lo, hi must be finite")
        if not self.lo < self.hi:
            raise ValueError("Coef needs lo < hi")
        if (self.ext_lo is None) != (self.ext_hi is None):
            raise ValueError("ext_lo and ext_hi go together")
        if self.ext_lo is not None and not (self.ext_lo < self.ext_hi and (self.ext_lo == self.hi or self.ext_hi == self.lo)):
            raise ValueError("the extrapolation range must adjoin the training range on one side without overlap")
        if self.log and (self.lo <= 0. or (self.ext_lo is not None and self.ext_lo <= 0.)):
            raise ValueError("log-uniform ranges must be positive")
        if not 0. <= self.p_zero < 1.:
            raise ValueError("p_zero must be in [0, 1)")

    def value(self, q: float, extrap: bool = False) -> float:
        a, b = (self.ext_lo, self.ext_hi) if extrap else (self.lo, self.hi)
        if self.log:
            return float(math.exp(math.log(a)+(math.log(b)-math.log(a))*q))
        return float(a+(b-a)*q)


@dataclass(frozen=True)
class Choice:
    """A hidden categorical coefficient (e.g. M2's way the action acts). Equal probabilities."""
    options: tuple
    term: str = ""

    def value(self, q: float) -> str:
        return self.options[min(int(q*len(self.options)), len(self.options)-1)]


def param_id(trajectory_id: int, worlds: int | None) -> int:
    """worlds=K (spec §3.1): the parameter entropy uses id mod K instead of id, so K worlds each get many initial values.
    K = 1 is the fixed-theta control. None = off (every trajectory its own world)."""
    if worlds is None:
        return trajectory_id
    if type(worlds) is not int or worlds not in WORLDS:
        raise ValueError(f"worlds must be one of {WORLDS}")
    return trajectory_id % worlds


def _in_corner(names, q, zero, combo) -> bool:
    return all(not zero[names.index(n)] and (q[names.index(n)] >= 1.-COMBO_QUANTILE if side == "hi"
                                              else q[names.index(n)] < COMBO_QUANTILE) for n, side in combo)


def draw_params(system: str, table: dict, combos: tuple, mode: str, trajectory_id: int, worlds: int | None = None
                ) -> tuple[dict, dict]:
    """→ (params {name: value}, meta). Stream 16, consumed in a fixed order so that the train draw of an id is the base of its
    combo / extrap draws (PRAND rule):
    1. repeat: draw a [P, 2] block of U(0,1) (column 0 = quantile, column 1 = zero gate) until no combo corner is hit
       (a corner is hit only when both its coefficients are non-zero and in their corner quantiles);
    2. combo: one integer picks the corner, two U(0,1) put the pair inside it (their zero gates are switched off);
       extrap: one integer picks a coefficient with an extrapolation range, one U(0,1) is its quantile there (gate off).
    Initial values (stream 0) and actions (stream 1) are untouched, so the same id pairs across modes and worlds."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    names = tuple(table)
    pid = param_id(trajectory_id, worlds)
    g = rng(system, pid, STREAM_PARAM)
    while True:
        block = g.random((len(names), 2))
        q = block[:, 0].copy()
        zero = [isinstance(table[n], Coef) and block[i, 1] < table[n].p_zero for i, n in enumerate(names)]
        if not any(_in_corner(names, q, zero, c) for c in combos):
            break
    meta = {"mode": mode, "param_id": pid}
    ext = None
    if mode == "combo":
        j = int(g.integers(len(combos))); w = g.random(2)
        for (name, side), x in zip(combos[j], w):
            i = names.index(name)
            q[i] = 1.-COMBO_QUANTILE*x if side == "hi" else COMBO_QUANTILE*x
            zero[i] = False
        meta["combo"] = tuple(n for n, _ in combos[j])
    elif mode == "extrap":
        candidates = tuple(n for n in names if isinstance(table[n], Coef) and table[n].ext_lo is not None)
        ext = candidates[int(g.integers(len(candidates)))]
        i = names.index(ext)
        q[i] = g.random(); zero[i] = False
        meta["extrap"] = ext
    params = {}
    for i, n in enumerate(names):
        c = table[n]
        params[n] = c.value(float(q[i])) if isinstance(c, Choice) else (0. if zero[i] else c.value(float(q[i]), n == ext))
    meta["zero"] = tuple(n for i, n in enumerate(names) if zero[i])
    return params, meta


def check_table(table: dict, combos: tuple) -> None:
    for combo in combos:
        if len(combo) != 2 or combo[0][0] == combo[1][0]:
            raise ValueError(f"bad combo {combo}")
        for n, side in combo:
            if n not in table or not isinstance(table[n], Coef) or side not in ("hi", "lo"):
                raise ValueError(f"bad combo member {n}/{side}")
    if not any(isinstance(c, Coef) and c.ext_lo is not None for c in table.values()):
        raise ValueError("at least one coefficient needs an extrapolation range")


# ———————————————————— appearance (stream 14, spec §3.4) ————————————————————
# Global fixed palettes (absolute colour scale, no per-frame normalisation). Main data draws from MAIN; appearance OOD from OOD.
PALETTES = {
    "main": np.array([[230., 150., 50.], [60., 190., 220.], [210., 80., 180.], [240., 220., 60.], [120., 220., 120.],
                      [160., 120., 240.], [235., 90., 80.], [90., 140., 235.]]),
    "ood": np.array([[250., 250., 250.], [150., 100., 60.], [40., 160., 140.], [200., 200., 120.], [255., 160., 200.]]),
}
MIN_COLOR_DISTANCE = 60.    # RGB Euclidean, within one frame (identity must not be confusable, I3)


def appearance(system: str, trajectory_id: int, n: int, palette: str = "main") -> dict:
    """Body colours for one trajectory (stream 14), distinct within the frame. Independent of every physical coefficient."""
    p = PALETTES[palette]
    if not 0 < n <= len(p):
        raise ValueError(f"palette {palette} has {len(p)} colours, asked for {n}")
    order = rng(system, trajectory_id, STREAM_APPEARANCE).permutation(len(p))[:n]
    colors = p[order]
    d = np.linalg.norm(colors[:, None]-colors[None], axis=-1)+np.eye(n)*1e9
    if n > 1 and d.min() < MIN_COLOR_DISTANCE:
        raise AssertionError("palette violates the minimum colour distance")
    return {"palette": palette, "color_index": tuple(int(i) for i in order), "colors": colors}


# ———————————————————— commanded actions (stream 1; the simulation.sample_controls convention) ————————————————————
HORIZONS = (32, 64, 128)


def commanded(system: str, trajectory_id: int, horizon: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ (starts int64[S], ends int64[S], values float64[S,2]): segment lengths 1/4/8, 20 % zero, else U[-0.5,0.5]^2, the last
    segment cut at the horizon. Same draws as simulation.sample_controls / systems._commanded_ticks (random policy), so the first
    32 ticks of a long horizon equal horizon 32. Entropy fixed by the system index, not by the active dataset."""
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}")
    g = rng(system, trajectory_id, STREAM_ACTION)
    starts, ends, values, tick = [], [], [], 0
    while tick < horizon:
        length = int(g.choice((1, 4, 8)))
        value = np.zeros(2) if g.random() < .2 else g.uniform(-.5, .5, 2)
        starts.append(tick); tick = min(tick+length, horizon); ends.append(tick); values.append(value)
    return np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64), np.array(values, dtype=np.float64)


def spec_version(system: str) -> int:
    """The legacy (first) spec=… of a system: SPEC_VERSION unless the system's protocol names its own (time_index.PROTOCOLS;
    M3 under spec v1.2: 2; the v1.4-only scenes: V14_SPEC). Every value a dataset string may carry: spec_versions."""
    from . import time_index
    return time_index.PROTOCOLS.get(system, {}).get("spec", SPEC_VERSION)


def spec_versions(system: str) -> tuple:
    """Every spec=… a dataset string of this system may carry: the legacy one (spec_version) and, for V14_SYSTEMS, V14_SPEC."""
    first = spec_version(system)
    return (first,) if first == V14_SPEC or system not in V14_SYSTEMS else (first, V14_SPEC)


def horizon(system: str) -> int:
    """Main trajectory length L of a system in ticks (time_index.PROTOCOLS; 32 unless listed there)."""
    from . import time_index
    return time_index.horizon_of(system)


def expand(starts, ends, values, horizon: int) -> np.ndarray:
    u = np.zeros((horizon, 2))
    for a, b, value in zip(starts, ends, values):
        u[a:b] = value
    return u


def check_actions(u) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2 or u.shape[0] not in HORIZONS or u.shape[1] != 2:
        raise ValueError(f"actions must be float64[horizon,2], horizon in {HORIZONS}")
    if not np.isfinite(u).all():
        raise ValueError("actions must be finite")
    if np.abs(u).max() > .5:
        raise ValueError("actions must lie in [-0.5,0.5]")
    return u


# ———————————————————— family split (spec §3.3 "按族划分", §3.8 "划分") ————————————————————
COUNT = 2000
SPLITS = {"train": range(0, 1600), "validation": range(1600, 1800), "test": range(1800, 2000)}
# Certification-only ids (DSET2; spec §16.3 eligibility 6, zero-defect checklist "样本量"): a reserved block after the dataset ids
# for scene certification when the ~67 test families per scene are too few. They never enter a dataset string (law datasets
# have exactly COUNT = 2000 trajectories), a training mix, the validation or the test split; how many are used per scene is
# fixed from the power estimate before P7 (tools/physlaw_scan.py --ids certification) and written into the certification record.
CERTIFICATION_IDS = range(2000, 4000)


def split_of(trajectory_id: int) -> str:
    """train / validation / test for 0–1999, certification for the reserved block 2000–3999."""
    if type(trajectory_id) is not int or not (0 <= trajectory_id < COUNT or trajectory_id in CERTIFICATION_IDS):
        raise ValueError(f"law-system ids are integers in [0, {COUNT}) or the certification block "
                         f"[{CERTIFICATION_IDS.start}, {CERTIFICATION_IDS.stop})")
    if trajectory_id in CERTIFICATION_IDS:
        return "certification"
    return next(s for s, r in SPLITS.items() if trajectory_id in r)


@dataclass(frozen=True)
class Piece:
    """A derived test piece (parameter do, action counterfactual, violation, quadruple, symmetry, discretisation, appearance,
    count, long horizon, ensemble replica). family_id is the id it is derived from; every piece inherits its family's split."""
    family_id: int
    kind: str
    split: str
    detail: tuple = ()

    def __post_init__(self):
        if split_of(self.family_id) != self.split:
            raise AssertionError(f"piece {self.kind} of family {self.family_id} declared split {self.split}, "
                                 f"family is {split_of(self.family_id)}")


def derive(family_id: int, kind: str, *detail) -> Piece:
    return Piece(family_id, kind, split_of(family_id), tuple(detail))


def assert_training_mix(ids) -> None:
    """Training manifests never contain an id >= 1600 (validation / test families)."""
    bad = [int(i) for i in ids if int(i) >= SPLITS["validation"].start]
    if bad:
        raise AssertionError(f"training mix contains validation/test ids {bad[:5]}…")


def assert_certification_ids(ids) -> None:
    """Certification runs only use the reserved block (never a dataset id, so never a train / validation / test family)."""
    bad = [i for i in ids if type(i) is not int or i not in CERTIFICATION_IDS]     # strict, like split_of: no 2000.5, no "2000"
    if bad:
        raise AssertionError(f"certification ids must be integers in {CERTIFICATION_IDS}: {bad[:5]}…")


def assert_test_pieces(pieces) -> None:
    """Test pieces only come from families 1800–1999."""
    for p in pieces:
        if not isinstance(p, Piece) or p.split != "test":
            raise AssertionError(f"test piece outside 1800–1999: {p}")


# ———————————————————— certification records (spec §3.6 item 5, §11 ladder) ————————————————————
CERTIFICATION_VERSION = "dset1-p1-provisional"     # thresholds marked [提议] are provisional until P7 freezes them
LADDER = (("simulation", ("I0",)),
          ("observation", ("I3", "I6", "I7", "I8")),
          ("identifiability", ("I1a-obs", "I1b", "I2", "I1a-vis")),
          ("intervention", ("I4", "I5", "I8")),
          ("law", ("exam", "positive-control")))
STATUSES = ("pass", "fail", "boundary", "pending", "not_applicable")


@dataclass
class Certification:
    """certification_level = number of consecutive ladder rungs whose gates all passed (not_applicable counts as passed;
    pending, boundary and fail block). Failed or boundary items are kept as coverage data; re-judging under a new version
    only re-reads the stored evidence."""
    system: str
    item: str                 # "simulator", a parameter coordinate, or a law code
    kind: str                 # simulator / param / law
    gates: dict = field(default_factory=dict)       # gate -> {"status": ..., "value": ..., "threshold": ..., "ci": ...}
    version: str = CERTIFICATION_VERSION
    scene: str | None = None  # generator_scene_id when the record is per scene (spec §16.3 eligibility 6), None = whole system

    def set(self, gate: str, status: str, **evidence) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        self.gates[gate] = {"status": status, **evidence}

    @property
    def level(self) -> int:
        level = 0
        for _, gates in LADDER:
            if all(self.gates.get(g, {"status": "pending"})["status"] in ("pass", "not_applicable") for g in gates):
                level += 1
            else:
                break
        return level

    @property
    def failure_reason(self) -> str | None:
        for rung, gates in LADDER:
            for g in gates:
                s = self.gates.get(g, {"status": "pending"})["status"]
                if s not in ("pass", "not_applicable"):
                    return f"{rung}: {g} {s}"
        return None

    def record(self) -> dict:
        out = {"system": self.system, "item": self.item, "kind": self.kind, "certification_level": self.level,
               "certification_version": self.version, "failure_reason": self.failure_reason, "gates": self.gates}
        if self.scene is not None:
            out["generator_scene_id"] = self.scene
        return out


# ———————————————————— the model base class ————————————————————
SCENE_ID_FIELDS = ("generator_scene_id", "identifiable_mechanism_id")


@dataclass(frozen=True)
class Setup:
    """Everything fixed per trajectory: coefficients (stream 16), geometry / initial template (stream 0), appearance (14)."""
    system: str
    trajectory_id: int
    params: dict
    meta: dict
    geometry: object
    appearance: dict


class LawModel:
    """Pure physics + rendering of one law-audit system (no dataset globals). Subclasses define COEFS, COMBOS, COORDS,
    geometry(), initial(), tick() and draw(). The state is a 1-D float64 vector that fully determines the future
    (continuation from any tick equals the slice of the whole trajectory bit for bit, spec §3.8 "逐位续算")."""
    name = ""
    encoding = "pair"           # pair: z_t = E(I_{t-1}, I_t); dup: z_t = E(I_t, I_t)  (spec §3.8)
    COEFS: dict = {}
    COMBOS: tuple = ()
    COORDS: dict = {}           # identifiable coordinate -> description (the exam parameter table lives in these, spec §3.1)
    SHAPES: tuple = ()          # geometry / count holdouts selected by the shape knob (None = training mix)
    ACTION_MANIFEST: dict = {}
    SYMMETRY_MANIFEST: dict = {}
    WRONG_LAWS: dict = {}
    OBSERVABLE: tuple = ()      # quantities visible in the frames (I1a-obs input), spec §3.2
    HIDDEN_DOF: tuple = ()      # state degrees of freedom the frames do not show (I3), spec §3.2
    I1A_READOUT: str | None = None      # None: I1a-obs from the 8-tick context probes; else a simulator-fit window of the
                                        # scanner (physlaw.fit_readout; "ctx32" = the 32-tick context)

    def setup(self, trajectory_id: int, mode: str = "train", shape: str | None = None, worlds: int | None = None,
              palette: str = "main", params: dict | None = None) -> Setup:
        """params: override (parameter do-intervention / scans); meta then records the override."""
        if shape is not None and shape not in self.SHAPES:
            raise ValueError(f"{self.name}: shape must be one of {self.SHAPES} or None")
        drawn, meta = draw_params(self.name, self.COEFS, self.COMBOS, mode, trajectory_id, worlds)
        if params is not None:
            unknown = set(params)-set(self.COEFS)
            if unknown:
                raise ValueError(f"{self.name}: unknown coefficients {sorted(unknown)}")
            drawn = {**drawn, **params}
            meta = {**meta, "override": tuple(sorted(params))}
        geometry = self.geometry(trajectory_id, shape)
        meta = {**meta, **self.scene_ids_of(geometry, drawn)}
        return Setup(self.name, trajectory_id, drawn, meta, geometry,
                     appearance(self.name, trajectory_id, self.n_bodies(geometry), palette))

    # —— scene ids (spec §16.1 rule 4; DSET2) ——
    def scene_ids_of(self, geometry, params) -> dict:
        """{"generator_scene_id": "<system>/<scene>", "identifiable_mechanism_id": "<system>/<class>"}. generator_scene_id
        follows the counting rules of spec §16.1 (visible configuration + mechanisms + action coupling); identifiable_mechanism_id
        is the class a model can tell apart in the allowed contexts and actions (hidden-identity scenes still need the P7
        identity probe before they count as verified distinct mechanisms)."""
        raise NotImplementedError

    def scene_ids(self, setup) -> dict:
        return {k: setup.meta[k] for k in SCENE_ID_FIELDS} if all(k in setup.meta for k in SCENE_ID_FIELDS) \
            else self.scene_ids_of(setup.geometry, setup.params)

    # —— to implement ——
    def geometry(self, trajectory_id, shape): raise NotImplementedError
    def n_bodies(self, geometry) -> int: raise NotImplementedError
    def initial(self, setup: Setup) -> np.ndarray: raise NotImplementedError
    def tick(self, state, u, setup: Setup, substeps=None, record=None) -> np.ndarray: raise NotImplementedError
    def draw(self, states, setup: Setup, resolution: int = 256) -> np.ndarray: raise NotImplementedError

    def check(self, state, setup) -> None:
        if not np.isfinite(state).all():
            raise ValueError(f"{self.name} diverged")

    # —— prehistory and continuation (spec §3.8) ——
    def start(self, setup: Setup, substeps=None, record=None) -> tuple[np.ndarray, np.ndarray]:
        """prehistory_generation: pair systems draw the initial value at t = -1 and pre-run one zero-action tick to t = 0
        (noise of that tick = the first block of the noise stream for stochastic systems); dup systems draw at t = 0 and the
        returned t = -1 state is None."""
        q = self.initial(setup)
        if self.encoding == "dup":
            return None, q
        q0 = self.tick(q, np.zeros(2), setup, substeps=substeps, record=record, tick_index=-1)
        self.check(q0, setup)
        return q, q0

    def advance(self, state, u, setup: Setup, start: int, ticks: int, substeps=None, record=None) -> np.ndarray:
        """From the state at tick `start`, apply u[start:start+ticks] → [ticks+1, D]."""
        u = check_actions(u)
        if type(start) is not int or type(ticks) is not int or not 0 <= start <= start+ticks <= len(u):
            raise ValueError(f"continuation must satisfy 0 <= start <= start+ticks <= {len(u)}")
        q = np.asarray(state, dtype=np.float64).copy(); out = [q]
        for t in range(start, start+ticks):
            q = self.tick(q, u[t], setup, substeps=substeps, record=record, tick_index=t)
            self.check(q, setup)
            out.append(q)
        return np.stack(out)

    def trajectory(self, setup: Setup, u, substeps=None, record=None) -> np.ndarray:
        """→ states [horizon+2, D] (index f = tick f-1) for pair systems, [horizon+1, D] (tick 0..horizon) for dup systems."""
        u = check_actions(u)
        q_prev, q0 = self.start(setup, substeps=substeps, record=record)
        rest = self.advance(q0, u, setup, 0, len(u), substeps=substeps, record=record)
        return rest if q_prev is None else np.concatenate((q_prev[None], rest))

    def first_tick(self) -> int:
        return -1 if self.encoding == "pair" else 0


def model(name: str, spec: int | None = None) -> "LawModel":
    """The implemented LawModel of a registered law system (P1: M1, M2; P2: M3; V14-new, V14-split). spec=V14_SPEC: the v1.4
    model of the system (physlaw.v14_dataset.model: M1 OscillatorNet.v14(), M3 UnequalCollisions("v1.4"), the v1.4-only scenes
    as registered); None or a legacy spec: the registry entry (unchanged)."""
    from . import collisions, mechanics, rotation_scenes, textbook_m2, textbook_scenes
    models = {**mechanics.MODELS, collisions.MODEL.name: collisions.MODEL, **textbook_m2.MODELS, **textbook_scenes.MODELS,
              **rotation_scenes.MODELS}
    if name not in models:
        raise ValueError(f"{name!r} is not implemented yet (implemented: {IMPLEMENTED}; order: {ORDER})")
    if spec == V14_SPEC:
        from . import v14_dataset
        return v14_dataset.model(name)
    return models[name]

"""TT1: MuJoCo tabletop classical-mechanics sandbox (unified plan 2026-12-15, section 4.3).

A pusher moves on a table and pushes 2-4 rigid bodies (box, cylinder, sphere). Physics: gravity, Coulomb friction,
rolling resistance, collisions with a per-pair restitution, optional spring between two objects, optional table tilt,
optional stacking, optional rim (low walls); without a rim objects can fall off the table edge onto the floor.
Pure functions: environment sampling, MJCF construction, simulation with ground truth, rendering, continuation.
Registered in datasets/systems/variants by TT2 (docs/segments/TT2.md): datasets.SYSTEMS[12] = "tabletop",
systems.TabletopSystem, variants family / tubelet. Full spec and acceptance list of the generator: docs/segments/TT1.md.
TT3 (docs/segments/TT3.md, audit 2026-12-16 D7-D9, E9): 0.125 s tick, force-limited pusher, readout target,
start reconstruction and the registered scene's continuation interface.
TT4 (docs/segments/TT4.md, Jerry 2026-12-17 12:20 UTC, option A): SEEK_PROB 0.5 -> 0.9, and the ood_mass heavy object's
mu in [0.1, 0.25] so the force-limited pusher can move it.
TT5 (docs/segments/TT5.md, coordinator 2026-12-17 15:09/15:36 UTC): a minimum command |u| L >= MIN_COMMAND_TICKS = 0.3
per non-zero segment.
TT6 (docs/segments/TT6.md, Jerry 2026-12-17 16:03 UTC): post-generation acceptance. A trajectory with a full-window segment
whose pusher effect is below 3 sigma is redrawn as a whole (retry_entropy: an attempt dimension on every stream);
the dataset's trajectory is dataset_env / generate (accepted attempt, table ACCEPT_RETRIES); sample_env is the raw draw.

Conventions (same as second_order.py):
- control period 0.125 s (8 frames per second; TT3, audit D7: at 0.25 s a slide or a collision ended inside one
  frame; the 2-D scenes keep 0.25 s), 32 control ticks (4 s); input u is the executed action [T,2] float64 (stage 2: systems.applied_ticks);
  the action is the pusher's commanded planar velocity, v_cmd = SPEED * u (m/s).
- 34 frames per trajectory, frame f <-> tick f-1: the state is drawn at t = -1 (after a settle phase), one zero-action
  pre-run tick takes it to t = 0, then tick t applies u[t]. Frames 1..33 are the dataset's 33 frames, frame 0 is the
  previous frame for pair (two-frame) encoding.
- random streams: entropy [1703, 1000+SYSTEM_INDEX, trajectory_id, stream] (TT6: + [RETRY_TAG, attempt] for attempt >= 1); SYSTEM_INDEX = 12 = the position tabletop
  will take when appended to datasets.SYSTEMS, so simulation.seed_entropy gives the same entropy after registration.
  Stream 0 = layout and initial velocities, 1 = actions (stage 2 uses systems.commanded_controls), 13 = physical
  parameters and component switches, 14 = appearance. Appearance never draws from 0 or 13 and vice versa, so
  appearance is independent of physics by construction (Kang 2025: video models generalise by colour > size > ...).
- world: metres, z up, table top at z = 0, gravity 9.81 m/s^2 (rotated by the tilt angle when tilt is on; the camera is
  fixed to the table, so a tilted table looks like a level table with sideways gravity).
- every contact is an explicit <pair>, so each pair's friction and restitution follow a written rule (pair_rules()).
"""
from __future__ import annotations

import dataclasses
import itertools
import math
import os
import sys

import numpy as np

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")      # headless Linux: EGL (must be set before mujoco is imported)

SYSTEM = "tabletop"
SYSTEM_INDEX = 12
TICKS = 32
PERIOD = .125                        # TT3 (audit D7): 8 frames/s; was 0.25 s (4 frames/s, 8 s trajectories)
FRAMES = TICKS+2                     # frames 0..33 = tick -1..32
DT = .00125                          # physics step (s); TT3: was 2 ms, which does not divide 0.125 s
SUBSTEPS = 100                       # PERIOD / DT
SIZE = 256
GRAVITY = 9.81

SPEED = .8                           # m/s per action unit (actions are in [-0.5, 0.5] per axis -> up to 0.4 m/s)
TABLE_HALF = .5                      # table is 1.0 m x 1.0 m
TABLE_THICK = .04
FLOOR_Z = -.6
RIM_HEIGHT = .025
RIM_THICK = .02
PUSHER_RADIUS = .025
PUSHER_HALF_HEIGHT = .06
PUSHER_GAP = .004                    # pusher bottom above the table top (the pusher never touches the table)
PUSHER_RANGE = .45                   # pusher centre stays in [-0.45, 0.45]^2 (slide-joint limits)
PUSHER_MASS = .2                     # TT3 (audit D8): light pusher (was 1 kg), the pushed object's mass dominates the inertia
PUSHER_KV = 50.                      # velocity servo gain (N s/m): force = kv (v_cmd - v), clipped to +-PUSHER_FORCE (was 200).
                                     # kv DT / PUSHER_MASS = 0.31 < 1: one saturated step changes the speed by less than the
                                     # linear band F/kv, so the clipped servo settles instead of chattering (at 0.1 kg and
                                     # kv 200 it oscillates by +-0.02 m/s)
PUSHER_FORCE = 2.                    # TT3 (audit D8): about the largest sliding friction of a training object
                                     # (0.4 kg x mu 0.5 x g = 1.96 N), so pushing is force limited and mass shows; was 40 N
                                     # (a kinematic push). Sweep: unified-plan/mujoco-tabletop/tt3/pusher_mass_sweep.py
SEEK_PROB = .9                       # share of non-zero action segments that seek an object (default_actions).
                                     # TT4 (Jerry 2026-12-17 12:20 UTC, option A): was 0.5; at 0.5 the heavy-and-rough
                                     # corner of the training family (m >= 0.32 kg, mu >= 0.37) reached a 3f (6.9 px)
                                     # 8-tick effect in 63% of touched objects, at 0.9 in 82% (2 N force kept).
                                     # Sweep: unified-plan/mujoco-tabletop/acceptance/ttsweep.py
PUSH_THROUGH = .1                    # m, seek goal lies this far beyond the object's initial centre
MIN_COMMAND_TICKS = .3              # TT5: every non-zero segment commands |u| x ticks >= this (|u| = Euclidean norm of the
                                     # action, ticks = the segment's length after the cut at tick 32), so the pusher itself
                                     # moves visibly in every segment: a pusher at rest travels SPEED |u| L PERIOD = 0.1 |u| L m,
                                     # 22 |u| L px at 220 px/m, = 6.6 px at the minimum. A moving pusher loses up to about a
                                     # third of a 1-tick step to the force-capped speed changes before and after it (worst
                                     # case on a grid of previous/next commands in {-0.5, 0, 0.5}^2 and 8 directions: 3.0 px
                                     # at 0.2, 4.51 px at 0.3; continuous searches found 4.24 px (Codex TT5) and 4.21 px), so 0.3
                                     # stays above 3 sigma = 3.63 px by about 1.16x, not 1.2x (sigma = 1.21 px, coordinator
                                     # 2026-12-17 15:36 UTC; visibility audit 2026-12-17 section 2 item 9). A smaller seek or random command
                                     # is scaled up to it, direction kept (a seek then overshoots a little, like
                                     # PUSH_THROUGH); no extra random draw
PUSHER_MU = .2                       # pusher-object friction (smooth pusher)
CONTACT_OMEGA = 250.                 # rad/s, contact spring: solref = (-OMEGA^2, -2 z OMEGA) (direct stiffness/damping)
TORSION_MU = .001                    # torsional friction (m) of object-support contacts
SPRING_DAMPING = 0.                  # N s/m; none: implicitfast integrates tendon damping implicitly, which the explicit impulse record would miss
SETTLE_SECONDS = .5
DEBOUNCE = 16                        # substeps (20 ms): a pair must be apart this long before a new contact onset counts
SUPPORT_LAYOUT = .28                 # free objects start inside [-0.28, 0.28]^2
LAYOUT_TRIES = 5000
PUSHER_LAYOUT = .4                   # pusher start inside [-0.4, 0.4]^2 ...
PUSHER_GAP_RANGE = (.03, .12)        # ... at this clearance from one randomly chosen object

SHAPES = ("box", "cylinder", "sphere")
SWITCHES = ("spring", "tilt", "stack", "rim")
HELD_OUT_PAIRS = (("spring", "tilt"), ("stack", "rim"))
FAMILIES = ("train", "ood_pair", "ood_count", "ood_mass", "ood_friction")

# parameter ranges of the training family (each OOD family changes one factor, see sample_env; exception since TT4:
# ood_mass changes the heavy object's mass and its mu)
MASS_UNIT = .2                       # kg; m_i = MASS_UNIT * r_i
MASS_RATIO_TRAIN = (1., 2.)          # r_i log-uniform in [1, 2]
MASS_RATIO_OOD = 4.                  # ood_mass: one object has r = 4
MU_TRAIN = (.1, .5)
MU_OOD = (.02, .06)                  # ood_friction: all objects (below the training range)
MU_OOD_MASS_HEAVY = (.1, .25)        # ood_mass: the r = 4 object's mu (TT4, Jerry 2026-12-17 12:20 UTC); the other
                                     # objects keep MU_TRAIN. On a level table, alone: mu m g <= 0.25 x 0.8 kg x 9.81 =
                                     # 1.96 N <= PUSHER_FORCE, so the pusher can slide it along one axis (at mu 0.5 it
                                     # needed 3.9 N, above the 2.83 N two-axis maximum). Not guaranteed uphill on a tilted
                                     # table (5 deg: m g (mu cos + sin) = 2.64 N), as a stack bottom (the top's weight adds
                                     # friction) or against other objects. The value is the train draw mapped affinely onto
                                     # this range (no extra draw: every other stream-13 value stays the train one)
ROLL_RANGE = (.0005, .002)           # rolling-resistance length (m)
RESTITUTION_RANGE = (.3, .8)         # effective restitution e_i (normal impact on the table at 1 m/s)
SPRING_K_RANGE = (3., 12.)           # N/m
TILT_DEG_RANGE = (2., 5.)            # tan(5 deg) = 0.087 < min training mu: boxes stay unless pushed
N_TRAIN = (2, 3)
# object size relative to the coarse grid: at the table centre the camera maps 1 m to about 220 px horizontally, so a
# 32-px coarse cell of the 256-px frame (8x8 grid) is about 0.145 m. Horizontal half extent (box half side, cylinder or
# sphere radius) per class: small = full width 8-13 px (< 1/2 cell), cell = 29-35 px (about one cell), large = 48-62 px.
# A small box is bounded by its footprint circle instead (half sides drawn from the class range / sqrt 2, so its width
# stays below half a cell at every yaw; Codex TT1 F5); cell and large boxes keep the half-side rule (a rotated cell box
# is up to about 1.6 cells wide).
SIZE_CLASS_NAMES = ("small", "cell", "large")
SIZE_CLASSES = {"small": (.018, .03), "cell": (.065, .08), "large": (.11, .14)}
HEIGHT_CLASSES = {"small": (.018, .03), "cell": (.04, .07), "large": (.05, .08)}
MAX_LARGE = 2
CELL_PAIR_PROB = .25                 # share of trajectories (without stack) whose objects 0, 1 are small and touching
CELL_PAIR_GAP = .0005                # m between their surfaces at the start
STACK_OFFSET = .01                   # m, the top of a stack is off the bottom's centre by up to this per axis
N_OOD = 4

ENTITY_EXTRA = ("pusher", "table", "floor", "rim")    # entity ids n..n+3 after the n objects

STREAM_LAYOUT = 0
STREAM_ACTIONS = 1
STREAM_PHYSICS = 13
STREAM_APPEARANCE = 14
STREAM_EXTRA = 15                    # ood_count: layout of the objects added to the paired train scene

PUSHER_RGBA = (.92, .92, .92, 1.)
SPRING_RGBA = (.85, .72, .30, 1.)
FLOOR_RGBA = (.12, .13, .15, 1.)
RIM_RGBA = (.55, .50, .45, 1.)
CAMERA_ELEVATION_DEG = 60.
CAMERA_DISTANCE = 1.6
CAMERA_FOVY = 40.


RETRY_TAG = 7919                     # TT6: entropy marker of a regenerated trajectory, the same convention as
                                     # physlaw.learnability.RETRY_TAG / retry_entropy (V14-core): [*entropy, RETRY_TAG, attempt]


def retry_entropy(trajectory_id: int, stream: int, attempt: int = 0) -> list:
    """TT6: entropy of one random stream of attempt `attempt` of a trajectory. Attempt 0 = [1703, 1000+SYSTEM_INDEX,
    trajectory_id, stream] (bit-identical to the generator before TT6); attempt a >= 1 appends [RETRY_TAG, a]
    (learnability.retry_entropy). Every stream of the trajectory (layout, actions, physics, appearance, extra) takes the
    same attempt, so a rejected trajectory is replaced as a whole and the actions stay open loop."""
    if type(attempt) is not int or attempt < 0:
        raise ValueError(f"attempt must be a non-negative int, got {attempt!r}")
    e = [1703, 1000+SYSTEM_INDEX, int(trajectory_id), int(stream)]
    return e if attempt == 0 else e+[RETRY_TAG, attempt]


def rng(trajectory_id: int, stream: int, attempt: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(retry_entropy(trajectory_id, stream, attempt))))


# —— restitution ——
# Every contact is a linear spring-damper in MuJoCo's direct solref format: reference acceleration -k r - b v with
# k = CONTACT_OMEGA^2 and b = 2 z CONTACT_OMEGA (mass independent). Its ideal restitution is exp(-pi z / sqrt(1 - z^2));
# the constraint cannot pull and the step is finite, so the real value is somewhat higher. The table below maps z to the
# measured restitution of a sphere hitting the table at 1 m/s (gravity off). It is generated by
# tools/tabletop_calibrate.py restitution --write and checked by tests/test_tabletop.py; do not edit by hand.
# Impact-speed dependence (0.3-2 m/s) is reported by the same tool (about +-5% at z = 0.3).
# <restitution-table:begin>
RESTITUTION_TABLE = (
    (0.02, 0.940344),
    (0.04, 0.882186),
    (0.06, 0.826803),
    (0.08, 0.77469),
    (0.1, 0.735308),
    (0.125, 0.687752),
    (0.15, 0.642178),
    (0.175, 0.598681),
    (0.2, 0.557323),
    (0.25, 0.487632),
    (0.3, 0.432654),
    (0.35, 0.381804),
    (0.4, 0.335402),
    (0.45, 0.302032),
    (0.5, 0.270916),
)
# <restitution-table:end>


def dampratio_for(e: float) -> float:
    """effective restitution e -> contact damping ratio z (inverse of RESTITUTION_TABLE, linear interpolation;
    the ideal linear formula until the table is generated)."""
    if not 0. < e < 1.:
        raise ValueError("restitution must be in (0, 1)")
    if RESTITUTION_TABLE is None:
        return linear_dampratio(e)
    z, e_meas = np.asarray(RESTITUTION_TABLE, dtype=np.float64).T
    if not (e_meas[-1] <= e <= e_meas[0]):
        raise ValueError(f"restitution {e} outside the calibrated range [{e_meas[-1]:.3f}, {e_meas[0]:.3f}]")
    return float(np.interp(e, e_meas[::-1], z[::-1]))


def linear_dampratio(e: float) -> float:
    """damping ratio of a linear spring-damper with restitution e: e = exp(-pi z / sqrt(1 - z^2))."""
    a = -math.log(e)
    return a/math.sqrt(math.pi**2+a*a)


def solref(z: float) -> tuple:
    return (-CONTACT_OMEGA**2, -2.*z*CONTACT_OMEGA)


# —— environment ——
@dataclasses.dataclass(frozen=True)
class Obj:
    shape: str                       # box | cylinder | sphere
    size: tuple                      # box: half extents (x, y, z); cylinder: (radius, half height); sphere: (radius,)
    mass: float                      # kg
    mu: float                        # sliding friction against supports (table, floor, rim)
    roll: float                      # rolling-resistance length (m)
    restitution: float               # effective restitution e_i
    pos: tuple                       # initial centre (x, y, z), before settling
    yaw: float                       # initial rotation about z
    vel: tuple                       # planar velocity (vx, vy) given at t = -1

    @property
    def half_height(self) -> float:
        return self.size[2] if self.shape == "box" else (self.size[1] if self.shape == "cylinder" else self.size[0])

    @property
    def footprint(self) -> float:
        """radius of the bounding circle of the footprint (layout spacing)."""
        return math.hypot(self.size[0], self.size[1]) if self.shape == "box" else self.size[0]


@dataclasses.dataclass(frozen=True)
class Env:
    family: str
    switches: tuple                  # subset of SWITCHES, in SWITCHES order
    objects: tuple                   # tuple[Obj]
    pusher: tuple                    # initial pusher centre (x, y)
    spring_k: float = 0.             # N/m (spring switch); spring joins objects 0 and 1
    spring_rest: float = 0.          # rest length = initial centre distance
    tilt: float = 0.                 # rad
    tilt_azimuth: float = 0.         # rad, direction (in the table plane) gravity pulls towards
    stack: tuple = ()                # (bottom, top) = (m-2, m-1), m = n_paired, when stack is on
    colors: tuple = ()               # per-object rgba
    table_texture: str = "plain"     # plain | checker | grid
    table_rgb: tuple = ((.35, .33, .30), (.30, .28, .26))
    size_classes: tuple = ()         # per object: small | cell | large (horizontal size relative to a 32-px coarse cell)
    cell_pair: bool = False          # objects 0 and 1 are small and start touching
    n_paired: int = 0                # objects shared with the train scene of the same id (0: all); ood_count adds the rest
    attempt: int = 0                 # TT6: acceptance retry this environment was drawn with (retry_entropy); the actions
                                     # (default_segments) are drawn with the same attempt

    @property
    def n(self) -> int:
        return len(self.objects)

    @property
    def m(self) -> int:
        """objects 0..m-1 are those of the train scene of the same trajectory id (all of them outside ood_count)."""
        return self.n_paired or self.n

    def has(self, switch: str) -> bool:
        return switch in self.switches

    def gravity(self) -> np.ndarray:
        s = math.sin(self.tilt)
        return GRAVITY*np.array([s*math.cos(self.tilt_azimuth), s*math.sin(self.tilt_azimuth), -math.cos(self.tilt)])


def allowed_combos(family: str) -> list[tuple]:
    """component-switch combinations of a family: train (and the single-factor OOD families) never contain a held-out
    pair; ood_pair contains at least one held-out pair. Every single switch and every non-held-out pair occurs in train."""
    combos = [tuple(s for s, b in zip(SWITCHES, mask) if b) for mask in itertools.product((0, 1), repeat=len(SWITCHES))]
    held = [c for c in combos if any(a in c and b in c for a, b in HELD_OUT_PAIRS)]
    if family == "ood_pair":
        return held
    if family in FAMILIES:
        return [c for c in combos if c not in held]
    raise ValueError(f"unknown family {family!r}; families: {FAMILIES}")


def _size(shape, cls, r):
    """size of one object from its class and three uniforms r in [0,1): horizontal half extent (box half sides, cylinder
    and sphere radius) from SIZE_CLASSES, height half extent from HEIGHT_CLASSES (sphere: its radius)."""
    lo, hi = SIZE_CLASSES[cls]; hlo, hhi = HEIGHT_CLASSES[cls]
    a, b, h = (lo+(hi-lo)*r[0], lo+(hi-lo)*r[1], hlo+(hhi-hlo)*r[2])
    if shape == "box":
        if cls == "small":
            a, b = a/math.sqrt(2.), b/math.sqrt(2.)       # footprint circle within the class range (Codex TT1 F5)
        return (float(a), float(b), float(h))
    if shape == "cylinder":
        return (float(a), float(h))
    return (float(a),)


def _pair_distance(shape0, size0, shape1, size1, gap) -> float:
    """horizontal centre distance at which two objects resting on the table, sharing their yaw and lined up along their
    common x axis, have a surface gap `gap` (Codex TT1 F6). Half extent along that axis: box size[0], else the radius.
    Two spheres: their centres differ in height. A sphere next to a box or cylinder (vertical sides from the table up):
    the side face if the sphere centre is not above the other's top, else the top edge."""
    e = [s[0] for s in (size0, size1)]
    top = [2*s[2] if sh == "box" else (2*s[1] if sh == "cylinder" else 2*s[0]) for sh, s in ((shape0, size0), (shape1, size1))]
    if shape0 == "sphere" and shape1 == "sphere":
        return math.sqrt((e[0]+e[1]+gap)**2-(e[0]-e[1])**2)
    for i in (0, 1):
        if (shape0, shape1)[i] == "sphere" and (shape0, shape1)[1-i] != "sphere":
            r, ej, tj = e[i], e[1-i], top[1-i]
            if r <= tj:
                return r+ej+gap
            return ej+math.sqrt((r+gap)**2-(r-tj)**2)
    return e[0]+e[1]+gap


def _pusher_clear(p, pos, foot) -> bool:
    return bool(np.all(np.abs(p) <= PUSHER_LAYOUT) and
                all(math.hypot(p[0]-q[0], p[1]-q[1]) > foot[i]+PUSHER_RADIUS+.02 for i, q in enumerate(pos)))


def _heavy_mu(mu_train: float) -> float:
    """ood_mass (TT4): the r = 4 object's mu, the affine image of its training draw on MU_TRAIN in MU_OOD_MASS_HEAVY
    (uniform on MU_TRAIN -> uniform on MU_OOD_MASS_HEAVY; monotone, so the paired train scene's order is kept)."""
    (a, b), (c, d) = MU_TRAIN, MU_OOD_MASS_HEAVY
    return float(c+(mu_train-a)*(d-c)/(b-a))


def sample_env(trajectory_id: int, family: str = "train", attempt: int = 0) -> Env:
    """the environment of one trajectory. Stream 13: switches, n, shapes, sizes, masses, friction, rolling, restitution,
    spring stiffness, tilt. Stream 0: layout and initial velocities. Stream 14: appearance. The draw order inside each
    stream is fixed and does not depend on the family except where the family sets the value (n, mass, mu, combo).
    ood_mass (TT4): one object gets r = 4 and its mu mapped into MU_OOD_MASS_HEAVY (_heavy_mu); everything else is the
    train scene of the same id.
    ood_count (Codex TT1 F1): objects 0..m-1 (m = the train n of this id), their layout, the pusher, the initial
    velocities and the actions are those of the train scene of the same id; the added objects m..3 are drawn from the
    same per-object arrays and placed on stream 15 clear of everything else.
    TT6: attempt = the acceptance retry (retry_entropy; 0 = the first draw). This is the raw draw; the dataset's
    trajectory is dataset_env (the accepted attempt). ood_count / ood_mass / ood_friction share the draws of the train
    scene of the same id and the same attempt. TT7: branch ids (>= BRANCH_ID_BASE) have no draw of their own (dataset_env)."""
    retry_entropy(trajectory_id, 0, attempt)                # validates attempt
    if is_branch_id(trajectory_id):
        raise ValueError(f"{trajectory_id} is a branch id: use dataset_env / dataset_segments")
    combos = allowed_combos(family)
    g = rng(trajectory_id, STREAM_PHYSICS, attempt)
    combo = combos[int(g.integers(len(combos)))]
    n_draw = int(g.integers(N_TRAIN[0], N_TRAIN[1]+1))
    m = max(n_draw, 3) if ("spring" in combo and "stack" in combo) else n_draw
    # spring (0,1) and stack (m-2,m-1) must not be the same pair; m objects are shared with the train scene of this id
    n = N_OOD if family == "ood_count" else m
    shapes = [SHAPES[int(i)] for i in g.integers(len(SHAPES), size=N_OOD)][:n]
    if "stack" in combo:
        shapes[m-2] = "box"                                # the bottom of a stack needs a flat top
    classes = [SIZE_CLASS_NAMES[int(i)] for i in g.integers(len(SIZE_CLASS_NAMES), size=N_OOD)][:n]
    for i in [i for i, c in enumerate(classes) if c == "large"][MAX_LARGE:]:
        classes[i] = "cell"                                # at most MAX_LARGE large objects fit the layout square
    size_r = g.random((N_OOD, 3))
    ratios = np.exp(g.uniform(0., math.log(MASS_RATIO_TRAIN[1]/MASS_RATIO_TRAIN[0]), N_OOD))[:n]*MASS_RATIO_TRAIN[0]
    heavy = int(g.integers(m))
    if family == "ood_mass":
        ratios[heavy] = MASS_RATIO_OOD
    mu_train = g.uniform(*MU_TRAIN, N_OOD)[:n]
    mu_ood = g.uniform(*MU_OOD, N_OOD)[:n]
    mu = mu_ood if family == "ood_friction" else mu_train
    if family == "ood_mass":                           # TT4: the heavy object's mu is the same uniform draw mapped
        mu = mu.copy()                                 # from MU_TRAIN onto MU_OOD_MASS_HEAVY (uniform there too)
        mu[heavy] = _heavy_mu(mu[heavy])
    roll = g.uniform(*ROLL_RANGE, N_OOD)[:n]
    rest = g.uniform(*RESTITUTION_RANGE, N_OOD)[:n]
    spring_k = float(g.uniform(*SPRING_K_RANGE))
    tilt = math.radians(float(g.uniform(*TILT_DEG_RANGE)))
    azimuth = float(g.uniform(0., 2*math.pi))
    cell_pair = bool(g.random() < CELL_PAIR_PROB) and "stack" not in combo
    if cell_pair:
        classes[0] = classes[1] = "small"                  # two small objects start touching (inside one coarse cell)
    if "stack" in combo:
        for i in (m-2, m-1):                               # a stack of large objects leaves the top of the frame
            if classes[i] == "large":
                classes[i] = "cell"
    sizes = [_size(shapes[i], classes[i], size_r[i]) for i in range(n)]

    # layout (stream 0)
    gl = rng(trajectory_id, STREAM_LAYOUT, attempt)
    stack = (m-2, m-1) if "stack" in combo else ()
    foot = [math.hypot(s[0], s[1]) if sh == "box" else s[0] for sh, s in zip(shapes, sizes)]
    hh = [s[2] if sh == "box" else (s[1] if sh == "cylinder" else s[0]) for sh, s in zip(shapes, sizes)]
    # layout spacing: a stack bottom reserves room for its top too (the top may overhang it, by up to STACK_OFFSET*sqrt 2
    # off centre; Codex TT1 F3)
    lay = list(foot)
    if stack:
        lay[stack[0]] = max(foot[stack[0]], foot[stack[1]]+STACK_OFFSET*math.sqrt(2.))
    pos = [None]*n
    yaw = gl.uniform(0., 2*math.pi, N_OOD)[:n]
    pair_dir = gl.uniform(0., 2*math.pi)
    if cell_pair:
        yaw[1] = yaw[0]
    # free objects are placed largest first (a greedy random layout otherwise strands a second large object); object 1
    # of a cell pair moves with object 0 (touching along their common x axis, CELL_PAIR_GAP apart); a stack top sits on
    # its bottom
    free = [i for i in range(m) if not (cell_pair and i == 1) and not (stack and i == stack[1])]
    for i in sorted(free, key=lambda i: -lay[i]):
        for _ in range(LAYOUT_TRIES):
            xy = gl.uniform(-SUPPORT_LAYOUT, SUPPORT_LAYOUT, 2)
            cand = {i: (float(xy[0]), float(xy[1]), hh[i])}
            if cell_pair and i == 0:
                d = _pair_distance(shapes[0], sizes[0], shapes[1], sizes[1], CELL_PAIR_GAP)
                sign = 1. if math.cos(pair_dir) >= 0 else -1.
                cand[1] = (cand[0][0]+sign*d*math.cos(yaw[0]), cand[0][1]+sign*d*math.sin(yaw[0]), hh[1])
            if all(max(abs(c[0]), abs(c[1])) <= SUPPORT_LAYOUT+.05 and
                   all(pos[j] is None or math.hypot(c[0]-pos[j][0], c[1]-pos[j][1]) > lay[k]+lay[j]+.02
                       for j in range(n)) for k, c in cand.items()):
                break
        else:
            raise RuntimeError(f"tabletop layout failed (trajectory {trajectory_id})")
        for k, c in cand.items():
            pos[k] = c
    if stack:
        b, t = stack
        off = gl.uniform(-STACK_OFFSET, STACK_OFFSET, 2)
        pos[t] = (pos[b][0]+off[0], pos[b][1]+off[1], 2*hh[b]+hh[t])
    order = [int(i) for i in gl.permutation(N_OOD) if i < m]   # the pusher starts close to one object (contact-rich
    p = None                                                    # data); next object if no clear spot, then anywhere
    for target in order:
        for _ in range(500):
            ang = gl.uniform(0., 2*math.pi); gap = gl.uniform(*PUSHER_GAP_RANGE)
            r = foot[target]+PUSHER_RADIUS+gap
            q = np.array([pos[target][0]+r*math.cos(ang), pos[target][1]+r*math.sin(ang)])
            if _pusher_clear(q, pos[:m], foot[:m]):
                p = q
                break
        if p is not None:
            break
    else:
        for _ in range(LAYOUT_TRIES):
            q = gl.uniform(-PUSHER_LAYOUT, PUSHER_LAYOUT, 2)
            if _pusher_clear(q, pos[:m], foot[:m]):
                p = q
                break
        else:
            raise RuntimeError(f"tabletop pusher layout failed (trajectory {trajectory_id})")
    moving = gl.random(N_OOD)[:n] < .5
    speed = gl.uniform(.2, 1., N_OOD)[:n]
    heading = gl.uniform(0., 2*math.pi, N_OOD)[:n]
    vel = [(0., 0.) if (not moving[i] or (stack and i in stack) or (cell_pair and i < 2)) else
           (float(speed[i]*math.cos(heading[i])), float(speed[i]*math.sin(heading[i]))) for i in range(n)]
    if n > m:                                              # ood_count: the added objects, clear of objects and pusher
        ge = rng(trajectory_id, STREAM_EXTRA, attempt)
        for i in sorted(range(m, n), key=lambda i: -lay[i]):
            for _ in range(LAYOUT_TRIES):
                xy = ge.uniform(-SUPPORT_LAYOUT, SUPPORT_LAYOUT, 2)
                if (all(pos[j] is None or math.hypot(xy[0]-pos[j][0], xy[1]-pos[j][1]) > lay[i]+lay[j]+.02
                        for j in range(n) if not (stack and j == stack[1])) and
                        math.hypot(xy[0]-p[0], xy[1]-p[1]) > foot[i]+PUSHER_RADIUS+.02):
                    pos[i] = (float(xy[0]), float(xy[1]), hh[i])
                    break
            else:
                raise RuntimeError(f"tabletop layout of the added objects failed (trajectory {trajectory_id})")

    # appearance (stream 14)
    ga = rng(trajectory_id, STREAM_APPEARANCE, attempt)
    hue = ga.uniform(0., 1., N_OOD)[:n]
    sat = ga.uniform(.55, .9, N_OOD)[:n]
    val = ga.uniform(.65, .95, N_OOD)[:n]
    colors = tuple(_hsv(h, s, v)+(1.,) for h, s, v in zip(hue, sat, val))
    texture = ("plain", "checker", "grid")[int(ga.integers(3))]
    tone = ga.uniform(.22, .42); tint = ga.uniform(-.04, .04, 3)
    base = tuple(float(np.clip(tone+t, 0, 1)) for t in tint)
    second = tuple(float(np.clip(c-.06, 0, 1)) for c in base)

    objects = tuple(Obj(shapes[i], tuple(float(x) for x in sizes[i]), float(MASS_UNIT*ratios[i]), float(mu[i]),
                        float(roll[i]), float(rest[i]), tuple(float(x) for x in pos[i]), float(yaw[i]), vel[i])
                    for i in range(n))
    spring = "spring" in combo
    rest_len = math.dist(pos[0], pos[1]) if spring else 0.     # 3-D centre distance (Codex TT1 F2)
    return Env(family, combo, objects, (float(p[0]), float(p[1])),
               spring_k=spring_k if spring else 0., spring_rest=rest_len,
               tilt=tilt if "tilt" in combo else 0., tilt_azimuth=azimuth if "tilt" in combo else 0.,
               stack=stack, colors=colors, table_texture=texture, table_rgb=(base, second),
               size_classes=tuple(classes), cell_pair=cell_pair, n_paired=m if n > m else 0, attempt=attempt)


def _hsv(h, s, v):
    i = int(h*6) % 6; f = h*6-int(h*6)
    p, q, t = v*(1-s), v*(1-f*s), v*(1-(1-f)*s)
    return tuple(float(x) for x in [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i])


# —— contact rules ——
def pair_rules(env: Env) -> list[dict]:
    """every contact pair: geom names, condim, friction (5), restitution. Rules:
    - object i with a support (table, floor, rim): mu_i, rolling roll_i, torsion TORSION_MU, restitution e_i;
    - objects i, j: sqrt(mu_i mu_j), restitution sqrt(e_i e_j), no rolling resistance;
    - pusher with object i: PUSHER_MU, restitution e_i.
    mu = 0 means frictionless (condim 1)."""
    out = []
    supports = ["table", "floor"]+([f"rim{k}" for k in range(4)] if env.has("rim") else [])
    for i, o in enumerate(env.objects):
        for s in supports:
            roll = 0. if s.startswith("rim") else o.roll
            out.append(dict(geom1=s, geom2=f"obj{i}", mu=o.mu, torsion=TORSION_MU if roll else 0., roll=roll,
                            restitution=o.restitution))
    for i, j in itertools.combinations(range(env.n), 2):
        a, b = env.objects[i], env.objects[j]
        out.append(dict(geom1=f"obj{i}", geom2=f"obj{j}", mu=math.sqrt(a.mu*b.mu), torsion=0., roll=0.,
                        restitution=math.sqrt(a.restitution*b.restitution)))
    for i, o in enumerate(env.objects):
        out.append(dict(geom1="pusher", geom2=f"obj{i}", mu=PUSHER_MU, torsion=0., roll=0., restitution=o.restitution))
    for p in out:
        p["condim"] = 1 if p["mu"] == 0 else (6 if p["roll"] > 0 else 3)
        p["dampratio"] = dampratio_for(p["restitution"])
    return out


# —— MJCF ——
def _f(*xs):
    return " ".join(f"{float(x):.9g}" for x in xs)


def _quat_yaw(yaw):
    return (math.cos(yaw/2), 0., 0., math.sin(yaw/2))


def mjcf(env: Env) -> str:
    el = math.radians(CAMERA_ELEVATION_DEG)
    cam_pos = (0., -CAMERA_DISTANCE*math.cos(el), CAMERA_DISTANCE*math.sin(el))
    tex = {"plain": f'<texture name="tabletex" type="2d" builtin="flat" width="64" height="64" rgb1="{_f(*env.table_rgb[0])}" rgb2="{_f(*env.table_rgb[0])}"/>',
           "checker": f'<texture name="tabletex" type="2d" builtin="checker" width="64" height="64" rgb1="{_f(*env.table_rgb[0])}" rgb2="{_f(*env.table_rgb[1])}"/>',
           "grid": f'<texture name="tabletex" type="2d" builtin="checker" mark="edge" markrgb="{_f(*env.table_rgb[1])}" width="64" height="64" rgb1="{_f(*env.table_rgb[0])}" rgb2="{_f(*env.table_rgb[0])}"/>'}[env.table_texture]
    L = [f'<mujoco model="{SYSTEM}">',
         '<compiler angle="radian" autolimits="true"/>',
         '<statistic extent="1" center="0 0 0"/>',
         f'<option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10" gravity="{_f(*env.gravity())}"/>',
         f'<visual><global offwidth="{SIZE}" offheight="{SIZE}"/><quality shadowsize="0"/>'
         '<headlight ambient=".35 .35 .35" diffuse=".45 .45 .45" specular=".05 .05 .05"/></visual>',
         '<asset>', tex,
         '<material name="tablemat" texture="tabletex" texrepeat="5 5" texuniform="false" specular=".05" reflectance="0"/>',
         '</asset>',
         '<worldbody>',
         '<light name="sun" directional="true" pos="0 0 3" dir=".3 .4 -1" diffuse=".5 .5 .5" castshadow="false"/>',
         f'<camera name="main" pos="{_f(*cam_pos)}" xyaxes="1 0 0 0 {_f(math.sin(el), math.cos(el))}" fovy="{CAMERA_FOVY}"/>',
         f'<geom name="floor" type="plane" pos="0 0 {FLOOR_Z}" size="4 4 .1" rgba="{_f(*FLOOR_RGBA)}" contype="0" conaffinity="0"/>',
         f'<geom name="table" type="box" pos="0 0 {-TABLE_THICK/2}" size="{_f(TABLE_HALF, TABLE_HALF, TABLE_THICK/2)}" material="tablemat" contype="0" conaffinity="0"/>']
    if env.has("rim"):
        c = TABLE_HALF-RIM_THICK/2
        for k, (x, y, sx, sy) in enumerate([(c, 0, RIM_THICK/2, TABLE_HALF), (-c, 0, RIM_THICK/2, TABLE_HALF),
                                            (0, c, TABLE_HALF, RIM_THICK/2), (0, -c, TABLE_HALF, RIM_THICK/2)]):
            L.append(f'<geom name="rim{k}" type="box" pos="{_f(x, y, RIM_HEIGHT/2)}" size="{_f(sx, sy, RIM_HEIGHT/2)}" '
                     f'rgba="{_f(*RIM_RGBA)}" contype="0" conaffinity="0"/>')
    L += [f'<body name="pusher" pos="0 0 {PUSHER_GAP+PUSHER_HALF_HEIGHT}" gravcomp="1">',
          f'<joint name="px" type="slide" axis="1 0 0" range="{_f(-PUSHER_RANGE, PUSHER_RANGE)}" damping="0"/>',
          f'<joint name="py" type="slide" axis="0 1 0" range="{_f(-PUSHER_RANGE, PUSHER_RANGE)}" damping="0"/>',
          f'<geom name="pusher" type="cylinder" size="{_f(PUSHER_RADIUS, PUSHER_HALF_HEIGHT)}" mass="{PUSHER_MASS}" '
          f'rgba="{_f(*PUSHER_RGBA)}" contype="0" conaffinity="0"/>',
          '</body>']
    for i, o in enumerate(env.objects):
        rgba = env.colors[i] if env.colors else (.8, .3, .3, 1.)
        L += [f'<body name="obj{i}" pos="{_f(*o.pos)}" quat="{_f(*_quat_yaw(o.yaw))}">',
              f'<freejoint name="obj{i}"/>',
              f'<geom name="obj{i}" type="{o.shape}" size="{_f(*o.size)}" mass="{o.mass!r}" rgba="{_f(*rgba)}" '
              'contype="0" conaffinity="0"/>',
              f'<site name="site{i}" size=".002" rgba="0 0 0 0"/>',
              '</body>']
    L.append('</worldbody>')
    if env.has("spring"):
        L += ['<tendon>',
              f'<spatial name="spring" stiffness="{env.spring_k!r}" damping="{SPRING_DAMPING}" '
              f'springlength="{env.spring_rest!r}" width=".004" rgba="{_f(*SPRING_RGBA)}">',
              '<site site="site0"/><site site="site1"/>', '</spatial>', '</tendon>']
    L.append('<contact>')
    for p in pair_rules(env):
        L.append(f'<pair geom1="{p["geom1"]}" geom2="{p["geom2"]}" condim="{p["condim"]}" '
                 f'friction="{_f(p["mu"], p["mu"], p["torsion"], p["roll"], p["roll"])}" '
                 f'solref="{_f(*solref(p["dampratio"]))}"/>')
    L.append('</contact>')
    L += ['<actuator>',
          f'<velocity name="vx" joint="px" kv="{PUSHER_KV}" forcerange="{_f(-PUSHER_FORCE, PUSHER_FORCE)}"/>',
          f'<velocity name="vy" joint="py" kv="{PUSHER_KV}" forcerange="{_f(-PUSHER_FORCE, PUSHER_FORCE)}"/>',
          '</actuator>', '</mujoco>']
    return "\n".join(L)


class Scene:
    """compiled model + index maps for one environment."""

    def __init__(self, env: Env):
        import mujoco
        self.mj = mujoco
        self.env = env
        self.model = mujoco.MjModel.from_xml_string(mjcf(env))
        m = self.model
        self.body = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj{i}") for i in range(env.n)])
        self.qadr = np.array([m.jnt_qposadr[m.body_jntadr[b]] for b in self.body])
        self.vadr = np.array([m.jnt_dofadr[m.body_jntadr[b]] for b in self.body])
        self.pusher_q = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ("px", "py")])
        self.pusher_v = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ("px", "py")])
        n = env.n
        ent = np.full(m.ngeom, -1, dtype=np.int64)
        for i in range(n):
            ent[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obj{i}")] = i
        for k, name in enumerate(ENTITY_EXTRA):
            names = [f"rim{r}" for r in range(4)] if name == "rim" else [name]
            for nm in names:
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
                if gid >= 0:
                    ent[gid] = n+k
        self.entity = ent
        self.mass = m.body_mass[self.body].copy()
        self.inertia = m.body_inertia[self.body].copy()           # principal moments, body frame
        if not (np.allclose(m.body_ipos[self.body], 0) and np.allclose(m.body_iquat[self.body], [1, 0, 0, 0])):
            raise AssertionError("object inertia frame must coincide with the body frame")
        self.spring = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, "spring")
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size = mujoco.mj_stateSize(m, self.state_spec)

    def data(self):
        return self.mj.MjData(self.model)

    def get_state(self, d) -> np.ndarray:
        s = np.empty(self.state_size)
        self.mj.mj_getState(self.model, d, s, self.state_spec)
        return s

    def set_state(self, d, s) -> None:
        s = np.asarray(s, dtype=np.float64)
        if s.shape != (self.state_size,):
            raise ValueError(f"state must have shape ({self.state_size},)")
        self.mj.mj_setState(self.model, d, s, self.state_spec)
        self.mj.mj_forward(self.model, d)


def _check_sane(scene: Scene, d, t_expected: float, where: str):
    """a bad step makes MuJoCo reset the data (mj_resetData) and count a warning, leaving a finite but discontinuous
    state; a finite qpos alone does not catch it (Codex TT1 F7). Fail on any bad-state warning, a non-finite state or a
    clock that is not where the step count puts it."""
    mj = scene.mj
    bad = [w for w in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC")
           if d.warning[int(getattr(mj.mjtWarning, w))].number > 0]
    if bad or not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()) or abs(d.time-t_expected) > DT/2:
        raise FloatingPointError(f"tabletop simulation became invalid {where} (warnings {bad}, time {d.time:.6f} != "
                                 f"{t_expected:.6f})")


def initial_state(scene: Scene) -> np.ndarray:
    """full integration state at t = -1: objects placed, pusher at its start, settle SETTLE_SECONDS under vertical gravity
    with the pusher held, then velocities zeroed, tilted gravity restored and the initial planar velocities set; the clock
    is set to t = -PERIOD (so tick k spans [k*PERIOD, (k+1)*PERIOD))."""
    mj, m, env = scene.mj, scene.model, scene.env
    d = scene.data()
    d.qpos[scene.pusher_q] = env.pusher
    g_tilted = m.opt.gravity.copy()
    m.opt.gravity[:] = (0., 0., -GRAVITY)
    settle = int(round(SETTLE_SECONDS/DT))
    try:
        for _ in range(settle):
            d.ctrl[:] = 0.
            mj.mj_step(m, d)
        _check_sane(scene, d, settle*DT, "while settling")
    finally:
        m.opt.gravity[:] = g_tilted          # Codex TT3 #5: restore the (tilted) gravity even when settling fails
    d.qvel[:] = 0.
    d.qacc_warmstart[:] = 0.
    d.act[:] = 0.
    d.ctrl[:] = 0.
    for i, o in enumerate(env.objects):
        d.qvel[scene.vadr[i]:scene.vadr[i]+2] = o.vel
    d.time = -PERIOD
    mj.mj_forward(m, d)
    return scene.get_state(d)


def _frame_record(scene: Scene, d) -> dict:
    """ground truth at one instant (one frame)."""
    n = scene.env.n
    pos = d.xpos[scene.body].copy()
    quat = d.xquat[scene.body].copy()
    lin = np.stack([d.qvel[a:a+3] for a in scene.vadr])
    ang_local = np.stack([d.qvel[a+3:a+6] for a in scene.vadr])
    R = d.xmat[scene.body].reshape(n, 3, 3)
    ang = np.einsum("nij,nj->ni", R, ang_local)
    g = scene.model.opt.gravity
    ke_t = .5*scene.mass*np.sum(lin**2, axis=1)
    ke_r = .5*np.sum(scene.inertia*ang_local**2, axis=1)
    pe = -scene.mass*(pos@g)
    pe_s = 0.
    if scene.spring >= 0:
        stretch = d.ten_length[scene.spring]-scene.env.spring_rest
        pe_s = .5*scene.env.spring_k*stretch**2
    return dict(obj_pos=pos, obj_quat=quat, obj_vel=lin, obj_angvel=ang, ke_trans=ke_t, ke_rot=ke_r, pe_grav=pe,
                pe_spring=pe_s, pusher_pos=d.qpos[scene.pusher_q].copy(), pusher_vel=d.qvel[scene.pusher_v].copy(),
                time=d.time)


def _active_pairs(scene, d) -> set:
    """entity pairs (a < b) with a nonzero contact force in the current forward pass."""
    out = set(); f6 = np.zeros(6)
    for c in range(d.ncon):
        con = d.contact[c]
        scene.mj.mj_contactForce(scene.model, d, c, f6)
        if f6[0] != 0:
            a, b = scene.entity[con.geom1], scene.entity[con.geom2]
            out.add((min(a, b), max(a, b)))
    return out


def _point_velocity(scene, d, body_index, point, qvel):
    """velocity of a material point of object body_index (world frame) for generalized velocity qvel."""
    a = scene.vadr[body_index]
    R = d.xmat[scene.body[body_index]].reshape(3, 3)
    w = R@qvel[a+3:a+6]
    return qvel[a:a+3]+np.cross(w, point-d.xpos[scene.body[body_index]])


def advance(scene: Scene, state, u, start: int = 0, ticks: int | None = None, *, record: bool = True):
    """from the full state at the start of tick `start` (start = -1 is the zero-action pre-run tick, u ignored for it),
    step `ticks` ticks with ctrl = SPEED * u[tick]. Returns (states [ticks+1, S], records) where records holds per-frame
    ground truth (ticks+1 frames) and per-tick contact impulses, pusher work, spring impulses and contact onsets."""
    mj, m, env = scene.mj, scene.model, scene.env
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != 2 or not np.isfinite(u).all():
        raise ValueError("u must be finite [T,2]")
    T = len(u)
    ticks = T-start if ticks is None else ticks
    if type(start) is not int or type(ticks) is not int or not (-1 <= start and 0 <= ticks and start+ticks <= T):
        raise ValueError(f"need integers -1 <= start <= start+ticks <= {T}")
    d = scene.data()
    scene.set_state(d, state)
    n = env.n; E = n+len(ENTITY_EXTRA)
    states = [scene.get_state(d)]
    t0 = d.time
    scratch = scene.data()                          # frame records are read from a fresh forward pass of the state:
    frames = [_frame_record(scene, d)] if record else []    # after mj_step, xpos etc. still belong to the step start
    impulse = np.zeros((ticks, E, E, 3))            # impulse[k, a, b] = impulse on entity a from entity b during tick
    work = np.zeros((ticks, n))                     # work done by the pusher on each object during tick
    spring_imp = np.zeros((ticks, n, 3))
    onsets = []                                     # (tick, substep, a, b), a < b, contact pair begins
    last_seen = {p: -1 for p in _active_pairs(scene, d)}   # pairs already touching at the start are not onsets
    f6 = np.zeros(6)
    for k in range(ticks):
        tick = start+k
        cmd = np.zeros(2) if tick < 0 else SPEED*u[tick]
        for sub in range(SUBSTEPS):
            d.ctrl[:] = cmd
            if record:
                v_before = d.qvel.copy()
            mj.mj_step(m, d)
            if not record:
                continue
            # after mj_step, contacts, forces, xpos and tendon lengths belong to the forward pass at the start of the
            # step; qvel is the end-of-step velocity. Work uses the mid-step velocity.
            v_mid = .5*(v_before+d.qvel)
            pairs = set()
            for c in range(d.ncon):
                con = d.contact[c]
                a, b = scene.entity[con.geom1], scene.entity[con.geom2]
                mj.mj_contactForce(m, d, c, f6)
                fw = con.frame.reshape(3, 3).T@f6[:3]          # force on geom2, world frame
                if not np.any(fw):
                    continue
                impulse[k, b, a] += fw*DT
                impulse[k, a, b] -= fw*DT
                pairs.add((min(a, b), max(a, b)))
                if a == n and b < n:                          # pusher (geom1) acting on object b
                    work[k, b] += fw@_point_velocity(scene, d, b, con.pos, v_mid)*DT
                elif b == n and a < n:
                    work[k, a] += -fw@_point_velocity(scene, d, a, con.pos, v_mid)*DT
            step = k*SUBSTEPS+sub
            for p in sorted(pairs):
                if step-last_seen.get(p, -10**9) > DEBOUNCE:
                    onsets.append((tick, sub, p[0], p[1]))
                last_seen[p] = step
            if scene.spring >= 0:
                tf = -env.spring_k*(d.ten_length[scene.spring]-env.spring_rest)-SPRING_DAMPING*d.ten_velocity[scene.spring]
                p0, p1 = d.xpos[scene.body[0]], d.xpos[scene.body[1]]
                e = (p1-p0)/max(np.linalg.norm(p1-p0), 1e-12)
                spring_imp[k, 0] += -tf*e*DT                 # tension (tf < 0) pulls 0 towards 1
                spring_imp[k, 1] += tf*e*DT
        _check_sane(scene, d, t0+(k+1)*SUBSTEPS*DT, f"at tick {tick}")
        states.append(scene.get_state(d))
        if record:
            scene.set_state(scratch, states[-1])
            frames.append(_frame_record(scene, scratch))
    rec = None
    if record:
        rec = {key: np.stack([np.asarray(f[key]) for f in frames]) for key in frames[0]}
        rec.update(impulse=impulse, pusher_work=work, spring_impulse=spring_imp,
                   contact_onsets=np.array(onsets, dtype=np.int64).reshape(-1, 4))
    return np.stack(states), rec


def _at_least(value: np.ndarray, norm_min: float) -> np.ndarray:
    """TT5: a non-zero command scaled up (direction kept) to Euclidean norm norm_min if it is smaller; norm_min <= 0.3 <
    0.5, so the per-axis bound [-0.5, 0.5] still holds. An exactly zero command (measure zero) is left as it is."""
    norm = float(np.linalg.norm(value))
    return value*(norm_min/norm) if 0. < norm < norm_min else value


def default_segments(trajectory_id: int, env: Env) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """the commanded actions as segments (starts int64 [S], ends int64 [S], values float64 [S,2]), half-open tick
    intervals covering [0, 32), on this scene's stream 1. Segments as in simulation.sample_controls (lengths {1,4,8},
    the last one cut at tick 32; 20% zero segments); a non-zero segment is with probability SEEK_PROB an open-loop
    "seek" segment, otherwise uniform in [-0.5,0.5]^2. A seek segment aims the pusher, from its open-loop position
    (initial position + SPEED * integrated commands, clipped to the pusher range), at a random object's *initial*
    position pushed through by PUSH_THROUGH, at the speed that reaches it at the segment end, clipped to [-0.5,0.5] per
    axis. Open loop: no simulated state is read, so the actions are a fixed input as in every other scene.
    TT5: every non-zero segment (seek or random) of length L ticks has |u| >= MIN_COMMAND_TICKS / L (_at_least), so the
    pusher itself moves visibly; the open-loop position uses the scaled command.
    TT2: this is the registered scene's commanded control (systems.commanded_controls wraps it in a TrajectoryControls);
    the segments are kept so the cache records the same piecewise-constant control as every other scene."""
    g = rng(trajectory_id, STREAM_ACTIONS, env.attempt)
    return _draw_segments(g, env, 0, np.array(env.pusher, dtype=np.float64))


def _draw_segments(g: np.random.Generator, env: Env, tick: int, p: np.ndarray):
    """the segment loop of default_segments from tick `tick` to TICKS, with the open-loop pusher position p at `tick`
    (TT7: also the suffix of a paired branch, branch_segments). Draw order per segment: length, zero, seek, object j,
    random value (five draws, whatever is used), so default_segments is bit-identical to TT5/TT6."""
    starts, ends, values = [], [], []
    p = np.array(p, dtype=np.float64)
    targets = np.array([o.pos[:2] for o in env.objects])
    while tick < TICKS:
        length = int(g.choice([1, 4, 8]))
        zero = g.random() < .2
        seek = g.random() < SEEK_PROB
        j = int(g.integers(env.m))                   # ood_count: the actions of the paired train scene
        rand = g.uniform(-.5, .5, 2)
        end = min(tick+length, TICKS)
        if zero:
            value = np.zeros(2)
        elif seek:
            d = targets[j]-p
            goal = targets[j]+PUSH_THROUGH*d/max(np.linalg.norm(d), 1e-9)
            value = np.clip((goal-p)/(SPEED*(end-tick)*PERIOD), -.5, .5)
        else:
            value = rand
        if not zero:
            value = _at_least(value, MIN_COMMAND_TICKS/(end-tick))
        starts.append(tick); ends.append(end); values.append(value)
        p = np.clip(p+SPEED*value*(end-tick)*PERIOD, -PUSHER_RANGE, PUSHER_RANGE)
        tick = end
    return (np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64),
            np.array(values, dtype=np.float64).reshape(-1, 2))


def open_loop_pusher(env: Env, segments, tick: int) -> np.ndarray:
    """TT7: the open-loop pusher position default_segments carries at the start of `tick` (a segment boundary): initial
    position + SPEED * integrated commands, clipped to the pusher range after every segment (no simulated state)."""
    p = np.array(env.pusher, dtype=np.float64)
    for a, b, value in zip(*segments):
        if a >= tick:
            break
        p = np.clip(p+SPEED*np.asarray(value)*(b-a)*PERIOD, -PUSHER_RANGE, PUSHER_RANGE)
    return p


def default_actions(trajectory_id: int, env: Env) -> np.ndarray:
    """executed actions [32,2] for the standalone generator: default_segments expanded per tick (the registered scene
    gets the same array from systems.applied_ticks)."""
    u = np.zeros((TICKS, 2))
    for a, b, value in zip(*default_segments(trajectory_id, env)):
        u[a:b] = value
    return u


def trajectory(env: Env, u, *, scene: Scene | None = None):
    """t = -1 state, zero-action pre-run, then ticks 0..T-1. -> (scene, states [T+2, S], records over T+2 frames)."""
    scene = Scene(env) if scene is None else scene
    s0 = initial_state(scene)
    states, rec = advance(scene, s0, np.asarray(u, dtype=np.float64), start=-1)
    return scene, states, rec


def hidden(rec: dict) -> np.ndarray:
    """per-frame hidden state [F, 13n+4]: per object (pos 3, quat 4, linear velocity 3, angular velocity 3, world frame),
    then pusher (pos 2, velocity 2)."""
    F, n = rec["obj_pos"].shape[:2]
    per = np.concatenate([rec["obj_pos"], rec["obj_quat"], rec["obj_vel"], rec["obj_angvel"]], axis=2).reshape(F, 13*n)
    return np.concatenate([per, rec["pusher_pos"], rec["pusher_vel"]], axis=1)


HIDDEN_DIM = 13*N_OOD+4              # TT2: dataset hidden state, N_OOD object slots + pusher (fixed width for any n)


def padded_hidden(rec: dict) -> np.ndarray:
    """TT2: per-frame hidden state with a fixed width [F, HIDDEN_DIM] = [F, 56]: N_OOD = 4 object slots of 13 (pos 3,
    quat 4, linear velocity 3, angular velocity 3, world frame; objects 0..n-1 in order, the empty slots NaN), then the
    pusher (pos 2, velocity 2) in the last 4 columns. hidden(rec) is the unpadded [F, 13n+4]; n = number of slots whose
    first column is finite. The width is fixed because a dataset mixes n = 2 and 3 (ood_count: 4)."""
    h = hidden(rec)
    F, n = rec["obj_pos"].shape[:2]
    if n > N_OOD:
        raise ValueError(f"{n} objects do not fit the {N_OOD} hidden-state slots")
    out = np.full((F, HIDDEN_DIM), np.nan)
    out[:, :13*n] = h[:, :13*n]
    out[:, 13*N_OOD:] = h[:, 13*n:]
    return out


# —— TT3: continuation, state decoding and the exam's readout target (audit 2026-12-16 E9, D9) ——
STATE_BASE = 23                      # integration-state size = STATE_BASE + STATE_PER_OBJECT * n (tested for every family)
STATE_PER_OBJECT = 31
ON_TABLE_Z = 0.                      # an object is on the table while its centre is above the table top (z > 0)


def start_state(scene: Scene) -> np.ndarray:
    """integration state at tick 0: initial_state (t = -1) and the zero-action pre-run tick, exactly as trajectory()
    reaches tick 0 (the pre-run ignores u, so a zero array is passed)."""
    return advance(scene, initial_state(scene), np.zeros((TICKS, 2)), start=-1, ticks=1, record=False)[0][1]


def n_objects(state_size: int) -> int:
    """number of objects of an integration state of this size (mjSTATE_INTEGRATION, see STATE_BASE)."""
    n, r = divmod(int(state_size)-STATE_BASE, STATE_PER_OBJECT)
    if r or not 1 <= n <= N_OOD:
        raise ValueError(f"{state_size} is not the integration-state size of a tabletop scene")
    return n


def hidden_from_states(states) -> np.ndarray:
    """integration states [F, S] -> padded hidden state [F, HIDDEN_DIM], the same layout as padded_hidden(rec) and the
    same numbers as the forward pass in _frame_record: position = qpos, quaternion and rotation from the normalized qpos
    quaternion (mju_normalize4, mju_quat2Mat as in mj_kinematics), world angular velocity = R @ body-frame qvel.
    Layout of mjSTATE_INTEGRATION: time, qpos [nq = 2+7n: pusher x, y, then per object pos 3, quat 4], qvel [nv = 2+6n:
    pusher, then per object linear 3, angular (body frame) 3], ... (Scene.qadr / vadr, tested)."""
    import mujoco
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError("states must be [F, S]")
    n = n_objects(states.shape[1])
    nq = 2+7*n
    out = np.full((len(states), HIDDEN_DIM), np.nan)
    q4 = np.empty(4); R = np.empty((n, 9))
    for f, s in enumerate(states):
        qpos, qvel = s[1:1+nq], s[1+nq:1+nq+2+6*n]
        for i in range(n):
            q4[:] = qpos[5+7*i:9+7*i]
            mujoco.mju_normalize4(q4)
            mujoco.mju_quat2Mat(R[i], q4)
            out[f, 13*i:13*i+3] = qpos[2+7*i:5+7*i]
            out[f, 13*i+3:13*i+7] = q4
            out[f, 13*i+7:13*i+10] = qvel[2+6*i:5+6*i]
        ang_local = np.stack([qvel[5+6*i:8+6*i] for i in range(n)])
        ang = np.einsum("nij,nj->ni", R.reshape(n, 3, 3), ang_local)     # the same expression as _frame_record
        for i in range(n):
            out[f, 13*i+10:13*i+13] = ang[i]
        out[f, 13*N_OOD:13*N_OOD+2] = qpos[:2]
        out[f, 13*N_OOD+2:] = qvel[:2]
    return out


def planar_target(hidden_states):
    """the exam's readout target (audit E9): per object slot the planar state (x, y, vx, vy), world frame, metres and
    m/s -> (target [F, N_OOD, 4], mask [F, N_OOD] bool). mask is False for empty slots (NaN) and for objects that are
    off the table (centre at or below the table top, z <= ON_TABLE_Z, audit D9); the target of a masked slot is NaN.
    Height, orientation and angular velocity are not part of the target."""
    h = np.asarray(hidden_states, dtype=np.float64)
    if h.ndim != 2 or h.shape[1] != HIDDEN_DIM:
        raise ValueError(f"hidden states must be [F, {HIDDEN_DIM}]")
    slots = h[:, :13*N_OOD].reshape(len(h), N_OOD, 13)
    z = slots[:, :, 2]
    mask = np.isfinite(z) & (z > ON_TABLE_Z)
    target = np.concatenate([slots[:, :, 0:2], slots[:, :, 7:9]], axis=2)
    target[~mask] = np.nan
    return target, mask


def paired_mask(hidden_a, hidden_b, m: int) -> np.ndarray:
    """audit D9: frames x slots where object k < m is on the table in both of two paired trajectories (e.g. ood_friction
    and train of the same id, whose objects 0..m-1 correspond) -> bool [F, N_OOD]; slots >= m are False. Comparisons
    between paired families use this mask, so an object that falls off in either one does not count."""
    if not 0 < m <= N_OOD:
        raise ValueError(f"m must be in 1..{N_OOD}")
    mask = planar_target(hidden_a)[1] & planar_target(hidden_b)[1]
    mask[:, m:] = False
    return mask


def with_planar(scene: Scene, state, planar, pusher=None) -> np.ndarray:
    """start reconstruction for the exam (audit E9): a copy of the integration state `state` whose objects get the planar
    position and velocity `planar` [n, 4] = (x, y, vx, vy); height, orientation, vertical and angular velocity stay
    those of `state` (the truth), and so do the pusher unless `pusher` = (x, y, vx, vy) is given. The parameters are the
    scene's own (true) ones. Rows of planar that are NaN keep the true values (objects the readout does not cover, e.g.
    off the table). A reconstructed state may interpenetrate; advance then either resolves the overlap or raises
    FloatingPointError (_check_sane)."""
    s = np.array(state, dtype=np.float64)
    n = scene.env.n
    if n_objects(len(s)) != n:
        raise ValueError("state does not belong to this scene")
    planar = np.asarray(planar, dtype=np.float64)
    if planar.shape != (n, 4):
        raise ValueError(f"planar must be [{n}, 4]")
    nq = scene.model.nq
    for i in range(n):
        if np.isnan(planar[i]).all():
            continue
        if not np.isfinite(planar[i]).all():
            raise ValueError("a planar row must be all finite or all NaN")
        s[1+scene.qadr[i]:1+scene.qadr[i]+2] = planar[i, :2]
        s[1+nq+scene.vadr[i]:1+nq+scene.vadr[i]+2] = planar[i, 2:]
    if pusher is not None:
        pusher = np.asarray(pusher, dtype=np.float64)
        if pusher.shape != (4,) or not np.isfinite(pusher).all():
            raise ValueError("pusher must be 4 finite numbers")
        s[1+scene.pusher_q] = pusher[:2]
        s[1+nq+scene.pusher_v] = pusher[2:]
    return s


# —— TT6: post-generation acceptance (Jerry 2026-12-17 16:03 UTC; V14-core learnability.AcceptRule) ——
# After simulation every non-zero action segment whose window (segment start .. segment end + ACCEPT_AFTER ticks) lies
# inside the clip is judged on the pusher itself: the trajectory with that segment zeroed (all other actions as commanded)
# is continued from the start of the segment, and the largest planar pusher distance between the two over the window must
# reach ACCEPT_K x ACCEPT_SIGMA_PX in image pixels (pusher_pixels). One failing segment rejects the whole trajectory, which is drawn
# again from retry_entropy(..., attempt + 1) on every stream (layout, actions, physics, appearance), never by swapping the
# segment: the actions stay open loop. A pusher held up by an object or the range limit fails like any other segment
# (Jerry 16:03 UTC: blocked segments reject too); the reason is only recorded. Segments cut by the clip end are counted,
# never rejected (Jerry 15:22 UTC). Constants mirror physlaw.learnability (SIGMA_PX, SEG_K, AFTER, AcceptRule) and the
# visibility audit's sandbox readout (the pusher), measured by the camera projection (TT6-fix1; the audits used 220 px/m).
ACCEPT_SIGMA_PX = 1.21               # learnability.SIGMA_PX (coordinator 2026-12-17 15:36 UTC)
ACCEPT_K = 3.                        # learnability.SEG_K: the line is 3 sigma = 3.63 px
ACCEPT_AFTER = 16                    # learnability.AFTER: ticks after the segment end inside its window
ACCEPT_READOUT = "camera"            # TT6-fix1 (Codex TT6 P1, Jerry 2026-12-17): the pusher centre projected by the camera
                                     # "main" onto the 256 x 256 image (pusher_pixels); sigma is an image-pixel error, and
                                     # the fixed 220 px/m of the earlier audits is off by a factor 0.69-1.30 across the table
ACCEPT_MAX_REJECT = .01              # learnability.AcceptRule.max_reject: a reject share above 1 % raises the alarm
ACCEPT_MAX_ATTEMPTS = 50             # learnability.AcceptRule.max_attempts: more retries for one trajectory raise


def accept_line_px() -> float:
    return ACCEPT_K*ACCEPT_SIGMA_PX


def pusher_pixels(scene: Scene, xy) -> np.ndarray:
    """TT6-fix1: image coordinates (px, 256 x 256 frame of the camera "main", x right, y down) of the pusher centre at
    planar positions xy [..., 2] (the pusher body sits at z = PUSHER_GAP + PUSHER_HALF_HEIGHT; the camera is fixed in the
    world). Pinhole model of MuJoCo's renderer: focal length SIZE / (2 tan(fovy / 2)), principal point at the centre."""
    cached = getattr(scene, "_pusher_camera", None)
    if cached is None:
        m = scene.model
        cam = scene.mj.mj_name2id(m, scene.mj.mjtObj.mjOBJ_CAMERA, "main")
        d = scene.data()
        scene.mj.mj_forward(m, d)                          # cam_xpos / cam_xmat are set by mj_camlight
        cached = scene._pusher_camera = (d.cam_xpos[cam].copy(), d.cam_xmat[cam].reshape(3, 3).copy(),
                                         .5*SIZE/math.tan(math.radians(float(m.cam_fovy[cam]))/2))
    pos, R, f = cached
    xy = np.asarray(xy, dtype=np.float64)
    X = np.concatenate([xy, np.full(xy.shape[:-1]+(1,), PUSHER_GAP+PUSHER_HALF_HEIGHT)], axis=-1)
    c = (X-pos)@R                                         # camera frame: x right, y up, looking along -z
    return np.stack([SIZE/2+f*c[..., 0]/-c[..., 2], SIZE/2-f*c[..., 1]/-c[..., 2]], axis=-1)


def segment_visibility(env: Env, segments, *, scene: Scene | None = None) -> dict:
    """TT6: per non-zero action segment, the pusher's visibility (see the block comment above). segments: (starts, ends,
    values) as default_segments; the executed actions are their per-tick expansion (default_actions).
    -> {"segments": list of dict(start, end, length, amp, peak_px, full, passed, travel_px, commanded_m, at_range),
        "failing": the full-window segments below the line, "n_full", "n_cut", "n_cut_fail"}.
    Frame bookkeeping (as advance / trajectory): states[f] is the state at the start of tick f-1, so the window's ticks
    start .. min(end+ACCEPT_AFTER, 32)-1 end at states[start+2 .. min(end+ACCEPT_AFTER, 32)+1]; the counterfactual is
    continued from states[start+1] (the start of tick `start`) with that segment zeroed, which equals a full rerun (the
    zeroed ticks come after it; tested)."""
    starts, ends, values = (np.asarray(x) for x in segments)
    u = np.zeros((TICKS, 2))
    for a, b, v in zip(starts, ends, values):
        u[a:b] = v
    scene = Scene(env) if scene is None else scene
    states = advance(scene, initial_state(scene), u, start=-1, record=False)[0]        # [34, S]
    P = states[:, 1:3]                                    # integration state: time, then qpos (pusher x, y first)
    line = accept_line_px()
    rows = []
    for a, b, v in zip(starts.tolist(), ends.tolist(), values):
        if not np.any(v):
            continue
        hi = min(b+ACCEPT_AFTER, TICKS)
        u2 = u.copy(); u2[a:b] = 0.
        cf = advance(scene, states[a+1], u2, start=a, ticks=hi-a, record=False)[0]      # starts of ticks a .. hi
        peak = float(np.linalg.norm(pusher_pixels(scene, P[a+2:hi+2])-pusher_pixels(scene, cf[1:, 1:3]), axis=1).max())
        full = bool(b+ACCEPT_AFTER <= TICKS)
        rows.append(dict(start=int(a), end=int(b), length=int(b-a), amp=float(np.linalg.norm(v)), peak_px=peak,
                         full=full, passed=bool(peak >= line),
                         travel_px=float(np.linalg.norm(pusher_pixels(scene, P[b+1])-pusher_pixels(scene, P[a+1]))),
                         commanded_m=float(SPEED*np.linalg.norm(v)*(b-a)*PERIOD),
                         at_range=bool(np.abs(P[a+1:b+2]).max() >= PUSHER_RANGE-1e-3)))
    failing = [r for r in rows if r["full"] and not r["passed"]]
    return {"segments": rows, "failing": failing, "n_full": sum(r["full"] for r in rows),
            "n_cut": sum(not r["full"] for r in rows), "n_cut_fail": sum(not r["full"] and not r["passed"] for r in rows)}


def failure_reason(env: Env, u, seg: dict) -> str:
    """TT6, reporting only (every failing segment rejects): "range" if the pusher reached its slide limit during the
    segment, "blocked" if it touched an object during the segment (pusher-object contact impulse), otherwise "weak"."""
    if seg["at_range"]:
        return "range"
    _, _, rec = trajectory(env, u)
    n = env.n
    imp = np.linalg.norm(rec["impulse"][seg["start"]+1:seg["end"]+1, :n, n, :], axis=2)   # impulse row k <-> tick k-1
    return "blocked" if imp.size and imp.max() > 0 else "weak"


def accept(trajectory_id: int, family: str = "train", *, reasons: bool = True) -> dict:
    """TT6: the accepted attempt of one trajectory: attempts 0, 1, ... are drawn (sample_env + default_segments with that
    attempt) and checked by segment_visibility until one has no failing full-window segment; more than
    ACCEPT_MAX_ATTEMPTS rejections raise. -> {"trajectory_id", "family", "attempt", "rejected": [per rejected attempt:
    {"attempt", "failing": [segment dict + "reason"]}], "n_full", "n_cut", "n_cut_fail" (of the accepted attempt),
    TT7: branch ids are accepted by accept_branch (their parent's id),
    "min_full_peak_px" (accepted attempt, None without full-window segments)}."""
    rejected = []
    for attempt in range(ACCEPT_MAX_ATTEMPTS+1):
        env = sample_env(trajectory_id, family, attempt)
        segs = default_segments(trajectory_id, env)
        u = default_actions(trajectory_id, env)
        chk = segment_visibility(env, segs)
        if not chk["failing"]:
            full = [r["peak_px"] for r in chk["segments"] if r["full"]]
            return {"trajectory_id": int(trajectory_id), "family": family, "attempt": attempt, "rejected": rejected,
                    "n_full": chk["n_full"], "n_cut": chk["n_cut"], "n_cut_fail": chk["n_cut_fail"],
                    "min_full_peak_px": min(full) if full else None}
        fails = [dict(r, reason=failure_reason(env, u, r) if reasons else None) for r in chk["failing"]]
        rejected.append({"attempt": attempt, "failing": fails, "n_cut_fail": chk["n_cut_fail"]})
    raise RuntimeError(f"tabletop {family} trajectory {trajectory_id} was rejected {ACCEPT_MAX_ATTEMPTS+1} times; "
                       "the generator's parameters need revisiting")


# The accepted attempts of the registered trajectories, precomputed by tools/tabletop_accept.py --write (do not edit by
# hand): ACCEPT_COVERAGE[family] = (lo, hi) is the id range that was checked, ACCEPT_RETRIES[family] = {id: attempt} the
# ids whose first draw was rejected (every other covered id is accepted at attempt 0). The table is part of this file, so
# the generator SHA that keys the feature cache (encode_v7 TABLETOP_SOURCE, runtime/data.py) covers it; ids outside the
# coverage are checked on the fly (accept()). tests/test_tt6_tabletop_acceptance.py rechecks a sample against accept().
# <accept-table:begin>
ACCEPT_COVERAGE = {
    "train": (0, 8000),
    "ood_pair": (0, 2000),
    "ood_count": (0, 2000),
    "ood_mass": (0, 2000),
    "ood_friction": (0, 2000),
}
ACCEPT_RETRIES = {
    "train": {269: 1, 628: 1, 1908: 1, 2741: 1, 2826: 1, 3305: 1, 3322: 1, 4379: 1, 5401: 1, 5419: 1, 5508: 1, 7450: 1, 7555: 1, 7740: 1, 7922: 1},
    "ood_pair": {162: 1, 269: 1, 628: 1, 969: 1, 1107: 1, 1918: 1},
    "ood_count": {269: 1, 628: 1},
    "ood_mass": {269: 1, 508: 1, 661: 1, 801: 1, 815: 1, 1314: 1, 1370: 1, 1545: 1, 1592: 1, 1932: 1},
    "ood_friction": {},
}
# <accept-table:end>
_ACCEPTED = {}


def accepted_attempt(trajectory_id: int, family: str = "train") -> int:
    """TT6: the attempt the dataset uses for this trajectory: the table for covered ids, accept() otherwise (memoized)."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if is_branch_id(trajectory_id):                  # TT7: a branch uses its parent's environment
        return accepted_attempt(_check_branch(trajectory_id, family), family)
    tid = int(trajectory_id)
    lo, hi = ACCEPT_COVERAGE.get(family, (0, 0))
    if lo <= tid < hi:
        return int(ACCEPT_RETRIES.get(family, {}).get(tid, 0))
    key = (tid, family)
    if key not in _ACCEPTED:
        _ACCEPTED[key] = accept(tid, family, reasons=False)["attempt"]
    return _ACCEPTED[key]


def dataset_env(trajectory_id: int, family: str = "train") -> Env:
    """TT6: the environment of the dataset's trajectory = sample_env at the accepted attempt (its actions:
    default_segments / default_actions of this env, which carry the attempt). TT7: a branch id gets its parent's
    environment (its actions: dataset_segments)."""
    if is_branch_id(trajectory_id):
        return dataset_env(_check_branch(trajectory_id, family), "train")
    return sample_env(trajectory_id, family, accepted_attempt(trajectory_id, family))


# —— TT7: paired samples, "same start, only the actions change" (Jerry 2026-12-17 14:25 UTC) ——
# A paired train trajectory ("parent", an accepted dataset trajectory, unchanged) gets one branch: the same environment
# (layout, physics, appearance, every stream at the parent's accepted attempt), the parent's action segments up to a
# fork tick f, and from f on a fresh open-loop draw of the generator's own segment loop (_draw_segments, same lengths,
# zero share, seek share, minimum command; the open-loop pusher position at f is carried over). The simulation is
# deterministic, so the branch's states and frames are bit-identical to the parent's up to the start of tick f (tested);
# the windows whose context ends at or before f and whose future crosses the first differing action tick are true
# counterfactual pairs (paired_window_starts).
# - fork tick: a segment boundary of the parent in [PAIR_FORK_MIN, PAIR_FORK_MAX] = [K, L - 8] = [8, 24] (registered
#   context K = 8 transitions, clip L = 32 ticks, longest registered horizon T = 8), chosen uniformly among those
#   boundaries by the plan stream. A fork at tick 0 would leave no window with a shared context under K = 8.
# - which parents: plan stream draw u_select < PAIR_SHARE (nested: a parent paired at a smaller share is paired at every
#   larger one). Only the train family; held-out families and validation / test use is the dataset's business (TT7.md).
# - acceptance: the branch is a trajectory of its own and passes the same post-generation acceptance (segment_visibility,
#   all of its non-zero segments, including the prefix ones, whose windows reach into the new suffix). PAIR_REJECT =
#   "actions": a rejected branch redraws only its suffix actions (branch attempt + 1 on the branch stream; parent, fork
#   tick and environment kept); "drop": the parent stays unpaired. A branch whose actions equal the parent's on every tick
#   (both suffixes all zero, about 0.4 %) is no pair and is treated like a rejection. Pending Jerry's decision (TT7.md section 4).
# - streams: plan = rng(parent, STREAM_PAIR_PLAN) at attempt 0 (independent of the parent's acceptance); branch actions =
#   retry_entropy(parent, STREAM_BRANCH, parent attempt) + [BRANCH_TAG, branch attempt]. Streams 16 and 17 are unused by
#   the sandbox otherwise (0, 1, 13, 14, 15).
# - ids: branch of parent p = BRANCH_ID_BASE + p (registered scene and feature cache address the branch by this id).
PAIR_SHARE = 1.                      # share of train parents with a branch (self-chosen default, pending Jerry)
PAIR_FORK_MIN = 8                    # = registered context K (dataset spec v1.2 section 3.8: sandbox K = 8, L = 32)
PAIR_FORK_MAX = TICKS-8              # = L - T_max: the window starting at the fork still has an 8-tick future
PAIR_FAMILIES = ("train",)
PAIR_REJECT = "actions"              # "actions" (redraw only the branch suffix) | "drop" (parent stays unpaired)
BRANCH_ID_BASE = 1_000_000           # above every registered id range (train 0-7999, extensions from 100000)
STREAM_PAIR_PLAN = 16
STREAM_BRANCH = 17
BRANCH_TAG = 7927                    # entropy marker of a branch's action stream


def is_branch_id(trajectory_id: int) -> bool:
    return int(trajectory_id) >= BRANCH_ID_BASE


def branch_id(parent_id: int) -> int:
    if type(parent_id) is not int and not isinstance(parent_id, np.integer) or not 0 <= int(parent_id) < BRANCH_ID_BASE:
        raise ValueError(f"parent id must be an int in [0, {BRANCH_ID_BASE}), got {parent_id!r}")
    return BRANCH_ID_BASE+int(parent_id)


def parent_of(trajectory_id: int) -> int:
    if not is_branch_id(trajectory_id) or int(trajectory_id) >= 2*BRANCH_ID_BASE:
        raise ValueError(f"{trajectory_id} is not a branch id")
    return int(trajectory_id)-BRANCH_ID_BASE


def pair_plan(parent_id: int, share: float | None = None) -> dict:
    """TT7: the plan of a parent from its own stream (attempt 0 whatever the parent's acceptance): u_select (paired iff
    u_select < share) and u_fork (index into the parent's fork candidates)."""
    share = PAIR_SHARE if share is None else float(share)
    if not 0. <= share <= 1.:
        raise ValueError(f"share must lie in [0, 1], got {share}")
    g = rng(int(parent_id), STREAM_PAIR_PLAN)
    u_select, u_fork = float(g.random()), float(g.random())
    return dict(selected=u_select < share, u_select=u_select, u_fork=u_fork, share=share)


def fork_candidates(segments) -> list:
    """the parent's segment starts in [PAIR_FORK_MIN, PAIR_FORK_MAX] (segments are at most 8 ticks long, so there is at
    least one)."""
    out = [int(a) for a in segments[0] if PAIR_FORK_MIN <= a <= PAIR_FORK_MAX]
    if not out:
        raise RuntimeError("no segment boundary in the fork range")
    return out


def fork_tick(parent_id: int, env: Env) -> int:
    cand = fork_candidates(default_segments(parent_id, env))
    return cand[min(int(pair_plan(parent_id)["u_fork"]*len(cand)), len(cand)-1)]


def branch_entropy(parent_id: int, parent_attempt: int, branch_attempt: int) -> list:
    if type(branch_attempt) is not int or branch_attempt < 0:
        raise ValueError(f"branch attempt must be a non-negative int, got {branch_attempt!r}")
    return retry_entropy(parent_id, STREAM_BRANCH, parent_attempt)+[BRANCH_TAG, branch_attempt]


def branch_segments(parent_id: int, env: Env, branch_attempt: int = 0):
    """TT7: the branch's commanded segments: the parent's segments that start before the fork tick (they end at or before
    it, since the fork is a segment boundary), then _draw_segments from the fork on the branch stream. env must be the
    parent's dataset environment (dataset_env(parent_id))."""
    parent = default_segments(parent_id, env)
    f = fork_tick(parent_id, env)
    keep = parent[0] < f
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(branch_entropy(parent_id, env.attempt, branch_attempt))))
    suffix = _draw_segments(g, env, f, open_loop_pusher(env, parent, f))
    return (np.concatenate([parent[0][keep], suffix[0]]), np.concatenate([parent[1][keep], suffix[1]]),
            np.concatenate([parent[2][keep], suffix[2]]).reshape(-1, 2))


def segments_to_actions(segments) -> np.ndarray:
    u = np.zeros((TICKS, 2))
    for a, b, value in zip(*segments):
        u[a:b] = value
    return u


def first_diff_tick(u_a, u_b):
    """first tick whose executed actions differ (None if none)."""
    diff = np.flatnonzero(np.any(np.asarray(u_a) != np.asarray(u_b), axis=1))
    return int(diff[0]) if diff.size else None


def paired_window_starts(fork: int, first_diff, horizon: int, context: int = PAIR_FORK_MIN) -> list:
    """TT7: window starts t0 at which parent and branch have the same input and a different future: context states
    s_{t0-K} .. s_{t0} and history actions u_{t0-K} .. u_{t0-1} identical (t0 <= first_diff), some action in [t0, t0+T)
    different (first_diff < t0 + T), and the window inside the clip (K <= t0, t0 + T <= TICKS)."""
    if first_diff is None:
        return []
    # TT7-fix1 (Codex TT7 P2): the input stays identical up to t0 = first_diff (states up to the start of tick first_diff,
    # actions before it), not only up to the fork; the old bound min(fork, ...) dropped valid pairs when first_diff > fork
    lo = max(context, first_diff-horizon+1)
    hi = min(first_diff, TICKS-horizon)
    return list(range(lo, hi+1))


def accept_branch(parent_id: int, *, reasons: bool = True, mode: str | None = None) -> dict:
    """TT7: the branch of a paired train parent through the post-generation acceptance. mode "actions": branch attempts
    0, 1, ... until no failing full-window segment (more than ACCEPT_MAX_ATTEMPTS rejections raise); mode "drop": one
    attempt, a rejection leaves the parent unpaired (branch_attempt None). A draw whose actions equal the parent's on every
    tick (the suffix repeats them, e.g. both all zero) is no pair and counts as a rejection ("identical": True) before the
    visibility check. -> {"parent_id", "parent_attempt", "fork",
    "branch_attempt", "first_diff", "rejected": [...], "n_full", "n_cut", "n_cut_fail", "min_full_peak_px"}."""
    mode = PAIR_REJECT if mode is None else mode
    if mode not in ("actions", "drop"):
        raise ValueError(f"unknown pair reject mode {mode!r}")
    env = dataset_env(parent_id, "train")
    u_parent = default_actions(parent_id, env)
    f = fork_tick(parent_id, env)
    rejected = []
    for b in range(ACCEPT_MAX_ATTEMPTS+1):
        segs = branch_segments(parent_id, env, b)
        u = segments_to_actions(segs)
        first = first_diff_tick(u_parent, u)
        if first is None:                            # the suffix repeats the parent's actions (e.g. both all zero):
            rejected.append({"branch_attempt": b, "identical": True, "failing": [], "n_cut_fail": None})   # no pair
            if mode == "drop":
                break
            continue
        chk = segment_visibility(env, segs)
        if not chk["failing"]:
            full = [r["peak_px"] for r in chk["segments"] if r["full"]]
            return dict(parent_id=int(parent_id), parent_attempt=env.attempt, fork=f, branch_attempt=b,
                        first_diff=first, rejected=rejected, n_full=chk["n_full"],
                        n_cut=chk["n_cut"], n_cut_fail=chk["n_cut_fail"], min_full_peak_px=min(full) if full else None)
        fails = [dict(r, reason=failure_reason(env, u, r) if reasons else None,
                      prefix=bool(r["start"] < f)) for r in chk["failing"]]
        rejected.append({"branch_attempt": b, "identical": False, "failing": fails, "n_cut_fail": chk["n_cut_fail"]})
        if mode == "drop":
            break
    else:
        raise RuntimeError(f"tabletop branch of train trajectory {parent_id} was rejected {ACCEPT_MAX_ATTEMPTS+1} times")
    return dict(parent_id=int(parent_id), parent_attempt=env.attempt, fork=f, branch_attempt=None, first_diff=None,
                rejected=rejected, n_full=None, n_cut=None, n_cut_fail=None, min_full_peak_px=None)


# The accepted branch attempts, precomputed by tools/tabletop_pairs.py --write (do not edit by hand): PAIR_COVERAGE is the
# parent id range that was checked, BRANCH_RETRIES = {parent: accepted branch attempt in "actions" mode} for branches whose
# first draw was rejected. The table is mode independent (TT7-fix1, Codex TT7 P1): "actions" takes the attempt, "drop"
# leaves every parent listed here unpaired (its single draw, attempt 0, was rejected). Inside this file, so the generator
# SHA keys the cache.
# <pair-table:begin>
PAIR_COVERAGE = (0, 8000)
BRANCH_RETRIES = {272: 2, 398: 2, 416: 2, 439: 1, 725: 1, 1196: 1, 1286: 1, 1464: 1, 1477: 1, 1779: 1, 2088: 1, 2710: 1, 2715: 1, 2905: 1, 3104: 1, 3342: 1, 3399: 1, 3447: 1, 4027: 1, 4120: 1, 4171: 2, 4280: 1, 4715: 1, 4719: 1, 4945: 1, 4975: 1, 5319: 2, 5432: 1, 5553: 1, 5880: 1, 5981: 1, 6363: 1, 6505: 1, 6664: 1, 6972: 1, 7055: 1, 7110: 1, 7991: 1}
# <pair-table:end>
_BRANCHES = {}


def _branch_record(parent_id: int):
    """(branch attempt or None if dropped) for a selected parent under the current PAIR_REJECT: the table inside the
    coverage, accept_branch outside (memoized per parent and pair_table_token, which includes the mode)."""
    if PAIR_REJECT not in ("actions", "drop"):
        raise ValueError(f"unknown pair reject mode {PAIR_REJECT!r}")
    lo, hi = PAIR_COVERAGE
    if lo <= parent_id < hi:
        a = int(BRANCH_RETRIES.get(parent_id, 0))
        return a if PAIR_REJECT == "actions" else (0 if a == 0 else None)
    key = (parent_id, pair_table_token())          # TT8-fix2 (Codex TT8-fix1 P2): any change of the pairing rules misses
    if key not in _BRANCHES:
        _BRANCHES[key] = accept_branch(parent_id, reasons=False, mode=PAIR_REJECT)["branch_attempt"]
    return _BRANCHES[key]


def pair_table_token() -> tuple:
    """TT8-fix1 (Codex TT8 P2): everything in this module that decides which train parents have a branch and what the
    branch's actions are (share, reject mode, the pair table, the train acceptance table). Caches outside this module
    (datasets.DatasetSpec.branch_ids / branch_first_diff) key on it, so a table swapped in the same process is seen."""
    return (PAIR_SHARE, PAIR_REJECT, PAIR_COVERAGE, PAIR_FORK_MIN, PAIR_FORK_MAX, tuple(sorted(BRANCH_RETRIES.items())),
            ACCEPT_COVERAGE.get("train"), tuple(sorted(ACCEPT_RETRIES.get("train", {}).items())))


def is_paired(parent_id: int, family: str = "train") -> bool:
    """TT7: does this dataset trajectory have a branch (train family, selected by the plan, not dropped)?"""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if family not in PAIR_FAMILIES or is_branch_id(parent_id) or not pair_plan(int(parent_id))["selected"]:
        return False
    return _branch_record(int(parent_id)) is not None


def accepted_branch_attempt(parent_id: int) -> int:
    if not is_paired(parent_id):
        raise ValueError(f"train trajectory {parent_id} has no branch (share {PAIR_SHARE}, reject mode {PAIR_REJECT})")
    return _branch_record(int(parent_id))


def _check_branch(trajectory_id: int, family: str) -> int:
    if family != "train":
        raise ValueError(f"branch ids exist only in the train family, got {family!r}")
    p = parent_of(trajectory_id)
    if not is_paired(p):
        raise ValueError(f"branch id {trajectory_id}: train trajectory {p} is not paired")
    return p


def dataset_segments(trajectory_id: int, family: str = "train"):
    """TT7: the commanded segments of a dataset trajectory: default_segments of dataset_env for a parent / ordinary id,
    branch_segments at the accepted branch attempt for a branch id."""
    if is_branch_id(trajectory_id):
        p = _check_branch(trajectory_id, family)
        return branch_segments(p, dataset_env(p, "train"), accepted_branch_attempt(p))
    return default_segments(trajectory_id, dataset_env(trajectory_id, family))


def pair_record(parent_id: int) -> dict:
    """TT7: what a paired parent's branch is (for manifests and reports)."""
    env = dataset_env(parent_id, "train")
    b = accepted_branch_attempt(parent_id)
    f = fork_tick(parent_id, env)
    u_p = default_actions(parent_id, env)
    u_b = segments_to_actions(branch_segments(parent_id, env, b))
    return dict(parent_id=int(parent_id), branch_id=branch_id(parent_id), parent_attempt=env.attempt, fork=f,
                branch_attempt=b, first_diff=first_diff_tick(u_p, u_b), plan_entropy=retry_entropy(parent_id, STREAM_PAIR_PLAN),
                branch_entropy=branch_entropy(parent_id, env.attempt, b), share=PAIR_SHARE, reject_mode=PAIR_REJECT)


class Renderer:
    """offscreen 256x256 renderer of the fixed camera (MuJoCo, MUJOCO_GL=egl on headless Linux)."""

    def __init__(self, scene: Scene):
        import mujoco
        self.scene = scene
        self.r = mujoco.Renderer(scene.model, SIZE, SIZE)
        self.d = scene.data()

    def frames(self, states) -> np.ndarray:
        out = np.empty((len(states), SIZE, SIZE, 3), dtype=np.uint8)
        for f, s in enumerate(states):
            self.scene.set_state(self.d, s)
            self.r.update_scene(self.d, camera="main")
            out[f] = self.r.render()
        return out

    def close(self):
        self.r.close()


def generate(trajectory_id: int, family: str = "train", u=None, *, render: bool = True, attempt: int | None = None):
    """one trajectory: (env, u, states [34,S], records, frames [34,256,256,3] uint8 or None). TT6: attempt None = the
    dataset's trajectory (accepted_attempt); an int draws that attempt as it is (no acceptance). TT7: a branch id
    (BRANCH_ID_BASE + parent) generates the branch (attempt must be None)."""
    if attempt is None:
        env = dataset_env(trajectory_id, family)
        u = segments_to_actions(dataset_segments(trajectory_id, family)) if u is None else np.asarray(u, dtype=np.float64)
    else:
        env = sample_env(trajectory_id, family, attempt)
        u = default_actions(trajectory_id, env) if u is None else np.asarray(u, dtype=np.float64)
    scene, states, rec = trajectory(env, u)
    frames = None
    if render:
        r = Renderer(scene)
        try:
            frames = r.frames(states)
        finally:
            r.close()
    return env, u, states, rec, frames

"""Dataset revision v1.3 (r10) action schedule: every trajectory is one experiment (shared core for M1–M3 and the main scenes).

Design: project folder `unified-plan/physics-dataset/redesign/2026-12-16_dataset-redesign-v13-draft.md` §3 (approved by Jerry
2026-12-17 01:03 UTC). This module only builds commanded actions; it never reads a state or a coefficient (open loop, §3:
actions and coefficients are independent, the premise of the I6 leakage gate). M3 aiming (§3.4) is the one consumer that reads
the prefix, and it does so through prefix_split() / continue_protocol(), never through the state.

Protocol classes (§3.1):
  A   push-release: push L_push, release L_rest, alternating to the horizon (first a release of random length 0..rest_hi)
  A0  constant force: push from tick 0 for L_A0, then release and continue as A (M1, M2: initial velocity set to 0 by the caller)
  B   short pulses: 1–4 tick pulses, gaps 4–12 ticks, direction and amplitude of every pulse drawn
  C   free evolution: u = 0 throughout (M3: level table)
  D   periodic drive (M1 only): u_t = A cos(2 pi (t - t0 + 1/2) / P + phi) e, P from one fixed system-wide grid with
      P >= 4 ticks (half the 4 fps Nyquist frequency), never chosen from the trajectory's own normal modes (ChatGPT r1 P0-12);
      the drive runs from t0 to past the horizon (>= 2 periods inside 64 ticks)
  E   random exploration: piecewise constant, segments 1–16 ticks, 30 % zero (r10: 20 %; raised in the dry run for S2).
      With a system's `settle` set (REST_RULE, Jerry 2026-12-17 11:01 UTC: a new push must not arrive before the response to
      the last one has unfolded): a random-length rest first (0..settle_hi), then alternating one non-zero push of 1–16 ticks
      (value drawn as everywhere) and a rest of settle_lo..settle_hi ticks

Amplitudes (§3.1, r4): direction uniform on the circle, |u| in three tiers, 72 % [0.15, 0.5], 18 % [0.03, 0.15),
10 % (0.5, sqrt(0.5)] ("corner" tier: only the directions that stay in the square [-0.5, 0.5]^2). Systems with a threshold
(double well, M2 static friction) draw |u| from a fixed grid inside each tier (P1-11), never from the trajectory's own threshold.

Truncation (§3.1): every protocol is generated past the horizon and then cut; a cut segment keeps its natural end
(`natural_end > horizon`) and is flagged.

Index convention (§3.3, r4 P0-03): frames x_0 .. x_H, actions u_0 .. u_{H-1}; u_t acts on [t, t+1) and moves x_t to x_{t+1}.
"""
from dataclasses import dataclass, field
import math

import numpy as np

CLASSES = ("A", "A0", "B", "C", "D", "E")
HORIZON = 64
# amplitude tiers (weight, lo, hi); the middle tier is the weak-force subset, the last the corner tier
TIERS = ((.72, .15, .5), (.18, .03, .15), (.10, .5, math.sqrt(.5)))
# fixed amplitude grids of threshold systems, one per tier (independent of every coefficient)
TIER_GRIDS = ((.15, .2, .25, .3, .35, .4, .45, .5), (.03, .06, .09, .12), (.55, .6, .65, .7))
D_PERIODS = (4., 4.*2**.5, 8., 8.*2**.5, 16., 16.*2**.5)     # ticks; one grid for the whole system (never per trajectory)
D_START = (0, 8)                                              # drive onset tick U{0..8}
PULSE = (1, 4)
PULSE_GAP = (4, 12)
EXPLORE = (1, 16)
EXPLORE_ZERO = .3          # r10 §3.1 wrote 20 %; dry run 2026-12-17: S2 (E contexts with push + zero >= 70 %) gave 63 % at 0.2, 79 % at 0.3


@dataclass(frozen=True)
class SystemSchedule:
    """Per-system protocol parameters (§3.2, dry-run starting point; frozen after the S0–S8 dry run).
    push: ("choice", (values,)) or ("range", (lo, hi)) in ticks, inclusive; rest, a0_push: (lo, hi) inclusive."""
    weights: tuple                      # probabilities of CLASSES, in that order, summing to 1
    push: tuple
    rest: tuple
    a0_push: tuple
    threshold_grid: bool = False
    a0_rest_start: bool = False         # A0 releases the bodies at rest (M1, M2: initial velocity 0, set by the caller)
    settle: tuple | None = None         # (lo, hi) ticks: E rests after every push (None: the r10 E protocol)
    gap: tuple = (4, 12)                # B gaps between pulses (PULSE_GAP)

    def __post_init__(self):
        if len(self.weights) != len(CLASSES) or abs(sum(self.weights)-1.) > 1e-12 or min(self.weights) < 0.:
            raise ValueError("weights must be one probability per class summing to 1")
        kind, values = self.push
        if kind not in ("choice", "range") or (kind == "range" and not values[0] <= values[1]):
            raise ValueError("push must be ('choice', values) or ('range', (lo, hi))")
        for lo, hi in (self.rest, self.a0_push, self.gap) + ((self.settle,) if self.settle else ()):
            if not 1 <= lo <= hi:
                raise ValueError("ranges must satisfy 1 <= lo <= hi")

    def weight(self, cls: str) -> float:
        return self.weights[CLASSES.index(cls)]


# Rest rule of the main scenes (Jerry 2026-12-17 11:01 UTC, via the coordinator: a random push must be followed by enough
# no-push time for its response to unfold). Response times measured 2026-12-17 on 2000 trajectories each
# (redesign/dryrun/2026-12-17_rest-after-push.md): double well [1, 3.5] settles within f in 8 / 13 / 20 ticks (median / p75 /
# p90) after a push; the slow small pendulum peaks 4 / 5 / 7 ticks after the push and rings for ~40 ticks (light damping).
# Settle ranges (self-chosen): double well 13–20 (p75–p90 settle), pendulum 8–16 (past the p90 peak, up to about half a period).
#   "none": r10 protocols; "E": the E class rests settle ticks after every push; "EAB": also the A rests and B gaps use the
#   settle range. Only the double well and the pendulum have a settle range; M1–M3 and the classical9 scenes are unchanged.
REST_RULE = "E"
SETTLE = {"double_well": (13, 20), "pendulum": (8, 16)}
PUCK_SCENES = ("tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks", "push_one_puck_of_many")
PUCK_SETTLE = (6, 12)       # provisional (V14-split): the forced_bodies A release range; to be replaced by the measured settle


def _main(system: str, weights, push, rest, a0_push, rule: str, **kw) -> "SystemSchedule":
    assert rule in ("none", "E", "EAB")
    st = SETTLE[system] if rule != "none" else None
    if rule == "EAB":
        rest, kw["gap"] = st, st
    return SystemSchedule(weights, push, rest, a0_push, settle=st, **kw)


def _systems(rule: str = REST_RULE) -> dict:
    """§3.2 tables. Order of weights: A, A0, B, C, D, E."""
    return {
    "oscillator_net": SystemSchedule((.35, .10, .15, .15, .10, .15), ("choice", (8, 12, 16, 24)), (8, 16), (24, 48),
                                     a0_rest_start=True),
    "forced_bodies": SystemSchedule((.30, .20, .25, .10, 0., .15), ("range", (8, 16)), (6, 12), (16, 32),
                                    threshold_grid=True, a0_rest_start=True),
    # M3: the push length is to be set from the measured first-collision time and collision spacing (§3.2); dry-run start 8–16
    "unequal_collisions": SystemSchedule((.35, .05, .10, .30, 0., .20), ("range", (8, 16)), (4, 12), (16, 32)),
    "double_well": _main("double_well", (.35, .10, .15, .10, 0., .30), ("range", (8, 16)), (4, 8), (16, 32), rule,
                         threshold_grid=True),
    # pendulum push lengths: dry run 2026-12-17 dropped 4 (shorter than half the small-angle period: S1 pass 11 %, L >= 8: 84–90 %)
    "pendulum": _main("pendulum", (.30, .10, .15, .20, 0., .25), ("choice", (8, 12, 16)), (4, 12), (16, 32), rule),
    # v1.4 V14-split: the five scenes split off forced_bodies (physlaw.textbook_m2) keep the forced_bodies row and add the
    # rest rule to E (Jerry 2026-12-17 11:01 UTC). settle 6–12 = the A release range, provisional until V14-core's measured
    # settle; these rows move to the v1.4 table (with the per-length minimum amplitude) when that interface lands.
    **{name: SystemSchedule((.30, .20, .25, .10, 0., .15), ("range", (8, 16)), (6, 12), (16, 32),
                            threshold_grid=True, a0_rest_start=True, settle=PUCK_SETTLE)
       for name in PUCK_SCENES},
    }


SYSTEMS = _systems()
# Other classical9 scenes (§8.1: time scales measured per scene before generation): pendulum-like starting point, dry run only.
GENERIC = SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (8, 16)), (4, 12), (16, 32))


def schedule_of(system: str) -> SystemSchedule:
    return SYSTEMS.get(system, GENERIC)


@dataclass(frozen=True)
class Segment:
    start: int
    end: int                  # end after the cut at the horizon
    natural_end: int          # end the protocol gave it (> end: truncated)
    phase: str                # push / release / a0_push / pulse / gap / free / drive / explore
    value: tuple              # (u_x, u_y)
    tier: int | None = None   # amplitude tier of a non-zero value (None for zero phases and drive ticks)

    @property
    def truncated(self) -> bool:
        return self.natural_end > self.end


@dataclass
class Schedule:
    cls: str
    horizon: int
    segments: list
    drive: dict | None = None         # D class: {"t0", "period", "phase", "amplitude", "direction"}
    meta: dict = field(default_factory=dict)

    @property
    def u(self) -> np.ndarray:
        out = np.zeros((self.horizon, 2))
        for s in self.segments:
            out[s.start:s.end] = s.value
        return out

    def boundaries(self) -> list:
        """Ticks where a segment starts (> 0)."""
        return [s.start for s in self.segments if s.start > 0]

    def segment_at(self, t: int) -> Segment:
        return next(s for s in self.segments if s.start <= t < s.end)


# ———————————————————— draws ————————————————————
def _int(g, lo, hi) -> int:
    return int(g.integers(lo, hi+1))


def draw_value(g: np.random.Generator, grid: bool = False) -> tuple[np.ndarray, int]:
    """One non-zero action value: tier (72/18/10), magnitude (uniform in the tier, or from the fixed tier grid), direction
    (uniform; corner tier only inside the square). Fixed consumption: 3 uniforms (tier, magnitude, direction) + 1 integer for
    the corner tier's quadrant. → (u [2], tier)."""
    a, b, c = g.random(3)
    cum = np.cumsum([t[0] for t in TIERS])
    tier = int(np.searchsorted(cum, a, side="right"))
    tier = min(tier, len(TIERS)-1)
    _, lo, hi = TIERS[tier]
    if grid:
        values = TIER_GRIDS[tier]
        r = values[min(int(b*len(values)), len(values)-1)]
    else:
        r = lo+(hi-lo)*b
    if tier == 2:
        quadrant = int(g.integers(4))
        delta = math.pi/4-math.acos(min(.5/r, 1.))          # half-width of the admissible arc around each diagonal
        theta = math.pi/4+quadrant*math.pi/2+(2*c-1.)*delta
    else:
        theta = 2*math.pi*c
    u = np.clip(r*np.array([math.cos(theta), math.sin(theta)]), -.5, .5)
    return u, tier


def _length(g, spec) -> int:
    kind, values = spec
    if kind == "choice":
        return int(values[int(g.integers(len(values)))])
    return _int(g, *values)


FIRST_PHASE = {"A": "release_start", "A0": "a0_push", "B": "gap_start", "E": "explore"}
NEXT_PHASE = {"release_start": "push", "push": "release", "release": "push", "a0_push": "release",
              "gap_start": "pulse", "pulse": "gap", "gap": "pulse", "explore": "explore",
              "settle_start": "explore_push", "explore_push": "settle", "settle": "explore_push"}


def _first(cls: str, sched: "SystemSchedule") -> str:
    return "settle_start" if cls == "E" and sched.settle else FIRST_PHASE[cls]


def _draw_phase(g, phase: str, sched: SystemSchedule):
    """→ (length, value, tier) of one segment of the given phase."""
    zero = np.zeros(2)
    if phase == "push":
        L = _length(g, sched.push); u, tier = draw_value(g, sched.threshold_grid); return L, u, tier
    if phase == "a0_push":
        L = _int(g, *sched.a0_push); u, tier = draw_value(g, sched.threshold_grid); return L, u, tier
    if phase == "release":
        return _int(g, *sched.rest), zero, None
    if phase == "release_start":
        return _int(g, 0, sched.rest[1]), zero, None          # may be 0: the trajectory starts with a push
    if phase == "pulse":
        L = _int(g, *PULSE); u, tier = draw_value(g, sched.threshold_grid); return L, u, tier
    if phase == "gap":
        return _int(g, *sched.gap), zero, None
    if phase == "gap_start":
        return _int(g, 0, sched.gap[1]), zero, None
    if phase == "explore_push":                                # E under a rest rule: every push non-zero
        L = _int(g, *EXPLORE); u, tier = draw_value(g, sched.threshold_grid); return L, u, tier
    if phase == "settle":
        return _int(g, *sched.settle), zero, None
    if phase == "settle_start":
        return _int(g, 0, sched.settle[1]), zero, None         # may be 0: the trajectory starts with a push
    if phase == "explore":
        L = _int(g, *EXPLORE)
        if g.random() < EXPLORE_ZERO:
            g.random(3)                                        # same 3 uniforms as draw_value (a corner-tier value draws
                                                               # one more integer, so the consumption is not fixed per segment;
                                                               # the registered sequence is kept as is: Codex DSET3 P3)
            return L, zero, None
        u, tier = draw_value(g, sched.threshold_grid); return L, u, tier
    raise ValueError(phase)


_NAMES = {"release_start": "release", "gap_start": "gap", "settle_start": "settle"}


def _periodic(g, cls, sched, horizon, start=0, first=None):
    """Segments of A / A0 / B / E from tick `start` until past the horizon. first = phase to begin with (None: the class's own
    first phase); after that the phases alternate by NEXT_PHASE."""
    phase = _first(cls, sched) if first is None else first
    segs, t = [], start
    while t < horizon:
        L, u, tier = _draw_phase(g, phase, sched)
        if L > 0:
            segs.append(Segment(t, min(t+L, horizon), t+L, _NAMES.get(phase, phase), tuple(float(x) for x in u), tier))
            t += L
        phase = NEXT_PHASE[phase]
    return segs


def generate(system: str, g: np.random.Generator, horizon: int = HORIZON, cls: str | None = None) -> Schedule:
    """One trajectory's schedule from the action stream g: first the class (one uniform), then the class protocol.
    cls forces the class (experiment groups, the action bank's stratified draw); the class uniform is still consumed."""
    sched = schedule_of(system)
    c = g.random()
    if cls is None:
        cum = np.cumsum(sched.weights)
        cls = CLASSES[min(int(np.searchsorted(cum, c, side="right")), len(CLASSES)-1)]
    elif cls not in CLASSES:
        raise ValueError(f"class must be one of {CLASSES}")
    if sched.weight(cls) == 0. and cls == "D":
        raise ValueError(f"{system}: class D is not used")
    if cls == "C":
        return Schedule(cls, horizon, [Segment(0, horizon, horizon, "free", (0., 0.))])
    if cls == "D":
        t0 = _int(g, *D_START)
        P = D_PERIODS[int(g.integers(len(D_PERIODS)))]
        phi = g.uniform(0., 2*math.pi)
        u, tier = draw_value(g, False)
        amp = float(np.hypot(*u)); e = u/amp
        segs = [Segment(0, t0, t0, "release", (0., 0.))] if t0 > 0 else []
        for t in range(t0, horizon):
            val = np.clip(amp*math.cos(2*math.pi*(t-t0+.5)/P+phi)*e, -.5, .5)
            segs.append(Segment(t, t+1, t+1, "drive", tuple(float(x) for x in val)))
        return Schedule(cls, horizon, segs, {"t0": t0, "period": P, "phase": float(phi), "amplitude": amp,
                                              "direction": tuple(float(x) for x in e), "tier": tier})
    return Schedule(cls, horizon, _periodic(g, cls, sched, horizon))


def arrays(schedule: Schedule) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ (starts int64[S], ends int64[S], values float64[S,2]): the commanded-control segments of a schedule, the same layout as
    physlaw.core.commanded and systems.LongControls (D drive ticks are one-tick segments)."""
    segs = schedule.segments
    return (np.array([s.start for s in segs], dtype=np.int64), np.array([s.end for s in segs], dtype=np.int64),
            np.array([s.value for s in segs], dtype=np.float64).reshape(len(segs), 2))


def record(schedule: Schedule) -> dict:
    """The per-trajectory manifest field "schedule" (JSON-ready): protocol class, and per segment its phase, natural end,
    amplitude tier and truncation flag (same order as the control segments), plus the D drive and any meta (M3 t_aim)."""
    segs = schedule.segments
    return {"version": "v13", "class": schedule.cls, "phases": [s.phase for s in segs],
            "natural_ends": [int(s.natural_end) for s in segs], "tiers": [s.tier for s in segs],
            "truncated": [bool(s.truncated) for s in segs], "drive": schedule.drive, **schedule.meta}


def continue_protocol(system: str, cls: str, previous: Segment, g: np.random.Generator, horizon: int = HORIZON) -> list:
    """Segments that continue a periodic protocol after `previous` (whose natural end is the start), drawn from an independent
    stream g (M3 suffix, §3.4 item 3: same class, same protocol, new stream). The phase that follows `previous` is the class's
    own next phase (push after release, gap after pulse, …)."""
    if cls == "C":
        return [Segment(previous.natural_end, horizon, horizon, "free", (0., 0.))] if previous.natural_end < horizon else []
    if cls == "D":
        raise ValueError("class D has no suffix protocol (M1 only; M3 does not use D)")
    after = NEXT_PHASE[previous.phase]
    return _periodic(g, cls, schedule_of(system), horizon, previous.natural_end, after)


def prefix_split(schedule: Schedule, lo: int = 16, hi: int = 32) -> tuple[int, str]:
    """t_aim of M3 (§3.4 item 6, r6 fallback): the first segment boundary in [lo, hi]; C class: 16; otherwise the last boundary in
    [8, 16); otherwise 16 with the segment cut (flag 'split'). → (t_aim, how) with how in boundary / fallback_early / free / split."""
    if schedule.cls == "C":
        return 16, "free"
    b = schedule.boundaries()
    inside = [t for t in b if lo <= t <= hi]
    if inside:
        return min(inside), "boundary"
    early = [t for t in b if 8 <= t < lo]
    if early:
        return max(early), "fallback_early"
    return 16, "split"


# ———————————————————— window structure (§3.3, S2) ————————————————————
STARTS = (32, 38, 44, 50, 56)
CONTEXT = 32
LEGAL_STARTS = {1: STARTS, 2: STARTS, 4: STARTS, 8: STARTS, 16: (32, 38, 44), 32: (32,)}


def context_ticks(s: int) -> tuple[int, int]:
    """Actions of the context of start s: u_{s-32} .. u_{s-1} (no action at or after s, r4 P0-03)."""
    if s - CONTEXT < 0:
        raise ValueError("start before the 32-tick context")
    return s-CONTEXT, s


def context_has_push_and_rest(u: np.ndarray, s: int) -> bool:
    a, b = context_ticks(s)
    nz = np.any(u[a:b] != 0., axis=1)
    return bool(nz.any() and (~nz).any())


def longest_constant_push(u: np.ndarray, a: int, b: int) -> int:
    """Longest run of identical non-zero actions in u[a:b] (B class: counted by total impulse elsewhere)."""
    best = run = 0; prev = None
    for t in range(a, b):
        cur = tuple(u[t])
        if any(cur) and cur == prev:
            run += 1
        elif any(cur):
            run = 1
        else:
            run = 0
        prev = cur; best = max(best, run)
    return best


def response_window_eligible(u: np.ndarray, s: int, cls: str) -> bool:
    """§3.3 last item (r3): action-response questions only on windows whose context holds >= 8 ticks of non-zero push
    (A, A0, E: one constant non-zero segment of >= 8 ticks inside the context; B, D: >= 8 non-zero ticks in total, the
    impulse-equivalent count of B). The exam thread owns the final rule; this is the dataset-side tally."""
    a, b = context_ticks(s)
    nz = np.any(u[a:b] != 0., axis=1)
    if cls in ("B", "D"):
        return int(nz.sum()) >= 8
    return longest_constant_push(u, a, b) >= 8

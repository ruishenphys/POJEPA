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
from dataclasses import dataclass, field, replace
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


# ———————————————————— v1.4 amplitude rule (data spec v1.4 §1) ————————————————————
# Jerry 2026-12-17: every action segment must be learnable, the weakest included (11:10 UTC); no fixed minimum push length,
# the consequence is judged, not the duration (11:26 UTC). Actions stay open loop (DG5), so learnability is built in by design:
# a floor u_min(L) per push length L, measured on the weakest parameter corner (physlaw.learnability.calibrate_u_min); a length
# whose floor exceeds the largest amplitude is dropped. The weak tier (|u| 0.03-0.15) is gone.
V14_CORNER_SHARE = .1          # share of the corner tier (0.5, sqrt(0.5)] (v1.3: 10 %, kept)
V14_GRID_STEP = .05            # threshold systems: magnitudes on the fixed grid k * 0.05 (v1.3 main-tier grid spacing)


@dataclass(frozen=True)
class AmplitudeRule:
    """Per-length amplitude floor of one system (v1.4). u_min: ((L, floor), ...) for every allowed push length L (ticks);
    lengths not listed are never drawn. Magnitude |u| ~ U[floor(L), u_hi] (main tier) or (max(0.5, floor), sqrt(0.5)] (corner
    tier, V14_CORNER_SHARE, directions inside the square as in v1.3); threshold systems draw from the fixed grid instead.
    The floor depends only on L and the system (never on a trajectory's coefficients or state)."""
    u_min: tuple
    u_hi: float = .5
    dims: int = 2                       # 1: one-dimensional action u = (+-|u|, 0) (pendulum torque, Jerry 2026-12-17 15:22 UTC)
    axis_aligned: bool = False          # dims 2 only: every segment acts on one axis, u = (+-|u|, 0) or (0, +-|u|) (V14-rotation:
                                        # the rolling cylinder's push u_x and motor torque u_y cancel in rolling along one mixed
                                        # direction, so a mixed segment can be invisible at any magnitude)

    def __post_init__(self):
        if self.dims not in (1, 2):
            raise ValueError("dims must be 1 (one-dimensional action on u_x) or 2")
        if self.axis_aligned and self.dims != 2:
            raise ValueError("axis_aligned is a rule of two-dimensional actions")
        if isinstance(self.u_min, dict):
            object.__setattr__(self, "u_min", tuple(sorted((int(k), float(v)) for k, v in self.u_min.items())))
        for L, f in self.u_min:
            if not (L >= 1 and 0. < f <= self.u_hi):
                raise ValueError(f"floor of L={L} must be in (0, u_hi={self.u_hi}]; drop the length instead")

    @property
    def lengths(self) -> tuple:
        return tuple(L for L, _ in self.u_min)

    def floor(self, L: int) -> float:
        for k, f in self.u_min:
            if k == L:
                return f
        raise KeyError(f"push length {L} is not allowed under this amplitude rule")

    def allowed(self, lengths) -> tuple:
        ok = set(self.lengths)
        return tuple(L for L in lengths if L in ok)


def _spec_lengths(spec) -> tuple:
    kind, values = spec
    return tuple(values) if kind == "choice" else tuple(range(values[0], values[1]+1))


_CLASS_OF = {"push": "A", "a0_push": "A0", "pulse": "B", "explore": "E"}


def draw_value_v14(g: np.random.Generator, L: int, rule: AmplitudeRule, grid: bool = False) -> tuple[np.ndarray, int]:
    """One non-zero action value of a push of length L under a v1.4 amplitude rule. Consumption fixed per value: 3 uniforms
    (tier, magnitude, direction) + 1 integer for the corner tier's quadrant (as draw_value). → (u [2], tier); tier 0 = main,
    2 = corner (tier 1, the v1.3 weak tier, no longer exists).
    rule.dims = 1 (one-dimensional action, pendulum torque): u = (s |u|, 0), |u| ~ U[floor(L), u_hi], sign s = +1 if the third
    uniform is < 1/2 else -1; always the main tier (a corner tier (0.5, sqrt(0.5)] has no room on one axis inside
    [-0.5, 0.5]); consumption 3 uniforms (the first one, the tier draw, is unused), no integer.
    rule.axis_aligned (two-dimensional, one axis per segment): the first uniform picks the axis (x if < 1/2, else y), |u| and
    the sign as for dims = 1; always the main tier; consumption 3 uniforms, no integer.
    rule.dims = 2: draw_value_floor at the floor of L (same consumption as above)."""
    if rule.axis_aligned:
        a, b, c = g.random(3)
        if grid:
            raise ValueError("an axis-aligned amplitude rule has no threshold grid")
        lo = rule.floor(L)
        r = lo+(rule.u_hi-lo)*b
        r = r if c < .5 else -r
        return (np.array([r, 0.]) if a < .5 else np.array([0., r])), 0
    if rule.dims == 1:
        a, b, c = g.random(3)
        lo = rule.floor(L)
        if grid:
            raise ValueError("one-dimensional amplitude rule has no threshold grid")
        r = lo+(rule.u_hi-lo)*b
        return np.array([r if c < .5 else -r, 0.]), 0
    return draw_value_floor(g, rule.floor(L), rule.u_hi, grid)


def draw_value_floor(g: np.random.Generator, lo: float, u_hi: float = .5, grid: bool = False) -> tuple[np.ndarray, int]:
    """draw_value_v14 for a given floor lo and a two-dimensional action (also the M1 drive amplitude of class D under v1.4).
    Same consumption."""
    rule = AmplitudeRule(((1, lo),), u_hi)
    a, b, c = g.random(3)
    corner = a < V14_CORNER_SHARE
    if grid:
        if corner:
            values = [v for v in TIER_GRIDS[2] if v >= lo]
        else:
            values = [round(k*V14_GRID_STEP, 10) for k in range(1, int(round(rule.u_hi/V14_GRID_STEP))+1)]
            values = [v for v in values if v >= lo-1e-12]
        if not values:                                       # floor above every main-grid value cannot happen (floor <= u_hi)
            raise ValueError(f"no grid magnitude at or above the floor {lo}")
        r = values[min(int(b*len(values)), len(values)-1)]
    elif corner:
        r0 = max(.5, lo)
        r = r0+(math.sqrt(.5)-r0)*b
    else:
        r = lo+(rule.u_hi-lo)*b
    if corner:
        quadrant = int(g.integers(4))
        delta = math.pi/4-math.acos(min(.5/r, 1.))
        theta = math.pi/4+quadrant*math.pi/2+(2*c-1.)*delta
    else:
        theta = 2*math.pi*c
    u = np.clip(r*np.array([math.cos(theta), math.sin(theta)]), -.5, .5)
    return u, (2 if corner else 0)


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
    amp: "AmplitudeRule | None" = None  # v1.4: per-length amplitude floor (None: the v1.3 tiers, bit-identical)
    drive_amp: tuple | None = None      # v1.4 class D (M1): ((period, floor), ...) allowed drive periods of D_PERIODS and their
                                        # amplitude floors (periods not listed are never drawn)
    upward: bool = False                # v1.4 projectile: every push has u_y >= 0 (u_y -> |u_y|; open loop, no extra draws)
    reverse_pair: bool = False          # v1.4 (M1): every second non-zero push is the reverse impulse of the push before it
                                        # (see _reverse_pairs); no extra draws

    def __post_init__(self):
        if len(self.weights) != len(CLASSES) or abs(sum(self.weights)-1.) > 1e-12 or min(self.weights) < 0.:
            raise ValueError("weights must be one probability per class summing to 1")
        kind, values = self.push
        if kind not in ("choice", "range") or (kind == "range" and not values[0] <= values[1]):
            raise ValueError("push must be ('choice', values) or ('range', (lo, hi))")
        for lo, hi in (self.rest, self.a0_push, self.gap) + ((self.settle,) if self.settle else ()):
            if not 1 <= lo <= hi:
                raise ValueError("ranges must satisfy 1 <= lo <= hi")
        if self.amp is not None:
            if self.settle is None:
                raise ValueError("v1.4 schedules rest after every random push: settle must be set")
            if (self.amp.dims == 1 or self.amp.axis_aligned) and self.threshold_grid:
                raise ValueError("a one-dimensional or axis-aligned amplitude rule has no threshold grid")
            for name, lengths in (("push", _spec_lengths(self.push)), ("a0_push", range(self.a0_push[0], self.a0_push[1]+1)),
                                  ("pulse", range(PULSE[0], PULSE[1]+1)), ("explore", range(EXPLORE[0], EXPLORE[1]+1))):
                if self.weight(_CLASS_OF[name]) > 0. and not self.amp.allowed(lengths):
                    raise ValueError(f"v1.4: no {name} length of this system has an amplitude floor (all dropped)")
            if self.weight("D") > 0.:
                if not self.drive_amp:
                    raise ValueError("v1.4: class D needs drive_amp (allowed periods and their amplitude floors)")
                for P, f in self.drive_amp:
                    if P not in D_PERIODS or not 0. < f <= self.amp.u_hi:
                        raise ValueError(f"v1.4 drive: period {P} must be on D_PERIODS and its floor in (0, u_hi]")
        elif self.drive_amp is not None:
            raise ValueError("drive_amp is a v1.4 rule: set amp too")
        if self.reverse_pair and (self.amp is None or self.threshold_grid):
            raise ValueError("reverse_pair is a v1.4 rule of continuous-magnitude systems: set amp, no threshold grid")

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
    }


SYSTEMS = _systems()

# v1.4 tables (data spec v1.4 §1–2). Floors u_min(L) come from physlaw.learnability.calibrate_u_min on each system's end-point
# corner; they depend on the readout error sigma: V14_SIGMA = learnability.SIGMA_PX = 1.21 px (encoder measurement 2026-12-17;
# 2.3 provisional before). Other v1.4 systems add their rows to _systems_v14 (never to _systems: the v1.3 table is a
# registered random sequence).
V14_SIGMA = 1.21


def _floors(pairs, upto: int = 32) -> dict:
    """{L: floor} from ((L_from, floor), ...): each floor holds from its L_from to the next entry's L_from - 1 (last: to upto)."""
    out = {}
    for (a, f), nxt in zip(pairs, list(pairs[1:])+[(upto+1, None)]):
        out.update({L: f for L in range(a, nxt[0])})
    return out


# Double well: hard rule "every action segment visible" (Jerry 2026-12-17 14:18 UTC): tools/dset_v14_visible.py calibrate at
# sigma = V14_SIGMA, production vector field, end-point corner (drive 3, a1 1.6, k_y 2.5), 100 % of 400 draws >= 3 sigma, x 1.2,
# rounded up to 0.01; then rechecked segment by segment on fresh seeds (0 of 16768 full-window segments below 3 sigma).
# reference/physlaw/v14_floors.json holds this table, the 1.2 / 1.6 / 2.3 tables and the rechecks. Lengths 17-32 measured at 24
# and 32, equal to L = 16. (Before: 95 % on the worst-10 % corner at sigma 2.3: 0.29 / 0.20 / 0.18 / 0.17 / 0.16.)
# V14-new scenes: tables and rechecks in reference/physlaw/v14_new_calibration.json (tools/v14_new_learnability.py).
V14_FLOORS = {
    "double_well": _floors(((1, .22), (2, .16), (3, .14))),
    # Pendulum, one-dimensional torque (Jerry 2026-12-17 15:22 UTC, visibility audit card 2; drive range [0.2, 0.6], his ~16:12 UTC
    # card, option B): tools/dset_v14_pendulum.py calibrate at sigma = V14_SIGMA, production vector field
    # second_order.PendulumTorque.field, end-point corner (drive 0.2, g_over_l 1.3, damping 0.2), 100 % of 400 draws >= 3 sigma,
    # x 1.2, rounded up to 0.01; rechecked on fresh seeds (0 of 3051 full-window segments below 3 sigma). No length dropped.
    # reference/physlaw/v14_floors.json "pendulum" (the planar-force rule before it: "pendulum_old_rule").
    "pendulum": _floors(((1, .36), (2, .18), (3, .14), (4, .10), (5, .09), (6, .08), (8, .06))),
    # V14-new scenes (Jerry 2026-12-17 15:23 / 15:36 UTC rule; tools/v14_new_learnability.py calibrate100 + final_row): sigma
    # 1.21, end-point corner (every coefficient at its high edge), 100 % of 500 draws >= 3 sigma, x 1.2, rounded up to 0.01,
    # lengths whose floor exceeds 0.5 dropped. Wall-blocked draws (Jerry 16:03: rejected after generation) leave the share
    # magnitude by magnitude: a disc within 3 px of a wall, the push invisible with walls and visible in free space (Codex
    # V14-new P2-1 fix, 2026-12-18). Rechecked segment by segment with the repository integrator (0 failures; reference/physlaw/
    # v14_new_calibration.json). Projectile at G0 = 3 (gain card option A, Jerry 2026-12-17 16:39 UTC): 1-tick pushes dropped
    # (raw floor 0.42 / none / 0.47 on three draw seeds, over 0.5 after x 1.2); non-monotonic in L (a push ending at a floor
    # bounce).
    "projectile": _floors(((2, .36), (3, .22), (4, .28), (5, .15), (6, .20), (7, .16), (8, .15), (9, .09), (10, .08), (14, .06),
                           (15, .05), (24, .04), (32, .03))),
    # spring oscillator: a 1-tick push never reaches 3 sigma for every draw at 0.5 and is dropped
    "spring_oscillator": _floors(((2, .33), (3, .23), (4, .17), (5, .15), (6, .12), (7, .11), (8, .10), (9, .09), (11, .08),
                                  (14, .06))),
    # open chain: 1-tick pushes on the end disc of a heavy, stiff, damped chain are dropped; 2-4 kept (B pulses 2-4). Draws whose
    # batched history interpenetrates are not used (Codex P3; none at the corner).
    "open_chain": _floors(((2, .48), (3, .33), (4, .26), (5, .21), (6, .18), (7, .17), (8, .15), (9, .14), (11, .16), (13, .15),
                           (14, .14), (15, .12), (16, .11), (24, .09), (32, .06))),
}
# rest after a push (Jerry 2026-12-17 11:01 UTC): settle = p75-p90 of the measured unfold time (ticks after the push end until the
# counterfactual difference changes by < sigma per tick on two consecutive ticks; learnability.settle_times, sigma = V14_SIGMA).
# Double well: 10-14 at sigma 1.21 (7-10 at the provisional 2.3; a smaller sigma waits longer for the last sigma of change)
# (the response peaks at the push end, t_peak = 0; the old "back within f" time is undefined when a push
# moves the state to the other well, which is the common case at drive [3, 12]). A rests and B gaps use the same range ("EAB").
# Pendulum: 10-14 = p75-p90 of the first peak of the counterfactual difference after the push end (the response has unfolded
# once; a light-damped pendulum keeps ringing, so "settled" is not reachable). Same range for A rests and B gaps.
# Pendulum (torque, drive [0.2, 0.6]): 11-17 = p75-p90 of t_first_peak at sigma 1.21 (10-14 under the planar force).
V14_SETTLE = {"double_well": (10, 14), "pendulum": (11, 17),
              # V14-new (p75-p90 at sigma = V14_SIGMA, tools/v14_new_learnability.py): projectile = ticks after the push end until
              # the difference reaches 3 sigma (1-4 at G0 = 3) (a push leaves a lasting velocity difference, so it never "unfolds"); spring
              # oscillator = first peak; open chain = first peak of the spring-length difference (a push also moves and spins the
              # free chain, so the position difference keeps growing)
              "projectile": (1, 4), "spring_oscillator": (8, 10), "open_chain": (4, 5)}

# V14-split: the five puck scenes split off forced_bodies (physlaw.textbook_m2, gains / ranges textbook_m2.ACTIVE = "C4").
# Floors (Jerry 2026-12-17 15:22 UTC rule, visibility audit section 2 item 1): tools/v14_split_calibrate.py --endpoint on the
# endpoint corner (gamma, mu, mu_s/mu_k and, newton, m0 exactly at their training maxima), 1000 draws, 100 % >= 3 sigma, times a
# 1.2 margin (self-decided within 1.1-1.2), rounded up to 0.01, at sigma = PUCK_SIGMA. Tilt scenes share one table (a = G0 u),
# push scenes another (a = F0 u / m0; the pushed puck decides). Measured at L = 1-16, 24, 32; L = 17-23 use the L = 16 floor,
# 25-31 the L = 24 floor. Recorded in reference/physlaw/v14_split_calibration.json (test: rows == calibration).
# Pushes of 1 tick (tilt) and 1-2 ticks (push) never reach 3 sigma for every draw and are dropped; a class with no length left
# would give its weight to A (dset_v14_core.build_row rule; every class keeps a length, newton B keeps 3-4 tick pulses).
# Settle 6-12 (self-decided, provisional): a puck without dissipation never "settles" (its displacement difference keeps
# growing), so the rest is the forced_bodies A release range, long enough for every allowed push to show >= 3 sigma (the floors
# include 16 ticks after the push). A rests and B gaps use the same range.
# PUCK_SIGMA: measured readout error 2026-12-17 15:23 UTC (slow pendulum 1.21 px, double well 1.08 px); the larger one until
# V14-core writes the formal V14_SIGMA into the spec (the 1.08 and 2.3 tables are in the reference file).
PUCK_SIGMA = V14_SIGMA        # = learnability.SIGMA_PX = 1.21 (V14-core, spec §1)
PUCK_SCENES = ("tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks", "push_one_puck_of_many")
PUCK_SETTLE = (6, 12)
# Every push must move the puck (Jerry 2026-12-17 14:18 UTC): |u| >= the static floor of the coupling, 1.2 x the largest static
# friction over the training corner and the extrapolation draws (textbook_m2.static_floor_of; tests check these values).
# Row floors = max(calibrated 3-sigma floor, static floor).
PUCK_STATIC_FLOOR = {"tilt_pucks": .18, "push_pucks": .31}
V14_FLOORS["tilt_pucks"] = _floors(((2, .41), (3, .28), (4, .22), (5, .18), (6, .16), (7, .15), (8, .14), (9, .12), (10, .11), (13, .10)))
V14_FLOORS["push_pucks"] = _floors(((3, .48), (4, .38), (5, .32), (6, .27), (7, .24), (8, .22), (9, .21), (10, .20), (11, .18), (12, .17), (14, .16)))


def _puck_row(name: str) -> "SystemSchedule":
    """forced_bodies' v1.3 shape (A 8-16 with 6-12 rests, A0 16-32 from rest, B pulses, C, E with rests; static-friction grid)
    under the v1.4 floors of the scene's coupling. A class whose every push length is dropped gives its weight to A."""
    key = "tilt_pucks" if name.startswith("tilt") else "push_pucks"
    fl = {L: max(f, PUCK_STATIC_FLOOR[key]) for L, f in V14_FLOORS[key].items()}
    w = [.30, .20, .25, .10, 0., .15]
    for c, Ls in (("A", range(8, 17)), ("A0", range(16, 33)), ("B", range(PULSE[0], PULSE[1]+1)),
                  ("E", range(EXPLORE[0], EXPLORE[1]+1))):
        if not any(L in fl for L in Ls):
            w[0] += w[CLASSES.index(c)]; w[CLASSES.index(c)] = 0.
    return SystemSchedule(tuple(w), ("range", (8, 16)), PUCK_SETTLE, (16, 32), threshold_grid=True, a0_rest_start=True,
                          settle=PUCK_SETTLE, gap=PUCK_SETTLE, amp=AmplitudeRule(fl))


# ———— M1 oscillator network (segment V14-m1-visibility; project folder unified-plan/physics-dataset/v14-m1/) ————
# Jerry 2026-12-17 14:18 UTC: every push must visibly change the motion; 15:23 UTC card, option B: gamma upper end 0.4 -> 0.1
# (mechanics.OscillatorNet.v14()). Line: removing one push moves some body by >= 3 sigma within the push and 16 ticks after,
# for 100 % of pushes on the endpoint corner (all masses 2, k = 4 k_a, gamma 0.1), floors with a margin M1_MARGIN.
# M1_RESPONSE[L]: smallest peak (px per unit |u|) of a push of length L over 160 corner geometries (40 per topology, the
# held-out quad and braced pentagon included: one table for every topology, self-chosen) x 72 directions, by superposition of
# the real model's impulse responses (tools/v14_m1_check.py calibrate; superposition error measured there). The extrapolation
# masses [2, 3] are not in the calibration (self-chosen; they need about one length step more).
# M1_DRIVE_RESPONSE[P]: the same for removing a whole class-D drive of period P started at the latest onset (tick 8), worst
# of 72 directions x 24 phases; window: onset .. horizon (self-chosen: the drive is one action, not one segment per tick).
M1_MARGIN = 1.2            # = learnability.CAL_MARGIN (V14-core 187a1c9): floors x 1.2, rounded up to 0.01, 100 % on the corner
# px per unit |u|, rounded down to 0.01 (tools/v14_m1_check.py calibrate, 40 corner geometries per topology; the pentagon is the
# smallest at every length; superposition error at floor-level magnitudes in the tool's `superposition` output)
M1_RESPONSE = {1: 1.85, 2: 3.81, 3: 5.51, 4: 7.2, 5: 8.7, 6: 10.25, 7: 12.05, 8: 14.02, 9: 16.0, 10: 17.92, 11: 19.69,
               12: 21.49, 13: 23.27, 14: 25.12, 15: 27.05, 16: 29.04, 17: 31.09, 18: 33.07, 19: 34.95, 20: 36.77,
               21: 38.63, 22: 40.59, 23: 42.62, 24: 44.68, 25: 46.68, 26: 48.6, 27: 50.5, 28: 52.44, 29: 54.45, 30: 56.43,
               31: 58.43, 32: 60.43, 33: 62.42, 34: 64.39, 35: 66.39, 36: 68.39, 37: 70.35, 38: 72.34, 39: 74.37,
               40: 76.38, 41: 78.38, 42: 80.38, 43: 82.34, 44: 84.31, 45: 86.31, 46: 88.32, 47: 90.33, 48: 92.34}
# whole drive removed, px per unit amplitude, rounded down to 0.001 (worst topology; dumbbell 8.86 at the longest period)
M1_DRIVE_RESPONSE = {4.: 0.523, 4.*2**.5: 1.085, 8.: 1.99, 8.*2**.5: 1.695, 16.: 2.532, 16.*2**.5: 3.612}

# E rests after a push (self-chosen): the v1.3 A release range 8-16. tools/v14_m1_check.py settle (training box, pushes of
# 6-16 ticks): the rigid response (drift and turn of the free-floating net) never settles at gamma = 0 and is visible from the
# first tick; the spring deformation (rigid motion removed) peaks 0 / 2 ticks after the push end at p50 / p75 (18 % show no
# peak within 48 ticks); 8-16 ticks also spans a third to two thirds of the slowest internal period (24 ticks, k_a/2 at m 2).
V14_SETTLE["oscillator_net"] = (8, 16)


def m1_floors(sigma: float | None = None) -> dict:
    """u_min(L) of M1: M1_MARGIN 3 sigma / M1_RESPONSE[L], rounded up to 0.01; a length whose floor exceeds 0.5 is dropped."""
    sigma = V14_SIGMA if sigma is None else float(sigma)
    out = {}
    for L, r in sorted(M1_RESPONSE.items()):
        f = math.ceil(M1_MARGIN*3.*sigma/r*100.-1e-9)/100.
        if f <= .5:
            out[L] = f
    return out


def m1_drive_floors(sigma: float | None = None) -> tuple:
    """((period, floor), ...) of the M1 drive (class D), periods in D_PERIODS order; a period whose floor exceeds 0.5 is dropped."""
    sigma = V14_SIGMA if sigma is None else float(sigma)
    out = []
    for P in D_PERIODS:
        f = math.ceil(M1_MARGIN*3.*sigma/M1_DRIVE_RESPONSE[P]*100.-1e-9)/100.
        if f <= .5:
            out.append((P, f))
    return tuple(out)


def m1_row(sigma: float | None = None) -> "SystemSchedule":
    """The v1.4 M1 row at a readout error sigma (default V14_SIGMA). v1.3 weights except B and D: B's 1-4 tick pulses cannot
    reach 3 sigma on the corner at any |u| <= 0.5, so its 0.15 goes to E; class D keeps the periods that have a drive floor,
    and with none (sigma 1.21: the best period needs 1.21 > 0.5 on the pentagon) its 0.10 goes to A (B self-chosen;
    dropping D decided by Jerry, 2026-12-17 16:39 UTC card). A push lengths {8, 12, 16, 24}, E pushes 1-16 and A0 pushes
    24-48 keep the lengths that have a floor at this sigma; A releases 8-16 as v1.3; E rests settle.
    reverse_pair (option B, Jerry 2026-12-18 09:41 UTC card): every second push is set to the reverse impulse of the one before
    it. The cancellation is partial when the floor or the sqrt(0.5) cap clips the reverse push (e.g. a 48-tick push at 0.5
    followed by an 8-tick one leaves 20 tick x u) and an odd last push has no partner, so the net still drifts, less: training-box
    wall share 51.7 % -> 27.7 % (ids 90000-90299, analysis) and 57.7 % -> 34.3 % (ids 70000-70299, verification). Floors and
    coefficient ranges as without it."""
    st = V14_SETTLE["oscillator_net"]
    drive = m1_drive_floors(sigma)
    w = (.35, .10, 0., .15, .10, .30) if drive else (.45, .10, 0., .15, 0., .30)
    return SystemSchedule(w, ("choice", (8, 12, 16, 24)), (8, 16), (24, 48), a0_rest_start=True, settle=st, gap=st,
                          amp=AmplitudeRule(m1_floors(sigma)), drive_amp=drive or None, reverse_pair=True)

# ———— collision system (segment V14-collide-table; re-check: project folder unified-plan/physics-dataset/v14-collide/) ————
# Physics knobs of the v1.4 collision rows (Jerry 2026-12-17 13:29 UTC card, option "tilt up + donor threshold 0.4": the smallest
# multipliers with which every exam category of M3 passes 90 % at the readout error). Recomputed 2026-12-17 ~16:00 UTC at the
# measured sigma = V14_SIGMA (1.21 px) with tools/v14_collide_check.py (the first values, g0 2.8 and speeds U[6, 10], were set at
# the provisional 2.3). Only this block changes when sigma moves: the floors below follow sigma and g0 / drive, collisions
# protocol "v1.4" reads g0 and speed, second_order.BouncingBalls.v14() reads v0_scale. drive / drag are the training ranges of
# the v1.4 bouncing balls (their extrapolation ranges and the PRAND wiring are left to the v1.4 dataset-string integration).
V14_PHYSICS = {
    # M3: table tilt g0 0.7 -> 1.4 px/tick^2 (x2; x1.5 gives response H8 0.82); aimed contact speeds kept at U[3, 7] px/tick
    "unequal_collisions": {"g0": 1.4, "speed": (3., 7.)},
    # bouncing balls: drive [0.4, 2.5] -> [1, 2.5] (log scale), drag [0, 0.6] -> [0, 0.15], initial velocity unchanged (x1)
    "bouncing_balls": {"drive": (1., 2.5), "drag": (0., .15), "v0_scale": 1.},
}
V14_FLOOR_MIN = .03          # smallest floor of the collision rows (self-chosen)
V14_FLOOR_MARGIN = 1.2       # calibration rule of 2026-12-17 15:22 UTC: 100 % of end-corner segments >= 3 sigma, times 1.2
# M3 wall-loss factor kappa_L: lower envelope (rounded down) of response / free-flight response over 4000 trajectories at g0 1.4
# (every full segment, two seeds blocks); M3 has no coefficient corner (the tilt acts alike on every disc): (up to L, kappa)
M3_KAPPA = ((4, .6), (8, .5), (16, .25), (32, .15))
# bouncing balls: smallest response / (amplitude x drive) per push length on the end corner (drive at its low end, drag at its
# high end, restitution at its low end), measured with BB_FLOOR_DRIVE and the drag range above; floor = margin x 3 sigma /
# (drive_lo x BB_FLOOR_RAW[L]); lengths not listed use the smallest listed envelope
# (end corner, ids 30000-30399 with floors 0.01 and the fresh-seed check ids 30400-30999 with the registered floors, pooled
# minimum per length). Response is not linear in the amplitude near walls. One segment is left out of the envelope: id 30878,
# L = 6, |u| 0.49, response 2.5 px (ball 0 pushed into a wall: no amplitude <= 0.5 reaches 3 sigma, so raising the floor cannot
# fix it); such wall-pinned pushes are counted apart by the check. Lengths 17-32 (A0 pushes, few samples) use L = 16 (self-chosen).
BB_FLOOR_RAW = {1: 12.78, 2: 25.73, 3: 26.03, 4: 22.97, 5: 66.60, 6: 57.83, 7: 62.19, 8: 33.94, 9: 26.01, 10: 60.88,
                11: 19.51, 12: 37.81, 13: 34.75, 14: 26.04, 15: 75.53, 16: 48.17}
BB_FLOOR_RAISE = {}          # {L: k}: floor x 1.1^k after the fresh-seed check (filled by the check, below)


def _ceil01(x: float) -> float:
    """Round a floor up to 0.01 (as V14_FLOORS); 1e-9 guards against x = k/100 landing a hair above k/100 in floating point."""
    return math.ceil(x*100.-1e-9)/100.


def m3_floors(sigma: float | None = None, g0: float | None = None, upto: int = 32) -> dict:
    """u_min(L) of M3 (every scene): a tilt g0 |u| held L ticks moves every disc by g0 |u| L (L/2 + 16) px by 16 ticks after
    the push (free flight); walls cut that by kappa_L. Floor = margin x 3 sigma / (kappa_L g0 L (L/2 + 16)), at least
    V14_FLOOR_MIN, rounded up to 0.01; a length whose floor exceeds 0.5 is dropped. Defaults: V14_SIGMA, V14_PHYSICS g0."""
    sigma = V14_SIGMA if sigma is None else float(sigma)
    g0 = V14_PHYSICS["unequal_collisions"]["g0"] if g0 is None else float(g0)
    out = {}
    for L in range(1, upto+1):
        kappa = next(k for top, k in M3_KAPPA if L <= top)
        f = _ceil01(max(V14_FLOOR_MIN, V14_FLOOR_MARGIN*3.*sigma/(kappa*g0*L*(L/2.+16.))))
        if f <= .5:
            out[L] = f
    return out


def bb_floors(sigma: float | None = None, drive_lo: float | None = None, upto: int = 32) -> dict:
    """u_min(L) of the bouncing balls: margin x 3 sigma / (drive_lo x BB_FLOOR_RAW[L]) x 1.1^BB_FLOOR_RAISE[L], at least
    V14_FLOOR_MIN, rounded up to 0.01; lengths above 16 use L = 16; a floor above 0.5 drops the length. Defaults:
    V14_SIGMA and the V14_PHYSICS drive low end. The envelope was measured at drag <= 0.15 and restitution 0.6: a
    different drag range needs a new calibration, not this scaling."""
    sigma = V14_SIGMA if sigma is None else float(sigma)
    drive_lo = V14_PHYSICS["bouncing_balls"]["drive"][0] if drive_lo is None else float(drive_lo)
    out = {}
    for L in range(1, upto+1):
        raw = BB_FLOOR_RAW[min(L, 16)]
        f = _ceil01(max(V14_FLOOR_MIN, V14_FLOOR_MARGIN*3.*sigma/(drive_lo*raw)*1.1**BB_FLOOR_RAISE.get(L, 0)))
        if f <= .5:
            out[L] = f
    return out


# ———— rotation system (segment V14-rotation; project folder unified-plan/physics-dataset/v14-rotation/) ————
# Floors: tools/v14_rotation_calibrate.py on the end-point corner with the production models (physlaw.rotation_scenes), sigma =
# V14_SIGMA, 100 % of the draws >= 3 sigma, x 1.2 (learnability.CAL_MARGIN), rounded up to 0.01, lengths above 0.5 dropped;
# rechecked segment by segment by the post-generation acceptance (reference/physlaw/v14_rotation_calibration.json).
# Wheel (end-point corner I 3, gamma 0.06; the response is linear and state-independent, 500 draws agree): 1-tick torques never
# reach 3 sigma at 0.5 and are dropped; L 17-23 use the L = 16 floor and 25-31 the L = 24 floor (the floor falls with L).
V14_FLOORS["fixed_axis_wheel"] = _floors(((2, .31), (3, .21), (4, .16), (5, .12), (6, .10), (7, .09), (8, .08), (9, .07),
                                          (10, .06), (12, .05), (14, .04), (24, .03), (32, .02)))
# Incline (two end-point corners beta 1, m 2, mu_s 0.4 / 0.05, the larger floor kept; axis-aligned segments, the weaker axis
# kept): 1-3-tick pushes are unreachable at 0.5 for some draws and dropped. Draws with an end stop inside the push window are
# not calibrated (a stop can hide any push; the acceptance rejects such trajectories); 26-87 % of the draws, rising with L.
# Non-monotonic in L (14 above 12-13; draw noise, kept as measured; an earlier run with moving A0 starts in the reference
# file as a seed check). L 17-23 use the L = 16 floor and 25-31 the L = 24 floor.
V14_FLOORS["rolling_incline"] = _floors(((4, .42), (5, .40), (6, .32), (7, .25), (8, .20), (9, .19), (10, .16), (11, .15),
                                         (12, .11), (14, .12), (15, .07), (24, .04), (32, .03)))
# settle (tools/v14_rotation_calibrate.py settle, 1000 draws, |u| 0.35): t_line = ticks after the push end until the difference
# reaches 3 sigma (the projectile's measure: a torque leaves a lasting spin difference), p75-p90. Wheel 6-10 (p50 1, censored
# 0.1 %); incline 8-17 (p50 2, censored 4.5 %: 1-2-tick pushes against a stop or below reach).
V14_SETTLE["fixed_axis_wheel"] = (6, 10)
V14_SETTLE["rolling_incline"] = (8, 17)

V14_FLOORS["unequal_collisions"] = m3_floors()
V14_FLOORS["bouncing_balls"] = bb_floors()
# rests (re-check, self-chosen): E rests and B gaps after a push; the A releases keep their v1.3 range (4-12 ticks, both rows)
V14_SETTLE["unequal_collisions"] = (12, 16)
V14_SETTLE["bouncing_balls"] = (8, 12)


def _systems_v14() -> dict:
    """v1.4 rows. Order of weights: A, A0, B, C, D, E.
    Double well: class C dropped (a free double well sits at a well bottom before tick 32: 0 % of its exam windows move
    10 sigma at any sigma); its 0.10 goes to A. Push lengths, A0 lengths as v1.3; weak tier gone; floors above."""
    st = V14_SETTLE
    return {
        "oscillator_net": m1_row(),
        "double_well": SystemSchedule((.45, .10, .15, 0., 0., .30), ("range", (8, 16)), st["double_well"], (16, 32),
                                      threshold_grid=True, settle=st["double_well"], gap=st["double_well"],
                                      amp=AmplitudeRule(V14_FLOORS["double_well"])),
        # pendulum: v1.3 weights and push lengths; one-dimensional torque u = (tau, 0) (dims=1: no corner tier, sign +-1)
        "pendulum": SystemSchedule((.30, .10, .15, .20, 0., .25), ("choice", (8, 12, 16)), st["pendulum"], (16, 32),
                                   settle=st["pendulum"], gap=st["pendulum"],
                                   amp=AmplitudeRule(V14_FLOORS["pendulum"], dims=1)),
        **{name: _puck_row(name) for name in PUCK_SCENES},
        # V14-new rows (tools/v14_new_learnability.py ROW_SHAPE, self-chosen): GENERIC weights; the projectile's A pushes 4-12 and
        # A0 pushes 8-16 (a long constant acceleration throws the ball into the walls); B pulses keep 2-4 (1 dropped by the
        # floors) for all three
        "projectile": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (4, 12)), st["projectile"], (8, 16),
                                     settle=st["projectile"], gap=st["projectile"], amp=AmplitudeRule(V14_FLOORS["projectile"]),
                                     upward=True),
        "spring_oscillator": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (8, 16)), st["spring_oscillator"], (16, 32),
                                            settle=st["spring_oscillator"], gap=st["spring_oscillator"],
                                            amp=AmplitudeRule(V14_FLOORS["spring_oscillator"])),
        "open_chain": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (8, 16)), st["open_chain"], (16, 32),
                                     settle=st["open_chain"], gap=st["open_chain"], amp=AmplitudeRule(V14_FLOORS["open_chain"])),
        # M3 (one row for two_disc, wall_return, three_disc, spin_friction and the held-out many_disc): v1.3 weights, push and
        # A0 lengths and A releases (4-12); E rests and B gaps 12-16; floors m3_floors(). Runs under collisions protocol "v1.4"
        # (tilt and contact speeds from V14_PHYSICS); the prefix aim and the stream-21 suffix are unchanged.
        "unequal_collisions": SystemSchedule((.35, .05, .10, .30, 0., .20), ("range", (8, 16)), (4, 12), (16, 32),
                                             settle=st["unequal_collisions"], gap=st["unequal_collisions"],
                                             amp=AmplitudeRule(V14_FLOORS["unequal_collisions"])),
        # rotation system (V14-rotation, self-chosen shape): GENERIC weights; A pushes 4-12 and A0 pushes 8-16 as the projectile
        # (a long constant torque spins the wheel up past the aliasing-free speed, a long push runs the cylinder into a stop);
        # the incline has no class B (self-chosen as M1: its 1-4 tick pulses need floors of 0.36-0.49 on the corner and were
        # the most rejected segments in the design runs), its 0.15 goes to E;
        # the wheel's action is one-dimensional (dims=1: motor torque on u_x, like the pendulum); the incline's segments are
        # axis-aligned (a push or a motor torque, never both: a mixed direction cancels in rolling, rotation_scenes)
        "fixed_axis_wheel": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (4, 12)), st["fixed_axis_wheel"], (8, 16),
                                           a0_rest_start=True, settle=st["fixed_axis_wheel"], gap=st["fixed_axis_wheel"],
                                           amp=AmplitudeRule(V14_FLOORS["fixed_axis_wheel"], dims=1)),
        "rolling_incline": SystemSchedule((.30, .10, 0., .20, 0., .40), ("range", (4, 12)), st["rolling_incline"], (8, 16),
                                          a0_rest_start=True, settle=st["rolling_incline"], gap=st["rolling_incline"],
                                          amp=AmplitudeRule(V14_FLOORS["rolling_incline"], axis_aligned=True)),
        # bouncing balls: the v1.3 GENERIC row (bouncing_balls has no v1.3 row of its own); E rests and B gaps 8-12; bb_floors()
        "bouncing_balls": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (8, 16)), (4, 12), (16, 32),
                                         settle=st["bouncing_balls"], gap=st["bouncing_balls"],
                                         amp=AmplitudeRule(V14_FLOORS["bouncing_balls"])),
    }


SYSTEMS_V14 = _systems_v14()
# Other classical9 scenes (§8.1: time scales measured per scene before generation): pendulum-like starting point, dry run only.
GENERIC = SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (8, 16)), (4, 12), (16, 32))


def schedule_of(system: str, version: str = "v13") -> SystemSchedule:
    """The registered protocol table of a system. version "v13": SYSTEMS (GENERIC for unlisted classical9 scenes, bit-identical
    to DSET3); "v14": SYSTEMS_V14 (data spec v1.4; a system without a v1.4 row raises, there is no generic v1.4 row)."""
    if version == "v13":
        return SYSTEMS.get(system, GENERIC)
    if version == "v14":
        if system not in SYSTEMS_V14:
            raise KeyError(f"{system} has no v1.4 schedule yet (add its row to _systems_v14 with a calibrated AmplitudeRule)")
        return SYSTEMS_V14[system]
    raise ValueError(f"unknown schedule version {version!r}")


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
    if sched.amp is not None:
        return _draw_phase_v14(g, phase, sched)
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


_PUSH_LENGTHS = {"push": lambda sc: _spec_lengths(sc.push), "a0_push": lambda sc: range(sc.a0_push[0], sc.a0_push[1]+1),
                 "pulse": lambda sc: range(PULSE[0], PULSE[1]+1), "explore_push": lambda sc: range(EXPLORE[0], EXPLORE[1]+1)}


def _draw_phase_v14(g, phase: str, sched: SystemSchedule):
    """v1.4 (sched.amp set): push lengths only from the lengths that have a floor (uniform over them; one integer), then the
    value from draw_value_v14 (floor of that length). Zero phases as in v1.3; E always rests settle ticks after a push."""
    zero = np.zeros(2)
    if phase in _PUSH_LENGTHS:
        lengths = sched.amp.allowed(_PUSH_LENGTHS[phase](sched))
        L = int(lengths[int(g.integers(len(lengths)))])
        u, tier = draw_value_v14(g, L, sched.amp, sched.threshold_grid)
        return L, u, tier
    if phase == "release":
        return _int(g, *sched.rest), zero, None
    if phase == "release_start":
        return _int(g, 0, sched.rest[1]), zero, None
    if phase == "gap":
        return _int(g, *sched.gap), zero, None
    if phase == "gap_start":
        return _int(g, 0, sched.gap[1]), zero, None
    if phase == "settle":
        return _int(g, *sched.settle), zero, None
    if phase == "settle_start":
        return _int(g, 0, sched.settle[1]), zero, None
    raise ValueError(f"v1.4 schedule has no phase {phase}")


_NAMES = {"release_start": "release", "gap_start": "gap", "settle_start": "settle"}


def _periodic(g, cls, sched, horizon, start=0, first=None):
    """Segments of A / A0 / B / E from tick `start` until past the horizon. first = phase to begin with (None: the class's own
    first phase); after that the phases alternate by NEXT_PHASE."""
    phase = _first(cls, sched) if first is None else first
    segs, t = [], start
    while t < horizon:
        L, u, tier = _draw_phase(g, phase, sched)
        if L > 0:
            name = _NAMES.get(phase, phase)
            if sched.amp is not None and t+L > horizon and tier is not None:
                u, tier, name = _fit_tail(u, tier, name, horizon-t, sched)
            segs.append(Segment(t, min(t+L, horizon), t+L, name, tuple(float(x) for x in u), tier))
            t += L
        phase = NEXT_PHASE[phase]
    return segs


def _fit_tail(u, tier, name, a, sched):
    """v1.4 push cut at the horizon to a < L ticks (Codex V14-core P1): the floor is that of the length actually inside the
    trajectory. Length a allowed: magnitude raised to floor(a) if below it (direction kept; threshold systems: the smallest
    main-grid value >= floor(a)); a not allowed (dropped length): the tail becomes the following zero phase. No extra draws,
    so the random consumption is unchanged. -> (u, tier, phase name)."""
    rule = sched.amp
    if a not in rule.lengths:
        return np.zeros(2), None, NEXT_PHASE[name]
    lo, r = rule.floor(a), float(np.hypot(*u))
    if r >= lo-1e-12:
        return u, tier, name
    if sched.threshold_grid:
        lo = min(v for v in (round(k*V14_GRID_STEP, 10) for k in range(1, int(round(rule.u_hi/V14_GRID_STEP))+1))
                 if v >= lo-1e-12)
    return np.asarray(u)*(lo/r), tier, name


def _reverse_pairs(segs: list, sched: "SystemSchedule") -> tuple[list, list]:
    """Reverse pairing (M1 v1.4, option B of 2026-12-17): the non-zero pushes of a trajectory are taken in order and paired
    (1st, 2nd), (3rd, 4th), ...; the second of each pair gets the reverse impulse of the first, -u1 * L1 / L2 (L = ticks inside
    the trajectory), its magnitude clipped to [floor(L2), sqrt(0.5)] and its components to [-0.5, 0.5] (so a clipped pair
    leaves a residual impulse; an odd last push has no partner). Length, start and phase of every segment are kept, so the
    floors and the visibility calibration are those of the independent draw. No draws: the random consumption is unchanged.
    The tier of a replaced value is 2 (corner) when its magnitude exceeds 0.5, else 0. -> (segments, replaced indices)."""
    pushes = [i for i, s in enumerate(segs) if any(s.value)]
    out, replaced = list(segs), []
    for k in range(1, len(pushes), 2):
        a, b = out[pushes[k-1]], out[pushes[k]]
        La, Lb = a.end-a.start, b.end-b.start
        v = -np.asarray(a.value)*La/Lb
        r = float(np.hypot(*v))
        r2 = min(max(r, sched.amp.floor(Lb)), math.sqrt(.5))
        v = np.clip(v*(r2/r), -.5, .5)
        tier = 2 if r2 > .5 else 0
        out[pushes[k]] = Segment(b.start, b.end, b.natural_end, b.phase, tuple(float(x) for x in v), tier)
        replaced.append(pushes[k])
    return out, replaced


def generate(system: str, g: np.random.Generator, horizon: int = HORIZON, cls: str | None = None,
             version: str = "v13") -> Schedule:
    """One trajectory's schedule from the action stream g: first the class (one uniform), then the class protocol.
    cls forces the class (experiment groups, the action bank's stratified draw); the class uniform is still consumed.
    version: "v13" (default, the registered DSET3 sequence) or "v14" (SYSTEMS_V14, data spec v1.4)."""
    sched = schedule_of(system, version)
    c = g.random()
    if cls is None:
        cum = np.cumsum(sched.weights)
        cls = CLASSES[min(int(np.searchsorted(cum, c, side="right")), len(CLASSES)-1)]
    elif cls not in CLASSES:
        raise ValueError(f"class must be one of {CLASSES}")
    if sched.weight(cls) == 0. and cls == "D":
        raise ValueError(f"{system}: class D is not used")
    if cls == "D" and sched.amp is not None and not sched.drive_amp:
        raise ValueError("class D (periodic drive, M1) has no v1.4 amplitude rule in this row")
    meta = {"version": version} if version != "v13" else {}
    if sched.amp is not None and sched.amp.dims == 1:
        meta["action_dims"] = 1                                # one-dimensional action (u_y = 0): recorded in the manifest
    if sched.amp is not None and sched.amp.axis_aligned:
        meta["axis_aligned"] = True                            # one axis per segment (V14-rotation incline)
    if cls == "C":
        return Schedule(cls, horizon, [Segment(0, horizon, horizon, "free", (0., 0.))], meta=meta)
    if cls == "D":
        t0 = _int(g, *D_START)
        if sched.amp is not None:                  # v1.4 (M1): period uniform over the allowed ones, amplitude above its floor
            P, lo = sched.drive_amp[int(g.integers(len(sched.drive_amp)))]
            phi = g.uniform(0., 2*math.pi)
            u, tier = draw_value_floor(g, lo, sched.amp.u_hi)
        else:
            P = D_PERIODS[int(g.integers(len(D_PERIODS)))]
            phi = g.uniform(0., 2*math.pi)
            u, tier = draw_value(g, False)
        amp = float(np.hypot(*u)); e = u/amp
        segs = [Segment(0, t0, t0, "release", (0., 0.))] if t0 > 0 else []
        for t in range(t0, horizon):
            val = np.clip(amp*math.cos(2*math.pi*(t-t0+.5)/P+phi)*e, -.5, .5)
            segs.append(Segment(t, t+1, t+1, "drive", tuple(float(x) for x in val)))
        return Schedule(cls, horizon, segs, {"t0": t0, "period": P, "phase": float(phi), "amplitude": amp,
                                              "direction": tuple(float(x) for x in e), "tier": tier}, meta=meta)
    segs = _periodic(g, cls, sched, horizon)
    if sched.upward:          # Jerry 2026-12-17 15:23 UTC (visibility audit card 3): projectile pushes only sideways or up
        segs = [replace(s, value=(s.value[0], abs(s.value[1]))) for s in segs]
    if sched.reverse_pair:
        segs, replaced = _reverse_pairs(segs, sched)
        meta = {**meta, "reverse_pair": replaced}
    return Schedule(cls, horizon, segs, meta=meta)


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


def continue_protocol(system: str, cls: str, previous: Segment, g: np.random.Generator, horizon: int = HORIZON,
                      version: str = "v13") -> list:
    """Segments that continue a periodic protocol after `previous` (whose natural end is the start), drawn from an independent
    stream g (M3 suffix, §3.4 item 3: same class, same protocol, new stream). The phase that follows `previous` is the class's
    own next phase (push after release, gap after pulse, …)."""
    if cls == "C":
        return [Segment(previous.natural_end, horizon, horizon, "free", (0., 0.))] if previous.natural_end < horizon else []
    if cls == "D":
        raise ValueError("class D has no suffix protocol (M1 only; M3 does not use D)")
    after = NEXT_PHASE[previous.phase]
    return _periodic(g, cls, schedule_of(system, version), horizon, previous.natural_end, after)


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

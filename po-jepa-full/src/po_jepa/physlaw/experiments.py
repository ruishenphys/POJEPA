"""Dataset revision v1.3 (r10) §4 and §4b: id blocks (seed table), controlled experiment groups G1 / G2a–d / G3, the registered
readout-residual subsets and the intervention action bank. Pure bookkeeping on ids, coefficient levels and action transforms;
the simulators consume the members (physlaw models for M1–M3, the main-scene simulators for the double well and the pendulum).

Seed table (r10 §4b "种子分配表"): every block is a range of trajectory ids inside one system's entropy namespace
[1703, 1000 + system index, id, stream]; blocks never overlap (tests/test_dset3_schedule.py). The ids of the main dataset
(0–1999) keep their meaning; everything new lives above 10000, so no existing dataset string or SHA changes.

Experiment groups (r10 §4): 120 groups, 5 members each, ids 20000–20599 (member id = 20000 + 5 group + k).
  G1  60 groups: one declared coefficient at 5 levels; initial values, actions, appearance and every other coefficient are the
      base member's. Levels: quantiles {0.1, 0.3, 0.5, 0.7, 0.9} of the training range on the sampling scale; a coefficient with an
      exact-zero share uses {0} + quantiles {0.125, 0.375, 0.625, 0.875} of its non-zero range. Held-out level by group:
      group % 3 = 0: middle level (interpolation), 1: lowest (low extrapolation), 2: highest (high extrapolation).
  G2a 20 groups: after the prediction start s = 32 every action is multiplied by {0, 0.25, 0.5, 0.75, 1}; fit {0.25, 0.5, 0.75},
      hold out 1.0 (extrapolation) and 0 (zero-action boundary), scored apart.
  G2b 10 groups: after s every non-zero action is rotated by {0, 72, 144, 216, 288} degrees plus a base angle; magnitudes above
      0.5 are clamped to 0.5 for all five members (rotations then stay inside the square, P1-03).
  G2c  5 groups: after s a single push (amplitude, direction from the base stream, 4 ticks) starts at s + {0, 3, 6, 9, 12};
      zero elsewhere after s (inside [s, s + 16), P1-04). Exploratory (< 10 test groups).
  G2d  5 groups: after s a single push starting at s + 2 lasting {2, 4, 6, 8, 12} ticks; zero elsewhere. Exploratory.
  G3  20 groups: the base member's coefficients; initial values, protocol class and actions from each member's own id.
      Fit on members 0–2, test on 3–4.
Splits by lineage (P0-07): a group's members, branches and derived pieces share its split. Split per kind (self-decided, r10
gives no proportions): test = min(n, max(10, ceil(0.3 n))) groups, validation = round(0.1 n) of the rest, the remainder train
(G2b: all 10 groups test; G2c, G2d: 2 test, 3 train, exploratory).
"""
from dataclasses import dataclass, field
import hashlib
import math

import numpy as np

from . import schedule as S

# ———————————————————— seed table ————————————————————
BLOCKS = {
    "train": range(0, 1600),
    "validation": range(1600, 1800),
    "test": range(1800, 2000),
    "certification_legacy": range(2000, 4000),          # core.CERTIFICATION_IDS (DSET2 scene certification)
    "independent_certification": range(10000, 12000),   # r8: data-level gates S1, S2, S5, S6, event minimums (simulation only)
    "exam_check": range(12000, 12200),                  # §4b item 1: 验卷集, 200 per scene, never trained / selected / scored
    "action_bank": range(13000, 14000),                 # §4b item 2: intervention action bank (actions only)
    "experiment_groups": range(20000, 20600),           # §4: 120 groups x 5
    "dry_run": range(30000, 32000),                     # preview set of the S0–S8 dry run (tunable, looked at repeatedly)
    "unaimed_m3": range(40000, 40200),                  # §3.4 item 5: M3 trajectories with fully random (unaimed) initial values
    "train_extension": range(100000, 200000),           # v1.4 §4: extra training ids when a scene's learning curve asks for
                                                        # more (physlaw.textbook.train_ids); also the training ids of the
                                                        # scenes of a multi-scene generator (textbook.scene_ids)
    # SPLIT-mixed (Jerry 2026-12-20 01:06 UTC, option 丙): a multi-scene generator (M1 oscillator_net, M3 unequal_collisions)
    # draws its scene per trajectory, so each of its scenes takes 1600 / 200 / 200 ids from the generator's split orders;
    # its validation and test orders continue in these blocks after 1600-1799 / 1800-1999 (textbook.split_order). One-scene
    # generators never use them.
    "validation_extension": range(200000, 210000),
    "test_extension": range(210000, 220000),
    "exam_check_extension": range(220000, 230000),   # E2 certification ids of multi-scene generators (CERTIFICATION_EXTENSION)
}
PREDICTION_START = 32                                   # G2 branch point (after the common 32-tick history)


def block_of(trajectory_id: int) -> str:
    for name, r in BLOCKS.items():
        if trajectory_id in r:
            return name
    raise ValueError(f"id {trajectory_id} is in no registered block")


# ———————————————————— experiment groups ————————————————————
KINDS = (("G1", 60), ("G2a", 20), ("G2b", 10), ("G2c", 5), ("G2d", 5), ("G3", 20))
MEMBERS = 5
G1_QUANTILES = (.1, .3, .5, .7, .9)
G1_ZERO_QUANTILES = (.125, .375, .625, .875)
G2A_FACTORS = (0., .25, .5, .75, 1.)
G2B_STEP = 2*math.pi/5
G2C_ONSETS = (0, 3, 6, 9, 12)
G2C_LENGTH = 4
G2D_ONSET = 2
G2D_LENGTHS = (2, 4, 6, 8, 12)
HELD_OUT = ("middle", "lowest", "highest")             # G1 rotation by group % 3

# Coefficients a G1 group may vary, per system (cycled over the groups of that system). Ranges: (lo, hi, log, p_zero).
G1_COEFS = {
    "oscillator_net": ("m0", "m1", "k", "gamma"),
    "forced_bodies": ("m0", "gamma", "mu"),
    "unequal_collisions": ("m1", "loss"),
    "double_well": ("drive", "a1", "k_y", "tilt"),
    "pendulum": ("g_over_l", "damping", "drive"),
    # v1.4 V14-split (physlaw.textbook_m2): only coefficients that act on the frames of the scene
    "tilt_single_puck": ("gamma", "mu"),
    "tilt_many_pucks": ("gamma", "mu"),
    "push_single_puck": ("m0", "gamma", "mu"),
    "push_all_pucks": ("m0", "m1", "gamma", "mu"),
    "push_one_puck_of_many": ("m0", "gamma", "mu"),
}


def _kind_ranges():
    out, g = {}, 0
    for kind, n in KINDS:
        out[kind] = range(g, g+n); g += n
    return out


KIND_GROUPS = _kind_ranges()


def kind_of(group: int) -> str:
    return next(k for k, r in KIND_GROUPS.items() if group in r)


def group_split(group: int) -> str:
    kind = kind_of(group)
    r = KIND_GROUPS[kind]; n = len(r); j = group-r.start
    n_test = min(n, max(10, math.ceil(.3*n))) if n >= 10 else 2
    n_val = round(.1*(n-n_test))
    if j < n-n_test-n_val:
        return "train"
    return "validation" if j < n-n_test else "test"


@dataclass(frozen=True)
class Member:
    system: str
    group: int
    kind: str
    k: int
    id: int
    split: str
    coef_id: int                     # id whose stream 16 gives the coefficients (before the override)
    init_id: int                     # id whose stream 0 gives the initial values / geometry
    action_id: int                   # id whose stream 1 gives the base schedule
    override: dict = field(default_factory=dict)   # G1: {coefficient: level value}
    transform: tuple = ()            # G2: ("scale", f) / ("rotate", angle) / ("onset", t, L) / ("duration", t, L)
    role: str = "member"             # G1: fit / heldout_middle / heldout_lowest / heldout_highest; G2a: fit / heldout_one /
                                     # heldout_zero; G3: fit / test; others: member


def level_values(rng: tuple) -> tuple:
    """5 G1 levels of a coefficient range (lo, hi, log, p_zero)."""
    lo, hi, log, p_zero = rng
    f = (lambda q: math.exp(math.log(lo)+(math.log(hi)-math.log(lo))*q)) if log else (lambda q: lo+(hi-lo)*q)
    if p_zero > 0:
        return (0.,)+tuple(f(q) for q in G1_ZERO_QUANTILES)
    return tuple(f(q) for q in G1_QUANTILES)


def members(system: str, ranges: dict) -> list:
    """All 600 members of a system. ranges: {coefficient: (lo, hi, log, p_zero)} for the G1 coefficients of the system."""
    out = []
    coefs = G1_COEFS[system]
    for group in range(sum(n for _, n in KINDS)):
        kind = kind_of(group); split = group_split(group)
        base = BLOCKS["experiment_groups"].start+MEMBERS*group
        for k in range(MEMBERS):
            mid = base+k
            common = dict(system=system, group=group, kind=kind, k=k, id=mid, split=split)
            if kind == "G1":
                name = coefs[(group-KIND_GROUPS["G1"].start) % len(coefs)]
                held = HELD_OUT[group % 3]
                held_k = {"middle": 2, "lowest": 0, "highest": 4}[held]
                out.append(Member(**common, coef_id=base, init_id=base, action_id=base,
                                  override={name: level_values(ranges[name])[k]},
                                  role=f"heldout_{held}" if k == held_k else "fit"))
            elif kind == "G2a":
                f = G2A_FACTORS[k]
                role = "heldout_one" if f == 1. else "heldout_zero" if f == 0. else "fit"
                out.append(Member(**common, coef_id=base, init_id=base, action_id=base, transform=("scale", f), role=role))
            elif kind == "G2b":
                out.append(Member(**common, coef_id=base, init_id=base, action_id=base, transform=("rotate", k*G2B_STEP)))
            elif kind == "G2c":
                out.append(Member(**common, coef_id=base, init_id=base, action_id=base,
                                  transform=("onset", G2C_ONSETS[k], G2C_LENGTH)))
            elif kind == "G2d":
                out.append(Member(**common, coef_id=base, init_id=base, action_id=base,
                                  transform=("duration", G2D_ONSET, G2D_LENGTHS[k])))
            else:
                out.append(Member(**common, coef_id=base, init_id=mid, action_id=mid, role="fit" if k < 3 else "test"))
    return out


def member_actions(m: Member, base: S.Schedule, g_extra: np.random.Generator) -> np.ndarray:
    """u [64, 2] of a member from its base schedule (G2: transformed after PREDICTION_START; G1 / G3: unchanged).
    g_extra: the base id's own extra stream (G2b base angle, G2c / G2d push value): the same draws for all five members."""
    u = base.u.copy()
    s = PREDICTION_START
    if not m.transform:
        return u
    op = m.transform[0]
    if op == "scale":
        u[s:] = m.transform[1]*u[s:]
    elif op == "rotate":
        base_angle = g_extra.uniform(0., 2*math.pi)
        r = np.hypot(*u[s:].T)
        scale = np.where(r > .5, .5/np.maximum(r, 1e-300), 1.)
        v = u[s:]*scale[:, None]
        a = base_angle+m.transform[1]
        c, sn = math.cos(a), math.sin(a)
        u[s:] = np.stack((c*v[:, 0]-sn*v[:, 1], sn*v[:, 0]+c*v[:, 1]), -1)
        u[s:][r == 0.] = 0.
    elif op in ("onset", "duration"):
        val, _ = S.draw_value(g_extra)
        r = math.hypot(*val)
        if r > .5:
            val = val*.5/r
        t0, L = m.transform[1], m.transform[2]
        u[s:] = 0.
        u[s+t0:s+t0+L] = val
    else:
        raise ValueError(op)
    return np.clip(u, -.5, .5)


# ———————————————————— registered subsets and the action bank (§4b) ————————————————————
def residual_subsets(system_index: int) -> tuple[np.ndarray, np.ndarray]:
    """§4b item 3: two disjoint registered subsets of the training ids: 200 to fit the readout-residual model, 100 to test it.
    Fixed permutation from entropy [1703, 77, system_index] (registered before any result)."""
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 77, int(system_index)])))
    perm = g.permutation(np.array(BLOCKS["train"]))
    return np.sort(perm[:200]), np.sort(perm[200:300])


def bank_classes(system: str, n: int = 1000) -> list:
    """§4b item 2: classes of the n bank schedules in the registered proportions (largest-remainder rounding, class order)."""
    w = np.array(S.schedule_of(system).weights)
    raw = w*n
    counts = np.floor(raw).astype(int)
    for j in np.argsort(-(raw-counts), kind="stable")[:n-counts.sum()]:
        counts[j] += 1
    return [c for c, m in zip(S.CLASSES, counts) for _ in range(int(m))]


def action_bank(system: str, rng_of) -> tuple[np.ndarray, list, str]:
    """→ (U [1000, 64, 2], classes, sha256 of U). rng_of(id) = the system's action stream of a bank id."""
    classes = bank_classes(system)
    U = np.stack([S.generate(system, rng_of(BLOCKS["action_bank"].start+j), cls=c).u for j, c in enumerate(classes)])
    return U, classes, hashlib.sha256(np.ascontiguousarray(U).tobytes()).hexdigest()


def dw_well_labels(x: np.ndarray, well: float, start_label: int = 0) -> np.ndarray:
    """Hysteresis well labels of an x sequence: +1 / -1 once x passes +-well / 2, else the previous label. start_label is the
    label carried in from the history before x[0] (0 = not known: stays 0 until x leaves the central band)."""
    cur = int(start_label); out = []
    for v in np.asarray(x):
        cur = 1 if v > .5*well else -1 if v < -.5*well else cur
        out.append(cur)
    return np.array(out)


def dw_crossing_flags(x_own: np.ndarray, x_int: np.ndarray, well: float, start_label: int | None = None,
                      x_history: np.ndarray | None = None) -> dict:
    """§4b item 4: the four booleans of a double-well evaluation window from the x coordinates of the own branch and the
    intervention branch (ticks s .. s + T, hysteresis at +-well / 2): own branch crosses, intervention branch crosses, either
    crosses, the intervention changes the final well.
    DSET3-fix1 (Codex DSET3 P2-2): the label at the window start is inherited from the history (x_history = x at ticks
    0 .. s, or start_label directly), never re-derived from the sign of x[s]: a start inside the central band would otherwise
    count a return to the original well as a crossing. With neither given the start label is 'unknown' (0) and only a
    change between the two wells counts; final_well_changed needs both final labels known."""
    if start_label is None:
        start_label = int(dw_well_labels(x_history, well)[-1]) if x_history is not None else 0
    if start_label not in (-1, 0, 1):
        raise ValueError("start_label must be -1, 0 or +1")
    a, b = dw_well_labels(x_own, well, start_label), dw_well_labels(x_int, well, start_label)
    def crosses(lab):                                   # a switch between the two wells (0 -> +-1 is not a crossing)
        k = lab[lab != 0]
        return bool((np.diff(k) != 0).any())
    own, inter = crosses(a), crosses(b)
    return {"own_crosses": own, "intervention_crosses": inter, "any_crosses": own or inter,
            "final_well_changed": bool(a[-1] != 0 and b[-1] != 0 and a[-1] != b[-1])}

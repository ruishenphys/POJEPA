"""M3 unequal_collisions (spec v1.1 §4.1 card M3, with M3b): planar discs, free flight on a tilted table, instantaneous impulsive
collisions, elastic walls. Classical-mechanics physics framework, system "unequal collisions" with four training scenes and one
held-out scene (spec §16.1, §16.2):

  two_disc       2 discs, normal restitution only                                   (training)
  three_disc     3 discs, normal restitution only                                   (training)
  spin_friction  2 discs with tangential Coulomb friction mu_t and spin (I = m r^2 / 2), orientation markers drawn  (training, M3b)
  wall_return    2 discs, the struck one between the striker and a wall: it returns and the same pair collides again  (training)
  many_disc      4 or 5 discs, normal restitution only                              (held out; shape=many_disc)

Exact event-driven integration. The action tilts the table: every disc gets the same acceleration a = g0 u (g0 = 0.7 px/tick^2),
constant within a tick. Between events x_i(tau) = x_i + v_i tau + a tau^2 / 2, so
- the relative motion of any pair is a straight line (the common acceleration cancels): contact times are roots of
  |d + w tau|^2 = (r_i + r_j)^2, solved in closed form;
- a wall contact is a root of a quadratic in tau, solved in closed form.
The earliest event of the remaining interval is applied exactly (impulse or mirror reflection) and the search restarts from it.
No step size enters the production path. `tick(substeps=n)` switches to an independent reference integrator (fixed sub-steps,
contact detection at the sub-step ends, bisection of the event time, a separately written impulse map), used only by the I0
certification (spec §3.2 I0 ①).

Collision impulse along the contact normal n (from i to j), approach speed v_n = (v_i - v_j) . n > 0, reduced mass mu:
  J_n = (1 + e) mu v_n,   normal kinetic-energy loss  mu (1 - e^2) v_n^2 / 2.
spin_friction only: slip at the contact s = (v_i - v_j) . t + omega_i r_i + omega_j r_j (t = n rotated by +90 degrees);
  the impulse that stops the slip is J_stick = s / k_t, k_t = 1/m_i + 1/m_j + r_i^2/I_i + r_j^2/I_j = 3 / mu for discs;
  Coulomb: J_t = sign(s) min(mu_t J_n, |s| / k_t), applied against the slip; tangential loss J_t (|s| - k_t J_t / 2).
  Total angular momentum (orbital + spin, about any point) is conserved by every collision; walls are frictionless.
Inelastic collapse: a disc squeezed between a wall and another disc, or between two discs, or pressed onto one by the tilt,
  would with e < 1 collide infinitely often in a finite time (McNamara and Young 1992). The standard cure of event-driven
  hard-disc simulation is used (the TC model of Luding and McNamara 1998, plus a rest speed): a disc-disc collision is elastic
  (e = 1; friction unchanged) when (a) one of its two discs had another disc-disc collision less than T_CONTACT = 0.01 tick
  earlier in the same tick, or (b) its approach speed is below REST_SPEED = 0.05 px/tick. Such regularised contacts are flagged
  in the event list (last field; never counted as events, never used by a reading); they conserve momentum and angular
  momentum like every other collision. The memory of (a) does not cross a tick boundary, so a tick is still a function of
  the state at its start. More than MAX_EVENTS_PER_TICK events in one tick is an error, never a silent truncation.
State [x (n,2), v (n,2), W, D, theta (n), omega (n)]: W = work of the tilt, D = energy dissipated in collisions, so
E(t) - E(0) = W(t) - D(t) with E = translational + rotational kinetic energy.

Coefficients per trajectory (stream 16; see draw_coefficients(); DSET2 range freeze, docs/segments/DSET2.md §2): masses m_i
(log U[0.25, 4], card), the restitution loss 1 - e (U[0, 0.8], i.e. e in [0.2, 1], extrapolation e in [0.1, 0.2]; card: e in
[0.6, 1]; 30 % exactly 0 = the elastic, energy-conserving subset, spec §3.1) and, used by spin_friction only, mu_t (U[0, 0.25],
extrapolation [0.25, 0.35], 35 % exactly 0). Only mass ratios are identifiable (collisions depend on ratios, the tilt on
none), so the coordinates are ln(m_j / m_0); absolute masses are a gauge.
Units: pixels and ticks; masses dimensionless; impulses mass * px / tick. World y is up (render row = 256 - y).
"""
import copy
import dataclasses
import math

import numpy as np

from . import core, schedule, time_index
from .core import Coef, LawModel, Setup
from .render import MARKER_COLOR, Canvas

NAME = "unequal_collisions"

BOX = 256.
G0 = .7                      # px / tick^2 per unit action (table tilt), spec §3.5 action manifest M3
MAX_EVENTS_PER_TICK = 1024
NONDEGENERATE_SPEED = .05    # px / tick normal approach speed (certify.NONDEGENERATE_SPEED)
REST_SPEED = NONDEGENERATE_SPEED   # disc-disc contacts slower than this are elastic (inelastic collapse)
WALL_TOL = 1e-9              # px: a disc further than this beyond a wall at the start of a tick is an invalid state (error)
T_CONTACT = .01              # ticks: a disc-disc collision this soon after another one of the same disc (same tick) is elastic
BISECTION = 64               # reference integrator: event-time bisection iterations

TRAIN_SCENES = ("two_disc", "three_disc", "spin_friction", "wall_return")
HOLDOUT_SCENES = ("many_disc",)
SCENE_BODIES = {"two_disc": 2, "three_disc": 3, "spin_friction": 2, "wall_return": 2}
# wall_return (Jerry 2026-12-16): the struck disc sits between the striker and a wall, bounces off the wall and meets the
# striker again, so the mass ratio and e shown by the first collision (in a context) decide whether, when and how the second
# one happens (in the prediction that follows). See UnequalCollisions.geometry.
WALL_B_SCALE = 1./3.         # impact parameter b / R ~ U[0, 0.3]: the struck disc leaves towards the wall
WALL_TILT = math.radians(15.)  # line of centres at contact within this angle of the wall normal
TARGET_SPEED = 1.5           # px / tick: speed of the struck disc before the first contact ~ U[0, 1.5], any direction
RETURN_LEAD = (2., 5.)       # ticks after the earlier registered start at which equal masses would meet again
LEAD_MAX = 7.                # wall_return / three_disc: the first contact is at most this long before the earlier start
PREDICTION_TICKS = 8         # length of the matched rollouts (I1b, I4): the second contact is aimed at this window after a
GEOMETRY_CACHE = 8192        # (id, shape) entries kept by UnequalCollisions.geometry (a pure function of them)
AIM_TOL = 1e-6               # ticks: the forward run must find the first disc-disc contact this close to the drawn t_c

# aiming (stream 0), card M3 with the DSET2 range freeze (docs/segments/DSET2.md §2; the card's values are [提议]):
# impact parameter b in [0, 0.9 (r_i + r_j)] (= [0, 1.8 r] for equal radii, card); speeds U[3, 7] px/tick (card: U[2, 6]); the
# second disc of an aimed pair heads within +-90 degrees of opposite to the first (card: any direction), so the approach speed
# is at least sqrt(v_i^2 + v_j^2): slow catch-up contacts carried almost no information on the mass ratio (I1a);
# contact tick on the dataset clock, anchored by anchor_window(); the configuration at the contact is drawn and the initial
# value at t = -1 follows from it by integrating backwards under the id's own actions (UnequalCollisions.geometry)
SPEED = (3., 7.)
B_MAX = .9
RADII = (10., 14.)
SPIN0 = .3                   # rad / tick: initial spins U[-SPIN0, SPIN0] (spin_friction): rim speed up to ~4 px/tick
CENTER = (64., 192.)         # contact points of the aimed pairs: uniform in the admissible part of this square
FOLLOW_DELAY = (1., 4.)      # three_disc / many_disc: the extra disc is aimed at a target's free path this long after t_c
OUTER_TRIES = 2000           # rejection budget of the aiming (whole layouts)
CLEAR_FRAMES = 3             # raw frames of the context strictly before and strictly after the anchored contact (>= 2: spec §3.2 I7)
MARKER = (.25, .85)          # orientation marker: radial segment from 0.25 r to 0.85 r

# ———— dataset v1.3 (r10 §3.4, Jerry 2026-12-17 01:03 UTC): aim with the action prefix u[0:t_aim] only ————
PROTOCOLS = ("v1.2", "v1.3", "v1.4")
# protocols with the prefix aim (r10 §3.4). v1.4 (data spec v1.4, segment V14-collide-table) is v1.3 with the v1.4 schedule row
# (schedule.SYSTEMS_V14, per-length floors, rests) and the v1.4 tilt g0 and aimed contact speeds (schedule.V14_PHYSICS); every
# draw, stream and rule of the aim is the v1.3 one. G0 and SPEED (module constants) stay the v1.2 / v1.3 values.
PREFIX_AIM = ("v1.3", "v1.4")
SCHEDULE_VERSION = {"v1.3": "v13", "v1.4": "v14"}
V13_FIRST_START = 32         # the start common to every horizon (§3.3); wall_return / three_disc aim their second contact after it
V13_TC_SPAN = 8.             # ticks: the aimed contact t_c ~ U[max(V13_TC_MIN, t_aim - 1 - V13_TC_SPAN), t_aim - 1] (自定)
V13_TC_MIN = float(CLEAR_FRAMES-1)  # frames -1, 0, 1 strictly before the earliest contact
V13_AIM_TRIES = 500          # layout draws before the aim counts as failed and the unaimed initial value is kept (自定)
V13_T_AIM_MIN = 8            # smallest splice schedule.prefix_split can give (its early fallback); the contact window needs >= 3
UNAIMED_TRIES = 64           # candidate unaimed layouts drawn at once (fixed consumption); the first non-overlapping one is used


def anchor_window(trajectory_id, scene=None):
    """(lo, hi) for the first contact time t_c of an id with registered starts a < b (time_index.registered_starts) and the
    registered context length K (spec v1.2: K = 32, pair encoding, raw frames t0 - K - 1 .. t0): the contact lies in *both*
    registered contexts with at least CLEAR_FRAMES frames strictly before and strictly after it, i.e.
    b - K - 2 + CLEAR_FRAMES < t_c < a + 1 - CLEAR_FRAMES (starts 32 .. 56: between 13 and 42).
    wall_return, three_disc: also t_c > a - LEAD_MAX, because their second contact is aimed at the prediction window of a and
    the aim degrades with the time between the two contacts."""
    a, b = time_index.registered_starts(trajectory_id, NAME)
    K = time_index.context_length(NAME)
    lo, hi = float(b-K-2+CLEAR_FRAMES), float(a+1-CLEAR_FRAMES)
    if scene in ("wall_return", "three_disc"):
        lo = max(lo, a-LEAD_MAX)
    if not lo < hi:
        raise AssertionError(f"empty anchor window for starts {(a, b)}")
    return lo, hi


def v13_plan(trajectory_id, version: str = "v13", stream_rng=None, cls=None):
    """Actions of one M3 id under dataset v1.3 (r10 §3.4 items 1, 3, 6). → dict
      schedule   the protocol drawn from stream 1 (schedule.generate: class first, then the protocol, past the horizon);
      t_aim, splice  schedule.prefix_split: the first segment boundary in [16, 32] (boundary), else the last in [8, 16)
                 (fallback_early), else 16 with the straddling segment cut (split); class C: 16 (free);
      prefix     the segments of that protocol before t_aim (a segment straddling t_aim is cut there: end = t_aim, its
                 natural_end kept, so Segment.truncated flags it);
      suffix     schedule.continue_protocol from t_aim on, same class and protocol, drawn from stream 21 (independent of
                 stream 1, of the aim and of every coefficient; no trajectory is ever filtered on what follows);
      cut        True when the splice cut a non-zero protocol segment (splice == split; counted apart, §3.4 item 6);
      u          float64[64, 2], prefix then suffix. The aim reads u[:t_aim] only (UnequalCollisions._draw_geometry_v13).
    version: the schedule table, "v13" (dataset v1.3) or "v14" (protocol v1.4: schedule.SYSTEMS_V14); same streams.
    stream_rng(stream) -> Generator replaces core.rng(NAME, trajectory_id, stream) (protocol v1.4 acceptance retries,
    learnability.retry_entropy); cls forces the protocol class (a retry keeps the class of the first attempt)."""
    H = core.horizon(NAME)
    kw = {} if version == "v13" else {"version": version}   # v1.3 calls stay exactly as before (tests patch them)
    if stream_rng is not None or cls is not None:
        kw["cls"] = cls
    srng = stream_rng or (lambda stream: core.rng(NAME, trajectory_id, stream))
    sch = schedule.generate(NAME, srng(core.STREAM_ACTION), H, **kw)
    t_aim, splice = schedule.prefix_split(sch)
    prefix = []
    for seg in sch.segments:
        if seg.start >= t_aim:
            break
        prefix.append(dataclasses.replace(seg, end=t_aim) if seg.end > t_aim else seg)
    previous = dataclasses.replace(prefix[-1], end=t_aim, natural_end=t_aim)
    suffix = schedule.continue_protocol(NAME, sch.cls, previous, srng(core.STREAM_ACTION_SUFFIX), H,
                                        **{k: v for k, v in kw.items() if k == "version"})
    if not suffix or suffix[0].start != t_aim:
        raise AssertionError("the suffix must start at t_aim")
    u = schedule.Schedule(sch.cls, H, prefix+suffix).u
    return {"cls": sch.cls, "schedule": sch, "t_aim": int(t_aim), "splice": splice, "prefix": prefix, "suffix": suffix,
            "cut": splice == "split", "u": u}


def _fly(x, v, a, tau, r):
    """One disc of radius r alone: constant acceleration a and elastic walls for a time tau. → (x, v). The same wall rule as
    the tick (_wall_time); a resting wall contact raises RuntimeError."""
    x = np.array(x, dtype=np.float64); v = np.array(v, dtype=np.float64); rem = float(tau)
    for _ in range(MAX_EVENTS_PER_TICK):
        best, axis = None, None
        for k in range(2):
            for c, vv, aa in ((x[k]-r, v[k], a[k]), (BOX-r-x[k], -v[k], -a[k])):
                t = _wall_time(c, vv, aa, rem)
                if t is not None and (best is None or t < best):
                    best, axis = t, k
        if best is None:
            return x+v*rem+.5*a*rem*rem, v+a*rem
        x = x+v*best+.5*a*best*best; v = v+a*best
        v[axis] = -v[axis]
        rem = max(rem-best, 0.)           # as the tick: a second wall due at the same instant (corner) is resolved too
    raise RuntimeError(f"{NAME}: more than {MAX_EVENTS_PER_TICK} wall events of one disc in one tick")


def _back(x, v, t, u, r, g0=G0):
    """State at t = -1 of a disc that alone (no other disc in its way) is at (x, v) at time t >= 0 under the actions u:
    y(s) = x(t - s) obeys y'' = +a with y'(0) = -v, and an elastic wall reflects the same way in both time directions, so the
    backward path is a forward flight with the velocity reversed and the action segments in reverse order: the part of tick
    floor(t) before t, the ticks floor(t) - 1 .. 0, and the zero-action pre-run tick -1 (spec §3.8). g0: the tilt gain of the
    forward model (UnequalCollisions.G0; protocol v1.4 has its own)."""
    y, w = np.asarray(x, dtype=np.float64), -np.asarray(v, dtype=np.float64)
    k = int(math.floor(t)); frac = t-k
    if frac > 0.:
        y, w = _fly(y, w, g0*u[k], frac, r)
    for kk in range(k-1, -1, -1):
        y, w = _fly(y, w, g0*u[kk], 1., r)
    y, w = _fly(y, w, np.zeros(2), 1., r)
    return y, -w


def _log_ratio_cdf(d, w):
    """CDF of ln m_j - ln m_0 for two independent log-uniform masses on an interval of log-width w (triangular on [-w, w])."""
    d = min(max(d, -w), w)
    return (d+w)**2/(2*w*w) if d <= 0. else 1.-(w-d)**2/(2*w*w)


def _log_ratio_ppf(q, w):
    return -w+w*math.sqrt(2*q) if q <= .5 else w-w*math.sqrt(2*(1.-q))


def _wall_time(c, v, a, rem):
    """Earliest tau in [0, rem] at which the gap g(tau) = c + v tau + a tau^2 / 2 between a disc's rim and one wall reaches 0
    while closing; None if it does not within [0, rem]. Three cases (r10 §5 F4), one tolerance WALL_TOL = 1e-9 px:
      initial penetration  c < -WALL_TOL: an invalid state (an event was missed upstream): RuntimeError, never a silent flight.
      on the wall          -WALL_TOL <= c <= 0: a contact just resolved leaves the gap at 0 up to rounding, of either sign.
                           approaching (v < 0): contact now, tau = 0;
                           separating (v > 0) against a tilt that pushes back (a < 0): the disc returns to the same gap level
                             at tau = -2 v / a (g(tau) - c = v tau + a tau^2 / 2 = 0; DSET2-fix1, Codex P1: this root used to
                             be dropped and the disc went 0.01 - 0.045 px through the wall);
                           separating with a >= 0: never returns (None);
                           at rest (v = 0) and pressed (a < 0): a resting wall contact, which instantaneous elastic contacts do
                             not define: RuntimeError (the caller decides; the aim rejects the layout); v = 0, a >= 0: None;
                             with rem = 0 (the zero-time search at the end of a tick, DSET3-M3 Codex P1) the tilt of this tick
                             no longer acts, so no resting error is raised: the next tick's start decides with its own tilt.
      inside               c > 0: the closing root without cancellation, s = sqrt(v^2 - 2 a c):
                           v < 0: tau = 2 c / (s - v) (the smaller root; a > 0 with v^2 < 2 a c turns back before the wall: None);
                           v >= 0, a < 0: tau = (v + s) / (-a) (s >= v > 0, no cancellation); v >= 0, a >= 0: None.
                           Grazing (v^2 = 2 a c, a > 0): touches at the vertex tau = -v / a with zero normal speed (the reflection
                           changes nothing). A rounding error in v^2 - 2 a c can turn a touch into a miss; since c <= 256 px the
                           missed depth is below 4 eps (v^2 + 2|a| c) / (2 a) <= 4 eps 512 < 1e-12 px (v^2 = 2 a c <= 512 a),
                           far inside WALL_TOL.
    Event times beyond rem return None; an event just past the tick end is then found at the start of the next tick in the
    on-the-wall band (the tick-start check allows the same WALL_TOL)."""
    if c < -WALL_TOL:
        raise RuntimeError(f"{NAME}: a disc is {-c:.3g} px beyond a wall (initial penetration; tolerance {WALL_TOL} px)")
    if c <= 0.:
        if v < 0.:
            return 0.
        if v == 0.:
            if a < 0. and rem > 0.:          # rem = 0 (the zero-time search at a tick end): the next tick's tilt decides
                raise RuntimeError("unequal_collisions: resting wall contact (a disc at rest pressed onto a wall by the tilt)")
            return None
        if a < 0.:
            tau = -2.*v/a
            return tau if tau <= rem else None
        return None
    if a == 0.:
        if v >= 0.:
            return None
        tau = -c/v
    else:
        disc = v*v-2.*a*c
        if disc < 0.:
            return None
        s = math.sqrt(disc)
        if v < 0.:
            tau = 2.*c/(s-v)
        elif a < 0.:
            tau = (v+s)/(-a)
        else:
            return None
    return tau if tau <= rem else None


def _pair_time(d, w, R, rem):
    """Earliest tau in [0, rem] with |d + w tau| = R while approaching (relative motion is a straight line); None if none."""
    B = d[0]*w[0]+d[1]*w[1]
    if B >= 0.:
        return None
    C = d[0]*d[0]+d[1]*d[1]-R*R
    if C <= 0.:
        return 0.
    A = w[0]*w[0]+w[1]*w[1]
    disc = B*B-A*C
    if disc < 0.:
        return None
    tau = C/(-B+math.sqrt(disc))
    return tau if tau <= rem else None


class UnequalCollisions(LawModel):
    """M3 unequal_collisions (system). See the module docstring for the physics, scenes and coefficients."""
    name = NAME
    encoding = "pair"
    NMAX = 5
    G0 = G0
    SHAPES = HOLDOUT_SCENES
    SCENES = TRAIN_SCENES+HOLDOUT_SCENES
    COEFS = {**{f"m{i}": Coef(.25, 4., term="inertia", unit="mass") for i in range(5)},
             "loss": Coef(0., .8, .8, .9, log=False, p_zero=.3, term="restitution", unit="1 - e"),
             "mu_t": Coef(0., .25, .25, .35, log=False, p_zero=.35, term="tangential friction", unit="impulse ratio")}
    MASS_LOG_WIDTH = math.log(16.)               # ln(4 / 0.25): training log-width of each mass, so |ln(m_j / m_0)| <= ln 16
    RATIO_EXTRAP = (math.log(16.), math.log(32.))  # extrapolated |ln(m_j / m_0)| (card: mass ratio up to 32)
    # combo corners (spec §3.1: a pair of different terms, 1/16 of the plane, cut from training): heavy partner + most inelastic;
    # nearly elastic + rough (spin_friction only)
    COMBOS = ((("log_r1", "hi"), ("loss", "hi")), (("loss", "lo"), ("mu_t", "hi")))
    COORDS = {"log_r1": "ln(m1 / m0) (collision events only)", "log_r2": "ln(m2 / m0) (n >= 3)",
              "log_r3": "ln(m3 / m0) (many_disc)", "log_r4": "ln(m4 / m0) (many_disc, n = 5)",
              "e": "normal restitution e = 1 - loss (collision events only)",
              "mu_t": "tangential Coulomb friction (spin_friction only)"}
    COORD_COEF = {"log_r1": "m1", "log_r2": "m2", "log_r3": "m3", "log_r4": "m4", "e": "loss", "mu_t": "mu_t"}
    EVENT_COORDS = ("log_r1", "log_r2", "log_r3", "log_r4", "e", "mu_t")   # visible only through collisions (spec §3.2 I2)
    OBSERVABLE = ("disc positions", "disc radii", "orientation markers (spin_friction)")
    HIDDEN_DOF = ()
    VIOLATIONS = {"V1": "momentum not conserved: every collision after t_v adds an extra impulse of size dose to the first disc "
                        "(direction from stream 18)",
                  "V2": "energy gained: restitution e = dose (> 1) in every collision after t_v",
                  "V3": "solidity broken: discs pass through each other after t_v (no collision)",
                  "V4": "masses of discs 0 and 1 swap at t_v, frames unchanged"}
    ACTION_MANIFEST = {"quantity": "table tilt: the same acceleration g0 u on every disc", "gain": G0, "unit": "px/tick^2",
                       "zero_action": "level table, free flight"}
    SYMMETRY_MANIFEST = {
        "rotation": {"status": "exact away from walls", "action": "u rotates with the scene"},
        "mirror": {"status": "exact away from walls (spins change sign)", "action": "u mirrors with the scene"},
        "translation": {"status": "exact away from walls", "action": "unchanged"},
        "galilean": {"status": "exact away from walls (moving frame)", "action": "unchanged"},
        "time_reversal": {"status": "exact only for e = 1, mu_t = 0, u = 0", "action": "u -> u (zero)"}}
    WRONG_LAWS = {"equal_mass": "masses equal (an elastic head-on collision swaps the velocities)",
                  "perfectly_inelastic": "e = 0 (the discs move off together along the normal)",
                  "no_action": "ignore the tilt (a = 0)"}
    LAWS = ("L1", "L3", "L4", "L5", "L5_conservation", "L10", "L11", "L12", "L13", "events")

    def __init__(self, protocol: str = "v1.2"):
        """protocol v1.2: the DSET2 aim (the whole action sequence carries the drawn contact back to t = -1; spec=2 data).
        protocol v1.3: r10 §3.4, the aim reads only the action prefix u[0:t_aim] and the suffix comes from stream 21
        (v13_plan, _draw_geometry_v13); its actions are self.actions(id), not core.commanded.
        protocol v1.4: v1.3 with the v1.4 schedule row and the v1.4 tilt gain and aimed contact speeds (schedule.V14_PHYSICS,
        read once here: self.G0, self.speed and the instance's ACTION_MANIFEST gain)."""
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}")
        self.protocol = protocol
        self.speed = SPEED
        if protocol == "v1.4":
            knobs = schedule.V14_PHYSICS[NAME]
            self.G0 = float(knobs["g0"])
            self.speed = tuple(float(x) for x in knobs["speed"])
            if not (self.G0 > 0. and 0. < self.speed[0] <= self.speed[1]):
                raise ValueError(f"V14_PHYSICS[{NAME!r}]: g0 > 0 and 0 < speed lo <= hi")
            self.ACTION_MANIFEST = {**type(self).ACTION_MANIFEST, "gain": self.G0}
        self._geometry_cache = {}
        self._plan_cache = {}
        self._attempt = {}            # v1.4 acceptance: trajectory id -> accepted attempt (absent: 0, the plain streams)

    # ———————————————— v1.4 post-generation acceptance (Jerry 2026-12-17 16:03 UTC; learnability.AcceptRule) ————————————————
    def attempt_of(self, trajectory_id) -> int:
        return int(self._attempt.get(trajectory_id, 0))

    def _rng(self, trajectory_id, stream, entropy_id=None):
        """Stream generator of an id under its current attempt: attempt 0 = core.rng (bit-identical), attempt a >= 1 =
        learnability.retry_entropy(core.entropy(...), a). Used for streams 0 (initial values), 1 and 21 (actions), 16
        (coefficients, entropy_id = core.param_id) and 14 (appearance, setup; V14-integ-fix1, Codex V14-integ-law P2-1: every
        stream is redrawn on a retry, as for the other v1.4 systems)."""
        a = self.attempt_of(trajectory_id)
        trajectory_id = trajectory_id if entropy_id is None else entropy_id
        if a == 0:
            return core.rng(self.name, trajectory_id, stream)
        from .learnability import retry_entropy
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            retry_entropy(core.entropy(self.name, trajectory_id, stream), a))))

    def segment_failures(self, trajectory_id, sigma=None, k=None, after=None, mode="train", shape=None) -> dict:
        """Every non-zero segment of the id's plan (prefix and suffix; a segment cut at the splice counts with its actual
        length): counterfactual with that segment zeroed from the true state at its start, peak over ticks start+1 ..
        end+after of the largest per-disc position difference (px). Full windows (end + after <= H) below k sigma fail; cut
        ones are counted only. Defaults: learnability SIGMA_PX, SEG_K, AFTER. -> {"fail": [(start, end, peak)],
        "cut_fail": int, "n_full": int, "n_cut": int, "seg": [(|u| at the start, passes)] of the full-window segments (V14-integ:
        the selection-bias cells, textbook_m2.acceptance_cells)}."""
        from . import learnability as LN
        sigma = LN.SIGMA_PX if sigma is None else float(sigma)
        k = LN.SEG_K if k is None else float(k)
        after = LN.AFTER if after is None else int(after)
        st = self.setup(trajectory_id, mode=mode, shape=shape)
        plan = self.plan(trajectory_id)
        u = plan["u"]; H = len(u)
        X = self.trajectory(st, u)
        n = self.n_of(st)
        out = {"fail": [], "cut_fail": 0, "n_full": 0, "n_cut": 0, "seg": []}
        for seg in plan["prefix"]+plan["suffix"]:
            if not (seg.end > seg.start and any(seg.value)):
                continue
            a, b = seg.start, seg.end
            w = min(b+after, H)
            uz = u.copy(); uz[a:b] = 0.
            try:
                Yb = self.advance(X[a+1], uz, st, a, w-a)
            except RuntimeError as e:          # V14-integ-fix1 (Codex P2-2): tagged so accept() records which run refused
                raise RuntimeError("counterfactual: "+str(e)) from e
            Ya = X[a+1:w+2]
            d = np.linalg.norm(Ya[1:, :2*n].reshape(-1, n, 2)-Yb[1:, :2*n].reshape(-1, n, 2), axis=-1).max()
            full = b+after <= H
            out["n_full" if full else "n_cut"] += 1
            if full:
                out["seg"].append((float(np.hypot(*seg.value)), bool(d >= k*sigma)))
            if d < k*sigma:
                if full:
                    out["fail"].append((a, b, float(d)))
                else:
                    out["cut_fail"] += 1
        return out

    def accept(self, trajectory_id, rule=None, mode="train", shape=None) -> dict:
        """v1.4: post-generation acceptance of one id. Attempt 0, 1, ...: if a full-window segment is below the line, the whole
        trajectory (initial values, coefficients, actions; the protocol class of attempt 0 kept) is redrawn with
        retry_entropy; the accepted attempt is stored (attempt_of, setup meta "attempt"). An integrator refusal of the trajectory
        or of a counterfactual rejects the attempt (failures [], its message in "errors"; V14-integ-fix1, Codex P2-2, as
        TextbookPucks.generate_accepted). At most rule.max_attempts generations, the first included (Codex P3), then raises.
        -> {"attempt", "rejected": [(attempt, failures)], "errors": [{"attempt", "error"}] of the refused attempts,
        "cut_fail": int of the accepted attempt, "n_full", "n_cut" of the
        accepted attempt, "attempts": per generation {"params" (numeric coefficients), "rejected", "seg" [(|u|, passes)]} (V14-integ:
        the per-cell selection-bias report, textbook_m2.acceptance_cells)}. rule: learnability.AcceptRule."""
        from . import learnability as LN
        if self.protocol != "v1.4":
            raise ValueError("acceptance exists under protocol v1.4 only")
        rule = LN.AcceptRule() if rule is None else rule
        rejected, attempts, errors = [], [], []
        for a in range(rule.max_attempts):
            self._attempt[trajectory_id] = a
            coef = {c: float(x) for c, x in self.setup(trajectory_id, mode=mode, shape=shape).params.items()
                    if isinstance(x, (int, float))}
            try:
                res = self.segment_failures(trajectory_id, rule.sigma, rule.k, rule.after, mode, shape)
            except RuntimeError as e:          # integrator refusal (trajectory, or "counterfactual: ..."): counted, regenerated
                errors.append({"attempt": a, "error": str(e)[:200]})
                attempts.append({"params": coef, "rejected": True, "seg": []})
                rejected.append((a, []))
                continue
            attempts.append({"params": coef, "rejected": bool(res["fail"]), "seg": res["seg"]})
            if not res["fail"]:
                return {"attempt": a, "rejected": rejected, "errors": errors, "cut_fail": res["cut_fail"],
                        "n_full": res["n_full"], "n_cut": res["n_cut"], "attempts": attempts}
            rejected.append((a, res["fail"]))
        self._attempt.pop(trajectory_id, None)
        raise RuntimeError(f"{self.name}: id {trajectory_id} rejected {rule.max_attempts} times; the parameters need revisiting")

    def plan(self, trajectory_id):
        """v1.3 / v1.4 only: v13_plan(trajectory_id, its schedule version), cached (a pure function of the id). A deep copy goes out."""
        if self.protocol not in PREFIX_AIM:
            raise ValueError("plan() exists under protocols v1.3 / v1.4 only")
        a = self.attempt_of(trajectory_id)
        key = trajectory_id if a == 0 else (trajectory_id, a)
        if key not in self._plan_cache:
            if len(self._plan_cache) >= GEOMETRY_CACHE:
                self._plan_cache.pop(next(iter(self._plan_cache)))
            if self.protocol == "v1.3":
                self._plan_cache[key] = v13_plan(trajectory_id)
            elif a == 0:
                self._plan_cache[key] = v13_plan(trajectory_id, SCHEDULE_VERSION[self.protocol])
            else:                                     # retry: new streams, the class of attempt 0
                self._attempt[trajectory_id] = 0
                cls = self.plan(trajectory_id)["cls"]
                self._attempt[trajectory_id] = a
                self._plan_cache[key] = v13_plan(trajectory_id, SCHEDULE_VERSION[self.protocol],
                                                 lambda stream: self._rng(trajectory_id, stream), cls)
        return copy.deepcopy(self._plan_cache[key])   # callers may change it (DSET3-M3 Codex P2)

    def actions(self, trajectory_id, shape=None):
        """Commanded actions float64[H, 2] of an id: v1.2 core.commanded (stream 1); v1.3 the prefix + suffix of v13_plan.
        The shape does not enter (the actions are the same for every scene and for the unaimed test piece)."""
        if self.protocol in PREFIX_AIM:
            return self.plan(trajectory_id)["u"]
        H = core.horizon(self.name)
        return core.expand(*core.commanded(self.name, trajectory_id, H), H)

    # ———————————————— geometry and initial values (stream 0) ————————————————
    def n_bodies(self, geometry):
        return geometry["n"]

    def n_of(self, setup):
        return setup.geometry["n"]

    def given_prefix(self, actions, t_aim=None, sched=None):
        """v1.3, experiment groups (G2 members act on transformed copies of a base schedule): the aiming prefix taken from an
        explicit action sequence instead of the id's own plan. actions: float64[64, 2] (prefix and suffix); t_aim: the splice
        tick, or sched (a schedule.Schedule whose segment boundaries give it via schedule.prefix_split). → a hashable record
        (t_aim, splice, cls, prefix bytes) that geometry() / setup() accept as `prefix`. Only actions[:t_aim] is kept."""
        if self.protocol not in PREFIX_AIM:
            raise ValueError("explicit aiming prefixes exist under protocols v1.3 / v1.4 only")
        u = core.check_actions(actions)
        if u.shape[0] != core.horizon(self.name):
            raise ValueError("actions must cover the whole horizon")
        splice, cls = "given", None
        if sched is not None:
            t_sched, splice = schedule.prefix_split(sched)
            cls = sched.cls
            if t_aim is not None and int(t_aim) != t_sched:
                raise ValueError(f"t_aim {t_aim} disagrees with the schedule's splice {t_sched}")
            t_aim = t_sched
            if not np.array_equal(sched.u[:t_aim], u[:t_aim]):
                raise ValueError("the schedule's prefix differs from actions[:t_aim]")
        if type(t_aim) is not int or not V13_T_AIM_MIN <= t_aim <= min(schedule.STARTS):
            raise ValueError(f"t_aim must be an int in [{V13_T_AIM_MIN}, 32] (or give sched)")
        return ("given", t_aim, splice, cls, u[:t_aim].tobytes())

    def geometry(self, trajectory_id, shape, aim=True, prefix=None):
        """Initial values with the anchored collisions (stream 0 for every draw; the id's commanded actions, stream 1, only to
        carry the drawn contact configuration back to t = -1; no coefficient). Cached per (id, shape).

        What is drawn (spec v1.2, DSET2): the configuration *at the contact*. A pair (i, j) gets a contact time
        t_c ~ U(anchor_window(id, scene)), speeds U[SPEED], the first heading U[0, 2 pi) and the second within 90 degrees of the
        opposite heading, an impact parameter b = U[0, 0.9] (r_i + r_j) and a contact point P uniform in CENTER^2; this fixes
        both positions and velocities just before the contact, whatever the masses, restitution and tilt. Each disc is then
        integrated backwards alone to t = -1 under the id's own actions and the walls (_back: exact, a single disc with elastic
        walls is time-reversible), and a forward run of the production tick checks that the first disc-disc contact of the whole
        layout is that pair at t_c (within AIM_TOL); otherwise the whole layout is redrawn. Before the first disc-disc contact no
        coefficient acts (walls are elastic, the tilt accelerates every disc alike), so the check uses none.
        Why the actions are needed: t_c lies 13 - 42 ticks after the start (both registered contexts of 32 ticks contain it),
        a disc crosses the box in that time and the tilt decides when it meets which wall. Aiming on a level table leaves the
        aimed contact in 17 % of the trajectories and a collision in 69 % of the registered contexts (prototype, 1600 ids);
        with the actions both are 100 %. Consequences, recorded in docs/segments/DSET2.md: the state at t_c is independent of
        the actions and coefficients; the state at t = -1 is a function of streams 0 and 1 (not of stream 0 alone); action
        counterfactuals that replace the actions from a registered start on (all starts are after t_c) keep the contact.

        Stream 0, fixed order: scene coin, count coin, radii (5), orientations (5), spins (5), contact-time uniforms (2), the
        follower's nominal-contact uniform and target coin, the impact parameters (3; drawn once, never redrawn); then per
        attempt a fixed number of uniforms: 6 per pair (7 in wall_return) and 2 for the follower.
        wall_return: pair (0, 1) from _contact_wall_return (disc 1 between disc 0 and a wall; the return aimed at the
        prediction window of the earlier start). two_disc / spin_friction: pair (0, 1). three_disc: pair (0, 1) and disc 2
        aimed, at t_c, at the path one of them (coin) would take after the *reference* outcome of the first contact (equal
        masses, e = 1: the normal velocity components swap), touching it at a nominal time in the prediction window of the
        earlier start; relative motion is taken straight from t_c on (the tilt drops out, walls are ignored). Whether and
        when disc 2 hits depends on the real mass ratio and e; that dependence is the point (as in wall_return), the share is
        measured, and no coefficient of the id is used. many_disc: pairs (0, 1) and (2, 3) with independent contact times in
        the same window (the earlier one is checked; the later one happens as aimed unless an outgoing disc interferes), and
        for n = 5 disc 4 aimed like disc 2 of three_disc."""
        if self.protocol == "v1.2" and not aim:
            raise ValueError("the unaimed test piece exists under protocol v1.3 only")
        if prefix is not None and (self.protocol not in PREFIX_AIM or not aim or prefix[0] != "given"):
            raise ValueError("prefix: a given_prefix() record, for the aimed v1.3 geometry only")
        key = (trajectory_id, shape, bool(aim)) if prefix is None else (trajectory_id, shape, True, prefix)
        if self.attempt_of(trajectory_id):
            key = key+(("attempt", self.attempt_of(trajectory_id)),)
        if key not in self._geometry_cache:
            if len(self._geometry_cache) >= GEOMETRY_CACHE:
                self._geometry_cache.pop(next(iter(self._geometry_cache)))
            self._geometry_cache[key] = (self._draw_geometry(trajectory_id, shape) if self.protocol == "v1.2"
                                         else self._draw_geometry_v13(trajectory_id, shape, bool(aim), prefix))
        geo = self._geometry_cache[key]
        return {k: (v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v) for k, v in geo.items()}

    def _draw_geometry(self, trajectory_id, shape):
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        horizon = core.horizon(self.name)
        u = core.expand(*core.commanded(self.name, trajectory_id, horizon), horizon)
        scene_coin, count_coin = g.random(), g.random()
        radii = g.uniform(*RADII, 5)
        theta = g.uniform(0., 2*math.pi, 5)
        spin = g.uniform(-SPIN0, SPIN0, 5)
        u_tc = g.random(2); u_follow = g.random(); follow_coin = g.random()
        b_frac = g.uniform(0., B_MAX, 3)          # pair (0, 1), pair (2, 3), follower
        if shape is None:
            scene = TRAIN_SCENES[min(int(len(TRAIN_SCENES)*scene_coin), len(TRAIN_SCENES)-1)]
            n = SCENE_BODIES[scene]
        elif shape == "many_disc":
            scene, n = shape, 4+min(int(2*count_coin), 1)
        else:
            raise ValueError(f"{self.name}: shape must be one of {self.SHAPES} or None")
        a_start = time_index.registered_starts(trajectory_id, self.name)[0]
        lo, hi = anchor_window(trajectory_id, scene)
        t_c = lo+(hi-lo)*u_tc
        t_follow = a_start+1.+(PREDICTION_TICKS-CLEAR_FRAMES)*u_follow        # a + 1 <= t < a + PREDICTION_TICKS + 1 - CLEAR_FRAMES
        r = radii[:n]
        pairs = [(0, 1)]+([(2, 3)] if scene == "many_disc" else [])
        found = self._aim_layout(g, trajectory_id, scene, n, r, t_c, t_follow, b_frac, follow_coin, a_start, u, OUTER_TRIES)
        if found["x"] is None:
            raise RuntimeError(f"{self.name}: no admissible initial value for id {trajectory_id} ({found['rejected']})")
        x, v, aims, attempt, rejected, error = (found[k] for k in ("x", "v", "aims", "attempts", "rejected", "error"))
        th = theta[:n].copy() if scene == "spin_friction" else np.zeros(n)
        om = spin[:n].copy() if scene == "spin_friction" else np.zeros(n)
        # spec v1.2 §3.8: before the last back-integrated contact the state carries the actions that follow it, so no window
        # may start its prediction earlier. Depends on stream 0 and the id only (t_c is drawn before the layout loop).
        earliest = int(math.ceil(max(float(t_c[q]) for q in range(len(pairs)))))
        return {"scene": scene, "n": n, "radii": r.copy(), "x0": x, "v0": v, "theta0": th, "omega0": om, "aims": aims,
                "attempts": attempt, "rejected": rejected, "aim_error": float(error), "earliest_usable_start": earliest}

    def _aim_layout(self, g, trajectory_id, scene, n, r, t_c, t_follow, b_frac, follow_coin, a_start, u, tries):
        """The layout loop of the aim (shared by v1.2 and v1.3; identical stream-0 consumption per attempt: 6 uniforms per pair,
        7 in wall_return, 2 for the follower). u: the actions the discs are carried back under; under v1.3 only the prefix
        u[:t_aim] is passed (a shorter array: reading past it is an IndexError, never a silent use of the suffix).
        → {"x", "v", "aims", "attempts", "rejected", "error"}; x = v = None when `tries` layouts were all rejected."""
        pairs = [(0, 1)]+([(2, 3)] if scene == "many_disc" else [])
        follower = 2 if scene == "three_disc" else (4 if scene == "many_disc" and n == 5 else None)
        first = min(range(len(pairs)), key=lambda q: t_c[q])
        scale = WALL_B_SCALE if scene == "wall_return" else 1.
        rejected = {"outside": 0, "resting_wall": 0, "overlap": 0, "not_first": 0}
        error = None
        for attempt in range(1, tries+1):
            draws = [g.random(7 if scene == "wall_return" else 6) for _ in pairs]
            follow_draw = g.random(2) if follower is not None else None
            xc = np.zeros((n, 2)); vc = np.zeros((n, 2)); aims = []
            reason = None
            for q, (i, j) in enumerate(pairs):
                tc = float(t_c[q])
                if scene == "wall_return":
                    con = self._contact_wall_return(draws[q], r[i], r[j], float(b_frac[q])*scale, a_start-tc, self.speed)
                else:
                    con = self._contact_pair(draws[q], r[i], r[j], float(b_frac[q]), self.speed)
                if con is None:
                    reason = "outside"
                    break
                xc[i], xc[j], vc[i], vc[j] = con["xi"], con["xj"], con["vi"], con["vj"]
                aims.append({"pair": (i, j), "t_c": tc, "b_over_R": float(b_frac[q])*scale, "b_max": B_MAX*scale, "P": con["P"],
                             **({"wall": con["wall"], "gap": con["gap"],
                                 "nominal_return_time": tc+con["nominal_return"]} if scene == "wall_return" else {})})
            if reason is None and follower is not None:
                target = int(follow_coin > .5)
                con = self._contact_follower(follow_draw, xc[target], vc[target], xc[1-target], vc[1-target], r[target],
                                             r[follower], t_follow-float(t_c[0]), float(b_frac[2]), self.speed)
                if con is None or np.any(con["x"] < r[follower]+1.) or np.any(con["x"] > BOX-r[follower]-1.) or any(
                        math.hypot(*(con["x"]-xc[k])) < r[follower]+r[k]+2. for k in (0, 1)):
                    reason = "outside"
                else:
                    xc[follower], vc[follower] = con["x"], con["v"]
                    aims.append({"pair": (target, follower), "t_c_nominal": float(t_follow), "b_over_R": float(b_frac[2]),
                                 "reference": "equal masses, e = 1"})
            if reason is None:
                x = np.zeros((n, 2)); v = np.zeros((n, 2))
                try:
                    for q, (i, j) in enumerate(pairs):
                        for k in (i, j):
                            x[k], v[k] = _back(xc[k], vc[k], float(t_c[q]), u, r[k], self.G0)
                    if follower is not None:          # its state was fixed at the first pair's contact time
                        x[follower], v[follower] = _back(xc[follower], vc[follower], float(t_c[0]), u, r[follower],
                                                         self.G0)
                except RuntimeError:
                    reason = "resting_wall"
            if reason is None and any(math.hypot(*(x[k]-x[i])) < r[i]+r[k]+2. for i in range(n) for k in range(i+1, n)):
                reason = "overlap"                    # 2 px clear of each other at t = -1
            if reason is None:
                error = self._first_contact_error(trajectory_id, scene, r, x, v, u, pairs[first], float(t_c[first]))
                if error is None or error > AIM_TOL:
                    reason = "not_first"
            if reason is None:
                return {"x": x, "v": v, "aims": aims, "attempts": attempt, "rejected": rejected, "error": float(error)}
            rejected[reason] += 1
        return {"x": None, "v": None, "aims": [], "attempts": tries, "rejected": rejected, "error": None}

    @staticmethod
    def _unaimed(block, r, n, speed=SPEED):
        """The unaimed initial value of v1.3 (r10 §3.4 items 5, 8) from a fixed block of uniforms [UNAIMED_TRIES, 5, 4]
        (x, y, speed, heading per disc): positions uniform in [r + 1, BOX - r - 1]^2, speeds U[SPEED], headings uniform; the
        first candidate whose first n discs are 2 px clear of each other. Uses no action and no coefficient."""
        for cand in block:
            x = r[:n, None]+1.+(BOX-2.*r[:n, None]-2.)*cand[:n, :2]
            sp = speed[0]+(speed[1]-speed[0])*cand[:n, 2]; ang = 2*math.pi*cand[:n, 3]
            v = sp[:, None]*np.stack((np.cos(ang), np.sin(ang)), -1)
            if all(math.hypot(*(x[k]-x[i])) >= r[i]+r[k]+2. for i in range(n) for k in range(i+1, n)):
                return x, v
        raise RuntimeError(f"{NAME}: no unaimed layout among {len(block)} candidates")

    def _draw_geometry_v13(self, trajectory_id, shape, aim, prefix=None):
        """Initial values under dataset v1.3 (r10 §3.4). Stream 0, fixed order: the v1.2 head (scene coin, count coin, radii,
        orientations, spins, contact-time uniforms, follower uniforms, impact parameters), then the unaimed block
        [UNAIMED_TRIES, 5, 4], then the layout attempts of the aim.
        1. The unaimed initial value is drawn first (_unaimed), before any aiming (item 8).
        2. The aim is the v1.2 contact-configuration solver (_aim_layout) with two changes: the contact times lie inside the
           prefix, t_c ~ U[max(V13_TC_MIN, t_aim - 1 - V13_TC_SPAN), t_aim - 1], and the discs are carried back under the prefix
           u[:t_aim] only (items 1, 2, 4: every registered start >= 32 >= t_aim). wall_return and three_disc aim their second
           contact after V13_FIRST_START with straight relative motion (no action), as in v1.2.
           It reads no mass, no restitution and no friction (item 7): before the first disc-disc contact no coefficient acts.
        3. If V13_AIM_TRIES layouts are rejected, the unaimed initial value is kept (item 8): the coefficients (stream 16) and
           the actions (streams 1, 21) are never redrawn and the trajectory is kept; aim_status = failed.
        aim=False is the unaimed test piece (item 5): the unaimed initial value, no aim at all (aim_status = unaimed).
        earliest_usable_start = t_aim (the initial value is a function of streams 0 and 1 up to t_aim)."""
        g = self._rng(trajectory_id, core.STREAM_INIT)
        if prefix is None:
            plan = self.plan(trajectory_id)
            t_aim = plan["t_aim"]
            u_prefix = plan["u"][:t_aim].copy()       # the only actions the aim may read
        else:                                         # explicit prefix (given_prefix): same rules, other actions
            _, t_aim, splice, cls, raw = prefix
            u_prefix = np.frombuffer(raw, dtype=np.float64).reshape(t_aim, 2).copy()
            plan = {"splice": splice, "cls": cls, "cut": splice == "split"}
        scene_coin, count_coin = g.random(), g.random()
        radii = g.uniform(*RADII, 5)
        theta = g.uniform(0., 2*math.pi, 5)
        spin = g.uniform(-SPIN0, SPIN0, 5)
        u_tc = g.random(2); u_follow = g.random(); follow_coin = g.random()
        b_frac = g.uniform(0., B_MAX, 3)
        unaimed_block = g.random((UNAIMED_TRIES, 5, 4))
        if shape is None:
            scene = TRAIN_SCENES[min(int(len(TRAIN_SCENES)*scene_coin), len(TRAIN_SCENES)-1)]
            n = SCENE_BODIES[scene]
        elif shape == "many_disc":
            scene, n = shape, 4+min(int(2*count_coin), 1)
        else:
            raise ValueError(f"{self.name}: shape must be one of {self.SHAPES} or None")
        r = radii[:n]
        x_un, v_un = self._unaimed(unaimed_block, radii, n, self.speed)
        lo = max(V13_TC_MIN, t_aim-1.-V13_TC_SPAN); hi = t_aim-1.
        if not lo <= hi:
            raise AssertionError(f"empty contact window for t_aim = {t_aim}")
        t_c = lo+(hi-lo)*u_tc
        t_follow = V13_FIRST_START+1.+(PREDICTION_TICKS-CLEAR_FRAMES)*u_follow
        found = {"x": None, "aims": [], "attempts": 0, "rejected": {}, "error": None}
        if aim:
            found = self._aim_layout(g, trajectory_id, scene, n, r, t_c, t_follow, b_frac, follow_coin, V13_FIRST_START,
                                     u_prefix, V13_AIM_TRIES)
        if found["x"] is None:
            x, v, aims, status = x_un, v_un, [], ("failed" if aim else "unaimed")
        else:
            x, v, aims, status = found["x"], found["v"], found["aims"], "aimed"
        th = theta[:n].copy() if scene == "spin_friction" else np.zeros(n)
        om = spin[:n].copy() if scene == "spin_friction" else np.zeros(n)
        return {"scene": scene, "n": n, "radii": r.copy(), "x0": x, "v0": v, "theta0": th, "omega0": om, "aims": aims,
                "attempts": found["attempts"], "rejected": found["rejected"], "aim_error": found["error"],
                "earliest_usable_start": t_aim, "protocol": self.protocol, "aim_status": status, "t_aim": t_aim,
                "splice": plan["splice"], "cls": plan["cls"], "cut_at_splice": plan["cut"],
                "contact_window": (lo, hi)}

    def _first_contact_error(self, trajectory_id, scene, r, x, v, u, pair, t_c):
        """Forward run of the production tick from t = -1 with unit masses and e = 1 (no coefficient acts before the first
        disc-disc contact). → |time of the first disc-disc contact - t_c| if that contact is `pair`, else None (another pair
        first, no contact by floor(t_c) + 1, or an error of the tick)."""
        n = len(r)
        geo = {"scene": scene, "n": n, "radii": r, "x0": x, "v0": v, "theta0": np.zeros(n), "omega0": np.zeros(n)}
        probe = Setup(self.name, trajectory_id, {**{f"m{i}": 1. for i in range(self.NMAX)}, "loss": 0., "mu_t": 0.}, {}, geo, None)
        record = {}
        y = self.initial(probe)
        try:
            for t in range(-1, int(math.floor(t_c))+1):
                y = self.tick(y, np.zeros(2) if t < 0 else u[t], probe, record=record, tick_index=t)
                hit = next((e for e in record["events"] if e[1] == "collision"), None)
                if hit is not None:
                    return abs(hit[0]-t_c) if hit[2] == pair else None
        except RuntimeError:
            return None
        return None

    @staticmethod
    def _contact_pair(u, ri, rj, b_frac, speed=SPEED):
        """Configuration of a pair just before its contact from 6 uniforms (2 speeds, 2 headings, contact point).
        → None for a degenerate relative velocity."""
        sp = speed[0]+(speed[1]-speed[0])*u[:2]
        ang_i = 2*math.pi*u[2]
        ang_j = ang_i+math.pi+(u[3]-.5)*math.pi                              # heading of j within +-90 degrees of opposite to i
        vi = sp[0]*np.array([math.cos(ang_i), math.sin(ang_i)]); vj = sp[1]*np.array([math.cos(ang_j), math.sin(ang_j)])
        R = ri+rj
        w = vj-vi; wn = math.hypot(*w)
        if wn < 1e-6:
            return None
        e = w/wn; p = np.array([-e[1], e[0]])
        d_c = -e*math.sqrt(R*R-(b_frac*R)**2)+p*b_frac*R          # d = x_j - x_i at contact, approaching along e
        P = CENTER[0]+(CENTER[1]-CENTER[0])*u[4:6]
        return {"xi": P-d_c*rj/R, "xj": P+d_c*ri/R, "vi": vi, "vj": vj, "P": P}

    @staticmethod
    def _contact_wall_return(u, ri, rj, b_frac, lead, speed=SPEED):
        """wall_return: striker i hits disc j, which sits between it and a wall. 7 uniforms (wall, relative speed, tilt of the
        line of centres, speed and direction of j, position along the wall, return time).
        At contact the line of centres n (from i to j) is within WALL_TILT of the direction to the wall and j's rim is `gap`
        from the wall. gap = W dt / 2 with W the approach speed and dt = lead + U[RETURN_LEAD]. dt is a *nominal* return time:
        it is exact, and independent of e, only in the collinear reference case (equal masses, j at rest, line of centres
        along the wall normal, head-on, no tilt: j covers gap out and back at (1 + e) W / 2 while i follows at
        (1 - e) W / 2). The generator tilts the line of centres by up to WALL_TILT, uses a non-zero impact parameter, a
        moving j and the tilt actions, so the actual second contact is later, earlier or absent, and depends on e and the
        mass ratio (light j: earlier; heavy j: later or never): that dependence is what the scene is for; how often the pair
        meets again inside the prediction window is measured (DSET2.md §5), not implied by this formula. No coefficient is used.
        lead = earlier registered start - t_c. → None if the striker would be outside the walls at the contact."""
        side = min(int(4*u[0]), 3)                       # 0: x = 0, 1: x = BOX, 2: y = 0, 3: y = BOX
        W = speed[0]+(speed[1]-speed[0])*u[1]
        axis = side//2
        to_wall = np.zeros(2); to_wall[axis] = -1. if side % 2 == 0 else 1.
        phi = math.atan2(to_wall[1], to_wall[0])+(2*u[2]-1.)*WALL_TILT
        n = np.array([math.cos(phi), math.sin(phi)])     # from i to j at contact
        beta = math.asin(b_frac)
        th = phi+math.pi+beta                            # direction e of w = v_j - v_i: d_c = -e sqrt(R^2 - b^2) + p b = R n
        e = np.array([math.cos(th), math.sin(th)])
        sj = TARGET_SPEED*u[3]; aj = 2*math.pi*u[4]
        vj = sj*np.array([math.cos(aj), math.sin(aj)]); vi = vj-W*e
        dt = lead+RETURN_LEAD[0]+(RETURN_LEAD[1]-RETURN_LEAD[0])*u[6]
        gap = .5*W*dt
        xj = np.zeros(2)
        xj[axis] = rj+gap if side % 2 == 0 else BOX-rj-gap
        xj[1-axis] = CENTER[0]+(CENTER[1]-CENTER[0])*u[5]
        xi = xj-(ri+rj)*n
        if np.any(xi < ri+1.) or np.any(xi > BOX-ri-1.):
            return None
        return {"xi": xi, "xj": xj, "vi": vi, "vj": vj, "P": xi+ri*n, "wall": side, "gap": float(gap), "nominal_return": float(dt)}

    @staticmethod
    def _contact_follower(u, xt, vt, xo, vo, rt, rf, delay, b_frac, speed=SPEED):
        """State at the first pair's contact time of a disc aimed at the target (xt, vt; its partner xo, vo). 2 uniforms
        (speed, heading). The target's path after the contact is taken from the reference outcome (equal masses, e = 1, no
        friction: the normal components of the two velocities swap) and relative motion is straight, so the disc would touch
        the target `delay` ticks later with impact parameter b. → None for a degenerate relative velocity."""
        sp = speed[0]+(speed[1]-speed[0])*u[0]; ang = 2*math.pi*u[1]
        vf = sp*np.array([math.cos(ang), math.sin(ang)])
        d = xo-xt; nrm = d/math.hypot(*d)
        v_ref = vt+float((vo-vt)@nrm)*nrm
        R = rt+rf
        w = vf-v_ref; wn = math.hypot(*w)
        if wn < 1e-6:
            return None
        e = w/wn; p = np.array([-e[1], e[0]])
        d_c = -e*math.sqrt(R*R-(b_frac*R)**2)+p*b_frac*R
        return {"x": xt+d_c-w*delay, "v": vf}

    # ———————————————— coefficients (stream 16) ————————————————
    def active_coords(self, scene, n):
        out = [f"log_r{j}" for j in range(1, n)]+["e"]
        return out+(["mu_t"] if scene == "spin_friction" else [])

    def setup(self, trajectory_id: int, mode: str = "train", shape: str | None = None, worlds: int | None = None,
              palette: str = "main", params: dict | None = None, aim: bool = True, actions=None, t_aim=None,
              sched=None) -> Setup:
        """aim=False: the unaimed test piece of v1.3 (r10 §3.4 item 5); same id, coefficients and actions, no aim.
        actions (v1.3, experiment groups): aim with actions[:t_aim] of this explicit sequence instead of the id's own plan;
        t_aim or sched (given_prefix) says where the prefix ends. Stream 0 of trajectory_id still gives every draw; the
        caller simulates with the same `actions`. meta["prefix_given"] = True."""
        if shape is not None and shape not in self.SHAPES:
            raise ValueError(f"{self.name}: shape must be one of {self.SHAPES} or None")
        prefix = None if actions is None else self.given_prefix(actions, t_aim, sched)
        if actions is None and (t_aim is not None or sched is not None):
            raise ValueError("t_aim / sched go with actions")
        geometry = self.geometry(trajectory_id, shape, aim, prefix if aim else None)
        drawn, meta = self.draw_coefficients(trajectory_id, mode, geometry["scene"], geometry["n"], worlds)
        if params is not None:
            unknown = set(params)-set(self.COEFS)
            if unknown:
                raise ValueError(f"{self.name}: unknown coefficients {sorted(unknown)}")
            drawn = {**drawn, **params}
            meta = {**meta, "override": tuple(sorted(params))}
        meta = {**meta, **self.scene_ids_of(geometry, drawn), "earliest_usable_start": geometry["earliest_usable_start"]}
        if self.protocol in PREFIX_AIM:
            meta = {**meta, "protocol": self.protocol, **{k: geometry[k] for k in ("aim_status", "t_aim", "splice", "cls", "cut_at_splice")},
                    "prefix_given": prefix is not None}
            if self.protocol == "v1.4":
                meta["attempt"] = self.attempt_of(trajectory_id)
        a = self.attempt_of(trajectory_id) if self.protocol == "v1.4" else 0
        if a:                                   # V14-integ-fix1 (Codex P2-1): the appearance stream 14 follows the attempt too
            from .textbook_m2 import _attempt
            with _attempt(a):
                look = core.appearance(self.name, trajectory_id, geometry["n"], palette)
        else:
            look = core.appearance(self.name, trajectory_id, geometry["n"], palette)
        return Setup(self.name, trajectory_id, drawn, meta, geometry, look)

    def earliest_usable_start(self, trajectory_id: int, shape: str | None = None, aim: bool = True) -> int:
        """First prediction start t0 that windows of this id may use (spec v1.2 §3.8): ceil of the last aimed contact time
        that was integrated back under the actions. Windows with t0 below it are used by no arm (training, validation, test).
        Depends on stream 0 and the id only, never on a coefficient or an action."""
        return self.geometry(trajectory_id, shape, aim)["earliest_usable_start"]

    def _quantiles(self, q, zero):
        """Training-prior quantiles of the combo coordinates (log_r1 from the triangular law of a log-mass difference)."""
        names = list(self.COEFS)
        w = self.MASS_LOG_WIDTH
        d = (q[names.index("m1")]-q[names.index("m0")])*w            # ln m1 - ln m0 (both log-uniform, same width)
        return {"log_r1": (_log_ratio_cdf(d, w), False), "loss": (q[names.index("loss")], zero[names.index("loss")]),
                "mu_t": (q[names.index("mu_t")], zero[names.index("mu_t")])}

    def draw_coefficients(self, trajectory_id, mode, scene, n, worlds=None):
        """Stream 16, PRAND rules (core.draw_params) applied to the identifiable coordinates of the scene:
        1. repeat: a [7, 2] block of U(0, 1) (quantile, zero gate) for m0..m4, loss, mu_t until no *active* combo corner is hit
           (a corner is active when both its coordinates exist in the scene; mu_t exists only in spin_friction);
        2. combo: one integer picks an active corner, two U(0, 1) put its pair inside (zero gates off); log_r1 is moved by
           changing m1 (m0 fixed: absolute masses are a gauge);
           extrap: one integer picks an active coordinate; log_r_j: |ln(m_j / m_0)| ~ U[ln 16, ln 32] with a random sign
           (m_j = m_0 e^rho; absolute masses may leave [0.25, 4], a gauge, ratios are what is extrapolated); loss: [0.8, 0.9]
           (e in [0.1, 0.2]); mu_t: [0.25, 0.35].
        Coefficients a scene does not use are still drawn (fixed consumption) and recorded; their coordinates are NaN.
        worlds = K (DSET2-fix1, Codex P1): a world is the whole coefficient vector and must not depend on the scene its
        trajectories happen to get (core.param_id: K worlds, each with many initial values). So with worlds every corner
        and every coordinate counts as active in steps 1 and 2 (the draw is a function of id mod K and the mode only); a
        combo corner or extrapolated coordinate that the trajectory's scene does not have is recorded as combo_world /
        extrap_world and meta["combo"] / meta["extrap"] stay empty (the trajectory is then not a held-out item of its scene)."""
        if mode not in core.MODES:
            raise ValueError(f"mode must be one of {core.MODES}")
        names = list(self.COEFS)
        pid = core.param_id(trajectory_id, worlds)
        # acceptance retry: the coefficients are redrawn too, except with worlds (a world's coefficients are shared by its ids)
        g = (core.rng(self.name, pid, core.STREAM_PARAM) if worlds is not None
             else self._rng(trajectory_id, core.STREAM_PARAM, pid))
        in_scene = set(self.active_coords(scene, n))
        active = in_scene if worlds is None else set(self.COORDS)
        combos = [c for c in self.COMBOS if all(k in active or k == "loss" for k, _ in c)]
        while True:
            block = g.random((len(names), 2))
            q = block[:, 0].copy()
            zero = [block[i, 1] < self.COEFS[k].p_zero for i, k in enumerate(names)]
            qs = self._quantiles(q, zero)
            hit = any(all(not qs[k][1] and (qs[k][0] >= 1.-core.COMBO_QUANTILE if side == "hi" else qs[k][0] < core.COMBO_QUANTILE)
                          for k, side in c) for c in combos)
            if not hit:
                break
        params = {k: (0. if zero[i] else self.COEFS[k].value(float(q[i]))) for i, k in enumerate(names)}
        meta = {"mode": mode, "param_id": pid}
        if mode == "combo":
            j = int(g.integers(len(combos))); x = g.random(2)
            for (k, side), xi in zip(combos[j], x):
                qq = 1.-core.COMBO_QUANTILE*xi if side == "hi" else core.COMBO_QUANTILE*xi
                if k == "log_r1":
                    params["m1"] = params["m0"]*math.exp(_log_ratio_ppf(qq, self.MASS_LOG_WIDTH))
                else:
                    params[k] = self.COEFS[k].value(qq)
            corner = tuple(k for k, _ in combos[j])
            if worlds is None or all(k in in_scene or k == "loss" for k in corner):
                meta["combo"] = corner
            else:
                meta["combo"], meta["combo_world"] = (), corner
        elif mode == "extrap":
            cands = [c for c in self.COORDS if c in active]
            c = cands[int(g.integers(len(cands)))]
            x, sign = g.random(), g.random()
            if c.startswith("log_r"):
                rho = self.RATIO_EXTRAP[0]+(self.RATIO_EXTRAP[1]-self.RATIO_EXTRAP[0])*x
                params[f"m{c[-1]}"] = params["m0"]*math.exp(rho if sign < .5 else -rho)
            else:
                k = self.COORD_COEF[c]
                params[k] = self.COEFS[k].value(x, extrap=True)
            if worlds is None or c in in_scene:
                meta["extrap"] = c
            else:
                meta["extrap"], meta["extrap_world"] = None, c
        meta["zero"] = tuple(k for i, k in enumerate(names) if zero[i] and params[k] == 0.)
        return params, meta

    def coordinates(self, setup) -> dict:
        p = setup.params; n = self.n_of(setup); scene = setup.geometry["scene"]
        nan = float("nan")
        out = {f"log_r{j}": (math.log(p[f"m{j}"]/p["m0"]) if j < n else nan) for j in range(1, 5)}
        out["e"] = 1.-p["loss"]
        out["mu_t"] = p["mu_t"] if scene == "spin_friction" else nan
        return out

    # ———————————————— scene ids (spec §16.1 rule 4) ————————————————
    def scene_ids_of(self, geometry, params=None) -> dict:
        """generator_scene_id: the scene of the counting rules. identifiable_mechanism_id: the class a model can tell apart from
        the allowed context and actions; every M3 scene is visible (body count, orientation markers), so the two coincide."""
        sid = f"{self.name}/{geometry['scene']}"
        return {"generator_scene_id": sid, "identifiable_mechanism_id": sid}

    def context_events(self, events, scene):
        """The collisions that can put a context into the event-conditioned subset (spec §3.2 I2: events placed by aiming with
        initial values and geometry only, so their rate must not depend on a coefficient). Non-degenerate disc-disc collisions;
        in wall_return only the first one in time: whether and when the pair meets again depends on the mass ratio and e by
        design, it is an outcome to predict, not a condition to select contexts on. "First in time" is the aimed contact in
        about 99 % of the wall_return trajectories (it is not matched against the aim record; in the rest a wall bounce came
        first and the first collision, whenever it happens, still is the only one that can condition a context)."""
        co = [e for e in events if e[1] == "collision" and not e[3]]
        return co[:1] if str(scene).endswith("wall_return") else co

    # ———————————————— state ————————————————
    @staticmethod
    def unpack(y, n):
        return (y[:2*n].reshape(n, 2), y[2*n:4*n].reshape(n, 2), y[4*n], y[4*n+1], y[4*n+2:5*n+2], y[5*n+2:6*n+2])

    @staticmethod
    def pack(x, v, W, D, th, om):
        return np.concatenate((np.ravel(x), np.ravel(v), [W, D], np.ravel(th), np.ravel(om)))

    def masses(self, setup):
        """Declared masses (before a V4 swap; the swap acts inside the dynamics only, _masses_at)."""
        return np.array([setup.params[f"m{i}"] for i in range(self.n_of(setup))], dtype=np.float64)

    def _masses_at(self, setup, tick_index):
        m = np.array([setup.params[f"m{i}"] for i in range(self.n_of(setup))], dtype=np.float64)
        v = setup.meta.get("violation")
        if v is not None and v["op"] == "V4" and tick_index >= v["t_v"]:
            m[[0, 1]] = m[[1, 0]]
        return m

    def inertia(self, m, setup):
        return .5*m*setup.geometry["radii"]**2

    def initial(self, setup):
        geo = setup.geometry
        return self.pack(geo["x0"], geo["v0"], 0., 0., geo["theta0"], geo["omega0"])

    # ———————————————— dynamics ————————————————
    def violation_active(self, setup, tick_index):
        v = setup.meta.get("violation")
        return v is not None and tick_index >= v["t_v"]

    def with_violation(self, setup: Setup, op: str, dose: float, t_v: int) -> Setup:
        if op not in self.VIOLATIONS:
            raise ValueError(f"{self.name}: violation operator must be one of {tuple(self.VIOLATIONS)}")
        if type(t_v) is not int or not 0 <= t_v:
            raise ValueError("t_v must be a non-negative int tick")
        return Setup(setup.system, setup.trajectory_id, setup.params,
                     {**setup.meta, "violation": {"op": op, "dose": float(dose), "t_v": t_v}}, setup.geometry, setup.appearance)

    def _restitution(self, setup, violated, approach, quick):
        """e of one collision. Elastic when the approach is slower than REST_SPEED or when one of the two discs had another
        disc-disc collision less than T_CONTACT earlier in the tick (quick) — module docstring, inelastic collapse."""
        v = setup.meta.get("violation")
        if violated and v is not None and v["op"] == "V2":
            return v["dose"]
        return 1. if quick or approach < REST_SPEED else 1.-setup.params["loss"]

    def _mu_t(self, setup):
        return setup.params["mu_t"] if setup.geometry["scene"] == "spin_friction" else 0.

    def _flight(self, y, n, a, m, tau):
        x, v, W, D, th, om = self.unpack(y, n)
        dx = v*tau+.5*a[None, :]*tau*tau
        W = W+float(np.sum(m*(dx@a)))
        return self.pack(x+dx, v+a[None, :]*tau, W, D, th+om*tau, om)

    def _impulse(self, y, n, i, j, m, setup, violated, tick_index, k_in_tick, quick=False):
        """Exact collision map of the pair (i, j) at contact. → (new state, normal approach speed)."""
        x, v, W, D, th, om = (np.array(z, copy=True) if isinstance(z, np.ndarray) else z for z in self.unpack(y, n))
        r = setup.geometry["radii"]
        d = x[j]-x[i]; nrm = d/math.hypot(d[0], d[1]); tng = np.array([-nrm[1], nrm[0]])
        vn = float((v[i]-v[j])@nrm)
        if vn <= 0.:
            return self.pack(x, v, W, D, th, om), vn
        e = self._restitution(setup, violated, vn, quick)
        mu = m[i]*m[j]/(m[i]+m[j])
        Jn = (1.+e)*mu*vn
        v[i] = v[i]-Jn/m[i]*nrm; v[j] = v[j]+Jn/m[j]*nrm
        D = D+.5*mu*(1.-e*e)*vn*vn
        mut = self._mu_t(setup)
        if mut > 0.:
            I = self.inertia(m, setup)
            s = float((v[i]-v[j])@tng)+om[i]*r[i]+om[j]*r[j]
            kt = 1./m[i]+1./m[j]+r[i]**2/I[i]+r[j]**2/I[j]
            Jt = math.copysign(min(mut*Jn, abs(s)/kt), s)
            v[i] = v[i]-Jt/m[i]*tng; v[j] = v[j]+Jt/m[j]*tng
            om[i] = om[i]-Jt*r[i]/I[i]; om[j] = om[j]-Jt*r[j]/I[j]
            D = D+abs(Jt)*(abs(s)-.5*kt*abs(Jt))
        viol = setup.meta.get("violation")
        if violated and viol is not None and viol["op"] == "V1":
            # direction from stream 18, keyed by (tick, collision index within the tick): continuation from any tick repeats it
            gv = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                core.entropy(self.name, setup.trajectory_id, core.STREAM_VIOLATION)+[int(tick_index), int(k_in_tick)])))
            ang = gv.uniform(0., 2*math.pi)
            dp = viol["dose"]*np.array([math.cos(ang), math.sin(ang)])
            D = D-(float(v[i]@dp)+.5*float(dp@dp)/m[i])     # kinetic energy the extra impulse adds, booked as negative dissipation
            v[i] = v[i]+dp/m[i]
        return self.pack(x, v, W, D, th, om), vn

    def tick(self, state, u, setup, substeps=None, record=None, tick_index=0):
        if substeps is not None:
            return self._reference_tick(state, u, setup, substeps, record, tick_index)
        n = self.n_of(setup)
        a = self.G0*np.asarray(u, dtype=np.float64)
        violated = self.violation_active(setup, tick_index)
        m = self._masses_at(setup, tick_index)
        r = setup.geometry["radii"]
        passthrough = violated and setup.meta["violation"]["op"] == "V3"
        events = None if record is None else record.setdefault("events", [])
        detail = record is not None and record.get("detail", False)
        y = np.asarray(state, dtype=np.float64).copy()
        x0 = y[:2*n].reshape(n, 2)
        if np.any(x0 < r[:, None]-WALL_TOL) or np.any(x0 > BOX-r[:, None]+WALL_TOL):
            raise RuntimeError(f"{self.name}: a disc is beyond a wall at the start of tick {tick_index}")
        rem, t = 1., float(tick_index)
        count = 0                      # collisions so far in this tick (keys the V1 direction)
        last = [-math.inf]*n           # time of each disc's latest disc-disc collision in this tick (no memory across ticks)
        for _ in range(MAX_EVENTS_PER_TICK):
            x, v = y[:2*n].reshape(n, 2), y[2*n:4*n].reshape(n, 2)
            best, key = None, None
            for i in range(n):
                for k in range(2):
                    for side, c, vv, aa in ((0, x[i, k]-r[i], v[i, k], a[k]), (1, BOX-r[i]-x[i, k], -v[i, k], -a[k])):
                        tau = _wall_time(c, vv, aa, rem)
                        if tau is not None and (best is None or tau < best):
                            best, key = tau, ("wall", (i, 2*k+side))
            if not passthrough:
                for i in range(n):
                    for j in range(i+1, n):
                        tau = _pair_time(x[j]-x[i], v[j]-v[i], r[i]+r[j], rem)
                        if tau is not None and (best is None or tau < best):
                            best, key = tau, ("collision", (i, j))
            if best is None:
                return self._flight(y, n, a, m, rem)
            y = self._flight(y, n, a, m, best) if best > 0. else y
            kind, bodies = key
            pre = y.copy() if detail else None
            if kind == "wall":
                i, side = bodies; axis = side//2
                vel = y[2*n:4*n].reshape(n, 2)
                speed = abs(vel[i, axis])
                vel[i, axis] = -vel[i, axis]
                quick = False
            else:
                now = t+best
                quick = now-last[bodies[0]] < T_CONTACT or now-last[bodies[1]] < T_CONTACT
                y, speed = self._impulse(y, n, bodies[0], bodies[1], m, setup, violated, tick_index, count, quick)
                last[bodies[0]] = last[bodies[1]] = now
                count += 1
            if events is not None:      # last field: regularised (slow or quick) contact, e = 1 was used; never counted as an event
                events.append((t+best, kind, bodies, bool(quick or speed < NONDEGENERATE_SPEED)))
            if detail:          # I0: the state just before and after every event (per-collision conservation checks)
                record.setdefault("event_states", []).append((t+best, kind, bodies, pre, y.copy(), m.copy()))
            rem -= best; t += best
            if rem <= 0.:
                # F4 (corner, chains of touching discs): events due at this same instant (a corner reached exactly at the
                # tick end, a disc pushed onto a wall by the last impulse) are resolved now, so no tick-end state is left
                # half-resolved; with rem = 0 only zero-time events can be found, and the final zero-length flight is exact.
                rem = 0.
        raise RuntimeError(f"{self.name}: more than {MAX_EVENTS_PER_TICK} events in one tick")

    # ———————————————— independent reference integrator (I0 only) ————————————————
    def _reference_impulse(self, v, om, x, i, j, m, setup, violated, rapid=False):
        """Same physics as _impulse, written in the centre-of-mass frame (normal) and with the generic effective mass (tangent)."""
        r = setup.geometry["radii"]
        nrm = (x[j]-x[i])/np.linalg.norm(x[j]-x[i]); tng = np.array([-nrm[1], nrm[0]])
        ui, uj = float(v[i]@nrm), float(v[j]@nrm)
        if ui-uj <= 0.:
            return v, om, 0., ui-uj
        viol = setup.meta.get("violation")
        if violated and viol is not None and viol["op"] == "V2":
            e = viol["dose"]
        else:                                   # written out again on purpose: slow or rapid-succession contacts are elastic
            e = 1.-setup.params["loss"] if (ui-uj >= REST_SPEED and not rapid) else 1.
        ucm = (m[i]*ui+m[j]*uj)/(m[i]+m[j])
        ui2, uj2 = ucm-e*(ui-ucm), ucm-e*(uj-ucm)
        Jn = m[j]*(uj2-uj)
        v = v.copy(); om = om.copy()
        v[i] = v[i]+(ui2-ui)*nrm; v[j] = v[j]+(uj2-uj)*nrm
        mut = self._mu_t(setup)
        if mut > 0.:
            I = .5*m*r**2
            slip = float((v[i]-v[j])@tng)+om[i]*r[i]+om[j]*r[j]
            # impulse P on j along +t (and -P on i) changes the slip by -P (1/m_i + 1/m_j + r_i^2/I_i + r_j^2/I_j)
            eff = 1./(1./m[i]+1./m[j]+r[i]*r[i]/I[i]+r[j]*r[j]/I[j])
            P = float(np.clip(slip*eff, -mut*Jn, mut*Jn))
            v[i] = v[i]-P*tng/m[i]; v[j] = v[j]+P*tng/m[j]
            om[i] = om[i]-P*r[i]/I[i]; om[j] = om[j]-P*r[j]/I[j]
        return v, om, Jn, ui-uj

    def _reference_tick(self, state, u, setup, substeps, record, tick_index):
        """Fixed sub-steps h = 1 / substeps; contacts and wall crossings are detected at sub-step ends (overlap / outside) and
        their time found by bisection on the exact flight map; then the reference impulse or reflection. Energy bookkeeping is
        not carried (the I0 budget check uses the production path); positions, velocities, spins and event times are compared."""
        if type(substeps) is not int or substeps < 1:
            raise ValueError("substeps must be a positive int")
        n = self.n_of(setup)
        a = self.G0*np.asarray(u, dtype=np.float64)
        violated = self.violation_active(setup, tick_index)
        m = self._masses_at(setup, tick_index)
        r = setup.geometry["radii"]
        passthrough = violated and setup.meta["violation"]["op"] == "V3"
        events = None if record is None else record.setdefault("events", [])
        x, v, W, D, th, om = (np.array(z, copy=True) if isinstance(z, np.ndarray) else z
                              for z in self.unpack(np.asarray(state, dtype=np.float64), n))
        h = 1./substeps
        previous = {}                  # disc -> time of its latest disc-disc collision in this tick

        def fly(x, v, th, tau):
            return x+v*tau+.5*a[None, :]*tau*tau, v+a[None, :]*tau, th+om*tau

        def violations(x, v):
            out = []
            for i in range(n):
                for k in range(2):
                    if x[i, k] < r[i] and v[i, k] < 0.:
                        out.append(("wall", (i, 2*k)))
                    if x[i, k] > BOX-r[i] and v[i, k] > 0.:
                        out.append(("wall", (i, 2*k+1)))
            if not passthrough:
                for i in range(n):
                    for j in range(i+1, n):
                        d = x[j]-x[i]
                        if d@d < (r[i]+r[j])**2 and (v[i]-v[j])@d > 0.:
                            out.append(("collision", (i, j)))
            return out

        for k in range(substeps):
            t0 = tick_index+k*h; rem = h; t = t0
            for _ in range(MAX_EVENTS_PER_TICK):
                x1, v1, th1 = fly(x, v, th, rem)
                bad = violations(x1, v1)
                if not bad:
                    x, v, th = x1, v1, th1
                    break
                lo, hi = 0., rem
                for _ in range(BISECTION):
                    mid = .5*(lo+hi)
                    xm, vm, _ = fly(x, v, th, mid)
                    if violations(xm, vm):
                        hi = mid
                    else:
                        lo = mid
                x, v, th = fly(x, v, th, hi)
                kind, bodies = violations(x, v)[0]
                if kind == "wall":
                    i, side = bodies; speed = abs(v[i, side//2]); v[i, side//2] = -v[i, side//2]
                    rapid = False
                else:
                    when = t+hi
                    rapid = any(b in previous and when-previous[b] < T_CONTACT for b in bodies)
                    v, om, _, speed = self._reference_impulse(v, om, x, bodies[0], bodies[1], m, setup, violated, rapid)
                    previous[bodies[0]] = previous[bodies[1]] = when
                if events is not None:
                    events.append((t+hi, kind, bodies, bool(rapid or speed < NONDEGENERATE_SPEED)))
                rem -= hi; t += hi
                if rem <= 0.:
                    break
            else:
                raise RuntimeError(f"{self.name}: reference integrator stuck")
        return self.pack(x, v, W, D, th, om)

    def check(self, state, setup) -> None:
        if not np.isfinite(state).all():
            raise ValueError(f"{self.name} diverged")

    # ———————————————— truth (spec §3.6) ————————————————
    def readout_target(self, states, setup):
        n = self.n_of(setup)
        return np.asarray(states)[:, :2*n].reshape(len(states), n, 2)

    def marker_tips(self, states, setup):
        """Observable orientation: the marker's outer end, centre + 0.85 r (cos theta, sin theta) [F, n, 2]."""
        n = self.n_of(setup); s = np.asarray(states)
        x = s[:, :2*n].reshape(len(s), n, 2); th = s[:, 4*n+2:5*n+2]
        rr = MARKER[1]*setup.geometry["radii"]
        return x+np.stack((rr*np.cos(th), rr*np.sin(th)), -1)

    def observable_state(self, states, setup):
        """I1a-obs input: disc positions, plus the marker ends in spin_friction (the radii are geometry, given separately)."""
        x = self.readout_target(states, setup)
        if setup.geometry["scene"] == "spin_friction":
            return np.concatenate((x, self.marker_tips(states, setup)), 1)
        return x

    def hidden(self, states, setup=None):
        """Fixed-width hidden state [F, 6 * NMAX]: positions, velocities (2 NMAX each), orientations, spins (NMAX each), NaN pad.
        Without a setup the body count is read from the state width 6 n + 2."""
        states = np.asarray(states)
        n = self.n_of(setup) if setup is not None else (states.shape[-1]-2)//6
        if states.shape[-1] != 6*n+2:
            raise ValueError("state width does not match the body count")
        N = self.NMAX
        out = np.full((len(states), 6*N), np.nan)
        out[:, :2*n] = states[:, :2*n]
        out[:, 2*N:2*N+2*n] = states[:, 2*n:4*n]
        out[:, 4*N:4*N+n] = states[:, 4*n+2:5*n+2]
        out[:, 5*N:5*N+n] = states[:, 5*n+2:6*n+2]
        return out

    def kinetic(self, states, setup):
        n = self.n_of(setup); m = self.masses(setup); s = np.asarray(states)
        v = s[:, 2*n:4*n].reshape(len(s), n, 2); om = s[:, 5*n+2:6*n+2]
        return .5*np.einsum("i,fi->f", m, (v**2).sum(-1))+.5*np.einsum("i,fi->f", self.inertia(m, setup), om**2)

    def energy(self, states, setup):
        return self.kinetic(states, setup)

    def potential(self, states, setup):
        return np.zeros(len(states))

    def energy_scale(self, state, setup):
        """Initial kinetic energy + sum_i m_i (1 px/tick)^2 (the declared reference, spec §3.2; as M1/M2)."""
        return float(self.kinetic(np.asarray(state)[None], setup)[0]+self.masses(setup).sum())

    def momentum(self, states, setup):
        n = self.n_of(setup); m = self.masses(setup); s = np.asarray(states)
        return np.einsum("i,fid->fd", m, s[:, 2*n:4*n].reshape(len(s), n, 2))

    def angular_momentum(self, states, setup, origin=(128., 128.)):
        """Orbital about origin plus spin (spin is 0 outside spin_friction)."""
        n = self.n_of(setup); m = self.masses(setup); s = np.asarray(states)
        x = s[:, :2*n].reshape(len(s), n, 2)-np.asarray(origin); v = s[:, 2*n:4*n].reshape(len(s), n, 2)
        om = s[:, 5*n+2:6*n+2]
        return np.einsum("i,fi->f", m, x[..., 0]*v[..., 1]-x[..., 1]*v[..., 0])+om@self.inertia(m, setup)

    def truth(self, setup: Setup, u) -> dict:
        """Ground truth beyond the frames (spec §3.6): states (tick -1..H), per-term forces at every frame (the tilt force on
        each disc; collisions are impulses and are listed as events), energies, momentum, angular momentum, work, dissipation,
        events, coefficients, scene ids and meta."""
        u = core.check_actions(u)
        rec = {}
        states = self.trajectory(setup, u, record=rec)
        ticks = np.arange(self.first_tick(), len(u)+1)
        m = self.masses(setup)
        terms = []
        for t in ticks:
            ut = np.zeros(2) if t < 0 or t >= len(u) else u[t]
            terms.append({f"tilt_{i}": (m[i]*self.G0*ut).tolist() for i in range(self.n_of(setup))})
        n = self.n_of(setup)
        return {"ticks": ticks, "u": u, "states": states, "terms": terms, "kinetic": self.kinetic(states, setup),
                "energy": self.energy(states, setup), "work": states[:, 4*n], "dissipation": states[:, 4*n+1],
                "momentum": self.momentum(states, setup), "angular_momentum": self.angular_momentum(states, setup),
                "events": rec.get("events", []), "params": dict(setup.params), "meta": dict(setup.meta),
                "E_scale": self.energy_scale(states[0], setup), **self.scene_ids(setup),
                "earliest_usable_start": setup.geometry["earliest_usable_start"]}

    def applicability(self, truth, t0, T) -> dict:
        """Per-law applicability of the window [t0, t0 + T] (spec §3.6 item 7). Walls break L4 / L10 / L11; L1, L4, L10 need
        u = 0; L3 and L5 need a disc-disc collision in the window (L5's conservation form needs e = 1 and mu_t = 0);
        L12 needs a collision in spin_friction with mu_t > 0; L13 needs a non-zero tilt."""
        u = truth["u"][t0:t0+T]
        ev = [e for e in truth["events"] if t0 <= e[0] < t0+T]
        walls = any(e[1] == "wall" for e in ev)
        coll = any(e[1] == "collision" and not e[3] for e in ev)
        free = not np.any(u)
        p = truth["params"]
        spin = truth["generator_scene_id"].endswith("/spin_friction")
        return {"L1": free and not walls and not coll, "L3": coll, "L4": free and not walls, "L5": coll,
                "L5_conservation": coll and p["loss"] == 0. and (not spin or p["mu_t"] == 0.),
                "L10": free and not walls, "L11": not walls, "L12": coll and spin and p["mu_t"] > 0.,
                "L13": bool(np.any(u)) and not walls, "events": True}

    # ———————————————— rendering ————————————————
    def draw(self, states, setup: Setup, resolution: int = 256, background: str = "grid") -> np.ndarray:
        """Discs (radius from the geometry, colour from stream 14); spin_friction also draws each disc's orientation marker,
        a radial segment from 0.25 r to 0.85 r (fixed width; never encodes a coefficient). Masses, e and mu_t are not drawn."""
        states = np.asarray(states, dtype=np.float64)
        n = self.n_of(setup)
        canvas = Canvas(len(states), resolution, background)
        colors = setup.appearance["colors"]
        r = setup.geometry["radii"]
        spin = setup.geometry["scene"] == "spin_friction"
        for f, s in enumerate(states):
            x = s[:2*n].reshape(n, 2); th = s[4*n+2:5*n+2]
            for i in range(n):
                canvas.disc(f, x[i], r[i], colors[i])
                if spin:
                    e = np.array([math.cos(th[i]), math.sin(th[i])])
                    canvas.polyline(f, np.stack((x[i]+MARKER[0]*r[i]*e, x[i]+MARKER[1]*r[i]*e)), 1.2, MARKER_COLOR)
        return canvas.finish()


MODEL = UnequalCollisions()                       # spec=2 data (DSET2); the registry entry until the v1.3 switch
MODEL_V13 = UnequalCollisions(protocol="v1.3")    # dataset v1.3 (r10): prefix aim; actions from MODEL_V13.actions(id)
core.check_table({k: v for k, v in MODEL.COEFS.items()}, ())

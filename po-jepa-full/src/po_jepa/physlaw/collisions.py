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
import math

import numpy as np

from . import core, time_index
from .core import Coef, LawModel, Setup
from .render import MARKER_COLOR, Canvas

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

# aiming (stream 0), card M3 with the DSET2 range freeze (docs/segments/DSET2.md §2; the card's values are [提议]):
# impact parameter b in [0, 0.9 (r_i + r_j)] (= [0, 1.8 r] for equal radii, card); speeds U[3, 7] px/tick (card: U[2, 6]); the
# second disc of an aimed pair heads within +-90 degrees of opposite to the first (card: any direction), so the approach speed
# is at least sqrt(v_i^2 + v_j^2): slow catch-up contacts carried almost no information on the mass ratio (I1a);
# contact tick on the dataset clock (the initial value is drawn at t = -1, spec §3.8), anchored by anchor_window()
SPEED = (3., 7.)
B_MAX = .9
RADII = (10., 14.)
SPIN0 = .3                   # rad / tick: initial spins U[-SPIN0, SPIN0] (spin_friction): rim speed up to ~4 px/tick
CENTER = (64., 192.)         # contact points of the aimed pairs: uniform in the admissible part of this square
FOLLOW_DELAY = (1., 4.)      # three_disc / many_disc: the extra disc is aimed at a target's free path this long after t_c
OUTER_TRIES, INNER_TRIES = 2000, 100   # rejection budget of the aiming (whole layout / one pair or follower)
CLEAR_FRAMES = 3             # raw frames of the context strictly before and strictly after the anchored contact (>= 2: spec §3.2 I7)
MARKER = (.25, .85)          # orientation marker: radial segment from 0.25 r to 0.85 r


def anchor_window(trajectory_id, scene=None):
    """(lo, hi) for the first contact time t_c of an id with registered starts a < b (time_index.registered_starts):
    - context of b (pair encoding: raw frames b - K - 1 .. b): at least CLEAR_FRAMES frames strictly before and strictly after
      the contact, i.e. b - K - 2 + CLEAR_FRAMES < t_c < b + 1 - CLEAR_FRAMES;
    - prediction of a (frames a + 1 .. a + K): the contact at least one tick after a (the frames given to the model are all
      before it) with at least CLEAR_FRAMES frames after it, i.e. a + 1 <= t_c < a + K + 1 - CLEAR_FRAMES.
    wall_return: the first contact sits in the context of the *earlier* start a with the same clearances (the return and the
    second contact are aimed at a's prediction), which also keeps the tilt drift before the contact small (median 0.5 - 8 px)."""
    a, b = time_index.registered_starts(trajectory_id)
    K = time_index.K_CONTEXT
    if scene == "wall_return":
        return float(a-K-2+CLEAR_FRAMES), float(a+1-CLEAR_FRAMES)
    lo = max(b-K-2+CLEAR_FRAMES, a+1)
    hi = min(b+1-CLEAR_FRAMES, a+K+1-CLEAR_FRAMES)
    if not lo < hi:
        raise AssertionError(f"empty anchor window for starts {(a, b)}")
    return float(lo), float(hi)


def _clear_until(d, w, R, tau):
    """True when two free straight paths (relative start d, relative velocity w) stay more than R apart on [0, tau]."""
    A = float(w@w)
    t = 0. if A == 0. else min(max(-float(d@w)/A, 0.), tau)
    return math.hypot(*(d+w*t)) > R


def _log_ratio_cdf(d, w):
    """CDF of ln m_j - ln m_0 for two independent log-uniform masses on an interval of log-width w (triangular on [-w, w])."""
    d = min(max(d, -w), w)
    return (d+w)**2/(2*w*w) if d <= 0. else 1.-(w-d)**2/(2*w*w)


def _log_ratio_ppf(q, w):
    return -w+w*math.sqrt(2*q) if q <= .5 else w-w*math.sqrt(2*(1.-q))


def _wall_time(c, v, a, rem):
    """Earliest tau in [0, rem] at which a gap c + v tau + a tau^2 / 2 (c >= ~0) reaches 0 while closing; None if none.
    The closing root of a quadratic is tau_- = (-v - s) / a (s = sqrt(v^2 - 2 a c)); computed without cancellation.
    c <= 0 is a disc on the wall (the caller rejects a gap below -WALL_TOL; a contact just resolved leaves c = 0 up to
    rounding, of either sign): closing (v < 0) is a contact now; leaving (v > 0) against a tilt that pushes back (a < 0) returns
    at tau = -2 v / a (DSET2-fix1, Codex P1: this root used to be dropped and the disc went through the wall); v = 0 with
    a < 0 is a disc pressed onto the wall at rest, which this model (instantaneous elastic wall contacts) does not define."""
    if c <= 0.:
        if v < 0.:
            return 0.
        if a < 0.:
            if v == 0.:
                raise RuntimeError("unequal_collisions: resting wall contact (a disc at rest pressed onto a wall by the tilt)")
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
    name = "unequal_collisions"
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

    # ———————————————— geometry and initial values (stream 0) ————————————————
    def n_bodies(self, geometry):
        return geometry["n"]

    def n_of(self, setup):
        return setup.geometry["n"]

    def geometry(self, trajectory_id, shape):
        """Stream 0, fixed consumption order (independent of shape and coefficients): scene coin, count coin, radii (5),
        orientations (5), spins (5), the anchored contact times (2), the follower delay and target coin, the impact parameters
        (3), then per aimed pair speeds, directions and contact point, redrawn until the discs fit and do not overlap at t = -1. Uses no coefficient.

        Aiming (card M3, with the contact time anchored to the windows; DSET2): a pair (i, j) gets speeds U[SPEED], the first
        heading U[0, 2pi) and the second within 90 degrees of the opposite heading, an impact parameter b = U[0, 0.9] (r_i + r_j) and a contact tick t_c; positions at t = -1 are put back along the
        free straight paths, so without walls and with no other disc in the way the pair touches at t_c whatever the masses,
        restitution and tilt (the common acceleration does not change relative motion). The contact point P is uniform in the
        part of [64, 192]^2 that keeps both starts inside the walls. t_c ~ U(anchor_window(id)): the id's two registered starts
        a < b (time_index.registered_starts) and t_c inside the context of b and the prediction of a, with at least three frames
        on each side, so every registered window shows the collision (one in its context, the other in its prediction). The card's
        U[1, 10] put it in the first contexts only (33 % of contexts, 7 % of prediction windows, DSET2 scan).
        wall_return: pair (0, 1) aimed by _aim_wall_return (same anchored t_c; disc 1 between disc 0 and a wall).
        two_disc / spin_friction: pair (0, 1). three_disc: pair (0, 1), and disc 2 aimed at the free (pre-collision) path of
        disc 0 or 1 (coin) for t_c + delta, delta ~ U[1, 4], on a path that stays clear of discs 0 and 1 until t_c (so the
        anchored contact happens first); whether disc 2 then meets anything is physics (the target has collided). many_disc:
        pairs (0, 1) and (2, 3) with independent anchored contact times, the second pair on paths that stay clear of the first
        until the earlier of the two contacts (so that one happens as aimed; the later one unless an outgoing disc interferes), and for n = 5 disc 4 aimed like disc 2 of three_disc."""
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        scene_coin, count_coin = g.random(), g.random()
        radii = g.uniform(*RADII, 5)
        theta = g.uniform(0., 2*math.pi, 5)
        spin = g.uniform(-SPIN0, SPIN0, 5)
        lo, hi = anchor_window(trajectory_id, None if shape is not None else
                               TRAIN_SCENES[min(int(len(TRAIN_SCENES)*scene_coin), len(TRAIN_SCENES)-1)])
        t_c = g.uniform(lo, hi, 2)
        delta = g.uniform(*FOLLOW_DELAY); follow_coin = g.random()
        b_frac = g.uniform(0., B_MAX, 3)          # pair (0, 1), pair (2, 3), follower: drawn once, never redrawn by the rejection
        if shape is None:
            scene = TRAIN_SCENES[min(int(len(TRAIN_SCENES)*scene_coin), len(TRAIN_SCENES)-1)]
            n = SCENE_BODIES[scene]
        elif shape == "many_disc":
            scene, n = shape, 4+min(int(2*count_coin), 1)
        else:
            raise ValueError(f"{self.name}: shape must be one of {self.SHAPES} or None")
        r = radii[:n]
        pairs = [(0, 1)]+([(2, 3)] if scene == "many_disc" else [])
        follower = 2 if scene == "three_disc" else (4 if scene == "many_disc" and n == 5 else None)
        attempts = 0
        t_first = float(min(t_c[:len(pairs)]))      # all aimed discs are on their free paths until the earliest aimed contact
        for _ in range(OUTER_TRIES):
            x = np.zeros((n, 2)); v = np.zeros((n, 2)); aims = []
            ok = True
            for p_i, (i, j) in enumerate(pairs):
                for _ in range(INNER_TRIES):
                    attempts += 1
                    if scene == "wall_return":
                        aim = self._aim_wall_return(g, r[i], r[j], float(t_c[p_i]), float(b_frac[p_i])*WALL_B_SCALE,
                                                    time_index.registered_starts(trajectory_id)[0]-float(t_c[p_i]))
                    else:
                        aim = self._aim_pair(g, r[i], r[j], float(t_c[p_i]), float(b_frac[p_i]))
                    if aim is not None and self._fits(np.stack((aim["xi"], aim["xj"])), r[[i, j]], x[:i], r[:i]) and all(
                            _clear_until(aim[xa]-x[k], aim[va]-v[k], r[b]+r[k]+1., t_first+1.)
                            for xa, va, b in (("xi", "vi", i), ("xj", "vj", j)) for k in range(i)):
                        break                   # many_disc: the second pair keeps clear of the first until the earlier contact
                else:
                    ok = False
                    break
                x[i], x[j], v[i], v[j] = aim["xi"], aim["xj"], aim["vi"], aim["vj"]
                scale = WALL_B_SCALE if scene == "wall_return" else 1.
                aims.append({"pair": (i, j), "t_c": float(t_c[p_i]), "b_over_R": float(b_frac[p_i])*scale, "b_max": B_MAX*scale,
                             "P": aim["P"], **{k: aim[k] for k in ("wall", "gap", "nominal_return_time") if k in aim}})
            if ok and follower is not None:
                target, tf = int(follow_coin > .5), float(t_c[0]+delta)
                for _ in range(INNER_TRIES):
                    attempts += 1
                    aim = self._aim_follower(g, x[target], v[target], r[target], r[follower], tf, float(b_frac[2]))
                    if aim is not None and self._fits(aim["xj"][None], r[[follower]], x[:follower], r[:follower]) and all(
                            _clear_until(aim["xj"]-x[k], aim["vj"]-v[k], r[follower]+r[k]+1., float(t_c[0])+1.)
                            for k in range(follower)):
                        break
                else:
                    ok = False
                if ok:
                    x[follower], v[follower] = aim["xj"], aim["vj"]
                    aims.append({"pair": (target, follower), "t_c_free_path": tf, "b_over_R": float(b_frac[2])})
            if ok:
                break
        else:
            raise RuntimeError(f"{self.name}: no admissible initial value for id {trajectory_id}")
        th = theta[:n].copy() if scene == "spin_friction" else np.zeros(n)
        om = spin[:n].copy() if scene == "spin_friction" else np.zeros(n)
        return {"scene": scene, "n": n, "radii": r.copy(), "x0": x, "v0": v, "theta0": th, "omega0": om, "aims": aims,
                "attempts": attempts}

    @staticmethod
    def _fits(xs, rs, others, r_others):
        """Starts inside the walls (1 px clear) and 2 px clear of each other and of the discs already placed."""
        if np.any(xs < rs[:, None]+1.) or np.any(xs > BOX-rs[:, None]-1.):
            return False
        allx = np.concatenate((others, xs)); allr = np.concatenate((r_others, rs))
        for a in range(len(allx)):
            for b in range(max(a+1, len(others)), len(allx)):
                if math.hypot(*(allx[b]-allx[a])) < allr[a]+allr[b]+2.:
                    return False
        return True

    @staticmethod
    def _aim_pair(g, ri, rj, t_c, b_frac):
        """Fixed consumption per attempt: 2 speeds, 2 directions, 2 uniforms for P. → None if no contact point keeps both
        starts inside the walls."""
        sp = g.uniform(*SPEED, 2); ang = g.uniform(0., 2*math.pi, 2)
        uP = g.random(2)
        ang[1] = ang[0]+math.pi+(ang[1]/(2*math.pi)-.5)*math.pi          # heading of j within +-90 degrees of opposite to i
        vi = sp[0]*np.array([math.cos(ang[0]), math.sin(ang[0])]); vj = sp[1]*np.array([math.cos(ang[1]), math.sin(ang[1])])
        R = ri+rj
        w = vj-vi; wn = math.hypot(*w)
        if wn < 1e-6:
            return None
        e = w/wn; p = np.array([-e[1], e[0]])
        d_c = -e*math.sqrt(R*R-(b_frac*R)**2)+p*b_frac*R          # d = x_j - x_i at contact, approaching along e
        tau = t_c+1.                                                # free flight from t = -1 to t_c
        ci = -d_c*rj/R-vi*tau; cj = d_c*ri/R-vj*tau                # start = P + c
        lo = np.maximum.reduce([np.full(2, CENTER[0]), ri+1.-ci, rj+1.-cj])
        hi = np.minimum.reduce([np.full(2, CENTER[1]), BOX-ri-1.-ci, BOX-rj-1.-cj])
        if np.any(lo >= hi):
            return None
        P = lo+(hi-lo)*uP
        return {"xi": P+ci, "xj": P+cj, "vi": vi, "vj": vj, "P": P}

    @staticmethod
    def _aim_wall_return(g, ri, rj, t_c, b_frac, lead):
        """wall_return: striker i hits disc j, which sits between it and a wall. Fixed consumption per attempt: 7 uniforms
        (wall, relative speed, tilt of the line of centres, speed and direction of j, position along the wall, return time).
        At contact the line of centres n (from i to j) is within WALL_TILT of the direction to the wall and j's rim is `gap`
        from the wall. gap = W dt / 2 with W the approach speed and dt = lead + U[RETURN_LEAD]. dt is a *nominal* return time:
        it is exact, and independent of e, only in the collinear reference case (equal masses, j at rest, line of centres
        along the wall normal, head-on, no tilt: j covers gap out and back at (1 + e) W / 2 while i follows at
        (1 - e) W / 2). The generator tilts the line of centres by up to WALL_TILT, uses a non-zero impact parameter, a
        moving j and the tilt actions, so the actual second contact is later, earlier or absent, and depends on e and the
        mass ratio (light j: earlier; heavy j: later or never): that dependence is what the scene is for; how often the pair
        meets again inside the prediction window is measured (DSET2.md §5), not implied by this formula. No coefficient is used.
        lead = earlier registered start - t_c. → None if a start falls outside the walls."""
        u = g.random(7)
        side = min(int(4*u[0]), 3)                       # 0: x = 0, 1: x = BOX, 2: y = 0, 3: y = BOX
        W = SPEED[0]+(SPEED[1]-SPEED[0])*u[1]
        axis = side//2
        to_wall = np.zeros(2); to_wall[axis] = -1. if side % 2 == 0 else 1.
        phi = math.atan2(to_wall[1], to_wall[0])+(2*u[2]-1.)*WALL_TILT
        n = np.array([math.cos(phi), math.sin(phi)])     # from i to j at contact
        beta = math.asin(b_frac)
        th = phi+math.pi+beta                            # direction e of w = v_j - v_i: d_c = -e sqrt(R^2 - b^2) + p b = R n
        e = np.array([math.cos(th), math.sin(th)])
        sj = TARGET_SPEED*u[3]; aj = 2*math.pi*u[4]
        vj = sj*np.array([math.cos(aj), math.sin(aj)]); vi = vj-W*e
        gap = .5*W*(lead+RETURN_LEAD[0]+(RETURN_LEAD[1]-RETURN_LEAD[0])*u[6])
        xj = np.zeros(2)
        xj[axis] = rj+gap if side % 2 == 0 else BOX-rj-gap
        xj[1-axis] = CENTER[0]+(CENTER[1]-CENTER[0])*u[5]
        R = ri+rj
        xi = xj-R*n
        tau = t_c+1.
        return {"xi": xi-vi*tau, "xj": xj-vj*tau, "vi": vi, "vj": vj, "P": xi+ri*n, "wall": side, "gap": float(gap),
                "nominal_return_time": float(t_c+2.*gap/W)}

    @staticmethod
    def _aim_follower(g, xt, vt, rt, rj, t_hit, b_frac):
        """Disc j aimed at the target disc's free (pre-collision) straight path, touching it at t_hit with impact parameter b.
        The target has collided by then, so whether and when they meet is physics (masses, restitution). Fixed consumption per
        attempt: speed, direction. → None for a degenerate relative velocity."""
        sp = g.uniform(*SPEED); ang = g.uniform(0., 2*math.pi)
        vj = sp*np.array([math.cos(ang), math.sin(ang)])
        R = rt+rj
        w = vj-vt; wn = math.hypot(*w)
        if wn < 1e-6:
            return None
        e = w/wn; p = np.array([-e[1], e[0]])
        d_c = -e*math.sqrt(R*R-(b_frac*R)**2)+p*b_frac*R
        tau = t_hit+1.
        return {"xj": xt+vt*tau+d_c-vj*tau, "vj": vj}

    # ———————————————— coefficients (stream 16) ————————————————
    def active_coords(self, scene, n):
        out = [f"log_r{j}" for j in range(1, n)]+["e"]
        return out+(["mu_t"] if scene == "spin_friction" else [])

    def setup(self, trajectory_id: int, mode: str = "train", shape: str | None = None, worlds: int | None = None,
              palette: str = "main", params: dict | None = None) -> Setup:
        if shape is not None and shape not in self.SHAPES:
            raise ValueError(f"{self.name}: shape must be one of {self.SHAPES} or None")
        geometry = self.geometry(trajectory_id, shape)
        drawn, meta = self.draw_coefficients(trajectory_id, mode, geometry["scene"], geometry["n"], worlds)
        if params is not None:
            unknown = set(params)-set(self.COEFS)
            if unknown:
                raise ValueError(f"{self.name}: unknown coefficients {sorted(unknown)}")
            drawn = {**drawn, **params}
            meta = {**meta, "override": tuple(sorted(params))}
        meta = {**meta, **self.scene_ids_of(geometry, drawn)}
        return Setup(self.name, trajectory_id, drawn, meta, geometry,
                     core.appearance(self.name, trajectory_id, geometry["n"], palette))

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
        g = core.rng(self.name, pid, core.STREAM_PARAM)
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
                return y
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
                "E_scale": self.energy_scale(states[0], setup), **self.scene_ids(setup)}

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


MODEL = UnequalCollisions()
core.check_table({k: v for k, v in MODEL.COEFS.items()}, ())

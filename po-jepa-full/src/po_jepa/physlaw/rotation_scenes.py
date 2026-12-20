"""Dataset v1.4 rotation system (segment V14-rotation): fixed_axis_wheel and rolling_incline.

Plan: project folder `unified-plan/scene-ladder/rotation-timing/2026-12-19_rotation-and-full-classical-timing.md` §3 option 乙
(Jerry 2026-12-19 12:52 UTC card: the rotation system enters the first batch as the fifth training unit with two scenes, a
motor-driven wheel on a fixed axle and a cylinder rolling on a straight incline; the rolling bowl stays in the second batch).
Physics card: spec `unified-plan/physics-dataset/2026-12-16_physics-learning-dataset-spec.md` M5 (rolling_track) without the
curved tracks. Hierarchy (collaboration rules §8): physics framework classical mechanics -> system "rotation" (textbook ch.
10-11, physlaw.textbook SYSTEMS order 5) -> scenes 1 (wheel) and 2 (incline).

  fixed_axis_wheel  front view, one wheel on a fixed axle, grey spokes and one white marker dot.
                    I theta'' = tau0 u_x - c theta'  (tau = I alpha with bearing damping). Hidden: I and gamma = c / I. The
                    action is one-dimensional (u_y unused), like the pendulum torque. The equation is linear with constant
                    coefficients inside a tick, so every tick is advanced by its closed-form solution (no integrator).
  rolling_incline   side view, one cylinder on a straight incline between two elastic, frictionless end stops.
                    Rolling (v = -omega r for the counter-clockwise omega used here) holds while the required static friction
                    stays within mu_s N; otherwise the cylinder slips with kinetic friction mu_k N, mu_k = 0.8 mu_s.
                    u_x: push F0 u_x on the centre along the incline; u_y: motor torque tau0 u_y on the cylinder.
                    Hidden: beta = I / (m r^2), m, mu_s; g fixed (otherwise only g / (1 + beta) is identifiable).
                    Every force is constant inside a tick (no velocity-dependent force), so the motion is piecewise uniformly
                    accelerated and the integrator is exact and event driven: slip end (contact-point speed reaches 0), stop
                    impact (centre reaches an end), leaving a stop. A stop impact reverses v and keeps omega, so the cylinder
                    always slips for a while after a bounce (slip events for mu). Impacts slower than V_CONTACT end in a
                    persistent contact with the stop (the WALLC1 rule of the disc systems), so a cylinder that comes to rest
                    against a stop does not bounce infinitely often.

Both scenes keep the energy budget E(t) - E(0) = W(t) - D(t) in the state (W = action work, D = bearing / slip dissipation and
the kinetic energy of a plastic stop entry), and continuation from any tick equals the slice of the whole trajectory bit for bit
(the mode of the incline, rolling / slipping / resting on a stop, is a function of the state).

Registration: the names are appended to physlaw.core.ORDER (random-stream indices 41, 42), after the V14-split scenes; the spec
card's `rolling_track` (index 17) stays reserved for the full M5 with curved tracks (self-chosen: a straight incline is not that
entry). Dataset strings: spec=4 only (physlaw.v14_dataset). Catalog fields in setup().meta via textbook.catalog_meta.

Units: pixels and ticks (0.25 s); masses dimensionless; forces mass * px / tick^2; torques mass * px^2 / tick^2 (incline) and
I_ref * rad / tick^2 with I in units of I_ref (wheel). World y is up.
"""
import math

import numpy as np

from . import core, textbook
from .core import Coef, Setup, LawModel
from .render import MARKER_COLOR, SPRING_COLOR, Canvas

SPOKE_COLOR = SPRING_COLOR
HUB_COLOR = np.array([200., 200., 205.])
TRACK_COLOR = np.array([150., 152., 160.])
GL_NODES, GL_WEIGHTS = np.polynomial.legendre.leggauss(12)     # quadrature of smooth exponentials on [0, 1]
GL_T = .5*(GL_NODES+1.)
GL_W = .5*GL_WEIGHTS

CATALOG_FIELDS = ("physics_system", "system_order", "scene_order")


def _phi1(x: float) -> float:
    """(1 - e^-x) / x, 1 at x = 0 (stable for small x through expm1)."""
    return 1. if x == 0. else -math.expm1(-x)/x


def _psi(x: float) -> float:
    """(x - 1 + e^-x) / x^2, 1/2 at x = 0 (series below 1e-3: the direct form cancels)."""
    if abs(x) < 1e-3:
        return .5-x/6.+x*x/24.-x**3/120.
    return (x+math.expm1(-x))/(x*x)


class _Rotational(LawModel):
    """Shared parts of the two rotation scenes: catalog fields, violation operators, energy bookkeeping helpers."""
    SCENE = ""
    VIOLATIONS: dict = {}
    # Angle aliasing (V14-rotation fix 1, Codex P1): the marker angle is read from one dot per frame, so a rotation step of pi
    # or more between two frames is read with the wrong sign or a missing turn. A trajectory with any frame-to-frame step above
    # ANGLE_STEP_MAX is inadmissible and rejected by the post-generation acceptance (v14_dataset.accept_generic, reason
    # "angle_step"). 2 pi / 3 (self-chosen): one spoke spacing of the cylinder, pi / 3 below the marker's limit, about 5 times
    # the readout noise of a step (sigma 1.21 px on a marker radius >= 8.7 px: ~0.2 rad). Ids 0-1999: no training or
    # combination trajectory and 7 extrapolation ones (attempt 0) exceed it; the wheel never comes near (attempt 0, max 0.55 /
    # 0.72 / 0.31 rad for train / combo / extrap).
    ANGLE_STEP_MAX = 2*math.pi/3
    ANGLE_INDEX = 0                     # state column of the drawn rotation angle

    def inadmissible(self, states, setup) -> list:
        """[(tick, tick + 1, |step| rad, "angle_step")] for every frame interval whose rotation step exceeds ANGLE_STEP_MAX
        (frame interval k -> k + 1 is tick k - 1)."""
        d = np.abs(np.diff(np.asarray(states, dtype=np.float64)[:, self.ANGLE_INDEX]))
        return [(int(k)-1, int(k), float(d[k]), "angle_step") for k in np.flatnonzero(d > self.ANGLE_STEP_MAX)]

    def scene_ids_of(self, geometry, params) -> dict:
        sid = f"{self.name}/{self.SCENE}"
        return {"generator_scene_id": sid, "identifiable_mechanism_id": sid, **textbook.catalog_meta(self.name)}

    def n_bodies(self, geometry):
        return 1

    # —— violation operators (Q-voe), active from t_v on (DiscSystem convention) ——
    def violation_active(self, setup, tick_index):
        v = setup.meta.get("violation")
        return v is not None and tick_index >= v["t_v"]

    def violation(self, setup):
        return setup.meta.get("violation")

    def with_violation(self, setup: Setup, op: str, dose: float, t_v: int) -> Setup:
        if op not in self.VIOLATIONS:
            raise ValueError(f"{self.name}: violation operator must be one of {tuple(self.VIOLATIONS)}")
        if type(t_v) is not int or not 0 <= t_v:
            raise ValueError("t_v must be a non-negative int tick")
        return Setup(setup.system, setup.trajectory_id, setup.params,
                     {**setup.meta, "violation": {"op": op, "dose": float(dose), "t_v": t_v}}, setup.geometry, setup.appearance)

    # —— readout ——
    def n_of(self, setup):
        """Number of readout points (v14_dataset.segment_report judges every visible point)."""
        return len(self.POINTS)

    def readout_target(self, states, setup):
        """Visible points in pixels [F, n_points, 2] (POINTS order)."""
        return self.visible_points(states, setup)

    def observable_state(self, states, setup):
        return self.readout_target(states, setup)


# ———————————————————————————— fixed-axis wheel ————————————————————————————
class FixedAxisWheel(_Rotational):
    """I theta'' = tau0 u_x - c theta', gamma = c / I. State [theta, omega, W, D] (rad, rad/tick, work, dissipation, the last two
    in I_ref rad^2 / tick^2). Coefficients per trajectory: I (log U[I_LO, I_HI], extrapolation above), gamma (35 % exactly 0,
    else U[0, GAMMA_HI], extrapolation above). Identifiable: the free spin-down fixes gamma, the known torque tau0 u fixes I.
    Geometry (stream 0, independent of the coefficients): axle position in [CENTER_LO, CENTER_HI]^2, initial angle U(0, 2 pi),
    initial angular speed U(-OMEGA0, OMEGA0). The wheel radius and the marker radius are fixed (visible, equal for every
    trajectory: the frames never show I)."""
    name = "fixed_axis_wheel"
    SCENE = "wheel"
    encoding = "pair"
    NMAX = 1
    POINTS = ("marker",)
    RADIUS = 56.                  # wheel radius, px (drawn)
    MARKER_R = 44.                # marker dot centre, px from the axle
    MARKER_DOT = 6.               # marker dot radius, px
    SPOKES = 4
    CENTER_LO, CENTER_HI = 104., 152.
    TAU0 = .045                   # I_ref rad / tick^2 per unit u_x
    I_LO, I_HI, I_EXT = 1., 3., 4.5
    GAMMA_HI, GAMMA_EXT = .06, .09
    OMEGA0 = .15                  # rad / tick
    COEFS = {"I": Coef(I_LO, I_HI, I_HI, I_EXT, term="inertia", unit="I_ref"),
             "gamma": Coef(0., GAMMA_HI, GAMMA_HI, GAMMA_EXT, log=False, p_zero=.35, term="bearing damping", unit="1/tick")}
    COMBOS = ((("I", "hi"), ("gamma", "hi")), (("I", "lo"), ("gamma", "lo")))
    COORDS = {"log_I": "ln I (absolute via the known torque tau0 u; needs a non-zero action in the context)",
              "gamma": "c / I (spin-down rate of the free wheel)"}
    OBSERVABLE = ("marker position (angle of the wheel)",)
    HIDDEN_DOF = ()
    VIOLATIONS = {"V1": "negative bearing damping injects energy: gamma -> -dose",
                  "V2": "I jumps to I * (1 + dose) at t_v, frames unchanged",
                  "V3": "spontaneous torque: a constant torque dose * tau0 acts from t_v on"}
    ACTION_MANIFEST = {"quantity": "motor torque on the wheel (u_x; u_y has no effect)", "gain": TAU0,
                       "unit": "I_ref rad/tick^2", "zero_action": "free spin-down under the bearing damping"}
    SYMMETRY_MANIFEST = {
        "mirror": {"status": "exact (theta -> -theta)", "action": "u_x -> -u_x"},
        "rotation": {"status": "exact about the axle (theta -> theta + c)", "action": "unchanged"},
        "time_reversal": {"status": "exact only for gamma = 0 and u = 0", "action": "u -> u (zero)"}}
    WRONG_LAWS = {"no_inertia": "omega proportional to the torque (first-order, Aristotelian)",
                  "inertialess_scale": "ignore I: alpha = tau0 u", "frictionless": "gamma = 0"}
    LAWS = ("tau_i_alpha", "spin_down", "energy_budget")

    # —— geometry and state ——
    def geometry(self, trajectory_id, shape):
        """Stream 0, fixed order: axle position (2 uniforms), initial angle, initial angular speed."""
        if shape is not None:
            raise ValueError("fixed_axis_wheel has no held-out shapes")
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        c = g.uniform(self.CENTER_LO, self.CENTER_HI, 2)
        th = g.uniform(0., 2*math.pi)
        om = g.uniform(-self.OMEGA0, self.OMEGA0)
        return {"center": c, "theta0": float(th), "omega0": float(om), "v0": np.array([om])}

    def initial(self, setup):
        """v14_dataset.setup_at zeroes geometry["v0"] for the A0 class (a0_rest_start); the wheel reads omega from it."""
        return np.array([setup.geometry["theta0"], float(setup.geometry["v0"][0]), 0., 0.])

    def _coefs(self, setup, violated):
        """-> (I, gamma, extra torque in units of tau0) under the violation operators."""
        I, gamma, extra = setup.params["I"], setup.params["gamma"], 0.
        viol = self.violation(setup) if violated else None
        if viol is not None:
            if viol["op"] == "V1":
                gamma = -viol["dose"]
            elif viol["op"] == "V2":
                I = I*(1.+viol["dose"])
            elif viol["op"] == "V3":
                extra = viol["dose"]
        return I, gamma, extra

    def tick(self, state, u, setup, substeps=None, record=None, tick_index=0):
        """Closed form of one tick with constant torque: omega(t) = omega0 e^{-gamma t} + alpha t phi1(gamma t),
        theta(t) = theta0 + omega0 t phi1(gamma t) + alpha t^2 psi(gamma t), alpha = tau0 (u_x + extra) / I.
        W += tau0 (u_x + extra) (theta(1) - theta0) (the violation torque is booked as work); D += gamma I int_0^1 omega^2 dt
        (12-point Gauss-Legendre on the smooth integrand: exact to round-off for |gamma| <= 0.2). E = I_declared omega^2 / 2:
        under V2 the inertia changes and the budget is not defined (as the disc systems' mass violation). substeps is accepted for
        the interface and ignored (no integrator)."""
        u = np.asarray(u, dtype=np.float64)
        violated = self.violation_active(setup, tick_index)
        I, gamma, extra = self._coefs(setup, violated)
        th, om, W, D = (float(x) for x in np.asarray(state, dtype=np.float64))
        torque = self.TAU0*(float(u[0])+extra)
        alpha = torque/I
        om1 = om*math.exp(-gamma)+alpha*_phi1(gamma)
        th1 = th+om*_phi1(gamma)+alpha*_psi(gamma)
        W1 = W+torque*(th1-th)
        if gamma != 0.:
            w = np.array([om*math.exp(-gamma*t)+alpha*t*_phi1(gamma*t) for t in GL_T])
            D1 = D+gamma*I*float(GL_W@(w*w))
        else:
            D1 = D
        return np.array([th1, om1, W1, D1])

    # —— readout and truth ——
    def visible_points(self, states, setup):
        """Marker dot centre in px: [F, 1, 2]."""
        s = np.asarray(states, dtype=np.float64)
        c = setup.geometry["center"]
        return (c+self.MARKER_R*np.stack((np.cos(s[:, 0]), np.sin(s[:, 0])), -1))[:, None, :]

    def hidden(self, states, setup=None):
        """Fixed-width hidden state [F, 4]: marker position (px), unwrapped angle (rad), angular speed (rad/tick). The marker
        needs the axle position: without a setup (dataset-level hidden()) the columns 0-1 are NaN."""
        s = np.asarray(states, dtype=np.float64)
        if s.shape[-1] != 4:
            raise ValueError("fixed_axis_wheel states have width 4")
        out = np.full((len(s), 4), np.nan)
        if setup is not None:
            out[:, :2] = self.visible_points(s, setup)[:, 0]
        out[:, 2:] = s[:, :2]
        return out

    def kinetic(self, states, setup):
        return .5*setup.params["I"]*np.asarray(states)[:, 1]**2

    def energy(self, states, setup):
        return self.kinetic(states, setup)

    def energy_scale(self, state, setup):
        """Initial rotational energy + I (0.1 rad/tick)^2 (declared reference: the scale never approaches zero at rest)."""
        return float(self.kinetic(state[None], setup)[0]+setup.params["I"]*.01)

    def truth(self, setup: Setup, u) -> dict:
        u = core.check_actions(u)
        states = self.trajectory(setup, u)
        ticks = np.arange(self.first_tick(), len(u)+1)
        terms = []
        for f, t in enumerate(ticks):
            ut = 0. if t < 0 or t >= len(u) else float(u[t, 0])
            I, gamma, extra = self._coefs(setup, self.violation_active(setup, int(t)))
            terms.append({"motor": self.TAU0*(ut+extra), "bearing": -gamma*I*float(states[f, 1])})
        return {"ticks": ticks, "u": u, "states": states, "terms": terms, "kinetic": self.kinetic(states, setup),
                "energy": self.energy(states, setup), "work": states[:, 2], "dissipation": states[:, 3],
                "angular_momentum": setup.params["I"]*states[:, 1], "events": [], "params": dict(setup.params),
                "meta": dict(setup.meta), "E_scale": self.energy_scale(states[0], setup)}

    def coordinates(self, setup) -> dict:
        return {"log_I": math.log(setup.params["I"]), "gamma": setup.params["gamma"]}

    def law_quantities(self, readout, params, setup) -> dict:
        """From a readout [F, 1, 2] (marker positions, px) and the axle position: unwrapped angle (rad), interval-average angular
        speed (rad/tick, the two-frame encoding sees exactly this), its change per tick, rotational energy I w^2 / 2 and angular
        momentum I w with the given I."""
        x = np.asarray(readout, dtype=np.float64)[:, 0]-setup.geometry["center"]
        th = np.unwrap(np.arctan2(x[:, 1], x[:, 0]))
        w = np.diff(th)
        return {"angle": th, "angular_velocity": w, "angular_acceleration": np.diff(w),
                "kinetic": .5*params["I"]*w**2, "angular_momentum": params["I"]*w}

    def applicability(self, truth, t0, T) -> dict:
        """tau_i_alpha: any window with a non-zero torque (the response to a torque change is tau0 Delta u / I);
        spin_down: u = 0 (free exponential decay of omega); energy_budget: always."""
        u = truth["u"][t0:t0+T]
        return {"tau_i_alpha": bool(np.any(u[:, 0])), "spin_down": not np.any(u[:, 0]), "energy_budget": True}

    # —— rendering ——
    def draw(self, states, setup: Setup, resolution: int = 256, background: str = "grid") -> np.ndarray:
        """Wheel disc (appearance colour), rim, SPOKES grey spokes, hub, and the white marker dot (unique: breaks the spoke
        symmetry, so the angle is read without aliasing up to half a turn per tick)."""
        states = np.asarray(states, dtype=np.float64)
        canvas = Canvas(len(states), resolution, background)
        color = setup.appearance["colors"][0]
        c = setup.geometry["center"]
        for f, s in enumerate(states):
            th = float(s[0])
            canvas.disc(f, c, self.RADIUS, color)
            canvas.ring(f, c, self.RADIUS-1.5, 1.5, SPOKE_COLOR)
            for k in range(self.SPOKES):
                a = th+math.pi/self.SPOKES+2*math.pi*k/self.SPOKES
                canvas.polyline(f, np.stack((c, c+(self.RADIUS-3.)*np.array([math.cos(a), math.sin(a)]))), 1.2, SPOKE_COLOR)
            canvas.disc(f, c, 5., HUB_COLOR)
            canvas.disc(f, c+self.MARKER_R*np.array([math.cos(th), math.sin(th)]), self.MARKER_DOT, MARKER_COLOR)
        return canvas.finish()


# ———————————————————————————— rolling incline ————————————————————————————
REST, LOWER, UPPER = 0., -1., 1.      # stop-contact flag in the state: free, resting on the lower-s stop, on the upper-s stop


class RollingIncline(_Rotational):
    """Cylinder (radius r, mass m, I = beta m r^2) on a straight incline, side view. Track coordinate s along e_s = (cos a, sin a)
    (a = signed incline angle, the track rises towards +s when a > 0), centre P0 + s e_s + r n, n = (-sin a, cos a); omega
    counter-clockwise. Contact-point slip speed v_c = v + omega r (rolling: v_c = 0). Forces along e_s: gravity m g_s with
    g_s = -g sin a, push F = F0 u_x, friction f at the contact point; torque about the centre: tau = tau0 u_y plus r f.
      m v' = m g_s + F + f,   beta m r^2 omega' = tau + r f,   N = m g cos a.
    Rolling: f_req = (-beta (m g_s + F) - tau / r) / (1 + beta), v' = (m g_s + F - tau / r) / (m (1 + beta)), kept while
    |f_req| <= mu_s N. Slipping: f = -mu_k N sign(v_c) (onset direction: -sign(f_req)), until v_c reaches 0.
    End stops at s = s_lo = r and s = s_hi = TRACK - r (the stop faces at the track ends): an impact with |v| >= V_CONTACT
    reverses v (elastic, frictionless: omega unchanged); a slower one ends in persistent contact (v = 0, the kinetic energy
    booked into D). On a stop the cylinder stays while the stop force is compressive (lambda >= 0); omega follows the torque
    and the incline friction there (stuck when |tau / r| <= mu_s N).
    State [s, v, phi, omega, W, D, stop]: px, px/tick, rad, rad/tick, work and dissipation (mass px^2/tick^2), stop flag
    REST / LOWER / UPPER. Coefficients: beta (U[BETA_LO, BETA_HI], extrapolation below), m (log U[M_LO, M_HI], extrapolation
    above), mu_s (log U[MU_LO, MU_HI], extrapolation below). Geometry (stream 0, independent of the coefficients): incline
    angle |a| in [ANGLE_LO, ANGLE_HI] and its side, radius r in [R_LO, R_HI], start s, initial speed, initial angle, track
    position."""
    name = "rolling_incline"
    ANGLE_INDEX = 2
    SCENE = "incline"
    encoding = "pair"
    NMAX = 2
    POINTS = ("centre", "marker")
    # Design (self-chosen among scanned options, project folder unified-plan/physics-dataset/v14-rotation/): the weight along
    # the incline m g sin a must stay well below the largest push F0 / 2 (a heavy cylinder resting on the lower stop cannot
    # be pushed off it otherwise) and keep the stop-blocked rejections near the 1 % alarm; g 2 with 1-3.5 degree inclines:
    # largest m g sin a = 0.24, slipping in about a fifth of the ticks, 1.1 stop impacts per trajectory, rejects 0.9 / 0.7 /
    # 2.1 % (train / combo / extrap, with the angle-aliasing rule; reference/physlaw/v14_rotation_calibration.json). Rejected:
    # g 1 with 5-12 degrees (slip 40-45 % of the ticks: the friction capacity mu_s m g is small), g 3 with 2-6 degrees
    # (2.4 impacts, 5 % stop-blocked rejects), the spec card's g 6, F0 1.5, tau0 22 (set for the bowl).
    G = 2.0                       # px / tick^2, fixed in this world (identifiability of beta from g / (1 + beta))
    F0 = 1.                       # mass px / tick^2 per unit u_x (push on the centre, along the incline)
    TAU0 = 16.                    # mass px^2 / tick^2 per unit u_y (motor torque; tau0 / r = 0.8-1.14 ~ F0, so a torque
                                  # segment and a push segment move the centre by about as much)
    MU_K_RATIO = .8
    TRACK = 200.                  # px between the stop faces (track surface length)
    ANGLE_LO, ANGLE_HI = math.radians(1.), math.radians(3.5)
    R_LO, R_HI = 14., 20.
    MARKER_FRAC = .62             # marker dot at this fraction of r from the centre
    V0 = 2.                       # px / tick, initial speed U(-V0, V0) along the incline (rolling)
    V_CONTACT = .05               # px / tick: slower stop impacts end in persistent contact (WALLC1 V_CONTACT)
    SLIP_TOL = 1e-12              # px / tick: |v_c| at or below this (relative to 1 + |v|) is rolling
    BOUND_TOL = 1e-9              # px: a centre this close to a stop face counts as at the face (zero-time contact)
    MAX_EVENTS = 64               # per tick; more raises RuntimeError (integrator refusal, counted by the acceptance)
    BETA_LO, BETA_HI, BETA_EXT = .25, 1., .15
    M_LO, M_HI, M_EXT = .5, 2., 3.
    MU_LO, MU_HI, MU_EXT = .05, .4, .03
    COEFS = {"beta": Coef(BETA_LO, BETA_HI, BETA_EXT, BETA_LO, log=False, term="moment of inertia factor", unit="1"),
             "m": Coef(M_LO, M_HI, M_HI, M_EXT, term="mass", unit="mass"),
             "mu_s": Coef(MU_LO, MU_HI, MU_EXT, MU_LO, term="friction", unit="1")}
    COMBOS = ((("beta", "hi"), ("mu_s", "lo")), (("m", "hi"), ("beta", "lo")))
    COORDS = {"beta": "I / (m r^2), from the rolling acceleration g sin a / (1 + beta) (g fixed)",
              "log_m": "ln m, from the push response F0 u / (m (1 + beta)) (needs a non-zero push in the context)",
              "log_mu_s": "ln mu_s, only in windows with slip (censored otherwise: no slip gives a lower bound)"}
    OBSERVABLE = ("cylinder centre", "marker position (rotation angle)", "incline and stops")
    HIDDEN_DOF = ()
    VIOLATIONS = {"V1": "no slip onset: the cylinder keeps rolling whatever the required friction (mu_s -> infinity for the "
                        "onset test only; slips already under way end as declared)",
                  "V2": "the push gain jumps to F0 * (1 + dose) at t_v, frames unchanged",
                  "V3": "rolling without the moment of inertia: rolling phases accelerate as beta = 0 (a heavy-rim and a "
                        "solid cylinder equally fast)"}
    ACTION_MANIFEST = {"quantity": "u_x: push on the centre along the incline; u_y: motor torque on the cylinder",
                       "gain": {"F0": F0, "tau0": TAU0}, "unit": {"F0": "mass*px/tick^2", "tau0": "mass*px^2/tick^2"},
                       "zero_action": "free rolling / slipping under gravity between the stops"}
    SYMMETRY_MANIFEST = {
        "mirror": {"status": "exact (a -> -a, s -> TRACK - s, omega -> -omega)", "action": "u_x -> -u_x, u_y -> -u_y"},
        "time_reversal": {"status": "exact only while rolling without slip and without stop impacts, u = 0",
                          "action": "u -> u (zero)"}}
    WRONG_LAWS = {"point_mass": "beta = 0 (slides like a point mass)", "always_rolling": "mu_s = infinity (never slips)",
                  "frictionless": "mu_s = 0 (always slips, the torque only spins the cylinder)"}
    LAWS = ("rolling_acceleration", "rolling_constraint", "slip_friction", "energy_budget")

    # —— geometry ——
    def geometry(self, trajectory_id, shape):
        """Stream 0, fixed order: angle, side, radius, start position (fraction of the free range), speed, initial angle,
        track offset (2 uniforms). The track is centred on the canvas up to the offset."""
        if shape is not None:
            raise ValueError("rolling_incline has no held-out shapes")
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        ang = g.uniform(self.ANGLE_LO, self.ANGLE_HI)
        side = 1. if g.random() < .5 else -1.
        r = g.uniform(self.R_LO, self.R_HI)
        frac = g.uniform(.1, .9)
        v0 = g.uniform(-self.V0, self.V0)
        phi0 = g.uniform(0., 2*math.pi)
        off = g.uniform(-12., 12., 2)
        a = side*ang
        e = np.array([math.cos(a), math.sin(a)])
        n = np.array([-math.sin(a), math.cos(a)])
        mid = np.array([128.+off[0], 112.+off[1]])
        p0 = mid-.5*self.TRACK*e
        s_lo, s_hi = r, self.TRACK-r
        s0 = s_lo+frac*(s_hi-s_lo)
        return {"angle": float(a), "radius": float(r), "e": e, "n": n, "p0": p0, "s_lo": float(s_lo), "s_hi": float(s_hi),
                "s0": float(s0), "v0": np.array([v0]), "phi0": float(phi0)}

    def initial(self, setup):
        """Rolling start: omega = -v0 / r (v14_dataset.setup_at zeroes v0 for the A0 class)."""
        geo = setup.geometry
        v0 = float(geo["v0"][0])
        return np.array([geo["s0"], v0, geo["phi0"], -v0/geo["radius"], 0., 0., REST])

    # —— forces ——
    def _forces(self, setup, u, violated):
        """-> (m, I, r, g_s, N, mu_s (onset), mu_k, F, tau, beta_roll) for the tick under the violation operators; beta_roll is
        the beta of the rolling acceleration (V3: 0)."""
        p, geo = setup.params, setup.geometry
        m, beta, mu_s = p["m"], p["beta"], p["mu_s"]
        mu_k = self.MU_K_RATIO*mu_s
        r, a = geo["radius"], geo["angle"]
        F0, beta_roll = self.F0, beta
        viol = self.violation(setup) if violated else None
        if viol is not None:
            if viol["op"] == "V1":
                mu_s = math.inf
            elif viol["op"] == "V2":
                F0 = self.F0*(1.+viol["dose"])
            elif viol["op"] == "V3":
                beta_roll = 0.
        return (m, beta*m*r*r, r, -self.G*math.sin(a), m*self.G*math.cos(a), mu_s, mu_k, F0*float(u[0]),
                self.TAU0*float(u[1]), beta_roll)

    def _rolling(self, v, omega, r):
        return abs(v+omega*r) <= self.SLIP_TOL*(1.+abs(v))

    def _mode(self, y, c, stay=False):
        """Accelerations of the current phase. -> (mode, a, alpha, f) with mode in {"roll", "slip", "stuck", "spin"} (the last
        two on a stop; "spin" = slipping on a stop), a = v', alpha = omega', f = friction force (for the slip dissipation);
        None when the cylinder leaves its stop (stop force would pull; stay=True keeps it with a zero stop force)."""
        s, v, phi, om, W, D, stop = y
        m, I, r, gs, N, mu_s, mu_k, F, tau, beta_roll = c
        Fn = m*gs+F                        # every non-friction force along e_s
        if stop != REST:
            k = -stop                      # stop force direction along e_s: +1 on the lower stop, -1 on the upper
            if abs(om*r) <= self.SLIP_TOL:
                f = -tau/r
                mode = "stuck"
                if abs(f) > mu_s*N:
                    f = -mu_k*N*math.copysign(1., tau)
                    mode = "spin"
            else:
                f = -mu_k*N*math.copysign(1., om*r)
                mode = "spin"
            lam = -k*(Fn+f)
            if lam >= 0. or stay:
                return mode, 0., (tau+r*f)/I, f
            return None                    # leaves the stop
        if self._rolling(v, om, r):
            beta = beta_roll
            f_req = (-beta*Fn-tau/r)/(1.+beta)
            if abs(f_req) <= mu_s*N:
                a = (Fn-tau/r)/(m*(1.+beta))
                return "roll", a, -a/r, f_req
            f = mu_k*N*math.copysign(1., f_req)      # slip direction sigma = -sign(f_req), friction opposes it
            return "slip", (Fn+f)/m, (tau+r*f)/I, f
        f = -mu_k*N*math.copysign(1., v+om*r)
        return "slip", (Fn+f)/m, (tau+r*f)/I, f

    @staticmethod
    def _first_root(s, v, a, bound, t_max, side):
        """Smallest t in (0, t_max] with s + v t + a t^2 / 2 = bound reached while moving into the stop (side -1: the lower stop,
        velocity < 0 there; +1: the upper stop, velocity > 0). None if there is none."""
        d = s-bound
        roots = []
        if a == 0.:
            if v != 0.:
                roots.append(-d/v)
        else:
            disc = v*v-2.*a*d
            if disc >= 0.:
                q = -(v+math.copysign(math.sqrt(disc), v if v != 0. else 1.))
                cands = [q/a] + ([2.*d/q] if q != 0. else [])
                roots.extend(cands)
        best = None
        for t in roots:
            if 0. < t <= t_max:
                vt = v+a*t
                if vt*side > 0.:
                    best = t if best is None or t < best else best
        return best

    def tick(self, state, u, setup, substeps=None, record=None, tick_index=0):
        """Exact event-driven tick (substeps ignored: piecewise uniform acceleration needs no integrator). Events (record
        "events": (time, kind, detail, False)): "stop" (elastic impact; detail (k,) with k = -1 lower, +1 upper), "stop_contact"
        (plastic entry), "stop_leave", "slip_start", "slip_end". record "stop_contact_ticks": ticks resting on a stop at any
        phase; "slip_ticks": ticks with a slipping phase (also on a stop)."""
        u = np.asarray(u, dtype=np.float64)
        violated = self.violation_active(setup, tick_index)
        c = self._forces(setup, u, violated)
        m, I, r, gs, N, mu_s, mu_k, F, tau, beta_roll = c
        geo = setup.geometry
        lo, hi = geo["s_lo"], geo["s_hi"]
        y = [float(x) for x in np.asarray(state, dtype=np.float64)]
        events = None if record is None else record.setdefault("events", [])
        t, n_ev = 0., 0
        slipped = on_stop = False
        while t < 1.:
            if n_ev > self.MAX_EVENTS:
                raise RuntimeError(f"{self.name}: more than {self.MAX_EVENTS} events in tick {tick_index}")
            md = self._mode(y, c)
            if md is None:                          # leaves the stop (the stop force would pull)
                free = self._mode([*y[:6], REST], c)
                k = -y[6]
                if free[1]*k > 0.:                  # and the free motion moves away from it
                    y[6] = REST
                    if events is not None:
                        events.append((tick_index+t, "stop_leave", (), False))
                    n_ev += 1
                    md = free
                else:                               # degenerate (free friction law disagrees): stays, zero stop force
                    md = self._mode(y, c, stay=True)
            mode, a, al, f = md
            s, v, phi, om, W, D, stop = y
            if stop == REST:                        # zero-time contact (V14-rotation fix 1, Codex P2): the centre is at a
                hit = None                          # stop face (within BOUND_TOL) and moves into it, or rests there and
                for bound, k in ((lo, LOWER), (hi, UPPER)):      # accelerates into it (a tangential arrival at the end of
                    if (s-bound)*k >= -self.BOUND_TOL and (v*k > 0. or v == 0. and a*k > 0.):  # the previous phase)
                        hit = (bound, k)
                if hit is not None:
                    bound, k = hit
                    y[0] = bound
                    if abs(v) >= self.V_CONTACT:
                        y[1] = -v
                        if events is not None:
                            events.append((tick_index+t, "stop", (int(k),), False))
                    else:
                        y[5] += .5*m*v*v
                        y[1] = 0.
                        y[6] = k
                        if events is not None:
                            events.append((tick_index+t, "stop_contact", (int(k),), False))
                    n_ev += 1
                    continue
            on_stop = on_stop or stop != REST
            if mode == "slip" and self._rolling(v, om, r) and events is not None:
                events.append((tick_index+t, "slip_start", (), False))
            dt = 1.-t
            kind = None
            if mode in ("slip", "spin"):
                slipped = True
                vc, ac = (v+om*r if stop == REST else om*r), a+al*r
                if abs(vc) <= self.SLIP_TOL*(1.+abs(v)):
                    vc = 0.                                # onset phase: starts from v_c = 0 and moves away from it
                if vc != 0. and ac != 0. and (vc > 0.) != (ac > 0.) and -vc/ac <= dt:
                    dt, kind = -vc/ac, "slip_end"
            if stop == REST:
                for bound, k in ((lo, LOWER), (hi, UPPER)):
                    tb = self._first_root(s, v, a, bound, dt, k)
                    if tb is not None and (kind is None or tb < dt or kind == "slip_end" and tb <= dt):
                        dt, kind = tb, ("stop", k, bound)
            # advance analytically
            v1 = v+a*dt
            s1 = s+v*dt+.5*a*dt*dt if stop == REST else s
            om1 = om+al*dt
            phi1 = phi+om*dt+.5*al*dt*dt
            if stop == REST and not lo <= s1 <= hi:
                if max(lo-s1, s1-hi) > self.BOUND_TOL:
                    raise RuntimeError(f"{self.name}: centre left the track ({s1}) in tick {tick_index}")
                s1 = min(max(s1, lo), hi)                 # round-off of a grazing approach
            W1 = W+F*(s1-s)+tau*(phi1-phi)
            D1 = D
            if mode in ("slip", "spin"):
                vc0, vc1 = v+om*r, v1+om1*r
                if stop != REST:
                    vc0, vc1 = om*r, om1*r
                D1 += abs(f)*.5*abs(vc0+vc1)*dt           # v_c is linear in time and does not change sign in the phase
            if stop != REST:
                v1 = 0.
            y = [s1, v1, phi1, om1, W1, D1, stop]
            t += dt
            if kind == "slip_end":
                y[3] = -y[1]/r if stop == REST else 0.
                if events is not None:
                    events.append((tick_index+t, "slip_end", (), False))
                n_ev += 1
            elif kind is not None:
                _, k, bound = kind
                y[0] = bound
                if abs(y[1]) >= self.V_CONTACT:
                    y[1] = -y[1]
                    if events is not None:
                        events.append((tick_index+t, "stop", (int(k),), False))
                else:
                    y[5] += .5*m*y[1]*y[1]
                    y[1] = 0.
                    y[6] = k
                    on_stop = True
                    if events is not None:
                        events.append((tick_index+t, "stop_contact", (int(k),), False))
                n_ev += 1
        if record is not None:
            if on_stop or y[6] != REST:
                record.setdefault("stop_contact_ticks", []).append(tick_index)
            if slipped:
                record.setdefault("slip_ticks", []).append(tick_index)
        return np.array(y)

    # —— readout and truth ——
    def centre(self, states, setup):
        geo = setup.geometry
        s = np.asarray(states, dtype=np.float64)[:, 0]
        return geo["p0"]+s[:, None]*geo["e"]+geo["radius"]*geo["n"]

    def visible_points(self, states, setup):
        """[F, 2, 2]: centre and marker dot (at MARKER_FRAC r, angle phi) in px (world frame, y up; image row = 256 - y)."""
        st = np.asarray(states, dtype=np.float64)
        c = self.centre(st, setup)
        rm = self.MARKER_FRAC*setup.geometry["radius"]
        phi = st[:, 2]
        mk = c+rm*np.stack((np.cos(phi), np.sin(phi)), -1)
        return np.stack((c, mk), 1)

    def hidden(self, states, setup=None):
        """Fixed-width hidden state [F, 8]: centre (px), marker (px), s, v, phi, omega. Without a setup (dataset-level hidden())
        the pixel columns are NaN."""
        s = np.asarray(states, dtype=np.float64)
        if s.shape[-1] != 7:
            raise ValueError("rolling_incline states have width 7")
        out = np.full((len(s), 8), np.nan)
        if setup is not None:
            out[:, :4] = self.visible_points(s, setup).reshape(len(s), 4)
        out[:, 4:] = s[:, :4]
        return out

    def kinetic(self, states, setup):
        st = np.asarray(states, dtype=np.float64)
        m, beta, r = setup.params["m"], setup.params["beta"], setup.geometry["radius"]
        return .5*m*st[:, 1]**2+.5*beta*m*r*r*st[:, 3]**2

    def potential(self, states, setup):
        """m g height of the centre above the track start (height = s sin a)."""
        return setup.params["m"]*self.G*math.sin(setup.geometry["angle"])*np.asarray(states, dtype=np.float64)[:, 0]

    def energy(self, states, setup):
        return self.kinetic(states, setup)+self.potential(states, setup)

    def energy_scale(self, state, setup):
        """Initial kinetic energy + m g |sin a| TRACK (the full potential drop) + m (1 px/tick)^2."""
        p = setup.params
        return float(self.kinetic(state[None], setup)[0]+p["m"]*self.G*abs(math.sin(setup.geometry["angle"]))*self.TRACK+p["m"])

    def truth(self, setup: Setup, u) -> dict:
        u = core.check_actions(u)
        rec = {}
        states = self.trajectory(setup, u, record=rec)
        ticks = np.arange(self.first_tick(), len(u)+1)
        return {"ticks": ticks, "u": u, "states": states, "kinetic": self.kinetic(states, setup),
                "energy": self.energy(states, setup), "work": states[:, 4], "dissipation": states[:, 5],
                "events": rec.get("events", []), "stop_contact_ticks": list(rec.get("stop_contact_ticks", [])),
                "slip_ticks": list(rec.get("slip_ticks", [])), "params": dict(setup.params), "meta": dict(setup.meta),
                "E_scale": self.energy_scale(states[0], setup)}

    @staticmethod
    def stop_in_window(truth, t0, T) -> bool:
        return (any(t0 <= e[0] < t0+T and e[1] in ("stop", "stop_contact") for e in truth["events"])
                or any(t0 <= t < t0+T for t in truth.get("stop_contact_ticks", ())))

    @staticmethod
    def slip_in_window(truth, t0, T) -> bool:
        return any(t0 <= t < t0+T for t in truth.get("slip_ticks", ()))

    def coordinates(self, setup) -> dict:
        p = setup.params
        return {"beta": p["beta"], "log_m": math.log(p["m"]), "log_mu_s": math.log(p["mu_s"])}

    def law_quantities(self, readout, params, setup) -> dict:
        """From a readout [F, 2, 2] (centre, marker; px) and the track geometry: track coordinate s, roll angle phi (unwrapped),
        interval-average v and omega, the rolling residual v + omega r (zero over a tick that rolls throughout), kinetic,
        potential and total energy with the given beta and m."""
        geo = setup.geometry
        x = np.asarray(readout, dtype=np.float64)
        c, mk = x[:, 0], x[:, 1]
        s = (c-geo["p0"]-geo["radius"]*geo["n"])@geo["e"]
        d = mk-c
        phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        v, w = np.diff(s), np.diff(phi)
        m, beta, r = params["m"], params["beta"], geo["radius"]
        kin = .5*m*v**2+.5*beta*m*r*r*w**2
        pot = m*self.G*math.sin(geo["angle"])*.5*(s[1:]+s[:-1])
        return {"s": s, "phi": phi, "velocity": v, "angular_velocity": w, "rolling_residual": v+w*r, "kinetic": kin,
                "potential": pot, "energy": kin+pot}

    def applicability(self, truth, t0, T) -> dict:
        """rolling_acceleration: u = 0, no slip, no stop (a = g sin a / (1 + beta)); rolling_constraint: no slip, no stop
        (v = -omega r); slip_friction: a slip phase and no stop; energy_budget: always."""
        stop = self.stop_in_window(truth, t0, T)
        slip = self.slip_in_window(truth, t0, T)
        free = not np.any(truth["u"][t0:t0+T])
        return {"rolling_acceleration": free and not slip and not stop, "rolling_constraint": not slip and not stop,
                "slip_friction": slip and not stop, "energy_budget": True}

    # —— rendering ——
    def draw(self, states, setup: Setup, resolution: int = 256, background: str = "grid") -> np.ndarray:
        """Track (a 3 px line along the incline surface), the two stops (posts perpendicular to the track at its ends, as tall
        as the largest cylinder), the cylinder (appearance colour), three grey spokes, a hub and the white marker dot. The
        cylinder radius is drawn (visible); beta, m and mu_s never are."""
        states = np.asarray(states, dtype=np.float64)
        canvas = Canvas(len(states), resolution, background)
        geo = setup.geometry
        color = setup.appearance["colors"][0]
        e, n, p0, r = geo["e"], geo["n"], geo["p0"], geo["radius"]
        p1 = p0+self.TRACK*e
        pts = self.visible_points(states, setup)
        rm = self.MARKER_FRAC*r
        for f, st in enumerate(states):
            canvas.polyline(f, np.stack((p0-1.5*n, p1-1.5*n)), 1.5, TRACK_COLOR)
            for q in (p0, p1):
                canvas.polyline(f, np.stack((q-3.*n, q+(2*self.R_HI+4.)*n)), 1.5, TRACK_COLOR)
            c = pts[f, 0]
            phi = float(st[2])
            canvas.disc(f, c, r, color)
            for k in range(3):
                a = phi+math.pi/3+2*math.pi*k/3
                canvas.polyline(f, np.stack((c, c+(r-2.)*np.array([math.cos(a), math.sin(a)]))), .9, SPOKE_COLOR)
            canvas.disc(f, c, 2.5, HUB_COLOR)
            canvas.disc(f, c+rm*np.array([math.cos(phi), math.sin(phi)]), max(3., .22*r), MARKER_COLOR)
        return canvas.finish()


MODELS = {m.name: m for m in (FixedAxisWheel(), RollingIncline())}
assert tuple(MODELS) == core.V14_ROTATION

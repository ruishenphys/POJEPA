"""Dataset v1.4 new scene generators (segment V14-new): projectile, spring_oscillator, open_chain.

Plan: project folder `unified-plan/physics-dataset/2026-12-17_physics-dataset-spec-v14-draft.md` §4 and §7 (V14-new), scene list
`unified-plan/scene-ladder/2026-12-17_textbook-order-proposal.md` §2 (Jerry 2026-12-17 11:32 UTC, option 甲). Hierarchy:
physics framework (classical mechanics) -> system (textbook chapter order) -> scene.

  projectile         kinematics system (textbook ch. 3-4), scene 2 of 3. Side view, gravity down, one ball.
                     x'' = -g e_y - gamma x' + G0 u. The action is an acceleration (kinematics system: the action gives an
                     acceleration, mass never enters; same convention as the tilt scenes split from the old M2).
  spring_oscillator  vibration system (textbook ch. 15), scene 1 of 5. Top view, one disc tied to a fixed peg by one spring of
                     zero rest length: m x'' = -k (x - p) - c x' + F0 u, an isotropic 2-D harmonic oscillator, each axis the
                     textbook x'' = -(k/m) x with period 2 pi sqrt(m/k).
  open_chain         vibration system, scene 4 of 5. Three free-floating discs, two springs (0-1, 1-2), push on end disc 0.
                     The M1 spring law (OscillatorNet) with a chain topology and its own geometry.

All three reuse the event-driven RK4 disc integrator of physlaw.mechanics (elastic walls at the canvas edges, exact event
location, energy budget E(t) - E(0) = W(t) - D(t) carried in the state, bit-identical continuation).

Registration: the names are appended to physlaw.core.ORDER (random-stream indices 33, 34, 35), after the 20 names of spec v1.0;
they are not yet in datasets.SYSTEMS (whose position must equal the index; integration decides). Catalog fields in setup().meta:
physics_system, system_order, scene_order (field names agreed with segment V14-split, physlaw/textbook.py on that branch).

Units: pixels and ticks (0.25 s); masses dimensionless; forces mass * px / tick^2. World y is up.
"""
import math

import numpy as np

from . import core
from .core import Coef, Setup
from .mechanics import BOX, K_A, DiscSystem, OscillatorNet
from .render import SPRING_COLOR, Canvas, zigzag

# Catalog of the three scenes (mirror of the rows in V14-split's physlaw/textbook.py; integration replaces this with
# textbook.catalog_meta). system_order: textbook chapter order of the system; scene_order: simple -> complex inside it.
CATALOG = {
    "projectile": {"physics_system": "kinematics", "system_order": 1, "scene_order": 2},
    "spring_oscillator": {"physics_system": "vibration", "system_order": 7, "scene_order": 1},
    "open_chain": {"physics_system": "vibration", "system_order": 7, "scene_order": 4},
}
CATALOG_FIELDS = ("physics_system", "system_order", "scene_order")


class _Catalogued:
    """scene_ids_of() also carries the catalog fields into setup().meta (one scene per generator, all visible)."""

    def scene_ids_of(self, geometry, params) -> dict:
        sid = f"{self.name}/{self.SCENE}"
        return {"generator_scene_id": sid, "identifiable_mechanism_id": sid, **CATALOG[self.name]}


# ———————————————————————————— projectile (kinematics) ————————————————————————————
class Projectile(_Catalogued, DiscSystem):
    """x'' = -g e_y - gamma x' + G0 u (per unit mass; the law has no mass). Side view, y up, elastic walls at the canvas edges
    (floor, ceiling, sides: the same elastic box as the other disc scenes; wall ticks are flagged and excluded from the laws).
    Coefficients per trajectory: g (log U[G_LO, G_HI], extrapolation above), gamma = linear air-drag rate (35 % exactly 0, else
    U[0, GAMMA_HI]). Identifiable: g from the curvature of free flight, gamma from the decay of the horizontal speed; the
    action gain G0 is fixed and known (spec §3.1: the drive gain is fixed in the core set).
    Launch (stream 0, independent of the coefficients): position x in [X_LO, X_HI], y in [Y_LO, Y_HI]; speed U[V_LO, V_HI] at
    an angle U[ANGLE_LO, ANGLE_HI] above the horizontal (upward launches, both directions)."""
    name = "projectile"
    SCENE = "projectile"
    encoding = "pair"
    RADIUS = 10.
    NMAX = 1
    COLLIDE = False
    G0 = 3.                       # px/tick^2 per unit u: the action is an acceleration (kinematics system). 1.5 before the
                                  # 2026-12-17 visibility audit; 3 keeps every push length visible (gain card option A, Jerry 16:39 UTC)
    G_LO, G_HI, G_EXT = .12, .36, .48
    GAMMA_HI = .05
    X_LO, X_HI, Y_LO, Y_HI = 40., 216., 24., 120.
    V_LO, V_HI = 1.5, 5.
    ANGLE_LO, ANGLE_HI = math.radians(30.), math.radians(150.)
    COEFS = {"g": Coef(G_LO, G_HI, G_HI, G_EXT, term="gravity", unit="px/tick^2"),
             "gamma": Coef(0., GAMMA_HI, log=False, p_zero=.35, term="linear drag", unit="1/tick")}
    COMBOS = ((("g", "hi"), ("gamma", "hi")), (("g", "lo"), ("gamma", "hi")))
    COORDS = {"log_g": "ln g (curvature of free flight)", "gamma": "linear drag rate"}
    OBSERVABLE = ("ball position",)
    HIDDEN_DOF = ()
    VIOLATIONS = {"V1": "horizontal self-acceleration: a_x += dose (uniform horizontal motion broken)",
                  "V2": "gravity jumps to g * (1 + dose) at t_v, frames unchanged",
                  "V3": "negative drag injects energy: gamma -> -dose"}
    ACTION_MANIFEST = {"quantity": "acceleration of the ball (per unit mass; like an extra tilt of the gravity field)",
                       "gain": G0, "unit": "px/tick^2", "zero_action": "free flight under gravity and drag"}
    SYMMETRY_MANIFEST = {
        "mirror": {"status": "exact for the left-right mirror away from the side walls", "action": "u_x -> -u_x"},
        "translation": {"status": "exact horizontally away from walls; vertical shifts change only wall times",
                        "action": "unchanged"},
        "galilean": {"status": "exact horizontally for gamma = 0 away from walls", "action": "unchanged"},
        "time_reversal": {"status": "exact only for gamma = 0 (u -> u)", "action": "u -> u"}}
    WRONG_LAWS = {"no_gravity": "g = 0 (straight-line flight)", "aristotelian": "velocity proportional to the action",
                  "dragless": "gamma = 0"}
    LAWS = ("parabola", "uniform_horizontal", "action_acceleration", "energy_budget")

    def n_bodies(self, geometry):
        return 1

    def masses(self, setup):
        """The law has no mass; energies, work and dissipation are per unit mass."""
        return np.ones(1)

    def geometry(self, trajectory_id, shape):
        """Stream 0, fixed order: position (2 uniforms), speed, angle. Independent of the coefficients."""
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        x = g.uniform(self.X_LO, self.X_HI); y = g.uniform(self.Y_LO, self.Y_HI)
        speed = g.uniform(self.V_LO, self.V_HI); angle = g.uniform(self.ANGLE_LO, self.ANGLE_HI)
        return {"x0": np.array([[x, y]]), "v0": np.array([[speed*math.cos(angle), speed*math.sin(angle)]])}

    def initial(self, setup):
        return self.pack(setup.geometry["x0"], setup.geometry["v0"], 0., 0.)

    def _coefs(self, setup, violated):
        g, gamma, ax = setup.params["g"], setup.params["gamma"], 0.
        viol = self.violation(setup) if violated else None
        if viol is not None:
            if viol["op"] == "V1":
                ax = viol["dose"]
            elif viol["op"] == "V2":
                g = g*(1.+viol["dose"])
            elif viol["op"] == "V3":
                gamma = -viol["dose"]
        return g, gamma, ax

    def accel(self, x, v, u, setup, violated=False):
        """→ (a [1, 2], action power, dissipation rate, terms). E = |v|^2 / 2 + g_declared y; every force a violation operator
        adds beyond the declared law (V1's a_x, V2's extra gravity) is booked as work, so E(t) - E(0) = W - D still closes."""
        g, gamma, ax = self._coefs(setup, violated)
        grav = np.array([[0., -g]]); drag = -gamma*v; act = self.G0*np.asarray(u, dtype=np.float64)[None]
        extra = np.array([ax, -(g-setup.params["g"])])
        a = grav+drag+act+np.array([[ax, 0.]])
        p_act = float(act[0]@v[0])+float(extra@v[0])
        p_diss = float(gamma*(v[0]@v[0]))
        terms = {"gravity": grav[0], "drag": drag[0], "action": act[0]}
        if ax:
            terms["V1"] = np.array([ax, 0.])
        return a, p_act, p_diss, terms

    def accel_bound(self, x, v, u, setup, violated, h):
        """|a| <= g + |ax| + G0 |u| + |gamma| V with V = |v0| + A h on the step: A = (P + |gamma| |v0|) / (1 - |gamma| h)."""
        g, gamma, ax = self._coefs(setup, violated)
        q = abs(gamma)
        if q*h >= .5:
            return np.full(1, np.inf)
        P = abs(g)+abs(ax)+self.G0*math.hypot(*np.asarray(u, dtype=np.float64))
        return np.full(1, (P+q*float(np.hypot(*v.T).max()))/(1.-q*h))

    def potential(self, states, setup):
        """Gravitational potential per unit mass, g y (zero at the canvas bottom edge)."""
        return setup.params["g"]*np.asarray(states)[:, 1]

    def energy(self, states, setup):
        return self.kinetic(states, setup)+self.potential(states, setup)

    def coordinates(self, setup) -> dict:
        return {"log_g": math.log(setup.params["g"]), "gamma": setup.params["gamma"]}

    def applicability(self, truth, t0, T) -> dict:
        """parabola: u = 0, gamma = 0, no wall; uniform_horizontal: same, horizontal velocity constant; action_acceleration:
        any action, no wall (the acceleration change equals G0 Delta u); energy_budget: always (walls are elastic)."""
        u = truth["u"][t0:t0+T]
        walls = self.wall_in_window(truth, t0, T)      # impacts, plastic entries and persistent contact (WALLC1)
        free = not np.any(u)
        undamped = truth["params"]["gamma"] == 0.
        return {"parabola": free and undamped and not walls, "uniform_horizontal": free and undamped and not walls,
                "action_acceleration": not walls, "energy_budget": True}


# ———————————————————————————— spring oscillator (vibration) ————————————————————————————
class SpringOscillator(_Catalogued, DiscSystem):
    """m x'' = -k (x - p) - c x' + F0 u: one disc tied to a fixed peg p by one spring of zero rest length (top view). Each axis is
    the textbook oscillator x'' = -(k/m) x, period 2 pi sqrt(m/k), the same in every direction, so every push direction acts.
    Coefficients per trajectory: m (log U[M_LO, M_HI], extrapolation above), k (log U[K_LO, K_HI], extrapolation above),
    gamma = c / m (35 % exactly 0, else U[0, GAMMA_HI]). Identifiable: free oscillation fixes k/m and gamma; the known force
    F0 u fixes m and with it k (mass claims need a non-zero action in the context, as M1).
    Geometry (stream 0, independent of the coefficients): peg in [PEG_LO, PEG_HI]^2, initial offset uniform in a disc of radius
    OFFSET, initial velocity uniform in a disc of radius SPEED. Elastic walls at the canvas edges (fallback, flagged)."""
    name = "spring_oscillator"
    SCENE = "peg"
    encoding = "pair"
    RADIUS = 10.
    NMAX = 1
    COLLIDE = False
    F0 = 3.                       # V14-new scan design S-B: 3-sigma response at the weakest corner down to L = 2 (sigma 2.3)
    M_LO, M_HI, M_EXT = .5, 2., 3.
    K_LO, K_HI, K_EXT = .015, .06, .08
    GAMMA_HI = .06
    PEG_LO, PEG_HI = 108., 148.
    OFFSET = 50.
    SPEED = 2.
    PEG_RADIUS = 3.
    PEG_COLOR = np.array([200., 200., 205.])
    COEFS = {"m0": Coef(M_LO, M_HI, M_HI, M_EXT, term="inertia", unit="mass"),
             "k": Coef(K_LO, K_HI, K_HI, K_EXT, term="spring", unit="mass/tick^2"),
             "gamma": Coef(0., GAMMA_HI, log=False, p_zero=.35, term="damping", unit="1/tick")}
    COMBOS = ((("m0", "hi"), ("k", "lo")), (("k", "hi"), ("gamma", "hi")))
    COORDS = {"log_m0": "ln m (absolute via the known force F0 u; needs a non-zero action in the context)",
              "log_k": "ln k", "gamma": "c / m", "log_omega2": "ln (k / m), from free oscillation alone"}
    OBSERVABLE = ("disc position", "peg position", "spring polyline (length)")
    HIDDEN_DOF = ()
    VIOLATIONS = {"V1": "negative damping injects energy: gamma -> -dose",
                  "V2": "the spring is stiffer along x by (1 + dose) from t_v (isotropy broken; frames unchanged)",
                  "V3": "m jumps to m * (1 + dose) at t_v, frames unchanged"}
    ACTION_MANIFEST = {"quantity": "force on the disc", "gain": F0, "unit": "mass*px/tick^2", "zero_action": "no external force"}
    SYMMETRY_MANIFEST = {
        "rotation": {"status": "exact about the peg away from walls", "action": "u rotates with the scene"},
        "mirror": {"status": "exact through the peg away from walls", "action": "u mirrors with the scene"},
        "time_reversal": {"status": "exact only for gamma = 0 and u = 0", "action": "u -> u (zero)"}}
    WRONG_LAWS = {"massless": "ignore the mass: a = F0 u", "free": "k = 0", "undamped": "c = 0"}
    LAWS = ("shm_period", "isotropy", "force_response", "energy_budget")

    def n_bodies(self, geometry):
        return 1

    def geometry(self, trajectory_id, shape):
        """Stream 0, fixed order: peg (2 uniforms), offset radius and angle, speed radius and angle."""
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        peg = g.uniform(self.PEG_LO, self.PEG_HI, 2)
        r = self.OFFSET*math.sqrt(g.random()); a = g.uniform(0., 2*math.pi)
        s = self.SPEED*math.sqrt(g.random()); b = g.uniform(0., 2*math.pi)
        x0 = peg+r*np.array([math.cos(a), math.sin(a)])
        v0 = s*np.array([math.cos(b), math.sin(b)])
        return {"peg": peg, "x0": x0[None], "v0": v0[None]}

    def initial(self, setup):
        return self.pack(setup.geometry["x0"], setup.geometry["v0"], 0., 0.)

    def _coefs(self, setup, violated):
        """→ (m, k, gamma, kx_extra): kx_extra = extra stiffness along x under V2."""
        p = setup.params
        m, k, gamma, kx = p["m0"], p["k"], p["gamma"], 0.
        viol = self.violation(setup) if violated else None
        if viol is not None:
            if viol["op"] == "V1":
                gamma = -viol["dose"]
            elif viol["op"] == "V2":
                kx = k*viol["dose"]
            elif viol["op"] == "V3":
                m = m*(1.+viol["dose"])
        return m, k, gamma, kx

    def effective_masses(self, setup, violated=False):
        return np.array([self._coefs(setup, violated)[0]])

    def accel(self, x, v, u, setup, violated=False):
        """→ (a [1, 2], action power, dissipation rate, terms). E = m |v|^2 / 2 + k |x - p|^2 / 2 with the declared m, k; the
        V2 extra force is booked as work so the budget closes (V3 changes the inertia, the budget is not defined there)."""
        m, k, gamma, kx = self._coefs(setup, violated)
        d = x[0]-setup.geometry["peg"]
        spring = -k*d-np.array([kx*d[0], 0.])
        drag = -gamma*m*v[0]
        act = self.F0*np.asarray(u, dtype=np.float64)
        a = ((spring+drag+act)/m)[None]
        p_act = float(act@v[0])-kx*float(d[0]*v[0, 0])
        p_diss = float(gamma*m*(v[0]@v[0]))
        return a, p_act, p_diss, {"spring": spring, "drag": drag, "action": act}

    def accel_bound(self, x, v, u, setup, violated, h):
        """|a| <= (k' (|d0| + V h) + F0 |u|) / m + |gamma| V, d0 = x - peg, k' = k + |V2 extra|, V = |v0| + A h:
        A = (P + Q |v0|) / (1 - Q h) with P = (k' |d0| + F0 |u|) / m, Q = k' h / m + |gamma| (m, gamma as under V1 / V3)."""
        m, k, gamma, kx = self._coefs(setup, violated)
        kk = k+abs(kx)
        P = (kk*math.hypot(*(x[0]-setup.geometry["peg"]))+self.F0*math.hypot(*np.asarray(u, dtype=np.float64)))/m
        Q = kk*h/m+abs(gamma)
        if Q*h >= .5:
            return np.full(1, np.inf)
        return np.full(1, (P+Q*float(np.hypot(*v[0])))/(1.-Q*h))

    def potential(self, states, setup):
        d = np.asarray(states)[:, :2]-setup.geometry["peg"]
        return .5*setup.params["k"]*(d**2).sum(-1)

    def energy(self, states, setup):
        return self.kinetic(states, setup)+self.potential(states, setup)

    def draw_links(self, canvas, f, x, setup):
        peg = setup.geometry["peg"]
        canvas.polyline(f, zigzag(peg, x[0], self.RADIUS if math.hypot(*(x[0]-peg)) > 2*self.RADIUS else 0.), 1.,
                        SPRING_COLOR)

    def draw(self, states, setup: Setup, resolution: int = 256, background: str = "grid") -> np.ndarray:
        """The spring, the peg over it (fixed), the disc (covers the peg near equilibrium) and its marker."""
        states = np.asarray(states, dtype=np.float64)
        canvas = Canvas(len(states), resolution, background)
        color = setup.appearance["colors"][0]
        from .render import MARKER_COLOR
        for f, s in enumerate(states):
            x = s[:2].reshape(1, 2)
            self.draw_links(canvas, f, x, setup)
            canvas.disc(f, setup.geometry["peg"], self.PEG_RADIUS, self.PEG_COLOR)
            canvas.disc(f, x[0], self.RADIUS, color)
            canvas.ring(f, x[0], self.RADIUS-3.5, 1.1, MARKER_COLOR)
        return canvas.finish()

    def coordinates(self, setup) -> dict:
        p = setup.params
        return {"log_m0": math.log(p["m0"]), "log_k": math.log(p["k"]), "gamma": p["gamma"],
                "log_omega2": math.log(p["k"]/p["m0"])}

    def applicability(self, truth, t0, T) -> dict:
        u = truth["u"][t0:t0+T]
        walls = self.wall_in_window(truth, t0, T)      # impacts, plastic entries and persistent contact (WALLC1)
        free = not np.any(u)
        return {"shm_period": free and not walls, "isotropy": not walls, "force_response": bool(np.any(u)) and not walls,
                "energy_budget": True}


# ———————————————————————————— open chain (vibration) ————————————————————————————
class OpenChain(_Catalogued, OscillatorNet):
    """The M1 law (OscillatorNet: m_i x_i'' = sum_j k (|x_j - x_i| - l_ij) e_ij - c_i x_i' + delta_i0 F0 u) on an open chain
    0 - 1 - 2 (two springs, free-floating, push on end disc 0). Coefficients as M1 for three bodies: m0, m1, m2, one shared k,
    one shared gamma; k in [K_A/4, K_A] and gamma in [0, 0.1] with F0 = 3 (V14-new scan design C-B: softer and less damped than
    M1 so that pushes of 3-16 ticks stay readable at the weakest corner). Geometry (stream 0, independent of the coefficients): rest lengths L01, L12 in [L_LO, L_HI], interior
    angle at disc 1 in [ANGLE_LO, ANGLE_HI] (pi = straight), rotation, centre, initial offsets in a disc of radius
    DISPLACEMENT per body, rigid spin. The ends 0 and 2 are not connected: the chain bends freely (zero-frequency mode); the
    disc contact of M1 (v1.3, r10 §5 F1) stays on as a guard and contact ticks are flagged (the rest-length and angle ranges
    keep them rare: measured in the V14-new dry run)."""
    name = "open_chain"
    SCENE = "chain"
    NMAX = 3
    L_LO, L_HI = 54., 90.           # M1 rest lengths [36, 60] x 1.5 (thread "放大 M1 几何": non-adjacent discs must not touch)
    ANGLE_LO, ANGLE_HI = math.radians(100.), math.radians(180.)
    CENTER_LO, CENTER_HI = 104., 152.
    SHAPES = ()
    F0 = 3.                         # V14-new scan design C-B: 3-sigma response at the weakest corner down to L = 3 (sigma 2.3)
    COEFS = {**{f"m{i}": Coef(.5, 2., 2., 3., term="inertia", unit="mass") for i in range(3)},
             "k": Coef(K_A/4, K_A, K_A, 1.25*K_A, term="spring", unit="mass/tick^2"),
             "gamma": Coef(0., .1, log=False, p_zero=.35, term="damping", unit="1/tick")}
    COORDS = {"log_m0": "ln m0 (absolute via the known force F0 u on disc 0; needs a non-zero action in the context)",
              "log_m1": "ln m1", "log_k": "ln k (shared by both springs)", "gamma": "c_i / m_i (shared by every disc)"}

    def geometry(self, trajectory_id, shape):
        """Stream 0, fixed order: two rest lengths, bend angle, bend side, rotation, centre, three offsets (radius, angle),
        spin. Offsets that would start two discs closer than INIT_GAP are halved (no extra draw), as M1."""
        if shape is not None:
            raise ValueError("open_chain has no held-out shapes")
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        L = g.uniform(self.L_LO, self.L_HI, 2)
        phi = g.uniform(self.ANGLE_LO, self.ANGLE_HI)
        side = 1. if g.random() < .5 else -1.
        theta = g.uniform(0., 2*math.pi)
        center = g.uniform(self.CENTER_LO, self.CENTER_HI, 2)
        rad = self.DISPLACEMENT*np.sqrt(g.random(3)); ang = g.uniform(0., 2*math.pi, 3)
        omega = g.uniform(-.03, .03)
        p = np.array([[-L[0], 0.], [0., 0.], [-L[1]*math.cos(phi), side*L[1]*math.sin(phi)]])
        p = p-p.mean(0)
        rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        rest = p@rot.T+center
        edges = ((0, 1), (1, 2))
        lengths = np.array([np.hypot(*(rest[j]-rest[i])) for i, j in edges])
        disp = np.stack((rad*np.cos(ang), rad*np.sin(ang)), -1)
        rel = rest-rest.mean(0)
        v0 = omega*np.stack((-rel[:, 1], rel[:, 0]), -1)
        scale = 1.
        for scale in (1., .5, .25, .125, 0.):
            x0 = rest+scale*disp
            if min(math.hypot(*(x0[j]-x0[i])) for i in range(3) for j in range(i+1, 3)) >= 2*self.RADIUS+self.INIT_GAP:
                break
        return {"topology": "chain", "rest": rest, "edges": edges, "lengths": lengths, "x0": x0, "v0": v0,
                "offset_scale": scale, "bend": float(phi)}

    def coordinates(self, setup) -> dict:
        p = setup.params
        return {"log_m0": math.log(p["m0"]), "log_m1": math.log(p["m1"]), "log_k": math.log(p["k"]), "gamma": p["gamma"]}


MODELS = {m.name: m for m in (Projectile(), SpringOscillator(), OpenChain())}
assert tuple(MODELS) == core.V14_NEW

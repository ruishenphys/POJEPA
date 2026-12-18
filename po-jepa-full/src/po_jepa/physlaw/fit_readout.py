"""Simulator-fit coefficient readout of M1 oscillator_net and M2 forced_bodies (DSET1b; Jerry 2026-12-16).

I1a-obs readout of these two systems: the coefficients are read from a window of consecutive frames of one trajectory. The
window length is free. The declared readout (spec v1.2, Jerry 16:21 UTC) is the registered context of K = 32 transitions:
raw frames I_{t0-33} .. I_{t0} (34 frames of a pair-encoded system), actions u_{t0-32} .. u_{t0-1} given, u_{t0-33} not given.
A whole trajectory (ticks -1..H) or a shorter context are read by the same code. The estimator fits the simulator to the
observed positions:

    minimise over theta   1/2 sum_{frames, bodies, axes} ((x_sim(theta) - x_obs) / f)^2  +  1/2 sum_c ((theta_c - mean_c) / sd_c)^2
                          + 1/2 sum_{actions not given} |u|^2 / sd_u^2

Inputs (nothing else may enter): the observed positions x_obs [F, n, 2] (already carrying the f-level noise), the actions of
the F - 1 transitions between them [F - 1, 2] and the scene label (topology / body count, and for M2 the way the action acts).
A transition whose action the reader is not given (time_index: the first raw frame of a pair context only observes the
velocity, its action is not part of the context) is passed as a NaN row and becomes two more unknowns in [-0.5, 0.5] with
a Gaussian prior of the commanded-action distribution (20 % zero, else U[-0.5, 0.5]: mean 0, sd sqrt(0.8 / 12) per axis).
Unknowns theta: every coefficient of every body on stage (M1: ln m_i, ln k, gamma; M2: ln m_i, gamma, mu, mu_s/mu_k), the
positions and velocities at the first frame, for M1 the rest length of every spring, and the actions not given.
Prior: independent Gaussians on the coefficients (and the actions not given) only, never on the state: mean and standard deviation of the training distribution of the
coordinate (ln for log-uniform coefficients; the zero atom of gamma / mu is part of the distribution). Physical bounds
gamma >= 0, mu >= 0, mu_s/mu_k >= 1, rest length > 0.
Starts: three, the prior mean and the prior mean -/+ one standard deviation on every coefficient; the solution of least
cost is returned. The start of the state comes from the observations (first frame, first frame difference, mean edge length).
Each start is fitted on growing prefixes of the window (stages(): 8, 16, 32, … transitions, then all of it).

The fit does not call the reference simulator (pure Python, one fit would take minutes). FitModel integrates the same
equations and event maps in batch (all finite-difference columns at once): RK4 with SUBSTEPS per tick, event times from the
cubic Hermite interpolant of the step, friction near v = 0 on recursively refined steps (down to 1 / (SUBSTEPS * MICRO) tick) with the reference stop rule. Its distance
from the reference simulator at the true parameters is bounded in the tests and reported per trajectory by the scanner
(model_gap); it must stay far below f.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares

from . import core
from .core import Coef
from .mechanics import BOX, SAFETY, TOPOLOGIES

SUBSTEPS = 8                # RK4 steps per tick of the fit model (the reference uses 64 with exact event handling)
REFINE = 8                  # friction near v = 0: a step is replaced by REFINE finer steps, REFINE_DEPTH times
REFINE_DEPTH = 2            # → the finest step is 1 / (SUBSTEPS * MICRO) = 1 / 512 tick
MICRO = REFINE**REFINE_DEPTH
MAX_EVENTS = 8              # events handled inside one step per batch element
CROSS_BISECTIONS = 40       # event time on the Hermite interpolant
STARTS = (0., -1., 1.)      # coefficient starts, in prior standard deviations from the prior mean
U_MAX = .5                  # actions live in [-0.5, 0.5]^2
U_ZERO = .2                 # share of zero segments of the commanded actions (core.commanded)
U_PRIOR_SD = math.sqrt((1.-U_ZERO)*(2*U_MAX)**2/12.)      # sd of one axis of a commanded action (mean 0)
MIN_TRANSITIONS = 2
MAX_NFEV = 200              # per stage and start
FIRST_STAGE = 8             # transitions of the first fitted prefix (stages())
REST_MIN = 1.               # px: lower bound of a rest length
FD_STEP = {"coef": 1e-4, "rest": 1e-3, "x": 1e-3, "v": 1e-4, "u": 1e-4}


@dataclass(frozen=True)
class Scene:
    """The scene label the estimator may know: system, body count, spring topology (M1), action coupling (M2)."""
    system: str
    n: int
    topology: str | None = None
    mode: str | None = None

    def __post_init__(self):
        m = core.model(self.system)
        if type(self.n) is not int or not 1 <= self.n <= m.NMAX:
            raise ValueError("body count out of range")
        if self.system == "oscillator_net":
            if self.topology not in TOPOLOGIES or self.mode is not None:
                raise ValueError("oscillator_net scenes are labelled by a topology")
            if 1+max(max(e) for e in TOPOLOGIES[self.topology]) != self.n:
                raise ValueError("topology does not match the body count")
        else:
            if self.mode not in m.COEFS["mode"].options or self.topology is not None:
                raise ValueError("forced_bodies scenes are labelled by the action coupling")

    @property
    def edges(self):
        return TOPOLOGIES[self.topology] if self.topology else ()


def prior_moments(c: Coef) -> tuple[float, float]:
    """Mean and standard deviation of the training distribution of a coefficient's coordinate: ln value for log-uniform
    coefficients, the value itself otherwise (mixture of the zero atom p_zero and U[lo, hi])."""
    if c.log:
        if c.p_zero:
            raise ValueError("a log coordinate has no zero atom")
        a, b = math.log(c.lo), math.log(c.hi)
        return (a+b)/2., (b-a)/math.sqrt(12.)
    p = 1.-c.p_zero
    mu = (c.lo+c.hi)/2.
    mean = p*mu
    second = p*((c.hi-c.lo)**2/12.+mu*mu)
    return mean, math.sqrt(second-mean*mean)


def window_actions(u, first_tick: int, last_tick: int, hide_first: bool) -> np.ndarray:
    """Actions of the transitions between the frames of ticks first_tick .. last_tick of a trajectory with commanded actions
    u [H, 2]: row i moves tick first_tick + i to the next. The prehistory tick -1 -> 0 always runs with zero action (known by
    protocol). hide_first: the first transition's action is not given to the reader (pair context, time_index) → NaN row,
    also when it is the prehistory tick (a context reader is never told that its first frame is tick -1)."""
    u = core.check_actions(u)
    if type(first_tick) is not int or type(last_tick) is not int or not -1 <= first_tick < last_tick <= len(u):
        raise ValueError("window ticks must satisfy -1 <= first < last <= horizon")
    rows = np.array([np.zeros(2) if t < 0 else u[t] for t in range(first_tick, last_tick)])
    if hide_first:
        rows[0] = np.nan
    return rows


def layout(scene: Scene, hidden_actions: int = 0) -> dict:
    """Parameter vector: coefficient coordinates, rest lengths (M1), positions and velocities at the first frame, then the
    actions that are not given (two entries each)."""
    n = scene.n
    coefs = [f"log_m{i}" for i in range(n)]
    coefs += ["log_k", "gamma"] if scene.system == "oscillator_net" else ["gamma", "mu", "ratio"]
    rest = [f"rest_{i}{j}" for i, j in scene.edges]
    names = coefs+rest+[f"x{i}_{a}" for i in range(n) for a in "xy"]+[f"v{i}_{a}" for i in range(n) for a in "xy"]
    names += [f"u{h}_{a}" for h in range(hidden_actions) for a in "xy"]
    nc, nr, nu = len(coefs), len(rest), 2*hidden_actions
    lower = np.full(len(names), -np.inf); upper = np.full(len(names), np.inf)
    if nu:
        lower[-nu:] = -U_MAX; upper[-nu:] = U_MAX
    for name, lo in (("gamma", 0.), ("mu", 0.), ("ratio", 1.)):
        if name in coefs:
            lower[coefs.index(name)] = lo
    lower[nc:nc+nr] = REST_MIN
    step = np.concatenate((np.full(nc, FD_STEP["coef"]), np.full(nr, FD_STEP["rest"]), np.full(2*n, FD_STEP["x"]),
                           np.full(2*n, FD_STEP["v"]), np.full(nu, FD_STEP["u"])))
    table = core.model(scene.system).COEFS
    prior = np.array([prior_moments(table[c[4:] if c.startswith("log_") else c]) for c in coefs])
    return {"names": names, "coefs": coefs, "nc": nc, "nr": nr, "nu": nu, "n": n, "n_prior": nc+nu, "lower": lower, "upper": upper, "step": step,
            "prior_mean": prior[:, 0], "prior_sd": prior[:, 1]}


class FitModel:
    """Batched forward model of one scene: positions [B, T + 1, n, 2] for parameter vectors [B, P] and the transition actions
    u [T, 2] (NaN rows = actions that are not given and sit in the parameter vector)."""

    def __init__(self, scene: Scene, u):
        self.scene = scene
        self.model = core.model(scene.system)
        u = np.asarray(u, dtype=np.float64)
        if u.ndim != 2 or u.shape[1] != 2 or len(u) < MIN_TRANSITIONS:
            raise ValueError(f"actions must be [T, 2] with T >= {MIN_TRANSITIONS}")
        self.hidden = np.isnan(u).any(1)
        if np.isnan(u[self.hidden]).sum() != 2*self.hidden.sum() or not np.isfinite(u[~self.hidden]).all():
            raise ValueError("given actions must be finite; actions that are not given are whole NaN rows")
        if np.abs(u[~self.hidden]).max(initial=0.) > U_MAX:
            raise ValueError("given actions must lie in [-0.5, 0.5]")
        self.hidden_rows = np.nonzero(self.hidden)[0]
        self.u = u
        self.lay = layout(scene, int(self.hidden.sum()))
        n = scene.n
        self.n = n
        self.r = self.model.RADIUS
        self.osc = scene.system == "oscillator_net"
        self.pairs = [(i, j) for i in range(n) for j in range(i+1, n)] if self.model.COLLIDE else []
        self.pi = np.array([p[0] for p in self.pairs], dtype=int)
        self.pj = np.array([p[1] for p in self.pairs], dtype=int)

    # —— parameters ——
    def split(self, theta):
        theta = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        lay = self.lay; n = self.n; nc, nr = lay["nc"], lay["nr"]
        P = {"m": np.exp(theta[:, :n])}
        if self.osc:
            P["k"] = np.exp(theta[:, n]); P["gamma"] = theta[:, n+1]; P["rest"] = theta[:, nc:nc+nr]
        else:
            P["gamma"] = theta[:, n]; P["mu"] = theta[:, n+1]; P["mu_s"] = theta[:, n+1]*theta[:, n+2]
        x = theta[:, nc+nr:nc+nr+2*n].reshape(-1, n, 2).copy()
        v = theta[:, nc+nr+2*n:nc+nr+4*n].reshape(-1, n, 2).copy()
        return P, x, v, theta[:, nc+nr+4*n:].reshape(len(theta), -1, 2)

    @staticmethod
    def take(P, idx):
        return {k: a[idx] for k, a in P.items()}

    # —— dynamics ——
    def external(self, P, u):
        """Acceleration from the action u [B, 2] → [B, n, 2] (constant within a tick)."""
        m = P["m"]; B = len(m)
        a = np.zeros((B, self.n, 2))
        mode = "push0" if self.osc else self.scene.mode
        if mode == "push0":
            a[:, 0] = self.model.F0*u/m[:, 0, None]
        elif mode == "uniform":
            a[:] = self.model.F0*u[:, None, :]/m[:, :, None]
        else:
            a[:] = self.model.G0*u[:, None, :]
        return a

    def accel(self, P, x, v, a_ext):
        if self.osc:
            F = np.zeros_like(x)
            for e, (i, j) in enumerate(self.scene.edges):
                d = x[:, j]-x[:, i]
                L = np.hypot(d[:, 0], d[:, 1])
                f = (P["k"]*(L-P["rest"][:, e])/L)[:, None]*d
                F[:, i] += f; F[:, j] -= f
            return F/P["m"][:, :, None]-P["gamma"][:, None, None]*v+a_ext
        speed = np.hypot(v[..., 0], v[..., 1])
        ae = np.hypot(a_ext[..., 0], a_ext[..., 1])
        mu = P["mu"][:, None]
        moving = speed > 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            kinetic = -mu[..., None]*v/speed[..., None]
            slip = -mu[..., None]*a_ext/ae[..., None]
        stuck = ae <= P["mu_s"][:, None]
        rest = np.where(stuck[..., None], -a_ext, np.where((ae > 0.)[..., None], slip, 0.))
        fric = np.where(moving[..., None], kinetic, rest)
        return a_ext-P["gamma"][:, None, None]*v+fric

    def rk4(self, P, x, v, a_ext, h):
        h = h[:, None, None]
        a1 = self.accel(P, x, v, a_ext)
        a2 = self.accel(P, x+h/2*v, v+h/2*a1, a_ext)
        a3 = self.accel(P, x+h/2*(v+h/2*a1), v+h/2*a2, a_ext)
        a4 = self.accel(P, x+h*(v+h/2*a2), v+h*a3, a_ext)
        return x+h*v+h*h*(a1+a2+a3)/6, v+h*(a1+2*a2+2*a3+a4)/6

    # —— events: walls and disc pairs ——
    def gaps(self, x):
        r = self.r
        g = [np.stack((x[..., 0]-r, BOX-r-x[..., 0], x[..., 1]-r, BOX-r-x[..., 1]), -1).reshape(len(x), -1)]
        if self.pairs:
            d = x[:, self.pj]-x[:, self.pi]
            g.append(np.hypot(d[..., 0], d[..., 1])-2*r)
        return np.concatenate(g, 1)

    def rate(self, x, v, s):
        """d gap / dt of surface s for one batch element (x, v: [n, 2])."""
        if s < 4*self.n:
            i, side = divmod(s, 4)
            c = v[i, 0 if side < 2 else 1]
            return c if side % 2 == 0 else -c
        i, j = self.pairs[s-4*self.n]
        d = x[j]-x[i]
        return float(d@(v[j]-v[i]))/max(math.hypot(d[0], d[1]), 1e-300)

    def apply(self, x, v, m, s):
        """Event map of surface s on one batch element, in place: wall mirror or elastic disc impulse."""
        if s < 4*self.n:
            i, side = divmod(s, 4)
            v[i, 0 if side < 2 else 1] *= -1.
            return
        i, j = self.pairs[s-4*self.n]
        d = x[j]-x[i]
        nrm = d/math.hypot(d[0], d[1])
        J = 2.*m[i]*m[j]/(m[i]+m[j])*float((v[i]-v[j])@nrm)
        v[i] = v[i]-J/m[i]*nrm; v[j] = v[j]+J/m[j]*nrm

    def crossing(self, x0, v0, x1, v1, h, cross):
        """First zero of each crossing surface's gap on the cubic Hermite interpolant, as a fraction of the step [B, S]
        (1 where the surface does not cross)."""
        hh = h[:, None, None]
        d = x1-x0
        c1, c2, c3 = hh*v0, 3*d-hh*(2*v0+v1), -2*d+hh*(v0+v1)
        lo = np.zeros(cross.shape); hi = np.ones(cross.shape)
        for _ in range(CROSS_BISECTIONS):
            mid = .5*(lo+hi)
            # positions per surface differ (each has its own sigma): evaluate surface by surface on the bodies it involves
            g = self._gap_at(x0, c1, c2, c3, mid)
            inside = g <= 0.
            hi = np.where(inside, mid, hi); lo = np.where(inside, lo, mid)
        return np.where(cross, hi, 1.)

    def _gap_at(self, x0, c1, c2, c3, sigma):
        """Gap of every surface at its own fraction sigma [B, S]."""
        n, r = self.n, self.r
        out = np.empty(sigma.shape)

        def pos(body, s):                      # body [k] indices, s [B, k] → [B, k, 2]
            s = s[..., None]
            return x0[:, body]+s*(c1[:, body]+s*(c2[:, body]+s*c3[:, body]))
        body = np.repeat(np.arange(n), 4)
        p = pos(body, sigma[:, :4*n])
        side = np.tile(np.arange(4), n)
        coord = np.where(side < 2, p[..., 0], p[..., 1])
        out[:, :4*n] = np.where(side % 2 == 0, coord-r, BOX-r-coord)
        if self.pairs:
            s = sigma[:, 4*n:]
            d = pos(self.pj, s)-pos(self.pi, s)
            out[:, 4*n:] = np.hypot(d[..., 0], d[..., 1])-2*r
        return out

    def step(self, P, x, v, a_ext, h):
        """One RK4 step of length h [B] per batch element with the wall / disc events inside it."""
        rem = np.array(h, dtype=np.float64)
        m = P["m"]
        for _ in range(MAX_EVENTS):
            live = rem > 0.
            g0 = self.gaps(x)
            touching = (g0 <= 0.) & live[:, None]
            if touching.any():                 # contact at the step start: the map applies now if the bodies approach
                for b, s in zip(*np.nonzero(touching)):
                    if self.rate(x[b], v[b], s) < 0.:
                        self.apply(x[b], v[b], m[b], s)
            x1, v1 = self.rk4(P, x, v, a_ext, rem)
            cross = (self.gaps(x1) < 0.) & (g0 > 0.) & live[:, None]
            if not cross.any():
                return x1, v1
            sigma = self.crossing(x, v, x1, v1, rem, cross)
            first = sigma.min(1)
            hit = cross.any(1)
            tau = np.where(hit, first*rem, rem)
            x, v = self.rk4(P, x, v, a_ext, tau)
            for b in np.nonzero(hit)[0]:
                s = int(np.argmin(sigma[b]))
                if self.rate(x[b], v[b], s) < 0.:
                    self.apply(x[b], v[b], m[b], s)
            rem = rem-tau
        return x, v

    # —— friction near v = 0 ——
    def risk(self, P, v, a_ext, h):
        """Bodies that can reach zero speed within a step h (the reference criterion): [B, n] risky, [B, n] stoppable."""
        speed = np.hypot(v[..., 0], v[..., 1])
        ae = np.hypot(a_ext[..., 0], a_ext[..., 1])
        mu = P["mu"][:, None]
        rate = mu+ae+np.abs(P["gamma"])[:, None]*speed
        return (speed > 0.) & (mu > 0.) & (speed <= SAFETY*h*rate), (mu > 0.) & (ae < mu)

    def substep(self, P, x, v, a_ext, h, depth=0):
        """One step of length h. Friction systems: batch elements with a body that can reach zero speed within h are
        advanced on REFINE finer steps instead, recursively down to h / MICRO; there the reference stop rule applies (a
        stoppable body still at risk is stopped) and RK4 takes the step."""
        B = len(x)
        if self.osc:
            return self.step(P, x, v, a_ext, np.full(B, h))
        risky, stoppable = self.risk(P, v, a_ext, h)
        if depth == REFINE_DEPTH:
            v[risky & stoppable] = 0.          # the stop map; the static test then holds (mu_s >= mu_k > |a_ext|)
            return self.step(P, x, v, a_ext, np.full(B, h))
        fine = risky.any(1)
        if not fine.any():
            return self.step(P, x, v, a_ext, np.full(B, h))
        x, v = self.step(P, x, v, a_ext, np.where(fine, 0., h))
        idx = np.nonzero(fine)[0]
        Q = self.take(P, idx); xs, vs, ae = x[idx], v[idx], a_ext[idx]
        for _ in range(REFINE):
            xs, vs = self.substep(Q, xs, vs, ae, h/REFINE, depth+1)
        x[idx], v[idx] = xs, vs
        return x, v

    def simulate(self, theta, transitions: int | None = None) -> np.ndarray:
        """Positions of the first transitions + 1 frames (all by default)."""
        P, x, v, free = self.split(theta)
        B = len(x)
        T = len(self.u) if transitions is None else transitions
        out = np.empty((B, T+1, self.n, 2))
        out[:, 0] = x
        h = 1./SUBSTEPS
        slot = {int(t): k for k, t in enumerate(self.hidden_rows)}
        for f in range(1, T+1):                              # frame f follows frame f - 1 under the action of row f - 1
            u = free[:, slot[f-1]] if f-1 in slot else np.broadcast_to(self.u[f-1], (B, 2))
            a_ext = self.external(P, u)
            for _ in range(SUBSTEPS):
                x, v = self.substep(P, x, v, a_ext, h)
            out[:, f] = x
        return out


class Problem:
    """Least-squares problem of one observed trajectory."""

    def __init__(self, scene: Scene, observed, u, noise_sd: float):
        observed = np.asarray(observed, dtype=np.float64)
        if not noise_sd > 0.:
            raise ValueError("noise_sd must be positive")
        self.fit = FitModel(scene, u)
        if observed.shape != (len(self.fit.u)+1, scene.n, 2) or not np.isfinite(observed).all():
            raise ValueError(f"observed positions must be finite [{len(self.fit.u)+1}, {scene.n}, 2] (one more frame than actions)")
        self.lay = self.fit.lay
        self.obs = observed
        self.f = float(noise_sd)
        self.total = len(self.fit.u)
        self.transitions = self.total              # the stage: only the first transitions + 1 frames enter the cost

    def residuals_batch(self, theta):
        theta = np.atleast_2d(theta)
        sim = self.fit.simulate(theta, self.transitions)
        data = ((sim-self.obs[None, :self.transitions+1])/self.f).reshape(len(theta), -1)
        nc, nu = self.lay["nc"], self.lay["nu"]
        prior = (theta[:, :nc]-self.lay["prior_mean"])/self.lay["prior_sd"]
        hidden = theta[:, theta.shape[1]-nu:]/U_PRIOR_SD
        return np.concatenate((data, prior, hidden), 1)

    def residuals(self, theta):
        return self.residuals_batch(theta)[0]

    def jacobian(self, theta):
        """Forward differences, all columns in one batch."""
        step = self.lay["step"]
        batch = np.concatenate((theta[None], theta[None]+np.diag(step)))
        r = self.residuals_batch(batch)
        return ((r[1:]-r[0])/step[:, None]).T

    def start(self, shift: float):
        """Coefficients at prior mean + shift sd (clipped to the bounds); the state from the observations only."""
        lay = self.lay; nc = lay["nc"]
        coef = np.maximum(lay["prior_mean"]+shift*lay["prior_sd"], lay["lower"][:nc])
        rest = [np.mean(np.hypot(*(self.obs[:, j]-self.obs[:, i]).T)) for i, j in self.fit.scene.edges]
        return np.concatenate((coef, rest, self.obs[0].ravel(), (self.obs[1]-self.obs[0]).ravel(), np.zeros(lay["nu"])))


def stages(transitions: int) -> list[int]:
    """Growing prefixes of the window (in transitions) fitted one after the other, each from the previous solution: 8, 16, 32,
    … and finally the whole window. A short prefix pins the initial state before a wall bounce, a stop or several
    oscillation periods can trap the whole-window fit in a wrong basin. Deterministic, from the window length only."""
    out, s = [], FIRST_STAGE
    while s < transitions:
        out.append(s); s *= 2
    return out+[transitions]


def fit(problem, starts=STARTS, stage_list=None, max_nfev: int = MAX_NFEV) -> dict:
    """The shared entry of every simulator-fit readout (M1, M2 here; other systems pass their own problem object).

    problem must offer: lay (dict with "names", "coefs" = the first len(coefs) entries of the parameter vector, "lower",
    "upper", optionally "n_prior" = number of prior residuals at the end of residuals(), default len(coefs)), total (transitions of the window), transitions (settable: only the first transitions + 1 frames enter the cost),
    residuals(theta) (data residuals in noise units, then the prior residuals), jacobian(theta) and
    start(shift) (coefficients at prior mean + shift sd, the state from the observations only).
    starts: coefficient starts in prior standard deviations; stage_list: growing prefixes ending with problem.total
    (default stages()). → coords {coefficient coordinate: estimate}, theta, names, cost (of the best start), costs (per
    start), start, nfev, chi2 (sum of squared data residuals of the best start) and dof (data residuals minus unknowns):
    chi2 / dof far above 1 says the fit missed the optimum, without looking at any truth."""
    lay = problem.lay
    stage_list = stages(problem.total) if stage_list is None else list(stage_list)
    if not stage_list or stage_list[-1] != problem.total or sorted(stage_list) != stage_list:
        raise ValueError("stages must grow and end with the whole window")
    best, costs, nfev = None, [], 0
    for shift in starts:
        theta = problem.start(shift)
        for stage in stage_list:
            problem.transitions = stage
            sol = least_squares(problem.residuals, theta, jac=problem.jacobian, bounds=(lay["lower"], lay["upper"]),
                                method="trf", x_scale="jac", max_nfev=max_nfev)
            theta = sol.x; nfev += int(sol.nfev)
        costs.append(float(sol.cost))
        if best is None or sol.cost < best[1].cost:
            best = (shift, sol)
    shift, sol = best
    data = sol.fun[:len(sol.fun)-lay.get("n_prior", len(lay["coefs"]))]
    return {"coords": {c: float(sol.x[i]) for i, c in enumerate(lay["coefs"])}, "theta": sol.x, "names": lay["names"],
            "cost": float(sol.cost), "costs": costs, "start": shift, "nfev": nfev,
            "chi2": float(data@data), "dof": int(data.size-sol.x.size)}


def estimate(scene: Scene, observed, u, noise_sd: float, max_nfev: int = MAX_NFEV) -> dict:
    """Fit one window of frames of M1 / M2 (see fit()). coords holds every coefficient unknown (ln masses of all bodies,
    ln k, gamma, mu, ratio)."""
    return fit(Problem(scene, observed, u, noise_sd), max_nfev=max_nfev)


def true_theta(scene: Scene, setup, state) -> np.ndarray:
    """Diagnostics only (never an estimator input): the parameter vector of the true setup and the true state at the first frame."""
    m = core.model(scene.system)
    p = setup.params; n = scene.n
    coef = [math.log(p[f"m{i}"]) for i in range(n)]
    coef += [math.log(p["k"]), p["gamma"]] if scene.system == "oscillator_net" else [p["gamma"], p["mu"], p["ratio"]]
    rest = list(setup.geometry["lengths"]) if scene.system == "oscillator_net" else []
    x, v, _, _ = m.unpack(np.asarray(state, dtype=np.float64), n)
    return np.concatenate((coef, rest, x.ravel(), v.ravel()))      # hidden actions, if any, are appended by the caller

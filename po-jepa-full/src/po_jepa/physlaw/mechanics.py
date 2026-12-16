"""Reference law-audit systems of P1 (spec v1.0 §4.1): M1 oscillator_net and M2 forced_bodies.

Both are planar discs integrated with RK4 substeps plus exact event handling: when a substep would cross an event surface
(wall contact, disc contact, a friction stop), the crossing time is located by bisection on partial RK4 steps, the event map is
applied there (mirror reflection, elastic impulse, v = 0 with the static-friction test) and the rest of the substep is integrated.
The state is [x (n,2), v (n,2), W, D] (W = work done by the action, D = dissipated energy), so the energy budget
E(t) - E(0) = W(t) - D(t) is carried exactly and continuation from any tick is bit-identical.

Units: pixels and ticks; masses dimensionless; forces mass * px / tick^2. World y is up (render row = 256 - y).
"""
import math

import numpy as np

from . import core
from .core import Choice, Coef, LawModel, Setup
from .render import MARKER_COLOR, SPRING_COLOR, Canvas, zigzag

SUBSTEPS = 64               # production RK4 substeps per tick (I0 halving: 128, 256)
BISECTION = 60              # event-time bisection iterations (substep / 2^60)
MAX_EVENTS_PER_SUBSTEP = 64
SAFETY = 2.                    # RK4 trusted only if every moving friction body has |v| > SAFETY h max|dv/dt|
REFINE_DEPTH = 24              # friction near pass: halve a substep at most this often (64 * 2^24 per tick)
EVENT_REFINE_DEPTH = 12     # a substep that cannot be certified contact-free is halved this often (1/64 -> 3.8e-6 tick)
TURN_LIMIT = .25            # a force direction (spring axis) may move by at most this fraction of its length in one RK4 step
CERT_MARGIN = 1e-9          # px: the no-contact certificate must clear contact by this much
PEN_TOL = 1e-9              # px: a start gap in [-PEN_TOL, 0] is a contact; below it the state is invalid (error)
BOX = 256.                  # walls at the canvas edges (disc centres stay within [r, 256 - r])


class DiscSystem(LawModel):
    """Shared integrator for planar disc systems. Subclasses: accel(), geometry(), initial(), draw()."""
    RADIUS = 10.
    NMAX = 4
    I1A_READOUT = "ctx32"       # M1, M2: coefficients are read from the registered 32-tick context (spec v1.2, 2026-12-16)
    COLLIDE = False             # elastic disc-disc impulses
    FRICTION = False            # Coulomb friction with stick / slip (stop events)

    # —— state layout ——
    @staticmethod
    def unpack(y, n):
        return y[:2*n].reshape(n, 2), y[2*n:4*n].reshape(n, 2), y[4*n], y[4*n+1]

    @staticmethod
    def pack(x, v, W, D):
        return np.concatenate((x.ravel(), v.ravel(), [W, D]))

    def n_of(self, setup):
        return self.n_bodies(setup.geometry)

    # —— dynamics ——
    def accel(self, x, v, u, setup, violated=False):
        """→ (a [n,2], action power, dissipation rate, terms dict or None)."""
        raise NotImplementedError

    def deriv(self, y, u, setup, violated):
        n = self.n_of(setup)
        x, v, _, _ = self.unpack(y, n)
        a, p_act, p_diss, _ = self.accel(x, v, u, setup, violated)
        return np.concatenate((v.ravel(), a.ravel(), [p_act, p_diss]))

    def rk4(self, y, u, h, setup, violated, stages=False):
        """One RK4 step of length h; with stages=True also the three intermediate stage states (for the friction-stop test)."""
        with np.errstate(invalid="ignore", divide="ignore"):     # a non-finite result is handled by the caller (_finite)
            k1 = self.deriv(y, u, setup, violated); y2 = y+h/2*k1
            k2 = self.deriv(y2, u, setup, violated); y3 = y+h/2*k2
            k3 = self.deriv(y3, u, setup, violated); y4 = y+h*k3
            k4 = self.deriv(y4, u, setup, violated)
            out = y+h*(k1+2*k2+2*k3+k4)/6
        return (out, (y2, y3, y4, out)) if stages else out

    # —— events ——
    def _surfaces(self, y, n):
        """Event functions g > 0 away from contact: walls (body, side) and disc pairs."""
        x, _, _, _ = self.unpack(y, n)
        r = self.RADIUS
        out = {}
        for i in range(n):
            out[("wall", (i, 0))] = x[i, 0]-r
            out[("wall", (i, 1))] = BOX-r-x[i, 0]
            out[("wall", (i, 2))] = x[i, 1]-r
            out[("wall", (i, 3))] = BOX-r-x[i, 1]
        if self.COLLIDE:
            for i in range(n):
                for j in range(i+1, n):
                    out[("collision", (i, j))] = float(np.hypot(*(x[j]-x[i])))-2*r
        return out

    def _friction_risk(self, y0, h, n, setup, u, violated):
        """Friction near v = 0 (spec §3.2 I0 ④). -mu v_hat is singular at v = 0, so RK4 is only trusted on a step in which no
        moving body can reach zero speed: |v| > SAFETY h (bound on |dv/dt|). → (risky bodies, stoppable flags).
        A risky body is stoppable iff |a_ext| < mu_eff: near v = 0, v' = a_ext - mu_eff v_hat, which reaches zero in finite
        time iff |a_ext| < mu_eff; otherwise the velocity swings past the origin (generic in 2-D) and the body keeps moving.
        a_ext is constant within a tick. mu_eff = mu_k minus the V1 dose; V3 (friction along v) never stops a body."""
        if not self.FRICTION:
            return [], None
        mu = self.mu_k(setup).copy()
        viol = self.violation(setup) if violated else None
        bound = mu.copy()
        if viol is not None and viol["op"] == "V3":
            bound = mu*max(1., abs(viol["dose"])); mu[:] = 0.
        elif viol is not None and viol["op"] == "V1":
            bound = mu+abs(viol["dose"]); mu = mu-viol["dose"]
        x, v, _, _ = self.unpack(y0, n)
        speed = np.hypot(*v.T)
        ae = np.hypot(*self.external(x, v, u, setup, violated).T)
        gamma = abs(float(setup.params.get("gamma", 0.)))
        rate = bound+ae+gamma*speed
        risky = [i for i in range(n) if speed[i] > 0. and bound[i] > 0. and speed[i] <= SAFETY*h*rate[i]]
        return risky, (mu > 0.) & (ae < mu)

    def _rates(self, y, n):
        """d g / dt of every event surface at state y (walls: normal velocity; disc pairs: rate of the centre distance)."""
        x, v, _, _ = self.unpack(y, n)
        out = {}
        for i in range(n):
            out[("wall", (i, 0))] = v[i, 0]
            out[("wall", (i, 1))] = -v[i, 0]
            out[("wall", (i, 2))] = v[i, 1]
            out[("wall", (i, 3))] = -v[i, 1]
        if self.COLLIDE:
            for i in range(n):
                for j in range(i+1, n):
                    d = x[j]-x[i]
                    out[("collision", (i, j))] = float(d@(v[j]-v[i]))/max(float(np.hypot(*d)), 1e-300)
        return out

    def accel_bound(self, x, v, u, setup, violated, h):
        """→ [n] upper bounds of |a_i| valid on the whole step of length h from (x, v), as long as no event map acts
        (subclasses: derived from the force law, with the speeds bounded by |v| + A h)."""
        raise NotImplementedError

    def _uncertified(self, y, h, n, u, setup, violated, start, rate):
        """Surfaces that cannot be proven contact-free on a step of length h from y → [(key, offset, A)].
        Certificate: between events g'' >= -A with A = the sum of accel_bound over the bodies of the surface (the curvature
        term of a pair only raises g), so g(tau) - offset >= f(tau) = (g0 - offset) + rate tau - A tau²/2, a concave bound.
        f(0) >= 0 and f concave, so f(h) > CERT_MARGIN proves g > offset on (0, h].
        offset = min(g0, 0): a start in contact within round-off is measured from its own level."""
        x, v, _, _ = self.unpack(y, n)
        A = self.accel_bound(x, v, u, setup, violated, h)
        out = []
        for key, g0 in start.items():
            off = min(g0, 0.)
            bodies = key[1][:1] if key[0] == "wall" else key[1]
            f_end = (g0-off)+rate[key]*h-.5*float(sum(A[i] for i in bodies))*h*h
            if not f_end > CERT_MARGIN:        # a contact start that is not separating has f_end <= 0 and stays open
                out.append((key, off, float(sum(A[i] for i in bodies))))
        return out

    def _crossed(self, key, state, n, off=0.):
        """Is the surface reached (gap minus the start offset <= 0) at this RK4 state?"""
        return self._surfaces(state, n)[key]-off <= 0.

    def _apply(self, key, y, n, setup, u):
        """Event map at contact. → (new state, normal approach speed (for the non-degenerate test))."""
        x, v, W, D = self.unpack(y, n)
        x = x.copy(); v = v.copy()
        kind, bodies = key
        if kind == "wall":
            i, side = bodies
            axis = 0 if side < 2 else 1
            speed = abs(v[i, axis])
            v[i, axis] = -v[i, axis]
            kind = "wall"
        elif kind == "collision":
            i, j = bodies
            m = self.masses(setup)
            nrm = (x[j]-x[i])/np.hypot(*(x[j]-x[i]))
            approach = float((v[i]-v[j])@nrm)
            mu = m[i]*m[j]/(m[i]+m[j])
            J = 2.*mu*approach
            v[i] = v[i]-J/m[i]*nrm; v[j] = v[j]+J/m[j]*nrm
            speed = approach
            kind = "collision"
        else:                                     # friction stop: v = 0; the static test then decides stick or reverse
            i = bodies[0]
            speed = float(np.hypot(*v[i]))
            D = D+.5*self.masses(setup)[i]*speed**2      # the residual kinetic energy removed by the stop map is dissipated
            v[i] = 0.
            a_ext = self.external(x, v, u, setup)
            kind = "stick" if math.hypot(*a_ext[i]) <= self.mu_s(setup)[i] else "reverse"
        return self.pack(x, v, W, D), speed, kind

    def step_resolved(self, x, v, A, h, setup):
        """Can RK4 resolve the force directions on a step of length h from (x, v)? A = accel_bound. Systems whose force
        direction depends on a relative position (springs) override this; the default has nothing to check."""
        return True

    def _finite(self, state, what):
        if not np.isfinite(state).all():
            raise RuntimeError(f"{self.name}: non-finite RK4 state ({what}); a singular force direction is outside the model")
        return state

    def _closest(self, key, y, n, h):
        """Time in [0, h] at which the straight-line motion from y (start velocities) brings the surface closest."""
        x, v, _, _ = self.unpack(y, n)
        if key[0] == "wall":
            return h
        i, j = key[1]
        r, w = x[j]-x[i], v[j]-v[i]
        ww = float(w@w)
        return h if ww == 0. else min(max(-float(r@w)/ww, 0.), h)

    def _count(self, budget):
        budget[0] += 1
        if budget[0] > MAX_EVENTS_PER_SUBSTEP:
            raise RuntimeError(f"{self.name}: more than {MAX_EVENTS_PER_SUBSTEP} events in one substep "
                               "(a resting contact or a bounce cascade is outside the model)")

    def substep(self, y, u, h, setup, violated, t0, events, depth=0, edepth=0, budget=None):
        """Advance one substep of length h from absolute time t0 (ticks), handling every event inside.

        Walls and disc pairs. (1) A surface in contact at the step start (gap within round-off of 0) and approaching gets
        its event map now. (2) Every other surface must be certified contact-free for the step (_uncertified: a bound from
        the force law, no interpolation). (3) If one cannot, the step is halved, up to EVENT_REFINE_DEPTH; RK4 then runs
        on the halves, so the neighbourhood of an event is also integrated more finely. (4) At that resolution
        (h / 4096) an uncertified surface is probed at the RK4 end state and, for a disc pair, at the closest approach of
        the straight-line motion (a pair can graze between two clear end points without any force); where the gap is
        <= 0 the contact is located by bisection on RK4 partial steps. What such a probe can still miss is bounded:
        a wall gap has |g''| <= A, so it stays within A h² / 8 of its chord; a pair's relative position stays within
        A h² / 2 of the straight line, so its distance is within A h² of the probed minimum (A = the sum of the
        acceleration bounds of the bodies of the surface). The step is accepted only if that bound is <= PEN_TOL.
        (5) An RK4 result that is not finite (a stage with a zero-length spring) is never accepted, and neither is a step
        on which a force direction can turn too far (step_resolved: a spring whose ends can move by more than TURN_LIMIT
        of its length; RK4 stages on the far side of the zero length give finite but wrong results): the step is halved.
        Outside the model, raised as RuntimeError: a start deeper than PEN_TOL inside a surface; a contact that does not
        separate (resting contact); more than MAX_EVENTS_PER_SUBSTEP events in one top-level substep; an unresolved
        dip bound above PEN_TOL, a non-finite state or an unresolved force direction at the finest step.

        Friction near v = 0 (_friction_risk): the remaining step is halved recursively, at most REFINE_DEPTH times
        (h_min = 2^-24 / SUBSTEPS tick), so RK4 never steps through the singular -mu v_hat; a stoppable body still at risk
        at h_min is stopped (v = 0, its kinetic energy booked as dissipation) at that step."""
        n = self.n_of(setup)
        budget = [0] if budget is None else budget
        remaining, t = h, t0
        while True:
            start, rate = self._surfaces(y, n), self._rates(y, n)
            deep = [k for k, g in start.items() if g < -PEN_TOL]
            if deep:
                raise RuntimeError(f"{self.name}: state penetrates {deep[0]} by {-start[deep[0]]:.3e} px")
            touching = [k for k, g in start.items() if g <= 0.]
            now = [k for k in touching if rate[k] < 0.]
            if now:
                for key in now:
                    if self._rates(y, n)[key] < 0.:           # an earlier map in this list may already have separated it
                        self._count(budget)
                        y, speed, kind = self._apply(key, y, n, setup, u)
                        if events is not None:
                            events.append((t, kind, key[1], speed < .05))
                continue
            trial = self.rk4(y, u, remaining, setup, violated)
            x0, v0, _, _ = self.unpack(y, n)
            if not (np.isfinite(trial).all()
                    and self.step_resolved(x0, v0, self.accel_bound(x0, v0, u, setup, violated, remaining), remaining, setup)):
                if edepth < EVENT_REFINE_DEPTH:
                    half = .5*remaining
                    y = self.substep(y, u, half, setup, violated, t, events, depth, edepth+1, budget)
                    return self.substep(y, u, remaining-half, setup, violated, t+half, events, depth, edepth+1, budget)
                self._finite(trial, "at the finest step")
                raise RuntimeError(f"{self.name}: a force direction turns too fast to be resolved at the finest step "
                                   "(a spring much shorter than its motion per step is outside the model)")
            risky, stoppable = self._friction_risk(y, remaining, n, setup, u, violated)
            if risky:
                if depth < REFINE_DEPTH:
                    half = .5*remaining
                    y = self.substep(y, u, half, setup, violated, t, events, depth+1, edepth, budget)
                    return self.substep(y, u, remaining-half, setup, violated, t+half, events, depth+1, edepth, budget)
                stops = [i for i in risky if stoppable[i]]
                if stops:          # speed <= SAFETY h_min (...) ~ 1e-8 px/tick: the body stops at the start of this step
                    for i in stops:
                        self._count(budget)
                        y, speed, kind = self._apply(("stop", (i,)), y, n, setup, u)
                        if events is not None:
                            events.append((t, kind, (i,), False))
                    continue       # same remaining interval, from the stopped state
            open_ = self._uncertified(y, remaining, n, u, setup, violated, start, rate)
            if not open_:
                return trial
            if edepth < EVENT_REFINE_DEPTH:
                half = .5*remaining
                y = self.substep(y, u, half, setup, violated, t, events, depth, edepth+1, budget)
                return self.substep(y, u, remaining-half, setup, violated, t+half, events, depth, edepth+1, budget)
            end = self._surfaces(trial, n)
            crossed = []
            for key, off, A in open_:
                if end[key]-off <= 0.:
                    crossed.append((key, off, remaining))
                    continue
                tau = self._closest(key, y, n, remaining)
                if 0. < tau < remaining and self._crossed(key, self._finite(self.rk4(y, u, tau, setup, violated), "probe"), n, off):
                    crossed.append((key, off, tau))
                    continue
                slack = A*remaining*remaining*(.125 if key[0] == "wall" else 1.)
                if not slack <= PEN_TOL:
                    raise RuntimeError(f"{self.name}: {key} cannot be resolved at the finest step "
                                       f"(possible dip {slack:.1e} px > {PEN_TOL:.0e})")
            if not crossed:
                return trial
            best_tau, best = None, []
            for key, off, hi in crossed:
                if not (start[key] > 0. or rate[key] > 0.):
                    raise RuntimeError(f"{self.name}: {key} resting contact (in contact and not separating) is not modelled")
                lo = 0.
                for _ in range(BISECTION):
                    mid = .5*(lo+hi)
                    if mid == lo or mid == hi:
                        break
                    if self._crossed(key, self._finite(self.rk4(y, u, mid, setup, violated), "bisection"), n, off):
                        hi = mid
                    else:
                        lo = mid
                if best_tau is None or lo < best_tau-1e-15:
                    best_tau, best = lo, [key]
                elif abs(lo-best_tau) <= 1e-15:
                    best.append(key)
            y = self._finite(self.rk4(y, u, best_tau, setup, violated), "event state") if best_tau > 0 else y
            for key in best:
                self._count(budget)
                y, speed, kind = self._apply(key, y, n, setup, u)
                if events is not None:
                    events.append((t+best_tau, kind, key[1], speed < .05))
            remaining -= best_tau; t += best_tau
            if remaining <= 0.:
                return y

    def tick(self, state, u, setup, substeps=None, record=None, tick_index=0):
        n_sub = SUBSTEPS if substeps is None else substeps
        if type(n_sub) is not int or n_sub < 1:
            raise ValueError("substeps must be a positive int")
        u = np.asarray(u, dtype=np.float64)
        violated = self.violation_active(setup, tick_index)
        h = 1./n_sub
        y = np.asarray(state, dtype=np.float64).copy()
        events = None if record is None else record.setdefault("events", [])
        for k in range(n_sub):
            if self.FRICTION and events is not None:
                self._note_slips(y, u, setup, tick_index+k*h, events)
            y = self.substep(y, u, h, setup, violated, tick_index+k*h, events)
        return y

    def _note_slips(self, y, u, setup, t, events):
        """Record stuck bodies that start to slip at the start of this substep (event label for I2 / Q-evt)."""
        n = self.n_of(setup)
        x, v, _, _ = self.unpack(y, n)
        a_ext = self.external(x, v, u, setup)
        mu_s = self.mu_s(setup)
        for i in range(n):
            if not v[i].any() and np.hypot(*a_ext[i]) > mu_s[i]:
                if not events or events[-1][:3] != (t, "slip", (i,)):
                    events.append((t, "slip", (i,), False))

    # —— violation operators (Q-voe, I5): active from t_v on, defined relative to the declared reference dynamics ——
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

    # —— truth ——
    def masses(self, setup):
        n = self.n_of(setup)
        return np.array([setup.params[f"m{i}"] for i in range(n)])

    def readout_target(self, states, setup):
        """Positions in pixels in the appearance order (body index order; colours are distinct): [F, n, 2]."""
        n = self.n_of(setup)
        return np.asarray(states)[:, :2*n].reshape(len(states), n, 2)

    def observable_state(self, states, setup):
        """I1a-obs input: positions only (velocities come from frame differences, spec §3.8 "速度读法")."""
        return self.readout_target(states, setup)

    def hidden(self, states, setup=None):
        """Fixed-width hidden state for the dataset cache: [F, 4 * NMAX] = positions then velocities per slot, NaN-padded.
        The body count is read from the state width (4 n + 2) when no setup is given."""
        states = np.asarray(states)
        n = self.n_of(setup) if setup is not None else (states.shape[-1]-2)//4
        if states.shape[-1] != 4*n+2:
            raise ValueError("state width does not match the body count")
        out = np.full((len(states), 4*self.NMAX), np.nan)
        out[:, :2*n] = states[:, :2*n]
        out[:, 2*self.NMAX:2*self.NMAX+2*n] = states[:, 2*n:4*n]
        return out

    def kinetic(self, states, setup):
        n = self.n_of(setup); m = self.masses(setup)
        v = np.asarray(states)[:, 2*n:4*n].reshape(len(states), n, 2)
        return .5*np.einsum("i,fi->f", m, (v**2).sum(-1))

    def momentum(self, states, setup):
        n = self.n_of(setup); m = self.masses(setup)
        v = np.asarray(states)[:, 2*n:4*n].reshape(len(states), n, 2)
        return np.einsum("i,fid->fd", m, v)

    def angular_momentum(self, states, setup, origin=(128., 128.)):
        n = self.n_of(setup); m = self.masses(setup)
        s = np.asarray(states)
        x = s[:, :2*n].reshape(len(s), n, 2)-np.asarray(origin); v = s[:, 2*n:4*n].reshape(len(s), n, 2)
        return np.einsum("i,fi->f", m, x[..., 0]*v[..., 1]-x[..., 1]*v[..., 0])

    def truth(self, setup: Setup, u) -> dict:
        """Ground truth beyond the frames (spec §3.6): states (tick -1..H), per-term forces at every frame, energies, momentum,
        angular momentum, action work, dissipation, events, coefficients and meta."""
        u = core.check_actions(u)
        rec = {}
        states = self.trajectory(setup, u, record=rec)
        ticks = np.arange(self.first_tick(), len(u)+1)
        n = self.n_of(setup)
        terms = []
        for f, t in enumerate(ticks):
            ut = np.zeros(2) if t < 0 or t >= len(u) else u[t]
            x, v, _, _ = self.unpack(states[f], n)
            terms.append({k: np.asarray(val).tolist()
                          for k, val in self.accel(x, v, ut, setup, self.violation_active(setup, int(t)))[3].items()})
        E = self.energy(states, setup)
        return {"ticks": ticks, "u": u, "states": states, "terms": terms, "kinetic": self.kinetic(states, setup), "energy": E,
                "work": states[:, 4*n], "dissipation": states[:, 4*n+1], "momentum": self.momentum(states, setup),
                "angular_momentum": self.angular_momentum(states, setup), "events": rec.get("events", []),
                "params": dict(setup.params), "meta": dict(setup.meta), "E_scale": self.energy_scale(states[0], setup)}

    def energy(self, states, setup):
        return self.kinetic(states, setup)

    def energy_scale(self, state, setup):
        """Declared energy scale (spec §3.2): initial kinetic energy + |potential terms| + sum_i m_i (1 px/tick)^2. The last term
        is the declared reference kinetic energy at 1 px/tick, so the scale never approaches zero for slow initial states."""
        return float(self.kinetic(state[None], setup)[0]+self.potential(state[None], setup)[0]+self.masses(setup).sum())

    def potential(self, states, setup):
        return np.zeros(len(states))

    # —— rendering ——
    def draw(self, states, setup: Setup, resolution: int = 256, background: str = "grid") -> np.ndarray:
        states = np.asarray(states, dtype=np.float64)
        n = self.n_of(setup)
        canvas = Canvas(len(states), resolution, background)
        colors = setup.appearance["colors"]
        for f, s in enumerate(states):
            x = s[:2*n].reshape(n, 2)
            self.draw_links(canvas, f, x, setup)
            for i in range(n):
                canvas.disc(f, x[i], self.RADIUS, colors[i])
            canvas.ring(f, x[0], self.RADIUS-3.5, 1.1, MARKER_COLOR)     # the driven body's fixed marker (never encodes a coefficient)
        return canvas.finish()

    def draw_links(self, canvas, f, x, setup):
        pass


# ———————————————————————————— M1 oscillator_net ————————————————————————————
K_A = 2*(2*math.pi/24)**2       # ≈ 0.137: stiffness unit, normal-mode periods 4.2–17.8 ticks (spec §4.1 M1)
TOPOLOGIES = {
    "dumbbell": ((0, 1),),
    "triangle": ((0, 1), (1, 2), (0, 2)),
    "quad": ((0, 1), (1, 2), (0, 2), (2, 3), (3, 0)),        # four-gon with one diagonal (extrapolation topology)
    "pentagon": ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0)),    # five-ring (extrapolation topology)
}


class OscillatorNet(DiscSystem):
    """m_i x_i'' = sum_j k_ij (|x_j - x_i| - l_ij) e_ij - c_i x_i' + delta_{i0} F0 u   (free-floating, visible springs).
    Coefficients per trajectory (DSET1 range freeze, spec §3.2 I1b fix): m_i per body (log U[0.5, 2], extrap [2, 3]); one
    stiffness k shared by every spring (log U[k_a/2, 4 k_a], extrap [4 k_a, 5 k_a]); one damping rate gamma = c_i / m_i shared
    by every body (35 % exactly 0, else U[0, 0.4] / tick). Per-spring / per-body k and gamma failed I1b: changing one of them
    moves one body or one spring, and the body-normalised RMS dilutes it below 2.2 f. Rest lengths l_e in [36, 60] px are
    geometry (stream 0); initial offsets <= 16 px.
    Identifiable: free oscillation fixes only M^-1 K; the known force on body 0 fixes m0 and with it everything, so mass claims
    are judged only on windows whose context contains a non-zero action."""
    name = "oscillator_net"
    encoding = "pair"
    RADIUS = 9.
    NMAX = 5
    F0 = 2.
    DISPLACEMENT = 16.          # px: initial offset of each body from its template position (uniform in a disc)
    SHAPES = ("quad", "pentagon")
    COEFS = {**{f"m{i}": Coef(.5, 2., 2., 3., term="inertia", unit="mass") for i in range(5)},
             "k": Coef(K_A/2, 4*K_A, 4*K_A, 5*K_A, term="spring", unit="mass/tick^2"),
             "gamma": Coef(0., .4, log=False, p_zero=.35, term="damping", unit="1/tick")}
    COMBOS = ((("m0", "hi"), ("k", "hi")), (("k", "lo"), ("gamma", "hi")))
    COORDS = {"log_m0": "ln m0 (absolute via the known force F0 u on body 0; needs a non-zero action in the context)",
              "log_m1": "ln m1", "log_k": "ln k (shared by every spring)", "gamma": "c_i / m_i (shared by every body)"}
    OBSERVABLE = ("disc positions", "spring polylines (lengths)")
    HIDDEN_DOF = ()
    VIOLATIONS = {"V1": "negative damping injects energy: gamma_i -> -dose for every body",
                  "V2": "action-reaction broken: the spring force on the second end is scaled by (1 + dose)",
                  "V3": "m0 jumps to m0 * (1 + dose) at t_v, frames unchanged"}
    ACTION_MANIFEST = {"quantity": "force on body 0", "gain": F0, "unit": "mass*px/tick^2", "zero_action": "no external force"}
    SYMMETRY_MANIFEST = {
        "rotation": {"status": "exact away from walls", "action": "u rotates with the scene"},
        "mirror": {"status": "exact away from walls", "action": "u mirrors with the scene"},
        "translation": {"status": "exact away from walls", "action": "unchanged"},
        "galilean": {"status": "exact away from walls (moving frame)", "action": "unchanged"},
        "time_reversal": {"status": "exact only for gamma = 0, u = 0", "action": "u -> u (zero)"}}
    WRONG_LAWS = {"massless": "ignore the mass: a = F0 u on body 0", "uncoupled": "k_ij = 0", "undamped": "c_i = 0"}
    LAWS = ("L1", "L2", "L3", "L4", "L5", "L8", "L10", "L11")

    def n_bodies(self, geometry):
        return len(geometry["rest"])

    def geometry(self, trajectory_id, shape):
        """Stream 0, fixed consumption order (independent of shape and coefficients): topology coin, five side lengths,
        pentagon jitter, rotation, centre, five displacements, spin. → topology, rest positions, edges, rest lengths, initial draw."""
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        coin = g.random()
        L = g.uniform(36., 60., 5)
        jitter = g.uniform(-3., 3., (5, 2))
        theta = g.uniform(0., 2*math.pi)
        center = g.uniform(96., 160., 2)
        rad = self.DISPLACEMENT*np.sqrt(g.random(5)); ang = g.uniform(0., 2*math.pi, 5)
        omega = g.uniform(-.05, .05)
        topo = shape or ("dumbbell" if coin < .5 else "triangle")
        if topo == "dumbbell":
            p = np.array([[-L[0]/2, 0.], [L[0]/2, 0.]])
        elif topo in ("triangle", "quad"):
            a, b, c = L[0], L[1], L[2]                         # |01|, |12|, |02|
            x2 = (a*a+c*c-b*b)/(2*a)
            p = [[0., 0.], [a, 0.], [x2, math.sqrt(c*c-x2*x2)]]
            if topo == "quad":                                 # body 3 on the far side of the 0–2 diagonal
                d, e = L[3], L[4]                              # |23|, |30|
                diag = np.array(p[2]); dl = c; ex = diag/dl; ey = np.array([-ex[1], ex[0]])
                s = (e*e-d*d+dl*dl)/(2*dl); hgt = math.sqrt(max(e*e-s*s, 0.))
                p.append(list(s*ex+hgt*ey))
            p = np.array(p)
        else:
            R = L[0]/(2*math.sin(math.pi/5))
            p = np.array([[R*math.cos(2*math.pi*k/5), R*math.sin(2*math.pi*k/5)] for k in range(5)])+jitter
        p = p-p.mean(0)                                         # geometric centroid (not the centre of mass: no mass leak)
        rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        rest = p@rot.T+center
        edges = TOPOLOGIES[topo]
        lengths = np.array([np.hypot(*(rest[j]-rest[i])) for i, j in edges])
        n = len(rest)
        disp = np.stack((rad*np.cos(ang), rad*np.sin(ang)), -1)[:n]
        rel = rest-rest.mean(0)
        v0 = omega*np.stack((-rel[:, 1], rel[:, 0]), -1)       # rigid spin about the geometric centroid
        return {"topology": topo, "rest": rest, "edges": edges, "lengths": lengths, "x0": rest+disp, "v0": v0}

    def initial(self, setup):
        geo = setup.geometry
        return self.pack(geo["x0"], geo["v0"], 0., 0.)

    def external(self, x, v, u, setup):
        n = len(x); m = self.masses(setup)
        a = np.zeros((n, 2)); a[0] = self.F0*np.asarray(u)/m[0]
        return a

    def accel(self, x, v, u, setup, violated=False):
        p = setup.params; n = len(x)
        m = self.masses(setup).copy()
        gamma = np.full(n, p["gamma"])
        viol = self.violation(setup) if violated else None
        if viol is not None and viol["op"] == "V1":
            gamma = np.full(n, -viol["dose"])
        if viol is not None and viol["op"] == "V3":
            m[0] = m[0]*(1.+viol["dose"])
        alpha = 1.+viol["dose"] if viol is not None and viol["op"] == "V2" else 1.
        F = np.zeros((n, 2)); springs = {}
        for e, (i, j) in enumerate(setup.geometry["edges"]):
            d = x[j]-x[i]; L = math.hypot(d[0], d[1])
            f = p["k"]*(L-setup.geometry["lengths"][e])*d/L
            F[i] += f; F[j] -= alpha*f
            springs[f"spring_{i}{j}"] = f
        drag = -(gamma*m)[:, None]*v
        act = np.zeros((n, 2)); act[0] = self.F0*np.asarray(u)
        a = (F+drag+act)/m[:, None]
        p_act = float(act[0]@v[0])
        p_diss = float(np.sum(gamma*m*(v**2).sum(-1)))
        return a, p_act, p_diss, {**springs, **{f"drag_{i}": drag[i] for i in range(n)}, "action_0": act[0]}

    def accel_bound(self, x, v, u, setup, violated, h):
        """|a_i| <= sum over its springs of k' (| |d0| - L | + 2 V h) / m_i + |gamma'| V + F0 |u| / m_0, with every speed
        below V = max|v0| + A h on the step (a distance changes by at most 2 V h). Solving the linear inequality for the
        common bound A: A = (P + Q max|v0|) / (1 - Q h). k', gamma', m as under the active violation operator."""
        p = setup.params; n = len(x)
        m = self.masses(setup).copy()
        gamma = abs(p["gamma"]); kk = p["k"]
        viol = self.violation(setup) if violated else None
        if viol is not None and viol["op"] == "V1":
            gamma = abs(viol["dose"])
        if viol is not None and viol["op"] == "V3":
            m[0] = m[0]*(1.+viol["dose"])
        if viol is not None and viol["op"] == "V2":
            kk = kk*max(1., abs(1.+viol["dose"]))
        P = np.zeros(n); Q = np.full(n, gamma)
        for e, (i, j) in enumerate(setup.geometry["edges"]):
            stretch = abs(math.hypot(*(x[j]-x[i]))-setup.geometry["lengths"][e])
            for b in (i, j):
                P[b] += kk*stretch/m[b]; Q[b] += 2.*kk*h/m[b]
        P[0] += self.F0*math.hypot(*np.asarray(u, dtype=np.float64))/m[0]
        q = float(Q.max())
        if q*h >= .5:
            return np.full(n, np.inf)
        return np.full(n, (float(P.max())+q*float(np.hypot(*v.T).max()))/(1.-q*h))

    def step_resolved(self, x, v, A, h, setup):
        """Every spring: the relative displacement of its ends on the step, at most |w| h + (A_i + A_j) h² / 2, stays below
        TURN_LIMIT of its length, so the spring axis turns by less than asin(TURN_LIMIT) and no RK4 stage crosses zero length."""
        for i, j in setup.geometry["edges"]:
            move = math.hypot(*(v[j]-v[i]))*h+.5*(A[i]+A[j])*h*h
            if not move <= TURN_LIMIT*math.hypot(*(x[j]-x[i])):
                return False
        return True

    def potential(self, states, setup):
        n = self.n_of(setup); s = np.asarray(states)
        x = s[:, :2*n].reshape(len(s), n, 2)
        out = np.zeros(len(s))
        for e, (i, j) in enumerate(setup.geometry["edges"]):
            L = np.hypot(*(x[:, j]-x[:, i]).T)
            out += .5*setup.params["k"]*(L-setup.geometry["lengths"][e])**2
        return out

    def energy(self, states, setup):
        return self.kinetic(states, setup)+self.potential(states, setup)

    def draw_links(self, canvas, f, x, setup):
        for i, j in setup.geometry["edges"]:
            canvas.polyline(f, zigzag(x[i], x[j], self.RADIUS), 1., SPRING_COLOR)

    def coordinates(self, setup) -> dict:
        p = setup.params
        return {"log_m0": math.log(p["m0"]), "log_m1": math.log(p["m1"]), "log_k": math.log(p["k"]), "gamma": p["gamma"]}

    def scene_ids_of(self, geometry, params) -> dict:
        """M1 scenes are the spring topologies (dumbbell, triangle; held out: quad, pentagon), all visible (spec §16.2)."""
        sid = f"{self.name}/{geometry['topology']}"
        return {"generator_scene_id": sid, "identifiable_mechanism_id": sid}

    def applicability(self, truth, t0, T) -> dict:
        """Per-law applicability of the window [t0, t0+T] (spec §3.6 item 7). Walls break L3/L4/L10; L1/L4/L8/L10 need u = 0;
        L2 needs a non-zero action; L5 (energy conservation proper) needs gamma = 0 for all bodies."""
        u = truth["u"][t0:t0+T]
        walls = any(t0 <= e[0] < t0+T and e[1] == "wall" for e in truth["events"])
        free = not np.any(u)
        undamped = truth["params"]["gamma"] == 0.
        return {"L1": free and not walls, "L2": bool(np.any(u)) and not walls, "L3": not walls, "L4": free and not walls,
                "L5": undamped and not walls, "L8": free and not walls, "L10": free and not walls, "L11": not walls}


# ———————————————————————————— M2 forced_bodies ————————————————————————————
MODES_M2 = ("push0", "uniform", "gravity")


class ForcedBodies(DiscSystem):
    """m_i x_i'' = F_i^act - b_i x_i' - mu_k,i g_f m_i v_hat_i (kinetic friction); at rest and |F_i| <= mu_s,i g_f m_i: stuck.
    The way the action acts is a hidden category: push0 (F0 u on body 0), uniform (F0 u on every body: a ∝ 1/m),
    gravity (m_i g0 u: equal accelerations, the equivalence principle; masses are then physically unidentifiable).
    Coefficients (DSET1 range freeze, spec §3.2 I1b fix): m_i per body (log U[0.5, 2], extrap [2, 3]); one drag rate gamma = b_i/m_i
    (30 % zero, else U[0, 0.4] / tick), one kinetic friction mu = mu_k g_f (40 % zero, else U[0, 0.6] px/tick^2, extrap
    [0.6, 0.8]) and one mu_s / mu_k in U[1, 1.5], all three shared by every body (one surface; per-body values failed I1b).
    F0 = 1.75, initial speeds U[0, 4]. Elastic walls and elastic disc-disc collisions (rare; flagged, excluded from L2)."""
    name = "forced_bodies"
    encoding = "pair"
    RADIUS = 10.
    NMAX = 4
    COLLIDE = True
    FRICTION = True
    F0 = 1.75
    SPEED_MAX = 4.              # px/tick: initial speeds U[0, SPEED_MAX], random directions
    G0 = 1.5
    SHAPES = ("n4",)
    COEFS = {**{f"m{i}": Coef(.5, 2., 2., 3., term="inertia", unit="mass") for i in range(4)},
             "gamma": Coef(0., .4, log=False, p_zero=.3, term="linear drag", unit="1/tick"),
             "mu": Coef(0., .6, .6, .8, log=False, p_zero=.4, term="kinetic friction", unit="px/tick^2"),
             "ratio": Coef(1., 1.5, log=False, term="static friction", unit="mu_s/mu_k"),
             "mode": Choice(MODES_M2, term="action coupling")}
    COMBOS = ((("m0", "hi"), ("mu", "hi")), (("gamma", "hi"), ("mu", "lo")))
    COORDS = {"log_m0": "ln m0 (identifiable under push0 / uniform; NaN under gravity, where it is physically unidentifiable)",
              "log_m1": "ln m1 (uniform mode only; NaN otherwise)", "gamma": "b_i / m_i (shared)",
              "mu": "mu_k g_f (shared)"}
    OBSERVABLE = ("disc positions",)
    HIDDEN_DOF = ()
    VIOLATIONS = {"V1": "self-acceleration along the velocity: + dose * v_hat with no force",
                  "V2": "uniform mode: acceleration independent of mass (F0 u instead of F0 u / m)",
                  "V3": "kinetic friction along the velocity instead of against it (dose scales its size)"}
    ACTION_MANIFEST = {"quantity": "force (push0: body 0; uniform: every body) or uniform acceleration (gravity)",
                       "gain": {"F0": F0, "g0": G0}, "unit": "mass*px/tick^2 (F0), px/tick^2 (g0)",
                       "zero_action": "no external force, friction and drag still act"}
    SYMMETRY_MANIFEST = {
        "rotation": {"status": "exact away from walls", "action": "u rotates with the scene"},
        "mirror": {"status": "exact away from walls", "action": "u mirrors with the scene"},
        "galilean": {"status": "exact only for frictionless, undamped bodies away from walls", "action": "unchanged"},
        "time_reversal": {"status": "broken (friction, drag) except the frictionless undamped subset", "action": "-"}}
    WRONG_LAWS = {"aristotelian": "v ∝ F (velocity proportional to force)", "massless": "a = F0 u ignoring m",
                  "frictionless": "mu = 0"}
    LAWS = ("L1", "L2", "L13", "friction", "impulse", "superposition")

    def n_bodies(self, geometry):
        return geometry["n"]

    def geometry(self, trajectory_id, shape):
        """Stream 0: count coin, then positions of all 4 slots by rejection (min separation 60 px, 40 px from walls),
        speeds U[0, 2] px/tick and directions. Fixed slot order, so ids pair across shape knobs; independent of coefficients."""
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        coin = g.random()
        while True:
            pos = g.uniform(40., BOX-40., (4, 2))
            d = np.hypot(*(pos[:, None]-pos[None]).transpose(2, 0, 1))+np.eye(4)*1e9
            if d.min() >= 60.:
                break
        speed = g.uniform(0., self.SPEED_MAX, 4); ang = g.uniform(0., 2*math.pi, 4)
        n = 4 if shape == "n4" else 1+min(int(3*coin), 2)
        vel = np.stack((speed*np.cos(ang), speed*np.sin(ang)), -1)
        return {"n": n, "x0": pos[:n], "v0": vel[:n]}

    def initial(self, setup):
        return self.pack(setup.geometry["x0"], setup.geometry["v0"], 0., 0.)

    def mu_k(self, setup):
        return np.full(self.n_of(setup), setup.params["mu"])

    def mu_s(self, setup):
        return np.full(self.n_of(setup), setup.params["mu"]*setup.params["ratio"])

    def external(self, x, v, u, setup, violated=False):
        """Acceleration from the action, [n, 2]."""
        n = len(x); m = self.masses(setup); u = np.asarray(u, dtype=np.float64)
        mode = setup.params["mode"]
        a = np.zeros((n, 2))
        if mode == "push0":
            a[0] = self.F0*u/m[0]
        elif mode == "uniform":
            viol = self.violation(setup) if violated else None
            scale = np.ones(n) if viol is not None and viol["op"] == "V2" else m      # V2: acceleration independent of mass
            a[:] = self.F0*u[None, :]/scale[:, None]
        else:
            a[:] = self.G0*u
        return a

    def accel_bound(self, x, v, u, setup, violated, h):
        """|a_i| <= |a_ext,i| + gamma V_i + friction_i + |V1 dose|, with V_i <= |v0_i| + A_i h; a_ext is constant on the
        step; friction <= mu_k (times max(1, |dose|) under V3; static friction only cancels a_ext)."""
        n = len(x)
        gamma = abs(setup.params["gamma"])
        fr = self.mu_k(setup).copy()
        viol = self.violation(setup) if violated else None
        extra = 0.
        if viol is not None and viol["op"] == "V3":
            fr = fr*max(1., abs(viol["dose"]))
        if viol is not None and viol["op"] == "V1":
            extra = abs(viol["dose"])
        a_ext = np.hypot(*self.external(x, v, u, setup, violated).T)
        if gamma*h >= .5:
            return np.full(n, np.inf)
        return (a_ext+gamma*np.hypot(*v.T)+fr+extra)/(1.-gamma*h)

    def accel(self, x, v, u, setup, violated=False):
        n = len(x); m = self.masses(setup)
        gamma = np.full(n, setup.params["gamma"])
        mu_k, mu_s = self.mu_k(setup), self.mu_s(setup)
        a_ext = self.external(x, v, u, setup, violated)
        viol = self.violation(setup) if violated else None
        a = np.zeros((n, 2)); fric = np.zeros((n, 2)); drag = -gamma[:, None]*v
        p_diss = 0.
        for i in range(n):
            s = math.hypot(v[i, 0], v[i, 1])
            if s == 0.:
                ae = math.hypot(a_ext[i, 0], a_ext[i, 1])
                if ae <= mu_s[i]:
                    fric[i] = -a_ext[i]                       # static friction balances (no work)
                else:
                    fric[i] = -mu_k[i]*a_ext[i]/ae             # slip starts along the net applied force
            else:
                sign = -1.
                if viol is not None and viol["op"] == "V3":
                    sign = viol["dose"]
                fric[i] = sign*mu_k[i]*v[i]/s
                p_diss += m[i]*(-sign)*mu_k[i]*s
            a[i] = a_ext[i]+drag[i]+fric[i]
            if viol is not None and viol["op"] == "V1" and s > 0.:
                a[i] = a[i]+viol["dose"]*v[i]/s
        p_diss += float(np.sum(gamma*m*(v**2).sum(-1)))
        p_act = float(np.sum(m[:, None]*a_ext*v))
        terms = {**{f"action_{i}": m[i]*a_ext[i] for i in range(n)}, **{f"drag_{i}": m[i]*drag[i] for i in range(n)},
                 **{f"friction_{i}": m[i]*fric[i] for i in range(n)}}
        return a, p_act, p_diss, terms

    def scene_ids_of(self, geometry, params) -> dict:
        """M2 scenes are the action couplings push0 / uniform / gravity (spec §16.1 rule 4, §16.2): hidden identity. With one
        body they are one mechanism class: push0 and uniform coincide exactly, and gravity (a = g0 u, G0 = 1.5) lies inside the
        push range F0 / m0 in [0.875, 3.5] with m0 unknown. With n >= 2 they differ (only body 0 / a ∝ 1/m_i / equal a) —
        provisionally: they count as verified distinct mechanisms only after the P7 identity probe (checklist B7)."""
        mode = params["mode"]
        return {"generator_scene_id": f"{self.name}/{mode}",
                "identifiable_mechanism_id": f"{self.name}/{mode}" if geometry["n"] >= 2 else f"{self.name}/single_body"}

    def coordinates(self, setup) -> dict:
        p = setup.params; mode = p["mode"]; n = self.n_of(setup)
        nan = float("nan")
        return {"log_m0": math.log(p["m0"]) if mode != "gravity" else nan,
                "log_m1": math.log(p["m1"]) if mode == "uniform" and n > 1 else nan,
                "gamma": p["gamma"], "mu": p["mu"]}

    def applicability(self, truth, t0, T) -> dict:
        u = truth["u"][t0:t0+T]
        contacts = any(t0 <= e[0] < t0+T and e[1] in ("wall", "collision") for e in truth["events"])
        p = truth["params"]
        return {"L1": not np.any(u) and p["mu"] == 0. and p["gamma"] == 0. and not contacts,
                "L2": bool(np.any(u)) and not contacts, "L13": p["mode"] == "gravity" and not contacts,
                "friction": p["mu"] > 0. and not contacts, "impulse": not contacts,
                "superposition": p["mu"] == 0. and not contacts}


MODELS = {m.name: m for m in (OscillatorNet(), ForcedBodies())}
assert tuple(MODELS) == core.IMPLEMENTED[:2]          # M3 lives in physlaw.collisions
for _m in MODELS.values():
    core.check_table(_m.COEFS, _m.COMBOS)

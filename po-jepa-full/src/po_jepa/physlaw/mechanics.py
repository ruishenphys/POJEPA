"""Reference law-audit systems of P1 (spec v1.0 §4.1): M1 oscillator_net and M2 forced_bodies.

Both are planar discs integrated with RK4 substeps plus exact event handling: when a substep would cross an event surface
(wall contact, disc contact, a friction stop), the crossing time is located by bisection on partial RK4 steps, the event map is
applied there (mirror reflection, elastic impulse, v = 0 with the static-friction test) and the rest of the substep is integrated.
The state is [x (n,2), v (n,2), W, D] (W = work done by the action, D = dissipated energy), so the energy budget
E(t) - E(0) = W(t) - D(t) is carried exactly and continuation from any tick is bit-identical.

M1 disc-disc contact (dataset revision v1.3 / r10 §5 F1, DiscSystem.CONTACT): gap g_ij = |x_j - x_i| - 2r of every disc pair.
An approaching pair that reaches g = 0 gets an impulse: normal approach speed >= V_CONTACT (0.05 px/tick) elastic (e = 1),
below it plastic (the approach speed is removed, its kinetic energy 1/2 mu v_n^2 booked as dissipation) and the pair enters a
persistent contact: a unilateral constraint g >= 0, lambda >= 0, g lambda = 0, enforced at acceleration level (Gauss's principle,
an LCP over the touching pairs, solved jointly, so the result does not depend on the processing order). A pair is released when
its normal force would turn negative (the LCP then leaves it free and it separates). Impulses of pairs that touch at the same
instant are solved jointly too (impulse-level LCP, Newton restitution per pair; with e = 1 it conserves kinetic energy).
The contact set is a function of the state alone (|g| <= PEN_TOL and |dg/dt| <= ACTIVE_RATE), so continuation stays bit-identical.
After every accepted step the pressed pairs are projected back onto g = 0, dg/dt = 0 (mass-weighted, momentum-conserving);
that correction is not booked into D: it is logged (record["projection"]) and is part of the budget residual the tests bound.

Wall contact (WALLC1, every disc system): a disc pressed into an elastic wall by a steady force bounces ever lower and ever more
often (the bounce heights shrink geometrically, a Zeno sequence: infinitely many impacts in finite time), which stalled the
integrator. A wall impact whose normal approach speed is below V_CONTACT while the disc is pressed into that wall (its free
acceleration, with the forces of any persistent disc contact, has a normal component into the wall) is plastic: the normal
velocity is removed, 1/2 m v_n^2 is booked into D, and the disc enters a persistent wall contact, a unilateral constraint
g >= 0, N >= 0, g N = 0 on its normal coordinate (solved jointly with the disc-pair contacts in the same LCP). Faster impacts, and
slow impacts of a disc that is not pressed into the wall, stay elastic mirror reflections exactly as before (so trajectories
without a slow pressed impact are bit-identical to the pre-WALLC1 integrator). The wall contact set is a function of the state:
|g| <= PEN_TOL and |dg/dt| <= ACTIVE_RATE. The disc slides along the wall; it leaves when the normal force would turn negative.
Friction (M2) is the table's, in the plane: in wall contact the static test and the slip direction use the applied force without
its component into the wall (the wall carries that component); a sliding disc's kinetic friction is along its velocity, which is
tangential. Ticks with a wall contact are recorded (record["wall_contact_ticks"], truth["wall_contact_ticks"]) and break the
wall-free laws in applicability() like a wall impact.

Disc-pair contact with table friction (WALLC2, DISC_CONTACT systems: M2 forced_bodies and the V14-split puck scenes built on it):
M2's disc-disc impacts were elastic only, so a disc pressed into another one (a tilt pressing pucks into a wall, a push into a disc
held by static friction) bounced ever lower and more often, the same Zeno stall. As for walls: an impact whose normal approach
speed is below V_CONTACT while the pair is pressed together (d'' < 0 for the centre distance under the free accelerations, with
the other contacts and friction) is plastic (joint impulse map, loss booked into D) and the pair enters the persistent contact set
of M1 (same state test, release and projection; fix1: in M2 a touching pair whose distance accelerates apart, d'' > RELEASE_ACC,
is left out of the set, so a glancing touch keeps the old elastic path). Faster impacts and slow impacts of a pair that is not pressed stay the elastic
map exactly as before. With disc pairs in contact, the accelerations come from _friction_solve: Gauss's principle with Coulomb
friction at rest (maximal dissipation), a strictly convex problem solved jointly over the pair rows, the wall rows and the static
friction of every resting body (a resting body stays at rest while the friction it needs is at most mu_s; otherwise it slips with
mu_k); for one body without pairs it is accel()'s law, on a wall WALLC1's. Bodies held by static friction are fixed (inverse mass
0) in the end-of-step projection and in round-off impulses (contact-set approaches below ACTIVE_RATE, the friction-stop map), so
the friction, not the held body, takes those corrections. The friction-stop test and the slip labels use the same solve. Ticks
with a persistent pair contact are recorded (record / truth "disc_contact_ticks") and break the contact-free laws in
applicability().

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
V_CONTACT = .05             # px/tick: a disc pair approaching slower than this enters persistent contact (r10 §5 F1)
ACTIVE_RATE = 1e-9          # px/tick: a touching pair (|g| <= PEN_TOL) with |dg/dt| <= this is in the contact set
APPROACH_EPS = 1e-13        # px/tick: a contact-set pair approaching faster than this first gets a plastic impulse (fix1, P2-1)
CONTACT_GATE = 1e-11        # px: a contact-set pair whose gap ends an RK4 step above this separated inside it (fix1, P1-1)
CONTACT_FLAG_GAP = .5       # px: a tick with a pair gap <= this (or a contact force, or an impact) is a contact tick (r10 §5 F1)
MAX_CONTACTS = 10           # at most this many pairs in one contact LCP (5 bodies: all 10 pairs)
MAX_JOINT_ROWS = 20         # WALLC1 fix1: pair + wall rows of one joint LCP (5 bodies: 10 pairs + 2 walls each)
STICK_TOL = 1e-9            # WALLC2: a body at rest whose required friction exceeds mu by less than this fraction is stuck
RELEASE_ACC = 1e-12     # WALLC2 fix1/fix2: M2 contact set keeps a touching pair unless d'' > this (px/tick^2): round-off of
                        # the contact solve (a resting four-disc cluster: <= 7e-14); fix2: 1e-9 -> 1e-12 (Codex fix1 P2)
# WALLC1: wall side -> (axis, outward normal sign); the gap of side s is sign * x[axis] + offset (0: x = r, 1: x = BOX - r, ...)
WALL_AXES = {0: (0, 1.), 1: (0, -1.), 2: (1, 1.), 3: (1, -1.)}


class DiscSystem(LawModel):
    """Shared integrator for planar disc systems. Subclasses: accel(), geometry(), initial(), draw()."""
    RADIUS = 10.
    NMAX = 4
    I1A_READOUT = "ctx32"       # M1, M2: coefficients are read from the registered 32-tick context (spec v1.2, 2026-12-16)
    COLLIDE = False             # elastic disc-disc impulses
    CONTACT = False             # disc pairs: impulses below V_CONTACT become persistent unilateral contacts (M1, r10 §5 F1)
    RESTITUTION = 1.            # CONTACT systems: Newton restitution of impacts at or above V_CONTACT (tests may lower it)
    FRICTION = False            # Coulomb friction with stick / slip (stop events)
    WALL_CONTACT = True         # WALLC1: slow impacts of a disc pressed into a wall end in persistent wall contact
    DISC_CONTACT = False        # WALLC2: elastic-pair systems (M2): slow impacts of a pressed disc pair end in persistent contact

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

    def accel_walls(self, x, v, u, setup, violated, walls):
        """accel() for a disc in wall contact (WALLC1). Default: the force law does not depend on the walls (the wall force is
        added by constrain()); friction systems override it (the wall carries the normal part of the applied force)."""
        return self.accel(x, v, u, setup, violated)

    def deriv(self, y, u, setup, violated, active=(), walls=()):
        """active: disc pairs in persistent contact (CONTACT systems); walls: (body, side) in persistent wall contact (WALLC1);
        their normal forces are added (constrain())."""
        n = self.n_of(setup)
        x, v, _, _ = self.unpack(y, n)
        a, _, p_act, p_diss, _ = self._solve(x, v, u, setup, violated, active, walls)
        return np.concatenate((v.ravel(), a.ravel(), [p_act, p_diss]))

    def _solve(self, x, v, u, setup, violated, active=(), walls=()):
        """Accelerations with the normal forces of the persistent contacts. → (a, lambda [pairs..., walls...], action power,
        dissipation rate, terms). Without disc pairs, or for a system without friction: the force law (accel, or accel_walls in
        wall contact) and constrain() (the pre-WALLC2 operations). Friction systems with disc pairs in contact (WALLC2):
        _friction_solve (static friction and the contact forces are solved together)."""
        if active and self.FRICTION:
            return self._friction_solve(x, v, u, setup, violated, active, walls)[:5]
        a, p_act, p_diss, terms = self.accel(x, v, u, setup, violated) if not walls else \
            self.accel_walls(x, v, u, setup, violated, walls)
        lam = np.zeros(0)
        if active or walls:
            a, lam = self.constrain(x, v, a, setup, violated, active, walls)
        return a, lam, p_act, p_diss, terms

    # —— persistent disc-disc contact with table friction (WALLC2, friction systems: M2) ——
    def _rows(self, x, v, active, walls):
        """Contact rows of the pairs and walls: J [k, n, 2] and the curvature terms kappa [k] (pairs: |w_t|^2 / d; walls: 0)."""
        pairs = list(active)
        Jp, d = self._pair_rows(x, pairs)
        w = np.einsum("cbd,bd->c", Jp, v)
        vv = np.array([float((v[j]-v[i])@(v[j]-v[i])) for i, j in pairs])
        kap = (vv-w*w)/d if pairs else np.zeros(0)
        if walls:
            return np.concatenate((Jp, self._wall_rows(x, walls)[0])), np.concatenate((kap, np.zeros(len(walls))))
        return Jp, kap

    def _friction_solve(self, x, v, u, setup, violated, active, walls, kinetic=()):
        """WALLC2: accelerations of a friction system with persistent disc-pair contacts (and wall contacts), table friction and
        normal forces solved together. Gauss's principle with Coulomb friction at rest (maximal dissipation): a minimises
            Phi(a) = sum_b 1/2 m_b |a_b - a_free,b|^2 + sum_{b at rest} m_b mu_b |a_b|   subject to   J a + kappa >= 0,
        a_free,b = the force law (accel(): action, drag, kinetic friction along v, violation terms) for a moving body and the
        applied acceleration a_ext,b for a body at rest (v_b = 0 exactly). The |a_b| term is static friction: a body at rest
        stays at rest (a_b = 0, friction = what balances it) as long as the force it needs is at most mu_b, otherwise it starts
        to slip along the net force with friction mu_b against it. For one body without contacts this is accel()'s law exactly;
        on a wall it is WALLC1's (the wall carries the normal part). Phi is strictly convex, so a is unique (the forces inside a
        cluster of stuck bodies may not be; the solver returns one valid set). mu_b = mu_s for the stick test; a body that slips
        is solved again with mu_k (repeated until no further body slips: at most n rounds). kinetic: bodies at rest tested with
        mu_k from the start (the friction-stop test of _friction_risk).
        → (a, lambda [pairs..., walls...], action power, dissipation rate, terms (friction of resting bodies replaced by the
        solved one), contact acceleration [n, 2] = (J^T lambda)_b / m_b)."""
        n = len(x)
        m = self.effective_masses(setup, violated)
        a_free, p_act, p_diss, terms = self.accel(x, v, u, setup, violated)
        a_free = np.array(a_free, dtype=np.float64)
        a_ext = self.external(x, v, u, setup, violated)
        rest = [b for b in range(n) if v[b, 0] == 0. and v[b, 1] == 0.]
        a_free[rest] = a_ext[rest]
        J, kap = self._rows(x, v, active, walls)
        mu_s, mu_k = self.mu_s(setup), self.mu_k(setup)
        mu = np.zeros(n)
        mu[rest] = mu_s[rest]
        for b in kinetic:
            mu[b] = mu_k[b]
        while True:
            lam, a = self._friction_lcp(J, kap, a_free, m, mu)
            slip = [b for b in rest if (a[b, 0] != 0. or a[b, 1] != 0.) and mu[b] != mu_k[b]]
            if not slip:
                break
            mu[slip] = mu_k[slip]
        contact = np.einsum("cbd,c->bd", J, lam)/m[:, None]
        terms = dict(terms)
        for b in rest:
            terms[f"friction_{b}"] = m[b]*(a[b]-a_ext[b]-contact[b])
        return a, lam, p_act, p_diss, terms, contact

    @staticmethod
    def _shrink(c, mu):
        """Row-wise soft threshold S(c) = max(|c| - mu, 0) c / |c| (mu = 0: the identity). → (S(c), |c|)."""
        s = np.hypot(c[:, 0], c[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(mu > 0., np.where(s > mu, 1.-mu/s, 0.), 1.)
        return f[:, None]*c, s

    @staticmethod
    def _friction_lcp(J, kap, a_free, m, mu, max_iter=200):
        """Dual of _friction_solve's problem: lambda >= 0 minimises the convex C^1 function
            psi(lambda) = sum_b m_b H_b(c_b) + kappa . lambda,   c_b = a_free,b + (J^T lambda)_b / m_b,   H_b(c) = 1/2 max(|c| - mu_b, 0)^2,
        whose gradient is w = J a + kappa with a_b = S(c_b) (soft threshold), so the optimum is the complementarity point
        lambda >= 0, w >= 0, lambda . w = 0 and a = S(c) is the constrained acceleration. Projected Newton on the rows that are
        not at a lower bound (generalised Hessian J diag(DS_b / m_b) J^T, DS_b = I moving, 0 stuck, (1 - mu/s) I + (mu/s) e e^T
        slipping; Newton step on the range of that Hessian, gradient step 1 / L on its null space (fix1)) with an Armijo
        backtracking line search (round-off allowance: 4 ulp of the terms of psi, fix1); a projected gradient step (step 1 / L,
        L = |J M^-1 J^T|, the Lipschitz constant of grad psi since |DS| <= 1) whenever that step does not decrease psi. Converged
        when max |min(lambda, w)| <= 1e-13 (1 + max|a_free| + max|kappa|).
        Stick snap: inside a cluster of resting bodies the forces are statically indeterminate and the solver may stop with a
        body's |c_b| a few ulp above mu_b (a ~1e-16 'slip'); a body with |c_b| <= mu_b (1 + STICK_TOL) gets a_b = 0 exactly; if
        that opens a row beyond the tolerance, the snapped bodies are held (mu = inf) and the rest re-solved (fix1).
        → (lambda, a). Raises if it does not converge (outside the model)."""
        k = len(kap)
        mu = np.asarray(mu, dtype=np.float64)
        a_free = np.asarray(a_free, dtype=np.float64)
        if k == 0:
            a, s = DiscSystem._shrink(a_free, mu)
            a[(mu > 0.) & (s <= mu*(1.+STICK_TOL))] = 0.
            return np.zeros(0), a
        Minv = 1./m
        JM = J*Minv[None, :, None]
        tol = 1e-13*(1.+float(np.abs(a_free).max())+float(np.abs(kap).max()))

        def state(lam):
            c = a_free+np.einsum("cbd,c->bd", JM, lam)
            a, s = DiscSystem._shrink(c, mu)
            return c, s, a, np.einsum("cbd,bd->c", J, a)+kap

        def psi(lam, s):
            return float(m@(.5*np.maximum(s-mu, 0.)**2))+float(kap@lam)

        def snap(a, s):
            a = a.copy()
            a[(mu > 0.) & (s <= mu*(1.+STICK_TOL))] = 0.
            return a

        def done(lam, a, s):
            # fix1 (Codex P2-1): the snap moves a body by <= mu_b STICK_TOL, which can open a row beyond the tolerance
            # (J a + kappa < -tol). Then the snapped bodies are held (mu = inf: a_b = 0 exactly) and the rest re-solved; every
            # round holds at least one more body, so it ends within n rounds with J a + kappa >= -tol.
            # fix3 (Codex WALLC2-fix2 P2): the full complementarity is checked, not only the rows: a snap can also leave a row
            # with a contact force (lambda > 0) separating (d'' ~ 5e-11 in a push at the stick threshold), and the contact set
            # (RELEASE_ACC) would then drop a pressed pair.
            a2 = snap(a, s)
            w2 = np.einsum("cbd,bd->c", J, a2)+kap
            # fix4 (Codex WALLC2-fix3 P2): per row, not a global product bound (a large lambda on one row let a small-lambda row
            # separate by 5e-11). fix5 (Codex WALLC2-fix4 P2): every row with a contact force (lambda > 0, not only > tol: a
            # force of 1.9e-13 < tol opened its row by 1.1e-12) must stay closed, w <= tol.
            if np.array_equal(a2, a) or ((w2 >= -tol).all() and (w2[lam > 0.] <= tol).all()):
                return lam, a2
            mu2 = np.where((mu > 0.) & ~a2.any(-1), np.inf, mu)
            return DiscSystem._friction_lcp(J, kap, a_free, m, mu2, max_iter)

        lam = np.zeros(k)
        c, s, a, w = state(lam)
        if (w >= -tol).all():                                   # no contact force needed
            return done(lam, a, s)
        L = None
        scale = 1.+float(np.abs(a_free).max())+float(np.abs(kap).max())
        eye = np.eye(2)
        for _ in range(max_iter):
            res = float(np.abs(np.minimum(lam, w)).max())
            if res <= tol:
                return done(lam, a, s)
            free = np.flatnonzero((lam > 0.) | (w < 0.))
            with np.errstate(divide="ignore", invalid="ignore"):
                e = np.where(s[:, None] > 0., c/s[:, None], 0.)
                r = np.where(mu > 0., np.where(s > mu, mu/s, 1.), 0.)      # 1: stuck (DS = 0)
            D = (1.-r)[:, None, None]*eye+np.where((r > 0.) & (r < 1.), r, 0.)[:, None, None]*np.einsum("bi,bj->bij", e, e)
            D[r >= 1.] = 0.
            H = np.einsum("cbd,bde,fbe->cf", JM, D, J)
            p0 = psi(lam, s)
            # round-off allowance of the Armijo test: 4 ulp of the magnitudes that make up psi (fix1: an absolute 4e-16 let
            # psi ~ 1e-20 rise, and a three-disc problem at the stick threshold cycled between two points until max_iter)
            slack = 4e-16*(abs(p0)+float(m@(np.maximum(s-mu, 0.)*s))+float(np.abs(kap)@lam))
            moved = False
            # fix1: Newton step on the range of the generalised Hessian, projected gradient step (1 / L) on its null space.
            # Rows whose bodies are all stuck have H = 0 there but psi is linear along them (slope from kappa): the plain
            # minimum-norm Newton step ignored that part and crept by Armijo-accepted tiny steps without ever reaching the
            # gradient fallback (a four-disc problem stalled at residual 0.06). On the range the step is the old one.
            ev, V = np.linalg.eigh(H[np.ix_(free, free)])
            g = V.T@w[free]
            big = ev > 1e-12*max(float(ev.max()), 0.)
            if not big.all() and L is None:
                L = float(np.linalg.eigvalsh(np.einsum("cbd,ebd->ce", JM, J)).max())
            step = np.zeros(k)
            step[free] = -V@np.where(big, g/np.where(big, ev, 1.), g/(L if L else 1.))
            t = 1.
            if step.any():
                for _ in range(40):
                    trial = np.maximum(lam+t*step, 0.)
                    ct, st, at, wt = state(trial)
                    if psi(trial, st) <= p0-1e-4*float(w@(lam-trial))+slack and not np.array_equal(trial, lam):
                        lam, c, s, a, w, moved = trial, ct, st, at, wt, True
                        break
                    t *= .5
            if not moved:
                if L is None:
                    L = float(np.linalg.eigvalsh(np.einsum("cbd,ebd->ce", JM, J)).max())
                trial = np.maximum(lam-w/L, 0.)
                if np.array_equal(trial, lam):
                    break
                lam = trial
                c, s, a, w = state(lam)
        if float(np.abs(np.minimum(lam, w)).max()) <= tol:
            return done(lam, a, s)
        raise RuntimeError("the friction contact problem did not converge (degenerate contact configuration)")

    def rk4(self, y, u, h, setup, violated, stages=False, active=(), walls=()):
        """One RK4 step of length h; with stages=True also the three intermediate stage states (for the friction-stop test)."""
        with np.errstate(invalid="ignore", divide="ignore"):     # a non-finite result is handled by the caller (_finite)
            k1 = self.deriv(y, u, setup, violated, active, walls); y2 = y+h/2*k1
            k2 = self.deriv(y2, u, setup, violated, active, walls); y3 = y+h/2*k2
            k3 = self.deriv(y3, u, setup, violated, active, walls); y4 = y+h*k3
            k4 = self.deriv(y4, u, setup, violated, active, walls)
            out = y+h*(k1+2*k2+2*k3+k4)/6
        return (out, (y2, y3, y4, out)) if stages else out

    # —— persistent disc-disc contact (CONTACT systems, r10 §5 F1) ——
    def effective_masses(self, setup, violated=False):
        """Masses the dynamics uses (a violation operator may change them; default: the declared masses)."""
        return self.masses(setup)

    def _pair_rows(self, x, pairs):
        """Contact Jacobian of the pairs: J [k, n, 2] with J[c, i] = -n_c, J[c, j] = +n_c (n_c = unit vector from i to j),
        and the centre distances d [k]. g_c = d_c - 2 r; dg_c/dt = sum_b J[c, b] . v_b."""
        J = np.zeros((len(pairs), len(x), 2)); d = np.zeros(len(pairs))
        for c, (i, j) in enumerate(pairs):
            r = x[j]-x[i]; d[c] = math.hypot(r[0], r[1])
            J[c, i] = -r/d[c]; J[c, j] = r/d[c]
        return J, d

    @staticmethod
    def lcp(A, q):
        """Linear complementarity: z >= 0, w = A z + q >= 0, z . w = 0, for the small symmetric positive semi-definite contact
        matrices here (k <= MAX_CONTACTS). Exhaustive pivoting over the subsets S = {z > 0} in order of size (the solution is unique
        when A is positive definite, so the order in which pairs are listed does not change it); A_SS z_S = -q_S by least squares
        (minimum norm on a singular block). A tiny negative z or w within round-off counts as zero; z is clipped at 0. The w test is
        row-wise, w_c >= -1e-10 (1 + |q_c| + sum_d |A_cd| z_d) (fix1, P2-2: a tolerance growing with max|z| accepted infeasible
        points of badly scaled blocks)."""
        k = len(q)
        tol = 1e-10*(1.+float(np.abs(q).max()) if k else 1.)
        if k == 0 or (q >= -1e-10*(1.+np.abs(q))).all():     # z = 0 under the same row-wise test (fix3: was the global tol)
            return np.zeros(k)
        if k > MAX_CONTACTS:
            # WALLC1 fix1 (Codex P2-2): joint pair + wall blocks can exceed the 10 pair rows of five discs; exhaustive pivoting
            # is then too costly, so Lemke's complementary pivoting (finite for these positive semi-definite blocks) is used.
            # Blocks of at most MAX_CONTACTS rows keep the exhaustive search (every pre-WALLC1 block: unchanged results).
            if k > MAX_JOINT_ROWS:
                raise RuntimeError(f"more than {MAX_JOINT_ROWS} simultaneous contact rows")
            z = DiscSystem._lemke(A, q)
            if z is None or not (A@z+q >= -1e-10*(1.+np.abs(q)+np.abs(A)@z)).all():     # fix2 (P3): None first
                raise RuntimeError("the contact LCP has no solution (degenerate contact configuration)")
            return z
        import itertools
        for size in range(1, k+1):
            for S in itertools.combinations(range(k), size):
                S = list(S)
                zS = np.linalg.lstsq(A[np.ix_(S, S)], -q[S], rcond=None)[0]
                if (zS < -tol).any():
                    continue
                z = np.zeros(k); z[S] = np.maximum(zS, 0.)
                w = A@z+q
                if (w >= -1e-10*(1.+np.abs(q)+np.abs(A)@z)).all():
                    return z
        raise RuntimeError("the disc contact LCP has no solution (degenerate contact configuration)")

    def _wall_rows(self, x, walls):
        """WALLC1: contact Jacobian of wall contacts (body, side): J [k, n, 2] with J[c, i, axis] = outward normal sign, and the
        gaps g [k] (g_c = sign x[i, axis] + offset, dg_c/dt = J_c . v; a wall has no curvature term)."""
        J = np.zeros((len(walls), len(x), 2)); g = np.zeros(len(walls))
        r = self.RADIUS
        for c, (i, side) in enumerate(walls):
            axis, sg = WALL_AXES[side]
            J[c, i, axis] = sg
            g[c] = x[i, axis]-r if sg > 0. else BOX-r-x[i, axis]
        return J, g

    @staticmethod
    def _lemke(A, q, max_pivots=500):
        """Lemke's algorithm for z >= 0, w = A z + q >= 0, z . w = 0 (covering vector 1; minimum-ratio test with the lowest
        index on ties). → z, or None on a secondary ray / pivot limit. Used only for blocks above MAX_CONTACTS rows."""
        k = len(q)
        if (q >= 0.).all():
            return np.zeros(k)
        T = np.hstack((np.eye(k), -A, -np.ones((k, 1)), q[:, None].astype(float)))   # columns w (0..k-1), z (k..2k-1), z0
        basis = list(range(k))
        r = int(np.argmin(q))
        enter = 2*k
        for _ in range(max_pivots):
            T[r] /= T[r, enter]
            for i in range(k):
                if i != r and T[i, enter] != 0.:
                    T[i] -= T[i, enter]*T[r]
            leave, basis[r] = basis[r], enter
            if leave == 2*k:                                    # z0 left the basis: complementary solution
                z = np.zeros(k)
                for i, b in enumerate(basis):
                    if k <= b < 2*k:
                        z[b-k] = max(T[i, -1], 0.)
                return z
            enter = leave+k if leave < k else leave-k           # complement of the variable that left
            col = T[:, enter]
            ok = col > 1e-12
            if not ok.any():
                return None
            ratios = np.where(ok, T[:, -1]/np.where(ok, col, 1.), np.inf)
            r = int(np.argmin(ratios))
        return None

    def constrain(self, x, v, a, setup, violated, active, walls=()):
        """With walls (WALLC1): the wall contacts join the LCP as rows J_c a >= 0 (no curvature term). Without disc pairs the rows
        are distinct (body, axis) unit vectors, the LCP decouples and is solved exactly: a normal acceleration into the wall is
        set to zero (N = -m a_n), one away from it is left free (the release). → (a, lambda [pairs..., walls...])."""
        if walls:
            m = self.effective_masses(setup, violated)
            if not active:
                a = a.copy(); lam = np.zeros(len(walls))
                for c, (i, side) in enumerate(walls):
                    axis, sg = WALL_AXES[side]
                    if sg*a[i, axis] < 0.:
                        lam[c] = -m[i]*sg*a[i, axis]; a[i, axis] = 0.
                return a, lam
            pairs = list(active)
            Jp, d = self._pair_rows(x, pairs)
            w = np.einsum("cbd,bd->c", Jp, v)
            vv = np.array([float((v[j]-v[i])@(v[j]-v[i])) for i, j in pairs])
            Jw = self._wall_rows(x, walls)[0]
            J = np.concatenate((Jp, Jw))
            q = np.concatenate((np.einsum("cbd,bd->c", Jp, a)+(vv-w*w)/d, np.einsum("cbd,bd->c", Jw, a)))
            Minv = 1./m
            A = np.einsum("cbd,ebd,b->ce", J, J, Minv)
            lam = self.lcp(A, q)
            return a+Minv[:, None]*np.einsum("cbd,c->bd", J, lam), lam
        return self._constrain_pairs(x, v, a, setup, violated, active)

    def _constrain_pairs(self, x, v, a, setup, violated, active):
        """Accelerations with the normal forces of the persistent contacts: Gauss's principle, i.e. the LCP
        g''_c = J_c a + kappa_c + (J M^-1 J^T lambda)_c >= 0, lambda_c >= 0, lambda_c g''_c = 0 (kappa_c = |w_t|^2 / d_c, the
        centripetal part of d'' for relative velocity w). A pair whose force would be negative gets lambda = 0 and separates
        (the release). The pairs are not gated by their gap here: RK4 stage states are extrapolations off the constraint
        manifold (a held, rotating pair has stage gaps of 1e-7..1e-3 px), so a stage gap says nothing about separation.
        Separation inside a step is detected from the end state instead (substep, _separates; fix1, P1-1).
        → (a [n, 2], lambda [k] as force on body j along n_c, in mass * px / tick^2)."""
        pairs = list(active)
        m = self.effective_masses(setup, violated)
        J, d = self._pair_rows(x, pairs)
        w = np.einsum("cbd,bd->c", J, v)                                  # dg/dt
        vv = np.array([float((v[j]-v[i])@(v[j]-v[i])) for i, j in pairs])
        q = np.einsum("cbd,bd->c", J, a)+(vv-w*w)/d
        Minv = 1./m
        A = np.einsum("cbd,ebd,b->ce", J, J, Minv)
        lam = self.lcp(A, q)
        return a+Minv[:, None]*np.einsum("cbd,c->bd", J, lam), lam

    def _active(self, y, n, u=None, setup=None, violated=False):
        """Contact set of a state: touching pairs (|g| <= PEN_TOL) with |dg/dt| <= ACTIVE_RATE, sorted. A function of the state only
        (M1). WALLC2 fix1 (Codex P1-2): for DISC_CONTACT systems without CONTACT (M2) a pair whose centre distance accelerates
        apart under the contact solve with the action u (d'' > RELEASE_ACC: no contact force, a glancing touch) is not in the
        set and keeps the pre-WALLC2 elastic event path, so old trajectories cannot change through it; dropping it leaves the
        accelerations unchanged (its lambda = 0). Pressed pairs (lambda > 0; fix5: kept whatever d'') and neutral ones (resting pucks touching
        with no push, d'' = 0) stay. RELEASE_ACC is the round-off of the solve (fix2: 1e-12, was 1e-9; Codex WALLC2-fix1 P2: an
        unpressed touch with d'' = +5e-10 was still plastic); a d'' at or below it is not distinguishable from a neutral contact.
        Without u: the state criterion."""
        if not (self.CONTACT or self.DISC_CONTACT):
            return ()
        g, rate = self._surfaces(y, n), self._rates(y, n)
        pairs = tuple(sorted(k[1] for k, val in g.items()
                             if k[0] == "collision" and abs(val) <= PEN_TOL and abs(rate[k]) <= ACTIVE_RATE))
        if pairs and not self.CONTACT and u is not None:
            x, v, _, _ = self.unpack(y, n)
            a, lam = self._solve(x, v, u, setup, violated, pairs, self._walls_of(g, rate))[:2]
            J, kap = self._rows(x, v, pairs, ())
            sep = np.einsum("cbd,bd->c", J, a)+kap                # d'' of each pair with the contact forces
            # fix5 (Codex WALLC2-fix4 P2): a pair that carries a contact force stays, whatever its d'' (the solve's tolerance
            # tol = 1e-13 (1 + max|a_free| + max|kappa|) exceeds RELEASE_ACC for larger accelerations; a pressed pair must never
            # be released by round-off). Only a force-free pair separating faster than RELEASE_ACC is dropped.
            pairs = tuple(p for p, dd, f in zip(pairs, sep, lam[:len(pairs)]) if dd <= RELEASE_ACC or f > 0.)
        return pairs

    def _walls_of(self, start, rate):
        """WALLC1: wall contact set from the event surfaces of a state: (body, side) with |g| <= PEN_TOL and |dg/dt| <= ACTIVE_RATE,
        sorted. A function of the state only: reached through the plastic map of a slow pressed impact, or by a state that
        starts on a wall at rest (normal velocity within ACTIVE_RATE)."""
        if not self.WALL_CONTACT:
            return ()
        return tuple(sorted(k[1] for k, val in start.items()
                            if k[0] == "wall" and abs(val) <= PEN_TOL and abs(rate[k]) <= ACTIVE_RATE))

    def _walls(self, y, n):
        return self._walls_of(self._surfaces(y, n), self._rates(y, n)) if self.WALL_CONTACT else ()

    def _wall_separates(self, y_end, n, walls, gw0):
        """Wall contacts whose gap grew by more than CONTACT_GATE over a step from max(start gap, 0) (as _separates)."""
        if not walls:
            return []
        g = self._wall_rows(self.unpack(y_end, n)[0], walls)[1]
        return [w for w, gc in zip(walls, g) if gc-max(gw0[w], 0.) > CONTACT_GATE]

    def _wall_pressed(self, y, u, setup, violated, active, walls, g0=None, gw0=None):
        """→ (pressed pairs, pressed walls): contacts with a positive normal force at y in the joint LCP; with g0 / gw0 (gaps at
        the start of the step that ended in y) contacts that separated on that step are left out."""
        n = self.n_of(setup)
        x, v, _, _ = self.unpack(y, n)
        lam = self._solve(x, v, u, setup, violated, active, walls)[1]
        apart = set(self._separates(y, n, active, g0)) if (g0 is not None and active) else set()
        apart_w = set(self._wall_separates(y, n, walls, gw0)) if gw0 is not None else set()
        k = len(active)
        return (tuple(p for p, l in zip(active, lam[:k]) if l > 0. and p not in apart),
                tuple(w for w, l in zip(walls, lam[k:]) if l > 0. and w not in apart_w))

    def _settle_walls(self, y, u, setup, violated, active, walls, log=None, g0=None, gw0=None):
        """_settle with wall contacts (WALLC1): the pressed pairs and walls are projected jointly onto g = 0, dg/dt = 0
        (mass-weighted; a wall row moves only its own body's normal coordinate, so a wall projection does change momentum: the
        wall takes it). Not booked into D; logged like _settle when a log is given."""
        pressed, pw = self._wall_pressed(y, u, setup, violated, active, walls, g0, gw0)
        if not pw:
            return self._settle(y, u, setup, violated, active, log, g0) if active else y
        n = self.n_of(setup)
        x, v, W, D = self.unpack(y, n)
        x = x.copy(); v = v.copy()
        m = self.effective_masses(setup, violated); Minv = 1./m
        fixed = self._stuck(y, u, setup, violated, active, walls)     # WALLC2: as in _settle
        if fixed:
            Minv = Minv.copy(); Minv[list(fixed)] = 0.
            pressed = tuple(p for p in pressed if not (p[0] in fixed and p[1] in fixed))
        e0 = float(self.kinetic(y[None], setup)[0]+self.potential(y[None], setup)[0])
        x_in = x.copy()

        def rows(x):
            Jp, d = self._pair_rows(x, pressed)
            Jw, gw = self._wall_rows(x, pw)
            return np.concatenate((Jp, Jw)), np.concatenate((d-2*self.RADIUS, gw))
        for _ in range(4):
            J, g = rows(x)
            if np.abs(g).max() <= 1e-13:
                break
            A = np.einsum("cbd,ebd,b->ce", J, J, Minv)
            mu = np.linalg.lstsq(A, -g, rcond=None)[0]
            x = x+Minv[:, None]*np.einsum("cbd,c->bd", J, mu)
        for c, (i, side) in enumerate(pw):              # a lone wall row is exact: put the centre on the wall
            axis, sg = WALL_AXES[side]
            if not any(i in p for p in pressed):
                x[i, axis] = self.RADIUS if sg > 0. else BOX-self.RADIUS
        J, _ = rows(x)
        A = np.einsum("cbd,ebd,b->ce", J, J, Minv)
        nu = np.linalg.lstsq(A, -np.einsum("cbd,bd->c", J, v), rcond=None)[0]
        dv = Minv[:, None]*np.einsum("cbd,c->bd", J, nu)
        v = v+dv
        for i, side in pw:
            if not any(i in p for p in pressed):
                v[i, WALL_AXES[side][0]] = 0.
        out = self.pack(x, v, W, D)
        if log is not None:
            e1 = float(self.kinetic(out[None], setup)[0]+self.potential(out[None], setup)[0])
            pr = log["projection"]
            pr["count"] += 1; pr["energy"] += e1-e0
            pr["max_dx"] = max(pr["max_dx"], float(np.abs(x-x_in).max())); pr["max_dv"] = max(pr["max_dv"], float(np.abs(dv).max()))
            if pressed:
                log["pressed"] = True
        return out

    def _wall_stop(self, y, wall, n, setup):
        """Plastic map of a wall (WALLC1): the normal velocity of the body is removed, its kinetic energy booked into D."""
        x, v, W, D = self.unpack(y, n)
        v = v.copy()
        i, side = wall
        axis = WALL_AXES[side][0]
        D = D+.5*self.masses(setup)[i]*v[i, axis]**2
        v[i, axis] = 0.
        return self.pack(x, v, W, D)

    def _pressed_into(self, key, y, n, setup, u, violated):
        """WALLC1: is the body of wall `key` pressed into that wall at y? Free acceleration (with the forces of the persistent
        disc contacts and of its other wall contacts) has a normal component into the wall."""
        i, side = key[1]
        axis, sg = WALL_AXES[side]
        x, v, _, _ = self.unpack(y, n)
        start, rate = self._surfaces(y, n), self._rates(y, n)
        walls = tuple(w for w in self._walls_of(start, rate) if w != key[1])
        a = self._solve(x, v, u, setup, violated, self._active(y, n, u, setup, violated), walls)[0]
        return sg*a[i, axis] < 0.

    def _plastic_entry(self, key, y, n, setup, u, violated):
        """WALLC2: is the disc-pair event `key` at y the plastic entry into persistent contact (normal approach < V_CONTACT and
        the pair pressed)?"""
        if not (self.DISC_CONTACT and key[0] == "collision"):
            return False
        i, j = key[1]
        x, v, _, _ = self.unpack(y, n)
        nrm = (x[j]-x[i])/np.hypot(*(x[j]-x[i]))
        return float((v[i]-v[j])@nrm) < V_CONTACT and self._pair_pressed(key, y, n, setup, u, violated)

    def _event(self, key, y, n, setup, u, violated, t, events, budget, log):
        """One wall / pair event at time t with its event record. WALLC2 fix1 (Codex P2-2): the plastic entry is the joint impulse
        map _impact, so every pair that takes an impulse is recorded (contact_start / contact_impulse) and the loss logged."""
        if self._plastic_entry(key, y, n, setup, u, violated):
            # fix3 (Codex WALLC2-fix2 P2): plastic rows = the entering pair and the pressed pairs (_plastic_set); other rows elastic
            return self._impact(y, [key], n, setup, violated, t, events, budget, log,
                                plastic=self._plastic_set(y, n, setup, u, violated, (key[1],)))
        self._count(budget)
        y, speed, kind = self._apply(key, y, n, setup, u, violated)
        if events is not None:
            events.append((t, kind, key[1], speed < .05))
        return y

    def _pair_pressed(self, key, y, n, setup, u, violated):
        """WALLC2: is disc pair `key` pressed together at y? Its centre distance has d'' < 0 under the free accelerations (with
        the forces of the other persistent pair and wall contacts and table friction, _solve): n . (a_j - a_i) + |w_t|^2 / d < 0."""
        x, v, _, _ = self.unpack(y, n)
        start, rate = self._surfaces(y, n), self._rates(y, n)
        active = tuple(p for p in self._active(y, n, u, setup, violated) if p != key[1])
        a = self._solve(x, v, u, setup, violated, active, self._walls_of(start, rate))[0]
        J, kap = self._rows(x, v, (key[1],), ())
        return float(np.einsum("bd,bd->", J[0], a))+float(kap[0]) < 0.

    def _plastic_set(self, y, n, setup, u, violated, base=()):
        """WALLC2 fix3/fix4: the pair rows of a joint impulse at y that may be plastic: `base` (the entering pair), the persistent
        contact set, and every other touching pair that approaches slower than V_CONTACT and is pressed (_pair_pressed; fix4,
        Codex WALLC2-fix3 P2: a second pressed slow impact at the same instant is not yet in the contact set). Every other row
        of the impulse is elastic."""
        out = set(base) | set(self._active(y, n, u, setup, violated))
        rate = self._rates(y, n)
        for p in self._touching(y, n)[0]:
            if p not in out and -rate[("collision", p)] < V_CONTACT and self._pair_pressed(("collision", p), y, n, setup, u,
                                                                                            violated):
                out.add(p)
        return out

    def _stuck(self, y, u, setup, violated, active, walls):
        """WALLC2: bodies at rest (v = 0 exactly) that stay at rest under _friction_solve (friction systems with disc pairs in
        contact; otherwise none)."""
        if not (active and self.FRICTION):
            return ()
        n = self.n_of(setup)
        x, v, _, _ = self.unpack(y, n)
        a = self._friction_solve(x, v, u, setup, violated, active, walls)[0]
        return tuple(b for b in range(n) if not v[b].any() and not a[b].any())

    def _touching(self, y, n):
        """Pairs and walls touching (g <= PEN_TOL) and not separating (dg/dt <= ACTIVE_RATE): the rows of an impact map."""
        g, rate = self._surfaces(y, n), self._rates(y, n)
        pairs = tuple(sorted(k[1] for k, val in g.items() if k[0] == "collision" and val <= PEN_TOL and rate[k] <= ACTIVE_RATE))
        walls = tuple(sorted(k[1] for k, val in g.items() if k[0] == "wall" and val <= PEN_TOL and rate[k] <= ACTIVE_RATE)) \
            if self.WALL_CONTACT else ()
        return pairs, walls

    def _wall_reduced(self, a_ext, walls):
        """Applied acceleration without its components into the walls the bodies touch (the wall carries them; WALLC1)."""
        a = np.array(a_ext, dtype=np.float64)
        for i, side in walls:
            axis, sg = WALL_AXES[side]
            if sg*a[i, axis] < 0.:
                a[i, axis] = 0.
        return a

    def _separates(self, y_end, n, active, g0):
        """Pairs of the contact set whose gap grew by more than CONTACT_GATE over an RK4 step, measured from its start level
        max(g0, 0) (g0: gaps at the step start; a contact-set pair may start anywhere in [-PEN_TOL, PEN_TOL]): they separated
        inside the step (fix1, P1-1; fix2: relative to the start, so a pair resting at a gap of a few 1e-10 px is not taken as
        separating on every halving). A held pair ends a step within ~1e-13 px of its start level (the RK4 end state keeps
        g'' = 0 to truncation error; only the stage states are off the manifold)."""
        x = self.unpack(y_end, n)[0]
        return [p for p in active if math.hypot(*(x[p[1]]-x[p[0]]))-2*self.RADIUS-max(g0[p], 0.) > CONTACT_GATE]

    def _pressed(self, y, u, setup, violated, active, g0=None):
        """Pairs of the contact set that carry a positive normal force at state y; with g0 (gaps at the start of the step that
        ended in y) pairs that separated on that step (_separates) are left out."""
        if not active:
            return ()
        n = self.n_of(setup)
        x, v, _, _ = self.unpack(y, n)
        lam = self._solve(x, v, u, setup, violated, active)[1]
        apart = set(self._separates(y, n, active, g0)) if g0 is not None else set()   # fix1, P1-1: never pull a separated pair back
        return tuple(p for p, l in zip(active, lam) if l > 0. and p not in apart)

    def _settle(self, y, u, setup, violated, active, log=None, g0=None):
        """Project the pressed pairs back onto g = 0 and dg/dt = 0 after an accepted step (RK4 keeps g'' = 0 only to its
        truncation error). Mass-weighted (Delta x = M^-1 J^T mu): momentum is unchanged. The energy change is not booked into D;
        it is logged (log["projection"]) and belongs to the budget residual.
        WALLC2 (friction systems): bodies held by static friction (_stuck) are not moved (inverse mass 0; the friction takes the
        correction), and a pair of two such bodies is not projected; momentum then changes by the friction's share."""
        pressed = self._pressed(y, u, setup, violated, active, g0)
        if not pressed:
            return y
        m = self.effective_masses(setup, violated); Minv = 1./m
        fixed = self._stuck(y, u, setup, violated, active, ())
        if fixed:
            Minv = Minv.copy(); Minv[list(fixed)] = 0.
            pressed = tuple(p for p in pressed if not (p[0] in fixed and p[1] in fixed))
            if not pressed:
                return y
        n = self.n_of(setup)
        x, v, W, D = self.unpack(y, n)
        x = x.copy(); v = v.copy()
        e0 = float(self.kinetic(y[None], setup)[0]+self.potential(y[None], setup)[0])
        x_in = x.copy()
        for _ in range(4):                       # Newton on g(x) = 0 along the mass-weighted normals
            J, d = self._pair_rows(x, pressed)
            g = d-2*self.RADIUS
            if np.abs(g).max() <= 1e-13:
                break
            A = np.einsum("cbd,ebd,b->ce", J, J, Minv)
            mu = np.linalg.lstsq(A, -g, rcond=None)[0]
            x = x+Minv[:, None]*np.einsum("cbd,c->bd", J, mu)
        J, _ = self._pair_rows(x, pressed)
        A = np.einsum("cbd,ebd,b->ce", J, J, Minv)
        nu = np.linalg.lstsq(A, -np.einsum("cbd,bd->c", J, v), rcond=None)[0]
        dv = Minv[:, None]*np.einsum("cbd,c->bd", J, nu)
        v = v+dv
        out = self.pack(x, v, W, D)
        if log is not None:
            e1 = float(self.kinetic(out[None], setup)[0]+self.potential(out[None], setup)[0])
            pr = log["projection"]
            pr["count"] += 1; pr["energy"] += e1-e0
            pr["max_dx"] = max(pr["max_dx"], float(np.abs(x-x_in).max())); pr["max_dv"] = max(pr["max_dv"], float(np.abs(dv).max()))
            log["pressed"] = True
        return out

    def _impulses(self, y, keys, n, setup, violated, fixed=(), only=None, plastic=None):
        """Joint impulse of the disc pairs `keys` (just reached) and every other touching pair that approaches or is in the
        contact set: impulse-level LCP with Newton restitution per pair, e_c = RESTITUTION if its approach speed >= V_CONTACT
        else 0 (plastic: the pair enters persistent contact). w_c = v+_c + e_c v-_c >= 0, P_c >= 0, P_c w_c = 0. With e = 1
        kinetic energy is conserved (Delta KE = sum_c P_c (v-_c + v+_c) / 2 = 0); every loss is booked into D.
        fixed (WALLC2, friction systems): bodies held by static friction (_stuck) that take no impulse (inverse mass 0): only for
        the round-off approaches of a contact-set pair (|dg/dt| < ACTIVE_RATE) and the friction-stop map (_apply), where the
        velocities involved are below ~1e-8 px/tick, far inside what static friction absorbs.
        plastic (WALLC2 fix3, M2): the pairs whose rows may be plastic (the entering pair and the pressed contact set); every
        other pair row keeps the elastic rule (e = RESTITUTION at any approach), so an unpressed neighbour that a joint impulse
        reaches is not made plastic. None (M1): every slow row is plastic, as before.
        → (state, [(pair, approach speed, kind, impulse, loss)])."""
        x, v, W, D = self.unpack(y, n)
        g, rate = self._surfaces(y, n), self._rates(y, n)
        if only is not None:                  # WALLC2 fix1: the stop map's rows (persistent contacts only)
            pairs = sorted(set(k[1] for k in keys) | set(only[0]))
        else:
            pairs = sorted(set(k[1] for k in keys) | {k[1] for k, val in g.items()
                                                      if k[0] == "collision" and val <= PEN_TOL and rate[k] <= ACTIVE_RATE})
        m = self.effective_masses(setup, violated); Minv = 1./m
        if fixed:
            Minv = Minv.copy(); Minv[list(fixed)] = 0.
        J, _ = self._pair_rows(x, pairs)
        # WALLC1 fix1 (Codex P2-1): walls of the wall contact set (|g| <= PEN_TOL, |dg/dt| <= ACTIVE_RATE) join the impulse
        # LCP as plastic rows (e = 0), so a pair impulse can never drive a disc into a wall it rests on (the separate pair /
        # wall maps alternated at one instant until the event budget ran out). Without such walls: the pre-WALLC1 operation.
        # fix2 (Codex WALLC1-fix1 P2): a wall that is touched while approaching (fast or slow) is not a row here; it keeps its
        # own event map (mirror, or the pressed plastic entry). fix1 also took approaching walls as plastic rows, which made a
        # fast pair impact next to a wall lossy (approach 1: loss 2.0 instead of the elastic 0).
        walls = self._walls_of(g, rate)
        if only is not None:                  # WALLC2 fix1: the stop map's rows (persistent contacts only)
            walls = tuple(only[1]) if self.WALL_CONTACT else ()
        if walls:
            J = np.concatenate((J, self._wall_rows(x, walls)[0]))
        vm = np.einsum("cbd,bd->c", J, v)                     # dg/dt before (negative: approaching)
        approach = np.maximum(-vm, 0.)
        e = np.where(approach >= V_CONTACT, self.RESTITUTION, 0.)
        elastic = np.zeros(len(e), dtype=bool)
        if plastic is not None:
            elastic[:len(pairs)] = [p not in plastic for p in pairs]
            e[elastic] = self.RESTITUTION
        if walls:
            e[len(pairs):] = 0.
        A = np.einsum("cbd,ebd,b->ce", J, J, Minv)
        qv = vm+e*np.minimum(vm, 0.)
        P = self.lcp(A, qv)
        if not P.any() and (qv < 0.).any():
            # fix2: every approach is inside the LCP's absolute round-off tolerance (|dg/dt| <~ 1e-10 px/tick); the impulse
            # LCP is homogeneous in q, so solve it at unit scale. Otherwise the zero impulse leaves the state unchanged and the
            # caller retries until the event budget is spent.
            sc = float(np.abs(qv).max())
            P = self.lcp(A, qv/sc)*sc
        v_new = v+Minv[:, None]*np.einsum("cbd,c->bd", J, P)
        ke0 = .5*float(np.sum(m*(v**2).sum(-1))); ke1 = .5*float(np.sum(m*(v_new**2).sum(-1)))
        loss = ke0-ke1
        out = []
        for c, p in enumerate(pairs):
            if P[c] > 0.:
                kind = ("collision" if approach[c] >= V_CONTACT or elastic[c] else "contact_start") if approach[c] > 0. \
                    else "contact_impulse"
                out.append((p, float(approach[c]), kind, float(P[c])))
        return self.pack(x, v_new, W, D+loss), out, loss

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

    def _friction_risk(self, y0, h, n, setup, u, violated, walls=(), active=()):
        """Friction near v = 0 (spec §3.2 I0 ④). -mu v_hat is singular at v = 0, so RK4 is only trusted on a step in which no
        moving body can reach zero speed: |v| > SAFETY h (bound on |dv/dt|). → (risky bodies, stoppable flags).
        A risky body is stoppable iff |a_ext| < mu_eff: near v = 0, v' = a_ext - mu_eff v_hat, which reaches zero in finite
        time iff |a_ext| < mu_eff; otherwise the velocity swings past the origin (generic in 2-D) and the body keeps moving.
        a_ext is constant within a tick. mu_eff = mu_k minus the V1 dose; V3 (friction along v) never stops a body.
        walls (WALLC1): bodies in wall contact are tested with the applied force without its component into the wall.
        active (WALLC2): with disc pairs in contact the applied force includes the contact forces of _friction_solve."""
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
        if active and risky:
            # WALLC2: with disc pairs in contact a risky body can stop iff it would stay at rest with kinetic friction under the
            # contact forces: the at-rest solve (its velocity set to 0, mu_k) leaves it at rest. Then the stop map's stick test
            # (mu_s >= mu_k) keeps it there, as |a_ext| < mu_k implies |a_ext| <= mu_s without contacts.
            stop = np.zeros(n, dtype=bool)
            for i in risky:
                vi = v.copy(); vi[i] = 0.
                stop[i] = mu[i] > 0. and not self._friction_solve(x, vi, u, setup, violated, active, walls, (i,))[0][i].any()
            return risky, stop
        if walls:
            ae = np.hypot(*self._wall_reduced(self.external(x, v, u, setup, violated), walls).T)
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

    def _bound(self, x, v, u, setup, violated, h, active=(), walls=()):
        """accel_bound on a step with persistent contacts: Gauss's principle bounds the constraint accelerations. The constrained
        a minimises |a - a_free|_M^2 over {J_c a + kappa_c >= 0}; a common acceleration of all bodies is feasible (kappa >= 0),
        so |a - a_free|_M^2 <= sum_i m_i |a_bar - a_free,i|^2 <= 4 A^2 M and |a_i| <= A (1 + 2 sqrt(M / m_i)); accel_bound
        receives that factor (contact=...). Wall contacts (WALLC1): alone, the exact clip of constrain() only removes a normal
        component, so |a_i| <= |a_free,i| and the free bound holds; jointly with pairs a = 0 stays feasible, so the factor holds."""
        if not active:
            return self.accel_bound(x, v, u, setup, violated, h)
        m = self.effective_masses(setup, violated)
        return self.accel_bound(x, v, u, setup, violated, h, contact=1.+2.*math.sqrt(float(m.sum())/float(m.min())))

    def _uncertified(self, y, h, n, u, setup, violated, start, rate, active=(), walls=()):
        """Surfaces that cannot be proven contact-free on a step of length h from y → [(key, offset, A)].
        Certificate: between events g'' >= -A with A = the sum of accel_bound over the bodies of the surface (the curvature
        term of a pair only raises g), so g(tau) - offset >= f(tau) = (g0 - offset) + rate tau - A tau²/2, a concave bound.
        f(0) >= 0 and f concave, so f(h) > CERT_MARGIN proves g > offset on (0, h].
        offset = min(g0, 0): a start in contact within round-off is measured from its own level."""
        x, v, _, _ = self.unpack(y, n)
        A = self._bound(x, v, u, setup, violated, h, active, walls)
        out = []
        for key, g0 in start.items():
            off = min(g0, 0.)
            bodies = key[1][:1] if key[0] == "wall" else key[1]
            f_end = (g0-off)+rate[key]*h-.5*float(sum(A[i] for i in bodies))*h*h
            margin = CERT_MARGIN
            if key[0] == "collision" and g0-off >= 0. and rate[key] > 0. and \
                    self.CONTACT:
                # fix3: a disc pair leaving contact (at its own level and separating) is certified once the concave bound
                # stays above the round-off of a gap (CONTACT_GATE = 1e-11 px) instead of 1e-9 px; otherwise a pair separating
                # at ~1e-9 px/tick is uncertified on every step until its gap reaches 1e-9 px (half a tick of finest steps).
                margin = CONTACT_GATE
            if not f_end > margin:        # a contact start that is not separating has f_end <= 0 and stays open
                out.append((key, off, float(sum(A[i] for i in bodies))))
        return out

    def _crossed(self, key, state, n, off=0., strict=False):
        """Is the surface reached (gap minus the start offset <= 0) at this RK4 state? strict (a surface that starts at its own
        level and separates): only a gap strictly below the level counts; a gap equal to it is the round-off plateau of a
        separation too slow to move the centres by one ulp (fix3 end test; fix4 also probe and bisection)."""
        g = self._surfaces(state, n)[key]-off
        return g < 0. if strict else g <= 0.

    def _apply(self, key, y, n, setup, u, violated=False):
        """Event map at contact. → (new state, normal approach speed (for the non-degenerate test)).
        WALLC1: a wall impact slower than V_CONTACT of a body pressed into that wall is plastic ("wall_contact")."""
        x, v, W, D = self.unpack(y, n)
        x = x.copy(); v = v.copy()
        kind, bodies = key
        if kind == "wall":
            i, side = bodies
            axis = 0 if side < 2 else 1
            speed = abs(v[i, axis])
            if self.WALL_CONTACT and speed < V_CONTACT and self._pressed_into(key, y, n, setup, u, violated):
                return self._wall_stop(y, bodies, n, setup), speed, "wall_contact"
            v[i, axis] = -v[i, axis]
            kind = "wall"
        elif kind == "collision":
            i, j = bodies
            m = self.masses(setup)
            nrm = (x[j]-x[i])/np.hypot(*(x[j]-x[i]))
            approach = float((v[i]-v[j])@nrm)
            if self._plastic_entry(key, y, n, setup, u, violated):
                # WALLC2: a slow impact of a pressed pair is plastic (joint impulse map with the touching pairs and walls,
                # e = 0 below V_CONTACT); the pair enters the persistent contact set. The integrator goes through _event,
                # which records every pair of the joint impulse (fix1, Codex P2-2); this direct path returns the state only.
                return self._impulses(y, [key], n, setup, violated,
                                      plastic=self._plastic_set(y, n, setup, u, violated, (key[1],)))[0], approach, \
                    "contact_start"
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
            if self.DISC_CONTACT:
                ys = self.pack(x, v, W, D)
                # WALLC2 fix1 (Codex P1-1): only the persistent contacts of the state before the stop (the pressed contact set
                # and the wall contact set) take part. A partner that merely touches body i at this instant with a real
                # approach (not in the contact set) is left to its own collision event, which follows at the same time.
                pairs = self._active(y, n, u, setup, violated)
                walls = self._walls_of(self._surfaces(y, n), self._rates(y, n))
                if any(i in p for p in pairs):
                    # WALLC2: a body stopping against a disc pair: the stick test with the contact forces (_friction_solve);
                    # if it sticks, the partners lose their normal approach to it (<~1e-8 px/tick, the stop map's own
                    # resolution) by the impulse map over those contacts only, with the stuck bodies fixed, so no round-off
                    # impact cycle follows
                    a = self._friction_solve(x, v, u, setup, violated, pairs, walls)[0]
                    if a[i].any():
                        return ys, speed, "reverse"
                    fixed = tuple(b for b in range(n) if not v[b].any() and not a[b].any())
                    return self._impulses(ys, [], n, setup, violated, fixed, only=(pairs, walls), plastic=set(pairs))[0], speed, \
                        "stick"
            a_ext = self.external(x, v, u, setup)
            walls = self._walls(self.pack(x, v, W, D), n)
            if walls:
                a_ext = self._wall_reduced(a_ext, walls)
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

    def substep(self, y, u, h, setup, violated, t0, events, depth=0, edepth=0, budget=None, log=None):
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
        at h_min is stopped (v = 0, its kinetic energy booked as dissipation) at that step.

        CONTACT systems (M1): the contact set (_active) is recomputed from the state after every event; its pairs leave the event
        surfaces of the step (they are held at g = 0 by constrain() and released by it) and the step's acceleration bound grows
        by the Gauss factor (_bound). Disc pairs that touch and approach get the joint impulse of _impulses (elastic at or above
        V_CONTACT, else plastic entry into the contact set); every accepted step ends with _settle (projection of the pressed
        pairs). log (dict or None) collects the contact diagnostics of tick().

        Wall contacts (WALLC1, _walls_of): like the contact-set pairs they leave the event surfaces of the step, a slow approach
        inside the set is stopped first (_wall_stop), RK4 runs with their normal forces (constrain()), a wall that separates
        inside a step is located by halving, and the pressed ones are projected at the end of every accepted step
        (_settle_walls). With an empty wall set every operation below is the pre-WALLC1 one."""
        n = self.n_of(setup)
        budget = [0] if budget is None else budget
        remaining, t = h, t0
        while True:
            start, rate = self._surfaces(y, n), self._rates(y, n)
            deep = [k for k, g in start.items() if g < -PEN_TOL]
            if deep:
                raise RuntimeError(f"{self.name}: state penetrates {deep[0]} by {-start[deep[0]]:.3e} px")
            active = self._active(y, n, u, setup, violated)
            walls = self._walls_of(start, rate)
            g0 = {p: start[("collision", p)] for p in active}
            gw0 = {w: start[("wall", w)] for w in walls}
            closing = [("collision", p) for p in active if rate[("collision", p)] < -APPROACH_EPS]
            if closing:              # fix1, P2-1: a slow approach inside the contact set is stopped by a plastic impulse first
                # (WALLC2: bodies held by static friction take no part in such a round-off impulse)
                # (fix1, Codex P1-1: with bodies held, only the contact-set rows: a touching pair with a real approach is
                # never resolved against a held, fixed body)
                stuck = self._stuck(y, u, setup, violated, active, walls)
                y = self._impact(y, closing, n, setup, violated, t, events, budget, log, stuck,
                                 (active, walls) if stuck else None,
                                 None if self.CONTACT else self._plastic_set(y, n, setup, u, violated, active))
                continue
            closing_w = [w for w in walls if rate[("wall", w)] < -APPROACH_EPS]
            if closing_w:            # WALLC1: the same for a wall contact
                for w in closing_w:
                    self._count(budget)
                    y = self._wall_stop(y, w, n, setup)
                continue
            if active and self.FRICTION and not self.unpack(y, n)[1].any() and \
                    not self._friction_solve(*self.unpack(y, n)[:2], u, setup, violated, active, walls)[0].any():
                # WALLC2: every body at rest and held by static friction under the contact forces: deriv() is 0, so the RK4
                # step and the projection return y unchanged (the action is constant within a tick); skip them
                return y
            for pair in active:
                del start[("collision", pair)], rate[("collision", pair)]
            for w in walls:
                del start[("wall", w)], rate[("wall", w)]
            touching = [k for k, g in start.items() if g <= 0.]
            now = [k for k in touching if rate[k] < 0.]
            if now and self.CONTACT and not any(k[0] == "wall" for k in now):
                y = self._impact(y, now, n, setup, violated, t, events, budget, log)
                continue
            if now:
                for key in now:
                    if self.CONTACT and key[0] == "collision":
                        continue                              # walls first; the pair impulse follows on the next pass
                    if self._rates(y, n)[key] < 0.:           # an earlier map in this list may already have separated it
                        y = self._event(key, y, n, setup, u, violated, t, events, budget, log)
                continue
            trial = self.rk4(y, u, remaining, setup, violated, active=active, walls=walls)
            if (active or walls) and edepth < EVENT_REFINE_DEPTH and (self._separates(trial, n, active, g0)
                                                                      or self._wall_separates(trial, n, walls, gw0)):
                half = .5*remaining          # fix1, P1-1: a contact-set pair leaves the gate inside the step: locate it finer
                y = self.substep(y, u, half, setup, violated, t, events, depth, edepth+1, budget, log)
                return self.substep(y, u, remaining-half, setup, violated, t+half, events, depth, edepth+1, budget, log)
            x0, v0, _, _ = self.unpack(y, n)
            if not (np.isfinite(trial).all()
                    and self.step_resolved(x0, v0, self._bound(x0, v0, u, setup, violated, remaining, active, walls), remaining,
                                           setup)):
                if edepth < EVENT_REFINE_DEPTH:
                    half = .5*remaining
                    y = self.substep(y, u, half, setup, violated, t, events, depth, edepth+1, budget, log)
                    return self.substep(y, u, remaining-half, setup, violated, t+half, events, depth, edepth+1, budget, log)
                self._finite(trial, "at the finest step")
                raise RuntimeError(f"{self.name}: a force direction turns too fast to be resolved at the finest step "
                                   "(a spring much shorter than its motion per step is outside the model)")
            risky, stoppable = self._friction_risk(y, remaining, n, setup, u, violated, walls, active)
            if risky:
                if depth < REFINE_DEPTH:
                    half = .5*remaining
                    y = self.substep(y, u, half, setup, violated, t, events, depth+1, edepth, budget, log)
                    return self.substep(y, u, remaining-half, setup, violated, t+half, events, depth+1, edepth, budget, log)
                stops = [i for i in risky if stoppable[i]]
                if stops:          # speed <= SAFETY h_min (...) ~ 1e-8 px/tick: the body stops at the start of this step
                    for i in stops:
                        self._count(budget)
                        y, speed, kind = self._apply(("stop", (i,)), y, n, setup, u, violated)
                        if events is not None:
                            events.append((t, kind, (i,), False))
                    continue       # same remaining interval, from the stopped state
            open_ = self._uncertified(y, remaining, n, u, setup, violated, start, rate, active, walls)
            if not open_:
                return self._finish(trial, u, setup, violated, active, walls, log, g0, gw0)
            if edepth < EVENT_REFINE_DEPTH:
                half = .5*remaining
                y = self.substep(y, u, half, setup, violated, t, events, depth, edepth+1, budget, log)
                return self.substep(y, u, remaining-half, setup, violated, t+half, events, depth, edepth+1, budget, log)
            end = self._surfaces(trial, n)
            crossed = []
            for key, off, A in open_:
                # fix3/fix4: a surface that starts at its own level and separates (rate > 0) has crossed only where its gap is
                # strictly below that level, at the end state, the probe and in the bisection alike; a gap equal to it is
                # round-off (a 1e-9 px/tick separation moves the centres by less than one ulp over h_min), and taking it as a
                # contact located the event at tau = 0 with a zero impulse, repeated until the event budget raised.
                strict = start[key]-off == 0. and rate[key] > 0.
                if end[key]-off < 0. or (end[key]-off == 0. and not strict):
                    crossed.append((key, off, remaining))
                    continue
                tau = self._closest(key, y, n, remaining)
                if 0. < tau < remaining and self._crossed(key, self._finite(self.rk4(y, u, tau, setup, violated, active=active,
                                                                                     walls=walls), "probe"), n, off, strict):
                    crossed.append((key, off, tau))
                    continue
                slack = A*remaining*remaining*(.125 if key[0] == "wall" else 1.)
                if not slack <= PEN_TOL:
                    raise RuntimeError(f"{self.name}: {key} cannot be resolved at the finest step "
                                       f"(possible dip {slack:.1e} px > {PEN_TOL:.0e})")
            if not crossed:
                return self._finish(trial, u, setup, violated, active, walls, log, g0, gw0)
            best_tau, best = None, []
            for key, off, hi in crossed:
                strict = start[key]-off == 0. and rate[key] > 0.
                if not (start[key] > 0. or rate[key] > 0.):
                    raise RuntimeError(f"{self.name}: {key} resting contact (in contact and not separating) is not modelled")
                lo = 0.
                for _ in range(BISECTION):
                    mid = .5*(lo+hi)
                    if mid == lo or mid == hi:
                        break
                    if self._crossed(key, self._finite(self.rk4(y, u, mid, setup, violated, active=active, walls=walls), "bisection"),
                                     n, off, strict):
                        hi = mid
                    else:
                        lo = mid
                if best_tau is None or lo < best_tau-1e-15:
                    best_tau, best = lo, [key]
                elif abs(lo-best_tau) <= 1e-15:
                    best.append(key)
            y_before = y
            y = self._finite(self.rk4(y, u, best_tau, setup, violated, active=active, walls=walls), "event state") \
                if best_tau > 0 else y
            if active or walls:
                y = self._finish(y, u, setup, violated, active, walls, log, g0, gw0)
            pair_keys = [k for k in best if k[0] == "collision"] if self.CONTACT else []
            for key in best:
                if key in pair_keys:
                    continue
                y = self._event(key, y, n, setup, u, violated, t+best_tau, events, budget, log)
            if pair_keys:
                y = self._impact(y, pair_keys, n, setup, violated, t+best_tau, events, budget, log)
            if best_tau == 0. and np.array_equal(y, y_before):
                # fix4: an event that neither advances time nor changes the state would repeat identically
                raise RuntimeError(f"{self.name}: event {best} at tau = 0 left the state unchanged (no progress)")
            remaining -= best_tau; t += best_tau
            if remaining <= 0.:
                return y

    def _finish(self, y, u, setup, violated, active, walls, log, g0, gw0):
        """End-of-step projection: _settle (pairs only, the pre-WALLC1 path) or _settle_walls (with wall contacts)."""
        if walls:
            return self._settle_walls(y, u, setup, violated, active, walls, log, g0, gw0)
        return self._settle(y, u, setup, violated, active, log, g0) if active else y

    def _impact(self, y, keys, n, setup, violated, t, events, budget, log, fixed=(), only=None, plastic=None):
        """Joint disc-pair impulse at time t (CONTACT systems; WALLC2: contact-set approaches of friction systems, with the
        bodies held by static friction fixed) with event and loss records."""
        self._count(budget)
        y, hits, loss = self._impulses(y, keys, n, setup, violated, fixed, only, plastic)
        if events is not None:
            for pair, speed, kind, _ in hits:
                events.append((t, kind, pair, speed < V_CONTACT))
        if log is not None:
            log["impact"] = True
            if any(kind == "contact_start" for _, _, kind, _ in hits) or self.RESTITUTION != 1.:   # e = 1 impacts: round-off only
                log["losses"].append((t, tuple(p for p, *_ in hits), loss, tuple(sp for _, sp, _, _ in hits)))
        return y

    def min_gap(self, y, n):
        """Smallest disc-pair gap of a state (inf for one body)."""
        x = self.unpack(y, n)[0]
        return min((math.hypot(*(x[j]-x[i]))-2*self.RADIUS for i in range(n) for j in range(i+1, n)), default=math.inf)

    def tick(self, state, u, setup, substeps=None, record=None, tick_index=0):
        """record (CONTACT systems) also gets: contact_ticks (ticks t whose interval [t, t+1] had a contact force, an impact or a
        pair gap <= CONTACT_FLAG_GAP at a substep boundary), contact_losses [(time, pairs, kinetic energy lost)] and projection
        {count, energy, max_dx, max_dv} (the _settle corrections, not booked into D). A contact_losses entry is
        (time, pairs hit, kinetic energy lost, their approach speeds); impacts with e = 1 only are not listed (round-off).
        record (every system, WALLC1): wall_contact_ticks, ticks t with a persistent wall contact at the start of any substep of
        [t, t+1] or at its end. record (DISC_CONTACT systems, WALLC2): disc_contact_ticks, the same for a persistent disc-pair
        contact (or a plastic pair entry inside the tick)."""
        n_sub = SUBSTEPS if substeps is None else substeps
        if type(n_sub) is not int or n_sub < 1:
            raise ValueError("substeps must be a positive int")
        u = np.asarray(u, dtype=np.float64)
        violated = self.violation_active(setup, tick_index)
        h = 1./n_sub
        y = np.asarray(state, dtype=np.float64).copy()
        events = None if record is None else record.setdefault("events", [])
        log = None
        if self.CONTACT and record is not None:
            proj = record.setdefault("projection", {"count": 0, "energy": 0., "max_dx": 0., "max_dv": 0.})
            log = {"pressed": False, "impact": False, "losses": record.setdefault("contact_losses", []), "projection": proj}
            n = self.n_of(setup)
            near = self.min_gap(y, n) <= CONTACT_FLAG_GAP or bool(self._pressed(y, u, setup, violated, self._active(y, n, u, setup, violated)))
        on_wall = on_pair = False
        n_ev = len(events) if events is not None else 0
        for k in range(n_sub):
            if self.FRICTION and events is not None:
                self._note_slips(y, u, setup, tick_index+k*h, events)
            if record is not None and self.WALL_CONTACT and not on_wall:
                on_wall = bool(self._walls(y, self.n_of(setup)))
            if record is not None and self.DISC_CONTACT and not on_pair:
                on_pair = bool(self._active(y, self.n_of(setup), u, setup, violated))
            y = self.substep(y, u, h, setup, violated, tick_index+k*h, events, log=log)
            if log is not None:
                near = near or self.min_gap(y, n) <= CONTACT_FLAG_GAP
        if log is not None and (near or log["pressed"] or log["impact"]):
            record.setdefault("contact_ticks", []).append(tick_index)
        if record is not None and self.WALL_CONTACT and (on_wall or self._walls(y, self.n_of(setup))):
            record.setdefault("wall_contact_ticks", []).append(tick_index)
        if record is not None and self.DISC_CONTACT and (on_pair or self._active(y, self.n_of(setup), u, setup, violated) or any(
                e[1] in ("contact_start", "contact_impulse") for e in (events[n_ev:] if events is not None else ()))):
            record.setdefault("disc_contact_ticks", []).append(tick_index)
        return y

    def _note_slips(self, y, u, setup, t, events):
        """Record stuck bodies that start to slip at the start of this substep (event label for I2 / Q-evt)."""
        n = self.n_of(setup)
        x, v, _, _ = self.unpack(y, n)
        a_ext = self.external(x, v, u, setup)
        walls = self._walls(y, n)
        active = self._active(y, n, u, setup, False)
        if active:                                            # WALLC2: stick test with the contact forces
            a = self._friction_solve(x, v, u, setup, False, active, walls)[0]
            slips = [i for i in range(n) if not v[i].any() and a[i].any()]
        else:
            if walls:
                a_ext = self._wall_reduced(a_ext, walls)          # WALLC1: the wall carries the normal part
            mu_s = self.mu_s(setup)
            slips = [i for i in range(n) if not v[i].any() and np.hypot(*a_ext[i]) > mu_s[i]]
        for i in slips:
            if not events or events[-1][:3] != (t, "slip", (i,)):
                events.append((t, "slip", (i,), False))

    @staticmethod
    def wall_in_window(truth, t0, T) -> bool:
        """Does [t0, t0+T) have a wall impact, a plastic wall entry or a persistent wall contact (WALLC1)?"""
        return (any(t0 <= e[0] < t0+T and e[1] in ("wall", "wall_contact") for e in truth["events"])
                or any(t0 <= t < t0+T for t in truth.get("wall_contact_ticks", ())))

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
            walls = self._walls(states[f], n)              # WALLC1 fix1 (Codex P2-3): the force law the integrator used
            viol = self.violation_active(setup, int(t))
            active = self._active(states[f], n, ut, setup, viol) if self.DISC_CONTACT else ()     # WALLC2: friction solved with the pairs
            if active:
                tf = self._solve(x, v, ut, setup, viol, active, walls)[4]
            else:
                tf = (self.accel_walls(x, v, ut, setup, viol, walls) if walls else self.accel(x, v, ut, setup, viol))[3]
            terms.append({k: np.asarray(val).tolist() for k, val in tf.items()})
        E = self.energy(states, setup)
        return {"ticks": ticks, "u": u, "states": states, "terms": terms, "kinetic": self.kinetic(states, setup), "energy": E,
                "work": states[:, 4*n], "dissipation": states[:, 4*n+1], "momentum": self.momentum(states, setup),
                "angular_momentum": self.angular_momentum(states, setup), "events": rec.get("events", []),
                "params": dict(setup.params), "meta": dict(setup.meta), "E_scale": self.energy_scale(states[0], setup),
                **({"wall_contact_ticks": list(rec["wall_contact_ticks"])} if rec.get("wall_contact_ticks") else {}),
                **({"disc_contact_ticks": list(rec["disc_contact_ticks"])} if rec.get("disc_contact_ticks") else {}),
                **({"contact_ticks": list(rec.get("contact_ticks", [])), "contact_losses": list(rec.get("contact_losses", [])),
                    "projection": dict(rec.get("projection", {"count": 0, "energy": 0., "max_dx": 0., "max_dv": 0.}))}
                   if self.CONTACT else {})}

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
    # braced pentagon (extrapolation topology, v1.3b): the five sides plus the five diagonals, every disc pair springed, so the
    # net is rigid (the bare five-ring has two zero-stiffness modes whose collapse made non-adjacent discs collide)
    "pentagon": ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2), (1, 3), (2, 4), (3, 0), (4, 1)),
}


class OscillatorNet(DiscSystem):
    """m_i x_i'' = sum_j k_ij (|x_j - x_i| - l_ij) e_ij - c_i x_i' + delta_{i0} F0 u   (free-floating, visible springs).
    Coefficients per trajectory (DSET1 range freeze, spec §3.2 I1b fix): m_i per body (log U[0.5, 2], extrap [2, 3]); one
    stiffness k shared by every spring (log U[k_a/2, 4 k_a], extrap [4 k_a, 5 k_a]); one damping rate gamma = c_i / m_i shared
    by every body (35 % exactly 0, else U[0, 0.4] / tick). Per-spring / per-body k and gamma failed I1b: changing one of them
    moves one body or one spring, and the body-normalised RMS dilutes it below 2.2 f. Template lengths are drawn from
    U[54, 90] px (v1.3b; v1.3: U[36, 60]) and are geometry (stream 0); every spring's rest length is the distance of its two
    template vertices: dumbbell, triangle and quad sides are the drawn lengths, the jittered pentagon's sides and diagonals are
    computed from its vertices (diagonals above 90 px, e.g. 74-130 px over pentagon id 5). Initial offsets <= 16 px.
    Identifiable: free oscillation fixes only M^-1 K; the known force on body 0 fixes m0 and with it everything, so mass claims
    are judged only on windows whose context contains a non-zero action."""
    name = "oscillator_net"
    encoding = "pair"
    RADIUS = 9.
    NMAX = 5
    COLLIDE = True              # dataset v1.3 (r10 §5 F1): discs no longer pass through each other
    CONTACT = True
    F0 = 2.
    DISPLACEMENT = 16.          # px: initial offset of each body from its template position (uniform in a disc)
    # v1.3b geometry (2026-12-17, Jerry: M1 learns springs, so discs should not meet): every rest length and the pentagon jitter
    # are 1.5 times the v1.3 values (template lengths U[36, 60] -> U[54, 90], jitter +-3 -> +-4.5 px); disc radius, the offset
    # sampling range, force gain and coefficients are unchanged, and so is the linearised stiffness of the training topologies
    # (small-amplitude modes); finite offsets stretch the longer springs differently (a +-16 px perpendicular offset stretches a
    # 36 px spring by 12.2 px, a 54 px one by 8.8 px), so extensions, forces and nonlinear trajectories are not invariant; the
    # initial spin keeps its angular velocity U[-0.05, 0.05], so its linear velocities grow 1.5x
    # with the size (S6 step p95 8.27 -> 8.32 px on the training dry run); the centre
    # range shrinks from [96, 160] to [112, 144] so that the largest braced pentagon starts inside the walls
    REST_LENGTH = (54., 90.)    # px, template length sampling range (five draws; the pentagon uses the first as its side)
    JITTER = 4.5                # px, pentagon vertex jitter (uniform per coordinate)
    CENTER = (112., 144.)       # px, template centre (uniform per coordinate)
    TOPOLOGIES = TOPOLOGIES     # topology -> springs (class attribute so a test can rebuild the v1.3 five-ring)
    INIT_GAP = 1.               # px: smallest disc gap of an initial state (v1.3; offsets are halved until it holds)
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
        "time_reversal": {"status": "exact only for gamma = 0, u = 0 and no plastic contact entry (a disc-pair approach below "
                                    "V_CONTACT = 0.05 px/tick ends in persistent contact and is irreversible; windows whose "
                                    "truth()['contact_losses'] has an entry are outside)", "action": "u -> u (zero)"}}
    WRONG_LAWS = {"massless": "ignore the mass: a = F0 u on body 0", "uncoupled": "k_ij = 0", "undamped": "c_i = 0"}
    LAWS = ("L1", "L2", "L3", "L4", "L5", "L8", "L10", "L11")
    # Data spec v1.4 (Jerry 2026-12-17 15:23 UTC card, option B "damping upper end 0.4 -> 0.1"): every push must move the scene
    # by 3 sigma on the endpoint corner (all masses 2, k = 4 k_a, gamma at its upper end). At gamma = 0.4 a pushed disc stops
    # within 2.5 ticks and moves only ~ impulse / (m gamma); with gamma <= 0.1 pushes of 6 ticks and more pass at sigma 1.2.
    # Only the training range of gamma changes (same uniforms: gamma_v14 = gamma_v13 / 4, the 35 % zero subset unchanged);
    # masses, k, F0, geometry as v1.3b. v1.3 (the class default) stays bit-identical.
    V14_GAMMA_HI = .1

    @classmethod
    def v14(cls) -> "OscillatorNet":
        """The data spec v1.4 M1 model: gamma ~ 35 % exactly 0, else U[0, V14_GAMMA_HI]; everything else as the class."""
        m = cls()
        g = cls.COEFS["gamma"]
        m.COEFS = {**cls.COEFS, "gamma": Coef(g.lo, cls.V14_GAMMA_HI, g.ext_lo, g.ext_hi, log=g.log, p_zero=g.p_zero,
                                               term=g.term, unit=g.unit)}
        m.protocol = "v1.4"
        return m

    protocol = "v1.3"

    def n_bodies(self, geometry):
        return len(geometry["rest"])

    def geometry(self, trajectory_id, shape):
        """Stream 0, fixed consumption order (independent of shape and coefficients): topology coin, five side lengths,
        pentagon jitter, rotation, centre, five displacements, spin. → topology, rest positions, edges, rest lengths, initial draw."""
        g = core.rng(self.name, trajectory_id, core.STREAM_INIT)
        coin = g.random()
        L = g.uniform(*self.REST_LENGTH, 5)
        jitter = g.uniform(-self.JITTER, self.JITTER, (5, 2))
        theta = g.uniform(0., 2*math.pi)
        center = g.uniform(*self.CENTER, 2)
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
        edges = self.TOPOLOGIES[topo]
        lengths = np.array([np.hypot(*(rest[j]-rest[i])) for i, j in edges])
        n = len(rest)
        disp = np.stack((rad*np.cos(ang), rad*np.sin(ang)), -1)[:n]
        rel = rest-rest.mean(0)
        v0 = omega*np.stack((-rel[:, 1], rel[:, 0]), -1)       # rigid spin about the geometric centroid
        # v1.3 (discs collide): offsets that would start two discs overlapping (or closer than INIT_GAP) are halved until clear;
        # no extra draw, so every other trajectory keeps its initial state bit for bit
        scale = 1.
        for scale in (1., .5, .25, .125, 0.):
            x0 = rest+scale*disp
            if min(math.hypot(*(x0[j]-x0[i])) for i in range(n) for j in range(i+1, n)) >= 2*self.RADIUS+self.INIT_GAP:
                break
        return {"topology": topo, "rest": rest, "edges": edges, "lengths": lengths, "x0": x0, "v0": v0, "offset_scale": scale}

    def initial(self, setup):
        geo = setup.geometry
        return self.pack(geo["x0"], geo["v0"], 0., 0.)

    def external(self, x, v, u, setup):
        n = len(x); m = self.masses(setup)
        a = np.zeros((n, 2)); a[0] = self.F0*np.asarray(u)/m[0]
        return a

    def effective_masses(self, setup, violated=False):
        m = self.masses(setup).copy()
        viol = self.violation(setup) if violated else None
        if viol is not None and viol["op"] == "V3":
            m[0] = m[0]*(1.+viol["dose"])
        return m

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

    def accel_bound(self, x, v, u, setup, violated, h, contact=1.):
        """|a_i| <= sum over its springs of k' (| |d0| - L | + 2 V h) / m_i + |gamma'| V + F0 |u| / m_0, with every speed
        below V = max|v0| + A h on the step (a distance changes by at most 2 V h). Solving the linear inequality for the
        common bound A: A = (P + Q max|v0|) / (1 - Q h). k', gamma', m as under the active violation operator.
        contact = c >= 1 (persistent contacts, DiscSystem._bound): the constrained accelerations are at most c times the free
        bound, so A = c (P + Q max|v0|) / (1 - c Q h)."""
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
        if contact*q*h >= .5:
            return np.full(n, np.inf)
        return np.full(n, contact*(float(P.max())+q*float(np.hypot(*v.T).max()))/(1.-contact*q*h))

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

    # —— contact labels (r10 §5 F1: "pure spring" and "with contact" pieces are labelled apart) ——
    @staticmethod
    def contact_ticks(truth) -> np.ndarray:
        """bool [H]: tick interval [t, t+1] (t = 0..H-1) has a contact (normal force > 0, an impact, or a pair gap
        <= CONTACT_FLAG_GAP px at a substep boundary)."""
        out = np.zeros(len(truth["u"]), dtype=bool)
        for t in truth["contact_ticks"]:
            if 0 <= t < len(out):
                out[t] = True
        return out

    @classmethod
    def window_has_contact(cls, truth, a: int, b: int) -> bool:
        """Does any tick interval of [a, b) (in ticks) have a contact? The prehistory tick -1 belongs to a window starting at 0."""
        flags = cls.contact_ticks(truth)
        return bool(flags[max(a, 0):b].any() or (a <= 0 and -1 in truth["contact_ticks"]))

    def applicability(self, truth, t0, T) -> dict:
        """Per-law applicability of the window [t0, t0+T] (spec §3.6 item 7). Walls break L3/L4/L10; L1/L4/L8/L10 need u = 0;
        L2 needs a non-zero action; L5 (energy conservation proper) needs gamma = 0 for all bodies.
        Disc contacts (v1.3) are internal central forces: L1, L3, L4, L10, L11 still hold; they break L2 (response of body 0
        alone), L8 (normal modes) and, through the plastic entries, L5."""
        u = truth["u"][t0:t0+T]
        walls = self.wall_in_window(truth, t0, T)
        contact = self.window_has_contact(truth, t0, t0+T)
        free = not np.any(u)
        undamped = truth["params"]["gamma"] == 0.
        return {"L1": free and not walls, "L2": bool(np.any(u)) and not walls and not contact, "L3": not walls,
                "L4": free and not walls, "L5": undamped and not walls and not contact, "L8": free and not walls and not contact,
                "L10": free and not walls, "L11": not walls}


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
    DISC_CONTACT = True         # WALLC2: slow impacts of a pressed disc pair end in persistent contact (DiscSystem)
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

    def accel_bound(self, x, v, u, setup, violated, h, contact=1.):
        """|a_i| <= |a_ext,i| + gamma V_i + friction_i + |V1 dose|, with V_i <= |v0_i| + A_i h; a_ext is constant on the
        step; friction <= mu_k (times max(1, |dose|) under V3; static friction only cancels a_ext).
        contact = c > 1 (WALLC2, persistent disc-pair contacts, DiscSystem._bound): the constrained accelerations are at most c
        times the largest free bound (_friction_solve's Phi(a) <= Phi(0) gives sum m |a - a_free|^2 <= sum m |a_free|^2; a
        body at rest has |a_free| = |a_ext|), with every speed below max|v0| + A h: A = c (P + gamma max|v0|) / (1 - c gamma h),
        P = max(|a_ext| + friction + |V1 dose|)."""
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
        if contact != 1.:
            if contact*gamma*h >= .5:
                return np.full(n, np.inf)
            return np.full(n, contact*(float((a_ext+fr+extra).max())+gamma*float(np.hypot(*v.T).max()))/(1.-contact*gamma*h))
        if gamma*h >= .5:
            return np.full(n, np.inf)
        return (a_ext+gamma*np.hypot(*v.T)+fr+extra)/(1.-gamma*h)

    def accel_walls(self, x, v, u, setup, violated, walls):
        return self.accel(x, v, u, setup, violated, walls)

    def accel(self, x, v, u, setup, violated=False, walls=()):
        """walls (WALLC1): wall contacts (body, side); a body at rest there is tested for static friction, and starts to slip,
        with the applied force without its component into the wall (the wall carries it)."""
        n = len(x); m = self.masses(setup)
        gamma = np.full(n, setup.params["gamma"])
        mu_k, mu_s = self.mu_k(setup), self.mu_s(setup)
        a_ext = self.external(x, v, u, setup, violated)
        a_app = self._wall_reduced(a_ext, walls) if walls else a_ext
        viol = self.violation(setup) if violated else None
        a = np.zeros((n, 2)); fric = np.zeros((n, 2)); drag = -gamma[:, None]*v
        p_diss = 0.
        for i in range(n):
            s = math.hypot(v[i, 0], v[i, 1])
            if s == 0.:
                ae = math.hypot(a_app[i, 0], a_app[i, 1])
                if ae <= mu_s[i]:
                    fric[i] = -a_app[i]                       # static friction balances (no work)
                else:
                    fric[i] = -mu_k[i]*a_app[i]/ae             # slip starts along the net applied force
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
        contacts = any(t0 <= e[0] < t0+T and e[1] in ("collision", "contact_start", "contact_impulse") for e in truth["events"]) \
            or self.wall_in_window(truth, t0, T) or any(t0 <= t < t0+T for t in truth.get("disc_contact_ticks", ()))
        p = truth["params"]
        return {"L1": not np.any(u) and p["mu"] == 0. and p["gamma"] == 0. and not contacts,
                "L2": bool(np.any(u)) and not contacts, "L13": p["mode"] == "gravity" and not contacts,
                "friction": p["mu"] > 0. and not contacts, "impulse": not contacts,
                "superposition": p["mu"] == 0. and not contacts}


MODELS = {m.name: m for m in (OscillatorNet(), ForcedBodies())}
assert tuple(MODELS) == core.IMPLEMENTED[:2]          # M3 lives in physlaw.collisions
for _m in MODELS.values():
    core.check_table(_m.COEFS, _m.COMBOS)

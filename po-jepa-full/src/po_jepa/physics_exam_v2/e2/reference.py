"""SAR (coordinate-observation, simulator-assisted reference) and the known-form classical fit (supplementary 3.4, 3.5;
PR 12.3; protocol r3 2.2-2.7).

Latent vector z of a window = the generator's coefficients (model COEFS; PRAND_V14 for the Stage 1 scenes; positive
coefficients on the log scale) and the continuable state at the context start s-32 restricted to its dynamical entries
(`latent_index`: positions, velocities and, for C5, orientations and spins; never the work / dissipation accumulators).

Prior [自定, deviation recorded in docs/segments/E2.md]: the joint distribution the generator induces on z, represented by
a Gaussian kernel density (Scott bandwidth, diagonal) over fresh generator draws: trajectories with ids PRIOR_IDS of the
same visible group (accepted generations, so the population is the dataset's), their coefficients and their state at tick
s-32. The registered size is 1e5 draws (supplementary 3.4); PRIOR_DRAWS below is what this stage can afford and is
reported in every record. Zero-atom coefficients are smoothed by the kernel and clipped at their lower physical bound.

SAR: annealed SMC with Budget.particles particles; tempered likelihood beta in [0, 1] of the 33 context readings under the
observation model (obsmodel.ObsModel.log_likelihood); the next beta keeps ESS >= SAR_ESS * M (bisection); multinomial
resampling; SAR_MH_STEPS Gaussian random-walk Metropolis-Hastings moves per stage with covariance (2.38^2 / d) times the
particle covariance, target = prior KDE x likelihood^beta. Each particle is simulated through the context with the known
context actions by the scene's own integrator (scenes.Generator.advance with coefficient override); integrator refusals
get zero weight. Prediction: per particle, continue from its state at s with the own actions u and the donor u' for H
ticks; x_hat(u) = geometric median of particle positions at s+H (and s+H-1, for the two-frame rendering); Delta_hat =
geometric median of per-particle differences x_p(u') - x_p(u); counterfactual point = x_hat(u) + Delta_hat.

Known-form fit: bounded trust-region least squares (scipy least_squares, method trf) of the same simulator over z within
the prior support (min / max of the prior draws), residuals = context readings minus simulated positions divided by the
observation model's per-coordinate sigma; initialisations = prior mean and two prior draws (KF_SEED); at most
Budget.kf_max_iter evaluations per initialisation; best context residual kept; no converged fit -> constant velocity and
the window is counted as "known-form fit failed". [自定: the "equation form" is the generator's own equations, i.e. the
true form with free coefficients and start state; stronger than the hand-written forms sketched in 3.5.]
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import constants as C
from .scenes import Generator

PRIOR_IDS = range(50000, 60000)          # [自定] fresh generator draws (outside every registered block)
LOG_FLOOR = 1e-6


def latent_index(gen: Generator, n: int, width: int) -> np.ndarray:
    name = gen.name
    if name in ("pendulum", "double_well"):
        return np.arange(width)
    if name == "bouncing_balls":
        return np.arange(4*n)
    if name == "fixed_axis_wheel":
        return np.arange(2)
    if name == "rolling_incline":
        return np.arange(4)
    if name == "unequal_collisions":
        return np.concatenate([np.arange(4*n), np.arange(4*n+2, 6*n+2)])
    return np.arange(4*n)                 # disc systems: positions, velocities (then W, D accumulators)


def coefficient_names(gen: Generator, T) -> tuple:
    if gen.legacy:
        return tuple(sorted(T.coefficients))
    return tuple(sorted(k for k in gen.model.COEFS if k in T.coefficients))


@dataclass
class Prior:
    group: str
    start: int                     # context start tick s-32
    names: tuple                   # coefficient names
    log_mask: np.ndarray           # [k] coefficient on the log scale
    centres: np.ndarray            # [P, d] (coefficients transformed, then latent state)
    bandwidth: np.ndarray          # [d]
    lo: np.ndarray
    hi: np.ndarray
    record: dict = field(default_factory=dict)

    @property
    def k(self):
        return len(self.names)

    def sample(self, m, rng):
        i = rng.integers(len(self.centres), size=m)
        return self.centres[i]+rng.standard_normal((m, self.centres.shape[1]))*self.bandwidth

    def logpdf(self, z):
        z = np.atleast_2d(z)
        d = (z[:, None, :]-self.centres[None])/self.bandwidth
        a = -.5*(d**2).sum(-1)
        mx = a.max(1, keepdims=True)
        return (mx[:, 0]+np.log(np.exp(a-mx).mean(1)))-np.log(self.bandwidth).sum()

    def coefficients(self, z):
        c = np.asarray(z[:self.k], np.float64).copy()
        c[self.log_mask] = np.exp(c[self.log_mask])
        c = np.clip(c, self.lo[:self.k], self.hi[:self.k])
        return {n: float(v) for n, v in zip(self.names, c)}


def fresh_ids(gen: Generator, group: str, count: int, scan: int = 4000):
    out = []
    for tid in PRIOR_IDS:
        if len(out) >= count or tid >= PRIOR_IDS.start+scan:
            break
        try:
            if gen.traj(tid).group == group:
                out.append(tid)
        except (RuntimeError, ValueError):
            continue
    if len(out) < count:                        # review E2-fix1 F4: never return fewer draws than requested
        raise ValueError(f"fresh_ids: only {len(out)} of {count} prior ids of group {group} in the first {scan} ids of "
                         f"PRIOR_IDS {PRIOR_IDS.start}-{PRIOR_IDS.stop-1}; a larger budget needs a registered id block")
    return out


def build_prior(gen: Generator, group: str, start: int, ids) -> Prior:
    T0 = gen.traj(ids[0])
    names = coefficient_names(gen, T0)
    li = latent_index(gen, T0.n_bodies, T0.states.shape[1])
    rows, logm = [], None
    for tid in ids:
        T = gen.traj(tid)
        c = np.array([T.coefficients[n] for n in names], np.float64)
        if logm is None:
            logm = np.array([all(gen.traj(t).coefficients[n] > 0 for t in ids) for n in names], bool)
        cz = c.copy(); cz[logm] = np.log(np.maximum(c[logm], LOG_FLOOR))
        rows.append(np.concatenate([cz, T.states[start, li]]))
    Z = np.asarray(rows)
    P, d = Z.shape
    sd = Z.std(0)
    bw = np.maximum(sd*P**(-1./(d+4)), 1e-6*np.maximum(np.abs(Z).mean(0), 1.))
    raw = np.array([[gen.traj(t).coefficients[n] for n in names] for t in ids], np.float64)
    lo = np.concatenate([raw.min(0), np.full(len(li), -np.inf)]); hi = np.concatenate([raw.max(0), np.full(len(li), np.inf)])
    return Prior(group, start, names, logm, Z, bw, lo, hi, {"draws": int(P), "dim": int(d), "latent_index": li.tolist()})


def _simulate(gen: Generator, tid: int, prior: Prior, z, actions, start_tick: int):
    """Latent z at start_tick -> states [len(actions)+1, D] (None on integrator refusal)."""
    T = gen.traj(tid)
    li = np.asarray(prior.record["latent_index"])
    q = T.states[start_tick].copy()
    q[li] = z[prior.k:]
    try:
        st = gen.advance(tid, start_tick, actions, params=prior.coefficients(z), state=q)
    except (RuntimeError, ValueError, FloatingPointError, AssertionError):
        return None
    return st if np.isfinite(st).all() else None


def geometric_median(X, iters=1000, tol=1e-7):
    """Geometric median of the rows of X: Weiszfeld iterations with the Vardi-Zhang step at a sample point. An iterate
    that coincides with eta sample points stops there only if ||R|| <= eta (R = sum of the unit vectors towards the
    other points: the subgradient optimality condition); otherwise it moves to (1 - eta/r) T(y) + (eta/r) y."""
    X = np.asarray(X, np.float64).reshape(len(X), -1)
    y = np.median(X, 0)
    for _ in range(iters):
        d = np.linalg.norm(X-y, axis=1)
        at = d < 1e-12
        if at.all():
            return y
        w = 1./d[~at]
        T = (w[:, None]*X[~at]).sum(0)/w.sum()
        eta = int(at.sum())
        if eta:
            r = float(np.linalg.norm((w[:, None]*(X[~at]-y)).sum(0)))
            if r <= eta:
                return X[np.flatnonzero(at)[0]].copy()
            y2 = (1.-eta/r)*T+(eta/r)*y
        else:
            y2 = T
        if np.linalg.norm(y2-y) < tol:
            return y2
        y = y2
    return y


def endpoint_median(A):
    """[particles, 2, N, 2] -> [2, N, 2]: geometric median over the particles separately for each tick (s+H-1, s+H),
    in the stacked body coordinates of that tick (review E2-1 item 6: not jointly over the two ticks)."""
    A = np.asarray(A, np.float64)
    return np.stack([geometric_median(A[:, j]).reshape(A.shape[2:]) for j in range(A.shape[1])])


@dataclass
class RefPrediction:
    own: np.ndarray                 # [2, N, 2] positions at s+H-1, s+H under u
    cf: np.ndarray | None           # [2, N, 2] under u' (None without donor)
    delta_unrendered: np.ndarray | None
    info: dict


def sar(gen: Generator, tid: int, s: int, H: int, read_ctx, obs, prior: Prior, u_cf, budget, rng) -> RefPrediction:
    """read_ctx [33, N, 2] R1 readings of ticks s-32..s; u_cf [H, 2] donor actions or None."""
    T = gen.traj(tid)
    M = budget.particles
    t0 = s-C.CONTEXT
    u_ctx = T.u[t0:s]
    Z = prior.sample(M, rng)

    def path(z):
        st = _simulate(gen, tid, prior, z, u_ctx, t0)
        return None if st is None else st

    paths = [path(z) for z in Z]

    def loglik(paths):
        out = np.full(len(paths), -np.inf)
        ok = [i for i, p in enumerate(paths) if p is not None]
        if ok:
            pos = np.stack([gen.positions(tid, paths[i]) for i in ok])
            out[ok] = obs.log_likelihood(read_ctx, pos)
        return out

    ll = loglik(paths)
    beta, logw, stages, moves_acc = 0., np.zeros(M), 0, []
    while beta < 1.:
        def ess(b):
            lw = np.where(np.isfinite(ll), (b-beta)*ll, -np.inf)+logw
            if not np.isfinite(lw).any():
                return 0.
            w = np.exp(lw-lw.max()); w /= w.sum()
            return 1./(w**2).sum()
        if ess(1.) >= C.SAR_ESS*M:
            nb = 1.
        else:
            lo, hi = beta, 1.
            for _ in range(40):
                mid = (lo+hi)/2
                lo, hi = (mid, hi) if ess(mid) >= C.SAR_ESS*M else (lo, mid)
            nb = max(lo, beta+1e-6)
        lw = np.where(np.isfinite(ll), (nb-beta)*ll, -np.inf)+logw
        if not np.isfinite(lw).any():
            return _fallback(T, s, H, read_ctx, u_cf, {"status": "all particles invalid"})
        w = np.exp(lw-lw.max()); w /= w.sum()
        idx = rng.choice(M, M, p=w)
        Z, ll, paths = Z[idx], ll[idx], [paths[i] for i in idx]
        logw = np.zeros(M)
        beta = nb; stages += 1
        cov = np.cov(Z.T)+1e-9*np.eye(Z.shape[1])
        L = np.linalg.cholesky(cov*(2.38**2/Z.shape[1]))
        lp = prior.logpdf(Z)
        for _ in range(C.SAR_MH_STEPS):
            prop = Z+(rng.standard_normal(Z.shape)@L.T)
            pp = [path(z) for z in prop]
            lp2, ll2 = prior.logpdf(prop), loglik(pp)
            acc = np.log(rng.uniform(size=M)) < (lp2+beta*np.where(np.isfinite(ll2), ll2, -np.inf))-(lp+beta*ll)
            acc &= np.isfinite(ll2)
            Z[acc], lp[acc], ll[acc] = prop[acc], lp2[acc], ll2[acc]
            paths = [pp[i] if acc[i] else paths[i] for i in range(M)]
            moves_acc.append(float(acc.mean()))
        if stages > 60:
            break
    own, cf = [], []
    for z, p in zip(Z, paths):
        if p is None:
            continue
        par = prior.coefficients(z)
        try:
            so = gen.advance(tid, s, T.u[s:s+H], state=p[-1], params=par)
            po = gen.positions(tid, so[-2:])
            pc = None
            if u_cf is not None:
                sc = gen.advance(tid, s, u_cf, state=p[-1], params=par)
                pc = gen.positions(tid, sc[-2:])
        except (RuntimeError, ValueError, FloatingPointError, AssertionError):
            continue
        own.append(po); cf.append(pc)
    if not own:
        return _fallback(T, s, H, read_ctx, u_cf, {"status": "no particle could be continued"})
    own = np.stack(own)
    x_hat = endpoint_median(own)
    info = {"status": "ok", "stages": stages, "particles": M, "mh_acceptance": float(np.mean(moves_acc)) if moves_acc else None,
            "continued": int(len(own))}
    if beta < 1.:                               # stage cap reached before the posterior (review E2-1 item 6)
        info.update(status=f"tempering incomplete (beta {beta:.4g} after {stages} stages)", reference_invalid=True)
    if u_cf is None:
        return RefPrediction(x_hat, None, None, info)
    D = np.stack([c-o for c, o in zip(cf, own)])
    delta = endpoint_median(D)
    return RefPrediction(x_hat, x_hat+delta, delta, info)


def _fallback(T, s, H, read_ctx, u_cf, info):
    c = np.asarray(read_ctx)
    v = c[-1]-c[-2]
    own = np.stack([c[-1]+(H-1)*v, c[-1]+H*v])
    return RefPrediction(own, None if u_cf is None else own.copy(), None, {**info, "reference_invalid": True})


def known_form(gen: Generator, tid: int, s: int, H: int, read_ctx, obs, prior: Prior, u_cf, budget, rng) -> RefPrediction:
    from scipy.optimize import least_squares
    T = gen.traj(tid)
    t0 = s-C.CONTEXT
    u_ctx = T.u[t0:s]
    sig = obs.sigma_coord
    read = np.asarray(read_ctx, np.float64)
    lo = prior.centres.min(0)-3*prior.bandwidth; hi = prior.centres.max(0)+3*prior.bandwidth
    big = 1e3

    def resid(z):
        st = _simulate(gen, tid, prior, z, u_ctx, t0)
        if st is None:
            return np.full(read.size, big)
        return ((gen.positions(tid, st)-read)/sig).ravel()
    inits = [prior.centres.mean(0)]+[prior.sample(1, np.random.default_rng([C.KF_SEED, int(tid), s, H, k]))[0]
                                     for k in range(C.KF_STARTS-1)]
    best = None
    for z0 in inits:
        z0 = np.clip(z0, lo+1e-9*(hi-lo), hi-1e-9*(hi-lo))
        try:
            r = least_squares(resid, z0, bounds=(lo, hi), method="trf", max_nfev=budget.kf_max_iter)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if r.status > 0 and (best is None or r.cost < best.cost):
            best = r
    if best is None:
        out = _fallback(T, s, H, read, u_cf, {"status": "known-form fit failed"})
        out.info["kf_failed"] = True
        return out
    z = best.x
    sim = _simulate(gen, tid, prior, z, u_ctx, t0)
    try:
        if sim is None:
            raise ValueError("best fit is outside the integrator's domain")
        st_s = sim[-1]
        so = gen.advance(tid, s, T.u[s:s+H], state=st_s, params=prior.coefficients(z))
        own = gen.positions(tid, so[-2:])
        cf = None
        if u_cf is not None:
            sc = gen.advance(tid, s, u_cf, state=st_s, params=prior.coefficients(z))
            cf = gen.positions(tid, sc[-2:])
    except (RuntimeError, ValueError, FloatingPointError, AssertionError) as e:
        out = _fallback(T, s, H, read, u_cf, {"status": f"known-form fit failed ({e})"})
        out.info["kf_failed"] = True
        return out
    return RefPrediction(own, cf, None if cf is None else cf-own,
                         {"status": "ok", "cost": float(best.cost), "nfev": int(best.nfev), "kf_failed": False})

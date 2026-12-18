"""I0 simulation-certification tools (spec v1.0 §3.2, I0 row) and the shared statistics helpers of the scans.

Errors are always absolute or divided by a pre-declared physical scale (energy: E_scale = initial kinetic energy plus the
absolute values of every potential term; position: pixels; fields: field RMS), never by a quantity that can approach zero.
Distribution checks use the one- or two-sample KS distance plus the DKW bound (95 %): pass when KS + half-width <= delta;
"p > 0.01" is never a pass criterion.
"""
import math

import numpy as np

# provisional I0 targets (spec §3.2 [提议]); each system card may tighten them, P7 freezes them
ANALYTIC_TOL = 1e-6            # analytic-reference error / scale
HALVING_POSITION_PX = .05      # step-halving: position change within 32 ticks (pixels)
CONSERVATION_DRIFT = 1e-8      # conserved-quantity drift / E_scale (symplectic or event-driven)
BUDGET_CLOSURE = 1e-6          # energy budget (dE - work + dissipation) / E_scale
EVENT_TIME_TOL = .01           # ticks, non-degenerate events
NONDEGENERATE_SPEED = .05      # pixels / tick normal approach speed
NONDEGENERATE_GAP = .1         # ticks between events
KS_DELTA = .01
ROUNDOFF = 1e-10               # pixels: differences below this are floating-point noise (no order is measured from them)


def relative_error(x, ref, scale: float) -> float:
    if not scale > 0:
        raise ValueError("scale must be a positive pre-declared physical scale")
    return float(np.max(np.abs(np.asarray(x, dtype=np.float64)-np.asarray(ref, dtype=np.float64)))/scale)


def convergence(runs: dict) -> dict:
    """runs: {substeps n: trajectory array} for n, 2n, 4n. Differences e1 = |x_n - x_2n|, e2 = |x_2n - x_4n| (max norm);
    measured order = log2(e1 / e2). The halving gate uses e2 (the production step against its half)."""
    ns = sorted(runs)
    if len(ns) != 3 or ns[1] != 2*ns[0] or ns[2] != 2*ns[1]:
        raise ValueError("need runs at n, 2n, 4n substeps")
    a, b, c = (np.asarray(runs[n], dtype=np.float64) for n in ns)
    e1 = float(np.max(np.abs(a-b))); e2 = float(np.max(np.abs(b-c)))
    # below ~1e-10 px the differences are round-off and the ratio says nothing about the scheme's order
    order = math.log2(e1/e2) if e1 > ROUNDOFF and e2 > ROUNDOFF else None
    return {"substeps": ns, "diff_n_2n": e1, "diff_2n_4n": e2, "order": order}


def energy_budget(E, W, D, E_scale: float) -> dict:
    """Budget residual r(t) = (E(t) - E(0)) - (W(t) - W(0)) + (D(t) - D(0)), W = work by the action, D = dissipated energy.
    Returns max |r| / E_scale and the drift of E alone (meaningful only on conservative sub-sets)."""
    E = np.asarray(E, dtype=np.float64); W = np.asarray(W, dtype=np.float64); D = np.asarray(D, dtype=np.float64)
    if not E_scale > 0:
        raise ValueError("E_scale must be positive")
    r = (E-E[0])-(W-W[0])+(D-D[0])
    return {"budget_residual": float(np.max(np.abs(r))/E_scale), "energy_drift": float(np.max(np.abs(E-E[0]))/E_scale)}


def match_events(events, reference, tol: float = EVENT_TIME_TOL) -> dict:
    """events / reference: lists of (time_ticks, kind, bodies, degenerate). Non-degenerate reference events must all be found
    (same kind and bodies) within tol; returns the detection rate, the worst timing error and the degenerate share."""
    ref = [e for e in reference if not e[3]]
    found, worst = 0, 0.
    used = set()
    for t, kind, bodies, _ in ref:
        best = None
        for j, (t2, k2, b2, _) in enumerate(events):
            if j in used or k2 != kind or tuple(b2) != tuple(bodies):
                continue
            if best is None or abs(t2-t) < abs(events[best][0]-t):
                best = j
        if best is not None and abs(events[best][0]-t) <= tol:
            used.add(best); found += 1; worst = max(worst, abs(events[best][0]-t))
    n_all = len(reference)
    return {"nondegenerate": len(ref), "detected": found, "rate": found/len(ref) if ref else 1., "worst_time_error": worst,
            "degenerate_share": (n_all-len(ref))/n_all if n_all else 0.}


def dkw_halfwidth(n: int, alpha: float = .05) -> float:
    """Dvoretzky–Kiefer–Wolfowitz: P(sup|F_n - F| > eps) <= 2 exp(-2 n eps^2) → eps = sqrt(ln(2/alpha) / (2n))."""
    return math.sqrt(math.log(2./alpha)/(2.*n))


def ks_one_sample(samples, cdf) -> float:
    x = np.sort(np.asarray(samples, dtype=np.float64)); n = x.size
    F = cdf(x)
    return float(max(np.max(np.arange(1, n+1)/n-F), np.max(F-np.arange(n)/n)))


def ks_two_sample(a, b) -> float:
    a = np.sort(np.asarray(a, dtype=np.float64).ravel()); b = np.sort(np.asarray(b, dtype=np.float64).ravel())
    grid = np.concatenate((a, b))
    Fa = np.searchsorted(a, grid, side="right")/a.size; Fb = np.searchsorted(b, grid, side="right")/b.size
    return float(np.max(np.abs(Fa-Fb)))


def effective_n(x) -> float:
    """Conservative effective sample size of a correlated series: n / tau_int, tau_int from the initial positive sequence of
    the autocorrelation, then halved (spec §3.2 [提议])."""
    x = np.asarray(x, dtype=np.float64); n = x.size
    x = x-x.mean(); v = float(x@x)/n
    if v == 0:
        return float(n)/2.
    tau = 1.
    for lag in range(1, n//2):
        rho = float(x[:-lag]@x[lag:])/(n*v)
        if rho <= 0:
            break
        tau += 2*rho
    return n/tau/2.


def distribution_equivalence(samples, cdf, delta: float = KS_DELTA, n_eff: float | None = None) -> dict:
    """KS distance + DKW 95 % half-width (using n_eff for correlated samples) <= delta → pass."""
    ks = ks_one_sample(samples, cdf)
    n = len(samples) if n_eff is None else n_eff
    hw = dkw_halfwidth(int(max(n, 1)))
    return {"ks": ks, "dkw_halfwidth": hw, "upper": ks+hw, "delta": delta, "pass": ks+hw <= delta, "n": n}


def bootstrap_ci(stat, groups, *arrays, n_boot: int = 1000, seed: int = 0, q=(2.5, 97.5)):
    """Bootstrap over families (groups), never over windows or replicas (spec §3.2). stat(*arrays_subset) -> float."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    g = np.random.Generator(np.random.PCG64(seed))
    values = []
    for _ in range(n_boot):
        pick = g.choice(uniq, uniq.size, replace=True)
        idx = np.concatenate([index[p] for p in pick])
        values.append(stat(*(np.asarray(a)[idx] for a in arrays)))
    return tuple(float(np.percentile(values, x)) for x in q)


def r2(y, yhat) -> float:
    y = np.asarray(y, dtype=np.float64); yhat = np.asarray(yhat, dtype=np.float64)
    ss = float(np.sum((y-y.mean())**2))
    return float("nan") if ss == 0 else 1.-float(np.sum((y-yhat)**2))/ss


def judge(value: float, ci: tuple, threshold: float, higher_is_better: bool = True) -> str:
    """pass / fail / boundary (the interval straddles the threshold)."""
    lo, hi = ci
    if higher_is_better:
        return "pass" if lo >= threshold else "fail" if hi < threshold else "boundary"
    return "pass" if hi <= threshold else "fail" if lo > threshold else "boundary"

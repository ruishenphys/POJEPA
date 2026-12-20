"""Exam v2 statistics core (preregistration v2.0 section 12.5 and 12.6.1; protocol addendum r3a T2; protocol r3 section 3.3).

Pure numpy, no torch. Every quantity is a ratio of sums over test trajectories (clusters):

    D_hat = sum_i E_i / sum_i M_i

E_i is the seed-mean numerator of cluster i (sum over the cluster's windows of the per-window error, averaged over the
training seeds), M_i the cluster's denominator (simulator truth only, the same for every arm). For a paired contrast the
numerator is G_i = E_Y,i - E_X,i on the same windows.

Standard error (cluster linearisation): se = sqrt(n/(n-1) * sum_i (E_i - D_hat M_i)^2) / sum_i M_i.
Studentised cluster bootstrap: B multinomial resamples of the n clusters, shared by every arm, seed, cell and branch;
t*_b = (D*_b - D_hat) / se*_b with D*_b, se*_b computed on the resample (a cluster drawn k times counts k times).

p-values (r3 section 3.3): with t_obs = (D_hat - null) / se_hat,
    p_lower = (1 + #{t*_b <= t_obs} + Z) / (B + 1)    supports D < null
    p_upper = (1 + #{t*_b >= t_obs} + Z) / (B + 1)    supports D > null
where Z is the number of replicates with a zero resampled denominator; they are counted against rejection in both
directions (addendum T2).

Edge cases (addendum T2):
- observed se_hat <= 1e-9 * scale: both p-values are 1 (no deterministic decision);
- replicate se*_b <= 1e-9 * scale: t*_b = 0 if |D*_b - D_hat| <= 1e-9 * scale, else +-inf by the sign of D*_b - D_hat;
- scale = max(D_hat, r) for an absolute test, max(|Delta_hat|, D_hat_X, D_hat_Y) for a paired contrast (the paired
  analogue: the null boundary of a contrast is 0, so the level of the two arms sets the scale);
- an analytically constant predictor (per-window error equal to the per-window denominator for every window) is decided
  from the exact value D = 1 by the caller and never bootstrapped (see `exact_constant_pvalues`).

Holm: adjusted p-values; a hypothesis is rejected iff its adjusted p-value is at most alpha (r2 response P0-R2.2 and
prereg 12.6.3 both write p <= 0.05). Ties in p are broken by the fixed slot order (stable sort); the adjusted values do
not depend on that order. Marginal (unadjusted) tests use the same 'p <= alpha'.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

B = 10000                 # prereg 12.5: 10000 cluster-bootstrap resamples
SEED = 20261215           # prereg 12.5: bootstrap seed
ALPHA = .05               # prereg 12.5: nominal Holm level per family
TOL = 1e-9                # addendum T2: relative tolerance for a zero standard error
_CANCEL = 1e-8            # recompute a resample's variance directly when the expanded form loses this much precision


def scene_draws(sizes, draws=B, seed=SEED):
    """{scene: n clusters} -> {scene: int64 [draws, n] multinomial counts}.

    Scenes are sorted by name and take the children of SeedSequence(seed).spawn(number of scenes) in that order (the
    convention of tools/judge_stage1 and the old PEXAM6 judge). One matrix per scene is shared by every arm, seed, cell,
    reader and action branch of that scene."""
    order = sorted(s for s, n in sizes.items() if n > 0)
    streams = np.random.SeedSequence(seed).spawn(len(order))
    out = {}
    for scene, stream in zip(order, streams):
        n = int(sizes[scene])
        out[scene] = np.random.default_rng(stream).multinomial(n, np.full(n, 1./n), size=draws)
    return out


def multinomial_draws(rng, n, draws):
    """[draws, n] multinomial counts of n clusters (used inside the certification Monte Carlo)."""
    return rng.multinomial(n, np.full(n, 1./n), size=draws)


def cluster_sums(values, clusters, n):
    """Per-window values and cluster indices (0..n-1) -> [n] per-cluster sums (clusters with no window give 0)."""
    values = np.asarray(values, np.float64)
    clusters = np.asarray(clusters, np.int64)
    if values.shape != clusters.shape:
        raise ValueError(f"values {values.shape} and clusters {clusters.shape} differ")
    if clusters.size and (clusters.min() < 0 or clusters.max() >= n):
        raise ValueError("cluster index out of range")
    return np.bincount(clusters, weights=values, minlength=n).astype(np.float64)


@dataclass
class Boot:
    """Observed and bootstrap ratio statistics for k columns sharing one resampling matrix.

    d_hat, se_hat [k]; d_star, se_star [B, k] (nan where the resampled denominator is zero); zero [B, k] bool;
    defined [k] (False where the observed denominator sum is not positive)."""
    d_hat: np.ndarray
    se_hat: np.ndarray
    d_star: np.ndarray
    se_star: np.ndarray
    zero: np.ndarray
    defined: np.ndarray
    n: int

    @property
    def draws(self):
        return self.d_star.shape[0]

    def column(self, j):
        return Boot(self.d_hat[j:j+1], self.se_hat[j:j+1], self.d_star[:, j:j+1], self.se_star[:, j:j+1],
                    self.zero[:, j:j+1], self.defined[j:j+1], self.n)

    def scaled(self, c):
        """The same statistics for numerators multiplied by c > 0 (t* is invariant; D and se scale by c)."""
        c = np.asarray(c, np.float64)
        return Boot(self.d_hat*c, self.se_hat*c, self.d_star*c, self.se_star*c, self.zero, self.defined, self.n)


def _check(num, den):
    num = np.asarray(num, np.float64)
    den = np.asarray(den, np.float64)
    if num.ndim == 1:
        num = num[:, None]
    if den.ndim == 1:
        den = den[:, None]
    if den.shape[1] == 1 and num.shape[1] > 1:
        den = np.repeat(den, num.shape[1], axis=1)
    if num.shape != den.shape:
        raise ValueError(f"numerator {num.shape} and denominator {den.shape} differ")
    if not (np.isfinite(num).all() and np.isfinite(den).all()):
        raise ValueError("non-finite numerator or denominator")
    if (den < 0).any():
        raise ValueError("negative denominator")
    if num.shape[0] < 2:
        raise ValueError("need at least two clusters")
    return num, den


def boot_ratio(num, den, counts, strata=None):
    """Ratio-of-sums statistics for k columns. num, den [n] or [n, k]; counts [B, n] (multinomial counts).

    strata [n] (optional): collapsed stratum index of every cluster (registry.strata_ids). With more than one stratum
    the counts must resample within strata (every row sums to n_h inside stratum h) and the standard errors are the
    stratified linearised ones of the supplementary prereg section 6:
        se = sqrt(sum_h n_h/(n_h-1) sum_{i in h} (rho_i - rho_bar_h)^2) / sum_i M_i,   rho_i = num_i - D den_i,
    on the observed data and, with weights w_bi (rho_bar*_h = sum_{i in h} w_bi rho*_i / n_h), on every resample.
    One stratum (or strata=None) is the unstratified formula below, bit for bit.

    Returns Boot. Variance of a resample: n/(n-1) * sum_i w_bi (num_i - D*_b den_i)^2 / (sum_i w_bi den_i)^2,
    evaluated in expanded form with three matrix products and recomputed directly where cancellation would cost more
    than ~1e-8 relative precision (so the 1e-9 zero-se tolerance is meaningful)."""
    num, den = _check(num, den)
    counts = np.asarray(counts)
    if strata is not None and np.unique(np.asarray(strata)).size > 1:
        return _boot_ratio_stratified(num, den, counts, np.asarray(strata, np.int64))
    n, k = num.shape
    if counts.ndim != 2 or counts.shape[1] != n:
        raise ValueError(f"counts {counts.shape} do not match {n} clusters")
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.round(counts)).any() \
            or (counts.sum(1) != n).any():
        raise ValueError("counts must be non-negative integers and every row must sum to n")
    # every statistic is invariant to a common rescaling of a column's numerators and denominators: rescale each
    # column to max 1 so that the squared terms can neither overflow nor underflow
    c = np.maximum(np.abs(num).max(0), den.max(0))
    c = np.where(c > 0, c, 1.)
    num, den = num/c, den/c
    w = counts.astype(np.float64)
    f = n/(n-1.)
    s_den = den.sum(0)
    defined = s_den > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        d_hat = np.where(defined, num.sum(0)/s_den, np.nan)
        res = num - d_hat*den
        se_hat = np.where(defined, np.sqrt(f*(res*res).sum(0))/s_den, np.nan)
    wn, wd = w@num, w@den
    wnn, wnd, wdd = w@(num*num), w@(num*den), w@(den*den)
    zero = wd <= 0
    with np.errstate(invalid="ignore", divide="ignore"):
        d_star = np.where(zero, np.nan, wn/wd)
        ss = wnn - 2*d_star*wnd + d_star*d_star*wdd
        scale = wnn + d_star*d_star*wdd
        bad = ~zero & (ss <= _CANCEL*scale)
    if bad.any():
        rows, cols = np.nonzero(bad)
        r = num[:, cols].T - d_star[rows, cols][:, None]*den[:, cols].T       # [m, n]
        ss[rows, cols] = (w[rows]*r*r).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        se_star = np.where(zero, np.nan, np.sqrt(f*np.maximum(ss, 0.))/wd)
    return Boot(d_hat, se_hat, d_star, se_star, zero, defined, n)


def _boot_ratio_stratified(num, den, counts, strata):
    n, k = num.shape
    if strata.shape != (n,):
        raise ValueError(f"strata {strata.shape} do not match {n} clusters")
    if counts.ndim != 2 or counts.shape[1] != n:
        raise ValueError(f"counts {counts.shape} do not match {n} clusters")
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.round(counts)).any():
        raise ValueError("counts must be non-negative integers")
    groups = [np.nonzero(strata == h)[0] for h in np.unique(strata)]
    for g in groups:
        if g.size < 2:
            raise ValueError("every stratum needs at least two clusters")
        if (counts[:, g].sum(1) != g.size).any():
            raise ValueError("stratified counts must resample n_h clusters within every stratum")
    c = np.maximum(np.abs(num).max(0), den.max(0))
    c = np.where(c > 0, c, 1.)
    num, den = num/c, den/c
    w = counts.astype(np.float64)
    s_den = den.sum(0)
    defined = s_den > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        d_hat = np.where(defined, num.sum(0)/s_den, np.nan)
        res = num - d_hat*den
        var = np.zeros(k)
        for g in groups:
            rg = res[g] - res[g].mean(0)
            var = var + g.size/(g.size - 1.)*(rg*rg).sum(0)
        se_hat = np.where(defined, np.sqrt(var)/s_den, np.nan)
    wn, wd = w@num, w@den
    zero = wd <= 0
    with np.errstate(invalid="ignore", divide="ignore"):
        d_star = np.where(zero, np.nan, wn/wd)
    var_star = np.zeros_like(d_star)
    for g in groups:
        wg, ng, dg = w[:, g], num[g], den[g]
        s1n, s1d = wg@ng, wg@dg
        wnn, wnd, wdd = wg@(ng*ng), wg@(ng*dg), wg@(dg*dg)
        with np.errstate(invalid="ignore"):
            s1 = s1n - d_star*s1d
            ss = wnn - 2*d_star*wnd + d_star*d_star*wdd - s1*s1/g.size
            scale = wnn + d_star*d_star*wdd
            bad = ~zero & (ss <= _CANCEL*scale)
        if bad.any():
            rows, cols = np.nonzero(bad)
            r = ng[:, cols].T - d_star[rows, cols][:, None]*dg[:, cols].T      # [m, n_h]
            wr = wg[rows]
            mean = (wr*r).sum(1, keepdims=True)/g.size
            ss[rows, cols] = (wr*(r - mean)**2).sum(1)
        var_star = var_star + g.size/(g.size - 1.)*np.maximum(np.nan_to_num(ss), 0.)
    with np.errstate(invalid="ignore", divide="ignore"):
        se_star = np.where(zero, np.nan, np.sqrt(var_star)/wd)
    return Boot(d_hat, se_hat, d_star, se_star, zero, defined, n)


def tail_pvalues(boot, null, scale):
    """One-sided studentised bootstrap p-values for every column of boot.

    null [k] (or scalar): boundary value; scale [k] (or scalar): the T2 tolerance scale.
    Returns (p_lower, p_upper, info): p_lower supports 'value < null', p_upper supports 'value > null'.
    info: dict with arrays t_obs, zero_se (observed se negligible), n_zero_den, n_zero_se, n_nan_stat (replicate counts).
    A replicate with a positive denominator whose statistic is not a number cannot arise from boot_ratio (validated
    counts, rescaled columns); if it does, this raises instead of silently leaving it out of both tails."""
    k = boot.d_hat.shape[0]
    null = np.broadcast_to(np.asarray(null, np.float64), (k,))
    tol = TOL*np.broadcast_to(np.asarray(scale, np.float64), (k,))
    nb = boot.draws
    p_lo = np.ones(k)
    p_hi = np.ones(k)
    t_obs = np.full(k, np.nan)
    zero_se = np.zeros(k, bool)
    n_zero_den = boot.zero.sum(0)
    n_zero_se = np.zeros(k, np.int64)
    n_nan = np.zeros(k, np.int64)
    for j in range(k):
        if not boot.defined[j]:
            continue
        if boot.se_hat[j] <= tol[j]:
            zero_se[j] = True
            continue
        t_obs[j] = (boot.d_hat[j] - null[j])/boot.se_hat[j]
        ok = ~boot.zero[:, j]
        ds, ses = boot.d_star[ok, j], boot.se_star[ok, j]
        diff = ds - boot.d_hat[j]
        small = ses <= tol[j]
        n_zero_se[j] = int(small.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(small, np.where(np.abs(diff) <= tol[j], 0., np.sign(diff)*np.inf), diff/ses)
        bad = np.isnan(t)
        n_nan[j] = int(bad.sum())
        if n_nan[j] or not np.isfinite(t_obs[j]):
            raise FloatingPointError(f"column {j}: {int(n_nan[j])} bootstrap statistics are not a number")
        z = int(n_zero_den[j])
        p_lo[j] = (1 + int((t <= t_obs[j]).sum()) + z)/(nb + 1)
        p_hi[j] = (1 + int((t >= t_obs[j]).sum()) + z)/(nb + 1)
    return p_lo, p_hi, dict(t_obs=t_obs, zero_se=zero_se, n_zero_den=n_zero_den, n_zero_se=n_zero_se, n_nan_stat=n_nan)


def absolute_pvalues(boot, tier):
    """Absolute tests at tier r: p_pass (H0: D >= r) and p_fail (H0: D <= r). Scale = max(D_hat, r)."""
    scale = np.maximum(np.nan_to_num(boot.d_hat, nan=0.), tier)
    p_pass, p_fail, info = tail_pvalues(boot, tier, scale)
    return p_pass, p_fail, info


def exact_constant_pvalues(tier, value=1.):
    """Analytically constant predictor with D = value exactly (addendum T2): decided from the exact value.
    Returns (p_pass, p_fail): p_pass = 0 iff value < tier, p_fail = 0 iff value > tier, otherwise 1."""
    return (0. if value < tier else 1.), (0. if value > tier else 1.)


def paired_pvalues(boot_g, level_x, level_y):
    """Paired contrast Delta = sum G / sum M with G = E_Y - E_X (positive favours X).
    Returns (p_win, p_loss, info): p_win tests H0: Delta <= 0, p_loss tests H0: Delta >= 0.
    Scale = max(|Delta_hat|, D_hat_X, D_hat_Y)."""
    scale = np.maximum(np.abs(np.nan_to_num(boot_g.d_hat, nan=0.)), np.maximum(level_x, level_y))
    p_lo, p_hi, info = tail_pvalues(boot_g, 0., scale)
    return p_hi, p_lo, info


def interval(boot, scale, level=.95):
    """Two-sided studentised bootstrap interval [D_hat - q_hi se, D_hat - q_lo se] per column (descriptive only).
    Replicates with a zero denominator are left out; nan where undefined or the observed se is negligible."""
    k = boot.d_hat.shape[0]
    tol = TOL*np.broadcast_to(np.asarray(scale, np.float64), (k,))
    lo = np.full(k, np.nan)
    hi = np.full(k, np.nan)
    a = (1-level)/2
    for j in range(k):
        if not boot.defined[j] or boot.se_hat[j] <= tol[j]:
            continue
        ok = ~boot.zero[:, j]
        diff = boot.d_star[ok, j] - boot.d_hat[j]
        ses = boot.se_star[ok, j]
        small = ses <= tol[j]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.where(small, np.where(np.abs(diff) <= tol[j], 0., np.sign(diff)*np.inf), diff/ses)
        t = t[~np.isnan(t)]
        if t.size == 0:
            continue
        q_lo, q_hi = np.quantile(t, [a, 1-a])
        lo[j] = boot.d_hat[j] - q_hi*boot.se_hat[j]
        hi[j] = boot.d_hat[j] - q_lo*boot.se_hat[j]
    return lo, hi


def holm_adjust(p):
    """Holm step-down adjusted p-values along the last axis (works on [m] or [K, m]).
    Ties keep the input order (stable sort), i.e. the fixed slot order of the family."""
    p = np.asarray(p, np.float64)
    squeeze = p.ndim == 1
    if squeeze:
        p = p[None, :]
    if np.isnan(p).any():
        raise ValueError("nan p-value in a Holm family (use p = 1 for a placeholder)")
    m = p.shape[1]
    order = np.argsort(p, axis=1, kind="stable")
    ps = np.take_along_axis(p, order, axis=1)
    adj = np.minimum(1., np.maximum.accumulate(ps*(m - np.arange(m)), axis=1))
    out = np.empty_like(adj)
    np.put_along_axis(out, order, adj, axis=1)
    return out[0] if squeeze else out


def rejected(p, alpha=ALPHA):
    """Decision for an (adjusted or marginal) p-value: reject iff p <= alpha."""
    return np.asarray(p) <= alpha


def holm_reject(p, alpha=ALPHA):
    """Rejections of a Holm family: adjusted p at most alpha."""
    return rejected(holm_adjust(p), alpha)


def normal_pvalues(d_hat, se_hat, null, scale):
    """Normal approximation of the studentised one-sided p-values (development scans and the outer certification-set
    bootstrap of the 'borderline' annotation only; never for frozen probabilities). Returns (p_lower, p_upper)."""
    from math import erfc, sqrt
    if not (np.isfinite(d_hat) and np.isfinite(se_hat)) or se_hat <= TOL*scale:
        return 1., 1.
    t = (d_hat - null)/se_hat
    lower = .5*erfc(-t/sqrt(2.))            # Phi(t)
    return lower, 1. - lower


def ratio(num, den):
    """Point estimate sum(num) / sum(den) (nan if the denominator sum is not positive)."""
    s = float(np.sum(den))
    return float(np.sum(num))/s if s > 0 else float("nan")


def wilson(successes, trials, z=1.959963984540054):
    """Wilson score interval for a binomial proportion (Monte Carlo uncertainty of a certification probability)."""
    if trials <= 0:
        return float("nan"), float("nan")
    p = successes/trials
    d = 1 + z*z/trials
    c = (p + z*z/(2*trials))/d
    h = z*np.sqrt(p*(1-p)/trials + z*z/(4*trials*trials))/d
    return float(max(0., c-h)), float(min(1., c+h))

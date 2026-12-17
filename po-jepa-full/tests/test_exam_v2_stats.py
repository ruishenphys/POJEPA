"""Exam v2 statistics core (prereg v2.0 12.5; addendum r3a T2; r3 3.3)."""
import numpy as np
import pytest

from po_jepa.physics_exam_v2 import stats, synthetic


def _manual_boot(E, M, W):
    n = len(E)
    D = E.sum()/M.sum()
    se = np.sqrt(n/(n-1)*((E - D*M)**2).sum())/M.sum()
    ds, ses = [], []
    for w in W:
        wm = (w*M).sum()
        d = (w*E).sum()/wm
        ds.append(d)
        ses.append(np.sqrt(n/(n-1)*(w*(E - d*M)**2).sum())/wm)
    return D, se, np.array(ds), np.array(ses)


def test_ratio_of_sums_not_mean_of_ratios():
    E, M = np.array([1., 9.]), np.array([1., 1.])
    assert stats.ratio(E, M) == 5.
    E, M = np.array([1., 1.]), np.array([1., 9.])
    assert stats.ratio(E, M) == pytest.approx(.2)       # mean of ratios would be (1 + 1/9)/2


def test_boot_matches_manual_formula():
    rng = np.random.default_rng(3)
    n = 30
    M = rng.gamma(2, 1, n)
    E = .2*M*rng.lognormal(0, .4, n)
    W = stats.multinomial_draws(rng, n, 50)
    b = stats.boot_ratio(E, M, W)
    D, se, ds, ses = _manual_boot(E, M, W)
    assert b.d_hat[0] == pytest.approx(D)
    assert b.se_hat[0] == pytest.approx(se)
    np.testing.assert_allclose(b.d_star[:, 0], ds, rtol=1e-12)
    np.testing.assert_allclose(b.se_star[:, 0], ses, rtol=1e-9)


def test_pvalue_formula_matches_manual():
    rng = np.random.default_rng(4)
    n, r = 40, .25
    M = rng.gamma(2, 1, n)
    E = .2*M*rng.lognormal(0, .5, n)
    W = stats.multinomial_draws(rng, n, 400)
    b = stats.boot_ratio(E, M, W)
    D, se, ds, ses = _manual_boot(E, M, W)
    t_obs = (D - r)/se
    t = (ds - D)/ses
    pp, pf, _ = stats.absolute_pvalues(b, r)
    assert pp[0] == pytest.approx((1 + (t <= t_obs).sum())/401)
    assert pf[0] == pytest.approx((1 + (t >= t_obs).sum())/401)


def test_scene_draws_deterministic_sorted_streams():
    a = stats.scene_draws({"pendulum": 7, "double_well": 5}, draws=20)
    b = stats.scene_draws({"double_well": 5, "pendulum": 7}, draws=20)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
        assert (a[k].sum(1) == a[k].shape[1]).all()
    ss = np.random.SeedSequence(stats.SEED).spawn(2)
    ref = np.random.default_rng(ss[0]).multinomial(5, np.full(5, .2), size=20)
    np.testing.assert_array_equal(a["double_well"], ref)


def test_constant_predictor_exact_values():
    assert stats.exact_constant_pvalues(.15) == (1., 0.)
    assert stats.exact_constant_pvalues(.30) == (1., 0.)
    assert stats.exact_constant_pvalues(1.) == (1., 1.)


def test_empirical_zero_se_is_inconclusive():
    # E = c M exactly (not flagged constant): se_hat = 0 -> both p = 1
    M = np.linspace(1, 2, 20)
    b = stats.boot_ratio(.1*M, M, stats.multinomial_draws(np.random.default_rng(0), 20, 100))
    pp, pf, info = stats.absolute_pvalues(b, .15)
    assert pp[0] == 1. and pf[0] == 1. and info["zero_se"][0]


def test_identical_arms_not_separated():
    rng = np.random.default_rng(1)
    M = rng.gamma(2, 1, 50)
    g = np.zeros(50)
    b = stats.boot_ratio(g, M, stats.multinomial_draws(rng, 50, 200))
    pw, pl, info = stats.paired_pvalues(b, .2, .2)
    assert pw[0] == 1. and pl[0] == 1. and info["zero_se"][0]


def test_paired_rounding_noise_does_not_separate():
    # arms equal up to floating-point noise: the paired tolerance uses the arms' level, so no infinite t
    rng = np.random.default_rng(2)
    M = rng.gamma(2, 1, 50)
    E = .2*M*rng.lognormal(0, .3, 50)
    g = (E*(1 + 1e-15)) - E
    b = stats.boot_ratio(g, M, stats.multinomial_draws(rng, 50, 200))
    pw, pl, _ = stats.paired_pvalues(b, .2, .2)
    assert pw[0] == 1. and pl[0] == 1.


def test_one_nonzero_cluster_zero_denominator_replicates_block_rejection():
    n = 50
    M = np.zeros(n)
    M[7] = 3.
    E = np.zeros(n)
    E[7] = .03
    W = stats.multinomial_draws(np.random.default_rng(5), n, 2000)
    b = stats.boot_ratio(E, M, W)
    z = int(b.zero.sum())
    assert z > 500                               # (1 - 1/50)^50 ~ 0.36 of the replicates miss cluster 7
    pp, pf, info = stats.absolute_pvalues(b, .15)
    assert info["n_zero_den"][0] == z
    assert pp[0] >= (1 + z)/2001 and pf[0] >= (1 + z)/2001
    assert pp[0] > .05 and pf[0] > .05


def test_zero_denominator_replicates_counted_in_both_pvalues():
    n = 50
    M = np.zeros(n)
    E = np.zeros(n)
    M[[3, 30]] = [2., 1.]
    E[[3, 30]] = [.1, .25]
    W = stats.multinomial_draws(np.random.default_rng(12), n, 4000)
    b = stats.boot_ratio(E, M, W)
    z = int(b.zero.sum())
    assert z > 200
    ok = ~b.zero[:, 0]
    D, se = b.d_hat[0], b.se_hat[0]
    diff = b.d_star[ok, 0] - D
    ses = b.se_star[ok, 0]
    tol = 1e-9*max(D, .15)
    with np.errstate(invalid="ignore"):
        t = np.where(ses <= tol, np.where(np.abs(diff) <= tol, 0., np.sign(diff)*np.inf), diff/np.maximum(ses, 1e-300))
    t_obs = (D - .15)/se
    pp, pf, _ = stats.absolute_pvalues(b, .15)
    assert pp[0] == pytest.approx((1 + (t <= t_obs).sum() + z)/4001)
    assert pf[0] == pytest.approx((1 + (t >= t_obs).sum() + z)/4001)


def test_replicate_zero_se_gives_infinite_t():
    # all clusters but one have E = 0.1 M; replicates without the odd cluster have se* = 0 and D* != D_hat
    n = 20
    M = np.ones(n)
    E = .1*M
    E[0] = .5
    W = stats.multinomial_draws(np.random.default_rng(6), n, 3000)
    b = stats.boot_ratio(E, M, W)
    pp, pf, info = stats.absolute_pvalues(b, .15)
    miss = int((W[:, 0] == 0).sum())
    assert info["n_zero_se"][0] == miss
    D = b.d_hat[0]
    t_obs = (D - .15)/b.se_hat[0]
    ok = W[:, 0] > 0
    t = np.where(ok, (b.d_star[:, 0] - D)/np.where(ok, b.se_star[:, 0], 1.), -np.inf)   # missing cluster 0: D* < D_hat
    assert pp[0] == pytest.approx((1 + (t <= t_obs).sum())/3001)


def test_expanded_variance_cancellation_fallback():
    rng = np.random.default_rng(7)
    n = 100
    M = rng.gamma(2, 1, n)*1e3
    E = .1*M*(1 + 1e-7*rng.standard_normal(n))
    W = stats.multinomial_draws(rng, n, 30)
    b = stats.boot_ratio(E, M, W)
    _, _, _, ses = _manual_boot(E, M, W)
    np.testing.assert_allclose(b.se_star[:, 0], ses, rtol=1e-6)


def test_holm_adjust_and_strict_threshold():
    p = np.array([.01, .04, .03, 1., .005])
    adj = stats.holm_adjust(p)
    np.testing.assert_allclose(adj, [.04, .09, .09, 1., .025])   # sorted .005x5, .01x4, .03x3, max(.04x2, .09)
    # reject iff adjusted p <= alpha (p equal to alpha/m is rejected, just above is not)
    assert stats.holm_reject(np.array([.0125, 1., 1., 1.]))[0]
    assert not stats.holm_reject(np.array([.0126, 1., 1., 1.]))[0]
    # ties keep slot order
    np.testing.assert_allclose(stats.holm_adjust([.01, .01]), [.02, .02])
    with pytest.raises(ValueError):
        stats.holm_adjust([np.nan, .1])


def test_holm_rows_vectorised():
    rng = np.random.default_rng(8)
    P = rng.random((50, 8))
    A = stats.holm_adjust(P)
    for i in range(50):
        np.testing.assert_allclose(A[i], stats.holm_adjust(P[i]))


def test_input_validation():
    W = np.ones((3, 4), np.int64)
    with pytest.raises(ValueError):
        stats.boot_ratio([1, 2, np.nan, 1], [1, 1, 1, 1], W)
    with pytest.raises(ValueError):
        stats.boot_ratio([1, 2, 1, 1], [1, -1, 1, 1], W)
    with pytest.raises(ValueError):
        stats.boot_ratio([1, 2, 1], [1, 1, 1], W)


def test_known_D_coverage_and_size():
    """Synthetic population with known D: studentised 95% interval coverage and boundary rejection rates."""
    rng = np.random.default_rng(9)
    N = 20000
    den, cl = synthetic.windows(rng, N, 5)
    e = synthetic.errors(rng, den, cl, N, .15)
    E, M = stats.cluster_sums(e, cl, N), stats.cluster_sums(den, cl, N)
    D = E.sum()/M.sum()
    reps, n = 300, 200
    cover = rej_pass = rej_fail = 0
    for k in range(reps):
        idx = rng.integers(0, N, n)
        b = stats.boot_ratio(E[idx], M[idx], stats.multinomial_draws(rng, n, 999))
        lo, hi = stats.interval(b, D)
        cover += lo[0] <= D <= hi[0]
        pp, pf, _ = stats.absolute_pvalues(b, D)
        rej_pass += pp[0] < .05
        rej_fail += pf[0] < .05
    assert .91 <= cover/reps <= .99
    assert rej_pass/reps < .10 and rej_fail/reps < .10


def test_nan_replicate_statistic_raises():
    # a NaN statistic on a positive-denominator replicate must never be silently left out of both tails
    nb = 99
    d_star = np.full((nb, 1), .05)
    se_star = np.full((nb, 1), .01)
    d_star[:9, 0] = np.nan
    boot = stats.Boot(np.array([.05]), np.array([.01]), d_star, se_star, np.zeros((nb, 1), bool), np.array([True]), 200)
    with pytest.raises(FloatingPointError):
        stats.tail_pvalues(boot, .15, .15)


def test_counts_validated_and_scale_invariant():
    rng = np.random.default_rng(5)
    n = 200
    M = rng.uniform(.5, 2, n)
    E = M*rng.uniform(.05, .2, n)
    counts = stats.scene_draws({"s": n}, draws=500)["s"]
    for bad in (counts.astype(float)*np.where(np.arange(n) == 0, np.nan, 1.), counts - 1, counts*1.5,
                np.c_[counts[:, :-1], counts[:, -1:] + 1]):
        with pytest.raises(ValueError):
            stats.boot_ratio(E, M, bad)
    a = stats.boot_ratio(E, M, counts)
    b = stats.boot_ratio(E*1e155, M*1e155, counts)          # squares would overflow without rescaling
    np.testing.assert_allclose(b.d_hat, a.d_hat, rtol=1e-12)
    np.testing.assert_allclose(b.se_star, a.se_star, rtol=1e-9)
    pa = stats.absolute_pvalues(a, .15)[:2]
    pb = stats.absolute_pvalues(b, .15)[:2]
    np.testing.assert_array_equal(pa, pb)

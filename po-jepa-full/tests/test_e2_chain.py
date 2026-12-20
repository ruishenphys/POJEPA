"""Stage E2 (measurement chain): hand-checkable unit tests plus one fake-encoder smoke of the whole CLI (marked slow)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import multivariate_t

from po_jepa.physics_exam_v2 import certify, stats
from po_jepa.physics_exam_v2.e2 import bank, errors, ids, obsmodel, readers, reference, shortcuts, slots, windows
from po_jepa.physics_exam_v2.e2 import constants as C
from po_jepa.physics_exam_v2.judge import Slot

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- errors
def test_errors_qa1_stacks_bodies():
    y = np.array([[[0., 0.], [0., 0.]], [[1., 1.], [2., 2.]]])
    yhat = y+np.array([[[3., 0.], [0., 4.]], [[0., 0.], [0., 2.]]])
    np.testing.assert_allclose(errors.qa1(yhat, y), [5., 2.])          # stacked norm, not a sum or mean over bodies
    start = y-np.array([[[6., 0.], [0., 8.]], [[1., 0.], [0., 0.]]])
    np.testing.assert_allclose(errors.qa1_denominator(y, start), [10., 1.])
    with pytest.raises(ValueError):
        errors.qa1(yhat[:, :1], y)


def test_errors_qa2_compares_responses():
    yu, ycf = np.array([[[10., 10.]]]), np.array([[[13., 14.]]])
    hu, hcf = np.array([[[0., 0.]]]), np.array([[[3., 16.]]])          # response (3, 16) against (3, 4)
    np.testing.assert_allclose(errors.qa2(hu, hcf, yu, ycf), [12.])
    np.testing.assert_allclose(errors.qa2(yu+7., ycf+7., yu, ycf), [0.], atol=1e-12)     # a common offset cancels
    np.testing.assert_allclose(errors.qa2(hu, hu, yu, ycf), errors.qa2_denominator(yu, ycf))    # zero response: e = d
    np.testing.assert_allclose(errors.qa2_denominator(yu, ycf), [5.])


def test_errors_cluster_sums_and_ratio():
    v, w = [1., 2., 4., 8.], [7, 5, 7, 5]
    np.testing.assert_allclose(errors.per_trajectory(v, w, [5, 6, 7]), [10., 0., 5.])
    np.testing.assert_allclose(errors.per_trajectory(v, w, [5, 6, 7], mask=[1, 0, 1, 1]), [8., 0., 5.])
    with pytest.raises(ValueError):
        errors.per_trajectory(v, w, [5, 6])
    assert errors.ratio([1., 3.], [2., 6.]) == .5
    assert errors.ratio([1., 1.], [1., 3.]) == .5                      # ratio of sums, not mean of ratios (2/3)
    assert np.isnan(errors.ratio([0.], [0.]))


# ---------------------------------------------------------------- windows
def table(n, **kw):
    z, f = np.zeros((n, 2, 2)), np.zeros(n, bool)
    base = dict(trajectory_id=np.arange(n), code=np.array(["R1"]*n), group=np.array(["R1"]*n), n_bodies=np.ones(n, int),
                start=np.full(n, 32), horizon=np.full(n, 8), eligible=~f, donor=np.zeros(n, int), y_start=z, y_prev=z,
                y_end=z, y_cf_prev=z, y_cf_end=z, den_qa1=np.zeros(n), den_qa2=np.zeros(n), contact=f, collision=f,
                keep_qa1=f, keep_qa2=f, u_prime=np.zeros((n, 32, 2)), crossing=f, crossing_cf=f, crossing_any=f, well_changed=f)
    return windows.WindowTable(**{**base, **{k: np.asarray(v) for k, v in kw.items()}})


def test_filter_line_is_per_body_and_ten_sigma():
    # sigma 0.5: line 5 px for one body, 10 px (= 5 sqrt 4) for four bodies; the line itself is kept
    d = [5., 4.99, 10., 9.99]
    t = windows.apply_filter(table(4, n_bodies=[1, 1, 4, 4], den_qa1=d, den_qa2=d), {"R1": .5})
    assert t.keep_qa1.tolist() == t.keep_qa2.tolist() == [True, False, True, False]
    assert t.meta["k_sigma"] == 10.
    t = windows.apply_filter(table(2, code=["R1", "R2"], den_qa1=[6., 6.]), {"R1": .5, "R2": .7})
    assert t.keep_qa1.tolist() == [True, False]                        # every scene uses its own sigma
    with pytest.raises(ValueError):
        windows.apply_filter(table(1), {"R1": float("nan")})


def test_filter_contact_eligibility_donor():
    t = table(4, den_qa1=[99.]*4, den_qa2=[99.]*4, contact=[True, False, False, False],
              eligible=[True, False, True, True], donor=[0, 0, -1, 0], collision=[True, True, False, False])
    windows.apply_filter(t, {"R1": .5})
    assert t.keep_qa1.tolist() == [False, True, True, True]
    assert t.keep_qa2.tolist() == [False, False, False, True]
    assert t.rows("QA1", 8).sum() == 3 and t.rows("QA2", 8).sum() == 1 and t.rows("QA1", 16).sum() == 0
    assert t.rows("QA1coll", 8).tolist() == [False, True, False, False]


# ---------------------------------------------------------------- bank
def test_eligible_uses_context_ticks_only():
    def u(ticks, a):
        out = np.zeros((64, 2)); out[list(ticks), 1] = a
        return out
    s = 40                                                            # context ticks 8 .. 39
    assert bank.eligible(u(range(8, 16), .15625), s)                   # 8 ticks, sum 1.25, first context tick included
    assert bank.eligible(u(range(32, 40), .15625), s)                  # last context tick included
    assert not bank.eligible(u(range(10, 17), .5), s)                  # 7 ticks
    assert not bank.eligible(u(range(10, 18), .125), s)                # sum 1.0 < 1.2
    assert not bank.eligible(u(range(7, 15), .5), s)                   # tick 7 is before the context
    assert not bank.eligible(u(range(33, 41), .5), s)                  # tick 40 is a future action


def make_bank(level, ticks=slice(None)):
    u = np.zeros((len(level), 64, 2)); u[:, ticks, 0] = np.asarray(level)[:, None]
    return bank.Bank("R1", "fixed_axis_wheel", np.arange(len(level)), u, bank.digest(u))


def test_assign_threshold_order_and_determinism():
    g, own = "fixed_axis_wheel", np.zeros((64, 2))
    level = np.where(np.arange(40) % 4 == 0, .40, .399)
    b = make_bank(level)
    got = [bank.assign(b, g, t, own, s, H) for t in range(12) for s, H in ((32, 8), (38, 8), (32, 16))]
    assert got == [bank.assign(b, g, t, own, s, H) for t in range(12) for s, H in ((32, 8), (38, 8), (32, 16))]
    assert all(level[i] == .40 for i in got) and len(set(got)) > 4     # 0.40 is admitted, 0.399 is not; windows differ
    ss = np.random.SeedSequence([C.DONOR_SEED, bank.GENERATOR_INDEX[g], 3, 38, 8])
    order = np.random.default_rng(ss).permutation(40)
    assert bank.assign(b, g, 3, own, 38, 8) == next(i for i in order if level[i] >= .40)     # first admissible in order
    assert bank.assign(make_bank([.399]*9), g, 3, own, 32, 8) == -1


def test_assign_uses_mean_over_the_future_ticks():
    g, own = "fixed_axis_wheel", np.zeros((64, 2))
    assert bank.assign(make_bank([9.], slice(0, 32)), g, 1, own, 32, 8) == -1      # differs only in the context
    assert bank.assign(make_bank([9.], slice(40, 64)), g, 1, own, 32, 8) == -1     # differs only after s + H
    assert bank.assign(make_bank([1.], slice(32, 35)), g, 1, own, 32, 8) == -1     # mean 3/8 < 0.40 (max is 1)
    assert bank.assign(make_bank([1.], slice(32, 36)), g, 1, own, 32, 8) == 0      # mean 4/8
    own = np.ones((64, 2))
    assert bank.assign(make_bank([1.]), g, 1, own, 32, 8) == 0                     # (1, 0) against (1, 1): norm 1
    b = make_bank([1.]); b.u[:] = 1.
    assert bank.assign(b, g, 1, own, 32, 8) == -1                                  # identical actions


def test_bank_save_load_detects_changes(tmp_path):
    b = make_bank([.1, .2]); b.save(tmp_path)
    np.testing.assert_array_equal(bank.Bank.load(tmp_path, "R1").u, b.u)
    np.savez(tmp_path/"R1.npz", ids=b.ids, u=b.u+1e-9)
    with pytest.raises(ValueError, match="sha256"):
        bank.Bank.load(tmp_path, "R1")


# ---------------------------------------------------------------- shortcuts
def linear_run(T, seed, u_scale=1.):
    """Two bodies; x_t = x_{t-1} + 0.9 (x_{t-1} - x_{t-2}) + B u_{t-1}: an exact second-order ARX."""
    g = np.random.default_rng(seed)
    u = g.normal(size=(T-1, 2))*u_scale
    B = np.array([[1., .2], [-.3, .8], [.5, 0.], [0., -.6]])
    x = np.zeros((T, 4)); x[0] = [100., 120., 150., 90.]; x[1] = x[0]+g.normal(size=4)
    for t in range(2, T):
        x[t] = x[t-1]+.9*(x[t-1]-x[t-2])+B@u[t-1]
    return x.reshape(T, 2, 2), u


def test_static_and_constant_velocity():
    c = np.array([[[0., 0.]], [[1., 5.]], [[3., 4.]]])
    np.testing.assert_allclose(shortcuts.static(c, 8), [[[3., 4.]]]*2)
    np.testing.assert_allclose(shortcuts.constant_velocity(c, 8), [[[17., -3.]], [[19., -4.]]])      # ticks s+7, s+8


def test_per_trajectory_arx_recovers_linear_dynamics():
    x, u = linear_run(49, 0)
    H = 8
    other = u[32:40]+np.array([1., -1.])
    branch = np.concatenate([x[:33].reshape(33, 4), np.zeros((H, 4))])
    B = np.array([[1., .2], [-.3, .8], [.5, 0.], [0., -.6]])
    for t in range(33, 33+H):
        branch[t] = branch[t-1]+.9*(branch[t-1]-branch[t-2])+B@other[t-33]
    (own, cf), info = shortcuts.per_trajectory_arx(x[:33], u[:32], [u[32:40], other], H)
    assert info["order"] == 2 and info["lambda"] == .01
    np.testing.assert_allclose(own, x[[39, 40]], atol=1.)
    np.testing.assert_allclose(cf, branch[[39, 40]].reshape(2, 2, 2), atol=1.)
    assert np.abs(x[40]-x[32]).max() > 5. and np.abs(cf-own).max() > 5.         # the recovery is not trivial
    one, _ = shortcuts.per_trajectory_arx(x[:33], u[:32], [u[32:33]], 1)
    np.testing.assert_allclose(one[0][0], x[32])                                # H = 1: the previous tick is the last reading


def test_arx_output_is_clipped_to_the_frame():
    x = np.stack([np.linspace(0., 250., 33), np.linspace(250., 0., 33)], 1)[:, None]
    (p,), _ = shortcuts.per_trajectory_arx(x, np.zeros((32, 2)), [np.zeros((16, 2))], 16)
    np.testing.assert_allclose(p[1, 0], [256., 0.])


def test_ridge_leaves_the_intercept_unpenalised():
    X = np.concatenate([np.random.default_rng(0).normal(size=(50, 2)), np.ones((50, 1))], 1)
    X[:, :2] -= X[:, :2].mean(0)
    W = shortcuts.ridge_fit(X, np.full((50, 1), 100.), 1e6)
    np.testing.assert_allclose(W[:, 0], [0., 0., 100.], atol=1e-6)


def test_pooled_arx_recovers_and_selects_the_penalty():
    runs = [linear_run(65, k, .5) for k in range(6)]
    x, u = linear_run(49, 99, .5)
    val = [(x[:33], u[32:40], x[33:41])]
    m = shortcuts.fit_pooled("g", [r[0] for r in runs], [r[1] for r in runs], val)
    assert m.lam == min(C.ARX_RIDGE_GRID)
    np.testing.assert_allclose(m.predict(x[:33], [u[32:48]], 16)[0], x[[47, 48]], atol=.01)


# ---------------------------------------------------------------- observation model
PHI = np.array([[.6, .15], [-.1, .5]])


def obs_model(nu=5., scale=None):
    S = np.stack([np.array([[.5, .1], [.1, .3]])]*16)
    if scale is not None:
        S = S*np.asarray(scale)[:, None, None]
    return obsmodel.ObsModel("g", PHI, nu, S, S*1.5, {})


def obs_data(model, n, seed, T=65):
    g = np.random.default_rng(seed)
    Y = [np.repeat(g.uniform(5, 250, (1, 2, 2)), T, 0)+np.linspace(0, 1, T)[:, None, None] for _ in range(n)]
    return [model.sample(y, g) for y in Y], Y


def test_obsmodel_recovers_phi_scatter_and_coverage():
    scale = np.where(np.arange(16) < 8, 1., 4.)                        # bins with x >= 128 are four times as noisy
    true = obs_model(scale=scale)
    fit = obsmodel.fit("g", *obs_data(true, 150, 0))
    np.testing.assert_allclose(fit.phi, PHI, atol=.04)
    assert 3. <= fit.nu <= 10. and not fit.record["phi_shrunk"]
    ratio = np.trace(fit.S, axis1=1, axis2=2)/np.trace(true.S, axis1=1, axis2=2)
    assert (np.abs(np.median(ratio)-1.) < .2) and (np.abs(ratio-1.) < .6).all()
    again = obsmodel.fit("g", *obs_data(fit, 150, 1))                  # sample from the fit, fit again
    np.testing.assert_allclose(again.phi, fit.phi, atol=.04)
    chk = obsmodel.check(fit, *obs_data(true, 60, 2))
    assert chk["coverage90"] == pytest.approx(.9, abs=.02) and chk["trajectories"] == 60


def test_obsmodel_likelihood_matches_scipy():
    m = obs_model(nu=4., scale=np.arange(1, 17))
    pos = np.array([[[10., 10.]], [[10., 200.]], [[200., 10.]]])       # bins 0, 3, 12
    r = np.array([[1., -.5], [.3, .8], [-1., .4]])
    e1, e2 = r[1]-PHI@r[0], r[2]-PHI@r[1]
    want = (multivariate_t.logpdf(r[0], shape=m.S0[0], df=4.)+multivariate_t.logpdf(e1, shape=m.S[3], df=4.)
            + multivariate_t.logpdf(e2, shape=m.S[12], df=4.))
    np.testing.assert_allclose(m.log_likelihood(pos+r[:, None], pos[None]), [want])


def test_obsmodel_shrinks_an_unstable_phi():
    g = np.random.default_rng(0)
    Y = [np.full((65, 1, 2), 100.) for _ in range(20)]
    R = [y+np.cumsum(g.normal(size=y.shape), 0)*1. for y in Y]
    R = [y+(1.02**np.arange(65))[:, None, None]*(r-y) for r, y in zip(R, Y)]
    m = obsmodel.fit("g", R, Y)
    assert m.record["phi_shrunk"] and np.abs(np.linalg.eigvals(m.phi)).max() == pytest.approx(C.OBS_RHO_MAX)


# ---------------------------------------------------------------- readers
def test_fit_r1_recovers_positions_and_sigma():
    g = np.random.default_rng(0)
    tids, n = np.repeat(np.arange(15), 12), 180
    pos = g.uniform(40, 216, (n, 1, 2))
    base = g.normal(size=(256, 1408)); base -= base.mean(1, keepdims=True)
    d = g.normal(size=(2, 256, 1408)); d -= d.mean(2, keepdims=True)
    q = ((pos[:, 0]-128.)/128.*.1).astype(np.float32)                  # small signal: LayerNorm stays close to linear
    z = torch.from_numpy(base.astype(np.float32))[None]+torch.einsum("nk,ktd->ntd", torch.from_numpy(q),
                                                                  torch.from_numpy(d.astype(np.float32)))
    noisy = pos+g.normal(size=pos.shape)*2.                            # label noise of 2 px = the attainable sigma
    r = readers.fit_r1(z, noisy, tids, group="g")
    assert r.sigma_px == pytest.approx(2., rel=.2) and r.record["folds"] == 5 and r.record["cv_r2"] > .99
    assert np.sqrt(((r.read(z)-pos)**2).mean()) < .8
    with pytest.raises(ValueError):
        readers.fit_r1(z[:12], pos[:12], tids[:12], group="g")


# ---------------------------------------------------------------- slots
def test_window_errors_rows_readers_and_quantities():
    ye = np.array([[[1., 1.], [0., 0.]], [[2., 2.], [5., 5.]], [[3., 3.], [0., 0.]]])
    cf = ye+np.array([[[3., 4.], [0., 0.]]]*3)
    t = table(3, group=["a", "b", "a"], n_bodies=[1, 2, 1], y_end=ye, y_cf_end=cf)
    own = ye+np.array([[[3., 4.], [0., 0.]], [[0., 3.], [4., 0.]], [[0., 2.], [0., 0.]]])
    order = [2, 0, 1]                                                  # the reads file has its own row order
    reads = {"rows": np.array(order), "SAR/R1/own": own[order], "SAR/R1/cf": own[order],
             "SAR/R2_knn/own": ye[order], "SAR/R2_mlp/own": own[order]}
    rows = np.array([0, 1, 2])
    np.testing.assert_allclose(slots.window_errors(t, rows, reads, "SAR", "R1", "QA1"), [5., 5., 2.])
    np.testing.assert_allclose(slots.window_errors(t, rows, reads, "SAR", "R1", "QA1coll"), [5., 5., 2.])
    np.testing.assert_allclose(slots.window_errors(t, rows, reads, "SAR", "R1", "QA2"), [5., 5., 5.])   # no response: e = d
    reads["SAR/R1/cf"] = (own+(cf-ye)+np.array([0., 1.])*np.array([[[1.], [0.]]]))[order]
    np.testing.assert_allclose(slots.window_errors(t, rows, reads, "SAR", "R1", "QA2"), [1., 1., 1.])
    np.testing.assert_allclose(slots.window_errors(t, rows, reads, "SAR", None, "QA1",
                                                   {"a": "R2_knn", "b": "R2_mlp"}), [0., 5., 0.])
    reads["SAR/R1/own"] = np.full((3, 2, 2), np.nan)
    with pytest.raises(ValueError, match="missing"):
        slots.window_errors(t, rows, reads, "SAR", "R1", "QA1")


@pytest.mark.parametrize("two", [False, True])
def test_n1_numerator_equals_the_denominator(tmp_path, two):
    ci, den, n = np.array([0, 0, 2]), np.array([3., 4., 5.]), 3       # cluster 1 has no window and stays a cluster
    a = {"M": stats.cluster_sums(den, ci, n), "trajectory_ids": np.arange(n), "strata": np.array(["R1"]*n),
         "den": den, "cluster": ci}
    for k, p in enumerate(("oracle", "SAR", "N4", "N5")):
        for suffix, f in (("", .1*(k+1)), ("2", .2*(k+1))):
            a[f"{p}/err{suffix}"] = den*f; a[f"{p}/E{suffix or 1}"] = stats.cluster_sums(den*f, ci, n)
    slot = Slot("R", "QA2", 8)
    out = tmp_path/"rotation"/"slots"; out.mkdir(parents=True)
    np.savez(out/f"{slot.key.replace('/', '_')}.npz", **a)
    (out/"summary.json").write_text(json.dumps({"slots": {slot.key: dict(
        quantity="QA2", horizon=8, second_reader_ok=two, min_signal_ok=True, robustness_ok=True)}}))
    x = slots.load_slot_inputs(tmp_path, "rotation", allow_development=True)[slot]
    n1 = x.nulls["N1"]
    np.testing.assert_array_equal(n1.E1, [7., 0., 5.])
    np.testing.assert_array_equal(n1.E1, x.M)
    assert n1.window_equal_denominator and ((n1.E2 is None) if not two else np.array_equal(n1.E2, x.M))
    assert set(x.nulls) == {"N1", "N4", "N5"}
    certify._validate(slot, x)


# ---------------------------------------------------------------- reference
def test_geometric_median_known_points():
    quad = np.array([[0., 0.], [6., 0.], [8., 8.], [0., 4.]])          # convex: the median is the crossing of the diagonals
    np.testing.assert_allclose(reference.geometric_median(quad), [2.4, 2.4], atol=1e-4)
    heavy = np.array([[1., 2.]]*5+[[100., 0.], [0., 100.]])            # a point with more than half the weight
    np.testing.assert_allclose(reference.geometric_median(heavy), [1., 2.], atol=1e-6)
    np.testing.assert_allclose(reference.geometric_median(quad.reshape(4, 1, 2)), [2.4, 2.4], atol=1e-4)


def test_geometric_median_started_on_a_sample_point():
    X = np.array([[0., 0.], [10., 1.], [10., -1.], [-1., 10.], [-1., -10.]])      # coordinate median = X[0], not optimal
    cost = lambda p: np.linalg.norm(X-p, axis=1).sum()
    grid = min(cost(np.array([a, 0.])) for a in np.linspace(0., 10., 101))
    assert cost(X[0]) == pytest.approx(40.19950248)                    # the old early return answered X[0]
    got = reference.geometric_median(X)
    assert cost(got) <= grid+1e-3 and cost(got) == pytest.approx(38.50571212, abs=1e-6)
    np.testing.assert_allclose(got, [4.52675489, 0.], atol=1e-4)


# ---------------------------------------------------------------- ids
def test_split_ids_of_a_one_scene_generator_are_the_old_ranges():
    want = {"validation": range(1600, 1800), "test": range(1800, 2000), "certification": range(12000, 12200),
            "qualification": range(300, 500), "obs_fit": range(0, 200), "obs_check": range(200, 300),
            "arx": range(500, 900)}
    for split, r in want.items():
        assert ids.scene_split_ids("R1", split) == list(r), split
    assert ids.scene_split_ids("R1", "validation", 3) == [1600, 1601, 1602]
    assert ids.CERTIFICATION_EXTENSION == range(220000, 230000)


def test_split_ids_of_a_multi_scene_generator(monkeypatch):
    class T:
        def __init__(self, t):
            self.code = ("C1", "C2", "C3", "C5")[t % 4]
    monkeypatch.setattr(ids, "generator", lambda g: type("G", (), {"traj": staticmethod(T)}))
    got = ids.scene_split_ids("C2", "certification")
    assert len(got) == len(set(got)) == 200 and all(t % 4 == 1 for t in got)
    assert got[:50] == list(range(12001, 12200, 4)) and got[50] == 220001       # then the registered extension


# ---------------------------------------------------------------- end to end
@pytest.mark.slow
def test_cli_smoke_rotation_fake_encoder(tmp_path):
    spec = importlib.util.spec_from_file_location("exam_e2_cli", REPO/"tools"/"physics_exam_v2"/"exam_e2.py")
    cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
    cli.main(["all", "--e2", str(tmp_path/"e2"), "--features-root", str(tmp_path/"f"), "--system", "rotation", "--smoke",
              "--smoke-trajectories", "4", "--fake-encoder", "--smoke-k-sigma", "0.05"])
    from po_jepa.physics_exam_v2.e2 import io
    got = io.load_slot_inputs(tmp_path/"e2", "rotation", allow_development=True)
    assert {s.key for s in got} == {Slot("R", q, H).key for q in ("QA1", "QA2") for H in (8, 16)}
    for slot, x in got.items():
        certify._validate(slot, x)
        assert x.M.shape == (8,) and x.M.sum() > 0                     # 4 certification trajectories of each of R1, R2
    summary = json.loads((tmp_path/"e2"/"rotation"/"slots"/"summary.json").read_text())
    assert summary["smoke"] is True

"""DSET1b: simulator-fit coefficient readout of M1 / M2 over a window of any length (physlaw.fit_readout) and the
scanner gate I1a-fit (tools/physlaw_scan.py). Declared readout: the registered 32-tick context (spec v1.2, Jerry 2026-12-16);
segment notes docs/segments/DSET1b.md.
"""
import copy
from dataclasses import fields, replace
import inspect
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from po_jepa.physlaw import core, mechanics, time_index
from po_jepa.physlaw import fit_readout as tr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import physlaw_scan as scan  # noqa: E402

M1, M2 = "oscillator_net", "forced_bodies"
GAP_PX = .01                 # fit model vs reference simulator at the truth (f = 2.3 px)


def sim(system, tid, mode="train"):
    return scan.simulate((system, mode, tid, None, None, None))


def scene_of(system, r):
    return tr.Scene(system, r["n"], r["topology"] if system == M1 else None, None if system == M1 else r["params"]["mode"])


def truth_vector(system, r, first=-1):
    m = core.model(system)
    return tr.true_theta(scene_of(system, r), m.setup(r["tid"]), r["states"][first-m.first_tick()])


# ———————————————————— what the estimator knows ————————————————————

def test_scene_label_holds_only_the_allowed_fields():
    assert [f.name for f in fields(tr.Scene)] == ["system", "n", "topology", "mode"]
    assert tr.Scene(M1, 3, "triangle").edges == mechanics.TOPOLOGIES["triangle"]
    for bad in (dict(system=M1, n=2, topology="triangle"), dict(system=M1, n=3, topology=None), dict(system=M1, n=2, topology="dumbbell", mode="push0"),
                dict(system=M2, n=2, mode=None), dict(system=M2, n=2, mode="pull"), dict(system=M2, n=2, mode="push0", topology="dumbbell"),
                dict(system=M2, n=0, mode="push0"), dict(system=M2, n=5, mode="push0")):
        with pytest.raises(ValueError):
            tr.Scene(**bad)


def test_every_coefficient_on_stage_is_an_unknown():
    lay = tr.layout(tr.Scene(M1, 3, "triangle"))
    assert lay["coefs"] == ["log_m0", "log_m1", "log_m2", "log_k", "gamma"]
    assert lay["names"][5:8] == ["rest_01", "rest_12", "rest_02"] and len(lay["names"]) == 5+3+12
    assert lay["lower"][4] == 0. and (lay["lower"][5:8] == tr.REST_MIN).all() and np.isinf(lay["lower"][:4]).all()
    lay = tr.layout(tr.Scene(M2, 3, mode="push0"), hidden_actions=1)
    assert lay["coefs"] == ["log_m0", "log_m1", "log_m2", "gamma", "mu", "ratio"]
    assert lay["names"][-2:] == ["u0_x", "u0_y"] and len(lay["names"]) == 6+12+2
    assert list(lay["lower"][3:6]) == [0., 0., 1.]
    assert list(lay["lower"][-2:]) == [-.5, -.5] and list(lay["upper"][-2:]) == [.5, .5] and np.isinf(lay["upper"][:-2]).all()
    assert tr.STARTS == (0., -1., 1.)


@pytest.mark.parametrize("system", (M1, M2))
def test_prior_is_the_training_distribution(system):
    m = core.model(system)
    draws = [core.draw_params(system, m.COEFS, m.COMBOS, "train", tid)[0] for tid in range(1600)]
    for name, c in m.COEFS.items():
        if not isinstance(c, core.Coef):
            continue
        x = np.array([math.log(d[name]) if c.log else d[name] for d in draws])
        mean, sd = tr.prior_moments(c)
        assert abs(x.mean()-mean) < .1*sd and abs(x.std()/sd-1.) < .1, name
    m = core.model(M2)
    lay = tr.layout(tr.Scene(M2, 2, mode="uniform"))
    assert np.allclose(lay["prior_mean"][2:], [tr.prior_moments(m.COEFS[k])[0] for k in ("gamma", "mu", "ratio")])
    assert np.allclose(lay["prior_sd"][:2], math.log(4.)/math.sqrt(12.))
    with pytest.raises(ValueError):
        tr.prior_moments(core.Coef(.5, 2., p_zero=.2))


def test_window_actions_follow_the_time_index_protocol():
    u = scan.actions(M1, 3)
    whole = tr.window_actions(u, -1, 32, False)
    assert whole.shape == (33, 2) and not whole[0].any() and np.array_equal(whole[1:], u)
    ctx = tr.window_actions(u, 7, 16, True)          # pair context K = 8 at t0 = 16: frames 7..16
    assert ctx.shape == (9, 2) and np.isnan(ctx[0]).all() and np.array_equal(ctx[1:], u[8:16])
    first = tr.window_actions(u, -1, 8, True)        # earliest context: the reader is not told that its first frame is tick -1
    assert np.isnan(first[0]).all() and np.array_equal(first[1:], u[:8])
    assert abs(tr.U_PRIOR_SD-math.sqrt(.8/12.)) < 1e-12
    for a, b in ((-2, 5), (5, 5), (5, 33), (5.0, 9)):
        with pytest.raises(ValueError):
            tr.window_actions(u, a, b, False)


def test_scanner_windows_and_observation():
    m = core.model(M2)
    r = sim(M2, 11)
    assert scan.fit_windows(m, r, "traj") == [(-1, 32, False)]
    assert scan.fit_windows(m, r, "ctx8") == [(scan.STARTS[t % 5]-9, scan.STARTS[t % 5], True) for t in (11, 13)]
    assert scan.fit_windows(m, r, "ctx24") == [(-1, 24, True)]
    assert scan.fit_windows(m, r, "ctx32") == [(-1, 32, True)]          # the registered context t0 = 32 on 32-tick data
    long = dict(r, u=np.zeros((64, 2)))
    assert scan.fit_starts(64, 32) == (32, 38, 44, 50, 56)
    assert scan.fit_windows(m, long, "ctx32") == [(38-33, 38, True), (50-33, 50, True)]     # two registered starts per id
    obs = scan.fit_observation(m, r, "ctx24")
    assert set(obs) == {"tid", "w", "scene", "observed", "u", "ticks"}
    assert obs["observed"].shape == (26, r["n"], 2) and obs["u"].shape == (25, 2)
    assert np.isnan(obs["u"][0]).all() and not np.isnan(obs["u"][1:]).any()
    assert np.isnan(scan.fit_observation(m, r, "ctx8", 1)["u"][0]).all() and scan.fit_observation(m, r, "ctx8", 1)["ticks"][1] == scan.STARTS[13 % 5]
    assert scan.fit_observation(m, r, "ctx32")["observed"].shape == (34, r["n"], 2)
    noise = np.concatenate([(scan.fit_observation(m, sim(M2, t), "traj")["observed"]-sim(M2, t)["pos"]).ravel() for t in (11, 12)])
    assert abs(noise.std()/scan.F_PX-1.) < .15 and abs(noise.mean()) < .5
    assert np.array_equal(obs["observed"], scan.fit_observation(m, r, "ctx24")["observed"])
    assert not np.array_equal(obs["observed"], scan.fit_observation(m, r, "ctx32")["observed"][:26])     # noise per window


# ———————————————————— no leak: hidden truth changed, observation unchanged → estimate unchanged ————————————————————

@pytest.mark.parametrize("system,tid", ((M1, 6), (M2, 11)))
def test_estimate_ignores_hidden_truth(system, tid, monkeypatch):
    m = core.model(system)
    r = sim(system, tid)
    other = copy.deepcopy(r)
    for k in other["params"]:
        if k != "mode":                          # the action coupling is the declared scene label
            other["params"][k] = 1.2345
    other["coords"] = {c: 9. for c in other["coords"]}
    other["meta"] = {"mode": "train", "zero": ()}
    for k in ("states", "energy", "work", "diss", "momentum", "angmom"):
        other[k] = np.asarray(other[k])*0.+7.
    other["events"], other["E_scale"], other["color_index"] = [], 1., ()
    a, b = scan.fit_observation(m, r, "ctx8"), scan.fit_observation(m, other, "ctx8")
    assert np.array_equal(a["observed"], b["observed"]) and np.array_equal(a["u"], b["u"], equal_nan=True) and a["scene"] == b["scene"]
    # the fit itself cannot reach a setup, a parameter draw, a geometry or the reference simulator
    def forbidden(*args, **kw):
        raise AssertionError("the estimator touched the hidden truth")
    for name in ("setup", "geometry", "trajectory", "initial", "tick", "start", "coordinates", "masses"):
        monkeypatch.setattr(type(m), name, forbidden, raising=False)
    monkeypatch.setattr(core, "draw_params", forbidden)
    monkeypatch.setattr(core, "rng", forbidden)
    ea, eb = scan.fit_estimate(a), scan.fit_estimate(b)
    assert ea["coords"] == eb["coords"] and ea["cost"] == eb["cost"]
    shifted = dict(a, observed=a["observed"]+np.linspace(0., 6., a["observed"].size).reshape(a["observed"].shape))
    assert scan.fit_estimate(shifted)["coords"] != ea["coords"]          # and it does depend on what it is shown
    assert list(inspect.signature(tr.estimate).parameters) == ["scene", "observed", "u", "noise_sd", "max_nfev"]


# ———————————————————— the fit model is the reference simulator ————————————————————

@pytest.mark.parametrize("system,tid", ((M1, 4), (M1, 6), (M1, 5), (M2, 5), (M2, 7), (M2, 6), (M2, 11)))
def test_fit_model_matches_reference_at_the_truth(system, tid):
    """Walls (M1 4; M2 6), both topologies, damping (M1 5; M2 5, 7), friction stops (M2 5, 7, 11), all three couplings."""
    r = sim(system, tid)
    model = tr.FitModel(scene_of(system, r), tr.window_actions(r["u"], -1, 32, False))
    out = model.simulate(truth_vector(system, r)[None])[0]
    assert out.shape == r["pos"].shape and np.abs(out-r["pos"]).max() < GAP_PX
    # a window anywhere in the trajectory, the first action passed as an unknown
    u = tr.window_actions(r["u"], 11, 20, True)
    theta = np.concatenate((truth_vector(system, r, 11), r["u"][11]))
    mid = tr.FitModel(scene_of(system, r), u).simulate(theta[None])[0]
    assert np.abs(mid-r["pos"][12:22]).max() < GAP_PX
    assert np.abs(tr.FitModel(scene_of(system, r), u).simulate(theta[None], 4)[0]-r["pos"][12:17]).max() < GAP_PX


def test_fit_model_reference_cases_cover_every_term():
    kinds = {e[1] for system, tid in ((M1, 4), (M2, 5), (M2, 6), (M2, 7)) for e in sim(system, tid)["events"]}
    assert {"wall", "stick"} <= kinds
    assert sim(M1, 5)["params"]["gamma"] > .2 and sim(M1, 5)["topology"] == "triangle" and sim(M1, 6)["topology"] == "dumbbell"
    assert all(sim(M2, 7)["params"][k] > .1 for k in ("gamma", "mu"))
    assert {sim(M2, t)["params"]["mode"] for t in (5, 6, 7)} == {"push0", "gravity", "uniform"}


def test_fit_model_disc_collision_and_slip_start():
    """A head-on elastic collision of unequal masses and a stuck body that starts to slip when the push exceeds mu_s."""
    m = core.model(M2)
    s = m.setup(0, params={"m0": .6, "m1": 1.9, "gamma": 0., "mu": .3, "ratio": 1.4, "mode": "push0"})
    s = replace(s, geometry={"n": 2, "x0": np.array([[80., 128.], [150., 131.]]), "v0": np.array([[8., 0.], [0., 0.]])})
    u = np.zeros((32, 2)); u[20:26] = (.4, .3)
    rec = {}
    states = m.trajectory(s, u, record=rec)
    kinds = [e[1] for e in rec["events"]]
    assert "collision" in kinds and "stick" in kinds and "slip" in kinds
    scene = tr.Scene(M2, 2, mode="push0")
    out = tr.FitModel(scene, tr.window_actions(u, -1, 32, False)).simulate(tr.true_theta(scene, s, states[0])[None])[0]
    assert np.abs(out-m.readout_target(states, s)).max() < GAP_PX


def test_fit_model_static_friction_band():
    """A body at rest stays stuck while mu_k < |a_ext| <= mu_s and slips once the push exceeds mu_s."""
    m = core.model(M2)
    s = m.setup(0, params={"m0": 1., "gamma": 0., "mu": .3, "ratio": 1.4, "mode": "push0"})
    s = replace(s, geometry={"n": 1, "x0": np.array([[100., 128.]]), "v0": np.array([[0., 0.]])})
    u = np.zeros((32, 2)); u[4:12] = (.2, 0.); u[16:24] = (.3, 0.)          # F0 u / m = 0.35 (inside the band), then 0.525
    rec = {}
    states = m.trajectory(s, u, record=rec)
    pos = m.readout_target(states, s)
    assert np.array_equal(pos[:18], np.broadcast_to(pos[0], (18, 1, 2))) and pos[-1, 0, 0] > pos[0, 0, 0]+5.
    scene = tr.Scene(M2, 1, mode="push0")
    out = tr.FitModel(scene, tr.window_actions(u, -1, 32, False)).simulate(tr.true_theta(scene, s, states[0])[None])[0]
    assert np.abs(out-pos).max() < GAP_PX


def test_batch_rows_are_independent():
    r = sim(M2, 7)
    model = tr.FitModel(scene_of(M2, r), tr.window_actions(r["u"], -1, 32, False))
    theta = truth_vector(M2, r)
    other = theta.copy(); other[:3] += .3; other[4] = .5
    both = model.simulate(np.stack((theta, other, theta)))
    assert np.array_equal(both[0], both[2]) and np.allclose(both[0], model.simulate(theta[None])[0], atol=1e-12)
    assert np.allclose(both[1], model.simulate(other[None])[0], atol=1e-12) and np.abs(both[1]-both[0]).max() > 1.


# ———————————————————— the fit ————————————————————

def test_stages_grow_to_the_whole_window():
    assert tr.stages(33) == [8, 16, 32, 33] and tr.stages(9) == [8, 9] and tr.stages(8) == [8] and tr.stages(5) == [5]
    assert tr.stages(65) == [8, 16, 32, 64, 65]


def test_problem_checks_shapes_and_cost_terms():
    r = sim(M1, 6)
    scene = scene_of(M1, r); u = tr.window_actions(r["u"], -1, 32, False)
    with pytest.raises(ValueError):
        tr.Problem(scene, r["pos"][:-1], u, 2.3)
    with pytest.raises(ValueError):
        tr.Problem(scene, r["pos"], u, 0.)
    with pytest.raises(ValueError):
        tr.FitModel(scene, np.vstack((u[:5], [[np.nan, 0.]], u[6:])))
    with pytest.raises(ValueError):
        tr.FitModel(scene, u*3.)
    prob = tr.Problem(scene, r["pos"], u, 2.3)
    theta = truth_vector(M1, r)
    res = prob.residuals(theta)
    assert res.size == 34*2*2+4                                  # data + one prior term per coefficient
    assert np.abs(res[:-4]).max() < GAP_PX/2.3
    assert np.allclose(res[-4:], (theta[:4]-prob.lay["prior_mean"])/prob.lay["prior_sd"])
    off = prob.residuals(theta+np.eye(len(theta))[5]*2.3)        # x of body 0 at the first frame, one noise sd
    assert abs(off[0]-1.) < 1e-9
    J = prob.jacobian(theta)
    assert J.shape == (res.size, theta.size) and np.allclose(np.diag(J[-4:, :4]), 1./prob.lay["prior_sd"])
    start = prob.start(-1.)
    assert np.allclose(start[:3], prob.lay["prior_mean"][:3]-prob.lay["prior_sd"][:3]) and start[3] == 0.     # gamma clipped
    assert np.allclose(start[5:9], r["pos"][0].ravel()) and np.allclose(start[9:13], (r["pos"][1]-r["pos"][0]).ravel())
    assert abs(start[4]-np.hypot(*(r["pos"][:, 1]-r["pos"][:, 0]).T).mean()) < 1e-9


@pytest.mark.parametrize("system,tid,coords,tol", ((M1, 6, ("log_m0", "log_m1", "log_k", "gamma"), .03),
                                                  (M2, 2, ("log_m0", "log_m1", "gamma", "mu"), .03)))
def test_recovers_the_truth_without_noise(system, tid, coords, tol):
    """Reference-simulator positions, almost no noise weight on the prior: the fit returns the true coefficients."""
    r = sim(system, tid)
    e = tr.estimate(scene_of(system, r), r["pos"], tr.window_actions(r["u"], -1, 32, False), .02)
    for c in coords:
        assert abs(e["coords"][c]-r["coords"][c]) < tol, (c, e["coords"][c], r["coords"][c])
    assert e["cost"] == min(e["costs"]) and len(e["costs"]) == len(tr.STARTS)
    assert e["dof"] == r["pos"].size-len(e["theta"]) and 0. <= e["chi2"] <= 2.*e["cost"]


def test_shared_entry_takes_starts_and_stages():
    r = sim(M1, 6)
    prob = tr.Problem(scene_of(M1, r), r["pos"], tr.window_actions(r["u"], -1, 32, False), .02)
    e = tr.fit(prob, starts=(0.,), stage_list=(12, 33))
    assert len(e["costs"]) == 1 and e["start"] == 0. and abs(e["coords"]["log_k"]-r["coords"]["log_k"]) < .03
    for bad in ((8, 16), (33, 8, 33), ()):
        with pytest.raises(ValueError):
            tr.fit(prob, stage_list=bad)


def test_hidden_action_is_recovered():
    r = sim(M1, 6)
    first = next(t for t in range(10, 20) if r["u"][t].any())
    u = tr.window_actions(r["u"], first, 32, True)
    e = tr.estimate(scene_of(M1, r), r["pos"][first+1:], u, .02)
    assert np.allclose(e["theta"][-2:], r["u"][first], atol=.02) and e["names"][-2:] == ["u0_x", "u0_y"]
    prob = tr.Problem(scene_of(M1, r), r["pos"][first+1:], u, 2.3)
    res = prob.residuals(e["theta"])                              # the action that is not given carries its own prior
    assert np.allclose(res[-2:], e["theta"][-2:]/tr.U_PRIOR_SD) and prob.lay["n_prior"] == 6
    assert e["dof"] == r["pos"][first+1:].size-len(e["theta"])


def test_unidentifiable_masses_stay_at_the_prior():
    """M2 gravity coupling: nothing depends on the masses, the estimate is the prior mean (and is never judged)."""
    r = sim(M2, 3)
    assert r["params"]["mode"] == "gravity" and math.isnan(r["coords"]["log_m0"])
    obs = scan.fit_observation(core.model(M2), r, "ctx8")
    e = scan.fit_estimate(obs)
    assert abs(e["coords"]["log_m0"]) < 1e-6


# ———————————————————— statistics and certification ————————————————————

def fake(system, n=120):
    m = core.model(system)
    g = np.random.default_rng(0)
    sims, rows = [], []
    for tid in range(n):
        coords = {c: float(g.normal()) for c in m.COORDS}
        mode = ("push0", "uniform", "gravity")[tid % 3]
        if system == M2 and mode == "gravity":
            coords["log_m0"] = float("nan")
        sims.append({"tid": tid, "coords": coords, "topology": "dumbbell" if tid % 2 else "triangle", "params": {"mode": mode, "mu": .1*(tid % 4)},
                     "meta": {"combo": ("m0", "k") if tid % 4 == 0 else None, "extrap": "k" if tid % 4 == 1 else None}})
        rows.append({"coords": {c: (v+.1*g.normal() if np.isfinite(v) else 0.) for c, v in coords.items()}, "given_action": tid % 5 != 0})
    return m, sims, rows


def test_fit_stats_masks_and_line():
    m, sims, rows = fake(M1)
    out, joint = scan.fit_stats(m, sims, rows)
    assert out["log_m0"]["n"] == out["log_m1"]["n"] == 96 and out["log_k"]["n"] == out["gamma"]["n"] == 120     # mass: action only
    assert all(v["status"] == "pass" and v["r2"] > .9 and v["ci"][0] >= scan.I1A_LINE for v in out.values())
    assert set(out["log_k"]["by_scene"]) == {"dumbbell", "triangle"} and joint["worst_direction_r2"] > .9 and joint["n"] == 96
    for row in rows:
        row["coords"]["log_k"] = 0.                               # an estimator that returns the prior mean
    out, _ = scan.fit_stats(m, sims, rows)
    assert out["log_k"]["status"] == "fail" and out["log_k"]["r2"] < .1 and out["gamma"]["status"] == "pass"
    sel, _ = scan.fit_stats(m, sims, rows, lambda r, c: scan.COORD_COEF[c] in (r["meta"]["combo"] or ()))
    assert sel["log_k"]["n"] == 30 and sel["log_m0"]["n"] == 24 and sel["gamma"]["status"] == "pending"
    m2, sims2, rows2 = fake(M2)
    out2, _ = scan.fit_stats(m2, sims2, rows2)
    assert out2["log_m0"]["n"] == sum(1 for t in range(120) if t % 3 != 2 and t % 5 != 0)        # NaN truth is never judged
    assert {"push0", "uniform", "gravity"} <= set(out2["mu"]["by_scene"])
    assert scan.fit_strata(m2, {"params": {"mode": "push0", "mu": 0.}}) == ("push0", "mu=0")
    assert scan.fit_strata(m2, {"params": {"mode": "push0", "mu": .2}})[1] == "mu<=0.2" and scan.fit_strata(m2, {"params": {"mode": "push0", "mu": .21}})[1] == "mu>0.2"


def test_certification_takes_the_declared_readout():
    assert core.LawModel.I1A_READOUT is None
    assert core.model(M1).I1A_READOUT == core.model(M2).I1A_READOUT == "ctx32" and scan.FIT_WINDOWS["ctx32"] == 32
    assert scan.FIT_GATE not in scan.GATES
    m = core.model(M1)
    ctx = {c: {"status": "fail", "r2": .1, "ci": (0., .2)} for c in m.COORDS}
    res = {"I1a": {"obs": {"coords": ctx}}}
    assert scan.declared_i1a(m, res) == (None, "simulator-fit:ctx32")
    res[scan.FIT_GATE] = {"windows": {"ctx8": {"coords": {}}}}
    assert scan.declared_i1a(m, res)[0] is None                   # another window is not the declared one
    fit = {c: {"status": "pass", "r2": .9, "ci": (.8, .95), "n": 300} for c in m.COORDS}
    res[scan.FIT_GATE]["windows"]["ctx32"] = {"coords": fit}
    assert scan.declared_i1a(m, res) == (fit, "simulator-fit:ctx32")
    full = {"I0": {"pass": True}, "I3": {"pass": True}, "I7": {"pass": True}, "I4": {"pass": True, "median": 8.},
            "I6": {"status": {c: "pass" for c in m.COORDS}, "n_coord": {c: 1600 for c in m.COORDS}},
            "I1b": {c: {"ends": {"pass": True, "median": 9., "share_below_f": .1}} for c in m.COORDS}, "I2": {"pass": None}, **res}
    rec = {r["item"]: r for r in scan.certification_records(M1, full)}["log_k"]["gates"]["I1a-obs"]
    assert rec["status"] == "pass" and rec["readout"] == "simulator-fit:ctx32" and rec["threshold"] == .6 and rec["n"] == 300
    assert rec["context8_probe"]["status"] == "fail"
    del full[scan.FIT_GATE]
    rec = {r["item"]: r for r in scan.certification_records(M1, full)}["log_k"]["gates"]["I1a-obs"]
    assert rec["status"] == "pending" and rec["context8_probe"]["value"] == .1
    assert time_index.K_CONTEXT == 8 and scan.I1A_LINE == .6      # the line and the context protocol are untouched

"""LPHYS: learned-physics checks (runtime/learned_physics.py, tools/learned_physics.py) and the nearest-neighbour rows of
runtime/reference_predictors.py.

Cache fixture: van_der_pol:40 with the fake encoder (test_act_action_check.vdp_cache: train 0-31, test 36-39, five
starts each). Expected numbers are recomputed here with numpy: the Van der Pol and double-well fields and their RK4
written out, LN distances, least squares and sandwich standard errors by hand, statistics on hand-made arrays; not
with the helpers under test.
"""

import copy
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from po_jepa import datasets, systems
from po_jepa.runtime import action_check, cache, comparison, evaluation, learned_physics as lp, reference_predictors as rp, v7jobs
from test_act_action_check import (FULL, TEST_IDS, VDP, ReadsActions, _controls, _d, _job, _ln, _loader, _tool, _val_probe,
                                   _vdp_rk4, encode, env, vdp_cache, vdp_truth)  # noqa: F401
from test_leval_ladder_eval import reference_fit  # noqa: F401
from test_s25c_long_horizon import ROOT, active, real  # noqa: F401
from test_s25f_state_readout import caches, readout_inputs  # noqa: F401

STARTS = (0, 5, 10, 15, 20)


def _as_real():
    original = cache._read_v7_cache

    def as_real(path, m, sha):
        m = copy.deepcopy(m)
        m["generation"].update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=cache.CHECKPOINT_SHA,
                               encoder_load_report=dict(sha256=cache.CHECKPOINT_SHA, encoder_key="target_encoder", strict=True,
                                                        missing_keys=[], unexpected_keys=[]))
        return original(path, m, sha)
    return original, as_real


def _module_truth(cache_dir, out, system):
    """truth of the tool, written once per module (the `real` patch applied by hand for the module scope)."""
    original, as_real = _as_real()
    old_spec, old_env, old_verified = datasets.active(), dict(os.environ), dict(cache._VERIFIED_CACHE)
    cache._read_v7_cache = as_real
    cache._VERIFIED_CACHE.clear()
    try:
        _tool("learned_physics").main(["truth", "--system", system, "--trajectories", "40", "--features", str(cache_dir),
                                       "--output", str(out)])
    finally:
        cache._read_v7_cache = original
        cache._VERIFIED_CACHE.clear(); cache._VERIFIED_CACHE.update(old_verified)
        os.environ.clear(); os.environ.update(old_env)
        datasets._set_for_tests(old_spec)
    return out


@pytest.fixture(scope="module")
def lp_truth(vdp_cache, tmp_path_factory):
    return _module_truth(vdp_cache, tmp_path_factory.mktemp("lphys-truth")/"van_der_pol.json", "van_der_pol")


def _vdp_field(q, u, mu=.5):
    return np.array([q[1]+u[0], mu*(1-q[0]*q[0])*q[1]-q[0]+u[1]])


def _dw_field(q, u, coupling=.25, tilt=0.):
    """double_well written out: dx = x - x^3 - c y + tilt + u_x, dy = -y - c x + u_y (simulation.vector_field at the
    defaults; the tilt enters as a constant force on x, variants' convention checked against system.vfield below)."""
    return np.array([q[0]-q[0]**3-coupling*q[1]+tilt+u[0], -q[1]-coupling*q[0]+u[1]])


def _rk4(field, q, actions, **params):
    q = np.array(q, dtype=np.float64); h = .25/128
    for u in np.asarray(actions, dtype=np.float64):
        for _ in range(128):
            k1 = field(q, u, **params); k2 = field(q+h*k1/2, u, **params)
            k3 = field(q+h*k2/2, u, **params); k4 = field(q+h*k3, u, **params)
            q = q+h*(k1+2*k2+2*k3+k4)/6
    return q


# ---------------------------------------------------------------- B: reversed path

def test_reverse_controls_by_hand(active):
    """Window [3, 11) of FULL (segments 4,4,8,... ticks): the reversed path has the negated values in reverse order on
    the mirrored boundaries, origin at the window's end, and reversing twice gives the window back."""
    active(VDP)
    c = _controls(*FULL, start=3, total=8)
    r = lp.reverse_controls(c)
    n = int(c.n_segments[0])
    ends = c.ends[0, :n].tolist(); starts = c.starts[0, :n].tolist()
    assert r.starts[0, :n].tolist() == [8-e for e in ends[::-1]] and r.ends[0, :n].tolist() == [8-s for s in starts[::-1]]
    forward, backward = action_check.tick_actions(c), action_check.tick_actions(r)
    np.testing.assert_allclose(backward, -forward[::-1], rtol=0, atol=1e-12)
    # the window's own ticks 3..10 of FULL (physical): .1,-.2 x1 (tick 3); 0,0 x4; .3,.4 x3
    np.testing.assert_allclose(forward, [[.1, -.2]]+[[0., 0.]]*4+[[.3, .4]]*3, atol=1e-12)
    assert float(r.source_origin_seconds[0]) == pytest.approx(float(c.source_origin_seconds[0])+8*.25)
    assert r.source_ids == ("reversed-action",) and torch.equal(r.duration, c.duration)
    twice = lp.reverse_controls(r)
    np.testing.assert_allclose(action_check.tick_actions(twice), forward, rtol=0, atol=1e-12)
    # the main evaluation's T/2 split of the reversed path keeps the values tick by tick
    np.testing.assert_allclose(action_check.tick_actions(action_check.direct_controls(r, r.duration)), backward, atol=1e-12)
    with pytest.raises(ValueError, match="one window"):
        lp.reverse_controls(None)


@pytest.mark.parametrize("scene", ["van_der_pol", "double_well"])
def test_simulate_against_written_out_fields(scene, active):
    """lp.simulate (the base scene's own field) against the fields written out here, and the variant integrator at the
    default parameters against it; then a changed parameter against the written-out field with that parameter."""
    active(datasets.parse(f"{scene}:40"))
    system = systems.get()
    field = _vdp_field if scene == "van_der_pol" else _dw_field
    states, _ = system.frames(37)
    u = systems.command_ticks(systems.commanded_controls(37))
    for s, t in ((0, 1), (5, 4), (20, 8)):
        end = lp.simulate(system, states[s], u[s:s+t])
        np.testing.assert_allclose(end, _rk4(field, states[s], u[s:s+t]), rtol=0, atol=1e-12)
        np.testing.assert_allclose(end, states[s+t], rtol=0, atol=1e-9)                 # replay of the trajectory
    names = lp.PARAMETERS[scene]
    default = [datasets.active().knobs.param(scene, n) for n in names]
    starts = np.stack([states[0], states[5], states[20]]); acts = np.stack([u[0:4], u[5:9], u[20:24]])
    np.testing.assert_allclose(lp.simulate_batch(system, names, default, starts, acts),
                               np.stack([_rk4(field, q, a) for q, a in zip(starts, acts)]), rtol=0, atol=1e-12)
    changed = {"van_der_pol": dict(mu=.8), "double_well": dict(coupling=.4, tilt=.1)}[scene]
    np.testing.assert_allclose(lp.simulate_batch(system, names, [changed[n] for n in names], starts, acts),
                               np.stack([_rk4(field, q, a, **changed) for q, a in zip(starts, acts)]), rtol=0, atol=1e-12)


def test_simulate_advection_diffusion_replays_the_fields(active):
    active(datasets.parse("advection_diffusion:40"))
    system = systems.get()
    fields = system.fields(38)
    u = systems.command_ticks(systems.commanded_controls(38))
    for s, t in ((0, 2), (10, 8)):
        np.testing.assert_allclose(lp.simulate(system, fields[s], u[s:s+t]), fields[s+t], rtol=0, atol=1e-9)
    # forward then the reversed path: diffusion does not undo itself (the field is smoother than the start)
    end = lp.simulate(system, fields[10], u[10:18])
    back = lp.simulate(system, end, -u[10:18][::-1])
    assert np.abs(back-fields[10]).max() > 1e-6 and back.var() < fields[10].var()
    with pytest.raises(ValueError, match="256x256"):
        lp.simulate(system, fields[0][:16], u[:1])


def test_readout_state_pools_the_field(active):
    active(datasets.parse("advection_diffusion:40"))
    field = np.arange(256*256, dtype=np.float64).reshape(256, 256)
    from po_jepa.runtime import state_readout
    pooled = field.reshape(16, 16, 16, 16).mean((1, 3)).reshape(-1)
    np.testing.assert_array_equal(lp.readout_state("advection_diffusion", field), state_readout.target("advection_diffusion", pooled, {}))


# ---------------------------------------------------------------- truth tool

def test_truth_tool(vdp_cache, lp_truth, real, env, tmp_path, monkeypatch):
    t = json.loads(lp_truth.read_text())
    assert (t["kind"], t["dataset"], t["system"], t["split"], t["units"], t["limit"]) == \
        ("learned_physics_truth", VDP.tag, "van_der_pol", "test", "px", None)
    assert t["parameters"] == {"mu": .5} and t["reversed_refused"] == 0
    assert [(w["trajectory_id"], w["start_tick"], w["duration_cycles"]) for w in t["windows"]] == \
        [(i, s, d) for i in TEST_IDS for s in STARTS for d in (1., 2., 4., 8.)]
    report = json.loads((vdp_cache/"report.json").read_text())
    shas = {r["trajectory_id"]: r["manifest_sha256"] for r in report["records"]}
    for w in t["windows"][::3]:
        tid, s, d = w["trajectory_id"], w["start_tick"], int(w["duration_cycles"])
        states, _ = systems.get().frames(tid)
        u = systems.command_ticks(systems.commanded_controls(tid))[s:s+d]
        assert w["manifest_sha256"] == shas[tid]
        np.testing.assert_array_equal(w["actions"], u)
        np.testing.assert_array_equal(w["state_start"], states[s]); np.testing.assert_array_equal(w["state_end"], states[s+d])
        np.testing.assert_allclose(w["y_start"], states[s]*27., atol=0); np.testing.assert_allclose(w["y_end"], states[s+d]*27., atol=0)
        np.testing.assert_allclose(w["y_reversed"], _vdp_rk4(states[s+d], -u[::-1])*27., rtol=0, atol=1e-9)
    # the reversed path does not lead back (Van der Pol is not reversible): the ideal surprise is not zero
    moving = [w for w in t["windows"] if np.any(w["actions"]) or w["start_tick"] > 0]
    assert all(np.linalg.norm(np.subtract(w["y_reversed"], w["y_start"])) > 1e-3 for w in moving)
    tool = _tool("learned_physics")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    args = ["truth", "--system", "van_der_pol", "--trajectories", "40", "--features", str(vdp_cache)]
    with pytest.raises(SystemExit, match="exists"):
        tool.main([*args, "--output", str(lp_truth)])
    tool.main([*args, "--limit", "2", "--output", str(tmp_path/"two.json")])
    two = json.loads((tmp_path/"two.json").read_text())
    full = {(w["trajectory_id"], w["start_tick"], w["duration_cycles"]): w for w in t["windows"]}
    assert two["limit"] == 2 and {w["trajectory_id"] for w in two["windows"]} == {36, 37}
    assert all(w == full[(w["trajectory_id"], w["start_tick"], w["duration_cycles"])] for w in two["windows"])


def test_truth_tool_refusals(vdp_cache, lp_truth, real, env, tmp_path, monkeypatch):
    tool = _tool("learned_physics")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    with pytest.raises(ValueError, match="feature root"):                     # the cache of another system
        tool.main(["truth", "--system", "double_well", "--trajectories", "40", "--features", str(vdp_cache),
                   "--output", str(tmp_path/"a.json")])
    monkeypatch.setattr(os, "environ", dict(os.environ))
    with pytest.raises(SystemExit, match="base scenes"):
        tool.main(["truth", "--system", "van_der_pol~gain=2", "--trajectories", "40", "--features", str(vdp_cache),
                   "--output", str(tmp_path/"b.json")])
    # a simulator that does not reproduce the trajectory is refused (replay check)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    real_simulate = lp.simulate
    monkeypatch.setattr(lp, "simulate", lambda system, state, values: real_simulate(system, state, values)+1e-5)
    with pytest.raises(SystemExit, match="replaying the window differs"):
        tool.main(["truth", "--system", "van_der_pol", "--trajectories", "40", "--features", str(vdp_cache),
                   "--output", str(tmp_path/"c.json")])
    assert not any((tmp_path/n).exists() for n in ("a.json", "b.json", "c.json"))


# ---------------------------------------------------------------- run tool (B and C)

def _by_hand(raw, s, t, actions, gain=.5):
    """ReadsActions(gain) written out: forward from z_s with the window's actions, reversed from z_{s+T} with the
    reversed negated actions (integral = -sum)."""
    integral = np.asarray(actions, dtype=np.float32).astype(np.float64).sum(0)
    f = raw[s].astype(np.float64); f[:, 0] += .01*t; f[:, 2] += gain*integral[0]; f[:, 3] += gain*integral[1]
    r = raw[s+t].astype(np.float64); r[:, 0] += .01*t; r[:, 2] -= gain*integral[0]; r[:, 3] -= gain*integral[1]
    return f.astype(np.float32), r.astype(np.float32)


def test_run_tool(vdp_cache, lp_truth, real, env, tmp_path, monkeypatch):
    tool = _tool("learned_physics")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    model = ReadsActions(.5)
    model.weight.grad = torch.tensor([.1, .2])
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(model, loss))
    job = _job(tmp_path)
    rows_dir = job/"run"/"job"/"evaluation"/"po_jepa_full"/"rows"; rows_dir.mkdir(parents=True)
    raw36 = np.load(vdp_cache/"0036"/"raw_z.npy").astype(np.float32)
    u36 = systems.command_ticks(systems.commanded_controls(36))
    stored = _d(_by_hand(raw36, 5, 2, u36[5:7])[0], raw36[7])
    (rows_dir/"0.json").write_text(json.dumps(dict(status="ok", query=dict(trajectory_id=36, start_tick=5, duration_cycles=2.,
                                                                           grid_size=16, kind="point"),
                                                   values=dict(future_jepa_distance=stored, delta_act=0.))))
    probe = _val_probe(vdp_cache, tmp_path/"probe-train", (0, 6, 12, 18, 24, 30), "train")
    out = tmp_path/"run.json"
    tool.main(["run", "--job", str(job), "--features", str(vdp_cache), "--truth", str(lp_truth), "--probe",
               str(tmp_path/"probe-train"), "--output", str(out), "--device", "cpu"])
    r = json.loads(out.read_text())
    truth = json.loads(lp_truth.read_text())
    assert (r["kind"], r["dataset"], r["condition"], r["units"], r["limit"]) == ("learned_physics", VDP.tag, "po_jepa_full", "px", None)
    assert r["truth_sha256"] == hashlib.sha256(lp_truth.read_bytes()).hexdigest() and r["probe"]["split"] == "train"
    assert len(r["rows"]) == 80 and r["scientific_conclusions_verified"] is False
    check = r["evaluation_check"]
    assert (check["windows"], check["compared"], check["agrees"]) == (80, 1, False) and check["max_abs_future_difference"] < 1e-6
    for row, w in zip(r["rows"], truth["windows"]):
        tid, s, t = row["trajectory_id"], row["start_tick"], int(row["duration_cycles"])
        assert (tid, s, float(t)) == (w["trajectory_id"], w["start_tick"], w["duration_cycles"])
        raw = np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)
        pf, pr = _by_hand(raw, s, t, w["actions"])
        v = row["values"]
        assert set(v) == {"identity", "error:forward", "error:reversed", "motion", "ideal:reversed", "readout:forward",
                          "readout:reversed", "truth:forward", "truth:reversed", "floor:start", "floor:end"}
        assert v["identity"] == pytest.approx(_d(raw[s], raw[s+t]), rel=1e-5)
        assert v["error:forward"] == pytest.approx(_d(pf, raw[s+t]), rel=2e-5)
        assert v["error:reversed"] == pytest.approx(_d(pr, raw[s]), rel=2e-5)
        assert v["motion"] == pytest.approx(np.linalg.norm(np.subtract(w["y_end"], w["y_start"])), rel=1e-12)
        assert v["ideal:reversed"] == pytest.approx(np.linalg.norm(np.subtract(w["y_reversed"], w["y_start"])), rel=1e-12)
        read = probe(torch.from_numpy(np.stack([pf, pr, raw[s], raw[s+t]])))
        # readout surprise against the readout of the real target frame (Codex LPHYS1-r2), and against the simulator targets
        assert v["readout:forward"] == pytest.approx(np.linalg.norm(read[0]-read[3]), rel=1e-4)
        assert v["readout:reversed"] == pytest.approx(np.linalg.norm(read[1]-read[2]), rel=1e-4)
        assert v["truth:forward"] == pytest.approx(np.linalg.norm(read[0]-np.asarray(w["y_end"])), rel=1e-4)
        assert v["truth:reversed"] == pytest.approx(np.linalg.norm(read[1]-np.asarray(w["y_start"])), rel=1e-4)
        assert v["floor:start"] == pytest.approx(np.linalg.norm(read[2]-np.asarray(w["y_start"])), rel=1e-4)
        assert v["floor:end"] == pytest.approx(np.linalg.norm(read[3]-np.asarray(w["y_end"])), rel=1e-4)
    rev = r["reversal"]
    assert rev["overall"] == lp.reversal_summary(r["rows"])
    assert set(rev["by_duration"]) == {"1", "2", "4", "8"} and rev["by_duration"]["4"]["windows"] == 20
    assert rev["verdict"] == lp.reversal_verdict(rev["by_duration"])
    # C: the fit on the true ends returned mu = 0.5 (else the tool refuses); the model's fit minimises its own cost
    par = r["parameters"]
    assert par["names"] == ["mu"] and par["true"] == {"mu": .5} and par["verdict"] == lp.parameter_verdict(par["by_duration"], {"mu": .5})
    for t, f in par["by_duration"].items():
        assert f["windows"] == 20 and abs(f["truth"]["theta"][0]-.5) <= lp.PARAM_SELF_CHECK
        assert "influence" not in f["model"] and f["model"]["converged"]
    one = [(row, w) for row, w in zip(r["rows"], truth["windows"]) if w["duration_cycles"] == 1.]
    raws = {tid: np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32) for tid in TEST_IDS}
    ends = np.stack([probe(torch.from_numpy(_by_hand(raws[w["trajectory_id"]], w["start_tick"], 1, w["actions"])[0][None]))[0]
                     for _, w in one])/27.

    def cost(mu):
        return sum(np.sum((_rk4(_vdp_field, w["state_start"], w["actions"], mu=mu)-e)**2) for (_, w), e in zip(one, ends))
    mu = par["by_duration"]["1"]["model"]["theta"][0]
    assert cost(mu) <= min(cost(mu-1e-3), cost(mu+1e-3))
    assert model.training and torch.equal(model.weight.grad, torch.tensor([.1, .2]))       # modes and gradients untouched
    with pytest.raises(SystemExit, match="exists"):
        tool.main(["run", "--job", str(job), "--features", str(vdp_cache), "--truth", str(lp_truth), "--output", str(out),
                   "--device", "cpu"])


def test_run_tool_without_probe_and_refusals(vdp_cache, lp_truth, real, env, tmp_path, monkeypatch):
    tool = _tool("learned_physics")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(0.), loss))
    job = _job(tmp_path)
    args = ["run", "--job", str(job), "--features", str(vdp_cache), "--device", "cpu"]
    tool.main([*args, "--truth", str(lp_truth), "--output", str(tmp_path/"a.json")])
    r = json.loads((tmp_path/"a.json").read_text())
    assert r["probe"] is None and r["parameters"] is None and r["evaluation_check"] is None
    assert "readout:forward" not in r["rows"][0]["values"] and "gap_ratio" not in r["reversal"]["overall"]
    assert r["reversal"]["verdict"]["verdict"] == "not_powered"
    # a truth of another --limit, or an edited truth, is refused
    monkeypatch.setattr(os, "environ", dict(os.environ))
    with pytest.raises(SystemExit, match="registered test windows"):
        tool.main([*args, "--truth", str(lp_truth), "--limit", "2", "--output", str(tmp_path/"b.json")])
    t = json.loads(lp_truth.read_text()); t["windows"][3]["actions"][0] = [.4, .4]
    (tmp_path/"edited.json").write_text(json.dumps(t))
    monkeypatch.setattr(os, "environ", dict(os.environ))
    with pytest.raises(SystemExit, match="cached actions differ"):
        tool.main([*args, "--truth", str(tmp_path/"edited.json"), "--output", str(tmp_path/"c.json")])
    monkeypatch.setattr(os, "environ", dict(os.environ))
    with pytest.raises(SystemExit):
        tool.main(["run", "--features", str(vdp_cache), "--truth", str(lp_truth), "--output", str(tmp_path/"d.json")])
    assert not any((tmp_path/n).exists() for n in ("b.json", "c.json", "d.json"))


def test_run_tool_reference_rows(vdp_cache, lp_truth, reference_fit, real, env, tmp_path, monkeypatch):
    """Copy the start (identity) ties exactly in feature distance (d is symmetric): share 0.5, gap 0; the nn row runs
    through the same tool and reads its neighbour's real future frame."""
    tool = _tool("learned_physics")
    probe_dir = tmp_path/"probe-train"
    _val_probe(vdp_cache, probe_dir, (0, 6, 12, 18, 24, 30), "train")
    for row in ("identity", "nn"):
        monkeypatch.setattr(os, "environ", dict(os.environ))
        tool.main(["run", "--reference-fit", str(reference_fit), "--row", row, "--features", str(vdp_cache), "--truth",
                   str(lp_truth), "--probe", str(probe_dir), "--output", str(tmp_path/f"{row}.json"), "--device", "cpu"])
    ident, nn = (json.loads((tmp_path/f"{n}.json").read_text()) for n in ("identity", "nn"))
    assert ident["condition"] == "reference:identity" and ident["reference"]["row"] == "identity" and ident["job_dir"] is None
    assert all(r["values"]["error:forward"] == r["values"]["error:reversed"] == r["values"]["identity"] for r in ident["rows"])
    o = ident["reversal"]["overall"]
    assert o["share_reversed_more"] == .5 and o["gap"] == 0. and o["gap_relative"] == 0.
    # a copied start ties exactly in readout units too (both surprises are |R(z_s) - R(z_{s+T})|): gap ratio exactly 0,
    # whatever the probe's own error (Codex LPHYS1-r2: against the simulator targets a probe offset along the motion gave
    # a copy a gap ratio of 0.5 to 0.9)
    assert all(r["values"]["readout:forward"] == r["values"]["readout:reversed"] for r in ident["rows"])
    assert o["gap_readout"] == 0. and o["gap_ratio"] == 0. and o["share_reversed_more_readout"] == .5
    assert o["truth_forward"] != o["truth_reversed"]
    assert ident["parameters"]["by_duration"]["1"]["truth"]["theta"][0] == pytest.approx(.5, abs=lp.PARAM_SELF_CHECK)
    assert nn["condition"] == "reference:nn" and nn["reference"]["nn_library_sha256"] is not None
    assert all(math.isfinite(r["values"]["error:reversed"]) for r in nn["rows"])


# ---------------------------------------------------------------- B and C statistics by hand

def _rows(values):
    return [dict(trajectory_id=tid, start_tick=0, duration_cycles=1., values=v) for tid, v in values]


def test_reversal_summary_by_hand():
    v = lambda fwd, rev, ident, mot, ideal, rf, rr, fs, fe: {"identity": ident, "error:forward": fwd, "error:reversed": rev,
                                                             "motion": mot, "ideal:reversed": ideal, "readout:forward": rf,
                                                             "readout:reversed": rr, "truth:forward": rf+1.,
                                                             "truth:reversed": rr+2., "floor:start": fs, "floor:end": fe}
    rows = _rows([(1, v(.2, .5, 1., 3., 4., 1., 3., .5, .5)), (1, v(.3, .3, 1., 2., 2., 2., 2., .5, 1.)),
                  (2, v(.4, .2, 2., 1., None, 1., 5., 1., 1.)), (3, v(.1, .6, 2., 2., 6., 1., 4., 0., 2.))])
    s = lp.reversal_summary(rows)
    diff = np.array([.3, 0., -.2, .5])
    assert s["windows"] == 4 and s["trajectories"] == 3 and s["valid"] == 3
    assert s["share_reversed_more"] == pytest.approx((1+.5+0+1)/4)
    assert s["gap"] == pytest.approx(diff.mean()) and s["gap_relative"] == pytest.approx(diff.mean()/1.5)
    # clustered SE: cluster sums of (d - mean): {1: .3-.15+0-.15, 2: -.2-.15, 3: .5-.15}
    e = np.array([.3+0.-2*.15, -.2-.15, .5-.15])
    assert s["gap_se"] == pytest.approx(math.sqrt(3/2*np.sum(e**2))/4)
    assert s["ideal_mean"] == pytest.approx(4.) and s["ideal_median"] == pytest.approx(4.)
    assert s["gap_readout"] == pytest.approx(np.mean([2., 0., 4., 3.])) and s["share_reversed_more_readout"] == pytest.approx(3.5/4)
    assert s["floor_rms_all"] == pytest.approx(math.sqrt(np.mean(np.square([.5, .5, .5, 1., 1., 1., 0., 2.]))))
    # the power check's floor over the accepted windows only (the third window's reversed path was refused)
    assert s["floor_rms"] == pytest.approx(math.sqrt(np.mean(np.square([.5, .5, .5, 1., 0., 2.]))))
    assert s["truth_forward"] == pytest.approx(1.25+1.) and s["truth_reversed"] == pytest.approx(3.5+2.)
    # the gap ratio only over windows whose reversed path the simulator accepted: (2 + 0 + 3) / (4 + 2 + 6)
    assert s["gap_ratio"] == pytest.approx(5/12)
    lo, hi = s["gap_ratio_ci95"]
    assert lo <= 5/12 <= hi
    # the bootstrap by hand: clusters {1: (2, 6), 3: (3, 6)}
    g = np.random.default_rng(lp.BOOTSTRAP_SEED)
    idx = g.integers(0, 2, (lp.BOOTSTRAP, 2))
    a, b = np.array([2., 3.]), np.array([6., 6.])
    r = a[idx].sum(1)/b[idx].sum(1)
    assert (lo, hi) == (pytest.approx(float(np.quantile(r, .025))), pytest.approx(float(np.quantile(r, .975))))


def test_reversal_verdict_by_hand():
    s = lambda ideal, floor, low, gap=1., se=.1: dict(ideal_median=ideal, floor_rms=floor, gap_ratio=low+.1,
                                                     gap_ratio_ci95=[low, low+.2], gap=gap, gap_se=se)
    assert lp.reversal_verdict({"1": s(3., 1., .5), "2": s(6., 1., .6)})["verdict"] == "pass"
    assert lp.reversal_verdict({"1": s(3., 1., .49), "2": s(6., 1., .6)})["verdict"] == "partial"
    assert lp.reversal_verdict({"1": s(3., 1., .1), "2": s(6., 1., .2)})["verdict"] == "fail"
    v = lp.reversal_verdict({"1": s(2.9, 1., .9), "2": s(6., 1., .2), "4": s(2., 1., 0.)})
    assert v["verdict"] == "not_powered" and not v["durations"]["1"]["powered"] and v["durations"]["2"]["powered"]
    v = lp.reversal_verdict({"1": s(3., 1., .9), "2": s(9., 1., .9), "4": s(1., 1., -1.)})
    assert v["verdict"] == "pass" and v["durations"]["4"]["passed"] is False           # the unpowered duration does not count
    assert v["feature_surprised"] == {"1": True, "2": True, "4": True}
    assert lp.reversal_verdict({"1": s(3., 1., .9, gap=.1, se=.06)})["feature_surprised"]["1"] is False
    assert lp.reversal_verdict({"1": dict(gap=0., gap_se=None)})["verdict"] == "not_powered"


def _sandwich_by_hand(ends, starts, actions, clusters, mu, step=1e-6):
    """theta_hat's clustered sandwich SE for van_der_pol mu with the field written out (finite-difference Jacobian)."""
    sim = lambda m: np.stack([_rk4(_vdp_field, q, a, mu=m) for q, a in zip(starts, actions)])
    j = (sim(mu+step)-sim(mu-step))/(2*step)                                       # [n, 2]
    r = sim(mu)-ends
    inv = 1./np.sum(j*j)
    keys = sorted(set(clusters))
    infl = np.array([inv*sum(np.sum(j[i]*r[i]) for i in range(len(clusters)) if clusters[i] == k) for k in keys])
    return math.sqrt(len(keys)/(len(keys)-1)*np.sum(infl**2)), dict(zip(keys, infl))


def test_fit_parameters_by_hand(active):
    """Ends simulated with mu = 0.8 plus a per-trajectory offset: least squares returns the minimiser of the written-out
    cost, the truth ends return 0.5 exactly, and the SE is the clustered sandwich computed here."""
    active(VDP)
    system = systems.get()
    starts, actions, clusters = [], [], []
    for tid in (36, 37, 38, 39):
        states, _ = system.frames(tid)
        u = systems.command_ticks(systems.commanded_controls(tid))
        for s in (0, 10, 20):
            starts.append(states[s]); actions.append(u[s:s+2]); clusters.append(tid)
    starts, actions = np.array(starts), np.array(actions)
    exact = np.stack([_rk4(_vdp_field, q, a) for q, a in zip(starts, actions)])
    fit = lp.fit_parameters(system, starts, actions, exact, clusters)
    assert fit["names"] == ["mu"] and abs(fit["theta"][0]-.5) < 1e-8 and fit["converged"]
    offset = {36: .02, 37: -.01, 38: .015, 39: -.03}
    ends = np.stack([_rk4(_vdp_field, q, a, mu=.8) for q, a in zip(starts, actions)])+np.array([[offset[c], -offset[c]] for c in clusters])
    fit = lp.fit_parameters(system, starts, actions, ends, clusters)
    cost = lambda m: np.sum((np.stack([_rk4(_vdp_field, q, a, mu=m) for q, a in zip(starts, actions)])-ends)**2)
    mu = fit["theta"][0]
    assert cost(mu) <= min(cost(mu-1e-4), cost(mu+1e-4)) and abs(mu-.8) < .2
    se, infl = _sandwich_by_hand(ends, starts, actions, clusters, mu)
    assert fit["se"][0] == pytest.approx(se, rel=1e-3)
    assert {k: float(v[0]) for k, v in fit["influence"].items()} == pytest.approx(infl, rel=1e-3)
    assert fit["residual_rms"] == pytest.approx(math.sqrt(cost(mu)/len(ends)), rel=1e-6)
    # difference SE from the influences of two fits on the same windows
    other = dict(fit, influence={k: v*0.5+.01 for k, v in fit["influence"].items()})
    d = np.array([fit["influence"][k][0]-other["influence"][k][0] for k in sorted(fit["influence"])])
    assert lp.difference_se(fit, other)[0] == pytest.approx(math.sqrt(4/3*np.sum(d**2)))
    assert "influence" not in lp.public_fit(fit) and lp.public_fit(fit)["theta"] == fit["theta"]


def test_fit_parameters_double_well(active):
    active(datasets.parse("double_well:40"))
    system = systems.get()
    starts, actions, clusters = [], [], []
    for tid in (36, 37, 38):
        states, _ = system.frames(tid)
        u = systems.command_ticks(systems.commanded_controls(tid))
        for s in (0, 8, 16, 24):
            starts.append(states[s]); actions.append(u[s:s+4]); clusters.append(tid)
    starts, actions = np.array(starts), np.array(actions)
    ends = np.stack([_rk4(_dw_field, q, a, coupling=.4, tilt=-.1) for q, a in zip(starts, actions)])
    fit = lp.fit_parameters(system, starts, actions, ends, clusters)
    assert fit["names"] == ["coupling", "tilt"]
    np.testing.assert_allclose(fit["theta"], [.4, -.1], atol=1e-7)


def test_parameter_verdict_by_hand():
    fit = lambda theta, ok=True: dict(names=["coupling", "tilt"], theta=theta, converged=ok)
    f = lambda model, probe, se, ok=(True, True): {"1": dict(model=fit(model, ok[0]), probe=fit(probe, ok[1]), difference_se=se)}
    truth = {"coupling": .25, "tilt": 0.}
    v = lp.parameter_verdict(f([.26, .01], [.25, 0.], [.005, .005]), truth)
    assert v["verdict"] == "pass" and v["durations"]["1"]["difference"] == pytest.approx([.01, .01])
    # |.01| + 1.645 * .01 = .02645 > .025
    assert lp.parameter_verdict(f([.26, .0], [.25, 0.], [.01, .001]), truth)["verdict"] == "fail"
    # no clustered SE, or either fit not converged: undetermined (not fail)
    assert lp.parameter_verdict(f([.25, .0], [.25, 0.], None), truth)["verdict"] == "undetermined"
    assert lp.parameter_verdict(f([.26, .01], [.25, 0.], [.005, .005], (False, True)), truth)["verdict"] == "undetermined"
    assert lp.parameter_verdict(f([.26, .01], [.25, 0.], [.005, .005], (True, False)), truth)["verdict"] == "undetermined"
    # the probe's own fit misses the truth by more than the margin: undetermined
    assert lp.parameter_verdict(f([.3, 0.], [.3, 0.], [0., 0.]), truth)["verdict"] == "undetermined"
    assert lp.parameter_verdict({"2": f([.25, 0.], [.25, 0.], [0., 0.])["1"]}, truth)["verdict"] == "undetermined"


# ---------------------------------------------------------------- D: long-horizon statistics

def _circle(n, ticks, radius, phase=0., speed=.3):
    t = np.asarray(ticks)
    angle = speed*t[None, :]+phase+np.linspace(0, 1, n)[:, None]
    return np.stack([radius*np.cos(angle), radius*np.sin(angle)], -1)*27.


def test_vdp_long_stats_by_hand():
    ticks = np.arange(129, dtype=np.float64)
    truth = _circle(6, ticks, 2.)
    model = _circle(6, ticks, 1.8, phase=.3)
    s = lp.vdp_long_stats(model, truth, ticks)
    assert s["amplitude_ratio"] == pytest.approx(.9) and s["amplitude_truth"] == pytest.approx(2.)
    assert s["phase_error"] == pytest.approx(.3) and s["phase_error_ci95"] == pytest.approx([.3, .3])
    assert s["amplitude_ratio_ci95"] == pytest.approx([.9, .9]) and s["trajectories"] == 6
    assert s["curve"]["ticks"] == [float(t) for t in range(8, 129, 8)] and s["curve"]["radius"][0] == pytest.approx(1.8)
    # the amplitude averages |p|^2 over ticks 64..128 only: a transient before tick 64 does not count
    early = model.copy(); early[:, :64] *= 3.
    assert lp.vdp_long_stats(early, truth, ticks)["amplitude_ratio"] == pytest.approx(.9)
    # phase wraps: -3 rad and +3 rad differ by 2 pi - 6
    a = _circle(3, ticks, 1., phase=3.1); b = _circle(3, ticks, 1., phase=-3.1)
    assert lp.vdp_long_stats(a, b, ticks)["phase_error"] == pytest.approx(2*math.pi-6.2)
    with pytest.raises(ValueError, match="horizon 128"):
        lp.vdp_long_stats(model[:, :33], truth[:, :33], ticks[:33])
    v = lp.vdp_verdict(s, lp.vdp_long_stats(truth, truth, ticks))
    assert v["verdict"] == "pass" and v["probe_ok"]
    assert lp.vdp_verdict(s, s)["verdict"] == "undetermined"
    assert lp.vdp_verdict(lp.vdp_long_stats(_circle(6, ticks, 1.5), truth, ticks), lp.vdp_long_stats(truth, truth, ticks))["verdict"] == "fail"


def test_transitions_by_hand():
    assert lp.transitions([.6, .4, -.4, .2, -.6, -.7, .55]) == 2         # +1 ... -1 ... +1 (the hovering is not counted)
    assert lp.transitions([.4, -.4, .45, -.49]) == 0                    # never leaves the dead band
    assert lp.transitions([-.51, .51, -.51]) == 2
    assert lp.transitions([0., .6, .5, .51]) == 0                       # 0.5 itself is inside the band


def test_dw_long_stats_by_hand():
    ticks = np.arange(5, dtype=np.float64)
    x = lambda *rows: np.stack([np.stack([np.asarray(r, dtype=np.float64)*48., np.zeros(5)], -1) for r in rows])
    truth = x([.9, .9, -.9, -.9, .9], [-.9, -.9, -.9, .9, .9])
    model = x([.9, .9, .9, -.9, -.9], [-.9, -.9, -.9, -.9, -.9])
    s = lp.dw_long_stats(model, truth, ticks)
    assert s["occupancy"] == pytest.approx(2/8) and s["occupancy_truth"] == pytest.approx(4/8)
    assert s["occupancy_difference"] == pytest.approx(-.25) and s["transitions_mean"] == .5 and s["transitions_truth_mean"] == 1.5
    assert s["transitions_ratio"] == pytest.approx(1/3) and s["trajectories_with_transitions_truth"] == 2
    assert s["same_well_share"] == pytest.approx(4/8)
    assert lp.dw_verdict(s, s, False)["verdict"] == "descriptive" and lp.dw_verdict(s, s, True)["verdict"] == "not_powered"
    many = dict(s, trajectories_with_transitions_truth=lp.D_DW_POWER)
    good = dict(many, occupancy_difference=.05, transitions_ratio=1.2)
    floor = dict(many, occupancy_difference=0., transitions_ratio=1.)
    assert lp.dw_verdict(good, floor, True)["verdict"] == "pass" and lp.dw_verdict(many, floor, True)["verdict"] == "fail"
    assert lp.dw_verdict(good, dict(floor, transitions_ratio=.8), True)["verdict"] == "undetermined"


def _trajectory_report(folder, dataset, train, readout, floor, truth, ticks):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/"t.npz", "wb") as f:
        np.savez(f, tick=ticks, readout=readout, floor=floor, truth=truth, trajectory_id=np.arange(len(truth)))
    sha = hashlib.sha256((folder/"t.npz").read_bytes()).hexdigest()
    (folder/"t.json").write_text(json.dumps(dict(kind="state_readout_trajectory", dataset=dataset, train_dataset=train,
                                                 condition="po_jepa_full", seed=1703, updates=10000, job_dir="j",
                                                 arrays=dict(path="t.npz", sha256=sha))))
    return folder/"t.json"


def test_long_stats_tool(tmp_path, monkeypatch):
    tool = _tool("learned_physics")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    ticks = np.arange(129, dtype=np.float64)
    truth = _circle(5, ticks, 2.)
    path = _trajectory_report(tmp_path/"vdp", "van_der_pol~horizon=128-2000", "van_der_pol-2000", _circle(5, ticks, 1.9, .1),
                              truth, truth, ticks)
    tool.main(["long-stats", "--trajectory", str(path), "--output", str(tmp_path/"vdp.json")])
    r = json.loads((tmp_path/"vdp.json").read_text())
    assert r["in_distribution"] and r["model"]["amplitude_ratio"] == pytest.approx(.95) and r["verdict"]["verdict"] == "pass"
    assert r["probe_floor"]["amplitude_ratio"] == pytest.approx(1.) and r["trajectory_report_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    # a checkpoint of other physics (gain 4 long set, default training set): extrapolation, no verdict
    path = _trajectory_report(tmp_path/"dw", "double_well~gain=4,horizon=128-2000", "double_well-2000",
                              np.zeros((3, 129, 2)), np.zeros((3, 129, 2)), np.zeros((3, 129, 2)), ticks)
    tool.main(["long-stats", "--trajectory", str(path), "--output", str(tmp_path/"dw.json")])
    r = json.loads((tmp_path/"dw.json").read_text())
    assert not r["in_distribution"] and r["verdict"]["verdict"] == "descriptive"
    # arrays that differ from their report, a short horizon, a wrong kind: refused
    with open(tmp_path/"dw"/"t.npz", "ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit, match="differs from its report"):
        tool.main(["long-stats", "--trajectory", str(path), "--output", str(tmp_path/"x.json")])
    path = _trajectory_report(tmp_path/"short", "van_der_pol~horizon=64-2000", "van_der_pol-2000", truth[:, :65], truth[:, :65],
                              truth[:, :65], ticks[:65])
    with pytest.raises(SystemExit, match="horizon-128"):
        tool.main(["long-stats", "--trajectory", str(path), "--output", str(tmp_path/"y.json")])
    assert not (tmp_path/"x.json").exists() and not (tmp_path/"y.json").exists()


# ---------------------------------------------------------------- E: bump and interpolation control

def _stored_rows(job_dir, condition, values):
    rows = job_dir/"run"/"job"/"evaluation"/condition/"rows"; rows.mkdir(parents=True)
    for i, ((tid, s, t, g), v) in enumerate(values.items()):
        (rows/f"{i}.json").write_text(json.dumps(dict(status="ok", query=dict(trajectory_id=tid, start_tick=s, duration_cycles=t,
                                                                              grid_size=g, kind="point"),
                                                      values=dict(future_jepa_distance=v))))


def test_bump_by_hand(tmp_path, monkeypatch):
    tool = _tool("learned_physics")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    cells = [(16, 2.), (16, 3.), (16, 4.)] + [(g, t) for t in (1., 2., 4., 8.) for g in (16, 12, 8)]
    windows = [(tid, s) for tid in range(36, 40) for s in (0, 5)]
    rng = np.random.default_rng(3)
    ident = {(tid, s, t, g): 1.+.1*t+rng.random() for tid, s in windows for g, t in set(cells)}
    # unequal neighbours (0.4 at T = 2, 0.6 at T = 4; 0.45 at grid 8) so that the geometric mean matters
    factor = lambda t, g: {2.: .4, 3.: .8, 4.: .6}.get(t, .5) if g == 16 else .45 if g == 8 else .6
    model = {k: v*factor(k[2], k[3]) for k, v in ident.items()}
    job = _job(tmp_path); _stored_rows(job, "po_jepa_full", model)
    id_job = tmp_path/"identity"; (id_job/"run"/"job").mkdir(parents=True)
    (id_job/"run"/"job"/"job.json").write_text(json.dumps(dict(seed=1703, updates=10000, dataset=VDP.tag, condition="identity")))
    _stored_rows(id_job, "identity", ident)
    tool.main(["bump", "--job", str(job), "--identity-job", str(id_job), "--output", str(tmp_path/"b.json")])
    r = json.loads((tmp_path/"b.json").read_text())
    e = lambda g, t: np.mean([model[(w[0], w[1], t, g)] for w in windows])/np.mean([ident[(w[0], w[1], t, g)] for w in windows])
    b = r["bumps"]
    assert b["T3_grid16"]["b"] == pytest.approx(e(16, 3.)/math.sqrt(e(16, 2.)*e(16, 4.))) == pytest.approx(.8/math.sqrt(.24))
    assert b["T3_grid16"]["verdict"] == "fail" and b["T3_grid16"]["windows"] == 8 and b["T3_grid16"]["trajectories"] == 4
    for t in (1, 2, 4, 8):
        low16 = {2.: .4, 4.: .6}.get(float(t), .5)
        assert b[f"grid12_T{t}"]["b"] == pytest.approx(.6/math.sqrt(.45*low16)) and b[f"grid12_T{t}"]["verdict"] == "fail"
        assert b[f"grid12_T{t}"]["e"] == pytest.approx([.6, .45, low16])
    lo, hi = b["T3_grid16"]["ci95"]
    assert lo <= .8/math.sqrt(.24) <= hi
    assert os.environ.get("PO_JEPA_SEED") is None or os.environ["PO_JEPA_SEED"] == "1703"
    # no bump when the held-out cells are where their neighbours put them
    flat = tmp_path/"flat"; flat.mkdir()
    job2 = _job(flat); _stored_rows(job2, "po_jepa_full", {k: .5*v for k, v in ident.items()})
    tool.main(["bump", "--job", str(job2), "--identity-job", str(id_job), "--output", str(tmp_path/"flat.json")])
    r = json.loads((tmp_path/"flat.json").read_text())
    assert all(v["b"] == pytest.approx(1.) and v["verdict"] == "pass" for v in r["bumps"].values())
    with pytest.raises(SystemExit, match="identity job"):
        tool.main(["bump", "--job", str(job2), "--identity-job", str(job2), "--output", str(tmp_path/"c.json")])
    # a reference row from a reference_predictors evaluate report (its own identity row): the same b as the job with the
    # same distances (Codex LPHYS1-r2: E for the reference rows)
    ref_rows = [dict(query=dict(kind="point", trajectory_id=k[0], start_tick=k[1], duration_cycles=k[2], grid_size=k[3]),
                     values={"identity": v, "nn": model[k], "mean_frame": .5*v}) for k, v in ident.items()]
    ref = tmp_path/"references.json"
    ref.write_text(json.dumps(dict(kind="reference_predictors", dataset=VDP.tag, rows_definition=["identity", "mean_frame", "nn"],
                                   fit=dict(path="f"), identity_check=dict(agrees=True), rows=ref_rows)))
    tool.main(["bump", "--references", str(ref), "--row", "nn", "--output", str(tmp_path/"ref.json")])
    rr = json.loads((tmp_path/"ref.json").read_text())
    assert rr["condition"] == "reference:nn" and rr["job_dir"] is None and rr["references"]["sha256"] == tool._file_sha(ref)
    assert {k: v["b"] for k, v in rr["bumps"].items()} == pytest.approx({k: v["b"] for k, v in b.items()})
    bad = tmp_path/"references-bad.json"
    bad.write_text(json.dumps(dict(json.loads(ref.read_text()), identity_check=dict(agrees=False))))
    with pytest.raises(SystemExit, match="did not agree"):
        tool.main(["bump", "--references", str(bad), "--row", "nn", "--output", str(tmp_path/"c.json")])
    with pytest.raises(SystemExit, match="not a row"):
        tool.main(["bump", "--references", str(ref), "--row", "dmdS_r64", "--output", str(tmp_path/"c.json")])
    with pytest.raises(SystemExit):
        tool.main(["bump", "--references", str(ref), "--job", str(job2), "--output", str(tmp_path/"c.json")])
    assert not (tmp_path/"c.json").exists()


class GridOffset(torch.nn.Module):
    """P = z + 0.01 * grid side on channel 0 + 0.5 * integral of u on channels 2, 3: its native grid-12 prediction
    differs from the grid-16 prediction carried to grid 12 by exactly 0.04 on channel 0."""
    def forward(self, raw, controls, duration, grid):
        out = ReadsActions(.5)(raw, controls, duration, grid).double()
        out[..., 0] += .01*grid.height-.01*float(duration[0])
        return out.float()


def test_interp_tool(vdp_cache, real, env, tmp_path, monkeypatch):
    tool = _tool("learned_physics")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    model = GridOffset()
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(model, loss))
    job = _job(tmp_path)
    # the stored grid-12 evaluation row of one query, from the main evaluation code itself
    q = next(q for q in evaluation.build_index() if q.kind == "point" and q.grid_size == 12 and q.trajectory_id == 37
             and q.duration_cycles == 2.)
    window = evaluation.load_test_window(vdp_cache, q, "cpu")
    donor = evaluation.load_test_window(vdp_cache, evaluation.EvaluationQuery(evaluation.donor_id(37), q.start_tick, 2., 12, "point"), "cpu")
    model.eval()
    values, _ = evaluation.point_metrics(model, window, donor, q, loss)
    _stored_rows(job, "po_jepa_full", {(37, q.start_tick, 2., 12): values["future_jepa_distance"]})
    tool.main(["interp", "--job", str(job), "--features", str(vdp_cache), "--output", str(tmp_path/"i.json"), "--device", "cpu"])
    r = json.loads((tmp_path/"i.json").read_text())
    grid12 = [row for row in r["rows"] if row["grid_size"] == 12]
    grid8 = [row for row in r["rows"] if row["grid_size"] == 8]
    assert len(grid12) == 4*5*6 and len(grid8) == 4*5*4               # 4 test trajectories, 5 starts (40-set), T 1,2,3,4,8,12 / 1,2,4,8
    transfer = comparison.build_spatial_transfer(cache.regular_grid(16, 16), target_height=12, target_width=12)
    for row in grid12[::7]:
        tid, s, t = row["trajectory_id"], row["start_tick"], int(row["duration_cycles"])
        raw = np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)
        u = systems.command_ticks(systems.commanded_controls(tid))[s:s+t]
        start, target = (comparison.apply_spatial_transfer(torch.from_numpy(raw[k][None]), transfer)[0].numpy() for k in (s, s+t))
        p16 = _by_hand(raw, s, t, u)[0].astype(np.float64); p16[:, 0] += .16-.01*t
        interp = comparison.apply_spatial_transfer(torch.from_numpy(p16.astype(np.float32)[None]), transfer)[0].numpy()
        native = _by_hand(start[None].repeat(t+1, 0), 0, t, u)[0].astype(np.float64); native[:, 0] += .12-.01*t
        assert row["values"]["identity"] == pytest.approx(_d(start, target), rel=1e-5)
        assert row["values"]["error:native"] == pytest.approx(_d(native.astype(np.float32), target), rel=2e-5)
        assert row["values"]["error:interp"] == pytest.approx(_d(interp, target), rel=2e-5)
        assert row["values"]["error:interp"] != row["values"]["error:native"]
    check = r["evaluation_check"]
    assert check["compared"] == 1 and check["max_abs_future_difference"] < 1e-6
    s12 = r["summary"]["12"]
    assert set(s12) == {"1", "2", "3", "4", "8", "12"} and set(r["summary"]["8"]) == {"1", "2", "4", "8"}
    cell = s12["2"]
    sel = [row for row in grid12 if row["duration_cycles"] == 2.]
    ident = np.mean([x["values"]["identity"] for x in sel])
    assert cell["delta"] == pytest.approx((np.mean([x["values"]["error:interp"] for x in sel])
                                           - np.mean([x["values"]["error:native"] for x in sel]))/ident)
    assert r["verdict"] == lp.interp_verdict(s12)


def test_interp_delta_se_is_the_ratio_se():
    """Codex LPHYS1-r2 P1: delta = mean(interp - native) / mean(identity) with a random identity; the clustered SE is the
    ratio's (both of Codex's examples, 200 one-window trajectories, identity 1 and 9 in turn, delta = -0.019)."""
    tool = _tool("learned_physics")
    ident = [1. if i % 2 == 0 else 9. for i in range(200)]

    def summary(gap):
        rows = [dict(grid_size=12, duration_cycles=1., trajectory_id=i,
                     values={"identity": ident[i], "error:native": .5, "error:interp": .5+gap(i)}) for i in range(200)]
        return tool.interp_summary(rows)["12"]["1"]
    proportional = summary(lambda i: -.019*ident[i])          # D_i = -0.019 I_i: the ratio has no spread
    assert proportional["delta"] == pytest.approx(-.019) and proportional["delta_se"] == pytest.approx(0., abs=1e-12)
    assert lp.interp_verdict({"1": proportional})["verdict"] == "pass"
    constant = summary(lambda i: -.095)                       # D_i = -0.095: psi_i = (-0.095 + 0.019 I_i) / 5 = -+0.0152
    assert constant["delta"] == pytest.approx(-.019)
    assert constant["delta_se"] == pytest.approx(math.sqrt(200/199*200*.0152**2)/200)      # 0.0010775
    assert lp.interp_verdict({"1": constant})["verdict"] == "fail"                          # -0.019 - 1.96 se < -0.02


def test_interp_verdict_by_hand():
    assert lp.interp_verdict({"1": dict(delta=0., delta_se=.01), "3": dict(delta=-.01, delta_se=.005)})["verdict"] == "pass"
    assert lp.interp_verdict({"1": dict(delta=0., delta_se=.011)})["verdict"] == "fail"       # 0 - 1.96 * .011 < -.02
    assert lp.interp_verdict({"1": dict(delta=.5, delta_se=None)})["verdict"] == "undetermined"
    assert lp.interp_verdict({"1": dict(delta=.5, delta_se=.01), "2": dict(delta=None, delta_se=None)})["verdict"] == "undetermined"
    assert lp.interp_verdict({})["verdict"] == "undetermined"
    assert lp.bump(2., 1., 4.) == pytest.approx(1.) and lp.bump(1., 0., 1.) is None
    assert lp.bump_verdict(1.1) == "pass" and lp.bump_verdict(1.11) == "fail" and lp.bump_verdict(None) == "undetermined"


# ---------------------------------------------------------------- nearest-neighbour rows

def test_nn_rows_against_numpy(vdp_cache, reference_fit, real, env, tmp_path):
    """nn and nn_noact on formal queries of each grid against a brute-force search written out here: LN start frame,
    coefficients with the fit's mean and full basis, both spreads from the library, the first minimum; the prediction
    is the neighbour's real future frame."""
    tool = _tool("reference_predictors")
    fits, meta = tool.load_fit(reference_fit, vdp_cache, "test")
    config = comparison.build_condition("identity", "cpu")[1]
    models = tool.build_rows(fits, config.layer_norm_epsilon, vdp_cache, meta, rows=("identity", "nn", "nn_noact"))
    ids = meta["fit_trajectories"]
    raws = {tid: torch.from_numpy(np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)) for tid in ids}
    u = np.stack([systems.command_ticks(systems.commanded_controls(tid)) for tid in ids])
    queries = [q for q in tool.point_queries() if q.trajectory_id in (36, 39) and q.duration_cycles in (1., 4., 8., 12.)][::3]
    rows = tool.evaluate(models, config, vdp_cache, queries, "cpu")
    for g in (16, 12, 8):
        mu, v = fits[g]["mu"].double().numpy().reshape(-1), fits[g]["basis"].double().numpy()
        grids = {tid: rp.to_grid(raws[tid], g).numpy() for tid in ids}
        lib = np.stack([(_ln(grids[tid]).reshape(33, -1)-mu)@v for tid in ids])
        sc = np.mean(np.sum((lib-lib.mean((0, 1)))**2, -1))
        su = np.mean(np.sum((u.reshape(-1, 2)-u.reshape(-1, 2).mean(0))**2, -1))
        for row in [x for x in rows if x["query"]["grid_size"] == g]:
            q = row["query"]
            tid, s, t = q["trajectory_id"], q["start_tick"], int(q["duration_cycles"])
            raw = torch.from_numpy(np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32))
            c = (_ln(rp.to_grid(raw, g)[s].numpy()).reshape(-1)-mu)@v
            a = systems.command_ticks(systems.commanded_controls(tid))[s:s+t]
            state = np.sum((lib[:, :33-t]-c)**2, -1)/sc
            act = sum(np.sum((u[:, k:k+33-t]-a[k])**2, -1) for k in range(t))/(t*su)
            target = rp.to_grid(raw, g)[s+t].numpy()
            for name, cost in (("nn", state+act), ("nn_noact", state)):
                j, k = np.unravel_index(np.argmin(cost), cost.shape)
                assert row["neighbours"][name] == [ids[j], int(k)], (name, q)
                p = grids[ids[j]][k+t]
                assert row["values"][name] == pytest.approx(_d(p, target), rel=1e-5)
    # a start frame that is itself a library frame finds itself (state term 0), and nn with its own actions too
    lib = models["nn"].library
    c16 = ((rp.ln_flat(raws[ids[3]][10:11], config.layer_norm_epsilon)[0]-fits[16]["mu"].float())@fits[16]["basis"].float()).double()
    assert lib.search(c16, 16, 4, torch.from_numpy(u[3, 10:14]))[:2] == (3, 10)
    assert lib.search(c16, 16, 4)[:2] == (3, 10)
    summary = rp.summarize(rows)
    assert all({"nn", "nn_noact", "identity"} == set(s["gain"]) for s in summary)


def test_nn_library_refusals(vdp_cache, reference_fit, real, env, tmp_path):
    tool = _tool("reference_predictors")
    fits, meta = tool.load_fit(reference_fit, vdp_cache, "test")
    with pytest.raises(ValueError, match="take a NeighbourLibrary"):
        rp.ReferencePredictor("nn", fits, 1e-5)
    library = tool.load_library(reference_fit, vdp_cache, meta)
    with pytest.raises(ValueError, match="take a NeighbourLibrary"):
        rp.ReferencePredictor("dmdS_r64", fits, 1e-5, library)
    with pytest.raises(ValueError, match="1 <= T <= 32"):
        library.search(torch.zeros(library.coef[16].shape[-1], dtype=torch.float64), 16, 33)
    with pytest.raises(SystemExit, match="rerun `fit`"):
        tool.load_library(reference_fit, vdp_cache, {k: v for k, v in meta.items() if k != "nn_library_sha256"})
    with pytest.raises(SystemExit, match="differs from its fit.json"):
        tool.load_library(reference_fit, vdp_cache, dict(meta, nn_library_sha256="0"*64))
    with pytest.raises(SystemExit, match="not the fit trajectories"):
        tool.load_library(reference_fit, vdp_cache, dict(meta, fit_trajectories=meta["fit_trajectories"][:-1]))
    with pytest.raises(ValueError, match="no spread"):
        rp.NeighbourLibrary({16: torch.zeros(2, 33, 3)}, torch.ones(2, 32, 2), [0, 1], None)


def test_nn_library_frames_follow_the_cache(vdp_cache, reference_fit, real, env, tmp_path, monkeypatch):
    """Codex LPHYS1-r2: a library frame re-checks its trajectory when COMPLETE / manifest / raw change, and a failure
    marker written after the first check is refused (as cache._read_complete_cache)."""
    tool = _tool("reference_predictors")
    _, meta = tool.load_fit(reference_fit, vdp_cache, "test")
    farm = tmp_path/"cache"
    farm.mkdir()
    for item in vdp_cache.iterdir():
        (farm/item.name).symlink_to(item)
    tid = meta["fit_trajectories"][0]
    (farm/f"{tid:04d}").unlink()
    shutil.copytree(vdp_cache/f"{tid:04d}", farm/f"{tid:04d}")
    calls, read = [], cache._read_complete_cache_uncached
    monkeypatch.setattr(cache, "_read_complete_cache_uncached", lambda p: calls.append(p) or read(p))
    library = tool.load_library(reference_fit, farm, meta)
    raw = np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy")
    assert torch.equal(library.frame(tid, 3), torch.from_numpy(raw[3:4]))
    library.frame(tid, 4)
    assert len(calls) == 1                                                    # checked once
    manifest = farm/f"{tid:04d}"/"manifest.json"
    st = manifest.stat()
    os.utime(manifest, ns=(st.st_atime_ns, st.st_mtime_ns+10**9))
    library.frame(tid, 3)
    assert len(calls) == 2                                                    # the manifest changed: checked again
    (farm/f"{tid:04d}"/"failure.json").write_text("{}")
    with pytest.raises(SystemExit, match="failure marker"):
        library.frame(tid, 3)


# ---------------------------------------------------------------- state_readout --long-variant (D, extrapolation reading)

@pytest.fixture(scope="module")
def gain4_long(tmp_path_factory):
    from test_s25c_long_horizon import _encode
    out = tmp_path_factory.mktemp("lphys-gain4")/"long"
    r = _encode(out, "gain=4,horizon=64", splits="test")
    assert r.returncode == 0, r.stderr
    return out


def test_state_readout_long_variant(caches, gain4_long, readout_inputs, active, tmp_path, monkeypatch):
    """truth/trajectory --long-variant gain=4: the long set is the gain-4 one (its own simulator states), the job stays
    the base-scene job; another value, a timing knob or a missing flag is refused."""
    from test_s25f_state_readout import BASE, _fake_load, _job as readout_job
    base, long = caches
    probe, _ = readout_inputs
    tool = _tool("state_readout")
    active(BASE)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    args = ["truth", "--system", "double_well", "--trajectories", "40", "--features", str(base), "--horizon", "64", "--every-tick"]
    tool.main([*args, "--long-features", str(gain4_long), "--long-variant", "gain=4", "--output", str(tmp_path/"t4.json")])
    t4 = json.loads((tmp_path/"t4.json").read_text())
    assert (t4["dataset"], t4["long_dataset"], t4["long_variant"]) == ("double_well-40", "double_well~gain=4,horizon=64-40", "gain=4")
    active(datasets.parse("double_well~gain=4,horizon=64:40"))
    states, _ = systems.get().frames(38)
    active(datasets.parse("double_well~horizon=64:40"))
    plain, _ = systems.get().frames(38)
    active(BASE)
    row = next(r for r in t4["long"] if r["trajectory_id"] == 38)
    np.testing.assert_array_equal(np.array(row["y_ticks"]), states*48.)
    assert np.abs(states-plain).max() > 1e-3                               # the gain changes the physics of the long set
    for bad, match in (("fps=8", "执行调节项"), ("horizon=128", "horizon"), ("gain=1", "没有改变")):
        monkeypatch.setattr(os, "environ", dict(os.environ))
        with pytest.raises(SystemExit, match=match):
            tool.main([*args, "--long-features", str(gain4_long), "--long-variant", bad, "--output", str(tmp_path/"x.json")])
    seen = {}
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _fake_load(seen))
    common = ["--job", str(readout_job(tmp_path)), "--probe", str(probe), "--features", str(gain4_long), "--horizon", "64",
              "--device", "cpu", "--truth", str(tmp_path/"t4.json")]
    monkeypatch.setattr(os, "environ", dict(os.environ))
    tool.main(["trajectory", *common, "--long-variant", "gain=4", "--output", str(tmp_path/"traj.json")])
    r = json.loads((tmp_path/"traj.json").read_text())
    assert (r["dataset"], r["train_dataset"]) == ("double_well~gain=4,horizon=64-40", "double_well-40") and seen["dataset"] == "double_well-40"
    a = np.load(tmp_path/"traj.npz", allow_pickle=False)
    np.testing.assert_array_equal(a["truth"][list(TEST_IDS).index(38)], np.array(row["y_ticks"]))
    monkeypatch.setattr(os, "environ", dict(os.environ))
    with pytest.raises(SystemExit, match="long-variant"):
        tool.main(["trajectory", *common, "--output", str(tmp_path/"y.json")])
    assert not any((tmp_path/n).exists() for n in ("x.json", "y.json", "y.npz"))


@pytest.fixture(scope="module")
def vdp_long(tmp_path_factory):
    """van_der_pol~horizon=64 test split, fake encoder (the long set of the reference rows' trajectory test)."""
    import subprocess
    import sys
    from test_s25c_long_horizon import _clean_env
    out = tmp_path_factory.mktemp("lphys-vdp-long")/"long"
    args = ["--system", "van_der_pol", "--trajectories", "40", "--variant", "horizon=64", "--output", str(out)]
    for mode, extra in (("encode", ["--fake-encoder", "--device", "cpu", "--splits", "test"]), ("finalize", ["--splits", "test"])):
        r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), mode, *args, *extra], env=_clean_env(),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    return out


def test_state_readout_trajectory_of_reference_rows(vdp_cache, vdp_long, reference_fit, real, env, tmp_path, monkeypatch):
    """Codex LPHYS1-r2 (D for the reference rows): state_readout trajectory --reference-fit --row. identity reads R(z_0) at
    every tick; nn reads its neighbours' real frames from the base cache while the long set is active."""
    tool = _tool("state_readout")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    args = ["--system", "van_der_pol", "--trajectories", "40", "--features", str(vdp_cache)]
    tool.main(["fit", *args, "--kind", "mean", "--output", str(tmp_path/"probe"), "--device", "cpu"])
    monkeypatch.setattr(os, "environ", dict(os.environ))
    tool.main(["truth", *args, "--long-features", str(vdp_long), "--horizon", "64", "--every-tick", "--output", str(tmp_path/"truth.json")])
    common = ["--reference-fit", str(reference_fit), "--reference-features", str(vdp_cache), "--probe", str(tmp_path/"probe"),
              "--truth", str(tmp_path/"truth.json"), "--features", str(vdp_long), "--horizon", "64", "--device", "cpu"]
    for row in ("identity", "nn"):
        monkeypatch.setattr(os, "environ", dict(os.environ))
        tool.main(["trajectory", *common, "--row", row, "--output", str(tmp_path/f"{row}.json")])
    r = json.loads((tmp_path/"identity.json").read_text())
    assert (r["condition"], r["job_dir"], r["registration_sha256"], r["reference"]["row"]) == ("reference:identity", None, None, "identity")
    assert (r["dataset"], r["train_dataset"]) == ("van_der_pol~horizon=64-40", VDP.tag)
    ident, nn = (np.load(tmp_path/f"{n}.npz", allow_pickle=False) for n in ("identity", "nn"))
    # identity returns its input, and every block starts from the previous block's end: R(z_0) at every tick
    np.testing.assert_allclose(ident["readout"], np.repeat(ident["floor"][:, :1], ident["readout"].shape[1], 1), rtol=0, atol=1e-6)
    assert np.isfinite(nn["readout"]).all() and nn["readout"].shape == ident["readout"].shape
    np.testing.assert_array_equal(nn["floor"], ident["floor"])
    assert np.abs(nn["readout"]-ident["readout"]).max() > 1e-3
    assert json.loads((tmp_path/"nn.json").read_text())["reference"]["nn_library_sha256"] is not None
    for bad in (["--output", str(tmp_path/"x.json")], ["--row", "nn", "--job", str(tmp_path), "--output", str(tmp_path/"x.json")]):
        monkeypatch.setattr(os, "environ", dict(os.environ))
        with pytest.raises(SystemExit):
            tool.main(["trajectory", *common, *bad])
    assert not (tmp_path/"x.json").exists()


# ---------------------------------------------------------------- F frame rate, G native resolution (reports by hand)

def _best(condition, checkpoint="c"):
    return None if condition == "identity" else dict(step=9000, checkpoint_sha256=checkpoint*64)


def _timing_report(path, fps, condition, rows, job="j", checkpoint="c"):
    path.write_text(json.dumps(dict(kind="timing_eval", dataset=f"van_der_pol~fps={fps}-2000", train_dataset="van_der_pol-2000",
                                    test_variant=f"fps={fps}", condition=condition, seed=1703, updates=10000, job_dir=job,
                                    best=_best(condition, checkpoint), registration_sha256="r"*64,
                                    cache_identity=dict(encode_report_sha256=f"{fps}"*8), rows=rows)))
    return path


def _timing_rows(fps, composed, direct):
    """rows at physical T = 1 and 2 ticks for trajectories 0..3, starts 0 and 5 (n = T fps / 4 frames)."""
    rows = []
    for tid in range(4):
        for s in (0., 5.):
            for t in (1., 2.):
                n = int(t*fps/4)
                rows.append(dict(trajectory_id=tid, start_frame=int(s*fps/4), frames=n, start_tick=s, duration_ticks=t,
                                 values={f"direct:n={n}": direct(tid, s, t), f"composed:n={n}": composed(tid, s, t)}))
    return rows


def test_frame_rate_by_hand(tmp_path, monkeypatch):
    tool = _tool("learned_physics")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    ident = lambda tid, s, t: 1.+.1*tid+t
    paths = {}
    for fps, extra in ((8, .01), (16, .02)):
        rows = _timing_rows(fps, lambda tid, s, t, e=extra: .5*ident(tid, s, t)+e*ident(tid, s, t)*(1+.1*s), lambda tid, s, t: .5*ident(tid, s, t))
        paths[fps] = _timing_report(tmp_path/f"m{fps}.json", fps, "po_jepa_full", rows)
        paths[f"i{fps}"] = _timing_report(tmp_path/f"i{fps}.json", fps, "identity", _timing_rows(fps, ident, ident), job="i")
    tool.main(["frame-rate", "--model", str(paths[8]), str(paths[16]), "--identity", str(paths["i8"]), str(paths["i16"]),
               "--output", str(tmp_path/"f.json")])
    r = json.loads((tmp_path/"f.json").read_text())
    for t in ("1", "2"):
        tt = float(t)
        num = lambda e: sum(e*ident(tid, s, tt)*(1+.1*s) for tid in range(4) for s in (0., 5.))
        den = sum(ident(tid, s, tt) for tid in range(4) for s in (0., 5.))
        c = r["by_duration"][t]
        assert c["windows"] == 8 and c["trajectories"] == 4
        assert c["excess_fps8"] == pytest.approx(num(.01)/den) and c["excess_fps16"] == pytest.approx(num(.02)/den)
        assert c["difference"] == pytest.approx(num(.01)/den) and c["identity_fps16_over_fps8"] == pytest.approx(1.)
        lo, hi = c["difference_ci95"]
        assert lo <= c["difference"] <= hi
    assert r["verdict"]["verdict"] == "pass" and r["condition"] == "po_jepa_full"
    # the composed path costing 4% of identity at fps 16 (2.75% more than at fps 8) fails
    rows = _timing_rows(16, lambda tid, s, t: .54*ident(tid, s, t), lambda tid, s, t: .5*ident(tid, s, t))
    bad = _timing_report(tmp_path/"m16b.json", 16, "po_jepa_full", rows)
    tool.main(["frame-rate", "--model", str(paths[8]), str(bad), "--identity", str(paths["i8"]), str(paths["i16"]),
               "--output", str(tmp_path/"g.json")])
    g = json.loads((tmp_path/"g.json").read_text())
    assert g["by_duration"]["1"]["difference"] == pytest.approx(.04-r["by_duration"]["1"]["excess_fps8"]) == pytest.approx(.04-.0125)
    assert g["verdict"]["verdict"] == "fail"
    # Codex LPHYS1-r2: each frame rate in units of its own identity distance (an fps-16 identity twice the fps-8 one)
    i16 = _timing_report(tmp_path/"i16x2.json", 16, "identity", _timing_rows(16, lambda tid, s, t: 2*ident(tid, s, t),
                                                                             lambda tid, s, t: 2*ident(tid, s, t)), job="i")
    tool.main(["frame-rate", "--model", str(paths[8]), str(paths[16]), "--identity", str(paths["i8"]), str(i16),
               "--output", str(tmp_path/"h.json")])
    h = json.loads((tmp_path/"h.json").read_text())
    for t in ("1", "2"):
        tt = float(t)
        num = lambda e: sum(e*ident(tid, s, tt)*(1+.1*s) for tid in range(4) for s in (0., 5.))
        den = sum(ident(tid, s, tt) for tid in range(4) for s in (0., 5.))
        c = h["by_duration"][t]
        assert c["excess_fps8"] == pytest.approx(num(.01)/den) and c["excess_fps16"] == pytest.approx(num(.02)/(2*den))
        assert c["difference"] == pytest.approx(0., abs=1e-12) and c["identity_fps16_over_fps8"] == pytest.approx(2.)
    # an interval needs two trajectories: a duration without one is not judged (Codex LPHYS1-r2 P3)
    ok = dict(windows=8, difference=0., difference_ci95=[-.01, .01])
    assert lp.frame_rate_verdict({"1": ok, "2": dict(windows=2, difference=0., difference_ci95=[None, None])})["verdict"] == "undetermined"
    assert lp.frame_rate_verdict({"1": ok, "2": dict(windows=0)})["verdict"] == "undetermined"
    assert lp.frame_rate_verdict({"1": ok, "2": ok})["verdict"] == "pass"
    # reports of another checkpoint of the same job are refused (Codex LPHYS1-r2)
    other = _timing_report(tmp_path/"m16c.json", 16, "po_jepa_full", json.loads(paths[16].read_text())["rows"], checkpoint="d")
    with pytest.raises(SystemExit, match="different jobs or checkpoints"):
        tool.main(["frame-rate", "--model", str(paths[8]), str(other), "--identity", str(paths["i8"]), str(paths["i16"]),
                   "--output", str(tmp_path/"x.json")])
    with pytest.raises(SystemExit, match="identity condition"):
        tool.main(["frame-rate", "--model", str(paths[8]), str(paths[16]), "--identity", str(paths[8]), str(paths[16]),
                   "--output", str(tmp_path/"x.json")])
    with pytest.raises(SystemExit, match="two reports for fps=8"):
        tool.main(["frame-rate", "--model", str(paths[8]), str(paths[8]), "--identity", str(paths["i8"]), str(paths["i16"]),
                   "--output", str(tmp_path/"x.json")])
    with pytest.raises(SystemExit, match="need reports"):
        tool.main(["frame-rate", "--model", str(paths[8]), "--identity", str(paths["i8"]), str(paths["i16"]), "--output", str(tmp_path/"x.json")])
    assert not (tmp_path/"x.json").exists()


def _space_report(path, res, condition, value, base_value, job="j", checkpoint="c"):
    rows = [dict(trajectory_id=tid, start_tick=s, duration=t, values={f"direct:T={t}": value(tid, s, t), f"base_direct:T={t}": base_value(tid, s, t),
                                                                      f"gap:T={t}": value(tid, s, t)-base_value(tid, s, t)})
            for tid in range(5) for s in (0, 10) for t in (1, 2, 3, 4, 8, 12)]
    path.write_text(json.dumps(dict(kind="space_eval", dataset=f"van_der_pol~resolution={res}-2000", train_dataset="van_der_pol-2000",
                                    test_variant=f"resolution={res}", condition=condition, seed=1703, updates=10000, job_dir=job,
                                    best=_best(condition, checkpoint), registration_sha256="r"*64,
                                    cache_identity=dict(encode_report_sha256="a"*64, base_encode_report_sha256="b"*64), rows=rows)))
    return path


def test_resolution_by_hand(tmp_path, monkeypatch):
    tool = _tool("learned_physics")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    ident = lambda tid, s, t: 1.+.05*tid+.1*t
    base_ident = lambda tid, s, t: 1.2+.05*tid+.1*t
    models, idents = [], []
    for res, drop in ((192, .03), (320, .0), (384, .01)):
        models.append(_space_report(tmp_path/f"m{res}.json", res, "matched_transformer", lambda tid, s, t, d=drop: (.7+d)*ident(tid, s, t),
                                    lambda tid, s, t: .7*base_ident(tid, s, t)))
        idents.append(_space_report(tmp_path/f"i{res}.json", res, "identity", ident, base_ident, job="i"))
    tool.main(["resolution", "--model", *map(str, models), "--identity", *map(str, idents), "--output", str(tmp_path/"r.json")])
    r = json.loads((tmp_path/"r.json").read_text())
    c = r["by_resolution"]["192"]["4"]
    assert c["gain_native"] == pytest.approx(.27) and c["gain_base"] == pytest.approx(.3) and c["delta"] == pytest.approx(-.03)
    assert c["windows"] == 10 and c["trajectories"] == 5 and c["delta_ci95"] == pytest.approx([-.03, -.03])
    assert set(r["by_resolution"]["320"]) == {"1", "2", "3", "4", "8", "12"} and r["verdict"]["verdict"] == "pass"
    worse = _space_report(tmp_path/"m384b.json", 384, "matched_transformer", lambda tid, s, t: .76*ident(tid, s, t),
                          lambda tid, s, t: .7*base_ident(tid, s, t))
    tool.main(["resolution", "--model", str(models[0]), str(models[1]), str(worse), "--identity", *map(str, idents),
               "--output", str(tmp_path/"w.json")])
    w = json.loads((tmp_path/"w.json").read_text())
    assert w["verdict"]["resolutions"] == {"192": True, "320": True, "384": False} and w["verdict"]["verdict"] == "fail"
    # a resolution without one of the training durations cannot be judged
    cut = {k: v for k, v in r["by_resolution"]["320"].items() if k != "8"}
    v = lp.resolution_verdict({"192": r["by_resolution"]["192"], "320": cut, "384": r["by_resolution"]["384"]})
    assert v["resolutions"]["320"] is None and v["verdict"] == "undetermined"

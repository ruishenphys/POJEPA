"""State ablation (tools/state_ablation.py, audit item N4, 2026-12-04): readout variants of a painter model.

Expected predictions are rebuilt here with the independent writing of tests/test_painter.py (U by Cholesky instead of
QR, the gates as 1 − exp(−log(1 + e^a)·τ), W_out = U S⁻¹), not with the helpers under test. The end-to-end run uses
the fake-encoder van_der_pol:40 cache of tests/test_act_action_check.py and a 1408-wide painter model.
"""

import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from po_jepa import datasets
from po_jepa.dynamics import IntegratorConfig, ModalDynamics
from po_jepa.model import POJEPA, ProjectionConfig
from po_jepa.runtime import action_check, checks, comparison, v7jobs
from po_jepa.spectral import GraphConfig, GraphSpectrum

from test_act_action_check import (ReadsActions, VDP, _d, _job, _loader, _tool, encode, env, vdp_cache)  # noqa: F401
from test_be_bounded_expansion import be_config
from test_inv_readout_inverse import GRID, cholesky_u, durations, make_z
from test_painter import gates, make, paint
from test_s25c_long_horizon import active, real  # noqa: F401
from test_s28b_dyadic_zero_init import make_controls


def tool():
    return _tool("state_ablation")


def expected_variants(model, z, controls, tau, grid):
    """Independent writing of the five readouts (module docstring of tools/state_ablation.py)."""
    with torch.no_grad():
        trace = model.trace_forward(z, controls, tau, grid)
        y0 = model.synthesize(trace.query.initial_coefficients, trace.query)
        yt = trace.synthesized
        u = cholesky_u(model.p_in.basis.detach().double())
        w_out = u/model.p_in.log_scale.detach().double().exp()[None, :]
        rp, re = (g.double()[:, None, None] for g in gates(model, tau))
        moving = model.painter(z, yt, y0, grid, tau).double()
        frozen = model.painter(z, y0, y0, grid, tau).double()
    zd = z.double()
    latent = (yt.double()-y0.double())@w_out.T
    pi = lambda s: s-(s@u)@u.T
    paint_moving, paint_frozen = pi(rp*moving-re*zd), pi(rp*frozen-re*zd)
    return dict(full=zd+latent+paint_moving, latent_only=zd+latent, painter_frozen=zd+latent+paint_frozen,
                no_dynamics=zd+paint_frozen, painter_only=zd+paint_moving), (moving, frozen)


@pytest.mark.parametrize("mode", ["position", "content"])
def test_variants_match_the_independent_formula(mode):
    model = make(mode)
    model.eval()
    z, tau = make_z(1), durations(4.)
    controls = make_controls(tau.tolist())
    window = SimpleNamespace(inputs=SimpleNamespace(raw_z=z, duration=tau, grid=GRID, controls=controls))
    with torch.no_grad():
        got, direct = tool().variant_predictions(model, window, controls)
    want, (moving, frozen) = expected_variants(model, z, controls, tau, GRID)
    assert set(got) == set(tool().VARIANTS)
    for name in tool().VARIANTS:
        scale = (want[name]-z.double()).flatten(1).norm(dim=1)
        assert float(((got[name].double()-want[name]).flatten(1).norm(dim=1)/scale).max()) < 2e-5, name
    assert torch.equal(got["full"], direct)
    # every term is really there: the state moves, the painter sees it, the latent term is not zero
    assert float((moving-frozen).norm()) > 1e-3*float(moving.norm())
    assert float((want["full"]-want["painter_only"]).norm()) > 0 and float((want["full"]-want["painter_frozen"]).norm()) > 0


def test_variants_leave_parameters_and_gradients_alone():
    model = make("position")
    model.p_in.basis.grad = torch.ones_like(model.p_in.basis)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    z, tau = make_z(1, seed=3), durations(2.)
    controls = make_controls(tau.tolist())
    window = SimpleNamespace(inputs=SimpleNamespace(raw_z=z, duration=tau, grid=GRID, controls=controls))
    with torch.no_grad():
        tool().variant_predictions(model, window, controls)
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert torch.equal(model.p_in.basis.grad, torch.ones_like(model.p_in.basis))


def _row(tid, t, identity, **errors):
    return dict(trajectory_id=tid, start_tick=0, duration_cycles=t, values=dict(identity=identity, **{f"error:{k}": v for k, v in errors.items()}))


def test_summarize_by_hand():
    names = ("full", "latent_only", "painter_frozen", "no_dynamics", "painter_only")
    rows = [_row(1, 1., 2., **dict(zip(names, (1., 1.9, 1.5, 1.8, 1.1)))),
            _row(1, 2., 4., **dict(zip(names, (2., 3.9, 3.0, 3.5, 2.2)))),
            _row(2, 1., 2., **dict(zip(names, (1.2, 2.0, 1.4, 1.9, 1.2)))),
            _row(3, 2., 6., **dict(zip(names, (3., 5.5, 4.0, 5.0, 3.1))))]
    s = tool().summarize(rows)
    assert (s["windows"], s["trajectories"]) == (4, 3)
    assert s["identity"] == pytest.approx(3.5)
    assert s["gain:full"] == pytest.approx(1-(7.2/4)/3.5) and s["gain:no_dynamics"] == pytest.approx(1-(12.2/4)/3.5)
    assert s["value:no_dynamics"] == pytest.approx((12.2-7.2)/4/3.5)
    diffs = np.array([.8, 1.5, .7, 2.])                                  # no_dynamics − full, by window
    assert s["delta:no_dynamics"] == pytest.approx(diffs.mean())
    centred = diffs-diffs.mean()
    sums = [centred[0]+centred[1], centred[2], centred[3]]                # clusters: trajectory 1 (two windows), 2, 3
    assert s["delta_se:no_dynamics"] == pytest.approx(math.sqrt(3/2*sum(x*x for x in sums))/4)
    g = tool().report_groups(rows)
    assert set(g["by_duration"]) == {"1", "2"} and g["by_duration"]["1"]["windows"] == 2
    assert g["by_duration"]["2"]["delta_se:latent_only"] == pytest.approx(
        math.sqrt(2*sum(x*x for x in np.array([1.9, 2.5])-2.2))/2)
    assert tool().summarize([]) == {}
    zero = tool().summarize([_row(1, 1., 0., **dict(zip(names, (0.,)*5))), _row(2, 1., 0., **dict(zip(names, (0.,)*5)))])
    assert zero["gain:full"] is None and zero["value:latent_only"] is None


def wide_painter_model(seed=1703):
    """BE + painter at the production feature width (1408) for the 16×16 fake-encoder cache, moved off its zero init."""
    torch.manual_seed(seed)
    graph = GraphConfig(16, 1703, .125, 4., 16, 1e-10, 1e-8, affinity_source="encoder", feature_dim=1408, fixed_modes=True)
    model = POJEPA(ProjectionConfig(1408, 64, readout="residual", readout_inverse="b"), GraphSpectrum(graph),
                   ModalDynamics(be_config("position")), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]))
    return paint(model, scale=.05)


def _ln(x):
    x = np.asarray(x, dtype=np.float64)
    return (x-x.mean(-1, keepdims=True))/np.sqrt(x.var(-1, keepdims=True)+1e-5)


def test_run_tool_end_to_end(vdp_cache, real, env, tmp_path, monkeypatch):
    t = tool()
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    model = wide_painter_model()
    model.train()
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(model, loss))
    job = _job(tmp_path)
    # one stored main-evaluation row of this model (grid 16) and one of another grid (ignored)
    window = action_check.load_window(vdp_cache, "test", (36, 5, 2.), torch.device("cpu"))
    with torch.no_grad():
        model.eval()
        stored = action_check._distance(model(window.inputs.raw_z, action_check.direct_controls(window.inputs.controls,
                                        window.inputs.duration), window.inputs.duration, window.inputs.grid),
                                        window.target.raw_z, loss)
        model.train()
    rows = job/"run"/"job"/"evaluation"/"po_jepa_full"/"rows"; rows.mkdir(parents=True)
    for i, (grid, value) in enumerate(((16, stored), (12, 9.))):
        (rows/f"{i}.json").write_text(json.dumps(dict(status="ok", query=dict(trajectory_id=36, start_tick=5, duration_cycles=2.,
                                                                                grid_size=grid, kind="point"),
                                                      values=dict(future_jepa_distance=value, delta_act=0.))))
    out = tmp_path/"test.json"
    assert t.main(["--job", str(job), "--features", str(vdp_cache), "--split", "test", "--device", "cpu",
                   "--output", str(out)]) == 0
    r = json.loads(out.read_text())
    assert (r["kind"], r["status"], r["dataset"], r["split"], r["condition"]) == ("state_ablation", "passed", VDP.tag, "test", "po_jepa_full")
    assert len(r["rows"]) == 80 and r["overall"]["windows"] == 80 and r["by_duration"]["8"]["windows"] == 20
    assert r["overall"] == t.summarize(r["rows"]) and r["scientific_conclusions_verified"] is False
    assert r["model_call_max_difference"] <= t.FULL_TOLERANCE
    check = r["evaluation_check"]
    assert (check["compared"], check["windows"]) == (1, 80) and check["max_abs_future_difference"] <= 1e-5
    assert model.training                                                              # modes restored
    # spot check: identity and error:full recomputed with numpy LN on the cache files
    raw = np.load(vdp_cache/"0037"/"raw_z.npy").astype(np.float32)
    row = next(x for x in r["rows"] if (x["trajectory_id"], x["duration_cycles"]) == (37, 4.))
    s = row["start_tick"]
    assert row["values"]["identity"] == pytest.approx(np.abs(_ln(raw[s])-_ln(raw[s+4])).mean(), rel=1e-5)
    w = action_check.load_window(vdp_cache, "test", (37, s, 4.), torch.device("cpu"))
    with torch.no_grad():
        model.eval()
        p = model(w.inputs.raw_z, action_check.direct_controls(w.inputs.controls, w.inputs.duration), w.inputs.duration, w.inputs.grid)
        model.train()
    assert row["values"]["error:full"] == pytest.approx(np.abs(_ln(p[0].numpy())-_ln(raw[s+4])).mean(), rel=1e-5)
    # the variants really differ from the full readout on this painted model
    assert all(r["overall"][f"delta:{v}"] != 0. for v in t.ABLATED)
    with pytest.raises(SystemExit, match="exists"):
        t.main(["--job", str(job), "--features", str(vdp_cache), "--split", "test", "--device", "cpu", "--output", str(out)])
    # validation windows (no stored evaluation there)
    out = tmp_path/"val.json"
    assert t.main(["--job", str(job), "--features", str(vdp_cache), "--split", "validation", "--device", "cpu",
                   "--output", str(out), "--limit", "2"]) == 0
    r = json.loads(out.read_text())
    assert r["evaluation_check"] is None and r["overall"]["trajectories"] == 2 and r["limit"] == 2


def test_stored_evaluation_mismatch_fails_the_report(vdp_cache, real, env, tmp_path, monkeypatch):
    t = tool()
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(wide_painter_model(), loss))
    job = _job(tmp_path)
    rows = job/"run"/"job"/"evaluation"/"po_jepa_full"/"rows"; rows.mkdir(parents=True)
    (rows/"0.json").write_text(json.dumps(dict(status="ok", query=dict(trajectory_id=36, start_tick=5, duration_cycles=2.,
                                                                         grid_size=16, kind="point"),
                                               values=dict(future_jepa_distance=123., delta_act=0.))))
    out = tmp_path/"x.json"
    assert t.main(["--job", str(job), "--features", str(vdp_cache), "--split", "test", "--device", "cpu",
                   "--output", str(out), "--limit", "2"]) == 1
    r = json.loads(out.read_text())
    assert r["status"] == "failed" and "stored main evaluation" in r["problems"][0]


def test_refuses_models_without_a_painter(vdp_cache, real, env, tmp_path, monkeypatch):
    t = tool()
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(.5), loss))
    job = _job(tmp_path, "matched_transformer")
    with pytest.raises(SystemExit, match="no painter"):
        t.main(["--job", str(job), "--features", str(vdp_cache), "--split", "test", "--device", "cpu",
                "--output", str(tmp_path/"x.json")])
    assert not (tmp_path/"x.json").exists()
    with pytest.raises(SystemExit):
        t.main(["--job", str(job), "--features", str(vdp_cache), "--split", "test", "--device", "cpu",
                "--output", str(tmp_path/"y.json"), "--limit", "1"])

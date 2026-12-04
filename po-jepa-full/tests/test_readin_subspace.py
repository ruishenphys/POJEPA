"""Read-in subspace monitor (tools/readin_subspace.py, audit item N2, 2026-12-04).

Expected values are written out independently: U by Cholesky (tests/test_inv_readout_inverse.cholesky_u), principal
directions and moments with numpy, the distance as per-token LayerNorm without affine + mean |.| in numpy.
"""

import json
import math
import os

import numpy as np
import pytest
import torch

from po_jepa.runtime import action_check, comparison, v7jobs

from test_act_action_check import (ReadsActions, VDP, _job, _loader, _tool, encode, env, vdp_cache)  # noqa: F401
from test_inv_readout_inverse import cholesky_u
from test_painter import make
from test_s25c_long_horizon import active, real  # noqa: F401
from test_state_ablation import _ln, wide_painter_model


def tool():
    return _tool("readin_subspace")


def _numpy_distance(p, y):
    return float(np.abs(_ln(p)-_ln(y)).mean())


def test_overlap_by_hand():
    t = tool()
    e, d = 40, 6
    q = torch.linalg.qr(torch.randn(e, e, generator=torch.Generator().manual_seed(1), dtype=torch.float64))[0]
    u, w = q[:, :d], q[:, d:2*d]
    assert t.overlap(u, u) == pytest.approx(1.) and t.overlap(u, w) == pytest.approx(0., abs=1e-24)
    mixed = torch.cat([u[:, :3], w[:, :3]], 1)                     # half of the directions shared
    assert t.overlap(u, mixed) == pytest.approx(.5)
    rotated = u@torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(2), dtype=torch.float64))[0]
    assert t.overlap(u, rotated) == pytest.approx(1.)              # only the subspace counts
    draws = [t.overlap(t.random_basis(200, 8, seed=s), t.random_basis(200, 8, seed=s+100)) for s in range(30)]
    assert np.mean(draws) == pytest.approx(8/200, rel=.15)


def test_top_directions_against_numpy():
    t = tool()
    a = torch.randn(30, 12, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    moment = a.T@a/30
    got = t.top_directions(moment, 4)
    values, vectors = np.linalg.eigh(moment.numpy())
    order = np.argsort(values)[::-1][:4]
    want = vectors[:, order]
    assert np.allclose(np.abs(np.sum(got.numpy()*want, 0)), 1., atol=1e-10)


def test_readin_basis_is_the_painter_readout_basis():
    model = make("position")
    u = tool().readin_basis(model)
    assert u.dtype == torch.float64 and u.shape == (96, 64)
    torch.testing.assert_close(u, cholesky_u(model.p_in.basis.detach().double()), atol=1e-6, rtol=0)   # U is stored float32
    # the same U the readout's Π uses (prepare_query)
    from test_inv_readout_inverse import GRID, make_z
    with torch.no_grad():
        query = model.prepare_query(make_z(1), GRID)
    assert torch.equal(query.readout_basis.double(), u)


def test_window_values_by_hand():
    t = tool()
    loss = comparison.build_condition("identity", "cpu")[1]
    e, n = 24, 5
    q = torch.linalg.qr(torch.randn(e, e, generator=torch.Generator().manual_seed(4), dtype=torch.float64))[0]
    u = q[:, :4]
    z = torch.randn(1, n, e, generator=torch.Generator().manual_seed(5))
    inside = (torch.randn(1, n, 4, generator=torch.Generator().manual_seed(6), dtype=torch.float64)@u.T).float()
    outside = (torch.randn(1, n, 4, generator=torch.Generator().manual_seed(7), dtype=torch.float64)@q[:, 8:12].T).float()
    for delta, share in ((inside, 1.), (outside, 0.)):
        target = z+delta
        v = t.window_values(z, target, dict(model=u), loss)
        assert v["energy_share_u:model"] == pytest.approx(share, abs=1e-6)
        assert v["identity"] == pytest.approx(_numpy_distance(z[0].numpy(), target[0].numpy()), rel=1e-5)
        perfect, untouched = ("u", "pi") if share == 1. else ("pi", "u")
        assert v[f"{perfect}_reference:model"] == pytest.approx(0., abs=1e-5)
        assert v[f"{untouched}_reference:model"] == pytest.approx(v["identity"], rel=1e-5)
    mixed = z+inside+outside
    v = t.window_values(z, mixed, dict(model=u), loss)
    d = (inside+outside).double()
    assert v["energy_share_u:model"] == pytest.approx(float(inside.double().square().sum()/d.square().sum()), rel=1e-6)
    assert v["pi_reference:model"] == pytest.approx(_numpy_distance((z+outside)[0].numpy(), mixed[0].numpy()), rel=1e-4)
    assert t.window_values(z, z.clone(), dict(model=u), loss)["energy_share_u:model"] is None


def test_train_moments_against_numpy(vdp_cache, real, env):
    t = tool()
    cov, change = t.train_moments(vdp_cache, (0, 9), 1408)
    zs = [np.load(vdp_cache/f"{i:04d}"/"raw_z.npy").astype(np.float64) for i in (0, 9)]
    tokens = np.concatenate([z.reshape(-1, 1408) for z in zs])
    assert np.allclose(cov.numpy(), np.cov(tokens.T, bias=True), atol=1e-8)
    diffs = np.concatenate([(z[1:]-z[:-1]).reshape(-1, 1408) for z in zs])
    assert np.allclose(change.numpy(), diffs.T@diffs/len(diffs), atol=1e-8)
    with pytest.raises(SystemExit, match="not a real train cache"):
        t.train_moments(vdp_cache, (36,), 1408)


def test_run_tool_end_to_end(vdp_cache, real, env, tmp_path, monkeypatch):
    t = tool()
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    model = wide_painter_model()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(model, loss))
    job = _job(tmp_path)
    out = tmp_path/"r.json"
    assert t.main(["--job", str(job), "--features", str(vdp_cache), "--output", str(out), "--pca-trajectories", "4"]) == 0
    r = json.loads(out.read_text())
    assert (r["kind"], r["dataset"], r["condition"], r["feature_dim"], r["latent_dim"]) == ("readin_subspace", VDP.tag, "po_jepa_full", 1408, 64)
    assert r["random_overlap"] == pytest.approx(64/1408) and r["pca_trajectories"] == [0, 8, 16, 24]
    assert len(r["rows"]) == 80 and set(r["by_duration"]) == {"1", "2", "4", "8"}
    assert r["overall"] == t.summarize(r["rows"], ("model", "random")) and r["scientific_conclusions_verified"] is False
    assert all(0 <= v <= 1 for v in r["overlaps"].values())
    assert r["watch"] == [k for k in ("model:feature_pca", "model:change_pca") if r["overlaps"][k] > .2]
    # spot check one window against numpy with the independent U
    u = cholesky_u(model.p_in.basis.detach().double()).numpy()
    row = next(x for x in r["rows"] if (x["trajectory_id"], x["duration_cycles"]) == (38, 2.))
    raw = np.load(vdp_cache/"0038"/"raw_z.npy").astype(np.float32)
    z, y = raw[row["start_tick"]].astype(np.float64), raw[row["start_tick"]+2].astype(np.float64)
    delta = y-z
    inside = delta@u@u.T
    assert row["values"]["energy_share_u:model"] == pytest.approx(float((inside**2).sum()/(delta**2).sum()), rel=1e-6)
    assert row["values"]["pi_reference:model"] == pytest.approx(_numpy_distance((z+delta-inside).astype(np.float32), y), rel=1e-4)
    assert row["values"]["u_reference:model"] == pytest.approx(_numpy_distance((z+inside).astype(np.float32), y), rel=1e-4)
    # overlap with the feature principal components, recomputed with numpy on the same four trajectories
    tokens = np.concatenate([np.load(vdp_cache/f"{i:04d}"/"raw_z.npy").astype(np.float64).reshape(-1, 1408) for i in (0, 8, 16, 24)])
    values, vectors = np.linalg.eigh(np.cov(tokens.T, bias=True))
    pcs = vectors[:, np.argsort(values)[::-1][:64]]
    s = np.linalg.svd(u.T@pcs, compute_uv=False)
    assert r["overlaps"]["model:feature_pca"] == pytest.approx(float((s**2).mean()), rel=1e-6)
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    with pytest.raises(SystemExit, match="exists"):
        t.main(["--job", str(job), "--features", str(vdp_cache), "--output", str(out)])


def test_refuses_models_without_a_painter(vdp_cache, real, env, tmp_path, monkeypatch):
    t = tool()
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(.5), loss))
    job = _job(tmp_path, "matched_transformer")
    with pytest.raises(SystemExit, match="no painter"):
        t.main(["--job", str(job), "--features", str(vdp_cache), "--output", str(tmp_path/"x.json")])
    assert not (tmp_path/"x.json").exists()

"""LEVAL (2026-12-05): the three evaluation additions of the ladder's evaluation-only pass (task sheet
task-sheets/2026-12-05_ladder-eval-only_for-GPU.md §4): action_check mode negate, mode canonical (AUDIT1 #1, pinned to
the matched_transformer training call), and tools/reference_predictors.py (mean frame and linear extrapolation on the
formal evaluation matrix). Expected numbers are recomputed here with numpy (LN distances, the Van der Pol RK4 of
test_act_action_check, PCA, ridge and rollouts of rc_r1.py written out), not with the helpers under test.

Cache fixture: van_der_pol:40 with the fake encoder (train 0-31, validation 32-35, test 36-39), shared with
test_act_action_check (vdp_cache, vdp_truth).
"""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from po_jepa import datasets, systems
from po_jepa.actions import ControlSpec
from po_jepa.baselines import TokenTransformer, TransformerSpec
from po_jepa.runtime import action_check, cache, comparison, data, evaluation, reference_predictors as rp, v7jobs
from test_act_action_check import (FULL, OTHER, VDP, ReadsActions, ReadsStructure, _controls, _d, _job, _ln, _loader,
                                   _tool, _val_probe, _vdp_rk4, _window, env, stub_probe, vdp_cache, vdp_truth)  # noqa: F401
from test_s25c_long_horizon import active, real  # noqa: F401

TRAIN_IDS, TEST_IDS = tuple(range(32)), tuple(range(36, 40))


# ---------------------------------------------------------------- negate

def _spec(scale=(2., .5), offset=(.1, -.2), lower=(-.9, -.4), upper=(1.1, .3)):
    return ControlSpec(2, .25, ("u_x", "u_y"), ("simulation_position_per_second",)*2, lower, upper, scale, offset, "test")


def test_negate_controls_by_hand(active):
    active(VDP)
    own = _controls(*FULL, tid=36, start=2, total=8.)
    neg = action_check.negate_controls(own)
    np.testing.assert_array_equal(action_check.tick_actions(neg), -action_check.tick_actions(own))
    for name in ("starts", "ends", "n_segments", "segment_valid", "duration", "source_origin_seconds"):
        assert torch.equal(getattr(neg, name), getattr(own, name))
    assert neg.source_ids == ("negated-action",) and neg.control_spec == own.control_spec
    # with scale and offset: u_model' = (-(u*s+o) - o)/s, values written out (own has three segments: 0-2, 2-6, 6-8)
    spec = _spec(lower=(-1.2, -.4), upper=(1.2, .3))
    u = torch.tensor([[[.2, .1], [-.3, .4], [.5, -.2]]])
    assert own.u_values.shape == u.shape
    c = replace(own, control_spec=spec, u_values=u)
    phys = u[0].double().numpy()*np.array([2., .5])+np.array([.1, -.2])             # x .5 -.5 1.1, y -.15 0 -.3
    n = action_check.negate_controls(c)
    np.testing.assert_allclose(n.u_values[0].numpy(), (-phys-np.array([.1, -.2]))/np.array([2., .5]), rtol=0, atol=1e-6)
    np.testing.assert_allclose(n.u_values[0].double().numpy()*np.array([2., .5])+np.array([.1, -.2]), -phys, atol=1e-6)
    # a negated value outside the bounds is refused with its excess, never clipped: negated y = .15, 0, .3 above .1
    tight = replace(c, control_spec=_spec(lower=(-1.2, -.4), upper=(1.2, .1)))
    with pytest.raises(ValueError, match="outside the physical bounds by 0.2"):
        action_check.negate_controls(tight)
    assert action_check.negate_excess(-phys, tight.control_spec) == pytest.approx(.2)
    assert action_check.negate_excess(-phys, _spec(lower=(-1., -.4), upper=(1.2, .3))) == pytest.approx(.1)   # x -1.1 < -1
    assert action_check.negate_excess(np.zeros((0, 2)), spec) == 0.


def test_negate_on_the_bound_after_float32_encoding(active):
    """Codex LEVAL1 P2: a command exactly on a bound, encoded in float32 (scale .7, offset .01), negates a few ulps past
    the opposite bound; it is accepted, lands inside the transformed bounds the model call checks, and a real excess
    is still refused."""
    from po_jepa.actions import validate_action_segments
    active(VDP)
    own = _controls(*FULL, tid=36, start=2, total=8.)
    spec = _spec(scale=(.7, .7), offset=(.01, .01), lower=(-.5, -.5), upper=(.5, .5))
    phys = torch.tensor([[[.5, -.5], [-.5, .5], [.25, 0.]]])
    u = (phys-phys.new_tensor(spec.offset))/phys.new_tensor(spec.scale)   # float32, as from_physical_segments encodes
    c = replace(own, control_spec=spec, u_values=u)
    raw = -(u*u.new_tensor(spec.scale)+u.new_tensor(spec.offset))
    assert float(raw.min()) < -.5                                 # the roundoff case Codex found: -0.50000006
    n = action_check.negate_controls(c)
    validate_action_segments(n, query_duration=n.duration.double().cpu())   # the model call's own check passes
    np.testing.assert_allclose(n.u_values.double().numpy()*.7+.01, -phys.double().numpy(), atol=1e-6)
    assert action_check.negate_roundoff(spec) == pytest.approx([8*np.finfo(np.float32).eps*.51]*2)
    with pytest.raises(ValueError, match="outside the physical bounds"):   # 1e-4 past a bound is not roundoff
        action_check.negate_controls(replace(c, control_spec=_spec(scale=(.7, .7), offset=(.01, .01),
                                                                   lower=(-.4999, -.5), upper=(.5, .5))))


def test_mode_controls_negate_and_canonical(active):
    active(VDP)
    z = torch.randn(1, 256, 1408, generator=torch.Generator().manual_seed(0))
    own = _controls(*FULL, tid=36, start=2, total=8.)                                   # local boundaries 2, 6
    other = _controls(*OTHER, tid=37, start=2, total=8.)
    direct, aligned = action_check.mode_controls(_window(z, z+1, own, 36, 2), _window(z, z+2, other, 37, 2))
    np.testing.assert_array_equal(action_check.tick_actions(aligned["negate"]), -action_check.tick_actions(own))
    assert [(float(a), float(b)) for a, b in zip(direct["negate"].starts[0], direct["negate"].ends[0])] == \
        [(float(a), float(b)) for a, b in zip(direct["real"].starts[0], direct["real"].ends[0])]
    # canonical: the window's own segments, no T/2 cut (boundaries 2 and 6; main adds 4)
    seg = lambda c: [(float(c.starts[0, j]), float(c.ends[0, j])) for j in range(int(c.n_segments[0]))]
    assert seg(direct["canonical"]) == [(0., 2.), (2., 6.), (6., 8.)] and direct["canonical"] is own
    assert seg(direct["main"]) == [(0., 2.), (2., 4.), (4., 6.), (6., 8.)]
    # a value-reading predictor: negate = the mirrored integral; canonical = real (the integral is the same)
    model = ReadsActions(.5)
    p = {m: model(z, direct[m], own.duration, None) for m in direct}
    assert torch.allclose(p["canonical"], p["real"], atol=1e-6)
    np.testing.assert_allclose((p["negate"]-z)[0, 0, 2:4].numpy(), -(p["real"]-z)[0, 0, 2:4].numpy(), atol=1e-6)
    # a structure-reading predictor sees canonical as another segmentation
    blind = ReadsStructure()
    assert not torch.equal(blind(z, direct["canonical"], own.duration, None), blind(z, direct["main"], own.duration, None))
    assert torch.equal(blind(z, direct["negate"], own.duration, None), blind(z, direct["real"], own.duration, None))


def test_canonical_is_what_the_transformer_is_trained_with(vdp_cache, real, env):
    """AUDIT1 #1: the controls comparison.condition_step hands to a matched_transformer for one cached train window
    (collated by data.collate_windows) are exactly canonical_controls(window.inputs.controls), and not the main
    evaluation's split path; the prediction of the trained-on call and of canonical are bitwise equal."""
    window = cache.read_window(vdp_cache/"0003", start_tick=5, duration_cycles=8., expected_split="train", device="cpu")
    batch = data.collate_windows([window])
    torch.manual_seed(0)
    model = TokenTransformer(TransformerSpec(encoder_dim=1408, residual=True))
    torch.nn.init.normal_(model.p_out.weight, std=.01)       # the residual read-out starts at zero: give it a response
    seen = []
    original = model.forward

    def recording(raw, controls, duration, grid):
        seen.append(controls)
        return original(raw, controls, duration, grid)
    model.forward = recording
    loss = replace(comparison.build_condition("identity", "cpu")[1], time_weight=0., space_weight=0.)
    canonical = action_check.canonical_controls(window.inputs.controls)
    model.eval()
    with torch.no_grad():
        before = original(window.inputs.raw_z, canonical, window.inputs.duration, window.inputs.grid)
        main = original(window.inputs.raw_z, action_check.direct_controls(window.inputs.controls, window.inputs.duration),
                        window.inputs.duration, window.inputs.grid)
    model.train()
    comparison.condition_step("matched_transformer", model, comparison.make_optimizer(model), batch, loss, 0)
    assert len(seen) == 1
    trained = seen[0]
    for name in ("starts", "ends", "n_segments", "segment_valid", "duration", "source_origin_seconds"):
        assert torch.equal(getattr(trained, name), getattr(canonical, name)), name
    assert torch.equal(trained.u_values, canonical.u_values) and trained.control_spec == canonical.control_spec
    # the training feed has fewer segments than the main evaluation's (window 5..13 does not switch at tick 9)
    assert int(trained.n_segments[0]) < int(action_check.direct_controls(window.inputs.controls, window.inputs.duration).n_segments[0])
    assert not torch.equal(before, main)          # a Transformer reads the segmentation


def test_summarize_negate_and_canonical_by_hand():
    rows = []
    for tid, t, e_real, e_neg, e_main, e_can, ident in ((36, 1., .2, .5, .21, .19, 1.), (37, 1., .4, .4, .45, .40, 2.),
                                                       (36, 2., .3, .6, .30, .36, 1.5)):
        values = {"identity": ident, "error:real": e_real, "error:swap": e_real+.1, "error:zero": e_real, "error:negate": e_neg,
                  "error:main": e_main, "error:canonical": e_can, "shift:swap": .1, "shift:zero": 0., "shift:negate": .3,
                  "shift:main": .02, "shift:canonical": .04, "motion": 1., "cf_true:swap": 1., "cf_true:zero": 1.,
                  "cf_true:negate": 2.}
        rows.append(dict(trajectory_id=tid, duration_cycles=t, values=values, identical=dict(swap=False, zero=False, negate=tid == 37),
                         segments=dict(main=2, common=3, canonical=1)))
    s = action_check.summarize(rows)
    ident = (1.+2.+1.5)/3
    assert s["gain:canonical"] == pytest.approx(1.-(.19+.40+.36)/3/ident)
    assert s["gain_delta:canonical"] == pytest.approx(((.21+.45+.30)-(.19+.40+.36))/3/ident)
    d = np.array([.21-.19, .45-.40, .30-.36])/ident                       # trajectory clusters 36: rows 0, 2; 37: row 1
    c = d-d.mean(); g = np.array([c[0]+c[2], c[1]])
    assert s["gain_delta_se:canonical"] == pytest.approx(np.sqrt(2/1*np.sum(g**2))/3)
    assert s["relative_shift:canonical"] == pytest.approx(.04/ident) and s["segments_mean:canonical"] == 1.
    # negate: the window of trajectory 37 has zero actions (identical) and is left out
    assert s["moved:negate"] == 2 and s["delta:negate"] == pytest.approx(((.5-.2)+(.6-.3))/2)
    assert s["cf_true_rms:negate"] == pytest.approx(2.) and s["relative_shift:negate"] == pytest.approx(.3/((1.+1.5)/2))
    # rows without the new modes (tools/state_baseline.py) give exactly the old keys
    old = [dict(r, values={k: v for k, v in r["values"].items() if "negate" not in k and "canonical" not in k},
                identical={k: v for k, v in r["identical"].items() if k != "negate"}, segments=dict(main=2, common=3)) for r in rows]
    o = action_check.summarize(old)
    assert not [k for k in o if "negate" in k or "canonical" in k] and o["gain:main"] == s["gain:main"]


# ---------------------------------------------------------------- truth and run

def test_truth_negate(vdp_cache, vdp_truth, real, env, tmp_path, monkeypatch):
    tool = _tool("action_check")
    t = json.loads(vdp_truth["test"].read_text())
    assert t["negate_bounds"]["outside_windows"] == 0 and t["negate_bounds"]["upper"] == [.5, .5]
    for w in t["windows"][::5]:
        s, d = w["start_tick"], int(w["duration_cycles"])
        np.testing.assert_array_equal(w["actions"]["negate"], -np.asarray(w["actions"]["real"]))
        states, _ = systems.get().frames(w["trajectory_id"])
        np.testing.assert_allclose(w["y"]["negate"], _vdp_rk4(states[s], -np.asarray(w["actions"]["real"]))*27., atol=1e-7)
    # a truth written before LEVAL (no negate) is refused by run's reader, accepted when only the three modes are asked
    old = dict(t, windows=[dict(w, actions={k: v for k, v in w["actions"].items() if k != "negate"},
                                y={k: v for k, v in w["y"].items() if k != "negate"}) for w in t["windows"]])
    (tmp_path/"old.json").write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="rerun `truth`"):
        tool.load_truth(tmp_path/"old.json", "test", vdp_cache)
    assert tool.load_truth(tmp_path/"old.json", "test", vdp_cache, modes=action_check.MODES)["windows"]
    # asymmetric bounds: windows whose negated actions leave them make truth stop, with count and excess, nothing written
    original = cache._window_controls

    def tight(m, start, total, device):
        c = original(m, start, total, device)
        return replace(c, control_spec=replace(c.control_spec, upper_bounds=(.5, .1)))
    monkeypatch.setattr(cache, "_window_controls", tight)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    with pytest.raises(SystemExit, match=r"windows: the negated actions leave the physical bounds .* \(by up to 0\.[0-9]+"):
        tool.main(["truth", "--system", "van_der_pol", "--trajectories", "40", "--features", str(vdp_cache), "--split", "test",
                   "--output", str(tmp_path/"t.json")])
    assert not (tmp_path/"t.json").exists()


def test_run_tool_negate_and_canonical(vdp_cache, vdp_truth, real, env, tmp_path, monkeypatch):
    tool = _tool("action_check")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    for name, model in (("reads", ReadsActions(.5)), ("blind", ReadsStructure())):
        monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(model, loss))
        _val_probe(vdp_cache, tmp_path/f"probe-{name}", (0, 6, 12, 18, 24, 30), "train")
        out = tmp_path/f"{name}.json"
        tool.main(["run", "--job", str(_job(tmp_path/name)), "--features", str(vdp_cache), "--device", "cpu", "--split", "test",
                   "--truth", str(vdp_truth["test"]), "--probe", str(tmp_path/f"probe-{name}"), "--output", str(out)])
        r = json.loads(out.read_text())
        truth = json.loads(vdp_truth["test"].read_text())
        assert r["negate_bounds"] == truth["negate_bounds"] and "canonical = the window's own segmentation" in r["action_alignment"]
        assert set(r["rows"][0]["values"]) == {*action_check.CHECK_FEATURE_KEYS, *action_check.CHECK_TRUTH_KEYS,
                                               *action_check.CHECK_READOUT_KEYS}
        assert r["overall"] == action_check.summarize(r["rows"])
        for row, w in list(zip(r["rows"], truth["windows"]))[::7]:
            tid, s, t = row["trajectory_id"], row["start_tick"], int(row["duration_cycles"])
            raw = np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)
            v = row["values"]
            assert row["segments"]["canonical"] <= row["segments"]["main"]
            assert row["identical"]["negate"] == (not np.any(w["actions"]["real"]))
            assert v["cf_true:negate"] == pytest.approx(np.linalg.norm(np.subtract(w["y"]["negate"], w["y"]["real"])), rel=1e-9, abs=1e-12)
            if name == "reads":
                integral = -np.asarray(w["actions"]["real"], dtype=np.float32).astype(np.float64).sum(0)
                p = raw[s].astype(np.float64); p[:, 0] += .01*t; p[:, 2] += .5*integral[0]; p[:, 3] += .5*integral[1]
                assert v["error:negate"] == pytest.approx(_d(p.astype(np.float32), raw[s+t]), rel=2e-5)
                assert v["error:canonical"] == pytest.approx(v["error:real"], rel=1e-5)
            else:
                assert v["error:negate"] == v["error:real"] and v["shift:negate"] == 0.
        if name == "blind":       # a segmentation reader: canonical differs from main wherever the window has no switch at T/2
            assert r["overall"]["relative_shift:canonical"] > 0 and r["overall"]["gain_delta:canonical"] != 0.
            assert r["overall"]["delta:negate"] == 0.


# ---------------------------------------------------------------- reference predictors

def test_cycle_actions_equal_tick_actions_and_survive_the_half_split(active):
    active(VDP)
    own = _controls(*FULL, tid=36, start=2, total=8.)
    np.testing.assert_array_equal(rp.cycle_actions(own), action_check.tick_actions(own))
    one = _controls(*FULL, tid=36, start=5, total=1.)
    split = action_check.direct_controls(one, one.duration)                 # boundary at 0.5
    with pytest.raises(ValueError):
        action_check.tick_actions(split)
    np.testing.assert_allclose(rp.cycle_actions(split), action_check.tick_actions(one), atol=1e-7)


def _independent(vdp_cache, basis_ids, grid):
    """rc_r1.py written out in numpy at one grid: mu, V, the two linear maps of each rank."""
    def frames(tid):
        raw = torch.from_numpy(np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32))
        if grid == 8:                                 # 2x2 average pool written out (divisible_average_pool)
            raw = raw.reshape(33, 8, 2, 8, 2, 1408).mean((2, 4)).reshape(33, 64, 1408)
        elif grid == 12:
            raw = rp.to_grid(raw, 12)                 # the formal bilinear transfer itself
        return _ln(raw.numpy()).reshape(33, -1)
    mu = np.mean([frames(t) for t in TRAIN_IDS], axis=(0, 1))
    xc = np.concatenate([frames(t) for t in basis_ids])-mu
    ew, eu = np.linalg.eigh(xc@xc.T)
    ew, eu = ew[::-1], eu[:, ::-1]
    v = xc.T@(eu[:, :256]/np.sqrt(ew[:256]))
    c = np.stack([(frames(t)-mu)@v for t in TRAIN_IDS])
    u = np.stack([systems.command_ticks(systems.commanded_controls(t)) for t in TRAIN_IDS]).reshape(-1, 2)
    maps = {}
    for r in (64, 256):
        c0, c1 = c[:, :-1, :r].reshape(-1, r), c[:, 1:, :r].reshape(-1, r)
        one = np.ones((len(c0), 1))
        for kind, x in (("noact", np.hstack([c0, one])), ("actS", np.hstack([c0, u, one]))):
            sc = np.sqrt((x**2).mean(0)) if kind == "actS" else np.ones(x.shape[1])
            xs = x/sc
            gram = xs.T@xs
            w = np.linalg.solve(gram+1e-3*np.trace(gram)/xs.shape[1]*np.eye(xs.shape[1]), xs.T@c1)
            maps[(r, kind)] = w/sc[:, None]
    return mu, v, maps, frames


@pytest.fixture(scope="module")
def reference_fit(vdp_cache, tmp_path_factory):
    """A fit on the fake cache (8 basis trajectories = 264 frames), written once by the tool (real patch by hand)."""
    import copy
    original = cache._read_v7_cache

    def as_real(path, m, sha):
        m = copy.deepcopy(m)
        m["generation"].update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=cache.CHECKPOINT_SHA,
                               encoder_load_report=dict(sha256=cache.CHECKPOINT_SHA, encoder_key="target_encoder", strict=True,
                                                        missing_keys=[], unexpected_keys=[]))
        return original(path, m, sha)
    old_spec, old_env, old_verified = datasets.active(), dict(os.environ), dict(cache._VERIFIED_CACHE)
    cache._read_v7_cache = as_real
    out = tmp_path_factory.mktemp("reffit")/"fit"
    try:
        _tool("reference_predictors").main(["fit", "--system", "van_der_pol", "--trajectories", "40", "--features",
                                            str(vdp_cache), "--basis-trajectories", "8", "--output", str(out)])
    finally:
        cache._read_v7_cache = original
        cache._VERIFIED_CACHE.clear(); cache._VERIFIED_CACHE.update(old_verified)
        os.environ.clear(); os.environ.update(old_env)
        datasets._set_for_tests(old_spec)
    return out


def test_fit_record(reference_fit, env):
    meta = json.loads((reference_fit/"fit.json").read_text())
    assert meta["fit_trajectories"] == list(TRAIN_IDS) and meta["basis_trajectories"] == [0, 4, 8, 12, 16, 20, 24, 28]
    # geometry's names of the formal transfers (configs/train/default.yaml: divisible_average_pool, bilinear_align_corners_false_edge_extension)
    assert meta["transfers"] == {"16": None, "12": "bilinear", "8": "average_pool"}
    assert meta["dataset"] == VDP.tag and meta["grid_note"] == rp.GRID_NOTE and (meta["peak_rss_gb"] > 0 if importlib.util.find_spec("resource") is not None else meta["peak_rss_gb"] is None)
    assert set(meta["variance_explained"]["16"]) == {"64", "256"}


@pytest.mark.parametrize("grid", [16, 8, 12])
def test_references_against_numpy(vdp_cache, reference_fit, real, env, tmp_path, grid):
    """Every row on a few formal queries of one grid, against rc_r1.py written out in numpy."""
    tool = _tool("reference_predictors")
    fits, meta = tool.load_fit(reference_fit, vdp_cache, "test")
    mu, v, maps, frames = _independent(vdp_cache, meta["basis_trajectories"], grid)
    np.testing.assert_allclose(fits[grid]["mu"].numpy(), mu, rtol=0, atol=2e-6)
    config = comparison.build_condition("identity", "cpu")[1]
    models = {row: rp.ReferencePredictor(row, fits, config.layer_norm_epsilon).eval() for row in rp.ROWS}
    queries = [q for q in tool.point_queries() if q.grid_size == grid and q.trajectory_id in (36, 39)][::5]
    rows = tool.evaluate(models, config, vdp_cache, queries, "cpu")
    assert len(rows) == len(queries) > 3
    for row in rows:
        q = row["query"]
        tid, s, t = q["trajectory_id"], q["start_tick"], int(q["duration_cycles"])
        f = frames(tid)
        target = rp.to_grid(torch.from_numpy(np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)), grid)[s+t].numpy()
        u = systems.command_ticks(systems.commanded_controls(tid))[s:s+t]
        start = rp.to_grid(torch.from_numpy(np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)), grid)[s].numpy()
        assert row["values"]["identity"] == pytest.approx(_d(start, target), rel=1e-5)
        assert row["values"]["mean_frame"] == pytest.approx(_d(mu.reshape(grid*grid, 1408), target), rel=1e-4)
        for r in (64, 256):
            for kind, name in (("noact", f"dmd_noact_r{r}"), ("actS", f"dmdS_r{r}")):
                c = (f[s]-mu)@v[:, :r]
                for k in range(t):
                    x = np.concatenate([c, [1.]]) if kind == "noact" else np.concatenate([c, u[k], [1.]])
                    c = x@maps[(r, kind)]
                p = (mu+c@v[:, :r].T).reshape(grid*grid, 1408)
                # float32 bases and coefficients (as rc_r1.py) against float64 numpy: rank-256 rollouts differ by ~3e-4
                assert row["values"][name] == pytest.approx(_d(p, target), rel=1e-3), (name, q)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_references_on_cuda_match_cpu(vdp_cache, reference_fit, real, env):
    """Codex LEVAL1 P1: every row runs with --device cuda (buffers, coefficients, actions on one device) and gives the
    CPU numbers."""
    tool = _tool("reference_predictors")
    fits, _ = tool.load_fit(reference_fit, vdp_cache, "test")
    config = comparison.build_condition("identity", "cpu")[1]
    queries = [q for q in tool.point_queries() if q.trajectory_id == 36][::7]
    out = {}
    for device in ("cpu", "cuda:0"):
        models = {row: rp.ReferencePredictor(row, fits, config.layer_norm_epsilon).to(device).eval() for row in rp.ROWS}
        out[device] = tool.evaluate(models, config, vdp_cache, queries, device)
    for a, b in zip(out["cpu"], out["cuda:0"]):
        assert a["query"] == b["query"]
        for row in rp.ROWS:
            assert b["values"][row] == pytest.approx(a["values"][row], rel=1e-4)


def test_evaluate_tool_and_identity_check(vdp_cache, reference_fit, real, env, tmp_path, monkeypatch):
    tool = _tool("reference_predictors")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    # an identity evaluation of the main evaluation code on the same queries (what runbook A3 writes)
    config = comparison.build_condition("identity", "cpu")[1]
    queries = [q for q in evaluation.build_index() if q.trajectory_id in (36, 37)]
    job = tmp_path/"identity-job"
    evaluation.run_prepared_evaluation(comparison.build_condition("identity", "cpu")[0], "identity", vdp_cache,
                                       job/"evaluation"/"identity", config, queries=queries, device="cpu")
    out = tmp_path/"ref.json"
    tool.main(["evaluate", "--fit", str(reference_fit), "--features", str(vdp_cache), "--limit", "2", "--output", str(out),
               "--identity-job", str(job)])
    r = json.loads(out.read_text())
    point = [q for q in queries if q.kind == "point"]
    assert len(r["rows"]) == len(point) and [x["query"] for x in r["rows"]] == [dict(trajectory_id=q.trajectory_id,
        start_tick=q.start_tick, duration_cycles=q.duration_cycles, grid_size=q.grid_size, kind="point") for q in point]
    assert r["identity_check"]["agrees"] and r["identity_check"]["max_abs_difference"] == 0. and r["identity_check"]["compared"] == len(point)
    cells = {(s["grid_size"], s["duration_cycles"]) for s in r["summary"]}
    assert cells == {(16, t) for t in (1., 2., 3., 4., 8., 12.)} | {(12, t) for t in (1., 2., 3., 4., 8., 12.)} | {(8, t) for t in (1., 2., 4., 8.)}
    for s in r["summary"]:
        mine = [x["values"] for x in r["rows"] if x["query"]["grid_size"] == s["grid_size"] and x["query"]["duration_cycles"] == s["duration_cycles"]]
        assert s["windows"] == len(mine) and s["gain"]["identity"] == 0.
        assert s["gain"]["dmdS_r64"] == pytest.approx(1.-np.mean([m["dmdS_r64"] for m in mine])/np.mean([m["identity"] for m in mine]))
    # a disagreeing identity job is reported, not hidden
    rows = sorted((job/"evaluation"/"identity"/"rows").glob("*.json"))
    first = json.loads(rows[0].read_text()); first["values"]["future_jepa_distance"] += 1e-4
    rows[0].write_text(json.dumps(first))
    check = tool.identity_check(r["rows"], tool.stored_identity(job))
    assert not check["agrees"] and check["max_abs_difference"] == pytest.approx(1e-4, rel=1e-3)
    with pytest.raises(SystemExit, match="identity rows differ"):       # and the command fails, after writing
        tool.main(["evaluate", "--fit", str(reference_fit), "--features", str(vdp_cache), "--output",
                   str(tmp_path/"bad.json"), "--identity-job", str(job)])
    assert not json.loads((tmp_path/"bad.json").read_text())["identity_check"]["agrees"]
    with pytest.raises(SystemExit, match="exists"):
        tool.main(["evaluate", "--fit", str(reference_fit), "--features", str(vdp_cache), "--output", str(out)])


def test_action_check_format(vdp_cache, reference_fit, vdp_truth, real, env, tmp_path, monkeypatch):
    tool = _tool("reference_predictors")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    _val_probe(vdp_cache, tmp_path/"probe", (0, 6, 12, 18, 24, 30), "train")
    out = tmp_path/"ac"
    tool.main(["action-check", "--fit", str(reference_fit), "--features", str(vdp_cache), "--split", "test",
               "--truth", str(vdp_truth["test"]), "--probe", str(tmp_path/"probe"), "--output-dir", str(out)])
    reports = {p.stem: json.loads(p.read_text()) for p in out.glob("*.json")}
    assert set(reports) == set(rp.ALL_ROWS)                                 # LPHYS: and the nearest-neighbour rows
    for row, r in reports.items():
        assert r["kind"] == "action_check" and r["condition"] == f"reference:{row}" and r["job_dir"] is None
        assert r["overall"] == action_check.summarize(r["rows"]) and len(r["rows"]) == 80
        assert r["reference"]["row"] == row and r["probe"]["split"] == "train"
    assert reports["identity"]["overall"]["gain:main"] == 0.
    for row in ("mean_frame", "dmd_noact_r64", "dmd_noact_r256", "nn_noact"):   # no action input: no response at all
        assert reports[row]["overall"]["delta:swap"] == 0. and reports[row]["overall"]["delta:negate"] == 0.
    assert reports["dmdS_r64"]["overall"]["relative_shift:swap"] > 0.       # takes the actions
    assert reports["nn"]["overall"]["relative_shift:swap"] > 0. and reports["nn"]["reference"]["nn_note"] == rp.NN_NOTE
    # the action_check numbers of a reference equal the evaluate numbers on the same grid-16 windows
    ev = tmp_path/"ev.json"
    tool.main(["evaluate", "--fit", str(reference_fit), "--features", str(vdp_cache), "--output", str(ev)])
    e = {(x["query"]["trajectory_id"], x["query"]["start_tick"], x["query"]["duration_cycles"]): x["values"]
         for x in json.loads(ev.read_text())["rows"] if x["query"]["grid_size"] == 16}
    for x in reports["dmdS_r256"]["rows"]:
        assert x["values"]["error:main"] == pytest.approx(e[(x["trajectory_id"], x["start_tick"], x["duration_cycles"])]["dmdS_r256"], rel=1e-5)
    # after the MT merge: every reference row carries readout:main, and tools/main_table.py takes the reports as they
    # are (reference:identity is its copy-start row; no model report, so the table has only reference rows)
    for r in reports.values():
        assert all("readout:main" in x["values"] for x in r["rows"])
        o = r["overall"]
        assert o["readout_mean:main"] == pytest.approx(o["readout_mean:real"], rel=1e-6)   # per-cycle actions: split-free
    table = _tool("main_table")
    table.main(["--inputs", str(out), "--output", str(tmp_path/"table")])
    t = json.loads((tmp_path/"table"/"main_table.json").read_text())["tables"]["van_der_pol-40"]
    assert t["windows"] == 80
    lines = {x["condition"]: x for x in t["rows"]}
    assert set(lines) >= {f"reference:{row}" for row in rp.ROWS if row != "identity"}
    assert all(x["readout_source"] == ["main"] for x in lines.values())
    for d in ("1", "2", "4", "8"):
        s = reports["dmdS_r64"]["by_duration"][d]
        assert lines["reference:dmdS_r64"]["physical_error"][d] == pytest.approx(s["readout_mean:main"], rel=1e-12)


def test_fit_refusals(vdp_cache, real, env, tmp_path, monkeypatch):
    tool = _tool("reference_predictors")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    args = ["fit", "--system", "van_der_pol", "--trajectories", "40", "--features", str(vdp_cache)]
    with pytest.raises(SystemExit, match="rank 256 needs"):
        tool.main([*args, "--basis-trajectories", "4", "--output", str(tmp_path/"small")])
    (tmp_path/"there").mkdir()
    with pytest.raises(SystemExit, match="exists"):
        tool.main([*args, "--output", str(tmp_path/"there")])


# ---------------------------------------------------------------- cross-version read of a ladder (95ccb7c) painter job

LADDER_COMMIT = "95ccb7c"          # the commit of the ladder clones (SCALE_LADDER_RUNBOOK.md, task sheet Part A)


def test_cross_version_reads_a_ladder_painter_job(vdp_cache, vdp_truth, real, env, tmp_path, monkeypatch):
    """Task sheet §4 item 4: a scale-tier painter job (po_jepa_full, tier 1m, main structure) written by the code of
    95ccb7c is read by this tree's action_check.py run --cross-version and reproduces the job's own stored test
    evaluation (the OK line). The job is written by tests/leval_old_writer.py in a subprocess running the 95ccb7c tree
    (git archive), with the protocol cut to a few updates on both sides; the ladder clone's calibration file is used
    as Part B copies it into the new clone (same file name, checked). About 10 CPU minutes."""
    import subprocess
    import sys
    from po_jepa.runtime import checks
    import leval_old_writer as writer
    repo = Path(__file__).resolve().parents[2]
    if subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{LADDER_COMMIT}^{{commit}}"], capture_output=True).returncode:
        pytest.skip(f"needs the git history with {LADDER_COMMIT} (git fetch --unshallow)")
    old = tmp_path/"old"; old.mkdir()
    archive = subprocess.run(["git", "-C", str(repo), "archive", LADDER_COMMIT, "po-jepa-full"], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(old)], input=archive.stdout, check=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_") and k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("leval_old_writer.py")), str(old/"po-jepa-full"),
                        str(vdp_cache), str(tmp_path/"written")], env=env, capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-3000:]
    written = json.loads(r.stdout.strip().splitlines()[-1])
    calibration = Path(written["calibration"])
    assert calibration.is_relative_to(old) and calibration.name.endswith("~be~paint~s1m.yaml")
    original = checks.v7_calibration_path

    def copied():               # Part B: cp <ladder clone>/configs/calibration/<this name> configs/calibration/
        assert original().name == calibration.name, (original().name, calibration.name)
        return calibration
    monkeypatch.setattr(checks, "v7_calibration_path", copied)
    monkeypatch.setattr(checks, "load_protocol", writer.tiny(checks.load_protocol))
    monkeypatch.setattr(os, "environ", dict(os.environ))
    tool = _tool("action_check")
    out = tmp_path/"run.json"
    report = tool.main(["run", "--job", written["job"], "--features", str(vdp_cache), "--split", "test", "--truth",
                        str(vdp_truth["test"]), "--output", str(out), "--device", "cpu", "--cross-version"])
    assert report == 0
    r = json.loads(out.read_text())
    assert r["condition"] == "po_jepa_full" and r["variant"].get("scale") == "1m" and r["variant"].get("painter") == "on"
    assert r["cross_version"]["source_files_sha256"] and r["registration_sha256"] is None
    check = r["evaluation_check"]
    assert check["compared"] == check["windows"] == 80 and check["agrees"], check
    # Codex LEVAL1 P3: tighter than the 1e-5 tolerance of evaluation_check. Not bitwise: the old writer and the new
    # reader are two processes on different code; runs gave 0 and 1.1e-8 (float32 roundoff of a ~0.5 distance)
    assert check["max_abs_future_difference"] <= 1e-6, check
    # the PO-JEPA feed observation: canonical and main give the same prediction on every window up to roundoff (one
    # full-model call each, the T/2 boundary on an integration step end), so the AUDIT1 #1 difference is ~0 here
    assert max(abs(x["values"]["error:canonical"]-x["values"]["error:main"]) for x in r["rows"]) <= 1e-6
    assert abs(r["overall"]["gain_delta:canonical"]) <= 1e-6
    assert set(r["rows"][0]["values"]) >= {"error:negate", "error:canonical"}

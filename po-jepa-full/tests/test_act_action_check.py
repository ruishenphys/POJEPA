"""ACT: action-sensitivity check (runtime/action_check.py, tools/action_check.py) and the tools/probe_actions.py hook.

Cache fixture: van_der_pol:40 with the fake encoder, all three splits (train 0-31, validation 32-35, test 36-39 with five
starts each). Expected numbers are recomputed here with numpy (LN distances, RK4 of the Van der Pol field written out,
means and ratios by hand), not with the helpers under test.
"""

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from po_jepa import datasets, simulation, systems
from po_jepa.actions import ActionSegments, ControlSpec
from po_jepa.runtime import action_check, cache, comparison, data, evaluation, state_readout, v7jobs
from test_s25c_long_horizon import _clean_env, active, real  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
VDP = datasets.parse("van_der_pol:40")
VAL_IDS, TEST_IDS = tuple(range(32, 36)), tuple(range(36, 40))
STARTS = (0, 5, 10, 15, 20)
ENV = dict(PO_JEPA_PROTOCOL="v7", PO_JEPA_SEED="1703", PO_JEPA_UPDATES="10000", PO_JEPA_TEMPORAL_PARTITION="bisection",
           PO_JEPA_READOUT_INIT="xavier", PO_JEPA_DATASET="van_der_pol:40")
EPS = 1e-5


def _tool(name):
    sys.path.insert(0, str(ROOT/"tools"))
    spec = importlib.util.spec_from_file_location(f"{name}_tool", ROOT/f"tools/{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def encode(out, system="van_der_pol", splits="train,validation,test"):
    args = ["--system", system, "--trajectories", "40", "--output", str(out)]
    for mode, extra in (("encode", ["--fake-encoder", "--device", "cpu", "--splits", splits]), ("finalize", ["--splits", splits])):
        r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), mode, *args, *extra],
                           env=_clean_env(), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    return out


@pytest.fixture(scope="module")
def vdp_cache(tmp_path_factory):
    return encode(tmp_path_factory.mktemp("act")/"van_der_pol")


@pytest.fixture
def env(monkeypatch, active):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    active(VDP)


@pytest.fixture(scope="module")
def vdp_truth(vdp_cache, tmp_path_factory):
    """Truth JSONs of both splits, written once by the tool (the `real` patch is applied by hand for the module scope)."""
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
    cache._VERIFIED_CACHE.clear()
    out = tmp_path_factory.mktemp("truth")
    try:
        tool = _tool("action_check")
        for split in ("validation", "test"):
            tool.main(["truth", "--system", "van_der_pol", "--trajectories", "40", "--features", str(vdp_cache),
                       "--split", split, "--output", str(out/f"{split}.json")])
    finally:
        cache._read_v7_cache = original
        cache._VERIFIED_CACHE.clear(); cache._VERIFIED_CACHE.update(old_verified)
        os.environ.clear(); os.environ.update(old_env)
        datasets._set_for_tests(old_spec)
    return {split: out/f"{split}.json" for split in ("validation", "test")}


def _ln(x):
    x = np.asarray(x, dtype=np.float64)
    return (x-x.mean(-1, keepdims=True))/np.sqrt(x.var(-1, keepdims=True)+EPS)


def _d(p, y):
    return float(np.abs(_ln(p)-_ln(y)).mean())


def _controls(values, lengths, tid=36, start=0, total=None):
    """One window's ActionSegments from per-segment values and lengths (ticks), through the cache's own converter."""
    ends = np.cumsum(lengths)
    m = dict(trajectory_id=tid, controls=dict(starts_ticks=[0, *ends[:-1].tolist()], ends_ticks=ends.tolist(),
                                              values=[list(v) for v in values], units="simulation_position_per_second"))
    return cache._window_controls(m, start, float(ends[-1]-start if total is None else total), "cpu")


FULL = ([[.1, -.2], [0., 0.], [.3, .4], [-.5, .25], [.2, .2], [.05, -.05]], [4, 4, 8, 8, 4, 4])     # covers [0, 32)


def _window(z, target, controls, tid=36, start=0, split="test"):
    t = float(controls.duration[0])
    x = cache.WindowInput(z, controls, torch.tensor([t], dtype=torch.float64), cache.regular_grid(16, 16),
                          torch.tensor([start*.25], dtype=torch.float64), "img-a", tid, split)
    y = cache.WindowTarget(target, torch.tensor([(start+t)*.25], dtype=torch.float64), "img-b")
    return cache.CacheWindow(x, y, dict(actual_manifest_sha256="m", generation=dict(evidence_role="real_frozen_encoder"),
                                        observation_variant="canonical"))


class ReadsActions(torch.nn.Module):
    """P = z + 0.01 T q + gain * (integral of u over the window) . (p_x, p_y): linear in the actions, known response."""
    def __init__(self, gain=.5):
        super().__init__()
        self.gain = gain
        self.weight = torch.nn.Parameter(torch.tensor([.5, -1.5]))
        self.register_buffer("count", torch.tensor([3.]))

    def forward(self, raw, controls, duration, grid):
        n = int(controls.n_segments[0])
        length = (controls.ends[0, :n]-controls.starts[0, :n]).double()
        integral = (length[:, None]*controls.u_values[0, :n].double().cpu()).sum(0)
        out = raw.double().clone()
        out[..., 0] += .01*float(duration[0])
        out[..., 2] += self.gain*float(integral[0])
        out[..., 3] += self.gain*float(integral[1])
        return out.float()


def stub_probe(z):
    """A 'probe' with a formula that is easy to redo by hand: token mean of raw channels 2 and 3, times 10."""
    return z.double().mean(1)[:, 2:4].cpu().numpy()*10.


# ---------------------------------------------------------------- windows and donors

def test_window_keys_and_donors(active):
    active(VDP)
    assert action_check.window_keys("test") == [(i, s, t) for i in TEST_IDS for s in STARTS for t in (1., 2., 4., 8.)]
    assert action_check.window_keys("validation") == [(i, s, t) for i in VAL_IDS for s in STARTS for t in (1., 2., 4., 8.)]
    assert [action_check.donor_of("test", i) for i in TEST_IDS] == [37, 38, 39, 36]
    assert [action_check.donor_of("validation", i) for i in VAL_IDS] == [33, 34, 35, 32]
    index = {(q.trajectory_id, q.start_tick, float(q.duration_cycles)) for q in evaluation.build_index()
             if q.kind == "point" and q.grid_size == 16}
    assert set(action_check.window_keys("test")) <= index
    for bad in ("train", "all"):
        with pytest.raises(ValueError):
            action_check.window_keys(bad)
        with pytest.raises(ValueError):
            action_check.donor_of(bad, 36)
    with pytest.raises(ValueError):
        action_check.donor_of("validation", 36)


def test_window_keys_formal_scale(active):
    """2000 trajectories: 20 selected validation trajectories x 5 x 4 = 400 windows; 200 test x 2 starts x 4 = 1600,
    the test donor is the main evaluation's (trajectory + 5), the validation donor the next selected trajectory."""
    active(datasets.parse("van_der_pol:2000"))
    val, test = action_check.window_keys("validation"), action_check.window_keys("test")
    assert len(val) == 400 and len(test) == 1600
    assert sorted({k[0] for k in val}) == [1600+10*i for i in range(20)]
    assert action_check.donor_of("validation", 1600) == 1610 and action_check.donor_of("validation", 1790) == 1600
    assert action_check.donor_of("test", 1800) == 1805 == datasets.donor_id(1800)
    with pytest.raises(ValueError):
        action_check.donor_of("validation", 1601)             # a validation trajectory that is not one of the 20
    # --limit: test starts repeat every 5 trajectories and the donor is 5 further, so a multiple of 10 is needed
    tool = _tool("action_check")
    keys = tool.limited_keys("test", 10)
    assert len(keys) == 80 and [tool.donor_for("test", t, keys) for t in range(1800, 1810)] == [*range(1805, 1810), *range(1800, 1805)]
    with pytest.raises(SystemExit, match="multiple of 10"):
        tool.donor_for("test", 1800, tool.limited_keys("test", 4))
    keys = tool.limited_keys("validation", 2)
    assert len(keys) == 40 and [tool.donor_for("validation", t, keys) for t in (1600, 1610)] == [1610, 1600]


# ---------------------------------------------------------------- actions

def test_tick_actions_expands_segments(active):
    active(VDP)
    c = _controls(*FULL, start=2, total=8.)                   # ticks 2..9: (.1,-.2) x2, (0,0) x4, (.3,.4) x2
    expected = np.array([[.1, -.2]]*2+[[0., 0.]]*4+[[.3, .4]]*2)
    np.testing.assert_allclose(action_check.tick_actions(c), expected, atol=1e-7)
    assert action_check.tick_actions(c).dtype == np.float64
    one = _controls(*FULL, start=5, total=1.)
    np.testing.assert_allclose(action_check.tick_actions(one), [[0., 0.]], atol=0)
    half = comparison.split_action_segments(c, tau=torch.tensor([2.5], dtype=torch.float64), sigma=torch.tensor([5.5], dtype=torch.float64))
    with pytest.raises(ValueError):
        action_check.tick_actions(half.first)                 # 2.5 cycles: not a whole number
    with pytest.raises(ValueError):
        action_check.tick_actions(comparison.concatenate_action_segments(half.second, half.first))   # switches inside a cycle


def test_tick_actions_applies_scale_and_offset():
    spec = ControlSpec(2, .25, ("a", "b"), ("x", "x"), (-1., 0.), (3., 4.), (2., .5), (1., 2.), "test")
    c = ActionSegments(torch.tensor([[0., 1.]], dtype=torch.float64), torch.tensor([[1., 2.]], dtype=torch.float64),
                       torch.tensor([[[.5, 1.], [-1., 4.]]]), torch.tensor([2]), torch.ones(1, 2, dtype=torch.bool),
                       torch.zeros(1, dtype=torch.float64), torch.tensor([2.], dtype=torch.float64), spec, ("p",))
    np.testing.assert_allclose(action_check.tick_actions(c), [[2., 2.5], [-1., 4.]])       # u*scale + offset
    zero = action_check.zero_controls(c)
    np.testing.assert_allclose(zero.u_values.numpy(), [[[-.5, -4.], [-.5, -4.]]])            # (0 - offset)/scale
    np.testing.assert_allclose(action_check.tick_actions(zero), np.zeros((2, 2)), atol=1e-7)
    outside = ControlSpec(2, .25, ("a", "b"), ("x", "x"), (1., 0.), (3., 4.), (1., 1.), (0., 0.), "test")
    with pytest.raises(ValueError):
        action_check.zero_controls(ActionSegments(c.starts, c.ends, torch.tensor([[[2., 1.], [2., 1.]]]), c.n_segments,
                                                  c.segment_valid, c.source_origin_seconds, c.duration, outside, ("p",)))


def test_zero_controls_keep_the_path(active):
    active(VDP)
    c = _controls(*FULL, start=2, total=8.)
    z = action_check.zero_controls(c)
    assert torch.equal(z.starts, c.starts) and torch.equal(z.ends, c.ends) and torch.equal(z.n_segments, c.n_segments)
    assert torch.equal(z.duration, c.duration) and z.control_spec == c.control_spec and z.u_values.shape == c.u_values.shape
    assert not z.u_values.any() and c.u_values.any() and z.source_ids != c.source_ids
    assert not evaluation.identical_controls(c, z, c.duration)
    quiet = _controls(*FULL, start=4, total=4.)               # ticks 4..7 are the zero segment
    assert evaluation.identical_controls(quiet, action_check.zero_controls(quiet), quiet.duration)


def test_direct_controls_and_mode_controls(active):
    active(VDP)
    z = torch.randn(1, 256, 1408, generator=torch.Generator().manual_seed(0))
    own = _controls(*FULL, tid=36, start=2, total=8.)
    other = _controls([[-.3, .1]]*8, [4]*8, tid=37, start=2, total=8.)
    w, donor = _window(z, z+1, own, 36, 2), _window(z, z+2, other, 37, 2)
    modes = action_check.mode_controls(w, donor)
    assert tuple(modes) == action_check.MODES
    np.testing.assert_allclose(action_check.tick_actions(modes["real"]), action_check.tick_actions(own), atol=0)
    np.testing.assert_allclose(action_check.tick_actions(modes["swap"]), np.array([[-.3, .1]]*8), atol=1e-7)
    assert not modes["zero"].u_values.any()
    # the split-and-joined path has a boundary at T/2 = 4, as evaluation.point_metrics passes it
    assert 4. in modes["real"].ends[0].tolist() and torch.equal(modes["zero"].ends, modes["real"].ends)
    model = ReadsActions()
    direct = model(z, action_check.direct_controls(own, own.duration), own.duration, w.inputs.grid)
    assert torch.equal(direct, model(z, own, own.duration, w.inputs.grid))        # same piecewise-constant function
    for bad in (_window(z, z, own, 36, 2), _window(z, z, _controls([[-.3, .1]]*8, [4]*8, tid=37, start=3, total=8.), 37, 3),
                _window(z, z, _controls([[-.3, .1]]*8, [4]*8, tid=37, start=2, total=4.), 37, 2),
                _window(z, z, other, 37, 2, split="validation")):
        with pytest.raises(ValueError):
            action_check.mode_controls(w, bad)


# ---------------------------------------------------------------- one window

def test_feature_and_readout_values_by_hand():
    g = torch.Generator().manual_seed(1)
    z, target = torch.randn(1, 6, 8, generator=g), torch.randn(1, 6, 8, generator=g)
    preds = {m: torch.randn(1, 6, 8, generator=g) for m in action_check.MODES}
    loss = comparison.build_condition("identity", "cpu")[1]
    v = action_check.feature_values(preds, z, target, loss)
    assert set(v) == set(action_check.FEATURE_KEYS)
    assert v["identity"] == pytest.approx(_d(z, target), rel=1e-5)
    for m in action_check.MODES:
        assert v[f"error:{m}"] == pytest.approx(_d(preds[m], target), rel=1e-5)
    for m in ("swap", "zero"):
        assert v[f"shift:{m}"] == pytest.approx(_d(preds[m], preds["real"]), rel=1e-5)
    read = dict(real=[1., 2.], swap=[4., 6.], zero=[1., 1.])
    truth = dict(real=[0., 2.], swap=[3., 2.], zero=[0., 0.])
    r = action_check.readout_values(read, [0., 2.5], [-3., -2.], truth)
    assert set(r) == set(action_check.READOUT_KEYS)
    assert r["motion"] == 5. and r["floor"] == .5
    assert (r["readout:real"], r["readout:swap"], r["readout:zero"]) == (1., math.hypot(4, 4), math.hypot(1, 1))
    # swap: true effect (3, 0), predicted (3, 4); zero: true (0, -2), predicted (0, -1)
    assert (r["cf_true:swap"], r["cf_pred:swap"], r["cf_error:swap"], r["cf_inner:swap"]) == (3., 5., 4., 9.)
    assert (r["cf_true:zero"], r["cf_pred:zero"], r["cf_error:zero"], r["cf_inner:zero"]) == (2., 1., 1., 2.)
    assert (r["own:swap"], r["own:zero"]) == (math.hypot(1, 4), math.hypot(1, 1))
    with pytest.raises(ValueError):
        action_check.readout_values(read, [0., 2.5, 1.], [-3., -2.], truth)


def test_model_window_against_numpy(active):
    active(VDP)
    g = torch.Generator().manual_seed(2)
    z = torch.randn(1, 256, 1408, generator=g); target = z+.3*torch.randn(1, 256, 1408, generator=g)
    own = _controls(*FULL, tid=36, start=2, total=8.)
    other = _controls([[-.3, .1]]*8, [4]*8, tid=37, start=2, total=8.)
    w, donor = _window(z, target, own, 36, 2), _window(z, z, other, 37, 2)
    model, loss = ReadsActions(.5).eval(), comparison.build_condition("identity", "cpu")[1]
    truth = dict(real=np.array([1., 2.]), swap=np.array([-2., 3.]), zero=np.array([.5, 1.]))
    v = action_check.model_window(model, loss, w, action_check.mode_controls(w, donor), stub_probe, np.array([0., 0.]), truth)
    assert set(v) == set(action_check.FEATURE_KEYS)|set(action_check.READOUT_KEYS)
    # integrals over ticks 2..9: own = 2(.1,-.2) + 4(0,0) + 2(.3,.4) = (.8, .4); donor = 8(-.3,.1) = (-2.4, .8); zero = 0
    zz = z[0].double().numpy()
    def predict(ix, iy):
        p = zz.copy(); p[:, 0] += .08; p[:, 2] += .5*ix; p[:, 3] += .5*iy
        return p.astype(np.float32)
    preds = dict(real=predict(.8, .4), swap=predict(-2.4, .8), zero=predict(0., 0.))
    for m in action_check.MODES:
        assert v[f"error:{m}"] == pytest.approx(_d(preds[m], target[0]), rel=1e-5)
    assert v["shift:swap"] == pytest.approx(_d(preds["swap"], preds["real"]), rel=1e-5)
    read = {m: preds[m].astype(np.float64).mean(0)[2:4]*10. for m in action_check.MODES}
    assert v["readout:zero"] == pytest.approx(np.linalg.norm(read["zero"]-truth["real"]), rel=1e-6)
    # predicted response of the swap in readout units: 10 * 0.5 * (integral difference) = (-16, 2)
    assert v["cf_pred:swap"] == pytest.approx(math.hypot(16, 2), rel=1e-5)
    assert v["cf_inner:swap"] == pytest.approx((-16.)*(-3.)+2.*1., rel=1e-5)
    assert v["cf_true:zero"] == pytest.approx(math.hypot(.5, 1.)) and v["own:swap"] == pytest.approx(np.linalg.norm(read["swap"]-truth["swap"]), rel=1e-6)
    assert v["floor"] == pytest.approx(np.linalg.norm(target[0].double().numpy().mean(0)[2:4]*10.-truth["real"]), rel=1e-6)
    plain = action_check.model_window(model, loss, w, action_check.mode_controls(w, donor))
    assert set(plain) == set(action_check.FEATURE_KEYS) and plain["error:swap"] == v["error:swap"]
    with pytest.raises(ValueError):
        action_check.model_window(model, loss, w, action_check.mode_controls(w, donor), stub_probe)
    with pytest.raises(ValueError):
        action_check.finite(dict(a=float("nan")))


# ---------------------------------------------------------------- summary and verdict

def _row(tid, t, identical, **values):
    base = {k: 0. for k in (*action_check.FEATURE_KEYS, *action_check.READOUT_KEYS)}
    base.update(values)
    return dict(trajectory_id=tid, duration_cycles=t, identical=dict(swap=identical, zero=False), values=base)


def test_summarize_by_hand():
    rows = [_row(1, 1., False, **{"identity": .4, "error:real": .2, "error:swap": .3, "error:zero": .2, "shift:swap": .1,
                                 "floor": 1., "readout:real": 3., "readout:swap": 5., "motion": 10.,
                                 "cf_true:swap": 4., "cf_pred:swap": 2., "cf_error:swap": 2., "cf_inner:swap": 8., "own:swap": 1.}),
            _row(1, 1., False, **{"identity": .6, "error:real": .4, "error:swap": .4, "error:zero": .5, "shift:swap": .3,
                                 "floor": 2., "readout:real": 4., "readout:swap": 4., "motion": 20.,
                                 "cf_true:swap": 3., "cf_pred:swap": 3., "cf_error:swap": 0., "cf_inner:swap": 9., "own:swap": 2.}),
            _row(2, 1., False, **{"identity": .5, "error:real": .3, "error:swap": .6, "error:zero": .3, "shift:swap": .2,
                                 "floor": 2., "readout:real": 0., "readout:swap": 12., "motion": 0.,
                                 "cf_true:swap": 12., "cf_pred:swap": 0., "cf_error:swap": 12., "cf_inner:swap": 0., "own:swap": 12.}),
            _row(3, 1., True, **{"identity": .5, "error:real": .1, "error:swap": .1, "error:zero": .1,
                                "floor": 1., "readout:real": 5., "readout:swap": 5.})]
    s = action_check.summarize(rows)
    assert (s["windows"], s["trajectories"], s["moved:swap"], s["moved:zero"]) == (4, 3, 3, 4)
    assert s["identity"] == pytest.approx(.5) and s["error:real"] == pytest.approx(.25) and s["error:swap"] == pytest.approx(.35)
    assert s["gain:real"] == pytest.approx(.5) and s["gain:swap"] == pytest.approx(.3)
    # moved windows only: differences .1, 0, .3 -> mean 2/15; trajectory means .05 and .3 -> se = std/sqrt(2)
    assert s["delta:swap"] == pytest.approx(.4/3)
    assert s["delta_se:swap"] == pytest.approx(np.std([.05, .3], ddof=1)/math.sqrt(2))
    assert s["relative_delta:swap"] == pytest.approx((.4/3)/.3) and s["worse_share:swap"] == pytest.approx(2/3)
    assert s["relative_shift:swap"] == pytest.approx(.2/.5)
    assert s["floor_mean"] == pytest.approx(1.5) and s["floor_rms"] == pytest.approx(math.sqrt(10/4))
    assert s["readout_mean:real"] == pytest.approx(3.) and s["readout_rms:real"] == pytest.approx(math.sqrt(50/4))
    assert s["motion_mean"] == pytest.approx(7.5)
    assert s["cf_true_mean:swap"] == pytest.approx(19/3) and s["cf_true_rms:swap"] == pytest.approx(math.sqrt(169/3))
    assert s["response_gain:swap"] == pytest.approx(17/169) and s["response_explained:swap"] == pytest.approx(1-148/169)
    assert s["response_amplitude:swap"] == pytest.approx(5/19)
    assert s["response_cos:swap"] == pytest.approx((1.+1.)/2) and s["response_cos_windows:swap"] == 2
    assert s["own_mean:swap"] == pytest.approx(5.) and s["delta:zero"] == pytest.approx(.025)
    assert action_check.summarize([]) == {}
    only_features = action_check.summarize([dict(r, values={k: r["values"][k] for k in action_check.FEATURE_KEYS}) for r in rows])
    assert "readout_rms:real" not in only_features and "response_gain:swap" not in only_features
    assert only_features["delta:swap"] == s["delta:swap"]
    groups = action_check.report_groups(rows)
    assert groups["by_duration"]["1"] == s and groups["by_duration"]["8"] == {} and groups["overall"] == s
    assert groups["verdict_by_duration"]["8"]["action_use"] == "undetermined"


def test_verdict_thresholds():
    base = {"moved:swap": 5, "floor_rms": 1., "cf_true_rms:swap": 4., "relative_shift:swap": .5}
    label = lambda **k: action_check.verdict(dict(base, **k))
    assert label(**{"response_gain:swap": .099})["action_use"] == "blind"
    assert label(**{"response_gain:swap": .1})["action_use"] == "weak"
    assert label(**{"response_gain:swap": .499})["action_use"] == "weak"
    assert label(**{"response_gain:swap": .5})["action_use"] == "responsive"
    assert label(**{"response_gain:swap": -2.})["action_use"] == "blind"
    assert label(**{"response_gain:swap": .9})["basis"] == "response_gain:swap"
    # probe too coarse for the action effect (floor > 0.5 x effect): fall back to how far the prediction moves
    coarse = label(**{"response_gain:swap": .9, "floor_rms": 2.01})
    assert (coarse["action_use"], coarse["basis"]) == ("undetermined", "relative_shift:swap")
    assert label(**{"response_gain:swap": .9, "floor_rms": 2.01, "relative_shift:swap": .049})["action_use"] == "blind"
    no_probe = action_check.verdict({"moved:swap": 5, "relative_shift:swap": .049})
    assert (no_probe["action_use"], no_probe["basis"]) == ("blind", "relative_shift:swap")
    assert action_check.verdict({"moved:swap": 5, "relative_shift:swap": .05})["action_use"] == "undetermined"
    assert action_check.verdict({"moved:swap": 0})["action_use"] == "undetermined" and action_check.verdict({})["basis"] is None
    assert (action_check.BLIND_GAIN, action_check.WEAK_GAIN, action_check.BLIND_SHIFT, action_check.PROBE_USABLE) == (.1, .5, .05, .5)


# ---------------------------------------------------------------- probe_actions hook (simulation only, no cache)

def _vdp_rk4(q, actions):
    """Van der Pol with mu = 0.5, RK4 with 128 substeps per 0.25 s cycle, written out (independent of systems.py)."""
    q = np.array(q, dtype=np.float64); h = .25/128
    f = lambda s, u: np.array([s[1]+u[0], .5*(1-s[0]*s[0])*s[1]-s[0]+u[1]])
    for u in actions:
        for _ in range(128):
            k1 = f(q, u); k2 = f(q+h*k1/2, u); k3 = f(q+h*k2/2, u); k4 = f(q+h*k3, u)
            q = q+h*(k1+2*k2+2*k3+k4)/6
    return q


@pytest.mark.parametrize("scene", ["van_der_pol", "double_well", "advection_diffusion", "van_der_pol~gain=2", "pendulum"])
def test_counterfactual_end_window_values_equal_the_donor_path(scene, active):
    """window_values = the donor's commanded ticks reproduces the donor path; the default path is untouched."""
    probe_actions = _tool("probe_actions")
    active(datasets.parse(f"{scene}:40"))
    system = systems.get()
    for tid, donor, start, t in ((36, 37, 5, 4), (38, 39, 20, 8), (37, 38, 0, 1)):
        ticks = systems.command_ticks(systems.commanded_controls(donor))[start:start+t]
        a = probe_actions.counterfactual_end(system, simulation, tid, donor, start, t)
        b = probe_actions.counterfactual_end(system, simulation, tid, None, start, t, window_values=ticks)
        np.testing.assert_allclose(b[0], a[0], atol=0); np.testing.assert_allclose(b[1], a[1], atol=1e-12, rtol=0)
        assert np.array_equal(b[2], a[2])
        own = systems.command_ticks(systems.commanded_controls(tid))[start:start+t]
        replay = probe_actions.counterfactual_end(system, simulation, tid, None, start, t, window_values=own)
        np.testing.assert_allclose(replay[1], replay[0], atol=1e-9, rtol=0)
    with pytest.raises(ValueError):
        probe_actions.counterfactual_end(system, simulation, 36, 37, 5, 4, window_values=np.zeros((4, 2)))
    with pytest.raises(ValueError):
        probe_actions.counterfactual_end(system, simulation, 36, None, 5, 4)
    with pytest.raises(ValueError):
        probe_actions.window_controls(36, 5, 4, np.zeros((3, 2)))
    with pytest.raises(ValueError):
        probe_actions.window_controls(36, 30, 4, np.zeros((4, 2)))


def test_window_controls_replace_only_the_window(active):
    probe_actions = _tool("probe_actions")
    active(VDP)
    own = systems.command_ticks(systems.commanded_controls(36))
    values = np.full((4, 2), .25)
    c = probe_actions.window_controls(36, 5, 4, values)
    u = systems.command_ticks(c)
    np.testing.assert_array_equal(u[5:9], values)
    np.testing.assert_array_equal(np.delete(u, slice(5, 9), 0), np.delete(own, slice(5, 9), 0))


def test_window_truth_against_an_independent_integrator(active):
    """The three end states of a window: frames() for real, RK4 written out here for swap and zero."""
    tool = _tool("action_check")
    active(VDP)
    system = systems.get()
    for tid, donor, start, t in ((36, 37, 5, 4), (39, 36, 20, 8), (37, 38, 0, 1)):
        states, _ = system.frames(tid)
        own = systems.command_ticks(systems.commanded_controls(tid))[start:start+t]
        other = systems.command_ticks(systems.commanded_controls(donor))[start:start+t]
        w = tool.window_truth(system, simulation, tid, donor, start, t, states, {})
        np.testing.assert_array_equal(w["actions"]["real"], own); np.testing.assert_array_equal(w["actions"]["swap"], other)
        assert not np.any(w["actions"]["zero"]) and np.shape(w["actions"]["zero"]) == (t, 2)
        np.testing.assert_allclose(w["y_start"], states[start]*27., atol=0)
        np.testing.assert_allclose(w["y"]["real"], states[start+t]*27., atol=0)
        np.testing.assert_allclose(w["y"]["real"], _vdp_rk4(states[start], own)*27., atol=1e-7)
        np.testing.assert_allclose(w["y"]["swap"], _vdp_rk4(states[start], other)*27., atol=1e-7)
        np.testing.assert_allclose(w["y"]["zero"], _vdp_rk4(states[start], np.zeros((t, 2)))*27., atol=1e-7)
        assert np.linalg.norm(np.subtract(w["y"]["swap"], w["y"]["real"])) > 1e-3 or np.array_equal(own, other)
    wrong = states.copy(); wrong[9] += 1e-3
    with pytest.raises(SystemExit, match="differs from the trajectory's own state"):
        tool.window_truth(system, simulation, 37, 38, 5, 4, wrong, {})


@pytest.mark.parametrize("scene,scale", [("double_well", 48.), ("advection_diffusion", 1.)])
def test_window_truth_other_scenes(scene, scale, active):
    tool = _tool("action_check")
    active(datasets.parse(f"{scene}:40"))
    system = systems.get()
    states, _ = system.frames(36)
    with tool._memo(system):
        w = tool.window_truth(system, simulation, 36, 37, 10, 4, states, {})
        again = tool.window_truth(system, simulation, 36, 37, 10, 4, states, {})
    assert "reference_trajectory" not in vars(system) and "fields" not in vars(system)       # the memo is removed again
    assert w == again == tool.window_truth(system, simulation, 36, 37, 10, 4, states, {})
    np.testing.assert_allclose(w["y"]["real"], states[14]*scale, atol=0)
    assert np.shape(w["y"]["zero"]) == np.shape(w["y"]["real"]) == (states.shape[1],)
    assert np.linalg.norm(np.subtract(w["y"]["zero"], w["y"]["real"])) > 1e-6


# ---------------------------------------------------------------- reading windows

def test_load_window_validation_equals_the_training_reader(vdp_cache, real, env):
    key = (33, 10, 4.)
    w = action_check.load_window(vdp_cache, "validation", key, "cpu")
    ref = data.load_windows(vdp_cache, [data.WindowQuery(*key)], split="validation", device="cpu")[0]
    assert torch.equal(w.inputs.raw_z, ref.inputs.raw_z) and torch.equal(w.target.raw_z, ref.target.raw_z)
    assert torch.equal(w.inputs.controls.u_values, ref.inputs.controls.u_values) and w.inputs.split == "validation"
    raw = np.load(vdp_cache/"0033"/"raw_z.npy")
    assert np.array_equal(w.inputs.raw_z[0].numpy(), raw[10].astype(np.float32))
    assert np.array_equal(w.target.raw_z[0].numpy(), raw[14].astype(np.float32))
    t = action_check.load_window(vdp_cache, "test", (36, 5, 2.), "cpu")
    ref = evaluation.load_test_window(vdp_cache, evaluation.EvaluationQuery(36, 5, 2., 16, "point"), "cpu")
    assert torch.equal(t.inputs.raw_z, ref.inputs.raw_z) and torch.equal(t.target.raw_z, ref.target.raw_z)
    for split, bad in (("validation", (36, 10, 4.)), ("validation", (31, 10, 4.)), ("test", (33, 10, 4.)),
                       ("validation", (33, 10, 3.)), ("train", (3, 10, 4.))):
        with pytest.raises(ValueError):
            action_check.load_window(vdp_cache, split, bad, "cpu")


# ---------------------------------------------------------------- the tool

def _manifest_ticks(root, tid):
    c = json.loads((root/f"{tid:04d}"/"manifest.json").read_text())["controls"]
    u = np.zeros((32, 2))
    for a, b, v in zip(c["starts_ticks"], c["ends_ticks"], c["values"]):
        u[a:b] = v
    return u


def test_truth_tool(vdp_cache, vdp_truth, real, env, tmp_path, monkeypatch):
    tool = _tool("action_check")
    for split, ids, donors in (("test", TEST_IDS, (37, 38, 39, 36)), ("validation", VAL_IDS, (33, 34, 35, 32))):
        t = json.loads(vdp_truth[split].read_text())
        assert (t["kind"], t["dataset"], t["split"], t["units"], t["limit"]) == ("action_check_truth", VDP.tag, split, "px", None)
        assert [(w["trajectory_id"], w["start_tick"], w["duration_cycles"]) for w in t["windows"]] == \
            [(i, s, d) for i in ids for s in STARTS for d in (1., 2., 4., 8.)]
        assert all(w["donor_id"] == dict(zip(ids, donors))[w["trajectory_id"]] for w in t["windows"])
        report = json.loads((vdp_cache/"report.json").read_text())
        shas = {r["trajectory_id"]: r["manifest_sha256"] for r in report["records"]}
        for w in t["windows"][::7]:
            tid, donor, s, d = w["trajectory_id"], w["donor_id"], w["start_tick"], int(w["duration_cycles"])
            assert (w["manifest_sha256"], w["donor_manifest_sha256"]) == (shas[tid], shas[donor])
            np.testing.assert_array_equal(w["actions"]["real"], _manifest_ticks(vdp_cache, tid)[s:s+d])
            np.testing.assert_array_equal(w["actions"]["swap"], _manifest_ticks(vdp_cache, donor)[s:s+d])
            states, _ = systems.get().frames(tid)
            np.testing.assert_allclose(w["y"]["real"], states[s+d]*27., atol=0)
            np.testing.assert_allclose(w["y"]["swap"], _vdp_rk4(states[s], w["actions"]["swap"])*27., atol=1e-7)
            np.testing.assert_allclose(w["y"]["zero"], _vdp_rk4(states[s], np.zeros((d, 2)))*27., atol=1e-7)
            assert tool.identical(w) == dict(swap=w["actions"]["swap"] == w["actions"]["real"],
                                             zero=not np.any(w["actions"]["real"]))
        quiet = [w for w in t["windows"] if not np.any(w["actions"]["real"])]
        assert quiet and all(np.allclose(w["y"]["zero"], w["y"]["real"], atol=1e-9) and tool.identical(w)["zero"] for w in quiet)
        assert any(tool.identical(w)["zero"] is False for w in t["windows"])
    monkeypatch.setattr(os, "environ", dict(os.environ))
    args = ["truth", "--system", "van_der_pol", "--trajectories", "40", "--features", str(vdp_cache), "--split", "test"]
    with pytest.raises(SystemExit, match="exists"):
        tool.main([*args, "--output", str(vdp_truth["test"])])
    tool.main([*args, "--limit", "2", "--output", str(tmp_path/"two.json")])
    two = json.loads((tmp_path/"two.json").read_text())
    assert two["limit"] == 2 and {w["trajectory_id"] for w in two["windows"]} == {36, 37}
    assert {(w["trajectory_id"], w["donor_id"]) for w in two["windows"]} == {(36, 37), (37, 36)}       # donor inside the subset
    full = {(w["trajectory_id"], w["start_tick"], w["duration_cycles"]): w for w in json.loads(vdp_truth["test"].read_text())["windows"]}
    assert all(w == full[(36, w["start_tick"], w["duration_cycles"])] for w in two["windows"] if w["trajectory_id"] == 36)


def test_truth_tool_refuses_wrong_data(vdp_cache, real, env, active, tmp_path, monkeypatch):
    tool = _tool("action_check")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    with pytest.raises(ValueError, match="feature root"):                # the cache of another system
        tool.main(["truth", "--system", "double_well", "--trajectories", "40", "--features", str(vdp_cache), "--split", "test",
                   "--output", str(tmp_path/"a.json")])
    with pytest.raises(SystemExit, match="base scene"):
        tool.main(["truth", "--system", "van_der_pol", "--variant", "horizon=64", "--trajectories", "40",
                   "--features", str(vdp_cache), "--split", "test", "--output", str(tmp_path/"b.json")])
    assert not (tmp_path/"a.json").exists() and not (tmp_path/"b.json").exists()
    # a frame hash that differs from the manifest is caught (state and feature must be the same frame)
    active(VDP)                                                          # the refused calls above switched the dataset
    system = systems.get()
    _, m, _ = cache._read_complete_cache(vdp_cache/"0036")
    tool._checked_states(system, 36, m)
    bad = json.loads(json.dumps(m)); bad["frames"][7]["image_sha256"] = "0"*64
    with pytest.raises(SystemExit, match="image hash"):
        tool._checked_states(system, 36, bad)
    with pytest.raises(SystemExit, match="image hash"):
        tool._checked_states(system, 37, m)


def test_train_subset(active):
    tool = _tool("action_check")
    active(VDP)                                                     # train = 0..31
    assert tool.train_subset(4) == [0, 8, 16, 24]
    assert tool.train_subset(5) == [0, 6, 12, 19, 25]
    assert tool.train_subset(32) == tool.train_subset(400) == list(range(32))
    for bad in (1, 0, -3, 2.5, True):
        with pytest.raises(ValueError):
            tool.train_subset(bad)
    big = datasets.parse("double_well:2000")                        # train = 0..1599
    ids = tool.train_subset(400, big)
    assert ids == list(range(0, 1600, 4)) and tool.train_subset(100, big) == list(range(0, 1600, 16))
    assert set(tool.train_subset(100, big)) <= set(ids)             # the baseline's probe trajectories are library trajectories


def test_probe_tool(vdp_cache, real, env, active, tmp_path, monkeypatch, capsys):
    """The train-split probe: fitted on evenly spaced train trajectories, equal to a probe fitted by hand on the same
    frames, labelled train, and accepted by `run` for both splits (test_run_tool)."""
    tool = _tool("action_check")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    args = ["probe", "--system", "van_der_pol", "--trajectories", "40", "--features", str(vdp_cache), "--kind", "mean", "--device", "cpu"]
    assert tool.main([*args, "--probe-trajectories", "10", "--output", str(tmp_path/"p"/"probe")]) == 0
    assert "train-split probe (mean) on 10 trajectories" in capsys.readouterr().out
    active(VDP)
    ids = [0, 3, 6, 9, 12, 16, 19, 22, 25, 28]
    probe, meta = state_readout.load(tmp_path/"p"/"probe", dataset_tag=VDP.tag, system="van_der_pol")
    assert (meta["split"], meta["trajectories"], meta["quantity"], meta["units"], meta["dataset"]) == ("train", ids, "position", "px", VDP.tag)
    assert meta["scientific_conclusions_verified"] is False and len(meta["cache_identity"]["encode_report_sha256"]) == 64
    by_hand = _val_probe(vdp_cache, tmp_path/"hand", ids, "train")
    assert torch.equal(probe.weight, by_hand.weight) and np.array_equal(probe.mean_y, by_hand.mean_y)
    with pytest.raises(SystemExit, match="exists"):
        tool.main([*args, "--probe-trajectories", "10", "--output", str(tmp_path/"p"/"probe")])
    with pytest.raises(SystemExit, match="base scene"):
        tool.main(["probe", "--system", "van_der_pol", "--variant", "horizon=64", "--trajectories", "40", "--features", str(vdp_cache),
                   "--output", str(tmp_path/"long"), "--device", "cpu"])
    with pytest.raises(SystemExit):
        tool.main([*args, "--probe-trajectories", "1", "--output", str(tmp_path/"one")])
    with pytest.raises(SystemExit, match="probe fit on 6 train trajectories failed"):      # ids mod 5 leave folds empty
        tool.main([*args, "--probe-trajectories", "6", "--output", str(tmp_path/"one")])
    # a non-train trajectory is refused before anything is read from it
    from po_jepa.runtime import data as data_module
    active(VDP)
    approved = data_module.approved_cache_metadata(vdp_cache, splits=("train", "validation"))
    with pytest.raises(SystemExit, match="not a real train cache"):
        tool.train_trajectory(vdp_cache, approved, systems.get(), 33)
    assert not (tmp_path/"long").exists() and not (tmp_path/"one").exists()


def _job(root, condition="po_jepa_full"):
    job = root/"job"/"run"/"job"; job.mkdir(parents=True)
    (job/"job.json").write_text(json.dumps(dict(seed=1703, updates=10000, dataset=VDP.tag, condition=condition)))
    return root/"job"


def _loader(model, loss):
    return lambda condition, training_run, device: (model, loss, dict(step=7, checkpoint_sha256="ab"*32), dict(fake=True))


def _val_probe(vdp_cache, folder, ids, split):
    """A real state_readout probe (kind mean) fitted on the given trajectories of the cache."""
    x, y, groups = [], [], []
    for tid in ids:
        z = torch.from_numpy(np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32))
        states, _ = systems.get().frames(tid)
        x.append(state_readout.features(z, "mean")); y.append(states*27.); groups += [tid]*33
    probe, _ = state_readout.fit(torch.cat(x), np.concatenate(y), np.array(groups), "mean")
    state_readout.save(probe, folder, dict(dataset=VDP.tag, system="van_der_pol", variant="", split=split, trajectories=list(ids),
                                           quantity="position", units="px"))
    return probe


def test_run_tool(vdp_cache, vdp_truth, real, env, tmp_path, monkeypatch):
    tool = _tool("action_check")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    model = ReadsActions(.5)
    model.weight.grad = torch.tensor([.1, .2])
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(model, loss))
    job = _job(tmp_path)
    probe = _val_probe(vdp_cache, tmp_path/"probe-train", (0, 6, 12, 18, 24, 30), "train")
    args = ["run", "--job", str(job), "--features", str(vdp_cache), "--device", "cpu"]
    for split in ("test", "validation"):
        out = tmp_path/f"{split}.json"
        tool.main([*args, "--split", split, "--truth", str(vdp_truth[split]), "--probe", str(tmp_path/"probe-train"), "--output", str(out)])
        r = json.loads(out.read_text())
        truth = json.loads(vdp_truth[split].read_text())
        assert (r["kind"], r["dataset"], r["split"], r["condition"], r["units"]) == ("action_check", VDP.tag, split, "po_jepa_full", "px")
        assert r["best"] == dict(step=7, checkpoint_sha256="ab"*32) and r["probe"]["split"] == "train" and r["probe"]["kind"] == "mean"
        assert len(r["rows"]) == 80 and r["overall"]["windows"] == 80 and r["by_duration"]["4"]["windows"] == 20
        assert r["thresholds"]["blind_gain"] == .1 and r["scientific_conclusions_verified"] is False
        assert r["overall"] == action_check.summarize(r["rows"]) and r["verdict"] == action_check.verdict(r["overall"])
        for row, w in list(zip(r["rows"], truth["windows"]))[::9]:
            tid, s, t = row["trajectory_id"], row["start_tick"], int(row["duration_cycles"])
            raw = np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)
            def predict(actions):
                integral = np.asarray(actions, dtype=np.float32).astype(np.float64).sum(0)
                p = raw[s].astype(np.float64); p[:, 0] += .01*t; p[:, 2] += .5*integral[0]; p[:, 3] += .5*integral[1]
                return p.astype(np.float32)
            preds = {m: predict(w["actions"][m]) for m in action_check.MODES}
            v = row["values"]
            assert v["identity"] == pytest.approx(_d(raw[s], raw[s+t]), rel=1e-5)
            for m in action_check.MODES:
                assert v[f"error:{m}"] == pytest.approx(_d(preds[m], raw[s+t]), rel=2e-5)
            assert v["shift:zero"] == pytest.approx(_d(preds["zero"], preds["real"]), rel=5e-4, abs=1e-9)   # difference of two float32 LN outputs
            read = {m: probe(torch.from_numpy(preds[m])[None])[0] for m in action_check.MODES}
            assert v["readout:swap"] == pytest.approx(np.linalg.norm(read["swap"]-np.asarray(w["y"]["real"])), rel=1e-4)
            assert v["own:zero"] == pytest.approx(np.linalg.norm(read["zero"]-np.asarray(w["y"]["zero"])), rel=1e-4)
            assert v["cf_true:swap"] == pytest.approx(np.linalg.norm(np.subtract(w["y"]["swap"], w["y"]["real"])), rel=1e-9, abs=1e-12)
            assert v["floor"] == pytest.approx(np.linalg.norm(probe(torch.from_numpy(raw[s+t])[None])[0]-np.asarray(w["y"]["real"])), rel=1e-4)
            assert row["identical"] == tool.identical(w)
    assert model.training and torch.equal(model.weight.grad, torch.tensor([.1, .2]))       # modes and gradients untouched
    with pytest.raises(SystemExit, match="exists"):
        tool.main([*args, "--split", "test", "--truth", str(vdp_truth["test"]), "--output", str(tmp_path/"test.json")])


def test_run_tool_blind_model_and_stored_evaluation(vdp_cache, vdp_truth, real, env, tmp_path, monkeypatch):
    """A predictor that ignores the actions gets exactly zero differences and the verdict blind, with or without a probe;
    the job's stored test evaluation is compared window by window."""
    tool = _tool("action_check")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(0.), loss))
    job = _job(tmp_path, "matched_transformer")
    _val_probe(vdp_cache, tmp_path/"probe-val", VAL_IDS, "validation")
    rows = job/"run"/"job"/"evaluation"/"matched_transformer"/"rows"; rows.mkdir(parents=True)
    raw = np.load(vdp_cache/"0036"/"raw_z.npy").astype(np.float32)
    blind = raw[5].astype(np.float64); blind[:, 0] += .02
    stored = _d(blind.astype(np.float32), raw[7])
    for i, (grid, value, delta) in enumerate(((16, stored+.25, .125), (12, 9., 9.))):
        (rows/f"{i}.json").write_text(json.dumps(dict(status="ok", query=dict(trajectory_id=36, start_tick=5, duration_cycles=2.,
                                                                                grid_size=grid, kind="point"),
                                                      values=dict(future_jepa_distance=value, delta_act=delta))))
    args = ["run", "--job", str(job), "--features", str(vdp_cache), "--device", "cpu", "--split", "test", "--truth", str(vdp_truth["test"])]
    tool.main([*args, "--probe", str(tmp_path/"probe-val"), "--output", str(tmp_path/"with.json")])
    tool.main([*args, "--output", str(tmp_path/"without.json")])
    with_probe, without = (json.loads((tmp_path/f"{n}.json").read_text()) for n in ("with", "without"))
    for r in (with_probe, without):
        assert r["verdict"]["action_use"] == "blind"
        assert all(row["values"]["shift:swap"] == 0. and row["values"]["error:swap"] == row["values"]["error:real"] for row in r["rows"])
        assert r["overall"]["delta:swap"] == 0. and r["overall"]["delta:zero"] == 0. and r["overall"]["relative_shift:swap"] == 0.
        assert r["evaluation_check"]["windows"] == 1
        assert r["evaluation_check"]["max_abs_future_difference"] == pytest.approx(.25, rel=1e-4)
        assert r["evaluation_check"]["max_abs_delta_act_difference"] == pytest.approx(.125, rel=1e-6)
    assert with_probe["verdict"]["basis"] in ("response_gain:swap", "relative_shift:swap") and with_probe["overall"]["response_gain:swap"] == 0.
    assert without["probe"] is None and "readout_rms:real" not in without["overall"] and without["verdict"]["basis"] == "relative_shift:swap"
    assert all(v["action_use"] == "blind" for v in without["verdict_by_duration"].values())


def test_run_tool_refusals(vdp_cache, vdp_truth, real, env, tmp_path, monkeypatch):
    tool = _tool("action_check")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(.5), loss))
    job = _job(tmp_path)
    _val_probe(vdp_cache, tmp_path/"probe-val", VAL_IDS, "validation")
    _val_probe(vdp_cache, tmp_path/"probe-test", TEST_IDS[:2], "train")          # mislabelled: really test trajectories
    args = ["run", "--job", str(job), "--features", str(vdp_cache), "--device", "cpu", "--output", str(tmp_path/"x.json")]
    val, test = ["--split", "validation", "--truth", str(vdp_truth["validation"])], ["--split", "test", "--truth", str(vdp_truth["test"])]
    with pytest.raises(SystemExit, match="fitted on"):                    # a validation probe on validation windows
        tool.main([*args, *val, "--probe", str(tmp_path/"probe-val")])
    with pytest.raises(SystemExit, match="fitted on"):                    # trajectories overlap whatever the label says
        tool.main([*args, *test, "--probe", str(tmp_path/"probe-test")])
    with pytest.raises(SystemExit, match="not the validation action-check truth"):
        tool.main([*args, "--split", "validation", "--truth", str(vdp_truth["test"])])
    with pytest.raises(SystemExit, match="windows differ"):
        tool.main([*args, *test, "--limit", "2"])
    t = json.loads(vdp_truth["test"].read_text())
    changed = json.loads(json.dumps(t)); changed["windows"][3]["actions"]["real"][0][0] += .01
    (tmp_path/"changed.json").write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="differ from the commanded actions"):
        tool.main([*args, "--split", "test", "--truth", str(tmp_path/"changed.json")])
    other = json.loads(json.dumps(t)); other["windows"][0]["manifest_sha256"] = "0"*64
    (tmp_path/"other.json").write_text(json.dumps(other))
    with pytest.raises(SystemExit, match="manifest or donor"):
        tool.main([*args, "--split", "test", "--truth", str(tmp_path/"other.json")])
    donor = json.loads(json.dumps(t)); donor["windows"][0]["donor_id"] = 38
    (tmp_path/"donor.json").write_text(json.dumps(donor))
    with pytest.raises(SystemExit, match="donor"):
        tool.main([*args, "--split", "test", "--truth", str(tmp_path/"donor.json")])
    stale = json.loads(json.dumps(t)); stale["cache_identity"]["encode_report_sha256"] = "0"*64
    (tmp_path/"stale.json").write_text(json.dumps(stale))
    with pytest.raises(SystemExit, match="not the cache"):
        tool.main([*args, "--split", "test", "--truth", str(tmp_path/"stale.json")])
    assert not (tmp_path/"x.json").exists()

    class Bumper(ReadsActions):
        def forward(self, raw, controls, duration, grid):
            self.count += 1
            return super().forward(raw, controls, duration, grid)
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(Bumper(.5), loss))
    with pytest.raises(RuntimeError, match="changed parameters"):
        tool.main([*args, *test])
    assert not (tmp_path/"x.json").exists()


# ---------------------------------------------------------------- the GPU task sheet

def test_gpu_task_sheet_commands(tmp_path):
    """GPU_TASKS.md section 8n: the shell block really writes 57 commands in four sections, every command parses with
    its tool, and every truth / probe / fit a later section reads is written by section A1."""
    text = (ROOT.parent/"GPU_TASKS.md").read_text(encoding="utf-8")
    section = text[text.index("## 8n. G20"):text.index("## 9. What to send back")]
    blocks = [b.split("```")[0] for b in section.split("```bash\n")[1:]]
    setup = "\n".join(l for l in blocks[0].splitlines() if l.startswith(("R=", "SCENES=")))
    body = "\n".join(l for l in blocks[2].splitlines() if not l.startswith(("grep -c", "python tools/run_jobs.py")))
    assert "grep -c '^python' jobs-action-check.txt      # must print 57" in blocks[2]
    r = subprocess.run(["bash", "-ec", setup+"\n"+body], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    sys.path.insert(0, str(ROOT/"tools"))
    import run_jobs
    sections = run_jobs.parse_sections(tmp_path/"jobs-action-check.txt")
    assert [(s["name"], len(s["commands"])) for s in sections] == [("A1", 9), ("A2", 4), ("A3", 26), ("A4", 18)]
    tools = dict(action_check=_tool("action_check"), state_baseline=_tool("state_baseline"))
    parsed = []
    for s in sections:
        for command in s["commands"]:
            words = command.split()
            assert words[0] == "python" and words[1].startswith("tools/")
            parsed.append((s["name"], tools[words[1][6:-3]]._parse(words[2:])))
    outputs = [str(a.output) for _, a in parsed]
    assert len(set(outputs)) == 57
    made = {str(a.output) for name, a in parsed if name == "A1"}
    made |= {str(a.output/"probe") for name, a in parsed if name == "A1" and a.command == "fit"}
    for name, a in parsed:
        if name == "A1":
            continue
        for needed in (getattr(a, "truth", None), getattr(a, "probe", None), getattr(a, "model", None)):
            assert needed is None or str(needed) in made, (name, needed)
        assert a.split in str(a.truth) and a.split in str(a.output) and str(a.features).endswith("-2000")
        scene = str(a.features).rsplit("/", 1)[1][:-5]
        assert f"/{scene}" in str(a.truth) and (a.command == "evaluate" or (f"/{scene}/" in str(a.job) and a.cross_version))
    runs = [a for _, a in parsed if a.command == "run"]
    assert len(runs) == 44 and all(a.probe is not None for a in runs)
    assert sum(a.ac_checkpoint is not None for a in runs) == 6 == sum(str(a.job).endswith("/vjepa2_ac") for a in runs)
    # the trial of step 1 uses a limit the test split accepts
    assert blocks[1].count("--limit 10") == 2

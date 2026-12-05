"""ACT: privileged-state reference predictor and true-end-state lookup reference (runtime/state_baseline.py,
tools/state_baseline.py).

Expected numbers are recomputed with numpy from the saved arrays (the MLP written out by hand, brute-force nearest
neighbour, LN distance from the cached features), not with the helpers under test.
"""

import hashlib
import json
import math
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from po_jepa import datasets, systems
from po_jepa.runtime import action_check, comparison, state_baseline, state_readout
from test_act_action_check import VAL_IDS, TEST_IDS, VDP, _d, _tool, env, stub_probe, vdp_cache, vdp_truth  # noqa: F401
from test_s25c_long_horizon import active, real  # noqa: F401

PX = 27.                     # van_der_pol: pixels per state unit (state_readout.target)


def _mlp(arrays, state, action):
    """One step of the saved dynamics, written out: y + delta_std * W3 tanh(W2 tanh(W1 x + b1) + b2) + b3."""
    x = np.concatenate(((state-arrays["state_mean"])/arrays["state_std"], np.asarray(action, dtype=np.float64)/.5))
    h = np.tanh(arrays["net.0.weight"]@x+arrays["net.0.bias"])
    h = np.tanh(arrays["net.2.weight"]@h+arrays["net.2.bias"])
    return state+(arrays["net.4.weight"]@h+arrays["net.4.bias"])*arrays["delta_std"]


def _roll(arrays, state, actions):
    state = np.asarray(state, dtype=np.float64)
    for a in actions:
        state = _mlp(arrays, state, a)
    return state


def _nearest(states, y):
    d = np.sqrt(((states-np.asarray(y, dtype=np.float64))**2).sum(1))
    return int(d.argmin()), float(d.min())


def _arrays(model):
    return {k: v.detach().numpy() for k, v in model.state_dict().items()}


def _toy_dynamics(seed=5):
    model = state_baseline.Dynamics(2)
    state_baseline._initialise(model, seed)
    with torch.no_grad():
        model.state_mean.copy_(torch.tensor([3., -2.])); model.state_std.copy_(torch.tensor([20., 40.]))
        model.delta_std.copy_(torch.tensor([1.5, 4.]))
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


# ---------------------------------------------------------------- scope and subsets

def test_supported_scenes():
    assert state_baseline.SUPPORTED == ("double_well", "van_der_pol")
    for name in ("advection_diffusion", "spring_chain", "wave", "double_pendulum", ""):
        with pytest.raises(ValueError, match="supports"):
            state_baseline.require_supported(name)
    state_baseline.require_supported("double_well"); state_baseline.require_supported("van_der_pol")


# ---------------------------------------------------------------- dynamics

def test_dynamics_size_and_step_formula():
    model = _toy_dynamics()
    # (2+2)*64+64 + 64*64+64 + 64*2+2 = 320 + 4160 + 130
    assert model.parameter_count() == 4610 == sum(p.numel() for p in model.parameters())
    assert state_baseline.Dynamics(2, hidden=8).parameter_count() == (4*8+8)+(8*8+8)+(8*2+2)
    assert all(p.dtype == torch.float64 for p in model.parameters())
    arrays = _arrays(model)
    y = np.array([[7., -30.], [-12., 55.]]); a = np.array([[.3, -.5], [0., .25]])
    out = model.step(torch.from_numpy(y), torch.from_numpy(a)).numpy()
    for i in range(2):
        np.testing.assert_allclose(out[i], _mlp(arrays, y[i], a[i]), rtol=1e-12, atol=1e-12)
    assert np.abs(out-y).max() > 1e-3                               # the step is not the identity
    actions = np.array([[[.1, .2], [-.3, 0.], [.5, -.5]], [[0., 0.], [.2, .2], [-.1, .4]]])
    rolled = model.roll(torch.from_numpy(y), torch.from_numpy(actions)).numpy()
    for i in range(2):
        np.testing.assert_allclose(rolled[i], _roll(arrays, y[i], actions[i]), rtol=1e-12, atol=1e-12)
    # the order of the actions matters (a roll is not a function of their sum)
    assert np.abs(rolled[0]-_roll(arrays, y[0], actions[0][::-1])).max() > 1e-6
    # zero-length action list: the state itself
    assert torch.equal(model.roll(torch.from_numpy(y), torch.zeros(2, 0, 2, dtype=torch.float64)), torch.from_numpy(y))


def test_initialise_is_deterministic_and_private():
    torch.manual_seed(99); before = torch.get_rng_state()
    a, b, c = (state_baseline.Dynamics(2) for _ in range(3))
    assert torch.equal(torch.get_rng_state(), before)               # Codex ACT1 P3: constructing draws nothing either
    state_baseline._initialise(a, 1703); state_baseline._initialise(b, 1703); state_baseline._initialise(c, 1704)
    assert torch.equal(torch.get_rng_state(), before)               # the global generator is not consumed
    for (_, p), (_, q), (_, r) in zip(a.named_parameters(), b.named_parameters(), c.named_parameters()):
        assert torch.equal(p, q) and not torch.equal(p, r)
    top = lambda layer: float(layer.weight.detach().abs().max())
    assert top(a.net[0]) <= 1/math.sqrt(4) and top(a.net[2]) <= 1/math.sqrt(64)
    assert top(a.net[2]) > .9/math.sqrt(64)                         # fills the range


def test_transitions_by_hand():
    states = np.arange(2*4*2, dtype=np.float64).reshape(2, 4, 2)    # 2 trajectories, 3 transitions each
    actions = -np.arange(2*3*2, dtype=np.float64).reshape(2, 3, 2)
    y, a, y_next = state_baseline.transitions(states, actions)
    assert y.shape == a.shape == y_next.shape == (6, 2)
    np.testing.assert_array_equal(y, [[0, 1], [2, 3], [4, 5], [8, 9], [10, 11], [12, 13]])
    np.testing.assert_array_equal(y_next, [[2, 3], [4, 5], [6, 7], [10, 11], [12, 13], [14, 15]])   # never across trajectories
    np.testing.assert_array_equal(a, actions.reshape(6, 2))
    for bad_states, bad_actions in ((states[:, :3], actions), (states[0], actions[0]), (states, actions[:1])):
        with pytest.raises(ValueError):
            state_baseline.transitions(bad_states, bad_actions)
    nan = states.copy(); nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        state_baseline.transitions(nan, actions)


def _linear_system(n=24, length=16, seed=0):
    """y' = A y + B a + c with known A, B, c: a system the MLP must learn to a small error."""
    rng = np.random.default_rng(seed)
    A = np.array([[.95, .2], [-.25, .9]]); B = np.array([[3., 0.], [1., 6.]]); c = np.array([.3, -.1])
    states = np.empty((n, length+1, 2)); actions = rng.uniform(-.5, .5, (n, length, 2))
    states[:, 0] = rng.normal(0, 20, (n, 2))
    for k in range(length):
        states[:, k+1] = states[:, k]@A.T+actions[:, k]@B.T+c
    return A, B, c, states, actions


def test_fit_dynamics_learns_a_known_system_and_uses_actions():
    A, B, c, states, actions = _linear_system()
    torch.manual_seed(3); before = torch.get_rng_state()
    model, record = state_baseline.fit_dynamics(states, actions, steps=1500)
    assert torch.equal(torch.get_rng_state(), before)               # a fit leaves the caller's random stream alone
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    y, a, y_next = state_baseline.transitions(states, actions)
    delta = y_next-y
    np.testing.assert_allclose(model.state_mean.numpy(), y.mean(0), rtol=1e-12)
    np.testing.assert_allclose(model.state_std.numpy(), y.std(0), rtol=1e-12)
    np.testing.assert_allclose(model.delta_std.numpy(), delta.std(0), rtol=1e-12)
    arrays = _arrays(model)
    predicted = np.stack([_mlp(arrays, y[i], a[i]) for i in range(len(y))])
    rmse = math.sqrt(((predicted-y_next)**2).sum(1).mean())
    change = math.sqrt((delta**2).sum(1).mean())
    assert record["one_step_rmse"] == pytest.approx(rmse, rel=1e-9) and record["one_step_change_rms"] == pytest.approx(change, rel=1e-12)
    assert rmse < .03*change and record["final_loss"] < 1e-3 < record["first_loss"]
    assert record["final_loss"] == pytest.approx((((predicted-y_next)/delta.std(0))**2).mean(), rel=1e-9)
    assert (record["samples"], record["trajectories"], record["state_dim"], record["action_dim"], record["parameters"],
            record["seed"], record["steps"], record["hidden"]) == (24*16, 24, 2, 2, 4610, 1703, 1500, 64)
    # a fresh trajectory (not in the fit), rolled 8 cycles: close to the truth, and the actions carry the difference
    rng = np.random.default_rng(7)
    y0 = rng.normal(0, 15, 2); u = rng.uniform(-.5, .5, (8, 2))
    truth = y0.copy(); still = y0.copy()
    for k in range(8):
        truth = A@truth+B@u[k]+c; still = A@still+c
    rolled = _roll(arrays, y0, u)
    effect = np.linalg.norm(truth-still)
    assert np.linalg.norm(rolled-truth) < .15*effect
    assert np.linalg.norm(_roll(arrays, y0, np.zeros((8, 2)))-still) < .15*effect
    # deterministic: the same call gives the same weights; another seed does not
    torch.manual_seed(12345)                                        # the global generator does not enter the result
    again, _ = state_baseline.fit_dynamics(states, actions, steps=1500)
    other, _ = state_baseline.fit_dynamics(states, actions, steps=1500, seed=1)
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), again.parameters()))
    assert not torch.equal(model.net[0].weight, other.net[0].weight)


def test_fit_dynamics_constant_coordinate_and_divergence():
    _, _, _, states, actions = _linear_system(n=6, length=5)
    states[..., 1] = 4.                                             # a coordinate that never changes: std 0 -> scale 1
    model, record = state_baseline.fit_dynamics(states, actions, steps=50)
    assert float(model.state_std[1]) == 1. and float(model.delta_std[1]) == 1. and math.isfinite(record["final_loss"])
    with pytest.raises(ValueError, match="diverged"):
        state_baseline.fit_dynamics(states, actions, steps=30, lr=1e200)


# ---------------------------------------------------------------- library

def test_library_and_nearest():
    states = np.arange(3*4*2, dtype=np.float64).reshape(3, 4, 2)
    library = state_baseline.build_library([4, 9, 2], states)
    np.testing.assert_array_equal(library.trajectory_ids, [4]*4+[9]*4+[2]*4)
    np.testing.assert_array_equal(library.ticks, [0, 1, 2, 3]*3)
    np.testing.assert_array_equal(library.states, states.reshape(12, 2))
    states[0, 0, 0] = 99.
    assert library.states[0, 0] == 0.                               # a copy, not a view
    rng = np.random.default_rng(0)
    library = state_baseline.Library(np.repeat(np.arange(5), 20), np.tile(np.arange(20), 5), rng.normal(0, 10, (100, 2)))
    for y in rng.normal(0, 12, (30, 2)):
        assert library.nearest(y) == pytest.approx(_nearest(library.states, y), rel=1e-12)
    assert library.nearest(library.states[37]) == (37, 0.)
    tie = state_baseline.Library(np.zeros(3, dtype=np.int64), np.arange(3), np.array([[1., 0.], [-1., 0.], [0., 1.]]))
    assert tie.nearest(np.zeros(2)) == (0, 1.)                      # first one on ties
    for bad in (np.zeros(3), np.array([np.nan, 0.]), np.zeros((1, 2))):
        with pytest.raises(ValueError):
            library.nearest(bad)
    ids, ticks, s = library.trajectory_ids, library.ticks, library.states
    for args in ((ids.astype(np.int32), ticks, s), (ids, ticks[:-1], s), (ids, ticks, s.astype(np.float32)),
                 (ids, ticks, s[:, 0]), (ids[:0], ticks[:0], s[:0])):
        with pytest.raises(ValueError):
            state_baseline.Library(*args)
    nan = s.copy(); nan[3, 1] = np.inf
    with pytest.raises(ValueError):
        state_baseline.Library(ids, ticks, nan)


# ---------------------------------------------------------------- save / load

def _saved(folder, ids=(0, 8, 16), **extra):
    folder.mkdir()
    model = _toy_dynamics()
    rng = np.random.default_rng(1)
    library = state_baseline.build_library(list(ids), rng.normal(0, 30, (len(ids), 33, 2)))
    meta = state_baseline.save(folder, model, library, dict(dataset=VDP.tag, system="van_der_pol", library_trajectories=list(ids), **extra))
    return model, library, meta


def test_save_load_roundtrip_and_refusals(active, tmp_path):
    active(VDP)
    model, library, meta = _saved(tmp_path/"a", note="x")
    assert meta["schema"] == "po_jepa.state_baseline.v1" and meta["dynamics_shape"] == dict(dim=2, action_dim=2, hidden=64)
    assert json.loads((tmp_path/"a"/"baseline.json").read_text()) == meta and not (tmp_path/"a"/"baseline.json.partial").exists()
    loaded, lib, back = state_baseline.load(tmp_path/"a", dataset_tag=VDP.tag, system="van_der_pol")
    assert back == meta and not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k])
    for name in ("trajectory_ids", "ticks", "states"):
        np.testing.assert_array_equal(getattr(lib, name), getattr(library, name))
    with pytest.raises(FileExistsError):
        state_baseline.save(tmp_path/"a", model, library, dict(dataset=VDP.tag))
    with pytest.raises(ValueError, match="no baseline.json"):
        state_baseline.load(tmp_path, dataset_tag=VDP.tag, system="van_der_pol")
    with pytest.raises(ValueError, match="fitted on"):
        state_baseline.load(tmp_path/"a", dataset_tag="van_der_pol-2000", system="van_der_pol")
    with pytest.raises(ValueError, match="fitted on"):
        state_baseline.load(tmp_path/"a", dataset_tag=VDP.tag, system="double_well")

    def edit(folder, **changes):
        m = json.loads((folder/"baseline.json").read_text()); m.update(changes)
        (folder/"baseline.json").write_text(json.dumps(m))

    _saved(tmp_path/"schema"); edit(tmp_path/"schema", schema="po_jepa.state_readout.v1")
    with pytest.raises(ValueError, match="not a state baseline"):
        state_baseline.load(tmp_path/"schema", dataset_tag=VDP.tag, system="van_der_pol")
    # a changed array file is caught by its SHA
    for name in ("dynamics", "library"):
        folder = tmp_path/f"sha-{name}"
        m, lib2, _ = _saved(folder)
        if name == "dynamics":
            arrays = _arrays(m); arrays["net.4.bias"] = arrays["net.4.bias"]+1e-9
            np.savez(folder/"dynamics.npz", **arrays)
        else:
            states = lib2.states.copy(); states[0, 0] += 1e-9
            np.savez(folder/"library.npz", trajectory_ids=lib2.trajectory_ids, ticks=lib2.ticks, states=states)
        with pytest.raises(ValueError, match=f"{name}.npz SHA"):
            state_baseline.load(folder, dataset_tag=VDP.tag, system="van_der_pol")
    # a library with a validation (32) or test (36) trajectory is refused even when its SHA is right
    for tid in (32, 36):
        _saved(tmp_path/f"leak{tid}", ids=(0, 8, tid))
        with pytest.raises(ValueError, match="train-only"):
            state_baseline.load(tmp_path/f"leak{tid}", dataset_tag=VDP.tag, system="van_der_pol")
    _saved(tmp_path/"list"); edit(tmp_path/"list", library_trajectories=[0, 8])
    with pytest.raises(ValueError, match="recorded"):
        state_baseline.load(tmp_path/"list", dataset_tag=VDP.tag, system="van_der_pol")
    # a system outside SUPPORTED cannot be loaded even with a consistent record
    active(datasets.parse("advection_diffusion:40"))
    _saved(tmp_path/"ad"); edit(tmp_path/"ad", dataset="advection_diffusion-40", system="advection_diffusion")
    with pytest.raises(ValueError, match="supports"):
        state_baseline.load(tmp_path/"ad", dataset_tag="advection_diffusion-40", system="advection_diffusion")


# ---------------------------------------------------------------- one window, by hand

def _hand_case(seed, duration=4):
    rng = np.random.default_rng(seed)
    model = _toy_dynamics()
    # a dense library (about one frame per px^2 near the origin), so that the three action modes land on different frames
    library = state_baseline.Library(np.repeat(np.arange(4), 500), np.tile(np.arange(500), 4), rng.normal(0, 12, (2000, 2)))
    feats = torch.from_numpy(rng.normal(0, 1, (2000, 6, 8)).astype(np.float32))
    store = lambda lib, index: feats[index][None]
    z = torch.from_numpy(rng.normal(0, 1, (1, 6, 8)).astype(np.float32))
    target = torch.from_numpy(rng.normal(0, 1, (1, 6, 8)).astype(np.float32))
    window = SimpleNamespace(inputs=SimpleNamespace(raw_z=z), target=SimpleNamespace(raw_z=target))
    row = dict(actions={m: rng.uniform(-.5, .5, (duration, 2)).tolist() for m in ("real", "swap")},
               y_start=rng.normal(0, 20, 2).tolist(), y={m: rng.normal(0, 20, 2).tolist() for m in action_check.MODES},
               duration_cycles=float(duration))
    row["actions"]["zero"] = np.zeros((duration, 2)).tolist()
    return model, library, feats, store, z, target, window, row


def test_window_values_by_hand():
    loss = comparison.build_condition("identity", "cpu")[1]
    model, library, feats, store, z, target, window, row = _hand_case(11)
    v = state_baseline.window_values(model, library, stub_probe, store, loss, window, row)
    assert set(v) == {*action_check.FEATURE_KEYS, *action_check.TRUTH_KEYS, *action_check.READOUT_KEYS, *state_baseline.EXTRA_KEYS}
    arrays = _arrays(model)
    r0, r_target = stub_probe(z)[0], stub_probe(target)[0]
    y0, y = np.array(row["y_start"]), {m: np.array(row["y"][m]) for m in action_check.MODES}
    states = {m: _roll(arrays, r0, row["actions"][m]) for m in action_check.MODES}
    near = {m: _nearest(library.states, states[m]) for m in action_check.MODES}
    assert len({near[m][0] for m in action_check.MODES}) == 3         # the case separates the modes
    zn, tn = z[0].numpy(), target[0].numpy()
    # R(P_m): the probe applied to the looked-up frame (Codex ACT1 P2: the keys shared with a trained model's report
    # are computed the same way); the dynamics' own state before the lookup is under dynamics_*
    read = {m: stub_probe(feats[near[m][0]][None])[0] for m in action_check.MODES}
    assert v["identity"] == pytest.approx(_d(zn, tn), rel=1e-5)
    for m in action_check.MODES:
        assert v[f"error:{m}"] == pytest.approx(_d(feats[near[m][0]].numpy(), tn), rel=1e-5)
        assert v[f"nn:{m}"] == pytest.approx(near[m][1], rel=1e-12)
        assert v[f"readout:{m}"] == pytest.approx(np.linalg.norm(read[m]-y["real"]), rel=1e-9)
        assert v[f"dynamics_error:{m}"] == pytest.approx(np.linalg.norm(states[m]-y["real"]), rel=1e-9)
        assert abs(v[f"readout:{m}"]-v[f"dynamics_error:{m}"]) > 1e-3   # the two are different numbers in this case
    assert v["error:main"] == v["error:real"] and v["shift:main"] == 0.   # no segmentation in a lookup: main is real
    for m in action_check.ALTERNATIVES:
        assert v[f"shift:{m}"] == pytest.approx(_d(feats[near[m][0]].numpy(), feats[near["real"][0]].numpy()), rel=1e-5, abs=1e-12)
        assert v[f"cf_true:{m}"] == pytest.approx(np.linalg.norm(y[m]-y["real"]), rel=1e-12)
        for prefix, got in (("", read), ("dynamics_", states)):
            assert v[f"{prefix}own:{m}"] == pytest.approx(np.linalg.norm(got[m]-y[m]), rel=1e-9)
            assert v[f"{prefix}cf_pred:{m}"] == pytest.approx(np.linalg.norm(got[m]-got["real"]), rel=1e-9)
            assert v[f"{prefix}cf_error:{m}"] == pytest.approx(np.linalg.norm((got[m]-got["real"])-(y[m]-y["real"])), rel=1e-9)
            assert v[f"{prefix}cf_inner:{m}"] == pytest.approx(float((got[m]-got["real"])@(y[m]-y["real"])), rel=1e-9)
    assert v["motion"] == pytest.approx(np.linalg.norm(y["real"]-y0), rel=1e-12)
    assert v["floor"] == pytest.approx(np.linalg.norm(r_target-y["real"]), rel=1e-9)
    assert v["probe_error"] == pytest.approx(np.linalg.norm(r0-y0), rel=1e-9)
    # the lookup at the TRUE future state; the decoder alone at the true start state against the start frame
    oracle, start = _nearest(library.states, y["real"]), _nearest(library.states, y0)
    assert v["error:oracle"] == pytest.approx(_d(feats[oracle[0]].numpy(), tn), rel=1e-5) and v["nn:oracle"] == pytest.approx(oracle[1], rel=1e-12)
    assert v["error:oracle_start"] == pytest.approx(_d(feats[start[0]].numpy(), zn), rel=1e-5) and v["nn:oracle_start"] == pytest.approx(start[1], rel=1e-12)
    # the predictor started from the true state (no probe error), real actions
    rolled = _roll(arrays, y0, row["actions"]["real"])
    assert v["dynamics_error:true_start"] == pytest.approx(np.linalg.norm(rolled-y["real"]), rel=1e-9)
    assert v["error:true_start"] == pytest.approx(_d(feats[_nearest(library.states, rolled)[0]].numpy(), tn), rel=1e-5)
    # a library frame exactly at the true future state whose features are the target: lookup error 0, nn 0
    exact = state_baseline.Library(library.trajectory_ids, library.ticks, np.vstack((library.states[:-1], y["real"][None])))
    feats2 = feats.clone(); feats2[-1] = target[0]
    w = state_baseline.window_values(model, exact, stub_probe, lambda lib, i: feats2[i][None], loss, window, row)
    assert w["error:oracle"] == 0. and w["nn:oracle"] == 0.
    # ... and it is a reference, not a bound: a frame at another state whose features are the target beats it
    assert v["error:oracle"] > 0.
    beat = feats.clone(); beat[near["real"][0]] = target[0]
    b = state_baseline.window_values(model, library, stub_probe, lambda lib, i: beat[i][None], loss, window, row)
    assert b["error:real"] == 0. < b["error:oracle"]
    bad = dict(row, y=dict(row["y"], real=[float("nan"), 0.]))
    with pytest.raises(ValueError):
        state_baseline.window_values(model, library, stub_probe, store, loss, window, bad)


def test_summarize_extras_by_hand():
    loss = comparison.build_condition("identity", "cpu")[1]
    rows = []
    for i, t in enumerate((1, 1, 2, 4, 8, 8, 8)):
        model, library, _, store, _, _, window, row = _hand_case(20+i, t)
        rows.append(dict(trajectory_id=36+i % 4, donor_id=37, start_tick=0, duration_cycles=float(t), identical=dict(swap=False, zero=False),
                         values=state_baseline.window_values(model, library, stub_probe, store, loss, window, row)))
    assert state_baseline.summarize([]) == action_check.summarize([]) and not state_baseline.summarize([])
    s, base = state_baseline.summarize(rows), action_check.summarize(rows)
    assert all(s[k] == base[k] or (s[k] != s[k] and base[k] != base[k]) for k in base)       # a superset of the action check
    col = lambda k: np.array([r["values"][k] for r in rows])
    identity = col("identity").mean()
    for name in ("oracle", "true_start"):
        assert s[f"error:{name}"] == pytest.approx(col(f"error:{name}").mean(), rel=1e-12)
        assert s[f"gain:{name}"] == pytest.approx(1-col(f"error:{name}").mean()/identity, rel=1e-12)
    assert s["gain:real"] == pytest.approx(1-col("error:real").mean()/identity, rel=1e-12)
    assert s["error:oracle_start"] == pytest.approx(col("error:oracle_start").mean(), rel=1e-12)
    assert s["probe_error_rms"] == pytest.approx(math.sqrt((col("probe_error")**2).mean()), rel=1e-12)
    for m in (*action_check.MODES, "true_start"):
        assert s[f"dynamics_error_rms:{m}"] == pytest.approx(math.sqrt((col(f"dynamics_error:{m}")**2).mean()), rel=1e-12)
    assert "readout_rms:true_start" not in s
    for m in action_check.ALTERNATIVES:                               # every window is moved in this case
        total = (col(f"cf_true:{m}")**2).sum()
        assert s[f"dynamics_response_gain:{m}"] == pytest.approx(col(f"dynamics_cf_inner:{m}").sum()/total, rel=1e-12)
        assert s[f"dynamics_response_explained:{m}"] == pytest.approx(1-(col(f"dynamics_cf_error:{m}")**2).sum()/total, rel=1e-12)
        assert s[f"response_gain:{m}"] == pytest.approx(col(f"cf_inner:{m}").sum()/total, rel=1e-12)
        assert abs(s[f"response_gain:{m}"]-s[f"dynamics_response_gain:{m}"]) > 1e-6
    for m in (*action_check.MODES, "oracle", "oracle_start"):
        assert s[f"nn_mean:{m}"] == pytest.approx(col(f"nn:{m}").mean(), rel=1e-12)
    groups = state_baseline.report_groups(rows)
    assert groups["overall"] == s and list(groups["by_duration"]) == ["1", "2", "4", "8"]
    assert [groups["by_duration"][t]["windows"] for t in ("1", "2", "4", "8")] == [2, 1, 1, 3]
    assert groups["by_duration"]["8"] == state_baseline.summarize(rows[4:])
    assert groups["screen"] == action_check.screen(s) and set(groups["screen_by_duration"]) == {"1", "2", "4", "8"}
    assert groups["screen_by_duration"]["8"] == action_check.screen(groups["by_duration"]["8"]) and "verdict" not in groups
    # windows whose actions equal the executed ones do not enter the response
    still = [dict(r, identical=dict(swap=True, zero=True)) for r in rows]
    assert state_baseline.summarize(still)["dynamics_response_gain:swap"] is None


def test_headline_with_undefined_gains():
    """Codex ACT1-fix2 P2 (the same pattern in this tool): a zero identity distance gives gains of None; the line
    printed after the report is written shows '-' instead of raising."""
    tool = _tool("state_baseline")
    keys = (*action_check.FEATURE_KEYS, *action_check.TRUTH_KEYS, *action_check.READOUT_KEYS, *state_baseline.EXTRA_KEYS)
    rows = [dict(trajectory_id=36+i % 2, duration_cycles=t, identical=dict(swap=False, zero=False), values={k: 0. for k in keys})
            for i, t in enumerate((1., 2., 4., 8.))]
    groups = state_baseline.report_groups(rows)
    assert groups["overall"]["gain:oracle"] is None and groups["overall"]["gain:real"] is None
    line = tool.headline("van_der_pol-40", "test", 4, groups, "out.json")
    assert "true-end-state lookup gain - (a reference, not a bound), predictor gain - (zero actions -, swapped -)" in line
    assert len(tool.table(groups, "px").splitlines()) == 5
    assert "screen: undetermined" in tool.headline("d", "test", 0, state_baseline.report_groups([]), "o")


# ---------------------------------------------------------------- the tool, end to end on van_der_pol:40

FIT = ["--library-trajectories", "16", "--probe-trajectories", "10", "--kind", "mean", "--device", "cpu"]


def _fit(tool, cache_root, out, extra=FIT, system="van_der_pol", variant=""):
    args = ["fit", "--system", system, "--trajectories", "40", "--features", str(cache_root), "--output", str(out), *extra]
    return tool.main(args if not variant else [*args, "--variant", variant])


def test_fit_tool(vdp_cache, real, env, active, tmp_path, monkeypatch, capsys):
    tool = _tool("state_baseline")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    out = tmp_path/"fit"
    assert _fit(tool, vdp_cache, out) == 0
    meta = json.loads((out/"baseline.json").read_text())
    # 16 library trajectories (even ids); the probe on 10 of the 16 others, evenly spaced (Codex ACT1-fix1: a
    # looked-up frame is then never one of the probe's own fit frames)
    library_ids, probe_ids = list(range(0, 32, 2)), [1, 3, 7, 9, 13, 17, 19, 23, 25, 29]
    assert meta["library_trajectories"] == library_ids and meta["probe_trajectories"] == probe_ids
    assert meta["probe_disjoint_from_library"] is True and not set(library_ids) & set(probe_ids)
    assert (meta["dataset"], meta["system"], meta["variant"], meta["split"], meta["units"], meta["decoder"]) == \
        (VDP.tag, "van_der_pol", "", "train", "px", "nearest_state_lookup")
    assert meta["privileged"] == dict(uses_true_states=["probe labels", "dynamics training transitions", "library keys"],
                                      like_for_like_baseline=False, parameter_matched=False)
    assert meta["scientific_conclusions_verified"] is False
    # sizes come from the saved arrays, not from constants
    with np.load(out/"dynamics.npz") as f:
        arrays = {k: f[k] for k in f.files}
    with np.load(out/"library.npz") as f:
        lib = {k: f[k] for k in f.files}
    weight = np.load(out/"probe"/"weight.npy")
    net = sum(v.size for k, v in arrays.items() if k.startswith("net."))
    assert meta["sizes"] == dict(dynamics_parameters=net, probe_weights=weight.size, library_frames=16*33,
                                 library_feature_values=16*33*256*1408) and net == 4610
    assert meta["dynamics"]["parameters"] == 4610 and meta["dynamics"]["samples"] == 16*32 and meta["dynamics"]["trajectories"] == 16
    # the library is the simulator's states of the train trajectories, in pixels, frame by frame
    system = systems.get()
    np.testing.assert_array_equal(lib["trajectory_ids"], np.repeat(library_ids, 33))
    np.testing.assert_array_equal(lib["ticks"], np.tile(np.arange(33), 16))
    for j, tid in enumerate(library_ids[::5]):
        states, _ = system.frames(tid)
        np.testing.assert_allclose(lib["states"][lib["trajectory_ids"] == tid], np.asarray(states)*PX, rtol=1e-12)
    assert set(lib["trajectory_ids"].tolist()) <= set(range(32))      # nothing from validation (32-35) or test (36-39)
    # the dynamics was fitted on those transitions with the commanded per-cycle actions: its recorded one-step error
    # is reproduced from the saved weights, and it is a real fit (well below the size of a one-cycle change)
    errors, changes = [], []
    for tid in library_ids:
        states = np.asarray(system.frames(tid)[0])*PX
        u = systems.command_ticks(systems.commanded_controls(tid))
        for k in range(32):
            errors.append(((_mlp(arrays, states[k], u[k])-states[k+1])**2).sum()); changes.append(((states[k+1]-states[k])**2).sum())
    assert meta["dynamics"]["one_step_rmse"] == pytest.approx(math.sqrt(np.mean(errors)), rel=1e-6)
    assert meta["dynamics"]["one_step_change_rms"] == pytest.approx(math.sqrt(np.mean(changes)), rel=1e-9)
    assert meta["dynamics"]["one_step_rmse"] < .1*meta["dynamics"]["one_step_change_rms"]
    # the probe is a train-split state_readout probe on the probe trajectories
    active(VDP)
    probe, probe_meta = state_readout.load(out/"probe", dataset_tag=VDP.tag, system="van_der_pol")
    assert probe_meta["split"] == "train" and probe_meta["trajectories"] == probe_ids and probe.kind == "mean"
    assert probe_meta["weight_sha256"] == meta["probe"]["weight_sha256"]
    assert meta["probe"]["probe_json_sha256"] == hashlib.sha256((out/"probe"/"probe.json").read_bytes()).hexdigest()
    assert probe_meta["fit"]["folds"] == 5
    text = capsys.readouterr().out
    assert "4610 parameters" in text and f"{16*33*256*1408} stored feature values" in text
    # refusals: existing output, scenes without a low-dimensional state, scenes with knobs
    with pytest.raises(SystemExit, match="exists"):
        _fit(tool, vdp_cache, out)
    for name in ("advection_diffusion", "wave"):
        with pytest.raises(SystemExit, match="supports"):
            _fit(tool, vdp_cache, tmp_path/"ad", system=name)
    with pytest.raises(SystemExit, match="base scene"):
        _fit(tool, vdp_cache, tmp_path/"long", variant="horizon=64")
    with pytest.raises(SystemExit, match="knobs"):
        _fit(tool, vdp_cache, tmp_path/"mu", variant="mu=1.0")
    with pytest.raises(SystemExit):
        _fit(tool, vdp_cache, tmp_path/"one", extra=["--library-trajectories", "1", "--device", "cpu"])
    with pytest.raises(SystemExit, match="leaves fewer than two train trajectories for the probe"):
        _fit(tool, vdp_cache, tmp_path/"one", extra=["--library-trajectories", "31", "--device", "cpu"])
    assert not any((tmp_path/n).exists() for n in ("ad", "long", "mu", "one"))
    # an interrupted fit leaves only <output>.partial; the same command then runs through and removes it
    (tmp_path/"again.partial"/"probe").mkdir(parents=True)
    (tmp_path/"again.partial"/"probe"/"probe.json").write_text("{}")
    assert _fit(tool, vdp_cache, tmp_path/"again") == 0
    assert not (tmp_path/"again.partial").exists()
    assert json.loads((tmp_path/"again"/"baseline.json").read_text())["dynamics_sha256"] == meta["dynamics_sha256"]   # deterministic


@pytest.fixture
def fitted(vdp_cache, real, env, tmp_path, monkeypatch):
    tool = _tool("state_baseline")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    _fit(tool, vdp_cache, tmp_path/"fit")
    return tool, tmp_path/"fit"


def test_evaluate_tool(vdp_cache, vdp_truth, fitted, active, tmp_path, capsys):
    tool, model = fitted
    with np.load(model/"dynamics.npz") as f:
        arrays = {k: f[k] for k in f.files}
    with np.load(model/"library.npz") as f:
        lib = {k: f[k] for k in f.files}
    meta = json.loads((model/"baseline.json").read_text())
    for split, ids in (("test", TEST_IDS), ("validation", VAL_IDS)):
        out = tmp_path/f"{split}.json"
        assert tool.main(["evaluate", "--model", str(model), "--features", str(vdp_cache), "--split", split,
                          "--truth", str(vdp_truth[split]), "--output", str(out), "--device", "cpu"]) == 0
        r = json.loads(out.read_text())
        truth = json.loads(vdp_truth[split].read_text())
        assert (r["kind"], r["dataset"], r["split"], r["units"], r["decoder"], r["limit"]) == \
            ("state_baseline", VDP.tag, split, "px", "nearest_state_lookup", None)
        assert r["privileged"]["like_for_like_baseline"] is False and r["sizes"] == meta["sizes"] and r["dynamics"] == meta["dynamics"]
        assert r["scientific_conclusions_verified"] is False
        assert len(r["rows"]) == 80 and {row["trajectory_id"] for row in r["rows"]} == set(ids)
        assert r["overall"] == state_baseline.summarize(r["rows"]) and r["screen"] == action_check.screen(r["overall"])
        assert r["readout_source"] == state_baseline.READOUT_SOURCE and "not an upper bound" in r["oracle_note"] and "verdict" not in r
        active(VDP)
        probe, _ = state_readout.load(model/"probe", dataset_tag=VDP.tag, system="van_der_pol")
        raws = {}
        raw = lambda tid: raws.setdefault(tid, np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32))
        frame = lambda index: raw(int(lib["trajectory_ids"][index]))[int(lib["ticks"][index])]
        for row, w in list(zip(r["rows"], truth["windows"]))[::7]:
            tid, s, t = row["trajectory_id"], row["start_tick"], int(row["duration_cycles"])
            assert (w["trajectory_id"], w["start_tick"], w["duration_cycles"]) == (tid, s, float(t))
            z, target = raw(tid)[s], raw(tid)[s+t]
            y0 = probe(torch.from_numpy(z)[None])[0]
            v = row["values"]
            assert v["identity"] == pytest.approx(_d(z, target), rel=1e-5)
            states = {m: _roll(arrays, y0, w["actions"][m]) for m in action_check.MODES}
            for m in action_check.MODES:
                index, distance = _nearest(lib["states"], states[m])
                assert v[f"nn:{m}"] == pytest.approx(distance, rel=1e-6)
                assert v[f"error:{m}"] == pytest.approx(_d(frame(index), target), rel=1e-5)
                looked_up = probe(torch.from_numpy(frame(index))[None])[0]
                assert v[f"readout:{m}"] == pytest.approx(np.linalg.norm(looked_up-np.asarray(w["y"]["real"])), rel=1e-5)
                assert v[f"dynamics_error:{m}"] == pytest.approx(np.linalg.norm(states[m]-np.asarray(w["y"]["real"])), rel=1e-6)
            assert v["error:main"] == v["error:real"] and v["shift:main"] == 0.
            index, distance = _nearest(lib["states"], w["y"]["real"])
            assert v["error:oracle"] == pytest.approx(_d(frame(index), target), rel=1e-5) and v["nn:oracle"] == pytest.approx(distance, rel=1e-9)
            index, distance = _nearest(lib["states"], w["y_start"])
            assert v["error:oracle_start"] == pytest.approx(_d(frame(index), z), rel=1e-5)
            rolled = _roll(arrays, np.asarray(w["y_start"]), w["actions"]["real"])
            assert v["dynamics_error:true_start"] == pytest.approx(np.linalg.norm(rolled-np.asarray(w["y"]["real"])), rel=1e-6)
            assert v["probe_error"] == pytest.approx(np.linalg.norm(y0-np.asarray(w["y_start"])), rel=1e-6)
            assert row["identical"] == {m: w["actions"][m] == w["actions"]["real"] for m in action_check.ALTERNATIVES}
        # the dynamics follows the actions: from the true start state its 1..8-cycle error is far below the motion, and
        # its response to swapped / zeroed actions is the true response (gain near 1), on trajectories it never saw
        o = r["overall"]
        motion = math.sqrt(np.mean([row["values"]["motion"]**2 for row in r["rows"]]))
        assert o["dynamics_error_rms:true_start"] < .2*motion
        # (the tool rolls the response from the probe's start state, which the fake encoder makes ~55 px wrong; for
        # one or two cycles the response barely depends on the start state, so the gain must still be near 1)
        for t in ("1", "2"):
            g = r["by_duration"][t]
            assert .9 < g["dynamics_response_gain:swap"] < 1.15 and .9 < g["dynamics_response_gain:zero"] < 1.15
        # from the TRUE start state, by numpy: the fitted dynamics reproduces the true response to other actions at
        # every duration (relative error of the response vector, pooled over the windows)
        for m in action_check.ALTERNATIVES:
            num = den = 0.
            for w in truth["windows"]:
                response = _roll(arrays, np.asarray(w["y_start"]), w["actions"][m])-_roll(arrays, np.asarray(w["y_start"]), w["actions"]["real"])
                true = np.asarray(w["y"][m])-np.asarray(w["y"]["real"])
                num += ((response-true)**2).sum(); den += (true**2).sum()
            assert den > 0 and math.sqrt(num/den) < .1
        text = capsys.readouterr().out
        assert "true-end-state lookup gain" in text and "not a bound" in text and "80 windows" in text and "ceiling" not in text
    with pytest.raises(SystemExit, match="exists"):
        tool.main(["evaluate", "--model", str(model), "--features", str(vdp_cache), "--split", "test",
                   "--truth", str(vdp_truth["test"]), "--output", str(tmp_path/"test.json"), "--device", "cpu"])


def test_evaluate_tool_refusals(vdp_cache, vdp_truth, fitted, active, tmp_path):
    tool, model = fitted
    run = lambda m, split="test", truth=None: tool.main(
        ["evaluate", "--model", str(m), "--features", str(vdp_cache), "--split", split,
         "--truth", str(vdp_truth[split] if truth is None else truth), "--output", str(tmp_path/"never.json"), "--device", "cpu"])
    with pytest.raises(SystemExit, match="no baseline.json"):
        run(tmp_path)
    with pytest.raises(SystemExit, match="not the test action-check truth"):
        run(model, "test", vdp_truth["validation"])

    def copy(name):
        shutil.copytree(model, tmp_path/name)
        return tmp_path/name

    def edit(folder, change):
        m = json.loads((folder/"baseline.json").read_text()); change(m)
        (folder/"baseline.json").write_text(json.dumps(m))

    # a changed library (one state moved) no longer matches its SHA
    moved = copy("moved")
    with np.load(moved/"library.npz") as f:
        lib = {k: f[k] for k in f.files}
    lib["states"][5, 0] += 1.
    np.savez(moved/"library.npz", **lib)
    with pytest.raises(SystemExit, match="library.npz SHA"):
        run(moved)
    # a library that contains an evaluated (test) trajectory is refused even with a consistent record
    leak = copy("leak")
    with np.load(leak/"library.npz") as f:
        lib = {k: f[k] for k in f.files}
    lib["trajectory_ids"][lib["trajectory_ids"] == 30] = 37
    np.savez(leak/"library.npz", **lib)
    edit(leak, lambda m: m.update(library_sha256=state_baseline._sha(leak/"library.npz"),
                                  library_trajectories=sorted(set(lib["trajectory_ids"].tolist()))))
    with pytest.raises(SystemExit, match="train-only"):
        run(leak)
    # the baseline's list of probe trajectories no longer equals the probe's own record
    listed = copy("listed")
    edit(listed, lambda m: m.update(probe_trajectories=[*m["probe_trajectories"], 36]))
    with pytest.raises(SystemExit, match="not the train-split probe"):
        run(listed)
    # Codex ACT1 P2: probe.json is bound by its SHA: any edit of it (here a key the loader ignores) is refused
    noted = copy("noted")
    pm = json.loads((noted/"probe"/"probe.json").read_text()); pm["note"] = "edited"
    (noted/"probe"/"probe.json").write_text(json.dumps(pm, indent=1, ensure_ascii=False))
    with pytest.raises(SystemExit, match="not the train-split probe"):
        run(noted)
    # a record edited consistently everywhere (probe.json, its SHA and the list in baseline.json) that names an
    # evaluated trajectory, or ids that are not integers, is refused by the split check
    # (the same list check as action_check.py run: distinct integers of the declared split; Codex ACT1-fix1 P3)
    for name, ids, message in (("forged", lambda old: [*old, 36], "not all in the split it declares"),
                               ("text", lambda old: [str(t) for t in old], "list of distinct integers"),
                               ("twice", lambda old: [*old, old[0]], "list of distinct integers"),
                               ("empty", lambda old: [], "list of distinct integers"),
                               ("library", lambda old: [*old, 0], "fitted on library trajectories")):
        forged = copy(name)
        pm = json.loads((forged/"probe"/"probe.json").read_text()); pm["trajectories"] = ids(pm["trajectories"])
        (forged/"probe"/"probe.json").write_text(json.dumps(pm))
        edit(forged, lambda m: (m.update(probe_trajectories=pm["trajectories"]),
                                m["probe"].update(probe_json_sha256=hashlib.sha256((forged/"probe"/"probe.json").read_bytes()).hexdigest())))
        with pytest.raises(SystemExit, match=message):
            run(forged)
    # library states that are not the simulator's (first trajectory, record kept consistent): the spot check sees it
    for name, change, message in (("states", lambda lib: lib["states"].__setitem__((5, 0), lib["states"][5, 0]+1e-3), "not the simulator's"),
                                  ("ticks", lambda lib: lib["ticks"].__setitem__(slice(0, 2), [1, 0]), "does not hold the frames")):
        forged = copy("lib-"+name)
        with np.load(forged/"library.npz") as f:
            lib = {k: f[k] for k in f.files}
        change(lib)
        np.savez(forged/"library.npz", **lib)
        edit(forged, lambda m: m.update(library_sha256=state_baseline._sha(forged/"library.npz")))
        with pytest.raises(SystemExit, match=message):
            run(forged)
    # another probe in the folder (here: fitted on validation trajectories and labelled so)
    swapped = copy("swapped")
    shutil.rmtree(swapped/"probe")
    active(VDP)
    from test_act_action_check import _val_probe
    _val_probe(vdp_cache, swapped/"probe", (0, 6, 12, 18, 24, 30), "train")
    with pytest.raises(SystemExit, match="not the train-split probe"):
        run(swapped)
    relabelled = copy("relabelled")
    pm = json.loads((relabelled/"probe"/"probe.json").read_text()); pm["split"] = "validation"
    (relabelled/"probe"/"probe.json").write_text(json.dumps(pm))
    with pytest.raises(SystemExit, match="not the train-split probe"):
        run(relabelled)
    # a baseline fitted on another cache
    other = copy("other")
    edit(other, lambda m: m["cache_identity"].update(encode_report_sha256="0"*64))
    with pytest.raises(SystemExit, match="not the cache"):
        run(other)
    assert not (tmp_path/"never.json").exists()


def test_trial_path_with_limit(vdp_cache, fitted, active, tmp_path, monkeypatch, capsys):
    """GPU_TASKS.md section 8n step 1 on the small cache: truth --limit -> evaluate --limit -> run --limit with the
    fit's own probe. The windows of the three outputs are the same ones."""
    from po_jepa.runtime import v7jobs
    from test_act_action_check import ReadsActions, _job, _loader
    tool, model = fitted
    check = _tool("action_check")
    common = ["--features", str(vdp_cache), "--split", "test", "--limit", "2"]
    assert check.main(["truth", "--system", "van_der_pol", "--trajectories", "40", *common, "--output", str(tmp_path/"truth.json")]) == 0
    assert tool.main(["evaluate", "--model", str(model), *common, "--truth", str(tmp_path/"truth.json"),
                      "--output", str(tmp_path/"baseline.json"), "--device", "cpu"]) == 0
    loss = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(.5), loss))
    capsys.readouterr()
    assert check.main(["run", "--job", str(_job(tmp_path)), *common, "--truth", str(tmp_path/"truth.json"),
                       "--probe", str(model/"probe"), "--output", str(tmp_path/"run.json"), "--device", "cpu"]) == 0
    text = capsys.readouterr().out
    assert "40 windows; screen: " in text and "stored main evaluation: not found, nothing compared" in text
    assert "real, swap, zero and negate are on the common segmentation (" in text and "the re-segmentation alone moves" in text
    truth, baseline, run = (json.loads((tmp_path/f"{n}.json").read_text()) for n in ("truth", "baseline", "run"))
    keys = [(w["trajectory_id"], w["start_tick"], w["duration_cycles"]) for w in truth["windows"]]
    assert len(keys) == 40 and {k[0] for k in keys} == {36, 37}
    for report in (baseline, run):
        assert report["limit"] == 2 and [(r["trajectory_id"], r["start_tick"], r["duration_cycles"]) for r in report["rows"]] == keys
        assert report["truth_sha256"] == hashlib.sha256((tmp_path/"truth.json").read_bytes()).hexdigest()
    # the same simulator numbers and the same probe on both sides
    for a, b in zip(baseline["rows"], run["rows"]):
        assert all(a["values"][k] == b["values"][k] for k in action_check.TRUTH_KEYS) and a["identical"] == {m: b["identical"][m] for m in action_check.ALTERNATIVES}
        assert a["values"]["floor"] == pytest.approx(b["values"]["floor"], rel=1e-6)
    assert run["probe"]["weight_sha256"] == baseline["probe"]["weight_sha256"]
    with pytest.raises(SystemExit, match="windows differ"):               # the full-split truth with a limited run
        tool.main(["evaluate", "--model", str(model), "--features", str(vdp_cache), "--split", "test",
                   "--truth", str(tmp_path/"truth.json"), "--output", str(tmp_path/"never.json"), "--device", "cpu"])

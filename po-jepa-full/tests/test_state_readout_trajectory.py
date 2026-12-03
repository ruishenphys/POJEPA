"""逐 tick 的读出轨迹（tools/state_readout.py trajectory、truth --every-tick；2026-12-01，只评测）。

定义见 src/po_jepa/runtime/state_readout.py 文件头第 6 条。夹具复用 S25f 的（double_well:40，长时程 horizon=64）。
"""

import json
import math
import os

import numpy as np
import pytest
import torch

from po_jepa import systems
from po_jepa.baselines import IdentityPredictor
from po_jepa.runtime import cache, long_cache, long_rollout, state_readout, v7jobs
from po_jepa.runtime.addon import d4
from test_s25c_long_horizon import ActionToy, active, real  # noqa: F401
from test_s25f_state_readout import (BASE, LONG, TEST_IDS, _fake_load, _job, _mean_probe, _tool, caches,  # noqa: F401
                                     readout_inputs)

H = 64


def tick_windows(horizon, tid=36):
    """toy_windows（S25c）的逐 tick 版：t = 1…H 都有窗口，动作的 u_x 随 tick 变（切错动作区间会改 ActionToy 的输出）。"""
    m = dict(trajectory_id=tid, controls=dict(starts_ticks=list(range(horizon)), ends_ticks=list(range(1, horizon+1)),
                                               values=[[.4*math.sin(.3*k), .1] for k in range(horizon)],
                                               units="simulation_position_per_second"))
    g = torch.Generator().manual_seed(3)
    frames = torch.randn(horizon+1, 256, 1408, generator=g).to(torch.float16).float()
    out = {}
    for t in range(1, horizon+1):
        t = float(t)
        x = cache.WindowInput(frames[:1].clone(), long_cache.window_controls(m, 0, t, "cpu"), torch.tensor([t], dtype=torch.float64),
                              cache.regular_grid(16, 16), torch.tensor([0.], dtype=torch.float64), "img-0", tid, "test")
        y = cache.WindowTarget(frames[int(t):int(t)+1].clone(), torch.tensor([t*.25], dtype=torch.float64), f"img-{int(t)}")
        out[t] = cache.CacheWindow(x, y, dict(actual_manifest_sha256="m", generation=dict(evidence_role="real_frozen_encoder"),
                                              observation_variant="canonical"))
    return out


def test_ticks_and_layout():
    ticks = state_readout.trajectory_ticks(H)
    assert ticks == tuple(float(t) for t in range(65))
    lay = state_readout.trajectory_layout(H)
    assert all(len(v) == len(ticks) for v in lay.values())
    for t in (0, 1, 7, 8, 9, 16, 63, 64):
        want = (0., 0., False) if t == 0 else (8.*((t-1)//8), t-8.*((t-1)//8), t % 8 == 0)
        assert (lay["segment_start"][t], lay["query_duration"][t], lay["segment_end"][t]) == want
    assert sum(lay["segment_end"]) == 8 and max(lay["query_duration"]) == 8.
    with pytest.raises(ValueError):
        state_readout.trajectory_ticks(32)


def test_trajectory_predictions_segment_ends_are_the_rollout(active):
    """段末的预测就是 rollout_predictions 的 8 步滚动（逐位相同）；整条滚动先算完，再算段内的点。"""
    active(LONG)
    w = tick_windows(H)
    a, b = ActionToy(), ActionToy()
    preds = state_readout.trajectory_predictions(a, w[float(H)], H)
    ends = state_readout.rollout_predictions(b, w[float(H)], H)
    assert tuple(preds) == state_readout.trajectory_ticks(H)
    assert torch.equal(preds[0.], w[float(H)].inputs.raw_z)
    for t, p in ends.items():
        assert torch.equal(preds[t], p)
    assert a.calls[:8] == [8.]*8 and a.calls[8:] == [float(j) for _ in range(8) for j in range(1, 8)]


def test_trajectory_predictions_inside_a_segment_by_hand(active):
    """段内 t = 8k + j：从段起点（k = 0 时是输入，否则是滚动在 8k 的预测）出发，取 [8k, 8k + j) 的动作做一次时长 j 的调用。
    动作独立地按 (8k, j, 余下) 从整条窗口切出来；ActionToy 读动作的积分，切错区间或起点会变。"""
    active(LONG)
    w = tick_windows(H)
    model = ActionToy()
    preds = state_readout.trajectory_predictions(model, w[float(H)], H)
    full = w[float(H)].inputs
    ends = state_readout.rollout_predictions(ActionToy(), w[float(H)], H)
    for k, j in ((0, 1), (0, 5), (1, 3), (3, 7), (7, 2)):
        start = full.raw_z if k == 0 else ends[8.*k]
        parts = (float(j), H-float(j)) if k == 0 else (8.*k, float(j), H-8.*k-j)
        piece = d4.pieces(full.controls, parts)[0 if k == 0 else 1]
        want = ActionToy()(start, piece, d4._cycles(j), full.grid)
        torch.testing.assert_close(preds[8.*k+j], want, rtol=0, atol=1e-6)
        # 和“从输入出发、时长 8k + j 的直接调用”不同（不是直接预测）
        if k > 0:
            direct = ActionToy()(full.raw_z, d4.pieces(full.controls, (8.*k+j, H-8.*k-j))[0], d4._cycles(8*k+j), full.grid)
            assert not torch.allclose(preds[8.*k+j], direct)


def test_trajectory_values_identity_and_floor(active):
    """identity：每个 tick 的读出 = R(z_0)；floor = R(z*_t)（t = 0 是输入）；真值原样；段末的读出误差 = rollout_values 的 readout:T。"""
    active(LONG)
    w = tick_windows(H)
    probe = _mean_probe()
    ticks = state_readout.trajectory_ticks(H)
    truth = np.stack([np.array([3., 4.])*(t/64.)+t for t in ticks])
    v = state_readout.trajectory_values(IdentityPredictor(), probe, w, truth, H)
    assert set(v) == {"readout", "floor", "truth"} and all(x.shape == (65, 2) and x.dtype == np.float64 for x in v.values())
    r0 = probe(w[float(H)].inputs.raw_z)[0]
    np.testing.assert_allclose(v["readout"], np.broadcast_to(r0, (65, 2)), rtol=1e-5, atol=1e-3)   # 探针按批算，float32 舍入随批大小变
    np.testing.assert_allclose(v["floor"][0], r0, rtol=1e-5, atol=1e-3)   # 探针按批算，float32 舍入随批大小变
    for t in (1., 13., 40.):
        np.testing.assert_allclose(v["floor"][int(t)], probe(w[t].target.raw_z)[0], rtol=1e-5, atol=1e-3)   # 探针按批算，float32 舍入随批大小变
    np.testing.assert_array_equal(v["truth"], truth)
    curve = {t: truth[int(t)] for t in long_rollout.curve_times(H)}
    model = ActionToy()
    rv = state_readout.rollout_values(model, probe, {t: w[t] for t in long_rollout.window_times(H)}, curve, H)
    tv = state_readout.trajectory_values(ActionToy(), probe, w, truth, H)
    for t in long_rollout.curve_times(H):
        e = float(np.linalg.norm(tv["readout"][int(t)]-truth[int(t)]))
        assert e == pytest.approx(rv[f"readout:T={t:g}"], rel=1e-6)
        assert float(np.linalg.norm(tv["floor"][int(t)]-truth[int(t)])) == pytest.approx(rv[f"floor:T={t:g}"], rel=1e-6)


def test_trajectory_values_velocity_and_checks(active):
    active(LONG)
    w = tick_windows(H)
    probe, vprobe = _mean_probe(), _mean_probe(seed=2)
    truth, vtruth = np.zeros((65, 2)), np.ones((65, 2))
    v = state_readout.trajectory_values(IdentityPredictor(), probe, w, truth, H, vprobe, vtruth)
    assert set(v) == {"readout", "floor", "truth", "vel_readout", "vel_floor", "vel_truth"}
    np.testing.assert_allclose(v["vel_readout"][5], vprobe(w[64.].inputs.raw_z)[0], rtol=1e-5, atol=1e-3)   # 探针按批算，float32 舍入随批大小变
    np.testing.assert_array_equal(v["vel_truth"], vtruth)
    assert not np.allclose(v["vel_readout"], v["readout"])
    with pytest.raises(ValueError, match="一起给"):
        state_readout.trajectory_values(IdentityPredictor(), probe, w, truth, H, vprobe, None)
    with pytest.raises(ValueError, match="shape"):
        state_readout.trajectory_values(IdentityPredictor(), probe, w, truth[:-1], H)
    bad = truth.copy(); bad[3, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        state_readout.trajectory_values(IdentityPredictor(), probe, w, bad, H)


def test_truth_every_tick(caches, real, active, tmp_path, monkeypatch):
    """--every-tick 只多写 y_ticks（t = 0…H，等于 frames() 的状态 × 48）和 every_tick；其余内容和不加时相同。"""
    base, long = caches
    tool = _tool("state_readout")
    active(BASE)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    args = ["truth", "--system", "double_well", "--trajectories", "40", "--features", str(base), "--long-features", str(long),
            "--horizon", "64"]
    tool.main([*args, "--output", str(tmp_path/"plain.json")])
    tool.main([*args, "--every-tick", "--output", str(tmp_path/"ticks.json")])
    plain, ticks = (json.loads((tmp_path/n).read_text()) for n in ("plain.json", "ticks.json"))
    assert "every_tick" not in plain and all("y_ticks" not in r for r in plain["long"])
    assert ticks.pop("every_tick") is True
    for r in ticks["long"]:
        assert len(r.pop("y_ticks")) == 65
    plain.pop("seconds"); ticks.pop("seconds")
    assert ticks == plain
    t = json.loads((tmp_path/"ticks.json").read_text())
    active(LONG)
    states, _ = systems.get().frames(37)
    active(BASE)
    row = next(r for r in t["long"] if r["trajectory_id"] == 37)
    np.testing.assert_array_equal(np.array(row["y_ticks"]), states*48.)
    assert row["y"]["16"] == row["y_ticks"][16]


@pytest.fixture
def tick_truth(caches, readout_inputs, active, tmp_path, monkeypatch):
    base, long = caches
    tool = _tool("state_readout")
    active(BASE)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    tool.main(["truth", "--system", "double_well", "--trajectories", "40", "--features", str(base), "--long-features", str(long),
               "--horizon", "64", "--every-tick", "--output", str(tmp_path/"truth-ticks.json")])
    active(BASE)
    return tmp_path/"truth-ticks.json"


def test_trajectory_tool(caches, readout_inputs, tick_truth, active, tmp_path, monkeypatch):
    _, long = caches
    probe, plain_truth = readout_inputs
    seen = {}
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _fake_load(seen))
    tool = _tool("state_readout")
    out = tmp_path/"out"/"identity.json"
    common = ["--job", str(_job(tmp_path)), "--probe", str(probe), "--features", str(long), "--horizon", "64", "--device", "cpu"]
    tool.main(["trajectory", *common, "--truth", str(tick_truth), "--output", str(out)])
    r = json.loads(out.read_text())
    assert (r["kind"], r["schema"], r["dataset"], r["train_dataset"], r["horizon"]) == (
        "state_readout_trajectory", state_readout.TRAJECTORY_SCHEMA, LONG.tag, BASE.tag, 64)
    arrays = out.with_suffix(".npz")
    assert r["arrays"]["sha256"] == __import__("hashlib").sha256(arrays.read_bytes()).hexdigest()
    a = np.load(arrays, allow_pickle=False)
    assert list(a["trajectory_id"]) == list(TEST_IDS) and a["readout"].shape == (4, 65, 2)
    assert r["arrays"]["shapes"]["readout"] == [4, 65, 2] and r["counts"] == dict(trajectories=4, ticks=65)
    np.testing.assert_array_equal(a["tick"], np.arange(65.))
    assert a["segment_end"].sum() == 8 and a["query_duration"][9] == 1.
    # 独立重算一条：identity 的读出 = R(z_0)，floor = R(z*_t)，真值 = y_ticks
    p, _ = state_readout.load(probe, dataset_tag=BASE.tag, system="double_well")
    z = torch.from_numpy(np.load(long/"0038"/"raw_z.npy").astype(np.float32))
    i = list(TEST_IDS).index(38)
    np.testing.assert_allclose(a["readout"][i], np.broadcast_to(p(z[:1])[0], (65, 2)), rtol=1e-5, atol=1e-3)   # 探针按批算，float32 舍入随批大小变
    np.testing.assert_allclose(a["floor"][i, 27], p(z[27:28])[0], rtol=1e-5, atol=1e-3)   # 探针按批算，float32 舍入随批大小变
    np.testing.assert_allclose(a["floor"][i], p(z), rtol=1e-5, atol=1e-3)
    y = next(x for x in json.loads(tick_truth.read_text())["long"] if x["trajectory_id"] == 38)["y_ticks"]
    np.testing.assert_array_equal(a["truth"][i], np.array(y))
    # 段末的读出误差 = rollout 工具的 readout:T
    roll = tmp_path/"roll.json"
    tool.main(["rollout", *common, "--truth", str(plain_truth), "--output", str(roll)])
    rr = next(x for x in json.loads(roll.read_text())["rows"] if x["trajectory_id"] == 38)["values"]
    for t in range(8, 65, 8):
        assert float(np.linalg.norm(a["readout"][i, t]-a["truth"][i, t])) == pytest.approx(rr[f"readout:T={t}"], rel=1e-6)
    # 拒绝：没有逐 tick 真值、输出已存在（JSON 或 .npz）、--output 不是 .json
    with pytest.raises(SystemExit, match="every-tick"):
        tool.main(["trajectory", *common, "--truth", str(plain_truth), "--output", str(tmp_path/"a.json")])
    with pytest.raises(SystemExit, match="已存在"):
        tool.main(["trajectory", *common, "--truth", str(tick_truth), "--output", str(out)])
    (tmp_path/"b.npz").write_bytes(b"x")
    with pytest.raises(SystemExit, match="已存在"):
        tool.main(["trajectory", *common, "--truth", str(tick_truth), "--output", str(tmp_path/"b.json")])
    with pytest.raises(SystemExit, match=".json"):
        tool.main(["trajectory", *common, "--truth", str(tick_truth), "--output", str(tmp_path/"c.npz")])
    bad = json.loads(tick_truth.read_text()); bad["long"][1]["y_ticks"] = bad["long"][1]["y_ticks"][:-1]
    (tmp_path/"bad.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="逐 tick"):
        tool.main(["trajectory", *common, "--truth", str(tmp_path/"bad.json"), "--output", str(tmp_path/"d.json")])
    bad = json.loads(tick_truth.read_text()); bad["long"][2]["manifest_sha256"] = "0"*64
    (tmp_path/"bad2.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="manifest"):
        tool.main(["trajectory", *common, "--truth", str(tmp_path/"bad2.json"), "--output", str(tmp_path/"e.json")])
    bad = json.loads(tick_truth.read_text()); bad["long"].append(bad["long"][0])
    (tmp_path/"bad3.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="测试段"):
        tool.main(["trajectory", *common, "--truth", str(tmp_path/"bad3.json"), "--output", str(tmp_path/"f.json")])
    (tmp_path/"g.json.partial").write_text("x")
    with pytest.raises(SystemExit, match="强行中断"):
        tool.main(["trajectory", *common, "--truth", str(tick_truth), "--output", str(tmp_path/"g.json")])
    assert not any((tmp_path/n).exists() for n in ("a.json", "a.npz", "b.json", "c.npz", "d.json", "d.npz", "e.json", "e.npz",
                                                    "f.json", "f.npz", "g.json", "g.npz"))


@pytest.mark.parametrize("where", ["report", "json_rename"])
def test_trajectory_tool_failure_leaves_nothing_and_can_rerun(caches, readout_inputs, tick_truth, active, tmp_path, monkeypatch, where):
    """RTE1 P3：.npz 写好之后出错（组报告时，或 JSON 改名时 .npz 已经发布），不留 .npz 和 .partial，同一路径可以直接重跑。"""
    from pathlib import Path
    _, long = caches
    probe, _ = readout_inputs
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _fake_load({}))
    tool = _tool("state_readout")
    out = tmp_path/"out"/"identity.json"
    args = ["trajectory", "--job", str(_job(tmp_path)), "--probe", str(probe), "--features", str(long), "--horizon", "64",
            "--device", "cpu", "--truth", str(tick_truth), "--output", str(out)]
    with monkeypatch.context() as m:
        if where == "report":
            m.setattr(tool, "_trajectory_report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        else:
            original = Path.replace

            def replace(self, target):
                if self.name == "identity.json.partial":
                    assert out.with_suffix(".npz").exists()        # .npz 已经发布
                    raise OSError("boom")
                return original(self, target)
            m.setattr(Path, "replace", replace)
        with pytest.raises((RuntimeError, OSError), match="boom"):
            tool.main(args)
    assert list(out.parent.iterdir()) == []
    active(BASE)
    tool.main(args)
    r = json.loads(out.read_text())
    assert r["arrays"]["sha256"] == __import__("hashlib").sha256(out.with_suffix(".npz").read_bytes()).hexdigest()
    assert sorted(p.name for p in out.parent.iterdir()) == ["identity.json", "identity.npz"]


def test_trajectory_tool_with_a_model_that_reads_actions(caches, readout_inputs, tick_truth, active, tmp_path, monkeypatch):
    """模型读动作时，段内的点和独立按定义重算的一致（工具层面，真实缓存）。"""
    _, long = caches
    probe, _ = readout_inputs
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _fake_load({}, model=ActionToy()))
    tool = _tool("state_readout")
    out = tmp_path/"toy.json"
    tool.main(["trajectory", "--job", str(_job(tmp_path)), "--probe", str(probe), "--features", str(long), "--horizon", "64",
               "--device", "cpu", "--truth", str(tick_truth), "--output", str(out)])
    a = np.load(out.with_suffix(".npz"), allow_pickle=False)
    p, _ = state_readout.load(probe, dataset_tag=BASE.tag, system="double_well")
    active(LONG)
    seg = _tool("segment_restart_check")
    full = seg.load_window(long, 39, 64., "cpu", 64, (64.,))
    preds = state_readout.trajectory_predictions(ActionToy(), full, 64)
    active(BASE)
    i = list(TEST_IDS).index(39)
    for t in (3, 8, 21, 64):
        np.testing.assert_allclose(a["readout"][i, t], p(preds[float(t)])[0], rtol=1e-5, atol=1e-3)   # 探针按批算，float32 舍入随批大小变
    assert not np.allclose(a["readout"][i, 3], a["readout"][i, 0])

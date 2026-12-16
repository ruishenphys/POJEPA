"""TT3: tabletop sandbox physics fixes and exam interfaces (audit 2026-12-16 D7, D8, D9, E9; docs/segments/TT3.md).

D7: control tick 0.125 s (8 frames/s, 4 s per trajectory), step 1.25 ms. D8: force-limited pusher (0.2 kg, kv 50, 2 N).
D9: objects off the table are masked in the readout target and in paired comparisons. E9: the continuation interface
(TabletopSystem.variant_trajectory / draw / hidden), the readout target (planar_target) and the start reconstruction
(with_planar). Needs mujoco and an OpenGL backend (headless Linux: MUJOCO_GL=egl); skipped without them."""
import dataclasses
import os
import pathlib
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")   # headless Linux only; Windows uses its default backend (Codex TT3 #3)
pytest.importorskip("mujoco")

from po_jepa import datasets, systems, variants  # noqa: E402
from po_jepa import tabletop as tt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import tabletop_calibrate as cal  # noqa: E402

FAMILIES = ("train", "ood_pair", "ood_count", "ood_mass", "ood_friction")


@pytest.fixture
def restore():
    old = datasets.active()
    yield
    datasets._set_for_tests(old)


def _use(knobs=""):
    datasets._set_for_tests(datasets.DatasetSpec("tabletop", 2000, knobs))
    return systems.REGISTRY["tabletop"], datasets.active().knobs


# —— D7: time base ——
def test_tick_is_an_eighth_of_a_second():
    assert (tt.PERIOD, tt.DT, tt.SUBSTEPS, tt.TICKS, tt.FRAMES) == (.125, .00125, 100, 32, 34)
    assert tt.SUBSTEPS*tt.DT == pytest.approx(tt.PERIOD, abs=1e-15)
    assert tt.DEBOUNCE*tt.DT == pytest.approx(.02, abs=1e-12)
    env = tt.sample_env(5)
    _, _, rec = tt.trajectory(env, tt.default_actions(5, env))
    np.testing.assert_allclose(np.diff(rec["time"]), .125, atol=1e-9)
    assert rec["time"][-1] == pytest.approx(4., abs=1e-9)              # 32 ticks = 4 s


# —— D8: force-limited pusher ——
def test_pusher_constants_and_servo_settles_without_chatter():
    assert (tt.PUSHER_MASS, tt.PUSHER_KV, tt.PUSHER_FORCE) == (.2, 50., 2.)
    assert tt.PUSHER_KV*tt.DT/tt.PUSHER_MASS < 1          # one clipped step moves the speed less than the band F/kv
    env = dataclasses.replace(cal.env_of(cal.obj(pos=(.3, .3, .04))), pusher=(-.3, -.3))
    sc = tt.Scene(env)
    d = sc.data(); sc.set_state(d, tt.initial_state(sc))
    v = []
    for _ in range(2*tt.SUBSTEPS):
        d.ctrl[:] = (.4, -.1)
        sc.mj.mj_step(sc.model, d)
        v.append(d.qvel[sc.pusher_v].copy())
    v = np.array(v)
    assert np.abs(v[tt.SUBSTEPS:]-(.4, -.1)).max() < 1e-6            # the whole second tick sits on the command
    assert np.abs(v[:8]).max() < .4                                     # it accelerates (force limited), no jump


def _push(mass, mu, ticks=12):
    env = dataclasses.replace(cal.env_of(cal.obj(shape="box", size=(.04, .04, .03), mass=mass, mu=mu, pos=(0., 0., .03))),
                              pusher=(-.075, 0.))
    sc = tt.Scene(env)
    u = np.zeros((32, 2)); u[:8] = (.5, 0.)
    _, rec = tt.advance(sc, tt.initial_state(sc), u, start=0, ticks=ticks)
    return rec


def test_heavier_object_accelerates_less_and_too_much_friction_stalls():
    light, heavy = _push(.2, .1), _push(.8, .1)
    x_l, x_h = light["obj_pos"][:, 0, 0], heavy["obj_pos"][:, 0, 0]
    assert x_l[2] > 1.5*x_h[2] and x_h[2] > .02             # both pushed; the heavy one lags after 0.25 s (a = F/m)
    assert x_l[12] > x_h[12]
    stall = _push(.8, .3)                                    # mu m g = 2.35 N > 2 N: the pusher cannot move it
    assert abs(stall["obj_pos"][12, 0, 0]-stall["obj_pos"][0, 0, 0]) < .015
    # the pusher's impulse on the object per tick: at most the force cap over a tick plus the pusher's own momentum
    for rec in (light, heavy, stall):
        J = np.linalg.norm(rec["impulse"][:, 0, 1, :2], axis=1)
        assert J.max() <= tt.PUSHER_FORCE*tt.PERIOD+tt.PUSHER_MASS*tt.SPEED*.5+1e-9


# —— E9: integration states ——
@pytest.mark.parametrize("family", FAMILIES)
def test_state_size_layout_and_decoding_is_bitwise(family):
    for tid in (3, 1801):
        env = tt.sample_env(tid, family)
        sc, states, rec = tt.trajectory(env, tt.default_actions(tid, env))
        assert sc.state_size == tt.STATE_BASE+tt.STATE_PER_OBJECT*env.n and tt.n_objects(sc.state_size) == env.n
        assert np.array_equal(tt.hidden_from_states(states), tt.padded_hidden(rec), equal_nan=True)
        assert np.array_equal(tt.start_state(sc), states[1])
    for bad in (tt.STATE_BASE+tt.STATE_PER_OBJECT*2+1, tt.STATE_BASE+tt.STATE_PER_OBJECT*5, tt.STATE_BASE):
        with pytest.raises(ValueError):
            tt.n_objects(bad)


def test_variant_trajectory_continues_bitwise(restore):
    s, v = _use("family=ood_mass")
    for tid in (1801, 1803):
        hidden, frames = s.frames(tid)
        whole = s.variant_trajectory(tid, v)
        assert whole.shape[0] == 33
        assert np.array_equal(s.hidden(whole), hidden, equal_nan=True)
        part = s.variant_trajectory(tid, v, start=10, state=whole[10], ticks=6)
        assert np.array_equal(part, whole[10:17])
        assert np.array_equal(s.draw(whole[[0, 9, 32]], tid, v, ticks=[0, 9, 32]), frames[[0, 9, 32]])
        assert np.array_equal(s.draw(whole, tid, v), frames)


def test_variant_trajectory_takes_other_controls(restore):
    s, v = _use()
    tid = 1801
    own = systems.commanded_controls(tid)
    other = systems.commanded_controls(1802)
    base = s.variant_trajectory(tid, v)
    swapped = s.variant_trajectory(tid, v, controls=other)
    assert np.array_equal(swapped[0], base[0]) and not np.array_equal(swapped[-1], base[-1])
    assert np.array_equal(s.variant_trajectory(tid, v, controls=own), base)


def test_continuation_rejects_bad_calls(restore):
    s, v = _use("family=ood_count")
    whole = s.variant_trajectory(1801, v)
    with pytest.raises(ValueError):
        s.variant_trajectory(1801, variants.Variant(), start=0)            # not the active dataset's knobs
    with pytest.raises(ValueError):
        s.variant_trajectory(1801, v, start=4)                             # start > 0 needs a state
    with pytest.raises(ValueError):
        s.variant_trajectory(1801, v, start=30, state=whole[30], ticks=5)  # past the horizon
    other = tt.Scene(tt.sample_env(1801, "train"))                          # 3 objects, ood_count has 4
    with pytest.raises(ValueError):
        s.variant_trajectory(1801, v, start=0, state=tt.start_state(other))
    with pytest.raises(ValueError):
        s.draw(whole[:5], 1801, v)                                         # partial frames need ticks
    with pytest.raises(ValueError):
        s.draw(whole[:5], 1801, v, ticks=[0, 1])
    with pytest.raises(ValueError):
        s.draw(whole, 1801, variants.Variant())


# —— E9 / D9: readout target ——
def test_planar_target_columns_and_masks():
    tid = next(i for i in range(200) if tt.sample_env(i).n == 2)
    env = tt.sample_env(tid)
    _, states, rec = tt.trajectory(env, tt.default_actions(tid, env))
    h = tt.padded_hidden(rec)
    target, mask = tt.planar_target(h)
    assert target.shape == (34, tt.N_OOD, 4) and mask.shape == (34, tt.N_OOD) and mask.dtype == bool
    assert not mask[:, 2:].any() and np.isnan(target[:, 2:]).all()          # empty slots
    on = mask[:, :2]
    np.testing.assert_array_equal(on, rec["obj_pos"][:, :, 2] > tt.ON_TABLE_Z)
    np.testing.assert_array_equal(target[:, :2, :2][on], rec["obj_pos"][:, :, :2][on])
    np.testing.assert_array_equal(target[:, :2, 2:][on], rec["obj_vel"][:, :, :2][on])
    assert np.isnan(target[:, :2][~on]).all()
    with pytest.raises(ValueError):
        tt.planar_target(h[:, :55])


def test_fallen_objects_are_masked_and_pairing_uses_both():
    found = 0
    for tid in range(1800, 1900):
        ef, et = tt.sample_env(tid, "ood_friction"), tt.sample_env(tid, "train")
        hf = tt.padded_hidden(tt.trajectory(ef, tt.default_actions(tid, ef))[2])
        z = hf[:, 2:13*ef.n:13]
        if not (z[-1] <= 0).any():
            continue
        found += 1
        mask = tt.planar_target(hf)[1]
        assert not mask[-1, :ef.n][z[-1] <= 0].any()
        ht = tt.padded_hidden(tt.trajectory(et, tt.default_actions(tid, et))[2])
        pm = tt.paired_mask(hf, ht, et.m)
        np.testing.assert_array_equal(pm[:, :et.m], mask[:, :et.m] & tt.planar_target(ht)[1][:, :et.m])
        assert not pm[:, et.m:].any()
        if found == 3:
            break
    assert found == 3
    with pytest.raises(ValueError):
        tt.paired_mask(hf, ht, 0)
    # ood_count has objects beyond the paired m: those slots never count, even when both slots hold an object
    tid = next(i for i in range(1800, 1900) if tt.sample_env(i, "train").n == 3)
    ec, et = tt.sample_env(tid, "ood_count"), tt.sample_env(tid, "train")
    hc = tt.padded_hidden(tt.trajectory(ec, tt.default_actions(tid, ec))[2])
    ht = tt.padded_hidden(tt.trajectory(et, tt.default_actions(tid, et))[2])
    assert et.m == 3 and tt.planar_target(hc)[1][:, 3].any()
    pm = tt.paired_mask(hc, hc, et.m)
    assert not pm[:, 3].any() and np.array_equal(pm[:, :3], tt.planar_target(hc)[1][:, :3])


def test_with_planar_replaces_only_the_planar_state():
    tid = 1805
    env = tt.sample_env(tid)
    sc, states, rec = tt.trajectory(env, tt.default_actions(tid, env))
    s = states[12]
    h = tt.hidden_from_states(s[None])[0]
    truth = np.stack([np.r_[h[13*i:13*i+2], h[13*i+7:13*i+9]] for i in range(env.n)])
    assert np.array_equal(tt.with_planar(sc, s, truth), s)                 # the true planar state is the identity
    moved = truth.copy(); moved[0] += (.01, -.02, .1, .05)
    r = tt.with_planar(sc, s, moved)
    hr = tt.hidden_from_states(r[None])[0]
    np.testing.assert_array_equal(hr[0:2], moved[0, :2]); np.testing.assert_array_equal(hr[7:9], moved[0, 2:])
    np.testing.assert_array_equal(hr[2:7], h[2:7])                         # height and orientation stay true
    np.testing.assert_array_equal(hr[9:13], h[9:13])                       # vertical and angular velocity stay true
    np.testing.assert_array_equal(hr[13:], h[13:])                         # other objects and the pusher stay true
    diff = np.flatnonzero(r != s)
    assert set(diff) <= {1+sc.qadr[0], 2+sc.qadr[0], 1+sc.model.nq+sc.vadr[0], 2+sc.model.nq+sc.vadr[0]}
    keep = truth.copy(); keep[1] = np.nan
    assert np.array_equal(tt.with_planar(sc, s, keep), s)                  # NaN rows keep the truth
    p = tt.with_planar(sc, s, truth, pusher=(.1, -.1, .2, 0.))
    np.testing.assert_array_equal(tt.hidden_from_states(p[None])[0][52:], (.1, -.1, .2, 0.))
    for bad in (truth[:1], np.where(np.arange(4) == 0, np.nan, truth)):
        with pytest.raises(ValueError):
            tt.with_planar(sc, s, bad)
    with pytest.raises(ValueError):
        tt.with_planar(sc, s, truth, pusher=(0., 0.))


# —— TT3-fix1（Codex TT3 审核）——
def test_control_period_per_system():
    """#1：一个 tick 的秒数，tabletop 0.125 s，其余场景 0.25 s；缓存读出按 manifest 的 system 取（v6 缓存没有 system）。"""
    from po_jepa.runtime import cache
    for name in datasets.SYSTEMS:
        assert systems.control_period(name) == (.125 if name == "tabletop" else .25)
    assert cache._period(dict(system="tabletop")) == .125 and cache._period({}) == .25
    assert cache._period(dict(system="pendulum")) == .25
    good = "a"*64
    assert variants.tubelet_record(good) == dict(
        mode="pair", clip=variants.PAIR_CLIP, prev_offset_ticks=-1, prev_offset_seconds=-.25, preprocess=variants.PAIR_PREPROCESS,
        first_prev=dict(tick=-1, time_seconds=-.25, image_sha256=good))                # 其余场景逐字节不变
    r = variants.tubelet_record(good, .125)
    assert r["prev_offset_seconds"] == -.125 and r["first_prev"]["time_seconds"] == -.125


def test_cache_window_times_follow_the_period():
    """#1：读缓存窗口时，动作段换成内部周期后与 tick 编号相同（0.125 s 与 0.25 s 两种周期给出同一个控制表示）。"""
    from po_jepa.runtime import cache
    _use()
    ctl = systems.commanded_controls(1801)
    m = dict(trajectory_id=1801, system="tabletop", controls=dict(
        starts_ticks=ctl.starts_ticks.tolist(), ends_ticks=ctl.ends_ticks.tolist(), values=ctl.values.tolist(),
        units="simulation_position_per_second"))
    a = cache._window_controls(m, 4, 8., "cpu")
    b = cache._window_controls(dict(m, system="double_well"), 4, 8., "cpu")
    assert a.control_spec.control_period_seconds == .125 and b.control_spec.control_period_seconds == .25
    for name in ("starts", "ends", "duration"):
        assert np.array_equal(getattr(a, name).numpy(), getattr(b, name).numpy())


def test_gravity_is_restored_when_settling_fails(monkeypatch):
    """#5：沉降时出错也要恢复倾斜后的重力，缓存里的 Scene 不能留着竖直重力。"""
    tid = next(i for i in range(300) if "tilt" in tt.sample_env(i).switches)
    sc = tt.Scene(tt.sample_env(tid))
    g = sc.model.opt.gravity.copy()
    assert abs(g[0])+abs(g[1]) > 0

    def boom(*a, **k):
        raise FloatingPointError("injected")
    monkeypatch.setattr(tt, "_check_sane", boom)
    with pytest.raises(FloatingPointError):
        tt.initial_state(sc)
    assert np.array_equal(sc.model.opt.gravity, g)


def test_only_family_and_tubelet_parse_for_tabletop():
    """#6：显式写默认值（fps=4、gain=1）也按名字拒绝。"""
    for text in ("fps=4", "gain=1", "horizon=32", "tubelet=pair,gain=1"):
        with pytest.raises(ValueError, match="tabletop 只接调节项"):
            variants.parse("tabletop", text)
    assert variants.parse("tabletop", "family=ood_mass,tubelet=pair").family == "ood_mass"
    assert variants.parse("double_well", "gain=1") == variants.Variant()        # 其他场景照旧


def test_probe_tool_refuses_tabletop(tmp_path):
    """#4：动作探针在读特征、建模型之前拒绝 tabletop。"""
    import subprocess
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/probe_actions.py"), "--system", "tabletop", "--trajectories",
                        "2000", "--output", str(tmp_path/"o"), "--fake-encoder", "--device", "cpu"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "tabletop 的动作探针没接" in r.stderr

"""TT1: MuJoCo tabletop sandbox (po_jepa.tabletop, tools/tabletop_calibrate.py). Spec: docs/segments/TT1.md.

Needs the optional dependency mujoco (pip install -e .[tabletop]); rendering needs an OpenGL backend (MUJOCO_GL=egl
on headless Linux, set here if unset). Analytic references are written out as numbers, not taken from the code."""
import dataclasses
import math
import os
import pathlib
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")   # headless Linux only; Windows and macOS use the default backend (Codex TT1 F4)
mujoco = pytest.importorskip("mujoco")

from po_jepa import tabletop as tt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
import tabletop_calibrate as cal  # noqa: E402


@pytest.fixture(scope="module")
def checks():
    return cal.physics_checks()


# —— constants and conventions ——
def test_time_and_frame_convention_constants():
    assert (tt.TICKS, tt.PERIOD, tt.FRAMES, tt.SIZE) == (32, .125, 34, 256)     # TT3: 8 frames/s
    assert tt.SUBSTEPS*tt.DT == pytest.approx(.125, abs=1e-12)
    assert tt.SYSTEM_INDEX == 12
    e = np.random.SeedSequence([1703, 1012, 7, 13]).entropy
    assert np.array_equal(tt.rng(7, 13).random(3),
                          np.random.Generator(np.random.PCG64(np.random.SeedSequence(e))).random(3))


def test_trajectory_frames_times_and_pre_run():
    env = tt.sample_env(3, "train")
    u = tt.default_actions(3, env)
    scene, states, rec = tt.trajectory(env, u)
    assert states.shape == (34, scene.state_size)
    np.testing.assert_allclose(rec["time"], np.arange(-1, 33)*.125, atol=1e-9)
    # pre-run tick: zero command, so the pusher does not move unless an object hits it
    assert np.allclose(rec["pusher_pos"][0], env.pusher)
    hit = [o for o in rec["contact_onsets"] if o[0] == -1 and env.n in o[2:]]
    if not hit:
        assert np.allclose(rec["pusher_pos"][1], env.pusher, atol=1e-6)
    assert tt.hidden(rec).shape == (34, 13*env.n+4)
    assert rec["impulse"].shape == (33, env.n+4, env.n+4, 3)


def test_generate_is_deterministic_and_renders_uint8():
    a = tt.generate(11, "train")
    b = tt.generate(11, "train")
    assert np.array_equal(a[2], b[2])
    assert a[4].shape == (34, 256, 256, 3) and a[4].dtype == np.uint8
    assert np.array_equal(a[4], b[4])
    assert len(np.unique(a[4].reshape(-1, 3), axis=0)) > 20


def test_continuation_from_any_tick_equals_the_full_trajectory():
    env = tt.sample_env(5, "train")
    u = tt.default_actions(5, env)
    scene, states, rec = tt.trajectory(env, u)
    for start in (0, 9, 31):
        part, prec = tt.advance(scene, states[start+1], u, start=start, ticks=32-start)
        assert np.array_equal(part, states[start+1:])
        assert np.array_equal(prec["obj_pos"], rec["obj_pos"][start+1:])
        assert np.array_equal(prec["impulse"], rec["impulse"][start+1:])
    # a counterfactual (other actions from tick 9) changes the future but not the past
    v = u.copy(); v[9:] = -u[9:]
    cf, _ = tt.advance(scene, states[10], v, start=9)
    assert np.array_equal(cf[0], states[10]) and not np.array_equal(cf[-1], states[-1])


def test_advance_rejects_bad_windows():
    env = tt.sample_env(0)
    scene = tt.Scene(env)
    s0 = tt.initial_state(scene)
    u = np.zeros((32, 2))
    for start, ticks in ((-2, 1), (0, 33), (31, 2), (1.0, 1)):
        with pytest.raises(ValueError):
            tt.advance(scene, s0, u, start=start, ticks=ticks)
    with pytest.raises(ValueError):
        tt.advance(scene, s0, np.full((32, 2), np.nan))


# —— camera: rendered object positions follow the ground truth frame by frame ——
def _project(p):
    el = math.radians(60.)
    cam = np.array([0., -1.6*math.cos(el), 1.6*math.sin(el)])
    x, y = np.array([1., 0., 0.]), np.array([0., math.sin(el), math.cos(el)])
    z = np.cross(x, y)
    q = p-cam
    xc, yc, zc = q@x, q@y, -(q@z)
    f = 128/math.tan(math.radians(20.))
    return 128-f*yc/zc, 128+f*xc/zc            # (row, column)


def test_rendered_objects_sit_at_the_projected_ground_truth():
    env = tt.sample_env(2, "train")
    env = dataclasses.replace(env, colors=tuple((1., 0., 0., 1.) if i == 0 else (0., 0., 1., 1.) for i in range(env.n)),
                              table_texture="plain", table_rgb=((.3, .3, .3), (.3, .3, .3)))
    u = tt.default_actions(2, env)
    scene, states, rec = tt.trajectory(env, u)
    r = tt.Renderer(scene)
    frames = r.frames(states)
    r.close()
    checked = 0
    for f in range(0, 34, 3):
        img = frames[f].astype(float)
        mask = (img[..., 0] > 120) & (img[..., 1] < 60) & (img[..., 2] < 60)
        if mask.sum() < 15 or rec["obj_pos"][f, 0, 2] < 0:
            continue
        rows, cols = np.nonzero(mask)
        pr, pc = _project(rec["obj_pos"][f, 0])
        assert abs(rows.mean()-pr) < 4 and abs(cols.mean()-pc) < 4, (f, rows.mean(), cols.mean(), pr, pc)
        checked += 1
    assert checked >= 8


# —— physics against analytic values ——
@pytest.mark.parametrize("name, analytic, tol", [
    ("slide_stop_distance", .8**2/(2*.3*9.81), .02),        # v0^2 / (2 mu g)
    ("incline_acceleration", 9.81*(math.sin(math.radians(5))-.05*math.cos(math.radians(5))), .05),
    ("rolling_deceleration", .002*9.81/(.04*1.4), .03),      # rho g / (r (1 + 2/5))
    ("collision_momentum", .2*.6, 1e-9),
    ("collision_restitution", math.sqrt(.6*.4), .05),     # TT3 (DT 1.25 ms): 0.467, 4.7% low (DT 2 ms: within 3%)
    ("spring_period", 2*math.pi/math.sqrt(6/(.2*.3/.5)), .01),
    ("pusher_velocity", .4, 1e-3),
    ("restitution_round_trip", .55, .01),
])
def test_physics_matches_analytic(checks, name, analytic, tol):
    assert checks[name]["analytic"] == pytest.approx(analytic, rel=1e-12)
    assert checks[name]["simulated"] == pytest.approx(analytic, rel=tol)


def test_static_friction_holds_on_a_gentle_incline(checks):
    assert checks["incline_static_creep_m"]["simulated"] < 1e-3


def test_restitution_table_is_monotone_and_reproduces():
    z, e = np.array(tt.RESTITUTION_TABLE).T
    assert np.all(np.diff(z) > 0) and np.all(np.diff(e) < 0)
    assert e[-1] < tt.RESTITUTION_RANGE[0] and e[0] > tt.RESTITUTION_RANGE[1]
    for k in (4, 8, 10):
        assert cal.measure_restitution(z[k]) == pytest.approx(e[k], abs=2e-3)
    assert tt.dampratio_for(e[4]) == pytest.approx(z[4], abs=1e-9)                 # the table's own entry (z = 0.1)
    assert tt.dampratio_for(.5*(e[4]+e[5])) == pytest.approx(.5*(z[4]+z[5]), abs=1e-9)   # linear in between


def test_momentum_balance_and_third_law_from_the_records():
    """m dv over every tick = contact impulses + spring impulse + m g dt; contact impulses are antisymmetric."""
    for tid in (0, 4):                     # 0 has a spring, 4 has tilt and a stack
        env = tt.sample_env(tid, "train")
        scene, states, rec = tt.trajectory(env, tt.default_actions(tid, env))
        n = env.n
        m = scene.mass[:, None]
        dp = m[None]*np.diff(rec["obj_vel"], axis=0)
        J = rec["impulse"][:, :n].sum(2)+rec["spring_impulse"]+(m*env.gravity())[None]*tt.PERIOD
        assert np.abs(dp-J).max() < 1e-9*max(1., np.abs(dp).max())
        I = rec["impulse"]
        assert np.array_equal(I, -I.transpose(0, 2, 1, 3))
        assert np.all(I[:, np.arange(n+4), np.arange(n+4)] == 0)


def test_energy_balance_dissipates():
    """work by the pusher - change of mechanical energy = dissipation >= 0 up to the soft-contact store (1e-3 J)."""
    for tid in (1, 2, 7):
        env = tt.sample_env(tid, "train")
        _, _, rec = tt.trajectory(env, tt.default_actions(tid, env))
        E = rec["ke_trans"].sum(1)+rec["ke_rot"].sum(1)+rec["pe_grav"].sum(1)+rec["pe_spring"]
        diss = rec["pusher_work"].sum(1)-np.diff(E)
        assert diss.min() > -1e-3


# —— families and held-out combinations ——
def test_allowed_combos():
    train = tt.allowed_combos("train")
    held = tt.allowed_combos("ood_pair")
    assert len(train) == 9 and len(held) == 7 and not set(train) & set(held)
    for c in train:
        assert not ({"spring", "tilt"} <= set(c) or {"stack", "rim"} <= set(c))
    for c in held:
        assert {"spring", "tilt"} <= set(c) or {"stack", "rim"} <= set(c)
    for s in tt.SWITCHES:
        assert (s,) in train
    for a, b in [("spring", "stack"), ("spring", "rim"), ("tilt", "stack"), ("tilt", "rim")]:
        assert tuple(x for x in tt.SWITCHES if x in (a, b)) in train
    for f in ("ood_count", "ood_mass", "ood_friction"):
        assert tt.allowed_combos(f) == train
    with pytest.raises(ValueError):
        tt.allowed_combos("test")


@pytest.fixture(scope="module")
def envs():
    return {f: [tt.sample_env(i, f) for i in range(150)] for f in tt.FAMILIES}


def test_family_factors(envs):
    for f, es in envs.items():
        for e in es:
            pairs = {"spring", "tilt"} <= set(e.switches) or {"stack", "rim"} <= set(e.switches)
            assert pairs == (f == "ood_pair")
            if f == "ood_count":
                assert e.n == 4
            elif "spring" in e.switches and "stack" in e.switches:
                assert e.n == 3
            else:
                assert e.n in (2, 3)
            ratios = np.array([o.mass for o in e.objects])/.2
            if f == "ood_mass":
                assert np.sum(ratios == 4.) == 1 and np.all((ratios == 4.) | ((ratios >= 1) & (ratios <= 2)))
            else:
                assert np.all((ratios >= 1) & (ratios <= 2))
            mus = np.array([o.mu for o in e.objects])
            lo, hi = (.02, .06) if f == "ood_friction" else (.1, .5)
            if f == "ood_mass":                              # TT4: the r = 4 object's mu lies in [0.1, 0.25]
                h = int(np.argmax(ratios))
                assert .1 <= mus[h] <= .25
            assert np.all((mus >= lo) & (mus <= hi))
            assert all(.3 <= o.restitution <= .8 for o in e.objects)
            if "tilt" in e.switches:
                assert math.radians(2) <= e.tilt <= math.radians(5)
            else:
                assert e.tilt == 0 and np.allclose(e.gravity(), [0, 0, -9.81])
            if "stack" in e.switches:
                b, t = e.stack
                assert (b, t) == (e.m-2, e.m-1) and e.objects[b].shape == "box"
                assert e.objects[t].pos[2] == pytest.approx(2*e.objects[b].half_height+e.objects[t].half_height)
            if "spring" in e.switches:
                assert 3 <= e.spring_k <= 12
                p0, p1 = e.objects[0].pos, e.objects[1].pos
                assert e.spring_rest == pytest.approx(math.sqrt(sum((a-b)**2 for a, b in zip(p0, p1))))   # 3-D
    seen = {e.switches for e in envs["train"]}
    assert seen == set(tt.allowed_combos("train"))


def test_single_factor_shift_keeps_the_rest_of_the_environment(envs):
    """ood_mass changes one object's mass and (TT4) that object's mu, ood_friction only the friction of the same trajectory
    id: every other field of the environment and the actions are equal (Codex TT1: compare whole environments, not a
    few fields)."""
    for i in range(60):
        a, b, c = envs["train"][i], envs["ood_mass"][i], envs["ood_friction"][i]
        frictionless = lambda e: dataclasses.replace(e, family="", objects=tuple(dataclasses.replace(o, mu=0.) for o in e.objects))
        h = int(np.argmax([o.mass for o in b.objects]))
        heavy_free = lambda e: dataclasses.replace(e, family="", objects=tuple(
            dataclasses.replace(o, mass=0., mu=0.) if k == h else o for k, o in enumerate(e.objects)))
        assert heavy_free(b) == heavy_free(a) and frictionless(c) == frictionless(a)
        assert sum(x.mass != y.mass for x, y in zip(a.objects, b.objects)) == 1
        assert sum(x.mu != y.mu for x, y in zip(a.objects, b.objects)) <= 1
        assert b.objects[h].mu == pytest.approx(.1+(a.objects[h].mu-.1)*.15/.4, abs=1e-15)
        assert max(o.mass for o in b.objects) == pytest.approx(4*.2)
        assert all(.02 <= o.mu <= .06 for o in c.objects)
        for x in (b, c):
            assert np.array_equal(tt.default_actions(i, x), tt.default_actions(i, a))


def test_count_family_adds_objects_to_the_paired_train_scene(envs):
    """ood_count (Codex TT1 F1): objects 0..m-1 (m = the train n of the id), the pusher, spring, stack, tilt, colours of
    the shared objects and the actions equal those of the train scene of the same id; only objects are added."""
    added = 0
    for i in range(150):
        a, b = envs["train"][i], envs["ood_count"][i]
        assert b.n == 4 and b.m == a.n == a.m and a.n_paired == 0
        assert b.objects[:a.n] == a.objects and b.size_classes[:a.n] == a.size_classes and b.colors[:a.n] == a.colors
        same = dataclasses.replace(b, family="", objects=b.objects[:a.n], size_classes=b.size_classes[:a.n],
                                   colors=b.colors[:a.n], n_paired=0)
        assert same == dataclasses.replace(a, family="")
        assert np.array_equal(tt.default_actions(i, b), tt.default_actions(i, a))
        added += b.n-a.n
    assert added > 150


def test_layout_is_non_overlapping_and_on_the_table(envs):
    for es in envs.values():
        for e in es:
            if e.stack:                                      # a stack top clears every object but its bottom (F3)
                b, t = e.stack
                for j in range(e.n):
                    if j not in e.stack:
                        p, q = e.objects[t], e.objects[j]
                        assert math.hypot(p.pos[0]-q.pos[0], p.pos[1]-q.pos[1]) > p.footprint+q.footprint+.02
            pair = {0, 1} if e.cell_pair else set()
            placed = [i for i in range(e.n) if not (e.stack and i == e.stack[1])]
            for i in placed:
                lim = .33 if i in pair else .28
                assert max(abs(e.objects[i].pos[0]), abs(e.objects[i].pos[1])) <= lim
                assert math.hypot(e.pusher[0]-e.objects[i].pos[0], e.pusher[1]-e.objects[i].pos[1]) > \
                    e.objects[i].footprint+tt.PUSHER_RADIUS+.02
                for j in placed:
                    if i < j and not {i, j} == pair:
                        a, b = e.objects[i], e.objects[j]
                        assert math.hypot(a.pos[0]-b.pos[0], a.pos[1]-b.pos[1]) > a.footprint+b.footprint+.02


def test_size_classes_and_cell_pair(envs):
    """horizontal half extent per class (m): small 0.018-0.03, cell 0.065-0.08, large 0.11-0.14; at most two large;
    a cell pair is two small objects with the same yaw whose faces are 0.5 mm apart along their common x axis."""
    ranges = {"small": (.018, .03), "cell": (.065, .08), "large": (.11, .14)}
    seen, pairs = set(), 0
    for es in envs.values():
        for e in es:
            assert len(e.size_classes) == e.n and sum(c == "large" for c in e.size_classes) <= 2
            if e.stack:
                assert "large" not in [e.size_classes[i] for i in e.stack]
            for o, c in zip(e.objects, e.size_classes):
                lo, hi = ranges[c]
                if o.shape == "box" and c == "small":        # footprint circle in the range: narrow at every yaw (F5)
                    assert lo <= o.footprint <= hi and all(lo/math.sqrt(2) <= x <= hi/math.sqrt(2) for x in o.size[:2])
                else:
                    horiz = o.size[:2] if o.shape == "box" else o.size[:1]
                    assert all(lo <= x <= hi for x in horiz)
                seen.add(c)
            if e.cell_pair:
                pairs += 1
                a, b = e.objects[0], e.objects[1]
                assert e.size_classes[:2] == ("small", "small") and a.yaw == b.yaw and not e.stack
                assert a.vel == b.vel == (0., 0.)
                if pairs <= 40:                              # surface gap from MuJoCo's own distance query (F6)
                    scene = tt.Scene(e)
                    d = mujoco.MjData(scene.model)
                    mujoco.mj_forward(scene.model, d)
                    g0, g1 = (mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, f"obj{k}") for k in (0, 1))
                    assert mujoco.mj_geomDistance(scene.model, d, g0, g1, .01, None) == pytest.approx(.0005, abs=1e-7)
                assert (b.pos[0]-a.pos[0])*math.sin(a.yaw) == pytest.approx((b.pos[1]-a.pos[1])*math.cos(a.yaw), abs=1e-12)
    assert seen == {"small", "cell", "large"} and 60 < pairs < 250


def test_rendered_width_follows_the_size_class():
    """rendered width at the table centre: small < 16 px (half a 32-px cell) also for the widest small box turned by
    45 degrees (F5), cell 26-38 px, large > 44 px (spheres)."""
    widths = {}
    s = .03/math.sqrt(2)
    for cls, shape, size in (("small", "sphere", (.025,)), ("small_box", "box", (s, s, .03)), ("cell", "sphere", (.072,)),
                             ("large", "sphere", (.125,))):
        env = cal.env_of(cal.obj(shape, size=size, pos=(0., 0., size[-1]), yaw=math.pi/4))
        env = dataclasses.replace(env, colors=((1., 0., 0., 1.),), table_texture="plain", table_rgb=((.3, .3, .3), (.3, .3, .3)))
        scene = tt.Scene(env)
        rend = tt.Renderer(scene)
        img = rend.frames([tt.initial_state(scene)])[0].astype(float)
        rend.close()
        cols = np.nonzero(((img[..., 0] > 100) & (img[..., 1] < 70)).any(axis=0))[0]
        widths[cls] = cols.max()-cols.min()+1
    assert widths["small"] < 16 and 12 < widths["small_box"] < 16 and 26 <= widths["cell"] <= 38 and widths["large"] > 44, widths


def test_appearance_does_not_change_physics():
    env = tt.sample_env(8, "train")
    u = tt.default_actions(8, env)
    other = dataclasses.replace(env, colors=tuple((.1, .9, .2, 1.) for _ in env.objects), table_texture="checker",
                                table_rgb=((.5, .5, .5), (.2, .2, .2)))
    _, s1, _ = tt.trajectory(env, u)
    _, s2, _ = tt.trajectory(other, u)
    assert np.array_equal(s1, s2)


def test_appearance_is_uncorrelated_with_physics(envs):
    hue, mass, mu = [], [], []
    for e in envs["train"]:
        for o, c in zip(e.objects, e.colors):
            hue.append(max(c[:3])-min(c[:3])); mass.append(o.mass); mu.append(o.mu)
    assert abs(np.corrcoef(hue, mass)[0, 1]) < .15 and abs(np.corrcoef(hue, mu)[0, 1]) < .15


# —— contact rules and actions ——
def test_pair_rules_examples():
    o1 = cal.obj("box", (.04, .04, .04), mu=.2, roll=.001, e=.5)
    o2 = cal.obj("sphere", (.04,), mu=.8, roll=.002, e=.8, pos=(.2, 0, .04))
    env = cal.env_of(o1, o2, switches=("rim",))
    rules = {(p["geom1"], p["geom2"]): p for p in tt.pair_rules(env)}
    assert len(rules) == 2*6+1+2
    oo = rules[("obj0", "obj1")]
    assert oo["mu"] == pytest.approx(.4) and oo["restitution"] == pytest.approx(math.sqrt(.4)) and oo["condim"] == 3
    t = rules[("table", "obj1")]
    assert (t["mu"], t["roll"], t["condim"], t["restitution"]) == (.8, .002, 6, .8)
    r = rules[("rim2", "obj0")]
    assert (r["roll"], r["condim"]) == (0., 3)
    p = rules[("pusher", "obj1")]
    assert (p["mu"], p["restitution"]) == (.2, .8)
    zero = cal.env_of(cal.obj(mu=0., roll=0.))
    assert {p["condim"] for p in tt.pair_rules(zero) if p["geom1"] != "pusher"} == {1}
    assert tt.solref(.1) == (-62500., -50.)


def test_default_actions():
    for tid in range(40):
        env = tt.sample_env(tid)
        u = tt.default_actions(tid, env)
        assert u.shape == (32, 2) and np.all(np.abs(u) <= .5)
        assert np.array_equal(u, tt.default_actions(tid, env))
        changes = np.nonzero(np.any(np.diff(u, axis=0) != 0, axis=1))[0]+1
        bounds = np.concatenate([[0], changes, [32]])
        # piecewise constant on segments of length 1, 4 or 8 (merged segments are sums of these; last one cut)
        assert np.all(np.diff(bounds) >= 1)


def test_seek_segments_reach_objects():
    """open-loop seeking makes contact-rich data: most trajectories touch an object with the pusher."""
    hits = 0
    for tid in range(12):
        env = tt.sample_env(tid)
        _, _, rec = tt.trajectory(env, tt.default_actions(tid, env))
        on = rec["contact_onsets"]
        hits += bool(np.any((on[:, 2] < env.n) & (on[:, 3] == env.n)))
    assert hits >= 8


def test_free_pusher_moves_at_speed_times_action():
    """v_cmd = 0.8 m/s per action unit: a free pusher reaches it within a tick."""
    env = cal.env_of(cal.obj(pos=(.3, .3, .04)))
    env = dataclasses.replace(env, pusher=(-.3, -.3))
    u = np.zeros((32, 2)); u[:4] = (.25, -.125)
    scene = tt.Scene(env)
    _, rec = tt.advance(scene, tt.initial_state(scene), u, start=0, ticks=4)
    np.testing.assert_allclose(rec["pusher_vel"][2], (.2, -.1), atol=1e-6)
    np.testing.assert_allclose(rec["pusher_pos"][4]-rec["pusher_pos"][0], (.1, -.05), atol=5e-3)   # 4 ticks of 0.125 s


def test_spring_joins_objects_0_and_1():
    tid = next(i for i in range(200) if {"spring", "stack"} <= set(tt.sample_env(i).switches))
    env = tt.sample_env(tid)
    assert env.n == 3
    scene, _, rec = tt.trajectory(env, tt.default_actions(tid, env))
    d = scene.data()
    scene.set_state(d, tt.initial_state(scene))
    a, b = d.xpos[scene.body[0]], d.xpos[scene.body[1]]
    assert d.ten_length[scene.spring] == pytest.approx(np.linalg.norm(a-b), abs=1e-9)
    assert np.all(rec["spring_impulse"][:, 2:] == 0) and np.any(rec["spring_impulse"][:, :2] != 0)


def test_kinetic_energy_matches_mujoco():
    """ke_trans + ke_rot of the objects + pusher kinetic energy = MuJoCo's own kinetic energy (mjENBL_ENERGY)."""
    tid = next(i for i in range(50) if any(o.shape == "box" for o in tt.sample_env(i).objects))
    env = tt.sample_env(tid)
    scene, states, rec = tt.trajectory(env, tt.default_actions(tid, env))
    scene.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    d = scene.data()
    for f in (5, 15, 25):
        scene.set_state(d, states[f])
        mujoco.mj_energyVel(scene.model, d)
        ours = rec["ke_trans"][f].sum()+rec["ke_rot"][f].sum()+.5*tt.PUSHER_MASS*np.sum(rec["pusher_vel"][f]**2)
        assert ours == pytest.approx(d.energy[1], rel=1e-9, abs=1e-12)


def test_tick_expansion_of_free_drift():
    """a sphere sliding on a frictionless table: position -> position expansion is 1 (log 0); on the planar state
    (x, T v) the flow is the shear [[1,1],[0,1]], whose largest stretch is (1+sqrt 5)/2 (log 0.4812)."""
    env = cal.env_of(cal.obj(mu=0., roll=0., pos=(-.2, 0., .04), vel=(.3, .1)))
    scene = tt.Scene(env)
    s = tt.initial_state(scene)
    r_full, r_pos = cal.tick_expansion(scene, s, np.zeros(2), np.random.default_rng(0), k=32)
    assert abs(r_pos) < 1e-4
    assert .44 < r_full <= math.log((1+math.sqrt(5))/2)+1e-4


def test_spring_starts_unstretched():
    """the rest length is the 3-D distance of the attachment sites as placed, so the spring carries no force before
    settling (F2; MuJoCo's own tendon length as the reference); settling moves objects by a few mm at most."""
    seen = 0
    for i in range(200):
        e = tt.sample_env(i, "train")
        if not e.has("spring") or abs(e.objects[0].half_height-e.objects[1].half_height) < .01:
            continue
        scene = tt.Scene(e)
        d = mujoco.MjData(scene.model)                   # model defaults = placed poses
        mujoco.mj_forward(scene.model, d)
        assert d.ten_length[scene.spring] == pytest.approx(e.spring_rest, abs=1e-9)
        scene.set_state(d, tt.initial_state(scene))
        assert abs(d.ten_length[scene.spring]-e.spring_rest) < .01
        seen += 1
        if seen == 4:
            break
    assert seen == 4


def test_invalid_simulation_is_rejected(tmp_path, monkeypatch):
    """a velocity beyond MuJoCo's limit makes it reset the data (finite again, clock back to 0); advance must fail
    instead of recording the reset state (F7). MuJoCo writes MUJOCO_LOG.TXT into the working directory: use a temporary one."""
    monkeypatch.chdir(tmp_path)
    env = cal.env_of(cal.obj(pos=(0., 0., .04)))
    scene = tt.Scene(env)
    s0 = tt.initial_state(scene)
    d = scene.data()
    scene.set_state(d, s0)
    d.qvel[scene.vadr[0]] = 1e11
    bad = scene.get_state(d)
    with pytest.raises(FloatingPointError, match="invalid"):
        tt.advance(scene, bad, np.zeros((32, 2)), start=-1, ticks=1, record=False)
    tt.advance(scene, s0, np.zeros((32, 2)), start=-1, ticks=1, record=False)      # the valid state passes


def test_sanity_check_flags_each_condition():
    """each of the three conditions alone fails the check: a bad-state warning, a non-finite velocity, a clock off."""
    scene = tt.Scene(cal.env_of(cal.obj(pos=(0., 0., .04))))
    d = scene.data()
    scene.set_state(d, tt.initial_state(scene))
    tt._check_sane(scene, d, d.time, "here")                                      # a valid state passes
    with pytest.raises(FloatingPointError, match="mjWARN_BADQACC"):
        d.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number = 1
        tt._check_sane(scene, d, d.time, "here")
    d.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number = 0
    with pytest.raises(FloatingPointError, match="time"):
        tt._check_sane(scene, d, d.time+tt.PERIOD, "here")
    d.qvel[scene.vadr[0]+3] = np.nan
    with pytest.raises(FloatingPointError, match="warnings \\[\\]"):
        tt._check_sane(scene, d, d.time, "here")

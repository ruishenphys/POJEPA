"""DSET2 (physics-learning dataset P2): M3 unequal_collisions (with M3b spin_friction), the two scene-id fields
(generator_scene_id, identifiable_mechanism_id) and the certification-only id block.

Spec v1.1 §3.1, §3.2, §3.8, §4.1 (M3 card), §16; segment notes docs/segments/DSET2.md.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from po_jepa import datasets, systems, variants
from po_jepa.physlaw import adapter, collisions, core, time_index

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import physlaw_scan as scan  # noqa: E402

M = collisions.MODEL
NAME = "unequal_collisions"
KNOBS = "prand=train,spec=1,tubelet=pair"
K = time_index.K_CONTEXT


@pytest.fixture
def use():
    olds = []

    def f(system, knobs=KNOBS, count=2000):
        olds.append(datasets._set_for_tests(datasets.DatasetSpec(system, count, knobs)))
        return systems.get()
    yield f
    for o in reversed(olds):
        datasets._set_for_tests(o)


def acts(tid, horizon=32):
    return core.expand(*core.commanded(NAME, tid, horizon), horizon)


def manual(scene, x0, v0, radii, omega0=None, tid=0, **params):
    """A hand-built setup: unit masses, elastic, frictionless unless overridden."""
    n = len(x0)
    p = {**{f"m{i}": 1. for i in range(5)}, "loss": 0., "mu_t": 0., **params}
    geo = {"scene": scene, "n": n, "radii": np.asarray(radii, dtype=np.float64), "x0": np.asarray(x0, dtype=np.float64),
           "v0": np.asarray(v0, dtype=np.float64), "theta0": np.zeros(n),
           "omega0": np.zeros(n) if omega0 is None else np.asarray(omega0, dtype=np.float64), "aims": [], "attempts": 0}
    return core.Setup(NAME, tid, p, {"mode": "train", **M.scene_ids_of(geo, p)}, geo, core.appearance(NAME, tid, n, "main"))


def run(setup, ticks, u=(0., 0.), record=None):
    y = M.initial(setup); out = [y]
    for t in range(ticks):
        y = M.tick(y, np.asarray(u, dtype=np.float64), setup, record=record, tick_index=t)
        out.append(y)
    return np.stack(out)


def first_collision(tid, mode="train", shape=None):
    s = M.setup(tid, mode, shape)
    rec = {}
    M.trajectory(s, acts(tid), record=rec)
    return s, next((e for e in rec["events"] if e[1] == "collision"), None), rec["events"]


# ———————————————————— registration ————————————————————

def test_registered_as_the_third_law_system(use):
    assert core.IMPLEMENTED == ("oscillator_net", "forced_bodies", NAME) == datasets.LAW_SYSTEMS
    assert datasets.SYSTEMS.index(NAME) == core.SYSTEM_INDEX[NAME] == 15
    assert core.entropy(NAME, 7, 0) == [1703, 1015, 7, 0]
    assert core.model(NAME) is M and M.encoding == "pair" and core.PHYSICAL_TICK_SECONDS[NAME] > 0
    reg = systems.REGISTRY[NAME]
    assert isinstance(reg, systems.LawSystem) and reg.state_dim == 6*M.NMAX == 30
    spec = datasets.parse(f"{NAME}~prand=train,shape=many_disc,spec=1,tubelet=pair:2000")
    assert spec.knobs.shape == "many_disc"
    for bad in (f"{NAME}~prand=train,spec=1,shape=quad:2000", f"{NAME}~prand=train,spec=1:8000", f"{NAME}:2000",
                f"{NAME}~prand=train,spec=1,gain=2:2000"):
        with pytest.raises(ValueError):
            datasets.parse(bad)
    assert NAME in variants.PARAMS and NAME in variants.LAW_SYSTEMS


def test_pipeline_frames_hidden_layout_and_continuation(use):
    s = use(NAME)
    for tid in (0, 1, 2, 5, 1803):           # ids 0, 1, 2, 5 cover the four training scenes
        assert M.setup(tid).geometry["scene"] == {0: "two_disc", 1: "three_disc", 2: "spin_friction", 5: "wall_return"}.get(tid, "two_disc")
        setup = M.setup(tid)
        n = M.n_of(setup)
        hid, fr = s.frames(tid)
        assert hid.shape == (33, 30) and fr.shape == (33, 256, 256, 3) and fr.dtype == np.uint8
        hp, fp = s.frames_with_prev(tid)
        assert hp.shape == (34, 30) and np.array_equal(hp[1:], hid, equal_nan=True) and np.array_equal(fp[1:], fr)
        st = M.trajectory(setup, acts(tid))
        # layout: positions, velocities (2 NMAX each), orientations, spins (NMAX each); empty slots NaN
        assert np.array_equal(hid[:, :2*n], st[1:, :2*n]) and np.isnan(hid[:, 2*n:10]).all()
        assert np.array_equal(hid[:, 10:10+2*n], st[1:, 2*n:4*n]) and np.isnan(hid[:, 10+2*n:20]).all()
        assert np.array_equal(hid[:, 20:20+n], st[1:, 4*n+2:5*n+2]) and np.array_equal(hid[:, 25:25+n], st[1:, 5*n+2:])
        assert np.isnan(hid[:, 20+n:25]).all() and np.isnan(hid[:, 25+n:]).all()
        assert np.array_equal(s.hidden(st[1:]), hid, equal_nan=True)
        full = s.variant_trajectory(tid, datasets.active().knobs)
        assert np.array_equal(full, st[1:])
        part = s.variant_trajectory(tid, datasets.active().knobs, start=11, state=full[11], ticks=15)
        assert np.array_equal(part, full[11:27])                 # bit-identical continuation across collisions
        assert np.array_equal(s.reference_trajectory(tid), hid, equal_nan=True)
    assert {M.setup(t).geometry["scene"] for t in range(12)} == set(collisions.TRAIN_SCENES)
    use(NAME, "prand=train,shape=many_disc,spec=1,tubelet=pair")
    hid, fr = systems.get().frames(5)
    assert M.setup(5, shape="many_disc").geometry["n"] in (4, 5) and np.isfinite(hid[:, :8]).all()


def test_dataset_ids_stop_at_2000_and_certification_block_is_separate(use):
    assert core.CERTIFICATION_IDS == range(2000, 4000)
    assert core.split_of(1999) == "test" and core.split_of(2000) == "certification" and core.split_of(3999) == "certification"
    for bad in (4000, -1, 2000.):
        with pytest.raises(ValueError):
            core.split_of(bad)
    core.assert_certification_ids(range(2000, 2400))
    for bad in ([1999], [0, 2000], [4000], [2000.5], ["2000"], [2000.], [True]):     # strict integers, like split_of
        with pytest.raises(AssertionError):
            core.assert_certification_ids(bad)
    with pytest.raises(AssertionError):
        core.assert_training_mix([0, 2000])                       # a certification id is never a training id
    with pytest.raises(AssertionError):
        core.Piece(2000, "violation", "test")
    assert core.Piece(2000, "symmetry", "certification").split == "certification"
    with pytest.raises(AssertionError):
        core.assert_test_pieces([core.Piece(2000, "symmetry", "certification")])
    for name in core.IMPLEMENTED:                                # every law dataset has exactly ids 0..1999
        with pytest.raises(ValueError):
            datasets.parse(f"{name}~{KNOBS}:8000")
        assert datasets.parse(f"{name}~{KNOBS}:2000").count == 2000
    # the generator itself is defined on the block (same streams, keyed by the id)
    a, b = M.setup(2000), M.setup(0)
    assert a.trajectory_id == 2000 and not np.array_equal(a.geometry["x0"], b.geometry["x0"])


def test_scene_id_fields_on_every_law_system():
    assert core.SCENE_ID_FIELDS == ("generator_scene_id", "identifiable_mechanism_id")
    for tid in range(12):
        s = M.setup(tid)
        ids = M.scene_ids(s)
        assert ids == {k: f"{NAME}/{s.geometry['scene']}" for k in core.SCENE_ID_FIELDS} == {k: s.meta[k] for k in core.SCENE_ID_FIELDS}
        tr = M.truth(s, acts(tid))
        assert tr["generator_scene_id"] == ids["generator_scene_id"] and tr["identifiable_mechanism_id"] == ids["identifiable_mechanism_id"]
    assert M.setup(3, shape="many_disc").meta["generator_scene_id"] == f"{NAME}/many_disc"
    osc, forced = core.model("oscillator_net"), core.model("forced_bodies")
    seen = set()
    for tid in range(40):
        s = osc.setup(tid)
        seen.add(s.meta["generator_scene_id"])
        assert s.meta["generator_scene_id"] == s.meta["identifiable_mechanism_id"] and s.meta["generator_scene_id"].startswith("oscillator_net/")
    assert seen == {"oscillator_net/dumbbell", "oscillator_net/triangle"}
    assert osc.setup(0, shape="pentagon").meta["generator_scene_id"] == "oscillator_net/pentagon"
    modes, single = set(), 0
    for tid in range(80):
        s = forced.setup(tid)
        gen, mech = s.meta["generator_scene_id"], s.meta["identifiable_mechanism_id"]
        modes.add(gen)
        if forced.n_of(s) < 2:          # one body cannot tell the hidden force class apart: its own mechanism class
            single += 1
            assert mech == "forced_bodies/single_body" and gen != mech
        else:
            assert mech == gen
    assert modes == {"forced_bodies/push0", "forced_bodies/uniform", "forced_bodies/gravity"} and single > 0
    rec = core.Certification(NAME, "log_r1", "param", scene=f"{NAME}/two_disc").record()
    assert rec["generator_scene_id"] == f"{NAME}/two_disc"
    assert "generator_scene_id" not in core.Certification(NAME, "log_r1", "param").record()


# ———————————————————— streams and coefficients ————————————————————

def test_geometry_uses_stream_0_only_and_no_coefficient():
    for tid in (0, 4, 77, 1803):
        a, b, c = M.setup(tid), M.setup(tid, "extrap"), M.setup(tid, params={"m0": 3., "loss": .5, "mu_t": .2})
        for k in ("x0", "v0", "radii", "theta0", "omega0"):
            assert np.array_equal(a.geometry[k], b.geometry[k]) and np.array_equal(a.geometry[k], c.geometry[k])
        assert a.geometry["scene"] == b.geometry["scene"]
        assert all(np.array_equal(a.appearance[k], b.appearance[k]) for k in a.appearance)
        assert a.params != b.params and c.meta["override"] == ("loss", "m0", "mu_t")
        g = core.rng(NAME, tid, core.STREAM_INIT)                 # stream 0, fixed order: two coins, then the radii
        g.random(2)
        assert np.array_equal(g.uniform(*collisions.RADII, 5)[:a.geometry["n"]], a.geometry["radii"])
        gp = core.rng(NAME, tid, core.STREAM_PARAM)               # stream 16: the first block gives the masses
        q = gp.random((7, 2))[:, 0]
        if "override" not in a.meta and a.params["m0"] == M.COEFS["m0"].value(float(q[0])):
            assert a.params["m1"] == M.COEFS["m1"].value(float(q[1]))
    assert sum(M.setup(t).params["m0"] == M.COEFS["m0"].value(float(core.rng(NAME, t, core.STREAM_PARAM).random((7, 2))[0, 0]))
               for t in range(40)) >= 30                          # most ids accept the first block (no combo corner)
    # worlds: ids of one world share the coefficients, not the initial values
    a, b = M.setup(3, worlds=16), M.setup(3+16, worlds=16)
    assert a.params == b.params and not np.array_equal(a.geometry["x0"], b.geometry["x0"])
    # the many_disc scene of an id keeps the id's radii and contact time draws (fixed consumption order)
    tid = next(t for t in range(8, 40) if M.setup(t).geometry["scene"] != "wall_return")
    a, b = M.setup(tid), M.setup(tid, shape="many_disc")
    assert np.array_equal(a.geometry["radii"], b.geometry["radii"][:a.geometry["n"]])
    assert a.geometry["aims"][0]["t_c"] == b.geometry["aims"][0]["t_c"]
    assert a.geometry["aims"][0]["b_over_R"] == b.geometry["aims"][0]["b_over_R"]
    with pytest.raises(ValueError):
        M.setup(0, shape="quad")
    with pytest.raises(ValueError):
        M.setup(0, params={"k": 1.})


def test_coefficient_draws_follow_prand_on_identifiable_coordinates():
    w = math.log(16.)
    zero = {"loss": 0, "mu_t": 0}; N = 900; spin = 0
    for tid in range(N):
        s = M.setup(tid)
        co = M.coordinates(s); scene, n = s.geometry["scene"], s.geometry["n"]
        p = s.params
        assert all(.25 <= p[f"m{i}"] <= 4. for i in range(5)) and 0. <= p["loss"] <= .8 and 0. <= p["mu_t"] <= .25
        assert co["e"] == 1.-p["loss"] and abs(co["log_r1"]-math.log(p["m1"]/p["m0"])) < 1e-12 and abs(co["log_r1"]) <= w+1e-12
        assert math.isnan(co["log_r3"]) and math.isnan(co["log_r4"]) and (math.isnan(co["log_r2"]) == (n < 3))
        assert math.isnan(co["mu_t"]) == (scene != "spin_friction")
        q1 = collisions._log_ratio_cdf(co["log_r1"], w)
        # training never lands in an active combo corner: heavy partner + most inelastic; nearly elastic + rough
        assert not (q1 >= .75 and p["loss"] != 0. and p["loss"]/.8 >= .75)
        if scene == "spin_friction":
            spin += 1
            zero["mu_t"] += p["mu_t"] == 0.
            assert not (p["loss"] != 0. and p["loss"]/.8 < .25 and p["mu_t"] != 0. and p["mu_t"]/.25 >= .75)
        zero["loss"] += p["loss"] == 0.
        c = M.setup(tid, "combo")
        cq = collisions._log_ratio_cdf(M.coordinates(c)["log_r1"], w)
        if c.meta["combo"] == ("log_r1", "loss"):
            assert cq >= .75-1e-12 and c.params["loss"]/.8 >= .75 and c.params["m0"] == p["m0"]
        else:
            assert scene == "spin_friction" and c.meta["combo"] == ("loss", "mu_t")
            assert 0. < c.params["loss"]/.8 < .25 and c.params["mu_t"]/.25 >= .75
        x = M.setup(tid, "extrap")
        k = x.meta["extrap"]; xc = M.coordinates(x)
        assert math.isfinite(xc[k])
        if k.startswith("log_r"):
            assert math.log(16.)-1e-12 <= abs(xc[k]) <= math.log(32.)+1e-12 and x.params["m0"] == p["m0"]
        elif k == "e":
            assert .1-1e-12 <= xc["e"] <= .2+1e-12
        else:
            assert .25 <= xc["mu_t"] <= .35
        other = [c2 for c2 in M.active_coords(scene, n) if c2 != k]
        assert all(xc[c2] == co[c2] for c2 in other)
    assert abs(zero["loss"]/N-.3) < .06 and abs(zero["mu_t"]/spin-.35) < .08
    # the triangular law of a log-mass difference: cdf and its inverse
    for q in (.01, .25, .5, .75, .99):
        assert abs(collisions._log_ratio_cdf(collisions._log_ratio_ppf(q, w), w)-q) < 1e-12
    assert collisions._log_ratio_cdf(0., w) == .5 and abs(collisions._log_ratio_cdf(-w/2, w)-.125) < 1e-12


# ———————————————————— aiming: the anchored first collision ————————————————————

def test_anchor_window_matches_the_registered_starts():
    assert [collisions.anchor_window(i) for i in range(5)] == [(9., 14.), (13., 18.), (17., 22.), (13., 14.), (17., 18.)]
    assert collisions.CLEAR_FRAMES == 3
    for tid in (0, 1, 2, 3, 4, 1600, 1803, 1999, 2000, 2004):
        a, b = time_index.registered_starts(tid)
        lo, hi = collisions.anchor_window(tid)
        assert a < b and lo < hi
        # context of b = raw frames b-K-1 .. b: three frames strictly before and after any contact in the window
        assert lo-(b-K-1) >= collisions.CLEAR_FRAMES-1 and b-hi >= collisions.CLEAR_FRAMES-1
        # prediction of a = frames a+1 .. a+K: the contact after a, three frames after it
        assert lo >= a+1 and (a+K)-hi >= collisions.CLEAR_FRAMES-1
    # the registered starts of the pipeline's test split use the same residue (split starts are multiples of 5)
    assert all(r.start % 5 == 0 for r in core.SPLITS.values()) and core.CERTIFICATION_IDS.start % 5 == 0


def test_first_collision_happens_at_the_aimed_time_whatever_the_coefficients_and_actions():
    scenes = {s: 0 for s in collisions.TRAIN_SCENES}
    for tid in list(range(120))+list(range(1800, 1840))+list(range(2000, 2040)):
        s, ev, events = first_collision(tid)
        aim = s.geometry["aims"][0]
        scenes[s.geometry["scene"]] += 1
        if s.geometry["scene"] == "wall_return":            # its own aiming and window: test_wall_return_*
            continue
        lo, hi = collisions.anchor_window(tid)
        assert lo <= aim["t_c"] < hi and 0. <= aim["b_over_R"] <= collisions.B_MAX == aim["b_max"]
        assert ev is not None and tuple(ev[2]) == (0, 1) and abs(ev[0]-aim["t_c"]) < 1e-9 and not ev[3]
        a, b = time_index.registered_starts(tid)
        assert b-K < ev[0] < b and a < ev[0] < a+K          # in the context of b and in the prediction of a
        assert scan.context_ok(M, "e", {"events": events}, b) and scan.context_ok(M, "log_r1", {"events": events}, b)
        # the geometry of the contact: impact parameter b = |d x w| / |w| at the start equals the aimed value
        x0, v0, r = s.geometry["x0"], s.geometry["v0"], s.geometry["radii"]
        d, w = x0[1]-x0[0], v0[1]-v0[0]
        assert abs(abs(d[0]*w[1]-d[1]*w[0])/np.linalg.norm(w)-aim["b_over_R"]*(r[0]+r[1])) < 1e-9
        assert collisions.SPEED[0] <= np.linalg.norm(v0[0]) <= collisions.SPEED[1]
        assert collisions.SPEED[0] <= np.linalg.norm(v0[1]) <= collisions.SPEED[1] and v0[0]@v0[1] <= 1e-12
        assert np.all(x0 >= r[:, None]) and np.all(x0 <= 256.-r[:, None])
        assert all(np.linalg.norm(x0[i]-x0[j]) > r[i]+r[j] for i in range(len(r)) for j in range(i))
        # same contact time in the other coefficient modes (the aim uses no coefficient)
        assert abs(first_collision(tid, "extrap")[1][0]-aim["t_c"]) < 1e-9
    assert min(scenes.values()) >= 30
    for tid in range(20):                                           # held-out many_disc: both aimed pairs, 4 or 5 discs
        s, ev, events = first_collision(tid, shape="many_disc")
        aims = s.geometry["aims"]
        assert s.geometry["n"] in (4, 5) and [tuple(a["pair"]) for a in aims[:2]] == [(0, 1), (2, 3)]
        assert ev is not None and abs(ev[0]-min(aims[0]["t_c"], aims[1]["t_c"])) < 1e-9


# ———————————————————— exact physics ————————————————————

def test_head_on_collision_closed_form():
    m0, m1, e = .5, 2., .6
    s = manual("two_disc", [(100., 128.), (160., 128.)], [(5., 0.), (-3., 0.)], (10., 12.), m0=m0, m1=m1, loss=1.-e)
    rec = {}
    st = run(s, 6, record=rec)
    tc = (60.-22.)/8.
    assert [(e_[1], tuple(e_[2])) for e_ in rec["events"]] == [("collision", (0, 1))] and abs(rec["events"][0][0]-tc) < 1e-12
    v0p = (m0*5.+m1*-3.-m1*e*8.)/(m0+m1); v1p = (m0*5.+m1*-3.+m0*e*8.)/(m0+m1)
    x, v, W, D, th, om = M.unpack(st[-1], 2)
    assert np.allclose(v, [(v0p, 0.), (v1p, 0.)], atol=1e-13, rtol=0)
    assert np.allclose(x, [(100.+5.*tc+v0p*(6.-tc), 128.), (160.-3.*tc+v1p*(6.-tc), 128.)], atol=1e-11, rtol=0)
    mu = m0*m1/(m0+m1)
    assert abs(D-.5*mu*(1.-e*e)*64.) < 1e-12 and W == 0. and not om.any()
    # elastic, equal masses: the velocities swap; a 16:1 mass ratio: the light disc leaves at almost twice the closing speed
    st = run(manual("two_disc", [(100., 128.), (160., 128.)], [(5., 0.), (-3., 0.)], (10., 12.)), 6)
    assert np.allclose(M.unpack(st[-1], 2)[1], [(-3., 0.), (5., 0.)], atol=1e-13, rtol=0)
    st = run(manual("two_disc", [(100., 128.), (160., 128.)], [(5., 0.), (-3., 0.)], (10., 12.), m0=4., m1=.25), 6)
    assert abs(M.unpack(st[-1], 2)[1][1, 0]-(2*4.*5.+(.25-4.)*-3.)/4.25) < 1e-13


def _oblique(mu_t, omega=(.2, -.1), e=.7, scene="spin_friction"):
    s = manual(scene, [(100., 120.), (150., 131.)], [(5., 0.), (-4., .5)], (12., 13.), omega0=omega, m0=.6, m1=1.7,
               loss=1.-e, mu_t=mu_t)
    rec = {"detail": True}
    st = run(s, 8, record=rec)
    (t, kind, bodies, pre, post, masses), = [x for x in rec["event_states"] if x[1] == "collision"]
    return s, st, pre, post


def _impulse_parts(s, pre, post):
    x, v, _, _, _, om = M.unpack(pre, 2); _, v2, _, _, _, om2 = M.unpack(post, 2)
    m = M.masses(s); r = s.geometry["radii"]
    n = (x[1]-x[0])/np.linalg.norm(x[1]-x[0]); t = np.array([-n[1], n[0]])
    assert abs(np.linalg.norm(x[1]-x[0])-(r[0]+r[1])) < 1e-9          # the event sits at contact
    dp = m[0]*(v2[0]-v[0])
    slip = lambda vv, oo: (vv[0]-vv[1])@t+oo[0]*r[0]+oo[1]*r[1]
    return {"Jn": -dp@n, "Jt": dp@t, "vn": (v[1]-v[0])@n, "vn2": (v2[1]-v2[0])@n, "slip": slip(v, om), "slip2": slip(v2, om2),
            "dp1": m[1]*(v2[1]-v[1]), "dp0": dp, "dom": om2-om, "m": m, "r": r}


def test_oblique_collision_with_friction_and_spin():
    for mu_t, omega in ((.05, (.2, -.1)), (.12, (.3, .3)), (5., (.2, -.1)), (5., (0., 0.))):
        e = .7
        s, st, pre, post = _oblique(mu_t, omega, e)
        q = _impulse_parts(s, pre, post)
        mu = q["m"][0]*q["m"][1]/q["m"].sum()
        assert q["vn"] < 0 and abs(q["vn2"]+e*q["vn"]) < 1e-12                       # restitution on the normal
        assert abs(q["Jn"]-(1.+e)*mu*-q["vn"]) < 1e-12                               # J_n = (1 + e) mu |v_n|
        assert np.allclose(q["dp0"], -q["dp1"], atol=1e-13, rtol=0)                  # L3: equal and opposite
        # spin: torque of the tangential impulse on each disc, I = m r^2 / 2
        assert np.allclose(q["dom"], q["Jt"]*q["r"]/(.5*q["m"]*q["r"]**2), atol=1e-13, rtol=0)
        stick = abs(q["slip"])*mu/3.
        if mu_t*q["Jn"] < stick:           # sliding: |J_t| = mu_t J_n, opposing the slip, slip keeps its sign
            assert abs(abs(q["Jt"])-mu_t*q["Jn"]) < 1e-12 and q["Jt"]*q["slip"] < 0 and q["slip2"]*q["slip"] > 0
        else:                              # sticking: the contact-point slip ends at exactly zero, k_t = 3 / mu
            assert abs(q["slip2"]) < 1e-12 and abs(abs(q["Jt"])-stick) < 1e-12 and q["Jt"]*q["slip"] <= 0
        both = np.stack((pre, post))
        assert np.ptp(M.momentum(both, s), axis=0).max() < 1e-12
        assert np.ptp(M.angular_momentum(both, s)) < 1e-10 and np.ptp(M.angular_momentum(both, s, origin=(3., -40.))) < 1e-10
        K_ = M.kinetic(both, s); D = both[:, 4*2+1]
        assert K_[0]-K_[1] > 0 and abs((K_[0]-K_[1])-(D[1]-D[0])) < 1e-12            # the loss is booked in D
        assert abs((M.kinetic(st, s)[-1]-M.kinetic(st, s)[0])+st[-1, 9]-st[0, 9]) < 1e-11
    # mu_t and spin act only in spin_friction: the same numbers in two_disc give a frictionless collision
    s, st, pre, post = _oblique(.2, (0., 0.), scene="two_disc")
    q = _impulse_parts(s, pre, post)
    assert abs(q["Jt"]) < 1e-13 and not q["dom"].any() and M._mu_t(s) == 0.
    # elastic and frictionless: kinetic energy is conserved through the collision and nothing is booked
    s, st, pre, post = _oblique(0., (.2, -.1), e=1.)
    assert abs(np.ptp(M.kinetic(np.stack((pre, post)), s))) < 1e-12 and st[-1, 9] == 0.


def test_tilt_acts_equally_on_all_masses_and_walls_reflect():
    assert M.G0 == collisions.G0 == .7 and collisions.BOX == 256.
    s = manual("two_disc", [(60., 60.), (180., 200.)], [(1., 2.), (-2., -1.)], (10., 14.), m0=.25, m1=4.)
    u = np.array([.6, -.8])
    st = run(s, 5, u=u)
    x, v, W, D, _, _ = M.unpack(st[-1], 2)
    assert np.allclose(x, s.geometry["x0"]+5.*s.geometry["v0"]+.5*.7*u*25., atol=1e-11, rtol=0)      # L13: same a for both
    assert np.allclose(v, s.geometry["v0"]+.7*u*5., atol=1e-12, rtol=0) and D == 0.
    assert abs(W-(M.kinetic(st, s)[-1]-M.kinetic(st, s)[0])) < 1e-11                                   # work of the tilt
    # walls, level table: specular reflection = unfolding the straight path
    s = manual("two_disc", [(30., 128.), (200., 40.)], [(-6., 1.), (2., -7.)], (10., 14.))
    rec = {}
    st = run(s, 12, record=rec)
    r = s.geometry["radii"]

    def fold(c, lo, hi):
        p = (c-lo) % (2*(hi-lo))
        return lo+np.where(p > hi-lo, 2*(hi-lo)-p, p)
    free = s.geometry["x0"]+12.*s.geometry["v0"]
    want = np.stack([fold(free[i], r[i], 256.-r[i]) for i in range(2)])
    assert np.allclose(M.unpack(st[-1], 2)[0], want, atol=1e-10, rtol=0)
    assert [e[1] for e in rec["events"]] == ["wall"]*len(rec["events"]) and len(rec["events"]) >= 2
    assert abs(rec["events"][0][0]-20./6.) < 1e-12 and abs(np.ptp(M.kinetic(st, s))) < 1e-12
    # a wall reached under tilt: exact root of the quadratic
    s = manual("two_disc", [(30., 128.), (200., 128.)], [(-1., 0.), (0., 0.)], (10., 14.))
    rec = {}
    run(s, 8, u=(-1., 0.), record=rec)
    tw = (-1.+math.sqrt(1.+2*.7*20.))/.7
    assert rec["events"][0][1] == "wall" and abs(rec["events"][0][0]-tw) < 1e-12
    assert collisions._wall_time(5., -1., 0., 10.) == 5. and collisions._wall_time(5., 1., 0., 10.) is None
    assert collisions._wall_time(5., -1., 0., 4.) is None
    assert abs(collisions._pair_time(np.array([10., 0.]), np.array([-2., 0.]), 4., 10.)-3.) < 1e-14
    assert collisions._pair_time(np.array([10., 0.]), np.array([2., 0.]), 4., 10.) is None        # separating
    assert collisions._pair_time(np.array([10., 5.]), np.array([-2., 0.]), 4., 10.) is None       # passes by


def test_budget_conservation_and_reference_integrator_on_generated_trajectories():
    worst = 0.
    for tid in (0, 1, 2, 5, 13, 22, 1803, 2001):
        s = M.setup(tid); u = acts(tid); n = M.n_of(s)
        rec, ref = {"detail": True}, {}
        st = M.trajectory(s, u, record=rec)
        Kin, W, D = M.kinetic(st, s), st[:, 4*n], st[:, 4*n+1]
        scale = M.energy_scale(st[0], s)
        assert np.abs((Kin-Kin[0])-(W-D)).max()/scale < 1e-12 and np.all(np.diff(D) >= -1e-15)
        for t, kind, bodies, pre, post, masses in rec["event_states"]:
            both = np.stack((pre, post))
            if kind == "collision":
                assert np.ptp(M.momentum(both, s), axis=0).max() < 1e-12 and np.ptp(M.angular_momentum(both, s)) < 1e-9
                if s.params["loss"] == 0. and M._mu_t(s) == 0.:
                    assert np.ptp(M.kinetic(both, s))/scale < 1e-13
            else:
                assert np.ptp(M.kinetic(both, s)) < 1e-12
        # independent reference integrator (fixed sub-steps + bisection, separately written impulse map)
        fine = M.trajectory(s, u, substeps=256, record=ref)
        worst = max(worst, np.abs(st[:, :2*n]-fine[:, :2*n]).max())
        assert len(ref["events"]) == len(rec["events"])
        assert all(a[1] == b[1] and tuple(a[2]) == tuple(b[2]) and abs(a[0]-b[0]) < 1e-6 for a, b in zip(rec["events"], ref["events"]))
        assert not np.array_equal(st, fine)                           # really a different code path
    assert worst < 1e-6
    # free of events and tilt: L1 straight uniform motion, L4, L10 exactly conserved
    s = manual("three_disc", [(60., 60.), (128., 200.), (200., 60.)], [(1., 0.), (0., -1.), (-1., .5)], (10., 12., 14.),
               m0=.3, m1=1., m2=3.)
    st = run(s, 10)
    assert np.ptp(M.momentum(st, s), axis=0).max() < 1e-13 and np.ptp(M.angular_momentum(st, s)) < 1e-10
    with pytest.raises(ValueError):
        M.hidden(st[:, :-1])
    with pytest.raises(ValueError):
        M.check(np.full(20, np.nan), s)


def test_events_are_recorded_and_applicability_follows_them():
    ad = adapter.LawExamAdapter(NAME)
    for tid in (1800, 1801, 1802, 1803, 1804):
        tr = ad._truth(tid)
        a, b = time_index.registered_starts(tid)
        coll = [e for e in tr["events"] if e[1] == "collision"]
        assert coll and all(len(e) == 4 for e in tr["events"])
        assert sorted(e[0] for e in tr["events"]) == [e[0] for e in tr["events"]]
        pred, ctx = ad.applicability_mask(adapter.Window(tid, a, 8)), ad.applicability_mask(adapter.Window(tid, b-8, 8))
        assert pred["L3"] and pred["L5"] and ctx["L3"] and set(pred) == set(M.LAWS)
        lab = ad.event_labels(adapter.Window(tid, a, 8))
        assert lab["any"] and "collision" in lab["kinds"]
        spin = tr["generator_scene_id"].endswith("spin_friction")
        assert pred["L12"] == (spin and tr["params"]["mu_t"] > 0.)
        assert pred["L5_conservation"] == (tr["params"]["loss"] == 0. and (not spin or tr["params"]["mu_t"] == 0.))
        walls = any(e[1] == "wall" and a <= e[0] < a+8 for e in tr["events"])
        u = tr["u"][a:a+8]
        assert pred["L4"] == (not np.any(u) and not walls) and pred["L13"] == (bool(np.any(u)) and not walls)
        assert not pred["L1"] and pred["L11"] == (not walls)
        assert ad.observability(adapter.Window(tid, a, 8))
    # the frames show the orientation marker only in spin_friction; masses and e are never drawn
    spin_id = next(t for t in range(30) if M.setup(t).geometry["scene"] == "spin_friction")
    s = M.setup(spin_id)
    st = M.trajectory(s, acts(spin_id))[:2]
    turned = st.copy(); turned[:, 4*2+2:5*2+2] += 1.
    assert not np.array_equal(M.draw(st, s), M.draw(turned, s))
    heavy = M.setup(spin_id, params={"m0": 4., "m1": .25, "loss": .8, "mu_t": .25})
    assert np.array_equal(M.draw(st, s), M.draw(st, heavy))
    two_id = next(t for t in range(30) if M.setup(t).geometry["scene"] == "two_disc")
    s2 = M.setup(two_id); st2 = M.trajectory(s2, acts(two_id))[:2]
    turned = st2.copy(); turned[:, 4*2+2:5*2+2] += 1.
    assert np.array_equal(M.draw(st2, s2), M.draw(turned, s2))
    tips = M.marker_tips(st, s)
    assert np.allclose(np.linalg.norm(tips-M.readout_target(st, s), axis=-1), collisions.MARKER[1]*s.geometry["radii"])
    assert M.observable_state(st, s).shape == (2, 4, 2) and M.observable_state(st2, s2).shape == (2, 2, 2)


# ———————————————————— wall_return: the same pair collides twice ————————————————————

def test_wall_return_closed_form_and_geometry():
    # the design rule: equal masses, struck disc at rest, gap G to the wall, approach speed W -> the pair meets again 2 G / W
    # after the first contact, whatever e is
    for e in (1., .5, .2):
        G, W = 20., 5.
        s = manual("wall_return", [(10.+G+22.+3.*W, 128.), (10.+G, 128.)], [(-W, 0.), (0., 0.)], (12., 10.), loss=1.-e)
        rec = {}
        run(s, 16, record=rec)
        co = [x for x in rec["events"] if x[1] == "collision"]
        assert abs(co[0][0]-3.) < 1e-12 and abs(co[1][0]-(3.+2*G/W)) < 1e-10 and tuple(co[1][2]) == (0, 1)
    # a heavy struck disc never comes back within the window, a light one comes back early
    def second(m1):
        s = manual("wall_return", [(10.+20.+22.+15., 128.), (30., 128.)], [(-5., 0.), (0., 0.)], (12., 10.), m1=m1, loss=.3)
        rec = {}
        run(s, 16, record=rec)
        co = [x[0] for x in rec["events"] if x[1] == "collision"]
        return co[1] if len(co) > 1 else None
    assert second(4.) is None and second(.25) < second(1.) == pytest.approx(3.+8.)
    # the 2 G / W rule is exact only in that collinear case: with the line of centres 15 degrees off the wall normal the
    # second contact depends on e (so the generator's field is called nominal_return_time)
    def tilted(e):
        G, W, R, phi = 20., 5., 22., math.radians(180.-15.)
        n = np.array([math.cos(phi), math.sin(phi)])
        xj = np.array([10.+G, 128.]); xi = xj-R*n
        s = manual("wall_return", [tuple(xi-3.*W*n), tuple(xj)], [tuple(W*n), (0., 0.)], (12., 10.), loss=1.-e)
        rec = {}
        run(s, 31, record=rec)
        co = [x[0] for x in rec["events"] if x[1] == "collision"]
        assert abs(co[0]-3.) < 1e-9
        return co[1] if len(co) > 1 else None
    assert tilted(.2) is not None and tilted(.2) != pytest.approx(3.+2*20./5., abs=.1) and tilted(.2) != tilted(.5)
    assert [collisions.anchor_window(i, "wall_return") for i in range(5)] == [(1., 6.), (5., 10.), (9., 14.), (1., 6.), (5., 10.)]
    assert collisions.RETURN_LEAD == (2., 5.) and collisions.WALL_B_SCALE == 1/3 and collisions.TARGET_SPEED == 1.5
    seen = 0
    for tid in range(260):
        s = M.setup(tid)
        if s.geometry["scene"] != "wall_return":
            continue
        seen += 1
        g = s.geometry; aim = g["aims"][0]; r = g["radii"]
        a, b = time_index.registered_starts(tid)
        lo, hi = collisions.anchor_window(tid, "wall_return")
        assert (lo, hi) == (a-K-2+3, a-2) and lo <= aim["t_c"] < hi          # context of a, three frames on each side
        assert aim["b_max"] == pytest.approx(.3) and 0. <= aim["b_over_R"] <= .3
        xc = g["x0"]+g["v0"]*(aim["t_c"]+1.)                                 # free paths up to the contact
        d = xc[1]-xc[0]
        assert abs(np.linalg.norm(d)-(r[0]+r[1])) < 1e-9
        side = aim["wall"]; axis = side//2
        to_wall = np.zeros(2); to_wall[axis] = -1. if side % 2 == 0 else 1.
        assert d@to_wall/np.linalg.norm(d) >= math.cos(collisions.WALL_TILT)-1e-12   # struck disc between striker and wall
        rim_gap = xc[1, axis]-r[1] if side % 2 == 0 else 256.-r[1]-xc[1, axis]
        W = np.linalg.norm(g["v0"][1]-g["v0"][0])
        assert abs(rim_gap-aim["gap"]) < 1e-9 and abs(aim["gap"]-.5*W*(aim["nominal_return_time"]-aim["t_c"])) < 1e-9
        assert 2.-1e-9 <= aim["nominal_return_time"]-a <= 5.+1e-9             # nominal (collinear reference case) only
        assert collisions.SPEED[0] <= W <= collisions.SPEED[1] and np.linalg.norm(g["v0"][1]) <= 1.5
        assert 64. <= xc[1, 1-axis] <= 192. and M.active_coords("wall_return", 2) == ["log_r1", "e"]
        assert not g["omega0"].any() and math.isnan(M.coordinates(s)["mu_t"])
    assert seen >= 40


def test_wall_return_second_collision_is_an_outcome_not_a_selection():
    aimed = n = again = 0
    light, heavy = [], []
    late_ctx = None
    for tid in range(700):
        s = M.setup(tid)
        if s.geometry["scene"] != "wall_return":
            continue
        _, ev, events = first_collision(tid)
        a, b = time_index.registered_starts(tid)
        n += 1
        ok = ev is not None and abs(ev[0]-s.geometry["aims"][0]["t_c"]) < 1e-9
        aimed += ok
        if not ok:
            continue
        later = [x for x in events if x[1] == "collision" and not x[3]][1:]
        hit = any(a < x[0] < a+K for x in later)
        again += hit
        (light if s.params["m1"] < s.params["m0"] else heavy).append(hit)
        r = {"events": events, "scene": s.meta["generator_scene_id"]}
        assert M.context_events(events, r["scene"]) == [ev]
        assert scan.context_ok(M, "log_r1", r, a) and scan.context_ok(M, "e", r, a)
        assert not scan.context_ok(M, "e", r, b)               # even when the second collision lies in the context of b
        if late_ctx is None and any(b-K < x[0] < b for x in later):
            late_ctx = tid
            assert scan.context_ok(M, "e", {"events": events, "scene": f"{NAME}/two_disc"}, b)   # other scenes count them
    assert late_ctx is not None and n >= 120
    assert aimed/n >= .97                                      # the first contact happens as aimed unless a wall interferes
    assert .25 <= again/aimed <= .6                            # the pair meets again inside the prediction of a
    assert np.mean(light) > np.mean(heavy)+.15                 # and whether it does depends on the mass ratio
    sims = [r for r in _sims(260)]
    wr = [r for r in sims if r["scene"].endswith("wall_return")]; two = [r for r in sims if r["scene"].endswith("two_disc")]
    i2 = scan.i2_events(NAME, wr)["registered"]
    assert abs(i2["context_event_share"]-.5) < .02 and i2["context_and_prediction_event_share"] > .12
    use_wr, use_two = scan.param_use(NAME, wr, per=30), scan.param_use(NAME, two, per=30)
    assert use_wr["log_r1"]["share_depending"] > .25 > use_two["log_r1"]["share_depending"]
    assert use_wr["log_r1"]["median_where_depending"] > scan.I1B_MEDIAN and use_wr["log_r1"]["line"] == scan.I1B_MEDIAN
    assert set(use_wr) == {"log_r1", "e"} and use_wr["e"]["T"] == 8


# ———————————————————— violations ————————————————————

@pytest.mark.parametrize("op,dose", [("V1", 2.), ("V2", 1.4), ("V3", 0.), ("V4", 0.)])
def test_violations_start_at_t_v_and_do_what_they_declare(op, dose):
    tid = next(t for t in range(40) if M.setup(t).geometry["scene"] == "two_disc"
               and abs(math.log(M.setup(t).params["m1"]/M.setup(t).params["m0"])) > .5)
    base = M.setup(tid); u = acts(tid)
    tc = base.geometry["aims"][0]["t_c"]
    t_v = int(math.floor(tc))                      # the aimed collision is the first event after t_v
    s = M.with_violation(base, op, dose, t_v)
    rec0, rec1 = {"detail": True}, {"detail": True}
    a = M.trajectory(base, u, record=rec0); b = M.trajectory(s, u, record=rec1)
    assert np.array_equal(a[:t_v+2], b[:t_v+2]) and not np.array_equal(a[t_v+2:], b[t_v+2:])
    assert np.array_equal(M.draw(a[:1], base), M.draw(b[:1], s))
    hit = lambda rec: next(x for x in rec["event_states"] if x[1] == "collision")
    if op == "V3":
        assert not any(e[1] == "collision" and e[0] >= t_v for e in rec1["events"])
        f = int(math.ceil(tc))+1
        x = M.readout_target(b[f:f+2], s)
        assert np.linalg.norm(x[:, 0]-x[:, 1], axis=-1).min() < base.geometry["radii"].sum()      # the discs overlap
    else:
        t, kind, bodies, pre, post, masses = hit(rec1)
        both = np.stack((pre, post))
        dp = np.ptp(M.momentum(both, s), axis=0)
        if op == "V1":
            assert abs(np.linalg.norm(M.momentum(both, s)[1]-M.momentum(both, s)[0])-dose) < 1e-12
        elif op == "V2":
            assert dp.max() < 1e-12 and M.kinetic(both, s)[1] > M.kinetic(both, s)[0]
            n = (pre[2:4]-pre[0:2]); n = n/np.linalg.norm(n)
            assert abs((post[6:8]-post[4:6])@n+dose*((pre[6:8]-pre[4:6])@n)) < 1e-12
        else:
            assert np.array_equal(masses, M.masses(base)[::-1]) and np.array_equal(hit(rec0)[5], M.masses(base))
            swapped = np.array([masses[0]*(post[4:6]-pre[4:6]), masses[1]*(post[6:8]-pre[6:8])])
            assert np.allclose(swapped[0], -swapped[1], atol=1e-12, rtol=0)        # conserved with the swapped masses
    # continuation from a tick after t_v reproduces the violated run bit for bit (V1's direction is keyed by the tick)
    k = t_v+3
    assert np.array_equal(M.advance(b[k+1], u, s, k, 32-k), b[k+1:])
    for bad in (("V9", 1., 3), ("V1", 1., -1), ("V1", 1., 2.)):
        with pytest.raises(ValueError):
            M.with_violation(base, *bad)


# ———————————————————— DSET2-fix1 (Codex review of 243b572) ————————————————————

def test_wall_recontact_under_tilt_is_found():
    """P1: a disc leaving a wall against a tilt that pushes it back returns at tau = -2 v / a; that root used to be dropped
    whenever rounding left the gap at or below zero, and the disc went through the wall."""
    wt = collisions._wall_time
    for c in (0., -1e-13, -collisions.WALL_TOL):
        assert wt(c, .1, -.35, 1.) == pytest.approx(2*.1/.35, abs=1e-15) and wt(c, .1, -.35, .5) is None
        assert wt(c, -.1, -.35, 1.) == 0. and wt(c, .1, .35, 1.) is None and wt(c, .1, 0., 1.) is None and wt(c, 0., .35, 1.) is None
        with pytest.raises(RuntimeError, match="resting wall contact"):
            wt(c, 0., -.35, 1.)
    assert wt(1e-13, .1, -.35, 1.) == pytest.approx(2*.1/.35, abs=1e-10)        # the same root from just inside
    u = np.array([-.5, 0.])                                                     # a = (-0.35, 0)
    for v0, hits in ((.1, 1), (.05, 3)):
        s = manual("two_disc", [(10., 128.), (200., 60.)], [(v0, 0.), (0., 0.)], (10., 10.))
        rec = {}
        y = M.tick(M.initial(s), u, s, record=rec, tick_index=0)
        tau = 2*v0/.35
        walls = [e for e in rec["events"] if e[1] == "wall" and tuple(e[2]) == (0, 0)]
        assert len(walls) == hits and np.allclose([e[0] for e in walls], tau*np.arange(1, hits+1), atol=1e-12)
        rest = 1.-hits*tau
        assert y[0] == pytest.approx(10.+v0*rest-.5*.35*rest**2, abs=1e-12) and y[4] == pytest.approx(v0-.35*rest, abs=1e-12)
        assert y[0] >= 10.                                                      # never beyond the wall
        ref = M.tick(M.initial(s), u, s, substeps=256, tick_index=0)
        assert np.abs(ref[:8]-y[:8]).max() < 1e-9
    # wall on the other side, other axis; and the same disc bouncing in consecutive ticks stays inside
    s = manual("two_disc", [(128., 246.), (60., 60.)], [(0., -.1), (0., 0.)], (10., 10.))
    y = M.initial(s)
    for t in range(6):
        y = M.tick(y, np.array([0., .5]), s, tick_index=t)
        assert y[1] <= 246.+1e-12
    # an invalid state (a disc beyond a wall at the start of a tick) is an error, not a silent free flight
    s = manual("two_disc", [(9.9, 128.), (200., 60.)], [(.1, 0.), (0., 0.)], (10., 10.))
    with pytest.raises(RuntimeError, match="beyond a wall"):
        M.tick(M.initial(s), u, s, tick_index=0)


def test_information_bound_marks_null_directions_unidentifiable():
    """P1: the diagonal of pinv(J'J) is 0 for a direction without information, which read as 'known exactly'."""
    sd = scan.crb_sd(np.array([[1., 0., 0.], [0., 2., 0.], [1., 1., 0.]]), 1., 0)
    assert np.isinf(sd[2]) and np.allclose(sd[:2], np.sqrt(np.diag(np.linalg.inv(np.array([[2., 1.], [1., 5.]])))))
    # a parameter confounded with a free nuisance direction is not identifiable either; an independent one is
    J = np.array([[1., 2., 2., 0.], [0., 1., 1., 0.], [3., 1., 1., 1.], [1., 0., 0., 2.]])
    sd = scan.crb_sd(J, 1., 2)
    assert np.isinf(sd[0]) and np.isfinite(sd[1])
    rng = np.random.default_rng(0)
    J = rng.normal(size=(20, 5))*np.array([1e3, 1., 1e-3, 5., 2.])              # badly scaled but full rank: the plain inverse
    assert np.allclose(scan.crb_sd(J, 2.3, 2), np.sqrt(np.diag(np.linalg.inv(J.T@J/2.3**2)))[2:], rtol=1e-8)
    assert scan.shrink_r2([np.inf, 0., 1.], 1.) == pytest.approx(.5) and scan.shrink_r2([np.inf], 1., N=4) == 0.
    assert scan.shrink_r2([2.], 1., N=4) == pytest.approx(.5)
    # a sticking contact carries no information on mu_t: the trajectory does not move with it at all
    stick, slide = [], []
    for tid in range(200):
        s = M.setup(tid)
        if s.geometry["scene"] == "spin_friction" and s.params["mu_t"] > .05:
            a = M.trajectory(s, acts(tid)); b = M.trajectory(M.setup(tid, params={"mu_t": s.params["mu_t"]*1.1}), acts(tid))
            (stick if np.array_equal(a, b) else slide).append(tid)
    assert len(stick) >= 2 and len(slide) >= 2
    key = f"K={scan.K},f={scan.F_PX}"
    for ids, share in ((stick[:2], 1.), (slide[:2], 0.), (stick[:1]+slide[:1], .5)):
        sims = [scan.simulate((NAME, "train", t, None, None, None)) for t in ids]
        out = scan.fisher_events(NAME, sims, readings=((scan.K, scan.F_PX),), min_n=1)
        row = out[key][f"{NAME}/spin_friction"]["mu_t"]
        assert out["skipped_invalid_perturbation"] == {key: 0} and row["unidentifiable_share"] == share
        assert row["best_case_r2"] <= 1.-share+1e-12 and (share < 1. or row["best_case_r2"] == 0.)
        assert out[key][f"{NAME}/spin_friction"]["log_r1"]["unidentifiable_share"] == 0.       # the other coordinates keep theirs
    res = __import__("json").loads((ROOT/"reference/physlaw/unequal_collisions_scan.json").read_text())
    row = res["I1a"]["fisher_with_unknown_state"][f"K={scan.K},f={scan.F_PX}"][f"{NAME}/spin_friction"]["mu_t"]
    assert row["unidentifiable_share"] > .1 and row["best_case_r2"] < 1.-row["unidentifiable_share"]


def test_a_world_has_one_coefficient_vector_whatever_the_scene():
    """P1: with worlds = K the coefficients are a function of id mod K (and the mode) only; the scene-dependent corner set
    used to make worlds differ between scenes."""
    assert M.setup(22, worlds=128).geometry["scene"] != M.setup(406, worlds=128).geometry["scene"]
    for mode in core.MODES:
        for w in (16, 128):
            seen, scenes, inactive = {}, {}, 0
            for tid in range(520):
                s = M.setup(tid, mode, worlds=w)
                pid = s.meta["param_id"]
                assert pid == tid % w and seen.setdefault(pid, s.params) == s.params
                scenes.setdefault(pid, set()).add(s.geometry["scene"])
                act = set(M.active_coords(s.geometry["scene"], s.geometry["n"]))
                if mode == "combo":
                    corner = s.meta["combo"] or s.meta["combo_world"]
                    assert (s.meta["combo"] == ()) == (not all(k in act or k == "loss" for k in corner))
                    inactive += s.meta["combo"] == ()
                if mode == "extrap":
                    c = s.meta["extrap"] or s.meta["extrap_world"]
                    assert (s.meta["extrap"] is None) == (c not in act)
                    inactive += s.meta["extrap"] is None
            assert max(len(v) for v in scenes.values()) >= 3                    # the worlds do span scenes
            assert mode == "train" or inactive > 0
    # without worlds nothing changes: the scene's own corners, and no *_world keys
    for tid in range(60):
        for mode in ("combo", "extrap"):
            meta = M.setup(tid, mode).meta
            assert "combo_world" not in meta and "extrap_world" not in meta and (meta.get("combo") or meta.get("extrap"))


def test_i0_trajectory_checks_follow_the_id_block(monkeypatch):
    """P2: with --ids certification the I0 trajectory checks must use the certification block, and say which ids they used."""
    monkeypatch.setattr(scan, "analytic_collisions", lambda m: {"pass": True})
    monkeypatch.setattr(scan, "collision_distributions", lambda m: {"pass": True})
    for first in (0, 2000):
        out = scan.i0_collisions(NAME, 1, f"{NAME}/wall_return", n=3, first=first)
        ids = scan.scene_ids_for(NAME, f"{NAME}/wall_return", 3, first)
        assert out["ids"]["first"] == first and out["ids"]["trajectory_checks"] == [ids[0], ids[-1]] and ids[0] >= first
        assert all(M.setup(t).geometry["scene"] == "wall_return" for t in ids)
    assert "first" in __import__("inspect").signature(scan.i0).parameters and "first" in __import__("inspect").signature(scan.by_scene).parameters


# ———————————————————— scanner: event-conditioned readings ————————————————————

def _sims(n=60):
    return [scan.simulate((NAME, "train", tid, None, None, None)) for tid in range(n)]


def test_scanner_context_filter_and_i2_keep_the_spec_lines():
    sims = _sims()
    assert scan.coord_coef(M) == M.COORD_COEF and scan.coord_coef(core.model("forced_bodies"))["log_m0"] == "m0"
    for r in sims:
        a, b = time_index.registered_starts(r["tid"])
        assert r["scene"] == M.setup(r["tid"]).meta["generator_scene_id"] and r["mechanism"] == r["scene"]
        if r["scene"].endswith("wall_return"):               # the aimed contact is in the context of the earlier start
            b = a
        first = min(e[0] for e in r["events"] if e[1] == "collision")
        if abs(first-r["aims"][0]["t_c"]) > 1e-9:            # a wall got in the way first (about 1 % of wall_return)
            continue
        assert scan.context_ok(M, "e", r, b) and scan.context_ok(M, "log_r1", r, b)
        assert scan.event_start(M, r) == b                    # the Fisher tables read the context that holds the contact
        assert not scan.context_ok(M, "e", r, int(math.floor(first)))            # the collision is after this context
        assert not scan.context_ok(M, "e", r, b, events=[e for e in r["events"] if e[1] == "wall"])
        assert not scan.context_ok(M, "e", r, b, events=[(e[0], e[1], e[2], True) for e in r["events"]])   # degenerate
    # ln(m2 / m0) needs collisions that connect disc 0 and disc 2 inside the context
    r = {"events": [(13.5, "collision", (0, 1), False)]}
    assert scan.context_ok(M, "log_r1", r, 16) and not scan.context_ok(M, "log_r2", r, 16)
    r = {"events": [(13.5, "collision", (0, 1), False), (14.5, "collision", (1, 2), False)]}
    assert scan.context_ok(M, "log_r2", r, 16) and not scan.context_ok(M, "log_r2", r, 14) and not scan.context_ok(M, "log_r3", r, 16)
    assert not scan.context_ok(M, "log_r1", {"events": [(8., "collision", (0, 1), False)]}, 16)       # strictly inside
    # M1 / M2 keep their rule: a mass claim needs a non-zero action in the context
    f = core.model("forced_bodies")
    assert not scan.context_ok(f, "log_m0", {"u": np.zeros((32, 2))}, 16) and scan.context_ok(f, "mu", {"u": np.zeros((32, 2))}, 16)
    out = scan.i2_events(NAME, sims)
    reg = out["registered"]
    assert abs(reg["context_event_share"]-.5) < .06 and abs(reg["prediction_event_share"]-.5) < .1
    assert out["share_line"] == .7 and out["spread_line_pp"] == 10. and not out["share_met"] and out["pass"] is False
    assert out["scope"] == "event-conditioned subset" and set(out["event_parameters"]) == set(M.EVENT_COORDS)
    assert scan.i2(NAME, sims)["share_met"] == out["share_met"]
    # every trajectory has its aimed contact in exactly one of its two registered contexts, so the rate per coefficient fifth
    # is 0.5 up to the one trajectory a fifth boundary may split. e has 30 % ties at 1: they are broken per trajectory
    # (a per-window tie-break scatters the two windows and adds several points of sampling noise).
    as_aimed = [r for r in _sims(260) if sum(scan.context_ok(M, "e", r, t) for t in time_index.registered_starts(r["tid"])) == 1]
    assert len(as_aimed) >= .95*len(sims) and np.mean([r["coords"]["e"] == 1. for r in as_aimed]) > .2
    q = scan.i2_events(NAME, as_aimed)["registered"]["rate_by_quintile"]["e"]
    assert q["max_minus_min_pp"] <= 100*2/(2*len(as_aimed)//5)+1e-9
    tied = [{**r, "coords": {**r["coords"], "e": 1.}} for r in as_aimed]               # the extreme case: every e tied
    q = scan.i2_events(NAME, tied)["registered"]["rate_by_quintile"]["e"]
    assert q["max_minus_min_pp"] <= 100*2/(2*len(tied)//5)+1e-9


def test_collision_fit_reading_recovers_the_break_without_noise():
    # a noiseless two-segment track: the break time and both slopes are recovered
    t = np.arange(K+1.)
    y = np.where(t < 4.3, 2.*t, 2.*4.3-1.5*(t-4.3))
    sse0, sse, ts, p, v_pre, v_post = scan._fit_break(y)                  # break between grid points: within half a grid step
    assert abs(ts-4.3) <= .0625+1e-12 and abs(v_pre-2.) < .05 and abs(v_post+1.5) < .05 and sse < .05 and sse0 > 10.
    y = np.where(t < 4.25, 2.*t, 2.*4.25-1.5*(t-4.25))
    sse0, sse, ts, p, v_pre, v_post = scan._fit_break(y)                  # break on the grid: exact
    assert ts == 4.25 and abs(v_pre-2.) < 1e-12 and abs(v_post+1.5) < 1e-12 and abs(p-8.5) < 1e-12 and sse < 1e-20 and sse0 > 1.
    y2 = np.stack((y, -y), 1)                                             # the [F, 2] form collision_features uses
    assert scan._fit_break(y2)[2] == 4.25 and np.allclose(scan._fit_break(y2)[4], (2., -2.))
    sims = _sims(30)
    rng = np.random.default_rng(0)
    for r in sims[:12]:
        a, b = time_index.registered_starts(r["tid"])
        b = a if r["scene"].endswith("wall_return") else b
        f0 = scan.collision_features(M, r, b, 0., rng); f1 = scan.collision_features(M, r, b, 0., rng)
        assert np.array_equal(f0, f1) and np.isfinite(f0).all() and f0.ndim == 1
        noisy = scan.collision_features(M, r, b, scan.F_PX, rng)
        assert noisy.shape == f0.shape and not np.array_equal(noisy, f0)
    X, Y, fam, C = scan.build(M, sims, "obs", reading="collision_fit")[:4]
    assert len(X) == len(fam) and len(X) > 0


def test_inelastic_collapse_is_regularised_and_flagged():
    """A light disc squeezed between a heavy one and a wall (or between two discs) with e < 1 collides infinitely often in a
    finite time; rapid-succession and slow contacts are elastic, flagged, and the run stays finite and conservative."""
    assert collisions.T_CONTACT == .01 and collisions.REST_SPEED == collisions.NONDEGENERATE_SPEED == .05
    # 1D: heavy disc drives a light one into the wall, e = 0.2
    s = manual("two_disc", [(60., 128.), (25., 128.)], [(-6., 0.), (0., 0.)], (12., 10.), m0=4., m1=.25, loss=.8)
    rec = {"detail": True}
    st = run(s, 12, record=rec)
    coll = [e for e in rec["events"] if e[1] == "collision"]
    assert 3 <= len(coll) < 60 and not coll[0][3] and any(e[3] for e in coll)
    Kin = M.kinetic(st, s)
    assert abs((Kin[-1]-Kin[0])+st[-1, 9]) < 1e-11 and np.all(np.diff(st[:, 9]) >= -1e-15)
    x = M.readout_target(st, s)
    assert np.all(x[:, 1, 0] >= 10.-1e-9) and np.all(x[:, 0, 0]-x[:, 1, 0] >= 22.-1e-9)       # no overlap, nothing leaves the box
    assert M.unpack(st[-1], 2)[1][0, 0] > 0.                                                  # the heavy disc was turned back
    for t, kind, bodies, pre, post, masses in rec["event_states"]:
        if kind == "collision":
            both = np.stack((pre, post))
            assert np.ptp(M.momentum(both, s), axis=0).max() < 1e-12
    # the flag marks exactly the collisions that used e = 1
    for (t, kind, bodies, flagged), (_, _, _, pre, post, _) in zip(rec["events"], rec["event_states"]):
        if kind == "collision":
            vn, vn2 = pre[4]-pre[6], post[4]-post[6]
            assert abs(vn2+(1. if flagged else .2)*vn) < 1e-12
    # a slow first contact is elastic although the coefficient says e = 0.2
    s = manual("two_disc", [(100., 128.), (140., 128.)], [(.04, 0.), (0., 0.)], (10., 12.), loss=.8)
    rec = {}
    st = run(s, 520, record=rec)
    assert [e[3] for e in rec["events"] if e[1] == "collision"] == [True] and st[-1, 9] == 0.
    # generated ids that used to pile up (combo / extrap / many_disc) run, with the budget closed, in both integrators
    for tid, mode, shape in ((459, "combo", None), (1077, "extrap", None), (1238, "train", "many_disc"), (460, "combo", "many_disc")):
        s = M.setup(tid, mode, shape); n = M.n_of(s)
        rec = {}
        st = M.trajectory(s, acts(tid), record=rec)
        Kin = M.kinetic(st, s)
        assert np.abs((Kin-Kin[0])-(st[:, 4*n]-st[:, 4*n+1])).max()/M.energy_scale(st[0], s) < 1e-12
        assert any(e[3] for e in rec["events"]) and len(rec["events"]) < 2000
        x = M.readout_target(st, s); r = s.geometry["radii"]
        assert all(np.linalg.norm(x[:, i]-x[:, j], axis=-1).min() > r[i]+r[j]-1e-6 for i in range(n) for j in range(i))
    # a tick is a function of the state at its start: continuation through a regularised cluster is bit-identical
    s = M.setup(459, "combo"); u = acts(459); st = M.trajectory(s, u)
    assert np.array_equal(M.advance(st[28], u, s, 27, 5), st[28:])


def test_reference_scan_files_are_consistent_with_the_code():
    """The stored scan (reference/physlaw) regenerates the stored certification records (same numbers, one source), every
    per-scene record carries its generator_scene_id, and nothing is certified beyond what the gates show."""
    import json
    res = json.loads((ROOT/"reference/physlaw/unequal_collisions_scan.json").read_text())
    cert = json.loads((ROOT/"reference/physlaw/unequal_collisions_certification.json").read_text())
    assert res["n_train"] == 1600 and res["ids"] == "train" and cert["certification_version"] == core.CERTIFICATION_VERSION
    assert scan.jsonable(scan.certification_records(NAME, res)) == cert["records"]
    scene_recs = [r for r in cert["records"] if "generator_scene_id" in r]
    assert {r["generator_scene_id"] for r in scene_recs} == {f"{NAME}/{s}" for s in collisions.TRAIN_SCENES} == set(res["by_scene"])
    assert scan.jsonable(scan.scene_records(NAME, res)) == scene_recs
    assert all(r["certification_level"] < 4 for r in cert["records"])            # I1a-vis / I8 are P7's: nothing is admitted yet
    for scene, blk in res["by_scene"].items():
        assert blk["I0"]["pass"] is True and blk["I2"]["share_met"] is False and blk["I2"]["pass"] is False
        for c, v in blk["I1a-obs"].items():
            assert v["status"] in ("pass", "boundary", "fail", "pending", "not_applicable")
            if v["status"] == "pass":
                assert v["r2"] >= scan.I1A_LINE and v["n"] >= 50
    assert res["I0"]["pass"] is True and res["I2"]["pass"] is False
    ad = adapter.LawExamAdapter(NAME)
    assert {c["coordinate"] for c in ad.param_table()} == set(M.COORDS) and not any(c["admitted"] for c in ad.param_table())

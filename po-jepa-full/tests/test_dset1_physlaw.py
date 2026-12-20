"""DSET1 (physics-learning dataset P1): common framework of the law-audit systems and the M1 / M2 reference implementations.

Spec v1.0 (project folder unified-plan/physics-dataset/2026-12-16_physics-learning-dataset-spec.md) §3.1, §3.3, §3.4, §3.6, §3.8,
§4.1, §8.1, §10; segment notes docs/segments/DSET1.md.
"""
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from po_jepa import datasets, simulation, systems, variants
from po_jepa.physlaw import adapter, certify, core, leakage, mechanics, render, time_index

ROOT = Path(__file__).resolve().parents[1]
# V14-integ: the P1/P2 systems with their spec=1 / spec=2 strings (the v1.4-only scenes registered after them have spec=4
# strings only; tests/test_v14_integ_law_spec4.py, test_v14_new_scenes.py and test_v14_split_scenes.py cover them)
LAW = core.IMPLEMENTED[:3]
KNOBS = "prand=train,spec=1,tubelet=pair"


def knobs_of(system, horizon=32):
    """The dataset knobs of a system: law systems carry their own spec version (M3 under spec v1.2: spec=2)."""
    if system not in LAW:
        return KNOBS
    return ("" if horizon == 32 else f"horizon={horizon},")+f"prand=train,spec={core.spec_version(system)},tubelet=pair"


@pytest.fixture
def use():
    olds = []

    def f(system, knobs=None, count=2000):
        knobs = knobs_of(system) if knobs is None else knobs
        olds.append(datasets._set_for_tests(datasets.DatasetSpec(system, count, knobs)))
        return systems.get()
    yield f
    for o in reversed(olds):
        datasets._set_for_tests(o)


def acts(system, tid, horizon=32):
    return core.expand(*core.commanded(system, tid, horizon), horizon)


# ———————————————————— registration and knobs ————————————————————

def test_registered_in_order_after_tabletop():
    assert datasets.SYSTEMS[12] == "tabletop"
    assert datasets.SYSTEMS[13:16] == LAW == core.ORDER[:len(LAW)] and datasets.LAW_SYSTEMS == core.IMPLEMENTED
    assert datasets.SYSTEMS[16:] == core.IMPLEMENTED[3:]      # V14-integ: v1.4 scenes (positions 16-23, stream indices 33-40)
    for name in LAW:
        assert datasets.SYSTEMS.index(name) == core.SYSTEM_INDEX[name]
        assert isinstance(systems.REGISTRY[name], systems.LawSystem)
    assert core.SYSTEM_INDEX["oscillator_net"] == 13 and core.SYSTEM_INDEX["dye_flow"] == 32 and len(core.ORDER) == 30  # V14-rotation: +2
    assert [core.SYSTEM_INDEX[n] for n in core.V14_NEW] == [33, 34, 35]
    assert set(systems.REGISTRY) == set(datasets.SYSTEMS) == set(variants.PARAMS)


def test_dataset_strings_require_spec_and_prand_and_2000():
    spec = datasets.parse("oscillator_net~tubelet=pair,spec=1,prand=combo:2000")
    assert spec.variant == "prand=combo,spec=1,tubelet=pair" and spec.knobs.spec == 1
    assert datasets.parse(f"forced_bodies~{spec.variant}:2000").knobs == spec.knobs
    for bad in ("oscillator_net:2000", "oscillator_net~prand=train:2000", "oscillator_net~spec=1:2000",
                "oscillator_net~spec=2,prand=train:2000", "oscillator_net~spec=1,prand=train,gain=2:2000",
                "oscillator_net~spec=1,prand=train,fps=8:2000", "oscillator_net~spec=1,prand=train:500",
                "oscillator_net~spec=1,prand=train,shape=n4:2000", "forced_bodies~spec=1,prand=train,shape=quad:2000",
                "oscillator_net~spec=1,prand=train,worlds=7:2000", "double_well~spec=1:200", "double_well~worlds=16:200"):
        with pytest.raises(ValueError):
            datasets.parse(bad)
    assert datasets.parse("oscillator_net~prand=extrap,shape=pentagon,spec=1,worlds=16:2000").knobs.worlds == 16


def test_new_variant_fields_do_not_change_old_hashes():
    """Error list 2026-12-16 CTX2: fields added to a registered frozen dataclass must not change old objects' hashes."""
    old = [f.name for f in fields(variants.Variant) if f.name not in ("spec", "worlds", "schedule")]      # DSET3: schedule (hash=False)
    for v in (variants.Variant(), variants.parse("double_well", "gain=2,prand=train"), variants.parse("pendulum", "tubelet=pair")):
        assert hash(v) == hash(tuple(getattr(v, n) for n in old))
        assert variants.format("double_well" if v.prand else "pendulum", v).find("spec") < 0
        assert "schedule" not in variants.format("double_well" if v.prand else "pendulum", v)


def test_existing_systems_bit_identical():
    """Golden SHA-256 of the 13 pre-DSET1 systems (29 dataset strings x ids 0 and 1803), captured on 67ebdaa before any change."""
    golden = json.loads((ROOT/"tests/data/dset1_golden.json").read_text())["entries"]
    checked = 0
    for key, want in sorted(golden.items()):
        tag, tid = key.rsplit("#", 1)
        scene, count = tag.rsplit("-", 1)
        spec = datasets.parse(f"{scene}:{count}")
        if spec.system == "tabletop":
            pytest.importorskip("mujoco")
        old = datasets._set_for_tests(spec)
        try:
            s = systems.get()
            if spec.system == "tabletop":
                st, fr = s.reference_trajectory(int(tid)), np.zeros(1)
            else:
                st, fr = s.frames(int(tid))
            c = systems.commanded_controls(int(tid))
        finally:
            datasets._set_for_tests(old)
        assert hashlib.sha256(np.ascontiguousarray(np.asarray(st, dtype=np.float64)).tobytes()).hexdigest() == want["states"], key
        assert hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest() == want["frames"], key
        assert hashlib.sha256(np.ascontiguousarray(c.values).tobytes()+np.ascontiguousarray(
            getattr(c, "starts_ticks", np.zeros(1))).tobytes()).hexdigest() == want["controls"], key
        checked += 1
    assert checked == 58


# ———————————————————— streams ————————————————————

def test_entropy_layout_and_reserved_streams(use):
    for name in LAW:
        i = core.SYSTEM_INDEX[name]
        assert core.entropy(name, 7, 0) == [1703, 1000+i, 7, 0]
        assert core.entropy(name, 7, 17, 3) == [1703, 1000+i, 7, 17, 3]
        assert core.entropy(name, 7, 20, 0) == [1703, 1000+i, 7, 20, 0]
        for bad in [s for s in range(2, 14) if s != core.STREAM_POLICY]:     # 9 is the shared policy stream
            with pytest.raises(ValueError):
                core.entropy(name, 7, bad)
        with pytest.raises(ValueError):
            core.entropy(name, 7, 17)
        with pytest.raises(ValueError):
            core.entropy(name, 7, 18, 1)
        use(name)
        assert simulation.seed_entropy(7, 1) == core.entropy(name, 7, 1)      # same as the registered pipeline's entropy
    # never routed through the active dataset (error list 2026-12-15)
    use("double_well", "", 200)
    assert core.entropy("forced_bodies", 7, 16) == [1703, 1014, 7, 16]


def test_commanded_actions_match_the_pipeline(use):
    for name in LAW:
        use(name)
        for tid in (0, 5, 1999):
            ref = simulation.sample_controls(tid)
            c = systems.commanded_controls(tid)
            assert np.array_equal(ref.values, c.values) and np.array_equal(ref.ends_ticks, c.ends_ticks)
            assert np.array_equal(systems.applied_ticks(tid, datasets.active().knobs, c), acts(name, tid))
        use(name, knobs_of(name, 64))
        long = systems.commanded_controls(3)
        assert isinstance(long, systems.LongControls)
        assert np.array_equal(acts(name, 3, 64)[:32], acts(name, 3))


# ———————————————————— coefficients ————————————————————

@pytest.mark.parametrize("name", LAW[:2])     # M3 draws on its identifiable coordinates (tests/test_dset2_collisions.py)
def test_params_draws(name):
    m = core.model(name)
    combos = {tuple(n for n, _ in c): c for c in m.COMBOS}
    zero_count = {n: 0 for n, c in m.COEFS.items() if isinstance(c, core.Coef) and c.p_zero}
    N = 600
    for tid in range(N):
        tr, meta = core.draw_params(name, m.COEFS, m.COMBOS, "train", tid)
        for c in m.COMBOS:          # train never lands in a combo corner
            assert not all(tr[n] != 0. and (lambda q: q >= .75 if s == "hi" else q < .25)(
                _quantile(m.COEFS[n], tr[n])) for n, s in c)
        for n in zero_count:
            zero_count[n] += tr[n] == 0.
        for n, c in m.COEFS.items():
            if isinstance(c, core.Coef) and tr[n] != 0.:
                assert c.lo <= tr[n] <= c.hi
        co, cm = core.draw_params(name, m.COEFS, m.COMBOS, "combo", tid)
        for n, s in combos[cm["combo"]]:
            q = _quantile(m.COEFS[n], co[n])
            assert (q >= .75 if s == "hi" else q < .25) and co[n] != 0.
        assert {k: v for k, v in co.items() if k not in cm["combo"]} == {k: v for k, v in tr.items() if k not in cm["combo"]}
        ex, em = core.draw_params(name, m.COEFS, m.COMBOS, "extrap", tid)
        c = m.COEFS[em["extrap"]]
        assert c.ext_lo <= ex[em["extrap"]] <= c.ext_hi
        assert {k: v for k, v in ex.items() if k != em["extrap"]} == {k: v for k, v in tr.items() if k != em["extrap"]}
    for n, k in zero_count.items():                  # exact zeros at the declared rate (minus the rejected corners)
        assert abs(k/N-m.COEFS[n].p_zero) < .07, (n, k/N)


def _quantile(c, x):
    return (math.log(x)-math.log(c.lo))/(math.log(c.hi)-math.log(c.lo)) if c.log else (x-c.lo)/(c.hi-c.lo)


def test_worlds_share_parameters_not_initial_values():
    m = core.model("oscillator_net")
    a, b = m.setup(3, worlds=16), m.setup(19, worlds=16)
    assert a.params == b.params and a.meta["param_id"] == 3
    assert not np.array_equal(a.geometry["x0"][:2], b.geometry["x0"][:2])
    assert m.setup(3, worlds=1).params == m.setup(1500, worlds=1).params
    assert m.setup(19).params != a.params


def test_initial_values_and_actions_independent_of_coefficients_and_modes():
    for name in LAW:
        m = core.model(name)
        for tid in (0, 11):
            base = m.setup(tid)
            for mode in ("combo", "extrap"):
                s = m.setup(tid, mode)
                assert np.array_equal(s.geometry["x0"], base.geometry["x0"]) and s.appearance["color_index"] == base.appearance["color_index"]
            over = m.setup(tid, params={"m0": 1.9})
            assert np.array_equal(over.geometry["x0"], base.geometry["x0"])


# ———————————————————— family split ————————————————————

def test_family_split_assertions():
    assert core.split_of(0) == "train" and core.split_of(1600) == "validation" and core.split_of(1999) == "test"
    p = core.derive(1812, "violation", "V1", 2.)
    assert p.split == "test"
    with pytest.raises(AssertionError):
        core.Piece(1812, "symmetry", "train")
    core.assert_test_pieces([p, core.derive(1999, "action_cf")])
    with pytest.raises(AssertionError):
        core.assert_test_pieces([core.derive(1700, "action_cf")])
    core.assert_training_mix(range(1600))
    with pytest.raises(AssertionError):
        core.assert_training_mix([3, 1600])
    with pytest.raises(ValueError):
        core.split_of(4000)
    assert core.split_of(2000) == "certification" and core.split_of(3999) == "certification"     # DSET2: reserved block


# ———————————————————— time index ————————————————————

def test_time_index_protocol():
    pair, dup = time_index.TimeIndex("pair"), time_index.TimeIndex("dup")
    assert pair.context_raw_frames(8) == tuple(range(-1, 9)) and len(pair.context_raw_frames(20)) == 10
    assert dup.context_raw_frames(8) == tuple(range(0, 9)) and len(dup.context_raw_frames(20)) == 9
    assert pair.context_feature_steps(12) == tuple(range(4, 13))
    assert pair.context_actions(12) == tuple(range(4, 12))
    assert pair.target_steps(12, 8) == tuple(range(13, 21)) and pair.target_actions(12, 8) == tuple(range(12, 20))
    assert pair.feature_frames(0) == (-1, 0) and dup.feature_frames(5) == (5, 5)
    pair.assert_context_frames(16, range(7, 17))
    for bad in (range(8, 17), range(6, 17), range(7, 16)):
        with pytest.raises(AssertionError):
            pair.assert_context_frames(16, bad)
    for t0, T in ((7, 1), (25, 8), (8, 25)):
        with pytest.raises(ValueError):
            pair.check_window(t0, T)
    fps8 = time_index.TimeIndex("pair", fps=8)
    assert fps8.step == .5 and fps8.context_raw_frames(8)[0] == -1 and len(fps8.context_raw_frames(8)) == 18
    assert fps8.action_of_step(17) == 8 and fps8.target_steps(8, 2) == (17, 18, 19, 20)
    rows = pair.table()
    assert len(rows) == 33 and rows[0]["frames"] == (-1, 0) and rows[32]["action_tick"] is None


def test_registered_test_starts_are_after_the_context(use):
    for name in LAW:
        use(name, knobs_of(name, core.horizon(name)))               # the system's own protocol (time_index.PROTOCOLS)
        for tid in range(1800, 2000):
            ticks = datasets.test_start_ticks(tid)
            if datasets.registered_context():   # CTX32 stage 2 (P2 v1.4 registered context): every registered start >= earliest
                assert ticks == tuple(s for s in datasets.REGISTERED_START_TICKS if s >= datasets.earliest_start(tid))
            else:
                assert len(ticks) == 2
            assert min(ticks) >= time_index.context_length(name)
            assert set(ticks) <= set(time_index.scan_starts(name)) and max(ticks)+8 <= core.horizon(name)
            assert datasets.test_start_ticks(datasets.donor_id(tid)) == ticks


# ———————————————————— prehistory, continuation ————————————————————

@pytest.mark.parametrize("name", LAW)
def test_prehistory_and_bitwise_continuation(name, use):
    m = core.model(name)
    for tid in (2, 5):
        s = m.setup(tid)
        u = acts(name, tid)
        st = m.trajectory(s, u)
        assert st.shape[0] == 34
        assert np.array_equal(st[0], m.initial(s))                                    # tick -1 is the drawn initial value
        assert np.array_equal(st[1], m.tick(st[0], np.zeros(2), s, tick_index=-1))      # zero-action pre-run tick
        for start in (0, 9, 23):
            assert np.array_equal(m.advance(st[start+1], u, s, start, 32-start), st[start+1:])
    sy = use(name)
    v = datasets.active().knobs
    full = sy.variant_trajectory(5, v)
    hid, frames = sy.frames(5)
    assert np.array_equal(sy.hidden(full), hid, equal_nan=True) and frames.shape == (33, 256, 256, 3)
    assert np.array_equal(sy.variant_trajectory(5, v, start=17, state=full[17]), full[17:])
    hp, fp = sy.frames_with_prev(5)
    assert np.array_equal(fp[1:], frames) and hp.shape[0] == 34
    assert np.array_equal(sy.draw(full[3:4], 5, v, ticks=[3]), frames[3:4])


def test_continuation_through_friction_events():
    m = core.model("forced_bodies")
    for tid in range(40):
        s = m.setup(tid)
        rec = {}
        st = m.trajectory(s, acts("forced_bodies", tid), record=rec)
        kinds = {e[1] for e in rec["events"]}
        if {"stick", "slip"} <= kinds:
            t = int(next(e[0] for e in rec["events"] if e[1] == "slip"))
            assert np.array_equal(m.advance(st[t+1], acts("forced_bodies", tid), s, t, 32-t), st[t+1:])
            return
    pytest.fail("no stick-slip trajectory among the first 40 ids")


# ———————————————————— physics ————————————————————

@pytest.mark.parametrize("name", LAW)
def test_energy_budget_closes(name):
    m = core.model(name)
    for tid in range(8):
        tr = m.truth(m.setup(tid), acts(name, tid))
        r = certify.energy_budget(tr["energy"], tr["work"], tr["dissipation"], tr["E_scale"])
        assert r["budget_residual"] < 1e-6


def test_m1_dumbbell_is_a_harmonic_oscillator():
    m = core.model("oscillator_net")
    s = next(m.setup(t, params={"gamma": 0.}) for t in range(20) if m.setup(t).geometry["topology"] == "dumbbell")
    geo = dict(s.geometry); rest = geo["rest"]; e = (rest[1]-rest[0])/np.hypot(*(rest[1]-rest[0]))
    geo["x0"] = rest+np.stack((5*e, -2*e)); geo["v0"] = np.zeros((2, 2))
    s = core.Setup(s.system, s.trajectory_id, s.params, s.meta, geo, s.appearance)
    x = m.readout_target(m.trajectory(s, np.zeros((32, 2))), s)
    m0, m1, k = s.params["m0"], s.params["m1"], s.params["k"]
    w = math.sqrt(k*(m0+m1)/(m0*m1))
    L = np.hypot(*(x[:, 1]-x[:, 0]).T)
    assert np.abs(L-(geo["lengths"][0]-7*np.cos(w*np.arange(34)))).max() < 1e-5


def test_m1_free_motion_conserves_momentum_and_angular_momentum():
    m = core.model("oscillator_net")
    s = m.setup(4, params={"gamma": 0.})
    rec = {}
    st = m.trajectory(s, np.zeros((32, 2)), record=rec)
    assert not rec["events"]
    P, L, E = m.momentum(st, s), m.angular_momentum(st, s), m.energy(st, s)
    assert np.abs(P-P[0]).max() < 1e-10 and np.abs(L-L[0]).max() < 1e-6 and np.abs(E-E[0]).max() < 1e-8*m.energy_scale(st[0], s)


def test_m1_response_to_force_scales_with_inverse_mass():
    """L2 on body 0: the initial acceleration from a known force is F0 u / m0."""
    m = core.model("oscillator_net")
    s = m.setup(8)
    x, v, _, _ = m.unpack(m.initial(s), m.n_of(s))
    a0, *_ = m.accel(x, v, np.zeros(2), s)
    a1, *_ = m.accel(x, v, np.array([.5, -.25]), s)
    assert np.allclose(a1[0]-a0[0], m.F0*np.array([.5, -.25])/s.params["m0"], atol=1e-14)
    assert np.allclose(a1[1:], a0[1:], atol=0)


def test_m2_friction_stop_time_and_static_friction():
    m = core.model("forced_bodies")
    s = next(m.setup(t) for t in range(60) if m.setup(t).geometry["n"] == 1)
    p = {**s.params, "gamma": 0., "mu": .25, "ratio": 1.4, "mode": "push0"}
    geo = {**s.geometry, "v0": np.array([[1.2, .5]])}
    s = core.Setup(s.system, s.trajectory_id, p, s.meta, geo, s.appearance)
    rec = {}
    u = np.zeros((32, 2)); u[10:] = [.15, 0.]               # |F0 u / m0| below mu_s ⇒ stays stuck
    if m.F0*.15/p["m0"] > .25*1.4:
        u[10:] = [.05, 0.]
    st = m.trajectory(s, u, record=rec)
    speed = np.hypot(1.2, .5)
    stick = [e for e in rec["events"] if e[1] == "stick"]
    assert stick and abs(stick[0][0]-(speed/.25-1.)) < 1e-8      # h_min refinement: ~2e-9 tick
    x = m.readout_target(st, s)[:, 0]
    assert np.array_equal(x[12], x[-1])                     # static friction holds against the small push
    u2 = np.zeros((32, 2)); u2[10:] = [.5, 0.]
    if m.F0*.5/p["m0"] <= .25*1.4:
        pytest.skip("this body is too heavy to break static friction at |u| = 0.5")
    rec2 = {}
    st2 = m.trajectory(s, u2, record=rec2)
    assert any(e[1] == "slip" and e[0] == 10. for e in rec2["events"])
    assert m.readout_target(st2, s)[-1, 0, 0] > x[-1, 0]


def test_m2_collision_conserves_momentum_and_energy():
    m = core.model("forced_bodies")
    s = next(m.setup(t) for t in range(60) if m.setup(t).geometry["n"] == 2)
    p = {**s.params, "gamma": 0., "mu": 0., "m0": .7, "m1": 1.6}
    geo = {**s.geometry, "x0": np.array([[100., 128.], [160., 131.]]), "v0": np.array([[3., 0.], [-1., 0.]])}
    s = core.Setup(s.system, s.trajectory_id, p, s.meta, geo, s.appearance)
    rec = {}
    st = m.trajectory(s, np.zeros((32, 2)), record=rec)
    assert [e[1] for e in rec["events"]][:1] == ["collision"]
    t_hit = rec["events"][0][0]
    before = int(math.floor(t_hit))+1 - 1      # frame index of the tick before the hit
    after = before+2
    P, E = m.momentum(st, s), m.energy(st, s)
    assert np.abs(P[after]-P[before]).max() < 1e-10 and abs(E[after]-E[before]) < 1e-10


def test_m2_modes():
    m = core.model("forced_bodies")
    s = next(m.setup(t) for t in range(80) if m.setup(t).geometry["n"] == 3)
    x, v, _, _ = m.unpack(m.initial(s), 3)
    u = np.array([.4, -.2])
    ext = {mode: m.external(x, v, u, core.Setup(s.system, 0, {**s.params, "mode": mode}, s.meta, s.geometry, s.appearance))
           for mode in mechanics.MODES_M2}
    ms = np.array([s.params[f"m{i}"] for i in range(3)])
    assert np.allclose(ext["push0"][0], m.F0*u/ms[0]) and not ext["push0"][1:].any()
    assert np.allclose(ext["uniform"], m.F0*u[None]/ms[:, None])
    assert np.allclose(ext["gravity"], m.G0*u[None].repeat(3, 0))
    assert np.isnan(m.coordinates(core.Setup(s.system, 0, {**s.params, "mode": "gravity"}, s.meta, s.geometry, s.appearance))["log_m0"])


@pytest.mark.parametrize("name,op", [("oscillator_net", "V1"), ("oscillator_net", "V2"), ("oscillator_net", "V3"),
                                     ("forced_bodies", "V1"), ("forced_bodies", "V3")])
def test_violation_only_after_t_v(name, op):
    m = core.model(name)
    s = m.setup(6)
    if name == "forced_bodies":
        s = core.Setup(s.system, 6, {**s.params, "mu": .2, "gamma": 0.}, s.meta, s.geometry, s.appearance)
    u = acts(name, 6)
    clean = m.trajectory(s, u)
    dose = .02 if (name, op) == ("oscillator_net", "V1") else 1.      # gamma -> -1 would blow the net up within the horizon
    bad = m.trajectory(m.with_violation(s, op, dose, 14), u)
    assert np.array_equal(clean[:16], bad[:16]) and not np.array_equal(clean[16:], bad[16:])


# ———————————————————— rendering ————————————————————

@pytest.mark.parametrize("name", LAW)
def test_rendering_is_resolution_independent_and_hides_coefficients(name):
    m = core.model(name)
    s = m.setup(9)
    st = m.trajectory(s, acts(name, 9))
    x = m.readout_target(st, s)
    for R in render.RESOLUTIONS:
        img = m.draw(st[10:11], s, R)
        assert img.shape == (1, R, R, 3) and img.dtype == np.uint8
        # the driven body's colour blob is centred on its position at every resolution (within half an output pixel + AA)
        col = s.appearance["colors"][0]
        mask = (np.abs(img[0].astype(float)-col).sum(-1) < 30)
        ii, jj = np.nonzero(mask)
        cx, cy = (jj.mean()+.5)*256/R, 256-(ii.mean()+.5)*256/R
        assert abs(cx-x[10, 0, 0]) < 1. and abs(cy-x[10, 0, 1]) < 1.
    other = core.Setup(s.system, 9, {**s.params, "m0": s.params["m0"]*1.7}, s.meta, s.geometry, s.appearance)
    assert np.array_equal(m.draw(st[:3], s), m.draw(st[:3], other))       # the same states draw the same frames
    assert render.Canvas(1, 256).finish().shape == (1, 256, 256, 3)
    grid = render.Canvas(1, 256).image[0]
    assert np.array_equal(np.rint(grid).astype(np.uint8), systems._background().astype(np.uint8))


def test_appearance_independent_and_distinct():
    for name in LAW:
        m = core.model(name)
        for tid in range(30):
            a = m.setup(tid).appearance
            assert np.array_equal(a["colors"], m.setup(tid, "extrap").appearance["colors"])     # stream 14 only, not the mode
            c = a["colors"]
            d = np.linalg.norm(c[:, None]-c[None], axis=-1)+np.eye(len(c))*1e9
            assert d.min() >= core.MIN_COLOR_DISTANCE


# ———————————————————— exam adapter, certification, leakage utilities ————————————————————

@pytest.mark.parametrize("name", LAW)
def test_exam_adapter(name):
    ad = adapter.LawExamAdapter(name)
    assert isinstance(ad, adapter.ExamAdapter)
    tid = 1803
    tr = ad._truth(tid)
    st = ad.true_state(tid, 12)
    same = ad.simulate(st, None, ad.actions(tid)[12:20], 8)
    assert np.array_equal(same, tr["states"][13:22])
    m = core.model(name)
    s = ad.setup(tid)
    # with friction / damping on the moving body the response is mass dependent; compare the wrong-mass rollout
    diff = ad.simulate(st, {"m0": s.params["m0"]*2.5 if s.params["m0"] < 1.2 else s.params["m0"]/2.5},
                       ad.actions(tid)[12:20], 8)
    assert not np.array_equal(diff, same) or not ad.actions(tid)[12:20].any()
    h = m.hidden(tr["states"], s)
    v = ad.velocity_target(h[:-1], h[1:])
    assert np.allclose(v[:, :m.n_of(s)], np.diff(m.readout_target(tr["states"], s), axis=0), equal_nan=True)
    w = adapter.Window(tid, 12, 8)
    assert set(ad.applicability_mask(w)) == set(m.LAWS) and ad.observability(w)
    with pytest.raises(ValueError):
        ad.applicability_mask(adapter.Window(tid, 4, 8))
    with pytest.raises(NotImplementedError):
        ad.theta_hat({}, "vis")
    ad.attach_estimator("obs", lambda ctx: {"log_m0": 0.})
    assert ad.theta_hat({}, "obs") == {"log_m0": 0.}
    assert len(ad.time_index(tid)) == core.horizon(name)+1 and ad.render(tr["states"][:2], s).shape == (2, 256, 256, 3)
    lq = ad.law_quantities(m.readout_target(tr["states"], s), s.params)
    assert lq["kinetic"].shape == (core.horizon(name)+1,)
    assert {c["coordinate"] for c in ad.param_table()} == set(m.COORDS)


def test_certification_ladder():
    c = core.Certification("oscillator_net", "log_m0", "param")
    assert c.level == 0 and c.failure_reason == "simulation: I0 pending"
    c.set("I0", "pass")
    assert c.level == 1 and c.failure_reason.startswith("observation: I3")
    for g in ("I3", "I6", "I7"):
        c.set(g, "pass")
    c.set("I8", "boundary")
    assert c.level == 1 and c.failure_reason == "observation: I8 boundary"
    c.set("I8", "pass")
    for g in ("I1a-obs", "I1b", "I2", "I1a-vis"):
        c.set(g, "pass")
    assert c.level == 3
    rec = c.record()
    assert rec["certification_level"] == 3 and rec["certification_version"] == core.CERTIFICATION_VERSION
    with pytest.raises(ValueError):
        c.set("I4", "ok")


def test_statistics_helpers():
    assert certify.dkw_halfwidth(100_000) == pytest.approx(.0043, abs=1e-4)
    assert certify.dkw_halfwidth(10_000) == pytest.approx(.0136, abs=1e-4)
    g = np.random.Generator(np.random.PCG64(0))
    assert certify.distribution_equivalence(g.random(100_000), lambda x: x)["pass"]
    assert not certify.distribution_equivalence(g.random(100_000)**1.1, lambda x: x)["pass"]
    assert certify.judge(.7, (.65, .75), .6) == "pass" and certify.judge(.62, (.55, .7), .6) == "boundary"
    assert certify.judge(.5, (.4, .55), .6) == "fail"
    groups = np.repeat(np.arange(50), 3)
    for tr, te in leakage.family_folds(groups):
        assert not set(groups[tr]) & set(groups[te])
    img = np.zeros((2, 256, 256, 3), np.uint8); img[:, :8, :8] = 255
    small = leakage.downsample(img)
    assert small.shape == (2, 32, 32, 3) and small[0, 0, 0, 0] == 1. and small[0, 0, 1, 0] == 0.
    e = [(1.5, "wall", (0, 1), False), (3.0, "wall", (1, 2), True)]
    assert certify.match_events([(1.503, "wall", (0, 1), False)], e)["rate"] == 1.
    assert certify.match_events([(1.52, "wall", (0, 1), False)], e)["rate"] == 0.


def test_earliest_window_check_uses_the_prehistory_frame():
    m = core.model("forced_bodies")
    pos = []
    for tid in range(30):
        s = m.setup(tid)
        pos.append(m.readout_target(m.trajectory(s, acts("forced_bodies", tid)), s)[:, 0])
    r = time_index.earliest_window_velocity_check(np.array(pos))
    assert r["n_first"] == 30 and r["n_later"] == 240 and 0. <= r["ks_distance"] <= 1.


def test_friction_stops_converge_and_only_when_friction_wins():
    """2-D friction (error list 2026-12-16 DSET1): a body stops only if |a_ext| < mu_k (else its velocity swings past 0);
    stop times agree between 64 and 256 substeps to 1e-5 tick and the energy budget closes."""
    m = core.model("forced_bodies")
    for tid in range(6):
        s = m.setup(tid); u = acts("forced_bodies", tid)
        ev = {}
        for sub in (64, 256):
            rec = {}
            m.trajectory(s, u, substeps=sub, record=rec)
            ev[sub] = [e for e in rec["events"] if e[1] in ("stick", "reverse")]
            assert not any(e[1] == "reverse" for e in ev[sub])
        assert [e[2] for e in ev[64]] == [e[2] for e in ev[256]]
        assert all(abs(a[0]-b[0]) < 1e-5 for a, b in zip(ev[64], ev[256]))


def test_static_friction_holds_between_mu_k_and_mu_s():
    """A resting body with mu_k < |a_ext| <= mu_s stays stuck (static, not kinetic, threshold)."""
    m = core.model("forced_bodies")
    s = next(m.setup(t) for t in range(60) if m.setup(t).geometry["n"] == 1)
    p = {**s.params, "gamma": 0., "mu": .3, "ratio": 1.5, "mode": "gravity"}       # a_ext = G0 u, independent of m
    geo = {**s.geometry, "v0": np.zeros((1, 2))}
    s = core.Setup(s.system, s.trajectory_id, p, s.meta, geo, s.appearance)
    u = np.zeros((32, 2)); u[4:] = [.4/m.G0, 0.]                                  # |a_ext| = 0.4 in (0.3, 0.45]
    x = m.readout_target(m.trajectory(s, u), s)[:, 0]
    assert np.array_equal(x[0], x[-1])


def test_appearance_uses_stream_14_only():
    for name in LAW:
        m = core.model(name)
        for tid in range(10):
            a = m.setup(tid).appearance
            n = len(a["color_index"])
            want = core.rng(name, tid, core.STREAM_APPEARANCE).permutation(len(core.PALETTES["main"]))[:n]
            assert a["color_index"] == tuple(int(i) for i in want)


def test_friction_stop_only_when_friction_wins_unit():
    """_friction_risk: a slow body is stoppable iff |a_ext| < mu_k."""
    m = core.model("forced_bodies")
    s0 = next(m.setup(t) for t in range(60) if m.setup(t).geometry["n"] == 1)
    s = core.Setup(s0.system, 0, {**s0.params, "gamma": 0., "mu": .3, "ratio": 1.2, "mode": "gravity"}, s0.meta,
                   s0.geometry, s0.appearance)
    y = m.initial(s).copy(); y[2:4] = [1e-4, 0.]
    for a, want in ((.2, True), (.4, False)):
        risky, can = m._friction_risk(y, 1/64, 1, s, np.array([0., a/m.G0]), False)
        assert risky == [0] and bool(can[0]) is want


# ———————————————————— continuous event detection (Codex DSET1 review, P1) ————————————————————

def _m2_setup(n, x0, v0):
    m = core.model("forced_bodies")
    s = next(m.setup(t) for t in range(60) if m.setup(t).geometry["n"] == n)
    p = {**s.params, "gamma": 0., "mu": 0.}
    geo = {**s.geometry, "x0": np.array(x0, dtype=float), "v0": np.array(v0, dtype=float)}
    return m, core.Setup(s.system, s.trajectory_id, p, s.meta, geo, s.appearance)


def test_grazing_collision_inside_one_substep_is_detected():
    """Both substep endpoints are outside contact but the discs overlap by 2.5e-4 px mid-step (Codex repro)."""
    m, s = _m2_setup(2, [[100., 100.], [100.125, 100.+math.sqrt(399.99)]], [[8., 0.], [-8., 0.]])
    rec = {}
    st = m.trajectory(s, np.zeros((32, 2)), record=rec)
    hits = [e for e in rec["events"] if e[1] == "collision"]
    assert hits and abs(hits[0][0]-(-1.+.025/16)) < 1e-9     # contact at dx = 0.1 (dy² = 399.99): 0.025 px at 16 px/tick
    wall = next(e[0] for e in rec["events"] if e[1] == "wall")
    P = m.momentum(st, s)[:int(math.floor(wall))+1]           # frames before the first wall contact
    assert np.abs(P-P[0]).max() < 1e-9
    x = m.readout_target(st, s)
    d = np.hypot(*(x[:, 1]-x[:, 0]).T)
    assert d.min() >= 2*m.RADIUS-1e-6


def test_contact_at_step_start_reflects_instead_of_passing_through():
    m, s = _m2_setup(1, [[10., 128.]], [[-1., 0.]])
    rec = {}
    st = m.trajectory(s, np.zeros((32, 2)), record=rec)
    assert rec["events"][0][1] == "wall" and rec["events"][0][0] == -1.
    x = m.readout_target(st, s)[:, 0, 0]
    assert x.min() >= m.RADIUS and np.allclose(np.diff(x), 1.)


def test_collision_detection_is_stable_under_substep_halving():
    """First collision times agree between 64 and 128 substeps for near-grazing pairs (no endpoint-only misses)."""
    rng = np.random.default_rng(3)
    for _ in range(12):
        dy = rng.uniform(19.995, 19.99999)
        dx = math.sqrt(400.-dy**2)+rng.uniform(.01, .25)       # starts outside contact, grazes within the first substeps
        m, s = _m2_setup(2, [[100., 100.], [100.+dx, 100.+dy]], [[8., 0.], [-8., 0.]])
        first = []
        for sub in (64, 128):
            rec = {}
            m.trajectory(s, np.zeros((32, 2)), substeps=sub, record=rec)
            first.append(next((e[0] for e in rec["events"] if e[1] == "collision"), None))
        assert first[0] is not None and first[1] is not None and abs(first[0]-first[1]) < 1e-6


def test_i6_status_needs_evidence():
    import importlib.util
    spec = importlib.util.spec_from_file_location("physlaw_scan", ROOT/"tools"/"physlaw_scan.py")
    scan = importlib.util.module_from_spec(spec); spec.loader.exec_module(scan)
    ok = {"r2": -.01, "upper": .02}
    I = lambda a, g, c, d: {"I6a": {"results": {"x": a}}, "I6b": {"gbt": {"x": g}, "cnn": {"x": c}}, "I6d": {"results": {"x": d}}}
    assert scan.i6_status(I(ok, ok, ok, {"r2": 0.}), "x", 400) == "pass"
    nan = {"r2": float("nan"), "upper": float("nan")}
    assert scan.i6_status(I(nan, nan, nan, nan), "x", 400) == "pending"
    assert scan.i6_status(I(ok, ok, ok, {"r2": 0.}), "x", 100) == "pending"
    assert scan.i6_status(I(ok, ok, {"r2": -.01, "upper": .1}, {"r2": 0.}), "x", 400) == "boundary"
    assert scan.i6_status(I(ok, ok, {"r2": .03, "upper": .1}, {"r2": 0.}), "x", 400) == "fail"
    assert scan.i6_status(I(ok, ok, ok, {"r2": .02}), "x", 400) == "fail"


def test_shallow_graze_off_centre_in_a_substep():
    """Closest approach at 1/16 of the substep, depth 2e-6 px: the interior Hermite samples see no overlap; the pair's
    closest-approach time must catch it and the event time must be the entry inside [0, s h], not near the step end."""
    m, s = _m2_setup(2, [[100., 100.], [101., 120.]], [[0., 0.], [0., 0.]])
    h = 1/64
    dy = 20.-2e-6
    y = m.pack(np.array([[100., 100.], [100.+.015625, 100.+dy]]), np.array([[8., 0.], [-8., 0.]]), 0., 0.)
    events = []
    m.substep(y, np.zeros(2), h, s, False, 0., events)
    hits = [e for e in events if e[1] == "collision"]
    tau = (.015625-math.sqrt(400.-dy**2))/16.
    assert hits and abs(hits[0][0]-tau) < 1e-12


def test_wall_enter_and_leave_inside_a_substep():
    """Moving slowly into the wall while pushed away: the disc dips below contact and returns within one substep (endpoints
    both outside); the cubic Hermite interpolant through (x, v) must see the dip and the event lands at the entry time."""
    m, s = _m2_setup(1, [[100., 128.]], [[0., 0.]])
    h = 1/64
    u = np.array([.5, 0.])
    a = m.accel(np.array([[50., 128.]]), np.array([[1e-3, 0.]]), u, s)[0][0, 0]
    assert a > 0.
    vx = .3*h*a
    eps = .5*vx**2/(2*a)
    y = m.pack(np.array([[m.RADIUS+eps, 128.]]), np.array([[-vx, 0.]]), 0., 0.)
    events = []
    out = m.substep(y, u, h, s, False, 0., events)
    walls = [e for e in events if e[1] == "wall"]
    tau = (vx-math.sqrt(vx**2-2*a*eps))/a
    assert walls and abs(walls[0][0]-tau) < 1e-9
    assert m.unpack(out, 1)[0][0, 0] >= m.RADIUS


# ———————————————————— Codex DSET1-fix1 review: curved grazes, contact at the step start, return after a bounce ————————————————————

def _m2_custom(n, **params):
    m = core.model("forced_bodies")
    s = next(m.setup(t) for t in range(200) if m.setup(t).geometry["n"] == n)
    return m, core.Setup(s.system, s.trajectory_id, {**s.params, "gamma": 0., "mu": 0., **params}, s.meta, s.geometry, s.appearance)


def test_curved_graze_between_any_fixed_samples():
    """Relative acceleration (0, 1): closest approach at h/16 with depth 1e-6 px, both ends clear (Codex fix1 repro 1)."""
    m, s = _m2_custom(2, mode="uniform", m0=1., m1=.5)
    h = 1/64; tc = h/16; dy = 20.-1e-6
    u = np.array([0., 1./m.F0])
    x = np.array([[100., 100.], [100.-6*tc, 100.+dy+.5*tc**2]]); v = np.array([[-3., 0.], [3., -tc]])
    first = []
    for parts in (1, 2, 4):                                    # 64, 128, 256 substeps per tick over the same 1/64 tick
        y, events = m.pack(x, v, 0., 0.), []
        for k in range(parts):
            y = m.substep(y, u, h/parts, s, False, k*h/parts, events)
        hit = [e[0] for e in events if e[1] == "collision"]
        assert hit
        first.append(hit[0])
    assert max(first)-min(first) < 1e-9 and abs(first[0]-1.314082488e-4) < 1e-9


def test_wall_graze_off_the_sample_grid():
    """a = 0.75 away from the wall, vx = -a h/16, start gap 0.25 vx²/a: the dip is 1.8e-7 px deep at h/16."""
    m, s = _m2_custom(1, mode="gravity")
    h = 1/64; a = .75
    u = np.array([a/m.G0, 0.])
    vx = -a*h/16; eps = .25*vx**2/a
    events = []
    out = m.substep(m.pack(np.array([[m.RADIUS+eps, 128.]]), np.array([[vx, 0.]]), 0., 0.), u, h, s, False, 0., events)
    tau = (-vx-math.sqrt(vx**2-2*a*eps))/a
    assert [e[1] for e in events] == ["wall"] and abs(events[0][0]-tau) < 1e-10
    assert m.unpack(out, 1)[0][0, 0] > m.RADIUS


def test_contact_at_step_start_is_a_zero_time_event():
    """At the wall moving in, pushed out (Codex fix1 repro 2): reflect at t = 0, not at the step end."""
    m, s = _m2_custom(1, mode="gravity")
    h = 1/64
    events = []
    out = m.substep(m.pack(np.array([[10., 128.]]), np.array([[-.001, 0.]]), 0., 0.), np.array([.75/m.G0, 0.]), h, s, False, 0., events)
    assert [(e[0], e[1]) for e in events] == [(0., "wall")]
    x, v, _, _ = m.unpack(out, 1)
    assert abs(v[0, 0]-(.001+.75*h)) < 1e-12 and abs(x[0, 0]-(10.+.001*h+.375*h*h)) < 1e-12


def test_return_to_the_wall_after_a_bounce_in_the_same_substep():
    """At the wall moving in, pushed in (Codex fix1 repro 3). Before WALLC1 it bounced every 2 v / a = 0.002667 tick (the start
    of a Zeno sequence); a 0.001 px/tick approach of a pressed disc is now a plastic entry into wall contact (WALLC1): one
    event at 0, the disc stays exactly on the wall. Never passes through."""
    m, s = _m2_custom(1, mode="gravity")
    h = 1/64
    events = []
    out = m.substep(m.pack(np.array([[10., 128.]]), np.array([[-.001, 0.]]), 0., 0.), np.array([-.75/m.G0, 0.]), h, s, False, 0., events)
    assert [(e[0], e[1]) for e in events] == [(0., "wall_contact")]
    assert m.unpack(out, 1)[0][0, 0] == m.RADIUS and m.unpack(out, 1)[1][0, 0] == 0.


def test_start_inside_a_wall_is_rejected_or_treated_as_contact():
    m, s = _m2_custom(1, mode="gravity")
    events = []
    out = m.substep(m.pack(np.array([[10.-1e-12, 128.]]), np.array([[-1., 0.]]), 0., 0.), np.zeros(2), 1/64, s, False, 0., events)
    assert [(e[0], e[1]) for e in events] == [(0., "wall")] and m.unpack(out, 1)[1][0, 0] == 1.
    with pytest.raises(RuntimeError, match="penetrates"):
        m.substep(m.pack(np.array([[10.-1e-3, 128.]]), np.array([[-1., 0.]]), 0., 0.), np.zeros(2), 1/64, s, False, 0., [])


def test_curved_graze_with_relative_motion_along_y():
    """The same curved graze with the axes swapped (the pair polynomial needs both components)."""
    m, s = _m2_custom(2, mode="uniform", m0=1., m1=.5)
    h = 1/64; tc = h/16; dx = 20.-1e-6
    u = np.array([1./m.F0, 0.])
    x = np.array([[100., 100.], [100.+dx+.5*tc**2, 100.-6*tc]]); v = np.array([[0., -3.], [-tc, 3.]])
    events = []
    m.substep(m.pack(x, v, 0., 0.), u, h, s, False, 0., events)
    hit = [e[0] for e in events if e[1] == "collision"]
    assert hit and abs(hit[0]-1.314082488e-4) < 1e-9


class _SpringOnly(mechanics.OscillatorNet):
    """M1 integrator with disc contact switched off (dataset v1.3 / F1 turned it on for M1): the fixtures below put discs
    closer than 2r on purpose, to exercise the spring-direction, certificate and wall machinery that M1 still uses."""
    COLLIDE = False
    CONTACT = False


def _short_spring_state():
    """Codex fix2 repro: a triangle whose discs 0 and 1 are 0.04 px apart (fast rotating short spring) next to the wall."""
    m = _SpringOnly()
    b = next(m.setup(t) for t in range(100) if m.setup(t).geometry["topology"] == "triangle")
    s = core.Setup(b.system, b.trajectory_id, {**b.params, "m0": .5, "m1": .5, "m2": .5, "k": .5, "gamma": 0.}, b.meta,
                   {**b.geometry, "lengths": np.full(3, 50.)}, b.appearance)
    x = np.array([[9.000814393218477, 100.], [9.022977559958065, 99.96562380106835], [97.25836333470222, 104.22513715071884]])
    v = np.array([[-.037070875083842214, -3.125655113764279], [.7967609249228221, 3.0334917299918125],
                  [-3.583583528104433, 1.916198131558775]])
    return m, s, m.pack(x, v, 0., 0.)


def _first_wall(m, s, y, u, h, parts):
    yy, events = y.copy(), []
    for k in range(parts):
        yy = m.substep(yy, u, h/parts, s, False, k*h/parts, events)
    return [e[0] for e in events if e[1] == "wall" and e[2] == (0, 0)], yy


def test_wall_hit_of_a_fast_short_spring():
    """Codex fix2 repro: an interpolant of the step stays 1e-5 px clear of the wall but the trajectory enters it
    (independent DOP853 reference of the review: first contact at 0.0143227620562 tick)."""
    m, s, y = _short_spring_state()
    h = 1/64
    first = []
    for parts in (1, 16, 64):
        wall, _ = _first_wall(m, s, y, np.zeros(2), h, parts)
        assert wall
        first.append(wall[0])
    # the event exists at every partition and its time converges to the reference; what is left at 1/64 is the RK4 error
    # of this stiff state (the short spring turns by 2.4 rad per substep) on the steps before the certificate refines
    err = [abs(t-0.0143227620562) for t in first]
    assert err[0] < 5e-7 and err[1] < 5e-8 and err[2] < 1e-9


def _a_max_on_step(m, s, y, u, h, parts=4096):
    """Largest |a_i| on [0, h] by fine RK4 (no events assumed)."""
    n = m.n_of(s); out = np.zeros(n); yy = y.copy()
    for k in range(parts+1):
        x, v, _, _ = m.unpack(yy, n)
        out = np.maximum(out, np.hypot(*m.accel(x, v, u, s, False)[0].T))
        yy = m.rk4(yy, u, h/parts, s, False)
    return out


def _near_wall_triangle():
    """Codex fix3 repro: masses 2, k = K_A / 2, discs 1 and 2 about 0.015 px from disc 0, disc 0 6e-5 px above the wall; the
    acceleration peaks inside the step at 1.9x the larger end value (reference: wall contact at 0.0133018858 tick)."""
    m = _SpringOnly()
    b = next(m.setup(t) for t in range(100) if m.setup(t).geometry["topology"] == "triangle")
    s = core.Setup(b.system, b.trajectory_id, {**b.params, "m0": 2., "m1": 2., "m2": 2., "k": mechanics.K_A/2, "gamma": 0.},
                   b.meta, {**b.geometry, "lengths": np.full(3, 50.)}, b.appearance)
    return m, s


def test_acceleration_bound_covers_the_whole_step():
    """accel_bound is an upper bound of every body's |a| on the step, also when the peak is inside it."""
    h = 1/64
    m, s, y = _short_spring_state()
    x, v, _, _ = m.unpack(y, 3)
    assert np.all(m.accel_bound(x, v, np.zeros(2), s, False, h) >= _a_max_on_step(m, s, y, np.zeros(2), h))
    g = np.random.default_rng(5)
    for name in ("oscillator_net", "forced_bodies"):
        m = core.model(name)
        for t in range(12):
            s = m.setup(t); n = m.n_of(s)
            y = m.initial(s); u = g.uniform(-1., 1., 2)
            for op in (None,)+tuple(m.VIOLATIONS):
                sv = s if op is None else m.with_violation(s, op, .5, 0)
                x, v, _, _ = m.unpack(y, n)
                yy, peak = y.copy(), np.zeros(n)
                for k in range(257):
                    xx, vv, _, _ = m.unpack(yy, n)
                    peak = np.maximum(peak, np.hypot(*m.accel(xx, vv, u, sv, op is not None)[0].T))
                    yy = m.rk4(yy, u, h/256, sv, op is not None)
                # equality up to round-off when the bound is attained (constant forces)
                assert np.all(m.accel_bound(x, v, u, sv, op is not None, h)*(1+1e-12) >= peak), (name, t, op)


def test_base_class_has_no_default_acceleration_bound():
    with pytest.raises(NotImplementedError):
        mechanics.DiscSystem.accel_bound(core.model("forced_bodies"), None, None, None, None, False, 1/64)


def test_pushed_into_the_wall_from_a_degenerate_contact():
    """Codex fix3 P2: g = g' = g'' = 0 at the wall, then the springs push disc 0 in. Never a silent penetration. WALLC1: the
    start state is in the wall contact set (gap 0, normal velocity 0), so disc 0 is held on the wall by the contact force."""
    m, s = _near_wall_triangle()
    y = m.pack(np.array([[128., 9.], [108., 9.], [148., 9.]]), np.array([[0., 0.], [0., 1.], [0., 1.]]), 0., 0.)
    events = []
    out = m.substep(y, np.zeros(2), 1/64, s, False, 0., events)
    assert m._walls(y, 3) == ((0, 2),)
    assert m.unpack(out, 3)[0][0, 1] >= m.RADIUS-mechanics.PEN_TOL and not [e for e in events if e[1] == "wall"]


def test_pair_certificate_uses_the_bounds_of_both_bodies():
    """Disc 1 (light) is pushed towards disc 0 (heavy) from rest: the gap closes with a1 - a0 = 1.5 F, more than the
    bound of either body alone would allow for; the collision inside the substep must be found.
    WALLC2: the pair meets at sqrt(3 F g0) = 0.033 px/tick < V_CONTACT while pressed together, so the impact is now the
    plastic entry into persistent contact ("contact_start", not the elastic "collision"); the event time is still exact."""
    m, s = _m2_custom(2, mode="uniform", m0=2., m1=.5)
    h = 1/64; F = m.F0; g0 = .5*F*h*h
    y = m.pack(np.array([[120.+g0, 100.], [100., 100.]]), np.zeros((2, 2)), 0., 0.)
    events = []
    out = m.substep(y, np.array([1., 0.]), h, s, False, 0., events)
    assert events and events[0][1] == "contact_start" and abs(events[0][0]-math.sqrt(2*g0/(1.5*F))) < 1e-9
    x = m.unpack(out, 2)[0]
    assert abs(math.hypot(*(x[1]-x[0]))-20.) <= 1e-9                       # held at contact, no penetration


def test_zero_length_spring_at_an_rk4_stage_is_not_accepted():
    """Codex fix4 P1: the true distance stays > 2e-4 px but the first RK4 stage puts both discs on one point; the step
    must be redone on halves, not returned as NaN (closed form of the two-body spring along x)."""
    m = _SpringOnly()
    b = next(m.setup(t) for t in range(100) if m.setup(t).geometry["topology"] == "dumbbell")
    k = mechanics.K_A/2
    s = core.Setup(b.system, b.trajectory_id, {**b.params, "m0": 1., "m1": 1., "k": k, "gamma": 0.}, b.meta,
                   {**b.geometry, "lengths": np.array([50.])}, b.appearance)
    d0, v0, h = 1/2048, 1/32, 1/64
    y = m.pack(np.array([[100., 100.], [100.+d0, 100.]]), np.array([[v0, 0.], [-v0, 0.]]), 0., 0.)
    assert not np.isfinite(m.rk4(y, np.zeros(2), h, s, False)).all()          # the raw step is the failing one
    events = []
    out = m.substep(y, np.zeros(2), h, s, False, 0., events)
    w = math.sqrt(2*k)
    d = 50.+(d0-50.)*math.cos(w*h)-2*v0/w*math.sin(w*h)
    dv = -(d0-50.)*w*math.sin(w*h)-2*v0*math.cos(w*h)
    x, v, _, _ = m.unpack(out, 2)
    assert np.isfinite(out).all() and not events
    assert abs(x[1, 0]-x[0, 0]-d) < 1e-9 and abs(x[0, 0]+x[1, 0]-200.-d0) < 1e-12 and abs(v[1, 0]-v[0, 0]-dv) < 1e-8


@pytest.mark.parametrize("shift", [-1e-4, -1e-9, -1e-12, 0., 1e-9])
def test_spring_shorter_than_its_motion_per_step_is_refined(shift):
    """Codex fix5 review (independent check): next to the zero-length-stage state the raw RK4 step is finite but the
    discs pass through each other (relative velocity -0.0625 instead of +0.0446). The step must be refined."""
    m = _SpringOnly()
    b = next(m.setup(t) for t in range(100) if m.setup(t).geometry["topology"] == "dumbbell")
    k = mechanics.K_A/2
    s = core.Setup(b.system, b.trajectory_id, {**b.params, "m0": 1., "m1": 1., "k": k, "gamma": 0.}, b.meta,
                   {**b.geometry, "lengths": np.array([50.])}, b.appearance)
    d0, v0, h = 1/2048+shift, 1/32, 1/64
    y = m.pack(np.array([[100., 100.], [100.+d0, 100.]]), np.array([[v0, 0.], [-v0, 0.]]), 0., 0.)
    out = m.substep(y, np.zeros(2), h, s, False, 0., [])
    w = math.sqrt(2*k)
    d = 50.+(d0-50.)*math.cos(w*h)-2*v0/w*math.sin(w*h)
    dv = -(d0-50.)*w*math.sin(w*h)-2*v0*math.cos(w*h)
    x, v, _, _ = m.unpack(out, 2)
    assert d > 0. and abs(x[1, 0]-x[0, 0]-d) < 1e-9 and abs(v[1, 0]-v[0, 0]-dv) < 1e-7
    assert abs(m.energy(out[None], s)[0]-m.energy(y[None], s)[0]) < 1e-9


def test_step_resolved_threshold_and_error_at_the_finest_step():
    m = _SpringOnly()
    b = next(m.setup(t) for t in range(100) if m.setup(t).geometry["topology"] == "dumbbell")
    s = core.Setup(b.system, b.trajectory_id, {**b.params, "gamma": 0.}, b.meta, b.geometry, b.appearance)
    x = np.array([[100., 100.], [104., 100.]]); A = np.zeros(2); h = 1/64
    assert m.step_resolved(x, np.array([[0., 0.], [0., 63.9]]), A, h, s)           # 63.9 h < 0.25 * 4
    assert not m.step_resolved(x, np.array([[0., 0.], [0., 64.1]]), A, h, s)
    assert not m.step_resolved(x, np.zeros((2, 2)), np.full(2, 8200.), h, s)        # (A_i + A_j) h² / 2 > 1
    assert core.model("forced_bodies").step_resolved(x, np.zeros((2, 2)), A, h, None)
    y = m.pack(x, np.array([[0., 0.], [0., 64.1]]), 0., 0.)
    with pytest.raises(RuntimeError, match="turns too fast"):
        m.substep(y, np.zeros(2), h, s, False, 0., [], edepth=mechanics.EVENT_REFINE_DEPTH)
    m.substep(y, np.zeros(2), h, s, False, 0., [])                                  # refined from the top: fine


@pytest.mark.parametrize("speed,substeps,delta,frac", [(128., 64, 2e-9, .5), (4., 1, 8e-9, .5), (128., 64, 2e-10, .3)])
def test_force_free_graze_between_clear_end_points(speed, substeps, delta, frac):
    """Codex fix4 P2: no force at all (A = 0), two discs pass each other and overlap by delta at the fraction frac of one
    finest step; both ends of that step are clear. The collision is an event (reference of the review for the first case:
    8.024956153485086e-7 tick)."""
    m, s = _m2_custom(2, mode="gravity", m0=1., m1=1.)
    h = 1/substeps; leaf = h/2**mechanics.EVENT_REFINE_DEPTH; w = 2*speed
    y = m.pack(np.array([[100., 100.], [100.+w*leaf*frac, 120.-delta]]), np.array([[speed, 0.], [-speed, 0.]]), 0., 0.)
    events = []
    out = m.substep(y, np.zeros(2), h, s, False, 0., events)
    tau = leaf*frac-math.sqrt(delta*(40.-delta))/w
    # the gap closes at 0.001-0.004 px/tick here, so position round-off (1e-14 px) is 1e-12 to 1e-11 tick
    tol = 5e-12*64/substeps*(10. if delta < 1e-9 else 1.)
    assert [e[1] for e in events] == ["collision"] and abs(events[0][0]-tau) < tol
    assert abs(m.unpack(out, 2)[1][:, 1]).min() > 0.          # the glancing impulse has a component across the motion
    if substeps == 64 and frac == .5:
        assert abs(events[0][0]-8.024956153485086e-7) < tol


def test_unresolvable_step_is_an_error_not_a_guess():
    """At the finest step an uncertified surface is accepted only if the possible dip is below PEN_TOL."""
    m, s = _m2_custom(1, mode="gravity")
    y = m.pack(np.array([[10.+1e-12, 128.]]), np.array([[1e-3, 0.]]), 0., 0.)
    old = m.accel_bound
    try:
        m.accel_bound = lambda *a: np.full(1, 1e9)
        with pytest.raises(RuntimeError, match="cannot be resolved"):
            m.substep(y, np.zeros(2), 1/64, s, False, 0., [], edepth=mechanics.EVENT_REFINE_DEPTH)
    finally:
        del m.accel_bound
    assert m.accel_bound.__func__ is type(m).accel_bound


def test_glancing_pair_contact_is_not_a_resting_contact():
    """Codex fix3 P2: two discs touching with a tiny normal approach, fast tangential motion and a weak push together:
    a regular glancing contact (bounce at 0, then the tangential motion separates them), not a resting contact.
    WALLC2: whether the pair is pressed now decides. Push 0.7 (d'' = |w_t|^2 / d - 0.7 = +0.1 > 0, not pressed): the old elastic
    glancing bounce for both eps, the pair separates (WALLC2 fix1, Codex P1-2: with eps = 1e-9 <= ACTIVE_RATE the touching pair
    meets the state criterion of the contact set, but it carries no contact force, so it is not in M2's set and the old elastic
    event path runs; the state must equal the pre-WALLC2 one, see test_wallc2_disc_contact). Push 0.8001
    (d'' = -1e-4 < 0, pressed): the slow impact is the plastic entry into persistent contact; the pair turns at the contact
    distance until the turning push no longer presses it, then separates. Neither case is an error or a penetration."""
    m, s = _m2_custom(2, mode="uniform", m0=1., m1=.5)
    for eps in (1e-6, 1e-9):
        for push in (-.7, -.8001):
            y = m.pack(np.array([[100., 100.], [120., 100.]]), np.array([[0., 0.], [-eps, 4.]]), 0., 0.)
            events = []
            out = m.substep(y, np.array([push, 1.])/m.F0, 1/64, s, False, 0., events)
            x = m.unpack(out, 2)[0]
            kind = "collision" if push == -.7 else "contact_start"
            assert events and events[0][:2] == (0., kind) and math.hypot(*(x[1]-x[0])) > 20.


def test_resting_contact_is_an_explicit_error():
    """In contact with zero normal velocity and pushed in. Before WALLC1 an explicit error (not modelled); now a persistent
    wall contact (WALLC1): held exactly on the wall, never silently integrated through. A disc that penetrates is still an error."""
    m, s = _m2_custom(1, mode="gravity")
    y = m.pack(np.array([[10., 128.]]), np.array([[0., 0.]]), 0., 0.)
    out = m.substep(y, np.array([-.75/m.G0, 0.]), 1/64, s, False, 0., [])
    assert m.unpack(out, 1)[0][0, 0] == 10. and m.unpack(out, 1)[1][0, 0] == 0.
    with pytest.raises(RuntimeError, match="penetrates"):
        m.substep(m.pack(np.array([[10.-1e-6, 128.]]), np.zeros((1, 2)), 0., 0.), np.array([-.75/m.G0, 0.]), 1/64, s, False, 0., [])


def test_wall_dip_late_in_the_substep():
    """Dip of 2e-6 px at 3/4 of the step: only the control point x1 - h v1 / 3 of the Hermite polygon reaches the wall."""
    m, s = _m2_custom(1, mode="gravity")
    h = 1/64; a = .75
    u = np.array([a/m.G0, 0.])
    V = .75*a*h; G = .5*V*V/a-2e-6
    events = []
    out = m.substep(m.pack(np.array([[m.RADIUS+G, 128.]]), np.array([[-V, 0.]]), 0., 0.), u, h, s, False, 0., events)
    tau = (V-math.sqrt(V*V-2*a*G))/a
    assert [e[1] for e in events] == ["wall"] and abs(events[0][0]-tau) < 1e-9
    assert m.unpack(out, 1)[0][0, 0] > m.RADIUS


def test_oblique_graze_needs_both_components():
    """Straight relative motion along the diagonal, closest approach at h/16 with depth 2e-6 px."""
    m, s = _m2_custom(2, mode="push0")
    h = 1/64; ts = h/16; c = 20.-2e-6
    w = np.array([-8., -8.])                                   # relative velocity of disc 1
    d0 = c*np.array([1., -1.])/math.sqrt(2.)-w*ts
    y = m.pack(np.array([[100., 100.], [100.+d0[0], 100.+d0[1]]]), np.array([[4., 4.], [-4., -4.]]), 0., 0.)
    events = []
    m.substep(y, np.zeros(2), h, s, False, 0., events)
    hit = [e[0] for e in events if e[1] == "collision"]
    tau = ts-math.sqrt(400.-c*c)/math.hypot(*w)
    assert hit and abs(hit[0]-tau) < 1e-10


def test_resting_contact_regimes_are_explicit_errors():
    """Codex fix2 P2: pressed in from rest at any push strength is a resting contact; before WALLC1 both regimes below were
    explicit errors (resting contact; a bounce cascade over the event budget). WALLC1: a weak push from rest is held by the wall
    contact with no step-size dependent pseudo bounces, and the 580-bounces-per-substep cascade (v = 1e-5 < V_CONTACT, pressed)
    is one plastic entry. Leaving a round-off contact is not an error."""
    m, s = _m2_custom(1, mode="gravity")
    h = 1/64
    events = []
    out = m.substep(m.pack(np.array([[10., 128.]]), np.zeros((1, 2)), 0., 0.), np.array([-1e-6/m.G0, 0.]), h, s, False, 0., events)
    assert not events and m.unpack(out, 1)[0][0, 0] == 10. and m.unpack(out, 1)[1][0, 0] == 0.
    events = []
    out = m.substep(m.pack(np.array([[10., 128.]]), np.array([[-1e-5, 0.]]), 0., 0.), np.array([-.75/m.G0, 0.]), h, s, False, 0., events)
    assert [e[1] for e in events] == ["wall_contact"] and m.unpack(out, 1)[0][0, 0] == 10.
    events = []
    # leaving with the push outward is fine: no event, no error
    out = m.substep(m.pack(np.array([[10.-5e-10, 128.]]), np.array([[1e-5, 0.]]), 0., 0.), np.array([.75/m.G0, 0.]), h, s, False, 0., events)
    assert not events and m.unpack(out, 1)[1][0, 0] > 0.


def test_resting_contact_on_the_far_side_of_the_box():
    """Right wall (side 1): pressed in from rest is held by the wall contact (WALLC1; before: an error), pushed away from rest
    it leaves."""
    m, s = _m2_custom(1, mode="gravity")
    y = m.pack(np.array([[mechanics.BOX-m.RADIUS, 128.]]), np.zeros((1, 2)), 0., 0.)
    held = m.substep(y, np.array([.75/m.G0, 0.]), 1/64, s, False, 0., [])
    assert m.unpack(held, 1)[0][0, 0] == mechanics.BOX-m.RADIUS
    out = m.substep(y, np.array([-.75/m.G0, 0.]), 1/64, s, False, 0., [])
    assert m.unpack(out, 1)[0][0, 0] < mechanics.BOX-m.RADIUS


def test_return_to_a_contact_started_within_round_off_side_of_zero():
    """Start 5e-10 px inside (round-off contact), leaving at 0.005 and pushed back: once it has left, the wall is the
    surface g = 0 again, so the return is at (v + sqrt(v² - 2 a g0)) / a, 1e-7 tick before 2 v / a. WALLC1: the return
    (0.005 px/tick < V_CONTACT, pressed) is a plastic entry; its time is unchanged."""
    m, s = _m2_custom(1, mode="gravity")
    h = 1/64; a = .75; v = .005
    events = []
    m.substep(m.pack(np.array([[10.-5e-10, 128.]]), np.array([[v, 0.]]), 0., 0.), np.array([-a/m.G0, 0.]), h, s, False, 0., events)
    tau = (v+math.sqrt(v*v-2*a*5e-10))/a
    assert [e[1] for e in events] == ["wall_contact"] and abs(events[0][0]-tau) < 1e-10 and abs(tau-2*v/a) > 5e-8

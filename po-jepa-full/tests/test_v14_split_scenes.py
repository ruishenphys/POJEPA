"""V14-split: the former M2 forced_bodies split into the kinematics and newton systems of the textbook catalog
(physlaw.textbook, physlaw.textbook_m2; spec v1.4 draft §4, §7; Jerry 2026-12-17 11:32 UTC option 甲)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from po_jepa.physlaw import core, experiments as E, learnability, mechanics, schedule as S, textbook as TB, textbook_m2 as T, time_index

NAMES = ("tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks", "push_one_puck_of_many")
MULTI = ("tilt_many_pucks", "push_all_pucks", "push_one_puck_of_many")


# ———————————————————— catalog and indices ————————————————————
def test_catalog_textbook_order_and_fields():
    assert [s.generator for s in TB.ordered()][:6] == ["tilt_single_puck", "projectile", "tilt_many_pucks",
                                                       "push_single_puck", "push_all_pucks", "push_one_puck_of_many"]
    # V14-integ: the collisions and vibration rows follow (tests/test_v14_integ_law_spec4.py::test_catalog_fields)
    assert [s.system for s in TB.ordered()][6:] == ["collisions"]*5+["rotation"]*2+["vibration"]*5   # V14-rotation
    assert [o for _, o, _, _ in TB.SYSTEMS] == list(range(1, 11))
    assert TB.SYSTEM_ORDER["kinematics"] == 1 and TB.SYSTEM_ORDER["newton"] == 2 and TB.SYSTEM_ORDER["vibration"] == 7
    assert [s.scene_order for s in TB.scenes_of("newton")] == [1, 2, 3]
    assert TB.catalog_meta("push_all_pucks") == {"physics_system": "newton", "system_order": 2, "scene_order": 2}
    assert TB.catalog_meta("projectile") == {"physics_system": "kinematics", "system_order": 1, "scene_order": 2}
    with pytest.raises(ValueError):
        TB.catalog_meta("forced_bodies")
    for s in TB.SCENES:     # V14-integ: the Stage 1 main scenes pendulum and bouncing_balls are generators of datasets.SYSTEMS
        assert s.generator in core.ORDER or s.generator in ("pendulum", "bouncing_balls")


def test_order_indices_appended_old_ones_unchanged():
    assert core.SYSTEM_INDEX["oscillator_net"] == 13 and core.SYSTEM_INDEX["forced_bodies"] == 14
    assert core.SYSTEM_INDEX["dye_flow"] == 32
    assert [core.SYSTEM_INDEX[n] for n in ("projectile", "spring_oscillator", "open_chain")] == [33, 34, 35]
    assert [core.SYSTEM_INDEX[n] for n in NAMES] == [36, 37, 38, 39, 40]
    assert tuple(T.MODELS) == NAMES
    for n in NAMES:
        assert core.model(n) is T.MODELS[n]
        assert core.entropy(n, 7, core.STREAM_PARAM) != core.entropy("forced_bodies", 7, core.STREAM_PARAM)
        assert time_index.horizon_of(n) == 64 and time_index.context_length(n) == 32 and core.spec_version(n) == 4


# ———————————————————— split ————————————————————
def test_split_rule_2000_per_scene_extendable_by_training_ids_only():
    assert TB.train_ids() == tuple(range(1600))
    assert TB.train_ids(1601)[-1] == 100000 and TB.train_ids(3600)[-1] == 101999
    small, big = TB.train_ids(400), TB.train_ids(6400)
    assert big[:400] == small and len(set(big)) == 6400
    assert TB.count_to_train(2000) == 1600 and TB.count_to_train(8000) == 7600
    assert [TB.split_of(i) for i in (0, 1599, 1600, 1799, 1800, 1999, 100000, 150000)] == \
        ["train"]*2+["validation"]*2+["test"]*2+["train"]*2
    for bad in (2000, 3999, 12000, 20001, 99999, 220000):     # 200000.. is the validation extension (SPLIT-mixed)
        with pytest.raises(ValueError):
            TB.split_of(bad)
    with pytest.raises(ValueError):
        TB.count_to_train(1999)
    with pytest.raises(ValueError):
        TB.train_ids(0)
    ext = E.BLOCKS["train_extension"]
    assert all(r is ext or not (set(r) & set(ext)) for r in E.BLOCKS.values())
    assert all(TB.split_of(i) == "train" for i in TB.train_ids(5000))


# ———————————————————— scenes ————————————————————
@pytest.mark.parametrize("name", NAMES)
def test_scene_setup_fixes_coupling_count_and_metadata(name):
    m = T.MODELS[name]
    counts = set()
    for i in range(60):
        st = m.setup(i)
        assert st.params["mode"] == m.MODE
        counts.add(m.n_of(st))
        sys_name = TB.SCENE_OF[name].system
        assert st.meta["generator_scene_id"] == st.meta["identifiable_mechanism_id"] == f"{sys_name}/{name}"
        assert {k: st.meta[k] for k in ("physics_system", "system_order", "scene_order")} == TB.catalog_meta(name)
        assert m.coordinates(st).keys() == {k for k in m.COORDS}
    assert counts == ({2, 3} if name in MULTI else {1})
    if name in MULTI:
        assert m.n_of(m.setup(3, shape="n4")) == 4
    else:
        with pytest.raises(ValueError):
            m.setup(3, shape="n4")
    with pytest.raises(ValueError):
        m.setup(3, params={"mode": "uniform"})
    assert set(E.G1_COEFS[name]) <= set(m.COEFS)


def test_modes_of_the_two_systems():
    assert {n: T.MODELS[n].MODE for n in NAMES} == {"tilt_single_puck": "gravity", "tilt_many_pucks": "gravity",
                                                    "push_single_puck": "push0", "push_all_pucks": "uniform",
                                                    "push_one_puck_of_many": "push0"}


@pytest.mark.parametrize("name", NAMES)
def test_friction_range_and_extrapolation_candidates(name):
    m = T.MODELS[name]
    mus = np.array([m.setup(i).params["mu"] for i in range(400)])
    assert mus.min() >= 0. and mus.max() <= T.MU.hi == T.CONFIGS[T.ACTIVE]["mu_hi"]
    assert abs((mus == 0.).mean()-.4) < .08
    ext = [m.setup(i, mode="extrap") for i in range(120)]
    chosen = {st.meta["extrap"] for st in ext}
    expected = {"tilt_single_puck": {"mu"}, "tilt_many_pucks": {"mu"}, "push_single_puck": {"m0", "mu"},
                "push_all_pucks": {"m0", "m1", "mu"}, "push_one_puck_of_many": {"m0", "mu"}}[name]
    assert chosen == expected
    for st in ext:
        k = st.meta["extrap"]
        lo, hi = (T.MU.ext_lo, T.MU.ext_hi) if k == "mu" else (2., 3.)
        assert lo <= st.params[k] <= hi


@pytest.mark.parametrize("name", NAMES)
def test_a0_starts_at_rest_and_actions_are_open_loop(name):
    m = T.MODELS[name]
    seen = set()
    for i in range(150):
        sch = m.plan(i)
        st = m.setup(i)
        seen.add(sch.cls)
        assert np.array_equal(m.actions(i), sch.u) and sch.u.shape == (64, 2) and np.abs(sch.u).max() <= .5
        assert st.meta["at_rest"] == (sch.cls == "A0")
        if sch.cls == "A0":
            assert not st.geometry["v0"].any()
        # the coefficients never change the actions
        assert np.array_equal(m.setup(i, params={"gamma": .1, "mu": .2}).geometry["x0"], st.geometry["x0"])
    assert seen == {"A", "A0", "B", "C", "E"}          # at C4 every class keeps a push length (newton B: 3-4 tick pulses)
    st = m.setup(5, at_rest=True)
    assert not st.geometry["v0"].any() and st.meta["at_rest"]


@pytest.mark.parametrize("name", NAMES)
def test_explore_class_rests_after_every_push(name):
    lo, hi = 6, 12                       # the provisional settle of the puck scenes (schedule.PUCK_SETTLE)
    assert S.PUCK_SETTLE == (lo, hi)
    g = T.MODELS[name]
    n_e = 0
    for i in range(600):
        sch = g.plan(i)
        if sch.cls != "E":
            continue
        n_e += 1
        segs = sch.segments
        for a, b in zip(segs, segs[1:]):
            if any(a.value):
                assert not any(b.value) and (lo <= b.natural_end-b.start <= hi)
    assert n_e > 40


@pytest.mark.parametrize("name", NAMES)
def test_v14_floors_and_dropped_lengths(name):
    """Every non-zero segment: its length has a floor and |u| >= floor (open loop: the floor depends on L only)."""
    rule = S.schedule_of(name, "v14").amp
    shortest = 2 if name.startswith("tilt") else 3
    assert min(rule.lengths) == shortest and rule.floor(shortest) > rule.floor(16)
    n_seg = 0
    for i in range(300):
        sch = T.MODELS[name].plan(i)
        assert sch.meta.get("version") == "v14"
        for seg in sch.segments:
            if any(seg.value):
                n_seg += 1
                L = seg.natural_end-seg.start
                assert L in rule.lengths and math.hypot(*seg.value) >= rule.floor(L)-1e-12, (i, seg)
    assert n_seg > 600


def _no_friction(m, n, masses):
    p = {"gamma": 0., "mu": 0.}
    p.update({f"m{i}": masses[i] for i in range(4) if f"m{i}" in m.COEFS})
    return p


@pytest.mark.parametrize("name", NAMES)
def test_coupling_physics_free_motion(name):
    """Two ticks of constant action without friction, drag, walls or collisions: RK4 is exact for constant acceleration, so
    v(2) - v(0) = 2 a with a = g0 u (kinematics, every puck, whatever its mass), F0 u / m_i (push_all_pucks: every puck),
    F0 u / m_0 on puck 0 only (push0 scenes)."""
    m = T.MODELS[name]
    masses = (.6, 1.9, 1.1, 1.4)
    for i in range(20):
        st = m.setup(i, params=_no_friction(m, 4, masses), at_rest=False)
        n = m.n_of(st)
        uv = np.array([.31, -.22])
        u = np.zeros((64, 2)); u[:2] = uv
        X = m.trajectory(st, u)
        dv = X[3, 2*n:4*n].reshape(n, 2)-X[1, 2*n:4*n].reshape(n, 2)
        if m.MODE == "gravity":
            want = np.tile(2*m.G0*uv, (n, 1))
        elif m.MODE == "uniform":
            want = 2*m.F0*uv[None]/np.array(masses[:n])[:, None]
        else:
            want = np.zeros((n, 2)); want[0] = 2*m.F0*uv/masses[0]
        assert np.allclose(dv, want, atol=1e-9), (name, i, dv, want)


def test_static_friction_holds_a_resting_puck_below_threshold():
    for name in ("tilt_single_puck", "push_single_puck"):
        m = T.MODELS[name]
        st = m.setup(0, params={"gamma": 0., "mu": .3, "ratio": 1.5, "m0": 1.}, at_rest=True)
        a_max = .3*1.5
        gain = m.G0 if m.MODE == "gravity" else m.F0/1.
        u = np.zeros((64, 2)); u[:8, 0] = .99*a_max/gain
        X = m.trajectory(st, u)
        assert np.allclose(X[1:10, :2], X[1, :2])
        u[:8, 0] = 1.05*a_max/gain
        assert not np.allclose(m.trajectory(st, u)[9, :2], X[1, :2])


def test_marker_only_where_one_puck_is_singled_out():
    for name in NAMES:
        m = T.MODELS[name]
        st = m.setup(11, at_rest=True)
        X = m.trajectory(st, np.zeros((64, 2)))[:2]
        cls = type(m)
        other = type("Flip", (cls,), {"MARKER": not cls.MARKER})()
        differs = not np.array_equal(m.draw(X, st), other.draw(X, st))
        assert differs                                   # the flag does draw / remove the ring
        assert cls.MARKER == (name == "push_one_puck_of_many")


def test_forced_bodies_itself_unchanged():
    fb = mechanics.MODELS["forced_bodies"]
    assert fb.COEFS["mu"] == core.Coef(0., .6, .6, .8, log=False, p_zero=.4, term="kinetic friction", unit="px/tick^2")
    assert "mode" in fb.COEFS and fb.name not in TB.SCENE_OF
    assert S.schedule_of("forced_bodies").settle is None


def test_rows_equal_the_recorded_calibration():
    """The registered floors are the sigma = 2.3 calibration of the active config (reference/physlaw/v14_split_calibration.json):
    a measured length uses its own floor, an unmeasured one the floor of the largest measured length below it, and a length
    with no floor is dropped. The active gains and ranges are the calibrated ones."""
    ref = json.loads((Path(__file__).resolve().parents[1]/"reference/physlaw/v14_split_calibration.json").read_text())
    assert ref["config"] == T.ACTIVE and ref["registered_sigma"] == S.PUCK_SIGMA == 1.21
    assert ref["endpoint"] is True and ref["target"] == 1. and ref["margin"] == 1.2
    assert {k: ref[k] for k in ("G0", "F0", "mu_hi", "gamma_hi")} == {k: T.CONFIGS[T.ACTIVE][k] for k in ("G0", "F0", "mu_hi", "gamma_hi")}
    assert T.TiltSinglePuck.G0 == ref["G0"] and T.PushSinglePuck.F0 == ref["F0"]
    for fam, key in (("tilt", "tilt_pucks"), ("push", "push_pucks")):
        cal = {int(k): v for k, v in ref["floors"][fam][str(S.PUCK_SIGMA)].items()}
        for L in range(1, 33):
            f = cal[max(k for k in cal if k <= L)]
            assert S.V14_FLOORS[key].get(L) == f, (fam, L)


@pytest.mark.parametrize("name", NAMES)
def test_every_push_moves_the_puck(name):
    """Jerry 2026-12-17 14:18 UTC: no push may stay below static friction. The row floor of every allowed length is at least
    the static floor, which is 1.2 x the largest ratio * mu * m / gain over the training corner and each extrapolation; and
    the production model moves a puck at rest at the worst parameters with that floor."""
    m = T.MODELS[name]
    key = "tilt_pucks" if name.startswith("tilt") else "push_pucks"
    want = {"tilt_pucks": .18, "push_pucks": .31}[key]                 # C4: 1.2 * 1.5 * .3 / 3.0 and 1.2 * 1.5 * .3 * 2 / 3.5
    assert S.PUCK_STATIC_FLOOR[key] == want == T.static_floor_of(m)
    rule = S.schedule_of(name, "v14").amp
    assert all(rule.floor(L) >= want for L in rule.lengths)
    # the worst static friction (mu at its extrapolation maximum, ratio and masses at their training maxima), puck at rest
    p = {"gamma": T.GAMMA.hi, "mu": T.MU.ext_hi, "ratio": T.RATIO.hi, **{k: c.hi for k, c in m.COEFS.items() if k[0] == "m" and k[1:].isdigit()}}
    st = m.setup(7, params=p, at_rest=True)
    _, x = m.start(st)
    n = m.n_of(st)
    x0 = x[:2*n].reshape(n, 2).copy()
    d = np.array([128., 128.])-x0[0]; d /= np.linalg.norm(d)
    u = np.zeros((64, 2)); u[:8] = want*d
    y = m.advance(x, u, st, 0, 8)[-1][:2*n].reshape(n, 2)
    assert np.linalg.norm(y[0]-x0[0]) > 1.
    u[:8] = .95*want/T.STATIC_MARGIN*d                                  # just below the threshold: stays put
    y = m.advance(x, u, st, 0, 8)[-1][:2*n].reshape(n, 2)
    assert np.linalg.norm(y[0]-x0[0]) == 0.


def test_acceptance_retry_streams_and_class():
    """Attempt 0 is bit-identical to plain generation; a retry changes every random stream (coefficients, layout, colours,
    actions) but keeps the protocol class (learnability.retry_entropy, generate_accepted's convention)."""
    m = T.MODELS["push_all_pucks"]
    for i in range(6):
        a, b = m.setup(i), m.setup(i, attempt=0)
        assert a.params == b.params and np.array_equal(a.geometry["x0"], b.geometry["x0"])
        assert a.appearance["color_index"] == b.appearance["color_index"] and np.array_equal(m.plan(i).u, m.plan(i, 0).u)
        r = m.setup(i, attempt=1)
        assert r.params != a.params and not np.array_equal(r.geometry["x0"][:1], a.geometry["x0"][:1])
        assert r.meta["accept_attempt"] == 1 and a.meta["accept_attempt"] == 0
        assert m.plan(i, 1).cls == m.plan(i).cls
        if m.plan(i).cls != "C":                                       # C: no action at all
            assert not np.array_equal(m.plan(i, 1).u, m.plan(i).u) and not np.array_equal(m.plan(i, 2).u, m.plan(i, 1).u)


def test_acceptance_rejects_a_push_into_a_wall_and_regenerates():
    """tilt_single_puck 30508 at the end-point corner: an A0 push of 11 ticks into the bottom-right corner moves the puck
    1.7 px (< 3 sigma = 3.63): attempt 0 is rejected with the reason "wall", attempt 1 passes (Jerry 16:03 UTC)."""
    m = T.MODELS["tilt_single_puck"]
    corner = {"gamma": T.GAMMA.hi, "mu": T.MU.hi, "ratio": T.RATIO.hi}
    st, sch, X, rep = m.generate_accepted(30508, params=corner)
    assert rep["attempt"] == 1 and st.meta["accept_attempt"] == 1 and sch.cls == "A0" == m.plan(30508).cls
    (bad,) = rep["rejected"]
    assert bad["attempt"] == 0 and len(bad["fail"]) == 1
    a, b, peak, why = bad["fail"][0]
    assert (a, b) == (35, 46) and 1. < peak < 3*1.21 and why == "wall"
    assert np.array_equal(X, m.trajectory(st, sch.u))


def test_acceptance_counts_cut_segments_only_and_caps_retries():
    m = T.MODELS["push_single_puck"]
    never = learnability.AcceptRule(k=1e9, after=64)           # every window runs past the clip: cut, counted only
    _, _, _, rep = m.generate_accepted(3, rule=never)
    assert rep["attempt"] == 0 and rep["n_full"] == 0 and rep["cut_fail"] == rep["n_cut"] > 0
    calls = []
    plain = m.plan
    m.plan = lambda tid, a=0: calls.append(a) or plain(tid, a)       # instance attribute, dropped below
    try:
        with pytest.raises(RuntimeError, match="rejected 2 times"):   # max_attempts = generations, first one included
            m.generate_accepted(3, rule=learnability.AcceptRule(k=1e9, max_attempts=2))
    finally:
        del m.plan
    assert sorted(set(calls)) == [0, 1]                               # (a retry plan also reads attempt 0 for its class)


def test_acceptance_reports_every_generation_for_the_cells():
    """report["attempts"]: one entry per generation (rejected ones first), numeric coefficients of that generation, the
    full-window segments with their |u| and verdict."""
    m = T.MODELS["tilt_single_puck"]
    corner = {"gamma": T.GAMMA.hi, "mu": T.MU.hi, "ratio": T.RATIO.hi}
    st, sch, _, rep = m.generate_accepted(30508, params=corner)
    att = rep["attempts"]
    assert len(att) == rep["attempt"]+1 == 2 and [g["rejected"] for g in att] == [True, False]
    assert att[1]["params"] == {k: v for k, v in st.params.items() if k != "mode"} and att[0]["params"]["mu"] == T.MU.hi
    assert len(att[1]["seg"]) == rep["n_full"] and all(ok for _, ok in att[1]["seg"])
    assert sum(not ok for _, ok in att[0]["seg"]) == 1
    full = [g for g in sch.segments if any(g.value) and g.end+16 <= 64]
    assert sorted(u for u, _ in att[1]["seg"]) == pytest.approx(sorted(float(np.hypot(*g.value)) for g in full))


def test_acceptance_cells_find_a_concentrated_rejection():
    """Codex V14-core 23c996f P2 (selection bias): 400 trajectories, rejections only where mu is in its top quartile and the
    push is small (|u| in [1/6, 1/3)); overall share 2.4 % (< 5 %), the cells show 10 % in traj:mu/q4 -> cell_alarm. Cells
    under min_cell members are not judged; no failure -> no alarm."""
    g = np.random.default_rng(5)
    reps = []
    for i in range(400):
        mu, gam = float(g.uniform(0, .15)), float(g.uniform(0, .2))
        small = i % 4 == 0
        bad = mu > .1125 and small and i % 8 == 0 and len(reps) < 400
        segs = [(.25 if small else .45, not bad), (.45, True)]
        att = [{"params": {"mu": mu, "gamma": gam}, "rejected": bad, "seg": segs}]
        if bad:
            att.append({"params": {"mu": float(g.uniform(0, .15)), "gamma": gam}, "rejected": False, "seg": [(.45, True)]})
        reps.append({"attempts": att})
    c = T.acceptance_cells(reps)
    tq = c["traj_reject_by_coef_quartile"]
    rej = sum(v["rejected"] for k, v in tq.items() if k.startswith("mu/"))
    assert 0 < rej/sum(v["generated"] for k, v in tq.items() if k.startswith("mu/")) < .05
    assert c["cell_alarm"] and c["worst_cell"]["cell"] in ("traj:mu/q4", "seg:mu/q4/u2") and c["worst_cell"]["share"] > .05
    assert tq["mu/q1"]["rejected"] == 0 and c["cells_coef_quartile_x_u_bin"]["mu/q4/u2"]["failing"] == rej
    assert all(v["failing"] == 0 for k, v in c["cells_coef_quartile_x_u_bin"].items() if "/u3" in k)
    # Codex V14-core cd93838 P3: segments discarded with their trajectory (the passing segment of each rejected generation
    # too), the corner tier |u| > 0.5 in its own bin u4, bin edges recorded
    cq = c["cells_coef_quartile_x_u_bin"]
    assert cq["mu/q4/u2"]["discarded"] == rej and cq["mu/q4/u2"]["discard_share"] == cq["mu/q4/u2"]["share"]
    assert sum(v["discarded"] for k, v in cq.items() if k.startswith("mu/") and "/u3" in k) == rej
    assert c["u_bin_edges"] == pytest.approx([0., 1/6, 1/3, .5, math.sqrt(.5)])
    corner = T.acceptance_cells([{"attempts": [{"params": {"mu": .1}, "rejected": False, "seg": [(.5, True), (.6, True)]}]}])
    assert {k.split("/")[-1] for k in corner["cells_coef_quartile_x_u_bin"]} == {"u3", "u4"}
    few = T.acceptance_cells(reps, learnability.AcceptRule(min_cell=10**6))
    assert few["worst_cell"] == {"cell": None, "share": 0.} and not few["cell_alarm"]
    clean = [{"attempts": [{**r["attempts"][-1], "rejected": False, "seg": [(.45, True)]}]} for r in reps]
    assert not T.acceptance_cells(clean)["cell_alarm"]


def test_acceptance_regenerates_after_an_integrator_refusal(monkeypatch):
    """An integrator refusal (tilt_many_pucks 30904 at the end-point corner: two discs pressed together into a corner, more
    than 64 events in one substep) is counted as a rejection with its message and the trajectory is regenerated."""
    m = T.MODELS["tilt_many_pucks"]
    plain = type(m).trajectory
    calls = []

    def flaky(self, st, u, *a, **k):
        calls.append(st.meta["accept_attempt"])
        if st.meta["accept_attempt"] == 0:
            raise RuntimeError("more than 64 events in one substep")
        return plain(self, st, u, *a, **k)
    monkeypatch.setattr(type(m), "trajectory", flaky)
    st, _, _, rep = m.generate_accepted(2)
    assert rep["attempt"] == 1 and rep["rejected"][0]["error"].startswith("more than 64") and calls == [0, 1]


def test_wall_reason_both_sides_and_both_axes():
    r = mechanics.ForcedBodies.RADIUS
    for x, u, want in ((((r+2., 100.),), (-.3, 0.), True), (((r+2., 100.),), (.3, 0.), False),
                       (((100., 256.-r-2.),), (0., .3), True), (((100., 256.-r-2.),), (0., -.3), False),
                       (((100., r+2.9),), (.1, -.2), True), (((100., r+3.1),), (.1, -.2), False),
                       (((256.-r-2.9, 100.),), (.2, 0.), True), (((128., 128.), (r+1., 50.)), (-.1, 0.), True)):
        assert T.pushes_into_wall(np.array(x), u, r) is want, (x, u)


def _tools():
    import sys
    p = str(Path(__file__).resolve().parents[1]/"tools")
    if p not in sys.path:
        sys.path.insert(0, p)


def test_acceptance_rejects_a_counterfactual_refusal(monkeypatch):
    """Codex V14-split P2: the integrator refusing one of the counterfactuals rejects the generation (visibility cannot be
    judged), counted with its message, and the trajectory is regenerated."""
    m = T.MODELS["push_single_puck"]
    plain = type(m).advance
    seen = []

    def flaky(self, x, u, st, start, ticks, *a, **k):
        if ticks < len(u):                                            # a counterfactual (the trajectory runs all ticks)
            seen.append(st.meta["accept_attempt"])
            if st.meta["accept_attempt"] == 0:
                raise RuntimeError("more than 64 events in one substep")
        return plain(self, x, u, st, start, ticks, *a, **k)
    monkeypatch.setattr(type(m), "advance", flaky)
    i = next(i for i in range(20) if m.plan(i).cls == "A")
    _, _, _, rep = m.generate_accepted(i)
    assert rep["attempt"] == 1 and rep["rejected"][0]["error"].startswith("counterfactual: more than 64")
    assert [g["rejected"] for g in rep["attempts"]] == [True, False] and set(seen) == {0, 1}


def test_calibration_rows_are_the_production_rows():
    """Codex V14-split P2: the check rows of tools/v14_split_calibrate.py (B gaps, rests, settle, weights) are the production
    rows schedule._puck_row when given the production floors."""
    _tools()
    import v14_split_calibrate as C
    for name in T.MODELS:
        key = "tilt_pucks" if name.startswith("tilt") else "push_pucks"
        fl = {L: max(f, S.PUCK_STATIC_FLOOR[key]) for L, f in S.V14_FLOORS[key].items()}
        assert C.build_row(fl) == S._puck_row(name) == S.schedule_of(name, "v14")


def test_calibration_integrator_matches_production_off_the_walls():
    _tools()
    import v14_split_calibrate as C
    r = C.integrator_check(n=4)
    assert r["checked"] >= 3 and r["max_abs_px"] < C.INTEGRATOR_TOL


def test_calibration_integrator_check_stops_a_wrong_model(monkeypatch):
    _tools()
    import v14_split_calibrate as C
    plain = C._step
    monkeypatch.setattr(C, "_step", lambda q, u, P, g: plain(q, 1.05*u, P, g))      # a 5 % gain error
    with pytest.raises(RuntimeError, match="differs from production"):
        C.integrator_check(n=4)


def test_accept_summary_counts_failed_ids():
    """Codex V14-split P2: an id whose generation failed (timeout, retries exhausted) counts as a rejected generation and
    raises the alarm."""
    _tools()
    import v14_split_accept as A
    ok = {"scene": "push_single_puck", "box": "train", "cls": "A", "attempt": 0, "rejected": [], "cut_fail": 0, "n_full": 1,
          "n_cut": 0, "attempts": [{"params": {"mu": .1}, "rejected": False, "seg": [(.4, True)]}]}
    rows = [dict(ok, id=i) for i in range(199)]+[{"scene": "push_single_puck", "box": "train", "id": 199,
                                                  "error": "TimeoutError: "}]
    s = A.summary(rows)["push_single_puck/train"]
    assert s["failed_ids"] == 1 and s["rejected"] == 1 and s["generated"] == 200 and s["alarm"]
    s = A.summary(rows[:199])["push_single_puck/train"]
    assert s["rejected"] == 0 and not s["alarm"]

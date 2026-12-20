"""V14-rotation: the rotation system's two scenes (physlaw.rotation_scenes: fixed_axis_wheel, rolling_incline).

Physics against independent references (an RK4 integration of the wheel ODE; a fine-step integration of the incline law that
solves the rolling equations as a linear system), conservation and impact laws, the energy budget, bit-identical continuation,
violation operators, rendering, registration and random streams, the v1.4 rows (one-dimensional / axis-aligned actions, floors
equal to the recorded calibration), the spec=4 dataset path with post-generation acceptance, and the spec-aware exam adapter.
"""
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from po_jepa import datasets, simulation, systems, variants
from po_jepa.physlaw import adapter, core, learnability, rotation_scenes as RS, schedule, textbook, time_index
from po_jepa.physlaw import v14_dataset as V

ROOT = Path(__file__).resolve().parents[1]
ROT = core.V14_ROTATION
KNOBS = "horizon=64,prand=train,spec=4"
WHEEL, INCLINE = RS.MODELS["fixed_axis_wheel"], RS.MODELS["rolling_incline"]


def _active(system, knobs):
    return datasets._set_for_tests(datasets.DatasetSpec(system, 2000, knobs))


def _u(name, tid, horizon=64):
    return schedule.generate(name, core.rng(name, tid, core.STREAM_ACTION), horizon, version="v14").u


def _incline_setup(angle_deg=2., r=16., s0=100., v0=0., params=None, track=None):
    """A hand-made incline setup (test geometry; angle 0 allowed here)."""
    st = INCLINE.setup(0)
    a = math.radians(angle_deg)
    e = np.array([math.cos(a), math.sin(a)]); n = np.array([-math.sin(a), math.cos(a)])
    T = INCLINE.TRACK if track is None else track
    geo = {**st.geometry, "angle": a, "radius": r, "e": e, "n": n, "p0": np.array([28., 100.]), "s_lo": r, "s_hi": T-r,
           "s0": s0, "v0": np.array([v0]), "phi0": 0.}
    return replace(st, params={**st.params, **(params or {})}, geometry=geo)


# ———————————————————— registration ————————————————————
def test_registration_streams_and_catalog():
    assert core.ORDER[-2:] == ROT and [core.SYSTEM_INDEX[n] for n in ROT] == [41, 42]
    assert core.SYSTEM_INDEX["rolling_track"] == 17                 # the spec card's slot stays reserved
    assert datasets.SYSTEMS[-2:] == ROT and core.IMPLEMENTED[-2:] == ROT and set(ROT) <= set(core.V14_SYSTEMS)
    for name in ROT:
        old = _active(name, KNOBS)
        try:
            assert simulation.seed_entropy(7, 1) == core.entropy(name, 7, 1) == [1703, 1000+core.SYSTEM_INDEX[name], 7, 1]
        finally:
            datasets._set_for_tests(old)
        assert core.spec_versions(name) == (4,) and time_index.horizon_of(name, 4) == 64
        v = variants.parse(name, KNOBS)
        assert variants.format(name, v) == KNOBS
        with pytest.raises(ValueError):
            variants.parse(name, "prand=train,spec=1")
        assert systems.REGISTRY[name].state_dim == RS.MODELS[name].hidden(np.zeros((1, 4 if name == ROT[0] else 7))).shape[1]
    rows = textbook.scenes_of("rotation")
    assert [(s.generator, s.scene_order) for s in rows] == [("fixed_axis_wheel", 1), ("rolling_incline", 2)]
    for name in ROT:
        meta = core.model(name).setup(3).meta
        assert (meta["physics_system"], meta["system_order"]) == ("rotation", 5)
        assert meta["generator_scene_id"] == f"{name}/{RS.MODELS[name].SCENE}"


def test_geometry_independent_of_coefficients_and_modes():
    for name in ROT:
        m = core.model(name)
        a, b, c = m.setup(11, "train"), m.setup(11, "combo"), m.setup(11, "extrap")
        assert a.params != b.params or a.params != c.params
        for x in (b, c):
            for k, val in a.geometry.items():
                assert np.array_equal(np.asarray(val), np.asarray(x.geometry[k]))


# ———————————————————— wheel physics ————————————————————
def _wheel_rk4(theta, omega, u, I, gamma, tau0, steps=4000):
    h = 1./steps
    f = lambda w: (tau0*u-gamma*I*w)/I          # noqa: E731
    for _ in range(steps):
        k1 = f(omega); k2 = f(omega+h/2*k1); k3 = f(omega+h/2*k2); k4 = f(omega+h*k3)
        l1, l2, l3, l4 = omega, omega+h/2*k1, omega+h/2*k2, omega+h*k3
        theta += h/6*(l1+2*l2+2*l3+l4); omega += h/6*(k1+2*k2+2*k3+k4)
    return theta, omega


@pytest.mark.parametrize("gamma", [0., 1e-9, 5e-4, .02, .06, .09])
def test_wheel_closed_form_matches_rk4(gamma):
    st = WHEEL.setup(4, params={"I": 1.7, "gamma": gamma})
    for th, om, u in ((.3, .1, .5), (-1., -.2, -.37), (2., 0., 0.)):
        y = WHEEL.tick(np.array([th, om, 0., 0.]), np.array([u, .4]), st)
        ref = _wheel_rk4(th, om, u, 1.7, gamma, WHEEL.TAU0)
        assert abs(y[0]-ref[0]) < 1e-12 and abs(y[1]-ref[1]) < 1e-12


def test_wheel_tau_equals_i_alpha_and_u_y_is_ignored():
    st = WHEEL.setup(4, params={"I": 2.5, "gamma": 0.})
    y = WHEEL.tick(np.array([0., 0., 0., 0.]), np.array([.4, -.5]), st)
    alpha = WHEEL.TAU0*.4/2.5
    assert math.isclose(y[1], alpha, rel_tol=1e-14) and math.isclose(y[0], alpha/2, rel_tol=1e-14)
    assert np.array_equal(y, WHEEL.tick(np.array([0., 0., 0., 0.]), np.array([.4, .5]), st))


def test_wheel_spin_down_is_exponential():
    st = WHEEL.setup(4, params={"I": 1.2, "gamma": .05})
    X = WHEEL.advance(np.array([0., .3, 0., 0.]), np.zeros((64, 2)), st, 0, 20)
    assert np.allclose(X[:, 1], .3*np.exp(-.05*np.arange(21)), rtol=1e-13)


# ———————————————————— incline physics: independent fine-step reference ————————————————————
def _incline_reference(st, y0, u, ticks, dt=2e-5):
    """Fine-step integration of the same law, written independently: rolling solves [m 0 -1; 0 I -r; 1 0 r]-type equations as
    a linear system each step; slip uses the kinetic friction opposing v_c; a sign change of v_c inside a step ends the slip;
    stops reflect (elastic). No stop contacts (tests choose trajectories without them)."""
    p, g = st.params, st.geometry
    m, beta, mu = p["m"], p["beta"], p["mu_s"]
    r, a = g["radius"], g["angle"]
    I = beta*m*r*r
    gs, N = -INCLINE.G*math.sin(a), m*INCLINE.G*math.cos(a)
    s, v, phi, w = y0[:4]
    out = []
    n = int(round(1./dt))
    for t in range(ticks):
        F, tau = INCLINE.F0*u[t, 0], INCLINE.TAU0*u[t, 1]
        for _ in range(n):
            vc = v+w*r
            if abs(vc) < 1e-9:
                # rolling: unknowns (acc, alpha, f): m acc - f = m gs + F; I alpha - r f = tau; acc + r alpha = 0
                A = np.array([[m, 0., -1.], [0., I, -r], [1., r, 0.]])
                acc, alpha, f = np.linalg.solve(A, [m*gs+F, tau, 0.])
                if abs(f) > mu*N:
                    f = math.copysign(.8*mu*N, f)
                    acc, alpha = (m*gs+F+f)/m, (tau+r*f)/I
            else:
                f = -.8*mu*N*math.copysign(1., vc)
                acc, alpha = (m*gs+F+f)/m, (tau+r*f)/I
            v1, w1 = v+acc*dt, w+alpha*dt
            if abs(vc) >= 1e-9 and (vc > 0) != (v1+w1*r > 0):
                w1 = -v1/r
            s += .5*(v+v1)*dt; phi += .5*(w+w1)*dt; v, w = v1, w1
            if s < g["s_lo"] or s > g["s_hi"]:
                b = g["s_lo"] if s < g["s_lo"] else g["s_hi"]
                s, v = 2*b-s, -v
        out.append((s, v, phi, w))
    return np.array(out)


@pytest.mark.parametrize("tid", [2, 5, 9, 14])
def test_incline_matches_the_fine_step_reference(tid):
    st = INCLINE.setup(tid)
    u = _u("rolling_incline", tid)[:16]
    rec = {}
    q0 = INCLINE.start(st)[1]
    X = INCLINE.advance(q0, np.vstack((u, np.zeros((48, 2)))), st, 0, 16, record=rec)
    assert not rec.get("stop_contact_ticks")
    ref = _incline_reference(st, q0, u, 16)
    assert np.abs(X[1:, 0]-ref[:, 0]).max() < 2e-3 and np.abs(X[1:, 2]-ref[:, 2]).max() < 2e-4


def test_rolling_down_a_frictional_incline_is_g_sin_over_one_plus_beta():
    st = _incline_setup(3., params={"beta": .5, "m": 1., "mu_s": .4})
    X = INCLINE.advance(INCLINE.initial(st), np.zeros((64, 2)), st, 0, 8)
    a = -INCLINE.G*math.sin(math.radians(3.))/1.5
    t = np.arange(9)
    assert np.allclose(X[:, 0], 100.+.5*a*t*t, atol=1e-11) and np.allclose(X[:, 1]+X[:, 3]*16., 0., atol=1e-12)


def test_slip_threshold_on_the_incline():
    """Gravity alone: rolling iff tan a <= mu_s (1 + beta) / beta."""
    beta = 1.
    for mu, slips in ((.02, True), (.03, False)):
        st = _incline_setup(3., params={"beta": beta, "m": 1., "mu_s": mu})
        rec = {}
        INCLINE.advance(INCLINE.initial(st), np.zeros((64, 2)), st, 0, 4, record=rec)
        assert bool(rec.get("slip_ticks")) == slips
        assert (math.tan(math.radians(3.)) > mu*(1+beta)/beta) == slips


def test_slipping_acceleration_uses_kinetic_friction():
    st = _incline_setup(3., params={"beta": 1., "m": 1., "mu_s": .02})
    X = INCLINE.advance(INCLINE.initial(st), np.zeros((64, 2)), st, 0, 3)
    mu_k, a = .8*.02, math.radians(3.)
    acc = -INCLINE.G*math.sin(a)+mu_k*INCLINE.G*math.cos(a)
    alpha = mu_k*INCLINE.G*math.cos(a)*16./(1.*16.**2)     # friction up the incline spins the cylinder towards rolling down
    assert np.allclose(X[:, 1], acc*np.arange(4), atol=1e-12) and np.allclose(X[:, 3], alpha*np.arange(4), atol=1e-12)


def test_bounce_reverses_v_keeps_omega_and_rolls_again_with_contact_angular_momentum():
    """Level track: the elastic stop reverses v, keeps omega; the slip conserves L = I omega - m r v about the contact point and
    ends in rolling at v_f = -L / (m r (1 + beta))."""
    beta, m, r = .5, 1.3, 16.
    st = _incline_setup(0., s0=40., v0=-3., params={"beta": beta, "m": m, "mu_s": .2})
    rec = {}
    X = INCLINE.advance(INCLINE.initial(st), np.zeros((64, 2)), st, 0, 40, record=rec)
    kinds = [e[1] for e in rec["events"]]
    assert kinds[:3] == ["stop", "slip_start", "slip_end"] or kinds[:2] == ["stop", "slip_end"]
    L0 = beta*m*r*r*(3./r)-m*r*3.            # just after the bounce: v = +3, omega = +3 / r
    v_f = -L0/(m*r*(1+beta))
    assert abs(X[-1, 1]-v_f) < 1e-12 and abs(X[-1, 1]+X[-1, 3]*r) < 1e-12
    E = INCLINE.energy(X, st)
    assert np.allclose(E-E[0], X[:, 4]-X[:, 5], atol=1e-12) and X[-1, 5] > 0.


def test_slow_impact_ends_in_stop_contact_and_a_push_away_leaves():
    st = _incline_setup(2., s0=16.02, v0=-.01, params={"beta": .5, "m": 1., "mu_s": .4})
    rec = {}
    u = np.zeros((64, 2))
    X = INCLINE.advance(INCLINE.initial(st), u, st, 0, 4, record=rec)
    assert X[-1, 6] == RS.LOWER and X[-1, 0] == st.geometry["s_lo"] and X[-1, 1] == 0.
    assert "stop_contact" in [e[1] for e in rec["events"]]
    u[4:8, 0] = .5                                 # push up the incline, away from the lower stop
    rec2 = {}
    Y = INCLINE.advance(X[-1], u, st, 4, 4, record=rec2)
    assert Y[-1, 6] == RS.REST and Y[-1, 0] > st.geometry["s_lo"] and "stop_leave" in [e[1] for e in rec2["events"]]
    u2 = np.zeros((64, 2)); u2[4:8, 0] = -.5       # push into the stop: stays
    Z = INCLINE.advance(X[-1], u2, st, 4, 4)
    assert np.all(Z[:, 6] == RS.LOWER) and np.all(Z[:, 0] == st.geometry["s_lo"])


@pytest.mark.parametrize("name", ROT)
def test_energy_budget_and_bitwise_continuation(name):
    m = core.model(name)
    for tid in range(6):
        acc = V.accepted(name, tid)
        X = m.trajectory(acc.setup, acc.schedule.u)
        w = 2 if name == ROT[0] else 4
        E = m.energy(X, acc.setup)
        assert np.abs(E-E[0]-(X[:, w]-X[:, w+1])).max() <= 1e-11*m.energy_scale(X[0], acc.setup)
        for t0 in (0, 17, 40):
            Y = m.advance(X[t0+1], acc.schedule.u, acc.setup, t0, 64-t0)
            assert np.array_equal(Y, X[t0+1:])


def test_rolling_constraint_holds_in_every_rolling_tick():
    for tid in range(8):
        acc = V.accepted("rolling_incline", tid)
        tr = INCLINE.truth(acc.setup, acc.schedule.u)
        slip = set(tr["slip_ticks"]) | set(tr["stop_contact_ticks"]) | {int(e[0]) for e in tr["events"]}
        X, r = tr["states"], acc.setup.geometry["radius"]
        for f, t in enumerate(tr["ticks"][1:], start=1):
            if t-1 not in slip and t-1 >= 0:
                assert abs(X[f, 1]+X[f, 3]*r) <= 1e-9*(1+abs(X[f, 1]))


@pytest.mark.parametrize("op,dose", [("V1", .02), ("V2", .5), ("V3", .3)])
def test_wheel_violation_only_after_t_v(op, dose):
    m = core.model("fixed_axis_wheel")
    st = m.setup(3)
    u = np.zeros((64, 2)); u[:, 0] = .3
    a = m.trajectory(st, u)
    b = m.trajectory(m.with_violation(st, op, dose, 10), u)
    assert np.array_equal(a[:11], b[:11]) and not np.array_equal(a, b)


@pytest.mark.parametrize("op,dose", [("V1", 0.), ("V2", .5), ("V3", 0.)])
def test_incline_violation_only_after_t_v(op, dose):
    """Rolling down from rest (no stop within the window); a motor torque from tick 12 makes the cylinder slip (mu_s 0.05):
    V1 (no slip onset) shows there, V3 (rolling as beta = 0) from t_v on, V2 (push gain) on the push."""
    st = _incline_setup(3., s0=150., params={"beta": .5, "m": 1., "mu_s": .05})
    u = np.zeros((64, 2)); u[12:20, 1] = .3; u[24:30, 0] = .3
    a = INCLINE.trajectory(st, u)
    b = INCLINE.trajectory(INCLINE.with_violation(st, op, dose, 10), u)
    assert np.array_equal(a[:11], b[:11]) and not np.array_equal(a, b)
    assert np.all(a[:, 6] == RS.REST)


# ———————————————————— rendering ————————————————————
@pytest.mark.parametrize("name", ROT)
def test_rendering_hides_coefficients_and_shows_the_marker(name):
    m = core.model(name)
    st = m.setup(5)
    X = m.trajectory(st, _u(name, 5))[:6]
    other = replace(st, params={k: (c.hi if isinstance(c, core.Coef) else st.params[k]) for k, c in m.COEFS.items()})
    img = m.draw(X, st)
    assert img.shape == (6, 256, 256, 3) and img.dtype == np.uint8
    assert np.array_equal(img, m.draw(X, other))
    pts = m.visible_points(X, st)
    for f in range(6):                  # the white marker dot: centroid of the near-white pixels within the dot
        mk = pts[f, -1]
        ys, xs = np.mgrid[0:256, 0:256]
        wx, wy = xs+.5, 256.-(ys+.5)
        near = np.hypot(wx-mk[0], wy-mk[1]) < 7.
        white = near & (img[f].min(-1) > 235)
        assert white.sum() >= 10
        assert np.hypot(wx[white].mean()-mk[0], wy[white].mean()-mk[1]) < 1.


# ———————————————————— v1.4 rows and calibration ————————————————————
def test_rows_action_dimensions():
    for tid in range(40):
        uw = _u("fixed_axis_wheel", tid)
        assert not uw[:, 1].any()
        ui = _u("rolling_incline", tid)
        assert not np.any(ui[:, 0]*ui[:, 1])          # a push or a torque, never both in one tick
    assert schedule.schedule_of("fixed_axis_wheel", "v14").amp.dims == 1
    assert schedule.schedule_of("rolling_incline", "v14").amp.axis_aligned
    assert schedule.schedule_of("rolling_incline", "v14").weight("B") == 0.


def test_axis_aligned_draw_consumption_matches_one_dimensional():
    rule2 = schedule.AmplitudeRule({4: .2}, axis_aligned=True); rule1 = schedule.AmplitudeRule({4: .2}, dims=1)
    for seed in range(20):
        g1, g2 = np.random.default_rng(seed), np.random.default_rng(seed)
        u1, _ = schedule.draw_value_v14(g1, 4, rule1)
        u2, _ = schedule.draw_value_v14(g2, 4, rule2)
        assert g1.random() == g2.random()                 # same consumption (3 uniforms)
        assert abs(np.hypot(*u2)-abs(u1[0])) < 1e-15 and (u2[0] == 0.) != (u2[1] == 0.)
    with pytest.raises(ValueError):
        schedule.AmplitudeRule({4: .2}, dims=1, axis_aligned=True)


def test_rows_equal_the_recorded_calibration():
    ref = json.loads((ROOT/"reference/physlaw/v14_rotation_calibration.json").read_text())
    for name in ROT:
        floors = {int(k): v for k, v in ref[name]["registered_floors"].items()}
        assert dict(schedule.schedule_of(name, "v14").amp.u_min) == floors
        assert tuple(ref[name]["settle"]) == schedule.V14_SETTLE[name]
        for L, row in ref[name]["calibration"]["lengths"].items():
            if row["floor"] is not None:
                assert floors[int(L)] == row["floor"]


def test_wheel_floor_reaches_three_sigma_on_the_corner_and_one_tick_cannot():
    st = WHEEL.setup(0, params={"I": WHEEL.I_HI, "gamma": WHEEL.GAMMA_HI})
    line = 3*learnability.SIGMA_PX
    q = np.array([0., 0., 0., 0.])
    for L, f in schedule.schedule_of("fixed_axis_wheel", "v14").amp.u_min:
        u = np.zeros((64, 2)); u[:L, 0] = f
        X1, X0 = WHEEL.advance(q, u, st, 0, L+16), WHEEL.advance(q, np.zeros((64, 2)), st, 0, L+16)
        d = np.linalg.norm(WHEEL.visible_points(X1, st)-WHEEL.visible_points(X0, st), axis=-1).max()
        assert d >= line*1.15
    u = np.zeros((64, 2)); u[0, 0] = .5
    X1 = WHEEL.advance(q, u, st, 0, 17)
    assert np.linalg.norm(WHEEL.visible_points(X1, st)-WHEEL.visible_points(WHEEL.advance(q, 0*u, st, 0, 17), st),
                          axis=-1).max() < line


# ———————————————————— dataset path ————————————————————
@pytest.mark.parametrize("name", ROT)
def test_dataset_frames_follow_the_accepted_generation(name):
    old = _active(name, KNOBS)
    try:
        sysm = systems.REGISTRY[name]
        hid, frames = sysm.frames(3)
        acc = V.accepted(name, 3)
        X = core.model(name).trajectory(acc.setup, acc.schedule.u)
        assert frames.shape == (65, 256, 256, 3) and hid.shape == (65, sysm.state_dim)
        assert np.array_equal(hid, core.model(name).hidden(X[1:], acc.setup))
        rec = V.record(acc)
        assert rec["spec"] == 4 and rec["catalog"]["physics_system"] == "rotation"
    finally:
        datasets._set_for_tests(old)


@pytest.mark.parametrize("name", ROT)
def test_attempt0_is_generation_without_acceptance(name):
    for tid in range(5):
        sch = V.plan(name, tid, 0)
        assert np.array_equal(sch.u, _u(name, tid))
        st = V.setup_at(name, tid, "train", None, 0, sch)
        base = core.model(name).setup(tid)
        assert st.params == base.params
        acc = V.accepted(name, tid)
        if acc.attempt == 0:
            assert np.array_equal(acc.schedule.u, sch.u)


def test_acceptance_judges_the_marker_of_the_wheel():
    """A wheel segment is judged on the marker dot (the axle never moves): with a zero-length judged window the peak is the
    marker chord."""
    acc = V.accepted("fixed_axis_wheel", 1)
    X = WHEEL.trajectory(acc.setup, acc.schedule.u)
    rep = V.segment_report(WHEEL, acc.setup, acc.schedule, X, learnability.AcceptRule())
    assert rep["n_full"]+rep["n_cut"] == len(V.actions_of(acc.schedule)) and not rep["fail"]
    assert V._points(WHEEL, acc.setup, X).shape == (65+1, 1, 2)


# ———————————————————— exam adapter (spec=4) ————————————————————
@pytest.mark.parametrize("name", ROT)
def test_spec4_adapter_uses_the_accepted_generation(name):
    ad = adapter.LawExamAdapter(name)
    assert ad.spec == 4 and ad.horizon == 64
    tid = 6 if name == ROT[0] else next(i for i in range(6, 60)          # an incline id with slip and enough rolling ticks
                                         if 8 <= len(INCLINE.truth(V.accepted(name, i).setup, V.accepted(name, i).schedule.u)
                                                     ["slip_ticks"]) <= 20)
    acc = V.accepted(name, tid)
    assert np.array_equal(ad.actions(tid), acc.schedule.u) and ad.setup(tid) is acc.setup
    ts = ad.true_state(tid, 30)
    tail = ad.simulate(ts, None, ad.actions(tid)[30:40], 10)
    assert np.array_equal(tail, ad._truth(tid)["states"][31:42])
    ro = ad.readout_target(core.model(name).hidden(ad._truth(tid)["states"], acc.setup))
    assert ro.shape == (66, len(RS.MODELS[name].POINTS), 2)
    q = ad.law_quantities(ro, acc.setup.params, acc.setup)
    X = ad._truth(tid)["states"]
    if name == ROT[0]:
        assert np.allclose(q["angle"]-q["angle"][0], X[:, 0]-X[0, 0], atol=1e-9)
    else:
        assert np.allclose(q["s"], X[:, 0], atol=1e-9)
        # readout interval k (frames k -> k+1) is tick k - 1 (state f is the state at the start of tick f - 1)
        bad = set(ad._truth(tid)["slip_ticks"]) | set(ad._truth(tid)["stop_contact_ticks"])
        roll = [k for k in range(1, 65) if k-1 not in bad and not any(k-1 <= e[0] < k for e in ad._truth(tid)["events"])]
        assert len(roll) > 40 and np.abs(q["rolling_residual"][roll]).max() < 1e-8
        assert np.abs(q["rolling_residual"][sorted(t+1 for t in ad._truth(tid)["slip_ticks"])]).max() > 1e-3
    with pytest.raises(ValueError):
        ad.law_quantities(ro, acc.setup.params)
    with pytest.raises(ValueError):
        adapter.LawExamAdapter(name, spec=1)
    mask = ad.applicability_mask(adapter.Window(6, 32, 8))
    assert set(mask) == set(RS.MODELS[name].LAWS)


def test_legacy_adapter_unchanged_for_m1():
    a = adapter.LawExamAdapter("oscillator_net")
    assert a.spec is None and a.horizon == core.horizon("oscillator_net")
    assert np.array_equal(a.actions(3), core.expand(*core.commanded("oscillator_net", 3, a.horizon), a.horizon))


# ———————————————————— V14-rotation fix 1 (Codex review) ————————————————————
@pytest.mark.parametrize("side", [-1, 1])
def test_tangential_arrival_at_a_stop_then_a_push_into_it_enters_contact(side):
    """Codex P2: a phase that ends exactly at a stop face with v = 0 (tangential arrival) must enter contact when the next
    tick accelerates into the stop (the impact search only takes t > 0 roots moving into the stop)."""
    st = _incline_setup(0., r=16., params={"beta": .5, "m": 1., "mu_s": .4})
    lo, hi = st.geometry["s_lo"], st.geometry["s_hi"]
    bound = lo if side < 0 else hi
    s0, v0 = bound-side*.0625, side*.125
    q = np.array([s0, v0, 0., -v0/16., 0., 0., RS.REST])
    u = np.zeros((64, 2)); u[0, 0] = -side*.1875; u[1, 0] = side*.5      # decelerate onto the face, then push into it
    X = INCLINE.advance(q, u, st, 0, 1)
    assert X[-1, 0] == bound and X[-1, 1] == 0. and X[-1, 6] == RS.REST
    rec = {}
    Y = INCLINE.advance(X[-1], u, st, 1, 3, record=rec)
    assert np.all(Y[1:, 0] == bound) and Y[-1, 6] == (RS.LOWER if side < 0 else RS.UPPER)
    assert [e[1] for e in rec["events"]][:1] == ["stop_contact"] and rec["events"][0][0] == 1.
    E = INCLINE.energy(Y, st)
    assert np.allclose(E-E[0], (Y[:, 4]-Y[:, 5])-(Y[0, 4]-Y[0, 5]), atol=1e-12)


def test_angle_aliasing_is_inadmissible_and_never_accepted():
    """Codex P1: extrap id 33 (attempt 0) turns by 3.58 rad in one tick, read back as -2.70 rad/tick. Steps above
    ANGLE_STEP_MAX reject the attempt; no accepted incline or wheel trajectory exceeds it."""
    name = "rolling_incline"
    sch = V.plan(name, 33, 0)
    st = V.setup_at(name, 33, "extrap", None, 0, sch)
    X0 = INCLINE.trajectory(st, sch.u)
    bad = INCLINE.inadmissible(X0, st)
    assert bad and max(b[2] for b in bad) > math.pi and all(b[3] == "angle_step" for b in bad)
    acc = V.accepted(name, 33, "extrap")
    assert acc.attempt > 0 and any(f[3] == "angle_step" for f in acc.report["rejected"][0]["fail"])
    X = INCLINE.trajectory(acc.setup, acc.schedule.u)
    assert np.abs(np.diff(X[:, 2])).max() <= INCLINE.ANGLE_STEP_MAX and not INCLINE.inadmissible(X, acc.setup)
    q = INCLINE.law_quantities(INCLINE.visible_points(X, acc.setup), acc.setup.params, acc.setup)
    assert np.allclose(q["angular_velocity"], np.diff(X[:, 2]), atol=1e-9)
    rec = V.record(acc)
    assert rec["acceptance"]["rejected"][0]["fail"][0][3] == "angle_step"
    for tid in range(20):
        a = V.accepted("fixed_axis_wheel", tid, "extrap")
        assert np.abs(np.diff(WHEEL.trajectory(a.setup, a.schedule.u)[:, 0])).max() < WHEEL.ANGLE_STEP_MAX


def test_spec4_adapter_refuses_worlds_with_the_default_spec():
    """Codex P3: the default spec of a v1.4-only scene is applied before the worlds check."""
    for name in ROT:
        with pytest.raises(ValueError):
            adapter.LawExamAdapter(name, worlds=4)
        with pytest.raises(ValueError):
            adapter.LawExamAdapter(name, spec=4, worlds=4)

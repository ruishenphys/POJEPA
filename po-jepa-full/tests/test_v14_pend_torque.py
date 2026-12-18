"""V14 pendulum, one-dimensional torque action (Jerry 2026-12-17 15:22 UTC; drive [0.2, 0.6], ~16:12 UTC card option B):
second_order.PendulumTorque, the one-dimensional amplitude rule of physlaw.schedule, learnability with action_dims = 1, and
the registered pendulum row against reference/physlaw/v14_floors.json."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from po_jepa import second_order
from po_jepa.physlaw import learnability as LN, schedule as S

PT, PL = second_order.PENDULUM_TORQUE, second_order.SYSTEMS["pendulum"]
REF = json.loads((Path(__file__).resolve().parents[1]/"reference/physlaw/v14_floors.json").read_text())


def _g(*e):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(e))))


# ———————————————— physics ————————————————
def test_torque_field_closed_form_and_batch():
    g = _g(1)
    for _ in range(50):
        th, om, tau, gl, gam, k = g.uniform(-4, 4), g.uniform(-3, 3), g.uniform(-.5, .5), g.uniform(.5, 1.3), g.uniform(0, .2), \
            g.uniform(.8, 2.4)
        f = PT.field(np.array([th, om]), np.array([tau, 0.]), gl, gam, k)
        assert f == pytest.approx([om, -gl*math.sin(th)-gam*om+k*tau], abs=1e-13)
        # the planar-force pendulum differs only by cos(theta) on the drive term (same K, same coefficients)
        f_old = PL.field(np.array([th, om]), np.array([tau, 0.]), gl, gam, k)
        assert f[1]-f_old[1] == pytest.approx(k*tau*(1-math.cos(th)), abs=1e-12)
    q = g.uniform(-3, 3, (2, 7)); u = np.stack((g.uniform(-.5, .5, 7), np.zeros(7))); gl = g.uniform(.5, 1.3, 7)
    batch = PT.field(q, u, gl, .1, 2.)
    for j in range(7):
        assert batch[:, j] == pytest.approx(PT.field(q[:, j], u[:, j], gl[j], .1, 2.), abs=1e-15)


def test_torque_tick_rejects_u_y_and_integrates():
    params = {"g_over_l": 9.81, "damping": .2, "drive": 1.}             # inside variants.PARAMS (the slow box is not yet)
    q = np.array([.3, -.5])
    with pytest.raises(ValueError):
        PT.tick(q, np.array([.2, .1]), params)
    with pytest.raises(ValueError):
        PT.tick(q, np.array([0., -1e-9]), params)
    out = PT.tick(q, np.array([.2, 0.]), params)
    ref = second_order._rk4(lambda x: np.array([x[1], -9.81*math.sin(x[0])-.2*x[1]+PT.K*.2]), q, second_order.PERIOD/50, 50)
    assert out == pytest.approx(ref, abs=1e-12)
    # no torque: the same free pendulum as the planar-force class
    free = PT.tick(q, np.zeros(2), params)
    assert free == pytest.approx(PL.tick(q, np.zeros(2), params), abs=1e-12)
    assert PT.ACTION_DIMS == 1 and "pendulum_torque" not in second_order.SYSTEMS and PT.name == "pendulum"


def test_constant_small_torque_matches_linear_response():
    # small angles, no damping: theta'' = -w0^2 theta + k tau from rest -> theta(t) = k tau / w0^2 (1 - cos w0 t)
    w2, k, tau = 1.2, 1., .01
    q, out = np.zeros(2), []
    for _ in range(20):
        q = second_order._rk4(lambda x: PT.field(x, np.array([tau, 0.]), w2, 0., k), q, second_order.PERIOD/50, 50)
        out.append(q[0])
    t = .25*np.arange(1, 21)
    assert np.array(out) == pytest.approx(k*tau/w2*(1-np.cos(math.sqrt(w2)*t)), rel=2e-3, abs=1e-7)


def test_planar_pendulum_unchanged():
    # the v1.3 pendulum keeps its planar force (registered datasets): a push along the rod has no torque
    th = .7
    f = PL.field(np.array([th, 0.]), np.array([math.sin(th), -math.cos(th)]), 1., 0., 4.)
    assert f[1] == pytest.approx(-math.sin(th), abs=1e-14)
    assert PL.field(np.array([th, 0.]), np.array([0., .5]), 1., 0., 4.)[1] == pytest.approx(-math.sin(th)+4*.5*math.sin(th))


# ———————————————— one-dimensional amplitude rule ————————————————
def test_registered_pendulum_row_is_torque():
    row = S.SYSTEMS_V14["pendulum"]
    assert row.amp.dims == 1 and not row.threshold_grid and row.amp.lengths == tuple(range(1, 33))
    signs, n = [], 0
    for i in range(2000):
        sc = S.generate("pendulum", _g(43, i), version="v14")
        assert sc.meta == {"version": "v14", "action_dims": 1} and S.record(sc)["action_dims"] == 1
        assert not sc.u[:, 1].any() and np.abs(sc.u[:, 0]).max() <= .5
        for s in sc.segments:
            if any(s.value):
                L = s.end-s.start
                assert s.value[1] == 0. and row.amp.floor(L)-1e-12 <= abs(s.value[0]) <= .5 and s.tier == 0
                signs.append(s.value[0] > 0); n += 1
    assert n > 4000 and abs(np.mean(signs)-.5) < .02


def test_torque_value_draw_and_consumption():
    rule = S.AmplitudeRule({1: .3, 2: .1}, dims=1)
    for i in range(500):
        g, h = _g(9, i), _g(9, i)
        u, tier = S.draw_value_v14(g, 1, rule)
        a, b, c = h.random(3)
        assert tier == 0 and u[1] == 0. and u[0] == pytest.approx((.3+.2*b)*(1 if c < .5 else -1))
        assert g.random() == h.random()                                  # exactly 3 uniforms consumed
    with pytest.raises(ValueError):
        S.draw_value_v14(_g(1), 1, rule, grid=True)
    with pytest.raises(ValueError):
        S.AmplitudeRule({1: .3}, dims=3)
    with pytest.raises(ValueError):
        S.SystemSchedule((.3, .1, .2, .1, 0., .3), ("range", (2, 6)), (2, 6), (8, 16), settle=(4, 8), threshold_grid=True,
                         amp=S.AmplitudeRule({L: .2 for L in range(1, 33)}, dims=1))
    # a push cut at the horizon is raised along u_x only
    row = S.SystemSchedule((.3, .1, .2, .1, 0., .3), ("range", (2, 6)), (2, 6), (8, 16), settle=(4, 8),
                           amp=S.AmplitudeRule({L: .2 for L in range(1, 17)} | {1: .4}, dims=1))
    u, tier, name = S._fit_tail(np.array([-.1, 0.]), 0, "push", 1, row)
    assert u == pytest.approx([-.4, 0.]) and name == "push"


def test_two_dim_rows_unchanged():
    # dims defaults to 2: the double-well row draws planar values and records no action_dims
    sc = S.generate("double_well", _g(44, 0), version="v14")
    assert "action_dims" not in sc.meta and S.SYSTEMS_V14["double_well"].amp.dims == 2


def test_action_bank_is_torque():
    bank = LN.action_bank("pendulum", n=200)
    assert bank.shape == (200, 64, 2) and not bank[..., 1].any() and (bank[..., 0] != 0).any()


# ———————————————— learnability with a one-dimensional action ————————————————
K_, PX = 2., 10.
A_ = math.exp(-K_*.25)


def _step_x(q, u, P):                       # only u_x moves the (one-coordinate) readout; u_y would be invisible
    return A_*q+(1-A_)*(P["b"][:, None]/K_)*np.stack((u[:, 0], np.zeros(len(u))), -1)


def _toy(dims):
    return LN.SceneModel("toy", _step_x, lambda q: PX*q[..., None, :], lambda g, corner=None: {"b": 1.},
                         lambda g, p: np.zeros(2), {}, action_dims=dims)


@pytest.fixture
def torque_toy(monkeypatch):
    monkeypatch.setitem(S.SYSTEMS_V14, "toy1", S.SystemSchedule(
        (.3, .1, .2, .1, 0., .3), ("range", (2, 6)), (2, 6), (8, 16), settle=(4, 8),
        amp=S.AmplitudeRule({L: .2 for L in range(1, 17)}, dims=1)))


def test_directions():
    th = np.linspace(0, 2*math.pi, 13)
    d1 = LN.directions(_toy(1), th)
    assert set(np.unique(d1[:, 0])) == {-1., 1.} and not d1[:, 1].any()
    assert LN.directions(_toy(2), th) == pytest.approx(np.stack((np.cos(th), np.sin(th)), -1))


def test_calibration_uses_the_action_dimension(torque_toy):
    sigma = .3
    res = LN.calibrate_u_min(_toy(1), [2, 8], sigma, n=100, version="v14", schedule_system="toy1", corner=None)
    for L in (2, 8):
        r_star = 3*sigma/(PX*(1/K_)*(1-A_**L))
        assert r_star-1e-9 <= res["_raw"][L] <= r_star+.011
    # with planar directions some pushes point along u_y and move nothing: no magnitude reaches every draw
    planar = LN.calibrate_u_min(_toy(2), [8], sigma, n=100, version="v14", schedule_system="toy1", corner=None)
    assert planar[8] is None


def test_settle_draws_follow_action_dims(torque_toy):
    R = LN.trajectories(_toy(1), 20, schedule_system="toy1", seed=2)
    st = LN.settle_times(_toy(1), R, .3, lengths=(4,), n=50)
    assert st["t_peak"]["90"] == 0.                                   # first order: largest difference at the push end


# ———————————————— registered row against the reference ————————————————
def test_registered_pendulum_row_matches_reference():
    ref = REF["pendulum"]
    assert ref["rule"]["action_dims"] == 1 and ref["rule"]["target"] == 1. and ref["rule"]["corner_edge"] == 0.
    assert ref["rule"]["box"]["drive"][:2] == [.2, .6] and ref["rule"]["box"]["g_over_l"][:2] == [.5, 1.3]
    f = ref["floors"]["1.21"]
    row = S.SYSTEMS_V14["pendulum"]
    for L in range(1, 17):
        assert row.amp.floor(L) == f[str(L)]
    assert all(row.amp.floor(L) == max(f["16"], f["24"]) for L in range(17, 25))
    assert all(row.amp.floor(L) == max(f["24"], f["32"]) for L in range(25, 33))
    st = ref["settle_t_first_peak"]["1.21"]
    assert row.settle == (math.ceil(st["75"]), math.ceil(st["90"])) == row.gap == row.rest
    rc = ref["recheck"]["1.21"]
    assert rc["passed"] and rc["rounds"][-1]["n_full_fail"] == 0
    assert {int(k): v for k, v in rc["final_floors"].items()} == {L: row.amp.floor(L) for L in row.amp.lengths}
    assert tuple(rc["settle"]) == row.settle


# ———————————————— deliberate-breakage tool judges only real test failures ————————————————
def test_mutation_tool_judge():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mutate_pend_torque", Path(__file__).resolve().parents[1]/"tools/mutate_pend_torque.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    call_fail = '<testsuites><testsuite><testcase name="t"><failure message="assert 1 == 2"/></testcase></testsuite></testsuites>'
    setup_err = ('<testsuites><testsuite><testcase name="t"><error message="failed on setup with &quot;RuntimeError: '
                 'fixture failed&quot;"/></testcase></testsuite></testsuites>')
    passed = '<testsuites><testsuite><testcase name="t"/></testsuite></testsuites>'
    assert mod.judge(1, call_fail)
    assert not mod.judge(1, setup_err)            # Codex fix1 P2: only a setup error, message contains "failed" -> MISSED
    assert not mod.judge(0, passed) and not mod.judge(2, call_fail) and not mod.judge(1, passed)

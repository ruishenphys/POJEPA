"""Segment V14-new (dataset v1.4): the projectile, spring_oscillator and open_chain generators (physlaw.textbook_scenes).

Reference values are closed-form solutions written out here (not the code under test): free flight with linear drag, the
damped harmonic oscillator with a constant force, the two normal modes of a collinear three-mass chain.
"""
import math

import numpy as np
import pytest

from po_jepa import datasets
from po_jepa.physlaw import certify, core, textbook_scenes as TS

NEW = ("projectile", "spring_oscillator", "open_chain")
P, S, C = (core.model(n) for n in NEW)


def with_geometry(model, setup, **geo):
    g = dict(setup.geometry); g.update(geo)
    return core.Setup(setup.system, setup.trajectory_id, setup.params, setup.meta, g, setup.appearance)


def acts(name, tid, horizon=64):
    return core.expand(*core.commanded(name, tid, horizon), horizon)


# ———————————————————— registration and metadata ————————————————————

def test_appended_after_the_spec_names_without_moving_any_index():
    assert core.ORDER[:3] == ("oscillator_net", "forced_bodies", "unequal_collisions")
    # integration: V14-split's five puck scenes follow at 36-40 (len 28), the agreed index block
    assert core.ORDER[19] == "dye_flow" and len(core.ORDER) == 30          # V14-rotation appended two
    assert core.ORDER[20:23] == NEW == core.V14_NEW
    assert [core.SYSTEM_INDEX[n] for n in NEW] == [33, 34, 35]
    assert core.entropy("projectile", 7, core.STREAM_PARAM) == [1703, 1033, 7, 16]
    assert core.entropy("open_chain", 0, core.STREAM_INIT) == [1703, 1035, 0, 0]
    # V14-integ: registered as datasets at positions 16-18 (spec=4 only); the stream index stays 33-35
    assert [datasets.SYSTEMS.index(n) for n in NEW] == [16, 17, 18]
    assert all(core.model(n).name == n and core.PHYSICAL_TICK_SECONDS[n] == .25 for n in NEW)


def test_catalog_fields_in_the_setup_meta():
    want = {"projectile": ("kinematics", 1, 2, "projectile/projectile"),
            "spring_oscillator": ("vibration", 7, 1, "spring_oscillator/peg"),
            "open_chain": ("vibration", 7, 4, "open_chain/chain")}
    for n, (system, order, scene, sid) in want.items():
        meta = core.model(n).setup(3).meta
        assert (meta["physics_system"], meta["system_order"], meta["scene_order"]) == (system, order, scene)
        assert meta["generator_scene_id"] == meta["identifiable_mechanism_id"] == sid


@pytest.mark.parametrize("name", NEW)
def test_geometry_independent_of_coefficients_and_modes(name):
    m = core.model(name)
    for tid in (0, 5, 1801):
        base = m.initial(m.setup(tid))
        for mode in core.MODES:
            assert np.array_equal(m.initial(m.setup(tid, mode=mode)), base)
        over = {k: c.hi for k, c in m.COEFS.items()}
        assert np.array_equal(m.initial(m.setup(tid, params=over)), base)
    assert not np.array_equal(m.initial(m.setup(0)), m.initial(m.setup(1)))


@pytest.mark.parametrize("name", NEW)
def test_coefficient_tables(name):
    m = core.model(name)
    core.check_table(m.COEFS, m.COMBOS)
    terms = {c.term for c in m.COEFS.values()}
    assert len(terms) >= 2                              # spec §3.1: at least two coefficients of different terms
    for tid in range(40):
        p = m.setup(tid).params
        for k, c in m.COEFS.items():
            assert p[k] == 0. and c.p_zero > 0. or c.lo <= p[k] <= c.hi


def test_declared_ranges_and_gains():
    assert (P.G0, P.COEFS["g"].lo, P.COEFS["g"].hi, P.COEFS["gamma"].hi) == (3., .12, .36, .05)
    assert (S.F0, S.COEFS["m0"].lo, S.COEFS["m0"].hi, S.COEFS["k"].lo, S.COEFS["k"].hi, S.COEFS["gamma"].hi, S.OFFSET, S.SPEED) == (3., .5, 2., .015, .06, .06, 50., 2.)
    assert C.F0 == 3. and (C.L_LO, C.L_HI) == (54., 90.) and C.NMAX == 3
    assert (C.COEFS["k"].lo, C.COEFS["k"].hi, C.COEFS["gamma"].hi) == (2*(2*math.pi/24)**2/4, 2*(2*math.pi/24)**2, .1)


# ———————————————————— projectile ————————————————————

def flight(x0, v0, a, gamma, t):
    """Closed form of x'' = a - gamma x' (constant a): gamma = 0 gives x0 + v0 t + a t^2 / 2."""
    t = np.asarray(t, dtype=float)[:, None]
    if gamma == 0.:
        return x0+v0*t+.5*a*t*t
    return x0+a*t/gamma+(v0-a/gamma)*(1.-np.exp(-gamma*t))/gamma


def test_projectile_free_flight_is_a_parabola():
    s = P.setup(2, params={"g": .2, "gamma": 0.})
    s = with_geometry(P, s, x0=np.array([[60., 60.]]), v0=np.array([[2., 4.]]))
    st = P.trajectory(s, np.zeros((32, 2)))
    x = P.readout_target(st, s)[:, 0]
    ref = flight(np.array([60., 60.]), np.array([2., 4.]), np.array([0., -.2]), 0., np.arange(0, 34))   # frame f = tick f-1
    assert np.abs(x-ref).max() < 1e-9
    assert np.abs(np.diff(x[:, 0], 2)).max() < 1e-12                       # uniform horizontal motion
    assert np.abs(np.diff(x[:, 1], 2)+.2).max() < 1e-11                     # constant vertical acceleration -g


def test_projectile_action_is_an_acceleration_with_drag():
    s = P.setup(4, params={"g": .3, "gamma": .04})
    s = with_geometry(P, s, x0=np.array([[100., 80.]]), v0=np.array([[-1., 3.]]))
    u = np.zeros((32, 2)); u[:] = [.125, .2]     # G0 u = (0.375, 0.6): the ball stays clear of the walls for 32 ticks
    x = P.readout_target(P.trajectory(s, u), s)[:, 0]
    a = np.array([P.G0*.125, P.G0*.2-.3])
    # tick -1 has u = 0 (prehistory), so start the closed form at tick 0 from the simulated state
    st0 = P.trajectory(s, u)[1]
    ref = flight(st0[:2], st0[2:4], a, .04, np.arange(0, 33))
    assert np.abs(x[1:]-ref).max() < 1e-8


def test_projectile_elastic_floor_keeps_energy_and_flips_vy():
    s = P.setup(1, params={"g": .3, "gamma": 0.})
    s = with_geometry(P, s, x0=np.array([[128., 40.]]), v0=np.array([[1., 0.]]))
    rec = {}
    st = P.trajectory(s, np.zeros((32, 2)), record=rec)
    walls = [e for e in rec["events"] if e[1] == "wall"]
    assert walls and walls[0][2] == (0, 2)                                   # the floor
    t_hit = walls[0][0]
    assert t_hit == pytest.approx(-1+math.sqrt(2*30/.3), abs=1e-9)          # from y = 40 to y = r = 10, starting at tick -1
    E = P.energy(st, s)
    assert np.abs(E-E[0]).max() < 1e-9*P.energy_scale(st[0], s)
    assert np.all(P.readout_target(st, s)[:, 0, 1] >= P.RADIUS-1e-9)


# ———————————————————— spring oscillator ————————————————————

def damped(x0, v0, F, k, m, gamma, t):
    """Closed form of m x'' = -k x - gamma m x' + F (underdamped, per axis), x measured from the peg."""
    t = np.asarray(t, dtype=float)[:, None]
    xs = F/k; w = math.sqrt(k/m-gamma*gamma/4)
    A = x0-xs; B = (v0+gamma/2*A)/w
    return xs+np.exp(-gamma/2*t)*(A*np.cos(w*t)+B*np.sin(w*t))


def test_spring_oscillator_matches_the_damped_closed_form():
    s = S.setup(6, params={"m0": 1.3, "k": .07, "gamma": .05})
    peg = s.geometry["peg"]
    s = with_geometry(S, s, x0=(peg+[15., -8.])[None], v0=np.array([[.5, 1.]]))
    u = np.zeros((32, 2)); u[:] = [.3, -.2]
    st = S.trajectory(s, u)
    x = S.readout_target(st, s)[1:, 0]-peg
    ref = damped(st[1, :2]-peg, st[1, 2:4], S.F0*np.array([.3, -.2]), .07, 1.3, .05, np.arange(0, 33))
    assert np.abs(x-ref).max() < 1e-8


def test_spring_oscillator_period_and_isotropy():
    s = S.setup(9, params={"m0": 1., "k": .1, "gamma": 0.})
    peg = s.geometry["peg"]
    s1 = with_geometry(S, s, x0=(peg+[20., 0.])[None], v0=np.zeros((1, 2)))
    x = S.readout_target(S.trajectory(s1, np.zeros((64, 2))), s1)[:, 0]-peg
    T = 2*math.pi*math.sqrt(1./.1)                                           # 19.87 ticks
    assert np.abs(x[:, 0]-20.*np.cos(2*math.pi*np.arange(66)/T)).max() < 1e-7       # frame f is f ticks after the start
    rot = np.array([[0., -1.], [1., 0.]])
    s2 = with_geometry(S, s, x0=(peg+rot@[20., 0.])[None], v0=np.zeros((1, 2)))
    u = acts("spring_oscillator", 3)
    a = S.readout_target(S.trajectory(s1, u), s1)[:, 0]-peg
    b = S.readout_target(S.trajectory(s2, u@rot.T), s2)[:, 0]-peg
    assert np.abs(b-a@rot.T).max() < 1e-8


def test_spring_force_response_scales_with_inverse_mass():
    s = S.setup(8)
    x, v, _, _ = S.unpack(S.initial(s), 1)
    a0 = S.accel(x, v, np.zeros(2), s)[0]
    a1 = S.accel(x, v, np.array([.5, -.25]), s)[0]
    assert np.allclose(a1-a0, S.F0*np.array([[.5, -.25]])/s.params["m0"], atol=1e-14)


# ———————————————————— open chain ————————————————————

def straight_chain(m=1., k=.2, L=60.):
    s = C.setup(11, params={"m0": m, "m1": m, "m2": m, "k": k, "gamma": 0.})
    rest = np.array([[128.-L, 128.], [128., 128.], [128.+L, 128.]])
    geo = {"rest": rest, "lengths": np.array([L, L]), "v0": np.zeros((3, 2))}
    return with_geometry(C, s, **geo)


def test_open_chain_has_two_springs_and_pushes_disc_0():
    s = C.setup(5)
    assert s.geometry["edges"] == ((0, 1), (1, 2)) and s.geometry["topology"] == "chain"
    x, v, _, _ = C.unpack(C.initial(s), 3)
    a0 = C.accel(x, v, np.zeros(2), s)[0]; a1 = C.accel(x, v, np.array([.4, .1]), s)[0]
    assert np.allclose(a1[0]-a0[0], C.F0*np.array([.4, .1])/s.params["m0"], atol=1e-14)
    assert np.array_equal(a1[1:], a0[1:])


def test_open_chain_normal_modes_of_the_straight_chain():
    """Equal masses, collinear, axial motion: the end mode (middle at rest) has w^2 = k/m, the middle mode w^2 = 3k/m."""
    m, k, d = 1.2, .2, 4.
    for shape, w2 in (((-d, 0., d), k/m), ((d, -2*d, d), 3*k/m)):
        s = straight_chain(m, k)
        s = with_geometry(C, s, x0=s.geometry["rest"]+np.array([[shape[0], 0.], [shape[1], 0.], [shape[2], 0.]]))
        x = C.readout_target(C.trajectory(s, np.zeros((32, 2))), s)[:, :, 0]-s.geometry["rest"][:, 0]
        t = np.arange(-1, 33)
        ref = np.array(shape)[None]*np.cos(math.sqrt(w2)*(t+1))[:, None]
        assert np.abs(x-ref).max() < 1e-7


def test_open_chain_free_motion_conserves_momentum_and_energy():
    s = C.setup(4, params={"gamma": 0.})
    rec = {}
    st = C.trajectory(s, np.zeros((32, 2)), record=rec)
    assert not [e for e in rec["events"] if e[1] == "wall"]
    Pm, E = C.momentum(st, s), C.energy(st, s)
    assert np.abs(Pm-Pm[0]).max() < 1e-10 and np.abs(E-E[0]).max() < 1e-8*C.energy_scale(st[0], s)


def test_open_chain_initial_discs_apart():
    for tid in range(200):
        x = C.unpack(C.initial(C.setup(tid)), 3)[0]
        gaps = [math.hypot(*(x[j]-x[i]))-2*C.RADIUS for i in range(3) for j in range(i+1, 3)]
        assert min(gaps) >= C.INIT_GAP
        ends = math.hypot(*(x[2]-x[0]))
        assert ends > 2*C.RADIUS+40.                                         # far from touching at the start


# ———————————————————— shared properties ————————————————————

@pytest.mark.parametrize("name", NEW)
def test_energy_budget_closes(name):
    m = core.model(name)
    for tid in range(6):
        tr = m.truth(m.setup(tid), acts(name, tid))
        r = certify.energy_budget(tr["energy"], tr["work"], tr["dissipation"], tr["E_scale"])
        assert r["budget_residual"] < 1e-6


@pytest.mark.parametrize("name", NEW)
def test_bitwise_continuation(name):
    m = core.model(name)
    s = m.setup(3); u = acts(name, 3)
    st = m.trajectory(s, u)
    mid = m.advance(st[21], u, s, 20, 44)
    assert np.array_equal(mid, st[21:])


@pytest.mark.parametrize("name,op,dose", [("projectile", "V1", .1), ("projectile", "V2", .5), ("projectile", "V3", .05),
                                          ("spring_oscillator", "V1", .05), ("spring_oscillator", "V2", .5)])
def test_violation_only_after_t_v_and_budget_still_closes(name, op, dose):
    m = core.model(name)
    s = m.setup(2); u = acts(name, 2)
    sv = m.with_violation(s, op, dose, 20)
    a, b = m.trajectory(s, u), m.trajectory(sv, u)
    assert np.array_equal(a[:22], b[:22]) and not np.allclose(a[30:, :2], b[30:, :2])
    tr = m.truth(sv, u)
    assert certify.energy_budget(tr["energy"], tr["work"], tr["dissipation"], tr["E_scale"])["budget_residual"] < 1e-6


@pytest.mark.parametrize("name", NEW)
def test_rendering_hides_coefficients_and_is_resolution_independent(name):
    m = core.model(name)
    s = m.setup(7)
    hi = m.setup(7, params={k: c.hi for k, c in m.COEFS.items()})
    st = m.initial(s)[None]
    assert np.array_equal(m.draw(st, s), m.draw(st, hi))
    f224 = m.draw(st, s, resolution=224)
    assert f224.shape == (1, 224, 224, 3) and f224.dtype == np.uint8
    assert m.hidden(m.trajectory(s, acts(name, 7)), s).shape == (66, 4*m.NMAX)


def test_spring_peg_is_drawn_and_fixed():
    s = S.setup(0)
    peg = s.geometry["peg"]
    far = with_geometry(S, s, x0=(peg+[60., 0.])[None])
    img = S.draw(S.initial(far)[None], far)[0]
    row, col = int(256-peg[1]), int(peg[0])
    assert np.abs(img[row, col].astype(float)-S.PEG_COLOR).max() < 30.


@pytest.mark.parametrize("name", NEW)
def test_acceleration_bound_covers_the_step(name):
    m = core.model(name)
    h = 1./64
    for tid in range(10):
        s = m.setup(tid); n = m.n_of(s)
        u = np.array([.5, -.5])
        y = m.initial(s)
        x, v, _, _ = m.unpack(y, n)
        A = m.accel_bound(x, v, u, s, False, h)
        for f in np.linspace(0., 1., 9):
            yy = m.rk4(y, u, f*h, s, False)
            xx, vv, _, _ = m.unpack(yy, n)
            a = m.accel(xx, vv, u, s)[0]
            assert np.all(np.hypot(*a.T) <= A+1e-12)


def test_initial_draws_follow_the_declared_stream_0_order():
    """Independent replay of the stream-0 consumption order written in the docstrings (golden layout, not the code path)."""
    for tid in (0, 17, 1999):
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 1033, tid, 0])))
        x, y, sp, an = g.uniform(40., 216.), g.uniform(24., 120.), g.uniform(1.5, 5.), g.uniform(math.radians(30.), math.radians(150.))
        st = P.initial(P.setup(tid))
        assert np.allclose(st[:4], [x, y, sp*math.cos(an), sp*math.sin(an)], rtol=0, atol=1e-12)
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 1034, tid, 0])))
        peg = g.uniform(108., 148., 2); r = 50.*math.sqrt(g.random()); a = g.uniform(0., 2*math.pi)
        s = S.setup(tid)
        assert np.allclose(s.geometry["peg"], peg, atol=0) and np.allclose(S.initial(s)[:2], peg+r*np.array([math.cos(a), math.sin(a)]),
                                                                          atol=1e-12)


def test_spring_initial_offsets_cover_every_direction():
    ang = []
    for tid in range(400):
        s = S.setup(tid)
        d = S.initial(s)[:2]-s.geometry["peg"]
        ang.append(math.atan2(d[1], d[0]))
    counts = np.histogram(ang, bins=4, range=(-math.pi, math.pi))[0]
    assert counts.min() > 70                                                # about 100 per quadrant


# ———————————————————— v1.4 rows (calibrated with tools/v14_new_learnability.py on V14-core's learnability) ————————————————————
from po_jepa.physlaw import schedule as SCH  # noqa: E402 (S is the spring model above)

GENERIC_W = (.30, .10, .15, .20, 0., .25)
# push spec, A0 lengths, settle, shortest length, weights
V14_ROWS = {"projectile": (("range", (4, 12)), (8, 16), (1, 4), 2, GENERIC_W),
            "spring_oscillator": (("range", (8, 16)), (16, 32), (8, 10), 2, GENERIC_W),
            "open_chain": (("range", (8, 16)), (16, 32), (4, 5), 2, GENERIC_W)}


@pytest.mark.parametrize("name", sorted(V14_ROWS))
def test_v14_rows_registered_and_respected(name):
    push, a0, settle, shortest, weights = V14_ROWS[name]
    row = SCH.schedule_of(name, "v14")
    assert row.push == push and row.a0_push == a0 and row.settle == row.gap == row.rest == settle
    assert row.weights == weights
    assert min(row.amp.lengths) == shortest and max(row.amp.lengths) == 32
    assert set(row.amp.lengths) == set(range(shortest, 33))
    assert all(0. < f <= .5 for _, f in row.amp.u_min)
    seen = set()
    for i in range(400):
        sc = SCH.generate(name, np.random.Generator(np.random.PCG64(np.random.SeedSequence([43, i]))), version="v14")
        for s in sc.segments:
            if any(s.value):
                L = s.natural_end-s.start
                assert L >= shortest and math.hypot(*s.value) >= row.amp.floor(L)-1e-12
                seen.add(L)
    assert min(seen) >= shortest and (shortest in seen or row.weights[2] == 0.)   # B pulses (1-4) reach the shortest length


def test_v14_new_batched_integrators_match_the_repository():
    """tools/v14_new_learnability.py steps the three laws in batches for the learnability checks; away from walls its positions
    agree with the repository's event-driven integrator."""
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
    import v14_new_learnability as NL
    res = NL.check_against_repository(n=6, ticks=16)
    for name, r in res.items():
        assert r["checked"] >= 3 and r["max_gap_px"] < 1e-5, (name, r)
    walled = NL.check_against_repository(n=40, ticks=24, walls=True)
    for name in ("projectile", "open_chain"):          # the spring scene does not reach a wall from these draws
        r = walled[name]
        assert r["checked"] >= 3 and r["max_gap_px"] < 2., (name, r)


def test_v14_new_rows_equal_the_recorded_calibration():
    """The registered rows are the recorded calibration (reference/physlaw/v14_new_calibration.json, tools/v14_new_learnability.py
    calibrate100 / final_row): raw 100 % end-point-corner floors at sigma = V14_SIGMA x 1.2, rounded up to 0.01, lengths over
    0.5 dropped; settle = p75-p90 of the scene's statistic; the recorded gain is the registered one."""
    import json
    import pathlib
    import sys
    root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/"tools"))
    import v14_new_learnability as NL
    cal = json.loads((root/"reference/physlaw/v14_new_calibration.json").read_text())
    sg = str(SCH.V14_SIGMA)
    for name in core.V14_NEW:
        c = cal[name]
        assert c["sigma"] == SCH.V14_SIGMA and c["margin"] == NL.MARGIN
        m = core.model(name)
        assert c["gain"] == (m.G0 if name == "projectile" else m.F0), name
        row = NL.final_row(name, {"cal": {sg: {"raw": c["raw_floors"]}}, "settle_range": c["settle_range"]})
        assert SCH._systems_v14()[name] == row, name
        assert tuple(c["settle_range"]) == NL.settle_range(c["settle"], NL.SETTLE_KEY[name])


def test_v14_projectile_pushes_only_sideways_or_up():
    """Jerry 2026-12-17 15:23 UTC (visibility audit card 3): projectile actions have u_y >= 0, open loop; the other rows keep
    full-circle directions and the rule draws no extra random numbers (same segments, same |u|)."""
    assert SCH.schedule_of("projectile", "v14").upward
    assert not SCH.schedule_of("spring_oscillator", "v14").upward and not SCH.schedule_of("open_chain", "v14").upward
    import dataclasses
    free = dataclasses.replace(SCH.schedule_of("projectile", "v14"), upward=False)
    neg = 0
    for i in range(300):
        a = SCH.generate("projectile", np.random.Generator(np.random.PCG64(np.random.SeedSequence([44, i]))), version="v14")
        assert (a.u[:, 1] >= 0.).all()
        SCH.SYSTEMS_V14["projectile"] = free
        try:
            b = SCH.generate("projectile", np.random.Generator(np.random.PCG64(np.random.SeedSequence([44, i]))), version="v14")
        finally:
            SCH.SYSTEMS_V14["projectile"] = SCH._systems_v14()["projectile"]
        assert [(s.start, s.end, s.cls if hasattr(s, "cls") else None) for s in a.segments] == \
            [(s.start, s.end, s.cls if hasattr(s, "cls") else None) for s in b.segments]
        assert np.allclose(np.abs(a.u), np.abs(b.u)) and np.allclose(a.u[:, 0], b.u[:, 0])
        neg += int((b.u[:, 1] < 0).any())
    assert neg > 30


# ———————————————————— Codex V14-new review fixes (2026-12-18) ————————————————————
def test_persistent_wall_contact_switches_off_free_motion_laws():
    """Codex P2-2: a disc resting on / pressed against a wall (WALLC1 persistent contact, no impact event) is not free motion."""
    s = with_geometry(P, P.setup(3, params={"g": .3, "gamma": 0.}), x0=np.array([[128., 10.]]), v0=np.array([[0., 0.]]))
    tr = P.truth(s, np.zeros((32, 2)))
    assert P.wall_in_window(tr, 0, 8)
    app = P.applicability(tr, 0, 8)
    assert not app["parabola"] and not app["action_acceleration"] and not app["uniform_horizontal"]
    # spring: a truth whose window has persistent contact only (no impact event in it) loses the free-motion laws
    s = S.setup(3, params={"m0": 1., "k": .015, "gamma": 0.})
    s = with_geometry(S, s, peg=np.array([148., 128.]), x0=np.array([[200., 128.]]), v0=np.array([[0., 0.]]))
    u = np.zeros((32, 2)); u[:, 0] = .5
    tr = S.truth(s, u)
    assert not S.wall_in_window(tr, 0, 8) and S.applicability(tr, 0, 8)["isotropy"]
    tr = dict(tr, events=[e for e in tr["events"] if not 0 <= e[0] < 8], wall_contact_ticks=list(range(8)))
    app = S.applicability(tr, 0, 8)
    assert not app["isotropy"] and not app["force_response"] and not app["shm_period"]


def _nl():
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
    import v14_new_learnability as NL
    return NL


def test_wall_blocked_exclusion_is_judged_magnitude_by_magnitude():
    """Codex P2-1 counterexample: projectile 0.01 px from the right wall moving left, 1-tick push into the wall. Walls make
    the response non-monotonic in |u| (3.55 px at 0.5, 6.92 px at 0.4): the draw leaves the share only where the wall hides
    it (0.5), never where a push shows it (0.4)."""
    NL = _nl()
    st = P.start(P.setup(3, params={"g": .36, "gamma": .05}))[1].copy()
    st[:4] = [245.99, 100., -.89, 0.]
    far = st.copy(); far[:4] = [128., 128., 0., 0.]
    q0 = np.stack((st, far)); e = np.array([[1., 0.], [1., 0.]])
    Pd = {"tid": np.array([3., 3.]), "g": np.array([.36, .36]), "gamma": np.array([.05, .05])}
    model = NL.scene_model("projectile")
    for r, want in ((.5, False), (.4, True), (.3, True)):
        best, _ = NL.response_peak(model, LN_sub(Pd, [0]), q0[:1], e[:1], np.array([1]), np.array([r]), 1+16)
        assert (best[0] >= 3*1.21) == want, r
    hi = NL.floors_from_states("projectile", Pd, q0, e, [1.21], lengths=[1], exclude_wall_blocked=True)[1.21]
    assert hi["excluded_at_u_hi"][1] == 1 and hi["share_at_u_hi"][1] == 1. and hi["raw"][1] is not None
    lo = NL.floors_from_states("projectile", Pd, q0, e, [1.21], lengths=[1], exclude_wall_blocked=True, u_hi=.4)[1.21]
    assert lo["excluded_at_u_hi"][1] == 0 and lo["share_at_u_hi"][1] == 1.
    weak = NL.floors_from_states("projectile", Pd, q0, e, [1.21], lengths=[1], exclude_wall_blocked=True, u_hi=.01)[1.21]
    assert weak["excluded_at_u_hi"][1] == 0 and weak["share_at_u_hi"][1] == 0.  # too weak even without walls: it counts
    off = NL.floors_from_states("projectile", Pd, q0, e, [1.21], lengths=[1], exclude_wall_blocked=False)[1.21]
    assert off["share_at_u_hi"][1] == .5 and off["raw"][1] is None          # without the rule the length is dropped


def LN_sub(P_, idx):
    from po_jepa.physlaw import learnability as LN
    return LN.sub(P_, idx)


def test_chain_overlap_is_detected_and_kept_out_of_the_settle_statistic():
    """Codex P3: the batched chain has no contact handling; interpenetrating samples are counted and left out of
    t_first_peak_springs (the registered open-chain settle statistic)."""
    NL = _nl()
    from po_jepa.physlaw import learnability as LN
    d = 2*C.RADIUS
    pos = np.array([[[0., 0.], [d-1., 0.], [3*d, 0.]], [[0., 0.], [d+1., 0.], [3*d, 0.]]])
    assert NL.overlap("open_chain", pos).tolist() == [True, False]
    assert not NL.overlap("projectile", pos[:, :1]).any()
    model = NL.scene_model("open_chain")
    R = LN.trajectories(model, 60, version="v13", seed=9, schedule_system="open_chain")
    st = NL.settle(model, R, 1.21, n=120)
    ov = st["overlap"]
    assert ov["n"] == 120 and ov["n"]-ov["history"]-ov["branch"] <= ov["used"] <= ov["n"]-max(ov["history"], ov["branch"])
    assert set(st["t_first_peak_springs"]) == {"50", "75", "90"} and "t_first_peak_springs_all" in st


# ———————————————————— Codex V14-new-fix1 re-review (2026-12-18) ————————————————————
def test_penetration_inside_a_tick_is_flagged():
    """Codex fix1 P2-1: discs separated at both ends of a tick but interpenetrating inside it (open chain, disc 0 sweeping
    past disc 2) are flagged by the substep check in the stepper, response_peak and history_overlap."""
    NL = _nl()
    from po_jepa.physlaw import learnability as LN
    st = C.start(C.setup(3))[1].copy()
    st[:12] = [100., 100., 154., 100., 97.5, 117.99, -5., 0., 0., 0., 0., 0.]
    Pd = {"tid": np.array([3.]), "m0": np.array([2.]), "m1": np.array([2.]), "m2": np.array([2.]),
          "k": np.array([.13707783890401884]), "gamma": np.array([.1]), "l0": np.array([54.]), "l1": np.array([54.])}
    model = NL.scene_model("open_chain")
    q1 = model.step(st[None], np.array([[.48, 0.]]), Pd)
    assert not NL.overlap("open_chain", model.positions(st[None]))[0] and not NL.overlap("open_chain", model.positions(q1))[0]
    assert model.step.last_overlap[0]                                     # inside the tick
    _, ov = NL.response_peak(model, Pd, st[None], np.array([[1., 0.]]), np.array([2]), np.array([.48]), 2+16, name="open_chain")
    assert ov[0]
    U = np.zeros((1, 32, 2)); U[0, :2] = [.48, 0.]
    R = {"X": LN.rollout(model, st[None], U, Pd), "U": U, "P": Pd}
    h = NL.history_overlap("open_chain", model, R)
    assert not h[0, 0] and h[0, 1] and h[0, -1]                           # from tick 1 on, the history is tainted


def _visible_by_rule(NL, Pd, q0, e, L, r, line):
    """Independent per-sample verdict at magnitude r: visible, wall-hidden (left out) or invisible (counts as a failure)."""
    w, f = NL.scene_model("projectile"), NL.scene_model("projectile", walls=False)
    n = len(q0); Ls = np.full(n, L); rr = np.full(n, r)
    bw, _ = NL.response_peak(w, Pd, q0, e, Ls, rr, L+16)
    bf, _ = NL.response_peak(f, Pd, q0, e, Ls, rr, L+16)
    pos = q0[:, :2]
    near = ((pos < 10.+NL.WALL_NEAR) | (pos > 256.-10.-NL.WALL_NEAR)).any(-1)
    return np.where(bw >= line, "visible", np.where(near & (bf >= line), "wall", "invisible"))


def test_wall_exclusion_is_redone_at_every_magnitude_of_one_search():
    """Codex fix1 P2-3a: one search, two samples with different coefficients (near-wall gamma .05, far gamma 0). The floor
    must equal an independent scan of the per-magnitude rule: at the returned floor no sample is invisible, one step
    below some sample is; a search that froze the u = 0.5 exclusion would drop the near-wall sample for good and return a
    lower floor (0.08 instead of 0.11)."""
    NL = _nl()
    st = P.start(P.setup(3, params={"g": .36, "gamma": .05}))[1].copy()
    st[:4] = [245.99, 100., -.89, 0.]
    far = st.copy(); far[:4] = [128., 128., 0., 0.]
    q0 = np.stack((st, far)); e = np.array([[1., 0.], [1., 0.]])
    Pd = {"tid": np.array([3., 3.]), "g": np.array([.36, .36]), "gamma": np.array([.05, 0.])}
    line = 3*1.21
    grid = np.round(np.arange(1, 51)/100, 2)
    ok = np.array([not (_visible_by_rule(NL, Pd, q0, e, 1, r, line) == "invisible").any() for r in grid])
    expect = next(float(grid[j]) for j in range(len(grid)) if ok[j:].all())
    got = NL.floors_from_states("projectile", Pd, q0, e, [1.21], lengths=[1], exclude_wall_blocked=True)[1.21]["raw"][1]
    assert got == expect
    v = _visible_by_rule(NL, Pd, q0, e, 1, got, line)
    assert not (v == "invisible").any() and (_visible_by_rule(NL, Pd, q0, e, 1, round(got-.01, 2), line) == "invisible").any()


def test_settle_percentiles_use_only_clean_samples():
    """Codex fix1 P2-3b: settle_stats takes its percentiles over clean samples only (numerical check against an
    independent computation; the overlapping samples are given absurd values)."""
    NL = _nl()
    n, T, horizon, line = 40, 64, 48, 3.63
    L = np.full(n, 2)
    hit = np.arange(n) % 10 + 1                                           # clean: reaches the line hit ticks after the push end
    clean = np.ones(n, bool); clean[::4] = False
    hit[~clean] = 45                                                      # interpenetrating samples: late hits
    D = np.zeros((n, T)); DS = np.zeros((n, T))
    for m in range(n):
        D[m, L[m]-1+hit[m]:] = 10.
        DS[m, :L[m]-1+hit[m]+1] = np.arange(L[m]-1+hit[m]+1); DS[m, L[m]-1+hit[m]+1:] = 0.   # first peak = hit ticks after
    out = NL.settle_stats(D, DS, L, clean, horizon, line)
    for key in ("t_line", "t_first_peak_springs"):
        for q in (50, 75, 90):
            assert out[key][str(q)] == float(np.percentile(hit[clean], q)), (key, q)
    assert out["t_first_peak_springs_all"]["90"] == float(np.percentile(hit, 90)) != out["t_first_peak_springs"]["90"]


def test_calibration_records_and_uses_its_source_schedule():
    """Codex fix1 P2-2: calibrate100 takes the schedule its start states come from (source_row) and the reference JSON
    records it (with the commit and the draw parameters), so the recorded floors can be reproduced from the file alone."""
    import dataclasses
    import json
    import pathlib
    NL = _nl()
    reg = SCH.SYSTEMS_V14["projectile"]
    assert NL.row_from_json(NL.row_to_json(reg)) == reg
    a = NL.calibrate100("projectile", [1.21], n=30, exclude_unreachable=True)[1.21]["raw"]
    assert NL.calibrate100("projectile", [1.21], n=30, exclude_unreachable=True, source_row=reg)[1.21]["raw"] == a
    other = dataclasses.replace(reg, upward=False)
    assert NL.calibrate100("projectile", [1.21], n=30, exclude_unreachable=True, source_row=other)[1.21]["raw"] != a
    assert SCH.SYSTEMS_V14["projectile"] is reg                                      # restored
    cal = json.loads((pathlib.Path(__file__).resolve().parents[1]/"reference/physlaw/v14_new_calibration.json").read_text())
    for name in core.V14_NEW:
        c = cal[name]["calibration_inputs"]
        assert c["n"] == 500 and c["seed"] == 77 and c["source_commit"]
        assert isinstance(NL.row_from_json(c["source_row"]), SCH.SystemSchedule)


# ———————————————————— Codex V14-new-fix2 re-review (2026-12-18) ————————————————————
def test_graze_between_substep_ends_is_flagged():
    """Codex fix2 P2-1: disc 2 at y = 118.01639...: every substep end keeps a gap of +8.5e-5 px but the discs graze in
    between (-8.5e-5 px on a 256-substep grid; the repository integrator records contact_start (0, 2)). The heuristic
    in-substep check flags it; a clearly separated variant (y = 119) is not flagged."""
    NL = _nl()
    from po_jepa.physlaw import learnability as LN
    Pd = {"tid": np.array([3.]), "m0": np.array([2.]), "m1": np.array([2.]), "m2": np.array([2.]),
          "k": np.array([.13707783890401884]), "gamma": np.array([.1]), "l0": np.array([54.]), "l1": np.array([54.])}

    def state(y2):
        st = C.start(C.setup(3))[1].copy()
        st[:12] = [100., 100., 154., 100., 97.5, y2, -5., 0., 0., 0., 0., 0.]
        return st
    model = NL.scene_model("open_chain")
    for y2, want in ((118.01639225328398, True), (119., False)):
        st = state(y2)
        _, ov = NL.response_peak(model, Pd, st[None], np.array([[1., 0.]]), np.array([2]), np.array([.48]), 2+16, name="open_chain")
        assert ov[0] == want, y2
        U = np.zeros((1, 32, 2)); U[0, :2] = [.48, 0.]
        R = {"X": LN.rollout(model, st[None], U, Pd), "U": U, "P": Pd}
        assert NL.history_overlap("open_chain", model, R)[0, -1] == want, y2
    # the graze is real: substep ends stay apart while a fine grid of the same law crosses
    acc = NL.ACC["open_chain"](C); u = np.array([[.48, 0.]])
    st = state(118.01639225328398)
    x = st[:6].reshape(1, 3, 2); v = st[6:12].reshape(1, 3, 2)
    ends, fine = [], []
    for sub in range(NL.SUB):
        xf, vf = x, v
        for _ in range(16):
            xf, vf = NL._rk4_walls(xf, vf, lambda a, b: acc(a, b, u, Pd), 1./NL.SUB/16, C.RADIUS)
            fine.append(np.linalg.norm(xf[0, 0]-xf[0, 2])-2*C.RADIUS)
        x, v = NL._rk4_walls(x, v, lambda a, b: acc(a, b, u, Pd), 1./NL.SUB, C.RADIUS)
        ends.append(np.linalg.norm(x[0, 0]-x[0, 2])-2*C.RADIUS)
    assert min(ends) > 0. > min(fine)


def test_curvature_allowance_catches_a_path_that_bows_past_its_chord():
    """Codex fix2 P2-1, the allowance term of _may_touch: relative path p(t) = d0 + w t + A t^2/2 (constant relative
    acceleration A pointing away from the other disc, so the path bulges toward it: p - chord = A t (t - h) / 2). Both
    ends and the whole chord stay 2 r + delta apart, but the path comes A h^2/8 > delta closer than the chord at mid-substep, so the discs touch; a chord-only test misses it. A pair whose chord
    clears 2 r by more than the allowance is not flagged."""
    NL = _nl()
    r, h, A = 9., 1./NL.SUB, 40.
    sag = A*h*h/8

    def case(delta):
        d0, d1 = np.array([-3., 2*r+delta]), np.array([3., 2*r+delta])
        w = (d1-d0)/h-np.array([0., A*h/2])
        x0 = np.zeros((1, 2, 2)); x0[0, 0] = d0
        x1 = np.zeros((1, 2, 2)); x1[0, 0] = d1
        v0 = np.zeros((1, 2, 2)); v0[0, 0] = w
        v1 = np.zeros((1, 2, 2)); v1[0, 0] = w+np.array([0., A*h])
        a = np.zeros((1, 2, 2)); a[0, 0] = [0., A]
        ts = np.linspace(0., h, 1001)
        path = d0[None]+ts[:, None]*w[None]+.5*A*ts[:, None]**2*np.array([0., 1.])[None]
        true_min = np.linalg.norm(path, axis=1).min()
        return NL._may_touch(x0, v0, a, x1, v1, a, h, r, np.zeros(1, bool))[0], true_min
    flagged, true_min = case(.5*sag)
    assert true_min < 2*r and flagged
    flagged, true_min = case(3*sag)
    assert true_min > 2*r and not flagged
    # a wall reflection inside the substep breaks the smooth path: the pair went in and came back out, so both ends and
    # the (degenerate) chord sit 1 px clear, yet with 4 px of relative travel the discs can have met; only the reflection
    # rule flags it
    x = np.zeros((1, 2, 2)); x[0, 0] = [0., 2*r+1.]
    v0 = np.zeros((1, 2, 2)); v0[0, 0] = [0., -4./h]
    v1 = -v0; a0 = np.zeros((1, 2, 2))
    assert NL._may_touch(x, v0, a0, x, v1, a0, h, r, np.array([True]))[0]
    assert not NL._may_touch(x, v0, a0, x, v1, a0, h, r, np.array([False]))[0]


def _chain_state(pos, vel):
    st = C.start(C.setup(3))[1].copy()
    st[:12] = list(np.ravel(pos))+list(np.ravel(vel))
    return st


def _chain_params(m, k, l0, l1):
    return {"tid": np.array([3.]), "m0": np.array([m[0]]), "m1": np.array([m[1]]), "m2": np.array([m[2]]),
            "k": np.array([k]), "gamma": np.array([0.]), "l0": np.array([l0]), "l1": np.array([l1])}


def test_wall_reflection_reaches_the_overlap_flag_end_to_end():
    """Codex fix3 P2: the reflection flag set by _rk4_walls must reach _may_touch through the real stepper. Codex's
    three-disc case: disc 0 sits 0.1 px off the left wall moving into it while disc 2 is 3e-5 px clear; within the first
    substep disc 0 grazes disc 2 (fine-grid minimum -4.0e-5 px; the repository event integrator records contact_start
    (0, 2) in tick 0), then bounces off the wall, so both substep ends stay apart. Only the reflection rule sees it."""
    NL = _nl()
    st = _chain_state([[9.1, 100.], [64., 109.], [9.05, 117.99996]], [[-3.2, 0.], [0., 0.], [0., 0.]])
    P = _chain_params((2., 2., 2.), .03426945972600471, 55.632814057892126, 55.68214956340677)
    model = NL.scene_model("open_chain")
    model.step(st[None], np.zeros((1, 2)), P)
    assert model.step.last_overlap[0]
    # the fixture really is a graze hidden by a reflection: first-substep ends apart, a fine grid of that substep crosses
    acc = NL.ACC["open_chain"](C); u = np.zeros((1, 2)); h = 1./NL.SUB
    x = st[:6].reshape(1, 3, 2); v = st[6:12].reshape(1, 3, 2)
    b = np.zeros(1, bool)
    x1, _ = NL._rk4_walls(x, v, lambda a_, b_: acc(a_, b_, u, P), h, C.RADIUS, True, b)
    assert b[0] and np.linalg.norm(x1[0, 0]-x1[0, 2]) > 2*C.RADIUS
    xf, vf, fine = x, v, []
    for _ in range(256):
        xf, vf = NL._rk4_walls(xf, vf, lambda a_, b_: acc(a_, b_, u, P), h/256, C.RADIUS)
        fine.append(np.linalg.norm(xf[0, 0]-xf[0, 2])-2*C.RADIUS)
    assert min(fine) < 0.


def test_heuristic_allowance_misses_a_substep_but_the_tick_is_still_flagged():
    """Codex fix3 P3, kept as a documented boundary case: A = 2 x end-max relative acceleration is a heuristic, not a
    guaranteed bound. Here the 0-2 relative acceleration is zero at both ends of the first substep (chord gap +1e-8 px)
    while a 256-step grid of that substep dips to -1.3e-7 px, so _may_touch misses that substep. The penetration deepens
    later in the same tick, so the tick (and every statistic built on step.last_overlap) is still flagged."""
    NL = _nl()
    st = _chain_state([[100., 100.], [180., 100.], [118.00000001, 100.]],
                      [[.03125976448071765, 0.], [-.07813476382735793, 0.], [.031252440793326355, 0.]])
    P = _chain_params((.5, 1., 2.), .13707783890401884, 83.64756261112416, 76.59025043449664)
    acc = NL.ACC["open_chain"](C); u = np.zeros((1, 2)); h = 1./NL.SUB
    f = lambda a_, b_: acc(a_, b_, u, P)                 # noqa: E731
    x = st[:6].reshape(1, 3, 2); v = st[6:12].reshape(1, 3, 2)
    b = np.zeros(1, bool)
    x1, v1 = NL._rk4_walls(x, v, f, h, C.RADIUS, True, b)
    assert not NL._may_touch(x, v, f(x, v), x1, v1, f(x1, v1), h, C.RADIUS, b)[0]
    model = NL.scene_model("open_chain")
    model.step(st[None], u, P)
    assert model.step.last_overlap[0]


def _fake_chain(kind_peak):
    """A stand-in open-chain SceneModel for the caller-level settle test. State: 6 position entries (three discs far apart on
    a line), 6 velocity entries, then [kind, ticks pushed so far]. A push moves disc 0 along x by g(c) = c for c <= p, then
    2 p - c (c = ticks since the first pushed tick), so the spring-length difference first peaks p ticks after the push
    starts. kind 1: its recorded ticks 0-7 carry a marker (-1 in the counter) on which the step reports an overlap, so only
    the replay of the history sees it (settle starts at tick 8 or later: history-only contamination); kind 2: the step
    reports an overlap only when pushed (branch-only contamination); kind 0: clean."""
    from po_jepa.physlaw import learnability as LN
    base = np.array([20., 128., 120., 128., 220., 128.])

    def step(q, u, P):
        q = np.array(q, dtype=np.float64)
        pushed = np.abs(u).sum(-1) > 0
        q[:, 13] += np.where((q[:, 13] >= 0) & (pushed | (q[:, 13] > 0)), 1., 0.)
        p = np.array([kind_peak[int(k)] for k in q[:, 12]])
        c = q[:, 13]
        q[:, :6] = base
        q[:, 0] += np.maximum(np.where(c <= p, c, 2*p-c), 0.)
        kind = q[:, 12]
        step.last_overlap = (c == -1) | ((kind == 2) & pushed)
        return q
    step.last_overlap = None
    pos = lambda q: np.asarray(q)[..., :6].reshape(np.asarray(q).shape[:-1]+(3, 2))    # noqa: E731
    return LN.SceneModel("open_chain", step, pos, None, None, {})


def test_settle_caller_drops_history_and_branch_contamination():
    """Codex fix2 P2-2: settle itself (not only settle_stats) must leave out samples whose replayed history or whose
    branches are contaminated. Three trajectory kinds with different first-peak times (clean 3, history-only 20,
    branch-only 30); the registered statistic must equal the percentiles over the clean kind alone, with the sample
    draws replayed independently here."""
    NL = _nl()
    from po_jepa.physlaw import learnability as LN
    peaks = {0: 3, 1: 20, 2: 30}
    model = _fake_chain(peaks)
    N, H = 9, 64
    X = np.zeros((N, H+1, 14)); X[..., :6] = [20., 128., 120., 128., 220., 128.]
    X[:, :, 12] = (np.arange(N) % 3)[:, None]
    X[1::3, :8, 13] = -1.
    R = {"X": X, "U": np.zeros((N, H, 2)), "P": {"tid": np.arange(N, dtype=float)}}
    n, lengths = 300, (1, 2, 4)
    st = NL.settle(model, R, 1.21, lengths=lengths, n=n)
    g = LN.rng(78, 1)
    i = g.integers(0, N, n); g.integers(8, 41, n); g.uniform(0, 2*math.pi, n); L = np.array(lengths)[g.integers(0, len(lengths), n)]
    kind = i % 3
    first = np.array([max(peaks[k]-l, 0) for k, l in zip(kind, L)], float)  # first local maximum after the push end
    clean = kind == 0
    assert st["overlap"]["history"] == int((kind == 1).sum()) and st["overlap"]["branch"] == int((kind == 2).sum())
    assert st["overlap"]["used"] == int(clean.sum())
    for q in (50, 75, 90):
        assert st["t_first_peak_springs"][str(q)] == float(np.percentile(first[clean], q))
    assert st["t_first_peak_springs_all"]["90"] != st["t_first_peak_springs"]["90"]

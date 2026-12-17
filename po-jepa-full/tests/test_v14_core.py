"""V14-core: data spec v1.4 shared core (physlaw.schedule v1.4 amplitude rule, physlaw.learnability checks)."""
import hashlib
import math

import numpy as np
import pytest

from po_jepa.physlaw import learnability as LN, schedule as S


def _g(*e):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(e))))


# v1.3 schedules must stay bit-identical (registered random sequences; hashes taken at f07149d, before V14-core)
V13_GOLDEN = {"double_well": "201c8c4158056acb", "pendulum": "4158b3b3cea74696", "oscillator_net": "92b5790a5901c748",
              "forced_bodies": "6bee6a7cbc4a8361", "unequal_collisions": "ce28234363d0a809", "van_der_pol": "db4c44bd0b68e147"}


@pytest.mark.parametrize("system", sorted(V13_GOLDEN))
def test_v13_sequences_unchanged(system):
    h = hashlib.sha256()
    for i in range(300):
        sc = S.generate(system, _g(41, i)); h.update(np.ascontiguousarray(sc.u).tobytes()); h.update(sc.cls.encode())
    assert h.hexdigest()[:16] == V13_GOLDEN[system]
    assert S.record(S.generate(system, _g(41, 0)))["version"] == "v13"


FLOORS = {L: (.3 if L <= 2 else .2) for L in range(1, 17)}
FLOORS.pop(3)                                   # a dropped length
ROW = S.SystemSchedule((.3, .1, .2, .1, 0., .3), ("range", (2, 6)), (2, 6), (8, 16), settle=(4, 8), gap=(3, 5),
                       amp=S.AmplitudeRule({**FLOORS, **{L: .25 for L in range(8, 17)}}))
ROW_GRID = S.SystemSchedule((.3, .1, .2, .1, 0., .3), ("range", (2, 6)), (2, 6), (8, 16), settle=(4, 8), gap=(3, 5),
                            threshold_grid=True, amp=S.AmplitudeRule({L: .27 for L in range(1, 17)}))


@pytest.fixture
def rows(monkeypatch):
    monkeypatch.setitem(S.SYSTEMS_V14, "toy", ROW)
    monkeypatch.setitem(S.SYSTEMS_V14, "toy_grid", ROW_GRID)


def _nonzero(sc):
    return [s for s in sc.segments if any(s.value)]


def test_v14_floors_lengths_and_tiers(rows):
    tiers, n = [], 0
    for i in range(3000):
        sc = S.generate("toy", _g(5, i), version="v14")
        assert sc.meta == {"version": "v14"} and S.record(sc)["version"] == "v14"
        assert sc.u.shape == (64, 2) and np.abs(sc.u).max() <= .5+1e-12
        for s in _nonzero(sc):
            L = s.natural_end-s.start
            assert L != 3, "dropped length drawn"
            r = math.hypot(*s.value)
            assert r >= ROW.amp.floor(L)-1e-12 and r <= math.sqrt(.5)+1e-12
            assert s.tier in (0, 2)
            tiers.append(s.tier); n += 1
    share = np.mean(np.array(tiers) == 2)
    assert abs(share-.1) < .02 and n > 5000                          # corner tier kept at 10 % (v1.3)


def test_v14_grid_magnitudes(rows):
    allowed = {round(k*S.V14_GRID_STEP, 9) for k in range(1, 11)} | {round(v, 9) for v in S.TIER_GRIDS[2]}
    seen = set()
    for i in range(1500):
        for s in _nonzero(S.generate("toy_grid", _g(6, i), version="v14")):
            r = round(math.hypot(*s.value), 9)
            assert r in allowed and r >= .27
            seen.add(r)
    assert .3 in seen and .25 not in seen


def test_v14_explore_rests_after_every_push(rows):
    for i in range(500):
        sc = S.generate("toy", _g(7, i), cls="E", version="v14")
        segs = sc.segments
        for a, b in zip(segs, segs[1:]):
            assert (a.phase == "explore_push") != (b.phase == "explore_push")
        for k, s in enumerate(segs):
            if s.phase == "settle" and k > 0 and s.natural_end <= 64:
                assert 4 <= s.natural_end-s.start <= 8
            if s.phase == "explore_push":
                assert any(s.value)


def test_v14_pulse_and_push_lengths(rows):
    for i in range(500):
        b = S.generate("toy", _g(8, i), cls="B", version="v14")
        for s in b.segments:
            if s.phase == "pulse":
                assert s.natural_end-s.start in (1, 2, 4)
        a = S.generate("toy", _g(8, i), cls="A", version="v14")
        for s in a.segments:
            if s.phase == "push":
                assert s.natural_end-s.start in (2, 4, 5, 6)


def test_v14_errors(rows):
    with pytest.raises(ValueError):
        S.SystemSchedule((.3, .1, .2, .1, 0., .3), ("range", (2, 6)), (2, 6), (8, 16), amp=S.AmplitudeRule({1: .2}))
    with pytest.raises(ValueError):                                     # every A push length dropped
        S.SystemSchedule((.3, .1, .2, .1, 0., .3), ("choice", (8,)), (2, 6), (8, 16), settle=(4, 8),
                         amp=S.AmplitudeRule({L: .2 for L in range(1, 8)} | {L: .2 for L in range(9, 17)}))
    with pytest.raises(ValueError):
        S.AmplitudeRule({1: .6})
    with pytest.raises(KeyError):
        S.schedule_of("no_such_system", "v14")
    with pytest.raises(ValueError):
        S.schedule_of("double_well", "v99")


# ———————————————— learnability on an exactly solvable model ————————————————
# isotropic first-order system dq/dt = -k q + b u (one tick = 0.25 s, exact discretisation), 10 px per unit
K_, B_, PX = 2., 3., 10.
A_ = math.exp(-K_*.25)


def _step(q, u, P):
    return A_*q+(1-A_)*(P["b"][:, None]/K_)*u


TOY = LN.SceneModel("toy", _step, lambda q: PX*q[..., None, :], lambda g, corner=None: LN.draw_box(
    {"b": (1., B_, False)}, (), g, corner), lambda g, p: g.uniform(-1, 1, 2), {"b": "lo"})


def _push_peak(r, L, b):
    return PX*r*(b/K_)*(1-A_**L)          # response peaks at the push end


def test_calibrated_floor_matches_closed_form(rows):
    sigma = .3
    res = LN.calibrate_u_min(TOY, [1, 2, 8], sigma, n=200, version="v14", schedule_system="toy", target=.9)
    for L in (1, 2, 8):
        # weakest corner: b in the lowest 10 % of [1, 3] -> worst b about 1.0, the 90 % quantile at b <= 1.2
        r_lo = 3*sigma/_push_peak(1., L, 1.2)
        r_hi = 3*sigma/_push_peak(1., L, 1.0)
        if r_lo > .5:
            assert res[L] is None
        else:
            assert res[L] is not None and r_lo-.011 <= res[L] <= r_hi+.011, (L, res[L], r_lo, r_hi)


def test_calibrated_floor_exact_on_fixed_coefficient(rows):
    fixed = LN.SceneModel("toy", _step, TOY.positions, lambda g, corner=None: {"b": 2.}, TOY.initial, {})
    sigma = .3
    res = LN.calibrate_u_min(fixed, [1, 2, 8], sigma, n=100, version="v14", schedule_system="toy", corner=None)
    for L in (1, 2, 8):
        r_star = 3*sigma/_push_peak(1., L, 2.)
        assert r_star-1e-9 <= res[L] <= r_star+.011, (L, res[L], r_star)


def test_segment_effects_superposition(rows):
    R = LN.trajectories(TOY, 60, schedule_system="toy", seed=3)
    rows_ = LN.segments_of(R["sched"], R["U"])
    eff = LN.segment_effects(TOY, R["P"], R["X"], R["U"], rows_)
    for j, (i, a, b, nat, ph, c) in enumerate(rows_):
        v = np.array(R["sched"][i].segment_at(a).value)
        expect = PX*np.linalg.norm(v)*(R["P"]["b"][i]/K_)*(1-A_**(b-a))      # linear: own response only, peak at its end
        assert eff["peak"][j] == pytest.approx(expect, rel=1e-9)
        assert eff["full"][j] == (b+16 <= 64 and nat == b)
    chk = LN.segment_check(eff, 1.)
    assert 0 <= chk["pass_full"] <= 1 and chk["n_full"]+chk["n_cut"] == len(rows_)


def test_exam_windows_definitions(rows):
    R = LN.trajectories(TOY, 40, schedule_system="toy", seed=4)
    bank = LN.action_bank("toy", n=50, version="v14")
    out = LN.exam_windows(TOY, R, bank, sigma=.5)
    m = [np.linalg.norm(PX*(R["X"][i, s+8]-R["X"][i, s])) for i in range(40) for s in S.STARTS]
    assert out["QA1/H8"]["pass"] == pytest.approx(np.mean(np.array(m) >= 5.))
    # donor rule: the first sequence of the fixed order whose mean per-tick action difference is >= 0.40 (prereg 12.2 since
    # 2026-12-17 13:29 UTC; 0.10 before)
    assert LN.DONOR_MIN == .40
    for i in range(10):
        for s in (32, 44):
            k = LN.donor(R["U"][i], bank, i, s, 8)
            order = LN.rng(20261217, i, s, 8).permutation(len(bank))
            d = np.linalg.norm(bank[order, s:s+8]-R["U"][i, s:s+8], axis=-1).mean(1)
            first = np.flatnonzero(d >= .4)
            assert (k is None) == (first.size == 0)
            if k is not None:
                assert k == order[first[0]]


def test_eligibility_rule():
    u = np.zeros((64, 2)); u[24:32, 0] = .15                            # 8 ticks, sum 1.2 -> eligible
    assert LN.eligible(u, 32)
    u[24, 0] = 0.                                                       # 7 ticks
    assert not LN.eligible(u, 32)
    u = np.zeros((64, 2)); u[10:30, 0] = .05                            # 20 ticks, sum 1.0
    assert not LN.eligible(u, 32)


def test_body_norms():
    d = np.array([[[3., 4.], [0., 0.]]])
    assert LN.body_norm(d, "max")[0] == 5. and LN.body_norm(d, "stack")[0] == 5.
    assert LN.body_norm(d, "rms")[0] == pytest.approx(5./math.sqrt(2))


def test_settle_times_closed_form(rows):
    R = LN.trajectories(TOY, 50, schedule_system="toy", seed=5)
    out = LN.settle_times(TOY, R, sigma=.5, lengths=(4,), magnitude=.4, n=200)
    assert out["t_peak"]["50"] == 0.
    peaks = [_push_peak(.4, 4, b) for b in (1., B_)]
    lo, hi = [math.ceil(math.log(p/.5)/(K_*.25)) for p in peaks]
    assert lo-1 <= out["t_settle"]["50"] <= hi+1


def test_corner_draws_stay_in_edge_and_respect_combos():
    ranges = {"a": (1., 10., True), "b": (0., 1., False)}
    for i in range(300):
        p = LN.draw_box(ranges, ((("a", "hi"), ("b", "lo")),), _g(9, i), {"a": "hi"})
        assert p["a"] >= math.exp(math.log(10)*.9)-1e-9 and p["b"] >= .25
    with pytest.raises(ValueError):
        LN.draw_box(ranges, ((("a", "hi"), ("b", "lo")),), _g(9, 0), {"a": "hi", "b": "lo"})


def test_step_displacement_cap():
    R = {"X": np.cumsum(np.ones((2, 10, 2)), 1)}
    out = LN.step_displacement(TOY, R, cap_px=10.)
    assert out["max"] == pytest.approx(PX*math.sqrt(2)) and out["share_over_cap"] == 1. and out["verdict"] is False
    assert "verdict" not in LN.step_displacement(TOY, R)

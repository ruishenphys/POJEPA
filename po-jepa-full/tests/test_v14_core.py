"""V14-core: data spec v1.4 shared core (physlaw.schedule v1.4 amplitude rule, physlaw.learnability checks)."""
import hashlib
import math

import numpy as np
import pytest

from po_jepa.physlaw import learnability as LN, schedule as S


def _g(*e):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(e))))


# v1.3 schedules must stay unchanged (registered random sequences). Hashes of the actions rounded to 1e-9 (raw float bytes
# differ across machines in the last bit of libm cos/sin: Codex V14-core P2), taken at f07149d, before V14-core. On a machine
# where these constants do not match, compare `python tools/v13_schedule_hash.py` at f07149d and at this head instead.
V13_GOLDEN = {"double_well": "3a6491dcbb63bd9e", "pendulum": "42ff5dc56473c2a1", "oscillator_net": "3ce7ecdd98e289aa",
              "forced_bodies": "9a87afae8d97c29f", "unequal_collisions": "c508f9aaee388779", "van_der_pol": "bfd2ec4629f83c54"}


def v13_hash(system: str, n: int = 300) -> str:
    h = hashlib.sha256()
    for i in range(n):
        sc = S.generate(system, _g(41, i))
        h.update(np.ascontiguousarray(np.round(sc.u, 9)+0.).tobytes()); h.update(sc.cls.encode())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("system", sorted(V13_GOLDEN))
def test_v13_sequences_unchanged(system):
    assert v13_hash(system) == V13_GOLDEN[system]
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
            L = s.end-s.start                       # the length inside the trajectory (a push cut at the horizon: Codex P1)
            assert L != 3, "dropped length drawn"
            r = math.hypot(*s.value)
            assert r >= ROW.amp.floor(L)-1e-12 and r <= math.sqrt(.5)+1e-12
            assert s.tier in (0, 2)
            tiers.append(s.tier); n += 1
    share = np.mean(np.array(tiers) == 2)
    assert abs(share-.1) < .02 and n > 5000                          # corner tier kept at 10 % (v1.3)


@pytest.mark.parametrize("system", sorted(S.SYSTEMS_V14))
def test_v14_registered_rows_cut_pushes_obey_floor(system):
    # Codex V14-core P1 reproductions (pendulum: a 1-tick tail although L=1 is dropped; double_well: 1 tick at 0.25 < 0.29)
    rule, cut = S.SYSTEMS_V14[system].amp, 0
    for i in range(3000):
        sc = S.generate(system, _g(41, i), version="v14")
        if sc.cls == "D":                       # M1 drive ticks: one action, checked in test_v14_m1 (drive floors)
            continue
        for s in sc.segments:
            if any(s.value):
                assert s.end-s.start in rule.lengths and math.hypot(*s.value) >= rule.floor(s.end-s.start)-1e-12
            if s.end < s.natural_end:
                cut += 1
                if not any(s.value):
                    assert s.tier is None and s.phase in ("release", "gap", "settle")
    assert cut > 500


def test_v14_cut_push_rule(rows):
    # dropped tail length -> zero phase; allowed tail length with |u| below its floor -> raised to it, direction kept
    u, tier, name = S._fit_tail(np.array([.2, 0.]), 0, "pulse", 3, ROW)
    assert not u.any() and tier is None and name == "gap"
    u, tier, name = S._fit_tail(np.array([0., .2]), 0, "push", 1, ROW)
    assert u == pytest.approx([0., .3]) and tier == 0 and name == "push"
    u, tier, name = S._fit_tail(np.array([.4, 0.]), 0, "push", 1, ROW)
    assert u == pytest.approx([.4, 0.])
    u, _, _ = S._fit_tail(np.array([.2, 0.]), 0, "push", 2, ROW_GRID)
    assert u == pytest.approx([.3, 0.])                                # smallest grid value >= 0.27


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
            if b.end < b.natural_end and not any(b.value) and a.phase == "settle":   # push cut at the horizon to a dropped
                assert b.phase == "settle" and b.tier is None                         # length: zero tail after the rest
                continue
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
    # hard rule (Jerry 14:18 UTC): every draw reaches 3 sigma on the end-point corner (b = 1 exactly), then x 1.2
    assert LN.CAL_TARGET == 1. and LN.CAL_MARGIN == 1.2 and LN.CORNER_EDGE == 0.
    sigma = .3
    res = LN.calibrate_u_min(TOY, [1, 2, 8], sigma, n=200, version="v14", schedule_system="toy")
    for L in (1, 2, 8):
        r_star = 3*sigma/_push_peak(1., L, 1.)
        assert r_star-1e-9 <= res["_raw"][L] <= r_star+.011, (L, res["_raw"][L], r_star)
        f = math.ceil(res["_raw"][L]*1.2*100-1e-9)/100
        assert res[L] == (None if f > .5 else pytest.approx(f)), (L, res[L], f)
    assert res[1] is None and res[8] is not None                       # 1 tick: 0.40 x 1.2 > 0.5 -> dropped
    # training box (b in [1, 3]): 100 % means the weakest draw of the sample sets the floor (95 % would sit lower)
    box = LN.calibrate_u_min(TOY, [8], sigma, n=200, version="v14", schedule_system="toy", corner=None, seed=5)
    b_min = LN.trajectories(TOY, 200, version="v14", corner=None, seed=5, schedule_system="toy")["P"]["b"].min()
    r_star = 3*sigma/_push_peak(1., 8, b_min)
    assert r_star-1e-9 <= box["_raw"][8] <= r_star+.011, (box["_raw"][8], r_star)


def test_calibration_flags_nonmonotone_response(rows):
    # Codex V14-core P2: a response that rises, collapses on (0.3, 0.4) and rises again; the bisection alone lands near 0.1
    def step(q, u, P):
        r = np.linalg.norm(u, axis=-1, keepdims=True)
        dead = (r > .3) & (r < .4)
        return A_*q+(1-A_)*np.where(dead, 0., u)
    bumpy = LN.SceneModel("toy", step, TOY.positions, lambda g, corner=None: {"b": 1.}, TOY.initial, {})
    sigma = PX*(1-A_)*.1/3                                     # one tick at 0.1 is exactly on the line
    res = LN.calibrate_u_min(bumpy, [1], sigma, n=50, version="v14", schedule_system="toy", corner=None, checks=8)
    assert res["_nonmonotone"][1] and all(.3 < r < .4 for r in res["_nonmonotone"][1])
    assert .4 <= res[1] <= .5
    # Codex V14-core 4c9d71b P2: a second dead zone (0.405, 0.415) catches the rounded floor 0.41; the returned floor itself
    # must pass (here it steps up to 0.42), with margin 1 so the dead zones are hit as constructed
    def step2(q, u, P):
        r = np.linalg.norm(u, axis=-1, keepdims=True)
        dead = ((r > .3) & (r < .4)) | ((r > .405) & (r < .415))
        return A_*q+(1-A_)*np.where(dead, 0., u)
    two = LN.SceneModel("toy", step2, TOY.positions, lambda g, corner=None: {"b": 1.}, TOY.initial, {})
    res2 = LN.calibrate_u_min(two, [1], sigma, n=50, version="v14", schedule_system="toy", corner=None, margin=1.)
    r = res2[1]
    assert r is not None and not (.3 < r < .4 or .405 < r < .415) and res2["_stepped_up"] == {1: 1} and r == pytest.approx(.42)
    peak = PX*(1-A_)*r
    assert peak >= 3*sigma
    plain = LN.calibrate_u_min(TOY, [1], .3, n=50, version="v14", schedule_system="toy", corner=None)
    assert plain["_nonmonotone"] == {} and plain["_stepped_up"] == {}


def test_calibrated_floor_exact_on_fixed_coefficient(rows):
    fixed = LN.SceneModel("toy", _step, TOY.positions, lambda g, corner=None: {"b": 2.}, TOY.initial, {})
    sigma = .3
    res = LN.calibrate_u_min(fixed, [1, 2, 8], sigma, n=100, version="v14", schedule_system="toy", corner=None, margin=1.,
                             target=.95)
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


def test_segment_check_exact_length_not_hidden_by_bin():
    # Codex V14-core P2: 30 segments of L=3 all fail, 300 of L=4 pass; the 3-4 bin alone passes at 0.909
    L = np.array([3]*30+[4]*300)
    eff = {"peak": np.where(L == 3, 0., 10.), "full": np.ones(len(L), bool), "L": L, "cls": np.array(["B"]*len(L))}
    chk = LN.segment_check(eff, 1.)
    assert chk["by_class_length_bin"]["B/3-4"]["pass"] == pytest.approx(300/330)
    assert chk["by_class_length"]["B/3"] == {"n": 30, "pass": 0.}
    assert chk["worst_cell"] == {"cell": "B/3", "pass": 0.} and not chk["verdict"]


def test_segment_check_hard_rule_every_segment():
    # one failing full-window segment in a 5-segment cell: no 30-segment cell is below 1, yet the verdict fails (share 1)
    L = np.array([3]*5+[4]*300+[5]*3)
    peak = np.full(len(L), 10.); peak[2] = 0.; peak[-1] = 0.
    full = np.ones(len(L), bool); full[-1] = False                     # a cut failing segment is only counted
    eff = {"peak": peak, "full": full, "L": L, "cls": np.array(["E"]*len(L))}
    chk = LN.segment_check(eff, 1.)
    assert LN.SEG_SHARE == 1. and not chk["verdict"]
    assert chk["failing"] == [2] and chk["n_full_fail"] == 1 and chk["n_cut_fail"] == 1
    assert chk["failing_by_class_length"] == {"E/3": 1}
    peak[2] = 10.
    assert LN.segment_check(eff, 1.)["verdict"] and LN.segment_check(eff, 1.)["n_full_fail"] == 0


def test_exam_windows_definitions(rows):
    R = LN.trajectories(TOY, 40, schedule_system="toy", seed=4)
    bank = LN.action_bank("toy", n=50, version="v14")
    out = LN.exam_windows(TOY, R, bank, sigma=.5)
    m = [np.linalg.norm(PX*(R["X"][i, s+8]-R["X"][i, s])) for i in range(40) for s in S.STARTS]
    assert out["QA1/H8"]["pass"] == pytest.approx(np.mean(np.array(m) >= 5.))
    # QA2 (Codex V14-core P2): linear model, the end-point response difference is PX |sum_k A^(H-1-k)(1-A)(b/K)(u'_k-u_k)|
    for H in (8, 16):
        starts = S.STARTS if H == 8 else (32, 38, 44)
        resp = []
        for i in range(40):
            for s in starts:
                if not LN.eligible(R["U"][i], s):
                    continue
                k = LN.donor(R["U"][i], bank, i, s, H)
                if k is None:
                    continue
                w = A_**np.arange(H-1, -1, -1)[:, None]*(1-A_)*(R["P"]["b"][i]/K_)
                resp.append(PX*np.linalg.norm((w*(bank[k, s:s+H]-R["U"][i, s:s+H])).sum(0)))
        assert out[f"QA2/H{H}"]["n"] == len(resp) > 20
        assert out[f"QA2/H{H}"]["pass"] == pytest.approx(np.mean(np.array(resp) >= 5.))
        assert out[f"QA2/H{H}"]["m_px_p10_p50_p90"][1] == pytest.approx(np.median(resp))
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


def test_registered_double_well_row_matches_reference():
    # the registered v1.4 double-well row = the hard-rule calibration at sigma 1.21 (reference/physlaw/v14_floors.json)
    import json
    from pathlib import Path
    ref = json.loads((Path(__file__).resolve().parents[1]/"reference/physlaw/v14_floors.json").read_text())["double_well"]
    assert S.V14_SIGMA == LN.SIGMA_PX == 1.21 and LN.READ_CAP_PX == 48.
    f = ref["floors"]["1.21"]
    row = S.SYSTEMS_V14["double_well"]
    for L in range(1, 17):
        assert row.amp.floor(L) == f[str(L)]
    assert row.amp.floor(24) == f["24"] and row.amp.floor(32) == f["32"]
    assert all(row.amp.floor(L) == max(f["16"], f["24"]) for L in range(17, 24))
    st = ref["settle_t_unfold"]["1.21"]
    assert row.settle == (math.ceil(st["75"]), math.ceil(st["90"])) == row.gap == row.rest
    assert ref["recheck"]["1.21"]["passed"] and ref["recheck"]["1.21"]["final_floors"] == {k: v for k, v in f.items()
                                                                                           if not k.startswith("_")} | {
        str(L): max(f["16"], f["24"]) for L in range(17, 24)} | {str(L): max(f["24"], f["32"]) for L in range(25, 32)}



# ———————————————— post-generation acceptance (Jerry 2026-12-17 16:03 UTC) ————————————————
def test_retry_entropy_convention():
    assert LN.retry_entropy([3, 7, 1], 0) == [3, 7, 1]
    assert LN.retry_entropy([3, 7, 1], 2) == [3, 7, 1, LN.RETRY_TAG, 2]
    a = LN.rng_retry(0, 3, 7, 1).random(4); b = LN.rng(3, 7, 1).random(4)
    assert np.array_equal(a, b) and not np.array_equal(a, LN.rng_retry(1, 3, 7, 1).random(4))


def test_generate_accepted_rejects_whole_trajectories(rows):
    # line set so that some segments fail: every accepted trajectory has no failing full-window segment, rejected ones are
    # regenerated as a whole (new coefficients, initial state, actions; same class), attempt-0 trajectories are unchanged
    sigma = .4                                                          # about 15 % of first attempts rejected
    rule = LN.AcceptRule(sigma=sigma, max_reject=.01)
    R = LN.generate_accepted(TOY, 60, rule, seed=21, schedule_system="toy")
    base = LN.trajectories(TOY, 60, seed=21, schedule_system="toy")
    acc = R["acceptance"]
    assert acc["rejected"] > 0 and acc["generated"] == 60+acc["rejected"] and acc["alarm"] == (acc["reject_share"] > .01)
    assert acc["reject_share"] == pytest.approx(acc["rejected"]/acc["generated"])
    assert sorted(acc["first_attempt_rejected_ids"]) == sorted(np.flatnonzero(R["attempt"] > 0).tolist())
    chk = LN.failing_segments(TOY, R, rule)
    assert not chk["rejected"].any()
    for i in range(60):
        assert R["sched"][i].cls == base["sched"][i].cls
        same = np.array_equal(R["U"][i], base["U"][i]) and R["P"]["b"][i] == base["P"]["b"][i]
        assert same == (R["attempt"][i] == 0)
        if R["attempt"][i]:                                            # regenerated from the retry entropy of its attempt
            redo = LN.trajectories(TOY, 1, seed=21, schedule_system="toy", classes=[base["sched"][i].cls],
                                   attempts=[R["attempt"][i]], ids=[i])
            assert np.array_equal(redo["U"][0], R["U"][i]) and np.allclose(redo["X"][0], R["X"][i])
    # every rejection is explained by a failing full-window segment of the first attempt
    first = LN.failing_segments(TOY, base, rule)
    assert first["rejected"].tolist() == (R["attempt"] > 0).tolist()


def test_acceptance_cut_segments_and_exemptions(rows):
    R = LN.trajectories(TOY, 80, seed=22, schedule_system="toy")
    rows_ = LN.segments_of(R["sched"], R["U"])
    eff = LN.segment_effects(TOY, R["P"], R["X"], R["U"], rows_)
    sigma = .5
    ok = eff["peak"] >= 3*sigma
    chk = LN.failing_segments(TOY, R, LN.AcceptRule(sigma=sigma))
    want = np.zeros(80, bool); np.logical_or.at(want, eff["traj"], eff["full"] & ~ok)
    assert chk["rejected"].tolist() == want.tolist()                 # cut segments never reject
    cut = np.zeros(80, int); np.add.at(cut, eff["traj"], ~eff["full"] & ~ok)
    assert chk["n_cut_fail"].tolist() == cut.tolist() and cut.sum() > 0
    tag = lambda m, P, X, U, a, b: "wall"
    assert LN.failing_segments(TOY, R, LN.AcceptRule(sigma=sigma, exempt=tag))["rejected"].tolist() == want.tolist()
    lax = LN.failing_segments(TOY, R, LN.AcceptRule(sigma=sigma, exempt=tag, exempt_rejects=False))
    assert not lax["rejected"].any() and all(w == "wall" for f in lax["fail"] for *_, w in f)
    # readout override (sandbox: judge the pusher): a readout that never moves makes every full-window segment fail
    still = LN.failing_segments(TOY, R, LN.AcceptRule(sigma=sigma, positions=lambda q: 0*TOY.positions(q)))
    has_full = np.zeros(80, bool); np.logical_or.at(has_full, eff["traj"], eff["full"])
    assert still["rejected"].tolist() == has_full.tolist() and want.sum() < has_full.sum()
    with pytest.raises(RuntimeError):
        LN.generate_accepted(TOY, 5, LN.AcceptRule(sigma=1e6, max_attempts=2), seed=1, schedule_system="toy")


def test_acceptance_max_attempts_counts_generations(rows, monkeypatch):
    # Codex V14-core 23c996f P3: max_attempts = generations of one trajectory, first attempt included
    calls = []
    real = LN.trajectories
    monkeypatch.setattr(LN, "trajectories", lambda *a, **k: calls.append(1) or real(*a, **k))
    with pytest.raises(RuntimeError):
        LN.generate_accepted(TOY, 5, LN.AcceptRule(sigma=1e6, max_attempts=2), seed=1, schedule_system="toy")
    assert len(calls) == 2


def test_acceptance_cell_bias_diagnostic(rows):
    # Codex V14-core 23c996f P2: rejections concentrate on weak coefficients x small pushes; the overall reject share
    # understates it, the cell diagnostic shows it
    R = LN.generate_accepted(TOY, 400, LN.AcceptRule(sigma=.3, max_reject=1.), seed=31, schedule_system="toy")
    acc = R["acceptance"]
    cells, tq = acc["cells_coef_quartile_x_u_bin"], acc["traj_reject_by_coef_quartile"]
    assert acc["worst_cell"]["cell"] == "traj:b/q1" and acc["worst_cell"]["share"] > 3*acc["reject_share"]
    assert acc["cell_alarm"] and tq["b/q1"]["share"] > tq["b/q4"]["share"] == 0.
    assert all(k.startswith("b/q1/") for k, v in cells.items() if v["failing"])      # failures only under the weakest b
    # Codex cd93838 P3: segments discarded with their trajectory are counted too; the corner tier (|u| > 0.5) has its own bin
    assert all(v["discarded"] >= v["failing"] for v in cells.values()) and cells["b/q1/u3"]["discarded"] > 0
    assert any(k.endswith("/u4") and v["segments"] for k, v in cells.items()) and acc["u_bin_edges"][3] == .5
    # just under the overall line (0.99 % < 1 %): no overall alarm, yet the weakest quartile loses 4 % of its trajectories
    edge = LN.generate_accepted(TOY, 400, LN.AcceptRule(sigma=.25), seed=31, schedule_system="toy")["acceptance"]
    assert not edge["alarm"] and edge["traj_reject_by_coef_quartile"]["b/q1"]["share"] > 3*edge["reject_share"]
    # cell counts: failing / segments as recomputed from the first attempt alone are a lower / exact part of them
    first = LN.trajectories(TOY, 400, seed=31, schedule_system="toy")
    chk = LN.failing_segments(TOY, first, LN.AcceptRule(sigma=.3))
    q1 = first["P"]["b"] < np.quantile(first["P"]["b"], .25)
    mid = (chk["seg"]["u"] >= 1/6) & (chk["seg"]["u"] < 2/6)
    m = q1[chk["seg"]["traj"]] & mid
    assert cells["b/q1/u2"]["segments"] >= m.sum() and cells["b/q1/u2"]["failing"] >= (m & ~chk["seg"]["ok"]).sum() > 0
    quiet = LN.generate_accepted(TOY, 100, LN.AcceptRule(sigma=.05), seed=31, schedule_system="toy")["acceptance"]
    assert quiet["rejected"] == 0 and not quiet["cell_alarm"] and quiet["worst_cell"]["share"] == 0.

"""V14-collide-table: the v1.4 rows of the collision system (M3 unequal_collisions, bouncing balls) in physlaw.schedule, the
M3 protocol "v1.4" (tilt g0 and aimed contact speeds from schedule.V14_PHYSICS) and BouncingBalls.v14() (initial-speed scale)."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from po_jepa import second_order as SO
from po_jepa.physlaw import collisions as C, schedule as S


def _g(*e):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(e))))


# ———————————————— nothing registered before this segment moves (hashes taken at V14-core 808848e) ————————————————
def test_v13_and_v12_unchanged():
    """Same environment, base sources vs the working tree (tools/v14_collide_baseline.py; Codex P2-2: fixed golden hashes
    differ between machines, also for the old sources)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import v14_collide_baseline as V
    if subprocess.run(["git", "cat-file", "-e", V.BASE+"^{commit}"], cwd=V.HERE, capture_output=True).returncode:
        pytest.skip(f"base commit {V.BASE} not in this checkout")
    old, new = V.compare()
    assert old == new
    assert C.G0 == .7 and C.SPEED == (3., 7.) and C.UnequalCollisions.G0 == .7 and C.MODEL_V13.G0 == .7
    assert C.UnequalCollisions.ACTION_MANIFEST["gain"] == .7 and C.MODEL_V13.ACTION_MANIFEST["gain"] == .7
    assert "unequal_collisions" in S.SYSTEMS and S.SYSTEMS["unequal_collisions"].amp is None
    assert "bouncing_balls" not in S.SYSTEMS and S.schedule_of("bouncing_balls") is S.GENERIC


# ———————————————— floors ————————————————
def _m3_ref(sigma, g0, L):
    """Independent transcription of the calibration rule (2026-12-17 15:22 UTC: 100 % on the end corner, x 1.2, ceil 0.01)."""
    kappa = .6 if L <= 4 else (.5 if L <= 8 else (.25 if L <= 16 else .15))
    raw = max(.03, 1.2*3*sigma/(kappa*g0*L*(L/2+16)))
    return math.ceil(round(raw*100, 9))/100


def test_m3_floors_values():
    assert S.V14_SIGMA == 1.21
    assert S.V14_PHYSICS["unequal_collisions"] == {"g0": 1.4, "speed": (3., 7.)}
    f = S.V14_FLOORS["unequal_collisions"]
    assert f == {1: .32, 2: .16, 3: .10, 4: .08, 5: .07, 6: .06, 7: .05, 8: .04, 9: .07, 10: .06, 11: .06, 12: .05, 13: .05,
                 14: .04, 15: .04, 16: .04, 17: .05, 18: .05, 19: .05, **{L: .04 for L in range(20, 25)},
                 **{L: .03 for L in range(25, 33)}}
    assert f == S.m3_floors(1.21, 1.4)
    for sigma, g0 in ((1., 2.8), (2.3, 2.1), (4., 2.8), (4., .7), (2.3, .7), (8., 1.), (1.21, 1.4)):
        got = S.m3_floors(sigma, g0)
        ref = {L: _m3_ref(sigma, g0, L) for L in range(1, 33)}
        assert got == {L: v for L, v in ref.items() if v <= .5}, (sigma, g0)
    assert min(S.m3_floors(2.3, .7)) == 3         # L = 1, 2 above 0.5 (1.37, 0.70): dropped


def test_floors_follow_the_config(monkeypatch):
    monkeypatch.setitem(S.V14_PHYSICS, "unequal_collisions", {"g0": 2.8, "speed": (3., 7.)})
    assert S.m3_floors() == S.m3_floors(1.21, 2.8) and S.m3_floors()[1] == .16
    monkeypatch.setitem(S.V14_PHYSICS, "bouncing_balls", {"drive": (2., 2.5), "drag": (0., .15), "v0_scale": 1.})
    assert S.bb_floors()[1] == .18                                          # half of 0.341 (drive low end 1 -> 2)
    monkeypatch.setattr(S, "V14_SIGMA", 2.42)
    assert S.m3_floors()[1] == .32 and S.bb_floors()[1] == .35


def test_bb_floors_values():
    assert S.V14_PHYSICS["bouncing_balls"] == {"drive": (1., 2.5), "drag": (0., .15), "v0_scale": 1.}
    f = S.V14_FLOORS["bouncing_balls"]
    for L in range(1, 33):
        raw = S.BB_FLOOR_RAW[min(L, 16)]
        want = math.ceil(round(max(.03, 1.2*3*1.21/raw*1.1**S.BB_FLOOR_RAISE.get(L, 0))*100, 9))/100
        assert f[L] == want, L
    assert f[1] == .35 and f[17] == f[32] == f[16]
    assert all(S.bb_floors(s)[L] <= S.bb_floors(s+.5)[L] for s in (1., 1.1, 1.21) for L in range(1, 33))
    assert 1 not in S.bb_floors(1.21, .5)                                   # 0.68 > 0.5: dropped


# ———————————————— the two schedule rows ————————————————
@pytest.mark.parametrize("system,settle", [("unequal_collisions", (12, 16)), ("bouncing_balls", (8, 12))])
def test_v14_rows(system, settle):
    row = S.schedule_of(system, "v14")
    base = S.schedule_of(system, "v13")
    assert row.settle == settle and row.gap == settle
    assert (row.weights, row.push, row.rest, row.a0_push) == (base.weights, base.push, base.rest, base.a0_push)
    assert row.rest == (4, 12) and not row.threshold_grid
    assert dict(row.amp.u_min) == S.V14_FLOORS[system]
    seen = set()
    for i in range(1500):
        sc = S.generate(system, _g(9, i), version="v14")
        seen.add(sc.cls)
        assert sc.meta == {"version": "v14"} and sc.cls != "D"
        for k, s in enumerate(sc.segments):
            L = s.natural_end-s.start
            if any(s.value):
                assert math.hypot(*s.value) >= row.amp.floor(L)-1e-12
            elif s.phase in ("settle", "gap") and s.natural_end <= sc.horizon and k > 0:
                assert settle[0] <= L <= settle[1], (s.phase, L)
            elif s.phase == "release" and k > 0:
                assert 4 <= L <= 12
    assert seen == {"A", "A0", "B", "C", "E"}


# ———————————————— M3 protocol v1.4 ————————————————
@pytest.fixture(scope="module")
def m14():
    return C.UnequalCollisions(protocol="v1.4")


def test_m3_v14_knobs(m14):
    assert m14.G0 == 1.4 and m14.speed == (3., 7.) and m14.ACTION_MANIFEST["gain"] == 1.4
    assert C.UnequalCollisions.G0 == .7 and C.MODEL_V13.speed == (3., 7.)
    p = m14.plan(5)
    assert p["schedule"].meta == {"version": "v14"}
    u = m14.actions(5)
    np.testing.assert_array_equal(u, p["u"])
    st = m14.setup(5)
    assert st.meta["protocol"] == "v1.4" and st.geometry["protocol"] == "v1.4"
    # the action enters the tick with the v1.4 gain: one tick from rest, no wall, no contact


def test_m3_v14_actions_use_the_v14_row(m14):
    floors = S.V14_FLOORS["unequal_collisions"]
    for tid in range(40):
        p = m14.plan(tid)
        assert p["prefix"][0].start == 0 and p["suffix"][0].start == p["t_aim"]
        for seg in p["prefix"]+p["suffix"]:
            if any(seg.value):
                assert math.hypot(*seg.value) >= floors[seg.natural_end-seg.start]-1e-12
        v13 = C.MODEL_V13.plan(tid)
        assert v13["cls"] == p["cls"]                                     # same stream 1, same class uniform and weights


def test_m3_v14_aim_is_consistent(m14):
    """The aim carries the drawn contact back with _back (g0) and checks it with the production tick (self.G0): both must use
    the v1.4 gain, else the forward run misses the contact and the aim fails."""
    status = []
    for tid in range(60):
        st = m14.setup(tid)
        status.append(st.meta["aim_status"])
        if st.meta["aim_status"] == "aimed":
            rec = {}
            m14.trajectory(st, m14.actions(tid), record=rec)
            first = next(e for e in rec["events"] if e[1] == "collision")
            assert abs(first[0]-st.geometry["aims"][0]["t_c"]) < 1e-5
    assert status.count("aimed") >= 55, status


def _fly_to(x, v, t, u, r, g0):
    """One disc alone from t = -1 (zero-action pre-run tick) to time t >= 0 under the actions u (C._fly per tick)."""
    x, v = C._fly(x, v, np.zeros(2), 1., r)
    k = int(math.floor(t))
    for kk in range(k):
        x, v = C._fly(x, v, g0*u[kk], 1., r)
    if t-k > 0.:
        x, v = C._fly(x, v, g0*u[k], t-k, r)
    return x, v


def test_m3_v14_aim_contact_point(m14):
    """The tilt is common to all discs, so a wrong back-integration gain still gives the contact at t_c, but at another place:
    carry each aimed disc forward alone with the v1.4 gain and check that it touches the drawn contact point P at t_c."""
    checked = 0
    for tid in range(40):
        st = m14.setup(tid)
        if st.meta["aim_status"] != "aimed":
            continue
        u = m14.actions(tid); geo = st.geometry
        aim = geo["aims"][0]; i, j = aim["pair"]
        ri, rj = geo["radii"][i], geo["radii"][j]
        # P as the generator defines it: _contact_pair puts x_i at r_j and x_j at r_i from P (P splits the line of centres in
        # the ratio r_j : r_i); _contact_wall_return puts P on the striker's rim (x_i at r_i, x_j at r_j)
        want = {i: ri, j: rj} if geo["scene"] == "wall_return" else {i: rj, j: ri}
        for k in (i, j):
            xk, _ = _fly_to(geo["x0"][k], geo["v0"][k], aim["t_c"], u, geo["radii"][k], 1.4)
            assert abs(math.hypot(*(xk-aim["P"]))-want[k]) < 1e-6, (tid, k)
        checked += 1
    assert checked >= 35


def test_m3_v14_speeds(monkeypatch):
    """The registered speeds equal the v1.3 ones (3-7), so the plumbing is checked with another range."""
    monkeypatch.setitem(S.V14_PHYSICS, "unequal_collisions", {"g0": 1.4, "speed": (6., 10.)})
    m6 = C.UnequalCollisions(protocol="v1.4")
    for tid in range(20):                                   # unaimed test piece: speeds U[speed] at t = -1
        sp = np.hypot(*m6.setup(tid, aim=False).geometry["v0"].T)
        assert np.all((sp >= 6.-1e-9) & (sp <= 10.+1e-9))
        sp13 = np.hypot(*C.MODEL_V13.setup(tid, aim=False).geometry["v0"].T)
        assert np.all((sp13 >= 3.-1e-9) & (sp13 <= 7.+1e-9))
    seen = []
    for name in ("_contact_pair", "_contact_wall_return", "_contact_follower"):
        orig = getattr(C.UnequalCollisions, name)

        def spy(*a, _orig=orig, _name=name, **k):
            seen.append((_name, a[-1] if len(a) > 1 and isinstance(a[-1], tuple) else k.get("speed")))
            return _orig(*a, **k)
        monkeypatch.setattr(C.UnequalCollisions, name, staticmethod(spy))
    m = C.UnequalCollisions(protocol="v1.4")
    for tid in range(30):
        m.setup(tid)
    names = {n for n, _ in seen}
    assert names == {"_contact_pair", "_contact_wall_return", "_contact_follower"}
    assert all(s == (6., 10.) for _, s in seen)
    for u in _g(3, 1).random((200, 6)):                    # the contact pair's speeds come from the range it is given
        con = C.UnequalCollisions._contact_pair(u, 10., 12., .5, (6., 10.))
        if con is not None:
            for v in (con["vi"], con["vj"]):
                assert 6.-1e-9 <= math.hypot(*v) <= 10.+1e-9


def test_m3_v14_free_flight_gain(m14):
    """Two discs far apart, no wall in reach, one tick of tilt: displacement = v + g0 u / 2."""
    st = m14.setup(0, aim=False)
    geo = st.geometry
    geo["x0"] = np.array([[100., 100.], [180., 180.]])[:st.geometry["n"]]
    geo["v0"] = np.zeros_like(geo["x0"])
    y = m14.initial(st)
    u = np.array([.4, -.25])
    y1 = m14.tick(y, u, st, record={}, tick_index=0)
    n = st.geometry["n"]
    dx = np.asarray(y1)[:2*n].reshape(n, 2)-np.asarray(y)[:2*n].reshape(n, 2)
    np.testing.assert_allclose(dx, np.tile(.5*1.4*u, (n, 1)), atol=1e-9)


def test_v14_bad_config(monkeypatch):
    monkeypatch.setitem(S.V14_PHYSICS, "unequal_collisions", {"g0": 2.8, "speed": (10., 6.)})
    with pytest.raises(ValueError):
        C.UnequalCollisions(protocol="v1.4")


# ———————————————— bouncing balls ————————————————
def test_bb_v14_initial():
    b0, b14 = SO.BouncingBalls(), SO.BouncingBalls(v0_scale=1.5)
    assert SO.BouncingBalls.v14().v0_scale == S.V14_PHYSICS["bouncing_balls"]["v0_scale"] == 1. and b0.v0_scale == 1.
    hi = 0.
    for tid in range(200):
        q0, q1 = np.asarray(b0.initial(tid, {"n": 3})), np.asarray(b14.initial(tid, {"n": 3}))
        np.testing.assert_array_equal(q0[:6], q1[:6])                    # positions: same draws
        np.testing.assert_allclose(q1[6:], 1.5*q0[6:], rtol=1e-12, atol=1e-12)
        hi = max(hi, np.abs(q1[6:]).max())
    assert 2. < hi <= 2.25
    with pytest.raises(ValueError):
        SO.BouncingBalls(v0_scale=0.)
    assert SO.SYSTEMS["bouncing_balls"].v0_scale == 1.


def test_bb_v14_drive_range_admissible():
    """The v1.4 drive range [2, 5] must pass second_order.param (the allowed range was [0.25, 4]: the re-check lost every
    trajectory with drive > 4)."""
    lo, hi = S.V14_PHYSICS["bouncing_balls"]["drive"]
    _, (a, b) = SO.PARAMS["bouncing_balls"]["drive"]
    assert a <= lo and hi <= b
    B = SO.BouncingBalls.v14()
    u = S.generate("bouncing_balls", _g(2, 0), version="v14").u
    X = B.trajectory(0, u, {"n": 3, "restitution": .8, "drag": S.V14_PHYSICS["bouncing_balls"]["drag"][1], "drive": hi})
    assert np.isfinite(X).all() and X.shape == (66, 12)


# ———————————————— re-check tool (Codex P1, P2-1) ————————————————
def _tool():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import v14_collide_check as T
    return T


_SEG = {"a": 3, "L": 2, "full": True, "resp": 10.}
_EX = {"H": 8, "s": 40, "qa1": 200., "qa2": 200., "elig14": True}


def _traj(**kw):
    return {"cls": "A", "n": 1, "step_max": 5., "segs": [_SEG], "exam": [_EX, {**_EX, "H": 16}], **kw}


def test_check_tool_counts_every_error_and_reads_sigma():
    T = _tool()
    from po_jepa.physlaw import learnability as LN
    bad_seg = {"a": 3, "L": 2, "err": "ValueError"}
    bad_ex = {"H": 8, "s": 32, "qa1": 1., "err": "ValueError"}
    # every kind with a different count, so that swapping two labels changes the result (Codex fix1 P3)
    res = {"meta": {"system": "bb"},
           "train": [_traj(), {"error": "x"}, _traj(segs=[_SEG, bad_seg, bad_seg]),
                     _traj(exam=[_EX, {**_EX, "H": 16}, bad_ex, bad_ex, bad_ex, {"H": 8, "s": 34, "qa1": 1., "err": "no_donor"}])],
           "corner": [_traj(), {"error": "y"}, {"error": "y"}, {"error": "y"}, {"error": "y"},
                      _traj(segs=[_SEG]+[bad_seg]*5)]}
    e = T.count_errors(res)
    assert e == {"total": 15, "no_donor": 1, "train/trajectory": 1, "train/segment": 2, "train/exam": 3,
                 "corner/trajectory": 4, "corner/segment": 5}
    assert LN.SIGMA_PX in T.SIGMAS
    out = T.summarize(res)
    r = out[str(LN.SIGMA_PX)]
    assert r["errors"] == 15 and r["errors_by_kind"] == e and r["n"] == 3 and r["n_seg_source"] == 2
    assert r["complete"] is False                            # errors present
    assert set(T.summarize(res, (1.21, 3.)).keys()) == {"1.21", "3.0"}
    clean = T.summarize({"meta": {"system": "bb"}, "train": [_traj()], "corner": [_traj()]})[str(LN.SIGMA_PX)]
    assert clean["complete"] is True and clean["errors"] == 0 and clean["QA2_H8"] == 1.


@pytest.mark.parametrize("case", ["all_train", "all_corner_segments", "all_h8_exam", "no_donor_h8"])
def test_check_tool_summary_with_empty_groups(case):
    """A group without a valid sample gives None and a missing entry, never a crash or a partial worst value (fix1 P2)."""
    T = _tool()
    tr, co = [_traj()], [_traj()]
    if case == "all_train":
        tr = [{"error": "x"}]
    elif case == "all_corner_segments":
        co = [_traj(segs=[{"a": 3, "L": 2, "err": "ValueError"}])]
    elif case == "all_h8_exam":
        tr = [_traj(exam=[{"H": 8, "s": 40, "qa1": 1., "err": "ValueError"}, {**_EX, "H": 16}])]
    else:
        tr = [_traj(exam=[{"H": 8, "s": 40, "qa1": 1., "err": "no_donor"}, {**_EX, "H": 16}])]
    r = T.summarize({"meta": {"system": "bb"}, "train": tr, "corner": co}, (1.21,))["1.21"]
    assert r["complete"] is False
    if case == "all_corner_segments":
        assert r["seg_worst_cls"] is None and r["seg_missing"] == ["A"]
    else:
        assert r["QA2_H8"] is None and r["QA2_H8_missing"]


def test_check_tool_missing_m3_scene_is_not_hidden():
    """wall_return without any valid response window: QA2_H8 is None, not the worst of the remaining scenes."""
    T = _tool()
    tr = [_traj(scene=sc) for sc in C.TRAIN_SCENES if sc != "wall_return"]
    tr.append(_traj(scene="wall_return", exam=[{"H": 8, "s": 40, "qa1": 200., "err": "ValueError"}, {**_EX, "H": 16}]))
    r = T.summarize({"meta": {"system": "m3"}, "train": tr}, (1.21,))["1.21"]
    assert r["QA2_H8"] is None and r["QA2_H8_missing"] == ["wall_return"] and r["complete"] is False
    assert r["QA2_H8_by_scene"]["two_disc"] == 1. and r["QA2_H16"] == 1.
    r = T.summarize({"meta": {"system": "m3"}, "train": tr[:2]}, (1.21,))["1.21"]   # whole scenes absent
    assert r["QA1_H8"] is None and set(r["QA1_H8_missing"]) == {"spin_friction", "wall_return"}


def test_baseline_reads_git_output_as_utf8(monkeypatch, tmp_path):
    """The git path is decoded as UTF-8 whatever the locale (fix1 P2: a Chinese repository path on a cp1252 machine)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import v14_collide_baseline as V
    seen = []
    real = subprocess.run

    def run(cmd, *a, **kw):
        seen.append((cmd[:2], kw.get("encoding")))
        if cmd[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=str(V.HERE.parent)+"\n")
        if cmd[:2] == ["git", "archive"]:
            raise RuntimeError("stop")
        return real(cmd, *a, **kw)
    monkeypatch.setattr(V.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="stop"):
        V.base_src(V.BASE, tmp_path)
    assert (["git", "rev-parse"], "utf-8") in seen

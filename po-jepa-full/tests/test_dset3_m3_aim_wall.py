"""DSET3 (dataset v1.3, r10): M3 unequal_collisions aimed with the action prefix only (§3.4) and the wall-contact fix (§5 F4).

r10 = project folder unified-plan/physics-dataset/redesign/2026-12-16_dataset-redesign-v13-draft.md (approved 2026-12-17).
"""
import dataclasses
import math
import sys
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest

from po_jepa.physlaw import collisions, core, schedule

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import m3_v13_aim_check as check  # noqa: E402

NAME = "unequal_collisions"
V13 = collisions.MODEL_V13
TOL = collisions.WALL_TOL


def fresh():
    return collisions.UnequalCollisions(protocol="v1.3")


def first_collision(model, setup, u):
    rec = {}
    model.trajectory(setup, u, record=rec)
    return next((e for e in rec["events"] if e[1] == "collision"), None)


# ———————————————————— §3.4: plan of the actions (items 1, 3, 6) ————————————————————

def test_plan_is_the_protocol_prefix_then_an_independent_suffix():
    seen = set()
    for tid in range(200):
        p = V13.plan(tid)
        sch = schedule.generate(NAME, core.rng(NAME, tid, core.STREAM_ACTION), 64)
        t_aim, how = schedule.prefix_split(sch)
        assert (p["t_aim"], p["splice"], p["cls"]) == (t_aim, how, sch.cls)
        seen.add(how)
        assert np.array_equal(p["u"][:t_aim], sch.u[:t_aim])                     # prefix = the stream-1 protocol
        assert p["suffix"][0].start == t_aim and p["prefix"][-1].end == t_aim
        assert p["u"].shape == (64, 2) and np.abs(p["u"]).max() <= .5
        g = core.rng(NAME, tid, core.STREAM_ACTION_SUFFIX)                       # suffix = stream 21, same class and protocol
        prev = dataclasses.replace(p["prefix"][-1], end=t_aim, natural_end=t_aim)
        assert schedule.continue_protocol(NAME, sch.cls, prev, g, 64) == p["suffix"]
        if sch.cls == "C":
            assert t_aim == 16 and not p["u"].any()
        assert 8 <= t_aim <= 32 and V13.earliest_usable_start(tid) == t_aim
        assert np.array_equal(V13.actions(tid), p["u"]) and np.array_equal(V13.actions(tid, "many_disc"), p["u"])
    assert {"boundary", "free"} <= seen
    # the suffix is not the stream-1 continuation (independent stream): it differs in most non-C ids
    differ = sum(not np.array_equal(V13.plan(t)["u"][V13.plan(t)["t_aim"]:],
                                    schedule.generate(NAME, core.rng(NAME, t, core.STREAM_ACTION), 64).u[V13.plan(t)["t_aim"]:])
                 for t in range(60) if V13.plan(t)["cls"] != "C")
    assert differ >= 30


def test_splice_inside_a_segment_cuts_it_and_flags_it(monkeypatch):
    """item 6 fallback: no boundary in [8, 32] -> t_aim = 16, the straddling segment is cut and flagged; the suffix continues the
    protocol from 16 (here: the release that follows a constant push)."""
    seg = schedule.Segment(0, 40, 40, "a0_push", (.3, 0.), 0)
    tail = schedule.Segment(40, 64, 64, "release", (0., 0.))
    monkeypatch.setattr(schedule, "generate", lambda system, g, horizon=64, cls=None: schedule.Schedule("A0", 64, [seg, tail]))
    p = collisions.v13_plan(5)
    assert (p["t_aim"], p["splice"], p["cut"]) == (16, "split", True)
    assert p["prefix"] == [dataclasses.replace(seg, end=16)] and p["prefix"][0].truncated
    assert p["suffix"][0].start == 16 and p["suffix"][0].phase == "release"
    assert np.array_equal(p["u"][:16], np.tile((.3, 0.), (16, 1))) and not p["u"][16:16+p["suffix"][0].end-16].any()


def test_v12_model_is_untouched_and_has_no_v13_parts():
    assert collisions.MODEL.protocol == "v1.2" and V13.protocol == "v1.3"
    with pytest.raises(ValueError):
        collisions.MODEL.plan(0)
    with pytest.raises(ValueError):
        collisions.MODEL.geometry(0, None, aim=False)
    with pytest.raises(ValueError):
        collisions.UnequalCollisions(protocol="v1.1")
    assert np.array_equal(collisions.MODEL.actions(3), core.expand(*core.commanded(NAME, 3, 64), 64))


# ———————————————————— §3.4: the aim (items 2, 4, 7) ————————————————————

def test_aimed_contact_happens_inside_the_prefix_whatever_the_coefficients():
    for tid in list(range(120))+[1803, 1999]:
        for shape in (None, "many_disc"):
            s = V13.setup(tid, shape=shape)
            g = s.geometry
            assert g["aim_status"] == "aimed" and s.meta["aim_status"] == "aimed" and s.meta["t_aim"] == g["t_aim"]
            lo, hi = g["contact_window"]
            t_c = [a["t_c"] for a in g["aims"] if "t_c" in a]
            assert all(lo <= t <= hi <= g["t_aim"]-1. and t >= collisions.V13_TC_MIN for t in t_c)
            hit = first_collision(V13, s, V13.actions(tid))
            assert hit is not None and abs(hit[0]-min(t_c)) <= collisions.AIM_TOL
            assert tuple(hit[2]) == (g["aims"][int(np.argmin(t_c))]["pair"])
            assert g["t_aim"] <= min(schedule.STARTS)                                    # item 4


@pytest.mark.parametrize("shape", [None, "many_disc"])
def test_aim_reads_no_mass_restitution_or_friction_bit_for_bit(shape):
    """item 7: changing the masses, e or mu_t leaves the aimed initial value bit for bit (and the positions up to the aimed
    contact, since no coefficient acts before it)."""
    extremes = [{"m0": .25, "m1": 4., "m2": 1., "m3": .3, "m4": 3., "loss": 0., "mu_t": 0.},
                {"m0": 4., "m1": .25, "m2": .26, "m3": 3.9, "m4": .25, "loss": .9, "mu_t": .35}]
    for tid in range(0, 400, 7):
        base = V13.setup(tid, shape=shape)
        variants = [V13.setup(tid, mode, shape) for mode in ("extrap", "combo")]
        variants += [fresh().setup(tid, shape=shape, params=p) for p in extremes]        # fresh caches: recomputed, not reused
        for s in variants:
            for k in ("x0", "v0", "theta0", "omega0", "radii"):
                assert np.array_equal(s.geometry[k], base.geometry[k]), (tid, k)
            assert [a.get("t_c") for a in s.geometry["aims"]] == [a.get("t_c") for a in base.geometry["aims"]]
        u = V13.actions(tid)
        t_c = min(a["t_c"] for a in base.geometry["aims"] if "t_c" in a)
        n = base.geometry["n"]
        ys = [fresh().trajectory(s, u)[:int(math.floor(t_c))+1, :4*n] for s in variants[2:]]     # ticks -1 .. floor(t_c) - 1
        assert np.array_equal(ys[0], ys[1])


def test_aim_reads_only_the_prefix(monkeypatch):
    """items 1-3: the aim sees u[:t_aim] only. Poisoning the suffix with NaN, or drawing it from another stream, leaves the
    initial value bit for bit."""
    ids = list(range(0, 300, 5))
    ref = {(t, sh): fresh().geometry(t, sh) for t in ids for sh in (None, "many_disc")}
    real = collisions.v13_plan

    def poisoned(tid):
        p = real(tid)
        p["u"][p["t_aim"]:] = np.nan
        return p

    def other_stream(tid):
        p = real(tid)
        g = core.rng(NAME, tid+777, core.STREAM_ACTION_SUFFIX)
        prev = dataclasses.replace(p["prefix"][-1], end=p["t_aim"], natural_end=p["t_aim"])
        suf = schedule.continue_protocol(NAME, p["cls"], prev, g, 64)
        p["u"] = schedule.Schedule(p["cls"], 64, p["prefix"]+suf).u
        return p

    changed = 0
    for fake in (poisoned, other_stream):
        monkeypatch.setattr(collisions, "v13_plan", fake)
        m = fresh()
        for (t, sh), g0 in ref.items():
            g1 = m.geometry(t, sh)
            assert np.array_equal(g1["x0"], g0["x0"]) and np.array_equal(g1["v0"], g0["v0"]) and g1["aim_status"] == "aimed"
            if fake is other_stream:
                changed += not np.array_equal(m.actions(t), real(t)["u"])
    assert changed >= 40


def test_aim_failure_keeps_the_unaimed_initial_value_and_redraws_nothing(monkeypatch):
    """item 8: when every layout is rejected the trajectory keeps the unaimed initial value drawn before the aim; the
    coefficients and the actions are those of the aimed run (nothing redrawn), and the trajectory is kept and simulates."""
    ids = list(range(0, 120, 3))
    aimed = {t: fresh().setup(t) for t in ids}
    monkeypatch.setattr(collisions.UnequalCollisions, "_first_contact_error", lambda self, *a, **k: None)   # never first
    m = fresh()
    for t in ids:
        s = m.setup(t)
        un = m.setup(t, aim=False)
        g = s.geometry
        assert g["aim_status"] == "failed" and s.meta["aim_status"] == "failed" and g["aims"] == []
        assert g["rejected"]["not_first"]+g["rejected"]["outside"]+g["rejected"]["overlap"]+g["rejected"]["resting_wall"] \
            == g["attempts"] == collisions.V13_AIM_TRIES
        assert np.array_equal(g["x0"], un.geometry["x0"]) and np.array_equal(g["v0"], un.geometry["v0"])
        assert s.params == aimed[t].params and np.array_equal(m.actions(t), V13.actions(t))
        assert g["scene"] == aimed[t].geometry["scene"] and np.array_equal(g["radii"], aimed[t].geometry["radii"])
        st = m.trajectory(s, m.actions(t))
        assert np.isfinite(st).all()
    monkeypatch.setattr(collisions, "V13_AIM_TRIES", 0)
    m = fresh()
    assert m.geometry(9, None)["aim_status"] == "failed"


def test_unaimed_test_piece_uses_no_action_and_no_coefficient(monkeypatch):
    """item 5: the unaimed piece is a random initial value from stream 0 only (radii shared with the aimed run)."""
    ids = list(range(60))
    ref = {(t, sh): fresh().geometry(t, sh, aim=False) for t in ids for sh in (None, "many_disc")}
    real = collisions.v13_plan

    def nan_actions(tid):
        p = real(tid)
        p["u"][:] = np.nan
        return p

    monkeypatch.setattr(collisions, "v13_plan", nan_actions)
    m = fresh()
    for (t, sh), g0 in ref.items():
        g = m.geometry(t, sh, aim=False)
        assert g["aim_status"] == "unaimed" and g["aims"] == [] and g["attempts"] == 0
        assert np.array_equal(g["x0"], g0["x0"]) and np.array_equal(g["v0"], g0["v0"])
        r, x, v = g["radii"], g["x0"], g["v0"]
        assert np.all(x >= r[:, None]+1.) and np.all(x <= 256.-r[:, None]-1.)
        sp = np.hypot(*v.T)
        assert np.all(sp >= collisions.SPEED[0]-1e-12) and np.all(sp <= collisions.SPEED[1]+1e-12)
        assert all(math.hypot(*(x[i]-x[k])) >= r[i]+r[k]+2. for i in range(len(r)) for k in range(i+1, len(r)))
        aimed = ref.get((t, sh))
        assert aimed is not None
    monkeypatch.undo()
    for t in ids[:20]:
        a, b = V13.setup(t), V13.setup(t, aim=False)
        assert np.array_equal(a.geometry["radii"], b.geometry["radii"]) and a.params == b.params


def test_explicit_action_prefix_for_experiment_group_members():
    """Experiment groups: setup(actions=..., t_aim=... | sched=...) aims with that sequence's prefix. The id's own actions give
    the default initial value bit for bit; a member transformed only after the start 32 keeps it; a different prefix gives
    its own aim, whose contact happens at the aimed time under the member's actions."""
    m = fresh()
    moved = changed = 0
    for tid in range(0, 120, 4):
        p = m.plan(tid)
        base = m.setup(tid)
        own = m.setup(tid, actions=p["u"], t_aim=p["t_aim"])
        via_sched = m.setup(tid, actions=p["u"], sched=p["schedule"])
        for s in (own, via_sched):
            assert np.array_equal(s.geometry["x0"], base.geometry["x0"]) and np.array_equal(s.geometry["v0"], base.geometry["v0"])
            assert s.meta["prefix_given"] and s.meta["t_aim"] == p["t_aim"]
        assert via_sched.meta["splice"] == p["splice"] and own.meta["splice"] == "given"
        member = p["u"].copy(); member[32:] = np.clip(-1.7*member[32:], -.5, .5)          # G2-like change after the start
        g2 = m.setup(tid, actions=member, t_aim=p["t_aim"])
        assert np.array_equal(g2.geometry["x0"], base.geometry["x0"])
        other = p["u"].copy(); other[:p["t_aim"]] = other[:p["t_aim"], ::-1]                # another prefix (axes swapped)
        so = m.setup(tid, actions=other, t_aim=p["t_aim"])
        changed += not np.array_equal(other, p["u"])
        moved += not np.array_equal(so.geometry["x0"], base.geometry["x0"])
        if so.geometry["aim_status"] == "aimed":
            hit = first_collision(m, so, other)
            assert abs(hit[0]-min(a["t_c"] for a in so.geometry["aims"] if "t_c" in a)) <= collisions.AIM_TOL
        assert so.params == base.params                                                  # coefficients untouched
    assert changed >= 15 and moved == changed           # every changed prefix re-aims (level-table ids have a zero prefix)
    p = m.plan(3)
    with pytest.raises(ValueError):
        m.setup(3, actions=p["u"], t_aim=p["t_aim"]+1, sched=p["schedule"])            # disagrees with the schedule
    with pytest.raises(ValueError):
        m.setup(3, actions=p["u"])                                                     # no t_aim
    with pytest.raises(ValueError):
        m.setup(3, t_aim=16)
    with pytest.raises(ValueError):
        collisions.MODEL.setup(3, actions=p["u"], t_aim=16)
    un = m.setup(3, aim=False, actions=p["u"], t_aim=p["t_aim"])                      # the unaimed piece ignores the prefix
    assert np.array_equal(un.geometry["x0"], m.setup(3, aim=False).geometry["x0"])


def test_coefficients_do_not_depend_on_the_protocol():
    """Stream 16 alone: the same coefficient vector under v1.2 and v1.3 (the aim and the actions never feed it)."""
    for t in range(50):
        assert collisions.MODEL.setup(t).params == V13.setup(t).params
        assert collisions.MODEL.setup(t, "extrap").params == V13.setup(t, "extrap").params


def test_generated_v13_trajectories_never_cross_a_wall_or_a_disc_in_continuous_time():
    """F4 on the data: continuous-time gaps of generated v1.3 trajectories (aimed and unaimed, training, extrapolation,
    many_disc), computed independently of the event search (tools/m3_v13_aim_check.continuous_gaps)."""
    worst_wall = worst_pair = math.inf
    jobs = [(t, "train", None, True) for t in range(0, 400, 4)]+[(t, "extrap", "many_disc", True) for t in range(0, 300, 6)]
    jobs += [(t, "extrap", None, True) for t in range(1, 300, 6)]+[(t, "train", "many_disc", False) for t in range(0, 200, 4)]
    for job in jobs:
        row = check.one(job)
        assert "error" not in row, row
        worst_wall = min(worst_wall, row["min_wall_gap"]); worst_pair = min(worst_pair, row["min_pair_gap"])
    assert worst_wall >= -TOL and worst_pair >= -TOL


# ———————————————————— §5 F4: _wall_time ————————————————————

def exact_root(c, v, a):
    """Closing root of c + v t + a t^2 / 2 in 60-digit decimal arithmetic (reference)."""
    getcontext().prec = 60
    C, V, A = Decimal(c), Decimal(v), Decimal(a)
    if A == 0:
        return float(-C/V)
    disc = V*V-2*A*C
    s = disc.sqrt()
    r1, r2 = (-V-s)/A, (-V+s)/A
    return float(min(t for t in (r1, r2) if t >= 0))


def test_wall_time_three_cases_and_tolerance():
    wt = collisions._wall_time
    # initial penetration beyond the tolerance: an error, whatever the motion
    for v, a in ((-1., 0.), (1., -.3), (0., .3), (1., .3)):
        with pytest.raises(RuntimeError, match="initial penetration"):
            wt(-2.*TOL, v, a, 1.)
    # on the wall (-TOL <= c <= 0): approaching -> now; separating against the tilt -> back at the same level; else None
    for c in (0., -1e-15, -TOL):
        assert wt(c, -1e-9, .3, 1.) == 0. and wt(c, -2., -.3, 1.) == 0.
        assert wt(c, .3, -.6, 1.) == pytest.approx(1., abs=1e-15) and wt(c, .3, -.6, .99) is None
        assert wt(c, .3, .2, 1.) is None and wt(c, .3, 0., 1.) is None and wt(c, 0., .2, 1.) is None and wt(c, 0., 0., 1.) is None
        with pytest.raises(RuntimeError, match="resting wall contact"):
            wt(c, 0., -.2, 1.)
    # inside: the closing root against a 60-digit reference, across scales; and no earlier zero of the gap
    rng = np.random.default_rng(0)
    for _ in range(4000):
        c = float(10.**rng.uniform(-12, 2.4)); v = float(rng.uniform(-8, 8)); a = float(rng.choice([0., 1.])*rng.uniform(-.5, .5))
        tau = wt(c, v, a, 1e9)
        disc = v*v-2*a*c
        closes = (v < 0 and (a <= 0 or disc >= 0)) or (v >= 0 and a < 0)
        if not closes:
            assert tau is None
            continue
        ref = exact_root(c, v, a)
        assert tau == pytest.approx(ref, rel=1e-12, abs=1e-15)
        ts = np.linspace(0., tau, 50)
        assert np.all(c+v*ts+.5*a*ts*ts >= -1e-12*(abs(c)+abs(v)*tau+abs(a)*tau*tau))
    # grazing: v^2 = 2 a c exactly touches at the vertex; just short of it misses with a positive minimum gap
    assert wt(1., -1., .5, 5.) == 2.
    assert wt(1.+1e-12, -1., .5, 5.) is None
    tau = wt(1.-1e-12, -1., .5, 5.)
    assert tau is not None and abs(tau-2.) < 1e-5


def test_no_resting_error_from_the_zero_time_search_at_a_tick_end():
    """DSET3-M3 Codex P1: at the end of a tick (rem = 0) a disc at rest on a wall is not a resting contact of this tick's
    tilt; the next tick's start decides with its own tilt (pressed: the declared error; released: free flight)."""
    wt = collisions._wall_time
    for c in (0., -1e-12, -TOL):
        assert wt(c, 0., -.3, 0.) is None and wt(c, -.1, -.3, 0.) == 0.
        with pytest.raises(RuntimeError, match="resting wall contact"):
            wt(c, 0., -.3, 1e-9)
    # Codex DSET3-M3 counter-example: a wall contact and a disc-disc impulse at exactly t = 1 leave disc 0 at rest on the
    # wall while the ending tick's tilt pressed it there; the next tick tilts the other way and it leaves the wall
    for M in (collisions.MODEL, V13):
        s = manual("two_disc", [(10.875, 128.), (31.375, 128.)], [(-.75, 0.), (-1.25, 0.)], (10., 10.), m0=4., m1=1.)
        rec = {}
        y = M.tick(M.initial(s), np.array([-5./14., 0.]), s, record=rec, tick_index=0)
        assert [(e[0], e[1]) for e in rec["events"]][:2] == [(1., "wall"), (1., "collision")]
        assert np.allclose(y[:4], (10., 128., 30., 128.)) and np.allclose(y[4:8], (0., 0., 2.5, 0.))
        y = M.tick(y, np.array([5./14., 0.]), s, tick_index=1)
        assert np.allclose(y[:4], (10.125, 128., 32.625, 128.)) and np.allclose(y[4:8], (.25, 0., 2.75, 0.))
    M = collisions.MODEL
    s = manual("two_disc", [(10., 128.), (200., 60.)], [(0., 1.), (0., 0.)], (10., 10.))      # at rest on the left wall
    y = M.tick(M.initial(s), np.array([.5, 0.]), s, tick_index=0)                            # tilt away: leaves the wall
    assert y[0] == pytest.approx(10.+.175, abs=1e-12)
    with pytest.raises(RuntimeError, match="resting wall contact"):
        M.tick(M.initial(s), np.array([-.5, 0.]), s, tick_index=0)                           # pressed: declared error


def test_explicit_t_aim_range_and_plan_copies_are_independent():
    """DSET3-M3 Codex P2: an explicit t_aim must leave a non-empty contact window inside the prefix ([8, 32], the range of
    schedule.prefix_split); plan() hands out deep copies, so a caller cannot desynchronise the cached plan."""
    m = fresh()
    p = m.plan(4)
    for bad in (1, 2, 7, 33):
        with pytest.raises(ValueError, match="t_aim"):
            m.setup(4, actions=p["u"], t_aim=bad)
    g = m.setup(4, actions=p["u"], t_aim=8).geometry
    lo, hi = g["contact_window"]
    assert lo <= hi == 7. and g["t_aim"] == 8
    q = m.plan(4)
    q["schedule"].segments.clear(); q["prefix"].clear(); q["suffix"].append("junk"); q["u"][:] = 9.
    r = m.plan(4)
    assert r["prefix"] and r["suffix"][-1] != "junk" and r["schedule"].segments and np.abs(r["u"]).max() <= .5
    assert np.array_equal(schedule.Schedule(r["cls"], 64, r["prefix"]+r["suffix"]).u, r["u"])


def test_grazing_wall_and_pair_contacts_in_a_tick():
    """A disc that just grazes a wall (normal speed -> 0 at the touch) and two discs that just graze each other keep their
    velocities; no gap ever goes below -WALL_TOL; the reference integrator agrees."""
    M = collisions.MODEL
    # wall: gap 1 px, v_x = -sqrt(2 a 1), a_x = +0.35 (u_x = +0.5): touches at tau = v / a ~ 2.86 ticks -> over three ticks
    a = .35; v = -math.sqrt(2*a*1.)
    s = manual("two_disc", [(11., 128.), (200., 60.)], [(v, 1.), (0., 0.)], (10., 10.))
    u = np.array([.5, 0.])
    y = M.initial(s); rec = {"detail": True}
    for t in range(4):
        y = M.tick(y, u, s, record=rec, tick_index=t)
        assert y[0] >= 10.-TOL
    walls = [e for e in rec["events"] if e[1] == "wall"]
    assert all(e[3] for e in walls)                                      # a touch with (almost) zero normal speed is flagged
    # rounding in v^2 - 2 a c turns the touch into a contact at normal speed ~ sqrt(eps) or into a miss by < 1e-12 px; either
    # way the path is the free parabola to 1e-7 (a grazing touch is ambiguous at that level, never a crossing)
    t_end = 4.
    assert y[4] == pytest.approx(v+a*t_end, abs=1e-7) and y[0] == pytest.approx(11.+v*t_end+.5*a*t_end**2, abs=1e-6)
    # pair: impact parameter exactly R (tangent), level table
    s = manual("two_disc", [(100., 128.), (160., 148.)], [(3., 0.), (0., 0.)], (10., 10.))
    rec = {"detail": True}
    st = run(M, s, 30, record=rec)
    assert np.allclose(st[-1][4:8], (3., 0., 0., 0.), atol=1e-12)
    wall_gap, pair_gap = check.continuous_gaps(st, rec, np.zeros((30, 2)), s.geometry["radii"], 2, t_first=0)
    assert pair_gap >= -TOL and wall_gap >= -TOL


def test_corner_contacts():
    """A disc running diagonally into a corner meets both walls at the same instant: both components reverse, in either
    order of the axes (transposed scene -> transposed result), no penetration, the reference integrator agrees."""
    M = collisions.MODEL
    r = 12.
    for tilt in ((0., 0.), (-.5, -.5), (-.3, .2)):
        s = manual("two_disc", [(r+3.5, r+3.5), (200., 200.)], [(-3., -3.), (0., 0.)], (r, 10.))
        st = run(M, s, 6, u=tilt, record=(rec := {"detail": True}))
        ref = run(M, s, 6, u=tilt, substeps=512)
        assert np.abs(ref[:, :8]-st[:, :8]).max() < 1e-7
        wall_gap, _ = check.continuous_gaps(st, rec, np.tile(tilt, (6, 1)), s.geometry["radii"], 2, t_first=0)
        assert wall_gap >= -TOL
        sT = manual("two_disc", [(r+3.5, r+3.5), (200., 200.)], [(-3., -3.), (0., 0.)], (r, 10.))
        stT = run(M, sT, 6, u=tilt[::-1])
        if tilt[0] == tilt[1]:
            assert np.array_equal(stT[:, 0], st[:, 1]) and np.array_equal(stT[:, 4], st[:, 5])
    # exact corner hit inside a tick: after the tick both velocity components are reversed
    s = manual("two_disc", [(r+1.5, r+1.5), (200., 200.)], [(-3., -3.), (0., 0.)], (r, 10.))
    y = M.tick(M.initial(s), np.zeros(2), s, record=(rec := {}), tick_index=0)
    assert np.allclose(y[4:6], (3., 3.)) and np.allclose(y[0:2], (r+1.5, r+1.5)) and sum(e[1] == "wall" for e in rec["events"]) == 2
    # corner reached exactly at the tick end: both walls are resolved in that tick, no half-resolved tick-end state
    s = manual("two_disc", [(r+3., r+3.), (200., 200.)], [(-3., -3.), (0., 0.)], (r, 10.))
    y = M.tick(M.initial(s), np.zeros(2), s, record=(rec := {}), tick_index=0)
    assert np.array_equal(y[0:2], (r, r)) and np.array_equal(y[4:6], (3., 3.)) and [e[0] for e in rec["events"]] == [1., 1.]
    # a disc pressed into the corner by another disc: disc 1 in the corner, disc 0 hits it along the diagonal
    d = (2*r+.5)/math.sqrt(2.)
    s = manual("two_disc", [(r+1.+d, r+1.+d), (r+1., r+1.)], [(-2., -2.), (0., 0.)], (r, r))
    st = run(M, s, 8, record=(rec := {"detail": True}))
    wall_gap, pair_gap = check.continuous_gaps(st, rec, np.zeros((8, 2)), s.geometry["radii"], 2, t_first=0)
    assert wall_gap >= -TOL and pair_gap >= -TOL
    ref = run(M, s, 8, substeps=512)
    assert np.abs(ref[:, :8]-st[:, :8]).max() < 1e-6


@pytest.mark.parametrize("loss", [0., .5])
def test_consecutive_collisions_between_a_wall_and_a_disc(loss):
    """Equal discs, the struck one 1 px from a wall: disc-disc, wall, disc-disc again within a tick (a cradle against a wall).
    e = 1: closed form (the striker ends moving away at the incoming speed, the struck disc at rest); any e: no penetration,
    the reference integrator agrees; with a tilt pressing both onto the wall, repeated contacts never cross a wall or a disc."""
    M = collisions.MODEL
    r = 10.
    s = manual("two_disc", [(10.+1.+2*r+.3, 128.), (11., 128.)], [(-3., 0.), (0., 0.)], (r, r), loss=loss)
    st = run(M, s, 6, record=(rec := {"detail": True}))
    kinds = [e[1] for e in rec["events"]]
    assert kinds[:3] == ["collision", "wall", "collision"]
    wall_gap, pair_gap = check.continuous_gaps(st, rec, np.zeros((6, 2)), s.geometry["radii"], 2, t_first=0)
    assert wall_gap >= -TOL and pair_gap >= -TOL
    ref = run(M, s, 6, substeps=1024)
    assert np.abs(ref[:, :8]-st[:, :8]).max() < 1e-6
    if loss == 0.:                     # elastic, equal masses: velocities swap, then the wall reflects, then they swap again
        assert np.allclose(st[-1][4:8], (3., 0., 0., 0.), atol=1e-12)
    # with a tilt pressing both discs to the wall: several ticks of repeated contacts, still never through the wall or a disc
    s = manual("two_disc", [(10.+1.+2*r+.3, 128.), (11., 128.)], [(-3., 0.), (0., 0.)], (r, r), loss=loss)
    try:
        st = run(M, s, 12, u=(-.5, 0.), record=(rec := {"detail": True}))
    except RuntimeError as err:          # allowed only as the declared, undefined resting contact (never a silent crossing)
        assert "resting" in str(err) or "events in one tick" in str(err)
    else:
        wall_gap, pair_gap = check.continuous_gaps(st, rec, np.tile((-.5, 0.), (12, 1)), s.geometry["radii"], 2, t_first=0)
        assert wall_gap >= -TOL and pair_gap >= -TOL


def test_cradle_of_touching_discs_resolves_every_contact():
    """Consecutive disc-disc collisions at zero distance: three equal discs exactly touching (gap 0, every contact due at the
    same instant). Elastic: Newton's cradle, the last disc leaves at the striker's speed and the others stop; never a crossing."""
    M = collisions.MODEL
    for start in ((100., 128.), (11., 128.)):              # free, and with the struck chain starting at a wall
        x0 = [(start[0], 128.), (start[0]+20., 128.), (start[0]+40., 128.)]
        s = manual("three_disc", x0, [(3., 0.), (0., 0.), (0., 0.)], (10., 10., 10.))
        st = run(M, s, 5, record=(rec := {"detail": True}))
        assert np.allclose(st[1][6:12], (0., 0., 0., 0., 3., 0.), atol=1e-12)
        wall_gap, pair_gap = check.continuous_gaps(st, rec, np.zeros((5, 2)), s.geometry["radii"], 3, t_first=0)
        assert pair_gap >= -TOL and wall_gap >= -TOL
        assert [e[2] for e in rec["events"] if e[1] == "collision"][:2] == [(0, 1), (1, 2)]


def test_random_layouts_near_walls_and_corners_keep_gaps():
    """Property check: random hand-built layouts packed near walls and corners, random tilts, three ticks: every gap stays
    above -WALL_TOL over continuous time, or the tick stops with a declared error (never a silent crossing)."""
    M = collisions.MODEL
    rng = np.random.default_rng(1)
    done = declared = 0
    for _ in range(300):
        r = rng.uniform(10., 14., 3)
        x = np.empty((3, 2))
        for i in range(3):
            for _ in range(100):
                cand = np.where(rng.random(2) < .5, r[i]+rng.uniform(0., 4., 2), 256.-r[i]-rng.uniform(0., 4., 2))
                cand[rng.integers(2)] = rng.uniform(r[i]+1., 256.-r[i]-1.) if rng.random() < .5 else cand[0]
                if all(math.hypot(*(cand-x[k])) >= r[i]+r[k]+.5 for k in range(i)):
                    x[i] = cand
                    break
            else:
                x[i] = (128.+40.*i, 128.)
        v = rng.uniform(-6., 6., (3, 2)); u = rng.uniform(-.5, .5, 2)
        s = manual("three_disc", x, v, r, loss=float(rng.uniform(0., .8)))
        try:
            st = run(M, s, 3, u=u, record=(rec := {"detail": True}))
        except RuntimeError as err:
            assert "resting" in str(err) or "events in one tick" in str(err)
            declared += 1
            continue
        wall_gap, pair_gap = check.continuous_gaps(st, rec, np.tile(u, (3, 1)), r, 3, t_first=0)
        assert wall_gap >= -TOL and pair_gap >= -TOL
        done += 1
    assert done >= 280


# ———————————————————— helpers ————————————————————

def manual(scene, x0, v0, radii, tid=0, **params):
    n = len(x0)
    p = {**{f"m{i}": 1. for i in range(5)}, "loss": 0., "mu_t": 0., **params}
    geo = {"scene": scene, "n": n, "radii": np.asarray(radii, dtype=np.float64), "x0": np.asarray(x0, dtype=np.float64),
           "v0": np.asarray(v0, dtype=np.float64), "theta0": np.zeros(n), "omega0": np.zeros(n), "aims": [], "attempts": 0}
    M = collisions.MODEL
    return core.Setup(NAME, tid, p, {"mode": "train", **M.scene_ids_of(geo, p)}, geo, core.appearance(NAME, tid, n, "main"))


def run(M, setup, ticks, u=(0., 0.), record=None, substeps=None):
    y = M.initial(setup); out = [y]
    for t in range(ticks):
        y = M.tick(y, np.asarray(u, dtype=np.float64), setup, record=record, tick_index=t, substeps=substeps)
        out.append(y)
    return np.stack(out)

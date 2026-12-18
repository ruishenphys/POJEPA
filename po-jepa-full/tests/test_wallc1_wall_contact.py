"""WALLC1: persistent wall contact in the shared disc integrator (physlaw.mechanics).

A disc pressed into an elastic wall by a steady force used to bounce ever lower and more often (Zeno) and stall the integrator
(V14-split explainer §6, fig7). Slow impacts (< V_CONTACT) of a disc pressed into the wall are now plastic and the disc stays
in a unilateral wall contact; every other wall impact is the old mirror reflection. These tests pin the new behaviour (no hang,
no penetration, energy budget, release, friction at the wall, joint contact with a disc pair) and the bit identity of
trajectories without a slow pressed impact (golden hashes taken on the pre-WALLC1 tree d14f3de, tests/data/wallc1_golden.json).
"""
import hashlib
import json
import math
import _thread
import platform
import threading
from pathlib import Path

import numpy as np
import pytest

from po_jepa.physlaw import core, mechanics as M
from po_jepa.physlaw.core import Setup

ROOT = Path(__file__).resolve().parents[1]
FB, ON = M.ForcedBodies(), M.OscillatorNet()
TOP = M.BOX-M.ForcedBodies.RADIUS          # disc centre on the top wall: y = 246


class _Limit:
    """Fail instead of hanging (the pre-WALLC1 integrator stalls on these cases). Cross-platform (fix1, Codex P2-4): a timer
    thread interrupts the main thread (_thread.interrupt_main, also on Windows, where SIGALRM does not exist); the integrator
    executes Python bytecode in every substep, so the interrupt is delivered inside a stall."""
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        self.timer = threading.Timer(self.s, _thread.interrupt_main)
        self.timer.daemon = True
        self.timer.start()

    def __exit__(self, kind, value, tb):
        self.timer.cancel()
        if kind is KeyboardInterrupt and not self.timer.is_alive():
            raise TimeoutError(f"time limit {self.s} s (Zeno stall?)") from value


def fb_setup(x0, v0, gamma=.2, mu=.15, ratio=1.5, mode="gravity", m0=1.):
    s = FB.setup(1, params={"gamma": gamma, "mu": mu, "ratio": ratio, "mode": mode, "m0": m0})
    geo = {"n": len(x0), "x0": np.array(x0, float), "v0": np.array(v0, float)}
    return Setup(s.system, s.trajectory_id, s.params, s.meta, geo, s.appearance)


def run(model, setup, u, limit=120):
    rec = {}
    with _Limit(limit):
        states = model.trajectory(setup, np.asarray(u, float), record=rec)
    return states, rec


def budget_residual(model, setup, states):
    """max |E(t) - E(0) - (W(t) - D(t))| / E_scale (E = kinetic + potential). Bound 1e-6 as test_dset1_physlaw's budget test:
    the elastic bounces before the entry carry RK4 round-off of the event steps (~3e-8 here); wall contact itself adds none."""
    n = model.n_of(setup)
    E = model.kinetic(states, setup)+model.potential(states, setup)
    W, D = states[:, 4*n], states[:, 4*n+1]
    return float(np.abs(E-E[0]-(W-D)).max())/model.energy_scale(states[0], setup)


def test_pressed_disc_on_top_wall_no_longer_stalls():
    """The fig7 situation: tilt pushes a slow disc into the top wall (gamma, mu at the C3 weakest corner). The tangential
    tilt 0.06 < mu_k 0.15, so after the entry the disc slides along the wall, stops and sticks there."""
    st = fb_setup([[128., 240.]], [[0., .3]])
    states, rec = run(FB, st, np.tile([.04, .5], (64, 1)))
    y, vy = states[:, 1], states[:, 3]
    assert y.max() <= TOP+M.PEN_TOL
    kinds = [e[1] for e in rec["events"]]
    assert kinds.count("wall_contact") == 1 and kinds.count("wall") < 40
    t_in = next(e[0] for e in rec["events"] if e[1] == "wall_contact")
    after = np.arange(-1, 65) > math.ceil(t_in)
    assert np.all(y[after] == TOP) and np.all(vy[after] == 0.)        # held exactly on the wall
    assert rec["wall_contact_ticks"] and min(rec["wall_contact_ticks"]) == math.floor(t_in)
    assert "stick" in kinds and np.all(states[-5:, 2:4] == 0.)
    assert budget_residual(FB, st, states) < 1e-6


def test_plastic_entry_books_the_normal_energy():
    st = fb_setup([[128., 240.]], [[0., .3]], gamma=.2, mu=0.)
    states, rec = run(FB, st, np.tile([0., .5], (64, 1)))
    ev = [e for e in rec["events"] if e[1] == "wall_contact"]
    assert len(ev) == 1 and ev[0][2] == (0, 3) and bool(ev[0][3])
    assert budget_residual(FB, st, states) < 1e-6


def test_release_when_the_force_turns_away():
    """Pressed for 32 ticks, then pulled down: the disc leaves the wall and never penetrates."""
    st = fb_setup([[128., 240.]], [[0., .3]], gamma=.2, mu=.1)
    u = np.tile([0., .5], (64, 1)); u[32:] = [0., -.5]
    states, rec = run(FB, st, u)
    y = states[:, 1]
    assert y.max() <= TOP+M.PEN_TOL
    assert np.all(y[30:34] == TOP) and y[-1] < TOP-20.
    assert max(rec["wall_contact_ticks"]) <= 33
    assert budget_residual(FB, st, states) < 1e-6


def test_slow_free_drift_bounces_elastically_as_before():
    """Not pressed (no force, no friction, no drag): a 0.03 px/tick approach is still a mirror reflection."""
    st = fb_setup([[128., TOP-.5]], [[0., .03]], gamma=0., mu=0.)
    states, rec = run(FB, st, np.zeros((64, 2)))
    assert [e[1] for e in rec["events"]] == ["wall"]
    assert states[-1, 3] == -.03 and "wall_contact_ticks" not in rec


def test_fast_pressed_impact_stays_elastic():
    st = fb_setup([[128., TOP-5.]], [[0., 2.]], gamma=0., mu=0.)
    states, rec = run(FB, st, np.tile([0., .5], (32, 1)))
    walls = [e for e in rec["events"] if e[1] == "wall"]
    assert walls and not any(e[1] == "wall_contact" for e in rec["events"]) and not any(e[3] for e in walls)
    assert states[1+math.ceil(walls[0][0]), 3] < -2.                               # reflected, not stopped
    assert states[:, 1].max() <= TOP+M.PEN_TOL and "wall_contact_ticks" not in rec


def _resting(x, v, gamma, mu, ratio):
    """A state already in wall contact on the top wall (gap 0, normal velocity 0)."""
    st = fb_setup([x], [v], gamma=gamma, mu=mu, ratio=ratio)
    return st, FB.initial(st)


def _ticks(st, y, u, k):
    out, rec = [y], {}
    with _Limit(120):
        for t in range(k):
            y = FB.tick(y, np.asarray(u, float), st, record=rec, tick_index=t); out.append(y)
    return np.array(out), rec


def test_static_friction_at_the_wall_uses_the_tangential_force():
    """Pressed into the top wall with tangential |a_t| = 0.15 < mu_s = 0.225: stuck (the wall carries the normal part).
    Before WALLC1 the static test used |a_ext| = 0.765 > mu_s and let the disc creep along the wall."""
    st, y = _resting([128., TOP], [0., 0.], gamma=.2, mu=.15, ratio=1.5)
    states, rec = _ticks(st, y, [.1, .5], 16)
    assert np.all(states[:, :4] == y[:4])
    assert not [e for e in rec.get("events", []) if e[1] == "slip"]


def test_slip_along_the_wall_when_the_tangential_force_wins():
    """|a_t| = 0.6 > mu_s = 0.15: slides along the wall with a = a_t - mu_k (no drag), normal velocity 0."""
    st, y = _resting([60., TOP], [0., 0.], gamma=0., mu=.1, ratio=1.5)
    states, _ = _ticks(st, y, [.4, .5], 8)
    assert np.all(states[:, 1] == TOP) and np.all(states[:, 3] == 0.)
    assert abs(states[-1, 2]-(1.5*.4-.1)*8) < 1e-6
    assert abs(states[-1, 0]-60.-.5*(1.5*.4-.1)*64) < 1e-8


def test_sliding_disc_stops_and_sticks_on_the_wall():
    """Sliding along the wall under a purely normal push: kinetic friction stops it (stop event, then stick)."""
    st, y = _resting([60., TOP], [.5, 0.], gamma=0., mu=.3, ratio=1.5)
    states, rec = _ticks(st, y, [0., .5], 8)
    kinds = [e[1] for e in rec["events"]]
    assert "stick" in kinds and "reverse" not in kinds
    assert np.all(states[-3:, 2:4] == 0.) and abs(states[-1, 0]-(60.+.5**2/(2*.3))) < 1e-6
    assert budget_residual(FB, st, states) < 1e-6


def test_corner_two_walls():
    st = fb_setup([[240., 240.]], [[.3, .3]], gamma=.3, mu=.2)
    states, rec = run(FB, st, np.tile([.5, .5], (64, 1)))
    assert states[:, 0].max() <= TOP+M.PEN_TOL and states[:, 1].max() <= TOP+M.PEN_TOL
    assert np.all(states[-5:, :2] == TOP)
    assert {e[2] for e in rec["events"] if e[1] == "wall_contact"} == {(0, 1), (0, 3)}


def test_pushed_disc_hits_a_resting_disc_on_the_wall():
    """push0 drives body 0 up against body 1, which rests on the top wall: elastic disc impact, nobody enters the wall."""
    st = fb_setup([[100., TOP-60.], [100., TOP]], [[0., 1.], [0., 0.]], gamma=.1, mu=.05, mode="push0")
    states, rec = run(FB, st, np.tile([0., .5], (64, 1)))
    ys = states[:, [1, 5]]
    assert ys.max() <= TOP+M.PEN_TOL
    assert any(e[1] == "collision" for e in rec["events"])
    assert budget_residual(FB, st, states) < 1e-6


def _on_setup(x0, v0, k=.2, gamma=.3, rest=15., m=(1., 1.)):
    s = ON.setup(0, params={"k": k, "gamma": gamma, "m0": m[0], "m1": m[1]})
    geo = {"topology": "dumbbell", "rest": np.array(x0, float), "edges": ((0, 1),), "lengths": np.array([rest]),
           "x0": np.array(x0, float), "v0": np.array(v0, float), "offset_scale": 1.}
    return Setup(s.system, s.trajectory_id, s.params, s.meta, geo, s.appearance)


def test_m1_spring_pushes_disc_into_wall():
    """M1: body 0 pushed into the left wall by the action with damping (Zeno before WALLC1)."""
    st = _on_setup([[13., 128.], [69., 128.]], [[-.3, 0.], [0., 0.]], rest=56.)
    states, rec = run(ON, st, np.tile([-.5, 0.], (64, 1)))
    assert states[:, 0].min() >= ON.RADIUS-M.PEN_TOL
    assert any(e[1] == "wall_contact" for e in rec["events"])
    assert budget_residual(ON, st, states) < 1e-6


def test_m1_joint_wall_and_pair_contact():
    """Body 0 pushed into the left wall, body 1 pulled onto body 0 by a short spring: wall and pair contacts in one LCP."""
    st = _on_setup([[9., 128.], [27., 128.]], [[0., 0.], [0., 0.]], rest=12., gamma=.3)
    y0 = ON.initial(st)
    out, rec = [y0], {}
    y = y0
    with _Limit(120):
        for t in range(16):
            y = ON.tick(y, np.array([-.5, .1]), st, record=rec, tick_index=t); out.append(y)
    states = np.array(out)
    x = states[:, :4].reshape(-1, 2, 2)
    assert x[:, 0, 0].min() >= 9.-M.PEN_TOL
    gap = np.hypot(*(x[:, 1]-x[:, 0]).T)-18.
    assert gap.min() >= -M.PEN_TOL
    assert np.allclose(x[:, 0, 0], 9., atol=1e-9) and np.allclose(gap, 0., atol=1e-9)
    assert rec["wall_contact_ticks"] == list(range(16)) and rec["contact_ticks"] == list(range(16))
    assert np.all(np.diff(x[:, 0, 1]) > 0.)                                     # slides up along the wall


def test_applicability_counts_wall_contact_ticks():
    st = fb_setup([[128., 240.]], [[0., .3]])
    tr = FB.truth(st, np.tile([.04, .5], (64, 1)))
    assert tr["wall_contact_ticks"]
    t = max(tr["wall_contact_ticks"])-4
    assert not any(e[0] >= t for e in tr["events"] if e[1] in ("wall", "wall_contact"))
    assert FB.applicability(tr, t, 4)["impulse"] is False
    assert M.DiscSystem.wall_in_window(tr, t, 4)


class _V13GeometryNet(M.OscillatorNet):
    """v1.3 M1 geometry (before v1.3b): rest lengths U[36, 60], jitter +-3, centre [96, 160], five-ring pentagon."""
    REST_LENGTH = (36., 60.)
    JITTER = 3.
    CENTER = (96., 160.)
    TOPOLOGIES = {**M.TOPOLOGIES, "pentagon": ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0))}


_V13_GEOMETRY_NET = _V13GeometryNet()


def test_old_trajectories_bit_identical():
    """Golden SHA-256 of trajectories with fast wall impacts (and M1 disc contacts), taken on d14f3de before WALLC1."""
    golden = json.loads((ROOT/"tests/data/wallc1_golden.json").read_text())
    for row in golden["rows"]:
        # Integration (V14 merge): M1 geometry v1.3b (rest lengths x1.5, braced pentagon; Jerry 2026-12-17) changes every M1
        # layout by design. The golden rows were taken on d14f3de with the v1.3 geometry, so the M1 rows are replayed on the
        # v1.3 geometry (same stream-0 draws, as test_f1_m1_contact.FiveRing); the contact code under test is the production one.
        model = _V13_GEOMETRY_NET if row["system"] == "oscillator_net" else M.MODELS[row["system"]]
        st = model.setup(row["id"], row["prand"], row["shape"])
        u = core.expand(*core.commanded(row["system"], row["id"], row["horizon"]), row["horizon"])
        rec = {}
        states = model.trajectory(st, u, record=rec)
        if row["system"] == "forced_bodies" or platform.system() == "Linux":
            # fix1 (Codex): the M1 golden values (taken on Linux, numpy 2.5) differ on Windows / numpy 1.24 for the old and the
            # new tree alike (BLAS-level round-off in the spring / contact linear algebra); there the cross-tree check is
            # tools/wall_contact_scan.py (old vs new on the same machine), here only the wall count is pinned.
            assert hashlib.sha256(np.ascontiguousarray(states).tobytes()).hexdigest() == row["sha"], row
        assert sum(e[1] == "wall" for e in rec["events"]) == row["walls"], row
        assert "wall_contact_ticks" not in rec
    assert len(golden["rows"]) >= 12


# ———————————— fix1 (Codex WALLC1 review) ————————————
@pytest.mark.parametrize("x1", [27., 27.0001])
@pytest.mark.parametrize("approach", [.01, .03, .049])
def test_m1_slow_pair_into_a_disc_resting_on_the_wall(x1, approach):
    """Codex P2-1: a slow disc runs into a disc held on the left wall. The pair impulse and the wall now form one impulse LCP,
    so the two maps no longer alternate at one instant until the event budget (64) is spent."""
    st = _on_setup([[9., 128.], [x1, 128.]], [[0., 0.], [-approach, 0.]], rest=12., gamma=.3)
    events, budget = [], [0]
    with _Limit(60):
        out = ON.substep(ON.initial(st), np.array([-.5, 0.]), 1/64, st, False, 0., events, budget=budget)
    x, v, _, _ = ON.unpack(out, 2)
    assert budget[0] <= 4
    assert x[0, 0] >= 9.-M.PEN_TOL and math.hypot(*(x[1]-x[0]))-18. >= -M.PEN_TOL
    assert v[0, 0] >= 0. and v[1, 0]-v[0, 0] >= -1e-12            # nobody moves into the wall or into the other disc
    states, rec = run(ON, st, np.tile([-.5, 0.], (32, 1)))
    xs = states[:, :4].reshape(-1, 2, 2)
    assert xs[:, 0, 0].min() >= 9.-M.PEN_TOL
    assert budget_residual(ON, st, states) < 1e-6


def test_m1_five_disc_cluster_on_two_walls():
    """Codex P2-2: five discs pressed into the bottom-left corner, 7 pair rows + 4 wall rows = 11 > MAX_CONTACTS: solved by
    Lemke's method instead of raising; no penetration of walls or discs."""
    h = 9.*math.sqrt(3.)
    x = np.array([[9., 9.], [27., 9.], [45., 9.], [18., 9.+h], [36., 9.+h]])
    edges = tuple((i, j) for i in range(5) for j in range(i+1, 5) if abs(math.hypot(*(x[j]-x[i]))-18.) < 1e-9)
    s = ON.setup(0, shape="pentagon", params={"k": .2, "gamma": .3, **{f"m{i}": 1. for i in range(5)}})
    geo = {"topology": "pentagon", "rest": x, "edges": edges, "lengths": np.full(len(edges), 12.), "x0": x,
           "v0": np.zeros((5, 2)), "offset_scale": 1.}
    st = Setup(s.system, s.trajectory_id, s.params, s.meta, geo, s.appearance)
    y = ON.initial(st)
    assert len(edges) == 7 and len(ON._walls(y, 5)) == 4
    rec = {}
    with _Limit(120):
        for t in range(4):
            y = ON.tick(y, np.array([-.5, -.5]), st, record=rec, tick_index=t)
    xs = ON.unpack(y, 5)[0]
    assert xs.min() >= 9.-M.PEN_TOL
    assert min(math.hypot(*(xs[j]-xs[i])) for i in range(5) for j in range(i+1, 5))-18. >= -1e-8


def test_lemke_matches_exhaustive_search():
    g = np.random.default_rng(3)
    for _ in range(200):
        k = int(g.integers(2, 9))
        G = g.normal(size=(k, k+2)); A = G@G.T; q = g.normal(size=k)
        z1, z2 = M.DiscSystem.lcp(A, q), M.DiscSystem._lemke(A, q)
        w = A@z2+q
        assert z2 is not None and (z2 >= 0.).all() and (w >= -1e-9).all() and abs(z2@w) < 1e-8
        assert np.allclose(z1, z2, atol=1e-8)


def test_truth_friction_balances_on_the_wall():
    """Codex P2-3: a disc at rest on the top wall under u = (0.1, 0.5): truth terms must report the static friction the
    integrator used (-0.15, 0), not the free-space value."""
    st = fb_setup([[128., TOP]], [[0., 0.]], gamma=.2, mu=.15, ratio=1.5)
    tr = FB.truth(st, np.tile([.1, .5], (32, 1)))
    assert np.all(tr["states"][:, :4] == [128., TOP, 0., 0.])
    for f in range(1, 33):
        assert np.allclose(tr["terms"][f]["friction_0"], [-.15, 0.], atol=1e-15)
        assert np.allclose(tr["terms"][f]["action_0"], [.15, .75])


@pytest.mark.parametrize("sp", [1., 2.])
@pytest.mark.parametrize("ang", [0., .6])
def test_fast_pair_impact_next_to_an_approaching_wall_stays_elastic(sp, ang):
    """fix2 (Codex WALLC1-fix1 P2): body 0 touches the left wall while moving into it, body 1 hits it fast. A wall that is
    approached is not in the wall contact set and must not enter the pair impulse LCP as a plastic row (fix1 did: approach 1
    lost 2.0). The pair impulse is the pre-WALLC1 elastic exchange of the normal velocity components (equal masses), loss 0;
    the wall keeps its own mirror map afterwards."""
    R = ON.RADIUS
    n = np.array([np.cos(ang), np.sin(ang)])
    x0 = np.array([[R, 128.], [R, 128.]+2*R*n])
    v0 = np.array([[-sp, 0.], [-2*sp, -sp*np.sin(ang)]])
    st = _on_setup(x0, v0, rest=18., gamma=0.)
    y, hits, loss = ON._impulses(ON.initial(st), [("collision", (0, 1))], 2, st, False)
    dv = float((v0[1]-v0[0])@n)
    assert dv < -M.V_CONTACT and ON.RESTITUTION == 1.
    want = v0+np.outer([1., -1.], dv*n)
    assert loss == pytest.approx(0., abs=1e-12)
    assert np.allclose(y[4:8].reshape(2, 2), want, atol=1e-12, rtol=0.)
    assert [h[2] for h in hits] == ["collision"]


def test_unsolvable_joint_block_raises_runtime_error():
    """fix2 (Codex WALLC1-fix1 P3): when Lemke ends on a ray (no solution) the block raises the documented RuntimeError,
    not a ValueError from A @ None. A = -I, q = -1 (11 rows, above MAX_CONTACTS) has no complementary solution."""
    k = M.MAX_CONTACTS+1
    assert M.DiscSystem._lemke(-np.eye(k), -np.ones(k)) is None
    with pytest.raises(RuntimeError, match="no solution"):
        M.DiscSystem.lcp(-np.eye(k), -np.ones(k))

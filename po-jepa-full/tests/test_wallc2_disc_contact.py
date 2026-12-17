"""WALLC2: persistent disc-pair contact for the friction disc system M2 (physlaw.mechanics.ForcedBodies, and every scene built on
it: the V14-split puck scenes).

M2 had elastic disc-disc impacts only. A disc pressed into another one (a tilt pressing two pucks into a wall, a push into a disc
held by static friction) bounced ever lower and more often (Zeno) until the 64-events-per-substep limit raised (V14-split C4
endpoint corner, tilt_many_pucks id 30904, tick 59). Slow impacts (< V_CONTACT) of a pressed pair are now plastic and the pair
stays in a unilateral contact; static friction and the contact forces are solved together (_friction_solve: Gauss's principle with
Coulomb friction at rest). Every other impact is the old elastic map. These tests pin the new behaviour and the bit identity of
trajectories without a slow pressed pair impact (golden hashes of the pre-WALLC2 tree 5b45348, tests/data/wallc2_golden.json).
"""
import hashlib
import json
import _thread
import platform
import threading
from pathlib import Path

import numpy as np
import pytest

from po_jepa.physlaw import core, mechanics as M
from po_jepa.physlaw.core import Setup

ROOT = Path(__file__).resolve().parents[1]
FB = M.ForcedBodies()
R2 = 2*M.ForcedBodies.RADIUS


class Tilt(M.ForcedBodies):
    """forced_bodies with the V14-split C4 tilt gain (textbook_m2: G0 = 3.0)."""
    G0 = 3.0


TILT = Tilt()


class _Limit:
    """Fail instead of hanging (cross-platform: a timer thread interrupts the main thread)."""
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


def fb_setup(x0, v0, model=FB, gamma=0., mu=.3, ratio=1.5, mode="push0", **masses):
    s = model.setup(1, params={"gamma": gamma, "mu": mu, "ratio": ratio, "mode": mode, **masses})
    geo = {"n": len(x0), "x0": np.array(x0, float), "v0": np.array(v0, float)}
    return Setup(s.system, s.trajectory_id, s.params, s.meta, geo, s.appearance)


def run(setup, u, model=FB, limit=180):
    rec = {}
    with _Limit(limit):
        states = model.trajectory(setup, np.asarray(u, float), record=rec)
    return states, rec


def gap(states, i=0, j=1):
    n = (states.shape[1]-2)//4
    pos = states[:, :2*n].reshape(len(states), n, 2)
    return np.hypot(*(pos[:, j]-pos[:, i]).T)-R2


def budget_residual(model, setup, states):
    n = model.n_of(setup)
    E = model.kinetic(states, setup)
    W, D = states[:, 4*n], states[:, 4*n+1]
    return float(np.abs(E-E[0]-(W-D)).max())/model.energy_scale(states[0], setup)


# —— the reported stall (V14-split C4 endpoint corner, tilt_many_pucks 30904): state at tick 56, constant tilt ——
Y56 = [245.99514902671893, 12.041724527650231, 226.06796119480424, 10.229354154403067, 0.18279127353980812,
       0.09605985424878578, -0.09010638876612842, -0.053217994201374755, 723.0422456909479, 726.107895920026]
U56 = [0.34999997438905234, 0.00013389422209887295]


def test_reported_stall_tilt_two_pucks_into_the_right_wall():
    """Old tree: 'more than 64 events in one substep' at tick 58 (Zeno between the pucks and the wall). Now: two plastic pair
    entries, the pucks come to rest against the wall and each other, gap held at 0, no penetration."""
    s = TILT.setup(1, params={"gamma": .2, "mu": .15, "ratio": 1.5, "mode": "gravity", "m0": 2., "m1": 2.})
    st = Setup(s.system, 1, s.params, s.meta, {"n": 2, "x0": np.reshape(Y56[:4], (2, 2)), "v0": np.reshape(Y56[4:8], (2, 2))},
               s.appearance)
    y = np.array(Y56); rec = {}
    with _Limit(240):
        for t in range(56, 64):
            y = TILT.tick(y, U56, st, record=rec, tick_index=t)
    kinds = [e[1] for e in rec["events"]]
    assert kinds.count("contact_start") >= 1 and kinds.count("collision") < 40
    assert not y[4:8].any()                                                   # at rest
    x = y[:4].reshape(2, 2)
    assert abs(np.hypot(*(x[1]-x[0]))-R2) <= 1e-9 and x[0, 0] <= M.BOX-10.+M.PEN_TOL
    assert rec["disc_contact_ticks"][-1] == 63


def test_weak_push_into_a_disc_held_by_static_friction():
    """push0 drives disc 0 (a_ext 0.525 > mu_s 0.45) into disc 1 at rest; the contact force it passes on, m0 (a_ext - mu_k)
    = 0.225 < mu_s m1 = 0.45, is held by disc 1's static friction. After the plastic entry the pair slides, slows (0.525 < 2 mu_k)
    and sticks; it stays at rest with the gap at 0 and the two static frictions balance the push together."""
    st = fb_setup([[100., 128.], [120.001, 128.]], [[0., 0.], [0., 0.]], m0=1., m1=1.)
    u = np.tile([.3, 0.], (64, 1))
    states, rec = run(st, u)
    kinds = [e[1] for e in rec["events"]]
    assert kinds.count("contact_start") == 1 and "collision" not in kinds and len(kinds) < 10
    assert not states[-20:, 4:8].any()
    assert np.abs(gap(states)[-20:]).max() <= 1e-9
    tr = FB.truth(st, u)
    f0, f1 = np.array(tr["terms"][-3]["friction_0"]), np.array(tr["terms"][-3]["friction_1"])
    a0 = np.array(tr["terms"][-3]["action_0"])
    assert np.allclose(a0+f0+f1, 0., atol=1e-12)                              # contact forces are internal to the pair
    # both at rest: the split of the push between the two static frictions is statically indeterminate; any valid one has
    # |f_b| <= mu_s m_b = 0.45, and disc 1 must carry the part above disc 0's limit (0.525 - 0.45 = 0.075)
    assert np.linalg.norm(f0) <= .45+1e-12 and .075-1e-12 <= np.linalg.norm(f1) <= .45+1e-12
    assert budget_residual(FB, st, states) <= 1e-6


def test_strong_push_moves_both_discs_together():
    """The same with a_ext 0.875: disc 1 cannot hold m0 (a_ext - mu_k) = 0.575 > 0.45, so the pair moves as one (equal
    velocities, gap 0) until the wall."""
    st = fb_setup([[100., 128.], [120.001, 128.]], [[0., 0.], [0., 0.]], m0=1., m1=1.)
    states, rec = run(st, np.tile([.5, 0.], (32, 1)))
    kinds = [e[1] for e in rec["events"]]
    assert kinds.count("contact_start") == 1 and "collision" not in kinds
    v = states[5:, 4:8].reshape(-1, 2, 2)
    assert np.allclose(v[:, 0], v[:, 1], atol=1e-9) and v[-1, 0, 0] > 1.
    assert np.abs(gap(states)[5:]).max() <= 1e-9
    assert budget_residual(FB, st, states) <= 1e-6


def test_disc_slides_around_a_disc_held_by_static_friction():
    """push0 (0.525, 0.525) on disc 0 against disc 1 (mass 2, mu_s m1 = 0.9 holds the normal push): disc 1 sticks after the
    plastic entry; disc 0 slides around it for several ticks (tangential push 0.525 > mu_k 0.3) and leaves. While it slides, the
    end-of-step projection and the round-off impulses must not move the held disc: once stuck, its velocity stays exactly 0 and its
    position exactly constant (they are fixed, the friction takes the corrections)."""
    st = fb_setup([[100., 128.], [120.001, 128.]], [[0., 0.], [0., 0.]], m0=1., m1=2.)
    states, rec = run(st, np.tile([.3, .3], (32, 1)))
    kinds = [e[1] for e in rec["events"]]
    assert kinds[:3] == ["slip", "contact_start", "stick"] and rec["events"][2][2] == (1,)
    # disc 1 is knocked by the plastic entry and sticks inside tick 1; from frame 2 on it must not move at all
    assert not states[2:, 6:8].any() and (states[2:, 2:4] == states[2, 2:4]).all()
    assert set(range(0, 6)) <= set(rec["disc_contact_ticks"]) and gap(states).min() >= -1e-9 and gap(states)[-1] > 50.


def test_stop_map_removes_the_partner_approach_to_a_held_disc():
    """Friction-stop map of disc 0 while disc 1 presses on it from behind (both at 1e-9 px/tick, the stop map's resolution):
    disc 0 sticks; disc 1's normal approach to it (1e-9 after the stop) is removed by the impulse map with disc 0 fixed, so no
    round-off impact / restart cycle follows. Without this the next substep sees an approaching touching pair."""
    st = fb_setup([[120., 128.], [100., 128.]], [[1e-9, 0.], [1e-9, 0.]], mode="uniform", m0=2., m1=.5)
    y = FB.initial(st)
    out, speed, kind = FB._apply(("stop", (0,)), y, 2, st, np.array([.1, 0.]), False)
    x, v, _, D = FB.unpack(out, 2)
    assert kind == "stick" and not v[0].any() and abs(v[1, 0]) <= 1e-24 and D > 0.
    assert FB._rates(out, 2)[("collision", (0, 1))] >= -1e-24


def test_release_when_the_push_turns_away():
    """Pressed pair, then the push reverses: disc 0 leaves disc 1 (gap grows), disc 1 stays at rest, contact ticks end."""
    st = fb_setup([[100., 128.], [120.001, 128.]], [[0., 0.], [0., 0.]], m0=1., m1=1.)
    u = np.concatenate((np.tile([.3, 0.], (16, 1)), np.tile([-.5, 0.], (16, 1))))
    states, rec = run(st, u)
    assert gap(states)[-1] > 1. and not states[-1, 6:8].any()
    assert max(rec["disc_contact_ticks"]) < 24


def test_slow_unpressed_impact_stays_elastic():
    """A slow drift (0.03 px/tick) into a free disc with no force: not pressed, so the old elastic exchange."""
    st = fb_setup([[100., 128.], [120.01, 128.]], [[.03, 0.], [0., 0.]], mu=0., m0=1., m1=1.)
    states, rec = run(st, np.zeros((32, 2)))
    kinds = [e[1] for e in rec["events"]]
    assert kinds == ["collision"] and "disc_contact_ticks" not in rec
    assert states[-1, 6] == pytest.approx(.03, abs=1e-12) and states[-1, 4] == pytest.approx(0., abs=1e-12)


def test_fast_pressed_impact_stays_elastic():
    """Pressed but fast (0.3 px/tick >= V_CONTACT): elastic, the discs separate."""
    st = fb_setup([[100., 128.], [125., 128.]], [[.3, 0.], [0., 0.]], m0=1., m1=1.)
    states, rec = run(st, np.tile([.3, 0.], (32, 1)))
    pair = [e[1] for e in rec["events"] if len(e[2]) == 2 and e[1] != "wall"]
    assert pair[0] == "collision"


def test_three_puck_chain_resting_against_a_wall():
    """Three touching pucks in a row against the right wall, tilted into it (1.05 per puck > mu_s 0.225) with a tangential
    part 0.18 between mu_k 0.15 and mu_s 0.225: the wall and the two pair contacts carry the normal push through the chain (one
    joint solve), static friction the tangential part; nothing moves. Tilted along y beyond mu_s (0.3), the chain slides along the
    wall together."""
    x0 = [[206., 128.], [226., 128.], [246., 128.]]
    st = fb_setup(x0, [[0., 0.]]*3, model=TILT, gamma=.2, mu=.15, mode="gravity", m0=2., m1=.5, m2=1.)
    states, rec = run(st, np.tile([.35, .06], (32, 1)), model=TILT)
    assert np.array_equal(states[-1, :6], np.ravel(x0)) and not states[:, 6:12].any()
    assert rec["disc_contact_ticks"] == list(range(-1, 32)) and rec["wall_contact_ticks"] == list(range(-1, 32))
    states, rec = run(st, np.tile([.35, .1], (32, 1)), model=TILT)
    y = states[:, [1, 3, 5]]
    assert (np.diff(y[-1]) == 0.).all() and y[-1, 0] > 140.                    # slid up together, still a straight chain
    for i, j in ((0, 1), (1, 2)):
        assert np.abs(gap(states, i, j)).max() <= 1e-9
    assert np.abs(states[:, 4]-(M.BOX-10.)).max() <= 1e-9


def test_friction_lcp_complementarity_and_single_body_law():
    """_friction_lcp on random rows: lambda >= 0, w = J a + kappa >= 0, lambda . w = 0 within the tolerance, a = S(c); with no
    rows a resting body follows accel()'s static / slip law exactly."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, k = 3, int(rng.integers(1, 4))
        J = rng.normal(size=(k, n, 2)); kap = np.abs(rng.normal(size=k))*.1
        a_free = rng.normal(size=(n, 2)); m = rng.uniform(.5, 2., n)
        mu = np.where(rng.random(n) < .5, rng.uniform(0., 1., n), 0.)
        lam, a = M.DiscSystem._friction_lcp(J, kap, a_free, m, mu)
        w = np.einsum("cbd,bd->c", J, a)+kap
        tol = 1e-12*(1.+np.abs(a_free).max())
        assert (lam >= 0.).all() and (w >= -tol).all() and np.abs(np.minimum(lam, w)).max() <= tol
        c = a_free+np.einsum("cbd,c->bd", J, lam)/m[:, None]
        assert np.allclose(a, M.DiscSystem._shrink(c, mu)[0], atol=1e-14)
    for a_ext, stuck in (([.3, .2], True), ([.6, 0.], False)):
        lam, a = M.DiscSystem._friction_lcp(np.zeros((0, 1, 2)), np.zeros(0), np.array([a_ext]), np.ones(1), np.array([.45]))
        assert (not a.any()) == stuck


def test_friction_solve_on_a_wall_matches_wallc1():
    """A resting disc on a wall in pair contact with a free disc far from pressing: the joint solve reduces to WALLC1's wall law
    (normal part carried by the wall, static test on the tangential part)."""
    st = fb_setup([[246., 128.], [226., 128.]], [[0., 0.], [0., 0.]], mode="gravity", mu=.15, m0=1., m1=1.)
    x = st.geometry["x0"]; v = np.zeros((2, 2))
    for u, moves in (([.4, .04], False), ([.4, .2], True)):
        a = FB._friction_solve(x, v, np.array(u), st, False, ((0, 1),), ((0, 1),))[0]
        assert abs(a[0, 0]) <= 1e-12 and bool(a[0].any()) == moves and bool(a[1].any()) == moves


def test_applicability_counts_disc_contact():
    st = fb_setup([[100., 128.], [120.001, 128.]], [[0., 0.], [0., 0.]], m0=1., m1=1.)
    tr = FB.truth(st, np.tile([.3, 0.], (32, 1)))
    assert tr["disc_contact_ticks"]
    app = FB.applicability(tr, 8, 16)
    assert not app["L2"] and not app["impulse"]


def _sha(states):
    return hashlib.sha256(np.ascontiguousarray(states, dtype=np.float64).tobytes()).hexdigest()


@pytest.mark.skipif(platform.system() != "Linux", reason="golden hashes were taken on Linux (platform round-off)")
def test_old_trajectories_bit_identical():
    """M2 trajectories with elastic disc-disc impacts (and wall impacts) from the registered v1.2 / v1.3 blocks: the states equal
    the pre-WALLC2 tree bit for bit (tools/wallc2_golden.py wrote the hashes on 5b45348)."""
    gold = json.loads((ROOT/"tests/data/wallc2_golden.json").read_text())
    for row in gold["rows"]:
        st = FB.setup(row["id"], row["prand"], row["shape"])
        u = core.expand(*core.commanded("forced_bodies", row["id"], row["horizon"]), row["horizon"])
        assert _sha(FB.trajectory(st, u)) == row["sha"], row

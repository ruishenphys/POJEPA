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


# —— WALLC2 fix1 (Codex review of 397dd53) ——

def test_stop_map_leaves_a_real_impact_to_its_collision_event():
    """Codex P1-1: disc 1 arrives at 0.995 px/tick and touches disc 0 exactly when disc 0 is stopped by friction (held). The stop
    map must not resolve that impact against the held disc as a fixed body (it reflected disc 1 at -0.995 and the event list had
    only 'stick'): disc 1 keeps its velocity through the stop map, and the substep then records the elastic collision, which
    passes the momentum on as in the pre-WALLC2 code (equal masses: v0 = 0.995, v1 = 0)."""
    st = fb_setup([[120., 128.], [100., 128.]], [[1e-9, 0.], [.995, 0.]], mode="uniform", m0=1., m1=1.)
    y = FB.initial(st)
    out, _, kind = FB._apply(("stop", (0,)), y, 2, st, np.array([.1, 0.]), False)
    v = FB.unpack(out, 2)[1]
    assert kind == "stick" and not v[0].any() and v[1, 0] == .995
    events = []
    end = FB.substep(out, np.array([.1, 0.]), 1/64, st, False, 0., events)
    assert events[0][1:3] == ("collision", (0, 1))
    v = FB.unpack(end, 2)[1]
    assert v[0, 0] > .99 and abs(v[1, 0]) < 1e-2


def test_unpressed_touch_keeps_the_pre_wallc2_path_bit_for_bit():
    """Codex P1-2: a touching pair with a round-off approach (1e-9 <= ACTIVE_RATE) and fast tangential motion that is not pressed
    (d'' = +0.1) must take the old elastic event path: same events and a bit-identical state as with DISC_CONTACT off (the
    pre-WALLC2 operations)."""
    class Off(M.ForcedBodies):
        DISC_CONTACT = False
    off = Off()
    st = fb_setup([[100., 100.], [120., 100.]], [[0., 0.], [-1e-9, 4.]], mu=0., mode="uniform", m0=1., m1=.5)
    outs = []
    for model in (FB, off):
        y = model.pack(np.array([[100., 100.], [120., 100.]]), np.array([[0., 0.], [-1e-9, 4.]]), 0., 0.)
        events = []
        outs.append((model.substep(y, np.array([-.7, 1.])/model.F0, 1/64, st, False, 0., events), events))
    (a, ea), (b, eb) = outs
    assert ea == eb and ea[0][1] == "collision" and np.array_equal(a, b)


def test_resting_touching_pucks_without_a_push_stay_put():
    """The contact set keeps a touching pair with d'' = 0 (resting pucks, no push): zero action between pushes must not turn it into
    an unmodelled resting contact."""
    st = fb_setup([[100., 128.], [120., 128.]], [[0., 0.], [0., 0.]], m0=1., m1=1.)
    u = np.concatenate((np.tile([.3, 0.], (8, 1)), np.zeros((8, 2)), np.tile([.3, 0.], (16, 1))))
    states, rec = run(st, u)
    assert np.abs(gap(states)).max() <= 1e-9 and not states[:, 4:8].any()


def test_snap_never_opens_a_contact_row():
    """Codex P2-1: after the stick snap (a body with |c_b| <= mu_b (1 + STICK_TOL) is set to rest) the contact rows must still hold,
    J a + kappa >= -tol; otherwise the snapped bodies are held and the rest re-solved. The first case opened its row by 4.7e-10
    (4700 tol) before the fix. Then a sweep of random problems: before fix1 about 0.4 % opened a row and 0.16 % did not converge
    (Armijo with an absolute round-off allowance cycled; the plain Newton step stalled on rows of stuck bodies)."""
    nrm = np.array([0.629653680876821, 0.7768759503024085])
    J = np.array([[nrm, -nrm]])
    a_free = np.array([[0.3868003756272893, 0.30312156373938953], [0.17334569236780265, 0.352236241162913]])
    m = np.array([1.1280700320022379, 1.3008453320407036])
    mu = np.array([0.4914236591000499, 0.3925800531387922])
    cases = [(J, np.zeros(1), a_free, m, mu)]
    # a four-disc problem on which the minimum-norm Newton step crept (rows of stuck bodies: H = 0, psi linear in kappa)
    J4 = np.zeros((4, 4, 2))
    for c, (i, j, e) in enumerate(((2, 3, (0.3536319768404435, 0.935384640111179)),
                                   (1, 3, (0.9502311306981769, -0.3115458204695807)),
                                   (0, 2, (0.9800398231590166, -0.19880127017311375)),
                                   (0, 3, (0.7891392093555579, -0.6142143829785207)))):
        J4[c, i], J4[c, j] = e, -np.asarray(e)
    cases.append((J4, np.array([0., 0.12131607004841855, 0.4476228494850531, 0.]),
                   np.array([[-0.07875139754899754, 0.05865339308594307], [-0.14965851975409344, 0.10062852618307092],
                             [-0.16759962265950665, 0.14426671546702635], [0.5127490715141338, -0.0917766044711162]]),
                   np.array([1.2185614559828684, 0.8370233445532478, 0.9039592515203785, 2.098912168391998]),
                   np.array([0.14276419806223847, 0.26060293180350863, 0.3369212132583028, 0.31279936569621686])))
    rng = np.random.default_rng(3)
    for _ in range(4000):              # 2-4 discs, 1-4 contact rows, 30 % of the bodies moving (mu = 0), 40 % at the stick threshold
        n = int(rng.integers(2, 5)); allp = [(i, j) for i in range(n) for j in range(i+1, n)]
        k = int(rng.integers(1, min(len(allp), 4)+1)); pairs = [allp[q] for q in rng.choice(len(allp), k, replace=False)]
        J = np.zeros((k, n, 2))
        for c, (i, j) in enumerate(pairs):
            t = rng.uniform(0, 2*np.pi); e = np.array([np.cos(t), np.sin(t)]); J[c, i], J[c, j] = -e, e
        m = rng.uniform(.3, 3., n); mu = np.where(rng.random(n) < .7, rng.uniform(.05, .5, n), 0.)
        d = rng.normal(size=(n, 2)); d /= np.hypot(d[:, 0], d[:, 1])[:, None]
        sc = mu*(1+rng.uniform(-2e-9, 2e-9, n)) if rng.random() < .4 else rng.uniform(0, 2, n)*np.maximum(mu, .2)
        kap = np.where(rng.random(k) < .5, rng.uniform(0, .5, k), 0.)
        cases.append((J, kap, d*sc[:, None], m, mu))
    for J, kap, a_free, m, mu in cases:
        lam, a = M.DiscSystem._friction_lcp(J, kap, a_free, m, mu)
        tol = 1e-13*(1.+np.abs(a_free).max()+np.abs(kap).max())
        w = np.einsum("cbd,bd->c", J, a)+kap
        assert (w >= -tol).all() and (lam >= 0.).all() and float(np.abs(lam*np.maximum(w, 0.)).max()) <= 1e-9


def test_plastic_entry_records_every_pair_of_the_joint_impulse():
    """Codex P2-2: a slow pressed impact of disc 0 on disc 1, which touches disc 2 (resting in a row): the joint plastic impulse
    acts on both pairs; the event list records both, (0, 1) contact_start and (1, 2) contact_impulse, and the loss is in D."""
    st = fb_setup([[100., 128.], [120.001, 128.], [140.001, 128.]], [[0., 0.]]*3, mu=.05, m0=1., m1=1., m2=1.)
    y = FB.initial(st)
    x, v, W, D = FB.unpack(y, 3)
    v = np.array([[.02, 0.], [0., 0.], [0., 0.]]); x = x.copy(); x[0, 0] = 100.001
    y = FB.pack(x, v, W, D)
    events = []
    out = FB.substep(y, np.array([.5, 0.]), 1/64, st, False, 0., events)
    kinds = [(e[1], e[2]) for e in events]
    assert ("contact_start", (0, 1)) in kinds and ("contact_impulse", (1, 2)) in kinds
    assert FB.unpack(out, 3)[3] > 0.


class _Off(M.ForcedBodies):
    """forced_bodies with the WALLC2 disc contact off: the pre-WALLC2 (WALLC1) operations."""
    DISC_CONTACT = False


def _codex_setup(**params):
    m = core.model("forced_bodies")
    s = next(m.setup(t) for t in range(200) if m.setup(t).geometry["n"] == 2)
    return Setup(s.system, s.trajectory_id, {**s.params, **params}, s.meta, s.geometry, s.appearance)


def test_codex_p1_1_stop_map_input_matches_the_baseline():
    """Codex P1-1 input (disc 0 stopped by friction 1e-10 px from disc 1, which arrives at 1 px/tick; no action): events and state
    bit-identical to the pre-WALLC2 operations (stick, then the elastic collision: v0 = 0.9953125..., v1 = 0)."""
    st = _codex_setup(gamma=0., mu=.3, ratio=1.5, mode="uniform", m0=1., m1=1.)
    outs = []
    for model in (FB, _Off()):
        y = model.pack(np.array([[120+1e-10, 128.], [100., 128.]]), np.array([[1e-10, 0.], [1., 0.]]), 0., 0.)
        events = []
        outs.append((model.substep(y, np.zeros(2), 1/64, st, False, 0., events), events))
    (a, ea), (b, eb) = outs
    assert [e[1:3] for e in ea] == [("stick", (0,)), ("collision", (0, 1))] and ea == eb and np.array_equal(a, b)


def test_codex_p1_2_glancing_input_matches_the_baseline():
    """Codex P1-2 input (unpressed glancing touch, d'' = +0.1, u = (-0.4, 0.4)): events and state bit-identical to the pre-WALLC2
    operations (the old elastic collision; before fix1 a plastic contact_start, state off by 6.7e-10)."""
    st = _codex_setup(gamma=0., mu=0., ratio=1.5, mode="uniform", m0=1., m1=.5)
    outs = []
    for model in (FB, _Off()):
        y = model.pack(np.array([[100., 100.], [120., 100.]]), np.array([[0., 0.], [-1e-9, 4.]]), 0., 0.)
        events = []
        outs.append((model.substep(y, np.array([-.4, .4]), 1/64, st, False, 0., events), events))
    (a, ea), (b, eb) = outs
    assert ea[0][1] == "collision" and ea == eb and np.array_equal(a, b)


def test_stop_map_rows_are_the_persistent_contacts_only():
    """fix1 (P1-1): disc 0 is pressed into disc 2 (push0) and stops there by friction while disc 1 touches it from behind at
    1 px/tick. The stop map's closing impulse runs over the persistent contact (0, 2) only: disc 1 keeps its velocity (its real
    impact follows as a collision event), it is not reflected off the held disc 0."""
    st = fb_setup([[120., 128.], [100., 128.], [140., 128.]], [[1e-9, 0.], [1., 0.], [0., 0.]], m0=1., m1=1., m2=3.)
    y = FB.initial(st)
    u = np.array([.3, 0.])
    assert FB._active(y, 3, u, st, False) == ((0, 2),)
    out, _, kind = FB._apply(("stop", (0,)), y, 3, st, u, False)
    v = FB.unpack(out, 3)[1]
    assert kind == "stick" and not v[0].any() and v[1, 0] == 1.


def test_closing_impulse_with_a_held_body_skips_a_real_impact():
    """fix1 (P1-1, the contact-set closing impulse): disc 0 closes on disc 2 at 1e-10 px/tick (a round-off approach inside the
    contact set) while disc 2 is held by static friction and disc 1 touches disc 2 from the other side at 1 px/tick. The closing
    impulse (disc 2 fixed) must not include the pair (1, 2): disc 1 is not reflected off the held disc; its impact is the elastic
    collision event."""
    st = fb_setup([[120., 128.], [160., 128.], [140., 128.]], [[1e-10, 0.], [-1., 0.], [0., 0.]], m0=1., m1=1., m2=3.)
    y = FB.initial(st)
    u = np.array([.3, 0.])
    assert FB._active(y, 3, u, st, False) == ((0, 2),) and FB._stuck(y, u, st, False, ((0, 2),), ()) == (2,)
    events = []
    out = FB.substep(y, u, 1/64, st, False, 0., events)
    assert ("collision", (1, 2)) in [e[1:3] for e in events]
    assert FB.unpack(out, 3)[1][1, 0] < .5


# —— WALLC2 fix2 (Codex review of fcc87391) ——

def test_codex_fix1_p2_unpressed_touch_within_the_old_threshold_matches_the_baseline():
    """Codex fix1 P2 input: an unpressed touch with d'' = +5e-10 (below the fix1 RELEASE_ACC 1e-9, lambda = 0) approaching at
    1e-9 was still in the contact set and closed plastically. With RELEASE_ACC at the solve's round-off (1e-12) it takes the
    pre-WALLC2 path: events and state bit-identical to DISC_CONTACT off, and so for d'' from 1e-8 down to 2e-12 at four rates."""
    st = _codex_setup(gamma=0., mu=0., ratio=1.5, mode="uniform", m0=1., m1=.5)
    for dd in (5e-10, 1e-8, 1e-10, 2e-12):
        for eps in (1e-9, 1e-10, 0., -1e-10):
            outs = []
            for model in (FB, _Off()):
                x = np.array([[100., 100.], [120., 100.]]); v = np.array([[0., 0.], [-eps, 4.]])
                events = []
                outs.append((model.substep(model.pack(x, v, 0., 0.), np.array([-(.8-dd)/1.75, 0.]), 1/64, st, False, 0., events),
                             events))
            (a, ea), (b, eb) = outs
            assert ea == eb and np.array_equal(a, b), (dd, eps)


def test_scan_spy_records_the_contact_set_closing_impulse():
    """Codex fix1 P3 input: a slow pressed approach inside the contact set is closed by _impact directly from substep (not through
    _event); the scan spy records it as a slow impact (and the plastic entry through _event once)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("disc_contact_scan", ROOT/"tools"/"disc_contact_scan.py")
    scan = importlib.util.module_from_spec(spec); spec.loader.exec_module(scan)
    st = fb_setup([[100., 128.], [120., 128.]], [[1e-9, 0.], [0., 0.]], mu=.3, m0=1., m1=1.)
    slow = []
    restore = scan._slow_spy(M, slow)
    try:
        events = []
        FB.substep(FB.initial(st), np.array([.3, 0.]), 1/64, st, False, 0., events)
    finally:
        restore()
    assert ("contact_start", (0, 1)) in [e[1:3] for e in events]
    assert len(slow) == 1 and slow[0]["pair"] == [0, 1] and abs(slow[0]["speed"]-1e-9) < 1e-15


# —— WALLC2 fix3 (Codex review of a44185e3) ——

def test_snap_keeps_a_pressed_pair_at_the_stick_threshold():
    """Codex fix2 P2-1 input: push0 at the stick threshold (a_ext = 0.45 + 1e-10 against mu_s 0.45) into a disc sliding sideways
    at 1e-6. The stick snap left the pressed row (lambda = 5e-11) separating at d'' = 5e-11 > RELEASE_ACC, the pair fell out of
    the contact set and the substep raised 'resting contact ... is not modelled'. Now the snap keeps complementarity (else the
    snapped bodies are held and the rest re-solved): disc 1 sticks, as with fcc87391."""
    st = fb_setup([[100., 128.], [120., 128.]], [[0., 0.], [0., 1e-6]], mu=.3, ratio=1.5, mode="push0", m0=1., m1=1.)
    events = []
    out = FB.substep(FB.initial(st), np.array([(.45+1e-10)/1.75, 0.]), 1/64, st, False, 0., events)
    assert [e[1:3] for e in events] == [("stick", (1,))] and not FB.unpack(out, 2)[1].any()


def test_joint_impulse_keeps_an_unpressed_neighbour_elastic():
    """Codex fix2 P2-2 input: discs 0-1-2 in a row (masses 0.5, 1, 0.5), uniform push; pair (0, 1) is pressed (lambda 0.175), pair
    (1, 2) is not (d'' = 0.35) but approaches. The joint impulse of the contact set (approach 1e-9) and of a plastic entry
    (approach 0.02) treats (1, 2) elastically: it is recorded as a collision, never as contact_start, and only the plastic
    row's loss enters D."""
    st = fb_setup([[100., 128.], [120., 128.], [140., 128.]], [[1e-9, 0.], [0., 0.], [-1e-9, 0.]], mu=0., mode="uniform",
                  m0=.5, m1=1., m2=.5)
    for sc in (1., 2e7):
        x, v, W, D = FB.unpack(FB.initial(st), 3)
        events = []
        out = FB.substep(FB.pack(x, v*sc, W, D), np.array([.3, 0.]), 1/64, st, False, 0., events)
        kinds = [e[1:3] for e in events]
        assert ("contact_start", (0, 1)) in kinds and ("collision", (1, 2)) in kinds and ("contact_start", (1, 2)) not in kinds
        m = np.array([.5, 1., .5]); u0 = 1e-9*sc
        # joint Newton impulse, rows g1 = v1-v0 (e=0), g2 = v2-v1 (e=1), both from -u0: 3P1-P2 = u0, 3P2-P1 = 2u0 -> P1 = 5u0/8,
        # P2 = 7u0/8, v' = (-u0/4, -u0/4, 3u0/4), KE 1/2 u0^2 -> 3/16 u0^2, loss 5/16 u0^2 (all-plastic would lose 1/2 u0^2)
        assert abs(FB.unpack(out, 3)[3]-5/16*u0**2) <= 1e-6*u0**2


def test_scan_spy_records_every_pair_of_a_joint_impulse():
    """Codex fix2 P3: the spy records the pairs that a joint impulse actually hits, on the direct contact-set path (_impact) and on
    the plastic entry (_event -> _impact), not only the entry keys."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("disc_contact_scan", ROOT/"tools"/"disc_contact_scan.py")
    scan = importlib.util.module_from_spec(spec); spec.loader.exec_module(scan)
    st = fb_setup([[100., 128.], [120., 128.], [140., 128.]], [[1e-9, 0.], [0., 0.], [-1e-9, 0.]], mu=0., mode="uniform",
                  m0=.5, m1=1., m2=.5)
    for sc in (1., 2e7):
        x, v, W, D = FB.unpack(FB.initial(st), 3)
        y = FB.pack(x, v*sc, W, D)
        slow = []
        restore = scan._slow_spy(M, slow)
        try:
            FB.substep(y, np.array([.3, 0.]), 1/64, st, False, 0., [])
        finally:
            restore()
        assert sorted(tuple(r["pair"]) for r in slow) == [(0, 1), (1, 2)], (sc, slow)


def test_snap_checks_every_force_row_not_a_global_bound():
    """Codex fix3 P2-1 input: two contact rows with forces 5e-11 and 3e-7. The global product bound let the small-force row
    separate by 5e-11 after the snap (> RELEASE_ACC), so the pressed pair left the contact set ('resting contact ... not
    modelled'). Per-row check: the snap is re-solved, both pairs stay, every disc ends at rest."""
    st = fb_setup([[100., 80.], [120., 80.], [100., 160.], [120., 160.]], [[0., 0.], [0., 1e-6], [-1e-10, 1e-4], [1e-10, 1e-4]],
                  gamma=0., mu=.3, ratio=1.5, mode="push0", m0=1., m1=1., m2=1., m3=1.)
    events = []
    out = FB.substep(FB.initial(st), np.array([(.45+1e-10)/1.75, 0.]), 1/64, st, False, 0., events)
    assert [e[1:3] for e in events] == [("stick", (1,)), ("stick", (2,)), ("stick", (3,))]
    assert not FB.unpack(out, 4)[1].any()


def test_two_pressed_slow_impacts_at_one_instant_are_both_plastic():
    """Codex fix3 P2-2 input: discs 0-1-2 (masses 0.5, 1, 2) meet at 0.02 px/tick from both sides under a uniform push; both
    pairs are pressed. The second pair is not yet in the contact set but is pressed and slow, so both rows are plastic: all
    three discs move at the common momentum velocity -0.03/3.5 and D = 0.0005 - 0.5*3.5*(0.03/3.5)^2. Same on the closing
    branch (pair (0, 1) already in the set, (1, 2) arriving at 0.02)."""
    st = fb_setup([[100., 128.], [120., 128.], [140., 128.]], [[.02, 0.], [0., 0.], [-.02, 0.]], gamma=0., mu=0., mode="uniform",
                  m0=.5, m1=1., m2=2.)
    u = np.array([.3, 0.]); events = []
    out = FB._event(("collision", (0, 1)), FB.initial(st), 3, st, u, False, 0., events, [0], None)
    assert [e[1:3] for e in events] == [("contact_start", (0, 1)), ("contact_start", (1, 2))]
    _, v, _, D = FB.unpack(out, 3)
    assert np.allclose(v[:, 0], -.03/3.5, rtol=0., atol=1e-15) and not v[:, 1].any()
    assert abs(D-(.0005-.5*3.5*(.03/3.5)**2)) <= 1e-15
    ya, _, kind = FB._apply(("collision", (0, 1)), FB.initial(st), 3, st, u, False)      # the direct path: same impulse
    assert kind == "contact_start" and np.array_equal(FB.unpack(ya, 3)[1], FB.unpack(out, 3)[1])
    x, v, W, D = FB.unpack(FB.initial(st), 3); v[:] = [[1e-9, 0.], [0., 0.], [-.02, 0.]]; events = []
    FB.substep(FB.pack(x, v, W, D), u, 1/64, st, False, 0., events)
    kinds = [e[1:3] for e in events]
    assert ("contact_start", (1, 2)) in kinds and ("collision", (1, 2)) not in kinds, kinds


def test_scan_spy_keeps_the_other_pairs_of_a_direct_apply():
    """Codex fix3 P3: a direct _apply of a plastic entry records its entry pair once (with "pressed") and the other pair of the
    joint impulse (path "impulses")."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("disc_contact_scan", ROOT/"tools"/"disc_contact_scan.py")
    scan = importlib.util.module_from_spec(spec); spec.loader.exec_module(scan)
    st = fb_setup([[100., 128.], [120., 128.], [140., 128.]], [[.02, 0.], [0., 0.], [-.02, 0.]], gamma=0., mu=0., mode="uniform",
                  m0=.5, m1=1., m2=.5)
    slow = []
    restore = scan._slow_spy(M, slow)
    try:
        FB._apply(("collision", (0, 1)), FB.initial(st), 3, st, np.array([.3, 0.]), False)
    finally:
        restore()
    assert [(tuple(r["pair"]), r.get("path")) for r in slow] == [((0, 1), None), ((1, 2), "impulses")]


@pytest.mark.parametrize("case", [
    # Codex fix4 P2: force 1.875e-13 < the solve tolerance (2.2e-13); the snap opened the row by 1.1e-12 > RELEASE_ACC
    dict(sp=3., g=.3, m1=.6, mu=.3, du=1.3e-12, vy=4e-6),
    # force-row release: with the snap accepted (force > tol, w <= tol) d'' was 1e-12..tol and the pair was released
    dict(sp=30., g=.3253294613040683, m1=.6589614223205944, mu=.3, du=1.6551546178233167e-12, vy=1.328888538404182e-06),
    dict(sp=100., g=.382362004190901, m1=1.458510374252371, mu=.3, du=8.764602760039205e-12, vy=4.011335670784675e-07),
])
def test_a_pair_with_a_contact_force_is_never_released(case):
    """Codex fix4 P2 and its family (disc 1 creeping tangentially past disc 0, which is pushed at its stick threshold; disc 2
    passes far away): a pair that carries a contact force (lambda > 0) stays in the contact set, and the snap is checked on
    every force row, so the substep completes (WALLC1 raises 'resting contact ... not modelled' on every one of them)."""
    c = case
    st = fb_setup([[100., 80.], [120., 80.], [100., 180.]], [[0., 0.], [0., c["vy"]], [c["sp"], 0.]], gamma=c["g"], mu=c["mu"],
                  ratio=1.5, mode="push0", m0=1., m1=c["m1"], m2=1.)
    events = []
    FB.substep(FB.initial(st), np.array([(.45*c["mu"]/.3+c["du"])/1.75, 0.]), 1/64, st, False, 0., events)
    assert ("stick", (1,)) in [e[1:3] for e in events]


def test_friction_solve_returns_closed_force_rows_after_the_snap(monkeypatch):
    """Codex fix4 P2: every solve on the Codex input returns w <= tol on every row with lambda > 0 (the snap is checked on all
    force rows, not only on those above tol)."""
    from po_jepa.physlaw.mechanics import DiscSystem
    orig = DiscSystem._friction_lcp
    seen = []

    def spy(J, kap, a_free, m, mu, max_iter=200):
        lam, a = orig(J, kap, a_free, m, mu, max_iter)
        tol = 1e-13*(1.+float(np.abs(np.asarray(a_free)).max())+float(np.abs(np.asarray(kap)).max(initial=0.)))
        w = np.einsum("cbd,bd->c", J, a)+kap
        seen.append(bool((w[lam > 0.] <= tol).all()))
        return lam, a
    monkeypatch.setattr(DiscSystem, "_friction_lcp", staticmethod(spy))
    st = fb_setup([[100., 80.], [120., 80.], [100., 180.]], [[0., 0.], [0., 4e-6], [3., 0.]], gamma=.3, mu=.3, ratio=1.5,
                  mode="push0", m0=1., m1=.6, m2=1.)
    FB.substep(FB.initial(st), np.array([(.45+1.3e-12)/1.75, 0.]), 1/64, st, False, 0., [])
    assert seen and all(seen)

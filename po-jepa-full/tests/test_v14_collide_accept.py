"""V14-collide-table: post-generation acceptance (Jerry 2026-12-17 16:03 UTC, learnability.AcceptRule) on the two rows.
M3: UnequalCollisions("v1.4").accept / segment_failures / retry streams. Bouncing balls: the SceneModel of
tools/v14_collide_accept.py (production tick, initial_from + pre-run, v1.4 box, wall reason)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

from po_jepa import second_order as SO
from po_jepa.physlaw import collisions as C, core, learnability as LN

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import v14_collide_accept as A  # noqa: E402

IDS = range(36000, 36040)


def _digest(M, tids):
    h = hashlib.sha256()
    for tid in tids:
        st = M.setup(tid)
        h.update(st.geometry["x0"].tobytes()); h.update(st.geometry["v0"].tobytes())
        h.update(M.actions(tid).tobytes()); h.update(np.asarray(M.initial(st)).tobytes())
        h.update(repr(sorted(st.params.items())).encode())
    return h.hexdigest()


def _ref_failures(M, tid, sigma, after=16):
    """Independent: the whole counterfactual trajectory from tick 0 with the segment zeroed (identical before it)."""
    st = M.setup(tid); p = M.plan(tid); u = p["u"]; H = len(u)
    X = M.trajectory(st, u); n = M.n_of(st)
    fail, cut, nf, nc, peaks = [], 0, 0, 0, []
    for seg in p["prefix"]+p["suffix"]:
        if not (seg.end > seg.start and any(seg.value)):
            continue
        a, b = seg.start, seg.end
        uz = u.copy(); uz[a:b] = 0.
        Z = M.trajectory(st, uz)
        w = min(b+after, H)
        d = max(np.linalg.norm((X[t+1, :2*n]-Z[t+1, :2*n]).reshape(n, 2), axis=1).max() for t in range(a+1, w+1))
        peaks.append(d)
        if b+after <= H:
            nf += 1
            if d < 3*sigma:
                fail.append((a, b))
        else:
            nc += 1
            cut += d < 3*sigma
    return fail, cut, nf, nc, peaks


def _segs(M, tid):
    p = M.plan(tid)
    return [(s.start, s.end) for s in p["prefix"]+p["suffix"] if s.end > s.start and any(s.value)]


# ———————————————— M3 ————————————————
def test_m3_attempt0_bit_identical():
    ref = _digest(C.UnequalCollisions(protocol="v1.4"), IDS)
    M = C.UnequalCollisions(protocol="v1.4")
    for tid in IDS:
        assert M.accept(tid)["attempt"] == 0               # the registered floors pass every segment of these ids
        assert M.setup(tid).meta["attempt"] == 0
    assert _digest(M, IDS) == ref


def test_m3_segment_failures_match_reference():
    M = C.UnequalCollisions(protocol="v1.4")
    seen_fail = seen_cut = 0
    for tid in range(36000, 36016):
        got = M.segment_failures(tid, sigma=6.)
        fail, cut, nf, nc, peaks = _ref_failures(M, tid, 6.)
        assert [(a, b) for a, b, _ in got["fail"]] == fail
        allf = M.segment_failures(tid, sigma=1e4)["fail"]                 # every full segment, with its peak
        full = [(a, b, p) for (a, b), p in zip(_segs(M, tid), peaks) if b+16 <= 64]
        assert [x[:2] for x in allf] == [x[:2] for x in full]
        np.testing.assert_allclose([x[2] for x in allf], [x[2] for x in full], rtol=1e-12, atol=1e-9)
        assert (got["cut_fail"], got["n_full"], got["n_cut"]) == (cut, nf, nc)
        seen_fail += len(fail); seen_cut += nc
    assert seen_fail and seen_cut                           # both kinds occur at this line
    # a segment ending exactly 16 ticks before the clip end is a full window
    M = C.UnequalCollisions(protocol="v1.4")
    tid = next(t for t in range(36000, 37000) if any(b == 48 for _, b in _segs(M, t)))
    got = M.segment_failures(tid, sigma=1e4)
    assert 48 in [b for _, b, _ in got["fail"]] and got["n_full"] == sum(b <= 48 for _, b in _segs(M, tid))


def test_m3_retry_redraws_everything_but_the_class():
    M0 = C.UnequalCollisions(protocol="v1.4")
    M = C.UnequalCollisions(protocol="v1.4")
    rule = LN.AcceptRule(sigma=6.)
    retried = 0
    for tid in IDS:
        r = M.accept(tid, rule)
        a = r["attempt"]
        assert [x for x, _ in r["rejected"]] == list(range(a))
        if not a:
            continue
        retried += 1
        st0, st = M0.setup(tid), M.setup(tid)
        p0, p = M0.plan(tid), M.plan(tid)
        assert p["cls"] == p0["cls"] and st.meta["attempt"] == a
        assert not np.array_equal(p["u"], p0["u"])
        assert not np.array_equal(st.geometry["x0"], st0.geometry["x0"])
        assert st.params != st0.params                      # coefficients redrawn (no worlds)
        assert not M.segment_failures(tid, 6.)["fail"]      # the accepted attempt passes
        for b, fails in r["rejected"]:                      # every rejected attempt really failed
            M._attempt[tid] = b
            assert [x[:2] for x in M.segment_failures(tid, 6.)["fail"]] == [x[:2] for x in fails] and fails
        M._attempt[tid] = a
        # the retry streams follow learnability.retry_entropy
        for stream in (core.STREAM_INIT, core.STREAM_ACTION, core.STREAM_ACTION_SUFFIX, core.STREAM_PARAM):
            want = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                LN.retry_entropy(core.entropy(M.name, tid, stream), a)))).random(3)
            np.testing.assert_array_equal(M._rng(tid, stream).random(3), want)
    assert retried >= 2


def test_m3_accept_limits():
    with pytest.raises(ValueError):
        C.UnequalCollisions(protocol="v1.3").accept(36000)
    M = C.UnequalCollisions(protocol="v1.4")
    tid = next(t for t in IDS if M.segment_failures(t)["n_full"])
    with pytest.raises(RuntimeError):
        M.accept(tid, LN.AcceptRule(sigma=1e4, max_attempts=2))


# ———————————————— bouncing balls ————————————————
@pytest.fixture(scope="module")
def bb():
    return A.bb_model()


def test_bb_model_is_the_production_model(bb):
    B = SO.BouncingBalls.v14()
    for tid in range(4):
        p = bb.draw_params(LN.rng(1, tid), None)
        assert p["n"] == 3
        q_prev, q0 = B.start(tid, p)                        # the generator's own initial state and pre-run
        np.testing.assert_array_equal(bb.initial(SO.rng("bouncing_balls", tid, 0), p), q0)
        u = LN.rng(2, tid).uniform(-.5, .5, (32, 2))
        X = LN.rollout(bb, q0[None], u[None, :6], LN.stack([p]))[0]
        np.testing.assert_array_equal(X, B.advance(q0, u, p, 0, 6))
        np.testing.assert_allclose(bb.positions(X)[:, 1], 48.*X[:, 2:4])


def test_bb_box_and_corner(bb):
    g = LN.rng(3)
    for _ in range(50):
        c = bb.draw_params(g, bb.corner)
        assert c["drive"] == pytest.approx(1.) and c["drag"] == pytest.approx(.15) and c["restitution"] == pytest.approx(.6)
        p = bb.draw_params(g, None)
        assert 1. <= p["drive"] <= 2.5 and 0. <= p["drag"] <= .15 and .6 <= p["restitution"] <= .95


def test_bb_wall_reason():
    lim = SO.BouncingBalls.W-SO.BouncingBalls.R
    X = np.zeros((10, 12)); U = np.zeros((9, 2))
    X[3, 0] = lim; U[3] = (.4, .1)
    assert A.bb_wall(None, None, X, U, 3, 4) == "wall"
    assert A.bb_wall(None, None, X, U, 2, 3) is None          # the tick before: ball in the middle
    U[3] = (-.4, .1)
    assert A.bb_wall(None, None, X, U, 3, 4) is None          # pushed away from the wall
    X[3, 0], X[3, 1] = 0., -lim; U[3] = (0., -.3)
    assert A.bb_wall(None, None, X, U, 3, 4) == "wall"
    r = A.bb_rule()
    assert r.exempt is A.bb_wall and r.exempt_rejects and r.sigma == LN.SIGMA_PX

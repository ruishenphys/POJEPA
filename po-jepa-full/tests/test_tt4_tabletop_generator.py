"""TT4: tabletop action generator and ood_mass friction (Jerry 2026-12-17 12:20 UTC, option A; docs/segments/TT4.md).

SEEK_PROB 0.5 -> 0.9 (share of non-zero segments that seek an object), pusher force cap 2 N kept, segment lengths
{1, 4, 8} kept; ood_mass: the r = 4 object's mu is its training draw mapped affinely from [0.1, 0.5] onto [0.1, 0.25],
so mu m g <= 1.96 N stays below the 2 N cap. Sampling and action tests need only numpy; the push test needs mujoco and is
skipped without it (Codex TT4 P3)."""
import dataclasses
import os
import pathlib
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from po_jepa import tabletop as tt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_constants():
    assert tt.SEEK_PROB == .9
    assert tt.MU_OOD_MASS_HEAVY == (.1, .25) and tt.MU_TRAIN == (.1, .5)
    assert (tt.PUSHER_FORCE, tt.MASS_RATIO_OOD, tt.MASS_UNIT) == (2., 4., .2)
    # the heaviest ood_mass object at its largest mu slides under the force cap along one axis
    assert tt.MU_OOD_MASS_HEAVY[1]*tt.MASS_UNIT*tt.MASS_RATIO_OOD*tt.GRAVITY <= tt.PUSHER_FORCE


def test_heavy_mu_is_the_affine_image_of_the_train_draw():
    assert tt._heavy_mu(.1) == pytest.approx(.1, abs=1e-15) and tt._heavy_mu(.5) == pytest.approx(.25, abs=1e-15)
    assert tt._heavy_mu(.3) == pytest.approx(.175, abs=1e-15)
    xs = np.linspace(.1, .5, 41)
    ys = np.array([tt._heavy_mu(x) for x in xs])
    assert np.all(np.diff(ys) > 0) and np.allclose(np.diff(ys), np.diff(ys)[0])


def test_ood_mass_heavy_object_mu_range_and_pairing():
    """per id: the r = 4 object is the only one whose mass or mu differs from the train scene; its mu is the mapped
    train mu; the others keep theirs (still in [0.1, 0.5]); over 300 ids the heavy mu covers [0.1, 0.25]."""
    heavy_mu = []
    for tid in range(1700, 2000):
        a, b = tt.sample_env(tid, "train"), tt.sample_env(tid, "ood_mass")
        h = int(np.argmax([o.mass for o in b.objects]))
        assert b.objects[h].mass == pytest.approx(.8, abs=1e-12)
        for k, (x, y) in enumerate(zip(a.objects, b.objects)):
            if k == h:
                assert y.mu == tt._heavy_mu(x.mu) and .1 <= y.mu <= .25
            else:
                assert (x.mass, x.mu) == (y.mass, y.mu) and .1 <= y.mu <= .5
        heavy_mu.append(b.objects[h].mu)
    heavy_mu = np.array(heavy_mu)
    assert heavy_mu.min() < .11 and heavy_mu.max() > .24
    assert abs(np.mean(heavy_mu < .175)-.5) < .1                      # uniform: half below the midpoint


def test_other_families_keep_their_friction():
    for tid in range(0, 200, 7):
        a = tt.sample_env(tid, "train")
        for fam in ("ood_pair", "ood_count"):
            e = tt.sample_env(tid, fam)
            assert all(.1 <= o.mu <= .5 for o in e.objects)
        assert [o.mu for o in tt.sample_env(tid, "ood_count").objects[:a.n]] == [o.mu for o in a.objects]
        assert all(.02 <= o.mu <= .06 for o in tt.sample_env(tid, "ood_friction").objects)


def _classify(tid, env):
    """replays stream 1 without SEEK_PROB: a non-zero segment is random iff its value is the drawn uniform value; every
    other non-zero segment must be the open-loop seek command, recomputed here from the spec (Codex TT4 P2-4): aim from the
    open-loop pusher position at the drawn object's initial centre pushed through by 0.1 m, reaching it at the segment
    end (speed 0.8 m/s per unit, 0.125 s ticks), clipped to [-0.5, 0.5] per axis."""
    starts, ends, values = tt.default_segments(tid, env)
    g = tt.rng(tid, tt.STREAM_ACTIONS)
    p = np.array(env.pusher, dtype=np.float64)
    kinds = []
    for a, b, v in zip(starts, ends, values):
        length = int(g.choice([1, 4, 8])); zero = g.random() < .2; g.random(); j = int(g.integers(env.m))
        rand = g.uniform(-.5, .5, 2)
        assert min(a+length, 32) == b
        floor = lambda w: w*(.2/(b-a)/np.linalg.norm(w)) if 0 < np.linalg.norm(w) < .2/(b-a) else w   # TT5 minimum
        if zero:
            kinds.append("zero"); assert np.array_equal(v, [0., 0.])
        elif np.array_equal(v, floor(rand)):
            kinds.append("random")
        else:
            c = np.array(env.objects[j].pos[:2]); d = c-p
            goal = c+.1*d/max(np.linalg.norm(d), 1e-9)
            np.testing.assert_allclose(v, floor(np.clip((goal-p)/(.8*(b-a)*.125), -.5, .5)), rtol=0, atol=1e-12)
            kinds.append("seek")
        p = np.clip(p+.8*v*(b-a)*.125, -.45, .45)
    return kinds


def test_seek_share_of_non_zero_segments_is_about_0_9():
    kinds = [k for tid in range(400) for k in _classify(tid, tt.sample_env(tid)) if k != "zero"]
    share = np.mean([k == "seek" for k in kinds])
    assert len(kinds) > 2000 and .87 < share < .93, share


def _push(mass, mu, ticks=12):
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(ROOT/"tools"))
    import tabletop_calibrate as cal
    env = dataclasses.replace(cal.env_of(cal.obj(shape="box", size=(.04, .04, .03), mass=mass, mu=mu, pos=(0., 0., .03))),
                              pusher=(-.075, 0.))
    sc = tt.Scene(env)
    u = np.zeros((32, 2)); u[:8] = (.5, 0.)
    _, rec = tt.advance(sc, tt.initial_state(sc), u, start=0, ticks=ticks)
    return rec["obj_pos"][:, 0, 0]


def test_heaviest_ood_mass_object_at_the_largest_new_mu_is_pushed():
    x = _push(.8, .25)                                       # mu m g = 1.96 N < 2 N
    assert x[12]-x[0] > .03                                   # > 6.6 px at 220 px/m
    stall = _push(.8, .5)                                     # the old upper end: 3.9 N > 2 N, it stays
    assert abs(stall[12]-stall[0]) < .015


@pytest.mark.parametrize("family", tt.FAMILIES)
def test_seek_segments_aim_at_objects_in_every_family(family):
    """every non-zero, non-random segment is the specified open-loop seek command (checked inside _classify)."""
    kinds = [k for tid in range(1800, 1840) for k in _classify(tid, tt.sample_env(tid, family))]
    assert kinds.count("seek") > 5*kinds.count("random")

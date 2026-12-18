"""TT5: minimum pusher command per segment (coordinator 2026-12-17 15:09 / 15:36 UTC; visibility audit section 2 item 9;
docs/segments/TT5.md). Every non-zero action segment of L ticks has |u| L >= 0.3, so a pusher at rest travels >= 0.03 m =
6.6 px at 220 px/m, and a moving pusher (force-capped speed changes before and after) still >= 4.21 px (worst found), above 3 sigma =
3.63 px (sigma = 1.21 px). Sampling tests need only numpy; the simulation tests need mujoco and are skipped without it."""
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
SIGMA_PX, PX_PER_M = 1.21, 220.


def test_constant_gives_three_sigma_with_margin():
    assert tt.MIN_COMMAND_TICKS == .3
    travel_px = tt.SPEED*tt.MIN_COMMAND_TICKS*tt.PERIOD*PX_PER_M           # pusher at rest, any segment length
    assert travel_px == pytest.approx(6.6) and .63*travel_px >= 1.1*3*SIGMA_PX   # moving: worst found 4.21 px = 0.638 of it
    assert tt.MIN_COMMAND_TICKS <= .5                                        # the 1-tick minimum fits the per-axis bound


def test_at_least_scales_up_and_keeps_direction():
    v = np.array([.03, -.04])                                                # norm 0.05
    w = tt._at_least(v, .2)
    assert np.linalg.norm(w) == pytest.approx(.2, abs=1e-15) and np.allclose(w/np.linalg.norm(w), v/.05)
    big = np.array([.3, .1])
    assert tt._at_least(big, .2) is big
    zero = np.zeros(2)
    assert np.array_equal(tt._at_least(zero, .2), zero)


@pytest.mark.parametrize("family", tt.FAMILIES)
def test_every_non_zero_segment_meets_the_minimum(family):
    lengths, scaled, n = [], 0, 0
    for tid in list(range(0, 100)) + list(range(1800, 1900)):     # includes cut segments that need the minimum (e.g. 1864)
        env = tt.sample_env(tid, family)
        starts, ends, values = tt.default_segments(tid, env)
        for a, b, v in zip(starts, ends, values):
            r = float(np.linalg.norm(v))
            if r == 0.:
                continue
            n += 1
            assert r*(b-a) >= .3-1e-12 and np.all(np.abs(v) <= .5)
            scaled += abs(r*(b-a)-.3) < 1e-12
            lengths.append(int(b-a))
    assert n > 900 and 0 < scaled < n and {1, 4, 8} <= set(lengths)


def test_cut_segment_uses_its_own_length():
    """train 1864 ends with a segment cut at tick 32 to 3 ticks whose random command is below 0.3 / 3: it is scaled to
    |u| x 3 = 0.3 (not to 0.3 / drawn length and not to the 1-tick minimum)."""
    env = tt.sample_env(1864)
    starts, ends, values = tt.default_segments(1864, env)
    a, b, v = starts[-1], ends[-1], values[-1]
    assert (a, b) == (29, 32) and np.linalg.norm(v)*3 == pytest.approx(.3, abs=1e-12)


def test_seek_commands_never_need_the_minimum():
    """a seek goal lies PUSH_THROUGH = 0.1 m beyond the target, so |goal - p| >= 0.1 m and the seek command before the
    clip is >= 0.1 / (0.8 x 0.125 L) = 1 / L >= 0.2 / L (per-axis clipping to 0.5 keeps the norm >= min(0.5, that)): the
    minimum only ever rescales random segments (so a mutant that applies it to random segments only is equivalent)."""
    assert tt.PUSH_THROUGH/(tt.SPEED*tt.PERIOD) >= tt.MIN_COMMAND_TICKS


def test_zero_segments_stay_zero_and_draw_order_is_unchanged():
    """the minimum only rescales values: starts, ends, the zero pattern and every random draw are those of TT4."""
    for tid in range(40):
        env = tt.sample_env(tid)
        starts, ends, values = tt.default_segments(tid, env)
        g = tt.rng(tid, tt.STREAM_ACTIONS)
        for a, b, v in zip(starts, ends, values):
            length = int(g.choice([1, 4, 8])); zero = g.random() < .2; g.random(); g.integers(env.m); g.uniform(-.5, .5, 2)
            assert b == min(a+length, 32) and (np.linalg.norm(v) == 0.) == zero


@pytest.mark.parametrize("ticks", [1, 4, 8])
@pytest.mark.parametrize("angle", [0., .7, 2.3, 4.])
def test_free_pusher_moves_three_sigma_at_the_minimum(ticks, angle):
    """a pusher away from every object, segment at the minimum command vs the same run without it: the pusher position
    differs by >= 3 sigma within the segment plus 16 ticks."""
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(ROOT/"tools"))
    import tabletop_calibrate as cal
    env = dataclasses.replace(cal.env_of(cal.obj(pos=(.3, .3, .04))), pusher=(-.2, -.2))
    v = tt.MIN_COMMAND_TICKS/ticks*np.array([np.cos(angle), np.sin(angle)])
    u = np.zeros((32, 2)); u[2:2+ticks] = v
    _, _, rec = tt.trajectory(env, u)
    _, _, rec0 = tt.trajectory(env, np.zeros((32, 2)))
    d = np.linalg.norm(rec["pusher_pos"][:, :2]-rec0["pusher_pos"][:, :2], axis=1)*PX_PER_M
    assert d[2+2:2+ticks+16+2].max() >= 3*SIGMA_PX


@pytest.mark.parametrize("prev, nxt, angle", [((-.5, .5), (-.5, 0.), 1.5*np.pi), ((-.5, -.5), (-.5, 0.), .5*np.pi),
                                              ((.5, .5), (0., 0.), 1.25*np.pi), ((.5, 0.), (-.5, .5), np.pi),
                                              ((-.5, -.5), (.15885943985140255, .15510697826841396), 1.5727768322304168)])
def test_moving_pusher_one_tick_minimum_three_sigma(prev, nxt, angle):
    """the worst cases found over previous / next commands in {-0.5, 0, 0.5}^2 and 8 directions, and the worst of a
    continuous search (4.21 px; tt5/scripts/worst_case_continuous.py, Codex TT5 P2-1) (TT5.md): a 1-tick
    segment at the minimum between full-speed commands, vs the same run with that tick zeroed, still moves the pusher
    by >= 3 sigma (at the earlier minimum 0.2 the worst case was 3.0 px < 3.63 px)."""
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(ROOT/"tools"))
    import tabletop_calibrate as cal
    env = dataclasses.replace(cal.env_of(cal.obj(pos=(.3, .3, .04))), pusher=(-.05, -.05))
    u = np.zeros((32, 2)); u[0:3] = prev; u[3] = tt.MIN_COMMAND_TICKS*np.array([np.cos(angle), np.sin(angle)]); u[4:8] = nxt
    u0 = u.copy(); u0[3] = 0.
    d = np.linalg.norm(tt.trajectory(env, u)[2]["pusher_pos"][:, :2]-tt.trajectory(env, u0)[2]["pusher_pos"][:, :2], axis=1)
    assert d[3+2:3+1+16+2].max()*PX_PER_M >= 3*SIGMA_PX

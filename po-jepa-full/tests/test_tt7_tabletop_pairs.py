"""TT7: paired samples of the tabletop sandbox, "same start, only the actions change" (Jerry 2026-12-17 14:25 UTC).
docs/segments/TT7.md.

A paired train parent gets one branch: the parent's environment, its action segments up to a fork tick f (a segment
boundary in [8, 24]), a fresh open-loop draw of the generator's segment loop from f on (branch stream 17), the same
post-generation acceptance; a rejected branch redraws only its suffix. Branch id = BRANCH_ID_BASE + parent."""
import dataclasses
import json
import os
import pathlib
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from po_jepa import datasets, systems  # noqa: E402
from po_jepa import tabletop as tt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import tabletop_pairs  # noqa: E402

REDRAWN = 272                        # branch rejected twice (blocked), accepted at branch attempt 2 (full run 2026-12-17)
RETRY_PARENT = 269                   # parent itself accepted at attempt 1 (TT6)


def _mujoco():
    return pytest.importorskip("mujoco")


@pytest.fixture
def restore():
    old = datasets.active()
    yield
    datasets._set_for_tests(old)


def _reference_segments(trajectory_id, env):
    """independent copy of the TT5 segment loop (default_segments before the TT7 refactor)."""
    g = tt.rng(trajectory_id, tt.STREAM_ACTIONS, env.attempt)
    starts, ends, values = [], [], []
    tick, p = 0, np.array(env.pusher, dtype=np.float64)
    targets = np.array([o.pos[:2] for o in env.objects])
    while tick < 32:
        length = int(g.choice([1, 4, 8])); zero = g.random() < .2; seek = g.random() < tt.SEEK_PROB
        j = int(g.integers(env.m)); rand = g.uniform(-.5, .5, 2); end = min(tick+length, 32)
        if zero:
            value = np.zeros(2)
        elif seek:
            d = targets[j]-p
            goal = targets[j]+.1*d/max(np.linalg.norm(d), 1e-9)
            value = np.clip((goal-p)/(.8*(end-tick)*.125), -.5, .5)
        else:
            value = rand
        if not zero and 0 < np.linalg.norm(value) < .3/(end-tick):
            value = value*(.3/(end-tick)/np.linalg.norm(value))
        starts.append(tick); ends.append(end); values.append(value)
        p = np.clip(p+.8*value*(end-tick)*.125, -.45, .45)
        tick = end
    return np.array(starts), np.array(ends), np.array(values).reshape(-1, 2)


# —— no MuJoCo ——

@pytest.mark.parametrize("tid,fam", [(0, "train"), (7, "train"), (RETRY_PARENT, "train"), (5, "ood_count"),
                                     (11, "ood_pair")])
def test_default_segments_unchanged_by_the_refactor(tid, fam):
    env = tt.sample_env(tid, fam, 1 if tid == RETRY_PARENT else 0)
    for x, y in zip(tt.default_segments(tid, env), _reference_segments(tid, env)):
        assert np.array_equal(x, y)


def test_open_loop_pusher_matches_the_segment_loop():
    clipped = 0
    for t in range(200):
        env = tt.dataset_env(t)
        segs = tt.default_segments(t, env)
        p = np.array(env.pusher, dtype=np.float64)
        for a, b, v in zip(*segs):
            assert np.array_equal(tt.open_loop_pusher(env, segs, int(a)), p)
            raw = p+.8*v*(b-a)*.125
            clipped += bool(np.any(np.abs(raw) > .45))
            p = np.clip(raw, -.45, .45)
    assert clipped > 0                                               # the range clip is exercised


def test_ids_and_entropy():
    assert tt.branch_id(5) == 1_000_005 and tt.parent_of(1_000_005) == 5 and tt.is_branch_id(1_000_000)
    assert not tt.is_branch_id(999_999)
    for bad in (-1, 1_000_000, 1.5, "3"):
        with pytest.raises(ValueError):
            tt.branch_id(bad)
    with pytest.raises(ValueError):
        tt.parent_of(17)
    with pytest.raises(ValueError):
        tt.sample_env(1_000_005)
    assert tt.branch_entropy(5, 0, 0) == [1703, 1012, 5, 17, 7927, 0]
    assert tt.branch_entropy(5, 2, 3) == [1703, 1012, 5, 17, 7919, 2, 7927, 3]
    for bad in (-1, 1.0, True):
        with pytest.raises(ValueError):
            tt.branch_entropy(5, 0, bad)
    assert tt.STREAM_PAIR_PLAN not in (0, 1, 13, 14, 15) and tt.STREAM_BRANCH not in (0, 1, 13, 14, 15, 16)


def test_plan_is_nested_and_independent_of_the_parent_attempt(monkeypatch):
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 1012, 42, 16])))
    plan = tt.pair_plan(42, .5)
    assert (plan["u_select"], plan["u_fork"]) == (g.random(), g.random())
    for t in range(300):
        us = tt.pair_plan(t)["u_select"]
        sel = [tt.pair_plan(t, s)["selected"] for s in (0., .25, .5, 1.)]
        assert sel == [us < s for s in (0., .25, .5, 1.)] and sel == sorted(sel)        # nested shares
    assert tt.accepted_attempt(RETRY_PARENT) == 1                     # the parent was redrawn; its plan stream is not
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 1012, RETRY_PARENT, 16])))
    plan = tt.pair_plan(RETRY_PARENT)
    assert (plan["u_select"], plan["u_fork"]) == (g.random(), g.random())
    with pytest.raises(ValueError):
        tt.pair_plan(1, 1.5)


@pytest.mark.parametrize("parent", [0, 1, 2, 3, RETRY_PARENT, REDRAWN, 1234])
def test_branch_segments_keep_the_prefix_and_redraw_the_suffix(parent):
    env = tt.dataset_env(parent)
    par = tt.default_segments(parent, env)
    f = tt.fork_tick(parent, env)
    cand = [int(a) for a in par[0] if 8 <= a <= 24]
    assert f in cand and f == cand[min(int(tt.pair_plan(parent)["u_fork"]*len(cand)), len(cand)-1)]
    br = tt.branch_segments(parent, env, 0)
    k = int(np.sum(par[0] < f))
    assert np.array_equal(br[0][:k], par[0][:k]) and np.array_equal(br[1][:k], par[1][:k])
    assert np.array_equal(br[2][:k], par[2][:k]) and br[1][k-1] == f and br[0][k] == f
    assert np.array_equal(br[0][1:], br[1][:-1]) and br[0][0] == 0 and br[1][-1] == 32          # contiguous cover
    L = br[1]-br[0]
    assert all(int(x) in (1, 4, 8) for x in L[:-1]) and np.abs(br[2]).max() <= .5
    nz = np.any(br[2] != 0, axis=1)
    assert np.all(np.linalg.norm(br[2][nz], axis=1)*L[nz] >= .3-1e-12)                           # TT5 minimum command
    # the suffix is the segment loop on the branch stream from the fork, with the carried open-loop pusher position
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(tt.branch_entropy(parent, env.attempt, 0))))
    suf = tt._draw_segments(g, env, f, tt.open_loop_pusher(env, par, f))
    assert all(np.array_equal(x[k:], y) for x, y in zip(br, suf))
    other = tt.branch_segments(parent, env, 1)
    assert not np.array_equal(other[2][k:], br[2][k:]) or not np.array_equal(other[0], br[0])
    assert np.array_equal(tt.segments_to_actions(par)[:f], tt.segments_to_actions(br)[:f])


def test_paired_window_starts_rule():
    assert tt.paired_window_starts(16, 16, 8) == list(range(9, 17))
    assert tt.paired_window_starts(16, 16, 1) == [16]
    assert tt.paired_window_starts(8, 8, 8) == [8]
    assert tt.paired_window_starts(24, 24, 8) == list(range(17, 25))
    assert tt.paired_window_starts(24, 28, 8) == list(range(21, 25))
    # TT7-fix1 (Codex TT7 P2): the input stays identical up to t0 = first_diff, not only up to the fork
    assert tt.paired_window_starts(20, 30, 4) == [27, 28]
    assert tt.paired_window_starts(8, 12, 8) == list(range(8, 13))
    assert tt.paired_window_starts(20, None, 8) == []
    assert tt.paired_window_starts(24, 24, 1) == [24]
    assert tt.paired_window_starts(12, 12, 8, context=8) == list(range(8, 13))


def test_first_diff_tick():
    a = np.zeros((32, 2)); b = a.copy()
    assert tt.first_diff_tick(a, b) is None
    b[17, 1] = .1
    assert tt.first_diff_tick(a, b) == 17


def test_pair_table_shape_and_summary():
    assert tt.PAIR_COVERAGE == (0, 8000) and tt.PAIR_SHARE == 1. and tt.PAIR_REJECT == "actions"
    assert all(0 <= p < 8000 and a >= 1 for p, a in tt.BRANCH_RETRIES.items())
    assert tt.BRANCH_RETRIES.get(REDRAWN) == 2 and not hasattr(tt, "BRANCH_DROPPED")
    rows = [dict(parent_id=t, parent_attempt=0, fork=8, branch_attempt=0, first_diff=8, rejected=[], n_full=3, n_cut=2,
                 n_cut_fail=0, min_full_peak_px=5., u_select=t/100, paired_windows={"1": 1, "2": 1, "4": 1, "8": 1})
            for t in range(100)]
    rows[5] = dict(rows[5], branch_attempt=2, rejected=[
        dict(branch_attempt=0, identical=True, failing=[], n_cut_fail=None),
        dict(branch_attempt=1, identical=False, n_cut_fail=0,
             failing=[dict(length=1, reason="blocked", prefix=False)])])
    s = tabletop_pairs.summarize(rows)
    assert s["branches_rejected"] == 1 and s["identical_draws_redrawn"] == 1 and s["branches_generated"] == 101
    assert s["parents_with_redrawn_branch"] == 1 and s["redrawn_parent_ids"] == [5] and not s["alarm"]
    assert s["by_share"]["0.25"]["paired"] == 25 and s["by_share"]["1.0"]["paired"] == 100
    ns = {}
    exec(tabletop_pairs.table_text(rows), ns)
    assert ns["BRANCH_RETRIES"] == {5: 2} and ns["PAIR_COVERAGE"] == (0, 8000) and set(ns) == {"__builtins__", "BRANCH_RETRIES", "PAIR_COVERAGE"}


def test_unpaired_parents_and_other_families_have_no_branch(monkeypatch):
    with pytest.raises(ValueError):
        tt.dataset_segments(tt.branch_id(3), "ood_mass")
    assert not tt.is_paired(3, "ood_mass") and not tt.is_paired(tt.branch_id(3))
    monkeypatch.setattr(tt, "PAIR_SHARE", .5)
    off = next(t for t in range(100) if tt.pair_plan(t)["u_select"] >= .5)
    on = next(t for t in range(100) if tt.pair_plan(t)["u_select"] < .5)
    assert not tt.is_paired(off) and tt.is_paired(on)
    with pytest.raises(ValueError):
        tt.dataset_env(tt.branch_id(off))
    with pytest.raises(ValueError):
        tt.accepted_branch_attempt(off)
    # the parent's own trajectory never depends on pairing
    for x, y in zip(tt.dataset_segments(off), tt.default_segments(off, tt.dataset_env(off))):
        assert np.array_equal(x, y)


def test_drop_mode_table(monkeypatch):
    """TT7-fix1 (Codex TT7 P1): one table serves both modes; "drop" leaves every parent with a redrawn branch unpaired,
    "actions" takes the table's attempt, and the record names the mode actually used."""
    monkeypatch.setattr(tt, "PAIR_REJECT", "drop")
    assert not tt.is_paired(REDRAWN) and tt.is_paired(REDRAWN+1)
    assert all(not tt.is_paired(p) for p in tt.BRANCH_RETRIES)
    with pytest.raises(ValueError):
        tt.accepted_branch_attempt(REDRAWN)
    assert tt.accepted_branch_attempt(REDRAWN+1) == 0 and tt.pair_record(REDRAWN+1)["reject_mode"] == "drop"
    monkeypatch.setattr(tt, "PAIR_REJECT", "actions")
    assert tt.is_paired(REDRAWN) and tt.accepted_branch_attempt(REDRAWN) == 2
    assert tt.pair_record(REDRAWN)["reject_mode"] == "actions"
    monkeypatch.setattr(tt, "PAIR_REJECT", "other")
    with pytest.raises(ValueError):
        tt.is_paired(REDRAWN+1)


# —— MuJoCo ——

def test_branch_shares_the_parent_states_up_to_the_fork():
    _mujoco()
    for parent in (1, 2, REDRAWN):
        env = tt.dataset_env(parent)
        f = tt.fork_tick(parent, env)
        u_p = tt.default_actions(parent, env)
        u_b = tt.segments_to_actions(tt.dataset_segments(tt.branch_id(parent)))
        first = tt.first_diff_tick(u_p, u_b)
        sp = tt.trajectory(env, u_p)[1]
        sb = tt.trajectory(tt.dataset_env(tt.branch_id(parent)), u_b)[1]
        assert np.array_equal(sp[:first+2], sb[:first+2])                # states[k] = start of tick k-1
        assert not np.array_equal(sp[first+2:], sb[first+2:])


@pytest.mark.parametrize("parent", [2, 22, 28])       # 22, 28: first differing action well after the fork (TT7-fix1)
def test_paired_windows_have_equal_inputs_and_different_futures(parent):
    _mujoco()
    env = tt.dataset_env(parent)
    u_p = tt.default_actions(parent, env)
    u_b = tt.segments_to_actions(tt.dataset_segments(tt.branch_id(parent)))
    f, first = tt.fork_tick(parent, env), tt.first_diff_tick(u_p, u_b)
    sp, sb = tt.trajectory(env, u_p)[1], tt.trajectory(env, u_b)[1]
    for T in (1, 2, 4, 8):
        good = tt.paired_window_starts(f, first, T)
        for t0 in range(8, 33-T):
            same_input = np.array_equal(sp[t0-8:t0+2], sb[t0-8:t0+2]) and np.array_equal(u_p[t0-8:t0], u_b[t0-8:t0])
            diff_future = not np.array_equal(u_p[t0:t0+T], u_b[t0:t0+T])
            assert (same_input and diff_future) == (t0 in good), (T, t0)


def test_branch_frames_equal_up_to_the_fork():
    _mujoco()
    parent = 1
    _, _, _, _, fp = tt.generate(parent)
    env, u, _, _, fb = tt.generate(tt.branch_id(parent))
    first = tt.first_diff_tick(tt.default_actions(parent, env), u)
    assert np.array_equal(fp[:first+2], fb[:first+2]) and not np.array_equal(fp, fb)
    with pytest.raises(ValueError):
        tt.generate(tt.branch_id(parent), attempt=0)


def test_rejected_branch_redraws_only_the_suffix():
    _mujoco()
    r = tt.accept_branch(REDRAWN)
    assert r["branch_attempt"] == 2 and len(r["rejected"]) == 2
    assert all(s["reason"] == "blocked" and not s["prefix"] for rej in r["rejected"] for s in rej["failing"])
    env = tt.dataset_env(REDRAWN)
    for b in (0, 1):
        assert tt.segment_visibility(env, tt.branch_segments(REDRAWN, env, b))["failing"]
    assert not tt.segment_visibility(env, tt.branch_segments(REDRAWN, env, 2))["failing"]
    d = tt.accept_branch(REDRAWN, mode="drop")
    assert d["branch_attempt"] is None and len(d["rejected"]) == 1
    with pytest.raises(ValueError):
        tt.accept_branch(REDRAWN, mode="other")


def test_identical_draw_is_redrawn(monkeypatch):
    _mujoco()
    real = tt.branch_segments
    parent = 3
    env = tt.dataset_env(parent)
    par = tt.default_segments(parent, env)
    monkeypatch.setattr(tt, "branch_segments", lambda p, e, b=0: par if b == 0 else real(p, e, b))
    r = tt.accept_branch(parent)
    assert r["branch_attempt"] >= 1 and r["rejected"][0]["identical"] and r["first_diff"] is not None
    assert tt.accept_branch(parent, mode="drop")["branch_attempt"] is None


def test_retry_limit_raises(monkeypatch):
    _mujoco()
    monkeypatch.setattr(tt, "ACCEPT_MAX_ATTEMPTS", 1)
    monkeypatch.setattr(tt, "segment_visibility", lambda env, segs, **k: {"failing": [dict(
        start=9, end=10, length=1, at_range=True, full=True, passed=False)], "segments": [], "n_full": 1, "n_cut": 0,
        "n_cut_fail": 0})
    with pytest.raises(RuntimeError):
        tt.accept_branch(5)


def test_table_recheck_sample():
    _mujoco()
    for parent in (0, 7, 1779, 4027, 7999):
        r = tt.accept_branch(parent, reasons=False)
        assert r["branch_attempt"] == tt.BRANCH_RETRIES.get(parent, 0)


def test_outside_the_table_is_checked_on_the_fly(monkeypatch):
    _mujoco()
    calls = []
    real = tt.accept_branch
    monkeypatch.setattr(tt, "accept_branch", lambda *a, **k: calls.append(a) or real(*a, **k))
    tt._BRANCHES.pop((8005, tt.pair_table_token()), None)
    a = tt.accepted_branch_attempt(8005)
    assert tt.accepted_branch_attempt(8005) == a and len(calls) == 1
    assert tt.accepted_branch_attempt(3) == 0 and len(calls) == 1


def test_branch_generation_and_registered_parent(restore):
    """the branch through generate(); the registered scene's parent path is unchanged (dataset_segments of a parent =
    default_segments of its dataset_env). Branch ids are not yet inside any DatasetSpec (check_id refuses them): the
    dataset knob that adds them is the integration step after Jerry's decision (TT7.md section 6)."""
    _mujoco()
    parent = REDRAWN
    bid = tt.branch_id(parent)
    env, u, states, rec, _ = tt.generate(bid, render=False)
    assert np.array_equal(u, tt.segments_to_actions(tt.branch_segments(parent, tt.dataset_env(parent), 2)))
    assert dataclasses.asdict(env) == dataclasses.asdict(tt.dataset_env(parent))
    envp, up, _, recp, _ = tt.generate(parent, render=False)
    f = tt.first_diff_tick(up, u)
    hb, hp = tt.padded_hidden(rec), tt.padded_hidden(recp)
    assert np.array_equal(hb[:f+2], hp[:f+2], equal_nan=True) and not np.array_equal(hb, hp, equal_nan=True)
    datasets._set_for_tests(datasets.DatasetSpec("tabletop", 2000))
    assert np.array_equal(systems.command_ticks(systems.commanded_controls(parent)), tt.default_actions(parent, envp))
    with pytest.raises(ValueError):
        systems.commanded_controls(bid)


def test_encode_record_of_parent_and_branch():
    _mujoco()
    import encode_v7
    r = encode_v7._tabletop_acceptance_record(tt.branch_id(RETRY_PARENT), "train")
    assert r["attempt"] == 1 and r["stream_entropy"]["1"] == [1703, 1012, RETRY_PARENT, 1, 7919, 1] and r["from_table"]
    b = r["branch"]
    assert b["parent_id"] == RETRY_PARENT and b["branch_id"] == tt.branch_id(RETRY_PARENT) and b["parent_attempt"] == 1
    assert b["branch_entropy"] == [1703, 1012, RETRY_PARENT, 17, 7919, 1, 7927, b["branch_attempt"]]
    assert 8 <= b["fork"] <= b["first_diff"] and b["share"] == 1. and b["reject_mode"] == "actions"
    assert json.loads(json.dumps(r)) == r
    p = encode_v7._tabletop_acceptance_record(RETRY_PARENT, "train")
    assert p["paired"] is True and "branch" not in p
    assert encode_v7._tabletop_acceptance_record(3, "ood_mass")["paired"] is False


def test_mode_switch_outside_the_table(monkeypatch):
    """TT7-fix1 (Codex TT7 P1): outside the table the on-the-fly result is memoized per mode, so switching modes in one
    process does not return the other mode's attempt."""
    _mujoco()
    monkeypatch.setattr(tt, "PAIR_COVERAGE", (0, 0))
    monkeypatch.setattr(tt, "_BRANCHES", {})
    assert tt.accepted_branch_attempt(REDRAWN) == 2
    monkeypatch.setattr(tt, "PAIR_REJECT", "drop")
    assert not tt.is_paired(REDRAWN)
    monkeypatch.setattr(tt, "PAIR_REJECT", "actions")
    assert tt.accepted_branch_attempt(REDRAWN) == 2 and {k[1][1] for k in tt._BRANCHES} == {"actions", "drop"}
    # TT8-fix2 (Codex TT8-fix1 P2): outside the table, same mode, another fork range: the memo must miss (with
    # PAIR_FORK_MIN 16 the fork moves and attempt 0 is accepted)
    monkeypatch.setattr(tt, "PAIR_FORK_MIN", 16)
    assert tt.accepted_branch_attempt(REDRAWN) == tt.accept_branch(REDRAWN, reasons=False)["branch_attempt"] == 0

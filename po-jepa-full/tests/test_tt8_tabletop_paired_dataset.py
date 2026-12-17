"""TT8: the TT7 paired samples (branches) in the tabletop dataset and in training window sampling. docs/segments/TT8.md.

Jerry 2026-12-17 19:09-19:10 UTC (TT7 cards): option A, the pairs only go into the training data (loss unchanged, every arm
the same data); 100 % of the train parents paired; a rejected branch redraws only its suffix actions. TT8 adds the knob
pairs=1 (tabletop, train family): the training split = parents 0..base_train-1 plus their branches
(tabletop.BRANCH_ID_BASE + parent); validation and test unchanged. The training samplers keep only branch windows whose
future crosses the first action that differs from the parent (t0 + T > d); the other branch windows are bit-identical
copies of parent windows.

Dataset-level checks use numpy only; the simulation and encode checks need mujoco (skipped without it)."""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from po_jepa import datasets, systems, variants  # noqa: E402
from po_jepa import tabletop as tt  # noqa: E402
from po_jepa.runtime import checks, data, learning  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAIRED = "pairs=1,tubelet=pair"
BASE = 1_000_000                      # written out, not read from tabletop (TT7 numbering)


@pytest.fixture
def restore():
    old = datasets.active()
    yield
    datasets._set_for_tests(old)


def _use(knobs, count=2000):
    datasets._set_for_tests(datasets.DatasetSpec("tabletop", count, knobs))
    return datasets.active()


def _actions(tid):
    """executed actions [32, 2] of a dataset trajectory, expanded here from the commanded segments (tabletop's executed
    actions are the commanded ones: it only takes the knobs family, pairs, tubelet)."""
    c = systems.commanded_controls(tid)
    u = np.zeros((tt.TICKS, 2))
    for a, b, v in zip(c.starts_ticks, c.ends_ticks, c.values):
        u[a:b] = v
    return u


# -- knob --

def test_pairs_knob_parses_canonically_and_is_tabletop_train_only():
    v = variants.parse("tabletop", "tubelet=pair,pairs=1")
    assert v.pairs == 1 and variants.format("tabletop", v) == PAIRED
    assert variants.format("tabletop", variants.parse("tabletop", "pairs=0")) == ""
    for bad in ("pairs=2", "pairs=-1", "pairs=x", "pairs=1,family=ood_mass"):
        with pytest.raises(ValueError):
            variants.parse("tabletop", bad)
    for system in ("double_well", "push", "pendulum"):
        with pytest.raises(ValueError):
            variants.parse(system, "pairs=1")
    with pytest.raises(ValueError):
        datasets.DatasetSpec("tabletop", 2000, "pairs=0")          # not canonical
    with pytest.raises(ValueError):
        datasets.DatasetSpec("tabletop", 8000, PAIRED)             # no DATA8K extension with pairs
    assert datasets.parse("tabletop~" + PAIRED + ":2000") == datasets.DatasetSpec("tabletop", 2000, PAIRED)


# -- DatasetSpec --

def test_paired_split_sizes_and_ranges():
    plain, paired = datasets.DatasetSpec("tabletop", 2000, "tubelet=pair"), datasets.DatasetSpec("tabletop", 2000, PAIRED)
    assert (plain.train, plain.validation, plain.test) == (1600, 200, 200) and plain.branch_ids == ()
    assert (paired.base_train, paired.train, paired.validation, paired.test) == (1600, 3200, 200, 200)
    # 100 % pairing, no dropped branch (Jerry 19:10 card 2 / card 3): one branch per train parent
    assert paired.branch_ids == tuple(range(BASE, BASE+1600))
    assert paired.split_range("validation") == plain.split_range("validation") == range(1600, 1800)
    assert paired.split_range("test") == plain.split_range("test") == range(1800, 2000)
    tr = paired.split_range("train")
    assert isinstance(tr, datasets.IdRanges) and tr.ranges == (range(0, 1600), range(BASE, BASE+1600))
    assert list(tr) == list(range(1600))+list(range(BASE, BASE+1600)) == [paired.train_id(i) for i in range(3200)]
    assert paired.trajectory_ids() == list(range(2000))+list(range(BASE, BASE+1600))
    assert plain.trajectory_ids() == list(range(2000)) and plain.split_range("train") == range(0, 1600)
    assert paired.tag == "tabletop~pairs=1,tubelet=pair-2000" and paired.calibration_tag == paired.tag


def test_branch_ids_follow_the_pair_plan_and_split():
    """the branch set is exactly the train parents that tabletop pairs, and only them (40-trajectory dataset)."""
    s = datasets.DatasetSpec("tabletop", 40, PAIRED)
    assert s.base_train == 32 and s.branch_ids == tuple(BASE+p for p in range(32) if tt.is_paired(p))
    for p in range(32):
        assert s.split_for(BASE+p) == "train"
    for tid in (BASE+32, BASE+39, BASE-1, 40, -1, 2*BASE, BASE+1600):      # branch of a validation/test id, out of range
        with pytest.raises(ValueError):
            s.check_id(tid)
    for tid in (np.int64(5), 5., "5", True):
        with pytest.raises(ValueError):
            s.check_id(tid)
    plain = datasets.DatasetSpec("tabletop", 40, "tubelet=pair")
    with pytest.raises(ValueError):
        plain.check_id(BASE)
    assert [s.split_for(t) for t in (0, 31, 32, 35, 36, 39)] == ["train"]*2+["validation"]*2+["test"]*2


def test_other_datasets_are_unchanged():
    for system, count, knobs in (("double_well", 200, ""), ("double_well", 8000, ""), ("pendulum", 2000, "tubelet=pair"),
                                 ("tabletop", 2000, "family=ood_mass,tubelet=pair")):
        s = datasets.DatasetSpec(system, count, knobs)
        assert not s.paired and s.branch_ids == () and s.base_train == s.train
        assert s.trajectory_ids() == list(range(count))
        assert [s.train_id(i) for i in (0, s.train-1)] == [0, s.split_range("train")[-1]]


def test_branch_ids_accepted_by_window_queries(restore):
    _use(PAIRED)
    q = data.WindowQuery(BASE+3, 10, 4.)
    assert q.trajectory_id == BASE+3
    _use("tubelet=pair")
    with pytest.raises(ValueError):
        data.WindowQuery(BASE+3, 10, 4.)


# -- first differing action and the window rule --

@pytest.mark.parametrize("parent", [0, 1, 272, 1599])
def test_first_diff_and_window_rule_against_the_actions(parent, restore):
    s = _use(PAIRED)
    b = BASE+parent
    u_p, u_b = _actions(parent), _actions(b)
    diff = [t for t in range(tt.TICKS) if np.any(u_p[t] != u_b[t])]
    d = s.branch_first_diff(b)
    assert diff and d == diff[0] and tt.PAIR_FORK_MIN <= d < tt.TICKS
    assert np.array_equal(u_p[:d], u_b[:d])
    for t0 in range(21):
        for T in (1, 2, 4, 8):
            # TT8-fix1 (Codex TT8 P1-1): a row must be a non-copy for every arm; the shortest future any arm reads from a
            # row is the DINO-WM / JEPA-WM clip (3 ticks), so the actions read by the shortest reader must differ
            same = np.array_equal(u_p[:t0+min(T, 3)], u_b[:t0+min(T, 3)])
            assert s.window_allowed(b, t0, T) == (not same)
            assert s.window_allowed(parent, t0, T)
    with pytest.raises(ValueError):
        s.branch_first_diff(parent)


def test_window_rule_against_the_simulation(restore):
    """the branch's states equal the parent's up to the start of tick d (states[k] = start of tick k-1, k = 0..33), so a
    window with t0 + T <= d has the parent's context and target states; the state at the end of tick d differs."""
    pytest.importorskip("mujoco")
    s = _use(PAIRED)
    for parent in (0, 7):
        b = BASE+parent
        d = s.branch_first_diff(b)
        _, _, x_p, _, _ = tt.generate(parent, render=False)
        _, _, x_b, _, _ = tt.generate(b, render=False)
        assert np.array_equal(x_p[:d+2], x_b[:d+2], equal_nan=True)
        assert not np.array_equal(x_p[d+2], x_b[d+2], equal_nan=True)


def test_window_counts_on_the_sampler_grid(restore):
    """report numbers (TT8.md): admissible branch windows on the sampler's grid t0 in 0..20, T in {1, 2, 4, 8}."""
    s = _use(PAIRED)
    ds = np.array([s.branch_first_diff(t) for t in s.branch_ids])
    assert ds.min() >= 8 and ds.max() <= 31
    total = sum(s.window_allowed(t, t0, T) for t in s.branch_ids[:200] for t0 in range(21) for T in (1, 2, 4, 8))
    direct = sum(t0+min(T, 3) > d for d in ds[:200] for t0 in range(21) for T in (1, 2, 4, 8))
    assert total == direct


# -- training samplers --

def _old_check_sequence():
    """checks.make_query_sequence before TT8 (copied): the unpaired sequence must stay bit-identical."""
    cfg = checks.load_protocol()
    generator = torch.Generator(device="cpu").manual_seed(cfg["randomness"]["window_seed"])
    durations = cfg["queries"]["jepa_duration_cycles"]
    sequence = []
    for _ in range(100):
        rows = []
        for _ in range(cfg["training"]["microbatch"]):
            tid = datasets.active().train_id(int(torch.randint(datasets.active().train, (), generator=generator)))
            start = int(torch.randint(21, (), generator=generator))
            duration = durations[int(torch.randint(len(durations), (), generator=generator))]
            rows.append(data.WindowQuery(tid, start, float(duration)))
        sequence.append(rows)
    return sequence


def _old_learning_sequence(config):
    generator = torch.Generator(device="cpu").manual_seed(config["randomness"]["window_seed"])
    sequence = []
    for _ in range(config["training"]["updates_per_condition"]):
        rows = []
        for _ in range(config["training"]["microbatch"]):
            tid = datasets.active().train_id(int(torch.randint(datasets.active().train, (), generator=generator)))
            start = int(torch.randint(21, (), generator=generator))
            durations = config["queries"]["jepa_duration_cycles"]
            duration = durations[int(torch.randint(len(durations), (), generator=generator))]
            rows.append(data.WindowQuery(tid, start, duration))
        sequence.append(rows)
    return sequence, generator.get_state().clone()


@pytest.mark.parametrize("knobs", ["tubelet=pair", ""])
def test_unpaired_sequences_are_bit_identical(knobs, restore):
    _use(knobs)
    assert checks.make_query_sequence() == _old_check_sequence()
    config = checks.load_protocol()
    new, state = learning.make_query_sequence(config)
    old, old_state = _old_learning_sequence(config)
    assert new == old and torch.equal(state, old_state)


def test_paired_sequence_keeps_only_crossing_branch_windows(restore):
    s = _use(PAIRED)
    config = checks.load_protocol()
    seq, _ = learning.make_query_sequence(config)
    rows = [q for r in seq for q in r]
    assert len(seq) == config["training"]["updates_per_condition"]
    assert all(len(r) == config["training"]["microbatch"] for r in seq)
    branch = [q for q in rows if q.trajectory_id >= BASE]
    assert branch and all(q.start_tick+min(q.duration_cycles, 3) > s.branch_first_diff(q.trajectory_id) for q in branch)
    # uniform over admissible windows: the branch share is the share of admissible windows that are branch windows
    n_parent = 1600*21*4
    n_branch = sum(s.window_allowed(t, t0, T) for t in s.branch_ids for t0 in range(21) for T in (1, 2, 4, 8))
    expected = n_branch/(n_parent+n_branch)
    share = len(branch)/len(rows)
    assert abs(share-expected) < 4*np.sqrt(expected*(1-expected)/len(rows))
    # same data for every arm: the sequence depends only on the dataset and the protocol seed
    again, _ = learning.make_query_sequence(config)
    assert again == seq
    chk = [q for r in checks.make_query_sequence() for q in r]
    assert all(q.trajectory_id < BASE or s.window_allowed(q.trajectory_id, q.start_tick, q.duration_cycles) for q in chk)


# -- encoding (fake encoder) --

def test_encode_parent_and_branch(tmp_path, restore):
    """encode_v7 lists the branch ids of a paired dataset; parent and branch features are identical up to frame d and the
    manifests carry the TT7 pair record. --shard 5/1000000 picks exactly ids 5 and 1000005."""
    pytest.importorskip("mujoco")
    out = tmp_path/"tabletop~pairs=1,tubelet=pair-40"
    base = [sys.executable, "-B", str(ROOT/"tools/encode_v7.py")]
    args = ["--system", "tabletop", "--variant", PAIRED, "--trajectories", "40", "--splits", "train", "--output", str(out)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env["PYTHONPATH"] = str(ROOT/"src")
    subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu", "--shard", f"5/{BASE}"], env=env, check=True,
                   capture_output=True)
    assert sorted(p.name for p in out.iterdir()) == ["0005", "1000005"]
    s = _use(PAIRED, 40)
    d = s.branch_first_diff(BASE+5)
    z_p, z_b = np.load(out/"0005/raw_z.npy"), np.load(out/"1000005/raw_z.npy")
    x_p, x_b = np.load(out/"0005/states.npy"), np.load(out/"1000005/states.npy")
    assert np.array_equal(z_p[:d+1], z_b[:d+1]) and not np.array_equal(z_p[d+1], z_b[d+1])
    assert np.array_equal(x_p[:d+1], x_b[:d+1], equal_nan=True)
    m = json.loads((out/"1000005/manifest.json").read_text(encoding="utf-8"))
    assert m["split"] == "train" and m["trajectory_id"] == BASE+5
    assert m["tabletop_acceptance"]["branch"]["parent_id"] == 5 and m["tabletop_acceptance"]["branch"]["first_diff"] == d
    assert json.loads((out/"0005/manifest.json").read_text(encoding="utf-8"))["tabletop_acceptance"]["paired"] is True
    # what the locked cache reader takes from a window (runtime/cache.read_window refuses synthetic features, so read its
    # pieces directly): input z[t0], target z[t0 + T], controls via cache._window_controls. With t0 + T = d the branch window
    # is a copy of the parent's; with t0 + T > d the target differs. This is what window_allowed filters.
    from po_jepa.runtime import cache
    t0 = d-4
    assert d <= 24
    man = {tid: json.loads((out/f"{tid:04d}/manifest.json").read_text(encoding="utf-8")) for tid in (5, BASE+5)}
    z = {5: z_p, BASE+5: z_b}

    def read(tid, t, T):
        c = cache._window_controls(man[tid], t, float(T), "cpu")
        return z[tid][t], z[tid][t+T], c.u_values, c.starts, c.ends

    def equal(a, b):
        return [np.array_equal(x, y) if isinstance(x, np.ndarray) else torch.equal(x, y) for x, y in zip(a, b)]
    assert all(equal(read(5, t0, d-t0), read(BASE+5, t0, d-t0))) and not s.window_allowed(BASE+5, t0, d-t0)
    # the DINO-WM / JEPA-WM clip of a row (4 frames from t0, 3 actions; runtime/ac_training.load_clips): with t0 + 3 <= d
    # it is a copy even when the row's T = 8 crosses d, so such a row is refused (TT8-fix1, Codex TT8 P1-1)
    assert np.array_equal(z_p[t0:t0+4], z_b[t0:t0+4]) and not s.window_allowed(BASE+5, t0, 8)
    # the same through the real clip loader of the baselines (runtime/ac_training.load_clips; its cache reader refuses
    # synthetic features, so it is pointed at the encoded files here)
    from po_jepa.runtime import ac_training

    def fake_read(folder):
        folder = pathlib.Path(folder)
        return np.load(folder/"raw_z.npy"), json.loads((folder/"manifest.json").read_text(encoding="utf-8")), None
    import unittest.mock
    with unittest.mock.patch.object(cache, "_read_complete_cache", fake_read):
        rows = [data.WindowQuery(5, t0, 8.), data.WindowQuery(BASE+5, t0, 8.)]
        for frames in (ac_training.WM_CLIP_FRAMES, ac_training.CLIP_FRAMES):
            clips, acts = ac_training.load_clips(out, rows, "cpu", frames)
            copy = torch.equal(clips[0], clips[1]) and torch.equal(acts[0], acts[1])
            assert copy == (t0+frames-1 <= d)          # the WM clip (4 frames) of this row is a copy, the AC clip is not
        assert not s.window_allowed(BASE+5, t0, 8)
    t1 = min(d-2, 20)
    cross = equal(read(5, t1, 8), read(BASE+5, t1, 8))
    assert cross[0] and not cross[1] and s.window_allowed(BASE+5, t1, 8)
    assert not np.array_equal(z_p[t1:t1+4], z_b[t1:t1+4])

    # finalize lists the whole training split, branches included: 32 parents + 32 branches, 2 encoded
    r = subprocess.run(base+["finalize"]+args, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "还有 62 条没编码完" in r.stderr


def test_shortest_future_matches_the_arms():
    from po_jepa.runtime import ac_training
    assert datasets.BRANCH_SHORTEST_FUTURE == min(ac_training.WM_CLIP_FRAMES, ac_training.CLIP_FRAMES)-1 == 3
    durations = checks.load_protocol()["queries"]["jepa_duration_cycles"]
    assert min(durations) <= datasets.BRANCH_SHORTEST_FUTURE


def test_branch_caches_follow_the_tabletop_tables(monkeypatch):
    """TT8-fix1 (Codex TT8 P2): a pair table, reject mode or share swapped in the same process is seen by DatasetSpec."""
    s = datasets.DatasetSpec("tabletop", 2000, PAIRED)
    assert len(s.branch_ids) == 1600
    monkeypatch.setattr(tt, "PAIR_REJECT", "drop")
    dropped = {p for p in tt.BRANCH_RETRIES if p < 1600}
    assert dropped and set(s.branch_ids) == {BASE+p for p in range(1600) if p not in dropped}
    assert s.train == 3200-len(dropped)
    with pytest.raises(ValueError):
        s.check_id(BASE+min(dropped))
    monkeypatch.setattr(tt, "PAIR_REJECT", "actions")
    d416 = s.branch_first_diff(BASE+416)
    assert d416 == 28 and tt.BRANCH_RETRIES[416] == 2
    # a different table in which 416's branch is its attempt 0, a draw identical to the parent's actions: a stale cache
    # would still answer 28
    monkeypatch.setattr(tt, "BRANCH_RETRIES", {**tt.BRANCH_RETRIES, 416: 0})
    with pytest.raises(ValueError, match="repeats"):
        s.branch_first_diff(BASE+416)
    monkeypatch.setattr(tt, "PAIR_SHARE", .5)
    assert len(s.branch_ids) == sum(tt.pair_plan(p)["u_select"] < .5 for p in range(1600)) < 1600
    monkeypatch.undo()
    assert len(s.branch_ids) == 1600 and s.branch_first_diff(BASE+416) == d416


def test_truth_export_runs_do_not_overwrite_their_summaries(tmp_path):
    """TT8-fix1 (Codex TT8 P1-2): the paired main dataset is exported in two id runs into one folder; each run writes its
    own summary file."""
    sys.path.insert(0, str(ROOT/"tools"))
    import make_tabletop_jobs as jobs
    lines = [x for x in jobs.lines("vjepa2", "../f", 1, truth=str(tmp_path)) if "tabletop_generate.py" in x]
    main = [x for x in lines if "pairs=1" in x]
    assert [x.split("--summary ")[1] for x in main] == ["summary_0-2000.json", "summary_1000000-1001600.json"]
    assert all("--summary" not in x for x in lines if "pairs=1" not in x)
    pytest.importorskip("mujoco")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    for ids in ("0:1", f"{BASE}:{BASE+1}"):
        subprocess.run([sys.executable, "-B", str(ROOT/"tools/tabletop_generate.py"), "--ids", ids, "--no-frames", "--out",
                        str(tmp_path), "--summary", f"summary_{ids.replace(':', '-')}.json"], env=env, check=True,
                       capture_output=True)
    assert json.loads((tmp_path/"summary_0-1.json").read_text())["ids"] == [0, 1]
    assert json.loads((tmp_path/f"summary_{BASE}-{BASE+1}.json").read_text())["ids"] == [BASE, BASE+1]
    for bad in ("../x.json", "C:escape.json", "a.json:stream.json", "x\\y.json", "/x.json", "x.txt", ".json"):
        r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/tabletop_generate.py"), "--ids", "0:1", "--out", str(tmp_path),
                            "--summary", bad], env=env, capture_output=True, text=True)
        assert r.returncode != 0 and "--summary" in r.stderr, bad

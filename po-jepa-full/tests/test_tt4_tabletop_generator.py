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
        floor = lambda w: w*(.3/(b-a)/np.linalg.norm(w)) if 0 < np.linalg.norm(w) < .3/(b-a) else w   # TT5 minimum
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


# ---------- TT4-fix2 (Codex TT4-fix1 P1, P2): old-generator caches are refused at every reader ----------

def _synthetic_root(root, generator_sha, splits):
    """report, per-trajectory manifests and every COMPLETE digest all consistent, all carrying the same generator SHA
    (None: the key is absent everywhere). Only metadata; no features, no mujoco."""
    import hashlib
    import json
    from po_jepa import datasets
    spec = datasets.active()
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    records = []
    for name in splits:
        for tid in spec.split_range(name):
            d = root/f"{tid:04d}"
            d.mkdir(parents=True)
            gen = {} if generator_sha is None else {"src/po_jepa/tabletop.py": generator_sha}
            (d/"manifest.json").write_text(json.dumps(dict(trajectory_id=tid, split=name,
                                                            generation=dict(generator_source_sha256=gen))))
            (d/"COMPLETE.json").write_text(json.dumps(dict(manifest_sha256=sha(d/"manifest.json"))))
            records.append(dict(trajectory_id=tid, manifest_sha256=sha(d/"manifest.json")))
    report = dict(status="passed", mode="encode_v7", system="tabletop", dataset_count=spec.count, variant=spec.variant,
                  splits_encoded=list(splits), records=records)
    if generator_sha is not None:
        report["tabletop_generator_sha256"] = generator_sha
    (root/"report.json").write_text(json.dumps(report))
    (root/"COMPLETE.json").write_text(json.dumps(dict(report_sha256=sha(root/"report.json"))))
    return {r["trajectory_id"]: r["manifest_sha256"] for r in records}


@pytest.fixture
def tabletop200():
    from po_jepa import datasets
    old = datasets._set_for_tests(datasets.DatasetSpec("tabletop", 200))
    yield
    datasets._set_for_tests(old)


def _current_sha():
    import hashlib
    return hashlib.sha256((ROOT/"src/po_jepa/tabletop.py").read_bytes()).hexdigest()   # independent of the loader


@pytest.mark.parametrize("splits", [("test",), ("train", "validation", "test")])
def test_loader_refuses_consistent_old_cache(tmp_path, tabletop200, splits):
    from po_jepa.runtime import data
    for i, (gen, ok) in enumerate([(_current_sha(), True), ("1"*64, False), (None, False)]):
        root = tmp_path/str(i)
        manifests = _synthetic_root(root, gen, splits)
        if ok:
            assert data._v7_cache_metadata(root, splits)["manifest_sha256_by_id"] == manifests
            assert data.approved_cache_metadata(root, splits=splits)["manifest_sha256_by_id"] == manifests
        else:
            for call in (lambda: data._v7_cache_metadata(root, splits), lambda: data.approved_cache_metadata(root, splits=splits)):
                with pytest.raises(ValueError, match="不是当前 tabletop.py"):
                    call()


def test_fit_coarse_code_refuses_old_cache(tmp_path, tabletop200, monkeypatch):
    import importlib.util
    from types import SimpleNamespace
    import torch
    from po_jepa.runtime import cache
    spec_ = importlib.util.spec_from_file_location("fit_coarse_code_tt4", ROOT/"tools/fit_coarse_code.py")
    tool = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(tool)
    monkeypatch.setenv("PO_JEPA_DATASET", "tabletop:200")
    monkeypatch.setenv("PO_JEPA_PROTOCOL", "v7")
    seen = []
    manifest_of = {}

    def fake(path, *, start_tick, duration_cycles, expected_split, device):
        seen.append(int(path.name))
        g = torch.Generator().manual_seed(int(path.name)*100+start_tick)
        return SimpleNamespace(inputs=SimpleNamespace(raw_z=torch.randn(1, 256, 24, generator=g),
                                                      grid=SimpleNamespace(height=16, width=16)),
                               provenance=dict(actual_manifest_sha256=manifest_of[int(path.name)]))
    monkeypatch.setattr(cache, "read_window", fake)
    argv = lambda root: ["--system", "tabletop", "--trajectories", "200", "--features-root", str(root),
                         "--output", str(tmp_path/"c.json")]
    for i, gen in enumerate(("1"*64, None)):            # consistent old or missing generator SHA: refused before any read
        root = tmp_path/f"old{i}"
        manifest_of.update(_synthetic_root(root, gen, ("train", "validation", "test")))
        with pytest.raises(ValueError, match="不是当前 tabletop.py"):
            tool.main(argv(root))
        assert seen == []
    root = tmp_path/"cur"
    manifest_of.update(_synthetic_root(root, _current_sha(), ("train", "validation", "test")))
    manifest_of[5] = "f"*64                              # one window whose manifest is not the approved one
    with pytest.raises(ValueError, match="manifest"):
        tool.main(argv(root))
    assert not (tmp_path/"c.json").exists()
    manifest_of.update(_synthetic_root(tmp_path/"cur2", _current_sha(), ("train", "validation", "test")))
    seen.clear()
    assert tool.main(argv(tmp_path/"cur2")) == 0         # current generator, matching manifests: fitted
    assert sorted(set(seen)) == list(range(160)) and (tmp_path/"c.json").exists()


def test_sigma_z_calibration_refuses_old_cache(tmp_path, tabletop200, monkeypatch):
    """TT5-fix1 (Codex TT5 P1): run.py calibrate reads windows for sigma_z directly; a consistent old-generator root is
    refused before the output folder is made or any window read, and a window whose manifest is not the approved one is
    refused inside calibrate_sigma_z."""
    from types import SimpleNamespace
    import torch
    from po_jepa.runtime import cache, workflow
    monkeypatch.setenv("PO_JEPA_PROTOCOL", "v7")
    seen = []
    monkeypatch.setattr(cache, "read_window", lambda *a, **k: seen.append(a) or pytest.fail("no window may be read"))
    for i, gen in enumerate(("1"*64, None)):
        root = tmp_path/f"old{i}"
        _synthetic_root(root, gen, ("train", "validation", "test"))
        with pytest.raises(ValueError, match="不是当前 tabletop.py"):
            workflow.calibrate_weights(root, tmp_path/f"out{i}", torch.device("cpu"))
        assert seen == [] and not (tmp_path/f"out{i}").exists()
    root = tmp_path/"cur"
    manifests = _synthetic_root(root, _current_sha(), ("train", "validation", "test"))
    approved = workflow.data.approved_cache_metadata(root, splits=("train",))
    assert approved["manifest_sha256_by_id"] == manifests

    def fake(path, **kw):
        tid = int(path.name)
        return SimpleNamespace(inputs=SimpleNamespace(raw_z=torch.zeros(1, 256, 1408)),
                               provenance=dict(actual_manifest_sha256="f"*64 if tid == 40 else manifests[tid]))
    monkeypatch.setattr(cache, "read_window", fake)
    config = dict(calibration=dict(sigma_z_ids=8, sigma_z_ticks=[0, 10, 20]), model=dict(graph=dict(q_seed=1703, q_dim=16)))
    with pytest.raises(ValueError, match="manifest"):
        workflow.calibrate_sigma_z(root, config, approved=approved)            # ids 0, 20, 40, ...: 40 mismatches
    manifests_ok = dict(manifests)
    monkeypatch.setattr(cache, "read_window", lambda path, **kw: SimpleNamespace(
        inputs=SimpleNamespace(raw_z=torch.zeros(1, 256, 1408)),
        provenance=dict(actual_manifest_sha256=manifests_ok[int(path.name)])))
    assert workflow.calibrate_sigma_z(root, config, approved=approved)["sigma_z_ids"] == [i*20 for i in range(8)]

"""DATA8K (2026-12-04): the extended training set (8,000 trajectories = the 2,000-trajectory dataset + 6,000 training-only).

po_jepa/datasets.py: ids 0…1999 keep their 2,000-trajectory splits (train 0…1599, validation 1600…1799, test 1800…1999),
ids 2000…7999 are training only; training samples an index in [0, train) and maps it with train_id (identity for every
other count, so their query sequences are unchanged). The calibration of the 2,000-trajectory dataset is shared.
tools/encode_v7.py reuse: the first 2,000 trajectories are linked from the existing 2,000 cache after re-rendering them.
The encode tests use a small stand-in pair (50 extending 40) patched into datasets in a subprocess, because the real pair
would need 48 GB of fake features.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT))
from po_jepa import datasets  # noqa: E402
from po_jepa.runtime import cache, checks, workflow  # noqa: E402

D2, D8 = datasets.DatasetSpec("van_der_pol", 2000), datasets.DatasetSpec("van_der_pol", 8000)


@pytest.fixture
def active():
    old = datasets.active()
    yield lambda spec: datasets._set_for_tests(spec)
    datasets._set_for_tests(old)


# ---------------------------------------------------------------- splits

def test_extended_splits_keep_validation_and_test():
    assert (D8.train, D8.validation, D8.test) == (7600, 200, 200) and D8.base == D2 and D8.base_count == 2000
    assert D8.split_range("validation") == D2.split_range("validation") == range(1600, 1800)
    assert D8.split_range("test") == D2.split_range("test") == range(1800, 2000)
    train = D8.split_range("train")
    assert list(train) == [*range(1600), *range(2000, 8000)] and len(train) == 7600
    assert all(D8.split_for(t) == D2.split_for(t) for t in range(2000))
    assert all(D8.split_for(t) == "train" for t in range(2000, 8000))
    for t in (0, 1599, 2000, 7999):
        assert t in train
    for t in (1600, 1799, 1800, 1999, 8000, -1):
        assert t not in train
    import numpy as np
    assert np.int64(2500) in train and np.int64(1700) not in train
    with pytest.raises(ValueError):
        D8.check_id(8000)
    assert D8.tag == "van_der_pol-8000" and D8.calibration_tag == D2.tag == D2.calibration_tag


def test_extended_evaluation_windows_are_the_base_ones():
    assert datasets.validation_ids(D8) == datasets.validation_ids(D2)
    for t in range(1800, 2000):
        assert datasets.test_start_ticks(t, D8) == datasets.test_start_ticks(t, D2)
        assert datasets.donor_id(t, D8) == datasets.donor_id(t, D2)


def test_train_id_maps_onto_the_training_ids():
    assert [D8.train_id(i) for i in range(D8.train)] == list(D8.split_range("train"))
    for spec in (datasets.DatasetSpec("double_well", 200), datasets.DatasetSpec("double_well", 40), D2,
                 datasets.DatasetSpec("advection_diffusion", 500)):
        assert spec.base is None and spec.calibration_tag == spec.tag
        assert [spec.train_id(i) for i in range(spec.train)] == list(range(spec.train)) == list(spec.split_range("train"))
    for bad in (-1, 7600, 1.0, None):
        with pytest.raises(ValueError):
            D8.train_id(bad)


def test_id_ranges_refuses_bad_pieces():
    for bad in ((), (range(0, 5), range(3, 8)), (range(0, 5), range(5, 8)), (range(0, 5, 2),), (range(4, 0),), ([1, 2],)):
        with pytest.raises(ValueError):
            datasets.IdRanges(*bad)
    r = datasets.IdRanges(range(0, 3), range(5, 7))
    assert tuple(r) == (0, 1, 2, 5, 6) and r[3] == 5 and 4 not in r


def test_only_the_registered_extension_exists():
    assert datasets.EXTENDED == {8000: 2000} and 8000 in datasets.COUNTS
    with pytest.raises(ValueError):
        datasets.DatasetSpec("van_der_pol", 4000)
    assert datasets.parse("van_der_pol~mu=1:8000").base == datasets.DatasetSpec("van_der_pol", 2000, "mu=1")


# ---------------------------------------------------------------- training samples, calibration

def _old_sequence(spec, config):
    """The query sequence as written before DATA8K (randint over [0, train), no mapping)."""
    g = torch.Generator(device="cpu").manual_seed(config["randomness"]["window_seed"])
    rows = []
    for _ in range(config["training"]["updates_per_condition"]):
        for _ in range(config["training"]["microbatch"]):
            tid = int(torch.randint(spec.train, (), generator=g))
            start = int(torch.randint(21, (), generator=g))
            durations = config["queries"]["jepa_duration_cycles"]
            rows.append((tid, start, durations[int(torch.randint(len(durations), (), generator=g))]))
    return rows


def test_query_sequence_unchanged_for_2000_and_train_only_for_8000(active):
    from po_jepa.runtime import learning
    config = checks.load_protocol()
    active(D2)
    seq, _ = learning.make_query_sequence(config)
    flat = [(q.trajectory_id, q.start_tick, q.duration_cycles) for row in seq for q in row]
    assert flat == _old_sequence(D2, config)
    active(D8)
    seq8, _ = learning.make_query_sequence(config)
    tids = [q.trajectory_id for row in seq8 for q in row]
    assert all(D8.split_for(t) == "train" for t in tids) and max(tids) >= 2000 and min(tids) < 1600
    # same generator stream: start ticks and durations are drawn identically, only the trajectory index is mapped
    old8 = _old_sequence(D8, config)
    assert [(D8.train_id(t), s, d) for t, s, d in old8] == [(q.trajectory_id, q.start_tick, q.duration_cycles) for row in seq8 for q in row]
    check_seq = checks.make_query_sequence()
    assert all(D8.split_for(q.trajectory_id) == "train" for row in check_seq for q in row)


def test_calibration_is_shared_and_never_written_from_8000(active, monkeypatch):
    active(D2)
    path2 = checks.v7_calibration_path()
    active(D8)
    assert checks.v7_calibration_path() == path2 and "van_der_pol-2000-u" in path2.name
    monkeypatch.setattr(checks, "v7_calibration_path", lambda: pytest.fail("must refuse before touching the file"))
    with pytest.raises(ValueError, match="扩训练集"):
        workflow.write_v7_calibration(dict(sigma_z=1.), "test")
    with pytest.raises(ValueError, match="扩训练集"):
        workflow.calibrate_weights("features", Path("out"), "cpu")


def test_sigma_z_ids_are_training_ids(active, monkeypatch):
    from types import SimpleNamespace
    seen = []
    def read_window(path, **kw):
        seen.append((int(Path(path).name), kw["expected_split"]))
        return SimpleNamespace(inputs=SimpleNamespace(raw_z=torch.zeros(1, 256, 1408)))
    monkeypatch.setattr(workflow.data.cache, "read_window", read_window)
    config = dict(calibration=dict(sigma_z_ids=8, sigma_z_ticks=[0, 10, 20]), model=dict(graph=dict(q_seed=1703, q_dim=16)))
    active(D8)
    out = workflow.calibrate_sigma_z("feat", config)
    ids = [D8.train_id(int(i*D8.train/8)) for i in range(8)]
    assert out["sigma_z_ids"] == ids and max(ids) >= 2000
    assert len(seen) == 24 and all(split == "train" and tid in D8.split_range("train") for tid, split in seen)
    active(D2)
    assert workflow.calibrate_sigma_z("feat", config)["sigma_z_ids"] == [int(i*1600/8) for i in range(8)]


# ---------------------------------------------------------------- run.py

def _run_py(argv, tmp_path):
    import run
    feats = tmp_path/"feats"; feats.mkdir(exist_ok=True)
    return run.main([*argv, "--features-root", str(feats), "--output", str(tmp_path/"out"), "--device", "cpu"])


@pytest.mark.parametrize("command", ["calibrate", "calibrate-addon", "check-addon"])
def test_run_refuses_calibration_on_8000(command, tmp_path, capsys):
    with pytest.raises(SystemExit):
        _run_py([command, "--system", "van_der_pol", "--trajectories", "8000", "--updates", "20000"], tmp_path)
    assert "8000" in capsys.readouterr().err


def test_open_file_limit(monkeypatch):
    import argparse
    import resource
    import run
    calls = []
    parser = argparse.ArgumentParser()
    monkeypatch.setattr(parser, "error", lambda message: (_ for _ in ()).throw(SystemExit(message)))
    monkeypatch.setattr(resource, "setrlimit", lambda kind, value: calls.append(value))
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (1024, 1 << 20))
    run._open_files(parser)
    assert calls == [(run.OPEN_FILES, 1 << 20)]
    calls.clear()
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (1024, 4096))
    with pytest.raises(SystemExit, match="ulimit -n"):
        run._open_files(parser)
    assert calls == [(4096, 4096)]
    calls.clear()
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    run._open_files(parser)
    assert calls == []


# ---------------------------------------------------------------- encode_v7 reuse (stand-in pair 50 = 40 + 10)

WRAPPER = """
import os, runpy, sys
sys.path.insert(0, {src!r})
from po_jepa import datasets
datasets.COUNTS = datasets.COUNTS + (50,)
datasets.EXTENDED = {{**datasets.EXTENDED, 50: 40}}
sys.argv = [{tool!r}, *sys.argv[1:]]
i = sys.argv.index("--trajectories"); s = sys.argv[sys.argv.index("--system")+1]
datasets._set_for_tests(datasets.parse(s + ":" + sys.argv[i+1]))
runpy.run_path({tool!r}, run_name="__main__")
"""


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env.update(PYTHONPATH=str(SRC), OMP_NUM_THREADS="2")
    return env


def _tool(tmp, mode, count, *extra):
    wrapper = tmp/"wrapper.py"
    if not wrapper.exists():
        wrapper.write_text(WRAPPER.format(src=str(SRC), tool=str(ROOT/"tools/encode_v7.py")))
    return subprocess.run([sys.executable, "-B", str(wrapper), mode, "--system", "van_der_pol", "--trajectories", str(count), *extra],
                          env=_env(), capture_output=True, text=True)


def _as_real(root):
    """Turn a fake-encoder cache into one that claims the real encoder (as the `real` fixtures of other tests do in memory)."""
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        m = json.loads((folder/"manifest.json").read_bytes())
        m["generation"].update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=cache.CHECKPOINT_SHA,
                               encoder_load_report=dict(sha256=cache.CHECKPOINT_SHA, encoder_key="target_encoder", strict=True,
                                                        missing_keys=[], unexpected_keys=[]))
        for name in ("manifest.json", "COMPLETE.json"):
            (folder/name).unlink()
        cache._write_json(folder/"manifest.json", m)
        cache._write_json(folder/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(folder/"manifest.json")))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    cache._write_json(path, value)


def _job(tmp, src, name, condition="po_jepa_full", seed=1703, digest=None, dataset="van_der_pol-40", edit=None, updates=3,
         resume_from=None):
    """A finished `run.py run` job folder (<dir>/run/job/) that trained on the features `src`: job.json, report.json with the
    preflight cache identity, and training/<condition>/ with an update ledger whose feature collections name the source
    manifests (the shape v7jobs.run_job and comparison.run_prepared_condition write). `edit(job_dir, root)` tampers with it."""
    top = tmp/name
    if top.exists():
        return top
    job, root = top/"run"/"job", top/"run"/"job"/"training"/condition
    report = json.loads((src/"report.json").read_bytes())
    registered = {r["trajectory_id"]: r["manifest_sha256"] for r in report["records"]}
    meta = dict(condition=condition, dataset=dataset, seed=seed, updates=3, resume_from=resume_from, training_run=None)
    _write(job/"job.json", meta)
    _write(job/"preregistration.json", dict(seed=seed, protocol="v7"))
    identity = dict(encode_report_sha256=digest or cache.file_sha(src/"report.json"), system="van_der_pol", dataset_count=40)
    _write(job/"report.json", dict(job=meta, preflight=dict(cache_identity=identity)))
    _write(job/"COMPLETE.json", dict(report_sha256=cache.file_sha(job/"report.json")))
    batches = ((0, 5, 31), (7, 7, 12))
    for k in range(1, updates+1):            # updates alternate between two collections (the ledger reuses collections)
        rows = [dict(trajectory_id=t, split="train", cache_manifest_sha256=registered[t]) for t in batches[(k-1) % 2]]
        coll = dict(schema="F03_ordered_window_collection_v1", rows=rows)
        d = hashlib.sha256(cache._json_bytes(coll)).hexdigest()
        if k <= 2:
            _write(root/"source-collections"/f"feature_windows-{d}.json", coll)
        (root/"updates").mkdir(parents=True, exist_ok=True)
        (root/"updates"/f"{k:04d}.json").write_text(json.dumps(dict(condition=condition, completed_updates=k,
                                                                    provenance=dict(feature_manifest_sha256=d))))
    _write(root/"report.json", dict(condition=condition, completed_updates=updates))
    _write(root/"COMPLETE.json", dict(report_sha256=cache.file_sha(root/"report.json")))
    if edit is not None:
        edit(job, root)
    return top


def _encode(tmp, src, out, jobs=None):
    jobs = jobs if jobs is not None else [_job(tmp, src, f"job-{src.name}")]
    return _tool(tmp, "encode", 50, "--output", str(out), "--fake-encoder", "--device", "cpu", "--from", str(src),
                 *(a for j in jobs for a in ("--training-run", str(j))))


def _reuse(tmp, src, out, *extra, jobs=None):
    jobs = jobs if jobs is not None else [_job(tmp, src, f"job-{src.name}")]
    return _tool(tmp, "reuse", 50, "--from", str(src), "--output", str(out), *(a for j in jobs for a in ("--training-run", str(j))),
                 *extra)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data8k")
    src = tmp/"van_der_pol-40"
    for mode, extra in (("encode", ["--fake-encoder", "--device", "cpu"]), ("finalize", [])):
        r = _tool(tmp, mode, 40, "--output", str(src), *extra)
        assert r.returncode == 0, r.stderr
    _as_real(src)
    r = _tool(tmp, "finalize", 40, "--output", str(src))
    assert r.returncode == 0, r.stderr
    return tmp, src


def test_reuse_links_verified_base_and_encodes_only_new(source):
    tmp, src = source
    out = tmp/"van_der_pol-50"
    r = _tool(tmp, "finalize", 50, "--output", str(out))
    assert r.returncode != 0
    r = _tool(tmp, "encode", 50, "--output", str(out), "--fake-encoder", "--device", "cpu")
    assert r.returncode != 0 and "--training-run" in r.stderr           # the extended encode checks the trainings too
    assert not out.exists()
    r = _encode(tmp, src, out)
    assert r.returncode == 0, r.stderr
    assert sorted(int(p.name) for p in out.iterdir()) == list(range(40, 50))      # encode skips the base ids
    r = _tool(tmp, "finalize", 50, "--output", str(out))
    assert r.returncode != 0 and "reuse" in r.stderr
    r = _reuse(tmp, src, out)
    assert r.returncode == 0, r.stderr
    for t in range(40):
        a, b = out/f"{t:04d}", src/f"{t:04d}"
        assert os.path.samefile(a/"raw_z.npy", b/"raw_z.npy") and os.path.samefile(a/"states.npy", b/"states.npy")
        m, m0 = json.loads((a/"manifest.json").read_bytes()), json.loads((b/"manifest.json").read_bytes())
        reused = m.pop("reused_from")
        assert m == dict(m0, dataset_count=50) and reused["dataset"] == "van_der_pol-40" and reused["link"] == ["hardlink"]
        assert reused["manifest_sha256"] == cache.file_sha(b/"manifest.json")
    r = _tool(tmp, "finalize", 50, "--output", str(out))
    assert r.returncode == 0, r.stderr
    report = json.loads((out/"report.json").read_bytes())
    assert report["dataset_count"] == 50 and report["splits"] == dict(train=42, validation=4, test=4)
    assert report["reused_from"] == dict(dataset="van_der_pol-40", trajectories=40,
                                         report_sha256=cache.file_sha(src/"report.json"))
    split = {r["trajectory_id"]: r["split"] for r in report["records"]}
    assert [split[t] for t in (0, 31, 32, 35, 36, 39, 40, 49)] == ["train", "train", "validation", "validation", "test", "test",
                                                                    "train", "train"]
    # rerun: nothing changes
    before = cache.file_sha(out/"0005"/"manifest.json")
    assert _reuse(tmp, src, out).returncode == 0
    assert cache.file_sha(out/"0005"/"manifest.json") == before


def _tampered(tmp, src, name, edit):
    bad = tmp/name
    if bad.exists():
        return bad
    subprocess.run(["cp", "-a", str(src), str(bad)], check=True)
    folder = bad/"0003"
    m = json.loads((folder/"manifest.json").read_bytes())
    edit(m, folder)
    for n in ("manifest.json", "COMPLETE.json"):
        (folder/n).unlink()
    cache._write_json(folder/"manifest.json", m)
    cache._write_json(folder/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(folder/"manifest.json")))
    r = _tool(tmp, "finalize", 40, "--output", str(bad))
    assert r.returncode == 0, r.stderr
    return bad


def _frame(m, folder):
    m["frames"][0]["image_sha256"] = "0"*64


def _states(m, folder):
    import numpy as np
    s = np.load(folder/"states.npy"); s[3, 0] += 1e-12; (folder/"states.npy").unlink(); np.save(folder/"states.npy", s)
    m["states_sha256"] = cache.file_sha(folder/"states.npy")


def _controls(m, folder):
    m["controls"]["values"][0][0] += 1e-9


def _rng(m, folder):
    m["rng"]["preprocess_seed"] += 1


def _synthetic(m, folder):
    m["generation"]["evidence_role"] = "synthetic_development_only"


@pytest.mark.parametrize("edit,match", [(_frame, "frames differ"), (_states, "states differ"), (_controls, "controls differ"),
                                        (_rng, "seeds differ"), (_synthetic, "真实编码器")])
def test_reuse_refuses_a_source_that_differs(source, edit, match):
    tmp, src = source
    bad = _tampered(tmp, src, f"bad-{edit.__name__}", edit)
    out = tmp/f"out-{edit.__name__}"
    r = _reuse(tmp, bad, out)
    assert r.returncode != 0 and match in r.stderr, r.stderr
    assert not (out/"0003"/"COMPLETE.json").exists()


def test_reuse_refuses_wrong_sources(source):
    tmp, src = source
    r = _tool(tmp, "reuse", 40, "--from", str(src), "--output", str(tmp/"x"), "--training-run", str(_job(tmp, src, "job-ok")))
    assert r.returncode != 0 and "扩训练集" in r.stderr
    r = _tool(tmp, "reuse", 50, "--output", str(tmp/"x"))
    assert r.returncode != 0 and "--from" in r.stderr
    r = _reuse(tmp, src, tmp/"x", jobs=[])
    assert r.returncode != 0 and "--training-run" in r.stderr
    r = _tool(tmp, "encode", 40, "--from", str(src), "--output", str(tmp/"x"), "--fake-encoder", "--device", "cpu")
    assert r.returncode != 0 and "--from" in r.stderr
    (tmp/"empty").mkdir(exist_ok=True)
    r = _reuse(tmp, tmp/"empty", tmp/"x", jobs=[_job(tmp, src, "job-ok")])
    assert r.returncode != 0 and "finalize" in r.stderr
    r = _reuse(tmp, src, tmp/"y", "--splits", "test")
    assert r.returncode != 0 and "三个划分" in r.stderr


def test_finalize_refuses_a_base_id_that_was_not_reused(source):
    tmp, src = source
    out = tmp/"mixed"
    assert _reuse(tmp, src, out).returncode == 0
    assert _encode(tmp, src, out).returncode == 0
    folder = out/"0002"
    m = json.loads((folder/"manifest.json").read_bytes()); m.pop("reused_from")
    for n in ("manifest.json", "COMPLETE.json"):
        (folder/n).unlink()
    cache._write_json(folder/"manifest.json", m)
    cache._write_json(folder/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(folder/"manifest.json")))
    r = _tool(tmp, "finalize", 50, "--output", str(out))
    assert r.returncode != 0 and "not reused" in r.stderr


def _report_edited(job, root):
    m = json.loads((job/"report.json").read_bytes()); m["note"] = "edited"; _write(job/"report.json", m)


def _evaluate_only(job, root):
    for name in ("job.json", "report.json"):
        m = json.loads((job/name).read_bytes())
        if name == "job.json":
            m["training_run"] = "../elsewhere"
        else:
            m["job"]["training_run"] = "../elsewhere"
        _write(job/name, m)
    _write(job/"COMPLETE.json", dict(report_sha256=cache.file_sha(job/"report.json")))


def _ledger_gap(job, root):
    (root/"updates"/"0002.json").unlink()


def _recollect(root, number, edit):
    """Change the collection of one update and register it consistently (new content hash, file, update record)."""
    u = json.loads((root/"updates"/f"{number:04d}.json").read_bytes())
    old = root/"source-collections"/f"feature_windows-{u['provenance']['feature_manifest_sha256']}.json"
    coll = json.loads(old.read_bytes()); edit(coll["rows"])
    d = hashlib.sha256(cache._json_bytes(coll)).hexdigest()
    _write(root/"source-collections"/f"feature_windows-{d}.json", coll)
    u["provenance"]["feature_manifest_sha256"] = d; _write(root/"updates"/f"{number:04d}.json", u)


def _other_features(job, root):
    """Update 2 trained on a manifest the source does not hold."""
    _recollect(root, 2, lambda rows: rows[1].update(cache_manifest_sha256="e"*64))


def _validation_row(job, root):
    _recollect(root, 1, lambda rows: rows[0].update(trajectory_id=33, split="train"))


def _tampered_collection(job, root):
    u = json.loads((root/"updates"/"0003.json").read_bytes())
    path = root/"source-collections"/f"feature_windows-{u['provenance']['feature_manifest_sha256']}.json"
    coll = json.loads(path.read_bytes()); coll["rows"][0]["trajectory_id"] = 1; path.unlink(); cache._write_json(path, coll)


def test_reuse_refuses_features_other_than_the_trained_ones(source):
    """Codex DATA8K1 F1, DATA8K1-fix1 #1: the trainings must be finished trainings on the source as it is now, down to the
    manifest of every trajectory their updates used."""
    tmp, src = source
    cases = (([_job(tmp, src, "job-other", digest="f"*64)], "训练时用的特征"),
             ([_job(tmp, src, "job-ok"), _job(tmp, src, "job-ds", dataset="van_der_pol-200")], "不是在"),
             ([_job(tmp, src, "job-id", condition="identity")], "不是在"),
             ([_job(tmp, src, "job-eval", edit=_evaluate_only)], "不是在"),
             ([_job(tmp, src, "job-rep", edit=_report_edited)], "COMPLETE.json 登记的 SHA 不符"),
             ([_job(tmp, src, "job-gap", edit=_ledger_gap)], "更新记录不是"),
             ([_job(tmp, src, "job-feat", edit=_other_features)], "不是源 report 登记的"),
             ([_job(tmp, src, "job-val", edit=_validation_row)], "不是源 report 登记的"),
             ([_job(tmp, src, "job-coll", edit=_tampered_collection)], "内容不符"),
             ([_job(tmp, src, "job-ok"), _job(tmp, src, "job-ok2")], "重复"),
             ([tmp/"no-job"], "不是训练完"))
    for jobs, match in cases:
        r = _reuse(tmp, src, tmp/"z", jobs=jobs)
        assert r.returncode != 0 and match in r.stderr, (jobs, r.stderr)
        assert not (tmp/"z"/"0000").exists()
    r = _reuse(tmp, src, tmp/"z-two", jobs=[_job(tmp, src, "job-ok"), _job(tmp, src, "job-tf", condition="matched_transformer"),
                                           _job(tmp, src, "job-s2", seed=1704)])
    assert r.returncode == 0, r.stderr
    # a trajectory re-encoded after finalize (manifest + COMPLETE rewritten consistently, report.json left as it was)
    stale = tmp/"stale"
    subprocess.run(["cp", "-a", str(src), str(stale)], check=True)
    folder = stale/"0004"
    m = json.loads((folder/"manifest.json").read_bytes()); m["created_note"] = "re-encoded"
    for n in ("manifest.json", "COMPLETE.json"):
        (folder/n).unlink()
    cache._write_json(folder/"manifest.json", m)
    cache._write_json(folder/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(folder/"manifest.json")))
    r = _reuse(tmp, stale, tmp/"z2")
    assert r.returncode != 0 and "registered" in r.stderr, r.stderr
    assert not (tmp/"z2"/"0004"/"COMPLETE.json").exists()


def _encoder_key(m, folder):
    m["generation"]["encoder_load_report"]["encoder_key"] = "encoder"


def _upstream(m, folder):
    m["generation"]["upstream_commit"] = "0"*40


@pytest.mark.parametrize("edit", [_encoder_key, _upstream])
def test_reuse_checks_the_encoder_identity(source, edit):
    tmp, src = source
    bad = _tampered(tmp, src, f"bad-{edit.__name__}", edit)
    r = _reuse(tmp, bad, tmp/f"out-{edit.__name__}")
    assert r.returncode != 0 and "encoder/preprocess identity" in r.stderr, r.stderr


def test_rerun_rechecks_completed_targets(source):
    """Codex DATA8K1-fix1 #2: a completed target is bound again to the current source, not only to itself."""
    tmp, src = source
    out = tmp/"recheck"
    assert _reuse(tmp, src, out).returncode == 0
    # target features replaced and the target manifest + COMPLETE rewritten consistently (reused_from kept)
    folder = out/"0006"
    feat = folder/"raw_z.npy"
    data = bytearray(feat.read_bytes()); feat.unlink(); data[-1] ^= 1; feat.write_bytes(bytes(data))
    m = json.loads((folder/"manifest.json").read_bytes()); m["feature_sha256"] = cache.file_sha(feat)
    _write(folder/"manifest.json", m)
    _write(folder/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(folder/"manifest.json")))
    r = _reuse(tmp, src, out)
    assert r.returncode != 0 and "deviates from the current" in r.stderr, r.stderr
    # a source trajectory re-encoded after the target was completed (source report not redone)
    out2, moved = tmp/"recheck2", tmp/"moved-src"
    subprocess.run(["cp", "-a", str(src), str(moved)], check=True)
    jobs = [_job(tmp, moved, "job-moved")]
    assert _reuse(tmp, moved, out2, jobs=jobs).returncode == 0
    sm = json.loads((moved/"0009"/"manifest.json").read_bytes()); sm["note"] = "re-encoded"
    _write(moved/"0009"/"manifest.json", sm)
    _write(moved/"0009"/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(moved/"0009"/"manifest.json")))
    r = _reuse(tmp, moved, out2, jobs=jobs)
    assert r.returncode != 0 and "registered" in r.stderr, r.stderr


def test_long_ledgers_and_resumed_trainings_are_accepted(source):
    """Codex DATA8K1-fix2 #1, #2: update files are {step:04d}.json, five digits from 10,000 on, and are compared as a set; a
    resumed job whose training had already finished points back to it through resume_from."""
    tmp, src = source
    long = _job(tmp, src, "job-long", updates=10001)
    r = _reuse(tmp, src, tmp/"z-long", jobs=[long])
    assert r.returncode == 0, r.stderr
    # resumed job: its own folder has no training/<condition>/, the training is in the folder resume_from names
    old = _job(tmp, src, "job-old")
    new = tmp/"job-old-resume1"/"run"/"job"
    new.mkdir(parents=True)
    for name in ("preregistration.json", "report.json", "COMPLETE.json"):
        (new/name).write_bytes((old/"run"/"job"/name).read_bytes())
    meta = json.loads((old/"run"/"job"/"job.json").read_bytes()); meta["resume_from"] = str(old)
    _write(new/"job.json", meta)
    rep = json.loads((new/"report.json").read_bytes()); rep["job"] = meta; _write(new/"report.json", rep)
    _write(new/"COMPLETE.json", dict(report_sha256=cache.file_sha(new/"report.json")))
    r = _reuse(tmp, src, tmp/"z-res", jobs=[tmp/"job-old-resume1"])
    assert r.returncode == 0, r.stderr
    # the chain must stay on the same training
    meta2 = dict(meta, resume_from=str(_job(tmp, src, "job-other-seed", seed=1704)))
    bad = tmp/"job-bad-resume1"/"run"/"job"
    bad.mkdir(parents=True)
    (bad/"preregistration.json").write_bytes((new/"preregistration.json").read_bytes())
    _write(bad/"job.json", meta2)
    _write(bad/"report.json", dict(rep, job=meta2))
    _write(bad/"COMPLETE.json", dict(report_sha256=cache.file_sha(bad/"report.json")))
    r = _reuse(tmp, src, tmp/"z-bad", jobs=[tmp/"job-bad-resume1"])
    assert r.returncode != 0 and "续训链" in r.stderr, r.stderr


def test_extended_encode_checks_the_trainings_first(source):
    """Codex DATA8K1-fix2 #3: the extended encode names the same trainings and stops before encoding when they do not hold."""
    tmp, src = source
    out = tmp/"enc-bad"
    r = _encode(tmp, src, out, jobs=[_job(tmp, src, "job-gap", edit=_ledger_gap)])
    assert r.returncode != 0 and "更新记录不是" in r.stderr and not out.exists()


# ---------------------------------------------------------------- job file of the data-amount control

def _jobs(argv):
    sys.path.insert(0, str(ROOT/"tools"))
    import make_small_validation_jobs as m
    return m, m.job_lines(argv.pop("stage"), **argv)


def test_scale_data_job_file(tmp_path):
    m, lines = _jobs(dict(stage="scale-data", scales=("30m",), scenes=("van_der_pol",)))
    import run_jobs
    path = tmp_path/"jobs.txt"; path.write_text("\n".join(lines)+"\n")
    sections = {s["name"]: s["commands"] for s in run_jobs.parse_sections(path)}
    assert list(sections) == ["S30m-N8000-A", "S30m-N8000-B", "S30m-N8000-D", "S30m-N8000-E", "S30m-N8000-F"]
    a = sections["S30m-N8000-A"]
    assert a[0] == ("python tools/encode_v7.py reuse --system van_der_pol --trajectories 8000 "
                    "--from ../../features-v7/van_der_pol-2000 --output ../../features-v7/van_der_pol-8000 "
                    + " ".join(f"--training-run {m.scale_root('30m')}/van_der_pol/seed{m.SEED}/{c}"
                               for c in ("po_jepa_full", "matched_transformer")))
    assert all(f"--output {m.scale_root('30m')}/van_der_pol/seed{m.SEED}/{c}" in " ".join(m.scale_lines(("30m",), ("van_der_pol",)))
               for c in ("po_jepa_full", "matched_transformer"))
    runs2000 = " --from ../../features-v7/van_der_pol-2000 " + " ".join(
        f"--training-run {m.scale_root('30m')}/van_der_pol/seed{m.SEED}/{c}" for c in ("po_jepa_full", "matched_transformer"))
    assert [c.split("--shard ")[1] for c in a[1:]] == ["0/2" + runs2000, "1/2" + runs2000]
    assert all(" encode " in c and "--fake" not in c for c in a[1:])
    assert any("--stop-if-blocked" in line for line in lines if line.startswith("#"))
    runs = sections["S30m-N8000-D"]
    # LSCORE：最后一条是“不动”（identity，主分数的分母）
    assert [c.split("--condition ")[1].split()[0] for c in runs] == ["po_jepa_full", "matched_transformer", "identity"]
    ladder = [c for c in m.scale_lines(("30m",), ("van_der_pol",)) if c.startswith("python run.py run")]
    for run_line, base_line in zip(runs, ladder):
        # same command as the 2000-trajectory line of the tier except the count, the features and the result root
        assert run_line == (base_line.replace("--trajectories 2000", "--trajectories 8000")
                            .replace("van_der_pol-2000", "van_der_pol-8000")
                            .replace("be-paint-s30m/", "be-paint-s30m-n8000/"))
    assert not any(" calibrate" in c or " check " in c for cs in sections.values() for c in cs)
    assert len(sections["S30m-N8000-F"]) == 2 and all("po_jepa_full" in c for c in sections["S30m-N8000-F"])
    _, two = _jobs(dict(stage="scale-data", scales=("30m",), scenes=None))
    assert sum(c.startswith("python run.py run") for c in two) == 6 and sum(c.startswith("python tools/encode_v7.py reuse") for c in two) == 2   # 4 训练 + 2 identity


def test_scale_data_reuse_names_every_seed():
    """Codex DATA8K1-fix1 #4: with several seeds the reuse line names the 2,000-trajectory trainings of every seed."""
    m, lines = _jobs(dict(stage="scale-data", scales=("30m",), scenes=("double_well",), seeds=(1703, 1704)))
    reuse = [c for c in lines if c.startswith("python tools/encode_v7.py reuse")]
    runs = reuse[0].split(" --training-run ")[1:]
    assert len(reuse) == 1 and sorted(runs) == sorted(f"{m.scale_root('30m')}/double_well/seed{s}/{c}"
                                                      for s in (1703, 1704) for c in ("po_jepa_full", "matched_transformer"))


@pytest.mark.parametrize("argv", [dict(stage="scale-data", scales=("10m",), scenes=None),
                                  dict(stage="scale-data", scales=("30m",), scenes=("advection_diffusion",)),
                                  dict(stage="scale-data", scales=("30m",), scenes=None, conditions=("po_jepa_full",)),
                                  dict(stage="scale-data", scales=None, scenes=None)])
def test_scale_data_refuses(argv):
    with pytest.raises(ValueError):
        _jobs(argv)

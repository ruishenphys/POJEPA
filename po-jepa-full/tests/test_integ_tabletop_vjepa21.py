"""Integration of the tabletop chain (TT4..TT8-fix2, TT6-fix1) with ENC21 (V-JEPA 2.1 encoder knob).

Checks that only make sense once both are on one tree:
- make_tabletop_jobs --encoder vjepa21 names the paired main dataset tabletop~encoder=vjepa21,pairs=1,tubelet=pair and
  writes the job layout of the 2026-12-17 encode sheet (20 encode, 5 finalize, 6 truth lines);
- encode_v7 (fake encoder) on that dataset encodes a parent and its branch, the manifests carry both the ENC21 encoder
  sources and the TT6-fix1 / TT7 acceptance record (readout pusher_camera, branch record);
- finalize lists parents and branches of the paired training split."""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from po_jepa import datasets, encoders, variants  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import make_tabletop_jobs  # noqa: E402

MAIN21 = "encoder=vjepa21,pairs=1,tubelet=pair"
BASE = 1_000_000


@pytest.fixture
def restore():
    old = datasets.active()
    yield
    datasets._set_for_tests(old)


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env.update(PYTHONPATH=str(ROOT/"src"), OMP_NUM_THREADS="2")
    return env


def test_main_dataset_string_is_canonical():
    assert variants.format(variants.TABLETOP, variants.parse(variants.TABLETOP, "tubelet=pair,pairs=1,encoder=vjepa21")) == MAIN21
    assert set(variants.TABLETOP_KNOBS) == {"family", "pairs", "tubelet", "encoder"}


def test_jobs_for_vjepa21():
    lines = make_tabletop_jobs.lines("vjepa21", truth="../truth-tabletop")
    body = [x for x in lines if not x.startswith("#")]
    enc = [x for x in body if " encode " in x]
    fin = [x for x in body if " finalize " in x]
    truth = [x for x in body if "tabletop_generate.py" in x]
    assert (len(enc), len(fin), len(truth)) == (20, 5, 6)
    main = "../features-tabletop/vjepa21/tabletop~" + MAIN21 + "-2000"
    assert sum(f"--variant {MAIN21} " in x and f"--output {main} " in x for x in enc) == 4
    assert all("--checkpoint ../checkpoints/vjepa2_1_vitg_384.pt" in x for x in enc)
    assert all("encoder=vjepa21" in x.split("--variant ")[1].split()[0] for x in enc+fin)
    for fam in variants.TABLETOP_FAMILIES:
        tag = f"encoder=vjepa21,family={fam},tubelet=pair"
        assert sum(f"--variant {tag} " in x and "--splits test" in x for x in enc) == 4
    # the main dataset's truth export: parents 0..1999 and branches 1000000..1001599 in two runs with their own summaries
    main_truth = [x for x in truth if "--family train" in x]
    assert [x.split("--ids ")[1].split()[0] for x in main_truth] == ["0:2000", "1000000:1001600"]
    assert all("--summary summary_" in x for x in main_truth)


def test_encode_paired_vjepa21_parent_and_branch(tmp_path, restore):
    pytest.importorskip("mujoco")
    out = tmp_path/f"tabletop~{MAIN21}-40"
    base = [sys.executable, "-B", str(ROOT/"tools/encode_v7.py")]
    args = ["--system", "tabletop", "--variant", MAIN21, "--trajectories", "40", "--splits", "train", "--output", str(out)]
    r = subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu", "--shard", f"5/{BASE}"], env=_env(),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert sorted(p.name for p in out.iterdir()) == ["0005", "1000005"]
    datasets._set_for_tests(datasets.DatasetSpec("tabletop", 40, MAIN21))
    s = datasets.active()
    assert s.knobs.encoder == "vjepa21" and s.knobs.pairs == 1
    d = s.branch_first_diff(BASE+5)
    z_p, z_b = np.load(out/"0005/raw_z.npy"), np.load(out/"1000005/raw_z.npy")
    assert np.array_equal(z_p[:d+1], z_b[:d+1]) and not np.array_equal(z_p[d+1], z_b[d+1])
    m_p = json.loads((out/"0005/manifest.json").read_text(encoding="utf-8"))
    m_b = json.loads((out/"1000005/manifest.json").read_text(encoding="utf-8"))
    for m in (m_p, m_b):
        assert m["variant"] == MAIN21
        assert {"src/po_jepa/encoders.py", "src/po_jepa/vjepa21.py"} <= set(m["generation"]["generator_source_sha256"])
        assert m["tabletop_acceptance"]["readout"] == "pusher_camera"
    assert m_p["tabletop_acceptance"]["paired"] is True
    # a branch lives in its parent's environment: its stream seeds are the parent's (TT7), not drawn from the branch id
    assert m_b["tabletop_acceptance"]["stream_entropy"] == m_p["tabletop_acceptance"]["stream_entropy"]
    assert m_b["tabletop_acceptance"]["attempt"] == m_p["tabletop_acceptance"]["attempt"]
    assert m_b["tabletop_acceptance"]["branch"]["parent_id"] == 5 and m_b["tabletop_acceptance"]["branch"]["first_diff"] == d
    assert encoders.REGISTRY["vjepa21"].checkpoint_sha256
    # finalize lists the whole paired training split (32 parents + 32 branches), 2 encoded
    r = subprocess.run(base+["finalize"]+args, env=_env(), capture_output=True, text=True)
    assert r.returncode != 0 and "还有 62 条没编码完" in r.stderr


def _as_real(folder, sha):
    """a fake-encoder trajectory turned into one that claims real weights `sha` (as test_enc21_encoder._as_real)."""
    from po_jepa.runtime import cache
    m = json.loads((folder/"manifest.json").read_bytes())
    m["generation"].update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=sha,
                           encoder_load_report=dict(sha256=sha, encoder_key="target_encoder", strict=True,
                                                    missing_keys=[], unexpected_keys=[]))
    for name in ("manifest.json", "COMPLETE.json"):
        (folder/name).unlink()
    cache._write_json(folder/"manifest.json", m)
    cache._write_json(folder/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(folder/"manifest.json")))


def test_cache_reader_takes_a_vjepa21_branch_only_with_21_weights(tmp_path, restore):
    pytest.importorskip("mujoco")
    import shutil
    from po_jepa.runtime import cache
    out = tmp_path/f"tabletop~{MAIN21}-40"
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), "encode", "--system", "tabletop", "--variant", MAIN21,
                        "--trajectories", "40", "--splits", "train", "--output", str(out), "--fake-encoder", "--device", "cpu",
                        "--shard", f"5/{BASE}"], env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    good, bad = tmp_path/"good"/f"{BASE+5}", tmp_path/"bad"/f"{BASE+5}"
    shutil.copytree(out/f"{BASE+5}", good); shutil.copytree(out/f"{BASE+5}", bad)
    _as_real(good, encoders.REGISTRY["vjepa21"].checkpoint_sha256); _as_real(bad, cache.CHECKPOINT_SHA)
    datasets._set_for_tests(datasets.DatasetSpec("tabletop", 40, MAIN21))
    s = datasets.active()
    d = s.branch_first_diff(BASE+5)
    t0 = min(d, 20)
    assert s.window_allowed(BASE+5, t0, 4)
    w = cache.read_window(good, start_tick=t0, duration_cycles=4., expected_split="train", device="cpu")
    assert w.provenance["generation"]["encoder_checkpoint_sha256"] == encoders.REGISTRY["vjepa21"].checkpoint_sha256
    with pytest.raises(ValueError):
        cache.read_window(bad, start_tick=t0, duration_cycles=4., expected_split="train", device="cpu")


# ---------- Codex INTEG-TT P3 R1/R2: the calibrate entry point with a paired tabletop dataset ----------

@pytest.fixture
def paired200(monkeypatch, tmp_path):
    from po_jepa.runtime import checks
    old = datasets._set_for_tests(datasets.DatasetSpec("tabletop", 200, "pairs=1,tubelet=pair"))
    monkeypatch.setenv("PO_JEPA_PROTOCOL", "v7")
    cal = tmp_path/"calibration"/"tabletop.yaml"
    monkeypatch.setattr(checks, "v7_calibration_path", lambda variant=None: cal)
    yield cal
    datasets._set_for_tests(old)


def test_calibrate_refuses_a_branch_window_whose_manifest_is_not_the_approved_one(tmp_path, paired200, monkeypatch):
    """R1 (mutation M7): from the top-level calibrate_weights, a sigma_z window of a branch whose manifest differs from the
    approved whole-cache record stops the calibration before any sigma_z is written."""
    from types import SimpleNamespace
    import torch
    from po_jepa.runtime import cache, workflow
    from test_tt4_tabletop_generator import _synthetic_root, _current_sha
    root = tmp_path/"feat"
    manifests = _synthetic_root(root, _current_sha(), ("train", "validation", "test"))
    s = datasets.active()
    assert any(t >= BASE for t in manifests) and len(manifests) == s.train+40
    sigma_ids = {s.train_id(int(i*s.train/8)) for i in range(8)}
    branch = min(t for t in sigma_ids if t >= BASE)            # a branch read by the sigma_z calibration
    seen, written = [], []

    def fake(path, **kw):
        tid = int(path.name); seen.append(tid)
        return SimpleNamespace(inputs=SimpleNamespace(raw_z=torch.zeros(1, 256, 1408)),
                               provenance=dict(actual_manifest_sha256="f"*64 if tid == branch else manifests[tid]))
    monkeypatch.setattr(cache, "read_window", fake)
    monkeypatch.setattr(workflow, "write_v7_calibration", lambda *a, **k: written.append(a))
    with pytest.raises(ValueError, match="manifest"):
        workflow.calibrate_weights(root, tmp_path/"out", torch.device("cpu"))
    assert branch in seen and written == [] and not (tmp_path/"out"/"sigma_z.json").exists()
    assert not paired200.exists()


def test_calibrate_refuses_a_finished_calibration_before_any_work(tmp_path, paired200, monkeypatch):
    """R2 (mutation M9): with a finished calibration file, calibrate stops before the whole-cache check, before the output
    folder is made and before any window is read."""
    import torch
    from po_jepa.runtime import cache, data, workflow
    paired200.parent.mkdir(parents=True)
    paired200.write_text("sigma_z: 1.0\ntime_weight: 0.5\nspace_weight: 0.5\n", encoding="utf-8")
    before = paired200.read_bytes()
    monkeypatch.setattr(cache, "read_window", lambda *a, **k: pytest.fail("no window may be read"))
    monkeypatch.setattr(data, "approved_cache_metadata", lambda *a, **k: pytest.fail("no cache check may run"))
    with pytest.raises(ValueError, match="finished calibration"):
        workflow.calibrate_weights(tmp_path/"feat", tmp_path/"out", torch.device("cpu"))
    assert not (tmp_path/"out").exists() and paired200.read_bytes() == before


# ---------- Codex INTEG-TT P3 R3: a complete paired vjepa21 dataset finalizes ----------

def test_finalize_a_complete_paired_vjepa21_training_split(tmp_path, restore):
    """every training trajectory of a small paired vjepa21 dataset (parents and branches) encoded with the fake encoder,
    then finalize: the report lists parents and branches, records the encoder and the acceptance redraws. The fake encoder
    only stands in for the weights; the real 2.1 weights are checked by the encode sheet's acceptance."""
    pytest.importorskip("mujoco")
    from po_jepa import tabletop as tt
    count = 40                                    # smallest registered count: 32 parents + 32 branches
    out = tmp_path/f"tabletop~{MAIN21}-{count}"
    base = [sys.executable, "-B", str(ROOT/"tools/encode_v7.py")]
    args = ["--system", "tabletop", "--variant", MAIN21, "--trajectories", str(count), "--splits", "train", "--output", str(out)]
    r = subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu", "--shard", "0/1"], env=_env(),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run(base+["finalize"]+args, env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    datasets._set_for_tests(datasets.DatasetSpec("tabletop", count, MAIN21))
    s = datasets.active()
    ids = [t for t in s.trajectory_ids() if s.split_for(t) == "train"]
    assert len(ids) == 2*s.base_train and sum(t >= BASE for t in ids) == s.base_train
    rep = json.loads((out/"report.json").read_text(encoding="utf-8"))
    assert sorted(x["trajectory_id"] for x in rep["records"]) == sorted(ids)
    assert rep["encoder"] == "vjepa21" and rep["tubelet"] == "pair"
    assert rep["tabletop_regenerated_ids"] == sorted(t for t in ids if tt.accepted_attempt(t, "train"))
    assert rep["tabletop_generator_sha256"] == __import__("hashlib").sha256((ROOT/"src/po_jepa/tabletop.py").read_bytes()).hexdigest()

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

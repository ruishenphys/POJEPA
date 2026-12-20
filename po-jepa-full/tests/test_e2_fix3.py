"""Codex re-review of E2-fix2 (E2-fix3): R1 the formal feature provenance is bound to the actual raw_z.npy
(feature_sha256), R2 the provenance memo is keyed by content hashes, not by stat."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from po_jepa.encoders import REGISTRY
from po_jepa.physics_exam_v2.e2 import encode as enc
from po_jepa.physics_exam_v2.e2 import io as e2io
from po_jepa.physics_exam_v2.e2 import pipeline as P
from po_jepa.runtime.cache import file_sha

SHA = REGISTRY["vjepa21"].checkpoint_sha256


def _entries(root):
    return (lambda: P.load_z(root, "pendulum", 7), lambda: e2io.load_features(root/"pendulum", 7))


def _replace_keep_stat(path, data: bytes):
    st = path.stat()
    assert len(data) == st.st_size
    path.write_bytes(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (st.st_size, st.st_mtime_ns)


@pytest.mark.parametrize("layout", ["e2_encode", "encode_v7"])
def test_replaced_raw_z_is_refused_on_both_formal_entries(tmp_path, layout):
    root = tmp_path/"f"; f = root/"pendulum"/"0007"; f.mkdir(parents=True)
    np.save(f/"raw_z.npy", np.zeros((3, 2), np.float16))
    if layout == "e2_encode":
        (f/"COMPLETE.json").write_text(json.dumps({"writer": P.E2_ENCODE_WRITER, "fake_encoder": False,
                                                   "encoder_sha256": SHA, "feature_sha256": file_sha(f/"raw_z.npy")}))
    else:
        (f/"manifest.json").write_text(json.dumps({"generation": {"encoder_checkpoint_sha256": SHA},
                                                   "feature_sha256": file_sha(f/"raw_z.npy")}))
        (f/"COMPLETE.json").write_text(json.dumps({"manifest_sha256": file_sha(f/"manifest.json")}))
    for load in _entries(root):
        assert np.array_equal(load(), np.zeros((3, 2)))
    np.save(f/"raw_z.npy", np.ones((3, 2), np.float16))                  # same shape, old metadata kept
    for load in _entries(root):
        with pytest.raises(P.DevelopmentProduct, match="raw_z.npy differs from the feature_sha256"):
            load()
    assert np.array_equal(P.load_z(root, "pendulum", 7, P.C.Budget.smoke_profile(2)), np.ones((3, 2)))


def test_cache_without_feature_sha_is_refused(tmp_path):
    root = tmp_path/"f"; f = root/"pendulum"/"0007"; f.mkdir(parents=True)
    np.save(f/"raw_z.npy", np.zeros((3, 2), np.float16))
    (f/"COMPLETE.json").write_text(json.dumps({"writer": P.E2_ENCODE_WRITER, "fake_encoder": False,
                                               "encoder_sha256": SHA}))
    for load in _entries(root):
        with pytest.raises(P.DevelopmentProduct, match="no feature_sha256 recorded"):
            load()


def test_encode_truth_records_the_feature_sha(tmp_path, monkeypatch):
    monkeypatch.setattr(enc, "truth_frames", lambda g, t: np.zeros((4, 2, 2, 3), np.uint8))
    monkeypatch.setattr(enc, "generator", lambda g: SimpleNamespace(traj=lambda t: SimpleNamespace(states=np.zeros(3))))
    stub = SimpleNamespace(fake=False, name="vjepa21", sha256=SHA, pairs=lambda g, t, a, b: np.full((3, 2), 0.5))
    assert enc.encode_truth("pendulum", [7], tmp_path/"pendulum", stub) == [7]
    c = json.loads((tmp_path/"pendulum"/"0007"/"COMPLETE.json").read_text())
    assert c["feature_sha256"] == file_sha(tmp_path/"pendulum"/"0007"/"raw_z.npy")
    assert np.array_equal(P.load_z(tmp_path, "pendulum", 7), np.full((3, 2), 0.5))


def test_same_stat_metadata_replacement_is_rechecked(tmp_path):
    root = tmp_path/"f"; f = root/"pendulum"/"0007"; f.mkdir(parents=True)
    np.save(f/"raw_z.npy", np.zeros((3, 2), np.float16))
    ok = json.dumps({"writer": P.E2_ENCODE_WRITER, "fake_encoder": False, "encoder_sha256": SHA,
                     "feature_sha256": file_sha(f/"raw_z.npy")})
    (f/"COMPLETE.json").write_text(ok)
    assert P.load_z(root, "pendulum", 7).shape == (3, 2)                  # warm memo
    bad = ok.replace('"fake_encoder": false', '"fake_encoder": true ')     # same length: true + one blank
    assert bad != ok and len(bad) == len(ok)
    _replace_keep_stat(f/"COMPLETE.json", bad.encode())
    for load in _entries(root):
        with pytest.raises(P.DevelopmentProduct, match="fake encoder"):
            load()

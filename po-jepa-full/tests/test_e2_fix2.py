"""Codex re-review of E2-fix1 (E2-fix2): feature provenance on every feature path (F1), filter provenance of window
tables (F2), per-window SAR reference status reaching the formal slots (F3), registered prior-budget gate (F4)."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from po_jepa.encoders import REGISTRY
from po_jepa.physics_exam_v2.e2 import constants as C
from po_jepa.physics_exam_v2.e2 import io as e2io
from po_jepa.physics_exam_v2.e2 import pipeline as P
from po_jepa.physics_exam_v2.e2 import readers as rd
from po_jepa.physics_exam_v2.e2 import reference, slots, windows
from po_jepa.runtime.cache import file_sha

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e2_chain_tests", REPO/"tests"/"test_e2_chain.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
SMOKE, FORMAL = C.Budget.smoke_profile(2), C.Budget.formal()
SHA = REGISTRY["vjepa21"].checkpoint_sha256


def quiet(msg):
    return None


def _write(p, obj):
    p.write_text(json.dumps(obj))
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns+10**9))                  # a new mtime even on coarse clocks


# -------- F1 --------
def test_every_feature_path_checks_the_encoder_provenance(tmp_path):
    root = tmp_path/"f"; f = root/"pendulum"/"0007"; f.mkdir(parents=True)
    np.save(f/"raw_z.npy", np.zeros((3, 2)))
    assert not hasattr(rd, "load_features")                                  # no public unchecked loader is left
    for load in (lambda: P.load_z(root, "pendulum", 7), lambda: e2io.load_features(root/"pendulum", 7)):
        with pytest.raises(P.DevelopmentProduct, match="no COMPLETE.json"):  # no evidence is not a real encoder
            load()
    assert e2io.load_features(root/"pendulum", 7, allow_development=True).shape == (3, 2)
    # e2.encode cache with a registered encoder sha: accepted; rewritten as fake: refused (memo invalidated)
    _write(f/"COMPLETE.json", {"writer": P.E2_ENCODE_WRITER, "fake_encoder": False, "encoder_sha256": SHA,
                                "feature_sha256": file_sha(f/"raw_z.npy")})   # E2-fix3 R1
    assert P.load_z(root, "pendulum", 7).shape == (3, 2) and e2io.load_features(root/"pendulum", 7).shape == (3, 2)
    _write(f/"COMPLETE.json", {"writer": P.E2_ENCODE_WRITER, "fake_encoder": True})
    for load in (lambda: P.load_z(root, "pendulum", 7), lambda: e2io.load_features(root/"pendulum", 7)):
        with pytest.raises(P.DevelopmentProduct, match="fake encoder"):
            load()
    for bad, msg in (({"writer": P.E2_ENCODE_WRITER, "fake_encoder": False}, "no encoder checkpoint"),
                     ({"writer": P.E2_ENCODE_WRITER, "encoder_sha256": "ab"*32}, "not a registered encoder"),
                     ({"trajectory_id": 7}, "unrecognised writer")):
        _write(f/"COMPLETE.json", bad)
        with pytest.raises(P.DevelopmentProduct, match=msg):
            P.load_z(root, "pendulum", 7)
    # encode_v7 layout: COMPLETE.manifest_sha256 must match manifest.json, which must name a registered encoder
    _write(f/"manifest.json", {"generation": {"encoder_checkpoint_sha256": SHA}, "feature_sha256": file_sha(f/"raw_z.npy")})
    _write(f/"COMPLETE.json", {"manifest_sha256": file_sha(f/"manifest.json")})
    assert P.load_z(root, "pendulum", 7).shape == (3, 2)
    _write(f/"manifest.json", {"generation": {"encoder_checkpoint_sha256": None}})
    with pytest.raises(P.DevelopmentProduct, match="differs from the manifest_sha256"):
        P.load_z(root, "pendulum", 7)
    _write(f/"COMPLETE.json", {"manifest_sha256": file_sha(f/"manifest.json")})
    with pytest.raises(P.DevelopmentProduct, match="no encoder checkpoint"):
        P.load_z(root, "pendulum", 7)
    assert P.load_z(root, "pendulum", 7, SMOKE).shape == (3, 2)              # a smoke run reads anything


# -------- F2 --------
def test_smoke_refilter_of_a_formal_table_is_refused(tmp_path):
    e2 = tmp_path/"e2"; ud = P.unit_dir(e2, "R")
    t = T.table(1, den_qa1=[1.]); t.meta.update(P._stamp(FORMAL)); t.save(ud/"validation")
    with pytest.raises(P.DevelopmentProduct, match="re-filter"):             # review probe: smoke stage_readers, K 0.05
        P.stage_readers(e2, "R", tmp_path/"f", C.Budget(smoke=True, k_sigma=.05), log=quiet)
    t = P.load_table(e2, "R", "validation")                                  # untouched, still formal
    assert t.keep_qa1.tolist() == [False] and "filter" not in t.meta
    windows.apply_filter(t, {"R1": 1.}, C.K_SIGMA).save(ud/"validation")     # formal filter: accepted
    assert P.load_table(e2, "R", "validation").meta["filter"] == {"k_sigma": C.K_SIGMA, "smoke": False}
    for k, smoke in ((.05, True), (.05, False), (C.K_SIGMA, True)):          # development filter under a formal stamp
        t = P.load_table(e2, "R", "validation", SMOKE)
        windows.apply_filter(t, {"R1": 1.}, k, smoke=smoke).save(ud/"validation")
        assert t.meta["smoke"] is False and t.meta["budget"]["k_sigma"] == C.K_SIGMA
        with pytest.raises(P.DevelopmentProduct, match="filtered by a development run"):
            P.load_table(e2, "R", "validation")
        assert P.load_table(e2, "R", "validation", SMOKE) is not None
    t = P.load_table(e2, "R", "validation", SMOKE)
    del t.meta["filter"]; t.save(ud/"validation")                            # kept windows without a filter record
    with pytest.raises(P.DevelopmentProduct, match="without a filter provenance"):
        P.load_table(e2, "R", "validation")


# -------- F3 --------
def test_sar_invalid_flag_reaches_the_formal_slots(tmp_path):
    e2, ud = tmp_path, P.unit_dir(tmp_path, "R")
    t = T.table(2); t.meta.update(P._stamp(FORMAL)); t.save(ud/"certification")
    t = P.load_table(e2, "R", "certification")
    folder = ud/"refs"/"certification"; folder.mkdir(parents=True)
    np.savez(folder/"shard0.npz", rows=np.arange(2), **{"SAR/own": np.ones((2, 2, 1, 2))})
    win = [{"row": 0, "SAR": {"status": "ok"}, "KF": {"status": "ok"}},
           {"row": 1, "SAR": {"status": "tempering incomplete (beta 6.1e-05 after 61 stages)", "reference_invalid": True},
            "KF": {"status": "ok"}}]
    (folder/"shard0.json").write_text(json.dumps({"windows": win, "table_sha256": t.sha256(), **P._stamp(FORMAL)}))
    refs = P.load_refs(e2, "R", "certification", FORMAL, t)
    assert refs["SAR/invalid"].tolist() == [False, True] and refs["KF/invalid"].tolist() == [False, False]
    assert np.isfinite(refs["SAR/own"]).all()                                # the finite prediction no longer hides it
    assert P.reference_status({"windows": win[:1]}, np.arange(2), "SAR").all()   # no per-window record: invalid
    reads = {"rows": np.array([1, 0]), "ref_invalid/SAR": np.array([True, False])}
    assert slots.sar_reference_status(reads, np.array([0, 1]), True).tolist() == [False, True]
    with pytest.raises(P.DevelopmentProduct, match="no per-window SAR reference status"):
        slots.sar_reference_status({"rows": np.arange(2)}, np.arange(2), True)
    assert slots.sar_reference_status({"rows": np.arange(2)}, np.arange(2), False).all()
    out = ud/"slots"; out.mkdir()
    s = {"quantity": "QA1", "horizon": 8, "sar_reference_ok": False, "sar_reference_invalid_windows": 1}
    for slot in (s, {"quantity": "QA1", "horizon": 8}):                       # invalid windows, or no status at all
        (out/"summary.json").write_text(json.dumps({"slots": {"R/QA1/H8": slot}, "routing_certified": True,
                                                    "table_sha256": t.sha256(), **P._stamp(FORMAL)}))
        with pytest.raises(P.ReferenceInvalid):
            slots.load_slot_inputs(e2, "R")


# -------- F4 --------
def test_prior_budget_gate(tmp_path):
    assert C.PRIOR_DRAWS_DEVIATION == "registered-deviation-2026-12-20" and C.PRIOR_DRAWS_REGISTERED == 100_000
    assert FORMAL.prior_draws == 400 and FORMAL.prior_draws_deviation == C.PRIOR_DRAWS_DEVIATION
    rec = {"draws": 400, "registered": 100_000, "deviation": C.PRIOR_DRAWS_DEVIATION, "smoke": False}
    assert C.prior_draws_record(FORMAL) == rec and P._stamp(FORMAL)["prior_draws"] == rec
    reg = C.Budget(prior_draws=100_000, prior_draws_deviation=None)
    assert C.prior_draws_record(reg)["deviation"] is None and P._stamp(reg)["prior_draws"]["draws"] == 100_000
    assert C.prior_draws_record(SMOKE)["draws"] == 24                       # smoke: any count, recorded
    for bad in (C.Budget(prior_draws=500), C.Budget(prior_draws_deviation=None), C.Budget(prior_draws_deviation="x"),
                C.Budget(prior_draws=1000, prior_draws_deviation=None)):
        for call in (lambda: C.prior_draws_record(bad), lambda: P._stamp(bad),
                     lambda: P.stage_refs(tmp_path, "R", tmp_path/"f", "certification", bad, log=quiet)):
            with pytest.raises(C.PriorBudgetNotRegistered):
                call()
    s = P._stamp(FORMAL)
    for meta in ({k: v for k, v in s.items() if k != "prior_draws"}, {**s, "prior_draws": {**rec, "deviation": None}}):
        with pytest.raises(P.DevelopmentProduct, match="prior-draw record"):
            P.check_stamp(meta, FORMAL, "x")

    class Gen:
        def __init__(self, g):
            self.g = g

        def traj(self, tid):
            return type("Traj", (), {"group": self.g})()
    assert len(reference.fresh_ids(Gen("a"), "a", 400)) == 400
    with pytest.raises(ValueError, match="only 4000 of 100000"):              # never silently fewer draws
        reference.fresh_ids(Gen("a"), "a", 100_000)
    with pytest.raises(ValueError, match="only 0 of 24"):
        reference.fresh_ids(Gen("b"), "a", 24)

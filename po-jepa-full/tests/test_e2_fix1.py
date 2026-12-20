"""Review E2-1 fixes (E2-fix1): smoke / fake isolation on every read path, routing gate, geometric median at a sample
point, per-tick SAR endpoint median, reader resume, slot evidence checks."""
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from po_jepa.physics_exam_v2.e2 import constants as C
from po_jepa.physics_exam_v2.e2 import encode, reference, slots
from po_jepa.physics_exam_v2.e2 import pipeline as P
from po_jepa.physics_exam_v2.e2 import readers as rd

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("e2_chain_tests", REPO/"tests"/"test_e2_chain.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
SMOKE, FORMAL = C.Budget.smoke_profile(2), C.Budget.formal()


def quiet(msg):
    return None


def test_check_stamp_formal_rejects_development_products():
    formal, smoke = P._stamp(FORMAL), P._stamp(SMOKE)
    assert P.check_stamp(formal, FORMAL, "x") is formal and P.check_stamp(formal, None, "x") is formal
    P.check_stamp(json.loads(json.dumps(formal)), FORMAL, "x")              # survives the json round trip
    other = {**formal, "budget": asdict(C.Budget(prior_draws=24))}
    for bad in (smoke, {**formal, "fake_encoder": True}, {"smoke": False}, None, other):
        for budget in (FORMAL, None):
            with pytest.raises(P.DevelopmentProduct):
                P.check_stamp(bad, budget, "x")
        assert P.check_stamp(bad, SMOKE, "x") is bad                        # a smoke run reads anything


def test_formal_loaders_refuse_smoke_and_fake_products(tmp_path):
    e2 = tmp_path/"e2"
    assert P.ids_table(e2, "R", SMOKE)                                       # smoke ids table, then a formal reader
    for budget in (FORMAL, None):
        with pytest.raises(P.DevelopmentProduct, match="smoke"):
            P.ids_table(e2, "R", budget)
    t = T.table(2)
    t.meta.update(P._stamp(SMOKE)); t.save(P.unit_dir(e2, "R")/"test")
    with pytest.raises(P.DevelopmentProduct):
        P.load_table(e2, "R", "test")
    t = P.load_table(e2, "R", "test", SMOKE)
    folder = P.unit_dir(e2, "R")/"reads"/"test"; folder.mkdir(parents=True)
    np.savez(folder/"reads.npz", rows=np.arange(2))
    (folder/"reads.json").write_text(json.dumps({**P._stamp(FORMAL), "fake_encoder": True, "table_sha256": t.sha256()}))
    with pytest.raises(P.DevelopmentProduct, match="fake"):
        P.load_reads(e2, "R", "test", FORMAL, t)
    (folder/"reads.json").write_text(json.dumps({**P._stamp(FORMAL), "fake_encoder": False, "table_sha256": "x"}))
    with pytest.raises(ValueError, match="another window table"):
        P.load_reads(e2, "R", "test", FORMAL, t)
    f = tmp_path/"f"/"pendulum"/"0007"; f.mkdir(parents=True)
    np.save(f/"raw_z.npy", np.zeros((3, 2))); (f/"COMPLETE.json").write_text(json.dumps({"fake_encoder": True}))
    with pytest.raises(P.DevelopmentProduct, match="fake encoder"):
        P.load_z(tmp_path/"f", "pendulum", 7)
    assert P.load_z(tmp_path/"f", "pendulum", 7, SMOKE).shape == (3, 2)

    class RealEncoder:
        fake = False
    with pytest.raises(ValueError, match="fake encoder"):
        encode.encode_truth("pendulum", [7], tmp_path/"f"/"pendulum", RealEncoder())


def test_load_slot_inputs_is_formal_by_default(tmp_path):
    out = tmp_path/"rotation"/"slots"; out.mkdir(parents=True)
    (out/"summary.json").write_text(json.dumps({"slots": {}, "routing_certified": True, **P._stamp(SMOKE)}))
    with pytest.raises(P.DevelopmentProduct, match="smoke"):
        slots.load_slot_inputs(tmp_path, "rotation")
    assert slots.load_slot_inputs(tmp_path, "rotation", allow_development=True) == {}
    (out/"summary.json").write_text(json.dumps({"slots": {}, "routing_certified": False, **P._stamp(FORMAL)}))
    with pytest.raises(P.RoutingNotCertified):
        slots.load_slot_inputs(tmp_path, "rotation")


def test_failed_routing_blocks_the_formal_slots(tmp_path):
    rdir = P.unit_dir(tmp_path, "R")/"readers"; rdir.mkdir(parents=True)
    np.savez(rdir/"router.npz", groups=np.array(["R1/n1", "R1/n2"]), centroids=np.zeros((2, 3)))
    (rdir/"router.json").write_text(json.dumps({"oof_agreement": .5, "certified": False, **P._stamp(FORMAL)}))
    with pytest.raises(P.RoutingNotCertified):
        slots.build_slots(tmp_path, "R", FORMAL, log=quiet)
    with pytest.raises(P.RoutingNotCertified):
        P.load_router(tmp_path, "R")
    assert P.load_router(tmp_path, "R", SMOKE) is not None
    with pytest.raises(FileNotFoundError):                                   # smoke: recorded, not blocking
        slots.build_slots(tmp_path, "R", SMOKE, log=quiet)


def test_sar_endpoint_median_is_per_tick():
    A = np.zeros((3, 2, 1, 2))                         # three particles, ticks s+H-1 and s+H, one body
    A[:, 0, 0, 0] = [0., 2., 1.]; A[:, 1, 0, 0] = [0., 1., 3.]
    np.testing.assert_allclose(reference.endpoint_median(A)[:, 0], [[1., 0.], [1., 0.]], atol=1e-6)
    joint = reference.geometric_median(A).reshape(2, 1, 2)[:, 0, 0]
    np.testing.assert_allclose(joint, [1.36602524, 1.21132492], atol=1e-4)   # the old joint estimator differs


def test_reader_resume_completes_missing_r2_and_pcs(tmp_path, monkeypatch):
    e2, g = tmp_path/"e2", "R1/n1"
    val = T.table(0)
    val.meta.update({"trajectory_group": {"pendulum:1": g, "pendulum:2": g}, **P._stamp(SMOKE)})
    monkeypatch.setattr(P, "load_table", lambda *a, **k: val)
    monkeypatch.setattr(P, "load_z", lambda root, gen, tid, budget=None:
                        np.random.default_rng(tid).standard_normal((65, 70, 1)))

    class Gen:
        def traj(self, tid):
            return type("Traj", (), {"pos": np.zeros((65, 1, 2))})()
    monkeypatch.setattr(P, "generator", lambda gen: Gen())

    def mk():
        return rd.Reader("ridge", g, 1, "full", {}, 2.5, {**P._stamp(SMOKE), "cv_r2": .5})
    calls = {"r1": 0, "r2": 0}

    def fit_r1(*a, **k):
        calls["r1"] += 1
        return mk()

    def r2_candidates(*a, **k):
        calls["r2"] += 1
        return [("knn", mk())]
    monkeypatch.setattr(rd, "fit_r1", fit_r1); monkeypatch.setattr(rd, "r2_candidates", r2_candidates)
    rdir = P.unit_dir(e2, "R")/"readers"
    mk().save(rdir/P.gname(g)/"r1")                                          # an earlier run stopped after R1
    np.savez(rdir/"router.npz", groups=np.array([g]), centroids=np.zeros((1, 3)))
    (rdir/"router.json").write_text(json.dumps({"certified": True, **P._stamp(SMOKE)}))
    P.stage_readers(e2, "R", tmp_path/"f", SMOKE, log=quiet)
    assert calls == {"r1": 1, "r2": 1}
    assert all((rdir/f).exists() for f in ("R1_n1/r2_knn/reader.pt", "R1_n1/COMPLETE.json", "pcs.npy", "pcs.json"))
    P.stage_readers(e2, "R", tmp_path/"f", SMOKE, log=quiet)                # complete now: nothing is refitted
    assert calls == {"r1": 1, "r2": 1}


def test_slots_require_complete_reads_and_robustness_evidence():
    t = T.table(3, keep_qa1=[True]*3, den_qa1=[1., 1., 1.])
    with pytest.raises(ValueError, match="no reading"):
        slots.scored_rows(t, "QA1", 8, None, {"rows": np.array([0, 2])})
    with pytest.raises(ValueError, match="duplicate"):
        slots.scored_rows(t, "QA1", 8, None, {"rows": np.array([0, 1, 1, 2])})
    rows = slots.scored_rows(t, "QA1", 8, None, {"rows": np.array([2, 0, 1])})
    d = np.ones(3)
    assert slots.robust_check(t, rows, np.full(3, .01), d)["ok"]
    for ev in (np.full(3, np.nan), np.array([.01, np.nan, .01])):
        c = slots.robust_check(t, rows, ev, d)
        assert not c["ok"] and c["windows_without_sar"] == int(np.isnan(ev).sum())
    assert not slots._pooled_and_sub(t, rows[:0], np.zeros(0), np.zeros(0))["ok"]          # no evidence: fails


def test_qualification_without_evidence_does_not_qualify(tmp_path, monkeypatch):
    t = T.table(2)
    t.meta["trajectory_group"] = {"pendulum:0": "R1", "pendulum:1": "R1"}
    monkeypatch.setattr(P, "load_table", lambda *a, **k: t)
    monkeypatch.setattr(P, "load_reads", lambda *a, **k: {"rows": np.zeros(0, int)})
    monkeypatch.setattr(P, "all_groups", lambda *a, **k: ["R1"])
    monkeypatch.setattr(P, "load_group_readers", lambda *a, **k: (None, {"knn": None, "mlp": None}))
    monkeypatch.setattr(P, "_json", lambda *a, **k: None)
    assert slots.qualify(tmp_path, "R", SMOKE, log=quiet) == {"R1": None}

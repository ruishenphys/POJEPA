"""Prereg item 31(a) (Codex STAGE1A-prereg31-fix3 P1): evaluation-only loaders and tools compare the training's calibration
record with the calibration files this process read, when loading and again before a result is published."""

import json
from pathlib import Path

import pytest
import torch

from po_jepa.runtime import checks, comparison, data, evaluation, v7jobs, workflow

FILE = "configs/calibration/x-u5.yaml"


def _training(tmp_path, record):
    job = tmp_path/"job"; root = job/"training"/"po_jepa_full"; root.mkdir(parents=True)
    registration = dict(x=1, delivery_manifest_sha256="m")
    (job/"job.json").write_text(json.dumps(dict(condition="po_jepa_full", dataset=data.datasets.active().tag,
                                                seed=checks.model_seed())))
    (job/"preregistration.json").write_text(json.dumps(registration))
    (root/"report.json").write_text(json.dumps(dict(best=dict(step=3, checkpoint_provenance={}))))
    (root/"registration.json").write_text(json.dumps(dict(condition="po_jepa_full", **record)))
    return job, root


@pytest.fixture
def loader(monkeypatch, tmp_path):
    now = {FILE: "a"*64}
    monkeypatch.setattr(comparison, "preregister", lambda: (dict(x=1), None, None))
    monkeypatch.setattr(workflow, "verify_bundle", lambda: "m")
    monkeypatch.setattr(workflow, "verify_selection", lambda root, report: None)
    monkeypatch.setattr(comparison, "build_condition", lambda c, d: (torch.nn.Linear(1, 1), None))
    monkeypatch.setattr(comparison, "make_optimizer", lambda m: None)
    monkeypatch.setattr(evaluation, "load_selected_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(checks, "calibration_inputs", lambda c: dict(now))
    monkeypatch.setattr(checks, "calibration_required", lambda c: sorted(now))
    # candidates on disk = the files of the current context (a tests below replace this with its own table)
    disk = tmp_path/"candidates"; disk.mkdir()
    def candidates(c):
        for key in now:
            (disk/key.replace("/", "_")).write_text(key)
        return [disk/key.replace("/", "_") for key in now]
    monkeypatch.setattr(checks, "_calibration_candidates", candidates)
    monkeypatch.setattr(checks, "_root_relative", lambda p: Path(p).name.replace("_", "/") if Path(p).parent == disk else str(p))
    return now


@pytest.mark.parametrize("case", ["same", "changed", "missing"])
def test_load_for_evaluation_checks_the_training_record(loader, tmp_path, case):
    record = {} if case == "missing" else {comparison.CALIBRATION_RECORD: {FILE: ("b" if case == "changed" else "a")*64},
                                           comparison.CALIBRATION_REQUIRED: [FILE]}
    job, root = _training(tmp_path, record)
    checks._CALIBRATION_READS[FILE] = ["a"*64]          # what building the model read
    if case != "same":
        with pytest.raises(ValueError, match="31"):
            v7jobs.load_for_evaluation("po_jepa_full", job, "cpu")
        assert v7jobs._EVALUATION_SOURCES == []
        return
    v7jobs.load_for_evaluation("po_jepa_full", job, "cpu")
    assert [x[:2] for x in v7jobs._EVALUATION_SOURCES] == [(root, {FILE: "a"*64})]   # outside v7 no other candidates
    v7jobs.verify_evaluation_sources()
    checks._CALIBRATION_READS[FILE].append("b"*64)      # a calibration read after loading, with other bytes
    with pytest.raises(ValueError, match="31"):
        v7jobs.verify_evaluation_sources()


def test_sources_of_two_datasets_in_one_process(loader, tmp_path):
    """Codex fix4 P2-2: an earlier training is held to its own frozen record, not to the current dataset's candidates."""
    other = "configs/calibration/y-u5.yaml"
    job_a, root_a = _training(tmp_path/"a", {comparison.CALIBRATION_RECORD: {FILE: "a"*64}, comparison.CALIBRATION_REQUIRED: [FILE]})
    checks._CALIBRATION_READS[FILE] = ["a"*64]
    v7jobs.load_for_evaluation("po_jepa_full", job_a, "cpu")
    loader.clear(); loader[other] = "c"*64              # the second evaluation runs in another dataset's context
    job_b, root_b = _training(tmp_path/"b", {comparison.CALIBRATION_RECORD: {other: "c"*64}, comparison.CALIBRATION_REQUIRED: [other]})
    checks._CALIBRATION_READS[other] = ["c"*64]
    v7jobs.load_for_evaluation("po_jepa_full", job_b, "cpu")
    v7jobs.verify_evaluation_sources()
    assert [x[0] for x in v7jobs._EVALUATION_SOURCES] == [root_a, root_b]


@pytest.mark.parametrize("recorded", [False, True])
def test_cross_version_loader_compares_a_run_that_has_a_record(loader, tmp_path, recorded):
    """Codex fix4 P1: --cross-version skips only runs without the record key (old v7 runs); a recorded run is compared."""
    root = tmp_path/"training"; root.mkdir()
    saved = {comparison.CALIBRATION_RECORD: {FILE: "b"*64}, comparison.CALIBRATION_REQUIRED: [FILE]} if recorded else {}
    (root/"registration.json").write_text(json.dumps(saved))
    if recorded:
        with pytest.raises(ValueError, match="31"):
            v7jobs.register_evaluation_source(root, "po_jepa_full", allow_unrecorded=True)
    else:
        v7jobs.register_evaluation_source(root, "po_jepa_full", allow_unrecorded=True)
        assert v7jobs._EVALUATION_SOURCES == []
        with pytest.raises(ValueError, match="31"):
            v7jobs.register_evaluation_source(root, "po_jepa_full")
        (root/"registration.json").unlink()            # old v7 runs without a registration file at all
        v7jobs.register_evaluation_source(root, "po_jepa_full", allow_unrecorded=True)
        with pytest.raises(FileNotFoundError):
            v7jobs.register_evaluation_source(root, "po_jepa_full")


def _source_of(path, start, end):
    text = (Path(__file__).resolve().parents[1]/path).read_text(encoding="utf-8")
    return text[text.index(start):text.index(end, text.index(start))]


def test_checks_come_after_the_last_read_and_before_the_writes():
    """Source order (the runtime paths need real features): action_check verifies every loaded source, cross-version too, right
    before its ok write; the v7load cross-version loader registers its source; evaluate_conditions verifies after pairing."""
    run = _source_of("tools/action_check.py", "def cmd_run(", "def main(")
    check = run.index("v7jobs.verify_evaluation_sources()")
    assert "cross_version" not in run[check-60:check] and check < run.index("_write(a.output, report)", check)
    load = _source_of("src/po_jepa/runtime/addon/v7load.py", "def load_v7_selected(", "return dict(record, training_dir=str(root)")
    assert "register_evaluation_source(root, condition, allow_unrecorded=True)" in load
    ev = _source_of("src/po_jepa/runtime/workflow.py", "def evaluate_conditions(", "PLACEHOLDER=")
    assert ev.index("paired_comparisons(") < ev.index("verify_calibration_record(") < ev.index("output/'report.json'")
    tr = _source_of("src/po_jepa/runtime/workflow.py", "def train_conditions(", "def verify_selection(")
    assert tr.index("comparison_table(") < tr.rindex("verify_calibration_record(") < tr.index("output/'report.json'")


def test_a_candidate_read_after_loading_without_a_record_is_refused(loader, tmp_path, monkeypatch):
    """Codex fix5 P1: an optional candidate (IMPORTED.json) absent when the training was loaded and read later is refused."""
    imported = "configs/calibration/IMPORTED.json"
    disk = tmp_path/"disk"; disk.mkdir(); (disk/"x.yaml").write_text("a")
    files = {FILE: disk/"x.yaml", imported: disk/"IMPORTED.json"}
    monkeypatch.setattr(checks, "_calibration_candidates", lambda c: list(files.values()))
    monkeypatch.setattr(checks, "_root_relative", lambda p: next(k for k, v in files.items() if v == p))
    job, root = _training(tmp_path, {comparison.CALIBRATION_RECORD: {FILE: "a"*64}, comparison.CALIBRATION_REQUIRED: [FILE]})
    checks._CALIBRATION_READS[FILE] = ["a"*64]
    v7jobs.load_for_evaluation("po_jepa_full", job, "cpu")
    assert [x[:2] for x in v7jobs._EVALUATION_SOURCES] == [(root, {FILE: "a"*64, imported: None})]
    v7jobs.verify_evaluation_sources()
    checks._CALIBRATION_READS[imported] = ["d"*64]
    with pytest.raises(ValueError, match="31"):
        v7jobs.verify_evaluation_sources()


@pytest.mark.parametrize("change", ["appears_unread", "recorded_removed"])
def test_publish_check_follows_the_files_on_disk(loader, tmp_path, monkeypatch, change):
    """Codex fix6 P2: like the full comparison, a candidate that appears after loading (even unread) or a recorded file that
    was removed is refused at publish time."""
    imported = "configs/calibration/IMPORTED.json"
    disk = tmp_path/"disk"; disk.mkdir(); (disk/"x.yaml").write_text("a")
    files = {FILE: disk/"x.yaml", imported: disk/"IMPORTED.json"}
    monkeypatch.setattr(checks, "_calibration_candidates", lambda c: list(files.values()))
    monkeypatch.setattr(checks, "_root_relative", lambda p: next(k for k, v in files.items() if v == p))
    job, root = _training(tmp_path, {comparison.CALIBRATION_RECORD: {FILE: "a"*64}, comparison.CALIBRATION_REQUIRED: [FILE]})
    checks._CALIBRATION_READS[FILE] = ["a"*64]
    v7jobs.load_for_evaluation("po_jepa_full", job, "cpu")
    v7jobs.verify_evaluation_sources()
    if change == "appears_unread":
        files[imported].write_text("{}")
    else:
        files[FILE].unlink()
    with pytest.raises(ValueError, match="on disk"):
        v7jobs.verify_evaluation_sources()

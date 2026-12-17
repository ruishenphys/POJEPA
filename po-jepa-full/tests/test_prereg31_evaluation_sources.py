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
    return now


@pytest.mark.parametrize("case", ["same", "changed", "missing"])
def test_load_for_evaluation_checks_the_training_record(loader, tmp_path, case):
    record = {} if case == "missing" else {comparison.CALIBRATION_RECORD: {FILE: ("b" if case == "changed" else "a")*64},
                                           comparison.CALIBRATION_REQUIRED: [FILE]}
    job, root = _training(tmp_path, record)
    if case != "same":
        with pytest.raises(ValueError, match="31"):
            v7jobs.load_for_evaluation("po_jepa_full", job, "cpu")
        assert v7jobs._EVALUATION_SOURCES == []
        return
    v7jobs.load_for_evaluation("po_jepa_full", job, "cpu")
    assert v7jobs._EVALUATION_SOURCES == [(root, "po_jepa_full")]
    v7jobs.verify_evaluation_sources()
    loader[FILE] = "b"*64                     # a calibration read after loading, with other bytes
    with pytest.raises(ValueError, match="31"):
        v7jobs.verify_evaluation_sources()


def test_action_check_publishes_nothing_when_the_sources_no_longer_match(monkeypatch, tmp_path):
    """tools/action_check.py calls v7jobs.verify_evaluation_sources() right before writing an ok report."""
    import importlib.util, sys
    root = Path(__file__).resolve().parents[1]
    source = (root/"tools"/"action_check.py").read_text(encoding="utf-8")
    run = source[source.index("def cmd_run("):source.index("def main(")]
    check = run.index("v7jobs.verify_evaluation_sources()")
    assert run.index("if not a.cross_version:", check-80) < check < run.index("_write(a.output, report)", check)
    assert run.count("_write(a.output, report)") == 1 + run.count("stopped_report(")   # every ok write comes after the check

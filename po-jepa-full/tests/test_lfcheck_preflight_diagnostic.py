"""LFCHECK (2026-12-19): the preflight diagnostic update of `run.py check` under each structure.

`run.py check --structure lf` crashed in preflight (vast.ai run on 26ede04; the same line is in 3ac2da7):
`TrainingObserver._query` took `tensor_stats(q.dynamics.coefficients.b_matrix)` whenever the context had no B field, but in
the lifted flow the context carries neither B (it is recomputed from the current state at every integration step), and
`diagnostic_step` expected the five Phi calls and the time-loss route of the current structure, while the lifted flow skips the
time branch (lambda_t = 0, one long branch + two space calls). These smoke tests run the real diagnostic update on CPU with the
production v7 ladder protocol (BE + painter, DW 2000, 20000 updates) for be, lf and lf-drive.
"""
import json

import pytest
import torch

from po_jepa.runtime import checks, comparison, training

from test_cnorm_switches import LADDER, tree, write_cal  # noqa: F401  (fixture)
from test_inv_readout_inverse import make_controls


def _production_batch(encoder_dim=1408, durations=(1., 2., 4., 8.)):
    """Production-size batch: 16x16 grid -> 8x8, encoder width 1408, the preflight's four durations (1, 2, 4, 8 cycles) with the
    equal-halves query tau == sigma == T/2 that the dyadic ladder protocol needs (as data.load_training_batch builds it)."""
    from po_jepa.geometry import build_spatial_transfer, regular_grid
    from test_training import e06_provenance
    g = torch.Generator().manual_seed(0)
    raw = (torch.randn(1, 1, encoder_dim, generator=g)*2+torch.randn(len(durations), 256, encoder_dim, generator=g)).float()
    controls = make_controls(list(durations))
    total = torch.tensor(durations, dtype=torch.float64)
    observed = controls.source_origin_seconds.clone()
    return training.TrainingBatch(raw, torch.roll(raw, 3, 1), controls, total, total/2, total/2,
        build_spatial_transfer(regular_grid(16, 16), target_height=8, target_width=8), observed,
        observed+total*checks.simulation_control_spec().control_period_seconds,
        tuple(f"lfcheck:{i}:{d}" for i, d in enumerate(durations)), e06_provenance())


SUFFIX = {"be": "", "lf": "~lf", "lf-drive": "~lfd"}


def _diagnose(tree, monkeypatch, structure):
    if structure != "be":
        monkeypatch.setenv(checks.STRUCTURE_ENV, structure)
    write_cal(tree, f"{LADDER}{SUFFIX[structure]}.yaml", time_weight=1.619 if structure == "be" else 0.)
    model, loss = comparison.build_condition("po_jepa_full", torch.device("cpu"))
    model.train()
    batch = _production_batch()
    return model, loss, checks.diagnostic_step(model, comparison.make_optimizer(model), batch, loss)


@pytest.mark.parametrize("structure", ["lf", "lf-drive"])
def test_lifted_flow_preflight_diagnostic_runs(tree, monkeypatch, structure):
    model, loss, report = _diagnose(tree, monkeypatch, structure)
    assert model.dynamics.config.lifted_flow == checks.STRUCTURE_LIFTED_FLOW[structure]
    assert loss.time_weight == 0. and loss.space_weight > 0
    calls = training.phi_calls_per_update(loss, _production_batch().duration, _production_batch().sample_ids, 0)
    assert calls == 3 and report["phi_calls"] == 3                                   # long branch + two space calls
    assert len(report["raw_predictions"]) == 3*checks.readouts_per_phi(model)
    assert set(report["loss_routes"]) == {"jepa", "space"} and all(v["backward_seen"] for v in report["loss_routes"].values())
    assert report["losses"]["time"] is None and report["feedback_gradient"] is None
    for query in report["query_records"]:
        assert query["B_field"] is None                                               # B is not in the lifted-flow context
        assert "B" not in query and "spectral_bias" not in query and query["token_bias"]["finite"]
        assert ("modal_drive" in query) == (structure == "lf-drive")
    json.dumps(report, allow_nan=False)
    # The rest of the preflight on the same model: one more normal update and the v4 E03 readout ratio of resource_check.
    from po_jepa.runtime import resources
    optimizer = comparison.make_optimizer(model)
    result = training.train_step(model, optimizer, _production_batch(), loss_config=loss, completed_steps=0)
    assert result.completed_steps == 1 and result.loss_values["time"] is None
    ratio = resources.readout_ratio(model, _production_batch())
    assert len(ratio) == 4 and all(0 < value < float("inf") for value in ratio)


def test_current_structure_preflight_diagnostic_is_unchanged(tree, monkeypatch):
    """Current structure (be): the time branch (dyadic: 1 + sum 2^k) + two space calls, three loss routes and the raw feedback of the
    composed branch, as before."""
    model, loss, report = _diagnose(tree, monkeypatch, "be")
    assert model.dynamics.config.lifted_flow == "off" and loss.time_weight > 0
    batch = _production_batch()
    from po_jepa.losses import temporal_phi_calls
    calls = temporal_phi_calls(loss, batch.duration, batch.sample_ids, 0)+2
    assert calls > 3 and report["phi_calls"] == calls and len(report["raw_predictions"]) == calls*checks.readouts_per_phi(model)
    assert set(report["loss_routes"]) == {"jepa", "time", "space"} and report["feedback_gradient"] is not None
    for query in report["query_records"]:
        assert query["B_field"]["finite"] and query["token_bias"]["finite"] and "modal_drive" not in query
    json.dumps(report, allow_nan=False)


def test_missing_time_route_is_still_refused_for_the_current_structure(tree, monkeypatch):
    """The relaxed route set follows consistency_branches_needed: with lambda_t > 0 a missing time route still fails."""
    write_cal(tree, f"{LADDER}.yaml")
    model, loss = comparison.build_condition("po_jepa_full", torch.device("cpu"))
    model.train()
    from po_jepa import losses as po_losses
    # Detach the time loss (bisection and dyadic forms): the route is recorded but no gradient reaches it.
    for symbol in ("temporal_consistency_loss", "partition_consistency_loss"):
        real = getattr(po_losses, symbol)
        monkeypatch.setattr(po_losses, symbol, lambda *a, _real=real, **k: (lambda r: type(r)(r.per_sample.detach(), r.mean.detach()))(
            _real(*a, **k)))
    with pytest.raises(ValueError, match="route missing"):
        checks.diagnostic_step(model, comparison.make_optimizer(model), _production_batch(), loss)

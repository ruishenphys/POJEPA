# ACTS1 — action check on the Stage 1 arms and data settings

Date: 2026-12-16. Base: full-model 4d6b1e0 with ENC21 (6c12fe4, V-JEPA 2.1 encoder) merged locally.
Status: Codex review not yet done.

## Why

The Stage 1 relative-judgement preregistration (v1.1 §8.2, with §7 note 4 item 20, note 5 items 27 and 30)
requires `tools/action_check.py run --split validation` after every Stage 1 training. Its overall
`relative_shift:swap` (r_col) decides replacement seeds and the paper-level wording (r_col < 0.01 = the action
pathway collapsed). The tool had never been run on the Stage 1 arms A1–A7 or on the Stage 1 data settings
(`encoder=vjepa21`, per-trajectory physical parameters `prand=train`, `tubelet=pair`).

## What changed (the quantity did not)

`src/po_jepa/runtime/action_check.py` is untouched: windows, donors, segmentation, distance and every summary
are what they were. Changes are in `tools/action_check.py` (and one line in `tools/reference_predictors.py`):

1. Training state first. `run` reads the job's training directory (following `training_run` / `resume_from`
   links) before any checkpoint:
   - `COMPLETE.json` -> the check runs as before; the report gets `status = "ok"`.
   - `FAILED.json` that is a divergence (error_type `ValueError`, `completed_updates >= 1`, "finite" in the error)
     -> a status report with `status = "training_diverged"`, `overall = None`, the failure record and its sha256,
     exit 0. No checkpoint is read (prereg note 4 item 20, note 5 item 27).
   - `FAILED.json` with error_type `ConsistencyTooWeak` -> the same with `status = "training_stopped_consistency_too_weak"`.
   - any other `FAILED.json` -> nothing written, exit 4.
   - neither file (unfinished) -> nothing written, exit 3.
   - both files -> refused.
2. Code identity. Every written report (ok, stopped, reference rows) carries `delivery_manifest_sha256`, the
   sha256 of `MANIFEST.json` after `workflow.verify_bundle()` checked every listed source file. A changed source
   stops the run before anything is read, nothing written (prereg item 30 (c)(d): judgement inputs must be bound
   to the code that produced them).
3. All other report keys are unchanged. Toy reports before and after the change are bit-identical apart from
   the added keys and the wall-clock `seconds`.

## Verification

- `tests/test_acts1_stage1_action_check.py` (new): truth on per-trajectory parameters (independent RK4 check),
  the pair-tubelet scene, all arms on both Stage 1 datasets (A1–A7, A5 on double_well only), a blind predictor
  reads exactly 0, `run` rebuilds each arm's variant from `job.json` alone, every training state above, the
  failure-message list pinned to the source files, the delivery check, and the reference predictors' fit and
  action check on the validation split.
- Fake job directories in `tests/test_act_action_check.py::_job` now hold `training/<condition>/COMPLETE.json`.
- Toy end-to-end (cloud CPU, 6 updates, real training, selection and `load_for_evaluation`):
  double_well A1, A3, A4, A5, A6; pendulum A3, A4, A6. A5 and pendulum A4 selected step 0 and read exactly 0,
  as expected from the zero-initialised Transformer read-out (prediction = input at init).
- Deliberate breakage: see the handoff for the count.

## Limits

- No GPU run, no real V-JEPA 2.1 features (fake encoder caches only).
- Not run with real toy checkpoints: A2, A7, pendulum A1, and the third Stage 1 scene; A2/A7 are covered by the
  built-model test only.
- The reference action check on pendulum was not run end to end (out of memory on the cloud CPU).

## Relevant tests

    python -m pytest tests/test_acts1_stage1_action_check.py tests/test_act_action_check.py tests/test_main_table.py \
      tests/test_claim_eval.py tests/test_shrinkage_attribution.py tests/test_act_state_baseline.py \
      tests/test_lphys_learned_physics.py tests/test_leval_ladder_eval.py

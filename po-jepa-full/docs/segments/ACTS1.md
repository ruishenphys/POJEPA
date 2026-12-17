# ACTS1 — action check on the Stage 1 arms and data settings

Date: 2026-12-16. Base: full-model 4d6b1e0 with ENC21 (6c12fe4, V-JEPA 2.1 encoder) merged locally.
Status: Codex ACTS1 (2 P1, 1 P2) fixed in ACTS1-fix1; Codex ACTS1-fix1 (1 P1, 2 P2) fixed in ACTS1-fix2; Codex ACTS1-fix2 (1 P1) fixed in ACTS1-fix3; Codex ACTS1-fix3 (1 P2) fixed in ACTS1-fix4; Codex ACTS1-fix4 (1 P2, 2 P3) fixed in ACTS1-fix5; re-review pending.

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

## Codex ACTS1 review (2026-12-17) and fixes (ACTS1-fix1)

Verdict needs changes, 2 P1 and 1 P2; all three fixed:

- P1, divergence wording at the producers. The rule (ValueError, `completed_updates >= 1`, "finite" in the error)
  is the preregistered one and is unchanged; the producers now say what failed. The combined check
  "condition update count/readouts/finite diagnostics mismatch" (runtime/comparison.py main and AC step,
  runtime/addon/conditions.py, runtime/painter_only.py) is split into "nonfinite ... update diagnostics" and a
  finite "count/readouts/loss names mismatch"; a float64 overflow of a weighted loss says "nonfinite ... (overflow)"
  (an underflow stays "not representable ... (underflow)"); a non-finite read-in/read-out defect and a non-finite QR
  of the read-in basis say "nonfinite". Messages only: no number, no training path changed.
- P1, one resolver. `v7jobs.linked_training_state` is used by `_linked_training_root` (so by load_for_evaluation)
  and by this tool. A FAILED.json on the chain stops both; the loader no longer falls back to an older COMPLETE
  behind a failed level. Before a stopped report is written, `v7jobs.stopped_training` checks the job and every
  linked job (condition, dataset, seed, preregistration) as load_for_evaluation does; otherwise nothing is written.
- P2, code check first. `manifest_precheck` (plain Python) runs before job.json (run) or fit.json (reference
  action-check) is read; `delivery_manifest` (workflow.verify_bundle) runs before any checkpoint, fit or truth and
  must give the same digest.

Fixes to Codex comments get no deliberate-breakage round (project rule); new tests: the producers raise the
classified messages from real code (overflow, NaN basis, NaN defect, readout-count mismatch), the tool and the
loader resolve the same root on every chain (incl. "this level failed, ancestor complete" and "linked job of another
preregistration"), a stopped training of another preregistration writes nothing, and read sentinels for P2.

## Codex ACTS1-fix1 re-review (2026-12-17) and fixes (ACTS1-fix2)

Verdict needs changes, 1 P1 and 2 P2 (the P2 "code check first" fix passed); all fixed:

- P1: "gradient missing or nonfinite" (runtime/training.py, runtime/comparison.py, runtime/ac_training.py twice,
  runtime/addon/conditions.py; droid/wm.py for consistency) is split into "... gradient missing" (no divergence)
  and "... gradient nonfinite"; "nonfinite/negative validation future distance" into "nonfinite ..." and
  "negative ..." (a finite negative value is no divergence). `tools/run_jobs.py` DETERMINISTIC_MARKS gains
  "gradient missing" and "negative validation future distance", so these failures are still never auto-resumed;
  DIVERGED_MARKS is unchanged.
- P2: a `--cross-version` run checks the chain against the job's own preregistration.json (an older version's
  chain is consistent with itself), not the current code's; `addon.v7load.training_dir` now stops at a FAILED.json
  as `v7jobs.linked_training_state` does.
- P2: `v7jobs.linked_training_state` checks every linked level's dataset and seed against the starting job
  (a missing field is refused), besides condition and preregistration.

## Codex ACTS1-fix2 re-review (2026-12-17) and fixes (ACTS1-fix3)

Verdict needs changes, 1 P1: the same class again (losses.input_scale and spatial_invariant_epsilon raise a
"finite" message for a finite, degenerate value: a constant input sample, a zero batch median energy). Fixed by
mechanism instead of by case: in the twelve modules a training update runs (losses, model, dynamics,
generic_consistency, actions, koopman, spectral, runtime/training, runtime/comparison, runtime/ac_training,
runtime/addon/conditions, runtime/painter_only) every ValueError guard that tested finiteness together with a value
bound (<, <=, >, >=, == number) is split into a "... nonfinite" error and a range error without the word "finite"
(32 guards; also three checkpoint-load guards in runtime/training.py and the validation-metric count check in
runtime/comparison.py). Rejection conditions are unchanged; only which message is raised. A new test
(`test_no_finite_worded_error_for_a_degenerate_finite_value`) scans these modules with the AST and fails on any
such guard, and checks the two reported cases from the real functions. Guards that combine finiteness with
structure only (dtype, shape, device, frozen) are left as they are. Note (narrowed in ACTS1-fix4): that scan used
a hand-picked module list and saw only the directly enclosing `if`; Codex ACTS1-fix3 found patterns and modules it
missed, so it was not complete coverage.

## Codex ACTS1-fix3 re-review (2026-12-17) and fixes (ACTS1-fix4)

Verdict: 0 P1, 1 P2, 0 P3 (the fix3 splits keep every accept/reject decision; beyond_horizon unchanged). The P2:
the test scanner missed (a) a combined guard in an outer `if` with the raise in an inner `if`, (b) a conditional
message (`"... finite" if c else "..."`), (c) a guard stored in a local name (`valid = ...; if not valid`), and the
module list left out modules a Stage 1 update calls (baselines, ac_baseline, geometry, ...). Fixes:

- Scanner (`_finite_worded_range_guards`): walks every enclosing `if` (with the negated test for `else`
  branches), every branch of a conditional message, and inlines names assigned in the same function. A raise is
  exempt only if some guard that holds there implies on its own that a value is non-finite (polarity-aware:
  `not isfinite(x)`, `isnan`, `isinf`, `_nonfinite_real`). Comparisons of shape, rank, length or type are
  structural, not value bounds. `test_finite_worded_scanner_calibration` pins 11 cases (6 flagged, 5 not).
- Scope: the whole `src/po_jepa` package instead of a module list. Every flagged site outside DROID and config
  `__post_init__` checks is split the same way (rejection sets unchanged, only the message): ac_baseline control
  cycles, geometry grid coords, metrics defect denominator and quantile levels, rollout_supervision loss and
  consistency_scale, the RGB range checks in vjepa and native_encoder, simulation/systems command, q, u and RK4
  step bounds, theory_bounds partition, coarse_code file values, add-on calibration weights, and the add-on and
  resource acceptance timings. The remaining sites are listed in `FINITE_WORDED_EXEMPT` with a reason each
  (config validation when the model is built; DROID-only code, not a Stage 1 arm; see ACTS1-fix5 for Painter).
- `baselines.validate_inputs` ("raw must be finite model-device float32 ...") is not flagged: its only bound,
  `min(raw.shape) <= 0`, is structural. Its message is pinned by beyond_horizon and run_jobs tests and is unchanged.

What this does and does not show: the scan is syntactic. It finds the guard shapes above; it does not prove that no
other code path builds a "finite" message for a finite value (for example a message passed through a helper or
built from a variable). Structural guards that say "finite" are still treated as safe on the assumption that a
job's inputs keep one dtype/shape/device for the whole run, so such a guard fails at the first update.

## Codex ACTS1-fix4 re-review (2026-12-17) and fixes (ACTS1-fix5)

Verdict: 0 P1, 1 P2, 2 P3. Fixes:

- P2, scanner exempted too much. (a) A comparison is structural only if every operand is built from `.shape`,
  `.ndim`, numpy `.size`, `len()`, `type()`, `isinstance()`, `.dim()/.numel()/.size()`, `min/max` of those, and
  constants; `x <= len(xs)`, `x.sum()/x.numel() <= 0` and a field of a local dict that also holds a length are value
  bounds now. (b) Only `any(...)` of a non-finite predicate counts as evidence of a non-finite value; `all(...)` does
  not (`all([])` is True). `not all(isfinite(...))` still counts. Six calibration cases added (17 in all). The
  stricter scan found two more sites, both split: `runtime/workflow.py` calibrated weight (calibration path) and
  `simulation._positions` (`q.size == 0` had hidden the value bound; it now counts as structural, and the range
  check was already separate).
- P3, `theory_bounds.partition_times`: checks run element by element again (type, nonfinite, positive), so a zero
  before a huge int raises ValueError as before, not OverflowError; pinned in the test.
- P3, exemption reasons: `ACSpec` (not ACBaselineSpec); PainterOnlySpec is re-checked when a checkpoint is saved,
  so its reason now says: frozen config the optimizer never changes, and painter-only is not a Stage 1 arm.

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

# CTX32: registered 32-tick context, reading chain and arms

Scope (two parts, both in this segment):

1. **Model side.** The scene-context module of segment CTX (`po_jepa.scene_context`, K = 4 / 8 frames) is merged into the current
   full-model and extended to K = 32 (`--scene-context 32`, suffix `~ctx32`). Off by default; with the switch off nothing is built
   and nothing is attached to observations.
2. **Formal reading chain.** Law-audit systems (`datasets.LAW_SYSTEMS`: `oscillator_net` = M1, `forced_bodies` = M2,
   `unequal_collisions` = M3) at `horizon=64` are *registered-context datasets*: 65 cached feature steps per trajectory, training,
   validation and test windows start at tick 32 or later, so every window has a complete 32-tick context.

Everything else (double well, pendulum, classical9, every `horizon=32` dataset, the `horizon=64/128` long test sets of the older
scenes) is unchanged. `cache.py` is not touched (its source is pinned).

## Time index

- Context length K = 32 transitions = 33 feature steps `z_{t0-32} … z_{t0}`, with the issued actions `u_{t0-32} … u_{t0-1}`.
- The model never reads a frame after `t0` or any simulator truth (coefficients are never given).
- Training starts: uniform on ticks 32 … 56 (25 values; the same random draw as before, offset by 32: `first + randint(last-first+1)`).
- Registered starts `S = (32, 38, 44, 50, 56)`. Trajectory `id` uses `sorted((S[id % 5], S[(id+2) % 5]))` for validation and test.
- Horizons T in {1, 2, 4, 8} everywhere; `t0 + T <= 64`. The diagnostic durations 3 and 12 keep working where they fit
  (T = 12 is dropped at start 56 by `evaluation.build_index`, the only window that would leave the trajectory).
- **M3 earliest usable start** (spec v1.2 §3.8, I6e): M3's initial values are integrated back under the trajectory's own actions,
  so the state before the aimed first contact predicts the actions that follow. Windows whose start precedes the trajectory's
  `earliest_usable_start` (physlaw, from the id, shape and stream 0; no coefficient) are used by no arm.
  `datasets.earliest_start(id)` (cached, 2 ms per id), `datasets.usable_start_bounds(id)` = `[earliest, 56]` on registered-context
  datasets. The training draw becomes `lo + randint(56 - lo + 1)` with `lo = earliest_start(id)` (M1, M2: lo = 32, identical
  sequence), `WindowQuery` refuses an earlier start, and `test_start_ticks` checks that both registered starts are not earlier
  (the aiming guarantees it). sigma_z calibration frames are not prediction windows and are not filtered. M1, M2: no filter.
- Validation: 50 validation trajectories x 2 registered starts x T in {1, 2, 4, 8} = 400 windows (`data.validation_queries`).
- sigma_z calibration ticks are shifted by +32 on registered-context datasets (recorded as `sigma_z_ticks`).
- Join key for truth event flags (e.g. "a disc-disc collision inside the prediction window" on M3): `(trajectory_id, start_tick, T)`,
  already present in every evaluation row. The flags themselves come from the dataset side (DSET2); this segment does not compute them.
- Optional long readouts (T = 16 at starts 32/38/44, T = 32 at start 32) are **not** enabled; `context_cache.check_window` is the single
  place that lists the allowed durations.

## What changed

| File | Change |
|---|---|
| `src/po_jepa/datasets.py` | `REGISTERED_CONTEXT_TICKS/HORIZON`, `REGISTERED_START_TICKS`, `registered_context(spec)`, `start_tick_bounds`, `start_ticks`, `registered_start_ticks(id)`, 50 validation ids and registered test starts for registered-context datasets |
| `src/po_jepa/runtime/context_cache.py` (new) | `complete`, `check_window`, `read_window` (65-step cache via `long_cache`), `window` dispatcher; other datasets go to `cache.read_window` unchanged |
| `runtime/learning.py`, `runtime/checks.py` | training / 100-step-check start draw uses `start_tick_bounds`; validation cost uses `validation_queries` on registered datasets; `SCENE_CONTEXTS` gains `"32"`; `PO_JEPA_SCENE_CONTEXT=32` needs a registered-context dataset and is refused with a mixture |
| `runtime/data.py`, `runtime/evaluation.py`, `runtime/scene_data.py`, `runtime/workflow.py` | windows, test windows, context observations and sigma_z calibration read through `context_cache` |
| `src/po_jepa/scene_context.py` | `SCENE_FRAMES = (4, 8, 32)`; encoder and modulation are the same modules for every K (parameter shapes do not depend on K) |
| `src/po_jepa/ac_baseline.py`, `wm_baselines.py`, `runtime/ac_training.py`, `runtime/comparison.py` | A6: JEPA-WM reads the same context (below) |
| `run.py` | `--scene-context 32`; with scene context / time input only, `transfer` is accepted, and at a scale tier also `calibrate-addon`, `check-addon` |
| `tools/encode_v7.py` | registered-context datasets are encoded for all three splits (other `horizon != 32` datasets stay test-only) |

## How each Stage 1 arm gets the context (M1-M3, formal root `--structure lf --space-structure inv-nyq --scale <tier>`)

| Arm | Condition | Context path |
|---|---|---|
| A1 | `po_jepa_full` | `SceneEncoder` -> xi (8-dim) -> `SceneModulation` (g, s_G, s_B); xi carried along predictions |
| A2 | `po_jepa_no_consistency` | same model as A1 |
| A3 | `matched_transformer` | same `SceneEncoder`, `Linear(xi)` (no bias) added to every spatial token; xi carried |
| A4 | `transformer_consistency` | same model as A3 (add-on calibration in the same root) |
| A5 | multires TF (`--multires-jepa 1`) | **not available with the context**: it lives in the BE root, the context needs `lf`. Not scheduled on M1-M3 |
| A6 | `jepa_wm_small` | same `SceneEncoder`, `Linear(xi)` (no bias, default init, as in A3) added to every patch embedding of every input frame of the AdaLN predictor; xi inferred once per window (from the raw start frame and the 32 context frames) and reused for the whole rollout and for chained predictions. Training: xi from the clip start (`ac_training.clip_scene`), used in the teacher-forcing and the rollout pass. Parameter count includes encoder and embedding; the match to PO (also with context) stays within 1% (tested at 1m and 3m). Time input is refused. JEPA-WM still sees its native 3-frame history inside the clip |
| A7 | `po_jepa_full`, `--space-structure inv-nyq-dg` | as A1; the context frames are pooled with the same R as the start frame |

All arms read the identical frames and actions for a given `(trajectory, start)`; the no-context arm (`--scene-context 0`) reads the
identical windows with nothing attached. A predictor built with a context refuses an observation without one (no silent fallback).

Design choice for A6 that is **pending Jerry's confirmation** (decision card in the thread): "xi added as in TF" (implemented)
versus "xi plus native 3 true history frames at evaluation" versus "native history only".

## External baselines (models not trained through this code path)

Rule to state in the paper and to apply when such a baseline is added:

- It may read the same registered context: the 33 feature steps ending at `t0` and the 32 actions before `t0`, nothing after `t0`,
  no coefficients.
- It consumes them through its own native history interface (e.g. the last H frames with their actions, H = its published history
  length; for an official action-conditioned predictor, all 33 steps if its context window allows it). We do not add our scene
  encoder to an external model.
- The table reports, per baseline, the number of context steps actually consumed. A baseline that cannot use more than H < 33 steps
  is reported as such (a property of that method, not a handicap we imposed).
- Same registered starts, same T, same test trajectories as the internal arms.

## Read throughput (cloud CPU, 4 cores, local disk, fake-encoded M1, one process, no prefetch; not the target machine)

| read | MB per window | windows/s (cold page cache) | windows/s (warm) |
|---|---|---|---|
| start + target frame only (no context) | 2.8 | 43 | 180 |
| plus the 32-tick context | 46.8 | 6.3 | 7.3 |

About 135 ms per context window on one core: the float16 -> float32 copy of 32 x 256 x 1408 values, a defensive clone and the
`isfinite` check of `SceneObservation`. A batch of 32 is about 1.4 GB of float32 context and about 4.4 s of reading on this CPU;
one validation pass (400 windows) about 55 s. On the target machine this should be measured first; if reading dominates the step
time, a prefetch worker or a float16 transfer to the GPU before the conversion (bit-identical) are the two cheap fixes. Neither is
done here.

## Checks run (CPU, relevant files only; the single full regression is run by the integration thread)

- `python -m pytest tests/test_ctx32_registered_context.py tests/test_ctx_scene_context.py tests/test_tierb_tier_baselines.py tests/test_wm_baselines.py tests/test_dset1_physlaw.py tests/test_dset2_collisions.py tests/test_enc21_encoder.py tests/test_s28c_small_validation.py tests/test_s28d_dyadic_rollout_sup.py -q -n 4`
- Deliberate mutations: 15 (start table, rotation, horizon key, start/target frame, horizon guard, control shift, context shift,
  training offset, validation starts, evaluation index, switch gate, JEPA-WM ignoring xi, JEPA-WM xi frame, JEPA-WM parameter
  count); 13 caught at first, the two survivors (horizon-128 key, horizon guard at end = 65) are caught after two added assertions.
- Fake-encoded M1 at `horizon=64` (`tools/encode_v7.py --fake-encoder --shard 0/200`) is used for the read tests.
- Not run: any end-to-end `run.py` training on a law dataset (a fake cache of 2000 x 65 steps is about 94 GB), any GPU run.

## Known limits and notes for the integration

- This branch is based on the Stage 1 integration head `integ/STAGE1-integration` efde773 (full-model 4d6b1e0 plus PEXAM5/8/6/7,
  ENC21, EXAMANS, the job table, DSET1 41e79df, DSET1b, DSET2 4552276). The commits of this segment are the CTX merge and everything
  after it. `variants.LAW_KNOBS` does not take `encoder` (law systems join `encode_v7` with the V-JEPA 2.1 encoder after the new
  action schedule; decided by DSET1 and the integration thread).
- `tests/test_ctx_scene_context.py::test_rate_table_matches_the_simulator_measurements` now excludes law systems (they have no
  divergence-rate rows; `--expansion-budget-rule sim` raises on them).
- The registered starts are defined in `datasets.REGISTERED_START_TICKS` and, for M3 only, in `physlaw.time_index.PROTOCOLS` (DSET2);
  a test checks they agree. M1, M2 at horizon 64 are registered here only (time_index still lists K = 8 for them).
- M3 at `horizon=64` is re-aimed data (not a prefix of its 32-tick data); the dataset string must distinguish it. This segment keys
  only on `system in LAW_SYSTEMS and horizon == 64`.
- Memory: one K = 32 context is 32 x 256 x 1408 float32 = 46 MB per window, about 1.5 GB for a batch of 32, on top of the model.
- Scene-encoder capacity: see `unified-plan/physics-dataset/results/context-encoder-capacity/` (proxy-feature probe; the encoder pools
  per-token features over tokens without grid coordinates).

## Stage 2 (2026-12-17): v1.3 main scenes, legal starts per T, A6 wiring switch

Source: prereg v2.0 §12.2 (Jerry adopted the new grading at 01:02 UTC), merged proposal §5/§7, dataset v1.3/r10 §3.3
(approved 01:03 UTC), DSET3 commit a4ff749 (`schedule=v13` knob).

- **Registered-context datasets** (`datasets.registered_context`): law systems M1–M3 at `horizon=64` (as before), plus
  `double_well` and `pendulum` at `horizon=64` with `schedule=v13` (`REGISTERED_MAIN_SYSTEMS`). Old-schedule horizon-64
  main scenes (long-horizon test sets) stay unregistered. Examples: `double_well~horizon=64,prand=train,schedule=v13:2000`,
  `pendulum~horizon=64,prand=train,schedule=v13,tubelet=pair:2000`.
- **Legal starts per T** (`REGISTERED_LEGAL_STARTS`, `legal_starts(T, spec)`): T ≤ 8 at {32, 38, 44, 50, 56}, T = 16 at
  {32, 38, 44}, T = 32 at {32} (s + T ≤ 64). Same table as `physlaw.schedule` STARTS / CONTEXT / HORIZON / LEGAL_STARTS
  (test `test_registry_matches_the_dataset_schedule`, skipped until schedule.py is on the same branch; checked by hand
  against DSET3 98cfc7c).
- **Test windows**: `test_start_ticks(tid, spec)` on registered datasets now returns all five starts (M3: those at or after
  the earliest usable start), was two per trajectory. `exam_windows(spec, durations)` lists (trajectory, s, T) for every
  test trajectory at every legal start (§12.2 "every legal start"). Validation keeps two registered starts per trajectory
  (`registered_start_ticks`, 50 × 2 × 4 = 400 windows). `registered_context`, `registered_start_ticks`, `validation_ids`
  keep their names and signatures (job-table thread depends on them).
- **Reads**: `context_cache` accepts T = 16 and 32 (end ≤ 64). v1.3 control segments longer than 8 ticks pass because DSET3
  relaxes `systems.LongControls` under `schedule=v13` / law `spec ≥ 3`; manifest control fields are unchanged.
- **action_check** validation windows on registered datasets use the registered starts, read through `context_cache` and
  attach the context (test windows already went through `evaluation.load_test_window`). `space_eval` (space caches, 32 ticks)
  and the exam-side `reference_predictors` are not touched.
- **A6 wiring switch** (Jerry's card still open; default = recommended option): `run.py --wm-context {xi, xi-history, history}`
  / `PO_JEPA_WM_CONTEXT`, only with `--condition jepa_wm_small` and `--scene-context`; an inherited non-default env value
  without the flag is refused. `xi`: as in stage 1. `xi-history`: ξ plus the rollout starts from the last 2 real context
  frames + start frame (native window W = 3, the same as the 4-frame training clips). `history`: no scene encoder (same
  parameters as the context-free A6), native history only. Training is unchanged in all three (history only changes
  inference). Chained predictions carry the last 2 rollout frames; chaining from a half-integer output is refused.
  Recorded in `info["wm_context"]`; checkpoints carry `history: true` only in the history modes and do not cross.
  Parameter match (formal root, M1, ctx32): 3m — xi / xi-history 0.03 %, history 0.25 %; 1m — xi 0.16 %, history 1.46 %
  → refused by the ≤ 1 % rule (not relaxed). The formal Stage 1 scale is 3m.
- **Checks**: relevant files only (test_ctx32_registered_context, test_dset2_collisions, test_wm_baselines,
  test_ctx_scene_context, test_act_action_check). Deliberate mutations: see the handoff.

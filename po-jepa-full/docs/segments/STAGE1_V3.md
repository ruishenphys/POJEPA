# STAGE1-V3: Stage 1 job table for five systems, the double-well unit and the tabletop formal block

Segment P6 / P6b of the "Stage 1 end-to-end" plan (2026-12-20). Base `seg/V14-rotation` 81c071aa. Files:
`tools/make_stage1_v3_jobs.py` (job table generator), `tools/collapse_stage1_v3.py` (system-level collapse table, port of the
2026-12-16 `collapse_stage1.py`), `tests/test_stage1_v3_jobs.py`.

## What the table runs

| Unit | Scenes (textbook.SCENES, first batch) | Families |
|---|---|---|
| kinematics K | tilt_single_puck, projectile, tilt_many_pucks | one per system (four-systems prereg 5.1) |
| newton N | push_single_puck, push_all_pucks, push_one_puck_of_many | |
| collisions C | unequal_collisions/two_disc, /wall_return, /three_disc, bouncing_balls (descriptive only), /spin_friction | |
| rotation R | fixed_axis_wheel, rolling_incline (amendment 6) | |
| vibration O | spring_oscillator, pendulum, oscillator_net/dumbbell, open_chain, oscillator_net/triangle | |
| double_well DW | double_well (schedule=v14) | Stage 1 prereg 2026-12-16 section 12 (additional unit) |
| tabletop | `tabletop~encoder=vjepa21,pairs=1,tubelet=pair` + four held-out families | descriptive only |

Manifest blocks (`--blocks`, default `required,wm,tabletop`):

- `required`: LF-full (`po_jepa_full`, `--structure lf`) and TF (`matched_transformer`) x seeds 1703-1705 x six units.
- `wm`: JEPA-WM (`jepa_wm_small`) and DINO-WM (`dino_wm_small`) at the same tier (Jerry 2026-12-20 00:49 UTC: required arms).
  Same line as LF-full and TF with only the condition changed; JEPA-WM is ready, DINO-WM is `PENDING[TIERDW]`.
- `factorial` (optional, compute request Optional 1): LF-no-consistency and TF+consistency; adds `calibrate-addon`.
- `tabletop` (Jerry 2026-12-20 00:47 UTC, option 乙): LF-full and TF, 3m, seeds 1703-1705, 20000 updates; identity; the test
  split and the four held-out families by `run.py transfer --test-variant pairs=0,family=<f>`; v7 windows (33-frame clips
  leave no future after a 32-tick context), so no `--scene-context`.

All system units: tier 3m, 20000 updates, `--scene-context 32`, per-scene training counts from the learning-curve decision
(`lc_decision_<system>.json`, `complete` and `final_counts`); double well fixed at the registry 1600 training trajectories.

Compute-contingency order (manifest `contingency`, Jerry 2026-12-20): JEPA-WM and DINO-WM at the same tier are required and
never dropped. Steps: (1) drop the tabletop block; (2) cut the WM baselines (JEPA-WM, DINO-WM) to seed 1703 only; (3) drop
the optional 2x2 block. Within a step, units in the order K, N, O, R, C, DW. LF-full and TF are never dropped or reduced.
This replaces the prereg section 1.3 order "JEPA-WM first" (to be logged as an amendment); self-chosen: R between O and C,
the double well last, TF keeps three seeds. Dropped runs stay in the manifest as missing.

## Stages

`pin` (code pin + execution manifest) -> `lc-ref` (LOCAL machine, CPU: frame-hash reference of the learning-curve data,
uploaded with the task package) -> `encode` (registry datasets of the systems, double well, held-out test sets, tabletop)
-> `calibrate` (one calibration per unit, P2 default counts, file `configs/calibration/mix-<system>-u<updates>...yaml`;
every learning-curve run and every formal run of the root reads it, so it runs BEFORE the learning curve; its sha256 enters
the code pin) -> `lc` / `lc-next` (learning curve until every `lc_decide` exits 0) -> `encode-final` (system scenes at the
final counts) -> `reference` (reference predictors before any training result) -> `exam-cert` (E2 chain and certification,
before any answer sheet) -> `train` (expected list, check, add-on calibration, trainings, identity; tabletop block) ->
`collapse` (reference gate, action check of every run, collapse table with the `--reserve` list and E3's `excluded.json`)
-> `answer` (gate: every run has its collapse mark) -> `judge` -> `pack`.

Replacement seeds: `--reserve arm:unit:seed` for comparator arms only (TF, JEPA-WM, DINO-WM, TF+consistency), seeds 1706 then
1707; the collapse table prints the list. `--threads N` prefixes `PO_JEPA_THREADS=N` (CPU oversubscription seen on vast:
1.8 % GPU utilisation).

GPU card list (`checks.validate_target_device`): without `PO_JEPA_PORTABLE` training accepts a full RTX 4090, a full RTX PRO
6000 Blackwell (96 GB), a full A100 40/80 GB with MIG Disabled, and under v7 also full H100, H200, H800, A800 and L40S (MIG
off, capacity checked per model). Any other card - e.g. the RTX PRO 5000 Blackwell (48 GB) of the vast smoke on 2026-12-20 -
stops the first `train` / `lc` step with "F03 target requires full RTX4090 or full A100 ... set PO_JEPA_PORTABLE=1"; export
`PO_JEPA_PORTABLE=1` before the job script to accept it (full card, MIG off, >= 24 GB; recorded as `portable_unlisted_gpu`).
Independently of the card, the pinned dependency versions (torch 2.11.0, CUDA 13.0, numpy 2.4.3, PyYAML 6.0.3, Python 3.12;
`environment.verify_versions`) must match unless `PO_JEPA_PORTABLE=1`, which then records `portable_version_mismatches`.
Resume (`resume.verify_training_source`) still needs the same versions, logical device number and numeric settings; portable
mode only lets the physical card / host / CPU threads differ (both runtime.json kept). Mathematics, losses, random streams and
selection do not change. Calibration does not read the card list (it ran without the variable on the RTX PRO 5000).

## Smoke profile

`--profile smoke`: every block, one seed (1703), P2's smoke tier (500 updates, `--smoke-eval-count 10`),
16 training ids per scene, the learning-curve smoke layout (`configs/learning_curve/lc_smoke_layout.json`), `--smoke` / `--dev` on the exam
tools, separate roots `../results-stage1v3-smoke`, `../features-stage1v3-smoke`. The formal constants and the formal manifest
do not change (tested). The smoke roots that take effect (the defaults as well as `--results` / `--features`) are resolved
(links, junctions, `..`) and must be folders named `*smoke*` outside and not around the formal roots.

## Interfaces not merged (PENDING keys)

The list equals the PENDING dictionary of `tools/make_stage1_v3_jobs.py` (tested).

- `P2-MIX-EXT`: a per-scene count above 1600 for a scene of a mixed generator; the P2 split table lists 1600 training ids per
  scene and `datasets.train_prefix_length` refuses more (lines of such counts wait; smaller counts are ready).
- `P2-ADDON`: calibrate-addon / check-addon are refused under a physics-system mixture and at the smoke tier (still so at
  P2 c03d349; the factorial block is off by default).
- `P2-ACTCHK`: P2 checks a mixture job one generator at a time
  (`action_check.py run --job --dataset <generator>`); the collapse rule reads one r_col per unit and run, and
  `reference_predictors.py` takes one `--system` dataset, so the per-generator combination is still undefined.
- `TT-SMOKE-SUBSET`: run.py has no tabletop subset matching the smoke encoder (training / evaluation ids, pairs branch,
  transfer range); every smoke tabletop consumer waits. The formal tabletop block reads the full inventory and is ready.
- `E2`, `E2-SEEDS` (certification MC and outer seeds, to be registered in `e2.constants`), `E3` (answer sheet, judge,
  certification on seg/E3-system-judge), `TIERDW` (DINO-WM at the same tier), `WMS` (planning evaluation).

Without `--draft` the generator refuses to write a table that has such lines. Remove a key when its branch is merged and the
tests pass against it. The branch sits on seg/LC2-learning-curve-scripts (d4966822), which sits on seg/P2-system-training.

## Contract STAGE1-V3 needs from P2 (Codex STAGE1V3-1c A and B; not implemented here)

Mixed generators (one generator, several textbook scenes): `unequal_collisions` (collisions: two_disc, wall_return,
three_disc, spin_friction) and `oscillator_net` (vibration: dumbbell, triangle); `make_stage1_v3_jobs.mixed()`. For them
`lc_generate_encode.py` encodes an extended training prefix, `min(textbook.MAX_TRAIN, ceil(count x scenes x 1.15))` ids
(7360 for unequal_collisions at 1600 per scene), beyond the registry 2000 inventory. Ids per scene come from P2's
`configs/splits/multi_scene_ids.json` (per-scene training id lists, the order a per-scene count takes its first N from).

A, `PENDING[P2-MIX-CALIB]` on the formal `run.py calibrate` of collisions and vibration (stage calibrate; the other units
and the smoke profile, which names its counts, are not blocked). P2 provides one of:
1. `run.py calibrate --physics-system <s> --scene-context 32 --scene-train-counts <every scene key>=1600 ...` accepted as
   the calibration of the root, with P2 confirming that these are the ids its default-count calibration uses (the first
   1600 ids of each scene in `multi_scene_ids.json`); the consumer then takes the `train_override` path of
   `runtime/data.py:_v7_cache_metadata` (every id it uses is in the report's `records[].trajectory_id`, with
   `manifest_sha256`), not the exact-inventory path; or
2. `run.py calibrate --physics-system <s>` without counts reading that same fixed id set from a verified extended cache.
Either way the calibration record (the `mix-<system>` file) states its id set: `scene_train_counts` per scene key and the
sha256 of the sorted training ids, so every later run of the root can check it read the same sampling. Not acceptable:
changing the calibration sample silently to pass the check. Acceptance: a synthetic extended report (unequal_collisions
7360 training + validation ids; oscillator_net likewise) passes the calibration's metadata check, the id set equals P2's
default. Then this generator emits the explicit counts (if option 1) and the key is removed.

## Lifted after the P2 merge (fix4, P2 c03d349)

- P2-ENC-COUNT: encode_v7 `--train-count` / `--eval-count` exist; learning-curve, smoke and held-out lines are ready
  (`--eval-ids-per-scene` became `--eval-count`); lc_train_eval passes `--no-test-eval` (the curve caches have no test).
- P2-RESERVE: run.py takes 1706/1707 for run/resume/evaluate/transfer; replacement trainings are ready.
- P2-MIX-CALIB (A, option 1): collisions and vibration calibrate with `--scene-train-counts <every scene key>=1600`, the
  whole per-scene training lists of the split table (the P2 default id set); the calibration records
  `scene_train_counts` and `train_ids_sha256`.
- P2-MIX-FINAL (B): `encode_v7.py encode|finalize --system <g> ... --splits train,validation,test --train-count N` with
  N = `datasets.train_prefix_length(g, final_counts)`.

Finalize inventory rule (fix4, Codex STAGE1V3-fix3 P2-2; one rule for the learning curve and the final encode):
- Training: N is the generator-prefix length; finalize records the superset `textbook.train_ids(N)`; each consumer takes
  the first n_s ids of each scene list in `configs/splits/multi_scene_ids.json` (1600 training / 200 validation / 200
  test per scene). One resolver for N: `datasets.train_prefix_length`, called by `learning_curve_io.encode_train_count`
  (lc_generate_encode, no growth loop) and by `make_stage1_v3_jobs.prefix_length` (encode-final). Note that a raw max
  per-scene count is not a valid N.
- Evaluation: validation and test are exactly the per-scene lists of the split table (800 / 800 ids for
  unequal_collisions, 400 / 400 for oscillator_net), the same for every N and count, in encode_v7, run.py and
  `learning_curve_io.resolve_validation_ids` alike; the registry 1600-1999 pool is never the evaluation inventory of a mixed
  generator. The learning curve encodes train,validation only; the final encode adds test with the same rule.
- `resolve_train_ids` / `resolve_validation_ids` refuse a prefix shorter than N, a count above the table list (no fallback to
  the registry 2000) and an encoded manifest label that disagrees with the table.


## Guards added after Codex STAGE1V3-1b (4 P1, 11 P2; the 1c review found 3 + 3 of them only partly fixed)

- Collapse table: the newest attempt (`<run>-resumeN`, largest N) decides the training state; a report's `job_dir` must be
  a directory of that attempt (resolved path); a divergence needs FAILED.json itself to be one (ValueError, "finite",
  completed_updates >= 1) and the report's failure summary to match it in error_type, error and completed_updates. Every
  command that reads a report (table, `--require-complete`, `--require-reserve`) passes the reference gate first.
- Replacement: one replacement per (arm, unit) per table; `--require-reserve` gates the training on the collapse plan
  naming it; replacement trainings use run.py reserved seeds 1706/1707 (ready since fix4).
- Contingency: `--write-contingency <manifest> --drop-groups k` records that the first k groups of the fixed order are
  cut (monotone, bound to the manifest's sha256); cut runs are not trained, checked or answered and settle as missing
  placeholders (`dropped ...`), staying in `expected.json`.
- Every stage after `pin` checks the code pin and that `--blocks` / `--profile` rebuild the frozen manifest byte for byte;
  the formal profile always holds the blocks `required` and `wm`.
- The five systems' training caches (learning-curve tool, base counts) and their hash check are encoded in stage
  `encode`, before `calibrate`; the double well reads its dataset folder; the tabletop check runs in the segment after its
  calibration and the tabletop smoke has no `--smoke-eval-count`;
  `pack_results.py pack`. The learning-curve encode lines are ready (encode_v7 `--train-count`, fix4).
- Formal root: `--structure lf`, `--space-structure off` (Jerry 2026-12-20 01:27 UTC; inv-nyq is an ablation).

## Fixes after Codex STAGE1V3-1c (fix2)

What is checked is the table and its parsers / gates, not an end-to-end run: no encode, calibration or training ran.
- C: the five `make-reference` merges are five sequential segments `S1V3-LCREF2-<i>` with one command each; no table line
  uses a shell operator (`run_jobs.py` quotes them). Checked: runner `prepare` + `lc_check_hashes` parser.
- D: smoke tabletop consumers are `PENDING[TT-SMOKE-SUBSET]` (inventory contract, not only the parser).
- E: the action check runs as `collapse_stage1_v3.py --action-check <run> --arm <arm> -- <action_check args>`, which calls
  `action_check.py run --job` on `selected_attempt()` (newest `-resumeN`), the same rule `training_state` uses for the
  report check. Still `PENDING[P2-ACTCHK]` (system-level action check).
- F: smoke isolation checks the effective roots after `resolve()`, defaults included.
- A, B: lifted in fix4 (see above).

## Fixes after Codex STAGE1V3-fix2 (fix3)

- P2-1: the smoke pack, which reads the blocked tabletop summary, is `PENDING[TT-SMOKE-SUBSET]` too (the formal pack stays
  ready).
- P2-2: the finalize inventory rule above (prefix superset, the consumer resolves the per-scene subset, one N resolver).
- P3-1: the action-check wrapper refuses `--job`, `--job=...` and the argparse abbreviations `--j` / `--jo` after `--`.

## Tests

`tests/test_stage1_v3_jobs.py` (33 collected): units follow textbook.SCENES; manifest runs, contingency and replacement arms; the smoke
profile leaves the formal numbers alone; every stage of both profiles writes a draft with unique segments and outputs; 32-tick
context on every system line and never on tabletop; counts come from the learning-curve decision and bad decisions are
refused; replacement lines and refusals; every ready `run.py` line of encode, calibrate and train (both profiles) passes
P2's `run.py` parser and gates; every learning-curve line passes the LC2 tools' parsers; `lc_train_eval`'s LF-full flags
equal the table root plus the 32-tick context; collapse table (replacement plan, diverged runs, `excluded.json`, reference
gate, unfinished training refused, gate before answers). Codex STAGE1V3-1c: reference merges survive
the runner (C), smoke tabletop consumers blocked (D), action check follows the selected attempt (E), default smoke roots
resolved (F), mixed-generator lines stay blocked on P2 (A, B), this doc matches the PENDING keys and smoke counts (G).

## Fixes after Codex STAGE1V3-fix3 (fix4)

- Merged seg/P2-system-training c03d349; lifted P2-ENC-COUNT, P2-RESERVE, P2-MIX-CALIB, P2-MIX-FINAL; P2-ADDON and
  P2-ACTCHK stay (not provided by P2); new P2-MIX-EXT (counts above the split table).
- P2-2: the learning-curve resolvers read the split table (train / validation / test per scene) and the same N resolver
  as encode-final.

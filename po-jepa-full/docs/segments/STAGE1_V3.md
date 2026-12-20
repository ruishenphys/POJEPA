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
  Their lines are `PENDING[WM-TIER]` until the thread that scales them registers the interface.
- `factorial` (optional, compute request Optional 1): LF-no-consistency and TF+consistency; adds `calibrate-addon`.
- `tabletop` (Jerry 2026-12-20 00:47 UTC, option 乙): LF-full and TF, 3m, seeds 1703-1705, 20000 updates; identity; the test
  split and the four held-out families by `run.py transfer --test-variant pairs=0,family=<f>`; v7 windows (33-frame clips
  leave no future after a 32-tick context), so no `--scene-context`.

All system units: tier 3m, 20000 updates, `--scene-context 32`, per-scene training counts from the learning-curve decision
(`lc_decision_<system>.json`, `complete` and `final_counts`); double well fixed at the registry 1600 training trajectories.

Compute-contingency order (manifest `contingency`): whole blocks in the order tabletop, wm, factorial; within a block, units
in the order K, N, O, R, C, DW; LF-full and TF are never dropped. The prereg fixes "JEPA-WM first, then the 2x2 pair, systems
K, N, O, C"; self-chosen here: DINO-WM goes with JEPA-WM, tabletop is dropped first (descriptive), R sits between O and C,
the double well last. Dropped runs stay in the manifest as missing.

## Stages

`pin` (code pin + execution manifest) -> `encode` (double well, held-out test sets, tabletop) -> `lc` / `lc-next` (learning
curve until every `lc_decide` exits 0) -> `encode-final` (system scenes at the final counts) -> `reference` (reference
predictors before any training result) -> `exam-cert` (E2 chain and certification, before any answer sheet) -> `train`
(expected list, calibration, check, add-on calibration, trainings, identity; tabletop block) -> `collapse` (reference gate,
action check of every run, collapse table with the `--reserve` list) -> `answer` (gate: every run has its collapse mark) ->
`judge` -> `pack`.

Replacement seeds: `--reserve arm:unit:seed` for comparator arms only (TF, JEPA-WM, DINO-WM, TF+consistency), seeds 1706 then
1707; the collapse table prints the list. `--threads N` prefixes `PO_JEPA_THREADS=N` (CPU oversubscription seen on vast:
1.8 % GPU utilisation).

## Smoke profile

`--profile smoke`: every block, one seed (1703), 200 updates, 40 training and 10 evaluation ids per scene, the learning-curve
smoke layout, `--smoke` / `--dev` on the exam tools, separate roots `../results-stage1v3-smoke`, `../features-stage1v3-smoke`.
The formal constants and the formal manifest do not change (tested).

## Interfaces not merged (PENDING keys)

P2-SYSTRAIN, P2-SMOKE, P2-ACTCHK (seg/P2-system-training), LC2 (seg/LC2-learning-curve-scripts), E2
(seg/E2-exam-measurement-chain), E3 (seg/E3-system-judge), WM-TIER, WMS. Without `--draft` the generator refuses to write a
table that has such lines. Remove a key when its branch is merged and the tests pass against it.

## Tests

`tests/test_stage1_v3_jobs.py` (15): units follow textbook.SCENES; manifest runs, contingency and replacement arms; the smoke
profile leaves the formal numbers alone; every stage of both profiles writes a draft with unique segments and outputs; 32-tick
context on every system line and never on tabletop; counts come from the learning-curve decision and bad decisions are
refused; replacement lines and refusals; every tabletop `run.py` line passes `run.py`'s own parser and gates; collapse table
(replacement plan, diverged runs, reference gate, unfinished training refused, gate before answers).

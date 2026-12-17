# LC1: learning-curve pre-run, nested subsets and decision rule

Base: `full-model` bb06f91. New files only; nothing existing changes behaviour.

| File | Role |
|---|---|
| `src/po_jepa/learning_curve.py` | library: layout, nested subsets, evaluation records, paired bootstrap, decision rule |
| `tools/lc_subset.py` | writes the training subset (per scene: count, id ranges, sha256 of the id list) of one run |
| `tools/lc_decide.py` | applies the rule to the runs of one system, writes `<system>-decision.json` |
| `tools/lc_plot.py` | learning curves with the thresholds drawn in (matplotlib, recomputes the same decision) |
| `configs/learning_curve/lc_prerun_layout.json` | scene keys of the four systems and the per-scene id layout (**provisional**, see 4) |
| `tests/test_lc1_learning_curve.py` | 35 tests |

The rule is task sheet `task-sheets/2026-12-17_learning-curve-prerun/..._for-vastai.md` section 5, frozen before any
result. Its constants are module constants in `learning_curve.py`, not configuration.

## 1. Subsets

Every scene has its own id space: train 0-1599, validation 1600-1799, test 1800-1999, added training trajectories
from 100000 (dataset v1.4, `physlaw/textbook.py` `train_ids`: 2000-3999 are certification ids and 10000-40199 the
v1.3 experiment blocks). The start is the layout's `extension_start`; with 2000 the rule reproduces the DATA8K
numbering of `datasets.DatasetSpec`. A run at fraction f uses
ids 0 .. f*1600-1 of every scene (12.5 / 25 / 50 / 100 % = 200 / 400 / 800 / 1600). Ids are i.i.d. draws, so the
prefix is a random subset and the subsets are nested. 200 % and 400 % are 0-1599 plus 100000-101599 / 100000-104799.
Validation and test ids are never in a subset.

Wording for people (Jerry 2026-12-17 12:22 UTC, card A): documents, reports and figures count trajectories within
their split from 1 (training #1-#6400, validation #1-#200, test #1-#200); the ids above stay in code. The subset file
carries both (`train_numbers`: training #1601 is id 100000). Only the sizes 200, 400, 800, 1600, 3200, 6400 are accepted.

## 2. Evaluation record (`<run dir>/lc_eval.json`, written by the future `lc_train_eval.py`)

```json
{"schema": "lc-eval/1", "system": "kinematics", "seed": 2703, "role": "curve",
 "scene_train_counts": {"<scene>": 800, ...},
 "scenes": {"<scene>": {"D_pos_T8":  {"trajectory_ids": [1600, ..., 1799], "numerator": [...], "denominator": [...]},
                        "D_pos_T16": {...}, "D_resp_T8": {...}, "D_resp_T16": {...}}}}
```

- role `curve`: all scenes at one fraction, seed 2703; seed 2704 only at 100 %. role `add`: seed 2703, exactly one scene
  at 3200 or 6400, every other scene at 1600 (one run per added scene, rule 1). role `confirm`: seed 2703, counts must equal the decided counts.
- Per trajectory, numerator and denominator are the sums over that trajectory's windows; D = sum(num) / sum(den)
  (ratio of sums, as the supplementary preregistration). D_pos covers all 200 validation trajectories; D_resp is
  optional per scene (both horizons or neither) and covers the eligible trajectories. Every run must use the same
  trajectories per scene and metric (paired comparison).

## 3. Rule as implemented (per scene s, metric m)

- delta = max(0.05 * D_100, 0.005, 2 * SE_boot(D_50 - D_100), |D_100(2703) - D_100(2704)|); the seed term is omitted
  and reported when there is no seed-2704 run. SE_boot: paired trajectory-cluster bootstrap over all 200 validation trajectories (for D_resp a
  trajectory without eligible windows enters as 0/0), B = 2000, generator
  seeded from (system, scene, metric, pair), SD with ddof 1.
- add if any metric has D_50 - D_100 > delta (strict). Then one add run with the scene at 3200; double again to 6400
  if D_1600 - D_3200 > delta_step for any metric; never beyond 6400; still improving at 6400 is flagged.
- otherwise reduce to the smallest f with D_f' - D_100 <= delta / 2 for every metric and every tested f' >= f;
  keep 1600 when that f is 100 %.
- any f < f' with D_f' - D_f > delta (gets worse with more data): no reduction, flag `worse_with_more_data`
  (and `reduction_blocked` if it would have reduced); an add still stands.
- confirmation run at the decided counts: each metric needs D_final - D_100 <= delta (base delta); a scene that fails
  moves to the next larger size tested for it, with no further runs.

Readings the sheet does not spell out (please check them):
- R1 "compared with D_100 by the same test": step a -> b uses delta_step = max(0.05 * D_b, 0.005,
  2 * SE_boot(D_a - D_b), seed gap); for a = 800, b = 1600 this is the sheet's delta.
- R2 an added scene keeps at least 3200 (the sheet says it "gets 1600 more"); a doubling that does not help stops the
  doubling but does not undo the first one.
- R3 failed confirmation with no larger tested size: count unchanged, flag `confirmation_failed_no_larger_size`.

`lc_decide.py` exits 0 when complete, 3 while add or confirmation runs are pending (listed in `next_runs`), 2 on
invalid input.

## 4. Not in this segment

- Kinematics and Newton scene keys are the v1.4 generator names; collision and oscillation keys other than
  projectile, spring_oscillator, open_chain are still placeholders. Replace them (and the id layout if v1.4 changes it) before the pre-run commit is pinned.
- `lc_generate_encode.py`, `lc_check_hashes.py`, `lc_train_eval.py` (training on a subset, per-scene validation
  readout) depend on the v1.4 dataset code and come later.

## 5. Verification (CPU only)

- `pytest tests/test_lc1_learning_curve.py`: 35 passed.
- Deliberate breakage: 15 mutations of `learning_curve.py` (tolerance constants, delta/2, seed-gap sign, reduction
  scan, rule 5, bootstrap pairing and SE, ratio of sums, extension numbering, add-step delta, confirmation fallback,
  400 % cap, D_pos coverage), all 15 caught by the test file.

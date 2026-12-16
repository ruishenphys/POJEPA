# PEXAM7: turn window-level exam answers into the inputs of the Stage 1 judgement (evaluation only)

2026-12-16 · exam spec §12 (`unified-plan/physics-exam/2026-12-15_physics-exam-spec.md`) · preregistration `unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md`
v1.1 §8.0, §8.3, §8.5; §7 note two items 1, 2, 12; note three items 17–19; note four items 22–24; note seven item 30 (c); v1.2 §9 (two window sets) · base: PEXAM6 (`seg/PEXAM6-relative-judgement`) · branch `seg/PEXAM7-score-inputs`

No change to training, data or models, and no change to any verdict of PEXAM4 or PEXAM6. `pexam3_validate.py dphys` stores one more key, `first_diff`; the report of `pexam4_tiers.py` gets three more fields (`reps`, `answers_sha256`, `dphys_sha256`). All other outputs are unchanged.

## 0. Two window sets (prereg v1.2 §9; decided by Jerry 2026-12-16 16:34 UTC: "compare on 200 trajectories, pass lines on 30")

| | Law subset (the 30 lowest-numbered test trajectories) | Full set (all 200 test trajectories) |
|---|---|---|
| Scene file | `windows/scene.npz`: true law + direction laws, theta_k, admission | `windows/scene_full.npz`: true-law reference only (perception floor, static, m_w, truth) |
| Source | validation answers, dphys, report4 | the validation chain's extra "true law only" pass (`..._true_n200.npz` and its dphys) |
| Computed here | theta_k, admission, tier verdicts, `absolute.json`, `admission_tiers.json` (resampling as in the validation, n = 30) | per-trajectory error sums, `admitted.json`, amplitude bins, strata, count table (PEXAM6 resamples per §2.2, n = 200) |

- A model answers once, on all windows of the full set; the law subset uses the rows of its 30 trajectories (`ModelAnswers(..., superset=True)`). Full-set e* is never compared with theta_k.
- Cells of the full-set analyses = cells admitted at the medium tier on the law subset, minus §9.2 (i): cells whose full-set denominator Σs − Σf is not positive on the whole test set or in any registered draw
  (`full_set_cells`, same streams as PEXAM6's `scene_draws`). (ii) cells with range < 0.5 are kept and listed in `full_set_cells.json` under `low_range`; `cells_range_ok` is the set without them.
  A horizon of §8.3 also needs the causal cell of every quantity to be in this set.
- **Overlap check** (§9.3, `check_overlap`; nothing is written unless it passes): every law-subset window is in the full set; same donors and first differing tick; simulator truth and m_w equal to 1e−9;
  per cell, the window means of the perception floor and of static differ by at most 1% of the denominator s̄ − f̄ (`--tol`). Written to `overlap_check.json`.
- **Feature check** (§9.3, last item): every model answers file must carry `.real` and `.start` (the same reader on the real future / start features of the training machine's cache); their per-cell mean errors must be within 1% of the denominator of the scene file's
  perception floor / static (on the full set), else the run is refused.
  The Q-cf perception floor has no feature check, because the training cache has no frames of u′ (agreed by the preregistration owner, 17:13 UTC; the Q-cf full-set reference has a single source, the validation thread).
  "Same two action segments" of §9.3 (a) is checked through the donor index, the first differing tick and the u and u′ truths to 1e−9 (same confirmation).
- **Subset representativeness table** (§9.4) `subset_representativeness.json`: f̄, s̄ and range of each medium-admitted cell on both window sets, the median m_w of Q-cf, means of the per-trajectory parameters.
- A scene without `scene_full.npz`: only the law-subset outputs are written, no per-trajectory sums (§9.3: never fall back to the 30 trajectories for the relative comparison).
- `absolute_detail.json`: the tier detail says "judged on the law subset"; e* of the two core dimensions on both window sets side by side (descriptive); dimension scores on the full set.

## 1. Where it sits

Validation (answers, dphys, tier report) → **scene file export** → `windows/scene.npz`; model answers (segment EXAMANS) → `windows/<arm>_seed<seed>.npz`;
job table → `<table>/expected.json` (the scenes each arm runs in this table);
**this tool** `pexam7_inputs.py` → `reference.npz`, `<arm>_seed<seed>.npz`, `admitted.json`, `absolute.json`, `trend_counts.json`, `provenance.json` → judgement `pexam6_judge.py`.

| File | Content |
|---|---|
| `src/po_jepa/physics_exam_inputs.py` | core, numpy only |
| `tools/physics_exam_dwad/pexam7_inputs.py` | command line; keys and shapes of both input files are in its header |
| `tools/physics_exam_dwad/pexam7_export_dwad.py` | double well, advection-diffusion, wave: scene files from validation answers, dphys, report4 |
| `tools/physics_exam_dwad/check_export7.py` | synthetic end-to-end check: validation answers → scene files → this tool, against hand computation |
| `tests/test_pexam7_inputs.py`, `tools/physics_exam_dwad/mutate_pexam7.py` | 34 tests; 38 deliberate breaks |

## 2. What is computed (formulas and sources)

1. **Window error** (spec §4.1, §4.3; same as `pexam3_score.Answers`): Q-main e_w = ‖R(ẑ(u)) − y(u)‖; Q-cf e_w = ‖(R(ẑ(u′)) − R(ẑ(u))) − (y(u′) − y(u))‖;
   stepwise e_w = ‖R(ẑ_step(u)) − y(u)‖. Models hand in reader outputs; errors are computed in this one place.
2. **Per-trajectory sums**: for each cell `dimension|readout|T|quantity`, the error sum and window count of every trajectory; the reference gives the sums of the perception floor and of static (for Q-cf: action-blind).
   Dimensions follow spec §12.5: accuracy = fine_main, causal = fine_cf, temporal = stepwise (T ≥ 2; reference, theta_k and admission of fine_main),
   spatial = coarse_main (and native12_main when present); mechanism is not validated and has no cells. Coarse-grid Q-cf belongs to no dimension and is not written.
3. **Tier pass** (spec §12.2, §12.5): in every draw e* = (ē − ē_f)/(ē_s − ē_f), D(j, p) = Σ d / Σ m and the direction laws' e*_j(p) are recomputed together,
   theta_k = `physics_exam_tiers.tier_theta`; a cell passes tier k ⇔ the one-sided 95% upper bound of e* − theta_k is ≤ 0 (`cell_pass`); an item's p = the largest p over its admitted cells of that tier.
   Resampling = the validation's: whole trajectories, `default_rng(20261215).integers(0, n, n)` drawn 2000 times (identical draw by draw to `pexam3_score.boots`), stored as per-trajectory counts;
   not the relative comparison's sub-streams of prereg §2.2 (confirmed by the judgement thread, 16:02 UTC).
4. **absolute.json** (note two item 12, note three items 17–19): every run (1706 and 1707 included), five dimensions, three tiers has an entry `p, n_cells, all_cells_pass` (independent of the family).
   `verdict` only for original seeds: one main table = (arm, seed), columns = all scenes this arm **is scheduled to run** in this table (`<table>/expected.json`, required, fixed before training,
   never inferred from the answers received), family = all (dimension, scene) items of this table with admitted cells at this tier. An answers file outside the list is an error.
   Replacement seeds and (arm, seed) pairs with a listed scene but no answers get `verdict` null: families by version and by seed slot, and divergence placeholders, are PEXAM6's. `admission_tiers.json` serves PEXAM6's placeholders.
5. **Amplitude bins** (prereg §8.3, note two item 1): horizons = the T at which fine-grid Q-cf is medium-admitted for every quantity; fewer than 3 → not written; per quantity the octile edges are set once on
   m_w = ‖y_w(u′) − y_w(u)‖ of all registered windows of these horizons pooled (`numpy.quantile`, linear interpolation); a value exactly on an edge goes to the upper bin; keys `trend|stratum|T|quantity`, shape [trajectories, 8].
   Supported bins are chosen by PEXAM6; nothing is filtered here.
6. **Strata** (descriptive): `all`; `from_start` = windows whose two executed action sequences differ at tick 0, not written when all windows do;
   `nat1/2/3` = terciles of the natural motion amplitude ‖y_w(u) − y_s‖: edges set once per quantity on all registered windows of the horizons used, **pooled** (note four item 22),
   a value exactly on an edge goes to the upper stratum. All strata use the bin edges of `all`.
7. **First differing tick** (§8.3 stratified diagnosis (1)): `first_difference` in `trend_bins.json`, per horizon the window counts by first differing tick and the count of windows with no difference inside the window.
8. **Count table** `trend_counts.json` (note four item 24; model-independent, written before any answers are read): per quantity, stratum × octile bin × horizon window counts and distinct-trajectory counts;
   the 10/25/50/75/90% quantiles of m_w and of the natural motion amplitude per horizon; supported bins `full_set` (≥ 20 windows per horizon in the bin, range ≥ 0.5) and `stable`
   (plus the stability condition of note two item 2, with PEXAM6's registered per-scene streams `scene_draws`, scene set = the folders of this table that have a full-set scene file). `stable` of stratum `all` = the supported bins of the main analysis.

## 3. Guards

- `adm` must be boolean or 0/1; NaN is refused.
- When the scene file carries `theta_ci` and `--draws` equals the validation report's draws, the recomputed 2.5 / 97.5 percentiles of the resampled theta_k must equal the report's (catches window misalignment that keeps totals unchanged);
  the exporter requires `answers_sha256` and `dphys_sha256` of report4 to equal the current files.
- An output `<arm>_seed<seed>.npz` whose source answers are gone: error; removed only with `--prune`.
- The theta_k recomputed from the scene file must equal the validation report's theta_k (every tier with admission, `check_theta`), else refused.
- `answers_sha256` and `reader_sha256|<grid>|<quantity>` of the model answers must equal the scene file's; the window set must be the same; NaN or inf is refused.
- Feature check of `.real`, `.start`: see §0 (tolerance `--tol`, the 1% of prereg §9.3). A horizon with denominator ≤ 0: a mean difference of at most 1e−9 counts as 0, otherwise inf.
- A cell admitted at some tier without the model's reading: error, never recorded as "cannot be judged".

## 4. Codex review (PEXAM7, 2026-12-16, "changes required") and what was done

| Finding | Action |
|---|---|
| P1 PEXAM6 does not form families by version and does not check the upstream verdict | the review ran on an outdated base; PEXAM6 has since implemented it and this branch is rebased onto it |
| P1 the scene set is inferred from the answers received; a wholly missing scene shrinks the family | `expected.json` is required; a listed scene without answers gives no verdict |
| P1 old outputs are still read by the judgement after the source answers are withdrawn | error; removed only with `--prune` |
| P2 NaN in `adm` counted as admitted | refused |
| P2 0/0 when the perception floor is 0 | see §3 |
| P2 report4 not bound to the answers file; theta_k only checked on totals | sha256 binding; cross-check of the resampled theta_k intervals |
| P2 nat terciles set per horizon, so strata are different windows at different horizons | note four item 22: pooled |

Not re-reviewed after these changes. Later additions Codex has not seen: the two window sets of prereg v1.2 §9 (§0), the full-set export, and `provenance.json` (§6).

## 5. Not done

- The double-well chain's full-set export exists (`pexam7_export_dwad.py --full-ntest N --full-out FILE`, reads `<tag>_base_true_n<N>.npz`); against the real files of the V-JEPA 2.1 validation chain (PEXAM5 / PEXAM8) it has only been checked on a toy sample, not on formal answers.
- A second branch `seg/PEXAM7-truth-replay`: `pexam7_truth.py` replays the true law only and writes the full-set simulator truth (CPU) to cross-check the validation chain's truth; it is not a reference.
- Scene file export for the classical scenes (pendulum etc.): `pexam2_*` is not on this base; to be written on the integration base after `pexam7_export_dwad.py` (two quantities, position and velocity).
- No real model answers have gone through this chain yet.
- The `first_diff` key added to `pexam3_validate.py dphys` has only been syntax-checked and checked on synthetic data.

## 6. Provenance (prereg §7 note seven item 30 (c))

Each table gets a `provenance.json`. It only records; whether the entries agree is judged by PEXAM6.

- `runs["<arm>/<scene folder>/seed<seed>"]`: the string keys `evaluation_source_sha256`, `tool_sha256`, `train_delivery_manifest_sha256`, `eval_delivery_manifest_sha256`, `train_consumer_sha256` of the answers npz, copied as they are (JSON strings decoded), null when the answers do not carry them; plus `file_sha256` of the answers file.
- `reference["<scene folder>"]` (scene_full.npz) and `law_subset["<scene folder>"]` (scene.npz): `evaluation_source_sha256`, `tool_sha256`, `file_sha256`. The exporter passes the validation answers' `evaluation_source_sha256` through; `tool_sha256` = the exporter's own digest together with the `tool_sha256` the validation answers registered.
- `score_inputs.tool_sha256`: digests of this tool's four files (pexam7_inputs.py, physics_exam_inputs.py, physics_exam_relative.py, physics_exam_tiers.py).

These keys are written by whoever produces the answers (model answers: EXAMANS; validation: the V-JEPA 2.1 chain). This segment does not fill them in and does not refuse a file that lacks them.

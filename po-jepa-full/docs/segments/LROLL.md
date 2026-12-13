# LROLL: multi-step rollout score next to the ladder main score (2026-12-13)

Requested by Jerry 2026-12-13 ("already found the problem, change it directly") after the consistency-method audit (`unified-plan/consistency-audit/2026-12-13_consistency-method-audit.md` §3.3, §5 item 2 in the project folder). The main score is not redefined; this adds one parallel, descriptive measure.

## What changed

- `tools/summarize_ladder.py`: for every cell that already gets a main score, a **rollout score** with the same windows W_T (test, grid 16, point, T in {1, 2, 4, 8}) and the same denominator (mean `future_jepa_distance` of `identity` over W_T). Numerator: the condition's `rollout_future_jepa_distance` (`evaluation.unit_rollout`, already written in every grid-16 point row since v7.1). rollout_gain_T = 1 − mean d_roll / mean d(identity); rollout score = 100 × mean of the four. Stored as `rollout_score`, `rollout_gain_by_duration` per cell; comparisons get `rollout_difference`, `rollout_call` (same 2.0-point wording), `rollout_difference_by_duration`. `LADDER_SCORE.md` gets a rollout column in the main table, a per-duration rollout table and a rollout comparison table.
- Checks: `identity`'s rollout distance, where present, must equal its direct distance window by window (it predicts the start frame both ways); otherwise the scene gets no rollout scores. A condition whose rollout distance is missing, negative or non-finite on any score window gets no rollout score. Both go to the new list `rollout_problems`, never to `problems`: the main score and its admission are unchanged.
- T = 1: the rollout is one step on the canonical controls; direct prediction feeds the controls split at T/2 and concatenated (`point_metrics`). Bitwise the same for PO-JEPA; TF tokenises per segment, so its T = 1 rollout gain can differ (DW ladder: 1m 25.30 vs 25.10, 3m 36.05 vs 35.93). This is the known two-feeding-modes difference (LEVAL, AUDIT1 #1), not a rollout error; written in the docstring and the report header.
- Docs: `SCALE_LADDER_RUNBOOK.md` §1b (new paragraph after the main-statistic paragraph).

## Not changed

Main score definition, windows, admission, 2-point rule, evaluation rows, model, training, job files.

## Verification

- `tests/test_ladder_score.py` 44 → 51 (rollout value and identity denominator, only grid-16 training durations, missing rollout drops only the rollout score, negative rollout, identity rollout ≠ direct blocks the scene's rollout, identity rows without rollout still scored, markdown). Fixture rows now carry `rollout_future_jepa_distance` on grid-16 points like real rows. With `tests/test_painter_only.py`: 72 passed.
- Mutation check: 14/14 caught (script `small-validation-results/scale-ladder-dw/lroll-verify/run_mut_lroll.py` in the project folder).
- Real rows (machine B, DW, code 95ccb7c; identity borrowed from C3 as in the LSTRAT verification): main scores bitwise unchanged; rollout scores 1m full 25.24 / no-consistency 13.02 / TF 13.34, 3m full 38.58 / TF 16.37, equal to the audit's hand computation; C3 identity rows: 2400/2400 rollout = direct bitwise; no rollout problems.

## Codex LROLL1 (needs changes: 1 P1, 1 P2, 1 P3) and LROLL-fix1

All verified and fixed:
- P1: a NaN or ±Inf rollout distance still went through the shared `sv.row_problems` (which checks every value), so the cell lost its main score and the problem went to `problems`. Now `main_row_problems` runs `sv.row_problems` on a view of the rows without the rollout metric (the shared checker is unchanged); the rollout checks report it. Tests: condition NaN/±Inf, identity NaN/+Inf keep the main scores and comparisons; a non-finite other metric still blocks the main score.
- P2: only the first identity seed's rollout was checked. Now every identity seed is checked, the problem names the seed, and only the scene's rollout scores are withheld. Test: second seed with a wrong rollout distance.
- P3: the runbook said the consistency terms "cannot help [direct prediction] by construction". They share parameters with the JEPA loss, so they can help or hurt it; reworded to "whether they improve direct or rollout prediction is for the control arms to show". The TF T = 1 difference is now worded "can differ", with the measured DW values.
Tests: `tests/test_ladder_score.py` 58 (the 7 new ones fail on 2ff0eaf, 6 of them; the "other metric" one passes on both, as intended).

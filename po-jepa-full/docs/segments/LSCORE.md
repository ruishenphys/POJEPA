# LSCORE: the one main statistic of the scale ladder, and the `identity` evaluation (2026-12-05)

Decided by Jerry 2026-12-05 13:50 UTC (decision card in the thread on the remaining headroom; Codex AUDIT1 #14/#17/#21), to be fixed before any ladder result is seen.

## What changed

- **Main statistic** (`tools/summarize_ladder.py`, new): test split, grid 16, direct prediction, `future_jepa_distance`. For each T in {1, 2, 4, 8} control cycles, W_T = all registered grid-16 test windows of duration T (weight 1 each); gain_T = 1 − mean_{W_T} d(model) / mean_{W_T} d(identity) (ratio of means); score = 100 × mean of the four gain_T, in points. ours − TF (`po_jepa_full` − `matched_transformer`) and `po_jepa_no_consistency` − `po_jepa_full` per scene and seed, per duration and averaged; |difference| < 2.0 (unrounded) = "not distinguishable". Labelled as screening only (one seed, fixed updates: chooses tiers, not a confirmatory result).
- **Admission** (a cell gets no score, the reason is listed; nothing is scored on a subset): finished job (resume folders included), condition/seed/dataset/variant consistent with its folder and result root (`-n<count>` suffix of the data-amount control checked against the dataset), complete evaluation rows (`summarize_small_validation.row_problems`), the same registered queries as `identity`, every window read the same feature file as `identity` (`source.actual_manifest_sha256`), identity of several seeds equal window by window. Identity of the same scene in different result roots is compared window by window and reported (does not block). Unfinished or diverged jobs are listed as missing.
- **`identity` at a `--scale` tier**: `run.py run --condition identity` is accepted at a tier (`checks.SCALE_REFERENCE_CONDITIONS`; only `run`; without `--scale`, BE still refuses it). It has no parameters; nothing else in the model or training code changed.
- **Job files** (`tools/make_small_validation_jobs.py`): `scale-ladder` gets one `identity` line per scene at the end of each `S<tier>-D` (first seed of the file) and a score line at the end of `S<tier>-E`; `scale-data` the same (`-D`, `-E`); new `--stage scale-identity` (sections `S<tier>-I`, `SZ`) for machines that started with the old job files (runbook §5c, second clone, calibration copied).
- Docs: `SCALE_LADDER_RUNBOOK.md` §1 counts, §1b (the statistic), §4 and §8 command counts, §5, new §5c; `GPU_TASKS.md` §8o.

## Not changed

Model, losses, training, evaluation rows, calibration, `summarize_v7.py` (kept untouched to avoid conflicts with the unmerged `seg/AUDIT1-fixes`, which edits it for #15).

## Tests

`tests/test_ladder_score.py` (new, 27): score value, ratio of means, T = 3/12 and grids 12/8 excluded, 2-point rule and its boundary, both comparisons, admission (missing identity, dropped/failed rows, other features, registration mismatch, consistent-but-smaller registration, variant/seed/dataset), missing vs failed runs, resume folders, several identity seeds, cross-root identity check and the `-n8000` suffix, CLI output, job-file lines (identity mirrors the training line, counts 11/13, data control 11, `scale-identity`). `tests/test_scale.py`, `tests/test_data8k.py` updated (identity accepted at a tier; job counts). Mutation check: 15/15 mutations caught.

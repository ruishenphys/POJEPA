# Task: finish stage P2 (system-level training side) on branch seg/P2-system-training

Budget: Opus, high effort, at most 40 turns, at most $5 for this run. Batch edits, then run only the listed test files.
The runner script records the cost in its ledger; do not edit it.

Working directory: the current directory (WorkDir). Clone https://github.com/ruishenphys/POJEPA into `./POJEPA` (or fetch if
present) and check out branch `seg/P2-system-training`, head `6680cb1` (code under `po-jepa-full/`). Python 3.12:
`D:/Claude工作台/Desktop/PO-JEPA一轮验证/env-py312-cpu/python.exe` (pip install pytest-xdist if missing); pass
`--basetemp ./tmp` to pytest. If the time or turn budget runs short, stop after the step in progress, commit and push what
passes, and list what is left. Python 3.12 only (Python 3.13 changes AST hashes in
SOURCE_MAP.json). Run tests with `OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider -n 4 <files>`.

## 0. Check the current head first
Run: `tests/test_p2_system_training.py tests/test_act_action_check.py tests/test_acts1_stage1_action_check.py
tests/test_v14_integ_law_spec4.py tests/test_lf_lifted_flow.py tests/test_ctx32_registered_context.py tests/test_ctx_scene_context.py`.
Fix real failures. Known before the last manifest refresh: `test_v14_window_protocol` expected starts (38, 50) but got
(32, 38, 44, 50, 56) — decide whether the test or `datasets.test_start_ticks` is wrong for spec=4 law systems (test windows
use the registered starts of `time_index.registered_starts`; validation uses two per trajectory); `test_lf_lifted_flow::
test_current_structure_and_reanchoring_break_the_identity` tolerance; `test_ctx_scene_context::test_action_gain_scales_the_transport_velocity[zero]`;
`test_subset_manifest_readers_check_id_space` asserts the old source text in encode_v7.py (now `spec.trajectory_ids()`): update the test.

## 1. Multi-scene generators: 1600 / 200 / 200 per scene (Jerry 2026-12-20, option C)
Merge `origin/seg/SPLIT-mixed-scenes` (adds `textbook.split_order`, `scene_ids`, blocks 200000.., 210000.., and
`configs/splits/multi_scene_ids.json` = {generator: {scene: {train, validation, test}}}; wait for the file if absent).
For v1.4 registered datasets of `unequal_collisions` and `oscillator_net` (`datasets.v14_registered` and system in
`textbook.MULTI_SCENE`): train / validation / test ids = sorted union over scenes of the table's lists. Implement by adding a
`DatasetSpec.eval_override` (validation ids, test ids) next to `train_override` (hash=False, eq=True), used by
`_custom_range`, `split_for`, `check_id`, `trajectory_ids`. Apply it at startup (end of datasets.py) to `_ACTIVE` and every
mixture component. `--scene-train-counts gen/scene=n` = first n of that scene's train list; a bare `gen=n` for a multi-scene
generator is an error. `--smoke-eval-count m` = first m per scene for validation and test. Replace the manifest-label path in
`resolve_train_ids` by the table (no features root needed any more). `encode_v7 --train-count n --eval-count m` must then
encode exactly these ids (it already follows `spec.trajectory_ids()`). Update tests in `tests/test_p2_system_training.py`
(use a small fake table via monkeypatch).

## 2. `run.py run --no-test-eval` (learning curve must not touch test)
Env `PO_JEPA_NO_TEST_EVAL=1`. Only for run/resume. Preflight `data.cache_identity` checks train,validation only;
`v7jobs.run_job` skips `evaluation.run_prepared_evaluation` and the job figures that need it, still writes checkpoints,
training report, COMPLETE.json; job.json records `no_test_eval: true`; `tools/plan_v7._job_env` restores it. Test it.

## 3. Reserve seeds 1706, 1707
Allowed for run/resume/evaluate/transfer (and action_check reading such jobs); calibrate stays 1703 only. Add to
`run.py --seed` choices, `runtime/cli.py`, `checks._apply_seed` allowed list. Test the gate.

## 4. Mutation check (10-15 mutations, related tests only)
Mutate: context_predict (row order, start frame index, context slice, control origin), datasets override split ranges,
eval_count slicing, apply_train_counts unused-key check, action_check aligned_identical, validation_queries per-dataset
count. Confirm each is caught by tests/test_p2_system_training.py; add tests where not. Revert all mutations.

## 5. Finish
`python tools/refresh_manifests.py` (Python 3.12; diff must touch only changed files), run the step-0 test list once more,
commit with an English message ending with the two attribution lines below, push `seg/P2-system-training`, and print the
head hash, the test summary and the mutation table.

    Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    Claude-Session: https://claude.ai/code/session_01Cpu8NPnDwacm2KGRp1DDHy

# PEXAM5: the physics exam on per-trajectory-parameter (prand) data (evaluation only)

2026-12-16 · Spec: project folder `unified-plan/physics-exam/2026-12-15_physics-exam-spec.md` §13 (decided by Jerry on 2026-12-16 11:41 UTC: each held-out tier is judged by itself under §12; the 1.5x ratio of §7 is descriptive only) · PRAND: `docs/segments/PRAND.md` · Branch `seg/PEXAM5-prand-exam`, on top of full-model 4d6b1e0 (PEXAM to PEXAM4 merged as PR #86/#89).

No change to training, data generation or the main evaluation. Datasets without `prand` are bitwise unchanged (the existing PEXAM, PEXAM2, PEXAM3, PEXAM4 tests still pass).

## 1. What changed

1. **Laws act on each trajectory's own parameters** (spec §13.1). `physics_exam.window_variant(system, v, tid)` = `variants.resolve` (returns `v` unchanged when prand is off); `physics_exam.trajectory_params(system, v)` refuses an unresolved prand variant. Law roll-outs always take the resolved variant; rendering still takes the dataset's own knobs.
2. **PRAND's new coefficients are wired into the exam's simulators** (they were class constants before, so on prand data the true law would not have reproduced the data):

| scene | law parameter -> data parameter | where |
|---|---|---|
| double_well | a1, a3, ky -> k_y, G -> drive (times the executed action), coupling | `simulate_double_well` |
| wave | speed, damping, load, G -> source speed SPEED*drive | `wave_values` |
| multi_particle | trap, repulsion, G -> drive | `physics_exam_classical._v7_field` |
| push | G -> SPEED*drive (`Push.speed`), stiff -> stiffness (`Push.stiffness`) | `_Push`, the additive-push branch |
| pendulum, bouncing_balls | G -> K*drive (`coeffs` / `gain`) | `_so_impl(name, law, params)`, bouncing balls' additive-push branch |
| cart_pole | gravity, pole_damping, G -> K*drive (`coeffs`) | `_so_impl` |
| landscape, spring_chain | already read their parameters (depth, drive; stiffness, damping, drive) | - |

   The law parameter tables (names, count, order) and the 16 random directions are unchanged (§13.1).
3. **Validation scripts take `--prand train|combo|extrap`** (§13.2):
   - `tools/physics_exam_dwad/` (double_well, wave): `pexam3_validate.py`, `pexam3_score.py`, `pexam4_tiers.py`, `pexam4_reach.py`; folder layout in `prand_paths.py`: each tier's test features, answers and reports live in `<work>/<scene>-prand-<mode>/`, the readers and the fitting library only in `-prand-train/`; combo and extrap refuse to fit readers or encode the library. Answers also store `prand`, `win_param_names`, `win_params` (each window's trajectory parameters), `win_stratum` (prand_meta stratum: combo:a+b / extrap:a) and `reader_sha256` (the weights each reader had when it read the answers). The double-well prand dataset string is `double_well~prand=<mode>:2000` (drive [1, 4] covers gain=4, PRAND.md §3).
   - `tools/physics_exam_classical/`: `pexam2_validate.py` (answers and dphys roll out on `window_variant`), `pexam2_score.py` (library freeze and reader choice read from the ID tier; V5 only on the ID tier) take `--prand` too; dataset strings in `physics_exam_classical.PRAND_SCENES` (`scene_string`). `pexam2_tiers.py` receives `--prand` through `pexam2_score`.
   - One device command `run_local.py --prand`: per scene, train (library, readers, V5, V8, answers, score, dphys, §12 tiers, exactly as without --prand) -> combo -> extrap (frozen library and readers; only their own test windows are encoded; V8 of the main and coarse readers, answers, score, dphys and §12 tiers are redone). van_der_pol is skipped. dphys checks itself: the true-law replay must equal the answers' truth to 1e-9, so a replay that did not resolve the trajectory's parameters fails on the spot.
4. **Generalization tiers** (§13.3): `physics_exam_tiers.tier_contrast` (e*_OOD / e*_ID and the difference, paired resampling over the same trajectory ids, descriptive only), `strata_consequence` (D per prand_meta stratum); `tools/physics_exam_dwad/pexam5_generalization.py` puts the three tiers' §12 admissions side by side and reports D per stratum.
5. **Simulator-level check** `tools/physics_exam_prand/pexam5_simcheck.py` (tables: `pexam5_simcheck_table.py`): 9 prand scenes x three tiers; the true law reproduces the data (states, frames) from the true start; whether §12's D reaches each tier; D per stratum.

## 2. Verification

- `tests/test_pexam5_prand.py` (65 tests): 9 scenes x three tiers, the true law reproduces states and frames bitwise; unresolved variants are refused; a single-parameter law with multiplier 0.97 equals the true law with that trajectory's parameter times 0.97 (every per-trajectory parameter, and it does change the result); the additive push is linear in drive; tier_contrast, strata_consequence; dataset strings and folder layout; the reader-choice and reader-fingerprint rules and the `run_local.py --prand` schedule (Codex PEXAM5, PEXAM5-fix1).
- Deliberate breaks `tools/physics_exam_prand/mutate_pexam5.py`: 13 (each scene's parameter wiring, the guard, resolve), 13/13 caught.
- Existing tests (PEXAM, PEXAM2, PEXAM3, PEXAM4, PRAND) still pass.

## 3. Codex PEXAM5 (2026-12-16, needs changes: 2 P1, no P0)

1. **[P1] Double well / wave re-chose the main reader from each tier's own V8** (`pexam3_score.py`): confirmed. Now `prand_paths.main_reader`: the ID tier (and fixed-parameter data) chooses clean / nz from its own V8 as before; combo and extrap must use the ID tier's `report3_<tag>.json` `V8[grid].main_reader`, and the weight sha256 recorded with that choice must equal the reader file on disk; a missing ID report, changed weights or answers without that reader's readings stop the score, with no fallback to the other reader. Only the chosen reader's V8 is redone on the tier (missing or failing V8 = cell not admitted). The classical scenes already took the ID tier's `reader_choice.json` (`run_local.held_out`).
2. **[P1] `run_local --tier full --prand` wrote no library freeze record, so combo stopped at once**: confirmed. The full tier's ID run (only with --prand) writes `library_frozen.json` (n=400, tier=full); `held_out` checks that the ID record's tier, lambda grid and library size agree with `reader_choice.json`; the reduced tier's `library()` ignores a tier=full record.
3. Codex's Windows run had 10 historical byte-hash failures in `tests/test_prand.py`: not from this segment (no related file changed; all 95 pass on Linux). Hard-coded trajectory hashes differ in the last bit across platform math libraries (error list 2026-12-05 SCN1).

## 4. Codex PEXAM5-fix1 (2026-12-16, needs changes: 2 P1, 1 P2, no P0)

1. **[P1] A stale held-out report could still enter the generalization summary after the ID choice changed**: confirmed. `prand_paths.reader_fingerprint(report3)` (per grid: main reader, weight sha256, whether the answers recorded their weights) is written into report4 (`readers`); `pexam4_tiers.py` on combo/extrap refuses a report3 whose fingerprint differs from the current ID report3; `pexam5_generalization.py` refuses a report4 whose fingerprint differs from its own report3 and requires the three tiers' fingerprints to be equal (`check_same_readers`); report5 records them.
2. **[P1] The sha256 check did not bind the answers to the weights they were read with**: confirmed. `pexam3_validate.py answers` now stores `reader_sha256` (sha256 of every reader's weight file as loaded). `pexam3_score.py` checks it against the weights on disk (`check_answers_weights`) and records `answers_weights_bound` in report3. Prand answers made before this change have no fingerprint: they are refused unless `--allow-unbound-answers` is passed, and the reports then say `answers_weights_bound: false`. Fixed-parameter answers without the fingerprint are scored as before.
3. **[P2] `run_local.py`'s reader choice was not bound to the test size** (reduced 30 and full 50 can both reach n=400): confirmed. `reader_choice.json` records `ntest`; a cached choice is reused only for the same ntest (an old file without ntest counts as matching, so running device folders are not refitted), and the cached branch also redoes the main reader's own V8 (skipped when a report of this ntest exists); `held_out` checks the ntest too.
4. The double-well DINOv2 ID tier was re-scored with the new scorer (`--allow-unbound-answers`, its answers predate the fingerprint): admissions and dimensions are identical; report4 gains `readers` and the `stable` / `point_defined` fields from the PEXAM4 fixes in full-model.

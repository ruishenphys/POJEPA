# V14-integ-law-spec4: the spec=4 (data spec v1.4) dataset path of the law-audit systems

Branch `seg/V14-integ-law-spec4`, base full-model 2491bb02 (PR #93: physics dataset line and the v1.4 segments). Stage 1 of
the v1.4 dataset integration. Stage 2 (double well, pendulum torque, bouncing balls under `schedule=v14`) is a later segment.

## Scope
Ten law-audit generators get a `spec=4` dataset string, e.g. `oscillator_net~horizon=64,prand=train,spec=4:2000`:
M1 `oscillator_net`, M3 `unequal_collisions`, the V14-new scenes `projectile`, `spring_oscillator`, `open_chain`, and the five
V14-split puck scenes (`tilt_single_puck`, `tilt_many_pucks`, `push_single_puck`, `push_all_pucks`, `push_one_puck_of_many`).
Legacy strings (spec 1 / 2) of M1-M3 are unchanged and still accepted; the eight new generators only have spec 4.

## What a spec=4 string means (physlaw/v14_dataset.py)
- model: M1 `OscillatorNet.v14()` (gamma 35 % zero else U[0, 0.1]), M3 `UnequalCollisions("v1.4")`, others as registered.
- actions: the v1.4 schedule row (`schedule.SYSTEMS_V14`, stream 1); M1 with reverse pairing (option B) and A0 starting at rest.
- protocol: horizon 64, context 32, registered starts 32..56 (`time_index.V14_PROTOCOL`, also for M1 / M3 under spec 4).
- acceptance: `learnability.AcceptRule` (sigma 1.21 px, k 3, 16 ticks after, cut segments counted only). A rejected
  trajectory is regenerated from `learnability.retry_entropy` (coefficients, initial values, appearance, actions), the
  protocol class of attempt 0 kept. Attempt 0 is bit-identical to the generation without acceptance. Pucks use
  `TextbookPucks.generate_accepted`, M3 `UnequalCollisions.accept`, M1 and V14-new `accept_generic` (same rule; production
  counterfactual through `LawModel.advance`; an M1 class-D drive is judged as one action; integrator refusals reject).
- record: the manifest's `controls.schedule` = `schedule.record` + version, spec, acceptance (attempt, rejected attempts and
  failing segments, cut-segment count, judged counts, rule) + textbook catalog fields + generator scene id.

## Other changes
- `core`: `V14_SPEC = 4`, `V14_SYSTEMS`, `spec_versions()`, `model(name, spec)`; the eight scenes join `IMPLEMENTED`.
- `datasets.SYSTEMS` positions 16-23 for the new scenes; their random-stream index stays `core.SYSTEM_INDEX` (33-40) via
  `simulation.seed_entropy` (M1-M3 positions equal their law index, so legacy streams are unchanged).
- `variants`: spec 4 requires horizon 64 and rejects `worlds` (self-chosen: worlds under acceptance retries is not defined).
- `systems`: eight `LawSystem` entries; spec 4 reads the accepted setup and schedule.
- M1 damping bins v1.4 {0, (0, 0.05], (0.05, 0.1]} (`contact_audit.GAMMA_EDGES`), combo corner "k lo x gamma hi" now
  gamma in [0.075, 0.1]; `summarize()` reports reject share per bin.
- `textbook`: catalog rows for the collision and vibration systems, held-out shapes flagged; `catalog_meta(generator, scene)`.
- `collisions.UnequalCollisions.accept` reports per-attempt params / segment magnitudes (for the selection-bias cells).
- `tools/encode_v7.py`: physlaw sources hashed into the generator SHA of spec-4 law strings. Train, validation and test
  are all encoded (65-frame caches; the spec-4 horizon 64 is the registered time protocol, not a long-horizon test set;
  CTX32's `datasets.registered_context` agrees once merged). A resumed encode refuses a trajectory whose recorded generator
  sources differ from the current ones in any file (not only physlaw). finalize requires one identical set of recorded
  generator SHAs across the dataset, every one equal to the current file and covering the base sources and the physlaw
  sources; and per trajectory (`_law_v14_check`): schedule version v14 and spec 4, the current rule, attempt an int in
  [0, max_attempts), rejected attempts exactly 0 .. attempt-1, non-negative counts, controls segments contiguous over
  [0, 64), and schedule phases / natural ends / tiers / truncation flags matching the controls segments. It does not
  re-run the acceptance (records only); it writes a `law_v14` report. `tools/v14_dataset_acceptance.py`: summary tool.

## Known gaps (not in this segment)
- `LawExamAdapter` is not spec-aware; legacy law strings do not hash physlaw sources (pre-existing); spec 3 (v1.3 law) was
  never a dataset string; finalize does not recompute attempts (it checks records only); the training-side reader of
  65-frame caches with a 32-tick context is CTX32 (not merged yet).

## Tests
`tests/test_v14_integ_law_spec4.py` (27 at 17b66b2, 33 after review fix 1). Updated for the larger registry: dset1, dset2, v7_systems, s21a, s24a, s24b,
source_list_closed, v14_new_scenes, v14_split_scenes. Deliberate breakage: `V14_INTEG_LAW_mutations.py` (14 mutations).

## Deliberate breakage (2026-12-18)
First run 12 / 14 caught. Survivors: I04 (A0 rest start dropped) and I05 (class-D drive judged per segment). Added
`test_a0_rest_start_only_where_the_row_says` and `test_class_d_drive_is_one_action` (no v1.4 law row draws class D today, so
the rule is pinned on a constructed schedule); both mutations re-applied alone then fail them: 14 / 14.

## Acceptance summary (ids 0-199, mode train, tools/v14_dataset_acceptance.py)
All ten systems: 200 / 200 accepted at attempt 0, 0 rejected generations of 2000, no integrator refusal, no cell alarm.
The weakest full-window M1 segment over ids 0-39 peaks at 25.4 px against the 3.63 px line.

The acceptance summary above is one sample (ids 0-199, train): every id passed at attempt 0, so it does not exercise the
retry branch; the retry branch is covered by the strict-rule and injected-refusal tests.

## Review fix 1 (Codex V14-integ-law, 2026-12-19: 1 P1, 4 P2, 1 P3; all confirmed and fixed)
- P1: encode_v7 refused train / validation for every spec-4 string (horizon 64 treated as a long-horizon test set). Spec-4
  law strings are now exempt from that guard; tested through the real CLI (shard 0/100 covers all three splits).
- P2-1: an M3 retry kept the appearance of attempt 0 (stream 14 not redrawn, by the library's own docstring). The setup now
  draws the appearance under the attempt's retry entropy; attempt 0 unchanged. The other systems already did.
- P2-2: M3 aborted on an integrator refusal. `UnequalCollisions.accept` now records it (failures [], message in "errors",
  counterfactual refusals prefixed "counterfactual: ") and regenerates; the dataset record carries the error. One exception
  policy for all three kinds: RuntimeError (integrator refusal) rejects, anything else propagates (`accept_generic` no
  longer swallows ValueError).
- P2-3: resume and finalize compared only the physlaw SHAs; both now compare the full recorded generator-source set.
- P2-4: finalize accepted attempt -1, a v13 / spec 1 record, etc.; `_law_v14_check` (above) now rejects them.
- P3: M3 allowed max_attempts + 1 generations; now max_attempts in all, as `AcceptRule` says.
- `DATASET.md` / this doc: "every stream redrawn" now holds for M3 too; finalize checks are stated exactly.
- Deliberate breakage of the fixes: `V14_INTEG_LAW_fix1_mutations.py` (13 mutations, fix-1 tests only).
  First run 11 / 13 caught. Survivors: F09 (finalize ignores stale non-physlaw SHAs: a single tampered manifest is caught
  by the "one SHA set" check first) and F13 (contiguity: a shortened end was caught by the truncation-flag check first).
  Added a whole-dataset stale systems.py case and a hole-between-segments case with consistent natural ends; both
  mutations then fail the test: 13 / 13.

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
- `tools/encode_v7.py`: physlaw sources hashed into the generator SHA of spec-4 law strings; finalize checks one generator
  SHA, the acceptance record and rule, and writes a `law_v14` report. `tools/v14_dataset_acceptance.py`: summary tool.

## Known gaps (not in this segment)
- `LawExamAdapter` is not spec-aware; legacy law strings do not hash physlaw sources (pre-existing); spec 3 (v1.3 law) was
  never a dataset string; finalize does not recompute attempts (it checks records only).

## Tests
`tests/test_v14_integ_law_spec4.py` (25). Updated for the larger registry: dset1, dset2, v7_systems, s21a, s24a, s24b,
source_list_closed, v14_new_scenes, v14_split_scenes. Deliberate breakage: `V14_INTEG_LAW_mutations.py` (14 mutations).

## Deliberate breakage (2026-12-18)
First run 12 / 14 caught. Survivors: I04 (A0 rest start dropped) and I05 (class-D drive judged per segment). Added
`test_a0_rest_start_only_where_the_row_says` and `test_class_d_drive_is_one_action` (no v1.4 law row draws class D today, so
the rule is pinned on a constructed schedule); both mutations re-applied alone then fail them: 14 / 14.

## Acceptance summary (ids 0-199, mode train, tools/v14_dataset_acceptance.py)
All ten systems: 200 / 200 accepted at attempt 0, 0 rejected generations of 2000, no integrator refusal, no cell alarm.
The weakest full-window M1 segment over ids 0-39 peaks at 25.4 px against the 3.63 px line.

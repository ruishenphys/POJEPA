# V14-integ-dyn-spec4: the schedule=v14 (data spec v1.4) dataset path of the double well, the pendulum and the bouncing balls

Branch `seg/V14-integ-dyn-spec4`, on top of `seg/V14-integ-law-spec4` (stage 1, 17b66b2; base full-model 2491bb02). Stage 2 of
the v1.4 dataset integration.

## Scope
Three main scenes get a `schedule=v14` dataset string (`variants.V14_SCHEDULE_SYSTEMS`), e.g.
`pendulum~horizon=64,prand=train,schedule=v14,tubelet=pair:2000`. Strings without `schedule` and with `schedule=v13` are
unchanged. The law-audit systems keep their `spec=4` strings from stage 1 (`schedule=v14` is refused on them).

## What a schedule=v14 string means (src/po_jepa/v14_scenes.py)
- model: double well `systems.DoubleWell` (unchanged physics); pendulum `second_order.PendulumTorque` (one-dimensional torque,
  u_y = 0); bouncing balls `second_order.BouncingBalls.v14()`. `second_order.impl(name, schedule)` selects the class and
  `systems.SecondOrderSystem` uses it for frames, hidden state and drawing.
- coefficients: per trajectory from `variants.PRAND_V14` (same keys and order as PRAND): double well = the v1.3 decision-1 A
  table (drive [3, 12], extrapolation [2.1, 3]); pendulum g/l [0.5, 1.3] (ext (1.3, 1.6]), damping [0, 0.2] (ext (0.2, 0.27]),
  drive [0.2, 0.6] (ext (0.6, 0.78]); bouncing balls restitution [0.6, 0.95] (ext [0.5, 0.6)), drag and drive from
  `schedule.V14_PHYSICS` ([0, 0.15], ext (0.15, 0.2]; [1, 2.5], ext (2.5, 3.2]). Extrapolation ranges self-chosen: same side
  and relative width as the 2026-12-16 PRAND table. `prand` is required.
- actions: `schedule.generate(name, stream 1, 64, version="v14")` (the v1.4 rows; pendulum `dims=1`).
- acceptance: `learnability.AcceptRule` (sigma 1.21 px, 3 sigma, 16 ticks after; cut segments counted only). Each non-zero
  segment is zeroed and the production integrator continues from the true state at its start (`DoubleWell.integrate`, split
  out of `System.variant_trajectory` without changing its operations; `SecondOrder.advance`); peak of the largest per-body
  readout difference (double well spot centre, pendulum bob, every ball; px). A failing full-window segment rejects the whole
  trajectory; it is regenerated from `learnability.retry_entropy` on stream 16 (coefficients, `variants._prand_rng`), stream 0
  (initial values: `second_order.initial_rng`, `v14_scenes.dw_initial`) and stream 1 (actions); the protocol class and the
  PRAND stratum (combo pair / extrapolated coefficient) of attempt 0 are kept (self-chosen for the stratum). Attempt 0 is
  bit-identical to generation without acceptance. Bouncing-ball failures pushing ball 0 into a wall it touches are labelled
  "wall" (tools/v14_collide_accept.bb_wall) and still reject. Integrator refusals reject and are counted.
- dataset wiring: `variants.trajectory_params` returns the accepted coefficients plus `accept_attempt` (which picks the initial
  stream); `variants.prand_draw / prand_meta` return the accepted draw; `systems._commanded_ticks` returns the accepted schedule
  as `LongControls` with `v14_scenes.record` (schedule record, acceptance record, coefficients, PRAND mode and stratum).
- knobs (self-chosen): only horizon 64, prand, schedule, tubelet, encoder and the observation knobs; execution knobs, action
  knobs, dataset-level params (bouncing balls n = 3) and time / space resampling are refused (`variants._validate_v14`).
- `variants.PARAMS["pendulum"]` allowed range widened to g/l >= 0.5 and drive >= 0.2 (defaults unchanged).
- `tools/encode_v7.py`: `MAIN_V14_SOURCES` (schedule.py, learnability.py, v14_scenes.py) join the generator SHA under
  schedule=v14; skip and finalize guards as for spec=4; finalize checks `v14_scenes.rule_record(system)` and writes `main_v14`.
- `tools/v14_scenes_acceptance.py`: per (system, mode) summary, selection-bias cells, per-tick step over the 48 px read cap.
  Result 2026-12-19, ids 0-1999 x 3 modes: 18000 trajectories, 18002 generations, 2 rejected (bouncing balls extrap, "wall"),
  no alarm. Trajectories with a tick over 48 px (train/combo/extrap): double well 347/338/277, pendulum 621/1052/706,
  bouncing balls 0/1/7.

## Known gaps (not in this segment)
- `po_jepa.timing`, `physics_exam_classical`, `context_events` still take `second_order.SYSTEMS[name]` (time / space resampling
  is refused on v14 strings, so the dataset path never reaches them; the exam code is not v14-aware).
- Four-systems preregistration §1.2 asks O2 / C4 to use new seeds: the subset needs an id block disjoint from the Stage 1
  pendulum and pinball datasets (registry decision).
- Pendulum DG6: many trajectories have a tick above 48 px (see the acceptance summary); pending PI (handoff V14-pend-torque).

## Tests
`tests/test_v14_integ_dyn_spec4.py` (28 after review fix 2). `tests/test_source_list_closed.py`: v14_scenes.py and learnability.py exempted as data
generation. Deliberate breakage: `V14_INTEG_DYN_mutations.py` (15 mutations): first run 14 / 15 with D11 (planar pendulum in
`second_order.impl`) stopped by the import-time check of v14_scenes (collection error, not a test failure); D11 replaced by
the same fault one level up (`SecondOrderSystem._impl_of`), caught by `test_dataset_path_uses_the_accepted_generation`: 15 / 15.

## Rebase on stage-1 fix 1 (5f85099, 2026-12-19)
- Rebased on the stage-1 review fixes. encode_v7: the stage-1 record check `_law_v14_check` is generalised to `_v14_check`
  (law strings: version v14 + spec 4; main strings: version v14 + knob "schedule=v14"; rule from `_v14_rule`); resume and
  finalize compare the full recorded generator-source set for both.
- Stage-1 P1 applied to schedule=v14 too (horizon 64 refused train / validation); the guard now exempts `_main_v14` as well.
  New test `test_encode_cli_main_v14_all_splits_and_record_checks` (real CLI, double well, shard 0/100, five tampered records).

## Review fix 1 (Codex V14-integ-dyn, 2026-12-19: 3 P2, all confirmed and fixed; no dynamics or wiring finding)
- P2-1 (stage-1 P2-3 remainder): finalize required only the v1.4 and base sources, so a dataset whose every manifest lacked a
  configuration source (tubelet_probe.py for tubelet=pair, encoder sources) passed. `_generator_source_names(spec, variants)`
  is now the one list used by encode, resume and finalize; finalize requires every key of it with the current SHA.
- P2-2 (stage-1 P2-4 remainder): non-negative but contradictory counts passed. `_v14_check` recounts the judged segments from
  the controls (non-zero segments; class D: one full window for law strings as `v14_dataset.actions_of`, none for main
  strings as `learnability.segments_of`; full iff end + after <= 64) and requires `cut_fail <= n_cut`.
- P2-3: the main-scene `coefficients` and `prand` fields were not checked. finalize now requires mode = the string's prand and
  replays the stream-16 draw for the recorded attempt (and, for attempt >= 1, the recorded stratum): coefficients and prand
  meta must be bit-identical (no acceptance simulation is rerun).
- Section 4 of the report: `test_integrate_split_matches_values_before_the_split` compares with values computed by the
  pre-split code at 17b66b2 (independent reference, rtol 1e-12).
- Note on the stage-1 mutation script `V14_INTEG_LAW_fix1_mutations.py`: its 13/13 was run at 5f85099; anchor F01 no longer
  matches at this head (the guard line now also exempts schedule=v14), so replay it at 5f85099.
- No deliberate breakage for these fixes (project rule: fixes of review findings are not mutation-tested); negative tests:
  five more tampered records in `test_encode_cli_main_v14_all_splits_and_record_checks`, the whole-set missing tubelet_probe.py
  case in `test_encode_records_acceptance_and_finalize_guards` (now tubelet=pair).

## Review fix 2 (Codex V14-integ-dyn-fix1, 2026-12-19: 1 P2; the three fix-1 findings confirmed closed)
- P2: the coefficient replay trusted the recorded stratum, so a retried combo / extrap record with another stratum (or -1)
  and coefficients filled in for it passed. `_main_v14_prand_check` now replays attempt 0 to get the original stratum,
  requires the recorded stratum to be that integer, and replays the recorded attempt with it (as `v14_scenes.accept`).
  Test `test_finalize_prand_replay_pins_the_attempt_0_stratum` (combo and extrap: correct retry passes, every other legal
  stratum and -1 refused).

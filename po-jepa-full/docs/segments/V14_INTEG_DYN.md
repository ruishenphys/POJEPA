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
`tests/test_v14_integ_dyn_spec4.py` (22). `tests/test_source_list_closed.py`: v14_scenes.py and learnability.py exempted as data
generation. Deliberate breakage: `V14_INTEG_DYN_mutations.py` (15 mutations): first run 14 / 15 with D11 (planar pendulum in
`second_order.impl`) stopped by the import-time check of v14_scenes (collection error, not a test failure); D11 replaced by
the same fault one level up (`SecondOrderSystem._impl_of`), caught by `test_dataset_path_uses_the_accepted_generation`: 15 / 15.

## Rebase on stage-1 fix 1 (5f85099, 2026-12-19)
- Rebased on the stage-1 review fixes. encode_v7: the stage-1 record check `_law_v14_check` is generalised to `_v14_check`
  (law strings: version v14 + spec 4; main strings: version v14 + knob "schedule=v14"; rule from `_v14_rule`); resume and
  finalize compare the full recorded generator-source set for both.
- Stage-1 P1 applied to schedule=v14 too (horizon 64 refused train / validation); the guard now exempts `_main_v14` as well.
  New test `test_encode_cli_main_v14_all_splits_and_record_checks` (real CLI, double well, shard 0/100, five tampered records).

# DSET2 (P2, first segment): M3 unequal-mass collisions (with M3b), two scene ids, certification-only id block

Basis: `unified-plan/physics-dataset/2026-12-16_physics-learning-dataset-spec.md` in the project folder (current version v1.2; §3.1, §3.2, §3.8, §4.1 M3 card, §16), `2026-12-16_stage1-subset-and-zero-defect-checklist.md` and the scope-freeze table for DSET2 (project folder).
Built on DSET1 (PR #83). Off by default: only a dataset string that names `unequal_collisions` reaches the new code; the frames and states of the 13 earlier systems and of M1, M2 are bit-identical (the 58 SHAs of `tests/data/dset1_golden.json` hold).
Level: implementation complete, CPU-verified (cloud container). No target device, no formal data, no model result yet. Terms: physics framework (classical mechanics) › system (unequal-mass collisions) › scene (two discs, three discs, two discs with friction and spin, wall return, held-out 4–5 discs).

**Current state (2026-12-16, evening).** M3 has been redone for spec v1.2 (trajectories of 64 ticks, registered context of 32 ticks) and the 7 findings of the first Codex review are fixed. The current protocol, the aiming and the numbers are in **§9–§11**. The aiming details in §2 items 1 and 7 and the numbers in §4–§6 belong to the K = 8, 32-tick period (commit 243b572); they are kept as history and are no longer the current conclusions. The numbers in §10 come from a **provisional** scan of 400 ids; the formal 1600-id scan waits for the decision on the action schedule (§11).

## 1. What was added

| Where | What |
|---|---|
| `src/po_jepa/physlaw/collisions.py` (new) | System M3 `unequal_collisions` (index 15, pair encoding). Discs fly freely on a tilted table (action = tilt, the same acceleration g₀u for every disc, g₀ = 0.7), collide by instantaneous impulses, walls are elastic. **Exact event-driven**: disc–disc contact times and wall times are closed-form roots, the production path has no step size. Training scenes `two_disc`, `three_disc`, `spin_friction` (M3b: tangential Coulomb friction + spin, I = ½mr², an orientation mark on the disc), `wall_return` (§2 item 7); held-out scene `many_disc` (4–5 discs, `shape=many_disc`). Truth: work, dissipation, momentum, angular momentum (orbital + spin), event table, applicability masks; violation operators V1–V4; an independently written reference integrator (fixed step + bisection + a separately written impulse formula) used by I0 only |
| `physlaw/core.py` | `CERTIFICATION_IDS = range(2000, 4000)`: certification-only id block, `split_of` returns `certification`, `assert_certification_ids`; a dataset holds ids 0–1999 only (the count is fixed at 2000) and the training manifest rejects ids ≥ 1600. `LawModel.scene_ids_of / scene_ids`: two more fields in the meta and the truth of every trajectory, `generator_scene_id` and `identifiable_mechanism_id`; certification records get an optional `generator_scene_id`. `spec_version(system)`, `horizon(system)` (§10) |
| `physlaw/mechanics.py` | M1: scene = topology (`oscillator_net/dumbbell`, …); M2: scene = force class (`forced_bodies/push0|uniform|gravity`); with one body the class cannot be told from frames and actions, so `identifiable_mechanism_id = forced_bodies/single_body` |
| `physlaw/time_index.py` | `registered_starts(id, system)`: the two registered starts of an id; per-system protocol table `PROTOCOLS` (§10) |
| `tools/physlaw_scan.py` | `--by-scene` (one set of I0–I7 and certification records per scene), `--ids certification` (the block from 2000); context filter for event parameters `context_ok`; I0 of M3 (closed forms, reference integrator, conservation per collision); the I1a reading of M3 and the Cramér–Rao bound with unknown initial state; I2 for the registered windows and for all starts; `param_use`, the "identified, then used" measure (§5) |
| `datasets.py`, `systems.py`, `variants.py` | registration of `unequal_collisions` (hidden state of 30 numbers: 5 disc slots × position, velocity, angle, spin; empty slots are NaN); the dataset string of a system with its own protocol must carry `spec=` |
| `reference/physlaw/unequal_collisions_*` | scan report (system level + by scene) and certification records. The files now hold the provisional 400-id scan of spec v1.2 (§10); the 1600-id K = 8 version is in commit 243b572 |

## 2. Where it departs from the spec card (scope freeze; reasons and numbers in the scope-freeze table)

1. **Contact time aimed at the registered windows.** The card says t_c ~ U[1, 10] and "I2 holds by construction". Measured, that holds for starts 8 and 12 only: the share of contexts with a collision at the five starts is 0.77 / 0.63 / 0.23 / 0.01 / 0.02, and 7 % of prediction windows contain one. (K = 8 period: the first collision of every id fell in the intersection of the context of the later registered start and the prediction window of the earlier one, with at least 3 frames on each side. Superseded by §10.)
2. **Opposed aiming, initial speeds 3–7** (card: any direction, 2–6). The restitution coefficient is visible only when the normal speed of the collision is large.
3. **Restitution e ∈ [0.2, 1]** (loss 1 − e ~ U[0, 0.8], exactly 0 in 30 %; extrapolation e ∈ [0.1, 0.2]). The card has [0.6, 1] / [0.5, 0.6]; at that width the Cramér–Rao bound under 2.3 px of noise gives R² 0.1–0.2 only.
4. **Tangential friction μ_t ~ U[0, 0.25]** (0 in 35 %, extrapolation [0.25, 0.35]), initial spin U[−0.3, 0.3] rad/tick; active in `spin_friction` only.
5. **Only mass ratios are identifiable** (a collision depends on ratios, the tilt does not depend on mass): the coordinates are ln(m_j/m_0); extrapolation is |ln ratio| ∈ [ln 16, ln 32].
6. **Inelastic collapse.** With e < 1 a disc squeezed between a wall and another disc (or between two discs) collides infinitely often in finite time. Standard event-driven practice (TC model + rest speed): a second disc–disc collision of the same disc within 0.01 tick, or a collision with an approach speed below 0.05 px/tick, is treated as elastic. Such contacts are flagged in the event table, do not count as events and enter no reading; momentum, angular momentum and the energy budget close as usual.
7. **Scene `wall_return`** (not on the card; chosen by Jerry on a decision card, 2026-12-16 15:13 UTC). Two discs; the struck disc sits between the striker and a wall, bounces off the wall and the same pair collides again. Training ids draw each training scene with probability 1/4. Values: line of centres within ±15° of the wall normal; impact parameter shrunk to 1/3 of the other scenes (near head-on); initial speed of the struck disc ≤ 1.5 px/tick; gap of the struck disc to the wall = W·(lead + U[2, 5]) / 2 (W the approach speed, lead the time from the first collision to the earlier registered start a): with equal masses the second collision falls 2–5 ticks after a whatever e is; with other mass ratios it comes earlier, later or not at all, which is what the scene examines. The return time is nominal (exact in the collinear reference case only). The context filter for event parameters accepts only the aimed collision in this scene: whether the second one happens depends on the mass ratio, and filtering on it would select on the parameter.

## 3. The I1a reading (declared before the results; Jerry allowed per-system readings, 2026-12-16 11:50)

The coefficients of M3 are visible through collisions only ("event parameters" of spec §3.2 I2), so I1a / I1b are computed on **contexts with a non-degenerate disc–disc collision** (event-conditional subset; the share over all windows is reported beside it in I2). ln(m_j/m_0) also needs a collision in the context that connects disc 0 and disc j.
Reading `collision_fit`: after removing the known tilt displacement of each disc, a least-squares fit of "two straight segments, break searched on a grid" gives the velocities before and after the collision and the break time; features such as the normal / tangential velocity changes along the line of centres go to the GBT / MLP of the spec (5 folds by family). Spec v1.2 declares a different reading for the long context, the simulator fit over the whole registered context (§10).

## 4. Measured, K = 8 period (history; commit 243b572, 1600 training ids, four scenes, 300 combination and 300 extrapolation ids, provisional f = 2.3 px)

**This section to §6 is the record of the K = 8 period.** All numbers are from `reference/physlaw/unequal_collisions_scan.{json,md}` of commit 243b572 (380–425 ids per scene).

- **I0 passed** (system level and each scene): closed forms (head-on, oblique with friction, tilted flight, walls) max error 2.8e-13 px (line 1e-6); against the reference integrator (256 sub-steps) 1.9e-9 px; events 129/129 detected, time difference 2.6e-10 tick; budget residual 2.5e-15; momentum, angular momentum, energy bookkeeping per collision ≤ 1.3e-15 (line 1e-8); KS + DKW upper bounds for radius, impact parameter, contact time 0.0070 / 0.0081 / 0.0072 (line 0.01).
- **I3, I4, I6, I7 passed**: I4 median 7.7 px (line 6.9), 8 % below f; I7 per-tick displacement p95 10.7 px, 3.5 % of ticks above 16 px in the worst corner (line 20 %); I6 passed for all four coordinates.
- **I2 failed (the 70 % line)**: 50 % of registered contexts and 47 % of registered prediction windows contained a collision; over all five starts 39 % / 39 %. The aimed collision fell in one of the two registered contexts only, so 70 % was out of reach in that design. The line was not relaxed. The spread of the collision rate over coefficient quintiles: 0 for registered windows (by construction), ≤ 2.8 pp over all starts (line 10).
  - A first four-scene scan showed 13 pp for M3b and `wall_return`. The cause was the statistic: e is exactly 1 in 30 %, ties were split at random per window, and the two windows of one trajectory landed in different quintiles. Ties are now split per trajectory; a test was added. Neither the line nor the data changed.
- **I1a-obs (K = 8 context, `collision_fit`)**:

| coordinate | term | I1a-full | I1a-obs R² (95 % CI) | I1b ends median / < f | verdict |
|---|---|---|---|---|---|
| ln(m₁/m₀) | inertia | 0.93 | **0.72** (0.69–0.74) | 10.9 px / 3 % | pass; two-disc 0.81, three-disc 0.70, M3b 0.81 pass, **wall_return 0.53 fails**; extrapolation 0.69 |
| ln(m₂/m₀) (three discs) | inertia | 0.67 | 0.26 (0.14–0.37) | 2.8 / 43 % | fail |
| e | restitution | 0.84 | 0.35 (0.30–0.38) | 5.8 / 13 % (line 5.06, pass) | I1a fails |
| μ_t (M3b) | tangential friction | 0.66 | −0.03 (−0.12–0.06) | 0.9 / 70 % | fail |

- **Under K = 8 only one distinct physical term (inertia) was identifiable; spec §3.1 asks for 2: not met.** Every certification record stayed below level 4 (I1a-vis and I8 belong to P7).
- **Information bound (Cramér–Rao with unknown initial state, best-case R²; lowest to highest scene)**:

| reading | ln(m₁/m₀) | e | μ_t |
|---|---|---|---|
| K = 8, f = 2.3 | 0.81–0.92 | 0.53–0.73 | 0.65 |
| K = 16, f = 2.3 | 0.93–0.98 | 0.79–0.90 | 0.86 |
| K = 8, f = 1.0 | 0.95–0.98 | 0.83–0.92 | 0.88 |

  These bounds were computed with a pseudo-inverse that gave zero variance to null directions (Codex finding, §9); the μ_t column is optimistic.
  Even where μ_t can be read, its I1b is 0.9 px (the Coulomb impulse is capped by μ_t·J_n, a small correction to the paths), so μ_t structurally fails I1b in this design: M3b stays as the combined "collision + friction + spin" scene and as the test scene for L10, L12; μ_t is still randomised and is not claimed identifiable.

## 5. "Identified, then used": what the wall-return scene adds (`param_use`; K = 8 period)

In the other three scenes a pair collides once: after a context with the collision the motion is free flight that does not depend on mass. `param_use`: on registered windows whose context holds the collision, start from the true state at t0, switch one coefficient between the ends of its range, roll both forward 8 ticks and compare the positions.

| scene | mass ratio: windows where the prediction differs / by ≥ 5.06 px / median where it differs | e: same |
|---|---|---|
| two discs | 7 % / 6 % / 30.6 px | 5 % / 2 % / 3.0 |
| three discs | 13 % / 10 % / 10.0 | 24 % / 12 % / 4.7 |
| M3b | 5 % / 5 % / 23.3 | 4 % / 3 % / 9.4 |
| **wall return** | **39 % / 31 % / 12.0** | **45 % / 28 % / 6.5** |

The v1.2 values of this measure are in the per-scene blocks of the scan report.

## 6. Assessment of the "read the whole 32-tick trajectory" reading (draft level, K = 8 period, scripts outside the repository)

Jerry set the coefficient reading of M1, M2 to "read the whole 32-tick trajectory" (2026-12-16 15:40 UTC); the coordinator asked for the same assessment of M3. Method (scripts and results in the project folder, `scratch-dset2/`): the 34 frames t = −1…32 of the observable state with 2.3 px of noise per coordinate; unknowns are all present coefficient coordinates and the state at t = −1; Gaussian priors of the training distribution on the coefficients. Training ids 0–1599.

| coordinate | bound (Bayesian Cramér–Rao) | measured R² of the simulator fit (95 % CI) | by scene (two / three / M3b / wall return) |
|---|---|---|---|
| ln(m₁/m₀) | 0.99 | 0.86 (0.82–0.89) pass | 0.97 / 0.90 / 0.96 / 0.56 (0.40–0.69, straddles the line) |
| e | 0.97 | **0.86 (0.83–0.89) pass** (0.35 under K = 8) | 0.94 / 0.81 / 0.89 / 0.79, all pass |
| ln(m₂/m₀) (three discs) | 0.71; 0.97 on the 73 % of trajectories where the third disc is hit | 0.44; 0.65 (0.49–0.78) where it is hit, boundary | — |
| μ_t (M3b) | 0.70 | 0.54 (0.47–0.60) fail | — |

- The event-driven cost has many local minima: 12 % of fits have a clearly large residual (χ²/dof > 1.5, detectable without the truth), concentrated in wall return (20 %) and three discs (20 %). The 0.56 of the wall-return mass ratio is the optimiser missing the optimum (the cost at the truth is lower; bound 0.98), not missing information.
- Same limit as for M1, M2: this shows that the coefficients are in the data, not that a model uses them in its predictions.

## 7. Tests

`tests/test_dset2_collisions.py` (28 tests): registration and dataset strings (M3 needs `horizon=64…spec=2`; 32 raises), frames / hidden-state layout / bit-identical continuation, certification id block and split assertions, scene ids of three systems, random streams (the configuration at contact uses stream 0 only and no coefficient; the actions serve only to integrate back from the contact), exactness of the single-disc back integration, coefficient draws, registered windows and aiming (the first disc–disc contact is the aimed pair within 1e-6 tick whatever the coefficients; the forward check returns None when another pair touches first), head-on closed form, oblique collision with friction, tilt and walls, wall re-contact under tilt, no wall penetration in continuous time over whole trajectories, budgets and reference integrator, events and applicability masks, wall-return geometry and "the second collision is an outcome, not a filter", rendering, the four violation operators, null directions marked unidentifiable in the information bound, the scanner's event filter / I2 / rollout start / revealed split / tie-break, break fit, inelastic collapse, the stored scan regenerates the stored certification records.
Deliberate breakages, three batches, all caught: 19 in the K = 8 period (normal impulse, energy loss, Coulomb cap, spin sign, moment of inertia, tilt gain, walls, violation start tick, wrong random stream for the geometry, friction active in other scenes, combination corner not excluded, TC rule removed, degenerate collisions counted as events, I2 ignoring the 70 % line, 3 in the wall-return scene, 1 in the I2 tie-break); 9 for the Codex findings (§9); 18 for the v1.2 rework (sign and tick order of the back integration, actions shifted by one tick, out-of-bounds check after contact, forward check ignoring which pair touched, rotation of registered starts, aiming window, frames kept around a qualified collision, rollout-start rule, revealed split, spec version in the dataset string, …). One of the 18 was missed at first (the forward check still returning a time difference when another pair touched first); an assertion was added and it is caught now.
M1, M2: the affected tests of `tests/test_dset1_physlaw.py` take `horizon` and `spec` per system; the behaviour of M1, M2 and the golden SHAs are unchanged. Related test files (`tests/test_dset2_collisions.py`, `tests/test_dset1_physlaw.py`): 93 passed, 1 skipped. The full regression is run once by the integration thread before the merge.

## 8. Not done

M4–M6 (rest of P2), I5 dose, I1a-vis / I8 (P7), formal data. The I1a reading declared by v1.2 (simulator fit over the whole registered context, `physlaw.fit_readout`) is not in the repository yet; the `problem` of M3 will be attached when it lands, and the present I1a-obs is an interim reading (§10). The formal 1600-id scan, the formal certification run on the certification id block (`--ids certification`) and the final scope-freeze table wait for the decision on the action schedule (§11). The per-window event marks (collision in the context / in the prediction / revealed or not) exist in the scanner only, not yet as a truth field. The time index inside `LawExamAdapter` still uses the default K = 8 (per-system K there is left to the shared-code thread). The fixed code has not been through a second Codex review.

## 9. First Codex review (tag DSET2, on 243b572): all 7 findings were correct, fixed in f5214b3

| level | finding | fix | effect on earlier numbers |
|---|---|---|---|
| P1 | the root of a wall re-contact under tilt was dropped (`_wall_time` returned "no root" at c ≤ 0), so a disc could pass through a wall. An independent replay of 2400 trajectories by another thread found the same place | at c ≤ 0, v > 0, a < 0 the root −2v/a is returned; a disc at rest pressed on a wall, or beyond a wall by more than 1e-9 px at the start of a tick, raises | rerun on the initial values of 243b572: 0 of 1600 training, 0 of 300 combination, 1 of 300 extrapolation trajectories changed (max 0.03 px) |
| P1 | the information bound used a pseudo-inverse: null directions got zero variance and looked perfectly identifiable | `crb_sd` marks null directions unidentifiable (infinite) and reports their share; `shrink_r2` follows | the best-case R² of μ_t in the K = 8 table was too high |
| P1 | with worlds, the coefficient vector of a world depended on the scene of the id | the vector depends on the world only; inactive corners are recorded separately | default dataset strings carry no worlds: none |
| P2 | the "return time" of the wall-return scene is exact in the collinear reference case only, yet was recorded as exact | renamed `nominal_return_time`, documented, test added | none |
| P2 | `--ids certification` did not reach the per-trajectory checks of I0 | it does, and the ids used are recorded | reported numbers used training ids: none |
| P3 | `assert_certification_ids` accepted non-integers | integers only | none |
| P3 | the break-fit test was too loose | on-grid and off-grid breaks asserted separately | none |

Each fix has its deliberate breakages (9 in total), all caught. The K = 8 reference tables were not regenerated in the repository because the protocol then changed to v1.2; a partial rescan (pooled I0–I7, I6 passing) is in the project folder, `scratch-dset2/fix1_k8_scan/`.

## 10. Rework for spec v1.2 (lengths set by Jerry 2026-12-16 16:21 UTC, aiming by Jerry 17:03 UTC)

**Protocol** (M3 only; M1, M2 stay on v1.0 with K = 8 and 32 ticks and are moved by another thread): 64 ticks, registered context K = 32, scan starts {32, 38, 44, 50, 56}, two registered per id by rotation with id mod 5: (32, 44), (38, 50), (44, 56), (32, 50), (38, 56). Predictions T ∈ {1, 2, 4, 8} at every start, T = 16 for t₀ ≤ 48 only, T = 32 for t₀ = 32 only; matched rollouts stay at 8 ticks. Violations start at t_v ∈ [36, 56]. `time_index.PROTOCOLS` is this segment's temporary registry (`context_length`, `scan_starts`, `registered_starts(id, system)`, `core.horizon(system)`, `core.spec_version(system)`), to be replaced when the shared code unifies it. The dataset string carries the version: `unequal_collisions~horizon=64,prand=train,spec=2,tubelet=pair:2000`; an M3 string with `horizon=32` or without `spec=2` raises, so old and new data cannot be mixed.

**Aiming: the initial value is integrated back under the trajectory's own actions** (chosen by Jerry on a decision card, 17:03 UTC). Reason: over 64 ticks the tilt carries the discs away; aiming along straight, action-free paths left 69 % of registered contexts with a collision and 17 % with the aimed one. Now:
1. The configuration at the contact time t_c (positions, velocities, impact parameter, contact point) is drawn from random stream 0 only; it uses no coefficient and no action.
2. Each disc is integrated back exactly from t_c to t = −1 under the commanded actions of the id (stream 1) and the walls (one disc, constant acceleration, elastic walls, closed form).
3. A forward run of the production tick from t = −1 (unit masses, e = 1; no coefficient acts before the first contact) checks that the first disc–disc contact is the aimed pair with |Δt| ≤ 1e-6; otherwise the layout is redrawn. The redraw is the one place where the actions influence which stream-0 layout is kept (86 % of ids keep the first one).
Aiming window: the first contact lies in the intersection of the two registered contexts with 3 frames on each side, t_c ∈ (13, 30), (19, 36), (25, 42), (19, 30), (25, 36) by id mod 5. In the wall-return and three-disc scenes t_c is also within 7 ticks before the earlier start a, so that the second collision falls in the prediction window of a. The third disc of `three_disc` aims at where the struck disc would go with equal masses and e = 1, so whether and when it hits depends on the coefficients.

**Event rule of I2**: a registered context "contains a qualified collision" when the collision lies inside the context with at least 3 raw frames before and after it. The 70 % line is now within reach.

**Window rule of I1b** (event parameters): the 8-tick matched rollout starts at clip(floor(t_e) − 1 − id mod 5, t₀ − K − 1, t₀ − 8), so the collision falls 1–5 ticks after the start, the same placement a collision had inside the prediction window under v1.0. **For the record**: the first rule written was "collision centred, at least 3 frames on each side"; under it the median of e was 3.8 px (n ≈ 46), and the rule was changed after that number had been seen. The reason for the change: the old rule put the collision in the second half of the window with 2–5 ticks left after it, which is not what "roll 8 ticks forward from a start" measures. The spec thread has ruled on this (17:48 UTC): the new rule is the registered rule from now on and is not to change again; because the rule changed after a result was seen, the I1b of e is recorded as **boundary**, not as passed, until the formal scan reports it with a confidence interval and under uniform placement of the collision in the window. The result is also reported by the distance of the collision from the start (`by_event_offset`).

**Measured** (provisional scan of 400 training ids, 120 combination and 120 extrapolation ids; `reference/physlaw/unequal_collisions_scan.{json,md}`):

- **I0 passes**: closed forms max error 2.8e-13 px; against the reference integrator 2.6e-8 px (line 1e-6); events 260/260, time difference 4.4e-9 tick; budget 1.0e-14; momentum, angular momentum, energy bookkeeping per collision ≤ 4.5e-15; KS + DKW upper bounds for radius, impact parameter, contact time 0.0070 / 0.0081 / 0.0072 (line 0.01). 86 % of ids pass with the first layout drawn, mean 1.27, max 25.
- **I2 passes**: 100 % of registered contexts contain a qualified collision, spread over coefficient quintiles 0. All five starts: 84 %, largest spread 8.1 pp (line 10).
- **I3, I7 pass; I4 passes narrowly**: I4 median 7.1 px (line 6.9), 7 % below f, 7.1–7.4 px by scene; I7 per-tick displacement p95 10.5 px (line 16), 3.8 % of ticks above 16 px in the worst corner (line 20 %).
- **I6**: ln(m₁/m₀) and e pass; ln(m₂/m₀) and μ_t have 95 and 99 trajectories, below the minimum of 200, and are "pending", so the gate as a whole shows as not passed. This is sample size, not leakage: the R² of all four probes is negative. At 1600 ids these two coordinates have about 400 each.
- **I1a-CR (design check; K = 32, f = 2.3; best-case R² of the Cramér–Rao bound with unknown initial state)**:

| coordinate | pooled | two / three / M3b / wall return | tier |
|---|---|---|---|
| ln(m₁/m₀) | 0.98 | 0.98 / 0.98 / 0.99 / 0.96 | generate |
| e | 0.91 | 0.92 / 0.90 / 0.95 / 0.86 | generate |
| ln(m₂/m₀) (the 55 registered three-disc contexts that connect discs 0 and 2) | 0.98 | — | generate |
| μ_t (M3b) | 0.68; unidentifiable in 26 % of contexts | — | measure first |

- **I1a-obs exists as an interim reading only, and under it §3.1 is not met**: the reading declared by v1.2 is the simulator fit over the whole registered context, and the estimator is not in the repository yet. What is reported is `collision_fit` on the 8 ticks around the first collision of the context: ln(m₁/m₀) 0.77 (0.73–0.81) passes (two-disc 0.85, three-disc 0.84, M3b 0.84; wall return 0.54 straddles the line), e 0.26 fails, μ_t fails; ln(m₂/m₀) has 8 samples in that 8-tick sub-window and is pending. Under this reading one distinct physical term (inertia) is identifiable; the scan report and the certification records say "not met" accordingly and every record is below level 4. Whether e passes has to be measured with the declared reading: the design check says the information is there (0.86–0.95), and the whole-trajectory fit of the K = 8 period measured 0.86 (§6), but that is not a number on this data.
- **I1b (8-tick matched rollouts, coefficient at the ends of its range)**: ln(m₁/m₀) median 11.5 px, 0.4 % below f, pass; ln(m₂/m₀) 8.9 / 5.2 %, pass; e 5.54 / 8.2 % against the line 5.06 (boundary, see the window rule above); μ_t 1.3 / 77 %, fail. e by the distance of the collision from the start, 1…5 ticks: 10.4, 8.9, 6.0, 4.2, 2.9 px. e by scene: two-disc 6.7 / 3 %, three-disc 5.4 / 6 %, M3b 6.9 / 4 %; **wall return 3.3 / 22 % fails** (it failed in the K = 8 period too, 3.8).
- **"Identified, then used" windows** (a collision in the context and another in the prediction): 17 % of registered windows at T = 8, 31 % at T = 16. Split by whether the coefficients of the predicted collision were already revealed by the context (separate count on 800 ids): in the earlier window of the three-disc scene at T = 8, 0.5 % revealed and 49 % unrevealed (the mass ratio of the third disc is visible only once it has been hit); later window 15.5 % / 4.3 %. Wall return, earlier window: 54 % revealed at T = 8, 64 % at T = 16. The scan report gives `double_windows` by T, earlier / later, revealed / unrevealed.
- **Sweep**: ids 0–2399 × training / combination / extrapolation × default scenes / 4–5 discs, 14400 trajectories of 64 ticks: 0 errors, the first contact is the aimed pair in 100 %, largest time difference 4e-13, at most 116 layouts drawn; 118 trajectories contain contacts handled by the TC rule.

**Side effect of the back integration (measured)**: the state before the contact predicts the actions that follow. On 1600 ids of the two-disc scenes, from the state within the 12 ticks before t_c: R² 0.07 for the action of the next tick, 0.14–0.19 for the mean action of the next 4 ticks, 0.17–0.23 for the mean of the next 8 (ridge to GBT). After the contact it is about 0. Cause: the speeds at contact are confined to [3, 7] px/tick, so the velocity before the contact carries information on the tilt to come. No registered window starts before the aimed contact (0 %); over the five scan starts 9.4 % of windows are affected. Longer action segments would enlarge the effect. The spec thread has ruled (spec §3.8, 17:48 UTC) that a window whose prediction start lies before the aimed first contact is used by no arm in training, validation or test, and added a gate I6e on the windows actually used; the per-trajectory "earliest usable start" field this needs is not in this commit.

## 11. Waiting

Jerry asked (2026-12-16 17:33 UTC) that every action be "carried through", so the shared action sampler will probably move to long segments; another thread is preparing the proposal. The initial values of M3 are integrated back under the actions, so a new schedule means new initial values and new scans throughout; the aiming code reads the whole commanded action sequence and does not depend on the segment length, so it needs a rerun, not a rewrite. Waiting for that decision: the formal 1600-id scan, the final scope-freeze table, and whether to re-aim the three-disc scene so that fewer earlier windows are "unrevealed".
Merge procedure (coordinator, 17:31 UTC): this segment runs its related tests only and hands its branch head to the integration thread, which stacks the segments and runs the full regression once. A second Codex review waits for the review machine to be released.

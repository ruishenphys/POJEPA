# DSET3-F1: M1 disc-disc contact (dataset v1.3, r10 §5 F1)

## 1. What r10 asks

r10 §5 F1 (approved by Jerry 2026-12-17 01:03 UTC): M1 discs passed through each other (old data: 5 % of training
trajectories, 42 % of pentagons). Simply switching on the shared collision impulse is not enough: springs keep pairs pressed,
which is persistent contact. Required: a contact constraint (g >= 0, lambda >= 0, g lambda = 0) or an equivalent; elastic
impulses (e = 1, no new coefficient) above 0.05 px/tick approach speed, persistent contact below, released when lambda < 0;
six regression tests; contact windows <= 20 % of all M1 windows and <= 30 % per topology and per parameter bin (hard gate);
32/64/128/256 substep convergence; "pure spring" and "with contact" pieces labelled apart.

## 2. Implementation (`src/po_jepa/physlaw/mechanics.py`)

- `DiscSystem.CONTACT` (True only for M1; M2 keeps its elastic-only path bit for bit). `OscillatorNet.COLLIDE = CONTACT = True`.
- Contact set (`_active`): touching pairs, |g| <= PEN_TOL (1e-9 px) and |dg/dt| <= ACTIVE_RATE (1e-9 px/tick). A function of
  the state only, so continuation from any tick stays bit-identical.
- Persistent contact (`constrain`): acceleration-level LCP from Gauss's principle,
  g''_c = J_c a + kappa_c + (J M^-1 J^T lambda)_c >= 0, lambda >= 0, complementarity; kappa_c = |w_t|^2 / d is the centripetal
  part of the distance's second derivative. Solved jointly for all pairs of the set (`lcp`: exhaustive pivoting, unique for a
  positive definite Delassus matrix, so the pair order does not matter). A pair whose force would be negative gets 0 and
  separates (the release).
- Impacts (`_impulses`, `_impact`): the pairs just reached plus every touching pair that approaches or is in the contact set
  get one joint impulse LCP with Newton restitution per pair: e = 1 at approach speed >= V_CONTACT = 0.05 px/tick, else 0
  (plastic entry into persistent contact). With e = 1 kinetic energy is conserved exactly in theory; the KE change is booked
  into D (round-off for e = 1; 1/2 mu v_n^2 for a plastic entry). Walls keep the old mirror map and are applied first.
- Drift (`_settle`): after every accepted step, pressed pairs are projected back to g = 0 (Newton, mass-weighted, momentum
  unchanged) and dg/dt = 0. The energy change is NOT booked into D; it is logged (`record["projection"]`) and is part of the
  budget residual the tests bound (measured: |dx| <= 1.1e-13 px, |dE| <= 6e-11).
- Certificate for walls / other pairs while contacts are active (`_bound`): Gauss's principle gives
  |a_i| <= A (1 + 2 sqrt(M / m_i)) for the constrained accelerations (a common acceleration of all bodies is feasible since
  kappa >= 0); `accel_bound(contact=c)` solves A = c (P + Q V0) / (1 - c Q h).
- Labels: `tick(record=...)` writes `contact_ticks` (interval [t, t+1] with a contact force, an impact, or a pair gap
  <= 0.5 px at a substep boundary), `contact_losses` and `projection`; `truth()` returns them; `OscillatorNet.contact_ticks`,
  `window_has_contact`; `applicability` drops L2, L5, L8 on contact windows (L1, L3, L4, L10, L11 still hold: contact forces
  are internal and central).
- Initial states (`geometry`): offsets that would start two discs closer than INIT_GAP = 1 px are halved (1, 1/2, 1/4, 1/8,
  0) without an extra draw (affects 1.8 % of training ids, 3.9 % quad, 4.3 % pentagon among ids 0..3999).

## 3. Choices made by the implementer (not fixed by r10)

1. Contact set by state tolerances (1e-9 px, 1e-9 px/tick) instead of a stored flag (keeps the state vector unchanged).
2. Simultaneous impacts solved jointly (impulse LCP) instead of one after another.
3. Projection energy not booked into D (kept visible as a residual).
4. Contact-window definition: windows = 32-tick context + prediction, every legal (s, T), T in {8, 16}; the prediction part
   alone is reported too. Parameter bins: marginal, k three log bins, gamma {0, (0, .2], > .2}, m0 three log bins.
5. Gate scope: overall over the training mix (dumbbell + triangle, prand=train); per topology for all four topologies.
6. Trajectories for the audit: `schedule.generate` on the action stream (stream 1), A0 starts at rest.

## 4. Result (simulation only; `physlaw/contact_audit.py`, `tools/f1_contact_figures.py`)

200 trajectories per topology, prand=train, v1.3 schedule, 0 simulation errors:

| set | windows with contact | worst bin |
|---|---|---|
| training mix (dumbbell + triangle) | 3.9 % | gamma = 0: 11.6 % |
| dumbbell | 2.7 % | gamma = 0: 9.0 % |
| triangle | 5.0 % | gamma = 0: 13.9 % |
| quad (held out) | 14.1 % | gamma = 0: 41.9 % (FAIL) |
| pentagon (held out) | 46.4 % (FAIL) | gamma = 0: 95.0 % (FAIL) |

The pentagon five-ring has two zero-stiffness (floppy) internal modes, so non-adjacent discs (no spring between them) collide;
without damping it happens in almost every window. A triangulated pentagon (what-if, diagonals 0-2 and 0-3) drops to 15.4 %
overall but its gamma = 0 bin stays at 37.7 %, like the quad. The training mix passes. The held-out failure needs a design
decision (not taken here); `test_contact_window_share_heldout_pentagon` is a strict xfail until then.

**Superseded by v1.3b (DSET3-M1GEO, `docs/segments/DSET3_M1GEO.md`):** rest lengths x1.5 and a braced pentagon (Jerry,
2026-12-17); the gate passes for every topology (worst bin 1.1 %). The xfail test is replaced there.

## 5. Review fix1 (Codex review of 60c92b3: 2 P1, 3 P2)

| finding | change | regression test (fails on 60c92b3, passes now) |
|---|---|---|
| P1-1 contact force after separation inside a step; `_settle` pulled the pair back | Separation is judged from the RK4 END state: a contact-set pair with end gap > CONTACT_GATE = 1e-11 px separated inside the step, so the step is halved (up to EVENT_REFINE_DEPTH); `_pressed`/`_settle` never project a pair beyond the gate. Stage states are not gated: they are extrapolations off the constraint manifold (a held rotating pair has stage gaps of 1e-7..1e-3 px but end gaps ~1e-13 px), so a stage-gap gate fires on every step (tried first; it made held pairs refine to the finest step every substep). | `test_pair_released_inside_step_gets_no_contact_force` (Codex's 4-disc state: end gap now 5.693581e-8 vs free 1024-step reference 5.693594e-8; no projection) |
| P2-1 approach <= 1e-9 px/tick kept as resting contact, penetration accumulated | A contact-set pair approaching faster than APPROACH_EPS = 1e-13 px/tick first gets the joint impulse (plastic below V_CONTACT, loss booked into D). | `test_contact_set_pair_with_tiny_approach_does_not_penetrate` |
| P2-2 LCP tolerance scaled with max\|z\| | Row-wise test w_c >= -1e-10 (1 + \|q_c\| + sum_d \|A_cd\| z_d). | `test_lcp_rejects_infeasible_points_of_badly_scaled_blocks` |
| P2-3 time-reversal manifest | Status now excludes plastic contact entry (windows with a `contact_losses` entry). The manifest is metadata only: `adapter.py:74` stores it; no code validates against it. | `test_time_reversal_manifest_excludes_plastic_contact` |
| P1-2 held-out gate | Not changed: a protocol/design decision for the project owner (pending). Strict xfail kept. | — |

Effect on data: the 200-per-topology audit is unchanged (0 errors; contact tick lists identical for all 1200 trajectories;
projection displacement and energy are 0 on these trajectories). Known limitation, unchanged in kind: synthetic dense 4-disc chains with random
actions (`search_snap`-style stress, 60 runs) raise "cannot be resolved at the finest step" in 22 of 60 runs (11 of 60 before
fix1): a pair just separated (gap ~0, rate ~1e-5 px/tick) next to a contact cluster cannot be certified, and the Gauss-inflated
bound (A ~ 200-370) makes the finest-step dip bound A h_min^2 exceed PEN_TOL. The integrator raises instead of accepting; no
data trajectory hits it. The mutation list is `docs/segments/DSET3_F1_mutations.py`.

## 6. Review fix2 (interim findings of the interrupted fix1 re-review)

| finding | change | regression test (fails on 9f488b4, passes now) |
|---|---|---|
| A touching pair approaching at 2e-13..1e-10 px/tick spun until the event budget raised: the impulse LCP returned 0 because every q was inside its absolute tolerance, so the state never changed | `_impulses`: if the LCP returns no impulse while some pair approaches, the (homogeneous) impulse LCP is solved at unit scale and rescaled. The 1200-trajectory audit is unchanged after fix2 (0 errors, identical contact tick lists, projection displacement 0). | `test_tiny_approach_speeds_do_not_spin` (1e-14 .. 1e-9 px/tick) |
| Gap tolerances inconsistent: `_active` accepts \|g\| <= 1e-9 px, the fix1 release test used an absolute end gap > 1e-11 px, so a pressed pair resting at 5e-10 px was "separating" on every halving (8191 RK4 calls per substep) | `_separates` measures the growth of the gap from its start level max(g0, 0); `_pressed`/`_settle` get the step-start gaps g0. | `test_pressed_pair_resting_inside_tolerance_is_not_refined` (at most 4 RK4 calls; projected onto g = 0) |

## 7. Review fix3 (DSET3-F1-fix2 re-review: 1 P1, 2 P2)

| finding | change | regression test (fails on 11c5279, passes now) |
|---|---|---|
| P2-1 the z = 0 shortcut of `lcp` used the global tolerance (A = 2 I, q = (-5e-10, 5) returned 0) | The shortcut uses the same row-wise test (q_c >= -1e-10 (1 + \|q_c\|)). | `test_lcp_zero_shortcut_uses_row_wise_tolerance` |
| P2-2 (present since 60c92b3) two touching discs separating at 1.01e-9..~5e-9 px/tick: uncertifiable with the 1e-9 px margin; at the finest step the centres move by less than one ulp, the unchanged end gap counted as a crossing, zero-impulse events repeated until "more than 64 events" | (a) A surface that starts at its own level and separates crosses only strictly below that level. (b) `_uncertified`: for a disc pair of a CONTACT system at its own level and separating, the certificate margin is CONTACT_GATE = 1e-11 px (gap round-off) instead of CERT_MARGIN = 1e-9 px. Without (b) the pair stays uncertified for half a tick of finest steps. M2/M3 and walls keep CERT_MARGIN. | `test_slow_separation_is_not_a_collision` (1e-12 .. 1e-6 px/tick, k = 0 and K_A) |
| P1 held-out window gate | Unchanged; pending the project owner's decision. | — |

The 1200-trajectory audit is unchanged after fix3 (0 errors, identical contact tick lists, projection displacement 0).

## 8. Review fix4 (DSET3-F1-fix3 re-review: 1 P1, 1 P2)

| finding | change | regression test (fails on cdd43c0, passes now) |
|---|---|---|
| P2 a pair separating slowly from contact and pulled back: the end state is below the level, but the bisection took the round-off plateau near tau = 0 as a crossing; zero-impulse events at tau = 0 until the budget raised (two-disc form failing since 60c92b3) | `_crossed(..., strict)`: the strict test of fix3 (a surface at its own level and separating crosses only strictly below it) is now used at the end state, the closest-approach probe and in the bisection. Guard: an event at tau = 0 that leaves the state bit-identical raises "no progress" at once instead of being retried. | `test_separation_pulled_back_is_located_after_the_plateau` (the reviewer's three-disc state: one contact_start at tau ~1e-7), `test_two_discs_separating_and_pulled_back` |
| (found by the implementer while fixing the above) inelastic collapse: in a touching three-disc cluster pulled together by springs, each plastic impulse left another touching pair separating at 1e-8..1e-6 px/tick; the springs pulled it back and the events accumulated geometrically until "more than 64 events" (27 of 60 random three-disc stress runs) | `_impulses` includes touching pairs separating slower than V_REST = 1e-6 px/tick in the joint impulse; after an impulse with a plastic pair, touching pairs left separating slower than V_REST are brought to rest with it (mass-weighted projection onto J_S v = 0, the limit of the collapse sequence; the kinetic energy can only drop and the loss is booked into D). V_REST is an implementer's choice (5e4 times below V_CONTACT). 0 of 60 after the change. | `test_pressed_triangle_does_not_collapse_in_infinitely_many_events` |
| P1 held-out window gate | Unchanged; pending the project owner's decision. | — |

The 1200-trajectory audit is unchanged after fix4 (0 errors, identical contact tick lists, projection displacement 0). The
4-disc chain stress search still raises "cannot be resolved at the finest step" in about a third of runs (section 5).

## 9. Review fix5 (DSET3-F1-fix4 re-review: 2 P1)

| finding | change | regression test |
|---|---|---|
| P1-1 the fix4 rest projection applied tensile impulses to touching pairs that separate because the springs push them apart (reviewer's triangle: -2.44e-7 on two pairs whose free g'' = +7.4 px/tick^2) | A touching pair left separating after a plastic impulse is rested only if (i) w < V_REST, (ii) its free relative normal acceleration g'' = J a + kappa (forces at the state, no contact forces) is negative, and (iii) its free excursion w^2 / (2 \|g''\|) <= PEN_TOL / 2. Under (ii)-(iii) the pair would return to contact plastically within tau = 2 w / \|g''\| without leaving the contact tolerance band, so resting it now differs from the event sequence by less than PEN_TOL in position; the tensile projection impulse stands for the force impulse over tau. Pairs pushed apart, or that would leave the band, are never rested and separate freely. `_impulses`/`_impact` take u for the free accelerations (no u: no rest). | `test_rest_projection_never_holds_pairs_pushed_apart`, `test_rest_projection_reviewer_triangle_keeps_separation` (both fail on 45a3cd6) |
| P1-2 held-out window gate | Unchanged; pending the project owner's decision. | — |

Collapse handling still works: random three-disc stress 0 of 60 / 0 of 40 / 1 of 40 (the known finest-step limitation),
two-disc pulled-back sweep 0 of 81. The 1200-trajectory audit is unchanged (0 errors, identical contact tick lists).

## 10. Review fix6 (DSET3-F1-fix5 re-review: 2 P1, 1 P2)

| finding | change | regression test (fails on 6bc26a7) |
|---|---|---|
| P1-1 the rest test (ii) used the free g'' only; a pressed neighbour can push the candidate apart (reviewer's four-disc state: free g'' = -0.112, with the force of pressed (0, 1) +0.982 px/tick^2; fix5 rested it with a -2.2e-7 tensile impulse) | g'' of a candidate is computed with `constrain` over the contact set of the post-impulse state minus the candidates, i.e. including the normal forces of the contacts that stay pressed. | `test_rest_projection_counts_forces_of_pressed_neighbours` |
| P1-2 held-out window gate | Unchanged; pending the project owner's decision. | — |
| P2 finest-step certification failures in synthetic three-disc states | Known limitation (section 5), unchanged: raises, never accepts a dip above PEN_TOL; no data trajectory hits it. | — |

The rest test remains instantaneous: over tau = 2 w / |g''| (here <= 2e-5 tick for w < V_REST and |g''| >= 0.1) forces change
by O(tau), far below what could flip the sign except at |g''| ~ 0, where (iii) already excludes the pair (w^2 / (2 |g''|)
grows without bound). The 1200-trajectory audit is unchanged (0 errors, identical contact tick lists).

## 11. Review fix7 (DSET3-F1-fix6 re-review: 2 new P1 on the rest projection)

The instantaneous rest test of fix4..fix6 is replaced by a verification. `_returning` integrates the actual dynamics from the
post-impulse state with RK4 (64 steps over REST_HORIZON = 16 constant-acceleration return times), the other contacts held by
`constrain` (they may release). A candidate whose gap reaches <= 0 returns: its relative normal velocity is zeroed (plastic) and
it joins the held contacts, so its normal force acts on the remaining candidates. A candidate whose gap exceeds PEN_TOL / 2, or
that has not returned within the horizon, is not rested and separates freely. `_rest` then projects with the rested pairs as
equalities and every other touching pair as a unilateral row (multiplier >= 0, rate >= 0, complementary), so a plastic pair that
releases is not held.

| finding | regression test (fails on 9f82a34) |
|---|---|
| two candidates: the first to return keeps the second apart (reviewer: 1.33e-9 px at 5e-5 tick); plastic pair (0, 1) released but held by the equality projection | `test_rest_accounts_for_the_contact_made_by_another_returning_pair`: (0, 2) rested, (1, 2) keeps separating, (0, 1) no tensile impulse |
| single candidate whose force changes so that it never returns (reviewer: 1.02e-9 px off the reference) | `test_rest_needs_a_verified_return_not_a_constant_acceleration_estimate`: no rest, impulse bit-identical to the plain one |

REST_HORIZON = 16 is an implementer's choice: with 4 and 8, 1 of 60 / 1 of 60 pressed-triangle stress runs still cascaded (a
candidate that returns after more than 4 or 8 estimated return times); with 16, 0 of 240 (2 of 240 raise the known finest-step
limitation of section 5). The 1200-trajectory audit is unchanged (0 errors, identical contact tick lists).

## 12. Review fix8 (DSET3-F1-fix7 re-review: 2 P1, 1 P2, all in the collapse rest)

fix4..fix7 tried to stop inelastic collapse (a Zeno sequence of plastic impacts in a pressed disc cluster) by resting slowly
separating touching pairs with a tensile projection, justified by a predicted or verified return to contact. Each review found a
state where the justification failed (fix4: pairs pushed apart; fix5: neighbour forces; fix6: mode switches and changing forces;
fix7: step resolution of the verification, a control-tick boundary inside the verification horizon, and a returning pair
penetrating because it was not solved jointly with the held contacts). A rigorous version needs a full event simulation of
the future with the future actions, which `_impulses` does not have.

fix8 removes the rest projection (`_returning`, `_rest`, REST_HORIZON, V_REST and the `u` argument of `_impulses`/`_impact`;
the joint impulse is back to the touching pairs that approach or are in the contact set, as up to fix3). Every impulse is
unilateral. Inelastic collapse is outside the model: it raises through the event budget ("more than 64 events in one substep"),
like the other out-of-model states, and never yields a silently wrong state. Kept from fix4: the strict at-level crossing test
at the end state, probe and bisection, and the no-progress guard.

Reach: in synthetic three-disc clusters held together by springs whose rest lengths (2..15 px) are shorter than a disc
diameter (18 px), about half of 240 runs raise. Data springs have rest lengths 36..60 px (`geometry`), so a pressed cluster needs
actions or dynamics to form; the 1200-trajectory audit has 0 errors and contact tick lists identical to all earlier audits.

Tests: `test_inelastic_collapse_raises_instead_of_resting` (the collapse state raises), and
`test_plastic_impulse_is_unilateral_in_the_reviewers_clusters` (the fix4, fix5 and both fix6 review states: every impulse
>= 0, (0, 2) and (1, 2) keep separating). The fix5..fix7 rest tests are removed with the mechanism.

# DSET3-M1GEO: M1 geometry v1.3b (discs kept apart by geometry)

Branch `seg/DSET3-m1-geometry`, base 290efc1 (DSET3-F1 fix8b). Simulation only; no encoding, no training.

## 1. Why

Decision by Jerry (2026-12-17 11:20 UTC): M1 is the spring system, so disc-disc collisions should not be part of what it teaches
or tests. Instead of relaxing the r10 F1 contact gate, enlarge the geometry so that discs do not meet. The F1 contact model stays
as a guard against interpenetration, and the rare windows with contact keep their own label (`truth()["contact_ticks"]`, and
`applicability` drops L2/L5/L8 there).

Diagnosis on v1.3 (fast contact-free simulator, cross-checked against the real audit: pentagon 46.6 % vs 46.4 %):
- dumbbell, triangle, quad: contacts come from springed pairs pressed below 2r by pushes (dumbbell, triangle) and from the quad's
  two triangles folding under large deformations;
- pentagon (five-ring, 5 springs, 5 bodies): 2 zero-stiffness modes, so pushes collapse the ring and non-adjacent discs collide.
  Scaling the lengths does not cure this (x1.5: 29.4 % real audit, gamma=0 bin 73 %; x3: 11.5 % while 94 % of windows hit a wall).

## 2. Change (`src/po_jepa/physlaw/mechanics.py`, `OscillatorNet`)

| item | v1.3 | v1.3b | status |
|---|---|---|---|
| template lengths (5 draws; pentagon sides and diagonals follow from its jittered vertices) | U[36, 60] px | `REST_LENGTH` = U[54, 90] px (x1.5) | self-chosen (x1.25 leaves quad 2.3 %, worst bin 6.4 %; x1.5 reaches ~0; larger hits walls more) |
| pentagon jitter | +-3 px | `JITTER` = +-4.5 px | self-chosen (same relative irregularity) |
| template centre | U[96, 160]^2 | `CENTER` = U[112, 144]^2 | self-chosen (largest braced pentagon starts inside the walls; [96, 160] put 3 of 5000 starts into a wall) |
| pentagon springs | 5 (ring) | 10 (5 sides + 5 diagonals; every pair springed) | Jerry's decision 2026-12-17 12:20 UTC (option A of four; the others in the Chinese note `unified-plan/physics-dataset/redesign/2026-12-17_m1-geometry-enlarge.md` §5: fan 7 / ring / drop) |
| topology table | module `TOPOLOGIES` | class attribute `OscillatorNet.TOPOLOGIES` (same dict) | lets tests rebuild the v1.3 five-ring |
| radius 9, offsets 16, F0 = 2, coefficient ranges, schedule | unchanged | unchanged | force gain and offset sampling range unchanged, and the linearised stiffness of the training topologies; finite offsets stretch longer springs differently, so extensions, forces and nonlinear trajectories are not invariant (fix2); the initial spin keeps its angular velocity, so its linear velocities grow 1.5x |

Stream-0 draws (count and order) are unchanged, so every v1.3b template is exactly the v1.3 template scaled by 1.5 about its centre,
with the centre mapped [96, 160] -> [112, 144] (tested). The training topologies are enlarged with the held-out ones (otherwise
extrapolation would also be a size shift).

## 3. Result (real simulator with the F1 contact model)

Contact audit (`contact_audit.audit`, v1.3 schedule, 200 trajectories per topology, `train` coefficients; v1.3 numbers from the
fix8 audit):

| topology | v1.3 | v1.3b |
|---|---|---|
| dumbbell | 2.7 % | 0.0 % |
| triangle | 5.0 % | 0.4 % |
| quad (held out) | 14.1 % | 0.5 % |
| pentagon (held out) | 46.4 % (ring) | 0.5 % (braced) |
| worst parameter bin (all) | 95 % (pentagon gamma=0) | 1.1 % (gamma=0) |

0 simulation errors; extrapolation coefficients: quad 0 %, pentagon 0 %. The three remaining contact trajectories (triangle id 160,
quad id 160, pentagon id 19; all gamma = 0, k in the lowest bin) hit a wall 4-8 times first: the wall squeezes the net.
Pentagon alternatives, same audit: fan bracing (diagonals 0-2, 0-3) 2.3 %, gamma=0 bin 6.9 %; ring at x1.5 29.4 %, gamma=0 73 %.

Dry run (`tools/dset_v13_m1.py` of DSET3 4de6fb1 with this geometry; dry-run ids 30000+):

| check | v1.3 (training, 1000) | v1.3b (training, 1000) | v1.3b quad / pentagon (300 each) |
|---|---|---|---|
| errors | 0 | 0 | 0 / 0 |
| S6 step p95 | 8.27 px | 8.32 px, every cell <= 10.3 | 7.82 / 8.91 px |
| S1 centre-of-mass (revision a): pass in denominator, median | 98.4 %, 13.2 px | 97.8 %, 12.9 px | 100 %, 7.8 px / 98.5 %, 6.2 px |
| S1 spring extension (reported only): "weak" | 99.5 % | 99.5 % | 100 % / 100 % |
| S4 T=8 / T=16 | 47.5 % / 77.0 % | 47.5 % / 76.1 % | 30.0 % / 66.0 %, 21.4 % / 60.0 % |

Walls (trajectories with a wall hit, real audit): training 18-26 % -> 22-27 %, held out 17-18 % -> 21-22 %; gamma = 0 subsets
37-69 % -> 47-69 %. Discs never leave the frame (walls hold the centres in [r, 256 - r]). Not gated; reported to Jerry.

Normal modes (L8): uniform scaling leaves the linearised stiffness (it depends only on spring directions) and hence every
normal-mode frequency unchanged for dumbbell, triangle and quad. The linear-mode prediction of the spring extensions of free
undamped runs improves because the fixed 16 px offsets are now smaller relative to the springs (median relative error over the
first 16 ticks: dumbbell 12 -> 9 %, triangle 35 -> 23 %, quad 40 -> 27 %, pentagon 64 % ring -> 22 % braced).

## 4. Tests (`tests/test_f1_m1_contact.py`)

- New `FiveRing` test model (v1.3 lengths, jitter, centre, bare ring): the contact-path tests that relied on colliding data
  pentagons (`test_free_undamped_energy_controlled` ring cases, `test_free_undamped_sample_has_collisions`,
  `test_contact_labels_feed_applicability`) now use it; ids reproduce the v1.3 layouts bit for bit.
- `test_free_undamped_energy_controlled` adds the braced pentagon id 2; its angular-momentum check is now relative
  (1e-8 of sum_i m_i max|x_i| max|v_i|): ten springs give 1.1e-6 absolute RK4 drift on |L| = 356.
- The strict xfail `test_contact_window_share_heldout_pentagon` is replaced by `test_contact_window_share_heldout[quad|pentagon]`
  (gate passes, ids 0..11) plus the control `test_v13_five_ring_fails_the_gate`.
- `test_v13b_geometry`: constants, braced pentagon = all pairs, exact 1.5x scaling of the v1.3 template and centre mapping
  (43 ids per topology), every quad/pentagon start inside the walls (3000 ids each).
- `test_v13b_geometry_pinned`: rest and initial layouts of three ids pinned to 1e-8 px (added after G10 survived: the scaling
  test compares two models that share the draw code, so a reordered draw moves both).

Deliberate breakage: `docs/segments/DSET3_M1GEO_mutations.py`, 11 mutations (G01-G11), related tests only; result in §5.

## 5. Deliberate breakage result

First run: 10 of 11 caught. G10 (rotation drawn before the jitter) survived: `test_v13b_geometry` compares the production
geometry with `FiveRing`, which inherits the same draw code, so a reordered draw changes both alike. Added
`test_v13b_geometry_pinned`; G10 now fails it (3 of 3). Result: 11 of 11 caught.

| mutation | caught by |
|---|---|
| G01 rest-length range back to v1.3 | `test_contact_window_share_heldout[quad]` |
| G02 pentagon jitter not enlarged | `test_v13b_geometry` |
| G03 centre range back to v1.3 | `test_v13b_geometry` |
| G04 length draw ignores REST_LENGTH | `test_contact_window_share_heldout[quad]` |
| G05 jitter draw ignores JITTER | `test_v13b_geometry` |
| G06 centre draw ignores CENTER | `test_v13b_geometry` |
| G07 springs from the module table, not the class | `test_free_undamped_sample_has_collisions` |
| G08 one pentagon diagonal missing | `test_v13b_geometry` |
| G09 pentagon back to the bare five-ring | `test_contact_window_share_heldout[pentagon]` |
| G10 rotation drawn before the jitter | `test_v13b_geometry_pinned` (after the fix above) |
| G11 centre range left wide | `test_v13b_geometry` |

## 6. Review fix1 (Codex DSET3-M1GEO on a6d6d09: 0 P1, 3 P2, 1 P3)

| finding | change |
|---|---|
| P2-1 layout assertions used numpy's default rtol = 1e-7 (about 1e-5 px at these coordinates), not the documented 1e-8 px | `rtol=0` in `test_v13b_geometry` and `test_v13b_geometry_pinned` (actual error about 5e-10 px) |
| P2-2 the mutation script counted any non-zero exit (missing pytest, collection error) as caught | `verdict()`: caught only on exit 1 with a FAILED line and no ERROR; anything else is "error", never caught; the unmutated selection must pass first. Re-run: see below |
| P2-3 the held-out gate test (ids 0..11) had no trajectory in the top m0 bin | ids 0..13 (the first range filling all nine bins) plus an assertion that every bin is populated |
| P3 stale length range in the OscillatorNet docstring; "every pixel-level response unchanged" was too strong (spin velocities scale 1.5x) | docstring and comments corrected; this document's table too |

Re-run of the 11 mutations with the strict verdicts on the fix1 tree: 11 caught, 0 errors (G10 by `test_v13b_geometry_pinned`).
F1 test file: 71 passed.

## 7. Review fix2 (Codex DSET3-M1GEO-fix1 on c48c20e: 0 P1, 1 P2, 2 P3)

| finding | fix |
|---|---|
| P2 mutation script reads the source with the locale codec (cp1252 on the Windows reviewer: UnicodeDecodeError) and restores it as text (LF -> CRLF) | the script keeps the original bytes, decodes them as UTF-8, writes mutants as UTF-8 bytes and restores the saved bytes |
| P3 docstring called [54, 90] every spring's rest length | it is the template length sampling range; pentagon sides and diagonals are vertex distances (74-130 px on pentagon id 5) |
| P3 "responses to the offsets unchanged in pixels" | replaced: offset sampling range, force gain and the linearised stiffness are unchanged; finite-offset extensions are not (36 px spring: 12.2 px, 54 px spring: 8.8 px for a +-16 px perpendicular offset) |

No code path changed: comments, docstrings and the mutation script only (no mutation re-run, per the project's verification rules).

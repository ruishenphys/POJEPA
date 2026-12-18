# V14-m1-reverse-pair: M1 option B, reverse-impulse pairing of pushes

Branch `seg/V14-m1-reverse-pair`, on top of `seg/V14-m1-visibility` review fix 1 (1751d71; first written on c4cb2ad). Status: implemented while the choice
between options A / B / C is with Jerry (decision card 2026-12-17); option B is the recommended one. If Jerry keeps
A (v1.4 as is), this branch is dropped; if he picks C, it is replaced.

## Why
Under v1.4 (gamma upper end 0.1) 52-58 % of training trajectories hit a wall. The first wall hit is almost entirely
whole-net translation (median ~80 px toward the wall), then rotation (~30 px); spring deformation ~0 px. Raising damping
does not fix it (gamma upper end 0.1 / 0.2 / 0.4 with their own visibility floors: 52 / 48 / 47 %). Paired opposite
pushes on discs 0 and 1 (Jerry's first pick) fail the stiff corner: along the 0-1 spring a full-strength 8-tick pair push
moves the stiffest triangle 3.0 px < 3 sigma = 3.63 px, and it saturates with length; passing needs the stiffness upper end
cut from 4 K_A to 1 K_A, and it changes law L2 (response to a push on disc 0 alone).

## What changes (schedule.py only)
- `SystemSchedule.reverse_pair` (default False; v1.4 rule, requires `amp`, not for threshold-grid systems).
- `_reverse_pairs(segs, sched)`: the non-zero pushes of a trajectory are paired in order (1st, 2nd), (3rd, 4th), ...; the
  second of each pair becomes `-u1 * L1 / L2` (L = ticks inside the trajectory), magnitude clipped to
  `[floor(L2), sqrt(0.5)]`, components to `[-0.5, 0.5]`; tier 2 if the magnitude exceeds 0.5, else 0. Start, end, natural
  end and phase of every segment are kept. No draws, so the random consumption equals the independent draw.
- `generate` applies it for A / A0 / B / E when the row sets it, and records the replaced segment indices in
  `meta["reverse_pair"]` (so the manifest's `schedule` field carries them).
- `m1_row` sets `reverse_pair=True`. No other row uses it. Floors, coefficient ranges, exam laws unchanged.

## Effect (training box, real model, same 300 ids 90000-90299 as the stage-C comparison)
| | v1.4 | v1.4 + reverse pairing |
|---|---|---|
| wall share | 51.7 % | 27.7 % (v1.3: 22.7 %) |
| by class A / A0 / E | 66 / 92 / 56 % | 33 / 65 / 19 % |
| L4 = L8 windows usable | 24.5 % | 26.0 % |
| L5 windows usable | 22.3 % | 28.4 % |
| step max | 31.8 px | 35.0 px (cap 48) |
| median net impulse (sum of u over ticks) | 6.5 | 2.1 |

The implementation reproduces the analysis script's actions exactly on 2000 ids (0 mismatches, same generator state after).
A0 keeps most of its walls: its 24-48 tick opening push cannot be cancelled by an 8-24 tick push capped at sqrt(0.5).

## Verification
`tools/v14_m1_check.py verify ... 1.21 300 4` (unchanged tool; the registered M1 row now pairs), ids 70000-70299:
| group | full-window segments | fail | min peak / 3 sigma | wall share (v1.4 without pairing) | step max |
|---|---|---|---|---|---|
| corner, training topologies | 395 | 0 | 2.27 | 1.3 % (1.7 %) | 13.2 px |
| corner, quad | 395 | 0 | 1.61 | 0 % (0 %) | 14.6 px |
| corner, pentagon | 395 | 0 | 1.25 | 0 % (0 %) | 16.7 px |
| training box | 395 | 0 | 5.16 | 34.3 % (57.7 %) | 32.9 px |
Rerun with the fixed tool (A0 at rest, failed runs counted): identical pass results, 0 segment errors.
In these samples every full-window push segment (observation window a+1 .. b+16 inside the trajectory; cut segments are not
judged, as in V14-core) moves a body >= 3 sigma on the corner; no step above the 48 px cap.

## Tests and mutations
- `tests/test_v14_m1.py`: 3 new tests (values and consumption against the independent draw over 1500 ids, net impulse
  halved at least, rule errors and only M1 using it); the generate test now expects `meta["reverse_pair"]`.
- `docs/segments/V14_M1RP_mutations.py`: 10 mutations. Result: 10 caught, 0 errors (run on a copy of the tree).

## Review fix 1 (Codex V14-m1RP on def42e5: 0 P1, 0 P2, 2 P3)

- P3: the `m1_row` docstring no longer says the second push cancels the first; it states the partial cancellation (floor and
  cap clipping, unpaired last push) and gives both wall tables with their ids. The verification sentence above is limited to
  the listed samples and to full-window segments.
- P3: `test_reverse_pair_consumption_all_classes` forces every class A, A0, B, C, D, E on a row with all six weights
  non-zero and compares the full bit-generator state after `generate`, with and without pairing.

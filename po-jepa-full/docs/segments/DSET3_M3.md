# DSET3 M3: prefix aiming (r10 §3.4) and wall contacts (r10 §5 F4)

Dataset revision v1.3 (r10, approved by Jerry 2026-12-17 01:03 UTC; project folder
`unified-plan/physics-dataset/redesign/2026-12-16_dataset-redesign-v13-draft.md`). Sub-segment of DSET3; simulation only.

## 1. What changed

`src/po_jepa/physlaw/collisions.py`

- `UnequalCollisions(protocol="v1.2" | "v1.3")`. `MODEL` stays v1.2 (the spec=2 data and every DSET2 test); `MODEL_V13` is v1.3.
  The registry switch to v1.3 belongs to the DSET3 integration (the parent segment).
- `v13_plan(id)` / `MODEL_V13.plan(id)` / `MODEL_V13.actions(id)`: the protocol of the id is drawn from stream 1
  (`schedule.generate`, class first); `t_aim, splice = schedule.prefix_split(...)`; the prefix is that protocol before `t_aim`
  (a segment straddling `t_aim` is cut and keeps its `natural_end`, so `Segment.truncated` flags it); the suffix is
  `schedule.continue_protocol(..., previous segment ending at t_aim, stream 21)`, same class and protocol. u = prefix + suffix.
- `core.STREAM_ACTION_SUFFIX = 21` (new law-system stream).
- `_draw_geometry_v13(id, shape, aim)`, stream 0 in a fixed order: the v1.2 head (scene and count coins, radii, orientations,
  spins, contact-time uniforms, follower uniforms, impact parameters), then the unaimed block `[UNAIMED_TRIES=64, 5, 4]`,
  then the aim's layout attempts.
  1. The unaimed initial value is drawn first (`_unaimed`: positions uniform in `[r+1, 256-r-1]^2`, speeds U[3, 7], headings
     uniform, first candidate with every pair 2 px clear). No action, no coefficient.
  2. The aim is the v1.2 contact-configuration solver, now shared as `_aim_layout`, with contact times inside the prefix:
     `t_c ~ U[max(2, t_aim - 1 - 8), t_aim - 1]`, and the discs carried back under `u[:t_aim]` only (a shorter array: a read
     past it is an IndexError). wall_return and three_disc aim their second contact after the start 32 with straight relative
     motion (no action), as in v1.2 (there: after the earlier registered start).
  3. After `V13_AIM_TRIES = 500` rejected layouts the unaimed value is kept (`aim_status = failed`); coefficients (stream 16)
     and actions (streams 1, 21) are never redrawn and the trajectory is kept.
  4. `aim=False` (`setup(..., aim=False)`, `geometry(..., aim=False)`) is the unaimed test piece (`aim_status = unaimed`).
  5. `earliest_usable_start = t_aim` (<= 32, every registered start is >= 32). Setup meta carries protocol, aim_status, t_aim,
     splice, cls, cut_at_splice.
- Experiment groups (G2 members act on transformed copies of a base schedule): `setup(id, ..., actions=u, t_aim=k)` or
  `setup(id, ..., actions=u, sched=schedule)` aims with `u[:t_aim]` of that explicit sequence (`given_prefix`); stream 0 of the
  id still gives every draw; `meta["prefix_given"]`. The id's own plan gives the default initial value bit for bit; a member
  changed only after the start 32 keeps it; `aim=False` ignores the prefix.
- `_wall_time`: three explicit cases with one tolerance `WALL_TOL = 1e-9 px`: initial penetration (`c < -WALL_TOL`: RuntimeError),
  on the wall (`-WALL_TOL <= c <= 0`: approaching -> 0; separating against the tilt -> back at the same level at `-2v/a`;
  resting and pressed -> RuntimeError, as before), inside (`c > 0`: closing root without cancellation). Grazing rounding bound
  in the docstring (< 1e-12 px for c <= 256 px).
- `tick` and `_fly`: when an event lands exactly at the end of the tick, events due at the same instant (a corner, a disc pushed
  onto a wall by the last impulse) are resolved in that tick (before: the second wall of a corner hit exactly at the tick end
  was left to the next tick, so the tick-end state had one velocity component reflected and the other not).

The two wall changes also act under v1.2; all DSET2 tests (28, including the reference-scan consistency test) pass unchanged.

## 2. Choices made here (not fixed by r10; 自定)

- Contact window `[t_aim - 9, t_aim - 1]` (the contact lies inside the prefix and inside the context of start 32 with frames
  after it; t_c - t_aim is 1-9 ticks).
- r10 §3.4 item 8 says the aim "adjusts near" the unaimed value. Implemented literally as: the unaimed value is drawn first and
  is the fallback; the aim itself is the v1.2 solver (a separate stream-0 draw of the contact configuration), not a local
  perturbation of the unaimed value. A local perturbation would be a root-finding problem under walls and tilt with a much
  higher failure rate; the properties r10 asks for (prefix only, no coefficient, no redraw, no filtering) hold either way
  (Codex DSET3-M3-fix1 agrees). Consequence: an aimed initial value is NOT a small adjustment of the unaimed one, so no
  claim of "small intervention on the same base state" may be made unless a position / velocity distance bound is set first.
- The unaimed test piece uses the same actions as the aimed id (so the only difference is the aim).
- wall_return keeps `RETURN_LEAD = (2, 5)` after the start 32 (a sweep (4, 10), (8, 16) changed the share of second contacts at
  t >= 32 only from 24 % to 24-27 %).

## 3. Measured (cloud CPU, `tools/m3_v13_aim_check.py`; 7500 aimed + 3000 unaimed trajectories)

- 0 simulation errors; aim status aimed in 7500 / 7500 (train 2000, many_disc 1000, extrap 1000, extrap many_disc 1000, combo
  500, ...); the first simulated disc-disc collision is the aimed one at the aimed time (<= 1e-6 tick) in every case, with the
  id's own coefficients. The failure fallback is therefore exercised only by the forced unit test.
- Splice: boundary 71 %, level table (t_aim = 16) 29 %, fallback_early and split 0 % of 2000 training ids.
- Continuous-time minimum gaps (independent check): worst rim-wall -1.7e-13 px, rim-rim -1.4e-13 px.
- Collision in the context of start 32 (0 < t < 30): aimed 100 %; unaimed test piece 16 % (two-disc scenes), 45 % (three_disc),
  73 % (many_disc).
- Cost of r10 §3.4 for wall_return: the struck pair meets again in 52 % of the ids, first second contact in [32, 40) 11 %,
  before 32 34 %, at >= 32 18 %. The first contact must now lie before t_aim (median 19), so the nominal return is 10-30 ticks
  after it and depends on the mass ratio, e and the suffix tilt. three_disc follower contact: 68 % at all, 28 % in [32, 40).

- Conditional independence (r10 §3.4 item 8), 2000 training ids, gradient boosting (depth 2), 5-fold CV, 97.5 % bootstrap
  upper bound of the R² gain: prefix features (class, t_aim, mean |u|, mean u_x, mean u_y, active share, max |u|) ->
  ln(m1/m0), loss, mu_t: upper bounds -0.030, -0.020, -0.023; coefficients -> t_aim, mean |u|, mean u_x, mean u_y: -0.012,
  -0.012, -0.018, -0.033. All below the 0.02 line (structurally: streams 1 / 21 and 16 are independent).

## 4. Tests

`tests/test_dset3_m3_aim_wall.py` (19, incl. the explicit-prefix interface): plan = prefix + stream-21 suffix; split fallback; v1.2 untouched; aimed contact inside
the prefix for any coefficients; bit-identical initial value under changed masses, e, mu_t; prefix-only (NaN-poisoned suffix,
other suffix stream); forced aim failure keeps the unaimed value and redraws nothing; unaimed piece uses no action; coefficients
independent of the protocol; continuous-time gaps on generated v1.3 trajectories; `_wall_time` cases against a 60-digit
reference; grazing (wall and pair); corner (mid-tick, exact tick end, disc pressed into a corner); consecutive collisions
against a wall (e = 1 closed form, e = 0.5 with tilt); Newton's cradle of touching discs; random packed layouts near walls.
Deliberate breakages: 15 / 15 caught, plus 3 / 3 on the explicit-prefix interface (one was missed at first, overlapping approaching pairs; the cradle test was added).

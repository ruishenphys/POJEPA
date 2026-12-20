# V14-rotation: the rotation system (fixed_axis_wheel, rolling_incline)

Branch `seg/V14-rotation`, base `seg/V14-integ-dyn-spec4` 26ede04. PI decision 2026-12-19 (rotation-timing card, option 乙):
the rotation system enters the first batch as the fifth training unit with two scenes, a motor-driven wheel on a fixed axle and
a cylinder rolling on a straight incline; the rolling bowl stays in the second batch. Physics card: dataset spec M5
(`rolling_track`) without the curved tracks. Project folder: `unified-plan/physics-dataset/v14-rotation/` (figures, GIFs,
explainer).

## Scenes (physlaw/rotation_scenes.py)
- `fixed_axis_wheel` (front view, stream index 41): I θ'' = τ0 u_x − c θ', hidden I ∈ [1, 3] (log; extrapolation (3, 4.5])
  and γ = c / I (0 with probability 0.35, else U[0, 0.06]; extrapolation (0.06, 0.09]); τ0 = 0.045; u_y unused. Closed-form
  tick (no integrator), energy budget E − E0 = W − D with the bearing dissipation by 12-point Gauss–Legendre. Rendered: disc
  (radius 56 px), grey spokes, hub, one white marker dot at 44 px. Readout = marker dot (the axle never moves).
- `rolling_incline` (side view, stream index 42): cylinder of radius 14–20 px on a straight 200 px incline of 1°–3.5° between
  two elastic frictionless end stops; g = 2 px/tick² fixed; u_x = push F0 u_x on the centre along the incline (F0 = 1),
  u_y = motor torque τ0 u_y (τ0 = 16). Hidden β = I/(m r²) ∈ [0.25, 1], m ∈ [0.5, 2] (log), μ_s ∈ [0.05, 0.4] (log),
  μ_k = 0.8 μ_s. Rolling while |f_req| ≤ μ_s N, else slipping with μ_k N until the contact speed is 0. Forces are constant
  inside a tick, so the integrator is exact and event driven (slip start / end, stop impact, plastic stop contact below
  0.05 px/tick, leaving a stop). A stop impact reverses v and keeps ω (the cylinder then slips). Readout = centre + marker dot.
- Violations: wheel V1 negative damping, V2 inertia jump, V3 spontaneous torque; incline V1 no slip onset, V2 push-gain jump,
  V3 rolling as β = 0. Law quantities and applicability masks for the exam adapter (τ = Iα, spin-down, energy budget; rolling
  acceleration, rolling constraint, slip friction, energy budget).

## Schedule rows (physlaw/schedule.py, version v14)
- Wheel: weights A .30, A0 .10, B .15, C .20, D 0, E .25; pushes 4–12 (A0 8–16); one-dimensional (dims = 1); A0 at rest.
- Incline: weights A .30, A0 .10, B 0, C .20, D 0, E .40 (B dropped, self-chosen: its 1–4-tick pulses are mostly below the
  reachable floor); pushes 4–12 (A0 8–16); A0 at rest. New `AmplitudeRule.axis_aligned`: each segment pushes one axis only
  (x or y with probability ½, sign ±½, |u| ~ U[floor(L), 0.5]); a mixed 2-D action cancels along one direction while the
  cylinder rolls (figure 7 of the project folder), so no 2-D floor exists.
- Floors (tools/v14_rotation_calibrate.py calibrate; σ 1.21 px, 100 % of 500 draws ≥ 3σ at the end-point corner(s), ×1.2, up to
  0.01; reference/physlaw/v14_rotation_calibration.json): wheel L 1 dropped, L 2 0.31 … L 32 0.02; incline L 1–3 dropped,
  L 4 0.42, 5 0.40, 6 0.32, 7 0.25, 8 0.20, 9 0.19, 10 0.16, 11 0.15, 12–13 0.11, 14 0.12, 15–23 0.07, 24–31 0.04, 32 0.03.
  Incline draws with an end stop inside the push window (at magnitude 0.5 or without the push) are not calibrated (26–87 %
  of the draws, rising with L): a conditional calibration, "100 %" holds for the draws without a stop; the acceptance judges
  the others and rejects a trajectory only when a segment is invisible. The end-point corners are an assumption (mu_s is not
  monotonic, Codex P3); `check` applies the registered floors on a mu_s grid (see review fix 1).
- Settle (t_line p75–p90, the projectile measure): wheel 6–10, incline 8–17.

## Dataset path
- `core.ORDER` / `IMPLEMENTED` / `V14_SYSTEMS` / `V14_ROTATION`; `datasets.SYSTEMS` positions 24–25; `systems.REGISTRY`;
  `time_index.PROTOCOLS` (V14 protocol); `textbook` catalog rows (system "rotation", order 5, scenes 1–2); spec=4 only.
- `v14_dataset._points`: acceptance judges `visible_points` when a model has them (rotation scenes), else body positions.
- `LawExamAdapter(name, spec=None)`: spec-aware (v1.4-only scenes default to spec 4): setup / actions / horizon of the
  accepted generation; `law_quantities(readout, params, setup)`.
- `tools/encode_v7.py`: rotation_scenes.py joins the hashed physlaw sources.

## Acceptance (ids 0–1999 per mode; summarize)
Wheel: 0 / 0 / 4 rejected of 2000 (train / combo / extrap). Incline (after review fix 1): 19 / 14 / 42 rejected (0.94 / 0.70 /
2.06 %; the extrap share is above the 1 % alarm), no cell alarm (worst cell extrap m/q4 4.7 %), no integrator refusal; every
invisible segment has an end stop in its judged window (push + 16 ticks); 7 extrap attempts are rejected for angle aliasing.
The alarm is an engineering threshold; it is reported, not waived.

## Tests
`tests/test_v14_rotation.py` (42, 46 after review fix 1): registration, closed form vs RK4, τ = Iα, spin-down, incline vs an independent fine-step
reference, rolling acceleration g sin a / (1 + β), slip threshold, kinetic slip, bounce with contact angular momentum, stop
contact / leaving, energy budget and bitwise continuation, rolling constraint, violations after t_v, rendering (coefficients
not drawn, marker centroid within 1 px), rows and recorded calibration, dataset frames, attempt 0, adapter. Updated for the
larger registry: test_v14_integ_law_spec4, test_s23b_register, test_dset1_physlaw, DATASET.md coverage table
(tools/knob_coverage.py --write). Deliberate breakage: `V14_ROTATION_mutations.py`.

## Review fix 1 (Codex V14-rotation, 2026-12-20: 1 P1, 1 P2, 2 P3)
- P1 angle aliasing: extrap id 33 turned by 3.58 rad in one tick, read back from the marker as −2.70 rad/tick. New
  `_Rotational.inadmissible` (frame-to-frame rotation step above `ANGLE_STEP_MAX` = 2π/3, self-chosen: one spoke spacing, π/3
  below the marker limit, ~5× the step readout noise); `v14_dataset.accept_generic` rejects such an attempt (fail entry
  (tick, tick + 1, step, "angle_step"), counted under reasons). Ids 0–1999 attempt 0: train 0, combo 0, extrap 7 above 2π/3
  (wheel, attempt 0: max 0.55 / 0.72 / 0.31 rad for train / combo / extrap; corrected after the fix-1 re-review). Train and combo acceptance unchanged; extrap 35 → 42 rejected (1.72 → 2.06 %), no cell alarm.
- P2 tangential stop arrival: at the start of a phase with `stop == REST`, a centre within `BOUND_TOL` (1e-9 px) of a stop face
  that moves into it, or rests there (v = 0) and accelerates into it, is a zero-time impact / contact (same elastic / plastic
  rule). Trajectories of ids 0–1499 × train / extrap × attempts 0–1 are bit-identical to 81c071a (none reached this state).
- P3 calibration wording: the stop exclusion is a conditional calibration and the corners an assumption (docstrings, this doc);
  `tools/v14_rotation_calibrate.py check`: registered incline floors on a 7-point log grid of mu_s (beta 1, m 2), 200 fresh
  draws per point and length L 4–32: 36349 pass, 4251 stop (an end stop in the window at the floor magnitude), 0 fail.
- P3 adapter: the default spec of v1.4-only scenes is applied before the worlds check (`worlds` with an implicit spec=4 refused).
- Tests: 4 new (tangential arrival at both stops, aliasing never accepted and id 33 regenerated, worlds refused): 46 passed.
  No deliberate breakage for review fixes (project rule).

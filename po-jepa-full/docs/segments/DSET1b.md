# DSET1b: coefficient readout of M1 and M2 (simulator fit over the registered context)

Basis: spec v1.2, cards M1 and M2 ("longer context and trajectory") and §3.8 (decided 2026-12-16 16:21 UTC: on M1, M2 and M3 every model sees 32 ticks before it predicts). This replaces the 15:40 UTC rule "read the whole 32-tick trajectory". Built on DSET1 (PR #83), branch `dset1b-fit-readout`.

Level: implemented, CPU-verified (cloud container). The numbers of the trial scan are a trial, not the formal scan; no certification record was written.

## 1. The readout

- What is read: the registered context, K = 32 transitions. Raw frames I_{t0-33} .. I_{t0} of a pair-encoded system (34 frames); actions u_{t0-32} .. u_{t0-1} are given, u_{t0-33} is not. Main trajectories have 64 ticks, registered starts {32, 38, 44, 50, 56}, every id is read at two of them.
- The estimator gets three things only: positions with f = 2.3 px noise per coordinate, the given actions, and the scene label (topology, body count, M2 action coupling).
- Unknowns: ln m_i of every body on stage; M1: ln k, gamma; M2: gamma, mu, mu_s/mu_k; positions and velocities at the first frame of the window; M1: the rest length of every spring; the action that is not given.
- Cost: 1/2 sum ((x_sim - x_obs)/f)^2 + 1/2 sum_c ((theta_c - mean_c)/sd_c)^2 + 1/2 |u_hidden|^2 / sd_u^2. Mean and sd of a coefficient are those of its training distribution (ln for log-uniform coefficients; the zero atom of gamma and mu is part of the distribution). sd_u = sqrt(0.8/12) (actions are zero 20 % of the time, else U[-0.5, 0.5]). No prior on positions, velocities or rest lengths.
- Bounds: gamma >= 0, mu >= 0, mu_s/mu_k >= 1, rest length >= 1 px, hidden action in [-0.5, 0.5].
- Starts: coefficients at the prior mean, mean - 1 sd and mean + 1 sd; the solution of least cost is returned. The start of the state comes from the observations only (first frame, first frame difference, time-averaged edge length).
- Each start is fitted on growing prefixes: the first 8 transitions, then 16, 32, then the whole window, each from the previous solution. Fitting the whole window at once gets trapped in wrong basins (before/after a wall bounce or a friction stop, several oscillation periods).
- Criterion unchanged: R² >= 0.6, the 95 % family-bootstrap interval must not straddle the line (straddling = "boundary"). Masses are judged only on windows whose given actions are not all zero; coordinates whose truth is NaN (e.g. masses under the M2 gravity coupling) are never judged.

## 2. Code

| Where | What |
|---|---|
| `src/po_jepa/physlaw/fit_readout.py` | `Scene` (scene label), `layout` (unknowns, bounds, prior), `window_actions` (actions of a window, NaN rows for actions not given), `FitModel` (batched forward model), `Problem` (residuals, numerical Jacobian, starts), `fit` (entry shared by all systems: start list, stage list; returns cost, chi2, dof), `estimate` (M1, M2) |
| `tools/physlaw_scan.py` | gate `I1a-fit` (not in the default gate list): windows `ctx8/16/24/32`, `traj`; `--horizon 64` simulates 64-tick main trajectories; per-scene and (M2) per-friction-bin report; combo / extrap judged separately; the readout a system declares (`LawModel.I1A_READOUT`, `ctx32` for M1 and M2) is written to the certification record as I1a-obs, the 8-tick probe result is kept under `context8_probe`; a declared readout that has not been scanned is recorded as pending |
| `tests/test_dset1b_fit_readout.py` | 28 tests |

`FitModel` does not call the reference simulator (pure Python; one fit would take minutes). It integrates the same equations and event maps in batch: RK4 with 8 steps per tick, wall and disc contact times from the cubic Hermite interpolant of the step, friction near v = 0 on recursively refined steps down to 1/512 tick with the reference stop rule. Its distance from the reference simulator at the true parameters is required to be < 0.01 px in the tests and is reported per window by the scanner (maximum 0.0095 px in the trial scan), far below f.

No leak: the estimator's signature has no setup, no true parameter and no true state. A test changes every hidden truth of a record with the observation unchanged and requires bit-identical estimates, and makes any call to setup, the parameter draw, the geometry or the reference simulator during the fit raise. Truth is used only by the two after-the-fact diagnostics (distance from the reference simulator, cost of the true parameters) and by the statistics and report strata.

One dependence on the action schedule: the prior of the action that is not given (`U_ZERO`, `U_PRIOR_SD`). It must follow any change of the commanded-action distribution.

## 3. Verification

- `tests/test_dset1b_fit_readout.py`: 28 passed; `tests/test_dset1_physlaw.py`: 56 passed, 1 skipped (same as before the change).
- Deliberate breaks: 15. The first round caught 13; the two misses (M1 drag sign, static-friction threshold using mu_k) each got a new test, after which all 15 are caught.
- The full regression is left to the integration batch.

## 4. Trial scan (not the formal scan)

64-tick trajectories, ids 0-299, two registered contexts each (600 windows), every coefficient and the start state unknown:

| System | Coordinate | R² (95 % CI) | Status |
|---|---|---|---|
| M1 | ln m0 | 0.85 (0.79-0.90) | pass |
| M1 | ln m1 | 0.70 (0.62-0.77) | pass |
| M1 | ln k | 0.75 (0.67-0.81) | pass |
| M1 | gamma | 0.95 (0.94-0.96) | pass |
| M2 | ln m0 | 0.71 (0.59-0.81) | boundary |
| M2 | ln m1 | 0.84 (0.76-0.89) | pass (136 windows only) |
| M2 | gamma | 0.70 (0.65-0.75) | pass |
| M2 | mu | 0.72 (0.65-0.77) | pass overall; within the friction bins R² is negative ((0, 0.2]: -0.04, > 0.2: -0.16): the overall value mostly separates "friction or none" |

3-4 % of the fits cost more than the true parameters (the optimiser missed). The formal scan and the certification records wait for 64-tick data, the registered starts and the final action schedule in the shared code.

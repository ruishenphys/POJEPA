# unequal_collisions: DSET1 scan (provisional f = 2.3 px; 2026-12-16)

- I0: pass
- I1a: FAIL
- I1b: FAIL
- I2: pass
- I3: pass
- I4: pass
- I6: FAIL
- I7: pass
- identifiable coordinates (I1a-obs by collision_fit and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I6 per coordinate: log_r1 pass (n=400), log_r2 pending (n=95), e pass (n=400), mu_t pending (n=99)

| coordinate | I1a-full R² | I1a-obs R² (95 % CI) | status | combo R² | extrap R² | I1b ends median / <f share | adjacent fifth |
|---|---|---|---|---|---|---|---|
| log_r1 | 0.98 | 0.77 (0.73–0.81) | pass | -2.03 (n=208) | 0.76 (n=108) | 11.5 / 0% | 2.6 |
| e | 0.92 | 0.26 (0.19–0.32) | fail | -1.77 (n=240) | -268.93 (n=90) | 5.5 / 8% | 1.1 |
| mu_t | 0.42 | -0.37 (-0.62–-0.18) | fail | -65.46 (n=32) | -65.58 (n=28) | 1.3 / 77% | 0.0 |

Protocol (spec v1.2): 64 ticks, registered context K = 32, scan starts [32, 38, 44, 50, 56], matched rollouts of 8 ticks; 400 training ids.

I1a-obs above is an interim reading: collision_fit on the 8 ticks around the first collision of the registered context (K = 32); the declared reading of spec v1.2, the simulator fit over the whole registered context (physlaw.fit_readout), is not in this scan; the generic raw-window regressors and the K = 4 / 16 variants are not run for long contexts.

I1a-CR design check (K=32,f=2.3; best-case R² of the Cramér–Rao bound with unknown initial state; >= 0.8 generate, 0.6–0.8 measure first, below: redesign):

| scene | coordinate | best-case R² | unidentifiable share | n | tier |
|---|---|---|---|---|---|
| two_disc | log_r1 | 0.98 | 0% | 232 | generate |
| two_disc | e | 0.92 | 0% | 232 | generate |
| all | log_r1 | 0.98 | 0% | 800 | generate |
| all | e | 0.91 | 0% | 800 | generate |
| all | mu_t | 0.68 | 26% | 198 | measure first |
| all | log_r2 | 0.98 | 0% | 55 | generate |
| three_disc | log_r1 | 0.98 | 0% | 190 | generate |
| three_disc | e | 0.90 | 0% | 190 | generate |
| three_disc | log_r2 | 0.98 | 0% | 55 | generate |
| spin_friction | log_r1 | 0.99 | 0% | 198 | generate |
| spin_friction | e | 0.95 | 0% | 198 | generate |
| spin_friction | mu_t | 0.68 | 26% | 198 | measure first |
| wall_return | log_r1 | 0.96 | 0% | 180 | generate |
| wall_return | e | 0.86 | 0% | 180 | generate |

Registered windows with a qualified collision in the context and a collision in the prediction, by whether the coefficients of the predicted collision were already revealed by a collision of the context:

| T | window | n | revealed | unrevealed |
|---|---|---|---|---|
| 8 | earlier | 400 | 13.8% | 12.0% |
| 8 | later | 400 | 7.5% | 1.5% |
| 16 | earlier | 400 | 19.5% | 13.5% |
| 16 | later | 80 | 18.8% | 1.2% |

## scene unequal_collisions/spin_friction (99 trajectories; mechanism ids unequal_collisions/spin_friction)

- I0 pass · I1b FAIL · I2 pass · I3 pass · I4 pass · I6 FAIL · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 100% (line 70 %: met), registered prediction windows with a collision 5%; all five starts: contexts 84%, predictions 11%; rate spread across coefficient quintiles 0.0 pp (line 10)
- identified, then used (prediction after a context with a collision; coefficient switched between the ends of its range): log_r1: depends in 6% of 240 windows, gap >= 5.06 px in 5%, median where it depends 19.9 px; e: depends in 3% of 240 windows, gap >= 5.06 px in 2%, median where it depends 7.6 px; mu_t: depends in 5% of 240 windows, gap >= 5.06 px in 0%, median where it depends 1.2 px
- registered windows with a collision in the context and another in the prediction: 5%
- I4 (T = 8): median 7.2 px, < f in 9%
- I7: per-tick displacement p95 11.2 px, worst corner > 16 px in 5.8% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.84 (0.80–0.87), n=198 | pass | — | — | 15.5 / 0% pass | pending |
| e | 0.36 (0.23–0.48), n=198 | fail | 0.17 (-0.23–0.48), n=58 | — | 6.9 / 4% pass | pending |
| mu_t | -0.37 (-0.62–-0.18), n=198 | fail | -65.46 (-114.44–-48.28), n=32 | — | 1.3 / 77% FAIL | pending |

## scene unequal_collisions/three_disc (95 trajectories; mechanism ids unequal_collisions/three_disc)

- I0 pass · I1b pass · I2 pass · I3 pass · I4 pass · I6 FAIL · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 100% (line 70 %: met), registered prediction windows with a collision 37%; all five starts: contexts 86%, predictions 34%; rate spread across coefficient quintiles 0.0 pp (line 10)
- identified, then used (prediction after a context with a collision; coefficient switched between the ends of its range): log_r1: depends in 17% of 240 windows, gap >= 5.06 px in 13%, median where it depends 11.2 px; log_r2: depends in 16% of 64 windows, gap >= 5.06 px in 12%, median where it depends 13.9 px; e: depends in 33% of 240 windows, gap >= 5.06 px in 17%, median where it depends 5.1 px
- registered windows with a collision in the context and another in the prediction: 37%
- I4 (T = 8): median 7.4 px, < f in 7%
- I7: per-tick displacement p95 10.7 px, worst corner > 16 px in 6.8% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.84 (0.78–0.88), n=190 | pass | -0.68 (-1.54–-0.01), n=54 | — | 11.6 / 0% pass | pending |
| e | 0.27 (0.06–0.41), n=190 | fail | -46.85 (-84.61–-29.81), n=54 | — | 5.4 / 6% pass | pending |

## scene unequal_collisions/two_disc (116 trajectories; mechanism ids unequal_collisions/two_disc)

- I0 pass · I1b pass · I2 pass · I3 pass · I4 pass · I6 FAIL · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 100% (line 70 %: met), registered prediction windows with a collision 4%; all five starts: contexts 84%, predictions 9%; rate spread across coefficient quintiles 0.0 pp (line 10)
- identified, then used (prediction after a context with a collision; coefficient switched between the ends of its range): log_r1: depends in 4% of 240 windows, gap >= 5.06 px in 4%, median where it depends 18.4 px; e: depends in 5% of 240 windows, gap >= 5.06 px in 2%, median where it depends 7.8 px
- registered windows with a collision in the context and another in the prediction: 4%
- I4 (T = 8): median 7.1 px, < f in 7%
- I7: per-tick displacement p95 10.2 px, worst corner > 16 px in 4.4% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.85 (0.80–0.88), n=232 | pass | -1.20 (-2.71–-0.45), n=68 | 0.82 (0.71–0.84), n=32 | 14.5 / 0% pass | pending |
| e | 0.34 (0.18–0.45), n=232 | fail | -31.30 (-42.54–-24.73), n=68 | -278.93 (-527.31–-196.04), n=36 | 6.7 / 3% pass | pending |

## scene unequal_collisions/wall_return (90 trajectories; mechanism ids unequal_collisions/wall_return)

- I0 pass · I1b FAIL · I2 pass · I3 pass · I4 pass · I6 FAIL · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): none; distinct terms [] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 100% (line 70 %: met), registered prediction windows with a collision 28%; all five starts: contexts 81%, predictions 31%; rate spread across coefficient quintiles 0.0 pp (line 10)
- identified, then used (prediction after a context with a collision; coefficient switched between the ends of its range): log_r1: depends in 23% of 240 windows, gap >= 5.06 px in 20%, median where it depends 17.8 px; e: depends in 32% of 240 windows, gap >= 5.06 px in 16%, median where it depends 5.2 px
- registered windows with a collision in the context and another in the prediction: 28%
- I4 (T = 8): median 7.4 px, < f in 7%
- I7: per-tick displacement p95 9.3 px, worst corner > 16 px in 0.0% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.54 (0.38–0.64), n=180 | boundary | -4.72 (-8.77–-3.06), n=60 | 0.64 (0.49–0.70), n=36 | 6.6 / 2% pass | pending |
| e | -0.08 (-0.32–0.06), n=180 | fail | -41.58 (-65.48–-30.50), n=60 | — | 3.3 / 22% FAIL | pending |

## information bound per event context (Cramér–Rao, window state unknown): best-case R²

| scene | coordinate | K=32,f=2.3 | first column pooled over 2 / 4 contexts of one world |
|---|---|---|---|
| unequal_collisions/two_disc | log_r1 | 0.98 | 0.99 / 0.99 |
| unequal_collisions/two_disc | e | 0.92 | 0.95 / 0.97 |
| all | log_r1 | 0.98 | 0.99 / 0.99 |
| all | e | 0.91 | 0.95 / 0.97 |
| all | mu_t | 0.68 | 0.70 / 0.72 |
| all | log_r2 | 0.98 | 0.99 / 0.99 |
| unequal_collisions/three_disc | log_r1 | 0.98 | 0.99 / 1.00 |
| unequal_collisions/three_disc | e | 0.90 | 0.94 / 0.97 |
| unequal_collisions/three_disc | log_r2 | 0.98 | 0.99 / 0.99 |
| unequal_collisions/spin_friction | log_r1 | 0.99 | 0.99 / 1.00 |
| unequal_collisions/spin_friction | e | 0.95 | 0.97 / 0.99 |
| unequal_collisions/spin_friction | mu_t | 0.68 | 0.70 / 0.72 |
| unequal_collisions/wall_return | log_r1 | 0.96 | 0.98 / 0.99 |
| unequal_collisions/wall_return | e | 0.86 | 0.91 / 0.95 |

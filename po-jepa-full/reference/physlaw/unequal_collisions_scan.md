# unequal_collisions: DSET1 scan (provisional f = 2.3 px; 2026-12-16)

- I0: pass
- I1a: FAIL
- I1b: FAIL
- I2: FAIL
- I3: pass
- I4: pass
- I6: pass
- I7: pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I6 per coordinate: log_r1 pass (n=1600), log_r2 pass (n=390), e pass (n=1600), mu_t pass (n=405)

| coordinate | I1a-full R² | I1a-obs R² (95 % CI) | status | combo R² | extrap R² | I1b ends median / <f share | adjacent fifth |
|---|---|---|---|---|---|---|---|
| log_r1 | 0.93 | 0.72 (0.69–0.74) | pass | -2.07 (n=259) | 0.69 (n=127) | 10.9 / 3% | 2.5 |
| log_r2 | 0.67 | 0.26 (0.14–0.37) | fail | — | 0.18 (n=17) | 2.8 / 43% | 0.6 |
| e | 0.84 | 0.35 (0.30–0.38) | fail | -1.39 (n=300) | -185.61 (n=122) | 5.8 / 13% | 1.2 |
| mu_t | 0.66 | -0.03 (-0.12–0.06) | fail | -56.46 (n=41) | -56.02 (n=27) | 0.9 / 70% | 0.0 |

## scene unequal_collisions/spin_friction (405 trajectories; mechanism ids unequal_collisions/spin_friction)

- I0 pass · I1b FAIL · I2 FAIL · I3 pass · I4 pass · I6 pass · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 50% (line 70 %: NOT met), registered prediction windows with a collision 52%; all five starts: contexts 38%, predictions 40%; rate spread across coefficient quintiles 0.0 pp (line 10)
- identified, then used (prediction after a context with a collision; coefficient switched between the ends of its range): log_r1: depends in 5% of 120 windows, gap >= 5.06 px in 5%, median where it depends 23.3 px; e: depends in 4% of 120 windows, gap >= 5.06 px in 2%, median where it depends 9.4 px; mu_t: depends in 2% of 120 windows, gap >= 5.06 px in 0%, median where it depends 3.7 px
- registered windows with a collision in the context and another in the prediction: 2%
- I4 (T = 8): median 7.5 px, < f in 8%
- I7: per-tick displacement p95 10.9 px, worst corner > 16 px in 5.9% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.81 (0.78–0.84), n=405 | pass | -1.26 (-3.28–-0.37), n=31 | — | 12.9 / 3% pass | pass |
| e | 0.45 (0.38–0.52), n=405 | fail | 0.29 (0.09–0.45), n=72 | — | 5.9 / 17% pass | pass |
| mu_t | -0.03 (-0.12–0.06), n=405 | fail | -56.46 (-87.20–-41.88), n=41 | — | 0.9 / 70% FAIL | pass |

## scene unequal_collisions/three_disc (390 trajectories; mechanism ids unequal_collisions/three_disc)

- I0 pass · I1b FAIL · I2 FAIL · I3 pass · I4 pass · I6 pass · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 50% (line 70 %: NOT met), registered prediction windows with a collision 58%; all five starts: contexts 43%, predictions 49%; rate spread across coefficient quintiles 0.0 pp (line 10)
- identified, then used (prediction after a context with a collision; coefficient switched between the ends of its range): log_r1: depends in 13% of 120 windows, gap >= 5.06 px in 10%, median where it depends 10.0 px; log_r2: depends in 20% of 80 windows, gap >= 5.06 px in 14%, median where it depends 10.5 px; e: depends in 24% of 120 windows, gap >= 5.06 px in 12%, median where it depends 4.7 px
- registered windows with a collision in the context and another in the prediction: 8%
- I4 (T = 8): median 7.5 px, < f in 8%
- I7: per-tick displacement p95 11.1 px, worst corner > 16 px in 6.1% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.70 (0.64–0.75), n=390 | pass | -1.55 (-2.88–-0.98), n=74 | — | 12.3 / 6% pass | pass |
| log_r2 | 0.26 (0.14–0.37), n=263 | fail | — | — | 2.8 / 43% FAIL | pass |
| e | 0.32 (0.23–0.40), n=390 | fail | -32.68 (-42.84–-27.20), n=74 | — | 5.6 / 21% FAIL | pass |

## scene unequal_collisions/two_disc (425 trajectories; mechanism ids unequal_collisions/two_disc)

- I0 pass · I1b pass · I2 FAIL · I3 pass · I4 pass · I6 pass · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 50% (line 70 %: NOT met), registered prediction windows with a collision 52%; all five starts: contexts 38%, predictions 39%; rate spread across coefficient quintiles 0.0 pp (line 10)
- identified, then used (prediction after a context with a collision; coefficient switched between the ends of its range): log_r1: depends in 8% of 120 windows, gap >= 5.06 px in 6%, median where it depends 30.6 px; e: depends in 5% of 120 windows, gap >= 5.06 px in 2%, median where it depends 3.0 px
- registered windows with a collision in the context and another in the prediction: 2%
- I4 (T = 8): median 7.6 px, < f in 8%
- I7: per-tick displacement p95 10.8 px, worst corner > 16 px in 4.7% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.81 (0.78–0.84), n=425 | pass | -1.24 (-2.51–-0.54), n=82 | 0.79 (0.75–0.82), n=37 | 12.9 / 10% pass | pass |
| e | 0.42 (0.32–0.50), n=425 | fail | -31.80 (-41.57–-24.63), n=82 | -198.13 (-304.45–-135.13), n=45 | 6.5 / 13% pass | pass |

## scene unequal_collisions/wall_return (380 trajectories; mechanism ids unequal_collisions/wall_return)

- I0 pass · I1b FAIL · I2 FAIL · I3 pass · I4 pass · I6 pass · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): none; distinct terms [] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 50% (line 70 %: NOT met), registered prediction windows with a collision 23%; all five starts: contexts 35%, predictions 26%; rate spread across coefficient quintiles 0.0 pp (line 10)
- identified, then used (prediction after a context with a collision; coefficient switched between the ends of its range): log_r1: depends in 39% of 120 windows, gap >= 5.06 px in 31%, median where it depends 12.0 px; e: depends in 45% of 120 windows, gap >= 5.06 px in 28%, median where it depends 6.5 px
- registered windows with a collision in the context and another in the prediction: 19%
- I4 (T = 8): median 7.4 px, < f in 7%
- I7: per-tick displacement p95 9.0 px, worst corner > 16 px in 0.0% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.53 (0.45–0.59), n=380 | fail | -4.23 (-6.20–-2.94), n=72 | 0.52 (0.38–0.60), n=43 | 7.6 / 19% pass | pass |
| e | 0.15 (0.05–0.24), n=380 | fail | -43.04 (-54.16–-36.05), n=72 | — | 3.8 / 22% FAIL | pass |

## information bound per event context (Cramér–Rao, window state unknown): best-case R²

| scene | coordinate | K=8,f=2.3 | K=16,f=2.3 | K=8,f=1.0 | K=8 pooled over 2 / 4 contexts of one world |
|---|---|---|---|---|---|
| unequal_collisions/two_disc | log_r1 | 0.86 | 0.95 | 0.96 | 0.92 / 0.95 |
| unequal_collisions/two_disc | e | 0.56 | 0.82 | 0.84 | 0.70 / 0.81 |
| unequal_collisions/three_disc | log_r1 | 0.87 | 0.97 | 0.97 | 0.92 / 0.96 |
| unequal_collisions/three_disc | log_r2 | 0.61 | 0.76 | 0.83 | 0.71 / 0.80 |
| unequal_collisions/three_disc | e | 0.59 | 0.85 | 0.86 | 0.72 / 0.83 |
| unequal_collisions/spin_friction | log_r1 | 0.92 | 0.98 | 0.98 | 0.95 / 0.97 |
| unequal_collisions/spin_friction | e | 0.73 | 0.90 | 0.92 | 0.83 / 0.90 |
| unequal_collisions/spin_friction | mu_t | 0.65 | 0.86 | 0.88 | 0.76 / 0.85 |
| unequal_collisions/wall_return | log_r1 | 0.81 | 0.93 | 0.95 | 0.88 / 0.93 |
| unequal_collisions/wall_return | e | 0.53 | 0.79 | 0.83 | 0.67 / 0.79 |

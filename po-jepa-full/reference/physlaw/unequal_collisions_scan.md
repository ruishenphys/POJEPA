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
- I6 per coordinate: log_r1 pass (n=1600), log_r2 pass (n=526), e pass (n=1600), mu_t pass (n=534)

| coordinate | I1a-full R² | I1a-obs R² (95 % CI) | status | combo R² | extrap R² | I1b ends median / <f share | adjacent fifth |
|---|---|---|---|---|---|---|---|
| log_r1 | 0.95 | 0.79 (0.77–0.81) | pass | -0.95 (n=257) | 0.76 (n=120) | 13.4 / 3% | 2.7 |
| log_r2 | 0.74 | 0.28 (0.17–0.38) | fail | — | 0.09 (n=27) | 4.0 / 30% | 0.8 |
| e | 0.90 | 0.44 (0.39–0.48) | fail | -0.94 (n=300) | -173.28 (n=111) | 5.0 / 15% | 1.1 |
| mu_t | 0.64 | 0.03 (-0.06–0.10) | fail | -50.47 (n=43) | -48.15 (n=32) | 0.9 / 74% | 0.0 |

## scene unequal_collisions/spin_friction (534 trajectories; mechanism ids unequal_collisions/spin_friction)

- I0 pass · I1b FAIL · I2 FAIL · I3 pass · I4 pass · I6 pass · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 50% (line 70 %: NOT met), registered prediction windows with a collision 52%; all five starts: contexts 39%, predictions 39%; rate spread across coefficient quintiles 7.7 pp (line 10)
- I4 (T = 8): median 7.6 px, < f in 8%
- I7: per-tick displacement p95 10.4 px, worst corner > 16 px in 4.2% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.80 (0.76–0.83), n=534 | pass | -1.22 (-2.33–-0.56), n=56 | 0.77 (0.70–0.80), n=45 | 9.4 / 9% pass | pass |
| e | 0.47 (0.39–0.55), n=534 | fail | 0.40 (0.22–0.52), n=99 | — | 5.0 / 19% FAIL | pass |
| mu_t | 0.03 (-0.06–0.10), n=534 | fail | -50.47 (-68.73–-38.70), n=43 | -48.15 (-77.58–-34.11), n=32 | 0.9 / 74% FAIL | pass |

## scene unequal_collisions/three_disc (526 trajectories; mechanism ids unequal_collisions/three_disc)

- I0 pass · I1b FAIL · I2 FAIL · I3 pass · I4 pass · I6 pass · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 50% (line 70 %: NOT met), registered prediction windows with a collision 59%; all five starts: contexts 42%, predictions 50%; rate spread across coefficient quintiles 3.8 pp (line 10)
- I4 (T = 8): median 7.5 px, < f in 7%
- I7: per-tick displacement p95 11.5 px, worst corner > 16 px in 7.8% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.77 (0.73–0.81), n=526 | pass | -0.81 (-1.56–-0.28), n=103 | 0.76 (0.68–0.80), n=34 | 13.8 / 3% pass | pass |
| log_r2 | 0.28 (0.17–0.38), n=362 | fail | — | — | 4.0 / 30% FAIL | pass |
| e | 0.37 (0.30–0.43), n=526 | fail | -34.59 (-43.53–-28.69), n=103 | -161.90 (-236.12–-122.37), n=32 | 6.0 / 14% pass | pass |

## scene unequal_collisions/two_disc (540 trajectories; mechanism ids unequal_collisions/two_disc)

- I0 pass · I1b pass · I2 FAIL · I3 pass · I4 pass · I6 pass · I7 pass
- identifiable coordinates (I1a-obs and I1b both pass): log_r1; distinct terms ['inertia'] -> spec §3.1 needs >= 2: NOT met
- I2: registered contexts with a collision 50% (line 70 %: NOT met), registered prediction windows with a collision 52%; all five starts: contexts 38%, predictions 39%; rate spread across coefficient quintiles 0.9 pp (line 10)
- I4 (T = 8): median 7.7 px, < f in 8%
- I7: per-tick displacement p95 10.6 px, worst corner > 16 px in 5.1% of ticks

| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |
|---|---|---|---|---|---|---|
| log_r1 | 0.80 (0.75–0.83), n=540 | pass | -0.98 (-2.01–-0.33), n=98 | 0.75 (0.65–0.80), n=41 | 12.9 / 6% pass | pass |
| e | 0.47 (0.40–0.54), n=540 | fail | -29.03 (-36.99–-23.32), n=98 | -198.93 (-296.66–-153.81), n=57 | 6.5 / 13% pass | pass |

## information bound per event context (Cramér–Rao, window state unknown): best-case R²

| scene | coordinate | K=8,f=2.3 | K=16,f=2.3 | K=8,f=1.0 | K=8 pooled over 2 / 4 contexts of one world |
|---|---|---|---|---|---|
| unequal_collisions/two_disc | log_r1 | 0.86 | 0.95 | 0.96 | 0.92 / 0.95 |
| unequal_collisions/two_disc | e | 0.55 | 0.82 | 0.84 | 0.69 / 0.80 |
| unequal_collisions/three_disc | log_r1 | 0.86 | 0.97 | 0.97 | 0.92 / 0.96 |
| unequal_collisions/three_disc | log_r2 | 0.55 | 0.72 | 0.79 | 0.66 / 0.75 |
| unequal_collisions/three_disc | e | 0.65 | 0.88 | 0.89 | 0.78 / 0.86 |
| unequal_collisions/spin_friction | log_r1 | 0.92 | 0.98 | 0.98 | 0.96 / 0.98 |
| unequal_collisions/spin_friction | e | 0.70 | 0.88 | 0.91 | 0.81 / 0.88 |
| unequal_collisions/spin_friction | mu_t | 0.68 | 0.87 | 0.88 | 0.77 / 0.85 |

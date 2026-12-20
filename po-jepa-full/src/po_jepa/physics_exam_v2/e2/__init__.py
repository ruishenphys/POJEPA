"""Physics exam v2, stage E2: the measurement chain (preregistration v2.0 sections 12.2-12.4 and 14; four-systems
supplementary preregistration t3 sections 1.4, 2, 3, 4, 5.3; amendment log 1-7).

Modules
- scenes:    scene codes of the judgement units (K1..R2, plus the Stage 1 double well / pendulum and the C4 pinball) ->
             generator, dataset string, per-trajectory truth (positions in pixels, actions, events, contacts), continuation
             from a true state with other actions, rendering of states and of predicted coordinates (with the admissible
             projection of addendum section 1).
- bank:      intervention action bank per (system, visible group), its sha256, and the donor assignment rule.
- windows:   the frozen window table (legal starts, earliest usable start, QA2 eligibility, donor, true endpoints of both
             branches, denominators, QA1coll collision flag, system-O contact flag, resolvability filter).
- errors:    per-window errors and per-trajectory cluster sums (ratio of sums D).
- readers:   R1 (dual ridge on LayerNorm-ed tokens, runtime.state_readout), R2 candidates (kNN, two-layer MLP), routing by
             visible group from the context frames only, sigma on held-out frames, R2 qualification.
- obsmodel:  observation model of R1 residuals (position bins, AR(1), Student-t innovations, spectral radius <= 0.95).
- shortcuts: N0 static, N1 action-blind, N2 equation-last-3-ticks, N3 constant velocity, N4 per-trajectory ARX, N5 pooled ARX.
- reference: SAR (annealed SMC over the latent state at the context start and the coefficients) and the known-form
             classical fit (bounded least squares, three initialisations).
- slots:     assembly of certify.SlotInput per headline slot (V1b minimum signal, V1c robustness, R2 flag) and the per-scene
             descriptive records.
- audit:     assignment audit (gradient-boosted classifier on the assigned u', eligibility and donor index).

Every number that is a registered constant lives in `constants`; smoke runs pass `Budget.smoke()` and are marked so they
can never enter a certification record.
"""

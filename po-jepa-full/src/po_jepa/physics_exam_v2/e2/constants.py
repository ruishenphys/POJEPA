"""Registered constants of the measurement chain, with their source. [自定] marks a default this stage chose where the
preregistrations leave a gap; each one is listed again in docs/segments/E2.md."""
from dataclasses import dataclass, replace

# —— windows (PR 12.2, supplementary section 2) ——
CONTEXT = 32                                  # registered context: frames x_{s-32} .. x_s, actions u_{s-32} .. u_{s-1}
HORIZON = 64                                  # v1.4 trajectory length (ticks 0..64)
STARTS = {1: (32, 38, 44, 50, 56), 2: (32, 38, 44, 50, 56), 4: (32, 38, 44, 50, 56),
          8: (32, 38, 44, 50, 56), 16: (32, 38, 44), 32: (32,)}
HEADLINE_HORIZONS = (8, 16)
QA2_MIN_NONZERO_TICKS = 8                     # PR 12.2: context has >= 8 ticks with a non-zero action
QA2_MIN_ACTION_SUM = 1.2                      # ... and summed action norm >= 1.2
DONOR_MIN_MEAN_DIFF = .40                     # PR 12.2 / 14.8: mean per-tick ||u'_t - u_t|| >= 0.40 over the H future ticks
DONOR_SEED = 20261217                         # [自定] seed of the per-window bank order (one SeedSequence child per window)
BANK_SIZE = 1000                              # PR 12.2: 1000 sequences per (system, visible group)
BANK_IDS = range(13000, 14000)                # physlaw.experiments.BLOCKS["action_bank"]

# —— splits (supplementary 1.4; physlaw.experiments.BLOCKS) ——
VALIDATION_IDS = range(1600, 1800)
TEST_IDS = range(1800, 2000)
CERTIFICATION_IDS = range(12000, 12200)       # "exam_check" block: 200 per generator, never trained / selected / scored
OBS_FIT_IDS = range(0, 200)                   # [自定] observation-model fit subset (training split, fixed by id)
OBS_CHECK_IDS = range(200, 300)               # [自定] observation-model check subset
QUALIFICATION_IDS = range(300, 500)           # [自定] reader-qualification set (training split, disjoint from the above)

# —— resolvability (PR 14, supplementary 3.6) ——
K_SIGMA = 10.                                 # window kept iff ||d_w|| / sqrt(N_w) >= K sigma (per-body RMS, PI 12-17 12:05)

# —— QA1coll (supplementary 4.3; dataset r10 DG0) ——
COLLISION_DV = 3*2.3                          # effective disc-disc collision: change of relative normal velocity >= 3 f / tick

# —— readers (supplementary 3.3, addendum item 4) ——
R2_ORDER = ("registered", "knn", "mlp")
KNN_KS = (1, 3, 5, 9, 15)                     # [自定] k grid of the kNN reader, chosen by trajectory-fold CV in the fitting set
MLP_WIDTH = 256                               # [自定] registered width of the two-layer MLP reader
MLP_HOLDOUT = .2                              # [自定] share of fitting trajectories held out for early stopping
QUAL_TIER = .15                               # qualification: oracle pass probability at r = 0.15 ...
QUAL_ORACLE_MIN = .95                         # ... at least 0.95, at level 0.05 / k_S
MIN_SIGNAL_MAX = .10                          # V1b: reader error / true signal <= 0.10
ROBUST_MAX = .10                              # V1c: combined D under the two perturbations <= 0.10
ROBUST_REPS = 32                              # V1c: 32 perturbations per window and kind, fixed seed
ROBUST_SEED = 20261218                        # [自定]
SUBGROUP_MIN_WINDOWS = 20                     # supplementary 3.3 subgroup checks

# —— observation model (PR 12.3, addendum item 1) ——
OBS_BINS = 4                                  # [自定] position bins per axis (4 x 4 grid over the 256 px canvas)
OBS_RHO_MAX = .95                             # spectral radius of Phi <= 0.95

# —— SAR (protocol r3 2.2-2.7, supplementary 3.4) ——
SAR_PARTICLES = 384
SAR_ESS = .5                                  # adaptive tempering: next temperature keeps ESS >= 0.5 M
SAR_MH_STEPS = 2                              # [自定] MH moves per tempering stage
SAR_SEED = 20261219                           # [自定]

# —— known-form classical fit (supplementary 3.5) ——
KF_STARTS = 3                                 # prior mean + two prior draws
KF_MAX_ITER = 200
KF_SEED = 20261220                            # [自定]

# —— pooled ARX (N5) ——
ARX_ORDER = 2                                 # [自定] second-order ARX in each coordinate with the action as input
ARX_RIDGE_GRID = (1e-6, 1e-4, 1e-2, 1., 1e2)  # N5 penalty chosen on the validation split
REF_HORIZONS = HEADLINE_HORIZONS              # [自定] SAR / known-form / shortcuts only at the headline horizons
ROBUST_PCS = 64                               # [自定] principal directions of the validation features for V1c
ROBUST_SEED_KIND = {"isotropic": 1, "principal": 2}

# —— SAR prior budget (review E2-fix1 F4; PI decision 2026-12-20) ——
PRIOR_DRAWS_REGISTERED = 100_000              # registered prior KDE draws per (group, start)
PRIOR_DRAWS_DEVIATION = "registered-deviation-2026-12-20"   # PI decision 2026-12-20: 400 draws is a registered deviation
PRIOR_DRAWS_DEVIATION_DRAWS = 400             # ... the only other draw count a formal run accepts, and only with the tag


class PriorBudgetNotRegistered(ValueError):
    """A formal budget whose prior draw count is neither the registered 1e5 nor the declared 2026-12-20 deviation."""


@dataclass(frozen=True)
class Budget:
    """Sizes that the smoke profile shrinks. formal() is the registered size; smoke() can never enter a certification
    record (every output written under it carries "smoke": true and slots.build refuses to mix the two)."""
    particles: int = SAR_PARTICLES
    bank_size: int = BANK_SIZE
    robust_reps: int = ROBUST_REPS
    qual_draws: int = 2000
    qual_boot: int = 10000
    kf_max_iter: int = KF_MAX_ITER
    max_trajectories: int | None = None       # per generator and split; None = all registered ids
    ref_windows: int | None = None            # SAR / known-form windows per generator and split; None = all
    prior_draws: int = PRIOR_DRAWS_DEVIATION_DRAWS   # prior KDE draws per (group, start); registered 1e5; 400 only via
    prior_draws_deviation: str | None = PRIOR_DRAWS_DEVIATION  # ... this named deviation (prior_draws_record gate)
    obs_trajectories: int | None = None       # cap on the observation-model / ARX trajectories per generator
    k_sigma: float = K_SIGMA                  # smoke runs with the fake encoder may lower it (recorded); formal: K_SIGMA
    smoke: bool = False

    @classmethod
    def formal(cls):
        return cls()

    @classmethod
    def smoke_profile(cls, trajectories: int = 6):
        return replace(cls(), particles=32, bank_size=64, robust_reps=4, qual_draws=40, qual_boot=200, kf_max_iter=30,
                       max_trajectories=trajectories, ref_windows=2, prior_draws=24,
                       obs_trajectories=trajectories, smoke=True)


def prior_draws_record(budget) -> dict:
    """Prior-budget gate (review E2-fix1 F4). A formal budget must use the registered 1e5 draws, or 400 draws together
    with prior_draws_deviation == PRIOR_DRAWS_DEVIATION (PI decision 2026-12-20); anything else raises
    PriorBudgetNotRegistered. A smoke budget may use any count. Returns the record that every output's stamp carries."""
    n, tag = int(budget.prior_draws), budget.prior_draws_deviation
    if not budget.smoke and n != PRIOR_DRAWS_REGISTERED and not (n == PRIOR_DRAWS_DEVIATION_DRAWS and
                                                                 tag == PRIOR_DRAWS_DEVIATION):
        raise PriorBudgetNotRegistered(
            f"prior_draws={n} (deviation tag {tag!r}) is neither the registered {PRIOR_DRAWS_REGISTERED} nor the declared "
            f"deviation {PRIOR_DRAWS_DEVIATION_DRAWS} with tag {PRIOR_DRAWS_DEVIATION!r}; a formal run refuses it")
    return {"draws": n, "registered": PRIOR_DRAWS_REGISTERED,
            "deviation": tag if n == PRIOR_DRAWS_DEVIATION_DRAWS else None, "smoke": bool(budget.smoke)}

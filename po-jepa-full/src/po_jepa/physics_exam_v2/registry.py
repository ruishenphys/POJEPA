"""Judgement units of the physics exam v2: their headline slots, Holm families, bootstrap streams and strata.

Two kinds of unit share one scoring core (judge.py, certify.py):

- Stage 1 main scenes (prereg v2.0 section 12; `kind="scene"`): double well and pendulum, each a unit of its own with
  QA1 / QA2 at H = 8 and 16. Both scenes form ONE Holm family per arm ("main"), exactly as E1 registered it: an arm run on
  both scenes has the 8-slot family, an arm run on the double well only has the 4 DW slots. Resampling: one multinomial
  matrix per scene from SeedSequence(20261215).spawn(number of scenes, sorted by name) (stats.scene_draws); one stratum.
  The double well is the 'additional unit' of the five-system Stage 1 (readiness inventory 2026-12-20 section 2): it is
  judged under the 12-16 rules and never enters a system family.

- Classical-mechanics systems (supplementary prereg t3 sections 1.1, 3.1, 4, 5.1, 6; amendment 6; `kind="system"`): K
  kinematics, N Newton's laws, C momentum and collisions, R rotation, O oscillations. A headline cell is
  (system, quantity, horizon) pooled over the system's registered training-scene mixture. Every system has QA1 and QA2 at
  H = 8 and H = 16; C adds QA1coll at H = 8 and H = 16 (section 4.3), so 4 + 4 + 6 + 4 + 4 = 22 headline slots. ONE Holm
  family per system (PI 2026-12-17 11:58 UTC, section 5.1). Bootstrap stream of system k: SeedSequence([20261215, k]) with
  k = 1, 2, 3, 4 for K, N, C, O (section 6) and k = 5 for R (amendment 6 item 2). Resampling is within the collapsed strata
  of the registered sampling design (section 1.4); the standard error is the stratified linearised one (section 6).

Scene codes follow the supplementary prereg table 1.1 (K1 ... O5) plus amendment 6 (R1, R2). C4 pinball is trained in C
but is NOT part of the pooled C cells (PI card 3, 2026-12-17 12:06 UTC): it is listed in `descriptive_scenes` and is
reported per scene only. The generator / dataset-string mapping of each scene code lives with the measurement chain (E2);
this module only needs the codes.

Slot order (fixed; it is the Holm tie order and the tier-selection preference order of section 5.2): units in registry
order, then quantity (QA1, QA2, QA1coll), then horizon (8, 16), i.e. the order of section 5.1.

Strata (section 1.4). A trajectory's stratum label is a string whose part before the first '/' is its training-scene code
('K1', or 'C2/graph3' for a finer registered stratum). Registered stratum order [self-chosen, E3 2026-12-20]: by the
scene's position in the unit's scene list, then by the label string. Collapsing (applied once to the registered
allocation, never to observed data): walk the strata in that order within each scene; a stratum with fewer than 10
registered trajectories is merged with the next one, or with the previous one if it is last; repeat until every stratum
has at least 10. Strata never merge across scenes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED = 20261215                      # prereg 12.5 / supplementary section 6
N_PER_SCENE = 200                    # test trajectories per training scene (supplementary section 1.4)
MIN_STRATUM = 10                     # collapsing rule (supplementary section 1.4)
HORIZONS = (8, 16)
QUANTITY_ORDER = ("QA1", "QA2", "QA1coll")


@dataclass(frozen=True)
class Unit:
    name: str                       # slot prefix: 'double_well', 'K', ...
    kind: str                       # 'scene' (Stage 1 main scene) or 'system'
    scenes: tuple                   # scene codes pooled in the headline cells (a 'scene' unit pools itself)
    quantities: tuple               # headline quantities
    family: str                     # Holm family id: units sharing it form one family per arm / comparison
    stream: int | None = None       # system bootstrap stream k (SeedSequence([SEED, k])); None for Stage 1 scenes
    descriptive_scenes: tuple = ()  # trained in the system but reported per scene only
    title: str = ""

    @property
    def n_test(self):
        """Registered number of test trajectories in the pooled cells."""
        return N_PER_SCENE*len(self.scenes)


UNITS = {u.name: u for u in (
    Unit("double_well", "scene", ("double_well",), ("QA1", "QA2"), "main", title="double well (Stage 1 main scene)"),
    Unit("pendulum", "scene", ("pendulum",), ("QA1", "QA2"), "main", title="pendulum (Stage 1 main scene)"),
    Unit("K", "system", ("K1", "K2", "K3"), ("QA1", "QA2"), "K", 1, title="kinematics"),
    Unit("N", "system", ("N1", "N2", "N3"), ("QA1", "QA2"), "N", 2, title="Newton's laws"),
    Unit("C", "system", ("C1", "C2", "C3", "C5"), ("QA1", "QA2", "QA1coll"), "C", 3, ("C4",),
         title="momentum and collisions"),
    Unit("R", "system", ("R1", "R2"), ("QA1", "QA2"), "R", 5, title="rotation"),
    Unit("O", "system", ("O1", "O2", "O3", "O4", "O5"), ("QA1", "QA2"), "O", 4, title="oscillations"),
)}
STAGE1_SCENES = ("double_well", "pendulum")
SYSTEMS = ("K", "N", "C", "R", "O")          # catalog order (amendment 6: R between C and O)
CONFIRMATORY_SEEDS = (1703, 1704, 1705)


def unit(name):
    try:
        return UNITS[name]
    except KeyError:
        raise ValueError(f"unknown judgement unit {name!r}; registered: {sorted(UNITS)}") from None


def slot_specs(names):
    """[(unit, quantity, horizon)] in the fixed order for the given unit names (order of the registry)."""
    names = set(names)
    for n in names:
        unit(n)
    out = []
    for u in UNITS.values():
        if u.name not in names:
            continue
        for q in QUANTITY_ORDER:
            if q not in u.quantities:
                continue
            for h in HORIZONS:
                out.append((u.name, q, h))
    return out


def scene_of_label(label):
    return str(label).split("/", 1)[0]


def stratum_order(u, labels):
    """Registered order of the distinct stratum labels of unit u (scene position, then label)."""
    labels = sorted({str(x) for x in labels})
    pos = {s: i for i, s in enumerate(u.scenes + u.descriptive_scenes)}
    bad = [x for x in labels if scene_of_label(x) not in pos]
    if bad:
        raise ValueError(f"{u.name}: strata {bad} are not scenes of the unit {u.scenes}")
    return sorted(labels, key=lambda x: (pos[scene_of_label(x)], x))


def collapse(allocation, order, minimum=MIN_STRATUM):
    """Collapsing rule of section 1.4 on a registered allocation {label: n_h}. Returns {label: collapsed index}
    (collapsed groups numbered 0.. in registered order). Strata of different scenes never merge."""
    groups = []
    for sc in dict.fromkeys(scene_of_label(x) for x in order):
        mine = [[x] for x in order if scene_of_label(x) == sc]
        changed = True
        while changed and len(mine) > 1:
            changed = False
            for i, g in enumerate(mine):
                if sum(allocation[x] for x in g) < minimum:
                    j = i + 1 if i + 1 < len(mine) else i - 1
                    a, b = sorted((i, j))
                    mine[a] = mine[a] + mine[b]
                    del mine[b]
                    changed = True
                    break
        groups.extend(mine)
    return {x: gi for gi, g in enumerate(groups) for x in g}


def strata_ids(u, labels):
    """Per-trajectory collapsed stratum index [n] for unit u, from the per-trajectory stratum labels [n] (the test set
    is the registered allocation). A Stage 1 scene unit has one stratum."""
    labels = np.asarray([str(x) for x in labels])
    if u.kind == "scene":
        return np.zeros(labels.shape[0], np.int64)
    order = stratum_order(u, labels)
    alloc = {x: int((labels == x).sum()) for x in order}
    cmap = collapse(alloc, order)
    return np.asarray([cmap[x] for x in labels], np.int64)


def stratified_counts(rng, strata, draws):
    """[draws, n] bootstrap counts: an independent multinomial resample of n_h clusters within each collapsed stratum,
    strata visited in increasing index (= registered order)."""
    strata = np.asarray(strata, np.int64)
    n = strata.shape[0]
    out = np.zeros((draws, n), np.int64)
    for h in np.unique(strata):
        idx = np.nonzero(strata == h)[0]
        out[:, idx] = rng.multinomial(idx.size, np.full(idx.size, 1./idx.size), size=draws)
    return out


def system_draws(u, strata, draws, seed=SEED):
    """Registered resampling counts of system u: SeedSequence([seed, k]) and stratified_counts."""
    if u.kind != "system":
        raise ValueError(f"{u.name} is not a system")
    rng = np.random.default_rng(np.random.SeedSequence([seed, u.stream]))
    return stratified_counts(rng, strata, draws)


# Names used by the Stage 1 v3 job table, the learning-curve and training stages (P2, P4, P6; 2026-12-20). The scoring
# core keeps its audited keys (A1-A4, A6; K/N/C/R/O); tools map at the boundary.
SYSTEM_ALIASES = {"kinematics": "K", "newton": "N", "collisions": "C", "rotation": "R", "vibration": "O",
                  "oscillations": "O", "double_well": "double_well", "pendulum": "pendulum"}
SYSTEM_DIRNAME = {"K": "kinematics", "N": "newton", "C": "collisions", "R": "rotation", "O": "vibration",
                  "double_well": "double_well", "pendulum": "pendulum"}
ARM_KEYS = {"lf_full": "A1", "lf_no_consistency": "A2", "tf": "A3", "tf_consistency": "A4", "tf_multires": "A5",
            "jepa_wm": "A6", "lf_inv_dg": "A7", "dino_wm": "dino_wm"}
ARM_NAMES = {v: k for k, v in ARM_KEYS.items()}


def unit_name(name):
    """Unit key from a unit key or a job-table system name ('kinematics' -> 'K')."""
    if name in UNITS:
        return name
    if name in SYSTEM_ALIASES:
        return SYSTEM_ALIASES[name]
    raise ValueError(f"unknown system {name!r}")


def arm_key(name):
    """Scoring-core arm key from a key or a job-table arm name ('lf_full' -> 'A1')."""
    if name in ARM_NAMES:
        return name
    if name in ARM_KEYS:
        return ARM_KEYS[name]
    raise ValueError(f"unknown arm {name!r}")

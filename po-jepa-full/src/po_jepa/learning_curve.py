"""LC1: training-set size per scene for the learning-curve pre-run (nested subsets and the frozen decision rule).

Source of the rule: task sheet `task-sheets/2026-12-17_learning-curve-prerun/2026-12-17_learning-curve-prerun_for-vastai.md`
(frozen copy at the design lock 2026-12-17T12:15Z: `unified-plan/stage-plan/design-lock/2026-12-17_learning-curve-task-sheet-frozen.md`)
section 5, frozen before any result. This module implements it literally; the constants below are that section's numbers
and are not configuration. Only the dataset layout (scene keys of each system, id ranges) is read from a layout file,
because dataset v1.4 has not frozen its scene identifiers yet.

Notation (per scene s and metric m, metrics are ratio-of-sums errors, lower is better):
  D_f        value at training fraction f (of the base training count, 1600), seed 2703
  delta      max(0.05 * D_100, 0.005, 2 * SE_boot(D_50 - D_100), |D_100(seed 2703) - D_100(seed 2704)|)
  add        some metric has D_50 - D_100 > delta
  reduce     smallest tested f with D_f' - D_100 <= delta / 2 for every metric and every tested f' >= f
  keep       otherwise (the 50 -> 100 gain lies in (delta/2, delta])
  block      some metric has D_f' - D_f > delta for tested f < f' (gets worse with more data): no reduction, reported
  confirm    one run at the final counts; every metric must satisfy D_final - D_100 <= delta, else the scene goes back
             to the next larger tested size

Ratio of sums: D = sum_i num_i / sum_i den_i over the validation trajectories i (each trajectory's numerator and
denominator are already summed over its windows by the evaluation). The bootstrap resamples trajectories (clusters)
with replacement, paired: the same resampled ids enter both runs of a difference.

LC2 (2026-12-20, P4 of the Stage 1 end-to-end plan): scene keys are the real v1.4 names. A one-scene generator's key is the
generator name (its own id space, training ids textbook.train_ids(n)); a scene inside a multi-scene generator (M1 oscillator_net,
M3 unequal_collisions draw the scene per trajectory) has the key "generator/scene" (scene = suffix of generator_scene_id). For
such a key the training subset is the first n training ids of the generator (0..1599, then 100000..) whose accepted trajectory
is that scene. Jerry 2026-12-20 01:06 UTC (option 丙): every scene of a multi-scene generator gets a full 1600 / 200 / 200,
so the scene's validation population holds as many ids as a one-scene validation range (len(layout.validation)): the scene's
first ids in the registered order 1600..1799 then the validation extension 200000.. (textbook.scene_ids; the registered table
configs/splits/multi_scene_ids.json). Each evaluation record lists the population per scene (validation_ids), the layout's
mixed_validation blocks bound it, and the bootstrap resamples that population. A layout may put the validation range above
base_train (smoke layouts with a small base count; v1.4 itself has base_train 1600 = validation start). A layout may also fix
the run configuration (run_config: arm, scale, updates); records with another configuration are refused (Codex LC2 P2).

Readings of the sheet that the sheet does not spell out (marked [reading] where used; flagged in the segment doc):
  R1 Add steps ("compared with D_100 by the same test"): the step from size a to the doubled size b uses
     delta_step = max(0.05 * D_b, 0.005, 2 * SE_boot(D_a - D_b), seed gap) and doubles again if D_a - D_b > delta_step
     for any metric. For the base step (a = 800, b = 1600) this is exactly the sheet's delta.
  R2 Once a scene is added it keeps at least 3200 ("gets 1600 more"); a step that does not improve stops the doubling
     but does not undo the earlier one.
  R3 A failed confirmation moves the scene to the next larger size tested for that scene (curve sizes plus add sizes
     run for it); a scene with no larger tested size keeps its count and is flagged.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

# ---- frozen constants of task sheet section 5 (do not change after results exist) ----
FRACTIONS = (0.125, 0.25, 0.5, 1.0)          # nested curve fractions of the base training count
ADD_MULTIPLIERS = (2, 4)                      # 200 % and 400 %; never beyond 400 %
CURVE_SEED = 2703
SEED_REFERENCE = 2704                         # second 100 % run, seed-noise term only
RELATIVE_TOLERANCE = 0.05
ABSOLUTE_TOLERANCE = 0.005                    # one tenth of the strictest exam tier r = 0.05
SE_MULTIPLIER = 2.0
BOOTSTRAP_B = 2000
REDUCE_SHARE = 0.5                            # reduction is held to delta / 2
METRICS = ("D_pos_T8", "D_pos_T16", "D_resp_T8", "D_resp_T16")
REQUIRED_METRICS = ("D_pos_T8", "D_pos_T16")  # D_resp only where the scene has eligible QA2 windows
FULL_VALIDATION_METRICS = REQUIRED_METRICS    # D_pos is defined on every validation trajectory
RUN_ROLES = ("curve", "add", "confirm")
EVAL_SCHEMA = "lc-eval/1"
DECISION_SCHEMA = "lc-decision/1"
LAYOUT_SCHEMA = "lc-layout/1"
SUBSET_SCHEMA = "lc-subset/1"
RULE_SOURCE = "task sheet 2026-12-17 learning-curve pre-run, section 5 (frozen before results)"


# ---------------------------------------------------------------- dataset layout (v1.4 interface, provisional) ----
@dataclass(frozen=True)
class Layout:
    """Per-scene id layout and the scene keys of each system. Every scene has its own id space:
    train 0..base_train-1, then validation, then test, extensions (added training trajectories) from extension_start."""
    base_train: int
    validation: range
    test: range
    extension_start: int
    systems: dict
    source: str = ""
    mixed_validation: tuple = None   # LC2: id blocks of a "generator/scene" population (default: the validation range)
    run_config: dict = None          # LC2: arm / scale / updates every record of this layout must carry (None: unchecked)

    def __post_init__(self):
        if type(self.base_train) is not int or self.base_train <= 0:
            raise ValueError("base_train must be a positive integer")
        for f in FRACTIONS:
            if not float(f*self.base_train).is_integer():
                raise ValueError(f"fraction {f} of base_train {self.base_train} is not a whole number of trajectories")
        if self.validation.step != 1 or self.test.step != 1 or len(self.validation) == 0 or len(self.test) == 0:
            raise ValueError("validation and test must be non-empty contiguous ranges")
        if self.validation.start < self.base_train or self.test.start != self.validation.stop:
            raise ValueError("layout must be train [0, base_train) below validation, then test right after validation")
        if type(self.extension_start) is not int:
            raise ValueError("extension_start must be an integer")
        if self.extension_start < self.test.stop:
            raise ValueError("extensions must be numbered after the test ids")
        if not self.systems:
            raise ValueError("layout has no systems")
        if self.mixed_validation is not None:
            if not self.mixed_validation or any(type(b) is not range or b.step != 1 or not len(b) for b in self.mixed_validation):
                raise ValueError("mixed_validation must be non-empty contiguous id blocks")
            if self.mixed_validation[0].start != self.validation.start:
                raise ValueError("mixed_validation must start at the validation range")
            blocks = sorted(self.mixed_validation, key=lambda b: b.start)
            if any(a.stop > b.start for a, b in zip(blocks, blocks[1:])):
                raise ValueError("mixed_validation blocks must not overlap")
        if self.run_config is not None and (not isinstance(self.run_config, dict) or
                                            not {"arm", "scale", "updates"} <= set(self.run_config)):
            raise ValueError("run_config must give arm, scale and updates")
        seen = set()
        for system, scenes in self.systems.items():
            if not scenes or len(set(scenes)) != len(scenes):
                raise ValueError(f"system {system!r} needs a non-empty list of distinct scene keys")
            if seen & set(scenes):
                raise ValueError(f"scene keys must be unique across systems: {sorted(seen & set(scenes))}")
            seen |= set(scenes)
            for scene in scenes:
                generator, sep, name = scene.partition("/")
                if not generator or (sep and (not name or "/" in name)):
                    raise ValueError(f"scene key {scene!r} must be 'generator' or 'generator/scene'")

    @staticmethod
    def is_mixed(scene: str) -> bool:
        """A key "generator/scene" names one scene of a multi-scene generator (its ids are filtered by scene)."""
        return "/" in scene

    def scenes(self, system: str) -> tuple:
        if not isinstance(system, str) or system not in self.systems:
            raise ValueError(f"unknown system {system!r}; layout has {sorted(self.systems)}")
        return tuple(self.systems[system])

    def allowed_counts(self) -> dict:
        """training count -> size label (fraction of the base count)."""
        out = {int(f*self.base_train): f for f in FRACTIONS}
        out.update({m*self.base_train: float(m) for m in ADD_MULTIPLIERS})
        return out

    def mixed_blocks(self) -> tuple:
        return (self.validation,) if self.mixed_validation is None else tuple(self.mixed_validation)

    def as_dict(self) -> dict:
        out = dict(schema=LAYOUT_SCHEMA, base_train=self.base_train,
                   validation=[self.validation.start, self.validation.stop], test=[self.test.start, self.test.stop],
                   extension_start=self.extension_start, systems={k: list(v) for k, v in self.systems.items()},
                   source=self.source)
        if self.mixed_validation is not None:
            out["mixed_validation"] = [[b.start, b.stop] for b in self.mixed_validation]
        if self.run_config is not None:
            out["run_config"] = dict(self.run_config)
        return out


def load_layout(path) -> Layout:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema") != LAYOUT_SCHEMA:
        raise ValueError(f"layout must be a JSON object with schema {LAYOUT_SCHEMA!r}")
    try:
        if not isinstance(raw["systems"], dict) or any(not isinstance(v, list) or not all(isinstance(x, str) for x in v)
                                                       for v in raw["systems"].values()):
            raise ValueError("layout systems must map system names to lists of scene keys")
        return Layout(base_train=raw["base_train"], validation=range(*raw["validation"]), test=range(*raw["test"]),
                      extension_start=raw["extension_start"], systems={k: tuple(v) for k, v in raw["systems"].items()},
                      source=str(raw.get("status", "")),
                      mixed_validation=None if raw.get("mixed_validation") is None
                      else tuple(range(*b) for b in raw["mixed_validation"]),
                      run_config=None if raw.get("run_config") is None else dict(raw["run_config"]))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed layout: {exc!r}") from exc


# ---------------------------------------------------------------- nested subsets ----
def count_for(size: float, layout: Layout) -> int:
    """Training count of a size label (a curve fraction or an add multiplier)."""
    for count, label in layout.allowed_counts().items():
        if label == size:
            return count
    raise ValueError(f"size {size} is not a tested size; allowed {sorted(layout.allowed_counts().values())}")


def train_id_ranges(count: int, layout: Layout) -> list:
    """Half-open id ranges of the first `count` training trajectories of one scene. Up to base_train this is the
    prefix 0..count-1 (nested: smaller subsets are prefixes of larger ones); beyond it the extensions from
    extension_start are appended, the base training ids stay included and validation / test ids are never used."""
    if type(count) is not int or count not in layout.allowed_counts():
        raise ValueError(f"training count must be one of {sorted(layout.allowed_counts())}, got {count!r}")
    if count <= layout.base_train:
        return [[0, count]]
    return [[0, layout.base_train], [layout.extension_start, layout.extension_start+count-layout.base_train]]


def train_ids(count: int, layout: Layout) -> tuple:
    return tuple(i for a, b in train_id_ranges(count, layout) for i in range(a, b))


def train_number_map(count: int, layout: Layout) -> list:
    """How people refer to the training trajectories (Jerry 2026-12-17 12:22 UTC, card A: wording only, the ids stay):
    "training #1..#count" counted from 1 in subset order. Each entry maps a block of numbers to its id range:
    {"numbers": [first, last], "ids": [start, stop)}; e.g. 3200 -> #1-#1600 = ids 0-1599, #1601-#3200 = ids
    100000-101599."""
    out, first = [], 1
    for a, b in train_id_ranges(count, layout):
        out.append(dict(numbers=[first, first+b-a-1], ids=[a, b]))
        first += b-a
    return out


def ids_sha256(ids) -> str:
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()


def subset_manifest(system: str, counts: dict, layout: Layout) -> dict:
    """Training subset of one system run: per scene the count, id ranges and the sha256 of the id list.
    `counts` must name every scene of the system exactly once."""
    scenes = layout.scenes(system)
    if set(counts) != set(scenes):
        raise ValueError(f"counts must name exactly the scenes of {system}: missing {sorted(set(scenes)-set(counts))}, "
                         f"unknown {sorted(set(counts)-set(scenes))}")
    out = {}
    for scene in scenes:
        ids = train_ids(counts[scene], layout)
        out[scene] = dict(count=counts[scene], size=layout.allowed_counts()[counts[scene]],
                          id_ranges=train_id_ranges(counts[scene], layout),
                          train_numbers=train_number_map(counts[scene], layout), ids_sha256=ids_sha256(ids))
    return dict(schema=SUBSET_SCHEMA, system=system, layout=layout.as_dict(), scenes=out)


def curve_counts(system: str, fraction: float, layout: Layout) -> dict:
    """Curve run: every scene of the system at the same fraction (the whole system shrinks together)."""
    if fraction not in FRACTIONS:
        raise ValueError(f"curve fraction must be one of {FRACTIONS}")
    return {s: count_for(fraction, layout) for s in layout.scenes(system)}


# ---------------------------------------------------------------- evaluation records ----
@dataclass(frozen=True)
class MetricData:
    ids: tuple
    numerator: np.ndarray
    denominator: np.ndarray

    @property
    def value(self) -> float:
        return float(self.numerator.sum()/self.denominator.sum())


@dataclass(frozen=True)
class Run:
    path: str
    system: str
    seed: int
    role: str
    counts: dict
    metrics: dict      # scene -> metric -> MetricData
    populations: dict = None   # LC2: scene -> validation ids of the scene (bootstrap population)

    @property
    def label(self) -> str:
        return f"{self.role}:seed{self.seed}:" + ",".join(f"{s}={self.counts[s]}" for s in sorted(self.counts))


def _metric(raw, where, layout, metric, population=None) -> MetricData:
    if not isinstance(raw, dict) or set(raw) != {"trajectory_ids", "numerator", "denominator"}:
        raise ValueError(f"{where}: needs exactly trajectory_ids, numerator, denominator")
    ids = raw["trajectory_ids"]
    if not ids or any(type(i) is not int for i in ids) or list(ids) != sorted(set(ids)):
        raise ValueError(f"{where}: trajectory_ids must be distinct integers in increasing order")
    population = tuple(layout.validation) if population is None else tuple(population)
    members = set(population)
    if any(i not in members for i in ids):
        raise ValueError(f"{where}: trajectory ids outside the scene's validation population")
    if metric in FULL_VALIDATION_METRICS and tuple(ids) != population:
        raise ValueError(f"{where}: {metric} must cover every validation trajectory of the scene")
    num = np.asarray(raw["numerator"], dtype=np.float64)
    den = np.asarray(raw["denominator"], dtype=np.float64)
    if num.shape != (len(ids),) or den.shape != (len(ids),):
        raise ValueError(f"{where}: numerator and denominator need one value per trajectory")
    if not (np.isfinite(num).all() and np.isfinite(den).all()) or (num < 0).any() or (den < 0).any():
        raise ValueError(f"{where}: numerator and denominator must be finite and non-negative")
    if den.sum() <= 0:
        raise ValueError(f"{where}: denominator sums to zero")
    return MetricData(tuple(ids), num, den)


def validate_run_spec(system, seed, role, counts, layout: Layout, where: str = "run") -> tuple:
    """LC2: the run rules of load_run (system, seed, role, per-scene counts) on their own, so lc_train_eval can refuse a
    run before training. Returns the scene keys of the system."""
    scenes = layout.scenes(system)
    if type(seed) is not int:
        raise ValueError(f"{where}: seed must be an integer")
    if role not in RUN_ROLES:
        raise ValueError(f"{where}: role must be one of {RUN_ROLES}")
    if not isinstance(counts, dict) or set(counts) != set(scenes):
        raise ValueError(f"{where}: scene_train_counts must name exactly the scenes of {system}")
    allowed = layout.allowed_counts()
    if any(type(c) is not int or c not in allowed for c in counts.values()):
        raise ValueError(f"{where}: training counts must be tested sizes {sorted(allowed)}")
    sizes = {allowed[c] for c in counts.values()}
    if role == "curve":
        if len(sizes) != 1 or next(iter(sizes)) not in FRACTIONS:
            raise ValueError(f"{where}: a curve run trains every scene at the same curve fraction")
        if seed != CURVE_SEED and not (seed == SEED_REFERENCE and sizes == {1.0}):
            raise ValueError(f"{where}: curve runs use seed {CURVE_SEED}; seed {SEED_REFERENCE} only at 100 %")
    elif role == "add":
        # rule 1: one system run per added scene, "with that scene at 200 % (others at their 100 %)"
        raised = [s for s in scenes if counts[s] != layout.base_train]
        if seed != CURVE_SEED or len(raised) != 1 or allowed[counts[raised[0]]] not in map(float, ADD_MULTIPLIERS):
            raise ValueError(f"{where}: an add run (seed {CURVE_SEED}) has exactly one scene at 200 % or 400 % "
                             "and every other scene at 100 %")
    elif seed != CURVE_SEED:
        raise ValueError(f"{where}: the confirmation run uses seed {CURVE_SEED}")
    return scenes


def load_run(path, layout: Layout) -> Run:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    where = str(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: an evaluation record must be a JSON object")
    if raw.get("schema") != EVAL_SCHEMA:
        raise ValueError(f"{where}: schema must be {EVAL_SCHEMA!r}")
    system, seed, role, counts = raw.get("system"), raw.get("seed"), raw.get("role"), raw.get("scene_train_counts")
    scenes = validate_run_spec(system, seed, role, counts, layout, where)
    metrics_raw = raw.get("scenes")
    if not isinstance(metrics_raw, dict) or set(metrics_raw) != set(scenes):
        raise ValueError(f"{where}: scenes must hold the metrics of exactly the scenes of {system}")
    if layout.run_config is not None:
        wrong = {k: raw.get(k) for k, v in layout.run_config.items() if raw.get(k) != v}
        if wrong:
            raise ValueError(f"{where}: run configuration {wrong} is not the layout's {layout.run_config}")
    populations = _populations(raw.get("validation_ids"), scenes, layout, where)
    metrics = {}
    for scene in scenes:
        block = metrics_raw[scene]
        if not isinstance(block, dict) or not set(REQUIRED_METRICS) <= set(block) or not set(block) <= set(METRICS):
            raise ValueError(f"{where}: scene {scene} needs {REQUIRED_METRICS} and only metrics from {METRICS}")
        resp = {m for m in block if m.startswith("D_resp")}
        if resp and resp != {"D_resp_T8", "D_resp_T16"}:
            raise ValueError(f"{where}: scene {scene} reports D_resp at both horizons or at neither")
        metrics[scene] = {m: _metric(block[m], f"{where} {scene} {m}", layout, m, populations[scene])
                          for m in METRICS if m in block}
    return Run(where, system, seed, role, dict(counts), metrics, populations)


def _populations(raw, scenes, layout, where) -> dict:
    """LC2: per-scene validation population. A one-scene key always uses the whole validation range (the field may be
    omitted, as in LC1 records); a "generator/scene" key must list its ids: distinct, increasing, inside the layout's
    mixed_validation blocks, exactly len(layout.validation) of them (option 丙: a full validation population per scene), and
    the scenes of one generator must not share an id."""
    full = tuple(layout.validation)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or not set(raw) <= set(scenes):
        raise ValueError(f"{where}: validation_ids must map scene keys of the system to id lists")
    out, owner = {}, {}
    for scene in scenes:
        ids = raw.get(scene)
        if not Layout.is_mixed(scene):
            if ids is not None and tuple(ids) != full:
                raise ValueError(f"{where}: {scene} is a one-scene generator; its population is the whole validation range")
            out[scene] = full
            continue
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids) or ids != sorted(set(ids)):
            raise ValueError(f"{where}: validation_ids[{scene}] must be a non-empty increasing list of distinct integers")
        blocks = layout.mixed_blocks()
        if any(not any(i in b for b in blocks) for i in ids):
            raise ValueError(f"{where}: validation_ids[{scene}] has ids outside the validation blocks {blocks}")
        if len(ids) != len(full):
            raise ValueError(f"{where}: validation_ids[{scene}] must hold {len(full)} ids (a full population per scene), "
                             f"has {len(ids)}")
        generator = scene.partition("/")[0]
        for i in ids:
            if (generator, i) in owner:
                raise ValueError(f"{where}: validation id {i} is listed for both {owner[generator, i]} and {scene}")
            owner[generator, i] = scene
        out[scene] = tuple(ids)
    return out


# ---------------------------------------------------------------- statistics ----
def _rng_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, ("lc1",)+parts)).encode()).digest()[:8], "little")


def bootstrap_se(a: MetricData, b: MetricData, *, population, key: tuple, replicates: int = BOOTSTRAP_B) -> float:
    """Paired trajectory-cluster bootstrap SE of D(a) - D(b) over `population`, the validation trajectories (sheet:
    "on the 200 validation trajectories"): resample all of them with replacement, the same resampled ids in both
    runs, recompute both ratios of sums; a trajectory without eligible windows (D_resp) enters with numerator and
    denominator 0, so the number of eligible trajectories varies between replicates as it does between samples.
    SE is the standard deviation (ddof 1) of the replicate differences. The generator is seeded from `key`."""
    if a.ids != b.ids:
        raise ValueError(f"paired bootstrap needs the same trajectories in both runs ({key})")
    population = tuple(population)
    pos = {t: i for i, t in enumerate(population)}
    if len(pos) != len(population) or any(t not in pos for t in a.ids):
        raise ValueError(f"bootstrap population must be distinct and contain every trajectory ({key})")
    where = np.array([pos[t] for t in a.ids])
    full = []
    for run in (a, b):
        num, den = np.zeros(len(population)), np.zeros(len(population))
        num[where], den[where] = run.numerator, run.denominator
        full.append((num, den))
    n = len(population)
    idx = np.random.default_rng(_rng_seed(*key)).integers(0, n, size=(replicates, n))
    den_a, den_b = full[0][1][idx].sum(axis=1), full[1][1][idx].sum(axis=1)
    if (den_a <= 0).any() or (den_b <= 0).any():
        raise ValueError(f"a bootstrap replicate has a zero denominator ({key}); the ratio is undefined")
    diff = full[0][0][idx].sum(axis=1)/den_a-full[1][0][idx].sum(axis=1)/den_b
    return float(diff.std(ddof=1))


def tolerance(d_reference: float, se: float, seed_gap: float | None) -> tuple:
    """delta and its four terms; the seed term is omitted (None) when the seed-2704 run is missing."""
    terms = dict(relative=RELATIVE_TOLERANCE*d_reference, absolute=ABSOLUTE_TOLERANCE, bootstrap=SE_MULTIPLIER*se,
                 seed_gap=seed_gap)
    return max(v for v in terms.values() if v is not None), terms


# ---------------------------------------------------------------- decision ----
def _index_runs(runs, system, layout):
    curve, add, confirm = {}, {}, []
    for run in runs:
        if run.system != system:
            raise ValueError(f"{run.path}: run of system {run.system!r}, deciding {system!r}")
        if run.role == "curve":
            key = (layout.allowed_counts()[next(iter(run.counts.values()))], run.seed)
            if key in curve:
                raise ValueError(f"two curve runs at fraction {key[0]}, seed {key[1]}: {curve[key].path}, {run.path}")
            curve[key] = run
        elif run.role == "add":
            for scene, c in run.counts.items():
                if c > layout.base_train:
                    if (scene, c) in add:
                        raise ValueError(f"two add runs with {scene} at {c}: {add[(scene, c)].path}, {run.path}")
                    add[(scene, c)] = run
        else:
            confirm.append(run)
    missing = [f for f in FRACTIONS if (f, CURVE_SEED) not in curve]
    if missing:
        raise ValueError(f"curve incomplete for {system}: no seed-{CURVE_SEED} run at fractions {missing}")
    if len(confirm) > 1:
        raise ValueError(f"more than one confirmation run: {[r.path for r in confirm]}")
    return curve, add, (confirm[0] if confirm else None)


def _scene_metrics(scene, runs):
    names = tuple(runs[0].metrics[scene])
    for run in runs[1:]:
        if run.populations[scene] != runs[0].populations[scene]:
            raise ValueError(f"scene {scene}: {run.path} has another validation population than {runs[0].path}")
        if tuple(run.metrics[scene]) != names:
            raise ValueError(f"scene {scene}: {run.path} reports metrics {tuple(run.metrics[scene])}, expected {names}")
        for m in names:
            if run.metrics[scene][m].ids != runs[0].metrics[scene][m].ids:
                raise ValueError(f"scene {scene} {m}: {run.path} uses other validation trajectories than "
                                 f"{runs[0].path}")
    return names


def decide(runs, system: str, layout: Layout) -> dict:
    """Apply section 5 to the runs of one system. Returns the decision record (JSON-ready). Pending steps (add runs,
    the confirmation run) are listed in `next_runs`; `complete` is true once the confirmation run has been applied."""
    layout.scenes(system)
    curve, add_runs, confirm = _index_runs(runs, system, layout)
    reference = curve.get((1.0, SEED_REFERENCE))
    base100 = curve[(1.0, CURVE_SEED)]
    used = list(curve.values())+list({id(r): r for r in add_runs.values()}.values())+([confirm] if confirm else [])
    allowed = layout.allowed_counts()
    scenes_out, finals, pending_add = {}, {}, {}
    for scene in layout.scenes(system):
        names = _scene_metrics(scene, used)
        rows, add_metrics, violations, flags = {}, [], [], []
        for m in names:
            d = {f: curve[(f, CURVE_SEED)].metrics[scene][m].value for f in FRACTIONS}
            gap = None if reference is None else abs(d[1.0]-reference.metrics[scene][m].value)
            se = bootstrap_se(curve[(0.5, CURVE_SEED)].metrics[scene][m], base100.metrics[scene][m],
                              population=base100.populations[scene], key=(system, scene, m, "curve0.5", "curve1.0"))
            delta, terms = tolerance(d[1.0], se, gap)
            gain = d[0.5]-d[1.0]
            if gain > delta:
                add_metrics.append(m)
            for i, f in enumerate(FRACTIONS):
                for f2 in FRACTIONS[i+1:]:
                    if d[f2]-d[f] > delta:
                        violations.append(dict(metric=m, smaller=f, larger=f2, worsening=d[f2]-d[f], delta=delta))
            rows[m] = dict(D={str(f): d[f] for f in FRACTIONS}, D100_seed2704=None if reference is None else
                           reference.metrics[scene][m].value, gain_50_100=gain, se_boot_50_100=se, delta=delta,
                           delta_terms=terms, reduce_limit=REDUCE_SHARE*delta)
        # rule 2: smallest f such that every tested f' >= f is within delta/2 of D_100 on every metric
        reduce_to = 1.0
        for i in range(len(FRACTIONS)-1, -1, -1):
            f = FRACTIONS[i]
            if all(rows[m]["D"][str(f2)]-rows[m]["D"]["1.0"] <= rows[m]["reduce_limit"]
                   for m in names for f2 in FRACTIONS[i:]):
                reduce_to = f
            else:
                break
        if violations:
            flags.append("worse_with_more_data")      # rule 5: reported to Jerry, blocks reduction
        if add_metrics:
            verdict, size = "add", 2.0
        elif violations:
            verdict, size = "keep", 1.0
            if reduce_to < 1.0:
                flags.append("reduction_blocked")
        elif reduce_to < 1.0:
            verdict, size = "reduce", reduce_to
        else:
            verdict, size = "keep", 1.0
        steps, status = [], "settled"
        if verdict == "add":
            # [reading R1, R2] double while the doubled run beats the previous size by more than delta_step
            prev_size, prev_run = 1.0, base100
            while True:
                count = count_for(size, layout)
                run = add_runs.get((scene, count))
                if run is None:
                    status = "pending_add_run"
                    pending_add[scene] = count
                    break
                step = dict(size=size, count=count, run=run.path, metrics={})
                improved = []
                for m in names:
                    a, b = prev_run.metrics[scene][m], run.metrics[scene][m]
                    se = bootstrap_se(a, b, population=base100.populations[scene],
                                     key=(system, scene, m, f"size{prev_size}", f"size{size}"))
                    delta, terms = tolerance(b.value, se, rows[m]["delta_terms"]["seed_gap"])
                    gain = a.value-b.value
                    step["metrics"][m] = dict(D_previous=a.value, D=b.value, gain=gain, se_boot=se, delta=delta,
                                              delta_terms=terms)
                    if gain > delta:
                        improved.append(m)
                step["improved_metrics"] = improved
                steps.append(step)
                if not improved:
                    break
                if size == float(ADD_MULTIPLIERS[-1]):
                    flags.append("not_saturated_at_cap")
                    break
                prev_size, prev_run, size = size, run, size*2
        final = count_for(size, layout)
        if final < count_for(FRACTIONS[0], layout):
            raise AssertionError("final count below the floor")
        finals[scene] = final
        scenes_out[scene] = dict(metrics=rows, curve_verdict=verdict, add_metrics=add_metrics,
                                 reduce_fraction=reduce_to, non_monotone=violations, add_steps=steps,
                                 status=status, decided_count=final, final_count=final, flags=flags,
                                 confirmation=None)
    next_runs, complete = [], False
    if pending_add:
        for scene, count in pending_add.items():      # rule 1: one run per added scene, the others at 100 %
            counts = {s: (count if s == scene else layout.base_train) for s in layout.scenes(system)}
            next_runs.append(dict(role="add", seed=CURVE_SEED, scene_train_counts=counts))
        if confirm is not None:
            raise ValueError(f"{confirm.path}: confirmation run present while add runs are still pending")
    elif confirm is None:
        next_runs.append(dict(role="confirm", seed=CURVE_SEED, scene_train_counts=dict(finals)))
    else:
        if confirm.counts != finals:
            raise ValueError(f"{confirm.path}: confirmation counts {confirm.counts} differ from the decided counts "
                             f"{finals}")
        for scene in layout.scenes(system):
            out = scenes_out[scene]
            failed = []
            check = {}
            for m, row in out["metrics"].items():
                d_final = confirm.metrics[scene][m].value
                diff = d_final-row["D"]["1.0"]
                check[m] = dict(D_final=d_final, D100=row["D"]["1.0"], difference=diff, delta=row["delta"])
                if diff > row["delta"]:
                    failed.append(m)
            new = finals[scene]
            if failed:
                tested = sorted({count_for(f, layout) for f in FRACTIONS} |
                                {st["count"] for st in out["add_steps"]})
                larger = [c for c in tested if c > finals[scene]]
                if larger:
                    new = larger[0]            # [reading R3] no further runs
                else:
                    out["flags"].append("confirmation_failed_no_larger_size")
            out["confirmation"] = dict(run=confirm.path, metrics=check, failed_metrics=failed, passed=not failed)
            out["final_count"] = new
            out["status"] = "final"
        complete = True
    return dict(schema=DECISION_SCHEMA, rule=RULE_SOURCE, system=system, complete=complete,
                constants=dict(fractions=list(FRACTIONS), add_multipliers=list(ADD_MULTIPLIERS),
                               curve_seed=CURVE_SEED, seed_reference=SEED_REFERENCE,
                               relative_tolerance=RELATIVE_TOLERANCE, absolute_tolerance=ABSOLUTE_TOLERANCE,
                               se_multiplier=SE_MULTIPLIER, bootstrap_replicates=BOOTSTRAP_B,
                               reduce_share=REDUCE_SHARE),
                layout=layout.as_dict(), seed_gap_term=reference is not None,
                seed_gap_note=None if reference is not None else
                f"no seed-{SEED_REFERENCE} run: the seed-gap term of delta is omitted",
                runs=[dict(path=r.path, role=r.role, seed=r.seed, scene_train_counts=r.counts) for r in used],
                scenes=scenes_out, final_counts={s: scenes_out[s]["final_count"] for s in scenes_out},
                next_runs=next_runs)


def load_runs(root, layout: Layout, filename: str = "lc_eval.json") -> list:
    """Every `<run dir>/lc_eval.json` directly below `root`, in sorted order."""
    paths = sorted(Path(root).glob(f"*/{filename}"))
    if not paths:
        raise ValueError(f"no */{filename} under {root}")
    return [load_run(p, layout) for p in paths]


def finite_json(obj):
    """json.dumps refuses NaN/inf here: every number in a decision record must be finite."""
    return json.dumps(obj, indent=2, allow_nan=False, sort_keys=False)


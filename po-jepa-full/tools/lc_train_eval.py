"""LC2: train one learning-curve run of a physics system and score it on the validation ids (task sheet section 4).

  python tools/lc_train_eval.py --system kinematics --features-root /data/feat --train-fraction 0.5 --seed 2703 \
      --eval-split validation --out /runs/kinematics/f0.5-s2703
  (arm / scale / updates come from the layout's run_config: lf_full, 3m, 20000 for the pre-run; --arm/--scale/--updates
  may be given and must then equal it, unless --free-counts)

Steps (each writes into --out, a new directory):
 1. counts per scene key: --train-fraction f (curve run: every key at f x base count) or --scene-train-counts key=n,...
    with --role add|confirm (add / confirmation runs, as lc_decide's next_runs names them).
    The run is checked against the frozen run rules (learning_curve.validate_run_spec) before anything is trained, unless
    --free-counts (any counts in [1, textbook.MAX_TRAIN]; the record is then lc_eval_free.json, which lc_decide.py never reads:
    for smoke tests and exploratory sizes).
 2. resolve the training ids per key (learning_curve_io.resolve_train_ids on P2's registered table: prefix of
    textbook.train_ids for a one-scene generator, first n of the scene for "generator/scene"; checked equal to the ids P2's
    datasets.multi_scene_ids / resolve_train_ids give run.py) and the validation population per key; the cache (encoded
    inventory = generator-order prefix, P2 finalize inventory rule) must hold exactly this subset; write subset.json.
 3. train: run.py run --physics-system <system> --scene-train-counts <key=n,...> --condition po_jepa_full <arm flags>
    --seed --updates --features-root --no-test-eval --output <out>/train (P2 system-level training, train-only: run.py
    neither checks test caches nor evaluates on test; the calibration is the system's one, shared by every count, as
    DATA8K). <out>/lc_run.json records what the model is (system, seed, role, counts, training-id hashes, arm, scale,
    updates, layout). --training-run <earlier --out> re-scores without training, only when its lc_run.json is identical.
 4. score on validation (never test), per key: the E2 window table of the key's validation trajectories (registered starts,
    H = 8 and 16; physics_exam_v2.e2.windows.build with the key's scene code and the E2 action bank of each visible group);
    R1 per visible group (scene, body count) fitted on the true features of those trajectories at e2.readers.FIT_TICKS
    (model-independent, identical for every run of the curve, as the sheet says); the E2 resolvability filter with that R1's
    sigma; the run's answers from E3 (answers.answer_table with P2's registered-context predictor of the selected checkpoint,
    every row rolled out separately with exactly H future actions, own branch and u' branch); per-window errors from E3
    scoring.window_errors (QA1: ||yhat - y||, den ||y - y_start||; QA2 on the response vectors; Euclidean norm over all bodies'
    coordinates). D_pos at T = 8, 16 on the QA1-kept windows; D_resp at T = 8, 16 only when the key has QA2-kept windows at
    both horizons. Per trajectory of the population numerator and denominator (0 / 0 for a trajectory without kept windows)
    -> lc_eval.json
    (lc-eval/1, plus validation_ids per key) and examples.json (one window per key: start, truth and predicted positions).
    LC2-fix4 (Codex LC2-fix3 P1 #1): step 4 runs in its own process, tools/lc_score.py (spec score_spec.json, result
    score.json, log score.log): P2's load_predictor restores the job's dataset environment and must run before anything
    imports po_jepa.datasets, which this process has already done. Every scoring dependency (E2 readers / scenes / bank /
    windows / errors, E3 answers / scoring, P2 context_predict) is checked before training starts.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"tools"))
from po_jepa import learning_curve as lc  # noqa: E402
from po_jepa import learning_curve_io as lio  # noqa: E402
from po_jepa.physlaw import textbook  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_LAYOUT = ROOT/"configs"/"learning_curve"/"lc_prerun_layout.json"
ARMS = ("lf_full",)            # the sheet runs the main model only
SCALES = ("1m", "3m")
HORIZONS = (8, 16)             # T of the metrics (sheet section 4)
FREE_RECORD = "lc_eval_free.json"
CONTEXT_FLAGS = ("--scene-context", "32")   # registered 32-tick context, as every formal Stage 1 run (P2)
# Codex LC2 P1: run.py run must neither check nor read test caches nor evaluate on test; P2's train-only switch (cache
# identity over train,validation only, no test evaluation). The learning curve scores validation itself (step 4).
TRAIN_ONLY_FLAGS = ("--no-test-eval",)
# Stage 1 formal root: LF structure, spatial consistency off (Jerry 2026-12-20 01:27 UTC: inv-nyq is an ablation only)
METHOD = "lf"
IDENTITY = "lc_run.json"
IDENTITY_SCHEMA = "lc-run/1"


# ---------------------------------------------------------------- arguments ----
def parse_counts(text: str) -> dict:
    out = {}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not value.strip().isdigit() or key in out:
            raise ValueError(f"--scene-train-counts must be key=count pairs, each key once; bad item {item!r}")
        out[key] = int(value)
    return out


def counts_and_role(args, layout) -> tuple:
    """(counts, role). A curve run comes from --train-fraction; an add or confirmation run names its role (--role, as
    lc_decide's next_runs gives it; Codex LC2 P2: the role is never inferred from the counts); --free-counts is "free"."""
    keys = layout.scenes(args.system)
    if args.train_fraction is not None:
        if args.free_counts or args.role is not None:
            raise ValueError("--train-fraction is a curve run: no --role, no --free-counts")
        return lc.curve_counts(args.system, args.train_fraction, layout), "curve"
    if (args.role is None) == (not args.free_counts):
        raise ValueError("--scene-train-counts needs exactly one of --role add|confirm and --free-counts")
    counts = parse_counts(args.scene_train_counts)
    if set(counts) != set(keys):
        raise ValueError(f"--scene-train-counts must name every key of {args.system}: missing "
                         f"{sorted(set(keys)-set(counts))}, unknown {sorted(set(counts)-set(keys))}")
    counts = {k: counts[k] for k in keys}
    if args.free_counts:
        if any(not 1 <= n <= textbook.MAX_TRAIN for n in counts.values()):
            raise ValueError(f"counts must be in [1, {textbook.MAX_TRAIN}]")
        return counts, "free"
    return counts, args.role


def arm_flags(arm: str, scale: str) -> list:
    """run.py flags of the arm: the Stage 1 formal root at the scale tier (LF structure, METHOD),
    every other method switch pinned to its default (tools/make_small_validation_jobs.py), plus the registered 32-tick
    context. P6's task table root_flags() must give the same line (its test compares them)."""
    if arm not in ARMS or scale not in SCALES:
        raise ValueError(f"arm must be one of {ARMS}, scale one of {SCALES}")
    import make_small_validation_jobs as jobs
    flag = jobs.SCALE_METHOD["methods"][METHOD][0]
    chosen = {t for t in flag.split() if t.startswith("--")}
    pins = [x for k, v in jobs.METHOD_DEFAULT_FLAGS if k not in chosen for x in (k, v)]
    return jobs.scale_flags(scale).split()+flag.split()+pins+list(CONTEXT_FLAGS)


def run_config(args, layout, role) -> dict:
    """arm / scale / updates (and the smoke tier's eval count) of the run. A record-bearing run uses exactly the layout's
    run_config (3m / 20000 updates for the pre-run, the task sheet; 1m / 500 for the smoke layout; Codex LC2 P2); only a
    --free-counts run may override scale or updates, and its record is lc_eval_free.json."""
    cfg = dict(layout.run_config or {})
    if not cfg:
        raise ValueError("the layout has no run_config")
    given = {k: v for k, v in (("arm", args.arm), ("scale", args.scale), ("updates", args.updates)) if v is not None}
    differ = {k: v for k, v in given.items() if cfg.get(k) != v}
    if differ and role != "free":
        raise ValueError(f"{differ} differs from the layout's run_config {cfg}; only --free-counts runs may differ")
    cfg.update(given)
    if cfg["arm"] not in ARMS or cfg["scale"] not in SCALES or type(cfg["updates"]) is not int or cfg["updates"] < 1:
        raise ValueError(f"run configuration {cfg}: arm in {ARMS}, scale in {SCALES}, updates a positive int")
    return cfg


def train_command(args, counts, cfg) -> list:
    return [sys.executable, str(ROOT/"run.py"), "run", "--physics-system", args.system,
            "--scene-train-counts", ",".join(f"{k}={n}" for k, n in counts.items()),
            "--condition", "po_jepa_full", *arm_flags(cfg["arm"], cfg["scale"]), "--seed", str(args.seed),
            "--updates", str(cfg["updates"]), "--features-root", str(args.features_root), "--device", args.device,
            *TRAIN_ONLY_FLAGS, "--output", str(args.out/"train"),
            *(["--threads", str(args.threads)] if args.threads else []),
            *(["--smoke-eval-count", str(cfg["smoke_eval_count"])] if cfg.get("smoke_eval_count") else [])]


# ---------------------------------------------------------------- data resolution ----
def check_p2_subset(dataset: str, counts: dict, train: dict) -> None:
    """LC2-fix3: the ids scored here are exactly the ids run.py --scene-train-counts trains on (P2's resolver,
    datasets.multi_scene_ids / resolve_train_ids on the registered dataset); the cache only needs to hold this subset (the
    encoded inventory is the generator-order prefix, docs/segments/P2_SYSTEM_TRAINING.md)."""
    from po_jepa import datasets
    spec = datasets.parse(dataset)
    p2 = (datasets.multi_scene_ids(spec, counts)[0] if datasets.multi_scene(spec)
          else datasets.resolve_train_ids(spec, counts) if all("/" not in k for k in counts) else None)
    mine = tuple(sorted(set().union(*map(set, train.values()))))
    if p2 is not None and tuple(sorted(p2)) != mine:
        raise ValueError(f"{dataset}: the learning-curve training ids differ from P2's ({len(mine)} vs {len(p2)})")


def resolve(args, layout, counts) -> tuple:
    """Training ids and validation population per key (registered ids, learning_curve_io), checked against the cache:
    every id encoded, and a scene key's ids encoded as that scene."""
    train, validation, datasets_of = {}, {}, {}
    for generator, keys in lio.generators(layout.scenes(args.system)).items():
        dataset = lio.dataset_string(generator)
        folder = lio.dataset_folder(args.features_root, generator, dataset)
        datasets_of[generator] = dataset
        tr = lio.resolve_train_ids(generator, {k: counts[k] for k in keys})
        va = lio.resolve_validation_ids(generator, keys, layout)
        check_p2_subset(dataset, {k: counts[k] for k in keys}, tr)
        for part in (tr, va):
            for key, ids in part.items():
                missing = [t for t in ids if not lio.is_complete(folder, t)]
                if missing:
                    raise ValueError(f"{key}: {len(missing)} ids are not encoded in {folder} (first {missing[:5]})")
        lio.check_scene_labels(generator, tr, folder)
        lio.check_scene_labels(generator, va, folder)
        train.update(tr)
        validation.update(va)
    return train, validation, datasets_of


def run_identity(args, role, counts, cfg, subset, layout) -> dict:
    """What a trained model is: the fields a re-score (--training-run) must match (Codex LC2 P1)."""
    return dict(schema=IDENTITY_SCHEMA, system=args.system, seed=args.seed, role=role, scene_train_counts=counts,
                subset_sha256={k: v["ids_sha256"] for k, v in subset["scenes"].items()},
                arm=cfg["arm"], scale=cfg["scale"], updates=cfg["updates"],
                smoke_eval_count=cfg.get("smoke_eval_count"), layout_sha256=hashlib.sha256(lc.finite_json(layout.as_dict()).encode()).hexdigest())


def check_training_run(training_run: Path, identity: dict) -> Path:
    """--training-run must be an earlier lc_train_eval output directory (lc_run.json + train/) of exactly this run: same
    system, seed, role, counts, training-id hashes, arm, scale, updates and layout. Returns its train/ directory."""
    path = training_run/IDENTITY
    if not path.is_file() or not (training_run/"train").is_dir():
        raise ValueError(f"--training-run must be an lc_train_eval output directory with {IDENTITY} and train/: {training_run}")
    saved = json.loads(path.read_text(encoding="utf-8"))
    differ = sorted(k for k in set(identity) | set(saved) if saved.get(k) != identity.get(k))
    if differ:
        raise ValueError(f"--training-run {training_run} is another run: {', '.join(f'{k}={saved.get(k)!r}' for k in differ)}")
    job = training_job(training_run/"train")
    rec = json.loads(job.read_text(encoding="utf-8"))
    for k in ("seed", "updates"):
        if type(rec.get(k)) is not int or rec[k] != identity[k]:   # Codex LC2-fix1 P1: missing counts as a mismatch
            raise ValueError(f"--training-run {training_run}: {job} has {k}={rec.get(k)!r}, not {identity[k]!r}")
    if rec.get("no_test_eval") is not True:
        raise ValueError(f"--training-run {training_run}: {job} is not a train-only run (no_test_eval)")
    return training_run/"train"


def training_job(train_dir: Path) -> Path:
    """job.json of a run.py --output directory, found by P2's own resolver (v7jobs._job_dir: run.py writes
    <output>/run/job/job.json; Codex LC2-fix3 P2 #3)."""
    from po_jepa.runtime import v7jobs
    try:
        return v7jobs._job_dir(train_dir)/"job.json"
    except ValueError:
        raise ValueError(f"no job.json under {train_dir} (run.py writes <output>/run/job/job.json at the start of training)") from None


# ---------------------------------------------------------------- scoring (E2 windows + R1, E3 answers) ----
def fit_readers(folder, gen, population):
    """R1 per visible group of the key's validation trajectories (E2: one reader per (scene, body count)), fitted on the
    true frames readers.FIT_TICKS of those trajectories -- model-independent, the same for every run of the curve."""
    from po_jepa.physics_exam_v2.e2 import readers, scenes
    G = scenes.generator(gen)
    by_group = {}
    for t in population:
        by_group.setdefault(G.traj(t).group, []).append(t)
    ticks = list(readers.FIT_TICKS)
    out = {}
    for group, ids in by_group.items():
        z = np.concatenate([np.asarray(lio.read_features(folder, t)[ticks], np.float32) for t in ids])
        pos = np.concatenate([G.traj(t).pos[ticks] for t in ids])
        out[group] = readers.fit_r1(z, pos, np.repeat(ids, len(ticks)), group=group)
    return out


SCORER = [sys.executable, str(ROOT/"tools"/"lc_score.py")]     # the scoring process (step 4)
# every name step 4 uses (Codex LC2-fix3 P1 #2): checked by importing them before training starts
SCORING_DEPENDENCIES = {
    "po_jepa.physics_exam_v2.answers": ("answer_table", "concat"),
    "po_jepa.physics_exam_v2.scoring": ("window_errors",),
    "po_jepa.physics_exam_v2.e2.readers": ("fit_r1", "FIT_TICKS"),
    "po_jepa.physics_exam_v2.e2.scenes": ("generator", "code_of"),
    "po_jepa.physics_exam_v2.e2.bank": ("build",),
    "po_jepa.physics_exam_v2.e2.windows": ("build", "apply_filter", "counts", "WindowTable"),
    "po_jepa.physics_exam_v2.e2.errors": ("per_trajectory",),
    "po_jepa.runtime.context_predict": ("load_predictor", "predict_windows", "Predictor"),
}


def check_scoring_dependencies() -> None:
    missing = []
    for name, attrs in SCORING_DEPENDENCIES.items():
        try:
            mod = importlib.import_module(name)
        except ImportError as exc:
            missing.append(f"{name} ({exc})")
            continue
        missing += [f"{name}.{a}" for a in attrs if not hasattr(mod, a)]
    if not Path(SCORER[-1]).is_file():
        missing.append(SCORER[-1])
    if missing:
        raise ValueError("the scoring chain is incomplete (merge E2 and E3): " + ", ".join(missing))


def run_scoring(spec_path: Path, log_path: Path) -> int:
    """Step 4 in a fresh process (tools/lc_score.py): it loads the P2 predictor before importing po_jepa.datasets."""
    with open(log_path, "w", encoding="utf-8") as fh:
        return subprocess.run([*SCORER, "--spec", str(spec_path)], stdout=fh, stderr=subprocess.STDOUT).returncode


def predictor_callable(predictor):
    """predict(zc, uc, uf, starts) for E3 answers.answer_table (numpy batches) from a P2 Predictor
    (context_predict.predict_windows takes torch tensors and returns [B,H,256,1408] float32 on the CPU)."""
    import torch
    from po_jepa.runtime import context_predict as cp

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

    def predict(zc, uc, uf, starts):
        return cp.predict_windows(predictor, tensor(zc), tensor(uc), tensor(uf), [int(s) for s in starts]).numpy()
    return predict


def checkpoint_identity(predictor) -> dict:
    """The selected checkpoint of the loaded run, from P2's Predictor.selected (the training report's validated best;
    Codex LC2-fix3 P2 #4). A predictor without a selected checkpoint is refused."""
    sel = getattr(predictor, "selected", None)
    if not (isinstance(sel, dict) and type(sel.get("step")) is int and isinstance(sel.get("checkpoint"), str)
            and isinstance(sel.get("checkpoint_sha256"), str)):
        raise ValueError("the P2 predictor has no selected checkpoint (Predictor.selected: step, checkpoint, checkpoint_sha256)")
    return dict(job_dir=str(predictor.job_dir), condition=predictor.condition, step=sel["step"],
                checkpoint=sel["checkpoint"], checkpoint_sha256=sel["checkpoint_sha256"], validation_mean=sel.get("mean"))


def score_all(spec: dict, predictor) -> dict:
    """Step 4 for every key of the spec (run inside tools/lc_score.py after load_predictor)."""
    predict = predictor_callable(predictor)
    args = argparse.Namespace(features_root=Path(spec["features_root"]), batch=int(spec["batch"]))
    scenes, examples, extra, cache = {}, {}, {}, {}
    for key in spec["keys"]:
        scenes[key], examples[key], extra[key] = score_key(args, key, [int(t) for t in spec["validation"][key]], predict, cache)
    env = {k: os.environ.get(k, "") for k in ("PO_JEPA_DATASET", "PO_JEPA_MIXTURE", "PO_JEPA_SCENE_TRAIN_COUNTS",
                                              "PO_JEPA_SMOKE_EVAL_COUNT", "PO_JEPA_NO_TEST_EVAL")}
    return dict(scenes=scenes, examples=examples, scoring=extra, checkpoint=checkpoint_identity(predictor), environment=env)


def score_key(args, key, population, predict, cache):
    """Metrics of one scene key: {metric: dict(trajectory_ids, numerator, denominator)}, one example window, extras.
    Windows: E2 window table of the key's validation trajectories (registered starts, H = 8 and 16). Answers: E3
    answer_table with the run's predictor; each body-count group is answered with its own R1 (the group is the registered
    one: the learning curve has no routing step, its readers are fitted per group on these validation trajectories)."""
    from po_jepa.physics_exam_v2.e2 import bank, scenes, windows
    gen, scene = lio.split_key(key)
    folder = lio.dataset_folder(args.features_root, gen)
    code = scenes.code_of(gen, None if scene is None else f"{gen}/{scene}")
    G = scenes.generator(gen)
    rdr = fit_readers(folder, gen, population)
    banks = {g: cache.setdefault(("bank", gen, g), bank.build(gen, g)) for g in rdr}
    table = windows.build(gen, population, banks, horizons=HORIZONS, codes={code})
    # resolvability filter (supplementary 3.6) with the scene's R1 sigma; a scene with several body-count groups takes the
    # largest group sigma [self-decided: conservative, fewer windows kept]
    windows.apply_filter(table, {code: max(r.sigma_px for r in rdr.values())})

    def trajectory(tid):
        return np.asarray(lio.read_features(folder, tid)), np.asarray(G.traj(tid).u)
    metrics, example = score_table(key, table, rdr, predict, trajectory, population, args.batch)
    extra = dict(code=code, readers={g: r.record for g, r in rdr.items()}, windows=windows.counts(table),
                 window_sha256=table.sha256())
    return metrics, example, extra


def score_table(key, table, rdr, predict, trajectory, population, batch):
    """Metrics and the example window of one key's filtered E2 window table: E3 answers (R1 only, R2 = None) per
    visible group, E3 per-window errors, per-trajectory sums (LC2-fix4: also run on a synthetic table by the tests)."""
    from po_jepa.physics_exam_v2 import answers, scoring
    sheets = [answers.answer_table(table.select(table.group == g), predict, trajectory, {g: (rdr[g], None)},
                                   lambda zc, g=g: g, counterfactual=True, batch=batch)
              for g in sorted(set(table.group.tolist()))]
    sheet = answers.concat(sheets)
    metrics, example = {}, None
    for T in HORIZONS:
        keep = table.rows("QA1", T)
        e1 = scoring.window_errors(table, sheet, "QA1")
        if not np.isfinite(e1[keep]).all():
            raise ValueError(f"{key}: the run left a QA1 window at T={T} unanswered")
        metrics[f"D_pos_T{T}"] = dict(
            trajectory_ids=list(population),
            numerator=errors_per_trajectory(e1, table.trajectory_id, population, keep),
            denominator=errors_per_trajectory(table.den_qa1, table.trajectory_id, population, keep))
        keep2 = table.rows("QA2", T)
        if keep2.any():
            e2v = scoring.window_errors(table, sheet, "QA2")
            if not np.isfinite(e2v[keep2]).all():
                raise ValueError(f"{key}: the run left a QA2 window at T={T} unanswered")
            # the whole population, 0 / 0 for a trajectory without kept QA2 windows (Codex LC2 P3)
            metrics[f"D_resp_T{T}"] = dict(
                trajectory_ids=list(population),
                numerator=errors_per_trajectory(e2v, table.trajectory_id, population, keep2),
                denominator=errors_per_trajectory(table.den_qa2, table.trajectory_id, population, keep2))
        if example is None and keep.any():
            i = int(np.flatnonzero(keep)[0])
            n = int(table.n_bodies[i])
            j = sheet.key_index()[(str(table.code[i]), int(table.trajectory_id[i]), int(table.start[i]), T)]
            example = dict(trajectory_id=int(table.trajectory_id[i]), start=int(table.start[i]), horizon=T,
                           y_start=table.y_start[i, :n].tolist(), y_true=table.y_end[i, :n].tolist(),
                           y_pred=sheet.y_r1[j, :n].tolist())
    if not ({"D_resp_T8", "D_resp_T16"} <= set(metrics)):
        metrics = {m: v for m, v in metrics.items() if not m.startswith("D_resp")}   # both horizons or neither (LC1)
    return metrics, example


def errors_per_trajectory(values, window_trajectory, trajectory_ids, mask) -> list:
    """Window values summed per trajectory in the order of trajectory_ids; 0 for a trajectory without scored windows."""
    from po_jepa.physics_exam_v2.e2 import errors
    return errors.per_trajectory(values, window_trajectory, trajectory_ids, mask).tolist()


# ---------------------------------------------------------------- main ----
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--train-fraction", type=float, help=f"curve run: one of {lc.FRACTIONS}")
    group.add_argument("--scene-train-counts", help="key=n,... for every key (add / confirmation run, or --free-counts)")
    ap.add_argument("--role", choices=("add", "confirm"), help="with --scene-train-counts: the run's role (lc_decide next_runs)")
    ap.add_argument("--free-counts", action="store_true",
                    help="any counts and run configuration; writes lc_eval_free.json (never read by lc_decide)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", choices=ARMS, help="default: the layout's run_config")
    ap.add_argument("--scale", choices=SCALES, help="default: the layout's run_config")
    ap.add_argument("--updates", type=int, help="default: the layout's run_config")
    ap.add_argument("--eval-split", default="validation", choices=("validation",), help="the learning curve never reads test")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--training-run", type=Path, help="re-score the model of an earlier --out of this tool (its lc_run.json must match this run)")
    ap.add_argument("--batch", type=int, default=32, help="answer batch size")
    ap.add_argument("--threads", type=int, help="run.py --threads (CPU threads of the training process)")
    ap.add_argument("--dry-run", action="store_true", help="check the run, resolve ids, print the training command, stop")
    args = ap.parse_args(argv)
    try:
        layout = lc.load_layout(args.layout)
        counts, role = counts_and_role(args, layout)
        if role != "free":
            lc.validate_run_spec(args.system, args.seed, role, counts, layout, "this run")
        cfg = run_config(args, layout, role)
    except ValueError as exc:
        ap.error(str(exc))
    if args.out.exists():
        ap.error(f"--out must be a new directory: {args.out}")
    try:
        check_scoring_dependencies()      # before any training (Codex LC2-fix3 P1 #2)
    except ValueError as exc:
        print(f"lc_train_eval: {exc}", file=sys.stderr)
        return 2
    args.features_root = args.features_root.resolve()
    try:
        train, validation, datasets_of = resolve(args, layout, counts)
    except (ValueError, FileNotFoundError) as exc:
        print(f"lc_train_eval: the encoded data does not cover this run: {exc}", file=sys.stderr)
        return 2
    subset = lio.subset_record(args.system, counts, train, validation, datasets_of, layout.as_dict())
    identity = run_identity(args, role, counts, cfg, subset, layout)
    cmd = train_command(args, counts, cfg)
    if args.training_run is not None:
        try:
            training_run = check_training_run(args.training_run.resolve(), identity)
        except (ValueError, OSError) as exc:
            print(f"lc_train_eval: {exc}", file=sys.stderr)
            return 2
    if args.dry_run:
        print(json.dumps({k: dict(count=v["count"], ids_sha256=v["ids_sha256"], validation=len(v["validation_ids"]))
                          for k, v in subset["scenes"].items()}, indent=1))
        print(" ".join(cmd))
        return 0
    args.out.mkdir(parents=True)
    (args.out/"subset.json").write_text(lc.finite_json(subset)+"\n", encoding="utf-8")
    (args.out/IDENTITY).write_text(lc.finite_json(identity)+"\n", encoding="utf-8")
    timings = {}
    if args.training_run is None:
        t0 = time.time()
        print("+", " ".join(cmd), flush=True)
        with open(args.out/"train.log", "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        timings["train_seconds"] = round(time.time()-t0, 1)
        if rc != 0:
            print(f"training failed with exit {rc}; see {args.out/'train.log'}", file=sys.stderr)
            return 1
        training_run = args.out/"train"
    t0 = time.time()
    spec = dict(system=args.system, keys=list(layout.scenes(args.system)), features_root=str(args.features_root),
                validation={k: [int(t) for t in v] for k, v in validation.items()}, training_run=str(training_run),
                device=args.device, batch=args.batch, result=str(args.out/"score.json"))
    (args.out/"score_spec.json").write_text(lc.finite_json(spec)+"\n", encoding="utf-8")
    print("+ scoring:", " ".join([*SCORER, "--spec", str(args.out/"score_spec.json")]), flush=True)
    rc = run_scoring(args.out/"score_spec.json", args.out/"score.log")
    if rc != 0 or not (args.out/"score.json").is_file():
        print(f"scoring failed with exit {rc}; see {args.out/'score.log'}", file=sys.stderr)
        return 1
    scored = json.loads((args.out/"score.json").read_text(encoding="utf-8"))
    scenes, examples, extra, checkpoint = scored["scenes"], scored["examples"], scored["scoring"], scored["checkpoint"]
    timings["eval_seconds"] = round(time.time()-t0, 1)
    record = dict(schema=lc.EVAL_SCHEMA, system=args.system, seed=args.seed, role=role, scene_train_counts=counts,
                  scenes=scenes, validation_ids={k: list(v) for k, v in validation.items()},
                  arm=cfg["arm"], scale=cfg["scale"], updates=cfg["updates"], training_run=str(training_run),
                  train_command=cmd if args.training_run is None else None,
                  checkpoint=checkpoint, subset_sha256={k: v["ids_sha256"] for k, v in subset["scenes"].items()},
                  scoring=extra, scoring_environment=scored.get("environment"), timings=timings,
                  **({"smoke_eval_count": cfg["smoke_eval_count"]} if "smoke_eval_count" in cfg else {}))
    name = FREE_RECORD if role == "free" else "lc_eval.json"
    path = args.out/name
    path.write_text(lc.finite_json(record)+"\n", encoding="utf-8")
    (args.out/"examples.json").write_text(lc.finite_json(examples)+"\n", encoding="utf-8")
    if role != "free":
        lc.load_run(path, layout)      # the record must be readable by lc_decide.py
    print(f"wrote {path}")
    for key, block in scenes.items():
        print(key, " ".join(f"{m}={sum(v['numerator'])/max(sum(v['denominator']), 1e-300):.4f}" for m, v in block.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

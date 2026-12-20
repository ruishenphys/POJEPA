"""LC2: train one learning-curve run of a physics system and score it on the validation ids (task sheet section 4).

  python tools/lc_train_eval.py --system kinematics --features-root /data/feat --train-fraction 0.5 --seed 2703 \
      --arm lf_full --scale 3m --updates 20000 --eval-split validation --out /runs/kinematics/f0.5-s2703

Steps (each writes into --out, a new directory):
 1. counts per scene key: --train-fraction f (curve run: every key at f x base count) or --scene-train-counts key=n,...
    (add / confirmation runs; role inferred: exactly one key above the base count and the rest at it = add, else confirm).
    The run is checked against the frozen run rules (learning_curve.validate_run_spec) before anything is trained, unless
    --free-counts (any counts in [1, textbook.MAX_TRAIN]; the record is then lc_eval_free.json, which lc_decide.py never reads:
    for smoke tests and exploratory sizes).
 2. resolve the training ids per key from the encoded caches (learning_curve_io.resolve_train_ids: prefix of
    textbook.train_ids for a one-scene generator, first n of the scene for "generator/scene") and the validation population
    per key; write subset.json (lc-subset/2).
 3. train: run.py run --physics-system <system> --scene-train-counts <key=n,...> --condition po_jepa_full <arm flags>
    --seed --updates --features-root --output <out>/train (P2 system-level training; the calibration is the system's one,
    shared by every count, as DATA8K). Skipped with --training-run <existing run dir> (re-score only).
 4. score on validation (never test): per key, windows from E2 (physics_exam_v2.e2.windows.build_windows), the model's
    answers from E3 (physics_exam_v2.answers.answer_windows, selected checkpoint, registered 32-tick context), the R1 reader
    fitted on the validation true features of the same windows (e2.readers.fit_r1; model-independent, identical for every
    fraction, as the sheet says), errors from e2.errors (QA1: |yhat - y| over |y - y_start|; QA2: response difference over
    |y(u') - y(u)|; Euclidean norms over all bodies' coordinates, ratio of sums). D_pos at T = 8 and 16 on the QA1-kept
    windows; D_resp at T = 8 and 16 only when the key has eligible QA2 windows (bank from e2.bank.build_bank).
    Per trajectory numerator and denominator (0 / 0 for a trajectory without kept windows) -> lc_eval.json (lc-eval/1, plus
    validation_ids per key) and examples.json (one window per key: truth and prediction positions, for the strip figure).
"""
import argparse
import json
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

DEFAULT_LAYOUT = ROOT/"configs"/"learning_curve"/"lc_prerun_layout.json"
ARMS = ("lf_full",)            # the sheet runs the main model only
SCALES = ("1m", "3m")
HORIZONS = (8, 16)             # T of the metrics (sheet section 4)
FREE_RECORD = "lc_eval_free.json"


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
    keys = layout.scenes(args.system)
    if args.train_fraction is not None:
        if args.free_counts:
            raise ValueError("--free-counts takes --scene-train-counts, not --train-fraction")
        return lc.curve_counts(args.system, args.train_fraction, layout), "curve"
    counts = parse_counts(args.scene_train_counts)
    if set(counts) != set(keys):
        raise ValueError(f"--scene-train-counts must name every key of {args.system}: missing "
                         f"{sorted(set(keys)-set(counts))}, unknown {sorted(set(counts)-set(keys))}")
    counts = {k: counts[k] for k in keys}
    if args.free_counts:
        if any(not 1 <= n <= textbook.MAX_TRAIN for n in counts.values()):
            raise ValueError(f"counts must be in [1, {textbook.MAX_TRAIN}]")
        return counts, "free"
    raised = [k for k in keys if counts[k] > layout.base_train]
    role = "add" if len(raised) == 1 and all(counts[k] == layout.base_train for k in keys if k != raised[0]) else "confirm"
    return counts, role


def arm_flags(arm: str, scale: str) -> list:
    """run.py flags of the arm: the LF main structure at the scale tier, every method switch pinned to its default (the same
    line as the 2026-12-19 vast.ai benchmark, tools/make_small_validation_jobs.py)."""
    if arm not in ARMS or scale not in SCALES:
        raise ValueError(f"arm must be one of {ARMS}, scale one of {SCALES}")
    import make_small_validation_jobs as jobs
    flag = jobs.SCALE_METHOD["methods"]["lf"][0]
    chosen = {t for t in flag.split() if t.startswith("--")}
    pins = [x for k, v in jobs.METHOD_DEFAULT_FLAGS if k not in chosen for x in (k, v)]
    return jobs.scale_flags(scale).split()+flag.split()+pins


def train_command(args, counts) -> list:
    return [sys.executable, str(ROOT/"run.py"), "run", "--physics-system", args.system,
            "--scene-train-counts", ",".join(f"{k}={n}" for k, n in counts.items()),
            "--condition", "po_jepa_full", *arm_flags(args.arm, args.scale), "--seed", str(args.seed),
            "--updates", str(args.updates), "--features-root", str(args.features_root), "--device", args.device,
            "--output", str(args.out/"train")]


# ---------------------------------------------------------------- data resolution ----
def resolve(args, layout, counts) -> tuple:
    train, validation, datasets_of = {}, {}, {}
    for generator, keys in lio.generators(layout.scenes(args.system)).items():
        dataset = lio.dataset_string(generator)
        folder = lio.dataset_folder(args.features_root, generator, dataset)
        datasets_of[generator] = dataset
        label_of = lio.cache_label_of(generator, folder)
        available = lio.encoded_train_prefix(folder)
        train.update(lio.resolve_train_ids(generator, {k: counts[k] for k in keys}, label_of, available))
        validation.update(lio.resolve_validation_ids(generator, keys, label_of))
    return train, validation, datasets_of


# ---------------------------------------------------------------- scoring (E2 windows + R1, E3 answers) ----
def per_trajectory(population, ids, values) -> tuple:
    """Sum window values per trajectory over the population (0 for a trajectory without windows)."""
    pos = {t: i for i, t in enumerate(population)}
    out = [0.]*len(population)
    for t, v in zip(ids, values):
        out[pos[int(t)]] += float(v)
    return out


def score_key(args, key, population, training_run, bank_cache):
    """Metrics of one scene key: {metric: dict(trajectory_ids, numerator, denominator)} and one example window."""
    import numpy as np
    from po_jepa.physics_exam_v2 import answers
    from po_jepa.physics_exam_v2.e2 import bank as e2bank, errors, readers, windows
    generator, _ = lio.split_key(key)
    folder = lio.dataset_folder(args.features_root, generator)
    if generator not in bank_cache:
        bank_cache[generator] = e2bank.build_bank(key, list(population), features_root=args.features_root)
    table = windows.build_windows(key, list(population), bank=bank_cache[generator])
    metrics, example = {}, None
    reader = readers.fit_r1(*windows.reader_training_data(table, folder), group=key)
    for T in HORIZONS:
        sub = table.select(table.horizon == T)
        ans = answers.answer_windows(training_run, args.features_root, args.system, sub, (T,), True,
                                     split="validation", device=args.device)
        yhat = reader.read(ans["z_hat"][:, 0])
        e1, d1 = errors.qa1_errors(yhat, sub)
        keep = np.asarray(sub.keep_qa1, bool)
        metrics[f"D_pos_T{T}"] = dict(trajectory_ids=list(population),
                                      numerator=per_trajectory(population, sub.trajectory_id[keep], e1[keep]),
                                      denominator=per_trajectory(population, sub.trajectory_id[keep], d1[keep]))
        elig = np.asarray(sub.qa2_eligible, bool) & np.asarray(sub.keep_qa2, bool)
        if elig.any() and ans.get("z_hat_cf") is not None:
            e2v, d2v = errors.qa2_errors(yhat, reader.read(ans["z_hat_cf"][:, 0]), sub)
            ids = sorted({int(t) for t in sub.trajectory_id[elig]})
            metrics[f"D_resp_T{T}"] = dict(trajectory_ids=ids,
                                           numerator=per_trajectory(ids, sub.trajectory_id[elig], e2v[elig]),
                                           denominator=per_trajectory(ids, sub.trajectory_id[elig], d2v[elig]))
        if example is None and keep.any():
            i = int(np.flatnonzero(keep)[0])
            example = dict(trajectory_id=int(sub.trajectory_id[i]), start=int(sub.start[i]), horizon=T,
                           y_start=np.asarray(sub.y_start[i]).tolist(), y_true=np.asarray(sub.y_end[i]).tolist(),
                           y_pred=np.asarray(yhat[i]).tolist())
    if {"D_resp_T8", "D_resp_T16"} & set(metrics) and not {"D_resp_T8", "D_resp_T16"} <= set(metrics):
        metrics = {m: v for m, v in metrics.items() if not m.startswith("D_resp")}   # both horizons or neither (LC1)
    return metrics, example, dict(reader_sigma_px=float(np.mean(reader.sigma_px)), answer_meta=ans.get("meta"))


# ---------------------------------------------------------------- main ----
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--train-fraction", type=float, help=f"curve run: one of {lc.FRACTIONS}")
    group.add_argument("--scene-train-counts", help="key=n,... for every key (add / confirmation run, or --free-counts)")
    ap.add_argument("--free-counts", action="store_true", help="any counts; writes lc_eval_free.json (not read by lc_decide)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", default="lf_full", choices=ARMS)
    ap.add_argument("--scale", default="3m", choices=SCALES)
    ap.add_argument("--updates", type=int, required=True)
    ap.add_argument("--eval-split", default="validation", choices=("validation",), help="the learning curve never reads test")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--training-run", type=Path, help="score an existing run.py task directory instead of training")
    ap.add_argument("--dry-run", action="store_true", help="check the run, resolve ids, print the training command, stop")
    args = ap.parse_args(argv)
    try:
        layout = lc.load_layout(args.layout)
        counts, role = counts_and_role(args, layout)
        if role != "free":
            lc.validate_run_spec(args.system, args.seed, role, counts, layout, "this run")
    except ValueError as exc:
        ap.error(str(exc))
    if args.out.exists():
        ap.error(f"--out must be a new directory: {args.out}")
    args.features_root = args.features_root.resolve()
    try:
        train, validation, datasets_of = resolve(args, layout, counts)
    except (ValueError, FileNotFoundError) as exc:
        print(f"lc_train_eval: the encoded data does not cover this run: {exc}", file=sys.stderr)
        return 2
    subset = lio.subset_record(args.system, counts, train, validation, datasets_of, layout.as_dict())
    cmd = train_command(args, counts)
    if args.dry_run:
        print(json.dumps({k: dict(count=v["count"], ids_sha256=v["ids_sha256"], validation=len(v["validation_ids"]))
                          for k, v in subset["scenes"].items()}, indent=1))
        print(" ".join(cmd))
        return 0
    args.out.mkdir(parents=True)
    (args.out/"subset.json").write_text(lc.finite_json(subset)+"\n", encoding="utf-8")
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
    else:
        training_run = args.training_run.resolve()
    t0 = time.time()
    scenes, examples, extra, bank_cache = {}, {}, {}, {}
    for key in layout.scenes(args.system):
        scenes[key], examples[key], extra[key] = score_key(args, key, validation[key], training_run, bank_cache)
    timings["eval_seconds"] = round(time.time()-t0, 1)
    record = dict(schema=lc.EVAL_SCHEMA, system=args.system, seed=args.seed, role=role, scene_train_counts=counts,
                  scenes=scenes, validation_ids={k: list(v) for k, v in validation.items()},
                  arm=args.arm, scale=args.scale, updates=args.updates, training_run=str(training_run),
                  train_command=cmd if args.training_run is None else None,
                  subset_sha256={k: v["ids_sha256"] for k, v in subset["scenes"].items()}, scoring=extra, timings=timings)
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

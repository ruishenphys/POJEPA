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
 4. score on validation (never test), per key: the E2 window table of the key's validation trajectories (registered starts,
    H = 8 and 16; physics_exam_v2.e2.windows.build with the key's scene code and the E2 action bank of each visible group);
    R1 per visible group (scene, body count) fitted on the true features of those trajectories at e2.readers.FIT_TICKS
    (model-independent, identical for every run of the curve, as the sheet says); the E2 resolvability filter with that R1's
    sigma; the run's answers from E3 (answers.answer_table with P2's registered-context predictor of the selected checkpoint,
    every row rolled out separately with exactly H future actions, own branch and u' branch); per-window errors from E3
    scoring.window_errors (QA1: ||yhat - y||, den ||y - y_start||; QA2 on the response vectors; Euclidean norm over all bodies'
    coordinates). D_pos at T = 8, 16 on the QA1-kept windows; D_resp at T = 8, 16 only when the key has QA2-kept windows at
    both horizons. Per trajectory numerator and denominator (0 / 0 for a trajectory without kept windows) -> lc_eval.json
    (lc-eval/1, plus validation_ids per key) and examples.json (one window per key: start, truth and predicted positions).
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
import numpy as np  # noqa: E402

DEFAULT_LAYOUT = ROOT/"configs"/"learning_curve"/"lc_prerun_layout.json"
ARMS = ("lf_full",)            # the sheet runs the main model only
SCALES = ("1m", "3m")
HORIZONS = (8, 16)             # T of the metrics (sheet section 4)
FREE_RECORD = "lc_eval_free.json"
CONTEXT_FLAGS = ("--scene-context", "32")   # registered 32-tick context, as every formal Stage 1 run (P2)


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
    line as the 2026-12-19 vast.ai benchmark, tools/make_small_validation_jobs.py), plus the registered 32-tick context."""
    if arm not in ARMS or scale not in SCALES:
        raise ValueError(f"arm must be one of {ARMS}, scale one of {SCALES}")
    import make_small_validation_jobs as jobs
    flag = jobs.SCALE_METHOD["methods"]["lf"][0]
    chosen = {t for t in flag.split() if t.startswith("--")}
    pins = [x for k, v in jobs.METHOD_DEFAULT_FLAGS if k not in chosen for x in (k, v)]
    return jobs.scale_flags(scale).split()+flag.split()+pins+list(CONTEXT_FLAGS)


def train_command(args, counts) -> list:
    return [sys.executable, str(ROOT/"run.py"), "run", "--physics-system", args.system,
            "--scene-train-counts", ",".join(f"{k}={n}" for k, n in counts.items()),
            "--condition", "po_jepa_full", *arm_flags(args.arm, args.scale), "--seed", str(args.seed),
            "--updates", str(args.updates), "--features-root", str(args.features_root), "--device", args.device,
            "--output", str(args.out/"train"),
            *(["--threads", str(args.threads)] if args.threads else []),
            *(["--smoke-eval-count", str(args.smoke_eval_count)] if args.smoke_eval_count else [])]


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


def load_predictor(training_run, device):
    """P2's registered-context predictor of a finished run (selected checkpoint), as a predict(zc, uc, uf, starts) callable."""
    from po_jepa.runtime import context_predict as cp
    predictor = cp.load_predictor(Path(training_run), device=device)

    def predict(zc, uc, uf, starts):
        return cp.predict_windows(predictor, zc, uc, uf, starts)
    ident = getattr(predictor, "identity", None)
    return predict, (ident() if callable(ident) else ident)


def score_key(args, key, population, predict, cache):
    """Metrics of one scene key: {metric: dict(trajectory_ids, numerator, denominator)}, one example window, extras.
    Windows: E2 window table of the key's validation trajectories (registered starts, H = 8 and 16). Answers: E3
    answer_table with the run's predictor; each body-count group is answered with its own R1 (the group is the registered
    one: the learning curve has no routing step, its readers are fitted per group on these validation trajectories)."""
    from po_jepa.physics_exam_v2 import answers, scoring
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
    sheets = [answers.answer_table(table.select(table.group == g), predict, trajectory, {g: (rdr[g], None)},
                                   lambda zc, g=g: g, counterfactual=True, batch=args.batch)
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
            ids = sorted({int(t) for t in table.trajectory_id[keep2]})
            metrics[f"D_resp_T{T}"] = dict(
                trajectory_ids=ids, numerator=errors_per_trajectory(e2v, table.trajectory_id, ids, keep2),
                denominator=errors_per_trajectory(table.den_qa2, table.trajectory_id, ids, keep2))
        if example is None and keep.any():
            i = int(np.flatnonzero(keep)[0])
            n = int(table.n_bodies[i])
            j = sheet.key_index()[(str(table.code[i]), int(table.trajectory_id[i]), int(table.start[i]), T)]
            example = dict(trajectory_id=int(table.trajectory_id[i]), start=int(table.start[i]), horizon=T,
                           y_start=table.y_start[i, :n].tolist(), y_true=table.y_end[i, :n].tolist(),
                           y_pred=sheet.y_r1[j, :n].tolist())
    if not ({"D_resp_T8", "D_resp_T16"} <= set(metrics)):
        metrics = {m: v for m, v in metrics.items() if not m.startswith("D_resp")}   # both horizons or neither (LC1)
    extra = dict(code=code, readers={g: r.record for g, r in rdr.items()}, windows=windows.counts(table),
                 window_sha256=table.sha256())
    return metrics, example, extra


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
    ap.add_argument("--batch", type=int, default=32, help="answer batch size")
    ap.add_argument("--threads", type=int, help="run.py --threads (CPU threads of the training process)")
    ap.add_argument("--smoke-eval-count", type=int, help="run.py smoke tier (with --updates 500): first n validation ids")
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
    predict, checkpoint = load_predictor(training_run, args.device)
    scenes, examples, extra, cache = {}, {}, {}, {}
    for key in layout.scenes(args.system):
        scenes[key], examples[key], extra[key] = score_key(args, key, validation[key], predict, cache)
    timings["eval_seconds"] = round(time.time()-t0, 1)
    record = dict(schema=lc.EVAL_SCHEMA, system=args.system, seed=args.seed, role=role, scene_train_counts=counts,
                  scenes=scenes, validation_ids={k: list(v) for k, v in validation.items()},
                  arm=args.arm, scale=args.scale, updates=args.updates, training_run=str(training_run),
                  train_command=cmd if args.training_run is None else None,
                  checkpoint=checkpoint, subset_sha256={k: v["ids_sha256"] for k, v in subset["scenes"].items()},
                  scoring=extra, timings=timings)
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

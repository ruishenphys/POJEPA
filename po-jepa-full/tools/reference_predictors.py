"""LEVAL: mean-frame and linear-extrapolation references on the formal evaluation matrix (evaluation only, no training
of any model, no GPU needed). Definitions: src/po_jepa/runtime/reference_predictors.py (rows identity, mean_frame,
dmd_noact_r64/256, dmdS_r64/256, as unified-plan/root-cause/results-1/scripts/rc_r1.py; LPHYS 2026-12-05: rows nn and
nn_noact, "copy the future of the nearest training sample").

Three subcommands:

  fit           (CPU, once per dataset) reads every TRAIN trajectory twice (mean frame and per-grid coefficients) and
                the --basis-trajectories evenly spaced ones once more per grid (PCA basis), for grids 16, 12 and 8.
                Writes <output>/fit.pt (mean frames, rank-256 bases, linear maps; about 0.7 GB at 1408 channels),
                <output>/nn_library.pt (LPHYS: the rank-256 coefficients of every train frame at grids 16, 12 and 8,
                float32, and the per-tick actions: about 3 * train * 33 * 256 * 4 bytes, 0.16 GB at 1,600 train
                trajectories) and <output>/fit.json (identity, fit and basis trajectories, variance explained, peak
                memory, the SHA of nn_library.pt).
                Memory: about 4 * basis * 33 * 256 * 1408 bytes for the grid-16 library (3.0 GB at the default 64), plus
                the three bases (0.7 GB) and the coefficients (24 * train * 33 * 256 bytes, 0.3 GB at 1,600 train
                trajectories): about 4-5 GB at the defaults. Time: dominated by reading the features 2 + 3 x basis/train
                times (each read checks the feature file's SHA); under an hour per 2,000-trajectory scene (est.).
  evaluate      (CPU) every POINT query of the formal evaluation matrix (evaluation.build_index: test trajectories x
                registered starts x T in 1, 2, 3, 4, 8, 12 at grids 16 and 12, T in 1, 2, 4, 8 at grid 8; the SCD pair
                queries carry no future distance and are left out): one row per query, keyed by the query exactly as
                the evaluation rows (query = trajectory_id, start_tick, duration_cycles, grid_size, kind), with the
                distance of every reference row, and a summary per grid and duration (window means and gain = 1 - mean /
                mean identity). --identity-job <job> compares the identity row with the stored future_jepa_distance of
                that job's `identity` evaluation (runbook Part A3) on every query: must agree to 1e-6 (prints OK).
  action-check  (CPU or GPU) the same references through tools/action_check.py's evaluate (grid 16, T = 1, 2, 4, 8,
                validation or test windows, with --truth and --probe): one action_check report per reference row,
                condition "reference:<row>", job_dir/seed/updates/best null, so that tables built from action_check
                reports can carry the reference rows. The rows that take actions (dmdS, nn) respond to
                swap/zero/negate; the others do not.
The nn rows (LPHYS) read the neighbour's real future frame from the train cache given as --features (the same cache
the fit was made on; each train trajectory's file is hashed once per process when it is first used).

Usage:
  python tools/reference_predictors.py fit --system van_der_pol --trajectories 2000 --features ../features-v7/van_der_pol-2000 \\
      --output <out>/reference-fit/van_der_pol
  python tools/reference_predictors.py evaluate --fit <out>/reference-fit/van_der_pol --features ../features-v7/van_der_pol-2000 \\
      --output <out>/reference/van_der_pol-test.json [--identity-job <job of the identity condition>]
  python tools/reference_predictors.py action-check --fit <out>/reference-fit/van_der_pol --features ../features-v7/van_der_pol-2000 \\
      --split test --truth <truth>.json --probe <probe> --output-dir <out>/reference-action-check/van_der_pol-test
Base 33-frame scenes only (no timing, space-sampling or long-horizon knobs). Every output refuses to be overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
try:
    import resource    # POSIX only; on Windows the peak memory is recorded as unavailable (null), never estimated
except ImportError:
    resource = None
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
KIND = "reference_predictors"
FIT_KIND = "reference_predictors_fit"
IDENTITY_TOLERANCE = 1e-6


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--system", required=True)
    f.add_argument("--variant", default="")
    f.add_argument("--trajectories", type=int, required=True)
    f.add_argument("--basis-trajectories", type=int, default=64, help="train trajectories (evenly spaced) for the PCA basis")
    f.add_argument("--output", type=Path, required=True, help="fit directory (must not exist)")
    e = sub.add_parser("evaluate")
    e.add_argument("--output", type=Path, required=True, help="result JSON (must not exist)")
    e.add_argument("--limit", type=int, default=None, help="only the first N test trajectories (quick look)")
    e.add_argument("--identity-job", type=Path, help="a run.py job of the identity condition: compare the identity row")
    c = sub.add_parser("action-check")
    c.add_argument("--split", required=True, choices=("validation", "test"))
    c.add_argument("--truth", type=Path, required=True, help="tools/action_check.py truth JSON of the same dataset and split")
    c.add_argument("--probe", type=Path, help="state-readout probe directory (as tools/action_check.py run)")
    c.add_argument("--output-dir", type=Path, required=True, help="one action_check JSON per reference row (must not exist)")
    c.add_argument("--limit", type=int, default=None, help="as tools/action_check.py (test split: a multiple of 10)")
    for s in (f, e, c):
        s.add_argument("--features", type=Path, required=True, help="main-experiment cache of the base scene (33 frames)")
        s.add_argument("--device", default="cpu")
    for s in (e, c):
        s.add_argument("--fit", type=Path, required=True, help="directory written by `fit`")
    a = p.parse_args(argv)
    if a.command == "fit" and a.basis_trajectories < 2:
        p.error("--basis-trajectories must be at least 2")
    if a.command != "fit" and a.limit is not None and a.limit < (2 if a.command == "action-check" else 1):
        p.error("--limit too small")
    return a


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def _peak_gb():
    if resource is None:
        return None    # not measurable on this platform
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2)    # Linux: kilobytes


def _refuse_sampling(spec):
    from po_jepa import systems
    if spec.knobs.horizon != systems.TICKS or spec.knobs.changes_timing() or spec.knobs.changes_space():
        raise SystemExit(f"{spec.tag} has a long-horizon, timing or space-sampling knob: references need a 33-frame base scene")


def _eps():
    from po_jepa.runtime import comparison
    return comparison.build_condition("identity", "cpu")[1]


# ---------------------------------------------------------------- fit

def evenly(ids, count):
    """`count` of `ids` evenly spaced (all of them when count >= len(ids)); as action_check.train_subset."""
    ids = list(ids)
    return ids if count >= len(ids) else [ids[int(i*len(ids)/count)] for i in range(count)]


def read_train(features, approved, tid):
    """(raw [33, 256, E] float32 tensor, per-tick commanded physical actions [32, m] float64) of one TRAIN trajectory;
    cache identity checked. Uncached read (the reader's memo would keep every trajectory mapped)."""
    import numpy as np
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import cache
    raw, m, sha = cache._read_complete_cache_uncached(Path(features)/f"{tid:04d}")
    if (tid not in datasets.active().split_range("train") or m["trajectory_id"] != tid or m["split"] != "train"
            or sha != approved["manifest_sha256_by_id"][tid] or m["generation"]["evidence_role"] != "real_frozen_encoder"):
        raise SystemExit(f"trajectory {tid}: not a real train cache of {datasets.active().tag}")
    c = m["controls"]
    if c["units"] != "simulation_position_per_second":
        raise SystemExit(f"trajectory {tid}: unknown control units")
    u = np.zeros((raw.shape[0]-1, len(c["values"][0])))
    for a, b, v in zip(c["starts_ticks"], c["ends_ticks"], c["values"]):
        u[a:b] = v
    return torch.from_numpy(np.array(raw, dtype=np.float32)), u


def fit(features, basis_count, device, log=print):
    """Returns (fits {grid: dict(mu, basis, eigenvalues, maps)}, record) on the active dataset's train split."""
    import numpy as np
    import torch
    from po_jepa import datasets, systems
    from po_jepa.runtime import data, reference_predictors as rp
    spec = datasets.active()
    approved = data.approved_cache_metadata(features, splits=("train",))
    eps = float(_eps().layer_norm_epsilon)
    ids = list(spec.split_range("train"))
    basis_ids = evenly(ids, basis_count)
    frames_each = systems.TICKS+1
    if len(basis_ids)*frames_each-1 < max(rp.RANKS):
        raise SystemExit(f"the basis library has {len(basis_ids)*frames_each} frames; rank {max(rp.RANKS)} needs at least "
                         f"{max(rp.RANKS)+1} (raise --basis-trajectories)")
    started = time.perf_counter()
    feats = lambda raw, g: rp.ln_flat(rp.to_grid(raw.to(device), g), eps)
    # pass 1: mean LN frame of every grid over every frame of every train trajectory
    sums = {}
    for i, tid in enumerate(ids):
        raw, _ = read_train(features, approved, tid)
        for g in rp.GRIDS:
            f = feats(raw, g).double().sum(0).cpu()
            sums[g] = f if g not in sums else sums[g]+f
        if (i+1) % 200 == 0:
            log(f"  mean frame: {i+1}/{len(ids)} trajectories ({time.perf_counter()-started:.0f} s)")
    frames = len(ids)*(raw.shape[0])
    mu = {g: (s/frames).float() for g, s in sums.items()}
    # PCA basis of each grid from the basis trajectories (re-read per grid: one grid's library in memory at a time)
    bases, eigen, var = {}, {}, {}
    for g in rp.GRIDS:
        library = torch.cat([feats(read_train(features, approved, tid)[0], g).cpu() for tid in basis_ids])
        bases[g], eigen[g], var[g] = rp.basis(library, mu[g], max(rp.RANKS))
        del library
        log(f"  grid {g}: basis from {len(basis_ids)*raw.shape[0]} frames, variance explained {var[g]} "
            f"({time.perf_counter()-started:.0f} s)")
    # pass 2: coefficients of every train frame, one-tick transitions, linear maps
    coef = {g: [] for g in rp.GRIDS}
    actions = []
    for i, tid in enumerate(ids):
        raw, u = read_train(features, approved, tid)
        actions.append(torch.from_numpy(u))
        for g in rp.GRIDS:
            coef[g].append(((feats(raw, g)-mu[g].to(device))@bases[g].to(device)).double().cpu())
        if (i+1) % 200 == 0:
            log(f"  coefficients: {i+1}/{len(ids)} trajectories ({time.perf_counter()-started:.0f} s)")
    u = torch.cat(actions)
    fits, coefs, library = {}, {}, {}
    for g in rp.GRIDS:
        c = torch.stack(coef[g])                                      # [n, 33, rmax]
        maps = rp.fit_maps(c[:, :-1].reshape(-1, c.shape[-1]), c[:, 1:].reshape(-1, c.shape[-1]), u)
        fits[g] = dict(mu=mu[g], basis=bases[g], eigenvalues=eigen[g], maps=maps["maps"])
        coefs[g] = maps["action_coef"]
        library[g] = c.float()                                        # LPHYS: the nn rows' search space
    transfers = {str(g): None if rp.transfer_for(g) is None else rp.transfer_for(g).method for g in rp.GRIDS}
    record = dict(fit_trajectories=ids, basis_trajectories=basis_ids, frames_per_trajectory=int(raw.shape[0]),
                  ranks=list(rp.RANKS), grids=list(rp.GRIDS), transfers=transfers, layer_norm_epsilon=eps, ridge=rp.RIDGE,
                  variance_explained={str(g): var[g] for g in rp.GRIDS},
                  action_coef={str(g): {str(r): v for r, v in coefs[g].items()} for g in rp.GRIDS},
                  grid_note=rp.GRID_NOTE, action_note=rp.ACTION_NOTE, nn_note=rp.NN_NOTE,
                  seconds=round(time.perf_counter()-started, 1), peak_rss_gb=_peak_gb())
    record["_nn_library"] = dict(coef=library, actions=torch.stack(actions))     # popped by cmd_fit
    return fits, record


def _pack(fits):
    """fit.pt payload: plain tensors under string keys (torch.load weights_only)."""
    return {str(g): dict(mu=f["mu"], basis=f["basis"], eigenvalues=f["eigenvalues"],
                         maps={f"{r}:{k}": w for (r, k), w in f["maps"].items()}) for g, f in fits.items()}


def _unpack(payload):
    return {int(g): dict(mu=f["mu"], basis=f["basis"], eigenvalues=f["eigenvalues"],
                         maps={(int(k.split(":")[0]), k.split(":")[1]): w for k, w in f["maps"].items()})
            for g, f in payload.items()}


def cmd_fit(a):
    import torch
    from po_jepa import datasets, variants
    from po_jepa.runtime import data
    spec = datasets.active()
    _refuse_sampling(spec)
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    approved = data.approved_cache_metadata(a.features, splits=("train",))
    fits, record = fit(a.features, a.basis_trajectories, a.device)
    library = record.pop("_nn_library")
    tmp = a.output.with_name(a.output.name+".partial")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    torch.save(_pack(fits), tmp/"fit.pt")
    torch.save(dict(coef={str(g): c for g, c in library["coef"].items()}, actions=library["actions"],
                    trajectories=torch.tensor(record["fit_trajectories"], dtype=torch.int64)), tmp/"nn_library.pt")
    meta = dict(kind=FIT_KIND, dataset=spec.tag, dataset_env=os.environ["PO_JEPA_DATASET"], system=spec.system,
                variant=spec.variant, tubelet=variants.tubelet_label(spec.system, spec.knobs),
                cache_identity=dict(encode_report_sha256=approved["encode_report_sha256"]),
                fit_pt_sha256=_sha(tmp/"fit.pt"), nn_library_sha256=_sha(tmp/"nn_library.pt"),
                **record, scientific_conclusions_verified=False)
    _write(tmp/"fit.json", meta)
    tmp.replace(a.output)
    print(f"{spec.tag}: references fitted on {len(record['fit_trajectories'])} train trajectories (basis "
          f"{len(record['basis_trajectories'])}), grids {record['grids']}, {record['seconds']} s, peak memory "
          f"{'n/a' if record['peak_rss_gb'] is None else record['peak_rss_gb']} GB -> {a.output}")
    return meta


def load_fit(folder, features, split):
    """(fits, meta) of a fit directory, bound to the active dataset and to the cache given as --features."""
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import data
    folder = Path(folder)
    meta = json.loads((folder/"fit.json").read_text())
    spec = datasets.active()
    if meta.get("kind") != FIT_KIND or meta.get("dataset") != spec.tag:
        raise SystemExit(f"--fit is not a reference fit of {spec.tag}")
    if _sha(folder/"fit.pt") != meta["fit_pt_sha256"]:
        raise SystemExit("--fit: fit.pt differs from its fit.json")
    approved = data.approved_cache_metadata(features, splits=(split,))
    if meta["cache_identity"]["encode_report_sha256"] != approved["encode_report_sha256"]:
        raise SystemExit("--features is not the cache the references were fitted on")
    if set(meta["fit_trajectories"]) - set(spec.split_range("train")):
        raise SystemExit("--fit records trajectories outside the train split")
    fits = _unpack(torch.load(folder/"fit.pt", map_location="cpu", weights_only=True))
    meta["_folder"] = str(folder)
    return fits, meta


def load_library(folder, features, meta):
    """LPHYS: the nn rows' NeighbourLibrary of a fit directory; its frames are read from the train cache `features` (the
    cache the fit was made on: the caller has checked the encode report through load_fit), with the same identity checks
    as read_train. A fit written before LPHYS has no nn_library.pt: refused (rerun fit)."""
    import numpy as np
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import cache, data, reference_predictors as rp
    folder = Path(folder)
    if "nn_library_sha256" not in meta or not (folder/"nn_library.pt").exists():
        raise SystemExit("--fit has no nearest-neighbour library (written before LPHYS): rerun `fit` at this commit")
    if _sha(folder/"nn_library.pt") != meta["nn_library_sha256"]:
        raise SystemExit("--fit: nn_library.pt differs from its fit.json")
    payload = torch.load(folder/"nn_library.pt", map_location="cpu", weights_only=True)
    ids = payload["trajectories"].tolist()
    if ids != meta["fit_trajectories"]:
        raise SystemExit("--fit: the library's trajectories are not the fit trajectories")
    approved = data.approved_cache_metadata(features, splits=("train",))
    spec = datasets.active()
    train = spec.split_range("train")
    verified = {}                          # tid -> (mtime_ns, size) of its three cache files when it was fully checked

    def frame(tid, tick):
        path = Path(features)/f"{tid:04d}"
        # Codex LPHYS1-r2: the same invalidation as cache._read_complete_cache (a failure marker on every read; the state
        # of COMPLETE.json, manifest.json and raw_z.npy as the key), without keeping the verified arrays in memory
        if (path/"failure.json").exists():
            raise SystemExit(f"trajectory {tid}: the train cache has a retained failure marker")
        stat = tuple((s.st_mtime_ns, s.st_size) for s in ((path/n).stat() for n in ("COMPLETE.json", "manifest.json", "raw_z.npy")))
        if verified.get(tid) != stat:
            # full identity check once per file (uncached: the reader's memo would keep up to 1,600 files mapped), against
            # the fit's dataset even while a caller has another one active (state_readout trajectory on the long set)
            old = datasets._set_for_tests(spec)
            try:
                raw, m, sha = cache._read_complete_cache_uncached(path)
            finally:
                datasets._set_for_tests(old)
            if (tid not in train or m["trajectory_id"] != tid or m["split"] != "train"
                    or sha != approved["manifest_sha256_by_id"][tid] or m["generation"]["evidence_role"] != "real_frozen_encoder"):
                raise SystemExit(f"trajectory {tid}: not a real train cache of {spec.tag}")
            del raw
            verified[tid] = stat
        raw = np.load(path/"raw_z.npy", allow_pickle=False, mmap_mode="r")
        if not 0 <= tick < raw.shape[0]:
            raise ValueError("library frame outside the trajectory")
        out = torch.from_numpy(np.array(raw[tick:tick+1], dtype=np.float32, copy=True))
        del raw
        return out
    return rp.NeighbourLibrary({int(g): c for g, c in payload["coef"].items()}, payload["actions"], ids, frame)


def build_rows(fits, eps, features, meta, rows=None, device="cpu"):
    """{row: ReferencePredictor} for `rows` (default ALL_ROWS); the nn rows get the library of the fit."""
    from po_jepa.runtime import reference_predictors as rp
    rows = rp.ALL_ROWS if rows is None else tuple(rows)
    library = None
    if any(r in rp.NN_ROWS for r in rows):
        library = load_library(meta["_folder"], features, meta)
    return {r: rp.ReferencePredictor(r, fits, eps, library if r in rp.NN_ROWS else None).to(device).eval() for r in rows}


def _fit_record(folder, meta):
    return dict(path=str(folder), fit_json_sha256=_sha(Path(folder)/"fit.json"), fit_pt_sha256=meta["fit_pt_sha256"],
                nn_library_sha256=meta.get("nn_library_sha256"),
                fit_trajectories=len(meta["fit_trajectories"]), basis_trajectories=len(meta["basis_trajectories"]),
                variance_explained=meta["variance_explained"], transfers=meta["transfers"])


# ---------------------------------------------------------------- evaluate

def point_queries(limit=None):
    """The point queries of evaluation.build_index (optionally the first `limit` test trajectories)."""
    from po_jepa import datasets
    from po_jepa.runtime import evaluation
    queries = [q for q in evaluation.build_index() if q.kind == "point"]
    if limit is not None:
        keep = set(sorted(datasets.active().split_range("test"))[:limit])
        queries = [q for q in queries if q.trajectory_id in keep]
    return queries


def evaluate(models, config, features, queries, device):
    """One row per query: dict(query, stratum, values={row: distance}, source[, neighbours={nn row: [train trajectory,
    start tick]}])."""
    from dataclasses import asdict
    from po_jepa.runtime import comparison, evaluation, reference_predictors as rp
    rows = []
    for q in queries:
        window = evaluation.load_test_window(features, q, device)
        evaluation._recipient(window, q)
        raw, target, grid = evaluation.spatial_view(window, q.grid_size)
        x = window.inputs
        values, neighbours = {}, {}
        for name, model in models.items():
            prediction = model(raw, x.controls, x.duration, grid)
            values[name] = float(comparison.jepa_distance(prediction, target, config=config).per_sample[0])
            if getattr(model, "row", None) in rp.NN_ROWS:
                neighbours[name] = list(model.last[:2])
        row = dict(query=asdict(q), stratum=q.stratum, values=values,
                   source=dict(manifest_sha256=window.provenance["actual_manifest_sha256"]))
        if neighbours:
            row["neighbours"] = neighbours
        rows.append(row)
    return rows


def stored_identity(job_dir):
    """{(trajectory, start, T, grid): future_jepa_distance} of the point rows of a job's identity evaluation."""
    folder = Path(job_dir)/"evaluation"/"identity"/"rows"
    if not folder.is_dir():
        raise SystemExit(f"{folder} not found: --identity-job must be a run.py job of the identity condition")
    out = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        q = row["query"]
        if q["kind"] == "point" and row["status"] == "ok":
            out[(q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]), q["grid_size"])] = row["values"]["future_jepa_distance"]
    return out


def identity_check(rows, stored):
    """identity row against the stored identity evaluation: compared queries, largest |difference|, agrees (every query
    compared and within IDENTITY_TOLERANCE)."""
    key = lambda q: (q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]), q["grid_size"])
    shared = [(r["values"]["identity"], stored[key(r["query"])]) for r in rows if key(r["query"]) in stored]
    worst = max((abs(a-b) for a, b in shared), default=None)
    return dict(queries=len(rows), compared=len(shared), max_abs_difference=worst, tolerance=IDENTITY_TOLERANCE,
                agrees=bool(shared) and len(shared) == len(rows) and worst <= IDENTITY_TOLERANCE)


def table(summary):
    from po_jepa.runtime import reference_predictors as rp
    f = lambda v: "-" if v is None else f"{100*v:6.1f}"
    rows = [r for r in rp.ALL_ROWS[1:] if summary and r in summary[0]["gain"]]
    lines = ["grid  T  windows  gain % " + "  ".join(f"{r:>14}" for r in rows)]
    for s in summary:
        lines.append(f"{s['grid_size']:>4} {s['duration_cycles']:>3g} {s['windows']:>8}         "
                     + "  ".join(f"{f(s['gain'][r]):>14}" for r in rows))
    return "\n".join(lines)


def cmd_evaluate(a):
    from po_jepa import datasets
    from po_jepa.runtime import reference_predictors as rp
    spec = datasets.active()
    _refuse_sampling(spec)
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    started = time.perf_counter()
    fits, meta = load_fit(a.fit, a.features, "test")
    config = _eps()
    models = build_rows(fits, config.layer_norm_epsilon, a.features, meta, device=a.device)
    queries = point_queries(a.limit)
    rows = evaluate(models, config, a.features, queries, a.device)
    summary = rp.summarize(rows)
    check = None if a.identity_job is None else identity_check(rows, stored_identity(a.identity_job))
    report = dict(kind=KIND, dataset=spec.tag, split="test", limit=a.limit, rows_definition=list(rp.ALL_ROWS),
                  fit=_fit_record(a.fit, meta), grid_note=rp.GRID_NOTE, action_note=rp.ACTION_NOTE, nn_note=rp.NN_NOTE,
                  excluded="the SCD pair queries of the evaluation matrix (no future distance)",
                  identity_check=check, identity_job=None if a.identity_job is None else str(a.identity_job),
                  summary=summary, rows=rows, device=str(a.device), seconds=round(time.perf_counter()-started, 1),
                  scientific_conclusions_verified=False)
    _write(a.output, report)
    print(f"{spec.tag} test: references on {len(rows)} point queries -> {a.output}")
    if check is not None:
        print("identity against the identity evaluation: "
              f"{check['compared']} of {check['queries']} queries compared, max |difference| = {check['max_abs_difference']}: "
              f"{'OK' if check['agrees'] else 'DIFFERS OR INCOMPLETE (look at this before using the numbers)'}")
    print(table(summary))
    if check is not None and not check["agrees"]:
        # Codex LEVAL1: the identity agreement is an acceptance check, so it fails the command (the report is written)
        raise SystemExit(f"identity rows differ from {a.identity_job} or are incomplete: the references are not on the "
                         f"evaluation's windows; see identity_check in {a.output}")
    return report


# ---------------------------------------------------------------- action-check format

def cmd_action_check(a, precheck=None):
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import action_check, reference_predictors as rp
    import action_check as tool
    spec = datasets.active()
    _refuse_sampling(spec)
    if a.output_dir.exists():
        raise SystemExit(f"{a.output_dir} exists, not overwriting")
    device = torch.device(a.device)
    manifest = tool.delivery_manifest(precheck)     # ACTS1 (Codex P2): the code is checked before the fit or truth is read
    fits, meta = load_fit(a.fit, a.features, a.split)
    config = _eps()
    truth = tool.load_truth(a.truth, a.split, a.features, a.limit)
    keys = tool.limited_keys(a.split, a.limit)
    probe = probe_meta = None
    if a.probe is not None:
        probe, probe_meta = tool._load_probe(a.probe, a.split, keys, truth["cache_identity"]["encode_report_sha256"])
        probe = probe.to(device)
    fits16 = {16: fits[16]}
    models = build_rows(fits16, config.layer_norm_epsilon, a.features, meta, device=device)
    tmp = a.output_dir.with_name(a.output_dir.name+".partial")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for row in rp.ALL_ROWS:
        started = time.perf_counter()
        model = models[row]
        rows = tool.evaluate(model, config, a.features, a.split, truth, probe, device)
        groups = action_check.report_groups(rows)
        report = dict(kind="action_check", status=tool.STATUS_OK, dataset=spec.tag, split=a.split, limit=a.limit,
                      units=truth["units"], job_dir=None, condition=f"reference:{row}", seed=None, updates=None, variant={},
                      delivery_manifest_sha256=manifest, best=None,
                      registration_sha256=None, reference=dict(_fit_record(a.fit, meta), row=row, grid_note=rp.GRID_NOTE,
                                                                action_note=rp.ACTION_NOTE,
                                                                **(dict(nn_note=rp.NN_NOTE) if row in rp.NN_ROWS else {})),
                      truth_sha256=hashlib.sha256(a.truth.read_bytes()).hexdigest(),
                      probe=None if probe_meta is None else tool.probe_record(a.probe, probe_meta),
                      readout_note=None if probe_meta is None else action_check.READOUT_NOTE,
                      action_alignment=tool.ACTION_ALIGNMENT, negate_bounds=truth.get("negate_bounds"),
                      **groups, evaluation_check=None, rows=rows, device=str(device),
                      seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
        _write(tmp/f"{row}.json", report)
        o = groups["overall"]
        print(f"{spec.tag} {a.split} reference:{row}: {len(rows)} windows, gain main {action_check.number(o.get('gain:main'))}, "
              f"screen {groups['screen']['flag']}")
    tmp.replace(a.output_dir)
    print(f"-> {a.output_dir}")


def main(argv=None):
    a = _parse(argv)
    sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tools"))
    # the dataset and protocol environment must be set before po_jepa is imported for the first time
    if a.command == "fit":
        os.environ["PO_JEPA_DATASET"] = f"{a.system}{'~'+a.variant if a.variant else ''}:{a.trajectories}"
    import action_check as tool
    precheck = tool.manifest_precheck() if a.command == "action-check" else None   # before fit.json is read (ACTS1)
    if a.command != "fit":
        os.environ["PO_JEPA_DATASET"] = json.loads((a.fit/"fit.json").read_text())["dataset_env"]
    os.environ.setdefault("PO_JEPA_PROTOCOL", "v7")
    from po_jepa import datasets
    if datasets.active().tag != datasets.parse(os.environ["PO_JEPA_DATASET"]).tag:     # tests call main several times
        datasets._set_for_tests(datasets.parse(os.environ["PO_JEPA_DATASET"]))
    if a.command == "action-check":
        cmd_action_check(a, precheck)
    else:
        {"fit": cmd_fit, "evaluate": cmd_evaluate}[a.command](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

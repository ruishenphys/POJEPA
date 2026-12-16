"""PEXAM7: write the inputs of the Stage 1 exam judgement (pexam6_judge.py) from window-level answers. Evaluation only; numpy.

Spec §12 (unified-plan/physics-exam/2026-12-15_physics-exam-spec.md); prereg v1.2 §8.0, §8.3, §8.5, §7 notes two to four and §9
(unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md). Core: src/po_jepa/physics_exam_inputs.py.

Two sets of windows (prereg §9): the LAW SUBSET (the 30 lowest test trajectories; the validation's wrong-law reference answers exist
only there) and the FULL SET (all 200 test trajectories; true-law references only). theta_k, admission, tier verdicts and
absolute.json are computed on the law subset; per-trajectory sums, amplitude bins, strata and count tables on the full set, over the
cells the validation admitted at the medium tier. Full-set e* is never compared with theta_k.

Reads, per table (ID / combo / extrap):
  <root>/<table>/expected.json   {arm: [scene folder names or base names]}: the scenes each arm is planned to run in this table, from the
        job table, fixed before training. Verdicts are never formed over a smaller family than this (prereg §7 note three, 19).
and per scene folder <root>/<table>/<scene dataset string>/windows/:
  scene.npz        law subset, model-independent (exported from the validation answers, the dphys replay and the tier report):
        wins [W, 2] (trajectory, start tick); times [NT]; doses [P] ascending; first_diff [W] (first tick, relative to the window
        start, at which u' differs from u; < 0 = never within the longest horizon); optional donors [W];
        "truth|<q>" [W, 2, NT, y] (axis 1: 0 = u, 1 = donor u');
        per reference readout ro in fine_main, fine_cf, coarse_main[, native12_main] and quantity q (y, or pos / vel):
        "<ro>|<q>.floor", ".static" [W, NT] window errors of the perception floor and of static / action-blind under the main reader;
        ".dir" [J, P, W, NT] window errors of the direction laws; ".d" [J, P, W, NT] their physical consequence d_w; ".m" [W, NT]
        the motion amplitude m_w (spec §12.1); ".adm" [NT, 3] tier admission (light, medium, heavy; spec §12.4, final verdict of the
        validation); ".theta" [NT, 3] the validation report's theta_k (nan = undefined); optional ".theta_ci" [NT, 3, 2] its resampled
        2.5 / 97.5 percentiles and "reps" (draws of the report): cross-checked when --draws equals reps;
        answers_sha256, "reader_sha256|<grid>|<q>" (strings; grid in fine, coarse[, native12]).
  scene_full.npz   full set, model-independent (exported from the validation chain's true-law-only pass over all test trajectories):
        wins, times, first_diff, donors, "truth|<q>" as above; "<ro>|<q>.floor", ".static", ".m" [W, NT] for the same readouts and
        quantities (no .dir / .d / .adm / .theta: admission is the law subset's); optional win_param_names [P], win_params [W, P];
        answers_sha256 (of the true-law answers file), "reader_sha256|<grid>|<q>" (must equal scene.npz's).
        Before anything is written the overlap check of prereg §9.3 must pass (law-subset windows present in both files: same donors
        and first_diff, simulator truth and m_w equal to 1e-9, per-cell mean floor and static within --tol of the cell's s - f).
        Without scene_full.npz only the law-subset outputs of that scene are written (absolute.json, admission_tiers.json): no
        relative comparison there (prereg §9.3: never fall back to the law subset).
  <arm>_seed<seed>.npz   one run's answers on ALL windows of the full set (replacement seeds 1706 / 1707 alike):
        wins [W, 2] (same set as scene_full.npz, any order); times [NT];
        "<grid>|<q>.pred" [W, 2, NT, y] main-reader output on the model's predicted features, grid in fine, coarse[, native12];
        "stepwise|<q>.pred" [W, NT, y] (fine grid, action u, rolled step by step; the T = 1 column is not used);
        "<grid>|<q>.real" [W, NT, y] and "<grid>|<q>.start" [W, y], required for every grid answered: the same reader on the REAL
        future / start features of the cache the model was fed from. Feature check of prereg §9.3: per cell, the window-mean error
        of these readings must be within --tol (0.01) of the cell's s - f from the scene file's perception floor / static, on the
        full set; else the run is refused (encoder, pair/dup or data set differ from the validation's);
        answers_sha256 = scene_full.npz's (scene.npz's when there is no full set) and "reader_sha256|<grid>|<q>" of every grid and
        quantity answered must equal the scene files' (stepwise uses the fine reader); other string keys are copied to the notes.
        Optional strings for provenance.json (prereg §7 note seven item 30 (c)), copied as is, JSON decoded, null when absent:
        evaluation_source_sha256, tool_sha256, train_delivery_manifest_sha256, eval_delivery_manifest_sha256,
        train_consumer_sha256 (run answers); evaluation_source_sha256, tool_sha256 (scene files).
Writes (the layout in pexam6_judge.py's header):
  <table>/provenance.json        runs["<arm>/<scene>/seed<seed>"], reference["<scene>"] (scene_full.npz), law_subset["<scene>"]
                                 (scene.npz): the strings above plus file_sha256 of the source file; score_inputs.tool_sha256 =
                                 digests of this tool's files. Recorded only; the judgement decides whether they agree.
  full set, per scene:
  <scene>/reference.npz, <arm>_seed<seed>.npz   cells "dim|readout|T|q" and "trend|<stratum>|<T>|<q>", ids = the full set's trajectories
  <scene>/admitted.json          the cells of the full-set analyses: admitted at the medium tier by the validation (law subset) and
                                 with a positive denominator s - f on the full set and in every registered draw (prereg §9.2 (i))
  <scene>/full_set_cells.json    {cells, excluded ((i)), low_range (range < 0.5 on the full set, (ii): used and listed),
                                 cells_range_ok (cells without (ii), for the judgement's extra descriptive result)}
  <scene>/trend_bins.json, trend_counts.json   horizons, octile edges, strata; model-independent count table with the support bins
  <scene>/overlap_check.json, subset_representativeness.json   prereg §9.3 check; §9.4 table (floor, static, range, m_w medians,
                                 parameter means on both sets)
  law subset:
  <scene>/admission_tiers.json   {tier: {dim: [admitted cells]}}, model-independent (placeholders of missing / diverged runs)
  <table>/absolute.json          {arm: {scene: {seed: {dim: {tier: {p, n_cells, all_cells_pass, verdict, holm, family}}}}}}, judged on
        the 30-trajectory law subset. Every run (1706 / 1707 too), five dimensions, three tiers. verdict is given for the original
        seeds only, with the family "one (arm, seed) over all scenes of expected.json" (prereg §7 note three, 17-19), null when that
        (arm, seed) misses a scene; replacement seeds get null (the judgement forms their families).
  <table>/absolute_detail.json   per-cell e*, theta_k, upper bound, p (law subset); e* of the accuracy and causal cells on both sets side
                                 by side (prereg §9.4, descriptive); dimension scores (full set); feature-check gaps
usage: python -I pexam7_inputs.py --root DIR [--draws 2000] [--tol 0.01] [--prune]
"""
import argparse, hashlib, json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
from po_jepa import physics_exam_inputs as X, physics_exam_relative as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCENE_FILE, FULL_FILE = "scene.npz", "scene_full.npz"
# per-scene outputs that exist only with a full-set scene file
FULL_OUTPUTS = ("reference.npz", "admitted.json", "full_set_cells.json", "trend_bins.json", "trend_counts.json", "overlap_check.json",
                "subset_representativeness.json")


def _strings(z, skip=()):
    return {k: str(z[k]) for k in z.files if z[k].dtype.kind in "US" and z[k].ndim == 0 and k not in skip}


PROVENANCE_FILE = "provenance.json"
RUN_PROVENANCE = ("evaluation_source_sha256", "tool_sha256", "train_delivery_manifest_sha256", "eval_delivery_manifest_sha256",
                  "train_consumer_sha256")
REFERENCE_PROVENANCE = ("evaluation_source_sha256", "tool_sha256")
SELF_FILES = ("tools/physics_exam_dwad/pexam7_inputs.py", "src/po_jepa/physics_exam_inputs.py", "src/po_jepa/physics_exam_relative.py",
              "src/po_jepa/physics_exam_tiers.py")


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance_of(meta, keys, path):
    """Prereg §7 note seven item 30 (c): what the producer of an answers / scene file registered about its own code, copied as is
    (a JSON string is decoded); a key the file does not carry is null. Nothing is judged here: the judgement compares them."""
    out = {}
    for k in keys:
        v = meta.get(k)
        if v is not None:
            try:
                v = json.loads(v)
            except ValueError:
                pass
        out[k] = v
    out["file_sha256"] = file_sha(path)
    return out


def load_pack(path, sub=None):
    """sub=None: the law-subset file. sub = the law-subset pack: the full-set file (reference only; admission taken from sub)."""
    z = np.load(path)
    ref, truth = {}, {}
    names = ("floor", "static", "m")+(("dir", "d", "adm", "theta") if sub is None else ())
    for k in z.files:
        if k.startswith("truth|"):
            truth[k.split("|", 1)[1]] = z[k]
        elif k.endswith(".floor"):
            ro, q = k[:-6].split("|")
            ref[(ro, q)] = {n: z[f"{ro}|{q}.{n}"] for n in names}
            if sub is None and f"{ro}|{q}.theta_ci" in z.files:
                ref[(ro, q)]["theta_ci"] = z[f"{ro}|{q}.theta_ci"]
    extra = dict(first_diff=z["first_diff"] if "first_diff" in z.files else None, meta=_strings(z),
                 donors=z["donors"] if "donors" in z.files else None,
                 params=(z["win_param_names"], z["win_params"]) if "win_params" in z.files and z["win_params"].shape[1] else None)
    if sub is not None:
        return X.reference_only(sub, z["wins"], ref, truth, **extra)
    pack = X.ScenePack(z["wins"], z["times"], z["doses"], ref, truth, **extra)
    pack.meta_reps = int(z["reps"]) if "reps" in z.files else None
    return pack


def load_answers(path, sub, full, tol):
    """-> (answers on the law subset, answers on the full set or None)."""
    z = np.load(path)
    pick = lambda suffix: {tuple(k[:-len(suffix)].split("|")): z[k] for k in z.files if k.endswith(suffix)}       # noqa: E731
    pred, real, start = pick(".pred"), pick(".real"), pick(".start")
    meta = _strings(z)
    base = full if full is not None else sub
    need = ["answers_sha256"]+sorted({f"reader_sha256|{'fine' if g == 'stepwise' else g}|{q}" for g, q in pred})
    for k in need:
        if k not in meta or meta[k] != base.meta.get(k):
            raise ValueError(f"{path}: {k} = {meta.get(k)!r}, scene file has {base.meta.get(k)!r} (answers read with another reader or on other windows)")
    grids = {(g, q) for g, q in pred if g != "stepwise"}
    for name, given in (("real", real), ("start", start)):
        if set(given) != grids:
            raise ValueError(f"{path}: .{name} must be given for exactly the grids and quantities answered {sorted(grids)}, got {sorted(given)} "
                             "(feature check of prereg §9.3)")
    m_sub = X.ModelAnswers(sub, z["wins"], z["times"], pred, meta, superset=True)
    m = X.ModelAnswers(base, z["wins"], z["times"], pred, meta, real, start, superset=full is None)
    bad = {f"{g}|{q}.{name}": v for name, gaps in (("real", m.real_gap), ("start", m.start_gap)) for (g, q), v in gaps.items() if not v <= tol}
    if bad:
        raise ValueError(f"{path}: the reader's reading of the real futures / starts in the model's feature cache is off the scene file's "
                         f"perception floor / static by {bad} of s - f (> {tol}): encoder, pair/dup or data set differ from the validation's")
    return m_sub, (m if full is not None else None), m


def clean(o):
    """json without NaN / numpy types."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def dump(path, o):
    path.write_text(json.dumps(clean(o), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def expected_scenes(folder, scenes):
    """<table>/expected.json {arm: [scene folder names or base names]} -> {arm: set of scene folder names}; fixed before training."""
    f = folder / "expected.json"
    if not f.exists():
        raise ValueError(f"{f} is missing: the scenes every arm is planned to run in this table, written from the job table before training "
                         "(prereg §7 note three, 19: the Holm family does not shrink with what has arrived)")
    out = {}
    for arm, names in json.loads(f.read_text(encoding="utf-8")).items():
        out[arm] = set()
        for nm in names:
            hit = [s for s in scenes if nm in (s, R.base(s))]
            if len(hit) != 1:
                raise ValueError(f"{f}: scene {nm!r} of {arm} matches {hit} among the scene folders {sorted(scenes)}")
            out[arm].add(hit[0])
    return out


def do_table(folder, draws, tol, prune):
    runs, detail = {}, {}
    prov = dict(runs={}, reference={}, law_subset={}, score_inputs=dict(tool_sha256={n: file_sha(ROOT / n) for n in SELF_FILES}))
    scene_dirs = sorted(p for p in folder.iterdir() if p.is_dir() and (p / "windows" / SCENE_FILE).exists())
    expected = expected_scenes(folder, [p.name for p in scene_dirs])
    # outputs of an earlier call whose source answers are gone would still be read by the judgement (it globs A*_seed*.npz)
    stale = [o for sd in scene_dirs for o in sorted(sd.glob("A*_seed*.npz"))
             if not (sd / "windows" / o.name).exists() or not (sd / "windows" / FULL_FILE).exists()]
    stale += [sd / n for sd in scene_dirs for n in FULL_OUTPUTS if (sd / n).exists() and not (sd / "windows" / FULL_FILE).exists()]
    if stale and not prune:
        raise ValueError(f"stale outputs without source answers or without the full-set scene file: {[str(o) for o in stale]}; remove them or pass --prune")
    for o in stale:
        o.unlink()
    subs = {sd.name: load_pack(sd / "windows" / SCENE_FILE) for sd in scene_dirs}
    fulls, overlap = {}, {}
    for sd in scene_dirs:
        if (sd / "windows" / FULL_FILE).exists():
            sub = subs[sd.name]; full = load_pack(sd / "windows" / FULL_FILE, sub)
            rows, overlap[sd.name] = X.check_overlap(sub, full, tol)                  # prereg §9.3: nothing is written unless this passes
            bad = [k for k in sub.meta if k.startswith("reader_sha256|") and full.meta.get(k) != sub.meta[k]]
            if bad:
                raise ValueError(f"{sd.name}: {bad} differ between {SCENE_FILE} and {FULL_FILE} (the true-law pass used other readers)")
            fulls[sd.name] = (full, rows)
    # the judgement's registered per-scene streams (prereg §2.2) over the scenes that have a full-set reference
    jw = R.scene_draws({s: f.n for s, (f, _) in fulls.items()})
    for sd in scene_dirs:
        scene = sd.name
        sub = subs[scene]; full, rows = fulls.get(scene, (None, None))
        w = X.cluster_counts(sub.n, draws)                                              # validation's resampling, law subset
        n_ci = X.check_theta(sub, w if sub.meta_reps == draws else None)
        if sub.meta_reps != draws:
            print(f"note: {scene}: the validation report used {sub.meta_reps} draws, this call {draws}; theta_k intervals not cross-checked", flush=True)
        dump(sd / "admission_tiers.json", X.admission_by_tier(sub))
        prov["law_subset"][scene] = provenance_of(sub.meta, REFERENCE_PROVENANCE, sd / "windows" / SCENE_FILE)
        if full is not None:
            prov["reference"][scene] = provenance_of(full.meta, REFERENCE_PROVENANCE, sd / "windows" / FULL_FILE)
        plan = cells = None
        if full is None:
            print(f"note: {folder.name} {scene}: no {FULL_FILE}; only the law-subset outputs are written, no relative comparison (prereg §9.3)", flush=True)
        else:
            fs = X.full_set_cells(full, jw[scene]); cells = set(fs["cells"])
            plan = X.TrendPlan(full, cells)
            np.savez(sd / "reference.npz", ids=full.ids, **X.reference_cells(full), **plan.reference())
            dump(sd / "admitted.json", fs["cells"])
            dump(sd / "full_set_cells.json", dict(scene=scene, table=folder.name, trajectories=full.n, law_subset_trajectories=sub.n, **fs))
            dump(sd / "trend_bins.json", dict(scene=scene, table=folder.name, windows_set="full", **plan.report()))
            dump(sd / "trend_counts.json", dict(scene=scene, table=folder.name, windows_set="full", written=plan.written, Ts=plan.Ts, notes=plan.notes,
                                                trajectories=full.n, windows=len(full.wins),
                                                thresholds=dict(min_windows=R.MIN_WINDOWS, min_range=R.MIN_RANGE, min_bins=R.MIN_BINS, min_horizons=R.MIN_T),
                                                support_streams="physics_exam_relative.scene_draws over the scene folders of this table that have a full-set scene file",
                                                quantities=plan.counts(jw[scene])))
            dump(sd / "overlap_check.json", dict(scene=scene, table=folder.name, **overlap[scene]))
            dump(sd / "subset_representativeness.json", dict(scene=scene, table=folder.name, **X.representativeness(sub, full, rows)))
        for f in sorted((sd / "windows").glob("A*_seed*.npz")):
            arm, seed = f.stem.split("_seed")
            m_sub, m_full, checked = load_answers(f, sub, full, tol)
            key = (arm, scene, int(seed))
            runs[key] = X.run_cells(sub, m_sub, w)
            det = dict(cells=runs[key], judged_on=f"law subset: {sub.n} test trajectories, {len(sub.wins)} windows",
                       estar_law_subset=X.cell_estars(sub, m_sub), trajectories=sub.n, windows=len(sub.wins),
                       feature_check=dict(on="full set" if full is not None else "law subset", tol=tol,
                                          real={f"{g}|{q}": v for (g, q), v in checked.real_gap.items()},
                                          start={f"{g}|{q}": v for (g, q), v in checked.start_gap.items()}), notes=m_sub.meta)
            if full is not None:
                np.savez(sd / f"{arm}_seed{int(seed)}.npz", ids=full.ids, **X.answer_cells(full, m_full), **(plan.answer(m_full) if plan.written else {}))
                det.update(estar_full_set=X.cell_estars(full, m_full), dimension_scores_full_set=X.dimension_scores(full, m_full, cells),
                           full_set=dict(trajectories=full.n, windows=len(full.wins)))
            detail[f"{arm}/{scene}/seed{int(seed)}"] = det
            prov["runs"][f"{arm}/{scene}/seed{int(seed)}"] = provenance_of(m_sub.meta, RUN_PROVENANCE, f)
        print(folder.name, scene, "theta_k intervals cross-checked", n_ci, flush=True)
        print(folder.name, scene, "law subset", sub.n, "full set", full.n if full is not None else None, "runs", sum(1 for k in runs if k[1] == scene),
              "trend", (plan.Ts if plan.written else "not written") if plan is not None else None, flush=True)
    dump(folder / "absolute.json", X.absolute_table(runs, expected))
    dump(folder / PROVENANCE_FILE, prov)
    dump(folder / "absolute_detail.json", dict(
        windows="tier verdicts are judged on the law subset (prereg §9: the 30 lowest test trajectories); full-set e* is descriptive and never compared with theta_k",
        resampling=dict(kind="trajectory-cluster bootstrap as pexam3_score.boots", seed=X.SEED, draws=draws), runs=detail))
    return len(runs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--draws", type=int, default=X.DRAWS)
    p.add_argument("--prune", action="store_true", help="delete outputs of an earlier call whose source answers no longer exist")
    p.add_argument("--tol", type=float, default=.01, help="prereg §9.3: tolerance of the overlap check and of the feature check, as a fraction of s - f")
    a = p.parse_args(argv)
    tables = [f for f in sorted(a.root.iterdir()) if f.is_dir() and any((s / "windows" / SCENE_FILE).exists() for s in f.iterdir() if s.is_dir())]
    if not tables:
        p.error("no <table>/<scene>/windows/scene.npz under --root")
    for f in tables:
        print("table", f.name, "runs", do_table(f, a.draws, a.tol, a.prune), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

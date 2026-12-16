"""PEXAM7: write the inputs of the Stage 1 exam judgement (pexam6_judge.py) from window-level answers. Evaluation only; numpy.

Spec §12 (unified-plan/physics-exam/2026-12-15_physics-exam-spec.md); prereg v1.1 §8.0, §8.3, §8.5 and §7 note two (1), (12)
(unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md). Core: src/po_jepa/physics_exam_inputs.py.

Reads, per table (ID / combo / extrap) and scene folder:
  <root>/<table>/<scene dataset string>/windows/scene.npz              model-independent window-level file (exported from the
        validation answers, the dphys replay and the tier report of that scene):
        wins [W, 2] (trajectory, start tick); times [NT]; doses [P] ascending; first_diff [W] (first tick, relative to the window
        start, at which u' differs from u; < 0 = never within the longest horizon);
        "truth|<q>" [W, 2, NT, y] (axis 1: 0 = u, 1 = donor u');
        per reference readout ro in fine_main, fine_cf, coarse_main[, native12_main] and quantity q (y, or pos / vel):
        "<ro>|<q>.floor", ".static" [W, NT] window errors of the perception floor and of static / action-blind under the main reader;
        ".dir" [J, P, W, NT] window errors of the direction laws; ".d" [J, P, W, NT] their physical consequence d_w; ".m" [W, NT]
        the motion amplitude m_w (spec §12.1); ".adm" [NT, 3] tier admission (light, medium, heavy; spec §12.4, final verdict of the
        validation); ".theta" [NT, 3] the validation report's theta_k (nan = undefined);
        answers_sha256, "reader_sha256|<grid>|<q>" (strings; grid in fine, coarse[, native12]).
  <root>/<table>/<scene>/windows/<arm>_seed<seed>.npz                 one run's answers (replacement seeds 1706 / 1707 alike):
        wins [W, 2] (same set as scene.npz, any order); times [NT];
        "<grid>|<q>.pred" [W, 2, NT, y] main-reader output on the model's predicted features, grid in fine, coarse[, native12];
        "stepwise|<q>.pred" [W, NT, y] (fine grid, action u, rolled step by step; the T = 1 column is not used);
        answers_sha256 and "reader_sha256|<grid>|<q>" of every grid and quantity answered must equal scene.npz's (stepwise uses the
        fine reader); any other string key is copied to the notes;
        optional "<grid>|<q>.real" [W, NT, y]: the same reader on the REAL future features of the cache the model was fed from; its
        window error must match the scene file's perception floor (max over T of mean|e_real - e_floor| / mean e_floor <= --real-tol),
        else the run is refused (encoder / pair-dup / dataset mismatch between the model's cache and the validation).
Writes (the layout in pexam6_judge.py's header):
  <root>/<table>/<scene>/reference.npz, <arm>_seed<seed>.npz, admitted.json   cells "dim|readout|T|q" and "trend|<stratum>|<T>|<q>"
  <root>/<table>/<scene>/trend_bins.json      horizons, octile edges, windows per bin and stratum, and the distribution of the first
                                             tick at which the two actions differ (prereg §8.3 stratified diagnostic (1))
  <root>/<table>/<scene>/admission_tiers.json {tier: {dim: [admitted cells]}}, model-independent (placeholders of missing / diverged runs)
  <root>/<table>/absolute.json                {arm: {scene: {seed: {dim: {tier: {p, n_cells, all_cells_pass, verdict, holm, family}}}}}}
        every run (1706 / 1707 too), five dimensions, three tiers. p, n_cells, all_cells_pass are the family-free ingredients.
        verdict is given for the original seeds only, with the family "one (arm, seed) over all scenes the arm ran in this table"
        (prereg §7 note three, 17-19), and withheld (null) when that (arm, seed) misses a scene; replacement seeds get null: the
        judgement (PEXAM6) forms their families per version and position.
  <root>/<table>/absolute_detail.json         per-cell e*, theta_k, upper bound, p; dimension scores; real-feature gaps
usage: python -I pexam7_inputs.py --root DIR [--draws 2000] [--real-tol 0.02]
"""
import argparse, json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
from po_jepa import physics_exam_inputs as X  # noqa: E402

SCENE_FILE = "scene.npz"


def _strings(z, skip=()):
    return {k: str(z[k]) for k in z.files if z[k].dtype.kind in "US" and z[k].ndim == 0 and k not in skip}


def load_pack(path):
    z = np.load(path)
    ref, truth = {}, {}
    for k in z.files:
        if k.startswith("truth|"):
            truth[k.split("|", 1)[1]] = z[k]
        elif k.endswith(".floor"):
            ro, q = k[:-6].split("|")
            ref[(ro, q)] = {n: z[f"{ro}|{q}.{n}"] for n in ("floor", "static", "dir", "d", "m", "adm", "theta")}
    return X.ScenePack(z["wins"], z["times"], z["doses"], ref, truth, z["first_diff"] if "first_diff" in z.files else None, _strings(z))


def load_answers(path, pack, real_tol):
    z = np.load(path)
    pred = {tuple(k[:-5].split("|")): z[k] for k in z.files if k.endswith(".pred")}
    real = {tuple(k[:-5].split("|")): z[k] for k in z.files if k.endswith(".real")}
    meta = _strings(z)
    need = ["answers_sha256"]+sorted({f"reader_sha256|{'fine' if g == 'stepwise' else g}|{q}" for g, q in pred})
    for k in need:
        if k not in meta or meta[k] != pack.meta.get(k):
            raise ValueError(f"{path}: {k} = {meta.get(k)!r}, scene file has {pack.meta.get(k)!r} (answers read with another reader or on other windows)")
    m = X.ModelAnswers(pack, z["wins"], z["times"], pred, meta, real)
    bad = {f"{g}|{q}": v for (g, q), v in m.real_gap.items() if not v <= real_tol}
    if bad:
        raise ValueError(f"{path}: the reader's reading of the real futures in the model's feature cache is off the perception floor by {bad} "
                         f"(> {real_tol}): encoder, pair/dup or dataset string differ from the validation's")
    return m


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


def do_table(folder, draws, real_tol):
    runs, detail = {}, {}
    for sd in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "windows" / SCENE_FILE).exists()):
        scene = sd.name
        pack = load_pack(sd / "windows" / SCENE_FILE)
        X.check_theta(pack)
        w = X.cluster_counts(pack.n, draws)
        plan = X.TrendPlan(pack)
        np.savez(sd / "reference.npz", ids=pack.ids, **X.reference_cells(pack), **plan.reference())
        dump(sd / "admitted.json", X.admitted_cells(pack))
        dump(sd / "admission_tiers.json", X.admission_by_tier(pack))
        dump(sd / "trend_bins.json", dict(scene=scene, table=folder.name, **plan.report()))
        for f in sorted((sd / "windows").glob("A*_seed*.npz")):
            arm, seed = f.stem.split("_seed")
            model = load_answers(f, pack, real_tol)
            np.savez(sd / f"{arm}_seed{int(seed)}.npz", ids=pack.ids, **X.answer_cells(pack, model), **(plan.answer(model) if plan.written else {}))
            runs[(arm, scene, int(seed))] = X.run_cells(pack, model, w)
            detail[f"{arm}/{scene}/seed{int(seed)}"] = dict(cells=runs[(arm, scene, int(seed))], dimension_scores=X.dimension_scores(pack, model),
                                                           trajectories=pack.n, windows=len(pack.wins),
                                                           real_gap={f"{g}|{q}": v for (g, q), v in model.real_gap.items()}, notes=model.meta)
        print(folder.name, scene, "trajectories", pack.n, "runs", sum(1 for k in runs if k[1] == scene), "trend", plan.Ts if plan.written else "not written", flush=True)
    dump(folder / "absolute.json", X.absolute_table(runs))
    dump(folder / "absolute_detail.json", dict(
        resampling=dict(kind="trajectory-cluster bootstrap as pexam3_score.boots", seed=X.SEED, draws=draws), runs=detail))
    return len(runs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--draws", type=int, default=X.DRAWS)
    p.add_argument("--real-tol", type=float, default=.02, help="tolerance of the real-feature check (see above); a guard, not part of any verdict")
    a = p.parse_args(argv)
    tables = [f for f in sorted(a.root.iterdir()) if f.is_dir() and any((s / "windows" / SCENE_FILE).exists() for s in f.iterdir() if s.is_dir())]
    if not tables:
        p.error("no <table>/<scene>/windows/scene.npz under --root")
    for f in tables:
        print("table", f.name, "runs", do_table(f, a.draws, a.real_tol), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

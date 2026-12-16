"""PEXAM6: Stage 1 relative judgement of the physics exam (spec §14; prereg
unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.0 §2.2-§4, v1.1 §8). Evaluation only; numpy, no torch.

Input layout (written by the model-answer scoring stage; one folder per table ID / combo / extrap):
  <root>/<table>/<scene dataset string>/reference.npz   ids [n]; for each cell "dim|readout|T|q": <cell>.floor, <cell>.static, <cell>.cnt [n]
  <root>/<table>/<scene>/<arm>_seed<seed>.npz           ids [n]; <cell>.err, <cell>.cnt [n]   (per-trajectory sums over windows)
  <root>/<table>/<scene>/admitted.json                  ["dim|readout|T|q", ...]  medium-tier admitted cells (spec §12.4), model-independent;
                                                        every arm and seed in a comparison must hand in every one of them, else the
                                                        comparison is not judged (no silent intersection over what happened to arrive)
  <root>/<table>/diverged.json (optional)               ["A4", ...]  arms whose training diverged
v1.1 §8 inputs:
  <root>/r_col.json (or --r-col PATH)                   {scene: {arm: {seed: r_col or null}}}  per-run collapse marker = overall relative_shift:swap of
                                                        tools/action_check.py run --split validation (every run, replacements 1706/1707 too)
  <root>/<table>/absolute.json                          {arm: {scene: {seed: {dim: {"light"|"medium"|"heavy": {"p", "n_cells", "all_cells_pass"[, "verdict"]}}}}}}
                                                        raw material of the spec §12.5 main table for every run (replacements too), all five
                                                        dimensions, all three tiers: p = largest one-sided cell p of the entry, n_cells = number of
                                                        admitted cells (0 = not judgeable), all_cells_pass = every cell's upper bound <= 0. Holm is
                                                        done here per (arm, seed position) over all the arm's scenes (prereg §7 note three, 17-19);
                                                        a non-null "verdict" on original-seed runs is cross-checked and a mismatch is an error.
  <root>/<table>/<scene>/admission_tiers.json           {tier: {dim: [admitted cell names]}}  model-independent; used to give a diverged run (which
                                                        has no absolute.json entry) its place in the family: p = 1, counted as not passed
  <root>/<table>/diverged.json and/or --diverged PATH   entries are an arm name ("A4": every run of the arm) or [arm, scene, seed]
  amplitude-bin sums of the fine-grid Q-cf (prereg §8.3), in the same npz files, key "trend|<stratum>|<T>|<q>":
    reference.npz  <key>.floor, <key>.static, <key>.cnt  [n, 8]   (static = the action-blind error sum)
    <arm>_seed<seed>.npz  <key>.err, <key>.cnt  [n, 8]
    stratum "all" = every window; any other stratum name is a stratified diagnostic (description only).
  Scene keys in r_col.json / absolute.json are the scene folder names (or their base names, e.g. "double_well").
  Replacement runs are just <arm>_seed1706.npz / <arm>_seed1707.npz next to the original three.
  python -I pexam6_judge.py --root DIR --output DIR --version min|full [--frame-judgement stage1_judgement.json]
--version min: only the double well and pendulum scenes enter (Stage 1 minimum version, prereg v1.0 note (3)); A1 vs A6 is judged
on the double well only (prereg §8.4); the per-scene
substreams are spawned over those scenes only, exactly as judge_stage1.py --version min does, so a scene can get a different
substream in the two versions. --version full: every scene folder.
--frame-judgement: the whole-frame half's output (tools/judge_stage1.py); the ID table's scene names and trajectory counts must
equal its `trajectories`, so both halves use the same per-scene multinomial counts (prereg §2.2).
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
from po_jepa import physics_exam_relative as R  # noqa: E402


def key(s):
    d, ro, T, q = s.split("|")
    return (d, ro, int(T), q)


MIN_SCENES = ("double_well", "pendulum")


def tkey(s):
    _, stratum, T, q = s.split("|")
    return (stratum, int(T), q)


def by_scene(d, scenes):
    """{scene name or base name: v} -> {table scene name: v}"""
    return {s: d[k] for s in scenes for k in (s, R.base(s)) if k in d}


def load_r_col(path, scenes):
    """-> (r_col of the runs in this version's scenes keyed by table scene name, every run in the file for the report)"""
    if not path.exists():
        return None, None
    raw = json.loads(path.read_text(encoding="utf-8"))
    flat = lambda d: {(s, arm, int(sd)): (None if r is None else float(r)) for s, arms in d.items() for arm, sds in arms.items() for sd, r in sds.items()}  # noqa: E731
    return flat(by_scene(raw, scenes)), flat(raw)


def load_table(folder, version="full", diverged_file=None):
    answers, refs, admitted = {}, {}, {}
    for sd in sorted(p for p in folder.iterdir() if p.is_dir()):
        s = sd.name
        if version == "min" and R.base(s) not in MIN_SCENES:
            continue
        r = np.load(sd / "reference.npz")
        cells = {key(c[:-6]) for c in r.files if c.endswith(".floor") and not c.startswith("trend|")}
        tr = {c[:-6] for c in r.files if c.endswith(".floor") and c.startswith("trend|")}
        refs[s] = dict(ids=r["ids"], trend={tkey(c): dict(floor=r[c+".floor"], static=r[c+".static"], cnt=r[c+".cnt"]) for c in tr}, cells={k: dict(floor=r[f"{'|'.join(map(str, k))}.floor"], static=r[f"{'|'.join(map(str, k))}.static"],
                                                    cnt=r[f"{'|'.join(map(str, k))}.cnt"]) for k in cells})
        admitted[s] = {key(x) for x in json.loads((sd / "admitted.json").read_text())}
        for f in sorted(sd.glob("A*_seed*.npz")):
            arm, seed = f.stem.split("_seed")
            a = np.load(f)
            ks = {key(c[:-4]) for c in a.files if c.endswith(".err") and not c.startswith("trend|")}
            tr = {c[:-4] for c in a.files if c.endswith(".err") and c.startswith("trend|")}
            answers[(s, arm, int(seed))] = dict(ids=a["ids"], trend={tkey(c): (a[c+".err"], a[c+".cnt"]) for c in tr}, cells={k: (a[f"{'|'.join(map(str, k))}.err"], a[f"{'|'.join(map(str, k))}.cnt"]) for k in ks})
    dv = folder / "diverged.json"
    div = []
    listed = [x for f in (dv, diverged_file) if f is not None and f.exists() for x in json.loads(f.read_text(encoding="utf-8"))]
    for d in listed:
        if isinstance(d, str):
            div.append(d)
        else:
            div += [(d[0], s, int(d[2])) for s in refs if d[1] in (s, R.base(s))]
    return R.Table(folder.name, answers, refs, admitted, div)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frame-judgement", type=Path)
    p.add_argument("--r-col", type=Path, help="r_col.json written by collapse_stage1.py (default: <root>/r_col.json)")
    p.add_argument("--version", choices=("min", "full"), required=True)
    p.add_argument("--diverged", type=Path, help="diverged.json written by collapse_stage1.py: [[arm, scene, seed], ...]; applies to every table")
    p.add_argument("--scenes", nargs="+", help="full version: the bound scenes of the job table (base names), fixed before training")
    p.add_argument("--full-run", action="store_true", help="the full version was also run (then a min judgement is only a supplement)")
    a = p.parse_args(argv)
    tables = {f.name: load_table(f, a.version, a.diverged) for f in sorted(a.root.iterdir()) if f.is_dir()}
    if "ID" not in tables:
        p.error("no ID table")
    # the bound scenes S come from the job table, not from which folders happen to exist (prereg §7 note two, 9; Codex PEXAM6 #1)
    if a.version == "full" and not a.scenes:
        p.error("--version full needs --scenes (the bound scenes of the job table)")
    bound = sorted(MIN_SCENES if a.version == "min" else a.scenes)
    have = sorted(R.base(s) for s in tables["ID"].scenes)
    if have != bound:
        sys.exit(f"ID table scenes {have} != bound scenes {bound}: a missing scene must be filled in, it cannot redefine the scope")
    if a.frame_judgement:
        fjall = json.loads(a.frame_judgement.read_text(encoding="utf-8"))
        if fjall.get("version") != a.version:
            sys.exit(f"whole-frame judgement version {fjall.get('version')!r} != --version {a.version}")
        fj = fjall["trajectories"]
        mine = {s: len(v) for s, v in tables["ID"].ids.items()}
        if {s: n for s, n in fj.items() if n} != {s: n for s, n in mine.items() if n}:
            sys.exit(f"ID table scenes/trajectories {mine} != whole-frame judgement {fj}: the two halves would not share the draws")
    scenes = tables["ID"].scenes
    r_col, every_run = load_r_col(a.r_col or a.root / "r_col.json", sorted({s for t in tables.values() for s in t.scenes}))
    absolute = {}
    for name, t in tables.items():
        f = a.root / name / "absolute.json"
        if f.exists():
            absolute[name] = {arm: {s: {int(sd): x for sd, x in runs.items()} for s, runs in by_scene(v, t.scenes).items()}
                              for arm, v in json.loads(f.read_text(encoding="utf-8")).items()}
    admission = {name: {s: json.loads(f.read_text(encoding="utf-8")) for s in t.scenes
                        for f in [a.root / name / s / "admission_tiers.json"] if f.exists()} for name, t in tables.items()}
    res = R.judge(tables, r_col, absolute, a6_dw_only=a.version == "min", admission=admission)
    if a.version == "min":
        # prereg v1.0 note + v1.1 §8.4: A7 comparisons are not issued; A1 vs A6 is judged on the double well only and every sentence
        # says so; writing rule (i) reads "n/2" and is not extrapolated to non-smooth dynamics
        for t in res.values():
            for k, note in (("A1-A3", "仅双井、单摆两个场景，不外推到非光滑动力学"), ("A1-A6", "在双井上（最小版的 A6 只在双井上跑）")):
                rows = t[k]
                for r in (rows.values() if "reason" not in rows else ()):
                    r["scope_note"] = note
    role = ("主结论（三场景）" if a.version == "full" else
            "范围受限补充（仅双井、单摆）" if a.full_run else "正式结论（最小版，仅双井、单摆）")
    out = dict(version=a.version, role=role, bound_scenes=scenes, collapse=R.collapse_report(every_run, tables["ID"].diverged),
               inputs=dict(r_col=r_col is not None, absolute=sorted(absolute)), tables=res)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "exam_relative_judgement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("saved", a.output / "exam_relative_judgement.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

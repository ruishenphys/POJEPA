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
  <root>/<table>/stopped_early.json and/or --stopped-early PATH   same format; runs stopped by the training protocol's early check
                                                        (ConsistencyTooWeak, prereg note five 27(b)): treated like diverged runs, labelled
                                                        separately, not counted as "A4 diverged". A path given on the command line must exist.
v1.2 §9 (two sets of windows):
  reference.npz, <arm>_seed<seed>.npz, admitted.json and the trend keys are on the full test set (200 trajectories); absolute.json and
  admission_tiers.json are judged on the 30-trajectory law subset (n_cells is checked against admission_tiers.json).
  <root>/<table>/<scene>/full_set_cells.json (optional) {"cells" (= admitted.json), "excluded", "low_range", "cells_range_ok"}: when low_range is
                                                        not empty an extra, descriptive-only result without those cells is written (§9.2 (ii))
  <root>/<table>/absolute_detail.json (optional)        {"runs": {"<arm>/<scene>/seed<seed>": {"estar_law_subset": {cell: e*}, "estar_full_set": {cell: e*},
                                                        "cells": {tier: {dim: [{"cell", "estar", "theta", ...}]}}}}}: listed side by side (§9.4)
  <root>/<table>/provenance.json                        copied by the scoring-input stage: {"runs": {"<arm>/<scene>/seed<seed>": {evaluation_source_sha256,
                                                        tool_sha256, train_delivery_manifest_sha256, eval_delivery_manifest_sha256, train_consumer_sha256}},
                                                        "reference": {scene: {evaluation_source_sha256, tool_sha256}}, "law_subset": {scene: {...}},
                                                        "score_inputs": {"tool_sha256"}}. Prereg note seven 30 (c)(d): every run used by a table's
                                                        judgement must come from the same evaluation code, equal to its training code; a missing
                                                        file or field counts as different and the table is not issued ("代码不一致").
  A scene whose full-set reference is not there yet has a folder with admission_tiers.json only (no reference.npz, admitted.json or
  answers): the relative comparisons, "beats static" and §8.3 of that TABLE are not issued until the reference is filled in (the
  per-scene substreams are spawned over all the table's scenes), its tier verdicts are still written (§9.3).
  Every table that is handed in must have a folder for every bound scene.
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
    """-> (r_col of the runs in this version's scenes keyed by table scene name, every run in the file for the report).
    The report rows use the table scene name too when the file gives a base name, so that they match the divergence records
    (Codex PEXAM6-fix1 F6)."""
    if not path.exists():
        return None, None
    raw = json.loads(path.read_text(encoding="utf-8"))
    flat = lambda d: {(s, arm, int(sd)): (None if r is None else float(r)) for s, arms in d.items() for arm, sds in arms.items() for sd, r in sds.items()}  # noqa: E731
    full = {R.base(s): s for s in scenes}
    return flat(by_scene(raw, scenes)), flat({full.get(R.base(k), k): v for k, v in raw.items()})


def read_runs(path):
    """diverged.json / stopped_early.json: [[arm, scene, seed], ...] or arm names"""
    return json.loads(path.read_text(encoding="utf-8"))


def load_table(folder, version="full", diverged_file=None, stopped_file=None):
    """-> Table, with .design = every scene folder of this table, .pending = the scene folders without the full-set reference
    (prereg §9.3: only admission_tiers.json and the absolute entries exist; relative comparisons wait for the reference) and
    .range_ok = {scene: cells_range_ok} when full_set_cells.json lists low-range cells (prereg §9.2 (ii))."""
    answers, refs, admitted, design, pending, range_ok = {}, {}, {}, [], [], {}
    for sd in sorted(p for p in folder.iterdir() if p.is_dir()):
        s = sd.name
        if version == "min" and R.base(s) not in MIN_SCENES:
            continue
        design.append(s)
        if not (sd / "reference.npz").exists():
            if (sd / "admitted.json").exists() or list(sd.glob("A*_seed*.npz")):
                sys.exit(f"{sd}: answers or admitted.json without reference.npz")
            pending.append(s)
            continue
        r = np.load(sd / "reference.npz")
        cells = {key(c[:-6]) for c in r.files if c.endswith(".floor") and not c.startswith("trend|")}
        tr = {c[:-6] for c in r.files if c.endswith(".floor") and c.startswith("trend|")}
        refs[s] = dict(ids=r["ids"], trend={tkey(c): dict(floor=r[c+".floor"], static=r[c+".static"], cnt=r[c+".cnt"]) for c in tr}, cells={k: dict(floor=r[f"{'|'.join(map(str, k))}.floor"], static=r[f"{'|'.join(map(str, k))}.static"],
                                                    cnt=r[f"{'|'.join(map(str, k))}.cnt"]) for k in cells})
        admitted[s] = {key(x) for x in json.loads((sd / "admitted.json").read_text())}
        fsc = sd / "full_set_cells.json"
        if fsc.exists():
            fs = json.loads(fsc.read_text(encoding="utf-8"))
            if {key(x) for x in fs["cells"]} != admitted[s]:
                sys.exit(f"{fsc}: cells differ from admitted.json")
            ok, low = {key(x) for x in fs["cells_range_ok"]}, {key(x) for x in fs["low_range"]}
            if ok != admitted[s]-low:
                sys.exit(f"{fsc}: cells_range_ok is not cells minus low_range")
            if low:
                range_ok[s] = ok
        for f in sorted(sd.glob("A*_seed*.npz")):
            arm, seed = f.stem.split("_seed")
            a = np.load(f)
            ks = {key(c[:-4]) for c in a.files if c.endswith(".err") and not c.startswith("trend|")}
            tr = {c[:-4] for c in a.files if c.endswith(".err") and c.startswith("trend|")}
            answers[(s, arm, int(seed))] = dict(ids=a["ids"], trend={tkey(c): (a[c+".err"], a[c+".cnt"]) for c in tr}, cells={k: (a[f"{'|'.join(map(str, k))}.err"], a[f"{'|'.join(map(str, k))}.cnt"]) for k in ks})
    def runs(local, given):
        # the per-table file is optional; a path given on the command line must exist (checked in main, Codex PEXAM6-fix1 F5)
        listed = [x for f in (folder / local, given) if f is not None and (f is given or f.exists()) for x in read_runs(f)]
        out = []
        for d in listed:
            if isinstance(d, str):
                out.append(d)
            else:
                out += [(d[0], s, int(d[2])) for s in design if d[1] in (s, R.base(s))]
        return out
    t = R.Table(folder.name, answers, refs, admitted, runs("diverged.json", diverged_file), runs("stopped_early.json", stopped_file))
    t.design, t.pending, t.range_ok = design, pending, range_ok
    return t


def side_by_side(path):
    """prereg §9.4: per run, the e* of the two core dimensions' medium-admitted cells on the full set and on the law subset next to
    each other, with the law-subset theta point estimate (medium tier). Description only: the full-set e* is never compared with theta.
    Reads <table>/absolute_detail.json written by the scoring-input stage; a run or field that is not there is listed as null."""
    runs = json.loads(path.read_text(encoding="utf-8")).get("runs", {})
    out = {}
    for name, r in sorted(runs.items()):
        law, full = r.get("estar_law_subset") or {}, r.get("estar_full_set")
        theta = {x["cell"]: x.get("theta") for dim in R.CORE for x in ((r.get("cells") or {}).get("medium") or {}).get(dim, [])}
        out[name] = {c: dict(estar_full_set=(full or {}).get(c), estar_law_subset=law.get(c), theta_medium_law_subset=theta.get(c))
                     for c in sorted(set(law) | set(full or {}))}
        if full is None:
            out[name]["note"] = "没有全集场景文件：只有定律子集上的 e*"
    return dict(note="两项核心指标中档准入格子的 e*：全集和 30 条定律子集并排，旁边是定律子集上中档 θ 的点估计。只作描述，全集的 e* 不和 θ 比（预登记 §9.4）",
                runs=out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frame-judgement", type=Path)
    p.add_argument("--r-col", type=Path, help="r_col.json written by collapse_stage1.py (default: <root>/r_col.json)")
    p.add_argument("--version", choices=("min", "full"), required=True)
    p.add_argument("--diverged", type=Path, help="diverged.json written by collapse_stage1.py: [[arm, scene, seed], ...]; applies to every table")
    p.add_argument("--stopped-early", type=Path, help="stopped_early.json: runs stopped by the training protocol's early check "
                   "(ConsistencyTooWeak, prereg note five 27(b)); same format as --diverged; treated like diverged runs but labelled "
                   "separately and not counted as 'A4 diverged'")
    p.add_argument("--scenes", nargs="+", help="full version: the bound scenes of the job table (base names), fixed before training")
    p.add_argument("--full-run", action="store_true", help="the full version was also run (then a min judgement is only a supplement)")
    a = p.parse_args(argv)
    for f in (a.diverged, a.stopped_early, a.r_col, a.frame_judgement):
        if f is not None and not f.exists():
            sys.exit(f"{f} was given on the command line but does not exist")
    tables = {f.name: load_table(f, a.version, a.diverged, a.stopped_early) for f in sorted(a.root.iterdir()) if f.is_dir()}
    if "ID" not in tables:
        p.error("no ID table")
    # the bound scenes S come from the job table, not from which folders happen to exist (prereg §7 note two, 9; Codex PEXAM6 #1)
    if a.version == "full" and not a.scenes:
        p.error("--version full needs --scenes (the bound scenes of the job table)")
    bound = sorted(MIN_SCENES if a.version == "min" else a.scenes)
    # every table that is handed in must have a folder for every bound scene (combo and extrap too, Codex PEXAM6-fix1 F2); a scene
    # whose full-set reference is not there yet has a folder with admission_tiers.json only (prereg §9.3)
    for name, t in tables.items():
        have = sorted(R.base(s) for s in t.design)
        if have != bound:
            sys.exit(f"{name} table scenes {have} != bound scenes {bound}: a missing scene must be filled in, it cannot redefine the scope")
    if a.frame_judgement and not tables["ID"].pending:
        fjall = json.loads(a.frame_judgement.read_text(encoding="utf-8"))
        if fjall.get("version") != a.version:
            sys.exit(f"whole-frame judgement version {fjall.get('version')!r} != --version {a.version}")
        fj = fjall["trajectories"]
        mine = {s: len(v) for s, v in tables["ID"].ids.items()}
        if {s: n for s, n in fj.items() if n} != {s: n for s, n in mine.items() if n}:
            sys.exit(f"ID table scenes/trajectories {mine} != whole-frame judgement {fj}: the two halves would not share the draws")
    scenes = tables["ID"].design
    r_col, every_run = load_r_col(a.r_col or a.root / "r_col.json", sorted({s for t in tables.values() for s in t.design}))
    absolute = {}
    for name, t in tables.items():
        f = a.root / name / "absolute.json"
        if f.exists():
            absolute[name] = {arm: {s: {int(sd): x for sd, x in runs.items()} for s, runs in by_scene(v, t.design).items()}
                              for arm, v in json.loads(f.read_text(encoding="utf-8")).items()}
    admission = {name: {s: json.loads(f.read_text(encoding="utf-8")) for s in t.design
                        for f in [a.root / name / s / "admission_tiers.json"] if f.exists()} for name, t in tables.items()}
    res = R.judge(tables, r_col, absolute, a6_dw_only=a.version == "min", admission=admission,
                  pending={name: t.pending for name, t in tables.items()}, range_ok={name: t.range_ok for name, t in tables.items()},
                  provenance={name: (json.loads(f.read_text(encoding="utf-8")) if f.exists() else None)
                              for name in tables for f in [a.root / name / "provenance.json"]})
    for name in tables:
        f = a.root / name / "absolute_detail.json"
        if f.exists() and res[name].get("code", {}).get("consistent", True):
            res[name]["estar_side_by_side"] = side_by_side(f)
    if a.version == "min":
        # prereg v1.0 note + v1.1 §8.4: A7 comparisons are not issued; A1 vs A6 is judged on the double well only and every sentence
        # says so; writing rule (i) reads "n/2" and is not extrapolated to non-smooth dynamics
        for t in res.values():
            for k, note in (("A1-A3", "仅双井、单摆两个场景，不外推到非光滑动力学"), ("A1-A6", "在双井上（最小版的 A6 只在双井上跑）")):
                rows = t.get(k, {"reason": "not issued"})
                for r in (rows.values() if "reason" not in rows else ()):
                    r["scope_note"] = note
    role = ("主结论（三场景）" if a.version == "full" else
            "范围受限补充（仅双井、单摆）" if a.full_run else "正式结论（最小版，仅双井、单摆）")
    windows = dict(relative="相对比较、显著好于“不动”和 8.3：测试段全集的登记窗口（每个场景的轨迹条数见各表的 trajectories）",
                   tiers="过档、过线和同报的档位：在 30 条测试轨迹的定律子集上判（预登记 §9）")
    out = dict(version=a.version, role=role, bound_scenes=scenes, windows=windows,
               collapse=R.collapse_report(every_run, tables["ID"].diverged, tables["ID"].stopped),
               inputs=dict(r_col=r_col is not None, absolute=sorted(absolute)), tables=res)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "exam_relative_judgement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("saved", a.output / "exam_relative_judgement.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

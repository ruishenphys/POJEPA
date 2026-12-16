"""PEXAM6: Stage 1 relative judgement of the physics exam (spec §14; prereg
unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.0 §2.2-§4). Evaluation only; numpy, no torch.

Input layout (written by the model-answer scoring stage; one folder per table ID / combo / extrap):
  <root>/<table>/<scene dataset string>/reference.npz   ids [n]; for each cell "dim|readout|T|q": <cell>.floor, <cell>.static, <cell>.cnt [n]
  <root>/<table>/<scene>/<arm>_seed<seed>.npz           ids [n]; <cell>.err, <cell>.cnt [n]   (per-trajectory sums over windows)
  <root>/<table>/<scene>/admitted.json                  ["dim|readout|T|q", ...]  medium-tier admitted cells (spec §12.4)
  <root>/<table>/diverged.json (optional)               ["A4", ...]  arms whose training diverged
  python -I pexam6_judge.py --root DIR --output DIR --version min|full [--frame-judgement stage1_judgement.json]
--version min: only the double well and pendulum scenes enter (Stage 1 minimum version, prereg v1.0 note (3)); the per-scene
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


def load_table(folder, version="full"):
    answers, refs, admitted = {}, {}, {}
    for sd in sorted(p for p in folder.iterdir() if p.is_dir()):
        s = sd.name
        if version == "min" and R.base(s) not in MIN_SCENES:
            continue
        r = np.load(sd / "reference.npz")
        cells = {key(c[:-6]) for c in r.files if c.endswith(".floor")}
        refs[s] = dict(ids=r["ids"], cells={k: dict(floor=r[f"{'|'.join(map(str, k))}.floor"], static=r[f"{'|'.join(map(str, k))}.static"],
                                                    cnt=r[f"{'|'.join(map(str, k))}.cnt"]) for k in cells})
        admitted[s] = {key(x) for x in json.loads((sd / "admitted.json").read_text())}
        for f in sorted(sd.glob("A*_seed*.npz")):
            arm, seed = f.stem.split("_seed")
            a = np.load(f)
            ks = {key(c[:-4]) for c in a.files if c.endswith(".err")}
            answers[(s, arm, int(seed))] = dict(ids=a["ids"], cells={k: (a[f"{'|'.join(map(str, k))}.err"], a[f"{'|'.join(map(str, k))}.cnt"]) for k in ks})
    dv = folder / "diverged.json"
    return R.Table(folder.name, answers, refs, admitted, json.loads(dv.read_text()) if dv.exists() else ())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frame-judgement", type=Path)
    p.add_argument("--version", choices=("min", "full"), required=True)
    p.add_argument("--full-run", action="store_true", help="the full version was also run (then a min judgement is only a supplement)")
    a = p.parse_args(argv)
    tables = {f.name: load_table(f, a.version) for f in sorted(a.root.iterdir()) if f.is_dir()}
    if "ID" not in tables:
        p.error("no ID table")
    if a.frame_judgement:
        fjall = json.loads(a.frame_judgement.read_text(encoding="utf-8"))
        if fjall.get("version") != a.version:
            sys.exit(f"whole-frame judgement version {fjall.get('version')!r} != --version {a.version}")
        fj = fjall["trajectories"]
        mine = {s: len(v) for s, v in tables["ID"].ids.items()}
        if {s: n for s, n in fj.items() if n} != {s: n for s, n in mine.items() if n}:
            sys.exit(f"ID table scenes/trajectories {mine} != whole-frame judgement {fj}: the two halves would not share the draws")
    res = R.judge(tables)
    if a.version == "min":
        # prereg v1.0 note: in the minimum version A6 (and A7) comparisons are not issued; writing rule (i) reads "n/2" and is not
        # extrapolated to non-smooth dynamics
        for t in res.values():
            t["A1-A6"] = dict(reason="最小版不出 A6 的比较（预登记 v1.0 补注）")
            t["paper_level"]["A1-A6"] = dict(better_dynamics=False, reason=t["A1-A6"]["reason"])
            for rows in (t["A1-A3"],):
                for r in (rows.values() if "reason" not in rows else ()):
                    if "same_direction_scenes" in r:
                        r["scope_note"] = "仅双井、单摆两个场景，不外推到非光滑动力学"
    role = ("主结论（三场景）" if a.version == "full" else
            "范围受限补充（仅双井、单摆）" if a.full_run else "正式结论（最小版，仅双井、单摆）")
    out = dict(version=a.version, role=role, tables=res)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "exam_relative_judgement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("saved", a.output / "exam_relative_judgement.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

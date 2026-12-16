"""PEXAM6: Stage 1 relative judgement of the physics exam (spec §14; prereg
unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.0 §2.2-§4). Evaluation only; numpy, no torch.

Input layout (written by the model-answer scoring stage; one folder per table ID / combo / extrap):
  <root>/<table>/<scene dataset string>/reference.npz   ids [n]; for each cell "dim|readout|T|q": <cell>.floor, <cell>.static, <cell>.cnt [n]
  <root>/<table>/<scene>/<arm>_seed<seed>.npz           ids [n]; <cell>.err, <cell>.cnt [n]   (per-trajectory sums over windows)
  <root>/<table>/<scene>/admitted.json                  ["dim|readout|T|q", ...]  medium-tier admitted cells (spec §12.4)
  <root>/<table>/diverged.json (optional)               ["A4", ...]  arms whose training diverged
  python -I pexam6_judge.py --root DIR --output DIR [--frame-judgement stage1_judgement.json]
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


def load_table(folder):
    answers, refs, admitted = {}, {}, {}
    for sd in sorted(p for p in folder.iterdir() if p.is_dir()):
        s = sd.name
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
    a = p.parse_args(argv)
    tables = {f.name: load_table(f) for f in sorted(a.root.iterdir()) if f.is_dir()}
    if "ID" not in tables:
        p.error("no ID table")
    if a.frame_judgement:
        fj = json.loads(a.frame_judgement.read_text(encoding="utf-8"))["trajectories"]
        mine = {s: len(v) for s, v in tables["ID"].ids.items()}
        if {s: n for s, n in fj.items() if n} != {s: n for s, n in mine.items() if n}:
            sys.exit(f"ID table scenes/trajectories {mine} != whole-frame judgement {fj}: the two halves would not share the draws")
    out = R.judge(tables)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "exam_relative_judgement.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("saved", a.output / "exam_relative_judgement.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

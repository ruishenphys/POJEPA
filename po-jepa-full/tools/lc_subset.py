"""LC1: write the nested training subset of one learning-curve run (per scene: count, id ranges, id-list sha256).

Curve run (every scene of the system at one fraction):
  python tools/lc_subset.py --system kinematics --fraction 0.5 --out subset.json
Add or confirmation run (explicit per-scene counts, every scene named):
  python tools/lc_subset.py --system kinematics --counts tilt_single_puck=200,projectile=3200,tilt_many_pucks=1600 --out s.json
The layout (scene keys, id ranges) comes from --layout (default configs/learning_curve/lc_prerun_layout.json).
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa import learning_curve as lc  # noqa: E402

DEFAULT_LAYOUT = Path(__file__).resolve().parents[1]/"configs"/"learning_curve"/"lc_prerun_layout.json"


def parse_counts(text: str) -> dict:
    out = {}
    for item in text.split(","):
        scene, sep, value = item.partition("=")
        if not sep or not value.strip().isdigit() or scene.strip() in out:
            raise ValueError(f"--counts must be scene=count pairs, each scene once; bad item {item!r}")
        out[scene.strip()] = int(value)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--fraction", type=float, help=f"curve fraction, one of {lc.FRACTIONS}")
    group.add_argument("--counts", help="scene=count,... for add and confirmation runs")
    ap.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    layout = lc.load_layout(args.layout)
    counts = (lc.curve_counts(args.system, args.fraction, layout) if args.counts is None
              else parse_counts(args.counts))
    mixed = [k for k in counts if lc.Layout.is_mixed(k)]
    if mixed:
        # LC2: a scene of a multi-scene generator takes the first n ids *of that scene*, read from the encoded caches;
        # the prefix written here would be wrong for it
        ap.error(f"{mixed} are scenes of multi-scene generators; their ids come from the encoded caches: "
                 "use tools/lc_train_eval.py --dry-run (or its subset.json)")
    manifest = lc.subset_manifest(args.system, counts, layout)
    Path(args.out).write_text(lc.finite_json(manifest)+"\n", encoding="utf-8")
    for scene, row in manifest["scenes"].items():
        numbers = ", ".join(f"#{b['numbers'][0]}-#{b['numbers'][1]} = ids {b['ids'][0]}-{b['ids'][1]-1}"
                            for b in row["train_numbers"])
        print(f"{scene}: training #1-#{row['count']} ({numbers})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

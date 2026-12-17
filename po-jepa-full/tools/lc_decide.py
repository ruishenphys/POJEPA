"""LC1: apply the frozen decision rule (task sheet section 5) to the learning-curve runs of one system.

  python tools/lc_decide.py --system kinematics --runs /runs/kinematics --out /return/kinematics-decision.json

Reads every <run dir>/lc_eval.json under --runs (schema lc-eval/1, see docs/segments/LC1.md), writes the decision
record and prints one line per scene. Exit 0 when the decision is complete (confirmation run applied), 3 when runs
are still pending (they are listed under next_runs), 2 on invalid input.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa import learning_curve as lc  # noqa: E402

DEFAULT_LAYOUT = Path(__file__).resolve().parents[1]/"configs"/"learning_curve"/"lc_prerun_layout.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        layout = lc.load_layout(args.layout)
        decision = lc.decide(lc.load_runs(args.runs, layout), args.system, layout)
    except (ValueError, KeyError, TypeError) as exc:
        print(f"lc_decide: invalid input: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(lc.finite_json(decision)+"\n", encoding="utf-8")
    if not decision["seed_gap_term"]:
        print(decision["seed_gap_note"])
    for scene, row in decision["scenes"].items():
        extra = f" flags={row['flags']}" if row["flags"] else ""
        print(f"{scene}: {row['curve_verdict']} -> {row['final_count']} ({row['status']}){extra}")
    for run in decision["next_runs"]:
        print(f"next run: {run['role']} seed {run['seed']} counts {run['scene_train_counts']}")
    return 0 if decision["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

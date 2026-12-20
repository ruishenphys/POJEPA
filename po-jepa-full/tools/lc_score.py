"""LC2 step 4 in its own process: score one trained run on the validation ids (Codex LC2-fix3 P1 #1).

  python tools/lc_score.py --spec <out>/score_spec.json      (written and started by tools/lc_train_eval.py)

P2's context_predict.load_predictor restores the run's dataset environment (job.json: dataset, mixture, per-scene
training counts, smoke tier, variant) and refuses to work after po_jepa.datasets was imported with another
environment. This entry point therefore imports nothing of po_jepa at module level, loads the predictor of the selected
checkpoint first, and only then imports lc_train_eval (which imports po_jepa.datasets through learning_curve_io) and
scores every key of the spec (lc_train_eval.score_all). The result (metrics, examples, scoring extras, the selected
checkpoint, the restored dataset environment) is written to spec["result"] as JSON.
Spec keys: system, keys, features_root, validation {key: ids}, training_run (run.py --output), device, batch, result.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, type=Path)
    a = ap.parse_args(argv)
    if "po_jepa.datasets" in sys.modules:
        print("lc_score: po_jepa.datasets is already imported in this process; the P2 predictor must be loaded first "
              "(run tools/lc_score.py as its own process)", file=sys.stderr)
        return 2
    spec = json.loads(a.spec.read_text(encoding="utf-8"))
    for p in (ROOT/"tools", ROOT/"src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from po_jepa.runtime import context_predict as cp
    predictor = cp.load_predictor(Path(spec["training_run"]), device=spec["device"], features_root=spec["features_root"])
    import lc_train_eval as lte          # imports po_jepa.datasets, now in the run's environment
    result = lte.score_all(spec, predictor)
    Path(spec["result"]).write_text(lte.lc.finite_json(result)+"\n", encoding="utf-8")
    print(f"wrote {spec['result']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

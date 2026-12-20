"""Write the exam answer sheet of one training run (arm, seed, unit) on one split (stage E3).

    python tools/physics_exam_v2/answer_sheet.py --run <training job dir> --features-root <encoded features root>
        --e2 <E2 dir> --system kinematics --arm lf_full --seed 1703 [--split test] --out <results>/exam/answers
        [--device cuda] [--batch 32] [--dev]

Every row of the frozen window table <e2>/<unit dir>/<split>/windows.{npz,json} (all scenes of the unit, descriptive-only
scenes included) is answered with the run's selected checkpoint: the model reads the registered 32-tick context and
predicts tick s + H under the own future actions and, on QA2 rows with a donor, under u' (answers.answer_table). The
predictions are read by the frozen R1 / R2 of the visible group routed from the context frames. Output:
<out>/<unit dir>/<arm>/s<seed>/answer.{npz,json}; answer.json records the window table sha256, the run directory and
its checkpoint identity, the readers' records and the code revision.

The other stages provide (imported lazily, so this file has no hard dependency on unmerged code):
- P2 `po_jepa.runtime.context_predict.load_predictor(run_dir)` and `predict_windows(predictor, z_context, u_context,
  u_future, start_ticks)` (the same entry point for every arm);
- E2 `po_jepa.physics_exam_v2.e2`: `windows.WindowTable.load`, `io.load_readers(e2_dir, system)`,
  `io.scene_actions(code, trajectory_id, split)`, `io.features_dir(features_root, code, split)`,
  `readers.load_features(root, tid)`, `readers.Router.descriptor`.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/"src"))

from po_jepa.physics_exam_v2 import answers as A          # noqa: E402
from po_jepa.physics_exam_v2 import registry as R         # noqa: E402


def _git_rev():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:          # noqa: BLE001 - a results pack without .git
        return None


def e2_hooks():
    """E2's entry points (lazy import). Every E2 read goes through E2's checked, formal-by-default loaders: the window
    table through pipeline.load_table (scoring.load_e2_table), the encoded caches through io.load_features
    (pipeline.load_z provenance check), the readers through io.load_readers (Codex E3-fix1 F1, F3)."""
    from po_jepa.physics_exam_v2 import scoring
    from po_jepa.physics_exam_v2.e2 import io as e2io
    from po_jepa.physics_exam_v2.e2 import readers as e2r
    return dict(load_table=scoring.load_e2_table, load_readers=e2io.load_readers, scene_actions=e2io.scene_actions,
                features_dir=e2io.features_dir, load_features=e2io.load_features, descriptor=e2r.Router.descriptor)


def predictor_hooks():
    """The trained model's entry points (P2 runtime.context_predict; lazy import)."""
    from po_jepa.runtime import context_predict as cp
    return dict(load_predictor=cp.load_predictor, predict_windows=cp.predict_windows)


def hooks():
    """All entry points of write_sheet."""
    return {**e2_hooks(), **predictor_hooks()}


def write_sheet(run, features_root, e2, system, arm, seed, split, out, device="cpu", batch=32, h=None, log=print,
                dev=False):
    h = h or hooks()
    unit = R.unit_name(system)
    R.arm_key(arm)
    try:
        table, folder = h["load_table"](e2, unit, split, dev)
    except ValueError as e:                     # scoring.TableNotAdmissible, E2 sha256 mismatch
        raise SystemExit(f"{unit}: window table refused: {e}") from e
    # Codex E3-fix4 R1: the readers come from the same E2 unit as the window table (e2_boundary.e2_source): the Stage 1
    # pendulum is E2 scene O2 of unit O, whose readers / router cover the O2 visible groups; other units map to themselves
    from po_jepa.physics_exam_v2 import e2_boundary
    readers, router = h["load_readers"](e2, e2_boundary.e2_source(unit)[0], allow_development=bool(dev))
    predictor = h["load_predictor"](Path(run)) if device == "cpu" else h["load_predictor"](Path(run), device=device)

    def predict(zc, uc, uf, starts):
        return h["predict_windows"](predictor, zc, uc, uf, starts)

    def route(zc):
        return str(router.route(h["descriptor"](zc)[None])[0])
    codes = list(dict.fromkeys(str(c) for c in table.code))
    sheets = []
    t0 = time.time()
    for code in codes:
        sub = table.select(table.code == code)
        root = h["features_dir"](features_root, code, split)

        def trajectory(tid, root=root, code=code):
            return (np.asarray(h["load_features"](root, tid, allow_development=bool(dev))),
                    np.asarray(h["scene_actions"](code, tid, split)))
        sheets.append(A.answer_table(sub, predict, trajectory, readers, route, batch=batch))
        log(f"{code}: {len(sub)} rows answered ({time.time() - t0:.0f} s)")
    ident = getattr(predictor, "identity", None)
    meta = {"unit": unit, "unit_dir": R.SYSTEM_DIRNAME[unit], "arm": arm, "arm_key": R.arm_key(arm), "seed": int(seed),
            "split": split, "dev": bool(dev),"run": str(run), "checkpoint": ident() if callable(ident) else ident,
            "window_table_sha256": table.sha256(), "window_table": str(folder),
            "readers": {g: {"R1": getattr(r1, "record", {}), "R2": None if r2 is None else getattr(r2, "record", {})}
                        for g, (r1, r2) in readers.items()},
            "router": getattr(router, "record", {}), "code_revision": _git_rev(), "seconds": round(time.time() - t0, 1)}
    sheet = A.concat(sheets, meta)
    dest = Path(out)/R.SYSTEM_DIRNAME[unit]/arm/f"s{int(seed)}"
    sheet.save(dest)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--run", "--features-root", "--e2", "--system", "--arm", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dev", action="store_true", help="smoke run (recorded; the judge treats results as exploratory)")
    a = ap.parse_args(argv)
    dest = write_sheet(a.run, a.features_root, a.e2, a.system, a.arm, a.seed, a.split, a.out, a.device, a.batch,
                       dev=a.dev)
    print(dest)


if __name__ == "__main__":
    main()

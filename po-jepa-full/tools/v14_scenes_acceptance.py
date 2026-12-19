"""Acceptance summary of the v1.4 main-scene dataset strings (segment V14-integ-dyn, schedule=v14): runs v14_scenes.accepted over
the ids of the double well, pendulum and bouncing balls and writes v14_scenes.summarize per (system, mode) to a JSON file, plus a
compact per-trajectory table (attempt, class, coefficients, rejected generations with their failing segments, largest per-tick
readout step) for figures.

Simulation only (no rendering, no encoding). The same counts enter the encoded dataset's report (encode_v7 finalize, "main_v14");
this tool adds the per-cell selection-bias report and the per-tick step (DG6, 48 px read cap) of the accepted trajectories.

Usage:
  python tools/v14_scenes_acceptance.py OUT.json [--systems a,b] [--modes train,combo,extrap] [--ids 0:2000] [--procs 4]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa import v14_scenes as V  # noqa: E402
from po_jepa.physlaw import learnability  # noqa: E402


def _one(args):
    name, tid, mode = args
    try:
        return V.accepted(name, tid, mode)
    except Exception as e:                       # reported, never dropped
        return {"system": name, "trajectory_id": tid, "mode": mode, "error": repr(e)[:300]}


def _row(a) -> dict:
    if isinstance(a, dict):
        return a
    P = V.positions(a.system, a.states)
    step = float(np.linalg.norm(np.diff(P, axis=0), axis=-1).max())
    return {"id": a.trajectory_id, "attempt": a.attempt, "cls": a.schedule.cls, "coefficients": a.coefficients,
            "prand_meta": {k: (list(v) if isinstance(v, tuple) else v) for k, v in a.prand_meta.items()},
            "rejected": [{"attempt": x["attempt"], "fail": [list(f) for f in x.get("fail", [])], "error": x.get("error")}
                         for x in a.report["rejected"]],
            "cut_fail": a.report["cut_fail"], "n_full": a.report["n_full"], "max_step_px": step}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--systems", default=",".join(V.SYSTEMS))
    ap.add_argument("--modes", default="train")
    ap.add_argument("--ids", default="0:2000")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.ids.split(":"))
    out = {"ids": [lo, hi], "rules": {n: V.rule_record(n) for n in a.systems.split(",")},
           "read_cap_px": learnability.READ_CAP_PX, "datasets": []}
    t0 = time.time()
    with Pool(a.procs) as pool:
        for name in a.systems.split(","):
            for mode in a.modes.split(","):
                res = pool.map(_one, [(name, t, mode) for t in range(lo, hi)], chunksize=4)
                ok = [r for r in res if not isinstance(r, dict)]
                err = [r for r in res if isinstance(r, dict)]
                summ = V.summarize(name, ok)
                rows = [_row(r) for r in res]
                steps = np.array([r["max_step_px"] for r in rows if "max_step_px" in r])
                summ.update({"mode": mode, "errors": err, "trajectories": rows,
                             "trajectories_with_step_over_cap": int((steps > learnability.READ_CAP_PX).sum())})
                out["datasets"].append(summ)
                print(f"{name} {mode}: n {len(ok)} err {len(err)} generated {summ['generated']} rejected {summ['rejected']} "
                      f"share {summ['reject_share']:.4f} alarm {summ['alarm']} cell_alarm {summ.get('cell_alarm')} "
                      f"labels {summ['labels']} refusals {summ['integrator_refusals']} "
                      f"over_cap {summ['trajectories_with_step_over_cap']} ({time.time()-t0:.0f}s)", flush=True)
                Path(a.out).write_text(json.dumps(out, default=float))     # written after every dataset (long runs)


if __name__ == "__main__":
    main()

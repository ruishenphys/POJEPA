"""Acceptance summary of the v1.4 law-system dataset strings (segment V14-integ): runs physlaw.v14_dataset.accepted over the ids of
one or more datasets and writes physlaw.v14_dataset.summarize per (system, mode, shape) to a JSON file, plus a compact
per-trajectory table (attempt, class, scene, rejected generations with their failing segments) for figures.

Simulation only (no rendering, no encoding). The same numbers enter the encoded dataset's report (encode_v7 finalize, "law_v14":
counts from the manifests); this tool adds the per-cell selection-bias report and the M1 damping bins.

Usage:
  python tools/v14_dataset_acceptance.py OUT.json [--systems a,b] [--modes train,combo,extrap] [--shapes] [--ids 0:2000]
         [--procs 4]
  --shapes adds the held-out shapes of each system (core.model(...).SHAPES) under mode train.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import core, v14_dataset as V  # noqa: E402


def _one(args):
    name, tid, mode, shape = args
    try:
        return V.accepted(name, tid, mode, shape)
    except Exception as e:                       # reported, never dropped
        return {"system": name, "trajectory_id": tid, "mode": mode, "shape": shape, "error": repr(e)[:300]}


def _row(a) -> dict:
    if isinstance(a, dict):
        return a
    return {"id": a.trajectory_id, "attempt": a.attempt, "cls": a.schedule.cls, "scene": a.setup.meta.get("generator_scene_id"),
            "rejected": [{"attempt": x["attempt"], "fail": [list(f) for f in x.get("fail", [])], "error": x.get("error")}
                         for x in a.report["rejected"]],
            "cut_fail": a.report["cut_fail"], "params": a.report["attempts"][-1]["params"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--systems", default=",".join(core.V14_SYSTEMS))
    ap.add_argument("--modes", default="train")
    ap.add_argument("--shapes", action="store_true")
    ap.add_argument("--ids", default="0:2000")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.ids.split(":"))
    jobs = []
    for name in a.systems.split(","):
        for mode in a.modes.split(","):
            jobs.append((name, mode, None))
        if a.shapes:
            jobs += [(name, "train", s) for s in V.model(name).SHAPES]
    out = {"ids": [lo, hi], "rule": V.rule_record(), "datasets": []}
    t0 = time.time()
    with Pool(a.procs) as pool:
        for name, mode, shape in jobs:
            res = pool.map(_one, [(name, t, mode, shape) for t in range(lo, hi)], chunksize=4)
            ok = [r for r in res if not isinstance(r, dict)]
            err = [r for r in res if isinstance(r, dict)]
            summ = V.summarize(name, ok)
            summ.update({"mode": mode, "shape": shape, "errors": err, "trajectories": [_row(r) for r in res]})
            out["datasets"].append(summ)
            print(f"{name} {mode} {shape}: n {len(ok)} err {len(err)} generated {summ['generated']} rejected {summ['rejected']} "
                  f"share {summ['reject_share']:.4f} alarm {summ['alarm']} cell_alarm {summ.get('cell_alarm')} "
                  f"worst {summ.get('worst_cell')} ({time.time()-t0:.0f}s)", flush=True)
            Path(a.out).write_text(json.dumps(out, default=float))     # written after every dataset (long runs)


if __name__ == "__main__":
    main()

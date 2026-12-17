"""Run the v1.3 main-scene dry run (double well, pendulum) and write JSON results. Usage:
  python tools/dset_v13_dryrun_main.py OUT_DIR [N]"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dset_v13_mainscenes as M  # noqa: E402


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def run(scene, n, drive=None, tag=None, old=False, pend=None):
    t = time.time()
    R = M.build(scene, range(n), drive=drive, old=old, pend=pend)
    out = {"scene": scene, "n": n, "drive_range": drive, "schedule": "v6" if old else "v13", "config": M.config(scene, drive, pend),
           "classes": {c: int(sum(s.cls == c for s in R["sched"])) for c in M.S.CLASSES}}
    out["S6"] = M.s6(scene, R)
    out["S2"] = M.s2(R) if not old else None
    s1 = M.s1(scene, R)
    out["S1"] = s1
    out["S4_T8"] = M.s4(scene, R)
    out["S4_T16"] = M.s4(scene, R, T=16) if not old else None
    if scene == "double_well":
        out["crossings"] = M.dw_crossings(R)
    out["S6_by_param_bin"] = M.s6_bins(scene, R)
    out["free"] = M.free_segments(R)
    out["seconds"] = round(time.time()-t, 1)
    np.savez_compressed(OUT/f"{tag or scene}_states.npz", X=R["X"], U=R["U"], cls=np.array([s.cls for s in R["sched"]]),
                        **{f"P_{k}": v for k, v in R["P"].items()},
                        s1_traj=s1["_rows"]["traj"], s1_start=s1["_rows"]["start"], s1_L=s1["_rows"]["L"],
                        s1_cat=s1["_rows"]["cat"].astype(str), s1_passed=s1["_rows"]["passed"], s1_ratio=s1["_rows"]["ratio"])
    return clean(out)


if __name__ == "__main__":
    OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    res = {"double_well_drive_3_12": run("double_well", n, (3., 12.), "dw_drive3_12"),
           "double_well_drive_1_4": run("double_well", n, (1., 4.), "dw_drive1_4"),
           "pendulum": run("pendulum", n, None, "pendulum"),
           "double_well_drive_3_12_v6": run("double_well", n, (3., 12.), "dw_drive3_12_v6", old=True),
           "double_well_drive_1_4_v6": run("double_well", n, (1., 4.), "dw_drive1_4_v6", old=True),
           "pendulum_v6": run("pendulum", n, None, "pendulum_v6", old=True),
           # S8 decision 1 option C (DSET3-fix4): double well [1, 3.5], slow small pendulum
           "double_well_drive_1_3.5": run("double_well", n, (1., 3.5), "dw_drive1_3.5"),
           "pendulum_C": run("pendulum", n, None, "pendulum_C", pend=M.PEND_C)}
    scan = {}
    for lo in (1., 1.5, 2., 2.5, 3.):
        R = M.build("double_well", range(n), drive=(lo, 4*lo))
        scan[f"[{lo:g},{4*lo:g}]"] = {"S6": {k: v for k, v in M.s6("double_well", R).items() if k != "per_class_p95"},
                                      "crossings": M.dw_crossings(R)}
    res["double_well_drive_scan"] = clean(scan)
    (OUT/"main_scenes_dryrun.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))

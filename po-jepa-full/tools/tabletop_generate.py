"""TT1: generate tabletop sandbox trajectories (po_jepa.tabletop) to a directory.

  MUJOCO_GL=egl python tools/tabletop_generate.py --family train --ids 0:200 --out D:/.../tabletop/train
  options: --no-frames (ground truth only), --preview K (PNG strips of the first K trajectories), --workers W

Per trajectory <out>/<family>_<id>.npz:
  frames uint8 [34,256,256,3] (frame f = tick f-1; absent with --no-frames), actions [32,2], states [34,S]
  (MuJoCo mjSTATE_INTEGRATION, continuable with tabletop.advance), hidden [34,13n+4], every per-frame / per-tick
  record of tabletop.advance, env_json (the full Env, including per-object mass, friction, rolling, restitution).
<out>/summary.json (or --summary NAME): counts, timing, interaction statistics and the software versions.
Large output: write it to the work drive or the container disk, not to the project folder.
"""
import argparse
import dataclasses
import json
import os
import pathlib
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")   # headless Linux only; Windows and macOS use the default backend (Codex TT1 F4)
import ntpath  # noqa: E402
import posixpath  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from po_jepa import tabletop as tt  # noqa: E402


def one(args):
    tid, family, out, frames, preview = args
    t0 = time.perf_counter()
    env, u, states, rec, img = tt.generate(tid, family, render=frames)
    t1 = time.perf_counter()
    payload = dict(actions=u, states=states, hidden=tt.hidden(rec),
                   env_json=np.array(json.dumps(dataclasses.asdict(env))), **rec)
    if img is not None:
        payload["frames"] = img
    np.savez_compressed(out/f"{family}_{tid:06d}.npz", **payload)
    if preview and img is not None:
        from PIL import Image
        Image.fromarray(np.concatenate([img[f] for f in (0, 5, 9, 13, 17, 21, 25, 29, 33)], axis=1)).save(
            out/f"preview_{family}_{tid:06d}.png")
    n = env.n
    on = rec["contact_onsets"]
    speed = np.linalg.norm(rec["obj_vel"][1:, :, :2], axis=2)
    return dict(id=tid, switches=list(env.switches), n=n, seconds=time.perf_counter()-t0, render_seconds=time.perf_counter()-t1,
                pusher_contacts=int(np.sum((on[:, 2] < n) & (on[:, 3] == n))),
                object_contacts=int(np.sum((on[:, 2] < n) & (on[:, 3] < n))),
                moving_frames=float(np.mean(speed.max(1) > .02)),
                off_table=int(np.sum(rec["obj_pos"][-1, :, 2] < 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="train", choices=tt.FAMILIES)
    ap.add_argument("--ids", default="0:20", help="start:stop")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-frames", action="store_true")
    ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    # TT8-fix1（Codex TT8 P1-2）：同一输出目录分几段编号导出时（带 pairs 的主数据：0…1999 和分支 1000000…），每段写自己的汇总
    ap.add_argument("--summary", default="summary.json", help="summary file name inside --out")
    a = ap.parse_args()
    # TT8-fix2 (Codex TT8-fix1 P3): a plain base name on every OS (no separators, no drive letter, no NTFS stream ":")
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.json", a.summary) or ntpath.basename(a.summary) != a.summary
            or posixpath.basename(a.summary) != a.summary):
        raise SystemExit("--summary is a plain .json file name inside --out (letters, digits, . _ -)")
    lo, hi = (int(x) for x in a.ids.split(":"))
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [(tid, a.family, out, not a.no_frames, k < a.preview) for k, tid in enumerate(range(lo, hi))]
    t0 = time.perf_counter()
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, jobs))
    else:
        rows = [one(j) for j in jobs]
    import mujoco
    summary = dict(family=a.family, ids=[lo, hi], frames=not a.no_frames, wall_seconds=time.perf_counter()-t0,
                   mean_seconds=float(np.mean([r["seconds"] for r in rows])),
                   with_pusher_contact=float(np.mean([r["pusher_contacts"] > 0 for r in rows])),
                   with_object_contact=float(np.mean([r["object_contacts"] > 0 for r in rows])),
                   moving_frames=float(np.mean([r["moving_frames"] for r in rows])),
                   off_table_objects=float(np.mean([r["off_table"]/r["n"] for r in rows])),
                   versions=dict(mujoco=mujoco.__version__, numpy=np.__version__, python=platform.python_version(),
                                 mujoco_gl=os.environ.get("MUJOCO_GL")),
                   rows=rows)
    (out/a.summary).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()

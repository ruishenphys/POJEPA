"""Dataset v1.3 (r10 §3.4, §5 F4) check of M3 unequal_collisions: prefix aiming and wall contacts, simulation only.

For every requested id the v1.3 model (collisions.MODEL_V13) builds the setup, the actions (prefix + suffix, MODEL_V13.actions)
and the whole 64-tick trajectory with the event states. Reported per trajectory (JSON lines):
  aim_status (aimed / failed / unaimed), t_aim, splice, protocol class, aimed contact time t_c and the time and pair of the first
  disc-disc collision actually simulated (with the id's coefficients: the aim used none);
  min_wall_gap, min_pair_gap: the smallest rim-wall and rim-rim gap over continuous time, computed here independently: between
  two knots (tick starts and events) every disc flies on a parabola with the tick's tilt, so the wall gap is checked at both ends
  and at the vertex; the relative motion of a pair is a straight line (the common tilt cancels), checked at its closest point;
  wall_return: the times of the second contact of pair (0, 1); three_disc / many_disc n = 5: contact of the follower;
  collision_in_context32: a non-degenerate disc-disc collision at 0 < t < 30 (in the registered context of start 32 with
  CLEAR_FRAMES frames after it);
  error: the RuntimeError text if the simulation stopped (resting wall contact, more than MAX_EVENTS_PER_TICK, ...).

Usage: python tools/m3_v13_aim_check.py --ids 0:2000 --mode train [--shape many_disc] [--unaimed] --out rows.jsonl [--workers 4]
"""
import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import collisions as C  # noqa: E402

M = C.MODEL_V13


def continuous_gaps(states, record, u, r, n, t_first=-1):
    """→ (min wall gap, min pair gap) over continuous time (px; negative = penetration). states[k] is the state at tick
    t_first + k (a generated trajectory starts at the zero-action pre-run tick -1); u[t] is the tilt of tick t (zero for t < 0)."""
    knots = [(float(k+t_first), states[k]) for k in range(len(states))]+[(e[0], e[4]) for e in record.get("event_states", [])]
    knots.sort(key=lambda kv: kv[0])
    wall = pair = math.inf
    for (t0, y0), (t1, _) in zip(knots[:-1], knots[1:]):
        x = y0[:2*n].reshape(n, 2); v = y0[2*n:4*n].reshape(n, 2)
        dt = t1-t0
        tick = int(math.floor(t0+1e-12))
        a = np.zeros(2) if tick < 0 or tick >= len(u) else C.G0*u[tick]
        for k in range(2):
            cands = [np.zeros(n), np.full(n, max(dt, 0.))]
            if a[k] != 0.:
                tau = -v[:, k]/a[k]
                cands.append(np.clip(tau, 0., max(dt, 0.)))
            for tau in cands:
                xk = x[:, k]+v[:, k]*tau+.5*a[k]*tau*tau
                wall = min(wall, float((xk-r).min()), float((C.BOX-r-xk).min()))
        for i in range(n):
            for j in range(i+1, n):
                d = x[j]-x[i]; w = v[j]-v[i]
                ww = float(w@w)
                tau = 0. if ww == 0. else min(max(-float(d@w)/ww, 0.), max(dt, 0.))
                pair = min(pair, float(np.hypot(*(d+w*tau)))-r[i]-r[j])
    return wall, pair


def one(job):
    tid, mode, shape, aim = job
    row = {"id": tid, "mode": mode, "shape": shape, "aim": aim}
    try:
        s = M.setup(tid, mode, shape, aim=aim)
        g = s.geometry; n = g["n"]; r = g["radii"]
        row.update(scene=g["scene"], n=n, aim_status=g["aim_status"], t_aim=g["t_aim"], splice=g["splice"], cls=g["cls"],
                   cut=g["cut_at_splice"], attempts=g["attempts"], loss=s.params["loss"],
                   log_r1=math.log(s.params["m1"]/s.params["m0"]))
        aimed = [a for a in g["aims"] if "t_c" in a]
        row["t_c"] = [a["t_c"] for a in aimed]
        u = M.actions(tid, shape)
        rec = {"detail": True}
        st = M.trajectory(s, u, record=rec)
        ev = rec.get("events", [])
        coll = [e for e in ev if e[1] == "collision"]
        row["first_collision"] = None if not coll else [coll[0][0], list(coll[0][2])]
        row["n_collisions"] = sum(not e[3] for e in coll); row["n_walls"] = sum(e[1] == "wall" for e in ev)
        row["n_regularised"] = sum(e[3] for e in coll)
        row["collision_in_context32"] = any(0. < e[0] < 30. and not e[3] for e in coll)
        p01 = [e[0] for e in coll if tuple(e[2]) == (0, 1) and not e[3]]
        row["pair01_times"] = p01
        if g["scene"] in ("three_disc",) or (g["scene"] == "many_disc" and n == 5):
            f = 2 if g["scene"] == "three_disc" else 4
            row["follower_times"] = [e[0] for e in coll if f in e[2] and not e[3]]
        row["min_wall_gap"], row["min_pair_gap"] = continuous_gaps(st, rec, u, r, n)
        row["max_disp_px"] = float(np.abs(np.diff(st[:, :2*n].reshape(len(st), n, 2), axis=0)).max())
    except RuntimeError as e:
        row["error"] = str(e)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="0:200"); ap.add_argument("--mode", default="train")
    ap.add_argument("--shape", default=None); ap.add_argument("--unaimed", action="store_true")
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.ids.split(":"))
    jobs = [(t, a.mode, a.shape, not a.unaimed) for t in range(lo, hi)]
    with Pool(a.workers) as pool, open(a.out, "w") as f:
        for row in pool.imap(one, jobs, chunksize=8):
            f.write(json.dumps(row)+"\n")


if __name__ == "__main__":
    main()

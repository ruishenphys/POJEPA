"""Dataset revision v1.3 dry run, M3 unequal_collisions under protocol v1.3 (collisions.MODEL_V13: prefix aim, stream-21 suffix):
S1, S2, S4, S6 and event counts (r10 §6). Simulation only. Usage: python tools/dset_v13_m3.py OUT_JSON N [WORKERS]

Ids: the dry-run block (physlaw.experiments.BLOCKS["dry_run"], 30000 + i), training coefficients, training scenes.
S1 (r10 §6, M3 r6): every A / A0 push segment that is not truncated; branch with the push and with the push removed (rest of the
actions unchanged), both from the true state at the segment start; response = displacement difference of the centre of mass of
all discs at the segment end (disc-disc collisions do not change it). Reference (no wall) = 1/2 g0 |u| L^2 exactly; reference <
3f → weak (out of the denominator); a wall event in either branch → boundary response (reported only). Pass: |dCM| >= 3f.
S2: A / B / E contexts of each legal start with both a push and a zero tick; A0 at start 32 with >= 16 constant ticks.
S4: T = 8 at each start: actions [s, s+8) replaced by those of an action-bank donor (same tick window), effect = max disc
position difference at s + 8; share >= 3f per class.
S6: per-tick displacement of every disc, p95 per (scene, class) cell.
Events: disc-disc collisions inside T = 8 / T = 16 prediction windows, wall events, collisions in the context of start 32.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import collisions as C, schedule as S  # noqa: E402
from po_jepa.physlaw.experiments import BLOCKS  # noqa: E402

F_PX = 2.3
M = C.MODEL_V13
BASE = BLOCKS["dry_run"][0]


def _run(st, u, a, b, y0):
    """Advance from the state y0 at tick a to tick b under u; → (states ticks a..b, wall_hit, collision_count)."""
    rec = {}
    Y = M.advance(y0, u, st, a, b-a, record=rec)
    ev = [e for e in rec.get("events", [])]
    return Y, any(e[1] == "wall" for e in ev), sum(1 for e in ev if e[1] == "collision")


def one(i):
    tid = BASE+i
    try:
        st = M.setup(tid)
        plan = M.plan(tid)
        u = plan["u"]
        rec = {}
        X = M.trajectory(st, u, record=rec)               # index f = tick f-1
    except Exception as e:  # noqa: BLE001 - dry run: count and report
        return {"i": i, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    n = M.n_of(st)
    pos = M.readout_target(X, st)                         # [66, n, 2]
    step = np.linalg.norm(np.diff(pos[1:], axis=0), axis=-1)   # ticks 0..64 → [64, n]
    events = rec.get("events", [])
    coll_ticks = [float(e[0]) for e in events if e[1] == "collision"]
    wall_ticks = [float(e[0]) for e in events if e[1] == "wall"]
    segs = plan["prefix"]+plan["suffix"]
    out = {"i": i, "cls": plan["cls"], "scene": st.geometry["scene"], "n": int(n), "t_aim": plan["t_aim"], "splice": plan["splice"],
           "aim_status": st.meta.get("aim_status"), "step_max_per_tick": step.max(1).tolist(), "step_all": step.ravel().tolist(),
           "collisions": coll_ticks, "walls": wall_ticks}
    # S2
    s2 = {}
    for s in S.STARTS:
        s2[s] = bool(S.context_has_push_and_rest(u, s))
    out["s2"] = s2
    out["a0_const16"] = bool(S.longest_constant_push(u, 0, 32) >= 16) if plan["cls"] == "A0" else None
    # S1
    rows = []
    if plan["cls"] in ("A", "A0"):
        for seg in segs:
            if seg.phase not in ("push", "a0_push") or seg.truncated or seg.end <= seg.start or not any(seg.value):
                continue
            a, b = seg.start, seg.end
            L = b-a
            y0 = X[a+1]
            uz = u.copy(); uz[a:b] = 0.
            try:
                Ya, wa, _ = _run(st, u, a, b, y0); Yb, wb, _ = _run(st, uz, a, b, y0)
            except Exception:  # noqa: BLE001
                rows.append({"cat": "error", "L": L}); continue
            m = M.masses(st)
            cm = lambda Y: (m[:, None]*Y[-1, :2*n].reshape(n, 2)).sum(0)/m.sum()   # noqa: E731
            d = float(np.linalg.norm(cm(Ya)-cm(Yb)))
            ref = .5*M.G0*float(np.hypot(*seg.value))*L*L
            if wa or wb:
                cat = "boundary"
            elif ref < 3*F_PX:
                cat = "weak"
            else:
                cat = "free_flight"
            rows.append({"cat": cat, "ok": bool(d >= 3*F_PX), "L": L, "ref": ref, "d": d, "phase": seg.phase})
    out["s1"] = rows
    # S4: T = 8 donor from the action bank stream (same window), effect at s + 8
    g = np.random.Generator(np.random.PCG64([1703, 404, tid]))
    s4 = {}
    for s in S.STARTS:
        donor = C.v13_plan(BLOCKS["action_bank"][0]+int(g.integers(1000)))["u"]
        ud = u.copy(); ud[s:s+8] = donor[s:s+8]
        if np.array_equal(ud[s:s+8], u[s:s+8]):
            s4[s] = None; continue
        try:
            Ya, _, _ = _run(st, u, s, s+8, X[s+1]); Yd, _, _ = _run(st, ud, s, s+8, X[s+1])
        except Exception:  # noqa: BLE001
            s4[s] = None; continue
        s4[s] = float(np.linalg.norm(Ya[-1, :2*n].reshape(n, 2)-Yd[-1, :2*n].reshape(n, 2), axis=-1).max())
    out["s4"] = s4
    s16 = {}
    for s in (32, 38, 44):                                   # T = 16 legal starts (diagnostic)
        donor = C.v13_plan(BLOCKS["action_bank"][0]+int(g.integers(1000)))["u"]
        ud = u.copy(); ud[s:s+16] = donor[s:s+16]
        if np.array_equal(ud[s:s+16], u[s:s+16]):
            s16[s] = None; continue
        try:
            Ya, _, _ = _run(st, u, s, s+16, X[s+1]); Yd, _, _ = _run(st, ud, s, s+16, X[s+1])
        except Exception:  # noqa: BLE001
            s16[s] = None; continue
        s16[s] = float(np.linalg.norm(Ya[-1, :2*n].reshape(n, 2)-Yd[-1, :2*n].reshape(n, 2), axis=-1).max())
    out["s4_T16"] = s16
    return out


def summarize(res):
    ok = [r for r in res if "error" not in r]
    out = {"n": len(res), "errors": len(res)-len(ok), "error_examples": [r["error"] for r in res if "error" in r][:5]}
    step = np.concatenate([r["step_all"] for r in ok])
    out["S6"] = {"p95_px": float(np.percentile(step, 95)), "max_px": float(step.max())}
    cells = {}
    for r in ok:
        cells.setdefault(f"{r['scene']}/{r['cls']}", []).extend(r["step_all"])
    out["S6"]["p95_by_scene_class"] = {k: float(np.percentile(v, 95)) for k, v in sorted(cells.items()) if len(v) >= 50*64}
    out["S6"]["cells_over_16"] = sorted(k for k, v in out["S6"]["p95_by_scene_class"].items() if v > 16)
    # S2
    s2 = {}
    for c in ("A", "B", "E"):
        v = [x for r in ok if r["cls"] == c for x in r["s2"].values()]
        s2[c] = float(np.mean(v)) if v else None
    a0 = [r["a0_const16"] for r in ok if r["cls"] == "A0"]
    s2["A0_start32_const16"] = float(np.mean(a0)) if a0 else None
    out["S2"] = s2
    # S1
    rows = [x for r in ok for x in r["s1"]]
    cats = [x["cat"] for x in rows]
    den = [x for x in rows if x["cat"] == "free_flight"]
    out["S1"] = {"n_rows": len(rows), "category_share": {c: cats.count(c)/len(cats) for c in sorted(set(cats))} if rows else {},
                 "denominator_share": len(den)/max(len(rows), 1), "pass_rate": float(np.mean([x["ok"] for x in den])) if den else None,
                 "boundary_moved_3f": float(np.mean([x["ok"] for x in rows if x["cat"] == "boundary"])) if "boundary" in cats else None}
    # S4
    eff = {}
    for r in ok:
        for v in r["s4"].values():
            if v is not None:
                eff.setdefault(r["cls"], []).append(v)
    out["S4_T8"] = {"share_ge_3f": float(np.mean([v >= 3*F_PX for vs in eff.values() for v in vs])),
                    "by_class": {c: float(np.mean(np.array(v) >= 3*F_PX)) for c, v in sorted(eff.items())}}
    eff16 = {}
    for r in ok:
        for v in r.get("s4_T16", {}).values():
            if v is not None:
                eff16.setdefault(r["cls"], []).append(v)
    out["S4_T16_diagnostic"] = {"share_ge_3f": float(np.mean([v >= 3*F_PX for vs in eff16.values() for v in vs])),
                                "by_class": {c: float(np.mean(np.array(v) >= 3*F_PX)) for c, v in sorted(eff16.items())}}
    bd = [x for r in ok for x in r["s1"] if x["cat"] in ("free_flight", "boundary")]
    out["S1"]["alt_boundary_in_denominator"] = {"denominator_share": len(bd)/max(len(rows), 1),
                                                "pass_rate": float(np.mean([x["ok"] for x in bd])) if bd else None}
    # events
    def in_win(r, T):
        return any(any(s <= t < s+T for t in r["collisions"]) for s in S.STARTS)
    out["events"] = {"trajectories_with_collision_in_T8_window": sum(in_win(r, 8) for r in ok),
                     "trajectories_with_collision_in_T16_window": sum(in_win(r, 16) for r in ok),
                     "trajectories_with_collision_in_context_of_32": sum(any(0 <= t < 31 for t in r["collisions"]) for r in ok),
                     "trajectories_with_wall_event": sum(bool(r["walls"]) for r in ok),
                     "collisions_per_trajectory_mean": float(np.mean([len(r["collisions"]) for r in ok])),
                     "aim_status": {s: sum(r["aim_status"] == s for r in ok) for s in sorted({str(r["aim_status"]) for r in ok})},
                     "splice": {s: sum(r["splice"] == s for r in ok) for s in sorted({r["splice"] for r in ok})},
                     "class_share": {c: sum(r["cls"] == c for r in ok)/len(ok) for c in S.CLASSES}}
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]); N = int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    t = time.time()
    with Pool(W) as pool:
        res = pool.map(one, range(N), chunksize=8)
    summ = summarize(res); summ["seconds"] = round(time.time()-t)
    print(json.dumps(summ, indent=1))
    out.write_text(json.dumps({"summary": summ, "rows": [{k: v for k, v in r.items() if k != "step_all"} for r in res]}))

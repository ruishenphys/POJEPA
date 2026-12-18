"""Disc-contact fix (WALLC2): scan of the M2 disc integrator (physlaw.mechanics.ForcedBodies) over registered v1.2 / v1.3 data,
and of the V14-split puck scenes (physlaw.textbook_m2) when the tree has them.

Per trajectory: the SHA-256 of the state array (positions, velocities, W, D at every tick) and of the event list, and every
disc-disc impact whose normal approach speed is below mechanics.V_CONTACT (0.05 px/tick), with whether the pair was pressed
together at the impact (the relative free acceleration along the centre line, friction included, closes the pair). WALLC2 acts
only at such slow pressed impacts, so a block with none must be bit-identical before and after the fix (`compare`).

Usage:
  python tools/disc_contact_scan.py scan SRC_DIR OUT_JSON [WORKERS] [SCALE] [--v14]   (SRC_DIR: the src/ of the tree to test)
  python tools/disc_contact_scan.py compare OLD_JSON NEW_JSON

Blocks (SCALE multiplies the counts, default 1):
  v12/forced_bodies/<prand>[/<shape>]  registered dataset strings spec=1 (horizon 32), core.commanded actions
  v12h64/forced_bodies/train           the same at horizon 64
  v13/forced_bodies/train              v1.3 dry-run protocol (as tools/wall_contact_scan.py: block 30000+i, physlaw.schedule,
                                       halved friction draw, A0 at rest)
  --v14: v14/<scene>/<corner>          the five V14-split scenes, dry-run ids 30000+i, own coefficient draw ("draw") and the
                                       weakest training corner of tools/v14_split_weakest_corner.py ("corner")
A trajectory that raises is recorded with its error text; LIMIT_S turns a hang into an error record. `compare` exits 1 on any
difference.
"""
import hashlib
import json
import _thread
import threading
import sys
import time
from multiprocessing import Pool
from pathlib import Path

LIMIT_S = 120
BLOCKS = [("v12", "forced_bodies", "train", None, 2000), ("v12", "forced_bodies", "combo", None, 500),
          ("v12", "forced_bodies", "extrap", None, 500), ("v12", "forced_bodies", "train", "n4", 500),
          ("v12h64", "forced_bodies", "train", None, 600), ("v13", "forced_bodies", "train", None, 1000)]
V14_SCENES = ("tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks", "push_one_puck_of_many")


class Timeout(Exception):
    pass


class _Limit:
    """Cross-platform time limit: a timer thread interrupts the main thread."""
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        self.timer = threading.Timer(self.s, _thread.interrupt_main); self.timer.daemon = True; self.timer.start()

    def __exit__(self, kind, value, tb):
        self.timer.cancel()
        if kind is KeyboardInterrupt and not self.timer.is_alive():
            raise Timeout(f"time limit {self.s} s") from value


def _slow_spy(mechanics, slow):
    """Record slow disc-disc impacts (normal approach 0 < speed < V_CONTACT) on both integrator paths:
    - DiscSystem._apply (the elastic pair map; the only path in code before WALLC2), with "pressed" (informative only):
      d'' < 0 of the centre distance, n . (a_j - a_i) + |w_t|^2 / d, under the accelerations of the code being scanned (_solve with
      its persistent contacts where it exists, else accel);
    - DiscSystem._impulses (WALLC2 and later: the joint impulse of a plastic entry or of the contact set's closing impulse): one
      record per pair that actually takes an impulse (its hits), "pressed": None (no action at that call),
      "path": "impulses" (WALLC2 fix3, Codex fix2 P3: the entry keys alone missed the other pairs of a joint impulse).
    A call of _impulses made inside _apply for a pair event records its hits except the entry pair, which _apply already
    recorded (fix4, Codex WALLC2-fix3 P3: deduplicate by pair, so the other pairs of a direct _apply joint impulse are kept)."""
    import numpy as np
    orig_apply = mechanics.DiscSystem._apply
    orig_imp = getattr(mechanics.DiscSystem, "_impulses", None)
    inside = []                          # entry pairs of the _apply calls in progress

    def note(self, pair, y, n, setup, u, violated):
        x, v, _, _ = self.unpack(y, n)
        i, j = pair
        dx = x[j]-x[i]; d = float(np.hypot(*dx)); nrm = dx/d
        approach = float((v[i]-v[j])@nrm)
        if 0. < approach < mechanics.V_CONTACT:
            if hasattr(self, "_solve"):
                start, rate = self._surfaces(y, n), self._rates(y, n)
                active = tuple(p for p in self._active(y, n) if p != tuple(pair))
                a = self._solve(x, v, u, setup, violated, active, self._walls_of(start, rate))[0]
            else:
                a = self.accel(x, v, u, setup, violated)[0]
            w = v[j]-v[i]; wt2 = float(w@w)-float(w@nrm)**2
            slow.append({"speed": approach, "pressed": bool(float((a[j]-a[i])@nrm)+wt2/d < 0.), "pair": list(pair)})

    def apply(self, key, y, n, setup, u, violated=False, *rest, **kw):
        if key[0] != "collision":            # walls and friction stops (the stop map's closing impulse is recorded by its hits)
            return orig_apply(self, key, y, n, setup, u, violated, *rest, **kw)
        note(self, key[1], y, n, setup, u, violated)
        inside.append(tuple(key[1]))
        try:
            return orig_apply(self, key, y, n, setup, u, violated, *rest, **kw)
        finally:
            inside.pop()

    def impulses(self, *args, **kw):
        out = orig_imp(self, *args, **kw)
        for pair, speed, _, _ in out[1]:
            if 0. < speed < mechanics.V_CONTACT and not (inside and tuple(pair) == inside[-1]):
                slow.append({"speed": speed, "pressed": None, "pair": list(pair), "path": "impulses"})
        return out
    mechanics.DiscSystem._apply = apply
    if orig_imp is not None:
        mechanics.DiscSystem._impulses = impulses

    def restore():
        mechanics.DiscSystem._apply = orig_apply
        if orig_imp is not None:
            mechanics.DiscSystem._impulses = orig_imp
    return restore


def _job(args):
    src, block, system, prand, shape, i = args
    if src not in sys.path:
        sys.path.insert(0, src)
    import numpy as np
    from po_jepa.physlaw import core, mechanics, schedule as S
    from po_jepa.physlaw.core import Setup
    slow = []
    restore = _slow_spy(mechanics, slow)
    try:
        if block in ("v12", "v12h64"):
            model = mechanics.MODELS[system]
            tid = i
            st = model.setup(tid, prand, shape)
            horizon = 64 if block == "v12h64" else 32
            u = core.expand(*core.commanded(system, tid, horizon), horizon)
        elif block == "v13":
            model = mechanics.MODELS[system]
            tid = 30000+i
            st = model.setup(tid, "train", shape)
            sc = S.generate(system, core.rng(system, tid, core.STREAM_ACTION))
            p, geo = dict(st.params), dict(st.geometry)
            p["mu"] = p["mu"]/2.                           # v1.3 friction draw (tools/dset_v13_m2.py, "new")
            if sc.cls == "A0":
                geo["v0"] = np.zeros_like(geo["v0"])
            st = Setup(st.system, tid, p, st.meta, geo, st.appearance)
            u = sc.u
        else:                                              # v14 scenes (V14-split trees only)
            from po_jepa.physlaw import textbook_m2 as T
            sys.path.insert(0, str(Path(src).parent/"tools"))
            import v14_split_weakest_corner as W
            model = T.MODELS[system]
            tid = 30000+i
            st = model.setup(tid, params=W.corner(model)) if prand == "corner" else model.setup(tid)
            u = model.plan(tid).u
        t0 = time.time()
        try:
            rec = {}
            with _Limit(LIMIT_S):
                states = model.trajectory(st, u, record=rec)
            err = None
        except (RuntimeError, Timeout) as e:
            states, err = None, f"{type(e).__name__}: {e}"
        out = {"block": f"{block}/{system}/{prand}" + (f"/{shape}" if shape else ""), "id": tid, "slow": slow,
               "seconds": round(time.time()-t0, 2)}
        if err is None:
            out["sha"] = hashlib.sha256(np.ascontiguousarray(states, dtype=np.float64).tobytes()).hexdigest()
            out["events"] = hashlib.sha256(json.dumps([[float(e[0]), e[1], list(e[2]), bool(e[3])]
                                                       for e in rec.get("events", [])]).encode()).hexdigest()
            out["n_collisions"] = sum(e[1] == "collision" for e in rec.get("events", []))
            out["n_disc_contact"] = sum(e[1] in ("disc_contact", "contact_start") for e in rec.get("events", []))
        else:
            out["error"] = err
        return out
    finally:
        restore()


def scan(src, out, workers=4, scale=1., v14=False):
    blocks = list(BLOCKS)
    if v14:
        blocks += [("v14", s, c, None, 300) for s in V14_SCENES for c in ("draw", "corner")]
    jobs = [(src, b, s, p, sh, i) for b, s, p, sh, n in blocks for i in range(max(1, int(n*scale)))]
    t0 = time.time()
    rows = []
    with Pool(workers) as pool:
        for r in pool.imap(_job, jobs, chunksize=4):
            rows.append(r)
            if len(rows) % 500 == 0:                        # checkpoint (a long scan can be cut off)
                with open(out+".part", "w") as f:
                    json.dump({"src": src, "rows": rows}, f)
                print(f"{len(rows)}/{len(jobs)} {time.time()-t0:.0f} s", flush=True)
    with open(out, "w") as f:
        json.dump({"src": src, "seconds": round(time.time()-t0, 1), "rows": rows}, f)
    summary = {}
    for r in rows:
        s = summary.setdefault(r["block"], {"n": 0, "errors": 0, "slow_traj": 0, "slow_pressed_traj": 0, "collisions": 0})
        s["n"] += 1; s["errors"] += "error" in r
        s["slow_traj"] += bool(r["slow"]); s["slow_pressed_traj"] += any(x["pressed"] for x in r["slow"])
        s["collisions"] += r.get("n_collisions", 0)
    print(json.dumps({"trajectories": len(rows), "seconds": round(time.time()-t0), "blocks": summary}, indent=1))


def compare(a, b):
    A = {(r["block"], r["id"]): r for r in json.load(open(a))["rows"]}
    B = {(r["block"], r["id"]): r for r in json.load(open(b))["rows"]}
    assert A.keys() == B.keys(), "different id sets"
    same = diff = 0
    changed = []
    for k in sorted(A):
        ra, rb = A[k], B[k]
        if "sha" in ra and ra.get("sha") == rb.get("sha") and ra.get("events") == rb.get("events"):
            same += 1
        else:
            diff += 1
            changed.append({"key": list(k), "old": ra.get("error", "ok"), "new": rb.get("error", "ok"),
                            "old_slow": len(ra["slow"]), "old_slow_pressed": sum(bool(s["pressed"]) for s in ra["slow"])})
    print(json.dumps({"identical": same, "different": diff, "changed": changed[:80]}, indent=1))
    return same, diff, changed


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        args = [a for a in sys.argv[2:] if not a.startswith("--")]
        scan(args[0], args[1], int(args[2]) if len(args) > 2 else 4, float(args[3]) if len(args) > 3 else 1.,
             "--v14" in sys.argv)
    else:
        sys.exit(1 if compare(sys.argv[2], sys.argv[3])[1] else 0)

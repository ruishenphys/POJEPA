"""Wall-contact fix (WALLC1): bit-identity scan of the disc integrator (physlaw.mechanics) over registered v1.2 / v1.3 data.

Runs the law-audit disc systems M1 oscillator_net and M2 forced_bodies on fixed id blocks and records, per trajectory, the
SHA-256 of the state array (positions, velocities, W, D at every tick) and every wall impact whose normal approach speed is below
mechanics.V_CONTACT, with whether the body was pressed into that wall at the impact (free normal acceleration < 0). Run it on the
tree before and after the fix and compare the two JSON files (`compare`): every hash must match, and the slow pressed impacts
listed by the old tree are the only places the fix may act.

Usage:
  python tools/wall_contact_scan.py scan SRC_DIR OUT_JSON [WORKERS] [SCALE]     (SRC_DIR: the src/ of the tree to test)
  python tools/wall_contact_scan.py compare OLD_JSON NEW_JSON

Blocks (ids; SCALE multiplies the counts, default 1):
  v12/<system>/<prand>[/<shape>]  registered dataset strings spec=1 (horizon 32), core.commanded actions, ids 0..N-1
  v12h64/forced_bodies/train      the same at horizon 64
  v13/<system>[/<shape>]          v1.3 dry-run protocol (dry-run block 30000+i, physlaw.schedule.generate, A0 at rest; M2 also
                                  with the halved v1.3 friction draw, as tools/dset_v13_m2.py)
A trajectory that raises is recorded with its error text (the old tree raises on the Zeno cascade); a per-trajectory time limit
(LIMIT_S) turns a hang into an error record instead of stalling the scan. `compare` exits 1 on any difference.
"""
import hashlib
import json
import _thread
import threading
import sys
import time
from multiprocessing import Pool

LIMIT_S = 120
BLOCKS = [("v12", "forced_bodies", "train", None, 600), ("v12", "forced_bodies", "combo", None, 300),
          ("v12", "forced_bodies", "extrap", None, 300), ("v12", "forced_bodies", "train", "n4", 300),
          ("v12h64", "forced_bodies", "train", None, 300),
          ("v12", "oscillator_net", "train", None, 400), ("v12", "oscillator_net", "combo", None, 200),
          ("v12", "oscillator_net", "extrap", None, 200), ("v12", "oscillator_net", "train", "quad", 200),
          ("v12", "oscillator_net", "train", "pentagon", 200),
          ("v13", "forced_bodies", "train", None, 400), ("v13", "oscillator_net", "train", None, 300),
          ("v13", "oscillator_net", "train", "pentagon", 150)]


class Timeout(Exception):
    pass


class _Limit:
    """Cross-platform time limit (fix1, Codex P2-4): a timer thread interrupts the main thread (works on Windows too)."""
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        self.timer = threading.Timer(self.s, _thread.interrupt_main); self.timer.daemon = True; self.timer.start()

    def __exit__(self, kind, value, tb):
        self.timer.cancel()
        if kind is KeyboardInterrupt and not self.timer.is_alive():
            raise Timeout(f"time limit {self.s} s") from value


def _job(args):
    src, block, system, prand, shape, i = args
    if src not in sys.path:
        sys.path.insert(0, src)
    import numpy as np
    from po_jepa.physlaw import core, mechanics, schedule as S
    from po_jepa.physlaw.core import Setup
    model = mechanics.MODELS[system]
    slow = []
    orig = mechanics.DiscSystem._apply

    def spy(self, key, y, n, setup, u, *rest):
        if key[0] == "wall":
            x, v, _, _ = self.unpack(y, n)
            i_, side = key[1]
            axis, sign = (0, 1.) if side == 0 else (0, -1.) if side == 1 else (1, 1.) if side == 2 else (1, -1.)
            speed = abs(float(v[i_, axis]))
            if speed < mechanics.V_CONTACT:
                a = self.accel(x, v, u, setup, False)[0]
                slow.append({"speed": speed, "pressed": bool(sign*float(a[i_, axis]) < 0.), "side": side})
        return orig(self, key, y, n, setup, u, *rest)

    mechanics.DiscSystem._apply = spy
    try:
        if block in ("v12", "v12h64"):
            tid = i
            st = model.setup(tid, prand, shape)
            horizon = 64 if block == "v12h64" else 32
            u = core.expand(*core.commanded(system, tid, horizon), horizon)
        else:
            tid = 30000+i
            st = model.setup(tid, "train", shape)
            sc = S.generate(system, core.rng(system, tid, core.STREAM_ACTION))
            p, geo = dict(st.params), dict(st.geometry)
            if system == "forced_bodies":
                p["mu"] = p["mu"]/2.                       # v1.3 friction draw (tools/dset_v13_m2.py, "new")
            if sc.cls == "A0":
                geo["v0"] = np.zeros_like(geo["v0"])
            st = Setup(st.system, tid, p, st.meta, geo, st.appearance)
            u = sc.u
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
        else:
            out["error"] = err
        return out
    finally:
        mechanics.DiscSystem._apply = orig


def scan(src, out, workers=4, scale=1.):
    jobs = [(src, b, s, p, sh, i) for b, s, p, sh, n in BLOCKS for i in range(max(1, int(n*scale)))]
    t0 = time.time()
    with Pool(workers) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    with open(out, "w") as f:
        json.dump({"src": src, "seconds": round(time.time()-t0, 1), "rows": rows}, f)
    errs = [r for r in rows if "error" in r]
    slow = [r for r in rows if r["slow"]]
    print(f"{len(rows)} trajectories in {time.time()-t0:.0f} s; errors {len(errs)}; with slow wall impacts {len(slow)} "
          f"(pressed: {sum(any(s['pressed'] for s in r['slow']) for r in rows)})")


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
                            "old_slow_pressed": sum(s["pressed"] for s in ra["slow"])})
    print(json.dumps({"identical": same, "different": diff, "changed": changed[:50]}, indent=1))
    return same, diff, changed


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        scan(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 4, float(sys.argv[5]) if len(sys.argv) > 5 else 1.)
    else:
        sys.exit(1 if compare(sys.argv[2], sys.argv[3])[1] else 0)      # fix1 (Codex P3): any difference fails the run

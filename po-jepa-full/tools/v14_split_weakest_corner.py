"""v1.4 V14-split dry run: learnability of the five scenes split off forced_bodies (physlaw.textbook_m2), simulation only.

Interim tool of the V14-split segment until V14-core's generic physlaw/learnability.py lands (its segment_check /
calibrate_u_min / exam_windows replace the three parts below). Criteria (spec v1.4 draft §1, self-decided by the DSET3 thread):
  1. every action segment: max over the segment and the 16 ticks after it, over all bodies, of the position difference between
     the trajectory and its counterfactual with that segment set to 0 (same state at the segment start) >= 3 sigma, on the
     weakest parameter corner; >= 90 % of the segments of every class must pass. A segment that only pushes a puck at rest below
     its static-friction threshold is "static" (the static-friction law: it must NOT move) and is reported apart.
  2. u_min(L): the smallest |u| whose push of L ticks passes on >= 90 % of corner states (states: the scene's own initial values
     run 0..31 ticks with no action at the corner), per scene and push length.
  3. exam windows (H = 8, 16, starts 32..56): position = max over bodies |x(s+H) - x(s)|; response = max over bodies
     |x_own(s+H) - x_donor(s+H)| with the actions after s taken from another id's schedule; >= 90 % should reach 10 sigma.
sigma is a parameter (2.3 px temporary, r10; the 3060 measurement replaces it): the raw pixel numbers are stored, every
threshold is applied afterwards.

Usage: python tools/v14_split_weakest_corner.py OUT_DIR [N_TRAJ] [N_STATES] [WORKERS]   (N_STATES = 0: skip part 2)
The scenes run with their current textbook_m2.ACTIVE configuration and v1.4 schedule rows.
"""
import json
import math
import signal
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import core, experiments, schedule as S, textbook_m2 as T  # noqa: E402

BASE = experiments.BLOCKS["dry_run"].start          # 30000.. (tunable preview set)
AFTER = 16
LENGTHS = (1, 2, 3, 4, 6, 8, 10, 12, 14, 16)
AMPS = (.03, .06, .1, .15, .2, .25, .3, .35, .4, .5, .6, .707)


def corner(model) -> dict:
    """Weakest training corner of a scene: largest drag, largest kinetic friction, largest static / kinetic ratio, and (newton)
    the largest masses. Training range edges (the held-out combo corner lies inside these edges, so it is covered too)."""
    p = {"gamma": T.GAMMA.hi, "mu": T.MU.hi, "ratio": T.RATIO.hi}
    for k in model.COEFS:
        if k[0] == "m" and k[1:].isdigit():          # masses only (not "mu")
            p[k] = model.COEFS[k].hi
    return p


def positions(model, st, X):
    n = model.n_of(st)
    return X[:, :2*n].reshape(len(X), n, 2)


def segment_effects(args):
    name, i = args
    m = T.MODELS[name]
    tid = BASE+i
    st = m.setup(tid, params=corner(m))
    sch = m.plan(tid); u = sch.u
    X = m.trajectory(st, u)                            # index f = tick f - 1
    P = positions(m, st, X)
    n = m.n_of(st)
    out = []
    for seg in sch.segments:
        if not any(seg.value):
            continue
        a, b = seg.start, min(seg.end+AFTER, S.HORIZON)
        u2 = u.copy(); u2[seg.start:seg.end] = 0.
        Y = m.advance(X[a+1], u2, st, a, b-a)
        Q = Y[:, :2*n].reshape(len(Y), n, 2)
        eff = float(np.linalg.norm(Q-P[a+1:b+2], axis=-1).max())
        x0, v0, _, _ = m.unpack(X[a+1], n)
        a_ext = np.hypot(*m.external(x0, v0, np.array(seg.value), st).T)
        driven = a_ext > 0
        static = bool(np.all(np.hypot(*v0.T)[driven] == 0.) and np.all(a_ext[driven] <= m.mu_s(st)[driven]))
        out.append({"scene": name, "id": tid, "cls": sch.cls, "phase": seg.phase, "L": seg.end-seg.start,
                    "start": seg.start, "natural_end": seg.natural_end, "full": seg.natural_end+AFTER <= S.HORIZON,
                    "tier": seg.tier, "amp": float(math.hypot(*seg.value)), "static": static, "effect": eff})
    return out


def u_min_rows(args):
    name, k = args
    m = T.MODELS[name]
    tid = BASE+1000+k
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 4114, core.SYSTEM_INDEX[name], k])))
    st = m.setup(tid, params=corner(m), at_rest=False)
    t0 = int(g.integers(0, 32)); ang = g.uniform(0., 2*math.pi)
    e = np.array([math.cos(ang), math.sin(ang)])
    u0 = np.zeros((S.HORIZON, 2))
    X = m.trajectory(st, u0)
    n = m.n_of(st)
    q = X[t0+1]
    rows = []
    for L in LENGTHS:
        b = min(t0+L+AFTER, S.HORIZON)
        P = X[t0+1:b+2, :2*n].reshape(-1, n, 2)
        for r in AMPS:
            v = np.clip(r*e, -.5, .5)
            u = u0.copy(); u[t0:t0+L] = v
            Y = m.advance(q, u, st, t0, b-t0)
            Q = Y[:, :2*n].reshape(len(Y), n, 2)
            rows.append({"scene": name, "k": k, "t0": t0, "L": L, "amp": float(math.hypot(*v)),
                         "at_rest": bool(not X[t0+1, 2*n:4*n].any()), "effect": float(np.linalg.norm(Q-P, axis=-1).max())})
    return rows


def exam_rows(args):
    name, i = args
    m = T.MODELS[name]
    tid = BASE+i
    st = m.setup(tid)
    u = m.actions(tid)
    X = m.trajectory(st, u); P = positions(m, st, X)
    donor = m.actions(tid+5000)
    rows = []
    for s in S.STARTS:
        for H in (8, 16):
            if s+H > S.HORIZON:
                continue
            ud = u.copy(); ud[s:] = donor[s:]
            Y = m.advance(X[s+1], ud, st, s, H)
            n = m.n_of(st)
            Q = Y[:, :2*n].reshape(len(Y), n, 2)
            rows.append({"scene": name, "id": tid, "s": s, "H": H,
                         "position": float(np.linalg.norm(P[s+1+H]-P[s+1], axis=-1).max()),
                         "response": float(np.linalg.norm(Q[-1]-P[s+1+H], axis=-1).max())})
    return rows


def step_rows(args):
    """DG6 on the training box: per-tick displacement of the fastest puck, every tick of the id's own trajectory."""
    name, i = args
    m = T.MODELS[name]
    tid = BASE+i
    st = m.setup(tid)
    P = positions(m, st, m.trajectory(st, m.actions(tid)))
    d = np.linalg.norm(np.diff(P, axis=0), axis=-1).max(-1)
    return [{"scene": name, "id": tid, "step_px": d.tolist()}]


TIME_LIMIT = 60          # seconds per task; a task over it is written as a "timeout" row (a generator-speed finding)


def _guard(fn):
    def run(args):
        def alarm(*_):
            raise TimeoutError
        guard = hasattr(signal, "SIGALRM")         # POSIX only (Codex V14-split P2): no time limit on Windows
        if guard:
            signal.signal(signal.SIGALRM, alarm); signal.alarm(TIME_LIMIT)
        t = time.time()
        try:
            return fn(args)
        except TimeoutError:
            return [{"timeout": True, "fn": fn.__name__, "args": list(args), "seconds": time.time()-t}]
        except RuntimeError as e:          # an integrator refusal is a finding too (written as a row, the run goes on)
            return [{"timeout": True, "error": str(e)[:200], "fn": fn.__name__, "args": list(args), "seconds": time.time()-t}]
        finally:
            if guard:
                signal.alarm(0)
    run.__name__ = fn.__name__
    return run


def _seg(a): return _guard(segment_effects)(a)
def _um(a): return _guard(u_min_rows)(a)
def _ex(a): return _guard(exam_rows)(a)
def _st(a): return _guard(step_rows)(a)


def main():
    global BASE
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    sys.argv = [sys.argv[0]]+[a for a in sys.argv[1:] if not a.startswith("--")]
    for f in flags:                                   # --offset=N: fresh ids BASE+N.. (new seeds); --no-exam: segments only
        if f.startswith("--offset="):
            BASE += int(f.split("=")[1])
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    n_traj = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    n_states = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    names = tuple(T.MODELS)
    with Pool(workers) as pool:
        seg = [] if "--dg6-only" in flags else \
            [r for rows in pool.imap_unordered(_seg, [(n, i) for n in names for i in range(n_traj)], chunksize=4) for r in rows]
        if seg:
            (out/"segments.json").write_text(json.dumps(seg))
        um = [] if n_states == 0 else \
            [r for rows in pool.imap_unordered(_um, [(n, k) for n in ("tilt_single_puck", "push_single_puck")
                                                     for k in range(n_states)], chunksize=2) for r in rows]
        if n_states:
            (out/"u_min.json").write_text(json.dumps(um))
        ex = [] if ("--no-exam" in flags or "--dg6-only" in flags) else \
            [r for rows in pool.imap_unordered(_ex, [(n, i) for n in names for i in range(n_traj)], chunksize=4) for r in rows]
        if ex:
            (out/"exam_windows.json").write_text(json.dumps(ex))
        if "--dg6" in flags or "--dg6-only" in flags:
            stp = [r for rows in pool.imap_unordered(_st, [(n, i) for n in names for i in range(n_traj)], chunksize=4)
                   for r in rows]
            (out/"step_displacement.json").write_text(json.dumps(stp))
    print(len(seg), len(um), len(ex))


if __name__ == "__main__":
    main()

"""Dataset v1.4, collision system (segment V14-collide): learnability re-check of the five collision scenes against the v1.4
criteria (spec draft `unified-plan/physics-dataset/2026-12-17_physics-dataset-spec-v14-draft.md` §1). Simulation only.

Scenes: M3 two_disc, wall_return, three_disc, spin_friction (M3b) (physlaw.collisions, protocol v1.3, table tilt a = g0 u on
every disc) and bouncing_balls (second_order.BouncingBalls, schedule=v13, push on ball 0 with gain K * drive).

Criteria (sigma = readout error per coordinate in px, a parameter; measured 1.21 = learnability.SIGMA_PX):
  segment   every non-zero action run (maximal run of identical non-zero u): branch with the run and with the run set to zero
            (all other actions unchanged), both from the true state at the run start; response = max over the ticks from the run
            start to 16 ticks after its end, and over the bodies, of the position difference (px). Learnable: >= 3 sigma.
            Only runs whose window fits in the 64-tick horizon count ("full"); the others are reported apart.
  exam      QA1 (position): ||y(s+H) - y(s)||, QA2 (response): ||y_u'(s+H) - y_u(s+H)||, y = all body positions flattened (px),
            u' = u with [s, s+H) taken from an action-bank donor (registered rule: first in a fixed permutation with mean
            per-tick action difference >= 0.10).
            H = 8 at starts 32..56, H = 16 at 32, 38, 44. Resolvable: >= 10 sigma. Same reading as the exam filter
            (preregistration addendum §14): the window's own denominator term, endpoint, no sqrt(2).
Weakest corner: M3 has no coefficient in the tilt response (a = g0 u on every disc, relative motion unchanged, so collisions are
identical in both branches and only walls act); the training distribution is used and the response is binned by coefficient
to show it. bouncing_balls: drive in the lowest 10 % (log scale), drag in the highest 10 %, restitution in the lowest 10 %.

v1.4 preview (--preview): the amplitude rule announced by V14-core (|u| ~ U[u_min(L), 0.5] with 10 % in the corner tier up to
sqrt(0.5); lengths without a u_min are not drawn; the weak tier is gone) and an E-class settle range, patched into
physlaw.schedule at run time (no repository default changes), plus an optional tilt gain g0 and contact speed range (M3) or drive range (bouncing balls).

Registered rows (--registered, segment V14-collide-table): no patching; M3 runs UnequalCollisions(protocol="v1.4") (schedule
row SYSTEMS_V14["unequal_collisions"], g0 and contact speeds from schedule.V14_PHYSICS), the bouncing balls run
schedule version "v14", BouncingBalls.v14() and the V14_PHYSICS drive / drag ranges; the action bank comes from the same tables.
--donor-min sets the exam-side donor threshold (default DONOR_MIN = 0.40, preregistration 12.2 as amended 2026-12-17).

Summary (--summary IN_JSON [IN_JSON ...]): the re-check reading (per-body rms for the exam windows, response windows only where
learnability.eligible holds (prereg §12.2: >= 8 non-zero context ticks and summed action norm >= 1.2), worst scene for M3,
segments on the training draws (M3) or the weakest corner (bouncing balls), worst protocol class).

Usage: python tools/v14_collide_check.py OUT_JSON --system m3|bb [--n N] [--workers W] [--preview CONFIG_JSON | --registered]
       python tools/v14_collide_check.py --summary IN_JSON ... [--sigmas 1.21,2.3]   (default: learnability.SIGMA_PX and 2.3)
"""
import argparse
import dataclasses
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import collisions as C, learnability as LN, schedule as S  # noqa: E402
from po_jepa.physlaw.experiments import BLOCKS  # noqa: E402

SIGMAS = (LN.SIGMA_PX, 2.3)   # the measured sigma (1.21, V14-core) and the earlier provisional value; --sigmas overrides
AFTER = 16
K_SEG, K_EXAM = 3., 10.
H_STARTS = {8: S.STARTS, 16: (32, 38, 44)}
BASE = BLOCKS["dry_run"][0]
BANK = BLOCKS["action_bank"][0]
U_HI, U_CORNER = .5, math.sqrt(.5)

CFG = {}          # per-worker configuration (set by _init)


# ———————————————————— v1.4 amplitude rule preview (patched into physlaw.schedule) ————————————————————
def _allowed(lo, hi, u_min):
    c = [L for L in range(lo, hi+1) if L in u_min]
    if c:
        return c
    up = sorted(L for L in u_min if L >= lo)
    return up[:1]


def _value(g, L, u_min):
    """|u| ~ U[u_min(L), 0.5] (90 %) or the corner tier (0.5, sqrt 0.5] inside the square (10 %); direction uniform."""
    a, b, c = g.random(3)
    lo = u_min[L]
    if a < .9 or lo > U_HI:
        r = lo+(max(U_HI, lo)-lo)*b
        theta = 2*math.pi*c
        tier = 0
    else:
        r = U_HI+(U_CORNER-U_HI)*b
        quadrant = int(g.integers(4))
        delta = math.pi/4-math.acos(min(.5/r, 1.))
        theta = math.pi/4+quadrant*math.pi/2+(2*c-1.)*delta
        tier = 2
    u = np.clip(r*np.array([math.cos(theta), math.sin(theta)]), -.5, .5)
    return u, tier


def _patched_draw_phase(u_min):
    zero = np.zeros(2)
    orig = S._draw_phase

    def draw(g, phase, sched):
        if phase in ("push", "a0_push", "pulse", "explore_push"):
            if phase == "push":
                kind, values = sched.push
                lo, hi = (min(values), max(values)) if kind == "choice" else values
            elif phase == "a0_push":
                lo, hi = sched.a0_push
            elif phase == "pulse":
                lo, hi = S.PULSE
            else:
                lo, hi = S.EXPLORE
            cand = _allowed(lo, hi, u_min)
            L = int(cand[int(g.integers(len(cand)))])
            u, tier = _value(g, L, u_min)
            return L, u, tier
        if phase == "explore":            # only without a settle rule; v1.4 previews always set one
            return orig(g, phase, sched)
        return orig(g, phase, sched)
    return draw


def _apply_preview(system, pv):
    if not pv:
        return
    u_min = {int(k): float(v) for k, v in pv["u_min"].items()}
    S._draw_phase = _patched_draw_phase(u_min)
    base = S.schedule_of(system)
    kw = {}
    if pv.get("settle"):
        kw["settle"] = tuple(pv["settle"])
    if pv.get("gap"):
        kw["gap"] = tuple(pv["gap"])
    if pv.get("rest"):
        kw["rest"] = tuple(pv["rest"])
    S.SYSTEMS[system] = dataclasses.replace(base, **kw)


def _runs(u):
    """Maximal runs of identical non-zero actions → [(start, end, value)]."""
    out, t, H = [], 0, len(u)
    while t < H:
        if not u[t].any():
            t += 1; continue
        e = t+1
        while e < H and np.array_equal(u[e], u[t]):
            e += 1
        out.append((t, e, u[t].copy())); t = e
    return out


def _reach(d, b0, sig):
    """First index of d (ticks from the run start + 1) at or above 3 sigma per sigma, relative to the run end (ticks)."""
    out = {}
    for s in SIGMAS:
        k = np.flatnonzero(d >= K_SEG*s)
        out[str(s)] = None if not k.size else int(k[0])+1-b0
    return out


DONOR_MIN = .40   # preregistration 12.2 as amended 2026-12-17 (section 14.8): mean per-tick ||u'_t - u_t|| >= 0.40


def _elig14(u, s):
    """V14-core learnability.eligible (prereg §12.2): the 32-tick context u[s-32:s] holds >= 8 non-zero ticks and the sum of
    its action norms is >= 1.2. Recorded beside the v1.3 dataset-side tally `elig`."""
    nrm = np.linalg.norm(u[s-32:s], axis=-1)
    return bool((nrm > 0).sum() >= 8 and nrm.sum() >= 1.2)


def _body_max(d, n):
    """Largest per-body norm of a stacked [2n] (or [n, 2]) difference."""
    return float(np.linalg.norm(np.asarray(d).reshape(n, 2), axis=-1).max())


def _donor(bank, u, s, Hw, key):
    """Registered assignment: a fixed permutation of the 1000 bank sequences seeded by (scene, id, start, horizon); the donor
    is the first whose window differs from the own one by a mean per-tick action difference >= DONOR_MIN. None: no QA2."""
    tag = {"m3": 3, "bb": 2}[key[0]]
    perm = np.random.Generator(np.random.PCG64([1703, 404, tag, key[1], s, Hw])).permutation(1000)
    for k in perm:
        d = bank(int(k))
        if np.linalg.norm(d[s:s+Hw]-u[s:s+Hw], axis=-1).mean() >= CFG.get("donor_min", DONOR_MIN):
            return d
    return None


# ———————————————————— M3 ————————————————————
def _init_m3(pv):
    CFG["pv"] = pv
    CFG["donor_min"] = float((pv or {}).get("donor_min", DONOR_MIN))   # exam-side option (not registered): stricter donor
    if (pv or {}).get("registered"):            # the registered v1.4 row: nothing patched
        CFG["M"] = C.UnequalCollisions(protocol="v1.4")
        return
    g0 = (pv or {}).get("g0")
    if g0:
        C.G0 = float(g0)
        C.UnequalCollisions.G0 = float(g0)
    if (pv or {}).get("speed"):                 # aimed contact speeds U[lo, hi] px/tick (collisions.SPEED)
        C.SPEED = tuple(float(x) for x in pv["speed"])
    _apply_preview("unequal_collisions", pv)
    CFG["M"] = C.UnequalCollisions(protocol="v1.3")


def _phase_of(plan, t):
    for seg in plan["prefix"]+plan["suffix"]:
        if seg.start <= t < seg.end:
            return seg.phase
    return "?"


def m3_one(i):
    M = CFG["M"]
    tid = BASE+i
    try:
        st = M.setup(tid)
        plan = M.plan(tid)
        u = plan["u"]
        rec = {}
        X = M.trajectory(st, u, record=rec)               # index f = tick f-1
    except Exception as e:  # noqa: BLE001
        return {"i": i, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    n = M.n_of(st)
    pos = M.readout_target(X, st)                         # [66, n, 2]
    H = len(u)
    out = {"i": i, "scene": st.geometry["scene"], "cls": plan["cls"], "n": int(n), "aim": st.meta.get("aim_status"),
           "eus": int(st.meta["earliest_usable_start"]), "coef": {k: float(v) for k, v in st.params.items()}}
    step = np.linalg.norm(np.diff(pos[1:], axis=0), axis=-1)
    out["step_p95"] = float(np.percentile(step, 95)); out["step_max"] = float(step.max())
    out["step_hist"] = np.histogram(step, bins=np.arange(0, 41, 1.))[0].tolist()
    ev = rec.get("events", [])
    out["collisions"] = [float(e[0]) for e in ev if e[1] == "collision"]
    out["walls"] = len([e for e in ev if e[1] == "wall"])
    rows = []
    for a, b, val in _runs(u):
        w = min(b+AFTER, H)
        uz = u.copy(); uz[a:b] = 0.
        try:
            r2 = {}
            Yb = M.advance(X[a+1], uz, st, a, w-a, record=r2)
        except Exception as e:  # noqa: BLE001
            rows.append({"a": a, "L": b-a, "err": type(e).__name__}); continue
        Ya = X[a+1:w+2]
        d = np.linalg.norm(Ya[1:, :2*n].reshape(-1, n, 2)-Yb[1:, :2*n].reshape(-1, n, 2), axis=-1).max(1)
        wall = any(e[1] == "wall" and a <= e[0] < w for e in ev) or any(e[1] == "wall" for e in r2.get("events", []))
        amp = float(np.hypot(*val))
        rows.append({"a": a, "L": b-a, "full": bool(b+AFTER <= H), "amp": amp, "phase": _phase_of(plan, a),
                     "resp": float(d.max()), "free": float(M.G0*amp*(b-a)*((b-a)/2.+(w-b))), "wall": bool(wall),
                     "t_reach": _reach(d, b-a, None), "peak_t": int(np.argmax(d))+1-(b-a)})
    out["segs"] = rows
    # exam windows
    ex = []
    for Hw, starts in H_STARTS.items():
        for s in starts:
            qa1 = float(np.linalg.norm(pos[s+Hw+1]-pos[s+1]))
            donor = _donor(lambda k: M.plan(BANK+k)["u"], u, s, Hw, ("m3", tid))
            if donor is None:
                ex.append({"H": Hw, "s": s, "qa1": qa1, "err": "no_donor"}); continue
            ud = u.copy(); ud[s:s+Hw] = donor[s:s+Hw]
            try:
                Yd = M.advance(X[s+1], ud, st, s, Hw)
            except Exception as e:  # noqa: BLE001
                ex.append({"H": Hw, "s": s, "qa1": qa1, "err": type(e).__name__}); continue
            dd = Yd[-1, :2*n].reshape(n, 2)-X[s+Hw+1, :2*n].reshape(n, 2)
            du = ud[s:s+Hw]-u[s:s+Hw]
            ex.append({"H": Hw, "s": s, "qa1": qa1, "qa2": float(np.linalg.norm(dd)), "qa2_body": float(np.linalg.norm(dd, axis=-1).max()),
                       "n": n, "qa1_body": _body_max(pos[s+Hw+1]-pos[s+1], n), "elig14": _elig14(u, s),
                       "du_free": float(np.linalg.norm(M.G0*(du*(Hw-np.arange(Hw)-.5)[:, None]).sum(0))*math.sqrt(n)),
                       "du_mean": float(np.linalg.norm(du, axis=-1).mean()),
                       "du_first_half": float(np.linalg.norm(du[:Hw//2], axis=-1).mean()),
                       "elig": bool(S.response_window_eligible(u, s, plan["cls"])), "usable": bool(s >= out["eus"]),
                       "coll": any(s <= t < s+Hw for t in out["collisions"])})
    out["exam"] = ex
    return out


# ———————————————————— bouncing balls ————————————————————
BB_RANGES = {"restitution": (.6, .95, False), "drag": (0., .6, False), "drive": (.4, 2.5, True)}
BB_CORNER = {"drive": "lo", "drag": "hi", "restitution": "lo"}


def _bb_params(g, corner, ranges, tail=.1):
    """tail: width of the corner tail (0.1: the lowest / highest 10 %; 0: the end points themselves, the v1.4 calibration
    rule of 2026-12-17 15:22 UTC)."""
    while True:
        q = g.random(3)
        if corner:
            q = np.array([tail*x if corner.get(k) == "lo" else (1-tail*x if corner.get(k) == "hi" else x)
                          for k, x in zip(BB_RANGES, q)])
        if corner or not (q[0] >= .75 and q[1] < .25):          # combo hold-out (restitution hi, drag lo)
            break
    out = {"n": 3}
    for (k, (lo, hi, log)), x in zip(ranges.items(), q):
        out[k] = float(math.exp(math.log(lo)+(math.log(hi)-math.log(lo))*x)) if log else float(lo+(hi-lo)*x)
    return out


def _init_bb(pv):
    from po_jepa import datasets, second_order
    CFG["pv"] = pv
    CFG["donor_min"] = float((pv or {}).get("donor_min", DONOR_MIN))
    CFG["corner_tail"] = float((pv or {}).get("corner_tail", .1))
    CFG["B"] = second_order.BouncingBalls()
    if (pv or {}).get("registered"):            # the registered v1.4 row and V14_PHYSICS knobs: nothing patched
        CFG["B"] = second_order.BouncingBalls.v14()
        CFG["version"] = "v14"
        CFG["sys_index"] = datasets.SYSTEMS.index("bouncing_balls")
        k = S.V14_PHYSICS["bouncing_balls"]
        CFG["ranges"] = {**BB_RANGES, "drag": (float(k["drag"][0]), float(k["drag"][1]), False),
                         "drive": (float(k["drive"][0]), float(k["drive"][1]), True)}
        CFG["bank"] = {}
        return
    vs = float((pv or {}).get("v0_scale", 1.))   # preview: initial velocities U(-1.5 vs, 1.5 vs)^2 (same draws, scaled)
    if vs != 1.:
        B, base_initial = CFG["B"], CFG["B"].initial

        def initial(trajectory_id, params, _f=base_initial, _vs=vs, _b=B):
            q = np.array(_f(trajectory_id, params), dtype=np.float64)
            n = q.size//4
            q[2*n:] *= _vs
            return q
        B.initial = initial
    CFG["sys_index"] = datasets.SYSTEMS.index("bouncing_balls")
    ranges = dict(BB_RANGES)
    if pv and pv.get("drive"):
        ranges["drive"] = (float(pv["drive"][0]), float(pv["drive"][1]), True)
    if pv and pv.get("drag"):
        ranges["drag"] = (float(pv["drag"][0]), float(pv["drag"][1]), False)
    CFG["ranges"] = ranges
    _apply_preview("bouncing_balls", pv)
    CFG["bank"] = {}


def _bb_bank(k):
    if k not in CFG["bank"]:
        CFG["bank"][k] = S.generate("bouncing_balls", np.random.Generator(np.random.PCG64([7, 1013, 3, BANK+k, 1])), 64,
                                    version=CFG.get("version", "v13")).u
    return CFG["bank"][k]


BB_PX = 48.


def bb_one(i, corner_mode):
    B = CFG["B"]
    tid = BASE+i
    corner = BB_CORNER if corner_mode == "corner" else None
    P = _bb_params(np.random.Generator(np.random.PCG64([1703, 405, tid, int(bool(corner))])), corner, CFG["ranges"],
                   CFG.get("corner_tail", .1))
    sch = S.generate("bouncing_balls", np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [1703, 1000+CFG["sys_index"], tid, 1]))), 64, version=CFG.get("version", "v13"))   # seed_entropy, stream 1
    u = sch.u
    try:
        X = B.trajectory(tid, u, P)                        # [66, 4n], index f = tick f-1
    except Exception as e:  # noqa: BLE001
        return {"i": i, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    n = P["n"]
    pos = BB_PX*X[:, :2*n].reshape(len(X), n, 2)
    out = {"i": i, "cls": sch.cls, "n": n, "coef": {k: P[k] for k in BB_RANGES}, "corner": corner_mode}
    step = np.linalg.norm(np.diff(pos[1:], axis=0), axis=-1)
    out["step_p95"] = float(np.percentile(step, 95)); out["step_max"] = float(step.max())
    out["step_hist"] = np.histogram(step, bins=np.arange(0, 41, 1.))[0].tolist()
    rows = []
    H = len(u)
    for a, b, val in _runs(u):
        w = min(b+AFTER, H)
        uz = u.copy(); uz[a:b] = 0.
        try:
            Yb = B.advance(X[a+1], uz, P, a, w-a)
        except Exception as e:  # noqa: BLE001
            rows.append({"a": a, "L": b-a, "err": type(e).__name__}); continue
        Ya = X[a+1:w+2]
        d = BB_PX*np.linalg.norm(Ya[1:, :2*n].reshape(-1, n, 2)-Yb[1:, :2*n].reshape(-1, n, 2), axis=-1).max(1)
        seg = sch.segment_at(a)
        rows.append({"a": a, "L": b-a, "full": bool(b+AFTER <= H), "amp": float(np.hypot(*val)), "phase": seg.phase,
                     "resp": float(d.max()), "t_reach": _reach(d, b-a, None), "peak_t": int(np.argmax(d))+1-(b-a),
                     "d": d.round(3).tolist()})
    out["segs"] = rows
    if corner_mode == "corner":
        return out
    ex = []
    for Hw, starts in H_STARTS.items():
        for s in starts:
            qa1 = float(np.linalg.norm(pos[s+Hw+1]-pos[s+1]))
            donor = _donor(_bb_bank, u, s, Hw, ("bb", tid))
            if donor is None:
                ex.append({"H": Hw, "s": s, "qa1": qa1, "err": "no_donor"}); continue
            ud = u.copy(); ud[s:s+Hw] = donor[s:s+Hw]
            try:
                Yd = B.advance(X[s+1], ud, P, s, Hw)
            except Exception as e:  # noqa: BLE001
                ex.append({"H": Hw, "s": s, "qa1": qa1, "err": type(e).__name__}); continue
            dd = BB_PX*(Yd[-1, :2*n].reshape(n, 2)-X[s+Hw+1, :2*n].reshape(n, 2))
            ex.append({"H": Hw, "s": s, "qa1": qa1, "qa2": float(np.linalg.norm(dd)), "qa2_body": float(np.linalg.norm(dd, axis=-1).max()),
                       "elig": bool(S.response_window_eligible(u, s, sch.cls)), "n": n,
                       "qa1_body": _body_max(pos[s+Hw+1]-pos[s+1], n), "elig14": _elig14(u, s)})
    out["exam"] = ex
    return out


def bb_train(i):
    return bb_one(i, "train")


def bb_corner(i):
    return bb_one(i, "corner")


def _rate(vals, thr):
    v = np.asarray(vals, dtype=np.float64)
    return None if not v.size else float((v >= thr).mean())


def count_errors(res) -> dict:
    """Simulation errors anywhere in a result (Codex P1): top-level trajectory errors in every part (train, corner), errors of
    the segment counterfactuals ("err" in a segment row) and of the exam branches ("err" in an exam row other than the
    no-donor case, which is not a simulation). -> {part/kind: count} plus "total" and "no_donor" (reported apart)."""
    out = {"total": 0, "no_donor": 0}
    for part in ("train", "corner"):
        for r in res.get(part, []):
            if "error" in r:
                out[f"{part}/trajectory"] = out.get(f"{part}/trajectory", 0)+1; out["total"] += 1
                continue
            for row in r.get("segs", []):
                if "err" in row:
                    out[f"{part}/segment"] = out.get(f"{part}/segment", 0)+1; out["total"] += 1
            for w in r.get("exam", []):
                if w.get("err") == "no_donor":
                    out["no_donor"] += 1
                elif "err" in w:
                    out[f"{part}/exam"] = out.get(f"{part}/exam", 0)+1; out["total"] += 1
    return out


def _worst(d: dict, expected=()) -> tuple:
    """Worst pass rate over groups -> (value, missing). A group with no valid sample (None) or an expected group absent from d
    is missing; then the value is None (no overall rate that could be read as a complete acceptance result)."""
    missing = sorted({k for k, v in d.items() if v is None} | (set(expected)-set(d)))
    if missing or not d:
        return None, missing or ["<all>"]
    return min(d.values()), []


def summarize(res, sigmas=SIGMAS):
    """→ {sigma: {"seg_worst_cls", "seg_by_cls", "QA1_H8", "QA2_H8", "QA1_H16", "QA2_H16", "elig_share", "step_max_p99",
    "complete" (no missing group and no error), "*_missing" (groups without a valid sample: the worst value is then None),
    "errors"}}. Exam: per-body rms = ||stacked difference|| / sqrt(n) >= 10 sigma; QA2 only on eligible windows (elig14) with a
    donor; M3 the worst of its scenes. Segments: windows inside the horizon ("full"), resp >= 3 sigma, worst protocol class
    (bouncing balls: the corner draws)."""
    system = res["meta"]["system"]
    train = [r for r in res["train"] if "error" not in r]
    seg_src = [r for r in res.get("corner", res["train"]) if "error" not in r]
    errors = count_errors(res)
    out = {}
    for sg in sigmas:
        by_cls = {}
        for r in seg_src:
            for row in r["segs"]:
                if row.get("full") and "resp" in row:
                    by_cls.setdefault(r["cls"], []).append(row["resp"])
        seg = {c: _rate(v, K_SEG*sg) for c, v in sorted(by_cls.items())}
        groups = {s_: [] for s_ in (C.TRAIN_SCENES if system == "m3" else ("all",))}
        for r in train:
            groups.setdefault(r.get("scene", "all") if system == "m3" else "all", []).append(r)
        exam = {}
        for key, H in (("H8", 8), ("H16", 16)):
            q1, q2, n1, n2 = {}, {}, {}, {}
            for scene, rs in groups.items():
                a1, a2 = [], []
                for r in rs:
                    for w in r["exam"]:
                        if w["H"] != H or "qa1" not in w:
                            continue
                        n = r["n"]
                        a1.append(w["qa1"]/math.sqrt(n))
                        if "qa2" in w and w.get("elig14"):
                            a2.append(w["qa2"]/math.sqrt(n))
                q1[scene] = _rate(a1, K_EXAM*sg); q2[scene] = _rate(a2, K_EXAM*sg)
                n1[scene] = len(a1); n2[scene] = len(a2)
            exam[f"QA1_{key}"], exam[f"QA1_{key}_missing"] = _worst(q1)
            exam[f"QA2_{key}"], exam[f"QA2_{key}_missing"] = _worst(q2)
            exam[f"QA1_{key}_by_scene"] = q1; exam[f"QA2_{key}_by_scene"] = q2
            exam[f"QA1_{key}_n"] = n1; exam[f"QA2_{key}_n"] = n2
        el = [w.get("elig14", False) for r in train for w in r["exam"] if "qa1" in w]
        seg_expected = {r["cls"] for r in seg_src for row in r["segs"]
                        if row.get("full") or ("err" in row and row["a"]+row["L"]+AFTER <= 64)}
        seg_worst, seg_missing = _worst(seg, seg_expected)
        out[str(sg)] = {"seg_worst_cls": seg_worst, "seg_missing": seg_missing, "seg_by_cls": seg,
                        "seg_n": {c: len(v) for c, v in sorted(by_cls.items())}, **exam,
                        "elig_share": float(np.mean(el)) if el else None,
                        "step_max_p99": float(np.percentile([r["step_max"] for r in train], 99)) if train else None,
                        "complete": (not seg_missing and not any(exam[k] for k in exam if k.endswith("_missing"))
                                     and errors["total"] == 0),
                        "errors": errors["total"], "errors_by_kind": errors, "n": len(train), "n_seg_source": len(seg_src)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    if "--summary" in sys.argv:
        rest = sys.argv[sys.argv.index("--summary")+1:]
        sig = SIGMAS
        if "--sigmas" in rest:
            k = rest.index("--sigmas")
            sig = tuple(float(x) for x in rest[k+1].split(","))
            rest = rest[:k]+rest[k+2:]
        for f in rest:
            print(f, json.dumps(summarize(json.loads(Path(f).read_text()), sig)))
        sys.exit(0)
    ap.add_argument("out"); ap.add_argument("--system", choices=("m3", "bb"), required=True)
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--preview", default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--registered", action="store_true")
    ap.add_argument("--donor-min", type=float, default=None)
    ap.add_argument("--corner-tail", type=float, default=None, help="bouncing balls: corner tail width (0: end points)")
    a = ap.parse_args()
    if a.registered and a.preview:
        ap.error("--registered and --preview exclude each other")
    pv = json.loads(Path(a.preview).read_text()) if a.preview else ({"registered": True} if a.registered else None)
    if a.donor_min is not None:
        pv = {**(pv or {}), "donor_min": a.donor_min}
    if a.corner_tail is not None:
        pv = {**(pv or {}), "corner_tail": a.corner_tail}
    t = time.time()
    ids = range(a.offset, a.offset+a.n)
    if a.system == "m3":
        with Pool(a.workers, initializer=_init_m3, initargs=(pv,)) as pool:
            res = {"train": pool.map(m3_one, ids, chunksize=4)}
    else:
        with Pool(a.workers, initializer=_init_bb, initargs=(pv,)) as pool:
            res = {"train": pool.map(bb_train, ids, chunksize=2), "corner": pool.map(bb_corner, ids, chunksize=2)}
    res["meta"] = {"system": a.system, "n": a.n, "preview": pv, "seconds": round(time.time()-t), "sigmas": SIGMAS,
                   "after": AFTER, "k_seg": K_SEG, "k_exam": K_EXAM}
    Path(a.out).write_text(json.dumps(res))
    print(json.dumps(res["meta"]))

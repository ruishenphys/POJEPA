"""Data spec v1.4, M1 oscillator network (segment V14-m1-visibility): amplitude floors, drive floors and settle times from the
real model (physlaw.mechanics.OscillatorNet.v14(), event-driven), and the per-segment check on the endpoint corner.
Simulation only: no encoding, no training.

Jerry 2026-12-17 14:18 UTC: every applied action must visibly change the motion. Line (V14 visibility audit): remove one
non-zero action segment [a, b) (all other actions unchanged) and take the largest body position difference over ticks
a+1 .. b+16; it must be >= 3 sigma for 100 % of segments on the endpoint corner (all five masses 2, k = 4 k_a, gamma at its
upper end), with a margin of M1_MARGIN = 1.2 on the floors (= learnability.CAL_MARGIN). Jerry 15:23 UTC card, option B: gamma upper end 0.4 -> 0.1.

Floors by linear superposition (calibrate): from rest at the template, a 1-tick push of magnitude AMP along x and along y gives
the unit impulse responses h_x(t), h_y(t) (body position differences, px per unit |u|) of one corner geometry. The network is
linear up to the spring-direction terms (a few px against rest lengths 54-90 px; `superposition` measures the error), so a
push of length L along e(theta) answers sum_{j<L} (cos theta h_x(t-j) + sin theta h_y(t-j)). Per L: the smallest peak over
geometries (40 per topology, all four topologies) and 72 directions -> schedule.M1_RESPONSE; floors follow from sigma there.
Periodic drive (class D): the same superposition of the drive u_t = cos(2 pi (t + 1/2) / P + phi) e over the ticks left after
the latest onset (8), window up to the horizon; smallest peak over geometries, 72 directions and 24 phases ->
schedule.M1_DRIVE_RESPONSE.

Usage:
  python tools/v14_m1_check.py calibrate OUT.json [ids_per_topology]     impulse responses -> per-L / per-period minima, settle
  python tools/v14_m1_check.py settle OUT.json                           E rests: deformation first peak, training box
  python tools/v14_m1_check.py superposition OUT.json                    direct runs against the superposition prediction
  python tools/v14_m1_check.py verify OUT.json SIGMA N [procs]           v1.4 row at SIGMA: every segment of N corner trajectories
                                                                         (and N training ones: wall share, step p95)
"""
import json
from dataclasses import replace
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import core, schedule as S  # noqa: E402
from po_jepa.physlaw.mechanics import K_A, OscillatorNet  # noqa: E402

M = OscillatorNet.v14()
NAME = M.name
TOPOS = ("dumbbell", "triangle", "quad", "pentagon")
AMP = .5                  # magnitude of the calibration impulse
T = 64                    # ticks of an impulse response (A0 pushes reach 48 + 16)
AFTER = 16
NDIR, NPHASE = 72, 24
CORNER_T0 = 8             # latest drive onset (schedule.D_START)
SETTLE_LENGTHS = (6, 8, 12, 16)
SETTLE_MAG = .35
DG6_CAP = 48.            # px per tick, readable step cap (V14-core 2026-12-17 15:36 UTC)


def corner(n: int = 5, gamma: float | None = None, m: float = 2., k: float = 4*K_A) -> dict:
    return {**{f"m{i}": m for i in range(5)}, "k": k, "gamma": M.COEFS["gamma"].hi if gamma is None else gamma}


def setups(topo: str, count: int, params: dict | None, start: int = 0) -> list:
    """count setups of one topology (training topologies: the ids whose coin gives it, from `start` on)."""
    out, tid = [], start
    while len(out) < count:
        if topo in M.SHAPES:
            out.append(M.setup(tid, shape=topo, params=params))
        else:
            st = M.setup(tid, params=params)
            if st.geometry["topology"] == topo:
                out.append(st)
        tid += 1
    return out


def at_rest(st) -> np.ndarray:
    geo = st.geometry
    return M.pack(geo["rest"], np.zeros_like(geo["rest"]), 0., 0.)


def positions(Y: np.ndarray, n: int) -> np.ndarray:
    return Y[..., :2*n].reshape(*Y.shape[:-1], n, 2)


def impulse(st) -> np.ndarray:
    """-> h [2, T+1, n, 2]: position difference after tick t (t = 0..T) per unit |u| of a 1-tick push along x / y at tick 0."""
    n = M.n_of(st); y0 = at_rest(st)
    base = positions(M.advance(y0, np.zeros((T, 2)), st, 0, T), n)
    out = []
    for e in ((1., 0.), (0., 1.)):
        u = np.zeros((T, 2)); u[0] = AMP*np.array(e)
        out.append((positions(M.advance(y0, u, st, 0, T), n)-base)/AMP)
    return np.stack(out)


def _job(args):
    topo, tid_params, count = args
    params = tid_params
    res = []
    for st in setups(topo, count, params):
        res.append(impulse(st))
    return topo, res


def push_peaks(h: np.ndarray, L: int, ndir: int = NDIR, after: int = AFTER) -> np.ndarray:
    """h [2, T+1, n, 2] -> peak [ndir] (px per unit |u|) of a push of length L over ticks 1..L+after."""
    w = L+after
    R = np.zeros((2, w+1)+h.shape[2:])
    for j in range(L):                                   # push tick j adds h shifted by j
        R[:, j+1:w+1] += h[:, 1:w+1-j]
    th = 2*math.pi*np.arange(ndir)/ndir
    D = np.cos(th)[:, None, None, None]*R[0][None]+np.sin(th)[:, None, None, None]*R[1][None]   # [ndir, w+1, n, 2]
    return np.linalg.norm(D, axis=-1).max(-1)[:, 1:].max(-1)


def drive_peaks(h: np.ndarray, P: float, t0: int = CORNER_T0, ndir: int = NDIR, nphase: int = NPHASE) -> np.ndarray:
    """Peak (px per unit amplitude) of the whole drive (from onset t0 to the horizon) removed, window t0+1 .. horizon, per
    (direction, phase) -> [ndir * nphase]. Clipping to the square is ignored (only the corner tier reaches it)."""
    w = S.HORIZON-t0
    out = []
    for phi in 2*math.pi*np.arange(nphase)/nphase:
        a = np.cos(2*math.pi*(np.arange(w)+.5)/P+phi)       # drive value at ticks t0 .. H-1 (relative 0 .. w-1)
        R = np.zeros((2, w+1)+h.shape[2:])
        for j in range(w):
            R[:, j+1:w+1] += a[j]*h[:, 1:w+1-j]
        th = 2*math.pi*np.arange(ndir)/ndir
        D = np.cos(th)[:, None, None, None]*R[0][None]+np.sin(th)[:, None, None, None]*R[1][None]
        out.append(np.linalg.norm(D, axis=-1).max(-1)[:, 1:].max(-1))
    return np.concatenate(out)


def deformation(Dv: np.ndarray, m: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """Body differences [T, n, 2] minus their best rigid motion (mass-weighted translation and small rotation about the
    template centre of mass, least squares; the differences are a few px against a net of 54-130 px)."""
    r = rest-(m[:, None]*rest).sum(0)/m.sum()
    perp = np.stack((-r[:, 1], r[:, 0]), -1)
    Dv = Dv-(m[None, :, None]*Dv).sum(1, keepdims=True)/m.sum()
    om = (m[None, :]*(Dv*perp[None]).sum(-1)).sum(-1)/(m*(r**2).sum(-1)).sum()
    return Dv-om[:, None, None]*perp[None]


def first_peak_after(h: np.ndarray, m: np.ndarray, rest: np.ndarray, L: int, th: float, horizon: int = 48) -> int:
    """Ticks after the end of a push (length L, direction th) to the first local maximum of the spring deformation part of the
    difference (rigid translation and rotation removed, largest body): the spring response has unfolded once. The total
    difference of a free-floating net keeps growing while the pushed net drifts and turns (momentum decays only through
    gamma, never at gamma = 0), so its first peak is censored at the horizon; that rigid response is visible from the first
    tick. m [n] masses, rest [n, 2] template positions."""
    w = L+horizon
    R = np.zeros((2, w+1)+h.shape[2:])
    for j in range(L):
        R[:, j+1:w+1] += h[:, 1:w+1-j]
    Dv = deformation(math.cos(th)*R[0]+math.sin(th)*R[1], m, rest)         # [w+1, n, 2]
    D = np.linalg.norm(Dv, axis=-1).max(-1)
    tail = D[L:]
    loc = np.flatnonzero(tail[:-1] >= tail[1:])
    return int(loc[0]) if loc.size else horizon


def settle(out: str, count: int = 40, procs: int = 4):
    """E rests (V14_SETTLE): p75 / p90 of the deformation first peak over the training box (coefficients drawn per trajectory),
    `count` geometries per training topology, pushes of SETTLE_LENGTHS, one random direction each."""
    with Pool(procs) as pool:
        tr = pool.map(_job_train, [(tp, count) for tp in ("dumbbell", "triangle")])
    g = np.random.default_rng(78)
    fp = []
    for _, items in tr:
        for h, m, rest in items:
            for L in SETTLE_LENGTHS:
                fp.append(first_peak_after(h, m, rest, L, g.uniform(0, 2*math.pi)))
    fp = np.array(fp)
    res = {"lengths": SETTLE_LENGTHS, "n": int(fp.size), "censored": float((fp >= 48).mean()),
           **{f"p{q}": float(np.percentile(fp, q)) for q in (50, 75, 90)}}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def calibrate(out: str, count: int = 40, procs: int = 4):
    lengths = list(range(1, 49))
    jobs = [(tp, corner(), count) for tp in TOPOS]
    with Pool(procs) as pool:
        res = dict(pool.map(_job, jobs))
    per_L = {tp: {L: float(min(push_peaks(h, L).min() for h in res[tp])) for L in lengths} for tp in TOPOS}
    per_P = {tp: {P: float(min(drive_peaks(h, P).min() for h in res[tp])) for P in S.D_PERIODS} for tp in TOPOS}
    res_out = {"model": "OscillatorNet.v14", "gamma_hi": M.COEFS["gamma"].hi, "corner": corner(), "ids_per_topology": count,
               "push_response_px_per_unit": per_L, "min_over_topologies": {L: min(per_L[tp][L] for tp in TOPOS) for L in lengths},
               "drive_response_px_per_unit": {tp: {str(P): v for P, v in d.items()} for tp, d in per_P.items()},
               "drive_min_over_topologies": {str(P): min(per_P[tp][P] for tp in TOPOS) for P in S.D_PERIODS}}
    Path(out).write_text(json.dumps(res_out, indent=1))
    print(json.dumps({k: res_out[k] for k in ("min_over_topologies", "drive_min_over_topologies")}))


def _job_train(args):
    topo, count = args
    out, tid = [], 50000
    while len(out) < count:
        st = M.setup(tid)
        if st.geometry["topology"] == topo:
            out.append((impulse(st), np.array([st.params[f"m{i}"] for i in range(M.n_of(st))]), st.geometry["rest"]))
        tid += 1
    return topo, out


def superposition(out: str, target_px: float = 8.):
    """Direct pushes against the prediction (L 6 / 16 / 48, 3 directions, every topology, 3 corner geometries), at the
    magnitude whose predicted peak is target_px (the floor regime: 1.2 x 3 sigma is 4.4 px at sigma 1.21, 8.3 px at 2.3;
    capped at 0.5) and at |u| = 0.5 (far above every floor: walls and rotation break linearity there, reported only)."""
    rows = []
    for tp in TOPOS:
        for st in setups(tp, 3, corner()):
            h = impulse(st); n = M.n_of(st); y0 = at_rest(st)
            for L in (6, 16, 48):
                w = min(L+AFTER, T)
                unit = push_peaks(h, L, after=w-L)
                for d in (0, 25, 50):
                    th = 2*math.pi*d/NDIR
                    for regime, r in (("floor", min(.5, target_px/unit[d])), ("u_hi", .5)):
                        u = np.zeros((T, 2)); u[:L] = r*np.array([math.cos(th), math.sin(th)])
                        Y = positions(M.advance(y0, u, st, 0, w), n)-positions(M.advance(y0, np.zeros((T, 2)), st, 0, w), n)
                        direct = float(np.linalg.norm(Y, axis=-1).max(-1)[1:].max())
                        pred = float(r*unit[d])
                        rows.append({"topology": tp, "L": L, "dir": d, "regime": regime, "u": r, "direct": direct,
                                     "pred": pred, "rel": abs(direct-pred)/direct})
    Path(out).write_text(json.dumps(rows, indent=1))
    for regime in ("floor", "u_hi"):
        print(regime, "max relative error", max(r["rel"] for r in rows if r["regime"] == regime))


# ———————————————————— verification on real v1.4 trajectories ————————————————————
def runs(sc) -> list:
    """Non-zero segments (a, b) of a schedule; D: the whole drive (t0, H) as one."""
    if sc.cls == "D":
        t0 = sc.drive["t0"]
        return [(t0, sc.horizon, "drive")]
    return [(s.start, s.end, s.phase) for s in sc.segments if s.end > s.start and any(s.value)]


def _verify_one(args):
    i, mode, sigma = args
    S.SYSTEMS_V14["oscillator_net"] = S.m1_row(sigma)
    tid = 70000+i
    shape = None if mode in ("corner", "train") else mode.split(":")[1]
    params = None if mode == "train" else corner()
    try:
        st = M.setup(tid, shape=shape, params=params)
        sc = S.generate(NAME, core.rng(NAME, tid, core.STREAM_ACTION), version="v14")
        if sc.cls == "A0" and S.schedule_of(NAME, "v14").a0_rest_start:        # A0 releases the bodies at rest (Codex V14-m1 P2)
            st = replace(st, geometry={**st.geometry, "v0": np.zeros_like(st.geometry["v0"])})
        u = sc.u; rec = {}; X = M.trajectory(st, u, record=rec)
    except Exception as e:                               # reported, never dropped silently
        return {"i": i, "mode": mode, "error": repr(e)[:200]}
    n = M.n_of(st); H = len(u); rows = []
    pos = positions(X, n)                                # index f = tick f-1
    for a, b, phase in runs(sc):
        w = min(b+AFTER, H); uz = u.copy(); uz[a:b] = 0.
        try:
            Yb = positions(M.advance(X[a+1], uz, st, a, w-a), n)
        except Exception as e:
            rows.append({"a": a, "L": b-a, "phase": phase, "error": repr(e)[:200]})
            continue
        d = np.linalg.norm(pos[a+1:w+2]-Yb, axis=-1).max(-1)
        rows.append({"a": a, "L": b-a, "phase": phase, "full": b+AFTER <= H or phase == "drive",
                     "amp": float(np.hypot(*u[a])) if phase != "drive" else sc.drive["amplitude"],
                     "period": sc.drive["period"] if phase == "drive" else None, "peak": float(d[1:].max())})
    step = np.linalg.norm(np.diff(pos[1:], axis=0), axis=-1).max(-1)
    wall = any(e[1] == "wall" for e in rec.get("events", []))           # a wall impact or contact anywhere (between frames too)
    return {"i": i, "mode": mode, "cls": sc.cls, "topology": st.geometry["topology"], "segs": rows,
            "step_p95": float(np.percentile(step, 95)), "step_max": float(step.max()), "wall": wall}


def verify(out: str, sigma: float, n: int, procs: int = 4):
    modes = ("corner", "corner:quad", "corner:pentagon", "train")
    with Pool(procs) as pool:
        res = pool.map(_verify_one, [(i, m, sigma) for m in modes for i in range(n)], chunksize=2)
    Path(out).write_text(json.dumps({"sigma": sigma, "floors": S.m1_floors(sigma), "drive_floors": S.m1_drive_floors(sigma),
                                     "trajectories": res}))
    line = 3*sigma
    for m in modes:
        rr = [r for r in res if r["mode"] == m]
        err = [r for r in rr if "error" in r]
        segs = [s for r in rr if "segs" in r for s in r["segs"] if "peak" in s]
        seg_err = [s for r in rr if "segs" in r for s in r["segs"] if "error" in s]   # a failed counterfactual run is a fail
        full = [s for s in segs if s["full"]]
        bad = [s for s in full if s["peak"] < line]
        ratio = min((s["peak"]/line for s in full), default=float("nan"))
        nfail, nall = len(bad)+len(seg_err)+len(err), len(full)+len(seg_err)+len(err)   # trajectory errors count too
        print(m, "min peak/line %.3f" % ratio, "traj", len(rr), "errors", len(err), "segments", len(full), "segment errors",
              len(seg_err), "fail", nfail, "pass %.4f" % (1-nfail/max(1, nall)), "wall %.3f" % np.mean([r["wall"] for r in rr if "wall" in r]),
              "step p95 %.2f" % np.percentile([r["step_p95"] for r in rr if "step_p95" in r], 95),
              "step max %.2f" % max(r["step_max"] for r in rr if "step_max" in r), "over %g px %.4f" % (DG6_CAP, np.mean(
                  [r["step_max"] > DG6_CAP for r in rr if "step_max" in r])))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "calibrate":
        calibrate(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40)
    elif cmd == "settle":
        settle(sys.argv[2])
    elif cmd == "superposition":
        superposition(sys.argv[2])
    elif cmd == "verify":
        verify(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 4)
    else:
        raise SystemExit(__doc__)

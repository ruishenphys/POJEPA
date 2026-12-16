"""DSET1 scanner for the law-audit systems (spec v1.0 §3.2, §10 P1): simulator-level screening gates.

  python tools/physlaw_scan.py --system oscillator_net --out results/physlaw_scan        # all gates
  python tools/physlaw_scan.py --system forced_bodies --gates I0,I7 --n-train 200       # a subset

Gates (thresholds are the spec's provisional values; P7 freezes them before any model result is seen):
  I0   simulation certification: analytic references, step-halving convergence and order, energy budget / conservation,
       event detection and timing against a 4x-finer run, initial-value distributions (KS + DKW)
  I1a  context identifiability, full state (upper reference) and observable state (positions + f-level noise), by-family
       5-fold, gradient-boosted trees and an MLP (the better one), R² >= 0.6 per coordinate on train; combo / extrap reported
       separately; joint worst-direction R²; K = 4, 8, 16; local Fisher condition number and Cramér–Rao bound
  I1a-fit  (not in the default gate list; --gates ...,I1a-fit) simulator-fit readout over a window of any length
       (physlaw.fit_readout): a pair context of K transitions ("ctx8", "ctx16", "ctx24", "ctx32") or the whole trajectory
       ("traj"). Same line R² >= 0.6, bootstrap over families; combo / extrap judged separately. The window a system
       declares (LawModel.I1A_READOUT; M1, M2: ctx32, the registered context of spec v1.2) is the one written to the
       certification record as I1a-obs. --horizon 64 simulates the 64-tick main trajectories for this gate (registered
       starts 32, 38, 44, 50, 56; each id is read at two of them); on 32-tick data ctx32 is the single window t0 = 32.
  I1b  matched-rollout sensitivity: same id, only one coefficient switched between the ends of its training range, from A's true
       state at t0 - K over K = 8 ticks with A's actions: median gap >= 2.2 f, gaps < f in <= 20 % of windows; adjacent-fifth gap
  I2   event parameters and event rates by coefficient quintile
  I3   unobservable windows (hidden degrees of freedom; overlapping identical-looking bodies)
  I4   action distinguishability: own vs donor actions from t0 over T = 8 (inertial systems): median >= 3 f, < f in <= 20 %
  I6   leakage I6a / I6b / I6d gated, I6c reported (physlaw.leakage)
  I7   time scales: per-tick displacement p95 <= 16 px, worst corner > 16 px in <= 20 % of ticks, slowest motion, periods
Every interval is a bootstrap over families. Output: <out>/<system>_scan.json, <out>/<system>_scan.md and the certification
records reference/physlaw/<system>_certification.json (with --write-cert).
"""
import argparse
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
import sys
import time

# The probes fit thousands of small models: BLAS / OpenMP thread pools cost far more than the arithmetic (a 50x slow-down
# measured on 4 cores), so every pool is pinned to one thread before numpy / sklearn / torch load; parallelism is the
# process pool of pmap only. Numerical results do not depend on this.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np  # noqa: E402

from po_jepa.physlaw import certify, core, leakage, mechanics, time_index, fit_readout  # noqa: E402

F_PX = 2.3                  # provisional perception floor (pixels) until P7 measures f_{j,q,T}
K = time_index.K_CONTEXT
STARTS = time_index.SCAN_STARTS
I1A_LINE = .6
I1B_MEDIAN = 2.2*F_PX
I4_MEDIAN = 3*F_PX
BAD_SHARE = .2
COORD_COEF = {"log_m0": "m0", "log_m1": "m1", "log_k": "k", "gamma": "gamma", "mu": "mu"}
GATES = ("I0", "I1a", "I1b", "I2", "I3", "I4", "I6", "I7")
FIT_GATE = "I1a-fit"        # optional (minutes to hours of CPU); never part of the default list
FIT_WINDOWS = {"traj": None, "ctx8": 8, "ctx16": 16, "ctx24": 24, "ctx32": 32}      # name -> K transitions (None = whole trajectory)
FIT_STARTS_64 = (32, 38, 44, 50, 56)       # registered starts of the 64-tick main trajectories (spec v1.2 §3.8), K = 32;
                                           # provisional copy until the shared code (time_index) carries them
FIT_MU_BINS = (0., .2)                     # M2 friction strata of the report: mu = 0, (0, 0.2], > 0.2 px/tick^2
SCAN_HORIZON = 32                          # ticks simulated per trajectory (set by --horizon, I1a-fit only)
FIT_NOISE_SEED = 20261216


# ———————————————————— simulation helpers ————————————————————

def actions(system, tid):
    return core.expand(*core.commanded(system, tid, SCAN_HORIZON), SCAN_HORIZON)


def simulate(job):
    """job = (system, mode, tid, shape, override, substeps) → compact truth."""
    system, mode, tid, shape, override, substeps = job
    m = core.model(system)
    s = m.setup(tid, mode, shape, params=override)
    u = actions(system, tid)
    rec = {}
    states = m.trajectory(s, u, substeps=substeps, record=rec)
    E = m.energy(states, s)
    n = m.n_of(s)
    return {"tid": tid, "mode": mode, "n": n, "states": states, "pos": m.readout_target(states, s), "u": u,
            "events": rec.get("events", []), "params": dict(s.params), "meta": dict(s.meta), "coords": m.coordinates(s),
            "energy": E, "work": states[:, 4*n], "diss": states[:, 4*n+1], "E_scale": m.energy_scale(states[0], s),
            "momentum": m.momentum(states, s), "angmom": m.angular_momentum(states, s),
            "color_index": s.appearance["color_index"], "topology": s.geometry.get("topology", f"n{n}")}


def pmap(jobs, workers):
    if workers <= 1:
        return [simulate(j) for j in jobs]
    with get_context("fork").Pool(workers) as pool:
        return pool.map(simulate, jobs, chunksize=4)


def rollout(system, setup, state, u, t, T):
    """Positions [T+1, n, 2] from the full state at tick t, actions u (full horizon), T ticks."""
    m = core.model(system)
    st = m.advance(state, u, setup, t, T)
    return m.readout_target(st, setup)


def frame(m, tick):
    return tick-m.first_tick()


def gap(a, b):
    """RMS position difference over bodies and the K compared frames (frame 0 of the rollout is shared and skipped)."""
    d = np.asarray(a)[1:]-np.asarray(b)[1:]
    return float(np.sqrt(np.mean(np.sum(d**2, -1))))


def end_gap(a, b):
    """RMS over bodies of the position difference at the last compared frame (I4; spec §4.6: 'at t0 + T')."""
    d = np.asarray(a)[-1]-np.asarray(b)[-1]
    return float(np.sqrt(np.mean(np.sum(d**2, -1))))


def summary(gaps, line):
    g = np.asarray(gaps, dtype=np.float64)
    return {"median": float(np.median(g)), "share_below_f": float(np.mean(g < F_PX)), "n": int(g.size), "line": line,
            "pass": bool(np.median(g) >= line and np.mean(g < F_PX) <= BAD_SHARE)}


# ———————————————————— I0 ————————————————————

def i0(system, workers, n_conv=24):
    m = core.model(system)
    out = {}
    # (a) analytic references
    out["analytic"] = analytic_checks(system)
    # (b) step-halving convergence (production SUBSTEPS vs 2x, 4x)
    n0 = mechanics.SUBSTEPS
    ids = list(range(n_conv))
    runs = {n: pmap([(system, "train", t, None, None, n) for t in ids], workers) for n in (n0, 2*n0, 4*n0)}
    conv, conv_free, ev = [], [], []
    for k, t in enumerate(ids):
        trip = {n: runs[n][k]["pos"] for n in runs}
        c = certify.convergence(trip)
        conv.append(c)
        if not runs[n0][k]["events"] and not runs[4*n0][k]["events"] and c["order"] is not None:
            conv_free.append(c["order"])
        ev.append(certify.match_events(runs[n0][k]["events"], runs[4*n0][k]["events"]))
    halving = max(c["diff_n_2n"] for c in conv)
    out["halving"] = {"max_position_change_px": halving, "line": certify.HALVING_POSITION_PX,
                      "pass": halving <= certify.HALVING_POSITION_PX,
                      "order_event_free_median": float(np.median(conv_free)) if conv_free else None,
                      "n_event_free": len(conv_free), "n": len(conv)}
    nd = sum(e["nondegenerate"] for e in ev)
    det = sum(e["detected"] for e in ev)
    worst = max((e["worst_time_error"] for e in ev), default=0.)
    out["events"] = {"nondegenerate": nd, "detected": det, "rate": det/nd if nd else 1., "worst_time_error": worst,
                     "pass": det == nd and worst <= certify.EVENT_TIME_TOL,
                     "kinds": sorted({e[1] for r in runs[n0] for e in r["events"]})}
    # (c) energy budget on every trajectory; conservation on the conservative subset
    bud = [certify.energy_budget(r["energy"], r["work"], r["diss"], r["E_scale"])["budget_residual"] for r in runs[n0]]
    out["budget"] = {"max_residual": float(max(bud)), "line": certify.BUDGET_CLOSURE, "pass": max(bud) <= certify.BUDGET_CLOSURE,
                     "note": "friction-stop maps book the removed residual kinetic energy as dissipation (M2); the stop timing "
                             "error is bounded by the step-halving gate"}
    out["conservation"] = conservation_check(system, workers)
    # (d) initial-value distributions (samplers) against their declared laws
    out["distributions"] = distribution_checks(system)
    out["pass"] = all(v.get("pass", True) for v in out.values() if isinstance(v, dict))
    return out


def analytic_checks(system):
    m = core.model(system)
    res = {}
    if system == "oscillator_net":
        # dumbbell, no spin, displacements along the axis, undamped, no action: 1-D harmonic oscillator of the reduced mass
        errs = []
        for tid in range(40):
            s = m.setup(tid, params={"gamma": 0.}, shape=None)
            if s.geometry["topology"] != "dumbbell":
                continue
            geo = dict(s.geometry)
            rest = geo["rest"]; e = (rest[1]-rest[0])/np.hypot(*(rest[1]-rest[0]))
            d0, d1 = 6.*e, -3.*e
            geo["x0"] = rest+np.stack((d0, d1)); geo["v0"] = np.zeros((2, 2))
            s = core.Setup(s.system, s.trajectory_id, s.params, s.meta, geo, s.appearance)
            u = np.zeros((32, 2))
            st = m.trajectory(s, u)
            x = m.readout_target(st, s)
            m0, m1, k = s.params["m0"], s.params["m1"], s.params["k"]
            mu = m0*m1/(m0+m1); w = math.sqrt(k/mu)
            ext0 = float((d1-d0)@e)                      # extension of the 0–1 spring at t = -1
            tt = np.arange(-1, 33)+1.
            ext = ext0*np.cos(w*tt)
            com = (m0*rest[0]+m1*rest[1]+m0*d0+m1*d1)/(m0+m1)
            ref0 = com-(m1/(m0+m1))*(geo["lengths"][0]+ext)[:, None]*e
            ref1 = com+(m0/(m0+m1))*(geo["lengths"][0]+ext)[:, None]*e
            errs.append(max(np.abs(x[:, 0]-ref0).max(), np.abs(x[:, 1]-ref1).max()))
        res["dumbbell_harmonic"] = {"max_error_px": float(max(errs)), "n": len(errs), "line": certify.ANALYTIC_TOL,
                                    "pass": max(errs) <= certify.ANALYTIC_TOL}
    if system == "forced_bodies":
        # (1) one body, no friction, linear drag, push0 with the trajectory's actions: exact exponential relaxation per tick
        errs, stop_err = [], []
        for tid in range(60):
            s = m.setup(tid)
            if s.geometry["n"] != 1:
                continue
            p = {**s.params, "mu": 0., "mode": "push0", "gamma": max(s.params["gamma"], .05)}
            s = core.Setup(s.system, tid, p, s.meta, s.geometry, s.appearance)
            u = actions(system, tid)
            rec = {}
            st = m.trajectory(s, u, record=rec)
            if rec.get("events"):
                continue
            g = p["gamma"]; x = s.geometry["x0"][0].copy(); v = s.geometry["v0"][0].copy()
            ref = [x.copy()]
            for t in range(-1, 32):
                a = m.F0*(u[t] if t >= 0 else np.zeros(2))/p["m0"]
                vinf = a/g; ex = math.exp(-g)
                x = x+vinf+(v-vinf)*(1-ex)/g; v = vinf+(v-vinf)*ex
                ref.append(x.copy())
            errs.append(float(np.abs(m.readout_target(st, s)[:, 0]-np.array(ref)).max()))
        res["drag_relaxation"] = {"max_error_px": float(max(errs)), "n": len(errs), "line": certify.ANALYTIC_TOL,
                                  "pass": max(errs) <= certify.ANALYTIC_TOL}
        # (2) coasting under kinetic friction only: v(t) = v0 - mu t until the stop at |v0| / mu (exact event time)
        for tid in range(60):
            s = m.setup(tid)
            if s.geometry["n"] != 1:
                continue
            p = {**s.params, "gamma": 0., "mu": .2, "ratio": 1.2}
            geo = {**s.geometry, "v0": np.array([[1.7, -.9]])}
            s = core.Setup(s.system, tid, p, s.meta, geo, s.appearance)
            rec = {}
            st = m.trajectory(s, np.zeros((32, 2)), record=rec)
            v0 = geo["v0"][0]; sp = np.hypot(*v0); ts = sp/.2
            stops = [e for e in rec["events"] if e[1] == "stick"]
            x_end = geo["x0"][0]+v0/sp*(sp*ts-.5*.2*ts**2)
            stop_err.append((abs(stops[0][0]-(ts-1.)) if stops else float("inf"),
                             float(np.abs(m.readout_target(st, s)[-1, 0]-x_end).max())))
        te = max(a for a, _ in stop_err); xe = max(b for _, b in stop_err)
        res["friction_stop"] = {"max_stop_time_error_ticks": te, "max_rest_position_error_px": xe, "n": len(stop_err),
                                "pass": te <= certify.EVENT_TIME_TOL and xe <= certify.HALVING_POSITION_PX}
    res["pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict))
    return res


def conservation_check(system, workers, n=24):
    """Conservative subset (undamped, frictionless, no action): energy drift / E_scale; momentum and angular momentum drift on
    wall- and contact-free trajectories (M1: momentum and angular momentum; M2: energy only, walls reflect)."""
    m = core.model(system)
    override = {"gamma": 0.}
    if system == "forced_bodies":
        override.update({"mu": 0.})
    drifts, mom, ang = [], [], []
    for tid in range(n):
        s = m.setup(tid, params=override)
        rec = {}
        st = m.trajectory(s, np.zeros((32, 2)), record=rec)
        E = m.energy(st, s); sc = m.energy_scale(st[0], s)
        drifts.append(float(np.abs(E-E[0]).max()/sc))
        if not rec.get("events"):
            P = m.momentum(st, s); L = m.angular_momentum(st, s)
            pscale = float(np.sqrt(2*sc*m.masses(s).sum())); lscale = pscale*128.
            mom.append(float(np.abs(P-P[0]).max()/pscale)); ang.append(float(np.abs(L-L[0]).max()/lscale))
    out = {"energy_drift_max": max(drifts), "line": certify.CONSERVATION_DRIFT, "n": n,
           "momentum_drift_max": max(mom) if mom else None, "angular_momentum_drift_max": max(ang) if ang else None,
           "n_contact_free": len(mom)}
    out["pass"] = out["energy_drift_max"] <= certify.CONSERVATION_DRIFT and all(
        x is None or x <= certify.CONSERVATION_DRIFT for x in (out["momentum_drift_max"], out["angular_momentum_drift_max"]))
    return out


def distribution_checks(system, n=100_000):
    """Samplers vs their declared distributions (KS + DKW, n = 1e5): M2 initial speed U[0, SPEED_MAX]; M1 displacement
    radius (uniform in a DISPLACEMENT px disc: F(r) = (r / DISPLACEMENT)^2). Geometry only (no simulation)."""
    m = core.model(system)
    res = {}
    if system == "forced_bodies":
        sp = np.array([np.hypot(*m.geometry(t, None)["v0"][0]) for t in range(n)])
        res["initial_speed_uniform"] = certify.distribution_equivalence(sp, lambda x: np.clip(x/m.SPEED_MAX, 0., 1.))
    else:
        r = []
        for t in range(n):
            g = m.geometry(t, None)
            r.append(np.hypot(*(g["x0"][0]-g["rest"][0])))
        res["displacement_radius"] = certify.distribution_equivalence(np.array(r), lambda x: np.clip((x/m.DISPLACEMENT)**2, 0., 1.))
    res["pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict))
    return res


# ———————————————————— I7 ————————————————————

def corner_params(system):
    m = core.model(system)
    if system == "oscillator_net":
        return {**{f"m{i}": .5 for i in range(5)}, "k": m.COEFS["k"].hi, "gamma": 0.}
    return {**{f"m{i}": .5 for i in range(4)}, "gamma": 0., "mu": 0.,
            "mode": "push0"}


def i7(system, sims, workers):
    disp = np.concatenate([np.linalg.norm(np.diff(r["pos"], axis=0), axis=-1).max(-1) for r in sims])
    corner = pmap([(system, "train", t, None, corner_params(system), None) for t in range(200)], workers)
    if system == "forced_bodies":
        corner = [r for r in corner if r["n"] == 1]
    cd = np.concatenate([np.linalg.norm(np.diff(r["pos"], axis=0), axis=-1).max(-1) for r in corner])
    four = np.concatenate([np.linalg.norm(r["pos"][4:]-r["pos"][:-4], axis=-1).max(-1) for r in sims])
    out = {"p95_displacement": float(np.percentile(disp, 95)), "line_p95": 16.,
           "corner_share_above_16": float(np.mean(cd > 16.)), "corner_p95": float(np.percentile(cd, 95)), "line_corner": BAD_SHARE,
           "n_corner_trajectories": len(corner),
           "four_tick_displacement_median": float(np.median(four)), "four_tick_share_below_f": float(np.mean(four < F_PX))}
    out["periods"] = periods(system, sims)
    out["pass"] = out["p95_displacement"] <= 16. and out["corner_share_above_16"] <= BAD_SHARE
    return out


def periods(system, sims):
    m = core.model(system)
    if system == "oscillator_net":
        P = []
        for r in sims[:300]:
            s = m.setup(r["tid"])
            n = m.n_of(s); rest = s.geometry["rest"]
            Kmat = np.zeros((2*n, 2*n))
            for e, (i, j) in enumerate(s.geometry["edges"]):
                d = rest[j]-rest[i]; ee = d/np.hypot(*d); blk = s.params["k"]*np.outer(ee, ee)
                for a, b, sg in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                    Kmat[2*a:2*a+2, 2*b:2*b+2] += sg*blk
            Minv = np.repeat(1./m.masses(s), 2)
            w2 = np.linalg.eigvals(Minv[:, None]*Kmat).real
            w2 = w2[w2 > 1e-9]
            P += list(2*np.pi/np.sqrt(w2))
        return {"normal_mode_period_p01": float(np.percentile(P, 1)), "normal_mode_period_p99": float(np.percentile(P, 99)),
                "min": float(min(P)), "max": float(max(P)), "line": [4, 32]}
    tau = [1./r["params"]["gamma"] for r in sims if r["params"]["gamma"] > 0]
    stop = [np.hypot(*r["states"][0][2*r["n"]:2*r["n"]+2])/r["params"]["mu"] for r in sims if r["params"]["mu"] > 0]
    return {"drag_time_p05": float(np.percentile(tau, 5)), "drag_time_p95": float(np.percentile(tau, 95)),
            "coast_stop_time_median": float(np.median(stop)), "note": "first-order relaxations; I4 judged at T = 8"}


# ———————————————————— I4 ————————————————————

def i4(system, sims, n=120, T=8):
    m = core.model(system)
    gaps = []
    by_id = {r["tid"]: r for r in sims}
    ids = [r["tid"] for r in sims][:n]
    for tid in ids:
        r = by_id[tid]
        s = m.setup(tid)
        donor = actions(system, (tid+5) % 1600)
        for t0 in STARTS:
            u2 = r["u"].copy(); u2[t0:t0+T] = donor[t0:t0+T]
            a = r["pos"][frame(m, t0):frame(m, t0)+T+1]
            b = rollout(system, s, r["states"][frame(m, t0)], u2, t0, T)
            gaps.append(end_gap(a, b))
    return {"T": T, **summary(gaps, I4_MEDIAN), "note": "donor = actions of id + 5 (the datasets.donor_id spacing); "
            "RMS over bodies of the position difference at t0 + T (spec §4.6, scripts/derived_scales.py)"}


# ———————————————————— I1b ————————————————————

def i1b(system, sims, per=16):
    m = core.model(system)
    out = {}
    for coord, coef in COORD_COEF.items():
        if coord not in m.COORDS:
            continue
        c = m.COEFS[coef]
        pool = [r for r in sims if np.isfinite(r["coords"][coord])][:per]
        res = {}
        for label, (qa, qb) in (("ends", (0., 1.)), ("adjacent_fifth", (.4, .6))):
            A, B = c.value(qa), c.value(qb)
            gaps = []
            for r in pool:
                for va, vb in ((A, B), (B, A)):
                    sa = m.setup(r["tid"], params={coef: va}); sb = m.setup(r["tid"], params={coef: vb})
                    st = m.trajectory(sa, r["u"])
                    for t0 in STARTS:
                        if coord.startswith("log_m") and not np.any(r["u"][t0-K:t0]):
                            continue              # mass: contexts with a non-zero action only (as in I1a)
                        f0 = frame(m, t0-K)
                        a = m.readout_target(st[f0:f0+K+1], sa)
                        b = rollout(system, sb, st[f0], r["u"], t0-K, K)
                        gaps.append(gap(a, b))
            res[label] = summary(gaps, I1B_MEDIAN) if label == "ends" else {
                "median": float(np.median(gaps)), "share_below_f": float(np.mean(np.asarray(gaps) < F_PX))}
            res[label]["values"] = [A, B]
        res["pass"] = res["ends"]["pass"]
        out[coord] = res
    return out


# ———————————————————— I1a ————————————————————

def _pad(x, nmax):
    """x [F, n, 2] → [F, nmax, 2] zero-padded."""
    out = np.zeros((x.shape[0], nmax, 2)); out[:, :x.shape[1]] = x
    return out


def window_features(m, r, t0, level, k=K, rng=None):
    ti = time_index.TimeIndex(m.encoding, K=k)
    n = r["n"]; nmax = m.NMAX
    acts = r["u"][list(ti.context_actions(t0))].ravel()
    onehot = np.eye(nmax)[n-1]
    if level == "full":
        idx = [frame(m, t) for t in ti.context_feature_steps(t0)]
        st = r["states"][idx]
        x = st[:, :2*n].reshape(len(idx), n, 2); v = st[:, 2*n:4*n].reshape(len(idx), n, 2)
        x = x-x[0].mean(0)
        return np.concatenate((_pad(x, nmax).ravel(), _pad(v, nmax).ravel(), acts, onehot))
    frames = ti.context_raw_frames(t0)
    ti.assert_context_frames(t0, frames)
    x = r["pos"][[frame(m, t) for t in frames]]+rng.normal(0., F_PX, (len(frames), n, 2))
    x = x-x[0].mean(0)
    d1 = np.diff(x, axis=0); d2 = np.diff(d1, axis=0)
    return np.concatenate((_pad(x, nmax).ravel(), _pad(d1, nmax).ravel(), _pad(d2, nmax).ravel(), acts, onehot))


def build(m, sims, level, k=K, windows=2, seed=0):
    rng = np.random.Generator(np.random.PCG64(seed))
    X, Y, G, ctx_act, T0 = [], [], [], [], []
    names = list(m.COORDS)
    starts = [t for t in STARTS if t >= k]
    for r in sims:
        for w in range(windows):
            t0 = starts[(r["tid"]+2*w) % len(starts)]
            X.append(window_features(m, r, t0, level, k, rng))
            Y.append([r["coords"][c] for c in names]); G.append(r["tid"])
            ctx_act.append(bool(np.any(r["u"][t0-k:t0]))); T0.append(t0)
    return np.array(X), np.array(Y, dtype=np.float64), np.array(G), np.array(ctx_act), names


def _models():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {"gbt": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, random_state=0),
            "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=600,
                                                                        early_stopping=True, random_state=0))}


def _fit_predict(make):
    def fp(Xtr, ytr, Xte):
        return make().fit(Xtr, ytr).predict(Xte)
    return fp


def i1a_level(m, train, ood, level, subsets):
    X, Y, G, ctx, names = build(m, train, level)
    out = {}
    models = _models()
    best_models = {}
    for j, cname in enumerate(names):
        mask = np.isfinite(Y[:, j]) & subsets.get(cname, lambda c: np.ones(len(c), bool))(ctx)
        best = None
        for mname, make in models.items():
            pred = np.full(len(Y), np.nan)
            pred[mask] = leakage.oof(_fit_predict(make), X[mask], Y[mask, j], G[mask])
            stat = leakage.r2_with_upper(Y[:, j], pred, G)
            lo = certify.bootstrap_ci(certify.r2, G[mask], Y[mask, j], pred[mask], n_boot=300)
            cand = {"model": mname, "r2": stat["r2"], "ci": lo, "n": int(mask.sum()), "pred": pred}
            if best is None or cand["r2"] > best["r2"]:
                best = cand
        best_models[cname] = (best["model"], mask)
        out[cname] = {k: v for k, v in best.items() if k != "pred"}
        out[cname]["status"] = certify.judge(best["r2"], best["ci"], I1A_LINE)
        out[cname]["_pred"] = best["pred"]
    # joint worst-direction R² over coordinates finite on the same rows (standardised by the train prior covariance)
    finite = np.isfinite(Y).all(1) & np.all([np.isfinite(out[c]["_pred"]) for c in names], axis=0)
    joint = None
    if finite.sum() > 50:
        P = np.cov(Y[finite].T); Eps = np.cov((np.stack([out[c]["_pred"] for c in names], 1)[finite]-Y[finite]).T)
        lam = float(np.max(np.real(np.linalg.eigvals(np.linalg.solve(P, Eps)))))
        joint = {"coords": names, "worst_direction_r2": 1.-lam, "n": int(finite.sum())}
    for c in names:
        out[c].pop("_pred")
    # combo / extrap: fit on all train rows, predict the held-out regions
    if ood:
        for mode, rows in ood.items():
            Xo, Yo, Go, ctxo, _ = build(m, rows, level, seed=1)
            for j, cname in enumerate(names):
                coef = COORD_COEF[cname]
                sel = np.array([(coef in (r["meta"].get("combo") or ())) if mode == "combo" else r["meta"].get("extrap") == coef
                                for r in rows for _ in range(2)])
                maskt = best_models[cname][1]
                mo = sel & np.isfinite(Yo[:, j]) & subsets.get(cname, lambda c: np.ones(len(c), bool))(ctxo)
                if mo.sum() < 10:
                    out[cname][mode] = {"n": int(mo.sum()), "r2": None}
                    continue
                model = models[best_models[cname][0]]().fit(X[maskt], Y[maskt, j])
                pred = model.predict(Xo[mo])
                ci = certify.bootstrap_ci(certify.r2, Go[mo], Yo[mo, j], pred, n_boot=300)
                r2v = certify.r2(Yo[mo, j], pred)
                out[cname][mode] = {"n": int(mo.sum()), "r2": r2v, "ci": ci, "status": certify.judge(r2v, ci, I1A_LINE)}
    return out, joint


def fisher(system, sims, n=20, h=1e-4):
    """Local Fisher information of the observable context (positions of the K + 2 raw frames, noise f) w.r.t. the coordinates:
    condition number and Cramér–Rao bounds relative to the training prior standard deviation."""
    m = core.model(system)
    names = list(m.COORDS)
    conds, crb = [], {c: [] for c in names}
    prior_sd = {c: np.nanstd([r["coords"][c] for r in sims]) for c in names}
    ti = time_index.TimeIndex(m.encoding)
    for r in sims[:n]:
        live = [c for c in names if np.isfinite(r["coords"][c])]
        t0 = STARTS[r["tid"] % len(STARTS)]
        frames = [frame(m, t) for t in ti.context_raw_frames(t0)]

        def obs(coord, delta):
            coef = COORD_COEF[coord]; val = r["params"][coef]
            new = math.exp(math.log(val)+delta) if coord.startswith("log_") else max(val+delta, 0.)
            s = m.setup(r["tid"], params={coef: new})
            st = m.trajectory(s, r["u"])
            return m.readout_target(st, s)[frames].ravel(), new
        J = []
        for c in live:
            (p, vp), (q, vq) = obs(c, h), obs(c, -h)
            step = (math.log(vp)-math.log(vq)) if c.startswith("log_") else (vp-vq)
            J.append((p-q)/step)
        J = np.array(J).T
        I = J.T@J/F_PX**2
        conds.append(float(np.linalg.cond(I)))
        try:
            inv = np.linalg.inv(I)
            for k, c in enumerate(live):
                crb[c].append(float(math.sqrt(max(inv[k, k], 0.))/prior_sd[c]))
        except np.linalg.LinAlgError:
            pass
    return {"condition_number_median": float(np.median(conds)), "condition_number_max": float(np.max(conds)),
            "crb_over_prior_sd_median": {c: float(np.median(v)) if v else None for c, v in crb.items()}, "n": n}


def i1a(system, train, ood):
    m = core.model(system)
    subsets = {}
    for c in m.COORDS:
        if c.startswith("log_m"):
            subsets[c] = lambda ctx: ctx             # mass claims only on contexts with a non-zero action (system card M1;
                                                     # M2 likewise: with u = 0 nothing in the window depends on m)
    out = {}
    for level in ("full", "obs"):
        res, joint = i1a_level(m, train, ood if level == "obs" else None, level, subsets)
        out[level] = {"coords": res, "joint": joint}
    # K = 4 and 16 at the observable level (train only)
    out["obs_by_K"] = {}
    for k in (4, 16):
        X, Y, G, ctx, names = build(m, train, "obs", k=k)
        row = {}
        for j, c in enumerate(names):
            mask = np.isfinite(Y[:, j]) & subsets.get(c, lambda cc: np.ones(len(cc), bool))(ctx)
            pred = leakage.oof(_fit_predict(_models()["gbt"]), X[mask], Y[mask, j], G[mask])
            row[c] = certify.r2(Y[mask, j], pred)
        out["obs_by_K"][k] = row
    out["fisher_obs"] = fisher(system, train)
    terms = {}
    for c, r in out["obs"]["coords"].items():
        if r["status"] == "pass":
            terms.setdefault(m.COEFS[COORD_COEF[c]].term, []).append(c)
    out["distinct_terms_passing_obs"] = terms
    return out


# ———————————————————— I1a-fit: simulator-fit readout over a window ————————————————————

def fit_starts(H, k):
    """Starts t0 of the contexts of K = k transitions on an H-tick trajectory."""
    if k == 32:
        return FIT_STARTS_64 if H == 64 else (32,)
    return tuple(t for t in STARTS if t >= k)


def fit_windows(m, r, window):
    """→ list of (first tick, last tick, first action hidden) of the frames the reader gets. "traj": every frame of the
    trajectory. "ctxK": the raw frames of the pair context of K transitions ending at t0 (time_index); every id is read
    at two of the starts (one when there is only one), the same choice as the context probes (build())."""
    H = len(r["u"])
    k = FIT_WINDOWS[window]
    if k is None:
        return [(m.first_tick(), H, False)]
    if k == H:                                   # the context that fills a 32-tick trajectory: t0 = H, frames -1 .. H
        return [(m.first_tick(), H, m.encoding == "pair")]
    starts = fit_starts(H, k)
    ti = time_index.TimeIndex(m.encoding, horizon=H, K=k)
    out = []
    for w in range(min(2, len(starts))):
        t0 = starts[(r["tid"]+2*w) % len(starts)]
        frames = ti.context_raw_frames(t0)
        ti.assert_context_frames(t0, frames)
        out.append((frames[0], t0, m.encoding == "pair"))
    return out


def fit_observation(m, r, window, w=0):
    """Everything the estimator gets, and nothing else: noisy positions of the window, its actions, the scene label.
    The noise depends only on (trajectory id, window)."""
    first, last, hide = fit_windows(m, r, window)[w]
    pos = np.asarray(r["pos"])[frame(m, first):frame(m, last)+1]
    g = np.random.Generator(np.random.PCG64([FIT_NOISE_SEED, core.SYSTEM_INDEX[m.name], r["tid"], first+1, last]))
    osc = m.name == "oscillator_net"
    scene = fit_readout.Scene(m.name, int(r["n"]), r["topology"] if osc else None, None if osc else r["params"]["mode"])
    return {"tid": r["tid"], "w": w, "scene": scene, "observed": pos+g.normal(0., F_PX, pos.shape),
            "u": fit_readout.window_actions(r["u"], first, last, hide), "ticks": (first, last)}


def fit_estimate(obs):
    e = fit_readout.estimate(obs["scene"], obs["observed"], obs["u"], F_PX)
    return {"tid": obs["tid"], "w": obs["w"], "coords": e["coords"], "cost": e["cost"], "costs": e["costs"], "nfev": e["nfev"],
            "chi2": e["chi2"], "dof": e["dof"], "theta": e["theta"].tolist()}


def fit_diagnostics(m, r, obs, est):
    """Uses the truth, after the estimate and never for it: the fit model's distance from the reference simulator at the
    true parameters (px, max over the window) and the cost of the true parameters (a solution costing more missed the
    optimum; one costing less is the noise-limited optimum)."""
    first, last = obs["ticks"]
    s = m.setup(r["tid"], r["mode"])
    theta = fit_readout.true_theta(obs["scene"], s, r["states"][frame(m, first)])
    hidden = np.isnan(obs["u"]).any(1)
    theta = np.concatenate((theta, *(np.zeros(2) if first+i < 0 else r["u"][first+i] for i in np.flatnonzero(hidden))))
    prob = fit_readout.Problem(obs["scene"], obs["observed"], obs["u"], F_PX)
    sim = prob.fit.simulate(theta[None])[0]
    res = prob.residuals(theta)
    return {"model_gap_px": float(np.abs(sim-np.asarray(r["pos"])[frame(m, first):frame(m, last)+1]).max()),
            "cost_truth": float(.5*res@res)}


def fit_job(job):
    system, r, window, w = job
    m = core.model(system)
    obs = fit_observation(m, r, window, w)
    t = time.time()
    est = fit_estimate(obs)
    est["seconds"] = time.time()-t
    est.update(fit_diagnostics(m, r, obs, est))
    est["given_action"] = bool(np.nansum(np.abs(obs["u"])) > 0.)
    return est


def fit_rows(system, sims, window, workers, cache=None):
    """Estimates of every window of every trajectory in sims → (sims repeated per window, rows), aligned.
    cache: a JSON-lines file, appended as fits finish and reused."""
    m = core.model(system)
    done = {}
    if cache is not None and cache.exists():
        done = {(row["tid"], row.get("w", 0)): row for row in map(json.loads, cache.read_text().splitlines())}
    keys = [(r, w) for r in sims for w in range(len(fit_windows(m, r, window)))]
    jobs = [(system, {k: r[k] for k in ("tid", "mode", "n", "topology", "pos", "u", "states", "params")}, window, w)
            for r, w in keys if (r["tid"], w) not in done]
    if jobs:
        out = cache.open("a") if cache is not None else None
        with get_context("fork").Pool(max(workers, 1)) as pool:
            for row in pool.imap_unordered(fit_job, jobs):
                done[(row["tid"], row["w"])] = row
                if out is not None:
                    out.write(json.dumps(jsonable(row))+"\n"); out.flush()
        if out is not None:
            out.close()
    return [r for r, _ in keys], [done[(r["tid"], w)] for r, w in keys]


def fit_strata(m, r):
    """Report strata of one trajectory (truth, for the report only): the scene, and for M2 the friction bin."""
    if m.name == "oscillator_net":
        return (r["topology"],)
    mu = r["params"]["mu"]
    lo, hi = FIT_MU_BINS
    return (r["params"]["mode"], "mu=0" if mu <= lo else f"mu<={hi}" if mu <= hi else f"mu>{hi}")


def fit_stats(m, sims, rows, select=None):
    """Per coordinate R² with a family bootstrap and the status against the unchanged line. Mass coordinates are judged only
    on windows with a non-zero given action. select(r, coordinate) restricts the rows (combo / extrap sub-sets)."""
    names = list(m.COORDS)
    G = np.array([r["tid"] for r in sims])
    act = np.array([row["given_action"] for row in rows])
    out, preds, Y = {}, [], []
    for c in names:
        y = np.array([r["coords"][c] for r in sims], dtype=np.float64)
        pred = np.array([row["coords"].get(c, np.nan) for row in rows], dtype=np.float64)
        mask = np.isfinite(y) & np.isfinite(pred)
        if c.startswith("log_m"):
            mask &= act
        if select is not None:
            mask &= np.array([select(r, c) for r in sims])
        Y.append(np.where(mask, y, np.nan)); preds.append(np.where(mask, pred, np.nan))
        if mask.sum() < 10 or np.var(y[mask]) == 0.:
            out[c] = {"n": int(mask.sum()), "r2": None, "status": "pending"}
            continue
        r2v = certify.r2(y[mask], pred[mask])
        ci = certify.bootstrap_ci(certify.r2, G[mask], y[mask], pred[mask], n_boot=1000)
        sd = fit_readout.prior_moments(m.COEFS[COORD_COEF[c]])[1]
        scenes = {}
        labels = [fit_strata(m, r) for r in sims]
        for key in sorted({k for lab in labels for k in lab}):
            sub = mask & np.array([key in lab for lab in labels])
            if sub.sum() >= 10 and np.var(y[sub]) > 0.:
                scenes[key] = {"n": int(sub.sum()), "r2": certify.r2(y[sub], pred[sub])}
        out[c] = {"n": int(mask.sum()), "r2": r2v, "ci": ci, "status": certify.judge(r2v, ci, I1A_LINE),
                  "median_abs_error_over_prior_sd": float(np.median(np.abs(pred[mask]-y[mask]))/sd), "by_scene": scenes}
    Y = np.array(Y).T; P = np.array(preds).T
    joint = {}
    live = [j for j, c in enumerate(names) if out[c]["r2"] is not None]
    finite = np.isfinite(Y[:, live]).all(1) if live else np.zeros(len(sims), bool)
    if len(live) > 1 and finite.sum() > 50:       # worst direction over the coordinates judged on the same rows
        prior = np.cov(Y[finite][:, live].T); err = np.cov((P[finite][:, live]-Y[finite][:, live]).T)
        lam = float(np.max(np.real(np.linalg.eigvals(np.linalg.solve(prior, err)))))
        joint = {"coords": [names[j] for j in live], "worst_direction_r2": 1.-lam, "n": int(finite.sum())}
    return out, joint


def i1a_fit(system, train, ood, windows, workers, out_dir=None):
    m = core.model(system)
    res = {"estimator": "simulator fit (physlaw.fit_readout)", "noise_px": F_PX, "line": I1A_LINE, "windows": {}}
    for w in windows:
        tag = "" if len(train[0]["u"]) == 32 else f"_h{len(train[0]['u'])}"
        cache = None if out_dir is None else out_dir/f"{system}_fit_{w}{tag}_train.jsonl"
        sims, rows = fit_rows(system, train, w, workers, cache)
        coords, joint = fit_stats(m, sims, rows)
        entry = {"n": len(rows), "families": len(train), "horizon": len(train[0]["u"]),
                 "starts": sorted({s[1] for r in train for s in fit_windows(m, r, w)}), "coords": coords, "joint": joint,
                 "model_gap_px": {"median": float(np.median([r["model_gap_px"] for r in rows])),
                                  "max": float(np.max([r["model_gap_px"] for r in rows]))},
                 "share_cost_above_truth": float(np.mean([r["cost"] > r["cost_truth"]+1e-6 for r in rows])),
                 "seconds_median": float(np.median([r["seconds"] for r in rows])),
                 "seconds_total": float(np.sum([r["seconds"] for r in rows]))}
        for mode, sims in (ood or {}).items():
            cache = None if out_dir is None else out_dir/f"{system}_fit_{w}{tag}_{mode}.jsonl"
            sims, orows = fit_rows(system, sims, w, workers, cache)
            key = "combo" if mode == "combo" else "extrap"
            sel = (lambda r, c: COORD_COEF[c] in (r["meta"].get("combo") or ())) if mode == "combo" \
                else (lambda r, c: r["meta"].get("extrap") == COORD_COEF[c])
            stats, _ = fit_stats(m, sims, orows, sel)
            for c, st in stats.items():
                entry["coords"][c][key] = {k: v for k, v in st.items() if k in ("n", "r2", "ci", "status")}
        terms = {}
        for c, r in entry["coords"].items():
            if r["status"] == "pass":
                terms.setdefault(m.COEFS[COORD_COEF[c]].term, []).append(c)
        entry["distinct_terms_passing"] = terms
        res["windows"][w] = entry
    res["pass"] = None          # judged per declared window in the driver
    return res


def declared_i1a(m, res):
    """The I1a-obs evidence of the readout the system declares: the 8-tick context probes (default) or a simulator-fit
    window. → (coords dict or None when the declared window has not been scanned, readout name)."""
    w = getattr(m, "I1A_READOUT", None)
    if w is None:
        return res["I1a"]["obs"]["coords"], "context8-probe"
    if FIT_GATE in res and w in res[FIT_GATE]["windows"]:
        return res[FIT_GATE]["windows"][w]["coords"], f"simulator-fit:{w}"
    return None, f"simulator-fit:{w}"


# ———————————————————— I2, I3 ————————————————————

def i2(system, sims):
    m = core.model(system)
    names = list(m.COORDS)
    rate = {}
    has = []
    for r in sims:
        for t0 in STARTS:
            ev = [e for e in r["events"] if t0-K <= e[0] < t0]
            has.append((r, {e[1] for e in ev}))
    kinds = sorted({k for _, ks in has for k in ks})
    for c in names:
        vals = np.array([r["coords"][c] for r, _ in has]); ok = np.isfinite(vals)
        if ok.sum() < 50:
            continue
        # quintiles by rank with ties (the exact zeros of damping / friction) broken at random, so all five bins are filled
        order = np.lexsort((np.random.Generator(np.random.PCG64(0)).random(int(ok.sum())), vals[ok]))
        bins = np.full(len(vals), -1)
        bins[np.flatnonzero(ok)[order]] = np.arange(int(ok.sum()))*5//int(ok.sum())
        row = {}
        for kind in ("wall", "collision"):
            if kind not in kinds:
                continue
            ev = np.array([kind in ks for _, ks in has])
            per = [float(np.mean(ev[ok & (bins == b)])) for b in range(5)]
            row[kind] = {"by_quintile": per, "max_minus_min_pp": 100*(max(per)-min(per))}
        rate[c] = row
    any_event = float(np.mean([bool(ks) for _, ks in has]))
    contact_spread = max((row[k]["max_minus_min_pp"] for row in rate.values() for k in row), default=0.)
    event_params = {"forced_bodies": {"ratio": "mu_s / mu_k: visible only at stick / slip transitions (censored otherwise); "
                                                "not in the coordinate table, no claim"},
                    "oscillator_net": {}}[system]
    return {"event_parameters": event_params, "context_event_share": any_event, "event_kinds": kinds,
            "contact_rate_by_quintile": rate, "max_contact_spread_pp": contact_spread,
            "pass": None,                     # no claimed event parameter in M1 / M2
            "note": "I2 gates event parameters only (spec §3.2). M1/M2 claim none (mu_s / mu_k is unclaimed), so it is reported, "
            "not judged: contacts are not aimed, walls and collisions are flagged and excluded from the law readings, and "
            "their rate falls with drag / friction for a physical reason (slower bodies reach the walls less), not through "
            "sampling (initial values are drawn independently of the coefficients)"}


def i3(system, sims):
    m = core.model(system)
    overlap = []
    for r in sims:
        x = r["pos"]; n = r["n"]
        if n < 2:
            overlap.append(0.); continue
        d = np.linalg.norm(x[:, :, None]-x[:, None], axis=-1)+np.eye(n)*1e9
        overlap.append(float(np.mean(d.min(axis=(1, 2)) < 2*m.RADIUS)))
    share = float(np.mean(overlap))
    return {"hidden_dof": list(m.HIDDEN_DOF), "overlap_frame_share": share, "line": .05, "pass": share <= .05,
            "note": "no state degree of freedom is hidden (positions drawn, velocities from two frames, colours distinct); "
                    "overlapping discs are the only identity ambiguity"}


# ———————————————————— I6 ————————————————————

I6_MIN_N = 200      # fewer finite rows for a coordinate = not enough evidence: 'pending', never 'pass' (Codex DSET1 P2)


def i6_status(I, c, n_c):
    """Per coordinate (spec §3.2): I6a and I6b (GBT and CNN) R² 95 % upper <= 0.05 and I6d R² <= 0.01 → 'pass'. Missing or
    non-finite statistics, or n_c < I6_MIN_N → 'pending'. Point R² <= 0 everywhere but an upper bound over the line →
    'boundary' (inconclusive; not a pass). Otherwise 'fail'."""
    ups = [I["I6a"]["results"][c], I["I6b"]["gbt"][c], I["I6b"]["cnn"][c]]
    d = I["I6d"]["results"][c]
    stats = [u["upper"] for u in ups]+[u["r2"] for u in ups]+[d["r2"]]
    if n_c < I6_MIN_N or not all(v is not None and np.isfinite(v) for v in stats):
        return "pending"
    if d["r2"] > .01:
        return "fail"
    bad = [u for u in ups if u["upper"] > .05]
    if not bad:
        return "pass"
    return "boundary" if all(u["r2"] <= 0. for u in bad) else "fail"

def i6(system, sims, n=None):
    """All train rows by default (n_train = 1600 gives every coordinate >= I6_MIN_N rows, incl. M2 log_m1)."""
    m = core.model(system)
    names = list(m.COORDS)
    rows = sims if n is None else sims[:n]
    f0, ctx, meta = [], [], []
    ti = time_index.TimeIndex(m.encoding)
    t0 = K
    for r in rows:
        s = m.setup(r["tid"])
        idx = [frame(m, t) for t in ti.context_raw_frames(t0)]
        img = m.draw(r["states"][idx], s)
        small = leakage.downsample(img)
        f0.append(small[idx.index(frame(m, 0))]); ctx.append(small)
        ci = np.zeros(len(core.PALETTES["main"])*m.NMAX)
        for k, c in enumerate(r["color_index"]):
            ci[k*len(core.PALETTES["main"])+c] = 1.
        meta.append(np.concatenate((ci, [r["tid"] % k for k in (2, 3, 5, 7, 16)])))
    f0, ctx, meta = np.array(f0), np.array(ctx), np.array(meta)
    Y = np.array([[r["coords"][c] for c in names] for r in rows]); G = np.array([r["tid"] for r in rows])
    a = leakage.i6a(f0, Y, G, names)
    b = leakage.i6b(f0, Y, G, names)
    c = leakage.i6c(f0, ctx, Y, G, names)
    d = leakage.i6d(meta, Y, G, names)
    out = {"I6a": a, "I6b": b, "I6c": c, "I6d": d, "n": len(rows)}
    out["n_coord"] = {k: int(np.isfinite(Y[:, j]).sum()) for j, k in enumerate(names)}
    out["status"] = {k: i6_status(out, k, out["n_coord"][k]) for k in names}
    out["pass"] = all(v == "pass" for v in out["status"].values())    # the system passes only if every coordinate passes
    out["note"] = "per-coordinate status: pass / fail / boundary (point R² <= 0, upper bound over the line) / pending (n < 200 or non-finite)"
    return out


# ———————————————————— driver ————————————————————

def certification_records(system, res):
    m = core.model(system)
    recs = []
    sim = core.Certification(system, "simulator", "simulator")
    sim.set("I0", "pass" if res["I0"]["pass"] else "fail")
    for g in ("I3", "I7"):
        sim.set(g, "pass" if res[g]["pass"] else "fail")
    sim.set("I4", "pass" if res["I4"]["pass"] else "fail", value=res["I4"]["median"])
    recs.append(sim)

    for c in m.COORDS:
        rec = core.Certification(system, c, "param")
        rec.set("I0", "pass" if res["I0"]["pass"] else "fail")
        rec.set("I3", "pass" if res["I3"]["pass"] else "fail")
        rec.set("I6", res["I6"]["status"][c], n=res["I6"]["n_coord"][c])
        rec.set("I7", "pass" if res["I7"]["pass"] else "fail")
        rec.set("I8", "pending", note="P7: encoder perception floor and physical-quantity pair test")
        ctx = res["I1a"]["obs"]["coords"][c]
        declared, readout = declared_i1a(m, res)
        if declared is None:
            rec.set("I1a-obs", "pending", readout=readout, threshold=I1A_LINE, note="declared readout not scanned yet",
                    context8_probe={"status": ctx["status"], "value": ctx["r2"], "ci": ctx["ci"]})
        elif readout == "context8-probe":
            rec.set("I1a-obs", ctx["status"], value=ctx["r2"], ci=ctx["ci"], threshold=I1A_LINE)
        else:
            d = declared[c]
            rec.set("I1a-obs", d["status"], value=d["r2"], ci=d.get("ci"), n=d["n"], threshold=I1A_LINE, readout=readout,
                    context8_probe={"status": ctx["status"], "value": ctx["r2"], "ci": ctx["ci"]})
        if c in res["I1b"]:
            e = res["I1b"][c]["ends"]
            rec.set("I1b", "pass" if e["pass"] else "fail", value=e["median"], share_below_f=e["share_below_f"],
                    threshold=I1B_MEDIAN)
        if res["I2"]["pass"] is None:      # M1, M2: event labels are reported only (spec §3.2 I2 applies to event systems)
            rec.set("I2", "not_applicable", note="reported only for M1/M2; no event-driven coefficient")
        else:
            rec.set("I2", "pass" if res["I2"]["pass"] else "fail")
        rec.set("I1a-vis", "pending", note="P7 pre-check, P9 formal")
        rec.set("I4", "pass" if res["I4"]["pass"] else "fail", value=res["I4"]["median"])
        rec.set("I5", "pending", note="violation doses d* are fixed on 1600–1799 before P7")
        recs.append(rec)
    return [r.record() for r in recs]


def md_report(system, res):
    L = [f"# {system}: DSET1 scan (provisional f = {F_PX} px; {time.strftime('%Y-%m-%d')})", ""]
    for g in GATES:
        if g in res:
            ok = res[g].get("pass")
            L.append(f"- {g}: {'n/a (reported only)' if ok is None else 'pass' if ok else 'FAIL'}")
    if "identifiable" in res:
        idf = res["identifiable"]
        note = "" if idf.get("scanned", True) else " [declared readout not scanned yet: pending]"
        L.append(f"- identifiable coordinates (I1a-obs by {idf.get('readout', 'context8-probe')} and I1b both pass){note}: {', '.join(idf['coords']) or 'none'}; "
                 f"distinct terms {sorted(idf['terms'])} -> spec §3.1 needs >= 2: {'met' if idf['pass'] else 'NOT met'}")
    if "I6" in res and "status" in res["I6"]:
        L.append("- I6 per coordinate: "+", ".join(f"{c} {st} (n={res['I6']['n_coord'][c]})" for c, st in res["I6"]["status"].items()))
    L.append("")
    if "I1a" in res:
        L.append("| coordinate | I1a-full R² | I1a-obs R² (95 % CI) | status | combo R² | extrap R² | I1b ends median / <f share | adjacent fifth |")
        L.append("|---|---|---|---|---|---|---|---|")
        for c, r in res["I1a"]["obs"]["coords"].items():
            full = res["I1a"]["full"]["coords"][c]["r2"]
            b = res.get("I1b", {}).get(c)
            bs = f"{b['ends']['median']:.1f} / {b['ends']['share_below_f']:.0%}" if b else "—"
            adj = f"{b['adjacent_fifth']['median']:.1f}" if b else "—"
            fmt = lambda x: "—" if not x or x.get("r2") is None else f"{x['r2']:.2f} (n={x['n']})"
            L.append(f"| {c} | {full:.2f} | {r['r2']:.2f} ({r['ci'][0]:.2f}–{r['ci'][1]:.2f}) | {r['status']} | "
                     f"{fmt(r.get('combo'))} | {fmt(r.get('extrap'))} | {bs} | {adj} |")
    for w, e in res.get(FIT_GATE, {}).get("windows", {}).items():
        L += ["", f"## I1a-fit, window {w} ({e.get('horizon', 32)}-tick trajectories, last ticks {e.get('starts')}; n = {e['n']} windows of {e.get('families', e['n'])} families; fit model vs reference at the truth: median {e['model_gap_px']['median']:.1e} px, "
              f"max {e['model_gap_px']['max']:.1e} px; fits costing more than the truth {e['share_cost_above_truth']:.1%}; "
              f"{e['seconds_median']:.0f} s per fit)", "",
              "| coordinate | n | R² (95 % CI) | status | median error / prior sd | by scene | combo R² | extrap R² |", "|---|---|---|---|---|---|---|---|"]
        fmt = lambda x: "—" if not x or x.get("r2") is None else f"{x['r2']:.2f} (n={x['n']}, {x['status']})"
        for c, r in e["coords"].items():
            if r["r2"] is None:
                L.append(f"| {c} | {r['n']} | — | {r['status']} | — | — | — | — |")
                continue
            sc = ", ".join(f"{k} {v['r2']:.2f} (n={v['n']})" for k, v in r["by_scene"].items())
            L.append(f"| {c} | {r['n']} | {r['r2']:.2f} ({r['ci'][0]:.2f}–{r['ci'][1]:.2f}) | {r['status']} | "
                     f"{r['median_abs_error_over_prior_sd']:.2f} | {sc} | {fmt(r.get('combo'))} | {fmt(r.get('extrap'))} |")
        if e["joint"]:
            L.append(f"\njoint worst-direction R² over {e['joint']['coords']}: {e['joint']['worst_direction_r2']:.2f} (n = {e['joint']['n']})")
    return "\n".join(L)+"\n"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=core.IMPLEMENTED)
    p.add_argument("--gates", default=",".join(GATES))
    p.add_argument("--n-train", type=int, default=800)
    p.add_argument("--n-ood", type=int, default=300)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-fit", type=int, default=300, help="I1a-fit: training trajectories fitted per window")
    p.add_argument("--n-fit-ood", type=int, default=0, help="I1a-fit: combo and extrap trajectories fitted per window (each)")
    p.add_argument("--fit-windows", default="traj", help=f"I1a-fit windows, comma separated, from {tuple(FIT_WINDOWS)}")
    p.add_argument("--horizon", type=int, default=32, choices=(32, 64), help="ticks per trajectory; 64 only with --gates I1a-fit")
    p.add_argument("--out", type=Path, default=ROOT/"results"/"physlaw_scan")
    p.add_argument("--write-cert", action="store_true")
    p.add_argument("--resume", action="store_true", help="keep the gates already in <out>/<system>_scan.json")
    p.add_argument("--cache", action="store_true", help="pickle the simulated trajectories in <out> and reuse them")
    a = p.parse_args()
    gates = a.gates.split(",")
    windows = a.fit_windows.split(",")
    if set(gates)-set(GATES)-{FIT_GATE} or set(windows)-set(FIT_WINDOWS):
        p.error(f"gates are {GATES+(FIT_GATE,)}, fit windows {tuple(FIT_WINDOWS)}")
    if a.horizon != 32:
        if gates != [FIT_GATE]:
            p.error("the other gates are defined on 32-tick trajectories: --horizon 64 goes with --gates I1a-fit alone")
        global SCAN_HORIZON
        SCAN_HORIZON = a.horizon
    a.out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    def simulated(mode, n):
        path = a.out/f"{a.system}_{mode}_{n}{'' if a.horizon == 32 else f'_h{a.horizon}'}.pkl"
        if a.cache and path.exists():
            return pickle.loads(path.read_bytes())
        runs = pmap([(a.system, mode, tid, None, None, None) for tid in range(n)], a.workers)
        if a.cache:
            path.write_bytes(pickle.dumps(runs))
        return runs
    train = simulated("train", a.n_train)
    print(f"simulated {len(train)} train trajectories in {time.time()-t:.0f}s", flush=True)
    res = {"system": a.system, "f_px": F_PX, "n_train": a.n_train, "spec": "v1.0", "version": core.CERTIFICATION_VERSION}
    old = a.out/f"{a.system}_scan.json"
    if a.resume and old.exists():
        prev = json.loads(old.read_text())
        if prev.get("n_train") == a.n_train:
            res.update({g: prev[g] for g in GATES+(FIT_GATE,) if g in prev})
    m = core.model(a.system)
    res["earliest_window"] = time_index.earliest_window_velocity_check(np.array([
        r["pos"].reshape(len(r["pos"]), -1)[:, :2] for r in train]))
    for g in gates:
        if g in res:
            continue
        t = time.time()
        if g == "I0":
            res["I0"] = i0(a.system, a.workers)
        elif g == "I7":
            res["I7"] = i7(a.system, train, a.workers)
        elif g == "I4":
            res["I4"] = i4(a.system, train)
        elif g == "I1b":
            res["I1b"] = i1b(a.system, train)
            res["I1b"]["pass"] = True
        elif g == "I1a":
            ood = {mode: simulated(mode, a.n_ood) for mode in ("combo", "extrap")}
            res["I1a"] = i1a(a.system, train, ood)
        elif g == FIT_GATE:
            ood = {mode: simulated(mode, a.n_fit_ood) for mode in ("combo", "extrap")} if a.n_fit_ood else None
            res[g] = i1a_fit(a.system, train[:a.n_fit], ood, windows, a.workers, a.out)
        elif g == "I2":
            res["I2"] = i2(a.system, train)
        elif g == "I3":
            res["I3"] = i3(a.system, train)
        elif g == "I6":
            res["I6"] = i6(a.system, train)
        print(f"{g} done in {time.time()-t:.0f}s: pass={res[g].get('pass')}", flush=True)
        (a.out/f"{a.system}_scan.json").write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False))
    if "I1b" in res:
        res["I1b"]["pass"] = all(v["pass"] for k, v in res["I1b"].items() if isinstance(v, dict))
    if "I1a" in res and "I1b" in res:
        # per coordinate the gates screen (a failing coordinate is randomised but not claimed); the system needs at least
        # two coefficients of different equation terms passing both (spec §3.1)
        # The I1a evidence is the readout the system declares (LawModel.I1A_READOUT); not scanned yet = nothing identifiable.
        declared, readout = declared_i1a(m, res)
        ok = [c for c, r in (declared or {}).items()
              if r["status"] == "pass" and isinstance(res["I1b"].get(c), dict) and res["I1b"][c]["pass"]]
        terms = sorted({m.COEFS[COORD_COEF[c]].term for c in ok})
        res["identifiable"] = {"coords": ok, "terms": terms, "pass": len(terms) >= 2, "readout": readout,
                               "scanned": declared is not None}
        res["I1a"]["pass"] = len({m.COEFS[COORD_COEF[c]].term for c, r in res["I1a"]["obs"]["coords"].items()
                                  if r["status"] == "pass"}) >= 2
    (a.out/f"{a.system}_scan.json").write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False))
    (a.out/f"{a.system}_scan.md").write_text(md_report(a.system, res), encoding="utf-8")
    if a.write_cert and all(g in res for g in GATES):
        path = ROOT/"reference"/"physlaw"/f"{a.system}_certification.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"system": a.system, "certification_version": core.CERTIFICATION_VERSION,
                                    "records": jsonable(certification_records(a.system, res))}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

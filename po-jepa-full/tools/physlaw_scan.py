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
K = time_index.K_CONTEXT              # v1.0 protocol (M1, M2). Per system: K_of(), starts_of(), core.horizon()
STARTS = time_index.SCAN_STARTS
ROLLOUT = 8                           # ticks of the matched rollouts (I1b, I4): 8 under every protocol (spec v1.2)
I1A_LINE = .6
I1B_MEDIAN = 2.2*F_PX
I4_MEDIAN = 3*F_PX
BAD_SHARE = .2
COORD_COEF = {"log_m0": "m0", "log_m1": "m1", "log_k": "k", "gamma": "gamma", "mu": "mu"}


def coord_coef(m):
    """Coordinate -> the coefficient a matched rollout switches (M3 declares its own: log_r_j -> m_j, e -> loss)."""
    return getattr(m, "COORD_COEF", COORD_COEF)


def K_of(system):
    """Registered context length of a system in transitions (spec v1.2: per entry; time_index.PROTOCOLS)."""
    return time_index.context_length(system)


def starts_of(system):
    return time_index.scan_starts(system)


def tindex(m, k=None):
    return time_index.TimeIndex(m.encoding, horizon=core.horizon(m.name), K=K_of(m.name) if k is None else k)


def clear_frames(m, k):
    """Raw frames a collision needs strictly before and after it inside a registered context of the v1.2 protocol to count
    ('qualified collision', spec v1.2 I2; the system's CLEAR_FRAMES). None for the K = 8 contexts of v1.0 and for any other
    window length: there a collision counts when it lies strictly inside."""
    if k != K_of(m.name) or k == ROLLOUT:
        return None
    return getattr(sys.modules[type(m).__module__], "CLEAR_FRAMES", None)


def usable_events(m, coord, r, t0, k=None, events=None):
    """The collisions of the context (t0 - k, t0) that carry the event coordinate `coord` (M3; spec §3.2 I2), in time order:
    non-degenerate disc-disc collisions strictly inside (v1.2 registered contexts: qualified ones, clear_frames), and for
    ln(m_j / m_0) only if the context's collisions connect disc 0 and disc j (then: those of disc j). → [] when the context
    may not be used for the coordinate."""
    k = K_of(m.name) if k is None else k
    ev = r["events"] if events is None else events
    clear = clear_frames(m, k)
    lo, hi = (t0-k, t0) if clear is None else (t0-k-2+clear, t0+1-clear)
    inside = [e for e in m.context_events(ev, r.get("scene", "")) if lo < e[0] < hi]
    if not inside or not coord.startswith("log_r"):
        return inside
    j = int(coord[-1]); seen = {0}; grew = True
    while grew:
        grew = False
        for e in inside:
            a, b = e[2]
            if (a in seen) != (b in seen):
                seen |= {a, b}; grew = True
    return [e for e in inside if j in e[2]] if j in seen else []


def context_ok(m, coord, r, t0, k=None, events=None):
    """May the context [t0 - k, t0] of trajectory r be used for this coordinate (k = the system's registered context length
    unless given)? Mass claims of M1/M2 need a non-zero action in the context (system cards). M3's coordinates are event
    parameters (spec §3.2 I2): only contexts with a non-degenerate disc-disc collision strictly inside, and for ln(m_j / m_0)
    one whose collisions connect disc 0 and disc j."""
    k = K_of(m.name) if k is None else k
    if coord in getattr(m, "EVENT_COORDS", ()):
        return bool(usable_events(m, coord, r, t0, k, events))
    if coord.startswith("log_m"):
        return bool(np.any(r["u"][t0-k:t0]))
    return True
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
    # M3 (spec v1.2) has its own protocol length; the other systems use the scan horizon (32, or 64 with --horizon for
    # the I1a-fit gate of M1 / M2)
    H = core.horizon(system) if system in time_index.PROTOCOLS else SCAN_HORIZON
    return core.expand(*core.commanded(system, tid, H), H)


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
    extra = {}
    if system == "unequal_collisions":       # DSET2: observables (positions + spin markers), visible radii, scene, spins
        extra = {"obs": m.observable_state(states, s), "static": s.geometry["radii"], "spin": states[:, 4*n+2:6*n+2],
                 "aims": s.geometry["aims"]}
    return {**extra, "scene": s.meta.get("generator_scene_id"), "mechanism": s.meta.get("identifiable_mechanism_id"),
            "tid": tid, "mode": mode, "n": n, "states": states, "pos": m.readout_target(states, s), "u": u,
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

def scene_ids_for(system, scene, n, start=0):
    """The first n ids >= start whose generator scene is `scene` (None = any)."""
    m = core.model(system)
    out, tid = [], start
    while len(out) < n:
        if scene is None or m.setup(tid).meta["generator_scene_id"] == scene:
            out.append(tid)
        tid += 1
    return out


def i0_collisions(system, workers, scene=None, n=48, first=0):
    """I0 for M3 (event-driven, no step size in the production path; spec §3.2 I0):
    ① references: closed-form collisions (analytic_collisions) and an independently written fixed-step integrator with
      bisection (collisions.UnequalCollisions._reference_tick) at 64 and 256 sub-steps;
    ② step-halving is not applicable (nothing to halve); the reference integrator's own 64 -> 256 change is reported;
    ③ per-collision momentum and angular-momentum change, the energy loss against mu (1 - e^2) v_n^2 / 2 plus the friction
      work, the budget E - E0 = W - D on every trajectory, energy conservation on the elastic frictionless subset;
    ④ events: every non-degenerate event of the reference found in production within 0.01 tick; degenerate share;
    ⑤ sampler distributions (KS + DKW): radii, impact parameter, the anchored contact time inside its window."""
    m = core.model(system)
    ids = scene_ids_for(system, scene, n, first)
    # which ids each part used (DSET2-fix1, Codex P2: with --ids certification the trajectory checks must come from that block)
    out = {"ids": {"trajectory_checks": [int(ids[0]), int(ids[-1])], "n": len(ids), "first": int(first),
                   "note": "references, budget, conservation and events use these ids; the closed-form cases and the sampler "
                           "distributions use fixed constructions (ids from 0, overridden coefficients / geometry draws only)"},
           "analytic": analytic_collisions(m)}
    prod = pmap([(system, "train", t, None, None, None) for t in ids], workers)
    ref = {k: pmap([(system, "train", t, None, None, k) for t in ids], workers) for k in (64, 256)}
    worst = max(float(np.abs(a["states"][:, :4*a["n"]]-b["states"][:, :4*b["n"]]).max()) for a, b in zip(prod, ref[256]))
    spin = max(float(np.abs(a["spin"]-b["spin"]).max()) for a, b in zip(prod, ref[256]))
    self_change = max(float(np.abs(a["pos"]-b["pos"]).max()) for a, b in zip(ref[64], ref[256]))
    out["reference_integrator"] = {"max_state_difference_px": worst, "max_spin_difference": spin, "line": certify.ANALYTIC_TOL,
                                   "pass": worst <= certify.ANALYTIC_TOL and spin <= certify.ANALYTIC_TOL, "n": len(ids),
                                   "note": "production (closed-form event times) against the fixed-step reference with "
                                           "bisection at 256 sub-steps: positions, velocities [px, px/tick], angles, spins"}
    out["halving"] = {"pass": True, "not_applicable": True, "max_position_change_px": self_change,
                      "line": certify.HALVING_POSITION_PX,
                      "note": "the production integrator has no step size; the number is the reference integrator's own "
                              "64 -> 256 sub-step change"}
    ev = [certify.match_events(a["events"], b["events"]) for a, b in zip(prod, ref[256])]
    nd, det = sum(e["nondegenerate"] for e in ev), sum(e["detected"] for e in ev)
    werr = max((e["worst_time_error"] for e in ev), default=0.)
    extra = sum(len(a["events"])-len(b["events"]) for a, b in zip(prod, ref[256]))
    out["events"] = {"nondegenerate": nd, "detected": det, "rate": det/nd if nd else 1., "worst_time_error": werr,
                     "count_difference": extra, "degenerate_share": float(np.mean([e["degenerate_share"] for e in ev])),
                     "pass": det == nd and werr <= certify.EVENT_TIME_TOL and extra == 0,
                     "kinds": sorted({e[1] for r in prod for e in r["events"]})}
    # ③ per-collision conservation and the budget, from the production path with event detail
    dp, dL, dE, bud, elastic = [], [], [], [], []
    for tid in ids:
        st = m.setup(tid)
        u = actions(system, tid)
        rec = {"detail": True}
        states = m.trajectory(st, u, record=rec)
        sc = m.energy_scale(states[0], st)
        pscale = math.sqrt(2*sc*m.masses(st).sum()); lscale = pscale*128.
        E = m.energy(states, st); nb = m.n_of(st)
        bud.append(float(np.abs(E-E[0]-(states[:, 4*nb]-states[:, 4*nb+1])).max()/sc))
        for t, kind, bodies, pre, post, mass in rec.get("event_states", []):
            if kind != "collision":
                continue
            P0, P1 = m.momentum(pre[None], st)[0], m.momentum(post[None], st)[0]
            L0, L1 = m.angular_momentum(pre[None], st)[0], m.angular_momentum(post[None], st)[0]
            dp.append(float(np.abs(P1-P0).max()/pscale)); dL.append(abs(float(L1-L0))/lscale)
            dE.append(abs(float(m.energy(post[None], st)[0]-m.energy(pre[None], st)[0]+(post[4*nb+1]-pre[4*nb+1])))/sc)
        # elastic frictionless twin, no action: energy constant through walls and collisions
        se = m.setup(tid, params={"loss": 0., "mu_t": 0.})
        Ee = m.energy(m.trajectory(se, np.zeros((core.horizon(system), 2))), se)
        elastic.append(float(np.abs(Ee-Ee[0]).max()/m.energy_scale(m.initial(se), se)))
    out["budget"] = {"max_residual": max(bud), "line": certify.BUDGET_CLOSURE, "pass": max(bud) <= certify.BUDGET_CLOSURE}
    out["conservation"] = {"collisions": len(dp), "momentum_change_max": max(dp, default=0.),
                           "angular_momentum_change_max": max(dL, default=0.), "energy_bookkeeping_max": max(dE, default=0.),
                           "energy_drift_max": max(elastic), "line": certify.CONSERVATION_DRIFT, "n": len(ids),
                           "pass": max(dp+dL+dE+elastic, default=0.) <= certify.CONSERVATION_DRIFT,
                           "note": "per collision: |dP| / sqrt(2 E_scale M), |dL| / (that * 128 px) with L = orbital + spin; "
                                   "|dE + dD| / E_scale; energy drift on the elastic frictionless twin with u = 0"}
    out["distributions"] = collision_distributions(m, workers=workers)
    out["pass"] = all(v.get("pass", True) for v in out.values() if isinstance(v, dict))
    return out


def analytic_collisions(m):
    """Closed-form references (derived independently of the code path, docs/segments/DSET2.md §4):
    (1) head-on two-disc collision, no tilt: v_i' = v_cm + e m_j (v_j - v_i) / (m_i + m_j), positions at every frame;
    (2) oblique collision with friction, sliding and sticking: normal impulse J_n = (1 + e) mu v_n, tangential impulse
        J_t = min(mu_t J_n, mu |s| / 3) against the slip s (discs: k_t = 3 / mu), spins change by -J_t r_i / I_i;
    (3) one disc under the piecewise-constant tilt away from the walls: x += v + a / 2, v += a per tick;
    (4) one disc on a level table with wall reflections: the straight path unfolded by mirror images."""
    from po_jepa.physlaw import collisions as col
    res = {}
    errs = []
    for k, (m0, m1, e) in enumerate(((1., 1., 1.), (.25, 4., 1.), (4., .25, .6), (1.3, .7, .2), (2., 3., 0.))):
        st = m.setup(scene_ids_for(m.name, f"{m.name}/two_disc", 1, k)[0], params={"m0": m0, "m1": m1, "loss": 1.-e})
        geo = dict(st.geometry); R = geo["radii"].sum()
        v0, v1 = 3.+k, -2.5
        geo.update(x0=np.array([[60., 128.], [60.+R+5.5*(v0-v1), 128.]]), v0=np.array([[v0, 0.], [v1, 0.]]))
        st = core.Setup(st.system, st.trajectory_id, st.params, st.meta, geo, st.appearance)
        x = m.readout_target(m.trajectory(st, np.zeros((32, 2))), st)
        tc = 5.5; t = np.arange(0., 12.)                       # frames 0..11 = ticks -1..10 (no wall before tick 10)
        vcm = (m0*v0+m1*v1)/(m0+m1)
        w0, w1 = vcm+e*m1*(v1-v0)/(m0+m1), vcm+e*m0*(v0-v1)/(m0+m1)
        r0 = np.where(t <= tc, 60.+v0*t, 60.+v0*tc+w0*(t-tc)); r1 = np.where(t <= tc, geo["x0"][1, 0]+v1*t, geo["x0"][1, 0]+v1*tc+w1*(t-tc))
        errs.append(max(np.abs(x[:12, 0, 0]-r0).max(), np.abs(x[:12, 1, 0]-r1).max()))
    res["head_on"] = {"max_error_px": float(max(errs)), "n": len(errs), "line": certify.ANALYTIC_TOL,
                      "pass": max(errs) <= certify.ANALYTIC_TOL}
    errs = []
    for k, (m0, m1, e, mut, b, w0, w1) in enumerate(((1., 2., .8, .1, .7, .2, -.1), (.5, 3., .5, .25, .3, -.3, .3),
                                                    (2., .4, 1., .05, .85, 0., .25), (1., 1., .6, .25, .1, .3, .3))):
        st = m.setup(scene_ids_for(m.name, f"{m.name}/spin_friction", 1, k)[0], params={"m0": m0, "m1": m1, "loss": 1.-e, "mu_t": mut})
        geo = dict(st.geometry); r = geo["radii"]; R = r.sum()
        va, vb = np.array([4., 0.]), np.array([-3., 0.])
        dy = b*R; dx = math.sqrt(R*R-dy*dy)                  # at contact x1 - x0 = (dx, dy)
        tc = 4.25
        xa = np.array([80., 120.]); xb = xa+va*tc+np.array([dx, dy])-vb*tc
        geo.update(x0=np.stack((xa, xb)), v0=np.stack((va, vb)), theta0=np.zeros(2), omega0=np.array([w0, w1]))
        st = core.Setup(st.system, st.trajectory_id, st.params, st.meta, geo, st.appearance)
        y = m.trajectory(st, np.zeros((32, 2)))[6]            # tick 5 > tc
        nn = np.array([dx, dy])/R; tt = np.array([-nn[1], nn[0]])
        mu = m0*m1/(m0+m1); vn = float((va-vb)@nn)
        Jn = (1.+e)*mu*vn
        slip = float((va-vb)@tt)+w0*r[0]+w1*r[1]
        Jt = math.copysign(min(mut*Jn, mu*abs(slip)/3.), slip)
        wa = va-(Jn*nn+Jt*tt)/m0; wb = vb+(Jn*nn+Jt*tt)/m1
        oa = w0-Jt*r[0]/(.5*m0*r[0]**2); ob = w1-Jt*r[1]/(.5*m1*r[1]**2)
        x, v, _, _, th, om = m.unpack(y, 2)
        ref_x = np.stack((xa+va*tc+wa*(6.-tc), xb+vb*tc+wb*(6.-tc)))
        errs.append(max(np.abs(x-ref_x).max(), np.abs(v-np.stack((wa, wb))).max(), np.abs(om-np.array([oa, ob])).max(),
                        np.abs(th-np.array([w0*tc+oa*(6.-tc), w1*tc+ob*(6.-tc)])).max()))
    res["oblique_friction"] = {"max_error": float(max(errs)), "n": len(errs), "line": certify.ANALYTIC_TOL,
                               "pass": max(errs) <= certify.ANALYTIC_TOL}
    flight, bounce = [], []
    for tid in range(24):
        st = m.setup(tid)
        geo = dict(st.geometry); rad = geo["radii"]
        geo.update(n=1, radii=rad[:1], theta0=np.zeros(1), omega0=np.zeros(1),
                   x0=np.array([[100.+2*tid, 150.-2*tid]]), v0=np.array([[.6-.05*tid, -.4+.03*tid]]))
        one = core.Setup(st.system, st.trajectory_id, st.params, st.meta, geo, core.appearance(m.name, tid, 1))
        # (3) flight under the trajectory's piecewise-constant tilt, kept away from the walls: x += v + a / 2, v += a per tick
        u = actions(m.name, tid)[:32]           # 32 ticks whatever the system's horizon (longer flights reach a wall)
        rec = {}
        x = m.readout_target(m.trajectory(one, u, record=rec), one)[:, 0]
        if not rec.get("events"):
            p_, v_ = geo["x0"][0].copy(), geo["v0"][0].copy(); ref = [p_.copy()]
            for t in range(-1, 32):
                a_ = m.G0*(u[t] if t >= 0 else np.zeros(2))
                p_ = p_+v_+.5*a_; v_ = v_+a_
                ref.append(p_.copy())
            flight.append(float(np.abs(x-np.array(ref)).max()))
        # (4) wall reflections on a level table: the straight path unfolded by mirror images (period 2 (256 - 2 r))
        geo2 = {**geo, "v0": np.array([[9.-.5*tid, -6.+.4*tid]])}
        two = core.Setup(st.system, st.trajectory_id, st.params, st.meta, geo2, one.appearance)
        x = m.readout_target(m.trajectory(two, np.zeros((32, 2))), two)[:, 0]
        tt = np.arange(0., 34.)[:, None]
        L = 256.-2*rad[0]
        z = np.mod(geo2["x0"][0]+geo2["v0"][0]*tt-rad[0], 2*L)
        bounce.append(float(np.abs(x-(np.where(z > L, 2*L-z, z)+rad[0])).max()))
    res["tilt_flight"] = {"max_error_px": max(flight), "n": len(flight), "line": certify.ANALYTIC_TOL,
                          "pass": len(flight) >= 12 and max(flight) <= certify.ANALYTIC_TOL}
    res["wall_reflections"] = {"max_error_px": max(bounce), "n": len(bounce), "line": certify.ANALYTIC_TOL,
                               "pass": max(bounce) <= certify.ANALYTIC_TOL}
    res["pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict))
    return res


def _geometry_sample(job):
    name, lo_id, hi_id = job
    from po_jepa.physlaw import collisions as col
    m = core.model(name)
    rows = []
    for t in range(lo_id, hi_id):
        g = m.geometry(t, None)
        lo, hi = col.anchor_window(t, g["scene"])          # wall_return and three_disc have their own window
        rows.append((g["radii"][0], g["aims"][0]["b_over_R"]/g["aims"][0]["b_max"], (g["aims"][0]["t_c"]-lo)/(hi-lo),
                     g["attempts"]))
    return rows


_DISTRIBUTIONS = {}


def collision_distributions(m, n=100_000, workers=4):
    """Samplers vs their declared laws (KS + DKW, n = 1e5 geometry draws of ids 0 .. n - 1): radius of disc 0 ~ U[10, 14];
    impact parameter b / R ~ U[0, b_max] (0.9; 0.3 in wall_return), tested as b / b_max; the anchored contact time ~ U inside
    its window (as a fraction of the window). The three are drawn once per id and never redrawn by the rejection of the
    aiming, so the accepted layouts must show them undistorted; the number of layouts drawn per id is reported.
    Computed once per process and system (the by-scene I0 blocks repeat the same system-level numbers)."""
    from po_jepa.physlaw import collisions as col
    if (m.name, n) not in _DISTRIBUTIONS:
        step = 500
        jobs = [(m.name, a, min(a+step, n)) for a in range(0, n, step)]
        if workers <= 1:
            parts = [_geometry_sample(j) for j in jobs]
        else:
            with get_context("fork").Pool(workers) as pool:
                parts = pool.map(_geometry_sample, jobs)
        rad, b, frac, attempts = (np.array(x) for x in zip(*[row for part in parts for row in part]))
        res = {"radius_uniform": certify.distribution_equivalence(rad, lambda x: np.clip((x-col.RADII[0])/(col.RADII[1]-col.RADII[0]), 0., 1.)),
               "impact_parameter_uniform": certify.distribution_equivalence(b, lambda x: np.clip(x, 0., 1.)),
               "contact_time_uniform_in_window": certify.distribution_equivalence(frac, lambda x: np.clip(x, 0., 1.)),
               "layouts_drawn_per_id": {"mean": float(attempts.mean()), "p99": float(np.percentile(attempts, 99)),
                                        "max": int(attempts.max()), "share_first_try": float(np.mean(attempts == 1))}}
        res["pass"] = all(v["pass"] for v in res.values() if "pass" in v)
        _DISTRIBUTIONS[(m.name, n)] = res
    return _DISTRIBUTIONS[(m.name, n)]


def i0(system, workers, n_conv=24, first=0):
    m = core.model(system)
    if getattr(m, "EVENT_COORDS", ()):
        return i0_collisions(system, workers, first=first)
    out = {"ids": {"trajectory_checks": [int(first), int(first+n_conv-1)], "n": n_conv, "first": int(first)}}
    # (a) analytic references
    out["analytic"] = analytic_checks(system)
    # (b) step-halving convergence (production SUBSTEPS vs 2x, 4x)
    n0 = mechanics.SUBSTEPS
    ids = list(range(first, first+n_conv))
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
    out["conservation"] = conservation_check(system, workers, first=first)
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


def conservation_check(system, workers, n=24, first=0):
    """Conservative subset (undamped, frictionless, no action): energy drift / E_scale; momentum and angular momentum drift on
    wall- and contact-free trajectories (M1: momentum and angular momentum; M2: energy only, walls reflect)."""
    m = core.model(system)
    override = {"gamma": 0.}
    if system == "forced_bodies":
        override.update({"mu": 0.})
    drifts, mom, ang = [], [], []
    for tid in range(first, first+n):
        s = m.setup(tid, params=override)
        rec = {}
        st = m.trajectory(s, np.zeros((core.horizon(system), 2)), record=rec)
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
    if system == "unequal_collisions":
        # fastest corner: the lightest disc 0 against the heaviest others, elastic, frictionless
        return {"m0": .25, **{f"m{i}": 4. for i in range(1, 5)}, "loss": 0., "mu_t": 0.}
    if system == "oscillator_net":
        return {**{f"m{i}": .5 for i in range(5)}, "k": m.COEFS["k"].hi, "gamma": 0.}
    return {**{f"m{i}": .5 for i in range(4)}, "gamma": 0., "mu": 0.,
            "mode": "push0"}


def i7(system, sims, workers):
    disp = np.concatenate([np.linalg.norm(np.diff(r["pos"], axis=0), axis=-1).max(-1) for r in sims])
    corner = pmap([(system, "train", r["tid"], None, corner_params(system), None) for r in sims[:200]], workers)
    if system == "forced_bodies":
        corner = [r for r in corner if r["n"] == 1]
    if not corner:
        return {"pass": None, "note": "no trajectory of this scene in the corner run"}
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
    if system == "unequal_collisions":
        coll = [[e[0] for e in r["events"] if e[1] == "collision" and not e[3]] for r in sims]
        gaps = [b-a for c in coll for a, b in zip(c[:-1], c[1:])]
        first = [c[0] for c in coll if c]
        return {"collisions_per_trajectory_mean": float(np.mean([len(c) for c in coll])),
                "share_with_2plus_collisions": float(np.mean([len(c) >= 2 for c in coll])),
                "first_collision_tick_p05_p95": [float(np.percentile(first, 5)), float(np.percentile(first, 95))] if first else None,
                "collision_interval_median": float(np.median(gaps)) if gaps else None,
                "note": "event-driven: the characteristic time is the collision schedule (anchored to the registered windows)"}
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
        for t0 in starts_of(system):
            u2 = r["u"].copy(); u2[t0:t0+T] = donor[t0:t0+T]
            a = r["pos"][frame(m, t0):frame(m, t0)+T+1]
            b = rollout(system, s, r["states"][frame(m, t0)], u2, t0, T)
            gaps.append(end_gap(a, b))
    return {"T": T, **summary(gaps, I4_MEDIAN), "note": "donor = actions of id + 5 (the datasets.donor_id spacing); "
            "RMS over bodies of the position difference at t0 + T (spec §4.6, scripts/derived_scales.py)"}


# ———————————————————— I1b ————————————————————

def rollout_start(m, coord, r, t0, events=None):
    """Start tick of the 8-tick matched rollout of I1b for the context ending at t0, or None if the context may not be used
    for the coordinate (context_ok). K = 8 (v1.0): the context itself, t0 - 8. Longer contexts (spec v1.2: the matched rollout
    stays 8 ticks): an event coordinate uses 8 ticks that contain its first usable collision of the context, at time t_e,
    placed like a collision aimed at a prediction window (collisions.geometry: start + 1 <= t_e < start + 6, so the rollout
    shows the collision and at least three frames after it): start = floor(t_e) - 1 - id mod 5, i.e. the collision 1 to 6
    ticks after the start, evenly over the ids, the same placement the K = 8 contexts of v1.0 had (anchor window of 243b572:
    1 to 6 ticks after t0 - 8). The start is then moved into [t0 - K - 1, t0 - 8] (the context's raw frames; I1b is a
    statement about the dynamics, so the first raw frame may start the rollout). Any other coordinate uses the last 8 ticks
    of the context. The gap by collision position is reported next to the gate (i1b: by_event_offset)."""
    k = K_of(m.name)
    if not context_ok(m, coord, r, t0, k, events):
        return None
    if k == ROLLOUT:
        return t0-k
    if coord in getattr(m, "EVENT_COORDS", ()):
        t_e = usable_events(m, coord, r, t0, k, events)[0][0]
        return int(min(max(math.floor(t_e)-1-r["tid"] % 5, t0-k-1), t0-ROLLOUT))
    return t0-ROLLOUT


I1B_PER_EVENT = 400     # trajectories per coordinate for event systems with a long context (P1's 16 give ~50 windows: +-1 px)


def i1b(system, sims, per=16):
    m = core.model(system)
    out = {}
    for coord, coef in coord_coef(m).items():
        if coord not in m.COORDS:
            continue
        c = m.COEFS[coef]
        event_long = coord in getattr(m, "EVENT_COORDS", ()) and K_of(system) != ROLLOUT
        pool = [r for r in sims if np.isfinite(r["coords"][coord])][:max(per, I1B_PER_EVENT) if event_long else per]
        if not pool:
            continue
        res = {}
        for label, (qa, qb) in (("ends", (0., 1.)), ("adjacent_fifth", (.4, .6))):
            A, B = c.value(qa), c.value(qb)
            gaps, offsets = [], []
            for r in pool:
                for va, vb in ((A, B), (B, A)):
                    sa = m.setup(r["tid"], params={coef: va}); sb = m.setup(r["tid"], params={coef: vb})
                    rec = {}
                    st = m.trajectory(sa, r["u"], record=rec)
                    seen = set()
                    for t0 in starts_of(system):
                        s0 = rollout_start(m, coord, r, t0, rec.get("events", []))
                        if s0 is None or s0 in seen:
                            continue              # mass (M1/M2): non-zero action; event parameters (M3): a collision
                        seen.add(s0)              # (two starts of one id can share the event window: counted once)
                        f0 = frame(m, s0)
                        a = m.readout_target(st[f0:f0+ROLLOUT+1], sa)
                        b = rollout(system, sb, st[f0], r["u"], s0, ROLLOUT)
                        gaps.append(gap(a, b))
                        if event_long:      # ticks from the rollout start to the collision (in A's world)
                            t_e = usable_events(m, coord, r, t0, events=rec.get("events", []))[0][0]
                            offsets.append(int(math.floor(t_e-s0)))
            if not gaps:
                res[label] = {"median": None, "share_below_f": None, "n": 0, "pass": False}
                continue
            res[label] = summary(gaps, I1B_MEDIAN) if label == "ends" else {
                "median": float(np.median(gaps)), "share_below_f": float(np.mean(np.asarray(gaps) < F_PX))}
            res[label]["values"] = [A, B]
            if event_long and label == "ends":
                g, o = np.asarray(gaps), np.asarray(offsets)
                res["by_event_offset"] = {str(k): {"n": int((o == k).sum()), "median": float(np.median(g[o == k])),
                                                   "share_below_f": float(np.mean(g[o == k] < F_PX))}
                                          for k in sorted(set(offsets))}
        res["pass"] = res["ends"]["pass"]
        out[coord] = res
    return out


def param_use(system, sims, per=60, T=8):
    """'Identified, then used' (event systems; reported, not a gate): on registered windows whose context may be used for the
    coordinate (context_ok: it shows a collision), how much do the T frames *after* t0 depend on the coordinate? Same id, the
    coefficient at one end of its training range (A) or the other (B): A's trajectory up to t0, then A's and B's continuation
    from A's true state at t0 with A's actions; RMS position gap over bodies and the T frames (the I1b measure, moved from
    the context to the prediction). 0 means the prediction after such a context does not involve the coordinate at all."""
    m = core.model(system)
    out = {}
    for coord, coef in coord_coef(m).items():
        if coord not in m.COORDS:
            continue
        c = m.COEFS[coef]
        pool = [r for r in sims if np.isfinite(r["coords"][coord])][:per]
        gaps = []
        A, B = c.value(0.), c.value(1.)
        for r in pool:
            for va, vb in ((A, B), (B, A)):
                sa = m.setup(r["tid"], params={coef: va}); sb = m.setup(r["tid"], params={coef: vb})
                rec = {}
                st = m.trajectory(sa, r["u"], record=rec)
                for t0 in time_index.registered_starts(r["tid"], system):
                    if not context_ok(m, coord, r, t0, events=rec.get("events", [])):
                        continue
                    f0 = frame(m, t0)
                    gaps.append(gap(m.readout_target(st[f0:f0+T+1], sa), rollout(system, sb, st[f0], r["u"], t0, T)))
        if not gaps:
            continue
        g = np.asarray(gaps); dep = g > 1e-9
        out[coord] = {"n": int(len(g)), "share_depending": float(dep.mean()), "median": float(np.median(g)),
                      "median_where_depending": float(np.median(g[dep])) if dep.any() else None,
                      "share_at_least_line": float(np.mean(g >= I1B_MEDIAN)), "line": I1B_MEDIAN, "values": [A, B], "T": T}
    return out


# ———————————————————— I1a ————————————————————

def _pad(x, nmax):
    """x [F, n, 2] → [F, nmax, 2] zero-padded."""
    out = np.zeros((x.shape[0], nmax, 2)); out[:, :x.shape[1]] = x
    return out


def window_features(m, r, t0, level, k=None, rng=None):
    """M1/M2: positions (+ velocities at the full level), actions, body-count one-hot (unchanged from P1). M3 (DSET2): the
    observable slots are disc positions plus, in spin_friction, the marker ends; the visible radii and a scene one-hot are
    static inputs; the full level adds orientation (cos, sin) and spin."""
    ti = tindex(m, k)
    n = r["n"]; nmax = m.NMAX
    acts = r["u"][list(ti.context_actions(t0))].ravel()
    if "obs" in r:
        scenes = list(m.SCENES)
        static = np.concatenate((_pad(np.asarray(r["static"])[None, :, None].repeat(2, -1), nmax)[0, :, 0],
                                 np.eye(len(scenes))[scenes.index(r["scene"].split("/")[1])]))
    else:
        static = np.eye(nmax)[n-1]
    if level == "full":
        idx = [frame(m, t) for t in ti.context_feature_steps(t0)]
        st = r["states"][idx]
        x = st[:, :2*n].reshape(len(idx), n, 2); v = st[:, 2*n:4*n].reshape(len(idx), n, 2)
        x = x-x[0].mean(0)
        parts = [_pad(x, nmax).ravel(), _pad(v, nmax).ravel()]
        if "spin" in r:
            sp = r["spin"][idx]; th, om = sp[:, :n], sp[:, n:]
            parts += [_pad(np.stack((np.cos(th), np.sin(th)), -1), nmax).ravel(),
                      _pad(np.stack((om, np.zeros_like(om)), -1), nmax)[..., 0].ravel()]
        return np.concatenate(parts+[acts, static])
    frames = ti.context_raw_frames(t0)
    ti.assert_context_frames(t0, frames)
    obs = r["obs"] if "obs" in r else r["pos"]
    slots = 2*nmax if "obs" in r else nmax
    x = obs[[frame(m, t) for t in frames]]+rng.normal(0., F_PX, (len(frames),)+obs.shape[1:])
    x = x-x[0, :n].mean(0)
    d1 = np.diff(x, axis=0); d2 = np.diff(d1, axis=0)
    return np.concatenate((_pad(x, slots).ravel(), _pad(d1, slots).ravel(), _pad(d2, slots).ravel(), acts, static))


# —— M3 (DSET2): the collision-equation reading of an event context ——
# Jerry 12-16 11:50 UTC: a system may declare its own reading of the same K = 8 context as long as it is written down before any
# model result (docs/segments/DSET2.md §3). M3's coefficients act only in the instant of a collision, so the reading first
# reduces the observable context to what the collision equations use: per disc, the tilt-removed positions are fitted by two
# straight segments with one break (least squares over the break position on a 1/8-tick grid) -> velocity before / after, the
# velocity change and the break time; per pair (0, j): the line of centres at the break, the normal and tangential components
# of both velocity changes, the approach and separation speeds; in spin_friction also the marker angles' rate before / after.
# The same gradient-boosted trees / MLP of spec §3.2 then regress the coordinate on these features (by-family 5-fold).
# Inputs are only observable quantities with f-level noise, the actions given to the model, the visible radii and the scene.
FIT_GRID = np.arange(1., ROLLOUT+.01, .125)


def _fit_break(y):
    """y [F, d]: positions at frame times 0..F-1 with the known tilt displacement removed. → (sse_line, sse, t*, p*, v_pre, v_post)."""
    t = np.arange(len(y), dtype=np.float64)
    A0 = np.stack((np.ones_like(t), t), 1)
    c0 = np.linalg.lstsq(A0, y, rcond=None)[0]
    sse0 = float(((A0@c0-y)**2).sum())
    best = None
    for ts in FIT_GRID:
        A = np.stack((np.ones_like(t), np.minimum(t-ts, 0.), np.maximum(t-ts, 0.)), 1)
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        sse = float(((A@c-y)**2).sum())
        if best is None or sse < best[0]:
            best = (sse, ts, c)
    return sse0, best[0], best[1], best[2][0], best[2][1], best[2][2]


def collision_features(m, r, t0, noise, rng):
    """Features of the 8-tick window ending at t0 for M3 (see the block comment above): the K = 8 context of the v1.0
    protocol, or the 8 ticks around the first collision inside a longer registered context (build). noise = observation
    noise in px (F_PX at the observable level, 0 at the full level)."""
    ti = tindex(m, ROLLOUT)
    n = r["n"]; nmax = m.NMAX
    frames = ti.context_raw_frames(t0)
    ti.assert_context_frames(t0, frames)
    obs = r["obs"][[frame(m, t) for t in frames]]
    if noise > 0.:
        obs = obs+rng.normal(0., noise, obs.shape)
    # known tilt displacement over the K + 1 intervals; the action of the first interval (tick t0 - K - 1) is not part of the
    # context (spec §3.8) and is taken as zero
    a = m.G0*np.concatenate((np.zeros((1, 2)), r["u"][list(ti.context_actions(t0))]))
    v = np.concatenate((np.zeros((1, 2)), np.cumsum(a, 0)))
    tilt = np.concatenate((np.zeros((1, 2)), np.cumsum(v[:-1]+.5*a, 0)))
    fits = [_fit_break(obs[:, i]-tilt) for i in range(n)]
    rad = np.asarray(r["static"])
    F = []
    for i in range(nmax):
        if i < n:
            sse0, sse, ts, p, v0, v1 = fits[i]
            dv = v1-v0
            F += [ts, sse0-sse, *v0, *v1, *dv, float(np.hypot(*dv)), rad[i]]
        else:
            F += [0.]*10
    for j in range(1, nmax):
        if j < n:
            (_, _, ti_, pi, vi0, vi1), (_, _, tj_, pj, vj0, vj1) = fits[0], fits[j]
            dvi, dvj = vi1-vi0, vj1-vj0
            d = pj-pi; nn = d/max(float(np.hypot(*d)), 1e-9); tt = np.array([-nn[1], nn[0]])
            ai, aj = abs(float(dvi@nn)), abs(float(dvj@nn))
            vn, vn2 = float((vi0-vj0)@nn), float((vi1-vj1)@nn)
            F += [math.log((ai+.05)/(aj+.05)), math.log((float(np.hypot(*dvi))+.05)/(float(np.hypot(*dvj))+.05)), ai, aj, vn, vn2,
                  -vn2/(abs(vn)+.3), float(np.hypot(*d))-rad[0]-rad[j], abs(ti_-tj_), float(dvi@tt), float(dvj@tt),
                  float((vi0-vj0)@tt), abs(float(dvi@tt))/(ai+.3), abs(float(dvj@tt))/(aj+.3)]
        else:
            F += [0.]*14
    if r["scene"].endswith("/spin_friction"):
        tips = obs[:, n:2*n]-obs[:, :n]
        ang = np.unwrap(np.arctan2(tips[..., 1], tips[..., 0]), axis=0)
        t = np.arange(len(obs), dtype=np.float64); ts = .5*(fits[0][2]+fits[1][2])
        A = np.stack((np.ones_like(t), np.minimum(t-ts, 0.), np.maximum(t-ts, 0.)), 1)
        c = np.linalg.lstsq(A, ang, rcond=None)[0]
        dom = c[2]-c[1]
        F += [*c[1], *c[2], *dom, rad[0]*dom[0], rad[1]*dom[1]]
    else:
        F += [0.]*8
    scenes = list(m.SCENES)
    return np.concatenate((F, np.eye(len(scenes))[scenes.index(r["scene"].split("/")[1])]))


def build(m, sims, level, k=None, windows=2, seed=0, reading="raw"):
    """→ X, Y, G (family), C [rows, coords] (context admissible for the coordinate, context_ok), names. The two windows of a
    trajectory are its registered starts when k is the system's registered context length (time_index.registered_starts).
    reading: "raw" (P1: positions and their differences) or "collision_fit" (M3, collision_features). With a registered
    context longer than 8 ticks the collision-fit reading looks at the 8 ticks around the context's first collision
    (rollout_start with the coordinate e: any collision), a sub-window of the context; a coordinate is then admissible only
    if that sub-window alone is admissible for it (ln(m_2 / m_0) needs disc 2's collision inside those 8 ticks)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    X, Y, G, C = [], [], [], []
    names = list(m.COORDS)
    kreg = K_of(m.name)
    k = kreg if k is None else k
    starts = [t for t in starts_of(m.name) if t >= k]
    for r in sims:
        for w in range(windows):
            t0 = starts[(r["tid"]+2*w) % len(starts)]
            if reading == "collision_fit":
                if k != kreg:
                    raise ValueError("the collision-fit reading is defined for the registered context")
                if kreg == ROLLOUT:
                    end, ok = t0, [context_ok(m, c, r, t0, k) for c in names]
                else:
                    s0 = rollout_start(m, "e", r, t0)
                    end = t0 if s0 is None else s0+ROLLOUT
                    ok = [s0 is not None and context_ok(m, c, r, end, ROLLOUT) for c in names]
                X.append(collision_features(m, r, end, F_PX if level == "obs" else 0., rng))
            else:
                X.append(window_features(m, r, t0, level, k, rng))
                ok = [context_ok(m, c, r, t0, k) for c in names]
            Y.append([r["coords"][c] for c in names]); G.append(r["tid"])
            C.append(ok)
    return np.array(X), np.array(Y, dtype=np.float64), np.array(G), np.array(C, dtype=bool), names


def row_scenes(sims, windows=2):
    return np.array([r["scene"] for r in sims for _ in range(windows)])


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


def i1a_level(m, train, ood, level, reading="raw"):
    X, Y, G, C, names = build(m, train, level, reading=reading)
    scene_of = row_scenes(train)
    out = {}
    models = _models()
    best_models = {}
    for j, cname in enumerate(names):
        mask = np.isfinite(Y[:, j]) & C[:, j]
        if mask.sum() < 50:
            out[cname] = {"model": None, "r2": None, "ci": None, "n": int(mask.sum()),
                          "status": "not_applicable" if not np.isfinite(Y[:, j]).any() else "pending", "_pred": np.full(len(Y), np.nan)}
            continue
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
        # per scene (spec §16.3 eligibility 6): the pooled out-of-fold predictions, judged on each scene's rows
        by = {}
        for sc in sorted(set(scene_of[mask])):
            ms = mask & (scene_of == sc)
            if ms.sum() < 50 or np.var(Y[ms, j]) == 0.:
                by[sc] = {"n": int(ms.sum()), "r2": None, "status": "pending"}
                continue
            r2s = certify.r2(Y[ms, j], best["pred"][ms])
            cis = certify.bootstrap_ci(certify.r2, G[ms], Y[ms, j], best["pred"][ms], n_boot=300)
            by[sc] = {"n": int(ms.sum()), "r2": r2s, "ci": cis, "status": certify.judge(r2s, cis, I1A_LINE)}
        out[cname]["by_scene"] = by
    # joint worst-direction R² over the coordinates with predictions, on rows where all of them are finite (standardised by
    # the train prior covariance)
    live = [c for c in names if out[c]["r2"] is not None]
    cols = [names.index(c) for c in live]
    finite = np.isfinite(Y[:, cols]).all(1) & np.all([np.isfinite(out[c]["_pred"]) for c in live], axis=0) if live else \
        np.zeros(len(Y), bool)
    joint = None
    if finite.sum() > 50 and len(live) > 1:
        P = np.cov(Y[finite][:, cols].T); Eps = np.cov((np.stack([out[c]["_pred"] for c in live], 1)[finite]-Y[finite][:, cols]).T)
        lam = float(np.max(np.real(np.linalg.eigvals(np.linalg.solve(P, Eps)))))
        joint = {"coords": live, "worst_direction_r2": 1.-lam, "n": int(finite.sum())}
    for c in names:
        out[c].pop("_pred")
    # combo / extrap: fit on all train rows, predict the held-out regions
    if ood:
        for mode, rows in ood.items():
            Xo, Yo, Go, Co, _ = build(m, rows, level, seed=1, reading=reading)
            so = row_scenes(rows)
            for j, cname in enumerate(names):
                if cname not in best_models:
                    continue
                coef = coord_coef(m)[cname]
                # M1/M2 record the coefficient in combo / extrap meta, M3 the coordinate (its combo moves log_r1 through m1)
                keys = (coef, cname)
                sel = np.array([any(k in (r["meta"].get("combo") or ()) for k in keys) if mode == "combo"
                                else r["meta"].get("extrap") in keys for r in rows for _ in range(2)])
                maskt = best_models[cname][1]
                mo = sel & np.isfinite(Yo[:, j]) & Co[:, j]
                if mo.sum() < 10:
                    out[cname][mode] = {"n": int(mo.sum()), "r2": None}
                    continue
                model = models[best_models[cname][0]]().fit(X[maskt], Y[maskt, j])
                pred = model.predict(Xo[mo])
                ci = certify.bootstrap_ci(certify.r2, Go[mo], Yo[mo, j], pred, n_boot=300)
                r2v = certify.r2(Yo[mo, j], pred)
                out[cname][mode] = {"n": int(mo.sum()), "r2": r2v, "ci": ci, "status": certify.judge(r2v, ci, I1A_LINE)}
                by = {}
                for sc in sorted(set(so[mo])):
                    ms = so[mo] == sc
                    if ms.sum() >= 30 and np.var(Yo[mo, j][ms]) > 0.:
                        cs = certify.bootstrap_ci(certify.r2, Go[mo][ms], Yo[mo, j][ms], pred[ms], n_boot=300)
                        rs = certify.r2(Yo[mo, j][ms], pred[ms])
                        by[sc] = {"n": int(ms.sum()), "r2": rs, "ci": cs, "status": certify.judge(rs, cs, I1A_LINE)}
                    else:
                        by[sc] = {"n": int(ms.sum()), "r2": None, "status": "pending"}
                out[cname][mode]["by_scene"] = by
    return out, joint


def crb_sd(J, noise, n_nuisance, rcond=1e-7):
    """Cramér–Rao standard deviations of the parameters in the last columns of the Jacobian J [observations, unknowns]
    (the first n_nuisance columns are nuisance unknowns, profiled out), observation noise sd `noise`. A parameter whose
    direction carries no information (a zero column, e.g. mu_t in a sticking contact, or a direction in the null space of J
    once the nuisances are free) gets inf: it is not identifiable from this window. (DSET2-fix1, Codex P1: the diagonal of
    pinv(J'J) is 0 for such a direction, which read as 'known exactly'.) Columns are scaled to unit norm before the SVD, so
    the null-space test does not depend on units."""
    J = np.asarray(J, dtype=np.float64)
    norms = np.linalg.norm(J, axis=0)
    out = np.full(J.shape[1], np.inf)
    live = np.flatnonzero(norms > 0.)
    if len(live):
        _, sv, Vt = np.linalg.svd(J[:, live]/norms[live], full_matrices=False)
        small = sv <= rcond*sv[0]
        inv2 = np.where(small, 0., 1./np.where(small, 1., sv)**2)
        var = (Vt**2*inv2[:, None]).sum(0)*noise**2/norms[live]**2
        in_null = (Vt[small]**2).sum(0) > 1e-8 if small.any() else np.zeros(len(live), bool)
        out[live] = np.where(in_null, np.inf, np.sqrt(var))
    return out[n_nuisance:]


def shrink_r2(sd, prior, N=1):
    """R² of an efficient estimator shrunk to the prior, 1 - E[s² / (s² + p²)] with s² = sd² / N; an unidentifiable
    window (sd = inf) contributes 0."""
    sd = np.asarray(sd, dtype=np.float64)
    fin = np.isfinite(sd)
    loss = np.ones_like(sd)
    loss[fin] = (sd[fin]**2/N)/(sd[fin]**2/N+prior**2)
    return float(1.-loss.mean())


def event_start(m, r, k=None):
    """Event systems: the registered start whose context holds a usable collision, the later one first (two_disc, three_disc,
    spin_friction anchor the contact in the later start's context, wall_return in the earlier one's). → the later start if
    neither context holds one."""
    starts = sorted(time_index.registered_starts(r["tid"], m.name), reverse=True)
    for t0 in starts:
        if any(np.isfinite(r["coords"][c]) and context_ok(m, c, r, t0, k) for c in m.EVENT_COORDS):
            return t0
    return starts[0]


def fisher(system, sims, n=20, h=1e-4):
    """Local Fisher information of the observable context (positions of the K + 2 raw frames, noise f) w.r.t. the coordinates:
    condition number and Cramér–Rao bounds relative to the training prior standard deviation."""
    m = core.model(system)
    names = list(m.COORDS)
    conds, crb = [], {c: [] for c in names}
    prior_sd = {c: np.nanstd([r["coords"][c] for r in sims]) for c in names}
    ti = tindex(m)
    event_system = bool(getattr(m, "EVENT_COORDS", ()))
    for r in sims[:n]:
        live = [c for c in names if np.isfinite(r["coords"][c])]
        # event systems (M3): the registered window whose context holds the anchored collision
        t0 = event_start(m, r) if event_system else starts_of(system)[r["tid"] % len(starts_of(system))]
        if event_system:
            live = [c for c in live if context_ok(m, c, r, t0)]
        if not live:
            continue
        frames = [frame(m, t) for t in ti.context_raw_frames(t0)]

        def obs(coord, delta):
            coef = coord_coef(m)[coord]; val = r["params"][coef]
            new = math.exp(math.log(val)+delta) if coord.startswith("log_") else max(val+delta, 0.)
            s = m.setup(r["tid"], params={coef: new})
            st = m.trajectory(s, r["u"])
            return m.observable_state(st, s)[frames].ravel(), new
        J = []
        for c in live:
            (p, vp), (q, vq) = obs(c, h), obs(c, -h)
            step = (math.log(vp)-math.log(vq)) if c.startswith("log_") else (vp-vq)
            J.append((p-q)/step)
        J = np.array(J).T
        I = J.T@J/F_PX**2
        conds.append(float(np.linalg.cond(I)))
        if event_system:                # a coordinate without information in this window (zero column) counts as inf
            for c, v in zip(live, crb_sd(J, F_PX, 0)):
                crb[c].append(float(v/prior_sd[c]))
            continue
        try:
            inv = np.linalg.inv(I)
            for k, c in enumerate(live):
                crb[c].append(float(math.sqrt(max(inv[k, k], 0.))/prior_sd[c]))
        except np.linalg.LinAlgError:
            pass
    return {"condition_number_median": float(np.median(conds)), "condition_number_max": float(np.max(conds)),
            "crb_over_prior_sd_median": {c: float(np.median(v)) if v else None for c, v in crb.items()}, "n": n}


def fisher_events(system, sims, n=400, h=1e-5, readings=None, min_n=30):
    """M3 (DSET2): Cramér–Rao bound of each coordinate from one event context, with the full state at the first raw frame
    as an unknown nuisance (positions, velocities, and in spin_friction angles and spins) and, when the first raw frame is not
    the t = -1 frame, the action of the first interval (it is not given to the model, spec §3.8: 2 more nuisances);
    observation noise f per coordinate of the observable state. Unlike fisher() it does not assume the window's initial
    state is known. Reported per scene: the median bound, and the R² an efficient estimator shrunk to the prior would reach,
    1 - E[s² / (s² + p²)] (p = prior sd): an upper reference for I1a-obs, and the design check I1a-CR of spec v1.2 when the
    reading is the registered context. `readings` = (context transitions, noise px). Default with the v1.0 protocol
    (K = 8): K = 8 at f on the registered start that holds the collision (event_start), and K = 16, f = 1 px as alternatives
    (reported, not used by any gate). Default with a longer registered context (v1.2): that context at f, on both registered
    starts of every id. Pooling N contexts of one world divides the bound by sqrt(N) (independent collisions add information)."""
    m = core.model(system)
    kreg = K_of(system)
    if readings is None:
        readings = ((8, F_PX), (16, F_PX), (8, 1.)) if kreg == 8 else ((kreg, F_PX),)
    out = {}
    for kk, noise in readings:
        ti = tindex(m, kk)
        acc = {}
        skipped = 0
        for r in sims[:n]:
            reg = time_index.registered_starts(r["tid"], system)
            if kreg != 8:
                t0s = list(reg)
            else:
                t0s = [event_start(m, r) if kk == kreg else max(max(reg), 20)]
            for t0 in t0s:
                if t0 < kk:
                    continue
                s0 = m.setup(r["tid"])
                nb = r["n"]; scene = r["scene"]
                coords = [c for c in m.COORDS if np.isfinite(r["coords"][c]) and context_ok(m, c, r, t0, kk)]
                if not coords:
                    continue
                frames = ti.context_raw_frames(t0)
                y0 = r["states"][frame(m, frames[0])]

                def obs(y, params, du=None):
                    st = core.Setup(s0.system, s0.trajectory_id, params, s0.meta, s0.geometry, s0.appearance)
                    q, seq = y, [y]
                    for t in range(frames[0], t0):
                        u = r["u"][t] if t >= 0 else np.zeros(2)
                        q = m.tick(q, u+du if du is not None and t == frames[0] else u, st, tick_index=t)
                        seq.append(q)
                    return m.observable_state(np.stack(seq), st).ravel()
                idx = list(range(4*nb))+(list(range(4*nb+2, 6*nb+2)) if scene.endswith("/spin_friction") else [])
                cols = []
                try:
                    for k in idx:
                        yp, ym = y0.copy(), y0.copy(); yp[k] += h; ym[k] -= h
                        cols.append((obs(yp, s0.params)-obs(ym, s0.params))/(2*h))
                    if frames[0] >= 0:          # the first interval's action is unknown to the reader (t = -1: zero by protocol)
                        for k in range(2):
                            du = np.zeros(2); du[k] = h
                            cols.append((obs(y0, s0.params, du)-obs(y0, s0.params, -du))/(2*h))
                except RuntimeError:        # a disc within h of a wall at the window start: the perturbed state is invalid
                    skipped += 1
                    continue
                n_nuisance = len(cols)
                for c in coords:
                    coef = coord_coef(m)[c]; val = s0.params[coef]
                    if c.startswith("log_"):
                        a, b, step = val*math.exp(h), val*math.exp(-h), 2*h
                    elif c == "e":                                   # e = 1 - loss: d/de = -d/dloss; one-sided at loss = 0
                        a, b = (val-h, val+h) if val >= h else (val, val+2*h)
                        step = 2*h
                    else:
                        a, b = (val+h, val-h) if val >= h else (val+2*h, val)
                        step = 2*h
                    cols.append((obs(y0, {**s0.params, coef: a})-obs(y0, {**s0.params, coef: b}))/step)
                sd = crb_sd(np.array(cols).T, noise, n_nuisance)
                for c, v in zip(coords, sd):
                    acc.setdefault(scene, {}).setdefault(c, []).append((float(v), r["coords"][c]))
                    acc.setdefault("all", {}).setdefault(c, []).append((float(v), r["coords"][c]))
        table = {}
        for scene, row in acc.items():
            table[scene] = {}
            for c, pairs in row.items():
                sd = np.array([a for a, _ in pairs]); prior = float(np.std([b for _, b in pairs]))
                if len(sd) < min_n or prior == 0.:
                    continue
                table[scene][c] = {"n": int(len(sd)), "prior_sd": prior, "crb_median": float(np.median(sd)),
                                   "unidentifiable_share": float(np.mean(~np.isfinite(sd))),
                                   "best_case_r2": shrink_r2(sd, prior),
                                   "best_case_r2_pooled": {str(N): shrink_r2(sd, prior, N) for N in (2, 4)}}
        out[f"K={kk},f={noise}"] = table
        out.setdefault("skipped_invalid_perturbation", {})[f"K={kk},f={noise}"] = skipped
    return out


def i1a(system, train, ood):
    """Contexts per coordinate follow context_ok: mass claims of M1/M2 only with a non-zero action (system cards; with u = 0
    nothing in the window depends on m); M3's event parameters only with a disc-disc collision in the context."""
    m = core.model(system)
    out = {}
    event_system = bool(getattr(m, "EVENT_COORDS", ()))
    # the declared reading gates (M3: collision_fit, docs/segments/DSET2.md §3); the generic raw-window regressors of P1 are
    # reported beside it for event systems
    reading = "collision_fit" if event_system else "raw"
    out["reading"] = reading
    for level in ("full", "obs"):
        res, joint = i1a_level(m, train, ood if level == "obs" else None, level, reading)
        out[level] = {"coords": res, "joint": joint}
    long_context = K_of(system) != ROLLOUT
    if long_context:
        out["reading_note"] = ("interim reading: collision_fit on the 8 ticks around the first collision of the registered "
                               f"context (K = {K_of(system)}); the declared reading of spec v1.2, the simulator fit over the "
                               "whole registered context (physlaw.fit_readout), is not in this scan; the generic raw-window "
                               "regressors and the K = 4 / 16 variants are not run for long contexts")
    if event_system and not long_context:
        res, joint = i1a_level(m, train, None, "obs", "raw")
        out["obs_raw_window"] = {"coords": res, "joint": joint,
                                 "note": "reported only: the generic regressors on raw positions and differences"}
    # K = 4 and 16 at the observable level (train only)
    out["obs_by_K"] = {}
    for k in (() if long_context else (4, 16)):
        X, Y, G, C, names = build(m, train, "obs", k=k)
        row = {}
        for j, c in enumerate(names):
            mask = np.isfinite(Y[:, j]) & C[:, j]
            if mask.sum() < 50:
                row[c] = None
                continue
            pred = leakage.oof(_fit_predict(_models()["gbt"]), X[mask], Y[mask, j], G[mask])
            row[c] = certify.r2(Y[mask, j], pred)
        out["obs_by_K"][k] = row
    out["fisher_obs"] = fisher(system, train)
    if event_system:
        out["fisher_with_unknown_state"] = fe = fisher_events(system, train)
        if long_context:
            # spec v1.2 design check I1a-CR: best-case R² of the registered context (window state, the first action and all
            # coefficients unknown). >= 0.8: generate; 0.6 - 0.8: measure the reading first; < 0.6: redesign or do not claim.
            tier = lambda v: "generate" if v >= .8 else "measure first" if v >= .6 else "below 0.6"
            key = f"K={K_of(system)},f={F_PX}"
            out["I1a_CR"] = {"reading": key, "lines": [.6, .8], "by_scene": {
                scene: {c: {"best_case_r2": v["best_case_r2"], "n": v["n"], "unidentifiable_share": v["unidentifiable_share"],
                            "tier": tier(v["best_case_r2"])} for c, v in row.items()} for scene, row in fe[key].items()}}
    terms = {}
    for c, r in out["obs"]["coords"].items():
        if r["status"] == "pass":
            terms.setdefault(m.COEFS[coord_coef(m)[c]].term, []).append(c)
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
        reading = res["I1a"].get("reading", "raw")
        return res["I1a"]["obs"]["coords"], "context8-probe" if reading == "raw" else reading
    if FIT_GATE in res and w in res[FIT_GATE]["windows"]:
        return res[FIT_GATE]["windows"][w]["coords"], f"simulator-fit:{w}"
    return None, f"simulator-fit:{w}"


# ———————————————————— I2, I3 ————————————————————

def i2_events(system, sims):
    """M3 (DSET2): event parameters exist (mass ratios, e, mu_t). Spec §3.2 I2: share of registered contexts containing an
    event (line 70 %), and the event rate by coefficient quintile (max spread <= 10 pp). Reported on the registered windows
    (the two starts of every id, time_index.registered_starts) and on all five starts.
    v1.0 protocol (K = 8): a context contains the event when a context collision lies strictly inside it.
    v1.2 protocol (longer context): the gate counts *qualified* collisions, at least CLEAR_FRAMES raw frames strictly before
    and after inside the context (collisions.anchor_window); the plain share is reported beside it. Prediction windows are
    the T = 8 ticks after the start (any non-degenerate disc-disc collision); `double` = context event and prediction event
    in the same window, the only windows on which reading the context can change an M3 prediction (no line; reported by
    coefficient quintile as well, where a dependence is physics: whether the pair meets again depends on mass ratio and e).
    pass = share line and spread line. Every reading of an event parameter is computed on the event-conditioned subset."""
    m = core.model(system)
    names = [c for c in m.COORDS]
    kreg = K_of(system)
    clear = clear_frames(m, kreg)
    out = {}

    def revealed(r, t0, T):
        """Do the collisions of the prediction window (t0, t0 + T) only involve discs whose mass ratio the context has shown
        (a qualified context collision connected to disc 0: the rule of context_ok for ln(m_j / m_0))? None: no collision."""
        hits = [e for e in r["events"] if e[1] == "collision" and not e[3] and t0 < e[0] < t0+T]
        if not hits:
            return None
        return all(j == 0 or bool(usable_events(m, f"log_r{j}", r, t0, kreg)) for e in hits for j in e[2])

    def quintile_rates(rows, tie, flags):
        table = {}
        for c in names:
            vals = np.array([r["coords"][c] for r, *_ in rows]); ok = np.isfinite(vals)
            if ok.sum() < 100:
                continue
            order = np.lexsort((tie[ok], vals[ok]))
            bins = np.full(len(vals), -1)
            bins[np.flatnonzero(ok)[order]] = np.arange(int(ok.sum()))*5//int(ok.sum())
            per = [float(np.mean(flags[ok & (bins == b)])) for b in range(5)]
            table[c] = {"rate_by_quintile": per, "max_minus_min_pp": 100*(max(per)-min(per))}
        return table
    for label, pick in (("registered", lambda tid: time_index.registered_starts(tid, system)),
                        ("all_starts", lambda tid: starts_of(system))):
        rows, world, double = [], [], {}
        for k, r in enumerate(sims):
            for t0 in pick(r["tid"]):
                times = [e[0] for e in m.context_events(r["events"], r["scene"])]
                plain = any(t0-kreg < t < t0 for t in times)
                ctx = plain if clear is None else any(t0-kreg-2+clear < t < t0+1-clear for t in times)
                later = [e[0] for e in r["events"] if e[1] == "collision" and not e[3]]
                pred = any(t0 < t < t0+ROLLOUT for t in later)
                pred16 = any(t0 < t < t0+16 for t in later) if t0+16 <= core.horizon(system) else None
                rows.append((r, ctx, pred, plain, pred16)); world.append(k)
                for T in (ROLLOUT, 16):
                    if t0+T <= core.horizon(system):
                        which = "earlier" if t0 == min(time_index.registered_starts(r["tid"], system)) else "later"
                        cell = double.setdefault(f"T={T}", {}).setdefault(which if label == "registered" else "any", [0, 0, 0])
                        rv = revealed(r, t0, T) if ctx else None
                        cell[0] += 1; cell[1] += rv is True; cell[2] += rv is False
        # ties in a coefficient (30 % of the worlds have e = 1 exactly, 35 % mu_t = 0) are broken per trajectory, so the windows
        # of one trajectory stay in one fifth; a per-window tie-break splits them at random and adds sampling noise of several
        # points to a rate that is 0.5 by construction (seen in the first four-scene scan: 13 pp in two scenes, opposite signs)
        tie = np.random.Generator(np.random.PCG64(0)).random(len(sims))[np.array(world)]
        ev = np.array([c for _, c, *_ in rows]); pr = np.array([p for _, _, p, *_ in rows])
        spread = {c: {"context_rate_by_quintile": v["rate_by_quintile"], "max_minus_min_pp": v["max_minus_min_pp"]}
                  for c, v in quintile_rates(rows, tie, ev).items()}
        t16 = [(c, p16) for _, c, _, _, p16 in rows if p16 is not None]
        out[label] = {"context_event_share": float(ev.mean()), "prediction_event_share": float(pr.mean()),
                      "window_with_event_share": float(np.mean(ev | pr)),
                      "context_and_prediction_event_share": float(np.mean(ev & pr)),
                      "context_plain_share": float(np.mean([p for _, _, _, p, _ in rows])),
                      "context_and_prediction_T16_share": float(np.mean([c and p for c, p in t16])) if t16 else None,
                      "n_windows_T16": len(t16),
                      "double_rate_by_quintile": quintile_rates(rows, tie, ev & pr),
                      # double-event windows split by 'revealed' (every disc of the prediction-window collisions has shown
                      # its mass ratio in the context) / 'unrevealed' (some disc has not: reading the context cannot give
                      # its mass ratio); by horizon T and by which registered start of the id the window is
                      "double_windows": {T: {w: {"n_windows": c[0], "revealed_share": c[1]/c[0], "unrevealed_share": c[2]/c[0]}
                                             for w, c in cells.items()} for T, cells in double.items()},
                      "rate_by_quintile": spread, "max_spread_pp": max((v["max_minus_min_pp"] for v in spread.values()), default=0.)}
    reg = out["registered"]
    out["context_rule"] = "strictly inside" if clear is None else f"at least {clear} raw frames before and after, inside the context"
    out["share_line"] = .7
    out["share_met"] = reg["context_event_share"] >= .7
    out["spread_line_pp"] = 10.
    out["spread_ok"] = reg["max_spread_pp"] <= 10.
    out["pass"] = out["share_met"] and out["spread_ok"]          # the gate as written needs both parts
    out["scope"] = "event-conditioned subset" if not out["share_met"] else "all windows"
    out["event_parameters"] = {c: m.COORDS[c] for c in m.EVENT_COORDS}
    return out


def i2(system, sims):
    m = core.model(system)
    if getattr(m, "EVENT_COORDS", ()):
        return i2_events(system, sims)
    names = list(m.COORDS)
    rate = {}
    has = []
    for r in sims:
        for t0 in starts_of(system):
            ev = [e for e in r["events"] if t0-K_of(system) <= e[0] < t0]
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
        if "static" in r:      # M3: per-disc radii; hard discs touch but never overlap (1e-6 px = contact round-off)
            rr = np.asarray(r["static"])
            overlap.append(float(np.mean(((d-(rr[:, None]+rr[None, :])) < -1e-6).any(axis=(1, 2)))))
        else:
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
    rows = sims if n is None else sims[:n]
    # coordinates that exist in these rows (M3: mu_t only in spin_friction, ln(m_j / m_0) only with n > j)
    names = [c for c in m.COORDS if any(np.isfinite(r["coords"][c]) for r in rows)]
    f0, ctx, meta = [], [], []
    ti = tindex(m)
    t0 = K_of(system)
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

SCENE_GATES = ("I1b", "I2", "I3", "I4", "I6", "I7")      # recomputed on each scene's rows; I0 and I1a carry their own by-scene


def by_scene(system, train, res, workers, gates, first=0):
    """Per-scene results (spec §16.3 eligibility 6; zero-defect checklist: every scene is judged on its own). I1a comes from
    the pooled fit's by_scene blocks; the other gates are recomputed on the scene's trajectories; I0 is rerun on ids of the
    scene for event systems (the P1 systems' I0 is system-level)."""
    m = core.model(system)
    event_system = bool(getattr(m, "EVENT_COORDS", ()))
    out = {}
    for scene in sorted({r["scene"] for r in train}):
        rows = [r for r in train if r["scene"] == scene]
        blk = {"n_trajectories": len(rows),
               "identifiable_mechanism_ids": sorted({r["mechanism"] for r in rows})}
        for g in gates:
            if g == "I0" and event_system:
                blk["I0"] = i0_collisions(system, workers, scene, first=first)
            elif g == "I1b":
                blk["I1b"] = i1b(system, rows)
                blk["I1b"]["pass"] = all(v["pass"] for v in blk["I1b"].values() if isinstance(v, dict))
            elif g == "I2":
                blk["I2"] = i2(system, rows)
            elif g == "I3":
                blk["I3"] = i3(system, rows)
            elif g == "I4":
                blk["I4"] = i4(system, rows)
            elif g == "I6":
                blk["I6"] = i6(system, rows)
            elif g == "I7":
                blk["I7"] = i7(system, rows, workers)
        if event_system:
            blk["param_use"] = param_use(system, rows)
        if "I1a" in res:
            blk["I1a-obs"] = {c: v["by_scene"][scene] for c, v in res["I1a"]["obs"]["coords"].items()
                              if scene in v.get("by_scene", {})}
            for mode in ("combo", "extrap"):
                blk[f"I1a-obs-{mode}"] = {c: v[mode]["by_scene"][scene] for c, v in res["I1a"]["obs"]["coords"].items()
                                           if isinstance(v.get(mode), dict) and scene in v[mode].get("by_scene", {})}
        if "I1a-obs" in blk and "I1b" in blk:
            ok = [c for c, v in blk["I1a-obs"].items() if v["status"] == "pass" and isinstance(blk["I1b"].get(c), dict)
                  and blk["I1b"][c]["pass"]]
            terms = sorted({m.COEFS[coord_coef(m)[c]].term for c in ok})
            blk["identifiable"] = {"coords": ok, "terms": terms, "pass": len(terms) >= 2}
        out[scene] = blk
    return out


def scene_records(system, res):
    """One simulator record and one record per active coordinate for every scene, tagged with generator_scene_id."""
    m = core.model(system)
    recs = []
    for scene, blk in res.get("by_scene", {}).items():
        def status(g):
            if g not in blk:
                return "pending"
            ok = blk[g].get("pass")
            return "not_applicable" if ok is None else "pass" if ok else "fail"
        i0s = status("I0") if "I0" in blk else ("pass" if res["I0"]["pass"] else "fail")
        sim = core.Certification(system, "simulator", "simulator", scene=scene)
        sim.set("I0", i0s)
        for g in ("I3", "I7"):
            sim.set(g, status(g))
        sim.set("I4", status("I4"), value=blk.get("I4", {}).get("median"))
        recs.append(sim)
        for c, v in blk.get("I1a-obs", {}).items():
            rec = core.Certification(system, c, "param", scene=scene)
            rec.set("I0", i0s)
            rec.set("I3", status("I3"))
            i6s = blk.get("I6", {}).get("status", {})
            rec.set("I6", i6s.get(c, "pending"), n=blk.get("I6", {}).get("n_coord", {}).get(c))
            rec.set("I7", status("I7"))
            rec.set("I8", "pending", note="P7: encoder perception floor and physical-quantity pair test")
            rec.set("I1a-obs", v["status"], value=v.get("r2"), ci=v.get("ci"), n=v["n"], threshold=I1A_LINE,
                    reading=res["I1a"].get("reading", "raw"))
            b = blk.get("I1b", {}).get(c)
            if isinstance(b, dict):
                rec.set("I1b", "pass" if b["pass"] else "fail", value=b["ends"]["median"],
                        share_below_f=b["ends"]["share_below_f"], threshold=I1B_MEDIAN)
            i2r = blk.get("I2", {})
            if i2r.get("pass") is None:
                rec.set("I2", "not_applicable", note="no event-driven coefficient")
            else:
                # spec §3.2 I2 has two parts: >= 70 % of the 8-tick contexts contain the event, and the event rate does not
                # move by more than 10 pp across any coefficient's quintiles. Both must hold for "pass". A share below the line
                # is a fail of the gate as written; the spec's remedy is to report and certify on two populations (all windows
                # and the event-conditioned subset), which the scope field records.
                share_ok = bool(i2r.get("share_met")); spread_ok = bool(i2r.get("pass"))
                rec.set("I2", "pass" if share_ok and spread_ok else "fail",
                        context_event_share=i2r["registered"]["context_event_share"], share_threshold=i2r["share_line"],
                        max_rate_spread_pp=i2r["registered"]["max_spread_pp"], spread_threshold_pp=i2r["spread_line_pp"],
                        scope=i2r.get("scope"))
            rec.set("I1a-vis", "pending", note="P7 pre-check, P9 formal")
            rec.set("I4", status("I4"), value=blk.get("I4", {}).get("median"))
            rec.set("I5", "pending", note="violation doses d* are fixed on 1600–1799 before P7")
            recs.append(rec)
    return [r.record() for r in recs]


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
        rec.set("I6", res["I6"]["status"].get(c, "not_applicable"), n=res["I6"]["n_coord"].get(c, 0))
        rec.set("I7", "pass" if res["I7"]["pass"] else "fail")
        rec.set("I8", "pending", note="P7: encoder perception floor and physical-quantity pair test")
        ctx = res["I1a"]["obs"]["coords"][c]
        declared, readout = declared_i1a(m, res)
        if declared is None:
            rec.set("I1a-obs", "pending", readout=readout, threshold=I1A_LINE, note="declared readout not scanned yet",
                    context8_probe={"status": ctx["status"], "value": ctx["r2"], "ci": ctx["ci"]})
        elif getattr(m, "I1A_READOUT", None) is None:     # the context probes (M3: the interim collision_fit reading)
            rec.set("I1a-obs", ctx["status"], value=ctx["r2"], ci=ctx["ci"], threshold=I1A_LINE)
        else:
            d = declared[c]
            rec.set("I1a-obs", d["status"], value=d["r2"], ci=d.get("ci"), n=d["n"], threshold=I1A_LINE, readout=readout,
                    context8_probe={"status": ctx["status"], "value": ctx["r2"], "ci": ctx["ci"]})
        if isinstance(res["I1b"].get(c), dict):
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
    return [r.record() for r in recs]+scene_records(system, res)


def md_scene_report(system, res):
    """Per-scene table (spec §16.3 eligibility 6): one block per generator_scene_id."""
    L = []
    for scene, blk in res.get("by_scene", {}).items():
        gates = " · ".join(f"{g} {'n/a' if blk[g].get('pass') is None else 'pass' if blk[g]['pass'] else 'FAIL'}"
                           for g in ("I0",)+SCENE_GATES if g in blk)
        L += ["", f"## scene {scene} ({blk['n_trajectories']} trajectories; mechanism ids {', '.join(blk['identifiable_mechanism_ids'])})",
              "", f"- {gates}"]
        if "identifiable" in blk:
            idf = blk["identifiable"]
            L.append(f"- identifiable coordinates (I1a-obs and I1b both pass): {', '.join(idf['coords']) or 'none'}; "
                     f"distinct terms {idf['terms']} -> spec §3.1 needs >= 2: {'met' if idf['pass'] else 'NOT met'}")
        if "I2" in blk and "registered" in blk["I2"]:
            i2r = blk["I2"]
            L.append(f"- I2: registered contexts with a collision {i2r['registered']['context_event_share']:.0%} (line 70 %: "
                     f"{'met' if i2r['share_met'] else 'NOT met'}), registered prediction windows with a collision "
                     f"{i2r['registered']['prediction_event_share']:.0%}; all five starts: contexts "
                     f"{i2r['all_starts']['context_event_share']:.0%}, predictions {i2r['all_starts']['prediction_event_share']:.0%}; "
                     f"rate spread across coefficient quintiles {i2r['registered']['max_spread_pp']:.1f} pp (line 10)")
        if blk.get("param_use"):
            L.append("- identified, then used (prediction after a context with a collision; coefficient switched between the "
                     "ends of its range): " + "; ".join(
                         f"{c}: depends in {v['share_depending']:.0%} of {v['n']} windows, gap >= {v['line']:.2f} px in "
                         f"{v['share_at_least_line']:.0%}" + (f", median where it depends {v['median_where_depending']:.1f} px"
                                                               if v["median_where_depending"] is not None else "")
                         for c, v in blk["param_use"].items()))
            if "registered" in blk.get("I2", {}):
                L.append(f"- registered windows with a collision in the context and another in the prediction: "
                         f"{blk['I2']['registered']['context_and_prediction_event_share']:.0%}")
        if "I4" in blk:
            L.append(f"- I4 (T = {blk['I4']['T']}): median {blk['I4']['median']:.1f} px, < f in {blk['I4']['share_below_f']:.0%}")
        if "I7" in blk and "p95_displacement" in blk["I7"]:
            L.append(f"- I7: per-tick displacement p95 {blk['I7']['p95_displacement']:.1f} px, worst corner > 16 px in "
                     f"{blk['I7']['corner_share_above_16']:.1%} of ticks")
        if "I1a-obs" in blk:
            L += ["", "| coordinate | I1a-obs R² (95 % CI), n | status | combo | extrap | I1b ends median / <f | I6 |", "|---|---|---|---|---|---|---|"]
            fmt = lambda x: "—" if not x or x.get("r2") is None else f"{x['r2']:.2f} ({x['ci'][0]:.2f}–{x['ci'][1]:.2f}), n={x['n']}"
            for c, v in blk["I1a-obs"].items():
                b = blk.get("I1b", {}).get(c)
                bs = f"{b['ends']['median']:.1f} / {b['ends']['share_below_f']:.0%} {'pass' if b['pass'] else 'FAIL'}" \
                    if isinstance(b, dict) and b["ends"].get("median") is not None else "—"
                L.append(f"| {c} | {fmt(v)} | {v['status']} | {fmt(blk.get('I1a-obs-combo', {}).get(c))} | "
                         f"{fmt(blk.get('I1a-obs-extrap', {}).get(c))} | {bs} | {blk.get('I6', {}).get('status', {}).get(c, '—')} |")
    fe = res.get("I1a", {}).get("fisher_with_unknown_state")
    fe = {k: v for k, v in fe.items() if k.startswith("K=")} if fe else fe
    if fe:
        L += ["", "## information bound per event context (Cramér–Rao, window state unknown): best-case R²", "",
              "| scene | coordinate | " + " | ".join(fe) + " | first column pooled over 2 / 4 contexts of one world |", "|---|---|" + "---|"*(len(fe)+1)]
        first = next(iter(fe))
        for scene, row in fe[first].items():
            for c, v in row.items():
                cells = [f"{fe[k].get(scene, {}).get(c, {}).get('best_case_r2', float('nan')):.2f}" for k in fe]
                L.append(f"| {scene} | {c} | " + " | ".join(cells) + f" | {v['best_case_r2_pooled']["2"]:.2f} / {v['best_case_r2_pooled']["4"]:.2f} |")
    return "\n".join(L)+"\n" if L else ""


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
            b = b if isinstance(b, dict) and b["ends"].get("median") is not None else None
            bs = f"{b['ends']['median']:.1f} / {b['ends']['share_below_f']:.0%}" if b else "—"
            adj = f"{b['adjacent_fifth']['median']:.1f}" if b else "—"
            fmt = lambda x: "—" if not x or x.get("r2") is None else f"{x['r2']:.2f} (n={x['n']})"
            if r["r2"] is None:
                continue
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
    L += md_long_context(res)
    return "\n".join(L)+"\n"+md_scene_report(system, res)


def md_long_context(res):
    """Extra blocks of a system with its own protocol (spec v1.2: K > 8): the protocol, the note on the I1a reading, the
    I1a-CR design check and the double windows split by revealed / unrevealed. → [] for the other systems."""
    if "protocol" not in res or res["protocol"].get("K", 8) == 8:
        return []
    pr = res["protocol"]
    L = ["", f"Protocol (spec {res.get('spec', '')}): {pr['horizon']} ticks, registered context K = {pr['K']}, scan starts {pr['starts']}, "
             f"matched rollouts of {pr['matched_rollout_ticks']} ticks; {res['n_train']} training ids."]
    a = res.get("I1a", {})
    if a.get("reading_note"):
        L += ["", f"I1a-obs above is an {a['reading_note']}."]
    if "I1a_CR" in a:
        cr = a["I1a_CR"]
        L += ["", f"I1a-CR design check ({cr['reading']}; best-case R² of the Cramér–Rao bound with unknown initial state; "
                  f">= {cr['lines'][1]} generate, {cr['lines'][0]}–{cr['lines'][1]} measure first, below: redesign):", "",
              "| scene | coordinate | best-case R² | unidentifiable share | n | tier |", "|---|---|---|---|---|---|"]
        for scene, rows in cr["by_scene"].items():
            for c, r in rows.items():
                L.append(f"| {scene.split('/')[-1]} | {c} | {r['best_case_r2']:.2f} | {r['unidentifiable_share']:.0%} | {r['n']} | {r['tier']} |")
    dw = res.get("I2", {}).get("registered", {}).get("double_windows")
    if dw:
        L += ["", "Registered windows with a qualified collision in the context and a collision in the prediction, by whether the "
                  "coefficients of the predicted collision were already revealed by a collision of the context:", "",
              "| T | window | n | revealed | unrevealed |", "|---|---|---|---|---|"]
        for T, rows in dw.items():
            for w, r in rows.items():
                L.append(f"| {T[2:]} | {w} | {r['n_windows']} | {r['revealed_share']:.1%} | {r['unrevealed_share']:.1%} |")
    return L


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
    p.add_argument("--by-scene", action="store_true",
                   help="also judge every generator_scene_id on its own (spec §16.3 eligibility 6) and write per-scene records")
    p.add_argument("--ids", choices=("train", "certification"), default="train",
                   help="train: ids 0..n-1 (screening, P1). certification: the reserved block 2000.. (core.CERTIFICATION_IDS), "
                        "never part of a dataset; the count used per scene is fixed before P7")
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
    first = 0 if a.ids == "train" else core.CERTIFICATION_IDS.start
    if a.ids == "certification":
        core.assert_certification_ids(range(first, first+max(a.n_train, a.n_ood)))

    def simulated(mode, n):
        path = a.out/f"{a.system}_{mode}_{a.ids}_{n}{'' if a.horizon == 32 else f'_h{a.horizon}'}.pkl"
        if a.cache and path.exists():
            return pickle.loads(path.read_bytes())
        runs = pmap([(a.system, mode, tid, None, None, None) for tid in range(first, first+n)], a.workers)
        if a.cache:
            path.write_bytes(pickle.dumps(runs))
        return runs
    train = simulated("train", a.n_train)
    print(f"simulated {len(train)} train trajectories in {time.time()-t:.0f}s", flush=True)
    res = {"system": a.system, "f_px": F_PX, "n_train": a.n_train,
           "spec": "v1.2" if a.system in time_index.PROTOCOLS else "v1.0", "version": core.CERTIFICATION_VERSION,
           "protocol": {"horizon": core.horizon(a.system), "K": K_of(a.system), "starts": list(starts_of(a.system)),
                        "matched_rollout_ticks": ROLLOUT},
           "ids": a.ids, "id_range": [first, first+a.n_train]}
    old = a.out/f"{a.system}_scan.json"
    if a.resume and old.exists():
        prev = json.loads(old.read_text())
        if prev.get("n_train") == a.n_train and prev.get("ids", "train") == a.ids:
            res.update({g: prev[g] for g in GATES+(FIT_GATE, "by_scene") if g in prev})
    m = core.model(a.system)
    res["earliest_window"] = time_index.earliest_window_velocity_check(np.array([
        r["pos"].reshape(len(r["pos"]), -1)[:, :2] for r in train]))
    for g in gates:
        if g in res:
            continue
        t = time.time()
        if g == "I0":
            res["I0"] = i0(a.system, a.workers, first=first)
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
        terms = sorted({m.COEFS[coord_coef(m)[c]].term for c in ok})
        res["identifiable"] = {"coords": ok, "terms": terms, "pass": len(terms) >= 2, "readout": readout,
                               "scanned": declared is not None}
        res["I1a"]["pass"] = len({m.COEFS[coord_coef(m)[c]].term for c, r in res["I1a"]["obs"]["coords"].items()
                                  if r["status"] == "pass"}) >= 2
    if a.by_scene and "by_scene" not in res:
        t = time.time()
        res["by_scene"] = by_scene(a.system, train, res, a.workers, [g for g in gates if g in ("I0",)+SCENE_GATES], first=first)
        print(f"by-scene done in {time.time()-t:.0f}s", flush=True)
    (a.out/f"{a.system}_scan.json").write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False))
    (a.out/f"{a.system}_scan.md").write_text(md_report(a.system, res), encoding="utf-8")
    if a.write_cert and all(g in res for g in GATES):
        path = ROOT/"reference"/"physlaw"/f"{a.system}_certification.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"system": a.system, "certification_version": core.CERTIFICATION_VERSION,
                                    "records": jsonable(certification_records(a.system, res))}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

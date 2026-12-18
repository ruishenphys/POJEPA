"""V14-split design scan: which gain / dissipation ranges make every push length learnable at the weakest corner of the
single-puck scenes, and what that costs in speed (the readable per-tick displacement, DG6). Simulation only; numbers in px.

A vectorised one-puck integrator (no walls, no other pucks) of the scenes' law: x'' = a_ext - gamma x' - mu v_hat while moving,
stuck while v = 0 and |a_ext| <= mu_s = ratio mu (kinematics a_ext = G0 u; newton a_ext = F0 u / m). Explicit steps of
1/STEPS tick with the friction stop resolved inside the step (speed clipped at 0, then the static test). It is checked against
the production model (physlaw.textbook_m2, event-driven RK4) on random wall-free cases before any number is used (check(),
stops above CHECK_TOL). Gain multipliers are relative to the C0 gains.

Per configuration:
  corner response R(L, |u|): puck states at the weakest corner (gamma_hi, mu_hi, ratio_hi, m_hi): the scene's own initial
  speeds U[0, 4] run t0 ~ U{0..31} ticks with no action, then a push of L ticks at |u| in a random direction; R = max over the
  push and the 16 ticks after it of |x_push - x_nopush|. u_min(L) = smallest |u| on the grid with R >= 3 sigma on >= 90 % of
  the states (None: not even |u| = 0.707).
  speed: 400 ordinary trajectories of the scene (v1.3 schedule, coefficients from the scene's table with mu, gamma rescaled to
  the configuration's range on the same quantile), per-tick displacement p95 / p99 / max.
Usage: python tools/v14_split_design_scan.py OUT_DIR
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import textbook_m2 as T  # noqa: E402

STEPS = 16
AFTER = 16
LENGTHS = (1, 2, 3, 4, 6, 8, 12, 16)
AMPS = np.round(np.concatenate((np.arange(.05, .71, .05), [math.sqrt(.5)])), 4)
SIGMAS = (1., 2.3, 4.)
C0 = T.CONFIGS["C0"]   # gain multipliers are relative to the C0 gains (G0 1.5, F0 1.75), not to the active config
CHECK_TOL = .5         # px: STEPS = 16 explicit steps per tick (the calibration uses 64; see v14_split_calibrate.integrator_check)
CONFIGS = {   # label: (gain multiplier, mu_hi, gamma_hi, ratio_hi)
    "C0 now": (1., .3, .4, 1.5),
    "C1 gain x2": (2., .3, .4, 1.5),
    "C2 dissipation /2": (1., .15, .2, 1.5),
    "C3 gain x1.5, dissipation /2": (1.5, .15, .2, 1.5),
    "C4 gain x2, dissipation /2": (2., .15, .2, 1.5),
}


def simulate(v0, acc, gamma, mu, mu_s, ticks):
    """v0 [N, 2], acc [ticks, N, 2] (external acceleration per tick) -> positions [ticks + 1, N, 2] (x(0) = 0)."""
    h = 1./STEPS
    N = len(v0); x = np.zeros((N, 2)); v = v0.astype(float).copy()
    out = [x.copy()]
    for t in range(ticks):
        a_e = acc[t]
        for _ in range(STEPS):
            s = np.hypot(*v.T)
            moving = s > 0
            vh = np.where(moving[:, None], v/np.maximum(s, 1e-300)[:, None], 0.)
            ae = np.hypot(*a_e.T)
            start = ~moving & (ae > mu_s)
            dirn = np.where(start[:, None], a_e/np.maximum(ae, 1e-300)[:, None], vh)
            a = np.where((moving | start)[:, None], a_e-gamma[:, None]*v-mu[:, None]*dirn, 0.)
            v_new = v+h*a
            # friction stop inside the step: the velocity would reverse against its own direction -> stop
            rev = moving & ((v_new*v).sum(-1) <= 0.)
            v_new[rev] = 0.
            x = x+h*.5*(v+v_new)
            v = v_new
        out.append(x.copy())
    return np.stack(out)


def corner_response(gain, mu_hi, gamma_hi, ratio_hi, mode, n_states=200, seed=0):
    g = np.random.default_rng([1703, 4115, seed])
    G = C0["G0"]*gain if mode == "gravity" else C0["F0"]*gain/2.   # newton corner mass m = 2; gains relative to C0
    N = n_states
    sp = g.uniform(0., 4., N); an = g.uniform(0., 2*math.pi, N)
    v0 = np.stack((sp*np.cos(an), sp*np.sin(an)), -1)
    t0 = g.integers(0, 32, N)
    gam = np.full(N, gamma_hi); mu = np.full(N, mu_hi); mus = mu*ratio_hi
    # state at t0 after the free run (no action: only drag and kinetic friction along -v, exact speed decay)
    v_at = np.array([_vel_at(v0[i], t0[i], gamma_hi, mu_hi) for i in range(N)])
    ang = g.uniform(0., 2*math.pi, N); e = np.stack((np.cos(ang), np.sin(ang)), -1)
    R = np.zeros((len(LENGTHS), len(AMPS), N))
    for a_i, A in enumerate(AMPS):
        u = np.clip(A*e, -.5, .5)
        for l_i, L in enumerate(LENGTHS):
            ticks = L+AFTER
            acc = np.zeros((ticks, N, 2)); acc[:L] = G*u
            xp = simulate(v_at, acc, gam, mu, mus, ticks)
            x0 = simulate(v_at, np.zeros_like(acc), gam, mu, mus, ticks)
            R[l_i, a_i] = np.linalg.norm(xp-x0, axis=-1).max(0)
    return R


def _vel_at(v0, t0, gamma, mu):
    if t0 == 0:
        return v0
    # velocity at t0 from the analytic free decay (no action: only drag and kinetic friction along -v)
    s = np.hypot(*v0)
    if s == 0:
        return v0
    # integrate the speed ODE s' = -gamma s - mu exactly
    if gamma > 0:
        st = (s+mu/gamma)*math.exp(-gamma*t0)-mu/gamma
    else:
        st = s-mu*t0
    return v0/s*max(st, 0.)


def u_min(R, sigma):
    out = []
    for l_i in range(len(LENGTHS)):
        ok = (R[l_i] >= 3*sigma).mean(-1) >= .9
        out.append(float(AMPS[np.argmax(ok)]) if ok.any() else None)
    return out


def check(n=12):
    """Vectorised integrator against the production model: single puck, random coefficients and pushes, no walls hit."""
    worst = 0.
    for name in ("tilt_single_puck", "push_single_puck"):
        m = T.MODELS[name]
        g = np.random.default_rng([1703, 4116])
        for k in range(n):
            p = {"gamma": float(g.uniform(0, .4)), "mu": float(g.uniform(0, .3)), "ratio": float(g.uniform(1, 1.5)),
                 "m0": float(g.uniform(.5, 2))}
            st = m.setup(30500+k, params=p, at_rest=False)
            u = np.zeros((64, 2)); L = int(g.integers(1, 17)); u[3:3+L] = g.uniform(-.5, .5, 2)
            X = m.trajectory(st, u)[1:26]                     # ticks 0..24
            gain = m.G0 if m.MODE == "gravity" else m.F0/p["m0"]
            # the model's tick 0 state already went through one free tick (prehistory); start from it
            vq = X[0, 2:4]
            acc = np.zeros((24, 1, 2)); acc[:, 0] = gain*u[:24]
            xs = simulate(vq[None], acc, np.array([p["gamma"]]), np.array([p["mu"]]), np.array([p["mu"]*p["ratio"]]), 24)
            ref = X[:, :2]-X[0, :2]
            path = np.concatenate((X[:, :2], X[0, :2]+xs[:, 0]))
            if (np.minimum(path, T.BOX-path) < m.RADIUS+3.).any():
                continue                                       # either path near a wall: the vectorised model has none
            worst = max(worst, float(np.abs(xs[:, 0]-ref).max()))
    if worst > CHECK_TOL:
        raise RuntimeError(f"vectorised integrator differs from production by {worst:.3f} px (> {CHECK_TOL})")
    return worst


def speeds(gain, mu_hi, gamma_hi, n=400):
    out = {}
    for name, m in T.MODELS.items():
        steps = []
        for i in range(n):
            tid = 31000+i
            st = m.setup(tid)
            p = {"mu": st.params["mu"]*mu_hi/T.MU.hi, "gamma": st.params["gamma"]*gamma_hi/T.GAMMA.hi}   # same quantile
            st = m.setup(tid, params=p)
            cls = type(m)
            mm = type("Scaled", (cls,), {"G0": C0["G0"]*gain, "F0": C0["F0"]*gain, "name": cls.name})()
            X = mm.trajectory(st, m.actions(tid))[1:]
            n_b = m.n_of(st)
            P = X[:, :2*n_b].reshape(len(X), n_b, 2)
            steps.append(np.linalg.norm(np.diff(P, axis=0), axis=-1).ravel())
        s = np.concatenate(steps)
        out[name] = {"p95": float(np.percentile(s, 95)), "p99": float(np.percentile(s, 99)), "max": float(s.max()),
                     "still_share": float((s < .05).mean())}
    return out


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    n_speed = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    res = {"check_max_abs_px": check(), "lengths": LENGTHS, "amps": AMPS.tolist(), "configs": {}}
    print("integrator check, max |dx| px:", res["check_max_abs_px"], flush=True)
    for label, (gain, mu_hi, gamma_hi, ratio_hi) in CONFIGS.items():
        row = {"gain": gain, "mu_hi": mu_hi, "gamma_hi": gamma_hi, "ratio_hi": ratio_hi}
        for mode in ("gravity", "push0"):
            R = corner_response(gain, mu_hi, gamma_hi, ratio_hi, mode)
            row[mode] = {"u_min": {str(s): u_min(R, s) for s in SIGMAS},
                         "pass_at_max": {str(s): (R[:, -1] >= 3*s).mean(-1).tolist() for s in SIGMAS},
                         "median_R": np.median(R, -1).tolist()}
        row["speed"] = speeds(gain, mu_hi, gamma_hi, n_speed)
        res["configs"][label] = row
        print(label, {m: row[m]["u_min"]["2.3"] for m in ("gravity", "push0")},
              {k: round(v["p95"], 1) for k, v in row["speed"].items()}, flush=True)
        (out/"design_scan.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

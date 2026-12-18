"""Data spec v1.4, V14-new scenes (projectile, spring oscillator, open chain): scene models for physlaw.learnability, amplitude
floor calibration, settle measurement, the v1.4 rows and their checks per readout error sigma. Simulation only: no encoding, no
training. Same flow as tools/dset_v14_core.py (V14-core), so the numbers are comparable with the double well and the pendulum.

Batched integrators (learnability needs step(q [N, d], u [N, 2], P) over many trajectories at once): the laws of
physlaw.textbook_scenes, RK4 with SUB substeps per tick, elastic walls as a reflection after each substep. Differences to the
repository integrator (event-driven RK4, 64 substeps): wall impacts land within one substep (1/SUB tick) of the exact time, and
the open chain's disc-disc contact guard is left out (discs may overlap; the V14-new scan measured 0.4 % contact ticks). The
state layout is the repository's ([x (n, 2), v (n, 2), W, D]; W and D are carried, not updated), and the initial state is the
repository's own (setup + one zero-action pre-run tick). check_against_repository() compares the two away from walls.

Coefficients: the repository's own draw (core.draw_params through setup, training box with the zero-damping share and the
held-out combinations excluded). Weakest corner: each listed coefficient in its weakest 10 % tail of the sampling scale
(V14-new scan: all at the high end for all three scenes); the corner is applied even where it overlaps a held-out combination
(projectile g hi + gamma hi, spring k hi + gamma hi, chain m0 hi + k hi): the floors hold for every split that uses the
schedule, the held-out combination test sets included, so the corner must cover them.

Usage (from po-jepa-full/):
  python tools/v14_new_learnability.py selfcheck                 batched step vs repository tick
  python tools/v14_new_learnability.py calibrate DIR [sigma ...] floors and settle -> DIR/calibration.json
  python tools/v14_new_learnability.py check DIR [sigma ...]     v1.4 rows per sigma and their checks -> DIR/checks.json, .md
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import core, learnability as LN, schedule as S, textbook_scenes as TS  # noqa: E402
from po_jepa.physlaw.mechanics import BOX  # noqa: E402

SIGMAS = (1.0, 2.3, 4.0)
READ_CAP_HINT = 64.     # px per tick (V14-core: the encoder measurement thread saw the readout error grow above this; provisional)
SUB = 16                # RK4 substeps per tick in the batched integrators
LENGTHS = list(range(1, 17))+[24, 32]
EDGE = .1               # corner tail width (0.1: the V14-core 10 % tail; 0.0: endpoint corner of the 2026-12-17 visibility audit)
CORNER = {"projectile": {"g": "hi", "gamma": "hi"},
          "spring_oscillator": {"m0": "hi", "k": "hi", "gamma": "hi"},
          "open_chain": {"m0": "hi", "m1": "hi", "m2": "hi", "k": "hi", "gamma": "hi"}}
# v1.4 row shapes (weights A, A0, B, C, D, E; push spec; A0 lengths). Self-chosen: the GENERIC / pendulum weights for all three;
# the projectile's pushes and A0 lengths are shorter (a long constant acceleration throws the ball into the walls).
ROW_SHAPE = {
    "projectile": dict(weights=(.30, .10, .15, .20, 0., .25), push=("range", (4, 12)), a0_push=(8, 16), threshold_grid=False,
                       upward=True),
    "spring_oscillator": dict(weights=(.30, .10, .15, .20, 0., .25), push=("range", (8, 16)), a0_push=(16, 32),
                              threshold_grid=False),
    "open_chain": dict(weights=(.30, .10, .15, .20, 0., .25), push=("range", (8, 16)), a0_push=(16, 32), threshold_grid=False),
}
# settle statistic per scene (V14-core: first-order systems t_unfold, oscillators t_first_peak). The projectile's response never
# stops changing (a push leaves a lasting velocity difference), so it uses t_line: ticks after the push end until the
# difference reaches 3 sigma (the response has become visible). The open chain's position difference keeps growing (a push also
# moves and spins the free chain), so it uses t_first_peak of the spring-length difference (the vibration). See settle().
SETTLE_KEY = {"projectile": "t_line", "spring_oscillator": "t_first_peak", "open_chain": "t_first_peak_springs"}


# ———————————————————— batched integrators ————————————————————
def _rk4_walls(x, v, acc, h, r, walls=True, bounced=None):
    """One RK4 substep of x'' = acc(x, v) on [N, n, 2], then elastic walls at [r, BOX - r] by reflection (walls=False: free
    space, used only to tell a wall-blocked push from a weak one). bounced (optional bool [N] array): set where a disc was
    reflected in this substep."""
    k1x, k1v = v, acc(x, v)
    k2x, k2v = v+.5*h*k1v, acc(x+.5*h*k1x, v+.5*h*k1v)
    k3x, k3v = v+.5*h*k2v, acc(x+.5*h*k2x, v+.5*h*k2v)
    k4x, k4v = v+h*k3v, acc(x+h*k3x, v+h*k3v)
    x = x+h/6*(k1x+2*k2x+2*k3x+k4x); v = v+h/6*(k1v+2*k2v+2*k3v+k4v)
    if not walls:
        return x, v
    lo, hi = r, BOX-r
    below, above = x < lo, x > hi
    if bounced is not None:
        bounced |= (below | above).any(-1).any(-1)
    x = np.where(below, 2*lo-x, np.where(above, 2*hi-x, x))
    v = np.where(below | above, -v, v)
    return x, v


def _gap_negative(x, r):
    """[N, n, 2] -> bool [N]: some pair of discs interpenetrates (gap < 0)."""
    n = x.shape[-2]
    out = np.zeros(x.shape[:-2], bool)
    for i in range(n):
        for j in range(i+1, n):
            out |= np.linalg.norm(x[..., i, :]-x[..., j, :], axis=-1) < 2*r
    return out


def _may_touch(x0, v0, a0, x1, v1, a1, h, r, bounced):
    """Contact test over one substep (Codex V14-new-fix2 P2-1: a graze between substep ends). For each disc
    pair, the relative path p(t) on [0, h] lies within A h^2 / 8 of the chord from p(0) to p(h) when |p''| <= A; A is taken
    as twice the larger relative acceleration at the two ends. This is a heuristic detector, not a guaranteed bound: the
    acceleration inside a substep can exceed it (Codex fix3 P3 case, pinned in the tests: zero relative acceleration at
    both ends, a 1e-7 px dip in between, caught only later in the same tick). Checked empirically on recorded open-chain
    states (no underestimate in 19,167 smooth substeps); a guarantee would need a bound over the substep's state set. Flag
    when the chord comes closer than 2 r plus that bound. A substep with a wall reflection breaks the smooth path: there the
    flag is raised when the pair is within 2 r plus the relative travel of the substep at either end. -> bool [N]."""
    n = x0.shape[-2]
    out = np.zeros(x0.shape[:-2], bool)
    for i in range(n):
        for j in range(i+1, n):
            d0, d1 = x0[..., i, :]-x0[..., j, :], x1[..., i, :]-x1[..., j, :]
            dd = d1-d0
            s_ = np.clip(-(d0*dd).sum(-1)/np.maximum((dd*dd).sum(-1), 1e-300), 0., 1.)
            chord = np.linalg.norm(d0+s_[..., None]*dd, axis=-1)
            A = 2*np.maximum(np.linalg.norm(a0[..., i, :]-a0[..., j, :], axis=-1), np.linalg.norm(a1[..., i, :]-a1[..., j, :], axis=-1))
            out |= chord < 2*r+A*h*h/8
            travel = h*np.maximum(np.linalg.norm(v0[..., i, :]-v0[..., j, :], axis=-1), np.linalg.norm(v1[..., i, :]-v1[..., j, :], axis=-1))
            near = np.minimum(np.linalg.norm(d0, axis=-1), np.linalg.norm(d1, axis=-1)) < 2*r+travel+A*h*h/8
            out |= bounced & near
    return out


def _stepper(n, r, accel, walls=True):
    def step(q, u, P):
        """One tick (SUB RK4 substeps). Multi-disc scenes: step.last_overlap [N] says whether discs may have touched or
        interpenetrated during this tick: at the end of any substep (Codex V14-new-fix1 P2-1) or between substep ends
        (_may_touch, a heuristic detector, not a guaranteed bound; Codex V14-new-fix2 P2-1). The batched integrator has
        no contact handling."""
        q = np.asarray(q, dtype=np.float64); N = len(q)
        x = q[:, :2*n].reshape(N, n, 2); v = q[:, 2*n:4*n].reshape(N, n, 2)
        u = np.asarray(u, dtype=np.float64)
        acc = lambda xx, vv: accel(xx, vv, u, P)            # noqa: E731
        ov = np.zeros(N, bool)
        h = 1./SUB
        a = acc(x, v) if n > 1 else None
        for _ in range(SUB):
            if n > 1:
                bounced = np.zeros(N, bool)
                x1, v1 = _rk4_walls(x, v, acc, h, r, walls, bounced)
                a1 = acc(x1, v1)
                ov |= _gap_negative(x1, r) | _may_touch(x, v, a, x1, v1, a1, h, r, bounced)
                x, v, a = x1, v1, a1
            else:
                x, v = _rk4_walls(x, v, acc, h, r, walls)
        step.last_overlap = ov
        return np.concatenate((x.reshape(N, -1), v.reshape(N, -1), q[:, 4*n:]), 1)
    step.last_overlap = None
    return step


def history_overlap(name: str, model, R: dict) -> np.ndarray:
    """bool [N, H+1]: entry t says whether the batched rollout of R interpenetrated at or before tick t, judged at every
    RK4 substep (the rollout is replayed tick by tick from the recorded states with the recorded actions)."""
    X, U = R["X"], R["U"]; N, H = U.shape[:2]
    flag = np.zeros((N, H+1), bool)
    flag[:, 0] = overlap(name, model.positions(X[:, 0]))
    if core.model(name).NMAX < 2:
        return flag
    for t in range(H):
        model.step(X[:, t], U[:, t], R["P"])
        flag[:, t+1] = flag[:, t] | model.step.last_overlap | overlap(name, model.positions(X[:, t+1]))
    return flag


def _acc_projectile(m):
    def acc(x, v, u, P):
        a = -P["gamma"][:, None, None]*v+m.G0*u[:, None, :]
        a[..., 1] -= P["g"][:, None]
        return a
    return acc


def _acc_spring(m):
    def acc(x, v, u, P):
        peg = np.stack((P["peg_x"], P["peg_y"]), -1)[:, None, :]
        mm = P["m0"][:, None, None]
        return (-P["k"][:, None, None]*(x-peg)+m.F0*u[:, None, :])/mm-P["gamma"][:, None, None]*v
    return acc


def _acc_chain(m):
    edges = ((0, 1), (1, 2))

    def acc(x, v, u, P):
        mm = np.stack([P[f"m{i}"] for i in range(3)], -1)[..., None]           # [N, 3, 1]
        F = np.zeros_like(x)
        for e, (i, j) in enumerate(edges):
            d = x[:, j]-x[:, i]; L = np.linalg.norm(d, axis=-1, keepdims=True)
            f = P["k"][:, None]*(L-P[f"l{e}"][:, None])*d/L
            F[:, i] += f; F[:, j] -= f
        F[:, 0] += m.F0*u
        return F/mm-P["gamma"][:, None, None]*v
    return acc


ACC = {"projectile": _acc_projectile, "spring_oscillator": _acc_spring, "open_chain": _acc_chain}


def _geometry_params(name, setup) -> dict:
    if name == "spring_oscillator":
        return {"peg_x": float(setup.geometry["peg"][0]), "peg_y": float(setup.geometry["peg"][1])}
    if name == "open_chain":
        assert tuple(setup.geometry["edges"]) == ((0, 1), (1, 2))
        return {"l0": float(setup.geometry["lengths"][0]), "l1": float(setup.geometry["lengths"][1])}
    return {}


def overlap(name: str, pos) -> np.ndarray:
    """Discs that interpenetrate (gap < 0) in positions [..., n, 2]: the batched chain integrator has no contact handling, and
    the repository integrator rejects such states. -> bool [...] (always False for one-disc scenes)."""
    pos = np.asarray(pos); n = pos.shape[-2]
    if n < 2:
        return np.zeros(pos.shape[:-2], bool)
    r = core.model(name).RADIUS
    gaps = [np.linalg.norm(pos[..., i, :]-pos[..., j, :], axis=-1)-2*r for i in range(n) for j in range(i+1, n)]
    return np.min(np.stack(gaps, -1), -1) < 0.


def scene_model(name: str, walls: bool = True) -> LN.SceneModel:
    m = core.model(name)
    coefs = tuple(m.COEFS)
    n = m.NMAX

    def draw_params(g, corner=None):
        """A geometry id (the repository's stream-0 geometry of that id) and coefficients: the repository's training draw of that
        id; corner coefficients replaced by a value in their weakest EDGE tail (one uniform each, in the corner's order;
        EDGE = 0: the endpoint itself, the visibility-audit corner)."""
        tid = int(g.integers(0, 2**31-1))
        params = dict(m.setup(tid).params)
        for c, side in (corner or {}).items():
            q = float(g.random())
            params[c] = 0. if (side == "lo" and m.COEFS[c].p_zero > 0.) else m.COEFS[c].value(EDGE*q if side == "lo" else 1.-EDGE*q)
        st = m.setup(tid, params=params)
        return {"tid": float(tid), **{c: float(st.params[c]) for c in coefs}, **_geometry_params(name, st)}

    def initial(g, p):
        st = m.setup(int(p["tid"]), params={c: p[c] for c in coefs})
        return m.start(st)[1]

    return LN.SceneModel(name, _stepper(n, m.RADIUS, ACC[name](m), walls),
                         lambda q: np.asarray(q)[..., :2*n].reshape(np.asarray(q).shape[:-1]+(n, 2)),
                         draw_params, initial, CORNER[name])


def models() -> dict:
    return {name: scene_model(name) for name in core.V14_NEW}


def check_against_repository(n: int = 24, ticks: int = 24, seed: int = 5, walls: bool = False) -> dict:
    """Largest position gap (px) between the batched step and the repository's tick over `ticks` ticks, on trajectories that hit
    no wall in the repository run (random actions in [-0.5, 0.5]); the count of skipped (walled) trajectories is reported.
    walls=True checks only the trajectories with a wall impact instead (gap bounded by the one-substep impact timing)."""
    out = {}
    for name, model in models().items():
        m = core.model(name)
        g = LN.rng(seed, 1)
        worst, skipped = 0., 0
        for i in range(n):
            p = model.draw_params(LN.rng(seed, i, 16)); q0 = model.initial(None, p)
            U = np.clip(g.uniform(-.5, .5, (S.HORIZON, 2)), -.5, .5)
            st = m.setup(int(p["tid"]), params={c: p[c] for c in m.COEFS})
            rec = {}
            ref = m.advance(q0, U, st, 0, ticks, record=rec)
            hit = any(e[1] == "wall" for e in rec.get("events", []))
            if hit != walls or rec.get("contact_ticks"):
                skipped += 1
                continue
            P = {k: np.array([v]) for k, v in p.items()}
            q = q0[None]
            for t in range(ticks):
                q = model.step(q, U[None, t], P)
                worst = max(worst, float(np.abs(model.positions(q[0])-model.positions(ref[t+1])).max()))
        out[name] = {"max_gap_px": worst, "checked": n-skipped, "skipped_walls": skipped}
    return out


# ———————————————————— settle ————————————————————
def settle(model: LN.SceneModel, R: dict, sigma: float, lengths=(1, 2, 4, 8, 16), magnitude: float = .35, n: int = 1000,
           horizon: int = 48, seed: int = 78) -> dict:
    """learnability.settle_times plus the two V14-new statistics (same draws, same seed): t_line (ticks after the push end
    until the readout difference reaches 3 sigma; censored at horizon) and t_first_peak_springs (open chain: first local
    maximum of the largest spring-length difference)."""
    base = LN.settle_times(model, R, sigma, lengths, magnitude, n, horizon, seed)
    g = LN.rng(seed, 1)
    N = len(R["X"])
    i = g.integers(0, N, n); t0 = g.integers(8, 41, n)
    th = g.uniform(0, 2*math.pi, n); L = np.array(lengths)[g.integers(0, len(lengths), n)]
    u0 = magnitude*np.stack((np.cos(th), np.sin(th)), -1)
    if model.name == "projectile":                    # upward rule (same draws, u_y -> |u_y|)
        u0[:, 1] = np.abs(u0[:, 1])
    P = LN.sub(R["P"], i)
    qa, qb = R["X"][i, t0].copy(), R["X"][i, t0].copy()
    hist = history_overlap(model.name, model, R)                       # [N, H+1], every substep (no contact handling)
    ov_hist = hist[i, t0]
    ov_start = overlap(model.name, model.positions(R["X"][i, t0]))
    ov_branch = np.zeros(n, bool)
    multi = core.model(model.name).NMAX > 1
    d, ds = [], []
    for t in range(int(L.max())+horizon):
        u = np.where((t < L)[:, None], u0, 0.)
        qa = model.step(qa, u, P); oa = model.step.last_overlap
        qb = model.step(qb, np.zeros_like(u), P); ob = model.step.last_overlap
        pa, pb = model.positions(qa), model.positions(qb)
        if multi:
            ov_branch |= oa | ob
        d.append(np.linalg.norm(pa-pb, axis=-1).max(-1))
        if pa.shape[-2] > 1:
            la = np.linalg.norm(np.diff(pa, axis=-2), axis=-1); lb = np.linalg.norm(np.diff(pb, axis=-2), axis=-1)
            ds.append(np.abs(la-lb).max(-1))
    D = np.stack(d, 1); DS = np.stack(ds, 1) if ds else None
    clean = ~(ov_hist | ov_branch)                    # Codex V14-new P3: interpenetrating samples leave the V14-new statistics
    base.update(settle_stats(D, DS, L, clean, horizon, LN.SEG_K*sigma))
    base["overlap"] = {"n": int(n), "history": int(ov_hist.sum()), "start": int(ov_start.sum()),
                       "branch": int(ov_branch.sum()), "used": int(clean.sum())}
    return base


def settle_stats(D, DS, L, clean, horizon: int, line: float) -> dict:
    """The V14-new settle statistics from difference traces D [n, T] (max per-disc readout difference per tick after the
    push start) and DS [n, T] (largest spring-length difference; None for one-disc scenes), push lengths L [n] and the
    samples to use (clean [n]): t_line = ticks after the push end until D reaches `line` (censored at horizon);
    t_first_peak_springs = first local maximum of DS after the push end. Percentiles over clean samples only; the
    all-sample percentiles are kept for comparison."""
    n = len(L)
    tl, tfs = np.zeros(n), np.zeros(n)
    for m in range(n):
        tail = D[m, L[m]-1:L[m]-1+horizon+1]
        hit = np.flatnonzero(tail >= line)
        tl[m] = int(hit[0]) if hit.size else horizon
        if DS is not None:
            ts = DS[m, L[m]-1:L[m]-1+horizon+1]
            loc = np.flatnonzero(ts[:-1] >= ts[1:])
            tfs[m] = int(loc[0]) if loc.size else horizon
    pct = lambda x: {str(q): float(np.percentile(x, q)) for q in (50, 75, 90)}   # noqa: E731
    out = {"t_line": pct(tl[clean]), "t_line_censored": float((tl[clean] >= horizon).mean())}
    if DS is not None:
        out["t_first_peak_springs"] = pct(tfs[clean])
        out["t_first_peak_springs_censored"] = float((tfs[clean] >= horizon).mean())
        out["t_first_peak_springs_all"] = pct(tfs)
    return out


def settle_range(st: dict, key: str) -> tuple:
    """p75-p90 of the scene's settle statistic (V14-core rule), at least 1."""
    lo, hi = int(math.ceil(st[key]["75"])), int(math.ceil(st[key]["90"]))
    return max(lo, 1), max(hi, lo, 1)


# ———————————————————— rows (as tools/dset_v14_core.py) ————————————————————
def floors(cal: dict) -> dict:
    """{L: floor} for L = 1..32 from a calibration over LENGTHS (17-23: max of the 16 and 24 floors; 25-31: max of 24 and 32);
    lengths with no floor are dropped."""
    f = {int(k): v for k, v in cal.items() if not k.startswith("_")}
    out = {L: f[L] for L in range(1, 17)}
    for L in range(17, 33):
        a, b = (16, 24) if L < 24 else (24, 32)
        vals = [f[a], f[b]] if L not in (24, 32) else [f[L]]
        out[L] = None if any(v is None for v in vals) else max(vals)
    return {L: v for L, v in out.items() if v is not None}


def build_row(system: str, fl: dict, settle_ticks: tuple) -> S.SystemSchedule:
    """The v1.4 row of a sigma; a class whose every length is dropped gets weight 0 and its weight goes to A (V14-core rule)."""
    sh = ROW_SHAPE[system]
    w = list(sh["weights"])
    lengths = {"A": S._spec_lengths(sh["push"]), "A0": range(sh["a0_push"][0], sh["a0_push"][1]+1),
               "B": range(S.PULSE[0], S.PULSE[1]+1), "E": range(S.EXPLORE[0], S.EXPLORE[1]+1)}
    for c, Ls in lengths.items():
        if not any(L in fl for L in Ls):
            i = S.CLASSES.index(c)
            w[S.CLASSES.index("A")] += w[i]; w[i] = 0.
    return S.SystemSchedule(tuple(w), sh["push"], settle_ticks, sh["a0_push"], threshold_grid=sh["threshold_grid"],
                            settle=settle_ticks, gap=settle_ticks, amp=S.AmplitudeRule(fl), upward=sh.get("upward", False))


def calibrate(out_dir, sigmas=SIGMAS, n=400, keys=None, tag=""):
    """keys: subset of the scenes (None: all); tag: suffix of the output file (parallel runs, merged by merge_calibration())."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir/f"calibration{tag}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for name, model in models().items():
        if keys and name not in keys:
            continue
        t = time.time()
        R = LN.trajectories(model, 600, version="v13", seed=9, schedule_system=name)
        st = {str(s): settle(model, R, s, n=800) for s in sigmas}
        cal = LN.calibrate_u_min(model, LENGTHS, sigmas, n=n, schedule_system=name)
        res[name] = {"settle": st, "floors": {str(s): {str(k): v for k, v in c.items()} for s, c in cal.items()}}
        path.write_text(json.dumps(res, indent=1))
        print(name, "calibrated", round(time.time()-t), "s", flush=True)


def merge_calibration(out_dir, tags):
    out_dir = Path(out_dir)
    res = {}
    for t in tags:
        res.update(json.loads((out_dir/f"calibration{t}.json").read_text()))
    (out_dir/"calibration.json").write_text(json.dumps(res, indent=1))


def merge(out_dir, tags):
    out_dir = Path(out_dir)
    res = {}
    for t in tags:
        res.update(json.loads((out_dir/f"checks{t}.json").read_text()))
    (out_dir/"checks.json").write_text(json.dumps(res, indent=1, default=str))
    (out_dir/"checks.md").write_text(table(res))


def check(out_dir, sigmas=SIGMAS, n=2000, n_corner=1000, keys=None, tag=""):
    out_dir = Path(out_dir)
    cal = json.loads((out_dir/"calibration.json").read_text())
    res = {}
    for name, model in models().items():
        if keys and name not in keys:
            continue
        res[name] = {}
        for sg in sigmas:
            t = time.time()
            fl = floors(cal[name]["floors"][str(sg)])
            st = settle_range(cal[name]["settle"][str(sg)], SETTLE_KEY[name])
            S.SYSTEMS_V14[name] = build_row(name, fl, st)
            if sg == S.V14_SIGMA and name in S._systems_v14():
                assert S._systems_v14()[name] == S.SYSTEMS_V14[name], f"registered {name} row differs from the calibration"
            bank = LN.action_bank(name)
            train = LN.trajectories(model, n, seed=8, schedule_system=name)
            corner = LN.trajectories(model, n_corner, corner=model.corner, seed=7, schedule_system=name)
            eff = {k: LN.segment_effects(model, R["P"], R["X"], R["U"], LN.segments_of(R["sched"], R["U"]))
                   for k, R in (("train", train), ("corner", corner))}
            res[name][str(sg)] = {
                "floors": fl, "dropped_lengths": sorted(set(range(1, 33))-set(fl)), "settle": st,
                "dropped_classes": [c for c, w0, w1 in zip(S.CLASSES, ROW_SHAPE[name]["weights"], S.SYSTEMS_V14[name].weights)
                                    if w0 > 0 and w1 == 0],
                "classes": {c: int(sum(s.cls == c for s in train["sched"])) for c in S.CLASSES},
                "segments_corner": LN.segment_check(eff["corner"], sg), "segments_train": LN.segment_check(eff["train"], sg),
                "exam_train": LN.exam_windows(model, train, bank, sg), "exam_corner": LN.exam_windows(model, corner, bank, sg),
                "dg6_train": LN.step_displacement(model, train, READ_CAP_HINT),
                "dg6_corner": LN.step_displacement(model, corner, READ_CAP_HINT),
                "walls_train": wall_share(model, train)}
            print(name, sg, "checked", round(time.time()-t), "s", flush=True)
    S.SYSTEMS_V14.clear(); S.SYSTEMS_V14.update(S._systems_v14())
    (out_dir/f"checks{tag}.json").write_text(json.dumps(res, indent=1, default=str))
    (out_dir/f"checks{tag}.md").write_text(table(res))


def wall_share(model, R) -> dict:
    """Share of trajectories and of ticks with a body at a wall (centre within 0.5 px of r or BOX - r)."""
    p = model.positions(R["X"]); r = core.model(model.name).RADIUS
    at = ((p < r+.5) | (p > BOX-r-.5)).any(-1).any(-1)          # [N, T+1]
    return {"trajectories": float(at.any(1).mean()), "ticks": float(at.mean())}


def table(res) -> str:
    """Markdown verdict table, every number read from the checks (nothing typed in)."""
    cells = ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")
    lines = ["| scene | sigma | dropped L | floor L=1/2/4/>=8 | settle | segments corner (worst cell) | segments train | "
             "exam QA1 H8/H16, QA2 H8/H16 (train) | exam (corner) | step p95 / >64 px | walls (traj / ticks) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, by in res.items():
        for sg, r in by.items():
            fl = {int(k): v for k, v in r["floors"].items()}
            f = "/".join(f"{fl[L]:.2f}" if L in fl else "drop" for L in (1, 2, 4, 8))
            sc, st = r["segments_corner"], r["segments_train"]
            ex = " / ".join(f"{r['exam_train'][c]['pass']:.2f}" for c in cells)
            exc = " / ".join(f"{r['exam_corner'][c]['pass']:.2f}" for c in cells)
            d = r["dg6_train"]; w = r["walls_train"]
            dl = r["dropped_lengths"]
            lines.append(f"| {key} | {sg} | {','.join(map(str, dl)) if dl else 'none'} | {f} | {r['settle'][0]}-{r['settle'][1]} | "
                         f"{sc['pass_full']:.3f} ({sc['worst_cell']['cell']} {sc['worst_cell']['pass']:.2f}) | "
                         f"{st['pass_full']:.3f} | {ex} | {exc} | {d['p95']:.0f} / {d['share_over_cap']:.3f} | "
                         f"{w['trajectories']:.2f} / {w['ticks']:.3f} |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selfcheck":
        print(json.dumps(check_against_repository(), indent=1))
    elif cmd == "check_key":                                  # check_key DIR NAME: one scene, all sigmas, file suffix _NAME
        check(sys.argv[2], SIGMAS, keys=(sys.argv[3],), tag="_"+sys.argv[3])
    elif cmd == "calibrate_key":                              # calibrate_key DIR NAME: one scene, all sigmas, file suffix _NAME
        calibrate(sys.argv[2], SIGMAS, keys=(sys.argv[3],), tag="_"+sys.argv[3])
    elif cmd in ("merge", "merge_calibration"):               # merge DIR NAME ...: the per-scene files into one
        {"merge": merge, "merge_calibration": merge_calibration}[cmd](sys.argv[2], ["_"+k for k in sys.argv[3:]])
    else:
        sig = tuple(float(x) for x in sys.argv[3:]) or SIGMAS
        {"calibrate": calibrate, "check": check}[cmd](sys.argv[2], sig)


# ———————————————————— 100 % calibration on the endpoint corner (visibility audit, Jerry 2026-12-17 15:22-15:23 UTC) ————————————
MARGIN = 1.2            # V14-core final rule (CAL_MARGIN)
WALL_NEAR = 3.          # px: a body this close to a wall at the push start counts as wall-blocked if no |u| <= 0.5 shows the push


def response_peak(model: LN.SceneModel, P: dict, Q0, E, Lrep, r, T: int, after: int = LN.AFTER, name: str | None = None):
    """Peak readout difference (px) of a push r*E over Lrep ticks from states Q0 against no push, over the push and `after`
    ticks; with name, also whether either branch has interpenetrating discs at any tick. -> (peak [N], overlap [N])."""
    rr = np.asarray(r, float).reshape(-1, 1)*E
    qa, qb = Q0.copy(), Q0.copy(); best = np.zeros(len(Q0)); zero = np.zeros_like(rr); ov = np.zeros(len(Q0), bool)
    for t in range(T):
        live = t < Lrep+after
        u = np.where((t < Lrep)[:, None], rr, 0.)
        qa = model.step(qa, u, P); oa = model.step.last_overlap
        qb = model.step(qb, zero, P); ob = model.step.last_overlap
        best = np.where(live, np.maximum(best, LN._diff_px(model, qa, qb)), best)
        if name is not None and oa is not None:
            ov |= live & (oa | ob)
    return best, ov


def floors_from_states(name: str, P: dict, q0, e, sigmas, margin: float = MARGIN, iters: int = 11, after: int = LN.AFTER,
                       u_hi: float = .5, exclude_wall_blocked: bool = False, lengths=None, valid=None) -> dict:
    """100 % floors from given start states q0 [n, D], coefficients P and unit directions e [n, 2] (see calibrate100).
    exclude_wall_blocked (Codex V14-new P2-1, self-decided rule): at each magnitude a draw leaves the share when the wall is
    what hides the push there: a disc within WALL_NEAR px of a wall at the push start, the push below 3 sigma with walls and
    >= 3 sigma in free space (same law, no walls). Judged magnitude by magnitude, so a draw that a smaller push shows stays in
    (wall bounces make the response non-monotonic in |u|). valid [n] (optional): draws to use at all (the open chain drops
    draws whose batched history or branches interpenetrate)."""
    model = scene_model(name); free = scene_model(name, walls=False)
    q0 = np.asarray(q0, float); n = len(q0)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    sg = np.array(sigmas, float); Ls = np.array(lengths or LENGTHS); ns, nl = len(sg), len(Ls)
    reps = ns*nl
    Lrep = np.tile(np.repeat(Ls, n), ns); line = np.repeat(LN.SEG_K*sg, nl*n)
    Pr = {k: np.tile(np.asarray(v), reps) for k, v in P.items()}
    Q0 = np.tile(q0, (reps, 1)); E = np.tile(np.asarray(e, float), (reps, 1)); T = int(Ls.max())+after
    rad = core.model(name).RADIUS
    pos0 = model.positions(q0)
    near = ((pos0 < rad+WALL_NEAR) | (pos0 > BOX-rad-WALL_NEAR)).any(-1).any(-1)
    near_rep = np.tile(near, reps)
    ov_any = np.zeros((ns, nl, n), bool)

    def evaluate(r):
        """-> (hit, keep) [ns, nl, n] at magnitudes r [ns, nl]."""
        rr = np.repeat(np.asarray(r, float).ravel(), n)
        best, ov = response_peak(model, Pr, Q0, E, Lrep, rr, T, after, name)
        hit = best >= line
        keep = np.tile(valid, reps)
        if exclude_wall_blocked:
            cand = near_rep & ~hit
            fb = np.zeros(len(Q0))
            if cand.any():
                idx = np.flatnonzero(cand)
                fb[idx], _ = response_peak(free, LN.sub(Pr, idx), Q0[idx], E[idx], Lrep[idx], rr[idx], T, after)
            keep &= ~(cand & (fb >= line))
        ov_any[...] |= ov.reshape(ns, nl, n)
        return hit.reshape(ns, nl, n), keep.reshape(ns, nl, n)

    def share(r):
        hit, keep = evaluate(r)
        return (hit & keep).sum(-1)/np.maximum(keep.sum(-1), 1), keep

    at_hi, keep_hi = share(np.full((ns, nl), u_hi))
    lo, hi = np.zeros((ns, nl)), np.full((ns, nl), u_hi)
    for _ in range(iters):
        mid = (lo+hi)/2; ok = share(mid)[0] >= 1.
        hi = np.where(ok, mid, hi); lo = np.where(ok, lo, mid)
    floor = np.minimum(u_hi, np.ceil(hi*100-1e-9)/100)
    for c in range(4):                                   # monotonicity: raise the floor past any failing magnitude
        r = floor+(u_hi-floor)*c/4
        bad = share(r)[0] < 1.
        floor = np.where(bad, np.minimum(u_hi, np.ceil((floor+(u_hi-floor)*(c+1)/4)*100-1e-9)/100), floor)
    ok_floor = share(floor)[0] >= 1.                     # the returned floor itself is re-verified
    out = {}
    for a, s_ in enumerate(sg):
        raw = {int(L): (None if (at_hi[a, j] < 1. or not ok_floor[a, j]) else float(floor[a, j])) for j, L in enumerate(Ls)}
        fin = {L: math.ceil(v*margin*100-1e-9)/100 for L, v in raw.items() if v is not None and v*margin <= u_hi+1e-12}
        out[float(s_)] = {"raw": raw, "final": fin, "share_at_u_hi": {int(L): float(at_hi[a, j]) for j, L in enumerate(Ls)},
                          "excluded_at_u_hi": {int(L): int((valid & ~keep_hi[a, j]).sum()) for j, L in enumerate(Ls)},
                          "near_wall": int(near.sum()), "invalid": int((~valid).sum()),
                          "branch_overlap": {int(L): int(ov_any[a, j].sum()) for j, L in enumerate(Ls)}}
    return out


def calibrate100(name: str, sigmas, n: int = 500, margin: float = MARGIN, seed: int = 77, iters: int = 11, after: int = LN.AFTER,
                 u_hi: float = .5, exclude_unreachable: bool = False, source_row: S.SystemSchedule | None = None) -> dict:
    """Floor per push length: smallest |u| with 100 % of n endpoint-corner draws >= 3 sigma (bisection, then a monotonicity
    check at 4 magnitudes up to u_hi, then the floor itself re-verified), times `margin`, rounded up to 0.01; a length whose
    margin floor exceeds u_hi is dropped. States: a random tick 8..56 of endpoint-corner trajectories under the scene's v1.4
    row. Directions uniform; projectile: u_y >= 0 (upward rule). exclude_unreachable: wall-blocked draws leave the share
    (floors_from_states). Open chain: draws whose batched source history (ticks 0..start) interpenetrates are not used; draws
    whose branches interpenetrate are counted (branch_overlap) and judged by the repository recheck.
    -> {sigma: {"raw": {L: floor or None}, "final": {L: floor}, ...counts}}"""
    global EDGE
    model = scene_model(name); old = EDGE; EDGE = 0.
    saved = S.SYSTEMS_V14[name]
    if source_row is not None:            # the schedule the start states come from (recorded in the reference JSON)
        S.SYSTEMS_V14[name] = source_row
    try:
        R = LN.trajectories(model, n, version="v14", corner=model.corner, seed=seed, schedule_system=name)
    finally:
        EDGE = old
        S.SYSTEMS_V14[name] = saved
    g = LN.rng(seed, 99)
    t0 = g.integers(8, 57, n); q0 = R["X"][np.arange(n), t0]
    th = g.uniform(0., math.pi if name == "projectile" else 2*math.pi, n)
    e = np.stack((np.cos(th), np.sin(th)), -1)
    valid = ~history_overlap(name, model, R)[np.arange(n), t0]
    return floors_from_states(name, R["P"], q0, e, sigmas, margin, iters, after, u_hi, exclude_unreachable, valid=valid)


def row_to_json(row: S.SystemSchedule) -> dict:
    """A SystemSchedule as plain JSON (for the reference file); row_from_json inverts it."""
    import dataclasses
    d = dataclasses.asdict(row)
    d["amp"] = {"u_min": [list(p) for p in row.amp.u_min], "u_hi": row.amp.u_hi} if row.amp is not None else None
    return json.loads(json.dumps(d, default=list))


def row_from_json(d: dict) -> S.SystemSchedule:
    d = dict(d)
    amp = d.pop("amp")
    tup = lambda v: tuple(tup(x) for x in v) if isinstance(v, list) else v   # noqa: E731
    d = {k: tup(v) for k, v in d.items()}
    return S.SystemSchedule(**d, amp=None if amp is None else S.AmplitudeRule(tuple((int(L), f) for L, f in amp["u_min"]),
                                                                                 amp["u_hi"]))


def verify(name: str, row: S.SystemSchedule, sigma: float, n_corner: int = 1000, n_train: int = 1000, seed: int = 4100) -> dict:
    """Production-style check of one row with fresh seeds: every full segment on the endpoint corner >= 3 sigma (count of
    failures), exam windows on the training box (donor threshold LN.DONOR_MIN), step displacement and walls."""
    global EDGE
    model = scene_model(name)
    S.SYSTEMS_V14[name] = row
    try:
        old = EDGE; EDGE = 0.
        try:
            C = LN.trajectories(model, n_corner, corner=model.corner, seed=seed, schedule_system=name)
        finally:
            EDGE = old
        Tr = LN.trajectories(model, n_train, seed=seed+1, schedule_system=name)
        eff = LN.segment_effects(model, C["P"], C["X"], C["U"], LN.segments_of(C["sched"], C["U"]))
        seg = LN.segment_check(eff, sigma)
        ex = LN.exam_windows(model, Tr, LN.action_bank(name), sigma)
        return {"segments_corner": seg, "fail_full": int(round((1-seg["pass_full"])*seg["n_full"])),
                "exam_train": {k: ex[k]["pass"] for k in ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")},
                "dg6_train": LN.step_displacement(model, Tr, READ_CAP_HINT), "walls_train": wall_share(model, Tr),
                "uy_min": float(Tr["U"][..., 1].min())}
    finally:
        S.SYSTEMS_V14.clear(); S.SYSTEMS_V14.update(S._systems_v14())


def sweep(name: str, out_path, mults=(1., 2., 3.), sigmas=(1.08, 1.21, 1.6), row_sigma=1.21, exclude_unreachable=False):
    """Gain multiplier sweep for the visibility-audit recalibration: per multiplier, 100 % floors at each sigma, settle at
    row_sigma, the row at row_sigma and its verification. Written after every multiplier."""
    attr = "G0" if name == "projectile" else "F0"
    cls = type(core.model(name)); base = getattr(cls, attr)
    out_path = Path(out_path); res = json.loads(out_path.read_text()) if out_path.exists() else {}
    try:
        for mult in mults:
            setattr(cls, attr, base*mult)
            t = time.time()
            cal = calibrate100(name, sigmas, exclude_unreachable=exclude_unreachable)
            model = scene_model(name)
            R = LN.trajectories(model, 600, version="v13", seed=9, schedule_system=name)
            st = settle(model, R, row_sigma, n=800)
            st_range = settle_range(st, SETTLE_KEY[name])
            fl = floors({str(L): cal[row_sigma]["final"].get(int(L)) for L in LENGTHS})
            row = build_row(name, fl, st_range)
            res[str(mult)] = {"gain": base*mult, "cal": {str(s): {kk: ({str(L): x for L, x in vv.items()} if isinstance(vv, dict)
                                                                   else vv) for kk, vv in c.items()} for s, c in cal.items()},
                              "settle": st, "settle_range": st_range, "floors_row": fl,
                              "weights": row.weights, "verify": verify(name, row, row_sigma)}
            out_path.write_text(json.dumps(res, indent=1, default=str))
            print(name, mult, "done", round(time.time()-t), "s", flush=True)
    finally:
        setattr(cls, attr, base)
    return res


# ———————————————————— production verification (repository integrator, visibility audit rule) ————————————————————
def _prod_one(args):
    """One endpoint-corner trajectory with the repository integrator: every non-zero segment whose window
    [start+1, end+16] lies inside the horizon is removed in turn; peak per-body readout difference over the window."""
    name, row, i, seed, horizon, mult = args
    global EDGE
    cls = type(core.model(name)); attr = "G0" if name == "projectile" else "F0"
    if not hasattr(cls, "_base_gain"):
        cls._base_gain = getattr(cls, attr)
    setattr(cls, attr, cls._base_gain*mult)
    m = core.model(name); model = scene_model(name)
    S.SYSTEMS_V14[name] = row
    EDGE = 0.
    p = model.draw_params(LN.rng(seed, i, 16), model.corner)
    st = m.setup(int(p["tid"]), params={c: p[c] for c in m.COEFS})
    q0 = m.start(st)[1]
    sc = S.generate(name, LN.rng(seed, i, 1), horizon, version="v14")
    U = sc.u
    X = np.asarray(m.advance(q0, U, st, 0, horizon))
    n = m.n_of(st)
    pos = lambda Y: Y[:, :2*n].reshape(len(Y), n, 2)          # noqa: E731
    out = []
    for s in sc.segments:
        if not any(s.value) or s.end+LN.AFTER > horizon:
            continue
        U2 = U.copy(); U2[s.start:s.end] = 0.
        X2 = np.asarray(m.advance(q0, U2, st, 0, horizon))
        d = np.linalg.norm(pos(X)[s.start+1:s.end+LN.AFTER+1]-pos(X2)[s.start+1:s.end+LN.AFTER+1], axis=-1).max()
        out.append((int(s.end-s.start), float(np.hypot(*s.value)), float(d)))
    return out


def verify_production(name: str, row: S.SystemSchedule, sigma: float, n: int = 300, seed: int = 5200, procs: int = 2,
                      horizon: int = S.HORIZON, mult: float = 1.) -> dict:
    """Fresh-seed endpoint-corner check with the production model; -> per length: count, failures (< 3 sigma), worst."""
    from multiprocessing import Pool
    with Pool(procs) as pool:
        rows = pool.map(_prod_one, [(name, row, i, seed, horizon, mult) for i in range(n)])
    segs = [r for rr in rows for r in rr]
    by = {}
    for L, a, d in segs:
        b = by.setdefault(L, {"n": 0, "fail": 0, "min_px": 1e9})
        b["n"] += 1; b["fail"] += int(d < LN.SEG_K*sigma); b["min_px"] = min(b["min_px"], d)
    tf = sum(any(d < LN.SEG_K*sigma for _, _, d in rr) for rr in rows)
    return {"n_segments": len(segs), "fail": sum(b["fail"] for b in by.values()), "by_length": dict(sorted(by.items())),
            "n_traj": n, "traj_with_fail": int(tf)}


def final_row(name: str, sweep_entry: dict, sigma: float = 1.21, margin: float = 1.2, u_hi: float = .5,
              bumped: dict | None = None) -> S.SystemSchedule:
    """The row from a sweep entry under the final V14-core rule: raw 100 % floor x margin, rounded up to 0.01, lengths over
    u_hi dropped; `bumped` {L: floor} overrides lengths raised after a failed production check."""
    raw = sweep_entry["cal"][str(sigma)]["raw"]
    fin = {}
    for L in LENGTHS:
        v = raw.get(str(L))
        if v is not None and v*margin <= u_hi+1e-12:
            fin[L] = math.ceil(v*margin*100-1e-9)/100
    fin.update(bumped or {})
    fl = floors({str(L): fin.get(L) for L in LENGTHS})
    return build_row(name, fl, tuple(sweep_entry["settle_range"]))


# ———————————————————— post-generation acceptance (Jerry 2026-12-17 16:03 UTC; learnability.generate_accepted) ————————————
def wall_reason(name: str):
    """exempt callable for LN.AcceptRule: labels a failing segment "wall" when a body is within WALL_NEAR px of a wall at the
    push start (the label is reported only; exempt_rejects stays True, so wall-blocked trajectories are rejected too)."""
    rad = core.model(name).RADIUS

    def why(model, P_i, X_i, U_i, start, end):
        pos = np.asarray(model.positions(np.asarray(X_i)[start]))
        return "wall" if ((pos < rad+WALL_NEAR) | (pos > BOX-rad-WALL_NEAR)).any() else None
    return why


def accept_rates(name: str, out_path, n: int = 2000, seed: int = 9100) -> dict:
    """Reject share of learnability.generate_accepted for the registered v1.4 row, training box and end-point corner
    (EDGE = 0), batched model, sigma = LN.SIGMA_PX. Written after each box."""
    global EDGE
    model = scene_model(name)
    out_path = Path(out_path); res = json.loads(out_path.read_text()) if out_path.exists() else {}
    rule = LN.AcceptRule(exempt=wall_reason(name))
    old = EDGE
    try:
        for box, corner in (("train", None), ("end_point_corner", model.corner)):
            EDGE = 0. if corner is not None else old
            t = time.time()
            R = LN.generate_accepted(model, n, rule, seed=seed, corner=corner, schedule_system=name)
            a = R["acceptance"]
            res[box] = a
            out_path.write_text(json.dumps(res, indent=1, default=str))
            print(name, box, a["rejected"], "/", a["generated"], round(a["reject_share"], 4), "alarm" if a["alarm"] else "",
                  round(time.time()-t), "s", flush=True)
    finally:
        EDGE = old
    return res

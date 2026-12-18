"""Dataset revision v1.3 dry run, main scenes (double well, pendulum): batched simulators and the S1 / S2 / S4 / S6 / event tallies
(redesign draft r10 §3, §4b, §6, §8). Simulation only: no encoding, no training.

The batched integrators copy the repository's equations and step sizes (systems.DoubleWell.vfield + System.wall with 128 RK4
substeps per 0.25 s tick; second_order.Pendulum.field with 50 RK4 substeps and the zero-action pre-run tick -1); the test
`check_against_repository()` compares them with the repository code on a few trajectories (max abs difference reported).

Double well (r10 §8.4c, Jerry 2026-12-17 01:04 UTC): drive training range [3, 12] (old [1, 4]); other PRAND ranges unchanged.
Pixels: 48 px per unit (systems.DoubleWell.SCALE); pendulum bob position = 80 px * (sin th, -cos th).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import schedule as S  # noqa: E402

PERIOD = .25
F_PX = 2.3                       # readout noise per coordinate (px), f in r10 §6
DW_SCALE, DW_WALL, DW_BOUND = 48., 2.3, 2.6
PEND_ROD, PEND_K = 80., 4.

# PRAND training ranges (variants.PRAND), double well drive replaced by [3, 12]; (lo, hi, log)
DW_RANGES = {"a1": (.6, 1.6, True), "a3": (.6, 1.6, True), "k_y": (.4, 2.5, True), "coupling": (0., .4, False),
             "tilt": (-.2, .2, False), "drive": (3., 12., True)}
DW_COMBOS = ((("a1", "hi"), ("a3", "lo")), (("coupling", "hi"), ("tilt", "hi")))
PEND_RANGES = {"g_over_l": (5., 13., True), "damping": (0., .6, False), "drive": (.5, 2., True)}
PEND_COMBOS = ((("g_over_l", "hi"), ("damping", "lo")),)


def _rng(*entropy):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(entropy))))


def draw_params(ranges, combos, g, drive=None):
    names = tuple(ranges)
    while True:
        q = g.random(len(names))
        if not any(all((q[names.index(n)] >= .75) if s == "hi" else (q[names.index(n)] < .25) for n, s in c) for c in combos):
            break
    out = {}
    for n, x in zip(names, q):
        lo, hi, log = ranges[n]
        if n == "drive" and drive is not None:
            lo, hi = drive
        out[n] = float(math.exp(math.log(lo)+(math.log(hi)-math.log(lo))*x)) if log else float(lo+(hi-lo)*x)
    return out


# ———————————————————— double well (first order) ————————————————————
def dw_field(q, u, P):
    """q [N,2], u [N,2], P dict of [N] arrays → dq/dt [N,2] (vfield + soft wall)."""
    x, y = q[:, 0], q[:, 1]
    f = np.stack((P["a1"]*x-P["a3"]*x**3-P["coupling"]*y+P["tilt"]+P["drive"]*u[:, 0],
                  -P["k_y"]*y-P["coupling"]*x+P["drive"]*u[:, 1]), -1)
    return f-20.*np.sign(q)*np.maximum(np.abs(q)-DW_WALL, 0.)


def dw_tick(q, u, P, n=128):
    h = PERIOD/n
    for _ in range(n):
        k1 = dw_field(q, u, P); k2 = dw_field(q+h*k1/2, u, P)
        k3 = dw_field(q+h*k2/2, u, P); k4 = dw_field(q+h*k3, u, P)
        q = q+h*(k1+2*k2+2*k3+k4)/6
    return q


def dw_initial(g):
    """simulation.initial_state's distribution: |x| ~ U[0.05, 1.5] with a random sign, y ~ U[-1.5, 1.5]."""
    x = g.uniform(.05, 1.5)*(1. if g.random() < .5 else -1.)
    return np.array([x, g.uniform(-1.5, 1.5)])


# ———————————————————— pendulum (second order, pair encoded) ————————————————————
def pend_field(q, u, P):
    th, om = q[:, 0], q[:, 1]
    k = PEND_K*P["drive"]
    return np.stack((om, -P["g_over_l"]*np.sin(th)-P["damping"]*om+k*(u[:, 0]*np.cos(th)+u[:, 1]*np.sin(th))), -1)


def pend_tick(q, u, P, n=50):
    h = PERIOD/n
    for _ in range(n):
        k1 = pend_field(q, u, P); k2 = pend_field(q+h*k1/2, u, P)
        k3 = pend_field(q+h*k2/2, u, P); k4 = pend_field(q+h*k3, u, P)
        q = q+h*(k1+2*k2+2*k3+k4)/6
    return q


def pend_initial(g):
    return np.array([g.uniform(-math.pi, math.pi), g.uniform(-3., 3.)])


# S8 decision 1 option C for the pendulum (variants._PRAND_V13_OPTIONS["C"], V13_FIXED): pass as build(..., pend=PEND_C)
PEND_C = {"g_over_l": (.5, 1.3), "drive": (.1, .4), "init_angle": .6, "init_rate": .5}


def config(scene, drive=None, pend=None):
    """The parameter / initial-value configuration a dry-run result was made with (DSET3-fix3/4, Codex DSET3-fix2 P2 and
    DSET3-fix3 P2): the gate tool only accepts evidence whose configuration matches the S8 decision-1 option it is asked about."""
    if scene == "double_well":
        lo, hi, _ = DW_RANGES["drive"]
        return {"drive": [float(x) for x in (drive if drive is not None else (lo, hi))]}
    pend = pend or {}
    g = pend.get("g_over_l", PEND_RANGES["g_over_l"][:2])
    d = drive if drive is not None else pend.get("drive", PEND_RANGES["drive"][:2])
    return {"g_over_l": [float(g[0]), float(g[1])], "drive": [float(d[0]), float(d[1])],
            "init_angle": float(pend.get("init_angle", math.pi)), "init_rate": float(pend.get("init_rate", 3.))}


SCENES = {
    "double_well": {"tick": dw_tick, "initial": dw_initial, "ranges": DW_RANGES, "combos": DW_COMBOS, "pair": False},
    "pendulum": {"tick": pend_tick, "initial": pend_initial, "ranges": PEND_RANGES, "combos": PEND_COMBOS, "pair": True},
}


def pixels(scene, states):
    """states [..., 2] → readout positions in px [..., 2]."""
    if scene == "double_well":
        return DW_SCALE*states
    th = states[..., 0]
    return PEND_ROD*np.stack((np.sin(th), -np.cos(th)), -1)


def stack_params(plist):
    return {k: np.array([p[k] for p in plist]) for k in plist[0]}


def simulate(scene, q0, U, P, start=0):
    """q0 [N,2] state at tick `start`, U [N,H,2] → states [N, H-start+1, 2] (ticks start..H)."""
    tick = SCENES[scene]["tick"]
    out = [q0]; q = q0
    for t in range(start, U.shape[1]):
        q = tick(q, U[:, t], P); out.append(q)
    return np.stack(out, 1)


def v6_schedule(g, horizon=64):
    """The old schedule (simulation.sample_controls): segment lengths 1/4/8, 20 % zero, else U[-0.5, 0.5]^2, cut at the horizon."""
    segs, t = [], 0
    while t < horizon:
        L = int(g.choice((1, 4, 8)))
        v = np.zeros(2) if g.random() < .2 else g.uniform(-.5, .5, 2)
        segs.append(S.Segment(t, min(t+L, horizon), t+L, "push" if v.any() else "release", tuple(float(x) for x in v),
                              0 if v.any() else None))
        t += L
    return S.Schedule("v6", horizon, segs)


def build(scene, ids, drive=None, base=30000, old=False, pend=None):
    """Dry-run trajectories (ids are offsets into the dry-run block; entropy [7, 1013, scene, id, stream]). old=True: the v6
    schedule on the same initial values and coefficients (side-by-side comparison). pend: pendulum overrides (g_over_l and
    drive ranges, init_angle / init_rate bounds), e.g. PEND_C; same draws, only the ranges change."""
    sid = {"double_well": 0, "pendulum": 7}[scene]
    spec = SCENES[scene]
    ranges, initial = spec["ranges"], spec["initial"]
    if pend:
        assert scene == "pendulum"
        ranges = {**ranges, **{k: (*pend[k], ranges[k][2]) for k in ("g_over_l", "drive") if k in pend}}
        a, w = pend.get("init_angle", math.pi), pend.get("init_rate", 3.)
        initial = lambda g: np.array([g.uniform(-a, a), g.uniform(-w, w)])   # noqa: E731
    plist, q0, sched = [], [], []
    for i in ids:
        plist.append(draw_params(ranges, spec["combos"], _rng(7, 1013, sid, base+i, 16), drive))
        q0.append(initial(_rng(7, 1013, sid, base+i, 0)))
        g1 = _rng(7, 1013, sid, base+i, 1)
        sched.append(v6_schedule(g1) if old else S.generate(scene, g1))
    P = stack_params(plist)
    U = np.stack([s.u for s in sched])
    q0 = np.stack(q0)
    if spec["pair"]:                                   # t = -1 drawn, one zero-action pre-run tick to t = 0
        q0 = spec["tick"](q0, np.zeros_like(q0), P)
    X = simulate(scene, q0, U, P)
    return {"P": P, "plist": plist, "U": U, "X": X, "sched": sched}


# ———————————————————— gates ————————————————————
def _step_px(scene, X):
    """Per-tick readout displacement [N, H] in px."""
    p = pixels(scene, X)
    return np.linalg.norm(np.diff(p, axis=1), axis=-1)


def s6(scene, R):
    """S6: 95th percentile of the single-tick displacement, per protocol class (and overall); T = 1 displacement at the starts."""
    d = _step_px(scene, R["X"])
    cls = np.array([s.cls for s in R["sched"]])
    out = {"overall_p95": float(np.percentile(d, 95)), "overall_max": float(d.max()), "line": 16.}
    out["per_class_p95"] = {c: float(np.percentile(d[cls == c], 95)) for c in S.CLASSES if (cls == c).any()}
    t1 = d[:, list(S.STARTS)]                                  # x_s -> x_{s+1}
    out["T1_displacement_median_px"] = float(np.median(t1))
    out["T1_share_above_noise"] = float(np.mean(t1 > F_PX))
    out["T1_share_above_2noise"] = float(np.mean(t1 > 2*F_PX))
    return out


def s2(R):
    """S2: A, B, E contexts with a non-zero push and a zero action (>= 70 %); A0 start 32: >= 16 ticks of constant push (= 100 %)."""
    out = {}
    for c in ("A", "B", "E", "A0"):
        idx = [i for i, s in enumerate(R["sched"]) if s.cls == c]
        if not idx:
            continue
        U = R["U"]
        if c == "A0":
            ok = [S.longest_constant_push(U[i], 0, 32) >= 16 for i in idx]
            out[c] = {"start32_constant16": float(np.mean(ok)), "n": len(idx)}
            ok2 = [S.context_has_push_and_rest(U[i], s) for i in idx for s in S.STARTS[1:]]
            out[c]["other_starts_push_and_rest"] = float(np.mean(ok2))
        else:
            ok = [S.context_has_push_and_rest(U[i], s) for i in idx for s in S.STARTS]
            out[c] = {"push_and_rest": float(np.mean(ok)), "n": len(idx)}
    elig = [S.response_window_eligible(R["U"][i], s, R["sched"][i].cls) for i in range(len(R["sched"])) for s in S.STARTS]
    out["response_eligible_windows"] = float(np.mean(elig))
    return out


def _segments(R, phases=("push", "a0_push")):
    for i, s in enumerate(R["sched"]):
        if s.cls not in ("A", "A0", "v6"):
            continue
        for seg in s.segments:
            if seg.phase in phases and seg.end > seg.start:
                yield i, seg


def _relax(scene, q, u, P, ticks=100):
    tick = SCENES[scene]["tick"]
    for _ in range(ticks):
        q = tick(q, u, P, 16) if scene == "double_well" else tick(q, u, P)
    return q


def _sub(P, idx):
    return {k: v[idx] for k, v in P.items()}


def s1(scene, R):
    """S1 push completeness on A / A0 push segments (r10 §6 S1). Double well: position difference at the segment end versus the
    in-well equilibrium shift under the same push; super-threshold pushes ('crossing') reported apart. Pendulum: RMS of the angle
    difference over the last half small-angle period of the segment, L >= half period and RMS >= 0.086 rad; weak if the static
    deflection K drive |u| / (g/l) < 0.086 rad."""
    rows = list(_segments(R))
    idx = np.array([i for i, _ in rows]); a = np.array([s.start for _, s in rows]); b = np.array([s.end for _, s in rows])
    val = np.array([s.value for _, s in rows]); trunc = np.array([s.truncated for _, s in rows])
    P = _sub(R["P"], idx)
    q0 = R["X"][idx, a]
    L = b-a
    tick = SCENES[scene]["tick"]
    # both branches tick by tick to the longest segment end (batched over segments, push held throughout); each segment only reads
    # indices <= its own L, so the ticks after its end never enter its numbers (Codex DSET3-fix5 note)
    qa, qb = q0.copy(), q0.copy()
    zero = np.zeros_like(val)
    traj_a, traj_b = [qa], [qb]
    for k in range(int(L.max())):
        qa = tick(qa, val, P); qb = tick(qb, zero, P)
        traj_a.append(qa); traj_b.append(qb)
    TA, TB = np.stack(traj_a, 1), np.stack(traj_b, 1)              # [M, Lmax+1, 2]
    n = len(rows)
    cat = np.empty(n, dtype=object); passed = np.zeros(n, bool); ratio = np.full(n, np.nan)
    if scene == "double_well":
        q_rest = _relax(scene, q0, zero, P)
        q_push = _relax(scene, q_rest, val, P)
        well = np.sign(q_rest[:, 0])
        ref = np.linalg.norm(DW_SCALE*(q_push-q_rest), axis=-1)
        end = np.linalg.norm(DW_SCALE*(TA[np.arange(n), L]-TB[np.arange(n), L]), axis=-1)
        ratio = end/np.maximum(ref, 1e-12)
        for m in range(n):
            if np.sign(q_push[m, 0]) != well[m]:
                cat[m] = "crossing"
            elif ref[m] < 3*F_PX:
                cat[m] = "weak"
            elif np.sign(val[m, 0]) == -well[m]:
                cat[m] = "in_well_inward"
            else:
                cat[m] = "in_well_outward"
            passed[m] = ratio[m] >= .8
    else:
        gl, k = P["g_over_l"], PEND_K*P["drive"]
        half = math.pi/np.sqrt(gl)/PERIOD                             # ticks
        static = k*np.hypot(*val.T)/gl
        for m in range(n):
            w = int(math.ceil(half[m]))
            lo = max(1, L[m]-w+1)
            d = TA[m, lo:L[m]+1, 0]-TB[m, lo:L[m]+1, 0]
            rms = float(np.sqrt(np.mean(d**2)))
            ratio[m] = rms
            if static[m] < .086:
                cat[m] = "weak"
            else:
                cat[m] = "oscillatory"
            passed[m] = L[m] >= half[m] and rms >= .086
        # candidate rule for the slow small pendulum (S8 decision 1 = C; pendulum S1 card, option A): the counterfactual angle
        # difference at the push-segment end >= 0.086 rad (3f at the 80 px rod), no half-period requirement; same denominator
        end_d = np.abs(TA[np.arange(n), L, 0]-TB[np.arange(n), L, 0])
    cls = np.array([R["sched"][i].cls for i in idx])
    out = {"n_segments": n, "truncated_share": float(trunc.mean())}
    denom = np.array([c not in ("weak", "crossing") for c in cat]) & ~trunc
    if scene == "pendulum":
        out["pass_rate_in_denominator_end_3f"] = float((end_d[denom] >= .086).mean()) if denom.any() else float("nan")
        out["share_at_least_half_period"] = float((L[denom] >= half[denom]).mean()) if denom.any() else float("nan")
    out["category_share"] = {c: float(np.mean(cat == c)) for c in sorted(set(cat))}
    out["denominator_share"] = float(denom.mean())
    out["pass_rate_in_denominator"] = float(passed[denom].mean()) if denom.any() else float("nan")
    out["pass_rate_by_class"] = {c: float(passed[denom & (cls == c)].mean()) for c in ("A", "A0", "v6") if (denom & (cls == c)).any()}
    out["pass_rate_truncated"] = float(passed[trunc].mean()) if trunc.any() else float("nan")
    out["pass_rate_by_category"] = {c: float(passed[cat == c].mean()) for c in sorted(set(cat))}
    out["pass_rate_by_length"] = {int(l): float(passed[denom & (L == l)].mean()) for l in sorted(set(L)) if (denom & (L == l)).any()}
    out["ratio_median"] = float(np.nanmedian(ratio[denom])) if denom.any() else float("nan")
    out["line"] = "denominator >= 50 % of A/A0 push segments, pass >= 80 %"
    out["_rows"] = {"traj": idx, "start": a, "L": L, "cat": cat, "passed": passed, "ratio": ratio}
    return out


def action_bank(scene, n=1000, base=13000):
    """Intervention action bank (r10 §4b item 2): n full-length schedules, classes in the registered proportions (stratified),
    seeds disjoint from every other block. → (U [n, 64, 2], classes, sha256)."""
    import hashlib
    w = S.schedule_of(scene).weights
    counts = np.floor(np.array(w)*n).astype(int)
    counts[np.argmax(w)] += n-counts.sum()
    sid = {"double_well": 0, "pendulum": 7}.get(scene, 99)
    U, cls, k = [], [], 0
    for c, m in zip(S.CLASSES, counts):
        for _ in range(m):
            sc = S.generate(scene, _rng(7, 1013, sid, base+k, 1), cls=c); k += 1
            U.append(sc.u); cls.append(c)
    U = np.stack(U)
    return U, np.array(cls), hashlib.sha256(np.ascontiguousarray(U).tobytes()).hexdigest()


def s4(scene, R, T=8):
    """S4: share of windows whose T-step position under a donor action from the bank differs by >= 3f from the true actions
    (Q-cf effect), per protocol class. Donor: bank trajectory (id * 7 + start) mod 1000 whose window differs from the own one."""
    Ub, _, _ = action_bank(scene)
    N = R["U"].shape[0]
    rows = []
    for i in range(N):
        for s in S.STARTS:
            if s+T > 64:
                continue
            k = (i*7+s) % len(Ub)
            # DSET3-fix1 (Codex DSET3 P2-3): the donor is any bank window that differs from the own one (zero windows
            # included, as in the registered bank); r10 §6 S4 asks for a non-zero counterfactual branch only when the own
            # window is all zero (class C and release phases)
            own_zero = not R["U"][i, s:s+T].any()
            while np.array_equal(Ub[k, s:s+T], R["U"][i, s:s+T]) or (own_zero and not Ub[k, s:s+T].any()):
                k = (k+1) % len(Ub)
            rows.append((i, s, k))
    idx = np.array([r[0] for r in rows]); st = np.array([r[1] for r in rows]); dk = np.array([r[2] for r in rows])
    P = _sub(R["P"], idx)
    q0 = R["X"][idx, st]
    tick = SCENES[scene]["tick"]
    qa, qb = q0.copy(), q0.copy()
    for k in range(T):
        qa = tick(qa, R["U"][idx, st+k], P); qb = tick(qb, Ub[dk, st+k], P)
    eff = np.linalg.norm(pixels(scene, qa)-pixels(scene, qb), axis=-1)
    cls = np.array([R["sched"][i].cls for i in idx])
    ok = eff >= 3*F_PX
    if (cls == "v6").all():
        return {"share_effect_ge_3f": float(ok.mean()), "effect_median_px": float(np.median(eff))}
    return {"share_effect_ge_3f": float(ok.mean()), "by_class": {c: float(ok[cls == c].mean()) for c in S.CLASSES if (cls == c).any()},
            "effect_median_px": float(np.median(eff)), "line": ">= 50 % per system and class"}


def dw_crossings(R):
    """Well crossings with hysteresis (label switches when x passes +-0.5 x_well, x_well = sqrt(a1 / a3)); counts in the
    prediction windows (T = 8 at all five starts, T = 16 at 32/38/44)."""
    X, P = R["X"], R["P"]
    xw = np.sqrt(P["a1"]/P["a3"])[:, None]
    x = X[:, :, 0]
    lab = np.zeros(x.shape, int)
    cur = np.where(x[:, 0] >= 0, 1, -1)
    for t in range(x.shape[1]):
        cur = np.where(x[:, t] > .5*xw[:, 0], 1, np.where(x[:, t] < -.5*xw[:, 0], -1, cur))
        lab[:, t] = cur
    sw = (np.diff(lab, axis=1) != 0)                                # sw[:, t]: switch between tick t and t+1
    res = {"crossings_per_trajectory_mean": float(sw.sum(1).mean()), "trajectories_with_any_crossing": int((sw.sum(1) > 0).sum())}
    for T, starts in ((8, S.STARTS), (16, (32, 38, 44))):
        inwin = np.zeros(len(x), bool)
        nwin = 0; nwin_cross = 0
        for s in starts:
            c = sw[:, s:s+T].any(1); inwin |= c; nwin += len(c); nwin_cross += int(c.sum())
        res[f"T{T}_trajectories_with_crossing_in_window"] = int(inwin.sum())
        res[f"T{T}_window_share_with_crossing"] = nwin_cross/nwin
    out_of_domain = np.abs(X).max(axis=(1, 2)) > DW_BOUND
    res["trajectories_leaving_domain_2.6"] = int(out_of_domain.sum())
    res["trajectories_in_soft_wall_2.3"] = int((np.abs(X).max(axis=(1, 2)) > DW_WALL).sum())
    res["line"] = ">= 200 independent trajectories with a crossing in a prediction window (certification set of 2000)"
    return res


def free_segments(R):
    """C class (free evolution) trajectories: >= 200 needed for the pendulum (r10 §4 event minimums)."""
    return {"C_trajectories": int(sum(s.cls == "C" for s in R["sched"]))}


def check_against_repository(scene, n=3):
    """Max abs difference between these batched integrators and the repository code on n trajectories (fixed params)."""
    from po_jepa import second_order, systems, variants
    g = _rng(5, 5)
    worst = 0.
    for _ in range(n):
        spec = SCENES[scene]
        p = draw_params(spec["ranges"], spec["combos"], g, (1., 4.) if scene == "double_well" else None)
        sc = S.generate(scene, g)
        q0 = spec["initial"](g)
        P = stack_params([p])
        if scene == "double_well":
            sysm = systems.REGISTRY["double_well"]; vr = variants.Variant(params=tuple(sorted(p.items())))
            q = q0.copy(); ref = [q]; h = PERIOD/128
            f = lambda x, ut: sysm.vfield(x, ut, vr)+sysm.wall(x)
            for t in range(64):
                for _ in range(128):
                    k1 = f(q, sc.u[t]); k2 = f(q+h*k1/2, sc.u[t]); k3 = f(q+h*k2/2, sc.u[t]); k4 = f(q+h*k3, sc.u[t])
                    q = q+h*(k1+2*k2+2*k3+k4)/6
                ref.append(q)
            mine = simulate(scene, q0[None], sc.u[None], P)[0]
        else:
            pm = second_order.Pendulum()
            ref = [q0]; q = q0
            for t in range(64):
                q = pm.tick(q, sc.u[t], p); ref.append(q)
            mine = simulate(scene, q0[None], sc.u[None], P)[0]
        worst = max(worst, float(np.abs(np.stack(ref)-mine).max()))
    return worst


def s6_bins(scene, R, bins=3):
    """S6 per parameter tercile (each declared coefficient) x class: 95th percentile per cell and the worst cell; cells need
    >= 50 windows from >= 20 trajectories (here a window = one tick step)."""
    d = _step_px(scene, R["X"])
    cls = np.array([s.cls for s in R["sched"]])
    worst = (0., None); n_cells = 0; n_fail = 0
    for name, v in R["P"].items():
        q = np.quantile(v, np.linspace(0, 1, bins+1))
        lab = np.clip(np.searchsorted(q, v, side="right")-1, 0, bins-1)
        for b in range(bins):
            for c in set(cls):
                m = (lab == b) & (cls == c)
                if m.sum() < 20:
                    continue
                p95 = float(np.percentile(d[m], 95)); n_cells += 1; n_fail += p95 > 16.
                if p95 > worst[0]:
                    worst = (p95, f"{name} tercile {b}, class {c}")
    return {"cells": n_cells, "cells_over_16px": int(n_fail), "worst_p95": worst[0], "worst_cell": worst[1]}

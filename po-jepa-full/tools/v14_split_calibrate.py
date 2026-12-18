"""V14-split: amplitude floors u_min(L), settle and the v1.4 checks of the five scenes split off forced_bodies, with V14-core's
physlaw.learnability (calibrate_u_min / settle_times / segment_check / exam_windows / step_displacement). Simulation only.

Scene models for learnability: the vectorised one-puck integrator of tools/v14_split_design_scan.py (checked against the
production event-driven model by integrator_check(): pushes that keep the puck off the walls, max position difference
INTEGRATOR_TOL px over 24 ticks at 64 steps per tick; a run stops if it is exceeded), the pushed puck alone
(no walls, no other pucks: in the multi-puck scenes the floors and responses are those of one puck; collisions are rare and
flagged). Two families: "tilt" (kinematics, a = G0 u) and "push" (newton, a = F0 u / m0).

Weakest corner (self-decided, stricter than learnability.draw_box): the worst 10 % of each coefficient's training range at the
same time (largest drag, largest kinetic friction, largest static/kinetic ratio, newton: largest mass), without the held-out
combination rejection, so the combination test pieces (which sit in that corner) are covered too.

Usage: python tools/v14_split_calibrate.py OUT_DIR CONFIG [sigma ...]         calibrate -> OUT_DIR/calibration_CONFIG.json
       python tools/v14_split_calibrate.py check OUT_DIR CONFIG [sigma ...]   v1.4 rows of that calibration and their checks
                                                                              -> OUT_DIR/checks_CONFIG.json
CONFIG: a key of textbook_m2.CONFIGS. Rows (self-decided): the forced_bodies weights and lengths (A 8–16, A0 16–32, rest 6–12),
floors per length from the calibration (a length without a floor is dropped; a class with no length left gives its weight to
A, as dset_v14_core.build_row), E rests settle = 6–12 ticks after every push (provisional; settle_times is reported, see the
segment notes: a puck without dissipation never "settles", its displacement difference keeps growing).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from po_jepa.physlaw import learnability as LN, schedule as S, textbook_m2 as T  # noqa: E402

STEPS = 64
LENGTHS = list(range(1, 17))+[24, 32]


def _step(q, u, P, gain_of):
    """One tick of x'' = a_ext - gamma v - mu v_hat (moving), stuck while v = 0 and |a_ext| <= ratio mu. q [N, 4] = x, y, vx, vy."""
    h = 1./STEPS
    x = q[:, :2].copy(); v = q[:, 2:].copy()
    a_e = gain_of(P)[:, None]*u
    gam, mu = P["gamma"], P["mu"]; mus = mu*P["ratio"]
    ae = np.hypot(*a_e.T)
    for _ in range(STEPS):
        s = np.hypot(*v.T)
        moving = s > 0
        vh = np.where(moving[:, None], v/np.maximum(s, 1e-300)[:, None], 0.)
        start = ~moving & (ae > mus)
        dirn = np.where(start[:, None], a_e/np.maximum(ae, 1e-300)[:, None], vh)
        a = np.where((moving | start)[:, None], a_e-gam[:, None]*v-mu[:, None]*dirn, 0.)
        v_new = v+h*a
        v_new[moving & ((v_new*v).sum(-1) <= 0.)] = 0.
        x = x+h*.5*(v+v_new); v = v_new
    return np.concatenate((x, v), 1)


INTEGRATOR_TOL = .1   # px


def integrator_check(n: int = 24, seed: int = 4117) -> dict:
    """_step against the production model (textbook_m2, event-driven RK4), single puck, random coefficients, initial speed and a
    push of 1-16 ticks at tick 3, ticks 0..24. Cases where either path comes within RADIUS + 3 px of a wall are skipped
    (the vectorised model has no walls; Codex V14-split P2). -> {"max_abs_px", "checked", "skipped_wall"}; raises above
    INTEGRATOR_TOL."""
    worst, done, skip = 0., 0, 0
    g = np.random.default_rng([1703, seed])
    for k in range(n):
        for name, fam in (("tilt_single_puck", "tilt"), ("push_single_puck", "push")):
            m = T.MODELS[name]
            p = {"gamma": float(g.uniform(0, .2)), "mu": float(g.uniform(0, .15)), "ratio": float(g.uniform(1, 1.5)),
                 "m0": float(g.uniform(.5, 2))}
            st = m.setup(30500+k, params=p, at_rest=False)
            u = np.zeros((64, 2)); L = int(g.integers(1, 17)); u[3:3+L] = g.uniform(-.5, .5, 2)
            X = m.trajectory(st, u)[1:26]                     # ticks 0..24
            gain = (lambda P: np.full(1, m.G0)) if fam == "tilt" else (lambda P: m.F0/P["m0"])
            P = {c: np.array([v]) for c, v in p.items()}
            q = X[:1, :4].copy(); xs = [q[0, :2]]
            for t in range(24):
                q = _step(q, u[t][None], P, gain); xs.append(q[0, :2])
            xs = np.array(xs)
            if (np.minimum(np.concatenate((X[:, :2], xs)), T.BOX-np.concatenate((X[:, :2], xs))) < m.RADIUS+3.).any():
                skip += 1                                     # either path near a wall (a bounce falls between ticks)
                continue
            worst = max(worst, float(np.abs(xs-X[:, :2]).max())); done += 1
    if worst > INTEGRATOR_TOL:
        raise RuntimeError(f"vectorised integrator differs from production by {worst:.3f} px (> {INTEGRATOR_TOL})")
    return {"max_abs_px": worst, "checked": done, "skipped_wall": skip}


def scene_model(family: str, cfg: dict, endpoint: bool = False) -> LN.SceneModel:
    G0, F0 = cfg["G0"], cfg["F0"]
    if family == "tilt":
        gain_of = lambda P: np.full(len(P["mu"]), G0)          # noqa: E731
        name = "tilt_single_puck"
    else:
        gain_of = lambda P: F0/P["m0"]                         # noqa: E731
        name = "push_single_puck"
    box = {"gamma": (0., cfg["gamma_hi"], .3), "mu": (0., cfg["mu_hi"], .4), "ratio": (1., 1.5, 0.), "m0": (MASS_LO, 2., 0.)}

    def draw_params(g, corner=None):
        q = g.random(len(box)); z = g.random(len(box))
        out = {}
        for j, (k, (lo, hi, pz)) in enumerate(box.items()):
            if corner and k in corner:
                qq = {"end": 1., "hi": 1.-.1*q[j], "lo": .1*q[j]}[corner[k]]
                zero = False
            else:
                qq, zero = q[j], z[j] < pz
            if k == "m0":
                out[k] = math.exp(math.log(lo)+(math.log(hi)-math.log(lo))*qq)
            else:
                out[k] = 0. if zero else lo+(hi-lo)*qq
        return out

    def initial(g, p):
        sp = g.uniform(0., T.ForcedBodies.SPEED_MAX); an = g.uniform(0., 2*math.pi)
        return np.array([128., 128., sp*math.cos(an), sp*math.sin(an)])

    # endpoint (Jerry 2026-12-17 15:22 UTC, visibility audit section 2 item 1): every coefficient exactly at its training maximum
    side = "end" if endpoint else "hi"
    corner = {"gamma": side, "mu": side, "ratio": side} | ({"m0": side} if family == "push" else {})
    return LN.SceneModel(name, lambda q, u, P: _step(q, u, P, gain_of), lambda q: q[..., None, :2], draw_params, initial,
                         corner)


MASS_LO = .5          # training mass range [MASS_LO, 2] (log-uniform); a DG6 probe may lower the spread
SETTLE = (6, 12)
MARGIN = 1.2          # self-decided within the 1.1-1.2 range of the rule (C4 push B 4-tick pulses sat 0.04 px under 3 sigma before)
WEIGHTS = (.30, .20, .25, .10, 0., .15)


def build_row(fl: dict, no_c: bool = False) -> S.SystemSchedule:
    w = list(WEIGHTS)
    if no_c:
        w[0] += w[3]; w[3] = 0.
    lengths = {"A": range(8, 17), "A0": range(16, 33), "B": range(S.PULSE[0], S.PULSE[1]+1),
               "E": range(S.EXPLORE[0], S.EXPLORE[1]+1)}
    for c, Ls in lengths.items():
        if not any(L in fl for L in Ls):
            i = S.CLASSES.index(c)
            w[S.CLASSES.index("A")] += w[i]; w[i] = 0.
    return S.SystemSchedule(tuple(w), ("range", (8, 16)), SETTLE, (16, 32), threshold_grid=True, a0_rest_start=True,
                            settle=SETTLE, gap=SETTLE, amp=S.AmplitudeRule(fl))   # = schedule._puck_row (B gaps 6-12)


def static_floor(fam: str, cfg: dict, margin: float = 1.2) -> float:
    """textbook_m2.static_floor_of for a config (one-puck form): 1.2 x the largest ratio * mu * m / gain over the training corner
    (mu_hi, m 2) and the single extrapolations (mu 2 mu_hi; push: m 3)."""
    if fam == "tilt":
        need = 1.5*2*cfg["mu_hi"]/cfg["G0"]
    else:
        need = 1.5*max(2*cfg["mu_hi"]*2., cfg["mu_hi"]*3.)/cfg["F0"]
    return math.ceil(round(margin*need*100, 9))/100


def check(out, cfg_name, sigmas, n=1500, n_corner=1000, static=False, endpoint=False):
    import dset_v14_core as V
    cfg = T.CONFIGS[cfg_name]
    cal = json.loads((out/f"calibration_{cfg_name}.json").read_text())
    res = {"config": cfg_name, **cfg}
    for fam in ("tilt", "push"):
        m = scene_model(fam, cfg, endpoint)
        res[fam] = {}
        for sg in sigmas:
            fl = V.floors(cal[fam]["floors"][str(sg)])
            if static:                                       # Jerry 2026-12-17 14:18 UTC: every push moves the puck
                fl = {L: max(f, static_floor(fam, cfg)) for L, f in fl.items()}
            S.SYSTEMS_V14[m.name] = row = build_row(fl, cfg.get("no_C", False))
            bank = LN.action_bank(m.name)
            train = LN.trajectories(m, n, seed=8, schedule_system=m.name)
            corner = LN.trajectories(m, n_corner, corner=m.corner, seed=7, schedule_system=m.name)
            eff = {k: LN.segment_effects(m, R["P"], R["X"], R["U"], LN.segments_of(R["sched"], R["U"]))
                   for k, R in (("train", train), ("corner", corner))}
            res[fam][str(sg)] = {"floors": fl, "dropped_lengths": sorted(set(range(1, 33))-set(fl)), "weights": row.weights,
                                 "segments_corner": LN.segment_check(eff["corner"], sg),
                                 "segments_train": LN.segment_check(eff["train"], sg),
                                 "exam_train": LN.exam_windows(m, train, bank, sg),
                                 "exam_corner": LN.exam_windows(m, corner, bank, sg),
                                 "dg6_train": LN.step_displacement(m, train, V.READ_CAP_HINT)}
            r = res[fam][str(sg)]
            print(cfg_name, fam, sg, "seg corner", round(r["segments_corner"]["pass_full"], 3), r["segments_corner"]["worst_cell"],
                  "exam", {c: round(r["exam_train"][c].get("pass", float("nan")), 2)
                           for c in ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")}, "dg6 p99", round(r["dg6_train"]["p99"], 1),
                  flush=True)
            S.SYSTEMS_V14.pop(m.name)
    (out/f"checks_{cfg_name}.json").write_text(json.dumps(res, indent=1, default=str))


def main():
    if sys.argv[1] == "check":
        out = Path(sys.argv[2])
        args = [a for a in sys.argv[4:] if not a.startswith("--")]
        check(out, sys.argv[3], [float(s) for s in args] or [1., 2.3, 4.], static="--static" in sys.argv,
              endpoint="--endpoint" in sys.argv)
        return
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(pos[0]); out.mkdir(parents=True, exist_ok=True)
    cfg_name = pos[1]
    sigmas = [float(s) for s in pos[2:]] or [1., 2.3, 4.]
    # --endpoint: Jerry 2026-12-17 15:22 UTC rule (visibility audit section 2 item 1): endpoint corner, 100 % of the draws >= 3 sigma,
    # floor x MARGIN (rounded up to 0.01; a length whose floor x MARGIN exceeds u_hi 0.5 is dropped, listed under "capped")
    endpoint = "--endpoint" in flags
    target, margin = (1., MARGIN) if endpoint else (.95, 1.)
    cfg = T.CONFIGS[cfg_name]
    res = {"config": cfg_name, **cfg, "sigmas": sigmas, "endpoint": endpoint, "target": target, "margin": margin,
           "integrator_check": integrator_check()}
    for fam in ("tilt", "push"):
        m = scene_model(fam, cfg, endpoint)
        cal = LN.calibrate_u_min(m, LENGTHS, sigmas, n=1000, target=target, version="v13", schedule_system=m.name,
                                 margin=1.)          # raw floors; the margin is applied once, below (Codex V14-split P2)
        raw = {s: {L: v for L, v in cal[s].items() if not str(L).startswith("_")} for s in sigmas}
        withm = {s: {L: (None if v is None or margin*v > .5 else math.ceil(round(margin*v*100, 9))/100) for L, v in raw[s].items()}
                 for s in sigmas}
        res[fam] = {"floors": {str(s): {str(L): v for L, v in withm[s].items()} for s in sigmas},
                    "floors_before_margin": {str(s): {str(L): v for L, v in raw[s].items()} for s in sigmas},
                    "capped": {str(s): [L for L, v in raw[s].items() if v is not None and margin*v > .5] for s in sigmas},
                    "nonmonotone": {str(s): {str(L): v for L, v in cal[s].get("_nonmonotone", {}).items()} for s in sigmas},
                    "share_at_u_hi": {str(s): {str(L): v for L, v in cal[s]["_share_at_u_hi"].items()} for s in sigmas}}
        R = LN.trajectories(m, 600, version="v13", corner=None, seed=5, schedule_system=m.name)
        res[fam]["settle"] = {str(s): LN.settle_times(m, R, s) for s in sigmas}
        res[fam]["step"] = LN.step_displacement(m, R)
        print(fam, {s: res[fam]["floors"][str(s)] for s in ("2.3",) if s in res[fam]["floors"]}, flush=True)
    (out/f"calibration_{cfg_name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

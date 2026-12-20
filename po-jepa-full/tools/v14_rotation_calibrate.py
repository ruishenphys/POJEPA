"""V14-rotation: design scan, floor calibration, settle times and acceptance summary of the rotation system's two scenes
(physlaw.rotation_scenes: fixed_axis_wheel, rolling_incline). Every number comes from the production models (exact closed-form /
event-driven ticks), not from a batched copy.

  scan       motion statistics on training trajectories under the v1.4 row: per-tick step of the visible points (DG6 read cap),
             wheel angular speed (aliasing), incline stop impacts, slip shares and the window shares of the laws
  calibrate  per push length L (rule of Jerry 2026-12-17 14:18 / 15:22 UTC, as every v1.4 scene): on the end-point corner, from
             states of real corner trajectories at a random tick, an isolated push of length L (zero elsewhere) against no push;
             the smallest magnitude whose peak (largest visible-point difference over the push and AFTER ticks after it) reaches
             3 sigma, by bisection; floor = CAL_MARGIN x the largest of these over the draws (100 %), rounded up to 0.01; a length
             with a draw that no magnitude <= 0.5 makes visible, or whose floor exceeds 0.5, is dropped. Incline draws in
             whose push window a stop takes part (an impact, a contact or a departure with the push at 0.5 or without it) are
             counted apart as stop-blocked and not calibrated: there the response depends on the bounce timing and a cylinder
             pressed against the lower stop by gravity cannot be pushed further into it at any magnitude; the post-generation
             acceptance judges those segments and rejects the trajectory when one is invisible.
             (Self-chosen extension of the V14-new wall rule, which also required the body within 3 px of the wall at the push
             start: on the incline a cylinder 10 px from a stop at 2 px/tick bounces inside the push window, and resting on a
             stop a torque that would roll it into the stop is held by static friction.) This is a conditional calibration:
             "100 %" holds for the draws without a stop in the window, and the end-point corners are an assumption (mu_s
             changes the start state and the slip history, so the response is not monotonic in mu_s); see check.
  check      the registered floors on a log grid of mu_s (beta, m at their weak ends) and fresh draws: pass / stop (an end stop
             takes part at the floor magnitude itself) / fail (Codex V14-rotation P3).
  settle     t_line = ticks after the push end until the difference reaches 3 sigma (the projectile's measure: a push leaves a
             lasting speed difference, so the response never "settles"), magnitude 0.35, L in (1, 2, 4, 8, 16), training
             distribution; the settle range is its p75-p90 (self-chosen, the V14-new rule).
  accept     post-generation acceptance (physlaw.v14_dataset.accepted) on dataset ids, per mode, with the summary.

Usage: PYTHONPATH=src python tools/v14_rotation_calibrate.py {scan|calibrate|check|settle|accept} [--n N] [--out FILE]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from po_jepa.physlaw import core, learnability as LN, rotation_scenes as RS, schedule as S  # noqa: E402

SIGMA = S.V14_SIGMA
LINE = LN.SEG_K*SIGMA
AFTER = LN.AFTER
H = S.HORIZON
LENGTHS = tuple(range(1, 17))+(24, 32)
WALL_NEAR = 3.
CAL_IDS = 50000            # calibration trajectory ids (never dataset ids 0-1999, the certification block or extension ids)
CORNERS = {"fixed_axis_wheel": ({"I": RS.FixedAxisWheel.I_HI, "gamma": RS.FixedAxisWheel.GAMMA_HI},),
           # weakest push response: heaviest (m hi) and largest inertia factor (beta hi); mu_s at both ends (rolling at the high
           # end, slipping at the low end: the larger floor of the two is kept)
           "rolling_incline": ({"beta": RS.RollingIncline.BETA_HI, "m": RS.RollingIncline.M_HI, "mu_s": RS.RollingIncline.MU_HI},
                               {"beta": RS.RollingIncline.BETA_HI, "m": RS.RollingIncline.M_HI, "mu_s": RS.RollingIncline.MU_LO})}


def model(name):
    return core.model(name)


def setup_for(name, tid, params=None, cls=None, sch=None):
    """Setup of a calibration id (rest start for the A0 class, as v14_dataset.setup_at)."""
    m = model(name)
    st = m.setup(tid, params=params)
    if sch is not None and sch.cls == "A0" and S.schedule_of(name, "v14").a0_rest_start:
        geo = dict(st.geometry); geo["v0"] = np.zeros_like(geo["v0"])
        st = core.Setup(st.system, st.trajectory_id, st.params, st.meta, geo, st.appearance)
    return st


def plan(name, tid):
    return S.generate(name, core.rng(name, tid, core.STREAM_ACTION), H, version="v14")


def peak(m, st, q, a, L, u_push, after=AFTER):
    """Largest visible-point difference over ticks a+1 .. a+L+after between an isolated push u_push on [a, a+L) and no push,
    both from state q at tick a."""
    T = min(a+L+after, H)-a
    u1 = np.zeros((H, 2)); u1[a:a+L] = u_push
    X1 = m.advance(q, u1, st, a, T)
    X0 = m.advance(q, np.zeros((H, 2)), st, a, T)
    return float(np.linalg.norm(m.visible_points(X1, st)-m.visible_points(X0, st), axis=-1).max())


def free_setup(st):
    """The same setup with the stops moved out of reach (wall-blocked test of the incline)."""
    geo = dict(st.geometry); geo["s_lo"], geo["s_hi"] = -1e9, 1e9
    return core.Setup(st.system, st.trajectory_id, st.params, st.meta, geo, st.appearance)


def stop_in_window(m, st, q, a, L, u_push, after=AFTER):
    """Does a stop impact, a stop contact or a stop departure happen in ticks a .. a+L+after with the push or without it?"""
    T = min(a+L+after, H)-a
    for up in (u_push, 0.*u_push):
        u1 = np.zeros((H, 2)); u1[a:a+L] = up
        rec = {}
        m.advance(q, u1, st, a, T, record=rec)
        if q[6] != RS.REST or rec.get("stop_contact_ticks") or any(e[1].startswith("stop") for e in rec.get("events", [])):
            return True
    return False


def min_magnitude(m, st, q, a, L, d, iters=14):
    """Smallest |u| in (0, 0.5] along direction d with peak >= LINE (bisection); None if 0.5 does not reach it."""
    if peak(m, st, q, a, L, .5*d) < LINE:
        return None
    lo, hi = 0., .5
    for _ in range(iters):
        mid = .5*(lo+hi)
        if peak(m, st, q, a, L, mid*d) >= LINE:
            hi = mid
        else:
            lo = mid
    return hi


def direction(amp, g):
    """A unit action direction under the row's amplitude rule: one-dimensional (+-x), axis-aligned (+-x or +-y, 3 uniforms as
    the schedule) or the circle."""
    if amp.dims == 1:
        return np.array([1. if g.random() < .5 else -1., 0.])
    if amp.axis_aligned:
        a, s = g.random(), (1. if g.random() < .5 else -1.)
        return np.array([s, 0.]) if a < .5 else np.array([0., s])
    th = g.uniform(0., 2*math.pi)
    return np.array([math.cos(th), math.sin(th)])


def calibrate(name, n=500, seed=77, lengths=LENGTHS):
    m = model(name)
    amp = S.schedule_of(name, "v14").amp
    out = {"name": name, "sigma": SIGMA, "line_px": LINE, "after": AFTER, "n": n, "seed": seed, "margin": LN.CAL_MARGIN,
           "corners": CORNERS[name], "row_source": repr(S.schedule_of(name, "v14")), "lengths": {}}
    g = LN.rng(seed, 3)
    starts = []
    for j in range(n):
        tid = CAL_IDS+j
        sch = plan(name, tid)
        starts.append((tid, sch))
    for L in lengths:
        rows = []
        for corner in CORNERS[name]:
            worst, blocked, unreachable = 0., 0, 0
            by_axis = {"x": 0., "y": 0.}
            for tid, sch in starts:
                st = setup_for(name, tid, corner, sch=sch)
                X = m.trajectory(st, sch.u)
                a = int(g.integers(0, max(H-L-AFTER, 0)+1))
                q = X[a+1]
                d = direction(amp, g)
                mm = min_magnitude(m, st, q, a, L, d)
                if name == "rolling_incline" and stop_in_window(m, st, q, a, L, .5*d):
                    blocked += 1                  # a stop takes part in the push window (stop-blocked draw): not calibrated;
                    continue                      # the post-generation acceptance judges these segments (module doc)
                if mm is None:
                    unreachable += 1
                    continue
                worst = max(worst, mm)
                ax = "x" if d[0] else "y"
                by_axis[ax] = max(by_axis[ax], mm)
            rows.append({"corner": corner, "raw": worst, "raw_by_axis": by_axis, "blocked": blocked, "unreachable": unreachable})
        raw = max(r["raw"] for r in rows)
        unreach = sum(r["unreachable"] for r in rows)
        floor = S._ceil01(LN.CAL_MARGIN*raw)
        out["lengths"][L] = {"by_corner": rows, "raw": raw, "floor": None if unreach or floor > .5 else floor}
        print(name, L, json.dumps(out["lengths"][L]), flush=True)
    return out


def check(name, n=200, seed=79, grid=7):
    """Interior check of the registered floors (V14-rotation fix 1, Codex P3): the end-point corners are an assumption, so the
    floor of every registered length is applied on a grid of the coefficient whose response is not monotonic (incline: mu_s,
    log-spaced over its training range, beta and m at their weak ends; wheel: the corner itself) and on fresh draws. Each draw:
    pass if the push at the floor magnitude reaches 3 sigma; otherwise "stop" if an end stop takes part in the window at that
    magnitude (the acceptance judges these), else "fail" (a real shortfall of the floor)."""
    m = model(name)
    amp = S.schedule_of(name, "v14").amp
    if name == "rolling_incline":
        C = RS.RollingIncline
        corners = [{"beta": C.BETA_HI, "m": C.M_HI, "mu_s": float(mu)}
                   for mu in np.exp(np.linspace(math.log(C.MU_LO), math.log(C.MU_HI), grid))]
    else:
        corners = list(CORNERS[name])
    g = LN.rng(seed, 3)
    out = {"name": name, "n": n, "seed": seed, "corners": corners, "lengths": {}}
    for L, f in amp.u_min:
        rows = []
        for corner in corners:
            cnt = {"pass": 0, "stop": 0, "fail": 0, "min_peak_px": None}
            for j in range(n):
                tid = CAL_IDS+20000+j
                sch = plan(name, tid)
                st = setup_for(name, tid, corner, sch=sch)
                X = m.trajectory(st, sch.u)
                a = int(g.integers(0, max(H-L-AFTER, 0)+1))
                q = X[a+1]
                d = direction(amp, g)
                p = peak(m, st, q, a, L, f*d)
                if p >= LINE:
                    cnt["pass"] += 1
                    cnt["min_peak_px"] = p if cnt["min_peak_px"] is None else min(cnt["min_peak_px"], p)
                elif name == "rolling_incline" and stop_in_window(m, st, q, a, L, f*d):
                    cnt["stop"] += 1
                else:
                    cnt["fail"] += 1
            rows.append({"corner": corner, **cnt})
        out["lengths"][L] = {"floor": f, "rows": rows, "fail": sum(r["fail"] for r in rows)}
        print(name, L, f, [(round(r["corner"].get("mu_s", 0), 3), r["pass"], r["stop"], r["fail"]) for r in rows], flush=True)
    return out


def settle(name, n=1000, seed=78, lengths=(1, 2, 4, 8, 16), magnitude=.35, horizon=48):
    """t_line per draw (training distribution, real states at a random tick 8..40)."""
    m = model(name)
    amp = S.schedule_of(name, "v14").amp
    g = LN.rng(seed, 1)
    tl = []
    for j in range(n):
        tid = CAL_IDS+10000+j
        sch = plan(name, tid)
        st = setup_for(name, tid, sch=sch)
        X = m.trajectory(st, sch.u)
        a = int(g.integers(8, 41)); L = int(lengths[int(g.integers(len(lengths)))])
        d = direction(amp, g)
        T = min(L+horizon, H-a)
        u1 = np.zeros((H, 2)); u1[a:a+L] = magnitude*d
        X1 = m.advance(X[a+1], u1, st, a, T); X0 = m.advance(X[a+1], np.zeros((H, 2)), st, a, T)
        D = np.linalg.norm(m.visible_points(X1, st)-m.visible_points(X0, st), axis=-1).max(-1)
        tail = D[L:]
        above = np.flatnonzero(tail >= LINE)
        tl.append(int(above[0]) if above.size else horizon)
    tl = np.array(tl)
    return {"sigma": SIGMA, "magnitude": magnitude, "n": n, "t_line": {str(q): float(np.percentile(tl, q)) for q in (50, 75, 90)},
            "censored": float((tl >= 48).mean())}


def scan(name, n=400, ids=range(0, 400)):
    m = model(name)
    res = {"step": [], "omega": [], "stops": [], "slip_ticks": [], "slip_ctx": [], "roll_win": [], "slip_win": [], "free_win": []}
    for i in list(ids)[:n]:
        sch = plan(name, i)
        st = setup_for(name, i, sch=sch)
        tr = m.truth(st, sch.u)
        pts = m.visible_points(tr["states"], st)
        res["step"].append(np.linalg.norm(np.diff(pts, axis=0), axis=-1).max(-1))
        if name == "fixed_axis_wheel":
            res["omega"].append(float(np.abs(tr["states"][:, 1]).max()))
            for t0 in S.STARTS:
                res["free_win"].append(m.applicability(tr, t0, 8)["spin_down"])
        else:
            ev = tr["events"]
            res["stops"].append(sum(e[1] in ("stop", "stop_contact") for e in ev))
            res["slip_ticks"].append(len(tr["slip_ticks"]))
            res["slip_ctx"].append(any(0 <= t < 32 for t in tr["slip_ticks"]))
            for t0 in S.STARTS:
                ap = m.applicability(tr, t0, 8)
                res["roll_win"].append(ap["rolling_constraint"]); res["slip_win"].append(ap["slip_friction"])
                res["free_win"].append(ap["rolling_acceleration"])
    step = np.concatenate(res["step"])
    out = {"n": n, "step_px": {"p50": float(np.percentile(step, 50)), "p99": float(np.percentile(step, 99)),
                                "max": float(step.max()), "share_gt16": float((step > 16).mean()),
                                "share_gt48": float((step > LN.READ_CAP_PX).mean())}}
    if name == "fixed_axis_wheel":
        out["omega_max_rad_per_tick"] = {"p50": float(np.median(res["omega"])), "p99": float(np.percentile(res["omega"], 99)),
                                         "max": float(max(res["omega"]))}
        out["spin_down_window_share_T8"] = float(np.mean(res["free_win"]))
    else:
        out.update({"stop_impacts_per_trajectory": float(np.mean(res["stops"])),
                    "trajectories_with_stop": float(np.mean(np.array(res["stops"]) > 0)),
                    "slip_tick_share": float(np.mean(res["slip_ticks"])/(H+2)),
                    "trajectories_slip_in_context": float(np.mean(res["slip_ctx"])),
                    "window_share_T8": {"rolling_constraint": float(np.mean(res["roll_win"])),
                                        "slip_friction": float(np.mean(res["slip_win"])),
                                        "rolling_acceleration": float(np.mean(res["free_win"]))}})
    return out


def accept(name, ids, mode="train"):
    from po_jepa.physlaw import v14_dataset as VD
    accs = [VD.accepted(name, i, mode) for i in ids]
    return VD.summarize(name, accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("scan", "calibrate", "check", "settle", "accept"))
    ap.add_argument("--name", choices=core.V14_ROTATION, required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--mode", default="train")
    ap.add_argument("--ids", default="0:2000")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "scan":
        res = scan(a.name, a.n or 400)
    elif a.cmd == "calibrate":
        res = calibrate(a.name, a.n or 500)
    elif a.cmd == "check":
        res = check(a.name, a.n or 200)
    elif a.cmd == "settle":
        res = settle(a.name, a.n or 1000)
    else:
        lo, hi = (int(x) for x in a.ids.split(":"))
        res = accept(a.name, range(lo, hi), a.mode)
    text = json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if a.out:
        Path(a.out).write_text(text)
    print(text if a.cmd != "calibrate" else "done")


if __name__ == "__main__":
    main()

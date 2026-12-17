"""Data spec v1.4 pendulum with a one-dimensional torque action (Jerry 2026-12-17 15:22 UTC, visibility audit card 2):
calibration of the amplitude floors on the end-point corner with the production model, settle, a segment-by-segment
recheck on fresh seeds, then the training-distribution segments, exam windows (QA1 position, QA2 response with the torque
action bank) and DG6. Simulation only. Same procedure as tools/dset_v14_visible.py (double well).

Production model: the repository's own vector field second_order.PendulumTorque.field (vectorised, called on a batch with
per-trajectory coefficient arrays), RK4 with 50 substeps per 0.25 s tick as SecondOrder.tick, readout = bob centre
80 px * (sin th, -cos th) (Pendulum.ROD_PX). Coefficient box = the slow pendulum of Jerry's 12:42 UTC card (option A):
g_over_l [0.5, 1.3] log, damping [0, 0.2], with the drive range x 1/4: [0.2, 0.6] log (PEND_TORQUE), held-out pair (g_over_l hi,
damping lo) as v1.3. Initial values as the v1.3 A box: th ~ U(-pi, pi), th' ~ U(-3, 3) at t = -1, then one zero-action tick.
End-point corner: drive lo, g_over_l hi, damping hi (least drive, stiffest gravity, most damping); `corners` checks all
eight end-point corners of the three coefficients at the calibrated floors (is that corner really the weakest?).

Usage:
  python tools/dset_v14_pendulum.py checkprod                    batch model vs the repository scalar path (max abs diff)
  python tools/dset_v14_pendulum.py calibrate DIR [sigma ...]    floors (100 % on the end-point corner, x 1.2) + settle
  python tools/dset_v14_pendulum.py recheck DIR [sigma ...]      recheck, training segments, exam, DG6 -> DIR/recheck.json
  python tools/dset_v14_pendulum.py corners DIR [sigma]          all eight end-point corners at the registered floors
  python tools/dset_v14_pendulum.py oldrule DIR [sigma]          the planar-force model under its old row, same checks (context)
  python tools/dset_v14_pendulum.py accept DIR                   post-generation acceptance (learnability.generate_accepted):
                                                                 rejection share, training box and end-point corner
"""
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dset_v13_mainscenes as M  # noqa: E402
import dset_v14_core as C  # noqa: E402
from po_jepa import second_order  # noqa: E402
from po_jepa.physlaw import learnability as LN, schedule as S  # noqa: E402

SIGMAS = (1.21, 1.6, 2.3)          # registered 1.21 (learnability.SIGMA_PX); 1.6 and the provisional 2.3 for comparison
PT = second_order.PENDULUM_TORQUE
N_SUB = PT.SUBSTEPS
H_SUB = second_order.PERIOD/N_SUB
CAL_SEED, RECHECK_SEEDS = 7801, (7811, 7812, 7813, 7814, 7815, 7816)   # fresh seeds (never used by the calibration)
CORNER = {"drive": "lo", "g_over_l": "hi", "damping": "hi"}
# calibration states come from torque trajectories under a provisional row (floors 0.05 on every length, registered settle):
# only the realism of the sampled states depends on it, never the floor itself
PROVISIONAL = {L: .05 for L in range(1, 33)}
# Torque box: the slow pendulum with the drive range x 1/4 ([0.8, 2.4] -> [0.2, 0.6]): a constant torque winds the pendulum
# over the top and keeps accelerating, at [0.8, 2.4] 33 % of the ticks move the bob > 48 px (DG6); at [0.2, 0.6] 7.5 %, as the
# planar force (proposal, card 2026-12-17 ~16:15 UTC, option B; doc v14-pend-torque/2026-12-17_一维力矩驱动区间选项.md)
PEND_TORQUE = {**C.PEND_SLOW, "drive": (.2, .6, True)}


def prod_tick(q, u, P):
    k = PT.K*P["drive"]
    f = lambda x: PT.field(x.T, u.T, P["g_over_l"], P["damping"], k).T   # noqa: E731
    for _ in range(N_SUB):
        k1 = f(q); k2 = f(q+H_SUB*k1/2); k3 = f(q+H_SUB*k2/2); k4 = f(q+H_SUB*k3)
        q = q+H_SUB*(k1+2*k2+2*k3+k4)/6
    return q


def prod_positions(q):
    th = q[..., 0]
    return (PT.ROD_PX*np.stack((np.sin(th), -np.cos(th)), -1))[..., None, :]


def initial(g, p):
    q = np.array([[g.uniform(-math.pi, math.pi), g.uniform(-3., 3.)]])
    return prod_tick(q, np.zeros((1, 2)), {k: np.array([v]) for k, v in p.items()})[0]


def production(ranges=None) -> LN.SceneModel:
    ranges = ranges or PEND_TORQUE
    return LN.SceneModel("pendulum", prod_tick, prod_positions,
                         lambda g, corner=None: LN.draw_box(ranges, M.PEND_COMBOS, g, corner), initial, dict(CORNER),
                         action_dims=1)


def planar_model() -> LN.SceneModel:
    """The v1.3 / old-rule pendulum (planar force, only the tangential part acts): context only."""
    m = production(C.PEND_SLOW)
    return LN.SceneModel("pendulum", lambda q, u, P: M.pend_tick(q, u, P), m.positions, m.draw_params, m.initial, m.corner)


def check_production(n=3):
    """Max abs state difference: batch production model vs the repository scalar path (PendulumTorque.field through
    second_order._rk4 per tick, coefficients from the slow box; PendulumTorque.tick validates the coefficients against
    variants.PARAMS, which does not hold the slow box yet, so the integrator is called with the coefficients directly)."""
    model = production()
    g = LN.rng(5, 5)
    worst = 0.
    for i in range(n):
        p = model.draw_params(g, None)
        sc = S.generate("pendulum", g, version="v14")
        q0 = model.initial(g, p)
        gl, gam, k = p["g_over_l"], p["damping"], PT.K*p["drive"]
        ref, q = [q0.copy()], q0.copy()
        for t in range(64):
            assert sc.u[t, 1] == 0.
            q = second_order._rk4(lambda x: PT.field(x, sc.u[t], gl, gam, k), q, H_SUB, N_SUB)
            ref.append(q)
        mine = LN.rollout(model, q0[None], sc.u[None], {kk: np.array([v]) for kk, v in p.items()})[0]
        worst = max(worst, float(np.abs(np.stack(ref)-mine).max()))
    return worst


def _with_row(fl, settle):
    S.SYSTEMS_V14["pendulum"] = S.SystemSchedule(C.ROW_SHAPE["pendulum"]["weights"], C.ROW_SHAPE["pendulum"]["push"], settle,
                                                 C.ROW_SHAPE["pendulum"]["a0_push"], settle=settle, gap=settle,
                                                 amp=S.AmplitudeRule(fl, dims=1))


def _restore():
    S.SYSTEMS_V14.clear(); S.SYSTEMS_V14.update(S._systems_v14())


def calibrate(out_dir, sigmas=SIGMAS, n=400):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    model = production()
    t = time.time()
    _with_row(PROVISIONAL, S.V14_SETTLE["pendulum"])
    R = LN.trajectories(model, 600, version="v14", seed=CAL_SEED)           # settle on the training box, as the double well
    st = {str(s): LN.settle_times(model, R, s, n=800) for s in sigmas}
    cal = LN.calibrate_u_min(model, C.LENGTHS, sigmas, n=n, version="v14", schedule_system="pendulum", seed=CAL_SEED)
    _restore()
    res = {"pendulum": {"settle": st, "floors": {str(s): {str(k): v for k, v in c.items()} for s, c in cal.items()},
                        "rule": {"target": LN.CAL_TARGET, "margin": LN.CAL_MARGIN, "corner_edge": LN.CORNER_EDGE,
                                 "corner": model.corner, "n": n, "seed": CAL_SEED, "action_dims": 1,
                                 "box": {k: list(v) for k, v in PEND_TORQUE.items()}}}}
    (out_dir/"calibration.json").write_text(json.dumps(res, indent=1))
    print("calibrated", round(time.time()-t), "s", flush=True)


def _floors_raw(cal_s: dict) -> dict:
    return C.floors({k: v for k, v in cal_s.items() if not k.startswith("_")})


def _segments(model, R, sg):
    eff = LN.segment_effects(model, R["P"], R["X"], R["U"], LN.segments_of(R["sched"], R["U"]))
    return eff, LN.segment_check(eff, sg)


def recheck(out_dir, sigmas=SIGMAS, n=2000, rounds=5):
    """Per sigma: row from the calibration; production model, end-point corner, n trajectories on a fresh seed; every full-
    window segment judged. A length with a failing segment: floor x RECHECK_STEP (dropped above 0.5), next fresh seed. Ends
    when a round has no failing full-window segment. Then training-box segments, exam windows (train and corner), DG6."""
    out_dir = Path(out_dir)
    cal = json.loads((out_dir/"calibration.json").read_text())["pendulum"]
    model = production()
    res = {}
    for sg in sigmas:
        fl = _floors_raw(cal["floors"][str(sg)])
        settle = C.settle_range(cal["settle"][str(sg)], C.SETTLE_KEY["pendulum"])
        hist = []
        for r in range(rounds):
            t = time.time()
            _with_row(fl, settle)
            seed = RECHECK_SEEDS[r]
            R = LN.trajectories(model, n, seed=seed, corner=model.corner, schedule_system="pendulum")
            assert not R["U"][..., 1].any()
            eff, chk = _segments(model, R, sg)
            fails = sorted({int(eff["L"][j]) for j in chk["failing"]})
            worst = [{"cls": str(eff["cls"][j]), "L": int(eff["L"][j]), "peak_px": float(eff["peak"][j]),
                      "u": float(R["U"][eff["traj"][j], eff["start"][j], 0]), "traj": int(eff["traj"][j]),
                      "start": int(eff["start"][j])} for j in chk["failing"][:20]]
            hist.append({"round": r, "seed": seed, "floors": {str(k): v for k, v in fl.items()}, "n_full": chk["n_full"],
                         "n_full_fail": chk["n_full_fail"], "n_cut": chk["n_cut"], "n_cut_fail": chk["n_cut_fail"],
                         "failing_by_class_length": chk["failing_by_class_length"], "failing": worst,
                         "peak_min_full_px": float(eff["peak"][eff["full"]].min())})
            print(sg, "round", r, "fails", chk["n_full_fail"], "cut fails", chk["n_cut_fail"], round(time.time()-t), "s", flush=True)
            if not fails:
                break
            for L in fails:
                new = math.ceil(fl[L]*LN.RECHECK_STEP*100-1e-9)/100
                if new > .5:
                    fl.pop(L)
                else:
                    fl[L] = new
        _with_row(fl, settle)
        train = LN.trajectories(model, n, seed=8, schedule_system="pendulum")
        corner = LN.trajectories(model, 1000, seed=7, corner=model.corner, schedule_system="pendulum")
        _, tr_chk = _segments(model, train, sg)
        bank = LN.action_bank("pendulum")
        assert not bank[..., 1].any()
        res[str(sg)] = {"rounds": hist, "final_floors": {str(k): v for k, v in fl.items()}, "settle": list(settle),
                        "weights": list(S.SYSTEMS_V14["pendulum"].weights), "passed": not hist[-1]["n_full_fail"],
                        "train_segments": {k: tr_chk[k] for k in ("n_full", "n_full_fail", "n_cut", "n_cut_fail",
                                                                   "failing_by_class_length", "pass_cut")},
                        "exam_train": _exam(LN.exam_windows(model, train, bank, sg)),
                        "exam_corner": _exam(LN.exam_windows(model, corner, bank, sg)),
                        "step_train": LN.step_displacement(model, train, LN.READ_CAP_PX),
                        "step_corner": LN.step_displacement(model, corner, LN.READ_CAP_PX)}
        _restore()
        (out_dir/"recheck.json").write_text(json.dumps(res, indent=1))
    return res


def _exam(ex):
    out = {}
    for c in ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16"):
        out[c] = {k: ex[c][k] for k in ("n", "pass", "m_px_p10_p50_p90", "by_class") if k in ex[c]}
        if "eligible_share" in ex[c]:
            out[c]["eligible_share"] = ex[c]["eligible_share"]
    return out


def corners(out_dir, sigma=LN.SIGMA_PX, n=1000):
    """All eight end-point corners of (drive, g_over_l, damping) at the registered row: full-window segments below 3 sigma.
    Corners inside the held-out pair (g_over_l hi, damping lo) are outside the training box and reported apart."""
    model = production()
    res = {}
    for sides in itertools.product(("lo", "hi"), repeat=3):
        cn = dict(zip(("drive", "g_over_l", "damping"), sides))
        held = cn["g_over_l"] == "hi" and cn["damping"] == "lo"
        try:
            R = LN.trajectories(model, n, seed=7821, corner=cn, schedule_system="pendulum")
        except ValueError:
            res["/".join(f"{k}={v}" for k, v in cn.items())] = {"held_out": True, "note": "inside the held-out pair"}
            continue
        eff, chk = _segments(model, R, sigma)
        res["/".join(f"{k}={v}" for k, v in cn.items())] = {
            "held_out": held, "n_full": chk["n_full"], "n_full_fail": chk["n_full_fail"],
            "peak_min_full_px": float(eff["peak"][eff["full"]].min()),
            "peak_p1_full_px": float(np.percentile(eff["peak"][eff["full"]], 1))}
        print(cn, res["/".join(f"{k}={v}" for k, v in cn.items())], flush=True)
    Path(out_dir, "corners.json").write_text(json.dumps(res, indent=1))


def oldrule(out_dir, sigma=LN.SIGMA_PX, n=2000):
    """Context: the planar-force pendulum under the old v1.4 row (2-D directions, old floors), same seeds and checks."""
    model = planar_model()
    old = S.SystemSchedule(C.ROW_SHAPE["pendulum"]["weights"], C.ROW_SHAPE["pendulum"]["push"], (10, 14),
                           C.ROW_SHAPE["pendulum"]["a0_push"], settle=(10, 14), gap=(10, 14),
                           amp=S.AmplitudeRule(OLD_FLOORS))
    S.SYSTEMS_V14["pendulum"] = old
    R = LN.trajectories(model, n, seed=RECHECK_SEEDS[0], corner=model.corner, schedule_system="pendulum")
    eff, chk = _segments(model, R, sigma)
    _restore()
    out = {"n_full": chk["n_full"], "n_full_fail": chk["n_full_fail"], "failing_by_class_length": chk["failing_by_class_length"],
           "peak_min_full_px": float(eff["peak"][eff["full"]].min())}
    Path(out_dir, "oldrule.json").write_text(json.dumps(out, indent=1))
    print(out)


def accept(out_dir, n=2000):
    """Post-generation acceptance at the registered row (sigma 1.21): rejection share on the training box and the corner."""
    model = production()
    res = {}
    for key, corner, seed in (("train", None, 31), ("corner", model.corner, 32)):
        R = LN.generate_accepted(model, n, seed=seed, corner=corner, schedule_system="pendulum")
        res[key] = R["acceptance"]
        print(key, {k: R["acceptance"][k] for k in ("generated", "rejected", "reject_share", "alarm")}, flush=True)
    Path(out_dir, "accept.json").write_text(json.dumps(res, indent=1, default=str))


# the planar-force row registered at 187a1c9 (old rule: 95 %, worst-10 % corner, sigma 2.3), kept here for the context run only
OLD_FLOORS = S._floors(((3, .50), (4, .30), (5, .27), (6, .17), (7, .11), (8, .10), (9, .08), (10, .07), (12, .06), (13, .05),
                        (24, .03)))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "checkprod":
        print("max abs state diff", check_production())
    elif cmd in ("corners", "oldrule", "accept"):
        {"corners": corners, "oldrule": oldrule, "accept": accept}[cmd](sys.argv[2], *(float(x) for x in sys.argv[3:]))
    else:
        sig = tuple(float(x) for x in sys.argv[3:]) or SIGMAS
        {"calibrate": calibrate, "recheck": recheck}[cmd](sys.argv[2], sig)

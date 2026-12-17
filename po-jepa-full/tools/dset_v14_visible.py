"""Data spec v1.4, hard rule "every action segment visible" (Jerry 2026-12-17 14:18 UTC; visibility audit section 2 items 1-2):
re-calibration of the double well on the end-point corner with the production model, then a segment-by-segment recheck
on fresh seeds. Simulation only.

Production model: the repository's own vector field and soft wall (systems.REGISTRY["double_well"].vfield / .wall, called
on a batch through a parameter shim), RK4 with 128 substeps per 0.25 s tick as System.variant_trajectory, readout = the
rendered spot centre (128 - SCALE y, 128 + SCALE x) px. Coefficient box = variants.PRAND["double_well"] with the v1.3 decision
1 = A drive (variants._PRAND_V13_OPTIONS["A"], [3, 12]). check_production() compares this batch model with a per-trajectory
loop that calls the same repository functions (SYS.vfield with a variants.Variant, SYS.wall) in the update order of
System.variant_trajectory; it does not call variant_trajectory itself, which needs an active dataset context
(datasets.active(), controls objects) and applies the delay / gain / noise knobs, all off in v1.4.

Usage:
  python tools/dset_v14_visible.py calibrate DIR [sigma ...]   floors (100 % on the end-point corner, x 1.2) + settle
  python tools/dset_v14_visible.py recheck DIR [sigma ...]     production-model recheck on fresh seeds, floors x 1.1 on a failure
  python tools/dset_v14_visible.py checkprod                   batch model vs System.variant_trajectory (max abs state diff)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dset_v14_core as C  # noqa: E402
from po_jepa import systems, variants  # noqa: E402
from po_jepa.physlaw import learnability as LN, schedule as S  # noqa: E402

SIGMAS = (1.2, 1.6, 2.3)          # measured first value 1.2 px (visibility audit), 1.6 and the provisional 2.3 for comparison
SYS = systems.REGISTRY["double_well"]
H_SUB = systems.PERIOD/128
CAL_SEED, RECHECK_SEEDS = 7701, (7711, 7712, 7713, 7714, 7715, 7716)   # fresh seeds (never used by the calibration)


def _box() -> dict:
    box = {**variants.PRAND["double_well"], **variants._PRAND_V13_OPTIONS["A"]["double_well"]}
    return {k: (r.lo, r.hi, r.log) for k, r in box.items()}


class _Params:
    """variants.Variant stand-in whose param() returns the batch's per-trajectory arrays."""
    def __init__(self, P):
        self.P = P

    def param(self, system, name):
        return self.P[name]


def prod_tick(q, u, P):
    v = _Params(P)
    f = lambda x, ut: (SYS.vfield(x.T, ut.T, v)+SYS.wall(x.T)).T
    for _ in range(128):
        k1 = f(q, u); k2 = f(q+H_SUB*k1/2, u); k3 = f(q+H_SUB*k2/2, u); k4 = f(q+H_SUB*k3, u)
        q = q+H_SUB*(k1+2*k2+2*k3+k4)/6
    return q


def prod_positions(q):
    return np.stack((128-SYS.SCALE*q[..., 1], 128+SYS.SCALE*q[..., 0]), -1)[..., None, :]


def dw_production() -> LN.SceneModel:
    box = _box()
    combos = variants.PRAND_COMBOS["double_well"] if hasattr(variants, "PRAND_COMBOS") else C.M.DW_COMBOS
    return LN.SceneModel("double_well", prod_tick, prod_positions, lambda g, corner=None: LN.draw_box(box, combos, g, corner),
                         lambda g, p: C.M.dw_initial(g), {"drive": "lo", "a1": "hi", "k_y": "hi"})


def check_production(n=3):
    """Max abs state difference, batch production model vs a per-trajectory loop of SYS.vfield (real variants.Variant) +
    SYS.wall in variant_trajectory's RK4 order, n random trajectories (see the module docstring)."""
    model = dw_production()
    g = LN.rng(5, 5)
    worst = 0.
    for i in range(n):
        p = model.draw_params(g, model.corner)
        sc = S.generate("double_well", g, version="v14")
        q0 = model.initial(g, p)
        vr = variants.Variant(params=tuple(sorted(p.items())))
        ref = [q0.copy()]; q = q0.copy()
        f = lambda x, ut: SYS.vfield(x, ut, vr)+SYS.wall(x)
        for t in range(64):
            for _ in range(128):
                k1 = f(q, sc.u[t]); k2 = f(q+H_SUB*k1/2, sc.u[t]); k3 = f(q+H_SUB*k2/2, sc.u[t]); k4 = f(q+H_SUB*k3, sc.u[t])
                q = q+H_SUB*(k1+2*k2+2*k3+k4)/6
            ref.append(q)
        mine = LN.rollout(model, q0[None], sc.u[None], {k: np.array([v]) for k, v in p.items()})[0]
        worst = max(worst, float(np.abs(np.stack(ref)-mine).max()))
    return worst


def calibrate(out_dir, sigmas=SIGMAS, n=400):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    model = dw_production()
    t = time.time()
    R = LN.trajectories(model, 600, version="v14", seed=CAL_SEED)          # settle on the training box, as before
    st = {str(s): LN.settle_times(model, R, s, n=800) for s in sigmas}
    cal = LN.calibrate_u_min(model, C.LENGTHS, sigmas, n=n, version="v14", schedule_system="double_well", seed=CAL_SEED)
    res = {"double_well": {"settle": st, "floors": {str(s): {str(k): v for k, v in c.items()} for s, c in cal.items()},
                           "rule": {"target": LN.CAL_TARGET, "margin": LN.CAL_MARGIN, "corner_edge": LN.CORNER_EDGE,
                                    "corner": model.corner, "n": n, "seed": CAL_SEED}}}
    (out_dir/"calibration.json").write_text(json.dumps(res, indent=1))
    print("calibrated", round(time.time()-t), "s", flush=True)


def _floors_raw(cal_s: dict) -> dict:
    return C.floors({k: v for k, v in cal_s.items() if not k.startswith("_")})


def recheck(out_dir, sigmas=SIGMAS, n=2000, rounds=5):
    """Per sigma: row from the calibration; production model, end-point corner, n trajectories on a fresh seed; every full-
    window segment judged. A length with a failing segment: floor x RECHECK_STEP (dropped above 0.5), next fresh seed. Ends
    when a round has no failing full-window segment; that round is the confirmation. Then training-box segments and exam."""
    out_dir = Path(out_dir)
    cal = json.loads((out_dir/"calibration.json").read_text())["double_well"]
    model = dw_production()
    res = {}
    for sg in sigmas:
        fl = _floors_raw(cal["floors"][str(sg)])
        settle = C.settle_range(cal["settle"][str(sg)], C.SETTLE_KEY["double_well"])
        hist = []
        for r in range(rounds):
            t = time.time()
            S.SYSTEMS_V14["double_well"] = C.build_row("double_well", fl, settle)
            seed = RECHECK_SEEDS[r]
            R = LN.trajectories(model, n, seed=seed, corner=model.corner, schedule_system="double_well")
            rows = LN.segments_of(R["sched"], R["U"])
            eff = LN.segment_effects(model, R["P"], R["X"], R["U"], rows)
            chk = LN.segment_check(eff, sg)
            fails = sorted({int(eff["L"][j]) for j in chk["failing"]})
            worst = [{"cls": str(eff["cls"][j]), "L": int(eff["L"][j]), "peak_px": float(eff["peak"][j]),
                      "u": float(np.hypot(*R["U"][eff["traj"][j], eff["start"][j]])), "traj": int(eff["traj"][j]),
                      "start": int(eff["start"][j])} for j in chk["failing"][:20]]
            hist.append({"round": r, "seed": seed, "floors": {str(k): v for k, v in fl.items()}, "n_full": chk["n_full"],
                         "n_full_fail": chk["n_full_fail"], "n_cut": chk["n_cut"], "n_cut_fail": chk["n_cut_fail"],
                         "failing_by_class_length": chk["failing_by_class_length"], "failing": worst,
                         "peak_min_full_px": float(eff["peak"][eff["full"]].min()),
                         "out_of_bounds": int((np.abs(R["X"]) > SYS.BOUND).any(axis=(1, 2)).sum())})
            print(sg, "round", r, "fails", chk["n_full_fail"], "cut fails", chk["n_cut_fail"], round(time.time()-t), "s", flush=True)
            checked = dict(fl)                                # the table this round actually checked (Codex 23c996f P2)
            if not fails:
                break
            for L in fails:                                   # floors per drawn length: 17-32 share the 16/24/32 floors
                new = math.ceil(fl[L]*LN.RECHECK_STEP*100-1e-9)/100
                if new > .5:
                    fl.pop(L)
                else:
                    fl[L] = new
        row = S.SYSTEMS_V14["double_well"]
        train = LN.trajectories(model, n, seed=8, schedule_system="double_well")
        tr_eff = LN.segment_effects(model, train["P"], train["X"], train["U"], LN.segments_of(train["sched"], train["U"]))
        tr_chk = LN.segment_check(tr_eff, sg)
        bank = LN.action_bank("double_well")
        exam = LN.exam_windows(model, train, bank, sg)
        step = LN.step_displacement(model, train, C.READ_CAP_HINT)
        res[str(sg)] = {"rounds": hist, "final_floors": {str(k): v for k, v in checked.items()}, "settle": list(settle),
                        "next_floors_if_failed": None if not hist[-1]["n_full_fail"] else {str(k): v for k, v in fl.items()},
                        "weights": list(row.weights), "passed": not hist[-1]["n_full_fail"],
                        "train_segments": {k: tr_chk[k] for k in ("n_full", "n_full_fail", "n_cut", "n_cut_fail",
                                                                   "failing_by_class_length")},
                        "exam": {c: exam[c]["pass"] for c in ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")}, "step": step}
        (out_dir/"recheck.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "checkprod":
        print("max abs state diff", check_production())
    else:
        sig = tuple(float(x) for x in sys.argv[3:]) or SIGMAS
        {"calibrate": calibrate, "recheck": recheck}[cmd](sys.argv[2], sig)

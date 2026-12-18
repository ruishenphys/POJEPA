"""Dataset revision v1.3 dry run, M2 forced_bodies: F2 four-cell (friction range old / new x schedule v6 / v13), S1, S6
(redesign draft r10 §5 F2, §6 S1, S6). Simulation only. Usage: python tools/dset_v13_m2.py OUT_DIR N [WORKERS]

Friction: old = 40 % zero, else U[0, 0.6] (DSET1); new = the same draw halved, i.e. 0 or U(0, 0.3] (paired by id: same
coefficient quantile). Schedule: v6 = physlaw.core.commanded (1/4/8 ticks, 20 % zero); v13 = physlaw.schedule (A0: initial
velocities set to 0). S1 for M2 (r10 §6): per pushed body, velocity difference at the segment end between the branch with the
push and the branch without it, both in a wall-free copy; reference |dv_inf| = max(|a_ext| - mu_k, 0) / gamma (gamma > 0,
analytic, collisions ignored); gamma = 0: non-saturating, |dx(L)| >= 3f; a body at rest with |a_ext| <= mu_s: static, check
|dx| < 3f. Weak: |dv_inf| < 3f / tick (r10 minimum observable velocity) — reported apart, out of the denominator.
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import core, schedule as S  # noqa: E402
from po_jepa.physlaw.core import Setup  # noqa: E402
from po_jepa.physlaw.mechanics import ForcedBodies  # noqa: E402

F_PX = 2.3
NAME = "forced_bodies"
BASE = 30000


class WallFree(ForcedBodies):
    """M2 without walls (S1 reference branches): only disc-disc surfaces."""
    def _surfaces(self, y, n):
        return {k: v for k, v in super()._surfaces(y, n).items() if k[0] != "wall"}

    def _rates(self, y, n):
        return {k: v for k, v in super()._rates(y, n).items() if k[0] != "wall"}


MODEL, FREE = ForcedBodies(), WallFree()


def setup_for(i, friction, schedule):
    tid = BASE+i
    st = MODEL.setup(tid)
    p = dict(st.params)
    if friction == "new":
        p["mu"] = p["mu"]/2.
    if schedule == "v13":
        sc = S.generate(NAME, core.rng(NAME, tid, core.STREAM_ACTION))
        geo = dict(st.geometry)
        if sc.cls == "A0":
            geo["v0"] = np.zeros_like(geo["v0"])
        st = Setup(st.system, tid, p, st.meta, geo, st.appearance)
        return st, sc
    starts, ends, values = core.commanded(NAME, tid, 64)
    segs = [S.Segment(int(a), int(b), int(b), "push" if v.any() else "release", tuple(v)) for a, b, v in zip(starts, ends, values)]
    return Setup(st.system, tid, p, st.meta, st.geometry, st.appearance), S.Schedule("v6", 64, segs)


def a_ext(st, u):
    n = MODEL.n_of(st)
    return MODEL.external(np.zeros((n, 2)), np.zeros((n, 2)), u, st)


def one(args):
    i, friction, schedule, do_s1 = args
    st, sc = setup_for(i, friction, schedule)
    u = sc.u
    try:
        X = MODEL.trajectory(st, u)
    except RuntimeError as e:
        return {"i": i, "error": str(e)[:200]}
    n = MODEL.n_of(st)
    pos = X[1:, :2*n].reshape(-1, n, 2); vel = X[1:, 2*n:4*n].reshape(-1, n, 2)       # ticks 0..64
    step = np.linalg.norm(np.diff(pos, axis=0), axis=-1)                                # [64, n]
    speed = np.linalg.norm(vel, axis=-1)
    out = {"i": i, "cls": sc.cls, "n": n, "mode": st.params["mode"], "mu": st.params["mu"], "gamma": st.params["gamma"],
           "step": step.ravel().tolist(), "rest_share": float((speed[1:] < .05).mean()),
           "rest_unpushed_share": float(((speed[1:] < .05) & ~np.any(u != 0, axis=1)[:, None]).mean()),
           "travel_px": float(np.linalg.norm(pos[-1]-pos[0], axis=-1).min())}
    if do_s1 and sc.cls in ("A", "A0"):
        rows = []
        mu_k, mu_s = st.params["mu"], st.params["mu"]*st.params["ratio"]
        g = st.params["gamma"]
        for seg in sc.segments:
            if seg.phase not in ("push", "a0_push") or seg.end <= seg.start:
                continue
            a, b = seg.start, seg.end
            y0 = X[a+1]                                                             # state at tick a
            uz = u.copy(); uz[a:b] = 0.
            try:
                Ya = FREE.advance(y0, u, st, a, b-a); Yb = FREE.advance(y0, uz, st, a, b-a)
            except RuntimeError:
                rows.append({"cat": "error", "L": b-a, "trunc": seg.truncated}); continue
            ae = np.linalg.norm(a_ext(st, np.array(seg.value)), axis=-1)
            v0 = np.linalg.norm(y0[2*n:4*n].reshape(n, 2), axis=-1)
            pushed = [k for k in range(n) if ae[k] > 0]
            for k in pushed:
                dv = np.linalg.norm(Ya[-1, 2*n+2*k:2*n+2*k+2]-Yb[-1, 2*n+2*k:2*n+2*k+2])
                dx = np.linalg.norm(Ya[-1, 2*k:2*k+2]-Yb[-1, 2*k:2*k+2])
                if v0[k] == 0. and ae[k] <= mu_s:
                    cat, ok, ref = "static", bool(dx < 3*F_PX), 0.
                elif g == 0.:
                    cat, ok, ref = "non_saturating", bool(dx >= 3*F_PX), float("nan")
                else:
                    ref = max(ae[k]-mu_k, 0.)/g
                    cat = "weak" if ref < 3*F_PX else "saturating"
                    ok = bool(dv/max(ref, 1e-12) >= .8)
                # refined category (dry-run finding, for the S8 report): with drag gamma the velocity difference can reach at
                # most 1 - exp(-gamma L) of its steady state, so a push with gamma L < ln 5 can never pass the 0.8 saturation
                # ratio. Such pushes are judged like undamped ones (|dx(L)| >= 3f) under "slow_saturating".
                cat2, ok2 = cat, ok
                if cat in ("saturating", "weak") and g*(b-a) < math.log(5.):
                    cat2, ok2 = "slow_saturating", bool(dx >= 3*F_PX)
                rows.append({"cat": cat, "ok": ok, "cat2": cat2, "ok2": ok2, "L": b-a, "trunc": seg.truncated, "ref": float(ref),
                             "dv": float(dv), "dx": float(dx), "cls": sc.cls, "body": k, "gamma": float(g), "mu": float(mu_k)})
        out["s1"] = rows
    return out


def drift(g, L):
    """Displacement after L ticks of a unit constant acceleration from zero relative velocity under linear drag rate g:
    (g L + expm1(-g L)) / g^2 = L^2 / 2 at g = 0. Series below g L = 1e-3 (the closed form cancels catastrophically there)."""
    x = g*L
    if x < 1e-3:
        return L*L*(.5-x/6.+x*x/24.)
    return (x+math.expm1(-x))/(g*g)


def expected_dx(x):
    """Nominal counterfactual displacement of a damped push (r10 §6 S1 reference, same convention as the saturating velocity
    reference ref = max(a - mu_k, 0) / gamma): the push and no-push branches start from the same state, so their difference
    starts at zero velocity; with the net push acceleration a_net = ref * gamma acting on that difference under drag gamma, the
    displacement difference after L ticks is a_net * drift(gamma, L). Nominal: kinetic friction taken as opposing the push for
    the whole segment (as in the velocity reference). Undamped rows have no reference (None).
    DSET3-fix2 (Codex DSET3-fix1 P2-6): stable for small gamma L (was ref (L - (1 - e^{-gamma L}) / gamma), which cancels)."""
    g, L, ref = x["gamma"], x["L"], x["ref"]
    if not g > 0. or not math.isfinite(ref):
        return None
    return ref*g*drift(g, L)


def s1_variants(rows):
    """S1 under the three readings of the S8 report (decision 2, item b): r10 text, refinement 1 (gamma L < ln 5 judged by
    displacement), refinement 2 = the revised definition (also 'weak' only when the expected displacement < 3f). Truncated
    segments are outside every denominator; shares are of all push rows."""
    n = len(rows)
    r10 = [x for x in rows if x["cat"] in ("saturating", "non_saturating") and not x["trunc"]]
    ref1 = [x for x in rows if x["cat2"] in ("saturating", "non_saturating", "slow_saturating") and not x["trunc"]]
    den, ok = [], []
    for x in rows:
        if x["trunc"] or x["cat2"] in ("static", "error"):
            continue
        if x["cat2"] in ("weak", "slow_saturating"):
            e = expected_dx(x)
            if e is None or e < 3*F_PX:
                continue
            den.append(x); ok.append(x["dx"] >= 3*F_PX if x["cat2"] == "weak" else x["ok2"])
        else:
            den.append(x); ok.append(x["ok2"])
    return {"r10": {"denominator_share": len(r10)/n, "pass_rate": float(np.mean([x["ok"] for x in r10]))},
            "refined1": {"denominator_share": len(ref1)/n, "pass_rate": float(np.mean([x["ok2"] for x in ref1]))},
            "displacement": {"denominator_share": len(den)/n, "pass_rate": float(np.mean(ok))}}


def summarize(res):
    ok = [r for r in res if "error" not in r]
    step = np.concatenate([r["step"] for r in ok])
    out = {"n": len(res), "errors": len(res)-len(ok), "S6_p95_px": float(np.percentile(step, 95)), "S6_max_px": float(step.max()),
           "rest_share_mean": float(np.mean([r["rest_share"] for r in ok])),
           "rest_unpushed_share_mean": float(np.mean([r["rest_unpushed_share"] for r in ok])),
           "share_traj_rest_over_half": float(np.mean([r["rest_share"] > .5 for r in ok])),
           "share_bodies_travel_below_10px": float(np.mean([r["travel_px"] < 10 for r in ok]))}
    fric = [r for r in ok if r["mu"] > 0]
    out["rest_share_mean_friction_only"] = float(np.mean([r["rest_share"] for r in fric])) if fric else None
    big = [r for r in ok if r["mu"] > .2]
    out["rest_share_mean_mu_over_0.2"] = float(np.mean([r["rest_share"] for r in big])) if big else None
    cls = sorted({r["cls"] for r in ok})
    out["S6_p95_by_class"] = {c: float(np.percentile(np.concatenate([r["step"] for r in ok if r["cls"] == c]), 95)) for c in cls}
    rows = [x for r in ok for x in r.get("s1", [])]
    if rows:
        cats = [x["cat"] for x in rows]
        den = [x for x in rows if x["cat"] in ("saturating", "non_saturating") and not x["trunc"]]
        out["S1"] = {"n_rows": len(rows), "category_share": {c: cats.count(c)/len(cats) for c in sorted(set(cats))},
                     "denominator_share": len(den)/len(rows),
                     "pass_rate_in_denominator": float(np.mean([x["ok"] for x in den])) if den else None,
                     "pass_by_category": {c: float(np.mean([x["ok"] for x in rows if x["cat"] == c and not x["trunc"]]))
                                          for c in sorted(set(cats)) if c != "error" and any(x["cat"] == c and not x["trunc"] for x in rows)},
                     "static_stays_put": float(np.mean([x["ok"] for x in rows if x["cat"] == "static"])) if "static" in cats else None,
                     "weak_ref_median_px_per_tick": float(np.median([x["ref"] for x in rows if x["cat"] == "weak"])) if "weak" in cats else None,
                     "weak_dx_ge_3f_share": float(np.mean([x["dx"] >= 3*F_PX for x in rows if x["cat"] == "weak"])) if "weak" in cats else None}
        c2 = [x["cat2"] for x in rows]
        den2 = [x for x in rows if x["cat2"] in ("saturating", "non_saturating", "slow_saturating") and not x["trunc"]]
        out["S1_refined"] = {"category_share": {c: c2.count(c)/len(c2) for c in sorted(set(c2))},
                             "denominator_share": len(den2)/len(rows),
                             "pass_rate_in_denominator": float(np.mean([x["ok2"] for x in den2])) if den2 else None,
                             "pass_by_category": {c: float(np.mean([x["ok2"] for x in den2 if x["cat2"] == c]))
                                                  for c in sorted({x["cat2"] for x in den2})}}
    return out


if __name__ == "__main__":
    OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
    N = int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    cells = sys.argv[4].split(",") if len(sys.argv) > 4 else None      # e.g. old:v13,new:v13
    results = {}
    with Pool(W) as pool:
        for friction in ("old", "new"):
            for schedule in ("v6", "v13"):
                if cells is not None and f"{friction}:{schedule}" not in cells:
                    continue
                t = time.time()
                res = pool.map(one, [(i, friction, schedule, schedule == "v13") for i in range(N)], chunksize=4)
                key = f"friction_{friction}__schedule_{schedule}"
                results[key] = summarize(res); results[key]["seconds"] = round(time.time()-t)
                (OUT/f"m2_{key}.json").write_text(json.dumps({"summary": results[key]}, indent=1))
                (OUT/f"m2_{key}_rows.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "step"} for r in res]))
                print(key, json.dumps(results[key]), flush=True)
    (OUT/"m2_four_cell.json").write_text(json.dumps(results, indent=1))

"""Dataset revision v1.3 dry run, M2 forced_bodies S3 coefficient readability (r10 §6 S3, §5 F2) for the friction choice.
Usage: python tools/dset_v13_m2_s3.py OUT_JSON N [WORKERS]

Same ids (dry-run block) in the two v1.3-schedule cells of the F2 four-cell run (tools/dset_v13_m2.py): friction old (40 % zero,
else U[0, 0.6]) and new (the same draw halved). One registered context per trajectory (start s = STARTS[i % 5]; frames of ticks
s-33 .. s, the first transition's action hidden, as in DSET1b), f = 2.3 px Gaussian noise seeded by (id, s), read by the DSET1b
simulator-fit readout (physlaw.fit_readout.estimate) with its own prior, which is the old training distribution in both cells:
the fixed common prior of r10 §5 F2. Scores per coefficient (mu, gamma): R² with the cell's own variance, R² against the common
prior variance (old distribution), and the mean absolute error; the S3 line is R² >= 0.6.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from po_jepa.physlaw import fit_readout, schedule as S  # noqa: E402
import dset_v13_m2 as M2  # noqa: E402

F_PX = 2.3
# old training distribution (common prior): mu = 0 w.p. 0.4, else U[0, 0.6]; gamma = 0 w.p. 0.3, else U[0, 0.4]
VAR_COMMON = {"mu": .6*.6**2/3-(.6*.3)**2, "gamma": .7*.4**2/3-(.7*.2)**2}


def job(args):
    i, friction = args
    st, sc = M2.setup_for(i, friction, "v13")
    u = sc.u
    try:
        X = M2.MODEL.trajectory(st, u)
    except RuntimeError as e:
        return {"i": i, "friction": friction, "error": str(e)[:200]}
    s = S.STARTS[i % 5]
    first, last = s-33, s
    pos = M2.MODEL.readout_target(X, st)[first+1:last+2]
    g = np.random.Generator(np.random.PCG64([4242, i, s]))
    obs = pos+g.normal(0., F_PX, pos.shape)
    n = M2.MODEL.n_of(st)
    scene = fit_readout.Scene(M2.NAME, int(n), None, st.params["mode"])
    t = time.time()
    e = fit_readout.estimate(scene, obs, fit_readout.window_actions(u, first, last, True), F_PX)
    c = {k: float(v) for k, v in e["coords"].items() if np.isscalar(v)}
    return {"i": i, "friction": friction, "cls": sc.cls, "start": s, "mode": st.params["mode"], "n": int(n),
            "true": {"mu": float(st.params["mu"]), "gamma": float(st.params["gamma"])},
            "hat": {"mu": c.get("mu", float("nan")), "gamma": c.get("gamma", float("nan"))}, "seconds": time.time()-t}


def score(rows, name):
    y = np.array([r["true"][name] for r in rows]); h = np.array([r["hat"][name] for r in rows])
    ok = np.isfinite(h); y, h = y[ok], h[ok]
    mse = float(np.mean((h-y)**2))
    return {"n": int(ok.sum()), "r2_own": float(1-mse/np.var(y)), "r2_common_prior": float(1-mse/VAR_COMMON[name]),
            "mae": float(np.mean(np.abs(h-y))), "mae_true_mu_le_0.3": float(np.mean(np.abs(h-y)[y <= .3])) if name == "mu" else None}


if __name__ == "__main__":
    out = Path(sys.argv[1]); N = int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    with Pool(W) as pool:
        rows = pool.map(job, [(i, f) for f in ("old", "new") for i in range(N)], chunksize=1)
    res = {"rows": rows}
    for f in ("old", "new"):
        ok = [r for r in rows if r["friction"] == f and "error" not in r]
        res[f] = {"errors": sum(1 for r in rows if r["friction"] == f and "error" in r),
                  "seconds_median": float(np.median([r["seconds"] for r in ok])),
                  **{name: score(ok, name) for name in ("mu", "gamma")}}
        print(f, json.dumps(res[f]), flush=True)
    out.write_text(json.dumps(res, indent=1))

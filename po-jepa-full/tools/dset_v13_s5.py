"""Dataset revision v1.3 dry run, S5 leakage (r10 §6 S5, r4–r9): does the state at a start predict the values of the newly drawn
segment beyond what the protocol class, the phase and the past actions predict?

Unit: (trajectory, one registered start s drawn per trajectory with a fixed seed from (32, 38, 44, 50, 56)); C class has no new
segments and is skipped. New segment = the first segment starting at or after s. Targets: its u_x, u_y and length.
Baseline features: class (one-hot), phase of the new segment (one-hot), u_{s-1}, mean of the context actions, length of the segment
ending at s (or containing s-1). State features: the state at s (and the velocity for pair-encoded scenes).
Two gradient-boosted trees of the same capacity, 5-fold out-of-fold predictions; R² gain = R²(+state) - R²(baseline) with a
trajectory bootstrap 95 % upper bound (line < 0.02). Conditional randomisation (CRT): the new segment's values are redrawn from
the real sampler (schedule._draw_phase with the same phase and system table) REPS times and the gain is recomputed; p = share of
redraws with a gain >= the observed one (line p >= 0.01). Dry run: REPS = 100 (certification: 1000).
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dset_v13_mainscenes as M  # noqa: E402

S = M.S
PHASES = ("push", "release", "pulse", "gap", "explore", "a0_push")


def windows(R, scene, seed=1703):
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 55])))
    rows = []
    for i, sc in enumerate(R["sched"]):
        s = int(S.STARTS[int(g.integers(len(S.STARTS)))])
        if sc.cls in ("C", "D"):
            continue
        new = next((seg for seg in sc.segments if seg.start >= s), None)
        if new is None:
            continue
        prev = next(seg for seg in sc.segments if seg.start < s <= seg.end)
        rows.append((i, s, new, prev))
    return rows


def features(R, rows, scene):
    base, state = [], []
    for i, s, new, prev in rows:
        sc = R["sched"][i]
        u = R["U"][i]
        f = [float(sc.cls == c) for c in S.CLASSES]+[float(new.phase == p) for p in PHASES]
        f += list(u[s-1])+list(u[s-32:s].mean(0))+[prev.natural_end-prev.start]
        base.append(f)
        x = R["X"][i, s]
        st = list(x)
        if scene == "pendulum":
            st = [np.sin(x[0]), np.cos(x[0]), x[1]]
        state.append(st)
    return np.array(base), np.array(state)


def targets(rows):
    return np.array([[new.value[0], new.value[1], new.natural_end-new.start] for _, _, new, _ in rows])


def oof(Xf, y, seed=0):
    pred = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(Xf):
        m = HistGradientBoostingRegressor(max_iter=100, max_depth=3, learning_rate=.1, random_state=0).fit(Xf[tr], y[tr])
        pred[te] = m.predict(Xf[te])
    return pred


def r2(y, p):
    return 1.-np.sum((y-p)**2)/max(np.sum((y-y.mean())**2), 1e-300)


def gain(B, Xs, y):
    pb, ps = oof(B, y), oof(np.hstack((B, Xs)), y)
    return r2(y, ps)-r2(y, pb), pb, ps


def boot_upper(y, pb, ps, reps=500, seed=3):
    g = np.random.default_rng(seed); n = len(y); out = []
    for _ in range(reps):
        k = g.integers(n, size=n)
        out.append(r2(y[k], ps[k])-r2(y[k], pb[k]))
    return float(np.percentile(out, 97.5))


def redraw(rows, scene, rep):
    sched = S.schedule_of(scene)
    out = []
    for j, (i, s, new, prev) in enumerate(rows):
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([99, rep, j])))
        L, u, _ = S._draw_phase(g, new.phase, sched)
        out.append([u[0], u[1], L])
    return np.array(out, dtype=float)


def run(scene, R, reps=100):
    rows = windows(R, scene)
    B, Xs = features(R, rows, scene)
    Y = targets(rows)
    res = {"n_windows": len(rows)}
    for k, name in enumerate(("u_x", "u_y", "length")):
        y = Y[:, k]
        g0, pb, ps = gain(B, Xs, y)
        up = boot_upper(y, pb, ps)
        null = [gain(B, Xs, redraw(rows, scene, r)[:, k])[0] for r in range(reps)]
        p = (1+sum(v >= g0 for v in null))/(1+reps)
        res[name] = {"r2_gain": float(g0), "gain_upper95": up, "crt_p": float(p), "pass": bool(up < .02 and p >= .01)}
    return res


if __name__ == "__main__":
    out = {}
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    for scene, drive in (("double_well", (3., 12.)), ("pendulum", None)):
        R = M.build(scene, range(2000), drive=drive)
        out[scene] = run(scene, R, reps)
        print(scene, json.dumps(out[scene]), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))

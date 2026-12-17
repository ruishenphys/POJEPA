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
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dset_v13_mainscenes as M  # noqa: E402

S = M.S
PHASES = ("push", "release", "pulse", "gap", "explore", "a0_push", "explore_push", "settle")   # last two: E under a rest rule


def windows(R, scene, seed=1703, all_starts=False):
    """One start per trajectory (fixed seed), or all five registered starts (all_starts; the bootstrap then resamples whole
    trajectories)."""
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 55])))
    rows = []
    for i, sc in enumerate(R["sched"]):
        pick = int(S.STARTS[int(g.integers(len(S.STARTS)))])
        if sc.cls in ("C", "D"):
            continue
        for s in (S.STARTS if all_starts else (pick,)):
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


def oof(Xf, y, groups=None, seed=0):
    """5-fold out-of-fold predictions; with groups (trajectory ids) the folds never split a trajectory (GroupKFold), so windows of
    the same trajectory are never on both sides (needed with all_starts)."""
    pred = np.zeros_like(y)
    folds = (GroupKFold(5).split(Xf, y, groups) if groups is not None else KFold(5, shuffle=True, random_state=seed).split(Xf))
    for tr, te in folds:
        m = HistGradientBoostingRegressor(max_iter=100, max_depth=3, learning_rate=.1, random_state=0).fit(Xf[tr], y[tr])
        pred[te] = m.predict(Xf[te])
    return pred


def r2(y, p):
    return 1.-np.sum((y-p)**2)/max(np.sum((y-y.mean())**2), 1e-300)


def gain(B, Xs, y, groups=None):
    pb, ps = oof(B, y, groups), oof(np.hstack((B, Xs)), y, groups)
    return r2(y, ps)-r2(y, pb), pb, ps


def boot_upper(y, pb, ps, groups=None, reps=500, seed=3):
    """97.5th percentile of the R² gain over a bootstrap that resamples trajectories (groups), or rows when groups is None."""
    g = np.random.default_rng(seed); out = []
    if groups is None:
        groups = np.arange(len(y))
    ids, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(len(ids))]
    for _ in range(reps):
        k = np.concatenate([members[j] for j in g.integers(len(ids), size=len(ids))])
        out.append(r2(y[k], ps[k])-r2(y[k], pb[k]))
    return float(np.percentile(out, 97.5))


def redraw(rows, scene, rep):
    """CRT redraw of the new segment's values with the real sampler. DSET3-fix2 (Codex DSET3-fix1 P2-2): seeded by (rep,
    trajectory, segment start), so windows of one trajectory that point at the same future segment (all-starts mode) get the
    same redrawn values, as the real data would."""
    sched = S.schedule_of(scene)
    out, seen = [], {}
    for i, s, new, prev in rows:
        key = (i, new.start)
        if key not in seen:
            g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([99, rep, int(i), int(new.start)])))
            L, u, _ = S._draw_phase(g, new.phase, sched)
            seen[key] = [u[0], u[1], L]
        out.append(seen[key])
    return np.array(out, dtype=float)


def run(scene, R, reps=100, all_starts=False, null_upper=20):
    """null_upper: on that many CRT redraws (values drawn by the real sampler, so no leakage by construction) also compute the
    bootstrap upper bound, to show how often a leak-free dataset of this size crosses the 0.02 line (calibration of the gate)."""
    rows = windows(R, scene, all_starts=all_starts)
    B, Xs = features(R, rows, scene)
    Y = targets(rows)
    groups = np.array([i for i, *_ in rows])
    res = {"n_windows": len(rows), "n_trajectories": int(len(np.unique(groups))), "all_starts": all_starts}
    for k, name in enumerate(("u_x", "u_y", "length")):
        y = Y[:, k]
        g0, pb, ps = gain(B, Xs, y, groups)
        up = boot_upper(y, pb, ps, groups)
        null, null_up = [], []
        for r in range(reps):
            yr = redraw(rows, scene, r)[:, k]
            gr, pbr, psr = gain(B, Xs, yr, groups)
            null.append(gr)
            if r < null_upper:
                null_up.append(boot_upper(yr, pbr, psr, groups, reps=200))
        p = (1+sum(v >= g0 for v in null))/(1+reps)
        res[name] = {"r2_gain": float(g0), "gain_upper95": up, "crt_p": float(p), "pass": bool(up < .02 and p >= .01),
                     "null_gain_median": float(np.median(null)), "null_upper95_median": float(np.median(null_up)),
                     "null_share_upper95_over_line": float(np.mean(np.array(null_up) >= .02))}
    return res


def positive_control(scene, R, strengths=(.01, .02, .05), reps=10, all_starts=True):
    """Known-strength leak beyond the baseline: z = a random combination of the standardised state features, residualised on
    the baseline features (least squares with intercept) and standardised, so the injected part is new information the
    baseline cannot predict linearly (DSET3-fix2, Codex DSET3-fix1 P2-3); y' = y + a std(y) z with a = sqrt(r/(1-r)), so z
    explains a share r of the variance of y'. Detection = share of reps where the gate fails (upper95 >= 0.02). The share
    of z that the baseline still explains after residualising is reported (baseline_r2_of_leak)."""
    rows = windows(R, scene, all_starts=all_starts)
    B, Xs = features(R, rows, scene)
    Y = targets(rows)
    groups = np.array([i for i, *_ in rows])
    out = {}
    for r in strengths:
        a = (r/(1.-r))**.5; det = []; gains = []; base_r2 = []
        for rep in range(reps):
            g = np.random.default_rng([rep, int(r*1000)])
            w = g.normal(size=Xs.shape[1]); z = (Xs-Xs.mean(0))/Xs.std(0)@w
            A = np.hstack((np.ones((len(B), 1)), B))
            z = z-A@np.linalg.lstsq(A, z, rcond=None)[0]
            z = (z-z.mean())/z.std()
            base_r2.append(r2(z, oof(B, z, groups)))
            y = Y[:, 0]+a*Y[:, 0].std()*z
            g0, pb, ps = gain(B, Xs, y, groups)
            up = boot_upper(y, pb, ps, groups, reps=200)
            det.append(up >= .02); gains.append(g0)
        out[str(r)] = {"detected_share": float(np.mean(det)), "gain_median": float(np.median(gains)),
                       "baseline_r2_of_leak_median": float(np.median(base_r2))}
    return out


if __name__ == "__main__":
    out = {}
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    all_starts = len(sys.argv) > 3 and sys.argv[3] == "all"
    positive = len(sys.argv) > 4 and sys.argv[4] == "positive"
    only = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "both" else None
    # DSET3-fix4: argv[6] = S8 decision-1 option whose main-scene configuration to test (A default; B: double well [1, 4];
    # C: double well [1, 3.5] and the slow small pendulum M.PEND_C). Each entry records its config; the gate tool matches it.
    # Option B only changes the double well, so it builds the double well only: its pendulum evidence is the option-A file's
    # (same config), and a second copy would make the gate tool refuse the duplicate (Codex DSET3-fix4 P3). Files, from one dir:
    #   python tools/dset_v13_s5.py DATA/s5_main_all_grouped.json   100 all positive both A
    #   python tools/dset_v13_s5.py DATA/s5_main_all_grouped_B.json 100 all positive both B   (double well only)
    #   python tools/dset_v13_s5.py DATA/s5_main_all_grouped_C.json 100 all positive both C
    option = sys.argv[6] if len(sys.argv) > 6 else "A"
    setups = {"A": (("double_well", (3., 12.), None), ("pendulum", None, None)),
              "B": (("double_well", (1., 4.), None),),
              "C": (("double_well", (1., 3.5), None), ("pendulum", None, M.PEND_C))}[option]
    for scene, drive, pend in setups:
        if only and scene != only:
            continue
        R = M.build(scene, range(2000), drive=drive, pend=pend)
        out[scene] = run(scene, R, reps, all_starts)
        out[scene]["config"] = M.config(scene, drive, pend)    # DSET3-fix3: evidence bound to its parameter configuration
        if positive:
            out[scene]["positive_control"] = positive_control(scene, R, all_starts=all_starts)
        print(scene, json.dumps(out[scene]), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))

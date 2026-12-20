"""Intervention-assignment audit (supplementary 3.6 / PR 12.2 'assignment audit'): a gradient-boosted classifier tries to
predict hidden trajectory information from the assignment alone (the donor's actions u' on the window's future ticks,
QA2 eligibility, whether a donor was found, the donor's bank index). Targets: the hidden scene label (multi-scene
generators) and the quartile of each generator coefficient. 5-fold cross-validated accuracy (folds by trajectory) must be
at most chance + 0.02, chance = the share of the most frequent class [自定 threshold and model, sklearn
HistGradientBoostingClassifier with default settings, random_state 0].
"""
from __future__ import annotations

import numpy as np

from .scenes import SCENES, generator

MARGIN = .02


def features(t, rows):
    up = t.u_prime[rows].reshape(len(rows), -1)
    return np.concatenate([up, t.eligible[rows, None].astype(float), (t.donor[rows] >= 0)[:, None].astype(float),
                           t.donor[rows, None].astype(float), t.horizon[rows, None].astype(float),
                           t.start[rows, None].astype(float)], 1)


def _cv_accuracy(X, y, groups, folds=5):
    from sklearn.ensemble import HistGradientBoostingClassifier
    f = np.asarray(groups) % folds
    hits = 0
    for k in range(folds):
        te, tr = f == k, f != k
        if not te.any() or len(set(y[tr].tolist())) < 2:
            hits += int((y[te] == (y[tr][0] if tr.any() else y[te][0])).sum())
            continue
        m = HistGradientBoostingClassifier(random_state=0).fit(X[tr], y[tr])
        hits += int((m.predict(X[te]) == y[te]).sum())
    return hits/len(y)


def audit(t) -> dict:
    """Audit of one window table (all its generators). Returns {target: dict(accuracy, chance, ok, n)}."""
    out = {}
    gens = sorted({SCENES[c][0] for c in set(t.code.tolist())})
    for g in gens:
        rows = np.flatnonzero(np.isin(t.code, [c for c in set(t.code.tolist()) if SCENES[c][0] == g]))
        if len(rows) < 20:
            continue
        X = features(t, rows)
        groups = t.trajectory_id[rows]
        targets = {}
        codes = t.code[rows]
        if len(set(codes.tolist())) > 1:
            targets[f"{g}/scene"] = codes
        G = generator(g)
        coefs = [G.traj(int(i)).coefficients for i in groups]
        for name in sorted(coefs[0]):
            v = np.asarray([c.get(name, np.nan) for c in coefs], float)
            if not np.isfinite(v).all() or np.ptp(v) == 0:
                continue
            q = np.quantile(v, [.25, .5, .75])
            targets[f"{g}/{name}"] = np.searchsorted(q, v)
        for name, y in targets.items():
            y = np.asarray(y)
            chance = max(np.mean(y == c) for c in set(y.tolist()))
            acc = _cv_accuracy(X, y, groups)
            out[name] = {"accuracy": float(acc), "chance": float(chance), "ok": bool(acc <= chance+MARGIN),
                         "n": int(len(y))}
    return out

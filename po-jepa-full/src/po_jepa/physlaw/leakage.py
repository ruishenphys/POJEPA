"""I6 leakage checks (spec v1.0 §3.2, I6 row). Every check is by-family 5-fold (all pieces of one id in one fold), R² from
pooled out-of-fold predictions, 95 % upper bound from a bootstrap over families.

- I6a: ridge regression on frame 0 pixels, area-averaged to 32 x 32;           gate: R² 95 % upper bound <= 0.05
- I6b: nonlinear first-frame probes: gradient-boosted trees and a 2-layer CNN;  gate: R² 95 % upper bound <= 0.05 (each)
- I6c: decomposition (ablation, no gate): the same regressor on frame 0, on the shuffled context, on the ordered context
- I6d: metadata / stream audit: only non-physical generation fields;            gate: R² <= 0.01
Quantities a system card declares "statically visible" (legal physics, e.g. an equilibrium offset) are excluded by the caller.
scikit-learn and torch are needed here only (pip extra `physlaw`); the core package does not import this module.
"""
import numpy as np

from .certify import r2

FOLDS = 5
GATE_FRAME = .05
GATE_META = .01


def downsample(frames: np.ndarray, size: int = 32) -> np.ndarray:
    """[..., R, R, 3] uint8 → [..., size, size, 3] float64 in [0, 1] by area averaging (R divisible by size)."""
    f = np.asarray(frames, dtype=np.float64)/255.
    R = f.shape[-2]
    if R % size:
        raise ValueError(f"resolution {R} is not a multiple of {size}")
    b = R//size
    return f.reshape(f.shape[:-3]+(size, b, size, b, 3)).mean(axis=(-4, -2))


def family_folds(groups, k: int = FOLDS, seed: int = 0) -> list:
    """Deterministic by-family folds: families shuffled with a fixed seed and dealt round-robin."""
    groups = np.asarray(groups)
    fam = np.unique(groups)
    fam = fam[np.random.Generator(np.random.PCG64(seed)).permutation(fam.size)]
    fold_of = {f: i % k for i, f in enumerate(fam)}
    labels = np.array([fold_of[g] for g in groups])
    return [(np.flatnonzero(labels != i), np.flatnonzero(labels == i)) for i in range(k)]


def oof(fit_predict, X, y, groups, k: int = FOLDS) -> np.ndarray:
    """Out-of-fold predictions; fit_predict(X_train, y_train, X_test) -> y_test_hat. Rows with NaN targets are skipped."""
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(y).all(axis=-1) if y.ndim > 1 else np.isfinite(y)
    pred = np.full(y.shape, np.nan)
    for tr, te in family_folds(np.asarray(groups)[ok], k):
        idx = np.flatnonzero(ok)
        pred[idx[te]] = fit_predict(X[idx[tr]], y[idx[tr]], X[idx[te]])
    return pred


def r2_with_upper(y, yhat, groups, n_boot: int = 500, seed: int = 0, q: float = 95.) -> dict:
    y = np.asarray(y, dtype=np.float64); yhat = np.asarray(yhat, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat, groups = y[ok], yhat[ok], np.asarray(groups)[ok]
    if y.size < 10 or np.var(y) == 0:
        return {"r2": float("nan"), "upper": float("nan"), "n": int(y.size)}
    fam = np.unique(groups); index = {f: np.flatnonzero(groups == f) for f in fam}
    g = np.random.Generator(np.random.PCG64(seed)); boots = []
    for _ in range(n_boot):
        idx = np.concatenate([index[f] for f in g.choice(fam, fam.size, replace=True)])
        if np.var(y[idx]) > 0:
            boots.append(r2(y[idx], yhat[idx]))
    return {"r2": r2(y, yhat), "upper": float(np.percentile(boots, q)), "n": int(y.size)}


def _ridge(alphas=np.logspace(-2, 5, 15)):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def fp(Xtr, ytr, Xte):
        return make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xtr, ytr).predict(Xte)
    return fp


def _gbt():
    from sklearn.ensemble import HistGradientBoostingRegressor

    def fp(Xtr, ytr, Xte):
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, random_state=0).fit(Xtr, ytr).predict(Xte)
    return fp


def _cnn(epochs: int = 150, seed: int = 0):
    import torch

    def fp(Xtr, ytr, Xte):
        torch.manual_seed(seed)
        mu, sd = ytr.mean(), ytr.std()+1e-12
        xt = torch.tensor(Xtr, dtype=torch.float32).permute(0, 3, 1, 2)
        yt = torch.tensor((ytr-mu)/sd, dtype=torch.float32)
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 5, stride=2, padding=2), torch.nn.ReLU(),
                                  torch.nn.Conv2d(16, 32, 3, stride=2, padding=1), torch.nn.ReLU(),
                                  torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(epochs):
            perm = torch.randperm(len(xt))
            for b in range(0, len(xt), 128):
                i = perm[b:b+128]
                opt.zero_grad()
                loss = ((net(xt[i]).squeeze(-1)-yt[i])**2).mean()
                loss.backward(); opt.step()
        with torch.no_grad():
            out = net(torch.tensor(Xte, dtype=torch.float32).permute(0, 3, 1, 2)).squeeze(-1).numpy()
        return out*sd+mu
    return fp


def _per_column(fp, X, Y, groups, names):
    out = {}
    for j, name in enumerate(names):
        y = Y[:, j]
        out[name] = r2_with_upper(y, oof(fp, X, y, groups), groups)
    return out


def i6a(frame0_small, Y, groups, names) -> dict:
    X = frame0_small.reshape(len(frame0_small), -1)
    res = _per_column(_ridge(), X, Y, groups, names)
    return {"check": "I6a", "gate": GATE_FRAME, "results": res, "pass": all(not r["upper"] > GATE_FRAME for r in res.values())}


def i6b(frame0_small, Y, groups, names, cnn_epochs: int = 150) -> dict:
    X = frame0_small.reshape(len(frame0_small), -1)
    gbt = _per_column(_gbt(), X, Y, groups, names)
    cnn = _per_column(_cnn(cnn_epochs), frame0_small, Y, groups, names)
    ok = all(not r["upper"] > GATE_FRAME for res in (gbt, cnn) for r in res.values())
    return {"check": "I6b", "gate": GATE_FRAME, "gbt": gbt, "cnn": cnn, "pass": ok}


def i6c(frame0_small, context_small, Y, groups, names, seed: int = 0) -> dict:
    """context_small [N, F, s, s, 3] (the protocol's raw context frames). No gate: reports static / unordered / temporal shares."""
    g = np.random.Generator(np.random.PCG64(seed))
    shuffled = np.stack([c[g.permutation(len(c))] for c in context_small])
    fp = _ridge()
    out = {}
    for label, X in (("frame0", frame0_small), ("shuffled_context", shuffled), ("ordered_context", context_small)):
        out[label] = _per_column(fp, X.reshape(len(X), -1), Y, groups, names)
    return {"check": "I6c", "gate": None, "results": out}


def i6d(meta_features, Y, groups, names) -> dict:
    res = _per_column(_ridge(), np.asarray(meta_features, dtype=np.float64), Y, groups, names)
    return {"check": "I6d", "gate": GATE_META, "results": res,
            "pass": all(not r["r2"] > GATE_META for r in res.values())}

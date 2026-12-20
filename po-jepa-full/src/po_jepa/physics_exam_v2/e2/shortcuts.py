"""Shortcuts (trivial baseline predictors; PR 12.4 item 3; protocol r3 section 8; supplementary 3.5).

Inputs of every shortcut: the R1 readings of the window's true context frames c [33, N, 2] (ticks s-32 .. s), the context
actions, the window's own future actions u and its donor u'. Outputs: predicted coordinates at ticks s+H-1 and s+H for
both branches ([2, N, 2] each), later projected, rendered, encoded and read like SAR (references.render_and_read).

  N0 static            (QA1)       y = c_s
  N1 action-blind      (QA2)       identical branches: D_resp = 1 exactly (window_equal_denominator; nothing rendered)
  N3 constant velocity (QA1)       y_{s+k} = c_s + k (c_s - c_{s-1})
  N4 per-trajectory ARX(QA1, QA2)  order p in {1, 2}, ridge lambda in {0.01, 0.1, 1, 10, 100}; selected on the first 24
                                   context ticks by rolling out the last 8, refitted on the whole context; outputs clipped to
                                   the 256 px frame
  N5 pooled ARX(2)     (QA1, QA2)  per visible group, fitted on R1 readings of training-split trajectories outside the
                                   observation-model and qualification subsets; penalty from ARX_RIDGE_GRID by the 8-tick
                                   open-loop rollout error on validation windows
  N2 equation-last-3-ticks: descriptive only (not in V3); not implemented in this stage (listed as open in docs/E2.md).
State of the ARX = stacked positions (2N), input = action (2), intercept unpenalised.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constants as C

ARX_ORDERS = (1, 2)
ARX_LAMBDAS = (.01, .1, 1., 10., 100.)


def static(c, H):
    y = np.asarray(c, np.float64)[-1]
    return np.stack([y, y])


def constant_velocity(c, H):
    c = np.asarray(c, np.float64)
    v = c[-1]-c[-2]
    return np.stack([c[-1]+(H-1)*v, c[-1]+H*v])


def _design(x, u, p):
    """x [T, D] readings, u [T-1, 2] actions between them -> rows for targets x[p..T-1]."""
    T = len(x)
    rows = [np.concatenate([x[t-k] for k in range(p)]+[u[t-1], [1.]]) for t in range(p, T)]
    # row for target x[t] uses x[t-1 .. t-p] and u[t-1]
    rows = [np.concatenate([x[t-1-k] for k in range(p)]+[u[t-1], [1.]]) for t in range(p, T)]
    return np.asarray(rows), x[p:]


def ridge_fit(X, Y, lam):
    D = X.shape[1]
    P = np.eye(D)*lam; P[-1, -1] = 0.            # intercept unpenalised
    return np.linalg.solve(X.T@X+P, X.T@Y)


def rollout(W, hist, u_future, p):
    """hist [>= p, D] last readings (oldest first), u_future [H, 2] -> [H, D] predictions."""
    h = [np.asarray(v, np.float64) for v in hist[-p:]]
    out = []
    for t in range(len(u_future)):
        row = np.concatenate([h[-1-k] for k in range(p)]+[u_future[t], [1.]])
        nxt = row@W
        out.append(nxt); h.append(nxt)
    return np.asarray(out)


def per_trajectory_arx(c, u_ctx, u_future_branches, H):
    """N4. c [33, N, 2], u_ctx [32, 2] (u_{s-32} .. u_{s-1}); u_future_branches: list of [H, 2] -> list of [2, N, 2]."""
    c = np.asarray(c, np.float64); N = c.shape[1]
    x = c.reshape(len(c), -1)
    best = None
    for p in ARX_ORDERS:
        for lam in ARX_LAMBDAS:
            X, Y = _design(x[:25], u_ctx[:24], p)
            W = ridge_fit(X, Y, lam)
            pred = rollout(W, x[:25], u_ctx[24:32], p)
            err = float(np.linalg.norm(pred-x[25:33], axis=1).sum())
            if best is None or err < best[0]-1e-12:
                best = (err, p, lam)
    _, p, lam = best
    X, Y = _design(x, u_ctx, p)
    W = ridge_fit(X, Y, lam)
    out = []
    for uf in u_future_branches:
        pr = np.clip(rollout(W, x, uf, p), 0., 256.).reshape(-1, N, 2)
        out.append(np.stack([pr[H-2] if H >= 2 else c[-1], pr[H-1]]))
    return out, {"order": p, "lambda": lam}


@dataclass
class PooledARX:
    group: str
    W: np.ndarray
    lam: float
    p: int = C.ARX_ORDER

    def predict(self, c, u_future_branches, H):
        c = np.asarray(c, np.float64); N = c.shape[1]
        x = c.reshape(len(c), -1)
        out = []
        for uf in u_future_branches:
            pr = np.clip(rollout(self.W, x, uf, self.p), 0., 256.).reshape(-1, N, 2)
            out.append(np.stack([pr[H-2] if H >= 2 else c[-1], pr[H-1]]))
        return out


def fit_pooled(group, train_reads, train_u, val_windows, p=C.ARX_ORDER, grid=C.ARX_RIDGE_GRID) -> PooledARX:
    """train_reads: list of [65, N, 2] R1 readings of training trajectories; train_u: list of [64, 2].
    val_windows: list of (c [33, N, 2], u_future [8, 2], y_true [8, N, 2]) for penalty selection."""
    Xs, Ys = [], []
    for r, u in zip(train_reads, train_u):
        x = np.asarray(r, np.float64).reshape(len(r), -1)
        X, Y = _design(x, np.asarray(u, np.float64), p)
        Xs.append(X); Ys.append(Y)
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    best = None
    for lam in grid:
        W = ridge_fit(X, Y, lam)
        err = 0.
        for c, uf, yt in val_windows:
            x = np.asarray(c, np.float64).reshape(len(c), -1)
            err += float(np.linalg.norm(rollout(W, x, uf, p)-np.asarray(yt).reshape(len(yt), -1), axis=1).sum())
        if best is None or err < best[0]:
            best = (err, lam, W)
    return PooledARX(group, best[2], best[1], p)

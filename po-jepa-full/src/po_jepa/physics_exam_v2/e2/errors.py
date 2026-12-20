"""Per-window errors and per-trajectory cluster sums (PR 12.2, supplementary 3.2).

QA1:  e_w = ||yhat_w - y_w||_2,                              d_w = ||y_w - y_{s,w}||_2
QA2:  e_w = ||(yhat_w(u') - yhat_w(u)) - (y_w(u') - y_w(u))||_2,   d_w = ||y_w(u') - y_w(u)||_2
Multi-body states are stacked into one vector (every body's x, y in appearance order). y are simulator-truth positions in
pixels; yhat are readouts (R1 or R2) of the answer's endpoint features. D = sum_w e_w / sum_w d_w (ratio of sums).
"""
from __future__ import annotations

import numpy as np


def _flat(a):
    a = np.asarray(a, np.float64)
    return a.reshape(a.shape[0], -1)


def qa1(yhat, y):
    """[W, N, 2] readout and truth endpoints -> e_w [W]."""
    yhat, y = _flat(yhat), _flat(y)
    if yhat.shape != y.shape:
        raise ValueError(f"readout {yhat.shape} and truth {y.shape} differ")
    return np.linalg.norm(yhat-y, axis=1)


def qa1_denominator(y, y_start):
    return np.linalg.norm(_flat(y)-_flat(y_start), axis=1)


def qa2(yhat_u, yhat_cf, y_u, y_cf):
    """Response error of the two branches -> e_w [W]."""
    a = _flat(yhat_cf)-_flat(yhat_u)
    b = _flat(y_cf)-_flat(y_u)
    if a.shape != b.shape:
        raise ValueError("branch shapes differ")
    return np.linalg.norm(a-b, axis=1)


def qa2_denominator(y_u, y_cf):
    return np.linalg.norm(_flat(y_cf)-_flat(y_u), axis=1)


def per_trajectory(values, window_trajectory, trajectory_ids, mask=None):
    """Sum window values per trajectory in the order of trajectory_ids [n]; trajectories without (kept) windows give 0
    and stay clusters. window_trajectory [W] are trajectory ids; mask [W] bool selects the scored windows."""
    values = np.asarray(values, np.float64)
    wt = np.asarray(window_trajectory, np.int64)
    if values.shape != wt.shape:
        raise ValueError("values and window trajectories must be [W]")
    if mask is not None:
        mask = np.asarray(mask, bool)
        values, wt = values[mask], wt[mask]
    ids = np.asarray(trajectory_ids, np.int64)
    pos = {int(t): i for i, t in enumerate(ids)}
    if len(pos) != len(ids):
        raise ValueError("duplicate trajectory ids")
    out = np.zeros(len(ids))
    try:
        idx = np.fromiter((pos[int(t)] for t in wt), np.int64, len(wt))
    except KeyError as e:
        raise ValueError(f"window of trajectory {e} is not in trajectory_ids") from None
    np.add.at(out, idx, values)
    return out


def ratio(E, M):
    E, M = np.asarray(E, np.float64), np.asarray(M, np.float64)
    s = M.sum()
    return float(E.sum()/s) if s > 0 else float("nan")

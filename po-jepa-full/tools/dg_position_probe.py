"""SSTR2 gate (b), evaluation only, CPU, no training: does the dg coarse input actually carry the position that the
2x2 block mean loses?

Background (unified plan §2.4, merge-thread notes 2026-12-15): the dg switch value gives the coarse branch, besides the
2x2 block mean of the 16x16 tokens, the two first moments of each block (x and y half differences, docs/segments/SSTR2.md),
read in through the same W_in and a zero-initialised d x d matrix per moment (model.COARSE_MOMENTS):
    X_0 = mean W_in^T + (m_x W_in^T) Lam_x + (m_y W_in^T) Lam_y
Gate (b) asks before any training run whether the moments, once projected by W_in, still carry the light-spot position that
the block mean loses, and whether the compressed X_0 lets a linear probe read it. Inputs compared (all token features first
reduced E -> d by one fixed linear map P):
    fine      16x16 tokens, d channels each                     (upper reference)
    mean      8x8 block means                                    (what the coarse branch sees with dg off)
    moments   8x8 block means + projected m_x, m_y (3d channels) (all of DG1's information after P, no compression)
    dg        8x8 compressed X_0 above (d channels); Lam and the probe are fitted together by alternating least squares
P is --read-in (a [d, E] .npy W_in, e.g. the one the encoder small test derived) or, when not given, the top-d principal
directions of the training-split fine tokens (PCA read-in; the plan's "PCA to 64 first").
What it does and does not show: it tests whether W_in projects the moments' position signal away. It does not show that
the dynamics can use the signal; that needs a training run (T1 shrinkage attribution, coarse-grid physics readouts).

Diagnostics (--channel-diagnostics, default on): the first design used one gain per channel instead of Lam. A per-channel gain
only rescales each channel's own content, so it can separate the in-block sign only when the position signal is spread over
several channels with different gains; it depends on the read-in basis (synthetic positive control: PCA read-in recovers 8%,
the same read-in with its channels randomly rotated 98%). Rows dg_channel and dg_channel_rotated show that dependence; the
full-rank Lam absorbs any rotation of the read-in, so row dg does not depend on the basis.

Probe: ridge regression from the flattened tokens to the position columns of states.npy; ridge strength picked on the
validation split from --alphas (the dg gain lam is fitted on the validation split too, see fit_dg), error reported on the test split (RMSE over samples and position columns, in the units
of states.npy). Splits are contiguous blocks (60/20/20); with --groups whole trajectories, so one trajectory never spans two
splits. The gate is read only with --groups (frame blocks can cut a trajectory at a boundary; gate_b_pass is then null).

Reading line (pre-registered in docs/segments/SSTR2.md before any run):
    recovered = (err_mean - err_dg) / (err_mean - err_fine)
    (b) passes when the block mean really loses position, err_mean >= (1 + --gap) * err_fine (default gap 0.10), AND the
    compressed input wins back at least half of it, recovered >= 0.5. If the block mean is already close to the fine grid
    the position is not lost in the real features and dg stays off.

Inputs: --features stack.npy, [M, 256, E] or [M, 16, 16, E] (row-major tokens, y then x, as the cache);
        --states states.npy [M, S]; --position-columns e.g. 0,1.
Output: one JSON (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

GRID = 16


def block_moments(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[M, 16, 16, C] -> (mean, m_x, m_y), each [M, 8, 8, C]. Same definition as geometry.block_moments: a block's four
    values are a[r, c] = mean + s_x m_x + s_y m_y + s_x s_y h with s = -1 for the first and +1 for the second row/column."""
    a = tokens.reshape(tokens.shape[0], GRID//2, 2, GRID//2, 2, tokens.shape[-1])
    mean = a.mean(axis=(2, 4))
    m_x = (a[:, :, :, :, 1]-a[:, :, :, :, 0]).mean(axis=2)/2.
    m_y = (a[:, :, 1]-a[:, :, 0]).mean(axis=3)/2.
    return mean, m_x, m_y


def splits(m: int, groups: np.ndarray | None, fractions=(.6, .2)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contiguous train/val/test index sets. With groups: whole groups in order of first appearance."""
    if groups is None:
        a, b = int(round(m*fractions[0])), int(round(m*(fractions[0]+fractions[1])))
        index = np.arange(m)
        return index[:a], index[a:b], index[b:]
    order = list(dict.fromkeys(groups.tolist()))
    a, b = int(round(len(order)*fractions[0])), int(round(len(order)*(fractions[0]+fractions[1])))
    parts = (set(order[:a]), set(order[a:b]), set(order[b:]))
    return tuple(np.flatnonzero([g in p for g in groups.tolist()]) for p in parts)


class RidgePath:
    """Centered ridge, all ridge strengths from one eigendecomposition: of the training Gram matrix (dual) when there are
    more features than training samples, else of X^T X (primal). alpha is relative to the mean eigenvalue scale
    (trace / n_train), so both forms give the same coefficients."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.mx, self.my = x.mean(0), y.mean(0)
        xc = x-self.mx
        self.dual = xc.shape[1] > xc.shape[0]
        matrix = xc@xc.T if self.dual else xc.T@xc
        self.scale = np.trace(matrix)/len(x)
        self.values, self.vectors = np.linalg.eigh(matrix)
        target = y-self.my
        self.projected = self.vectors.T@(target if self.dual else xc.T@target)
        self.xc = xc if self.dual else None

    def coef(self, alpha: float) -> np.ndarray:
        solved = self.vectors@(self.projected/(self.values+alpha*self.scale)[:, None])
        return self.xc.T@solved if self.dual else solved

    def predict(self, x: np.ndarray, coef: np.ndarray) -> np.ndarray:
        return (x-self.mx)@coef+self.my


def rmse(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p-y)**2)))


def probe(x: np.ndarray, y: np.ndarray, parts, alphas) -> dict:
    """Fit on train, pick alpha on val, report test error (coef and centering kept for the dg lam step)."""
    train, val, test = parts
    path = RidgePath(x[train], y[train])
    scores = []
    for a in alphas:
        coef = path.coef(a)
        scores.append((rmse(path.predict(x[val], coef), y[val]), a, coef))
    val_rmse, best, coef = min(scores, key=lambda r: r[0])
    return dict(alpha=best, val_rmse=val_rmse, test_rmse=rmse(path.predict(x[test], coef), y[test]),
                _coef=coef, _mx=path.mx, _my=path.my)


def public(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def fit_dg(mean: np.ndarray, m_x: np.ndarray, m_y: np.ndarray, y: np.ndarray, parts, alphas, iterations: int,
           gain: str = "matrix") -> dict:
    """Alternating fit of the compressed coarse input and the ridge probe on it:
        matrix  X_0 = mean + m_x Lam_x + m_y Lam_y   (Lam in R^{d x d}, the model's read-in, model.COARSE_MOMENTS)
        channel X_0 = mean + lam_x * m_x + lam_y * m_y (per channel; the first design, kept as a diagnostic)
    mean, m_x, m_y: [M, T, d] (already read in). Starts from Lam = 0 (dg off: the first iterate is the mean probe).
    probe step: ridge on train, alpha on val. Lam step: with that probe fixed, least squares for Lam (prediction is linear
    in Lam) on the training split when it has more samples than the probe has features (the probe does not interpolate
    it), else on the validation split. The iterate with the lowest validation error is kept (the first one is the mean
    probe, so dg never reports worse than mean on val). Every iterate computes its test error, but selection reads only
    val; the reported test error is the kept iterate's. When Lam is fitted on val, val is no longer an independent check for
    dg (its labels were used twice); the gate reads test, which no row ever fits on."""
    train, val, test = parts
    m, t, d = mean.shape
    fit_on = train if len(train) > t*d else val
    shape = (2, d, d) if gain == "matrix" else (2, d)
    lam = np.zeros(shape)

    def compressed(lam):
        if gain == "matrix":
            return mean+m_x@lam[0]+m_y@lam[1]
        return mean+lam[0]*m_x+lam[1]*m_y

    history, best = [], None
    for step in range(iterations+1):
        x0 = compressed(lam).reshape(m, t*d)
        result = probe(x0, y, parts, alphas)
        history.append(result["val_rmse"])
        if best is None or result["val_rmse"] < best[0]["val_rmse"]:
            best = (result, lam.copy(), step)
        if step == iterations:
            break
        w = result["_coef"].reshape(t, d, -1)                 # [T, d, S]
        base = (mean[fit_on].reshape(len(fit_on), t*d)-result["_mx"])@result["_coef"]+result["_my"]
        if gain == "matrix":
            # p[m, s] = base + sum_{p, c} Lam_k[p, c] * (sum_t M_k[m, t, p] W[t, c, s])
            design = np.concatenate([np.einsum("mtp,tcs->mspc", a[fit_on], w).reshape(len(fit_on), w.shape[2], d*d)
                                     for a in (m_x, m_y)], axis=2)
        else:
            design = np.concatenate([np.einsum("mtc,tcs->msc", a[fit_on], w) for a in (m_x, m_y)], axis=2)
        a = design.reshape(-1, design.shape[2])               # rows = (sample, column)
        b = (y[fit_on]-base).reshape(-1)
        normal = a.T@a
        reg = 1e-6*np.trace(normal)/len(normal)+1e-300          # conditioning only
        lam = np.linalg.solve(normal+reg*np.eye(len(normal)), a.T@b).reshape(shape)
    result, lam, step = best
    return dict(public(result), gain=gain, lam_fitted_on="train" if fit_on is train else "val", kept_iteration=step,
                val_history=history, lam_abs_mean=float(np.abs(lam).mean()))


def read_in(fine_tokens_train: np.ndarray, d: int, path: str | None) -> tuple[np.ndarray, str]:
    """[d, E] map: the given W_in, or the top-d principal directions of the training tokens."""
    if path is not None:
        w = np.load(path).astype(np.float64)
        if w.ndim != 2 or w.shape[1] != fine_tokens_train.shape[-1]:
            raise ValueError("--read-in must be a [d, E] array matching the feature width")
        return w, f"given:{path}"
    flat = fine_tokens_train.reshape(-1, fine_tokens_train.shape[-1])
    flat = flat-flat.mean(0)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    return vt[:d], "pca"


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--features", required=True)
    parser.add_argument("--states", required=True)
    parser.add_argument("--position-columns", required=True, help="comma-separated columns of states.npy (e.g. 0,1)")
    parser.add_argument("--groups", help="[M] .npy of trajectory ids for grouped splits; required for gate_b_pass (without it the "
                        "result is a diagnostic and gate_b_pass is null)")
    parser.add_argument("--read-in", help="optional [d, E] .npy W_in; default PCA of the training tokens")
    parser.add_argument("--dims", type=int, default=64)
    parser.add_argument("--alphas", default="1e-4,1e-3,1e-2,1e-1,1,10")
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--gap", type=float, default=.10)
    parser.add_argument("--channel-diagnostics", action=argparse.BooleanOptionalAction, default=True,
                        help="also fit the per-channel gain, in the read-in basis and rotated (rows dg_channel, dg_channel_rotated)")
    parser.add_argument("--pca-sample", type=int, default=50000, help="tokens used to fit the PCA read-in")
    parser.add_argument("--chunk", type=int, default=64, help="frames read and reduced at a time (memory)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    features = np.load(args.features, mmap_mode="r")
    if features.ndim == 3:
        if features.shape[1] != GRID*GRID:
            raise ValueError("features must be [M, 256, E] or [M, 16, 16, E]")
        features = features.reshape(features.shape[0], GRID, GRID, features.shape[-1])
    if features.ndim != 4 or features.shape[1:3] != (GRID, GRID):
        raise ValueError("features must be [M, 256, E] or [M, 16, 16, E]")
    states = np.load(args.states)
    columns = [int(c) for c in args.position_columns.split(",")]
    y = np.asarray(states, dtype=np.float64)[:, columns]
    if len(y) != len(features) or not np.isfinite(y).all():
        raise ValueError("states must have one finite row per feature sample")
    groups = None if args.groups is None else np.load(args.groups)
    if groups is not None and (groups.shape != (len(y),)):
        raise ValueError("--groups must be one trajectory id per sample")
    parts = splits(len(y), groups)
    if groups is not None:
        ids = [set(groups[p].tolist()) for p in parts]
        if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
            raise ValueError("a trajectory spans two splits")
    alphas = [float(a) for a in args.alphas.split(",")]
    rng = np.random.default_rng(0)
    # memory: never materialise the whole [M, 256, E] array in float64 (E = 1408: tens of GB). The PCA read-in is fitted on
    # --pca-sample tokens drawn from the training frames; the E -> d reduction runs in chunks of --chunk frames.
    train_frames = np.sort(parts[0])
    per_frame = max(1, math.ceil(args.pca_sample/len(train_frames)))
    tokens = []
    for start in range(0, len(train_frames), args.chunk):
        block = np.asarray(features[train_frames[start:start+args.chunk]], dtype=np.float32).reshape(-1, GRID*GRID, features.shape[-1])
        pick = rng.choice(GRID*GRID, size=min(per_frame, GRID*GRID), replace=False)
        tokens.append(block[:, pick].reshape(-1, features.shape[-1]).astype(np.float64))
    train_tokens = np.concatenate(tokens)
    if len(train_tokens) > args.pca_sample:      # uniform over the training frames (Codex SSTR2: a head cut favoured the early frames)
        train_tokens = train_tokens[np.sort(rng.choice(len(train_tokens), size=args.pca_sample, replace=False))]
    del tokens
    w, source = read_in(train_tokens, args.dims, args.read_in)
    del train_tokens
    reduced = np.concatenate([np.einsum("mhwe,de->mhwd", np.asarray(features[i:i+args.chunk], dtype=np.float32).astype(np.float64), w)
                              for i in range(0, len(features), args.chunk)])   # [M, 16, 16, d]
    mean, m_x, m_y = block_moments(reduced)
    m, d = len(y), w.shape[0]
    rows = dict(
        fine=public(probe(reduced.reshape(m, -1), y, parts, alphas)),
        mean=public(probe(mean.reshape(m, -1), y, parts, alphas)),
        moments=public(probe(np.concatenate((mean, m_x, m_y), axis=-1).reshape(m, -1), y, parts, alphas)),
        dg=fit_dg(mean.reshape(m, -1, d), m_x.reshape(m, -1, d), m_y.reshape(m, -1, d), y, parts, alphas, args.iterations))
    if args.channel_diagnostics:
        # the first (per-channel) design, as a diagnostic: in the read-in's own basis and after a fixed random orthogonal mix of
        # the d channels (fine/mean/moments/dg are unchanged by such a mix, the per-channel gain is not; module docstring)
        rows["dg_channel"] = fit_dg(mean.reshape(m, -1, d), m_x.reshape(m, -1, d), m_y.reshape(m, -1, d), y, parts, alphas,
                                    args.iterations, gain="channel")
        q = np.linalg.qr(np.random.default_rng(1).normal(size=(d, d)))[0]
        rot = [a.reshape(m, -1, d)@q for a in (mean, m_x, m_y)]
        rows["dg_channel_rotated"] = fit_dg(*rot, y, parts, alphas, args.iterations, gain="channel")
    err = {k: v["test_rmse"] for k, v in rows.items()}
    gap = err["mean"]-err["fine"]
    lost = err["mean"] >= (1.+args.gap)*err["fine"]
    recovered = (err["mean"]-err["dg"])/gap if gap > 0 else float("nan")
    recovery = {k: ((err["mean"]-v)/gap if gap > 0 else float("nan")) for k, v in err.items() if k not in ("fine", "mean")}
    result = dict(tool="dg_position_probe", features=str(args.features), states=str(args.states), position_columns=columns,
                  samples=m, split_sizes=[len(p) for p in parts], read_in=source, dims=d, rows=rows,
                  test_rmse=err, position_lost_by_mean=bool(lost), recovered_by_dg=recovered, recovered=recovery,
                  grouped_split=groups is not None,
                  # Codex SSTR2 P2-2: frame splits let neighbouring frames of one trajectory sit in train and test, so without
                  # --groups the gate is not read (diagnostic numbers only)
                  gate_b_pass=(bool(lost and math.isfinite(recovered) and recovered >= .5) if groups is not None else None),
                  line=dict(gap=args.gap, recovered=.5))
    tmp = out.with_suffix(out.suffix+".partial")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.rename(out)
    print(json.dumps(dict(test_rmse=err, position_lost_by_mean=result["position_lost_by_mean"],
                          recovered=recovery, gate_b_pass=result["gate_b_pass"]), indent=2))
    return result


if __name__ == "__main__":
    main()

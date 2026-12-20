"""Readers (supplementary 3.3; PR 12.3; addendum item 4).

R1  the standard reader: per-token affine-free LayerNorm (eps 1e-5) of the frozen encoder tokens, flattened ("full",
    256 x 1408), dual ridge regression to the stacked body positions in pixels, one shared lambda chosen by 5-fold
    trajectory-grouped CV (the runtime.state_readout rule: lambda = trace(K~)/n * 10^e, e in tubelet_probe.LAMBDA_EXPONENTS,
    best pooled CV R^2). One R1 per (system, visible group), fitted on the validation split's true frames of that group.
    The gram matrix is accumulated over feature chunks of CHUNK dimensions: each chunk product in float32 with "highest"
    matmul precision (no TF32), accumulated in float64 [自定: a float64 product over 360448 dimensions costs about
    3e16 flops per group; the float32 chunk error is reported by `gram_precision_check`].
    sigma_px: per-coordinate RMS of the out-of-fold residuals at the selected lambda (each frame predicted by a reader
    that did not see its trajectory), = the "held-out validation frames not used to fit the reader" of section 3.3.
R2  candidates in registered order: a reader registered in the exam specification for the scene (none exists for the
    v1.4 scenes; the slot is kept so a registration can be added), kNN (k from KNN_KS by trajectory-fold CV), two-layer
    MLP (width MLP_WIDTH, early stopping on MLP_HOLDOUT of the fitting trajectories). Both on "pool4" LN features
    (4 x 4 token average, 22528 dims) [自定]. All fitted on validation features; selection on the reader-qualification set
    (slots.qualify_r2), never on the certification set.
Routing: the visible group of a window is decided from its context frames x_{s-32} .. x_s only, by a nearest-centroid
    classifier on the mean LN token of the context frames, fitted on validation; it must agree 100% with the registered
    group on validation frames out of fold (`Router.check`), otherwise the system's slots are "not certified (routing)".

Fitting frames: ticks FIT_TICKS of every validation trajectory of the group [自定: every second tick, 33 per trajectory].
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ... import tubelet_probe
from ...runtime import state_readout
from . import constants as C

LN_EPS = state_readout.LN_EPS
LAMBDA_EXPONENTS = state_readout.LAMBDA_EXPONENTS
FOLDS = state_readout.FOLDS
FIT_TICKS = tuple(range(0, 65, 2))
CHUNK = 32768
TOKENS, WIDTH = 256, 1408


def ln_tokens(z) -> torch.Tensor:
    z = torch.as_tensor(np.asarray(z) if not torch.is_tensor(z) else z).float()
    if z.shape[-2:] != (TOKENS, WIDTH):
        raise ValueError(f"features must be [..., {TOKENS}, {WIDTH}], got {tuple(z.shape)}")
    return F.layer_norm(z, (WIDTH,), eps=LN_EPS)


def feats(z, kind: str) -> torch.Tensor:
    """[n, 256, 1408] -> LN readout features [n, d] float32 (kind full / pool4 / mean)."""
    z = ln_tokens(z)
    return tubelet_probe.readout(z.reshape(-1, TOKENS, WIDTH), kind)


def _raw_z(root, tid: int) -> np.ndarray:
    """Encoded cache of one trajectory: <root>/<tid:04d>/raw_z.npy, [65, 256, 1408] (ticks 0..64). UNCHECKED: the only
    caller is pipeline.load_z, which checks the encoder provenance first (review E2-fix1 F1); use that (or
    io.load_features) everywhere else."""
    p = Path(root)/f"{int(tid):04d}"/"raw_z.npy"
    return np.load(p, mmap_mode="r")


# ———————————————————— dual ridge ————————————————————
def _gram_rows(blocks, device):
    """K = X X^T over feature chunks (float32 chunk products, float64 accumulation). blocks: list of [n_b, d] float32."""
    X = torch.cat([torch.as_tensor(b) for b in blocks]).float()
    mean = X.double().mean(0).float()
    n = X.shape[0]
    K = torch.zeros(n, n, dtype=torch.float64, device=device)
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for s in range(0, X.shape[1], CHUNK):
            xc = (X[:, s:s+CHUNK]-mean[s:s+CHUNK]).to(device)
            K += (xc@xc.T).double()
    finally:
        torch.set_float32_matmul_precision(before)
    return K.cpu().numpy(), X, mean


@dataclass
class Reader:
    """Linear (ridge) reader: read(z) = (feats(z) - mean_x) @ W + mean_y, reshaped to [n, N, 2]; or a kNN / MLP reader."""
    kind: str                     # "ridge", "knn", "mlp"
    group: str
    n_bodies: int
    feature_kind: str
    params: dict
    sigma_px: float = float("nan")
    record: dict = field(default_factory=dict)

    @torch.no_grad()
    def read(self, z) -> np.ndarray:
        x = feats(z, self.feature_kind)
        if self.kind == "ridge":
            out = ((x.double()-self.params["mean_x"].double())@self.params["W"].double()).numpy()+self.params["mean_y"]
        elif self.kind == "knn":
            d = torch.cdist(x, self.params["x"])
            idx = d.topk(self.params["k"], largest=False).indices.numpy()
            out = self.params["y"][idx].mean(1)
        elif self.kind == "mlp":
            net = self.params["net"]
            out = (net((x-self.params["mu"])/self.params["sd"]).double().numpy()*self.params["y_sd"]+self.params["y_mu"])
        else:
            raise ValueError(self.kind)
        if not np.isfinite(out).all():
            raise ValueError(f"{self.kind} reader of {self.group} produced non-finite readouts")
        return out.reshape(-1, self.n_bodies, 2)

    def save(self, path):
        path = Path(path); path.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": self.kind, "group": self.group, "n_bodies": self.n_bodies, "feature_kind": self.feature_kind,
                    "params": self.params, "sigma_px": self.sigma_px, "record": self.record}, path/"reader.pt")
        (path/"reader.json").write_text(json.dumps({k: v for k, v in self.record.items()}, indent=1, default=str))

    @classmethod
    def load(cls, path):
        d = torch.load(Path(path)/"reader.pt", weights_only=False)
        return cls(d["kind"], d["group"], d["n_bodies"], d["feature_kind"], d["params"], d["sigma_px"], d["record"])


def fit_ridge(z, positions, trajectory_ids, *, group: str, feature_kind: str = "full", device="cpu") -> Reader:
    """z [n, 256, 1408] true-frame features, positions [n, N, 2] truth (px), trajectory_ids [n] (CV folds by id mod 5).
    -> R1 with sigma_px = per-coordinate out-of-fold RMS at the selected lambda."""
    pos = np.asarray(positions, np.float64)
    n, N = pos.shape[0], pos.shape[1]
    y = pos.reshape(n, 2*N)
    groups = np.asarray(trajectory_ids, np.int64)
    if len(set(groups.tolist())) < 2:
        raise ValueError(f"{group}: R1 needs at least 2 validation trajectories")
    X = feats(z, feature_kind)
    K, X, mean = _gram_rows([X], device)
    choice = state_readout.select_lambda(K, y, groups)
    sst = float(((y-y.mean(0))**2).sum())
    sigma = math.sqrt(max(0., 1.-choice["cv_r2"][choice["best"]])*sst/y.size)
    rows = np.arange(n)
    vecs, evals, proj, mean_y, scale = tubelet_probe._ridge_fit(K, y, rows)
    lam = scale*10.**choice["lambda_exponent"]
    alpha = torch.from_numpy(vecs@(proj/(evals+lam)[:, None]))
    W = torch.zeros(X.shape[1], y.shape[1], dtype=torch.float64)
    for s in range(0, X.shape[1], CHUNK):
        W[s:s+CHUNK] = (X[:, s:s+CHUNK].double()-mean[s:s+CHUNK].double()).T@alpha
    rec = {"group": group, "kind": "ridge", "feature_kind": feature_kind, "samples": int(n),
           "trajectories": int(len(set(groups.tolist()))), "lambda_exponent": choice["lambda_exponent"],
           "lambda_at_grid_edge": choice["at_grid_edge"], "cv_r2": choice["cv_r2"][choice["best"]], "sigma_px": sigma,
           "folds": choice["folds"]}
    return Reader("ridge", group, N, feature_kind, {"W": W.float(), "mean_x": mean, "mean_y": mean_y}, sigma, rec)


fit_r1 = fit_ridge


def gram_precision_check(z, device="cpu") -> float:
    """Max relative difference between the float32-chunk gram and a float64 gram on the given features (report only)."""
    X = feats(z, "full")
    K32, _, _ = _gram_rows([X], device)
    Xd = X.double(); Xd = Xd-Xd.mean(0)
    K64 = (Xd@Xd.T).numpy()
    return float(np.abs(K32-K64).max()/max(np.abs(K64).max(), 1e-300))


def fit_knn(z, positions, trajectory_ids, *, group: str, ks=C.KNN_KS) -> Reader:
    pos = np.asarray(positions, np.float64); n, N = pos.shape[:2]
    y = pos.reshape(n, 2*N)
    x = feats(z, "pool4")
    g = np.asarray(trajectory_ids) % FOLDS
    sse = {k: 0. for k in ks}
    for f in range(FOLDS):
        te, tr = np.flatnonzero(g == f), np.flatnonzero(g != f)
        if not len(te) or not len(tr):
            continue
        d = torch.cdist(x[te], x[tr])
        order = d.argsort(1).numpy()
        for k in ks:
            if k > len(tr):
                continue
            pred = y[tr][order[:, :k]].mean(1)
            sse[k] += float(((pred-y[te])**2).sum())
    k = min((k for k in ks if k <= n-1), key=lambda k: (sse[k], k))
    sigma = math.sqrt(sse[k]/y.size)
    rec = {"group": group, "kind": "knn", "k": int(k), "cv_sse": sse, "sigma_px": sigma, "samples": int(n)}
    return Reader("knn", group, N, "pool4", {"x": x, "y": y, "k": int(k)}, sigma, rec)


def fit_mlp(z, positions, trajectory_ids, *, group: str, width=C.MLP_WIDTH, seed=20261221, epochs=400) -> Reader:
    pos = np.asarray(positions, np.float64); n, N = pos.shape[:2]
    y = pos.reshape(n, 2*N)
    x = feats(z, "pool4")
    tids = np.asarray(trajectory_ids)
    uniq = np.unique(tids)
    g = np.random.default_rng(seed)
    hold = set(g.choice(uniq, max(1, int(round(C.MLP_HOLDOUT*len(uniq)))), replace=False).tolist())
    te = np.array([t in hold for t in tids]); tr = ~te
    mu, sd = x[tr].mean(0), x[tr].std(0)+1e-6
    y_mu, y_sd = y[tr].mean(0), y[tr].std(0)+1e-6
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], width), torch.nn.GELU(), torch.nn.Linear(width, 2*N))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt = (x[tr]-mu)/sd, torch.from_numpy((y[tr]-y_mu)/y_sd).float()
    xv, yv = (x[te]-mu)/sd, torch.from_numpy((y[te]-y_mu)/y_sd).float()
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        loss = ((net(xt)-yt)**2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(xv)-yv)**2).mean())
        if v < best-1e-6:
            best, best_state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 30:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        pred = net(xv).double().numpy()*y_sd+y_mu
    sigma = math.sqrt(float(((pred-y[te])**2).mean()))
    rec = {"group": group, "kind": "mlp", "width": width, "epochs": ep+1, "holdout_trajectories": len(hold),
           "sigma_px": sigma, "samples": int(n)}
    return Reader("mlp", group, N, "pool4", {"net": net, "mu": mu, "sd": sd, "y_mu": y_mu, "y_sd": y_sd}, sigma, rec)


def r2_candidates(z, positions, trajectory_ids, *, group: str, registered=None):
    """R2 candidates in registered order (addendum item 4): registered reader (if any), kNN, MLP."""
    out = []
    if registered is not None:
        out.append(("registered", registered))
    out.append(("knn", fit_knn(z, positions, trajectory_ids, group=group)))
    out.append(("mlp", fit_mlp(z, positions, trajectory_ids, group=group)))
    return out


# ———————————————————— routing ————————————————————
@dataclass
class Router:
    """Nearest-centroid routing on the mean LN token averaged over a window's context frames."""
    groups: tuple
    centroids: np.ndarray
    record: dict = field(default_factory=dict)

    @staticmethod
    def descriptor(context_z) -> np.ndarray:
        """context_z [33, 256, 1408] (frames x_{s-32} .. x_s) -> [1408]."""
        return feats(context_z, "mean").double().mean(0).numpy()

    @classmethod
    def fit(cls, descriptors, labels):
        d = np.asarray(descriptors, np.float64); lab = np.asarray(labels)
        groups = tuple(sorted(set(lab.tolist())))
        cent = np.stack([d[lab == g].mean(0) for g in groups])
        return cls(groups, cent)

    def route(self, descriptors) -> np.ndarray:
        d = np.atleast_2d(np.asarray(descriptors, np.float64))
        dist = ((d[:, None, :]-self.centroids[None])**2).sum(-1)
        return np.asarray(self.groups)[dist.argmin(1)]

    def check(self, descriptors, labels, trajectory_ids) -> dict:
        """Out-of-fold agreement (folds by trajectory id mod 5) and in-sample agreement; certified only if both are 1."""
        d = np.asarray(descriptors, np.float64); lab = np.asarray(labels); f = np.asarray(trajectory_ids) % FOLDS
        oof = np.empty(len(lab), dtype=object)
        for k in range(FOLDS):
            te, tr = f == k, f != k
            if not te.any():
                continue
            if len(set(lab[tr].tolist())) < len(self.groups):
                oof[te] = self.route(d[te])
            else:
                oof[te] = Router.fit(d[tr], lab[tr]).route(d[te])
        ins = self.route(d)
        rec = {"n": int(len(lab)), "oof_agreement": float(np.mean(oof == lab)), "in_sample_agreement": float(np.mean(ins == lab)),
               "groups": list(self.groups)}
        rec["certified"] = bool(rec["oof_agreement"] == 1. and rec["in_sample_agreement"] == 1.)
        self.record = rec
        return rec

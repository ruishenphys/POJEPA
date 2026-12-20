"""Observation model of R1 readings (PR 12.3; addendum item 1), used by SAR's likelihood and the known-form fit's weights.

Residual of one body at tick t: r_t = R1(z_t) - y_t (2-vector, pixels), on true frames of registered training-split
trajectories the reader never saw (OBS_FIT_IDS; checked on OBS_CHECK_IDS).
  - position bins: the 256 px canvas cut into OBS_BINS x OBS_BINS cells by the body's true position;
  - AR(1): r_t = Phi r_{t-1} + e_t with one 2 x 2 Phi per visible group (least squares over all bodies and bins), shrunk
    to spectral radius <= OBS_RHO_MAX if needed;
  - innovations e_t ~ multivariate Student-t(nu, 0, S_bin), S_bin the innovation scatter of the bin (bins with fewer than
    MIN_BIN innovations use the pooled scatter), one nu per group chosen by maximum likelihood on the grid NU_GRID;
  - initial residual r_0: drawn from the empirical residuals of the same bin (density: Student-t with the bin's marginal
    residual scatter, used for the likelihood of the first context frame).
log_likelihood(read, positions) evaluates a context sequence [T, N, 2] given candidate positions (particles) [P, T, N, 2].
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import gammaln

from . import constants as C

NU_GRID = (2.5, 3., 4., 5., 7., 10., 15., 30.)
MIN_BIN = 30


def _bin(pos):
    b = np.clip((np.asarray(pos)/256.*C.OBS_BINS).astype(int), 0, C.OBS_BINS-1)
    return b[..., 0]*C.OBS_BINS+b[..., 1]


def _t_logpdf(x, S, nu):
    """Multivariate (d = 2) Student-t log density, x [..., 2], S [..., 2, 2]."""
    d = 2
    Si = np.linalg.inv(S)
    q = np.einsum("...i,...ij,...j->...", x, Si, x)
    _, logdet = np.linalg.slogdet(S)
    return (gammaln((nu+d)/2)-gammaln(nu/2)-d/2*math.log(nu*math.pi)-.5*logdet-(nu+d)/2*np.log1p(q/nu))


@dataclass
class ObsModel:
    group: str
    phi: np.ndarray                 # [2, 2]
    nu: float
    S: np.ndarray                   # [B, 2, 2] innovation scatter per bin
    S0: np.ndarray                  # [B, 2, 2] marginal residual scatter per bin (first frame)
    residuals: dict                 # bin -> [k, 2] empirical residuals (initial draws)
    record: dict = field(default_factory=dict)

    @property
    def sigma_coord(self) -> float:
        """Per-coordinate innovation sd pooled over bins (known-form fit weights)."""
        return float(math.sqrt(np.mean([np.trace(s)/2 for s in self.S])))

    def log_likelihood(self, read, positions) -> np.ndarray:
        """read [T, N, 2]; positions [P, T, N, 2] -> log p(read | positions) [P]."""
        r = np.asarray(read, np.float64)[None]-np.asarray(positions, np.float64)
        b = _bin(np.asarray(positions))
        ll = _t_logpdf(r[:, 0], self.S0[b[:, 0]], self.nu).sum(-1)
        e = r[:, 1:]-np.einsum("ij,ptnj->ptni", self.phi, r[:, :-1])
        ll += _t_logpdf(e, self.S[b[:, 1:]], self.nu).sum((-1, -2))
        return ll

    def sample(self, positions, rng) -> np.ndarray:
        """Simulated readings for true positions [T, N, 2] (used by tests and the obs-model check)."""
        pos = np.asarray(positions, np.float64)
        T, N = pos.shape[:2]
        b = _bin(pos)
        out = np.zeros_like(pos)
        for n in range(N):
            pool = self.residuals.get(int(b[0, n]))
            r = pool[rng.integers(len(pool))] if pool is not None and len(pool) else rng.standard_normal(2)
            out[0, n] = r
            for t in range(1, T):
                L = np.linalg.cholesky(self.S[b[t, n]])
                w = rng.chisquare(self.nu)/self.nu
                e = L@rng.standard_normal(2)/math.sqrt(w)
                r = self.phi@r+e
                out[t, n] = r
        return pos+out

    def save(self, folder):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        name = self.group.replace("/", "_")
        np.savez(folder/f"{name}.npz", phi=self.phi, S=self.S, S0=self.S0,
                 **{f"res_{k}": v for k, v in self.residuals.items()})
        (folder/f"{name}.json").write_text(json.dumps({"group": self.group, "nu": self.nu, **self.record}, indent=1,
                                                       default=float))

    @classmethod
    def load(cls, folder, group):
        folder = Path(folder); name = group.replace("/", "_")
        d = np.load(folder/f"{name}.npz")
        meta = json.loads((folder/f"{name}.json").read_text())
        res = {int(k[4:]): d[k] for k in d.files if k.startswith("res_")}
        return cls(group, d["phi"], float(meta["nu"]), d["S"], d["S0"], res,
                   {k: v for k, v in meta.items() if k not in ("group", "nu")})


def fit(group: str, read_seqs, true_seqs) -> ObsModel:
    """read_seqs, true_seqs: lists of [T, N, 2] (one per trajectory) on the fit subset."""
    R = [np.asarray(r, np.float64)-np.asarray(y, np.float64) for r, y in zip(read_seqs, true_seqs)]
    Y = [np.asarray(y, np.float64) for y in true_seqs]
    prev = np.concatenate([r[:-1].reshape(-1, 2) for r in R]); cur = np.concatenate([r[1:].reshape(-1, 2) for r in R])
    phi = np.linalg.lstsq(prev, cur, rcond=None)[0].T
    rho = float(np.max(np.abs(np.linalg.eigvals(phi))))
    shrunk = rho > C.OBS_RHO_MAX
    if shrunk:
        phi = phi*(C.OBS_RHO_MAX/rho)
    e = cur-prev@phi.T
    be = np.concatenate([_bin(y[1:]).reshape(-1) for y in Y])
    allr = np.concatenate([r.reshape(-1, 2) for r in R]); ball = np.concatenate([_bin(y).reshape(-1) for y in Y])
    B = C.OBS_BINS**2
    pooled_e, pooled_r = np.cov(e.T)+1e-6*np.eye(2), np.cov(allr.T)+1e-6*np.eye(2)
    S = np.stack([np.cov(e[be == b].T)+1e-6*np.eye(2) if (be == b).sum() >= MIN_BIN else pooled_e for b in range(B)])
    S0 = np.stack([np.cov(allr[ball == b].T)+1e-6*np.eye(2) if (ball == b).sum() >= MIN_BIN else pooled_r for b in range(B)])
    # Student-t: the scatter of a t variable is nu/(nu-2) S; pick nu by ML with S scaled accordingly
    best = None
    for nu in NU_GRID:
        f = (nu-2)/nu
        ll = float(_t_logpdf(e, S[be]*f, nu).sum())
        if best is None or ll > best[0]:
            best = (ll, nu)
    nu = best[1]
    S, S0 = S*(nu-2)/nu, S0*(nu-2)/nu
    res = {b: allr[ball == b] for b in range(B) if (ball == b).any()}
    rec = {"phi_spectral_radius": min(rho, C.OBS_RHO_MAX), "phi_shrunk": shrunk, "innovations": int(len(e)),
           "bins_pooled": int(sum((be == b).sum() < MIN_BIN for b in range(B))), "loglik_per_innovation": best[0]/len(e)}
    return ObsModel(group, phi, nu, S, S0, res, rec)


def check(model: ObsModel, read_seqs, true_seqs) -> dict:
    """Held-out check (OBS_CHECK_IDS): coverage of the 90% innovation ellipse and mean log-likelihood per frame."""
    hits, tot, ll = 0, 0, 0.
    from scipy.stats import f as fdist
    q = 2*fdist.ppf(.9, 2, model.nu)
    for r, y in zip(read_seqs, true_seqs):
        res = np.asarray(r)-np.asarray(y)
        e = res[1:]-np.einsum("ij,tnj->tni", model.phi, res[:-1])
        S = model.S[_bin(np.asarray(y)[1:])]
        m = np.einsum("...i,...ij,...j->...", e, np.linalg.inv(S), e)
        hits += int((m <= q).sum()); tot += m.size
        ll += float(model.log_likelihood(r, np.asarray(y)[None])[0])
    n = sum(len(y) for y in true_seqs)
    return {"coverage90": hits/max(tot, 1), "loglik_per_frame": ll/max(n, 1), "trajectories": len(true_seqs)}

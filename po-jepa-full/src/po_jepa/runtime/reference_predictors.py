"""LEVAL (2026-12-05): untrained reference predictors on the formal evaluation matrix (evaluation only).

What simple fitted predictors reach (the mean frame; linear dynamics in a PCA basis of the LN features, fitted by
ridge, no neural network), as rows next to every model (Codex AUDIT1 / headroom
analysis 2026-12-05 §4, task sheet task-sheets/2026-12-05_ladder-eval-only_for-GPU.md §4 item 3). The definitions are
those of the root-cause prototype unified-plan/root-cause/results-1/scripts/rc_r1.py (rows mean_frame, dmd_noact_r,
dmdS_r), moved onto the formal windows, grids and distance:

  F(z)     = LN(z) per token (layer_norm over the E channels, no affine, eps = LossConfig.layer_norm_epsilon), flattened
             to D = g*g*E; z is the raw frame transferred to grid g (16: unchanged; 12, 8: comparison.apply_spatial_transfer
             with comparison.build_spatial_transfer from the canonical 16x16 grid, the transfer evaluation.spatial_view
             applies to the start frame and the target of every grid-g query)
  mu       = mean of F over every frame (33 per trajectory) of the fit trajectories            (row mean_frame: P = mu)
  V        = top PCA directions of F - mu over the frames of the basis trajectories (eigh of the frame Gram matrix,
             V = Xc^T U / sqrt(lambda), as rc_r1.py), rank r in RANKS = (64, 256)
  c        = (F - mu) V[:, :r]
  dmd_noact_r   c' = [c, 1] W, W ridge-fitted on every one-tick transition of the fit trajectories (penalty 1e-3 *
                trace(X^T X) / columns, as rc_r1.py), rolled T ticks from the start frame, no actions
  dmdS_r        c' = [c, u, 1] W with every regressor column divided by its root mean square before the same ridge
                (rc_r1.py "dmdS": otherwise the penalty crushes the two action columns), W = W_s / scale, rolled T
                ticks with the window's per-cycle physical actions
  prediction    P = mu + c_T V[:, :r]^T, reshaped to [1, g*g, E], scored with losses.jepa_distance against the RAW
                target at grid g (the target is normalised once, as in future_jepa_distance; P lies in LN space and the
                distance normalises it again, as in rc_r1.py)
  identity      d(z, z*) at grid g: the same number as future_jepa_distance of the `identity` condition (the check of
                tools/reference_predictors.py against an identity evaluation is 1e-6)

Fit: TRAIN trajectories of the dataset only (every one for mu and W; --basis-trajectories evenly spaced ones for V:
rc_r1.py took every 3rd of 140 train trajectories; 2,000-trajectory datasets have too many frames for one Gram matrix
in memory, so the basis library is a fixed number of trajectories, recorded in the fit). At grids 12 and 8 every fit
quantity is computed from the train frames transferred to that grid: these are references of what is reachable without
learning dynamics, not a held-out generalisation test (written into every output as GRID_NOTE).
Actions: per control cycle, the mean of the physical action over the cycle (cycle_actions); for whole-cycle paths (every
formal window) that is the commanded value of the cycle, and the split at T/2 of tools/action_check.py does not change it.

LPHYS (2026-12-05): nearest-neighbour rows, "copy a training sample" (learned-physics evidence review §5, reference ladder;
condition reference:nn of the action_check format). Library = every (train trajectory j, start tick s) with s + T <= 32,
described by the rank-RMAX coefficients c_{j,s} of F(z_{j,s}) at grid g (the same mu and V as the dmd rows) and by the
commanded per-cycle physical actions u_{j,s}, ..., u_{j,s+T-1}. For a query (start frame z, window actions a_0..a_{T-1},
duration T):
  nn_noact   (j, s) = argmin ||c(z) - c_{j,s}||^2 / sigma_c^2
  nn         (j, s) = argmin ||c(z) - c_{j,s}||^2 / sigma_c^2 + (1/T) sum_k ||a_k - u_{j,s+k}||^2 / sigma_u^2
  prediction P = the REAL cached train frame z_{j,s+T}, transferred to grid g like every grid-g target (no PCA
             reconstruction: the neighbour's future is copied as it is)
sigma_c^2 = mean ||c - mean c||^2 over every library frame of the grid, sigma_u^2 = mean ||u - mean u||^2 over every
library tick: each block has expectation 2 for two unrelated samples, so start frame and action sequence weigh the same.
Ties: the first minimum in (trajectory, tick) order. The distance is Euclidean in the rank-RMAX PCA coefficients, an
approximation of the LN feature distance (what the basis leaves out is not compared). NN_NOTE goes into every output.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from po_jepa.actions import ActionSegments, clip_action_segments

RANKS = (64, 256)
GRIDS = (16, 12, 8)
RIDGE = 1e-3
ENCODER_DIM = 1408
ROWS = ("identity", "mean_frame", *(f"dmd_noact_r{r}" for r in RANKS), *(f"dmdS_r{r}" for r in RANKS))
NN_ROWS = ("nn", "nn_noact")          # LPHYS: copy the future of the nearest training sample
ALL_ROWS = (*ROWS, *NN_ROWS)
TICKS = 32                            # base scenes: 33 frames, ticks 0..32
NN_NOTE = ("nearest neighbour in the rank-256 PCA coefficients of the LN start frame at the query's grid (plus, for nn, "
           "the window's per-cycle actions, each block divided by its mean squared spread); the prediction is the "
           "neighbour's real cached future frame (train trajectories only), transferred to the grid")
GRID_NOTE = ("at grids 12 and 8 every reference is fitted on train frames transferred to that grid with the formal "
             "transfer: a reference of what a linear-dynamics fit reaches at that grid, not held-out generalisation")
ACTION_NOTE = ("per-cycle actions = mean physical action over each control cycle (= the commanded value for every "
               "formal window); fitted on the commanded per-tick actions of the train trajectories")


def transfer_for(grid: int):
    """None for 16; else the formal transfer from the canonical 16x16 grid (evaluation.spatial_view's R)."""
    from po_jepa.geometry import build_spatial_transfer, regular_grid
    if grid not in GRIDS:
        raise ValueError(f"grid must be one of {GRIDS}")
    return None if grid == 16 else build_spatial_transfer(regular_grid(16, 16), target_height=grid, target_width=grid)


def to_grid(raw: torch.Tensor, grid: int) -> torch.Tensor:
    """[B, 256, E] float32 raw frames -> [B, grid*grid, E] (apply_spatial_transfer; unchanged at 16)."""
    from po_jepa.geometry import apply_spatial_transfer
    transfer = transfer_for(grid)
    return raw if transfer is None else apply_spatial_transfer(raw, transfer)


def ln_flat(raw: torch.Tensor, eps: float) -> torch.Tensor:
    """F(z): per-token LayerNorm over E (no affine), flattened: [B, N, E] -> [B, N*E] (same dtype)."""
    return F.layer_norm(raw, (raw.shape[-1],), eps=eps).reshape(raw.shape[0], -1)


def cycle_actions(controls: ActionSegments) -> np.ndarray:
    """[T, m] float64 physical actions of one window, one row per control cycle: the mean of the piecewise-constant
    physical path over [k, k+1). T must be a whole number of cycles."""
    if not isinstance(controls, ActionSegments) or controls.duration.shape != (1,):
        raise ValueError("cycle_actions takes one window's ActionSegments")
    total = float(controls.duration[0])
    if total != int(total) or total < 1:
        raise ValueError("window duration must be a positive whole number of control cycles")
    clipped = clip_action_segments(controls, start=torch.zeros(1, dtype=torch.float64), end=controls.duration)
    n = int(clipped.n_segments[0])
    starts, ends = clipped.starts[0, :n].double().cpu().numpy(), clipped.ends[0, :n].double().cpu().numpy()
    spec = controls.control_spec
    values = clipped.u_values[0, :n].detach().double().cpu().numpy()*np.array(spec.scale)+np.array(spec.offset)
    out = np.zeros((int(total), spec.action_dim))
    for k in range(int(total)):
        overlap = np.clip(np.minimum(ends, k+1.)-np.maximum(starts, float(k)), 0., None)
        if not math.isclose(float(overlap.sum()), 1., abs_tol=1e-9):
            raise ValueError("the path does not cover the control cycle exactly")
        out[k] = overlap@values
    return out


def ridge(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """rc_r1.py's ridge: (X^T X + 1e-3 trace(X^T X)/cols I)^-1 X^T Y, float64."""
    x, y = x.double(), y.double()
    gram = x.T@x
    reg = RIDGE*torch.trace(gram)/x.shape[1]
    return torch.linalg.solve(gram+reg*torch.eye(x.shape[1], dtype=torch.float64), x.T@y)


def fit_maps(c0: torch.Tensor, c1: torch.Tensor, u: torch.Tensor) -> dict:
    """{(r, "noact"): W [r+1, r], (r, "actS"): W [r+m+1, r]} from one-tick transitions c0 -> c1 ([n, rmax] float64)
    and the actions u [n, m] applied in between (physical). rc_r1.py's dmd_noact and dmdS."""
    maps, scales = {}, {}
    one = torch.ones(len(c0), 1, dtype=torch.float64)
    for r in RANKS:
        if r > c0.shape[1]:
            continue
        a, b = c0[:, :r].double(), c1[:, :r].double()
        maps[(r, "noact")] = ridge(torch.cat((a, one), 1), b)
        x = torch.cat((a, u.double(), one), 1)
        sc = x.pow(2).mean(0).sqrt()
        if not torch.all(sc > 0):
            raise ValueError("a regressor column of the dmdS fit is identically zero")
        w = ridge(x/sc, b)
        maps[(r, "actS")] = w/sc[:, None]
        scales[r] = dict(action_coef_norm_std=float(maps[(r, "actS")][r:r+u.shape[1]].norm()))
    return dict(maps=maps, action_coef=scales)


def basis(frames: torch.Tensor, mu: torch.Tensor, rank: int) -> tuple:
    """(V [D, rmax] float32, eigenvalues [rmax], var explained by each rank in RANKS) from library frames [n, D]."""
    xc = frames.float()-mu.float()
    gram = (xc@xc.T).double()
    ew, eu = torch.linalg.eigh(gram)
    ew, eu = ew.flip(0), eu.flip(1)
    rmax = min(rank, len(xc)-1, xc.shape[1])
    if not torch.all(ew[:rmax] > 0):
        raise ValueError("the basis library has fewer independent frames than the largest rank")
    v = xc.T@(eu[:, :rmax]/ew[:rmax].sqrt()).float()
    var = {str(r): float(ew[:r].sum()/ew.sum()) for r in RANKS if r <= rmax}
    return v, ew[:rmax], var


class NeighbourLibrary:
    """LPHYS: what the nn rows search. coef {grid: [n, 33, r] float32} (the rank-r coefficients of every train frame),
    actions [n, 32, m] float64 (commanded per-tick physical actions), trajectories (the n train ids, in library order),
    frame(trajectory_id, tick) -> [1, 256, E] float32 raw cached frame at grid 16 (the caller checks the cache identity).
    sigma_c2 {grid: float} and sigma_u2 are computed here from the library itself."""

    def __init__(self, coef: dict, actions: torch.Tensor, trajectories, frame):
        self.coef = {int(g): c.float().contiguous() for g, c in coef.items()}
        self.actions = torch.as_tensor(actions, dtype=torch.float64)
        self.trajectories = [int(t) for t in trajectories]
        self.frame = frame
        n = len(self.trajectories)
        if any(c.ndim != 3 or c.shape[:2] != (n, TICKS+1) for c in self.coef.values()) \
                or self.actions.shape[:2] != (n, TICKS) or n < 1:
            raise ValueError("library coefficients must be [n, 33, r] and actions [n, 32, m] for the n trajectories")
        self.sigma_c2 = {g: float((c.double()-c.double().mean((0, 1))).pow(2).sum(-1).mean()) for g, c in self.coef.items()}
        flat = self.actions.reshape(-1, self.actions.shape[-1])
        self.sigma_u2 = float((flat-flat.mean(0)).pow(2).sum(-1).mean())
        if not all(v > 0 for v in self.sigma_c2.values()) or not self.sigma_u2 > 0:
            raise ValueError("the library has no spread (all frames or all actions equal)")

    def search(self, c, grid: int, steps: int, actions=None) -> tuple:
        """(j, s, state term, action term) of the nearest library window of `steps` cycles; c [r] float64 coefficients
        of the query; actions [steps, m] float64 physical (None: start frame only)."""
        if not 1 <= steps <= TICKS:
            raise ValueError("nearest-neighbour windows need 1 <= T <= 32 whole cycles")
        lib = self.coef[grid]
        width = TICKS+1-steps                                   # start ticks 0 .. 32 - T
        cand = lib[:, :width].double()
        state = (cand-c.double()[None, None]).pow(2).sum(-1)/self.sigma_c2[grid]      # [n, width]
        act = torch.zeros_like(state)
        if actions is not None:
            a = torch.as_tensor(actions, dtype=torch.float64)
            if a.shape != (steps, self.actions.shape[-1]):
                raise ValueError("query actions must be [T, m]")
            for k in range(steps):
                act += (self.actions[:, k:k+width]-a[k]).pow(2).sum(-1)
            act /= steps*self.sigma_u2
        total = (state+act).reshape(-1)
        i = int(torch.argmin(total))                            # first minimum in (trajectory, tick) order
        j, s = divmod(i, width)
        return j, s, float(state[j, s]), float(act[j, s])


class ReferencePredictor(nn.Module):
    """One reference row as a predictor with the evaluation's call: forward(raw, controls, duration, grid) -> [B, N, E].
    It holds the fit of every grid (buffers) and picks the one whose side is grid.height. Rows: ALL_ROWS (the nn rows
    need `library`, a NeighbourLibrary). No parameters. After an nn call, `last` = (train trajectory, start tick,
    state term, action term) of the neighbour."""

    def __init__(self, row: str, fits: dict, eps: float, library: NeighbourLibrary | None = None):
        super().__init__()
        if row not in ALL_ROWS:
            raise ValueError(f"row must be one of {ALL_ROWS}")
        if (row in NN_ROWS) != (library is not None):
            raise ValueError("the nn rows (and only they) take a NeighbourLibrary")
        self.row, self.eps, self.grids = row, float(eps), tuple(sorted(fits))
        self.rank = None if not row.startswith("dmd") else int(row.rsplit("_r", 1)[1])
        self.kind = None if self.rank is None else ("noact" if row.startswith("dmd_noact") else "actS")
        self.library, self.last = library, None
        for g, fit in fits.items():
            self.register_buffer(f"mu_{g}", fit["mu"].float().clone())
            if self.rank is not None:
                self.register_buffer(f"basis_{g}", fit["basis"][:, :self.rank].float().clone())
                self.register_buffer(f"map_{g}", fit["maps"][(self.rank, self.kind)].double().clone())
            if row in NN_ROWS:
                if g not in library.coef or library.coef[g].shape[-1] != fit["basis"].shape[1]:
                    raise ValueError(f"the library has no grid-{g} coefficients of the fit's rank")
                self.register_buffer(f"basis_{g}", fit["basis"].float().clone())

    def _neighbour(self, raw, controls, duration, g):
        steps = float(duration[0])
        if duration.shape != (1,) or steps != int(steps) or not 1 <= steps <= TICKS:
            raise ValueError("nearest-neighbour references need one window with a whole number of cycles in 1..32")
        mu, v = getattr(self, f"mu_{g}"), getattr(self, f"basis_{g}")
        c = ((ln_flat(raw, self.eps)[0]-mu.to(raw.device))@v.to(raw.device)).double().cpu()
        actions = None
        if self.row == "nn":
            actions = torch.from_numpy(cycle_actions(controls))
            if actions.shape[0] != int(steps):
                raise ValueError("controls do not cover the window duration")
        j, s, ds, da = self.library.search(c, g, int(steps), actions)
        tid = self.library.trajectories[j]
        frame = self.library.frame(tid, s+int(steps))
        if frame.shape != (1, 256, raw.shape[-1]) or frame.dtype != torch.float32:
            raise ValueError("library frames must be [1, 256, E] float32 grid-16 frames")
        self.last = (tid, s, ds, da)
        return to_grid(frame.to(raw.device), g).clone()

    def forward(self, raw, controls, duration, grid):
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.dtype != torch.float32:
            raise ValueError("reference predictors take one float32 window [1, N, E]")
        g = int(grid.height)
        if g not in self.grids or raw.shape[1] != g*g or int(grid.width) != g:
            raise ValueError(f"no reference fit for a {grid.height}x{grid.width} grid with {raw.shape[1]} tokens")
        if self.row == "identity":
            return raw
        if self.row in NN_ROWS:
            return self._neighbour(raw, controls, duration, g)
        mu = getattr(self, f"mu_{g}")
        if self.row == "mean_frame":
            return mu.reshape(1, g*g, raw.shape[-1]).to(raw.device).clone()
        v, w = getattr(self, f"basis_{g}"), getattr(self, f"map_{g}")
        # the rollout runs in float64 on the device of the map buffer (Codex LEVAL1 P1: every operand on one device)
        c = ((ln_flat(raw, self.eps)[0]-mu.to(raw.device))@v.to(raw.device)).double().to(w.device)
        steps = float(duration[0])
        if duration.shape != (1,) or steps != int(steps) or steps < 1:
            raise ValueError("reference rollouts need one window with a positive whole number of cycles")
        actions = torch.from_numpy(cycle_actions(controls)).to(w.device) if self.kind == "actS" else None
        if actions is not None and actions.shape[0] != int(steps):
            raise ValueError("controls do not cover the window duration")
        one = torch.ones(1, dtype=torch.float64, device=w.device)
        for k in range(int(steps)):
            x = torch.cat((c, one)) if actions is None else torch.cat((c, actions[k], one))
            c = x@w
        out = mu.to(raw.device)+c.float().to(raw.device)@v.to(raw.device).T
        if not torch.isfinite(out).all():
            raise ValueError(f"nonfinite {self.row} prediction")
        return out.reshape(1, g*g, raw.shape[-1])


def summarize(rows: list) -> list:
    """Per (grid, duration): windows, window-mean distance of every row and gain = 1 - mean / mean identity (rows of
    the formal matrix: rows[i] = dict(query=..., values={row: distance})). The rows of ALL_ROWS that the values carry
    (identity is required)."""
    cells = {}
    for r in rows:
        q = r["query"]
        cells.setdefault((q["grid_size"], float(q["duration_cycles"])), []).append(r["values"])
    out = []
    for (g, t), values in sorted(cells.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        present = [k for k in ALL_ROWS if k in values[0]]
        if "identity" not in present or any(set(v) != set(present) for v in values):
            raise ValueError("every row must carry identity and the same reference rows")
        mean = {k: float(np.mean([v[k] for v in values])) for k in present}
        out.append(dict(grid_size=g, duration_cycles=t, windows=len(values), distance=mean,
                        gain={k: None if not mean["identity"] > 0 else 1.-mean[k]/mean["identity"] for k in present}))
    return out

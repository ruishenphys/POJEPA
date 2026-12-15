"""LPHYS (2026-12-05): evaluation-only checks of whether a predictor has learned the physics of a base scene.

Project file paper-writing/2026-12-04_learned-physics-evidence-review.md §5 groups 1 and 2, scope §7.1 (Jerry
2026-12-05 19:07 UTC: the two evaluation-only groups). Pass lines: docs/segments/LPHYS.md §3, written before any result.
Nothing here trains or changes the main evaluation; every check reads predictions of a trained (or reference) predictor
on the registered test windows (grid 16, direct prediction exactly as evaluation.point_metrics calls it: the window's own
path cut at T/2 and joined again, action_check.direct_controls). Notation: z_t real frozen features of tick t, y_t =
state_readout.target of the simulator state (pixels for van_der_pol / double_well, the 16x16 pooled field for
advection_diffusion), R the frozen state-readout probe (fitted on train trajectories), d = losses.jepa_distance.

B  time reversal ("violation of expectation"). A first-order scene's frame is its whole state, so a cached window played
   backwards is another window: start z_{s+T}, target z_s, actions of the window in reverse order and negated
   (reverse_controls: u'(t) = -u(T - t), physical units). If the dynamics were reversible the reversed clip would be what
   those actions produce; they are not (Van der Pol turns the wrong way round its limit cycle, the double well climbs out
   of its wells, a diffusing field sharpens). Per window:
     surprise forward  S_f = d(Phi(z_s; u), z_{s+T}),        s_f = ||R(Phi(z_s; u)) - R(z_{s+T})||
     surprise reversed S_r = d(Phi(z_{s+T}; u'), z_s),       s_r = ||R(Phi(z_{s+T}; u')) - R(z_s)||
     (readout of the prediction against the readout of the real target frame, so the probe's error at real frames cancels
     for a predictor that returns real frames; truth:forward / truth:reversed against y_{s+T} / y_s are reported too)
     ideal               e* = ||y'_{s} - y_s||, y' = simulate(state at s+T, u'): what a predictor that knows the
                         simulator would be surprised by on the reversed clip (its forward surprise is 0)
   Statistics (per duration T and over all four): share_reversed_more = mean(1[S_r > S_f] + 0.5 1[S_r = S_f]) (and in
   readout units), gap = mean(S_r - S_f) with its trajectory-clustered standard error, gap_relative = gap / mean
   d(z_s, z_{s+T}); in readout units the gap ratio rho = sum(s_r - s_f) / sum e*: about 1 for a simulator-exact predictor
   (up to the probe's error at the simulated reversed frame relative to the start frame), about 0 for a predictor that is
   blind to the drift (integrating only the actions, any time-symmetric rule) and exactly 0 for copying the start, in
   feature distance (d is symmetric: share 0.5, gap 0) and in readout units alike. Its 95% interval is a trajectory-cluster
   bootstrap (BOOTSTRAP draws, seed BOOTSTRAP_SEED). The probe floor of the power check is over the same accepted windows.
C  hidden-parameter recovery (van_der_pol mu; double_well coupling and tilt). For each duration T the parameters theta are
   fitted by least squares so that the simulator's own vector field (system.vfield + system.wall, the variant
   integrator: RK4, 128 substeps per cycle, piecewise-constant actions), integrated from the TRUE start state with the
   window's commanded actions, reaches the end states E_w:  theta_hat = argmin sum_w ||sim_theta(q_s, u)_w - E_w||^2
   (state units). Three end states: the model's prediction read by the probe (R(P)/scale, "model"), the probe on the real
   future features (R(z_{s+T})/scale, "probe": the probe's own bias) and the simulator's true end state ("truth": must
   return the scene's parameters, PARAM_SELF_CHECK, else the tool refuses). Start: a grid over GRID_RANGES, then
   scipy.optimize.least_squares. Standard errors: trajectory-clustered sandwich of the linearised fit; the difference
   model - probe uses the clustered influence functions of both fits on the same windows.
D  long-horizon physical statistics, from the per-tick readout export of tools/state_readout.py trajectory (horizon 128,
   8-cycle stitched rollout; arrays readout = R(prediction), floor = R(real feature), truth = y), ticks t = 0..H:
     van_der_pol  phase point p_t = y_t / 27 = (x, v). amplitude A = sqrt(mean_{t in LATE} |p_t|^2) per trajectory;
                  amplitude_ratio = mean A(readout) / mean A(truth); phase phi_t = atan2(v, x), dphi_t = wrap(phi_t(readout)
                  - phi_t(truth)) in (-pi, pi]; phase_error = median over trajectories of mean_{t in PHASE_LATE} |dphi_t|;
                  curves per 8 ticks. The same with floor in place of readout is what the probe alone allows.
     double_well  x_t = y_t[0] / 48; right-well occupancy = mean(x > 0) over trajectories and ticks 1..H; transitions per
                  trajectory with hysteresis at |x| = 0.5 (the definition of unified-plan/scenes/dw-gain4-data/
                  crossing_labels.py); in-distribution only for checkpoints trained on the long set's physics.
E  held-out bump and the interpolation control. Cell error e = mean d(prediction, target) / mean d(z_s, z_{s+T}) over
   the same windows (1 - the gain of runbook §1b); b(T=3) = e(16, 3) / sqrt(e(16, 2) e(16, 4)) and b(grid 12, T) =
   e(12, T) / sqrt(e(8, T) e(16, T)) for T = 1, 2, 4, 8; b ~ 1: the held-out point is where its neighbours put it.
   Interpolation control (new evaluation mode): P_interp = transfer_g(Phi_16(z_s)), the grid-16 prediction carried to grid
   g by the same formal transfer that evaluation.spatial_view applies to the start and the target, scored against the
   transferred target; P_native = Phi_g(transfer_g(z_s)) is the stored grid-g evaluation. delta = gain(native) -
   gain(interp) per cell.
F  frame rate (tools/timing_eval.py reports at fps 8 and 16 of the model and of the identity job): at the physical
   durations T = 1, 2 ticks, excess_f = sum(composed frame by frame - direct) / sum(identity at f), windows paired across the
   two frame rates by (trajectory, start tick); difference = excess_16 - excess_8 (trajectory bootstrap).
G  native resolution (tools/space_eval.py reports at 192 / 320 / 384 of the model and of the identity job): gain =
   1 - sum(direct) / sum(identity) on the native grid and on the base grid over the same windows; delta = native - base.
"""

import math

import numpy as np
import torch

DURATIONS = (1., 2., 4., 8.)
REVERSAL_SCENES = ("van_der_pol", "double_well", "advection_diffusion")
PARAMETERS = {"van_der_pol": ("mu",), "double_well": ("coupling", "tilt")}
# C: least-squares start grid (wider than variants.PARAMS: a blurred model may imply a negative mu or coupling)
GRID_RANGES = {"mu": (-1., 2., 13), "coupling": (-.5, 1., 7), "tilt": (-.6, .6, 7)}
PARAM_SELF_CHECK = 1e-6          # truth end states must return the scene's parameters to this (absolute)
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 1703
SUBSTEPS = 128
PERIOD = .25
# D
LATE = (64, 128)                 # ticks of the amplitude average (after transients; horizon 128)
PHASE_LATE = (96, 128)           # ticks of the phase error
HYSTERESIS = .5
CURVE_STEP = 8
# E
INTERP_GRIDS = (12, 8)


# ---------------------------------------------------------------- simulation (base scenes)

def _pool(field):
    return field.reshape(16, 16, 16, 16).mean((1, 3)).reshape(-1)


def simulate(system, state, values):
    """End of a base-scene simulation from `state` with per-cycle physical actions values [T, 2]. Particle scenes: the
    RK4 of tools/probe_actions.counterfactual_end (128 substeps per 0.25 s cycle, system.field, or simulation.vector_field
    for double_well); state = the hidden state. advection_diffusion: state = the full 256x256 field, propagated exactly
    in Fourier space with system.D and system.FLOW (system.fields); returns the full field. Raises ValueError where the
    scene's own field refuses the state (double_well outside |q| <= 2)."""
    from po_jepa import simulation
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("values must be [T, 2]")
    if system.name == "advection_diffusion":
        field = np.asarray(state, dtype=np.float64)
        if field.shape != (256, 256):
            raise ValueError("advection_diffusion simulates the full 256x256 field")
        k = np.fft.fftfreq(256, d=1./256)*2*np.pi
        ky, kx = np.meshgrid(k, k, indexing="ij")
        spectrum = np.fft.fft2(field)
        for u in values:
            wx, wy = system.FLOW*u
            spectrum = spectrum*np.exp((-system.D*(kx**2+ky**2)-1j*(kx*wx-ky*wy))*PERIOD)
        return np.fft.ifft2(spectrum).real
    field = system.field if hasattr(system, "field") else simulation.vector_field
    q, h = np.array(state, dtype=np.float64), PERIOD/SUBSTEPS
    for u in values:
        for _ in range(SUBSTEPS):
            k1 = field(q, u); k2 = field(q+h*k1/2, u); k3 = field(q+h*k2/2, u); k4 = field(q+h*k3, u)
            q = q+h*(k1+2*k2+2*k3+k4)/6
    if not np.isfinite(q).all():
        raise ValueError("nonfinite simulated state")
    return q


def readout_state(system_name, state, params=None):
    """state_readout.target of a simulate() result (pools the advection_diffusion field first)."""
    from . import state_readout
    if system_name == "advection_diffusion":
        state = _pool(np.asarray(state, dtype=np.float64))
    return state_readout.target(system_name, state, params or {})


# ---------------------------------------------------------------- B: reversed path

def reverse_controls(controls):
    """The window's path played backwards: segment [a, b) with physical value u -> [T - b, T - a) with -u, in reverse
    order; physical origin moved to the window's end (the reversed clip starts at the end frame); source id
    "reversed-action". A negated value outside the physical bounds is refused (as action_check.negate_controls)."""
    from dataclasses import replace
    from po_jepa.actions import ActionSegments, validate_action_segments
    from . import action_check
    if not isinstance(controls, ActionSegments) or controls.duration.shape != (1,):
        raise ValueError("reverse_controls takes one window's ActionSegments")
    negated = action_check.negate_controls(controls)       # bounds check, model units of -u on the same segments
    n, total = int(controls.n_segments[0]), controls.duration[0]
    starts, ends = controls.starts.clone(), controls.ends.clone()
    order = torch.arange(n-1, -1, -1)
    starts[0, :n] = total-controls.ends[0, :n][order]
    ends[0, :n] = total-controls.starts[0, :n][order]
    values = negated.u_values.clone()
    values[0, :n] = negated.u_values[0, :n][order.to(values.device)]
    period = controls.control_spec.control_period_seconds
    out = replace(controls, starts=starts, ends=ends, u_values=values,
                  source_origin_seconds=controls.source_origin_seconds+total*period,
                  source_ids=tuple("reversed-action" for _ in controls.source_ids))
    validate_action_segments(out, query_duration=controls.duration, require_exact_end=True)
    return out


@torch.no_grad()
def reversal_window(model, config, window, y_start, y_end, y_reversed, probe=None, keep_vectors=False) -> dict:
    """B (and C's inputs) for one test window. y_*: readout targets [o] (y_reversed None when the simulator refused the
    reversed path). Returns the values of the module docstring; keep_vectors adds read:forward = R(P_f) and read:real_end
    = R(z_{s+T}) as lists (for C)."""
    from . import action_check
    x = window.inputs
    forward = action_check.direct_controls(x.controls, x.duration)
    backward = action_check.direct_controls(reverse_controls(x.controls), x.duration)
    p_f = model(x.raw_z, forward, x.duration, x.grid)
    p_r = model(window.target.raw_z, backward, x.duration, x.grid)
    d = lambda a, b: action_check._distance(a, b, config)
    v = {"identity": d(x.raw_z, window.target.raw_z), "error:forward": d(p_f, window.target.raw_z),
         "error:reversed": d(p_r, x.raw_z)}
    y0, y1 = np.asarray(y_start, dtype=np.float64), np.asarray(y_end, dtype=np.float64)
    v["motion"] = float(np.linalg.norm(y1-y0))
    v["ideal:reversed"] = None if y_reversed is None else float(np.linalg.norm(np.asarray(y_reversed, dtype=np.float64)-y0))
    if probe is not None:
        r = np.asarray(probe(torch.cat([p_f, p_r, x.raw_z, window.target.raw_z])), dtype=np.float64)   # Probe returns numpy
        # Codex LPHYS1-r2 (B): the readout surprise is measured against the probe's readout of the real target frame, so the
        # probe's own error at the real frames cancels for a predictor that returns a real frame (copying the start ties
        # exactly, as in feature distance); against the simulator targets y (truth:*) it does not, and a copied start with
        # a probe offset along the motion got a gap ratio of 0.5 to 0.9
        v.update({"readout:forward": float(np.linalg.norm(r[0]-r[3])), "readout:reversed": float(np.linalg.norm(r[1]-r[2])),
                  "truth:forward": float(np.linalg.norm(r[0]-y1)), "truth:reversed": float(np.linalg.norm(r[1]-y0)),
                  "floor:start": float(np.linalg.norm(r[2]-y0)), "floor:end": float(np.linalg.norm(r[3]-y1))})
        if keep_vectors:
            v["read:forward"] = [float(a) for a in r[0]]
            v["read:real_end"] = [float(a) for a in r[3]]
    bad = [k for k, val in v.items() if isinstance(val, float) and not math.isfinite(val)]
    if bad:
        raise ValueError(f"nonfinite values: {bad}")
    return v


def _cluster_sums(values, clusters):
    groups = {}
    for val, c in zip(values, clusters):
        groups[c] = groups.get(c, 0.)+val
    return groups


def cluster_bootstrap_ratio(num, den, clusters, draws=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """(low, high) 95% percentile interval of sum(num)/sum(den), resampling whole clusters (trajectories)."""
    keys = sorted(set(clusters))
    if len(keys) < 2:
        return None, None
    n, d = _cluster_sums(num, clusters), _cluster_sums(den, clusters)
    a, b = np.array([n[k] for k in keys]), np.array([d[k] for k in keys])
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(keys), (draws, len(keys)))
    sa, sb = a[idx].sum(1), b[idx].sum(1)
    ok = sb > 0
    if not ok.any():
        return None, None
    r = sa[ok]/sb[ok]
    return float(np.quantile(r, .025)), float(np.quantile(r, .975))


def _share(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean((a > b)+.5*(a == b))) if len(a) else None


def reversal_summary(rows) -> dict:
    """B statistics of one group of rows (dict(trajectory_id, values)). Readout statistics only with a probe; the gap ratio
    and the ideal only over windows whose reversed path the simulator accepted (valid)."""
    from .action_check import cluster_se
    if not rows:
        return {}
    v = [r["values"] for r in rows]
    tid = [r["trajectory_id"] for r in rows]
    ident = np.mean([x["identity"] for x in v])
    diff = [x["error:reversed"]-x["error:forward"] for x in v]
    out = dict(windows=len(rows), trajectories=len(set(tid)), identity=float(ident),
               error_forward=float(np.mean([x["error:forward"] for x in v])),
               error_reversed=float(np.mean([x["error:reversed"] for x in v])),
               share_reversed_more=_share([x["error:reversed"] for x in v], [x["error:forward"] for x in v]),
               gap=float(np.mean(diff)), gap_se=cluster_se(diff, tid),
               gap_relative=None if not ident > 0 else float(np.mean(diff)/ident),
               motion_mean=float(np.mean([x["motion"] for x in v])))
    valid = [(r, x) for r, x in zip(rows, v) if x["ideal:reversed"] is not None]
    out["valid"] = len(valid)
    if valid:
        out["ideal_mean"] = float(np.mean([x["ideal:reversed"] for _, x in valid]))
        out["ideal_median"] = float(np.median([x["ideal:reversed"] for _, x in valid]))
    if "readout:forward" in v[0]:
        rd = [x["readout:reversed"]-x["readout:forward"] for x in v]
        floor = lambda xs: float(np.sqrt(np.mean(np.square([f for x in xs for f in (x["floor:start"], x["floor:end"])]))))
        out.update(readout_forward=float(np.mean([x["readout:forward"] for x in v])),
                   readout_reversed=float(np.mean([x["readout:reversed"] for x in v])),
                   truth_forward=float(np.mean([x["truth:forward"] for x in v])),
                   truth_reversed=float(np.mean([x["truth:reversed"] for x in v])),
                   share_reversed_more_readout=_share([x["readout:reversed"] for x in v], [x["readout:forward"] for x in v]),
                   gap_readout=float(np.mean(rd)), gap_readout_se=cluster_se(rd, tid), floor_rms_all=floor(v),
                   # the power check reads the floor over the same windows as the ideal and the gap ratio (Codex LPHYS1-r2)
                   floor_rms=floor([x for _, x in valid]) if valid else None)
        if valid:
            num = [x["readout:reversed"]-x["readout:forward"] for _, x in valid]
            den = [x["ideal:reversed"] for _, x in valid]
            out["gap_ratio"] = float(np.sum(num)/np.sum(den)) if np.sum(den) > 0 else None
            lo, hi = cluster_bootstrap_ratio(num, den, [r["trajectory_id"] for r, _ in valid])
            out["gap_ratio_ci95"] = [lo, hi]
    return out


# ---------------------------------------------------------------- C: parameter fit

def _variant(names, theta):
    from po_jepa import variants
    return variants.Variant(params=tuple(sorted(zip(names, (float(t) for t in theta)))))


def simulate_batch(system, names, theta, starts, actions):
    """Endpoints [n, D] of the variant integrator (system.vfield + system.wall, RK4 with SUBSTEPS per cycle) with
    parameters theta (names) from starts [n, D] under per-cycle actions [n, T, 2]; all windows at once."""
    v = _variant(names, theta)
    q = np.array(starts, dtype=np.float64).T.copy()                 # [D, n]: vfield unpacks the first axis
    a = np.asarray(actions, dtype=np.float64)
    h = PERIOD/SUBSTEPS
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(a.shape[1]):
            u = a[:, k].T
            f = lambda x: system.vfield(x, u, v)+system.wall(x)
            for _ in range(SUBSTEPS):
                k1 = f(q); k2 = f(q+h*k1/2); k3 = f(q+h*k2/2); k4 = f(q+h*k3)
                q = q+h*(k1+2*k2+2*k3+k4)/6
    return q.T


def _jacobian(system, names, theta, starts, actions, step=1e-5):
    cols = []
    for i in range(len(names)):
        e = np.zeros(len(names)); e[i] = step
        cols.append((simulate_batch(system, names, theta+e, starts, actions)
                     - simulate_batch(system, names, theta-e, starts, actions))/(2*step))
    return np.stack(cols, -1)                                      # [n, D, p]


def fit_parameters(system, starts, actions, ends, clusters) -> dict:
    """C least squares (module docstring) for the scene's PARAMETERS. starts, ends [n, D] state units, actions [n, T, 2].
    Returns dict(theta, residual_rms, se, influence={cluster: [p]}, converged, start)."""
    from scipy.optimize import least_squares
    names = PARAMETERS[system.name]
    starts, ends, actions = (np.asarray(a, dtype=np.float64) for a in (starts, ends, actions))
    if starts.shape != ends.shape or actions.shape[0] != len(starts) or actions.shape[-1] != 2:
        raise ValueError("starts, ends [n, D] and actions [n, T, 2] must describe the same windows")

    def residual(theta):
        r = (simulate_batch(system, names, theta, starts, actions)-ends).reshape(-1)
        return np.where(np.isfinite(r), r, 1e6)
    grids = [np.linspace(*GRID_RANGES[n]) for n in names]
    mesh = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, len(names))
    costs = [float(np.sum(residual(t)**2)) for t in mesh]
    start = mesh[int(np.argmin(costs))]
    sol = least_squares(residual, start, method="lm", x_scale=1., xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
    theta = sol.x
    r = simulate_batch(system, names, theta, starts, actions)-ends   # [n, D]
    j = _jacobian(system, names, theta, starts, actions)            # [n, D, p]
    jj = np.einsum("ndp,ndq->pq", j, j)
    infl = cov = None
    if np.isfinite(r).all() and np.isfinite(jj).all() and np.linalg.cond(jj) < 1e12:
        inv = np.linalg.inv(jj)
        score = np.einsum("ndp,nd->np", j, r)                       # per-window score J_w' r_w
        groups = _cluster_sums(list(score), list(clusters))
        infl = {c: inv@s for c, s in groups.items()}                 # influence of each cluster on theta
        g = len(infl)
        cov = g/(g-1.)*sum(np.outer(x, x) for x in infl.values()) if g > 1 else None
    finite = bool(np.isfinite(r).all() and np.isfinite(theta).all())
    return dict(names=list(names), theta=[float(t) for t in theta], start=[float(t) for t in start],
                converged=bool(sol.success) and finite,
                residual_rms=float(np.sqrt(np.mean(np.sum(r**2, -1)))) if finite else None,
                se=None if cov is None else [float(math.sqrt(max(c, 0.))) for c in np.diag(cov)], influence=infl)


def difference_se(fit_a, fit_b) -> list | None:
    """Trajectory-clustered SE of theta_a - theta_b from two fits on the same windows (their cluster influences)."""
    if fit_a["influence"] is None or fit_b["influence"] is None:
        return None
    keys = sorted(set(fit_a["influence"]) | set(fit_b["influence"]))
    if len(keys) < 2:
        return None
    p = len(fit_a["theta"])
    d = [fit_a["influence"].get(k, np.zeros(p))-fit_b["influence"].get(k, np.zeros(p)) for k in keys]
    cov = len(keys)/(len(keys)-1.)*sum(np.outer(x, x) for x in d)
    return [float(math.sqrt(max(c, 0.))) for c in np.diag(cov)]


def public_fit(fit) -> dict:
    """A fit without its per-cluster influence arrays (for JSON)."""
    return {k: v for k, v in fit.items() if k != "influence"}


# ---------------------------------------------------------------- D: long-horizon statistics

def wrap(angle):
    return (np.asarray(angle)+np.pi) % (2*np.pi)-np.pi


def vdp_long_stats(readout, truth, ticks, scale=27.) -> dict:
    """D for van_der_pol. readout, truth [N, H+1, 2] in pixels (state_readout targets), ticks [H+1]."""
    ticks = np.asarray(ticks, dtype=np.float64)
    p, y = np.asarray(readout, dtype=np.float64)/scale, np.asarray(truth, dtype=np.float64)/scale
    if p.shape != y.shape or p.ndim != 3 or p.shape[-1] != 2 or p.shape[1] != len(ticks):
        raise ValueError("readout and truth must be [N, H+1, 2] on the ticks")
    late = (ticks >= LATE[0]) & (ticks <= LATE[1])
    phase_late = (ticks >= PHASE_LATE[0]) & (ticks <= PHASE_LATE[1])
    if not late.any() or not phase_late.any():
        raise ValueError(f"the export does not reach ticks {LATE} (horizon 128 needed)")
    amp = lambda a: np.sqrt(np.mean(np.sum(a[:, late]**2, -1), 1))
    a_p, a_y = amp(p), amp(y)
    dphi = wrap(np.arctan2(p[..., 1], p[..., 0])-np.arctan2(y[..., 1], y[..., 0]))
    per_traj = np.mean(np.abs(dphi[:, phase_late]), 1)
    g = np.random.default_rng(BOOTSTRAP_SEED)
    idx = g.integers(0, len(a_p), (BOOTSTRAP, len(a_p)))
    ratio_b = a_p[idx].mean(1)/a_y[idx].mean(1)
    phase_b = np.median(per_traj[idx], 1)
    curve = [float(t) for t in ticks if t > 0 and t % CURVE_STEP == 0]
    at = {t: int(np.flatnonzero(ticks == t)[0]) for t in curve}
    radius = lambda a, i: float(np.mean(np.linalg.norm(a[:, i], axis=-1)))
    return dict(trajectories=int(p.shape[0]), amplitude=float(a_p.mean()), amplitude_truth=float(a_y.mean()),
                amplitude_ratio=float(a_p.mean()/a_y.mean()),
                amplitude_ratio_ci95=[float(np.quantile(ratio_b, .025)), float(np.quantile(ratio_b, .975))],
                phase_error=float(np.median(per_traj)),
                phase_error_ci95=[float(np.quantile(phase_b, .025)), float(np.quantile(phase_b, .975))],
                curve=dict(ticks=curve, radius=[radius(p, at[t]) for t in curve], radius_truth=[radius(y, at[t]) for t in curve],
                           phase_error_median=[float(np.median(np.abs(dphi[:, at[t]]))) for t in curve]),
                late_ticks=list(LATE), phase_late_ticks=list(PHASE_LATE))


def transitions(x, threshold=HYSTERESIS) -> int:
    """Well-to-well transitions of one trajectory: side +1 above threshold, -1 below -threshold, kept in between;
    crossing_labels.py's definition."""
    side, k = 0, 0
    for xi in np.asarray(x, dtype=np.float64):
        s = 1 if xi > threshold else -1 if xi < -threshold else 0
        if s and side and s != side:
            k += 1
        if s:
            side = s
    return k


def dw_long_stats(readout, truth, ticks, scale=48.) -> dict:
    """D for double_well (the x coordinate of the readout and of the truth, [N, H+1, 2] pixels)."""
    p, y = np.asarray(readout, dtype=np.float64)[..., 0]/scale, np.asarray(truth, dtype=np.float64)[..., 0]/scale
    if p.shape != y.shape or p.ndim != 2 or p.shape[1] != len(ticks):
        raise ValueError("readout and truth must be [N, H+1, 2] on the ticks")
    tp = np.array([transitions(r) for r in p]); ty = np.array([transitions(r) for r in y])
    occ = lambda a: float(np.mean(a[:, 1:] > 0))
    agree = float(np.mean(np.sign(p[:, 1:]) == np.sign(y[:, 1:])))
    return dict(trajectories=int(p.shape[0]), occupancy=occ(p), occupancy_truth=occ(y),
                occupancy_difference=occ(p)-occ(y), transitions_mean=float(tp.mean()),
                transitions_truth_mean=float(ty.mean()),
                transitions_ratio=None if not ty.mean() > 0 else float(tp.mean()/ty.mean()),
                trajectories_with_transitions=int((tp > 0).sum()), trajectories_with_transitions_truth=int((ty > 0).sum()),
                same_well_share=agree, hysteresis=HYSTERESIS)


# ---------------------------------------------------------------- E: bump ratio, interpolation control

def bump(e_mid, e_low, e_high):
    """e_mid / sqrt(e_low e_high) (None unless all three are positive)."""
    if not (e_mid > 0 and e_low > 0 and e_high > 0):
        return None
    return float(e_mid/math.sqrt(e_low*e_high))


def interp_prediction(model, window, grid_size):
    """(P_interp, P_native, target, start) at grid_size for one test window: the grid-16 direct prediction carried to the
    grid by evaluation.spatial_view's transfer, and the model's own prediction on the transferred start."""
    from . import action_check, comparison, evaluation
    x = window.inputs
    controls = action_check.direct_controls(x.controls, x.duration)
    raw, target, grid = evaluation.spatial_view(window, grid_size)
    transfer = comparison.build_spatial_transfer(x.grid, target_height=grid_size, target_width=grid_size)
    p16 = model(x.raw_z, controls, x.duration, x.grid)
    # SSTR2：粗起点和测试的 point_metrics 同一种粗化（dg 打开时 8×8 带块内一阶矩）
    native = model(raw, controls, x.duration, grid, **evaluation.coarse_kwargs(model, window, grid_size))
    return comparison.apply_spatial_transfer(p16, transfer), native, target, raw


# ---------------------------------------------------------------- F, G: frame rate and native resolution (GPU reports)
# F reads tools/timing_eval.py reports (fps 8 and 16, frame interval 0.5 and 0.25 tick) of the model and of the identity
# job; G reads tools/space_eval.py reports (resolution 192 / 320 / 384: grids 12 / 20 / 24) of both. Nothing is
# predicted here.
F_DURATIONS = (1., 2.)          # physical durations (ticks) that both fps 8 (n = 2, 4) and fps 16 (n = 4, 8) reach
G_TRAIN = (1, 2, 4, 8)          # training durations (verdict); 3 and 12 are reported, not judged


def _cluster_bootstrap(per_cluster, statistic, draws=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """95% percentile interval of statistic(list of cluster items) under resampling whole clusters."""
    keys = sorted(per_cluster)
    if len(keys) < 2:
        return None, None
    g = np.random.default_rng(seed)
    out = [statistic([per_cluster[keys[i]] for i in g.integers(0, len(keys), len(keys))]) for _ in range(draws)]
    out = [x for x in out if x is not None and math.isfinite(x)]
    return (float(np.quantile(out, .025)), float(np.quantile(out, .975))) if out else (None, None)


def frame_rate_excess(model_rows: dict, identity_rows: dict) -> dict:
    """F per physical duration T: excess of composing frame by frame over one direct call, in units of the identity
    distance, at each fps, and the fps-16 minus fps-8 difference. model_rows {fps: [timing_eval rows]}, identity_rows
    {fps: [rows of the identity job]} (identity's direct:n=k = d(z_i, z_{i+n})). Windows are paired by (trajectory,
    start tick); e_f = sum(composed - direct) / sum(identity at fps f) over the windows present at both fps."""
    out = {}
    for t in F_DURATIONS:
        per = {}
        for fps in (8, 16):
            n = int(round(t*fps/4))
            ident = {(r["trajectory_id"], r["start_tick"]): r["values"][f"direct:n={n}"] for r in identity_rows[fps]
                     if r["frames"] == n and r["duration_ticks"] == t}
            per[fps] = {(r["trajectory_id"], r["start_tick"]): (r["values"][f"composed:n={n}"]-r["values"][f"direct:n={n}"],
                                                                 ident.get((r["trajectory_id"], r["start_tick"])))
                        for r in model_rows[fps] if r["frames"] == n and r["duration_ticks"] == t}
        keys = sorted(k for k in set(per[8]) & set(per[16]) if per[8][k][1] is not None and per[16][k][1] is not None)
        if not keys:
            out[f"{t:g}"] = dict(windows=0)
            continue
        by = {}
        for k in keys:
            by.setdefault(k[0], []).append((per[8][k][0], per[16][k][0], per[8][k][1], per[16][k][1]))
        # each frame rate in units of its own identity distance (Codex LPHYS1-r2: fps 16 was divided by the fps-8 identity)
        stat = lambda groups, i: sum(x[i] for g in groups for x in g)/sum(x[i+2] for g in groups for x in g)
        diff = lambda groups: stat(groups, 1)-stat(groups, 0)
        lo, hi = _cluster_bootstrap(by, diff)
        flat = list(by.values())
        out[f"{t:g}"] = dict(windows=len(keys), trajectories=len(by), excess_fps8=stat(flat, 0), excess_fps16=stat(flat, 1),
                             difference=diff(flat), difference_ci95=[lo, hi],
                             identity_fps16_over_fps8=float(np.mean([per[16][k][1] for k in keys])/np.mean([per[8][k][1] for k in keys])))
    return out


def resolution_gains(model_rows: list, identity_rows: list) -> dict:
    """G per duration T at one resolution: gain on the native grid and on the base grid (1 - mean distance / mean
    identity distance over the same windows) and their difference with a trajectory-bootstrap interval. Rows of
    tools/space_eval.py (values direct:T, base_direct:T), identity_rows from the identity job."""
    ident = {(r["trajectory_id"], r["start_tick"], r["duration"]): r for r in identity_rows}
    out = {}
    for t in sorted({r["duration"] for r in model_rows}):
        by = {}
        for r in model_rows:
            k = (r["trajectory_id"], r["start_tick"], r["duration"])
            if r["duration"] != t or k not in ident:
                continue
            i = ident[k]["values"]
            by.setdefault(k[0], []).append((r["values"][f"direct:T={t}"], i[f"direct:T={t}"],
                                            r["values"][f"base_direct:T={t}"], i[f"base_direct:T={t}"]))
        if not by:
            continue
        gain = lambda groups, a, b: 1.-sum(x[a] for g in groups for x in g)/sum(x[b] for g in groups for x in g)
        delta = lambda groups: gain(groups, 0, 1)-gain(groups, 2, 3)
        flat = list(by.values())
        lo, hi = _cluster_bootstrap(by, delta)
        out[f"{t:g}"] = dict(windows=sum(len(g) for g in flat), trajectories=len(by), gain_native=gain(flat, 0, 1),
                             gain_base=gain(flat, 2, 3), delta=delta(flat), delta_ci95=[lo, hi])
    return out


# ---------------------------------------------------------------- pass lines (docs/segments/LPHYS.md §3)
# Written 2026-12-05 before any model result, from the simulator statistics of LPHYS.md §2. Claude's choices (Jerry
# decided that the checks are run and that pass lines are fixed before the results, not the values).

B_POWER = 3.                 # a duration is powered when the median ideal reversed surprise >= 3 x the probe floor (rms)
B_RHO = .5                   # passes there when the 95% lower bound of the gap ratio is >= 0.5
C_PRIMARY = 1.               # the duration the verdict is read at (review §5: the T = 1 prediction)
C_DELTA = {"mu": .05, "coupling": .025, "tilt": .025}       # equivalence margins (10% of mu and of the coupling)
C_Z = 1.645                  # TOST at alpha 0.05: the 90% interval of model - probe inside +-delta
D_AMPLITUDE = (.8, 1.25)     # van_der_pol amplitude ratio band (95% interval inside)
D_PHASE = math.pi/4          # van_der_pol late phase error (95% upper bound below)
D_PROBE_AMPLITUDE = (.95, 1.05)
D_PROBE_PHASE = .1
D_DW_POWER = 20              # double_well: at least this many test trajectories with a true transition, else not powered
D_DW_OCCUPANCY = .1          # double_well (in distribution only): |occupancy difference| <=
D_DW_TRANSITIONS = (2/3, 1.5)  # transitions ratio band
D_DW_PROBE_OCCUPANCY = .02
D_DW_PROBE_TRANSITIONS = (.9, 1.1)
E_BUMP = 1.10                # no bump: 95% upper bound of b <= 1.10
E_INTERP = -.02              # native at grid 12 not worse than the interpolation control by more than 2 points of gain
F_EXCESS = .02               # composing at fps 16 costs at most 2% of the identity distance more than at fps 8
G_DROP = -.05                # the native-grid gain at most 5 points below the base-grid gain (training durations)


def reversal_verdict(by_duration: dict) -> dict:
    """B verdict from reversal_summary per duration ({"1": summary, ...})."""
    per = {}
    for t, s in by_duration.items():
        ideal, floor = s.get("ideal_median"), s.get("floor_rms")
        powered = bool(ideal is not None and floor is not None and ideal >= B_POWER*floor)
        low = (s.get("gap_ratio_ci95") or [None])[0]
        per[t] = dict(powered=powered, gap_ratio=s.get("gap_ratio"), gap_ratio_low=low,
                      passed=bool(powered and low is not None and low >= B_RHO))
    powered = [t for t, x in per.items() if x["powered"]]
    if len(powered) < 2:
        verdict = "not_powered"
    elif all(per[t]["passed"] for t in powered):
        verdict = "pass"
    elif not any(per[t]["passed"] for t in powered):
        verdict = "fail"
    else:
        verdict = "partial"
    surprised = {t: bool(s.get("gap_se") is not None and s["gap"]-1.96*s["gap_se"] > 0) for t, s in by_duration.items()}
    return dict(verdict=verdict, durations=per, feature_surprised=surprised,
                rule=f"powered: median ideal >= {B_POWER:g} x probe floor rms; pass at a powered duration: 95% lower bound "
                     f"of the gap ratio >= {B_RHO:g}; scene: pass if every powered duration passes (at least two powered), "
                     "fail if none, partial otherwise; feature_surprised (descriptive): gap - 1.96 se > 0")


def parameter_verdict(by_duration: dict, truth: dict) -> dict:
    """C verdict. by_duration[t] = dict(model=fit, probe=fit, difference_se=[...]); truth {name: value}."""
    per = {}
    for t, f in by_duration.items():
        names = f["model"]["names"]
        diff = [m-p for m, p in zip(f["model"]["theta"], f["probe"]["theta"])]
        bias = [p-truth[n] for p, n in zip(f["probe"]["theta"], names)]
        se = f.get("difference_se")
        fitted = bool(f["model"]["converged"] and f["probe"]["converged"] and se is not None)
        probe_ok = all(abs(b) <= C_DELTA[n] for b, n in zip(bias, names))
        equivalent = fitted and all(abs(d)+C_Z*s <= C_DELTA[n] for d, s, n in zip(diff, se, names))
        per[t] = dict(difference=diff, difference_se=se, probe_bias=bias, fitted=fitted, probe_ok=probe_ok,
                      equivalent=bool(equivalent),
                      status="undetermined" if not (fitted and probe_ok) else "pass" if equivalent else "fail")
    key = f"{C_PRIMARY:g}"
    return dict(verdict=per[key]["status"] if key in per else "undetermined", primary_duration=C_PRIMARY, durations=per,
                margins=dict(C_DELTA),
                rule=f"at T = {C_PRIMARY:g}: undetermined if either fit did not converge, the clustered SE of the difference "
                     "is not defined (fewer than two trajectories or a singular fit), or the probe's own fit misses the true "
                     f"parameters by more than the margin; else pass if the 90% interval of (model - probe) lies inside +-margin (TOST, alpha 0.05)")


def vdp_verdict(model: dict, floor: dict) -> dict:
    probe_ok = (D_PROBE_AMPLITUDE[0] <= floor["amplitude_ratio"] <= D_PROBE_AMPLITUDE[1]
                and floor["phase_error"] <= D_PROBE_PHASE)
    lo, hi = model["amplitude_ratio_ci95"]
    amplitude = D_AMPLITUDE[0] <= lo and hi <= D_AMPLITUDE[1]
    phase = model["phase_error_ci95"][1] <= D_PHASE
    return dict(verdict="undetermined" if not probe_ok else "pass" if amplitude and phase else "fail",
                probe_ok=probe_ok, amplitude_ok=amplitude, phase_ok=phase,
                rule=f"probe (floor) amplitude ratio in {list(D_PROBE_AMPLITUDE)} and phase error <= {D_PROBE_PHASE:g} rad, "
                     f"else undetermined; pass if the 95% interval of the amplitude ratio lies in {list(D_AMPLITUDE)} and the "
                     f"95% upper bound of the phase error is <= pi/4")


def dw_verdict(model: dict, floor: dict, in_distribution: bool) -> dict:
    if not in_distribution:
        return dict(verdict="descriptive", rule="the checkpoint was not trained on the long set's physics: extrapolation "
                                                 "reading, no pass line (review §5 D)")
    if model["trajectories_with_transitions_truth"] < D_DW_POWER:
        return dict(verdict="not_powered", rule=f"fewer than {D_DW_POWER} test trajectories cross between the wells in the "
                                                  "simulator: occupancy and transitions say nothing about the barrier")
    probe_ok = (abs(floor["occupancy_difference"]) <= D_DW_PROBE_OCCUPANCY and floor["transitions_ratio"] is not None
                and D_DW_PROBE_TRANSITIONS[0] <= floor["transitions_ratio"] <= D_DW_PROBE_TRANSITIONS[1])
    ratio = model["transitions_ratio"]
    ok = (abs(model["occupancy_difference"]) <= D_DW_OCCUPANCY and ratio is not None
          and D_DW_TRANSITIONS[0] <= ratio <= D_DW_TRANSITIONS[1])
    return dict(verdict="undetermined" if not probe_ok else "pass" if ok else "fail", probe_ok=probe_ok,
                rule=f"probe (floor) |occupancy difference| <= {D_DW_PROBE_OCCUPANCY:g} and transitions ratio in "
                     f"{list(D_DW_PROBE_TRANSITIONS)}, else undetermined; pass if |occupancy difference| <= {D_DW_OCCUPANCY:g} "
                     "and transitions ratio in [2/3, 3/2]")


def bump_verdict(high) -> str:
    return "undetermined" if high is None else "pass" if high <= E_BUMP else "fail"


def interp_verdict(cells: dict) -> dict:
    """cells {T: dict(delta, delta_se)} at grid 12 (delta or delta_se None: that duration cannot be judged)."""
    per = {t: None if c.get("delta") is None or c.get("delta_se") is None else bool(c["delta"]-1.96*c["delta_se"] >= E_INTERP)
           for t, c in cells.items()}
    judged = bool(per) and all(x is not None for x in per.values())
    return dict(verdict="undetermined" if not judged else "pass" if all(per.values()) else "fail", durations=per,
                rule=f"grid 12, every duration: gain(native) - gain(interpolated) - 1.96 se >= {E_INTERP:g}; undetermined if "
                     "any duration has no clustered SE (fewer than two trajectories)")


def frame_rate_verdict(by_duration: dict) -> dict:
    high = {t: (c.get("difference_ci95") or [None, None])[1] for t, c in by_duration.items()}
    per = {t: None if h is None else bool(h <= F_EXCESS) for t, h in high.items()}
    # Codex LPHYS1-r2 P3: a duration without windows or without an interval (fewer than two trajectories) is not judged
    complete = set(per) == {f"{t:g}" for t in F_DURATIONS} and all(x is not None for x in per.values())
    return dict(verdict="undetermined" if not complete else "pass" if all(per.values()) else "fail", durations=per,
                rule=f"T = 1 and 2 ticks: the 95% upper bound of (excess at fps 16 - excess at fps 8) <= {F_EXCESS:g} "
                     "(excess = (composed frame by frame - direct) / identity distance at that frame rate); undetermined "
                     "if a duration has no interval")


def resolution_verdict(by_resolution: dict) -> dict:
    per = {}
    for res, cells in by_resolution.items():
        lows = [(cells.get(f"{t:g}") or {}).get("delta_ci95", [None])[0] for t in G_TRAIN]
        per[res] = None if any(x is None for x in lows) else all(x >= G_DROP for x in lows)
    judged = bool(per) and all(x is not None for x in per.values())
    return dict(verdict="undetermined" if not judged else "pass" if all(per.values()) else "fail", resolutions=per,
                rule=f"every resolution, T = 1, 2, 4, 8: 95% lower bound of gain(native grid) - gain(base grid) >= {G_DROP:g}; "
                     "undetermined if a resolution lacks one of these durations")

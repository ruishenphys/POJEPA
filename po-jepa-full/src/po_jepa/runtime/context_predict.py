"""P2: one prediction entry point for every trained arm, from a 32-tick context (Stage 1, E3 and the website).

Given the features of the 33 frames Z_{s-32} ... Z_s, the 32 commanded actions a_{s-32} ... a_{s-1} before the start
tick s and the H actions a_s ... a_{s+H-1} after it, predict_window returns the predictions of Z_{s+1} ... Z_{s+H}
(row h is the prediction for tick s+h+1), in the frozen-encoder feature space [256, 1408].

The rollout is the main evaluation's own (evaluation.unit_rollout): H steps of one control cycle, step k starting from
the prediction of step k-1 and reading only its own cycle's action; no intermediate ground truth is read. The start
frame carries the scene context exactly as the readers attach it (scene_data.observation_for): the K frames and K
actions before s for a model with K context frames (K = 32, 8 or 4: the last K of the given 32), only the start time
for a time-only model, nothing for a model with neither switch. The actions are in model units (the simulation scenes
use scale 1 and offset 0, so commanded = model units), one value per tick.

    predictor = load_predictor(run_dir, device="cuda:0")          # a run.py run output (job.json below it)
    z_hat = predict_window(predictor, z_context, u_context, u_future, start_tick=s)

load_predictor sets the process's dataset and variant environment from the run's job.json (tools/plan_v7._job_env),
rebuilds the model of that condition and loads the checkpoint selected on validation (v7jobs.load_for_evaluation: the
run's condition, dataset, seed and preregistration must match the current code). The dataset environment is read once
when po_jepa.datasets is first imported, so call load_predictor in a fresh process before anything else imports po_jepa
(one run per process; a second run with another dataset, mixture or training-count setting is refused).

Windows: H in HORIZONS, start tick 32 <= s and s + H <= 64 (the v1.4 registered trajectories have 65 feature steps).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys

import torch

HORIZONS = (1, 2, 4, 8, 16, 32)
CONTEXT = 32                 # datasets.REGISTERED_CONTEXT_TICKS
LAST_TICK = 64               # v1.4 registered horizon
TOKENS, WIDTH, ACTION_DIM = 256, 1408, 2
ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Predictor:
    model: torch.nn.Module
    condition: str
    job: dict
    job_dir: Path
    device: torch.device
    selected: dict | None


_LOADED: list = []          # the environment this process was set up for (one run per process)


def _environment_keys() -> dict:
    keys = ("PO_JEPA_DATASET", "PO_JEPA_MIXTURE", "PO_JEPA_SCENE_TRAIN_COUNTS", "PO_JEPA_SMOKE_EVAL_COUNT")
    return {k: os.environ.get(k, "") for k in keys}


def load_predictor(run_dir, device="cpu", *, features_root=None) -> Predictor:
    """The selected checkpoint of a run.py run (see the module docstring). features_root: the features root the run
    was trained on; only needed when the run used per-scene training counts of a multi-scene generator (the scene
    labels are read from the encoded manifests)."""
    if str(ROOT/"tools") not in sys.path:
        sys.path.insert(0, str(ROOT/"tools"))
    import plan_v7
    before = dict(os.environ)
    if features_root is not None:
        os.environ["PO_JEPA_FEATURES_ROOT"] = str(Path(features_root).resolve())
    job_dir, job = plan_v7._job_env(Path(run_dir))
    wanted = _environment_keys()
    if _LOADED and _LOADED[0] != wanted:
        os.environ.clear(); os.environ.update(before)
        raise ValueError("this process already loaded a run with another dataset environment; use one process per run")
    from po_jepa import datasets
    expected = datasets.parse(os.environ["PO_JEPA_DATASET"])
    mixture = datasets.mixture()
    if (datasets.active().tag != expected.tag or (mixture.name if mixture else "") != wanted["PO_JEPA_MIXTURE"]
            or datasets.format_train_counts(datasets.train_counts()) != wanted["PO_JEPA_SCENE_TRAIN_COUNTS"]
            or str(datasets.smoke_eval_count() or "") != wanted["PO_JEPA_SMOKE_EVAL_COUNT"]):
        raise ValueError("po_jepa.datasets was imported before load_predictor with another dataset environment; "
                         "call load_predictor first in a fresh process")
    if job.get("kind"):
        raise ValueError(f"{job_dir} is a {job['kind']} job; a run.py run directory is needed")
    from . import v7jobs
    device = torch.device(device)
    model, _loss, selected, _registration = v7jobs.load_for_evaluation(
        job["condition"], None if job["condition"] == "identity" else job_dir, device)
    model.eval()
    _LOADED[:] = [wanted]
    return Predictor(model, job["condition"], job, Path(job_dir), device, selected)


def _check(z_context, u_context, u_future, start_ticks):
    if not (isinstance(z_context, torch.Tensor) and z_context.ndim == 4
            and tuple(z_context.shape[1:3]) == (CONTEXT+1, TOKENS)):
        raise ValueError(f"z_context must be [B,{CONTEXT+1},{TOKENS},{WIDTH}] (the frames s-32 ... s)")
    batch = z_context.shape[0]
    if not (isinstance(u_context, torch.Tensor) and tuple(u_context.shape) == (batch, CONTEXT, ACTION_DIM)):
        raise ValueError(f"u_context must be [B,{CONTEXT},{ACTION_DIM}] (the actions of ticks s-32 ... s-1)")
    if not (isinstance(u_future, torch.Tensor) and u_future.ndim == 3 and u_future.shape[0] == batch
            and u_future.shape[2] == ACTION_DIM):
        raise ValueError(f"u_future must be [B,H,{ACTION_DIM}] (the actions of ticks s ... s+H-1)")
    horizon = int(u_future.shape[1])
    if horizon not in HORIZONS:
        raise ValueError(f"H must be one of {HORIZONS}, got {horizon}")
    ticks = [int(t) for t in start_ticks]
    if len(ticks) != batch or any(type(t) is not int and not float(t).is_integer() for t in start_ticks):
        raise ValueError("start_ticks: one integer start tick per window")
    if any(t < CONTEXT or t+horizon > LAST_TICK for t in ticks):
        raise ValueError(f"every window needs {CONTEXT} <= s and s + H <= {LAST_TICK}")
    for name, x in (("z_context", z_context), ("u_context", u_context), ("u_future", u_future)):
        if not torch.isfinite(x).all():
            raise ValueError(f"{name} must be finite")
    return batch, horizon, ticks


def _controls(u_future, ticks, device):
    """The future actions as one piecewise-constant path per window: H one-cycle segments from local time 0, physical
    origin s * P (the same layout cache._window_controls gives a window)."""
    from po_jepa.actions import ControlSpec, from_physical_segments
    batch, horizon, _ = u_future.shape
    spec = ControlSpec(2, .25, ("u_x", "u_y"), ("simulation_position_per_second",)*2, (-.5, -.5), (.5, .5), (1., 1.), (0., 0.),
                       "reference/protocol.md")
    start = torch.tensor([float(t) for t in ticks], dtype=torch.float64)
    steps = torch.arange(horizon, dtype=torch.float64)
    return from_physical_segments(
        starts_seconds=(start[:, None]+steps[None])*.25, ends_seconds=(start[:, None]+steps[None]+1)*.25,
        u_values=u_future.to(device=device, dtype=torch.float32),
        n_segments=torch.full((batch,), horizon, dtype=torch.int64), segment_valid=torch.ones((batch, horizon), dtype=torch.bool),
        origin_seconds=start*.25, control_spec=spec, source_ids=tuple(f"context-window-{i}" for i in range(batch)))


def _start_frame(z_context, u_context, ticks, device):
    """The start frame Z_s with the scene context of this run's variant attached (scene_data.observation_for)."""
    from po_jepa.scene_context import SceneObservation, attach
    from . import scene_data
    raw = z_context[:, CONTEXT].to(device=device, dtype=torch.float32).clone()
    settings = scene_data.scene_settings()
    if settings is None:
        return raw
    frames = settings[0]
    origin = torch.tensor([float(t) for t in ticks], dtype=torch.float64)
    if frames == 0:
        return attach(raw, SceneObservation(None, None, None, origin))
    context = z_context[:, CONTEXT-frames:CONTEXT].to(device=device, dtype=torch.float32).clone()
    actions = u_context[:, CONTEXT-frames:].to(device=device, dtype=torch.float32).clone()
    valid = torch.ones(context.shape[:2], dtype=torch.bool, device=device)
    return attach(raw, SceneObservation(context, actions, valid, origin))


@torch.no_grad()
def predict_windows(predictor: Predictor, z_context, u_context, u_future, start_ticks):
    """[B,H,256,1408] float32 predictions (CPU) for B windows of one horizon H; row h is tick s+h+1."""
    from po_jepa.geometry import regular_grid
    from . import comparison
    batch, horizon, ticks = _check(z_context, u_context, u_future, start_ticks)
    model, device = predictor.model, predictor.device
    if any(m.training for m in model.modules()):
        raise ValueError("the predictor must be in eval mode")
    state = _start_frame(z_context, u_context, ticks, device)
    rest = _controls(u_future, ticks, device)
    grid = regular_grid(16, 16)
    one = torch.ones(batch, dtype=torch.float64)
    out = []
    # evaluation.unit_rollout, keeping every step
    for k in range(horizon-1, 0, -1):
        pair = comparison.split_action_segments(rest, tau=one, sigma=one*k)
        state, rest = model(state, pair.first, one, grid), pair.second
        out.append(state.detach().float().cpu())
    out.append(model(state, rest, one, grid).detach().float().cpu())
    result = torch.stack(out, dim=1)
    if tuple(result.shape) != (batch, horizon, TOKENS, z_context.shape[3]) or not torch.isfinite(result).all():
        raise ValueError(f"prediction must be finite [B,H,{TOKENS},{WIDTH}], got {tuple(result.shape)}")
    return result


def predict_window(run_dir_or_predictor, z_context, u_context, u_future, *, start_tick: int, device="cpu"):
    """One window: z_context [33,256,1408] (ticks s-32 ... s), u_context [32,2] (ticks s-32 ... s-1), u_future [H,2]
    (ticks s ... s+H-1) -> [H,256,1408] (row h = tick s+h+1). The first argument is a Predictor or a run directory."""
    predictor = (run_dir_or_predictor if isinstance(run_dir_or_predictor, Predictor)
                 else load_predictor(run_dir_or_predictor, device))
    return predict_windows(predictor, z_context[None], u_context[None], u_future[None], [start_tick])[0]

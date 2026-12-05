"""ACT: privileged-state reference predictor and true-end-state lookup reference (evaluation only, tools/state_baseline.py).

What it is. Three pieces, all fitted on the train split only, with the simulator's true states as supervision:
  probe     R: start features -> state (runtime.state_readout ridge probe, fitted on train trajectories)
  dynamics  f: (state, action of one control cycle) -> state one cycle later; a small MLP on the true train transitions,
            applied T times for a T-cycle window (one rule for every duration)
  decoder   nearest-state lookup: the predicted state's nearest neighbour among the train-split library frames (Euclid in
            state_readout.target units); the prediction is that real frame's cached features
Prediction of a window:  y0 = R(z);  y_T = f(...f(f(y0, a_1), a_2)..., a_T);  P = features of the library frame nearest to y_T.
True-end-state lookup ("oracle" in the keys): the same decoder at the TRUE future state, P = lookup(y_T true). It uses
the future, so it is not a predictor.

How far the oracle can be read (Codex ACT1): it is a reference, NOT a bound.
  - The lookup minimises the distance between STATES, not the feature distance to the target. Nothing guarantees
    d(lookup(y_true), z*) <= d(lookup(y_hat), z*): a farther state neighbour can have closer features (frames of
    different trajectories differ by more than their state). The predictor can therefore beat the "oracle" on a window
    or on average without any error in the code.
  - error:oracle is the error of this one decoder at the true state. It is not a lower bound of the error of all
    decoders, and gain:oracle is not "the share of the feature change that the state determines". What it does show:
    one fixed decoder that sees nothing but the true state reaches this gain, so at least this much is reachable from
    the state alone.
  - oracle -> true_start -> real are controlled substitutions (true end state; true start state + dynamics; probe +
    dynamics). Their differences are not additive "losses" and need not be monotone.

What it is not (read before comparing it with a trained model):
  - It is not a like-for-like baseline. PO-JEPA, the Transformer and V-JEPA 2-AC never see simulator states; this
    predictor is told what the state variables are and is trained on their true values. Report it as a
    privileged-state reference.
  - It is not a small model. The MLP has `dynamics_parameters` weights (4,610 for a 2-d state), but the probe adds
    `probe_weights`, and the decoder is the stored library: `library_feature_values` numbers of real train features
    (4,757,913,600 for the default 400 trajectories). Never quote the 4,610 without the library.
  - It needs a low-dimensional, fully observed state that determines the frame: SUPPORTED scenes only. For
    advection_diffusion the state is a 256-d field; in simulation (2000-trajectory spec, 200 train trajectories as
    library, the states of the validation windows as queries; a scope decision, nothing was tuned on it) the nearest
    library field is farther (about 1.8) than the field moves in the window (0.65 at T = 1, 2.8 at T = 8), so a lookup
    there is worse than identity; second-order scenes need velocities. Refused, not approximated.
No test information enters by construction: probe, dynamics and library come from train trajectories; the windows are
validation or test windows of runtime.action_check, and the tool refuses a model whose recorded trajectories overlap
the evaluated ones. These checks read the model's own records: they catch mix-ups, they do not prove the origin of
files that were edited by hand (the provenance is the `fit` command that wrote the folder).

Per window (keys of `values`), z = start features, z* = real target, y = simulator states in target units, P_m the
looked-up frame of mode m, yhat_m the dynamics' state before the lookup:
  the keys of action_check (FEATURE_KEYS, TRUTH_KEYS, READOUT_KEYS) for the modes real / swap / zero, computed from
  P_m exactly as for a trained model: readout = R(P_m), the probe applied to the looked-up features. These are the
  keys to put next to a trained model. (error:main = error:real and shift:main = 0: there is no segmentation here.)
  Same algorithm, NOT the same reliability of the probe (Codex ACT1-fix1): P_m is a real train feature, inside the
  distribution the probe was fitted on, while a trained model's prediction can lie off it, and `floor` (probe on the
  real target) validates neither. The readout keys favour this reference in that respect; READOUT_SOURCE says so in
  every report. The probe is fitted on train trajectories that are not in the library (tools/state_baseline.py fit),
  so a looked-up frame is at least not one of the probe's own fit frames.
  dynamics_error:<m>     ||yhat_m - y_real||, m in real, swap, zero   (the internal state, BEFORE the lookup)
  dynamics_own:<m>, dynamics_cf_pred:<m>, dynamics_cf_error:<m>, dynamics_cf_inner:<m>   the same quantities as
                         own / cf_pred / cf_error / cf_inner with yhat in place of R(P): the response of the dynamics.
                         Three states can land on one library frame, so a dynamics response near 1 does not mean the
                         PREDICTION responds; that is what the action_check keys show.
  probe_error            ||R(z) - y_start||
  nn:<m>                 distance from the predicted state to its library neighbour, m in real, swap, zero
  error:oracle, nn:oracle              d(lookup(y_real), z*) and the neighbour distance
  error:oracle_start, nn:oracle_start  d(lookup(y_start), z): the decoder alone, at the start frame
  error:true_start, dynamics_error:true_start   the predictor started from the true y_start instead of R(z)
Summary: action_check.summarize plus gain:oracle, gain:true_start, the means of error:oracle_start and of the nn
distances, probe_error_rms, dynamics_error_rms:<m> (and :true_start), dynamics_response_gain / _explained:<m>.

Dynamics MLP: [(y - mean)/std, a/ACTION_SCALE] -> HIDDEN tanh -> HIDDEN tanh -> D, output scaled by the per-coordinate
std of the one-cycle change and added to y; float64, deterministic initialisation from `seed` (the global random
generator is neither read nor advanced), full-batch Adam with a cosine learning rate, one-step mean-squared error in
normalised units. No early stopping, nothing is selected on validation or test.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import action_check

SCHEMA = "po_jepa.state_baseline.v1"
SUPPORTED = ("double_well", "van_der_pol")
HIDDEN = 64
STEPS = 4000
LEARNING_RATE = 3e-3
SEED = 1703
ACTION_SCALE = .5
DYNAMICS_KEYS = (*(f"dynamics_error:{m}" for m in action_check.MODES),
                 *(f"dynamics_{k}:{m}" for m in action_check.ALTERNATIVES for k in ("own", "cf_pred", "cf_error", "cf_inner")))
EXTRA_KEYS = (*DYNAMICS_KEYS, "probe_error", *(f"nn:{m}" for m in action_check.MODES), "error:oracle", "nn:oracle",
              "error:oracle_start", "nn:oracle_start", "error:true_start", "dynamics_error:true_start")
READOUT_SOURCE = ("probe applied to the looked-up frame (the algorithm used for a trained model); dynamics_* keys are the state "
                  "before the lookup. Same algorithm, not the same reliability: a looked-up frame is a real train feature, "
                  "inside the distribution the probe was fitted on (not one of its fit frames: probe and library "
                  "trajectories are disjoint), while a trained model's prediction can lie off that distribution. Do not "
                  "rank response_* or the screen of this reference against a trained model's without that caveat")


def require_supported(system: str) -> None:
    if system not in SUPPORTED:
        raise ValueError(f"the state-lookup baseline supports {SUPPORTED} only (2-d fully observed state that determines "
                         f"the frame); {system} is refused, see the module docstring")


# ---------------------------------------------------------------- dynamics

class Dynamics(torch.nn.Module):
    """One-control-cycle state map y -> y + delta_std * net([(y - mean)/std, a/ACTION_SCALE]); float64, CPU."""

    def __init__(self, dim: int, action_dim: int = 2, hidden: int = HIDDEN):
        super().__init__()
        self.dim, self.action_dim, self.hidden = dim, action_dim, hidden
        rng = torch.get_rng_state()                 # torch.nn.Linear draws its default weights from the global generator
        try:
            self.net = torch.nn.Sequential(torch.nn.Linear(dim+action_dim, hidden), torch.nn.Tanh(),
                                           torch.nn.Linear(hidden, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, dim)).double()
        finally:
            torch.set_rng_state(rng)                # ... which is put back: constructing a Dynamics has no side effect
        for name in ("state_mean", "state_std", "delta_std"):
            self.register_buffer(name, torch.ones(dim, dtype=torch.float64) if name != "state_mean" else torch.zeros(dim, dtype=torch.float64))

    def inputs(self, state, action):
        return torch.cat(((state-self.state_mean)/self.state_std, action/ACTION_SCALE), dim=-1)

    def step(self, state, action):
        """state [B, D], action [B, m] (physical units) -> state one cycle later [B, D]."""
        return state+self.net(self.inputs(state, action))*self.delta_std

    def roll(self, state, actions):
        """state [B, D], actions [B, T, m] -> state after T cycles [B, D]."""
        for k in range(actions.shape[1]):
            state = self.step(state, actions[:, k])
        return state

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters())


def _initialise(model: Dynamics, seed: int) -> None:
    """torch.nn.Linear's default ranges, drawn from a private generator (no global random state)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in model.net:
            if isinstance(layer, torch.nn.Linear):
                bound = 1./math.sqrt(layer.in_features)
                layer.weight.copy_((torch.rand(layer.weight.shape, generator=g, dtype=torch.float64)*2-1)*bound)
                layer.bias.copy_((torch.rand(layer.bias.shape, generator=g, dtype=torch.float64)*2-1)*bound)


def transitions(states: np.ndarray, actions: np.ndarray) -> tuple:
    """states [n, L+1, D], actions [n, L, m] -> (y [n*L, D], a [n*L, m], y_next [n*L, D]) float64."""
    states, actions = np.asarray(states, dtype=np.float64), np.asarray(actions, dtype=np.float64)
    if states.ndim != 3 or actions.ndim != 3 or states.shape[:2] != (actions.shape[0], actions.shape[1]+1):
        raise ValueError("states [n, L+1, D] and actions [n, L, m] are needed")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("states and actions must be finite")
    d, m = states.shape[-1], actions.shape[-1]
    return states[:, :-1].reshape(-1, d), actions.reshape(-1, m), states[:, 1:].reshape(-1, d)


def fit_dynamics(states, actions, *, seed=SEED, steps=STEPS, lr=LEARNING_RATE, hidden=HIDDEN) -> tuple:
    """(Dynamics in eval mode, record). Full-batch Adam on the one-step error of the normalised change."""
    y, a, y_next = (torch.from_numpy(v) for v in transitions(states, actions))
    delta = y_next-y
    model = Dynamics(y.shape[1], a.shape[1], hidden)
    scale = lambda v: torch.where(v > 0, v, torch.ones_like(v))
    with torch.no_grad():
        model.state_mean.copy_(y.mean(0)); model.state_std.copy_(scale(y.std(0, unbiased=False)))
        model.delta_std.copy_(scale(delta.std(0, unbiased=False)))
    _initialise(model, seed)
    target = delta/model.delta_std
    x = model.inputs(y, a)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=lr)
    first = None
    with torch.enable_grad():
        for step in range(steps):
            for group in optimizer.param_groups:
                group["lr"] = .5*lr*(1.+math.cos(math.pi*step/steps))
            loss = (model.net(x)-target).square().mean()
            first = float(loss.detach()) if first is None else first
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        error = model.step(y, a)-y_next
        final = float((model.net(x)-target).square().mean())
    if not math.isfinite(final):
        raise ValueError("dynamics fit diverged")
    record = dict(samples=int(y.shape[0]), trajectories=int(np.asarray(states).shape[0]), state_dim=int(y.shape[1]),
                  action_dim=int(a.shape[1]), hidden=hidden, parameters=model.parameter_count(), seed=seed, steps=steps,
                  learning_rate=lr, first_loss=first, final_loss=final,
                  one_step_rmse=float(error.square().sum(1).mean().sqrt()),
                  one_step_change_rms=float(delta.square().sum(1).mean().sqrt()))
    return model, record


# ---------------------------------------------------------------- library (the lookup decoder)

@dataclass(frozen=True)
class Library:
    """Train-split frames keyed by their true state: trajectory_ids [M], ticks [M] int64, states [M, D] float64."""
    trajectory_ids: np.ndarray
    ticks: np.ndarray
    states: np.ndarray

    def __post_init__(self):
        m = len(self.trajectory_ids)
        if (self.trajectory_ids.dtype != np.int64 or self.ticks.dtype != np.int64 or self.states.dtype != np.float64
                or self.trajectory_ids.shape != (m,) or self.ticks.shape != (m,) or self.states.ndim != 2
                or self.states.shape[0] != m or m < 1 or not np.isfinite(self.states).all()):
            raise ValueError("library arrays have the wrong shape or dtype")

    def nearest(self, state) -> tuple:
        """(index, Euclidean distance) of the library frame whose state is nearest to `state` [D]; first one on ties."""
        y = np.asarray(state, dtype=np.float64)
        if y.shape != self.states.shape[1:] or not np.isfinite(y).all():
            raise ValueError("lookup state must be a finite vector of the library's dimension")
        d2 = ((self.states-y)**2).sum(1)
        index = int(np.argmin(d2))
        return index, float(math.sqrt(d2[index]))


def build_library(ids, states) -> Library:
    """ids [n], states [n, L, D]: every frame of every listed trajectory."""
    states = np.asarray(states, dtype=np.float64)
    n, length = states.shape[:2]
    return Library(np.repeat(np.asarray(ids, dtype=np.int64), length), np.tile(np.arange(length, dtype=np.int64), n),
                   states.reshape(n*length, -1).copy())


class FeatureStore:
    """Cached features of library frames: [1, 256, 1408] float32 on `device`. Only train trajectories of the approved cache."""

    def __init__(self, features, device):
        from po_jepa import datasets
        from . import data
        self.root, self.device = Path(features), device
        self.approved = data.approved_cache_metadata(features, splits=("train",))
        self.train = datasets.active().split_range("train")

    def __call__(self, library: Library, index: int) -> torch.Tensor:
        from . import cache
        tid, tick = int(library.trajectory_ids[index]), int(library.ticks[index])
        if tid not in self.train:
            raise ValueError("library frame is not a train trajectory")
        raw, m, sha = cache._read_complete_cache(self.root/f"{tid:04d}")
        if (m["trajectory_id"] != tid or m["split"] != "train" or sha != self.approved["manifest_sha256_by_id"][tid]
                or m["generation"]["evidence_role"] != "real_frozen_encoder" or m["frames"][tick]["tick"] != tick):
            raise ValueError(f"trajectory {tid}: not a real train cache of this dataset")
        return torch.from_numpy(np.array(raw[tick:tick+1], dtype=np.float32, copy=True)).to(self.device)


# ---------------------------------------------------------------- save / load

def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def save(folder, dynamics: Dynamics, library: Library, extra: dict) -> dict:
    """folder/dynamics.npz, library.npz, baseline.json (with the two files' SHA). The probe is saved by the caller
    (state_readout.save into folder/probe) before this; folder must already exist and hold no baseline.json."""
    folder = Path(folder)
    if (folder/"baseline.json").exists():
        raise FileExistsError(f"{folder} already holds a baseline")
    arrays = {k: v.detach().cpu().numpy() for k, v in dynamics.state_dict().items()}
    np.savez(folder/"dynamics.npz", **arrays)
    np.savez(folder/"library.npz", trajectory_ids=library.trajectory_ids, ticks=library.ticks, states=library.states)
    meta = dict(schema=SCHEMA, **extra, dynamics_shape=dict(dim=dynamics.dim, action_dim=dynamics.action_dim, hidden=dynamics.hidden),
                dynamics_sha256=_sha(folder/"dynamics.npz"), library_sha256=_sha(folder/"library.npz"))
    tmp = folder/"baseline.json.partial"
    tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False, allow_nan=False))
    tmp.replace(folder/"baseline.json")
    return meta


def load(folder, *, dataset_tag: str, system: str) -> tuple:
    """(Dynamics, Library, meta); checks schema, dataset, the files' SHA, shapes, and that the library is train-only."""
    from po_jepa import datasets
    folder = Path(folder)
    if not (folder/"baseline.json").exists():
        raise ValueError(f"{folder} holds no baseline.json")
    meta = json.loads((folder/"baseline.json").read_text())
    if meta.get("schema") != SCHEMA:
        raise ValueError("not a state baseline")
    if meta.get("dataset") != dataset_tag or meta.get("system") != system:
        raise ValueError(f"baseline was fitted on {meta.get('dataset')}, not {dataset_tag}")
    require_supported(system)
    for name in ("dynamics", "library"):
        if _sha(folder/f"{name}.npz") != meta[f"{name}_sha256"]:
            raise ValueError(f"baseline {name}.npz SHA mismatch")
    shape = meta["dynamics_shape"]
    dynamics = Dynamics(shape["dim"], shape["action_dim"], shape["hidden"])
    with np.load(folder/"dynamics.npz") as arrays:
        state = {k: torch.from_numpy(arrays[k]) for k in arrays.files}
    dynamics.load_state_dict(state, strict=True)
    dynamics.eval()
    for p in dynamics.parameters():
        p.requires_grad_(False)
    with np.load(folder/"library.npz") as arrays:
        library = Library(arrays["trajectory_ids"], arrays["ticks"], arrays["states"])
    train = datasets.active().split_range("train")
    if library.states.shape[1] != shape["dim"] or any(int(t) not in train for t in np.unique(library.trajectory_ids)):
        raise ValueError("baseline library does not match the dynamics or is not train-only")
    recorded = meta.get("library_trajectories")
    if (not isinstance(recorded, list) or any(type(t) is not int for t in recorded)
            or sorted(set(library.trajectory_ids.tolist())) != sorted(recorded) or len(set(recorded)) != len(recorded)):
        raise ValueError("baseline library trajectories differ from the recorded ones")
    return dynamics, library, meta


# ---------------------------------------------------------------- one window

@torch.no_grad()
def window_values(dynamics: Dynamics, library: Library, probe, store, config, window, row) -> dict:
    """All values of one window. row: a truth row of tools/action_check.py (actions, y_start, y per mode);
    store(library, index) -> features [1, N, E] on the window's device."""
    x = window.inputs
    z, target = x.raw_z, window.target.raw_z
    truth = {m: np.asarray(row["y"][m], dtype=np.float64) for m in action_check.MODES}
    y_start = np.asarray(row["y_start"], dtype=np.float64)
    read_start = probe(z)[0]
    actions = {m: torch.tensor(np.asarray(row["actions"][m], dtype=np.float64))[None] for m in action_check.MODES}

    def roll(start, mode):
        return dynamics.roll(torch.from_numpy(np.asarray(start, dtype=np.float64))[None], actions[mode])[0].numpy()

    def decode(state):
        index, distance = library.nearest(state)
        return store(library, index), distance

    states = {m: roll(read_start, m) for m in action_check.MODES}
    decoded = {m: decode(states[m]) for m in action_check.MODES}
    predictions = {m: decoded[m][0] for m in action_check.MODES}
    predictions[action_check.MAIN] = predictions["real"]                   # no segmentation here: main is real
    values = action_check.feature_values(predictions, z, target, config)
    # the comparable readout: the probe applied to the looked-up frames, exactly as for a trained model
    read = probe(torch.cat([*(predictions[m] for m in action_check.MODES), target]))
    read_main = dict(zip(action_check.MODES, read[:3]), **{action_check.MAIN: read[0]})   # main is real (see above)
    values.update(action_check.readout_values(read_main, read[3], y_start, truth))
    # the dynamics' own states, before the lookup
    internal = action_check.readout_values(dict(states, **{action_check.MAIN: states["real"]}), read[3], y_start, truth)
    for m in action_check.MODES:
        values[f"dynamics_error:{m}"] = internal[f"readout:{m}"]
        values[f"nn:{m}"] = decoded[m][1]
    for m in action_check.ALTERNATIVES:
        for k in ("own", "cf_pred", "cf_error", "cf_inner"):
            values[f"dynamics_{k}:{m}"] = internal[f"{k}:{m}"]
    values["probe_error"] = float(np.linalg.norm(read_start-y_start))
    oracle, oracle_start = decode(truth["real"]), decode(y_start)
    values.update({"error:oracle": action_check._distance(oracle[0], target, config), "nn:oracle": oracle[1],
                   "error:oracle_start": action_check._distance(oracle_start[0], z, config), "nn:oracle_start": oracle_start[1]})
    state = roll(y_start, "real")
    values.update({"error:true_start": action_check._distance(decode(state)[0], target, config),
                   "dynamics_error:true_start": float(np.linalg.norm(state-truth["real"]))})
    return action_check.finite(values)


def summarize(rows) -> dict:
    """action_check.summarize (the comparable keys) plus the reference's own keys."""
    out = action_check.summarize(rows)
    if not out:
        return out
    v = [r["values"] for r in rows]
    mean = lambda k, xs=v: float(np.mean([x[k] for x in xs]))
    rms = lambda k, xs=v: float(np.sqrt(np.mean([x[k]**2 for x in xs])))
    for name in ("oracle", "true_start"):
        out[f"error:{name}"] = mean(f"error:{name}")
        out[f"gain:{name}"] = None if not out["identity"] > 0 else 1.-out[f"error:{name}"]/out["identity"]
    out.update({"error:oracle_start": mean("error:oracle_start"), "probe_error_rms": rms("probe_error"),
                **{f"dynamics_error_rms:{m}": rms(f"dynamics_error:{m}") for m in (*action_check.MODES, "true_start")},
                **{f"nn_mean:{m}": mean(f"nn:{m}") for m in (*action_check.MODES, "oracle", "oracle_start")}})
    for m in action_check.ALTERNATIVES:
        mv = [r["values"] for r in rows if not r["identical"][m]]
        total = sum(x[f"cf_true:{m}"]**2 for x in mv)
        out[f"dynamics_response_gain:{m}"] = None if not total > 0 else sum(x[f"dynamics_cf_inner:{m}"] for x in mv)/total
        out[f"dynamics_response_explained:{m}"] = None if not total > 0 else 1.-sum(x[f"dynamics_cf_error:{m}"]**2 for x in mv)/total
    return out


def report_groups(rows) -> dict:
    """overall and by_duration; the screen is action_check.screen on the comparable (looked-up) keys."""
    overall = summarize(rows)
    by_duration = {f"{t:g}": summarize([r for r in rows if r["duration_cycles"] == t]) for t in action_check.DURATIONS}
    return dict(overall=overall, by_duration=by_duration, screen=action_check.screen(overall),
                screen_by_duration={t: action_check.screen(s) for t, s in by_duration.items()})

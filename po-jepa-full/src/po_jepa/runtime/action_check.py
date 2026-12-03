"""ACT: action-sensitivity check (evaluation only). Shared by tools/action_check.py and tools/state_baseline.py.

Why: the main evaluation has had `delta_act` since v7, and it has been about 1e-6 .. 1e-3 for the Transformer and PO-JEPA
all along, but it never raised an alarm: it is one unnormalised number (mean over every grid and duration of
d(Phi(z; u_donor), z*) - d(Phi(z; u), z*)), the tables carry no reference for how large it should be, and no acceptance
rule reads it. This module reports the same intervention per duration, adds a zero-action intervention, a physical
readout of each prediction, the true size of the intervention from the simulator, and a verdict.

Windows (grid 16, direct prediction, T in DURATIONS control cycles):
  test        every test trajectory x registered start (datasets.test_start_ticks) x T: the "point" queries of the
              main evaluation with T in {1, 2, 4, 8}
  validation  datasets.validation_ids() x START_TICKS x T: the 400 windows that select the checkpoint
Action modes, all for the same start frame z and the same real target z* (the frame the executed actions produced):
  real   the executed (commanded) actions of the window
  swap   the actions of the donor trajectory over the same ticks (test: datasets.donor_id, the donor of delta_act;
         validation: the next trajectory of datasets.validation_ids(), cyclic)
  zero   physical zero action over the whole window (same segment boundaries as real, values replaced)
The direct prediction is the one evaluation.point_metrics scores as future_jepa_distance (controls split at T/2 and
concatenated again); swap and zero go through the same split, so the three calls differ only in the action values.
d(P, Y) = losses.jepa_distance (per-token LayerNorm without affine, mean |.| over tokens and channels).

Per window (keys of `values`):
  identity          d(z, z*)
  error:<m>         d(P_m, z*), m in real, swap, zero          (error:real is future_jepa_distance)
  shift:<m>         d(P_m, P_real), m in swap, zero            (how far the prediction itself moves)
and, with a state-readout probe R (runtime.state_readout, fitted on trajectories disjoint from the evaluated ones) and
the simulator truth y (state_readout.target units: pixels, or field L2), y_m = end state when the window's commanded
actions are replaced by mode m from the same true start state (tools/probe_actions.counterfactual_end):
  motion            ||y_real - y_start||
  floor             ||R(z*) - y_real||                          (probe error on the real target features)
  readout:<m>       ||R(P_m) - y_real||                         (error against what really happened)
  own:<m>           ||R(P_m) - y_m||, m in swap, zero           (error against what that action would have produced)
  cf_true:<m>       ||y_m - y_real||                            (true size of the intervention)
  cf_pred:<m>       ||R(P_m) - R(P_real)||
  cf_error:<m>      ||(R(P_m) - R(P_real)) - (y_m - y_real)||
  cf_inner:<m>      <R(P_m) - R(P_real), y_m - y_real>
A window whose mode-m actions equal the executed ones over the window (identical:<m>) has no intervention; it is left
out of every "moved" statistic below.

Summary (overall and per duration; `summarize`): window means of identity and error:<m>; gain:<m> = 1 - mean error:<m>
/ mean identity; over the moved windows of mode m: delta:<m> = mean(error:<m> - error:real) (delta_act restricted to
one duration and to windows that really differ), its standard error over trajectory means (delta_se:<m>),
relative_delta:<m> = delta:<m> / mean error:real, worse_share:<m> = share of windows with error:<m> > error:real,
relative_shift:<m> = mean shift:<m> / mean identity; readout_mean/readout_rms:<m>, floor_mean/floor_rms; and the
action response in readout space, the definitions of state_readout.counterfactual_summary:
  response_gain:<m>      = sum <dhat, d> / sum ||d||^2          (1 = the true effect, 0 = no response)
  response_explained:<m> = 1 - sum ||dhat - d||^2 / sum ||d||^2
  response_amplitude:<m> = sum ||dhat|| / sum ||d||,  response_cos:<m> = mean cos(dhat, d)
with d = y_m - y_real, dhat = R(P_m) - R(P_real).

Verdict (`verdict`; the thresholds are Claude's working values, 2026-12-03, not preregistered; the numbers above are
the evidence, the verdict is only a flag so that a blind model cannot pass silently):
  with a usable probe (floor_rms <= PROBE_USABLE * cf_true_rms:swap): from response_gain:swap
      < BLIND_GAIN "blind", < WEAK_GAIN "weak", otherwise "responsive"
  without one: from relative_shift:swap (< BLIND_SHIFT "blind", otherwise "undetermined": a prediction that moves is
      not shown to move correctly without a readout)
"""

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import torch

from po_jepa import datasets
from po_jepa.actions import ActionSegments, clip_action_segments, validate_action_segments

DURATIONS = (1., 2., 4., 8.)
MODES = ("real", "swap", "zero")
ALTERNATIVES = ("swap", "zero")
SPLITS = ("validation", "test")
BLIND_GAIN = .1
WEAK_GAIN = .5
BLIND_SHIFT = .05
PROBE_USABLE = .5
READOUT_KEYS = ("motion", "floor", *(f"readout:{m}" for m in MODES),
                *(f"{k}:{m}" for m in ALTERNATIVES for k in ("own", "cf_true", "cf_pred", "cf_error", "cf_inner")))
FEATURE_KEYS = ("identity", *(f"error:{m}" for m in MODES), *(f"shift:{m}" for m in ALTERNATIVES))


# ---------------------------------------------------------------- windows

def window_keys(split, spec=None) -> list:
    """(trajectory, start tick, T) of the evaluated windows, in a fixed order."""
    spec = datasets.active() if spec is None else spec
    if split == "test":
        return [(tid, s, t) for tid in spec.split_range("test") for s in datasets.test_start_ticks(tid, spec) for t in DURATIONS]
    if split == "validation":
        return [(tid, s, t) for tid in datasets.validation_ids(spec) for s in datasets.START_TICKS for t in DURATIONS]
    raise ValueError(f"split must be one of {SPLITS}")


def donor_of(split, trajectory_id, spec=None) -> int:
    """The trajectory whose actions replace the window's in mode swap (same split, same registered starts)."""
    spec = datasets.active() if spec is None else spec
    if split == "test":
        return datasets.donor_id(trajectory_id, spec)
    if split == "validation":
        ids = datasets.validation_ids(spec)
        if trajectory_id not in ids or len(ids) < 2:
            raise ValueError("validation donor needs a selected validation trajectory and at least two of them")
        return ids[(ids.index(trajectory_id)+1) % len(ids)]
    raise ValueError(f"split must be one of {SPLITS}")


def load_window(features, split, key, device):
    """One real frozen-feature window of `split`. test: evaluation.load_test_window (the main evaluation's reader);
    validation: the same identity checks on cache.read_window with expected_split="validation"."""
    from . import cache, data, evaluation
    tid, start, t = key
    if split == "test":
        query = evaluation.EvaluationQuery(tid, start, t, 16, "point")
        window = evaluation.load_test_window(features, query, device)
        evaluation._recipient(window, query)
        return window
    if split != "validation":
        raise ValueError(f"split must be one of {SPLITS}")
    data.WindowQuery(tid, start, t)
    if tid not in datasets.active().split_range("validation"):
        raise ValueError("cross-split query refused before cache reads")
    approved = data.approved_cache_metadata(features, splits=("validation",))
    window = cache.read_window(Path(features)/f"{tid:04d}", start_tick=start, duration_cycles=t,
                               expected_split="validation", device=str(device))
    x, y, p = window.inputs, window.target, window.provenance
    data._window_boundary(window, window)
    if (x.trajectory_id != tid or x.split != "validation"
            or p["actual_manifest_sha256"] != approved["manifest_sha256_by_id"][tid]
            or p["generation"]["evidence_role"] != "real_frozen_encoder" or p["observation_variant"] != "canonical"
            or float(x.duration[0]) != t or float(x.observed_time_seconds[0]) != start*.25
            or float(y.target_time_seconds[0]) != (start+t)*.25
            or x.controls.source_ids != (f"trajectory-{tid:04d}",)
            or not torch.equal(x.controls.source_origin_seconds, x.observed_time_seconds)):
        raise ValueError("validation identity/source/origin/endpoint mismatch")
    validate_action_segments(x.controls, query_duration=x.duration)
    return window


# ---------------------------------------------------------------- actions

def tick_actions(controls: ActionSegments) -> np.ndarray:
    """Physical actions of a one-window path, one row per control cycle: [T, m] float64. The path must be piecewise
    constant with switches on whole cycles (base scenes; refuses anything else)."""
    if not isinstance(controls, ActionSegments) or controls.duration.shape != (1,):
        raise ValueError("tick_actions takes one window's ActionSegments")
    total = float(controls.duration[0])
    if total != int(total) or total < 1:
        raise ValueError("window duration must be a positive whole number of control cycles")
    clipped = clip_action_segments(controls, start=torch.zeros(1, dtype=torch.float64), end=controls.duration)
    n = int(clipped.n_segments[0])
    ends = clipped.ends[0, :n]
    if any(float(e) != int(float(e)) for e in ends):
        raise ValueError("actions switch inside a control cycle; this check needs whole-cycle switches")
    spec = controls.control_spec
    values = clipped.u_values[0, :n].detach().double().cpu().numpy()*np.array(spec.scale)+np.array(spec.offset)
    index = torch.searchsorted(ends, torch.arange(int(total), dtype=torch.float64)+.5).numpy()
    return values[index]


def direct_controls(controls: ActionSegments, duration):
    """The controls evaluation.point_metrics passes for future_jepa_distance (split at T/2, concatenated again)."""
    from . import comparison
    tau = duration*.5
    pair = comparison.split_action_segments(controls, tau=tau, sigma=tau)
    return comparison.concatenate_action_segments(pair.first, pair.second)


def zero_controls(controls: ActionSegments) -> ActionSegments:
    """Same path (segments, times, device), every value = physical zero: u_model = (0 - offset) / scale."""
    spec = controls.control_spec
    if any(not lo <= 0. <= hi for lo, hi in zip(spec.lower_bounds, spec.upper_bounds)):
        raise ValueError("physical zero action is outside the control bounds")
    zero = controls.u_values.new_tensor([-off/scale for off, scale in zip(spec.offset, spec.scale)])
    values = zero.expand_as(controls.u_values).clone()
    return replace(controls, u_values=values, source_ids=tuple("zero-action" for _ in controls.source_ids))


def mode_controls(window, donor) -> dict:
    """{mode: ActionSegments} for one window; donor is the swap window (same start and duration, another trajectory)."""
    from po_jepa import metrics
    x = window.inputs
    if (donor.inputs.trajectory_id == x.trajectory_id or donor.inputs.split != x.split
            or not torch.equal(donor.inputs.duration, x.duration)
            or not torch.equal(donor.inputs.observed_time_seconds, x.observed_time_seconds)
            or not torch.equal(donor.inputs.controls.source_origin_seconds, x.controls.source_origin_seconds)):
        raise ValueError("donor window must be another trajectory of the same split with the same start and duration")
    metrics._action_pair(x.raw_z, x.controls, donor.inputs.controls, x.duration)
    real = direct_controls(x.controls, x.duration)
    return dict(real=real, swap=direct_controls(donor.inputs.controls, x.duration), zero=zero_controls(real))


# ---------------------------------------------------------------- one window

def _distance(a, b, config) -> float:
    from . import comparison
    return float(comparison.jepa_distance(a, b, config=config).per_sample[0])


def feature_values(predictions: dict, start, target, config) -> dict:
    """FEATURE_KEYS from the three predictions [1, N, E] of one window."""
    values = dict(identity=_distance(start, target, config))
    for m in MODES:
        values[f"error:{m}"] = _distance(predictions[m], target, config)
    for m in ALTERNATIVES:
        values[f"shift:{m}"] = _distance(predictions[m], predictions["real"], config)
    return values


def readout_values(read: dict, floor_read, y_start, truth: dict) -> dict:
    """READOUT_KEYS. read[m] = R(P_m) (or the predictor's own state), floor_read = R(z*), truth[m] = y_m; all [o] float64."""
    y = {m: np.asarray(truth[m], dtype=np.float64) for m in MODES}
    r = {m: np.asarray(read[m], dtype=np.float64) for m in MODES}
    y0, f = np.asarray(y_start, dtype=np.float64), np.asarray(floor_read, dtype=np.float64)
    if any(v.ndim != 1 or v.shape != y["real"].shape for v in (*y.values(), *r.values(), y0, f)):
        raise ValueError("readouts and truths must be vectors of one shape")
    values = dict(motion=float(np.linalg.norm(y["real"]-y0)), floor=float(np.linalg.norm(f-y["real"])))
    for m in MODES:
        values[f"readout:{m}"] = float(np.linalg.norm(r[m]-y["real"]))
    for m in ALTERNATIVES:
        true, pred = y[m]-y["real"], r[m]-r["real"]
        values.update({f"own:{m}": float(np.linalg.norm(r[m]-y[m])), f"cf_true:{m}": float(np.linalg.norm(true)),
                       f"cf_pred:{m}": float(np.linalg.norm(pred)), f"cf_error:{m}": float(np.linalg.norm(pred-true)),
                       f"cf_inner:{m}": float(pred@true)})
    return values


@torch.no_grad()
def model_window(model, config, window, controls: dict, probe=None, y_start=None, truth=None) -> dict:
    """All values of one window for a trained predictor (eval mode is the caller's job). probe, y_start, truth go together."""
    given = (probe is not None, y_start is not None, truth is not None)
    if any(given) and not all(given):
        raise ValueError("probe, y_start and truth go together")
    x = window.inputs
    predictions = {m: model(x.raw_z, controls[m], x.duration, x.grid) for m in MODES}
    values = feature_values(predictions, x.raw_z, window.target.raw_z, config)
    if probe is not None:
        r = probe(torch.cat([*(predictions[m] for m in MODES), window.target.raw_z]))
        values.update(readout_values(dict(zip(MODES, r[:3])), r[3], y_start, truth))
    return finite(values)


def finite(values: dict) -> dict:
    bad = [k for k, v in values.items() if type(v) is not float or not math.isfinite(v)]
    if bad:
        raise ValueError(f"nonfinite values: {bad[:5]}")
    return values


# ---------------------------------------------------------------- summary

def _mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def _rms(xs):
    return float(np.sqrt(np.mean(np.square(xs)))) if len(xs) else None


def summarize(rows) -> dict:
    """rows: dict(trajectory_id, values, identical={mode: bool}) of one group of windows (see the module docstring)."""
    if not rows:
        return {}
    v = [r["values"] for r in rows]
    readout = "readout:real" in v[0]
    out = dict(windows=len(rows), trajectories=len({r["trajectory_id"] for r in rows}), identity=_mean([x["identity"] for x in v]))
    for m in MODES:
        out[f"error:{m}"] = _mean([x[f"error:{m}"] for x in v])
        out[f"gain:{m}"] = None if not out["identity"] > 0 else 1.-out[f"error:{m}"]/out["identity"]
    if readout:
        out.update(motion_mean=_mean([x["motion"] for x in v]), floor_mean=_mean([x["floor"] for x in v]),
                   floor_rms=_rms([x["floor"] for x in v]))
        for m in MODES:
            out[f"readout_mean:{m}"] = _mean([x[f"readout:{m}"] for x in v])
            out[f"readout_rms:{m}"] = _rms([x[f"readout:{m}"] for x in v])
    for m in ALTERNATIVES:
        moved = [r for r in rows if not r["identical"][m]]
        mv = [r["values"] for r in moved]
        out[f"moved:{m}"] = len(moved)
        diff = [x[f"error:{m}"]-x["error:real"] for x in mv]
        by_trajectory = {}
        for r, d in zip(moved, diff):
            by_trajectory.setdefault(r["trajectory_id"], []).append(d)
        means = [float(np.mean(d)) for d in by_trajectory.values()]
        base = _mean([x["error:real"] for x in mv])
        identity = _mean([x["identity"] for x in mv])
        out[f"delta:{m}"] = _mean(diff)
        out[f"delta_se:{m}"] = float(np.std(means, ddof=1)/math.sqrt(len(means))) if len(means) > 1 else None
        out[f"relative_delta:{m}"] = None if not mv or not base > 0 else out[f"delta:{m}"]/base
        out[f"worse_share:{m}"] = _mean([float(d > 0) for d in diff])
        out[f"relative_shift:{m}"] = None if not mv or not identity > 0 else _mean([x[f"shift:{m}"] for x in mv])/identity
        if readout:
            total = sum(x[f"cf_true:{m}"]**2 for x in mv)
            amplitude = sum(x[f"cf_true:{m}"] for x in mv)
            cos = [x[f"cf_inner:{m}"]/(x[f"cf_pred:{m}"]*x[f"cf_true:{m}"]) for x in mv
                   if x[f"cf_pred:{m}"] > 0 and x[f"cf_true:{m}"] > 0]
            out.update({f"cf_true_mean:{m}": _mean([x[f"cf_true:{m}"] for x in mv]),
                        f"cf_true_rms:{m}": _rms([x[f"cf_true:{m}"] for x in mv]),
                        f"own_mean:{m}": _mean([x[f"own:{m}"] for x in mv]),
                        f"own_rms:{m}": _rms([x[f"own:{m}"] for x in mv]),
                        f"response_gain:{m}": None if not total > 0 else sum(x[f"cf_inner:{m}"] for x in mv)/total,
                        f"response_explained:{m}": None if not total > 0 else 1.-sum(x[f"cf_error:{m}"]**2 for x in mv)/total,
                        f"response_amplitude:{m}": None if not amplitude > 0 else sum(x[f"cf_pred:{m}"] for x in mv)/amplitude,
                        f"response_cos:{m}": _mean(cos), f"response_cos_windows:{m}": len(cos)})
    return out


def verdict(summary: dict) -> dict:
    """Flag from one summary (see the module docstring); never raises on missing numbers."""
    if not summary or not summary.get("moved:swap"):
        return dict(action_use="undetermined", basis=None, reason="no window whose swapped actions differ")
    gain, floor, effect = summary.get("response_gain:swap"), summary.get("floor_rms"), summary.get("cf_true_rms:swap")
    if gain is not None and floor is not None and effect and floor <= PROBE_USABLE*effect:
        label = "blind" if gain < BLIND_GAIN else "weak" if gain < WEAK_GAIN else "responsive"
        return dict(action_use=label, basis="response_gain:swap", value=gain, thresholds=dict(blind=BLIND_GAIN, weak=WEAK_GAIN),
                    reason=f"readout response gain {gain:.3g}; swapping the actions moves the true end state by "
                           f"{effect:.3g} (rms), probe floor {floor:.3g}")
    shift = summary.get("relative_shift:swap")
    why = ("no readout probe" if gain is None else
           f"probe floor {floor:.3g} is above {PROBE_USABLE:g} x the true action effect {effect:.3g}")
    if shift is None:
        return dict(action_use="undetermined", basis=None, reason=why)
    label = "blind" if shift < BLIND_SHIFT else "undetermined"
    return dict(action_use=label, basis="relative_shift:swap", value=shift, thresholds=dict(blind=BLIND_SHIFT),
                reason=f"{why}; the prediction moves by {shift:.3g} of the identity distance when the actions are swapped")


def report_groups(rows) -> dict:
    """overall and by_duration summaries with their verdicts."""
    overall = summarize(rows)
    by_duration = {f"{t:g}": summarize([r for r in rows if r["duration_cycles"] == t]) for t in DURATIONS}
    return dict(overall=overall, by_duration=by_duration, verdict=verdict(overall),
                verdict_by_duration={t: verdict(s) for t, s in by_duration.items()})

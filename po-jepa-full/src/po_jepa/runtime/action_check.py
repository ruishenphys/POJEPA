"""ACT: action-sensitivity check (evaluation only). Shared by tools/action_check.py and tools/state_baseline.py.

Why: the main evaluation has had `delta_act` since v7, and it has been about 1e-6 .. 1e-3 for the Transformer and PO-JEPA
all along, but it never raised an alarm: it is one unnormalised number (mean over every grid and duration of
d(Phi(z; u_donor), z*) - d(Phi(z; u), z*)), the tables carry no reference for how large it should be, and no acceptance
rule reads it. This module reports the same intervention per duration, adds a zero-action intervention, a physical
readout of each prediction, the true size of the intervention from the simulator, and a descriptive screen.

Windows (grid 16, direct prediction, T in DURATIONS control cycles):
  test        every test trajectory x registered start (datasets.test_start_ticks) x T: the "point" queries of the
              main evaluation with T in {1, 2, 4, 8}
  validation  datasets.validation_ids() x START_TICKS x T: the 400 windows that select the checkpoint (registered-context
              datasets: x the trajectory's two registered starts, datasets.registered_start_ticks, as data.validation_queries)
Action modes, all for the same start frame z and the same real target z* (the frame the executed actions produced):
  real   the executed (commanded) actions of the window
  swap   the actions of the donor trajectory over the same ticks (test: datasets.donor_id, the donor of delta_act;
         validation: the next trajectory of datasets.validation_ids(), cyclic)
  zero   physical zero action over the whole window
  main   the executed actions exactly as evaluation.point_metrics passes them for future_jepa_distance
  negate (LEVAL) every physical action value u -> -u of real, on real's segments (negate_controls; a value whose negation
         leaves the physical bounds is refused, never clipped; tools/action_check.py truth counts them first)
  canonical (LEVAL, AUDIT1 #1) the executed actions on the window's own segments WITHOUT the T/2 split: what a
         matched_transformer is given in training (canonical_controls); main has one more boundary at T/2 unless the
         window already switches there. gain_delta:canonical = gain:canonical - gain:main is the AUDIT1 #1 number
Only the action VALUES differ between real, swap and zero: both paths are first cut at the union of the window's own
segment boundaries and the donor's (`refine`), so the three have the same segments, times and segment count; a
predictor that reads the segmentation but not the values gives exactly zero differences. (A donor has other segment
boundaries than the window; passing its path as it is would change the segmentation together with the values, and a
Transformer encodes each segment's start and end.) main keeps the window's own segmentation; it is there to be
compared with the stored main evaluation, and shift:main = d(P_real, P_main) is what the re-segmentation alone does to
the prediction. real, swap, zero, negate and main go through the same split at T/2 that evaluation.point_metrics
applies; canonical does not (that is its point).
The sets: MODES / ALTERNATIVES / FEATURE_KEYS / TRUTH_KEYS / READOUT_KEYS are the three modes that
tools/state_baseline.py also computes; CHECK_MODES (+ negate), CHECK_ALTERNATIVES and CHECK_*_KEYS are what
tools/action_check.py run computes. The per-window and summary functions handle whichever modes they are given.
d(P, Y) = losses.jepa_distance (per-token LayerNorm without affine, mean |.| over tokens and channels).

Per window (keys of `values`):
  identity          d(z, z*)
  error:<m>         d(P_m, z*), m in real, swap, zero, negate, main, canonical    (error:main is future_jepa_distance)
  shift:<m>         d(P_m, P_real), m in swap, zero, negate, main, canonical      (how far the prediction itself moves)
from the simulator truth y (state_readout.target units: pixels, or field L2), y_m = end state when the window's commanded
actions are replaced by mode m from the same true start state (tools/probe_actions.counterfactual_end):
  motion            ||y_real - y_start||
  cf_true:<m>       ||y_m - y_real||, m in swap, zero, negate   (true size of the intervention)
and, with a state-readout probe R (runtime.state_readout, fitted on trajectories disjoint from the evaluated ones):
  floor             ||R(z*) - y_real||                          (probe error on the real target features)
  readout:<m>       ||R(P_m) - y_real||, m in real, swap, zero, negate, main, canonical  (error against what really
                    happened; readout:main is the physical error of the very prediction the main evaluation scores,
                    added 2026-12-05 for the main table)
  own:<m>           ||R(P_m) - y_m||, m in swap, zero, negate   (error against what that action would have produced)
  cf_pred:<m>       ||R(P_m) - R(P_real)||
  cf_error:<m>      ||(R(P_m) - R(P_real)) - (y_m - y_real)||
  cf_inner:<m>      <R(P_m) - R(P_real), y_m - y_real>
A window whose mode-m actions equal the executed ones over the window (identical:<m>) has no intervention; it is left
out of every "moved" statistic below.

Summary (overall and per duration; `summarize`): window means of identity and error:<m>; gain:<m> = 1 - mean error:<m>
/ mean identity; relative_shift:<s> = mean shift:<s> / mean identity for s in main, canonical; gain_delta:canonical =
gain:canonical - gain:main with gain_delta_se:canonical = cluster_se((error:main - error:canonical) / mean identity);
over the moved windows of mode m (swap, zero, negate):
delta:<m> = mean(error:<m> - error:real), delta_se:<m> = the cluster-robust standard error of that window mean with
the evaluated trajectory as the cluster (sqrt(G/(G-1) sum_g S_g^2)/n, S_g = sum of the centred differences of
trajectory g; windows of one trajectory are not independent; donors are shared between trajectories, which this does
not model), relative_delta:<m> = delta:<m> / mean error:real, worse_share:<m>, relative_shift:<m> = mean shift:<m> /
mean identity, cf_true_mean/rms:<m>, motion_rms_moved:<m>; with a probe readout_mean/readout_rms:<m>, floor_mean/
floor_rms (all windows), floor_rms_moved:<m>, and the action response in readout space, the definitions of
state_readout.counterfactual_summary:
  response_gain:<m>      = sum <dhat, d> / sum ||d||^2          (projection: 1 = the true size along the true direction)
  response_explained:<m> = 1 - sum ||dhat - d||^2 / sum ||d||^2 (1 only if the whole response is right)
  response_amplitude:<m> = sum ||dhat|| / sum ||d||,  response_cos:<m> = mean cos(dhat, d)
with d = y_m - y_real, dhat = R(P_m) - R(P_real). response_gain alone does not show a correct response (an overshoot
or a large orthogonal error also projects to >= 1); response_explained does.

Screen (`screen`): a descriptive flag, NOT an acceptance rule. The three thresholds are Claude's working values
(2026-12-03): not preregistered, not calibrated on models with a known response; the numbers above are the evidence.
It keeps two questions apart, "does the prediction change" and "is the change right":
  probe usable on the swapped windows (floor_rms_moved:swap <= PROBE_USABLE * cf_true_rms:swap):
      response_explained:swap >= MATCH_EXPLAINED            -> "response_matches"
      else relative_shift:swap < NO_SHIFT                   -> "no_shift"   (response = "differs": the reason gives
                                                               explained, gain and amplitude, because a small shift
                                                               can still be a wrong, e.g. reversed, response)
      else                                                  -> "response_differs" (too weak, too strong, reversed or
                                                               in another direction: see gain, amplitude, cos)
  no usable probe:
      relative_shift:swap < NO_SHIFT                        -> "no_shift"   (true only as a statement about the shift:
                                                               a small true effect also gives a small shift; compare
                                                               cf_true_rms:swap with motion_rms_moved:swap)
      else                                                  -> "shift_unverified" (it moves; not shown to move right)
The flag is the combination; `shift` (small / moved / unknown) and `response` (matches / differs / unverified) are
returned next to it, so that neither answer hides the other. "no_shift" means "below the working threshold", not
"exactly unchanged" and not "does not use the actions".
A probe is fitted on real features; a prediction can lie off that distribution, where R(P) is not validated (floor
only measures the probe on real target features). READOUT_NOTE goes into every report.
The three modes are evaluated on the common segmentation, which has more segments than the window's own (the ones the
model was trained with): segments_mean:common against segments_mean:main, and relative_shift:main, say how much.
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
MAIN = "main"
SPLITS = ("validation", "test")
READOUT_NOTE = ("readout keys are a probe fitted on real features applied to the prediction; a trained model's prediction "
                "can lie off that distribution, where the probe is not validated (floor only measures it on real target "
                "features). The same algorithm on two predictors is not the same reliability: do not rank response_* or "
                "the screen across predictors without that caveat")
NO_SHIFT = .05
MATCH_EXPLAINED = .5
PROBE_USABLE = .5
FEATURE_KEYS = ("identity", *(f"error:{m}" for m in (*MODES, MAIN)), *(f"shift:{m}" for m in (*ALTERNATIVES, MAIN)))
TRUTH_KEYS = ("motion", *(f"cf_true:{m}" for m in ALTERNATIVES))
READOUT_KEYS = ("floor", *(f"readout:{m}" for m in (*MODES, MAIN)),
                *(f"{k}:{m}" for m in ALTERNATIVES for k in ("own", "cf_pred", "cf_error", "cf_inner")))
# LEVAL (2026-12-05): two more modes of tools/action_check.py run. MODES / ALTERNATIVES / *_KEYS above stay the three
# modes that tools/state_baseline.py also computes; the CHECK_* sets are what action_check.py run computes.
NEGATE = "negate"
CANONICAL = "canonical"
CHECK_MODES = (*MODES, NEGATE)
CHECK_ALTERNATIVES = (*ALTERNATIVES, NEGATE)
SEGMENTATIONS = (MAIN, CANONICAL)             # the window's real actions on its own segments: with / without the T/2 split
CHECK_FEATURE_KEYS = ("identity", *(f"error:{m}" for m in (*CHECK_MODES, *SEGMENTATIONS)),
                      *(f"shift:{m}" for m in (*CHECK_ALTERNATIVES, *SEGMENTATIONS)))
CHECK_TRUTH_KEYS = ("motion", *(f"cf_true:{m}" for m in CHECK_ALTERNATIVES))
CHECK_READOUT_KEYS = ("floor", *(f"readout:{m}" for m in (*CHECK_MODES, *SEGMENTATIONS)),
                      *(f"{k}:{m}" for m in CHECK_ALTERNATIVES for k in ("own", "cf_pred", "cf_error", "cf_inner")))
ALL_MODES = (*CHECK_MODES, *SEGMENTATIONS)     # the order in which present modes are processed


# ---------------------------------------------------------------- windows

def window_keys(split, spec=None) -> list:
    """(trajectory, start tick, T) of the evaluated windows, in a fixed order."""
    spec = datasets.active() if spec is None else spec
    if split == "test":
        return [(tid, s, t) for tid in spec.split_range("test") for s in datasets.test_start_ticks(tid, spec) for t in DURATIONS]
    if split == "validation":
        if datasets.registered_context(spec):   # CTX32: registered-context datasets validate at each trajectory's two registered starts
            return [(tid, s, t) for tid in datasets.validation_ids(spec) for s in datasets.registered_start_ticks(tid, spec)
                    for t in DURATIONS]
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
    # CTX32: registered-context datasets (65-step caches) read through context_cache, every other dataset is cache.read_window
    # unchanged; the scene context is attached when the switch is on (as data.load_windows does)
    from . import context_cache, scene_data
    window = context_cache.window(Path(features)/f"{tid:04d}", start_tick=start, duration_cycles=t,
                                  expected_split="validation", device=str(device))
    scene_data.attach_window(Path(features)/f"{tid:04d}", window, start)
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


NEGATE_ROUNDOFF_ULPS = 8         # float32 roundoff allowed on the bounds by negate_controls (Codex LEVAL1 P2)


def negate_roundoff(spec) -> np.ndarray:
    """Per action dimension, the physical roundoff negate_controls tolerates on a bound: NEGATE_ROUNDOFF_ULPS float32
    epsilons times (largest |bound| + |offset|). A command exactly on a bound that went through the float32 encoding
    u = (a - o)/s can come back as -(u*s+o) a few ulps beyond the opposite bound; anything larger is a real excess."""
    eps = float(np.finfo(np.float32).eps)
    return np.array([NEGATE_ROUNDOFF_ULPS*eps*(max(abs(lo), abs(hi))+abs(off))
                     for lo, hi, off in zip(spec.lower_bounds, spec.upper_bounds, spec.offset)], dtype=np.float64)


def negate_controls(controls: ActionSegments) -> ActionSegments:
    """Same path (segments, times, device), every physical value u -> -u: u_model' = (-(u_model*scale+offset) - offset) /
    scale. Refuses (ValueError, with the excess) a negated value outside the physical bounds by more than the float32
    roundoff of negate_roundoff; a value within that roundoff is put on the transformed bound exactly as
    actions.validate_action_segments computes it (so the model call accepts it). Nothing else is clipped."""
    spec = controls.control_spec
    scale, offset = controls.u_values.new_tensor(spec.scale), controls.u_values.new_tensor(spec.offset)
    negated = -(controls.u_values*scale+offset)
    valid = negated[controls.segment_valid.to(negated.device)]
    lo, hi = negated.new_tensor(spec.lower_bounds), negated.new_tensor(spec.upper_bounds)
    if valid.numel():
        excess = torch.maximum(lo-valid, valid-hi).double()           # [k, m], > 0 outside
        allowed = torch.from_numpy(negate_roundoff(spec)).to(excess.device)
        if bool((excess > allowed).any()):
            raise ValueError(f"negated action outside the physical bounds by {float(excess.max()):.6g}")
    values = (negated-offset)/scale
    lower, upper = (lo-offset)/scale, (hi-offset)/scale           # the transformed bounds of validate_action_segments
    values = torch.minimum(torch.maximum(values, lower), upper)    # moves only values within the roundoff above
    return replace(controls, u_values=values, source_ids=tuple("negated-action" for _ in controls.source_ids))


def negate_excess(negated, spec) -> float:
    """How far physical values `negated` [..., m] lie outside spec's bounds (0 when all inside); max over the entries."""
    v = np.asarray(negated, dtype=np.float64).reshape(-1, spec.action_dim)
    if not v.size:
        return 0.
    lo, hi = np.array(spec.lower_bounds, dtype=np.float64), np.array(spec.upper_bounds, dtype=np.float64)
    return float(max(0., np.max(lo-v), np.max(v-hi)))


def canonical_controls(controls: ActionSegments) -> ActionSegments:
    """AUDIT1 #1: the window's own executed path WITHOUT the T/2 split, i.e. exactly what a matched_transformer gets in
    training (comparison.condition_step passes batch.controls; data.collate_windows takes them unchanged from
    cache.training_batch_fields = window.inputs.controls). The main evaluation instead passes direct_controls (cut at T/2
    and concatenated again: one more segment boundary unless the window already switches there). Returned as is: the
    test pins it to the training call (tests/test_leval_ladder_eval.py)."""
    if not isinstance(controls, ActionSegments) or controls.duration.shape != (1,):
        raise ValueError("canonical_controls takes one window's ActionSegments")
    return controls


def boundaries(controls: ActionSegments) -> list:
    """Interior segment boundaries of a one-window path, in cycles from the window start (strictly inside (0, T))."""
    if not isinstance(controls, ActionSegments) or controls.duration.shape != (1,):
        raise ValueError("boundaries takes one window's ActionSegments")
    n, total = int(controls.n_segments[0]), float(controls.duration[0])
    return [float(e) for e in controls.ends[0, :n] if 0. < float(e) < total]


def refine(controls: ActionSegments, cuts) -> ActionSegments:
    """The same path (values, source, origin), cut additionally at every point of `cuts` that lies inside (0, T).
    Built from clip_action_segments pieces joined by concatenate_action_segments, so every piece is one segment."""
    from po_jepa.actions import concatenate_action_segments
    total = float(controls.duration[0])
    points = sorted({0., total, *boundaries(controls), *(float(c) for c in cuts if 0. < float(c) < total)})
    piece = lambda a, b: clip_action_segments(controls, start=torch.tensor([a], dtype=torch.float64),
                                              end=torch.tensor([b], dtype=torch.float64))
    out = piece(points[0], points[1])
    for a, b in zip(points[1:-1], points[2:]):
        out = concatenate_action_segments(out, piece(a, b))
    if int(out.n_segments[0]) != len(points)-1 or float(out.duration[0]) != total:
        raise ValueError("refined path does not have one segment per interval")
    return out


def same_structure(controls: dict) -> None:
    """Raise unless all paths have the same segments: starts, ends, count, validity, duration, origin, spec, device."""
    first = next(iter(controls.values()))
    for c in controls.values():
        if (c.control_spec != first.control_spec or c.u_values.shape != first.u_values.shape
                or c.u_values.device != first.u_values.device or c.u_values.dtype != first.u_values.dtype
                or any(not torch.equal(getattr(c, name), getattr(first, name)) for name in
                       ("starts", "ends", "n_segments", "segment_valid", "duration", "source_origin_seconds"))):
            raise ValueError("action modes differ in more than their values")


def mode_controls(window, donor) -> tuple:
    """(direct, aligned) for one window; donor is the swap window (same start and duration, another trajectory).
    aligned = {real, swap, zero, negate}: the window's and the donor's paths on their common refinement, zero and
    negate (u -> -u of real) on the same segments; direct = the same four after the T/2 split of the main evaluation,
    plus main = the window's own path as the main evaluation passes it and canonical = the window's own path as
    training passes it (no split). direct is what the predictor gets; real, swap, zero and negate differ only in
    u_values."""
    from po_jepa import metrics
    x = window.inputs
    if (donor.inputs.trajectory_id == x.trajectory_id or donor.inputs.split != x.split
            or not torch.equal(donor.inputs.duration, x.duration)
            or not torch.equal(donor.inputs.observed_time_seconds, x.observed_time_seconds)
            or not torch.equal(donor.inputs.controls.source_origin_seconds, x.controls.source_origin_seconds)):
        raise ValueError("donor window must be another trajectory of the same split with the same start and duration")
    metrics._action_pair(x.raw_z, x.controls, donor.inputs.controls, x.duration)
    cuts = [*boundaries(x.controls), *boundaries(donor.inputs.controls)]
    real = refine(x.controls, cuts)
    aligned = dict(real=real, swap=refine(donor.inputs.controls, cuts), zero=zero_controls(real), negate=negate_controls(real))
    same_structure(aligned)
    direct = {m: direct_controls(c, x.duration) for m, c in aligned.items()}
    same_structure(direct)
    direct[MAIN] = direct_controls(x.controls, x.duration)
    direct[CANONICAL] = canonical_controls(x.controls)
    return direct, aligned


# ---------------------------------------------------------------- one window

def _distance(a, b, config) -> float:
    from . import comparison
    return float(comparison.jepa_distance(a, b, config=config).per_sample[0])


def _present(keys, order=ALL_MODES) -> list:
    """The modes of `order` that are keys of `keys`, in that order (state_baseline passes real/swap/zero and main,
    action_check.py run all of ALL_MODES)."""
    return [m for m in order if m in keys]


def feature_values(predictions: dict, start, target, config) -> dict:
    """FEATURE_KEYS (CHECK_FEATURE_KEYS) from the predictions [1, N, E] of one window: error:<m> for every mode given
    (real, swap, zero, negate, main, canonical; "real" is required), shift:<m> = d(P_m, P_real) for every other one."""
    if "real" not in predictions or set(predictions) - set(ALL_MODES):
        raise ValueError(f"predictions must contain real and only modes of {ALL_MODES}")
    values = dict(identity=_distance(start, target, config))
    present = _present(predictions)
    for m in present:
        values[f"error:{m}"] = _distance(predictions[m], target, config)
    for m in present:
        if m != "real":
            values[f"shift:{m}"] = _distance(predictions[m], predictions["real"], config)
    return values


def _vectors(y_start, truth: dict) -> tuple:
    if "real" not in truth or set(truth) - set(CHECK_MODES):
        raise ValueError(f"truths must contain real and only modes of {CHECK_MODES}")
    y = {m: np.asarray(truth[m], dtype=np.float64) for m in _present(truth, CHECK_MODES)}
    y0 = np.asarray(y_start, dtype=np.float64)
    if any(v.ndim != 1 or v.shape != y["real"].shape for v in (*y.values(), y0)):
        raise ValueError("truths must be vectors of one shape")
    return y0, y


def truth_values(y_start, truth: dict) -> dict:
    """TRUTH_KEYS (CHECK_TRUTH_KEYS): what the simulator says, no probe involved. truth[m] = y_m, all [o] float64, for
    real and the alternatives given."""
    y0, y = _vectors(y_start, truth)
    return {"motion": float(np.linalg.norm(y["real"]-y0)),
            **{f"cf_true:{m}": float(np.linalg.norm(y[m]-y["real"])) for m in y if m != "real"}}


def readout_values(read: dict, floor_read, y_start, truth: dict) -> dict:
    """TRUTH_KEYS and READOUT_KEYS (CHECK_*). read[m] = R(P_m), floor_read = R(z*), truth[m] = y_m; all [o] float64.
    readout:<m> = ||R(P_m) - y_real|| for every mode read (it may read more modes than have a truth, e.g. main and canonical);
    own / cf_* for every alternative that has a truth (it must also be read)."""
    y0, y = _vectors(y_start, truth)
    if set(read) - set(ALL_MODES) or any(m not in read for m in y):
        raise ValueError("every mode with a truth must be read, and only modes of ALL_MODES")
    r = {m: np.asarray(read[m], dtype=np.float64) for m in _present(read)}
    f = np.asarray(floor_read, dtype=np.float64)
    if any(v.shape != y["real"].shape for v in (*r.values(), f)):
        raise ValueError("readouts and truths must be vectors of one shape")
    values = dict(truth_values(y_start, truth), floor=float(np.linalg.norm(f-y["real"])))
    for m in r:
        values[f"readout:{m}"] = float(np.linalg.norm(r[m]-y["real"]))
    for m in y:
        if m == "real":
            continue
        true, pred = y[m]-y["real"], r[m]-r["real"]
        values.update({f"own:{m}": float(np.linalg.norm(r[m]-y[m])),
                       f"cf_pred:{m}": float(np.linalg.norm(pred)), f"cf_error:{m}": float(np.linalg.norm(pred-true)),
                       f"cf_inner:{m}": float(pred@true)})
    return values


READ_MODES = (*CHECK_MODES, *SEGMENTATIONS)       # the predictions model_window gives to the probe


@torch.no_grad()
def model_window(model, config, window, controls: dict, y_start, truth, probe=None) -> dict:
    """All values of one window for a trained predictor (eval mode is the caller's job). controls: the `direct` dict
    of mode_controls (every mode it holds is predicted); y_start, truth: the simulator's states of the window
    (truth[m] for the action modes); probe: optional state readout, applied to the predictions of READ_MODES that are
    present and to the real target."""
    x = window.inputs
    if set(controls) - set(ALL_MODES):
        raise ValueError(f"controls must hold only modes of {ALL_MODES}")
    predictions = {m: model(x.raw_z, controls[m], x.duration, x.grid) for m in _present(controls)}
    values = feature_values(predictions, x.raw_z, window.target.raw_z, config)
    if probe is None:
        if truth is not None:          # P2: truth None = feature keys only (v1.4 registered datasets without a simulator truth)
            values.update(truth_values(y_start, truth))
    else:
        read = _present(predictions, READ_MODES)
        r = probe(torch.cat([*(predictions[m] for m in read), window.target.raw_z]))
        values.update(readout_values(dict(zip(read, r[:len(read)])), r[len(read)], y_start, truth))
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


def cluster_se(values, clusters):
    """Cluster-robust standard error of the plain mean of `values`: sqrt(G/(G-1) * sum_g S_g^2) / n with S_g the sum of
    (value - mean) over cluster g. None with fewer than two clusters."""
    values = np.asarray(values, dtype=np.float64)
    groups = {}
    for v, c in zip(values-values.mean() if len(values) else values, clusters):
        groups[c] = groups.get(c, 0.)+float(v)
    g = len(groups)
    if g < 2:
        return None
    return float(math.sqrt(g/(g-1.)*sum(x*x for x in groups.values()))/len(values))


def summarize(rows) -> dict:
    """rows: dict(trajectory_id, values, identical={mode: bool}) of one group of windows (see the module docstring).
    Every mode whose error:<m> the rows carry is summarised (state_baseline: real/swap/zero/main; action_check.py run
    also negate and canonical)."""
    if not rows:
        return {}
    v = [r["values"] for r in rows]
    readout = "readout:real" in v[0]
    present = _present({m for m in ALL_MODES if f"error:{m}" in v[0]})
    alternatives = [m for m in present if m in CHECK_ALTERNATIVES]
    identity_all = _mean([x["identity"] for x in v])
    out = dict(windows=len(rows), trajectories=len({r["trajectory_id"] for r in rows}), identity=identity_all)
    if "segments" in rows[0]:                   # how many action segments the predictor was given
        out.update({f"segments_mean:{k}": _mean([r["segments"][k] for r in rows]) for k in rows[0]["segments"]})
    for m in present:
        out[f"error:{m}"] = _mean([x[f"error:{m}"] for x in v])
        out[f"gain:{m}"] = None if not identity_all > 0 else 1.-out[f"error:{m}"]/identity_all
    for m in SEGMENTATIONS:
        if m in present:
            out[f"relative_shift:{m}"] = None if not identity_all > 0 else _mean([x[f"shift:{m}"] for x in v])/identity_all
    if CANONICAL in present and MAIN in present:
        # AUDIT1 #1: gain(canonical) - gain(main) on the same windows; its standard error treats the identity mean as
        # fixed: cluster_se of (error:main - error:canonical) / identity mean, clustered by trajectory
        diff = [(x[f"error:{MAIN}"]-x[f"error:{CANONICAL}"])/identity_all for x in v] if identity_all > 0 else []
        out[f"gain_delta:{CANONICAL}"] = (None if not identity_all > 0
                                          else out[f"gain:{CANONICAL}"]-out[f"gain:{MAIN}"])
        out[f"gain_delta_se:{CANONICAL}"] = cluster_se(diff, [r["trajectory_id"] for r in rows]) if diff else None
    truth = "motion" in v[0]          # P2: rows without a simulator truth carry feature keys only
    if truth:
        out.update(motion_mean=_mean([x["motion"] for x in v]), motion_rms=_rms([x["motion"] for x in v]))
    if readout:
        out.update(floor_mean=_mean([x["floor"] for x in v]), floor_rms=_rms([x["floor"] for x in v]))
        for m in ALL_MODES:
            if f"readout:{m}" in v[0]:
                out[f"readout_mean:{m}"] = _mean([x[f"readout:{m}"] for x in v])
                out[f"readout_rms:{m}"] = _rms([x[f"readout:{m}"] for x in v])
    for m in alternatives:
        moved = [r for r in rows if not r["identical"][m]]
        mv = [r["values"] for r in moved]
        out[f"moved:{m}"] = len(moved)
        diff = [x[f"error:{m}"]-x["error:real"] for x in mv]
        base = _mean([x["error:real"] for x in mv])
        identity = _mean([x["identity"] for x in mv])
        out[f"delta:{m}"] = _mean(diff)
        out[f"delta_se:{m}"] = cluster_se(diff, [r["trajectory_id"] for r in moved]) if mv else None
        out[f"relative_delta:{m}"] = None if not mv or not base > 0 else out[f"delta:{m}"]/base
        out[f"worse_share:{m}"] = _mean([float(d > 0) for d in diff])
        out[f"relative_shift:{m}"] = None if not mv or not identity > 0 else _mean([x[f"shift:{m}"] for x in mv])/identity
        if truth:
            out.update({f"cf_true_mean:{m}": _mean([x[f"cf_true:{m}"] for x in mv]),
                        f"cf_true_rms:{m}": _rms([x[f"cf_true:{m}"] for x in mv]),
                        f"motion_rms_moved:{m}": _rms([x["motion"] for x in mv])})
        if readout:
            total = sum(x[f"cf_true:{m}"]**2 for x in mv)
            amplitude = sum(x[f"cf_true:{m}"] for x in mv)
            cos = [x[f"cf_inner:{m}"]/(x[f"cf_pred:{m}"]*x[f"cf_true:{m}"]) for x in mv
                   if x[f"cf_pred:{m}"] > 0 and x[f"cf_true:{m}"] > 0]
            out.update({f"floor_rms_moved:{m}": _rms([x["floor"] for x in mv]),
                        f"own_mean:{m}": _mean([x[f"own:{m}"] for x in mv]),
                        f"own_rms:{m}": _rms([x[f"own:{m}"] for x in mv]),
                        f"response_gain:{m}": None if not total > 0 else sum(x[f"cf_inner:{m}"] for x in mv)/total,
                        f"response_explained:{m}": None if not total > 0 else 1.-sum(x[f"cf_error:{m}"]**2 for x in mv)/total,
                        f"response_amplitude:{m}": None if not amplitude > 0 else sum(x[f"cf_pred:{m}"] for x in mv)/amplitude,
                        f"response_cos:{m}": _mean(cos), f"response_cos_windows:{m}": len(cos)})
    return out


def number(value, digits: int = 3) -> str:
    """A summary value for a console line or a reason text: '-' when it is undefined (None), never an exception."""
    return "-" if value is None else f"{value:.{digits}g}"


def screen(summary: dict) -> dict:
    """Descriptive flag from one summary (see the module docstring); not an acceptance rule; never raises on missing
    numbers. Next to the combined flag the two questions are answered separately: shift = small / moved / unknown (does
    the prediction change) and response = matches / differs / unverified (is the change right, by the readout)."""
    thresholds = dict(no_shift=NO_SHIFT, match_explained=MATCH_EXPLAINED, probe_usable=PROBE_USABLE)
    if not summary or not summary.get("moved:swap"):
        return dict(flag="undetermined", shift="unknown", response="unverified", probe_usable=False, thresholds=thresholds,
                    reason="no window whose swapped actions differ")
    shift, effect, motion = (summary.get(k) for k in ("relative_shift:swap", "cf_true_rms:swap", "motion_rms_moved:swap"))
    explained, floor = summary.get("response_explained:swap"), summary.get("floor_rms_moved:swap")
    usable = bool(explained is not None and floor is not None and effect and floor <= PROBE_USABLE*effect)
    size = (f"swapping the actions moves the true end state by {number(effect)} (rms; the window's motion is {number(motion)})"
            if effect is not None and motion is not None else "the true size of the intervention is unknown")
    moved = "unknown" if shift is None else number(shift)
    shift_state = "unknown" if shift is None else "small" if shift < NO_SHIFT else "moved"
    response_state = "unverified" if not usable else "matches" if explained >= MATCH_EXPLAINED else "differs"
    readout = "" if not usable else (f"its readout response explains {number(explained)} of the true one (gain "
                                     f"{number(summary.get('response_gain:swap'))}, amplitude ratio "
                                     f"{number(summary.get('response_amplitude:swap'))}; probe floor {number(floor)})")
    if usable and explained >= MATCH_EXPLAINED:
        flag = "response_matches"
        why = f"readout response explains {number(explained)} of the true response (probe floor {number(floor)}); {size}"
    elif shift is None:
        flag, why = "undetermined", f"no prediction shift available; {size}"
    elif shift < NO_SHIFT:
        # a small shift in feature space can still be a wrong (e.g. reversed) response in the readout: say both
        flag = "no_shift"
        why = (f"the prediction moves by {moved} of the identity distance when the actions are swapped"
               + (f", and {readout}" if usable else "; the response is not checked by a usable probe") + f"; {size}")
    elif usable:
        flag = "response_differs"
        why = f"the prediction moves ({moved} of the identity distance) but {readout}; {size}"
    else:
        flag = "shift_unverified"
        probe = ("no readout probe" if explained is None or floor is None else
                 f"probe floor {number(floor)} on the swapped windows is above {PROBE_USABLE:g} x the true effect")
        why = f"the prediction moves ({moved} of the identity distance); {probe}, so the response is not checked; {size}"
    return dict(flag=flag, shift=shift_state, response=response_state, probe_usable=usable, thresholds=thresholds, reason=why,
                note="descriptive screen with working thresholds (Claude, 2026-12-03); not preregistered, not an acceptance rule")


def report_groups(rows) -> dict:
    """overall and by_duration summaries with their screens."""
    overall = summarize(rows)
    by_duration = {f"{t:g}": summarize([r for r in rows if r["duration_cycles"] == t]) for t in DURATIONS}
    return dict(overall=overall, by_duration=by_duration, screen=screen(overall),
                screen_by_duration={t: screen(s) for t, s in by_duration.items()})

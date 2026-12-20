"""Segmented-vs-direct prediction check (evaluation only, 2026-11-30).

Question: does PO-JEPA predict a far time T more accurately in segments than in one direct call, and how much
of the gap between segmented and direct prediction comes from the restart itself?

On the long-horizon test set (`<scene>~horizon=H`, start tick 0, same cache as tools/long_rollout.py) every test
trajectory gets, for each T in --times and each block length b in --blocks with T a multiple of b and T/b >= 2:

| key | prediction compared with the true feature z*_T |
|---|---|
| direct:T | Phi_T(z), one full call (d4.direct_prediction, identical to evaluation.point_metrics) |
| raw:b=b:T | T/b full calls of Phi_b, each restarted from the previous raw 1408-d prediction (d4.rollout; b=1 is the v7.1 unit rollout) |
| carry:b=b:T | PO-JEPA only. T/b segments; each segment starts from the previous segment's latent token field Y (the state is passed on, it does not go through P_out -> features -> P_in), while the graph spectrum is rebuilt from the current raw prediction and the context (g, A, B, F conditioning) is re-anchored on Y. Readout per segment: Z_{i+1} = Z_i + P_out(Y_end) - P_out(Y_start) (residual readout) |
| carryz:b=b:T | PO-JEPA only. Same as carry, but the context is built from P_in(current raw prediction) as in a raw restart; only the state is carried. (The trained context networks only ever saw P_in(Z_hat), so this separates "state read back wrong" from "context re-anchored on an input it never saw".) |
| frozen:b=b:T | PO-JEPA only. T/b segments of POJEPA.integrate_internal_continuation on the start query: state and context both passed on. Must equal direct:T up to float rounding (sanity check, reported as frozen_gap) |

Section 5 quantities (the metric of the consistency loss, on the 1408-d features: ||x - y|| = ||x - y||_F / (sqrt(N E) s),
s^2 = losses.input_scale of the trajectory's start feature Z_0, one s for the whole trajectory):

| key | value |
|---|---|
| theory:direct:T, theory:<mode>:b=b:T | error against z*_T in that norm, mode in raw (every model), carry, carryz (PO-JEPA) |
| gap:<mode>:b=b:T | ||segmented prediction - direct:T||, so theory:direct <= gap + theory:<mode> holds per trajectory |
| eta:b=b:i=i | one-segment error from the true state: ||Phi_b(z*(t_{i-1})) - z*(t_i)||, t_i = i b, for every segment of a chain |
| restart_state:b=b | PO-JEPA only, latent space: ||X_1 - Y_tau|| / ||Y_tau - Y_0|| after the first Phi_b (X_1 = P_in of the decoded prediction, Y_0/Y_tau the synthesized start/end fields); how far a raw restart misreads the state, relative to how far the state moved |

The report keeps every trajectory's values (rows), their means, and their median and 90th percentile (quantiles).

Reading (all of these are signed differences of errors against the truth, not separately identified loss terms):
- every model: raw - direct is the whole effect of restarting from the decoded prediction.
- models that keep the whole token field (complement="shared", or K equal to the token count): carry and carryz start
  each segment exactly from Y (Psi'C' + R' = Y). Then raw - carryz is the total effect of the intervention "carry the
  state instead of reading it back through P_in after P_out", carryz - direct that of rebuilding the graph and context
  at each segment, and carry - carryz that of building the context from Y instead of P_in(Z_hat). These are
  intervention effects, not additive cost terms: after the first restart the chains also run on different contexts.
  A local attribution needs one segment with a fixed context and only the starting state swapped.
- no sign is implied: the triangle inequality only bounds |error(carry) - error(direct)| by their gap, so carry can be
  better or worse than direct, and composition beyond the training horizon (T = 12, 16, 24, ...) is judged as measured.
- truncated models (K < token count, complement="none"): carry and carryz restart from Psi'Psi'^T Y, the projection
  on the new spectrum, so they also lose the part of Y outside the new K modes. There carry/carryz - direct mixes that
  re-projection with the graph/context rebuild, and raw - carry/carryz only compares two lossy restart strategies.
Baselines (Transformer, AC, identity) get direct and raw only. For AC-style predictors "direct" is already their
own tick-by-tick autoregressive rollout with growing context.

Evaluation only: no training, no change to src/. The carry path calls POJEPA.prepare_query with project_in
temporarily replaced by the carried Y, so it uses exactly the current graph/context code.

Usage (GPU; --job is a run.py run output folder; condition, dataset and seed are read from it):
  python tools/segment_restart_check.py --job ../../results-small-validation/c3/dyadic-zero-Kfull/double_well/seed1703/po_jepa_full \\
      --features ../../features-small-validation/double_well~horizon=128-2000 --base-features ../../features-v7/double_well-2000 \\
      --cross-version --output ../../results-small-validation/segment-check/double_well/Kfull_full.json --device cuda:0
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TIMES = (8., 12., 16., 24., 32., 48., 64.)
DEFAULT_BLOCKS = (8., 4., 2., 1.)


def _floats(text):
    values = tuple(float(v) for v in text.split(","))
    if not values or any(not math.isfinite(v) or v <= 0 or v != int(v) for v in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("comma-separated distinct positive integer cycle counts")
    return values


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", type=Path, required=True, help="run.py run output folder trained on the base scene")
    p.add_argument("--features", type=Path, required=True, help="long-horizon test cache (encode_v7.py --variant horizon=H --splits test)")
    p.add_argument("--horizon", type=int, default=128, choices=(64, 128))
    p.add_argument("--times", type=_floats, default=DEFAULT_TIMES, help="target times in control cycles (default 8,12,16,24,32,48,64)")
    p.add_argument("--blocks", type=_floats, default=DEFAULT_BLOCKS, help="segment lengths in control cycles (default 8,4,2,1)")
    p.add_argument("--limit", type=int, default=None, help="only the first N test trajectories (quick look; default all)")
    p.add_argument("--output", type=Path, required=True, help="result JSON (must not exist)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ac-checkpoint", type=Path, help="needed when the condition is vjepa2_ac")
    p.add_argument("--cross-version", action="store_true",
                   help="the job was trained on another code version: read the selected checkpoint with addon.v7load (as state_readout.py)")
    p.add_argument("--base-features", type=Path, help="with --cross-version: the training dataset's main cache (v7load checks the data source)")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if a.base_features is not None and not a.cross_version:
        p.error("--base-features only goes with --cross-version")
    if a.cross_version and a.base_features is None:
        p.error("--cross-version needs --base-features")
    if max(a.times) > a.horizon:
        p.error("--times must not exceed --horizon")
    if any(max(a.times) % b for b in a.blocks):
        p.error("every block must divide the largest time")
    return a


# ---------------------------------------------------------------- prediction paths (importable for tests)

def plan(times, blocks):
    """{block: number of segments to run} and the list of (block, T) pairs that are reported (T multiple of b, T/b >= 2).
    Every chain runs over the whole max(times), so the action pieces add up to the full window (d4.pieces needs that);
    each block must therefore divide max(times)."""
    end = max(times)
    if any(end % b for b in blocks):
        raise ValueError("every block must divide the largest time")
    pairs = [(b, t) for b in blocks for t in times if t % b == 0 and t/b >= 2]
    runs = {b: int(end/b) for b in sorted({b for b, _ in pairs}, reverse=True)}
    return runs, pairs


def _cycles(value):
    import torch
    return torch.tensor([float(value)], dtype=torch.float64)


def _readout(model, z, y_start, y_end, query, duration, response=None):
    """POJEPA._predict_raw_with_trace's readout for a segment that starts at features z with latent field y_start.
    Residual readout goes through POJEPA.read_out (with the painter of the bounded-expansion structure, 2026-12-04, the
    readout also needs the segment's query and its duration counted from the segment start).
    B1 (action response channel, 2026-12-06): response is the segment's response field S_tau (synthesized like Y; it starts
    at 0 with every new query, as in a raw call); None when the channel is off."""
    if model.readout == "residual":
        return model.read_out(z, y_start, y_end, query, duration, **({} if response is None else dict(response=response)))
    return model.project_out(y_end)


def _response_on(model):
    """B1: True when the model's action response channel is on (models built before B1 have no such attribute)."""
    return getattr(model, "action_response", "off") != "off"


def _fresh_segment(model, query, piece, block):
    """One Phi_b call from the query's own start (raw restart / carried context): the call made before B1 when the channel
    is off; with the channel on the response state also starts at 0, as in a raw call. The on path goes through
    POJEPA.integrate_internal_continuation, which also passes response_propagation (False for the noprop control arm):
    calling dynamics.integrate_segments with a response directly would silently propagate the noprop arm."""
    if _response_on(model):
        return model.integrate_internal_continuation(query, query.initial_coefficients, piece, _cycles(block),
                                                     response=model.initial_response(query))
    return model.dynamics.integrate_segments(query.initial_coefficients, piece, query.dynamics, duration=_cycles(block),
                                             config=model.integrator)


def _response_field(model, result, query):
    """B1: the synthesized response field of an integration result (None when the action response channel is off)."""
    return model.synthesize(result.response, query) if _response_on(model) else None


@contextmanager
def _carried_projection(model, y):
    """Make model.prepare_query use y as X = P_in(Z) for one call (instance attribute, removed afterwards)."""
    if "project_in" in vars(model):
        raise RuntimeError("model already has an instance-level project_in")
    model.project_in = lambda raw_z: y
    try:
        yield
    finally:
        del model.project_in
    if "project_in" in vars(model):
        raise RuntimeError("project_in override was not removed")


def raw_chain(model, raw, controls, block, n, grid):
    """d4.rollout prefix by prefix: outputs after 1..n segments of length block, each restarted from the raw prediction."""
    from po_jepa.runtime.addon import d4
    outs, x = [], raw
    for piece in d4.pieces(controls, (block,)*n):
        x = model(x, piece, _cycles(block), grid)
        outs.append(x)
    return outs


def _decoded_context_query(model, z, y, grid):
    """Query whose context (g, A, B, token X of F) is built from P_in(z) as in a raw restart, but whose initial state is
    the carried Y projected on the spectrum of z (plus the complement R = Y - Psi Psi^T Y when the model keeps it)."""
    import torch
    from po_jepa.model import QueryContext
    from po_jepa.spectral import modal_analysis, modal_synthesis
    query = model.prepare_query(z, grid)
    basis = query.spectrum.basis
    initial = modal_analysis(y, basis, model.dynamic_dim)
    if query.initial_coefficients.shape[1] != initial.shape[1]:          # complement kept: [C; R]
        initial = torch.cat((initial, y-modal_synthesis(initial, basis, model.dynamic_dim)), dim=1)
    if initial.shape != query.initial_coefficients.shape:
        raise RuntimeError("carried state does not match the query's state layout")
    return QueryContext(query.projected, query.grid, query.spectrum, initial, query.dynamics, query.projection,
                        query.readout_basis)


def carry_chain(model, raw, controls, block, n, grid, *, context="state"):
    """State-carrying restart: the next segment starts from the latent field Y of the previous one (not from P_in of
    the decoded features); spectrum from the current raw prediction.
    context="state": the context is re-anchored on Y (key carry). context="decoded": the context is built from
    P_in(current raw prediction), as in a raw restart, so only the state is carried (key carryz)."""
    from po_jepa.runtime.addon import d4
    if context not in ("state", "decoded"):
        raise ValueError("context must be 'state' or 'decoded'")
    outs, z, y = [], raw, None
    for piece in d4.pieces(controls, (block,)*n):
        if y is None:
            query = model.prepare_query(z, grid)
        elif context == "decoded":
            query = _decoded_context_query(model, z, y, grid)
        else:
            with _carried_projection(model, y):
                query = model.prepare_query(z, grid)
        result = _fresh_segment(model, query, piece, block)     # B1：每段都是新查询，响应态从 0 开始
        y_start = model.synthesize(query.initial_coefficients, query)
        y = model.synthesize(result.final, query)
        z = _readout(model, z, y_start, y, query, _cycles(block), _response_field(model, result, query))
        outs.append(z)
    return outs


def restart_state_ratio(model, raw, controls, block, grid):
    """Raw restart after the first segment, in latent space: ||X_1 - Y_tau|| / ||Y_tau - Y_0||.

    Y_0, Y_tau: synthesized start and end fields of the first Phi_b call; X_1 = P_in(Z_1) is what a raw restart reads
    back from the decoded prediction Z_1. 0 when P_in inverts the readout on this field; float64 norms.
    The denominator is floored at 1e-30: when the state does not move (Y_tau = Y_0) the ratio is undefined and the
    value is 0 (X_1 = Y_tau as well) or about 1e30 times the numerator; read such a value as "state did not move"."""
    import torch
    from po_jepa.runtime.addon import d4
    piece = d4.pieces(controls, (block,))[0]
    with torch.no_grad():
        query = model.prepare_query(raw, grid)
        result = _fresh_segment(model, query, piece, block)
        y0 = model.synthesize(query.initial_coefficients, query)
        y = model.synthesize(result.final, query)
        x1 = model.project_in(_readout(model, raw, y0, y, query, _cycles(block), _response_field(model, result, query)))
    return float((x1-y).double().norm())/max(float((y-y0).double().norm()), 1e-30)


def frozen_chain(model, raw, controls, block, n, grid):
    """State and context both passed on (integrate_internal_continuation on the start query): equals direct prediction."""
    from po_jepa.runtime.addon import d4
    query = model.prepare_query(raw, grid)
    y0 = model.synthesize(query.initial_coefficients, query)
    # B1：响应态和状态一起接着积分（从 query 起点的 0 开始），读出用到这一段末尾为止的累计 S_tau；关时调用和以前相同
    outs, c, response = [], query.initial_coefficients, model.initial_response(query) if _response_on(model) else None
    for i, piece in enumerate(d4.pieces(controls, (block,)*n)):
        result = model.integrate_internal_continuation(query, c, piece, _cycles(block),
                                                       **({} if response is None else dict(response=response)))
        c, response = result.final, result.response
        outs.append(_readout(model, raw, y0, model.synthesize(c, query), query, _cycles(block*(i+1)),
                             _response_field(model, result, query)))
    return outs


def is_pojepa(model):
    from po_jepa.model import POJEPA
    return isinstance(model, POJEPA)


def value_names(times, blocks, pojepa):
    runs, pairs = plan(times, blocks)
    names = [f"direct:T={t:g}" for t in times]
    for b, t in pairs:
        names.append(f"raw:b={b:g}:T={t:g}")
        if pojepa:
            names += [f"carry:b={b:g}:T={t:g}", f"carryz:b={b:g}:T={t:g}", f"frozen:b={b:g}:T={t:g}",
                      f"frozen_gap:b={b:g}:T={t:g}"]
    names += [f"theory:direct:T={t:g}" for t in times]
    for b, t in pairs:
        for mode in chain_modes(pojepa):
            names += [f"theory:{mode}:b={b:g}:T={t:g}", f"gap:{mode}:b={b:g}:T={t:g}"]
    for b, n in runs.items():
        names += [f"eta:b={b:g}:i={i}" for i in range(1, n+1)]
    if pojepa:
        names += [f"restart_state:b={b:g}" for b in runs]
    return tuple(names)


def chain_modes(pojepa):
    """Segmented chains that get a theory-norm error and a gap to direct."""
    return ("raw", "carry", "carryz") if pojepa else ("raw",)


def segment_starts(times, blocks):
    """{(b, i): start tick of segment i (1-based)} for every block that has a segmented chain."""
    runs, _ = plan(times, blocks)
    return {(b, i): int((i-1)*b) for b, n in runs.items() for i in range(1, n+1)}


def theory_distance(prediction, reference, scale):
    """Section 5 norm, the metric of the consistency loss: ||x - y||_F / (sqrt(N E) s), float64.

    scale = s^2 = losses.input_scale of the window's start feature Z_0 (one value for the whole trajectory)."""
    d = (prediction.double()-reference.double())
    if d.ndim != 3 or d.shape[0] != 1:
        raise ValueError("theory_distance expects one [1, N, E] sample")
    return float(d.square().mean().sqrt())/math.sqrt(float(scale))


def trajectory_values(model, windows, config, times, blocks, segments):
    """All values on one trajectory. windows: {t: CacheWindow} for every t in times, same trajectory, start 0.
    segments: {(b, i): CacheWindow} of duration b starting at segment_starts(times, blocks)[(b, i)] (true start state)."""
    import torch
    from po_jepa import losses
    from po_jepa.runtime import comparison
    from po_jepa.runtime.addon import d4
    full = windows[max(times)]
    raw, grid, controls = full.inputs.raw_z, full.inputs.grid, full.inputs.controls
    pojepa = is_pojepa(model)
    runs, pairs = plan(times, blocks)
    if set(segments) != set(segment_starts(times, blocks)):
        raise ValueError("segments must hold exactly one window per (block, segment)")
    dist = lambda a, t: float(comparison.jepa_distance(a, windows[t].target.raw_z, config=config).per_sample[0])
    scale = float(losses.input_scale(raw)[0])                    # s^2 of the window start Z_0, whole trajectory
    theory = lambda a, ref: theory_distance(a, ref, scale)
    values, direct = {}, {}
    with torch.no_grad():
        for t in times:
            direct[t] = d4.direct_prediction(model, windows[t])[0]
            values[f"direct:T={t:g}"] = dist(direct[t], t)
            values[f"theory:direct:T={t:g}"] = theory(direct[t], windows[t].target.raw_z)
        chains = {}
        for b, n in runs.items():
            chains[("raw", b)] = raw_chain(model, raw, controls, b, n, grid)
            if pojepa:
                chains[("carry", b)] = carry_chain(model, raw, controls, b, n, grid)
                chains[("carryz", b)] = carry_chain(model, raw, controls, b, n, grid, context="decoded")
                chains[("frozen", b)] = frozen_chain(model, raw, controls, b, n, grid)
        for b, t in pairs:
            k = int(t/b)-1
            values[f"raw:b={b:g}:T={t:g}"] = dist(chains[("raw", b)][k], t)
            if pojepa:
                values[f"carry:b={b:g}:T={t:g}"] = dist(chains[("carry", b)][k], t)
                values[f"carryz:b={b:g}:T={t:g}"] = dist(chains[("carryz", b)][k], t)
                frozen = chains[("frozen", b)][k]
                values[f"frozen:b={b:g}:T={t:g}"] = dist(frozen, t)
                norm = float(direct[t].double().norm())
                values[f"frozen_gap:b={b:g}:T={t:g}"] = float((frozen-direct[t]).double().norm())/max(norm, 1e-30)
            for mode in chain_modes(pojepa):
                prediction = chains[(mode, b)][k]
                values[f"theory:{mode}:b={b:g}:T={t:g}"] = theory(prediction, windows[t].target.raw_z)
                values[f"gap:{mode}:b={b:g}:T={t:g}"] = theory(prediction, direct[t])
        for (b, i), window in segments.items():
            values[f"eta:b={b:g}:i={i}"] = theory(d4.direct_prediction(model, window)[0], window.target.raw_z)
        if pojepa:
            for b in runs:
                values[f"restart_state:b={b:g}"] = restart_state_ratio(model, raw, controls, b, grid)
    order = value_names(times, blocks, pojepa)
    values = {k: values[k] for k in order}
    bad = [k for k, v in values.items() if type(v) is not float or not math.isfinite(v)]
    if bad:
        raise ValueError(f"nonfinite values: {bad[:5]}")
    return values


# ---------------------------------------------------------------- data

def load_window(features, trajectory_id, duration, device, horizon, times, start=0, approved=None):
    """runtime.long_rollout.load_window with the allowed times widened to `times` and a start tick (same identity
    checks; the observed and target times must be start/4 and (start+duration)/4 seconds). approved: the result of
    data.approved_cache_metadata(features, splits=("test",)) when the caller already has it."""
    from po_jepa.runtime import data
    from po_jepa.runtime.addon import long_window
    spec = data.datasets.active()
    if spec.knobs.horizon != horizon:
        raise ValueError(f"active dataset {spec.tag} is not the horizon={horizon} long-horizon test set")
    if type(trajectory_id) is not int or trajectory_id not in spec.split_range("test"):
        raise ValueError("long-horizon window requires a test trajectory")
    if approved is None:
        approved = data.approved_cache_metadata(features, splits=("test",))
    if type(start) is not int or start < 0:
        raise ValueError("start must be a nonnegative integer tick")
    window = long_window.read_long_window(Path(features)/f"{trajectory_id:04d}", start_tick=start, duration_cycles=duration,
                                          expected_split="test", device=str(device), allowed=times)
    x, y, p = window.inputs, window.target, window.provenance
    data._window_boundary(window, window)
    if (x.trajectory_id != trajectory_id or x.split != "test"
            or p["actual_manifest_sha256"] != approved["manifest_sha256_by_id"][trajectory_id]
            or p["generation"]["evidence_role"] != "real_frozen_encoder" or p["observation_variant"] != "canonical"
            or float(x.duration[0]) != duration or float(x.observed_time_seconds[0]) != start*.25
            or float(y.target_time_seconds[0]) != (start+duration)*.25
            or x.controls.source_ids != (f"trajectory-{trajectory_id:04d}",)):
        raise ValueError("long-horizon test identity/source/origin/endpoint mismatch")
    return window


def evaluate(model, features, config, horizon, times, blocks, device, limit=None):
    from po_jepa.runtime import data, evaluation
    spec = data.datasets.active()
    modes = {m: m.training for m in model.modules()}
    identity = evaluation._state_identity(model)
    rows = []
    ids = list(spec.split_range("test"))[:limit]
    durations = tuple(sorted(set(times) | set(blocks)))
    approved = data.approved_cache_metadata(features, splits=("test",))
    try:
        model.eval()
        for tid in ids:
            windows = {t: load_window(features, tid, t, device, horizon, durations, approved=approved) for t in times}
            segments = {(b, i): load_window(features, tid, b, device, horizon, durations, start=start, approved=approved)
                        for (b, i), start in segment_starts(times, blocks).items()}
            rows.append(dict(trajectory_id=tid, start_tick=0,
                             values=trajectory_values(model, windows, config, times, blocks, segments),
                             manifest_sha256=windows[max(times)].provenance["actual_manifest_sha256"]))
    finally:
        for module, flag in modes.items():
            module.training = flag
    if evaluation._state_identity(model) != identity:
        raise RuntimeError("evaluation changed parameters, gradients or buffers")
    names = value_names(times, blocks, is_pojepa(model))
    means = {n: sum(r["values"][n] for r in rows)/len(rows) for n in names} if rows else {}
    return rows, means


def quantiles(rows, names):
    """{name: {median, p90}} over trajectories (linear interpolation between order statistics)."""
    def q(values, p):
        v = sorted(values)
        x = p*(len(v)-1)
        lo = math.floor(x)
        hi = min(lo+1, len(v)-1)
        return v[lo]+(v[hi]-v[lo])*(x-lo)
    if not rows:
        return {}
    return {n: dict(median=q([r["values"][n] for r in rows], .5), p90=q([r["values"][n] for r in rows], .9)) for n in names}


def _load_cross_version(a, job_dir, job, device):
    """As tools/state_readout.py: build the model with the current code, read the selected checkpoint with addon.v7load."""
    from po_jepa.runtime import comparison
    from po_jepa.runtime.addon import v7load
    model, loss = comparison.build_condition(job["condition"], device)
    try:
        record = v7load.load_v7_selected(job_dir, job["condition"], model, loss_config=loss, features=a.base_features, device=device)
    except ValueError as error:
        raise SystemExit(f"{job_dir}: cross-version checkpoint read failed ({error})")
    best = record["best"]
    selected = None if best is None else dict(step=best["step"], checkpoint_sha256=best["checkpoint_sha256"])
    return model, loss, selected, dict(cross_version=record)


EVALUATION_SOURCES = ("tools/segment_restart_check.py", "tools/plan_v7.py", "MANIFEST.json",
                      "src/po_jepa/model.py", "src/po_jepa/dynamics.py", "src/po_jepa/spectral.py", "src/po_jepa/actions.py",
                      "src/po_jepa/baselines.py", "src/po_jepa/ac_baseline.py", "src/po_jepa/wm_baselines.py",
                      "src/po_jepa/runtime/comparison.py", "src/po_jepa/runtime/data.py", "src/po_jepa/runtime/long_cache.py",
                      "src/po_jepa/runtime/evaluation.py", "src/po_jepa/runtime/v7jobs.py",
                      "src/po_jepa/runtime/addon/d4.py", "src/po_jepa/runtime/addon/long_window.py",
                      "src/po_jepa/runtime/addon/v7load.py",
                      "src/po_jepa/losses.py", "src/po_jepa/runtime/cache.py")


def evaluation_sources(root=ROOT):
    """SHA-256 of the code this run actually executes (this tool, the prediction/integration/action-slicing/window/loader
    code it calls, and the delivery manifest), kept apart from the training-time source hashes of the checkpoint."""
    root = Path(root)
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in EVALUATION_SOURCES}


def main(argv=None):
    a = _parse(argv)
    sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tools"))
    import plan_v7
    job_dir, job = plan_v7._job_env(a.job)          # job environment before anything from po_jepa is imported
    if a.ac_checkpoint:
        os.environ["PO_JEPA_AC_CHECKPOINT"] = str(a.ac_checkpoint.resolve())
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    import torch
    from po_jepa import datasets, protocols, spectral_backends, systems
    from po_jepa.runtime import cache, data, v7jobs

    base = datasets.active()
    scene, _, count = job["dataset"].rpartition("-")
    if base.tag != datasets.parse(f"{scene}:{count}").tag:
        raise SystemExit(f"process dataset {base.tag} differs from the job's {job['dataset']}")
    if base.knobs.horizon != systems.TICKS or base.knobs.changes_timing() or base.knobs.changes_space():
        raise SystemExit(f"--job dataset {base.tag} is not a plain base scene")
    if job.get("kind"):
        raise SystemExit(f"--job is a {job['kind']} task; a run.py run folder is needed")
    condition = job["condition"]
    device = torch.device(a.device)
    started = time.perf_counter()
    if a.cross_version:
        model, loss, selected, registration = _load_cross_version(a, job_dir, job, device)
        reg = dict(registration_sha256=None, cross_version=registration["cross_version"])
    else:
        model, loss, selected, registration = v7jobs.load_for_evaluation(condition, None if condition == "identity" else job_dir, device)
        reg = dict(registration_sha256=hashlib.sha256(cache._json_bytes(registration)).hexdigest())
    if getattr(model, "lifted_flow", "off") != "off":
        # LF: restart is exact by construction and the operator is carried (tests/test_lf_lifted_flow.py); this tool re-reads
        # the spectrum at every restart, which the lifted-flow structure does not do
        raise SystemExit(f"{condition}: lifted-flow structure (~lf); restart consistency is checked by the validation self-check")
    scene_name = base.system if not base.variant else f"{base.system}~{base.variant}"
    long_spec = datasets.DatasetSpec(base.system, base.count, protocols.merged(scene_name, f"horizon={a.horizon}"), **base.subset_kwargs)
    old = datasets._set_for_tests(long_spec)
    try:
        identity = data.approved_cache_metadata(a.features, splits=("test",))
        rows, means = evaluate(model, a.features, loss, a.horizon, a.times, a.blocks, device, a.limit)
        spread = quantiles(rows, value_names(a.times, a.blocks, is_pojepa(model)))
    finally:
        datasets._set_for_tests(old)
    structure = None
    if is_pojepa(model):   # readout_init：CLEAN 删掉零初始化后只剩 Xavier，键留着，报告格式不变
        structure = dict(complement=model.dynamics.config.complement if hasattr(model.dynamics.config, "complement") else None,
                         max_modes=model.spectrum.config.max_modes, readout=model.readout, readout_init="xavier")
    report = dict(kind="segment_restart_check", dataset=long_spec.tag, train_dataset=base.tag, condition=condition,
                  seed=job["seed"], updates=job["updates"], horizon=a.horizon, job_dir=str(job_dir),
                  variant=job.get("variant") or {}, structure=structure,
                  best=None if selected is None else dict(step=selected["step"], checkpoint_sha256=selected.get("checkpoint_sha256")),
                  **reg, evaluation_source_sha256=evaluation_sources(),
                  cache_identity=dict(encode_report_sha256=identity["encode_report_sha256"]),
                  times=list(a.times), blocks=list(a.blocks), counts=dict(trajectories=len(rows), limit=a.limit),
                  definitions=dict(direct="d4.direct_prediction", raw="d4.rollout prefixes (restart from raw prediction)",
                                   carry="state Y carried (exactly with a kept complement or full K; projected on the new K modes when truncated), spectrum from current raw prediction, context re-anchored on Y",
                                   carryz="state Y carried as for carry, spectrum and context from the current raw prediction (P_in of it)",
                                   frozen="integrate_internal_continuation on the start query (should equal direct)",
                                   frozen_gap="||frozen - direct|| / ||direct||", distance="comparison.jepa_distance per_sample",
                                   theory="Section 5 norm ||x - y||_F / (sqrt(N E) s), s^2 = losses.input_scale(Z_0) of the trajectory start, on the 1408-d features",
                                   gap="theory norm of (segmented prediction - direct:T)",
                                   eta="theory norm of Phi_b(z*(t_{i-1})) - z*(t_i), segment i of length b started from the true feature, s from Z_0",
                                   restart_state="||P_in(Z_1) - Y_tau|| / max(||Y_tau - Y_0||, 1e-30) after the first Phi_b (latent fields, L2); undefined when the state does not move (then 0 or about 1e30 x numerator)"),
                  spectral_fallbacks=spectral_backends.fallback_counts(model),
                  means=means, quantiles=spread, rows=rows, device=str(device), seconds=round(time.perf_counter()-started, 1),
                  scientific_conclusions_verified=False)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_name(a.output.name+".partial")
    tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False))
    tmp.replace(a.output)
    t = max(a.times)
    line = f"{long_spec.tag} {condition}: {len(rows)} trajectories; T={t:g} direct {means[f'direct:T={t:g}']:.4g}"
    for b in a.blocks:
        if f"raw:b={b:g}:T={t:g}" in means:
            line += f", b={b:g} raw {means[f'raw:b={b:g}:T={t:g}']:.4g}"
            if f"carry:b={b:g}:T={t:g}" in means:
                line += f" carry {means[f'carry:b={b:g}:T={t:g}']:.4g}"
    print(line+f" -> {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

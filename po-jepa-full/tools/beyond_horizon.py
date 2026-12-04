"""Beyond-training-horizon comparison (evaluation only, 2026-12-02).

Question (Jerry, 2026-12-02): every model is trained on durations T <= 8 control cycles. When the prediction time grows
past that (T = 16, 24, 32), is our stepwise prediction more accurate than each baseline predicting the way its own
paper does?

For one trained run.py job this tool reads the selected checkpoint and, on the training dataset's own main cache
(33 frames, ticks 0..32), takes every trajectory of the chosen splits from tick 0 and computes, for each
T in TIMES = 1, 2, 3, 4, 8, 12, 16, 24, 32 (16x16 grid), the error d(prediction, z*_T) of the chosen routes:

| key | route | prediction |
|---|---|---|
| unit:T=t | stepwise (unit rollout) | t full calls of Phi_1, each restarted from the previous raw 1408-d prediction (evaluation.unit_rollout; t = 1 is one call) |
| direct:T=t | one call | model(z, u, t) once (d4.direct_prediction, identical to evaluation.point_metrics' direct). For the V-JEPA 2-AC predictors this one call is already their own tick-by-tick autoregressive rollout: step k sees the start frame and all k-1 frames it predicted itself (ACPredictor.rollout) |
| window8:T=t | AC, sliding context | V-JEPA 2-AC predictors only, t > 8: the same autoregressive rollout, but step k sees only the latest 8 frames (time positions restart at 0), the longest context of its training clips (tools/ac_context_check.windowed_rollout, W = 8). For t <= 8 nothing is cut and it is direct:T |

d is comparison.jepa_distance(prediction, z*_t).per_sample (the formal evaluation's future_jepa_distance).
The unit chain runs once over the 32-cycle window and is read at every t (prefixes); a prefix equals the same rollout on
the t-cycle window (tests check this bit for bit).

Which routes a job gets (task table, tools/make_small_validation_jobs.py --stage c3-supp-beyond):
- PO-JEPA: stepwise is the method being compared; direct is computed alongside on the test split as a side result.
- Transformer + consistency (our own matched baseline, no "native" usage of its own): both routes, on validation and
  test; tools/summarize_beyond_horizon.py picks its better route per T on validation and reports it on test
  (Jerry's decision card, 2026-12-02).
- vjepa2_ac_small / vjepa2_ac: their own autoregressive rollout, with full context (direct) and with the 8-frame sliding
  context (window8), on validation and test; the better one per T is picked on validation as for the Transformer.
  G8 (2026-11-21) found that the full context beyond the 8 training frames makes the official AC clearly worse at
  T = 12 (DW 0.150 -> 0.094 with the 8-frame window), so the full-context number alone would understate it.
- identity (z*_T predicted by z): direct only, test split; a reference for how much the features move.

Checks:
- the checkpoint is read with addon.v7load.load_v7_selected (as `state_readout.py --cross-version`): the model is built
  with the current code under the job's variant, the configuration snapshot and the checkpoint's data provenance
  must match, and the training-time source SHAs are only recorded (the strict same-version loader compares the
  delivery MANIFEST hash, so it refuses any job trained before a later MANIFEST change).
- equivalence with the job's own formal evaluation (evaluation/<condition>/rows): on every test trajectory whose
  registered start ticks include 0, direct:T and unit:T for T in 1, 2, 3, 4, 8, 12 must agree with that row's
  future_jepa_distance and rollout_future_jepa_distance within |new - old| <= 1e-6 * max(1, |old|) (the D4 tolerance).
  This ties the windows, the action slicing and the loaded weights to the ones the formal evaluation used.
- failures are split in two kinds (Codex BH1, BH1-fix1, BH1-fix2, 2026-12-03):
  numerical: the value is null and the failure is counted; the report stays valid. Only with explicit evidence of a
    non-finite value, (a) and (b), or an explicit numerical linear-algebra error, (c):
    (a) this tool finds a nonfinite prediction or distance. Before that it checks that the prediction is a tensor with
        the shape, dtype and device of the tensor it is compared with (the unit chain: of the tensor fed in), so a
        wrongly shaped or typed output is never passed on to the next step;
    (b) the model code raises a ValueError whose message mentions "finite" AND the tensor that the raising check tested
        is in fact non-finite (nonfinite_evidence()): in the frame that raised, the `if` statement containing the
        `raise` calls isfinite on a local variable or an attribute of one (a floating tensor, a tuple/list of them, or
        a float) that holds a non-finite value. The message alone proves nothing, because the model code's checks mix dtype, shape, device
        and finiteness in one message ("raw must be finite model-device float32 [B,N,encoder_dim]", "projection output
        must be finite float32"); a finite tensor of the wrong dtype leaves no such evidence and is an execution error;
    (c) torch.linalg.LinAlgError (torch raises it only for "a numerical inconsistency in the data", e.g. a singular
        matrix or an eigensolver that does not converge; shape and dtype problems raise RuntimeError). It means a
        numerical linear-algebra failure, not necessarily a non-finite value.
    Known conservative side: a real divergence leaves no evidence, and so makes the report invalid until a person
    looks, when the check's isfinite argument is a call result or a subscript, when the message does not mention
    "finite", when only complex intermediates are non-finite, or when torch itself raises a plain RuntimeError.
    The unit chain stops at the failing step (earlier prefixes are kept, later ones are null); direct and window8 are
    separate calls per T, so a failure at one T leaves the other T.
  execution: any other exception (interface mismatch, wrong shape or dtype, a bug, a "finite" message without the
    evidence of (b)). It is recorded the same way so the rest of the report can be inspected, but the report is marked
    failed (status, problems, exit status 1) and the summary refuses to use it. CUDA out-of-memory is re-raised at once.
The report is written in every case; the exit status is 1 when an equivalence check fails or an execution error occurred.

Evaluation only: no training, nothing under src/ changes.

Usage (GPU; --job is a run.py run output folder; condition, dataset, seed and variant are read from it):
  python tools/beyond_horizon.py --job ../../results-small-validation/c3-supp/dyadic-zero-tf/double_well/seed1703/transformer_consistency \\
      --features ../../features-v7/double_well-2000 --routes unit,direct --splits validation,test \\
      --output ../../results-small-validation/c3-supp/dyadic-zero-tf/beyond-horizon/double_well/seed1703/transformer_consistency.json \\
      --device cuda:0
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TIMES = (1., 2., 3., 4., 8., 12., 16., 24., 32.)
TRAIN_TIMES = (1., 2., 4., 8.)
ROUTES = ("unit", "direct", "window8")
AC_WINDOW = 8
SPLITS = ("validation", "test")
AC = ("vjepa2_ac", "vjepa2_ac_small")
EQUIVALENCE_TIMES = (1., 2., 3., 4., 8., 12.)                       # evaluation.TIMES: rows of the formal evaluation
EQUIVALENCE = dict(direct="future_jepa_distance", unit="rollout_future_jepa_distance")
TOLERANCE = 1e-6


def _choice(allowed, label):
    def parse(text):
        values = tuple(v for v in text.split(",") if v)
        if not values or len(set(values)) != len(values) or not set(values) <= set(allowed):
            raise argparse.ArgumentTypeError(f"{label}: comma-separated, distinct, from {','.join(allowed)}")
        return tuple(v for v in allowed if v in values)              # canonical order
    return parse


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", type=Path, required=True, help="run.py run output folder trained on a base scene")
    p.add_argument("--features", type=Path, required=True, help="the training dataset's main cache (features-v7/<scene>-<n>)")
    p.add_argument("--routes", type=_choice(ROUTES, "--routes"), required=True,
                   help="comma-separated from unit, direct (all but AC), window8 (AC only)")
    p.add_argument("--splits", type=_choice(SPLITS, "--splits"), required=True, help="test or validation,test")
    p.add_argument("--output", type=Path, required=True, help="result JSON (must not exist)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ac-checkpoint", type=Path, help="needed when the condition is vjepa2_ac")
    p.add_argument("--limit", type=int, default=None, help="only the first N trajectories of each split (quick look; default all)")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if "test" not in a.splits:
        p.error("--splits must include test")
    return a


# ---------------------------------------------------------------- definitions (importable for tests)

def value_names(routes):
    return tuple(f"{r}:T={t:g}" for t in TIMES for r in ROUTES if r in routes and (r != "window8" or t > AC_WINDOW))


def stratum(t):
    """trained (T in 1, 2, 4, 8), time_heldout (3, 12: inside the formal evaluation, not trained), beyond (16, 24, 32)."""
    return "trained" if t in TRAIN_TIMES else "time_heldout" if t <= 12 else "beyond"


def check_routes(condition, routes):
    """AC predictors: their own rollout (direct and/or window8). identity: direct. The rest: unit and/or direct."""
    if condition == "identity":
        if routes != ("direct",):
            raise ValueError("identity: only --routes direct")
    elif condition in AC:
        if "unit" in routes:
            raise ValueError(f"{condition}: --routes direct and/or window8 (its own autoregressive rollout)")
    elif "window8" in routes:
        raise ValueError("window8 is the V-JEPA 2-AC sliding context; other models take unit and/or direct")


def definitions(routes, splits):
    return dict(start_tick=0, grid=16, times=list(TIMES), train_times=list(TRAIN_TIMES), routes=list(routes), splits=list(splits),
                strata={f"{t:g}": stratum(t) for t in TIMES},
                unit="evaluation.unit_rollout (t calls of Phi_1, each from the previous raw prediction); prefixes of one 32-step chain",
                direct="d4.direct_prediction = evaluation.point_metrics direct (actions split at T/2 and concatenated); "
                       "for V-JEPA 2-AC predictors this is their autoregressive rollout",
                window8="AC only, t > 8: ac_context_check.windowed_rollout(window=8); for t <= 8 it equals direct",
                distance="comparison.jepa_distance(prediction, z*_T).per_sample",
                equivalence=dict(times=list(EQUIVALENCE_TIMES), pairs=EQUIVALENCE, rule="|new-old| <= 1e-6*max(1,|old|)",
                                 tolerance=TOLERANCE),
                failures="numerical (a nonfinite prediction/distance found by this tool; a ValueError mentioning 'finite' from "
                         "the model code whose tested tensor is in fact non-finite; a LinAlgError): value null, counted, "
                         "report stays valid; unit chain null from the failing step, direct/window8 per T. execution (any "
                         "other exception, a wrongly shaped/typed output, a 'finite' message without that evidence): "
                         "recorded, report status failed")


def _cycles(value):
    import torch
    return torch.tensor([float(value)], dtype=torch.float64)


def _tool_module(name):
    """Another file of tools/ as a module (tools/ is not a package; works without tools/ on sys.path)."""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT/"tools"/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def _reraise_resource_errors(error):
    import torch
    if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower():
        raise error


class NumericalFailure(Exception):
    """A nonfinite prediction or distance found by this tool."""


def nonfinite_evidence(error):
    """Explicit evidence that an exception raised by the model code is about a non-finite value, or None.

    Looks at the innermost frame of the traceback (where the `raise` ran): the `if` statement whose body holds that
    `raise` must call isfinite, and one of the things it calls isfinite on must hold a non-finite value: a local
    variable or an attribute chain on one (x, interaction.nonlinear), given directly or as the sequence a generator
    inside the test runs over; the value a floating tensor, a tuple/list of them, or a float. Anything else the test
    calls isfinite on (a call result, a subscript) is not looked at, so such a failure stays an execution error.
    Returns dict(variable, file, line). The source is read from the file the frame's code came from."""
    import ast
    import torch
    tb = error.__traceback__
    if tb is None:
        return None
    while tb.tb_next is not None:
        tb = tb.tb_next
    frame, line, filename = tb.tb_frame, tb.tb_lineno, tb.tb_frame.f_code.co_filename
    try:
        tree = ast.parse(Path(filename).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    is_finite_call = lambda n: (isinstance(n, ast.Call) and (isinstance(n.func, ast.Attribute) and n.func.attr == "isfinite"
                                                             or isinstance(n.func, ast.Name) and n.func.id == "isfinite"))

    def bad(value):
        if torch.is_tensor(value):
            return value.is_floating_point() and value.numel() > 0 and not bool(torch.isfinite(value).all())
        if isinstance(value, (tuple, list)):
            return any(bad(item) for item in value)
        return type(value) is float and not math.isfinite(value)

    def read(expression):
        """(name, value) of a local variable or an attribute chain on one (x, result.nonlinear); (None, None) otherwise."""
        if isinstance(expression, ast.Name):
            return expression.id, frame.f_locals.get(expression.id)
        if isinstance(expression, ast.Attribute):
            name, owner = read(expression.value)
            return (None, None) if name is None else (f"{name}.{expression.attr}", getattr(owner, expression.attr, None))
        return None, None

    for node in ast.walk(tree):
        if not (isinstance(node, ast.If) and any(isinstance(b, ast.Raise) and b.lineno <= line <= (b.end_lineno or b.lineno)
                                                 for b in node.body)):
            continue
        comprehensions = [n for n in ast.walk(node.test) if isinstance(n, (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp))]
        inside = {}                                                   # node id -> names bound by the comprehensions around it
        for comprehension in comprehensions:
            bound = {n.id for g in comprehension.generators for n in ast.walk(g.target) if isinstance(n, ast.Name)}
            outer = {id(n) for n in ast.walk(comprehension.generators[0].iter)}      # evaluated in the enclosing scope
            for n in ast.walk(comprehension):
                if id(n) not in outer:
                    inside.setdefault(id(n), set()).update(bound)
        root = lambda e: root(e.value) if isinstance(e, ast.Attribute) else e
        # a comprehension's own variable is not a local of the frame (Codex BH1-fix3 P3: an outer variable of the same
        # name must not be read in its place); what the comprehension runs over is looked at instead
        is_local = lambda e: isinstance(root(e), ast.Name) and root(e).id not in inside.get(id(e), ())
        tested = [argument for call in ast.walk(node.test) if is_finite_call(call) for argument in call.args if is_local(argument)]
        for comprehension in (c for c in comprehensions if isinstance(c, (ast.GeneratorExp, ast.ListComp))):
            if any(is_finite_call(n) for n in ast.walk(comprehension.elt)):          # any(not isfinite(v).all() for v in (a, b))
                for generator in comprehension.generators:
                    over = generator.iter.elts if isinstance(generator.iter, (ast.Tuple, ast.List)) else [generator.iter]
                    tested += [e for e in over if is_local(e)]
        for name, value in sorted((read(expression) for expression in tested), key=lambda item: str(item[0])):
            if name is not None and bad(value):
                return dict(variable=name, file=Path(filename).name, line=line)
    return None


def failure_kind(error):
    """("numerical" | "execution", evidence or None); see the module docstring."""
    import torch
    if isinstance(error, (NumericalFailure, torch.linalg.LinAlgError)):
        return "numerical", None
    if isinstance(error, ValueError) and "finite" in str(error).lower():
        evidence = nonfinite_evidence(error)
        if evidence is not None:
            return "numerical", evidence
    return "execution", None


def _error(error, where):
    kind, evidence = failure_kind(error)
    out = dict(type=type(error).__name__, message=str(error)[:500], at=where, kind=kind)
    if evidence is not None:
        out["evidence"] = evidence
    return out


def trajectory_values(model, windows, config, routes):
    """All values on one trajectory. windows: {t: CacheWindow} for every t in TIMES, same trajectory and split, start 0.
    Returns (values, errors): values[name] is a float or None (failed), errors[route] is the list of that route's failures
    (type, message, at, kind, evidence when there is one), absent when it had none."""
    import torch
    from po_jepa.runtime import comparison
    from po_jepa.runtime.addon import d4
    full = windows[max(TIMES)]
    raw, grid, controls = full.inputs.raw_z, full.inputs.grid, full.inputs.controls
    values, errors = {n: None for n in value_names(routes)}, {}

    def checked(prediction, like, what):
        """A tensor shaped like `like` (shape, dtype, device), then finite."""
        if not torch.is_tensor(prediction):
            raise TypeError(f"{what}: the model returned {type(prediction).__name__}, not a tensor")
        if prediction.shape != like.shape or prediction.dtype != like.dtype or prediction.device != like.device:
            raise TypeError(f"{what}: the model returned {tuple(prediction.shape)} {prediction.dtype} on {prediction.device}, "
                            f"expected {tuple(like.shape)} {like.dtype} on {like.device}")
        if not torch.isfinite(prediction).all():
            raise NumericalFailure(f"nonfinite prediction at {what}")
        return prediction

    def dist(prediction, t):
        target = windows[t].target.raw_z
        value = float(comparison.jepa_distance(checked(prediction, target, f"T={t:g}"), target, config=config).per_sample[0])
        if not math.isfinite(value):
            raise NumericalFailure(f"nonfinite distance at T={t:g}")
        return value

    with torch.no_grad():
        if "unit" in routes:                                         # one 32-step chain, read at every t (prefix k = t)
            k = 0
            try:
                x = raw
                for k, piece in enumerate(d4.pieces(controls, (1.,)*int(max(TIMES))), start=1):
                    x = checked(model(x, piece, _cycles(1.), grid), x, f"step {k}")
                    if float(k) in TIMES:
                        values[f"unit:T={k:g}"] = dist(x, float(k))
            except Exception as error:                               # noqa: BLE001 - recorded, see the module docstring
                _reraise_resource_errors(error)
                errors["unit"] = [_error(error, f"step {k}")]
        if "direct" in routes:                                       # one call per t
            for t in TIMES:
                try:
                    values[f"direct:T={t:g}"] = dist(d4.direct_prediction(model, windows[t])[0], t)
                except Exception as error:                           # noqa: BLE001
                    _reraise_resource_errors(error)
                    errors.setdefault("direct", []).append(_error(error, f"T={t:g}"))
        if "window8" in routes:                                      # one windowed rollout per t > 8
            ac_context_check = _tool_module("ac_context_check")
            for t in TIMES:
                if t <= AC_WINDOW:
                    continue
                w = windows[t]
                try:
                    prediction = ac_context_check.windowed_rollout(model, w.inputs.raw_z, w.inputs.controls, w.inputs.duration,
                                                                   w.inputs.grid, AC_WINDOW)
                    values[f"window8:T={t:g}"] = dist(prediction, t)
                except Exception as error:                           # noqa: BLE001
                    _reraise_resource_errors(error)
                    errors.setdefault("window8", []).append(_error(error, f"T={t:g}"))
    return values, errors


# ---------------------------------------------------------------- data

def trajectory_ids(split, limit=None):
    from po_jepa.runtime import data
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    return list(data.datasets.active().split_range(split))[:limit]


def load_window(features, split, trajectory_id, duration, device, approved=None):
    """d4.load_long_test_window on the main cache, for either split, with the allowed times widened to TIMES
    (same identity, source, origin and endpoint checks)."""
    from po_jepa import systems
    from po_jepa.runtime import data
    from po_jepa.runtime.addon import long_window
    spec = data.datasets.active()
    if spec.knobs.horizon != systems.TICKS:
        raise ValueError(f"active dataset {spec.tag} is not a {systems.TICKS}-tick base scene")
    if split not in SPLITS or type(trajectory_id) is not int or trajectory_id not in spec.split_range(split):
        raise ValueError(f"window requires a {split} trajectory")
    approved = approved or data.approved_cache_metadata(features, splits=(split,))
    window = long_window.read_long_window(Path(features)/f"{trajectory_id:04d}", start_tick=0, duration_cycles=duration,
                                          expected_split=split, device=str(device), allowed=TIMES)
    x, y, p = window.inputs, window.target, window.provenance
    data._window_boundary(window, window)
    if (x.trajectory_id != trajectory_id or x.split != split
            or p["actual_manifest_sha256"] != approved["manifest_sha256_by_id"][trajectory_id]
            or p["generation"]["evidence_role"] != "real_frozen_encoder" or p["observation_variant"] != "canonical"
            or float(x.duration[0]) != duration or float(x.observed_time_seconds[0]) != 0.
            or float(y.target_time_seconds[0]) != duration*.25
            or x.controls.source_ids != (f"trajectory-{trajectory_id:04d}",)):
        raise ValueError("window identity/source/origin/endpoint mismatch")
    return window


def means(rows, routes):
    out = {}
    for name in value_names(routes):
        vals = [r["values"][name] for r in rows]
        ok = [v for v in vals if v is not None]
        out[name] = dict(mean=sum(ok)/len(ok) if ok else None, n=len(ok), failed=len(vals)-len(ok))
    return out


def failure_counts(rows):
    """{kind: count} over all routes of the given rows, and the first execution error (or None)."""
    counts, first = dict(numerical=0, execution=0), None
    for row in rows:
        for route, items in row["errors"].items():
            for item in items:
                counts[item["kind"]] += 1
                if item["kind"] == "execution" and first is None:
                    first = dict(item, trajectory_id=row["trajectory_id"], route=route)
    return counts, first


def evaluate(model, features, config, device, routes, splits, limit=None):
    """Returns {split: rows}. The model's parameters, gradients and buffers must not change."""
    from po_jepa.runtime import data, evaluation
    modes = {m: m.training for m in model.modules()}
    identity = evaluation._state_identity(model)
    out = {}
    try:
        model.eval()
        for split in splits:
            approved = data.approved_cache_metadata(features, splits=(split,))
            rows = []
            for tid in trajectory_ids(split, limit):
                windows = {t: load_window(features, split, tid, t, device, approved) for t in TIMES}
                values, errors = trajectory_values(model, windows, config, routes)
                rows.append(dict(trajectory_id=tid, start_tick=0, values=values, errors=errors,
                                 manifest_sha256=windows[max(TIMES)].provenance["actual_manifest_sha256"]))
            out[split] = rows
    finally:
        for module, flag in modes.items():
            module.training = flag
    if evaluation._state_identity(model) != identity:
        raise RuntimeError("evaluation changed parameters, gradients or buffers")
    return out


def equivalence(test_rows, reference, routes):
    """Compare the routes at T <= 12 with the formal evaluation rows (point, 16x16, start 0).
    reference: d4.reference_rows(job_dir, condition). Returns (stats, mismatches)."""
    from po_jepa.runtime.addon import d4
    stats = {r: dict(compared=0, bitwise_equal=0, outside_tolerance=0, max_abs_diff=0., failed_on_one_side=0)
             for r in routes if r in EQUIVALENCE}
    mismatches = []
    for row in test_rows:
        tid = row["trajectory_id"]
        for t in EQUIVALENCE_TIMES:
            key = ("point", tid, 0, t, 16)
            if key not in reference:
                continue                                             # start 0 is not registered for this trajectory
            for route in (r for r in routes if r in EQUIVALENCE):    # window8 has no formal-evaluation row
                entry, new = stats[route], row["values"][f"{route}:T={t:g}"]
                old = reference[key].get(EQUIVALENCE[route])
                if new is None or old is None:
                    if (new is None) != (old is None):
                        entry["failed_on_one_side"] += 1
                        mismatches.append(dict(trajectory_id=tid, T=t, route=route, new=new, old=old))
                    continue
                ok, bitwise, difference, _ = d4.compare_equivalence(new, old)
                entry["compared"] += 1; entry["bitwise_equal"] += bitwise; entry["outside_tolerance"] += not ok
                entry["max_abs_diff"] = max(entry["max_abs_diff"], difference)
                if not ok:
                    mismatches.append(dict(trajectory_id=tid, T=t, route=route, new=new, old=float(old)))
    return stats, mismatches


EVALUATION_SOURCES = ("tools/beyond_horizon.py", "tools/plan_v7.py", "tools/ac_context_check.py", "MANIFEST.json",
                      "src/po_jepa/model.py", "src/po_jepa/dynamics.py", "src/po_jepa/spectral.py", "src/po_jepa/actions.py",
                      "src/po_jepa/baselines.py", "src/po_jepa/ac_baseline.py", "src/po_jepa/runtime/comparison.py",
                      "src/po_jepa/runtime/data.py", "src/po_jepa/runtime/cache.py", "src/po_jepa/runtime/evaluation.py",
                      "src/po_jepa/runtime/v7jobs.py", "src/po_jepa/runtime/addon/d4.py",
                      "src/po_jepa/runtime/addon/long_window.py", "src/po_jepa/runtime/addon/v7load.py")


def evaluation_sources(root=ROOT):
    """SHA-256 of the code this run executes, kept apart from the checkpoint's training-time source hashes."""
    root = Path(root)
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in EVALUATION_SOURCES}


def _load(job_dir, job, features, device):
    from po_jepa.runtime import comparison
    from po_jepa.runtime.addon import v7load
    model, loss = comparison.build_condition(job["condition"], device)
    try:
        record = v7load.load_v7_selected(job_dir, job["condition"], model, loss_config=loss, features=features, device=device)
    except ValueError as error:
        raise SystemExit(f"{job_dir}: checkpoint read failed ({error})")
    return model, loss, record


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
    from po_jepa import datasets, systems
    from po_jepa.runtime import data
    from po_jepa.runtime.addon import d4

    base = datasets.active()
    scene, _, count = job["dataset"].rpartition("-")
    if base.tag != datasets.parse(f"{scene}:{count}").tag:
        raise SystemExit(f"process dataset {base.tag} differs from the job's {job['dataset']}")
    if base.knobs.horizon != systems.TICKS or base.knobs.changes_timing() or base.knobs.changes_space():
        raise SystemExit(f"--job dataset {base.tag} is not a plain base scene")
    if job.get("kind"):
        raise SystemExit(f"--job is a {job['kind']} task; a run.py run folder is needed")
    condition = job["condition"]
    try:
        check_routes(condition, a.routes)
    except ValueError as error:
        raise SystemExit(str(error))
    device = torch.device(a.device)
    started = time.perf_counter()
    model, loss, record = _load(job_dir, job, a.features, device)
    identity = data.approved_cache_metadata(a.features, splits=a.splits)
    rows = evaluate(model, a.features, loss, device, a.routes, a.splits, a.limit)
    problems, stats, mismatches = [], {}, []
    try:
        reference = d4.reference_rows(job_dir, condition)
    except ValueError as error:
        problems.append(f"formal evaluation rows not comparable: {error}")
    else:
        stats, mismatches = equivalence(rows["test"], reference, a.routes)
        if mismatches:
            problems.append(f"{len(mismatches)} values differ from the formal evaluation")
        if a.limit is None and not any(s["compared"] for s in stats.values()):
            problems.append("no formal-evaluation row was compared")
    failures = {}
    for split, split_rows in rows.items():
        counts, first = failure_counts(split_rows)
        failures[split] = counts
        if counts["execution"]:
            problems.append(f"{counts['execution']} execution errors on {split} (not confirmed as numerical divergence); first: "
                            f"{first['type']} at trajectory {first['trajectory_id']} {first['route']} {first['at']}: {first['message'][:200]}")
    from po_jepa import spectral_backends
    best = record["best"]
    report = dict(kind="beyond_horizon", status="failed" if problems else "passed", problems=problems,
                  dataset=base.tag, condition=condition, seed=job["seed"], updates=job["updates"], job_dir=str(job_dir),
                  variant=job.get("variant") or {},
                  best=None if best is None else dict(step=best["step"], checkpoint_sha256=best["checkpoint_sha256"]),
                  cross_version=record, evaluation_source_sha256=evaluation_sources(),
                  cache_identity=dict(encode_report_sha256=identity["encode_report_sha256"]),
                  definitions=definitions(a.routes, a.splits), counts={s: len(r) for s, r in rows.items()} | dict(limit=a.limit),
                  equivalence=dict(stats=stats, mismatches=mismatches[:50], mismatch_count=len(mismatches)),
                  failures=failures,
                  spectral_fallbacks=spectral_backends.fallback_counts(model),
                  means={s: means(r, a.routes) for s, r in rows.items()}, rows=rows, device=str(device),
                  seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_name(a.output.name+".partial")
    tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False))
    tmp.replace(a.output)
    m = report["means"]["test"]
    shown = [f"T=32 {r} " + (f"{m[f'{r}:T=32']['mean']:.4g}" if m[f"{r}:T=32"]["mean"] is not None else "failed") for r in a.routes]
    print(f"{base.tag} {condition} seed{job['seed']}: {', '.join(shown)}; "
          f"equivalence {sum(s['compared'] for s in stats.values())} compared, {len(mismatches)} off -> {a.output}")
    if problems:
        print("FAILED: "+"; ".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

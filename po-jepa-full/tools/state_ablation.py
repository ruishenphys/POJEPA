"""State ablation (evaluation only, audit item N4, 2026-12-04): how much of a painter model's score comes from the dynamics.

The bounded-expansion readout with the painter (docs/segments/PAINT.md) is

  Ẑ = Z + W_out(Y_τ − Y_0) + Π[ρ_p(τ)·D(Z, Y_τ, Y_τ − Y_0, coords, τ) − ρ_e(τ)·Z],   Π = I − UUᵀ.

Everything the model knows about the actions and about the future reaches Ẑ through the integrated dynamics state Y_τ:
the painter D does not see the actions. This tool re-reads the SAME forward pass (one trace_forward per window, so the
spectrum, the integration and Y_0, Y_τ are shared) with parts of the readout switched off, and scores each variant
against the real future in the main metric:

  full            Z + W_out(Y_τ − Y_0) + Π[ρ_p D(Z, Y_τ, Y_τ − Y_0) − ρ_e Z]      (= the model; checked against model())
  latent_only     Z + W_out(Y_τ − Y_0)                                            (no painter term at all)
  painter_frozen  Z + W_out(Y_τ − Y_0) + Π[ρ_p D(Z, Y_0, 0) − ρ_e Z]              (the painter does not see the state move)
  no_dynamics     Z + Π[ρ_p D(Z, Y_0, 0) − ρ_e Z]                                  (Y_τ := Y_0 everywhere: model.read_out
                                                                                   with end = start; only τ is left)
  painter_only    Z + Π[ρ_p D(Z, Y_τ, Y_τ − Y_0) − ρ_e Z]                          (the linear latent term dropped)

With the action response channel (B1, 2026-12-06, docs/segments/B1.md) the painter also reads κ·S_τ, the linear response
of the physics part to the actions (D(Z, Y_τ, Y_τ − Y_0, S_τ)). It comes out of the same integration as Y_τ, so wherever the
state is frozen (painter_frozen, no_dynamics: Y_τ := Y_0) S_τ := S_0 = 0 as well, and one more variant is reported:

  no_response     Z + W_out(Y_τ − Y_0) + Π[ρ_p D(Z, Y_τ, Y_τ − Y_0, S_τ := 0) − ρ_e Z]   (only for B1 models)

gain:full − gain:no_response is what the response channel carries on top of the state (together with action_check's
"zero the actions" it splits the action effect into the linear physics response and the rest; values are not additive).

Read: gain:full − gain:no_dynamics is what the integrated state is worth in the metric; gain:full − gain:painter_frozen
the part that goes through the painter; gain:latent_only the part that the linear latent readout carries on its own
(audit N2 measured about 1% of the gain for the projection on that subspace with the old BE read-in basis). The variants
are not retrained models: an ablated readout is a model the painter was never trained to be, so these are attributions
of THIS model's score, not what a model trained without the state would reach. The values are not additive: the
painter is nonlinear, so value:painter_frozen + value:latent_only need not equal value:no_dynamics.
status "passed" covers the model() check and every stored main-evaluation window that was found; how many were
found is evaluation_check.compared out of evaluation_check.windows (read it, a partial or missing store still passes).

Windows (as tools/action_check.py, runtime.action_check.window_keys): grid 16, direct prediction with the controls of
the main evaluation (split at T/2), T in {1, 2, 4, 8} cycles; test = every test trajectory x registered start;
validation = the 400 checkpoint-selection windows. d(P, Y) = comparison.jepa_distance (per-token LayerNorm without
affine, mean |.|), the main metric's distance.

Per window (`values`): identity = d(Z, Z*), error:<v> = d(P_v, Z*).
Summary (overall and per duration): mean identity, mean error:<v>, gain:<v> = 1 − mean error:<v> / mean identity,
delta:<v> = mean(error:<v> − error:full) with delta_se:<v>, the cluster-robust standard error with the trajectory as the
cluster (runtime.action_check.cluster_se), and value:<v> = gain:full − gain:<v>. No acceptance rule is attached.

Checks: error:full against model() on the same window (must be identical up to FULL_TOLERANCE, it is the same call
path), against the job's stored test evaluation (future_jepa_distance, FUTURE_TOLERANCE, as tools/action_check.py),
and that parameters, gradients and buffers are untouched. Only a run.py job of a model with the painter (BE, ~paint) is
accepted; other conditions have no painter to ablate.

Usage (GPU or CPU; --job is a run.py run output directory trained on a 33-frame base scene):
  python tools/state_ablation.py --job <job> --features ../features-v7/van_der_pol-2000 --split test \\
      --output <out>/state_ablation/<name>.json --device cuda:0
Jobs trained by another commit need --cross-version (read as tools/action_check.py does). --limit N keeps the first N
trajectories of the split (smoke runs). The report is written once at the end (refuses to overwrite).
"""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("full", "latent_only", "painter_frozen", "no_dynamics", "painter_only")
ABLATED = VARIANTS[1:]
RESPONSE_VARIANT = "no_response"     # B1：只有开着动作响应通道的模型才有这一行（S_τ := 0，其余照旧）
FULL_TOLERANCE = 1e-6         # |error:full − d(model(), Z*)| (same forward, same readout call)


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", type=Path, required=True, help="run.py run output directory (base scene, painter model)")
    p.add_argument("--features", type=Path, required=True, help="main-experiment cache of the base scene (33 frames)")
    p.add_argument("--split", required=True, choices=("validation", "test"))
    p.add_argument("--output", type=Path, required=True, help="report JSON (must not exist)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, help="only the first N trajectories of the split")
    p.add_argument("--cross-version", action="store_true",
                   help="the job was trained by another code version: read the selected checkpoint with addon.v7load")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 2:
        p.error("--limit needs at least 2 trajectories (the standard errors cluster by trajectory)")
    return a


def variant_predictions(model, window, controls):
    """{variant: prediction [1,N,E]} of one window from one trace_forward, and model() of the same call for the check."""
    import torch
    x = window.inputs
    raw, duration, grid = x.raw_z, x.duration, x.grid
    trace = model.trace_forward(raw, controls, duration, grid)
    query = trace.query
    start = model.synthesize(query.initial_coefficients, query)
    end = trace.synthesized
    weight = None if query.projection is None else query.projection[1]
    latent = model.project_out(end, weight)-model.project_out(start, weight)
    # B1：开着动作响应通道时 read_out 要响应态 S_τ（trace.response）；状态冻结（Y_τ := Y_0）时 S_τ := S_0 = 0；关时不传
    response = trace.response
    moving = {} if response is None else dict(response=response)
    frozen = {} if response is None else dict(response=torch.zeros_like(response))
    static = model.read_out(raw, start, start, query, duration, **frozen)    # Z + 0 + Π[ρ_p D(Z, Y_0, 0) − ρ_e Z]
    full = model.read_out(raw, start, end, query, duration, **moving)        # the model's own readout
    if not torch.equal(full, trace.raw_prediction):
        raise RuntimeError("read_out on the trace differs from the trace's own prediction")
    out = dict(full=full, latent_only=raw+latent, painter_frozen=static+latent, no_dynamics=static,
               painter_only=full-latent)
    if response is not None:
        out[RESPONSE_VARIANT] = model.read_out(raw, start, end, query, duration, **frozen)   # S_τ := 0，状态照旧
    return out, model(raw, controls, duration, grid)


def variant_names(rows) -> tuple:
    """这批窗口里有的读法：五个共有的，B1 模型另有 no_response（每个窗口都一样，取第一个）。"""
    return VARIANTS+((RESPONSE_VARIANT,) if rows and f"error:{RESPONSE_VARIANT}" in rows[0]["values"] else ())


def window_values(model, config, window, controls):
    from po_jepa.runtime import action_check as act
    predictions, direct = variant_predictions(model, window, controls)
    target = window.target.raw_z
    values = dict(identity=act._distance(window.inputs.raw_z, target, config))
    values.update({f"error:{v}": act._distance(p, target, config) for v, p in predictions.items()})
    values["model_call_difference"] = abs(values["error:full"]-act._distance(direct, target, config))
    return act.finite(values)


def summarize(rows) -> dict:
    """Window means, gains, deltas against full with trajectory-clustered standard errors (module docstring)."""
    import numpy as np
    from po_jepa.runtime import action_check as act
    if not rows:
        return {}
    v = [r["values"] for r in rows]
    clusters = [r["trajectory_id"] for r in rows]
    identity = float(np.mean([x["identity"] for x in v]))
    out = dict(windows=len(rows), trajectories=len(set(clusters)), identity=identity)
    gain = {}
    names = variant_names(rows)
    for name in names:
        error = float(np.mean([x[f"error:{name}"] for x in v]))
        out[f"error:{name}"] = error
        gain[name] = out[f"gain:{name}"] = None if identity == 0 else 1-error/identity
    for name in names[1:]:
        diffs = [x[f"error:{name}"]-x["error:full"] for x in v]
        out[f"delta:{name}"] = float(np.mean(diffs))
        out[f"delta_se:{name}"] = act.cluster_se(diffs, clusters)
        out[f"value:{name}"] = None if gain["full"] is None else gain["full"]-gain[name]
    return out


def report_groups(rows) -> dict:
    durations = sorted({r["duration_cycles"] for r in rows})
    return dict(overall=summarize(rows),
                by_duration={f"{t:g}": summarize([r for r in rows if r["duration_cycles"] == t]) for t in durations})


def evaluate(model, config, features, split, keys, device):
    """rows for every window; restores the model's modes and checks that parameters and buffers are untouched."""
    import torch
    from po_jepa.runtime import action_check as act, evaluation
    modes = {m: m.training for m in model.modules()}
    state = evaluation._state_identity(model)
    rows = []
    try:
        model.eval()
        with torch.no_grad():
            for key in keys:
                window = act.load_window(features, split, key, device)
                controls = act.direct_controls(window.inputs.controls, window.inputs.duration)
                rows.append(dict(trajectory_id=key[0], start_tick=key[1], duration_cycles=key[2],
                                 values=window_values(model, config, window, controls)))
    finally:
        for module, flag in modes.items():
            module.training = flag
    if evaluation._state_identity(model) != state:
        raise RuntimeError("state ablation changed parameters, gradients or buffers")
    return rows


def require_painter(model, condition):
    if getattr(model, "painter", None) is None or getattr(model, "readout", None) != "residual":
        raise SystemExit(f"{condition}: no painter in this model (state ablation needs the bounded-expansion readout "
                         "with the painter, suffix ~paint)")
    if getattr(model, "lifted_flow", "off") != "off":
        # LF: the flow readout has no painter rate and G reads only Y, so the variants above do not apply (docs/segments/LF.md)
        raise SystemExit(f"{condition}: lifted-flow structure (~lf); the state ablation variants are defined for the painter readout")


def table(groups) -> str:
    f = lambda x: "-" if x is None else f"{x:.4g}"
    names = VARIANTS+((RESPONSE_VARIANT,) if f"gain:{RESPONSE_VARIANT}" in groups["overall"] else ())   # B1
    valued = ("no_dynamics", "painter_frozen", "latent_only")+names[len(VARIANTS):]
    lines = ["T  windows  identity  " + "  ".join(f"gain:{v}" for v in names) + f"   value({', '.join(valued)})"]
    for t, s in [*groups["by_duration"].items(), ("all", groups["overall"])]:
        if s:
            lines.append(f"{t:>3} {s['windows']:>7}  {f(s['identity'])}  " + "  ".join(f(s[f"gain:{v}"]) for v in names)
                         + "   " + ", ".join(f(s[f"value:{v}"]) for v in valued))
    return "\n".join(lines)


def cmd_run(a, job_dir, job):
    import torch
    from po_jepa import datasets
    import action_check as tool
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    device = torch.device(a.device)
    started = time.perf_counter()
    model, loss, selected, registration = tool._load_job(a, job_dir, job, device)
    require_painter(model, job["condition"])
    keys = tool.limited_keys(a.split, a.limit)
    rows = evaluate(model, loss, a.features, a.split, keys, device)
    worst = max(r["values"]["model_call_difference"] for r in rows)
    problems = [] if worst <= FULL_TOLERANCE else [f"error:full differs from the model call by {worst:.3g}"]
    stored = None
    if a.split == "test":
        renamed = [dict(r, values={"error:main": r["values"]["error:full"]}) for r in rows]
        stored = tool.evaluation_check(renamed, tool._stored_evaluation(job_dir, job["condition"]))
        if stored is not None and stored["compared"] and stored["max_abs_future_difference"] > tool.FUTURE_TOLERANCE:
            problems.append(f"error:full differs from the stored main evaluation by {stored['max_abs_future_difference']:.3g}")
    groups = report_groups(rows)
    base = datasets.active()
    report = dict(kind="state_ablation", status="failed" if problems else "passed", problems=problems,
                  dataset=base.tag, split=a.split, limit=a.limit, job_dir=str(job_dir), condition=job["condition"],
                  seed=job["seed"], updates=job["updates"], variant=job.get("variant") or {},
                  best=None if selected is None else dict(step=selected["step"], checkpoint_sha256=selected.get("checkpoint_sha256")),
                  **registration,
                  definitions=dict(variants={
                      "full": "Z + W_out(Y_tau - Y_0) + Pi[rho_p D(Z, Y_tau, Y_tau - Y_0) - rho_e Z]",
                      "latent_only": "Z + W_out(Y_tau - Y_0)",
                      "painter_frozen": "Z + W_out(Y_tau - Y_0) + Pi[rho_p D(Z, Y_0, 0) - rho_e Z]",
                      "no_dynamics": "Z + Pi[rho_p D(Z, Y_0, 0) - rho_e Z]",
                      "painter_only": "Z + Pi[rho_p D(Z, Y_tau, Y_tau - Y_0) - rho_e Z]",
                      # B1：开着动作响应通道时 D 还读 S_tau；状态冻结的两行里 S_tau := 0；多一行 no_response
                      **({} if getattr(model, "action_response", "off") == "off" else {
                          "action_response": f"{model.action_response}: D also reads kappa*S_tau; S_tau := 0 where the state is frozen",
                          RESPONSE_VARIANT: "Z + W_out(Y_tau - Y_0) + Pi[rho_p D(Z, Y_tau, Y_tau - Y_0, S_tau := 0) - rho_e Z]"})},
                      distance="comparison.jepa_distance", gain="1 - mean error / mean identity",
                      delta="mean(error:<v> - error:full), se clustered by trajectory", value="gain:full - gain:<v>",
                      note="attribution of this model's score; the ablated readouts were never trained"),
                  model_call_max_difference=worst, evaluation_check=stored, **groups, rows=rows, device=str(device),
                  seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
    tool._write(a.output, report)
    print(f"{base.tag} {a.split} {job['condition']}: {len(rows)} windows -> {a.output}")
    print(table(groups))
    if problems:
        print("FAILED: "+"; ".join(problems), file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    a = _parse(argv)
    sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tools"))
    import plan_v7
    job_dir, job = plan_v7._job_env(a.job)          # job environment before anything from po_jepa is imported
    from po_jepa import datasets
    if datasets.active().tag != datasets.parse(os.environ["PO_JEPA_DATASET"]).tag:
        datasets._set_for_tests(datasets.parse(os.environ["PO_JEPA_DATASET"]))
    return cmd_run(a, job_dir, job)


if __name__ == "__main__":
    raise SystemExit(main())

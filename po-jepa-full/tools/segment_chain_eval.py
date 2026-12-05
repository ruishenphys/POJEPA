"""Segmented chain against the truth (evaluation only, SEGSUP1, 2026-12-05; Codex SEGSUP1 point 4).

The segment-truth arm (docs/segments/SEGSUP.md) trains the END of the dyadic chain that the time-consistency branch
builds, C_k = Phi_{Pi_k}(Z): 2^k segments of length T/2^k, each restarted from the previous segment's raw prediction
(losses.partition_predictions, the very function training calls), against the true end feature Z*_T. The main
evaluation reports only the one-cycle rollout (evaluation.unit_rollout), which is that chain only for T = 2^k. This tool
scores, on the same test windows as the main evaluation (grid 16, T in {1, 2, 4, 8}, every test trajectory x
registered start; runtime.action_check.window_keys), with d = comparison.jepa_distance:

  direct     d(Phi_T(Z; u1 (+) u2), Z*)            the main metric future_jepa_distance (controls split at T/2, joined)
  chain:k    d(Phi_{Pi_k}(Z; u), Z*)                for every k the training may draw at this T (losses.dyadic_level_options)
  unit       d(unit_rollout(Z; u), Z*)              the main metric rollout_future_jepa_distance (T one-cycle steps)
  identity   d(Z, Z*)

Summary, overall and per duration: window means, and paired differences chain:k - direct and unit - direct (negative =
the segmented prediction is closer to the truth) with standard errors clustered by trajectory
(runtime.action_check.cluster_se). Checks: the chain's own direct branch equals the direct call; direct and unit equal
the job's stored main evaluation (FUTURE_TOLERANCE, as tools/action_check.py); parameters, gradients and buffers are
untouched. Only PO-JEPA jobs (the chain needs the latent restart path of POJEPA).

Usage (GPU or CPU; --job is a run.py run output directory):
  python tools/segment_chain_eval.py --job <job> --features ../features-v7/van_der_pol-2000 \\
      --output <out>/segment_chain/<name>.json --device cuda:0
Jobs trained by another commit (the scale ladder's own po_jepa_full) need --cross-version. --limit N keeps the first N
test trajectories (smoke runs). The report is written once at the end (refuses to overwrite).
"""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DIRECT_TOLERANCE = 1e-6       # |d(chain's direct branch) - d(direct call)|: same call path


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", type=Path, required=True, help="run.py run output directory (PO-JEPA)")
    p.add_argument("--features", type=Path, required=True, help="main-experiment cache of the base scene (33 frames)")
    p.add_argument("--output", type=Path, required=True, help="report JSON (must not exist)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, help="only the first N test trajectories")
    p.add_argument("--cross-version", action="store_true",
                   help="the job was trained by another code version: read the selected checkpoint with addon.v7load")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 2:
        p.error("--limit needs at least 2 trajectories (the standard errors cluster by trajectory)")
    a.split = "test"
    return a


def window_values(model, config, window) -> dict:
    """identity, direct, chain:k, unit and the direct-branch check of one window [1, N, E]."""
    import torch
    from po_jepa import losses
    from po_jepa.runtime import action_check as act, evaluation
    x = window.inputs
    raw, controls, duration, grid, target = x.raw_z, x.controls, x.duration, x.grid, window.target.raw_z
    direct = model(raw, act.direct_controls(controls, duration), duration, grid)
    values = dict(identity=act._distance(raw, target, config), direct=act._distance(direct, target, config))
    half = duration*.5
    branch = []
    for k in losses.dyadic_level_options(float(duration[0])):
        chain = losses.partition_predictions(model, raw, controls, half.clone(), half.clone(),
                                             torch.tensor([k], dtype=torch.int64), grid)
        values[f"chain:{k}"] = act._distance(chain.composed, target, config)
        branch.append(abs(act._distance(chain.direct, target, config)-values["direct"]))
    values["unit"] = act._distance(evaluation.unit_rollout(model, raw, controls, duration, grid), target, config)
    values["direct_branch_difference"] = max(branch)
    return act.finite(values)


def summarize(rows) -> dict:
    import numpy as np
    from po_jepa.runtime import action_check as act
    if not rows:
        return {}
    clusters = [r["trajectory_id"] for r in rows]
    out = dict(windows=len(rows), trajectories=len(set(clusters)))
    names = sorted({k for r in rows for k in r["values"] if k.startswith("chain:")}) + ["unit"]
    for name in ("identity", "direct", *names):
        have = [r["values"][name] for r in rows if name in r["values"]]
        out[name] = float(np.mean(have)) if have else None
    for name in names:
        have = [(r["values"][name]-r["values"]["direct"], r["trajectory_id"]) for r in rows if name in r["values"]]
        diffs = [d for d, _ in have]
        out[f"{name}-direct"] = float(np.mean(diffs)) if diffs else None
        out[f"{name}-direct_se"] = act.cluster_se(diffs, [c for _, c in have]) if diffs else None
        out[f"{name}-direct_windows"] = len(diffs)
    return out


def report_groups(rows) -> dict:
    durations = sorted({r["duration_cycles"] for r in rows})
    longer = [r for r in rows if r["duration_cycles"] > 1]      # T = 1: unit IS the direct call
    return dict(overall_t_above_1=summarize(longer),
                by_duration={f"{t:g}": summarize([r for r in rows if r["duration_cycles"] == t]) for t in durations})


def evaluate(model, config, features, keys, device):
    import torch
    from po_jepa.runtime import action_check as act, evaluation
    modes = {m: m.training for m in model.modules()}
    state = evaluation._state_identity(model)
    rows = []
    try:
        model.eval()
        with torch.no_grad():
            for key in keys:
                window = act.load_window(features, "test", key, device)
                rows.append(dict(trajectory_id=key[0], start_tick=key[1], duration_cycles=key[2],
                                 values=window_values(model, config, window)))
    finally:
        for module, flag in modes.items():
            module.training = flag
    if evaluation._state_identity(model) != state:
        raise RuntimeError("segment chain evaluation changed parameters, gradients or buffers")
    return rows


def stored_check(rows, job_dir, condition):
    """direct and unit against the job's own stored test evaluation (grid 16): compared windows and the largest difference."""
    import json
    folder = Path(job_dir)/"evaluation"/condition/"rows"
    if not folder.is_dir():
        return None
    stored = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        q = row["query"]
        if q["kind"] == "point" and row["status"] == "ok" and q["grid_size"] == 16:
            stored[(q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]))] = row["values"]
    worst, compared = 0., 0
    for r in rows:
        s = stored.get((r["trajectory_id"], r["start_tick"], float(r["duration_cycles"])))
        if s is None:
            continue
        compared += 1
        worst = max(worst, abs(s["future_jepa_distance"]-r["values"]["direct"]))
        if "rollout_future_jepa_distance" in s:
            worst = max(worst, abs(s["rollout_future_jepa_distance"]-r["values"]["unit"]))
    return dict(windows=len(rows), compared=compared, max_abs_difference=worst)


def table(groups) -> str:
    f = lambda x: "-" if x is None else f"{x:+.4f}"
    lines = []
    for t, s in [*groups["by_duration"].items(), ("T>1", groups["overall_t_above_1"])]:
        if s:
            parts = [f"{k[:-len('-direct')]}: {f(s[k])}" for k in s if k.endswith("-direct")]
            lines.append(f"T={t:>3} windows {s['windows']:>5}  direct {s['direct']:.4f}  (minus direct) " + ", ".join(parts))
    return "\n".join(lines)


def cmd_run(a, job_dir, job):
    import torch
    from po_jepa import datasets
    from po_jepa.model import POJEPA
    import action_check as tool
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    device = torch.device(a.device)
    started = time.perf_counter()
    model, loss, selected, registration = tool._load_job(a, job_dir, job, device)
    if not isinstance(model, POJEPA):
        raise SystemExit(f"{job['condition']}: not a PO-JEPA model (the segmented chain needs the latent restart path)")
    keys = tool.limited_keys("test", a.limit)
    rows = evaluate(model, loss, a.features, keys, device)
    worst = max(r["values"]["direct_branch_difference"] for r in rows)
    problems = [] if worst <= DIRECT_TOLERANCE else [f"the chain's direct branch differs from the direct call by {worst:.3g}"]
    stored = stored_check(rows, job_dir, job["condition"])
    if stored is not None and stored["compared"] and stored["max_abs_difference"] > tool.FUTURE_TOLERANCE:
        problems.append(f"direct/unit differ from the stored main evaluation by {stored['max_abs_difference']:.3g}")
    groups = report_groups(rows)
    variant = job.get("variant") or {}
    from po_jepa.runtime import checks
    # SEGSUP1-fix1（Codex P2）：读回检查点时已核过它的损失配置和现在的构造相同，所以这里记的 λ、β、σ_z 就是训练用的值；
    # tools/segment_truth_compare.py 用它们核“除 β 外同一份标定”
    weights = dict(time_weight=float(loss.time_weight), space_weight=float(loss.space_weight),
                   segment_truth_weight=float(loss.segment_truth_weight),
                   sigma_z=float(checks.load_protocol()["model"]["graph"]["sigma_z"]))
    report = dict(kind="segment_chain_eval", status="failed" if problems else "passed", problems=problems,
                  dataset=datasets.active().tag, split="test", limit=a.limit, job_dir=str(job_dir), condition=job["condition"],
                  seed=job["seed"], updates=job["updates"], variant=variant, segment_truth=variant.get("segment_truth", "0"),
                  weights=weights,
                  best=None if selected is None else dict(step=selected["step"], checkpoint_sha256=selected.get("checkpoint_sha256")),
                  **registration,
                  definitions=dict(direct="d(Phi_T(Z; u1+u2), Z*)", chain="d(Phi_{Pi_k}(Z; u), Z*), losses.partition_predictions",
                                   unit="d(evaluation.unit_rollout(Z; u), Z*)", distance="comparison.jepa_distance",
                                   difference="mean(<name> - direct), se clustered by trajectory; negative = segmented closer"),
                  direct_branch_max_difference=worst, evaluation_check=stored, **groups, rows=rows, device=str(device),
                  seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
    tool._write(a.output, report)
    print(f"{report['dataset']} test {job['condition']} beta {report['segment_truth']}: {len(rows)} windows -> {a.output}")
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

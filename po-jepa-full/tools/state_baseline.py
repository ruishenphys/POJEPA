"""ACT privileged-state reference predictor and state-lookup ceiling (evaluation only).

"Probe reads the physical state, a small dynamics model steps it cycle by cycle, the nearest train frame is the
prediction", and the ceiling "look the true future state up". Definitions, keys and, above all, what this reference is
NOT (not like-for-like, not parameter-matched, double_well and van_der_pol only): src/po_jepa/runtime/state_baseline.py.
Everything is fitted on the train split; the evaluated windows are the validation or test windows of the action check,
with the same three action modes (real / swap / zero), so its output lines up with tools/action_check.py run.

Two subcommands:

  fit       (CPU or GPU, once per dataset) -> <output>/probe (a runtime.state_readout probe fitted on train
            trajectories, usable as --probe of action_check.py run for both splits), dynamics.npz, library.npz,
            baseline.json; written to <output>.partial and renamed when complete. --library-trajectories train trajectories (evenly spaced) give the dynamics' transitions and
            the lookup library; --probe-trajectories of them (evenly spaced over train) fit the probe.
  evaluate  (GPU or CPU) one JSON for one split: per window the ceiling (error:oracle), the predictor under real / swap
            / zero actions, its state errors and the decomposition keys. Needs the truth JSON of action_check.py truth.

Usage:
  python tools/state_baseline.py fit --system van_der_pol --trajectories 2000 --features ../features-v7/van_der_pol-2000 \\
      --output <out>/fit/van_der_pol --device cuda:0
  python tools/action_check.py truth --system van_der_pol --trajectories 2000 --features ../features-v7/van_der_pol-2000 \\
      --split test --output <out>/truth/van_der_pol-test.json
  python tools/state_baseline.py evaluate --model <out>/fit/van_der_pol --features ../features-v7/van_der_pol-2000 \\
      --split test --truth <out>/truth/van_der_pol-test.json --output <out>/baseline/van_der_pol-test.json --device cuda:0
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--system", required=True)
    f.add_argument("--variant", default="")
    f.add_argument("--trajectories", type=int, required=True)
    f.add_argument("--library-trajectories", type=int, default=400)
    f.add_argument("--probe-trajectories", type=int, default=100)
    f.add_argument("--kind", default="pool4", choices=("mean", "pool4", "full"), help="probe readout kind")
    f.add_argument("--output", type=Path, required=True, help="output directory (must not exist)")
    e = sub.add_parser("evaluate")
    e.add_argument("--model", type=Path, required=True, help="output directory of fit")
    e.add_argument("--split", required=True, choices=("validation", "test"))
    e.add_argument("--truth", type=Path, required=True, help="action_check.py truth JSON of the same dataset and split")
    e.add_argument("--output", type=Path, required=True, help="result JSON (must not exist)")
    e.add_argument("--limit", type=int, default=None, help="only the first N trajectories of the split (as in the truth)")
    for s in (f, e):
        s.add_argument("--features", type=Path, required=True, help="main-experiment cache of the base scene (33 frames)")
        s.add_argument("--device", default="cuda:0")
    a = p.parse_args(argv)
    if a.command == "fit" and (a.library_trajectories < 2 or a.probe_trajectories < 2):
        p.error("--library-trajectories and --probe-trajectories must be at least 2")
    return a


def _train_trajectory(features, approved, system, tid):
    """(states in target units [33, D], commanded actions [32, 2]) of one train trajectory, with the cache identity and
    every frame hash checked."""
    import numpy as np
    from po_jepa import datasets, systems
    from po_jepa.runtime import state_readout
    import action_check as tool
    spec = datasets.active()
    _, hidden = tool.train_trajectory(features, approved, system, tid, need_features=False)
    states = state_readout.targets(spec.system, hidden, dict(spec.knobs.params))
    actions = systems.command_ticks(systems.commanded_controls(tid))
    if not np.array_equal(actions, systems.applied_ticks(tid, spec.knobs, systems.commanded_controls(tid))):
        raise SystemExit(f"{spec.tag}: the executed actions differ from the commanded ones; the baseline needs a base scene")
    return states, actions


def cmd_fit(a):
    import numpy as np
    from po_jepa import datasets, systems
    from po_jepa.runtime import data, state_baseline, state_readout
    import action_check as tool
    spec = datasets.active(); system = systems.get()
    tool._refuse_sampling(spec)
    try:
        state_baseline.require_supported(spec.system)
    except ValueError as error:
        raise SystemExit(str(error))
    if spec.variant:
        raise SystemExit(f"{spec.tag} has knobs: the baseline is defined for the plain base scene (frame = function of the state)")
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    started = time.perf_counter()
    approved = data.approved_cache_metadata(a.features, splits=("train",))
    library_ids = tool.train_subset(a.library_trajectories)
    probe_ids = tool.train_subset(a.probe_trajectories)
    states, actions = [], []
    for tid in library_ids:
        s, u = _train_trajectory(a.features, approved, system, tid)
        states.append(s); actions.append(u)
    states, actions = np.stack(states), np.stack(actions)
    dynamics, dynamics_record = state_baseline.fit_dynamics(states, actions)
    library = state_baseline.build_library(library_ids, states)
    common = tool.probe_common(spec, approved)
    # everything is written into <output>.partial and renamed at the end, so an interrupted fit can simply be rerun
    work = a.output.with_name(a.output.name+".partial")
    if work.exists():
        shutil.rmtree(work)
    probe, probe_meta, probe_record = tool.fit_train_probe(a.features, approved, system, probe_ids, a.kind, a.device,
                                                           work/"probe", common)
    frames = int(library.states.shape[0])
    meta = state_baseline.save(work, dynamics, library, dict(
        common, units=state_readout.units(spec.system), library_trajectories=library_ids, probe_trajectories=probe_ids,
        dynamics=dynamics_record, probe=dict(kind=a.kind, weight_sha256=probe_meta["weight_sha256"],
                                             cv_r2=probe_record["cv_r2"], cv_rmse=probe_record["cv_rmse"]),
        decoder="nearest_state_lookup",
        privileged=dict(uses_true_states=["probe labels", "dynamics training transitions", "library keys"],
                        like_for_like_baseline=False, parameter_matched=False),
        sizes=dict(dynamics_parameters=dynamics.parameter_count(), probe_weights=int(probe.weight.numel()),
                   library_frames=frames, library_feature_values=frames*256*1408),
        seconds=round(time.perf_counter()-started, 1)))
    work.replace(a.output)
    print(f"{spec.tag} state baseline: dynamics {dynamics.parameter_count()} parameters on {dynamics_record['samples']} transitions, "
          f"one-step rmse {dynamics_record['one_step_rmse']:.3g} {meta['units']} (change rms {dynamics_record['one_step_change_rms']:.3g}); "
          f"probe ({a.kind}) cv rmse {probe_record['cv_rmse']:.3g}; library {frames} frames -> {a.output}")
    return meta


def evaluate(dynamics, library, probe, loss, features, split, truth, device):
    from po_jepa.runtime import action_check, state_baseline
    import action_check as tool
    store = state_baseline.FeatureStore(features, device)
    rows = []
    for row in truth["windows"]:
        key = (row["trajectory_id"], row["start_tick"], row["duration_cycles"])
        window = action_check.load_window(features, split, key, device)
        donor = action_check.load_window(features, split, (row["donor_id"], *key[1:]), device)
        tool.check_window(row, window, donor)
        rows.append(dict(trajectory_id=key[0], donor_id=row["donor_id"], start_tick=key[1], duration_cycles=key[2],
                         identical=tool.identical(row),
                         values=state_baseline.window_values(dynamics, library, probe, store, loss, window, row)))
    return rows


def table(groups, units):
    lines = [f"T  windows  gain oracle / true-start / real / swap / zero    state rms real/swap/zero [{units}]   "
             "probe rms   nn oracle   response gain swap/zero"]
    f = lambda v, n=3: "-" if v is None else f"{v:.{n}g}"
    for t, s in groups["by_duration"].items():
        if not s:
            continue
        lines.append(f"{t:>2} {s['windows']:>7}  {f(s['gain:oracle'])} / {f(s['gain:true_start'])} / {f(s['gain:real'])} / "
                     f"{f(s['gain:swap'])} / {f(s['gain:zero'])}    {f(s['readout_rms:real'])}/{f(s['readout_rms:swap'])}/"
                     f"{f(s['readout_rms:zero'])}   {f(s['probe_error_rms'])}   {f(s['nn_mean:oracle'])}   "
                     f"{f(s['response_gain:swap'])}/{f(s['response_gain:zero'])}")
    return "\n".join(lines)


def cmd_evaluate(a, meta):
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import comparison, state_baseline, state_readout
    import action_check as tool
    spec = datasets.active()
    tool._refuse_sampling(spec)
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    started = time.perf_counter()
    device = torch.device(a.device)
    try:
        dynamics, library, meta = state_baseline.load(a.model, dataset_tag=spec.tag, system=spec.system)
        probe, probe_meta = state_readout.load(a.model/"probe", dataset_tag=spec.tag, system=spec.system)
    except ValueError as error:
        raise SystemExit(f"--model cannot be read ({error})")
    if probe_meta["weight_sha256"] != meta["probe"]["weight_sha256"] or probe_meta.get("split") != "train":
        raise SystemExit("--model: the probe is not the train-split probe written with this baseline")
    truth = tool.load_truth(a.truth, a.split, a.features, a.limit)
    evaluated = {w["trajectory_id"] for w in truth["windows"]} | {w["donor_id"] for w in truth["windows"]}
    fitted = set(meta["library_trajectories"]) | set(meta["probe_trajectories"]) | set(probe_meta["trajectories"])
    if evaluated & fitted or any(t not in spec.split_range(a.split) for t in evaluated):
        raise SystemExit("the evaluated trajectories overlap the trajectories the baseline was fitted on")
    store_identity = state_baseline.FeatureStore(a.features, device).approved["encode_report_sha256"]
    if meta["cache_identity"]["encode_report_sha256"] != store_identity:
        raise SystemExit("--features is not the cache the baseline was fitted on")
    loss = comparison.build_condition("identity", device)[1]
    rows = evaluate(dynamics, library, probe.to(device), loss, a.features, a.split, truth, device)
    groups = state_baseline.report_groups(rows)
    report = dict(kind="state_baseline", dataset=spec.tag, split=a.split, limit=a.limit, units=truth["units"],
                  model=str(a.model), baseline_sha256=hashlib.sha256((a.model/"baseline.json").read_bytes()).hexdigest(),
                  decoder=meta["decoder"], privileged=meta["privileged"], sizes=meta["sizes"], dynamics=meta["dynamics"],
                  probe=meta["probe"], truth_sha256=hashlib.sha256(a.truth.read_bytes()).hexdigest(),
                  **groups, rows=rows, device=str(device), seconds=round(time.perf_counter()-started, 1),
                  scientific_conclusions_verified=False)
    tool._write(a.output, report)
    o = groups["overall"]
    print(f"{spec.tag} {a.split} state baseline: {len(rows)} windows; ceiling gain {o['gain:oracle']:.3g}, predictor gain "
          f"{o['gain:real']:.3g} (zero actions {o['gain:zero']:.3g}, swapped {o['gain:swap']:.3g}) -> {a.output}")
    print(table(groups, truth["units"]))
    return report


def main(argv=None):
    a = _parse(argv)
    sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tools"))
    # the dataset environment must be set before po_jepa is imported for the first time (datasets reads it once)
    meta = None
    if a.command == "fit":
        os.environ["PO_JEPA_DATASET"] = f"{a.system}{'~'+a.variant if a.variant else ''}:{a.trajectories}"
    else:
        if not (a.model/"baseline.json").exists():
            raise SystemExit(f"{a.model} holds no baseline.json")
        meta = json.loads((a.model/"baseline.json").read_text())
        scene, _, count = str(meta.get("dataset", "")).rpartition("-")
        os.environ["PO_JEPA_DATASET"] = f"{scene}:{count}"
    from po_jepa import datasets
    if datasets.active().tag != datasets.parse(os.environ["PO_JEPA_DATASET"]).tag:
        datasets._set_for_tests(datasets.parse(os.environ["PO_JEPA_DATASET"]))
    if a.command == "fit":
        cmd_fit(a)
    else:
        cmd_evaluate(a, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

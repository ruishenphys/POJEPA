"""LPHYS: "has it learned the physics" checks (evaluation only; nothing trains, the main evaluation and the ladder score do
not change). Definitions, statistics and the preregistered pass lines: src/po_jepa/runtime/learned_physics.py and
docs/segments/LPHYS.md.

Subcommands (each writes one JSON and refuses to overwrite; written via .partial):

  truth      (CPU, once per scene) the simulator side of B and C on the registered test windows (grid 16, T = 1, 2, 4,
             8): start and end readout targets, commanded actions, the true start/end states, and the end of the
             REVERSED clip simulated from the true state at s + T (y'); every frame hash is checked against the cache
             manifests, and replaying the window's own actions must reproduce the trajectory's end state.
             Scenes: van_der_pol, double_well, advection_diffusion (base scenes, 33 frames).
  run        (GPU) B and C for one predictor: a run.py job (--job, --cross-version for jobs trained by another commit)
             or a reference row (--reference-fit and --row, tools/reference_predictors.py). Forward = the main
             evaluation's direct prediction (checked against the job's stored future_jepa_distance); reversed = the
             same call on the reversed clip. With --probe: readout surprise, the gap ratio and (van_der_pol,
             double_well) the parameter fits.
  interp     (GPU) E's interpolation control on every grid-12 and grid-8 point query of the evaluation matrix.
  bump       (CPU) E's bump ratios b(T=3), b(grid 12) from a job's stored evaluation rows and an identity job's rows, or
             of a reference row from a tools/reference_predictors.py evaluate report (its own identity row).
  long-stats (CPU) D from a tools/state_readout.py trajectory export (JSON + .npz, horizon 128) of a job or of a
             reference row (state_readout.py trajectory --reference-fit --row --reference-features).
  frame-rate (CPU) F from tools/timing_eval.py reports at fps 8 and 16 of a job and of the identity job (same checkpoint).
  resolution (CPU) G from tools/space_eval.py reports at resolution 192 / 320 / 384 of a job and of the identity job.
             F and G have no reference rows but identity (whole-cycle calls on grids 16/12/8 only), which passes them by
             construction: stability conditions, not evidence of learned physics on their own.

Usage (S = van_der_pol / double_well / advection_diffusion; F = the 2,000-trajectory cache of S):
  python tools/learned_physics.py truth --system $S --trajectories 2000 --features $F --output <out>/truth/$S.json
  python tools/learned_physics.py run --job <job> --features $F --truth <out>/truth/$S.json --probe <probe> \\
      --output <out>/run/<name>.json --device cuda:0 [--cross-version]
  python tools/learned_physics.py run --reference-fit <reference fit> --row dmdS_r256 --features $F \\
      --truth <out>/truth/$S.json --probe <probe> --output <out>/run/reference-dmdS_r256.json
  python tools/learned_physics.py interp --job <job> --features $F --output <out>/interp/<name>.json --device cuda:0
  python tools/learned_physics.py bump --job <job> --identity-job <identity job> --output <out>/bump/<name>.json
  python tools/learned_physics.py bump --references <reference_predictors evaluate report> --row nn \
      --output <out>/bump/reference-nn.json
  python tools/learned_physics.py long-stats --trajectory <state_readout trajectory JSON> --output <out>/long/<name>.json
  python tools/learned_physics.py frame-rate --model <fps=8 report> <fps=16 report> --identity <fps=8> <fps=16> \
      --output <out>/frame-rate/<name>.json
  python tools/learned_physics.py resolution --model <192> <320> <384 reports> --identity <192> <320> <384> \
      --output <out>/resolution/<name>.json
--probe: a train-split state-readout probe (tools/action_check.py probe, the same one action_check uses).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TRUTH_KIND = "learned_physics_truth"
REPLAY_TOLERANCE = 1e-6          # replayed end state against the trajectory's own (hidden-state units)
FUTURE_TOLERANCE = 1e-5          # forward error against the job's stored future_jepa_distance


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("truth")
    t.add_argument("--system", required=True)
    t.add_argument("--trajectories", type=int, required=True)
    t.add_argument("--features", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--limit", type=int, default=None, help="only the first N test trajectories (a multiple of 10)")
    for name in ("run", "interp"):
        s = sub.add_parser(name)
        s.add_argument("--job", type=Path, help="run.py run output directory (base scene)")
        s.add_argument("--reference-fit", type=Path, help="tools/reference_predictors.py fit directory (instead of --job)")
        s.add_argument("--row", help="the reference row with --reference-fit")
        s.add_argument("--features", type=Path, required=True)
        s.add_argument("--output", type=Path, required=True)
        s.add_argument("--device", default="cuda:0")
        s.add_argument("--cross-version", action="store_true", help="the job was trained by another code version")
        s.add_argument("--ac-checkpoint", type=Path, help="needed when the condition is vjepa2_ac")
        s.add_argument("--limit", type=int, default=None)
    sub.choices["run"].add_argument("--truth", type=Path, required=True)
    sub.choices["run"].add_argument("--probe", type=Path, help="state-readout probe (train split); without it: feature distances only")
    b = sub.add_parser("bump")
    b.add_argument("--job", type=Path, help="run.py run output directory (its stored evaluation rows)")
    b.add_argument("--identity-job", type=Path, help="with --job: a run.py job of condition identity on the same dataset")
    b.add_argument("--references", type=Path, help="instead of --job: a tools/reference_predictors.py evaluate report "
                                                   "(its own identity row is the denominator)")
    b.add_argument("--row", help="with --references: the reference row")
    b.add_argument("--output", type=Path, required=True)
    ls = sub.add_parser("long-stats")
    ls.add_argument("--trajectory", type=Path, required=True, help="tools/state_readout.py trajectory JSON (its .npz next to it)")
    ls.add_argument("--output", type=Path, required=True)
    for name in ("frame-rate", "resolution"):
        d = sub.add_parser(name)
        d.add_argument("--model", type=Path, nargs="+", required=True, help="the job's reports (timing_eval / space_eval)")
        d.add_argument("--identity", type=Path, nargs="+", required=True, help="the identity job's reports, same test sets")
        d.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.command in ("run", "interp"):
        if (a.job is None) == (a.reference_fit is None) or (a.reference_fit is not None) != (a.row is not None):
            p.error("give either --job, or --reference-fit with --row")
    if a.command == "bump" and not ((a.job is not None and a.identity_job is not None and a.references is None and a.row is None)
                                    or (a.job is None and a.identity_job is None and a.references is not None and a.row is not None)):
        p.error("give either --job with --identity-job, or --references with --row")
    if getattr(a, "limit", None) is not None and a.limit < 2:
        p.error("--limit must be at least 2")
    return a


def _write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _refuse(spec, scenes):
    from po_jepa import systems
    if spec.knobs.horizon != systems.TICKS or spec.knobs.changes_timing() or spec.knobs.changes_space() or not spec.knobs.is_default:
        raise SystemExit(f"{spec.tag}: the learned-physics checks run on the base scenes (no knobs, 33 frames)")
    if spec.system not in scenes:
        raise SystemExit(f"{spec.system}: these checks cover {scenes}")


# ---------------------------------------------------------------- truth

def cmd_truth(a):
    import numpy as np
    from po_jepa import datasets, systems
    from po_jepa.runtime import cache, data, learned_physics as lp, state_readout
    import action_check as ac_tool
    spec = datasets.active(); system = systems.get()
    _refuse(spec, lp.REVERSAL_SCENES)
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    started = time.perf_counter()
    approved = data.approved_cache_metadata(a.features, splits=("test",))
    keys = ac_tool.limited_keys("test", a.limit)
    field = system.name == "advection_diffusion"
    params = dict(spec.knobs.params)
    windows, refused, current = [], 0, None
    for tid, start, t in keys:
        if current is None or current[0] != tid:
            _, m, sha = cache._read_complete_cache(a.features/f"{tid:04d}")
            if m["trajectory_id"] != tid or m["split"] != "test" or sha != approved["manifest_sha256_by_id"][tid]:
                raise SystemExit(f"trajectory {tid}: cache identity mismatch")
            states = ac_tool._checked_states(system, tid, m)          # frame hashes against the manifest
            full = system.fields(tid) if field else states
            current = (tid, sha, states, full, systems.command_ticks(systems.commanded_controls(tid)))
        _, sha, states, full, u = current
        n = int(t)
        own = u[start:start+n]
        end = lp.simulate(system, full[start], own)
        replay = lp._pool(end) if field else end
        gap = float(np.max(np.abs(replay-states[start+n])))
        if not gap <= REPLAY_TOLERANCE:
            raise SystemExit(f"trajectory {tid} start {start} T {n}: replaying the window differs from the trajectory by {gap:.3g}")
        try:
            rev = lp.readout_state(system.name, lp.simulate(system, full[start+n], -own[::-1])).tolist()
            reason = None
        except ValueError as error:                                   # double_well: the reversed path left |q| <= 2
            rev, reason = None, str(error)
            refused += 1
        target = lambda h: state_readout.target(system.name, h, params)
        row = dict(trajectory_id=tid, start_tick=start, duration_cycles=t, manifest_sha256=sha, actions=own.tolist(),
                   y_start=target(states[start]).tolist(), y_end=target(states[start+n]).tolist(), y_reversed=rev)
        if reason is not None:
            row["reversed_refused"] = reason
        if not field:
            row.update(state_start=list(map(float, states[start])), state_end=list(map(float, states[start+n])))
        windows.append(row)
    report = dict(kind=TRUTH_KIND, dataset=spec.tag, system=spec.system, split="test", limit=a.limit,
                  units=state_readout.units(spec.system),
                  cache_identity=dict(encode_report_sha256=approved["encode_report_sha256"]),
                  parameters={n: float(spec.knobs.param(spec.system, n)) for n in lp.PARAMETERS.get(spec.system, ())},
                  reversed_refused=refused, windows=windows, seconds=round(time.perf_counter()-started, 1),
                  definition="y_reversed = readout target of simulate(state at s+T, actions reversed and negated)")
    _write(a.output, report)
    print(f"{spec.tag} test: learned-physics truth for {len(windows)} windows ({refused} reversed paths refused by the "
          f"simulator) -> {a.output}")
    return report


def load_truth(path, features, limit):
    from po_jepa import datasets
    from po_jepa.runtime import data
    import action_check as ac_tool
    truth = json.loads(Path(path).read_text())
    spec = datasets.active()
    if truth.get("kind") != TRUTH_KIND or truth.get("dataset") != spec.tag:
        raise SystemExit(f"--truth is not the learned-physics truth of {spec.tag}")
    approved = data.approved_cache_metadata(features, splits=("test",))
    if truth["cache_identity"]["encode_report_sha256"] != approved["encode_report_sha256"]:
        raise SystemExit("--features is not the cache the truth was computed on")
    keys = ac_tool.limited_keys("test", limit)
    if truth.get("limit") != limit or [(w["trajectory_id"], w["start_tick"], w["duration_cycles"]) for w in truth["windows"]] != keys:
        raise SystemExit("--truth windows differ from the registered test windows (same --limit?)")
    return truth


# ---------------------------------------------------------------- predictors

def _env(a):
    """Set the dataset environment from the job or the reference fit (before po_jepa is imported)."""
    if getattr(a, "job", None) is not None:
        import plan_v7
        return plan_v7._job_env(a.job)
    os.environ["PO_JEPA_DATASET"] = json.loads((a.reference_fit/"fit.json").read_text())["dataset_env"]
    os.environ.setdefault("PO_JEPA_PROTOCOL", "v7")
    return None, None


def load_predictor(a, job_dir, job, device, split="test"):
    """(model, loss config, record) of a job or a reference row."""
    from po_jepa.runtime import comparison, reference_predictors as rp
    if job is not None:
        import action_check as ac_tool
        if a.ac_checkpoint:
            os.environ["PO_JEPA_AC_CHECKPOINT"] = str(a.ac_checkpoint.resolve())
        model, loss, selected, registration = ac_tool._load_job(a, job_dir, job, device)
        return model, loss, dict(job_dir=str(job_dir), condition=job["condition"], seed=job["seed"], updates=job["updates"],
                                 variant=job.get("variant") or {},
                                 best=None if selected is None else dict(step=selected["step"],
                                                                         checkpoint_sha256=selected.get("checkpoint_sha256")),
                                 **registration)
    import reference_predictors as ref_tool
    if a.row not in rp.ALL_ROWS:
        raise SystemExit(f"--row must be one of {rp.ALL_ROWS}")
    fits, meta = ref_tool.load_fit(a.reference_fit, a.features, split)
    config = comparison.build_condition("identity", "cpu")[1]
    model = ref_tool.build_rows(fits, config.layer_norm_epsilon, a.features, meta, rows=(a.row,), device=device)[a.row]
    return model, config, dict(job_dir=None, condition=f"reference:{a.row}", seed=None, updates=None, variant={}, best=None,
                               registration_sha256=None, reference=dict(ref_tool._fit_record(a.reference_fit, meta), row=a.row))


def _eval_mode(model):
    from po_jepa.runtime import evaluation
    modes = {m: m.training for m in model.modules()}
    model.eval()
    return modes, evaluation._state_identity(model)


def _restore(model, modes, state):
    from po_jepa.runtime import evaluation
    for module, flag in modes.items():
        module.training = flag
    if evaluation._state_identity(model) != state:
        raise RuntimeError("the check changed parameters, gradients or buffers")


# ---------------------------------------------------------------- run (B and C)

def parameter_fits(system, rows, truth_windows, scale):
    """C per duration: fits on the model's readout, the probe on real futures and the true ends (self-check)."""
    import numpy as np
    from po_jepa.runtime import learned_physics as lp
    out = {}
    for t in lp.DURATIONS:
        sel = [(r, w) for r, w in zip(rows, truth_windows) if r["duration_cycles"] == t]
        starts = np.array([w["state_start"] for _, w in sel])
        actions = np.array([w["actions"] for _, w in sel])
        clusters = [w["trajectory_id"] for _, w in sel]
        truth = lp.fit_parameters(system, starts, actions, np.array([w["state_end"] for _, w in sel]), clusters)
        expected = [float(system_param) for system_param in truth_param_values(system)]
        if max(abs(x-y) for x, y in zip(truth["theta"], expected)) > lp.PARAM_SELF_CHECK:
            raise SystemExit(f"T={t:g}: the fit on the true end states gives {truth['theta']}, not {expected}: "
                             "the fitted equation is not the one that generated the data")
        model = lp.fit_parameters(system, starts, actions, np.array([r["values"]["read:forward"] for r, _ in sel])/scale, clusters)
        probe = lp.fit_parameters(system, starts, actions, np.array([r["values"]["read:real_end"] for r, _ in sel])/scale, clusters)
        out[f"{t:g}"] = dict(windows=len(sel), model=lp.public_fit(model), probe=lp.public_fit(probe),
                             truth=lp.public_fit(truth), difference_se=lp.difference_se(model, probe))
    return out


def truth_param_values(system):
    from po_jepa import datasets
    from po_jepa.runtime import learned_physics as lp
    knobs = datasets.active().knobs
    return [knobs.param(system.name, n) for n in lp.PARAMETERS[system.name]]


def _stored(job_dir, condition):
    import action_check as ac_tool
    return None if job_dir is None else ac_tool._stored_evaluation(job_dir, condition)


def cmd_run(a, job_dir, job):
    import numpy as np
    import torch
    from po_jepa import datasets, systems
    from po_jepa.runtime import action_check, learned_physics as lp, state_readout
    import action_check as ac_tool
    spec = datasets.active(); system = systems.get()
    _refuse(spec, lp.REVERSAL_SCENES)
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    device = torch.device(a.device)
    started = time.perf_counter()
    model, loss, record = load_predictor(a, job_dir, job, device)
    truth = load_truth(a.truth, a.features, a.limit)
    keys = ac_tool.limited_keys("test", a.limit)
    probe = probe_meta = None
    if a.probe is not None:
        probe, probe_meta = ac_tool._load_probe(a.probe, "test", keys, truth["cache_identity"]["encode_report_sha256"])
        probe = probe.to(device)
    params = system.name in lp.PARAMETERS and probe is not None
    rows = []
    modes, state = _eval_mode(model)
    try:
        for w in truth["windows"]:
            key = (w["trajectory_id"], w["start_tick"], w["duration_cycles"])
            window = action_check.load_window(a.features, "test", key, device)
            if window.provenance["actual_manifest_sha256"] != w["manifest_sha256"]:
                raise SystemExit(f"trajectory {key[0]}: the truth's manifest differs from the cache")
            if not np.allclose(action_check.tick_actions(window.inputs.controls), np.asarray(w["actions"]), atol=1e-6, rtol=0.):
                raise SystemExit(f"trajectory {key[0]} start {key[1]}: cached actions differ from the simulator's")
            values = lp.reversal_window(model, loss, window, w["y_start"], w["y_end"], w["y_reversed"], probe, keep_vectors=params)
            rows.append(dict(trajectory_id=key[0], start_tick=key[1], duration_cycles=key[2], values=values))
    finally:
        _restore(model, modes, state)
    by = {f"{t:g}": lp.reversal_summary([r for r in rows if r["duration_cycles"] == t]) for t in lp.DURATIONS}
    reversal = dict(overall=lp.reversal_summary(rows), by_duration=by, verdict=lp.reversal_verdict(by))
    parameters = None
    if params:
        scale = state_readout.SCALE[system.name]
        fits = parameter_fits(system, rows, truth["windows"], scale)
        parameters = dict(names=list(lp.PARAMETERS[system.name]), true=truth["parameters"], by_duration=fits,
                          verdict=lp.parameter_verdict(fits, truth["parameters"]))
    stored = _stored(job_dir, record["condition"]) if job is not None else None
    check = None
    if stored:
        shared = [(r["values"]["error:forward"], stored[k][0]) for r in rows
                  if (k := (r["trajectory_id"], r["start_tick"], r["duration_cycles"])) in stored]
        worst = max((abs(x-y) for x, y in shared), default=None)
        check = dict(windows=len(rows), compared=len(shared), max_abs_future_difference=worst, tolerance=FUTURE_TOLERANCE,
                     agrees=bool(shared) and len(shared) == len(rows) and worst <= FUTURE_TOLERANCE)
    for r in rows:                                                   # the vectors were for C only
        r["values"].pop("read:forward", None); r["values"].pop("read:real_end", None)
    report = dict(kind="learned_physics", dataset=spec.tag, split="test", limit=a.limit, units=truth["units"], **record,
                  truth_sha256=_file_sha(a.truth),
                  probe=None if probe_meta is None else ac_tool.probe_record(a.probe, probe_meta),
                  reversal=reversal, parameters=parameters, evaluation_check=check, rows=rows, device=str(device),
                  seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
    _write(a.output, report)
    n = action_check.number
    print(f"{spec.tag} {record['condition']}: {len(rows)} windows; reversal {reversal['verdict']['verdict']} "
          f"(gap ratio by T: " + ", ".join(f"{t}: {n(s.get('gap_ratio'))}" for t, s in by.items()) + ")"
          + ("" if parameters is None else f"; parameters {parameters['verdict']['verdict']} at T=1 "
             f"(model {parameters['by_duration']['1']['model']['theta']}, probe {parameters['by_duration']['1']['probe']['theta']})")
          + f" -> {a.output}")
    if job is not None:
        print("stored main evaluation: " + ("not found, nothing compared" if check is None else
              f"{check['compared']} of {check['windows']} windows compared, max |error:forward - future_jepa_distance| = "
              f"{check['max_abs_future_difference']}: {'OK' if check['agrees'] else 'DIFFERS OR INCOMPLETE'}"))
    return report


# ---------------------------------------------------------------- interp (E)

def _stored_grid(job_dir, condition):
    """{(trajectory, start, T, grid): future_jepa_distance} of a job's stored point rows."""
    folder = Path(job_dir)/"evaluation"/condition/"rows"
    if not folder.is_dir():
        return None
    out = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        q = row["query"]
        if q["kind"] == "point" and row["status"] == "ok":
            out[(q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]), q["grid_size"])] = row["values"]["future_jepa_distance"]
    return out


def interp_summary(rows):
    import numpy as np
    from po_jepa.runtime import action_check, learned_physics as lp
    cells = {}
    for r in rows:
        cells.setdefault((r["grid_size"], r["duration_cycles"]), []).append(r)
    out = {}
    for (g, t), sel in sorted(cells.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        ident = float(np.mean([r["values"]["identity"] for r in sel]))
        native = float(np.mean([r["values"]["error:native"] for r in sel]))
        interp = float(np.mean([r["values"]["error:interp"] for r in sel]))
        delta = None if not ident > 0 else (interp-native)/ident
        # Codex LPHYS1-r2 P1: delta = mean(D) / mean(I) is a ratio of two window means; its clustered SE uses the ratio's
        # influence (D_i - delta I_i) / mean(I), D_i = interp_i - native_i, I_i = identity_i (not D_i / mean(I) with the
        # identity mean held fixed)
        diff = [(r["values"]["error:interp"]-r["values"]["error:native"]-delta*r["values"]["identity"])/ident
                for r in sel] if ident > 0 else []
        out.setdefault(str(g), {})[f"{t:g}"] = dict(
            windows=len(sel), identity=ident, error_native=native, error_interp=interp,
            gain_native=None if not ident > 0 else 1.-native/ident, gain_interp=None if not ident > 0 else 1.-interp/ident,
            delta=delta,
            delta_se=action_check.cluster_se(diff, [r["trajectory_id"] for r in sel]) if diff else None)
    return out


def cmd_interp(a, job_dir, job):
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import action_check, evaluation, learned_physics as lp
    spec = datasets.active()
    _refuse(spec, (spec.system,))
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    device = torch.device(a.device)
    started = time.perf_counter()
    model, loss, record = load_predictor(a, job_dir, job, device)
    queries = [q for q in evaluation.build_index() if q.kind == "point" and q.grid_size in lp.INTERP_GRIDS]
    if a.limit is not None:
        keep = set(sorted(spec.split_range("test"))[:a.limit])
        queries = [q for q in queries if q.trajectory_id in keep]
    d = lambda x, y: action_check._distance(x, y, loss)
    rows = []
    modes, state = _eval_mode(model)
    try:
        with torch.no_grad():
            for q in queries:
                window = evaluation.load_test_window(a.features, q, device)
                evaluation._recipient(window, q)
                p_interp, p_native, target, start = lp.interp_prediction(model, window, q.grid_size)
                rows.append(dict(trajectory_id=q.trajectory_id, start_tick=q.start_tick, duration_cycles=float(q.duration_cycles),
                                 grid_size=q.grid_size, values={"identity": d(start, target), "error:native": d(p_native, target),
                                                                "error:interp": d(p_interp, target)}))
    finally:
        _restore(model, modes, state)
    summary = interp_summary(rows)
    verdict = lp.interp_verdict({t: c for t, c in summary.get("12", {}).items()})
    stored = None if job is None else _stored_grid(job_dir, record["condition"])
    check = None
    if stored:
        shared = [(r["values"]["error:native"], stored[k]) for r in rows
                  if (k := (r["trajectory_id"], r["start_tick"], r["duration_cycles"], r["grid_size"])) in stored]
        worst = max((abs(x-y) for x, y in shared), default=None)
        check = dict(windows=len(rows), compared=len(shared), max_abs_future_difference=worst, tolerance=FUTURE_TOLERANCE,
                     agrees=bool(shared) and len(shared) == len(rows) and worst <= FUTURE_TOLERANCE)
    report = dict(kind="learned_physics_interp", dataset=spec.tag, split="test", limit=a.limit, **record,
                  definition="error:interp = d(transfer_g(Phi_16(z_s)), transfer_g(z_{s+T})); error:native = "
                             "d(Phi_g(transfer_g(z_s)), transfer_g(z_{s+T})) (the stored evaluation); delta = gain(native) - gain(interp)",
                  summary=summary, verdict=verdict, evaluation_check=check, rows=rows, device=str(device),
                  seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
    _write(a.output, report)
    n = action_check.number
    print(f"{spec.tag} {record['condition']}: interpolation control on {len(rows)} queries; grid 12 verdict {verdict['verdict']} "
          "(gain native - interp by T: " + ", ".join(f"{t}: {n(c['delta'])}" for t, c in summary.get("12", {}).items()) + f") -> {a.output}")
    if job is not None:
        print("stored grid-12/8 evaluation: " + ("not found, nothing compared" if check is None else
              f"{check['compared']} of {check['windows']} compared, max |difference| = {check['max_abs_future_difference']}: "
              f"{'OK' if check['agrees'] else 'DIFFERS OR INCOMPLETE'}"))
    return report


# ---------------------------------------------------------------- bump (E)

BUMPS = (("T3_grid16", (16, 3.), (16, 2.), (16, 4.)),
         *((f"grid12_T{t}", (12, float(t)), (8, float(t)), (16, float(t))) for t in (1, 2, 4, 8)))


def bump_values(rows, identity):
    """rows / identity: {(trajectory, start, T, grid): distance}. Per bump: b and its trajectory-bootstrap interval,
    over the windows (trajectory, start) present in all three cells of both."""
    import numpy as np
    from po_jepa.runtime import learned_physics as lp
    out = {}
    for name, mid, low, high in BUMPS:
        cells = (mid, low, high)
        windows = sorted({(k[0], k[1]) for k in rows} & {(k[0], k[1]) for k in identity})
        windows = [w for w in windows if all((*w, c[1], c[0]) in rows and (*w, c[1], c[0]) in identity for c in cells)]
        if not windows:
            out[name] = dict(windows=0, b=None, ci95=[None, None], verdict="undetermined")
            continue
        err = np.array([[rows[(*w, c[1], c[0])] for c in cells] for w in windows])
        ide = np.array([[identity[(*w, c[1], c[0])] for c in cells] for w in windows])
        e = lambda i: err[i].mean(0)/ide[i].mean(0)
        full = e(np.arange(len(windows)))
        b = lp.bump(*full)
        tids = sorted({w[0] for w in windows})
        by_t = {t: [i for i, w in enumerate(windows) if w[0] == t] for t in tids}
        g = np.random.default_rng(lp.BOOTSTRAP_SEED)
        draws = []
        for _ in range(lp.BOOTSTRAP):
            pick = np.concatenate([by_t[tids[j]] for j in g.integers(0, len(tids), len(tids))])
            v = lp.bump(*e(pick))
            if v is not None:
                draws.append(v)
        lo, hi = (float(np.quantile(draws, .025)), float(np.quantile(draws, .975))) if draws else (None, None)
        out[name] = dict(windows=len(windows), trajectories=len(tids), cells=[list(c) for c in cells],
                         e=[float(x) for x in full], b=b, ci95=[lo, hi], verdict=lp.bump_verdict(hi))
    return out


def _read_job(path):
    """(job directory, job.json) as plan_v7._job_env finds them, without touching the environment."""
    for sub in ("run/job", "job", "run", "."):
        if (Path(path)/sub/"job.json").exists():
            folder = (Path(path)/sub).resolve()
            return folder, json.loads((folder/"job.json").read_text())
    raise SystemExit(f"{path}: no job.json")


def _reference_grid(path, row):
    """(report, rows, identity) of a reference_predictors evaluate report: {(trajectory, start, T, grid): distance} of
    `row` and of the report's own identity row (Codex LPHYS1-r2: E bump for the reference rows)."""
    import reference_predictors as ref_tool
    report = json.loads(Path(path).read_text())
    if report.get("kind") != ref_tool.KIND:
        raise SystemExit("--references is not a tools/reference_predictors.py evaluate report")
    if row not in report["rows_definition"] or "identity" not in report["rows_definition"]:
        raise SystemExit(f"--row {row} is not a row of the report ({report['rows_definition']})")
    if report.get("identity_check") is not None and not report["identity_check"]["agrees"]:
        raise SystemExit("--references: its identity rows did not agree with the stored identity evaluation")
    rows, identity = {}, {}
    for r in report["rows"]:
        q = r["query"]
        if q["kind"] == "point":
            k = (q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]), q["grid_size"])
            rows[k], identity[k] = r["values"][row], r["values"]["identity"]
    return report, rows, identity


def cmd_bump(a, job_dir, job):
    from po_jepa.runtime import learned_physics as lp
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    if a.references is not None:
        ref, rows, identity = _reference_grid(a.references, a.row)
        source = dict(dataset=ref["dataset"], job_dir=None, condition=f"reference:{a.row}", seed=None, updates=None,
                      identity_job=None, references=dict(path=str(a.references), sha256=_file_sha(a.references), fit=ref["fit"]))
    else:
        id_dir, id_job = _read_job(a.identity_job)
        if id_job["condition"] != "identity" or id_job["dataset"] != job["dataset"]:
            raise SystemExit("--identity-job must be an identity job of the same dataset")
        rows, identity = _stored_grid(job_dir, job["condition"]), _stored_grid(id_dir, "identity")
        source = dict(dataset=job["dataset"], job_dir=str(job_dir), condition=job["condition"], seed=job["seed"],
                      updates=job["updates"], identity_job=str(id_dir))
    if not rows or not identity:
        raise SystemExit("no stored evaluation rows (job, identity job or reference report)")
    values = bump_values(rows, identity)
    report = dict(kind="learned_physics_bump", **source, bumps=values,
                  definition="e = mean distance / mean identity distance over the same windows; b = e(mid) / sqrt(e(low) e(high)); "
                             "95% interval: trajectory bootstrap",
                  rule=f"no bump: 95% upper bound of b <= {lp.E_BUMP:g}", scientific_conclusions_verified=False)
    _write(a.output, report)
    print(f"{source['dataset']} {source['condition']}: " + ", ".join(f"{k} b={v['b'] if v['b'] is None else round(v['b'], 3)} "
                                                                f"[{v['verdict']}]" for k, v in values.items()) + f" -> {a.output}")
    return report


# ---------------------------------------------------------------- long-stats (D)

def _spec_of_tag(tag):
    """DatasetSpec of a report's dataset tag (scene-count, e.g. 'van_der_pol~horizon=128-2000')."""
    from po_jepa import datasets
    scene, _, count = tag.rpartition("-")
    spec = datasets.parse(f"{scene}:{count}")
    if spec.tag != tag:
        raise SystemExit(f"{tag!r} is not a dataset tag")
    return spec


def cmd_long_stats(a):
    from dataclasses import replace
    import numpy as np
    from po_jepa.runtime import learned_physics as lp
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    report = json.loads(a.trajectory.read_text())
    if report.get("kind") != "state_readout_trajectory":
        raise SystemExit("--trajectory is not a tools/state_readout.py trajectory report")
    arrays = a.trajectory.with_name(report["arrays"]["path"])
    if _file_sha(arrays) != report["arrays"]["sha256"]:
        raise SystemExit(f"{arrays} differs from its report")
    with np.load(arrays, allow_pickle=False) as f:
        data = {k: f[k] for k in ("tick", "readout", "floor", "truth")}
    long_spec, train = _spec_of_tag(report["dataset"]), _spec_of_tag(report["train_dataset"])
    system = long_spec.system
    # the checkpoint saw this physics when its training set differs from the long set only in the horizon
    in_distribution = (train.system == system
                       and replace(train.knobs, horizon=long_spec.knobs.horizon) == long_spec.knobs)
    if long_spec.knobs.horizon < lp.LATE[1]:
        raise SystemExit(f"{report['dataset']}: long-stats needs the horizon-{lp.LATE[1]} test set")
    if system == "van_der_pol":
        model = lp.vdp_long_stats(data["readout"], data["truth"], data["tick"])
        floor = lp.vdp_long_stats(data["floor"], data["truth"], data["tick"])
        verdict = lp.vdp_verdict(model, floor)
        if not in_distribution:
            verdict = dict(verdict, verdict="descriptive", note="the checkpoint was not trained on the long set's physics")
    elif system == "double_well":
        model = lp.dw_long_stats(data["readout"], data["truth"], data["tick"])
        floor = lp.dw_long_stats(data["floor"], data["truth"], data["tick"])
        verdict = lp.dw_verdict(model, floor, in_distribution)
    else:
        raise SystemExit(f"long-stats covers van_der_pol and double_well, not {system}")
    out = dict(kind="learned_physics_long", dataset=report["dataset"], train_dataset=report["train_dataset"],
               condition=report["condition"], seed=report["seed"], updates=report["updates"], job_dir=report["job_dir"],
               trajectory_report=str(a.trajectory), trajectory_report_sha256=_file_sha(a.trajectory),
               in_distribution=in_distribution, model=model, probe_floor=floor, verdict=verdict,
               scientific_conclusions_verified=False)
    _write(a.output, out)
    print(f"{report['dataset']} {report['condition']}: long-horizon statistics [{verdict['verdict']}] -> {a.output}")
    return out


# ---------------------------------------------------------------- frame-rate (F), resolution (G)

def _reports(paths, kind, knob, wanted):
    """{knob value: report} of timing_eval / space_eval reports; every wanted value exactly once, one training set."""
    out = {}
    for path in paths:
        r = json.loads(Path(path).read_text())
        if r.get("kind") != kind:
            raise SystemExit(f"{path} is not a {kind} report")
        items = dict(i.split("=", 1) for i in r["test_variant"].split(",") if i)
        if set(items) != {knob}:
            raise SystemExit(f"{path}: test set {r['test_variant']!r} is not a pure {knob} test set")
        value = int(items[knob])
        if value in out:
            raise SystemExit(f"two reports for {knob}={value}")
        out[value] = dict(r, _path=str(path), _sha256=_file_sha(path))
    if set(out) != set(wanted):
        raise SystemExit(f"need reports for {knob} = {sorted(wanted)}, got {sorted(out)}")
    if len({r["train_dataset"] for r in out.values()}) != 1:
        raise SystemExit("the reports come from different training sets")
    return out


def _paired_reports(a, kind, knob, wanted):
    model, ident = _reports(a.model, kind, knob, wanted), _reports(a.identity, kind, knob, wanted)
    # Codex LPHYS1-r2: the reports of one side must read the same checkpoint (selected step and its SHA, updates and the
    # job's registration), not only the same job directory
    who = lambda r: (r["job_dir"], r["condition"], r["seed"], r["updates"], json.dumps(r["best"], sort_keys=True),
                     r["registration_sha256"])
    try:
        if len({who(r) for r in model.values()}) != 1:
            raise SystemExit("--model reports come from different jobs or checkpoints (job, seed, updates, selected "
                             "checkpoint or registration differ)")
        if len({who(r) for r in ident.values()}) != 1:
            raise SystemExit("--identity reports come from different jobs")
    except KeyError as error:
        raise SystemExit(f"a report has no {error} (written before timing_eval/space_eval recorded it?)")
    if any(r["condition"] != "identity" for r in ident.values()):
        raise SystemExit("--identity reports must be of the identity condition")
    if any(not isinstance(r["best"], dict) or not isinstance(r["best"].get("checkpoint_sha256"), str) for r in model.values()):
        raise SystemExit("--model reports must record the selected checkpoint's SHA")
    for v in wanted:
        if model[v]["dataset"] != ident[v]["dataset"] or model[v]["cache_identity"] != ident[v]["cache_identity"]:
            raise SystemExit(f"{knob}={v}: the model and identity reports read different test caches")
    if next(iter(model.values()))["train_dataset"] != next(iter(ident.values()))["train_dataset"]:
        raise SystemExit("the model and identity jobs have different training sets")
    return model, ident


def _report_record(r):
    return dict(path=r["_path"], sha256=r["_sha256"], dataset=r["dataset"])


def cmd_frame_rate(a):
    from po_jepa.runtime import learned_physics as lp
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    model, ident = _paired_reports(a, "timing_eval", "fps", (8, 16))
    cells = lp.frame_rate_excess({f: r["rows"] for f, r in model.items()}, {f: r["rows"] for f, r in ident.items()})
    verdict = lp.frame_rate_verdict(cells)
    m = model[8]
    out = dict(kind="learned_physics_frame_rate", train_dataset=m["train_dataset"], condition=m["condition"], seed=m["seed"],
               updates=m["updates"], job_dir=m["job_dir"], reports={str(f): _report_record(r) for f, r in model.items()},
               identity_reports={str(f): _report_record(r) for f, r in ident.items()}, by_duration=cells, verdict=verdict,
               definition="excess_f = sum(composed:n - direct:n) / sum(identity direct:n at fps f) over windows paired across fps "
                          "(n = T fps / 4 frames); difference = excess_16 - excess_8, trajectory bootstrap",
               scientific_conclusions_verified=False)
    _write(a.output, out)
    print(f"{m['train_dataset']} {m['condition']}: frame rate [{verdict['verdict']}] " + ", ".join(
        f"T={t}: {c.get('difference')}" for t, c in cells.items()) + f" -> {a.output}")
    return out


def cmd_resolution(a):
    from po_jepa.runtime import learned_physics as lp
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    model, ident = _paired_reports(a, "space_eval", "resolution", (192, 320, 384))
    cells = {str(res): lp.resolution_gains(r["rows"], ident[res]["rows"]) for res, r in sorted(model.items())}
    verdict = lp.resolution_verdict(cells)
    m = model[192]
    out = dict(kind="learned_physics_resolution", train_dataset=m["train_dataset"], condition=m["condition"], seed=m["seed"],
               updates=m["updates"], job_dir=m["job_dir"], reports={str(v): _report_record(r) for v, r in model.items()},
               identity_reports={str(v): _report_record(r) for v, r in ident.items()}, by_resolution=cells, verdict=verdict,
               definition="gain = 1 - sum(direct) / sum(identity direct) over the same windows, on the native grid "
                          "(resolution / 16) and on the base 16x16 grid; delta = gain native - gain base, trajectory bootstrap",
               scientific_conclusions_verified=False)
    _write(a.output, out)
    print(f"{m['train_dataset']} {m['condition']}: native resolution [{verdict['verdict']}] -> {a.output}")
    return out


def main(argv=None):
    a = _parse(argv)
    sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tools"))
    job_dir = job = None
    if a.command == "truth":
        os.environ["PO_JEPA_DATASET"] = f"{a.system}:{a.trajectories}"
        os.environ.setdefault("PO_JEPA_PROTOCOL", "v7")
    elif a.command in ("run", "interp"):
        job_dir, job = _env(a)
    elif a.command == "bump" and a.job is not None:
        job_dir, job = _read_job(a.job)
    if "PO_JEPA_DATASET" in os.environ:
        from po_jepa import datasets
        if datasets.active().tag != datasets.parse(os.environ["PO_JEPA_DATASET"]).tag:
            datasets._set_for_tests(datasets.parse(os.environ["PO_JEPA_DATASET"]))
    {"truth": lambda: cmd_truth(a), "run": lambda: cmd_run(a, job_dir, job), "interp": lambda: cmd_interp(a, job_dir, job),
     "bump": lambda: cmd_bump(a, job_dir, job), "long-stats": lambda: cmd_long_stats(a),
     "frame-rate": lambda: cmd_frame_rate(a), "resolution": lambda: cmd_resolution(a)}[a.command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

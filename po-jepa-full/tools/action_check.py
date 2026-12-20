"""ACT action-sensitivity check (evaluation only): does a trained predictor use the actions?

For every evaluated window the direct prediction is computed from the same start frame with the executed actions
(real), with another trajectory's actions over the same ticks (swap), with zero actions (zero) and with every physical
action negated (negate, LEVAL), the four on one common segmentation so that only the action values differ, once more
exactly as the main evaluation calls it (main), and once with the window's own segments without the main evaluation's
split at T/2, i.e. as a matched_transformer is fed in training (canonical, LEVAL, Codex AUDIT1 #1). Each is scored
against the real future in feature distance and, through a frozen state-readout probe, in physical units, next to
what the simulator says each intervention does. Definitions, keys and the descriptive screen:
src/po_jepa/runtime/action_check.py. This is meant to run on every checkpoint that enters a comparison; `delta_act` of
the main evaluation is one unnormalised mean over all grids and durations, with no reference and no rule attached
(and its swap changes the segmentation together with the values).

Three subcommands; truth and run write one JSON each (refuses to overwrite; written via .partial at the end):

  truth  (CPU, once per dataset and split, shared by every job and by tools/state_baseline.py)
         for every window: the commanded per-cycle actions of the four modes and the simulator's start state and end
         states under each mode, in state_readout.target units. Frame hashes of the simulated trajectories are checked
         against the cache manifests, so the states belong to the cached features.
  probe  (GPU or CPU, once per dataset) a runtime.state_readout ridge probe fitted on TRAIN trajectories
         (--probe-trajectories of them, evenly spaced), so that it can read predictions of both evaluated splits
         without having seen either. Any base scene. `state_baseline.py fit` writes the same probe into <fit>/probe.
  run    (GPU, one per job) six predictions per window (real, swap, zero, negate, main, canonical), CHECK_FEATURE_KEYS
         always and CHECK_READOUT_KEYS with --probe. The truth must carry negate (truths written before LEVAL do not:
         rerun truth). A window whose negated actions leave the physical bounds makes `truth` stop (count and largest
         excess in the message); nothing is clipped. Base scenes have symmetric bounds (-0.5..0.5), so this cannot occur.
         --probe is a runtime.state_readout probe directory whose fit trajectories are disjoint from the evaluated
         ones: a train-split probe (this tool's `probe`, or <fit>/probe of `state_baseline.py fit`) works for both
         splits; the validation-split probe of `state_readout.py fit` only for --split test.

Usage (--job is a run.py run output directory trained on the base scene):
  python tools/action_check.py probe --system advection_diffusion --trajectories 2000 \\
      --features ../features-v7/advection_diffusion-2000 --output <out>/probe/advection_diffusion --device cuda:0
  python tools/action_check.py truth --system van_der_pol --trajectories 2000 --features ../features-v7/van_der_pol-2000 \\
      --split test --output <out>/truth/van_der_pol-test.json
  python tools/action_check.py run --job <job> --features ../features-v7/van_der_pol-2000 --split test \\
      --truth <out>/truth/van_der_pol-test.json --probe <fit>/probe --output <out>/run/<name>.json --device cuda:0
Jobs trained by another commit need --cross-version (read as state_readout.py does); vjepa2_ac needs --ac-checkpoint.
33-frame scenes without timing or space-sampling knobs (other knobs are not refused here; the reference predictor of
state_baseline.py is stricter). Second-order scenes: positions only (no velocity probe).
The checks on --probe and --truth catch mix-ups (wrong dataset, split, cache, overlapping trajectories as recorded);
they do not prove the origin of a file that was edited by hand.

Stage 1 (ACTS1, 2026-12-16; docs/segments/ACTS1.md). `run --split validation` is the collapse check of the Stage 1
preregistration (8.2.1): r_col = overall["relative_shift:swap"] of the report. Nothing in the quantity was changed for
it. Every run report now carries `status` and `delivery_manifest_sha256` (the sha256 of MANIFEST.json after
workflow.verify_bundle has checked every listed source file; a plain-Python precheck runs before job.json is read; a
changed source file stops the run with nothing read or written), so a judgement can take the report as a formal input
(preregistration item 30 (c)(d)). The training state comes from v7jobs.linked_training_state, the resolver the
checkpoint loader uses too (a FAILED.json on the chain stops both; a stopped report is written only after the job and
every linked job matched condition, dataset, seed and preregistration, as load_for_evaluation checks):
  "ok"                  the check ran; all other keys are what they were before ACTS1
  "training_diverged"   (preregistration section 7, note 4 item 20 and note 5 item 27) the job's training stopped on
                        a non-finite value after at least one completed update and left no selected checkpoint
  "training_stopped_consistency_too_weak"
                        (note 5 item 27) the training was stopped by its early consistency-share check
                        (comparison.ConsistencyTooWeak; the same configuration stops the same way again)
In both cases overall = None (r_col is not defined, the run counts as "not applicable"), `failure` = the training's own
FAILED.json record, the report is written to --output and the exit code is 0. Which of the two (or neither) a failure
record is, is read from the record alone (`failure_status`), never judged by hand.
Nothing is written, and the exit code says why, when the training is neither complete nor stopped in one of these ways:
  EXIT_UNFINISHED (3)   no COMPLETE.json and no FAILED.json (interrupted, timed out): resume it, then run this again
  EXIT_FAILED_OTHER (4) any other FAILED.json (out of memory, a failure before the first completed update, ...): find
                        the cause and rerun the training
Any other non-zero exit is an error of this tool or of its inputs (a completed training whose selected checkpoint cannot
be read is such an error).
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TRUTH_KIND = "action_check_truth"
ACTION_TOLERANCE = 1e-6          # float32 window actions against the float64 commanded actions (absolute)
REPLAY_TOLERANCE = 1e-6          # replayed end state against the trajectory's own state (absolute, hidden-state units)
FUTURE_TOLERANCE = 1e-5          # error:main against the job's stored future_jepa_distance (absolute)
STATUS_OK, STATUS_DIVERGED, STATUS_TOO_WEAK = "ok", "training_diverged", "training_stopped_consistency_too_weak"
EXIT_UNFINISHED, EXIT_FAILED_OTHER = 3, 4
DIVERGENCE_ERROR_TYPE, DIVERGENCE_WORD, TOO_WEAK_ERROR_TYPE = "ValueError", "finite", "ConsistencyTooWeak"


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("truth")
    f = sub.add_parser("probe")
    f.add_argument("--probe-trajectories", type=int, default=100, help="train trajectories the probe is fitted on (evenly spaced)")
    f.add_argument("--kind", default="pool4", choices=("mean", "pool4", "full"), help="probe readout kind")
    f.add_argument("--features", type=Path, required=True, help="main-experiment cache of the base scene (33 frames)")
    f.add_argument("--output", type=Path, required=True, help="probe directory (must not exist)")
    f.add_argument("--device", default="cuda:0")
    for s in (t, f):
        s.add_argument("--system", required=True)
        s.add_argument("--variant", default="")
        s.add_argument("--trajectories", type=int, required=True)
    r = sub.add_parser("run")
    r.add_argument("--job", type=Path, required=True, help="run.py run output directory (base scene)")
    r.add_argument("--truth", type=Path, help="the truth JSON of the same dataset and split (P2: optional for the v1.4 registered "
                   "datasets: without it only the feature keys, r_col = relative_shift:swap included, are computed)")
    r.add_argument("--dataset", help="P2: a job trained on a physics-system mixture: the generator whose test or validation "
                   "windows are checked (one run per dataset; --features is then the mixture's features root)")
    r.add_argument("--probe", type=Path, help="state-readout probe directory (optional: without it only feature distances)")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--ac-checkpoint", type=Path, help="needed when the condition is vjepa2_ac")
    r.add_argument("--cross-version", action="store_true",
                   help="the job was trained by another code version: read the selected checkpoint with addon.v7load")
    for s in (t, r):
        s.add_argument("--features", type=Path, required=True, help="main-experiment cache of the base scene (33 frames)")
        s.add_argument("--split", required=True, choices=("validation", "test"))
        s.add_argument("--output", type=Path, required=True, help="result JSON (must not exist)")
        s.add_argument("--limit", type=int, default=None, help="only the first N trajectories of the split (quick look; test split: a multiple of 10)")
    a = p.parse_args(argv)
    if a.command != "probe" and a.limit is not None and a.limit < 2:
        p.error("--limit must be at least 2 (a window needs a donor)")
    if a.command == "run" and a.truth is None and a.probe is not None:
        p.error("--probe needs --truth (the readout keys compare with the simulator's end states)")
    if a.command == "probe" and a.probe_trajectories < 2:
        p.error("--probe-trajectories must be at least 2")
    return a


def _write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def _sha(value):
    from po_jepa.runtime import cache
    return hashlib.sha256(cache._json_bytes(value)).hexdigest()


def _refuse_sampling(spec):
    from po_jepa import datasets, systems
    if datasets.registered_context(spec) and not spec.knobs.changes_timing() and not spec.knobs.changes_space():
        return            # CTX32 / P2: 65-step registered-context datasets read through context_cache (action_check.load_window)
    if spec.knobs.horizon != systems.TICKS or spec.knobs.changes_timing() or spec.knobs.changes_space():
        raise SystemExit(f"{spec.tag} has a long-horizon, timing or space-sampling knob: the action check needs a 33-frame base scene")


def limited_keys(split, limit=None):
    """window_keys of the split, restricted to the first `limit` trajectories (donors are then taken inside that subset)."""
    from po_jepa.runtime import action_check
    keys = action_check.window_keys(split)
    if limit is None:
        return keys
    ids = sorted({k[0] for k in keys})[:limit]
    return [k for k in keys if k[0] in ids]


def donor_for(split, tid, keys):
    """action_check.donor_of; with --limit the registered donor may be outside the subset, then the next trajectory of
    the subset with the same starts (cyclic). Without --limit this is exactly donor_of."""
    from po_jepa.runtime import action_check
    donor = action_check.donor_of(split, tid)
    starts = lambda t: tuple(sorted({k[1] for k in keys if k[0] == t}))
    ids = sorted({k[0] for k in keys})
    if donor in ids:
        return donor
    for step in range(1, len(ids)):
        candidate = ids[(ids.index(tid)+step) % len(ids)]
        if starts(candidate) == starts(tid):
            return candidate
    raise SystemExit(f"trajectory {tid}: no donor with the same starts inside --limit (test starts repeat every 5 "
                     "trajectories and the donor is 5 further: use a multiple of 10)")


# ---------------------------------------------------------------- truth

@contextmanager
def _memo(system):
    """Within one truth run, compute each trajectory's reference states / fields once (counterfactual_end asks for the
    whole trajectory at every call; base double_well costs about 0.25 s each). Callers only read the arrays."""
    saved = {}
    for name in ("reference_trajectory", "fields"):
        original = getattr(system, name, None)
        if original is None:
            continue
        store = {}

        def cached(tid, *args, _original=original, _store=store, **kwargs):
            key = (tid, args, tuple(sorted(kwargs.items())))
            if key not in _store:
                _store.clear()                      # one trajectory at a time (fields are 33 x 256 x 256)
                _store[key] = _original(tid, *args, **kwargs)
            return _store[key]
        saved[name] = original
        setattr(system, name, cached)
    try:
        yield
    finally:
        for name in saved:
            delattr(system, name)                   # back to the class method


def _checked_states(system, tid, manifest):
    """frames() hidden states [33, D]; every frame's hash must equal the cache manifest's (state and feature of one frame)."""
    states, frames = system.frames(tid)
    if len(frames) != len(manifest["frames"]):
        raise SystemExit(f"trajectory {tid}: frames() has {len(frames)} frames, the cache {len(manifest['frames'])}")
    for t, frame in enumerate(frames):
        if manifest["frames"][t]["tick"] != t or hashlib.sha256(frame.tobytes()).hexdigest() != manifest["frames"][t]["image_sha256"]:
            raise SystemExit(f"trajectory {tid} frame {t}: image hash differs from the cache (check --system/--variant/--trajectories)")
    return states


def window_truth(system, simulation, tid, donor, start, duration, states, params):
    """Commanded per-cycle actions and simulator end states of one window, for the four modes (real, swap, zero,
    negate = -real in physical units). states: frames() hidden states of tid.
    Returns dict(actions={mode: [T][2]}, y_start, y={mode: target})."""
    import numpy as np
    from po_jepa import systems
    from po_jepa.runtime import state_readout
    import probe_actions
    name = system.name
    own = systems.command_ticks(systems.commanded_controls(tid))[start:start+duration]
    other = systems.command_ticks(systems.commanded_controls(donor))[start:start+duration]
    zero = np.zeros_like(own)
    negate = -own
    target = lambda hidden: state_readout.target(name, hidden, params)
    true_end, swap_state, _ = probe_actions.counterfactual_end(system, simulation, tid, donor, start, duration)
    replay_end, replay_state, _ = probe_actions.counterfactual_end(system, simulation, tid, None, start, duration, window_values=own)
    _, zero_state, _ = probe_actions.counterfactual_end(system, simulation, tid, None, start, duration, window_values=zero)
    _, negate_state, _ = probe_actions.counterfactual_end(system, simulation, tid, None, start, duration, window_values=negate)
    end = states[start+duration]
    for what, value in (("true end state", true_end), ("replay of the executed actions", replay_state), ("replay end", replay_end)):
        gap = float(np.max(np.abs(np.asarray(value, dtype=np.float64)-np.asarray(end, dtype=np.float64))))
        if not gap <= REPLAY_TOLERANCE:              # absolute, in the units of the hidden state
            raise SystemExit(f"trajectory {tid} start {start} T {duration}: {what} differs from the trajectory's own state "
                             f"by {gap:.3g} (allowed {REPLAY_TOLERANCE:g})")
    return dict(actions=dict(real=own.tolist(), swap=other.tolist(), zero=zero.tolist(), negate=negate.tolist()),
                y_start=target(states[start]).tolist(),
                y=dict(real=target(end).tolist(), swap=target(swap_state).tolist(), zero=target(zero_state).tolist(),
                       negate=target(negate_state).tolist()))


def cmd_truth(a):
    from po_jepa import datasets, simulation, systems, variants
    from po_jepa.runtime import action_check, cache, data, state_readout
    spec = datasets.active(); system = systems.get()
    _refuse_sampling(spec)
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    started = time.perf_counter()
    approved = data.approved_cache_metadata(a.features, splits=(a.split,))
    params = dict(spec.knobs.params)
    keys = limited_keys(a.split, a.limit)
    windows, states, manifests = [], {}, {}

    def manifest(tid):
        if tid not in manifests:
            _, m, sha = cache._read_complete_cache(a.features/f"{tid:04d}")
            if m["trajectory_id"] != tid or m["split"] != a.split or sha != approved["manifest_sha256_by_id"][tid]:
                raise SystemExit(f"trajectory {tid}: cache identity mismatch")
            manifests[tid] = (m, sha)
        return manifests[tid]

    outside, worst, bounds = [], 0., None
    with _memo(system):
        for tid, start, t in keys:
            donor = donor_for(a.split, tid, keys)
            m, sha = manifest(tid)
            if bounds is None:                       # the physical bounds of the actions the models are given
                bounds = cache._window_controls(m, 0, 1., "cpu").control_spec
            own = systems.command_ticks(systems.commanded_controls(tid))[start:start+int(t)]
            excess = action_check.negate_excess(-own, bounds)
            if excess > 0:                           # LEVAL: counted, never clipped; the run refuses them anyway
                outside.append((tid, start, t)); worst = max(worst, excess)
                continue
            if tid not in states:
                states.clear(); states[tid] = _checked_states(system, tid, m)
            _, donor_sha = manifest(donor)
            windows.append(dict(trajectory_id=tid, donor_id=donor, start_tick=start, duration_cycles=t,
                                manifest_sha256=sha, donor_manifest_sha256=donor_sha,
                                **window_truth(system, simulation, tid, donor, start, int(t), states[tid], params)))
    if outside:
        raise SystemExit(f"{len(outside)} of {len(keys)} windows: the negated actions leave the physical bounds "
                         f"{bounds.lower_bounds}..{bounds.upper_bounds} (by up to {worst:.6g}); the negate mode refuses "
                         f"to clip them (first: {outside[:3]}). Nothing written.")
    report = dict(kind=TRUTH_KIND, dataset=spec.tag, system=spec.system, split=a.split, limit=a.limit,
                  units=state_readout.units(spec.system), tubelet=variants.tubelet_label(spec.system, spec.knobs),
                  cache_identity=dict(encode_report_sha256=approved["encode_report_sha256"]),
                  negate_bounds=dict(lower=list(bounds.lower_bounds), upper=list(bounds.upper_bounds), outside_windows=0,
                                     note="every window's negated actions are inside the physical bounds (checked)"),
                  windows=windows, seconds=round(time.perf_counter()-started, 1))
    _write(a.output, report)
    print(f"{spec.tag} {a.split}: truth for {len(windows)} windows (modes {', '.join(action_check.CHECK_MODES)}; "
          f"negated actions inside the bounds in every window) -> {a.output}")
    return report


# ---------------------------------------------------------------- train-split probe

def train_subset(count, spec=None, exclude=()):
    """`count` train trajectories, evenly spaced over the train range without `exclude` (all of them when count >=
    their number)."""
    from po_jepa import datasets
    spec = datasets.active() if spec is None else spec
    excluded = set(exclude)
    ids = [t for t in spec.split_range("train") if t not in excluded]
    if type(count) is not int or count < 2 or len(ids) < 2:
        raise ValueError("at least two train trajectories are needed")
    if count >= len(ids):
        return ids
    return [ids[int(i*len(ids)/count)] for i in range(count)]


def train_trajectory(features, approved, system, tid, need_features=True):
    """(raw features or None, hidden states [33, D]) of one train trajectory; cache identity and frame hashes checked."""
    from po_jepa import datasets
    from po_jepa.runtime import cache
    spec = datasets.active()
    raw, m, sha = cache._read_complete_cache(Path(features)/f"{tid:04d}")
    if (tid not in spec.split_range("train") or m["trajectory_id"] != tid or m["split"] != "train"
            or sha != approved["manifest_sha256_by_id"][tid] or m["generation"]["evidence_role"] != "real_frozen_encoder"):
        raise SystemExit(f"trajectory {tid}: not a real train cache of {spec.tag}")
    return (raw if need_features else None), _checked_states(system, tid, m)


def fit_train_probe(features, approved, system, ids, kind, device, folder, common):
    """Fit a state_readout probe on the train trajectories `ids` and save it to `folder`. Returns (probe, meta, record)."""
    import numpy as np
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import state_readout
    spec = datasets.active()
    params = dict(spec.knobs.params)
    folder = Path(folder)
    stale = folder.with_name(folder.name+".partial")         # left by an interrupted save of this same command
    if stale.exists():
        shutil.rmtree(stale)
        print(f"removed the unfinished {stale} of an interrupted run")
    x, y, groups = None, [], []
    for i, tid in enumerate(ids):
        raw, hidden = train_trajectory(features, approved, system, tid)
        f = state_readout.features(torch.from_numpy(np.array(raw, dtype=np.float32)), kind)
        if x is None:
            x = torch.empty(len(ids)*f.shape[0], f.shape[1], dtype=torch.float32)
        x[i*f.shape[0]:(i+1)*f.shape[0]] = f
        y.append(state_readout.targets(spec.system, hidden, params))
        # the fold of state_readout.fit is "group mod 5": the rank in `ids` is used as the group (one group per
        # trajectory, as required), so that evenly spaced ids (e.g. every 80th) do not all fall into one fold
        groups += [i]*f.shape[0]
    try:
        probe, record = state_readout.fit(x, np.concatenate(y), np.array(groups), kind, device=device)
    except ValueError as error:
        raise SystemExit(f"probe fit on {len(ids)} train trajectories failed ({error})")
    meta = state_readout.save(probe, folder, dict(common, split="train", trajectories=list(ids), quantity="position",
                                                  units=state_readout.units(spec.system)))
    return probe, meta, record


def probe_common(spec, approved):
    from po_jepa import variants
    return dict(dataset=spec.tag, system=spec.system, variant=spec.variant, split="train",
                cache_identity=dict(encode_report_sha256=approved["encode_report_sha256"]),
                tubelet=variants.tubelet_label(spec.system, spec.knobs), scientific_conclusions_verified=False)


def cmd_probe(a):
    from po_jepa import datasets, systems
    from po_jepa.runtime import data
    spec = datasets.active(); system = systems.get()
    _refuse_sampling(spec)
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    approved = data.approved_cache_metadata(a.features, splits=("train",))
    ids = train_subset(a.probe_trajectories)
    _, meta, record = fit_train_probe(a.features, approved, system, ids, a.kind, a.device, a.output, probe_common(spec, approved))
    print(f"{spec.tag} train-split probe ({a.kind}) on {len(ids)} trajectories: cv R2 {record['cv_r2']:.4f}, "
          f"cv rmse {record['cv_rmse']:.3g} {meta['units']} -> {a.output}")
    return meta


# ---------------------------------------------------------------- run

def load_truth(path, split, features, limit=None, modes=None):
    """Truth JSON of the active dataset and split, bound to this cache; windows must be exactly the evaluated ones.
    modes: the action modes it must carry (default action_check.CHECK_MODES; tools/state_baseline.py asks for MODES)."""
    import numpy as np
    from po_jepa import datasets
    from po_jepa.runtime import action_check, data
    modes = action_check.CHECK_MODES if modes is None else tuple(modes)
    truth = json.loads(Path(path).read_text())
    spec = datasets.active()
    if truth.get("kind") != TRUTH_KIND or truth.get("dataset") != spec.tag or truth.get("split") != split:
        raise SystemExit(f"--truth is not the {split} action-check truth of {spec.tag}")
    approved = data.approved_cache_metadata(features, splits=(split,))
    if truth["cache_identity"]["encode_report_sha256"] != approved["encode_report_sha256"]:
        raise SystemExit("--features is not the cache the truth was computed on")
    keys = limited_keys(split, limit)
    if truth.get("limit") != limit or [(w["trajectory_id"], w["start_tick"], w["duration_cycles"]) for w in truth["windows"]] != keys:
        raise SystemExit("--truth windows differ from the windows of this split (same --limit?)")
    for w in truth["windows"]:
        if w["donor_id"] != donor_for(split, w["trajectory_id"], keys):
            raise SystemExit(f"trajectory {w['trajectory_id']}: the truth's donor is not this split's donor")
        if any(m not in w["actions"] or m not in w["y"] for m in modes):
            raise SystemExit(f"--truth has no {'/'.join(m for m in modes if m not in w['actions'] or m not in w['y'])} "
                             "actions or end states (written before that mode existed): rerun `truth` at this commit")
        if any(np.asarray(w["actions"][m]).shape != (int(w["duration_cycles"]), 2) for m in modes):
            raise SystemExit("--truth actions have the wrong shape")
    return truth


WINDOWS_KIND = "action_check_windows"


def feature_windows(features, split, limit=None):
    """P2: the evaluated windows of a v1.4 registered dataset without a simulator truth (feature keys only): the same
    windows, donors and cache binding as `truth` would write, no actions or end states (they are read from the cache)."""
    from po_jepa import datasets
    from po_jepa.runtime import data
    spec = datasets.active()
    if not datasets.v14_registered(spec):
        raise SystemExit(f"{spec.tag}: --truth is required (only the v1.4 registered datasets run without a truth)")
    approved = data.approved_cache_metadata(features, splits=(split,))
    keys = limited_keys(split, limit)
    windows = [dict(trajectory_id=k[0], start_tick=k[1], duration_cycles=k[2], donor_id=donor_for(split, k[0], keys),
                    manifest_sha256=approved["manifest_sha256_by_id"][k[0]],
                    donor_manifest_sha256=approved["manifest_sha256_by_id"][donor_for(split, k[0], keys)]) for k in keys]
    return dict(kind=WINDOWS_KIND, dataset=spec.tag, split=split, limit=limit, units=None, negate_bounds=None,
                cache_identity=dict(encode_report_sha256=approved["encode_report_sha256"]), windows=windows)


def aligned_identical(aligned):
    """identical() from the aligned paths themselves (no truth): {mode: its values equal real's on every segment}."""
    import torch
    from po_jepa.runtime import action_check
    return {m: bool(torch.equal(aligned[m].u_values, aligned["real"].u_values)) for m in action_check.CHECK_ALTERNATIVES}


def check_window(row, window, donor, aligned=None):
    """The window and its donor are the ones the truth row describes, and the actions the predictor gets are the ones
    the simulator used: the cached paths for real and swap, and (aligned = the second result of mode_controls) every
    aligned path (real, swap, zero, negate), each within ACTION_TOLERANCE (absolute)."""
    import numpy as np
    from po_jepa.runtime import action_check
    if (window.provenance["actual_manifest_sha256"] != row["manifest_sha256"]
            or donor.provenance["actual_manifest_sha256"] != row["donor_manifest_sha256"]
            or donor.inputs.trajectory_id != row["donor_id"]):
        raise SystemExit(f"trajectory {row['trajectory_id']}: the truth's manifest or donor differs from the cache")
    given = [("real", window.inputs.controls), ("swap", donor.inputs.controls)]
    if aligned is not None:
        if set(aligned) != set(action_check.CHECK_MODES):
            raise SystemExit(f"aligned paths must be exactly {action_check.CHECK_MODES}")
        given += [(m, aligned[m]) for m in action_check.CHECK_MODES]
    for mode, controls in given:
        if not np.allclose(action_check.tick_actions(controls), np.asarray(row["actions"][mode]), atol=ACTION_TOLERANCE, rtol=0.):
            raise SystemExit(f"trajectory {row['trajectory_id']} start {row['start_tick']}: the {mode} actions given to the "
                             "model differ from the commanded actions of the simulator")


def fit_ids(ids, split, what):
    """The recorded fit trajectories `ids`: a non-empty list of distinct integers, all in `split` of the active dataset."""
    from po_jepa import datasets
    spec = datasets.active()
    if not isinstance(ids, list) or not ids or any(type(t) is not int for t in ids) or len(set(ids)) != len(ids):
        raise SystemExit(f"{what} does not record the trajectories it was fitted on (a list of distinct integers)")
    if split not in ("train", "validation", "test") or any(t not in spec.split_range(split) for t in ids):
        raise SystemExit(f"{what}: its trajectories are not all in the split it declares ({split})")
    return ids


def identical(row, modes=None):
    """{mode: the mode's commanded actions equal the executed ones over the window} for `modes` (default: swap, zero and
    negate, action_check.CHECK_ALTERNATIVES; tools/state_baseline.py passes ALTERNATIVES). negate equals real only
    where every action is zero."""
    from po_jepa.runtime import action_check
    modes = action_check.CHECK_ALTERNATIVES if modes is None else modes
    return {m: row["actions"][m] == row["actions"]["real"] for m in modes}


# ---------------------------------------------------------------- run

def _load_probe(path, split, keys, encode_report_sha256):
    """A probe that declares a fit on this cache (encode_report_sha256 of --features), on trajectories of another
    split, disjoint from the evaluated ones. This checks the probe's own record (ids must be integers of the declared
    split); it cannot prove what a hand-edited probe was really fitted on. The provenance is the command that wrote it
    (`probe`, or state_baseline.py fit)."""
    from po_jepa import datasets
    from po_jepa.runtime import state_readout
    spec = datasets.active()
    try:
        probe, meta = state_readout.load(path, dataset_tag=spec.tag, system=spec.system)
    except ValueError as error:
        raise SystemExit(f"--probe cannot be read ({error})")
    declared = meta.get("split")
    fitted = fit_ids(meta.get("trajectories"), declared, "--probe")
    identity = meta.get("cache_identity")
    if not isinstance(identity, dict) or identity.get("encode_report_sha256") != encode_report_sha256:
        raise SystemExit("--probe was not fitted on the cache given as --features (another encode report)")
    evaluated = {k[0] for k in keys}
    if set(fitted) & evaluated or declared == split:
        raise SystemExit(f"--probe was fitted on {declared} trajectories that are evaluated here: use a probe "
                         "fitted on another split (state_baseline.py fit writes a train-split probe)")
    return probe, meta


def training_state(job_dir, job, condition, registration=None):
    """("complete" | "failed" | "unfinished", training root) of the training a job's checkpoint comes from:
    v7jobs.linked_training_state, the same resolver load_for_evaluation uses (Codex ACTS1 P1), so this tool and the
    checkpoint loader never disagree on where a training ends; the linked jobs' condition and preregistration are
    checked on the way (the preregistration only when a link is followed). identity has no training.
    registration: the preregistration the links must match, a dict or a zero-argument function; default the current
    code's (v7jobs.evaluation_registration). A --cross-version read passes the job's own preregistration.json instead:
    an older version's chain is consistent with itself, not with the current code (Codex ACTS1-fix1 P2)."""
    from po_jepa.runtime import v7jobs, workflow
    if condition == "identity":
        return "complete", None
    try:
        return v7jobs.linked_training_state(Path(job_dir), job, condition,
                                            v7jobs.evaluation_registration if registration is None else registration, workflow.read)
    except (ValueError, OSError) as error:
        raise SystemExit(f"{job_dir}: {error}")


def diverged(failure) -> bool:
    """Is a training FAILED.json record (comparison.run_prepared_condition) a divergence, i.e. a stop on a non-finite
    value inside training? Read from the record alone (Stage 1 preregistration, note 5 item 27): error_type is
    ValueError, at least one update had completed (completed_updates >= 1: a failure in the first update is a set-up,
    data or initialisation problem and goes back to a person) and the message names finiteness: every finiteness stop
    of the training step, the losses, the model's forward and the validation says "nonfinite", "must be finite" or
    "must remain finite" (tests/test_acts1_stage1_action_check.py pins the list). Anything else (out of memory, a
    missing file, an interrupted process) is not a divergence."""
    return (isinstance(failure, dict) and failure.get("error_type") == DIVERGENCE_ERROR_TYPE
            and type(failure.get("completed_updates")) is int and failure["completed_updates"] >= 1
            and isinstance(failure.get("error"), str) and DIVERGENCE_WORD in failure["error"].lower())


def failure_status(failure):
    """STATUS_TOO_WEAK, STATUS_DIVERGED or None (any other failure) for a training FAILED.json record."""
    if isinstance(failure, dict) and failure.get("error_type") == TOO_WEAK_ERROR_TYPE:
        return STATUS_TOO_WEAK
    return STATUS_DIVERGED if diverged(failure) else None


NOTES = {STATUS_DIVERGED: "the training stopped on a non-finite value and has no selected checkpoint",
         STATUS_TOO_WEAK: "the training was stopped by its early consistency-share check and has no selected checkpoint"}


def manifest_precheck(root=ROOT):
    """sha256 of MANIFEST.json after every listed file was hashed against it, in plain Python (no po_jepa import), so
    that it can run before job.json, a fit or a truth file is read (Codex ACTS1 P2). workflow.verify_bundle repeats the
    check after the import (delivery_manifest) and must give the same digest."""
    manifest = json.loads((Path(root)/"MANIFEST.json").read_text())
    for name, digest in manifest["files_sha256"].items():
        path = (Path(root)/name).resolve()
        if not path.is_relative_to(Path(root).resolve()) or not path.is_file() or _file_sha(path) != digest:
            raise SystemExit(f"delivery check failed (delivery source changed: {name}); nothing read, nothing written")
    return _file_sha(Path(root)/"MANIFEST.json")


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def delivery_manifest(precheck=None):
    """sha256 of the verified MANIFEST.json (workflow.verify_bundle: every listed source file checked first). Recorded in
    every report run writes, so a judgement can take the report as a formal input (Stage 1 preregistration item 30 (c)(d)).
    precheck: manifest_precheck()'s digest, taken before job.json was read; the two must agree."""
    from po_jepa.runtime import workflow
    try:
        digest = workflow.verify_bundle()
    except ValueError as error:
        raise SystemExit(f"delivery check failed ({error}); nothing written")
    if precheck is not None and digest != precheck:
        raise SystemExit("delivery check failed (MANIFEST.json changed during the run); nothing written")
    return digest


def stopped_report(a, job_dir, job, root, manifest):
    """The status report of a training that diverged or was stopped by the consistency-share check (module docstring):
    no checkpoint is read, no window evaluated. Any other failure record: nothing written, exit EXIT_FAILED_OTHER."""
    path = root/"FAILED.json"
    failure = json.loads(path.read_text())
    if not isinstance(failure, dict) or failure.get("condition") != job["condition"]:
        raise SystemExit(f"{path} is not the failure record of a {job['condition']} training")
    status = failure_status(failure)
    if status is None:
        print(f"{path}: the training failed ({failure.get('error_type')}: {failure.get('error')}; "
              f"{failure.get('completed_updates')} completed updates), neither a divergence nor the consistency-share "
              "stop. Find the cause and rerun the training; nothing written.", file=sys.stderr)
        raise SystemExit(EXIT_FAILED_OTHER)
    return dict(kind="action_check", status=status, dataset=job["dataset"], split=a.split, limit=a.limit,
                job_dir=str(job_dir), condition=job["condition"], seed=job["seed"], updates=job["updates"],
                variant=job.get("variant") or {}, delivery_manifest_sha256=manifest, best=None, overall=None, by_duration=None, screen=None,
                screen_by_duration=None, rows=[],
                failure=dict(error_type=failure["error_type"], error=failure.get("error"),
                             completed_updates=failure.get("completed_updates"), attempted_update=failure.get("attempted_update"),
                             file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                note=f"{NOTES[status]}: relative_shift:swap (r_col) is not defined for this run and no other checkpoint "
                     "is read (Stage 1 preregistration section 7, note 4 item 20, note 5 item 27)",
                scientific_conclusions_verified=False)


def _load_job(a, job_dir, job, device):
    """(model, loss, selected, registration fields) as tools/truncation_check.py reads a job."""
    from po_jepa import datasets
    from po_jepa.runtime import comparison, v7jobs
    base = datasets.active()
    scene, _, count = job["dataset"].rpartition("-")
    if base.tag != datasets.parse(f"{scene}:{count}").tag:
        raise SystemExit(f"active dataset {base.tag} differs from the job's {job['dataset']}")
    if job.get("kind"):
        raise SystemExit(f"{job_dir} is a {job['kind']} job; a run.py run directory is needed")
    _refuse_sampling(base)
    if not a.cross_version:
        model, loss, selected, registration = v7jobs.load_for_evaluation(
            job["condition"], None if job["condition"] == "identity" else job_dir, device)
        return model, loss, selected, dict(registration_sha256=_sha(registration))
    from po_jepa.runtime.addon import v7load
    model, loss = comparison.build_condition(job["condition"], device)
    try:
        record = v7load.load_v7_selected(job_dir, job["condition"], model, loss_config=loss, features=a.features, device=device)
    except ValueError as error:
        raise SystemExit(f"{job_dir}: cross-version checkpoint read failed ({error})")
    best = record["best"]
    selected = None if best is None else dict(step=best["step"], checkpoint_sha256=best["checkpoint_sha256"])
    return model, loss, selected, dict(registration_sha256=None, cross_version=record)


def _stored_evaluation(job_dir, condition, dataset=None):
    """{(trajectory, start, T): (future_jepa_distance, delta_act)} of the job's own test evaluation, grid 16, if present.
    dataset: a mixture job's rows of that dataset only (P2)."""
    folder = Path(job_dir)/"evaluation"/condition/"rows"
    if not folder.is_dir():
        return None
    out = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        q = row["query"]
        if q["kind"] == "point" and row["status"] == "ok" and q["grid_size"] == 16 and q.get("dataset") == dataset:
            out[(q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]))] = \
                (row["values"]["future_jepa_distance"], row["values"]["delta_act"])
    return out


def evaluation_check(rows, stored):
    """This run's error:main against the job's stored future_jepa_distance (same windows, same call): how many of the
    windows the stored evaluation covers, the largest |difference| and whether it is within FUTURE_TOLERANCE on all of
    them. (The stored delta_act is not compared: it swaps the donor's path with the donor's own segmentation.)"""
    if not stored:
        return None
    shared = [(r, stored[key]) for r in rows if (key := (r["trajectory_id"], r["start_tick"], r["duration_cycles"])) in stored]
    worst = max((abs(r["values"]["error:main"]-s[0]) for r, s in shared), default=None)
    return dict(windows=len(rows), compared=len(shared), max_abs_future_difference=worst, tolerance=FUTURE_TOLERANCE,
                agrees=bool(shared) and len(shared) == len(rows) and worst <= FUTURE_TOLERANCE)


def evaluate(model, loss, features, split, truth, probe, device):
    """rows for every truth window; restores the model's modes and checks its parameters and buffers are untouched."""
    import numpy as np
    from po_jepa.runtime import action_check, evaluation
    modes = {m: m.training for m in model.modules()}
    state = evaluation._state_identity(model)
    rows = []
    try:
        model.eval()
        feature_only = truth.get("kind") == WINDOWS_KIND
        for row in truth["windows"]:
            key = (row["trajectory_id"], row["start_tick"], row["duration_cycles"])
            window = action_check.load_window(features, split, key, device)
            donor = action_check.load_window(features, split, (row["donor_id"], *key[1:]), device)
            controls, aligned = action_check.mode_controls(window, donor)
            if feature_only:             # P2: no simulator truth; the windows are still bound to this cache
                if (window.provenance["actual_manifest_sha256"] != row["manifest_sha256"]
                        or donor.provenance["actual_manifest_sha256"] != row["donor_manifest_sha256"]):
                    raise SystemExit(f"trajectory {row['trajectory_id']}: manifest differs from the approved cache")
                values = action_check.model_window(model, loss, window, controls, None, None, probe)
                same = aligned_identical(aligned)
            else:
                check_window(row, window, donor, aligned)
                values = action_check.model_window(model, loss, window, controls, row["y_start"],
                                                   {m: np.asarray(row["y"][m]) for m in action_check.CHECK_MODES}, probe)
                same = identical(row)
            rows.append(dict(trajectory_id=key[0], donor_id=row["donor_id"], start_tick=key[1], duration_cycles=key[2],
                             identical=same, values=values,
                             segments=dict(main=int(controls[action_check.MAIN].n_segments[0]),
                                           common=int(controls["real"].n_segments[0]),
                                           canonical=int(controls[action_check.CANONICAL].n_segments[0]))))
    finally:
        for module, flag in modes.items():
            module.training = flag
    if evaluation._state_identity(model) != state:
        raise RuntimeError("action check changed parameters, gradients or buffers")
    return rows


def table(groups, units):
    """Plain-text per-duration table for the console."""
    lines = ["T  windows  identity  gain main/real/canonical (canonical-main)   err real/swap/zero/negate   "
             "rel.delta swap/zero/negate   shift swap/zero/negate/main/canonical (of identity)   "
             f"action effect rms swap/zero/negate [{units}]   readout rms real/swap/zero/negate   "
             "response explained (gain) swap, zero, negate   screen"]
    f = lambda v, n=3: "-" if v is None else f"{v:.{n}g}"
    for t, s in groups["by_duration"].items():
        if not s:
            continue
        lines.append(f"{t:>2} {s['windows']:>7}  {f(s['identity'], 4)}  {f(s['gain:main'])}/{f(s['gain:real'])}/"
                     f"{f(s.get('gain:canonical'))} ({f(s.get('gain_delta:canonical'))})"
                     f"   {f(s['error:real'], 4)}/{f(s['error:swap'], 4)}/{f(s['error:zero'], 4)}/{f(s.get('error:negate'), 4)}"
                     f"   {f(s['relative_delta:swap'])}/{f(s['relative_delta:zero'])}/{f(s.get('relative_delta:negate'))}"
                     f"   {f(s['relative_shift:swap'])}/{f(s['relative_shift:zero'])}/{f(s.get('relative_shift:negate'))}/"
                     f"{f(s['relative_shift:main'])}/{f(s.get('relative_shift:canonical'))}"
                     f"   {f(s.get('cf_true_rms:swap'))}/{f(s.get('cf_true_rms:zero'))}/{f(s.get('cf_true_rms:negate'))}"
                     f"   {f(s.get('readout_rms:real'))}/{f(s.get('readout_rms:swap'))}/{f(s.get('readout_rms:zero'))}/"
                     f"{f(s.get('readout_rms:negate'))}"
                     f"   {f(s.get('response_explained:swap'))} ({f(s.get('response_gain:swap'))}), "
                     f"{f(s.get('response_explained:zero'))} ({f(s.get('response_gain:zero'))}), "
                     f"{f(s.get('response_explained:negate'))} ({f(s.get('response_gain:negate'))})"
                     f"   [{groups['screen_by_duration'][t]['flag']}]")
    return "\n".join(lines)


def console_lines(tag, split, condition, count, groups, output, check, with_check):
    """The lines `run` prints after the report is written. Undefined summary values (None, e.g. a zero identity
    distance) print as '-': nothing here may raise, the report is already on disk."""
    from po_jepa.runtime import action_check
    n, o = action_check.number, groups["overall"]
    lines = [f"{tag} {split} {condition}: {count} windows; screen: {groups['screen']['flag']} ({groups['screen']['reason']}) -> {output}",
             f"real, swap, zero and negate are on the common segmentation ({n(o.get('segments_mean:common'))} segments per window on "
             f"average; the main evaluation's own has {n(o.get('segments_mean:main'))}): the re-segmentation alone moves the "
             f"prediction by {n(o.get('relative_shift:main'))} of the identity distance",
             f"canonical = the training feed (the window's own segments, no split at T/2: {n(o.get('segments_mean:canonical'))} "
             f"segments per window against main's {n(o.get('segments_mean:main'))}): gain canonical - main = "
             f"{n(o.get('gain_delta:canonical'))} (se {n(o.get('gain_delta_se:canonical'))}); per duration "
             + ", ".join(f"T={t}: {n(s.get('gain_delta:canonical'))}" for t, s in groups["by_duration"].items() if s)]
    if with_check:
        lines.append("stored main evaluation: " + ("not found, nothing compared" if check is None else
                     f"{check['compared']} of {check['windows']} windows compared, max |error:main - future_jepa_distance| = "
                     f"{check['max_abs_future_difference']}: "
                     f"{'OK' if check['agrees'] else 'DIFFERS OR INCOMPLETE (look at this before using the numbers)'}"))
    return lines


ACTION_ALIGNMENT = ("real, swap, zero and negate on the common refinement of the window's and the donor's segments (more "
                    "segments than the model was trained with: segments_mean:common against segments_mean:main), split at "
                    "T/2; main = the window's own segmentation split at T/2 (the main evaluation's call); canonical = the "
                    "window's own segmentation without the split (what matched_transformer gets in training, AUDIT1 #1: "
                    "gain_delta:canonical)")


def probe_record(path, meta):
    """The probe fields of a run report (also used by tools/reference_predictors.py action-check)."""
    return dict(path=str(path), kind=meta["fit"]["kind"], split=meta.get("split"), weight_sha256=meta["weight_sha256"],
                cv_r2=meta["fit"]["cv_r2"], cv_rmse=meta["fit"].get("cv_rmse"),
                probe_json_sha256=hashlib.sha256((Path(path)/"probe.json").read_bytes()).hexdigest(),
                cache_identity=meta["cache_identity"])


def cmd_run(a, job_dir, job, precheck=None):
    import torch
    from po_jepa import datasets
    from po_jepa.runtime import action_check, v7jobs
    if a.ac_checkpoint:
        os.environ["PO_JEPA_AC_CHECKPOINT"] = str(a.ac_checkpoint.resolve())
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    device = torch.device(a.device)
    started = time.perf_counter()
    if job.get("kind"):
        raise SystemExit(f"{job_dir} is a {job['kind']} job; a run.py run directory is needed")
    manifest = delivery_manifest(precheck)
    own = None
    if a.cross_version:                    # an older version's chain: its links must match the job's own preregistration
        from po_jepa.runtime import workflow
        own = lambda: workflow.read(Path(job_dir)/"preregistration.json")
    state, root = training_state(job_dir, job, job["condition"], own)
    if state == "unfinished":
        print(f"{root}: the training is not finished (no COMPLETE.json, no FAILED.json): resume it, then run this again. "
              "Nothing written.", file=sys.stderr)
        raise SystemExit(EXIT_UNFINISHED)
    if state == "failed":
        # the job and every linked job must be the training this call describes (condition, dataset, seed,
        # preregistration), as load_for_evaluation checks before it reads a checkpoint (Codex ACTS1 P1)
        from po_jepa.runtime import v7jobs
        try:
            checked = v7jobs.stopped_training(job["condition"], job_dir, None if own is None else own())
        except (ValueError, OSError) as error:
            raise SystemExit(f"{job_dir}: {error}; nothing written")
        if checked[0] != state or Path(checked[1]).resolve() != Path(root).resolve():
            raise SystemExit(f"{job_dir}: training state changed during the run ({checked}); nothing written")
        report = stopped_report(a, job_dir, job, root, manifest)
        _write(a.output, report)
        print(f"{job['dataset']} {a.split} {job['condition']}: status {report['status']} ({report['failure']['error']!r} after "
              f"{report['failure']['completed_updates']} completed updates); no checkpoint, relative_shift:swap not defined "
              f"-> {a.output}")
        return report
    model, loss, selected, registration = _load_job(a, job_dir, job, device)
    with _dataset_scope(a, job) as features:
        return _run_checked(a, job_dir, job, manifest, model, loss, selected, registration, features, device, started)


@contextmanager
def _dataset_scope(a, job):
    """P2: a job trained on a mixture is checked on one of its datasets (--dataset): its windows, splits and cache
    (<features>/<dataset tag>) inside datasets.scoped; any other job reads --features as before."""
    from po_jepa import datasets
    from po_jepa.runtime import data
    mixture = datasets.mixture()
    if mixture is None:
        if a.dataset is not None:
            raise SystemExit("--dataset is only for jobs trained on a mixture (job.json has a mixture key)")
        yield a.features
        return
    names = [c.system for c in mixture.components]
    if a.dataset not in names:
        raise SystemExit(f"{job.get('mixture')}: give --dataset, one of {names}")
    spec = mixture.components[names.index(a.dataset)]
    with datasets.scoped(spec):
        yield data.features_root(a.features, spec)


def scene_groups(rows, features):
    """P2: per-scene summaries for a multi-scene generator (scene label from each trajectory's encoded manifest,
    datasets._scene_label); None for a one-scene dataset."""
    from po_jepa import datasets
    from po_jepa.runtime import action_check
    spec = datasets.active()
    try:
        labels = {t: datasets._scene_label(Path(features), spec, t) for t in sorted({r["trajectory_id"] for r in rows})}
    except ValueError:
        return None                     # no generator_scene_id: a one-scene generator
    if any(v is None for v in labels.values()):
        raise SystemExit("a checked trajectory has no encoded manifest")
    scenes = sorted(set(labels.values()))
    return {sc: action_check.summarize([r for r in rows if labels[r["trajectory_id"]] == sc]) for sc in scenes}


def _run_checked(a, job_dir, job, manifest, model, loss, selected, registration, features, device, started):
    from po_jepa import datasets
    from po_jepa.runtime import action_check, v7jobs
    base = datasets.active()
    truth = (feature_windows(features, a.split, a.limit) if a.truth is None
             else load_truth(a.truth, a.split, features, a.limit))
    keys = limited_keys(a.split, a.limit)
    probe = meta = None
    if a.probe is not None:
        probe, meta = _load_probe(a.probe, a.split, keys, truth["cache_identity"]["encode_report_sha256"])
        probe = probe.to(device)
    rows = evaluate(model, loss, features, a.split, truth, probe, device)
    groups = action_check.report_groups(rows)
    mixture = datasets.mixture()
    extra = {} if mixture is None else dict(mixture=mixture.name, by_scene=scene_groups(rows, features))
    if a.truth is None:
        extra["truth"] = "none: feature keys only (v1.4 registered dataset without a simulator truth)"
    report = dict(kind="action_check", status=STATUS_OK, dataset=base.tag, split=a.split, limit=a.limit, units=truth["units"],
                  **extra,
                  job_dir=str(job_dir), condition=job["condition"], seed=job["seed"], updates=job["updates"],
                  variant=job.get("variant") or {}, delivery_manifest_sha256=manifest,
                  best=None if selected is None else dict(step=selected["step"], checkpoint_sha256=selected.get("checkpoint_sha256")),
                  **registration,
                  truth_sha256=None if a.truth is None else hashlib.sha256(a.truth.read_bytes()).hexdigest(),
                  probe=None if meta is None else probe_record(a.probe, meta),
                  readout_note=None if meta is None else action_check.READOUT_NOTE,
                  action_alignment=ACTION_ALIGNMENT,
                  negate_bounds=truth.get("negate_bounds"),
                  **groups,
                  evaluation_check=evaluation_check(rows, _stored_evaluation(job_dir, job["condition"],
                                                                             base.tag if mixture is not None else None))
                  if a.split == "test" else None,
                  rows=rows, device=str(device), seconds=round(time.perf_counter()-started, 1),
                  scientific_conclusions_verified=False)
    v7jobs.verify_evaluation_sources()   # prereg item 31(a): every loaded training (cross-version too) matches the bytes read
    _write(a.output, report)
    print("\n".join(console_lines(base.tag, a.split, job["condition"], len(rows), groups, a.output,
                                  report["evaluation_check"], a.split == "test")))
    print(table(groups, truth["units"]))
    return report


def main(argv=None):
    a = _parse(argv)
    sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tools"))
    # the dataset environment must be set before po_jepa is imported for the first time (datasets reads it once)
    job_dir = job = precheck = None
    if a.command == "run":
        precheck = manifest_precheck()               # before job.json is read (Codex ACTS1 P2)
    if a.command in ("truth", "probe"):
        os.environ["PO_JEPA_DATASET"] = f"{a.system}{'~'+a.variant if a.variant else ''}:{a.trajectories}"
    else:
        import plan_v7
        job_dir, job = plan_v7._job_env(a.job)
    from po_jepa import datasets
    # the same process may already have imported po_jepa (tests call main several times): follow this call's environment
    if datasets.active().tag != datasets.parse(os.environ["PO_JEPA_DATASET"]).tag:
        datasets._set_for_tests(datasets.parse(os.environ["PO_JEPA_DATASET"]))
    if a.command == "truth":
        cmd_truth(a)
    elif a.command == "probe":
        cmd_probe(a)
    else:
        cmd_run(a, job_dir, job, precheck)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""T1 shrinkage attribution, evaluation only (2026-12-15): does the consistency penalty shrink the predicted motion?

Plan: project folder unified-plan/unified-physics-operator/2026-12-15_unified-physics-operator-plan.md §2.1, §2.2 (c), §6 T1.
Pre-registration (written before any result): unified-plan/shrinkage-attribution/2026-12-15_T1-preregistration.md, copied to
docs/segments/T1.md. Nothing is trained.

Lemma 1 of the plan: scaling the predicted motion, Phi^a = I + a (Phi - I), scales the spatial commutation defect
R Phi_h - Phi_H R exactly by a in raw feature space (R linear), so its squared penalty scales by a^2 and pulls a towards 0;
the time-composition defect Phi_2t - Phi_t o Phi_t scales by a only to first order (Codex T1a P2-3: not exact, e.g. a
semigroup Phi_t = 2^t has zero defect and Phi^a a non-zero one), so for the time term the pull is a hypothesis, not a
lemma. The spatial term bites only where the coarse grid loses information (objects smaller than a coarse cell, the
double_well / van_der_pol ball: Gaussian sigma 8 px = half a token). T1 measures the motion ratio of trained jobs

  alpha = sum <LN P - LN Z_s, LN Z* - LN Z_s> / sum ||LN Z* - LN Z_s||^2

(per-token LayerNorm without affine, losses.jepa_distance's epsilon; identity = 0, perfect = 1, > 1 overshoot). It is the
projection of the LN feature change on the true change: below 1 means shrunk OR partly in another direction (negative:
against the true change); LN is not linear for finite changes. Read it with the motion ratio and the readout alpha.
summed over the registered test windows of one duration T and over the tokens of a distance bin, then averaged over
T = 1, 2, 4, 8 with equal weights (as the main score). P is the direct prediction exactly as evaluation.point_metrics calls
it (tools/claim_eval.py, the same call), Z_s the start frame, Z* the target frame.

  run      one trained job (evaluated with the code that trained it, --code) -> one JSON with per-window sums:
             feature level, per token-distance bin (near d < 2, mid 2 <= d < 4, far d >= 4 tokens to the ball, the bins of
             tools/claim_eval.py) and over all tokens: ip = sum <dP, dT>, et = sum ||dT||^2, ep = sum ||dP||^2;
             readout level (with --probe, the train-split pool4 probe of tools/action_check.py probe): the predicted
             displacement R(P) - R(Z_s), the probe's own displacement R(Z*) - R(Z_s), and the true ball displacement
             y_e - y_s (simulator), so alpha_phys = sum <R(P) - R(Z_s), y_e - y_s> / sum ||y_e - y_s||^2.
           Every window's jepa_distance(P, Z*) is checked against the job's stored grid-16 future_jepa_distance.
  compare  the arms of one dataset and seed (same windows) -> the pre-registered T1 checks, trajectory-bootstrap
           intervals of the differences and the attribution shares.

Displacement classes (descriptive): |y_e - y_s| / 16 px in tokens, still < 1 <= small < 2 <= large (2 tokens = one
coarse 8x8 cell).

Usage (a copy of this file and of tools/claim_eval.py kept together OUTSIDE the job's clone; --code imports that clone's
src and tools so the model is built by the code that trained it):
  python shrinkage_attribution.py run --code <clone>/po-jepa-full --job <job dir> --features <cache> --probe <probe dir> \
      --output <out.json> --device cuda:0
  python shrinkage_attribution.py compare --runs lf_nospace=<a.json> lf=<b.json> current=<c.json> [current_nocons=<d.json>] \
      [other=<e.json> ...] --output <t1.json>
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
KIND = "shrinkage_attribution"
DURATIONS = (1., 2., 4., 8.)
REGIONS = ("near", "mid", "far", "all")
PRIMARY_REGION = "near"
DISPLACEMENT_EDGES = (1., 2.)        # tokens
CLASSES = ("still", "small", "large")
STORED_TOLERANCE = 1e-5             # absolute, as tools/claim_eval.py
ROUNDING = 1e-9                     # ">=" thresholds are met at equality (float rounding of the sums)
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261215
# pre-registered roles of compare (T1.md §2)
ROLE_LF_NOSPACE, ROLE_LF, ROLE_CURRENT, ROLE_CURRENT_NOCONS = "lf_nospace", "lf", "current", "current_nocons"
ROLE_ARMS = {ROLE_LF_NOSPACE: ("po_jepa_no_consistency", "lf"), ROLE_LF: ("po_jepa_full", "lf"),
             ROLE_CURRENT: ("po_jepa_full", "be"), ROLE_CURRENT_NOCONS: ("po_jepa_no_consistency", "be")}
# pre-registered reading of the attribution share (T1.md §3; descriptive, not a pass line of the plan)
SHARE_MAIN, SHARE_MINOR = .5, .2


def _claim_eval():
    """tools/claim_eval.py from this file's own directory (never from --code: old clones do not have it)."""
    spec = importlib.util.spec_from_file_location("claim_eval_for_t1", HERE/"claim_eval.py")
    if spec is None or not (HERE/"claim_eval.py").is_file():
        raise SystemExit(f"claim_eval.py must sit next to this file ({HERE})")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--job", type=Path, required=True, help="run.py run output directory")
    r.add_argument("--features", type=Path, required=True, help="main-experiment cache of the job's base scene (33 frames)")
    r.add_argument("--probe", type=Path, help="train-split pool4 probe directory (tools/action_check.py probe)")
    r.add_argument("--output", type=Path, required=True, help="result JSON (must not exist)")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--limit", type=int, default=None, help="only the first N test trajectories (quick look, no checks)")
    r.add_argument("--code", type=Path, default=ROOT, help="po-jepa-full of the clone that trained the job")
    r.add_argument("--cross-version", action="store_true",
                   help="the job was trained on another machine whose native provenance (e.g. the Python patch version) "
                        "differs: read the selected checkpoint with addon.v7load as tools/action_check.py --cross-version "
                        "does (checkpoint SHA, selection, budget, model and loss snapshot, data provenance are still "
                        "checked; the pre-registration SHA is not recorded, and the source SHAs are recorded but not compared with the current source: confirm the --code clone's source identity separately). The per-window stored check still "
                        "applies; it ties the distance, not the prediction tensor, to the job's own evaluation.")
    c = sub.add_parser("compare")
    c.add_argument("--runs", nargs="+", required=True, help="name=path of `run` outputs; roles: lf_nospace, lf, current, "
                                                             "current_nocons (other names are reported, not judged)")
    c.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.command == "run" and a.limit is not None and a.limit < 2:
        p.error("--limit must be at least 2")
    return a


def _write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


# ---------------------------------------------------------------- per window

def layer_norm(z, config):
    """Per-token LayerNorm without affine with losses.jepa_distance's epsilon ([1, N, E] -> [N, E]), computed in float64:
    alpha takes differences of LN features whose changes can be small against float32 rounding."""
    import torch.nn.functional as F
    return F.layer_norm(z[0].double(), (z.shape[-1],), eps=float(config.layer_norm_epsilon))


def motion_sums(start, prediction, target, masks, config):
    """{region: dict(ip, et, ep)} of one window: ip = sum <LN P - LN Z_s, LN Z* - LN Z_s>, et = sum ||LN Z* - LN Z_s||^2,
    ep = sum ||LN P - LN Z_s||^2 over the tokens of each distance bin and over all tokens."""
    ln0 = layer_norm(start, config)
    dp, dt = layer_norm(prediction, config)-ln0, layer_norm(target, config)-ln0
    ip, et, ep = (dp*dt).sum(-1).cpu().numpy(), (dt*dt).sum(-1).cpu().numpy(), (dp*dp).sum(-1).cpu().numpy()
    out = {}
    for region in REGIONS:
        m = slice(None) if region == "all" else masks[region]
        out[region] = dict(ip=float(ip[m].sum()), et=float(et[m].sum()), ep=float(ep[m].sum()))
    return out


def displacement_class(y_start, y_end):
    import numpy as np
    d = float(np.linalg.norm(np.asarray(y_end, dtype=np.float64)-np.asarray(y_start, dtype=np.float64)))/16.
    lo, hi = DISPLACEMENT_EDGES
    return d, "still" if d < lo else "small" if d < hi else "large"


def evaluate_window(ce, model, config, window, y, start, duration, probe):
    import numpy as np
    import torch
    from po_jepa.runtime import action_check, comparison
    x = window.inputs
    raw, target = x.raw_z, window.target.raw_z
    direct = model(raw, action_check.direct_controls(x.controls, x.duration), x.duration, x.grid)
    if not torch.isfinite(direct).all():
        raise RuntimeError("non-finite prediction")
    masks = ce.bin_masks(ce.token_distance(y[start], y[start+duration]))
    distance, cls = displacement_class(y[start], y[start+duration])
    row = dict(motion=motion_sums(raw, direct, target, masks, config), displacement_tokens=distance, displacement_class=cls,
               jepa_distance=float(comparison.jepa_distance(direct, target, config=config).per_sample[0]))
    if probe is not None:
        read = probe(torch.cat([direct, raw, target]))
        r_hat, r_0, r_star = (np.asarray(read[i], dtype=np.float64) for i in range(3))
        true = np.asarray(y[start+duration], dtype=np.float64)-np.asarray(y[start], dtype=np.float64)
        row["readout"] = dict(predicted=(r_hat-r_0).tolist(), probe_floor=(r_star-r_0).tolist(), true=true.tolist())
    return row


# ---------------------------------------------------------------- summaries

def _ratio(num, den):
    return None if den <= 0 else num/den


def alpha_feature(rows, region):
    """(alpha, motion ratio sqrt(ep/et)) of the rows for one region."""
    ip = math.fsum(r["motion"][region]["ip"] for r in rows)
    et = math.fsum(r["motion"][region]["et"] for r in rows)
    ep = math.fsum(r["motion"][region]["ep"] for r in rows)
    ratio = _ratio(ep, et)
    return _ratio(ip, et), None if ratio is None else math.sqrt(ratio)


def alpha_readout(rows, which="predicted"):
    import numpy as np
    rs = [r for r in rows if "readout" in r]
    if not rs:
        return None
    num = math.fsum(float(np.dot(r["readout"][which], r["readout"]["true"])) for r in rs)
    den = math.fsum(float(np.dot(r["readout"]["true"], r["readout"]["true"])) for r in rs)
    return _ratio(num, den)


def _mean(xs):
    return None if not xs or any(x is None for x in xs) else float(sum(xs)/len(xs))


def summarize(rows):
    """Per T and the mean over T: alpha per region, per displacement class x region, readout alpha."""
    by_t = {}
    for t in DURATIONS:
        rs = [r for r in rows if r["duration_cycles"] == t]
        if not rs:
            continue
        entry = dict(windows=len(rs), alpha={}, motion_ratio={}, by_class={})
        for region in REGIONS:
            entry["alpha"][region], entry["motion_ratio"][region] = alpha_feature(rs, region)
        for cls in CLASSES:
            sub = [r for r in rs if r["displacement_class"] == cls]
            entry["by_class"][cls] = dict(windows=len(sub), alpha={g: alpha_feature(sub, g)[0] for g in REGIONS} if sub else None,
                                          alpha_readout=alpha_readout(sub) if sub else None)
        entry["alpha_readout"] = alpha_readout(rs)
        entry["alpha_readout_probe_floor"] = alpha_readout(rs, "probe_floor")
        by_t[f"{t:g}"] = entry
    times = list(by_t)
    overall = dict(alpha={g: _mean([by_t[t]["alpha"][g] for t in times]) for g in REGIONS},
                   motion_ratio={g: _mean([by_t[t]["motion_ratio"][g] for t in times]) for g in REGIONS},
                   alpha_readout=_mean([by_t[t]["alpha_readout"] for t in times]),
                   alpha_readout_probe_floor=_mean([by_t[t]["alpha_readout_probe_floor"] for t in times]))
    return dict(by_duration=by_t, overall=overall)


def _window_key(tid, start, t):
    return [int(tid), int(start), float(t)]


def registered_windows(keys):
    """Count and sha256 of the registered test windows (T in DURATIONS), sorted; compare checks the rows against it."""
    listed = sorted(_window_key(*k) for k in keys)
    return dict(windows=len(listed), sha256=hashlib.sha256(json.dumps(listed).encode()).hexdigest())


def coverage_problem(report):
    """None when the rows are exactly the registered windows (each once, every T of DURATIONS); else the reason (Codex
    T1a P2-2: arms that share a gap would otherwise pass the same-windows check)."""
    reg = report.get("registered")
    if not reg:
        return "no registered-window record"
    rows = [_window_key(r["trajectory_id"], r["start_tick"], r["duration_cycles"]) for r in report["rows"]]
    if len(set(map(tuple, rows))) != len(rows):
        return "duplicate windows"
    if registered_windows([tuple(k) for k in rows]) != reg:
        return f"{len(rows)} windows, not the {reg['windows']} registered ones"
    if sorted(report["by_duration"]) != sorted(f"{t:g}" for t in DURATIONS):
        return "not every duration T = 1, 2, 4, 8"
    return None


def stored_check(rows, stored):
    diffs = []
    for r in rows:
        v = stored.get((r["trajectory_id"], r["start_tick"], r["duration_cycles"], 16))
        if v is not None and "future_jepa_distance" in v:
            diffs.append(abs(r["jepa_distance"]-v["future_jepa_distance"]))
    worst = max(diffs, default=None)
    return dict(compared=len(diffs), windows=len(rows), max_abs_difference=worst, tolerance=STORED_TOLERANCE,
                agrees=len(diffs) == len(rows) and worst is not None and worst <= STORED_TOLERANCE)


# ---------------------------------------------------------------- run

def cmd_run(a, job_dir, job, ce):
    import torch
    from po_jepa import datasets, systems
    from po_jepa.runtime import data, evaluation
    from po_jepa.runtime import action_check as runtime_action_check
    import action_check as tool
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    spec = datasets.active()
    tool._refuse_sampling(spec)
    if spec.system not in ce.SYSTEMS:
        raise SystemExit(f"{spec.system}: the ball position is defined only for {ce.SYSTEMS}")
    started = time.perf_counter()
    device = torch.device(a.device)
    a.cross_version = bool(a.cross_version)    # T1-fix2: jobs from the 3070/4060 (another Python patch version)
    model, loss, selected, registration = tool._load_job(a, job_dir, job, device)
    approved = data.approved_cache_metadata(a.features, splits=("test",))
    keys = [k for k in tool.limited_keys("test", a.limit) if float(k[2]) in DURATIONS]
    registered = registered_windows([k for k in tool.limited_keys("test", None) if float(k[2]) in DURATIONS])
    probe = meta = None
    if a.probe is not None:
        probe, meta = tool._load_probe(a.probe, "test", keys, approved["encode_report_sha256"])
        expected = tool.train_subset(ce.PROBE_TRAJECTORIES)
        if meta.get("split") != "train" or meta["fit"]["kind"] != ce.PROBE_KIND or meta.get("trajectories") != expected:
            raise SystemExit(f"--probe is not the pre-registered probe (train split, kind {ce.PROBE_KIND}, the "
                             f"{ce.PROBE_TRAJECTORIES} evenly spaced train trajectories of tools/action_check.py probe)")
        probe = probe.to(device)
    system, params = systems.get(), dict(spec.knobs.params)
    rows, y, current = [], None, None
    modes = {m: m.training for m in model.modules()}
    state = evaluation._state_identity(model)
    try:
        model.eval()
        with torch.no_grad():
            for tid, start, t in keys:
                if tid != current:
                    y, current = ce.window_states(system, a.features, tid, approved, params), tid
                window = runtime_action_check.load_window(a.features, "test", (tid, start, t), device)
                row = evaluate_window(ce, model, loss, window, y, int(start), int(t), probe)
                rows.append(dict(trajectory_id=tid, start_tick=start, duration_cycles=float(t),
                                 ball=dict(start=[float(v) for v in y[start]], end=[float(v) for v in y[start+int(t)]]), **row))
    finally:
        for module, flag in modes.items():
            module.training = flag
    if evaluation._state_identity(model) != state:
        raise RuntimeError("T1 evaluation changed parameters, gradients or buffers")
    check = stored_check(rows, ce.stored_rows(job_dir, job["condition"]))
    variant = job.get("variant") or {}
    report = dict(kind=KIND, dataset=spec.tag, split="test", limit=a.limit, job_dir=str(job_dir), condition=job["condition"],
                  structure=variant.get("structure", "be") if isinstance(variant, dict) else "be",
                  seed=job["seed"], updates=job["updates"], variant=variant,
                  best=None if selected is None else dict(step=selected["step"], checkpoint_sha256=selected.get("checkpoint_sha256")),
                  **registration, cache_identity=dict(encode_report_sha256=approved["encode_report_sha256"]),
                  probe=None if meta is None else tool.probe_record(a.probe, meta),
                  bins=dict(edges_tokens=list(ce.EDGES), regions=list(REGIONS),
                            displacement_edges_tokens=list(DISPLACEMENT_EDGES), classes=list(CLASSES)),
                  loaded_cross_version=a.cross_version, stored_check=check, registered=registered, **summarize(rows), rows=rows,
                  device=str(device), seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
    _write(a.output, report)
    o = report["overall"]
    print(f"{spec.tag} {job['condition']}: {len(rows)} windows -> {a.output}")
    print(f"stored evaluation check: {'OK' if check['agrees'] else 'DIFFERS OR INCOMPLETE (do not use these numbers)'} "
          f"{check['compared']}/{check['windows']} max {check['max_abs_difference']}")
    print("alpha " + ", ".join(f"{g} {o['alpha'][g]}" for g in REGIONS) + f", readout {o['alpha_readout']}")
    return report


# ---------------------------------------------------------------- compare

def _same_windows(reports):
    first = next(iter(reports.values()))
    key = lambda r: [(w["trajectory_id"], w["start_tick"], w["duration_cycles"], w["ball"]) for w in r["rows"]]
    for name, r in reports.items():
        if r.get("kind") != KIND:
            raise SystemExit(f"{name} is not a {KIND} report")
        if (r["dataset"], r["cache_identity"], r["limit"], r["seed"]) != (first["dataset"], first["cache_identity"],
                                                                          first["limit"], first["seed"]):
            raise SystemExit(f"{name}: another dataset, cache, seed or --limit")
        if key(r) != key(first):
            raise SystemExit(f"{name}: other windows or ball positions")
        probe = lambda x: None if x["probe"] is None else (x["probe"]["weight_sha256"], x["probe"]["probe_json_sha256"])
        if probe(r) != probe(first):
            raise SystemExit(f"{name}: another state-readout probe (or none)")


def _normalized_variant(report):
    v = dict(report.get("variant") or {})
    v.pop("structure", None)
    return v


def arm_problem(reports):
    """None when the judged roles differ only in what the pre-registration contrasts (condition, structure); else the
    reason (Codex T1a P2-1): same training budget and the same variant apart from the structure key."""
    roles = [r for r in ROLE_ARMS if r in reports]
    if not roles:
        return None
    first = reports[roles[0]]
    for role in roles[1:]:
        r = reports[role]
        if r["updates"] != first["updates"]:
            return f"{role} trained {r['updates']} updates, {roles[0]} {first['updates']}"
        a, b = _normalized_variant(first), _normalized_variant(r)
        if a != b:
            keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            return f"{role} and {roles[0]} differ in variant keys {keys}"
    return None


def _sums_by_trajectory(report, region, readout=False):
    """{T: (ids [n], num [n], den [n])} per test trajectory (numpy arrays), feature level or readout level."""
    import numpy as np
    out = {}
    for t in report["by_duration"]:
        rs = [r for r in report["rows"] if f"{r['duration_cycles']:g}" == t]
        ids = sorted({r["trajectory_id"] for r in rs})
        index = {tid: i for i, tid in enumerate(ids)}
        num, den = np.zeros(len(ids)), np.zeros(len(ids))
        for r in rs:
            i = index[r["trajectory_id"]]
            if readout:
                num[i] += float(np.dot(r["readout"]["predicted"], r["readout"]["true"]))
                den[i] += float(np.dot(r["readout"]["true"], r["readout"]["true"]))
            else:
                num[i] += r["motion"][region]["ip"]; den[i] += r["motion"][region]["et"]
        out[t] = (ids, num, den)
    return out


def bootstrap_difference(a, b, region, readout=False, draws=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Mean-over-T alpha(a) - alpha(b) and its 95% percentile interval, resampling test trajectories (the same draw for
    both arms and for every T: trajectories are the independent units; seeds are not resampled)."""
    import numpy as np
    sa, sb = _sums_by_trajectory(a, region, readout), _sums_by_trajectory(b, region, readout)
    times = list(sa)
    ids = sa[times[0]][0]
    for t in times:
        if sa[t][0] != ids or sb[t][0] != ids:
            raise SystemExit("bootstrap needs the same test trajectories in every T and arm")
    point = float(np.mean([sa[t][1].sum()/sa[t][2].sum()-sb[t][1].sum()/sb[t][2].sum() for t in times]))
    rng = np.random.default_rng(seed)
    n = len(ids)
    counts = rng.multinomial(n, np.full(n, 1./n), size=draws).astype(np.float64)     # [draws, n]
    diffs = np.zeros(draws)
    for t in times:
        diffs += (counts@sa[t][1])/(counts@sa[t][2])-(counts@sb[t][1])/(counts@sb[t][2])
    diffs /= len(times)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(difference=point, ci95=[float(lo), float(hi)], excludes_zero=bool(lo > 0 or hi < 0),
                trajectories=n, draws=draws, seed=seed)


def attribution_share(alpha_without, alpha_with):
    """Share of the with-penalty arm's missing motion (1 - alpha_with) that removing the penalty gives back."""
    if alpha_with is None or alpha_without is None or alpha_with >= 1:
        return None
    return (alpha_without-alpha_with)/(1-alpha_with)


def _reading(share):
    if share is None:
        return "undefined (alpha of the penalised arm >= 1)"
    return ("penalty is the main cause of the missing motion" if share >= SHARE_MAIN else
            "penalty explains a minor part" if share < SHARE_MINOR else "penalty explains a sizeable part, not most")


def checks(reports):
    """The pre-registered T1 checks (T1.md §2-§3) for one dataset and seed."""
    for role in (ROLE_LF_NOSPACE, ROLE_LF, ROLE_CURRENT):
        if role not in reports:
            return dict(pending=f"no '{role}' run given")
    al = {n: r["overall"]["alpha"][PRIMARY_REGION] for n, r in reports.items()}
    nospace, lf, cur = al[ROLE_LF_NOSPACE], al[ROLE_LF], al[ROLE_CURRENT]
    first = nospace > lf                       # strict, as pre-registered (Codex T1a P3-1)
    second = lf >= cur-ROUNDING
    d1 = bootstrap_difference(reports[ROLE_LF_NOSPACE], reports[ROLE_LF], PRIMARY_REGION)
    d2 = bootstrap_difference(reports[ROLE_LF], reports[ROLE_CURRENT], PRIMARY_REGION)
    share = attribution_share(nospace, lf)
    if not first:
        verdict = "not supported: removing the spatial penalty does not raise alpha (near the ball); per plan §6 the shrinkage lemma is not the main cause"
    elif not second:
        verdict = "partly supported: the spatial penalty shrinks LF's motion, but LF does not move at least as much as the current structure"
    elif not d1["excludes_zero"]:
        verdict = "direction as predicted, but the bootstrap interval of alpha(lf_nospace) - alpha(lf) includes 0 (one seed cannot separate it)"
    else:
        verdict = "direction supported on this dataset and seed"
    out = dict(primary=dict(region=PRIMARY_REGION, alpha={k: al[k] for k in (ROLE_LF_NOSPACE, ROLE_LF, ROLE_CURRENT)},
                            lf_nospace_above_lf=first, lf_not_below_current=second, ordering_holds=first and second,
                            lf_nospace_minus_lf=d1, lf_minus_current=d2,
                            attribution_share_lf=share, attribution_reading_lf=_reading(share), verdict=verdict),
               pending_clauses=["second seed (plan §6: both seeds the same sign)",
                                "large-object and field scenes (plan §6: their gap below half of the small-object gap)"])
    if all(r["rows"] and "readout" in r["rows"][0] for r in reports.values()):
        ar = {n: r["overall"]["alpha_readout"] for n, r in reports.items()}
        out["readout"] = dict(alpha={k: ar[k] for k in (ROLE_LF_NOSPACE, ROLE_LF, ROLE_CURRENT)},
                              ordering_holds=ar[ROLE_LF_NOSPACE] > ar[ROLE_LF] and ar[ROLE_LF] >= ar[ROLE_CURRENT]-ROUNDING,
                              lf_nospace_minus_lf=bootstrap_difference(reports[ROLE_LF_NOSPACE], reports[ROLE_LF], None, True),
                              probe_floor={n: r["overall"]["alpha_readout_probe_floor"] for n, r in reports.items()})
    if ROLE_CURRENT_NOCONS in reports:
        nc = al[ROLE_CURRENT_NOCONS]
        s = attribution_share(nc, cur)
        out["current_structure"] = dict(alpha=dict(current_nocons=nc, current=cur), nocons_above=nc > cur,
                                        nocons_minus_current=bootstrap_difference(reports[ROLE_CURRENT_NOCONS],
                                                                                  reports[ROLE_CURRENT], PRIMARY_REGION),
                                        attribution_share=s, attribution_reading=_reading(s))
    return out


def cmd_compare(a):
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    reports, paths = {}, {}
    for item in a.runs:
        name, _, path = item.partition("=")
        if not name or not path or name in reports:
            raise SystemExit(f"--runs entries are distinct name=path ({item!r})")
        paths[name] = Path(path)
        reports[name] = json.loads(Path(path).read_text())
    _same_windows(reports)
    for role, arm in ROLE_ARMS.items():
        if role in reports and (reports[role]["condition"], reports[role]["structure"]) != arm:
            raise SystemExit(f"role {role} needs condition {arm[0]} with structure {arm[1]}, got "
                             f"{reports[role]['condition']} with {reports[role]['structure']}")
    bad = [n for n, r in reports.items() if not r["stored_check"]["agrees"]]
    limited = next(iter(reports.values()))["limit"] is not None
    coverage = {n: p for n, r in reports.items() if (p := coverage_problem(r)) is not None}
    arms = arm_problem(reports)
    table = {n: dict(condition=r["condition"], structure=r["structure"], updates=r["updates"], variant=r.get("variant") or {},
                     best=r["best"], overall=r["overall"],
                     by_duration={t: dict(alpha=v["alpha"], alpha_readout=v["alpha_readout"],
                                          by_class={c: (None if x["alpha"] is None else dict(windows=x["windows"],
                                                    alpha_near=x["alpha"]["near"], alpha_all=x["alpha"]["all"],
                                                    alpha_readout=x["alpha_readout"])) for c, x in v["by_class"].items()})
                                  for t, v in r["by_duration"].items()})
             for n, r in reports.items()}
    report = dict(kind=KIND+"_compare", dataset=next(iter(reports.values()))["dataset"],
                  seed=next(iter(reports.values()))["seed"],
                  inputs={n: dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n, p in paths.items()},
                  stored_check_failed=bad, limit=next(iter(reports.values()))["limit"], table=table,
                  coverage_problems=coverage, arm_problem=arms,
                  checks=None if bad or limited or coverage or arms else checks(reports),
                  checks_withheld=("stored evaluation check failed" if bad else
                                   "--limit quick look: the checks need every registered window" if limited else
                                   f"not every registered window: {coverage}" if coverage else
                                   f"arms not comparable: {arms}" if arms else None),
                  scientific_conclusions_verified=False)
    _write(a.output, report)
    print(json.dumps(dict(stored_check_failed=bad, checks=report["checks"]), indent=1, ensure_ascii=False))
    return report


def main(argv=None):
    a = _parse(argv)
    if a.command == "compare":
        cmd_compare(a)
        return 0
    ce = _claim_eval()
    code = a.code.resolve()
    if not (code/"src"/"po_jepa").is_dir() or not (code/"tools"/"action_check.py").is_file():
        raise SystemExit(f"--code {code} is not a po-jepa-full directory with src/po_jepa and tools/action_check.py")
    sys.path.insert(0, str(code/"src")); sys.path.insert(0, str(code/"tools"))
    import plan_v7
    job_dir, job = plan_v7._job_env(a.job)
    from po_jepa import datasets
    if datasets.active().tag != datasets.parse(os.environ["PO_JEPA_DATASET"]).tag:
        datasets._set_for_tests(datasets.parse(os.environ["PO_JEPA_DATASET"]))
    cmd_run(a, job_dir, job, ce)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

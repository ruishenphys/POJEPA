"""CLAIM evaluation only (2026-12-15): the main score split by the token's distance to the ball (paper claim C4) and a
directional state-readout check of direct, unit-rollout and 12x12 predictions (claim C3). Nothing is trained.

Pre-registration (written before any result): project folder unified-plan/paper-claim/2026-12-15_bins-probe-preregistration.md,
copied to docs/segments/CLAIM.md. Two subcommands:

  run      one trained job (run.py run output directory, evaluated with the code that trained it) -> one JSON. For every
           registered test window (grid 16, T in 1/2/4/8; the W_T of tools/summarize_ladder.py):
             P      = the direct prediction exactly as evaluation.point_metrics calls it (actions split at T/2 and joined)
             P_roll = evaluation.unit_rollout (the main evaluation's rollout, one control cycle per step)
             P_12   = the direct prediction on the 12x12 grid of evaluation.spatial_view (same R as the main evaluation)
           per-token distance e = mean_E |LN(P) - LN(Z*)| (losses.jepa_distance's LN and epsilon; its token mean is
           checked against jepa_distance), the same for the identity predictor (P = Z), summed per distance bin; each
           window's distances are compared with the job's own stored test rows (future_jepa_distance at grid 16 and 12,
           rollout_future_jepa_distance) within STORED_TOLERANCE.
           With --probe (a train-split probe of tools/action_check.py probe): R(P), R(P_roll), R(up(P_12)), R(Z) ("stay",
           the identity predictor read by the same probe), R(Z*) (floor) and R(up(R12(Z*))) (floor at 12), against the
           simulator's end position; up = the bilinear geometry R from the 12x12 grid back to 16x16. State-space
           references: ||y_s - y_e|| (state stay) and the linear extrapolation y_s + T (y_s - y_{s-1}) (start tick >= 1).
  compare  several `run` outputs of one dataset (same windows, same cache, same ball positions) -> one JSON with the
           per-bin scores, the per-bin contributions to each score difference and the pre-registered checks.

Ball position: point scenes double_well and van_der_pol only. The readout target y = SCALE * q is the pixel offset the
renderer uses (column 128 + y0, row 128 - y1, continuous pixel coordinates; pixel (r, c) has centre (c + .5, r + .5));
token (r, c) of the 16x16 grid (row-major, geometry.regular_grid) has centre (16c + 8, 16r + 8). Distance of a token to
the ball = min(to the start-frame ball, to the target-frame ball) / 16 in tokens, the definition of the 11-27 probe and
the encoder check's background share. Bins: near d < 2, mid 2 <= d < 4, far d >= 4.

Scores (each T separately, then the mean over T, as tools/summarize_ladder.py scores):
  S_b      = sum over windows and tokens of bin b of e;  I = sum_b S_b(identity)
  score    = 100 mean_T (1 - sum_b S_b / I)          (= the main score: every window has the same 256 tokens)
  score_b  = 100 mean_T (1 - S_b / S_b(identity))
  c_b(A, B) = 100 mean_T ((S_b(B) - S_b(A)) / I),    sum_b c_b(A, B) = score(A) - score(B)  (checked)

Usage (a copy of this file kept outside the job's clone, so that the clone stays byte-identical to its registration;
--code imports that clone's src and tools, so the model is built by the code that trained it):
  python claim_eval.py run --code <clone>/po-jepa-full --job <job dir> --features <cache> --probe <probe dir> \
      --output <out.json> --device cuda:0
  python claim_eval.py compare --runs lf=<a.json> current=<b.json> tf=<c.json> --method lf --tf tf --output <cmp.json>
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
KIND = "claim_eval"
DURATIONS = (1., 2., 4., 8.)
BINS = ("near", "mid", "far")
EDGES = (2., 4.)                    # tokens: near < 2 <= mid < 4 <= far
TOKEN = 16.                         # pixels per token side (256-pixel frames, 16x16 grid)
GRID = 16
COARSE = 12
SYSTEMS = ("double_well", "van_der_pol")
STORED_TOLERANCE = 1e-5             # absolute, our distance against the job's stored evaluation row
TOKEN_MEAN_TOLERANCE = 1e-6         # relative, token mean of e against losses.jepa_distance
# pre-registered thresholds (CLAIM.md; claim table rows C3 and C4)
FAR_SHARE = .70
NEAR_MARGIN = .5                    # score points
COARSE_RATIO = 1.2
TF_TIMES = (4., 8.)
# pre-registered probe (CLAIM.md §2): tools/action_check.py probe defaults, train split, pool4, 100 evenly spaced trajectories
ROUNDING = 1e-9                     # thresholds are met at equality; absorbs float rounding of the sums (Codex CLAIM1b P3-1)
PROBE_KIND = "pool4"
PROBE_TRAJECTORIES = 100
ROLLOUT_TIMES = (2., 4., 8.)


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--job", type=Path, required=True, help="run.py run output directory")
    r.add_argument("--features", type=Path, required=True, help="main-experiment cache of the job's base scene (33 frames)")
    r.add_argument("--probe", type=Path, help="train-split probe directory (tools/action_check.py probe); without it no readouts")
    r.add_argument("--output", type=Path, required=True, help="result JSON (must not exist)")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--limit", type=int, default=None, help="only the first N test trajectories (quick look)")
    r.add_argument("--code", type=Path, default=ROOT,
                   help="po-jepa-full of the clone that trained the job (its src and tools are imported; default: this file's)")
    c = sub.add_parser("compare")
    c.add_argument("--runs", nargs="+", required=True, help="name=path of `run` outputs")
    c.add_argument("--method", required=True, help="the name of the run the pre-registered checks are about (LF)")
    c.add_argument("--tf", help="the name of the matched Transformer run (checks that need it are pending without it)")
    c.add_argument("--control", nargs="*", default=[], help="names of no-consistency runs the relative C3 check also compares with")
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


# ---------------------------------------------------------------- geometry of the ball

def ball_pixel(y):
    """Readout target (pixel offset, state_readout.target of a point scene) -> continuous (column, row) in the frame."""
    return 128.+float(y[0]), 128.-float(y[1])


def token_centres(side=GRID):
    """[side*side, 2] (column, row) pixel centres of the tokens, row-major (p = r*side + c, geometry.regular_grid)."""
    import numpy as np
    r, c = np.divmod(np.arange(side*side), side)
    step = 256./side
    return np.stack((c*step+step/2, r*step+step/2), -1)


def token_distance(y_start, y_end, side=GRID):
    """Distance of every token to the ball, in tokens: min over the start and the target frame."""
    import numpy as np
    centres = token_centres(side)
    d = [np.hypot(*(centres-np.array(ball_pixel(y))).T) for y in (y_start, y_end)]
    return np.minimum(*d)/(256./side)


def bin_masks(distance):
    """{bin: boolean mask} for the three bins (they partition the tokens)."""
    lo, hi = EDGES
    return dict(near=distance < lo, mid=(distance >= lo) & (distance < hi), far=distance >= hi)


# ---------------------------------------------------------------- distances

def per_token(prediction, target, config):
    """[N] float64 per-token distance mean_E |LN(P) - LN(Y)| of one window ([1, N, E] float32), with the LN and epsilon
    of losses.jepa_distance; its mean must equal jepa_distance (TOKEN_MEAN_TOLERANCE, relative)."""
    import torch
    import torch.nn.functional as F
    from po_jepa.runtime import comparison
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[0] != 1:
        raise ValueError("per_token needs one window [1, N, E] of equal shapes")
    eps = float(config.layer_norm_epsilon)
    e = (F.layer_norm(prediction, (prediction.shape[-1],), eps=eps)
         - F.layer_norm(target, (target.shape[-1],), eps=eps)).abs().mean(-1)[0].double()
    reference = float(comparison.jepa_distance(prediction, target, config=config).per_sample[0])
    mean = float(e.mean())
    if not torch.isfinite(e).all() or not math.isclose(mean, reference, rel_tol=TOKEN_MEAN_TOLERANCE, abs_tol=1e-12):
        raise RuntimeError(f"per-token distances average to {mean!r}, jepa_distance is {reference!r}")
    return e.cpu().numpy()


def bin_sums(e, masks):
    return {b: float(e[m].sum()) for b, m in masks.items()}


# ---------------------------------------------------------------- stored evaluation

def stored_rows(job_dir, condition):
    """{(trajectory, start, T, grid): values} of the job's own point evaluation rows (status ok)."""
    folder = Path(job_dir)/"evaluation"/condition/"rows"
    out = {}
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        q = row["query"]
        if q["kind"] == "point" and row["status"] == "ok":
            out[(q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]), q["grid_size"])] = row["values"]
    return out


def stored_check(rows, stored):
    """Largest |ours - stored| of the three distances over the windows, how many were compared, and whether every
    window had all three and agreed within STORED_TOLERANCE."""
    pairs = (("direct", GRID, "future_jepa_distance"), ("rollout", GRID, "rollout_future_jepa_distance"),
             ("coarse", COARSE, "future_jepa_distance"))
    out = {}
    for name, grid, metric in pairs:
        diffs = []
        for r in rows:
            v = stored.get((r["trajectory_id"], r["start_tick"], r["duration_cycles"], grid))
            if v is not None and metric in v:
                diffs.append(abs(r["distance"][name]-v[metric]))
        worst = max(diffs, default=None)
        out[name] = dict(compared=len(diffs), windows=len(rows), max_abs_difference=worst,
                         agrees=len(diffs) == len(rows) and worst is not None and worst <= STORED_TOLERANCE)
    out["agrees"] = all(v["agrees"] for v in out.values())
    out["tolerance"] = STORED_TOLERANCE
    return out


# ---------------------------------------------------------------- run

def window_states(system, features, tid, approved, params):
    """{tick: readout target} for every frame of one test trajectory; frame hashes checked against the cache."""
    from po_jepa.runtime import cache, state_readout
    import action_check as tool
    _, m, sha = cache._read_complete_cache(Path(features)/f"{tid:04d}")
    if m["trajectory_id"] != tid or m["split"] != "test" or sha != approved["manifest_sha256_by_id"][tid]:
        raise SystemExit(f"trajectory {tid}: cache identity mismatch")
    states = tool._checked_states(system, tid, m)
    return [state_readout.target(system.name, s, params) for s in states]


def evaluate_window(model, config, window, y, start, duration, probe):
    """All values of one window. y: readout targets of the trajectory by tick."""
    import numpy as np
    import torch
    from po_jepa import geometry
    from po_jepa.runtime import action_check, evaluation
    x = window.inputs
    raw, target, grid = x.raw_z, window.target.raw_z, x.grid
    direct = model(raw, action_check.direct_controls(x.controls, x.duration), x.duration, grid)
    rolled = evaluation.unit_rollout(model, raw, x.controls, x.duration, grid)
    raw12, target12, grid12 = evaluation.spatial_view(window, COARSE)
    coarse = model(raw12, action_check.direct_controls(x.controls, x.duration), x.duration, grid12)
    e = dict(identity=per_token(raw, target, config), direct=per_token(direct, target, config),
             rollout=per_token(rolled, target, config))
    distance = token_distance(y[start], y[start+duration])
    masks = bin_masks(distance)
    row = dict(distance={k: float(v.mean()) for k, v in e.items()},
               bins={k: bin_sums(v, masks) for k, v in e.items()},
               tokens={b: int(m.sum()) for b, m in masks.items()})
    row["distance"]["coarse"] = float(per_token(coarse, target12, config).mean())
    # layout check (not a rule): the identity change per token near the ball against far from it, for the row-major
    # layout used here and for the transposed one; the row-major ratio must be the larger
    transposed = e["identity"].reshape(GRID, GRID).T.reshape(-1)
    row["layout"] = dict(row_major=_near_far(e["identity"], masks), transposed=_near_far(transposed, masks))
    y_start, y_end = np.asarray(y[start], dtype=np.float64), np.asarray(y[start+duration], dtype=np.float64)
    reference = dict(state_stay=float(np.linalg.norm(y_start-y_end)))
    if start >= 1:
        y_prev = np.asarray(y[start-1], dtype=np.float64)
        reference["linear"] = float(np.linalg.norm(y_start+duration*(y_start-y_prev)-y_end))
    row["reference"] = reference
    if probe is not None:
        up = geometry.build_spatial_transfer(grid12, target_height=GRID, target_width=GRID)
        back = lambda v: geometry.apply_spatial_transfer(v, up)
        stack = torch.cat([direct, rolled, back(coarse), raw, target, back(target12)])
        read = probe(stack)
        names = ("direct", "rollout", "coarse", "stay", "floor", "floor_coarse")
        row["readout"] = {n: float(np.linalg.norm(read[i]-y_end)) for i, n in enumerate(names)}
    return row


def _near_far(e, masks):
    near, far = e[masks["near"]], e[masks["far"]]
    return None if not len(near) or not len(far) else float(near.mean()/far.mean()) if far.mean() > 0 else None


def summarize(rows, with_probe):
    """Per T and overall: bin sums, scores, per-bin scores, readout RMS. The score uses the identity computed here."""
    import numpy as np
    by_t = {}
    for t in DURATIONS:
        rs = [r for r in rows if r["duration_cycles"] == t]
        if not rs:
            continue
        s = {k: {b: math.fsum(r["bins"][k][b] for r in rs) for b in BINS} for k in ("identity", "direct", "rollout")}
        total = math.fsum(s["identity"].values())
        mean = {k: math.fsum(r["distance"][k] for r in rs)/len(rs) for k in ("identity", "direct", "rollout", "coarse")}
        entry = dict(windows=len(rs), sums=s, identity_total=total, mean_distance=mean,
                     gain={k: 1-math.fsum(s[k].values())/total for k in ("direct", "rollout")},
                     gain_from_means={k: 1-mean[k]/mean["identity"] for k in ("direct", "rollout")},
                     bin_gain={k: {b: (1-s[k][b]/s["identity"][b]) if s["identity"][b] > 0 else None for b in BINS}
                               for k in ("direct", "rollout")},
                     identity_share={b: s["identity"][b]/total for b in BINS},
                     tokens={b: sum(r["tokens"][b] for r in rs) for b in BINS})
        rms = lambda xs: float(math.sqrt(math.fsum(x*x for x in xs)/len(xs))) if xs else None
        ref = dict(state_stay=rms([r["reference"]["state_stay"] for r in rs]))
        sub = [r for r in rs if "linear" in r["reference"]]
        ref.update(linear=rms([r["reference"]["linear"] for r in sub]), linear_windows=len(sub))
        if with_probe:
            readout = {n: rms([r["readout"][n] for r in rs]) for n in rs[0]["readout"]}
            readout["direct_linear_subset"] = rms([r["readout"]["direct"] for r in sub])
            readout["stay_linear_subset"] = rms([r["readout"]["stay"] for r in sub])
            entry["readout_rms"] = readout
        entry["reference_rms"] = ref
        ratios = [r["layout"]["row_major"] for r in rs if r["layout"]["row_major"] is not None]
        transposed = [r["layout"]["transposed"] for r in rs if r["layout"]["transposed"] is not None]
        entry["layout"] = dict(row_major_near_far=float(np.mean(ratios)) if ratios else None,
                               transposed_near_far=float(np.mean(transposed)) if transposed else None)
        for k in ("direct", "rollout"):          # token sums and window means are the same mean (256 tokens each)
            if not math.isclose(entry["gain"][k], entry["gain_from_means"][k], rel_tol=1e-9, abs_tol=1e-9):
                raise RuntimeError(f"T={t:g} {k}: the gain from token sums differs from the gain from window means")
        by_t[f"{t:g}"] = entry
    times = list(by_t)
    overall = dict(score={k: 100*float(np.mean([by_t[t]["gain"][k] for t in times])) for k in ("direct", "rollout")},
                   bin_score={k: {b: _mean100([by_t[t]["bin_gain"][k][b] for t in times]) for b in BINS}
                              for k in ("direct", "rollout")},
                   identity_share={b: float(np.mean([by_t[t]["identity_share"][b] for t in times])) for b in BINS})
    return dict(by_duration=by_t, overall=overall)


def _mean100(xs):
    return None if any(x is None for x in xs) or not xs else 100*float(sum(xs)/len(xs))


def cmd_run(a, job_dir, job):
    import torch
    from po_jepa import datasets, systems
    from po_jepa.runtime import action_check, data, evaluation
    import action_check as tool
    if a.output.exists():
        raise SystemExit(f"{a.output} exists, not overwriting")
    spec = datasets.active()
    tool._refuse_sampling(spec)
    if spec.system not in SYSTEMS:
        raise SystemExit(f"{spec.system}: the ball position is defined only for {SYSTEMS}")
    started = time.perf_counter()
    device = torch.device(a.device)
    a.cross_version = False
    model, loss, selected, registration = tool._load_job(a, job_dir, job, device)
    approved = data.approved_cache_metadata(a.features, splits=("test",))
    keys = [k for k in tool.limited_keys("test", a.limit) if float(k[2]) in DURATIONS]
    probe = meta = None
    if a.probe is not None:
        probe, meta = tool._load_probe(a.probe, "test", keys, approved["encode_report_sha256"])
        expected = tool.train_subset(PROBE_TRAJECTORIES)
        if meta.get("split") != "train" or meta["fit"]["kind"] != PROBE_KIND or meta.get("trajectories") != expected:
            raise SystemExit(f"--probe is not the pre-registered probe (train split, kind {PROBE_KIND}, the "
                             f"{PROBE_TRAJECTORIES} evenly spaced train trajectories of tools/action_check.py probe): "
                             f"split {meta.get('split')}, kind {meta['fit']['kind']}, {len(meta.get('trajectories') or [])} trajectories")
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
                    y, current = window_states(system, a.features, tid, approved, params), tid
                window = action_check.load_window(a.features, "test", (tid, start, t), device)
                row = evaluate_window(model, loss, window, y, int(start), int(t), probe)
                rows.append(dict(trajectory_id=tid, start_tick=start, duration_cycles=float(t),
                                 ball=dict(start=[float(v) for v in y[start]], end=[float(v) for v in y[start+int(t)]]), **row))
    finally:
        for module, flag in modes.items():
            module.training = flag
    if evaluation._state_identity(model) != state:
        raise RuntimeError("claim evaluation changed parameters, gradients or buffers")
    check = stored_check(rows, stored_rows(job_dir, job["condition"]))
    report = dict(kind=KIND, dataset=spec.tag, split="test", limit=a.limit, job_dir=str(job_dir), condition=job["condition"],
                  seed=job["seed"], updates=job["updates"], variant=job.get("variant") or {},
                  best=None if selected is None else dict(step=selected["step"], checkpoint_sha256=selected.get("checkpoint_sha256")),
                  **registration, cache_identity=dict(encode_report_sha256=approved["encode_report_sha256"]),
                  probe=None if meta is None else tool.probe_record(a.probe, meta),
                  bins=dict(edges_tokens=list(EDGES), names=list(BINS), distance="min(start ball, target ball) / 16 px"),
                  stored_check=check, **summarize(rows, probe is not None), rows=rows,
                  device=str(device), seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
    _write(a.output, report)
    o = report["overall"]
    print(f"{spec.tag} {job['condition']}: {len(rows)} windows -> {a.output}")
    print(f"stored evaluation check: {'OK' if check['agrees'] else 'DIFFERS OR INCOMPLETE (do not use these numbers)'} "
          + ", ".join(f"{k} {v['compared']}/{v['windows']} max {v['max_abs_difference']}" for k, v in check.items() if isinstance(v, dict)))
    print(f"score direct {o['score']['direct']:.3f}, per bin " + ", ".join(f"{b} {o['bin_score']['direct'][b]}" for b in BINS))
    return report


# ---------------------------------------------------------------- compare

def _same_windows(reports):
    first = next(iter(reports.values()))
    key = lambda r: [(w["trajectory_id"], w["start_tick"], w["duration_cycles"], w["ball"], w["tokens"]) for w in r["rows"]]
    for name, r in reports.items():
        if r.get("kind") != KIND:
            raise SystemExit(f"{name} is not a {KIND} report")
        if (r["dataset"], r["cache_identity"], r["limit"]) != (first["dataset"], first["cache_identity"], first["limit"]):
            raise SystemExit(f"{name}: another dataset, cache or --limit")
        if key(r) != key(first):
            raise SystemExit(f"{name}: other windows or ball positions")
        if [w["bins"]["identity"] for w in r["rows"]] != [w["bins"]["identity"] for w in first["rows"]]:
            raise SystemExit(f"{name}: the identity distances differ (another cache?)")
        probe = lambda x: None if x["probe"] is None else (x["probe"]["weight_sha256"], x["probe"]["probe_json_sha256"])
        if probe(r) != probe(first):
            raise SystemExit(f"{name}: another state-readout probe (or none): readouts are comparable only with one probe")


def contributions(a, b, kind="direct"):
    """{bin: c_b(A, B)} in score points; their sum equals score(A) - score(B)."""
    times = list(a["by_duration"])
    out = {}
    for bn in BINS:
        out[bn] = 100*math.fsum((b["by_duration"][t]["sums"][kind][bn]-a["by_duration"][t]["sums"][kind][bn])
                                / a["by_duration"][t]["identity_total"] for t in times)/len(times)
    return out


def _c3_relative(m, o):
    """Pre-registered relative C3 check of `m` against one comparator `o` (amendment of 2026-12-15 04:10 UTC, before
    any result): direct readout RMS <= o's at T = 4 and 8, and unit-rollout readout RMS < o's at T = 2, 4 and 8."""
    rm = {k: v["readout_rms"] for k, v in m["by_duration"].items()}
    ro = {k: v["readout_rms"] for k, v in o["by_duration"].items()}
    direct = all(rm[f"{x:g}"]["direct"] <= ro[f"{x:g}"]["direct"] for x in TF_TIMES)
    rollout = all(rm[f"{x:g}"]["rollout"] < ro[f"{x:g}"]["rollout"] for x in ROLLOUT_TIMES)
    return dict(direct_not_worse_at_4_8=direct, rollout_better_at_2_4_8=rollout, passed=direct and rollout)


def checks(reports, method, tf, controls=()):
    """The pre-registered checks of CLAIM.md about `method` (LF) against `tf` and the no-consistency `controls`."""
    m = reports[method]
    out = {}
    if tf is None:
        return dict(pending="no TF run given")
    t = reports[tf]
    lead = t["overall"]["score"]["direct"]-m["overall"]["score"]["direct"]
    c = contributions(t, m)
    c4 = dict(tf_lead=lead, contributions=c)
    if lead > 0:
        share = c["far"]/lead
        near_ok = m["overall"]["bin_score"]["direct"]["near"] >= t["overall"]["bin_score"]["direct"]["near"]-NEAR_MARGIN-ROUNDING
        far_ok = share >= FAR_SHARE-ROUNDING
        c4.update(far_share=share, far_share_ok=far_ok, near_ok=near_ok, passed=far_ok and near_ok)
    else:
        c4.update(passed=None, note="TF does not lead here: the premise of C4 does not hold, no verdict")
    out["C4"] = c4
    if "readout_rms" not in next(iter(m["by_duration"].values())):
        out["C3"] = dict(pending="no probe readouts")
        return out
    rm = {k: v["readout_rms"] for k, v in m["by_duration"].items()}
    two = all(rm[k]["direct"] < rm[k]["stay"] and rm[k]["direct_linear_subset"] < m["by_duration"][k]["reference_rms"]["linear"]
              for k in rm)
    mean = lambda key: sum(rm[k][key] for k in rm)/len(rm)
    ratio = mean("coarse")/mean("direct")
    relative = {name: _c3_relative(m, reports[name]) for name in (tf, *controls)}
    out["C3"] = dict(relative=relative, passed=all(v["passed"] for v in relative.values()),
                     absolute=dict(not_worse_than_tf_at_4_8=relative[tf]["direct_not_worse_at_4_8"],
                                   below_stay_and_linear=two, coarse_ratio=ratio, coarse_ok=ratio <= COARSE_RATIO,
                                   passed=relative[tf]["direct_not_worse_at_4_8"] and two and ratio <= COARSE_RATIO))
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
    for name in (a.method, a.tf, *a.control):
        if name is not None and name not in reports:
            raise SystemExit(f"{name} is not among --runs")
    _same_windows(reports)
    bad = [n for n, r in reports.items() if not r["stored_check"]["agrees"]]
    limited = next(iter(reports.values()))["limit"] is not None      # _same_windows: one --limit for all
    table = {n: dict(condition=r["condition"], structure=(r["variant"] or {}).get("structure", "be"),
                     score=r["overall"]["score"], bin_score=r["overall"]["bin_score"],
                     readout_rms={t: v.get("readout_rms") for t, v in r["by_duration"].items()},
                     reference_rms={t: v["reference_rms"] for t, v in r["by_duration"].items()})
             for n, r in reports.items()}
    pairs = {f"{x}-{y}": dict(score_difference=reports[x]["overall"]["score"]["direct"]-reports[y]["overall"]["score"]["direct"],
                              contributions=contributions(reports[x], reports[y]))
             for x in reports for y in reports if x != y}
    for p in pairs.values():
        if not math.isclose(sum(p["contributions"].values()), p["score_difference"], rel_tol=1e-9, abs_tol=1e-9):
            raise RuntimeError("bin contributions do not add up to the score difference")
    report = dict(kind=KIND+"_compare", dataset=next(iter(reports.values()))["dataset"],
                  inputs={n: dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n, p in paths.items()},
                  stored_check_failed=bad, identity_share=next(iter(reports.values()))["overall"]["identity_share"],
                  limit=next(iter(reports.values()))["limit"],
                  table=table, pairs=pairs,
                  checks=None if bad or limited else checks(reports, a.method, a.tf, a.control),
                  checks_withheld=("stored evaluation check failed" if bad else
                                   "--limit quick look: the pre-registered checks need every registered window" if limited else None),
                  thresholds=dict(far_share=FAR_SHARE, near_margin=NEAR_MARGIN, coarse_ratio=COARSE_RATIO, tf_times=list(TF_TIMES),
                                  rollout_times=list(ROLLOUT_TIMES)),
                  scientific_conclusions_verified=False)
    _write(a.output, report)
    print(json.dumps(dict(stored_check_failed=bad, checks=report["checks"]), indent=1))
    return report


def main(argv=None):
    a = _parse(argv)
    if a.command == "compare":
        cmd_compare(a)
        return 0
    code = a.code.resolve()
    if not (code/"src"/"po_jepa").is_dir() or not (code/"tools"/"action_check.py").is_file():
        raise SystemExit(f"--code {code} is not a po-jepa-full directory with src/po_jepa and tools/action_check.py")
    sys.path.insert(0, str(code/"src")); sys.path.insert(0, str(code/"tools"))
    import plan_v7
    job_dir, job = plan_v7._job_env(a.job)
    from po_jepa import datasets
    if datasets.active().tag != datasets.parse(os.environ["PO_JEPA_DATASET"]).tag:
        datasets._set_for_tests(datasets.parse(os.environ["PO_JEPA_DATASET"]))
    cmd_run(a, job_dir, job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

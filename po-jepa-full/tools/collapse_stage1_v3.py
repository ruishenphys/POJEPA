"""Stage 1 v3 action-path collapse table and replacement seeds (five systems + double well; segment P6, 2026-12-20).

System-level port of the 2026-12-16 tools/collapse_stage1.py (Stage 1 prereg
unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.1 sections 8.2.1, 8.2.2, 8.2.4, notes four item 20
and five items 26-27; four-systems prereg section 8). The rules are unchanged; what changed is the unit (a system trained on
its scene mixture, or the double-well unit) and that the run list comes from the execution manifest
(tools/make_stage1_v3_jobs.py --write-manifest), not from scanning result roots. Reads JSON only; no torch.

  python tools/collapse_stage1_v3.py --references <dir> --require-clear --manifest <m>        # gate before any r_col is read
  python tools/collapse_stage1_v3.py --results <root> --manifest <m> --references <dir> --output <dir>      # table
  python tools/collapse_stage1_v3.py --results <root> --manifest <m> --require-complete       # gate before any answer sheet
  python tools/collapse_stage1_v3.py --action-check <run dir> --arm <arm> -- --split validation --output <json> ...
                                     # action_check.py run --job <the selected attempt>, the attempt the table accepts

Inputs: <results root>/action-check/<unit>/seed<seed>/<condition>.json, written by tools/action_check.py on the VALIDATION
split (the windows that select the checkpoint; the test split is never touched).
- r_col = overall["relative_shift:swap"]; collapsed <=> r_col < 0.01 (make_stage1_v3_jobs.COLLAPSE_THRESHOLD, fixed). Every arm
  is checked, ours included.
- Replacement (comparator arms of the manifest only; validation r_col only, never a score; divergence is not a reason): if 1
  or 2 of the original seeds 1703-1705 of an (arm, unit) collapsed, add 1706 then 1707 one at a time until three
  non-collapsed runs exist or three can no longer be reached; none when all three collapsed; at most 2 per (arm, unit). This
  tool names the next one; run it again after that run is checked.
- Conditional seeds: per (arm, unit) the first three non-collapsed seeds in the order 1703, 1704, 1705, 1706, 1707.
- Runs without a selected checkpoint: a status file with status "training_diverged" (failure: ValueError, error text with
  "finite", completed_updates >= 1) or "training_stopped_consistency_too_weak" (error_type ConsistencyTooWeak), matching
  the training's FAILED.json. r_col null, status 'not applicable', counted as settled, never triggers a replacement; an
  (arm, unit) with such an original run gets no replacement and no conditional version. Listed in diverged.json and
  stopped_early.json as [[arm, unit, seed], ...].
- Output files (read by tools/physics_exam_v2/judge_exam.py with the same names and fields as before): r_col.json
  {unit: {arm: {seed: r_col or null}}}, diverged.json, stopped_early.json, action_check_code.json (same shape, the
  delivery_manifest_sha256 of each report), collapse.json (full table, plans, the --reserve list), collapse.md.
- Reference gate (prereg section 7, note of 15:35 UTC and note three items 16, 18(c)): before any Stage 1 r_col is read, every
  unit has the reference predictors' table (<refs>/<unit>-validation/<row>.json from tools/reference_predictors.py
  action-check on the same validation windows): both action-aware linear rows dmdS_r256, dmdS_r64 >= 0.05 and the
  action-blind rows exactly 0. The table mode refuses to read any run without it.
"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import make_stage1_v3_jobs as jobs  # noqa: E402

THRESHOLD = jobs.COLLAPSE_THRESHOLD
ORIGINAL = tuple(jobs.SEEDS)
RESERVE = tuple(jobs.RESERVE_SEEDS)
ORDER = (*ORIGINAL, *RESERVE)
KEY = "relative_shift:swap"
OK, COLLAPSED, UNCHECKED, UNDEFINED = "not collapsed", "collapsed", "not checked", "undefined"
DIVERGED, STOPPED = "diverged (not applicable)", "stopped early, consistency too weak (not applicable)"
DIVERGED_STATUS, STOPPED_STATUS, STOPPED_ERROR = "training_diverged", "training_stopped_consistency_too_weak", "ConsistencyTooWeak"
NOT_APPLICABLE = {DIVERGED_STATUS: DIVERGED, STOPPED_STATUS: STOPPED}
LOST = (DIVERGED, STOPPED)
DROPPED = "dropped by the compute contingency (missing placeholder)"
SETTLED = (OK, COLLAPSED, *LOST, DROPPED)
RESUME = re.compile(r"-resume\d+$")
REFERENCE_FLOOR = 0.05
REFERENCE_LINEAR = ("dmdS_r256", "dmdS_r64")
REFERENCE_BLIND = ("dmd_noact_r256", "dmd_noact_r64", "mean_frame", "identity", "nn_noact")
SPLIT_SUFFIX = "-validation"


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _code(report):
    m = report.get("delivery_manifest_sha256")
    return m if type(m) is str and len(m) == 64 and all(c in "0123456789abcdef" for c in m) else None


def job_folder(path):
    for sub in ("run/job", "job", "run"):
        if (Path(path)/sub/"job.json").exists():
            return Path(path)/sub
    return Path(path)


def attempts(run_dir):
    """The run's attempts, newest first: <run>-resumeN by N descending, then <run> itself."""
    run_dir = Path(run_dir)
    found = []
    for x in run_dir.parent.glob(run_dir.name+"-resume*"):
        m = re.fullmatch(re.escape(run_dir.name)+r"-resume(\d+)", x.name)
        if m:
            found.append((int(m.group(1)), x))
    return [x for _, x in sorted(found, reverse=True)] + [run_dir]


def selected_attempt(run_dir):
    """The attempt that decides a run: the NEWEST existing one (<run>-resumeN with the largest N, else <run>), or None.
    One rule for the report check (training_state) and for the action check it accepts (--action-check)."""
    return next((x for x in attempts(run_dir) if x.is_dir()), None)


def training_state(run_dir, condition):
    """("complete" | "failed" | "unfinished" | "both" | "missing", training/<condition> dir or None, chain).

    The selected attempt (selected_attempt) decides; its job.json links (training_run / resume_from) are followed at most
    8 times. chain = every directory visited for that attempt (resolved); an action-check report must name one of them as
    its job_dir."""
    start = selected_attempt(run_dir)
    if start is not None:
        chain, folder = [], start
        for _ in range(9):
            if not folder.is_dir():
                break
            chain.append(folder.resolve())
            folder = job_folder(folder)
            chain.append(folder.resolve())
            train = folder/"training"/condition
            complete, failed = (train/"COMPLETE.json").exists(), (train/"FAILED.json").exists()
            if complete and failed:
                return "both", train, chain
            if complete or failed:
                return ("complete" if complete else "failed"), train, chain
            record = _json(folder/"job.json")
            link = (record.get("training_run") or record.get("resume_from")) if isinstance(record, dict) else None
            if not link:
                break
            folder = Path(link)
        return "unfinished", None, chain
    return "missing", None, []


def is_divergence(record) -> bool:
    """Supplement five item 27: ValueError whose message says 'finite', after at least one completed update."""
    done = record.get("completed_updates")
    return record.get("error_type") == "ValueError" and "finite" in str(record.get("error")) and type(done) is int \
        and done >= 1


def read_report(path, arm, unit, seed, run_dir):
    """One action-check report -> (r_col or None, extra, problems). A run with problems is 'undefined', never 'not collapsed'."""
    report = _json(path)
    if not isinstance(report, dict):
        return None, {}, ["cannot read the report"]
    bad = []
    cond = jobs.ARMS[arm].condition
    if report.get("kind") != "action_check":
        bad.append(f"kind is {report.get('kind')!r}, not action_check")
    if report.get("split") != "validation":
        bad.append(f"split is {report.get('split')!r}: collapse is judged on the validation split only")
    if report.get("limit") is not None:
        bad.append(f"--limit {report.get('limit')} was used: every validation window is required")
    if report.get("condition") != cond:
        bad.append(f"condition {report.get('condition')!r} is not {cond}")
    if report.get("seed") != seed:
        bad.append(f"seed {report.get('seed')!r} is not {seed}")
    parts = [RESUME.sub("", x) for x in Path(str(report.get("job_dir", ""))).parts]
    want = [unit, f"seed{seed}", cond]
    if not any(parts[i:i+3] == want for i in range(len(parts))):
        bad.append(f"job_dir {report.get('job_dir')} is not .../{'/'.join(want)}")
    state, train, chain = training_state(run_dir, cond)
    job_dir = report.get("job_dir")
    if not job_dir or Path(str(job_dir)).resolve() not in chain:
        bad.append(f"job_dir {job_dir!r} is not a directory of the selected training attempt of {run_dir} ({state})")
    if train is not None:
        trained = _json(train.parent.parent/"job.json")
        trained = trained.get("dataset") if isinstance(trained, dict) else None
        if trained is None or trained != report.get("dataset"):
            bad.append(f"report dataset {report.get('dataset')!r} differs from the training's {trained!r}")
    overall = report.get("overall") or {}
    status = report.get("status")
    if status in NOT_APPLICABLE:
        failure = report.get("failure")
        if overall.get(KEY) is not None:
            bad.append(f"status {status} carries overall[{KEY!r}]")
        if not isinstance(failure, dict) or not failure.get("error_type"):
            bad.append(f"status {status} without a failure summary (failure.error_type)")
            failure = None
        elif status == DIVERGED_STATUS:
            if not is_divergence(failure):
                bad.append("status training_diverged but the failure is not a divergence (ValueError with 'finite' and "
                           "completed_updates >= 1 required): resume or rerun the training")
        elif failure["error_type"] != STOPPED_ERROR:
            bad.append(f"status {status} but error_type is {failure['error_type']}, not {STOPPED_ERROR}")
        if state != "failed":
            bad.append(f"the status file says the run failed, but the training state is {state}")
        elif failure is not None:
            record = _json(train/"FAILED.json")
            if not isinstance(record, dict) or any(record.get(k) != failure.get(k)
                                                   for k in ("error_type", "error", "completed_updates")):
                bad.append(f"the failure summary does not match {train/'FAILED.json'} (error_type, error, completed_updates)")
            elif status == DIVERGED_STATUS and not is_divergence(record):
                bad.append(f"{train/'FAILED.json'} is not a divergence (ValueError with 'finite', completed_updates >= 1)")
            elif status == STOPPED_STATUS and record.get("error_type") != STOPPED_ERROR:
                bad.append(f"{train/'FAILED.json'} is not an early stop ({STOPPED_ERROR})")
        return None, dict(lost=NOT_APPLICABLE[status], failure=failure, code=_code(report)), bad
    if status != "ok":
        bad.append(f"status {status!r}: only 'ok', {DIVERGED_STATUS!r} or {STOPPED_STATUS!r} are accepted")
    if state != "complete":
        bad.append(f"report with r_col but the training state is {state}: only completed trainings count")
    r = overall.get(KEY)
    if type(r) not in (int, float) or not math.isfinite(r) or r < 0:
        bad.append(f"overall[{KEY!r}] = {r!r} is not a finite non-negative number")
        r = None
    extra = dict(by_duration={t: (v or {}).get(KEY) for t, v in sorted((report.get("by_duration") or {}).items())},
                 by_scene={k: (v or {}).get(KEY) for k, v in sorted((report.get("by_scene") or {}).items())},
                 zero=overall.get("relative_shift:zero"), negate=overall.get("relative_shift:negate"),
                 windows=len(report.get("rows") or []) or None, code=_code(report))
    return (None if bad else float(r)), extra, bad


def reference_table(folder, units):
    folder, problems, table = Path(folder), [], {}
    for unit in units:
        d = folder/f"{unit}{SPLIT_SUFFIX}"
        rows = {}
        for row in (*REFERENCE_LINEAR, *REFERENCE_BLIND):
            report = _json(d/f"{row}.json")
            if report is None:
                if row in REFERENCE_LINEAR or row in REFERENCE_BLIND[:2]:
                    problems.append(f"{unit}: no reference report {d/(row+'.json')}")
                continue
            bad = []
            if report.get("kind") != "action_check" or report.get("condition") != f"reference:{row}":
                bad.append(f"not the action-check report of reference:{row}")
            if report.get("split") != "validation" or report.get("limit") is not None:
                bad.append("every validation window of the validation split is required")
            r = (report.get("overall") or {}).get(KEY)
            if type(r) not in (int, float) or not math.isfinite(r) or r < 0:
                bad.append(f"overall[{KEY!r}] = {r!r} is not a finite non-negative number")
            if bad:
                problems.append(f"{unit}/{row}: {'; '.join(bad)}")
                continue
            rows[row] = float(r)
        for row in REFERENCE_BLIND:
            if row in rows and rows[row] != 0:
                problems.append(f"{unit}: action-blind reference {row} has {KEY} {rows[row]:g}, must be exactly 0")
        for row in REFERENCE_LINEAR:
            if row in rows and rows[row] < REFERENCE_FLOOR:
                problems.append(f"{unit}: action-aware linear reference {row} is {rows[row]:.3g} < {REFERENCE_FLOOR:g}: hand the "
                                "table to the prereg thread and Jerry BEFORE any run's collapse mark is read")
        table[unit] = rows
    return table, problems


def manifest_runs(manifest):
    runs = [tuple(r) for r in manifest.get("runs") or [] if r[1] in jobs.UNITS]
    if not runs:
        raise SystemExit("the manifest lists no run of the five systems or the double-well unit")
    return runs


def comparators(manifest):
    return set(manifest.get("replacement", {}).get("arms") or [])


def collect(results, manifest, dropped=frozenset()):
    """Manifest runs plus every replacement run whose directory exists; with their status. Runs in `dropped` (a validated
    contingency record) are settled as missing placeholders without reading anything."""
    root = Path(results)
    runs = []
    reserve_arms = comparators(manifest)
    planned = manifest_runs(manifest)
    keys = {(a, u) for a, u, _ in planned}
    items = list(planned) + [(a, u, s) for a, u in sorted(keys) if a in reserve_arms for s in RESERVE
                             if (root/u/f"seed{s}"/jobs.ARMS[a].condition).is_dir()]
    problems = []
    for arm, unit, seed in items:
        cond = jobs.ARMS[arm].condition
        run_dir = root/unit/f"seed{seed}"/cond
        path = root/"action-check"/unit/f"seed{seed}"/f"{cond}.json"
        run = dict(arm=arm, unit=unit, seed=seed, reserve=seed in RESERVE, file=str(path))
        if (arm, unit, seed) in dropped:
            run.update(r_col=None, status=DROPPED)
        elif not path.exists():
            run.update(r_col=None, status=UNCHECKED)
        else:
            r, extra, bad = read_report(path, arm, unit, seed, run_dir)
            if bad:
                problems.append(f"{path}: {'; '.join(bad)}")
            lost = extra.get("lost")
            run.update(extra, r_col=r, status=(UNDEFINED if bad else lost) if lost else
                       UNDEFINED if r is None else COLLAPSED if r < THRESHOLD else OK)
        runs.append(run)
    return runs, problems


def plan(statuses, control, original_seeds=ORIGINAL):
    original = [statuses.get(s) for s in original_seeds]
    c = sum(x == COLLAPSED for x in original)
    out = dict(collapsed_original=c, next_reserve=None, conditional_seeds=None, examined_reserves=[])
    if any(x == DROPPED for x in original):
        out.update(why="seeds cut by the compute contingency are missing placeholders: no replacement, no conditional version")
        return out
    if any(x in LOST for x in original):
        out.update(why="an original run has no selected checkpoint (not applicable): no replacement, no conditional version")
        return out
    if any(x not in (OK, COLLAPSED) for x in original):
        out.update(why="an original run has no collapse mark yet: complete it first")
        return out
    if c == 0:
        out.update(why="all original runs not collapsed", conditional_seeds=list(original_seeds))
        return out
    if c == 3:
        out.update(why="all three original runs collapsed: no replacement (prereg v1.1 section 8.2.4)")
        return out
    if not control:
        out.update(why="our arm or an ablation arm: no replacement; the collapse is reported")
        return out
    n = 3-c
    for i, seed in enumerate(RESERVE):
        if n >= 3 or n+len(RESERVE)-i < 3:
            break
        status = statuses.get(seed)
        if status is not None:
            out["examined_reserves"].append(seed)
        if status in LOST:
            out.update(why=f"replacement {seed} has no selected checkpoint: stop, three non-collapsed runs cannot be reached")
            return out
        if status not in (OK, COLLAPSED):
            out.update(next_reserve=seed, why=f"{c} original run(s) collapsed: run replacement seed {seed}"
                       + (" (its run exists: run its action check)" if status in (UNCHECKED, UNDEFINED) else ""))
            return out
        n += status == OK
    if n >= 3:
        out.update(why="three non-collapsed runs after replacement",
                   conditional_seeds=[s for s in ORDER if statuses.get(s) == OK][:3])
    else:
        out.update(why=f"only {n} non-collapsed runs can be reached: stop")
    return out


def table(runs, manifest):
    control = comparators(manifest)
    by = {}
    for r in runs:
        by.setdefault((r["arm"], r["unit"]), {})[r["seed"]] = r["status"]
    seeds = tuple(manifest.get("seeds") or ORIGINAL)
    plans = {f"{a}:{u}": plan(st, a in control, seeds) for (a, u), st in sorted(by.items())}
    reserve = [f"{k}:{p['next_reserve']}" for k, p in plans.items() if p["next_reserve"]]
    return plans, reserve


def excluded(runs) -> dict:
    """E3's exclusion file: {unit dir: [arm names]}, the arms with a diverged or early-stopped run on that unit (the
    judge does not report the contrasts that involve them; diverged.json / stopped_early.json keep the seeds)."""
    out = {}
    for r in runs:
        if r["status"] in (DIVERGED, STOPPED):
            out.setdefault(r["unit"], set()).add(r["arm"])
    return {u: sorted(a) for u, a in sorted(out.items())}


def write_outputs(out, runs, plans, reserve, problems, refs):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    r_col, code = {}, {}
    for r in runs:
        r_col.setdefault(r["unit"], {}).setdefault(r["arm"], {})[str(r["seed"])] = r["r_col"]
        code.setdefault(r["unit"], {}).setdefault(r["arm"], {})[str(r["seed"])] = r.get("code")
    lost = lambda word: [[r["arm"], r["unit"], r["seed"]] for r in runs if r["status"] == word]   # noqa: E731
    files = {"r_col.json": r_col, "action_check_code.json": code, "diverged.json": lost(DIVERGED),
             "stopped_early.json": lost(STOPPED),
             "excluded.json": excluded(runs),
             "collapse.json": dict(format="stage1-v3-collapse/1", threshold=THRESHOLD, runs=runs, plans=plans,
                                   reserve=reserve, problems=problems, references=refs)}
    for name, body in files.items():
        (out/name).write_text(json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    f = lambda x: "" if x is None else f"{x:.3g}"      # noqa: E731
    lines = ["# Stage 1 v3 action-path collapse table (validation split)", "",
             f"Collapsed <=> r_col = overall {KEY} < {THRESHOLD:g}.", "",
             "| unit | arm | seed | r_col | status |", "|---|---|---|---|---|"]
    lines += [f"| {r['unit']} | {r['arm']} | {r['seed']} | {f(r['r_col'])} | {r['status']} |" for r in runs]
    lines += ["", "## Plans", ""] + [f"- {k}: {p['why']}" for k, p in plans.items()]
    lines += ["", "## Replacement runs to add", "", ("--reserve " + ",".join(reserve)) if reserve else "none"]
    if any(r["status"] == STOPPED for r in runs):
        lines += ["", "ATTENTION: runs stopped by the consistency-share check: report them to the prereg thread and Jerry."]
    if problems:
        lines += ["", "## Problems", ""] + [f"- {x}" for x in problems]
    (out/"collapse.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def guards_job(token) -> bool:
    """True when argparse (allow_abbrev) would read `token` as action_check.py's --job: --job, --job=X and the prefixes
    --j / --jo, with or without '=X' (Codex STAGE1V3-fix2 P3-1)."""
    name = str(token).split("=", 1)[0]
    return name.startswith("--") and len(name) > 2 and "--job".startswith(name)


def action_check_argv(run_dir, arm, rest) -> list:
    """tools/action_check.py run on the run's selected attempt (Codex STAGE1V3-1c E): the same attempt whose directories
    read_report accepts as job_dir, resolved when the line runs (run_jobs.py rewrites no positional run directory)."""
    if arm not in jobs.ARMS:
        raise SystemExit(f"--arm must be one of {', '.join(jobs.ARMS)}, not {arm!r}")
    start = selected_attempt(run_dir)
    if start is None:
        raise SystemExit(f"{run_dir}: no training attempt (neither the run nor a -resumeN directory exists)")
    if any(guards_job(x) for x in rest):
        raise SystemExit("--action-check chooses --job itself (the selected attempt); do not pass it after '--' "
                         "(neither --job, --job=..., nor an abbreviation such as --jo)")
    return [sys.executable, str(TOOLS/"action_check.py"), "run", "--job", str(start), *rest]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, help="execution_manifest.json (every mode except --action-check)")
    p.add_argument("--action-check", type=Path, metavar="RUN_DIR", help="run tools/action_check.py run --job on RUN_DIR's "
                   "selected attempt (newest -resumeN), with the arguments after '--'")
    p.add_argument("--arm", help="arm of --action-check (make_stage1_v3_jobs.ARMS)")
    p.add_argument("passthrough", nargs="*", help="after '--': arguments for tools/action_check.py run")
    p.add_argument("--results", type=Path, help="results root of the method (make_stage1_v3_jobs.results_root)")
    p.add_argument("--references", type=Path, help="reference-predictor directory (<unit>-validation/<row>.json)")
    p.add_argument("--output", type=Path)
    p.add_argument("--require-clear", action="store_true", help="reference gate only (reads no Stage 1 run)")
    p.add_argument("--require-complete", action="store_true", help="exit 1 unless every run has a settled collapse mark")
    p.add_argument("--require-reserve", help="arm:unit:seed,...: exit 1 unless each is the plan's next replacement")
    p.add_argument("--reference-correction-done", help="the prereg section where a low-reference correction was recorded")
    a = p.parse_args(argv)
    if a.action_check is not None:
        if a.arm is None:
            p.error("--action-check needs --arm")
        cmd = action_check_argv(a.action_check, a.arm, a.passthrough)
        print(f"action check of the selected attempt: {cmd[4]}", flush=True)
        raise SystemExit(subprocess.run(cmd, check=False).returncode)
    if a.passthrough:
        p.error(f"unrecognized arguments: {' '.join(a.passthrough)} (arguments after '--' are for --action-check only)")
    if a.manifest is None:
        p.error("--manifest is required")
    manifest = _json(a.manifest)
    if not isinstance(manifest, dict) or manifest.get("format") != "stage1-v3-manifest/1":
        raise SystemExit(f"{a.manifest} is not a Stage 1 v3 execution manifest")
    units = sorted({u for _, u, _ in manifest_runs(manifest)}, key=jobs.UNITS.index)
    if a.references is None:
        raise SystemExit("--references is required: no Stage 1 r_col is read before the reference table is clear")
    refs, ref_problems = reference_table(a.references, units)
    if ref_problems and not a.reference_correction_done:
        raise SystemExit("reference gate: STOP, read no run's r_col:\n" + "\n".join(f"- {x}" for x in ref_problems))
    if a.require_clear:
        print(f"reference gate clear for {', '.join(units)}")
        return
    if a.results is None:
        raise SystemExit("--results is required")
    dropped = jobs.read_contingency(a.manifest)
    runs, problems = collect(a.results, manifest, dropped)
    if a.require_reserve:
        plans, reserve = table(runs, manifest)
        missing = [x for x in a.require_reserve.split(",") if x not in reserve]
        if missing:
            raise SystemExit(f"not the next replacement of the collapse plan (now: {reserve or 'none'}): {missing}")
        print(f"replacement runs are the plan's next step: {a.require_reserve}")
        return
    if a.require_complete:
        open_runs = [f"{r['arm']}:{r['unit']}:{r['seed']} ({r['status']})" for r in runs if r["status"] not in SETTLED]
        if open_runs:
            raise SystemExit("runs without a settled collapse mark (produce no answer sheet):\n" + "\n".join(open_runs))
        print(f"every run has its collapse mark ({len(runs)} runs)")
        return
    if a.output is None:
        raise SystemExit("--output is required for the table")
    plans, reserve = table(runs, manifest)
    write_outputs(a.output, runs, plans, reserve, problems, refs)
    print(f"collapse table: {a.output}/collapse.md" + (f"; add --reserve {','.join(reserve)}" if reserve else ""))


if __name__ == "__main__":
    main()

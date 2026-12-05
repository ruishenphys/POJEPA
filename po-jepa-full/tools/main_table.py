"""Main results table (evaluation only, CPU, reads JSON): the main score and the physical-quantity score side by side,
with the reference rows "copy the start frame", "mean frame" and "linear extrapolation".

Jerry 2026-12-05 (decision card of the thread "how much headroom is left"): the physical-quantity metric becomes a second
main metric next to the main score, and the main table gets the mean-frame and linear-extrapolation reference rows.

Input: `tools/action_check.py run` reports on the TEST split (kind "action_check", one per trained job) and the reports
of the reference predictors in the same format (condition "reference:<name>", written by tools/reference_predictors.py,
one per reference). Every input of one dataset must share the truth file, the probe and the windows; anything else is
refused, because the two metrics are only comparable on identical windows read by one probe.

Definitions, per evaluated window w (grid 16, direct prediction, T in {1, 2, 4, 8} control cycles, every test trajectory x
registered start: the windows of runbook §1b), with P = the prediction exactly as the main evaluation makes it
(action_check key "main"), z = start frame, z* = real future frame, y = the simulator's true end state in
state_readout.target units (pixels for the particle scenes, field L2 for advection_diffusion), R = the frozen train-split
state-readout probe (runtime.state_readout, ridge on real features):
  main score       gain_T = 1 - mean_w d(P, z*) / mean_w d(z, z*)      d = future_jepa_distance (per-token LN, mean |.|)
                   score  = mean of gain_T over the four T, in percent  (the runbook §1b score; action_check checks
                   error:main against the job's stored future_jepa_distance: column "check")
  physical error   e_T = mean_w ||R(P) - y||                           (action_check key readout:main)
  physical score   pgain_T = 1 - e_T / c_T,  c_T = mean_w ||R(z) - y||  (the same probe reading the copied start frame:
                   the reference row reference:identity), pscore = mean of pgain_T over the four T, in percent.
                   Both sides go through the same probe, so 0 = no better than not moving, as for the main score.
  probe floor      f_T = mean_w ||R(z*) - y||: the probe on the REAL future features, a reference row (key name kept
                   from action_check). It is NOT a lower bound of e_T and its pgain is NOT an upper bound of the physical
                   score (Codex MT1): a predicted feature can cancel part of the probe's own bias and read closer to y
                   than the real frame does. A predictor below it shows neither an error in the code nor more physical
                   truth by that fact alone.
Caveat (action_check.READOUT_NOTE): the probe is fitted on real features; a prediction can lie off that distribution,
where R is not validated. The physical score is a reading of the prediction through one fixed linear probe, not a
measurement of an internal state.

Reports written before readout:main existed (2026-12-05) only have readout:real (the executed actions on the common
segmentation of the action check, which can move the prediction: relative_shift:main). Such a report is used with
readout:real and the row says so ("source real"); rerun action_check with the current code to get "main".

Provenance (Codex MT1): every input must carry the truth file's SHA-256 and the probe's weight and probe.json SHA-256
(64 hex characters, not just "equal across inputs"), and the probe must be a train-split probe (probe.split == "train").
Per-window agreement: identity distance within IDENTITY_TOLERANCE (absolute); probe floor within FLOOR_TOLERANCE x
max(1, |floor|), i.e. absolute 1e-9 below 1 and relative 1e-9 above.
Denominators: a duration whose copy-start readout c_T (or identity distance) is 0 has no gain; the table says so in its
problems and shows "0 分母" instead of a number. No epsilon is added. Small but non-zero denominators are used as they
are; the identity row shows c_T next to the score, read the raw errors with it.

Seeds: rows with the same dataset, condition, variant and number of updates are one line (mean over seeds, the seed SD
of the score next to it); per-seed numbers are in main_table.json. Two inputs of one line with the same seed (e.g. a
report and an archived copy found under another path) are refused: they would count twice. Reference rows have no seed
and must be unique per line.

Usage:
  python tools/main_table.py --inputs <dir or JSON> [<dir or JSON> ...] --output <dir>
Directories are searched recursively for *.json with kind "action_check". Writes <output>/main_table.json and
<output>/MAIN_TABLE.md (refuses to overwrite). Nothing here is a scientific conclusion until checked by hand.
"""
import argparse
import json
from pathlib import Path
import re
import statistics

DURATIONS = ("1", "2", "4", "8")
SHA256 = re.compile(r"[0-9a-f]{64}")
IDENTITY = "reference:identity"
REFERENCE_PREFIX = "reference:"
IDENTITY_TOLERANCE = 1e-6        # the per-window identity distance must agree across inputs (same windows, same features)
FLOOR_TOLERANCE = 1e-9           # the per-window probe floor must agree across inputs (same probe, same targets)
NAMES = {"reference:identity": "不动（复制起点帧）", "reference:mean_frame": "平均画面（训练集 LN 平均帧，不看输入）"}


def reference_name(condition):
    """Display name of a reference row; the linear-extrapolation rows keep the rc_r1.py row names (dmd_noact_r, dmdS_r)."""
    if condition in NAMES:
        return NAMES[condition]
    name = condition[len(REFERENCE_PREFIX):]
    for prefix, text in (("dmd_noact_r", "线性外推（不看动作）"), ("dmdS_r", "线性外推（看动作，按列标准化）"),
                         ("dmd_r", "线性外推（看动作）")):
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return f"{text}，秩 {name[len(prefix):]}"
    return name


def find_reports(paths):
    """action_check reports under the given files and directories, in a fixed order, each once."""
    found = []
    for path in paths:
        path = Path(path)
        files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        for f in files:
            try:
                report = json.loads(f.read_text())
            except (OSError, ValueError):
                if path.is_dir():
                    continue
                raise SystemExit(f"{f}: not a readable JSON file")
            if isinstance(report, dict) and report.get("kind") == "action_check":
                found.append((f.resolve(), report))
            elif not path.is_dir():
                raise SystemExit(f"{f}: not an action_check report")
    seen, out = set(), []
    for f, r in found:
        if f not in seen:
            seen.add(f); out.append((f, r))
    return out


def window_key(row):
    return (row["trajectory_id"], row["start_tick"], float(row["duration_cycles"]))


def label(report):
    """(condition, variant text, updates): one line of the table."""
    variant = report.get("variant") or {}
    text = ",".join(f"{k}={variant[k]}" for k in sorted(variant)) if isinstance(variant, dict) else str(variant)
    return report["condition"], text, report.get("updates")


def _mean(xs):
    return sum(xs)/len(xs) if xs else None


def per_duration(rows, key):
    """{T: mean of values[key] over the windows of duration T}."""
    return {t: _mean([r["values"][key] for r in rows if f"{float(r['duration_cycles']):g}" == t]) for t in DURATIONS}


def gains(errors, denominators):
    """{T: 1 - error_T / denominator_T} (None where undefined) and their mean over the four T (None if any is)."""
    g = {t: None if errors[t] is None or not denominators.get(t) else 1.-errors[t]/denominators[t] for t in DURATIONS}
    return g, (None if any(v is None for v in g.values()) else sum(g.values())/len(g))


def readout_source(report):
    rows = report["rows"]
    if all("readout:main" in r["values"] for r in rows):
        return "main"
    if all("readout:real" in r["values"] for r in rows):
        return "real"
    return None


def check_group(dataset, reports):
    """Refuse inputs of one dataset that are not on the same split, truth, probe and windows; return the shared parts."""
    problems = []
    for f, r in reports:
        if r.get("split") != "test":
            raise SystemExit(f"{f}: split {r.get('split')}; the main table reads test-split reports only")
        if r.get("limit") is not None:
            raise SystemExit(f"{f}: run with --limit {r['limit']} (a trial); the main table needs every test window")
        if not r.get("probe"):
            raise SystemExit(f"{f}: run without --probe; the physical score needs the probe readout")
        for what, value in (("truth_sha256", r.get("truth_sha256")), ("probe.weight_sha256", r["probe"].get("weight_sha256")),
                            ("probe.probe_json_sha256", r["probe"].get("probe_json_sha256"))):
            if not isinstance(value, str) or not SHA256.fullmatch(value):
                raise SystemExit(f"{f}: {what} is missing or not a SHA-256; the inputs cannot be bound to one truth and probe")
        if r["probe"].get("split") != "train":
            raise SystemExit(f"{f}: probe split {r['probe'].get('split')!r}; the main table uses a train-split probe")
        if readout_source(r) is None:
            raise SystemExit(f"{f}: rows without readout values")
        for t in DURATIONS:
            if not r.get("by_duration", {}).get(t):
                raise SystemExit(f"{f}: no windows of duration {t}")
    first_file, first = reports[0]
    for what, get in (("truth file", lambda r: r.get("truth_sha256")),
                      ("probe", lambda r: (r["probe"].get("weight_sha256"), r["probe"].get("probe_json_sha256"))),
                      ("units", lambda r: r.get("units"))):
        values = {get(r) for _, r in reports}
        if len(values) != 1:
            raise SystemExit(f"{dataset}: the inputs differ in their {what}: " + "; ".join(f"{f.name}: {get(r)}" for f, r in reports))
    keys = [window_key(row) for row in first["rows"]]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{first_file}: repeated windows")
    base = {window_key(row): row["values"] for row in first["rows"]}
    for f, r in reports[1:]:
        if [window_key(row) for row in r["rows"]] != keys:
            raise SystemExit(f"{dataset}: {f} is not on the windows of {first_file}")
        for row in r["rows"]:
            v, b = row["values"], base[window_key(row)]
            if abs(v["identity"]-b["identity"]) > IDENTITY_TOLERANCE:
                raise SystemExit(f"{dataset}: {f} window {window_key(row)}: identity distance {v['identity']} differs from "
                                 f"{b['identity']} in {first_file.name} (other features?)")
            if abs(v["floor"]-b["floor"]) > FLOOR_TOLERANCE*max(1., abs(b["floor"])):
                raise SystemExit(f"{dataset}: {f} window {window_key(row)}: probe floor differs (other probe or truth?)")
    return dict(windows=len(keys), truth_sha256=first.get("truth_sha256"), probe=first["probe"], units=first.get("units"),
                readout_note=first.get("readout_note")), problems


def report_line(f, r, identity_distance, copy_readout):
    """Per-input numbers: main score, physical score, the per-duration parts and the stored-evaluation check."""
    rows = r["rows"]
    source = readout_source(r)
    main_gain, score = gains(per_duration(rows, "error:main"), identity_distance)
    error = per_duration(rows, f"readout:{source}")
    phys_gain, phys = (gains(error, copy_readout) if copy_readout else ({t: None for t in DURATIONS}, None))
    check = r.get("evaluation_check")
    reference = r["condition"].startswith(REFERENCE_PREFIX)
    status = ("reference" if reference else "no stored evaluation" if check is None else
              "ok" if check.get("agrees") else "DIFFERS")
    return dict(file=str(f), condition=r["condition"], seed=r.get("seed"), updates=r.get("updates"), variant=label(r)[1],
                job_dir=r.get("job_dir"), best=r.get("best"), main_gain=main_gain, main_score=score,
                physical_error=error, physical_gain=phys_gain, physical_score=phys, readout_source=source,
                relative_shift_main=(r.get("overall") or {}).get("relative_shift:main"), check=status)


def _seed_mean(lines, key, t=None):
    xs = [(x[key] if t is None else x[key][t]) for x in lines]
    return None if any(v is None for v in xs) else sum(xs)/len(xs)


def build(reports):
    """{dataset: table} from (file, report) pairs."""
    by_dataset = {}
    for f, r in reports:
        by_dataset.setdefault(r.get("dataset"), []).append((f, r))
    tables = {}
    for dataset, group in sorted(by_dataset.items(), key=lambda kv: str(kv[0])):
        shared, problems = check_group(dataset, group)
        rows0 = group[0][1]["rows"]
        identity_distance = per_duration(rows0, "identity")
        floor = per_duration(rows0, "floor")
        identity = [r for _, r in group if r["condition"] == IDENTITY]
        if len(identity) > 1:
            raise SystemExit(f"{dataset}: more than one {IDENTITY} report")
        copy_readout = None
        if identity:
            src = readout_source(identity[0])
            copy_readout = per_duration(identity[0]["rows"], f"readout:{src}")
        else:
            problems.append(f"no {IDENTITY} report: the physical score (its denominator) is not computed")
        lines = [report_line(f, r, identity_distance, copy_readout) for f, r in group]
        for x in lines:
            if x["check"] == "DIFFERS":
                problems.append(f"{x['file']}: error:main differs from the job's stored evaluation (not the checkpoint the "
                                "main evaluation scored?); its line is marked")
            if x["check"] == "no stored evaluation":
                problems.append(f"{x['file']}: no stored test evaluation to check error:main against; its line is marked")
            if x["readout_source"] == "real" and not x["condition"].startswith(REFERENCE_PREFIX):
                problems.append(f"{x['file']}: physical error from readout:real (written before readout:main existed)")
        merged = {}
        for x in lines:
            merged.setdefault((x["condition"], x["variant"], x["updates"]), []).append(x)
        for key, xs in merged.items():
            seeds = [x["seed"] for x in xs]
            if len(set(seeds)) != len(seeds):
                raise SystemExit(f"{dataset}: {key[0]} ({key[1] or 'no variant'}, {key[2]} updates) has more than one input "
                                 f"for one seed (would count twice): " + "; ".join(f"seed {x['seed']}: {x['file']}" for x in xs))
        for name, values in (("copy-start readout (physical denominator)", copy_readout), ("identity distance", identity_distance)):
            for t in DURATIONS:
                if values is not None and values[t] == 0:
                    problems.append(f"T={t}: {name} is 0, so that gain is not defined (shown as 0 分母)")
        table_rows = []
        for (condition, variant, updates), xs in merged.items():
            reference = condition.startswith(REFERENCE_PREFIX)
            scores = [x["main_score"] for x in xs]
            table_rows.append(dict(
                kind="reference" if reference else "model", condition=condition, variant=variant, updates=updates,
                name=reference_name(condition) if reference else condition, seeds=sorted(x["seed"] for x in xs if x["seed"] is not None),
                count=len(xs),
                main_score=_seed_mean(xs, "main_score"), main_score_seed_sd=statistics.stdev(scores) if len(xs) > 1 and None not in scores else None,
                main_gain={t: _seed_mean(xs, "main_gain", t) for t in DURATIONS},
                physical_score=_seed_mean(xs, "physical_score"),
                physical_gain={t: _seed_mean(xs, "physical_gain", t) for t in DURATIONS},
                physical_error={t: _seed_mean(xs, "physical_error", t) for t in DURATIONS},
                readout_source=sorted({x["readout_source"] for x in xs}), check=sorted({x["check"] for x in xs}), per_input=xs))
        order = {IDENTITY: 0, "reference:mean_frame": 1}
        table_rows.sort(key=lambda row: (row["kind"] != "reference", order.get(row["condition"], 2), row["condition"],
                                         row["variant"], row["updates"] if row["updates"] is not None else -1))
        floor_gain, floor_score = gains(floor, copy_readout) if copy_readout else ({t: None for t in DURATIONS}, None)
        tables[dataset] = dict(**shared, identity_distance=identity_distance, copy_readout=copy_readout,
                               probe_floor=dict(error=floor, physical_gain=floor_gain, physical_score=floor_score),
                               rows=table_rows, problems=problems)
    return tables


def _pct(x):
    return "—" if x is None else f"{100*x:.1f}"


def _num(x):
    return "—" if x is None else f"{x:.3g}"


def markdown(tables):
    lines = ["# 主结果表", "",
             "主指标和物理量指标并列（Jerry 2026-12-05 定）。定义见 `tools/main_table.py` 文件头。未经人工核对，不构成科学结论。", "",
             "- 主指标：16×16、直接预测、T = 1/2/4/8，增益 = 1 − 预测的未来 JEPA 距离 / 复制起点帧的距离，四个时长取平均（运行手册 §1b）。",
             "- 物理量指标：同一个冻结的训练集探针读预测出来的特征，和仿真真值比的误差（每个时长的平均）；物理量增益 = 1 − 误差 / 复制起点帧经同一探针读出的误差，四个时长取平均。",
             "- 探针读真实未来特征：探针读真实未来帧的误差，是参照，不是下界；预测的读出误差可以比它小（预测特征可能抵消探针自身的偏差），低于它本身不说明代码有错，也不说明物理更真。",
             "- 参照行不是参数匹配的对手：平均画面不看输入；线性外推存了一个主成分基（几千万个数），不训练网络。", ""]
    for dataset, t in tables.items():
        units = t["units"]
        copy = t["copy_readout"]

        def cell(value, denominators, d):
            """A per-duration gain; "0 分母" where the denominator is 0 (not the same as missing: "—")."""
            return "0 分母" if value is None and denominators is not None and denominators[d] == 0 else _pct(value)
        lines += [f"## {dataset}", "",
                  f"测试窗口 {t['windows']} 个；探针 {t['probe'].get('kind')}（训练集拟合，交叉验证 R² {_num(t['probe'].get('cv_r2'))}）；"
                  f"读出单位 {units}。", "",
                  "| 行 | 种子 | 主指标 % | 种子间 SD | 主 T=1 | T=2 | T=4 | T=8 | 物理量 % | 物理 T=1 | T=2 | T=4 | T=8 | "
                  f"读出误差 T=1 [{units}] | T=2 | T=4 | T=8 | 核对 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in t["rows"]:
            name = row["name"] + (f"（{row['variant']}）" if row["variant"] else "") + \
                (f" @{row['updates']}" if row["kind"] == "model" and row["updates"] is not None else "")
            check = ", ".join(c for c in row["check"] if c != "reference") or ""
            if row["kind"] == "model" and row["readout_source"] != ["main"]:
                check = (check+"；" if check else "")+"读出来自 real"
            if check and check != "ok":
                check = "⚠ "+check
            lines.append(f"| {name} | {row['count'] if not row['seeds'] else ','.join(map(str, row['seeds']))} | "
                         f"{_pct(row['main_score'])} | {_pct(row['main_score_seed_sd'])} | "
                         + " | ".join(cell(row["main_gain"][d], t["identity_distance"], d) for d in DURATIONS)
                         + f" | {_pct(row['physical_score'])} | "
                         + " | ".join(cell(row["physical_gain"][d], copy, d) for d in DURATIONS) + " | "
                         + " | ".join(_num(row["physical_error"][d]) for d in DURATIONS) + f" | {check} |")
        f = t["probe_floor"]
        lines.append("| 探针读真实未来帧（参照，不是下界） | — | — | — | — | — | — | — | " + _pct(f["physical_score"]) + " | "
                     + " | ".join(cell(f["physical_gain"][d], copy, d) for d in DURATIONS) + " | "
                     + " | ".join(_num(f["error"][d]) for d in DURATIONS) + " |  |")
        if t["problems"]:
            lines += ["", "⚠ 核对提示：", ""] + [f"- {p}" for p in t["problems"]]
        if t.get("readout_note"):
            lines += ["", f"读出说明：{t['readout_note']}"]
        lines.append("")
    return "\n".join(lines)+"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", nargs="+", type=Path, required=True, help="action_check reports (files or directories)")
    p.add_argument("--output", type=Path, required=True, help="output directory")
    a = p.parse_args(argv)
    reports = find_reports(a.inputs)
    if not reports:
        raise SystemExit("no action_check report found")
    out_json, out_md = a.output/"main_table.json", a.output/"MAIN_TABLE.md"
    if out_json.exists() or out_md.exists():
        raise SystemExit(f"{a.output} already holds a main table, not overwriting")
    tables = build(reports)
    a.output.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(dict(kind="main_table", tables=tables, inputs=[str(f) for f, _ in reports],
                                        scientific_conclusions_verified=False), indent=1, ensure_ascii=False, allow_nan=False))
    out_md.write_text(markdown(tables), encoding="utf-8")
    problems = sum(len(t["problems"]) for t in tables.values())
    print(f"{len(reports)} reports, {len(tables)} datasets, {problems} problems -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

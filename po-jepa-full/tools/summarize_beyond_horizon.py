"""Summary of tools/beyond_horizon.py reports (evaluation only, 2026-12-02; validity and inventory rules 2026-12-03).

Reads every <results>/<label>/<scene>/seed<seed>/<condition>.json written by tools/beyond_horizon.py (label is the
task table's name for where the checkpoint came from, e.g. c3-supp-be, v7.1).

Which reports count (Codex BH1):
- inventory: by default the expected reports are the 28 cells of the task table
  (tools/make_small_validation_jobs.py beyond_cells(): label, scene, seed, condition, routes, splits). Every expected
  cell is ok, missing or invalid; when no report exists at all (or --results does not exist), all 28 are listed as
  missing. A report that is not in the table is refused. `--inventory none` skips the table (ad hoc use): the summary
  then says at its top, in every case, that completeness was not checked, and it needs at least one report.
- a report is invalid when its status is not "passed" (its equivalence check with the formal evaluation failed, or it
  recorded an execution error), or when its routes or splits differ from the task table. Invalid reports are listed with
  their problems and never enter a mean, a route choice or a comparison.
- a model (label, condition) on a scene is complete only when all of its expected seeds are ok. Comparisons are computed
  only between complete models; otherwise the comparison row carries no numbers and says what is missing. A three-seed
  result is never silently replaced by fewer seeds.
The files are written in every case; the exit status is 1 when any expected report is missing or invalid.

For each valid report and each T one "main route" is fixed and reported on the test split next to every computed route:
- PO-JEPA conditions (po_jepa_*): unit, the stepwise rollout. Stepwise prediction is the method being compared; this is
  fixed in advance, not chosen on data.
- identity: direct (the start features themselves).
- every other model (Transformer + consistency, V-JEPA 2-AC small / official): the route with the lowest validation mean
  among its computed routes that have no failure on validation, per seed and per T (Jerry's decision card, 2026-12-02:
  choose on validation, report on test). The test-best route is listed as an oracle reference only.

Comparisons, per scene and T, of every complete PO-JEPA model against every other complete model (main routes, test):
- each model's value on a trajectory is first averaged over its seeds; a trajectory where any seed's main route failed
  (numerically) on either side is left out and counted (failed_pairs). So the comparison is over the trajectories where
  both sides succeeded, which can differ from the per-route means in the model table (those use each route's own finite
  values and say how many failed);
- ratio = mean_PO / mean_base - 1 over those trajectories (negative = PO-JEPA better), the fraction of trajectories where
  PO-JEPA is better, and a 95% percentile bootstrap interval of the ratio of means (2,000 resamples of trajectories,
  numpy seed 0). The interval reflects trajectory sampling only, not seed-to-seed variation (PO-JEPA has one seed here).

Within a scene every valid report must use the same test trajectories, the same cache (encode report SHA) and the same
per-trajectory manifests; otherwise the summary is refused.

Usage:
  python tools/summarize_beyond_horizon.py --results ../../results-small-validation/beyond-horizon \\
      --output ../../results-small-validation/beyond-horizon-summary
writes summary.json and summary.md into --output. An existing --output folder is kept as <output>.previousN (as
tools/summarize_addon.py does), so tools/run_jobs.py can run the summary again after more reports arrive.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROUTE_ORDER = ("unit", "direct", "window8")
BOOTSTRAP, BOOTSTRAP_SEED = 2000, 0


def family(condition):
    if condition.startswith("po_jepa"):
        return "po_jepa"
    if condition == "identity":
        return "identity"
    return "baseline"


def table_inventory():
    """{(label, scene, seed, condition): (routes, splits)} from the task table."""
    spec = importlib.util.spec_from_file_location("make_small_validation_jobs", ROOT/"tools/make_small_validation_jobs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {(label, scene, seed, condition): (tuple(routes.split(",")), tuple(splits.split(",")))
            for _, label, _, scene, seed, condition, routes, splits in module.beyond_cells()}


def load_reports(results, expected=None):
    """Returns (cells, times). cells: one dict per expected cell (or per report found when expected is None) with
    key = (label, scene, seed, condition), state = ok | missing | invalid, reasons, path and report (None when missing).
    Structural contradictions (wrong location, --limit runs, unexpected reports, different grids, trajectories or caches
    among the valid reports of a scene) raise ValueError."""
    found = {}
    for path in sorted(Path(results).glob("*/*/seed*/*.json")):
        label, scene, seed_dir = path.parts[-4], path.parts[-3], path.parts[-2]
        r = json.loads(path.read_text())
        if r.get("kind") != "beyond_horizon":
            continue
        if r["condition"] != path.stem or seed_dir != f"seed{r['seed']}" or r["dataset"].rpartition("-")[0] != scene:
            raise ValueError(f"{path}: file location disagrees with the report (condition, seed or scene)")
        key = (label, scene, r["seed"], r["condition"])           # unique: all four parts are fixed by the path
        if r["counts"].get("limit") is not None:
            raise ValueError(f"{path}: run with --limit (quick look), not for the summary")
        found[key] = (path, r)
    if not found and expected is None:                            # with an inventory, "all missing" is a result to write down
        raise ValueError(f"no beyond_horizon reports under {results}")
    if expected is not None and set(found) - set(expected):
        raise ValueError(f"reports that are not in the task table: {sorted(set(found)-set(expected))[:5]}")
    cells = []
    for key in (sorted(found) if expected is None else sorted(expected)):
        if key not in found:
            cells.append(dict(key=key, state="missing", reasons=["no report"], path=None, report=None))
            continue
        path, r = found[key]
        reasons = []
        if r.get("status") != "passed":
            reasons.append("status " + str(r.get("status")) + ": " + "; ".join(r.get("problems") or ["no problem text"]))
        if expected is not None:
            routes, splits = expected[key]
            got = (tuple(r["definitions"].get("routes", ())), tuple(r["definitions"].get("splits", ())))
            if got != (routes, splits):
                reasons.append(f"routes/splits {got} differ from the task table {(routes, splits)}")
        cells.append(dict(key=key, state="invalid" if reasons else "ok", reasons=reasons, path=str(path), report=r))
    valid = [c for c in cells if c["state"] == "ok"]
    times = {tuple(c["report"]["definitions"]["times"]) for c in valid}
    if len(times) > 1:
        raise ValueError("reports use different time grids")
    for scene, group in _by_scene(valid).items():
        ids = {tuple((r["trajectory_id"], r["manifest_sha256"]) for r in c["report"]["rows"]["test"]) for c in group}
        caches = {c["report"]["cache_identity"]["encode_report_sha256"] for c in group}
        if len(ids) != 1 or len(caches) != 1:
            raise ValueError(f"reports of {scene} use different test trajectories, manifests or caches")
    return cells, (list(times.pop()) if times else [])


def _by_scene(cells):
    out = {}
    for c in cells:
        out.setdefault(c["key"][1], []).append(c)
    return out


def routes_at(report, t):
    names = set(report["means"]["test"])
    return [r for r in ROUTE_ORDER if f"{r}:T={t:g}" in names]


def main_route(report, t):
    """(route, rule) for one report at time t; see the module docstring."""
    routes = routes_at(report, t)
    fam = family(report["condition"])
    if fam == "po_jepa":
        if "unit" not in routes:
            raise ValueError(f"{report['condition']}: PO-JEPA report without the stepwise route")
        return "unit", "fixed: stepwise"
    if fam == "identity":
        return "direct", "fixed: identity"
    if len(routes) == 1:
        return routes[0], "only route"
    if "validation" not in report["means"]:
        raise ValueError(f"{report['condition']}: several routes but no validation split to choose on")
    val = report["means"]["validation"]
    ok = [r for r in routes if val[f"{r}:T={t:g}"]["failed"] == 0 and val[f"{r}:T={t:g}"]["mean"] is not None]
    if not ok:
        return None, "every route failed on validation"
    return min(ok, key=lambda r: (val[f"{r}:T={t:g}"]["mean"], ROUTE_ORDER.index(r))), "lowest validation mean"


def _values(report, route, t):
    """{trajectory_id: value or None} on the test split."""
    if route is None:
        return {r["trajectory_id"]: None for r in report["rows"]["test"]}
    return {r["trajectory_id"]: r["values"][f"{route}:T={t:g}"] for r in report["rows"]["test"]}


def model_table(cells, times):
    """One row per valid report and T."""
    rows = []
    for c in cells:
        if c["state"] != "ok":
            continue
        r, (label, scene, seed, condition) = c["report"], c["key"]
        for t in times:
            route, rule = main_route(r, t)
            test = r["means"]["test"]
            oracle = [q for q in routes_at(r, t) if test[f"{q}:T={t:g}"]["failed"] == 0]
            rows.append(dict(scene=scene, label=label, condition=condition, seed=seed, T=t, main_route=route, rule=rule,
                             main=None if route is None else test[f"{route}:T={t:g}"]["mean"],
                             main_failed=None if route is None else test[f"{route}:T={t:g}"]["failed"],
                             routes={q: test[f"{q}:T={t:g}"] for q in routes_at(r, t)},
                             validation=None if "validation" not in r["means"] else
                             {q: r["means"]["validation"][f"{q}:T={t:g}"] for q in routes_at(r, t)},
                             test_best=min(oracle, key=lambda q: test[f"{q}:T={t:g}"]["mean"]) if oracle else None))
    return rows


def model_groups(cells):
    """{(scene, label, condition): dict(expected=[seeds], ok=[cells], complete, gaps=[text])}."""
    groups = {}
    for c in cells:
        label, scene, seed, condition = c["key"]
        g = groups.setdefault((scene, label, condition), dict(expected=[], ok=[], gaps=[]))
        g["expected"].append(seed)
        if c["state"] == "ok":
            g["ok"].append(c)
        else:
            g["gaps"].append(f"seed {seed} {c['state']}")
    for g in groups.values():
        g["complete"] = not g["gaps"]
    return groups


def _seed_average(group, t):
    """Per trajectory: the main-route value averaged over the model's seeds (None if any seed failed there)."""
    per_seed = [_values(c["report"], main_route(c["report"], t)[0], t) for c in group["ok"]]
    ids = per_seed[0].keys()
    return {i: (None if any(s[i] is None for s in per_seed) else sum(s[i] for s in per_seed)/len(per_seed)) for i in ids}


def compare(po, base, rng):
    ids = [i for i in po if po[i] is not None and base.get(i) is not None]
    a = np.array([po[i] for i in ids]); b = np.array([base[i] for i in ids])
    out = dict(pairs=len(ids), failed_pairs=len(po)-len(ids))
    if not ids:
        return out
    idx = rng.integers(0, len(ids), size=(BOOTSTRAP, len(ids)))
    ratios = a[idx].mean(1)/b[idx].mean(1)-1
    out.update(po_mean=float(a.mean()), base_mean=float(b.mean()), ratio=float(a.mean()/b.mean()-1),
               po_better_fraction=float((a < b).mean()),
               ratio_ci95=[float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))])
    return out


def comparisons(cells, times):
    groups = model_groups(cells)
    out = []
    for scene in sorted({k[0] for k in groups}):
        here = {k[1:]: g for k, g in groups.items() if k[0] == scene}
        po = sorted(k for k in here if family(k[1]) == "po_jepa")
        others = sorted(k for k in here if family(k[1]) != "po_jepa")
        for t in times:
            for p in po:
                for o in others:
                    gp, go = here[p], here[o]
                    row = dict(scene=scene, T=t,
                               po=dict(label=p[0], condition=p[1], seeds=len(gp["ok"]), expected_seeds=len(gp["expected"])),
                               base=dict(label=o[0], condition=o[1], seeds=len(go["ok"]), expected_seeds=len(go["expected"])))
                    if not (gp["complete"] and go["complete"]):
                        gaps = [f"{k[0]}/{k[1]}: {', '.join(g['gaps'])}" for k, g in ((p, gp), (o, go)) if g["gaps"]]
                        out.append(dict(row, skipped="incomplete: " + "; ".join(gaps)))
                        continue
                    row["base"]["routes"] = sorted({main_route(c["report"], t)[0] or "none" for c in go["ok"]})
                    out.append(dict(row, **compare(_seed_average(gp, t), _seed_average(go, t),
                                                   np.random.default_rng(BOOTSTRAP_SEED))))
    return out


def markdown(cells, table, comps, inventory_checked):
    fmt = lambda v: "fail" if v is None else f"{v:.4f}"
    bad = [c for c in cells if c["state"] != "ok"]
    lines = ["# Beyond-training-horizon comparison", ""]
    if not inventory_checked:
        lines += ["**Completeness against the task table was NOT checked (--inventory none): the reports below are the ones "
                  "that were found, and a missing report or seed is not noticed.**", ""]
    what = "expected reports (task table)" if inventory_checked else "reports found"
    if bad:
        lines += [f"**INCOMPLETE: {len(bad)} of {len(cells)} {what} are missing or invalid. They are not in any number below, "
                  "and comparisons that need them are left empty.**", ""]
        lines += [f"- {c['state']}: {'/'.join(map(str, c['key']))}: {'; '.join(c['reasons'])}" for c in bad] + [""]
    else:
        lines += [f"All {len(cells)} {what} are valid (equivalence with the formal evaluation passed, no execution errors).", ""]
    lines += ["Test split, start tick 0, 16x16, JEPA distance (lower is better). Training durations were T <= 8; "
              "3 and 12 are held-out durations inside the formal evaluation; 16, 24, 32 are beyond it.", "",
              "## Main comparison (PO-JEPA stepwise vs each baseline's main route)", "",
              "Over the test trajectories where both sides' main routes succeeded for every seed (failed pairs counted).", "",
              "| scene | T | PO-JEPA (seeds) | baseline (seeds; route) | PO | base | PO/base-1 | 95% CI | PO better on | failed pairs |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in comps:
        po = f"{c['po']['label']} ({c['po']['seeds']}/{c['po']['expected_seeds']})"
        base = f"{c['base']['label']}/{c['base']['condition']} ({c['base']['seeds']}/{c['base']['expected_seeds']}"
        if "skipped" in c:
            lines.append(f"| {c['scene']} | {c['T']:g} | {po} | {base}) | - | - | - | {c['skipped']} | - | - |")
        elif "ratio" not in c:
            lines.append(f"| {c['scene']} | {c['T']:g} | {po} | {base}; {','.join(c['base']['routes'])}) | - | - | - | no pair succeeded | - | {c['failed_pairs']} |")
        else:
            lines.append(f"| {c['scene']} | {c['T']:g} | {po} | {base}; {','.join(c['base']['routes'])}) | {c['po_mean']:.4f} | "
                         f"{c['base_mean']:.4f} | {100*c['ratio']:+.1f}% | [{100*c['ratio_ci95'][0]:+.1f}%, {100*c['ratio_ci95'][1]:+.1f}%] | "
                         f"{100*c['po_better_fraction']:.0f}% | {c['failed_pairs']} |")
    lines += ["", "## Every valid report, every route (test means over each route's finite values; main route marked *)", "",
              "| scene | model | seed | T | " + " | ".join(ROUTE_ORDER) + " | main (rule) | test-best |",
              "|---|---|---|---|" + "---|"*len(ROUTE_ORDER) + "---|---|"]
    for row in table:
        shown = []
        for q in ROUTE_ORDER:
            v = row["routes"].get(q)
            shown.append("" if v is None else fmt(v["mean"])+("*" if q == row["main_route"] else "")
                         + (f" ({v['failed']} failed)" if v["failed"] else ""))
        lines.append(f"| {row['scene']} | {row['label']}/{row['condition']} | {row['seed']} | {row['T']:g} | " + " | ".join(shown)
                     + f" | {row['main_route']} ({row['rule']}) | {row['test_best']} |")
    lines += ["", "Single run per PO-JEPA model; the intervals cover trajectory sampling only. Not a scientific conclusion."]
    return "\n".join(lines)+"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--inventory", choices=("table", "none"), default="table",
                   help="table (default): the expected reports are the task table's 28 cells; none: whatever is found")
    a = p.parse_args(argv)
    try:
        cells, times = load_reports(a.results, table_inventory() if a.inventory == "table" else None)
        table, comps = model_table(cells, times), comparisons(cells, times)
    except ValueError as error:
        raise SystemExit(str(error))
    bad = [c for c in cells if c["state"] != "ok"]
    if a.output.exists():
        n = 1
        while a.output.with_name(f"{a.output.name}.previous{n}").exists():
            n += 1
        a.output.rename(a.output.with_name(f"{a.output.name}.previous{n}"))
    a.output.mkdir(parents=True)
    summary = dict(kind="beyond_horizon_summary", status="incomplete" if bad else "complete",
                   inventory_checked=a.inventory == "table",
                   inventory=[dict(label=c["key"][0], scene=c["key"][1], seed=c["key"][2], condition=c["key"][3],
                                   state=c["state"], reasons=c["reasons"], path=c["path"]) for c in cells],
                   times=times,
                   rules=dict(po_jepa="unit (fixed)", identity="direct", others="lowest validation mean among routes without "
                              "validation failures", validity="status passed and routes/splits as in the task table",
                              completeness="a model enters a comparison only with all its expected seeds valid",
                              bootstrap=dict(resamples=BOOTSTRAP, seed=BOOTSTRAP_SEED)),
                   models=table, comparisons=comps, scientific_conclusions_verified=False)
    (a.output/"summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, allow_nan=False))
    (a.output/"summary.md").write_text(markdown(cells, table, comps, a.inventory == "table"))
    print(f"{len(cells)-len(bad)} valid reports of {len(cells)}, {sum('ratio' in c for c in comps)} comparisons with numbers "
          f"of {len(comps)} -> {a.output}")
    if bad:
        print(f"INCOMPLETE: {len(bad)} reports missing or invalid (listed at the top of summary.md)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

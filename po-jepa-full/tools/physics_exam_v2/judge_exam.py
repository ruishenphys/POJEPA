"""Judge the physics exam v2 on the five classical systems and the double-well additional unit (stage E3).

Reads the frozen window tables (E2), the frozen certification records, the answer sheets of every (arm, seed, unit) run,
the collapse-check exclusions and the exam manifest, and writes the judgement, the conclusion table and figures.

    python tools/physics_exam_v2/judge_exam.py --e2 <E2 dir> --answers <answers root> --certification <cert root>
        [--collapse <dir>] [--expected <expected.json>] --units kinematics,newton,collisions,rotation,vibration,double_well
        --out <dir> [--dev]

Layout (unit directory names: registry.SYSTEM_DIRNAME, e.g. 'kinematics'):
- window table:  <e2>/<unit dir>/<split>/windows.{npz,json} (E2 WindowTable.save; columns in scoring.py)
- certification: <cert>/<unit dir>/record.json (certify_exam.py)
- answer sheet:  <answers>/<unit dir>/<arm name>/s<seed>/answer.{npz,json} (answer_sheet.py)
- exclusions:    <collapse>/excluded.json {unit dir: [arm names]} (arms that diverged or stopped early; the 2x2
                 contrasts involving them are not reported), written by the collapse check of the job table
- manifest:      <expected> {unit dir: {arm name: [seeds]}}: a listed run without an answer sheet is missing (its slots
                 become incomplete answers); answer sheets of runs not listed are ignored and reported.

Formal mode needs formal certification records (certify.certified_slots); --dev accepts development records (every
result built on them is exploratory) and smaller bootstrap B (--boot), for smoke runs. Confirmatory comparisons per
system: LF-full vs TF (primary), and LF-full vs JEPA-WM and LF-full vs DINO-WM when those arms are in the manifest
(each its own win / loss family per system); the 2x2 on a system where LF-full, LF-no-consistency, TF and TF+consistency
all have answers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/"src"))

from po_jepa.physics_exam_v2 import certify as C          # noqa: E402
from po_jepa.physics_exam_v2 import judge as J            # noqa: E402
from po_jepa.physics_exam_v2 import registry as R         # noqa: E402
from po_jepa.physics_exam_v2 import scoring as S          # noqa: E402
from po_jepa.physics_exam_v2 import stats                 # noqa: E402
from po_jepa.physics_exam_v2.answers import AnswerSheet   # noqa: E402

COMPARATORS = (("A1_vs_A3", "A3"), ("A1_vs_A6", "A6"), ("A1_vs_dino_wm", "dino_wm"))
FACTORIAL = ("A1", "A2", "A3", "A4")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_table(e2, unit, split):
    """(columns, folder, table sha256) of <e2>/<unit dir>/<split>/windows.{npz,json} (E2 WindowTable.save)."""
    folder = Path(e2)/R.SYSTEM_DIRNAME[unit]/split
    try:
        from po_jepa.physics_exam_v2.e2.windows import WindowTable
    except ImportError:            # E2 not merged: read the arrays; the json's sha256 is then only recorded
        WindowTable = None
    meta = json.loads((folder/"windows.json").read_text())
    if WindowTable is not None:
        return S.columns(WindowTable.load(folder)), folder, meta["sha256"]
    with np.load(folder/"windows.npz", allow_pickle=False) as z:
        return S.columns({k: z[k] for k in z.files}), folder, meta["sha256"]


def load_sheets(root, unit, expected):
    """{arm key: {seed: AnswerSheet}}, provenance, missing runs."""
    base = Path(root)/R.SYSTEM_DIRNAME[unit]
    out, prov, missing = {}, {}, []
    want = expected.get(R.SYSTEM_DIRNAME[unit]) if expected is not None else None
    found = {}
    if base.exists():
        for arm_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            for sd in sorted(p for p in arm_dir.iterdir() if p.is_dir() and p.name.startswith("s")):
                found[(arm_dir.name, int(sd.name[1:]))] = sd
    runs = [(a, int(s)) for a, ss in want.items() for s in ss] if want is not None else sorted(found)
    for arm, seed in runs:
        if (arm, seed) not in found:
            missing.append({"arm": arm, "seed": seed})
            continue
        sh = AnswerSheet.load(found[(arm, seed)])
        out.setdefault(R.arm_key(arm), {})[seed] = sh
        prov[f"{arm}/s{seed}"] = {"answer_npz_sha256": sh.meta.get("answer_npz_sha256"),
                                  "window_table_sha256": sh.meta.get("window_table_sha256")}
    ignored = [f"{a}/s{s}" for a, s in found if want is not None and (a, s) not in set(runs)]
    return out, prov, missing, ignored


def certification(cert_root, unit, slots, dev):
    p = Path(cert_root)/R.SYSTEM_DIRNAME[unit]/"record.json" if cert_root else None
    if p is None or not p.exists():
        if not dev:
            raise SystemExit(f"{unit}: certification record missing ({p})")
        # development only: every slot treated as certified at 0.15, development (all results exploratory)
        return {s: J.CertifiedSlot(True, .15, "no certification record (development)", True, True) for s in slots}, \
            {"record": None}
    rec = json.loads(p.read_text())
    cs = C.certified_slots(rec, allow_development=dev)
    missing = [s.key for s in slots if s not in cs]
    if missing:
        raise SystemExit(f"{unit}: certification record lacks {missing}")
    return cs, {"record": str(p), "sha256": rec.get("sha256")}


def counts_for(truths, unit, boot):
    if boot == stats.B:
        return J.registered_counts(truths, [unit])
    return J.registered_counts(truths, [unit], draws=boot)


def judge_unit(unit, cols, sheets, cert, excluded, boot):
    slots = J.slots_of([unit])
    truths = S.truths(cols, unit)
    counts = counts_for(truths, unit, boot)
    answers = {arm: S.answers(cols, by_seed, unit) for arm, by_seed in sheets.items()}
    out = {"unit": unit, "slots": [s.key for s in slots], "absolute": {}, "comparisons": {}, "statements": {}}
    absolute = {}
    for arm in sorted(answers):
        res, summ = J.judge_absolute(arm, answers[arm], truths, cert, counts, [unit])
        absolute[arm] = res
        out["absolute"][arm] = {"summary": summ, "slots": [x.as_dict() for x in res]}
    comps = {}
    for name, other in COMPARATORS:
        if "A1" in answers and other in answers:
            rows = J.judge_comparison(name, "A1", other, answers, truths, cert, counts, [unit], excluded)
            comps[name] = rows
            out["comparisons"][name] = [x.as_dict() for x in rows]
            out["statements"][name] = J.scene_statement(unit, absolute["A1"], rows, cert,
                                                        comparator=absolute.get(other))
    kind = R.unit(unit).kind
    if all(a in answers for a in FACTORIAL) and kind == "system":
        by, credit = J.judge_factorial(answers, truths, cert, counts, scenes=(unit,), excluded=excluded)
        out["factorial"] = {"contrasts": {c: [x.as_dict() for x in v] for c, v in by.items()}, "credit": credit}
        if "A1_vs_A3" in out["statements"]:
            out["statements"]["not_only_consistency"] = J.not_only_consistency(
                unit, out["statements"]["A1_vs_A3"], credit, absolute["A2"], by["lambda_TF"])
    elif all(a in answers for a in FACTORIAL):
        out["factorial"] = {"note": "the 2x2 of the Stage 1 scenes needs both scenes (prereg 12.6.1); not run on one"}
    out["descriptive_grid"] = {arm: S.descriptive_grid(cols, by_seed, unit) for arm, by_seed in sheets.items()}
    out["n_test"] = {s.key: int(truths[s].M.shape[0]) for s in slots}
    return out, absolute, comps


# ---- conclusion table and figures ----

STATUS_ZH = {"pass": "pass", "fail": "fail", "cannot_judge": "inconclusive", "cannot_judge_reader_sensitive":
             "inconclusive (reader-sensitive)", "not_certified": "not certified", "incomplete_answer": "incomplete",
             "exploratory": "exploratory", "win": "win", "loss": "loss", "not_separated": "not separated",
             "not_reported": "not reported"}


def _fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def conclusion_rows(result):
    rows = []
    for unit, res in result["units"].items():
        for arm, a in res["absolute"].items():
            for x in a["slots"]:
                st = x["status"] if x["status"] != "exploratory" else f"exploratory ({x['exploratory_status']})"
                rows.append({"unit": unit, "kind": "absolute", "arm": R.ARM_NAMES.get(arm, arm), "slot": x["slot"],
                             "tier": x["tier"], "value": x["D"], "value_R2": x["D_R2"],
                             "ci95": x["ci95"], "p_holm": min(x["p_pass_holm"], x["p_fail_holm"]), "status": st,
                             "reason": x["reason"]})
        for name, comp in res["comparisons"].items():
            for x in comp:
                st = x["status"] if x["status"] != "exploratory" else f"exploratory ({x['exploratory_status']})"
                rows.append({"unit": unit, "kind": "comparison", "arm": name, "slot": x["slot"], "tier": None,
                             "value": x["Delta"], "value_R2": x["Delta_R2"], "ci95": x["ci95"],
                             "p_holm": min(x["p_win_holm"], x["p_loss_holm"]), "status": st, "reason": x["reason"]})
    return rows


def write_tables(result, out):
    rows = conclusion_rows(result)
    with open(out/"conclusions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["unit"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, ci95=json.dumps(r["ci95"])))
    lines = ["# Physics exam v2: conclusions", "",
             f"Mode: {'DEVELOPMENT (all results exploratory, not for the paper)' if result['dev'] else 'formal'}; "
             f"bootstrap B = {result['boot']}.", ""]
    for unit, res in result["units"].items():
        u = R.unit(unit)
        lines += [f"## {R.SYSTEM_DIRNAME[unit]} ({unit}: {u.title}; scenes {', '.join(u.scenes)}"
                  + (f"; per-scene only: {', '.join(u.descriptive_scenes)}" if u.descriptive_scenes else "") + ")", ""]
        arms = list(res["absolute"])
        lines += ["| slot | tier | " + " | ".join(R.ARM_NAMES.get(a, a) for a in arms) + " |",
                  "|---|---|" + "---|"*len(arms)]
        for i, key in enumerate(res["slots"]):
            tier = next((res["absolute"][a]["slots"][i]["tier"] for a in arms), None)
            cells = []
            for a in arms:
                x = res["absolute"][a]["slots"][i]
                st = STATUS_ZH.get(x["status"], x["status"])
                if x["status"] == "exploratory":
                    st = f"expl. {STATUS_ZH.get(x['exploratory_status'], x['exploratory_status'])}"
                cells.append(f"D={_fmt(x['D'])} {st}")
            lines.append(f"| {key} | {tier} | " + " | ".join(cells) + " |")
        for name, comp in res["comparisons"].items():
            lines += ["", f"**{name}** (Delta = D(second) - D(LF-full); positive favours LF-full):", ""]
            lines += ["| slot | Delta | 95% CI | Holm p (win) | status |", "|---|---|---|---|---|"]
            for x in comp:
                ci = x["ci95"] or [None, None]
                st = STATUS_ZH.get(x["status"], x["status"])
                if x["status"] == "exploratory":
                    st = f"expl. {STATUS_ZH.get(x['exploratory_status'], x['exploratory_status'])}"
                lines.append(f"| {x['slot']} | {_fmt(x['Delta'])} | [{_fmt(ci[0])}, {_fmt(ci[1])}] | "
                             f"{_fmt(x['p_win_holm'], 4)} | {st} |")
        for name, stt in res["statements"].items():
            lines.append("")
            lines.append(f"- statement {name}: `{stt.get('statement', stt.get('holds'))}`"
                         + (f" (if not exploratory: `{stt['statement_if_not_exploratory']}`)"
                            if "statement_if_not_exploratory" in stt else "")
                         + (f"; scene qualifications: {stt['scene_sign_qualifications']}"
                            if stt.get("scene_sign_qualifications") else ""))
        lines.append("")
    if "subset" in result:
        lines += ["## Five-system subset sentence", "", f"`{json.dumps(result['subset'])}`", ""]
    (out/"conclusions.md").write_text("\n".join(lines))


def figures(result, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = out/"figures"
    fig_dir.mkdir(exist_ok=True)
    paths = []
    for unit, res in result["units"].items():
        arms = list(res["absolute"])
        if not arms:
            continue
        keys = res["slots"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [3, 2]})
        ax = axes[0]
        w = .8/len(arms)
        for j, a in enumerate(arms):
            xs, ds, lo, hi = [], [], [], []
            for i, x in enumerate(res["absolute"][a]["slots"]):
                if x["D"] is None:
                    continue
                xs.append(i + (j - (len(arms) - 1)/2)*w)
                ds.append(x["D"])
                ci = x["ci95"] or [x["D"], x["D"]]
                lo.append(x["D"] - (ci[0] if ci[0] is not None else x["D"]))
                hi.append((ci[1] if ci[1] is not None else x["D"]) - x["D"])
            ax.errorbar(xs, ds, yerr=[lo, hi], fmt="o", ms=4, capsize=2, label=R.ARM_NAMES.get(a, a))
        tiers = [res["absolute"][arms[0]]["slots"][i]["tier"] for i in range(len(keys))]
        for i, t in enumerate(tiers):
            if t is not None:
                ax.hlines(t, i - .45, i + .45, colors="k", linestyles="dashed", lw=1)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([k.split("/", 1)[1] for k in keys], rotation=30, fontsize=8)
        ax.set_ylabel("D (error / physical signal), 95% CI; dashed = tier r")
        ax.set_title(f"{R.SYSTEM_DIRNAME[unit]}: headline cells")
        ax.legend(fontsize=7)
        ax2 = axes[1]
        a0 = "A1" if "A1" in arms else arms[0]
        per = [x["diagnostics"].get("per_scene_D", {}) for x in res["absolute"][a0]["slots"]]
        scenes = sorted({sc for p in per for sc in p}, key=lambda s: (R.unit(unit).scenes + (s,)).index(s))
        for j, sc in enumerate(scenes):
            ax2.bar(np.arange(len(keys)) + (j - (len(scenes) - 1)/2)*(.8/max(1, len(scenes))),
                    [p.get(sc, {}).get("value") or 0. for p in per], .8/max(1, len(scenes)), label=sc)
        ax2.set_xticks(range(len(keys)))
        ax2.set_xticklabels([k.split("/", 1)[1] for k in keys], rotation=30, fontsize=8)
        ax2.set_title(f"{R.ARM_NAMES.get(a0, a0)}: per-scene D (descriptive)")
        if scenes:
            ax2.legend(fontsize=7)
        fig.tight_layout()
        p = fig_dir/f"{R.SYSTEM_DIRNAME[unit]}_cells.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(str(p))
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e2", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--certification")
    ap.add_argument("--collapse")
    ap.add_argument("--expected")
    ap.add_argument("--units", default="kinematics,newton,collisions,rotation,vibration,double_well")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--boot", type=int, default=stats.B)
    a = ap.parse_args(argv)
    if a.boot != stats.B and not a.dev:
        raise SystemExit("--boot other than the registered 10000 needs --dev")
    units = [R.unit_name(x) for x in a.units.split(",") if x]
    expected = json.loads(Path(a.expected).read_text()) if a.expected else None
    excl_all = json.loads((Path(a.collapse)/"excluded.json").read_text()) if a.collapse and \
        (Path(a.collapse)/"excluded.json").exists() else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "physics_exam_v2.judgement/1", "dev": bool(a.dev), "boot": a.boot, "units": {},
              "inputs": {}}
    statements = {}
    certs = {}
    for unit in units:
        cols, tpath, tsha = load_table(a.e2, unit, a.split)
        sheets, prov, missing, ignored = load_sheets(a.answers, unit, expected)
        bad = [k for k, v in prov.items() if v["window_table_sha256"] not in (None, tsha)]
        if bad:
            raise SystemExit(f"{unit}: answer sheets {bad} answer a different window table")
        cert, cprov = certification(a.certification, unit, J.slots_of([unit]), a.dev)
        certs.update(cert)
        excluded = [R.arm_key(x) for x in excl_all.get(R.SYSTEM_DIRNAME[unit], [])]
        res, absolute, comps = judge_unit(unit, cols, sheets, cert, excluded, a.boot)
        res["missing_runs"], res["ignored_runs"], res["excluded_arms"] = missing, ignored, excluded
        result["units"][unit] = res
        result["inputs"][unit] = {"window_table": str(tpath), "window_table_sha256": tsha, "certification": cprov,
                                  "answers": prov}
        if "A1_vs_A3" in res["statements"] and R.unit(unit).kind == "system":
            statements[unit] = res["statements"]["A1_vs_A3"]
    if any(R.unit(u).kind == "system" for u in units):
        result["subset"] = J.subset_statement(statements, certs)
    (out/"judgement.json").write_text(json.dumps(result, indent=1, default=float))
    write_tables(result, out)
    figs = figures(result, out)
    print(json.dumps({"out": str(out), "figures": figs, "units": list(result["units"])}))
    return result


if __name__ == "__main__":
    main()

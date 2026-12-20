"""Judge the physics exam v2 on the five classical systems and the double-well additional unit (stage E3).

Reads the frozen window tables (E2), the frozen certification records, the answer sheets of every (arm, seed, unit) run,
the collapse-check exclusions and the exam manifest, and writes the judgement, the conclusion table and figures.

    python tools/physics_exam_v2/judge_exam.py --e2 <E2 dir> --answers <answers root> --certification <cert root>
        [--collapse <dir>] [--expected <expected.json>] --units kinematics,newton,collisions,rotation,vibration,double_well
        --out <dir> [--dev]

Layout (unit directory names: registry.SYSTEM_DIRNAME, e.g. 'kinematics'):
- window table:  <e2>/<unit dir>/<split>/windows.{npz,json} (E2 WindowTable.save; columns in scoring.py)
                 (the pendulum: <e2>/vibration/<split>, scene O2 rows; scoring.load_e2_table, e2_boundary.py)
- certification: <cert>/<unit dir>/record.json (certify_exam.py); the two Stage 1 scenes judged together need the
                 joint record <cert>/stage1/record.json (certify_exam.py --system double_well,pendulum)
- answer sheet:  <answers>/<unit dir>/<arm name>/s<seed>/answer.{npz,json} (answer_sheet.py)
- exclusions:    <collapse>/excluded.json {unit dir: [arm names]} (arms that diverged or stopped early; the 2x2
                 contrasts involving them are not reported), written by the collapse check of the job table
- comparator premise: <collapse>/premise.json {unit dir: {arm name: true | false | {"ok": bool}}}: the frozen 8.2.3
                 check per system and comparator (JSON booleans only; anything else is refused); without evidence
                 the better-dynamics sentence is withheld
- manifest:      <expected> {unit dir: {arm name: [seeds]}} fixes the scope: a listed run without an answer sheet is
                 missing (its arm keeps incomplete answers in every family), answer sheets of runs not listed are ignored
                 and reported, a requested unit not in the manifest is refused.

Formal mode needs the test split, the manifest, the collapse check, a window table that passes E2's checked loader
(stamp, filter provenance, sha256, system and split), formal certification records whose registered allocation equals
the test table's raw strata and whose per-slot certification family equals the judged Holm family, and non-development answer sheets whose table
sha256, unit, arm, seed and split match their location. --dev accepts anything else for smoke runs (smaller bootstrap B
via --boot) and marks every result exploratory (no formal sentence, no credit). Confirmatory comparisons per system:
LF-full vs TF (primary), and LF-full vs JEPA-WM and LF-full vs DINO-WM when those arms are in the manifest (each its own
win / loss family per system); the 2x2 on a system whose manifest holds LF-full, LF-no-consistency, TF and
TF+consistency. The two Stage 1 main scenes requested together are judged as one 8-slot family (R1).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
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

STAGE1_DIR = "stage1"                 # <cert>/stage1/record.json: joint certification of the Stage 1 scenes
COMPARATORS = (("A1_vs_A3", "A3"), ("A1_vs_A6", "A6"), ("A1_vs_dino_wm", "dino_wm"))
FACTORIAL = ("A1", "A2", "A3", "A4")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_table(e2, unit, split, dev=False):
    """(columns, folder, table sha256) of <e2>/<unit dir>/<split>/windows.{npz,json}, always through E2's checked
    loader (scoring.load_e2_table -> pipeline.load_table: content sha256, smoke / fake-encoder / budget stamp, filter
    provenance; then the table's system and split). Never a direct read (Codex E3-1 P1 #6, E3-fix1 F1)."""
    try:
        t, folder = S.load_e2_table(e2, unit, split, dev)
    except S.TableNotAdmissible as e:
        raise SystemExit(f"{unit}: window table refused: {e}") from e
    return S.columns(t), folder, t.sha256()


def sheet_problems(meta, unit, arm, seed, split, table_sha, formal):
    """Why an answer sheet cannot be judged at its location ([] if it can). Formal mode needs a non-development sheet
    whose window-table sha256, unit, arm, seed and split are present and match (Codex E3-1 P1 #5, #6); development
    mode refuses only fields that are present and wrong."""
    out = []
    w = meta.get("window_table_sha256")
    if w is None:
        if formal:
            out.append("no window_table_sha256 (formal mode needs the table identity)")
    elif w != table_sha:
        out.append(f"answers a different window table ({w} != {table_sha})")
    if formal and meta.get("dev"):
        out.append("development answer sheet (answer_sheet.py --dev) in formal mode")
    for key, want, norm in (("unit", unit, R.unit_name), ("arm", R.arm_key(arm), R.arm_key), ("seed", int(seed), int),
                            ("split", split, str)):
        v = meta.get(key)
        if v is None:
            if formal:
                out.append(f"no {key} in the sheet's metadata")
            continue
        try:
            ok = norm(v) == want
        except Exception:      # noqa: BLE001 - an unknown name is a mismatch
            ok = False
        if not ok:
            out.append(f"{key} {v!r} does not match its location ({want!r})")
    return out


def load_sheets(root, unit, expected, split="test", table_sha=None, dev=True):
    """({arm key: {seed: AnswerSheet}}, provenance, missing runs, ignored runs, scope {arm key: [seeds]}).
    With a manifest the scope is the manifest's: a listed run without a sheet is missing (its arm stays in every family,
    with incomplete answers), unlisted runs are ignored, and a unit absent from the manifest is refused (Codex E3-1 P1 #4).
    Without a manifest (development only) the scope is the runs found."""
    base = Path(root)/R.SYSTEM_DIRNAME[unit]
    found = {}
    if base.exists():
        for arm_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            for sd in sorted(p for p in arm_dir.iterdir() if p.is_dir() and p.name.startswith("s")):
                found[(arm_dir.name, int(sd.name[1:]))] = sd
    if expected is not None:
        if R.SYSTEM_DIRNAME[unit] not in expected:
            raise SystemExit(f"{unit}: not in the exam manifest (it fixes the analysis scope; has {sorted(expected)})")
        want = {a: sorted({int(s) for s in ss}) for a, ss in expected[R.SYSTEM_DIRNAME[unit]].items()}
    else:
        want = {}
        for a, s in sorted(found):
            want.setdefault(a, []).append(s)
    runs = [(a, s) for a, ss in want.items() for s in ss]
    out, prov, missing, bad = {}, {}, [], {}
    for arm, seed in runs:
        if (arm, seed) not in found:
            missing.append({"arm": arm, "seed": seed})
            continue
        sh = AnswerSheet.load(found[(arm, seed)])
        why = sheet_problems(sh.meta, unit, arm, seed, split, table_sha, formal=not dev)
        if why:
            bad[f"{arm}/s{seed}"] = why
        out.setdefault(R.arm_key(arm), {})[seed] = sh
        prov[f"{arm}/s{seed}"] = {"answer_npz_sha256": sh.meta.get("answer_npz_sha256"),
                                  "window_table_sha256": sh.meta.get("window_table_sha256"),
                                  "dev": bool(sh.meta.get("dev", False))}
    if bad:
        raise SystemExit(f"{unit}: answer sheets cannot be judged: {bad}")
    ignored = [f"{a}/s{s}" for a, s in found if (a, s) not in set(runs)]
    scope = {R.arm_key(a): ss for a, ss in want.items()}
    return out, prov, missing, ignored, scope


def certification(cert_root, unit, slots, dev):
    """({Slot: CertifiedSlot}, provenance, record or None). In development mode every slot is marked development
    whatever the record, so every result is exploratory: no formal sentence and no credit (Codex E3-1 P1 #5)."""
    p = Path(cert_root)/R.SYSTEM_DIRNAME[unit]/"record.json" if cert_root else None
    if p is not None and R.unit(unit).kind == "scene" and (Path(cert_root)/STAGE1_DIR/"record.json").exists():
        p = Path(cert_root)/STAGE1_DIR/"record.json"           # the joint Stage 1 record (certify_exam.py, F2)
    if p is None or not p.exists():
        if not dev:
            raise SystemExit(f"{unit}: certification record missing ({p})")
        return {s: J.CertifiedSlot(True, .15, "no certification record (development)", True, True) for s in slots}, \
            {"record": None}, None
    rec = json.loads(p.read_text())
    cs = C.certified_slots(rec, allow_development=dev)
    missing = [s.key for s in slots if s not in cs]
    if missing:
        raise SystemExit(f"{unit}: certification record lacks {missing}")
    if dev:
        cs = {s: dataclasses.replace(v, development=True) for s, v in cs.items()}
    return cs, {"record": str(p), "sha256": rec.get("sha256")}, rec


def family_problems(group, records):
    """Why the certification records of a Holm group were not made under that group's family ([] if they were; Codex
    E3-fix1 F2). Every slot of the group must carry, in its record, the certification family (the slots whose joint
    tier vectors and admissible set it was certified with) equal to the judged family: the two Stage 1 scenes judged
    together need the joint 8-slot certification, not two 4-slot ones."""
    want = {s.key: sorted(x.key for x in f) for f in J.families_of(J.slots_of(group)) for s in f}
    out = []
    for u in group:
        rec = records.get(u)
        if rec is None:
            out.append(f"{u}: no certification record")
            continue
        for s in J.slots_of([u]):
            fam = C.slot_family(rec, s.key)
            if fam is None or fam != want[s.key]:
                out.append(f"{s.key}: certified in the family {fam}, judged in the family {want[s.key]}")
    return out


def premise_for(premises, unit, other):
    """(comparator premise ok, evidence) of comparator `other` on `unit` from <collapse>/premise.json {unit dir: {arm:
    bool or {"ok": bool}}} (the frozen 8.2.3 check: C's action pathway did not collapse, or both analyses hold after the
    replacement). No evidence counts as not ok: the cells are kept, the better-dynamics sentence is withheld (P1 #3)."""
    per = premises.get(R.SYSTEM_DIRNAME[unit]) or premises.get(unit) or {}
    v = per.get(R.ARM_NAMES.get(other, other), per.get(other))
    if isinstance(v, dict):
        v = v.get("ok")
    if v is None:
        return False, "missing"
    if not isinstance(v, bool):        # JSON booleans only: the string "false" is not a premise (Codex E3-fix1 F4)
        raise SystemExit(f"premise.json {R.SYSTEM_DIRNAME[unit]}/{R.ARM_NAMES.get(other, other)}: {v!r} is not a JSON "
                         "boolean (true / false, or {\"ok\": true / false})")
    return v is True, "premise.json"


def unit_answers(cols, unit, by_seed, seeds):
    """{Slot: Answer} of one arm in its registered scope: a missing seed makes every slot incomplete; an arm without any
    sheet keeps incomplete placeholders, so no arm, comparison or family drops out (Codex E3-1 P1 #4)."""
    if by_seed:
        ans = S.answers(cols, by_seed, unit)
        if set(by_seed) != set(seeds):
            for x in ans.values():
                x.complete = False
        return ans
    ids = S.clusters(cols, unit)[0]
    return {s: J.Answer((), ids, np.zeros((0, ids.size)), None, complete=False) for s in J.slots_of([unit])}


def judge_group(units, data, cert, excluded, premises, boot):
    """Judge one Holm group: a single system, or the Stage 1 main scenes together (one 8-slot family when both are
    judged, R1; Codex E3-1 P1 #7). data {unit: dict(cols, sheets, scope)}. Returns {unit: result}."""
    units = list(units)
    truths, answers, arms_in = {}, {}, {}
    for u in units:
        d = data[u]
        truths.update(S.truths(d["cols"], u))
        for arm, seeds in d["scope"].items():
            arms_in.setdefault(arm, []).append(u)
            answers.setdefault(arm, {}).update(unit_answers(d["cols"], u, d["sheets"].get(arm, {}), seeds))
    counts = J.registered_counts(truths, units) if boot == stats.B else J.registered_counts(truths, units, draws=boot)
    out = {u: {"unit": u, "judged_with": units, "slots": [s.key for s in J.slots_of([u])], "absolute": {},
               "comparisons": {}, "statements": {}} for u in units}
    absolute = {}
    for arm in sorted(answers):
        res, summ = J.judge_absolute(arm, answers[arm], truths, cert, counts, arms_in[arm])
        absolute[arm] = res
        for u in arms_in[arm]:
            out[u]["absolute"][arm] = {"summary": summ, "slots": [x.as_dict() for x in res if x.slot.scene == u]}
    for name, other in COMPARATORS:
        sc = [u for u in units if u in arms_in.get("A1", ()) and u in arms_in.get(other, ())]
        if not sc:
            continue
        rows = J.judge_comparison(name, "A1", other, answers, truths, cert, counts, sc, excluded)
        for u in sc:
            out[u]["comparisons"][name] = [x.as_dict() for x in rows if x.slot.scene == u]
            ok, evidence = premise_for(premises, u, other)
            st = J.scene_statement(u, absolute["A1"], rows, cert, comparator_ok=ok, comparator=absolute.get(other))
            st["comparator_premise_evidence"] = evidence
            out[u]["statements"][name] = st
    fact = [u for u in units if all(u in arms_in.get(a, ()) for a in FACTORIAL)]
    stage1 = R.unit(units[0]).kind == "scene"
    if fact and (not stage1 or set(fact) == set(R.STAGE1_SCENES)):
        by, credit = J.judge_factorial(answers, truths, cert, counts, scenes=tuple(fact), excluded=excluded)
        for u in fact:
            keys = {s.key for s in J.slots_of([u])}
            out[u]["factorial"] = {"contrasts": {c: [x.as_dict() for x in v if x.slot.scene == u] for c, v in by.items()},
                                   "credit": {k: v for k, v in credit.items() if k in keys}, "judged_with": fact}
            if "A1_vs_A3" in out[u]["statements"]:
                out[u]["statements"]["not_only_consistency"] = J.not_only_consistency(
                    u, out[u]["statements"]["A1_vs_A3"], credit, absolute["A2"], by["lambda_TF"])
    elif fact:
        for u in fact:
            out[u]["factorial"] = {"note": "the 2x2 of the Stage 1 scenes needs both scenes (prereg 12.6.1); not run on one"}
    for u in units:
        d = data[u]
        out[u]["descriptive_grid"] = {arm: S.descriptive_grid(d["cols"], by_seed, u)
                                      for arm, by_seed in d["sheets"].items() if by_seed}
        out[u]["n_test"] = {s.key: int(truths[s].M.shape[0]) for s in J.slots_of([u])}
    return out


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
    try:
        import matplotlib
    except ImportError:            # figures are descriptive; the judgement and tables do not need them
        return "not drawn: matplotlib is not installed"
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
    formal = not a.dev
    if a.boot != stats.B and formal:
        raise SystemExit("--boot other than the registered 10000 needs --dev")
    if formal:                      # Codex E3-1 P1 #3, #4, #5: formal inputs are fixed before any answer is read
        if a.split != "test":
            raise SystemExit(f"formal mode judges the test partition only (--split {a.split}); use --dev otherwise")
        if not a.expected:
            raise SystemExit("formal mode needs the exam manifest (--expected): it fixes the arms, seeds and units")
        if not a.collapse or not (Path(a.collapse)/"excluded.json").exists():
            raise SystemExit("formal mode needs the frozen collapse check (--collapse <dir> with excluded.json)")
    units = [R.unit_name(x) for x in a.units.split(",") if x]
    expected = json.loads(Path(a.expected).read_text()) if a.expected else None
    cdir = Path(a.collapse) if a.collapse else None
    excl_all = json.loads((cdir/"excluded.json").read_text()) if cdir and (cdir/"excluded.json").exists() else {}
    premises = json.loads((cdir/"premise.json").read_text()) if cdir and (cdir/"premise.json").exists() else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "physics_exam_v2.judgement/1", "dev": bool(a.dev), "boot": a.boot, "split": a.split,
              "units": {}, "inputs": {}}
    statements, certs, data, extra, records = {}, {}, {}, {}, {}
    for unit in units:
        cols, tpath, tsha = load_table(a.e2, unit, a.split, a.dev)
        sheets, prov, missing, ignored, scope = load_sheets(a.answers, unit, expected, a.split, tsha, a.dev)
        cert, cprov, rec = certification(a.certification, unit, J.slots_of([unit]), a.dev)
        if R.unit(unit).kind == "system" and rec is not None:
            # the test table must hold exactly the registered raw allocation the record was certified with (P1 #1)
            cprov["design_problems"] = C.design_problems(rec, unit, S.clusters(cols, unit)[1])
            if cprov["design_problems"] and formal:
                raise SystemExit("; ".join(cprov["design_problems"]))
        certs.update(cert)
        records[unit] = rec
        data[unit] = {"cols": cols, "sheets": sheets, "scope": scope}
        extra[unit] = {"missing_runs": missing, "ignored_runs": ignored}
        result["inputs"][unit] = {"window_table": str(tpath), "window_table_sha256": tsha, "certification": cprov,
                                  "answers": prov}
    stage1 = [u for u in units if R.unit(u).kind == "scene"]
    groups = ([stage1] if stage1 else []) + [[u] for u in units if R.unit(u).kind == "system"]
    judged = {}
    for g in groups:
        fam = family_problems(g, records)
        if fam and formal:
            raise SystemExit("certification family differs from the judged Holm family: " + "; ".join(fam))
        for u in g:
            result["inputs"][u]["certification"]["family_problems"] = fam     # development: recorded, all exploratory
        excluded = sorted({R.arm_key(x) for u in g for x in excl_all.get(R.SYSTEM_DIRNAME[u], [])})
        for u, res in judge_group(g, data, certs, excluded, premises, a.boot).items():
            judged[u] = dict(res, excluded_arms=excluded, **extra[u])
    for unit in units:
        res = result["units"][unit] = judged[unit]
        if "A1_vs_A3" in res["statements"] and R.unit(unit).kind == "system":
            statements[unit] = res["statements"]["A1_vs_A3"]
    if any(R.unit(u).kind == "system" for u in units):
        result["subset"] = J.subset_statement(statements, certs)
    figs = result["figures"] = figures(result, out)
    (out/"judgement.json").write_text(json.dumps(result, indent=1, default=float))
    write_tables(result, out)
    print(json.dumps({"out": str(out), "figures": figs, "units": list(result["units"])}))
    return result


if __name__ == "__main__":
    main()

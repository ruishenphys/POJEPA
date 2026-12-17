"""Dataset revision v1.3, S8 decisions 1 and 2 as one switch each for the gate verdicts (redesign r10 §6; decision note
redesign/dryrun/2026-12-17_S8-decisions.md). Data-side switches (D1 ranges, D3 push) live in po_jepa.variants.V13_CHOICES; this
tool holds the gate side:

  D1 (S6 role for the main scenes): A = S6 diagnostic for double well and pendulum, readability carried by S7 (after encoding);
     B = S6 hard for the double well (drive back to [1, 4]), diagnostic for the pendulum; C = S6 hard everywhere (double well
     [1, 3.5], slow small pendulum).
  D2 (gate definitions): A = the revised definitions (table REVISED below); B / C = the r10 text as written (B changes the data
     instead and needs a re-scan, C carries the failures into certification).

Usage: python tools/dset_v13_gates.py DATA_DIR [D1] [D2]  → a markdown verdict table (system x gate) for that pair, from the dry-run
JSON files in DATA_DIR (redesign/dryrun/data). Every number is read from a file; nothing is typed in here.
"""
import json
import math
import sys
from pathlib import Path

D1_CHOICE = "A"     # Jerry 2026-12-17 11:25 UTC: back to A (learnability first; S6 reported, readable cap to be measured)
D2_CHOICE = "A"     # Jerry 2026-12-17 10:20 UTC (card 2): adopt all revised gate definitions
# Slow small pendulum (D1 = C) S1 / S4 rule, card asked 2026-12-17 ~10:50 UTC (redesign/dryrun/2026-12-17_pendulum-C-S1-S4.md):
#   A = S1 by the counterfactual angle difference at the push end >= 0.086 rad (3f), no half-period requirement; S4 at T = 16,
#       every class hard (class C included); B = S1 as A; S4 at T = 8 with classes B and C reported only; r10 = the r10 rules
#       (with decision 2's "class C reported only"). Applies to the pendulum under D1 = C and D2 = A only.
PEND_RULE = "A"     # card withdrawn 2026-12-17 11:26 UTC (moot after D1 went back to A); only used under D1 = C
F3 = 6.9            # 3f in px

# r10 §6 lines
S1_DEN, S1_PASS, S4_LINE, S6_LINE, S5_UP, S5_P = .5, .8, .5, 16., .02, .01

# What each D2 option uses as the hard gate. "r10": the text as written; "revised": card 2 option A.
REVISED = {
    ("M1", "S1"): "centre-of-mass counterfactual displacement >= 3f at the push end (walls included); spring response reported",
    ("M2", "S1"): "'weak' = expected displacement < 3f; segments with gamma L < ln 5 judged by displacement >= 3f",
    ("M3", "S1"): "wall-touching (boundary) push segments enter the denominator with the same centre-of-mass criterion",
    ("M1", "S4"): "law systems: T = 16 (starts 32 / 38 / 44); T = 8 reported",
    ("M3", "S4"): "law systems: T = 16 (starts 32 / 38 / 44); T = 8 reported",
    ("pendulum", "S4"): "class C reported only (all other classes stay hard at T = 8)",
    ("all", "S5"): "all five registered starts, folds and bootstrap grouped by trajectory, plus positive controls",
}


# DSET3-fix3 (Codex DSET3-fix2 P2): the main-scene configuration each decision-1 option asks for (variants._PRAND_V13_OPTIONS
# and V13_FIXED); evidence made with another configuration is MISSING for that option
EXPECTED = {
    "A": {"double_well": {"drive": [3., 12.]},
          "pendulum": {"g_over_l": [5., 13.], "drive": [.5, 2.], "init_angle": math.pi, "init_rate": 3.}},
    "B": {"double_well": {"drive": [1., 4.]},
          "pendulum": {"g_over_l": [5., 13.], "drive": [.5, 2.], "init_angle": math.pi, "init_rate": 3.}},
    "C": {"double_well": {"drive": [1., 3.5]},
          "pendulum": {"g_over_l": [.5, 1.3], "drive": [.1, .4], "init_angle": .6, "init_rate": .5}},
}


def s5_pick(files, scene, d1):
    """DSET3-fix4: among the S5 result files (each {scene: entry}), the entry for scene whose config is the one option d1 asks
    for; a list of the configs seen when none matches (so the MISSING note says what was there)."""
    seen = [f[scene] for f in files if f and scene in f]
    hits = [r for r in seen if r.get("config") == EXPECTED[d1][scene]]
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} S5 entries match {scene} option {d1}; keep one")
    return hits[0] if hits else [r.get("config") for r in seen]


def s5_verdict(r, scene, d1, rev):
    """S5 for one main scene from s5_pick's answer r (an entry, or the list of configs seen)."""
    if not isinstance(r, dict):
        if not r:
            return missing("no S5 result file for this definition")
        return missing(f"S5 evidence made with {r}, option {d1} needs {EXPECTED[d1][scene]}")
    if r.get("config") != EXPECTED[d1][scene]:
        return missing(f"S5 evidence made with {r.get('config')}, option {d1} needs {EXPECTED[d1][scene]}")
    ok = all(r[k]["gain_upper95"] < S5_UP and r[k]["crt_p"] >= S5_P for k in ("u_x", "u_y", "length"))
    worst = max(r[k]["gain_upper95"] for k in ("u_x", "u_y", "length"))
    note = "all starts, grouped folds" if rev else "one start per trajectory"
    if rev:
        if not r.get("all_starts") or "0.05" not in r.get("positive_control", {}):
            return missing("revised S5 needs the all-starts run with a positive control")
        pc = r["positive_control"]
        note += "; positive control detected " + ", ".join(f"r={k}: {v['detected_share']:.0%}" for k, v in pc.items())
        ok = ok and pc["0.05"]["detected_share"] >= PC_LINE
    return gate(ok, f"worst upper95 {worst:.3f}", note)


def load(d, name):
    p = Path(d)/name
    return json.loads(p.read_text()) if p.exists() else None


def gate(ok, value, note=""):
    return {"verdict": "pass" if ok else "FAIL", "value": value, "note": note}


def missing(what):
    """DSET3-fix2 (Codex DSET3-fix1 P2-5): no evidence for the selected definition is never a pass."""
    return {"verdict": "MISSING", "value": "-", "note": what}


PC_LINE = .8        # S5 under D2 = A: the positive control at r = 0.05 must be caught in >= 80 % of its reps


def main_entry(main, scene, d1):
    """DSET3-fix4 (Codex DSET3-fix3 P2): the v13 main-scene dry-run entry whose recorded configuration is the one decision-1
    option d1 asks for (EXPECTED), or None. Entries are never picked by key name alone."""
    hits = [e for e in (main or {}).values() if isinstance(e, dict) and e.get("scene") == scene
            and e.get("schedule") == "v13" and e.get("config") == EXPECTED[d1][scene]]
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} main-scene entries match {scene} option {d1}; keep one")
    return hits[0] if hits else None


def main_rows(e, scene, d1, rev, pend_rule=None):
    """S1 / S4 (T = 8, donors as in the dry run; slow pendulum per PEND_RULE) / S6 for one main scene from its config-checked
    entry e."""
    pend_rule = PEND_RULE if pend_rule is None else pend_rule
    if e is None:
        why = f"no v13 main-scene entry with config {EXPECTED[d1][scene]} (option {d1})"
        return {g: missing(why) for g in ("S1", "S4", "S6")}
    out = {}
    s1 = e["S1"]
    slow = scene == "pendulum" and d1 == "C" and rev and pend_rule in ("A", "B")
    if slow:
        p = s1.get("pass_rate_in_denominator_end_3f")
        out["S1"] = (gate(s1["denominator_share"] >= S1_DEN and p >= S1_PASS, f"den {s1['denominator_share']:.1%}, pass {p:.1%}",
                          "end-of-push angle difference >= 3f (slow pendulum rule)")
                     if p is not None else missing("slow-pendulum S1 needs pass_rate_in_denominator_end_3f"))
    else:
        out["S1"] = gate(s1["denominator_share"] >= S1_DEN and s1["pass_rate_in_denominator"] >= S1_PASS,
                         f"den {s1['denominator_share']:.1%}, pass {s1['pass_rate_in_denominator']:.1%}")
    s4 = dict(e["S4_T8"]["by_class"]); note = ""
    if slow and pend_rule == "A":
        s4 = dict(e["S4_T16"]["by_class"]); note = "T = 16, every class (slow pendulum rule)"
    elif slow and pend_rule == "B":
        s4.pop("B", None); s4.pop("C", None); note = "T = 8, classes B and C reported only (slow pendulum rule)"
    elif rev and scene == "pendulum":
        s4.pop("C", None); note = "class C reported only"
    out["S4"] = gate(min(s4.values()) >= S4_LINE, f"min class {min(s4.values()):.1%}", note)
    b = e["S6_by_param_bin"]
    hard = d1 == "C" or (d1 == "B" and scene == "double_well")
    out["S6"] = gate(b["cells_over_16px"] == 0 or not hard,
                     f"{b['cells_over_16px']}/{b['cells']} cells over, worst {b['worst_p95']:.1f}",
                     "hard" if hard else "diagnostic (S7 carries readability)")
    return out


def verdicts(d, d1=D1_CHOICE, d2=D2_CHOICE, pend_rule=None):
    main = load(d, "main_scenes_dryrun.json"); m1 = load(d, "m1_v13_summary.json"); m1x = load(d, "m1_v13_t16_cm.json")
    m2 = load(d, "m2_s1_variants.json"); m3 = load(d, "m3_v13_summary.json")
    s5a = [load(d, f"s5_main_all_grouped{x}.json") for x in ("", "_B", "_C")]
    s5one = [load(d, f"s5_main{x}.json") for x in ("", "_B", "_C")]
    rev = d2 == "A"
    out = {}
    # ---- double well and pendulum: S1 / S4 / S6 only from the entry whose config matches the option
    for scene in ("double_well", "pendulum"):
        for g, r in main_rows(main_entry(main, scene, d1), scene, d1, rev, pend_rule).items():
            out[(scene, g)] = r
    # ---- S5 main scenes
    for scene in ("double_well", "pendulum"):
        src = s5a if rev else s5one
        out[(scene, "S5")] = s5_verdict(s5_pick(src, scene, d1), scene, d1, rev)
    # ---- M1
    if rev:
        c = (m1x or {}).get("S1_cm")
        out[("M1", "S1")] = (gate(c["denominator_share"] >= S1_DEN and c["pass_in_denominator"] >= S1_PASS,
                                  f"den {c['denominator_share']:.1%}, pass {c['pass_in_denominator']:.1%}",
                                  "centre of mass, measured; damped reference")
                             if c else missing("revised M1 S1 needs m1_v13_t16_cm.json (S1_cm)"))
        t = (m1x or {}).get("S4_T16")
        out[("M1", "S4")] = (gate(min(t["by_class"].values()) >= S4_LINE, f"T=16 min class {min(t['by_class'].values()):.0%}")
                             if t else missing("revised M1 S4 needs m1_v13_t16_cm.json (S4_T16)"))
    elif m1:
        s1 = m1["S1"]
        out[("M1", "S1")] = gate(s1["denominator_share"] >= S1_DEN and (s1["pass_rate"] or 0) >= S1_PASS,
                                 f"den {s1['denominator_share']:.1%}", "spring extensions (r10)")
        s4 = m1["S4_T8"]["by_class"]
        out[("M1", "S4")] = gate(min(s4.values()) >= S4_LINE, f"T=8 min class {min(s4.values()):.0%}")
    else:
        out[("M1", "S1")] = out[("M1", "S4")] = missing("no m1_v13_summary.json")
    out[("M1", "S6")] = (gate(not m1["S6"]["cells_over_16"], f"p95 {m1['S6']['p95_px']:.1f}") if m1
                         else missing("no m1_v13_summary.json"))
    # ---- M2 (new friction)
    if not m2:
        out[("M2", "S1")] = missing("no m2_s1_variants.json")
    else:
        k = "displacement" if rev else "r10"
        r = m2[k]
        out[("M2", "S1")] = gate(r["denominator_share"] >= S1_DEN and r["pass_rate"] >= S1_PASS,
                                 f"den {r['denominator_share']:.1%}, pass {r['pass_rate']:.1%}", k)
    # ---- M3
    if not m3:
        for g in ("S1", "S4", "S6"):
            out[("M3", g)] = missing("no m3_v13_summary.json")
        return out
    s1 = m3["S1"]
    if rev:
        den = 1.-s1["category_share"]["weak"]
        pas = (s1["category_share"]["free_flight"]*s1["pass_rate"]+s1["category_share"]["boundary"]*s1["boundary_moved_3f"])/den
        out[("M3", "S1")] = gate(den >= S1_DEN and pas >= S1_PASS, f"den {den:.1%}, pass {pas:.1%}", "boundary in denominator")
    else:
        out[("M3", "S1")] = gate(s1["denominator_share"] >= S1_DEN and s1["pass_rate"] >= S1_PASS,
                                 f"den {s1['denominator_share']:.1%}, pass {s1['pass_rate']:.0%}", "free flight only (r10)")
    if rev:
        by = m3.get("S4_T16_diagnostic", {}).get("by_class")
        out[("M3", "S4")] = (gate(min(by.values()) >= S4_LINE, f"T=16 min class {min(by.values()):.0%}") if by
                             else missing("revised M3 S4 needs S4_T16_diagnostic.by_class"))
    else:
        s4 = m3["S4_T8"]["by_class"]
        out[("M3", "S4")] = gate(min(s4.values()) >= S4_LINE, f"T=8 min class {min(s4.values()):.0%}")
    out[("M3", "S6")] = gate(not m3["S6"]["cells_over_16"], f"p95 {m3['S6']['p95_px']:.1f}")
    return out


def table(v, d1, d2):
    """MISSING rows count as not passed."""
    lines = [f"Gate verdicts, decision 1 = {d1}, decision 2 = {d2}", "", "| system | gate | verdict | value | note |",
             "|---|---|---|---|---|"]
    for (s, g), r in v.items():
        lines.append(f"| {s} | {g} | {r['verdict']} | {r['value']} | {r['note']} |")
    return "\n".join(lines)


if __name__ == "__main__":
    d = sys.argv[1]
    d1 = sys.argv[2] if len(sys.argv) > 2 else D1_CHOICE
    d2 = sys.argv[3] if len(sys.argv) > 3 else D2_CHOICE
    pr = sys.argv[4] if len(sys.argv) > 4 else PEND_RULE
    print(table(verdicts(d, d1, d2, pr), d1, d2) + (f"\n\nSlow-pendulum rule: {pr}" if d1 == "C" and d2 == "A" else ""))

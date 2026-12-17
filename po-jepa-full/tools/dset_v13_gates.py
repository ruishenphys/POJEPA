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

D1_CHOICE = "A"     # pending Jerry (card 1); A = recommended on the card
D2_CHOICE = "A"     # pending Jerry (card 2); A = recommended on the card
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


def s5_verdict(r, scene, d1, rev):
    """S5 for one main scene from one result entry r (or None)."""
    if r is None:
        return missing("no S5 result file for this definition")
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


def verdicts(d, d1=D1_CHOICE, d2=D2_CHOICE):
    main = load(d, "main_scenes_dryrun.json"); m1 = load(d, "m1_v13_summary.json"); m1x = load(d, "m1_v13_t16_cm.json")
    m2 = load(d, "m2_s1_variants.json"); m3 = load(d, "m3_v13_summary.json"); s5a = load(d, "s5_main_all_grouped.json")
    s5one = load(d, "s5_main.json"); t16 = load(d, "main_t16.json"); scan = load(d, "d1c_feasibility_scan.json")
    zd = load(d, "main_s4_zero_donor.json")   # DSET3-fix1 (Codex P2-3): S4 with zero donors allowed (1000 ids); preferred
    rev = d2 == "A"
    out = {}
    # ---- double well
    dw = main["double_well_drive_3_12" if d1 == "A" else "double_well_drive_1_4"] if d1 in ("A", "B") else None
    if dw is not None and [float(x) for x in dw["drive_range"]] != EXPECTED[d1]["double_well"]["drive"]:
        raise ValueError(f"main_scenes_dryrun.json entry has drive {dw['drive_range']}, option {d1} needs "
                         f"{EXPECTED[d1]['double_well']['drive']}")
    if dw is not None:
        s1 = dw["S1"]
        out[("double_well", "S1")] = gate(s1["denominator_share"] >= S1_DEN and s1["pass_rate_in_denominator"] >= S1_PASS,
                                         f"den {s1['denominator_share']:.1%}, pass {s1['pass_rate_in_denominator']:.1%}")
        key = f"double_well_{(3.0, 12.0) if d1 == 'A' else (1.0, 4.0)}_T8"
        s4 = zd[key]["by_class"] if zd else dw["S4_T8"]["by_class"]
        out[("double_well", "S4")] = gate(min(s4.values()) >= S4_LINE, f"min class {min(s4.values()):.1%}",
                                         "zero donors allowed" if zd else "")
        b = dw["S6_by_param_bin"]
        hard = d1 in ("B", "C")
        out[("double_well", "S6")] = gate(b["cells_over_16px"] == 0 or not hard,
                                         f"{b['cells_over_16px']}/{b['cells']} cells over, worst {b['worst_p95']:.1f}",
                                         "hard" if hard else "diagnostic (S7 carries readability)")
    else:
        row = next(r for r in scan["double_well"] if r["drive"] == [1., 3.5])
        out[("double_well", "S6")] = gate(row["over"] == 0, f"{row['over']}/{row['cells']} cells over, worst {row['worst']:.1f}",
                                         "hard; S1 / S2 / S4 to re-run on this range (scan only measured S6 and S4)")
        out[("double_well", "S4")] = gate(min(row["S4"]["by_class"].values()) >= S4_LINE,
                                         f"min class {min(row['S4']['by_class'].values()):.0%}")
    # ---- pendulum
    if d1 in ("A", "B"):
        pe = main["pendulum"]
        s1 = pe["S1"]
        out[("pendulum", "S1")] = gate(s1["denominator_share"] >= S1_DEN and s1["pass_rate_in_denominator"] >= S1_PASS,
                                      f"den {s1['denominator_share']:.1%}, pass {s1['pass_rate_in_denominator']:.1%}")
        s4 = dict(zd["pendulum_None_T8"]["by_class"] if zd else pe["S4_T8"]["by_class"])
        note = "zero donors allowed" if zd else ""
        if rev:
            s4.pop("C"); note += "; class C reported only"
        out[("pendulum", "S4")] = gate(min(s4.values()) >= S4_LINE, f"min class {min(s4.values()):.1%}", note)
        b = pe["S6_by_param_bin"]
        out[("pendulum", "S6")] = gate(True, f"{b['cells_over_16px']}/{b['cells']} cells over", "diagnostic (S7 carries readability)")
    else:
        row = next(r for r in scan["pendulum_small_swing"] if r["g_scale"] == .1 and r["drive_scale"] == .2)
        out[("pendulum", "S6")] = gate(row["over"] == 0, f"{row['over']}/{row['cells']} cells over, worst {row['worst']:.1f}", "hard")
        s4 = dict(row["S4_by_class"]); note = ""
        if rev:
            s4.pop("C"); note = "class C reported only"
        out[("pendulum", "S4")] = gate(min(s4.values()) >= S4_LINE, f"min class {min(s4.values()):.0%}", note)
    # ---- S5 main scenes
    for scene in ("double_well", "pendulum"):
        src = s5a if rev else s5one
        out[(scene, "S5")] = s5_verdict((src or {}).get(scene), scene, d1, rev)
    # ---- M1
    if rev:
        c = (m1x or {}).get("S1_cm")
        out[("M1", "S1")] = (gate(c["denominator_share"] >= S1_DEN and c["pass_in_denominator"] >= S1_PASS,
                                  f"den {c['denominator_share']:.1%}, pass {c['pass_in_denominator']:.1%}",
                                  "centre of mass, measured; damped reference")
                             if c else missing("revised M1 S1 needs m1_v13_t16_cm.json (S1_cm)"))
    else:
        s1 = m1["S1"]
        out[("M1", "S1")] = gate(s1["denominator_share"] >= S1_DEN and (s1["pass_rate"] or 0) >= S1_PASS,
                                 f"den {s1['denominator_share']:.1%}", "spring extensions (r10)")
    if rev:
        t = (m1x or {}).get("S4_T16")
        out[("M1", "S4")] = (gate(min(t["by_class"].values()) >= S4_LINE, f"T=16 min class {min(t['by_class'].values()):.0%}")
                             if t else missing("revised M1 S4 needs m1_v13_t16_cm.json (S4_T16)"))
    else:
        s4 = m1["S4_T8"]["by_class"]
        out[("M1", "S4")] = gate(min(s4.values()) >= S4_LINE, f"T=8 min class {min(s4.values()):.0%}")
    out[("M1", "S6")] = gate(not m1["S6"]["cells_over_16"], f"p95 {m1['S6']['p95_px']:.1f}")
    # ---- M2 (new friction)
    if not m2:
        out[("M2", "S1")] = missing("no m2_s1_variants.json")
    else:
        k = "displacement" if rev else "r10"
        r = m2[k]
        out[("M2", "S1")] = gate(r["denominator_share"] >= S1_DEN and r["pass_rate"] >= S1_PASS,
                                 f"den {r['denominator_share']:.1%}, pass {r['pass_rate']:.1%}", k)
    # ---- M3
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
    print(table(verdicts(d, d1, d2), d1, d2))

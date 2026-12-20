"""Certify the headline slots of one judgement unit and freeze the record (stage E3; prereg 12.4, supplementary 5).

    python tools/physics_exam_v2/certify_exam.py --e2 <E2 dir> --system kinematics --mc-seed <registered>
        --outer-seed <registered> --allocation <frozen raw test allocation json>
        --out <results>/exam/certification/kinematics/record.json [--dev]

A system's outer test-like sets follow the frozen registered raw stratified allocation (--allocation; required outside
--dev). The record keeps it with the collapse map and the per-scene sizes (monte_carlo.design); judge_exam.py refuses a
test table whose raw stratum counts differ from it.

Runs on the certification set only, before any model output is opened: the Monte Carlo with the complete decision rule,
tier vectors per Holm family (16 per system, 64 for C), the fixed point and selection (addendum T4), the borderline
annotation and the frozen coverage check (supplementary 5.3 / 4.3 for systems, prereg 12.4 for the double well). Inputs
come from E2: `load_slot_inputs(e2_dir, system) -> {Slot: SlotInput}` and `coverage_counts(e2_dir, system) -> {slot key:
dict}` (keyword arguments of certify.coverage_system for systems, of certify.coverage for the double well).

--dev uses small Monte Carlo sizes (draws 50, B 200, borderline 5 x 20) for smoke runs; such a record is never formal
(certified_slots refuses it unless the judge runs with --dev, and then every result is exploratory).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/"src"))

from po_jepa.physics_exam_v2 import certify as C          # noqa: E402
from po_jepa.physics_exam_v2 import judge as J            # noqa: E402
from po_jepa.physics_exam_v2 import registry as R         # noqa: E402
from po_jepa.physics_exam_v2 import stats                 # noqa: E402

DEV = dict(draws=50, boot=200, outer=5, inner=20)
FORMAL = dict(draws=C.MC_DRAWS, boot=stats.B, outer=C.BORDERLINE_OUTER, inner=C.BORDERLINE_INNER)


def hooks():
    try:
        from po_jepa.physics_exam_v2.e2 import io as m
        return m.load_slot_inputs, m.coverage_counts
    except (ImportError, AttributeError):
        from po_jepa.physics_exam_v2.e2 import slots as m
        return m.load_slot_inputs, m.coverage_counts


def load_allocation(path, unit):
    """{stratum label: n_h} of `unit` from a frozen allocation json (flat, or keyed by unit dir / unit name)."""
    raw = json.loads(Path(path).read_text())
    for k in (R.SYSTEM_DIRNAME[unit], unit):
        if isinstance(raw.get(k), dict):
            raw = raw[k]
            break
    if not raw or not all(isinstance(v, int) and v >= 0 for v in raw.values()):
        raise SystemExit(f"{path}: not a stratum allocation {{label: n_h}} for {unit}")
    return {str(k): int(v) for k, v in raw.items()}


def certify_unit(inputs, counts, unit, mc_seed, outer_seed, sizes, allocation=None):
    unit = R.unit_name(unit)
    slots = J.slots_of([unit])
    if set(inputs) != set(slots):
        raise ValueError(f"{unit}: slot inputs {sorted(s.key for s in inputs)} != {[s.key for s in slots]}")
    rec = C.run_certification(inputs, mc_seed, outer_seed, units=(unit,),
                              allocation=None if allocation is None else {unit: allocation}, **sizes)
    checks = {}
    for s in slots:
        c = counts.get(s.key)
        if c is None:
            checks[s.key] = (False, ["no coverage counts"])
        elif R.unit(unit).kind == "system":
            checks[s.key] = C.coverage_system(s, **c)
        else:
            checks[s.key] = C.coverage(s, **c)
    return C.annotate_coverage(rec, checks)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e2", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--mc-seed", type=int, required=True)
    ap.add_argument("--outer-seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allocation", help="frozen registered raw test allocation of a system, json {stratum label: n_h} "
                                         "or {unit dir: {stratum label: n_h}} (required for a formal system record)")
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    unit = R.unit_name(a.system)
    alloc = load_allocation(a.allocation, unit) if a.allocation else None
    if R.unit(unit).kind == "system" and alloc is None and not a.dev:
        # R3: the outer test-like sets follow the registered raw stratified allocation, never the certification set's
        # own label frequencies (Codex E3-1 P1 #1); the record keeps it (monte_carlo.design) for the judge to check
        raise SystemExit(f"{unit}: a formal system certification needs the registered test allocation (--allocation)")
    load_inputs, load_counts = hooks()
    rec = certify_unit(load_inputs(a.e2, unit), load_counts(a.e2, unit), unit, a.mc_seed, a.outer_seed,
                       DEV if a.dev else FORMAL, allocation=alloc)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    problems = C.formal_record_problems(rec)
    print(json.dumps({"record": str(out), "sha256": rec["sha256"], "selected_tau": rec["selected_tau"],
                      "certified": {e["slot"]: e["certified"] for e in rec["slots"]}, "formal": not problems,
                      "problems": problems}))


if __name__ == "__main__":
    main()

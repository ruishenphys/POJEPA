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
dict}`, both through po_jepa.physics_exam_v2.e2_boundary (Codex E3-fix2 R1, R2): a system keeps E2's entry
(certify.coverage_system); a Stage 1 slot gets certify.coverage keyword arguments from E2's real coverage entry (QA2
windows / trajectories; the double-well crossing count only if E2 supplies it). The pendulum has no E2 unit of its own:
it is read from E2 unit O (dirname vibration), scene O2, through E2's checked loaders.

The two Stage 1 main scenes form one Holm family (R1): certify them together with --system double_well,pendulum (one
record, all eight slots, 256 tier vectors; written to <cert>/stage1/record.json). Every slot entry records the family it
was certified in ("family"); judge_exam.py refuses a record whose family differs from the judged one (Codex E3-fix1 F2).

--dev uses small Monte Carlo sizes (draws 50, B 200, borderline 5 x 20) for smoke runs and reads E2's development
products (allow_development / development budget, Codex E3-fix1 F5); such a record is never formal (certified_slots
refuses it unless the judge runs with --dev, and then every result is exploratory).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/"src"))

from po_jepa.physics_exam_v2 import certify as C          # noqa: E402
from po_jepa.physics_exam_v2 import e2_boundary as B     # noqa: E402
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


def dev_budget():
    """E2's development budget (switches its formal read-side checks off; smoke runs only)."""
    from po_jepa.physics_exam_v2.e2.slots import development_budget
    return development_budget()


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


def units_of(system):
    """Judgement units of a --system argument: one system or scene, or the Stage 1 scenes together (comma-separated)."""
    units = [R.unit_name(x) for x in str(system).split(",") if x] if isinstance(system, str) else         [R.unit_name(x) for x in system]
    if len(units) > 1 and sorted(units) != sorted(R.STAGE1_SCENES):
        raise SystemExit(f"{system}: only the Stage 1 main scenes {R.STAGE1_SCENES} are certified jointly")
    return [u for u in R.STAGE1_SCENES if u in units] if len(units) > 1 else units


def certify_unit(inputs, counts, unit, mc_seed, outer_seed, sizes, allocation=None):
    """Certification record of one system / scene, or of the Stage 1 scenes jointly (unit = both scene names, all
    eight slots in one family)."""
    units = units_of(unit)
    slots = J.slots_of(units)
    if set(inputs) != set(slots):
        raise ValueError(f"{units}: slot inputs {sorted(s.key for s in inputs)} != {[s.key for s in slots]}")
    if allocation is not None and len(units) != 1:
        raise ValueError("a registered test allocation belongs to one system")
    rec = C.run_certification(inputs, mc_seed, outer_seed, units=tuple(units),
                              allocation=None if allocation is None else {units[0]: allocation}, **sizes)
    checks = {}
    for s in slots:
        c = counts.get(s.key)
        if c is None:
            checks[s.key] = (False, ["no coverage counts"])
        elif R.unit(s.scene).kind == "system":
            checks[s.key] = C.coverage_system(s, **c)
        else:
            checks[s.key] = C.coverage(s, **B.scene_coverage(s, c))    # E2's real entry or kwargs (R1)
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
    units = units_of(a.system)
    unit = units[0]
    alloc = load_allocation(a.allocation, unit) if a.allocation else None
    if R.unit(unit).kind == "system" and alloc is None and not a.dev:
        # R3: the outer test-like sets follow the registered raw stratified allocation, never the certification set's
        # own label frequencies (Codex E3-1 P1 #1); the record keeps it (monte_carlo.design) for the judge to check
        raise SystemExit(f"{unit}: a formal system certification needs the registered test allocation (--allocation)")
    load_inputs, load_counts = hooks()
    # --dev reaches E2's loaders: development products are read only then (Codex E3-fix1 F5); formal keeps E2's default
    inputs, counts = {}, {}
    for u in units:
        # E2 unit of u (pendulum: unit O, scene O2; Codex E3-fix2 R2) and Stage 1 coverage kwargs (R1)
        inputs.update(B.load_slot_inputs(load_inputs, a.e2, u, allow_development=bool(a.dev)))
        counts.update(B.coverage_counts(load_counts, a.e2, u, budget=dev_budget() if a.dev else None))
    rec = certify_unit(inputs, counts, units, a.mc_seed, a.outer_seed, DEV if a.dev else FORMAL, allocation=alloc)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    problems = C.formal_record_problems(rec)
    print(json.dumps({"record": str(out), "sha256": rec["sha256"], "selected_tau": rec["selected_tau"],
                      "certified": {e["slot"]: e["certified"] for e in rec["slots"]}, "formal": not problems,
                      "problems": problems}))


if __name__ == "__main__":
    main()

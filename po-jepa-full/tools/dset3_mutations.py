"""DSET3 mutation check (project rule: 10-15 deliberate faults in code that changes experiment numbers; only the related test
file runs). Usage (from po-jepa-full/): python tools/dset3_mutations.py  → one KILLED / SURVIVED line per mutation.
Covers the schedule=v13 knob wiring, the S8 decision switches (D1 ranges and pendulum initial values, D3 push) and the
double-well crossing flags (Codex DSET3 P2-2). Each file is restored after its run."""
import os
import pathlib
import subprocess
import sys

M = [
    ("src/po_jepa/variants.py", '"A": {"double_well": {"drive": _R(3., 12., 2.1, 3.)}},', '"A": {"double_well": {"drive": _R(3., 11., 2.1, 3.)}},'),
    ("src/po_jepa/systems.py", "s = schedule.generate(spec.system, simulation._rng(trajectory_id, 1), horizon)",
     "s = schedule.generate(spec.system, simulation._rng(trajectory_id, 2), horizon)"),
    ("src/po_jepa/systems.py", 'return k.schedule == "v13" or', 'return True or'),
    ("src/po_jepa/variants.py", "    if v.horizon != SCHEDULE_HORIZON:", "    if False:"),
    ("src/po_jepa/physlaw/schedule.py", '"phases": [s.phase for s in segs]', '"phases": [s.phase for s in segs[1:]]'),
    ("src/po_jepa/systems.py", '    if v.schedule == "v13":\n        return schedule_controls', '    if v.schedule == "v14":\n        return schedule_controls'),
    ("src/po_jepa/physlaw/schedule.py", "np.array([s.end for s in segs], dtype=np.int64)", "np.array([s.natural_end for s in segs], dtype=np.int64)"),
    ("src/po_jepa/variants.py", '    fixed = V13_FIXED.get(system, {}) if v.schedule == "v13" else {}', "    fixed = {}"),
    ("src/po_jepa/second_order.py", "return np.array([g.uniform(-a, a), g.uniform(-w, w)])", "return np.array([g.uniform(-a, a), g.uniform(-3., 3.)])"),
    ("src/po_jepa/variants.py", '"pendulum": {"g_over_l": _R(.5, 1.3, 1.3, 1.6),', '"pendulum": {"g_over_l": _R(.5, 1.5, 1.5, 1.6),'),
    ("src/po_jepa/variants.py", 'if not (s == "push" and d3 == "B"))', 'if not (s == "push" and d3 == "A"))'),
    ("src/po_jepa/physlaw/experiments.py", "        k = lab[lab != 0]", "        k = lab"),
    ("src/po_jepa/physlaw/experiments.py", "int(dw_well_labels(x_history, well)[-1]) if x_history is not None else 0",
     "0 if x_history is not None else 0"),
    ("src/po_jepa/physlaw/experiments.py", '"final_well_changed": bool(a[-1] != 0 and b[-1] != 0 and a[-1] != b[-1])',
     '"final_well_changed": bool(a[-1] != b[-1])'),
    # DSET3-fix2
    ("tools/encode_v7.py", '                if old_gen.get("v13_choices") != dict(variants.V13_CHOICES):',
     '                if False:'),
    ("tools/encode_v7.py", '**({"v13_choices": dict(variants.V13_CHOICES)} if SCHEDULE_SOURCE in generator_sources else {}),',
     '**({"v13_choices": {"D1": "A", "D3": "A"}} if SCHEDULE_SOURCE in generator_sources else {}),'),  # equivalent while V13_CHOICES was A/A
    ("tools/dset_v13_m2.py", "        return L*L*(.5-x/6.+x*x/24.)", "        return L*L*(.5-x/6.)"),
    ("tools/dset_v13_m2.py", "    return ref*g*drift(g, L)", "    return ref*drift(g, L)"),
    # slow-pendulum S1 / S4 rule (S8 decision 1 = C)
    ("tools/dset_v13_gates.py", 'slow = scene == "pendulum" and d1 == "C" and rev', 'slow = scene == "pendulum" and d1 in ("A", "C") and rev'),
    ("tools/dset_v13_gates.py", 's4 = dict(e["S4_T16"]["by_class"]); note = "T = 16', 's4 = dict(e["S4_T8"]["by_class"]); note = "T = 16'),
    ("tools/dset_v13_gates.py", 's4.pop("B", None); s4.pop("C", None); note = "T = 8', 's4.pop("C", None); note = "T = 8'),
    ("tools/dset_v13_gates.py", 'p = s1.get("pass_rate_in_denominator_end_3f")', 'p = s1.get("pass_rate_in_denominator")'),
]

if __name__ == "__main__":
    env = {**os.environ, "PYTHONPATH": "src", "OMP_NUM_THREADS": "1"}
    only = sys.argv[1:]                                   # optional: indices of the mutations to run
    for j, (f, a, b) in enumerate(M):
        if only and str(j) not in only:
            continue
        p = pathlib.Path(f); t = p.read_text(encoding="utf-8")
        assert t.count(a) == 1, a
        p.write_text(t.replace(a, b), encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_dset3_schedule.py"],
                               capture_output=True, text=True, env=env)
            print("KILLED" if r.returncode else "SURVIVED", f, b.splitlines()[0][:70], flush=True)
        finally:
            p.write_text(t, encoding="utf-8")

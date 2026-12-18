"""Deliberate breakages for V14-split (physlaw.textbook, physlaw.textbook_m2, the scene rows of physlaw.schedule).
Caught = pytest exit 1 with FAILED lines. Run from po-jepa-full: python tools/v14_split_mutations.py."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT/"src/po_jepa/physlaw/textbook_m2.py"
TB = ROOT/"src/po_jepa/physlaw/textbook.py"
SCH = ROOT/"src/po_jepa/physlaw/schedule.py"
CAL = ROOT/"tools/v14_split_calibrate.py"
ACC = ROOT/"tools/v14_split_accept.py"
TESTS = ["tests/test_v14_split_scenes.py"]
M = [
    ("kinematics coupling becomes a force", SC, '    name = "tilt_single_puck"\n    MODE = "gravity"', '    name = "tilt_single_puck"\n    MODE = "push0"'),
    ("push_all pushes only puck 0", SC, '    name = "push_all_pucks"\n    MODE = "uniform"', '    name = "push_all_pucks"\n    MODE = "push0"'),
    ("mode not written into params", SC, '{**st.params, "mode": self.MODE}', '{**st.params, "mode": "uniform"}'),
    ("friction range not from the config", SC, 'MU = Coef(0., _C["mu_hi"], _C["mu_hi"], 2*_C["mu_hi"],', 'MU = Coef(0., .3, .3, .6,'),
    ("A0 keeps the drawn velocity", SC, '            geo["v0"] = np.zeros_like(geo["v0"])', '            pass'),
    ("multi scenes draw 1-3 pucks", SC, '    COUNTS = (2, 3)\n    SHAPES = ("n4",)\n    MARKER = True', '    COUNTS = (1, 2, 3)\n    SHAPES = ("n4",)\n    MARKER = True'),
    ("held-out shape ignored", SC, 'n = 4 if shape == "n4" else', 'n = 3 if shape == "n4" else'),
    ("invisible mass gets an extrapolation range", SC, '"m2": _mass(False), "m3": _mass(False),', '"m2": _mass(True), "m3": _mass(False),'),
    ("actions read a coefficient", SC, '        return self.plan(trajectory_id).u\n', '        return self.plan(trajectory_id).u*(1.-1e-3*float(self.setup(trajectory_id).params["gamma"] > .1))\n'),
    ("marker on every scene", SC, '            if self.MARKER:\n', '            if True:\n'),
    ("scene order swapped", TB, 'Scene("newton", 2, "push_all_pucks"', 'Scene("newton", 3, "push_all_pucks"'),
    ("extension overlaps validation", TB, '    tail = range(EXTENSION.start, EXTENSION.start+max(n_train-len(TRAIN), 0))',
     '    tail = range(VALIDATION.start, VALIDATION.start+max(n_train-len(TRAIN), 0))'),
    ("extension ids count as test", TB, '    if trajectory_id in TRAIN or trajectory_id in EXTENSION:\n        return "train"',
     '    if trajectory_id in TRAIN:\n        return "train"\n    if trajectory_id in EXTENSION:\n        return "test"'),
    ("rest shorter than settle", SCH, 'PUCK_SETTLE = (6, 12)', 'PUCK_SETTLE = (2, 12)'),
    ("push floors taken from the tilt table", SCH, '    key = "tilt_pucks" if name.startswith("tilt") else "push_pucks"', '    key = "tilt_pucks"'),
    ("schedule still v1.3", SC, 'HORIZON, version="v14")', 'HORIZON, version="v13")'),
    ("static floor left out of the rows", SCH, 'fl = {L: max(f, PUCK_STATIC_FLOOR[key]) for L, f in V14_FLOORS[key].items()}', 'fl = dict(V14_FLOORS[key])'),
    ("static floor ignores extrapolation", SC, 'for k in [None]+[k for k, c in C.items() if c.ext_hi is not None and c.ext_hi != c.hi])', 'for k in [None])'),
    ("static floor without margin", SCH, 'PUCK_STATIC_FLOOR = {"tilt_pucks": .18, "push_pucks": .31}', 'PUCK_STATIC_FLOOR = {"tilt_pucks": .15, "push_pucks": .26}'),
    ('retry keeps the old actions', SC, '        g = learnability.rng_retry(attempt, *core.entropy(self.name, trajectory_id, core.STREAM_ACTION))', '        g = core.rng(self.name, trajectory_id, core.STREAM_ACTION)'),
    ('retry keeps coefficients and layout', SC, '    if a == 0:\n        yield\n        return', '    if True:\n        yield\n        return'),
    ('cut segments reject', SC, '            if not full:\n                out["cut_fail"] += 1', '            if False:\n                out["cut_fail"] += 1'),
    ('acceptance never rejects', SC, '            if not rep["fail"]:', '            if True:'),
    ('wall reason too narrow', SC, '    lo = (x <= radius+WALL_SLACK) & (d < 0)', '    lo = (x <= radius-WALL_SLACK) & (d < 0)'),
    ("wall reason one axis only", SC, '    return bool((lo | hi).any())', '    return bool((lo | hi)[..., 0].any())'),
    ("retry cap one generation too many", SC, '        for a in range(rule.max_attempts):', '        for a in range(rule.max_attempts+1):'),
    ("cells: failing segments counted as passing", SC, 's[0] += 1; s[1] += not ok', 's[0] += 1; s[1] += 0'),
    ("cells: |u| thirds ignored", SC, 'f"{c}/q{q}/u{int(np.digitize(u, U_CELL_EDGES))+1}"', 'f"{c}/q{q}/u1"'),
    ("cells: alarm on the overall line", SC, '"cell_alarm": bool(worst[1] > rule.max_cell_reject)', '"cell_alarm": bool(worst[1] > .2)'),
    ("cells: min_cell ignored", SC, 'if v["generated"] >= rule.min_cell}', 'if v["generated"] >= 0}'),
    ("cells: rejected generations dropped", SC, '            attempts.append({"params": coef, "rejected": bool(rep["fail"]), "seg": rep["seg"]})', '            attempts.append({"params": coef, "rejected": False, "seg": rep["seg"]})'),
    ("counterfactual refusal not caught", SC, '            except RuntimeError as e:          # the integrator refuses a counterfactual', '            except ZeroDivisionError as e:          # the integrator refuses a counterfactual'),
    ("calibration rows with the v1.3 B gaps", CAL, 'settle=SETTLE, gap=SETTLE, amp=S.AmplitudeRule(fl))', 'settle=SETTLE, amp=S.AmplitudeRule(fl))'),
    ("accept summary drops failed ids", ACC, 'rej = sum(len(r["rejected"]) for r in rr)+failed', 'rej = sum(len(r["rejected"]) for r in rr)'),
    ("integrator check never stops", CAL, '    if worst > INTEGRATOR_TOL:', '    if worst > 1e9:'),
    ("cells: discarded segments not counted", SC, '                s[2] += g["rejected"]', '                s[2] += 0'),
    ("cells: corner tier merged into u3", SC, 'U_CELL_EDGES = (1/6, 2/6, .5+1e-9)', 'U_CELL_EDGES = (1/6, 2/6)'),
    ("scene ids without the physics system", SC, '        sid = f"{self.physics_system}/{self.name}"', '        sid = f"forced_bodies/{self.name}"'),
]


def run():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *TESTS], cwd=ROOT,
                       capture_output=True, text=True, timeout=1800)
    return p.returncode, p.stdout


ONLY = sys.argv[1:]                     # optional: run only the mutations whose name contains one of these words
rc, out = run()
assert rc == 0, out[-2000:]
caught = 0
M = [m for m in M if not ONLY or any(w in m[0] for w in ONLY)]
for name, path, old, new in M:
    src = path.read_text(encoding="utf-8")
    assert src.count(old) == 1, (name, src.count(old))
    path.write_text(src.replace(old, new), encoding="utf-8")
    try:
        rc, out = run()
    finally:
        path.write_text(src, encoding="utf-8")
    ok = rc in (1, 2) and ("FAILED" in out or "ERROR" in out)
    caught += ok
    first = next((ln for ln in out.splitlines() if ln.startswith(("FAILED", "ERROR"))), "")
    print(("CAUGHT " if ok else "MISSED ")+name, "|", first[:150], flush=True)
print(f"{caught}/{len(M)} caught")
sys.exit(0 if caught == len(M) else 1)

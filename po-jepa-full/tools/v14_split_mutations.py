"""Deliberate breakages for V14-split (physlaw.textbook, physlaw.textbook_m2, the scene rows of physlaw.schedule).
Caught = pytest exit 1 with FAILED lines. Run from po-jepa-full: python tools/v14_split_mutations.py."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT/"src/po_jepa/physlaw/textbook_m2.py"
TB = ROOT/"src/po_jepa/physlaw/textbook.py"
SCH = ROOT/"src/po_jepa/physlaw/schedule.py"
TESTS = ["tests/test_v14_split_scenes.py"]
M = [
    ("kinematics coupling becomes a force", SC, '    name = "tilt_single_puck"\n    MODE = "gravity"', '    name = "tilt_single_puck"\n    MODE = "push0"'),
    ("push_all pushes only puck 0", SC, '    name = "push_all_pucks"\n    MODE = "uniform"', '    name = "push_all_pucks"\n    MODE = "push0"'),
    ("mode not written into params", SC, '{**st.params, "mode": self.MODE}', '{**st.params, "mode": "uniform"}'),
    ("old friction range", SC, 'MU = Coef(0., .3, .3, .6,', 'MU = Coef(0., .6, .6, .8,'),
    ("A0 keeps the drawn velocity", SC, '            geo["v0"] = np.zeros_like(geo["v0"])', '            pass'),
    ("multi scenes draw 1-3 pucks", SC, '    COUNTS = (2, 3)\n    SHAPES = ("n4",)\n    MARKER = True', '    COUNTS = (1, 2, 3)\n    SHAPES = ("n4",)\n    MARKER = True'),
    ("held-out shape ignored", SC, 'n = 4 if shape == "n4" else', 'n = 3 if shape == "n4" else'),
    ("invisible mass gets an extrapolation range", SC, '"m2": _mass(False), "m3": _mass(False),', '"m2": _mass(True), "m3": _mass(False),'),
    ("actions read a coefficient", SC, '        return self.plan(trajectory_id).u\n', '        return self.plan(trajectory_id).u*(1.-1e-3*float(self.setup(trajectory_id).params["gamma"] > .2))\n'),
    ("marker on every scene", SC, '            if self.MARKER:\n', '            if True:\n'),
    ("scene order swapped", TB, 'Scene("newton", 2, "push_all_pucks"', 'Scene("newton", 3, "push_all_pucks"'),
    ("extension overlaps validation", TB, '    tail = range(EXTENSION.start, EXTENSION.start+max(n_train-len(TRAIN), 0))',
     '    tail = range(VALIDATION.start, VALIDATION.start+max(n_train-len(TRAIN), 0))'),
    ("extension ids count as test", TB, '    if trajectory_id in TRAIN or trajectory_id in EXTENSION:\n        return "train"',
     '    if trajectory_id in TRAIN:\n        return "train"\n    if trajectory_id in EXTENSION:\n        return "test"'),
    ("no rest after a random push", SCH, 'threshold_grid=True, a0_rest_start=True, settle=PUCK_SETTLE)', 'threshold_grid=True, a0_rest_start=True)'),
    ("scene ids without the physics system", SC, '        sid = f"{self.physics_system}/{self.name}"', '        sid = f"forced_bodies/{self.name}"'),
]


def run():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *TESTS], cwd=ROOT,
                       capture_output=True, text=True, timeout=1800)
    return p.returncode, p.stdout


rc, out = run()
assert rc == 0, out[-2000:]
caught = 0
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

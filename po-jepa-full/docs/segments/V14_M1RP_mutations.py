"""Deliberate-breakage run for V14-m1-reverse-pair (M1 v1.4 option B: every second push is the reverse impulse of the one
before it). Each mutation applied alone to schedule.py; only tests/test_v14_m1.py and tests/test_v14_core.py.
Usage: python V14_M1RP_mutations.py <path to po-jepa-full>. Verdicts and byte-safe restore as V14_M1_mutations.py."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "po-jepa-full").resolve()
SCHED = "src/po_jepa/physlaw/schedule.py"
MUT = [
 ("R01 pairs shifted by one push (2nd with 3rd)", SCHED, "    for k in range(1, len(pushes), 2):\n", "    for k in range(2, len(pushes), 2):\n"),
 ("R02 reverse value not scaled by the length ratio", SCHED, "        v = -np.asarray(a.value)*La/Lb\n", "        v = -np.asarray(a.value)\n"),
 ("R03 reverse value not the opposite direction", SCHED, "        v = -np.asarray(a.value)*La/Lb\n", "        v = np.asarray(a.value)*La/Lb\n"),
 ("R04 floor of the reversed push not applied", SCHED, "r2 = min(max(r, sched.amp.floor(Lb)), math.sqrt(.5))", "r2 = min(r, math.sqrt(.5))"),
 ("R05 magnitude cap sqrt(0.5) dropped", SCHED, "r2 = min(max(r, sched.amp.floor(Lb)), math.sqrt(.5))", "r2 = max(r, sched.amp.floor(Lb))"),
 ("R06 tier of a reversed push copied from the replaced draw", SCHED, "        tier = 2 if r2 > .5 else 0\n", "        tier = b.tier\n"),
 ("R07 replaced indices not recorded in meta", SCHED, 'meta = {**meta, "reverse_pair": replaced}', 'meta = {**meta, "reverse_pair": []}'),
 ("R08 M1 row without reverse pairing", SCHED, "drive_amp=drive or None, reverse_pair=True)", "drive_amp=drive or None)"),
 ("R09 natural length used for the impulse", SCHED, "        La, Lb = a.end-a.start, b.end-b.start\n",
  "        La, Lb = a.natural_end-a.start, b.natural_end-b.start\n"),
 ("R10 reverse_pair accepted without an amplitude rule", SCHED,
  "        if self.reverse_pair and (self.amp is None or self.threshold_grid):", "        if self.reverse_pair and self.threshold_grid:"),
]


def run_tests():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_v14_m1.py",
                           "tests/test_v14_core.py"], cwd=ROOT, capture_output=True, text=True,
                          env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin:/usr/local/bin"})


def verdict(r):
    out = r.stdout.splitlines()
    failed = [l for l in out if l.startswith("FAILED")]
    errors = any(l.startswith("ERROR") for l in out) or "error" in (out[-1] if out else "error")
    if r.returncode == 1 and failed and not errors:
        return True, failed[0]
    if r.returncode == 0 and out and " passed" in out[-1]:
        return False, out[-1]
    return None, (r.stdout+r.stderr).strip().splitlines()[-3:]


results = []
base = verdict(run_tests())
assert base[0] is False, f"the unmutated selection must pass first: {base}"
for name, rel, old, new in MUT:
    path = ROOT/rel
    orig_bytes = path.read_bytes()
    orig = orig_bytes.decode("utf-8")
    assert orig.count(old) == 1, name
    try:
        path.write_bytes(orig.replace(old, new).encode("utf-8"))
        caught, detail = verdict(run_tests())
    finally:
        path.write_bytes(orig_bytes)
    results.append({"mutation": name, "caught": caught, "detail": detail})
    print(results[-1], flush=True)
print(json.dumps({"caught": sum(x["caught"] is True for x in results), "errors": sum(x["caught"] is None for x in results),
                  "of": len(results)}))

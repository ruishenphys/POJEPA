"""Deliberate-breakage run for V14-m1-visibility (M1 under data spec v1.4: gamma upper end 0.1, per-length floors, class D
drive rule, calibration tool). Each mutation applied alone to one file; only tests/test_v14_m1.py and tests/test_v14_core.py.
Usage: python V14_M1_mutations.py <path to po-jepa-full>. Verdicts as DSET3_M1GEO_mutations.py (a real FAILED line, the
unmutated selection passing first); files are read and restored as bytes."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "po-jepa-full").resolve()
MECH = "src/po_jepa/physlaw/mechanics.py"
SCHED = "src/po_jepa/physlaw/schedule.py"
TOOL = "tools/v14_m1_check.py"
MUT = [
 ("V01 gamma upper end left at 0.4", MECH, "    V14_GAMMA_HI = .1\n", "    V14_GAMMA_HI = .4\n"),
 ("V02 v1.4 gamma loses its zero subset", MECH, "log=g.log, p_zero=g.p_zero,", "log=g.log, p_zero=0.,"),
 ("V03 no margin on the floors", SCHED, "M1_MARGIN = 1.2 ", "M1_MARGIN = 1.0 "),
 ("V04 floors above 0.5 kept", SCHED, "        if f <= .5:\n            out[L] = f\n", "        if f <= .6:\n            out[L] = f\n"),
 ("V05 registered 6-tick response inflated", SCHED, "6: 10.25,", "6: 12.25,"),
 ("V06 class B kept in the M1 row", SCHED, "w = (.35, .10, 0., .15, .10, .30) if drive else (.45, .10, 0., .15, 0., .30)",
  "w = (.35, .10, .15, .15, .10, .15) if drive else (.45, .10, .15, .15, 0., .15)"),
 ("V07 class D weight not restored when a period passes", SCHED,
  "w = (.35, .10, 0., .15, .10, .30) if drive else", "w = (.45, .10, 0., .15, 0., .30) if drive else"),
 ("V08 v1.4 drive amplitude ignores its floor", SCHED, "u, tier = draw_value_floor(g, lo, sched.amp.u_hi)",
  "u, tier = draw_value(g, False)"),
 ("V09 drive periods off the grid accepted", SCHED, "if P not in D_PERIODS or not 0. < f <= self.amp.u_hi:",
  "if not 0. < f <= self.amp.u_hi:"),
 ("V10 drive floors keep periods above 0.5", SCHED, "        if f <= .5:\n            out.append((P, f))",
  "        if f <= 1.5:\n            out.append((P, f))"),
 ("V11 main-tier magnitude ignores the floor", SCHED, "        r = lo+(rule.u_hi-lo)*b\n", "        r = .03+(rule.u_hi-.03)*b\n"),
 ("V12 superposition shifted by one tick", TOOL, "        R[:, j+1:w+1] += h[:, 1:w+1-j]\n    th = 2*math.pi*np.arange(ndir)/ndir",
  "        R[:, j+1:w+1] += h[:, 0:w-j]\n    th = 2*math.pi*np.arange(ndir)/ndir"),
 ("V13 impulse response not per unit |u|", TOOL, "out.append((positions(M.advance(y0, u, st, 0, T), n)-base)/AMP)",
  "out.append(positions(M.advance(y0, u, st, 0, T), n)-base)"),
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

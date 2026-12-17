"""Deliberate-breakage check for the one-dimensional pendulum torque (V14-pend-torque): each mutation edits one source line,
runs tests/test_v14_pend_torque.py (and tests/test_v14_core.py), expects a failure, restores the file.

Usage: python tools/mutate_pend_torque.py [python executable] [extra pytest args, e.g. --basetemp DIR]
A mutation counts as caught only when pytest exits 1 and its JUnit report has a test that failed in its call phase (setup or
collection errors and exits 2-5 -> MISSED); the
unmutated tree must pass first. Files are read and written as UTF-8 (they hold non-ASCII comments).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SO, SC, LNF = "src/po_jepa/second_order.py", "src/po_jepa/physlaw/schedule.py", "src/po_jepa/physlaw/learnability.py"
MUTATIONS = [
    ("torque on u_y", SO, "return np.stack((om, -gl*np.sin(th)-gamma*om+k*u[0]))", "return np.stack((om, -gl*np.sin(th)-gamma*om+k*u[1]))"),
    ("tangential projection kept", SO, "return np.stack((om, -gl*np.sin(th)-gamma*om+k*u[0]))",
     "return np.stack((om, -gl*np.sin(th)-gamma*om+k*u[0]*np.cos(th)))"),
    ("gravity term sign", SO, "return np.stack((om, -gl*np.sin(th)-gamma*om+k*u[0]))", "return np.stack((om, gl*np.sin(th)-gamma*om+k*u[0]))"),
    ("drive ignored", SO, "        k = self.K if k is None else k\n        th, om = q[0], q[1]", "        k = self.K\n        th, om = q[0], q[1]"),
    ("u_y not rejected", SO, "if np.any(np.asarray(u, dtype=float)[1] != 0.):", "if False:"),
    ("one sign only", SC, "return np.array([r if c < .5 else -r, 0.]), 0", "return np.array([r, 0.]), 0"),
    ("floor ignored", SC, "        r = lo+(rule.u_hi-lo)*b\n        return", "        r = rule.u_hi*b\n        return"),
    ("u_y leaks", SC, "return np.array([r if c < .5 else -r, 0.]), 0", "return np.array([r if c < .5 else -r, .1*r]), 0"),
    ("manifest flag dropped", SC, '        meta["action_dims"] = 1', "        pass"),
    ("pendulum row planar", SC, 'amp=AmplitudeRule(V14_FLOORS["pendulum"], dims=1)', 'amp=AmplitudeRule(V14_FLOORS["pendulum"])'),
    ("1-tick floor lowered", SC, '"pendulum": _floors(((1, .36),', '"pendulum": _floors(((1, .30),'),
    ("settle not re-measured", SC, '"pendulum": (11, 17)}', '"pendulum": (10, 14)}'),
    ("grid guard removed", SC, "            if self.amp.dims == 1 and self.threshold_grid:", "            if False:"),
    ("calibration directions planar", LNF, "    if model.action_dims == 1:\n        return", "    if False:\n        return"),
    ("directions one sign", LNF, "np.where(np.cos(th) >= 0., 1., -1.)", "np.ones_like(th)"),
]


def judge(code: int, junit_xml: str) -> bool:
    """Caught <=> pytest exit 1 and the JUnit report holds at least one test whose call phase failed (<failure> element).
    Setup / teardown / collection errors are <error> elements and never count, whatever their message says (Codex
    V14-pend-torque fix1 P2: a setup error whose text contains " failed" was counted as caught)."""
    if code != 1:
        return False
    import xml.etree.ElementTree as ET
    root = ET.fromstring(junit_xml)
    return any(tc.find("failure") is not None for tc in root.iter("testcase"))


def _pytest(py, extra):
    """-> (exit code, output, JUnit XML text). Exit 1 = tests ran and at least one failed; 0 = all passed; anything else
    (2 interrupted or collection error, 3 internal error, 4 usage error, 5 no tests) means the tests did not run."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        xml = Path(d)/"report.xml"
        r = subprocess.run([py, "-m", "pytest", "-q", "-x", "--noconftest", "-p", "no:cacheprovider", f"--junitxml={xml}",
                            *extra, "tests/test_v14_pend_torque.py", "tests/test_v14_core.py"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=900)
        report = xml.read_text(encoding="utf-8") if xml.exists() else "<testsuites/>"
    return r.returncode, r.stdout+r.stderr, report


def main(py=sys.executable, *extra):
    code, out, _ = _pytest(py, extra)                          # the unmutated tree must pass first
    if code != 0:
        print(out[-3000:]); raise SystemExit(f"baseline run did not pass (exit {code}): no mutation is judged")
    caught = 0
    for name, rel, old, new in MUTATIONS:
        path = ROOT/rel
        src = path.read_text(encoding="utf-8")
        assert src.count(old) == 1, f"{name}: pattern not unique in {rel}"
        path.write_text(src.replace(old, new), encoding="utf-8")
        try:
            code, out, report = _pytest(py, extra)
        finally:
            path.write_text(src, encoding="utf-8")
        ok = judge(code, report)                               # a real test failure, not a setup / collection error
        caught += ok
        print(f"{'caught' if ok else 'MISSED'}: {name} (exit {code})", flush=True)
        if code not in (0, 1):
            print(out[-1500:], flush=True)
    print(f"{caught}/{len(MUTATIONS)} caught")
    return caught == len(MUTATIONS)


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:]) else 1)

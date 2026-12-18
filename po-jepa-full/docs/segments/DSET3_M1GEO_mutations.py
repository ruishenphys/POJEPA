"""Deliberate-breakage run for DSET3-M1GEO (v1.3b M1 geometry: rest lengths x1.5, braced pentagon, centre [112, 144]).
Each mutation applied alone; only the related tests of tests/test_f1_m1_contact.py (the -k selection below).
Usage: python DSET3_M1GEO_mutations.py <path to po-jepa-full>.
Result: first run 10 of 11 (G10 survived: the scaling test compares two models sharing the draw code); after adding
test_v13b_geometry_pinned, 11 of 11 (G10 fails the pinned layouts). Review fix1 (Codex P2-2): strict verdicts (a real
FAILED line, the unmutated selection passing first); re-run on the fix1 tree: 11 caught, 0 errors, of 11."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "po-jepa-full").resolve()
SRC = ROOT/"src/po_jepa/physlaw/mechanics.py"
SELECT = "v13b or free_undamped or heldout or five_ring or labels_feed or never_overlap"
MUT = [
 ("G01 rest-length range back to v1.3", "REST_LENGTH = (54., 90.)", "REST_LENGTH = (36., 60.)"),
 ("G02 pentagon jitter not enlarged", "JITTER = 4.5 ", "JITTER = 3. "),
 ("G03 centre range back to v1.3", "CENTER = (112., 144.)", "CENTER = (96., 160.)"),
 ("G04 length draw ignores REST_LENGTH", "L = g.uniform(*self.REST_LENGTH, 5)", "L = g.uniform(36., 60., 5)"),
 ("G05 jitter draw ignores JITTER", "jitter = g.uniform(-self.JITTER, self.JITTER, (5, 2))", "jitter = g.uniform(-3., 3., (5, 2))"),
 ("G06 centre draw ignores CENTER", "center = g.uniform(*self.CENTER, 2)", "center = g.uniform(96., 160., 2)"),
 ("G07 springs from the module table, not the class", "edges = self.TOPOLOGIES[topo]", "edges = TOPOLOGIES[topo]"),
 ("G08 one pentagon diagonal missing", "(2, 4), (3, 0), (4, 1)),", "(2, 4), (3, 0)),"),
 ("G09 pentagon back to the bare five-ring", "(3, 4), (4, 0), (0, 2), (1, 3), (2, 4), (3, 0), (4, 1)),", "(3, 4), (4, 0)),"),
 ("G10 draw order changed (rotation before jitter)",
  "        jitter = g.uniform(-self.JITTER, self.JITTER, (5, 2))\n        theta = g.uniform(0., 2*math.pi)\n",
  "        theta = g.uniform(0., 2*math.pi)\n        jitter = g.uniform(-self.JITTER, self.JITTER, (5, 2))\n"),
 ("G11 rest lengths scaled 1.5 but the centre range left wide (starts may touch a wall)", "CENTER = (112., 144.)", "CENTER = (90., 166.)"),
]
orig_bytes = SRC.read_bytes()          # restored byte for byte (Codex DSET3-M1GEO-fix1 P2: no locale decode, no newline change)
orig = orig_bytes.decode("utf-8")


def run_tests():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_f1_m1_contact.py",
                           "-k", SELECT], cwd=ROOT, capture_output=True, text=True,
                          env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin:/usr/local/bin"})


def verdict(r):
    """True: a real test failure (pytest exit 1 with a FAILED line and no collection error); False: the selection passed
    (exit 0, at least one test); None: anything else (missing pytest, collection or usage error, no test selected) -- never
    counted as caught (Codex DSET3-M1GEO P2-2)."""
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
try:
    for name, old, new in MUT:
        assert orig.count(old) == 1, name
        SRC.write_bytes(orig.replace(old, new).encode("utf-8"))
        caught, detail = verdict(run_tests())
        results.append({"mutation": name, "caught": caught, "detail": detail})
        print(results[-1], flush=True)
finally:
    SRC.write_bytes(orig_bytes)
print(json.dumps({"caught": sum(x["caught"] is True for x in results), "errors": sum(x["caught"] is None for x in results),
                  "of": len(results)}))

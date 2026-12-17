"""Deliberate-breakage run for DSET3-M1GEO (v1.3b M1 geometry: rest lengths x1.5, braced pentagon, centre [112, 144]).
Each mutation applied alone; only the related tests of tests/test_f1_m1_contact.py (the -k selection below).
Usage: python DSET3_M1GEO_mutations.py <path to po-jepa-full>.
Result: first run 10 of 11 (G10 survived: the scaling test compares two models sharing the draw code); after adding
test_v13b_geometry_pinned, 11 of 11 (G10 fails the pinned layouts)."""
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
orig = SRC.read_text()
results = []
try:
    for name, old, new in MUT:
        assert orig.count(old) == 1, name
        SRC.write_text(orig.replace(old, new))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_f1_m1_contact.py",
                            "-k", SELECT], cwd=ROOT, capture_output=True, text=True,
                           env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin:/usr/local/bin"})
        failed = [l for l in r.stdout.splitlines() if l.startswith("FAILED")]
        results.append({"mutation": name, "caught": r.returncode != 0,
                        "first_failure": failed[0] if failed else r.stdout.strip().splitlines()[-1]})
        print(results[-1], flush=True)
finally:
    SRC.write_text(orig)
print(json.dumps({"caught": sum(x["caught"] for x in results), "of": len(results)}))

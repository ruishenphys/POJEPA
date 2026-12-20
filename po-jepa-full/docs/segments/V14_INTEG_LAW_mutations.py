"""Deliberate-breakage run for V14-integ-law-spec4 (the spec=4 dataset path of the law-audit systems: v1.4 schedule, post-generation
acceptance, retry streams, records). Each mutation applied alone; only tests/test_v14_integ_law_spec4.py.
Usage: python V14_INTEG_LAW_mutations.py <path to po-jepa-full>. Verdicts and byte-safe restore as V14_M1_mutations.py."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "po-jepa-full").resolve()
V = "src/po_jepa/physlaw/v14_dataset.py"
SYS = "src/po_jepa/systems.py"
SIM = "src/po_jepa/simulation.py"
TI = "src/po_jepa/physlaw/time_index.py"
MUT = [
 ("I01 retry attempt does not keep the protocol class of attempt 0", V,
  '    return schedule.generate(name, g, HORIZON, cls, version="v14")\n', '    return schedule.generate(name, g, HORIZON, version="v14")\n'),
 ("I02 retry stream shifted by one attempt", V, "learnability.rng_retry(attempt, *core.entropy(",
  "learnability.rng_retry(attempt+1, *core.entropy("),
 ("I03 setup not drawn under the attempt's streams", V, "    with _attempt(attempt):\n", "    with _attempt(0):\n"),
 ("I04 A0 rest start dropped", V, '        geo["v0"] = np.zeros_like(geo["v0"])\n', '        geo["v0"] = geo["v0"]\n'),
 ("I05 class-D drive judged per segment, not as one action", V, '    if sch.cls == "D":\n', '    if False:\n'),
 ("I06 acceptance line sigma instead of k sigma", V, "        ok = peak >= rule.k*rule.sigma\n", "        ok = peak >= rule.sigma\n"),
 ("I07 counterfactual zeroes one tick too few", V, "        uz = u.copy(); uz[a:b] = 0.\n", "        uz = u.copy(); uz[a:b-1] = 0.\n"),
 ("I08 cut segments reject the trajectory", V, "        if not full:\n", "        if False:\n"),
 ("I09 window ends at the push end (no after ticks)", V, "        w = min(b+rule.after, HORIZON)\n", "        w = min(b, HORIZON)\n"),
 ("I10 record carries the wrong spec", V, '"version": "v14", "spec": core.V14_SPEC,', '"version": "v14", "spec": 3,'),
 ("I11 gamma bin edge (0.05 falls in the upper bin)", V, "(1 if gamma <= edges[1] else 2)", "(1 if gamma < edges[1] else 2)"),
 ("I12 dataset controls use the unaccepted attempt-0 schedule", SYS,
  "LongControls(trajectory_id, *schedule.arrays(acc.schedule), schedule=v14_dataset.record(acc))",
  "LongControls(trajectory_id, *schedule.arrays(v14_dataset.plan(spec.system, trajectory_id)), schedule=v14_dataset.record(acc))"),
 ("I13 law stream index from the datasets.SYSTEMS position", SIM, "return [1703,1000+law.SYSTEM_INDEX[system],trajectory_id,stream_id]",
  "return [1703,1000+datasets.SYSTEMS.index(system),trajectory_id,stream_id]"),
 ("I14 spec 4 protocol ignored for M1 / M3", TI, "    if spec == V14_PROTOCOL[\"spec\"]:\n", "    if False:\n"),
]


def run_tests():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_v14_integ_law_spec4.py"],
                          cwd=ROOT, capture_output=True, text=True, env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin:/usr/local/bin"})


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

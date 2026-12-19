"""Deliberate-breakage run for V14-integ-dyn-spec4 (the schedule=v14 dataset path of the double well, the pendulum torque and the
bouncing balls: PRAND_V14 tables, retry streams, post-generation acceptance, dataset wiring, records). Each mutation applied
alone; only tests/test_v14_integ_dyn_spec4.py. Usage: python V14_INTEG_DYN_mutations.py <path to po-jepa-full> [python].
Verdicts and byte-safe restore as V14_INTEG_LAW_mutations.py."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "po-jepa-full").resolve()
PY = sys.argv[2] if len(sys.argv) > 2 else sys.executable
V = "src/po_jepa/v14_scenes.py"
VAR = "src/po_jepa/variants.py"
SYS = "src/po_jepa/systems.py"
SO = "src/po_jepa/second_order.py"
MUT = [
 ("D01 retry does not keep the protocol class of attempt 0", V,
  "    return schedule.generate(system, g, HORIZON, cls, version=SCHEDULE)\n",
  "    return schedule.generate(system, g, HORIZON, version=SCHEDULE)\n"),
 ("D02 action retry stream shifted by one attempt", V, "    g = learnability.rng_retry(attempt, *_entropy(system, trajectory_id, 1))\n",
  "    g = learnability.rng_retry(attempt+1, *_entropy(system, trajectory_id, 1))\n"),
 ("D03 coefficient stream not retried", VAR, "        learnability.retry_entropy(_prand_entropy(system, trajectory_id), attempt))))",
  "        learnability.retry_entropy(_prand_entropy(system, trajectory_id), 0))))"),
 ("D04 PRAND stratum of attempt 0 not kept", VAR, "        j = j if stratum is None else int(stratum)\n        ext = candidates[j]\n",
  "        ext = candidates[j]\n"),
 ("D05 initial-value stream not retried (second order)", SO, "    a = int(params.get(\"accept_attempt\", 0))\n    if a == 0:\n",
  "    a = int(params.get(\"accept_attempt\", 0))\n    if True:\n"),
 ("D06 double-well entropy as a non-default scene", V, "    if system == datasets.DEFAULT_SYSTEM:\n        return [1703, int(trajectory_id), int(stream)]\n",
  ""),
 ("D07 acceptance line sigma instead of k sigma", V, "        ok = peak >= rule.k*rule.sigma\n", "        ok = peak >= rule.sigma\n"),
 ("D08 counterfactual zeroes one tick too few", V, "        uz = u.copy(); uz[a:b] = 0.\n", "        uz = u.copy(); uz[a:b-1] = 0.\n"),
 ("D09 window ends at the push end (no after ticks)", V, "        w = min(b+rule.after, H)\n", "        w = min(b, H)\n"),
 ("D10 cut segments reject the trajectory", V, "        if not full:\n            out[\"cut_fail\"] += 1\n            continue\n",
  "        if False:\n            out[\"cut_fail\"] += 1\n            continue\n"),
 ("D11 dataset path ignores the v1.4 implementation (planar-force pendulum)", SYS,
  "        return self._module().impl(self.name, v.schedule)\n", "        return self._module().SYSTEMS[self.name]\n"),
 ("D12 dataset controls use the unaccepted attempt-0 schedule", SYS,
  "        return LongControls(trajectory_id, *schedule.arrays(acc.schedule), schedule=v14_scenes.record(acc))",
  "        return LongControls(trajectory_id, *schedule.arrays(v14_scenes.plan(datasets.active().system, trajectory_id)), "
  "schedule=v14_scenes.record(acc))"),
 ("D13 bouncing-ball drag range not from V14_PHYSICS", VAR, "\"drag\": _R(b_lo, b_hi, b_hi, b_hi+(b_hi-b_lo)/3., False)",
  "\"drag\": _R(b_lo, .6, .6, .8, False)"),
 ("D14 wall label sign flipped", V, "u[t, j]*np.sign(x[j]) > .5*np.hypot(*u[t])", "u[t, j]*np.sign(x[j]) < -.5*np.hypot(*u[t])"),
 ("D15 trajectory params lose the accepted attempt", V, "        return {**self.coefficients, \"accept_attempt\": int(self.attempt)}",
  "        return {**self.coefficients, \"accept_attempt\": 0}"),
]


def run_tests():
    return subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_v14_integ_dyn_spec4.py"],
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


if __name__ == "__main__":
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

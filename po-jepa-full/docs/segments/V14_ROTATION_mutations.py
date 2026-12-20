"""Deliberate-breakage run for V14-rotation (fixed_axis_wheel, rolling_incline). Each mutation is applied alone to the source,
then only tests/test_v14_rotation.py runs. Usage: python V14_ROTATION_mutations.py <po-jepa-full>.
Verdict: caught only when pytest exits 1 with FAILED lines and no collection error; a passing run means the mutation survived;
anything else is reported as an error. The source is restored byte for byte after each mutation, also on SIGTERM / SIGINT."""
import json
import pathlib
import signal
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "po-jepa-full").resolve()
RS = "src/po_jepa/physlaw/rotation_scenes.py"
SC = "src/po_jepa/physlaw/schedule.py"
V = "src/po_jepa/physlaw/v14_dataset.py"
AD = "src/po_jepa/physlaw/adapter.py"
MUT = [
 ("R01 wheel: spin decays with e^{+gamma}", RS, "        om1 = om*math.exp(-gamma)+alpha*_phi1(gamma)", "        om1 = om*math.exp(gamma)+alpha*_phi1(gamma)"),
 ("R02 wheel: torque not divided by I", RS, "        alpha = torque/I\n", "        alpha = torque\n"),
 ("R03 wheel: bearing dissipation without I", RS, "            D1 = D+gamma*I*float(GL_W@(w*w))", "            D1 = D+gamma*float(GL_W@(w*w))"),
 ("R04 incline: rolling acceleration without (1 + beta)", RS, "                a = (Fn-tau/r)/(m*(1.+beta))", "                a = (Fn-tau/r)/m"),
 ("R05 incline: slip onset at twice mu_s", RS, "            if abs(f_req) <= mu_s*N:", "            if abs(f_req) <= 2*mu_s*N:"),
 ("R06 incline: slipping with mu_s instead of mu_k", RS, "            f = mu_k*N*math.copysign(1., f_req)", "            f = mu_s*N*math.copysign(1., f_req)"),
 ("R07 incline: half-elastic stop", RS, "                    y[1] = -y[1]\n", "                    y[1] = -.5*y[1]\n"),
 ("R08 incline: slip end with the wrong rolling sign", RS, "                y[3] = -y[1]/r if stop == REST else 0.", "                y[3] = y[1]/r if stop == REST else 0."),
 ("R09 incline: motor work not booked", RS, "            W1 = W+F*(s1-s)+tau*(phi1-phi)", "            W1 = W+F*(s1-s)"),
 ("R10 incline: marker drawn at -phi", RS, "        mk = c+rm*np.stack((np.cos(phi), np.sin(phi)), -1)", "        mk = c+rm*np.stack((np.cos(phi), -np.sin(phi)), -1)"),
 ("R11 incline: V3 has no effect", RS, "            elif viol[\"op\"] == \"V3\":\n                beta_roll = 0.", "            elif viol[\"op\"] == \"V3\":\n                beta_roll = beta"),
 ("R12 schedule: axis-aligned segments push both axes", SC, "        return (np.array([r, 0.]) if a < .5 else np.array([0., r])), 0",
  "        return np.array([r, r]), 0"),
 ("R13 acceptance judges body positions, not the visible points", V, "    if hasattr(m, \"visible_points\"):", "    if False:"),
 ("R14 adapter: spec=4 actions zeroed", AD, "            u = self._accepted(trajectory_id).schedule.u\n",
  "            u = self._accepted(trajectory_id).schedule.u*0.\n"),
 ("R15 incline: stop contact pulls the cylinder back (leave test off)", RS, "            if lam >= 0. or stay:", "            if True:"),
]

_current = {}


def _restore(*_):
    for p, b in _current.items():
        p.write_bytes(b)
    sys.exit(2)


signal.signal(signal.SIGTERM, _restore)
signal.signal(signal.SIGINT, _restore)


def run_tests():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_v14_rotation.py"],
                          cwd=ROOT, capture_output=True, text=True, env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin:/usr/local/bin"})


def verdict(r):
    out = r.stdout.splitlines()
    failed = [line for line in out if line.startswith("FAILED")]
    errors = any(line.startswith("ERROR") for line in out) or "error" in (out[-1] if out else "error")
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
    _current[path] = orig_bytes
    try:
        path.write_bytes(orig.replace(old, new).encode("utf-8"))
        caught, detail = verdict(run_tests())
    finally:
        path.write_bytes(orig_bytes)
        _current.pop(path, None)
    results.append({"mutation": name, "caught": caught, "detail": detail})
    print(results[-1], flush=True)
print(json.dumps({"caught": sum(x["caught"] is True for x in results), "errors": sum(x["caught"] is None for x in results),
                  "of": len(results)}))

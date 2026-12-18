"""Deliberate-breakage run for DSET3-F1 (each mutation applied alone; related test file only).
Usage: python mutations.py <path to po-jepa-full>. Result on 60c92b3: 14 of 15 caught; M08 (velocity projection skipped)
survives: after the acceleration-level constraint the raw RK4 dg/dt drift is ~3e-14 px/tick (4e-16 with the projection),
below every test tolerance, so the projection is a redundant safeguard at double precision.
fix1 (Codex review findings P1-1, P2-1, P2-2, P2-3): per the project's verification rule, review-fix rounds are not
mutation-tested again; instead each of the four new regression tests was run against the reviewed commit 60c92b3 and fails
there (4 of 4), and passes after the fix. The M06b search string was updated to the fixed _pressed (fix1) and the M01 string to the fix2 impulse code
(`qv = ...`, fix8 review P2); every search string matches the current source exactly once."""
import subprocess, sys, pathlib, json
ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "po-jepa-full").resolve()
SRC = ROOT/"src/po_jepa/physlaw/mechanics.py"
MUT = [
 ("M01 restitution ignored (every impact plastic)", "qv = vm+e*np.minimum(vm, 0.)", "qv = vm"),
 ("M02 contact threshold 0 (never plastic)", "V_CONTACT = .05 ", "V_CONTACT = 0. "),
 ("M03 impact loss not booked into D", "return self.pack(x, v_new, W, D+loss), out, loss", "return self.pack(x, v_new, W, D), out, loss"),
 ("M04 centripetal term dropped from the contact LCP", "q = np.einsum(\"cbd,bd->c\", J, a)+(vv-w*w)/d", "q = np.einsum(\"cbd,bd->c\", J, a)"),
 ("M05 normal force applied with the wrong sign", "return a+Minv[:, None]*np.einsum(\"cbd,c->bd\", J, lam), lam", "return a-Minv[:, None]*np.einsum(\"cbd,c->bd\", J, lam), lam"),
 ("M06b released pairs held (every contact-set pair treated as pressed)", "return tuple(p for p, l in zip(active, lam) if l > 0. and p not in apart)", "return tuple(active)"),
 ("M07 contact set ignores dg/dt", "abs(val) <= PEN_TOL and abs(rate[k]) <= ACTIVE_RATE))", "abs(val) <= PEN_TOL))"),
 ("M08 velocity projection skipped", "        v = v+dv\n        out = self.pack(x, v, W, D)", "        out = self.pack(x, v, W, D)"),
 ("M09 position projection wrong sign", "mu = np.linalg.lstsq(A, -g, rcond=None)[0]", "mu = np.linalg.lstsq(A, g, rcond=None)[0]"),
 ("M10 Gauss factor dropped from the contact bound", "contact=1.+2.*math.sqrt(float(m.sum())/float(m.min())))", "contact=1.)"),
 ("M11 contact flag gap 0.5 -> 0", "CONTACT_FLAG_GAP = .5 ", "CONTACT_FLAG_GAP = 0. "),
 ("M12 contact tick only from contact force", "if log is not None and (near or log[\"pressed\"] or log[\"impact\"]):", "if log is not None and log[\"pressed\"]:"),
 ("M13 initial overlap not repaired", "for scale in (1., .5, .25, .125, 0.):", "for scale in (1.,):"),
 ("M14b inelastic (e < 1) impact losses not logged", 'if any(kind == "contact_start" for _, _, kind, _ in hits) or self.RESTITUTION != 1.:', 'if any(kind == "contact_start" for _, _, kind, _ in hits):'),
 ("M15 contact windows do not break L8", "\"L8\": free and not walls and not contact", "\"L8\": free and not walls"),
]
orig = SRC.read_text()
results = []
try:
    for name, old, new in MUT:
        assert orig.count(old) == 1, name
        SRC.write_text(orig.replace(old, new))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_f1_m1_contact.py"],
                           cwd=ROOT, capture_output=True, text=True, env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin:/usr/local/bin"})
        killed = r.returncode != 0
        failed = [l for l in r.stdout.splitlines() if l.startswith("FAILED")]
        results.append({"mutation": name, "caught": killed, "first_failure": failed[0] if failed else r.stdout.strip().splitlines()[-1]})
        print(results[-1], flush=True)
finally:
    SRC.write_text(orig)
json.dump(results, open("mutation_results.json", "w"), indent=1)
print("caught", sum(r["caught"] for r in results), "of", len(results))

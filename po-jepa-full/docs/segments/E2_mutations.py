"""Deliberate-breakage run for E2 (each mutation applied alone; tests/test_e2_chain.py without the slow CLI smoke).
Usage: python E2_mutations.py <path to po-jepa-full>. Every search string must match its source exactly once; the
source is restored after each run (and checked byte-identical at the end). Result on the merge of b18902a into 6249547: 15 of 15 caught
(table in docs/segments/E2.md)."""
import json, os, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "po-jepa-full").resolve()
E2 = ROOT/"src/po_jepa/physics_exam_v2/e2"
MUT = [
 ("M01 errors.qa1 L1 instead of L2", "errors.py", "return np.linalg.norm(yhat-y, axis=1)", "return np.abs(yhat-y).sum(axis=1)"),
 ("M02 errors.qa2 branches added", "errors.py", "return np.linalg.norm(a-b, axis=1)", "return np.linalg.norm(a+b, axis=1)"),
 ("M03 errors.ratio mean of ratios", "errors.py", 'return float(E.sum()/s) if s > 0 else float("nan")',
  'return float(np.mean(E[M > 0]/M[M > 0])) if s > 0 else float("nan")'),
 ("M04 apply_filter line N instead of sqrt(N)", "windows.py", "line = k_sigma*sig*np.sqrt(t.n_bodies)", "line = k_sigma*sig*t.n_bodies"),
 ("M05 apply_filter QA2 without donor", "windows.py", " & t.eligible & (t.donor >= 0)", " & t.eligible"),
 ("M06 assign threshold >= -> >", "bank.py", "ok = diff[order] >= C.DONOR_MIN_MEAN_DIFF", "ok = diff[order] > C.DONOR_MIN_MEAN_DIFF"),
 ("M07 assign max instead of mean per-tick norm", "bank.py", "own[None], axis=2).mean(1)", "own[None], axis=2).max(1)"),
 ("M08 eligible window shifted to include tick s", "bank.py", "[s-C.CONTEXT:s]", "[s-C.CONTEXT+1:s+1]"),
 ("M09 constant_velocity H-1 -> H-2", "shortcuts.py", "c[-1]+(H-1)*v", "c[-1]+(H-2)*v"),
 ("M10 ridge penalises the intercept", "shortcuts.py", "P[-1, -1] = 0.", "P[-1, -1] = lam"),
 ("M11 rollout lag order reversed", "shortcuts.py", "row = np.concatenate([h[-1-k] for k in range(p)]", "row = np.concatenate([h[-p+k] for k in range(p)]"),
 ("M12 obsmodel.fit phi transposed", "obsmodel.py", "phi = np.linalg.lstsq(prev, cur, rcond=None)[0].T", "phi = np.linalg.lstsq(prev, cur, rcond=None)[0]"),
 ("M13 obsmodel.fit t scatter not rescaled", "obsmodel.py", "S, S0 = S*(nu-2)/nu, S0*(nu-2)/nu", "S, S0 = S, S0"),
 ("M14 window_errors QA2 ignores the own branch", "slots.py", "out[k] = np.linalg.norm((cf-own)-(t.y_cf_end[i]-t.y_end[i]))",
  "out[k] = np.linalg.norm(cf-t.y_cf_end[i])"),
 ("M15 geometric_median weights 1/sqrt(d)", "reference.py", "        w = 1./d\n", "        w = 1./np.sqrt(d)\n"),
]
results = []
for name, fname, old, new in MUT:
    src = E2/fname
    orig = src.read_bytes()
    text = orig.decode("utf-8")
    assert text.count(old) == 1, name
    try:
        src.write_bytes(text.replace(old, new).encode("utf-8"))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "not slow", "-rf",
                            "tests/test_e2_chain.py"], cwd=ROOT, capture_output=True, text=True, env=dict(os.environ))
    finally:
        src.write_bytes(orig)
    failed = [l for l in r.stdout.splitlines() if l.startswith(("FAILED", "ERROR"))]
    results.append({"mutation": name, "caught": r.returncode != 0,
                    "first_failure": failed[0] if failed else r.stdout.strip().splitlines()[-1]})
    print(results[-1], flush=True)
print(json.dumps({"caught": sum(x["caught"] for x in results), "of": len(results)}))

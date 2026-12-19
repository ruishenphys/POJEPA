"""Deliberate-breakage run for V14-integ-law review fix 1 (Codex V14-integ-law: 1 P1, 4 P2, 1 P3). Each mutation applied alone;
only the fix-1 tests of tests/test_v14_integ_law_spec4.py (-k). Usage: python V14_INTEG_LAW_fix1_mutations.py <po-jepa-full>.
Verdicts and byte-safe restore as V14_INTEG_LAW_mutations.py."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "po-jepa-full").resolve()
ENC = "tools/encode_v7.py"
COL = "src/po_jepa/physlaw/collisions.py"
V = "src/po_jepa/physlaw/v14_dataset.py"
K = "appearance or refusal or max_attempts or encode_cli"
MUT = [
 ("F01 P1 guard back: spec=4 train/validation refused", ENC, "            and not _law_v14(spec, variants)):\n", "            and True):\n"),
 ("F02 P2-1 M3 retry appearance from the plain stream", COL, "        if a:                                   # V14-integ-fix1", "        if False:                               # V14-integ-fix1"),
 ("F03 P2-2 M3 refusal not caught", COL, "            except RuntimeError as e:          # integrator refusal (trajectory, or \"counterfactual: ...\")",
  "            except KeyError as e:          # integrator refusal (trajectory, or \"counterfactual: ...\")"),
 ("F04 P2-2 counterfactual refusal not tagged", COL, '                raise RuntimeError("counterfactual: "+str(e)) from e', "                raise"),
 ("F05 P2-2 M3 error not carried into the record", V, '                                    **({"error": err[a]} if a in err else {})}', "}"),
 ("F06 P2-2 generic catches ValueError again", V, "        except RuntimeError as e:     # integrator refusal / divergence",
  "        except (RuntimeError, ValueError) as e:     # integrator refusal / divergence"),
 ("F07 P3 M3 max_attempts + 1 generations", COL, "        for a in range(rule.max_attempts):\n            self._attempt[trajectory_id] = a",
  "        for a in range(rule.max_attempts+1):\n            self._attempt[trajectory_id] = a"),
 ("F08 P2-3 resume guard compares physlaw only", ENC, "changed = sorted({f for f in generator_sources if old.get(f) != generator_sources[f]} | (set(old)-set(generator_sources)))",
  "changed = [f for f in LAW_V14_SOURCES if old.get(f) != generator_sources[f]]"),
 ("F09 P2-3 finalize ignores stale non-physlaw sources", ENC, "        stale = sorted(f for f in recorded if recorded[f] != cache.file_sha(ROOT/f)) + sorted(need-set(recorded))",
  "        stale = sorted(f for f in LAW_V14_SOURCES if recorded.get(f) != cache.file_sha(ROOT/f))"),
 ("F10 P2-4 attempt lower bound", ENC, "    if type(a) is not int or not 0 <= a < rule[\"max_attempts\"]:", "    if type(a) is not int or not a < rule[\"max_attempts\"]:"),
 ("F11 P2-4 version / spec not checked", ENC, '    if not isinstance(rec, dict) or rec.get("version") != "v14" or rec.get("spec") != law.V14_SPEC:',
  '    if not isinstance(rec, dict):'),
 ("F12 P2-4 rejected numbering not checked", ENC,
  '    if not isinstance(rej, list) or [x.get("attempt") if isinstance(x, dict) else None for x in rej] != list(range(a)):',
  '    if not isinstance(rej, list):'),
 ("F13 P2-4 controls coverage not checked", ENC, "            or any(e[i] != s[i+1] for i in range(n-1)) or any(e[i] <= s[i] for i in range(n))):",
  "            or any(e[i] <= s[i] for i in range(n))):"),
]


def run_tests():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_v14_integ_law_spec4.py",
                           "-k", K], cwd=ROOT, capture_output=True, text=True,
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

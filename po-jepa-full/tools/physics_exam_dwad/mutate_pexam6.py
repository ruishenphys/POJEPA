"""Deliberate-break check for PEXAM6 (prereg §2.2-§4, 14 mutations): each must make tests/test_pexam6_relative.py fail."""
import subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
PR = REPO / "src/po_jepa/physics_exam_relative.py"
M = [
    ("order = sorted(s for s, n in sizes.items() if n)", "order = sorted(sizes)"),
    ("streams = np.random.SeedSequence(seed).spawn(len(order))", "streams = np.random.SeedSequence(seed+1).spawn(len(order))"),
    ("e = (w@err)/c; f = (w@ref[\"floor\"])/c; s = (w@ref[\"static\"])/c", "e = (w@err)/c; f = (w@ref[\"floor\"])/c; s = (w@ref[\"static\"])/w.sum(1)"),
    ("return np.minimum(out, CAP)", "return out"),
    ("per_T = [np.mean([np.mean(qs, axis=0) for qs in ros.values()], axis=0) for ros in by_T.values()]",
     "per_T = [np.mean(qs, axis=0) for ros in by_T.values() for qs in ros.values()]"),
    ("rows.append(xb-xa)", "rows.append(xa-xb)"),
    ("if all(x > 0 for x in ps) and ahead[k]:", "if all(x >= 0 for x in ps) and ahead[k]:"),
    ("going = going and pvalues[k] <= alpha/(m-i)", "going = going and pvalues[k] <= alpha"),
    ("cells &= set(a[\"cells\"]) if a else set()", "cells |= set(a[\"cells\"]) if a else set()"),
    ("pa = {k: max(p(parts[\"sigma_L\"][k]), p(parts[\"sigma_0\"][k])) for k in dims_ok}", "pa = {k: p(parts[\"sigma_L\"][k]) for k in dims_ok}"),
    ("dragged = single[\"lambda_TF\"][k][\"verdict\"] == \"lose\" or \"A4\" in table.diverged", "dragged = single[\"lambda_TF\"][k][\"verdict\"] == \"lose\""),
    ("ok = bool(g and g.get(\"verdict\") == \"win\")", "ok = bool(g and g.get(\"verdict\") != \"lose\")"),
    ("win = all(r is not None and r[\"verdict\"] == \"win\" for r in core)", "win = any(r is not None and r[\"verdict\"] == \"win\" for r in core)"),
    ("return tuple(sorted(seeds)) == FORMAL_SEEDS", "return len(seeds) >= 2"),
]
def check():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(REPO/"tests/test_pexam6_relative.py")], cwd=REPO, capture_output=True)
if check().returncode != 0:
    sys.exit("baseline fails")
src = PR.read_text(); caught = 0
for i, (a, b) in enumerate(M):
    assert src.count(a) == 1, (i, a)
    PR.write_text(src.replace(a, b))
    try:
        hit = check().returncode == 1
    finally:
        PR.write_text(src)
    caught += hit; print(i, "caught" if hit else "MISSED", a[:70], flush=True)
print(f"{caught}/{len(M)} caught"); sys.exit(0 if caught == len(M) else 1)

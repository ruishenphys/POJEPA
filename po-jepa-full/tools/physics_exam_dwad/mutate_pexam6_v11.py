"""Deliberate-break check for PEXAM6, prereg v1.1 §8 (15 mutations): each must make tests/test_pexam6_v11.py fail."""
import subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
PR = REPO / "src/po_jepa/physics_exam_relative.py"
M = [
    ("out[k] = None if r is None or not math.isfinite(r) else bool(r < R_COL)", "out[k] = None if r is None or not math.isfinite(r) else bool(r <= R_COL)"),
    ("for pos, sd in zip(FORMAL_SEEDS, sorted(chosen)):", "for pos, sd in zip(FORMAL_SEEDS, sorted(chosen, reverse=True)):"),
    ("if arm not in CONTROLS or all(r is not None and r >= R_COL for r in rs):", "if all(r is not None and r >= R_COL for r in rs):"),
    ("                    if not has:\n                        why = f\"种子 {sd} 未塌缩但缺答卷\"\n                        break", "                    if not has:\n                        continue"),
    ("holds=bool((rows[:, 0] < 1).all() and p < ALPHA)", "holds=bool((rows[:, 0] <= 1).all() and p < ALPHA)"),
    ("qualifies=bool(line and acc[\"holds\"])", "qualifies=bool(line)"),
    ("    if len(ok) == len(scenes):\n        return dict(out, case=\"a\", named=list(scenes))", "    if ok:\n        return dict(out, case=\"a\", named=list(scenes))"),
    ("named=[s for s in ok if all(out[\"scene_tests\"][s][d][\"win\"] for d in CORE)]", "named=ok"),
    ("both = [s for s in su[\"named\"] if cs and s in cs.get(\"named\", [])]", "both = list(su[\"named\"])"),
    ("elif not all(cr[\"A2_qualifies\"].values()):", "elif False:"),
    ("num = ((w@err[:, sup]-w@floor[:, sup])/c).sum(axis=1)", "num = (w@err[:, sup]-w@floor[:, sup]).sum(axis=1)/c.sum(axis=1)*sup.sum()"),
    ("sup = ((cnt >= MIN_WINDOWS) & (rng >= MIN_RANGE)).all(axis=0)", "sup = ((cnt > MIN_WINDOWS) & (rng >= MIN_RANGE)).all(axis=0)"),
    ("lt = np.log2(np.asarray(Ts, np.float64)); lt = lt-lt.mean()", "lt = np.asarray(Ts, np.float64); lt = lt-lt.mean()"),
    ("ok = r[\"gate_passed\"] and (g5[\"state\"] == \"clean\" or (", "ok = r[\"gate_passed\"] and (g5[\"state\"] != \"blocked\" or ("),
    ("pairs = {\"A1-A3\": (\"A3\", None), \"A1-A6\": (\"A6\", a6_only)}", "pairs = {\"A1-A3\": (\"A3\", None), \"A1-A6\": (\"A6\", None)}"),
]
def check():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(REPO/"tests/test_pexam6_v11.py")], cwd=REPO, capture_output=True)
if check().returncode != 0:
    sys.exit("baseline fails")
src = PR.read_text(encoding="utf-8"); caught = 0
for i, (a, b) in enumerate(M):
    assert src.count(a) == 1, (i, a)
    PR.write_text(src.replace(a, b), encoding="utf-8")
    try:
        hit = check().returncode == 1
    finally:
        PR.write_text(src, encoding="utf-8")
    caught += hit; print(i, "caught" if hit else "MISSED", a[:70].replace("\n", " "), flush=True)
print(f"{caught}/{len(M)} caught"); sys.exit(0 if caught == len(M) else 1)

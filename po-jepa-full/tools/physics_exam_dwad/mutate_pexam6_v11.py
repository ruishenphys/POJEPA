"""Deliberate-break check for PEXAM6, prereg v1.1 §8 (16 mutations, incl. prereg §7 notes two and three and the Codex PEXAM6 fixes): each must make tests/test_pexam6_v11.py fail."""
import subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
PR = REPO / "src/po_jepa/physics_exam_relative.py"
M = [
    ("out[k] = None if r is None or not math.isfinite(r) else bool(r < R_COL)", "out[k] = None if r is None or not math.isfinite(r) else bool(r <= R_COL)"),
    ("                    if self.is_diverged(arm, s, sd):", "                    if run is None and self.is_diverged(arm, s, sd):"),
    ("if arm not in CONTROLS or all(r is not None and r >= R_COL for r in rs):", "if all(r is not None and r >= R_COL for r in rs):"),
    ("                    if not has:\n                        why = f\"种子 {sd} 未塌缩但缺答卷\"\n                        break", "                    if not has:\n                        continue"),
    ("holds=bool((rows[:, 0] < 1).all() and p < ALPHA)", "holds=bool((rows[:, 0] <= 1).all() and p < ALPHA)"),
    ("                    if int(it[\"n_cells\"]) != n_adm:", "                    if False:"),
    ("    if len(ok) == len(scenes):\n        return dict(out, case=\"a\", named=list(scenes))", "    if ok:\n        return dict(out, case=\"a\", named=list(scenes))"),
    ("\"pass\" if (ok is True and h[e]) else \"fail\")", "\"pass\" if h[e] else \"fail\")"),
    ("both = [s for s in su[\"named\"] if cs and s in cs.get(\"named\", [])]", "both = list(su[\"named\"])"),
    ("        if wr[\"first_row\"] and not won(main_o):", "        if False:"),
    ("num = ((w@err[:, sup]-w@floor[:, sup])/c).sum(axis=1)", "num = (w@err[:, sup]-w@floor[:, sup]).sum(axis=1)/c.sum(axis=1)*sup.sum()"),
    ("sup = ((cnt >= MIN_WINDOWS) & (rng >= MIN_RANGE)).all(axis=0)", "sup = ((cnt > MIN_WINDOWS) & (rng >= MIN_RANGE)).all(axis=0)"),
    ("lt = np.log2(np.asarray(Ts, np.float64)); lt = lt-lt.mean()", "lt = np.asarray(Ts, np.float64); lt = lt-lt.mean()"),
    ("                        why = f\"种子 {sd} 缺 r_col（没跑、没算或训练发散）\"\n                        break", "                        continue"),
    ("        sup = sup & stable", "        sup = sup"),
    ("fam = {e: (float(p) if p is not None and math.isfinite(p) else 1.) for e, (n, p, _, _, _) in items.items() if n > 0}",
     "fam = {e: (float(p) if p is not None and math.isfinite(p) else 1.) for e, (n, p, _, _, _) in items.items() if n > 0 and e[0] in CORE}"),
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

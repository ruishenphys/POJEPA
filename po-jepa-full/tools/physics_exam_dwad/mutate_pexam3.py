"""Deliberate-break check for PEXAM3 (12 mutations): each must make tests/test_pexam3_corrections.py or check_score3.py fail."""
import subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
PE = REPO / "src/po_jepa/physics_exam.py"; SC = REPO / "tools/physics_exam_dwad/pexam3_score.py"
M = [
    (PE, "default_rng(seed).standard_normal((count, k))", "default_rng(seed+1).standard_normal((count, k))"),
    (PE, "return g/np.linalg.norm(g, axis=1, keepdims=True)", "return g/np.abs(g).sum(1, keepdims=True)"),
    (PE, "1.+p*float(u[j, k])", "1.+p*abs(float(u[j, k]))"),
    (PE, "out += [direction_law(system, j, p, u) for j in range(len(u))]", "out += [direction_law(system, j, p, u) for j in range(len(u)-1)]"),
    (PE, "speed = 0. if law.kind == \"action_blind\" else second_order.Wave.SPEED*law.m(\"G\")", "speed = second_order.Wave.SPEED*law.m(\"G\")"),
    (PE, "        gamma = 0.\n", "        gamma = gamma*.5\n"),
    (PE, "second_order.param(\"wave\", params, x)*law.m(x) for x", "second_order.param(\"wave\", params, x) for x"),
    (SC, "return (m-f)/den if den > 0", "return (m-f)/s if den > 0"),
    (SC, "med[p] = (float(np.median(est[di])), np.median(B[:, di], 1))", "med[p] = (float(np.mean(est[di])), np.mean(B[:, di], 1))"),
    (SC, "E[n] = nrm(LR[:, 1, i]-LR[:, 0, i]-dy)", "E[n] = nrm(LR[:, 1, i]-dy)"),
    (SC, 'E["oracle_readstart"] = nrm(OR[:, 0]-y)', 'E["oracle_readstart"] = nrm(OR[:, 1]-y)'),
    (SC, 'power = float((m[ix["static"]]-m[ix["floor"]])/m[ix["static"]])', 'power = float((m[ix["static"]]-m[ix["floor"]])/m[ix["floor"]].clip(1e-9))'),
]
def checks():
    t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(REPO/"tests/test_pexam3_corrections.py")], cwd=REPO, capture_output=True)
    c = subprocess.run([sys.executable, str(REPO/"tools/physics_exam_dwad/check_score3.py")], capture_output=True)
    return t, c


t, c = checks()                       # baseline: the unmodified code must pass both checks (Codex PEXAM3 #4)
if t.returncode != 0 or c.returncode != 0:
    sys.exit(f"baseline fails: pytest {t.returncode}, check_score3 {c.returncode}")
caught = 0
for i, (f, a, b) in enumerate(M):
    src = f.read_text(); assert src.count(a) == 1, (i, a)
    f.write_text(src.replace(a, b))
    try:
        t, c = checks()
        # a mutation counts only when a check FAILS (pytest exit 1, check_score3 exit 1), not when it cannot start
        hit = t.returncode == 1 or c.returncode == 1
    finally:
        f.write_text(src)
    caught += hit; print(i, "caught" if hit else "MISSED", a[:60], flush=True)
print(f"{caught}/{len(M)} caught")
sys.exit(0 if caught == len(M) else 1)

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
    (PE, 'imp.SPEED = 0. if law.kind == "action_blind" else base.SPEED*law.m("G")', 'imp.SPEED = base.SPEED*law.m("G")'),
    (PE, '        out["damping"] = 0.\n', '        out["damping"] = out["damping"]*.5\n'),
    (PE, 'out[name] = second_order.param("wave", params, name)*law.m(name)', 'out[name] = second_order.param("wave", params, name)'),
    (SC, "return (m-f)/den if den > 0", "return (m-f)/s if den > 0"),
    (SC, "med[p] = (float(np.median(est[di])), np.median(B[:, di], 1))", "med[p] = (float(np.mean(est[di])), np.mean(B[:, di], 1))"),
    (SC, "E[n] = nrm(LR[:, 1, i]-LR[:, 0, i]-dy)", "E[n] = nrm(LR[:, 1, i]-dy)"),
    (SC, 'E["oracle_readstart"] = nrm(OR[:, 0]-y)', 'E["oracle_readstart"] = nrm(OR[:, 1]-y)'),
    (SC, 'power = float((m[ix["static"]]-m[ix["floor"]])/m[ix["static"]])', 'power = float((m[ix["static"]]-m[ix["floor"]])/m[ix["floor"]].clip(1e-9))'),
]
caught = 0
for i, (f, a, b) in enumerate(M):
    src = f.read_text(); assert src.count(a) == 1, (i, a)
    f.write_text(src.replace(a, b))
    try:
        t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(REPO/"tests/test_pexam3_corrections.py")], cwd=REPO, capture_output=True)
        c = subprocess.run([sys.executable, str(REPO/"tools/physics_exam_dwad/check_score3.py")], capture_output=True)
        hit = t.returncode != 0 or c.returncode != 0
    finally:
        f.write_text(src)
    caught += hit; print(i, "caught" if hit else "MISSED", a[:60], flush=True)
print(f"{caught}/{len(M)} caught")

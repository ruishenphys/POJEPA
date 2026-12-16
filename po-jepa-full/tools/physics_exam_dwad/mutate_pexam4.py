"""Deliberate-break check for PEXAM4 (spec §12, 18 mutations): each must make tests/test_pexam4_tiers.py or check_score4.py fail."""
import subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
PT = REPO / "src/po_jepa/physics_exam_tiers.py"; SC = REPO / "tools/physics_exam_dwad/pexam4_tiers.py"
M = [
    (PT, 'TIERS = (("light", .05), ("medium", .15), ("heavy", .30))', 'TIERS = (("light", .05), ("medium", .10), ("heavy", .30))'),
    (PT, "m = np.linalg.norm(true_y-np.asarray(start_y, np.float64)[:, None], axis=-1)", "m = np.linalg.norm(true_y, axis=-1)"),
    (PT, "return np.linalg.norm(dl-dt[:, None], axis=-1), np.linalg.norm(dt, axis=-1)", "return np.linalg.norm(dl[:, :1]-dt[:, None], axis=-1), np.linalg.norm(dt, axis=-1)"),
    (PT, "return d.sum(0)/den if den > 0", "return (d/m.reshape((-1,)+(1,)*(d.ndim-1))).mean(0) if den > 0"),
    (PT, "cross = (Dc[..., :-1] < r) & (Dc[..., 1:] >= r)", "cross = (Dc[..., :-1] <= r) & (Dc[..., 1:] > r)"),
    (PT, "i = np.argmax(cross, -1)", "i = cross.shape[-1]-1-np.argmax(cross[..., ::-1], -1)"),
    (PT, "out = Ea+(r-Da)/(Db-Da)*(Eb-Ea)", "out = Eb+0*(r-Da)/(Db-Da)"),
    (PT, "return np.where(n >= min_reach, med, np.nan), n", "return np.where(n >= 1, med, np.nan), n"),
    (PT, "point = bool(np.isfinite(th)); stable = bool(und <= MAX_UNDEFINED)", "point = bool(np.isfinite(th)); stable = True"),
    (PT, "tiers[k] = bool(rs and vs); agree += [bool(rs), bool(vs)]", "tiers[k] = bool(rs and vs); agree += [bool(rs and vs)]"),
    (PT, "if len(v) != SEEDS:", "if not v:"),
    (PT, "for k in DIMENSIONS:\n        b = np.asarray", "for k in delta_pooled_b:\n        b = np.asarray"),
    (PT, "or not math.isfinite(theta) or np.mean(~np.isfinite(tB)) > MAX_UNDEFINED):", "or not math.isfinite(theta)):"),
    (SC, "assert np.allclose(q[\"law_y\"][:, :, ti], d[\"truth\"], rtol=0, atol=1e-9)", "assert np.allclose(q[\"law_y\"][:, 0, ti], d[\"truth\"][:, 0], rtol=0, atol=1e-9)"),
    (PT, "res = bool(t[\"defined\"] and t[\"ci\"][0] > 0)", "res = bool(t[\"defined\"] and t[\"theta\"] > 0)"),
    (PT, "v9 = all(th[a] <= th[b] for a, b in zip(order, order[1:]))", "v9 = True"),
    (PT, "if pvals[k] <= alpha/(m-i):", "if pvals[k] <= alpha:"),
    (SC, "gate = bool(c[\"V1_power\"] and c[\"V2_pass\"] is True and v8[T])", "gate = bool(c[\"V1_power\"] and c[\"V2_pass\"] is True)"),
]
def checks():
    t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(REPO/"tests/test_pexam4_tiers.py")], cwd=REPO, capture_output=True)
    c = subprocess.run([sys.executable, str(REPO/"tools/physics_exam_dwad/check_score4.py")], capture_output=True)
    return t, c


t, c = checks()                       # baseline must pass
if t.returncode != 0 or c.returncode != 0:
    sys.exit(f"baseline fails: pytest {t.returncode}, check_score4 {c.returncode}")
caught = 0
for i, (f, a, b) in enumerate(M):
    src = f.read_text(); assert src.count(a) == 1, (i, a)
    f.write_text(src.replace(a, b))
    try:
        t, c = checks()
        hit = t.returncode == 1 or c.returncode == 1
    finally:
        f.write_text(src)
    caught += hit; print(i, "caught" if hit else "MISSED", a[:70], flush=True)
print(f"{caught}/{len(M)} caught")
sys.exit(0 if caught == len(M) else 1)

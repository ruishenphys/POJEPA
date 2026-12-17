"""Deliberate-break check for stage E1 (exam v2 scoring core; prereg v2.0 12.4-12.6, addendum r3a T2-T4).

15 mutations; each must make the related tests (tests/test_exam_v2_*.py) fail. Usage: python tools/physics_exam_v2/mutate_e1.py
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PKG = REPO/"src/po_jepa/physics_exam_v2"
TESTS = [str(REPO/f"tests/test_exam_v2_{n}.py") for n in ("stats", "judge", "certify")]
M = [
    ("stats.py", "f = n/(n-1.)", "f = 1."),                                                     # se small-sample factor
    ("stats.py", "p_lo[j] = (1 + int((t[~bad] <= t_obs[j]).sum()) + z)/(nb + 1)",
     "p_lo[j] = (1 + int((t[~bad] <= t_obs[j]).sum()))/(nb + 1)"),                                    # zero-denominator replicates
    ("stats.py", "        if boot.se_hat[j] <= tol[j]:\n            zero_se[j] = True",
     "        if boot.se_hat[j] < 0:\n            zero_se[j] = True"),                           # empirical zero se
    ("stats.py", "            t = np.where(small, np.where(np.abs(diff) <= tol[j], 0., np.sign(diff)*np.inf), diff/ses)\n        bad = np.isnan(t)",
     "            t = np.where(small, 0., diff/ses)\n        bad = np.isnan(t)"),                            # replicate zero se -> +-inf
    ("stats.py", "np.maximum(np.abs(np.nan_to_num(boot_g.d_hat, nan=0.)), np.maximum(level_x, level_y))",
     "np.abs(np.nan_to_num(boot_g.d_hat, nan=0.))"),                                           # paired tolerance scale
    ("stats.py", "ps*(m - np.arange(m))", "ps*m"),                                              # Holm -> Bonferroni
    ("stats.py", "return np.asarray(p) <= alpha", "return np.asarray(p) < alpha"),             # p <= alpha rejects
    ("judge.py", "seeds_ok = all(np.isfinite(v) and v <= r for v in x.seed_d.values())", "seeds_ok = True"),
    ("judge.py", "            r2_bad = r2 is None or r2 > r\n", "            r2_bad = r2 is None\n"),     # R2 pass condition
    ("judge.py", "    g = ey1.mean(0) - ex1.mean(0)", "    g = ex1.mean(0) - ey1.mean(0)"),       # contrast sign
    ("judge.py", "p_iut = max(sl.p_win_holm, s0.p_win_holm)", "p_iut = sl.p_win_holm"),        # intersection-union
    ("judge.py", "    if first in excluded or second in excluded:\n", "    if False:\n"),        # A4 excluded
    ("certify.py", "        if nm is None or not admissible[si]:\n            continue",
     "        if nm is None:\n            continue"),                                            # placeholders p = 1
    ("certify.py", "key = (-n_adm, -n015, tau)", "key = (-n_adm, n015, tau)"),                  # prefer 0.15
    ("certify.py", 'v["reject_pass_rate"] > CALIBRATION_MAX or v["reject_fail_rate"] > CALIBRATION_MAX',
     'v["reject_pass_rate"] >= CALIBRATION_MAX or v["reject_fail_rate"] >= CALIBRATION_MAX'),   # T3 threshold
]
EXTRA = [] if importlib.util.find_spec("torch") else ["--noconftest"]


def check():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *EXTRA, *TESTS],
                          cwd=REPO, capture_output=True)


if check().returncode != 0:
    sys.exit("baseline fails")
caught = 0
for i, (fn, a, b) in enumerate(M):
    path = PKG/fn
    src = path.read_text()
    assert src.count(a) == 1, (i, fn, a)
    path.write_text(src.replace(a, b))
    try:
        hit = check().returncode == 1
    finally:
        path.write_text(src)
    caught += hit
    print(i, fn, "caught" if hit else "MISSED", a.strip()[:70], flush=True)
print(f"{caught}/{len(M)} caught")
sys.exit(0 if caught == len(M) else 1)

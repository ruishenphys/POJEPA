"""Deliberate-break check for stage E3 (exam v2 on the five classical systems: registry, stratified bootstrap,
per-system families, certification per family, scoring from the window table, answer sheets, judging command).

15 mutations; each must make the related tests (tests/test_exam_v2_systems.py, tests/test_exam_v2_e3.py) fail.
Usage: python tools/physics_exam_v2/mutate_e3.py
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TESTS = [str(REPO/f"tests/test_exam_v2_{n}.py") for n in ("systems", "e3")]
P = "src/po_jepa/physics_exam_v2/"
M = [
    (P + "stats.py", "            rg = res[g] - res[g].mean(0)\n", "            rg = res[g]\n"),   # stratum centring
    (P + "stats.py", "ss = wnn - 2*d_star*wnd + d_star*d_star*wdd - s1*s1/g.size",
     "ss = wnn - 2*d_star*wnd + d_star*d_star*wdd"),                                         # replicate stratum mean
    (P + "registry.py", "j = i + 1 if i + 1 < len(mine) else i - 1", "j = i - 1 if i > 0 else i + 1"),  # merge direction
    (P + "registry.py", "np.random.SeedSequence([seed, u.stream])", "np.random.SeedSequence([seed, 1])"),  # stream k
    (P + "judge.py", "groups.setdefault(registry.unit(x.slot.scene).family, []).append(i)",
     "groups.setdefault(0, []).append(i)"),                                                  # Holm per system
    (P + "judge.py", "        if outside:\n            raise ValueError(f\"{sc}: trajectories of",
     "        if False:\n            raise ValueError(f\"{sc}: trajectories of"),            # C4 outside pooled cells
    (P + "judge.py", "boot = stats.boot_ratio(e, truth.M, counts[slot.scene], strata.get(slot.scene))",
     "boot = stats.boot_ratio(e, truth.M, counts[slot.scene])"),                             # stratified se in judge
    (P + "judge.py", "    holds = not missing and all(", "    holds = all("),                # subset needs all five
    (P + "scoring.py", "m = (_c(cols, \"horizon\") == slot.horizon) & _c(cols, \"earliest_ok\").astype(bool) & "
                       "np.isin(scene, u.scenes)",
     "m = (_c(cols, \"horizon\") == slot.horizon) & _c(cols, \"earliest_ok\").astype(bool)"),   # pooled scenes only
    (P + "scoring.py", "            m &= _c(cols, \"collision\").astype(bool)\n    elif",
     "            pass\n    elif"),                                                           # QA1coll collision flag
    (P + "scoring.py", "return _stack_norm((take(cf) - take(own)) - (ycf - y), nb)",
     "return _stack_norm((take(cf) - take(own)) + (ycf - y), nb)"),                          # QA2 response error
    (P + "answers.py", "jobs_own.append((zc, uc, u[s:s + h], s, g, [i], h))",
     "jobs_own.append((zc, uc, u[s + 1:s + h + 1], s, g, [i], h))"),                         # own future actions
    (P + "answers.py", "(_col(table, \"eligible\").astype(bool) & (_col(table, \"donor\") >= 0))",
     "_col(table, \"eligible\").astype(bool)"),                                              # u' needs a donor
    (P + "certify.py", "wmin, tmin = (COLL_MIN_WINDOWS, COLL_MIN_TRAJ) if slot.quantity == \"QA1coll\"",
     "wmin, tmin = (COLL_MIN_WINDOWS, COLL_MIN_TRAJ) if False"),                             # QA1coll coverage rule
    ("tools/physics_exam_v2/judge_exam.py", "        if bad:\n            raise SystemExit",
     "        if False:\n            raise SystemExit"),                                      # answers of another table
]
EXTRA = [] if importlib.util.find_spec("torch") else ["--noconftest"]


def check():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *EXTRA, *TESTS],
                          cwd=REPO, capture_output=True)


if __name__ == "__main__":
    if check().returncode != 0:
        sys.exit("baseline fails")
    caught = 0
    for i, (fn, a, b) in enumerate(M):
        path = REPO/fn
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

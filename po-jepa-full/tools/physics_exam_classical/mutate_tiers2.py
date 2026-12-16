"""Deliberate-break check for the classical spec §12 scoring (pexam2_tiers.py, 12 mutations): each must make check_tiers2.py fail.
The tier core (physics_exam_tiers.py) has its own 13 mutations in tools/physics_exam_dwad/mutate_pexam4.py."""
import subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
SC = HERE / "pexam2_tiers.py"
M = [
    ('gate = bool(c["V1_power"] and c["V2_pass"] is True and v8T is True)', 'gate = bool(c["V1_power"] and c["V2_pass"] is True)'),
    ('and v6["cells"][T]["cell_pass"].get(k, False))', ')'),
    ('same = y is not None and x["resolved"] == y["resolved"] and x["V3_pass"] == y["V3_pass"]', 'same = y is not None and x["resolved"] == y["resolved"]'),
    ('overall = bool(agree and frac >= .9 and tau_ok)', 'overall = bool(agree and frac >= .99 and tau_ok)'),
    ('adm = {ro: {T: {k: bool(qd and all(', 'adm = {ro: {T: {k: bool(qd and any('),
    ('"temporal": dict(readouts=["stepwise (fine Q-main theta and admission, T>=2)"], admitted=dim("main", [T for T in TIMES if T >= 2])),',
     '"temporal": dict(readouts=["stepwise (fine Q-main theta and admission, T>=2)"], admitted=dim("main", [T for T in TIMES if T >= 1])),'),
    ('"causal": dict(readouts=["cf"], admitted=dim("cf")),', '"causal": dict(readouts=["cf"], admitted=dim("main")),'),
    ('cons[q] = {"main": pt.consequences(ly[:, 0], truth[:, 0], sy, "main"), "cf": pt.consequences(ly, truth, None, "cf")}',
     'cons[q] = {"main": pt.consequences(ly[:, 0], truth[:, 0], sy, "main"), "cf": pt.consequences(ly[:, 0], truth[:, 0], sy, "main")}'),
    ('ly = q_["law_y" if q == "pos" else "vlaw_y"]; sy = q_["start_y" if q == "pos" else "vstart_y"]',
     'ly = q_["law_y"]; sy = q_["start_y" if q == "pos" else "vstart_y"]'),
    ('Db = np.stack([pt.relative_consequence(d[:, :, t], m[:, t], b) for b in boots])  # [R, L]',
     'Db = np.stack([pt.relative_consequence(d[:, :, t], m[:, t]) for b in boots[::-1]])  # [R, L]'),
    ('sc = [n for n in P.SHORTCUTS if n in c["estar"]]', 'sc = [n for n in P.SHORTCUTS[:3] if n in c["estar"]]'),
    ('grid = [[f"dir{j:02d}@{p*100:g}%" for p in doses] for j in range(pc.DIRECTIONS)]',
     'grid = [[f"dir{(j+p*100%2):02.0f}@{p*100:g}%" for p in doses] for j in range(pc.DIRECTIONS)]'),
]


def check():
    return subprocess.run([sys.executable, str(HERE / "check_tiers2.py")], capture_output=True, text=True)


if check().returncode != 0:
    sys.exit("baseline fails")
caught = 0
for i, (a, b) in enumerate(M):
    src = SC.read_text(); assert src.count(a) == 1, (i, a)
    SC.write_text(src.replace(a, b))
    try:
        r = check(); hit = r.returncode != 0
    finally:
        SC.write_text(src)
    caught += hit; print(i, "caught" if hit else "MISSED", a[:80], flush=True)
print(f"{caught}/{len(M)} caught")
sys.exit(0 if caught == len(M) else 1)

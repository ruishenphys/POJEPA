"""Deliberate-break check for the classical spec §12 scoring (pexam2_tiers.py and the V8 binding in pexam2_score.py, 16 mutations): each must make check_tiers2.py fail.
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
    ('adm = {ro: {T: {k: bool(all(q in qd', 'adm = {ro: {T: {k: bool(any(q in qd'),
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
    ('Db = np.stack([pt.relative_consequence(d[:, :, t], m[:, t], b) for b in boots])  # [R, L]',
     'Db = np.stack([pt.relative_consequence(d[:, :, t], m[:, t], b) for b in boots[::-1]])  # [R, L]'),
    ('assert "answers_sha256" in q_.files and str(q_["answers_sha256"]) == hashlib', 'assert "answers_sha256" in q_.files or str(q_["answers_sha256"]) == hashlib'),
    ('os.replace(out_f, out_f.with_suffix(".prev.json"))', 'pass'),
]
SC2 = HERE / "pexam2_score.py"
M2 = [('or json.loads(str(a["reader_sha256"])) != d["reader_sha256"]:', ':')]


def check():
    return subprocess.run([sys.executable, str(HERE / "check_tiers2.py")], capture_output=True, text=True)


if check().returncode != 0:
    sys.exit("baseline fails")
caught = 0
ALL = [(SC, a, b) for a, b in M]+[(SC2, a, b) for a, b in M2]
for i, (f, a, b) in enumerate(ALL):
    src = f.read_text(); assert src.count(a) == 1, (i, a)
    f.write_text(src.replace(a, b))
    try:
        r = check(); hit = r.returncode != 0
    finally:
        f.write_text(src)
    caught += hit; print(i, "caught" if hit else "MISSED", a[:80], flush=True)
print(f"{caught}/{len(ALL)} caught")
sys.exit(0 if caught == len(ALL) else 1)

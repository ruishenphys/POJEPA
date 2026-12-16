"""PEXAM7: export the model-independent window-level scene file (windows/scene.npz, read by pexam7_inputs.py) of double well /
advection-diffusion / wave from the validation outputs. Evaluation only; never touches a model.

Inputs (same flags as pexam3_score.py / pexam4_tiers.py, which this script imports):
- answers/<tag>_base_n<ntest>.npz, answers/<tag>_base_n<ntest>.dphys.npz (with first_diff: rerun `pexam3_validate.py dphys` if it
  predates PEXAM7), report/report4_<tag>.json (pexam4_tiers.py: main reader per grid, theta_k and admission per tier).
Output (--out): wins, times, doses, first_diff, "truth|y", and for fine_main, fine_cf, coarse_main: ".floor", ".static" [W, NT],
".dir" [J, P, W, NT] (direction-law window errors under the grid's main reader), ".d" [J, P, W, NT], ".m" [W, NT] (spec §12.1),
".adm" [NT, 3], ".theta" [NT, 3] and ".theta_ci" [NT, 3, 2] (light, medium, heavy; from report4), reps, answers_sha256,
"reader_sha256|<grid>|y". report4 must carry the sha256 of exactly these answers and dphys files.
Window errors are pexam3_score.Answers' (the code that validated the exam); coarse Q-cf is descriptive (spec §12.5) and not exported.
usage: python -I pexam7_export_dwad.py --scene dw|ad|wave [--work DIR] [--tag 300app] [--ntest 60] [--prand train|combo|extrap] --out FILE
"""
import hashlib, json, sys
from pathlib import Path

if "--out" not in sys.argv:
    sys.exit("pexam7_export_dwad.py: --out FILE is required")
_i = sys.argv.index("--out")
OUT = Path(sys.argv[_i+1]); del sys.argv[_i:_i+2]
NO_READER = "--no-reader-file" in sys.argv          # synthetic checks only: the answers were not made with a reader file
if NO_READER:
    sys.argv.remove("--no-reader-file")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import pexam4_tiers as P4  # noqa: E402  (imports pexam3_score, which parses the remaining command line)
from po_jepa import physics_exam_tiers as pt  # noqa: E402

P = P4.P
args = P.args
TIMES = P.TIMES
TIER_NAMES = [k for k, _ in pt.TIERS]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def theta_of(cell, k):
    v = cell.get("tiers", {}).get(k, {}).get("theta")
    return np.nan if v is None else float(v)


def main():
    tag = f"{args.tag}_base_n{args.ntest}"
    fa = P.ROOT / "answers" / f"{tag}.npz"
    d = np.load(fa); q = np.load(P.ROOT / "answers" / f"{tag}.dphys.npz")
    rep = json.loads((P.ROOT / "report" / f"report4_{args.tag}.json").read_text())
    assert rep["answers"] == tag, "report4 is not of these answers"
    fq = P.ROOT / "answers" / f"{tag}.dphys.npz"
    assert rep.get("answers_sha256") == sha(fa) and rep.get("dphys_sha256") == sha(fq), \
        "report4 was not computed from these answers / dphys files (rerun pexam4_tiers.py)"
    assert [str(x) for x in q["laws"]] == [str(x) for x in d["laws"]] and np.array_equal(q["wins"], d["wins"]), "dphys file is not of these answers"
    assert not bool(q["reduced"]), "Q-cf needs the full (u and u') dphys replay"
    assert "first_diff" in q.files, "dphys file has no first_diff: rerun pexam3_validate.py dphys (PEXAM7)"
    ti = [str(x) for x in d["laws"]].index("true")
    assert np.allclose(q["law_y"][:, :, ti], d["truth"], rtol=0, atol=1e-9), "dphys true law != answers truth (u or u')"
    law_y = q["law_y"]; truth = law_y[:, :, ti]
    cons = {"main": pt.consequences(law_y[:, 0], truth[:, 0], q["start_y"], "main"), "cf": pt.consequences(law_y, truth, None, "cf")}
    out = dict(wins=d["wins"], times=np.array(TIMES), first_diff=q["first_diff"], **{"truth|y": d["truth"]}, answers_sha256=sha(fa),
               reps=int(rep["reps"]))
    doses_seen = None
    for grid, readout in (("fine", "main"), ("fine", "cf"), ("coarse", "main")):
        key = f"{grid}_{readout}"
        mr = rep[key]["main_reader"]
        A = P.Answers(d, mr, readout)
        names, doses = P4.direction_grid(A)                                  # [J][P] answer names, doses ascending
        assert doses_seen in (None, list(doses)); doses_seen = list(doses)
        li = {n: i for i, n in enumerate(A.laws)}
        dd, mm = cons[readout]                                               # [W, L, NT], [W, NT]
        cells = rep[key]["cells"]
        out[f"{key}|y.floor"] = A.E["floor"]; out[f"{key}|y.static"] = A.E["static"]; out[f"{key}|y.m"] = mm
        out[f"{key}|y.dir"] = np.array([[A.E[n] for n in row] for row in names])
        out[f"{key}|y.d"] = np.array([[dd[:, li[n]] for n in row] for row in names])
        out[f"{key}|y.adm"] = np.array([[bool(cells[str(T)]["admitted"].get(k, False)) for k in TIER_NAMES] for T in TIMES])
        out[f"{key}|y.theta"] = np.array([[theta_of(cells[str(T)], k) for k in TIER_NAMES] for T in TIMES], np.float64)
        out[f"{key}|y.theta_ci"] = np.array([[(cells[str(T)].get("tiers", {}).get(k, {}).get("ci") or [np.nan, np.nan]) for k in TIER_NAMES]
                                              for T in TIMES], np.float64)
        probe = getattr(P, "LIB_ROOT", P.ROOT) / "probes" / f"linear_{grid}_{args.tag}{'nz' if mr.endswith('nz') else ''}.npz"
        assert probe.exists() or NO_READER, f"reader weights {probe} not found"
        out[f"reader_sha256|{grid}|y"] = sha(probe) if probe.exists() else "no-reader-file"
    out["doses"] = np.array(doses_seen)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print("saved", OUT, "windows", len(d["wins"]), "admitted (medium)", {k: [T for i, T in enumerate(TIMES) if out[f"{k}|y.adm"][i, 1]] for k in ("fine_main", "fine_cf", "coarse_main")})


if __name__ == "__main__":
    main()

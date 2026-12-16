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

Full set (prereg v1.2 §9.3): --full-ntest N --full-out FILE also exports windows/scene_full.npz from the validation chain's
true-law-only pass answers/<tag>_base_true_n<N>.npz and its .dphys.npz (same keys as the answers above, laws = ["true"]): wins, times,
first_diff, donors, "truth|y", ".floor" / ".static" / ".m" of the same readouts under the SAME main readers as the law subset
(report4's), answers_sha256 of the true-law file, "reader_sha256|<grid>|y", win_param_names / win_params when the answers carry them.
first_diff: the answers' cf_first_diff when present (a value >= the longest horizon means "never" and is written as -1), else the dphys
file's first_diff.
usage: python -I pexam7_export_dwad.py --scene dw|ad|wave [--work DIR] [--tag 300app] [--ntest 60] [--prand train|combo|extrap] --out FILE
       [--full-ntest N --full-out FILE]
"""
import hashlib, json, sys
from pathlib import Path

if "--out" not in sys.argv:
    sys.exit("pexam7_export_dwad.py: --out FILE is required")
_i = sys.argv.index("--out")
OUT = Path(sys.argv[_i+1]); del sys.argv[_i:_i+2]
FULL = {}
for _k in ("--full-ntest", "--full-out"):
    if _k in sys.argv:
        _i = sys.argv.index(_k); FULL[_k] = sys.argv[_i+1]; del sys.argv[_i:_i+2]
if len(FULL) == 1:
    sys.exit("pexam7_export_dwad.py: --full-ntest and --full-out go together")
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


def first_diff_of(d, q):
    """-> [W]: first tick at which u' != u, -1 = never within the longest horizon."""
    if "cf_first_diff" in d.files:
        fd = np.asarray(d["cf_first_diff"], np.int64)
        return np.where(fd >= max(TIMES), -1, fd)
    assert "first_diff" in q.files, "neither the answers (cf_first_diff) nor the dphys file (first_diff) hold the first differing tick"
    return np.asarray(q["first_diff"], np.int64)


def extras(d):
    out = {}
    if "donors" in d.files:
        out["donors"] = d["donors"]
    if "win_params" in d.files:
        out["win_param_names"] = d["win_param_names"]; out["win_params"] = d["win_params"]
    # prereg §7 note seven item 30 (c): what the answers registered about the code that produced them goes through unchanged;
    # tool_sha256 = the exporters' digests together with the producing tool's own
    if "evaluation_source_sha256" in d.files:
        out["evaluation_source_sha256"] = str(d["evaluation_source_sha256"])
    # every scene-file exporter (this one and the classical scenes') registers the same object, so that scenes exported by
    # different scripts of one code version carry one digest (the judgement requires it equal across the scenes of a table)
    here = Path(__file__).resolve().parent
    tool = {f"tools/physics_exam_dwad/{f.name}": sha(f) for f in sorted(here.glob("pexam7_export*.py"))}
    if "tool_sha256" in d.files:
        tool["answers"] = str(d["tool_sha256"])
    out["tool_sha256"] = json.dumps(tool, sort_keys=True)
    return out


def export_full(rep, readers):
    """the true-law-only pass over all test trajectories -> scene_full.npz (reference only)."""
    tag = f"{args.tag}_base_true_n{int(FULL['--full-ntest'])}"
    fa = P.ROOT / "answers" / f"{tag}.npz"; fq = P.ROOT / "answers" / f"{tag}.dphys.npz"
    d = np.load(fa); q = np.load(fq)
    assert [str(x) for x in d["laws"]] == ["true"] == [str(x) for x in q["laws"]], "the full-set pass must answer the true law only"
    assert np.array_equal(q["wins"], d["wins"]), "dphys file is not of the true-law answers"
    assert "reduced" not in q.files or not bool(q["reduced"]), "Q-cf needs the u and u' replay"
    assert np.allclose(q["law_y"][:, :, 0], d["truth"], rtol=0, atol=1e-9), "dphys true law != answers truth (u or u')"
    truth = q["law_y"][:, :, 0]
    m = {"main": pt.consequences(q["law_y"][:, 0], truth[:, 0], q["start_y"], "main")[1], "cf": pt.consequences(q["law_y"], truth, None, "cf")[1]}
    out = dict(wins=d["wins"], times=np.array(TIMES), first_diff=first_diff_of(d, q), **{"truth|y": d["truth"]}, answers_sha256=sha(fa), **extras(d))
    for grid, readout in (("fine", "main"), ("fine", "cf"), ("coarse", "main")):
        key = f"{grid}_{readout}"
        A = P.Answers(d, rep[key]["main_reader"], readout)                    # the law subset's main reader of this grid
        out[f"{key}|y.floor"] = A.E["floor"]; out[f"{key}|y.static"] = A.E["static"]; out[f"{key}|y.m"] = m[readout]
        if "reader_files_sha256" in d.files:
            assert json.loads(str(d["reader_files_sha256"]))[rep[key]["main_reader"]] == readers[grid], f"the true-law pass read {grid} with another reader file"
        out[f"reader_sha256|{grid}|y"] = readers[grid]
    dst = Path(FULL["--full-out"]); dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **out)
    print("saved", dst, "windows", len(d["wins"]), "trajectories", len(set(d["wins"][:, 0].tolist())))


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
    ti = [str(x) for x in d["laws"]].index("true")
    assert np.allclose(q["law_y"][:, :, ti], d["truth"], rtol=0, atol=1e-9), "dphys true law != answers truth (u or u')"
    law_y = q["law_y"]; truth = law_y[:, :, ti]
    cons = {"main": pt.consequences(law_y[:, 0], truth[:, 0], q["start_y"], "main"), "cf": pt.consequences(law_y, truth, None, "cf")}
    out = dict(wins=d["wins"], times=np.array(TIMES), first_diff=first_diff_of(d, q), **{"truth|y": d["truth"]}, answers_sha256=sha(fa),
               reps=int(rep["reps"]), **extras(d))
    readers = {}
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
        if "reader_files_sha256" in d.files:                                 # the 2.1 chain's answers record the reader files they were read with
            readers[grid] = json.loads(str(d["reader_files_sha256"]))[mr]
        else:
            probe = getattr(P, "LIB_ROOT", P.ROOT) / "probes" / f"linear_{grid}_{args.tag}{'nz' if mr.endswith('nz') else ''}.npz"
            assert probe.exists() or NO_READER, f"reader weights {probe} not found"
            readers[grid] = sha(probe) if probe.exists() else "no-reader-file"
        out[f"reader_sha256|{grid}|y"] = readers[grid]
    out["doses"] = np.array(doses_seen)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print("saved", OUT, "windows", len(d["wins"]), "admitted (medium)", {k: [T for i, T in enumerate(TIMES) if out[f"{k}|y.adm"][i, 1]] for k in ("fine_main", "fine_cf", "coarse_main")})
    if FULL:
        export_full(rep, readers)


if __name__ == "__main__":
    main()

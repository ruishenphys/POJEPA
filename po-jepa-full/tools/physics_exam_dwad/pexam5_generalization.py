"""PEXAM5 (spec §13): the generalization tiers' validation summary for double well / wave on prand data — evaluation only.

Inputs, per tier m in (train, combo, extrap) under <work>/<scene>-prand-<m>/<enc>/ (prand_paths.roots):
- report/report4_<tag>.json        (pexam4_tiers.py --prand m: §12 tiers and admission on the tier's own windows)
- answers/<tag>_base_n<ntest>.npz and .dphys.npz  (for the per-stratum consequences)
Output: <work>/<scene>-prand-summary/<enc>/report5_<tag>.json and a short text table on stdout:
- per (readout, T, tier k): admitted on ID / combo / extrap (spec §13.2: each tier is validated on its own windows with the
  frozen prand=train readers), theta_k, the directions that reach the tier, the power (V1 first clause), V8;
- per dimension (spec §12.5) and tier k: the admitted T of each data tier — the cells whose generalization verdict may be
  claimed (spec §13.4);
- per prand_meta stratum (spec §13.3, descriptive): windows, median D of the 16 directions at each dose, reach of each tier.
usage: python -I pexam5_generalization.py --scene dw|wave [--work DIR] [--tag 300app] [--ntest 60]
"""
import argparse, json, os, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True, choices=("dw", "wave")); ap.add_argument("--enc", default="dinov2s")
ap.add_argument("--work", default=os.environ.get("PEXAM_WORK", "/home/user/work3"))
ap.add_argument("--tag", default="300app"); ap.add_argument("--ntest", type=int, default=60)
args = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import prand_paths  # noqa: E402
from po_jepa import physics_exam_tiers as pt  # noqa: E402

TIMES = (1, 2, 4, 8); DOSES = (.05, .15, .30, .50)
KEYS = ("fine_main", "fine_cf", "coarse_main", "coarse_cf")


def load(m):
    root, _ = prand_paths.roots(args.work, args.scene, args.enc, m)
    f = root / "report" / f"report4_{args.tag}.json"
    if not f.exists():
        return None
    rep = json.loads(f.read_text())
    rep3 = json.loads((root / "report" / f"report3_{args.tag}.json").read_text())
    if rep.get("readers") != prand_paths.reader_fingerprint(rep3):      # Codex PEXAM5-fix1 #1: report4 must be of the current report3
        raise SystemExit(f"prand={m}: report4 does not rest on the current report3 (reader fingerprint differs); redo pexam4_tiers.py --prand {m}")
    tag = f"{args.tag}_base_n{args.ntest}"
    d = np.load(root / "answers" / f"{tag}.npz"); q = np.load(root / "answers" / f"{tag}.dphys.npz")
    assert rep["answers"] == tag and np.array_equal(q["wins"], d["wins"]), "report4 / dphys are not of these answers"
    assert str(d["prand"]) == m, f"answers file is prand={d['prand']!r}, expected {m}"
    return rep, d, q


def strata(d, q):
    laws = [str(x) for x in d["laws"]]
    law_y = q["law_y"]; tr = law_y[:, :, 0]
    cons = {"main": pt.consequences(law_y[:, 0], tr[:, 0], q["start_y"], "main"), "cf": pt.consequences(law_y, tr, None, "cf")}
    idx = {(j, p): laws.index(f"dir{j:02d}@{p*100:g}%") for j in range(16) for p in DOSES}
    out = {}
    for ro, (dd, mm) in cons.items():
        out[ro] = {}
        for t, T in enumerate(TIMES):
            res = pt.strata_consequence(dd[:, :, t], mm[:, t], [str(x) or "all" for x in d["win_stratum"]])
            cell = {}
            for s, r in res.items():
                grid = np.array([[r["D"][idx[j, p]] for p in DOSES] for j in range(16)])
                cell[s] = dict(windows=r["windows"], D_dir_median={f"{p:g}": float(np.median(grid[:, i])) for i, p in enumerate(DOSES)},
                               reach={k: int(np.isfinite(pt.interpolate_tier(grid, grid, rr)).sum()) for k, rr in pt.TIERS})
            out[ro][T] = cell
    return out


def main():
    data = {m: load(m) for m in prand_paths.MODES}
    have = [m for m, x in data.items() if x is not None]
    if "train" not in have:
        raise SystemExit("the prand=train (ID) tier is missing")
    readers = {m: data[m][0]["readers"] for m in have}
    try:                                                   # spec §13.2: one reader, one set of weights for the three tiers
        prand_paths.check_same_readers(readers)
    except ValueError as e:
        raise SystemExit(str(e))
    rep = dict(scene=args.scene, enc=args.enc, tag=args.tag, ntest=args.ntest, spec="§13", tiers_present=have, cells={}, dimensions={},
               strata={}, readers=readers,
               answers_weights_bound={m: all(readers[m][g]["answers_weights_bound"] for g in ("fine", "coarse")) for m in have})
    for key in KEYS:
        rep["cells"][key] = {}
        for T in TIMES:
            row = {}
            for m in have:
                c = data[m][0][key]["cells"][str(T)]
                row[m] = dict(power=c.get("gate_common", {}).get("power"), V8=c.get("gate_common", {}).get("V8_pass"),
                              admitted=c.get("admitted", {}),
                              theta={k: v.get("theta") for k, v in c.get("tiers", {}).items()},
                              reach={k: v.get("reach") for k, v in c.get("tiers", {}).items()})
            rep["cells"][key][T] = row
    for dim in ("accuracy", "causal", "temporal", "spatial"):
        rep["dimensions"][dim] = {m: data[m][0]["dimensions"][dim]["admitted"] for m in have}
    for m in have:
        rep["strata"][m] = strata(data[m][1], data[m][2])
    out = Path(args.work) / f"{args.scene}-prand-summary" / args.enc; out.mkdir(parents=True, exist_ok=True)
    (out / f"report5_{args.tag}.json").write_text(json.dumps(rep, indent=1, default=float))
    print("admitted T per dimension and tier (ID / combo / extrap):")
    for dim, v in rep["dimensions"].items():
        for k, _ in pt.TIERS:
            print(f"  {dim:9s} {k:6s}", " / ".join(f"{m}:{v[m].get(k)}" for m in have))
    print("saved", out / f"report5_{args.tag}.json")


if __name__ == "__main__":
    main()

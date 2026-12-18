"""PEXAM4: spec §12 (2026-12-16 second correction) on double well, advection-diffusion and wave — pass lines by physical
consequence (light / medium / heavy tiers) and the per-dimension admission table. Evaluation only; never touches a model.

Inputs (same flags as pexam3_score.py, which this script imports and reuses):
- answers/<tag>_base_n<ntest>.npz            (pexam3_validate.py answers [+ readsecond])
- answers/<tag>_base_n<ntest>.dphys.npz      (pexam3_validate.py dphys: simulator replay of every law, spec §12.6)
- report/report3_<tag>.json                  (pexam3_score.py: main reader per grid, V1 power, V2, V8, tau_d)
Output: report/report4_<tag>.json.

Per (grid, readout, T): D of every direction law at every dose (spec §12.1), theta_k for the three tiers by interpolating e*
against D per direction and taking the median (spec §12.2), V1 second clause / V3 / V9 per tier (spec §12.4), V6 per tier
(both readers share D; verdict keys V1 power, V2 and per-tier resolved and V3 — theta15 keys left out as theta15 is now
diagnostic), the theta15 diagnostic, D and tier of the qualitative and single-parameter laws (spec §12.3), and the
per-dimension admission table (spec §12.5: accuracy = fine Q-main, causal = fine Q-cf, spatial = coarse Q-main,
temporal = stepwise, which uses the fine Q-main admission, mechanism = not validated).
usage: python -I pexam4_tiers.py --scene dw|ad|wave [--work DIR] [--tag 300app] [--ntest 60]
"""
import json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np  # noqa: E402
import pexam3_score as P  # noqa: E402  (parses the same command line)
from po_jepa import physics_exam_tiers as pt  # noqa: E402

args = P.args
TIMES = P.TIMES


def direction_grid(A):
    """[J, P] answer names of the direction laws (doses ascending) that this answers file has."""
    doses = [p for p in P.DOSES if A.dir_names(p)]
    J = sorted({A.dir[n] for n in A.laws if A.dir[n] >= 0})
    grid = [[next(n for n in A.dir_names(p) if A.dir[n] == j) for p in doses] for j in J]
    return grid, doses


def tiers_for(A, cells, d, m, groups):
    """theta_k and per-tier admission of one reader on one readout; d [W, L, NT], m [W, NT] (law order of A.laws)."""
    grid, doses = direction_grid(A)
    li = {n: i for i, n in enumerate(A.laws)}
    gi = np.array([[li[n] for n in row] for row in grid])                  # [J, P] law index
    ai = np.array([[A.names.index(n) for n in row] for row in grid])       # [J, P] answer index
    bs = P.boots(groups, args.reps)
    out = {}
    for t, T in enumerate(TIMES):
        c = cells[T]
        Dall = pt.relative_consequence(d[:, :, t], m[:, t])               # [L]
        Db = np.stack([pt.relative_consequence(d[:, :, t], m[:, t], b) for b in bs])   # [R, L]
        r = dict(T=T, D_dir={f"{p:g}": Dall[gi[:, k]].tolist() for k, p in enumerate(doses)},
                 D_dir_median={f"{p:g}": float(np.median(Dall[gi[:, k]])) for k, p in enumerate(doses)},
                 D_named={n: float(Dall[li[n]]) for n in A.laws if A.dir[n] < 0 and n != "true"},
                 theta15_diag=c.get("theta"), motion_mean=float(m[:, t].mean()))
        r["D_named_tier"] = {n: next((k for k, rr in reversed(pt.TIERS) if v >= rr), "below_light") for n, v in r["D_named"].items()}
        if c.get("unscorable", True) and not c.get("V1_power", False):
            r.update(unscorable=True, tiers={}, admission={}); out[T] = r; continue
        est, B = c["_est"], c["_B"]
        tiers = pt.cell_tiers(est[ai], B[:, ai], Dall[gi], Db[:, gi])
        sc = [n for n in P.SHORTCUTS if n in A.names]
        adm = pt.tier_admission(tiers, {n: est[A.names.index(n)] for n in sc}, {n: B[:, A.names.index(n)] for n in sc})
        r.update(unscorable=False, doses=list(doses),
                 tiers={k: {kk: vv for kk, vv in v.items() if kk != "theta_b"} for k, v in tiers.items()}, admission=adm)
        r["_tiers"] = tiers
        out[T] = r
    return out


def v6_tiers(c1, t1, c2, t2, r6):
    """spec §12.4 V6: po_jepa.physics_exam_tiers.v6_tier_agreement on V1 power, V2 and per tier resolved + V3; tau_d as pexam3."""
    per = {T: ({k: c1[T][k] == c2[T][k] for k in ("V1_power", "V2_pass") if c1[T][k] is not None},
               t1[T]["admission"], t2[T]["admission"]) for T in TIMES}
    return pt.v6_tier_agreement(per, all(r6["cells"][T]["tau_pass"] is not False for T in TIMES))


def main():
    tag = f"{args.tag}_base_n{args.ntest}"
    d = np.load(P.ROOT / "answers" / f"{tag}.npz")
    q = np.load(P.ROOT / "answers" / f"{tag}.dphys.npz")
    assert [str(x) for x in q["laws"]] == [str(x) for x in d["laws"]] and np.array_equal(q["wins"], d["wins"]), "dphys file is not of these answers"
    ti = [str(x) for x in d["laws"]].index("true")
    assert not bool(q["reduced"]), "Q-cf needs the full (u and u') dphys replay"
    assert q["law_y"].shape[:2] == (len(d["wins"]), 2) and q["law_y"].shape[3:] == d["truth"].shape[2:], "dphys shape != answers"
    # both actions: a mismatched or stale u' replay would silently change Q-cf's D (Codex PEXAM4 #6)
    assert np.allclose(q["law_y"][:, :, ti], d["truth"], rtol=0, atol=1e-9), "dphys true law != answers truth (u or u')"
    rep3 = json.loads((P.ROOT / "report" / f"report3_{args.tag}.json").read_text())
    assert rep3["answers"] == tag, "report3 is not of these answers"
    law_y = q["law_y"]; truth = law_y[:, :, ti]; start_y = q["start_y"]
    cons = {"main": pt.consequences(law_y[:, 0], truth[:, 0], start_y, "main"), "cf": pt.consequences(law_y, truth, None, "cf")}
    sha = lambda f: __import__("hashlib").sha256(f.read_bytes()).hexdigest()          # noqa: E731
    rep = dict(scene=args.scene, enc=args.enc, answers=tag, spec="§12", reps=args.reps,
               answers_sha256=sha(P.ROOT / "answers" / f"{tag}.npz"), dphys_sha256=sha(P.ROOT / "answers" / f"{tag}.dphys.npz"), tiers=dict(pt.TIERS), main_tier=pt.MAIN_TIER,
               min_reach=pt.MIN_REACH, max_undefined=pt.MAX_UNDEFINED)
    # Codex PEXAM5-fix1 #1: which reader (name, weights) this report rests on travels with it; a held-out tier's report3 that
    # predates a changed ID choice is refused here instead of flowing into the generalization summary
    rep["readers"] = P.prand_paths.reader_fingerprint(rep3)
    if args.prand in ("combo", "extrap"):
        id3 = json.loads((P.LIB_ROOT / "report" / f"report3_{args.tag}.json").read_text())
        try:
            P.prand_paths.check_same_readers({"train": P.prand_paths.reader_fingerprint(id3), args.prand: rep["readers"]})
        except ValueError as e:
            raise SystemExit(str(e))
    for grid in ("fine", "coarse"):
        mr = rep3["V8"][grid]["main_reader"]
        v8 = {T: bool(rep3["V8"][grid]["pass_by_T"].get(str(T), False)) for T in TIMES}
        for readout in ("main", "cf"):
            A1 = P.Answers(d, mr, readout); A2 = P.Answers(d, f"{P.SECOND}_{grid}", readout)
            c1 = P.analyse(A1); c2 = P.analyse(A2)
            r6 = P.v6(A1, c1, A2, c2)
            dd, mm = cons[readout]
            t1 = tiers_for(A1, c1, dd, mm, A1.groups); t2 = tiers_for(A2, c2, dd, mm, A2.groups)
            v6 = v6_tiers(c1, t1, c2, t2, r6)
            cells = {}
            for T in TIMES:
                c = c1[T]; r = {k: v for k, v in t1[T].items() if not k.startswith("_")}
                gate = bool(c["V1_power"] and c["V2_pass"] is True and v8[T])
                r["gate_common"] = dict(V1_power=c["V1_power"], V2_pass=c["V2_pass"], V8_pass=v8[T], power=c["power"])
                r["admitted"] = {k: bool(gate and a["admitted_tier"] and v6["cells"][T]["cell_pass"].get(k, False))
                                 for k, a in t1[T]["admission"].items()}
                cells[T] = r
            rep[f"{grid}_{readout}"] = dict(main_reader=mr, cells=cells, V6=v6,
                                            second_tiers={T: {k: v for k, v in t2[T].items() if not k.startswith("_")} for T in TIMES})
            print(f"{grid}_{readout}", {T: {k: (round(x["theta"], 3) if math.isfinite(x["theta"]) else None, cells[T]["admitted"].get(k))
                                            for k, x in cells[T].get("tiers", {}).items()} for T in TIMES}, flush=True)
    # spec §12.5 dimension admission table (validation: which cells may carry a model's verdict, per tier)
    def adm(key, Ts=TIMES):
        return {k: [T for T in Ts if rep[key]["cells"][T]["admitted"].get(k, False)] for k, _ in pt.TIERS}
    rep["dimensions"] = {
        "accuracy": dict(readouts=["fine_main"], admitted=adm("fine_main")),
        "causal": dict(readouts=["fine_cf"], admitted=adm("fine_cf")),
        "temporal": dict(readouts=["stepwise (fine_main theta and admission, T>=2)"], admitted=adm("fine_main", [T for T in TIMES if T >= 2])),
        "spatial": dict(readouts=["coarse_main"], admitted=adm("coarse_main")),
        "mechanism": dict(readouts=[], admitted=None, note="Q-free not validated yet (spec §12.5)"),
        "descriptive_only": ["coarse_cf"]}
    out = P.ROOT / "report"; out.mkdir(exist_ok=True)
    (out / f"report4_{args.tag}.json").write_text(json.dumps(rep, indent=1, default=float))
    print("saved", out / f"report4_{args.tag}.json")


if __name__ == "__main__":
    main()

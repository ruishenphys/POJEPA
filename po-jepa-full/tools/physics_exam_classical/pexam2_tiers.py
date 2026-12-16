"""Spec §12 (2026-12-16 second correction) on the classical-mechanics scenes: pass lines by physical consequence (light / medium /
heavy tiers, medium = main pass line, theta15 kept as a diagnostic) and the per-dimension admission table. Evaluation only.

Inputs (same flags as pexam2_score.py, which this script imports and reuses):
- answers/<reader>_from_<main><_reduced>_n<ntest>.npz   (pexam2_validate.py answers; main, second and coarse readers)
- answers/<main>_from_<main><_reduced>_n<ntest>.dphys.npz (pexam2_validate.py dphys: simulator replay of every law, spec §12.1)
- report/v8_<reader>.json                                  (pexam2_validate.py v8, version 4; checked as in pexam2_score)
Output: report/report_s12_<main><_reduced>.json.

Per (readout, quantity, T) — readouts fine Q-main, Q-cf and coarse 8x8 Q-main (§11.8); quantities position and, on the
second-order scenes, secant velocity (E7), each with its own consequence D in its own target space:
- D of every direction law at every dose (spec §12.1, physics_exam_tiers.relative_consequence; resampled with the same
  trajectory-cluster bootstrap as e*), theta_k by interpolating e* against D per direction (spec §12.2, cell_tiers);
- per tier V1 second clause, V3 (static, mean, linear extrapolation, action-blind), V9 (spec §12.4, tier_admission);
- V6 per tier: verdict agreement of the second reader over V1 power, V2 and per-tier resolved + V3 (theta15 keys dropped),
  Kendall tau_d on distinguishable pairs unchanged (>= 0.8 where judged);
- a cell is admitted at tier k iff V1 power, V2 tested and passed, V8 passed (this reader, this quantity, this T), the tier
  is admitted (defined, resolved, V3, V9) and V6 holds for that tier. A readout is admitted at (T, k) iff every quantity is
  (second-order scenes: position and velocity, strict reading as in pexam2_score).
Dimension table (spec §12.5): accuracy = fine Q-main, causal = Q-cf, spatial = coarse Q-main, temporal = step-wise (fine
Q-main admission at T >= 2), mechanism = not validated.
usage: python pexam2_tiers.py --scene S --enc vjepa21 --main linear400 --knn knn400 --coarse coarse8_linear400 --ntest 30 --reduced
"""
import hashlib, json, math, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pexam2_score as P  # noqa: E402  (parses the same command line; puts the repo's src on sys.path)
import numpy as np  # noqa: E402
from po_jepa import physics_exam as pe, physics_exam_classical as pc, physics_exam_tiers as pt  # noqa: E402

args = P.args
TIMES = P.TIMES
NAME = P.NAME


def direction_grid(names):
    """[J, P] names of the direction laws (doses ascending) present in this answers file, and the doses."""
    doses = P.dir_doses(names)
    grid = [[f"dir{j:02d}@{p*100:g}%" for p in doses] for j in range(pc.DIRECTIONS)]
    assert all(n in names for row in grid for n in row), "answers miss some direction laws"
    return grid, doses


def tiers_for(names, cells, d, m, lidx, boots):
    """theta_k and per-tier admission of one reader on one readout and quantity.
    d [W, L, NT], m [W, NT]: consequences in the dphys law order; lidx {law name: index}; boots: the window index lists that
    P.analyse resampled with (cells[T]["boot"][r] is the e* dict of boots[r])."""
    grid, doses = direction_grid(names)
    gi = np.array([[lidx[n] for n in row] for row in grid])
    named = [n for n in names if not n.startswith("dir") and n != "true"]
    out = {}
    for t, T in enumerate(TIMES):
        c = cells[T]
        Dall = pt.relative_consequence(d[:, :, t], m[:, t])                              # [L]
        r = dict(T=T, doses=list(doses), D_dir={f"{p:g}": Dall[gi[:, k]].tolist() for k, p in enumerate(doses)},
                 D_dir_median={f"{p:g}": float(np.median(Dall[gi[:, k]])) for k, p in enumerate(doses)},
                 D_named={n: float(Dall[lidx[n]]) for n in named}, theta15_diag=c.get("theta"), motion_mean=float(m[:, t].mean()))
        r["D_named_tier"] = {n: next((k for k, rr in reversed(pt.TIERS) if v >= rr), "below_light") for n, v in r["D_named"].items()}
        if c.get("unscorable", True):
            r.update(unscorable=True, tiers={}, admission={}); out[T] = r; continue
        assert len(c["boot"]) == len(boots)
        Db = np.stack([pt.relative_consequence(d[:, :, t], m[:, t], b) for b in boots])  # [R, L]
        est = np.array([[c["estar"][n] for n in row] for row in grid])                   # [J, P]
        Bst = np.array([[[b[n] for n in row] for row in grid] for b in c["boot"]])       # [R, J, P]
        tiers = pt.cell_tiers(est, Bst, Dall[gi], Db[:, gi])
        sc = [n for n in P.SHORTCUTS if n in c["estar"]]
        adm = pt.tier_admission(tiers, {n: c["estar"][n] for n in sc}, {n: np.array([b[n] for b in c["boot"]]) for n in sc})
        r.update(unscorable=False, tiers={k: {kk: vv for kk, vv in v.items() if kk != "theta_b"} for k, v in tiers.items()},
                 admission=adm)
        out[T] = r
    return out


def v6_tiers(c1, t1, c2, t2, names):
    """spec §12.4 V6: verdict agreement over V1 power, V2 and per tier (resolved, V3); tau_d on distinguishable pairs as §11.3."""
    agree, per, taus = [], {}, {}
    for T in TIMES:
        a, b = c1[T], c2[T]
        base = {k: a[k] == b[k] for k in ("V1_power", "V2_pass") if a[k] is not None}
        tiers = {}
        for k, _ in pt.TIERS:
            x = t1[T]["admission"].get(k); y = t2[T]["admission"].get(k)
            if x is None:
                continue
            same = y is not None and x["resolved"] == y["resolved"] and x["V3_pass"] == y["V3_pass"]
            tiers[k] = bool(same); agree.append(same)
        agree += list(base.values())
        per[T] = dict(base_same=bool(all(base.values())), tier_same=tiers)
        taus[T] = P.tau_distinguishable(a, b, P.ordering_keys(a, names)) if (a["V1_power"] and b["V1_power"]) else (math.nan, 0)
    judged = [x for x, _ in taus.values() if math.isfinite(x)]
    frac = float(np.mean(agree)) if agree else math.nan
    tau_ok = all(x >= .8 for x in judged)
    overall = bool(agree and frac >= .9 and tau_ok)
    for T in TIMES:
        per[T]["cell_pass"] = {k: bool(overall and per[T]["base_same"] and s) for k, s in per[T]["tier_same"].items()}
    return dict(agree_frac=frac, kendall_d={T: x for T, (x, _) in taus.items()}, distinguishable_pairs={T: n for T, (_, n) in taus.items()},
                tau_pass=tau_ok, pass_=overall, cells=per)


def main():
    red = P.RED
    tag = f"{args.main}_from_{args.main}{red}_n{args.ntest}"
    q_ = np.load(P.ROOT / "answers" / f"{tag}.dphys.npz")
    laws = [str(x) for x in q_["laws"]]
    lidx = {n: i for i, n in enumerate(laws)}
    ti = lidx["true"]
    qs = ("pos", "vel") if NAME in pc.SECOND_ORDER else ("pos",)
    knnc = args.knnc or args.knn.replace("knn", "knnc8_")
    src = dict(main=(tag, f"{args.knn}_from_{args.main}{red}_n{args.ntest}"), cf=(tag, f"{args.knn}_from_{args.main}{red}_n{args.ntest}"),
               coarse8=(f"{args.coarse}_from_{args.main}{red}_n{args.ntest}", f"{knnc}_from_{args.main}{red}_n{args.ntest}"))
    if args.coarse == "none":
        src.pop("coarse8")
    out_f = P.ROOT / "report" / f"report_s12_{args.main}{red}.json"
    if out_f.exists():                         # Codex PEXAM2-3 #7: a failed rerun must not leave the previous report as current
        os.replace(out_f, out_f.with_suffix(".prev.json"))
    a0 = np.load(P.ROOT / "answers" / f"{tag}.npz")
    # Codex PEXAM2-3 #2: the replay is bound to these answers byte for byte, to the direction table and to every law's factors
    assert "answers_sha256" in q_.files and str(q_["answers_sha256"]) == hashlib.sha256((P.ROOT / "answers" / f"{tag}.npz").read_bytes()).hexdigest(), \
        "dphys was replayed from another answers file (rerun dphys)"
    assert np.array_equal(q_["directions"], a0["directions"]) and np.array_equal(q_["directions"], pc.directions(NAME)), "direction table differs"
    assert np.array_equal(q_["donors"], a0["donors"]), "donors differ"
    cur = pc.exam_laws(NAME, doses=pe.DOSES, single_doses=(), qualitative=("action_blind",)) if args.reduced else pc.exam_laws(NAME)
    assert [str(x) for x in q_["law_factors"]] == [json.dumps([l.kind, [[n_, float(x)] for n_, x in l.scale]]) for l in cur], \
        "law definitions differ from the current law table"
    # the replayed true law must be the answers' simulator truth
    for q, v in (("pos", ""), ("vel", "v")):
        if q in qs:
            ly = q_["law_y" if q == "pos" else "vlaw_y"]
            assert np.allclose(ly[:, 0, ti], a0[f"{v}truth"], rtol=0, atol=1e-9), f"dphys true law != answers {v}truth"
            assert np.allclose(ly[:, 1, ti]-ly[:, 0, ti], a0[f"cf_{v}truth"], rtol=0, atol=1e-9), f"dphys true law != answers cf_{v}truth"
    cons = {}
    for q in qs:
        ly = q_["law_y" if q == "pos" else "vlaw_y"]; sy = q_["start_y" if q == "pos" else "vstart_y"]
        truth = ly[:, :, ti]                                                              # [W, 2, NT, y]
        cons[q] = {"main": pt.consequences(ly[:, 0], truth[:, 0], sy, "main"), "cf": pt.consequences(ly, truth, None, "cf")}
    rep = dict(scene=NAME, enc=args.enc, main=args.main, reduced=args.reduced, ntest=args.ntest, answers=tag, spec="§12",
               tiers=dict(pt.TIERS), main_tier=pt.MAIN_TIER, min_reach=pt.MIN_REACH, max_undefined=pt.MAX_UNDEFINED, Q={})
    for readout, (t1_, t2_) in src.items():
        mode = "cf" if readout == "cf" else "main"
        rep["Q"][readout] = {}
        for q in qs:
            for f_ in (t1_, t2_):                     # every answers file of this readout must be of the replayed windows and laws
                a = np.load(P.ROOT / "answers" / f"{f_}.npz")
                assert np.array_equal(a["wins"], q_["wins"]) and [str(x) for x in a["laws"]] == laws, f"{f_}: not the dphys answers"
                assert str(a["main_reader"]) == args.main, f"{f_}: answers of another main reader"
            g1 = P.load(t1_, q, mode); g2 = P.load(t2_, q, mode)
            if g1 is None or g2 is None:                  # a scored quantity without targets: recorded, never admitted (Codex PEXAM2-3 #5)
                rep["Q"][readout][q] = dict(missing=True)
                continue
            c1 = P.analyse(*g1[:4]); c2 = P.analyse(*g2[:4])
            boots = list(pe.cluster_indices(g1[1], P.B, pe.BOOT_SEED))                   # the resamples P.analyse used
            d, m = cons[q][mode]
            tr1 = tiers_for(g1[2], c1, d, m, lidx, boots); tr2 = tiers_for(g2[2], c2, d, m, lidx, boots)
            v6 = v6_tiers(c1, tr1, c2, tr2, g1[2])
            v8 = P.v8_cells(t1_.split("_from_")[0], q, t1_)
            cells = {}
            for T in TIMES:
                c = c1[T]; r = dict(tr1[T])
                v8T = None if v8 is None else v8[T]
                gate = bool(c["V1_power"] and c["V2_pass"] is True and v8T is True)
                r["gate_common"] = dict(V1_power=c["V1_power"], V2_pass=c["V2_pass"], V8_pass=v8T, power=c["power"])
                r["admitted"] = {k: bool(gate and a_["admitted_tier"] and v6["cells"][T]["cell_pass"].get(k, False))
                                 for k, a_ in tr1[T]["admission"].items()}
                r["not_verified"] = [k for k, miss in (("V2", c["V2_pass"] is None), ("V8", v8 is None)) if miss]
                cells[T] = r
            rep["Q"][readout][q] = dict(reader=t1_.split("_from_")[0], second=t2_.split("_from_")[0], cells=cells, V6=v6,
                                        second_tiers={T: tr2[T] for T in TIMES})
            print(f"{readout} {q}", {T: {k: (round(x["theta"], 3) if math.isfinite(x["theta"]) else None, cells[T]["admitted"].get(k))
                                         for k, x in cells[T].get("tiers", {}).items()} for T in TIMES}, flush=True)
    # a readout is admitted at (T, tier) iff every quantity is (strict reading, as pexam2_score)
    adm = {ro: {T: {k: bool(all(q in qd and "cells" in qd[q] and qd[q]["cells"][T]["admitted"].get(k, False) for q in qs))
                    for k, _ in pt.TIERS} for T in TIMES} for ro, qd in rep["Q"].items()}
    rep["readout_admitted"] = adm

    def dim(ro, Ts=TIMES):
        return {k: [T for T in Ts if ro in adm and adm[ro][T][k]] for k, _ in pt.TIERS}
    rep["dimensions"] = {
        "accuracy": dict(readouts=["main"], admitted=dim("main")),
        "causal": dict(readouts=["cf"], admitted=dim("cf")),
        "temporal": dict(readouts=["stepwise (fine Q-main theta and admission, T>=2)"], admitted=dim("main", [T for T in TIMES if T >= 2])),
        "spatial": dict(readouts=["coarse8"], admitted=dim("coarse8")),
        "mechanism": dict(readouts=[], admitted=None, note="Q-free not validated yet (spec §12.5)")}
    rep["inputs"] = dict(answers_sha256=str(q_["answers_sha256"]))
    out_f.parent.mkdir(exist_ok=True)
    out_f.write_text(json.dumps(rep, indent=1, default=float))
    print("dimensions", json.dumps({k: v["admitted"] for k, v in rep["dimensions"].items()}))
    print("saved", out_f)


if __name__ == "__main__":
    main()

"""PEXAM3 scoring under spec §11 (2026-12-16 corrections). Reads the answer files written by pexam3_validate.py.

Per (scene, grid, readout, T) — grid in {fine, coarse}, readout in {main (Q-main), cf (Q-cf)}:
- window errors: main e_w = |R(answer(u)) - y_u|; cf e_w = |(R(answer(u')) - R(answer(u))) - (y_u' - y_u)|;
- perception floor f = the true law from the true start (= the real future frames under u, checked bitwise in the driver);
  for cf the floor is R(z*(u')) - R(z*(u)) (spec §11.4); static = z_s for main, Delta-hat = 0 for cf;
- e* = (e - e_f)/(e_static - e_f); power = (e_static - e_f)/e_static (spec §11.1);
- theta = median over the 16 random directions at p = 15 % (spec §11.2), re-computed in every trajectory-cluster bootstrap
  (2000 draws, seed 20261215); V1 resolution, V2 on the 16 direction curves, V3 shortcuts (spec §8.2 as amended by §11);
- V6: agreement of V1-V3 verdicts with the second reader, and tau_d over the pairs distinguishable under the main reader
  (|de*| > 2 SE, spec §11.3); the second reader must itself have power (spec §11.7).
usage: python -I pexam3_score.py --scene dw|ad|wave [--work DIR] [--tag 300app] [--ntest 60] [--napp 50]
"""
import argparse, hashlib, json, math, os, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True, choices=("dw", "ad", "wave")); ap.add_argument("--enc", default="dinov2s")
ap.add_argument("--work", default=os.environ.get("PEXAM_WORK", "/home/user/work3"))
ap.add_argument("--tag", default="300app"); ap.add_argument("--ntest", type=int, default=60); ap.add_argument("--napp", type=int, default=50)
ap.add_argument("--apps", default="blue,checker"); ap.add_argument("--reps", type=int, default=2000)
ap.add_argument("--prand", default=None, choices=("train", "combo", "extrap"), help="PEXAM5 (spec §13): the tier's answers")
ap.add_argument("--allow-unbound-answers", action="store_true",
                help="prand only: accept an answers file made before answers recorded their reader weights; reports then carry "
                     "answers_weights_bound = false")
args = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prand_paths  # noqa: E402

import numpy as np  # noqa: E402

ROOT, LIB_ROOT = prand_paths.roots(args.work, args.scene, args.enc, args.prand)     # readers live in LIB_ROOT/probes (spec §13.2)
TIMES = (1, 2, 4, 8)
DOSES = (.05, .15, .30, .50)
THRESHOLD = .15
SEED = 20261215
SHORTCUTS = ("static", "mean", "linex", "action_blind")
QUAL = {"dw": ("action_blind", "linearized", "additive_push", "no_interaction"), "ad": ("action_blind", "no_diffusion"),
        "wave": ("action_blind", "no_damping")}[args.scene]
SECOND = "knn" if args.scene == "dw" else "mlp"


def boots(groups, reps, seed=SEED):
    """trajectory-cluster bootstrap (same draw order as po_jepa.physics_exam.cluster_indices)."""
    groups = np.asarray(groups); ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(reps)]


class Answers:
    """window errors [W, NT] of every answer for one (reader, readout)."""

    def __init__(self, d, reader, readout):
        truth = d["truth"]                                  # [W, 2, NT, y]
        laws = [str(x) for x in d["laws"]]
        sc = [str(x) for x in d["shortcuts"]]
        LR = d[f"law_{reader}"].astype(np.float64)          # [W, 2, L, NT, y]
        SR = d[f"sc_{reader}"].astype(np.float64)           # [W, 4, NT, y]
        OR = d[f"orc_{reader}"].astype(np.float64)          # [W, 2, NT, y]
        nrm = lambda a: np.linalg.norm(a, axis=-1)
        E = {}
        if readout == "main":
            y = truth[:, 0]
            for i, n in enumerate(laws):
                E[n] = nrm(LR[:, 0, i]-y)
            for i, n in enumerate(sc):
                E[n] = nrm(SR[:, i]-y)
            E["floor"] = E["true"]
            if bool(d["oracle_built"]):
                E["oracle_readstart"] = nrm(OR[:, 0]-y)
            self.real_vs_true = float(np.abs(SR[:, sc.index("real")]-LR[:, 0, laws.index("true")]).max())
        else:
            dy = truth[:, 1]-truth[:, 0]
            for i, n in enumerate(laws):
                E[n] = nrm(LR[:, 1, i]-LR[:, 0, i]-dy)
            for n in ("static", "mean", "linex"):           # shortcuts do not see the future action: Delta-hat = 0 (spec §11.4)
                E[n] = nrm(dy)
            E["floor"] = E["true"]
            if bool(d["oracle_built"]):
                E["oracle_readstart"] = nrm(OR[:, 1]-OR[:, 0]-dy)
            self.real_vs_true = 0.
        self.E = E
        self.laws = laws
        self.dose = {n: float(x) for n, x in zip(laws, d["law_dose"])}
        self.dir = {n: int(x) for n, x in zip(laws, d["law_dir"])}
        self.param = {n: str(x) for n, x in zip(laws, d["law_param"])}
        self.groups = d["wins"][:, 0]
        self.names = list(E)
        self.M = np.stack([E[n] for n in self.names], 0)    # [A, W, NT]

    def dir_names(self, p):
        return [n for n in self.laws if self.dir[n] >= 0 and abs(self.dose[n]-p) < 1e-12]

    def single_names(self, param, sign):
        return [n for n in self.laws if self.param[n] == param and np.sign(self.dose[n]) == sign]


def estar(M, names, idx, t):
    """e* of every answer at T index t with windows idx -> (dict name -> e*, mean errors)."""
    m = M[:, idx, t].mean(1)
    f = m[names.index("floor")]; s = m[names.index("static")]
    den = s-f
    return (m-f)/den if den > 0 else np.full_like(m, np.nan), m


def analyse(A, sub=None, reps=None):
    reps = args.reps if reps is None else reps
    W = A.M.shape[1]
    idx0 = np.arange(W) if sub is None else np.asarray(sub)
    bs = [idx0[b] for b in boots(A.groups[idx0], reps)]
    names = A.names; ix = {n: i for i, n in enumerate(names)}
    cells = {}
    for ti, T in enumerate(TIMES):
        est, m = estar(A.M, names, idx0, ti)
        B = np.stack([estar(A.M, names, b, ti)[0] for b in bs])          # [reps, A]
        mean_err = {k: float(m[ix[k]]) for k in ("floor", "static")}
        power = float((m[ix["static"]]-m[ix["floor"]])/m[ix["static"]])
        med = {}
        doses = [p for p in DOSES if A.dir_names(p)]            # V4 reduced answers: 15 % and 50 % only
        for p in doses:
            di = [ix[n] for n in A.dir_names(p)]
            med[p] = (float(np.median(est[di])), np.median(B[:, di], 1))
        theta, th_b = med[THRESHOLD]
        ci = [float(np.percentile(th_b, 2.5)), float(np.percentile(th_b, 97.5))]
        c = dict(T=T, mean_err=mean_err, power=power, theta=theta, theta_ci=ci, V1_power=bool(np.isfinite(power) and power >= .5),
                 V1_theta_resolved=bool(ci[0] > 0))
        if not c["V1_power"]:            # no power: theta, V2, V3 not scored, the readout does not enter this cell (as pexam2_score)
            c.update(V1_theta_resolved=False, resolution_dose=None, theta_used=None, theta_used_dose=None, V2_pass=None, V3={},
                     V3_shortcuts_fail=False, unscorable=True, estar={n: float(est[ix[n]]) for n in names}, _B=B, _est=est)
            cells[T] = c
            continue
        c["unscorable"] = False
        res = next((p for p in doses if np.percentile(med[p][1], 2.5) > 0), None)
        c["resolution_dose"] = res
        # spec §11.2: theta stays the 15 % median when its CI is above 0; otherwise the resolution dose's median; no dose resolved
        # -> theta undefined (the readout does not enter this cell)
        if c["V1_theta_resolved"]:
            theta_used, th_used_b, c["theta_used_dose"] = theta, th_b, THRESHOLD
        elif res is not None:
            (theta_used, th_used_b), c["theta_used_dose"] = med[res], res
        else:
            theta_used, th_used_b, c["theta_used_dose"] = None, th_b, None
        c["theta_used"] = None if theta_used is None else float(theta_used)
        c["median_dir_estar"] = {f"{p:g}": med[p][0] for p in doses}
        # V2: 16 direction curves e*(p), p = 0 (true law), 5, 15, 30, 50 %; not tested without the full dose grid
        ok = 0; curves = []
        for j in (range(16) if len(doses) == len(DOSES) else ()):
            seq = ["true"]+[next(n for n in A.dir_names(p) if A.dir[n] == j) for p in DOSES]
            good = True
            for a, b in zip(seq, seq[1:]):
                diff = est[ix[b]]-est[ix[a]]; se = float(np.std(B[:, ix[b]]-B[:, ix[a]]))
                if diff < -2*se:
                    good = False
            curves.append([float(est[ix[n]]) for n in seq]); ok += good
        medc = [0.]+[med[p][0] for p in doses]
        c["V2_frac_monotone"] = ok/16; c["V2_median_curve"] = medc; c["V2_curves"] = curves
        c["V2_pass"] = bool(ok/16 >= .8 and all(b > a for a, b in zip(medc, medc[1:]))) if len(doses) == len(DOSES) else None
        # V3: shortcuts must be clearly worse than theta (95 % lower bound of e* - theta > 0); qualitative errors reported
        v3 = {}
        for n in [k for k in SHORTCUTS if k in ix]+[k for k in QUAL if k in ix and k not in SHORTCUTS]:
            dd = B[:, ix[n]]-th_used_b
            lo = float(np.percentile(dd, 2.5))
            v3[n] = dict(estar=float(est[ix[n]]), minus_theta_lo=lo, fails_as_required=bool(lo > 0) if math.isfinite(lo) else False)
        c["V3"] = v3
        c["V3_shortcuts_fail"] = bool(all(v3[n]["fails_as_required"] for n in SHORTCUTS if n in v3))
        # descriptive: per-parameter +-p (spec §11.2), read-start oracle (spec §11.1)
        single = {}
        for prm in sorted({A.param[n] for n in A.laws if A.param[n]}) if len(doses) == len(DOSES) else ():
            for sign, sym in ((1, "+"), (-1, "-")):
                nm = sorted(A.single_names(prm, sign), key=lambda n: abs(A.dose[n]))
                lows = [float(np.percentile(B[:, ix[n]], 2.5)) for n in nm]
                single[f"{prm}{sym}"] = dict(estar15=float(est[ix[nm[1]]]),
                                             detected_at=next((abs(A.dose[n]) for n, lo in zip(nm, lows) if lo > 0), None))
        c["single_param"] = single
        if "oracle_readstart" in ix:
            c["oracle_readstart_estar"] = float(est[ix["oracle_readstart"]])
            c["oracle_readstart_fails_theta"] = None if theta_used is None else bool(est[ix["oracle_readstart"]] > theta_used)
        c["estar"] = {n: float(est[ix[n]]) for n in names}
        c["_B"] = B; c["_est"] = est
        cells[T] = c
    return cells


def order_set(A):
    """answers that enter the V6 ordering (spec §11.3)."""
    keep = ["true"]+(["oracle_readstart"] if "oracle_readstart" in A.names else [])
    keep += [n for p in (.15, .30, .50) for n in A.dir_names(p)]
    keep += [k for k in QUAL if k in A.names]+[k for k in SHORTCUTS if k in A.names and k not in QUAL]
    return keep


def v6(A1, c1, A2, c2):
    """tau_d over pairs distinguishable under the main reader, verdict agreement per cell."""
    keys = ("V1_power", "V1_theta_resolved", "V2_pass", "V3_shortcuts_fail")
    keep = order_set(A1)
    i1 = [A1.names.index(n) for n in keep]; i2 = [A2.names.index(n) for n in keep]
    out = {}
    agree_all = []
    for T in TIMES:
        a, b = c1[T], c2[T]
        same = {k: a[k] == b[k] for k in keys if a[k] is not None}; agree_all += list(same.values())
        e1 = a["_est"][i1]; e2 = b["_est"][i2]; B1 = a["_B"][:, i1]
        conc = disc = nd = 0
        for i in range(len(keep)):
            for j in range(i+1, len(keep)):
                d = e1[i]-e1[j]; se = float(np.std(B1[:, i]-B1[:, j]))
                if abs(d) > 2*se:
                    nd += 1; s = np.sign(d)*np.sign(e2[i]-e2[j])
                    conc += s > 0; disc += s < 0
        if not (a["V1_power"] and b["V1_power"]):
            nd = 0                                        # tau judged only when both readers have power (as pexam2_score)
        tau = (conc-disc)/nd if nd else None
        out[T] = dict(verdicts_same=same, all_same=all(same.values()), distinguishable_pairs=nd,
                      tau_d=tau, tau_judged=nd >= 10, tau_pass=(tau is not None and tau >= .8) if nd >= 10 else None,
                      second_power=b["power"], second_V1_power=b["V1_power"], second_theta=b["theta"])
    frac = float(np.mean(agree_all))
    overall = bool(frac >= .9 and all(o["tau_pass"] is not False for o in out.values()))
    for T in TIMES:
        out[T]["cell_pass"] = bool(overall and out[T]["all_same"])       # as pexam2_score: V6 passes overall and this cell agrees
    return dict(agree_frac=frac, agree_pass=frac >= .9, pass_=overall, cells=out)


def strip(c):
    return {k: v for k, v in c.items() if not k.startswith("_")}


def main():
    tag = f"{args.tag}_base_n{args.ntest}"
    d = np.load(ROOT / "answers" / f"{tag}.npz")
    rep = dict(scene=args.scene, enc=args.enc, answers=tag, second_reader=SECOND, clipped_readstart=int(d["clipped"]),
               directions=d["directions"].tolist(), law_params=[str(x) for x in d["law_params"]])
    rep["V8"] = {}
    for grid in ("fine", "coarse"):
        # spec §11.9: V8 on the formal linear reader; if it fails, the nz reader (lambda chosen on noisy validation features) is the
        # main reader and its own V8 run decides; V8 gates each (grid, T) cell of this grid (missing V8 = not admitted)
        base = f"linear_{grid}_{args.tag}"

        def load_v8(probe):
            """the V8 report of this probe on exactly these answer windows and these weights (Codex PEXAM3-fix1 #3); else None."""
            f = ROOT / "report" / f"v8_{probe}_n{args.ntest}.json"
            pf = LIB_ROOT / "probes" / f"{probe}.npz"
            if not (f.exists() and pf.exists()):
                return None
            r = json.loads(f.read_text())
            same_w = [list(map(int, w)) for w in d["wins"]] == r.get("windows")
            same_p = r.get("probe") == probe and r.get("grid") == grid and r.get("probe_sha256") == hashlib.sha256(pf.read_bytes()).hexdigest()
            return r if (same_w and same_p) else None
        v8base = load_v8(base)

        def weights_sha(reader):
            pf = LIB_ROOT / "probes" / f"{base}{'nz' if reader.endswith('nz') else ''}.npz"
            return hashlib.sha256(pf.read_bytes()).hexdigest() if pf.exists() else None
        frozen = None
        if args.prand in ("combo", "extrap"):
            # spec §13.2 (Codex PEXAM5 #1): the main reader is chosen once, on the ID tier, and the held-out tiers are read by
            # that same reader; only its V8 is redone on this tier's windows (missing or failing V8 = not admitted, no fallback)
            f3 = LIB_ROOT / "report" / f"report3_{args.tag}.json"
            if not f3.exists():
                raise SystemExit(f"spec §13.2: the main reader of prand={args.prand} is the ID tier's choice; score --prand train first ({f3} is missing)")
            id_v8 = json.loads(f3.read_text())["V8"][grid]
            frozen = id_v8["main_reader"]
            if id_v8.get("main_reader_sha256") is None or id_v8["main_reader_sha256"] != weights_sha(frozen):
                raise SystemExit(f"spec §13.2: the weights the ID tier chose {frozen} with are not the reader file on disk now; redo the answers and the score of --prand train")
        main_reader = prand_paths.main_reader(grid, args.prand, bool(v8base and v8base["fail_kinds"]), f"law_linear_{grid}nz" in d, frozen)
        use_nz = main_reader.endswith("nz")
        if f"law_{main_reader}" not in d:
            raise SystemExit(f"the answers hold no reading of {main_reader} (the main reader chosen on the ID tier); redo this tier's answers with it")
        try:                                              # Codex PEXAM5-fix1 #2: answers, weights on disk, V8 and the ID choice are one chain
            bound = prand_paths.check_answers_weights(json.loads(str(d["reader_sha256"])) if "reader_sha256" in d.files else None,
                                                      main_reader, weights_sha(main_reader), args.prand, args.allow_unbound_answers)
        except ValueError as e:
            raise SystemExit(str(e))
        v8 = load_v8(f"{base}nz") if use_nz else v8base
        v8_ok = {T: bool(v8 and v8["pass_by_T"].get(str(T), v8["pass_by_T"].get(T, False))) for T in TIMES}
        rep["V8"][grid] = dict(main_reader=main_reader, main_reader_sha256=weights_sha(main_reader), chosen_on="prand=train" if frozen else "this tier",
                               answers_weights_bound=bound,
                               base_fail_kinds=None if v8base is None else v8base["fail_kinds"],
                               pass_by_T=v8_ok, matched_report=v8 is not None,
                               rise_primary=None if v8 is None else {k: [r_["rise"] for r_ in v8["noise"][f"{k}_0.6"]] for k in ("iso", "pca")})
        for readout in ("main", "cf"):
            A1 = Answers(d, main_reader, readout); A2 = Answers(d, f"{SECOND}_{grid}", readout)
            c1 = analyse(A1); c2 = analyse(A2)
            r6 = v6(A1, c1, A2, c2)
            cells = {}
            for T in TIMES:
                c = strip(c1[T])
                c["V8_pass"] = v8_ok[T]
                c["in_main_score"] = bool(c["V1_power"] and c["theta_used"] is not None and c["V2_pass"] is True
                                          and c["V3_shortcuts_fail"] and r6["cells"][T]["cell_pass"] and v8_ok[T])
                cells[T] = c
            key = f"{grid}_{readout}"
            # spec §11.9 ②: the two ends of the CV-indistinguishable lambda range read the same answers (descriptive only)
            lam = {}
            for end in ("lamlo", "lamhi"):                      # the main reader's own range (nz ends when nz is main)
                if f"law_{main_reader}{end}" in d:
                    ce = analyse(Answers(d, f"{main_reader}{end}", readout))
                    lam[end] = {T: dict(theta_used=ce[T]["theta_used"], power=ce[T]["power"],
                                        verdicts_same=all(ce[T][k_] == c1[T][k_] for k_ in ("V1_power", "V1_theta_resolved", "V2_pass", "V3_shortcuts_fail")))
                                for T in TIMES}
            rep[key] = dict(main_reader=main_reader, cells=cells, V6=r6, second_cells={T: strip(c2[T]) for T in TIMES},
                            lambda_range=lam, real_vs_true_maxabs=A1.real_vs_true)
            print(key, {T: (round(cells[T]["power"], 3), (None if cells[T]["theta_used"] is None else round(cells[T]["theta_used"], 3)), cells[T]["V1_theta_resolved"],
                            cells[T]["V2_pass"], cells[T]["V3_shortcuts_fail"], r6["cells"][T]["cell_pass"], cells[T]["V8_pass"], cells[T]["in_main_score"])
                        for T in TIMES}, "V6 agree", round(r6["agree_frac"], 3), flush=True)
    # coarse/fine descriptive ratios
    ratio = lambda a, b: a/b if b > 0 else float("nan")
    rep["coarse_over_fine"] = {T: dict(floor=ratio(rep["coarse_main"]["cells"][T]["mean_err"]["floor"], rep["fine_main"]["cells"][T]["mean_err"]["floor"]))
                               for T in TIMES}
    # V4 appearance (fine and coarse Q-main, linear reader)
    v4 = {}
    sub = np.flatnonzero(d["wins"][:, 0] < d["wins"][0, 0]+args.napp)
    for app in [a for a in args.apps.split(",") if a]:
        f = ROOT / "answers" / f"{args.tag}_{app}_reduced_n{args.napp}.npz"
        if not f.exists():
            continue
        da = np.load(f)
        for grid in ("fine", "coarse"):
            mr = rep["V8"][grid]["main_reader"]
            Ab = Answers(d, mr, "main"); Aa = Answers(da, mr, "main")
            cb = analyse(Ab, sub); ca = analyse(Aa, None)
            rows = {}
            for T in TIMES:
                a, b = cb[T], ca[T]
                rows[T] = dict(floor_ratio=b["mean_err"]["floor"]/a["mean_err"]["floor"], power_base=a["power"], power_app=b["power"],
                               theta_base=a["theta"], theta_app=b["theta"], theta_resolved_base=a["V1_theta_resolved"],
                               theta_resolved_app=b["V1_theta_resolved"],
                               V2_base=a["V2_pass"], V2_app=b["V2_pass"],
                               verdicts_same=bool(a["V1_power"] == b["V1_power"] and a["V1_theta_resolved"] == b["V1_theta_resolved"]
                                                  and a["V2_pass"] == b["V2_pass"] and a["V3_shortcuts_fail"] == b["V3_shortcuts_fail"]))
            v4[f"{app}_{grid}"] = dict(cells=rows, V2_tested=all(r["V2_app"] is not None for r in rows.values()),
                                       pass_=bool(all(r["floor_ratio"] <= 1.5 and r["verdicts_same"] and r["V2_app"] is not None
                                                      for r in rows.values())))
            print("V4", app, grid, {T: (round(r["floor_ratio"], 2), r["verdicts_same"]) for T, r in rows.items()}, flush=True)
    rep["V4"] = v4
    # V7: nearest-neighbour distance ratio to the real futures (fine pool4, spec §3.5)
    laws = [str(x) for x in d["laws"]]; sc = [str(x) for x in d["shortcuts"]]
    real = d["sc_nn"][:, sc.index("real")].mean(0)
    v7 = {n: (d["sc_nn"][:, i].mean(0)/real).tolist() for i, n in enumerate(sc)}
    for n in ["true"]+[x for x in laws if x.startswith("dir")]+list(QUAL):
        v7[n] = (d["law_nn"][:, 0, laws.index(n)].mean(0)/real).tolist()
    if bool(d["oracle_built"]):
        v7["oracle_readstart"] = (d["orc_nn"][:, 0].mean(0)/real).tolist()
    rep["V7"] = v7
    fl = ROOT / "floors.json"
    if fl.exists():
        rep["V5_floors"] = json.loads(fl.read_text())
    out = ROOT / "report"; out.mkdir(exist_ok=True)
    (out / f"report3_{args.tag}.json").write_text(json.dumps(rep, indent=1, default=float))
    print("saved", out / f"report3_{args.tag}.json")


if __name__ == "__main__":
    main()

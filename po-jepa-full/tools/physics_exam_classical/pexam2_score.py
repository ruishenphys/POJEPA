"""Physics-exam validation scoring for the classical-mechanics scenes (spec §5.1, §5.3, §6.1, §8.2 V1–V3, V5–V7).
Same rules as ../../scripts/pexam_score.py (DW/AD); differences: second-order scenes are scored twice (position, velocity;
spec §6), a cell (scene, T) enters only if both pass; the reduced set (spec §8.3) has no full dose grid so V2 is "not tested"
and only a provisional admission is reported; V6 is read from the second reader's answers (`--also knn100` = approximate,
`knn400_from_knn400` = proper). Codex PEXAM2-1 fixes: θ replaced by the resolving dose is also used in V3; no default pass for
missing checks; V6 per cell and over every reference answer; push orientation is not scored; no-range cells are not scored.
usage: python pexam2_score.py --scene S --enc vjepa2 --main linear100 --knn knn100 --sizes 25,50,100 --ntest 30 --reduced
"""
import argparse, json, os, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True); ap.add_argument("--enc", required=True)
ap.add_argument("--main", default="linear100"); ap.add_argument("--knn", default="knn100"); ap.add_argument("--coarse", default="coarse8_linear100")
ap.add_argument("--sizes", default="25,50,100"); ap.add_argument("--ntest", type=int, default=30); ap.add_argument("--reduced", action="store_true")
ap.add_argument("--apps", default="blue,checker"); ap.add_argument("--napp", type=int, default=50)
args = ap.parse_args()
_HERE_REPO = Path(__file__).resolve().parents[2]                     # 仓库里的 tools/physics_exam_classical → po-jepa-full
REPO = os.environ.get("PEXAM_REPO", str(_HERE_REPO) if (_HERE_REPO / "src" / "po_jepa").is_dir() else "/home/user/pojepa/po-jepa-full")
sys.path.insert(0, f"{REPO}/src")
import numpy as np  # noqa: E402
from po_jepa import physics_exam as pe, physics_exam_classical as pc  # noqa: E402

ROOT = Path(os.environ.get("PEXAM_WORK", "/home/user/work/classical")) / args.scene / args.enc
NAME = args.scene
TIMES = pe.TIMES
SHORTCUTS = ("static", "mean", "linex", "action_blind")
QUAL = pc.QUALITATIVE[NAME]
B = pe.BOOT_REPS
RED = "_reduced" if args.reduced else ""


def load(tag, q):
    d = np.load(ROOT / "answers" / f"{tag}.npz")
    p = "" if q == "pos" else "v"
    truth = d[f"{p}truth"]
    if truth.shape[-1] == 0:
        return None
    err = lambda r: np.linalg.norm(r-truth, axis=-1)
    E = {k: err(d[f"{p}read_{k}"]) for k in ("floor", "static", "mean", "linex")}
    laws = [str(x) for x in d["laws"]]
    for i, n in enumerate(laws):
        E[n] = err(d[f"{p}law_read"][:, i])
    NN = {k: d[f"nn_{k}"] for k in ("floor", "static", "mean", "linex")}
    for i, n in enumerate(laws):
        NN[n] = d["law_nn"][:, i]
    return E, NN, d["wins"][:, 0], laws, int(d["clipped"])


def params_of(laws):
    out = {}
    for n in laws:
        if n[-1] == "%" and ("+" in n or "-" in n):
            i = max(n.rfind("+"), n.rfind("-"))
            out.setdefault(n[:i], set()).add(float(n[i+1:-1])/100)
    return {k: sorted(v) for k, v in out.items()}


def estar_all(E, idx, t):
    """→ (e* 字典, 平均误差字典)。分母 ē_static − ē_ref ≤ 0 或不有限时这一格无量程：e* 全记 nan（PEXAM2-1 #9：不能除零退出）。"""
    m = {k: float(v[idx, t].mean()) for k, v in E.items()}
    ref = max(m["floor"], m["true"]); den = m["static"]-ref
    if not (np.isfinite(den) and den > 0):
        return {k: float("nan") for k in m}, m
    return {k: (x-ref)/den for k, x in m.items()}, m


def _dose_names(P, E, p):
    return [f"{q}{s}{p*100:g}%" for q in P for s in "+-" if f"{q}{s}{p*100:g}%" in E]


def analyse(E, groups, laws):
    W = len(groups); idx0 = np.arange(W)
    boots = list(pe.cluster_indices(groups, B, pe.BOOT_SEED))
    P = params_of(laws)
    names15 = _dose_names(P, E, pe.THRESHOLD_DOSE)
    doses = sorted({d for v in P.values() for d in v})
    cells = {}
    for ti, T in enumerate(TIMES):
        est, m = estar_all(E, idx0, ti)
        ref = max(m["floor"], m["true"])
        pw = (m["static"]-ref)/m["static"] if m["static"] > 0 else float("nan")
        c = dict(T=T, mean_err={k: m[k] for k in ("floor", "true", "static")}, power=pw, estar=dict(est))
        c["V1_power"] = bool(np.isfinite(pw) and pw >= .5)
        if not c["V1_power"]:                       # 无功效：不算 θ、V2、V3，这一格不进主分数（规格 §8 V1 第一条）
            c.update(theta=float("nan"), theta_ci=[float("nan")]*2, V1_theta_resolved=False, resolution_dose=None, theta_used=None,
                     theta_used_ci=None, per_param_15={n: est[n] for n in names15}, V2_full_dose_grid=len(doses) == 4,
                     V2_pass=None, V2_median_curve=[], V3={}, V3_shortcuts_fail=False, unscorable=True)
            cells[T] = c
            continue
        bs = [estar_all(E, b, ti)[0] for b in boots]
        med_b = lambda names: np.array([np.median([b[n] for n in names]) for b in bs])
        theta = float(np.median([est[n] for n in names15])); th_b = med_b(names15)
        c.update(theta=theta, theta_ci=[float(np.nanpercentile(th_b, 2.5)), float(np.nanpercentile(th_b, 97.5))])
        c["V1_theta_resolved"] = bool(c["theta_ci"][0] > 0)
        # 规格 §8 V1 第二条：区间下界不 > 0 时，分辨率 = 区间下界 > 0 的最小剂量 p，θ 换成该 p 的中位数；
        # 之后 V3 和过线判定都用这个 θ 和它自己的配对重采样分布（PEXAM2-1 #5）
        res, th_used_b = None, None
        for p in doses:
            nm = _dose_names(P, E, p); bb = med_b(nm)
            if np.nanpercentile(bb, 2.5) > 0:
                res, th_used_b = p, bb
                c["theta_used"] = float(np.median([est[n] for n in nm]))
                break
        if res is None:
            c["theta_used"] = None
        c["resolution_dose"] = res
        c["theta_used_ci"] = None if res is None else [float(np.nanpercentile(th_used_b, 2.5)), float(np.nanpercentile(th_used_b, 97.5))]
        c["per_param_15"] = {n: est[n] for n in names15}
        c["V2_full_dose_grid"] = len(doses) == 4
        med = [est["true"]]+[float(np.median([est[n] for n in _dose_names(P, E, p)])) for p in doses]
        c["V2_median_curve"] = med; c["V2_doses"] = doses
        if c["V2_full_dose_grid"]:
            ok = tot = 0
            for q, dd in P.items():
                for s in "+-":
                    seq = ["true"]+[f"{q}{s}{p*100:g}%" for p in dd]
                    steps_ok = all(est[b_]-est[a] >= -2*float(np.nanstd([bb[b_]-bb[a] for bb in bs])) for a, b_ in zip(seq, seq[1:]))
                    ok += steps_ok; tot += 1
            c["V2_frac_monotone"] = ok/tot
            c["V2_pass"] = bool(ok/tot >= .8 and all(b_ > a for a, b_ in zip(med, med[1:])))
        else:
            c["V2_pass"] = None                                   # 缩减集：没有完整剂量格，V2 未测（规格 §8.3）
        ref_b = th_b if th_used_b is None else th_used_b         # θ 无定义时 V3 只作参考（对 15% 的 θ），这一格本来就不进主分数
        v3 = {}
        for n in [k for k in SHORTCUTS if k in E]+[k for k in QUAL if k in E and k not in SHORTCUTS]:
            dd = np.array([b[n] for b in bs])-ref_b
            v3[n] = dict(estar=est[n], minus_theta_lo=float(np.nanpercentile(dd, 2.5)), fails_as_required=bool(np.nanpercentile(dd, 2.5) > 0))
        c["V3"] = v3
        c["V3_shortcuts_fail"] = bool(all(v3[n]["fails_as_required"] for n in SHORTCUTS if n in v3))
        c["unscorable"] = False
        cells[T] = c
    return cells


def kendall(a, b):
    n = len(a); s = t = 0
    for i in range(n):
        for j in range(i+1, n):
            s += np.sign(a[i]-a[j])*np.sign(b[i]-b[j]); t += 1
    return s/t


def ordering(cell, laws):
    """V6 的排序（规格 §8 V6）：每份参照答卷单独进排序——真定律、每个参数 × 方向 × 剂量、四种捷径、定性错误（去重）。
    并列按 0 计（kendall 的 sign）。PEXAM2-1 #7：不能把参数答卷压成剂量中位数。"""
    keys = []
    for k in ["true"]+[n for n in laws if n != "true"]+list(SHORTCUTS)+list(QUAL):
        if k in cell["estar"] and k not in keys:
            keys.append(k)
    return keys, [cell["estar"][k] for k in keys]


def saturation(q, tag):
    """V5（规格 §3.3）：各库大小的线性探针在同一批测试真实未来特征上的感知底，位置和速度各算，逐 T 报（PEXAM2-1 #14）。
    饱和 = 每个 T 上最后一次翻倍的比值都 ≥ 0.95。"""
    sys.argv = [sys.argv[0], "--scene", NAME, "--enc", args.enc, "fit"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("pv", str(Path(__file__).parent / "pexam2_validate.py"))
    pv = importlib.util.module_from_spec(spec); spec.loader.exec_module(pv)
    d = np.load(ROOT / "answers" / f"{tag}.npz"); wins = d["wins"]; truth = d["truth" if q == "pos" else "vtruth"]
    ids = sorted({int(t) for t in wins[:, 0]})
    real = {t: pv.load_feat("test", t)[0] for t in ids}
    out, missing = {}, []
    for n in [int(s_) for s_ in args.sizes.split(",")]:
        f = ROOT / "probes" / (f"linear{n}.npz" if q == "pos" else f"linear{n}_vel.npz")
        if not f.exists():
            missing.append(n); continue
        pr = pv.Linear(f)
        e = []
        for w, (t, s_) in enumerate(wins):
            r = pr(real[int(t)][[int(s_)+T for T in TIMES]])
            e.append(np.linalg.norm(r-truth[w], axis=-1))
        out[n] = dict(floor_by_T=np.mean(e, 0).tolist(), floor_all=float(np.mean(e)))
    ns = sorted(out)
    res = dict(curve=out, missing_sizes=missing)
    if len(ns) < 2:
        res.update(saturated=None, note="库大小不够两档，没验证"); return res
    a, b = out[ns[-1]], out[ns[-2]]
    res["ratio_last_doubling_by_T"] = [x/y for x, y in zip(a["floor_by_T"], b["floor_by_T"])]
    res["ratio_last_doubling"] = a["floor_all"]/b["floor_all"]
    res["saturated"] = bool(min(res["ratio_last_doubling_by_T"]) >= .95)
    return res


def truestart(tag, q, E):
    """诊断（不进准入）：参数错定律从仿真器真起点推演时的 e*。ē_ref = max(感知底, 真起点真定律)，ē_static 同主判分。
    → {T: {theta_15, per_dose_median, per_law}}；答卷里没有真起点部分时 None。"""
    d = np.load(ROOT / "answers" / f"{tag}.npz")
    if "tlaws" not in d.files or len(d["tlaws"]) == 0:
        return None
    p = "" if q == "pos" else "v"
    truth = d[f"{p}truth"]; names = [str(x) for x in d["tlaws"]]
    Et = {n: np.linalg.norm(d[f"t{p}law_read"][:, i]-truth, axis=-1) for i, n in enumerate(names)}
    P = params_of(names); out = {}
    for ti, T in enumerate(TIMES):
        m = {n: float(v[:, ti].mean()) for n, v in Et.items()}
        ref = max(float(E["floor"][:, ti].mean()), m["true"]); den = float(E["static"][:, ti].mean())-ref
        if not den > 0:
            out[T] = None; continue
        est = {n: (x-ref)/den for n, x in m.items()}
        doses = sorted({x for v in P.values() for x in v})
        out[T] = dict(true_err=m["true"], ref=ref,
                      per_dose_median={f"{x:g}": float(np.median([est[n] for n in _dose_names(P, est, x)])) for x in doses},
                      per_law=est)
        out[T]["theta_15"] = out[T]["per_dose_median"].get(f"{pe.THRESHOLD_DOSE:g}")
    return out


def main():
    rep = dict(scene=NAME, enc=args.enc, main=args.main, reduced=args.reduced, ntest=args.ntest,
               fit_log=json.loads((ROOT / "probes" / "fit_log.json").read_text()))
    tag = f"{args.main}_from_{args.main}{RED}_n{args.ntest}"
    # 只有二阶场景另算速度一套（规格 §6）；push 的朝向读数只用来恢复起点，不进判分（PEXAM2-1 #8）
    for q in (("pos", "vel") if NAME in pc.SECOND_ORDER else ("pos",)):
        got = load(tag, q)
        if got is None:
            continue
        E, NN, groups, laws, clipped = got
        R = dict(clipped_starts=clipped, cells=analyse(E, groups, laws))
        R["V5"] = saturation(q, tag)
        try:
            proper = (ROOT / "answers" / f"{args.knn}_from_{args.knn}{RED}_n{args.ntest}.npz").exists()
            gk = load(f"{args.knn}_from_{args.knn if proper else args.main}{RED}_n{args.ntest}", q)
            ck = analyse(gk[0], gk[2], gk[3])
            agree = []; taus = {}; cell_same = {}
            for T in TIMES:
                a, b = R["cells"][T], ck[T]
                same = []
                for key in ("V1_power", "V1_theta_resolved", "V2_pass", "V3_shortcuts_fail"):
                    if a[key] is not None:
                        same.append(a[key] == b[key])
                agree += same; cell_same[T] = bool(all(same))
                ka, oa = ordering(a, laws); kb, ob = ordering(b, gk[3]); assert ka == kb
                taus[T] = kendall(oa, ob) if a["V1_power"] and b["V1_power"] else float("nan")
            R["V6"] = dict(note="第二读卷器自己读起点、重算全部参照答卷（规格 §3.4）" if proper else
                           "近似：同一批答卷换第二读卷器读（起点仍由主读卷器读出）", proper=proper, agree_frac=float(np.mean(agree)), kendall=taus,
                           pass_=bool(np.mean(agree) >= .9 and np.nanmin(list(taus.values())) >= .8), cell_verdicts_same=cell_same,
                           knn_cells={T: dict(power=ck[T]["power"], theta=ck[T]["theta"], theta_ci=ck[T]["theta_ci"], V1_power=ck[T]["V1_power"],
                                              V1_theta_resolved=ck[T]["V1_theta_resolved"], V3_shortcuts_fail=ck[T]["V3_shortcuts_fail"],
                                              estar=ck[T]["estar"]) for T in TIMES})
        except FileNotFoundError as e:
            R["V6"] = dict(missing=str(e))
        try:
            gc = load(f"{args.coarse}_from_{args.main}{RED}_n{args.ntest}", q)
            cc = analyse(gc[0], gc[2], gc[3])
            R["coarse8"] = {T: dict(floor_ratio_coarse_over_fine=cc[T]["mean_err"]["floor"]/R["cells"][T]["mean_err"]["floor"],
                                    power=cc[T]["power"], theta=cc[T]["theta"], theta_ci=cc[T]["theta_ci"], mean_err=cc[T]["mean_err"],
                                    V3_shortcuts_fail=cc[T]["V3_shortcuts_fail"]) for T in TIMES}
        except FileNotFoundError:
            pass
        # V4（规格 §8.2）：换外观的答卷（--app，起点和读卷都用带换外观帧的库读卷器）对默认外观同一批窗口
        v4 = {}
        for app in [a for a in args.apps.split(",") if a]:
            for f in sorted((ROOT / "answers").glob(f"*_from_*_{app}{RED}_n{args.napp}.npz")):     # 完整集时换外观答卷也是完整定律（PEXAM2-1 #13）
                pr = f.name.split("_from_")[0]
                base = (ROOT / "answers" / f"{pr}_from_{pr}{RED}_n{args.ntest}.npz")
                if not base.exists():
                    continue
                ga = load(f.stem, q); gb = load(base.stem, q)
                sub = np.flatnonzero(np.isin(gb[2], np.unique(ga[2])))
                Eb = {k: v[sub] for k, v in gb[0].items() if k in ga[0]}
                a_, b_ = analyse(Eb, gb[2][sub], [l for l in gb[3] if l in ga[0]]), analyse(ga[0], ga[2], ga[3])
                v4[f"{pr}/{app}"] = {T: dict(floor_ratio=b_[T]["mean_err"]["floor"]/a_[T]["mean_err"]["floor"], power_base=a_[T]["power"],
                                             power_app=b_[T]["power"], theta_base=a_[T]["theta"], theta_app=b_[T]["theta"],
                                             V2_tested=a_[T]["V2_pass"] is not None,
                                             verdicts_same=bool(a_[T]["V1_power"] == b_[T]["V1_power"] and a_[T]["V1_theta_resolved"] == b_[T]["V1_theta_resolved"]
                                                                and a_[T]["V2_pass"] == b_[T]["V2_pass"]
                                                                and a_[T]["V3_shortcuts_fail"] == b_[T]["V3_shortcuts_fail"])) for T in TIMES}
        R["V4"] = v4
        R["V7"] = {T: {k: float(NN[k][:, ti].mean()/NN["floor"][:, ti].mean()) for k in NN} for ti, T in enumerate(TIMES)}
        R["truestart"] = truestart(tag, q, E)
        # 准入（PEXAM2-1 #6）：未测、缺失、近似的检验不能自动放行正式准入。
        #   in_main_score（正式）：V1 量程 + θ 有定义 + V2 测了且过 + V3 + V6 正式版整体过且这一格判定相同
        #   in_main_score_provisional（初步，缩减集用）：V2 未测可以，V6 近似版可以，但 V6 必须存在、整体过、这一格判定相同
        v6 = R["V6"]; has6 = "pass_" in v6
        for T in TIMES:
            c = R["cells"][T]
            core = bool(c["V1_power"] and c["theta_used"] is not None and c["V3_shortcuts_fail"])
            v6_cell = bool(has6 and v6["pass_"] and v6["cell_verdicts_same"][T])
            c["in_main_score"] = bool(core and c["V2_pass"] is True and v6_cell and v6["proper"])
            c["in_main_score_provisional"] = bool(core and c["V2_pass"] is not False and v6_cell)
            c["not_verified"] = [k for k, miss in (("V2", c["V2_pass"] is None), ("V6", not has6),
                                                   ("V6 proper", has6 and not v6["proper"])) if miss]
        rep[q] = R
    # 规格 §6：二阶场景位置、速度各占一半权重算一格（场景，T）；这里一格进主分数要求位置、速度两套判定都过（从严）
    qs = [q for q in ("pos", "vel") if q in rep]
    rep["cell_in_main_score"] = {T: bool(all(rep[q]["cells"][T]["in_main_score"] for q in qs)) for T in TIMES}
    rep["cell_in_main_score_provisional"] = {T: bool(all(rep[q]["cells"][T]["in_main_score_provisional"] for q in qs)) for T in TIMES}
    (ROOT / "report" / f"report_{args.main}{RED}.json").write_text(json.dumps(rep, indent=1, default=float))
    print(summary(rep))


def summary(rep):
    L = [f"== {rep['scene']} / {rep['enc']} / {rep['main']}{' (reduced)' if rep['reduced'] else ''}"]
    for q in ("pos", "vel"):
        if q not in rep:
            continue
        R = rep[q]; L.append(f"-- {q} (clipped starts {R['clipped_starts']})")
        for T, c in R["cells"].items():
            if c.get("unscorable"):
                L.append(f"T={T}: floor {c['mean_err']['floor']:.3g} oracle {c['mean_err']['true']:.3g} static {c['mean_err']['static']:.3g} "
                         f"power {c['power']:.2f} | no power, not scored"); continue
            L.append(f"T={T}: floor {c['mean_err']['floor']:.3g} oracle {c['mean_err']['true']:.3g} static {c['mean_err']['static']:.3g} "
                     f"power {c['power']:.2f} theta {c['theta']:.3f} CI {c['theta_ci'][0]:.3f},{c['theta_ci'][1]:.3f} res {c['resolution_dose']} "
                     f"theta_used {'-' if c['theta_used'] is None else format(c['theta_used'], '.3f')} | "
                     f"V2 {c['V2_pass']} med {[round(x, 3) for x in c['V2_median_curve']]} | V3 "
                     + " ".join(f"{k}:{v['estar']:.2f}{'' if v['fails_as_required'] else '(!)'}" for k, v in c["V3"].items())
                     + f" | main {c['in_main_score']} provisional {c['in_main_score_provisional']} not verified {c['not_verified']}")
        for T, c in R.get("coarse8", {}).items():
            L.append(f"coarse8 T={T}: floor coarse/fine {c['floor_ratio_coarse_over_fine']:.2f} power {c['power']:.2f} theta {c['theta']:.3f} shortcuts fail {c['V3_shortcuts_fail']}")
        if R["V5"]:
            L.append(f"V5 {json.dumps(R['V5'], default=float)}")
        L.append(f"V6 {json.dumps({k: v for k, v in R['V6'].items() if k != 'knn_cells'}, default=float, ensure_ascii=False)}")
        for key, cells in R.get("V4", {}).items():
            L.append(f"V4 {key}: " + " ".join(f"T{T} floor×{c['floor_ratio']:.2f} same {c['verdicts_same']} θ {c['theta_base']:.3f}/{c['theta_app']:.3f}" for T, c in cells.items()))
        if R.get("truestart"):
            L.append("truestart (diagnostic) " + json.dumps({T: (None if c is None else dict(true_err=round(c["true_err"], 3),
                                                                                           doses={k: round(v, 3) for k, v in c["per_dose_median"].items()}))
                                                            for T, c in R["truestart"].items()}))
        L.append("V7 " + json.dumps({T: {k: round(x, 2) for k, x in d.items() if k in ('floor', 'static', 'mean', 'linex', 'true', 'action_blind')} for T, d in R["V7"].items()}))
    L.append("cell (scene, T) in main score: " + json.dumps(rep.get("cell_in_main_score", {}))
             + " provisional: " + json.dumps(rep.get("cell_in_main_score_provisional", {})))
    return "\n".join(L)


main()

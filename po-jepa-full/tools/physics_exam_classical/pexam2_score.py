"""Physics-exam validation scoring for the classical-mechanics scenes, spec unified-plan/physics-exam/2026-12-15_physics-exam-spec.md
as corrected by §11 (2026-12-16, Jerry 01:14 UTC):
- every reference answer starts from the simulator's true state; e* = (e - e_floor)/(e_static - e_floor); range (V1) =
  (e_static - e_floor)/e_static >= 0.5; the read-start oracle is descriptive only (flag when e*_oracle > theta);
- theta = median e* of 16 fixed random directions at p = 15 % (all parameters at once, factor 1 + p*u_jk); resolution dose over
  the direction medians; V2 on the 16 direction curves (full dose grid only); single-parameter +-p laws are descriptive;
- V6 Kendall tau only on pairs the main reader can distinguish (|e*_a - e*_b| > 2 SE of the paired bootstrap); fewer than 10 such
  pairs -> tau not judged, only the verdict agreement (>= 90 %);
- main readouts (§11.4, §11.8): fine-grid Q-main, Q-cf (action counterfactual pair) and coarse-grid 8x8 Q-main (2x2 block mean of the
  16x16 features, own ridge reader; its second reader is a k-NN on the 2x2-pooled coarse LN features), each with its own theta,
  V1-V3, V6; native 12x12 is not available for these scenes; the step-wise readout reuses the fine Q-main references (no own
  validation). A cell's score (models only) is the equal-weight mean of the e* of every powered main readout, each clipped at 2.
Second-order scenes score position and velocity (secant velocity, audit E7) inside each readout; a readout enters a cell only if
both pass (strict reading). Reduced set: 30 test trajectories, directions at all four doses (so V2 is tested), no single-parameter
laws, qualitative = action-blind only; both admissions are reported. Push orientation is not scored (PEXAM2-1 #8).
usage: python pexam2_score.py --scene S --enc vjepa2 --main linear100 --knn knn100 --coarse coarse8_linear100 --sizes 25,50,100 --ntest 30 --reduced
"""
import argparse, json, os, re, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True); ap.add_argument("--enc", required=True)
ap.add_argument("--main", default="linear100"); ap.add_argument("--knn", default="knn100"); ap.add_argument("--coarse", default="coarse8_linear100")
ap.add_argument("--knnc", default="")             # §11.8：粗网格的第二读卷器；空 = 从 --knn 推（knn100 → knnc8_100）
ap.add_argument("--sizes", default="25,50,100"); ap.add_argument("--ntest", type=int, default=30); ap.add_argument("--reduced", action="store_true")
ap.add_argument("--apps", default="blue,checker"); ap.add_argument("--napp", type=int, default=50)
ap.add_argument("--prand", default=None, choices=("train", "combo", "extrap"), help="PEXAM5（规格 §13）：这一档的答卷")
args = ap.parse_args()
_HERE_REPO = Path(__file__).resolve().parents[2]                     # 仓库里的 tools/physics_exam_classical → po-jepa-full
REPO = os.environ.get("PEXAM_REPO", str(_HERE_REPO) if (_HERE_REPO / "src" / "po_jepa").is_dir() else "/home/user/pojepa/po-jepa-full")
sys.path.insert(0, f"{REPO}/src")
import numpy as np  # noqa: E402
from po_jepa import physics_exam as pe, physics_exam_classical as pc  # noqa: E402

_WORK = Path(os.environ.get("PEXAM_WORK", "/home/user/work/classical"))
# PEXAM5（规格 §13.2）：每档的答卷、报告在 <场景>-prand-<模式>/，读卷器（probes/）只在 prand=train 那一档
ROOT = _WORK / (args.scene if args.prand is None else f"{args.scene}-prand-{args.prand}") / args.enc
LIB_ROOT = _WORK / (args.scene if args.prand is None else f"{args.scene}-prand-train") / args.enc
NAME = args.scene
TIMES = pe.TIMES
SHORTCUTS = ("static", "mean", "linex", "action_blind")
QUAL = pc.QUALITATIVE[NAME]
B = pe.BOOT_REPS
RED = "_reduced" if args.reduced else ""
VEL_TARGET = "secant_v1"          # E7：与 pexam2_validate.VEL_TARGET 相同
PROTOCOL = "spec11_v3"            # 答卷按 §11 生成（pexam2_validate.cmd_answers；v2：新 λ 网格、λ 灵敏度读卷器、打靶多解计数）
CLIP = 2.                         # §11.4：每个 e* 进总分前截到 2
MIN_PAIRS = 10                    # §11.3：可分辨的对少于 10 对时 τ 不判


def load(tag, q, readout):
    """→ (误差字典 {答卷: [W, NT]}, 窗口所属轨迹 [W], 定律名, 定律元数据, 截断起点数)，没有这一量（push 的速度）时 None。
    readout = "main"：‖R − y‖；"cf"：‖Δ̂ − Δ‖，捷径和“不动”都是 Δ̂ = 0。"""
    d = np.load(ROOT / "answers" / f"{tag}.npz")
    if "protocol" not in d.files or str(d["protocol"]) != PROTOCOL:
        raise SystemExit(f"{tag}: answers are not spec §11 answers (rerun answers)")
    if NAME in pc.SECOND_ORDER and str(d["vel_target"]) != VEL_TARGET:
        raise SystemExit(f"{tag}: velocity target {str(d['vel_target'])!r}, expected {VEL_TARGET!r} (rerun answers)")
    v = "" if q == "pos" else "v"
    laws = [str(x) for x in d["laws"]]
    meta = dict(param=[str(x) for x in d["law_param"]], dose=[float(x) for x in d["law_dose"]])
    if d[f"{v}truth"].shape[-1] == 0:
        return None
    if readout == "main":
        truth = d[f"{v}truth"]
        err = lambda r: np.linalg.norm(r-truth, axis=-1)
        E = {k: err(d[f"{v}read_{k}"]) for k in ("floor", "static", "mean", "linex")}
        for i, n in enumerate(laws):
            E[n] = err(d[f"{v}law_read"][:, i])
        E["oracle"] = err(d[f"{v}oracle_read"])
        names = laws
    else:
        truth = d[f"cf_{v}truth"]
        err = lambda r: np.linalg.norm(r-truth, axis=-1)
        zero = np.linalg.norm(truth, axis=-1)
        E = {"floor": err(d[f"cf_{v}floor"]), "static": zero, "mean": zero, "linex": zero, "true": err(d[f"cf_{v}floor"]),
             "oracle": err(d[f"cf_{v}oracle"])}
        names = ["true"]+[str(x) for x in d["cf_laws"]]
        for i, n in enumerate(d["cf_laws"]):
            E[str(n)] = err(d[f"cf_{v}law_read"][:, i])
        meta = dict(param=[meta["param"][laws.index(n)] for n in names], dose=[meta["dose"][laws.index(n)] for n in names])
    return E, d["wins"][:, 0], names, meta, int(d["clipped"])


def estar_all(E, idx, t):
    """§11.1：e* = (ē − ē_f)/(ē_static − ē_f)。分母 ≤ 0 或不有限时无量程：e* 全记 nan。→ (e* 字典, 平均误差字典)。"""
    m = {k: float(v[idx, t].mean()) for k, v in E.items()}
    den = m["static"]-m["floor"]
    if not (np.isfinite(den) and den > 0):
        return {k: float("nan") for k in m}, m
    return {k: (x-m["floor"])/den for k, x in m.items()}, m


def dir_names(names, p):
    return [n for n in names if n.startswith("dir") and n.endswith(f"@{p*100:g}%")]


def dir_doses(names):
    return sorted({float(n.split("@")[1][:-1])/100 for n in names if n.startswith("dir")})


def analyse(E, groups, names, meta):
    W = len(groups); idx0 = np.arange(W)
    boots = list(pe.cluster_indices(groups, B, pe.BOOT_SEED))
    doses = dir_doses(names)
    n15 = dir_names(names, pe.THRESHOLD_DOSE)
    singles = [(n, meta["param"][i], meta["dose"][i]) for i, n in enumerate(names) if meta["param"][i]]
    cells = {}
    for ti, T in enumerate(TIMES):
        est, m = estar_all(E, idx0, ti)
        pw = (m["static"]-m["floor"])/m["static"] if m["static"] > 0 else float("nan")
        c = dict(T=T, mean_err={k: m[k] for k in ("floor", "static", "oracle")}, power=pw, estar=dict(est))
        c["V1_power"] = bool(np.isfinite(pw) and pw >= .5)
        if not c["V1_power"]:                       # 无功效：不算 θ、V2、V3，这一格这个读数不进主分数（§11.1、§8 V1）
            c.update(theta=float("nan"), theta_ci=[float("nan")]*2, V1_theta_resolved=False, resolution_dose=None, theta_used=None,
                     theta_used_ci=None, V2_pass=None, V2_median_curve=[], V3={}, V3_shortcuts_fail=False, unscorable=True,
                     oracle_fails_line=None, single_param={}, boot=None)
            cells[T] = c
            continue
        bs = [estar_all(E, b, ti)[0] for b in boots]
        med_b = lambda nm: np.array([np.median([b[n] for n in nm]) for b in bs])
        theta = float(np.median([est[n] for n in n15])); th_b = med_b(n15)
        c.update(theta=theta, theta_ci=[float(np.nanpercentile(th_b, 2.5)), float(np.nanpercentile(th_b, 97.5))])
        c["V1_theta_resolved"] = bool(c["theta_ci"][0] > 0)
        # §11.2：区间下界不 > 0 时，分辨率 = 方向中位数区间下界 > 0 的最小 p，θ 换成该 p 的中位数（V3 和过线都用它）
        # （15% 本身可分辨时 θ 就是 15% 的中位数，不往更小的剂量换——DW/AD 重验线程 12-16 指出）
        res, th_used_b = None, None
        if c["V1_theta_resolved"]:
            res, th_used_b, c["theta_used"] = pe.THRESHOLD_DOSE, th_b, theta
        else:
            for p in doses:
                nm = dir_names(names, p); bb = med_b(nm)
                if np.nanpercentile(bb, 2.5) > 0:
                    res, th_used_b = p, bb
                    c["theta_used"] = float(np.median([est[n] for n in nm]))
                    break
        if res is None:
            c["theta_used"] = None
        c["resolution_dose"] = res
        c["theta_used_ci"] = None if res is None else [float(np.nanpercentile(th_used_b, 2.5)), float(np.nanpercentile(th_used_b, 97.5))]
        # 读出起点的 oracle（§11.1 描述性）：e*_oracle > θ 时标“读出起点也过不了线”
        c["oracle_fails_line"] = None if c["theta_used"] is None else bool(est["oracle"] > c["theta_used"])
        # 单参数 ±p（§11.2 描述性）：每个（参数，方向）的 e* 和“错多少才被测出来”（区间下界 > 0 的最小 p）
        sp = {}
        for n, par, dose in singles:
            key = f"{par}{'+' if dose > 0 else '-'}"
            lo = float(np.nanpercentile([b[n] for b in bs], 2.5))
            e_ = sp.setdefault(key, dict(estar={}, detected_at=None))
            e_["estar"][f"{abs(dose)*100:g}%"] = est[n]
            if lo > 0 and (e_["detected_at"] is None or abs(dose) < e_["detected_at"]):
                e_["detected_at"] = abs(dose)
        c["single_param"] = sp
        # V2（§11.2）：16 条方向曲线 e*(p)，p = 0（感知底，e* ≡ 0）、5、15、30、50%；只有完整剂量格时测
        med = [0.]+[float(np.median([est[n] for n in dir_names(names, p)])) for p in doses]
        c["V2_median_curve"] = med; c["V2_doses"] = doses
        if len(doses) == len(pe.DOSES):
            ok = 0
            for j in range(pc.DIRECTIONS):
                seq = ["floor"]+[f"dir{j:02d}@{p*100:g}%" for p in doses]
                ok += all(est[b_]-est[a] >= -2*float(np.nanstd([bb[b_]-bb[a] for bb in bs])) for a, b_ in zip(seq, seq[1:]))
            c["V2_frac_monotone"] = ok/pc.DIRECTIONS
            c["V2_pass"] = bool(ok/pc.DIRECTIONS >= .8 and all(b_ > a for a, b_ in zip(med, med[1:])))
        else:
            c["V2_pass"] = None                                   # 缩减集：没有完整剂量格，V2 未测（§8.3）
        ref_b = th_b if th_used_b is None else th_used_b
        v3 = {}
        for n in [k for k in SHORTCUTS if k in E]+[k for k in QUAL if k in E and k not in SHORTCUTS]:
            dd = np.array([b[n] for b in bs])-ref_b
            v3[n] = dict(estar=est[n], minus_theta_lo=float(np.nanpercentile(dd, 2.5)), fails_as_required=bool(np.nanpercentile(dd, 2.5) > 0))
        c["V3"] = v3
        c["V3_shortcuts_fail"] = bool(all(v3[n]["fails_as_required"] for n in SHORTCUTS if n in v3))
        c["unscorable"] = False
        c["boot"] = bs                                           # V6 的可分辨对用（写报告前删掉）
        cells[T] = c
    return cells


def ordering_keys(cell, names):
    """§11.3：参与排序的答卷——感知底（真起点 + 真定律，e* = 0）、读出起点的 oracle、随机方向定律在 15/30/50%、定性错误、
    四种捷径；每份答卷单独进排序（PEXAM2-1 #7）。"""
    keys = ["floor", "oracle"]+[n for p in (.15, .30, .50) for n in dir_names(names, p)]
    keys += [k for k in QUAL if k not in keys]+[k for k in SHORTCUTS if k not in keys]
    return [k for k in keys if k in cell["estar"]]


def tau_distinguishable(a, b, keys):
    """§11.3：只在主读卷器 a 能分辨的对上算 τ_d =（一致 − 不一致）/ 可分辨的对数；第二读卷器 b 下打平记 0。
    可分辨 ⇔ |e*_a,i − e*_a,j| > 2 × 配对重采样标准差。→ (τ_d 或 nan, 可分辨对数)。"""
    ea = a["estar"]; eb = b["estar"]; bs = a["boot"]
    s = n = 0
    for i in range(len(keys)):
        for j in range(i+1, len(keys)):
            ki, kj = keys[i], keys[j]
            se = float(np.nanstd([x[ki]-x[kj] for x in bs]))
            if not abs(ea[ki]-ea[kj]) > 2*se:
                continue
            n += 1; s += np.sign(ea[ki]-ea[kj])*np.sign(eb[ki]-eb[kj])
    return (s/n if n >= MIN_PAIRS else float("nan")), n


def saturation(q, tag):
    """V5（§3.3）：各库大小的线性探针在同一批测试真实未来特征上的感知底，逐 T 报。饱和 = 最后一次翻倍每个 T 的比值都 ≥ 0.95。"""
    if args.prand in ("combo", "extrap"):
        return dict(saturated=None, note="规格 §13.2：V5 只在 ID 档（prand=train）上做")
    sys.argv = [sys.argv[0], "--scene", NAME, "--enc", args.enc, *(["--prand", args.prand] if args.prand else []), "fit"]   # PEXAM5：同一档的数据和特征
    import importlib.util
    spec = importlib.util.spec_from_file_location("pv", str(Path(__file__).parent / "pexam2_validate.py"))
    pv = importlib.util.module_from_spec(spec); spec.loader.exec_module(pv)
    d = np.load(ROOT / "answers" / f"{tag}.npz"); wins = d["wins"]; truth = d["truth" if q == "pos" else "vtruth"]
    ids = sorted({int(t) for t in wins[:, 0]})
    real = {t: pv.load_feat("test", t)[0] for t in ids}
    out, missing = {}, []
    for n in [int(s_) for s_ in args.sizes.split(",")]:
        f = LIB_ROOT / "probes" / (f"linear{n}.npz" if q == "pos" else f"linear{n}_vel.npz")
        if not f.exists():
            missing.append(n); continue
        if q == "vel":
            pv.check_vel_target([f"linear{n}"])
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


def v4(q):
    """V4（§8.2）：换外观的答卷（--app，读卷器用带换外观帧的库）对默认外观同一批窗口（只做 Q-main）。"""
    out = {}
    for app in [a for a in args.apps.split(",") if a]:
        for f in sorted((ROOT / "answers").glob(f"*_from_*_{app}{RED}_n{args.napp}.npz")):
            pr = f.name.split("_from_")[0]
            base = ROOT / "answers" / f"{pr}_from_{pr}{RED}_n{args.ntest}.npz"
            if not base.exists():
                continue
            ga = load(f.stem, q, "main"); gb = load(base.stem, q, "main")
            sub = np.flatnonzero(np.isin(gb[1], np.unique(ga[1])))
            Eb = {k: v[sub] for k, v in gb[0].items() if k in ga[0]}
            a_, b_ = analyse(Eb, gb[1][sub], gb[2], gb[3]), analyse(ga[0], ga[1], ga[2], ga[3])
            out[f"{pr}/{app}"] = {T: dict(floor_ratio=b_[T]["mean_err"]["floor"]/a_[T]["mean_err"]["floor"], power_base=a_[T]["power"],
                                          power_app=b_[T]["power"], theta_base=a_[T]["theta"], theta_app=b_[T]["theta"],
                                          V2_tested=a_[T]["V2_pass"] is not None,
                                          verdicts_same=bool(all(a_[T][k] == b_[T][k] for k in VERDICTS))) for T in TIMES}
    return out


VERDICTS = ("V1_power", "V1_theta_resolved", "V2_pass", "V3_shortcuts_fail")


V8_VERSION = 4                    # 与 pexam2_validate.V8_VERSION 相同；旧版 V8 报告（校准不到位也判过、旧 λ 网格、整体校准）不认


def v8_cells(reader, q, tag=None):
    """E5 / V8（Codex PEXAM2-2 #1）：读卷器 reader 在量 q 上逐 T 的判定 {T: True/False}；没有 V8 报告、版本不对、读卷器权重
    指纹和现在的文件不一致，或 V8 的窗口与答卷 tag 的窗口不一致时 None（按缺失处理）。"""
    import hashlib
    f = ROOT / "report" / f"v8_{reader}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if d.get("version") != V8_VERSION or q not in d.get("pass_by_T", {}):
        return None
    for name, h in d.get("reader_sha256", {}).items():
        p = LIB_ROOT / "probes" / name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            return None
    if not d.get("reader_sha256"):
        return None
    if tag is not None:
        a = np.load(ROOT / "answers" / f"{tag}.npz")
        if [list(map(int, w)) for w in a["wins"]] != d.get("window_list"):
            return None
        # Codex PEXAM2-3 #3：答卷生成时的读卷器权重 = V8 测的权重（同名读卷器重拟合后，旧答卷不能借新 V8 放行）
        if "reader_sha256" not in a.files or str(a["reader"]) != reader or json.loads(str(a["reader_sha256"])) != d["reader_sha256"]:
            return None
    return {T: bool(x) for T, x in zip(TIMES, d["pass_by_T"][q])}


def readout_report(tag, q, readout, second):
    """readout：main（细网格 Q-main）、cf（Q-cf）、coarse8（粗网格 8×8 的 Q-main，§11.8）。tag：主读卷器的答卷文件；second：
    同一批答卷上第二读卷器的文件（V6）。"""
    mode = "cf" if readout == "cf" else "main"
    got = load(tag, q, mode)
    if got is None:
        return None
    E, groups, names, meta, clipped = got
    R = dict(clipped_starts=clipped, cells=analyse(E, groups, names, meta))
    d = np.load(ROOT / "answers" / f"{tag}.npz")
    for k in ("shoot_fallback", "shoot_ambiguous"):       # E7 打靶：退回初值 / 多解的起点数（描述，不判卷；Codex PEXAM2-2 #3）
        R[k] = int(d[k]) if k in d.files else None
    try:                                     # V6：第二读卷器读同一批答卷（§11 下答卷与读卷器无关，只有 oracle 各读各的起点）
        gk = load(second, q, mode)
        ck = analyse(gk[0], gk[1], gk[2], gk[3])
        agree, taus, npairs, cell_same = [], {}, {}, {}
        for T in TIMES:
            a, b = R["cells"][T], ck[T]
            same = [a[k] == b[k] for k in VERDICTS if a[k] is not None]
            agree += same; cell_same[T] = bool(all(same))
            if a["V1_power"] and b["V1_power"]:
                taus[T], npairs[T] = tau_distinguishable(a, b, ordering_keys(a, names))
            else:
                taus[T], npairs[T] = float("nan"), 0
        judged = [t for t in taus.values() if np.isfinite(t)]
        R["V6"] = dict(proper=True, agree_frac=float(np.mean(agree)) if agree else float("nan"), kendall_d=taus, distinguishable_pairs=npairs,
                       tau_note=f"τ_d 只在可分辨的对上算；少于 {MIN_PAIRS} 对的 T 不判（§11.3）",
                       pass_=bool(agree and np.mean(agree) >= .9 and all(t >= .8 for t in judged)), cell_verdicts_same=cell_same,
                       knn_cells={T: {k: ck[T][k] for k in ("power", "theta", "theta_ci", "theta_used", *VERDICTS)} for T in TIMES})
    except FileNotFoundError as e:
        R["V6"] = dict(missing=str(e))
    if readout == "coarse8":                 # 粗细感知底比（§11.8 作描述）
        fine = load(f"{args.main}_from_{args.main}{RED}_n{args.ntest}", q, "main")[0]["floor"]
        R["floor_ratio_coarse_over_fine"] = {T: float(R["cells"][T]["mean_err"]["floor"]/fine[:, ti].mean()) for ti, T in enumerate(TIMES)}
    if readout == "main":
        R["V5"] = saturation(q, tag)
        R["V4"] = v4(q)
        d = np.load(ROOT / "answers" / f"{tag}.npz"); laws = [str(x) for x in d["laws"]]
        NN = {k: d[f"nn_{k}"] for k in ("floor", "static", "mean", "linex")}
        NN.update({n: d["law_nn"][:, i] for i, n in enumerate(laws)}); NN["oracle"] = d["oracle_nn"]
        R["V7"] = {T: {k: float(NN[k][:, ti].mean()/NN["floor"][:, ti].mean()) for k in NN} for ti, T in enumerate(TIMES)}
    # 准入（PEXAM2-1 #6）：未测、缺失的检验不能自动放行正式准入。
    #   in_main_score（正式）：V1 量程 + θ 有定义 + V2 测了且过 + V3 + V6 整体过且这一格判定相同
    #   in_main_score_provisional（初步，缩减集用）：V2 未测可以，V6 必须存在、整体过、这一格判定相同
    #   V8（E5，Codex PEXAM2-2 #1）：这个读数所用读卷器在这一格（量、T）上的 V8 必须有且通过，两种准入都要
    v6 = R["V6"]; has6 = "pass_" in v6
    v8 = v8_cells(tag.split("_from_")[0], q, tag)
    R["V8_by_T"] = v8
    for T in TIMES:
        c = R["cells"][T]
        core = bool(c["V1_power"] and c["theta_used"] is not None and c["V3_shortcuts_fail"])
        v6_cell = bool(has6 and v6["pass_"] and v6["cell_verdicts_same"][T])
        v8_cell = bool(v8 is not None and v8[T])
        c["V8_pass"] = None if v8 is None else v8[T]
        c["in_main_score"] = bool(core and c["V2_pass"] is True and v6_cell and v8_cell)
        c["in_main_score_provisional"] = bool(core and c["V2_pass"] is not False and v6_cell and v8_cell)
        c["not_verified"] = [k for k, miss in (("V2", c["V2_pass"] is None), ("V6", not has6), ("V8", v8 is None)) if miss]
        c.pop("boot", None)
    return R


def lambda_sensitivity(src, qs):
    """λ 灵敏度（描述，ChatGPT 评审第 8 条）：同一批答卷上交叉验证分不出来的 λ 范围两端的岭读卷器（<读卷器>lo / hi，见
    pexam2_validate.SENS_TOL）
    重算每格的量程、θ、θ_used、V3 和核心判定（V1 量程 + θ_used 有定义 + V3），与主读卷器比。主读卷器是 nz 时，比的是同库
    无噪选 λ 的 linear<n> 的范围两端。"""
    out = {}
    for ro, (tag, _) in src.items():
        if ro == "cf":
            continue
        base_r = tag.split("_from_")[0]; rest = tag[len(base_r):]
        clean = re.sub(r"nz$", "", base_r)
        out[ro] = {}
        for q in qs:
            got = load(tag, q, "main")
            if got is None:
                continue
            base = analyse(*got[:4])
            cur = {}
            for t in ("lo", "hi"):
                try:
                    g = load(f"{clean}{t}{rest}", q, "main")
                except FileNotFoundError:
                    continue
                c2 = analyse(*g[:4])
                core = lambda c: bool(c["V1_power"] and c.get("theta_used") is not None and c.get("V3_shortcuts_fail"))
                cur[t] = {T: dict(power=c2[T]["power"], theta=c2[T].get("theta"), theta_used=c2[T].get("theta_used"),
                                  theta_used_base=base[T].get("theta_used"), core=core(c2[T]), core_base=core(base[T]),
                                  same_core=core(c2[T]) == core(base[T])) for T in TIMES}
            out[ro][q] = cur
    return out


def main():
    rep = dict(scene=NAME, enc=args.enc, main=args.main, reduced=args.reduced, ntest=args.ntest, protocol="spec §11 (2026-12-16)",
               directions=pc.directions(NAME).tolist(), law_params=list(pc.LAW_PARAMS[NAME]),
               fit_log=json.loads((LIB_ROOT / "probes" / "fit_log.json").read_text()))
    tag = f"{args.main}_from_{args.main}{RED}_n{args.ntest}"
    qs = ("pos", "vel") if NAME in pc.SECOND_ORDER else ("pos",)     # push 的朝向不判分（PEXAM2-1 #8）
    knnc = args.knnc or args.knn.replace("knn", "knnc8_")
    src = dict(main=(tag, f"{args.knn}_from_{args.main}{RED}_n{args.ntest}"), cf=(tag, f"{args.knn}_from_{args.main}{RED}_n{args.ntest}"),
               coarse8=(f"{args.coarse}_from_{args.main}{RED}_n{args.ntest}", f"{knnc}_from_{args.main}{RED}_n{args.ntest}"))
    if args.coarse == "none":
        src.pop("coarse8")
    rep["readouts"] = list(src); rep["Q"] = {}
    for readout, (t_, sec) in src.items():
        rep["Q"][readout] = {q: r for q in qs if (r := readout_report(t_, q, readout, sec)) is not None}
    # 一个读数在（场景，T）上进主分数 ⇔ 它的每个量（二阶：位置和速度）都进（从严）；一格进主分数 ⇔ 至少一个主读数进（§11.4）
    for kind in ("in_main_score", "in_main_score_provisional"):
        per = {ro: {T: bool(all(rep["Q"][ro][q]["cells"][T][kind] for q in rep["Q"][ro])) for T in TIMES} for ro in rep["readouts"]}
        rep[f"readout_{kind}"] = per
        rep[f"cell_{kind}"] = {T: [ro for ro in rep["readouts"] if per[ro][T]] for T in TIMES}
    rep["lambda_sensitivity"] = lambda_sensitivity(src, qs)
    for key, f in (("V8", ROOT / "report" / f"v8_{args.main}.json"), ("V8_coarse8", ROOT / "report" / f"v8_{args.coarse}.json"), ("library", LIB_ROOT / "report" / "library_frozen.json"),
                   ("reader_choice", LIB_ROOT / "report" / "reader_choice.json")):     # PEXAM5（§13.2）：库和读卷器选择只在 ID 档定，三档共用
        if f.exists():
            d = json.loads(f.read_text())
            if key.startswith("V8"):
                d = dict(pass_=d["pass"], fail_by_noise=d["fail_by_noise"], primary=d["primary"], limit=d["limit"], version=d.get("version"),
                         rise_primary={k: v["rise"] for k, v in d["noise"].items() if k.endswith(f"_{d['primary']}")},
                         structured_rise_primary={k: v[str(d["primary"])]["rise"] for k, v in d.get("structured", {}).items()},
                         structured_gain_vs_iso={k: v["gain_vs_iso_primary"] for k, v in d.get("structured", {}).items()})
            rep[key] = d
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / f"report_{args.main}{RED}.json").write_text(json.dumps(rep, indent=1, default=float))
    print(summary(rep))


def summary(rep):
    L = [f"== {rep['scene']} / {rep['enc']} / {rep['main']}{' (reduced)' if rep['reduced'] else ''} / {rep['protocol']}"]
    for ro in rep["readouts"]:
        for q, R in rep["Q"][ro].items():
            L.append(f"-- Q-{ro} {q} (clipped oracle starts {R['clipped_starts']}, shooting fallback {R.get('shoot_fallback')}, ambiguous {R.get('shoot_ambiguous')})")
            for T, c in R["cells"].items():
                head = f"T={T}: floor {c['mean_err']['floor']:.3g} static {c['mean_err']['static']:.3g} power {c['power']:.2f}"
                if c.get("unscorable"):
                    L.append(head+" | no power, not scored"); continue
                L.append(head+f" theta {c['theta']:.3f} CI {c['theta_ci'][0]:.3f},{c['theta_ci'][1]:.3f} res {c['resolution_dose']} "
                         f"theta_used {'-' if c['theta_used'] is None else format(c['theta_used'], '.3f')} oracle e* {c['estar']['oracle']:.3f}"
                         f"{' (read start fails line)' if c['oracle_fails_line'] else ''} | V2 {c['V2_pass']} med {[round(x, 3) for x in c['V2_median_curve']]} | V3 "
                         + " ".join(f"{k}:{v['estar']:.2f}{'' if v['fails_as_required'] else '(!)'}" for k, v in c["V3"].items())
                         + f" | V8 {c['V8_pass']} | main {c['in_main_score']} provisional {c['in_main_score_provisional']} not verified {c['not_verified']}")
                L.append("   single-param (descriptive) " + " ".join(f"{k}:" + ",".join(f"{d}={x:.3f}" for d, x in v["estar"].items()) + f"/det {v['detected_at']}" for k, v in c["single_param"].items()))
            L.append(f"   V6 {json.dumps({k: v for k, v in R['V6'].items() if k != 'knn_cells'}, default=float, ensure_ascii=False)}")
            if "floor_ratio_coarse_over_fine" in R:
                L.append("   floor coarse/fine " + json.dumps({T: round(x, 2) for T, x in R["floor_ratio_coarse_over_fine"].items()}))
            if ro == "main":
                if R.get("V5"):
                    L.append(f"   V5 {json.dumps({k: v for k, v in R['V5'].items() if k != 'curve'}, default=float)}")
                for key, cells in R.get("V4", {}).items():
                    L.append(f"   V4 {key}: " + " ".join(f"T{T} floor×{c['floor_ratio']:.2f} same {c['verdicts_same']}" for T, c in cells.items()))
                L.append("   V7 " + json.dumps({T: {k: round(x, 2) for k, x in d.items() if k in ('static', 'mean', 'linex', 'oracle', 'action_blind')}
                                                 for T, d in R["V7"].items()}))
    for ro, qd in rep.get("lambda_sensitivity", {}).items():
        for q, vd in qd.items():
            for t, cells in vd.items():
                L.append(f"lambda {t} {ro} {q}: " + " ".join(
                    f"T{T} θu {'-' if c['theta_used'] is None else round(c['theta_used'], 3)}/{'-' if c['theta_used_base'] is None else round(c['theta_used_base'], 3)}"
                    f"{'' if c['same_core'] else ' (verdict changes)'}" for T, c in cells.items()))
    for key in ("V8", "V8_coarse8", "library", "reader_choice"):
        if key in rep:
            L.append(f"{key} " + json.dumps(rep[key], default=lambda x: round(float(x), 3)))
    L.append("readouts in main score (formal): " + json.dumps(rep["cell_in_main_score"])
             + " provisional: " + json.dumps(rep["cell_in_main_score_provisional"]))
    return "\n".join(L)


if __name__ == "__main__":
    main()

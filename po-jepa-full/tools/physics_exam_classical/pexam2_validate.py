"""Physics-exam validation on the remaining classical-mechanics scenes (prototype; spec
unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §8, same rules as the DW/AD validation in ../scripts/pexam_validate.py).
Uses only the simulator, the renderer and a frozen encoder; never touches any model.
Reference answers come from the repository module po_jepa.physics_exam_classical (branch seg/PEXAM2-classical-scenes).

Data: the classical9 base dataset of each scene with the 2000-trajectory split (train 0-1599, validation 1600-1799, test 1800-1999;
audit D5: the 500-split test ids 450-499 lie inside any 2000-trajectory training segment).
Probe library = validation segment first, then training trajectories with the smallest ids (spec §3.3).
Second-order velocity target = the secant (x_t - x_{t-1})/dt that the two-frame tubelet sees (audit E7); the reference answers'
start state recovers the instantaneous velocity by one-tick shooting under the true law (physics_exam_classical.start_state_secant).
Second-order scenes are encoded with the two-frame tubelet (tubelet=pair: frames t-1, t); first-order scenes single frame (dup).

usage (WORK defaults to /home/user/work/classical, REPO to /home/user/pojepa/po-jepa-full):
  python pexam2_validate.py --scene S --enc vjepa2 encode --split lib --n 100
  python pexam2_validate.py --scene S --enc vjepa2 encode --split test --n 30
  python pexam2_validate.py --scene S --enc vjepa2 fit --sizes 25,50,100
  python pexam2_validate.py --scene S --enc vjepa2 answers --probe linear100 --reduced --ntest 30 [--also knn100]
"""
import argparse, json, os, re, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--enc", required=True, choices=("dinov2s", "vjepa2", "vjepa21"))
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--app", default="base", choices=("base", "blue", "checker"))     # 规格 §8.2 V4：换颜色、换背景
ap.add_argument("--prand", default=None, choices=("train", "combo", "extrap"),
                help="PEXAM5（规格 §13）：在 <场景>~prand=<模式> 上考；读卷器只在 prand=train 的拟合库上拟合，三档共用")
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("encode"); p.add_argument("--split", choices=("lib", "test"), required=True); p.add_argument("--n", type=int, required=True)
p.add_argument("--chunk", type=int, default=16)
p = sub.add_parser("fit"); p.add_argument("--sizes", default="25,50,100"); p.add_argument("--tokens", type=int, default=16)
p.add_argument("--apps", default=""); p.add_argument("--napp", type=int, default=50); p.add_argument("--nbase", type=int, default=0)
p = sub.add_parser("answers"); p.add_argument("--probe", required=True); p.add_argument("--reduced", action="store_true")
p.add_argument("--ntest", type=int, default=30); p.add_argument("--also", default=""); p.add_argument("--chunk", type=int, default=16)
p = sub.add_parser("dphys"); p.add_argument("--probe", required=True); p.add_argument("--reduced", action="store_true")
p.add_argument("--ntest", type=int, default=30)
p = sub.add_parser("v8"); p.add_argument("--probe", required=True); p.add_argument("--ntest", type=int, default=30)
p.add_argument("--covn", type=int, default=0)            # E5：估计 token 协方差用的默认外观条数；0 = 读卷器的整个拟合库
p = sub.add_parser("v5lib"); p.add_argument("--sizes", required=True); p.add_argument("--ntest", type=int, default=30)
p = sub.add_parser("fitnz"); p.add_argument("--n", type=int, required=True); p.add_argument("--tokens", type=int, default=16)
p.add_argument("--from-v8", required=True)               # E5：V8 报告（给出噪声量级和哪种噪声没过）
args = ap.parse_args()

_HERE_REPO = Path(__file__).resolve().parents[2]                     # 仓库里的 tools/physics_exam_classical → po-jepa-full
REPO = os.environ.get("PEXAM_REPO", str(_HERE_REPO) if (_HERE_REPO / "src" / "po_jepa").is_dir() else "/home/user/pojepa/po-jepa-full")
sys.path.insert(0, f"{REPO}/src")
sys.path.insert(0, str(Path(__file__).parent))
from po_jepa import physics_exam_classical as pc  # noqa: E402
APPS = {"base": "", "blue": "color=blue", "checker": "background=checker"}


def dataset_string(scene, app):
    """验卷数据集（classical9 的基础数据集）加上换外观的调节项（不改物理、动作和随机流）。"""
    from po_jepa import variants
    head, count = pc.scene_string(scene, args.prand).rsplit(":", 1)
    system, _, knobs = head.partition("~")
    knobs = ",".join(x for x in (knobs, APPS[app]) if x)
    v = variants.format(system, variants.parse(system, knobs))
    return f"{system}~{v}:{count}" if v else f"{system}:{count}"


os.environ["PO_JEPA_DATASET"] = dataset_string(args.scene, args.app)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from po_jepa import datasets, physics_exam as pe, systems, tubelet_probe, variants  # noqa: E402
from po_jepa.runtime import state_readout  # noqa: E402

datasets._set_for_tests(datasets.parse(dataset_string(args.scene, args.app)))     # po_jepa was imported before the env var was set
torch.set_num_threads(args.threads)
NAME = args.scene
S = systems.get(NAME)
SPEC = datasets.active()
V = SPEC.knobs
PARAMS = dict(V.params)
SECOND = NAME in pc.SECOND_ORDER
PAIR = SECOND and args.enc in ("vjepa2", "vjepa21")            # DINOv2 is single-frame: second-order scenes then have no velocity in the features
_WORK = Path(os.environ.get("PEXAM_WORK", "/home/user/work/classical"))
# PEXAM5（规格 §13.2）：prand 时每档自己的测试特征、答卷、报告在 <场景>-prand-<模式>/，读卷器和拟合库只在 prand=train 那一档
ROOT = _WORK / (NAME if args.prand is None else f"{NAME}-prand-{args.prand}") / args.enc
LIB_ROOT = _WORK / (NAME if args.prand is None else f"{NAME}-prand-train") / args.enc
PROBES = LIB_ROOT / "probes"
if args.prand in ("combo", "extrap") and (args.cmd in ("fit", "fitnz", "v5lib") or (args.cmd == "encode" and args.split == "lib")):
    raise SystemExit("规格 §13.2：读卷器只在 prand=train 的拟合库上拟合（用 --prand train）；combo、extrap 只编测试段")
SUFFIX = "" if args.app == "base" else f"_{args.app}"
LIB_IDS = list(SPEC.split_range("validation"))+list(SPEC.split_range("train"))
TEST_IDS = list(SPEC.split_range("test"))
TIMES = pe.TIMES
for d in (f"feat/test{SUFFIX}", "answers", "report"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
for d in (f"feat/lib{SUFFIX}", "probes"):
    (LIB_ROOT / d).mkdir(parents=True, exist_ok=True)


def feat_root(split):
    """拟合库（lib*）的特征在 LIB_ROOT，测试段（test*）的在本档的 ROOT（PEXAM5）。"""
    return ROOT if split.startswith("test") else LIB_ROOT


VEL_TARGET = "secant_v1"          # E7：速度探针目标 = 位置目标的差商（两帧编码看到的），不是瞬时导数；旧探针、旧答卷没有这个标记
# 岭回归 λ 的搜索范围（12-16 ChatGPT 评审第 8 条：旧网格 10^−7…10^2 上选中的 λ 落在下界）：考卷读卷器用 10^−12…10^4，
# 步长 0.5（相对 tr(K̃)/n）。旧网格拟合的读卷器在 fit_log 里没有 lambda_grid 标记，一律重拟合，不能混用。
EXAM_LAMBDA_EXPONENTS = tuple(np.arange(-12., 4.01, .5))
LAMBDA_GRID = "exam_v2"
# λ 灵敏度（描述）：主库的岭读卷器另存两个版本 <名>lo、<名>hi，λ 取交叉验证 R² 与最优相差不到 SENS_TOL 的网格点里最小、最大的
# 那个（“交叉验证分不出来的 λ 范围”的两端）。冒烟实测：n ≪ 特征维时 R² 从 10^−12 到 10^−5 平到 1e−6 以内，选中的 λ 落在
# 下界只是平台，λ×10^±1 看不出东西，所以看平台两端。
SENS_TOL = .01
SENS_TAGS = ("lo", "hi")


def frames_states(tid):
    """→ (隐藏状态 [33,D]（tick 0…32）, 画面 [34,256,256,3]（tick −1…32；一阶场景第 0 帧是 tick 0 的复制，不用）, tick −1 的状态
    （二阶场景；一阶场景 None）)。"""
    if SECOND:
        st, fr = S.frames_with_prev(tid)
        return st[1:], fr, st[0]
    st, fr = S.frames(tid)
    return st, np.concatenate((fr[:1], fr)), None


def prev_state(tid):
    """二阶场景 tick −1 的状态（数据集的零动作预跑之前那一刻；等于 frames_with_prev 的第 0 个状态，不渲染）。"""
    assert not SPEC.knobs.resampled()
    impl, _, v = S._impl(tid)
    return impl.start(tid, variants.trajectory_params(NAME, v, tid))[0]       # PEXAM5：这条轨迹的参数


ENC = None


def encoder():
    global ENC
    if ENC is None:
        import encoders
        ENC = encoders.load(args.enc, args.threads)[0]
    return ENC


def encode_ticks(fr34, ticks, chunk=16):
    """真实画面（tick −1…32 的 34 帧）在 ticks 上的特征 [len,256,E] float32（两帧编码时 tubelet = (t−1, t)）。"""
    enc = encoder(); out = []
    for i in range(0, len(ticks), chunk):
        t = np.asarray(ticks[i:i+chunk])
        out.append(enc(fr34[t+1], fr34[t]) if PAIR else enc(fr34[t+1]))
    return np.concatenate(out).astype(np.float32)


def encode_pairs(cur, prev, chunk=16):
    enc = encoder(); out = []
    for i in range(0, len(cur), chunk):
        out.append(enc(cur[i:i+chunk], prev[i:i+chunk]) if PAIR else enc(cur[i:i+chunk]))
    return np.concatenate(out).astype(np.float32)


def targets(states):
    return state_readout.targets(NAME, states, PARAMS)


def vtargets(states, prev=None):
    """push：朝向 (cos θ, sin θ)；二阶场景：差商速度（E7），states 是 tick 0…n−1，prev 是 tick −1 的状态；一阶场景 None。"""
    if NAME == "push":
        return pc.orientation_target(states)
    if SECOND:
        return pc.secant_velocity(NAME, V, states, prev)
    return None


def window_params(wins):
    """PEXAM5：每个窗口这条轨迹的参数（PRAND 表的顺序）和 prand_meta 分层标记（combo:a+b / extrap:a / 空）。"""
    names = tuple(variants.PRAND[NAME]) if V.prand else ()
    vals = np.array([[variants.trajectory_params(NAME, V, t)[n] for n in names] for t, _ in wins], dtype=np.float64).reshape(len(wins), len(names))
    meta = []
    for t, _ in wins:
        m = variants.prand_meta(NAME, V.prand, t) if V.prand else {}
        meta.append("combo:"+"+".join(m["combo"]) if "combo" in m else "extrap:"+m["extrap"] if "extrap" in m else "")
    return dict(prand=str(V.prand or ""), win_param_names=np.array(names), win_params=vals, win_stratum=np.array(meta))


# ------------------------------------------------------------------ encode
def needed_test_ticks(tid):
    out = set()
    for s in datasets.test_start_ticks(tid):
        out |= {max(s-1, 0), s}|{s+T for T in TIMES}
    return sorted(out)


def cmd_encode():
    ids = (LIB_IDS if args.split == "lib" else TEST_IDS)[:args.n]
    d = feat_root(args.split) / "feat" / f"{args.split}{SUFFIX}"
    t0 = time.time()
    for i, tid in enumerate(ids):
        f = d / f"{tid:04d}.npz"
        if f.exists():
            continue
        st, fr, pv = frames_states(tid)
        ticks = np.arange(33) if args.split == "lib" else np.array(needed_test_ticks(tid))
        z = encode_ticks(fr, ticks, args.chunk)
        tmp = d / f"{tid:04d}.tmp.npz"
        np.savez(tmp, z=z.astype(np.float16), ticks=ticks, states=st, **({} if pv is None else {"prev": pv})); os.replace(tmp, f)
        print(f"{args.split} {i+1}/{len(ids)} tid {tid} {time.time()-t0:.0f}s", flush=True)
    print("done", time.time()-t0, flush=True)


def load_feat(split, tid):
    """split：lib、test、lib_blue、test_checker……（换外观的目录名带后缀）。→ (特征 [33,…], 编过的 tick, 状态 [33,D],
    tick −1 的状态（二阶场景；旧文件没存就现算）)。"""
    d = np.load(feat_root(split) / "feat" / split / f"{tid:04d}.npz")
    z = np.zeros((33,)+d["z"].shape[1:], np.float16); z[d["ticks"]] = d["z"]
    pv = (d["prev"] if "prev" in d.files else prev_state(tid)) if SECOND else None
    return z, d["ticks"], d["states"], pv


# ------------------------------------------------------------------ probes
def ln(z):
    z = torch.as_tensor(np.asarray(z, dtype=np.float32))
    return F.layer_norm(z, (z.shape[-1],), eps=state_readout.LN_EPS)


def feats(z, kind):
    x = ln(z); n, t, e = x.shape; g = int(round(t**.5))
    if kind == "full":
        return x.reshape(n, -1)
    if kind == "pool4":
        return x.reshape(n, 4, g//4, 4, g//4, e).mean((2, 4)).reshape(n, -1)
    if kind == "coarse8":                                   # 规格 §4.5：原始特征 2×2 块平均到 8×8，再逐 token LN
        zc = torch.as_tensor(np.asarray(z, dtype=np.float32)).reshape(n, g//2, 2, g//2, 2, e).mean((2, 4)).reshape(n, -1, e)
        return ln(zc).reshape(n, -1)
    if kind == "c8pool":                                    # 规格 §11.8：粗网格第二读卷器的输入 = 粗网格 LN 特征再 2×2 块平均到 4×4
        zc = torch.as_tensor(np.asarray(z, dtype=np.float32)).reshape(n, g//2, 2, g//2, 2, e).mean((2, 4))
        return ln(zc).reshape(n, 4, g//8, 4, g//8, e).mean((2, 4)).reshape(n, -1)
    raise ValueError(kind)


class Linear:
    def __init__(self, path, kind="full"):
        d = np.load(path); self.w = torch.from_numpy(d["w"]).double(); self.mx = torch.from_numpy(d["mx"]).double(); self.my = d["my"]; self.kind = kind

    def __call__(self, z):
        out = []
        for i in range(0, len(z), 32):
            out.append(((feats(z[i:i+32], self.kind).double()-self.mx)@self.w).numpy()+self.my)
        return np.concatenate(out)


class KNN:
    def __init__(self, path):
        d = np.load(path); self.x = torch.from_numpy(d["x"]); self.y = d["y"]; self.k = int(d["k"]); self.split = int(d["split"])
        self.kind = str(d["kind"]) if "kind" in d.files else "pool4"

    def __call__(self, z):
        out = []
        for i in range(0, len(z), 128):
            idx = torch.cdist(feats(z[i:i+128], self.kind), self.x).topk(self.k, largest=False).indices.numpy()
            out.append(self.y[idx].mean(1))
        return np.concatenate(out)


class Reader:
    """位置读出 + （二阶场景）速度读出 / （push）朝向读出。"""
    def __init__(self, name):
        P = PROBES
        if name.startswith("linear"):
            self.pos = Linear(P / f"{name}.npz"); vp = P / f"{name}_vel.npz"
            self.vel = Linear(vp) if vp.exists() else None
        elif name.startswith("knn"):
            k = KNN(P / f"{name}.npz"); s = k.split
            self.pos = lambda z: k(z)[:, :s]; self.vel = (lambda z: k(z)[:, s:]) if k.y.shape[1] > s else None
        elif name.startswith("coarse8_"):
            self.pos = Linear(P / f"{name}.npz", "coarse8"); vp = P / f"{name}_vel.npz"
            self.vel = Linear(vp, "coarse8") if vp.exists() else None
        else:
            raise ValueError(name)

    def __call__(self, z):
        p = self.pos(z)
        return p, (self.vel(z) if self.vel is not None else np.zeros((len(p), 0)))


class LibRows:
    """拟合库的原始特征按样本行存成磁盘上的 float16 数组 [n,256,E]（大库放不进内存），按 token 段取 LN 后的读出特征。
    full：每个 token 逐个 LN；coarse8：原始特征 2×2 块平均到 8×8 后逐 token LN（规格 §4.5）。token 之间互不相关，
    所以按 token 分段与整块计算逐数相同（只差浮点求和顺序）。"""

    def __init__(self, entries, tag):
        self.entries = entries
        first = load_feat(*entries[0])[0]
        self.T, self.E = first.shape[1:]
        self.n = 33*len(entries)
        path = PROBES / f"_rows_{tag}.f16"
        ok = path.with_suffix(".ok")
        self.z = np.lib.format.open_memmap(path, mode="r" if ok.exists() else "w+", dtype=np.float16, shape=(self.n, self.T, self.E))
        if not ok.exists():
            for i, e in enumerate(entries):
                self.z[33*i:33*(i+1)] = load_feat(*e)[0]
            self.z.flush(); ok.write_text("ok")
        g = int(round(self.T**.5)); self.g = g
        cells = [(r, c) for r in range(g//2) for c in range(g//2)]
        self.coarse_idx = np.array([[2*r*g+2*c, 2*r*g+2*c+1, (2*r+1)*g+2*c, (2*r+1)*g+2*c+1] for r, c in cells])

    def units(self, kind):
        return self.T if kind == "full" else len(self.coarse_idx)

    def block(self, kind, t0, t1, rows=None):
        """[行, (t1−t0)·E] float64：第 t0…t1−1 个（细或粗）token 的 LN 特征。"""
        rows = slice(None) if rows is None else rows
        if kind == "full":
            raw = torch.from_numpy(np.asarray(self.z[rows, t0:t1], dtype=np.float32))
        else:
            idx = self.coarse_idx[t0:t1]
            raw = torch.from_numpy(np.asarray(self.z[rows][:, idx.ravel()], dtype=np.float32)).reshape(-1, t1-t0, 4, self.E).mean(2)
        x = F.layer_norm(raw, (self.E,), eps=state_readout.LN_EPS)
        return x.reshape(x.shape[0], -1).double()


def _ridge_fit_multi(k, ys, fit):
    """tubelet_probe._ridge_fit 的多目标版：一次特征分解，逐目标给出 (vecs, evals, proj, mean, scale)（逐式相同）。"""
    kf = tubelet_probe.centered(k, fit, fit, fit)
    evals, vecs = np.linalg.eigh(kf)
    evals = np.clip(evals, 0., None)
    scale = max(float(np.trace(kf))/len(fit), 1e-300)
    out = []
    for y in ys:
        mean = y[fit].mean(0)
        out.append((vecs, evals, vecs.T@(y[fit]-mean), mean, scale))
    return out


def select_lambda_multi(k, ys, groups, folds=state_readout.FOLDS, noise=None):
    """state_readout.select_lambda 的多目标版（每个目标各自选 λ；只是每折的特征分解共用）。→ [(choice, 全体重拟合的模型)]。
    noise（E5，加噪验证选 λ）：[(kc, σ²)]，验证折特征加协方差 σ²·C 的零均值噪声时 SSE 的期望 = 无噪 SSE +
    n_test·σ²·tr(αᵀ K̃ᶜ α)，K̃ᶜ 是训练折上按训练均值中心化的 X C Xᵀ（各向同性噪声 C = I，kc 就是 k）；几种噪声取平均。
    这是代理（Codex PEXAM2-2 #4）：噪声加在 LN 特征上、核按读卷器的 token 段累加，而 V8 实际走“加噪 → 读卷器全流程”，
    两者不完全同路；它只用来挑 λ，nz 读卷器是否合格仍以 V8 重跑为准（run_local.reader 里 fitnz 之后必跑 V8）。"""
    folds = min(folds, len(set(np.asarray(groups).tolist())))
    fold = np.asarray(groups) % folds
    E = EXAM_LAMBDA_EXPONENTS
    sse = [np.zeros(len(E)) for _ in ys]
    for f in range(folds):
        test = np.flatnonzero(fold == f); train = np.flatnonzero(fold != f)
        kcs = [(tubelet_probe.centered(kc, train, train, train), s2) for kc, s2 in (noise or [])]
        kt = tubelet_probe.centered(k, test, train, train)       # 每折只算一次（逐式同 tubelet_probe._ridge_predict，只是提到 λ 循环外）
        for j, (y, model) in enumerate(zip(ys, _ridge_fit_multi(k, ys, train))):
            for i, e in enumerate(E):
                vecs_, evals_, proj_, mean_ = model[:4]
                pred = kt@(vecs_@(proj_/(evals_+model[4]*10.**e)[:, None]))+mean_
                sse[j][i] += float(((y[test]-pred)**2).sum())
                if kcs:
                    vecs, evals, proj = model[:3]
                    alpha = vecs@(proj/(evals+model[4]*10.**e)[:, None])
                    sse[j][i] += len(test)*float(np.mean([s2*np.trace(alpha.T@kc@alpha) for kc, s2 in kcs]))
    out = []
    full = _ridge_fit_multi(k, ys, np.arange(len(ys[0])))
    for y, s_, model in zip(ys, sse, full):
        r2 = 1.-s_/float(((y-y.mean(0))**2).sum())
        best = int(np.argmax(r2))
        out.append((dict(best=best, folds=folds, lambda_exponent=float(E[best]), cv_r2=r2.tolist(),
                         cv_r2_by_lambda={f"{e:g}": float(x) for e, x in zip(E, r2)},
                         at_grid_edge=bool(best in (0, len(E)-1))), model))
    return out


def sens_name(name, tag):
    """λ 灵敏度版本的名字：linear400 → linear400lo，linear400_vel → linear400lo_vel（Reader 按 <名>_vel 找速度探针）。"""
    return name[:-4]+tag+"_vel" if name.endswith("_vel") else name+tag


def stream_fit(lib, kind, jobs, tokens, noise=None, sens=()):
    """jobs：[(名字, 行下标 [m], 目标 [m,o], 轨迹编号 [m])]；sens：要另存 λ 灵敏度版本（SENS_TAGS）的任务名。一个核矩阵（全部行）、按 token 段累加；每个任务在自己的行上精确
    中心化、按轨迹 5 折选 λ（state_readout.select_lambda），W = X̃ᵀα 再过一遍 token 段（与 state_readout.fit 同一套数学）。"""
    before = torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision("highest")
    U = lib.units(kind); n = lib.n
    k = torch.zeros(n, n, dtype=torch.float64)
    # noise（E5）：dict(iso=σ²、pca=σ²、L=[E,E]，C = L Lᵀ），只用于 full 读卷器；pca 另累加一个 X C Xᵀ 核
    kc = torch.zeros(n, n, dtype=torch.float64) if noise and noise.get("pca") else None
    Lm = torch.from_numpy(noise["L"]).double() if kc is not None else None
    t0 = time.time()
    for a in range(0, U, tokens):
        x = lib.block(kind, a, min(U, a+tokens))
        x -= x.mean(0)                                   # 只为数值条件；拟合时按各自的行精确中心化
        k += x@x.T
        if kc is not None:
            xl = (x.reshape(n, -1, lib.E)@Lm).reshape(n, -1)
            kc += xl@xl.T
        print(f"gram {kind} {a}/{U} {time.time()-t0:.0f}s", flush=True)
    k = k.numpy()
    pen = None
    if noise:
        assert kind == "full"
        pen = ([(k, noise["iso"])] if noise.get("iso") else [])+([(kc.numpy(), noise["pca"])] if kc is not None else [])
    sols = []
    groups = {}
    for job in jobs:                                     # 同一批行的任务（位置、速度）共用每折的特征分解
        groups.setdefault(job[1].tobytes(), []).append(job)
    for same in groups.values():
        rows, g = same[0][1], same[0][3]
        kk = k[np.ix_(rows, rows)]
        pk = None if pen is None else [(m_[np.ix_(rows, rows)], s2) for m_, s2 in pen]
        for (name, _, y, _), (choice, (vecs, evals, proj, mean_y, scale)) in zip(same, select_lambda_multi(kk, [j[2] for j in same], g, noise=pk)):
            lam = scale*10.**choice["lambda_exponent"]
            alpha = vecs@(proj/(evals+lam)[:, None])
            rec = dict(samples=int(len(y)), trajectories=int(len(set(g.tolist()))), lambda_exponent=choice["lambda_exponent"],
                       lambda_at_grid_edge=choice["at_grid_edge"], cv_r2=choice["cv_r2"][choice["best"]],
                       cv_r2_by_lambda=choice["cv_r2_by_lambda"], lambda_grid=LAMBDA_GRID)
            sols.append((name, rows, torch.from_numpy(alpha), mean_y, rec))
            if name in sens:
                best_r2 = choice["cv_r2"][choice["best"]]
                ok = [e for e, r2 in zip(EXAM_LAMBDA_EXPONENTS, choice["cv_r2"]) if r2 >= best_r2-SENS_TOL]
                for tag, e in zip(SENS_TAGS, (min(ok), max(ok))):
                    a_ = vecs@(proj/(evals+scale*10.**e)[:, None])
                    sols.append((sens_name(name, tag), rows, torch.from_numpy(a_), mean_y,
                                 dict(rec, lambda_exponent=float(e), sensitivity_of=name, sensitivity_tol=SENS_TOL,
                                      cv_r2=choice["cv_r2_by_lambda"][f"{e:g}"])))
    del k, pen
    D = U*lib.E
    out = {name: (torch.zeros(D, a_.shape[1], dtype=torch.float64), torch.zeros(D, dtype=torch.float64)) for name, _, a_, _, _ in sols}
    for a in range(0, U, tokens):
        b = min(U, a+tokens)
        x = lib.block(kind, a, b)
        cache = {}                                       # 同一批行的读卷器（位置、速度、λ 灵敏度）共用中心化后的块
        for name, rows, alpha, _, _ in sols:
            key = rows.tobytes()
            if key not in cache:
                cache.clear()
                xr = x[torch.from_numpy(rows)]; m = xr.mean(0)
                cache[key] = (xr-m, m)
            xc, m = cache[key]
            out[name][0][a*lib.E:b*lib.E] = xc.T@alpha; out[name][1][a*lib.E:b*lib.E] = m
    torch.set_float32_matmul_precision(before)
    return [(name, out[name][0].float().numpy(), out[name][1].float().numpy(), mean_y, rec) for name, _, _, mean_y, rec in sols]


def cmd_fit():
    sizes = [int(s) for s in args.sizes.split(",")]
    P = PROBES; logf = P / "fit_log.json"
    log = json.loads(logf.read_text()) if logf.exists() else {}
    nmax = max(sizes)
    apps = [a for a in args.apps.split(",") if a]
    base = [("lib", t) for t in LIB_IDS[:nmax]]
    extra = [(f"lib_{a}", t) for a in apps for t in LIB_IDS[:args.napp]]     # 规格 §8.2 V4 的补救：同一批状态换外观的真实帧
    entries = base+extra
    states = {t: np.load(LIB_ROOT / "feat" / "lib" / f"{t:04d}.npz")["states"] for t in LIB_IDS[:nmax]}
    prevs = {t: (prev_state(t) if SECOND else None) for t in LIB_IDS[:nmax]}
    for sp, t in extra:                                  # 换外观不改物理：状态必须逐位相同
        assert np.array_equal(np.load(feat_root(sp) / "feat" / sp / f"{t:04d}.npz")["states"], states[t]), (sp, t)
    y = np.concatenate([targets(states[t]) for _, t in entries])
    vy = None if vtargets(states[LIB_IDS[0]], prevs[LIB_IDS[0]]) is None else \
        np.concatenate([vtargets(states[t], prevs[t]) for _, t in entries])
    g = np.concatenate([[t]*33 for _, t in entries])
    lib = LibRows(entries, f"{nmax}" + (f"_{'-'.join(apps)}{args.napp}" if apps else ""))
    rows_of = lambda n: np.arange(33*n)
    stale = lambda name: (SECOND and (name.endswith("_vel") or name.startswith("knn")) and log.get(name, {}).get("vel_target") != VEL_TARGET) \
        or (not name.startswith("knn") and log.get(name, {}).get("lambda_grid") != LAMBDA_GRID)
    sens = set()
    for kind, prefix in (("full", "linear"), ("coarse8", "coarse8_linear")):
        jobs = []
        for n in (sizes if kind == "full" else [nmax]):
            r = rows_of(n)
            jobs.append((f"{prefix}{n}", r, y[r], g[r]))
            if vy is not None and (kind == "full" or n == nmax):          # 速度探针每档库都拟合，V5 才能看速度（PEXAM2-1 #14）
                jobs.append((f"{prefix}{n}_vel", r, vy[r], g[r]))
            if n == nmax:                                                 # 这次拟合的最大库：另存 λ 灵敏度版本
                sens |= {f"{prefix}{n}"}|({f"{prefix}{n}_vel"} if vy is not None else set())
        if kind == "full" and apps:
            nb = args.nbase or nmax
            r = np.concatenate((rows_of(nb), np.arange(33*nmax, lib.n)))
            jobs.append((f"linear{nb}app", r, y[r], g[r]))
            if vy is not None:
                jobs.append((f"linear{nb}app_vel", r, vy[r], g[r]))
        jobs = [j for j in jobs if not (P / f"{j[0]}.npz").exists() or stale(j[0])
                or (j[0] in sens and not all((P / f"{sens_name(j[0], t)}.npz").exists() and not stale(sens_name(j[0], t)) for t in SENS_TAGS))]
        if not jobs:
            continue
        t0 = time.time()
        for name, w, mx, my, rec in stream_fit(lib, kind, jobs, args.tokens, sens=sens):
            if name.endswith("_vel"):
                rec["vel_target"] = VEL_TARGET
            np.savez(P / f"{name}.npz", w=w, mx=mx, my=my); log[name] = rec
            print(name, rec, flush=True)
        logf.write_text(json.dumps(log, indent=1, default=float))
        print(kind, f"{time.time()-t0:.0f}s", flush=True)
    # 第二读卷器（规格 §3.4）：k 近邻，pool4 LN 特征，目标 = 位置（和速度/朝向）拼接（各维按标准差归一后算距离之外的 R²），k 按轨迹 5 折选；
    # 库 = 默认外观的 nmax 条（同时存 §3.5 的最近邻库）；有换外观帧时另存 knn{nbase}app
    knn_jobs = [(f"knn{nmax}", np.arange(33*nmax), "pool4"), (f"knnc8_{nmax}", np.arange(33*nmax), "c8pool")]     # §11.8：粗网格的第二读卷器
    if apps:
        nb = args.nbase or nmax
        knn_jobs.append((f"knn{nb}app", np.concatenate((np.arange(33*nb), np.arange(33*nmax, lib.n))), "pool4"))
    for name, r, fk in knn_jobs:
        if (P / f"{name}.npz").exists() and not stale(name):
            continue
        x = torch.cat([feats(np.asarray(lib.z[i:i+33], dtype=np.float32), fk) for i in r[::33]])     # 逐条算（整库原始特征放不进内存）
        yy = (y if vy is None else np.concatenate((y, vy), 1))[r]; gg = g[r]
        sd = yy.std(0); sd[sd == 0] = 1.
        fold = gg % 5; cv = {}; best = None
        sst = (((yy-yy.mean(0))/sd)**2).sum()
        for k in (1, 3, 5, 10):
            sse = 0.
            for f in range(5):
                te = np.flatnonzero(fold == f); tr = np.flatnonzero(fold != f)
                for i in range(0, len(te), 2048):
                    tt = te[i:i+2048]
                    idx = torch.cdist(x[tt], x[tr]).topk(k, largest=False).indices.numpy()
                    sse += float((((yy[tr][idx].mean(1)-yy[tt])/sd)**2).sum())
            cv[k] = 1-sse/sst
            if best is None or cv[k] > cv[best]:
                best = k
        np.savez(P / f"{name}.npz", x=x.numpy(), y=yy, k=best, split=y.shape[1], kind=fk)
        log[name] = dict(cv_r2_by_k=cv, k=best, **({"vel_target": VEL_TARGET} if SECOND else {})); logf.write_text(json.dumps(log, indent=1, default=float))
        print(name, cv, best, flush=True)
    # “平均画面”捷径和 V7 的最近邻库按读卷器自己的拟合库存（PEXAM2-1 #11）：lib_<库>_mean_z.npy、lib_<库>_pool4.npy，
    # <库> = 默认外观 n 条（"100"）或带换外观帧的库（"300app"）；文件里记条目清单，读的时候核对
    for tag, r in [(name[3:], rr) for name, rr, fk in knn_jobs if fk == "pool4"]:
        mz, pz = P / f"lib_{tag}_mean_z.npy", P / f"lib_{tag}_pool4.npz"
        if mz.exists() and pz.exists():
            continue
        acc = np.zeros(lib.z.shape[1:])
        for i in r[::33]:
            acc += np.asarray(lib.z[i:i+33], dtype=np.float64).sum(0)
        np.save(mz, (acc/len(r)).astype(np.float32))
        kn = np.load(P / f"knn{tag}.npz")
        np.savez(pz, x=kn["x"], entries=np.array([f"{entries[i//33][0]}:{entries[i//33][1]}" for i in r[::33]]))


# ------------------------------------------------------------------ answers
def windows(ntest):
    return [(t, s) for t in TEST_IDS[:ntest] for s in datasets.test_start_ticks(t)]


def law_list(reduced):
    """规格 §11（12-16 更正）的参照定律：真定律、16 个随机方向 × 剂量（θ、V2）、单参数 ±p（描述性）、定性错误。
    缩减集：方向 × 全部 4 档剂量（5、15、30、50%；§12 按物理后果分档要在 (D, e*) 曲线上插值，V2 也能判，12-16 与 §12 线程商定），
    不做单参数（只是描述性读数，换出编码量），定性错误只“不看动作”；完整集：全部剂量、全部单参数、全部定性错误。"""
    if reduced:
        return pc.exam_laws(NAME, doses=pe.DOSES, single_doses=(), qualitative=("action_blind",))
    return pc.exam_laws(NAME)


def library_tag(probe):
    """读卷器名字 → 它的拟合库（linear100、linear100nz、knn100、coarse8_linear100 → "100"；linear300app、knn300app → "300app"）。"""
    import re
    m = re.search(r"(\d+)(app)?(nz)?(lo|hi)?(_vel)?$", probe)
    if m is None:
        raise ValueError(probe)
    return m.group(1)+(m.group(2) or "")


def check_vel_target(names):
    """E7：二阶场景的速度探针和 kNN 读卷器必须是按差商目标拟合的（旧的瞬时速度探针不能混进来）。
    岭读卷器还必须是在 EXAM_LAMBDA_EXPONENTS 上选的 λ（lambda_grid 标记）。"""
    log = json.loads((PROBES / "fit_log.json").read_text())
    for r in names:
        if not r.startswith("knn"):
            for key in [r]+([f"{r}_vel"] if (PROBES / f"{r}_vel.npz").exists() else []):
                if log.get(key, {}).get("lambda_grid") != LAMBDA_GRID:
                    raise SystemExit(f"{key}: lambda grid {log.get(key, {}).get('lambda_grid')!r}, expected {LAMBDA_GRID!r} (refit: fit)")
    if not SECOND:
        return
    for r in names:
        for key in ([r] if r.startswith("knn") else [f"{r}_vel"]):
            got = log.get(key, {}).get("vel_target")
            if got != VEL_TARGET:
                raise SystemExit(f"{key}: velocity target {got!r}, expected {VEL_TARGET!r} (refit: fit)")


def cmd_answers():
    """规格 §11（12-16 更正）的参照答卷。
    - Q-main：参照定律一律从仿真器的真状态 st[s] 出发（不经探针），按执行动作 u 推 8 tick，渲染、两帧编码、读出。
      真起点 + 真定律渲染出来就是真实未来帧（逐位，测试核），所以感知底 f 直接读真实未来特征，不另编码。
    - Q-cf（§11.4）：同一个真起点，动作换成 donor 的（pc.counterfactual_controls），Δ̂_ℓ = R(z_ℓ(u′)) − R(z_ℓ(u))；
      感知底 Δ_f = R(z*(u′)) − R(z*(u))；真值 Δ = y(u′) − y(u)；捷径都是 Δ̂ = 0。单参数的描述性定律不做 Q-cf；
      “不看动作”两段动作画面相同，直接复用。
    - 读出起点的 oracle（§11.1 只做描述）：每个读卷器各自读起点（二阶场景按 E7 打靶补瞬时速度），真定律推 u、u′ 两段。
    - 捷径（§5.6）：不动、平均特征、线性外推（Q-main）。
    每个读卷器一个文件：<读卷器>_from_<主读卷器><外观><_reduced>_n<ntest>.npz。"""
    names = [args.probe]+[x for x in args.also.split(",") if x]
    check_vel_target(names)
    readers = {r: Reader(r) for r in names}
    sens_readers = {r for r in names if r != args.probe and re.search(r"\d+(lo|hi)$", r)}
    wins = windows(args.ntest)
    ids = sorted({t for t, _ in wins})
    real = {t: load_feat(f"test{SUFFIX}", t) for t in ids}
    laws = law_list(args.reduced); L = len(laws); NT = len(TIMES); H = max(TIMES)
    lname = [l.name for l in laws]
    enc_main = [l for l in laws if l.name != "true"]                        # 真定律 = 真实未来帧
    cf_laws = [l for l in laws if l.name != "true" and not l.param]         # 方向定律 + 定性错误
    tag = library_tag(args.probe)
    lib = torch.from_numpy(np.load(PROBES / f"lib_{tag}_pool4.npz")["x"])
    zmean = np.load(PROBES / f"lib_{tag}_mean_z.npy")[None]
    nn_dist = lambda z: torch.cdist(feats(z, "pool4"), lib).min(1).values.numpy()
    need, pairs = pc.pair_ticks(TIMES)
    W = len(wins)
    st0, pv0 = real[ids[0]][2], real[ids[0]][3]
    dp = targets(st0[:1]).shape[1]; dv = 0 if vtargets(st0[:1], pv0) is None else vtargets(st0[:1], pv0).shape[1]
    Z = lambda *sh: np.zeros(sh)
    truth, vtruth = Z(W, NT, dp), Z(W, NT, dv)
    cf_truth, cf_vtruth = Z(W, NT, dp), Z(W, NT, dv)
    out = {r: dict(read={k: Z(W, NT, dp) for k in ("floor", "static", "mean", "linex")},
                   vread={k: Z(W, NT, dv) for k in ("floor", "static", "mean", "linex")},
                   law=Z(W, L, NT, dp), vlaw=Z(W, L, NT, dv),
                   cf_floor=Z(W, NT, dp), cf_vfloor=Z(W, NT, dv),
                   cf_law=Z(W, len(cf_laws), NT, dp), cf_vlaw=Z(W, len(cf_laws), NT, dv),
                   oracle=Z(W, NT, dp), voracle=Z(W, NT, dv), cf_oracle=Z(W, NT, dp), cf_voracle=Z(W, NT, dv)) for r in readers}
    nn = {k: Z(W, NT) for k in ("floor", "static", "mean", "linex")}; law_nn = Z(W, L, NT); oracle_nn = Z(W, NT)
    donors = np.zeros(W, int); clipped = {r: 0 for r in readers}; fallback = {r: 0 for r in readers}; ambiguous = {r: 0 for r in readers}
    t0 = time.time()

    def ylab(traj):
        """推演轨迹 [9, D]（tick s…s+8）→ 每个 T 的 (位置目标, 速度目标（二阶：差商；push：朝向）)。"""
        y = targets(traj)[list(TIMES)]
        if not dv:
            return y, np.zeros((NT, 0))
        if SECOND:
            return y, pc.secant_velocity(NAME, V, traj[1:], traj[0])[[T-1 for T in TIMES]]
        return y, vtargets(traj)[list(TIMES)]

    for w, (tid, s) in enumerate(wins):
        z, ticks, st, pv = real[tid]
        assert all(t in set(ticks.tolist()) for t in [s]+[s+T for T in TIMES])
        ua = systems.applied_ticks(tid, V, systems.commanded_controls(tid))
        ucf_all, donors[w] = pc.counterfactual_controls(tid, V, s, H)
        VR = pe.window_variant(NAME, V, tid)          # PEXAM5（§13.1）：定律乘在这条轨迹自己的参数上（prand 关时就是 V）
        u, ucf = ua[s:s+H], ucf_all[s:s+H]
        truth[w] = targets(st)[[s+T for T in TIMES]]
        if dv:
            vtruth[w] = vtargets(st, pv)[[s+T for T in TIMES]]
        cf_true = pc.simulate(NAME, VR, st[s], ucf, pe.TRUE_LAW, H)
        yc, vc = ylab(cf_true)
        cf_truth[w], cf_vtruth[w] = yc-truth[w], vc-vtruth[w]
        fut = z[[s+T for T in TIMES]]
        prev = z[s-1] if s > 0 else z[s]
        lx = np.stack([z[s].astype(np.float32)+T*(z[s].astype(np.float32)-prev) for T in TIMES])
        shortcuts = {"floor": fut, "static": np.repeat(z[s:s+1], NT, 0), "mean": np.repeat(zmean, NT, 0), "linex": lx}
        for k, zz in shortcuts.items():
            nn[k][w] = nn_dist(zz)
            for r, R in readers.items():
                out[r]["read"][k][w], out[r]["vread"][k][w] = R(zz)
        # 要渲染编码的推演：(键, 轨迹)；键 = ("main", 定律) / ("cf", 定律) / ("cf_floor",) / ("oracle", 读卷器) / ("oracle_cf", 读卷器)
        jobs = []
        for l in enc_main:
            jobs.append((("main", l.name), pc.simulate(NAME, VR, st[s], u, l, H)))
        for l in cf_laws:
            if l.kind != "action_blind":
                jobs.append((("cf", l.name), pc.simulate(NAME, VR, st[s], ucf, l, H)))
        jobs.append((("cf_floor",), cf_true))
        for r, R in readers.items():
            if r in sens_readers:                                # λ 灵敏度读卷器不读起点（oracle 只作描述，省编码），记 nan
                continue
            p0, v0 = R(z[s:s+1])
            if SECOND and dv:
                q0, bad, fb, amb = pc.start_state_secant(NAME, VR, p0[0], v0[0], ua[s-1] if s > 0 else np.zeros(2))
                fallback[r] += fb; ambiguous[r] += amb
            else:
                q0, bad = pc.start_state(NAME, VR, p0[0], np.zeros(dp) if SECOND else None, v0[0] if NAME == "push" else None)
            clipped[r] += bad
            jobs.append((("oracle", r), pc.simulate(NAME, VR, q0, u, pe.TRUE_LAW, H)))
            jobs.append((("oracle_cf", r), pc.simulate(NAME, VR, q0, ucf, pe.TRUE_LAW, H)))
        cur, prv = [], []
        for _, traj in jobs:
            img = pc.render(S, V, tid, traj[need], s+np.array(need))
            cur += [img[b] for a, b in pairs]; prv += [img[a] for a, b in pairs]
        zz = encode_pairs(np.stack(cur), np.stack(prv), args.chunk).reshape(len(jobs), NT, *z.shape[1:])
        slot = {key: i for i, (key, _) in enumerate(jobs)}
        nnz = nn_dist(zz.reshape(-1, *z.shape[1:])).reshape(len(jobs), NT)
        for i, l in enumerate(laws):
            law_nn[w, i] = nn["floor"][w] if l.name == "true" else nnz[slot["main", l.name]]
        oracle_nn[w] = nnz[slot["oracle", args.probe]] if ("oracle", args.probe) in slot else np.nan
        for r, R in readers.items():
            pa, va = R(zz.reshape(-1, *z.shape[1:]))
            pa = pa.reshape(len(jobs), NT, dp); va = va.reshape(len(jobs), NT, dv)
            o = out[r]
            main_p = {l.name: (o["read"]["floor"][w], o["vread"]["floor"][w]) if l.name == "true" else
                      (pa[slot["main", l.name]], va[slot["main", l.name]]) for l in laws}
            for i, l in enumerate(laws):
                o["law"][w, i], o["vlaw"][w, i] = main_p[l.name]
            for i, l in enumerate(cf_laws):
                if l.kind == "action_blind":                     # 不看动作：u、u′ 两段画面相同，Δ̂ = 0
                    continue
                k = slot["cf", l.name]
                o["cf_law"][w, i] = pa[k]-main_p[l.name][0]; o["cf_vlaw"][w, i] = va[k]-main_p[l.name][1]
            k = slot["cf_floor",]
            o["cf_floor"][w] = pa[k]-o["read"]["floor"][w]; o["cf_vfloor"][w] = va[k]-o["vread"]["floor"][w]
            if r in sens_readers:
                for k_ in ("oracle", "voracle", "cf_oracle", "cf_voracle"):
                    o[k_][w] = np.nan
                continue
            ko, kc = slot["oracle", r], slot["oracle_cf", r]
            o["oracle"][w], o["voracle"][w] = pa[ko], va[ko]
            o["cf_oracle"][w], o["cf_voracle"][w] = pa[kc]-pa[ko], va[kc]-va[ko]
        print(f"answers {args.probe} window {w+1}/{W} encodes {len(jobs)*NT} {time.time()-t0:.0f}s", flush=True)
    for r in readers:
        ftag = f"{r}_from_{args.probe}{SUFFIX}{'_reduced' if args.reduced else ''}_n{args.ntest}"
        o = out[r]
        np.savez(ROOT / "answers" / f"{ftag}.npz", protocol="spec11_v3", truth=truth, vtruth=vtruth, cf_truth=cf_truth, cf_vtruth=cf_vtruth,
                 law_read=o["law"], vlaw_read=o["vlaw"], law_nn=law_nn, oracle_nn=oracle_nn,
                 laws=np.array(lname), law_param=np.array([l.param for l in laws]), law_dose=np.array([l.dose for l in laws]),
                 cf_laws=np.array([l.name for l in cf_laws]), cf_law_read=o["cf_law"], cf_vlaw_read=o["cf_vlaw"],
                 cf_floor=o["cf_floor"], cf_vfloor=o["cf_vfloor"], oracle_read=o["oracle"], voracle_read=o["voracle"],
                 cf_oracle=o["cf_oracle"], cf_voracle=o["cf_voracle"], directions=pc.directions(NAME),
                 wins=np.array(wins), donors=donors, reader_sha256=json.dumps(reader_fingerprint(r), sort_keys=True), clipped=clipped[r], shoot_fallback=fallback[r], shoot_ambiguous=ambiguous[r], start_reader=r, reader=r,
                 main_reader=args.probe, vel_target=VEL_TARGET if SECOND else "", **window_params(wins),
                 **{f"read_{k}": x for k, x in o["read"].items()}, **{f"vread_{k}": x for k, x in o["vread"].items()},
                 **{f"nn_{k}": x for k, x in nn.items()})
        print("saved", ftag, "clipped", clipped[r], "shoot_fallback", fallback[r], "shoot_ambiguous", ambiguous[r], f"{time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ §12.1 物理后果（PEXAM4 口径）：仿真器重放
def cmd_dphys():
    """规格 §12.1：答卷 <probe>_from_<probe><外观><_reduced>_n<ntest>.npz 的每条定律从真起点 st[s] 在执行动作 u 和 donor 动作 u′
    下重放，只算读数目标（不渲染、不编码、不读卷）：位置目标 law_y [W, 2, L, NT, dp]、起点 start_y [W, dp]；二阶场景另存
    差商速度（E7）vlaw_y [W, 2, L, NT, dv]、vstart_y [W, dv]（起点速度 = tick s−1→s 的差商；push 的朝向存但不判分）。
    定律表、方向表、窗口、donor 都和答卷逐项核对；真定律的重放必须与答卷的 truth / cf_truth 一致到 1e−9。
    写 answers/<同名>.dphys.npz。"""
    ftag = f"{args.probe}_from_{args.probe}{SUFFIX}{'_reduced' if args.reduced else ''}_n{args.ntest}"
    f = ROOT / "answers" / f"{ftag}.npz"
    d = np.load(f)
    if str(d["protocol"]) != "spec11_v3":
        raise SystemExit(f"{ftag}: answers protocol {str(d['protocol'])!r}, expected 'spec11_v3'")
    laws = law_list(args.reduced)
    assert [l.name for l in laws] == [str(x) for x in d["laws"]], "law list differs from the answers file"
    assert np.allclose(pc.directions(NAME), d["directions"], rtol=0, atol=0), "direction table differs from the answers file"
    wins = windows(args.ntest)
    assert [list(map(int, w)) for w in d["wins"]] == [list(w) for w in wins], "windows differ from the answers file"
    L, NT, H, W = len(laws), len(TIMES), max(TIMES), len(wins)
    dp = d["truth"].shape[-1]; dv = d["vtruth"].shape[-1]
    law_y = np.zeros((W, 2, L, NT, dp)); vlaw_y = np.zeros((W, 2, L, NT, dv))
    start_y = np.zeros((W, dp)); vstart_y = np.zeros((W, dv))
    cache = {}; t0 = time.time()
    for w, (tid, s) in enumerate(wins):
        if tid not in cache:
            cache.clear(); _, _, st, pv = load_feat(f"test{SUFFIX}", tid); cache[tid] = (st, pv)
        st, pv = cache[tid]
        start_y[w] = targets(st[s:s+1])[0]
        if dv:
            vstart_y[w] = vtargets(st, pv)[s]
        ua = systems.applied_ticks(tid, V, systems.commanded_controls(tid))
        ucf, donor = pc.counterfactual_controls(tid, V, s, H)
        assert int(donor) == int(d["donors"][w]), "donor differs from the answers file"
        VR = pe.window_variant(NAME, V, tid)          # PEXAM5（§13.1）：和答卷一样，定律乘在这条轨迹自己的参数上
        for a, u in enumerate((ua[s:s+H], ucf[s:s+H])):
            for i, l in enumerate(laws):
                traj = pc.simulate(NAME, VR, st[s], u, l, H)                # tick s…s+H
                law_y[w, a, i] = targets(traj)[list(TIMES)]
                if dv:
                    vlaw_y[w, a, i] = (pc.secant_velocity(NAME, V, traj[1:], traj[0])[[T-1 for T in TIMES]] if SECOND
                                       else vtargets(traj)[list(TIMES)])
        # 真定律重放 = 答卷的仿真真值（同一起点、同一动作；cf_truth 存的是 Δ = y(u′) − y(u)）
        ti = [l.name for l in laws].index("true")
        assert np.allclose(law_y[w, 0, ti], d["truth"][w], rtol=0, atol=1e-9), "replayed true law != truth"
        assert np.allclose(law_y[w, 1, ti]-law_y[w, 0, ti], d["cf_truth"][w], rtol=0, atol=1e-9), "replayed true law != cf_truth"
        if dv:
            assert np.allclose(vlaw_y[w, 0, ti], d["vtruth"][w], rtol=0, atol=1e-9), "replayed true law != vtruth"
            assert np.allclose(vlaw_y[w, 1, ti]-vlaw_y[w, 0, ti], d["cf_vtruth"][w], rtol=0, atol=1e-9), "replayed true law != cf_vtruth"
        if w % 20 == 0:
            print(f"{NAME} dphys window {w+1}/{W} {time.time()-t0:.0f}s", flush=True)
    out = f.with_suffix(".dphys.npz")
    import hashlib                                      # Codex PEXAM2-3 #2：重放结果绑定来源答卷（逐字节）、方向表和每条定律的乘子
    np.savez(out.with_suffix(".tmp.npz"), law_y=law_y, vlaw_y=vlaw_y, start_y=start_y, vstart_y=vstart_y, laws=d["laws"],
             wins=d["wins"], donors=d["donors"], reduced=bool(args.reduced), answers=ftag,
             answers_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), directions=pc.directions(NAME),
             law_factors=np.array([json.dumps([l.kind, [[n_, float(x)] for n_, x in l.scale]]) for l in laws]))
    os.replace(out.with_suffix(".tmp.npz"), out)
    print("saved", out, f"{time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ V8（E5）：读卷器对“模型那么大的特征误差”的鲁棒性
V8_FRACTIONS = (.3, .6, 1.)       # 噪声量级 = 这个比例 × 同一窗口“不动”捷径的 LN-L1（逐 T 平均）
V8_PRIMARY = .6                   # 判定用的量级：第一关 VdP 训练出的模型比“不动”好 22–48%，即误差约为“不动”的 0.5–0.8 倍，取中间
V8_LIMIT = .10                    # 感知底涨幅 < 量程（ē_static − ē_floor）的 10%


def ln_mae(a, b):
    """两组 [.., 256, E] 原始或已 LN 的特征之间逐 token LN 后的 L1 平均（主分数的 JEPA 距离，逐元素）。"""
    return float((ln(a)-ln(b)).abs().mean())


def library_entries(tag, covn=0):
    """读卷器拟合库的条目（与 cmd_fit 相同）："400" → 默认外观前 400 条；"300app" → 默认外观前 300 条 + 换外观（blue、checker）
    前 50 条。covn > 0 只取默认外观前 covn 条（冒烟用）。"""
    m = re.fullmatch(r"(\d+)(app)?", tag)
    n = int(m.group(1)) if covn <= 0 else min(covn, int(m.group(1)))
    out = [("lib", t) for t in LIB_IDS[:n]]
    if m.group(2) and covn <= 0:
        out += [(f"lib_{a}", t) for a in ("blue", "checker") for t in LIB_IDS[:50]]
    return out


def token_factor(tag, covn=0):
    """读卷器整个拟合库（含换外观帧；PEXAM3 Codex 复审的对齐）所有 tick、所有 token 的 LN 特征的协方差 C（按 tr C = E 归一，
    即每个分量平均方差 1），返回 L（C = L Lᵀ）；按真实特征主成分方向加噪时 n = g Lᵀ，g ~ N(0, I)。
    缓存在 probes/lib_tokcov_{tag}_{covn}.npz（covn = 0：整库）。"""
    f = PROBES / f"lib_tokcov_{tag}_{covn}.npz"
    entries = library_entries(tag, covn)
    if f.exists():
        d = np.load(f)
        if [str(x) for x in d["entries"]] == [f"{a}:{b}" for a, b in entries]:
            return d["L"]
    acc = None; mean = None; cnt = 0
    for sp, t in entries:
        x = ln(load_feat(sp, t)[0]); x = x.reshape(-1, x.shape[-1]).double()
        acc = x.T@x if acc is None else acc+x.T@x
        mean = x.sum(0) if mean is None else mean+x.sum(0); cnt += len(x)
    mean = mean/cnt; C = (acc/cnt-torch.outer(mean, mean)).numpy()
    C *= C.shape[0]/np.trace(C)
    ev, U = np.linalg.eigh(C)
    L = (U*np.sqrt(np.clip(ev, 0., None))).astype(np.float32)
    np.savez(f, L=L, eigvals=ev, entries=np.array([f"{a}:{b}" for a, b in entries]))
    return L


V8_VERSION = 4                    # 2：校准到容差内，校准不到位记失败（Codex PEXAM2-2 #5）；3：结构化方向（描述）、λ 网格；
                                  # 4：逐窗口校准、协方差用整库、报告绑定窗口和读卷器权重指纹（与 PEXAM3 对齐）
V8_TOL = .01                      # 实际 LN-L1 / 目标 的允许偏差（逐窗口）
V8_DIRECTIONS = ("static", "mean", "linex")   # 结构化扰动的方向：捷径答卷在 LN 空间的残差（不碰任何模型输出，ChatGPT 评审第 8 条）


def noise_shape(x, kind, rng, L):
    """单位量级的噪声样本（固定下来，校准和施加用同一份）：iso：g；pca：g Lᵀ。x：已 LN 的特征 [m, 256, E]（torch float32）。"""
    g = torch.from_numpy(rng.standard_normal(x.shape).astype(np.float32))
    return g if kind == "iso" else g@torch.from_numpy(L).T


def row_ln_mae(a, b):
    """逐窗口（第 0 维）的 LN-L1：[W]。"""
    return (ln(a)-ln(b)).abs().mean(dim=tuple(range(1, a.dim()))).numpy().astype(np.float64)


def calibrate(x, n, target):
    """逐窗口校准（规格 §11.9：量级是同一窗口“不动”捷径的 LN-L1 × 比例；PEXAM3 Codex 复审：只校准平均量级时单个窗口可以
    过噪 20 倍、欠噪一半）。x、n：[W, 256, E]，n 是固定的噪声样本；target：[W]。每个窗口各自求 σ_w 使
    LN(x_w + σ_w n_w) 与 x_w 的 LN-L1 = target_w（LN 会重新归一，按比例迭代到相对偏差 < V8_TOL，最多 50 次）。
    目标 ≤ 0 或不是有限数（“不动”与真实未来一样）的窗口记校准不过、σ = 0。→ (σ [W], 实际 [W], 是否收敛 [W])。"""
    target = np.asarray(target, dtype=np.float64)
    good = np.isfinite(target) & (target > 0)
    sigma = np.where(good, target/np.maximum(row_ln_mae(x+n, x), 1e-12), 0.)          # 初值：按 σ = 1 时的量级比例
    conv = np.zeros(len(target), bool); got = np.full(len(target), np.nan)
    for _ in range(50):
        todo = good & ~conv
        if not todo.any():
            break
        idx = np.flatnonzero(todo)
        sg = torch.from_numpy(sigma[idx].astype(np.float32)).view(-1, *([1]*(x.dim()-1)))
        g_ = row_ln_mae(x[idx]+sg*n[idx], x[idx])
        got[idx] = g_
        ok = np.abs(g_/target[idx]-1.) < V8_TOL
        conv[idx[ok]] = True
        sigma[idx[~ok]] *= target[idx[~ok]]/np.maximum(g_[~ok], 1e-12)
    return sigma, got, conv


def reader_fingerprint(probe):
    """读卷器权重文件（位置、速度）的 sha256：V8 报告绑定它，判分时不一致按 V8 缺失处理。"""
    import hashlib
    out = {}
    for suf in ("", "_vel"):
        f = PROBES / f"{probe}{suf}.npz"
        if f.exists():
            out[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def cmd_v8():
    """E5 / V8：在真实未来特征上加与模型同量级的误差，看读卷器的感知底涨多少。两种噪声：各向同性；按读卷器整个拟合库 token
    特征的协方差（真实特征主成分方向）。量级 = 同一窗口、同一 T 上“不动”捷径的 LN-L1 × V8_FRACTIONS，逐窗口校准。判定：
    V8_PRIMARY 那一档上两种噪声、每个 T、位置（和二阶场景的速度）的涨幅 (ē_noisy − ē_floor)/(ē_static − ē_floor) 都 < 10%，
    且这一档每个窗口都校准到位。另报结构化方向（描述）。报告绑定窗口列表和读卷器权重指纹。"""
    if SECOND:
        check_vel_target([args.probe])
    R = Reader(args.probe)
    wins = windows(args.ntest)
    ids = sorted({t for t, _ in wins})
    real = {t: load_feat(f"test{SUFFIX}", t) for t in ids}
    tag = library_tag(args.probe)
    L = token_factor(tag, args.covn)
    NT = len(TIMES)
    fut, sta, tru, vtru, lxs = [], [], [], [], []
    for tid, s in wins:
        z, _, st, pv = real[tid]
        fut.append(z[[s+T for T in TIMES]]); sta.append(np.repeat(z[s:s+1], NT, 0))
        prev = z[s-1] if s > 0 else z[s]
        lxs.append(np.stack([z[s].astype(np.float32)+T*(z[s].astype(np.float32)-prev) for T in TIMES]))
        tru.append(targets(st)[[s+T for T in TIMES]])
        if SECOND:
            vtru.append(vtargets(st, pv)[[s+T for T in TIMES]])
    fut = np.stack(fut); sta = np.stack(sta); tru = np.stack(tru); vtru = np.stack(vtru) if SECOND else None
    lxs = np.stack(lxs)
    W = len(wins)
    xs = [ln(fut[:, i]) for i in range(NT)]                     # 每个 T：[W, 256, E]
    static_w = [row_ln_mae(torch.from_numpy(np.ascontiguousarray(sta[:, i], dtype=np.float32)), xs[i]) for i in range(NT)]   # [W]
    static_mae = [float(x.mean()) for x in static_w]

    def errs(zz_by_T):
        """→ {pos: [T] 平均误差, vel: …}（读卷器在每个 T 的 W 个特征上）。"""
        out = {"pos": [], "vel": []}
        for i in range(NT):
            p_, v_ = R(zz_by_T[i])
            out["pos"].append(float(np.linalg.norm(p_-tru[:, i], axis=-1).mean()))
            if SECOND:
                out["vel"].append(float(np.linalg.norm(v_-vtru[:, i], axis=-1).mean()))
        return out

    floor = errs([fut[:, i] for i in range(NT)]); static = errs([sta[:, i] for i in range(NT)])
    qs = ["pos"]+(["vel"] if SECOND else [])
    rise_of = lambda e: {q: [(e[q][i]-floor[q][i])/(static[q][i]-floor[q][i]) if static[q][i] > floor[q][i] else float("nan")
                             for i in range(NT)] for q in qs}      # 量程 ≤ 0 的 T 没有量程（这一格本来不判分），涨幅记 nan
    rep = dict(probe=args.probe, ntest=args.ntest, windows=W, window_list=[[int(t), int(s)] for t, s in wins],
               reader_sha256=reader_fingerprint(args.probe), library=tag, covn=args.covn,
               fractions=list(V8_FRACTIONS), primary=V8_PRIMARY, limit=V8_LIMIT, tol=V8_TOL,
               static_ln_mae_by_T=static_mae, floor=floor, static=static, noise={})

    def run_kind(make_noise, f):
        sigmas, noisy, conv, got = [], [], [], []
        for i in range(NT):
            nz = make_noise(i)
            sg, g_, ok = calibrate(xs[i], nz, f*static_w[i])
            sigmas.append(sg); conv.append(ok); got.append(g_)
            noisy.append((xs[i]+torch.from_numpy(sg.astype(np.float32)).view(-1, 1, 1)*nz).numpy())
        return dict(sigma_mean_by_T=[float(x.mean()) for x in sigmas], sigma2_mean_by_T=[float((x**2).mean()) for x in sigmas],
                    ln_mae_by_T=[float(np.nanmean(x)) for x in got], target_ln_mae_by_T=[f*x for x in static_mae],
                    calibrated_by_T=[bool(x.all()) for x in conv], uncalibrated_windows_by_T=[int((~x).sum()) for x in conv],
                    rise=rise_of(errs(noisy)))

    for kind in ("iso", "pca"):
        for f in V8_FRACTIONS:
            rng = np.random.default_rng([8, int(f*100), 0 if kind == "iso" else 1])
            rec = run_kind(lambda i: noise_shape(xs[i], kind, rng, L), f)
            rep["noise"][f"{kind}_{f}"] = rec
            print(kind, f, {q: np.round(rec["rise"][q], 3).tolist() for q in qs}, flush=True)
    prim = {k: rep["noise"][f"{k}_{V8_PRIMARY}"] for k in ("iso", "pca")}
    # 判定档上有窗口校准没到位（实际噪声不到目标）也记失败，不能按欠噪的结果判过
    fail = {k: bool(np.nanmax([x for q in qs for x in prim[k]["rise"][q]]+[-np.inf]) >= V8_LIMIT or not all(prim[k]["calibrated_by_T"]))
            for k in prim}
    # 每个（量，T）各自的判定，判分时按格子用（Codex PEXAM2-2 #1）
    rep["pass_by_T"] = {q: [bool(all((np.isnan(prim[k]["rise"][q][i]) or prim[k]["rise"][q][i] < V8_LIMIT) and prim[k]["calibrated_by_T"][i]
                                     for k in prim)) for i in range(NT)] for q in qs}
    rep["version"] = V8_VERSION
    rep["fail_by_noise"] = fail; rep["pass"] = not any(fail.values())
    rep["sigma2_primary"] = {k: float(np.mean(v["sigma2_mean_by_T"])) for k, v in prim.items()}     # fitnz 用（窗口、T 上 σ² 平均）
    # 结构化扰动（描述，不进判定）：方向 = 同一窗口捷径答卷的 LN 残差 r = LN(z_捷径) − LN(z_真)，保留方向、改幅度，幅度与上面
    # 相同（f × 同窗口“不动”的 LN-L1）。读卷器线性时沿“不动”方向走 f 倍，涨幅 ≈ f，这是该有的反应，不是不鲁棒；看的是同样大小的
    # 扰动换个方向，涨幅比各向同性噪声大多少（gain_vs_iso），以及涨幅随幅度是否单调。
    zmean = np.load(PROBES / f"lib_{tag}_mean_z.npy")
    sc_feat = {"static": sta, "mean": np.broadcast_to(zmean, fut.shape), "linex": lxs}
    rep["structured"] = {}
    for d in V8_DIRECTIONS:
        cur = {}
        for f in V8_FRACTIONS:
            cur[str(f)] = run_kind(lambda i: ln(np.ascontiguousarray(sc_feat[d][:, i]))-xs[i], f)
        iso = prim["iso"]["rise"]; pr = cur[str(V8_PRIMARY)]["rise"]
        cur["gain_vs_iso_primary"] = {q: [p_/i_ if np.isfinite(p_) and np.isfinite(i_) and abs(i_) > 1e-9 else float("nan")
                                          for p_, i_ in zip(pr[q], iso[q])] for q in qs}
        cur["monotone_in_size"] = {q: [bool(all(cur[str(a_)]["rise"][q][i] <= cur[str(b_)]["rise"][q][i]+1e-9
                                                for a_, b_ in zip(V8_FRACTIONS[:-1], V8_FRACTIONS[1:])))
                                       for i in range(NT)] for q in qs}
        rep["structured"][d] = cur
        print("structured", d, {q: np.round(pr[q], 3).tolist() for q in qs}, flush=True)
    rep["lambda_grid"] = LAMBDA_GRID
    (ROOT / "report").mkdir(exist_ok=True)
    out = ROOT / "report" / f"v8_{args.probe}.json"
    out.write_text(json.dumps(rep, indent=1, default=float))
    print("V8", "pass" if rep["pass"] else f"fail {fail}", out, flush=True)


def cmd_fitnz():
    """E5：V8 没过时的读卷器——λ 在“加噪的验证特征”上选（期望意义下，见 select_lambda_multi），名字 linear{n}nz（和 _vel）。
    只用 V8 没过的那几种噪声，量级取 V8 判定档 σ²（逐 T 平均）。其余（库、目标、核、按轨迹 5 折）与 linear{n} 相同。
    加噪期望 SSE 只是挑 λ 的代理（见 select_lambda_multi），合格与否以随后重跑的 V8 为准。"""
    v8 = json.loads(Path(args.from_v8).read_text())
    kinds = [k for k, bad in v8["fail_by_noise"].items() if bad] or ["iso", "pca"]
    noise = {k: v8["sigma2_primary"][k] for k in kinds}
    if "pca" in kinds:
        noise["L"] = token_factor(v8["library"], v8["covn"])
    n = args.n
    P = PROBES; logf = P / "fit_log.json"
    log = json.loads(logf.read_text()) if logf.exists() else {}
    entries = [("lib", t) for t in LIB_IDS[:n]]
    states = {t: load_feat("lib", t)[2] for t in LIB_IDS[:n]}
    prevs = {t: (prev_state(t) if SECOND else None) for t in LIB_IDS[:n]}
    y = np.concatenate([targets(states[t]) for _, t in entries])
    vy = None if vtargets(states[LIB_IDS[0]], prevs[LIB_IDS[0]]) is None else np.concatenate([vtargets(states[t], prevs[t]) for _, t in entries])
    g = np.concatenate([[t]*33 for _, t in entries])
    lib = LibRows(entries, f"{n}")
    r = np.arange(33*n)
    jobs = [(f"linear{n}nz", r, y, g)]+([(f"linear{n}nz_vel", r, vy, g)] if vy is not None else [])
    for name, w, mx, my, rec in stream_fit(lib, "full", jobs, args.tokens, noise=noise):
        rec["noise_cv"] = {k: v for k, v in noise.items() if k != "L"}; rec["from_v8"] = str(args.from_v8)
        if name.endswith("_vel"):
            rec["vel_target"] = VEL_TARGET
        np.savez(P / f"{name}.npz", w=w, mx=mx, my=my); log[name] = rec
        print(name, rec, flush=True)
    logf.write_text(json.dumps(log, indent=1, default=float))



# ------------------------------------------------------------------ E6：拟合库加到饱和再写死
def cmd_v5lib():
    """V5 的库大小曲线（与 pexam2_score.saturation 同一规则：最后一次翻倍每个 T 的感知底比值都 ≥ 0.95 才算饱和），在开答卷之前
    就算，用来决定拟合库要不要再翻倍（E6）。位置和二阶场景的速度都要饱和。结果写 report/v5_lib.json（按库大小累积）。"""
    sizes = sorted(int(x) for x in args.sizes.split(","))
    wins = windows(args.ntest)
    ids = sorted({t for t, _ in wins})
    real = {t: load_feat(f"test{SUFFIX}", t) for t in ids}
    out_f = ROOT / "report" / "v5_lib.json"
    rep_ = json.loads(out_f.read_text()) if out_f.exists() else {}
    if rep_.get("ntest") not in (None, args.ntest) or rep_.get("lambda_grid") not in (None, LAMBDA_GRID) or (rep_ and "lambda_grid" not in rep_):
        rep_ = {}   # 卷面窗口数或 λ 网格变了，旧曲线不可比，从头记
    qs = ["pos"]+(["vel"] if SECOND else [])
    for q in qs:
        cur = rep_.setdefault(q, {}).setdefault("curve", {})
        for n in sizes:
            name = f"linear{n}"+("" if q == "pos" else "_vel")
            check_vel_target([f"linear{n}"])
            pr = Linear(PROBES / f"{name}.npz")
            e = []
            for tid, s_ in wins:
                z, _, st, pv = real[tid]
                tt = [s_+T for T in TIMES]
                truth = targets(st)[tt] if q == "pos" else vtargets(st, pv)[tt]
                e.append(np.linalg.norm(pr(z[tt])-truth, axis=-1))
            cur[str(n)] = dict(floor_by_T=np.mean(e, 0).tolist(), floor_all=float(np.mean(e)))
        ns = sorted(int(k) for k in cur)
        if len(ns) >= 2:
            a, b = cur[str(ns[-1])], cur[str(ns[-2])]
            rep_[q]["ratio_last_doubling_by_T"] = [x/y for x, y in zip(a["floor_by_T"], b["floor_by_T"])]
            rep_[q]["saturated"] = bool(min(rep_[q]["ratio_last_doubling_by_T"]) >= .95)
            rep_[q]["largest"] = ns[-1]
            rep_[q]["compared"] = [ns[-2], ns[-1]]
    rep_["saturated"] = all(rep_[q].get("saturated") for q in qs)
    rep_["ntest"] = args.ntest; rep_["lambda_grid"] = LAMBDA_GRID
    out_f.write_text(json.dumps(rep_, indent=1, default=float))
    print("V5lib", {q: rep_[q].get("ratio_last_doubling_by_T") for q in qs}, "saturated", rep_["saturated"], flush=True)


if __name__ == "__main__":
    {"encode": cmd_encode, "fit": cmd_fit, "answers": cmd_answers, "dphys": cmd_dphys, "v8": cmd_v8, "fitnz": cmd_fitnz, "v5lib": cmd_v5lib}[args.cmd]()

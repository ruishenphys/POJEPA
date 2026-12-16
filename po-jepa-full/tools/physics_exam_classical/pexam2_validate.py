"""Physics-exam validation on the remaining classical-mechanics scenes (prototype; spec
unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §8, same rules as the DW/AD validation in ../scripts/pexam_validate.py).
Uses only the simulator, the renderer and a frozen encoder; never touches any model.
Reference answers come from the repository module po_jepa.physics_exam_classical (branch seg/PEXAM2-classical-scenes).

Data: the classical9 base dataset of each scene, 500 trajectories (train 0-399, validation 400-449, test 450-499).
Probe library = validation segment first, then training trajectories with the smallest ids (spec §3.3).
Second-order scenes are encoded with the two-frame tubelet (tubelet=pair: frames t-1, t); first-order scenes single frame (dup).

usage (WORK defaults to /home/user/work/classical, REPO to /home/user/pojepa/po-jepa-full):
  python pexam2_validate.py --scene S --enc vjepa2 encode --split lib --n 100
  python pexam2_validate.py --scene S --enc vjepa2 encode --split test --n 30
  python pexam2_validate.py --scene S --enc vjepa2 fit --sizes 25,50,100
  python pexam2_validate.py --scene S --enc vjepa2 answers --probe linear100 --reduced --ntest 30 [--also knn100]
"""
import argparse, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--enc", required=True, choices=("dinov2s", "vjepa2"))
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--app", default="base", choices=("base", "blue", "checker"))     # 规格 §8.2 V4：换颜色、换背景
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("encode"); p.add_argument("--split", choices=("lib", "test"), required=True); p.add_argument("--n", type=int, required=True)
p.add_argument("--chunk", type=int, default=16)
p = sub.add_parser("fit"); p.add_argument("--sizes", default="25,50,100"); p.add_argument("--tokens", type=int, default=16)
p.add_argument("--apps", default=""); p.add_argument("--napp", type=int, default=50); p.add_argument("--nbase", type=int, default=0)
p = sub.add_parser("answers"); p.add_argument("--probe", required=True); p.add_argument("--reduced", action="store_true")
p.add_argument("--ntest", type=int, default=30); p.add_argument("--also", default=""); p.add_argument("--chunk", type=int, default=16)
p.add_argument("--truestart", action="store_true")      # 诊断（不进判分）：真定律和参数错定律另从真起点推演一遍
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
    head, count = pc.SCENES[scene].rsplit(":", 1)
    system, _, knobs = head.partition("~")
    knobs = ",".join(x for x in (knobs, APPS[app]) if x)
    v = variants.format(system, variants.parse(system, knobs))
    return f"{system}~{v}:{count}" if v else f"{system}:{count}"


os.environ["PO_JEPA_DATASET"] = dataset_string(args.scene, args.app)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from po_jepa import datasets, physics_exam as pe, systems, tubelet_probe  # noqa: E402
from po_jepa.runtime import state_readout  # noqa: E402

datasets._set_for_tests(datasets.parse(dataset_string(args.scene, args.app)))     # po_jepa was imported before the env var was set
torch.set_num_threads(args.threads)
NAME = args.scene
S = systems.get(NAME)
SPEC = datasets.active()
V = SPEC.knobs
PARAMS = dict(V.params)
SECOND = NAME in pc.SECOND_ORDER
PAIR = SECOND and args.enc == "vjepa2"            # DINOv2 is single-frame: second-order scenes then have no velocity in the features
ROOT = Path(os.environ.get("PEXAM_WORK", "/home/user/work/classical")) / NAME / args.enc
SUFFIX = "" if args.app == "base" else f"_{args.app}"
LIB_IDS = list(SPEC.split_range("validation"))+list(SPEC.split_range("train"))
TEST_IDS = list(SPEC.split_range("test"))
TIMES = pe.TIMES
for d in (f"feat/lib{SUFFIX}", f"feat/test{SUFFIX}", "probes", "answers", "report"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)


def frames_states(tid):
    """→ (隐藏状态 [33,D]（tick 0…32）, 画面 [34,256,256,3]（tick −1…32；一阶场景第 0 帧是 tick 0 的复制，不用）)。"""
    if SECOND:
        st, fr = S.frames_with_prev(tid)
        return st[1:], fr
    st, fr = S.frames(tid)
    return st, np.concatenate((fr[:1], fr))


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


def vtargets(states):
    if NAME == "push":
        return pc.orientation_target(states)
    if SECOND:
        return state_readout.velocity_targets(NAME, states, PARAMS)
    return None


# ------------------------------------------------------------------ encode
def needed_test_ticks(tid):
    out = set()
    for s in datasets.test_start_ticks(tid):
        out |= {max(s-1, 0), s}|{s+T for T in TIMES}
    return sorted(out)


def cmd_encode():
    ids = (LIB_IDS if args.split == "lib" else TEST_IDS)[:args.n]
    d = ROOT / "feat" / f"{args.split}{SUFFIX}"
    t0 = time.time()
    for i, tid in enumerate(ids):
        f = d / f"{tid:04d}.npz"
        if f.exists():
            continue
        st, fr = frames_states(tid)
        ticks = np.arange(33) if args.split == "lib" else np.array(needed_test_ticks(tid))
        z = encode_ticks(fr, ticks, args.chunk)
        tmp = d / f"{tid:04d}.tmp.npz"
        np.savez(tmp, z=z.astype(np.float16), ticks=ticks, states=st); os.replace(tmp, f)
        print(f"{args.split} {i+1}/{len(ids)} tid {tid} {time.time()-t0:.0f}s", flush=True)
    print("done", time.time()-t0, flush=True)


def load_feat(split, tid):
    """split：lib、test、lib_blue、test_checker……（换外观的目录名带后缀）。"""
    d = np.load(ROOT / "feat" / split / f"{tid:04d}.npz")
    z = np.zeros((33,)+d["z"].shape[1:], np.float16); z[d["ticks"]] = d["z"]
    return z, d["ticks"], d["states"]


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

    def __call__(self, z):
        out = []
        for i in range(0, len(z), 128):
            idx = torch.cdist(feats(z[i:i+128], "pool4"), self.x).topk(self.k, largest=False).indices.numpy()
            out.append(self.y[idx].mean(1))
        return np.concatenate(out)


class Reader:
    """位置读出 + （二阶场景）速度读出 / （push）朝向读出。"""
    def __init__(self, name):
        P = ROOT / "probes"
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
        path = ROOT / "probes" / f"_rows_{tag}.f16"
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


def select_lambda_multi(k, ys, groups, folds=state_readout.FOLDS):
    """state_readout.select_lambda 的多目标版（每个目标各自选 λ；只是每折的特征分解共用）。→ [(choice, 全体重拟合的模型)]。"""
    folds = min(folds, len(set(np.asarray(groups).tolist())))
    fold = np.asarray(groups) % folds
    E = state_readout.LAMBDA_EXPONENTS
    sse = [np.zeros(len(E)) for _ in ys]
    for f in range(folds):
        test = np.flatnonzero(fold == f); train = np.flatnonzero(fold != f)
        for j, (y, model) in enumerate(zip(ys, _ridge_fit_multi(k, ys, train))):
            for i, e in enumerate(E):
                pred = tubelet_probe._ridge_predict(k, train, test, model, model[4]*10.**e)
                sse[j][i] += float(((y[test]-pred)**2).sum())
    out = []
    full = _ridge_fit_multi(k, ys, np.arange(len(ys[0])))
    for y, s_, model in zip(ys, sse, full):
        r2 = 1.-s_/float(((y-y.mean(0))**2).sum())
        best = int(np.argmax(r2))
        out.append((dict(best=best, folds=folds, lambda_exponent=float(E[best]), cv_r2=r2.tolist(),
                         at_grid_edge=bool(best in (0, len(E)-1))), model))
    return out


def stream_fit(lib, kind, jobs, tokens):
    """jobs：[(名字, 行下标 [m], 目标 [m,o], 轨迹编号 [m])]。一个核矩阵（全部行）、按 token 段累加；每个任务在自己的行上精确
    中心化、按轨迹 5 折选 λ（state_readout.select_lambda），W = X̃ᵀα 再过一遍 token 段（与 state_readout.fit 同一套数学）。"""
    before = torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision("highest")
    U = lib.units(kind); n = lib.n
    k = torch.zeros(n, n, dtype=torch.float64)
    t0 = time.time()
    for a in range(0, U, tokens):
        x = lib.block(kind, a, min(U, a+tokens))
        x -= x.mean(0)                                   # 只为数值条件；拟合时按各自的行精确中心化
        k += x@x.T
        print(f"gram {kind} {a}/{U} {time.time()-t0:.0f}s", flush=True)
    k = k.numpy()
    sols = []
    groups = {}
    for job in jobs:                                     # 同一批行的任务（位置、速度）共用每折的特征分解
        groups.setdefault(job[1].tobytes(), []).append(job)
    for same in groups.values():
        rows, g = same[0][1], same[0][3]
        kk = k[np.ix_(rows, rows)]
        for (name, _, y, _), (choice, (vecs, evals, proj, mean_y, scale)) in zip(same, select_lambda_multi(kk, [j[2] for j in same], g)):
            lam = scale*10.**choice["lambda_exponent"]
            alpha = vecs@(proj/(evals+lam)[:, None])
            rec = dict(samples=int(len(y)), trajectories=int(len(set(g.tolist()))), lambda_exponent=choice["lambda_exponent"],
                       lambda_at_grid_edge=choice["at_grid_edge"], cv_r2=choice["cv_r2"][choice["best"]])
            sols.append((name, rows, torch.from_numpy(alpha), mean_y, rec))
    del k
    D = U*lib.E
    out = {name: (torch.zeros(D, a_.shape[1], dtype=torch.float64), torch.zeros(D, dtype=torch.float64)) for name, _, a_, _, _ in sols}
    for a in range(0, U, tokens):
        b = min(U, a+tokens)
        x = lib.block(kind, a, b)
        for name, rows, alpha, _, _ in sols:
            xr = x[torch.from_numpy(rows)]; m = xr.mean(0)
            out[name][0][a*lib.E:b*lib.E] = (xr-m).T@alpha; out[name][1][a*lib.E:b*lib.E] = m
    torch.set_float32_matmul_precision(before)
    return [(name, out[name][0].float().numpy(), out[name][1].float().numpy(), mean_y, rec) for name, _, _, mean_y, rec in sols]


def cmd_fit():
    sizes = [int(s) for s in args.sizes.split(",")]
    P = ROOT / "probes"; logf = P / "fit_log.json"
    log = json.loads(logf.read_text()) if logf.exists() else {}
    nmax = max(sizes)
    apps = [a for a in args.apps.split(",") if a]
    base = [("lib", t) for t in LIB_IDS[:nmax]]
    extra = [(f"lib_{a}", t) for a in apps for t in LIB_IDS[:args.napp]]     # 规格 §8.2 V4 的补救：同一批状态换外观的真实帧
    entries = base+extra
    states = {t: np.load(ROOT / "feat" / "lib" / f"{t:04d}.npz")["states"] for t in LIB_IDS[:nmax]}
    for sp, t in extra:                                  # 换外观不改物理：状态必须逐位相同
        assert np.array_equal(np.load(ROOT / "feat" / sp / f"{t:04d}.npz")["states"], states[t]), (sp, t)
    y = np.concatenate([targets(states[t]) for _, t in entries])
    vy = None if vtargets(states[LIB_IDS[0]]) is None else np.concatenate([vtargets(states[t]) for _, t in entries])
    g = np.concatenate([[t]*33 for _, t in entries])
    lib = LibRows(entries, f"{nmax}" + (f"_{'-'.join(apps)}{args.napp}" if apps else ""))
    rows_of = lambda n: np.arange(33*n)
    for kind, prefix in (("full", "linear"), ("coarse8", "coarse8_linear")):
        jobs = []
        for n in (sizes if kind == "full" else [nmax]):
            r = rows_of(n)
            jobs.append((f"{prefix}{n}", r, y[r], g[r]))
            if vy is not None and (kind == "full" or n == nmax):          # 速度探针每档库都拟合，V5 才能看速度（PEXAM2-1 #14）
                jobs.append((f"{prefix}{n}_vel", r, vy[r], g[r]))
        if kind == "full" and apps:
            nb = args.nbase or nmax
            r = np.concatenate((rows_of(nb), np.arange(33*nmax, lib.n)))
            jobs.append((f"linear{nb}app", r, y[r], g[r]))
            if vy is not None:
                jobs.append((f"linear{nb}app_vel", r, vy[r], g[r]))
        jobs = [j for j in jobs if not (P / f"{j[0]}.npz").exists()]
        if not jobs:
            continue
        t0 = time.time()
        for name, w, mx, my, rec in stream_fit(lib, kind, jobs, args.tokens):
            np.savez(P / f"{name}.npz", w=w, mx=mx, my=my); log[name] = rec
            print(name, rec, flush=True)
        logf.write_text(json.dumps(log, indent=1, default=float))
        print(kind, f"{time.time()-t0:.0f}s", flush=True)
    # 第二读卷器（规格 §3.4）：k 近邻，pool4 LN 特征，目标 = 位置（和速度/朝向）拼接（各维按标准差归一后算距离之外的 R²），k 按轨迹 5 折选；
    # 库 = 默认外观的 nmax 条（同时存 §3.5 的最近邻库）；有换外观帧时另存 knn{nbase}app
    knn_jobs = [(f"knn{nmax}", np.arange(33*nmax))]
    if apps:
        nb = args.nbase or nmax
        knn_jobs.append((f"knn{nb}app", np.concatenate((np.arange(33*nb), np.arange(33*nmax, lib.n)))))
    for name, r in knn_jobs:
        if (P / f"{name}.npz").exists():
            continue
        x = torch.cat([torch.from_numpy(np.asarray(lib.z[i:i+33], dtype=np.float32)) for i in r[::33]])
        x = feats(x.numpy(), "pool4")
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
        np.savez(P / f"{name}.npz", x=x.numpy(), y=yy, k=best, split=y.shape[1])
        log[name] = dict(cv_r2_by_k=cv, k=best); logf.write_text(json.dumps(log, indent=1, default=float))
        print(name, cv, best, flush=True)
    # “平均画面”捷径和 V7 的最近邻库按读卷器自己的拟合库存（PEXAM2-1 #11）：lib_<库>_mean_z.npy、lib_<库>_pool4.npy，
    # <库> = 默认外观 n 条（"100"）或带换外观帧的库（"300app"）；文件里记条目清单，读的时候核对
    for tag, r in [(name[3:], rr) for name, rr in knn_jobs]:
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
    laws = pc.law_set(NAME)
    if not reduced:
        return laws
    # 规格 §8.3 缩减集：真定律、15%（全部参数 × 方向）、50%、“不看动作”（V-JEPA 2 在 CPU 上每个答卷约 1.5 秒，其余定性错误留给
    # 完整集；DW/AD 的 DINOv2 验卷在缩减集里也做了全部定性错误）
    return [l for l in laws if l.kind == "action_blind" or l.name == "true" or abs(l.dose) in (pe.THRESHOLD_DOSE, .5)]


def library_tag(probe):
    """读卷器名字 → 它的拟合库（linear100、knn100、coarse8_linear100 → "100"；linear300app、knn300app → "300app"）。"""
    import re
    m = re.search(r"(\d+)(app)?(_vel)?$", probe)
    if m is None:
        raise ValueError(probe)
    return m.group(1)+(m.group(2) or "")


def cmd_answers():
    readers = {args.probe: Reader(args.probe)}
    for r in [x for x in args.also.split(",") if x]:
        readers[r] = Reader(r)
    main = readers[args.probe]
    wins = windows(args.ntest)
    ids = sorted({t for t, _ in wins})
    real = {t: load_feat(f"test{SUFFIX}", t) for t in ids}
    laws = law_list(args.reduced); L = len(laws); NT = len(TIMES)
    tag = library_tag(args.probe)
    lib = torch.from_numpy(np.load(ROOT / "probes" / f"lib_{tag}_pool4.npz")["x"])
    zmean = np.load(ROOT / "probes" / f"lib_{tag}_mean_z.npy")[None]
    nn_dist = lambda z: torch.cdist(feats(z, "pool4"), lib).min(1).values.numpy()
    need, pairs = pc.pair_ticks(TIMES)
    W = len(wins)
    st0 = real[ids[0]][2]
    dp = targets(st0[:1]).shape[1]; dv = 0 if vtargets(st0[:1]) is None else vtargets(st0[:1]).shape[1]
    truth = np.zeros((W, NT, dp)); vtruth = np.zeros((W, NT, dv))
    out = {r: dict(read={k: np.zeros((W, NT, dp)) for k in ("floor", "static", "mean", "linex")},
                   vread={k: np.zeros((W, NT, dv)) for k in ("floor", "static", "mean", "linex")},
                   law=np.zeros((W, L, NT, dp)), vlaw=np.zeros((W, L, NT, dv))) for r in readers}
    nn = {k: np.zeros((W, NT)) for k in ("floor", "static", "mean", "linex")}; law_nn = np.zeros((W, L, NT))
    # 诊断：从仿真器真起点出发的真定律和参数错定律（排查线程 12-16 的建议：比较“读出起点”和“真起点”两种 θ；不进主判分）
    tlaws = [l for l in laws if l.kind == ""] if args.truestart else []          # 真定律 + 只改参数的定律
    TL = len(tlaws)
    tout = {r: dict(law=np.zeros((W, TL, NT, dp)), vlaw=np.zeros((W, TL, NT, dv))) for r in readers}
    clipped = 0; t0 = time.time()
    for w, (tid, s) in enumerate(wins):
        z, ticks, st = real[tid]
        assert all(t in set(ticks.tolist()) for t in [s]+[s+T for T in TIMES])
        y = targets(st); truth[w] = y[[s+T for T in TIMES]]
        if dv:
            vtruth[w] = vtargets(st)[[s+T for T in TIMES]]
        fut = z[[s+T for T in TIMES]]
        prev = z[s-1] if s > 0 else z[s]
        lx = np.stack([z[s].astype(np.float32)+T*(z[s].astype(np.float32)-prev) for T in TIMES])
        shortcuts = {"floor": fut, "static": np.repeat(z[s:s+1], NT, 0), "mean": np.repeat(zmean, NT, 0), "linex": lx}
        for k, zz in shortcuts.items():
            nn[k][w] = nn_dist(zz)
            for r, R in readers.items():
                out[r]["read"][k][w], out[r]["vread"][k][w] = R(zz)
        # 参照答卷：从主读卷器读出的起点出发（规格 §5.2），按定律推演，渲染，编码，读
        p0, v0 = main(z[s:s+1])
        q0, bad = pc.start_state(NAME, V, p0[0], v0[0] if (SECOND and dv) else (np.zeros(dp) if SECOND else None),
                                 v0[0] if NAME == "push" else None)
        clipped += bad
        u = systems.applied_ticks(tid, V, systems.commanded_controls(tid))[s:s+max(TIMES)]
        cur, prv = [], []
        for law in laws:
            traj = pc.simulate(NAME, V, q0, u, law, max(TIMES))
            img = pc.render(S, V, tid, traj[need], s+np.array(need))
            cur += [img[b] for a, b in pairs]; prv += [img[a] for a, b in pairs]
        zz = encode_pairs(np.stack(cur), np.stack(prv), args.chunk)
        law_nn[w] = nn_dist(zz).reshape(L, NT)
        for r, R in readers.items():
            a, b = R(zz)
            out[r]["law"][w] = a.reshape(L, NT, dp); out[r]["vlaw"][w] = b.reshape(L, NT, dv)
        if TL:
            cur, prv = [], []
            for law in tlaws:
                traj = pc.simulate(NAME, V, st[s], u, law, max(TIMES))
                img = pc.render(S, V, tid, traj[need], s+np.array(need))
                cur += [img[b] for a, b in pairs]; prv += [img[a] for a, b in pairs]
            zz = encode_pairs(np.stack(cur), np.stack(prv), args.chunk)
            for r, R in readers.items():
                a, b = R(zz)
                tout[r]["law"][w] = a.reshape(TL, NT, dp); tout[r]["vlaw"][w] = b.reshape(TL, NT, dv)
        print(f"answers {args.probe} window {w+1}/{W} {time.time()-t0:.0f}s", flush=True)
    names = np.array([l.name for l in laws])
    for r in readers:
        tag = f"{r}_from_{args.probe}{SUFFIX}{'_reduced' if args.reduced else ''}_n{args.ntest}"
        o = out[r]
        np.savez(ROOT / "answers" / f"{tag}.npz", truth=truth, vtruth=vtruth, law_read=o["law"], vlaw_read=o["vlaw"], law_nn=law_nn,
                 laws=names, wins=np.array(wins), clipped=clipped, start_reader=args.probe, reader=r,
                 **{f"read_{k}": x for k, x in o["read"].items()}, **{f"vread_{k}": x for k, x in o["vread"].items()},
                 **{f"nn_{k}": x for k, x in nn.items()},
                 tlaws=np.array([l.name for l in tlaws]), tlaw_read=tout[r]["law"], tvlaw_read=tout[r]["vlaw"])
        print("saved", tag, "clipped", clipped, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"encode": cmd_encode, "fit": cmd_fit, "answers": cmd_answers}[args.cmd]()

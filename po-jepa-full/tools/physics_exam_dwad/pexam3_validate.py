"""PEXAM3: re-validate the physics exam on double well (gain=4), advection-diffusion and wave under spec §11
(2026-12-16 corrections) — evaluation only; uses the simulator, the renderer and a frozen encoder, never a model.

Spec: project folder unified-plan/physics-exam/2026-12-15_physics-exam-spec.md, §11.1–§11.8 win over §1–§10.
What changed against the 12-15 prototype (unified-plan/physics-exam/scripts/pexam_validate.py):
- every reference law starts from the simulator's TRUE state at s (§11.1); the read-start oracle is kept as a descriptive answer;
- the law set is the 16 random directions x p (§11.2) + per-parameter +-p (descriptive) + qualitative errors;
- each window is simulated under the original action u and the donor action u' (Q-cf, §11.4) in one pass;
- four readers read every answer: fine linear, fine second reader, coarse 8x8 linear, coarse second reader (§11.7, §11.8);
  second reader = k-NN for double well, a 2-layer MLP for the field scenes (AD and, by the same field reader, wave — E8).

usage (one scene at a time; outputs under $PEXAM_WORK/<scene>/dinov2s):
  python -I pexam3_validate.py --scene dw|ad|wave encode --split lib|test|train [--app base|blue|checker] [--n N]
  python -I pexam3_validate.py --scene ... fitlinear --grid fine|coarse --extra 100 --apps blue,checker --napp 50
  python -I pexam3_validate.py --scene ... fitlinear --grid fine --nlib 25          (V5 saturation points, no extra)
  python -I pexam3_validate.py --scene ... fitsecond --grid fine|coarse --extra 100 --apps blue,checker --napp 50
  python -I pexam3_validate.py --scene ... answers [--app base|blue|checker] [--ntest 60] [--reduced]
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True, choices=("dw", "ad", "wave"))
ap.add_argument("--enc", default="dinov2s", choices=("dinov2s",))
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--repo", default=os.environ.get("PEXAM_REPO", str(Path(__file__).resolve().parents[2])))
ap.add_argument("--work", default=os.environ.get("PEXAM_WORK", "/home/user/work3"))
ap.add_argument("--prand", default=None, choices=("train", "combo", "extrap"),
                help="PEXAM5 (spec §13): exam on <scene>~prand=<mode>; readers from the prand=train library, shared by the tiers")
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("encode"); p.add_argument("--split", choices=("lib", "test", "train"), required=True)
p.add_argument("--app", default="base"); p.add_argument("--n", type=int, default=None)
for name in ("fitlinear", "fitsecond"):
    p = sub.add_parser(name); p.add_argument("--grid", choices=("fine", "coarse"), default="fine")
    p.add_argument("--nlib", type=int, default=200); p.add_argument("--extra", type=int, default=0)
    p.add_argument("--apps", default=""); p.add_argument("--napp", type=int, default=50); p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--keep-kernel", action="store_true", help="fitlinear: cache the kernel for fitnz")
    p.add_argument("--wd", type=float, default=None, help="MLP: run the 5-fold CV of one weight decay only (parallel jobs)")
    p.add_argument("--final", action="store_true", help="MLP: pick the weight decay from the saved CV results and fit on the library")
p = sub.add_parser("v8"); p.add_argument("--grid", choices=("fine", "coarse"), required=True); p.add_argument("--probe", required=True)
p.add_argument("--ntest", type=int, default=60)
p.add_argument("--nlib", type=int, default=200); p.add_argument("--extra", type=int, default=100)
p.add_argument("--apps", default="blue,checker"); p.add_argument("--napp", type=int, default=50)
p = sub.add_parser("fitnz"); p.add_argument("--grid", choices=("fine", "coarse"), required=True)
p.add_argument("--nlib", type=int, default=200); p.add_argument("--extra", type=int, default=100)
p.add_argument("--apps", default="blue,checker"); p.add_argument("--napp", type=int, default=50)
p.add_argument("--force", action="store_true", help="fit even if V8 passed (smoke tests)"); p.add_argument("--ntest", type=int, default=60)
p = sub.add_parser("floors"); p.add_argument("--probes", required=True); p.add_argument("--ntest", type=int, default=60)
for name in ("answers", "readsecond", "dphys"):
    p = sub.add_parser(name); p.add_argument("--app", default="base"); p.add_argument("--ntest", type=int, default=60)
    p.add_argument("--reduced", action="store_true"); p.add_argument("--tag", default="300app")
    p.add_argument("--nlib", type=int, default=200); p.add_argument("--extra", type=int, default=100)
args = ap.parse_args()

SCENE = {"dw": ("double_well~gain=4:2000", "double_well", "gain=4"), "ad": ("advection_diffusion:2000", "advection_diffusion", ""),
         "wave": ("wave:2000", "wave", "")}
sys.path.insert(0, str(Path(args.repo) / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prand_paths  # noqa: E402
if args.prand:                     # PEXAM5 (spec §13): per-trajectory parameters
    SCENE = {k: (prand_paths.DATASETS[k].format(m=args.prand), SCENE[k][1], prand_paths.KNOBS[k].format(m=args.prand))
             for k in prand_paths.DATASETS}
    if args.scene not in SCENE:
        raise SystemExit(f"{args.scene}: no per-trajectory parameter table (prand is for {tuple(SCENE)})")
os.environ["PO_JEPA_DATASET"] = SCENE[args.scene][0]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from po_jepa import datasets, physics_exam as pe, physics_exam_inputs, systems, variants  # noqa: E402
from po_jepa.runtime import state_readout  # noqa: E402

torch.set_num_threads(args.threads)
NAME = SCENE[args.scene][1]
S = systems.get(NAME)
SPEC = datasets.active()
V = SPEC.knobs
FIELD = NAME in ("advection_diffusion", "wave")
APPS = {"base": "", "blue": "color=blue", "checker": "background=checker"}
ROOT, LIB_ROOT = prand_paths.roots(args.work, args.scene, args.enc, args.prand)
PROBES = LIB_ROOT / "probes"       # PEXAM5: the readers are fitted once (prand=train or the fixed-parameter scene) and shared
if args.prand in ("combo", "extrap") and args.cmd in ("fitlinear", "fitsecond", "fitnz"):
    raise SystemExit("spec §13.2: readers are fitted on the prand=train library only (run with --prand train)")
if args.prand in ("combo", "extrap") and args.cmd == "encode" and args.split != "test":
    raise SystemExit("spec §13.2: the fitting library is the prand=train one; combo/extrap encode only their test split")
LIB_IDS = list(SPEC.split_range("validation"))          # 1600..1799
TEST_IDS = list(SPEC.split_range("test"))               # 1800..1999
TRAIN_IDS = list(SPEC.split_range("train"))             # 0..1599 (spec §3.3: extra library = smallest training ids)
TIMES = pe.TIMES
T8 = max(TIMES)
MLP_SEED = 20261216
MLP_WD = (1e-4, 1e-3, 1e-2)


def variant_for(app):
    knobs = ",".join(x for x in (SCENE[args.scene][2], APPS[app]) if x)
    return variants.parse(NAME, knobs)


def full_states(tid):
    """(hidden states [33,d] (readout target source), simulator states [33,...] that the renderer and the law simulators take)."""
    st, _ = S.frames(tid)
    if NAME == "advection_diffusion":
        return st, S.fields(tid)
    if NAME == "wave":
        return st, S.variant_trajectory(tid, V)
    return st, st


def states_only(tid):
    """same (hidden, simulator) states as full_states, WITHOUT rendering (spec §12.1, §12.6; Codex PEXAM4 #7): the branches of
    System.frames / AdvectionDiffusion.frames / SecondOrderSystem.frames up to the draw call."""
    if V.resampled():
        raise ValueError("time-resampled datasets are not supported by the simulator-only replay")
    if NAME == "advection_diffusion":
        f = S.fields(tid) if V.is_default else S.variant_fields(tid, V)
        return f.reshape(f.shape[0], 16, 16, 16, 16).mean((2, 4)).reshape(f.shape[0], -1), f
    if NAME == "wave":
        full = S.variant_trajectory(tid, V)
        return S.hidden(full), full
    st = S.reference_trajectory(tid) if V.is_default else S.variant_trajectory(tid, V)
    return st, st


def feat_dir(split, app):
    return (ROOT if split == "test" else LIB_ROOT) / "feat" / f"{split}_{app}"


ENC = None


def encode(frames, chunk=32):
    global ENC
    if ENC is None:
        import encoders
        ENC = encoders.load(args.enc, args.threads)[0]
    return np.concatenate([ENC(frames[i:i+chunk]) for i in range(0, len(frames), chunk)]).astype(np.float32)


# ------------------------------------------------------------------ features of the two grids (spec §3.1, §3.4, §4.5, §11.8)
def ln(z):
    z = torch.as_tensor(z).float()
    return F.layer_norm(z, (z.shape[-1],), eps=state_readout.LN_EPS)


def grid_tokens(z, grid):
    """[n,256,e] raw tokens -> per-token LN tokens on the grid: fine 16x16, coarse 8x8 (raw 2x2 block mean, then LN)."""
    z = torch.as_tensor(z).float(); n, _, e = z.shape
    if grid == "fine":
        return ln(z).reshape(n, 16, 16, e)
    return ln(z.reshape(n, 8, 2, 8, 2, e).mean((2, 4))).reshape(n, 8, 8, e)


def feats_full(z, grid):
    x = grid_tokens(z, grid); return x.reshape(x.shape[0], -1)


def feats_pool4(z, grid):
    """second-reader input: the grid's LN tokens averaged to 4x4 (fine 4x4 blocks, coarse 2x2 blocks), flattened."""
    x = grid_tokens(z, grid); n, g, _, e = x.shape; b = g//4
    return x.reshape(n, 4, b, 4, b, e).mean((2, 4)).reshape(n, -1)


def targets(states):
    return state_readout.targets(NAME, states, dict(V.params))


# ------------------------------------------------------------------ encode real frames
def cmd_encode():
    ids = {"lib": LIB_IDS, "test": TEST_IDS, "train": TRAIN_IDS}[args.split]
    ids = ids[:args.n] if args.n else ids
    d = feat_dir(args.split, args.app); d.mkdir(parents=True, exist_ok=True)
    v = variant_for(args.app)
    t0 = time.time()
    for i, tid in enumerate(ids):
        f = d / f"{tid:04d}.npy"
        if f.exists():
            continue
        st, full = full_states(tid)
        fr = pe.render(S, v, tid, full, np.arange(33))
        if args.app == "base":
            _, fr0 = S.frames(tid); assert np.array_equal(fr, fr0), "render path differs from frames()"
        z = encode(fr)
        np.save(d / f"{tid:04d}.tmp.npy", z.astype(np.float16)); os.replace(d / f"{tid:04d}.tmp.npy", f)
        np.save(d / f"{tid:04d}.states.npy", st)
        if i % 20 == 0:
            print(f"{args.scene} {args.split} {args.app} {i+1}/{len(ids)} {time.time()-t0:.0f}s", flush=True)
    print("done", time.time()-t0, flush=True)


def library(nlib, extra, apps, napp):
    ids = [("lib", "base", t) for t in LIB_IDS[:nlib]]+[("train", "base", t) for t in TRAIN_IDS[:extra]]
    for a in [a for a in apps.split(",") if a]:          # spec §8.2 V4 remedy: appearance frames of the first napp validation ids
        ids += [("lib", a, t) for t in LIB_IDS[:napp]]
    return ids


def probe_name(kind, grid, nlib, extra, apps):
    n = nlib+extra
    return f"{kind}_{grid}_{n}{'app' if apps else ''}"


# ------------------------------------------------------------------ linear probe (spec §3.1), streamed dual ridge
LAMBDA_EXPONENTS = tuple(np.arange(-12., 4.01, .5))     # spec §11.9 ②: grid 10^-12 ... 10^4 (replaces §3.1's 10^-7 ... 10^2)


def select_lambda_ext(k, y, groups, noise=()):
    """state_readout.select_lambda on the §11.9 grid (pooled CV R^2 over folds tid mod 5), plus
    - the lambda range CV cannot tell from the best (§11.9 ②): exponents whose per-fold SSE excess over the best has a paired
      t < 2 (5 folds), the contiguous run around the best; its two ends are fitted as descriptive readers;
    - noise (E5 / V8 'nz' reader): [(kc, s2)], the expected extra test SSE when the validation features get zero-mean noise of
      covariance s2*C: n_test * s2 * tr(alpha^T Kc~ alpha), Kc~ the train-centred X C X^T (iso: C = I, kc = k); kinds averaged
      (same formula as pexam2_validate.select_lambda_multi)."""
    from po_jepa import tubelet_probe
    E = LAMBDA_EXPONENTS
    fold = np.asarray(groups) % 5
    sse = np.zeros((5, len(E)))
    for f in range(5):
        test = np.flatnonzero(fold == f); train = np.flatnonzero(fold != f)
        model = tubelet_probe._ridge_fit(k, y, train)
        kcs = [(tubelet_probe.centered(kc, train, train, train), s2) for kc, s2 in noise]
        for i, e in enumerate(E):
            lam = model[4]*10.**e
            pred = tubelet_probe._ridge_predict(k, train, test, model, lam)
            sse[f, i] = float(((y[test]-pred)**2).sum())
            if kcs:
                vecs, evals, proj = model[:3]
                alpha = vecs@(proj/(evals+lam)[:, None])
                sse[f, i] += len(test)*float(np.mean([s2*np.trace(alpha.T@kc@alpha) for kc, s2 in kcs]))
    r2 = 1.-sse.sum(0)/float(((y-y.mean(0))**2).sum())
    best = int(np.argmax(r2))
    d = sse-sse[:, [best]]
    sd = d.std(0, ddof=1); tstat = np.where(sd > 0, d.mean(0)/(sd/np.sqrt(5)), np.where(d.mean(0) > 0, np.inf, 0.))
    same = tstat < 2.
    lo = best
    while lo > 0 and same[lo-1]:
        lo -= 1
    hi = best
    while hi < len(E)-1 and same[hi+1]:
        hi += 1
    return dict(best=best, lambda_exponent=float(E[best]), cv_r2=r2.tolist(), at_grid_edge=bool(best in (0, len(E)-1)),
                lo=lo, hi=hi, lambda_lo=float(E[lo]), lambda_hi=float(E[hi]), exponents=list(E))


class LibRows:
    """the grid's LN features of a fitting library, streamed from disk by column blocks (token-aligned)."""

    def __init__(self, ids, g):
        self.ids = ids; self.g = g; self.n = 33*len(ids)
        self.D = feats_full(np.load(feat_dir("lib", "base") / f"{LIB_IDS[0]:04d}.npy")[:1], g).shape[1]
        self.E = 384
        self.chunk = self.E*21

    def rows(self, c0, c1):
        out = np.empty((self.n, c1-c0), dtype=np.float64)
        for i, (sp, a, t) in enumerate(self.ids):
            out[i*33:(i+1)*33] = feats_full(np.load(feat_dir(sp, a) / f"{t:04d}.npy"), self.g)[:, c0:c1].double().numpy()
        return out

    def blocks(self):
        for c0 in range(0, self.D, self.chunk):
            yield c0, min(self.D, c0+self.chunk)


def solve(k, y, exps):
    from po_jepa import tubelet_probe
    fit_rows = np.arange(len(y))
    vecs, evals, proj, mean_y, scale = tubelet_probe._ridge_fit(k, y, fit_rows)
    out = []
    for e in exps:
        alpha = vecs@(proj/(evals+scale*10.**e)[:, None])
        pred = tubelet_probe.centered(k, fit_rows, fit_rows, fit_rows)@alpha+mean_y
        out.append((alpha, 1-float(((y-pred)**2).sum())/float(((y-y.mean(0))**2).sum())))
    return out, mean_y


def write_probes(lib, mean, alphas, names, mean_y):
    ws = [np.zeros((lib.D, alphas[0].shape[1])) for _ in alphas]
    for c0, c1 in lib.blocks():
        xc = lib.rows(c0, c1)-mean[c0:c1]
        for w, a in zip(ws, alphas):
            w[c0:c1] = xc.T@a
    for w, nm in zip(ws, names):
        np.savez(PROBES / f"{nm}.npz", w=w.astype(np.float32), mx=mean.astype(np.float32), my=mean_y)


def cmd_fitlinear():
    """Same math as state_readout.fit (globally centred kernel, CV over tid mod 5, tubelet_probe._ridge_fit, W = X~^T alpha), with
    the feature axis streamed from disk (13 200 samples in 15 GB), on the §11.9 lambda grid. Also writes the two readers at the
    ends of the CV-indistinguishable lambda range (<name>_lamlo, <name>_lamhi; descriptive) and caches the kernel for fitnz."""
    ids = library(args.nlib, args.extra, args.apps, args.napp)
    g = args.grid; lib = LibRows(ids, g)
    y = np.concatenate([targets(np.load(feat_dir(sp, "base") / f"{t:04d}.states.npy")) for sp, _, t in ids])
    grp = np.concatenate([[t]*33 for _, _, t in ids])     # appearance copies of a trajectory share its fold
    t0 = time.time()
    mean = np.zeros(lib.D); k = np.zeros((lib.n, lib.n))
    for c0, c1 in lib.blocks():
        xc = lib.rows(c0, c1); mean[c0:c1] = xc.mean(0); xc -= mean[c0:c1]; k += xc@xc.T
    choice = select_lambda_ext(k, y, grp)
    E = LAMBDA_EXPONENTS
    (alphas_r2, mean_y) = solve(k, y, [E[choice["best"]], E[choice["lo"]], E[choice["hi"]]])
    name = probe_name("linear", g, args.nlib, args.extra, args.apps)
    (PROBES).mkdir(parents=True, exist_ok=True)
    if args.keep_kernel:                   # the formal library: keep the kernel for the nz reader (spec §11.9 V8)
        np.save(PROBES / f"kernel_{name}.npy", k); np.savez(PROBES / f"kernel_{name}_meta.npz", mean=mean, y=y, grp=grp)
    del k
    write_probes(lib, mean, [a for a, _ in alphas_r2], [name, f"{name}_lamlo", f"{name}_lamhi"], mean_y)
    rec = dict(samples=int(len(y)), trajectories=len(ids), appearance_libraries=args.apps, grid=g,
               lambda_exponent=choice["lambda_exponent"], lambda_at_grid_edge=choice["at_grid_edge"],
               lambda_range=[choice["lambda_lo"], choice["lambda_hi"]], cv_r2=choice["cv_r2"][choice["best"]],
               fit_r2=alphas_r2[0][1], cv_r2_by_exponent=dict(zip([float(e) for e in E], choice["cv_r2"])))
    log_fit(name, rec); print("fitlinear", name, {k_: v for k_, v in rec.items() if k_ != "cv_r2_by_exponent"}, f"{time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ V8 (spec §11.9): reader robustness to model-sized feature errors
V8_FRACTIONS = (.3, .6, 1.)       # noise size = fraction x the same window's static-shortcut LN-L1 (per T)
V8_PRIMARY = .6
V8_LIMIT = .10                    # floor rise < 10 % of the cell's range (e_static - e_floor)


def token_factor(g, ids=None):
    """L with C = L L^T, C the covariance of the grid's LN tokens over the fitting library (spec §11.9: "拟合库 token 特征协方差";
    Codex PEXAM3-fix1 #5: the whole library — validation, extra training ids and appearance copies — not a subset), normalised to
    tr C = E (mean per-component variance 1). Cached per library."""
    ids = library(200, 100, "blue,checker", 50) if ids is None else ids
    tag = f"{len(ids)}_{hashlib.sha256(repr(ids).encode()).hexdigest()[:12]}"
    f = PROBES / f"tokcov_{g}_{tag}.npz"
    if f.exists():
        return np.load(f)["L"]
    acc = None; m = None; cnt = 0
    for sp, a, t in ids:
        x = grid_tokens(np.load(feat_dir(sp, a) / f"{t:04d}.npy"), g).reshape(-1, 384).double()
        acc = x.T@x if acc is None else acc+x.T@x; m = x.sum(0) if m is None else m+x.sum(0); cnt += len(x)
    m = m/cnt; C = (acc/cnt-torch.outer(m, m)).numpy(); C *= C.shape[0]/np.trace(C)
    ev, U = np.linalg.eigh(C)
    L = (U*np.sqrt(np.clip(ev, 0., None))).astype(np.float32)
    np.savez(f, L=L, eigvals=ev, ids=np.array([f"{sp}/{a}/{t}" for sp, a, t in ids]))
    return L


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ln_mae(a, b):
    return float((ln(a)-ln(b)).abs().mean())


def cmd_v8():
    """spec §11.9 V8: noise on the real future features (grid LN tokens): iso sigma*g and token-covariance sigma*g L^T, fixed noise
    samples per (kind, fraction, T); sigma calibrated so that LN-L1(LN(x + noise), x) is within 1 % of fraction x the static
    shortcut's LN-L1 (at most 50 iterations, otherwise the size fails). Pass per T: at the 0.6 size both kinds' floor rise
    (e_noisy - e_f)/(e_static - e_f) < 10 %."""
    g = args.grid; name = args.probe
    R = Linear(PROBES / f"{name}.npz", g)
    wins = windows(args.ntest); NT = len(TIMES); W = len(wins)
    fut, sta, tru = [], [], []
    for tid, s in wins:
        z = np.load(feat_dir("test", "base") / f"{tid:04d}.npy").astype(np.float32)
        y = targets(np.load(feat_dir("test", "base") / f"{tid:04d}.states.npy"))
        tk = [s+T for T in TIMES]
        fut.append(grid_tokens(z[tk], g)); sta.append(grid_tokens(np.repeat(z[s:s+1], NT, 0), g)); tru.append(y[tk])
    fut = torch.stack(fut); sta = torch.stack(sta); tru = np.stack(tru)          # [W, NT, gg, gg, E]
    L = torch.from_numpy(token_factor(g, library(args.nlib, args.extra, args.apps, args.napp)))

    def read(tok):                       # grid LN tokens [W, gg, gg, E] -> reading (reader re-applies LN, as on real tokens)
        x = ln(tok).reshape(tok.shape[0], -1).double()
        return ((x-R.mx)@R.w).numpy()+R.my
    err = lambda r, i: float(np.linalg.norm(r-tru[:, i], axis=-1).mean())
    wmae = lambda a, b: (ln(a)-ln(b)).abs().reshape(a.shape[0], -1).mean(1)        # LN-L1 per window [W]
    floor = [err(read(fut[:, i]), i) for i in range(NT)]; static = [err(read(sta[:, i]), i) for i in range(NT)]
    smae = [wmae(fut[:, i], sta[:, i]) for i in range(NT)]
    rep = dict(probe=name, probe_sha256=file_sha(PROBES / f"{name}.npz"), grid=g, windows=[list(map(int, w)) for w in wins],
               fractions=list(V8_FRACTIONS), primary=V8_PRIMARY, limit=V8_LIMIT, floor=floor, static=static,
               static_ln_mae_mean=[float(x.mean()) for x in smae], noise={})
    for kind in ("iso", "pca"):
        for fr in V8_FRACTIONS:
            rows = []
            for i in range(NT):
                gen = torch.Generator().manual_seed(8000+int(fr*100)*10+i+(0 if kind == "iso" else 5000))
                noise = torch.randn(fut[:, i].shape, generator=gen)
                if kind == "pca":
                    noise = noise@L.T
                # spec §11.9: size = the SAME window's static LN-L1 x fraction (Codex PEXAM3-fix1 #2): sigma per window, each window
                # calibrated to within 1 % in at most 50 iterations; a zero or non-finite target cannot be calibrated (#6)
                target = fr*smae[i]
                valid = torch.isfinite(target) & (target > 0)
                sigma = torch.where(valid, target/.798, torch.zeros_like(target)); done = torch.zeros_like(valid)
                bshape = (-1,)+(1,)*(fut[:, i].dim()-1)
                for it in range(50):
                    got = wmae(fut[:, i]+sigma.view(bshape)*noise, fut[:, i])
                    done = valid & ((got/torch.where(valid, target, torch.ones_like(target))-1).abs() < .01)
                    if bool(done[valid].all()):
                        break
                    sigma = torch.where(valid & ~done, sigma*target/got.clamp_min(1e-12), sigma)
                ok = bool(valid.all() and done.all())
                e = err(read(fut[:, i]+sigma.view(bshape)*noise), i)
                rng_ = static[i]-floor[i]
                rows.append(dict(sigma_mean=float(sigma.mean()), sigma2_mean=float((sigma**2).mean()), windows_calibrated=int(done.sum()),
                                 windows_invalid_target=int((~valid).sum()), calibrated=ok, iterations=it+1,
                                 ln_mae_ratio_max_dev=float(((got/target)-1).abs()[valid].max()) if bool(valid.any()) else float("nan"),
                                 err=e, rise=(e-floor[i])/rng_ if rng_ > 0 else float("nan")))
            rep["noise"][f"{kind}_{fr}"] = rows
            print("V8", name, kind, fr, [round(r["rise"], 4) for r in rows], flush=True)
    rep["pass_by_T"] = {T: bool(all(rep["noise"][f"{k}_{V8_PRIMARY}"][i]["calibrated"] and rep["noise"][f"{k}_{V8_PRIMARY}"][i]["rise"] < V8_LIMIT
                                    for k in ("iso", "pca"))) for i, T in enumerate(TIMES)}
    rep["fail_kinds"] = [k for k in ("iso", "pca") if not all(r["calibrated"] and r["rise"] < V8_LIMIT for r in rep["noise"][f"{k}_{V8_PRIMARY}"])]
    rep["sigma2_primary"] = {k: float(np.mean([r["sigma2_mean"] for r in rep["noise"][f"{k}_{V8_PRIMARY}"]])) for k in ("iso", "pca")}
    rep["library"] = [args.nlib, args.extra, args.apps, args.napp]
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / f"v8_{name}_n{args.ntest}.json").write_text(json.dumps(rep, indent=1, default=float))
    print("V8", name, rep["pass_by_T"], "fail kinds", rep["fail_kinds"], flush=True)


def cmd_fitnz():
    """spec §11.9 / E5: when V8 fails, lambda is chosen on noise-perturbed validation features (expected SSE, see
    select_lambda_ext) with the failing kinds at the V8 0.6 size (sigma^2 averaged over T); same library, kernel and folds.
    Writes linear_<grid>_<tag>nz; V8 is then re-run on it and decides."""
    g = args.grid; base = probe_name("linear", g, args.nlib, args.extra, args.apps)
    v8 = json.loads((ROOT / "report" / f"v8_{base}_n{args.ntest}.json").read_text())
    if not v8["fail_kinds"] and not args.force:
        print("fitnz: V8 passed, no nz reader needed", flush=True); return
    kinds = v8["fail_kinds"] or ["iso", "pca"]
    k = np.load(PROBES / f"kernel_{base}.npy"); meta = np.load(PROBES / f"kernel_{base}_meta.npz")
    y, grp, mean = meta["y"], meta["grp"], meta["mean"]
    ids = library(args.nlib, args.extra, args.apps, args.napp); lib = LibRows(ids, g)
    noise = []
    if "iso" in kinds:
        noise.append((k, v8["sigma2_primary"]["iso"]))
    if "pca" in kinds:                      # X C X^T with C = L L^T acting on every token's E-vector
        L = token_factor(g, ids).astype(np.float64); kc = np.zeros_like(k)
        for c0, c1 in lib.blocks():
            xc = lib.rows(c0, c1)-mean[c0:c1]
            xl = (xc.reshape(lib.n, -1, 384)@L).reshape(lib.n, -1); kc += xl@xl.T
        noise.append((kc, v8["sigma2_primary"]["pca"]))
    t0 = time.time()
    choice = select_lambda_ext(k, y, grp, noise)
    E = LAMBDA_EXPONENTS
    res, mean_y = solve(k, y, [E[choice["best"]], E[choice["lo"]], E[choice["hi"]]]); a, r2 = res[0]
    del k, noise
    # Codex PEXAM3-fix1 #4: the nz reader's own CV-indistinguishable range ends (descriptive, compared against the nz reader)
    write_probes(lib, mean, [x for x, _ in res], [f"{base}nz", f"{base}nz_lamlo", f"{base}nz_lamhi"], mean_y)
    log_fit(f"{base}nz", dict(noise_kinds=kinds, sigma2={k_: v8["sigma2_primary"][k_] for k_ in kinds}, lambda_exponent=choice["lambda_exponent"],
                              lambda_at_grid_edge=choice["at_grid_edge"], lambda_range=[choice["lambda_lo"], choice["lambda_hi"]],
                              cv_r2_noisy=choice["cv_r2"][choice["best"]], fit_r2=r2, from_v8_sha256=file_sha(ROOT / "report" / f"v8_{base}_n{args.ntest}.json")))
    print("fitnz", base, kinds, choice["lambda_exponent"], f"{time.time()-t0:.0f}s", flush=True)


def log_fit(name, rec):
    logf = PROBES / "fit_log.json"; log = json.loads(logf.read_text()) if logf.exists() else {}
    log[name] = rec; logf.write_text(json.dumps(log, indent=1, default=float))


# ------------------------------------------------------------------ second readers (spec §3.4, §11.7, §11.8)
class MLP(torch.nn.Module):
    def __init__(self, d, out):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Linear(512, out))

    def forward(self, x):
        return self.net(x)


def train_mlp(x, y, wd, epochs=200, batch=256):
    """spec §11.7: 2-layer MLP (hidden 512, GELU), MSE, AdamW lr 1e-3, 200 epochs, batch 256, seed 20261216."""
    torch.manual_seed(MLP_SEED)
    m = MLP(x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
    gen = torch.Generator().manual_seed(MLP_SEED)
    yt = torch.as_tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=gen)
        for i in range(0, len(x), batch):
            b = perm[i:i+batch]
            loss = F.mse_loss(m(x[b]), yt[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m.eval()


def cmd_fitsecond():
    ids = library(args.nlib, args.extra, args.apps, args.napp); g = args.grid
    x = torch.cat([feats_pool4(np.load(feat_dir(sp, a) / f"{t:04d}.npy"), g) for sp, a, t in ids])
    y = np.concatenate([targets(np.load(feat_dir(sp, "base") / f"{t:04d}.states.npy")) for sp, _, t in ids])
    fold = np.concatenate([[t]*33 for _, _, t in ids]) % 5
    sst = float(((y-y.mean(0))**2).sum()); cv = {}; best = None; t0 = time.time()
    (PROBES).mkdir(parents=True, exist_ok=True)
    if not FIELD:            # k-NN, k in {1,3,5,10} by 5-fold over tid mod 5
        for k in (1, 3, 5, 10):
            sse = 0.
            for f in range(5):
                te = np.flatnonzero(fold == f); tr = np.flatnonzero(fold != f)
                for i in range(0, len(te), 2048):
                    tt = te[i:i+2048]
                    idx = torch.cdist(x[tt], x[tr]).topk(k, largest=False).indices.numpy()
                    sse += float(((y[tr][idx].mean(1)-y[tt])**2).sum())
            cv[k] = 1-sse/sst
            if best is None or cv[k] > cv[best]:
                best = k
        name = probe_name("knn", g, args.nlib, args.extra, args.apps)
        np.savez(PROBES / f"{name}.npz", x=x.numpy(), y=y, k=best)
    else:                    # MLP, weight decay by the same 5-fold
        name = probe_name("mlp", g, args.nlib, args.extra, args.apps)
        cvf = lambda wd: PROBES / f"{name}.cv_{wd:g}.json"
        for wd in (MLP_WD if args.wd is None else (args.wd,)):
            if args.final and cvf(wd).exists():
                continue
            sse = 0.
            for f in range(5):
                te = np.flatnonzero(fold == f); tr = np.flatnonzero(fold != f)
                m = train_mlp(x[tr], y[tr], wd)
                with torch.no_grad():
                    sse += float(((m(x[te]).numpy()-y[te])**2).sum())
            cvf(wd).write_text(json.dumps(dict(wd=wd, cv_r2=1-sse/sst)))
            print("mlp cv", g, wd, 1-sse/sst, f"{time.time()-t0:.0f}s", flush=True)
        if args.wd is not None and not args.final:
            return
        for wd in MLP_WD:
            cv[wd] = json.loads(cvf(wd).read_text())["cv_r2"]
            if best is None or cv[wd] > cv[best]:
                best = wd
        m = train_mlp(x, y, best)
        torch.save(dict(state=m.state_dict(), d=x.shape[1], out=y.shape[1], wd=best), PROBES / f"{name}.pt")
    if g == "fine":          # spec §3.5 nearest-neighbour distance library: the fine pool4 features of the default-look library
        base = [i for i, (sp, a, t) in enumerate(ids) if a == "base"]
        rows = np.concatenate([np.arange(i*33, (i+1)*33) for i in base])
        np.save(PROBES / f"lib_pool4_{args.nlib+args.extra}.npy", x[rows].numpy())
    log_fit(name, dict(cv_r2_by_param=cv, best=best, grid=g, trajectories=len(ids), seconds=time.time()-t0))
    print("fitsecond", name, cv, best, f"{time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ readers
class Linear:
    def __init__(self, path, grid):
        d = np.load(path); self.w = torch.from_numpy(d["w"]).double(); self.mx = torch.from_numpy(d["mx"]).double(); self.my = d["my"]
        self.grid = grid

    def __call__(self, z):
        return np.concatenate([((feats_full(z[i:i+64], self.grid).double()-self.mx)@self.w).numpy()+self.my for i in range(0, len(z), 64)])


class KNN:
    def __init__(self, path, grid):
        d = np.load(path); self.x = torch.from_numpy(d["x"]); self.y = d["y"]; self.k = int(d["k"]); self.grid = grid

    def __call__(self, z):
        return self.pooled(torch.cat([feats_pool4(z[i:i+256], self.grid) for i in range(0, len(z), 256)]))

    def pooled(self, q):
        out = []
        for i in range(0, len(q), 256):
            idx = torch.cdist(torch.as_tensor(q[i:i+256]).float(), self.x).topk(self.k, largest=False).indices.numpy()
            out.append(self.y[idx].mean(1))
        return np.concatenate(out)


class MLPReader:
    def __init__(self, path, grid):
        d = torch.load(path, weights_only=True); self.m = MLP(d["d"], d["out"]); self.m.load_state_dict(d["state"]); self.m.eval()
        self.grid = grid

    def __call__(self, z):
        return self.pooled(torch.cat([feats_pool4(z[i:i+256], self.grid) for i in range(0, len(z), 256)]))

    @torch.no_grad()
    def pooled(self, q):
        return np.concatenate([self.m(torch.as_tensor(q[i:i+4096]).float()).double().numpy() for i in range(0, len(q), 4096)])


SECOND = "mlp" if FIELD else "knn"
READER_SHA = {}            # reader name -> sha256 of its weight file as loaded by readers()


def readers(tag):
    """the linear readers of the answers pass (spec §3.1, §11.8): fine and coarse. The second readers (k-NN / MLP, spec §3.4,
    §11.7) read the saved 4x4-pooled features afterwards (cmd readsecond), so the answers do not wait for the MLP fits."""
    out = {}
    READER_SHA.clear()
    for g in ("fine", "coarse"):
        files = {f"linear_{g}": PROBES / f"linear_{g}_{tag}.npz"}
        for suf in ("nz", "_lamlo", "_lamhi", "nz_lamlo", "nz_lamhi"):          # spec §11.9: nz reader (if V8 needed it), lambda-range ends (descriptive)
            f = PROBES / f"linear_{g}_{tag}{suf}.npz"
            if f.exists():
                files[f"linear_{g}{suf.replace('_', '')}"] = f
        for k, f in files.items():
            READER_SHA[k] = file_sha(f)                 # Codex PEXAM5-fix1 #2: the weights these answers are read with, saved with the answers
            out[k] = Linear(f, g)
            if file_sha(f) != READER_SHA[k]:
                raise SystemExit(f"{f} changed while it was being loaded")
    return out


def second_reader(tag, g):
    return MLPReader(PROBES / f"mlp_{g}_{tag}.pt", g) if FIELD else KNN(PROBES / f"knn_{g}_{tag}.npz", g)


def cmd_floors():
    """V5 saturation curve (spec §3.3): fine-grid perception floor of the test windows under linear probes of growing library."""
    wins = windows(args.ntest); ids = sorted({t for t, _ in wins})
    out = {}
    for name in args.probes.split(","):
        pr = Linear(PROBES / f"{name}.npz", "fine" if "_fine_" in name else "coarse")
        e = []
        for tid in ids:
            z = np.load(feat_dir("test", "base") / f"{tid:04d}.npy").astype(np.float32)
            y = targets(np.load(feat_dir("test", "base") / f"{tid:04d}.states.npy"))
            for s in datasets.test_start_ticks(tid):
                tk = [s+T for T in TIMES]
                e.append(np.linalg.norm(pr(z[tk])-y[tk], axis=-1))
        out[name] = np.mean(e, 0).tolist()
        print("floor", name, out[name], flush=True)
    (ROOT / "floors.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ answers
def windows(ntest):
    return [(t, s) for t in TEST_IDS[:ntest] for s in datasets.test_start_ticks(t)]


def law_list(reduced):
    laws = pe.corrected_law_set(NAME)
    if not reduced:
        return laws
    # V4 set (Codex PEXAM3 #2): true law, all 16 directions at all four doses (so V2 can be compared), qualitative errors;
    # only the descriptive per-parameter laws are left out
    return [l for l in laws if l.kind or l.name == "true" or l.direction >= 0]


def simulate(q0, u, laws, tid):
    """true start q0 (one window of trajectory tid), actions u [ticks,2] -> simulator states at TIMES per law [L,NT,...].
    PEXAM5 (spec §13.1): the laws act on this trajectory's own parameters (pe.window_variant; V itself when prand is off)."""
    L = len(laws); v = pe.window_variant(NAME, V, tid)
    if NAME == "double_well":
        return pe.simulate_double_well(v, np.repeat(q0[None], L, 0), np.repeat(u[None], L, 0), laws, T8)[:, list(TIMES)]
    if NAME == "advection_diffusion":
        return pe.simulate_advection_diffusion(v, np.repeat(q0[None], L, 0), np.repeat(u[None], L, 0), laws, TIMES)
    return pe.simulate_wave(v, np.repeat(q0[None], L, 0), np.repeat(u[None], L, 0), laws, TIMES)


def window_params(wins):
    """PEXAM5: each window's trajectory parameters (the PRAND table's, in its order) and the prand_meta stratum label."""
    names = tuple(variants.PRAND[NAME]) if V.prand else ()
    vals = np.array([[variants.trajectory_params(NAME, V, t)[n] for n in names] for t, _ in wins], dtype=np.float64).reshape(len(wins), len(names))
    meta = []
    for t, _ in wins:
        m = variants.prand_meta(NAME, V.prand, t) if V.prand else {}
        meta.append("combo:"+"+".join(m["combo"]) if "combo" in m else "extrap:"+m["extrap"] if "extrap" in m else "")
    return dict(prand=str(V.prand or ""), win_param_names=np.array(names), win_params=vals, win_stratum=np.array(meta))


def hidden_of(sim):
    """simulator states [NT,...] -> the dataset's hidden states [NT,d] (the readout target's source)."""
    if NAME == "double_well":
        return sim
    if NAME == "advection_diffusion":
        return pe.pool16(sim).reshape(len(sim), -1)
    return S.hidden(sim)


def read_start(r0):
    """descriptive oracle (spec §11.1: kept as a description, not in θ or the normalisation): simulable start from the reading."""
    if NAME == "double_well":
        q, bad = pe.clip_state(NAME, r0[None]/state_readout.SCALE[NAME])
        return q[0], bad
    if NAME == "advection_diffusion":
        return np.maximum(pe.reconstruct_field(r0.reshape(16, 16)), 0.), 0
    return None, 0       # wave: the probe reads the pooled u only; u_t and the source position are not read -> not built


def cmd_answers():
    app = args.app; v_app = variant_for(app)
    tag = args.tag
    rd = readers(tag)
    wins = windows(args.ntest)
    laws = law_list(args.reduced); L = len(laws); NT = len(TIMES); W = len(wins)
    lf = PROBES / "lib_pool4_nn.npy"          # spec §3.5: nearest-neighbour library = fine pool4 of the default-look library
    if not lf.exists():
        ids = library(args.nlib, args.extra, "", 0)
        np.save(lf, torch.cat([feats_pool4(np.load(feat_dir(sp, a) / f"{t:04d}.npy"), "fine") for sp, a, t in ids]).numpy())
    lib = torch.from_numpy(np.load(lf))
    mz = PROBES / "lib_mean_z.npy"
    if not mz.exists():
        acc = None; n = 0
        for t in LIB_IDS[:args.nlib]:          # spec §5.6 mean-feature shortcut: mean of the validation library's real frames
            z = np.load(feat_dir("lib", "base") / f"{t:04d}.npy").astype(np.float64); acc = z.sum(0) if acc is None else acc+z.sum(0); n += len(z)
        np.save(mz, (acc/n).astype(np.float32))
    zmean = np.load(mz)[None]

    def nn_dist(z):
        return torch.cdist(feats_pool4(z, "fine"), lib).min(1).values.numpy()

    def read_all(z):
        return {k: r(z) for k, r in rd.items()}

    def pooled(z):
        return {g: feats_pool4(z, g).numpy().astype(np.float16) for g in ("fine", "coarse")}
    ydim = targets(np.load(feat_dir("test", "base") / f"{wins[0][0]:04d}.states.npy")[:1]).shape[1]
    R = list(rd)
    # law answers: [reader][W, action(0=u,1=u'), L, NT, ydim]; shortcut answers: [reader][W, kind, NT, ydim]
    law_read = {k: np.zeros((W, 2, L, NT, ydim), np.float32) for k in R}
    law_nn = np.zeros((W, 2, L, NT), np.float32)
    SC = ("static", "mean", "linex", "real")       # real = the dataset's real future frames (must equal the true-law answer under u)
    sc_read = {k: np.zeros((W, len(SC), NT, ydim), np.float32) for k in R}
    sc_nn = np.zeros((W, len(SC), NT), np.float32)
    orc_read = {k: np.zeros((W, 2, NT, ydim), np.float32) for k in R}; orc_nn = np.zeros((W, 2, NT), np.float32)
    truth = np.zeros((W, 2, NT, ydim))                # simulator truth under u and u'
    PD = feats_pool4(np.load(feat_dir("lib", "base") / f"{LIB_IDS[0]:04d}.npy")[:1], "fine").shape[1]
    law_q = {g: np.zeros((W, 2, L, NT, PD), np.float16) for g in ("fine", "coarse")}
    sc_q = {g: np.zeros((W, len(SC), NT, PD), np.float16) for g in ("fine", "coarse")}
    orc_q = {g: np.zeros((W, 2, NT, PD), np.float16) for g in ("fine", "coarse")}
    clipped = 0; t0 = time.time()
    r_mean = read_all(zmean); d_mean = nn_dist(zmean)[0]; q_mean = pooled(zmean)
    cache = {}
    for w, (tid, s) in enumerate(wins):
        if tid not in cache:
            cache.clear()
            st, full = full_states(tid)
            cache[tid] = (np.load(feat_dir("test", app) / f"{tid:04d}.npy").astype(np.float32), st, full)
        z, st, full = cache[tid]
        ticks = np.array([s+T for T in TIMES])
        donor = datasets.donor_id(tid, SPEC)
        us = [systems.applied_ticks(i, V, systems.commanded_controls(i))[s:s+T8] for i in (tid, donor)]
        # shortcuts (spec §5.6) and the real future frames
        prev = z[s-1] if s > 0 else z[s]
        sc_z = [np.repeat(z[s:s+1], NT, 0), np.repeat(zmean, NT, 0), np.stack([z[s]+T*(z[s]-prev) for T in TIMES]), z[ticks]]
        for i, zz in enumerate(sc_z):
            for k, r in rd.items():
                sc_read[k][w, i] = r_mean[k][0] if i == 1 else r(zz)
            for g, q in (q_mean if i == 1 else pooled(zz)).items():
                sc_q[g][w, i] = q[0] if i == 1 else q
            sc_nn[w, i] = d_mean if i == 1 else nn_dist(zz)
        # laws from the TRUE start (spec §11.1), under u and u' (spec §11.4)
        for a, u in enumerate(us):
            if a == 1 and args.reduced:          # V4 runs only re-check Q-main
                break
            sts = simulate(full[s], u, laws, tid)
            truth[w, a] = targets(hidden_of(sts[0]))
            if a == 0:
                assert np.allclose(truth[w, 0], targets(st)[ticks], rtol=0, atol=1e-9), "true law from the true start != dataset states"
            frames = np.concatenate([pe.render(S, v_app, tid, sts[l], ticks) for l in range(L)])
            if a == 0:
                assert np.array_equal(frames[:NT], pe.render(S, v_app, tid, full[ticks], ticks)), "true law from the true start != real frames"
            zz = encode(frames)
            for k, r in rd.items():
                law_read[k][w, a] = r(zz).reshape(L, NT, ydim)
            for g, q in pooled(zz).items():
                law_q[g][w, a] = q.reshape(L, NT, -1)
            law_nn[w, a] = nn_dist(zz).reshape(L, NT)
            # descriptive read-start oracle (fine linear reading of the real start frame)
            q0, bad = read_start(rd["linear_fine"](z[s:s+1])[0])
            if q0 is not None:
                clipped += bad
                so = simulate(q0, u, [pe.TRUE_LAW], tid)[0]
                zo = encode(pe.render(S, v_app, tid, so, ticks))
                for k, r in rd.items():
                    orc_read[k][w, a] = r(zo)
                for g, q in pooled(zo).items():
                    orc_q[g][w, a] = q
                orc_nn[w, a] = nn_dist(zo)
        if w % 10 == 0:
            print(f"{args.scene} answers {app} window {w+1}/{W} {time.time()-t0:.0f}s", flush=True)
    out = ROOT / "answers"; out.mkdir(parents=True, exist_ok=True)
    name = f"{tag}_{app}{'_reduced' if args.reduced else ''}_n{args.ntest}"
    np.savez(out / f"{name}.npz", truth=truth, laws=np.array([l.name for l in laws]), law_dose=np.array([l.dose for l in laws]),
             law_dir=np.array([l.direction for l in laws]), law_param=np.array([l.param for l in laws]),
             law_kind=np.array([l.kind for l in laws]), wins=np.array(wins), shortcuts=np.array(SC), readers=np.array(R),
             clipped=clipped, law_nn=law_nn, sc_nn=sc_nn, orc_nn=orc_nn, oracle_built=(NAME != "wave"),
             directions=pe.random_directions(NAME), law_params=np.array(pe.LAW_PARAMS[NAME]), **window_params(wins),
             reader_sha256=json.dumps(READER_SHA, sort_keys=True),
             **{f"law_{k}": x for k, x in law_read.items()}, **{f"sc_{k}": x for k, x in sc_read.items()},
             **{f"orc_{k}": x for k, x in orc_read.items()})
    np.savez(out / f"{name}.pool4.npz", **{f"law_{g}": x for g, x in law_q.items()}, **{f"sc_{g}": x for g, x in sc_q.items()},
             **{f"orc_{g}": x for g, x in orc_q.items()}, mean_fine=q_mean["fine"], mean_coarse=q_mean["coarse"])
    print("saved", name, "clipped", clipped, f"{time.time()-t0:.0f}s", flush=True)


def cmd_readsecond():
    """apply the second readers (k-NN for double well, MLP for the field scenes) to the saved pooled answer features and add
    law_/sc_/orc_<second>_<grid> to the answers file (spec §3.4, §11.7, §11.8)."""
    name = f"{args.tag}_{args.app}{'_reduced' if args.reduced else ''}_n{args.ntest}"
    f = ROOT / "answers" / f"{name}.npz"
    d = dict(np.load(f)); q = np.load(ROOT / "answers" / f"{name}.pool4.npz")
    ydim = d["truth"].shape[-1]
    for g in ("fine", "coarse"):
        r = second_reader(args.tag, g)
        for part in ("law", "sc", "orc"):
            x = q[f"{part}_{g}"]
            d[f"{part}_{SECOND}_{g}"] = r.pooled(x.reshape(-1, x.shape[-1])).reshape(x.shape[:-1]+(ydim,)).astype(np.float32)
        # the mean-feature shortcut is pooled from the raw mean tokens (same as its linear reading)
        d[f"sc_{SECOND}_{g}"][:, 1] = r.pooled(q[f"mean_{g}"])[0]
        print("readsecond", name, g, flush=True)
    np.savez(f.with_suffix(".tmp.npz"), **d); os.replace(f.with_suffix(".tmp.npz"), f)


def cmd_dphys():
    """spec §12.1 (PEXAM4): simulator replay of every law of an answers file from the TRUE start under u and u' -> the readout
    targets y^l (no rendering, no encoder, no reader) and the start targets y_s; written next to the answers file as
    <name>.dphys.npz (law_y [W, 2, L, NT, y], start_y [W, y]). The law list and the windows are checked against the answers."""
    name = f"{args.tag}_{args.app}{'_reduced' if args.reduced else ''}_n{args.ntest}"
    f = ROOT / "answers" / f"{name}.npz"
    d = np.load(f)
    laws = law_list(args.reduced)
    assert [l.name for l in laws] == [str(x) for x in d["laws"]], "law list differs from the answers file"
    assert np.array_equal(pe.random_directions(NAME), d["directions"]), "direction table differs from the answers file"
    wins = windows(args.ntest)
    assert [list(map(int, w)) for w in d["wins"]] == [list(w) for w in wins], "windows differ from the answers file"
    L = len(laws); NT = len(TIMES); W = len(wins); ydim = d["truth"].shape[-1]
    law_y = np.zeros((W, 2, L, NT, ydim)); start_y = np.zeros((W, ydim)); t0 = time.time()
    first_diff = np.full(W, -1, np.int64)      # PEXAM7 (prereg §8.3 diagnostic (1)): first tick of the window at which u' != u; -1 = never within T8
    for w, (tid, s) in enumerate(wins):
        st, full = states_only(tid)
        start_y[w] = targets(st)[s]
        donor = datasets.donor_id(tid, SPEC)
        us = [systems.applied_ticks(i, V, systems.commanded_controls(i))[s:s+T8] for i in (tid, donor)]
        first_diff[w] = physics_exam_inputs.first_difference_tick(us[0], us[1])
        for a, u in enumerate(us):
            if a == 1 and args.reduced:
                break
            sts = simulate(full[s], u, laws, tid)
            law_y[w, a] = np.stack([targets(hidden_of(sts[l])) for l in range(L)])
            # the replay must reproduce the answers file's simulator truth bit for bit (same start, actions, noise)
            assert np.allclose(law_y[w, a, 0], d["truth"][w, a], rtol=0, atol=1e-9), "replayed true law != truth in the answers file"
        if w % 20 == 0:
            print(f"{args.scene} dphys window {w+1}/{W} {time.time()-t0:.0f}s", flush=True)
    np.savez(f.with_suffix(".dphys.npz"), law_y=law_y, start_y=start_y, laws=d["laws"], wins=d["wins"], reduced=bool(args.reduced),
             first_diff=first_diff)
    print("saved", f.with_suffix(".dphys.npz"), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"dphys": cmd_dphys, "encode": cmd_encode, "fitlinear": cmd_fitlinear, "fitsecond": cmd_fitsecond, "floors": cmd_floors,
     "answers": cmd_answers, "readsecond": cmd_readsecond, "v8": cmd_v8, "fitnz": cmd_fitnz}[args.cmd]()

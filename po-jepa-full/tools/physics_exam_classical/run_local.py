"""One command for the classical-scene physics-exam validation on a GPU machine (prototype; spec
unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §8). Re-run the same command to resume: finished encodes, probes,
answer files and reports are skipped.

  python -I tools/physics_exam_classical/run_local.py --tier reduced --work D:/pexam2/work --repo . --ext D:/pexam2/ext
                         --weights D:/pexam2/weights --device cuda --chunk 8

tiers
  reduced  30 test trajectories x 2 starts; laws = 16 random directions at 5, 15, 30, 50 % (spec §12 needs the dose curve),
           action-blind (no single-parameter laws); Q-main, Q-cf and coarse 8x8 readouts; second readers (k-NN
           fine and coarse) read the same answers (with §11 they do not depend on the reader except the descriptive oracle). Library (audit E6): 100, doubled while V5 (position and velocity) is not saturated,
           up to --lib-cap; the size reached is frozen in report/library_frozen.json and reused on resume. Reader (audit E5): V8
           noise robustness on linear<N>; if it fails, linear<N>nz (lambda chosen on noisy validation features) is fitted, V8 is
           re-run on it and it becomes the main reader (choice recorded in report/reader_choice.json).
  full     spec §8.1-8.2: library 400 (saturation 25..400), all 50 test trajectories, all doses and all qualitative laws
           (spec §11: every reference answer starts from the simulator's true state, so it does not depend on the reader; each
           reader only reads its own start for the descriptive oracle, all in one pass), appearance check V4 (blue spot,
           checker background; library with appearance frames linear300app; appearance answers use all laws so V1-V3 incl. V2
           can be compared).
Reports give two admissions: in_main_score (formal: V2 tested, V6 proper) and in_main_score_provisional (reduced set).

--prand (PEXAM5, spec §13): exam on <scene>~prand=train (ID), then prand=combo and prand=extrap (same trajectory ids). The
library, the readers and the reader choice are made once on prand=train (work/<scene>-prand-train/<enc>) and frozen; combo and
extrap only encode their own test windows and redo V8, answers, the score, the physics replay and the §12 tiers in
work/<scene>-prand-<mode>/<enc>. V4 (appearance) and V5 (library saturation) only on the ID tier. van_der_pol has no prand.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCENES = ("pendulum", "push", "cart_pole", "spring_chain", "bouncing_balls", "multi_particle", "van_der_pol", "landscape")

ap = argparse.ArgumentParser()
ap.add_argument("--tier", choices=("reduced", "full"), required=True)
ap.add_argument("--scenes", default=",".join(SCENES))
ap.add_argument("--work", required=True); ap.add_argument("--repo", required=True)
ap.add_argument("--ext", required=True); ap.add_argument("--weights", required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--chunk", type=int, default=8); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--enc", default="vjepa21", choices=("vjepa21", "vjepa2", "dinov2s"))   # 正式编码器 V-JEPA 2.1（12-16）
ap.add_argument("--fit-tokens", type=int, default=8)   # 拟合时每段的 token 数：只影响内存和浮点求和顺序；V-JEPA 2.1 特征 1408 维，8 段比 16 段少一半峰值
ap.add_argument("--prand", action="store_true")       # PEXAM5（规格 §13）：三档 train → combo → extrap
ap.add_argument("--lib-cap", type=int, default=400)   # E6：拟合库最多翻到这么大（磁盘：V-JEPA 2 每条拟合库轨迹约 24 MB，加同样大小的行缓存）
a = ap.parse_args()
for k in ("work", "repo", "ext", "weights"):          # 子进程的工作目录是本脚本目录，相对路径要先解析成绝对路径
    setattr(a, k, str(Path(getattr(a, k)).resolve()))

env = dict(os.environ, PEXAM_WORK=a.work, PEXAM_REPO=a.repo, PEXAM_EXT=a.ext, PEXAM_WEIGHTS=a.weights, PEXAM_DEVICE=a.device,
           PYTHONIOENCODING="utf-8")
logs = Path(a.work) / "logs"; logs.mkdir(parents=True, exist_ok=True)


MODE = None               # PEXAM5：当前这一档（None = 固定参数数据集；train / combo / extrap）


def R(scene):
    """这一档的工作目录（测试特征、答卷、报告）。"""
    return Path(a.work) / (scene if MODE is None else f"{scene}-prand-{MODE}") / a.enc


def LR(scene):
    """拟合库、读卷器、库冻结和读卷器选择所在的目录：prand 时一律是 ID 档（规格 §13.2）。"""
    return Path(a.work) / (scene if MODE is None else f"{scene}-prand-train") / a.enc


FAILED = []                # fatal=False 步骤的失败（§12 后处理），结束时列出（Codex PEXAM2-3 #7）


def run(scene, *cmd, script="pexam2_validate.py", out=None, fatal=True):
    """Run one step; skip when `out` (a path relative to work/<scene>/<enc>) already exists. fatal=False: a failure is logged
    and the run goes on (the §12 post-processing steps, which can be redone cheaply, must not stop the exam of later scenes)."""
    root = R(scene)
    if out is not None and (root / out).exists():
        print(f"[skip] {scene} {' '.join(cmd)}", flush=True); return
    pre = [] if script in ("pexam2_score.py", "pexam2_tiers.py") else ["--threads", str(a.threads)]
    argv = [sys.executable, "-W", "ignore", str(HERE / script), "--scene", scene, "--enc", a.enc,
            *(["--prand", MODE] if MODE else []), *pre, *cmd]
    log = logs / f"{scene if MODE is None else f'{scene}-prand-{MODE}'}.log"
    t0 = time.time()
    print(f"[run ] {scene} {' '.join(cmd)}", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(argv)}\n"); f.flush()
        r = subprocess.run(argv, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE))
    if r.returncode != 0:
        if not fatal:
            FAILED.append(f"{scene}: {' '.join(cmd)}")
            print(f"[FAIL] {scene} {' '.join(cmd)} (not fatal, see {log})", flush=True); return
        sys.exit(f"step failed ({scene}: {' '.join(cmd)}), see {log}")
    print(f"[done] {scene} {' '.join(cmd)} {time.time()-t0:.0f}s", flush=True)


C = ["--chunk", str(a.chunk)]
GRID = "exam_v2"           # pexam2_validate.LAMBDA_GRID：λ 搜索 10^−12…10^4；旧网格的库冻结、读卷器选择、答卷一律重做
PROTOCOL = "spec11_v3"   # v3：缩减集方向定律 4 档剂量、不做单参数（§12）     # pexam2_validate.cmd_answers 的答卷版本（v2：新 λ 网格的读卷器、λ 灵敏度读卷器、打靶多解计数）
V8V = 4                    # pexam2_validate.V8_VERSION


def answers(sc, out, *cmd, pre=()):
    """答卷：已有且版本对就跳过；旧版答卷（我们自己生成的）改名成 *.old.npz 留底，再重做。"""
    import numpy as np
    f = R(sc) / out
    if f.exists():
        with np.load(f) as d:
            ok = "protocol" in d.files and str(d["protocol"]) == PROTOCOL
        if not ok:
            f.replace(f.with_name(f.stem+".old.npz")); print(f"[stale] {sc} {out} -> .old.npz", flush=True)
            dp = f.with_name(f.stem+".dphys.npz")              # 物理后果重放跟着答卷走
            if dp.exists():
                dp.replace(f.with_name(f.stem+".old.dphys.npz"))
    run(sc, *pre, "answers", *cmd, out=out)


def rep_json(scene, name, lib=False):
    import json
    f = (LR(scene) if lib else R(scene)) / "report" / name
    return json.loads(f.read_text()) if f.exists() else None


def drop_row_caches(scene, keep=None):
    """拟合用的行缓存（probes/_rows_<库>.f16，是 feat/lib 的重排副本）在更大的库建好或这一场景做完后删掉，省磁盘。"""
    for f in (LR(scene) / "probes").glob("_rows_*.f16"):
        if keep is None or f.name != f"_rows_{keep}.f16":
            f.unlink(); f.with_suffix(".ok").unlink(missing_ok=True)


def v8(sc, probe, ntest):
    """V8；已有的报告只在版本对（pexam2_validate.V8_VERSION）时复用，旧版重跑。"""
    d = rep_json(sc, f"v8_{probe}.json")
    if d is not None and d.get("version") == V8V and d.get("ntest") == ntest:
        print(f"[skip] {sc} v8 {probe}", flush=True)
    else:
        run(sc, "v8", "--probe", probe, "--ntest", str(ntest))
    return rep_json(sc, f"v8_{probe}.json")


def library(sc, ntest):
    """E6：库从 100 起，V5 没饱和就翻倍，到 --lib-cap 为止；达到的大小写死在 report/library_frozen.json。
    断点续跑（Codex PEXAM2-2 #2）：从 v5_lib.json 里已经测过的最大库接着走，饱和判定用的两档（compared）必须以冻结的 n 结尾。"""
    import json
    fr = rep_json(sc, "library_frozen.json")
    if fr is not None and fr.get("lambda_grid") == GRID and fr.get("tier", "reduced") == "reduced":
        return fr["n"]
    v5 = rep_json(sc, "v5_lib.json")
    done = sorted(int(k) for k in v5["pos"]["curve"]) if v5 is not None and v5.get("ntest") == ntest and v5.get("lambda_grid") == GRID \
        and "pos" in v5 else []
    if not done or max(done) < 100:
        n = 100
        run(sc, "encode", "--split", "lib", "--n", str(n), *C)
        run(sc, "fit", "--sizes", "25,50,100", "--tokens", str(a.fit_tokens))             # 旧 λ 网格的探针在 fit 里按 lambda_grid 标记判旧、重拟合
        run(sc, "v5lib", "--sizes", "25,50,100", "--ntest", str(ntest))
    else:
        n = max(done)
        print(f"[resume] {sc} library measured up to {n}", flush=True)
    while not rep_json(sc, "v5_lib.json")["saturated"] and 2*n <= a.lib_cap:
        n *= 2
        run(sc, "encode", "--split", "lib", "--n", str(n), *C)
        run(sc, "fit", "--sizes", str(n), "--tokens", str(a.fit_tokens))
        drop_row_caches(sc, keep=str(n))
        run(sc, "v5lib", "--sizes", str(n), "--ntest", str(ntest))
    v5 = rep_json(sc, "v5_lib.json")
    for q in ("pos", "vel"):
        if q in v5 and v5[q].get("compared"):
            assert v5[q]["compared"][-1] == n, (sc, q, v5[q]["compared"], n)
    rec = dict(n=n, saturated=bool(v5["saturated"]), cap=a.lib_cap, reason="saturated" if v5["saturated"] else "cap reached",
               compared={q: v5[q].get("compared") for q in ("pos", "vel") if q in v5},
               ratio_last_doubling_by_T={q: v5[q].get("ratio_last_doubling_by_T") for q in ("pos", "vel") if q in v5},
               ntest=ntest, lambda_grid=GRID, tier="reduced", written=time.strftime("%Y-%m-%d %H:%M:%S"))
    (R(sc) / "report" / "library_frozen.json").write_text(json.dumps(rec, indent=1))
    return n


def freeze_full_library(sc, n, ntest):
    """PEXAM5（Codex PEXAM5 #2）：完整集的库固定 n 条（规格 §8.1），prand 的 ID 档也要留一份库冻结记录，combo、extrap 从它取库大小。
    只在 --prand 时写（不加 --prand 的完整集和以前一样不写这个文件）。"""
    import json
    (R(sc) / "report").mkdir(parents=True, exist_ok=True)
    rec = dict(n=n, saturated=None, cap=n, reason="full tier: fixed library (spec §8.1)", ntest=ntest, lambda_grid=GRID, tier="full",
               written=time.strftime("%Y-%m-%d %H:%M:%S"))
    (R(sc) / "report" / "library_frozen.json").write_text(json.dumps(rec, indent=1))


def reader(sc, n, ntest):
    """E5：V8 过了就用 linear<n>；没过就拟合 linear<n>nz（λ 在加噪验证特征的期望 SSE 上选，见 pexam2_validate.select_lambda_multi
    的说明：这是代理目标），再跑一次 V8，用它当主读卷器。V8 仍不过的格子由判分器挡在准入之外（Codex PEXAM2-2 #1）。
    已有的选择（reader_choice.json，版本 2）直接复用，不重拟合（Codex PEXAM2-2 #6）。粗网格读卷器另跑一次 V8（§11.8 的粗网格主读数用）。"""
    import json
    ch = rep_json(sc, "reader_choice.json")
    sens = [f"linear{n}lo", f"linear{n}hi"]
    # Codex PEXAM5-fix1 #3: the choice is bound to the test size it was made on (reduced 30 / full 50 can share n = 400);
    # an old file without ntest counts as matching (it was always made by the tier now resuming it)
    if ch is not None and ch.get("version") == 3 and ch.get("n") == n and ch.get("lambda_grid") == GRID and ch.get("ntest", ntest) == ntest:
        print(f"[skip] {sc} reader choice {ch['main']}", flush=True)
        for r in [ch["main"], f"coarse8_linear{n}"]+sens:     # the main reader's own V8 too (skipped when it is already of this ntest)
            v8(sc, r, ntest)
        return ch["main"]
    main = f"linear{n}"
    choice = dict(version=3, lambda_grid=GRID, n=n, ntest=ntest, clean=main, v8_clean=v8(sc, main, ntest)["pass"])
    if not choice["v8_clean"]:
        run(sc, "fitnz", "--n", str(n), "--tokens", str(a.fit_tokens), "--from-v8", str(R(sc) / "report" / f"v8_{main}.json"))
        main = f"linear{n}nz"
        run(sc, "v8", "--probe", main, "--ntest", str(ntest))
        choice.update(noisy=main, v8_noisy=rep_json(sc, f"v8_{main}.json")["pass"])
    choice["main"] = main
    choice["v8_coarse8"] = v8(sc, f"coarse8_linear{n}", ntest)["pass"]
    choice["v8_lambda_sensitivity"] = {r: v8(sc, r, ntest)["pass"] for r in sens}       # 描述
    choice["fit_log"] = {k: v for k, v in json.loads((LR(sc) / "probes" / "fit_log.json").read_text()).items()
                         if k in (main, f"linear{n}", *sens, f"coarse8_linear{n}")}
    (R(sc) / "report" / "reader_choice.json").write_text(json.dumps(choice, indent=1))
    return main


if a.lib_cap not in (100, 200, 400, 800):                 # 只支持 100 的翻倍档（Codex PEXAM2-2 #7）
    sys.exit(f"--lib-cap must be one of 100, 200, 400, 800 (got {a.lib_cap})")

def held_out(sc):
    """PEXAM5（规格 §13.2）：combo / extrap 一档。库和读卷器取 ID 档冻结的（不重拟合）；这一档自己的测试窗口重编码，
    V8（主读卷器、粗网格读卷器）、答卷（参照答案、感知底、捷径都在这一档的窗口上重算）、判分、物理后果重放、三档判定。"""
    fr, ch = rep_json(sc, "library_frozen.json", lib=True), rep_json(sc, "reader_choice.json", lib=True)
    if fr is None or ch is None:
        sys.exit(f"{sc}: prand={MODE} needs the frozen library and reader choice of prand=train first")
    if fr.get("tier", "reduced") != a.tier or fr.get("lambda_grid") != GRID or ch.get("lambda_grid") != GRID or ch.get("n") != fr["n"] \
            or ch.get("ntest", 30 if a.tier == "reduced" else 50) != (30 if a.tier == "reduced" else 50):
        sys.exit(f"{sc}: prand={MODE}: the ID tier's library_frozen.json / reader_choice.json are not of this run "
                 f"(tier {fr.get('tier', 'reduced')} vs {a.tier}, library {fr.get('n')} vs reader {ch.get('n')}); redo prand=train first")
    n, main = fr["n"], ch["main"]
    ntest = 30 if a.tier == "reduced" else 50
    red = ["--reduced"] if a.tier == "reduced" else []
    run(sc, "encode", "--split", "test", "--n", str(ntest), *C)
    for r in (main, f"coarse8_linear{n}"):
        v8(sc, r, ntest)
    also = f"knn{n},coarse8_linear{n},knnc8_{n},linear{n}lo,linear{n}hi,coarse8_linear{n}lo,coarse8_linear{n}hi"
    tag = f"{main}_from_{main}{'_reduced' if red else ''}_n{ntest}"
    answers(sc, f"answers/{tag}.npz", "--probe", main, *red, "--ntest", str(ntest), "--also", also, *C)
    run(sc, "--main", main, "--knn", f"knn{n}", "--coarse", f"coarse8_linear{n}", "--sizes", str(n), "--ntest", str(ntest),
        *red, script="pexam2_score.py")
    run(sc, "dphys", "--probe", main, *red, "--ntest", str(ntest), fatal=False)
    run(sc, "--main", main, "--knn", f"knn{n}", "--coarse", f"coarse8_linear{n}", "--ntest", str(ntest), *red,
        script="pexam2_tiers.py", fatal=False)


def exam(sc):
    if MODE in ("combo", "extrap"):
        return held_out(sc)
    if a.tier == "reduced":
        run(sc, "encode", "--split", "test", "--n", "30", *C)
        n = library(sc, 30)
        main = reader(sc, n, 30)
        drop_row_caches(sc)
        sizes = ",".join(str(x) for x in (25, 50, 100, 200, 400, 800) if x <= n)
        also = f"knn{n},coarse8_linear{n},knnc8_{n},linear{n}lo,linear{n}hi,coarse8_linear{n}lo,coarse8_linear{n}hi"
        answers(sc, f"answers/{main}_from_{main}_reduced_n30.npz", "--probe", main, "--reduced", "--ntest", "30", "--also", also, *C)
        run(sc, "--main", main, "--knn", f"knn{n}", "--coarse", f"coarse8_linear{n}", "--sizes", sizes, "--ntest", "30",
            "--reduced", script="pexam2_score.py")
        # 规格 §12：仿真器重放每条定律的物理后果，再按轻/中/重三档判准入、出分项主表（θ15 只作诊断）
        run(sc, "dphys", "--probe", main, "--reduced", "--ntest", "30", fatal=False)     # 每次重放（几分钟），不按文件跳过：缓存可能属于旧答卷
        run(sc, "--main", main, "--knn", f"knn{n}", "--coarse", f"coarse8_linear{n}", "--ntest", "30", "--reduced", script="pexam2_tiers.py",
            fatal=False)
        return
    run(sc, "encode", "--split", "test", "--n", "50", *C)
    run(sc, "encode", "--split", "lib", "--n", "400", *C)
    for app in ("blue", "checker"):
        run(sc, "--app", app, "encode", "--split", "lib", "--n", "50", *C)
        run(sc, "--app", app, "encode", "--split", "test", "--n", "50", *C)
    run(sc, "fit", "--sizes", "25,50,100,200,400", "--apps", "blue,checker", "--napp", "50", "--nbase", "300", "--tokens", str(a.fit_tokens))
    main = reader(sc, 400, 50)                                   # E5：完整集同样走 V8 → 加噪选 λ 的分支（Codex PEXAM2-2 #1）
    if MODE == "train":
        freeze_full_library(sc, 400, 50)
    answers(sc, f"answers/{main}_from_{main}_n50.npz", "--probe", main, "--ntest", "50", "--also",
            "knn400,coarse8_linear400,knnc8_400,linear400lo,linear400hi,coarse8_linear400lo,coarse8_linear400hi", *C)
    answers(sc, "answers/linear300app_from_linear300app_n50.npz", "--probe", "linear300app", "--ntest", "50", *C)
    for app in ("blue", "checker"):                     # 完整定律：V4 要重算 V1–V3（PEXAM2-1 #13）
        answers(sc, f"answers/linear300app_from_linear300app_{app}_n50.npz", "--probe", "linear300app", "--ntest", "50", *C,
                pre=("--app", app))
    run(sc, "--main", main, "--knn", "knn400", "--coarse", "coarse8_linear400", "--sizes", "25,50,100,200,400", "--ntest", "50",
        script="pexam2_score.py")
    run(sc, "dphys", "--probe", main, "--ntest", "50", fatal=False)
    run(sc, "--main", main, "--knn", "knn400", "--coarse", "coarse8_linear400", "--ntest", "50", script="pexam2_tiers.py", fatal=False)
    run(sc, "--main", "linear300app", "--knn", "knn300app", "--coarse", "none", "--sizes", "25,50,100,200,400", "--ntest", "50",
        script="pexam2_score.py")
for sc in a.scenes.split(","):
    if a.prand and sc == "van_der_pol":
        print("[skip] van_der_pol has no prand", flush=True); continue
    for MODE in (("train", "combo", "extrap") if a.prand else (None,)):
        exam(sc)
    MODE = None
if FAILED:
    print("§12 post-processing NOT done (rerun these steps):\n  "+"\n  ".join(FAILED), flush=True)
print("ALL DONE" if not FAILED else "ALL DONE (with failed §12 post-processing, see above)", flush=True)

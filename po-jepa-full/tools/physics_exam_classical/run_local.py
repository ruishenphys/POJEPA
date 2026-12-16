"""One command for the classical-scene physics-exam validation on a GPU machine (prototype; spec
unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §8). Re-run the same command to resume: finished encodes, probes,
answer files and reports are skipped.

  python -I tools/physics_exam_classical/run_local.py --tier reduced --work D:/pexam2/work --repo . --ext D:/pexam2/ext
                         --weights D:/pexam2/weights --device cuda --chunk 8

tiers
  reduced  spec §8.3 under the §11 correction: 30 test trajectories x 2 starts; laws = 16 random directions at 15 % and 50 %,
           single-parameter +-15 % (descriptive), action-blind; Q-main, Q-cf and coarse 8x8 readouts; second readers (k-NN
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
ap.add_argument("--enc", default="vjepa2")
ap.add_argument("--lib-cap", type=int, default=400)   # E6：拟合库最多翻到这么大（磁盘：V-JEPA 2 每条拟合库轨迹约 24 MB，加同样大小的行缓存）
a = ap.parse_args()
for k in ("work", "repo", "ext", "weights"):          # 子进程的工作目录是本脚本目录，相对路径要先解析成绝对路径
    setattr(a, k, str(Path(getattr(a, k)).resolve()))

env = dict(os.environ, PEXAM_WORK=a.work, PEXAM_REPO=a.repo, PEXAM_EXT=a.ext, PEXAM_WEIGHTS=a.weights, PEXAM_DEVICE=a.device,
           PYTHONIOENCODING="utf-8")
logs = Path(a.work) / "logs"; logs.mkdir(parents=True, exist_ok=True)


def run(scene, *cmd, script="pexam2_validate.py", out=None):
    """Run one step; skip when `out` (a path relative to work/<scene>/<enc>) already exists."""
    root = Path(a.work) / scene / a.enc
    if out is not None and (root / out).exists():
        print(f"[skip] {scene} {' '.join(cmd)}", flush=True); return
    pre = [] if script == "pexam2_score.py" else ["--threads", str(a.threads)]
    argv = [sys.executable, "-W", "ignore", str(HERE / script), "--scene", scene, "--enc", a.enc, *pre, *cmd]
    log = logs / f"{scene}.log"
    t0 = time.time()
    print(f"[run ] {scene} {' '.join(cmd)}", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(argv)}\n"); f.flush()
        r = subprocess.run(argv, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE))
    if r.returncode != 0:
        sys.exit(f"step failed ({scene}: {' '.join(cmd)}), see {log}")
    print(f"[done] {scene} {' '.join(cmd)} {time.time()-t0:.0f}s", flush=True)


C = ["--chunk", str(a.chunk)]


def rep_json(scene, name):
    import json
    f = Path(a.work) / scene / a.enc / "report" / name
    return json.loads(f.read_text()) if f.exists() else None


def drop_row_caches(scene, keep=None):
    """拟合用的行缓存（probes/_rows_<库>.f16，是 feat/lib 的重排副本）在更大的库建好或这一场景做完后删掉，省磁盘。"""
    for f in (Path(a.work) / scene / a.enc / "probes").glob("_rows_*.f16"):
        if keep is None or f.name != f"_rows_{keep}.f16":
            f.unlink(); f.with_suffix(".ok").unlink(missing_ok=True)


def library(sc):
    """E6：库从 100 起，V5 没饱和就翻倍，到 --lib-cap 为止；达到的大小写死在 report/library_frozen.json。"""
    import json
    fr = rep_json(sc, "library_frozen.json")
    if fr is not None:
        return fr["n"]
    n = 100
    run(sc, "encode", "--split", "lib", "--n", str(n), *C)
    run(sc, "fit", "--sizes", "25,50,100")
    run(sc, "v5lib", "--sizes", "25,50,100", "--ntest", "30")
    while not rep_json(sc, "v5_lib.json")["saturated"] and n < a.lib_cap:
        n *= 2
        run(sc, "encode", "--split", "lib", "--n", str(n), *C)
        run(sc, "fit", "--sizes", str(n))
        drop_row_caches(sc, keep=str(n))
        run(sc, "v5lib", "--sizes", str(n), "--ntest", "30")
    v5 = rep_json(sc, "v5_lib.json")
    rec = dict(n=n, saturated=bool(v5["saturated"]), cap=a.lib_cap, reason="saturated" if v5["saturated"] else "cap reached",
               ratio_last_doubling_by_T={q: v5[q].get("ratio_last_doubling_by_T") for q in ("pos", "vel") if q in v5},
               written=time.strftime("%Y-%m-%d %H:%M:%S"))
    (Path(a.work) / sc / a.enc / "report" / "library_frozen.json").write_text(json.dumps(rec, indent=1))
    return n


def reader(sc, n):
    """E5：V8 过了就用 linear<n>；没过就拟合 linear<n>nz（λ 在加噪验证特征上选），再跑一次 V8，用它当主读卷器。"""
    import json
    main = f"linear{n}"
    run(sc, "v8", "--probe", main, "--ntest", "30", out=f"report/v8_{main}.json")
    choice = dict(clean=main, v8_clean=rep_json(sc, f"v8_{main}.json")["pass"])
    if not choice["v8_clean"]:
        run(sc, "fitnz", "--n", str(n), "--from-v8", str(Path(a.work) / sc / a.enc / "report" / f"v8_{main}.json"))
        main = f"linear{n}nz"
        run(sc, "v8", "--probe", main, "--ntest", "30", out=f"report/v8_{main}.json")
        choice.update(noisy=main, v8_noisy=rep_json(sc, f"v8_{main}.json")["pass"])
    choice["main"] = main
    (Path(a.work) / sc / a.enc / "report" / "reader_choice.json").write_text(json.dumps(choice, indent=1))
    return main


for sc in a.scenes.split(","):
    if a.tier == "reduced":
        run(sc, "encode", "--split", "test", "--n", "30", *C)
        n = library(sc)
        main = reader(sc, n)
        drop_row_caches(sc)
        sizes = ",".join(str(x) for x in (25, 50, 100, 200, 400, 800) if x <= n)
        run(sc, "answers", "--probe", main, "--reduced", "--ntest", "30", "--also", f"knn{n},coarse8_linear{n},knnc8_{n}", *C,
            out=f"answers/{main}_from_{main}_reduced_n30.npz")
        run(sc, "--main", main, "--knn", f"knn{n}", "--coarse", f"coarse8_linear{n}", "--sizes", sizes, "--ntest", "30",
            "--reduced", script="pexam2_score.py")
        continue
    run(sc, "encode", "--split", "test", "--n", "50", *C)
    run(sc, "encode", "--split", "lib", "--n", "400", *C)
    for app in ("blue", "checker"):
        run(sc, "--app", app, "encode", "--split", "lib", "--n", "50", *C)
        run(sc, "--app", app, "encode", "--split", "test", "--n", "50", *C)
    run(sc, "fit", "--sizes", "25,50,100,200,400", "--apps", "blue,checker", "--napp", "50", "--nbase", "300")
    run(sc, "v8", "--probe", "linear400", "--ntest", "50", out="report/v8_linear400.json")      # E5：完整集只报告
    run(sc, "answers", "--probe", "linear400", "--ntest", "50", "--also", "knn400,coarse8_linear400,knnc8_400", *C,
        out="answers/linear400_from_linear400_n50.npz")
    run(sc, "answers", "--probe", "linear300app", "--ntest", "50", *C, out="answers/linear300app_from_linear300app_n50.npz")
    for app in ("blue", "checker"):
        run(sc, "--app", app, "answers", "--probe", "linear300app", "--ntest", "50", *C,          # 完整定律：V4 要重算 V1–V3（PEXAM2-1 #13）
            out=f"answers/linear300app_from_linear300app_{app}_n50.npz")
    run(sc, "--main", "linear400", "--knn", "knn400", "--coarse", "coarse8_linear400", "--sizes", "25,50,100,200,400", "--ntest", "50",
        script="pexam2_score.py")
    run(sc, "--main", "linear300app", "--knn", "knn300app", "--coarse", "none", "--sizes", "25,50,100,200,400", "--ntest", "50",
        script="pexam2_score.py")
print("ALL DONE", flush=True)

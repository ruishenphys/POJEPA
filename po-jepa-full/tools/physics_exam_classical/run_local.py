"""One command for the classical-scene physics-exam validation on a GPU machine (prototype; spec
unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §8). Re-run the same command to resume: finished encodes, probes,
answer files and reports are skipped.

  python -I tools/physics_exam_classical/run_local.py --tier reduced --work D:/pexam2/work --repo . --ext D:/pexam2/ext
                         --weights D:/pexam2/weights --device cuda --chunk 8

tiers
  reduced  spec §8.3: library 100 (saturation 25/50/100), 30 test trajectories x 2 starts, laws = true, 15 %, 50 %, action-blind;
           second reader (k-NN) reads the same answers (V6 approximation). Same commands as the cloud CPU run.
  full     spec §8.1-8.2: library 400 (saturation 25..400), all 50 test trajectories, all doses and all qualitative laws, the k-NN
           reader re-generates every reference answer from its own start (V6 proper), appearance check V4 (blue spot,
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
for sc in a.scenes.split(","):
    if a.tier == "reduced":
        run(sc, "encode", "--split", "test", "--n", "30", *C)
        run(sc, "encode", "--split", "lib", "--n", "100", *C)
        run(sc, "fit", "--sizes", "25,50,100")
        run(sc, "answers", "--probe", "linear100", "--reduced", "--ntest", "30", "--also", "knn100,coarse8_linear100", "--truestart", *C,
            out="answers/linear100_from_linear100_reduced_n30.npz")
        run(sc, "--main", "linear100", "--knn", "knn100", "--coarse", "coarse8_linear100", "--sizes", "25,50,100", "--ntest", "30",
            "--reduced", script="pexam2_score.py")
        continue
    run(sc, "encode", "--split", "test", "--n", "50", *C)
    run(sc, "encode", "--split", "lib", "--n", "400", *C)
    for app in ("blue", "checker"):
        run(sc, "--app", app, "encode", "--split", "lib", "--n", "50", *C)
        run(sc, "--app", app, "encode", "--split", "test", "--n", "50", *C)
    run(sc, "fit", "--sizes", "25,50,100,200,400", "--apps", "blue,checker", "--napp", "50", "--nbase", "300")
    run(sc, "answers", "--probe", "linear400", "--ntest", "50", "--also", "knn400,coarse8_linear400", "--truestart", *C,
        out="answers/linear400_from_linear400_n50.npz")
    run(sc, "answers", "--probe", "knn400", "--ntest", "50", *C, out="answers/knn400_from_knn400_n50.npz")
    run(sc, "answers", "--probe", "linear300app", "--ntest", "50", *C, out="answers/linear300app_from_linear300app_n50.npz")
    for app in ("blue", "checker"):
        run(sc, "--app", app, "answers", "--probe", "linear300app", "--ntest", "50", *C,          # 完整定律：V4 要重算 V1–V3（PEXAM2-1 #13）
            out=f"answers/linear300app_from_linear300app_{app}_n50.npz")
    run(sc, "--main", "linear400", "--knn", "knn400", "--coarse", "coarse8_linear400", "--sizes", "25,50,100,200,400", "--ntest", "50",
        script="pexam2_score.py")
    run(sc, "--main", "linear300app", "--knn", "knn300app", "--coarse", "none", "--sizes", "25,50,100,200,400", "--ntest", "50",
        script="pexam2_score.py")
print("ALL DONE", flush=True)

#!/usr/bin/env bash
# End-to-end smoke test of the jepa-wms planning evaluation (WMS-a encode -> WMS-b train -> WMS-c plan + report)
# on one cloud GPU (vast.ai or similar). Validation scale only: nothing produced here is a formal result.
#
# What runs (the job tables come from tools/make_wms_jobs.py, executed section by section, so the smoke test
# also checks that the job table itself runs as written):
#   Wall      : download -> prepare -> encode (V-JEPA 2.1, all three splits) -> manifest -> calibrate ->
#               train lf / tf / jepa_wm (scale base, 2000 updates, seed 1703) -> plan (reference rows, three arms x
#               two costs, A1 action-zero) -> planning_report for both costs. Full 96 episodes, upstream CEM config.
#   Push-T    : download -> prepare -> plan the three reference rows (random / zero / blind); no training.
#   PointMaze : download -> prepare -> reference rows, only if mujoco-py + d4rl install (best effort).
#
# Usage (on the instance, as root, after cloning nothing):
#   BRANCH=seg/WMS-c-on-V14 bash smoke_wms_vast.sh            # W defaults to /workspace/wms-smoke
# Results: $W/results (console.log, gpu trace, per-step exit codes and timings, run.json / report json),
#          $W/results.tgz and $W/DONE at the end. Serve $W/results with `python3 -m http.server 8000` to read back.
set -u
W=${W:-/workspace/wms-smoke}; R=$W/results; mkdir -p $R; cd $W
BRANCH=${BRANCH:-seg/WMS-c-on-V14}
exec > >(tee -a $R/console.log) 2>&1
stamp(){ echo "=== $(date -u +%FT%TZ) $*"; }
step(){ # name cmd...  -> records exit code and seconds in $R/steps.tsv, never aborts the script
  local name=$1; shift; local t0=$(date +%s); stamp "BEGIN $name"
  "$@"; local rc=$?
  printf '%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s)-t0 ))" | tee -a $R/steps.tsv; return $rc
}
stamp start; nvidia-smi; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > $R/gpu.txt
df -h /workspace; nproc; free -g
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5 > $R/gpu_trace.csv &
MON=$!

# CPU oversubscription fix (2026-12-19 vast bench: GPU 1.8% busy, CPU-bound): cap intra-op threads per process.
NCPU=$(nproc); export OMP_NUM_THREADS=$(( NCPU>24 ? 8 : (NCPU/3>0 ? NCPU/3 : 1) )); export MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUTF8=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

setup(){
  pip install -q uv || (curl -LsSf https://astral.sh/uv/install.sh | sh); export PATH=$HOME/.local/bin:$PATH
  uv venv -q -p 3.12 $W/venv && source $W/venv/bin/activate
  uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130 2>&1 | tail -2
  printf "torch==2.11.0\ntorchvision==0.26.0\n" > /tmp/cons.txt
  uv pip install -c /tmp/cons.txt numpy==2.4.3 PyYAML==6.0.3 scipy==1.16.3 h5py==3.15.1 opencv-python-headless==4.13.0.92 \
     pytest==8.4.2 pillow timm einops omegaconf hydra-core gym gymnasium pymunk shapely pygame scikit-image 2>&1 | tail -2
  python -c "import sys,torch;print(sys.version.split()[0],torch.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.get_device_name(0))" | tee $R/env.txt
  git clone -q https://github.com/facebookresearch/vjepa2 vjepa2 && git -C vjepa2 checkout -q 204698b45b3712590f06245fbfba32d3be539812
  git clone -q https://github.com/facebookresearch/jepa-wms jepa-wms && git -C jepa-wms checkout -q 13cf1d9c7e476f53c17714d2e0f1dc239a883ce0
  git -C vjepa2 rev-parse HEAD | tee -a $R/env.txt; git -C jepa-wms rev-parse HEAD | tee -a $R/env.txt
  mkdir -p ck; (command -v aria2c >/dev/null || (apt-get -qq update && apt-get -qq install -y aria2 >/dev/null))
  aria2c -q -x 16 -s 16 -d ck -o vjepa2_1_vitg_384.pt https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt \
    || wget -q -O ck/vjepa2_1_vitg_384.pt https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt
  sha256sum ck/vjepa2_1_vitg_384.pt | tee -a $R/env.txt | grep -q "^b417628f" || { echo "weights SHA mismatch"; return 1; }
  # the branch may be pushed after the instance starts: wait for it (up to 3 h)
  for i in $(seq 180); do git ls-remote --exit-code --heads https://github.com/ruishenphys/POJEPA $BRANCH >/dev/null && break; sleep 60; done
  git clone -q --branch $BRANCH https://github.com/ruishenphys/POJEPA repo && git -C repo log --oneline -1 | tee -a $R/env.txt
}
pointmaze_deps(){ # best effort: MuJoCo 2.1 binaries + mujoco-py (Cython < 3) + d4rl, as upstream jepa-wms README
  apt-get -qq install -y libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf libglew-dev >/dev/null 2>&1
  mkdir -p $HOME/.mujoco && cd $HOME/.mujoco && wget -q https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz \
    && tar xzf mujoco210-linux-x86_64.tar.gz; cd $W
  export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia
  uv pip install "cython<3" "mujoco-py<2.2,>=2.1" "git+https://github.com/Farama-Foundation/D4RL.git" 2>&1 | tail -2
  python -c "import mujoco_py, d4rl; print('pointmaze deps ok')"
}
run_section(){ # jobs-file section-index parallelism: run the commands of one "# =====" section, retry exit 75
  python - "$@" <<'PY'
import subprocess, sys, concurrent.futures as cf
path, idx, par = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sections, cur = [], None
for line in open(path, encoding="utf-8").read().splitlines():
    if line.startswith("# ====="):
        cur = []; sections.append((line, cur))
    elif line.strip():
        cur.append(line)
title, cmds = sections[idx]
print(title, flush=True)
def go(c):
    for attempt in range(20):
        rc = subprocess.call(c, shell=True)
        if rc != 75:
            return rc, c
    return rc, c
bad = 0
with cf.ThreadPoolExecutor(max(1, par)) as ex:
    for rc, c in ex.map(go, cmds):
        print(f"exit={rc} :: {c}", flush=True)
        bad |= rc != 0
sys.exit(1 if bad else 0)
PY
}
nsections(){ grep -c '^# =====' "$1"; }
run_all(){ local f=$1 par=$2; local n=$(nsections $f); for i in $(seq 0 $((n-1))); do run_section $f $i $par || return 1; done; }

step setup setup || { stamp "setup failed"; kill $MON; touch $W/DONE; exit 1; }
cd $W/repo/po-jepa-full; export PYTHONPATH=$PWD/src
D=$W/data; O=$W/out; RUNS=$W/runs; P=$W/plan; UP=$W/vjepa2; CK=$W/ck/vjepa2_1_vitg_384.pt; JW=$W/jepa-wms
step wms-tests python -m pytest -q -p no:cacheprovider tests/test_wms_jobs.py tests/test_wms_planning.py tests/test_wms_train.py 2>&1 | tail -3

for e in wall pusht pointmaze; do
  step download-$e python -m po_jepa.wms.encode download --env $e --data-root $D --archive-dir $W/zips
  step prepare-$e python -m po_jepa.wms.encode prepare --env $e --data-root $D --out-root $O
done
rm -rf $W/zips

# Wall: full chain through the job table
python tools/make_wms_jobs.py --stage encode --envs wall --data-root $D --out-root $O --upstream-root $UP --checkpoint $CK --shards 2 > $R/jobs-encode.txt
python tools/make_wms_jobs.py --stage train --envs wall --out-root $O --run-root $RUNS --scale base --updates 2000 --seeds 1703 > $R/jobs-train.txt
python tools/make_wms_jobs.py --stage plan --envs wall --out-root $O --data-root $D --run-root $RUNS --scale base --updates 2000 \
  --seeds 1703 --jepa-wms-root $JW --upstream-root $UP --checkpoint $CK --plan-root $P > $R/jobs-plan.txt
# section 0 = prepare (already done above, rerun is a no-op check), 1 = encode (2 shards x 3 splits on one GPU), 2 = manifest
step wall-encode run_all $R/jobs-encode.txt 3
step wall-train run_all $R/jobs-train.txt 3
step wall-plan run_all $R/jobs-plan.txt 4

# Push-T / PointMaze: reference rows only (environment construction, episode table, goal sampling)
step pusht-refs bash -c "for r in random zero blind; do python -m po_jepa.wms.planning --env pusht --row \$r --out $P/refs-only \
  --jepa-wms-root $JW --prepared-root $O --data-root $D || exit 1; done"
if step pointmaze-deps pointmaze_deps; then
  step pointmaze-refs bash -c "for r in random zero blind; do python -m po_jepa.wms.planning --env pointmaze --row \$r \
    --out $P/refs-only --jepa-wms-root $JW || exit 1; done"
fi

stamp collect
mkdir -p $R/plan $R/runs
(cd $P && find . -name 'run.json' -o -name 'report.*.json' | while read f; do mkdir -p "$R/plan/$(dirname $f)"; cp "$f" "$R/plan/$f"; done)
(cd $P && tar czf $R/plan-episodes.tgz $(find . -type d -name episodes))
(cd $RUNS && find . -name '*.json' -size -2M | while read f; do mkdir -p "$R/runs/$(dirname $f)"; cp "$f" "$R/runs/$f"; done)
du -sh $D $O $RUNS $P > $R/disk.txt 2>&1
stamp done; kill $MON
cd $W; tar czf results.tgz results; touch $W/DONE

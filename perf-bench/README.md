# perf-bench: GPU before/after timing for PERF1

Branch `seg/PERF1-bench` = `seg/PERF1-throughput` (commit `1fd81ec`, six bit-identical throughput fixes on top of
P2 `40916a3`) plus this folder. Nothing here changes the model. `吞吐诊断.md` is the bottleneck diagnosis (Chinese):
about 6 s per update on the vast RTX PRO 5000 smoke run, of which the GPU is busy about 0.2 s.

## Files
| file | purpose |
|---|---|
| `harness.py` | shared setup: env for a ctx32 `po_jepa_full` run, the fake-encoder cache, `make_rows(seed, B)` |
| `gpu_bench.py` | GPU timing: N updates (synchronized), batch loading timed apart, then `validate_condition` on 16 windows |
| `bitid.py` | CPU bit-identity check: 4 updates (B=4) + validation; hashes every parameter / gradient / optimizer state and the validation metrics |
| `t1a.json` | `bitid.py` baseline from `40916a3`, made with `HARNESS_THREADS=1` (CPU backward is not bit-deterministic with more threads) |
| `吞吐诊断.md` | diagnosis report and the full fix list (items marked 需批准 change numerics or checks and need Jerry's approval) |

Paths: `PERF_REPO` = the `po-jepa-full` directory under test (default: `../po-jepa-full`, i.e. this branch);
`PERF_FEAT` = the fake-encoder cache (default: `./feat/m1`).

## 1. Recreate the fake-encoder cache (not in git: 448 MB)
Ten trajectories (ids 0, 200, ..., 1800) of `oscillator_net~horizon=64,prand=train,spec=1,tubelet=pair:2000`, shard
0 of 200, each `raw_z.npy` 65 x 256 x 1408 float16 (46,858,368 B, the size of a real V-JEPA 2.1 ViT-g file). It is a
registered-context (CTX32) dataset, so it reads through the same `long_cache -> context_cache -> scene_data` path as
the real kinematics run. This is the same command as the fixture in `tests/test_ctx32_registered_context.py`:

```bash
cd <checkout>/po-jepa-full
for v in $(env | grep -o '^PO_JEPA_[A-Z_]*'); do unset $v; done
PYTHONPATH=$PWD/src OMP_NUM_THREADS=2 python -B tools/encode_v7.py encode --system oscillator_net \
  --variant "horizon=64,prand=train,spec=1,tubelet=pair" --trajectories 2000 \
  --output ../perf-bench/feat/m1 --fake-encoder --device cpu --shard 0/200
```
About 65 s on CPU. Seeds: none to pass. The frames come from the simulator, seeded per trajectory id, and the fake
encoder is a fixed random projection (`torch.Generator().manual_seed(0)`, `src/po_jepa/tubelet_probe.py`
`fake_tubelet_encoder`). Checked 2026-12-21: regenerating with this branch gave `raw_z.npy` and `states.npy`
byte-identical to the cache the measurements were made on (all 20 files). Only `manifest.json` / `COMPLETE.json`
differ, because they record the sha256 of the generator source files; the readers used here do not compare those.

## 2. GPU before/after (cuda:0)
```bash
git clone git@github.com:ruishenphys/POJEPA.git pojepa && cd pojepa && git checkout seg/PERF1-bench
git worktree add ../pojepa-base 40916a3          # "before" code
pip install numpy scipy pyyaml                   # plus the remaining [project] dependencies of po-jepa-full/pyproject.toml;
                                                 # keep the image's CUDA torch
export PYTHONUTF8=1 PO_JEPA_PORTABLE=1           # PORTABLE: GPU / version not on the frozen allow-list
# (make the cache once, section 1)
nvidia-smi dmon -s u -d 1 > dmon_base.txt &
PERF_REPO=$PWD/../pojepa-base/po-jepa-full python -B perf-bench/gpu_bench.py base.json --updates 30 --batch 32
kill %1; nvidia-smi dmon -s u -d 1 > dmon_perf.txt &
PERF_REPO=$PWD/po-jepa-full                python -B perf-bench/gpu_bench.py perf.json --updates 30 --batch 32
kill %1
```
`gpu_bench.py <out.json> [--updates N] [--batch B]` (defaults 30, 32; B = 32 is the registered microbatch). It prints
each update and writes `steady_mean_load_s`, `steady_mean_update_s` (updates 3..N-1), `validate_16_windows_s`, the GPU
name and per-update losses (float.hex). Compare base vs perf on: per-update `load_s + update_s`, the 16-window
validation time, and the SM utilization in `dmon_*.txt`. Losses should agree to about 1e-6 relative (GPU float math
is not bit-deterministic run to run). The bit-identity guarantee is the CPU check below.

## 3. CPU bit-identity (optional)
```bash
HARNESS_THREADS=1 PERF_REPO=$PWD/po-jepa-full python -B perf-bench/bitid.py out.json --compare perf-bench/t1a.json
```
Prints `BIT-IDENTICAL` or the differing tensors and metrics.

"""GPU timing of po_jepa_full updates and one validation pass, for the PERF1 before/after comparison.

PERF_REPO=<repo>/po-jepa-full python gpu_bench.py <out.json> [--updates N] [--batch B]
Same fake-encoder ctx32 cache and condition as bitid.py, on cuda:0. Times every update (synchronized), the batch
loading separately, then validate_condition on 16 windows. Records losses (float.hex) so the two code versions can be
compared (GPU float math is not bit-deterministic run to run; the comparison reports the largest relative difference).
"""
import json, os, shutil, sys, tempfile, time
from pathlib import Path
args = sys.argv[1:]; sys.argv = [sys.argv[0]]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness as H
import torch, yaml
from po_jepa import datasets
from po_jepa.runtime import comparison, checks, data

def opt(name, default):
    return int(args[args.index(name)+1]) if name in args else default

N, B = opt("--updates", 30), opt("--batch", 32)
dev = torch.device("cuda:0")
root = Path(tempfile.mkdtemp(dir=HERE)); (root/"configs/train").mkdir(parents=True)
for p in (H.REPO/"configs/train").iterdir():
    if p.is_file(): (root/"configs/train"/p.name).write_bytes(p.read_bytes())
for sub in ("calibration", "expansion_budget", "coarse"):
    if (H.REPO/"configs"/sub).is_dir(): shutil.copytree(H.REPO/"configs"/sub, root/"configs"/sub, dirs_exist_ok=True)
checks.ROOT = root
checks.v7_calibration_path().write_text(yaml.safe_dump(dict(sigma_z=0.7, time_weight=0.0, space_weight=6.445, rho=1.0,
                                                            source="harness")), encoding="utf-8")
torch.manual_seed(1234)
model, loss = comparison.build_condition("po_jepa_full", dev)
optim = comparison.make_optimizer(model); model.train()
rec = dict(repo=str(H.REPO), batch=B, gpu=torch.cuda.get_device_name(0), updates=[])
for k in range(N):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    batch = data.load_training_batch(H.FEAT, H.make_rows(7000+k, B), device=str(dev))
    torch.cuda.synchronize(); t1 = time.perf_counter()
    result, _ = comparison._observed_update("po_jepa_full", model, optim, batch, loss, k)
    torch.cuda.synchronize(); t2 = time.perf_counter()
    rec["updates"].append(dict(load_s=round(t1-t0, 4), update_s=round(t2-t1, 4),
                               loss={n: (None if v is None else float(v).hex()) for n, v in sorted(result.loss_values.items())}))
    print(f"update {k}: load {t1-t0:.3f}s update {t2-t1:.3f}s", flush=True)
vid = [t for t in H.ENCODED if H.M1.split_for(t) == "validation"][0]
queries = [data.WindowQuery(vid, s, d) for s in datasets.registered_start_ticks(vid)[:4] for d in (1., 2., 4., 8.)]
data.validation_queries = lambda: list(queries)
out = Path(tempfile.mkdtemp(dir=HERE))
torch.cuda.synchronize(); t = time.perf_counter()
v = comparison.validate_condition(model, H.FEAT, out/"v", dev, loss)
torch.cuda.synchronize(); rec["validate_16_windows_s"] = round(time.perf_counter()-t, 3)
rec["validate_mean"] = float(v["mean"]).hex()
steady = rec["updates"][3:]
rec["steady_mean_load_s"] = round(sum(u["load_s"] for u in steady)/len(steady), 4)
rec["steady_mean_update_s"] = round(sum(u["update_s"] for u in steady)/len(steady), 4)
shutil.rmtree(out, ignore_errors=True); shutil.rmtree(root, ignore_errors=True)
Path(args[0]).write_text(json.dumps(rec, indent=1), encoding="utf-8")
print("steady mean load", rec["steady_mean_load_s"], "update", rec["steady_mean_update_s"], "validate16", rec["validate_16_windows_s"])

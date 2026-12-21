"""Bit-identity + timing probe for throughput fixes (CPU, fake-encoder ctx32 cache).

python bitid.py <out.json> [--compare <baseline.json>]
Runs 4 po_jepa_full updates (B=4) from a fixed seed, then validate_condition on 16 windows of one validation
trajectory. Records every loss value, the sha256 of the bytes of every parameter / gradient / optimizer state tensor
after each update, the p_out readout stats, and every validation metric (float.hex). With --compare, fails on any
difference. Point PERF_REPO at the repo under test (default: perf-work).
"""
import hashlib, json, os, shutil, sys, tempfile, time
from pathlib import Path
args = sys.argv[1:]; sys.argv = [sys.argv[0]]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness as H
import torch, yaml
from po_jepa import datasets
from po_jepa.runtime import comparison, checks, data

def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]

def fx(v):
    return float(v).hex() if v is not None else None

def state(model, opt):
    d = {f"p:{n}": digest(p) for n, p in model.named_parameters()}
    d.update({f"g:{n}": digest(p.grad) for n, p in model.named_parameters() if p.grad is not None})
    for i, s in enumerate(opt.state.values()):
        for k, v in s.items():
            if torch.is_tensor(v): d[f"o{i}:{k}"] = digest(v)
    return d

root = Path(tempfile.mkdtemp(dir=HERE)); (root/"configs/train").mkdir(parents=True)
for p in (H.REPO/"configs/train").iterdir():
    if p.is_file(): (root/"configs/train"/p.name).write_bytes(p.read_bytes())
for sub in ("calibration", "expansion_budget", "coarse"):
    if (H.REPO/"configs"/sub).is_dir(): shutil.copytree(H.REPO/"configs"/sub, root/"configs"/sub, dirs_exist_ok=True)
checks.ROOT = root
checks.v7_calibration_path().write_text(yaml.safe_dump(dict(sigma_z=0.7, time_weight=0.0, space_weight=6.445, rho=1.0,
                                                            source="harness")), encoding="utf-8")
torch.manual_seed(1234)
model, loss = comparison.build_condition("po_jepa_full", torch.device("cpu"))
opt = comparison.make_optimizer(model); model.train()
rec = dict(repo=str(H.REPO), updates=[], timing={})
B = 4
for k in range(4):
    batch = data.load_training_batch(H.FEAT, H.make_rows(5000+k, B), device="cpu")
    t = time.perf_counter()
    result, scales = comparison._observed_update("po_jepa_full", model, opt, batch, loss, k)
    rec["timing"][f"update{k}"] = round(time.perf_counter()-t, 3)
    rec["updates"].append(dict(loss={n: fx(v) for n, v in sorted(result.loss_values.items())},
                               grad_max=fx(result.grad_max_abs),
                               scales=[{n: (fx(v) if isinstance(v, float) else v) for n, v in sorted(s.items())} for s in scales],
                               state=state(model, opt)))
vid = [t for t in H.ENCODED if H.M1.split_for(t) == "validation"][0]
queries = [data.WindowQuery(vid, s, d) for s in datasets.registered_start_ticks(vid)[:4] for d in (1., 2., 4., 8.)]
data.validation_queries = lambda: list(queries)
out = Path(tempfile.mkdtemp(dir=HERE))
t = time.perf_counter()
v = comparison.validate_condition(model, H.FEAT, out/"v", torch.device("cpu"), loss)
rec["timing"]["validate"] = round(time.perf_counter()-t, 3)
rec["validation"] = {k: (fx(x) if isinstance(x, float) else x) for k, x in sorted(v.items()) if not k.endswith("seconds")
                     and isinstance(x, (float, int, str))}
rows = sorted((out/"v").rglob("*.json"))
rec["validation_files"] = {}
for p in rows:
    j = json.loads(p.read_text(encoding="utf-8"))
    for key in ("seconds", "elapsed_seconds", "validation_seconds"):
        j.pop(key, None)
    rec["validation_files"][p.name] = hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:16]
shutil.rmtree(out, ignore_errors=True); shutil.rmtree(root, ignore_errors=True)
Path(args[0]).write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
print("timing", rec["timing"])
if "--compare" in args:
    base = json.loads(Path(args[args.index("--compare")+1]).read_text(encoding="utf-8"))
    diffs = []
    for key in ("updates", "validation", "validation_files"):
        if base[key] != rec[key]:
            if key == "updates":
                for i, (a, b) in enumerate(zip(base[key], rec[key])):
                    for f in a:
                        if a[f] != b[f]:
                            bad = [n for n in a[f] if a[f][n] != b[f].get(n)] if isinstance(a[f], dict) else f
                            diffs.append(f"update{i}.{f}: {str(bad)[:300]}")
            else:
                diffs.append(f"{key}: {[n for n in base[key] if base[key][n] != rec[key].get(n)][:20]}")
    print("BIT-IDENTICAL" if not diffs else "DIFFERS:\n  " + "\n  ".join(diffs))
    sys.exit(1 if diffs else 0)

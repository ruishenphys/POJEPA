"""LC2: generate and encode the learning-curve data of one physics system on the rented GPU (task sheet section 4, step 3).

  python tools/lc_generate_encode.py --system kinematics --features-root /data/feat --max-count 1600 \
      --upstream-root ../vjepa2 --checkpoint ../checkpoints/vjepa2_1_vitg_384.pt --device cuda:0

For every generator of the system (configs/learning_curve layout; dataset string from po_jepa.stage1_systems) this calls
tools/encode_v7.py encode + finalize with --train-count N --splits train,validation (the test ids are never generated here):
  one-scene generator   N = the largest count wanted for it (default --max-count, i.e. ids 0..1599 for 1600);
  mixed generator       (M1 oscillator_net, M3 unequal_collisions) N grows until every scene key has its count among the
                        first N training ids, scene read from the encoded manifests (a rejected attempt can change the scene,
                        so the label is the accepted one). It starts at count x scenes x 1.15 and adds the shortfall over the
                        observed scene share x 1.15, up to textbook.MAX_TRAIN.
encode_v7 skips trajectories that already have COMPLETE.json, so a rerun (or a later add step with a larger count) only
encodes what is missing. Writes <features-root>/lc_encode_<system>.json (lc-encode/1): per generator the dataset string, tag,
N, and per key the resolved training ids (sha256) and validation population; timings.

--counts key=n,... gives per-key counts instead of --max-count (e.g. one scene at 3200 for an add run). --dry-run prints the
first encode command of each generator and stops. --fake-encoder is passed through (CPU references for lc_check_hashes.py).
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from po_jepa import datasets  # noqa: E402
from po_jepa import learning_curve as lc  # noqa: E402
from po_jepa import learning_curve_io as lio  # noqa: E402
from po_jepa.physlaw import textbook  # noqa: E402

DEFAULT_LAYOUT = ROOT/"configs"/"learning_curve"/"lc_prerun_layout.json"
GROWTH = 1.15            # margin on the expected number of ids a mixed generator needs (self-decided; only costs encoding)


def parse_counts(text: str) -> dict:
    out = {}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not value.strip().isdigit() or key in out:
            raise ValueError(f"--counts must be key=count pairs, each key once; bad item {item!r}")
        out[key] = int(value)
    return out


def wanted_counts(args, layout) -> dict:
    keys = layout.scenes(args.system)
    if args.counts is None:
        if type(args.max_count) is not int or not 1 <= args.max_count <= textbook.MAX_TRAIN:
            raise ValueError(f"--max-count must be in [1, {textbook.MAX_TRAIN}]")
        return {k: args.max_count for k in keys}
    counts = parse_counts(args.counts)
    unknown = sorted(set(counts)-set(keys))
    if unknown:
        raise ValueError(f"--counts names keys outside {args.system}: {unknown}")
    return {k: counts.get(k, layout.base_train) for k in keys}


def encode_command(args, dataset: str, folder: Path, n_train: int, mode: str) -> list:
    spec = datasets.parse(dataset)
    cmd = [sys.executable, str(ROOT/"tools"/"encode_v7.py"), mode, "--system", spec.system,
           *(["--variant", spec.variant] if spec.variant else []), "--trajectories", str(spec.count),
           "--output", str(folder), "--train-count", str(n_train), "--splits", args.splits]
    if mode == "encode":
        cmd += ["--device", args.device, "--shard", args.shard, "--batch", str(args.batch)]
        if args.fake_encoder:
            cmd.append("--fake-encoder")
        else:
            cmd += ["--upstream-root", str(args.upstream_root), "--checkpoint", str(args.checkpoint)]
    return cmd


def run(cmd, log) -> float:
    t0 = time.time()
    print("+", " ".join(cmd), flush=True)
    with open(log, "a", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"command failed with exit {rc} (log {log}): {' '.join(cmd)}")
    return time.time()-t0


def encode_generator(args, generator, keys, counts, root: Path, log: Path) -> dict:
    dataset = lio.dataset_string(generator)
    folder = lio.dataset_folder(root, generator, dataset)
    mixed = lio.split_key(keys[0])[1] is not None
    want = {k: counts[k] for k in keys}
    n = max(want.values()) if not mixed else min(textbook.MAX_TRAIN, math.ceil(max(want.values())*len(keys)*GROWTH))
    seconds, rounds = 0., 0
    if args.dry_run:
        print(" ".join(encode_command(args, dataset, folder, n, "encode")))
        return dict(dataset=dataset, tag=folder.name, dry_run=True, train_count=n)
    label_of = lio.cache_label_of(generator, folder)
    while True:
        rounds += 1
        seconds += run(encode_command(args, dataset, folder, n, "encode"), log)
        if args.shard != "0/1":
            print(f"{generator}: shard {args.shard} done; run the other shards, then rerun with --shard 0/1 to resolve ids")
            return dict(dataset=dataset, tag=folder.name, train_count=n, shard=args.shard)
        try:
            train = lio.resolve_train_ids(generator, want, label_of, n)
            break
        except ValueError:
            if not mixed or n >= textbook.MAX_TRAIN:
                raise
            seen = [label_of(t) for t in lio.generator_train_order(n)]
            grow = 0
            for k in keys:
                scene = lio.split_key(k)[1]
                have, share = seen.count(scene), max(seen.count(scene)/len(seen), 1/(4*len(keys)))
                if have < want[k]:
                    grow = max(grow, math.ceil((want[k]-have)/share*GROWTH))
            n = min(textbook.MAX_TRAIN, n+max(grow, 1))
    seconds += run(encode_command(args, dataset, folder, n, "finalize"), log)
    validation = lio.resolve_validation_ids(generator, keys, label_of) if "validation" in args.splits else {}
    return dict(dataset=dataset, tag=folder.name, train_count=n, rounds=rounds, seconds=round(seconds, 1),
                keys={k: dict(count=want[k], ids_sha256=lio.ids_sha256(train[k]), first_id=train[k][0],
                              last_id=train[k][-1], train_numbers=lio.train_numbers(train[k]),
                              validation_ids=list(validation.get(k, ())))
                      for k in keys})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--max-count", type=int, default=1600, help="training trajectories per scene key (default 1600)")
    group.add_argument("--counts", help="key=n,... per scene key (unnamed keys: the layout's base count)")
    ap.add_argument("--splits", default="train,validation", choices=("train,validation", "train"),
                    help="never test: the test ids are not generated on the rented machine")
    ap.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--upstream-root", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=33)
    ap.add_argument("--fake-encoder", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if not args.fake_encoder and not args.dry_run and (args.upstream_root is None or args.checkpoint is None):
        ap.error("--upstream-root and --checkpoint are required unless --fake-encoder")
    try:
        layout = lc.load_layout(args.layout)
        counts = wanted_counts(args, layout)
    except ValueError as exc:
        ap.error(str(exc))
    root = args.features_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    log = root/f"lc_encode_{args.system}.log"
    t0 = time.time()
    out = {}
    for generator, keys in lio.generators(layout.scenes(args.system)).items():
        out[generator] = encode_generator(args, generator, keys, counts, root, log)
    record = dict(schema=lio.ENCODE_RECORD_SCHEMA, system=args.system, layout=layout.as_dict(), counts=counts,
                  splits=args.splits, fake_encoder=args.fake_encoder, generators=out, seconds=round(time.time()-t0, 1))
    if not args.dry_run:
        path = root/f"lc_encode_{args.system}.json"
        path.write_text(lc.finite_json(record)+"\n", encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

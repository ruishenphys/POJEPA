"""LC2: frame-hash determinism check of the learning-curve data (task sheet section 6, step 3).

The rented machine regenerates the trajectories itself (no feature upload). Trajectories are a deterministic function of
(dataset string, trajectory id) and the pinned code, so the first few trajectories of every generator are generated locally
once and their frame hashes are compared with what the rented machine produced, before any training.

Make the reference (locally, CPU, no encoder weights needed):
  python tools/lc_generate_encode.py --system kinematics --features-root /tmp/lc-ref --max-count 5 --splits train --fake-encoder
  python tools/lc_check_hashes.py make-reference --system kinematics --features-root /tmp/lc-ref --out lc_reference_hashes.json
Check on the rented machine (after lc_generate_encode.py):
  python tools/lc_check_hashes.py check --system kinematics --features-root /data/feat --reference lc_reference_hashes.json

What is compared per trajectory (learning_curve_io.trajectory_fingerprint): every frame's image SHA-256 (and the previous frame
of a two-frame tubelet), the true-state file SHA-256 and the SHA-256 of the manifest's controls record (commanded actions, v1.4
schedule and acceptance record). Encoder outputs are not compared. Default ids: training ids 0..4 of every generator of the
system (--train-ids; --validation-ids a-b adds validation ids, which the reference machine must then have encoded). Test ids
are refused in both modes, also inside a reference file (exit 2). A reference may hold several systems;
check reads the generators of --system. Exit codes: 0 all identical ("OK" printed), 1 a mismatch or a missing trajectory,
2 invalid input. A mismatch means the rented machine does not reproduce the registered data: stop, return the log, do not train.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from po_jepa import learning_curve as lc  # noqa: E402
from po_jepa import learning_curve_io as lio  # noqa: E402
from po_jepa.physlaw import textbook  # noqa: E402

DEFAULT_LAYOUT = ROOT/"configs"/"learning_curve"/"lc_prerun_layout.json"


def _ids(text: str) -> list:
    a, sep, b = text.partition("-")
    if not a.strip().isdigit() or (sep and not b.strip().isdigit()):
        raise ValueError(f"id range must be 'a-b' or 'a', got {text!r}")
    lo, hi = int(a), int(b) if sep else int(a)
    if hi < lo:
        raise ValueError(f"empty id range {text!r}")
    return list(range(lo, hi+1))


def require_split(ids, allowed: tuple, what: str) -> None:
    """Codex LC2 P2: this tool never reads a test trajectory. Every id must be a dataset id of an allowed split."""
    for tid in ids:
        split = textbook.split_of(int(tid))      # ValueError for ids outside the dataset blocks
        if split not in allowed:
            raise ValueError(f"{what}: id {tid} is a {split} id; only {'/'.join(allowed)} ids are allowed")


def make_reference(args, layout) -> int:
    train = _ids(args.train_ids)
    validation = _ids(args.validation_ids) if args.validation_ids else []
    require_split(train, ("train",), "--train-ids")
    require_split(validation, ("validation",), "--validation-ids")
    ids = train+validation
    path = Path(args.out)
    ref = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(schema=lio.REFERENCE_SCHEMA, datasets={})
    if ref.get("schema") != lio.REFERENCE_SCHEMA:
        raise ValueError(f"{path} is not a {lio.REFERENCE_SCHEMA} file")
    for generator in lio.generators(layout.scenes(args.system)):
        dataset = lio.dataset_string(generator)
        folder = lio.dataset_folder(args.features_root, generator, dataset)
        rows = {}
        for tid in ids:
            m = lio.read_manifest(folder, tid)
            if m.get("trajectory_id") not in (None, tid):
                raise ValueError(f"{folder}/{tid:04d}: manifest says trajectory {m.get('trajectory_id')}")
            rows[str(tid)] = lio.trajectory_fingerprint(m)
        ref["datasets"][dataset] = dict(generator=generator, tag=folder.name, trajectories=rows)
        print(f"{generator}: {len(rows)} trajectories from {folder}")
    path.write_text(json.dumps(ref, indent=1, sort_keys=True)+"\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


def check(args, layout) -> int:
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    if not isinstance(ref, dict) or ref.get("schema") != lio.REFERENCE_SCHEMA or not isinstance(ref.get("datasets"), dict):
        raise ValueError(f"{args.reference} is not a {lio.REFERENCE_SCHEMA} file")
    bad, checked = [], 0
    for generator in lio.generators(layout.scenes(args.system)):
        dataset = lio.dataset_string(generator)
        entry = ref["datasets"].get(dataset)
        if entry is None or not entry.get("trajectories"):
            bad.append(f"{generator}: the reference has no trajectories of dataset {dataset!r}")
            continue
        if any(not str(t).isdigit() for t in entry["trajectories"]):
            raise ValueError(f"{args.reference}: trajectory keys must be ids")
        require_split([int(t) for t in entry["trajectories"]], ("train", "validation"), f"reference {dataset}")
        folder = lio.dataset_folder(args.features_root, generator, dataset)
        for tid, expected in sorted(entry["trajectories"].items(), key=lambda kv: int(kv[0])):
            try:
                actual = lio.trajectory_fingerprint(lio.read_manifest(folder, int(tid)))
            except (FileNotFoundError, ValueError, KeyError) as exc:
                bad.append(f"{generator} id {tid}: {exc}")
                continue
            diff = lio.compare_fingerprints(expected, actual)
            checked += 1
            if diff:
                frames = [i for i, (a, b) in enumerate(zip(expected.get("frames", []), actual.get("frames", []))) if a != b]
                bad.append(f"{generator} id {tid}: differs in {diff}" + (f" (first differing frame {frames[0]})" if frames else ""))
    for line in bad:
        print("MISMATCH", line)
    if bad:
        print(f"FAILED: {len(bad)} problem(s), {checked} trajectories compared; do not train")
        return 1
    print(f"OK: {checked} trajectories identical to the reference")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("make-reference", "check"))
    ap.add_argument("--system", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    ap.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--reference", help="check: the reference file")
    ap.add_argument("--out", help="make-reference: output file (systems are merged into an existing file)")
    ap.add_argument("--train-ids", default="0-4")
    ap.add_argument("--validation-ids", default="")
    args = ap.parse_args(argv)
    try:
        layout = lc.load_layout(args.layout)
        if args.mode == "check":
            if not args.reference:
                raise ValueError("check needs --reference")
            return check(args, layout)
        if not args.out:
            raise ValueError("make-reference needs --out")
        return make_reference(args, layout)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"lc_check_hashes: invalid input: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

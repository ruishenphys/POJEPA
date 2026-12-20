"""Write configs/splits/multi_scene_ids.json: the registered ids of every scene of a multi-scene generator
(SPLIT-mixed, Jerry 2026-12-20 01:06 UTC option 丙: each scene gets 1600 / 200 / 200 training / validation / test ids).

For each multi-scene generator (textbook.MULTI_SCENE) and split, walk textbook.split_order(split) and label each id by its
accepted scene (textbook.accepted_scene, i.e. the generator_scene_id of the accepted attempt) until every catalog training
scene holds textbook.SCENE_SPLIT[split] ids. The table is {generator: {scene: {"train": [...], "validation": [...],
"test": [...]}}}; each list is the scene's prefix of split_order, so it equals textbook.scene_ids(generator, scene, split).
A sidecar <out>.meta.json records how far each walk went and the label of every walked id (audit; held-out labels, if
any, are listed there and get no ids). With every multi-scene generator in the table, it is re-read through P2's
datasets.scene_table and the meta records train_prefix_length: P2's encode_v7 --train-count for the whole table.

    python tools/make_multi_scene_ids.py [--out configs/splits/multi_scene_ids.json] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from po_jepa.physlaw import textbook  # noqa: E402

SPLITS = ("train", "validation", "test")
CHUNK = 64


def _label(args):
    generator, tid = args
    return textbook.accepted_scene(generator, tid)


def training_scenes(generator: str) -> tuple:
    return tuple(s.scene for s in textbook.SCENES if s.generator == generator and s.scene is not None)


def walk(generator: str, split: str, pool, quota: int | None = None) -> tuple[dict, list]:
    """(ids per scene, [(id, label), ...] walked) for one generator and split."""
    quota = textbook.SCENE_SPLIT[split] if quota is None else quota
    scenes = training_scenes(generator)
    got = {s: [] for s in scenes}
    walked = []
    order = textbook.split_order(split)
    pos = 0
    while any(len(got[s]) < quota for s in scenes):
        if pos >= len(order):
            raise RuntimeError(f"{generator} {split}: blocks exhausted: {({s: len(v) for s, v in got.items()})}")
        chunk = order[pos:pos+CHUNK]
        pos += len(chunk)
        labels = list(pool.map(_label, [(generator, t) for t in chunk])) if pool else [_label((generator, t)) for t in chunk]
        for t, lab in zip(chunk, labels):
            walked.append((int(t), lab))
            if lab in got and len(got[lab]) < quota:
                got[lab].append(int(t))
    return got, walked


def checked_prefix_lengths(path) -> dict:
    """Load the table at path with P2's reader and return {generator: datasets.train_prefix_length(generator)}."""
    import os
    from po_jepa import datasets
    old = os.environ.get(datasets.SCENE_TABLE_ENV)
    os.environ[datasets.SCENE_TABLE_ENV] = str(path)
    datasets._SCENE_TABLES.pop(str(path), None)          # re-read: the file was just (re)written
    try:
        datasets.scene_table()
        return {g: datasets.train_prefix_length(g) for g in textbook.MULTI_SCENE}
    finally:
        datasets._SCENE_TABLES.pop(str(path), None)
        if old is None:
            os.environ.pop(datasets.SCENE_TABLE_ENV, None)
        else:
            os.environ[datasets.SCENE_TABLE_ENV] = old


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT/"configs"/"splits"/"multi_scene_ids.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--generators", default=",".join(textbook.MULTI_SCENE))
    ap.add_argument("--train-quota", type=int, default=textbook.SCENE_SPLIT["train"],
                    help="training ids per scene (1600; 3200 / 6400 for learning-curve add steps). Validation and test "
                         "stay 200; a larger quota only extends each scene's training prefix (nested)")
    a = ap.parse_args(argv)
    table, meta = {}, {"schema": "multi-scene-ids-meta/1", "quota": {**textbook.SCENE_SPLIT, "train": a.train_quota}, "walked": {}}
    with ProcessPoolExecutor(a.workers) as pool:
        for g in a.generators.split(","):
            table[g] = {s: {} for s in training_scenes(g)}
            meta["walked"][g] = {}
            for split in SPLITS:
                got, walked = walk(g, split, pool, a.train_quota if split == "train" else None)
                for s in got:
                    table[g][s][split] = got[s]
                meta["walked"][g][split] = {"count": len(walked), "labels": [lab for _, lab in walked],
                                            "first": walked[0][0], "last": walked[-1][0]}
                print(f"{g} {split}: walked {len(walked)} ids", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1)+"\n")
    if set(table) == set(textbook.MULTI_SCENE):
        # LC2-fix3: the written table must load through P2's reader (datasets.scene_table), and the meta records P2's
        # finalize inventory (encode_v7 --train-count N = datasets.train_prefix_length over every scene's whole list)
        meta["train_prefix_length"] = checked_prefix_lengths(out)
    Path(str(out)[:-len(".json")]+".meta.json").write_text(json.dumps(meta)+"\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

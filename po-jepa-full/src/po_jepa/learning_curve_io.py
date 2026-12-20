"""LC2: data side of the learning-curve pre-run (generation + encoding plan, per-scene id resolution, frame-hash references).

Task sheet: `task-sheets/2026-12-17_learning-curve-prerun/2026-12-17_learning-curve-prerun_for-vastai.md` section 4 (commands)
and section 6 step 3 (hash check). Decision rule and nested subsets: po_jepa.learning_curve (LC1, unchanged rule).

Scene keys (configs/learning_curve/lc_prerun_layout.json, agreed with the P2 thread "system-level training", 2026-12-20):
  "generator"         a one-scene generator; its training subset of size n is textbook.train_ids(n) (0..1599, then 100000..),
                      its validation population is the whole validation range 1600..1799.
  "generator/scene"   one scene of a multi-scene generator (M1 oscillator_net, M3 unequal_collisions draw the scene per
                      trajectory, and a regenerated (rejected) attempt may draw another scene). Its training subset of size n
                      is the first n ids, in textbook.train_ids order, of the generator's training ids whose *accepted*
                      trajectory has generator_scene_id "generator/scene". Jerry 2026-12-20 01:06 UTC (option 丙): every scene
                      gets 1600 / 200 / 200, so its validation population is the scene's first len(layout.validation) ids of
                      1600..1799 then 200000.. (validation extension). The ids come from the registered table
                      configs/splits/multi_scene_ids.json (tools/make_multi_scene_ids.py, = textbook.scene_ids), read by
                      P2's datasets.scene_table; the encoded manifests' generator_scene_id is checked against it.
                      Encoded inventory (P2 finalize inventory rule): the generator-order prefix textbook.train_ids(N),
                      N = datasets.train_prefix_length(generator, {scene: n_s}) (encode_train_count); validation = the
                      per-scene lists; training and scoring take the exact per-scene subset from that inventory.
Subsets stay nested: a smaller n is a prefix of a larger n for every key (the order is the generator's id order).

Dataset strings come from one table, po_jepa.stage1_systems.dataset_of (P2); the feature folder of a generator is
<features-root>/<DatasetSpec.tag> and each trajectory is <folder>/<id:04d>/ (the run.py convention).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import datasets
from .physlaw import textbook

ENCODE_RECORD_SCHEMA = "lc-encode/1"
REFERENCE_SCHEMA = "lc-reference-hashes/1"
SUBSET2_SCHEMA = "lc-subset/2"


# ---------------------------------------------------------------- keys ----
def split_key(key: str) -> tuple:
    """'generator' -> (generator, None); 'generator/scene' -> (generator, scene)."""
    generator, sep, scene = key.partition("/")
    if not generator or (sep and (not scene or "/" in scene)):
        raise ValueError(f"scene key {key!r} must be 'generator' or 'generator/scene'")
    return generator, (scene if sep else None)


def generators(keys) -> dict:
    """generator -> its keys, in first-appearance order. A generator is either one-scene (one key, no '/') or mixed (only
    'generator/scene' keys); mixing the two forms for one generator is refused."""
    out = {}
    for key in keys:
        generator, scene = split_key(key)
        out.setdefault(generator, []).append(key)
    for generator, ks in out.items():
        forms = {split_key(k)[1] is None for k in ks}
        if len(forms) != 1 or (True in forms and len(ks) != 1):
            raise ValueError(f"generator {generator!r}: give either the generator alone or its scenes, not both: {ks}")
    return {g: tuple(ks) for g, ks in out.items()}


def scene_label(generator: str, generator_scene_id) -> str | None:
    """The scene suffix of a manifest's generator_scene_id for a generator ('unequal_collisions/two_disc' -> 'two_disc')."""
    if not isinstance(generator_scene_id, str):
        return None
    g, sep, scene = generator_scene_id.partition("/")
    if g != generator or not sep or not scene:
        raise ValueError(f"generator_scene_id {generator_scene_id!r} does not belong to {generator!r}")
    return scene


# ---------------------------------------------------------------- dataset table (P2) and folders ----
def dataset_string(generator: str) -> str:
    """The training dataset string of a generator, from the single Stage 1 table (P2, po_jepa.stage1_systems)."""
    try:
        from . import stage1_systems
    except ImportError as exc:      # pragma: no cover - only before P2 is merged
        raise RuntimeError("po_jepa.stage1_systems (P2 system-level training) is required for the dataset strings") from exc
    return stage1_systems.dataset_of(generator, prand="train")


def dataset_tag(dataset: str) -> str:
    return datasets.parse(dataset).tag


def dataset_folder(features_root, generator: str, dataset: str | None = None) -> Path:
    return Path(features_root)/dataset_tag(dataset or dataset_string(generator))


def trajectory_folder(folder, trajectory_id: int) -> Path:
    return Path(folder)/f"{int(trajectory_id):04d}"


def read_features(folder, trajectory_id: int):
    """raw_z.npy of a completed trajectory, memory-mapped (ticks 0..64 x 256 x 1408)."""
    import numpy as np
    path = trajectory_folder(folder, trajectory_id)
    if not (path/"COMPLETE.json").is_file():
        raise FileNotFoundError(f"trajectory {trajectory_id} is not encoded (no COMPLETE.json in {path})")
    return np.load(path/"raw_z.npy", mmap_mode="r")


def is_complete(folder, trajectory_id: int) -> bool:
    return (trajectory_folder(folder, trajectory_id)/"COMPLETE.json").is_file()


def read_manifest(folder, trajectory_id: int) -> dict:
    path = trajectory_folder(folder, trajectory_id)
    if not (path/"COMPLETE.json").is_file():
        raise FileNotFoundError(f"trajectory {trajectory_id} is not encoded (no COMPLETE.json in {path})")
    return json.loads((path/"manifest.json").read_bytes())


def manifest_scene(generator: str, manifest: dict) -> str | None:
    """Scene of an encoded trajectory: controls.schedule.generator_scene_id (v14 acceptance record) or None."""
    sched = (manifest.get("controls") or {}).get("schedule") or {}
    return scene_label(generator, sched.get("generator_scene_id"))


# ---------------------------------------------------------------- per-scene ids ----
# LC2-fix3 (Codex LC2-fix2 P2 x2): one table loader and one inventory resolver, both P2's (po_jepa.datasets.scene_table,
# datasets.train_prefix_length; docs/segments/P2_SYSTEM_TRAINING.md "Finalize inventory rule"). The table path is
# datasets.SCENE_TABLE, or the file named by datasets.SCENE_TABLE_ENV (tests, add steps with an extended table).
def load_scene_table() -> dict:
    """The registered ids of every scene of a multi-scene generator, {generator: {scene: {split: tuple of ids}}}, read and
    checked by P2 (datasets.scene_table: exactly the catalog scenes, ints of the right split, strictly increasing, no id in
    two scenes, at least 1600 / exactly 200 / 200)."""
    return datasets.scene_table()


def _scene_list(table, generator, scene, split) -> tuple:
    try:
        return tuple(table[generator][scene][split])
    except KeyError:
        raise ValueError(f"{generator}/{scene}: no {split} ids in the registered scene table") from None


def resolve_train_ids(generator: str, counts: dict) -> dict:
    """Training ids per key of one generator (counts: key -> n). One-scene generator: textbook.train_ids(n). Scene of a
    multi-scene generator: the first n of the scene's registered training ids (P2's table; nested by construction) -- the
    exact per-scene subset run.py --scene-train-counts trains on (datasets.multi_scene_ids)."""
    keys = tuple(counts)
    if generators(keys) != {generator: keys}:
        raise ValueError(f"counts must name keys of {generator!r} only: {keys}")
    for key, n in counts.items():
        if type(n) is not int or not 1 <= n <= textbook.MAX_TRAIN:
            raise ValueError(f"{key}: training count must be an int in [1, {textbook.MAX_TRAIN}], got {n!r}")
    if split_key(keys[0])[1] is None:
        return {keys[0]: textbook.train_ids(counts[keys[0]])}
    table = load_scene_table()
    out = {}
    for key in keys:
        ids = _scene_list(table, generator, split_key(key)[1], "train")
        if counts[key] > len(ids):
            raise ValueError(f"{key}: {counts[key]} training ids wanted, the registered scene table holds {len(ids)} "
                             "(extend it with tools/make_multi_scene_ids.py --train-quota)")
        out[key] = ids[:counts[key]]
    return out


def encode_train_count(generator: str, counts: dict) -> int:
    """encode_v7 --train-count N for these keys (P2 finalize inventory rule). One-scene generator: N = n (train_ids(n)).
    Multi-scene generator: N = datasets.train_prefix_length(generator, {scene: n_s}), the shortest generator-order prefix
    textbook.train_ids(N) holding every scene's first n_s registered ids (the counts must name every scene)."""
    keys = tuple(counts)
    if generators(keys) != {generator: keys}:
        raise ValueError(f"counts must name keys of {generator!r} only: {keys}")
    if split_key(keys[0])[1] is None:
        return counts[keys[0]]
    return datasets.train_prefix_length(generator, {split_key(k)[1]: n for k, n in counts.items()})


def train_inventory(generator: str, counts: dict) -> tuple:
    """The encoded training inventory of a generator: textbook.train_ids(encode_train_count) (a superset of every key's
    subset; consumers take the exact per-scene subset from it)."""
    return textbook.train_ids(encode_train_count(generator, counts))


def resolve_validation_ids(generator: str, keys, layout) -> dict:
    """Validation population per key (Codex LC2 P2: from the layout, so a smoke layout reads its own ids). One-scene
    generator: the layout's validation range. Scene of a multi-scene generator: the first len(layout.validation) of the
    scene's registered validation ids (1600..1799, then 200000..), which must lie in the layout's mixed_validation blocks."""
    keys = tuple(keys)
    if generators(keys) != {generator: keys}:
        raise ValueError(f"keys must belong to {generator!r} only: {keys}")
    m = len(layout.validation)
    if split_key(keys[0])[1] is None:
        return {keys[0]: tuple(layout.validation)}
    table = load_scene_table()
    out = {}
    for key in keys:
        ids = _scene_list(table, generator, split_key(key)[1], "validation")
        if len(ids) < m:
            raise ValueError(f"{key}: {m} validation ids wanted, the registered scene table holds {len(ids)}")
        ids = tuple(ids[:m])
        if any(not any(i in b for b in layout.mixed_blocks()) for i in ids):
            raise ValueError(f"{key}: registered validation ids outside the layout's blocks {layout.mixed_blocks()}")
        out[key] = ids
    return out


def check_scene_labels(generator: str, ids_of_key: dict, folder) -> int:
    """Every id of a "generator/scene" key must be encoded with that scene as its accepted generator_scene_id (the table
    and the cache must agree). Returns how many ids were checked; raises ValueError on a mismatch."""
    n = 0
    for key, ids in ids_of_key.items():
        scene = split_key(key)[1]
        if scene is None:
            continue
        for tid in ids:
            got = manifest_scene(generator, read_manifest(folder, tid))
            if got != scene:
                raise ValueError(f"{key}: trajectory {tid} is encoded as scene {got!r}, the registered table says {scene!r}")
            n += 1
    return n


def ids_sha256(ids) -> str:
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()


def train_numbers(ids) -> list:
    """People's numbering of a subset (Jerry 2026-12-17 12:22 UTC): training #1..#n in subset order; contiguous id blocks."""
    out, first, ids = [], 1, list(ids)
    i = 0
    while i < len(ids):
        j = i
        while j+1 < len(ids) and ids[j+1] == ids[j]+1:
            j += 1
        out.append(dict(numbers=[first+i, first+j], ids=[ids[i], ids[j]+1]))
        i = j+1
    return out


def subset_record(system: str, counts: dict, train: dict, validation: dict, datasets_of: dict, layout_dict: dict) -> dict:
    """lc-subset/2: per key the count, the id list hash, the people's numbering and the validation population."""
    scenes = {}
    for key, n in counts.items():
        ids = train[key]
        if len(ids) != n:
            raise AssertionError(f"{key}: resolved {len(ids)} ids for count {n}")
        scenes[key] = dict(count=n, dataset=datasets_of[split_key(key)[0]], ids_sha256=ids_sha256(ids),
                           train_numbers=train_numbers(ids), validation_ids=list(validation[key]),
                           validation_sha256=ids_sha256(validation[key]))
    return dict(schema=SUBSET2_SCHEMA, system=system, layout=layout_dict, scenes=scenes)


# ---------------------------------------------------------------- frame-hash references ----
def trajectory_fingerprint(manifest: dict) -> dict:
    """What must be identical between the locally generated reference and the rented machine: every frame's image SHA (and
    the previous frame of a two-frame tubelet), the true states file SHA and the commanded controls. Encoder outputs are not
    compared (the reference is made with --fake-encoder)."""
    frames = manifest.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("manifest has no frames")
    out = dict(frames=[f["image_sha256"] for f in frames], states_sha256=manifest.get("states_sha256"),
               controls_sha256=hashlib.sha256(json.dumps(manifest.get("controls"), sort_keys=True,
                                                         separators=(",", ":")).encode()).hexdigest())
    tub = manifest.get("tubelet")
    if isinstance(tub, dict) and isinstance(tub.get("first_prev"), dict):
        out["first_prev"] = tub["first_prev"].get("image_sha256")
    return out


def compare_fingerprints(reference: dict, actual: dict) -> list:
    """Names of the fields that differ (empty = identical)."""
    return sorted(k for k in set(reference) | set(actual) if reference.get(k) != actual.get(k))

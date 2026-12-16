"""PEXAM5: work-folder layout of the physics exam on per-trajectory-parameter (prand) data (spec §13).

- no --prand: <work>/<scene>/<enc> as before (PEXAM3), readers and features all there;
- --prand train|combo|extrap: the tier's own answers, reports and test features in <work>/<scene>-prand-<mode>/<enc>;
  the readers (probes/) and the fitting library's features (feat/lib_*, feat/train_*) live in the prand=train folder only
  (spec §13.2: readers are fitted once on the prand=train library, frozen and shared by the three tiers).
"""
from pathlib import Path

MODES = ("train", "combo", "extrap")
# dataset strings (the 2000-trajectory split: test 1800-1999, library 1600-1799); double well's drive range [1, 4] covers
# gain=4 (PRAND.md §3), so the prand scene has no gain knob
DATASETS = {"dw": "double_well~prand={m}:2000", "wave": "wave~prand={m}:2000"}
KNOBS = {"dw": "prand={m}", "wave": "prand={m}"}


def roots(work, scene, enc, prand):
    """-> (ROOT, LIB_ROOT): the tier's folder and the folder that holds the shared readers and library features."""
    if prand is None:
        r = Path(work) / scene / enc
        return r, r
    if prand not in MODES:
        raise ValueError(f"prand must be one of {MODES}")
    if scene not in DATASETS:
        raise ValueError(f"{scene} has no per-trajectory parameter table (prand is for {tuple(DATASETS)})")
    return Path(work) / f"{scene}-prand-{prand}" / enc, Path(work) / f"{scene}-prand-train" / enc


def main_reader(grid, prand, base_v8_failed, has_nz, frozen=None):
    """Which reader reads this grid's answers (spec §11.9, §13.2; Codex PEXAM5 #1).
    No prand / prand=train (ID): the formal linear reader linear_<grid>; when its V8 fails and the answers hold the nz reader,
    linear_<grid>nz. combo / extrap: the ID tier's choice `frozen` (report3 V8[grid]["main_reader"] of prand=train), whatever
    this tier's own V8 says - the three tiers must be read by the same reader; no fallback to the other reader."""
    names = (f"linear_{grid}", f"linear_{grid}nz")
    if prand in ("combo", "extrap"):
        if frozen not in names:
            raise ValueError(f"prand={prand}: the main reader of grid {grid} must be the one chosen on prand=train, got {frozen!r}")
        return frozen
    if frozen is not None:
        raise ValueError("a frozen reader choice is only for prand=combo / extrap")
    return names[1] if (base_v8_failed and has_nz) else names[0]

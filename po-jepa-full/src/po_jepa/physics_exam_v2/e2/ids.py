"""Trajectory ids of every split per scene code (SPLIT-mixed, Jerry 2026-12-20 01:06 UTC option 丙: every scene gets
1600 / 200 / 200, also the scenes of a multi-scene generator, and the exam sets likewise 200 per scene).

  validation, test   physlaw.textbook.scene_ids(generator, scene, split, n) (1600.. then 200000.. / 1800.. then 210000..)
  certification      first n ids of 12000..12199 then CERTIFICATION_EXTENSION whose accepted scene is the code
  obs_fit / obs_check / qualification / arx
                     positions [0, 200) / [200, 300) / [300, 500) / [500, 900) of the scene's training order
                     (textbook.scene_ids(generator, scene, "train", 900)); for a one-scene generator these are ids
                     0-199 / 200-299 / 300-499 / 500-899 as before.

The scene label of an id is the accepted trajectory's scene (scenes.Generator.traj -> code; identical to
textbook.accepted_scene). The lists are written once to <e2>/<unit>/ids.json by the windows stage and read from there by
every later stage, so the (slow) scene labelling runs once.
"""
from __future__ import annotations

import json
from pathlib import Path

from ...physlaw import textbook
from ...physlaw.experiments import BLOCKS
from . import constants as C
from .scenes import SCENES, generator

CERTIFICATION_EXTENSION = BLOCKS["exam_check_extension"]   # 220000-229999: exam_check continuation for multi-scene generators
TRAIN_SLICES = {"obs_fit": (0, 200), "obs_check": (200, 300), "qualification": (300, 500), "arx": (500, 900)}
SPLITS = ("validation", "qualification", "certification", "test", "obs_fit", "obs_check", "arx")
SIZE = {"validation": 200, "test": 200, "certification": 200}


def _label(gen):
    G = generator(gen)
    return lambda t: G.traj(int(t)).code


def _first(order, code, n):
    gen, scene = SCENES[code]
    if scene is None:
        return list(order[:n])
    lab, out = _label(gen), []
    for t in order:
        if lab(t) == code:
            out.append(int(t))
            if len(out) == n:
                return out
    raise ValueError(f"{code}: only {len(out)} of {n} ids in the registered blocks")


def scene_split_ids(code: str, split: str, n_cap: int | None = None) -> list:
    """Ids of one scene in one split (n_cap: smoke cap per scene and split)."""
    gen, scene = SCENES[code]
    if split in ("validation", "test"):
        order = textbook.split_order(split)
        n = SIZE[split] if n_cap is None else min(n_cap, SIZE[split])
        return _first(order, code, n)
    if split == "certification":
        order = tuple(C.CERTIFICATION_IDS)+tuple(CERTIFICATION_EXTENSION)
        n = SIZE[split] if n_cap is None else min(n_cap, SIZE[split])
        return _first(order, code, n)
    lo, hi = TRAIN_SLICES[split]
    if n_cap is not None:
        hi = min(hi, lo+n_cap)
    return _first(textbook.split_order("train"), code, hi)[lo:hi]


def build(codes, n_cap=None) -> dict:
    return {code: {sp: scene_split_ids(code, sp, n_cap) for sp in SPLITS} for code in codes}


def save(path, table):
    Path(path).write_text(json.dumps(table, indent=0))


def load(path) -> dict:
    return json.loads(Path(path).read_text())

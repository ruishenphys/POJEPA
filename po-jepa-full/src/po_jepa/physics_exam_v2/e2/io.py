"""Read-side interface of the measurement chain for the other stages (E3 answer sheets and certification, the
learning-curve stage). Paths follow pipeline.py; the slot inputs and coverage counts live in slots.py and are re-exported.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import pipeline as P
from . import readers as rd
from .scenes import SCENES, generator
from .slots import coverage_counts, load_slot_inputs, unit_name  # noqa: F401  (re-exported for E3)


def load_readers(e2_dir, system):
    """({visible group: (R1, selected R2 or None)}, Router) of a system."""
    system = unit_name(system)
    sel = P.unit_dir(e2_dir, system)
    from .slots import selected_r2
    r2 = selected_r2(e2_dir, system)
    out = {}
    for g in P.all_groups(e2_dir, system):
        r1, cands = P.load_group_readers(e2_dir, system, g)
        out[g] = (r1, cands.get(r2[g]) if r2.get(g) else None)
    del sel
    return out, P.load_router(e2_dir, system)


def scene_actions(code, trajectory_id, split="test") -> np.ndarray:
    """Executed actions u_0 .. u_63 [64, 2] of a trajectory (same for every split: ids are global per generator)."""
    del split
    return np.asarray(generator(SCENES[code][0]).traj(int(trajectory_id)).u, np.float64)


def features_dir(features_root, code, split="test") -> Path:
    """Encoded caches of a scene: <features_root>/<generator> (ids are global per generator)."""
    del split
    return Path(features_root)/SCENES[code][0]


load_features = rd.load_features

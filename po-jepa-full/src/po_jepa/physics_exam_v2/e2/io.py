"""Read-side interface of the measurement chain for the other stages (E3 answer sheets and certification, the
learning-curve stage). Paths follow pipeline.py; the slot inputs and coverage counts live in slots.py and are re-exported.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import pipeline as P
from .scenes import SCENES, generator
from .slots import coverage_counts, load_slot_inputs, unit_name  # noqa: F401  (re-exported for E3)


def load_readers(e2_dir, system, allow_development=False):
    """({visible group: (R1, selected R2 or None)}, Router) of a system. Formal by default: smoke / fake-encoder /
    unstamped products and an uncertified router raise (pipeline.DevelopmentProduct, RoutingNotCertified)."""
    system = unit_name(system)
    from .slots import development_budget, selected_r2
    budget = development_budget() if allow_development else None
    r2 = selected_r2(e2_dir, system, budget)
    out = {}
    for g in P.all_groups(e2_dir, system, budget):
        r1, cands = P.load_group_readers(e2_dir, system, g, budget)
        out[g] = (r1, cands.get(r2[g]) if r2.get(g) else None)
    return out, P.load_router(e2_dir, system, budget)


def scene_actions(code, trajectory_id, split="test") -> np.ndarray:
    """Executed actions u_0 .. u_63 [64, 2] of a trajectory (same for every split: ids are global per generator)."""
    del split
    return np.asarray(generator(SCENES[code][0]).traj(int(trajectory_id)).u, np.float64)


def features_dir(features_root, code, split="test") -> Path:
    """Encoded caches of a scene: <features_root>/<generator> (ids are global per generator)."""
    del split
    return Path(features_root)/SCENES[code][0]


def load_features(root, tid, allow_development=False) -> np.ndarray:
    """Encoded cache <root>/<tid:04d>/raw_z.npy with root = features_dir(...), through pipeline.load_z (review E2-fix1
    F1). Formal by default: a cache without a registered real-encoder provenance raises pipeline.DevelopmentProduct;
    allow_development=True reads smoke / fake-encoder caches."""
    from .slots import development_budget
    root = Path(root)
    return P.load_z(root.parent, root.name, int(tid), development_budget() if allow_development else None)

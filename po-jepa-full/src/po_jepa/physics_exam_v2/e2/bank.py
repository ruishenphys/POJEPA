"""Intervention action bank and donor assignment (PR 12.2; supplementary 1.4).

Bank: BANK_SIZE sequences of 64 ticks per (system, visible group), ids 13000.. (physlaw.experiments.BLOCKS["action_bank"],
seeds disjoint from every other set), drawn from the action generator of the group's scene: the v1.4 schedule row of the
generator at attempt 0 (law systems: physlaw.v14_dataset.plan; M3: the model's prefix + suffix plan; Stage 1 scenes:
v14_scenes.plan), with all protocol classes in their registered proportions [自定: the schedule generator without the
post-generation acceptance, which judges a simulated trajectory and is not part of the action generator]. A visible group
is one scene with one body count, so "mixed in the registered scene proportions" is the scene's own generator. The bank
array is hashed (sha256 of the float64 bytes) before any window is assigned.

Assignment (PR 12.2, 14.8): for each (trajectory, start s, horizon H) window, the bank is ordered by a permutation drawn
from SeedSequence([DONOR_SEED, generator index, trajectory id, s, H]); the donor is the first sequence whose actions on the
absolute ticks s .. s+H-1 differ from the window's own future actions by a mean per-tick norm >= 0.40. No donor -> no QA2
for that window (counted). Every arm, seed, reference and shortcut uses the same assignment.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import constants as C
from .scenes import LEGACY, SCENES

GENERATOR_INDEX = {g: i for i, g in enumerate(sorted({g for g, _ in SCENES.values()}))}


def schedule_actions(generator: str, tid: int) -> np.ndarray:
    """The generator's action schedule of id `tid` at attempt 0 -> [64, 2]."""
    if generator in LEGACY:
        from ... import v14_scenes
        return np.asarray(v14_scenes.plan(generator, int(tid)).u, np.float64)
    from ...physlaw import v14_dataset
    if generator == "unequal_collisions":
        m = v14_dataset.model(generator)
        return np.asarray(v14_dataset._m3_schedule(m.plan(int(tid))).u, np.float64)
    return np.asarray(v14_dataset.plan(generator, int(tid)).u, np.float64)


@dataclass
class Bank:
    group: str
    generator: str
    ids: np.ndarray            # [B]
    u: np.ndarray              # [B, 64, 2]
    sha256: str

    def save(self, folder):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        name = self.group.replace("/", "_")
        np.savez(folder/f"{name}.npz", ids=self.ids, u=self.u)
        (folder/f"{name}.json").write_text(json.dumps({"group": self.group, "generator": self.generator,
                                                       "size": int(len(self.ids)), "sha256": self.sha256}, indent=1))

    @classmethod
    def load(cls, folder, group):
        folder = Path(folder); name = group.replace("/", "_")
        meta = json.loads((folder/f"{name}.json").read_text())
        d = np.load(folder/f"{name}.npz")
        b = cls(group, meta["generator"], d["ids"], d["u"], meta["sha256"])
        if digest(b.u) != b.sha256:
            raise ValueError(f"bank {group}: sha256 mismatch (the frozen bank was changed)")
        return b


def digest(u) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(u, np.float64)).tobytes()).hexdigest()


def build(generator: str, group: str, size: int = C.BANK_SIZE) -> Bank:
    ids = np.asarray(list(C.BANK_IDS)[:size], np.int64)
    u = np.stack([schedule_actions(generator, int(t)) for t in ids])
    return Bank(group, generator, ids, u, digest(u))


def eligible(u_traj: np.ndarray, s: int) -> bool:
    """QA2 eligibility (PR 12.2): context actions u_{s-32} .. u_{s-1} have >= 8 non-zero ticks and summed norm >= 1.2."""
    ctx = np.asarray(u_traj, np.float64)[s-C.CONTEXT:s]
    norms = np.linalg.norm(ctx, axis=1)
    return bool((norms > 0).sum() >= C.QA2_MIN_NONZERO_TICKS and norms.sum() >= C.QA2_MIN_ACTION_SUM)


def assign(bank: Bank, generator: str, tid: int, u_traj: np.ndarray, s: int, H: int) -> int:
    """Index into the bank of the window's donor, or -1 when no sequence differs enough."""
    own = np.asarray(u_traj, np.float64)[s:s+H]
    ss = np.random.SeedSequence([C.DONOR_SEED, GENERATOR_INDEX[generator], int(tid), int(s), int(H)])
    order = np.random.default_rng(ss).permutation(len(bank.ids))
    diff = np.linalg.norm(bank.u[:, s:s+H]-own[None], axis=2).mean(1)
    ok = diff[order] >= C.DONOR_MIN_MEAN_DIFF
    return int(order[np.argmax(ok)]) if ok.any() else -1

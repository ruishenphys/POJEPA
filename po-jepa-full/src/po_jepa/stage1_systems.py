"""P2 (2026-12-20): the Stage 1 training units of the classical-mechanics subset, one model per (arm, seed, unit).

Source of truth for which dataset strings a system-level model trains on. The five decision units are the physics systems of
the four-systems supplementary pre-registration (t3, section 1.1, with amendment 6: rotation R added): kinematics (K),
newton (N), collisions (C), rotation (R), vibration (O). Each system's training scenes are pooled in one training set (one
dataset string per generator; a multi-scene generator, M1 oscillator_net and M3 unequal_collisions, draws its scene per
trajectory, so one dataset string holds several catalog scenes). The double well is an additional single-scene unit judged
under the 2026-12-16 relative-judgement pre-registration and never enters a system family.

Choices made here [self-chosen by thread P2, not decided by the PI]:
- encoder = vjepa21 for every scene (pre-registration section 1.3: primary encoder V-JEPA 2.1);
- tubelet = pair for every scene except the double well, following the 2026-12-16 encoding rule (systems whose state includes a
  velocity that one frame cannot show use the two-frame pair; the first-order double well duplicates one frame);
- prand = train for training; the exam's layer-2 sets use the same strings with prand = combo / extrap (dataset_of).

Naming (collaboration rules section 8): physics system -> scene; generator names are code identifiers and never change.
"""
from __future__ import annotations

from . import datasets, variants
from .physlaw import textbook

ENCODER = "vjepa21"
COUNT = 2000
PRAND_MODES = ("train", "combo", "extrap")
# generators whose scenes are drawn per trajectory (catalog rows with a scene name)
MULTI_SCENE = {s.generator for s in textbook.SCENES if s.scene is not None}

# Decision units in catalog order (textbook.SYSTEM_ORDER), and their short letters in the pre-registration.
SYSTEM_LETTERS = {"kinematics": "K", "newton": "N", "collisions": "C", "rotation": "R", "vibration": "O"}
UNITS = tuple(SYSTEM_LETTERS)
ADDITIONAL_UNITS = ("double_well",)


def _knobs(generator: str, prand: str) -> str:
    """Canonical variant text of a scene's v1.4 dataset string."""
    if generator in datasets.LAW_SYSTEMS:
        raw = f"encoder={ENCODER},horizon=64,prand={prand},spec=4,tubelet=pair"
    elif generator == "double_well":
        raw = f"encoder={ENCODER},horizon=64,prand={prand},schedule=v14"
    elif generator in ("pendulum", "bouncing_balls"):
        raw = f"encoder={ENCODER},horizon=64,prand={prand},schedule=v14,tubelet=pair"
    else:
        raise ValueError(f"{generator!r} has no v1.4 Stage 1 dataset string")
    return variants.format(generator, variants.parse(generator, raw))


def dataset_of(generator: str, prand: str = "train") -> str:
    """The v1.4 Stage 1 dataset string of a generator, e.g. 'tilt_single_puck~encoder=vjepa21,…,tubelet=pair:2000'."""
    if prand not in PRAND_MODES:
        raise ValueError(f"prand must be one of {PRAND_MODES}")
    return f"{generator}~{_knobs(generator, prand)}:{COUNT}"


def _generators(system: str) -> tuple:
    out = []
    for scene in textbook.scenes_of(system):
        if scene.generator not in out:
            out.append(scene.generator)
    return tuple(out)


# physics system -> its training generators (simple to complex, each generator once)
SYSTEM_GENERATORS = {name: _generators(name) for name in UNITS}
# physics system -> training dataset strings (prand = train); the first one is the mixture's anchor
SYSTEM_SCENES = {name: tuple(dataset_of(g) for g in gens) for name, gens in SYSTEM_GENERATORS.items()}
ADDITIONAL_SCENES = {"double_well": dataset_of("double_well")}


def system_of(generator: str) -> str:
    """The decision unit a generator trains in (double_well -> 'double_well')."""
    if generator in ADDITIONAL_UNITS:
        return generator
    for name, gens in SYSTEM_GENERATORS.items():
        if generator in gens:
            return name
    raise ValueError(f"{generator!r} is not a Stage 1 training generator")


def scene_keys(system: str) -> tuple:
    """Per-scene keys of a unit for --scene-train-counts: 'generator' for a one-scene generator, 'generator/scene' for every
    catalog scene of a multi-scene generator."""
    if system in ADDITIONAL_UNITS:
        return (system,)
    return tuple(s.generator if s.scene is None else f"{s.generator}/{s.scene}" for s in textbook.scenes_of(system))


def mixture(system: str) -> "datasets.Mixture":
    """The system-level mixture (datasets.Mixture named after the system)."""
    if system not in SYSTEM_SCENES:
        raise ValueError(f"unknown Stage 1 physics system {system!r}; units: {UNITS}")
    return datasets.Mixture(system, tuple(datasets.parse(text) for text in SYSTEM_SCENES[system]))

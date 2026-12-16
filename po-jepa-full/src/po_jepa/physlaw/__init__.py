"""DSET1 (P1 of the physics-learning dataset, spec v1.0 §10): common framework for the new law-audit systems.

Spec: project folder unified-plan/physics-dataset/2026-12-16_physics-learning-dataset-spec.md (v1.0, frozen protocol).
Segment notes: docs/segments/DSET1.md.

Layout
- core.py        registration order (system index 13 onward), random streams 0/1/14/15/16 and the new 17–20, per-trajectory
                 coefficient sampling (PRAND style plus exact-zero mass and identifiable-coordinate metadata, worlds=K),
                 appearance sampler, commanded actions, family-split assertions, certification records, the LawModel base.
- time_index.py  the time-index protocol of spec §3.8 (K = 8 transitions, K + 1 feature steps; dup / pair raw-frame ranges)
                 with assertions; prehistory_generation (pair systems start at t = -1 with one zero-action pre-run tick).
- render.py      resolution-independent vector rendering (anti-aliased discs, rings, segments, zigzag springs, grid).
- certify.py     I0 tools: reference comparison, measured convergence order, scale-normalised conservation/budget errors,
                 non-degenerate event checks, KS + DKW equivalence test.
- leakage.py     I6a / I6b / I6c / I6d leakage checks (by-family 5-fold, bootstrap upper bounds).
- mechanics.py   reference systems M1 oscillator_net and M2 forced_bodies (event-driven RK4 discs).
- adapter.py     the exam adapter interface of spec §8.1 (signatures fixed in P1, handed to the exam thread in P8).

Nothing here is imported by the 13 pre-existing systems; with these two systems unregistered in a dataset string nothing changes.
"""
from .core import FIRST_INDEX, ORDER, SYSTEM_INDEX, IMPLEMENTED, SPEC_VERSION, model  # noqa: F401

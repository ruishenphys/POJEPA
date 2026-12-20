"""E3 side of the E2 boundary for the Stage 1 scenes (Codex E3-fix2 R1, R2).

E2 (pipeline.DIRNAME) has a unit of its own for the double well but none for the pendulum: the Stage 1 pendulum is E2
scene O2 (generator `pendulum`, e2/scenes.py) inside unit O (dirname `vibration`). E3 therefore reads the pendulum
from E2's checked O products, restricted to scene O2:

- slot inputs: E2 `load_slot_inputs(e2, "O")` (stamp, routing, table and SAR checks of E2), each O slot restricted to the
  clusters whose stratum is O2 (cluster sums are per trajectory, so the restriction is exact) and renamed to the
  pendulum slot. The V1b / V1c flags are the pooled O flags (E2 checks them per pooled slot; see docs/segments/E3.md).
- coverage: E2 `coverage_counts(e2, "O")` per-scene counts of O2.
- window tables: E2 `pipeline.load_table(e2, "O", split)` (all E2 read-side checks), rows of O2 (scoring.load_e2_table).

Coverage contract (prereg 12.4; certify.coverage): E2's `coverage_counts` gives {windows, trajectories, scenes} per slot
on the test split after the resolvability filter. For a Stage 1 QA2 slot, qa2_windows / qa2_trajectories are those
filtered counts (pendulum: the O2 scene entry). The double-well barrier-crossing count is used only if E2 supplies it
(`crossing_trajectories` in the slot entry); E2-fix4 3e5728b writes it (scored windows that cross, QA1 own branch, QA2
either branch); an E2 product without it still fails with `dw_crossing_trajectories<20` rather than renaming the total
trajectory count.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import certify
from . import registry

E2_SOURCE = {"pendulum": ("O", "O2")}           # Stage 1 unit -> (E2 unit, E2 scene code)


def e2_source(unit):
    """(E2 unit key, E2 scene code or None) of a judgement unit; KeyError if E2 has no source for it."""
    from .e2 import pipeline as P
    if unit in P.DIRNAME:
        return unit, None
    if unit in E2_SOURCE:
        src, code = E2_SOURCE[unit]
        from .e2.scenes import SCENES, SYSTEM_SCENES
        if src not in P.DIRNAME or code not in SYSTEM_SCENES[src] or SCENES[code][0] != unit:
            raise KeyError(f"{unit}: E2 scene {code} of unit {src} is not the {unit} generator")
        return src, code
    raise KeyError(f"{unit}: E2 has no unit or scene for it (pipeline.DIRNAME, E2_SOURCE)")


def _sub(x, keep):
    return None if x is None else np.asarray(x)[keep]


def restrict_slot_input(si, stratum, label):
    """The SlotInput restricted to the clusters of one stratum (scene code), strata relabelled `label`."""
    if si.strata is None:
        raise ValueError("slot input has no strata; cannot restrict it to one scene")
    keep = np.asarray([str(s) == stratum for s in si.strata])
    if not keep.any():
        raise ValueError(f"slot input has no cluster of scene {stratum}")
    new = np.full(len(keep), -1, np.int64)
    new[keep] = np.arange(int(keep.sum()))

    def pr(p):
        return certify.Predictor(p.E1[keep], _sub(p.E2, keep), p.window_equal_denominator)

    def we(w):
        if w is None:
            return None
        c = np.asarray(w.cluster, np.int64)
        m = (c >= 0) & keep[np.clip(c, 0, None)]
        return certify.WindowErrors(w.err[m], w.den[m], new[c[m]], _sub(w.err2, m))
    return certify.SlotInput(np.asarray(si.M)[keep], pr(si.oracle), pr(si.sar), {k: pr(v) for k, v in si.nulls.items()},
                             we(si.sar_windows), we(si.n4_windows), si.min_signal_ok, si.robustness_ok,
                             si.second_reader_ok, np.asarray(si.trajectory_ids)[keep],
                             np.full(int(keep.sum()), label, dtype=object))


def load_slot_inputs(loader, e2, unit, allow_development=False):
    """{Slot: SlotInput} of a judgement unit through E2's `loader` (slots.load_slot_inputs)."""
    src, code = e2_source(unit)
    raw = loader(e2, src, allow_development=allow_development)
    if code is None:
        return raw
    return {replace(s, scene=unit): restrict_slot_input(v, code, unit) for s, v in raw.items()
            if s.quantity in registry.unit(unit).quantities}


def scene_coverage(slot, c):
    """certify.coverage keyword arguments of a Stage 1 slot from E2's coverage entry (already-converted kwargs pass)."""
    if c is None or "windows" not in c:
        return c
    qa2 = slot.quantity == "QA2"
    return dict(crossing_trajectories=c.get("crossing_trajectories"),
                qa2_windows=c["windows"] if qa2 else None, qa2_trajectories=c["trajectories"] if qa2 else None)


def coverage_counts(counter, e2, unit, budget=None):
    """{slot key: counts} of a judgement unit through E2's `counter` (slots.coverage_counts); Stage 1 slots get
    certify.coverage keyword arguments (scene_coverage), systems keep E2's entry (certify.coverage_system)."""
    from .judge import Slot
    src, code = e2_source(unit)
    raw = counter(e2, src, budget=budget)
    if registry.unit(unit).kind == "system":
        return raw
    out = {}
    for key, c in raw.items():
        _, q, h = key.split("/")
        if q not in registry.unit(unit).quantities:
            continue
        s = Slot(unit, q, int(h.lstrip("T")))
        if code is not None:
            sc = c["scenes"].get(code, {})
            c = {"windows": int(sc.get("retained", 0)), "trajectories": int(sc.get("trajectories", 0))}
        out[s.key] = scene_coverage(s, c)
    return out

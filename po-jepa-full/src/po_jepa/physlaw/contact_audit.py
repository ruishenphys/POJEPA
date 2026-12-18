"""M1 contact-window audit for dataset revision v1.3 (r10 §5 F1).

r10 §5 F1 (approved by Jerry 2026-12-17 01:03 UTC): a window "with contact" is one in which any tick has an active contact
constraint (normal force > 0), an impact, or a disc-pair gap <= 0.5 px (mechanics.CONTACT_FLAG_GAP), persistent pressing
included. Hard gate: such windows are <= 20 % of all M1 windows, and <= 30 % in every topology and every parameter bin.

Choices made here (not fixed by r10; marked "self-chosen" in the hand-off):
- trajectories: the v1.3 schedule (physlaw.schedule.generate on the action stream, horizon 64); A0 class starts at rest
  (initial velocities 0, offsets kept, schedule.SYSTEMS a0_rest_start);
- windows: every legal (start s, horizon T) of the registered protocol with T in MAIN_HORIZONS = (8, 16) (schedule.LEGAL_STARTS),
  covering the 32-tick context and the prediction, i.e. tick intervals [s - 32, s + T) (the gate uses these; the prediction
  part alone, [s, s + T), is reported as "windows_pred");
- parameter bins: each coefficient on its own (marginal bins): k in three log-equal bins of its training range, gamma in
  {0, (0, 0.2], (0.2, 0.4]} (extrapolation values above 0.4 join the last bin), m0 in three log-equal bins of [0.5, 2]
  (extrapolation masses above 2 join the last bin). Under v1.4 (gamma U[0, 0.1], V14-integ) the gamma bins are {0, (0, 0.05],
  (0.05, 0.1]} (bins_of(params, "v1.4")).
"""
from dataclasses import replace
import math

import numpy as np

from . import core, schedule
from .mechanics import K_A

NAME = "oscillator_net"
MAIN_HORIZONS = (8, 16)
GATE_OVERALL = .20
GATE_CELL = .30
K_EDGES = tuple(math.exp(x) for x in np.linspace(math.log(K_A/2), math.log(4*K_A), 4)[1:-1])
M_EDGES = tuple(math.exp(x) for x in np.linspace(math.log(.5), math.log(2.), 4)[1:-1])


GAMMA_EDGES = {"v1.3": (0., .2), "v1.4": (0., .05)}   # V14-integ: v1.4 gamma range U[0, 0.1] -> {0, (0, 0.05], (0.05, 0.1]}


def bins_of(params: dict, protocol: str = "v1.3") -> dict:
    """Marginal parameter bins of one trajectory: {"k": 0..2, "gamma": 0..2, "m0": 0..2}. protocol "v1.4" (V14-integ): the
    damping bins of the v1.4 range (physlaw.v14_dataset.M1_GAMMA_EDGES_V14); k and m0 ranges are unchanged under v1.4."""
    g = params["gamma"]
    edge = GAMMA_EDGES[protocol][1]
    return {"k": int(np.searchsorted(K_EDGES, params["k"], side="right")),
            "gamma": 0 if g == 0. else (1 if g <= edge else 2),
            "m0": int(np.searchsorted(M_EDGES, params["m0"], side="right"))}


def windows() -> tuple:
    """(s, T) of every legal window with T in MAIN_HORIZONS."""
    return tuple((s, T) for T in MAIN_HORIZONS for s in schedule.LEGAL_STARTS[T])


def setup_and_schedule(trajectory_id: int, mode: str = "train", shape: str | None = None):
    """→ (setup, schedule) of one v1.3 M1 trajectory (A0: bodies start at rest)."""
    m = core.model(NAME)
    setup = m.setup(trajectory_id, mode, shape)
    sch = schedule.generate(NAME, core.rng(NAME, trajectory_id, core.STREAM_ACTION), schedule.HORIZON)
    if sch.cls == "A0" and schedule.schedule_of(NAME).a0_rest_start:
        setup = replace(setup, geometry={**setup.geometry, "v0": np.zeros_like(setup.geometry["v0"])})
    return setup, sch


def simulate(trajectory_id: int, mode: str = "train", shape: str | None = None):
    """→ (setup, schedule, truth) of one v1.3 M1 trajectory."""
    setup, sch = setup_and_schedule(trajectory_id, mode, shape)
    return setup, sch, core.model(NAME).truth(setup, sch.u)


def audit(trajectory_id: int, mode: str = "train", shape: str | None = None) -> dict:
    """One trajectory's contact record (a simulation error is recorded, never hidden)."""
    m = core.model(NAME)
    try:
        setup, sch, truth = simulate(trajectory_id, mode, shape)
    except RuntimeError as ex:
        setup = m.setup(trajectory_id, mode, shape)
        return {"id": trajectory_id, "mode": mode, "topology": setup.geometry["topology"], "error": str(ex),
                "bins": bins_of(setup.params)}
    flags = m.contact_ticks(truth)
    wins = {f"{s}:{T}": m.window_has_contact(truth, s-schedule.CONTEXT, s+T) for s, T in windows()}
    pred = {f"{s}:{T}": m.window_has_contact(truth, s, s+T) for s, T in windows()}
    ev = truth["events"]
    return {"id": trajectory_id, "mode": mode, "topology": setup.geometry["topology"], "class": sch.cls, "error": None,
            "bins": bins_of(setup.params), "params": {k: setup.params[k] for k in ("k", "gamma", "m0")},
            "contact_ticks": int(flags.sum()), "contact_tick_list": [int(t) for t in np.flatnonzero(flags)],
            "windows": wins, "windows_pred": pred,
            "impacts": sum(e[1] == "collision" for e in ev), "entries": sum(e[1] == "contact_start" for e in ev),
            "walls": sum(e[1] == "wall" for e in ev), "projection": truth["projection"],
            "loss": float(sum(x[2] for x in truth["contact_losses"])), "E_scale": float(truth["E_scale"])}


def shares(records, key: str = "windows") -> dict:
    """Contact-window shares: overall, per topology, per (coefficient, bin) and per class (class: reported only).
    Each cell: {"windows", "contact", "share"}. Errors are counted separately and make the gate fail.
    key: "windows" (context + prediction, the gated definition) or "windows_pred" (prediction only, reported)."""
    def cell():
        return {"windows": 0, "contact": 0}
    out = {"overall": cell(), "topology": {}, "bins": {}, "class": {}, "errors": 0, "trajectories": 0}
    for r in records:
        if r["error"] is not None:
            out["errors"] += 1
            continue
        out["trajectories"] += 1
        keys = [out["overall"], out["topology"].setdefault(r["topology"], cell()), out["class"].setdefault(r["class"], cell())]
        keys += [out["bins"].setdefault(f"{c}={b}", cell()) for c, b in sorted(r["bins"].items())]
        for flag in r[key].values():
            for c in keys:
                c["windows"] += 1; c["contact"] += int(flag)
    for c in [out["overall"], *out["topology"].values(), *out["bins"].values(), *out["class"].values()]:
        c["share"] = c["contact"]/c["windows"] if c["windows"] else float("nan")
    return out


def gate(sh: dict, overall: float = GATE_OVERALL, cell: float = GATE_CELL) -> list:
    """Failures of the F1 hard gate (empty list: pass)."""
    fails = []
    if sh["errors"]:
        fails.append(f"{sh['errors']} trajectories failed to simulate")
    if not sh["overall"]["share"] <= overall:
        fails.append(f"overall {sh['overall']['share']:.3f} > {overall}")
    for group in ("topology", "bins"):
        for key, c in sorted(sh[group].items()):
            if not c["share"] <= cell:
                fails.append(f"{group} {key} {c['share']:.3f} > {cell}")
    return fails

"""Exam adapter interface of the law-audit systems (spec v1.0 §8.1). P1 fixes the signatures; P8 hands them to the exam thread.

`ExamAdapter` is the contract (typing.Protocol). `LawExamAdapter` implements it on top of a LawModel for the systems that
exist; the two items that depend on later phases say so explicitly instead of returning placeholders:
- theta_hat(context, "vis") needs the I1a-vis probe of P7 (raises until an estimator is attached with attach_estimator);
- certification(system) returns the stored records (the "pending" gates are P7/P8 work).
All ids, ticks and windows follow the time-index protocol (time_index.py); one adapter object = one dataset string
(system + prand mode + shape + worlds).
"""
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from . import core
from .time_index import TimeIndex


@dataclass(frozen=True)
class Window:
    trajectory_id: int
    t0: int
    T: int


@dataclass(frozen=True)
class TrueState:
    """A continuable full state at an integer tick of one trajectory (spec §8.1 true_state; exam §11.1 "真起点")."""
    trajectory_id: int
    tick: int
    vector: np.ndarray


@runtime_checkable
class ExamAdapter(Protocol):
    name: str
    symmetry_manifest: dict
    action_manifest: dict
    wrong_laws: dict

    def readout_target(self, hidden: np.ndarray) -> np.ndarray: ...
    def velocity_target(self, hidden_prev: np.ndarray, hidden: np.ndarray) -> np.ndarray: ...
    def true_state(self, trajectory_id: int, tick: int) -> TrueState: ...
    def simulate(self, state: TrueState, params: dict | None, actions: np.ndarray, ticks: int, noise_key=None) -> np.ndarray: ...
    def render(self, states: np.ndarray, appearance: "core.Setup", view: str = "main", resolution: int = 256) -> np.ndarray:
        """appearance = the trajectory's Setup (colours from stream 14 and the geometry that draws links), not a bare dict."""
    def param_table(self) -> list: ...
    def law_quantities(self, readout: np.ndarray, params: dict) -> dict: ...
    def events(self, trajectory_id: int) -> list: ...
    def event_labels(self, window: Window) -> dict: ...
    def observability(self, window: Window) -> bool: ...
    def applicability_mask(self, window: Window) -> dict: ...
    def theta_hat(self, context: dict, level: str) -> dict: ...
    def observable_state(self, trajectory_id: int, tick: int) -> np.ndarray: ...
    def time_index(self, trajectory_id: int) -> list: ...
    def certification(self, system: str) -> list: ...
    def ensemble(self, trajectory_id: int, start: int, r: int) -> np.ndarray: ...


CERT_DIR = Path(__file__).resolve().parents[3]/"reference"/"physlaw"


class LawExamAdapter:
    """ExamAdapter for an implemented LawModel. spec=None: the legacy dataset string of the system (unchanged). spec=4 (V14-rotation,
    data spec v1.4, physlaw.core.V14_SPEC): the v1.4 dataset string, so the trajectory of an id is its accepted generation
    (physlaw.v14_dataset.accepted: the coefficients, initial values, appearance and actions of the accepted attempt), the v1.4 model
    and the v1.4 horizon (64); worlds is not accepted under spec=4 (as the dataset strings)."""

    def __init__(self, system: str, mode: str = "train", shape: str | None = None, worlds: int | None = None,
                 horizon: int | None = None, spec: int | None = None):
        from . import time_index
        if spec is not None and spec not in core.spec_versions(system):
            raise ValueError(f"{system}: spec must be one of {core.spec_versions(system)}")
        if spec is None and core.spec_version(system) == core.V14_SPEC:
            spec = core.V14_SPEC                       # v1.4-only scenes have no legacy string
        if spec == core.V14_SPEC and worlds is not None:   # after the default (V14-rotation fix 1, Codex P3)
            raise ValueError("spec=4 adapters take no worlds (the v1.4 dataset strings do not)")
        self.spec = spec
        self.model = core.model(system, spec)
        self.name = system
        self.mode, self.shape, self.worlds = mode, shape, worlds
        default = time_index.horizon_of(system, spec) if spec == core.V14_SPEC else core.horizon(system)
        self.horizon = default if horizon is None else horizon     # the system's main trajectory length
        self.symmetry_manifest = self.model.SYMMETRY_MANIFEST
        self.action_manifest = self.model.ACTION_MANIFEST
        self.wrong_laws = self.model.WRONG_LAWS
        self._estimators = {}
        self._cache = {}

    # —— per-trajectory pieces ——
    def _accepted(self, trajectory_id: int):
        from . import v14_dataset
        return v14_dataset.accepted(self.name, trajectory_id, self.mode, self.shape)

    def setup(self, trajectory_id: int, params: dict | None = None):
        """spec=4: the accepted attempt's setup; params overrides its coefficients (do-interventions), recorded in meta."""
        if self.spec == core.V14_SPEC:
            st = self._accepted(trajectory_id).setup
            if params is None:
                return st
            unknown = set(params)-set(self.model.COEFS)
            if unknown:
                raise ValueError(f"{self.name}: unknown coefficients {sorted(unknown)}")
            return replace(st, params={**st.params, **params}, meta={**st.meta, "override": tuple(sorted(params))})
        return self.model.setup(trajectory_id, self.mode, self.shape, self.worlds, params=params)

    def actions(self, trajectory_id: int) -> np.ndarray:
        """spec=4: the accepted schedule's actions (horizon 64); otherwise the legacy random policy (stream 1)."""
        if self.spec == core.V14_SPEC:
            u = self._accepted(trajectory_id).schedule.u
            if len(u) != self.horizon:
                raise ValueError(f"spec=4 actions have {len(u)} ticks, the adapter horizon is {self.horizon}")
            return u.copy()
        return core.expand(*core.commanded(self.name, trajectory_id, self.horizon), self.horizon)

    def _truth(self, trajectory_id: int) -> dict:
        if trajectory_id not in self._cache:
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
            self._cache[trajectory_id] = self.model.truth(self.setup(trajectory_id), self.actions(trajectory_id))
        return self._cache[trajectory_id]

    def _frame(self, tick: int) -> int:
        return tick-self.model.first_tick()

    # —— the §8.1 interface ——
    def readout_target(self, hidden):
        """Disc positions in pixels, appearance order (slot order), NaN slots dropped by the caller: [F, NMAX, 2]."""
        h = np.asarray(hidden, dtype=np.float64)
        return h[..., :2*self.model.NMAX].reshape(h.shape[:-1]+(self.model.NMAX, 2))

    def velocity_target(self, hidden_prev, hidden):
        """Interval-average velocity (x_t - x_{t-1}) / 1 tick (spec §3.8, the two-frame encoding sees exactly this)."""
        return self.readout_target(hidden)-self.readout_target(hidden_prev)

    def true_state(self, trajectory_id, tick):
        tr = self._truth(trajectory_id)
        return TrueState(trajectory_id, tick, tr["states"][self._frame(tick)].copy())

    def simulate(self, state, params=None, actions=None, ticks=None, noise_key=None):
        """From a TrueState, with any coefficients (params override = wrong-parameter laws, do-interventions) and any actions
        [ticks, 2] (applied on ticks state.tick … state.tick + ticks - 1). Deterministic systems ignore noise_key."""
        if not isinstance(state, TrueState):
            raise TypeError("simulate starts from true_state(id, tick)")
        a = np.asarray(actions, dtype=np.float64)
        if ticks is None:
            ticks = len(a)
        if a.shape != (ticks, 2):
            raise ValueError("actions must be [ticks, 2]")
        setup = self.setup(state.trajectory_id, params)
        full = np.zeros((self.horizon, 2)); full[state.tick:state.tick+ticks] = a
        return self.model.advance(state.vector, full, setup, state.tick, ticks)

    def render(self, states, appearance, view="main", resolution=256):
        """Redraw states with a trajectory's appearance (reference answer = frames -> encoder -> reader). appearance: a Setup
        (its geometry and colours are used) — law systems draw links from the geometry, so the setup is required."""
        if view != "main":
            raise ValueError("only the main view exists for the implemented law systems (privileged views are ablations, spec §3.4)")
        if not isinstance(appearance, core.Setup):
            raise TypeError("pass the trajectory's Setup as appearance")
        return self.model.draw(states, appearance, resolution)

    def param_table(self):
        """Identifiable coordinates (spec §3.1) with their current admission status; only coordinates that pass I1a-vis, I1b
        and the I8 physical-quantity pair test enter the exam parameter table (decided in P7/P8)."""
        records = {r["item"]: r for r in self.certification(self.name) if r["kind"] == "param"}
        return [{"coordinate": c, "description": d, "admitted": records.get(c, {}).get("certification_level", 0) >= 4,
                 "record": records.get(c)} for c, d in self.model.COORDS.items()]

    def law_quantities(self, readout, params, setup=None):
        """Conserved quantities and law residual inputs from a readout [F, n, 2] (positions in pixels) and true coefficients:
        interval-average velocities, kinetic energy, momentum, angular momentum about the canvas centre, centre of mass.
        Models with their own law_quantities (the rotation scenes: angles, angular speeds, rolling residual; they need the
        trajectory's setup for the axle / track geometry) answer themselves."""
        if hasattr(self.model, "law_quantities"):
            if setup is None:
                raise ValueError(f"{self.name}: law_quantities needs the trajectory's setup (axle / track geometry)")
            return self.model.law_quantities(readout, params, setup)
        x = np.asarray(readout, dtype=np.float64)
        n = x.shape[1]
        m = np.array([params[f"m{i}"] for i in range(n)])
        v = np.diff(x, axis=0)
        mid = .5*(x[1:]+x[:-1])-128.
        return {"velocity": v, "kinetic": .5*np.einsum("i,fi->f", m, (v**2).sum(-1)),
                "momentum": np.einsum("i,fid->fd", m, v),
                "angular_momentum": np.einsum("i,fi->f", m, mid[..., 0]*v[..., 1]-mid[..., 1]*v[..., 0]),
                "center_of_mass": np.einsum("i,fid->fd", m, x)/m.sum()}

    def events(self, trajectory_id):
        return list(self._truth(trajectory_id)["events"])

    def event_labels(self, window):
        ev = [e for e in self.events(window.trajectory_id) if window.t0 < e[0] <= window.t0+window.T]
        kinds = sorted({e[1] for e in ev})
        return {"any": bool(ev), "kinds": kinds, "first_time": min((e[0] for e in ev), default=None),
                "count": len(ev)}

    def observability(self, window):
        """I3: M1/M2 have no hidden state degrees of freedom (positions drawn, velocities from two frames): always observable."""
        return not self.model.HIDDEN_DOF

    def applicability_mask(self, window):
        TimeIndex(self.model.encoding, self.horizon).check_window(window.t0, window.T)
        return self.model.applicability(self._truth(window.trajectory_id), window.t0, window.T)

    def attach_estimator(self, level: str, estimator) -> None:
        """estimator(context: dict) -> {coordinate: value}. level obs = the I1a-obs regressor, vis = the I1a-vis probe (P7)."""
        if level not in ("obs", "vis"):
            raise ValueError("level must be obs or vis")
        self._estimators[level] = estimator

    def theta_hat(self, context, level):
        if level not in self._estimators:
            raise NotImplementedError(f"theta_hat level={level}: no estimator attached (obs comes from the I1a-obs scan, "
                                      "vis from the P7 I1a-vis probe)")
        return self._estimators[level](context)

    def observable_state(self, trajectory_id, tick):
        tr = self._truth(trajectory_id)
        return self.model.observable_state(tr["states"][self._frame(tick)][None], self.setup(trajectory_id))[0]

    def time_index(self, trajectory_id):
        return TimeIndex(self.model.encoding, self.horizon).table()

    def certification(self, system):
        path = CERT_DIR/f"{system}_certification.json"
        return json.loads(path.read_text())["records"] if path.exists() else []

    def ensemble(self, trajectory_id, start, r):
        """Deterministic systems: every replica is the trajectory itself (streams 17/20 unused). → states from `start` on."""
        if type(r) is not int or r < 0:
            raise ValueError("replica r must be a non-negative int")
        return self._truth(trajectory_id)["states"][self._frame(start):]

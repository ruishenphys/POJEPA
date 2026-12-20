"""The window table (PR 12.2; supplementary 2, 3.6, 4.3, 4.4, 5.3), built from simulator truth by one code path and shared
by every arm, reference and shortcut.

One row per (trajectory, start s, horizon H) with s in constants.STARTS[H] and s >= the trajectory's
earliest_usable_start (rows with s below it are counted in `excluded_early`, never scored). Columns:

  trajectory_id, code (scene), group (visible group), n_bodies, start, horizon
  eligible        QA2 eligibility of the context actions (bank.eligible)
  donor           bank index of u' (-1: none found or not eligible)
  y_start         truth at s            [W, NMAX, 2] (zero-padded beyond n_bodies)
  y_prev, y_end   truth at s+H-1, s+H   (own branch)
  y_cf_prev, y_cf_end  truth at s+H-1, s+H of the u' branch (re-simulated from the true state at s; NaN-free zeros when
                  there is no donor)
  den_qa1 = ||y_end - y_start||, den_qa2 = ||y_cf_end - y_end|| (stacked norms)
  contact         system O: the anti-penetration contact is active on some tick of [s, s+H) in either branch
  collision       C1-C3, C5: an effective disc-disc collision in (s, s+H] of the own branch (dataset r10 DG0)
  crossing        double well: the own branch switches wells in [s, s+H] (physlaw.experiments.dw_crossing_flags: hysteresis at
                  +-x_well / 2 on the state x, x_well = sqrt(a1 / a3) of the trajectory, start label carried in from ticks 0..s);
                  False for every other scene. crossing_cf: the u' branch crosses (False without a donor); crossing_any:
                  own or u' branch; well_changed: the intervention changes the final well (both final labels known;
                  False without a donor). Addendum R3.9: all four recorded for DW, coverage uses either-branch crossings.
                  certify.coverage: barrier-crossing windows from >= 20 distinct trajectories (QA2: either branch).
  keep_qa1, keep_qa2  resolvability filter (supplementary 3.6): ||d_w|| / sqrt(n_bodies) >= K sigma_scene; for system O
                  also not `contact`; QA2 also eligible and with a donor. Filled by apply_filter once sigma is known.

The table is saved as an npz plus a json with its sha256 (window list and masks), so the frozen manifest can be checked.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from . import bank as bank_mod
from . import constants as C
from .scenes import CONTACT_SYSTEM, COLLISION_SCENES, generator, system_of

ARRAYS = ("trajectory_id", "code", "group", "n_bodies", "start", "horizon", "eligible", "donor", "y_start", "y_prev",
          "y_end", "y_cf_prev", "y_cf_end", "den_qa1", "den_qa2", "contact", "collision", "keep_qa1", "keep_qa2",
          "u_prime", "crossing", "crossing_cf", "crossing_any", "well_changed")


@dataclass
class WindowTable:
    trajectory_id: np.ndarray
    code: np.ndarray
    group: np.ndarray
    n_bodies: np.ndarray
    start: np.ndarray
    horizon: np.ndarray
    eligible: np.ndarray
    donor: np.ndarray
    y_start: np.ndarray
    y_prev: np.ndarray
    y_end: np.ndarray
    y_cf_prev: np.ndarray
    y_cf_end: np.ndarray
    den_qa1: np.ndarray
    den_qa2: np.ndarray
    contact: np.ndarray
    collision: np.ndarray
    keep_qa1: np.ndarray
    keep_qa2: np.ndarray
    u_prime: np.ndarray            # [W, 32, 2] donor actions on ticks s..s+H-1 (zero beyond H)
    crossing: np.ndarray           # double well: own branch crosses the barrier in [s, s+H]
    crossing_cf: np.ndarray        # double well: u' branch crosses (False without a donor)
    crossing_any: np.ndarray       # double well: own or u' branch crosses
    well_changed: np.ndarray       # double well: the intervention changes the final well (False without a donor)
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.trajectory_id)

    def select(self, mask) -> "WindowTable":
        mask = np.asarray(mask)
        return WindowTable(**{a: getattr(self, a)[mask] for a in ARRAYS}, meta=dict(self.meta))

    def rows(self, quantity: str, horizon: int, codes=None) -> np.ndarray:
        """Scored windows of a slot: QA1 keep_qa1, QA2 keep_qa2, QA1coll keep_qa1 & collision (bool mask [W])."""
        m = self.horizon == horizon
        if codes is not None:
            m &= np.isin(self.code, list(codes))
        if quantity == "QA1":
            return m & self.keep_qa1
        if quantity == "QA2":
            return m & self.keep_qa2
        if quantity == "QA1coll":
            return m & self.keep_qa1 & self.collision
        raise ValueError(quantity)

    def sha256(self) -> str:
        h = hashlib.sha256()
        for a in ARRAYS:
            v = np.asarray(getattr(self, a))
            h.update(a.encode()); h.update(v.astype(str).tobytes() if v.dtype.kind in "OU" else np.ascontiguousarray(v).tobytes())
        return h.hexdigest()

    def save(self, folder, name="windows"):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder/f"{name}.npz", **{a: (getattr(self, a).astype(str) if getattr(self, a).dtype == object
                                                       else getattr(self, a)) for a in ARRAYS})
        (folder/f"{name}.json").write_text(json.dumps({**self.meta, "rows": len(self), "sha256": self.sha256()}, indent=1,
                                                       default=str))

    @classmethod
    def load(cls, folder, name="windows"):
        folder = Path(folder)
        d = np.load(folder/f"{name}.npz", allow_pickle=False)
        meta = json.loads((folder/f"{name}.json").read_text())
        t = cls(**{a: d[a] for a in ARRAYS}, meta={k: v for k, v in meta.items() if k not in ("rows", "sha256")})
        if t.sha256() != meta["sha256"]:
            raise ValueError(f"{folder}/{name}: window table sha256 mismatch (the frozen manifest was changed)")
        return t


DW_CODE = "double_well"


def dw_well(T) -> float:
    """x_well = sqrt(a1 / a3) of a double-well trajectory (its accepted coefficients)."""
    a1, a3 = float(T.coefficients["a1"]), float(T.coefficients["a3"])
    if not (a1 > 0 and a3 > 0):
        raise ValueError(f"double well {T.trajectory_id}: a1, a3 must be positive, got {a1}, {a3}")
    return float(np.sqrt(a1/a3))


def dw_window_crossing(T, s: int, H: int, cf_states=None) -> dict:
    """dw_crossing_flags of the window (s, H): own branch = truth states s..s+H, intervention branch = cf_states (states
    s..s+H of the u' branch; None: no donor, the own branch again), history = truth x at ticks 0..s."""
    from ...physlaw.experiments import dw_crossing_flags
    x = np.asarray(T.states, np.float64)[:, 0]
    own = x[s:s+H+1]
    other = own if cf_states is None else np.asarray(cf_states, np.float64)[:, 0]
    if len(own) != H+1 or len(other) != H+1:
        raise ValueError("double-well crossing needs states at ticks s..s+H of both branches")
    return dw_crossing_flags(own, other, dw_well(T), x_history=x[:s+1])


def _pad(a, nmax):
    a = np.asarray(a, np.float64)
    out = np.zeros((nmax, 2)); out[:a.shape[0]] = a
    return out


def build(gen_name: str, trajectory_ids, banks: dict | None, horizons=tuple(C.STARTS), nmax: int | None = None,
          codes=None) -> WindowTable:
    """Window table of one generator's trajectories. banks: {group: bank.Bank} (None: no QA2 columns). codes: keep only
    these scene codes (multi-scene generators)."""
    G = generator(gen_name)
    rows = {a: [] for a in ARRAYS}
    early = {}
    trajs = [G.traj(int(t)) for t in trajectory_ids]
    if codes is not None:
        trajs = [T for T in trajs if T.code in codes]
    nmax = nmax or max((T.n_bodies for T in trajs), default=1)
    for T in trajs:
        sysname = system_of(T.code)
        for H in horizons:
            for s in C.STARTS[H]:
                if s < T.earliest_usable_start:
                    early[T.code] = early.get(T.code, 0)+1
                    continue
                elig = bank_mod.eligible(T.u, s)
                b = None if banks is None else (banks.get(T.group) or banks.get(gen_name))
                donor = bank_mod.assign(b, gen_name, T.trajectory_id, T.u, s, H) if (elig and b is not None) else -1
                contact = any(s <= t < s+H for t in T.contact_ticks)
                y_cf_prev = y_cf_end = np.zeros((T.n_bodies, 2))
                up = np.zeros((32, 2))
                st = None
                if donor >= 0:
                    up[:H] = b.u[donor, s:s+H]
                    rec = {}
                    st = G.advance(T.trajectory_id, s, up[:H], record=rec)
                    p = G.positions(T.trajectory_id, st[-2:])
                    y_cf_prev, y_cf_end = p[0], p[1]
                    contact |= any(s <= t < s+H for t in rec.get("contact_ticks", []))
                coll = T.code in COLLISION_SCENES and any(s <= t < s+H for t in T.collision_ticks)
                cross = cross_cf = cross_any = changed = False
                if T.code == DW_CODE:
                    flags = dw_window_crossing(T, s, H, None if st is None else np.asarray(st, np.float64))
                    cross, cross_any = flags["own_crosses"], flags["any_crosses"]
                    if st is not None:
                        cross_cf, changed = flags["intervention_crosses"], flags["final_well_changed"]
                ys, yp, ye = T.pos[s], T.pos[s+H-1], T.pos[s+H]
                for a, v in (("trajectory_id", T.trajectory_id), ("code", T.code), ("group", T.group),
                             ("n_bodies", T.n_bodies), ("start", s), ("horizon", H), ("eligible", elig), ("donor", donor),
                             ("y_start", _pad(ys, nmax)), ("y_prev", _pad(yp, nmax)), ("y_end", _pad(ye, nmax)),
                             ("y_cf_prev", _pad(y_cf_prev, nmax)), ("y_cf_end", _pad(y_cf_end, nmax)),
                             ("den_qa1", float(np.linalg.norm(ye-ys))),
                             ("den_qa2", float(np.linalg.norm(y_cf_end-ye)) if donor >= 0 else 0.),
                             ("contact", bool(contact and sysname == CONTACT_SYSTEM)), ("collision", bool(coll)),
                             ("keep_qa1", False), ("keep_qa2", False), ("u_prime", up),
                             ("crossing", bool(cross)), ("crossing_cf", bool(cross_cf)),
                             ("crossing_any", bool(cross_any)), ("well_changed", bool(changed))):
                    rows[a].append(v)
    arr = {}
    for a in ARRAYS:
        if a in ("code", "group"):
            arr[a] = np.asarray(rows[a], dtype="U32") if rows[a] else np.zeros(0, "U32")
        elif a in ("y_start", "y_prev", "y_end", "y_cf_prev", "y_cf_end"):
            arr[a] = np.stack(rows[a]) if rows[a] else np.zeros((0, nmax, 2))
        elif a == "u_prime":
            arr[a] = np.stack(rows[a]) if rows[a] else np.zeros((0, 32, 2))
        elif a in ("eligible", "contact", "collision", "keep_qa1", "keep_qa2", "crossing", "crossing_cf", "crossing_any",
                   "well_changed"):
            arr[a] = np.asarray(rows[a], bool)
        elif a in ("den_qa1", "den_qa2"):
            arr[a] = np.asarray(rows[a], np.float64)
        else:
            arr[a] = np.asarray(rows[a], np.int64)
    meta = {"generator": gen_name, "trajectories": [int(T.trajectory_id) for T in trajs], "excluded_early": early,
            "trajectory_code": {str(T.trajectory_id): T.code for T in trajs},
            "trajectory_group": {str(T.trajectory_id): T.group for T in trajs},
            "bank_sha256": {g: b.sha256 for g, b in (banks or {}).items()}, "nmax": int(nmax),
            "codes": sorted({T.code for T in trajs})}
    return WindowTable(**arr, meta=meta)


def concat(tables) -> WindowTable:
    tables = [t for t in tables if len(t) or t.meta.get("trajectories")]
    if not tables:
        raise ValueError("no windows")
    nmax = max(t.y_start.shape[1] for t in tables)

    def pad(a):
        if a.ndim == 3 and a.shape[2] == 2 and a.shape[1] < nmax and a.shape[1] != 32:
            out = np.zeros((a.shape[0], nmax, 2)); out[:, :a.shape[1]] = a; return out
        return a
    arr = {}
    for a in ARRAYS:
        vals = [getattr(t, a) for t in tables]
        if a in ("y_start", "y_prev", "y_end", "y_cf_prev", "y_cf_end"):
            vals = [pad(v) for v in vals]
        arr[a] = np.concatenate(vals)
    meta = {"parts": [t.meta for t in tables], "nmax": int(nmax)}
    for key in ("trajectory_code", "trajectory_group"):
        meta[key] = {f"{p.get('generator')}:{k}": v for p in meta["parts"] for k, v in p.get(key, {}).items()}
    return WindowTable(**arr, meta=meta)


def apply_filter(t: WindowTable, sigma_by_code: dict, k_sigma: float = C.K_SIGMA, smoke: bool = False) -> WindowTable:
    """Resolvability filter (supplementary 3.6; PR 14): keep iff ||d_w|| / sqrt(N_w) >= K sigma of the window's scene.
    System O also drops contact windows (before the filter, counted separately). QA2 also needs eligibility and a donor.
    meta.filter records the provenance (K sigma, smoke run); a formal reader checks it (pipeline.check_filter)."""
    sig = np.array([float(sigma_by_code[c]) for c in t.code])
    if not (np.isfinite(sig).all() and (sig > 0).all()):
        raise ValueError("sigma must be finite and positive for every scene")
    line = k_sigma*sig*np.sqrt(t.n_bodies)
    t.keep_qa1 = (t.den_qa1 >= line) & ~t.contact
    t.keep_qa2 = (t.den_qa2 >= line) & ~t.contact & t.eligible & (t.donor >= 0)
    t.meta["sigma_by_code"] = {k: float(v) for k, v in sigma_by_code.items()}
    t.meta["k_sigma"] = float(k_sigma)
    t.meta["filter"] = {"k_sigma": float(k_sigma), "smoke": bool(smoke)}
    return t


def counts(t: WindowTable) -> dict:
    """Per (code, horizon): legal windows, contact-excluded, QA1 kept, QA2 eligible / with donor / kept, collision windows."""
    out = {}
    for c in sorted(set(t.code.tolist())):
        for H in sorted(set(t.horizon.tolist())):
            m = (t.code == c) & (t.horizon == H)
            out[f"{c}/H{H}"] = {"legal": int(m.sum()), "contact": int((m & t.contact).sum()),
                                "qa1_kept": int((m & t.keep_qa1).sum()), "qa2_eligible": int((m & t.eligible).sum()),
                                "qa2_donor": int((m & (t.donor >= 0)).sum()), "qa2_kept": int((m & t.keep_qa2).sum()),
                                "collision": int((m & t.collision).sum()),
                                "collision_kept": int((m & t.collision & t.keep_qa1).sum())}
    return out

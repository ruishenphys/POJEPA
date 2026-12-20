"""From the frozen window table (simulator truth, E2) and answer sheets (E3) to the judge's inputs.

Per-window error and denominator (supplementary prereg 3.2, PR 12.2): the read state is the stacked vector of all body
positions in pixels; QA1 / QA1coll e_w = ||yhat_w - y_w||_2 with denominator d_w = ||y_w - y_{s,w}||_2 (the table's
den_qa1); QA2 e_w = ||(yhat_w(u') - yhat_w(u)) - (y_w(u') - y_w(u))||_2 with d_w = ||y_w(u') - y_w(u)||_2 (den_qa2).
D = sum e / sum d over the slot's windows (ratio of sums); per test trajectory (cluster) the sums are the judge's E_i and M_i.

Slot membership (frozen by the window table; never by an answer):
- QA1 at H:     horizon == H, keep_qa1, earliest_ok;
- QA2 at H:     horizon == H, eligible, keep_qa2, earliest_ok;
- QA1coll at H: the QA1 windows with an effective disc-disc collision in the own branch (column `collision`);
- system O: windows with an active contact constraint in either branch (column `contact`) are removed from every
  headline cell (supplementary 4.4);
- pooled cells use the unit's registered training scenes only (C4 is reported per scene, outside the C cells).
keep_* are the table's resolvability (and any other registered) filters; the conditions above are AND-ed again here, so
a table that already folds them in is unaffected.

Clusters: every registered test trajectory of the pooled scenes is a cluster, also when it has no window in a slot
(M_i = 0, PR 12.5), in the order (scene position in the unit, trajectory id); cluster ids are scene_index * 10**6 + id
because trajectory ids are per scene. Stratum label = the table's `stratum` column if present, else the scene code.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import registry
from .judge import Answer, SlotTruth, slots_of

ID_BASE = 10**6
QUANT_DEN = {"QA1": "den_qa1", "QA1coll": "den_qa1", "QA2": "den_qa2"}
_E2_COLUMNS = ("trajectory_id", "code", "group", "n_bodies", "start", "horizon", "eligible", "donor", "y_start",
               "y_end", "y_cf_end", "den_qa1", "den_qa2", "contact", "collision", "keep_qa1", "keep_qa2", "u_prime",
               "stratum", "earliest_ok")


def columns(table):
    """Plain column dict from an E2 WindowTable (or a dict with the same column names). E2 names: code = scene code,
    eligible = QA2 context eligibility, donor = bank index of u' (-1 none), y_cf_end = truth of the u' branch at s + H;
    rows below the earliest usable start are already absent from an E2 table (earliest_ok defaults to True)."""
    if isinstance(table, dict):
        cols = dict(table)
    else:
        cols = {k: getattr(table, k) for k in _E2_COLUMNS if hasattr(table, k)}
    cols = {k: np.asarray(v) for k, v in cols.items()}
    if "code" not in cols:
        raise ValueError("window table needs a 'code' (scene) column")
    alias = {} if isinstance(table, dict) else (getattr(table, "meta", None) or {}).get("scene_alias") or {}
    if alias:                               # a Stage 1 scene read from an E2 system unit (pendulum = O2)
        cols["code"] = np.asarray([alias.get(str(c), str(c)) for c in cols["code"]])
    W = cols["code"].shape[0]
    cols.setdefault("earliest_ok", np.ones(W, bool))
    cols.setdefault("donor", np.zeros(W, np.int64))
    return cols


class TableNotAdmissible(ValueError):
    """A window table that a formal (or, for a wrong identity, any) E3 consumer must not read."""


def table_identity_problems(meta, unit, split, formal):
    """Why a window table's metadata does not name `unit` and `split` ([] if it does). Formal mode needs both fields
    (E2 stage_windows writes them); development mode refuses only fields that are present and wrong."""
    out = []
    for key, want in (("system", unit), ("split", split)):
        v = (meta or {}).get(key)
        if v is None:
            if formal:
                out.append(f"window table has no {key!r} in its metadata (formal mode needs it)")
        elif str(v) != str(want):
            out.append(f"window table {key} {v!r} is not the requested {want!r}")
    return out


def load_e2_table(e2, unit, split, dev=False):
    """(E2 WindowTable, folder) of a judgement unit, read through E2's checked loader pipeline.load_table (Codex E3-fix1
    F1): the content sha256 (WindowTable.load), the budget stamp (check_stamp: smoke, fake encoder, budget, prior
    draws) and the filter provenance (check_filter); then the table's own system and split must be the requested ones.
    Formal by default; dev=True passes E2's development budget, so smoke / fake-encoder products are read (every result
    built on them is exploratory). The pendulum is read from E2 unit O (scene O2 rows, codes relabelled through
    meta.scene_alias in columns()). A unit E2 has no source for is readable in development mode only. Raises
    TableNotAdmissible."""
    from .e2 import pipeline as P
    from .e2.slots import development_budget
    from .e2.windows import WindowTable
    from .e2_boundary import E2_SOURCE, e2_source
    if unit in P.DIRNAME or unit in E2_SOURCE:
        src, code = e2_source(unit)         # pendulum: E2 unit O, scene O2 (Codex E3-fix2 R2)
        folder = P.unit_dir(e2, src)/split
        try:
            t = P.load_table(e2, src, split, development_budget() if dev else None)
        except P.DevelopmentProduct as e:
            raise TableNotAdmissible(str(e)) from e
        if code is not None:
            why = table_identity_problems(t.meta, src, split, formal=not dev)
            if why:
                raise TableNotAdmissible(f"{folder}: " + "; ".join(why))
            t = t.select(np.asarray([str(c) == code for c in t.code]))
            if not len(t):
                raise TableNotAdmissible(f"{folder}: no window of scene {code} ({unit})")
            t.meta.update(system=unit, e2_unit=src, scene_alias={code: unit})
    else:
        folder = Path(e2)/registry.SYSTEM_DIRNAME[unit]/split
        if not dev:
            raise TableNotAdmissible(f"{unit}: E2 has no checked loader for this unit (pipeline.DIRNAME); formal mode "
                                     "does not read an unchecked window table")
        t = WindowTable.load(folder)
    why = table_identity_problems(t.meta, unit, split, formal=not dev)
    if why:
        raise TableNotAdmissible(f"{folder}: " + "; ".join(why))
    return t, folder


def _c(cols, name):
    return np.asarray(cols[name])


def slot_mask(cols, slot):
    """Rows of the window table that belong to the slot (see module docstring)."""
    cols = columns(cols)
    u = registry.unit(slot.scene)
    scene = np.asarray([str(x) for x in _c(cols, "code")])
    m = (_c(cols, "horizon") == slot.horizon) & _c(cols, "earliest_ok").astype(bool) & np.isin(scene, u.scenes)
    if slot.quantity in ("QA1", "QA1coll"):
        m &= _c(cols, "keep_qa1").astype(bool)
        if slot.quantity == "QA1coll":
            m &= _c(cols, "collision").astype(bool)
    elif slot.quantity == "QA2":
        m &= _c(cols, "eligible").astype(bool) & _c(cols, "keep_qa2").astype(bool)
    else:
        raise ValueError(slot.quantity)
    if u.name == "O" and "contact" in cols:
        m &= ~_c(cols, "contact").astype(bool)
    return m


def clusters(cols, unit_name, scenes=None):
    """(cluster ids [n], stratum labels [n], row -> cluster index [W] (-1 outside)) for the unit's pooled scenes
    (or the given scenes, for per-scene descriptive cells)."""
    cols = columns(cols)
    u = registry.unit(unit_name)
    scenes = tuple(scenes or u.scenes)
    pos = {s: i for i, s in enumerate(u.scenes + u.descriptive_scenes)}
    sc = np.asarray([str(x) for x in _c(cols, "code")])
    tid = _c(cols, "trajectory_id").astype(np.int64)
    strat = np.asarray([str(x) for x in _c(cols, "stratum")]) if "stratum" in cols else sc
    keys = {}
    for s, t, lab in zip(sc, tid, strat):
        if s in scenes:
            k = pos[s]*ID_BASE + int(t)
            if keys.setdefault(k, lab) != lab:
                raise ValueError(f"trajectory {s}/{t} has two stratum labels")
    ids = np.asarray(sorted(keys), np.int64)
    labels = np.asarray([keys[k] for k in ids])
    index = {k: i for i, k in enumerate(ids.tolist())}
    rowc = np.asarray([index.get(pos.get(s, -1)*ID_BASE + int(t), -1) if s in scenes else -1
                       for s, t in zip(sc, tid)], np.int64)
    return ids, labels, rowc


def _sums(values, rowc, mask, n):
    v = np.where(mask, values, 0.)
    return np.bincount(rowc[mask], weights=v[mask], minlength=n).astype(np.float64)


def truths(cols, unit_name):
    """{Slot: SlotTruth} for the unit's headline slots."""
    cols = columns(cols)
    ids, labels, rowc = clusters(cols, unit_name)
    n = ids.shape[0]
    out = {}
    for s in slots_of([unit_name]):
        m = slot_mask(cols, s) & (rowc >= 0)
        M = _sums(_c(cols, QUANT_DEN[s.quantity]).astype(np.float64), rowc, m, n)
        out[s] = SlotTruth(ids, M, labels if registry.unit(unit_name).kind == "system" else None)
    return out


def _stack_norm(d, nb):
    """||stacked vector||_2 per row over the first n_bodies bodies. d [W, N, 2]."""
    W, N, _ = d.shape
    keep = np.arange(N)[None, :] < nb[:, None]
    sq = np.where(keep[:, :, None], d*d, 0.)
    bad = np.where(keep[:, :, None], ~np.isfinite(d), False).any((1, 2))
    out = np.sqrt(np.nansum(sq, (1, 2)))
    out[bad] = np.nan
    return out


def window_errors(cols, sheet, quantity, reader="R1"):
    """Per-row errors [W] of one answer sheet aligned to the table rows (NaN where the sheet has no finite answer)."""
    cols = columns(cols)
    sc = [str(x) for x in _c(cols, "code")]
    tid, st, hz = _c(cols, "trajectory_id"), _c(cols, "start"), _c(cols, "horizon")
    idx = sheet.key_index()
    pos = np.asarray([idx.get((a, int(b), int(c), int(d)), -1) for a, b, c, d in zip(sc, tid, st, hz)])
    nb = _c(cols, "n_bodies").astype(np.int64)
    own = sheet.y_r1 if reader == "R1" else sheet.y_r2
    cf = sheet.ycf_r1 if reader == "R1" else sheet.ycf_r2
    N = max(own.shape[1], _c(cols, "y_end").shape[1])

    def take(a):
        out = np.full((pos.shape[0], N, 2), np.nan)
        ok = pos >= 0
        out[ok, :a.shape[1]] = a[pos[ok]]
        return out

    def pad(a):
        a = np.asarray(a, np.float64)
        return np.concatenate([a, np.full((a.shape[0], N - a.shape[1], 2), np.nan)], 1)
    y = pad(_c(cols, "y_end"))
    if quantity in ("QA1", "QA1coll"):
        return _stack_norm(take(own) - y, nb)
    ycf = pad(_c(cols, "y_cf_end"))
    return _stack_norm((take(cf) - take(own)) - (ycf - y), nb)


def answers(cols, sheets, unit_name):
    """{Slot: Answer} for one arm: sheets {seed: AnswerSheet} (one per training seed, same unit)."""
    cols = columns(cols)
    ids, _, rowc = clusters(cols, unit_name)
    n = ids.shape[0]
    seeds = sorted(sheets)
    out = {}
    for s in slots_of([unit_name]):
        m = slot_mask(cols, s) & (rowc >= 0)
        e1, e2, complete, has_r2 = [], [], True, True
        for sd in seeds:
            a = window_errors(cols, sheets[sd], s.quantity, "R1")
            b = window_errors(cols, sheets[sd], s.quantity, "R2")
            if not np.isfinite(a[m]).all():
                complete = False
            if not np.isfinite(b[m]).all():
                has_r2 = False
            e1.append(_sums(np.nan_to_num(a, nan=0.), rowc, m, n))
            e2.append(_sums(np.nan_to_num(b, nan=0.), rowc, m, n))
        out[s] = Answer(tuple(seeds), ids, np.array(e1), np.array(e2) if has_r2 else None, complete=complete)
    return out


def descriptive_grid(cols, sheets, unit_name, horizons=(1, 2, 4, 8, 16, 32), quantities=("QA1", "QA2")):
    """Descriptive D (seed mean and per seed) for every (quantity, H) of the registered grid, pooled and per scene
    (including descriptive-only scenes such as C4). No test, no family (supplementary 4.6)."""
    cols = columns(cols)
    from .judge import Slot
    u = registry.unit(unit_name)
    sc = np.asarray([str(x) for x in _c(cols, "code")])
    out = []
    for q in quantities + (("QA1coll",) if "QA1coll" in u.quantities else ()):
        for h in horizons:
            slot = Slot(unit_name, q, h)
            base = _c(cols, "horizon") == h
            if not base.any():
                continue
            # the slot mask restricted to registered scenes; per-scene rows use the same rule on every scene
            m_all = _mask_any_scene(cols, slot)
            den = _c(cols, QUANT_DEN[q]).astype(np.float64)
            for scope in ("pooled",) + tuple(dict.fromkeys(x for x in u.scenes + u.descriptive_scenes
                                                           if (sc == x).any())):
                m = m_all & (np.isin(sc, u.scenes) if scope == "pooled" else (sc == scope))
                dsum = den[m].sum()
                per_seed = {}
                for sd, sh in sorted(sheets.items()):
                    e = window_errors(cols, sh, q, "R1")[m]
                    per_seed[str(sd)] = float(e.sum()/dsum) if dsum > 0 and np.isfinite(e).all() else None
                vals = [v for v in per_seed.values() if v is not None]
                out.append({"unit": unit_name, "quantity": q, "H": h, "scope": scope, "windows": int(m.sum()),
                            "D_seed_mean": float(np.mean(vals)) if len(vals) == len(per_seed) and vals else None,
                            "D_by_seed": per_seed})
    return out


def _mask_any_scene(cols, slot):
    """slot_mask without the pooled-scene restriction (for per-scene descriptive cells)."""
    q, h = slot.quantity, slot.horizon
    m = (_c(cols, "horizon") == h) & _c(cols, "earliest_ok").astype(bool)
    if q in ("QA1", "QA1coll"):
        m &= _c(cols, "keep_qa1").astype(bool)
        if q == "QA1coll":
            m &= _c(cols, "collision").astype(bool)
    else:
        m &= _c(cols, "eligible").astype(bool) & _c(cols, "keep_qa2").astype(bool)
    if slot.scene == "O" and "contact" in cols:
        m &= ~_c(cols, "contact").astype(bool)
    return m

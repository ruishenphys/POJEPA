"""Assembly of certify.SlotInput per headline slot of a system, the R2 qualification (supplementary 3.3) and the coverage
counts of the test set (supplementary 5.3, 4.3).

Errors per window (supplementary 3.2): QA1 / QA1coll e_w = ||read(s+H) - y_end||; QA2 e_w = ||(read_cf - read_own) -
(y_cf_end - y_end)||, stacked over bodies (padding rows are zero in both and add nothing). D = sum e / sum d.

Clusters: every certification trajectory of the slot's pooled scenes (also with no window in the slot: M_i = 0), in the
order (scene position in the system, trajectory id); SlotInput.trajectory_ids = scene index * 10**6 + id, strata = scene
code (E3 scoring.py uses the same convention).

V1b minimum signal: oracle D <= 0.10 for R1 and the selected R2, pooled and within every visible group and scene with
>= 20 windows in the slot. V1c robustness: perturbed oracle D (each kind) <= 0.10 for R1 and R2, pooled and in the same
subgroups. second_reader_ok: every visible group of the slot has a qualified R2 (else E2 = None, "single reader").
N1 (QA2): an action-blind predictor has D = 1 exactly (E = M, window_equal_denominator).
"""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from .. import certify
from .. import stats
from ..judge import Slot
from . import constants as C
from . import pipeline as P
from .scenes import COLLISION_SCENES, SYSTEM_SCENES

ID_BASE = 10**6
NULLS = {"QA1": ("N0", "N3", "N4", "N5"), "QA2": ("N1", "N4", "N5"), "QA1coll": ("N0", "N3", "N4", "N5")}


ALIASES = {"kinematics": "K", "newton": "N", "collisions": "C", "rotation": "R", "vibration": "O", "oscillations": "O"}


def unit_name(system):
    """Unit key from a key or a job-table name ('kinematics' -> 'K')."""
    return ALIASES.get(system, system)


def window_errors(t, rows, reads, pred, reader, quantity, group_reader=None):
    """Per-window errors [len(rows)] of one predictor read by one reader (group_reader {group: reader name} overrides
    `reader` per window's group, for the selected R2)."""
    idx = {int(r): j for j, r in enumerate(reads["rows"])}
    out = np.zeros(len(rows))
    for k, i in enumerate(rows):
        j = idx[int(i)]
        rn = reader if group_reader is None else group_reader[str(t.group[i])]
        own = reads[f"{pred}/{rn}/own"][j]
        if quantity == "QA2":
            cf = reads[f"{pred}/{rn}/cf"][j]
            out[k] = np.linalg.norm((cf-own)-(t.y_cf_end[i]-t.y_end[i]))
        else:
            out[k] = np.linalg.norm(own-t.y_end[i])
    if not np.isfinite(out).all():
        raise ValueError(f"{pred}/{reader}: missing readings for {int((~np.isfinite(out)).sum())} windows")
    return out


def development_budget():
    """A budget that switches the formal read-side checks off (development / smoke products only)."""
    return C.Budget(smoke=True)


def scored_rows(t, quantity, H, codes, reads, mask=None):
    """Scored windows of a slot; the reads must cover every one of them exactly once (review E2-1 item 8)."""
    rows = np.flatnonzero(t.rows(quantity, H, codes) & (True if mask is None else mask))
    have = np.asarray(reads["rows"])
    if len(np.unique(have)) != len(have):
        raise ValueError(f"{quantity}/H{H}: the reads contain duplicate window rows")
    missing = rows[~np.isin(rows, have)]
    if len(missing):
        raise ValueError(f"{quantity}/H{H}: {len(missing)} scored windows have no reading (rows {missing[:5].tolist()}); "
                         f"the reads must cover the frozen window table")
    return rows


def denominators(t, rows, quantity):
    return (t.den_qa2 if quantity == "QA2" else t.den_qa1)[rows]


def clusters(t, codes, system):
    """Ordered certification trajectories of the pooled scenes: list of (code, tid) and cluster ids."""
    order = SYSTEM_SCENES[system]
    tc = t.meta["trajectory_code"]
    pairs = sorted({(c, int(k.split(":")[1])) for k, c in tc.items() if c in codes},
                   key=lambda x: (order.index(x[0]), x[1]))
    cid = np.asarray([order.index(c)*ID_BASE+tid for c, tid in pairs], np.int64)
    return pairs, cid


def _cluster_index(t, rows, pairs):
    pos = {p: j for j, p in enumerate(pairs)}
    return np.asarray([pos[(str(t.code[i]), int(t.trajectory_id[i]))] for i in rows], np.int64)


def qualify(e2, system, budget, log=print):
    """R2 selection per visible group on the qualification split (supplementary 3.3): first candidate whose oracle pass
    probability at r = 0.15, level 0.05 / k_S, is >= 0.95 in every headline slot (normal approximation of the
    studentised test inside each of budget.qual_draws resampled sets [自定, s4 5.2 normal-approximation rule]); the set
    size is the group's registered test allocation."""
    t = P.load_table(e2, system, "qualification", budget)
    reads = P.load_reads(e2, system, "qualification", budget, t)
    test = P.load_table(e2, system, "test", budget)
    tg = test.meta["trajectory_group"]
    specs = P.slot_specs(system)
    level = stats.ALPHA/len(specs)
    out = {}
    for g in P.all_groups(e2, system, budget):
        _, cands = P.load_group_readers(e2, system, g, budget)
        group_tids = np.asarray(sorted({int(k.split(":")[1]) for k, v in t.meta["trajectory_group"].items() if v == g}),
                                np.int64)
        alloc = sum(1 for v in tg.values() if v == g)
        rec = {"allocation": alloc, "level": level, "candidates": {}}
        chosen = None
        for name in [n for n in C.R2_ORDER if n in cands]:
            ok, per = True, {}
            for q, H in specs:
                rows = scored_rows(t, q, H, P.pooled_codes(system), reads, t.group == g)
                if not len(rows):
                    per[f"{q}/H{H}"] = None              # no qualification evidence: not qualified (review E2-1)
                    ok = False
                    continue
                e = window_errors(t, rows, reads, "oracle", f"R2_{name}", q)
                d = denominators(t, rows, q)
                tids = t.trajectory_id[rows]
                u = np.union1d(group_tids, tids)       # zero-window trajectories stay clusters (E = M = 0)
                E = np.array([e[tids == x].sum() for x in u]); M = np.array([d[tids == x].sum() for x in u])
                rng = np.random.default_rng(np.random.SeedSequence([C.ROBUST_SEED, 7, H, len(q)]))
                n = max(alloc, 2); passes = 0
                for _ in range(budget.qual_draws):
                    k = rng.integers(len(u), size=n)
                    Ek, Mk = E[k], M[k]
                    D = Ek.sum()/max(Mk.sum(), 1e-12)
                    se = np.sqrt(n/(n-1)*((Ek-D*Mk)**2).sum())/max(Mk.sum(), 1e-12)
                    passes += stats.normal_pvalues(D, se, C.QUAL_TIER, C.QUAL_TIER)[0] <= level
                prob = passes/budget.qual_draws
                per[f"{q}/H{H}"] = {"pass_probability": prob, "D": float(E.sum()/max(M.sum(), 1e-12)),
                                    "windows": int(len(rows))}
                ok &= prob >= C.QUAL_ORACLE_MIN
            rec["candidates"][name] = {"qualified": bool(ok), "slots": per}
            if ok and chosen is None:
                chosen = name
                break
        rec["selected"] = chosen
        P._json(P.unit_dir(e2, system)/"readers"/P.gname(g)/"r2_selected.json", {**rec, **P._stamp(budget)})
        out[g] = chosen
        log(f"R2 {g}: {chosen or 'none (single reader)'}")
    return out


def selected_r2(e2, system, budget=None):
    out = {}
    for g in P.all_groups(e2, system, budget):
        p = P.unit_dir(e2, system)/"readers"/P.gname(g)/"r2_selected.json"
        out[g] = P.check_file(p, budget)["selected"] if p.exists() else None
    return out


def _subgroups(t, rows):
    keys = {}
    for k, i in enumerate(rows):
        for key in (f"group:{t.group[i]}", f"scene:{t.code[i]}"):
            keys.setdefault(key, []).append(k)
    return {k: np.asarray(v) for k, v in keys.items() if len(v) >= C.SUBGROUP_MIN_WINDOWS}


def build_slots(e2, system, budget, log=print):
    """SlotInputs of every headline slot on the certification split, saved under slots/."""
    ud = P.unit_dir(e2, system)
    routing = P.router_record(e2, system, budget)
    if P.is_formal(budget) and not routing.get("certified"):
        raise P.RoutingNotCertified(f"{system}: router not certified ({routing}); the formal slots are blocked")
    t = P.load_table(e2, system, "certification", budget)
    reads = P.load_reads(e2, system, "certification", budget, t)
    r2 = selected_r2(e2, system, budget)
    codes = P.pooled_codes(system)
    pairs, cid = clusters(t, codes, system)
    strata = np.asarray([c for c, _ in pairs])
    n = len(pairs)
    summary = {}
    for q, H in P.slot_specs(system):
        key = Slot(system, q, H).key
        rows = scored_rows(t, q, H, codes, reads)
        ci = _cluster_index(t, rows, pairs)
        d = denominators(t, rows, q)
        M = stats.cluster_sums(d, ci, n)
        groups = sorted(set(t.group[rows].tolist()))
        two = bool(groups) and all(r2.get(g) for g in groups)
        gr = {g: f"R2_{r2[g]}" for g in groups} if two else None
        arrays = {"M": M, "trajectory_ids": cid, "strata": strata, "rows": rows, "cluster": ci, "den": d}

        def E(pred):
            e1 = window_errors(t, rows, reads, pred, "R1", q)
            e2_ = window_errors(t, rows, reads, pred, None, q, gr) if two else None
            return e1, e2_
        preds = ["oracle", "SAR"]+[x for x in NULLS[q] if x != "N1"]
        for p in preds:
            e1, e2_ = E(p)
            arrays[f"{p}/err"] = e1
            arrays[f"{p}/E1"] = stats.cluster_sums(e1, ci, n)
            if e2_ is not None:
                arrays[f"{p}/err2"] = e2_
                arrays[f"{p}/E2"] = stats.cluster_sums(e2_, ci, n)
        checks = {}
        readers_used = ["R1"]+(["R2"] if two else [])
        for rn in readers_used:
            ekey = "oracle/err" if rn == "R1" else "oracle/err2"
            e = arrays[ekey]
            checks[f"min_signal/{rn}"] = _pooled_and_sub(t, rows, e, d)
            for kind in C.ROBUST_SEED_KIND:
                if rn == "R1":
                    pe = reads[f"robust/R1/{kind}/{'QA2' if q == 'QA2' else 'QA1'}"]
                else:
                    pe = np.full(len(reads["rows"]), np.nan)
                    for g in groups:
                        src = reads[f"robust/{gr[g]}/{kind}/{'QA2' if q == 'QA2' else 'QA1'}"]
                        m = np.asarray([str(t.group[r]) == g for r in reads["rows"]])
                        pe[m] = src[m]
                idx = {int(r): j for j, r in enumerate(reads["rows"])}
                ev = np.asarray([pe[idx[int(i)]] for i in rows])
                checks[f"robust/{rn}/{kind}"] = robust_check(t, rows, ev, d)
        inv = sar_reference_status(reads, rows, P.is_formal(budget))      # review E2-fix1 F3: kept, flagged
        arrays["SAR/reference_invalid"] = inv
        min_ok = all(c["ok"] for k, c in checks.items() if k.startswith("min_signal"))
        rob_ok = all(c["ok"] for k, c in checks.items() if k.startswith("robust"))
        (ud/"slots").mkdir(parents=True, exist_ok=True)
        np.savez(ud/"slots"/f"{key.replace('/', '_')}.npz", **arrays)
        summary[key] = {"quantity": q, "horizon": H, "windows": int(len(rows)), "clusters": n,
                        "trajectories_with_windows": int((M > 0).sum()), "second_reader_ok": two,
                        "r2": {g: r2.get(g) for g in groups}, "min_signal_ok": min_ok, "robustness_ok": rob_ok,
                        "sar_reference_invalid_windows": int(inv.sum()), "sar_reference_ok": bool(not inv.any()),
                        "checks": checks, "D": {p: float(arrays[f"{p}/E1"].sum()/max(M.sum(), 1e-12)) for p in preds}}
        log(f"slot {key}: {len(rows)} windows, D {summary[key]['D']}, min_signal {min_ok}, robust {rob_ok}, R2 {two}, "
            f"SAR reference invalid {int(inv.sum())}")
    P._json(ud/"slots"/"summary.json", {"slots": summary, "table_sha256": t.sha256(),
                                        "routing_certified": bool(routing.get("certified")), **P._stamp(budget)})
    return summary


def sar_reference_status(reads, rows, formal) -> np.ndarray:
    """Per scored window: True if its SAR reference is invalid (tempering incomplete, fallback, not run; reads key
    ref_invalid/SAR from the refs json). The windows stay in the slot; a slot with any is not a valid formal slot
    (load_slot_inputs raises ReferenceInvalid). Reads without the status: formal raises, development counts invalid."""
    key = "ref_invalid/SAR"
    if key not in reads:
        if formal:
            raise P.DevelopmentProduct("reads carry no per-window SAR reference status (written before E2-fix2); "
                                       "rerun the reads stage")
        return np.ones(len(rows), bool)
    idx = {int(r): j for j, r in enumerate(reads["rows"])}
    return np.asarray([bool(reads[key][idx[int(i)]]) for i in rows], bool)


def _pooled_and_sub(t, rows, e, d):
    D = float(e.sum()/max(d.sum(), 1e-12)) if len(e) else float("nan")
    sub = {k: float(e[v].sum()/max(d[v].sum(), 1e-12)) for k, v in _subgroups(t, rows).items()}
    ok = len(e) > 0 and float(np.sum(d)) > 0 and D <= C.MIN_SIGNAL_MAX and all(x <= C.MIN_SIGNAL_MAX for x in sub.values())
    return {"D": D, "subgroups": sub, "ok": bool(ok)}          # no evidence is a failure (review E2-1 item 8)


def robust_check(t, rows, ev, d):
    """V1c check of one reader and kind; every scored window needs a finite perturbed error."""
    ok = np.isfinite(ev)
    c = _pooled_and_sub(t, rows[ok], ev[ok], d[ok])
    c["windows_without_sar"] = int((~ok).sum())
    c["ok"] = bool(c["ok"] and ok.all())
    return c


def load_slot_inputs(e2_dir, system, allow_development=False) -> dict:
    """{judge.Slot: certify.SlotInput} of the system (E3 certify_exam.py). Formal by default: smoke / fake-encoder /
    unstamped products, an uncertified router, a stale window table and the pending E1 interface (no strata, no QA1coll
    nulls in certify) raise; allow_development=True loads development products."""
    system = unit_name(system)
    ud = P.unit_dir(e2_dir, system)
    budget = development_budget() if allow_development else None
    summ = P.check_stamp(json.loads((ud/"slots"/"summary.json").read_text()), budget, f"{system} slots/summary.json")
    if not allow_development:
        if not summ.get("routing_certified"):
            raise P.RoutingNotCertified(f"{system}: router not certified; the formal slots are blocked")
        P.check_same_table(summ, P.load_table(e2_dir, system, "certification"), f"{system} slots")
        bad = {k: s.get("sar_reference_invalid_windows") for k, s in summ["slots"].items()
               if s.get("sar_reference_ok") is not True}
        if bad:                                 # review E2-fix1 F3: an invalid SAR reference is not SAR evidence
            raise P.ReferenceInvalid(f"{system}: slots with invalid SAR reference windows (or no status) {bad}; the "
                                     f"formal slot inputs are refused")
        if "strata" not in {f.name for f in fields(certify.SlotInput)} or                 any(s["quantity"] not in certify.NULLS_BY_QUANTITY for s in summ["slots"].values()):
            raise P.DevelopmentProduct(f"{system}: certify.SlotInput has no strata or certify has no nulls for a quantity "
                                       f"(E1 interface pending, review E2-1 item 8); formal slot inputs cannot be "
                                       f"assembled yet (allow_development=True for development use)")
    out = {}
    for key, s in summ["slots"].items():
        a = dict(np.load(ud/"slots"/f"{key.replace('/', '_')}.npz"))
        q = s["quantity"]
        two = s["second_reader_ok"]

        def pr(p):
            return certify.Predictor(a[f"{p}/E1"], a.get(f"{p}/E2") if two else None)
        nulls = {p: pr(p) for p in NULLS[q] if p != "N1"}
        if "N1" in NULLS[q]:
            nulls["N1"] = certify.Predictor(a["M"], a["M"] if two else None, window_equal_denominator=True)
        sw = certify.WindowErrors(a["SAR/err"], a["den"], a["cluster"], a.get("SAR/err2") if two else None)
        nw = certify.WindowErrors(a["N4/err"], a["den"], a["cluster"], a.get("N4/err2") if two else None)
        extra = {"strata": a["strata"]} if "strata" in {f.name for f in fields(certify.SlotInput)} else {}
        out[Slot(system, q, s["horizon"])] = certify.SlotInput(
            a["M"], pr("oracle"), pr("SAR"), nulls, sw, nw, s["min_signal_ok"], s["robustness_ok"], two,
            a["trajectory_ids"], **extra)
    return out


def coverage_counts(e2_dir, system, budget=None) -> dict:
    """{slot key: dict(windows, trajectories, scenes={code: dict(applicable, trajectories, retained, legal)})} on the
    test split, after the resolvability filter (certify.coverage_system). Double well: also crossing_trajectories, the
    distinct trajectories with a scored barrier-crossing window (QA1: own branch, QA2: either branch; certify.coverage)."""
    system = unit_name(system)
    t = P.load_table(e2_dir, system, "test", budget)
    codes = P.pooled_codes(system)
    out = {}
    for q, H in P.slot_specs(system):
        rows = t.rows(q, H, codes)
        scenes = {}
        for c in codes:
            m = rows & (t.code == c)
            legal = (t.horizon == H) & (t.code == c) & ~t.contact
            if q == "QA2":
                legal &= t.eligible & (t.donor >= 0)
            if q == "QA1coll":
                legal &= t.collision
            scenes[c] = {"applicable": q != "QA1coll" or c in COLLISION_SCENES,
                         "trajectories": int(len(set(t.trajectory_id[m].tolist()))), "retained": int(m.sum()),
                         "legal": int(legal.sum())}
        out[Slot(system, q, H).key] = {
            "windows": int(rows.sum()),
            "trajectories": int(len({(str(c), int(i)) for c, i in zip(t.code[rows], t.trajectory_id[rows])})),
            "scenes": scenes,
            **({"crossing_trajectories": int(len(set(t.trajectory_id[rows & (t.crossing_any if q == "QA2" else t.crossing)]
                                                     .tolist())))} if system == "double_well" else {})}
    return out

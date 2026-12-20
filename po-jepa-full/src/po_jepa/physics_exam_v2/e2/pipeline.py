"""Stages of the measurement chain for one judgement unit (system K, N, C, R, O or the double well).

Layout (agreed with E3 and the learning-curve stage): <e2>/<dirname>/ with dirname = DIRNAME[system]

  bank/<generator>.{npz,json}                 intervention bank (bank.Bank), one per generator [自定]
  <split>/windows.{npz,json}                  window table per split (validation, qualification, certification, test);
                                              keep_qa1 / keep_qa2 filled by the readers stage
  readers/<group>/r1, r2_<kind>/reader.pt     R1 and the R2 candidates per visible group ('/' -> '_')
  readers/<group>/r2_selected.json            R2 qualification result (slots stage)
  readers/router.{npz,json}, sigma.json, pcs.npy
  obsmodel/<group>.{npz,json}, arx/<group>.npz
  refs/<split>/shard<k>.npz                   shortcuts N0, N3, N4, N5 and SAR / known-form predictions per window
  reads/<split>/reads.npz                     readings of every rendered prediction (and of the oracle) by R1 and the R2
                                              candidates; V1c perturbation errors on the certification split
  slots/<slot key>.npz, slots/summary.json    certify.SlotInput per headline slot (slots.py loads them)

Every stage is idempotent per output file and records the budget; a smoke budget marks every json "smoke": true.
Read-side isolation (review E2-1 item 7): every loader and every skip-if-exists path checks the stamp of the product
with check_stamp. A formal run (a formal Budget, or budget=None = a formal consumer such as E3) refuses smoke,
fake-encoder, unstamped and other-budget products with DevelopmentProduct; a smoke run reads anything. Products without a
json of their own get a stamp side file (ids.stamp.json, bank/<g>.stamp.json, readers/pcs.json, arx/<g>.json,
readers/<g>/COMPLETE.json). refs / reads record the sha256 of their window table; it is checked on reading.
Features: <features_root>/<generator>/<tid:04d>/raw_z.npy in the encode_v7 layout (feature of tick t at index t).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from . import bank as bank_mod
from . import constants as C
from . import ids as ids_mod
from . import obsmodel as obs_mod
from . import readers as rd
from . import reference as ref_mod
from . import shortcuts as sc
from . import windows as win
from .scenes import COLLISION_SCENES, SYSTEM_SCENES, generator, generators_of

DIRNAME = {"K": "kinematics", "N": "newton", "C": "collisions", "R": "rotation", "O": "vibration",
           "double_well": "double_well"}
SPLITS = {"validation": C.VALIDATION_IDS, "qualification": C.QUALIFICATION_IDS,
          "certification": C.CERTIFICATION_IDS, "test": C.TEST_IDS}
DESCRIPTIVE = {"C": ("C4",)}                       # trained in C, reported per scene only (PI card 3, 2026-12-17)
REFS = ("N0", "N3", "N4", "N5", "SAR", "KF")


def unit_dir(e2, system) -> Path:
    return Path(e2)/DIRNAME[system]


def gname(group: str) -> str:
    return group.replace("/", "_")


def pooled_codes(system):
    return tuple(c for c in SYSTEM_SCENES[system] if c not in DESCRIPTIVE.get(system, ()))


def quantities(system):
    return ("QA1", "QA2", "QA1coll") if system == "C" else ("QA1", "QA2")


def slot_specs(system):
    return [(q, H) for q in quantities(system) for H in C.HEADLINE_HORIZONS]


def ids_table(e2, system, budget=None):
    """{code: {split: [ids]}} (ids.py), built once and stored in <unit>/ids.json."""
    path = unit_dir(e2, system)/"ids.json"
    if not path.exists():
        if budget is None:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ids_mod.save(path, ids_mod.build(SYSTEM_SCENES[system], budget.max_trajectories))
        _json(path.with_name("ids.stamp.json"), _stamp(budget))
    check_file(path.with_name("ids.stamp.json"), budget, f"{path}")
    return ids_mod.load(path)


def code_ids(e2, system, code, split, budget=None):
    return ids_table(e2, system, budget)[code][split]


_PROVENANCE = {}
E2_ENCODE_WRITER = "physics_exam_v2.e2.encode"


def _read_bytes(path):
    try:
        return Path(path).read_bytes()
    except FileNotFoundError:
        return None


def _sha(data):
    return None if data is None else hashlib.sha256(data).hexdigest()


def feature_provenance(folder, feature_sha256=None) -> dict:
    """Encoder provenance of one feature cache (review E2-fix1 F1, E2-fix2 R1/R2): {"encoder_sha256", "source",
    "feature_sha256", "problem"}; problem is None only with positive evidence of a registered real encoder bound to the
    actual features: COMPLETE.json of e2.encode with encoder_sha256 and feature_sha256, or an encode_v7 COMPLETE.json
    whose manifest_sha256 matches manifest.json, which names generation.encoder_checkpoint_sha256 and feature_sha256.
    The encoder sha must be in encoders.REGISTRY and the recorded feature_sha256 must equal the sha256 of raw_z.npy
    (feature_sha256: the sha of the bytes the caller actually loads; default: hashed from the file). No COMPLETE.json is
    no evidence (refused). The memo is keyed by the content sha256 of COMPLETE.json, manifest.json and raw_z.npy (not
    by stat), so any content change, even with the same size and mtime, is checked again."""
    from ...encoders import REGISTRY
    folder = Path(folder)
    cb, mb = _read_bytes(folder/"COMPLETE.json"), _read_bytes(folder/"manifest.json")
    if feature_sha256 is None:
        fp = folder/"raw_z.npy"
        feature_sha256 = _file_sha(fp) if fp.exists() else None
    key = (str(folder), _sha(cb), _sha(mb), feature_sha256)
    if key in _PROVENANCE:
        return _PROVENANCE[key]
    sha, source, problem, recorded = None, None, None, None
    if cb is None:
        problem = "no COMPLETE.json (no encoder provenance)"
    else:
        c = json.loads(cb)
        if c.get("fake_encoder"):
            problem = "features written by the fake encoder"
        elif "manifest_sha256" in c:
            source = "encode_v7 manifest"
            if mb is None:
                problem = "COMPLETE.json names a manifest but manifest.json is missing"
            elif _sha(mb) != c["manifest_sha256"]:
                problem = "manifest.json differs from the manifest_sha256 recorded in COMPLETE.json"
            else:
                m = json.loads(mb)
                sha = (m.get("generation") or {}).get("encoder_checkpoint_sha256")
                recorded = m.get("feature_sha256")
        elif c.get("writer") == E2_ENCODE_WRITER:
            source, sha, recorded = E2_ENCODE_WRITER, c.get("encoder_sha256"), c.get("feature_sha256")
        else:
            problem = "COMPLETE.json of an unrecognised writer"
        if problem is None and sha not in {e.checkpoint_sha256 for e in REGISTRY.values()}:
            problem = (f"encoder checkpoint sha256 {sha} is not a registered encoder (encoders.REGISTRY)" if sha else
                       "no encoder checkpoint sha256 recorded (fake encoder or a cache older than E2-fix2)")
        if problem is None:
            if not recorded:
                problem = f"no feature_sha256 recorded in the {source} metadata (a cache older than E2-fix3)"
            elif feature_sha256 is None:
                problem = "raw_z.npy is missing"
            elif feature_sha256 != recorded:
                problem = f"raw_z.npy differs from the feature_sha256 recorded in the {source} metadata"
    _PROVENANCE[key] = rec = {"encoder_sha256": sha, "source": source, "feature_sha256": feature_sha256,
                              "problem": problem}
    return rec


def _file_sha(path):
    from ...runtime.cache import file_sha
    return file_sha(path)


def check_features(folder, budget, feature_sha256=None):
    """A formal run reads a feature cache only with a recognised real-encoder provenance bound to the feature file
    (feature_provenance)."""
    if not is_formal(budget):
        return None
    rec = feature_provenance(folder, feature_sha256)
    if rec["problem"]:
        raise DevelopmentProduct(f"{folder}: {rec['problem']}; a formal run reads only features with a registered "
                                 f"real-encoder provenance (use a fresh --features-root)")
    return rec


def load_z(features_root, gen, tid, budget=None):
    """Encoded true frames of one trajectory: the only checked feature loader (io.load_features goes through it).
    A formal run (budget None or formal) refuses caches without a registered real-encoder provenance; it reads raw_z.npy
    once, checks the sha256 of those bytes against the recorded feature_sha256 and parses the array from the same bytes
    (review E2-fix2 R1: the provenance is bound to the array actually returned)."""
    folder = Path(features_root)/gen/f"{int(tid):04d}"
    if not is_formal(budget):
        return rd._raw_z(Path(features_root)/gen, int(tid))
    data = _read_bytes(folder/"raw_z.npy")
    check_features(folder, budget, _sha(data) if data is not None else None)
    return np.load(BytesIO(data), allow_pickle=False)


def _json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def _stamp(budget):
    """Stamp of every output; the prior-draw record (and gate, C.prior_draws_record) is part of it (review F4)."""
    return {"budget": asdict(budget), "smoke": bool(budget.smoke), "prior_draws": C.prior_draws_record(budget),
            "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


class DevelopmentProduct(ValueError):
    """A formal run met a smoke / fake-encoder / unstamped / other-budget product."""


class RoutingNotCertified(ValueError):
    """The router of a system failed Router.check (readers.py: the slots are not certified (routing))."""


class ReferenceInvalid(ValueError):
    """A formal slot contains windows whose SAR reference is invalid (tempering incomplete, fallback, not run)."""


def is_formal(budget) -> bool:
    return budget is None or not budget.smoke


def check_stamp(meta, budget, what):
    """Read-side isolation. budget None = a formal consumer (E3, learning curve). A formal reader accepts a product only
    if its stamp says smoke false, no fake encoder, and the formal budget; a smoke run accepts anything. Returns meta."""
    if not is_formal(budget):
        return meta
    if not isinstance(meta, dict) or "smoke" not in meta or "budget" not in meta:
        raise DevelopmentProduct(f"{what}: no budget stamp; a formal run reads only stamped formal products")
    if meta["smoke"] or meta.get("fake_encoder"):
        raise DevelopmentProduct(f"{what}: written by a smoke / fake-encoder run (smoke={meta['smoke']}, fake_encoder="
                                 f"{meta.get('fake_encoder')}); a formal run must not read it - use a fresh --e2 / "
                                 f"--features-root")
    wb = budget if budget is not None else C.Budget.formal()
    want = asdict(wb)
    if meta["budget"] != want:
        raise DevelopmentProduct(f"{what}: budget stamp {meta['budget']} is not the formal budget {want}")
    if meta.get("prior_draws") != C.prior_draws_record(wb):
        raise DevelopmentProduct(f"{what}: prior-draw record {meta.get('prior_draws')} is not "
                                 f"{C.prior_draws_record(wb)} (review E2-fix1 F4)")
    return meta


def check_filter(t, budget, what):
    """Filter provenance of a window table (review E2-fix1 F2): a formal reader needs keep_* computed by a non-smoke run
    at the formal K sigma (meta.filter, written by windows.apply_filter); kept windows without a record are refused."""
    if not is_formal(budget):
        return
    k = float((budget if budget is not None else C.Budget.formal()).k_sigma)
    f = t.meta.get("filter")
    if f is None:
        if "k_sigma" in t.meta or bool(np.any(t.keep_qa1)) or bool(np.any(t.keep_qa2)):
            raise DevelopmentProduct(f"{what}: resolvability filter applied without a filter provenance record; "
                                     f"rerun the readers stage into a fresh --e2")
        return
    if f.get("smoke") or float(f.get("k_sigma", math.nan)) != k or float(t.meta.get("k_sigma", k)) != k:
        raise DevelopmentProduct(f"{what}: filtered by a development run (filter {f}, k_sigma {t.meta.get('k_sigma')});"
                                 f" a formal run needs smoke false and K sigma {k}")


def check_file(path, budget, what=None):
    """check_stamp on a json file (a missing file counts as unstamped)."""
    path = Path(path)
    meta = json.loads(path.read_text()) if path.exists() else None
    return check_stamp(meta, budget, what or str(path))


def check_same_table(meta, t, what):
    if t is not None and (meta or {}).get("table_sha256") != t.sha256():
        raise ValueError(f"{what}: computed on another window table (table_sha256 "
                         f"{(meta or {}).get('table_sha256')} != {t.sha256()}); rerun the stage")


# ———————————————————— bank ————————————————————
def stage_bank(e2, system, budget, log=print):
    out = unit_dir(e2, system)/"bank"
    for g in generators_of(system):
        if (out/f"{g}.json").exists():
            check_file(out/f"{g}.stamp.json", budget, f"bank {g}")
            continue
        t0 = time.time()
        bank_mod.build(g, g, budget.bank_size).save(out)
        _json(out/f"{g}.stamp.json", _stamp(budget))
        log(f"bank {g}: {budget.bank_size} sequences ({time.time()-t0:.0f} s)")


def load_banks(e2, system, budget=None):
    out = unit_dir(e2, system)/"bank"
    for g in generators_of(system):
        check_file(out/f"{g}.stamp.json", budget, f"bank {g}")
    return {g: bank_mod.Bank.load(out, g) for g in generators_of(system)}


# ———————————————————— windows ————————————————————
def stage_windows(e2, system, budget, splits=tuple(SPLITS), log=print):
    banks = load_banks(e2, system, budget)
    table = ids_table(e2, system, budget)
    for split in splits:
        folder = unit_dir(e2, system)/split
        if (folder/"windows.json").exists():
            load_table(e2, system, split, budget)
            continue
        t0 = time.time()
        parts = [win.build(_gen_of_code(c), table[c][split], {_gen_of_code(c): banks[_gen_of_code(c)]}, codes=(c,))
                 for c in SYSTEM_SCENES[system]]
        t = win.concat(parts)
        t.meta.update({"system": system, "split": split, **_stamp(budget)})
        t.save(folder)
        log(f"windows {system}/{split}: {len(t)} rows ({time.time()-t0:.0f} s)")


def load_table(e2, system, split, budget=None):
    t = win.WindowTable.load(unit_dir(e2, system)/split)
    check_stamp(t.meta, budget, f"{system}/{split} window table")
    check_filter(t, budget, f"{system}/{split} window table")
    return t


def _traj_key(t: win.WindowTable, i):
    return str(t.code[i]), int(t.trajectory_id[i])


def _gen_of_code(code):
    from .scenes import SCENES
    return SCENES[code][0]


# ———————————————————— readers ————————————————————
def stage_readers(e2, system, features_root, budget, device="cpu", log=print):
    """R1 + R2 candidates per visible group on validation features, router, sigma per scene, V1c principal directions,
    then the resolvability filter on every split table."""
    ud = unit_dir(e2, system); rdir = ud/"readers"
    if budget.smoke:                            # review E2-fix1 F2: a smoke run must not re-filter formal tables
        for split in SPLITS:
            p = ud/split/"windows.json"
            if p.exists() and json.loads(p.read_text()).get("smoke") is False:
                raise DevelopmentProduct(f"{system}/{split}: a smoke run must not re-filter a formal window table "
                                         f"(it would change keep_* under a formal stamp); use a fresh --e2")
    val = load_table(e2, system, "validation", budget)
    groups = val.meta["trajectory_group"]
    by_group = {}
    for key, g in groups.items():
        gen, tid = key.split(":")
        by_group.setdefault(g, []).append((gen, int(tid)))
    ticks = list(rd.FIT_TICKS)
    sigma_group = {}
    # resume (review E2-1 item 7): a group is done only with readers/<group>/COMPLETE.json (written after R1 and every
    # R2 candidate); pcs.npy (from the first group) only with readers/pcs.json
    for gi, (g, items) in enumerate(sorted(by_group.items())):
        done = _readers_done(rdir, g, budget)
        need_pcs = gi == 0 and not _pcs_done(rdir, budget)
        if done:
            sigma_group[g] = load_group_readers(e2, system, g, budget)[0].sigma_px
            if not need_pcs:
                continue
        t0 = time.time()
        Z = np.concatenate([np.asarray(load_z(features_root, gen, tid, budget)[ticks], np.float32) for gen, tid in items])
        if done:
            P = None
        else:
          P = np.concatenate([generator(gen).traj(tid).pos[ticks] for gen, tid in items])
        # CV folds: rank of the trajectory within the group mod 5 [自定; ids of a multi-scene generator's scene are
        # sparse, so id mod 5 can leave a fold empty]
          I = np.concatenate([np.full(len(ticks), r) for r, _ in enumerate(items)])
          r1 = rd.fit_r1(Z, P, I, group=g, device=device)
          r1.record.update(_stamp(budget)); r1.save(rdir/gname(g)/"r1")
          names = ["r1"]
          for name, r in rd.r2_candidates(Z, P, I, group=g):
              r.record.update(_stamp(budget)); r.save(rdir/gname(g)/f"r2_{name}")
              names.append(f"r2_{name}")
          _json(rdir/gname(g)/"COMPLETE.json", {"readers": names, **_stamp(budget)})
          sigma_group[g] = r1.sigma_px
          log(f"readers {g}: R1 sigma {r1.sigma_px:.3f} px, cv_r2 {r1.record['cv_r2']:.4f} ({time.time()-t0:.0f} s)")
        if need_pcs:
            X = torch.from_numpy(Z.reshape(len(Z), -1)[::max(1, len(Z)//512)]).float()
            q = min(C.ROBUST_PCS, X.shape[0]-1)
            U, S, V = torch.pca_lowrank(X, q=q, center=True)
            np.save(rdir/"pcs.npy", np.concatenate([(S/math.sqrt(max(X.shape[0]-1, 1)))[:, None].numpy(),
                                                    V.T.numpy()], 1).astype(np.float32))
            _json(rdir/"pcs.json", {"group": g, **_stamp(budget)})
        del Z
    # router on validation windows (context frames only)
    if (rdir/"router.npz").exists():
        check_file(rdir/"router.json", budget, f"{system} router")
    else:
        D, L, T = [], [], []
        for i in range(len(val)):
            code, tid = _traj_key(val, i)
            s = int(val.start[i])
            z = load_z(features_root, _gen_of_code(code), tid, budget)[s-C.CONTEXT:s+1]
            D.append(rd.Router.descriptor(np.asarray(z, np.float32))); L.append(str(val.group[i])); T.append((code, tid))
        rank = {k: r for r, k in enumerate(sorted(set(T)))}
        T = [rank[k] for k in T]
        router = rd.Router.fit(D, L)
        rec = router.check(D, L, T)
        np.savez(rdir/"router.npz", groups=np.asarray(router.groups), centroids=router.centroids)
        _json(rdir/"router.json", {**rec, **_stamp(budget)})
        log(f"router {system}: {rec}")
    # sigma per scene: the largest sigma of the scene's groups [自定: a scene split over body-count groups]
    sig = {}
    for g, s in sigma_group.items():
        code = g.split("/")[0]
        sig[code] = max(sig.get(code, 0.), float(s))
    _json(rdir/"sigma.json", {"sigma_px_by_code": sig, "sigma_px_by_group": sigma_group, "k_sigma": budget.k_sigma,
                              **_stamp(budget)})
    for split in SPLITS:
        if (ud/split/"windows.json").exists():
            t = load_table(e2, system, split, budget)
            win.apply_filter(t, sig, budget.k_sigma, smoke=budget.smoke).save(ud/split)
            log(f"filter {system}/{split}: {win.counts(t)}")


def _readers_done(rdir, g, budget):
    p = rdir/gname(g)/"COMPLETE.json"
    if not p.exists():
        return False
    rec = check_file(p, budget, f"readers {g}")
    return all((rdir/gname(g)/n/"reader.pt").exists() for n in rec["readers"])


def _pcs_done(rdir, budget):
    if not ((rdir/"pcs.npy").exists() and (rdir/"pcs.json").exists()):
        return False
    check_file(rdir/"pcs.json", budget, "readers/pcs.npy")
    return True


def router_record(e2, system, budget=None) -> dict:
    return check_file(unit_dir(e2, system)/"readers"/"router.json", budget, f"{system} router") or {}


def load_router(e2, system, budget=None) -> rd.Router:
    """The router of a system; a formal consumer gets RoutingNotCertified when Router.check failed."""
    rdir = unit_dir(e2, system)/"readers"
    d = np.load(rdir/"router.npz")
    rec = router_record(e2, system, budget)
    if is_formal(budget) and not rec.get("certified"):
        raise RoutingNotCertified(f"{system}: router not certified ({rec}); the slots are not certified (routing)")
    return rd.Router(tuple(str(g) for g in d["groups"]), d["centroids"], rec)


def load_group_readers(e2, system, group, budget=None):
    """(R1, {candidate name: R2 reader}) of one visible group."""
    base = unit_dir(e2, system)/"readers"/gname(group)
    check_file(base/"COMPLETE.json", budget, f"readers {group}")
    r1 = rd.Reader.load(base/"r1")
    check_stamp(r1.record, budget, f"R1 {group}")
    r2 = {p.name[3:]: rd.Reader.load(p) for p in sorted(base.glob("r2_*")) if (p/"reader.pt").exists()}
    for k, r in r2.items():
        check_stamp(r.record, budget, f"R2 {k} {group}")
    return r1, r2


def all_groups(e2, system, budget=None):
    p = unit_dir(e2, system)/"readers"/"sigma.json"
    rec = check_file(p, budget, f"{system} sigma.json")
    if rec is None:
        raise FileNotFoundError(p)
    return sorted(rec["sigma_px_by_group"])


# ———————————————————— observation model, pooled ARX ————————————————————
def stage_obsmodel(e2, system, features_root, budget, log=print):
    ud = unit_dir(e2, system)
    cap = budget.obs_trajectories
    for g in all_groups(e2, system, budget):
        if all((ud/f).exists() for f in (f"obsmodel/{gname(g)}.json", f"arx/{gname(g)}.npz", f"arx/{gname(g)}.json")):
            load_obs(e2, system, g, budget); load_arx(e2, system, g, budget)
            continue
        r1, _ = load_group_readers(e2, system, g, budget)
        code = g.split("/")[0]; gen = _gen_of_code(code); G = generator(gen)

        def mine(split):
            out = [t for t in code_ids(e2, system, code, split, budget) if G.traj(t).group == g]
            return out if cap is None else out[:cap]

        def reads(ids):
            return [r1.read(np.asarray(load_z(features_root, gen, t, budget), np.float32)) for t in ids], \
                   [G.traj(t).pos for t in ids]
        t0 = time.time()
        fit_ids, chk_ids = mine("obs_fit"), mine("obs_check")
        R, Y = reads(fit_ids)
        model = obs_mod.fit(g, R, Y)
        Rc, Yc = reads(chk_ids)
        model.record.update({"check": obs_mod.check(model, Rc, Yc), "fit_trajectories": len(fit_ids), **_stamp(budget)})
        model.save(ud/"obsmodel")
        arx_ids = mine("arx")
        Ra, _ = reads(arx_ids)
        Ua = [G.traj(t).u for t in arx_ids]
        val = load_table(e2, system, "validation", budget)
        vw = []
        for i in np.flatnonzero((val.group == g) & (val.horizon == 8)):
            tid, s = int(val.trajectory_id[i]), int(val.start[i])
            z = np.asarray(load_z(features_root, gen, tid, budget)[s-C.CONTEXT:s+1], np.float32)
            T = G.traj(tid)
            vw.append((r1.read(z), T.u[s:s+8], T.pos[s+1:s+9]))
        arx = sc.fit_pooled(g, Ra, Ua, vw)
        (ud/"arx").mkdir(parents=True, exist_ok=True)
        np.savez(ud/"arx"/f"{gname(g)}.npz", W=arx.W, lam=arx.lam, p=arx.p, trajectories=np.asarray(arx_ids))
        _json(ud/"arx"/f"{gname(g)}.json", {"group": g, "trajectories": len(arx_ids), **_stamp(budget)})
        log(f"obsmodel {g}: nu {model.nu}, check {model.record['check']}; N5 lambda {arx.lam} "
            f"({len(arx_ids)} trajectories, {time.time()-t0:.0f} s)")


def load_obs(e2, system, group, budget=None):
    m = obs_mod.ObsModel.load(unit_dir(e2, system)/"obsmodel", group)
    check_stamp(m.record, budget, f"observation model {group}")
    return m


def load_arx(e2, system, group, budget=None):
    check_file(unit_dir(e2, system)/"arx"/f"{gname(group)}.json", budget, f"N5 {group}")
    d = np.load(unit_dir(e2, system)/"arx"/f"{gname(group)}.npz")
    return sc.PooledARX(group, d["W"], float(d["lam"]), int(d["p"]))


# ———————————————————— references and shortcuts ————————————————————
def ref_rows(t: win.WindowTable):
    return np.flatnonzero(np.isin(t.horizon, C.REF_HORIZONS) & (t.keep_qa1 | t.keep_qa2))


def _sar_rows(t, rows, budget):
    """Windows that get SAR / known-form: all, or the first budget.ref_windows per scene (smoke)."""
    if budget.ref_windows is None:
        return set(rows.tolist())
    out, seen = set(), {}
    for i in rows:
        c = str(t.code[i])
        if seen.get(c, 0) < budget.ref_windows:
            out.add(int(i)); seen[c] = seen.get(c, 0)+1
    return out


def stage_refs(e2, system, features_root, split, budget, shard=0, shards=1, log=print):
    ud = unit_dir(e2, system); out = ud/"refs"/split/f"shard{shard}.npz"
    prior_rec = C.prior_draws_record(budget)          # review E2-fix1 F4: formal = 1e5 or the declared deviation
    t = load_table(e2, system, split, budget)
    if out.exists():
        check_same_table(check_file(out.with_suffix(".json"), budget), t, str(out))
        return out
    torch.set_num_threads(1)
    rows = ref_rows(t)
    rows = rows[shard::shards]
    sar_rows = _sar_rows(t, ref_rows(t), budget)
    nmax = t.y_start.shape[1]
    pred = {f"{n}/{b}": np.full((len(rows), 2, nmax, 2), np.nan) for n in REFS for b in ("own", "cf")}
    ctx = np.zeros((len(rows), C.CONTEXT+1, nmax, 2))
    info = []
    cache = {}
    t0 = time.time()
    for k, i in enumerate(rows):
        code, tid = _traj_key(t, i); g = str(t.group[i]); gen = _gen_of_code(code); G = generator(gen)
        s, H, N = int(t.start[i]), int(t.horizon[i]), int(t.n_bodies[i])
        if g not in cache:
            cache[g] = {"r1": load_group_readers(e2, system, g, budget)[0], "obs": load_obs(e2, system, g, budget),
                        "arx": load_arx(e2, system, g, budget), "prior": {}}
        cg = cache[g]
        T = G.traj(tid)
        c = cg["r1"].read(np.asarray(load_z(features_root, gen, tid, budget)[s-C.CONTEXT:s+1], np.float32))
        ctx[k, :, :N] = c
        u_cf = t.u_prime[i, :H] if t.donor[i] >= 0 else None
        branches = [T.u[s:s+H]]+([u_cf] if u_cf is not None else [])
        n4, n4info = sc.per_trajectory_arx(c, T.u[s-C.CONTEXT:s], branches, H)
        n5 = cg["arx"].predict(c, branches, H)
        simple = {"N0": [sc.static(c, H)]*len(branches), "N3": [sc.constant_velocity(c, H)]*len(branches),
                  "N4": n4, "N5": n5}
        for n, ps in simple.items():
            for b, p in zip(("own", "cf"), ps):
                pred[f"{n}/{b}"][k, :, :N] = p
        rec = {"row": int(i), "code": code, "trajectory_id": tid, "start": s, "horizon": H, "n4": n4info}
        if int(i) in sar_rows:
            key = (g, s-C.CONTEXT)
            if key not in cg["prior"]:
                pr = ref_mod.build_prior(G, g, s-C.CONTEXT, ref_mod.fresh_ids(G, g, budget.prior_draws))
                if pr.record["draws"] != budget.prior_draws:
                    raise ValueError(f"prior {g} start {s-C.CONTEXT}: {pr.record['draws']} draws, budget "
                                     f"{budget.prior_draws}")
                pr.record["prior_draws"] = prior_rec
                cg["prior"][key] = pr
            prior = cg["prior"][key]
            rng = np.random.default_rng([C.SAR_SEED, int(tid), s, H])
            for n, fn in (("SAR", ref_mod.sar), ("KF", ref_mod.known_form)):
                r = fn(G, tid, s, H, c, cg["obs"], prior, u_cf, budget, rng)
                pred[f"{n}/own"][k, :, :N] = r.own
                if r.cf is not None:
                    pred[f"{n}/cf"][k, :, :N] = r.cf
                rec[n] = r.info
            rec["prior"] = prior.record
        else:                                   # smoke budget only (ref_windows): constant velocity stands in, flagged
            for n in ("SAR", "KF"):
                for b, pp in zip(("own", "cf"), simple["N3"]):
                    pred[f"{n}/{b}"][k, :, :N] = pp
                rec[n] = {"status": "not run (smoke budget)", "reference_invalid": True}
        info.append(rec)
        if (k+1) % 20 == 0:
            log(f"refs {system}/{split} shard {shard}: {k+1}/{len(rows)} ({time.time()-t0:.0f} s)")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, rows=rows, ctx=ctx, **{k: v for k, v in pred.items()})
    _json(out.with_suffix(".json"), {"windows": info, "table_sha256": t.sha256(), **_stamp(budget),
                                     "seconds": round(time.time()-t0, 1)})
    return out


def load_refs(e2, system, split, budget=None, table=None):
    parts = sorted((unit_dir(e2, system)/"refs"/split).glob("shard*.npz"))
    if not parts:
        return None
    ds = []
    for p in parts:
        meta = check_file(p.with_suffix(".json"), budget)
        check_same_table(meta, table, str(p))
        d = dict(np.load(p))
        for n in ("SAR", "KF"):                     # review E2-fix1 F3: per-window reference status travels with refs
            d[f"{n}/invalid"] = reference_status(meta, d["rows"], n)
        ds.append(d)
    rows = np.concatenate([d["rows"] for d in ds])
    order = np.argsort(rows)
    return {k: np.concatenate([d[k] for d in ds])[order] for k in ds[0]}


def reference_status(meta, rows, name) -> np.ndarray:
    """Per row: True if the reference `name` (SAR / KF) of that window is invalid (reference_invalid in the shard json:
    tempering incomplete, fallback, not run). Rows without a per-window record count as invalid."""
    w = (meta or {}).get("windows")
    if w is None or [int(r["row"]) for r in w] != [int(r) for r in rows]:
        return np.ones(len(rows), bool)
    return np.asarray([bool((r.get(name) or {"reference_invalid": True}).get("reference_invalid", False)) for r in w],
                      bool)


# ———————————————————— rendering, encoding, reading ————————————————————
def _readers_of(e2, system, group, cache, budget=None):
    if group not in cache:
        r1, r2 = load_group_readers(e2, system, group, budget)
        cache[group] = {"R1": r1, **{f"R2_{k}": v for k, v in r2.items()}}
    return cache[group]


def stage_reads(e2, system, features_root, split, encoder, budget, log=print):
    """Readings at s+H of: the oracle (true frames; counterfactual truth re-simulated, rendered and encoded), and every
    reference / shortcut prediction rendered as the two frames s+H-1, s+H and encoded by the same encoder. On the
    certification split also the V1c perturbation errors (registered addendum R3.5)."""
    ud = unit_dir(e2, system); out = ud/"reads"/split/"reads.npz"
    t = load_table(e2, system, split, budget)
    if out.exists():
        check_same_table(check_file(out.with_suffix(".json"), budget), t, str(out))
        return out
    rows = ref_rows(t)
    refs = load_refs(e2, system, split, budget, t) if split in ("certification", "test") else None
    if refs is not None and not np.array_equal(refs["rows"], rows):
        raise ValueError(f"{system}/{split}: reference shards do not cover the scored windows")
    nmax = t.y_start.shape[1]
    cache = {}
    names = ["oracle"]+([n for n in REFS] if refs is not None else [])
    reader_names = sorted({rn for g in set(t.group[rows].tolist()) for rn in _readers_of(e2, system, g, cache, budget)})
    R = {f"{p}/{r}/{b}": np.full((len(rows), nmax, 2), np.nan) for p in names for r in reader_names for b in ("own", "cf")}
    projected = {p: np.zeros(len(rows), bool) for p in names}
    robust = {f"{r}/{kind}/{q}": np.full(len(rows), np.nan) for r in reader_names
              for kind in C.ROBUST_SEED_KIND for q in ("QA1", "QA2")}
    if split == "certification":
        check_file(ud/"readers"/"pcs.json", budget, "readers/pcs.npy")
    pcs = np.load(ud/"readers"/"pcs.npy") if split == "certification" else None
    t0 = time.time()
    for k, i in enumerate(rows):
        code, tid = _traj_key(t, i); g = str(t.group[i]); gen = _gen_of_code(code); G = generator(gen)
        s, H, N = int(t.start[i]), int(t.horizon[i]), int(t.n_bodies[i])
        T = G.traj(tid)
        rs = _readers_of(e2, system, g, cache, budget)
        ticks = (s+H-1, s+H)
        feats = {("oracle", "own"): np.asarray(load_z(features_root, gen, tid, budget)[s+H:s+H+1], np.float32)}
        prev, cur, keys = [], [], []
        if t.donor[i] >= 0:
            st = G.advance(tid, s, t.u_prime[i, :H])
            fr = G.render_states(tid, st[-2:], ticks)
            prev.append(fr[0]); cur.append(fr[1]); keys.append(("oracle", "cf"))
        for n in (names[1:] if refs is not None else []):
            for b in ("own", "cf"):
                p = refs[f"{n}/{b}"][k][:, :N]
                if not np.isfinite(p).all():
                    continue
                fr, pr = G.render_positions(tid, T.states[s], p, ticks)
                projected[n][k] |= pr
                prev.append(fr[0]); cur.append(fr[1]); keys.append((n, b))
        if keys:
            z = encoder.pairs(gen, tid, np.stack(prev), np.stack(cur))
            for j, key in enumerate(keys):
                feats[key] = z[j:j+1]
        for (n, b), z in feats.items():
            for rn, reader in rs.items():
                R[f"{n}/{rn}/{b}"][k, :N] = reader.read(z)[0]
                R[f"{n}/{rn}/{b}"][k, N:] = 0.          # padding bodies: zero in truth and reading
        if pcs is not None and ("SAR", "own") in feats:
            _robust(k, i, t, feats, rs, pcs, budget, robust, N)
        if (k+1) % 50 == 0:
            log(f"reads {system}/{split}: {k+1}/{len(rows)} ({time.time()-t0:.0f} s)")
    out.parent.mkdir(parents=True, exist_ok=True)
    status = {f"ref_invalid/{n}": refs[f"{n}/invalid"] for n in ("SAR", "KF")} if refs is not None else {}
    np.savez_compressed(out, rows=rows, **R, **{f"projected/{p}": v for p, v in projected.items()},
                        **{f"robust/{k}": v for k, v in robust.items()}, **status)
    _json(out.with_suffix(".json"), {"table_sha256": t.sha256(), "readers": reader_names, "predictors": names,
                                     "reference_invalid": {k: int(v.sum()) for k, v in status.items()},
                                     "encoder": getattr(encoder, "name", None), "fake_encoder": bool(encoder.fake),
                                     "encoder_sha256": getattr(encoder, "sha256", None), **_stamp(budget),
                                     "seconds": round(time.time()-t0, 1)})
    return out


def _robust(k, i, t, feats, rs, pcs, budget, robust, N):
    """V1c (addendum R3.5; protocol r3 2.5c): Gaussian perturbations of the encoded true future features of both
    branches, norm calibrated per window and branch to ||E(true frame) - E(frame at SAR's prediction)||; two kinds
    (isotropic; principal directions of the validation features, variance-weighted); ROBUST_REPS draws each with fixed
    seeds; errors averaged over the draws."""
    scale_pc, V = pcs[:, 0].astype(np.float64), pcs[:, 1:]
    y, ycf = t.y_end[i, :N], t.y_cf_end[i, :N]
    has_cf = ("oracle", "cf") in feats and ("SAR", "cf") in feats
    dist = {b: float(np.linalg.norm(feats[("oracle", b)].astype(np.float64)-feats[("SAR", b)].astype(np.float64)))
            for b in (("own", "cf") if has_cf else ("own",))}
    for kind, kid in C.ROBUST_SEED_KIND.items():
        rng = np.random.default_rng([C.ROBUST_SEED, kid, int(t.trajectory_id[i]), int(t.start[i]), int(t.horizon[i]),
                                     sum(map(ord, str(t.code[i])))])
        zp = {}
        for b, d in dist.items():
            z = feats[("oracle", b)].astype(np.float64)
            if kind == "isotropic":
                delta = rng.standard_normal((budget.robust_reps, z.size))
            else:
                delta = (rng.standard_normal((budget.robust_reps, len(scale_pc)))*scale_pc)@V
            delta = delta/np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)*d
            zp[b] = (z.reshape(1, -1)+delta).reshape((budget.robust_reps,)+z.shape[1:]).astype(np.float32)
        for rn, reader in rs.items():
            ro = reader.read(zp["own"])
            robust[f"{rn}/{kind}/QA1"][k] = float(np.linalg.norm((ro-y).reshape(len(ro), -1), axis=1).mean())
            if "cf" in zp:
                rc = reader.read(zp["cf"])
                robust[f"{rn}/{kind}/QA2"][k] = float(np.linalg.norm(((rc-ro)-(ycf-y)).reshape(len(ro), -1),
                                                                     axis=1).mean())


def load_reads(e2, system, split, budget=None, table=None):
    p = unit_dir(e2, system)/"reads"/split/"reads.npz"
    if not p.exists():
        return None
    check_same_table(check_file(p.with_suffix(".json"), budget), table, str(p))
    return dict(np.load(p))


def run_parallel(fn, shards, workers, **kw):
    """Run fn(shard=k, shards=shards, **kw) for every shard over `workers` forked processes."""
    if workers <= 1:
        return [fn(shard=k, shards=shards, **kw) for k in range(shards)]
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        res = [pool.apply_async(fn, kwds=dict(shard=k, shards=shards, **kw)) for k in range(shards)]
        return [r.get() for r in res]


os.environ.setdefault("OMP_NUM_THREADS", "1")
COLLISION = COLLISION_SCENES

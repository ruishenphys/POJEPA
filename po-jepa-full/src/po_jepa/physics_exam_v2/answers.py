"""Exam v2 answer sheets (stage E3): what a trained model answers on every frozen exam window, read into pixels.

One answer sheet = one training run (arm, seed, judgement unit) on one split. For every row of the frozen window table
(E2 `WindowTable`: one row per (test trajectory, registered start s, horizon H)), the model reads the registered context
(33 frames x_{s-32} ... x_s and the 32 actions u_{s-32} ... u_{s-1}; supplementary prereg 1.3, PR 11.1-11.2) and predicts
the features at tick s + H under
- its own future actions u_s ... u_{s+H-1} (QA1, QA1coll and the own branch of QA2), and
- the assigned intervention u' of the row (QA2, only where the row is QA2-eligible),
each with the same context. The predicted features are read by the frozen readers R1 and R2 of the row's visible group
(routed from the context frames only, never from the future or from simulator labels) into stacked body positions in
pixels. Nothing here looks at the truth: errors and denominators are computed by the judging tool from the window
table's simulator truth (supplementary 3.2: e = ||yhat - y||_2, d = ||y - y_s||_2 for QA1; QA2 on the response vectors).

Every row is rolled out separately with exactly H future actions (own branch u_s ... u_{s+H-1}, counterfactual u'_0 ...
u'_{H-1}) and reads the last predicted tick, so no arm can see an action after s + H - 1 even if its predictor is not
causal in the future actions.

Interfaces (kept as callables so the sheet is testable without a GPU and does not fix the other stages' modules):
- predictor: `predict(z_context [B,33,P,D], u_context [B,32,A], u_future [B,H,A], start_ticks [B]) -> [B,H,P,D]`
  (P2 `runtime.context_predict.predict_windows` bound to a loaded run);
- trajectory(tid) -> (z [T+1,P,D] features of ticks 0..T, u [T,A] actions) (cached features of the split);
- readers {group: (R1, R2 or None)} with `.read(z [n,P,D]) -> [n,N,2]`; route(z_context [33,P,D]) -> group.

Output (`AnswerSheet`, saved as answer.npz + answer.json): per row the R1 and R2 readouts of the own and the
counterfactual branch, padded to the unit's largest body count with NaN (n_bodies per row), and the row keys, plus the
sha256 of the window table it answers. A row the model could not answer stays NaN and makes the slot incomplete.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CONTEXT = 32                                  # registered context length in ticks (supplementary 1.3)
SCHEMA = "physics_exam_v2.answer_sheet/1"


@dataclass
class AnswerSheet:
    scene: np.ndarray               # [W] scene code of the row (trajectory ids are per scene)
    trajectory_id: np.ndarray       # [W]
    start: np.ndarray               # [W]
    horizon: np.ndarray             # [W]
    n_bodies: np.ndarray            # [W]
    y_r1: np.ndarray                # [W, Nmax, 2] own branch, R1
    y_r2: np.ndarray                # [W, Nmax, 2] own branch, R2 (NaN without a second reader)
    ycf_r1: np.ndarray              # [W, Nmax, 2] counterfactual branch (NaN where not QA2-eligible)
    ycf_r2: np.ndarray
    meta: dict = field(default_factory=dict)

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in ("scene", "trajectory_id", "start", "horizon", "n_bodies", "y_r1", "y_r2",
                                                "ycf_r1", "ycf_r2")}
        np.savez_compressed(out/"answer.npz", **arrays)
        meta = dict(self.meta, schema=SCHEMA, answer_npz_sha256=_sha256(out/"answer.npz"))
        (out/"answer.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
        return out

    @classmethod
    def load(cls, out_dir):
        out = Path(out_dir)
        meta = json.loads((out/"answer.json").read_text())
        if meta.get("schema") != SCHEMA:
            raise ValueError(f"{out}: not an answer sheet ({meta.get('schema')})")
        if _sha256(out/"answer.npz") != meta.get("answer_npz_sha256"):
            raise ValueError(f"{out}: answer.npz does not match its recorded sha256")
        with np.load(out/"answer.npz") as z:
            return cls(**{k: z[k] for k in z.files}, meta=meta)

    def key_index(self):
        return {(str(c), int(t), int(s), int(h)): i for i, (c, t, s, h) in
                enumerate(zip(self.scene, self.trajectory_id, self.start, self.horizon))}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _col(table, name):
    v = table[name] if isinstance(table, dict) else getattr(table, name)
    return np.asarray(v)


def answer_table(table, predict, trajectory, readers, route, counterfactual=True, batch=32, progress=None):
    """Answer every row of a window table of ONE scene (E2 WindowTable or the same columns: code, trajectory_id, start,
    horizon, eligible, donor, u_prime [W, 32, A] (row's u' in its first H ticks), n_bodies); trajectory(tid) loads that
    scene's trajectory. The counterfactual branch is answered on rows with eligible and a donor (donor >= 0).
    Returns AnswerSheet (concatenate scenes with `concat`)."""
    from .scoring import columns
    table = columns(table)
    tid, start, hor = _col(table, "trajectory_id"), _col(table, "start"), _col(table, "horizon")
    scene = np.asarray([str(x) for x in _col(table, "code")])
    if np.unique(scene).size > 1:
        raise ValueError("answer_table takes the rows of one scene")
    W = tid.shape[0]
    elig = (_col(table, "eligible").astype(bool) & (_col(table, "donor") >= 0)) if counterfactual \
        else np.zeros(W, bool)
    uprime = _col(table, "u_prime") if counterfactual else None
    nb_col = _col(table, "n_bodies") if _has(table, "n_bodies") else None
    groups = {}
    for i in range(W):
        if start[i] < CONTEXT:
            raise ValueError(f"row {i}: start {start[i]} leaves less than the {CONTEXT}-tick context")
        groups.setdefault((int(tid[i]), int(start[i])), []).append(i)
    outs = {}
    for (t, s), rows in groups.items():
        outs.setdefault(t, []).append((s, rows))
    own = [None]*W
    cf = [None]*W
    jobs_own, jobs_cf = [], []
    for t in sorted(outs):
        z, u = trajectory(t)
        z, u = np.asarray(z), np.asarray(u)
        for s, rows in outs[t]:
            hmax = int(max(hor[i] for i in rows))
            if s + hmax > u.shape[0] or s + hmax >= z.shape[0]:
                raise ValueError(f"trajectory {t}: start {s} + H {hmax} beyond the trajectory")
            zc, uc = z[s - CONTEXT:s + 1], u[s - CONTEXT:s]
            g = route(zc)
            for i in rows:
                h = int(hor[i])
                jobs_own.append((zc, uc, u[s:s + h], s, g, [i], h))
            for i in rows:
                if elig[i]:
                    h = int(hor[i])
                    up = np.asarray(uprime[i])[:h]
                    if not np.isfinite(up).all():
                        raise ValueError(f"row {i}: QA2-eligible but u' is not finite")
                    jobs_cf.append((zc, uc, up, s, g, [i], h))
    for jobs, dest, own_branch in ((jobs_own, own, True), (jobs_cf, cf, False)):
        by_h = {}
        for j in jobs:
            by_h.setdefault(j[6], []).append(j)
        for h, js in sorted(by_h.items()):
            for b0 in range(0, len(js), batch):
                chunk = js[b0:b0 + batch]
                zh = np.asarray(predict(np.stack([c[0] for c in chunk]), np.stack([c[1] for c in chunk]),
                                        np.stack([c[2] for c in chunk]), np.asarray([c[3] for c in chunk])))
                if zh.shape[:2] != (len(chunk), h):
                    raise ValueError(f"predictor returned {zh.shape[:2]}, expected {(len(chunk), h)}")
                for c, zz in zip(chunk, zh):
                    for i in c[5]:
                        dest[i] = (c[4], zz[h - 1])
                if progress:
                    progress(("own" if own_branch else "cf"), b0 + len(chunk), len(js))
    nmax = 0
    read = {}
    for branch, src in (("own", own), ("cf", cf)):
        by_g = {}
        for i, v in enumerate(src):
            if v is not None:
                by_g.setdefault(v[0], []).append(i)
        for g, idx in by_g.items():
            r1, r2 = readers[g]
            zz = np.stack([src[i][1] for i in idx])
            y1 = np.asarray(r1.read(zz), np.float64)
            y2 = np.asarray(r2.read(zz), np.float64) if r2 is not None else np.full_like(y1, np.nan)
            for k, i in enumerate(idx):
                read[(branch, i)] = (y1[k], y2[k])
            nmax = max(nmax, y1.shape[1])
    if nb_col is not None:
        nmax = max(nmax, int(nb_col.max()))
    out = {k: np.full((W, nmax, 2), np.nan) for k in ("y_r1", "y_r2", "ycf_r1", "ycf_r2")}
    nb = np.zeros(W, np.int64)
    for (branch, i), (y1, y2) in read.items():
        a, b = ("y_r1", "y_r2") if branch == "own" else ("ycf_r1", "ycf_r2")
        out[a][i, :y1.shape[0]] = y1
        out[b][i, :y2.shape[0]] = y2
        nb[i] = y1.shape[0] if nb_col is None else int(nb_col[i])
    return AnswerSheet(scene, tid.astype(np.int64), start.astype(np.int64), hor.astype(np.int64), nb, **out)


def concat(sheets, meta=None):
    """One answer sheet from per-scene sheets (bodies padded to the largest count)."""
    nmax = max(x.y_r1.shape[1] for x in sheets)

    def pad(a):
        return np.concatenate([a, np.full((a.shape[0], nmax - a.shape[1], 2), np.nan)], 1)
    cols = {k: np.concatenate([getattr(x, k) for x in sheets]) for k in ("scene", "trajectory_id", "start",
                                                                          "horizon", "n_bodies")}
    for k in ("y_r1", "y_r2", "ycf_r1", "ycf_r2"):
        cols[k] = np.concatenate([pad(getattr(x, k)) for x in sheets])
    out = AnswerSheet(**cols, meta=dict(meta or {}))
    if len(out.key_index()) != out.scene.shape[0]:
        raise ValueError("duplicate (scene, trajectory, start, horizon) rows")
    return out


def _has(table, name):
    return (name in table) if isinstance(table, dict) else hasattr(table, name)

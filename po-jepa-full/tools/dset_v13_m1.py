"""Dataset revision v1.3 dry run, M1 oscillator_net with the v1.3 schedule (r10 §6 S1, S2, S4, S6). Simulation only.
Usage: python tools/dset_v13_m1.py OUT_JSON N [WORKERS] [SHAPE]

Ids: dry-run block (30000 + i), training coefficients; SHAPE = None (dumbbell / triangle) or quad / pentagon. Actions:
physlaw.schedule.generate on the law stream 1 (classes A, A0, B, C, D, E); A0: initial velocities set to 0.
S1 (oscillatory, r10 §6): every A / A0 push segment that is not truncated; branch with the push and with it removed from the
true state at the segment start; internal coordinates = spring extensions |x_j - x_i| - l_e; response = RMS over the springs and
the ticks of the last half of the slowest non-zero normal mode (period from the linearised stiffness at the rest layout and the
true masses) of the extension difference. Needs L >= half that period (else "short") and RMS >= 3f. Reference for "weak":
quasi-static extension change under the push in the frame of the accelerating centre of mass (K delta = F - m a_cm, pseudo-
inverse); RMS over springs < 3f → weak (out of the denominator). The centre-of-mass translation is reported apart.
S2, S4 (T = 8, donor from the action bank block), S6 per (topology, class) as for the other systems.
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.physlaw import core, schedule as S  # noqa: E402
from po_jepa.physlaw.core import Setup  # noqa: E402
from po_jepa.physlaw.experiments import BLOCKS  # noqa: E402
from po_jepa.physlaw.mechanics import MODELS  # noqa: E402

F_PX = 2.3
NAME = "oscillator_net"
M = MODELS[NAME]
BASE = BLOCKS["dry_run"][0]
SHAPE = None


def setup_for(i):
    tid = BASE+i
    st = M.setup(tid, shape=SHAPE)
    sc = S.generate(NAME, core.rng(NAME, tid, core.STREAM_ACTION))
    if sc.cls == "A0":
        geo = dict(st.geometry); geo["v0"] = np.zeros_like(geo["v0"])
        st = Setup(st.system, tid, st.params, st.meta, geo, st.appearance)
    return st, sc


def stiffness(st):
    """Linearised stiffness matrix [2n, 2n] at the rest layout (springs along the rest edges, shared k)."""
    geo = st.geometry; n = len(geo["rest"]); k = st.params["k"]
    K = np.zeros((2*n, 2*n))
    for (i, j) in geo["edges"]:
        e = geo["rest"][j]-geo["rest"][i]; e = e/np.linalg.norm(e)
        P = k*np.outer(e, e)
        for a, b, s in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
            K[2*a:2*a+2, 2*b:2*b+2] += s*P
    return K


def slow_half_period(st):
    m = M.masses(st); n = len(m)
    Minv = np.repeat(1./np.sqrt(m), 2)
    w2 = np.linalg.eigvalsh(Minv[:, None]*stiffness(st)*Minv[None, :])
    nz = w2[w2 > 1e-9*max(w2.max(), 1e-12)]
    return math.pi/math.sqrt(nz.min()) if len(nz) else float("inf")


def drift(g, L):
    """Displacement after L ticks of a unit constant acceleration from zero relative velocity under linear drag rate g:
    (g L + expm1(-g L)) / g^2 = L^2 / 2 at g = 0. Series below g L = 1e-3 (the closed form cancels catastrophically there)."""
    x = g*L
    if x < 1e-3:
        return L*L*(.5-x/6.+x*x/24.)
    return (x+math.expm1(-x))/(g*g)


def static_ref(st, value):
    m = M.masses(st); n = len(m)
    F = np.zeros((n, 2)); F[0] = M.F0*np.asarray(value)
    a_cm = F.sum(0)/m.sum()
    f = (F-m[:, None]*a_cm).ravel()
    d = (np.linalg.pinv(stiffness(st))@f).reshape(n, 2)
    geo = st.geometry
    ext = [float((geo["rest"][j]-geo["rest"][i])@(d[j]-d[i])/np.linalg.norm(geo["rest"][j]-geo["rest"][i])) for i, j in geo["edges"]]
    return float(np.sqrt(np.mean(np.square(ext))))


def extensions(st, Y):
    n = len(st.geometry["rest"]); x = Y[:, :2*n].reshape(len(Y), n, 2)
    return np.stack([np.linalg.norm(x[:, j]-x[:, i], axis=-1)-l for (i, j), l in zip(st.geometry["edges"], st.geometry["lengths"])], -1)


def one(i):
    try:
        st, sc = setup_for(i)
        u = sc.u
        X = M.trajectory(st, u)
    except Exception as e:  # noqa: BLE001 - dry run: count and report
        return {"i": i, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    n = M.n_of(st)
    pos = M.readout_target(X, st)
    step = np.linalg.norm(np.diff(pos[1:], axis=0), axis=-1)
    out = {"i": i, "cls": sc.cls, "topology": st.geometry["topology"], "gamma": float(st.params["gamma"]),
           "step_all": step.ravel().tolist(), "s2": {s: bool(S.context_has_push_and_rest(u, s)) for s in S.STARTS},
           "a0_const16": bool(S.longest_constant_push(u, 0, 32) >= 16) if sc.cls == "A0" else None}
    half = slow_half_period(st)
    rows = []
    if sc.cls in ("A", "A0"):
        for seg in sc.segments:
            if seg.phase not in ("push", "a0_push") or seg.truncated or not any(seg.value):
                continue
            a, b = seg.start, seg.end; L = b-a
            uz = u.copy(); uz[a:b] = 0.
            try:
                Ya = M.advance(X[a+1], u, st, a, L); Yb = M.advance(X[a+1], uz, st, a, L)
            except Exception:  # noqa: BLE001
                rows.append({"cat": "error", "L": L}); continue
            ref = static_ref(st, seg.value)
            lo = max(0, int(math.floor(L-half)))
            d = extensions(st, Ya)[lo:]-extensions(st, Yb)[lo:]
            rms = float(np.sqrt(np.mean(np.square(d))))
            cat = "weak" if ref < 3*F_PX else ("short" if L < half else "oscillatory")
            m = M.masses(st); xa = Ya[-1, :2*n].reshape(n, 2); xb = Yb[-1, :2*n].reshape(n, 2)
            cm = float(np.linalg.norm(m@(xa-xb))/m.sum())          # measured centre-of-mass displacement (walls included)
            # no-wall reference: the centre of mass obeys M x'' = F - gamma M x' (gamma = c_i / m_i shared by every body), so
            # the counterfactual difference is (F0 |u| / M) drift(gamma, L) (DSET3-fix2, Codex DSET3-fix1 P2-4: was undamped)
            cm_ref = M.F0*float(np.linalg.norm(seg.value))/m.sum()*drift(float(st.params["gamma"]), L)
            rows.append({"cat": cat, "ok": bool(rms >= 3*F_PX), "L": L, "half_period": half, "ref": ref, "rms": rms,
                         "cm": cm, "cm_ref": cm_ref})
    out["s1"] = rows
    g = np.random.Generator(np.random.PCG64([1703, 405, BASE+i]))
    s4 = {}
    for s in S.STARTS:
        donor = S.generate(NAME, core.rng(NAME, BLOCKS["action_bank"][0]+int(g.integers(1000)), core.STREAM_ACTION)).u
        ud = u.copy(); ud[s:s+8] = donor[s:s+8]
        if np.array_equal(ud[s:s+8], u[s:s+8]):
            s4[s] = None; continue
        try:
            Ya = M.advance(X[s+1], u, st, s, 8); Yd = M.advance(X[s+1], ud, st, s, 8)
        except Exception:  # noqa: BLE001
            s4[s] = None; continue
        s4[s] = float(np.linalg.norm(Ya[-1, :2*n].reshape(n, 2)-Yd[-1, :2*n].reshape(n, 2), axis=-1).max())
    out["s4"] = s4
    s16 = {}                                   # T = 16 (starts 32 / 38 / 44 only: s + 16 <= 64), same donor rule
    for s in S.STARTS[:3]:
        donor = S.generate(NAME, core.rng(NAME, BLOCKS["action_bank"][0]+int(g.integers(1000)), core.STREAM_ACTION)).u
        ud = u.copy(); ud[s:s+16] = donor[s:s+16]
        if np.array_equal(ud[s:s+16], u[s:s+16]):
            s16[s] = None; continue
        try:
            Ya = M.advance(X[s+1], u, st, s, 16); Yd = M.advance(X[s+1], ud, st, s, 16)
        except Exception:  # noqa: BLE001
            s16[s] = None; continue
        s16[s] = float(np.linalg.norm(Ya[-1, :2*n].reshape(n, 2)-Yd[-1, :2*n].reshape(n, 2), axis=-1).max())
    out["s16"] = s16
    return out


def summarize(res):
    ok = [r for r in res if "error" not in r]
    out = {"n": len(res), "errors": len(res)-len(ok), "error_examples": [r["error"] for r in res if "error" in r][:5]}
    step = np.concatenate([r["step_all"] for r in ok])
    cells = {}
    for r in ok:
        cells.setdefault(f"{r['topology']}/{r['cls']}", []).extend(r["step_all"])
    p = {k: float(np.percentile(v, 95)) for k, v in sorted(cells.items()) if len(v) >= 50*64}
    out["S6"] = {"p95_px": float(np.percentile(step, 95)), "max_px": float(step.max()), "p95_by_topology_class": p,
                 "cells_over_16": sorted(k for k, v in p.items() if v > 16)}
    out["S2"] = {c: float(np.mean([x for r in ok if r["cls"] == c for x in r["s2"].values()])) for c in ("A", "B", "E")
                 if any(r["cls"] == c for r in ok)}
    a0 = [r["a0_const16"] for r in ok if r["cls"] == "A0"]
    out["S2"]["A0_start32_const16"] = float(np.mean(a0)) if a0 else None
    rows = [x for r in ok for x in r["s1"]]
    cats = [x["cat"] for x in rows]
    den = [x for x in rows if x["cat"] == "oscillatory"]
    out["S1"] = {"n_rows": len(rows), "category_share": {c: cats.count(c)/len(cats) for c in sorted(set(cats))} if rows else {},
                 "denominator_share": len(den)/max(len(rows), 1), "pass_rate": float(np.mean([x["ok"] for x in den])) if den else None,
                 "short_moved_3f": float(np.mean([x["ok"] for x in rows if x["cat"] == "short"])) if "short" in cats else None,
                 "half_period_median": float(np.median([x["half_period"] for x in rows])) if rows else None}
    eff = {}
    for r in ok:
        for v in r["s4"].values():
            if v is not None:
                eff.setdefault(r["cls"], []).append(v)
    out["S4_T8"] = {"share_ge_3f": float(np.mean([v >= 3*F_PX for vs in eff.values() for v in vs])),
                    "by_class": {c: float(np.mean(np.array(v) >= 3*F_PX)) for c, v in sorted(eff.items())}}
    eff = {}
    for r in ok:
        for v in r.get("s16", {}).values():
            if v is not None:
                eff.setdefault(r["cls"], []).append(v)
    if eff:
        out["S4_T16"] = {"share_ge_3f": float(np.mean([v >= 3*F_PX for vs in eff.values() for v in vs])),
                         "by_class": {c: float(np.mean(np.array(v) >= 3*F_PX)) for c, v in sorted(eff.items())}}
    pushes = [x for x in rows if "cm" in x]
    if pushes:                                  # D2 revision (a): judge the push by the centre-of-mass displacement
        out["S1_cm"] = {"n_rows": len(pushes), "measured_ge_3f": float(np.mean([x["cm"] >= 3*F_PX for x in pushes])),
                        "reference_ge_3f": float(np.mean([x["cm_ref"] >= 3*F_PX for x in pushes])),
                        "measured_median_px": float(np.median([x["cm"] for x in pushes])),
                        "reference_median_px": float(np.median([x["cm_ref"] for x in pushes])),
                        "pass_in_denominator": float(np.mean([x["cm"] >= 3*F_PX for x in pushes if x["cm_ref"] >= 3*F_PX]))
                        if any(x["cm_ref"] >= 3*F_PX for x in pushes) else None,
                        "denominator_share": float(np.mean([x["cm_ref"] >= 3*F_PX for x in pushes]))}
    out["class_share"] = {c: sum(r["cls"] == c for r in ok)/len(ok) for c in S.CLASSES}
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]); N = int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    SHAPE = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "none" else None
    t = time.time()
    with Pool(W) as pool:
        res = pool.map(one, range(N), chunksize=8)
    summ = summarize(res); summ["seconds"] = round(time.time()-t); summ["shape"] = SHAPE
    print(json.dumps(summ, indent=1))
    out.write_text(json.dumps({"summary": summ, "rows": [{k: v for k, v in r.items() if k != "step_all"} for r in res]}))

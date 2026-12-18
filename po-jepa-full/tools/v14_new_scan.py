"""Dataset v1.4 dry run of the new scenes (segment V14-new): projectile, spring_oscillator, open_chain. Simulation only.

Criterion "learnable" (v1.4 draft spec §1, sigma is a parameter, provisional 2.3 px): one push segment is learnable when the
readout difference between the branch with the push and the branch without it (all other actions equal), maximised over the
ticks from the push start to 16 ticks after its end and over the bodies, is >= 3 sigma. Readout = disc centre positions in
pixels (Euclidean distance per body). "Weakest corner": every coefficient listed for the scene sits in the weakest 10 % of its
sampling scale (log scale for log coefficients); the corner is the combination of tails with the smallest responses, found
by search over all lo / hi tail combinations (corner_search). u_min(L): the smallest |u| for which >= 90 % of isolated pushes
of length L on the weakest corner pass (calibrate_u_min). The response is linear in u for the projectile and the spring
oscillator (exactly, away from walls), and nearly so for the open chain; u_min is read off the response at |u| = 0.5 by that
scaling and then checked by direct simulation at u_min (check_u_min).

This file is a scan tool, not the shared one: segment V14-core is writing physlaw/learnability.py with the same criterion
(segment_effects / calibrate_u_min / settle_times / exam_windows). Swap to it once merged.
"""
import math

import numpy as np

from po_jepa.physlaw import core
from po_jepa.physlaw.core import Coef, Setup

AFTER = 16              # ticks after the push end that still count (spec draft §1)
SHARE = .9              # 90 % of the segments must pass
K_SIGMA = 3.            # learnable: response >= 3 sigma
SCAN_SUBSTEPS = 16      # RK4 substeps per tick for scans (production 64; the position error is far below 1e-6 px here)
HORIZON = 64
DRY_RUN = 30000         # dry-run id block (physlaw.experiments.BLOCKS["dry_run"])

# Coefficients that can move the response of a push (searched as lo / hi tails); others keep their training draw.
CORNER_COEFS = {"projectile": ("g", "gamma"), "spring_oscillator": ("m0", "k", "gamma"),
                "open_chain": ("m0", "m1", "m2", "k", "gamma")}


def tail_value(c: Coef, side: str, q: float) -> float:
    """A value in the weakest-10 % tail `side` of coefficient c (q in [0, 1] inside the tail), on its sampling scale. For a
    coefficient with an exact-zero share, 'lo' is exactly 0 (the zero subset)."""
    if side == "lo" and c.p_zero > 0.:
        return 0.
    qq = .1*q if side == "lo" else 1.-.1*q
    return c.value(qq)


def corner_setup(model, tid: int, corner: dict, g: np.random.Generator) -> Setup:
    """Training setup of id tid with the corner coefficients replaced by draws from their tails."""
    over = {n: tail_value(model.COEFS[n], side, float(g.random())) for n, side in corner.items()}
    return model.setup(tid, params=over)


def readout(model, states, setup):
    return model.readout_target(states, setup)


def response(model, setup, state0, L: int, u: np.ndarray, after: int = AFTER, substeps: int = SCAN_SUBSTEPS):
    """Max over ticks [0, L + after] and bodies of |x_push - x_free| (px), and whether either branch had a wall event."""
    T = L+after
    U = np.zeros((HORIZON, 2)); U[:L] = u
    r1, r0 = {}, {}
    a = model.advance(state0, U, setup, 0, T, substeps=substeps, record=r1)
    b = model.advance(state0, np.zeros((HORIZON, 2)), setup, 0, T, substeps=substeps, record=r0)
    d = np.linalg.norm(readout(model, a, setup)-readout(model, b, setup), axis=-1)
    walls = any(e[1] == "wall" for e in r1.get("events", [])+r0.get("events", []))
    contact = bool(r1.get("contact_ticks") or r0.get("contact_ticks"))
    return float(d.max()), walls, contact, d.max(-1)


def start_state(model, setup):
    return model.start(setup, substeps=SCAN_SUBSTEPS)[1]


def draws(name: str, corner: dict, n: int, seed: int = 0):
    """n (setup, state0, unit direction) draws on a corner; ids from the dry-run block, tails and directions from seed."""
    model = core.model(name)
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 77, seed])))
    out = []
    for i in range(n):
        st = corner_setup(model, DRY_RUN+i, corner, g)
        th = g.uniform(0., 2*math.pi)
        out.append((st, start_state(model, st), np.array([math.cos(th), math.sin(th)])))
    return out


def unit_responses(name: str, corner: dict, lengths, n: int, amp: float = .5, seed: int = 0) -> dict:
    """{L: array [n, 3] of (response at |u| = amp, wall flag, contact flag)}."""
    model = core.model(name)
    D = draws(name, corner, n, seed)
    out = {}
    for L in lengths:
        rows = []
        for st, q0, e in D:
            r, w, c, _ = response(model, st, q0, L, amp*e)
            rows.append((r, w, c))
        out[L] = np.array(rows, dtype=float)
    return out


def u_min_from(resp: np.ndarray, sigma: float, amp: float = .5, share: float = SHARE, k: float = K_SIGMA):
    """Linear scaling: a draw passes at |u| iff resp * |u| / amp >= k sigma; u_min = the share-quantile of the per-draw
    thresholds. None if it exceeds 0.5 (the largest |u| of the non-corner tiers)."""
    thr = k*sigma*amp/np.maximum(resp, 1e-300)
    u = float(np.quantile(thr, share))
    return u if u <= .5 else None, u


def corner_search(name: str, n: int = 24, lengths=(1, 4, 16), seed: int = 1) -> list:
    """All lo / hi tail combinations of CORNER_COEFS[name] → [(corner, {L: 10 % quantile response at |u| = 0.5})], weakest
    (smallest mean over the lengths of log responses) first."""
    import itertools
    names = CORNER_COEFS[name]
    rows = []
    for sides in itertools.product(("lo", "hi"), repeat=len(names)):
        corner = dict(zip(names, sides))
        R = unit_responses(name, corner, lengths, n, seed=seed)
        q = {L: float(np.quantile(R[L][:, 0], .1)) for L in lengths}
        rows.append((corner, q))
    rows.sort(key=lambda r: float(np.mean([math.log(v) for v in r[1].values()])))
    return rows


def check_u_min(name: str, corner: dict, L: int, u: float, sigma: float, n: int, seed: int = 2) -> float:
    """Direct simulation at |u| = u on fresh draws: share of pushes whose response >= 3 sigma."""
    model = core.model(name)
    ok = [response(model, st, q0, L, u*e)[0] >= K_SIGMA*sigma for st, q0, e in draws(name, corner, n, seed)]
    return float(np.mean(ok))


def corner_job(args):
    """Pool worker: (name, corner, lengths, n, seed) → (name, corner, {L: [q10, median, wall share, contact share]})."""
    name, corner, lengths, n, seed = args
    R = unit_responses(name, corner, lengths, n, seed=seed)
    return name, corner, {L: [float(np.quantile(R[L][:, 0], .1)), float(np.median(R[L][:, 0])), float(R[L][:, 1].mean()),
                              float(R[L][:, 2].mean())] for L in R}


def unit_job(args):
    """Pool worker: (name, corner, lengths, n, seed) → (name, {L: [n, 3] responses at |u| = 0.5, wall, contact})."""
    name, corner, lengths, n, seed = args
    R = unit_responses(name, corner, lengths, n, seed=seed)
    return name, {L: R[L].tolist() for L in R}


# ———————————————————— design variants (scan only; the chosen one is written into the classes) ————————————————————
def make_model(name: str, overrides: dict | None = None):
    """A fresh instance of the scene class with class attributes overridden (COEFS given whole)."""
    m = type(core.model(name))()
    for k, v in (overrides or {}).items():
        setattr(m, k, v)
    return m


# ———————————————————— v1.4 schedule stand-in (until V14-core's SYSTEMS_V14 / AmplitudeRule is merged) ————————————————————
# Classes A (push of an allowed length >= 8, then a rest), B (pulses of allowed lengths <= 4, rests between), C (free),
# E (push of any allowed length 1-16, then a rest). Every rest is a settle draw. |u| ~ U[u_min(L), 0.5] (90 %) or the corner
# tier U(0.5, sqrt 0.5] (10 %, directions kept inside the square). Weights A .35, B .15, C .15, E .35 (self-chosen).
V14_WEIGHTS = (("A", .35), ("B", .15), ("C", .15), ("E", .35))


def v14_value(g, L, u_min):
    if g.random() < .1:
        r = g.uniform(.5, math.sqrt(.5))
        q = int(g.integers(4)); delta = math.pi/4-math.acos(min(.5/r, 1.))
        th = math.pi/4+q*math.pi/2+(2*g.random()-1.)*delta
    else:
        r = g.uniform(u_min[L], .5); th = g.uniform(0., 2*math.pi)
    return np.clip(r*np.array([math.cos(th), math.sin(th)]), -.5, .5)


def v14_schedule(g, u_min: dict, settle: tuple, horizon: int = HORIZON, cls: str | None = None):
    """→ (u [horizon, 2], class, segments [(start, end, length)]) of the stand-in protocol."""
    allowed = sorted(L for L, v in u_min.items() if v is not None)
    if cls is None:
        c = g.random(); acc = 0.
        for cls, w in V14_WEIGHTS:
            acc += w
            if c < acc:
                break
    lengths = {"A": [L for L in allowed if L >= 8], "B": [L for L in allowed if L <= 4], "E": allowed}.get(cls, [])
    u = np.zeros((horizon, 2)); segs = []
    if cls == "C" or not lengths:
        return u, cls, segs
    t = int(g.integers(0, settle[1]+1))
    while t < horizon:
        L = lengths[int(g.integers(len(lengths)))]
        u[t:t+L] = v14_value(g, L, u_min); segs.append((t, min(t+L, horizon), L))
        t += L+int(g.integers(settle[0], settle[1]+1))
    return u, cls, segs


STARTS = (32, 38, 44, 50, 56)


def traj_job(args):
    """(name, overrides, tid, u_min, settle, donor_tid) → per-trajectory scan record: per-tick max displacement, wall and contact
    flags, and the exam-window quantities (stand-in for V14-core's exam_windows): for each start s and H in {8, 16}, per body,
    d_pos = |x(s+H) - x(s)| and d_resp = |x_u(s+H) - x_u'(s+H)| where u' replaces the actions from s on by the donor id's
    schedule (same state at s). Multi-body summaries (max over bodies, RMS over bodies) are taken by the caller."""
    name, ov, tid, u_min, settle, donor = args
    m = make_model(name, ov)
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 78, tid])))
    gd = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 78, donor])))
    u, cls, segs = v14_schedule(g, u_min, settle)
    ud = v14_schedule(gd, u_min, settle)[0]
    s = m.setup(tid)
    rec = {}
    st = m.trajectory(s, u, substeps=8, record=rec)
    x = m.readout_target(st, s)                              # frame f = tick f - 1
    step = np.linalg.norm(np.diff(x, axis=0), axis=-1).max(-1)
    out = {"tid": tid, "cls": cls, "step": step.tolist(), "walls": sum(e[1] == "wall" for e in rec.get("events", [])),
           "contact": len(rec.get("contact_ticks", [])), "params": s.params, "pos": {}, "resp": {}}
    for H in (8, 16):
        for s0 in STARTS:
            if s0+H > HORIZON:
                continue
            f0 = s0+1
            dpos = np.linalg.norm(x[f0+H]-x[f0], axis=-1).tolist()          # per body
            uu = u.copy(); uu[s0:] = ud[s0:]
            alt = m.advance(st[f0], uu, s, s0, H, substeps=8)
            dres = np.linalg.norm(m.readout_target(alt[-1:], s)[0]-x[f0+H], axis=-1).tolist()
            out["pos"][f"{H}_{s0}"] = dpos; out["resp"][f"{H}_{s0}"] = dres
    return out


LENGTHS = (1, 2, 3, 4, 6, 8, 12, 16)


def unit_job_ov(args):
    """(name, overrides, corner, L, n, seed) → [n] responses at |u| = 0.5 on the corner (isolated push, all 16 after)."""
    name, ov, corner, L, n, seed = args
    m = make_model(name, ov)
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 77, seed])))
    out = []
    for i in range(n):
        over = {c: tail_value(m.COEFS[c], side, float(g.random())) for c, side in corner.items()}
        st = m.setup(DRY_RUN+i, params=over)
        th = g.uniform(0., 2*math.pi)
        q0 = m.start(st, substeps=SCAN_SUBSTEPS)[1]
        out.append(response(m, st, q0, L, .5*np.array([math.cos(th), math.sin(th)]))[0])
    return out


def settle_job(args):
    """(name, overrides, tid, L, amp) → (time of the response peak after the push end, response at 1..16 ticks after the end):
    isolated push of length L, |u| = amp, random direction, training coefficients."""
    name, ov, tid, L, amp = args
    m = make_model(name, ov)
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 79, tid])))
    th = g.uniform(0., 2*math.pi)
    st = m.setup(tid)
    q0 = m.start(st, substeps=SCAN_SUBSTEPS)[1]
    _, _, _, d = response(m, st, q0, L, amp*np.array([math.cos(th), math.sin(th)]), after=32)
    after = d[L:]                                           # index 0 = push end
    return int(np.argmax(after)), after.tolist(), st.params


def settle_internal_job(args):
    """(name, tid, L, amp) → (time of the peak after the push end, series) of the spring-length response |l_push - l_free| (max
    over springs). Free-floating multi-body scenes: a push also moves and spins the whole chain, so the plain response keeps
    growing; the spring lengths carry only the vibration. Same draws as settle_job for the same tid."""
    name, tid, L, amp = args
    m = make_model(name, None)
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 79, tid])))
    th = g.uniform(0., 2*math.pi)
    st = m.setup(tid)
    q0 = m.start(st, substeps=SCAN_SUBSTEPS)[1]
    u = np.zeros((HORIZON, 2)); u[:L] = amp*np.array([math.cos(th), math.sin(th)])
    a = m.advance(q0, u, st, 0, L+32, substeps=SCAN_SUBSTEPS); b = m.advance(q0, 0*u, st, 0, L+32, substeps=SCAN_SUBSTEPS)
    xa = readout(m, a, st); xb = readout(m, b, st)
    ed = st.geometry["edges"]
    la = np.stack([np.linalg.norm(xa[:, j]-xa[:, i], axis=-1) for i, j in ed], -1)
    lb = np.stack([np.linalg.norm(xb[:, j]-xb[:, i], axis=-1) for i, j in ed], -1)
    d = np.abs(la-lb).max(-1)[L:]                                    # index 0 = push end (advance returns the start state first)
    return int(np.argmax(d)), d.tolist()

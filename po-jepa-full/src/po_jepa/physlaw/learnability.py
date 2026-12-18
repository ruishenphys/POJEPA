"""Data spec v1.4 shared core: learnability checks for every system (weakest parameter corner, every action segment, exam
windows, response and settle times, single-tick displacement).

Spec: project folder `unified-plan/physics-dataset/2026-12-17_physics-dataset-spec-v14-draft.md` §1–3. Jerry 2026-12-17: the
weakest push must still be learnable (11:10 UTC); judge the consequence, not the duration (11:26 UTC); rest after a random push
(11:01 UTC); data and exam aligned on 10 sigma (11:24 UTC, prereg §14).

Criteria (sigma = readout error per coordinate in px, a parameter everywhere; the development value is 2.3 until measured):
  segment   for one non-zero action segment [a, b): remove it (zero on [a, b), every other action unchanged) and take the largest
            readout difference between the two branches over ticks a+1 .. b+after (after = 16), in px (several bodies: the
            largest body difference). Learnable <=> peak >= k sigma (k = 3). Required: >= 90 % per protocol class and push
            length, on the weakest parameter corner.
  exam      prereg §14.2: position question m_w = ||y_{s+H} - y_s|| (end-point displacement), response question
            m_w = ||y_{s+H}(u') - y_{s+H}(u)|| (end-point true response, donor u' from the action bank by the §12.2 allocation,
            only on §12.2-eligible windows); a window counts <=> m_w >= K sigma (K = 10). Design target: >= 90 % per cell
            (scene x question x H, H = 8 at starts 32..56, H = 16 at 32/38/44).
  floor     calibrate_u_min: on the weakest corner, from states of real trajectories, an isolated push of length L (then zero for
            `after` ticks) against no push; the smallest magnitude whose peak passes k sigma for a share `target` of draws.
            A length whose floor exceeds u_hi (0.5) is dropped (None).

Interface for every system (shared by the V14 threads). A system plugs in through SceneModel:
  step(q [N,d], u [N,2], P {name: [N]}) -> q [N,d]     one tick, batched over N trajectories with per-row coefficients
  positions(q [..., d]) -> [..., K, 2]                 readout positions in px (K bodies)
  draw_params(g, corner) -> {name: float}              corner = None (training distribution) or {name: "lo"/"hi"}
  initial(g, params) -> q0 [d]                         state at tick 0 (pair systems: the caller's pre-run already applied)
  corner: {name: "lo"/"hi"}                            the weakest parameter corner of the system (set by the system's thread)
  action_dims: 2 (default, planar action) or 1         1 = one-dimensional action on u_x (pendulum torque, u_y = 0)
Trajectories are passed as P (stacked dict), X [N, H+1, d] (states at ticks 0..H) and U [N, H, 2]. Nothing here generates data
for the dataset; it only measures. Every function is deterministic given its generator.
"""
from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from . import schedule as S

SIGMA_PX = 1.21       # readout error sigma, 256 px canvas (V-JEPA 2.1 probe, 2026-12-17: slow pendulum 1.21, double well 1.08;
                      # one value for all scenes, the larger one; handoff 2026-12-17_encoder-min-shift.md). 2.3 before (provisional).
READ_CAP_PX = 48.     # DG6: largest per-tick displacement the readout was shown to read (pendulum 4-48 px flat, worse from 64)
SEG_K = 3.            # segment line: k sigma
EXAM_K = 10.          # exam line: K sigma (prereg §14.2)
SHARE = .9            # required share of exam windows per cell
SEG_SHARE = 1.        # every action segment must be visible (Jerry 2026-12-17 14:18 UTC hard rule; 0.9 before)
AFTER = 16            # ticks after the segment end inside the segment window
CORNER_EDGE = 0.      # weakest corner: the end point of each weakening coefficient's range (0.1, the worst 10 % tail, before
                      # the 14:18 UTC hard rule; visibility audit section 2 item 1)
CAL_TARGET = 1.       # calibration: every sampled push reaches the line (0.95 before)
CAL_MARGIN = 1.2      # calibrated floor x 1.2 (audit: 1.1-1.2; 1.2 self-chosen), then rounded up to 0.01
RECHECK_STEP = 1.1    # recheck: a length with a failing segment gets its floor x 1.1 (or is dropped above u_hi)
EXAM_CELLS = ((8, S.STARTS), (16, (32, 38, 44)))
DONOR_MIN = .40       # §12.2: mean per-tick ||u' - u|| >= 0.40 over the predicted ticks (0.10 before Jerry 2026-12-17 13:29 UTC, prereg §14.8)
ELIG_TICKS, ELIG_SUM = 8, 1.2   # §12.2: context non-zero ticks >= 8 and sum of context action norms >= 1.2


@dataclass(frozen=True)
class SceneModel:
    name: str
    step: Callable
    positions: Callable
    draw_params: Callable
    initial: Callable
    corner: dict
    action_dims: int = 2      # 1: one-dimensional action u = (+-|u|, 0) (pendulum torque); calibration and settle draws follow it


def directions(model: SceneModel, th: np.ndarray) -> np.ndarray:
    """Unit action directions [n, 2] from angles th [n] (uniform on the circle): (cos th, sin th); for a one-dimensional action
    (model.action_dims = 1) the sign of cos th on u_x, i.e. +-1 with probability 1/2 each, u_y = 0 (same random consumption)."""
    if model.action_dims == 1:
        return np.stack((np.where(np.cos(th) >= 0., 1., -1.), np.zeros_like(th)), -1)
    return np.stack((np.cos(th), np.sin(th)), -1)


def rng(*entropy) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(e) for e in entropy])))


def draw_box(ranges: dict, combos, g: np.random.Generator, corner: dict | None = None, edge: float = CORNER_EDGE) -> dict:
    """Coefficients from a PRAND-style box: ranges {name: (lo, hi, log)}, combos = held-out corner pairs ((name, "hi"/"lo"),
    (name, side)) rejected as in variants (quartiles of the sampling scale). corner: {name: "lo"/"hi"} restricts those
    coefficients to the lowest / highest `edge` of their sampling scale (the weakest corner); combos still apply."""
    names = tuple(ranges)
    corner = corner or {}
    for n in corner:
        if n not in ranges or corner[n] not in ("lo", "hi"):
            raise ValueError(f"bad corner entry {n}: {corner[n]}")
    for _ in range(10000):
        q = g.random(len(names))
        for n, side in corner.items():
            i = names.index(n)
            q[i] = q[i]*edge if side == "lo" else 1.-q[i]*edge
        if not any(all((q[names.index(n)] >= .75) if s == "hi" else (q[names.index(n)] < .25) for n, s in c) for c in combos):
            break
    else:
        raise ValueError("the corner lies inside a held-out combination")
    out = {}
    for n, x in zip(names, q):
        lo, hi, log = ranges[n]
        out[n] = float(math.exp(math.log(lo)+(math.log(hi)-math.log(lo))*x)) if log else float(lo+(hi-lo)*x)
    return out


def stack(plist) -> dict:
    return {k: np.array([p[k] for p in plist], dtype=float) for k in plist[0]}


def sub(P: dict, idx) -> dict:
    return {k: v[idx] for k, v in P.items()}


def rollout(model: SceneModel, q0: np.ndarray, U: np.ndarray, P: dict) -> np.ndarray:
    """q0 [N,d], U [N,T,2] -> states [N, T+1, d]."""
    out = [q0]; q = q0
    for t in range(U.shape[1]):
        q = model.step(q, U[:, t], P); out.append(q)
    return np.stack(out, 1)


RETRY_TAG = 7919      # entropy marker of a regenerated trajectory (acceptance retries): [*entropy, RETRY_TAG, attempt]


def retry_entropy(entropy, attempt: int) -> list:
    """Entropy of attempt `attempt` of a trajectory whose first attempt uses `entropy` (a list, e.g. [seed, i, stream]):
    attempt 0 = the entropy itself (an accepted first attempt is bit-identical to generation without acceptance), attempt
    a >= 1 = [*entropy, RETRY_TAG, a]. Generators apply it to every stream of the trajectory (coefficients, initial state,
    actions), so a rejected trajectory is replaced as a whole and the actions stay open loop."""
    e = [int(x) for x in entropy]
    return e if attempt == 0 else e+[RETRY_TAG, int(attempt)]


def rng_retry(attempt: int, *entropy) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(retry_entropy(entropy, attempt))))


def trajectories(model: SceneModel, n: int, version: str = "v14", corner: dict | None = None, seed: int = 0,
                 schedule_system: str | None = None, horizon: int = S.HORIZON, classes=None, attempts=None,
                 ids=None) -> dict:
    """n check trajectories: coefficients (training box or the corner), initial state, v1.x schedule, rollout. Entropy
    [seed, i, stream] with streams 16 (coefficients), 0 (initial), 1 (actions), as the generators. classes: force a class per
    trajectory (sequence) or None. attempts: per-trajectory acceptance attempt (retry_entropy; None = all 0). ids: trajectory
    indices i (default 0..n-1). -> {"P", "X", "U", "sched"}."""
    plist, q0, sched = [], [], []
    system = schedule_system or model.name
    ids = range(n) if ids is None else [int(x) for x in ids]
    for k, i in enumerate(ids):
        a = 0 if attempts is None else int(attempts[k])
        p = model.draw_params(rng_retry(a, seed, i, 16), corner)
        plist.append(p)
        q0.append(model.initial(rng_retry(a, seed, i, 0), p))
        sched.append(S.generate(system, rng_retry(a, seed, i, 1), horizon, None if classes is None else classes[k],
                                version=version))
    P = stack(plist)
    U = np.stack([s.u for s in sched])
    X = rollout(model, np.stack(q0), U, P)
    return {"P": P, "X": X, "U": U, "sched": sched}


def _diff_px(model, qa, qb) -> np.ndarray:
    """Largest body readout difference [N] (px)."""
    return np.linalg.norm(model.positions(qa)-model.positions(qb), axis=-1).max(-1)


# ———————————————————— every action segment ————————————————————
def segments_of(sched_list, U: np.ndarray) -> list:
    """Non-zero action segments (traj, start, end, natural_end, phase, cls) of a batch; D drive ticks are skipped (no floor rule)."""
    rows = []
    for i, sc in enumerate(sched_list):
        if sc.cls == "D":
            continue
        for s in sc.segments:
            if s.end > s.start and any(s.value):
                rows.append((i, s.start, s.end, s.natural_end, s.phase, sc.cls))
    return rows


def segment_effects(model: SceneModel, P: dict, X: np.ndarray, U: np.ndarray, rows, after: int = AFTER,
                    batch: int = 4096) -> dict:
    """For every segment row (traj, start, end, ...): counterfactual without that segment (zero on [start, end), all other
    actions as recorded), peak readout difference over ticks start+1 .. min(end+after, H). -> arrays traj, start, end, L, peak
    (px), full (the whole window end+after lies inside the horizon and the segment was not cut)."""
    H = U.shape[1]
    tr = np.array([r[0] for r in rows], int); a = np.array([r[1] for r in rows], int); b = np.array([r[2] for r in rows], int)
    stop = np.minimum(b+after, H)
    peak = np.zeros(len(rows))
    for lo in range(0, len(rows), batch):
        sl = slice(lo, lo+batch)
        i, s0, s1, st = tr[sl], a[sl], b[sl], stop[sl]
        Ps = sub(P, i)
        q = X[i, s0].copy()
        best = np.zeros(len(i))
        for k in range(int((st-s0).max())):
            t = s0+k
            live = t < st
            tt = np.minimum(t, H-1)
            u = U[i, tt].copy()
            u[(t >= s0) & (t < s1)] = 0.
            q = model.step(q, u, Ps)
            d = _diff_px(model, X[i, np.minimum(t+1, H)], q)
            best = np.where(live, np.maximum(best, d), best)
        peak[sl] = best
    return {"traj": tr, "start": a, "end": b, "L": b-a, "peak": peak,
            "full": b+after <= H,                       # a segment cut at the horizon ends at H, so it is never full
            "phase": np.array([r[4] for r in rows]), "cls": np.array([r[5] for r in rows])}


def _len_bin(L) -> str:
    return "1" if L == 1 else "2" if L == 2 else "3-4" if L <= 4 else "5-8" if L <= 8 else "9-16" if L <= 16 else "17+"


def segment_check(eff: dict, sigma: float, k: float = SEG_K, share: float = SEG_SHARE) -> dict:
    """Pass shares of the segment line peak >= k sigma: over full-window segments (primary), per class, per class x exact length
    (by_class_length, "B/3") and per class x length bin (by_class_length_bin, "B/3-4"); a cell with >= 30 segments is judged
    (exact lengths too, so one failing length cannot hide inside its bin: Codex V14-core P2), smaller cells are reported but not
    judged. Cut / short-window segments reported apart. With share = 1 (the hard rule) the verdict needs every full-window
    segment to pass, whatever the cell size; failing full-window segments are listed under "failing" (indices into eff),
    their count per class/length under "failing_by_class_length", and the cut ones counted under "n_cut_fail"."""
    ok = eff["peak"] >= k*sigma
    full = eff["full"]
    out = {"sigma": sigma, "line_px": k*sigma, "n_full": int(full.sum()), "n_cut": int((~full).sum()),
           "pass_full": float(ok[full].mean()) if full.any() else float("nan"),
           "pass_cut": float(ok[~full].mean()) if (~full).any() else float("nan"), "by_class": {}, "by_class_length": {},
           "by_class_length_bin": {},
           "peak_p10_px": float(np.percentile(eff["peak"][full], 10)) if full.any() else float("nan")}
    worst = (1., None)
    bins = np.array([_len_bin(x) for x in eff["L"]])
    for c in sorted(set(eff["cls"])):
        m = full & (eff["cls"] == c)
        if m.any():
            out["by_class"][c] = {"n": int(m.sum()), "pass": float(ok[m].mean())}
        cells = [("by_class_length", str(L), m & (eff["L"] == L)) for L in sorted(set(eff["L"][m].tolist()))]
        cells += [("by_class_length_bin", lb, m & (bins == lb)) for lb in ("1", "2", "3-4", "5-8", "9-16", "17+")]
        for key, lb, mm in cells:
            if mm.sum():
                r = float(ok[mm].mean())
                out[key][f"{c}/{lb}"] = {"n": int(mm.sum()), "pass": r}
                if mm.sum() >= 30 and r < worst[0]:
                    worst = (r, f"{c}/{lb}")
    out["worst_cell"] = {"cell": worst[1], "pass": worst[0]}
    bad = np.flatnonzero(full & ~ok)
    out["failing"] = bad.tolist()
    out["n_full_fail"] = int(bad.size); out["n_cut_fail"] = int((~full & ~ok).sum())
    out["failing_by_class_length"] = {}
    for j in bad:
        key = f"{eff['cls'][j]}/{int(eff['L'][j])}"
        out["failing_by_class_length"][key] = out["failing_by_class_length"].get(key, 0)+1
    out["verdict"] = bool(worst[0] >= share and (out["pass_full"] >= share if full.any() else False))   # share 1: no failure
    return out


# ———————————————————— floor calibration ————————————————————
def calibrate_u_min(model: SceneModel, lengths, sigma, k: float = SEG_K, target: float = CAL_TARGET, n: int = 1000,
                    after: int = AFTER, u_hi: float = .5, seed: int = 77, corner: dict | None = "weakest",
                    version: str = "v13", schedule_system: str | None = None, iters: int = 11, checks: int = 4,
                    margin: float = CAL_MARGIN) -> dict:
    """Amplitude floor per push length. Draws n (state, coefficients, direction) triples: coefficients on the weakest corner
    (model.corner; corner=None: training box), states = a random tick 8..56 of a corner trajectory under the `version`
    schedule (realistic states), direction uniform. For each L: isolated push of magnitude r for L ticks, then zero for
    `after` ticks, against zero throughout; peak readout difference; bisection on r for the smallest r with
    share(peak >= k sigma) >= target (default 1: every draw; the 14:18 UTC hard rule), rounded up to 0.01 ("_raw"); the
    floor is that x margin (default 1.2), rounded up to 0.01. sigma: one value or a sequence (bisected together).
    -> {L: floor, or None if u_hi does not reach the target or the floor x margin exceeds u_hi, "_raw": {L: floor before
    the margin}, "_share_at_u_hi": {L: share}, "_nonmonotone": {L: [failing magnitudes]}}; for a sequence of sigmas,
    {sigma: that dict}.
    The bisection assumes the share rises with the magnitude; this is checked afterwards (Codex V14-core P2) at the floor and
    `checks` evenly spaced magnitudes up to u_hi: if any of them misses the target, the floor moves up to the next checked
    magnitude above the highest failing one, and the failing magnitudes are listed under "_nonmonotone"."""
    sigmas = [float(sigma)] if np.isscalar(sigma) else [float(x) for x in sigma]
    corner = model.corner if corner == "weakest" else corner
    R = trajectories(model, n, version=version, corner=corner, seed=seed, schedule_system=schedule_system)
    g = rng(seed, 99)
    t0 = g.integers(8, 57, n)
    q0 = R["X"][np.arange(n), t0]
    th = g.uniform(0., 2*math.pi, n)
    e = directions(model, th)
    lengths = sorted(set(int(L) for L in lengths))
    nl, ns = len(lengths), len(sigmas)
    reps = ns*nl
    Lrep = np.tile(np.repeat(np.array(lengths), n), ns)
    line = np.repeat(k*np.array(sigmas), nl*n)
    P = {kk: np.tile(v, reps) for kk, v in R["P"].items()}
    Q0 = np.tile(q0, (reps, 1)); E = np.tile(e, (reps, 1))
    T = max(lengths)+after

    def share(r):                     # r [ns, nl] magnitudes -> share [ns, nl]
        rr = np.repeat(r.ravel(), n)[:, None]*E
        qa, qb = Q0.copy(), Q0.copy()
        best = np.zeros(len(Q0))
        zero = np.zeros_like(rr)
        for t in range(T):
            u = np.where((t < Lrep)[:, None], rr, 0.)
            live = t < Lrep+after
            qa = model.step(qa, u, P); qb = model.step(qb, zero, P)
            best = np.where(live, np.maximum(best, _diff_px(model, qa, qb)), best)
        return (best >= line).reshape(ns, nl, n).mean(-1)

    at_hi = share(np.full((ns, nl), u_hi))
    lo, hi = np.zeros((ns, nl)), np.full((ns, nl), u_hi)
    for _ in range(iters):
        mid = (lo+hi)/2
        ok = share(mid) >= target
        hi = np.where(ok, mid, hi); lo = np.where(ok, lo, mid)
    floor = np.minimum(u_hi, np.ceil(hi*100-1e-9)/100)
    grid = [floor+(u_hi-floor)*c/checks for c in range(checks+1)]           # floor .. u_hi; u_hi itself checked above
    fails = np.stack([share(r) < target for r in grid[:-1]]+[at_hi < target], -1)      # [ns, nl, checks+1]
    res = {}
    for a, sg in enumerate(sigmas):
        out, bad = {}, {}
        for j, L in enumerate(lengths):
            if at_hi[a, j] < target:
                out[L] = None
                continue
            f = np.flatnonzero(fails[a, j])
            out[L] = float(floor[a, j])
            if f.size:
                bad[L] = [float(grid[c][a, j]) for c in f]
                out[L] = float(min(u_hi, math.ceil(grid[f[-1]+1][a, j]*100-1e-9)/100))
        out["_raw"] = {L: out[L] for L in lengths}
        for L in lengths:
            if out[L] is not None:
                f = math.ceil(out[L]*margin*100-1e-9)/100
                out[L] = None if f > u_hi+1e-12 else float(f)
        out["_share_at_u_hi"] = {L: float(at_hi[a, j]) for j, L in enumerate(lengths)}
        out["_nonmonotone"] = bad
        res[sg] = out
    # the returned (rounded, margin) floor itself must reach the target (Codex V14-core 4c9d71b P2: rounding can land in a
    # dead zone of a non-monotone response): checked; a failing floor steps up by 0.01 and is checked again, None above u_hi
    F = np.array([[np.nan if res[sg][L] is None else res[sg][L] for L in lengths] for sg in sigmas])
    stepped = np.zeros(F.shape, int)
    for _ in range(int(round(u_hi*100))+1):
        live = ~np.isnan(F)
        if not live.any():
            break
        miss = live & (share(np.where(live, F, u_hi)) < target)
        if not miss.any():
            break
        F = np.where(miss, np.round(F+.01, 2), F)
        F = np.where(F > u_hi+1e-12, np.nan, F)
        stepped += miss
    for a, sg in enumerate(sigmas):
        res[sg]["_stepped_up"] = {}
        for j, L in enumerate(lengths):
            if stepped[a, j]:
                res[sg]["_stepped_up"][L] = int(stepped[a, j])
            res[sg][L] = None if np.isnan(F[a, j]) else float(F[a, j])
    return res[sigmas[0]] if np.isscalar(sigma) else res


# ———————————————————— post-generation acceptance (Jerry 2026-12-17 16:03 UTC) ————————————————————
@dataclass(frozen=True)
class AcceptRule:
    """Post-generation acceptance: after simulation every action segment whose window (start .. end + after) lies inside the
    clip must reach k sigma (segment_effects: with / without that segment). A trajectory with a failing segment is discarded
    and regenerated as a whole from retry_entropy (new coefficients, initial state and actions; the protocol class is kept so
    the registered class mix holds), never by swapping the one segment: the actions stay open loop (DG5). Segments cut by
    the clip end are counted only (Jerry 15:22 UTC). exempt: optional callable (model, P_i, X_i, U_i, start, end) -> reason
    str or None for a failing segment (e.g. "wall": a push into a wall); exempt_rejects says whether an exempt failure still
    rejects (default True until Jerry decides; configurable). positions: optional readout override for the check (the
    sandbox judges the pusher itself). Rejection share above max_reject raises the alarm (parameters need revisiting).
    Selection bias (Codex V14-core 23c996f P2): discarding on outcomes keeps the overall distribution within the reject share,
    but a conditional distribution can be distorted much more (e.g. small pushes under weak coefficients). generate_accepted
    therefore also reports reject shares per cell ("seg:": coefficient quartile x |u| bin (thirds of [0, 0.5] and the corner
    tier above 0.5), failing share of the full-window segments, plus the segments discarded with their trajectory; "traj:":
    coefficient quartile, rejected share of the generated trajectories) and raises cell_alarm when a cell with >= min_cell
    members loses more than max_cell_reject of them (an engineering threshold, not a bound on bias or leakage). Neither alarm proves the absence of leakage: DG5 must still be run on the accepted data.
    max_attempts: at most this many generations of one trajectory (first attempt included)."""
    sigma: float = SIGMA_PX
    k: float = SEG_K
    after: int = AFTER
    max_reject: float = .01
    max_cell_reject: float = .05
    min_cell: int = 50
    max_attempts: int = 50
    exempt: Callable | None = None
    exempt_rejects: bool = True
    positions: Callable | None = None


def failing_segments(model: SceneModel, R: dict, rule: AcceptRule = AcceptRule()) -> dict:
    """Per trajectory of R: failing full-window segments (start, end, peak px, exempt reason or None), count of cut segments
    below the line, and the verdict (rejected or not). -> {"rejected": bool [N], "fail": list of lists, "n_cut_fail": [N],
    "n_full": int, "n_cut": int, "seg": full-window segments {"traj", "L", "cls", "u" (|u| at the start), "ok"}}."""
    import dataclasses
    m = dataclasses.replace(model, positions=rule.positions) if rule.positions is not None else model
    N = len(R["X"])
    rows = segments_of(R["sched"], R["U"])
    fail = [[] for _ in range(N)]
    cut_fail = np.zeros(N, int)
    n_full = n_cut = 0
    seg = {"traj": np.zeros(0, int), "L": np.zeros(0, int), "cls": np.zeros(0, str), "u": np.zeros(0), "ok": np.zeros(0, bool)}
    if rows:
        eff = segment_effects(m, R["P"], R["X"], R["U"], rows, after=rule.after)
        ok = eff["peak"] >= rule.k*rule.sigma
        n_full, n_cut = int(eff["full"].sum()), int((~eff["full"]).sum())
        for j in np.flatnonzero(~ok):
            i = int(eff["traj"][j])
            if not eff["full"][j]:
                cut_fail[i] += 1
                continue
            a, b = int(eff["start"][j]), int(eff["end"][j])
            why = None if rule.exempt is None else rule.exempt(m, sub(R["P"], [i]), R["X"][i], R["U"][i], a, b)
            fail[i].append((a, b, float(eff["peak"][j]), why))
        f = eff["full"]
        seg = {"traj": eff["traj"][f], "L": eff["L"][f], "cls": eff["cls"][f], "ok": ok[f],
               "u": np.linalg.norm(R["U"][eff["traj"][f], eff["start"][f]], axis=-1)}
    rejected = np.array([any(w is None or rule.exempt_rejects for *_, w in f) for f in fail], bool)
    return {"rejected": rejected, "fail": fail, "n_cut_fail": cut_fail, "n_full": n_full, "n_cut": n_cut, "seg": seg}


def generate_accepted(model: SceneModel, n: int, rule: AcceptRule = AcceptRule(), seed: int = 0, version: str = "v14",
                      corner: dict | None = None, schedule_system: str | None = None, horizon: int = S.HORIZON,
                      classes=None) -> dict:
    """trajectories() with post-generation acceptance: rejected trajectories are regenerated as a whole (attempt + 1,
    retry_entropy; same protocol class) until accepted; more than rule.max_attempts attempts for one trajectory raises.
    -> trajectories() dict plus "attempt" [N] (accepted attempt per trajectory) and "acceptance": generated, rejected,
    reject_share (rejected / generated), alarm (reject_share > max_reject), per class rejections, failing-segment counts by
    class / length, exempt reasons, cut failures (counted only), first-attempt rejected trajectory ids."""
    system = schedule_system or model.name
    first = trajectories(model, n, version, corner, seed, system, horizon, classes)
    cls = [s.cls for s in first["sched"]]
    attempt = np.zeros(n, int)
    R = first                                                   # updated in place by the retries
    gen, rej = n, 0
    by_cls, by_len, reasons = {}, {}, {}
    cut_fail = 0
    first_rejected = None
    todo = np.arange(n)
    batch = first
    names = sorted(first["P"])
    edges = {c: np.quantile(first["P"][c], (.25, .5, .75)) for c in names}       # quartiles of the first attempt
    U_EDGES = (1/6, 2/6, .5+1e-9)          # |u| bins: thirds of [0, 0.5] (u1-u3) and the corner tier above 0.5 (u4, Codex cd93838 P3)
    cell_gen, cell_fail, cell_drop, tq_gen, tq_rej = {}, {}, {}, {}, {}
    while True:
        chk = failing_segments(model, batch, rule)
        sg = chk["seg"]
        ub = np.digitize(sg["u"], U_EDGES)
        dropped = chk["rejected"][sg["traj"]]                                      # segments discarded with their trajectory
        for c in names:
            qt = np.digitize(batch["P"][c], edges[c])                              # per trajectory of the batch
            for q in range(4):
                key = f"{c}/q{q+1}"
                tq_gen[key] = tq_gen.get(key, 0)+int((qt == q).sum())
                tq_rej[key] = tq_rej.get(key, 0)+int(((qt == q) & chk["rejected"]).sum())
            qs = qt[sg["traj"]]
            for q in range(4):
                for b in range(len(U_EDGES)+1):
                    m = (qs == q) & (ub == b)
                    key = f"{c}/q{q+1}/u{b+1}"
                    cell_gen[key] = cell_gen.get(key, 0)+int(m.sum())
                    cell_fail[key] = cell_fail.get(key, 0)+int((m & ~sg["ok"]).sum())
                    cell_drop[key] = cell_drop.get(key, 0)+int((m & dropped).sum())
        cut_fail += int(chk["n_cut_fail"].sum())
        bad = np.flatnonzero(chk["rejected"])
        for k in bad:
            i = int(todo[k])
            by_cls[cls[i]] = by_cls.get(cls[i], 0)+1
            for a, b, _, why in chk["fail"][k]:
                key = f"{cls[i]}/{b-a}"
                by_len[key] = by_len.get(key, 0)+1
                if why is not None:
                    reasons[why] = reasons.get(why, 0)+1
        if first_rejected is None:
            first_rejected = [int(todo[k]) for k in bad]
        if batch is not first:                                  # write the regenerated trajectories back
            for key in ("X", "U"):
                R[key][todo] = batch[key]
            for kk in R["P"]:
                R["P"][kk][todo] = batch["P"][kk]
            for k, i in enumerate(todo):
                R["sched"][i] = batch["sched"][k]
        rej += len(bad)
        if not len(bad):
            break
        todo = todo[bad]
        attempt[todo] += 1
        if attempt.max() >= rule.max_attempts:                 # attempt a is generation a + 1
            raise RuntimeError(f"{system}: a trajectory was rejected {rule.max_attempts} times; the parameters need revisiting")
        gen += len(todo)
        batch = trajectories(model, len(todo), version, corner, seed, system, horizon, [cls[i] for i in todo],
                             attempts=attempt[todo], ids=todo)
    share = rej/gen
    R["attempt"] = attempt
    R["acceptance"] = {"n": n, "generated": gen, "rejected": rej, "reject_share": share, "alarm": bool(share > rule.max_reject),
                       "max_reject": rule.max_reject, "rejected_by_class": by_cls, "failing_by_class_length": by_len,
                       "exempt_reasons": reasons, "exempt_rejects": rule.exempt_rejects, "cut_fail_counted": cut_fail,
                       "first_attempt_rejected_ids": first_rejected, "sigma": rule.sigma, "line_px": rule.k*rule.sigma}
    cells = {k: {"segments": g, "failing": cell_fail[k], "share": cell_fail[k]/g, "discarded": cell_drop[k],
                 "discard_share": cell_drop[k]/g} for k, g in cell_gen.items() if g}
    tcells = {k: {"generated": g, "rejected": tq_rej[k], "share": tq_rej[k]/g} for k, g in tq_gen.items() if g}
    judged = {**{"seg:"+k: v["share"] for k, v in cells.items() if v["segments"] >= rule.min_cell},
              **{"traj:"+k: v["share"] for k, v in tcells.items() if v["generated"] >= rule.min_cell}}
    worst = max(judged.items(), key=lambda kv: kv[1]) if judged else (None, 0.)
    R["acceptance"].update({
        "cells_coef_quartile_x_u_bin": cells, "u_bin_edges": [0.]+[float(x) for x in U_EDGES[:2]]+[.5, math.sqrt(.5)],
        "traj_reject_by_coef_quartile": tcells,
        "worst_cell": {"cell": worst[0], "share": worst[1]}, "max_cell_reject": rule.max_cell_reject,
        "cell_alarm": bool(worst[1] > rule.max_cell_reject),
        "note": "no alarm does not prove the absence of leakage: run DG5 on the accepted data"})
    return R


# ———————————————————— exam windows (prereg §12.2, §14.2) ————————————————————
def action_bank(system: str, n: int = 1000, seed: int = 13000, version: str = "v14") -> np.ndarray:
    """Intervention bank: n full-length schedules in the registered class proportions (stratified), its own seeds. -> U [n,H,2]."""
    w = S.schedule_of(system, version).weights
    counts = np.floor(np.array(w)*n).astype(int)
    counts[int(np.argmax(w))] += n-counts.sum()
    U, j = [], 0
    for c, m in zip(S.CLASSES, counts):
        for _ in range(m):
            U.append(S.generate(system, rng(seed, j, 1), cls=c, version=version).u); j += 1
    return np.stack(U)


def eligible(u: np.ndarray, s: int) -> bool:
    ctx = u[s-S.CONTEXT:s]
    nrm = np.linalg.norm(ctx, axis=-1)
    return bool((nrm > 0).sum() >= ELIG_TICKS and nrm.sum() >= ELIG_SUM)


def donor(u: np.ndarray, bank: np.ndarray, traj: int, s: int, H: int, seed: int = 20261217) -> int | None:
    """§12.2 allocation: a fixed-seed order of the bank per (trajectory, start, H); the first whose mean per-tick ||u' - u|| over
    the H predicted ticks is >= DONOR_MIN (0.40). None if no bank sequence qualifies."""
    order = rng(seed, traj, s, H).permutation(len(bank))
    d = np.linalg.norm(bank[order, s:s+H]-u[None, s:s+H], axis=-1).mean(1)
    hit = np.flatnonzero(d >= DONOR_MIN)
    return int(order[hit[0]]) if hit.size else None


BODIES = ("rms", "stack", "max")   # several bodies: per-body RMS (four-systems prereg card 2, recommended) / stacked / largest


def body_norm(d: np.ndarray, bodies: str = "rms") -> np.ndarray:
    """d [..., K, 2] readout differences -> [...] px. rms = sqrt(mean_k ||d_k||^2); stack = ||d|| over all coordinates;
    max = max_k ||d_k||. One body: all three are ||d_0||."""
    n = np.linalg.norm(d, axis=-1)
    if bodies == "rms":
        return np.sqrt((n**2).mean(-1))
    if bodies == "stack":
        return np.sqrt((n**2).sum(-1))
    if bodies == "max":
        return n.max(-1)
    raise ValueError(bodies)


def exam_windows(model: SceneModel, R: dict, bank: np.ndarray, sigma: float, K: float = EXAM_K, share: float = SHARE,
                 bodies: str = "rms") -> dict:
    """Shares of exam windows with m_w >= K sigma, per cell QA1/H8, QA1/H16, QA2/H8, QA2/H16 (QA2 on eligible windows with a
    donor), with the per-class breakdown and the m_w quantiles. bank: the intervention bank of the window's (system, visible
    group) (four-systems prereg; action_bank(...) per group). Several bodies: body_norm(bodies) (pending Jerry's card)."""
    P, X, U = R["P"], R["X"], R["U"]
    cls = np.array([sc.cls for sc in R["sched"]])
    N = len(X)
    pos = model.positions(X)                                          # [N, H+1, K, 2]
    out = {"sigma": sigma, "line_px": K*sigma, "bodies": bodies}
    for H, starts in EXAM_CELLS:
        m = np.stack([body_norm(pos[:, s+H]-pos[:, s], bodies) for s in starts], 1)
        c = np.repeat(cls[:, None], len(starts), 1)
        out[f"QA1/H{H}"] = _cell(m.ravel(), c.ravel(), K*sigma, share)
        rows = [(i, s, donor(U[i], bank, i, s, H)) for i in range(N) for s in starts if eligible(U[i], s)]
        rows = [r for r in rows if r[2] is not None]
        if not rows:
            out[f"QA2/H{H}"] = {"n": 0}
            continue
        i = np.array([r[0] for r in rows]); st = np.array([r[1] for r in rows]); dk = np.array([r[2] for r in rows])
        Ps = sub(P, i)
        qa, qb = X[i, st].copy(), X[i, st].copy()
        for k in range(H):
            qa = model.step(qa, U[i, st+k], Ps); qb = model.step(qb, bank[dk, st+k], Ps)
        resp = body_norm(model.positions(qa)-model.positions(qb), bodies)
        out[f"QA2/H{H}"] = _cell(resp, cls[i], K*sigma, share)
        out[f"QA2/H{H}"]["eligible_share"] = len(rows)/(N*len(starts))
    out["verdict"] = bool(all(out[c].get("pass", 0.) >= share for c in ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")))
    return out


def _cell(m, cls, line, share) -> dict:
    ok = m >= line
    return {"n": int(len(m)), "pass": float(ok.mean()), "meets_target": bool(ok.mean() >= share),
            "m_px_p10_p50_p90": [float(x) for x in np.percentile(m, (10, 50, 90))],
            "by_class": {c: float(ok[cls == c].mean()) for c in S.CLASSES if (cls == c).any()}}


# ———————————————————— response timing ————————————————————
def settle_times(model: SceneModel, R: dict, sigma: float, lengths=(1, 2, 4, 8, 16), magnitude: float = .35, n: int = 1000,
                 horizon: int = 48, seed: int = 78) -> dict:
    """Isolated push (magnitude, uniform direction, length L) from states of R at a random tick 8..40, then zero; against no
    push. t_peak = ticks after the push end to the largest difference (within `horizon`); t_first_peak = ticks after the push end
    to the first local maximum of the difference (the response has unfolded once: oscillators); t_settle = ticks after the push end until the difference
    stays below sigma (censored at `horizon`; a push that moves the system to another basin never settles); t_unfold = ticks
    after the push end until the difference stops changing (< sigma per tick on two consecutive ticks: the response has fully
    unfolded, wherever it ended). Percentiles 50/75/90 over all draws and per L."""
    g = rng(seed, 1)
    N = len(R["X"])
    i = g.integers(0, N, n); t0 = g.integers(8, 41, n)
    th = g.uniform(0, 2*math.pi, n); L = np.array(lengths)[g.integers(0, len(lengths), n)]
    u0 = magnitude*directions(model, th)
    P = sub(R["P"], i)
    qa, qb = R["X"][i, t0].copy(), R["X"][i, t0].copy()
    d = []
    for t in range(int(L.max())+horizon):
        u = np.where((t < L)[:, None], u0, 0.)
        qa = model.step(qa, u, P); qb = model.step(qb, np.zeros_like(u), P)
        d.append(_diff_px(model, qa, qb))
    D = np.stack(d, 1)                                    # D[:, t] = difference after tick t (push ends after tick L-1)
    tp, ts, tu, tf = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for m in range(n):
        tail = D[m, L[m]-1:L[m]-1+horizon+1]               # index 0 = push end
        tp[m] = int(np.argmax(tail))
        loc = np.flatnonzero(tail[:-1] >= tail[1:])        # first tick from which the difference stops growing
        tf[m] = int(loc[0]) if loc.size else horizon
        above = np.flatnonzero(tail >= sigma)
        ts[m] = 0 if not above.size else min(int(above[-1])+1, horizon)
        still = np.abs(np.diff(tail)) < sigma              # still[j]: difference changes < sigma from j to j+1
        two = np.flatnonzero(still[:-1] & still[1:])
        tu[m] = int(two[0]) if two.size else horizon
    pct = lambda x: {str(q): float(np.percentile(x, q)) for q in (50, 75, 90)}   # noqa: E731
    return {"sigma": sigma, "magnitude": magnitude, "t_peak": pct(tp), "t_first_peak": pct(tf), "t_settle": pct(ts),
            "t_unfold": pct(tu),
            "t_settle_censored": float((ts >= horizon).mean()), "t_unfold_censored": float((tu >= horizon).mean()),
            "by_L_median": {int(l): {"t_peak": float(np.median(tp[L == l])), "t_first_peak": float(np.median(tf[L == l])),
                                     "t_settle": float(np.median(ts[L == l])),
                                     "t_unfold": float(np.median(tu[L == l]))} for l in lengths}}


# ———————————————————— single-tick displacement (DG6) ————————————————————
def step_displacement(model: SceneModel, R: dict, cap_px: float | None = None) -> dict:
    """DG6 under v1.4: per-tick displacement (largest body) p95 / p99 / max; the line is the measured readable cap (None until the
    encoder measurement thread reports it: reported only)."""
    p = model.positions(R["X"])
    d = np.linalg.norm(np.diff(p, axis=1), axis=-1).max(-1)
    out = {"p95": float(np.percentile(d, 95)), "p99": float(np.percentile(d, 99)), "max": float(d.max()), "cap_px": cap_px}
    if cap_px is not None:
        out["share_over_cap"] = float((d > cap_px).mean())
        out["verdict"] = bool(out["share_over_cap"] <= .01)
    return out

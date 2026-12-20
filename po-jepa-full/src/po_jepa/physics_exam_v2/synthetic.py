"""Synthetic exam data for tests and development plots only (never used for a formal result).

A cell is a set of windows grouped by trajectory: per-window denominators m_w > 0 (a fraction of trajectories may have
no window in the cell) and per-window errors e_w = D * m_w * u_c * v_w with a trajectory effect u_c and a window effect
v_w (both log-normal, mean one), so that the population ratio of sums is close to D. Optional heavy tail: a fraction of
windows has its error multiplied by a factor.
"""
from __future__ import annotations

import numpy as np

from . import stats
from .certify import NULLS_BY_QUANTITY, Predictor, SlotInput, WindowErrors
from . import registry
from .judge import SLOTS, slots_of


def windows(rng, n, per_trajectory, empty_fraction=0., shape=2.):
    """-> (den [W], cluster [W]). per_trajectory windows per non-empty trajectory."""
    keep = rng.random(n) >= empty_fraction
    cluster = np.repeat(np.arange(n)[keep], per_trajectory)
    den = rng.gamma(shape, 1./shape, cluster.size)
    return den, cluster


def errors(rng, den, cluster, n, D, sigma_window=.5, sigma_trajectory=.3, tail_fraction=0., tail_factor=1.):
    """Per-window errors with expected ratio of sums about D."""
    u = rng.lognormal(-sigma_trajectory**2/2, sigma_trajectory, n)
    v = rng.lognormal(-sigma_window**2/2, sigma_window, den.size)
    e = D*den*u[cluster]*v
    if tail_fraction > 0:
        hit = rng.random(den.size) < tail_fraction
        e = np.where(hit, e*tail_factor, e)
    return e


def answer(rng, den, cluster, n, D, seeds=3, seed_spread=.0, reader_noise=.02, **kw):
    """Per-seed R1 and R2 per-trajectory numerators [S, n] for a predictor with ratio about D."""
    e1, e2 = [], []
    for s in range(seeds):
        d = D*(1 + seed_spread*(s - (seeds-1)/2))
        e = errors(rng, den, cluster, n, d, **kw)
        e1.append(stats.cluster_sums(e, cluster, n))
        e2.append(stats.cluster_sums(e*rng.lognormal(0, reader_noise, e.size), cluster, n))
    return np.array(e1), np.array(e2)


DEFAULT_LEVELS = {   # per slot key: SAR D and the D of each null (development numbers, not the real exam)
    "double_well/QA1/T8": dict(sar=.08, N0=1.0, N3=.7, N4=.6, N5=.5),
    "double_well/QA1/T16": dict(sar=.135, N0=1.0, N3=.9, N4=.7, N5=.6),
    "double_well/QA2/T8": dict(sar=.09, N4=.6, N5=.55),
    "double_well/QA2/T16": dict(sar=.12, N4=.65, N5=.6),
    "pendulum/QA1/T8": dict(sar=.06, N0=1.0, N3=.5, N4=.45, N5=.4),
    "pendulum/QA1/T16": dict(sar=.08, N0=1.0, N3=.6, N4=.5, N5=.4),
    "pendulum/QA2/T8": dict(sar=.07, N4=.5, N5=.24),
    "pendulum/QA2/T16": dict(sar=.09, N4=.55, N5=.45),
}


def certification_inputs(seed=0, n=200, levels=None, oracle=.02, broken=()):
    """{Slot: SlotInput} for all eight slots. broken: slot keys whose robustness check fails."""
    levels = levels or DEFAULT_LEVELS
    rng = np.random.default_rng(seed)
    out = {}
    for s in SLOTS:
        lv = levels[s.key]
        per = 5 if s.horizon == 8 else 3
        den, cl = windows(rng, n, per, empty_fraction=.2 if s.quantity == "QA2" else 0.)
        M = stats.cluster_sums(den, cl, n)

        def pred(D, **kw):
            e = errors(rng, den, cl, n, D, **kw)
            e2 = e*rng.lognormal(0, .02, e.size)
            return (e, e2), Predictor(stats.cluster_sums(e, cl, n), stats.cluster_sums(e2, cl, n))
        _, orc = pred(oracle, sigma_trajectory=.1)
        e_sar, sar = pred(lv["sar"])
        nulls = {}
        e_n4 = None
        for nm in NULLS_BY_QUANTITY[s.quantity]:
            if nm == "N1":
                nulls[nm] = Predictor(M.copy(), M.copy(), window_equal_denominator=True)
                continue
            e, p = pred(lv[nm])
            nulls[nm] = p
            if nm == "N4":
                e_n4 = e
        out[s] = SlotInput(M, orc, sar, nulls, WindowErrors(e_sar[0], den, cl, e_sar[1]),
                           WindowErrors(e_n4[0], den, cl, e_n4[1]),
                           min_signal_ok=True, robustness_ok=s.key not in broken, second_reader_ok=True,
                           trajectory_ids=np.arange(n))
    return out


SYSTEM_LEVELS = dict(sar=.08, N0=1.0, N1=1.0, N3=.7, N4=.6, N5=.5)     # development numbers for every system slot


def system_certification_inputs(units=registry.SYSTEMS, seed=0, per_scene=registry.N_PER_SCENE, levels=None, oracle=.02,
                                broken=(), scene_scale=None):
    """{Slot: SlotInput} for every headline slot of the given systems, with stratum labels = training-scene codes
    (per_scene certification trajectories per scene, the registered design). levels {slot key: dict} overrides
    SYSTEM_LEVELS; scene_scale {scene code: factor} multiplies a scene's denominators (heterogeneous scenes)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in units:
        u = registry.unit(name)
        labels = np.repeat(np.asarray(u.scenes), per_scene)
        n = labels.size
        scale = np.asarray([(scene_scale or {}).get(x, 1.) for x in labels])
        for s in slots_of([name]):
            lv = dict(SYSTEM_LEVELS, **(levels or {}).get(s.key, {}))
            per = 5 if s.horizon == 8 else 3
            den, cl = windows(rng, n, per, empty_fraction={"QA2": .2, "QA1coll": .5}.get(s.quantity, 0.))
            den = den*scale[cl]
            M = stats.cluster_sums(den, cl, n)

            def pred(D, **kw):
                e = errors(rng, den, cl, n, D, **kw)
                e2 = e*rng.lognormal(0, .02, e.size)
                return (e, e2), Predictor(stats.cluster_sums(e, cl, n), stats.cluster_sums(e2, cl, n))
            _, orc = pred(oracle, sigma_trajectory=.1)
            e_sar, sar = pred(lv["sar"])
            nulls, e_n4 = {}, None
            for nm in NULLS_BY_QUANTITY[s.quantity]:
                if nm == "N1":
                    nulls[nm] = Predictor(M.copy(), M.copy(), window_equal_denominator=True)
                    continue
                e, p = pred(lv[nm])
                nulls[nm] = p
                if nm == "N4":
                    e_n4 = e
            out[s] = SlotInput(M, orc, sar, nulls, WindowErrors(e_sar[0], den, cl, e_sar[1]),
                               WindowErrors(e_n4[0], den, cl, e_n4[1]), min_signal_ok=True,
                               robustness_ok=s.key not in broken, second_reader_ok=True,
                               trajectory_ids=np.arange(n), strata=labels)
    return out


STARTS = {1: (32, 38, 44, 50, 56), 2: (32, 38, 44, 50, 56), 4: (32, 38, 44, 50, 56), 8: (32, 38, 44, 50, 56),
          16: (32, 38, 44), 32: (32,)}                 # supplementary section 2


def window_table(unit_name, seed=0, per_scene=registry.N_PER_SCENE, horizons=(8, 16), first_id=1800, bodies=None,
                 include_descriptive=True):
    """A synthetic frozen window table (E2 WindowTable columns) for one unit: every registered start of every
    horizon, stacked body positions, QA2 eligibility, collision / contact flags, all filters. Truth is a random
    displacement whose size grows with H; the counterfactual end point differs by a random response."""
    rng = np.random.default_rng(seed)
    u = registry.unit(unit_name)
    scenes = u.scenes + (u.descriptive_scenes if include_descriptive else ())
    rows = {k: [] for k in ("code", "trajectory_id", "start", "horizon", "n_bodies", "eligible", "donor", "keep_qa1",
                            "keep_qa2", "collision", "contact", "y_start", "y_prev", "y_end", "y_cf_prev", "y_cf_end",
                            "u_prime")}
    nmax = max((bodies or {}).get(s, 1 + i % 3) for i, s in enumerate(scenes))
    for i, sc in enumerate(scenes):
        nb = (bodies or {}).get(sc, 1 + i % 3)
        for t in range(first_id, first_id + per_scene):
            for h in horizons:
                for s0 in STARTS[h]:
                    y0 = np.full((nmax, 2), np.nan)
                    y0[:nb] = rng.uniform(50, 200, (nb, 2))
                    step = rng.normal(0, 1.5*np.sqrt(h), (nmax, 2))
                    resp = rng.normal(0, .8*np.sqrt(h), (nmax, 2))
                    rows["code"].append(sc)
                    rows["trajectory_id"].append(t)
                    rows["start"].append(s0)
                    rows["horizon"].append(h)
                    rows["n_bodies"].append(nb)
                    el = rng.random() < .8
                    contact = (u.name == "O") and rng.random() < .03
                    rows["eligible"].append(el)
                    rows["donor"].append(int(rng.integers(0, 1000)) if el else -1)
                    rows["keep_qa1"].append(rng.random() < .95 and not contact)
                    rows["keep_qa2"].append(el and rng.random() < .95 and not contact)
                    rows["collision"].append(u.name == "C" and sc != "C4" and rng.random() < .4)
                    rows["contact"].append(contact)
                    rows["y_start"].append(y0)
                    rows["y_end"].append(y0 + step)
                    rows["y_cf_end"].append(y0 + step + resp)
                    # the tick before the end (E2 WindowTable.ARRAYS); no extra draws, so the other columns are unchanged
                    rows["y_prev"].append(y0 + step*(h - 1)/h)
                    rows["y_cf_prev"].append(y0 + (step + resp)*(h - 1)/h)
                    up = np.zeros((32, 2))
                    up[:h] = rng.uniform(-.5, .5, (h, 2))
                    rows["u_prime"].append(up)
    cols = {k: np.asarray(v) for k, v in rows.items()}
    nbs = cols["n_bodies"]
    keep = np.arange(nmax)[None, :] < nbs[:, None]

    def norm(d):
        return np.sqrt(np.where(keep[:, :, None], d*d, 0.).sum((1, 2)))
    cols["den_qa1"] = norm(cols["y_end"] - cols["y_start"])
    cols["den_qa2"] = np.where(cols["donor"] >= 0, norm(cols["y_cf_end"] - cols["y_end"]), 0.)
    for k in ("y_start", "y_prev", "y_end", "y_cf_prev", "y_cf_end"):
        cols[k] = np.nan_to_num(cols[k])                     # E2 pads with zeros beyond n_bodies
    cols["group"] = cols["code"].copy()
    # E2-fix4 columns (double-well barrier crossing; False elsewhere). Deterministic from (id, start), no extra draws, so the
    # other columns are unchanged: own branch crosses on a third of the double-well rows, the u' branch (rows with a donor) on two thirds.
    phase = (cols["trajectory_id"] + cols["start"]) % 3
    dw = cols["code"] == "double_well"
    cols["crossing"] = dw & (phase == 0)
    cols["crossing_cf"] = dw & (phase != 2) & (cols["donor"] >= 0)
    cols["crossing_any"] = cols["crossing"] | cols["crossing_cf"]
    cols["well_changed"] = dw & (phase == 1) & (cols["donor"] >= 0)
    return cols


def answer_sheet(cols, D, seed=0, D_cf=None, scene_factor=None, r2_noise=.02, missing=0):
    """A synthetic answer sheet for a window table: own-branch error about D x den_qa1, counterfactual response error
    about D_cf x den_qa2 (default D). scene_factor {scene: factor} scales a scene's errors."""
    from .answers import AnswerSheet
    rng = np.random.default_rng(seed)
    W, N, _ = cols["y_end"].shape
    f = np.asarray([(scene_factor or {}).get(str(s), 1.) for s in cols["code"]])[:, None, None]

    def noise(den, d):
        v = rng.normal(0, 1, (W, N, 2))
        nb = cols["n_bodies"]
        keep = (np.arange(N)[None, :] < nb[:, None])[:, :, None]
        v = np.where(keep, v, 0.)
        v = v/np.maximum(np.sqrt((v*v).sum((1, 2)))[:, None, None], 1e-12)
        return v*(d*den)[:, None, None]*f*rng.lognormal(-.08, .4, W)[:, None, None]
    own = cols["y_end"] + noise(cols["den_qa1"], D)
    cf = own + (cols["y_cf_end"] - cols["y_end"]) + noise(cols["den_qa2"], D if D_cf is None else D_cf)
    r2 = lambda a: a + rng.normal(0, r2_noise, a.shape)
    elig = np.asarray(cols["eligible"], bool) & (np.asarray(cols["donor"]) >= 0)
    cf[~elig] = np.nan
    if missing:
        own[:missing] = np.nan
    return AnswerSheet(np.asarray([str(s) for s in cols["code"]]), cols["trajectory_id"].astype(np.int64),
                       cols["start"].astype(np.int64), cols["horizon"].astype(np.int64),
                       cols["n_bodies"].astype(np.int64), own, r2(own), cf, r2(cf))

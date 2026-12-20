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

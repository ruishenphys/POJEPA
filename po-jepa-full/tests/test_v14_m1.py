"""V14-m1-visibility: M1 oscillator network under data spec v1.4 (gamma upper end 0.1, per-length floors, class D drive rule)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from po_jepa.physlaw import core, learnability as LN, schedule as S
from po_jepa.physlaw.mechanics import MODELS, K_A, OscillatorNet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import v14_m1_check as C  # noqa: E402

SIG = 1.21                 # V14-core sigma (2026-12-17 15:36 UTC)


def _g(*e):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(e))))


def test_v14_model_only_changes_gamma():
    v13, v14 = MODELS["oscillator_net"], OscillatorNet.v14()
    assert v13.COEFS["gamma"].hi == .4 and v14.COEFS["gamma"].hi == .1 and OscillatorNet.COEFS["gamma"].hi == .4
    for k, c in v13.COEFS.items():
        if k != "gamma":
            assert v14.COEFS[k] == c
    g13, g14 = v13.COEFS["gamma"], v14.COEFS["gamma"]
    assert (g14.lo, g14.p_zero, g14.log, g14.ext_lo, g14.term) == (g13.lo, g13.p_zero, g13.log, g13.ext_lo, g13.term)
    assert v13.protocol == "v1.3" and v14.protocol == "v1.4"
    zero = 0
    for tid in range(300):                    # same uniforms: gamma_v14 = gamma_v13 / 4, zero subset and the rest unchanged
        a, b = v13.setup(tid).params, v14.setup(tid).params
        assert b["gamma"] == pytest.approx(a["gamma"]/4, rel=1e-12, abs=0.)
        assert {k: v for k, v in a.items() if k != "gamma"} == {k: v for k, v in b.items() if k != "gamma"}
        zero += a["gamma"] == 0.
        assert 0. <= b["gamma"] <= .1
    assert 80 <= zero <= 130                  # 35 % of 300


def test_m1_floors_formula_and_registered_values():
    assert S.M1_MARGIN == LN.CAL_MARGIN and S.V14_SIGMA == LN.SIGMA_PX == SIG     # the shared V14-core line
    assert S.SYSTEMS_V14["oscillator_net"] == S.m1_row(SIG)
    f = S.m1_floors(SIG)
    need = S.M1_MARGIN*3*SIG
    for L, r in S.M1_RESPONSE.items():
        v = math.ceil(need/r*100-1e-9)/100
        assert (L in f) == (v <= .5)
        if L in f:
            assert f[L] == v and f[L]*r >= need-1e-9
    assert min(f) == 6 and 5 not in f and set(range(6, 49)) <= set(f)
    assert (f[6], f[8], f[12], f[16], f[24]) == (.43, .32, .21, .15, .10)
    assert S.m1_drive_floors(SIG) == ()                                  # no drive period passes at sigma 1.21
    assert S.m1_drive_floors(.5) == ((16*2**.5, .50),)                   # the longest period comes first (1.8 / 3.612)
    lens = [min(S.m1_floors(s)) for s in (.8, 1.21, 2.3, 4.)]
    assert lens == sorted(lens) and lens[2] == 10


def test_m1_row_shape():
    row = S.m1_row(SIG)
    assert row.weights == (.45, .10, 0., .15, 0., .30) and row.drive_amp is None
    assert row.amp.allowed((8, 12, 16, 24)) == (8, 12, 16, 24)
    assert row.amp.allowed(range(1, 17)) == tuple(range(6, 17))
    assert row.amp.allowed(range(24, 49)) == tuple(range(24, 49))
    assert row.settle == S.V14_SETTLE["oscillator_net"] and row.a0_rest_start
    assert row.reverse_pair
    with_d = S.m1_row(.5)                                                 # a sigma where one period passes keeps class D
    assert with_d.weights == (.35, .10, 0., .15, .10, .30) and len(with_d.drive_amp) == 1


@pytest.mark.parametrize("sigma", (SIG, .5))
def test_m1_v14_generate_obeys_floors(monkeypatch, sigma):
    row = S.m1_row(sigma)
    monkeypatch.setitem(S.SYSTEMS_V14, "oscillator_net", row)
    classes, drives = set(), 0
    for i in range(2000):
        sc = S.generate("oscillator_net", _g(43, i), version="v14")
        classes.add(sc.cls)
        assert sc.meta["version"] == "v14" and np.abs(sc.u).max() <= .5+1e-12
        assert set(sc.meta) == ({"version"} if sc.cls in ("C", "D") else {"version", "reverse_pair"})
        if sc.cls == "D":
            drives += 1
            P, amp = sc.drive["period"], sc.drive["amplitude"]
            assert P in dict(row.drive_amp) and amp >= dict(row.drive_amp)[P]-1e-12
            continue
        for s in sc.segments:
            if any(s.value):
                L = s.end-s.start
                assert L in row.amp.lengths and math.hypot(*s.value) >= row.amp.floor(L)-1e-12
                assert s.phase != "pulse"
    assert "B" not in classes and ("D" in classes) == (sigma == .5)
    if sigma == .5:
        assert drives > 100


def test_drive_rule_errors():
    amp = S.AmplitudeRule({L: .2 for L in range(1, 49)})
    w = (.35, .10, .15, .15, .10, .15)
    with pytest.raises(ValueError):                                       # class D with an amp rule needs drive_amp
        S.SystemSchedule(w, ("choice", (8,)), (8, 16), (24, 48), settle=(4, 8), amp=amp)
    with pytest.raises(ValueError):                                       # period off the grid
        S.SystemSchedule(w, ("choice", (8,)), (8, 16), (24, 48), settle=(4, 8), amp=amp, drive_amp=((10., .2),))
    with pytest.raises(ValueError):                                       # floor above u_hi
        S.SystemSchedule(w, ("choice", (8,)), (8, 16), (24, 48), settle=(4, 8), amp=amp, drive_amp=((16., .6),))
    with pytest.raises(ValueError):                                       # drive_amp without a v1.4 amp rule
        S.SystemSchedule(w, ("choice", (8,)), (8, 16), (24, 48), drive_amp=((16., .2),))
    with pytest.raises(ValueError):                                       # double well: no class D at all
        S.generate("double_well", _g(1), cls="D", version="v14")


def test_draw_value_floor_matches_v14_draw():
    rule = S.AmplitudeRule({3: .27, 9: .41})
    for i in range(500):
        for L in (3, 9):
            a = S.draw_value_v14(_g(9, i), L, rule)
            b = S.draw_value_floor(_g(9, i), rule.floor(L))
            assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_calibrated_response_is_a_lower_bound():
    # the registered minima are taken over 40 corner geometries per topology starting at the same ids: two of them per
    # topology, recomputed, never fall below the registered table (and the pentagon is the binding topology)
    for tp in C.TOPOS:
        for st in C.setups(tp, 2, C.corner()):
            h = C.impulse(st)
            for L in (5, 6, 8, 16, 24, 36, 48):                  # A0 pushes are 24-48 ticks (Codex V14-m1 P2)
                assert C.push_peaks(h, L).min() >= S.M1_RESPONSE[L]-1e-9
            for P in S.D_PERIODS:
                assert C.drive_peaks(h, P, ndir=24, nphase=8).min() >= S.M1_DRIVE_RESPONSE[P]-1e-9


def test_superposition_matches_direct_run_at_floor():
    # floor-level magnitude on a corner pentagon: the superposed response equals a direct real-model run within 2 %
    st = C.setups("pentagon", 1, C.corner())[0]
    h = C.impulse(st); n = C.M.n_of(st); y0 = C.at_rest(st)
    for L, d in ((6, 7), (12, 40)):
        th = 2*math.pi*d/C.NDIR
        r = S.m1_floors(SIG)[L]
        u = np.zeros((C.T, 2)); u[:L] = r*np.array([math.cos(th), math.sin(th)])
        w = L+C.AFTER
        Y = C.positions(C.M.advance(y0, u, st, 0, w), n)-C.positions(C.M.advance(y0, np.zeros((C.T, 2)), st, 0, w), n)
        direct = np.linalg.norm(Y, axis=-1).max(-1)[1:].max()
        assert direct == pytest.approx(r*C.push_peaks(h, L)[d], rel=.02)


def test_push_peaks_closed_form():
    # one free body (impulse response of a damped free mass): x(t) = a (1 - e^{-gamma t}) / gamma per unit impulse
    gam, T = .1, 64
    t = np.arange(T+1, dtype=float)
    unit = np.where(t > 0, (1-np.exp(-gam*np.maximum(t-1, 0)))/gam+1., 0.)          # any monotone h works for the identity
    h = np.zeros((2, T+1, 1, 2)); h[0, :, 0, 0] = unit; h[1, :, 0, 1] = unit
    for L in (1, 6, 20):
        R = np.zeros(L+C.AFTER+1)
        for j in range(L):
            R[j+1:] += unit[1:L+C.AFTER+1-j]
        assert C.push_peaks(h, L).min() == pytest.approx(R[1:].max())


def _plain(row):
    from dataclasses import replace
    return replace(row, reverse_pair=False)


def test_reverse_pair_values_and_consumption(monkeypatch):
    """Every second non-zero push is -u1 L1 / L2, magnitude clipped to [floor(L2), sqrt(0.5)], components to [-0.5, 0.5];
    everything else (other segments, lengths, phases, random consumption) is that of the independent draw."""
    row = S.m1_row(SIG)
    pairs = clipped = 0
    for i in range(1500):
        g1, g2 = _g(44, i), _g(44, i)
        monkeypatch.setitem(S.SYSTEMS_V14, "oscillator_net", row)
        sc = S.generate("oscillator_net", g1, version="v14")
        monkeypatch.setitem(S.SYSTEMS_V14, "oscillator_net", _plain(row))
        sp = S.generate("oscillator_net", g2, version="v14")
        assert g1.random() == g2.random() and sc.cls == sp.cls and len(sc.segments) == len(sp.segments)
        pushes = [k for k, s in enumerate(sp.segments) if any(s.value)]
        assert sc.meta.get("reverse_pair", []) == pushes[1::2]
        for k, (a, b) in enumerate(zip(sc.segments, sp.segments)):
            assert (a.start, a.end, a.natural_end, a.phase) == (b.start, b.end, b.natural_end, b.phase)
            if k not in pushes[1::2]:
                assert a == b
        for j in range(1, len(pushes), 2):
            p, q = sp.segments[pushes[j-1]], sc.segments[pushes[j]]
            L1, L2 = p.end-p.start, q.end-q.start
            want = -np.asarray(p.value)*L1/L2
            r = math.hypot(*want)
            lo, hi = row.amp.floor(L2), math.sqrt(.5)
            got = np.asarray(q.value)
            assert math.hypot(*got) >= lo-1e-12 and np.abs(got).max() <= .5+1e-12
            assert q.tier == (2 if min(max(r, lo), hi) > .5 else 0)
            r2 = min(max(r, lo), hi)
            assert np.allclose(got, np.clip(want*(r2/r), -.5, .5), atol=1e-12)
            if lo <= r <= .5:                                      # no clipping: the pair's impulse cancels exactly
                assert np.allclose(np.asarray(p.value)*L1+got*L2, 0., atol=1e-12)
            else:
                clipped += 1
            pairs += 1
    assert pairs > 500 and 0 < clipped < pairs


def test_reverse_pair_cuts_net_impulse(monkeypatch):
    row = S.m1_row(SIG)
    net = {}
    for name, r in (("rev", row), ("plain", _plain(row))):
        monkeypatch.setitem(S.SYSTEMS_V14, "oscillator_net", r)
        net[name] = np.median([np.hypot(*S.generate("oscillator_net", _g(45, i), version="v14").u.sum(0)) for i in range(600)])
    assert net["rev"] < .5*net["plain"]


def test_reverse_pair_rule_errors():
    amp = S.AmplitudeRule({L: .2 for L in range(1, 49)})
    w = (.45, .10, 0., .15, 0., .30)
    S.SystemSchedule(w, ("choice", (8,)), (8, 16), (24, 48), settle=(4, 8), amp=amp, reverse_pair=True)
    with pytest.raises(ValueError):                                       # v1.4 rule only
        S.SystemSchedule(w, ("choice", (8,)), (8, 16), (24, 48), reverse_pair=True)
    with pytest.raises(ValueError):                                       # not for threshold-grid systems
        S.SystemSchedule(w, ("choice", (8,)), (8, 16), (24, 48), settle=(4, 8), amp=amp, threshold_grid=True, reverse_pair=True)
    for name, r in S.SYSTEMS_V14.items():                                 # only M1 uses it
        assert r.reverse_pair == (name == "oscillator_net")


def test_reverse_pair_consumption_all_classes(monkeypatch):
    """Pairing adds no draw for any class: forced A, A0, B, C, D, E on a row with all six weights non-zero, the full
    bit-generator state after generate is that of the independent draw; C and D schedules are identical."""
    amp = S.AmplitudeRule({L: .2 for L in range(1, 49)})
    rp = S.SystemSchedule((.2, .1, .2, .2, .1, .2), ("choice", (8, 12, 16, 24)), (8, 16), (24, 48), a0_rest_start=True,
                          settle=(8, 16), gap=(8, 16), amp=amp, drive_amp=((16., .2),), reverse_pair=True)
    paired = 0
    for cls in S.CLASSES:
        for i in range(200):
            g1, g2 = _g(46, i), _g(46, i)
            monkeypatch.setitem(S.SYSTEMS_V14, "oscillator_net", rp)
            sc = S.generate("oscillator_net", g1, cls=cls, version="v14")
            monkeypatch.setitem(S.SYSTEMS_V14, "oscillator_net", _plain(rp))
            sp = S.generate("oscillator_net", g2, cls=cls, version="v14")
            assert g1.bit_generator.state == g2.bit_generator.state
            if cls in ("C", "D"):
                assert sc.segments == sp.segments and "reverse_pair" not in sc.meta
            else:
                paired += len(sc.meta["reverse_pair"])
    assert paired > 500

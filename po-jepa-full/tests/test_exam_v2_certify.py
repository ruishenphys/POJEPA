"""Exam v2 certification and deterministic tier assignment (prereg v2.0 12.4; addendum r3a T3, T4)."""
import json

import numpy as np
import pytest

from po_jepa.physics_exam_v2 import certify as C
from po_jepa.physics_exam_v2 import stats, synthetic
from po_jepa.physics_exam_v2.judge import SLOTS, Slot

K = 200
TI = {t: i for i, t in enumerate(C.ALL_TIERS)}


def fake(d=None, p=None, prox=None, tier_ok=None):
    """A Simulation with constant draws. d {(si, name): (d1, d2)}; p {(si, name, tier): (p_pass, p_fail)};
    prox {(si, proxy, tier): (rate_pass, rate_fail)}; tier_ok {si: {...}}. Defaults: everything certifiable at both."""
    d, p, prox, tier_ok = d or {}, p or {}, prox or {}, tier_ok or {}
    P, D1, D2, PX = {}, {}, {}, {}
    for si, s in enumerate(SLOTS):
        names = ["oracle", "SAR"] + list(C.NULLS_BY_QUANTITY[s.quantity])
        for nm in names:
            dv = d.get((si, nm), {"oracle": (.02, .02), "SAR": (.08, .08)}.get(nm, (.8, .8)))
            D1[(si, nm)], D2[(si, nm)] = np.full(K, dv[0]), np.full(K, dv[1])
            for t, ti in TI.items():
                if nm in ("oracle", "SAR"):
                    default = (1e-4, 1.) if dv[0] <= t else (1., 1e-4)
                else:
                    default = (1., 1e-4)
                pv = p.get((si, nm, t), default)
                P[(si, nm, ti)] = (np.full(K, pv[0]), np.full(K, pv[1]))
        for px in C.PROXIES:
            for t, ti in TI.items():
                rp, rf = prox.get((si, px, t), (.05, .05))
                a, b = np.zeros(K, bool), np.zeros(K, bool)
                a[:int(round(rp*K))] = True
                b[:int(round(rf*K))] = True
                PX[(si, px, ti)] = (a, b)
    ok = {si: dict({"min_signal": True, "robustness": True, "second_reader": True}, **tier_ok.get(si, {}))
          for si in range(len(SLOTS))}
    return C.Simulation(SLOTS, K, P, D1, D2, PX, ok, {"mc_seed": 0, "draws": K})


def test_all_good_selects_all_015():
    rec = C.assign_tiers(fake())
    assert rec["selected_tau"] == [.15]*8 and all(e["certified"] for e in rec["slots"])
    assert len(rec["all_tau"]) == 256


def test_sar_infeasible_at_015_gets_030():
    rec = C.assign_tiers(fake(d={(1, "SAR"): (.2, .2)}))
    assert rec["selected_tau"] == [.15, .30] + [.15]*6
    assert all(e["certified"] for e in rec["slots"])


def test_uncertifiable_slot_named_and_lexicographic_015():
    rec = C.assign_tiers(fake(d={(2, "SAR"): (.5, .5)}))
    e = rec["slots"][2]
    assert not e["certified"] and "feasibility_sar" in e["failing"]
    assert rec["selected_tau"] == [.15]*8          # ties on counts -> earliest preference for 0.15


def test_selection_key():
    rows = [((.30, .15), 2, 1), ((.15, .30), 2, 1), ((.30, .30), 2, 0), ((.15, .15), 1, 1)]
    best = min(rows, key=lambda r: (-r[1], -r[2], r[0]))
    assert best[0] == (.15, .30)


def test_fixed_point_cascade():
    # slot 1's SAR p = 0.03: admissible while 8 slots are evaluated (adjusted 0.03), but once slot 7 leaves (robustness)
    # and becomes a placeholder, slot 1 moves up one Holm rank (adjusted 0.06) and leaves in the second round
    p = {(1, "SAR", t): (.03, 1.) for t in C.MAIN_TIERS}
    sim = fake(p=p, tier_ok={7: {"robustness": False}})
    adm, cond, reasons = C.fixed_point(sim, (.15,)*8)
    assert not adm[7] and reasons[7] == ["measurement_robustness"]
    assert not adm[1] and reasons[1] == ["feasibility_sar"]
    assert adm[[0, 2, 3, 4, 5, 6]].all()
    # without the robustness failure slot 1 stays
    adm, _, _ = C.fixed_point(fake(p=p), (.15,)*8)
    assert adm.all()


def test_placeholders_never_rejected():
    sim = fake(p={(0, "SAR", .15): (0., 1.)}, tier_ok={0: {"second_reader": False}})
    adm, cond, reasons = C.fixed_point(sim, (.15,)*8)
    assert not adm[0] and "measurement_single_reader" in reasons[0]


def test_severity_and_calibration_conditions():
    sim = fake(p={(0, "N4", .15): (1., .3), (0, "N4", .30): (1., .3)})
    rec = C.assign_tiers(sim)
    assert "severity_N4" in rec["slots"][0]["failing"]
    sim = fake(prox={(5, "P2", .15): (.08, .05)})
    rec = C.assign_tiers(sim)
    assert rec["selected_tau"][5] == .30 and rec["slots"][5]["certified"]
    sim = fake(prox={(5, "P3", t): (.05, .08) for t in C.MAIN_TIERS})
    rec = C.assign_tiers(sim)
    assert "statistical_procedure_P3" in rec["slots"][5]["failing"]
    sim = fake(prox={(5, "P3", t): (.075, .075) for t in C.MAIN_TIERS})
    assert C.assign_tiers(sim)["slots"][5]["certified"]                # 0.075 is not above 0.075


def test_oracle_threshold_and_r2_condition():
    # oracle R2 point above tier -> oracle never passes -> measurement fails at that tier
    sim = fake(d={(3, "oracle"): (.02, .2)})
    rec = C.assign_tiers(sim)
    assert rec["selected_tau"][3] == .30 and rec["slots"][3]["certified"]
    # null whose R2 is inside the tier is not 'failed'
    sim = fake(d={(4, "N0"): (.8, .1)})
    assert "severity_N0" in C.assign_tiers(sim)["slots"][4]["failing"]


def test_record_hash_and_certified_slots():
    rec = C.assign_tiers(fake(d={(2, "SAR"): (.5, .5)}))
    rec = json.loads(json.dumps(rec))
    cs = C.certified_slots(rec, {s.key: s.key != SLOTS[0].key for s in SLOTS})
    assert not cs[SLOTS[2]].certified and cs[SLOTS[0]].coverage_ok is False and cs[SLOTS[1]].tier == .15
    rec["slots"][2]["certified"] = True
    with pytest.raises(ValueError):
        C.certified_slots(rec)


def test_coverage_rules():
    dw2 = Slot("double_well", "QA2", 8)
    assert C.coverage(dw2, 20, 100, 60) == (True, [])
    ok, why = C.coverage(dw2, 19, 99, 59)
    assert not ok and len(why) == 3
    assert C.coverage(Slot("pendulum", "QA1", 16)) == (True, [])
    assert not C.coverage(Slot("double_well", "QA1", 8))[0]


def test_proxy_p2_multiplies_top_5_percent():
    inp = synthetic.certification_inputs(seed=2)
    x = inp[SLOTS[0]]
    px = C.proxy_numerators(x)
    w = x.sar_windows
    k = int(np.ceil(.05*w.err.size))
    assert px["P2"].sum() == pytest.approx(w.err.sum() + 2*np.sort(w.err)[-k:].sum())
    np.testing.assert_allclose(px["P1"], x.sar.E1)
    np.testing.assert_allclose(px["P3"], x.nulls["N4"].E1)


def test_validation_errors():
    inp = synthetic.certification_inputs(seed=3)
    bad = dict(inp)
    x = inp[SLOTS[0]]
    bad[SLOTS[0]] = C.SlotInput(x.M, x.oracle, x.sar, {k: v for k, v in x.nulls.items() if k != "N3"},
                                x.sar_windows, x.n4_windows, True, True, True)
    with pytest.raises(ValueError):
        C.simulate(bad, 1, draws=2, boot=10)
    bad[SLOTS[0]] = C.SlotInput(x.M, x.oracle, C.Predictor(x.sar.E1*1.1, x.sar.E2), x.nulls, x.sar_windows, x.n4_windows,
                                True, True, True)
    with pytest.raises(ValueError):
        C.simulate(bad, 1, draws=2, boot=10)
    bad[SLOTS[0]] = C.SlotInput(x.M, x.oracle, C.Predictor(x.sar.E1, None), x.nulls, x.sar_windows, x.n4_windows,
                                True, True, True)
    with pytest.raises(ValueError):
        C.simulate(bad, 1, draws=2, boot=10)


@pytest.fixture(scope="module")
def small_sim():
    inp = synthetic.certification_inputs(seed=4)
    return inp, C.simulate(inp, 123, draws=30, boot=300)


def test_simulate_deterministic_and_constant_null(small_sim):
    inp, sim = small_sim
    sim2 = C.simulate(inp, 123, draws=30, boot=300)
    for k in sim.p:
        np.testing.assert_array_equal(sim.p[k][0], sim2.p[k][0])
    si = [i for i, s in enumerate(SLOTS) if s.quantity == "QA2"][0]
    assert (sim.p[(si, "N1", TI[.15])][1] == 0.).all() and (sim.d1[(si, "N1")] == 1.).all()


def test_simulate_normal_close_to_bootstrap(small_sim):
    inp, sim = small_sim
    nsim = C.simulate(inp, 123, draws=30, boot=300, p_method="normal")
    for k in sim.p:
        if k[1] == "SAR":
            a, b = sim.p[k][0], nsim.p[k][0]
            assert (stats.rejected(a) == stats.rejected(b)).mean() >= .9


def test_borderline_annotation():
    rec = C.assign_tiers(fake())
    iv = {s.key: {"oracle_pass_prob": [.96, 1.], "sar_pass_prob": [.7, .9],
                  "null_fail_prob": {n: [.9, 1.] for n in C.NULLS_BY_QUANTITY[s.quantity]}} for s in SLOTS}
    iv[SLOTS[0].key]["oracle_pass_prob"] = [.94, .99]
    out = C.annotate_borderline(rec, iv, {"outer": 1})
    assert out["slots"][0]["borderline"] == ["oracle_pass_prob", "sar_pass_prob"]
    assert out["slots"][1]["borderline"] == ["sar_pass_prob"]
    assert [e["certified"] for e in out["slots"]] == [e["certified"] for e in rec["slots"]]
    assert C.certified_slots(out)


def test_borderline_intervals_runs(small_sim):
    inp, sim = small_sim
    rec = C.assign_tiers(sim)
    iv, meta = C.borderline_intervals(inp, rec, 99, outer=5, inner=20)
    assert set(iv) == {s.key for s in SLOTS} and meta["level"] == .8
    for v in iv.values():
        assert 0 <= v["sar_pass_prob"][0] <= v["sar_pass_prob"][1] <= 1

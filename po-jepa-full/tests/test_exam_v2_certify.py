"""Exam v2 certification and deterministic tier assignment (prereg v2.0 12.4; addendum r3a T3, T4)."""
import json

import numpy as np
import pytest

from po_jepa.physics_exam_v2 import certify as C
from po_jepa.physics_exam_v2 import stats, synthetic
from po_jepa.physics_exam_v2.judge import SLOTS, Slot

K = 200
TI = {t: i for i, t in enumerate(C.ALL_TIERS)}


FORMAL_META = {"mc_seed": 0, "draws": 2000, "n_test": 200, "boot": 10000, "p_method": "bootstrap", "proxies": True,
               "n_certification": {"double_well": 200, "pendulum": 200}}


def fake(d=None, p=None, prox=None, tier_ok=None, meta=None):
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
    return C.Simulation(SLOTS, K, P, D1, D2, PX, ok, meta or {"mc_seed": 0, "draws": K})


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


def test_selection_key(monkeypatch):
    # production assign_tiers with a stubbed fixed point: 8 admissible slots if (tau0, tau1) is (.30, .15) or (.15, .30)
    # (7 slots at 0.15), or if tau2 = tau3 = 0.30 (at most 6 at 0.15, lexicographically earlier); otherwise slot 7 leaves
    real = C.fixed_point

    def stub(sim, tau):
        adm = np.ones(8, bool)
        if not ((tau[0], tau[1]) in ((.30, .15), (.15, .30)) or (tau[2] == .30 and tau[3] == .30)):
            adm[7] = False
        cond = C.evaluate(sim, tau, adm)
        for c in cond:
            c["family_mask"] = adm.tolist()
        return adm, cond, {} if adm.all() else {7: ["measurement_robustness"]}
    monkeypatch.setattr(C, "fixed_point", stub)
    rec = C.assign_tiers(fake())
    assert rec["selected_tau"] == [.15, .30] + [.15]*6     # most admissible, then most at 0.15, then earliest 0.15
    monkeypatch.setattr(C, "fixed_point", real)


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


def _formal(rec, cov=None):
    iv = {s.key: {"oracle_pass_prob": [.99, 1.], "sar_pass_prob": [.9, 1.],
                  "null_fail_prob": {n: [.9, 1.] for n in C.NULLS_BY_QUANTITY[s.quantity]}} for s in SLOTS}
    rec = C.annotate_borderline(rec, iv, {"outer": 200, "inner": 200})
    return C.annotate_coverage(rec, cov or {s.key: (True, []) for s in SLOTS})


def test_record_hash_and_certified_slots():
    rec = C.assign_tiers(fake(d={(2, "SAR"): (.5, .5)}, meta=FORMAL_META))
    assert rec["formal_monte_carlo"]
    rec = _formal(json.loads(json.dumps(rec)), {s.key: (s.key != SLOTS[0].key, []) for s in SLOTS})
    cs = C.certified_slots(rec)
    assert not cs[SLOTS[2]].certified and cs[SLOTS[0]].coverage_ok is False and cs[SLOTS[1]].tier == .15
    assert not any(c.development for c in cs.values())
    rec["slots"][2]["certified"] = True
    with pytest.raises(ValueError):
        C.certified_slots(rec)


def test_development_record_refused_unless_allowed():
    for meta in ({"mc_seed": 0, "draws": K}, dict(FORMAL_META, p_method="normal"), dict(FORMAL_META, draws=30),
                 dict(FORMAL_META, boot=300), dict(FORMAL_META, proxies=False)):
        rec = _formal(C.assign_tiers(fake(meta=meta)))
        assert not rec["formal_monte_carlo"]
        with pytest.raises(ValueError):
            C.certified_slots(rec)
        cs = C.certified_slots(rec, allow_development=True)
        assert all(c.development for c in cs.values())
    rec = C.assign_tiers(fake(meta=FORMAL_META))
    with pytest.raises(ValueError):                       # no borderline annotation, no coverage
        C.certified_slots(rec)
    iv = {s.key: {"oracle_pass_prob": [.99, 1.], "sar_pass_prob": [.9, 1.],
                  "null_fail_prob": {n: [.9, 1.] for n in C.NULLS_BY_QUANTITY[s.quantity]}} for s in SLOTS}
    with pytest.raises(ValueError):                       # borderline below 200 x 200
        C.certified_slots(C.annotate_coverage(C.annotate_borderline(rec, iv, {"outer": 30, "inner": 200}),
                                              {s.key: (True, []) for s in SLOTS}))
    with pytest.raises(ValueError):                       # coverage not frozen
        C.certified_slots(C.annotate_borderline(rec, iv, {"outer": 200, "inner": 200}))
    # borderline meta claims 200 x 200 but the slots carry no intervals
    fake_meta = dict(rec, borderline_meta={"outer": 200, "inner": 200})
    fake_meta = C.annotate_coverage(fake_meta, {s.key: (True, []) for s in SLOTS})
    with pytest.raises(ValueError):
        C.certified_slots(fake_meta)
    good = _formal(rec)
    broken = json.loads(json.dumps(good))
    del broken["slots"][4]["borderline_interval80"]["null_fail_prob"]["N3"]
    broken["sha256"] = C.record_sha256(broken)
    with pytest.raises(ValueError):
        C.certified_slots(broken)
    assert C.certified_slots(good)
    # exactly the eight slots, once each, whatever the mode
    for edit in (lambda r: r.__setitem__("slots", [e for e in r["slots"] if not e["slot"].startswith("pendulum")]),
                 lambda r: r["slots"].append(r["slots"][0]),
                 lambda r: r["slots"][0].__setitem__("slot", "pendulum/QA3/T8")):
        b = json.loads(json.dumps(good))
        edit(b)
        b["sha256"] = C.record_sha256(b)
        assert C.formal_record_problems(b)
        for dev in (False, True):
            with pytest.raises(ValueError):
                C.certified_slots(b, allow_development=dev)
    with pytest.raises(ValueError):
        C.annotate_coverage(rec, {SLOTS[0].key: (True, [])})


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
    ids = x.trajectory_ids
    bad[SLOTS[0]] = C.SlotInput(x.M, x.oracle, x.sar, {k: v for k, v in x.nulls.items() if k != "N3"},
                                x.sar_windows, x.n4_windows, True, True, True, ids)
    with pytest.raises(ValueError):
        C.simulate(bad, 1, draws=2, boot=10)
    bad[SLOTS[0]] = C.SlotInput(x.M, x.oracle, C.Predictor(x.sar.E1*1.1, x.sar.E2), x.nulls, x.sar_windows, x.n4_windows,
                                True, True, True, ids)
    with pytest.raises(ValueError):
        C.simulate(bad, 1, draws=2, boot=10)
    bad[SLOTS[0]] = C.SlotInput(x.M, x.oracle, C.Predictor(x.sar.E1, None), x.nulls, x.sar_windows, x.n4_windows,
                                True, True, True, ids)
    with pytest.raises(ValueError):
        C.simulate(bad, 1, draws=2, boot=10)
    # trajectory order differs between two slots of the same scene
    perm = np.r_[1, 0, 2:ids.size]
    bad = dict(inp)
    bad[SLOTS[1]] = C.SlotInput(inp[SLOTS[1]].M, inp[SLOTS[1]].oracle, inp[SLOTS[1]].sar, inp[SLOTS[1]].nulls,
                                inp[SLOTS[1]].sar_windows, inp[SLOTS[1]].n4_windows, True, True, True, ids[perm])
    with pytest.raises(ValueError):
        C.simulate(bad, 1, draws=2, boot=10)
    # 2-D M, duplicate ids, negative window errors
    with pytest.raises(ValueError):
        C.SlotInput(x.M[:, None], x.oracle, x.sar, x.nulls, None, None, True, True, True, ids)
    with pytest.raises(ValueError):
        C.SlotInput(x.M, x.oracle, x.sar, x.nulls, None, None, True, True, True, np.zeros_like(ids))
    w = x.sar_windows
    neg = w.err.copy()
    neg[0] = -1e-3
    with pytest.raises(ValueError):
        C.WindowErrors(neg, w.den, w.cluster)
    with pytest.raises(ValueError):
        C.WindowErrors(w.err, np.where(np.arange(w.den.size) == 0, np.nan, w.den), w.cluster)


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
    assert all(e["borderline_basis"] == "selected_admissible_set" for e in out["slots"])
    assert [e["certified"] for e in out["slots"]] == [e["certified"] for e in rec["slots"]]
    assert C.certified_slots(out, allow_development=True)


def test_proxy_full_rule_rates_reported(small_sim):
    _, sim = small_sim
    rec = C.assign_tiers(sim)
    assert "R2" in rec["rules"]["proxy_rule"]
    for e in rec["slots"]:
        for px in C.PROXIES:
            cal = e["conditions"]["calibration"][px]
            assert 0 <= cal["full_rule_reject_pass_rate"] <= cal["reject_pass_rate"] + 1e-12
            assert 0 <= cal["full_rule_reject_fail_rate"] <= cal["reject_fail_rate"] + 1e-12


def test_proxy_full_rule_least_favourable_family():
    # prereg 12.11 item 9: marginal p <= 0.05 (Holm with every other slot rejected) + R1 and R2 point conditions,
    # independent of the other slots and of the admissible set
    sim = fake(tier_ok={7: {"robustness": False}},
               p={(sj, "SAR", t): (1., 1.) for sj in range(8) for t in C.ALL_TIERS})     # other slots never reject
    PX = {k: (np.full(K, 1e-4), np.full(K, 1.)) for k in sim.proxy}
    sim.proxy_p = PX
    sim.proxy_d = {k: np.full(K, .01) for k in PX}
    rec = C.assign_tiers(sim)
    for key in ("family_rule_reject_pass_rate",):
        assert key not in rec["slots"][0]["conditions"]["calibration"]["P1"]
    assert rec["slots"][0]["conditions"]["calibration"]["P1"]["full_rule_reject_pass_rate"] is None      # no R2 windows
    sim.proxy_d2 = {k: np.full(K, .01) for k in PX}
    rec = C.assign_tiers(sim)
    for si in (0, 7):                                          # slot 7 is not certified: same rule
        cal = rec["slots"][si]["conditions"]["calibration"]["P1"]
        assert cal["full_rule_reject_pass_rate"] == 1. and cal["full_rule_reject_fail_rate"] == 0.
    sim.proxy_d2 = {k: np.full(K, .5) for k in PX}             # R2 above the tier blocks every pass
    assert C.assign_tiers(sim)["slots"][0]["conditions"]["calibration"]["P1"]["full_rule_reject_pass_rate"] == 0.
    sim.proxy_p = {k: (np.full(K, .06), np.full(K, 1.)) for k in PX}     # marginal p above 0.05: no rejection
    sim.proxy_d2 = {k: np.full(K, .01) for k in PX}
    assert C.assign_tiers(sim)["slots"][0]["conditions"]["calibration"]["P1"]["full_rule_reject_pass_rate"] == 0.


def test_proxy_r2_numerators_and_validation():
    inp = synthetic.certification_inputs(seed=2)
    x = inp[SLOTS[0]]
    w = x.sar_windows
    r2 = C.proxy_numerators_r2(x)
    np.testing.assert_allclose(r2["P1"], x.sar.E2)
    np.testing.assert_allclose(r2["P3"], x.nulls["N4"].E2)
    k = int(np.ceil(.05*w.err.size))
    top = np.argsort(-w.err, kind="stable")[:k]             # the windows chosen by their R1 errors
    assert r2["P2"].sum() == pytest.approx(w.err2.sum() + 2*w.err2[top].sum())
    bad = dict(inp)
    bad[SLOTS[0]] = C.SlotInput(x.M, x.oracle, x.sar, x.nulls, C.WindowErrors(w.err, w.den, w.cluster), x.n4_windows,
                                True, True, True, x.trajectory_ids)
    with pytest.raises(ValueError):                       # second reader certified, R2 windows missing
        C.simulate(bad, 1, draws=2, boot=10)
    bad[SLOTS[0]] = C.SlotInput(x.M, x.oracle, x.sar, x.nulls, C.WindowErrors(w.err, w.den, w.cluster, w.err2*1.1),
                                x.n4_windows, True, True, True, x.trajectory_ids)
    with pytest.raises(ValueError):                       # R2 windows do not sum to the R2 numerators
        C.simulate(bad, 1, draws=2, boot=10)


def test_borderline_uses_exit_round_family(small_sim, monkeypatch):
    inp, sim = small_sim
    rec = C.assign_tiers(sim)
    # pretend slot 7 left in the first round (all eight evaluated) and slot 3 in the second (slot 7 already out)
    final = tuple([True]*3 + [False] + [True]*3 + [False])
    for i, e in enumerate(rec["slots"]):
        e["certified"] = final[i]
        e["conditions"]["family_mask"] = list(final)
    rec["slots"][7]["conditions"]["family_mask"] = [True]*8
    rec["slots"][3]["conditions"]["family_mask"] = [True]*7 + [False]
    seen = []
    real = C.probabilities

    def spy(sim_, tau, adm):
        seen.append(tuple(bool(a) for a in adm))
        return real(sim_, tau, adm)
    monkeypatch.setattr(C, "probabilities", spy)
    C.borderline_intervals(inp, rec, 99, outer=1, inner=5)
    assert set(seen) == {final, tuple([True]*8), tuple([True]*7 + [False])}


def test_borderline_intervals_runs(small_sim):
    inp, sim = small_sim
    rec = C.assign_tiers(sim)
    iv, meta = C.borderline_intervals(inp, rec, 99, outer=5, inner=20)
    assert set(iv) == {s.key for s in SLOTS} and meta["level"] == .8
    for v in iv.values():
        assert 0 <= v["sar_pass_prob"][0] <= v["sar_pass_prob"][1] <= 1

"""Exam v2 on the five classical systems (stage E3): registry, stratified bootstrap, per-system families, system and
subset sentences, certification per family (supplementary prereg t3 sections 1.4, 3.1, 4, 5, 6, 7; amendment 6)."""
import numpy as np
import pytest

from po_jepa.physics_exam_v2 import certify as C
from po_jepa.physics_exam_v2 import judge as J
from po_jepa.physics_exam_v2 import registry as R
from po_jepa.physics_exam_v2 import stats, synthetic

SEEDS = (1703, 1704, 1705)


# ---- registry ----

def test_registry_slots_and_families():
    keys = [s.key for s in J.SYSTEM_SLOTS]
    assert len(keys) == 22
    assert keys[:4] == ["K/QA1/T8", "K/QA1/T16", "K/QA2/T8", "K/QA2/T16"]
    assert [k for k in keys if k.startswith("C/")] == ["C/QA1/T8", "C/QA1/T16", "C/QA2/T8", "C/QA2/T16",
                                                       "C/QA1coll/T8", "C/QA1coll/T16"]
    assert [k.split("/")[0] for k in keys[::4]][:3] == ["K", "N", "C"]
    fams = J.families_of(J.ALL_SLOTS)
    assert [len(f) for f in fams] == [8, 4, 4, 6, 4, 4]            # main (DW + pendulum), K, N, C, R, O
    assert {f[0].scene for f in fams[1:]} == {"K", "N", "C", "R", "O"}
    assert [R.unit(x).stream for x in "KNCOR"] == [1, 2, 3, 4, 5]
    assert R.unit("C").scenes == ("C1", "C2", "C3", "C5") and R.unit("C").descriptive_scenes == ("C4",)
    assert R.unit("O").n_test == 1000 and R.unit("R").n_test == 400
    assert R.unit_name("vibration") == "O" and R.arm_key("lf_full") == "A1" and R.arm_key("tf") == "A3"
    with pytest.raises(ValueError):
        J.slots_of(["X"])


def test_collapse_rule():
    order = ["C1/a", "C1/b", "C1/c", "C2/a", "C2/b"]
    # C1/a (4) merges with next; C2/b is last and small -> merges with previous; never across scenes
    m = R.collapse({"C1/a": 4, "C1/b": 30, "C1/c": 20, "C2/a": 50, "C2/b": 3}, order)
    assert m["C1/a"] == m["C1/b"] != m["C1/c"]
    assert m["C2/a"] == m["C2/b"] != m["C1/c"]
    m = R.collapse({"C1/a": 30, "C1/b": 4, "C1/c": 20}, order[:3])             # a middle stratum merges forward
    assert m["C1/b"] == m["C1/c"] != m["C1/a"]
    m = R.collapse({"C1/a": 3, "C1/b": 3, "C1/c": 3, "C2/a": 9}, order[:4])
    assert m["C1/a"] == m["C1/b"] == m["C1/c"] != m["C2/a"]        # a lone small stratum of a scene stays
    ids = R.strata_ids(R.unit("K"), ["K2"]*5 + ["K1"]*5)
    assert ids.tolist() == [1]*5 + [0]*5                           # registered order: scene position, not appearance
    with pytest.raises(ValueError):
        R.strata_ids(R.unit("K"), ["N1"]*3)


def test_stratified_counts_and_se():
    rng = np.random.default_rng(0)
    st = np.repeat([0, 1, 2], [50, 60, 70])
    cnt = R.stratified_counts(rng, st, 300)
    for h, n in enumerate((50, 60, 70)):
        assert (cnt[:, st == h].sum(1) == n).all()
    M = rng.gamma(2, 1, st.size)
    E = .2*M*rng.lognormal(0, .4, st.size)*(1 + st)
    b = stats.boot_ratio(E, M, cnt, st)
    for j in range(5):
        w = cnt[j]
        d = (w*E).sum()/(w*M).sum()
        v = 0.
        for h in range(3):
            g = st == h
            r = E[g] - d*M[g]
            v += g.sum()/(g.sum() - 1)*(w[g]*(r - (w[g]*r).sum()/g.sum())**2).sum()
        assert b.d_star[j, 0] == pytest.approx(d, rel=1e-12)
        assert b.se_star[j, 0] == pytest.approx(np.sqrt(v)/(w*M).sum(), rel=1e-9)
    r = E - b.d_hat[0]*M
    v = sum((st == h).sum()/((st == h).sum() - 1)*((r[st == h] - r[st == h].mean())**2).sum() for h in range(3))
    assert b.se_hat[0] == pytest.approx(np.sqrt(v)/M.sum(), rel=1e-12)
    flat = stats.multinomial_draws(rng, st.size, 50)
    assert np.array_equal(stats.boot_ratio(E, M, flat).se_star, stats.boot_ratio(E, M, flat, np.zeros(st.size)).se_star)
    with pytest.raises(ValueError):
        stats.boot_ratio(E, M, flat, st)                           # counts that cross strata are refused


# ---- judging ----

def _world(units=("K", "C"), seed=3, scene_scale=None):
    rng = np.random.default_rng(seed)
    truths, win = {}, {}
    for name in units:
        u = R.unit(name)
        labels = np.repeat(np.asarray(u.scenes), R.N_PER_SCENE)
        n = labels.size
        for s in J.slots_of([name]):
            den, cl = synthetic.windows(rng, n, 5 if s.horizon == 8 else 3,
                                        empty_fraction={"QA2": .2, "QA1coll": .5}.get(s.quantity, 0.))
            den = den*np.asarray([(scene_scale or {}).get(x, 1.) for x in labels])[cl]
            truths[s] = J.SlotTruth(np.arange(n), stats.cluster_sums(den, cl, n), labels)
            win[s] = (den, cl, n, labels)
    counts = J.registered_counts(truths, units)
    return rng, truths, win, counts


@pytest.fixture(scope="module")
def world():
    return _world()


def _answers(world, D, slots=None, seeds=SEEDS, by_scene=None, **kw):
    rng, truths, win, _ = world
    out = {}
    for s in slots or truths:
        den, cl, n, labels = win[s]
        d = D[s.key] if isinstance(D, dict) else D
        if by_scene:                                               # scene-specific level: scale that scene's errors
            f = np.asarray([by_scene.get(x, 1.) for x in labels])
            e1, e2 = synthetic.answer(rng, den, cl, n, d, seeds=len(seeds), **kw)
            e1, e2 = e1*f, e2*f
        else:
            e1, e2 = synthetic.answer(rng, den, cl, n, d, seeds=len(seeds), **kw)
        out[s] = J.Answer(seeds, truths[s].trajectory_ids, e1, e2)
    return out


def _cert(slots, tier=.15, uncertified=()):
    return {s: J.CertifiedSlot(s.key not in uncertified, tier, coverage_ok=True) for s in slots}


def test_system_absolute_pass_fail_and_families(world):
    _, truths, _, counts = world
    slots = J.slots_of(["K", "C"])
    res, summ = J.judge_absolute("A1", _answers(world, .07), truths, _cert(slots), counts, ["K", "C"])
    assert all(x.status == J.PASS for x in res) and not summ["exploratory"]
    assert summ["families"] == [[s.key for s in J.slots_of(["K"])], [s.key for s in J.slots_of(["C"])]]
    res, _ = J.judge_absolute("A3", _answers(world, .45), truths, _cert(slots), counts, ["K", "C"])
    assert all(x.status == J.FAIL for x in res)
    # per-scene descriptive values are reported, weights sum to 1
    per = res[0].diagnostics["per_scene_D"]
    assert set(per) == {"K1", "K2", "K3"} and sum(v["weight"] for v in per.values()) == pytest.approx(1.)


def test_holm_is_per_system(world):
    # the same K answers give the same K results whether or not C is judged (and whatever C's p-values are)
    _, truths, _, counts = world
    a = _answers(world, .12)
    k_only, _ = J.judge_absolute("A1", a, truths, _cert(J.slots_of(["K", "C"])), counts, ["K"])
    both, _ = J.judge_absolute("A1", a, truths, _cert(J.slots_of(["K", "C"]), uncertified=("C/QA1/T8",)), counts,
                               ["K", "C"])
    for x, y in zip(k_only, both[:4]):
        assert x.p_pass_holm == y.p_pass_holm and x.status == y.status
    # inside K the Holm multiplier is 4, not 10
    ps = [x.p_pass for x in k_only]
    assert min(x.p_pass_holm for x in k_only) == pytest.approx(min(1., 4*min(ps)))


def test_system_inputs_checked(world):
    _, truths, win, counts = world
    a = _answers(world, .07)
    # unregistered counts -> exploratory
    bad = dict(counts, K=R.system_draws(R.unit("K"), R.strata_ids(R.unit("K"), truths[J.slots_of(["K"])[0]].strata),
                                        stats.B, seed=1))
    res, summ = J.judge_absolute("A1", a, truths, _cert(J.slots_of(["K"])), bad, ["K"])
    assert summ["exploratory"] and all(x.status == J.EXPLORATORY for x in res)
    # C4 trajectories in a pooled C cell are refused
    s = J.slots_of(["C"])[0]
    lab = truths[s].strata.copy()
    lab[:3] = "C4"
    t2 = dict(truths)
    for x in J.slots_of(["C"]):
        t2[x] = J.SlotTruth(truths[x].trajectory_ids, truths[x].M, lab)
    with pytest.raises(ValueError, match="pooled headline mixture"):
        J.judge_absolute("A1", a, t2, _cert(J.slots_of(["C"])), counts, ["C"])
    # missing strata -> unstratified, exploratory
    t3 = dict(truths)
    for x in J.slots_of(["K"]):
        t3[x] = J.SlotTruth(truths[x].trajectory_ids, truths[x].M)
    res, summ = J.judge_absolute("A1", a, t3, _cert(J.slots_of(["K"])), counts, ["K"])
    assert any("stratum labels" in w for w in summ["exploratory_reasons"])


def test_comparison_factorial_and_sentences(world):
    _, truths, _, counts = world
    slots = J.slots_of(["K"])
    cert = _cert(slots)
    answers = {"A1": _answers(world, .06, slots), "A3": _answers(world, .13, slots),
               "A2": _answers(world, .07, slots), "A4": _answers(world, .10, slots)}
    a1, _ = J.judge_absolute("A1", answers["A1"], truths, cert, counts, ["K"])
    a3, _ = J.judge_absolute("A3", answers["A3"], truths, cert, counts, ["K"])
    a2, _ = J.judge_absolute("A2", answers["A2"], truths, cert, counts, ["K"])
    comp = J.judge_comparison("A1_vs_A3", "A1", "A3", answers, truths, cert, counts, ["K"])
    assert all(x.status == J.WIN for x in comp)
    st = J.scene_statement("K", a1, comp, cert, comparator=a3)
    assert st["statement"] == "better_dynamics" and st["scene_sign_qualifications"] == []
    by, credit = J.judge_factorial(answers, truths, cert, counts, scenes=("K",))
    assert set(credit) == {s.key for s in slots} and len(by["sigma_L"]) == 4
    noc = J.not_only_consistency("K", st, credit, a2, by["lambda_TF"])
    assert noc["conditions"]["i_better_than_A3"]
    with pytest.raises(ValueError):
        J.judge_factorial(answers, truths, cert, counts, scenes=("K", "C"))
    # scene sign qualification: TF better than LF-full in scene K2 only
    answers["A3"] = _answers(world, .13, slots, by_scene={"K2": .3})
    comp = J.judge_comparison("A1_vs_A3", "A1", "A3", answers, truths, cert, counts, ["K"])
    st = J.scene_statement("K", a1, comp, cert)
    assert {q["scene"] for q in st["scene_sign_qualifications"]} == {"K2"}
    # subset sentence needs all five systems
    sub = J.subset_statement({"K": {"statement": "better_dynamics"}}, cert)
    assert not sub["holds"] and sub["missing_systems"] == ["N", "C", "R", "O"]
    full = {u: {"statement": "better_dynamics", "exploratory": False} for u in J.SYSTEMS}
    allc = _cert(J.SYSTEM_SLOTS)
    assert J.subset_statement(full, allc)["holds"] and J.subset_statement(full, allc)["cells_wording"] == "certified"
    allc[J.SYSTEM_SLOTS[5]] = J.CertifiedSlot(False, .15)
    assert J.subset_statement(full, allc)["uncertified_slots"] == [J.SYSTEM_SLOTS[5].key]


def test_stratified_se_smaller_for_heterogeneous_scenes():
    # scenes with very different error levels: stratification removes the between-scene part of the variance
    w = _world(("K",), seed=5)
    a = _answers(w, .1, by_scene={"K1": .3, "K3": 3.})
    s = J.slots_of(["K"])[0]
    t = w[1][s]
    e = a[s].E1.mean(0)
    st = R.strata_ids(R.unit("K"), t.strata)
    strat = stats.boot_ratio(e, t.M, w[3]["K"], st).se_hat[0]
    flat = stats.boot_ratio(e, t.M, stats.multinomial_draws(np.random.default_rng(0), t.M.size, 10)).se_hat[0]
    assert strat < flat


# ---- certification per system ----

def test_system_certification_per_family():
    inp = synthetic.system_certification_inputs(("K", "C"), seed=1, per_scene=60)
    sim = C.simulate(inp, 7, draws=20, boot=100, units=("K", "C"))
    assert sim.meta["n_test_by_unit"] == {"K": 180, "C": 240} and sim.meta["units"] == ["K", "C"]
    rec = C.assign_tiers(sim)
    assert rec["units"] == ["K", "C"] and set(rec["all_tau"]) == {"K", "C"}
    assert len(rec["all_tau"]["K"]) == 16 and len(rec["all_tau"]["C"]) == 64
    assert not rec["formal_monte_carlo"]
    assert [e["slot"] for e in rec["slots"]] == [s.key for s in J.slots_of(["K", "C"])]
    # per-family selection equals the joint selection restricted to that family
    rk = C.assign_tiers(C.simulate({s: inp[s] for s in J.slots_of(["K"])}, 7, draws=20, boot=100, units=("K",)))
    assert rk["selected_tau"] == rec["selected_tau"][:4]
    assert [e["certified"] for e in rk["slots"]] == [e["certified"] for e in rec["slots"][:4]]
    # the test-like sets take the registered allocation within strata: a stratum without support is refused
    with pytest.raises(ValueError, match="no certification"):
        C.simulate(inp, 7, draws=2, boot=10, units=("K", "C"), allocation={"K": {"K1": 60, "K9": 5}})
    with pytest.raises(ValueError, match="exactly the headline slots"):
        C.simulate({s: inp[s] for s in J.slots_of(["K"])}, 7, draws=2, boot=10, units=("K", "C"))


def test_system_record_and_coverage():
    inp = synthetic.system_certification_inputs(("R",), seed=2, per_scene=40)
    rec = C.assign_tiers(C.simulate(inp, 3, draws=10, boot=50, units=("R",)))
    iv, meta = C.borderline_intervals(inp, rec, 9, outer=3, inner=5)
    rec = C.annotate_borderline(rec, iv, meta)
    slots = J.slots_of(["R"])
    ok = {"applicable": True, "trajectories": 80, "retained": 90, "legal": 100}
    checks = {s.key: C.coverage_system(s, 300, 120, {"R1": ok, "R2": ok}) for s in slots}
    assert all(v[0] for v in checks.values())
    rec = C.annotate_coverage(rec, checks)
    with pytest.raises(ValueError, match="not formal"):
        C.certified_slots(rec)
    cs = C.certified_slots(rec, allow_development=True)
    assert set(cs) == set(slots) and all(v.development and v.coverage_ok for v in cs.values())
    # coverage rules (supplementary 5.3, 4.3)
    s = J.slots_of(["C"])[4]                                        # C/QA1coll/T8
    sc = {x: ok for x in R.unit("C").scenes}
    assert C.coverage_system(s, 100, 50, sc)[0] and not C.coverage_system(s, 99, 50, sc)[0]
    q = J.slots_of(["C"])[0]
    assert not C.coverage_system(q, 100, 59, sc)[0]
    sc2 = dict(sc, C2={"applicable": True, "trajectories": 49, "retained": 90, "legal": 100})
    assert "under-covered (scene C2): trajectories<50" in C.coverage_system(q, 500, 200, sc2)[1]
    sc3 = dict(sc, C2={"applicable": True, "trajectories": 80, "retained": 49, "legal": 100})
    assert not C.coverage_system(q, 500, 200, sc3)[0]
    sc4 = dict(sc, C2={"applicable": False})
    ok4, why = C.coverage_system(s, 300, 100, sc4)
    assert ok4 and any("structurally inapplicable" in w for w in why)


def test_registered_streams_and_stratified_judging(world):
    # system k resamples with SeedSequence([20261215, k]) within its collapsed strata (supplementary 6, amendment 6)
    _, truths, _, counts = world
    s = J.slots_of(["K"])[0]
    st = R.strata_ids(R.unit("K"), truths[s].strata)
    exp = R.stratified_counts(np.random.default_rng(np.random.SeedSequence([20261215, 1])), st, stats.B)
    assert np.array_equal(counts["K"], exp)
    assert not np.array_equal(R.system_draws(R.unit("N"), st, 5), R.system_draws(R.unit("K"), st, 5))
    # the judge uses the stratified standard error
    a = _answers(world, .1, [s])
    res, _ = J.judge_absolute("A1", {**_answers(world, .1, J.slots_of(["K"])), **a}, truths,
                              _cert(J.slots_of(["K"])), counts, ["K"])
    b = stats.boot_ratio(a[s].E1.mean(0), truths[s].M, counts["K"], st)
    assert res[0].se == pytest.approx(b.se_hat[0], rel=1e-12)
    flat = stats.boot_ratio(a[s].E1.mean(0), truths[s].M, counts["K"][:, :]*0 + 1)
    assert res[0].se != pytest.approx(flat.se_hat[0], rel=1e-6)

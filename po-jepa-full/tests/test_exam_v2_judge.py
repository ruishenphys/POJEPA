"""Exam v2 judgement: pass / fail / cannot judge, comparisons, 2x2, scene sentences (prereg v2.0 12.5, 12.6)."""
import numpy as np
import pytest

from po_jepa.physics_exam_v2 import judge as J
from po_jepa.physics_exam_v2 import stats, synthetic

N = 200
SEEDS = (1703, 1704, 1705)


@pytest.fixture(scope="module")
def world_base():
    rng = np.random.default_rng(11)
    truths, win = {}, {}
    for s in J.SLOTS:
        den, cl = synthetic.windows(rng, N, 5 if s.horizon == 8 else 3, empty_fraction=.2 if s.quantity == "QA2" else 0)
        truths[s] = J.SlotTruth(np.arange(100, 100 + N), stats.cluster_sums(den, cl, N))
        win[s] = (den, cl)
    counts = stats.scene_draws({sc: N for sc in J.SCENES})        # the registered draws (B = 10000)
    return rng.bit_generator.state, truths, win, counts


@pytest.fixture
def world(world_base):
    """Per test: a fresh rng at the same state (the one right after the shared windows were drawn), so a test's answers
    do not depend on which tests ran before it in the module or on the xdist schedule (Codex E3-fix1 F6). The windows,
    truths and registered draws stay module-scoped (read only)."""
    state, truths, win, counts = world_base
    rng = np.random.Generator(np.random.PCG64())
    rng.bit_generator.state = state
    return rng, truths, win, counts


def test_world_rng_is_independent_of_test_order(world, world_base):
    """F6 regression: whatever an earlier test drew, every test starts from the same rng state."""
    assert world[0].bit_generator.state == world_base[0]
    world[0].random(1000)


def make(world, D, seeds=SEEDS, spread=0., r2_factor=1., slots=J.SLOTS, **kw):
    rng, truths, win, _ = world
    out = {}
    for s in slots:
        den, cl = win[s]
        d = D[s.key] if isinstance(D, dict) else D
        e1, e2 = synthetic.answer(rng, den, cl, N, d, seeds=len(seeds), seed_spread=spread, **kw)
        out[s] = J.Answer(seeds, truths[s].trajectory_ids, e1, e2*r2_factor)
    return out


def cert_all(tier=.15, uncertified=()):
    return {s: J.CertifiedSlot(s.key not in uncertified, tier, "" if s.key not in uncertified else "feasibility_sar",
                               coverage_ok=True) for s in J.SLOTS}


def by_key(results):
    return {x.slot.key: x for x in results}


def test_slot_order_fixed():
    assert [s.key for s in J.SLOTS] == [
        "double_well/QA1/T8", "double_well/QA1/T16", "double_well/QA2/T8", "double_well/QA2/T16",
        "pendulum/QA1/T8", "pendulum/QA1/T16", "pendulum/QA2/T8", "pendulum/QA2/T16"]


def test_good_arm_passes_bad_arm_fails(world):
    _, truths, _, counts = world
    res, summ = J.judge_absolute("A1", make(world, .07), truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.PASS for x in res)
    assert not summ["exploratory"]
    res, _ = J.judge_absolute("A3", make(world, .4), truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.FAIL for x in res)
    res, _ = J.judge_absolute("A3", make(world, .15), truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.CANNOT for x in res)


def test_pass_needs_every_seed_within_tier(world):
    _, truths, _, counts = world
    # seed spread: seeds at about .07, .11, .15+ -> pooled passes, the last seed is above the tier
    res, _ = J.judge_absolute("A1", make(world, .11, spread=.45), truths, cert_all(), counts, J.SCENES)
    assert any(x.status == J.CANNOT and "seed" in x.reason for x in res)
    for x in res:
        if x.status == J.PASS:
            assert max(x.seed_d.values()) <= .15


def test_reader_sensitive(world):
    _, truths, _, counts = world
    res, _ = J.judge_absolute("A1", make(world, .07, r2_factor=3.), truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.READER for x in res)
    res, _ = J.judge_absolute("A3", make(world, .4, r2_factor=.2), truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.READER for x in res)


def test_uncertified_slot_is_placeholder_family_stays_eight(world):
    _, truths, _, counts = world
    ans = make(world, .07)
    res, summ = J.judge_absolute("A1", ans, truths, cert_all(uncertified=("pendulum/QA2/T16",)), counts, J.SCENES)
    assert len(summ["family"]) == 8
    x = by_key(res)["pendulum/QA2/T16"]
    assert x.status == J.NOT_CERTIFIED and x.p_pass == 1. and x.p_pass_holm == 1.
    # the smallest p of the family is adjusted by 8, not 7
    ps = np.array([y.p_pass for y in res])
    i = int(np.argmin(ps))
    assert res[i].p_pass_holm == pytest.approx(min(1., 8*ps[i]))


def test_incomplete_answer_is_placeholder_not_shrink(world):
    _, truths, _, counts = world
    ans = make(world, .07)
    s = J.SLOTS[3]
    ans[s] = J.Answer(SEEDS, truths[s].trajectory_ids, ans[s].E1, ans[s].E2, complete=False)
    del ans[J.SLOTS[5]]
    res, summ = J.judge_absolute("A1", ans, truths, cert_all(), counts, J.SCENES)
    k = by_key(res)
    assert k[s.key].status == J.INCOMPLETE and k[J.SLOTS[5].key].status == J.INCOMPLETE
    assert len(summ["family"]) == 8 and k[s.key].p_pass == 1.
    s2 = J.SLOTS[6]
    ans[s2] = J.Answer(SEEDS, truths[s2].trajectory_ids, ans[s2].E1, None)
    res, _ = J.judge_absolute("A1", ans, truths, cert_all(), counts, J.SCENES)
    assert by_key(res)[s2.key].status == J.INCOMPLETE


def test_dw_only_arm_family_of_four(world):
    _, truths, _, counts = world
    res, summ = J.judge_absolute("A6", make(world, .07), truths, cert_all(), counts, ["double_well"])
    assert len(res) == 4 and all(x.slot.scene == "double_well" for x in res)


def test_misaligned_trajectories_raise(world):
    _, truths, _, counts = world
    ans = make(world, .07)
    s = J.SLOTS[0]
    ans[s] = J.Answer(SEEDS, truths[s].trajectory_ids[::-1], ans[s].E1, ans[s].E2)
    with pytest.raises(ValueError):
        J.judge_absolute("A1", ans, truths, cert_all(), counts, J.SCENES)


def test_constant_predictor_exact_fail(world):
    _, truths, _, counts = world
    ans = {}
    for s in J.SLOTS:
        M = truths[s].M
        ans[s] = J.Answer(SEEDS, truths[s].trajectory_ids, np.tile(M, (3, 1)), np.tile(M, (3, 1)),
                          window_equal_denominator=True)
    res, _ = J.judge_absolute("N1", ans, truths, cert_all(.30), counts, J.SCENES)
    assert all(x.status == J.FAIL and x.d_hat == 1. and x.p_fail == 0. for x in res)
    s = J.SLOTS[0]
    ans[s] = J.Answer(SEEDS, truths[s].trajectory_ids, np.tile(truths[s].M*1.01, (3, 1)), np.tile(truths[s].M, (3, 1)),
                      window_equal_denominator=True)
    with pytest.raises(ValueError):
        J.judge_absolute("N1", ans, truths, cert_all(), counts, J.SCENES)


def test_comparison_win_loss_and_seed_pairing(world):
    _, truths, _, counts = world
    a1, a3 = make(world, .07), make(world, .14)
    answers = {"A1": a1, "A3": a3}
    rows = J.judge_comparison("A1_vs_A3", "A1", "A3", answers, truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.WIN and x.delta > 0 for x in rows)
    rows = J.judge_comparison("A3_vs_A1", "A3", "A1", answers, truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.LOSS for x in rows)
    # seeds listed in another order are paired by id
    re = {s: J.Answer(a.seeds[::-1], a.trajectory_ids, a.E1[::-1], a.E2[::-1]) for s, a in a3.items()}
    rows2 = J.judge_comparison("A1_vs_A3", "A1", "A3", {"A1": a1, "A3": re}, truths, cert_all(), counts, J.SCENES)
    rows1 = J.judge_comparison("A1_vs_A3", "A1", "A3", answers, truths, cert_all(), counts, J.SCENES)
    for x, y in zip(rows1, rows2):
        assert x.seed_delta == pytest.approx(y.seed_delta) and x.p_win == y.p_win


def test_conditional_version_pairs_by_position(world):
    _, truths, _, counts = world
    a1, a3 = make(world, .07), make(world, .14)
    # conditional version: A3's kept runs are 1703, 1705, 1706 -> positions 1, 2, 3 pair with 1703, 1704, 1705
    cond = {s: J.Answer((1706, 1703, 1705), a.trajectory_ids, a.E1[[2, 0, 1]], a.E2[[2, 0, 1]]) for s, a in a3.items()}
    rows = J.judge_comparison("A1_vs_A3", "A1", "A3", {"A1": a1, "A3": cond}, truths, cert_all(), counts, J.SCENES)
    assert list(rows[0].seed_delta) == ["1703-1703", "1704-1705", "1705-1706"]
    for x in rows:
        M = truths[x.slot].M
        e1, e3 = a1[x.slot].E1, a3[x.slot].E1            # a3 rows are the runs now labelled 1703, 1705, 1706
        assert list(x.seed_delta.values()) == pytest.approx([stats.ratio(e3[j] - e1[j], M) for j in range(3)])
    two = {s: J.Answer((1703, 1704), a.trajectory_ids, a.E1[:2], a.E2[:2]) for s, a in a3.items()}
    rows = J.judge_comparison("A1_vs_A3", "A1", "A3", {"A1": a1, "A3": two}, truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.INCOMPLETE for x in rows)


def test_comparison_identical_arms_not_separated(world):
    _, truths, _, counts = world
    a = make(world, .1)
    rows = J.judge_comparison("A1_vs_A3", "A1", "A3", {"A1": a, "A3": a}, truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.NOT_SEPARATED and x.p_win == 1. and x.p_loss == 1. for x in rows)


def test_comparison_seed_disagreement_and_r2(world):
    _, truths, _, counts = world
    rng = world[0]
    a1 = make(world, .1)
    a3 = {}
    for s, a in a1.items():   # A3 better in two seeds by a lot, worse in one seed: pooled may win, seeds disagree
        e1 = a.E1*np.array([[1.6], [1.6], [.9]])
        a3[s] = J.Answer(SEEDS, a.trajectory_ids, e1, a.E2*1.4)
    rows = J.judge_comparison("A1_vs_A3", "A1", "A3", {"A1": a1, "A3": a3}, truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.NOT_SEPARATED for x in rows)
    assert any("seeds" in x.reason for x in rows)
    a3 = {s: J.Answer(SEEDS, a.trajectory_ids, a.E1*1.5, a.E2*.8) for s, a in a1.items()}
    rows = J.judge_comparison("A1_vs_A3", "A1", "A3", {"A1": a1, "A3": a3}, truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.NOT_SEPARATED and "R2" in x.reason for x in rows)


def test_comparison_uncertified_placeholder(world):
    _, truths, _, counts = world
    answers = {"A1": make(world, .07), "A3": make(world, .14)}
    rows = J.judge_comparison("A1_vs_A3", "A1", "A3", answers, truths, cert_all(uncertified=("double_well/QA1/T8",)),
                              counts, J.SCENES)
    assert rows[0].status == J.NOT_CERTIFIED and rows[0].p_win == 1.
    assert len(rows) == 8


def test_factorial_credit_and_excluded_a4(world):
    _, truths, _, counts = world
    answers = {"A1": make(world, .06), "A2": make(world, .09), "A3": make(world, .16), "A4": make(world, .13)}
    rows, credit = J.judge_factorial(answers, truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.WIN for x in rows["sigma_0"]) and all(x.status == J.WIN for x in rows["sigma_L"])
    assert all(c["status"] == "holds" for c in credit.values())
    for k, c in credit.items():
        i = [s.key for s in J.SLOTS].index(k)
        assert c["p_iut"] == max(rows["sigma_L"][i].p_win_holm, rows["sigma_0"][i].p_win_holm)
    # family is 32 per direction: adjusted p of the smallest raw p is 32 x raw
    allrows = [x for c in J.CONTRASTS for x in rows[c]]
    ps = np.array([x.p_win for x in allrows])
    assert allrows[int(np.argmin(ps))].p_win_holm == pytest.approx(min(1., 32*ps.min()))
    rows, credit = J.judge_factorial(answers, truths, cert_all(), counts, J.SCENES, excluded=("A4",))
    assert all(x.status == J.NOT_REPORTED and x.p_win == 1. for c in ("sigma_L", "lambda_TF") for x in rows[c])
    assert all(c["status"] == J.NOT_REPORTED for c in credit.values())
    assert all(x.status == J.WIN for x in rows["sigma_0"])


def test_factorial_credit_needs_both_contrasts(world):
    _, truths, _, counts = world
    answers = {"A1": make(world, .06), "A2": make(world, .14), "A3": make(world, .14), "A4": make(world, .13)}
    rows, credit = J.judge_factorial(answers, truths, cert_all(), counts, J.SCENES)
    assert all(c["status"] == "not_shown" for c in credit.values())    # sigma_0 = D(A3) - D(A2) ~ 0


def test_credit_needs_sigma0_significant_not_only_signs(world):
    # sigma_0 has positive seeds and R2 but no significance: credit must not hold even though sigma_L wins
    _, truths, _, counts = world
    rng = np.random.default_rng(21)
    a2, a3 = {}, {}
    for s in J.SLOTS:
        M = truths[s].M
        base = .1*M*(1 + np.clip(.1*rng.standard_normal((3, N)), -.2, .2))     # >= 0.08 M
        a2[s] = a = J.Answer(SEEDS, truths[s].trajectory_ids, base, base*1.01)
        z = np.clip(rng.standard_normal(N), -1.4, 1.4)
        z -= (z*M).sum()/M.sum()
        off = (.002 + .05*z)*M
        a3[s] = J.Answer(SEEDS, a.trajectory_ids, a.E1 + off, a.E2 + off)
    answers = {"A1": make(world, .06), "A2": a2, "A3": a3, "A4": make(world, .13)}
    rows, credit = J.judge_factorial(answers, truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.WIN for x in rows["sigma_L"])
    assert all(all(v > 0 for v in x.seed_delta.values()) and x.delta_r2 > 0 for x in rows["sigma_0"])
    assert all(x.status == J.NOT_SEPARATED for x in rows["sigma_0"])
    assert all(c["status"] == "not_shown" for c in credit.values())


def test_scene_statements(world):
    _, truths, _, counts = world
    cert = cert_all()
    a1 = make(world, .06)
    answers = {"A1": a1, "A3": make(world, .25)}
    r1, _ = J.judge_absolute("A1", a1, truths, cert, counts, J.SCENES)
    r3, _ = J.judge_absolute("A3", answers["A3"], truths, cert, counts, J.SCENES)
    comp = J.judge_comparison("A1_vs_A3", "A1", "A3", answers, truths, cert, counts, J.SCENES)
    st = J.scene_statement("double_well", r1, comp, cert, comparator=r3)
    assert st["statement"] == "better_dynamics" and len(st["comparator_exceeds_tolerance"]) == 4
    st = J.scene_statement("double_well", r1, comp, cert, comparator_ok=False)
    assert st["statement"] == "better_dynamics_withheld_comparator_collapse"
    cert2 = cert_all(uncertified=("pendulum/QA1/T8",))
    assert J.scene_statement("pendulum", r1, comp, cert2)["statement"] == "cells_only"
    cert3 = {s: J.CertifiedSlot(True, .15, coverage_ok=s.key != "double_well/QA2/T8") for s in J.SLOTS}
    assert J.scene_statement("double_well", r1, comp, cert3)["statement"] == "cells_only"
    # A1 wins everywhere but does not pass everywhere
    a1b = make(world, .15)
    r1b, _ = J.judge_absolute("A1", a1b, truths, cert, counts, J.SCENES)
    compb = J.judge_comparison("A1_vs_A3", "A1", "A3", {"A1": a1b, "A3": answers["A3"]}, truths, cert, counts, J.SCENES)
    assert J.scene_statement("pendulum", r1b, compb, cert)["statement"] == "more_accurate_all_cells_standard_met_in_some"
    # both pass, not separated
    a3c = make(world, .06)
    compc = J.judge_comparison("A1_vs_A3", "A1", "A3", {"A1": a1, "A3": a3c}, truths, cert, counts, J.SCENES)
    r3c, _ = J.judge_absolute("A3", a3c, truths, cert, counts, J.SCENES)
    st = J.scene_statement("pendulum", r1, compc, cert, comparator=r3c)
    assert st["statement"] == "meets_standard" and len(st["both_meet_not_separated"]) >= 1     # no win: no 'more accurate' clause


def test_not_only_consistency(world):
    _, truths, _, counts = world
    cert = cert_all()
    answers = {"A1": make(world, .06), "A2": make(world, .09), "A3": make(world, .2), "A4": make(world, .16)}
    res = {a: J.judge_absolute(a, answers[a], truths, cert, counts, J.SCENES)[0] for a in answers}
    comp = J.judge_comparison("A1_vs_A3", "A1", "A3", answers, truths, cert, counts, J.SCENES)
    rows, credit = J.judge_factorial(answers, truths, cert, counts, J.SCENES)
    st = J.scene_statement("double_well", res["A1"], comp, cert)
    out = J.not_only_consistency("double_well", st, credit, res["A2"], rows["lambda_TF"])
    assert out["holds"] and not out["a2_clause"]
    # A2 not passing -> sentence withheld, A2 clause written
    a2bad = [J.SlotResult(x.slot, J.CANNOT) for x in res["A2"]]
    out = J.not_only_consistency("double_well", st, credit, a2bad, rows["lambda_TF"])
    assert not out["holds"] and out["a2_clause"]
    # an A4-dragged-down cell (lambda_TF loss) blocks the sentence
    ltf = [J.ContrastResult(x.name, x.slot, J.LOSS) for x in rows["lambda_TF"]]
    assert not J.not_only_consistency("double_well", st, credit, res["A2"], ltf)["holds"]


def test_two_seeds_exploratory(world):
    _, truths, _, counts = world
    _, summ = J.judge_absolute("A1", make(world, .07, seeds=(1703, 1704)), truths, cert_all(), counts, J.SCENES)
    assert summ["exploratory"]
    res, _ = J.judge_absolute("A1", make(world, .07, seeds=(1703, 1704)), truths, cert_all(), counts, J.SCENES)
    assert all(x.status == J.EXPLORATORY and x.exploratory_status == J.PASS for x in res)


def test_exploratory_blocks_comparisons_credit_and_sentences(world):
    _, truths, _, counts = world
    two = (1703, 1704)
    answers = {"A1": make(world, .06, seeds=two), "A2": make(world, .09, seeds=two), "A3": make(world, .2, seeds=two),
               "A4": make(world, .16, seeds=two)}
    cert = cert_all()
    r1, _ = J.judge_absolute("A1", answers["A1"], truths, cert, counts, J.SCENES)
    comp = J.judge_comparison("A1_vs_A3", "A1", "A3", answers, truths, cert, counts, J.SCENES)
    assert all(x.status == J.EXPLORATORY and x.exploratory_status == J.WIN for x in comp)
    rows, credit = J.judge_factorial(answers, truths, cert, counts, J.SCENES)
    assert all(c["status"] == J.EXPLORATORY and c["exploratory_status"] == "holds" for c in credit.values())
    st = J.scene_statement("double_well", r1, comp, cert)
    assert st["statement"] == "exploratory_only"
    r2, _ = J.judge_absolute("A2", answers["A2"], truths, cert, counts, J.SCENES)
    out = J.not_only_consistency("double_well", st, credit, r2, rows["lambda_TF"])
    assert not out["holds"] and not out["a2_clause"] and out["exploratory"]


def test_development_certification_is_exploratory(world):
    _, truths, _, counts = world
    cert = {s: J.CertifiedSlot(True, .15, coverage_ok=True, development=True) for s in J.SLOTS}
    res, summ = J.judge_absolute("A1", make(world, .07), truths, cert, counts, J.SCENES)
    assert all(x.status == J.EXPLORATORY for x in res)
    assert summ["exploratory"] and "development certification record" in summ["exploratory_reasons"]


def test_non_registered_resampling_is_exploratory(world):
    _, truths, _, _ = world
    small = stats.scene_draws({sc: N for sc in J.SCENES}, draws=999)
    other = stats.scene_draws({sc: N for sc in J.SCENES}, seed=1)
    cert = cert_all()
    for counts in (small, other):
        answers = {"A1": make(world, .06), "A2": make(world, .09), "A3": make(world, .2), "A4": make(world, .16)}
        r1, summ = J.judge_absolute("A1", answers["A1"], truths, cert, counts, J.SCENES)
        assert summ["exploratory"] and all(x.status == J.EXPLORATORY and x.exploratory_status == J.PASS for x in r1)
        comp = J.judge_comparison("A1_vs_A3", "A1", "A3", answers, truths, cert, counts, J.SCENES)
        assert all(x.status == J.EXPLORATORY for x in comp)
        _, credit = J.judge_factorial(answers, truths, cert, counts)
        assert all(c["status"] == J.EXPLORATORY for c in credit.values())
        assert J.scene_statement("double_well", r1, comp, cert)["statement"] == "exploratory_only"


def test_reader_sensitive_kept_when_seed_also_contradicts(world):
    _, truths, _, counts = world
    ans = make(world, .09, spread=.8, r2_factor=3.)        # seeds ~ .018, .09, .162; R2 ~ .27
    res, _ = J.judge_absolute("A1", ans, truths, cert_all(), counts, J.SCENES)
    hit = [x for x in res if x.reason.startswith("R1 rejects D >= r") and "seed" in x.reason]
    assert hit and all(x.status == J.READER for x in hit)


def test_meets_standard_without_any_win(world):
    _, truths, _, counts = world
    cert = cert_all()
    a1 = make(world, .06)
    r1, _ = J.judge_absolute("A1", a1, truths, cert, counts, J.SCENES)
    same = {s: J.Answer(a.seeds, a.trajectory_ids, a.E1, a.E2) for s, a in a1.items()}
    comp = J.judge_comparison("A1_vs_A3", "A1", "A3", {"A1": a1, "A3": same}, truths, cert, counts, J.SCENES)
    assert not any(x.status == J.WIN for x in comp)
    assert J.scene_statement("double_well", r1, comp, cert)["statement"] == "meets_standard"


def test_factorial_family_fixed_at_32(world):
    _, truths, _, counts = world
    with pytest.raises(ValueError):
        J.judge_factorial({}, truths, cert_all(), counts, ("double_well",))
    dw = [s for s in J.SLOTS if s.scene == "double_well"]
    answers = {a: make(world, d, slots=dw) for a, d in (("A1", .06), ("A2", .09), ("A3", .16), ("A4", .13))}
    rows, _ = J.judge_factorial(answers, truths, cert_all(), counts)
    allrows = [x for c in J.CONTRASTS for x in rows[c]]
    assert len(allrows) == 32 and sum(x.status == J.INCOMPLETE for x in allrows) == 16
    ps = np.array([x.p_win for x in allrows])
    assert allrows[int(np.argmin(ps))].p_win_holm == pytest.approx(min(1., 32*ps.min()))


def test_scene_slots_must_share_trajectory_order(world):
    _, truths, _, counts = world
    bad = dict(truths)
    s = J.SLOTS[1]
    perm = np.r_[1, 0, 2:N]
    bad[s] = J.SlotTruth(truths[s].trajectory_ids[perm], truths[s].M[perm])
    with pytest.raises(ValueError):
        J.judge_absolute("A1", make(world, .07), bad, cert_all(), counts, J.SCENES)
    with pytest.raises(ValueError):
        J.judge_comparison("A1_vs_A3", "A1", "A3", {}, bad, cert_all(), counts, J.SCENES)

"""Exam v2 stage E3: answer sheets, scoring from the window table, the certification and judging commands."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from po_jepa.physics_exam_v2 import answers as A
from po_jepa.physics_exam_v2 import judge as J
from po_jepa.physics_exam_v2 import registry as R
from po_jepa.physics_exam_v2 import scoring as S
from po_jepa.physics_exam_v2 import synthetic as Y

TOOLS = Path(__file__).resolve().parents[1]/"tools"/"physics_exam_v2"
sys.path.insert(0, str(TOOLS))


# ---- answer sheet ----

class _Reader:
    def __init__(self, nb):
        self.nb = nb

    def read(self, z):
        z = np.asarray(z)
        return np.repeat(z[:, :1, :], self.nb, axis=1)          # body positions = the feature 'position' token


def _toy(n_traj=4, horizons=(1, 8, 16)):
    """A one-scene table whose features are positions: z[t] = cumulative sum of actions (a 'puck' with velocity)."""
    rng = np.random.default_rng(0)
    rows = {k: [] for k in ("code", "trajectory_id", "start", "horizon", "n_bodies", "eligible", "donor", "u_prime")}
    traj = {}
    for t in range(n_traj):
        u = rng.normal(0, 1, (64, 2))
        z = np.concatenate([np.zeros((1, 2)), np.cumsum(u, 0)])[:, None, :]      # [65, 1, 2]
        traj[t] = (z, u)
        for h in horizons:
            for s in Y.STARTS[h]:
                up = np.zeros((32, 2))
                up[:h] = rng.normal(0, 1, (h, 2))
                rows["code"].append("K1")
                rows["trajectory_id"].append(t)
                rows["start"].append(s)
                rows["horizon"].append(h)
                rows["n_bodies"].append(1)
                rows["eligible"].append(s != 44)
                rows["donor"].append(3 if s != 50 else -1)
                rows["u_prime"].append(up)
    return {k: np.asarray(v) for k, v in rows.items()}, traj


def test_answer_table_rolls_each_row_with_exactly_h_actions():
    table, traj = _toy()
    seen = []

    def predict(zc, uc, uf, starts):
        assert zc.shape[1] == 33 and uc.shape[1] == 32                    # registered context
        seen.append(uf.shape[1])
        # a model that sums every future action it is given (not causal in the future actions)
        return zc[:, -1:, :, :] + np.cumsum(uf, 1)[:, :, None, :]
    sheet = A.answer_table(table, predict, lambda t: traj[t], {"K1": (_Reader(1), _Reader(1))}, lambda zc: "K1",
                           batch=7)
    z = {t: traj[t][0] for t in traj}
    for i in range(len(table["code"])):
        t, s, h = int(table["trajectory_id"][i]), int(table["start"][i]), int(table["horizon"][i])
        np.testing.assert_allclose(sheet.y_r1[i, 0], z[t][s + h, 0])        # own branch = truth at s + H
        if table["eligible"][i] and table["donor"][i] >= 0:
            exp = z[t][s, 0] + table["u_prime"][i][:h].sum(0)
            np.testing.assert_allclose(sheet.ycf_r1[i, 0], exp)
        else:
            assert np.isnan(sheet.ycf_r1[i]).all()
    assert set(seen) <= {1, 8, 16}


def test_answer_sheet_roundtrip(tmp_path):
    cols = Y.window_table("K", per_scene=3)
    sh = Y.answer_sheet(cols, .1)
    sh.meta = {"window_table_sha256": "x"}
    sh.save(tmp_path/"a")
    back = A.AnswerSheet.load(tmp_path/"a")
    assert np.array_equal(back.y_r1, sh.y_r1, equal_nan=True) and back.meta["window_table_sha256"] == "x"
    (tmp_path/"a"/"answer.npz").write_bytes((tmp_path/"a"/"answer.npz").read_bytes()[:-3] + b"xyz")
    with pytest.raises(ValueError, match="sha256"):
        A.AnswerSheet.load(tmp_path/"a")
    with pytest.raises(ValueError, match="duplicate"):
        A.concat([sh, sh])


# ---- scoring ----

def test_scoring_pooled_cells_and_completeness():
    cols = Y.window_table("C", per_scene=40)
    tr = S.truths(cols, "C")
    s = J.slots_of(["C"])
    assert all(t.M.shape == (160,) for t in tr.values())                   # C1, C2, C3, C5 only (C4 per scene)
    assert set(tr[s[0]].strata) == {"C1", "C2", "C3", "C5"}
    sh = {sd: Y.answer_sheet(cols, .1, seed=sd) for sd in (1703, 1704, 1705)}
    an = S.answers(cols, sh, "C")
    for x in s:
        d = an[x].E1.mean(0).sum()/tr[x].M.sum()
        assert .07 < d < .13 and an[x].complete and an[x].E2 is not None
    # QA1coll windows are a subset of QA1 windows (collision flag)
    m1, mc = S.slot_mask(cols, s[0]), S.slot_mask(cols, s[4])
    assert (mc <= m1).all() and mc.sum() < m1.sum()
    # mask equals the E2 rule horizon & keep (& eligible for QA2) on pooled scenes
    pooled = np.isin(cols["code"], R.unit("C").scenes)
    assert np.array_equal(S.slot_mask(cols, s[2]), (cols["horizon"] == 8) & cols["keep_qa2"] & cols["eligible"] & pooled)
    # a missing answer row makes the slot incomplete
    bad = {**sh, 1704: Y.answer_sheet(cols, .1, seed=9, missing=5)}
    an = S.answers(cols, bad, "C")
    assert not an[s[0]].complete
    grid = S.descriptive_grid(cols, sh, "C", horizons=(8, 16))
    scopes = {(g["quantity"], g["scope"]) for g in grid}
    assert ("QA1", "C4") in scopes and ("QA1coll", "pooled") in scopes


def test_scoring_errors_match_definitions():
    cols = Y.window_table("O", per_scene=5, horizons=(8,))
    sh = Y.answer_sheet(cols, .2)
    e1 = S.window_errors(cols, sh, "QA1")
    nb = cols["n_bodies"]
    i = int(np.argmax(nb))
    k = nb[i]
    exp = np.sqrt(((sh.y_r1[i, :k] - cols["y_end"][i, :k])**2).sum())
    assert e1[i] == pytest.approx(exp)
    e2 = S.window_errors(cols, sh, "QA2")
    j = int(np.nonzero((cols["donor"] >= 0) & cols["eligible"])[0][0])
    k = nb[j]
    exp = np.sqrt((((sh.ycf_r1[j, :k] - sh.y_r1[j, :k]) - (cols["y_cf_end"][j, :k] - cols["y_end"][j, :k]))**2).sum())
    assert e2[j] == pytest.approx(exp)
    # system O drops contact windows
    s = J.slots_of(["O"])[0]
    assert not (S.slot_mask(cols, s) & cols["contact"]).any()


# ---- commands ----

def _stamp(unit, split="test", change=None):
    """Metadata of a formal E2 window table (pipeline.stage_windows + windows.apply_filter); `change` overrides keys."""
    from po_jepa.physics_exam_v2.e2 import constants as E2C
    from po_jepa.physics_exam_v2.e2 import pipeline as P
    meta = {"system": unit, "split": split, **P._stamp(E2C.Budget.formal()), "k_sigma": E2C.K_SIGMA,
            "filter": {"k_sigma": E2C.K_SIGMA, "smoke": False}}
    meta.update(change or {})
    return meta


def _save_table(root, unit, cols, split="test", meta=None):
    """Write the synthetic table as E2 does (WindowTable.ARRAYS, incl. y_prev; LC2-fix4 conflict) at <e2>/<unit>/<split>,
    with a formal stamp updated by `meta`. Returns its sha256."""
    from po_jepa.physics_exam_v2.e2.windows import ARRAYS, WindowTable
    t = WindowTable(**{a: cols[a] for a in ARRAYS}, meta=_stamp(unit, split, meta))
    t.save(root/"e2"/R.SYSTEM_DIRNAME[unit]/split)
    return t.sha256()


def _write_unit(root, unit, arms, seeds=(1703, 1704, 1705), per_scene=30, levels=None):
    cols = Y.window_table(unit, per_scene=per_scene)
    if unit == "pendulum":          # E2 holds the pendulum as scene O2 of unit O (<e2>/vibration; Codex E3-fix2 R2)
        o2 = np.full(len(cols["code"]), "O2")
        tsha = _save_table(root, "O", {**cols, "code": o2, "group": o2})
    else:
        tsha = _save_table(root, unit, cols)
    for arm in arms:
        for sd in seeds:
            sh = Y.answer_sheet(cols, (levels or {}).get(arm, .1), seed=sd)
            sh.meta = {"window_table_sha256": tsha}
            sh.save(root/"answers"/R.SYSTEM_DIRNAME[unit]/arm/f"s{sd}")
    return cols


def test_judge_exam_dev_end_to_end(tmp_path):
    import judge_exam
    arms = ("lf_full", "lf_no_consistency", "tf", "tf_consistency")
    lv = {"lf_full": .06, "lf_no_consistency": .07, "tf": .2, "tf_consistency": .12}
    _write_unit(tmp_path, "K", arms, levels=lv)
    _write_unit(tmp_path, "C", ("lf_full", "tf"), levels=lv)
    (tmp_path/"expected.json").write_text(json.dumps({"kinematics": {a: [1703, 1704, 1705] for a in arms},
                                                      "collisions": {"lf_full": [1703, 1704, 1705],
                                                                     "tf": [1703, 1704, 1705, 1706]}}))
    res = judge_exam.main(["--e2", str(tmp_path/"e2"), "--answers", str(tmp_path/"answers"), "--units",
                           "kinematics,collisions", "--expected", str(tmp_path/"expected.json"), "--out",
                           str(tmp_path/"out"), "--dev", "--boot", "200"])
    k = res["units"]["K"]
    assert set(k["absolute"]) == {"A1", "A2", "A3", "A4"} and "factorial" in k
    assert all(x["status"] == "exploratory" for x in k["absolute"]["A1"]["slots"])      # development
    assert k["comparisons"]["A1_vs_A3"][0]["Delta"] > 0
    assert res["units"]["C"]["missing_runs"] == [{"arm": "tf", "seed": 1706}]
    assert not res["subset"]["holds"]
    out = tmp_path/"out"
    for f in ("judgement.json", "conclusions.md", "conclusions.csv"):
        assert (out/f).exists()
    try:
        import matplotlib  # noqa: F401
        assert (out/"figures"/"kinematics_cells.png").exists()
    except ImportError:                                   # figures are optional; the judgement records why
        assert "matplotlib" in json.loads((out/"judgement.json").read_text())["figures"]
    with pytest.raises(SystemExit):                       # formal mode without certification records refuses
        judge_exam.main(["--e2", str(tmp_path/"e2"), "--answers", str(tmp_path/"answers"), "--units", "K",
                         "--out", str(tmp_path/"o2")])
    with pytest.raises(SystemExit):                       # the registered B unless development
        judge_exam.main(["--e2", str(tmp_path/"e2"), "--answers", str(tmp_path/"answers"), "--units", "K",
                         "--out", str(tmp_path/"o3"), "--boot", "100"])


def test_judge_exam_refuses_answers_of_another_table(tmp_path):
    import judge_exam
    _write_unit(tmp_path, "R", ("lf_full",))
    p = tmp_path/"answers"/"rotation"/"lf_full"/"s1703"
    m = json.loads((p/"answer.json").read_text())
    m["window_table_sha256"] = "other"
    (p/"answer.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="different window table"):
        judge_exam.main(["--e2", str(tmp_path/"e2"), "--answers", str(tmp_path/"answers"), "--units", "rotation",
                         "--out", str(tmp_path/"o"), "--dev", "--boot", "100"])


def test_certify_exam_unit_dev():
    import certify_exam
    inp = Y.system_certification_inputs(("N",), seed=4, per_scene=40)
    ok = {"applicable": True, "trajectories": 60, "retained": 80, "legal": 100}
    counts = {s.key: dict(windows=200, trajectories=100, scenes={c: ok for c in R.unit("N").scenes})
              for s in J.slots_of(["N"])}
    del counts["N/QA2/T16"]
    rec = certify_exam.certify_unit(inp, counts, "newton", 1, 2, dict(draws=10, boot=50, outer=2, inner=5))
    assert rec["units"] == ["N"] and set(rec["coverage"]) == {s.key for s in J.slots_of(["N"])}
    assert rec["coverage"]["N/QA2/T16"]["ok"] is False
    cs = __import__("po_jepa.physics_exam_v2.certify", fromlist=["x"]).certified_slots(rec, allow_development=True)
    assert all(v.development for v in cs.values())


# ---- Codex E3-1 fixes ----

from po_jepa.physics_exam_v2 import certify as C          # noqa: E402
from po_jepa.physics_exam_v2 import stats                 # noqa: E402


def test_certify_exam_formal_needs_registered_allocation(tmp_path, monkeypatch):
    """P1 #1: the command reads the frozen raw allocation and passes it on; formal without it is refused."""
    import certify_exam
    seen = []
    monkeypatch.setattr(certify_exam, "hooks", lambda: (lambda e2, u, **k: {}, lambda e2, u, **k: {}))
    monkeypatch.setattr(certify_exam, "certify_unit",
                        lambda *a, allocation=None, **k: seen.append(allocation) or
                        {"sha256": "x", "selected_tau": [], "slots": []})
    base = ["--e2", "e", "--system", "kinematics", "--mc-seed", "1", "--outer-seed", "2", "--out", str(tmp_path/"r.json")]
    with pytest.raises(SystemExit, match="allocation"):
        certify_exam.main(base)
    alloc = {"K1": 200, "K2": 150, "K3": 200}
    (tmp_path/"a.json").write_text(json.dumps({"kinematics": alloc}))
    certify_exam.main(base + ["--allocation", str(tmp_path/"a.json")])
    certify_exam.main(base + ["--dev"])
    assert seen == [alloc, None]


def test_certification_design_recorded_and_formal_size_per_scene():
    """P1 #1 / P2 #2 (WIP of 58fae8e): the record keeps the allocation and collapse map; formal size needs the
    registered allocation and 200 / 200 in every pooled scene, not only the system total."""
    inp = Y.system_certification_inputs(("K",), seed=3, per_scene=200)
    labels = next(iter(inp.values())).strata
    alloc = {lb: int((labels == lb).sum()) for lb in sorted(set(labels.tolist()))}
    sim = C.simulate(inp, 5, draws=3, boot=20, units=("K",), allocation={"K": alloc})
    d = sim.meta["design"]["K"]
    assert d["allocation"] == alloc
    assert d["allocation_registered"] is True
    assert set(d["collapse"]) == set(alloc), d
    assert d["n_certification_by_scene"] == {"K1": 200, "K2": 200, "K3": 200} == d["n_test_by_scene"]
    sim.meta.update(draws=C.MC_DRAWS, boot=stats.B)        # size predicate only (no formal Monte Carlo is run)
    assert C.assign_tiers(sim)["formal_monte_carlo"]
    sim.meta["design"]["K"]["n_certification_by_scene"] = {"K1": 100, "K2": 200, "K3": 300}   # same total 600
    assert not C.assign_tiers(sim)["formal_monte_carlo"]
    sim2 = C.simulate(inp, 5, draws=3, boot=20, units=("K",))                                  # frequencies
    sim2.meta.update(draws=C.MC_DRAWS, boot=stats.B)
    assert not sim2.meta["design"]["K"]["allocation_registered"] and not C.assign_tiers(sim2)["formal_monte_carlo"]
    rec = {"monte_carlo": sim.meta}
    test_labels = np.repeat(["K1", "K2", "K3"], 200)
    assert C.design_problems(rec, "K", test_labels) == []
    assert C.design_problems(rec, "K", test_labels[1:]) and C.design_problems({"monte_carlo": sim2.meta}, "K", test_labels)


def _ident(root, unit, dev=False, split="test"):
    for p in (root/"answers"/R.SYSTEM_DIRNAME[unit]).glob("*/s*"):
        m = json.loads((p/"answer.json").read_text())
        m.update(unit=unit, arm=p.parent.name, seed=int(p.name[1:]), split=split, dev=dev)
        (p/"answer.json").write_text(json.dumps(m))


def _certs(units):
    return {s: J.CertifiedSlot(True, .15, "", True, False) for s in J.slots_of(units)}


def _data(root, unit, expected, dev=True):
    import judge_exam
    cols, _, tsha = judge_exam.load_table(root/"e2", unit, "test", dev=True)
    sheets, _, missing, _, scope = judge_exam.load_sheets(root/"answers", unit, expected, "test", tsha, dev)
    return {"cols": cols, "sheets": sheets, "scope": scope}, missing


def test_judge_missing_runs_keep_scope_and_families(tmp_path):
    """P1 #4: a listed run without a sheet makes its arm incomplete (not a 3-seed formal result); an arm with no sheet at
    all keeps its placeholders and the 2x2 family stays; a unit missing from the manifest is refused."""
    import judge_exam
    arms = ("lf_full", "lf_no_consistency", "tf")
    _write_unit(tmp_path, "K", arms, levels={"lf_full": .05, "tf": .3})
    exp = {"kinematics": {"lf_full": [1703, 1704, 1705], "lf_no_consistency": [1703, 1704, 1705],
                          "tf": [1703, 1704, 1705, 1706], "tf_consistency": [1703, 1704, 1705]}}
    d, missing = _data(tmp_path, "K", exp)
    assert len(missing) == 4
    res = judge_exam.judge_group(["K"], {"K": d}, _certs(["K"]), [], {}, 200)["K"]
    assert set(res["absolute"]) == {"A1", "A2", "A3", "A4"}
    for arm in ("A3", "A4"):
        assert all(x["status"] == "incomplete_answer" for x in res["absolute"][arm]["slots"])
    assert all(x["status"] == "incomplete_answer" for x in res["comparisons"]["A1_vs_A3"])
    assert "contrasts" in res["factorial"] and len(res["factorial"]["credit"]) == len(J.slots_of(["K"]))
    with pytest.raises(SystemExit, match="manifest"):
        judge_exam.load_sheets(tmp_path/"answers", "C", exp)


def test_judge_comparator_premise_needs_evidence(tmp_path):
    """P1 #3: without frozen premise evidence the better-dynamics sentence is withheld (cells kept)."""
    import judge_exam
    _write_unit(tmp_path, "K", ("lf_full", "tf"), per_scene=200, levels={"lf_full": .03, "tf": .4})
    d, _ = _data(tmp_path, "K", None)
    res = judge_exam.judge_group(["K"], {"K": d}, _certs(["K"]), [], {}, stats.B)["K"]
    st = res["statements"]["A1_vs_A3"]
    assert st["comparator_premise_ok"] is False and st["comparator_premise_evidence"] == "missing"
    assert st["statement"] == "better_dynamics_withheld_comparator_collapse"
    res = judge_exam.judge_group(["K"], {"K": d}, _certs(["K"]), [], {"kinematics": {"tf": {"ok": True}}}, stats.B)["K"]
    assert res["statements"]["A1_vs_A3"]["statement"] == "better_dynamics"


def test_judge_exam_formal_gates(tmp_path, monkeypatch):
    """P1 #5 / #6 / #1: formal mode needs the test split, the manifest, the collapse check, E2's verified table, a
    non-development sheet with a matching identity and table sha256, and the record's registered allocation."""
    import judge_exam
    _write_unit(tmp_path, "K", ("lf_full",))
    _ident(tmp_path, "K")
    (tmp_path/"exp.json").write_text(json.dumps({"kinematics": {"lf_full": [1703, 1704, 1705]}}))
    (tmp_path/"col").mkdir()
    (tmp_path/"col"/"excluded.json").write_text("{}")
    full = ["--e2", str(tmp_path/"e2"), "--answers", str(tmp_path/"answers"), "--units", "K", "--out", str(tmp_path/"o"),
            "--expected", str(tmp_path/"exp.json"), "--collapse", str(tmp_path/"col")]
    for argv, msg in ((full + ["--split", "certification"], "test partition"), (full[:8], "manifest"),
                      (full[:10], "collapse")):
        with pytest.raises(SystemExit, match=msg):
            judge_exam.main(argv)
    seen = {}                                        # the table is a formal E2 product, read through E2's checks

    def cert(root, unit, slots, dev):
        seen["ok"] = True
        return _certs([unit]), {}, {"monte_carlo": {"design": {"K": {"allocation_registered": True,
                                                                      "allocation": {"K1": 30, "K2": 30, "K3": 31}}}}}
    monkeypatch.setattr(judge_exam, "certification", cert)
    sheet = tmp_path/"answers"/"kinematics"/"lf_full"/"s1704"/"answer.json"
    good = sheet.read_text()
    for change, msg in (({"dev": True}, "development answer sheet"), ({"window_table_sha256": None}, "window_table"),
                        ({"arm": "tf"}, "arm"), ({"seed": 1703}, "seed"), ({"split": "certification"}, "split")):
        m = json.loads(good)
        m.update(change)
        sheet.write_text(json.dumps(m))
        with pytest.raises(SystemExit, match=msg):
            judge_exam.main(full)
        assert "ok" not in seen
    sheet.write_text(good)
    with pytest.raises(SystemExit, match="registered allocation"):
        judge_exam.main(full)


def test_judge_dev_mode_marks_every_record_development(tmp_path, monkeypatch):
    """P1 #5: --dev never yields formal statuses, even with a formal certification record."""
    import judge_exam
    p = tmp_path/"cert"/"kinematics"
    p.mkdir(parents=True)
    (p/"record.json").write_text("{}")
    monkeypatch.setattr(judge_exam.C, "certified_slots", lambda rec, allow_development=False: _certs(["K"]))
    cs, _, _ = judge_exam.certification(tmp_path/"cert", "K", J.slots_of(["K"]), dev=True)
    assert all(v.development for v in cs.values())
    cs, _, _ = judge_exam.certification(tmp_path/"cert", "K", J.slots_of(["K"]), dev=False)
    assert not any(v.development for v in cs.values())


def test_judge_stage1_scenes_together_form_one_family(tmp_path):
    """P1 #7: double well and pendulum requested together are one 8-slot Holm family, not two 4-slot ones."""
    import judge_exam
    data = {}
    for u in R.STAGE1_SCENES:
        _write_unit(tmp_path, u, ("lf_full",), per_scene=200, seeds=(1703, 1704, 1705))
        data[u], _ = _data(tmp_path, u, None)
    certs = _certs(list(R.STAGE1_SCENES))
    res = judge_exam.judge_group(list(R.STAGE1_SCENES), data, certs, [], {}, 200)
    summ = res["double_well"]["absolute"]["A1"]["summary"]
    assert len(summ["family"]) == 8 and res["double_well"]["judged_with"] == list(R.STAGE1_SCENES)
    rows = res["double_well"]["absolute"]["A1"]["slots"] + res["pendulum"]["absolute"]["A1"]["slots"]
    assert [x["slot"] for x in rows] == [s.key for s in J.slots_of(list(R.STAGE1_SCENES))]
    raw = np.array([x["p_pass"] for x in rows])
    np.testing.assert_allclose([x["p_pass_holm"] for x in rows], stats.holm_adjust(raw))


# ---- Codex E3-fix1 re-review (F1-F6) and the E2 window-table columns ----

def test_synthetic_window_table_follows_e2_arrays(tmp_path):
    """y_prev: an E3 writer of window tables produces every E2 WindowTable.ARRAYS column; E2's load reads it back."""
    from po_jepa.physics_exam_v2.e2.windows import ARRAYS, WindowTable
    cols = Y.window_table("K", per_scene=3)
    assert set(ARRAYS) <= set(cols)
    sha = _save_table(tmp_path, "K", cols)
    t = WindowTable.load(tmp_path/"e2"/"kinematics"/"test")
    assert t.sha256() == sha and t.y_prev.shape == t.y_end.shape


@pytest.mark.parametrize("change", [dict(smoke=True), dict(fake_encoder=True), dict(filter={"smoke": True, "k_sigma": 0}),
                                    dict(split="certification"), dict(system="N"), dict(budget={"bank_size": 1})])
def test_judge_formal_table_goes_through_e2_checks(tmp_path, change):
    """F1: a smoke / fake-encoder / development-filter / other-budget / other-split / other-system table is refused in
    formal mode even with a correct content sha256; development mode reads development products but not a table of
    another split or system; the pendulum is read from E2 unit O (scene O2) with the same checks."""
    import judge_exam
    cols = Y.window_table("K", per_scene=3)
    _save_table(tmp_path, "K", cols)
    _, _, sha = judge_exam.load_table(tmp_path/"e2", "K", "test")              # a formal product passes
    _save_table(tmp_path, "K", cols, meta=change)
    with pytest.raises(SystemExit, match="window table refused"):
        judge_exam.load_table(tmp_path/"e2", "K", "test")
    if "split" in change or "system" in change:
        with pytest.raises(SystemExit, match="not the requested"):
            judge_exam.load_table(tmp_path/"e2", "K", "test", dev=True)
    else:
        assert judge_exam.load_table(tmp_path/"e2", "K", "test", dev=True)[2] == sha
    # the pendulum has no E2 unit: it is E2 scene O2 of unit O (vibration), read formally through E2's checks (R2)
    _save_table(tmp_path, "O", Y.window_table("O", per_scene=2))
    judge_exam.load_table(tmp_path/"e2", "pendulum", "test")


def test_answer_sheet_uses_e2_checked_loaders(tmp_path):
    """F3 / F1: the answer-sheet hooks are E2's formal loaders (io.load_features, not the missing readers.load_features;
    the table through pipeline.load_table), and write_sheet passes --dev on to them."""
    import answer_sheet
    from po_jepa.physics_exam_v2.e2 import io as e2io
    h = answer_sheet.e2_hooks()                                # real E2 hooks: every name must exist in E2
    assert h["load_features"] is e2io.load_features and h["load_table"] is S.load_e2_table
    assert all(callable(v) for v in h.values())
    _save_table(tmp_path, "K", Y.window_table("K", per_scene=2), meta={"smoke": True})
    seen = []

    class Stop(Exception):
        pass

    def readers(e2, unit, **k):
        seen.append(k)
        raise Stop
    h = dict(h, load_readers=readers, load_predictor=None, predict_windows=None)   # P2 not on this branch
    with pytest.raises(SystemExit, match="smoke"):             # formal: a smoke table is refused before anything else
        answer_sheet.write_sheet("run", "f", tmp_path/"e2", "K", "lf_full", 1, "test", tmp_path/"o", h=h)
    with pytest.raises(Stop):
        answer_sheet.write_sheet("run", "f", tmp_path/"e2", "K", "lf_full", 1, "test", tmp_path/"o", h=h, dev=True)
    assert seen == [{"allow_development": True}]


def test_stage1_joint_judgement_refuses_per_scene_certification():
    """F2: the joint 8-slot judgement needs the joint certification; records certified under the 4-slot rule (one per
    scene) are refused; a single scene judged alone accepts its own record. The family is recorded per slot."""
    import certify_exam
    import judge_exam
    inp = Y.certification_inputs(seed=2)
    sizes = dict(draws=6, boot=30, outer=2, inner=3)
    cov = {s.key: dict(crossing_trajectories=40, qa2_windows=300, qa2_trajectories=100) for s in J.SLOTS}
    per = {u: certify_exam.certify_unit({s: v for s, v in inp.items() if s.scene == u}, cov, u, 1, 2, sizes)
           for u in R.STAGE1_SCENES}
    joint = certify_exam.certify_unit(inp, cov, ",".join(R.STAGE1_SCENES), 1, 2, sizes)
    assert all(len(e["family"]) == 8 for e in joint["slots"])
    assert all(len(e["family"]) == 4 for e in per["pendulum"]["slots"])
    group = list(R.STAGE1_SCENES)
    assert len(judge_exam.family_problems(group, per)) == 8
    assert judge_exam.family_problems(group, {u: joint for u in group}) == []
    assert judge_exam.family_problems(["pendulum"], per) == []
    assert judge_exam.family_problems(["pendulum"], {"pendulum": joint})          # 8-slot record, 4-slot judgement
    forged = json.loads(json.dumps(per["double_well"]))
    for e in forged["slots"]:
        e["family"] = [s.key for s in J.SLOTS]                 # a family the record's own slots do not form
    assert C.slot_family(forged, "double_well/QA1/T8") is None


def test_judge_cert_lookup_prefers_joint_stage1_record(tmp_path, monkeypatch):
    """F2: a Stage 1 scene reads the joint record <cert>/stage1/record.json when it exists."""
    import judge_exam
    for d in ("stage1", "pendulum"):
        (tmp_path/d).mkdir()
        (tmp_path/d/"record.json").write_text(json.dumps({"which": d}))
    monkeypatch.setattr(judge_exam.C, "certified_slots",
                        lambda rec, allow_development=False: _certs(list(R.STAGE1_SCENES)))
    _, _, rec = judge_exam.certification(tmp_path, "pendulum", J.slots_of(["pendulum"]), dev=False)
    assert rec == {"which": "stage1"}


def test_premise_accepts_json_booleans_only():
    """F4: the string "false" is not read as a premise that holds; wrong types are refused, missing stays withheld."""
    import judge_exam
    for v in ("false", {"ok": "false"}, 0, 1, "true"):
        with pytest.raises(SystemExit, match="JSON boolean"):
            judge_exam.premise_for({"kinematics": {"tf": v}}, "K", "A3")
    assert judge_exam.premise_for({"kinematics": {"tf": False}}, "K", "A3") == (False, "premise.json")
    assert judge_exam.premise_for({"kinematics": {"tf": {"ok": True}}}, "K", "A3") == (True, "premise.json")
    assert judge_exam.premise_for({}, "K", "A3") == (False, "missing")


def test_certify_exam_dev_reaches_e2_loaders(tmp_path, monkeypatch):
    """F5: --dev passes allow_development / E2's development budget to E2's loaders; formal keeps E2's defaults. The
    real E2 loaders accept these keywords. F2: the Stage 1 scenes are certified jointly from the command."""
    import inspect

    import certify_exam
    real_inputs, real_counts = certify_exam.hooks()
    inspect.signature(real_inputs).bind("e", "K", allow_development=True)
    inspect.signature(real_counts).bind("e", "K", budget=None)
    calls = []
    monkeypatch.setattr(certify_exam, "hooks", lambda: (lambda e2, u, **k: calls.append(("in", u, k)) or {},
                                                        lambda e2, u, **k: calls.append(("cov", u, k)) or {}))
    monkeypatch.setattr(certify_exam, "certify_unit", lambda inputs, counts, units, *a, **k:
                        calls.append(("units", units)) or {"sha256": "x", "selected_tau": [], "slots": []})
    base = ["--e2", "e", "--mc-seed", "1", "--outer-seed", "2", "--out", str(tmp_path/"r.json")]
    certify_exam.main(base + ["--system", "double_well,pendulum", "--dev"])
    assert calls[0] == ("in", "double_well", {"allow_development": True})
    assert calls[1][0] == "cov" and calls[1][2]["budget"].smoke
    assert calls[-1] == ("units", ["double_well", "pendulum"])
    calls.clear()
    certify_exam.main(base + ["--system", "double_well"])
    assert calls[:2] == [("in", "double_well", {"allow_development": False}), ("cov", "double_well", {"budget": None})]
    with pytest.raises(SystemExit, match="jointly"):
        certify_exam.main(base + ["--system", "kinematics,newton", "--dev"])


# ---- E3-fix3: Stage 1 inputs from E2's real output layout (Codex E3-fix2 R1, R2) ----

def _write_e2_slots(root, unit, inputs, cert_sha):
    """Slot inputs written as E2 build_slots does (<e2>/<dirname>/slots/<key>.npz + summary.json, formal stamp)."""
    from po_jepa.physics_exam_v2.e2 import constants as E2C
    from po_jepa.physics_exam_v2.e2 import pipeline as P
    from po_jepa.physics_exam_v2.e2.slots import NULLS
    d = root/"e2"/P.DIRNAME[unit]/"slots"
    d.mkdir(parents=True, exist_ok=True)
    summ = {}
    for s, si in inputs.items():
        w = si.sar_windows
        a = {"M": si.M, "trajectory_ids": si.trajectory_ids, "cluster": w.cluster, "den": w.den, "SAR/err": w.err,
             "N4/err": si.n4_windows.err, "strata": np.asarray(si.strata if si.strata is not None
                                                                 else [unit]*len(si.M)).astype(str)}
        for p, pr in [("oracle", si.oracle), ("SAR", si.sar)] + [(k, si.nulls[k]) for k in NULLS[s.quantity]
                                                                  if k != "N1"]:
            a[f"{p}/E1"] = pr.E1
        key = J.Slot(unit, s.quantity, s.horizon).key
        np.savez(d/f"{key.replace('/', '_')}.npz", **a)
        summ[key] = {"quantity": s.quantity, "horizon": s.horizon, "second_reader_ok": False, "min_signal_ok": True,
                     "robustness_ok": True, "sar_reference_ok": True, "sar_reference_invalid_windows": 0}
    (d/"summary.json").write_text(json.dumps({"slots": summ, "table_sha256": cert_sha, "routing_certified": True,
                                              **P._stamp(E2C.Budget.formal())}))


def _e2_stage1(root):
    """A formal-stamped E2 output in E2's real layout for the double well (<e2>/double_well) and unit O
    (<e2>/vibration, which holds the pendulum as scene O2): window tables (certification, test) and slot inputs."""
    for unit in ("double_well", "O"):
        cols = Y.window_table(unit, seed=4, per_scene=70)
        cert = _save_table(root, unit, cols, split="certification")
        _save_table(root, unit, cols, split="test")
        inp = (Y.system_certification_inputs(units=("O",), seed=5, per_scene=70) if unit == "O" else
               {s: v for s, v in Y.certification_inputs(seed=5, n=70).items() if s.scene == "double_well"})
        _write_e2_slots(root, unit, inp, cert)
    return root/"e2"


def test_double_well_coverage_from_real_e2_counts(tmp_path):
    """R1: E2's real coverage_counts on a double-well test table in E2's layout reach certify.coverage (no TypeError);
    QA2 uses E2's filtered windows / trajectories. E2-fix4: the crossing count is E2's own (scored windows that cross,
    QA1 own branch, QA2 either branch), never the total trajectory count; without it the check fails."""
    import certify_exam
    from po_jepa.physics_exam_v2 import e2_boundary as B
    from po_jepa.physics_exam_v2.e2 import pipeline as P
    e2 = _e2_stage1(tmp_path)
    inputs, counter = certify_exam.hooks()
    raw = counter(e2, "double_well", budget=None)
    cov = B.coverage_counts(counter, e2, "double_well")
    t = P.load_table(e2, "double_well", "test")
    for q, column, keep in (("QA1", t.crossing, t.keep_qa1), ("QA2", t.crossing_any, t.keep_qa2)):
        key = J.Slot("double_well", q, 8).key
        expected = len(set(t.trajectory_id[(t.horizon == 8) & keep & column].tolist()))
        assert raw[key]["crossing_trajectories"] == expected < raw[key]["trajectories"]
        assert cov[key]["crossing_trajectories"] == expected >= 20
    q2 = J.Slot("double_well", "QA2", 8).key
    assert cov[q2] == dict(crossing_trajectories=raw[q2]["crossing_trajectories"], qa2_windows=raw[q2]["windows"],
                           qa2_trajectories=raw[q2]["trajectories"]) and raw[q2]["windows"] >= 100
    inp = B.load_slot_inputs(inputs, e2, "double_well")
    rec = certify_exam.certify_unit(inp, raw, "double_well", 1, 2, dict(draws=3, boot=10, outer=1, inner=2))
    assert all(c["ok"] and not c["reasons"] for c in rec["coverage"].values())
    missing = {k: {kk: vv for kk, vv in v.items() if kk != "crossing_trajectories"} for k, v in raw.items()}
    rec = certify_exam.certify_unit(inp, missing, "double_well", 1, 2, dict(draws=3, boot=10, outer=1, inner=2))
    assert all(not c["ok"] and "dw_crossing_trajectories<20" in c["reasons"] for c in rec["coverage"].values())
    assert rec["coverage"][q2]["reasons"] == ["dw_crossing_trajectories<20"]      # QA2 counts suffice


def test_stage1_joint_certification_cli_on_real_e2_layout(tmp_path, monkeypatch):
    """R2: the joint Stage 1 command reads the double well (<e2>/double_well) and the pendulum (E2 unit O, dirname
    vibration, scene O2) through E2's real formal loaders; the pendulum slots hold only the O2 trajectories."""
    import certify_exam
    from po_jepa.physics_exam_v2.e2 import pipeline as P
    e2 = _e2_stage1(tmp_path)
    assert "pendulum" not in P.DIRNAME
    monkeypatch.setattr(certify_exam, "FORMAL", dict(draws=3, boot=10, outer=1, inner=2))
    out = tmp_path/"stage1"/"record.json"
    certify_exam.main(["--e2", str(e2), "--system", "double_well,pendulum", "--mc-seed", "1", "--outer-seed", "2",
                       "--out", str(out)])
    rec = json.loads(out.read_text())
    assert sorted(e["slot"] for e in rec["slots"]) == sorted(s.key for s in J.slots_of(list(R.STAGE1_SCENES)))
    assert all(len(e["family"]) == 8 for e in rec["slots"])
    from po_jepa.physics_exam_v2 import e2_boundary as B
    inputs, _ = certify_exam.hooks()
    pend = B.load_slot_inputs(inputs, e2, "pendulum")
    o = inputs(e2, "O")
    for s, si in pend.items():
        so = o[J.Slot("O", s.quantity, s.horizon)]
        keep = np.asarray(so.strata) == "O2"
        assert len(si.M) == keep.sum() == 70 and np.allclose(si.M, so.M[keep])
        assert np.allclose(si.sar.E1, so.sar.E1[keep]) and set(si.strata) == {"pendulum"}
        assert si.sar_windows.cluster.max() < len(si.M) and len(si.sar_windows.err) < len(so.sar_windows.err)


def test_pendulum_window_table_from_e2_unit_o(tmp_path):
    """R2: the judge reads the pendulum test table from E2 unit O through pipeline.load_table (formal checks kept),
    rows of scene O2 only, scored as the pendulum scene; a smoke O table is refused formally."""
    e2 = _e2_stage1(tmp_path)
    t, folder = S.load_e2_table(e2, "pendulum", "test")
    assert folder.parts[-2:] == ("vibration", "test") and set(map(str, t.code)) == {"O2"}
    assert t.meta["system"] == "pendulum" and set(S.columns(t)["code"]) == {"pendulum"}
    assert S.slot_mask(t, J.Slot("pendulum", "QA1", 8)).sum() > 0
    _save_table(tmp_path, "O", Y.window_table("O", seed=4, per_scene=70), meta={"smoke": True})
    with pytest.raises(S.TableNotAdmissible):
        S.load_e2_table(e2, "pendulum", "test")
    assert len(S.load_e2_table(e2, "pendulum", "test", dev=True)[0]) == len(t)


def test_pendulum_answer_sheet_loads_the_readers_of_e2_unit_o(tmp_path):
    """Codex E3-fix4 R1: write_sheet mapped the pendulum's window table to E2 unit O / scene O2 but loaded its readers
    under 'pendulum', which E2 has no unit for (KeyError in io.load_readers). The readers now come from the same E2 source."""
    import answer_sheet
    from po_jepa.physics_exam_v2.e2 import io as e2io
    with pytest.raises(KeyError):
        e2io.load_readers(tmp_path/"e2", "pendulum", allow_development=True)     # why the old call could never work
    _save_table(tmp_path, "O", Y.window_table("O", per_scene=2), meta={"smoke": True})
    seen = []

    class Stop(Exception):
        pass

    def readers(e2, unit, **k):
        seen.append((unit, k))
        raise Stop
    h = dict(answer_sheet.e2_hooks(), load_readers=readers, load_predictor=None, predict_windows=None)
    for system, unit in (("pendulum", "O"), ("O", "O")):
        with pytest.raises(Stop):
            answer_sheet.write_sheet("run", "f", tmp_path/"e2", system, "lf_full", 1, "test", tmp_path/"o", h=h, dev=True)
    assert seen == [("O", {"allow_development": True})]*2


def test_pendulum_answer_sheet_routes_through_the_o_router_end_to_end(tmp_path):
    """Codex E3-fix5 P3: the whole write_sheet flow for the pendulum, past the reader load. The O router holds O1 and
    O2 groups; the pendulum's contexts sit at the O2 centroid, so every row is read by the O2 reader (never O1), the
    sheet's scene is 'pendulum' and it records the O2 table it answered."""
    import answer_sheet
    from po_jepa.physics_exam_v2.e2.windows import WindowTable
    _save_table(tmp_path, "O", Y.window_table("O", per_scene=3), meta={"smoke": True})
    table, _ = S.load_e2_table(tmp_path/"e2", "pendulum", "test", dev=True)
    nb = int(np.max(table.n_bodies))
    used = []

    class Reader(_Reader):
        def __init__(self, g):
            super().__init__(nb)
            self.g, self.record = g, {"group": g}

        def read(self, z):
            used.append(self.g)
            return super().read(z)

    class Router:
        record = {"groups": ["O1/n1", "O2/n1"]}
        centroids = {"O1/n1": -1.0, "O2/n1": 1.0}

        def route(self, d):
            return np.asarray([min(self.centroids, key=lambda g: abs(self.centroids[g] - float(x))) for x in d])

    loads = []

    def load_readers(e2, unit, **k):
        loads.append(unit)
        return {g: (Reader(g), Reader(g)) for g in Router.centroids}, Router()

    rng = np.random.default_rng(0)
    feats = {}

    def load_features(root, tid, **k):
        assert root == ("feat", "O2", "test")
        return feats.setdefault(tid, 1.0 + 0.01*rng.normal(size=(65, 1, 2)))       # contexts near the O2 centroid

    h = dict(load_table=S.load_e2_table, load_readers=load_readers, features_dir=lambda r, c, s: (r, c, s),
             load_features=load_features, scene_actions=lambda c, t, s: np.zeros((64, 2)),
             descriptor=lambda zc: np.asarray(zc).mean(), load_predictor=lambda run: "predictor",
             predict_windows=lambda p, zc, uc, uf, st: zc[:, -1:] + np.cumsum(uf, 1)[:, :, None, :])
    dest = answer_sheet.write_sheet("run", "feat", tmp_path/"e2", "pendulum", "lf_full", 1703, "test", tmp_path/"o",
                                    h=h, log=lambda *a: None, dev=True)
    assert loads == ["O"] and set(used) == {"O2/n1"}
    sheet = A.AnswerSheet.load(dest)
    assert dest.parts[-3:] == (R.SYSTEM_DIRNAME["pendulum"], "lf_full", "s1703")
    assert set(map(str, sheet.scene)) == {"pendulum"} and len(sheet.scene) == len(table)
    assert sheet.meta["window_table_sha256"] == table.sha256() and isinstance(table, WindowTable)
    assert set(sheet.meta["readers"]) == {"O1/n1", "O2/n1"}
    assert np.isfinite(sheet.y_r1).all()

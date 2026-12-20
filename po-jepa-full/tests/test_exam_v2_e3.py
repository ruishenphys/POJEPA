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

def _write_unit(root, unit, arms, seeds=(1703, 1704, 1705), per_scene=30, levels=None):
    cols = Y.window_table(unit, per_scene=per_scene)
    folder = root/"e2"/R.SYSTEM_DIRNAME[unit]/"test"
    folder.mkdir(parents=True)
    np.savez_compressed(folder/"windows.npz", **cols)
    (folder/"windows.json").write_text(json.dumps({"sha256": "t-" + unit}))
    for arm in arms:
        for sd in seeds:
            sh = Y.answer_sheet(cols, (levels or {}).get(arm, .1), seed=sd)
            sh.meta = {"window_table_sha256": "t-" + unit}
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
    monkeypatch.setattr(certify_exam, "hooks", lambda: (lambda e2, u: {}, lambda e2, u: {}))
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
    real = judge_exam.load_table
    try:
        import po_jepa.physics_exam_v2.e2.windows  # noqa: F401
    except ImportError:                              # E2 not merged here: the unverified fallback is development only
        with pytest.raises(SystemExit, match="E2"):
            judge_exam.main(full)
    monkeypatch.setattr(judge_exam, "load_table", lambda e2, u, sp, dev=False: real(e2, u, sp, dev=True))
    seen = {}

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

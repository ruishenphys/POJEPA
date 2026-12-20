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
    for f in ("judgement.json", "conclusions.md", "conclusions.csv", "figures/kinematics_cells.png"):
        assert (out/f).exists()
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

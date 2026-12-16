"""tools/judge_stage1.py：Stage 1 相对判定预登记（unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md）的实现。

合成评测行（不训练、不读盘），核：抽样流、共享计数（加权分数 = 把轨迹按计数复制后的 LSCORE）、全测试集分数 = LSCORE / LROLL、
Holm、同号规则、落后镜像、A1 对 A5 只 DW 只滚动、2×2 恒等式和功劳归属（交并检验）、dg 两条线、缺格子不出判定。"""
from pathlib import Path
import sys

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1]/"tools"
sys.path.insert(0, str(TOOLS))
import judge_stage1 as jd  # noqa: E402
import summarize_ladder as sl  # noqa: E402

DW = "double_well~prand=train"
PEND = "pendulum~prand=train,tubelet=pair"
BB = "bouncing_balls~prand=train,tubelet=pair"
SCENES = (DW, PEND, BB)
SEEDS = (1703, 1704)
N = 12


def _base(tid, start, t, g):
    return 1+.37*((tid*7+start*3+int(t)*5+g) % 11)/11


def make_job(factor, noise_seed, tids=range(N), roll=1.1, identity=False):
    """距离 = 底 × factor × 每条轨迹的扰动；identity 的滚动距离等于直接距离。另放 12×12 和成对查询，判定不该用到。"""
    rng = np.random.default_rng(noise_seed)
    jitter = {tid: 1+.06*rng.standard_normal() for tid in range(50)}
    keys, rows = [], {}
    for tid in tids:
        for start in (0, 5, 9)[:1+tid % 3]:              # 每条轨迹的窗口数不同：分数是窗口平均之比，不是轨迹平均
            for t in (1., 2., 3., 4., 8., 12.):
                for g, kind in ((16, "point"), (8, "point"), (12, "point"), (8, "pair")):
                    if g == 8 and kind == "point" and t not in sl.EVAL_TRAIN_TIMES:
                        continue
                    k = (kind, tid, start, t, g, sl._stratum(t, g))
                    d = _base(tid, start, t, g)*(1 if identity else factor*jitter[tid])
                    keys.append(k)
                    rows[k] = dict(values={sl.SCORE_METRIC: d, sl.ROLLOUT_METRIC: d if identity else d*roll})
    return dict(expected_keys=keys, rows=rows, report={}, _rollout_ok=True)


# 每个臂每个种子的距离倍数（越小越好）
FACTORS = dict(A1={1703: .60, 1704: .62}, A2={1703: .70, 1704: .71}, A3={1703: .80, 1704: .82}, A4={1703: .66, 1704: .65},
               A5={1703: .85, 1704: .86}, A6={1703: .75, 1704: .77}, A7={1703: .61, 1704: .60})


def make_data(factors=FACTORS, seeds=SEEDS, skip=()):
    cells, identity = {}, {}
    for i, scene in enumerate(SCENES):
        ref = make_job(1, 0, identity=True)
        for root in ("method", "dg") + (("mr1",) if scene == DW else ()):
            identity[(scene, root)] = ref
        for arm, by_seed in factors.items():
            if jd.jobs.ARMS[arm].scenes and jd._base(scene) not in jd.jobs.ARMS[arm].scenes:
                continue
            for sd in seeds:
                if (scene, arm, sd) not in skip:
                    cells[(scene, arm, sd)] = make_job(by_seed[sd], 100*i+10*int(arm[1:])+sd % 10)
    return jd.Data(cells, identity)


@pytest.fixture(autouse=True)
def comparable(monkeypatch):
    monkeypatch.setattr(sl, "split_pair_problems", lambda a, b, **kw: [])


@pytest.fixture(scope="module")
def out():
    sl.split_pair_problems, keep = (lambda a, b, **kw: []), sl.split_pair_problems
    try:
        return jd.judge(make_data())
    finally:
        sl.split_pair_problems = keep


def test_draw_stream_is_the_registered_one():
    sizes = {PEND: 5, DW: 7, BB: 3}
    got = jd.scene_draws([PEND, DW, BB], sizes, draws=4)
    streams = np.random.SeedSequence(20261215).spawn(3)
    for scene, stream in zip(sorted(sizes), streams):            # 场景按数据集名排序取子流
        want = np.random.default_rng(stream).multinomial(sizes[scene], np.full(sizes[scene], 1/sizes[scene]), size=4)
        assert np.array_equal(got[scene], want)
        assert (got[scene].sum(axis=1) == sizes[scene]).all()
    assert all(np.array_equal(got[s], jd.scene_draws([BB, DW, PEND], sizes, draws=4)[s]) for s in sizes)


def test_full_data_scores_are_lscore_and_lroll():
    job, ref = make_job(.7, 3), make_job(1, 0, identity=True)
    for k in ref["rows"]:              # 分母只用 identity 的直接距离（LROLL）；这里故意让 identity 的滚动距离不同
        ref["rows"][k] = dict(values=dict(ref["rows"][k]["values"], **{sl.ROLLOUT_METRIC: 2*ref["rows"][k]["values"][sl.SCORE_METRIC]}))
    w = np.ones((1, N))
    assert jd.scores(job, ref, "direct", list(range(N)), w)[0] == pytest.approx(sl.score(sl.gains(job, ref)), abs=1e-10)
    assert jd.scores(job, ref, "rollout", list(range(N)), w)[0] == pytest.approx(sl.score(sl.rollout_gains(job, ref)), abs=1e-10)
    eight = {t: 1-np.mean([job["rows"][k]["values"][sl.SCORE_METRIC] for k in job["expected_keys"] if k[0] == "point" and k[3] == t and k[4] == 8])
             / np.mean([ref["rows"][k]["values"][sl.SCORE_METRIC] for k in ref["expected_keys"] if k[0] == "point" and k[3] == t and k[4] == 8])
             for t in sl.SCORE_TIMES}
    assert jd.scores(job, ref, "direct8", list(range(N)), w)[0] == pytest.approx(100*np.mean(list(eight.values())), abs=1e-10)


def _replicate(job, counts):
    """把第 i 条轨迹复制 counts[i] 份（换轨迹号）后的评测行。"""
    keys, rows = [], {}
    for k in job["expected_keys"]:
        for copy in range(int(counts[k[1]])):
            k2 = (k[0], (k[1], copy), *k[2:])
            keys.append(k2)
            rows[k2] = job["rows"][k]
    return dict(expected_keys=keys, rows=rows)


def test_weighted_score_equals_lscore_of_resampled_trajectories():
    job, ref = make_job(.7, 3), make_job(1, 0, identity=True)
    counts = jd.scene_draws([DW], {DW: N}, draws=3)[DW]
    got = jd.scores(job, ref, "direct", list(range(N)), counts)
    roll = jd.scores(job, ref, "rollout", list(range(N)), counts)
    for row, c in enumerate(counts):
        j2, r2 = _replicate(job, c), _replicate(ref, c)
        assert got[row] == pytest.approx(sl.score(sl.gains(j2, r2)), abs=1e-9)
        assert roll[row] == pytest.approx(sl.score(sl.rollout_gains(j2, r2)), abs=1e-9)


def test_counts_shared_across_arms_and_columns(monkeypatch):
    seen = []
    real = jd.scores

    def spy(job, identity, column, ids, weights):
        seen.append((id(weights), id(identity)))
        return real(job, identity, column, ids, weights)
    monkeypatch.setattr(jd, "scores", spy)
    jd.judge(make_data(), draws=50)
    per_scene = {}
    for w, ref in seen:
        per_scene.setdefault(ref, set()).add(w)
    assert len(per_scene) == 3 and all(len(v) == 1 for v in per_scene.values())          # 每个场景一组计数，所有臂、种子、列共用


def test_holm():
    assert jd.holm(dict(a=.01, b=.04)) == dict(a=True, b=True)
    assert jd.holm(dict(a=.03, b=.04)) == dict(a=False, b=False)
    assert jd.holm(dict(a=.02, b=.06)) == dict(a=True, b=False)
    assert jd.holm(dict(a=.05)) == dict(a=True)
    assert jd.holm(dict(a=.026, b=.001)) == dict(a=True, b=True)


def test_clear_win_and_mirror(out):
    for column in ("direct", "rollout"):
        r = out["judged"]["A1 − A3"][column]
        assert r["verdict"] == "胜出" and all(x > 0 for x in r["per_seed"]) and r["p_ahead"] < .025
        assert r["same_direction_scenes"] == "3/3" and r["dw_same_direction"] and not r["driven_by_one_scene"]
    factors = dict(FACTORS, A6={1703: .40, 1704: .41})
    flipped = jd.judge(make_data(factors), draws=500)
    assert {flipped["judged"]["A1 − A6"][c]["verdict"] for c in ("direct", "rollout")} == {"落后"}


def test_same_sign_rule_blocks_a_large_merged_gain():
    factors = dict(FACTORS, A1={1703: .30, 1704: .83})          # 合并大幅领先，但种子 1704 落后
    got = jd.judge(make_data(factors), draws=500)["judged"]["A1 − A3"]["direct"]
    assert got["merged"] > 0 and min(got["per_seed"]) < 0 and got["verdict"] == "分不出"


def test_verdict_needs_holm(monkeypatch):
    monkeypatch.setattr(jd, "holm", lambda p, alpha=jd.ALPHA: {k: False for k in p})
    got = jd.judge(make_data(), draws=200)
    assert {r["verdict"] for rows in got["judged"].values() for r in rows.values()} == {"分不出"}


def test_a5_is_dw_rollout_only(out):
    rows = out["judged"]["A1 − A5"]
    assert set(rows) == {"rollout"}
    assert rows["rollout"]["scenes"] == [DW] and set(rows["rollout"]["by_scene"]) == {DW}
    assert rows["rollout"]["verdict"] == "胜出"


def test_two_by_two_identities(out):
    for column in ("direct", "rollout"):
        e = out["two_by_two"][column]["estimates"]
        assert e["structure"]["merged"]-e["loss"]["merged"] == pytest.approx(e["A2_vs_A4"]["merged"], abs=1e-9)
        assert e["interaction"]["merged"] == pytest.approx(e["lambda_LF"]["merged"]-e["lambda_TF"]["merged"], abs=1e-9)
        assert e["structure"]["merged"] == pytest.approx((e["sigma_L"]["merged"]+e["sigma_0"]["merged"])/2, abs=1e-9)
        assert out["two_by_two"][column]["credit"]["structure_credited"]


def test_credit_is_intersection_union():
    factors = dict(FACTORS, A2={1703: .85, 1704: .86})          # σ_L > 0，σ_0 = A2 − A3 < 0
    for rule in ("A", "B"):
        got = jd.judge(make_data(factors), credit=rule, draws=300)["two_by_two"]["direct"]
        assert got["estimates"]["sigma_L"]["merged"] > 0 and not got["credit"]["structure_credited"]
    got = jd.judge(make_data(factors), credit="A", draws=300)["two_by_two"]["direct"]["credit"]
    assert got["p"] == pytest.approx(1.0)                         # p = max(p_σL, p_σ0)


def test_credit_sign_rule_covers_both_contrasts():
    factors = dict(FACTORS, A2={1703: .50, 1704: .83})          # σ_0 = A2 − A3：合并大幅为正，但种子 1704 为负
    got = jd.judge(make_data(factors), credit="A", draws=300)["two_by_two"]["direct"]["credit"]
    assert got["p"] < .025 and not got["sign_rule"] and not got["structure_credited"]


def test_p_values_count_draws_on_each_side():
    factors = dict(FACTORS, A6={1703: .600, 1704: .621})        # 几乎打平：抽样两边都有
    r = jd.judge(make_data(factors), draws=500)["judged"]["A1 − A6"]["direct"]
    assert 0 < r["p_ahead"] < 1 and 0 < r["p_behind"] < 1 and r["p_ahead"]+r["p_behind"] == pytest.approx(1)
    assert r["ci95"][0] < 0 < r["ci95"][1] and r["verdict"] == "分不出"


def test_credit_c_equivalence():
    near = dict(FACTORS, A2={1703: .601, 1704: .621})            # λ_LF ≈ 0：等价成立
    got = jd.judge(make_data(near), credit="C", draws=300)["two_by_two"]["direct"]
    assert got["equivalence"]["ci90"][0] > -2 and got["equivalence"]["ci90"][1] < 2 and got["credit"]["structure_credited"]
    far = jd.judge(make_data(), credit="C", draws=300)["two_by_two"]["direct"]   # λ_LF ≈ 8 点：不等价
    assert not far["credit"]["structure_credited"]


def test_dg_lines():
    base = jd.judge(make_data(), draws=100)["dg"]
    assert base["delta8"]["threshold"] == 2.0 and base["delta16"]["threshold"] == -1.0
    assert base["passes"] is False                                # A7 ≈ A1：Δ8 不到 +2
    better = jd.judge(make_data(dict(FACTORS, A7={1703: .55, 1704: .56})), draws=100)["dg"]
    assert better["delta8"]["meets"] and better["delta16"]["meets"] and better["passes"]
    worse = jd.judge(make_data(dict(FACTORS, A7={1703: .70, 1704: .70})), draws=100)["dg"]
    assert not worse["delta16"]["meets"] and worse["passes"] is False


def test_dg_thresholds_are_inclusive(monkeypatch):
    real = jd.judge.__globals__["DG_RULE"]
    got = jd.judge(make_data(), draws=50)["dg"]
    monkeypatch.setitem(real, "coarse", got["delta8"]["merged"])
    monkeypatch.setitem(real, "fine", got["delta16"]["merged"])
    again = jd.judge(make_data(), draws=50)["dg"]
    assert again["passes"] is True


def test_missing_cell_refuses_the_pair():
    got = jd.judge(make_data(skip={(PEND, "A3", 1704)}), draws=100)
    assert got["judged"]["A1 − A3"]["direct"]["verdict"] == "不出"
    assert "A3/seed1704" in got["judged"]["A1 − A3"]["direct"]["reason"]
    assert got["judged"]["A1 − A6"]["direct"]["verdict"] == "胜出"


def test_untrainable_pair_refused(monkeypatch):
    monkeypatch.setattr(sl, "split_pair_problems", lambda a, b, **kw: ["预登记摘要不同"] if a is not b and b.get("_tag") == "A6" else [])
    data = make_data()
    for (s, arm, sd), j in data.cells.items():
        j["_tag"] = arm
    got = jd.judge(data, draws=50)
    assert got["judged"]["A1 − A6"]["direct"]["verdict"] == "不出" and "训练不可比" in got["judged"]["A1 − A6"]["direct"]["reason"]
    assert got["judged"]["A1 − A3"]["direct"]["verdict"] == "胜出"


def test_identity_disagreement_across_roots_refuses():
    data = make_data()
    other = make_job(1, 0, identity=True)
    k = next(k for k in other["expected_keys"] if k[0] == "point" and k[4] == 16 and k[3] == 1.)
    other["rows"][k] = dict(values={sl.SCORE_METRIC: 9., sl.ROLLOUT_METRIC: 9.})
    data.identity[(DW, "mr1")] = other
    got = jd.judge(data, draws=50)
    assert got["judged"]["A1 − A5"]["rollout"]["verdict"] == "不出"


def test_common_trajectories_only():
    data = make_data()
    data.cells[(BB, "A2", 1703)] = make_job(.7, 9, tids=range(N-2))
    got = jd.judge(data, draws=20)
    assert got["trajectories"][BB] == N-2 and got["trajectories"][DW] == N
    assert any("共同的 10 条" in p for p in got["problems"])


def test_rollout_missing_only_drops_rollout():
    data = make_data()
    data.cells[(PEND, "A3", 1703)]["_rollout_ok"] = False
    got = jd.judge(data, draws=50)["judged"]["A1 − A3"]
    assert got["rollout"]["verdict"] == "不出" and got["direct"]["verdict"] == "胜出"


def test_deterministic_and_markdown(out):
    again = jd.judge(make_data())
    assert again["judged"] == out["judged"] and again["two_by_two"] == out["two_by_two"]
    text = jd.markdown(out)
    assert "A1 − A3" in text and "2×2" in text and "dg" in text


def test_writing_rule_flags():
    factors = dict(FACTORS, A6={1703: .605, 1704: .625})          # 差距 < 2 点
    got = jd.judge(make_data(factors), draws=100)["judged"]["A1 − A6"]["direct"]
    assert got["below_ladder_resolution"]


def test_load_maps_roots_and_rollout(monkeypatch):
    import summarize_stage1 as ss
    lab = {k: jd.jobs.root_dir("", "3m", k).strip("/").rpartition("/")[2] for k in ("method", "dg", "mr1")}
    jobsets = {"m/a1": make_job(.6, 1), "m/a3": make_job(.8, 2), "d/a7": make_job(.6, 3), "r/a5": make_job(.85, 4), "id": make_job(1, 0, identity=True)}
    results = [dict(label=lab["method"], scenes={DW: dict(identity=dict(folder="id"), cells={"1703": dict(
                   po_jepa_full=dict(folder="m/a1", rollout_score=1.), matched_transformer=dict(folder="m/a3"))})}),
               dict(label=lab["dg"], scenes={DW: dict(identity=dict(folder="id"), cells={"1703": dict(po_jepa_full=dict(folder="d/a7", rollout_score=1.))})}),
               dict(label=lab["mr1"], scenes={DW: dict(identity=dict(folder="id"), cells={"1703": dict(matched_transformer=dict(folder="r/a5", rollout_score=1.))})})]
    monkeypatch.setattr(ss, "summarize", lambda roots: dict(results=results, problems=["p"]))
    monkeypatch.setattr(sl, "load", lambda folder: (dict(jobsets[str(folder)]), []))
    data, _ = jd.load(["x"])
    assert set(data.cells) == {(DW, "A1", 1703), (DW, "A3", 1703), (DW, "A7", 1703), (DW, "A5", 1703)}
    assert set(data.identity) == {(DW, "method"), (DW, "dg"), (DW, "mr1")}
    assert data.cells[(DW, "A1", 1703)]["_rollout_ok"] and not data.cells[(DW, "A3", 1703)]["_rollout_ok"]
    assert data.problems == ["p"]


@pytest.mark.parametrize("gone", [BB, PEND])
def test_whole_scene_missing_refuses_instead_of_shrinking_the_table(gone):
    data = make_data()
    data.cells = {k: v for k, v in data.cells.items() if k[0] != gone}
    data.identity = {k: v for k, v in data.identity.items() if k[0] != gone}
    got = jd.judge(data, draws=50)
    assert got["judged"]["A1 − A3"]["direct"]["verdict"] == "不出" and "场景不全" in got["judged"]["A1 − A3"]["direct"]["reason"]
    assert got["judged"]["A1 − A5"]["rollout"]["verdict"] == "胜出"          # A5 只要 DW


def test_scene_without_identity_is_reported():
    data = make_data()
    del data.identity[(PEND, "method")]
    got = jd.judge(data, draws=50)
    assert got["judged"]["A1 − A3"]["direct"]["verdict"] == "不出"
    assert any(PEND in p and "identity" in p for p in got["problems"])
    assert got["dg"]["delta16"].get("reason")                              # A1 在 PEND 没分数，A7 − A1 也不出

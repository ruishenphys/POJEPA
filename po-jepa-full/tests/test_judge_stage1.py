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
SEEDS = (1703, 1704, 1705)                 # 预登记 v1.0 §1：正式主张要这三个种子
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


# 每个臂每个种子的距离倍数（越小越好）；没写 1705 的臂用 1703 的值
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
                    cells[(scene, arm, sd)] = make_job(by_seed.get(sd, by_seed[1703]), 100*i+10*int(arm[1:])+sd % 10)
    return jd.Data(cells, identity)


SAME_CODE = lambda data: jd.code_consistency({})   # 核过、同一份代码
SAME_CODE.unregistered = ()                        # 评测输出的摘要都登记了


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


def test_a_run_with_missing_trajectories_is_left_out_not_intersected(out):
    """预登记补注六第 29 条 (1)：不拿交上来的取交集。轨迹不全的运行不进表，涉及它的比较缺分数、不出；别的比较的数不动。"""
    data = make_data()
    data.cells[(BB, "A2", 1703)] = make_job(.7, 9, tids=range(N-2))
    got = jd.judge(data)
    assert got["trajectories"] == out["trajectories"] and got["trajectories"][BB] == N         # 轨迹集合不缩
    assert any(f"{BB}/A2/seed1703：测试轨迹不全：{N-2} / {N} 条" in p and "不取交集" in p for p in got["problems"])
    assert got["judged"] == out["judged"]                                                   # A1 对 A3 等比较逐位不变
    r = got["described"]["A2 − A1"]["direct"]
    assert "per_seed" not in r and f"A2/seed1703/{BB}（测试轨迹不全：{N-2} / {N} 条）" in r["reason"]
    assert "credit" not in got["two_by_two"]["direct"] and "sigma_0" in got["two_by_two"]["direct"]["reason"]
    # identity 的轨迹不全：这个根在这个场景的各臂都不进表
    data = make_data()
    data.identity[(PEND, "dg")] = make_job(1, 0, tids=range(N-1), identity=True)
    got = jd.judge(data)
    assert got["judged"] == out["judged"] and any(f"{PEND}/dg 根的 identity：测试轨迹不全" in p for p in got["problems"])
    assert "identity 测试轨迹不全" in got["dg"]["delta16"]["reason"] and "meets" not in got["dg"]["delta16"]
    assert "meets" in out["dg"]["delta16"]                                                  # 对照：identity 齐全时 dg 这一项是出的
    data = make_data()                                                                      # 正式方法根的 identity 不全：这个场景的 A1–A4、A6 都不进表
    data.identity[(PEND, "method")] = make_job(1, 0, tids=range(N-1), identity=True)
    got = jd.judge(data)
    assert got["judged"]["A1 − A3"]["direct"]["verdict"] == "不出" and "method 根的 identity 测试轨迹不全" in got["judged"]["A1 − A3"]["direct"]["reason"]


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
    assert data.problems == ["p"] and data.collapse is None      # 没给 --r-col：没有塌缩标记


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


# ---- 预登记 v1.0（12:14 UTC）：正式种子、A4 被拖垮、单侧界、A4 另报 ----

def test_two_seeds_are_exploratory():
    got = jd.judge(make_data(seeds=(1703, 1704)), draws=200)
    r = got["judged"]["A1 − A3"]["direct"]
    assert r["verdict"] == "胜出" and r["formal"] is False and "探索性" in r["label"]
    c = got["two_by_two"]["direct"]
    assert c["credit"]["sign_rule"] and c["credit"]["holm"] and not c["credit"]["formal"] and not c["credit"]["structure_credited"]
    assert c["writing"].startswith("探索性") and got["dg"]["formal"] is False
    assert "探索性" in jd.markdown(got)


def test_three_formal_seeds(out):
    assert out["judged"]["A1 − A3"]["direct"]["formal"] and "label" not in out["judged"]["A1 − A3"]["direct"]
    assert out["two_by_two"]["direct"]["credit"]["formal"] and out["dg"]["formal"]


def test_decision_bound_is_one_sided(out):
    r = out["judged"]["A1 − A3"]
    assert {r[c]["holm_threshold"]["ahead"] for c in ("direct", "rollout")} == {.025, .05}
    assert out["judged"]["A1 − A5"]["rollout"]["holm_threshold"]["ahead"] == .05
    assert "单侧" in out["decision_bound"] and "只作描述" in out["decision_bound"]
    assert jd.holm_thresholds(dict(a=.3, b=.01, c=.02)) == dict(b=.05/3, c=.025, a=.05)


def test_a4_dragged_when_it_loses_to_a3():
    factors = dict(FACTORS, A4={1703: .90, 1704: .91})          # 加一致性的 TF 比 TF 差
    got = jd.judge(make_data(factors), draws=300)["two_by_two"]
    for column in ("direct", "rollout"):
        e = got[column]
        assert e["contrasts"]["lambda_TF"]["verdict"] == "落后" and e["a4_dragged"] and "λ_TF" in e["a4_dragged_reason"]
        assert e["credit"]["sign_rule"] and e["credit"]["holm"]                 # σ_L、σ_0 都过，但不能用
        assert not e["credit"]["used"] and not e["credit"]["structure_credited"]
        assert "只写 σ_0" in e["writing"] and "LF 胜" in e["writing"]


def test_a4_divergence_drags_every_column():
    """A4 训练发散只认塌缩表记的“训练发散”（diverged.json；预登记 v1.2 补注五第 27 条），不按失败信息的字样猜。"""
    data = lost_run(marked(make_data()), (DW, "A4", 1704), message="nonfinite JEPA loss")
    got = jd.judge(data, draws=200)
    assert got["a4_report"]["diverged_runs"] == [f"{DW}/seed1704"] and got["a4_report"]["failed"][f"{DW}/seed1704"]["stopped_early"] is False
    for column in ("direct", "rollout"):
        e = got["two_by_two"][column]
        assert e["a4_dragged"] and "发散" in e["a4_dragged_reason"] and "estimates" not in e
        assert e["contrasts"]["sigma_0"]["verdict"] == "胜出" and "只写 σ_0：不加损失时 LF 胜" in e["writing"]
    assert "训练发散" in got["described"]["A1 − A4"]["direct"]["reason"]
    assert got["a4_report"]["failed"][f"{DW}/seed1704"]["diverged"]
    # 没读塌缩表：字样再像也不认，§4.3 不套用，并且说出来
    data = make_data()
    del data.cells[(DW, "A4", 1704)]
    data.failed[(DW, "A4", 1704)] = dict(error_type="ValueError", message="nonfinite JEPA loss")
    got = jd.judge(data, draws=100)
    assert not got["two_by_two"]["direct"]["a4_dragged"] and got["a4_report"]["failed"][f"{DW}/seed1704"]["diverged"] is None
    assert sum("认不出是不是训练发散" in x and f"{DW}/seed1704" in x for x in got["problems"]) == 1
    # 读了塌缩表、这条运行没记发散（没跑完，或还没判）：不算
    data = marked(make_data())
    del data.cells[(DW, "A4", 1704)]
    data.failed[(DW, "A4", 1704)] = dict(error_type="ValueError", message="nonfinite JEPA loss; path /data/inf/nan")
    got = jd.judge(data, draws=100)
    assert not got["two_by_two"]["direct"]["a4_dragged"] and got["a4_report"]["failed"][f"{DW}/seed1704"]["diverged"] is False
    assert "没跑完或还没判" in got["described"]["A1 − A4"]["direct"]["reason"] and not any("认不出" in x for x in got["problems"])


def test_other_failures_are_not_divergence():
    data = make_data()
    del data.cells[(DW, "A4", 1704)]
    data.failed[(DW, "A4", 1704)] = dict(error_type="RuntimeError", message="CUDA out of memory")
    got = jd.judge(data, draws=100)
    assert not got["two_by_two"]["direct"]["a4_dragged"]
    assert "失败：RuntimeError" in got["described"]["A1 − A4"]["direct"]["reason"]


@pytest.mark.parametrize("factors, words", [
    (FACTORS, "结构有独立优势，一致性损失也有贡献"),
    (dict(FACTORS, A2={1703: .601, 1704: .621}), "不能据此说损失的贡献为零"),
    (dict(FACTORS, A2={1703: .85, 1704: .86}), "交互"),
    (dict(FACTORS, A4={1703: .52, 1704: .53}), "可以被损失替代"),
    (dict(FACTORS, A2={1703: .85, 1704: .86}, A4={1703: .52, 1704: .53}), "没有能归给结构的优势"),
])
def test_writing_follows_the_table(factors, words):
    e = jd.judge(make_data(factors), draws=300)["two_by_two"]["direct"]
    assert words in e["writing"] and "照报" not in e["writing"]


def test_writing_flags_no_a1_a3_win():
    factors = dict(FACTORS, A3={1703: .58, 1704: .59}, A2={1703: .50, 1704: .51})
    got = jd.judge(make_data(factors), draws=200)
    assert got["judged"]["A1 − A3"]["direct"]["verdict"] != "胜出"
    assert "论文不写这一项的优势" in got["two_by_two"]["direct"]["writing"]


def test_a4_training_report_fields():
    data = make_data()
    for (s, arm, sd), j in data.cells.items():
        if arm == "A4":
            j["report"] = dict(training_monitors=dict(consistency=dict(median_share=dict(time=.11, space=.07),
                               median_loss_share=dict(time=.2, space=.1), too_strong=dict(time=False, space=False))),
                               validations=[dict(step=0, value=1.0), dict(step=2000, value=.8)], best=dict(step=2000),
                               completed_updates=20000)
    got = jd.judge(data, draws=20)["a4_report"]
    t = got["training"][f"{DW}/seed1703"]
    assert t["gradient_share_median"] == dict(time=.11, space=.07) and t["best_step"] == 2000
    assert t["validation_curve"] == [dict(step=0, value=1.0), dict(step=2000, value=.8)] and t["completed_updates"] == 20000
    assert t["combined_share_median"] == "未记录" and t["combined_share_curve"] == "未记录"
    assert got["calibration_combined_share"] == "未记录" and set(got["lambda_TF"]) == {"direct", "rollout"}


def test_a4_combined_share_keys(tmp_path):
    import json
    data = make_data()
    data.a4_calibration = {DW: dict(transformer_consistency=dict(time_weight=.3, share_combined=.21))}
    folder = tmp_path/"a4"/"run"/"training"/"updates"
    folder.mkdir(parents=True)
    for step, x in ((100, .3), (200, .25)):
        (folder/f"{step:04d}.json").write_text(json.dumps(dict(completed_updates=step, consistency_gradient=dict(
            share=dict(time=.2, space=.1), share_combined=x))), encoding="utf-8")
    j = data.cells[(DW, "A4", 1703)]
    j["folder"] = str(tmp_path/"a4")
    j["report"] = dict(training_monitors=dict(consistency=dict(median_share=dict(time=.2, space=.1), median_share_combined=.27)))
    got = jd.judge(data, draws=20)["a4_report"]
    t = got["training"][f"{DW}/seed1703"]
    assert t["combined_share_median"] == .27
    assert t["combined_share_curve"] == [dict(step=100, share_combined=.3), dict(step=200, share_combined=.25)]
    assert got["calibration_combined_share"] == {DW: .21}


def test_load_reads_failures_and_a4_calibration(tmp_path, monkeypatch):
    import json
    import summarize_stage1 as ss
    method = tmp_path/jd.jobs.root_dir("", "3m", "method").strip("/").rpartition("/")[2]
    (method/DW/"seed1704"/"transformer_consistency"/"run").mkdir(parents=True)
    (method/DW/"seed1704"/"transformer_consistency"/"run"/"FAILED.json").write_text(
        json.dumps(dict(stage="train", error_type="ValueError", message="nonfinite JEPA loss")), encoding="utf-8")
    (method/"calibrate-addon"/DW/"out").mkdir(parents=True)
    (method/"calibrate-addon"/DW/"out"/"calibration-transformer_consistency.json").write_text(
        json.dumps(dict(time_weight=.3, space_weight=.2)), encoding="utf-8")
    monkeypatch.setattr(ss, "summarize", lambda roots: dict(results=[], problems=[], missing=[
        dict(root=method.name, scene=DW, seed=1704, condition="transformer_consistency", reason="failed (FAILED.json)"),
        dict(root=method.name, scene=DW, seed=1705, condition="matched_transformer", reason="not finished")]))
    data, _ = jd.load([method])
    assert data.failed == {(DW, "A4", 1704): dict(error_type="ValueError", message="nonfinite JEPA loss")}
    assert data.a4_calibration == {DW: dict(time_weight=.3, space_weight=.2)}



# ---- 最小版（12:20 UTC 暂定：双井、单摆 × A1–A5 × 三个种子；预登记 v1.0 补注 12:23 UTC） ----

def test_min_version_uses_two_scenes_and_its_arms(out):
    got = jd.judge(make_data(), draws=300, version="min")
    assert set(got["trajectories"]) == {DW, PEND} and got["version"] == "min" and "非光滑" in got["coverage"]
    r = got["judged"]["A1 − A3"]["direct"]
    assert r["verdict"] == "胜出" and r["formal"] and set(r["by_scene"]) == {DW, PEND} and r["same_direction_scenes"] == "2/2"
    a6 = got["judged"]["A1 − A6"]                 # Jerry 12-16 15:13 UTC：最小版加 A6（只双井）；v1.1 §6：只在双井一个场景上判
    assert {a6[c]["verdict"] for c in ("direct", "rollout")} == {"胜出"} and a6["direct"]["scenes"] == [DW]
    assert a6["direct"]["scope"] == "在双井上" and a6["direct"]["formal"] and "在双井上" in jd.markdown(got)
    assert a6["direct"]["holm_threshold"]["ahead"] in (.025, .05)                  # 族 = 两列，照 v1.0 §2.3
    assert "scope" not in r and "scope" not in out["judged"]["A1 − A6"]["direct"]   # 完整版 A6 三个场景，不带“在双井上”
    assert set(out["judged"]["A1 − A6"]["direct"]["by_scene"]) == set(SCENES)
    assert "reason" in got["dg"]["delta8"] and "min 版不含 A7" in got["dg"]["delta8"]["reason"]
    assert got["judged"]["A1 − A5"]["rollout"]["verdict"] == "胜出"
    assert got["two_by_two"]["direct"]["credit"]["structure_credited"]
    assert r["merged"] != out["judged"]["A1 − A3"]["direct"]["merged"]


def test_min_version_draws_follow_the_two_scene_set(monkeypatch):
    seen = {}
    real = jd.scene_draws

    def spy(scenes, sizes, draws, seed):
        seen["scenes"] = sorted(scenes)
        return real(scenes, sizes, draws, seed)
    monkeypatch.setattr(jd, "scene_draws", spy)
    jd.judge(make_data(), draws=10, version="min")
    assert seen["scenes"] == sorted([DW, PEND])


def test_min_judgement_same_with_or_without_the_third_scene():
    full_data = jd.judge(make_data(), draws=200, version="min")
    data = make_data()
    data.cells = {k: v for k, v in data.cells.items() if k[0] != BB and (k[1] in ("A1", "A2", "A3", "A4", "A5") or (k[1], k[0]) == ("A6", DW))}
    data.identity = {k: v for k, v in data.identity.items() if k[0] != BB}
    only_min = jd.judge(data, draws=200, version="min")
    assert only_min["judged"] == full_data["judged"] and only_min["two_by_two"] == full_data["two_by_two"]


def test_full_version_still_needs_the_third_scene():
    data = make_data()
    data.cells = {k: v for k, v in data.cells.items() if k[0] != BB}
    data.identity = {k: v for k, v in data.identity.items() if k[0] != BB}
    assert jd.judge(data, draws=50)["judged"]["A1 − A3"]["direct"]["verdict"] == "不出"
    assert jd.judge(data, draws=50, version="min")["judged"]["A1 − A3"]["direct"]["verdict"] == "胜出"
    with pytest.raises(ValueError):
        jd.judge(data, draws=10, version="tiny")



def test_min_as_supplement_of_the_full_version():
    primary = jd.judge(make_data(), draws=100, version="min")
    extra = jd.judge(make_data(), draws=100, version="min", supplement=True)
    assert primary["role"] == "primary" and primary["role_label"] is None and "范围受限" not in jd.markdown(primary)
    assert extra["role"] == "supplement" and "范围受限补充（仅双井、单摆）" in extra["role_label"] and "范围受限补充" in jd.markdown(extra)
    assert extra["judged"] == primary["judged"]                    # 标签只管怎么写，不改判定
    assert jd.judge(make_data(), draws=20)["role"] == "primary"
    with pytest.raises(ValueError):
        jd.judge(make_data(), draws=10, version="full", supplement=True)



# ---- 替补种子（预登记 v1.1 §8.2.4）：原始三个种子始终是主分析 ----

def test_reserve_seed_runs_do_not_enter_the_primary_analysis():
    base = jd.judge(make_data(), draws=200)
    data = make_data()
    for seed, factor in ((1706, .30), (1707, .99)):                # 替补运行的分数再好再差都不该动原始版
        for scene in SCENES:
            data.cells[(scene, "A3", seed)] = make_job(factor, seed)
    data.failed[(DW, "A4", 1706)] = dict(error_type="ValueError", message="nonfinite JEPA loss")
    got = jd.judge(data, draws=200)
    assert got["judged"] == base["judged"] and got["two_by_two"] == base["two_by_two"] and got["described"] == base["described"]
    assert got["reserve_runs_not_used"] == sorted(f"A3/{s}/seed{sd}" for s in SCENES for sd in (1706, 1707))
    assert base["reserve_runs_not_used"] == [] and "主分析" in got["analysis"] and "替补" in jd.markdown(got)
    assert not got["two_by_two"]["direct"]["a4_dragged"]           # 没读塌缩表：认不出发散
    # 补注五第 26 条（16:59 UTC 更正）：原始版只看原始三个种子。塌缩表记了 A4 的替补运行训练发散，不进原始版的“A4 训练发散”
    marked(data)
    data.collapse[(DW, "A4", 1706)] = dict(status=jd.cs.DIVERGED, r_col=None)
    got = jd.judge(data, draws=200)
    assert not got["two_by_two"]["direct"]["a4_dragged"] and got["a4_report"]["diverged_runs"] == []
    assert got["judged"] == base["judged"] and got["two_by_two"]["direct"]["contrasts"] == base["two_by_two"]["direct"]["contrasts"]
    assert got["collapse"]["reserve_table"][f"A4/{DW}/seed1706"]["status"] == jd.cs.DIVERGED      # 只进逐运行的表
    small = jd.judge(data, draws=200, version="min")
    assert small["judged"] == jd.judge(make_data(), draws=200, version="min")["judged"]


def test_min_ignores_a6_outside_double_well():
    data = make_data()
    for seed in SEEDS:
        data.cells[(PEND, "A6", seed)] = make_job(.10, seed, tids=range(N-3))   # 最小版里 A6 只设计在双井；单摆上的格子不该进来
    out = jd.judge(data, draws=100, version="min")
    got = out["judged"]["A1 − A6"]["direct"]
    assert got["scenes"] == [DW] and got["verdict"] == "胜出"
    assert out["trajectories"][PEND] == N and not any("共同的" in p for p in out["problems"])    # 也不参与取共同轨迹


# ---- 动作通路塌缩（预登记 v1.1 §8.2，15:26 UTC 冻结）：标注、敏感性表、未塌缩条件版、8.2.3 的前提 ----

OKM, BADM = dict(status=jd.cs.OK, r_col=.3), dict(status=jd.cs.COLLAPSED, r_col=1e-6)
NUMBERS = ("verdict", "seeds", "scenes", "per_seed", "merged", "ci95", "p_ahead", "p_behind", "holm_threshold", "formal", "reason")


def marked(data, collapsed=(), reserve=(), unchecked=()):
    """给每条运行写塌缩标记；collapsed 里的（场景，臂，种子）记塌缩；reserve = {(场景, 臂, 种子): (倍数, 标记)} 加替补运行。"""
    for (scene, arm, sd), (factor, mark) in dict(reserve).items():
        data.cells[(scene, arm, sd)] = make_job(factor, 100*SCENES.index(scene)+10*int(arm[1:])+sd % 10)
    data.collapse = {k: dict(BADM if k in collapsed else OKM) for k in data.cells if k not in unchecked}
    for k, (_, mark) in dict(reserve).items():
        data.collapse[k] = dict(mark)
    return data


def numbers(rows):
    return {column: {k: r[k] for k in NUMBERS if k in r} for column, r in rows.items()}


EXTRA = ("pairing", "analysis", "dropped_seed_positions")


def plain(estimates):
    """估计量去掉条件版、敏感性表多带的说明键，剩下的数应当和手工版逐位相同。"""
    return {k: {x: y for x, y in v.items() if x not in EXTRA} for k, v in estimates.items()}


def test_no_collapse_adds_nothing_and_changes_nothing(out):
    got = jd.judge(marked(make_data()), code=SAME_CODE)
    c = got["collapse"]
    assert c["provided"] and c["complete"] and c["usable_for_formal_report"] and not c["unjudged"]
    assert c["annotations"] == {} and c["sensitivity"] is None and c["conditional"] is None and c["threshold"] == 0.01
    assert len(c["table"]) == len(make_data().cells) and all(v == OKM for v in c["table"].values())
    assert got["judged"] == out["judged"] and got["described"] == out["described"] and got["dg"] == out["dg"]
    assert c["a5_gate"]["conclusion"] == "这个优势不是见过 8×8 带来的" and c["a5_gate"]["a5_state"] == "clear"
    assert all(v["control_state"] == "clear" for v in c["both_hold"].values())
    assert c["both_hold"]["A1 − A3"]["columns"] == dict(direct=True, rollout=True) and set(c["both_hold"]["A1 − A5"]["columns"]) == {"rollout"}
    credit = got["two_by_two"]["direct"]["credit"]
    assert credit["precondition_8_2_3"] == dict(states=dict(A3="clear", A4="clear"), sentence_allowed=credit["structure_credited"], a1_a3_holds=True)
    assert got["two_by_two"]["direct"]["writing"] == out["two_by_two"]["direct"]["writing"] and not got["problems"]
    assert c["observation"]["TF（A3、A4、A5）"] == dict(runs=2*9+3, collapsed=0) and "v1.1" in got["prereg_version"]
    # 没给标记：照算，但标明不能用于正式报告
    assert not out["collapse"]["provided"] and not out["collapse"]["usable_for_formal_report"] and any("塌缩检查不全" in x for x in out["problems"])
    assert "不能用于正式报告" in jd.markdown(out)


def test_primary_analysis_is_untouched_by_collapse_and_reserve(out):
    """§8 开头：原始三个种子的分析始终是主分析，照 v1.0 原样判。"""
    got = jd.judge(marked(make_data(), collapsed={(DW, "A3", 1704), (BB, "A4", 1703), (PEND, "A1", 1705), (DW, "A5", 1703)},
                          reserve={(DW, "A3", 1706): (.05, OKM), (BB, "A4", 1706): (.99, OKM), (DW, "A5", 1706): (.01, OKM)}))
    for name in out["judged"]:
        assert numbers(got["judged"][name]) == numbers(out["judged"][name]), name
    for column in ("direct", "rollout"):
        a, b = got["two_by_two"][column], out["two_by_two"][column]
        assert a["estimates"] == b["estimates"] and a["a4_dragged"] == b["a4_dragged"]
        assert {k: v for k, v in a["credit"].items() if k != "precondition_8_2_3"} == b["credit"]
    assert {k: got["dg"][k] for k in ("delta8", "delta16", "passes")} == {k: out["dg"][k] for k in ("delta8", "delta16", "passes")}
    assert got["trajectories"] == out["trajectories"]


def test_annotations_name_arm_scene_and_count():
    got = jd.judge(marked(make_data(), collapsed={(DW, "A3", 1704), (PEND, "A3", 1704), (PEND, "A3", 1705), (BB, "A4", 1703), (DW, "A5", 1703)}), draws=100)
    c = got["collapse"]
    a3 = [f"A3 在 {DW} 的 1 / 3 条运行动作通路塌缩", f"A3 在 {PEND} 的 2 / 3 条运行动作通路塌缩"]
    a4 = [f"A4 在 {BB} 的 1 / 3 条运行动作通路塌缩"]
    assert c["annotations"]["A1 − A3"] == a3 == c["annotations"]["sigma_0"] == c["annotations"]["A2 − A3"]
    assert c["annotations"]["A4 − A3"] == a4+a3 == c["annotations"]["lambda_TF"] and c["annotations"]["A1 − A4"] == a4 == c["annotations"]["sigma_L"]
    assert c["annotations"]["A1 − A5"] == [f"A5 在 {DW} 的 1 / 3 条运行动作通路塌缩"] and c["annotations"]["2×2"] == a3+a4
    assert not {"A1 − A6", "A2 − A1", "lambda_LF", "A7 − A1"} & set(c["annotations"])
    assert all(r["collapse_annotation"] == a3 for r in got["judged"]["A1 − A3"].values())
    assert all("collapse_annotation" not in r for r in got["judged"]["A1 − A6"].values())
    assert got["two_by_two"]["rollout"]["contrasts"]["sigma_L"]["collapse_annotation"] == a4
    assert "collapse_annotation" not in got["two_by_two"]["rollout"]["contrasts"]["lambda_LF"]
    assert c["observation"]["TF（A3、A4、A5）"] == dict(runs=21, collapsed=5) and c["observation"]["LF（A1、A2）"] == dict(runs=18, collapsed=0)
    text = jd.markdown(got)
    assert "标注" in text and a4[0] in text and "敏感性表" in text
    # A5 只在双井比：别的场景的塌缩不进它的标注；我方臂塌缩也照标
    other = jd.judge(marked(make_data(), collapsed={(PEND, "A1", 1703)}), draws=100)["collapse"]
    assert other["annotations"]["A1 − A3"] == [f"A1 在 {PEND} 的 1 / 3 条运行动作通路塌缩"] and "A1 − A5" not in other["annotations"]
    assert other["annotations"]["A7 − A1"] and other["conditional"] is None        # 我方臂不替补，也没有条件版


def test_sensitivity_drops_the_seed_position_everywhere():
    """去掉的是塌缩运行所在的种子位，两臂这个种子位在所有场景的运行一起去掉，同一组抽样：等于只有另两个种子时的原始算法。"""
    got = jd.judge(marked(make_data(), collapsed={(DW, "A3", 1704)}))
    sens = got["collapse"]["sensitivity"]
    want = jd.judge(make_data(seeds=(1703, 1705)))
    for name in ("A1 − A3",):
        for column in ("direct", "rollout"):
            r, w = sens["judged"][name][column], want["judged"][name][column]
            assert r["seeds"] == [1703, 1705] and r["dropped_seed_positions"] == [1704] and r["scenes"] == sorted(SCENES)
            assert {k: r[k] for k in NUMBERS if k in r} == {k: w[k] for k in NUMBERS if k in w}
            assert r["formal"] is False and "2 个种子，探索性" in r["label"]
    assert set(sens["judged"]) == {"A1 − A3"} and set(sens["described"]) == {"A4 − A3", "A2 − A3"} and sens["dg"] is None
    two, wtwo = sens["two_by_two"]["direct"], want["two_by_two"]["direct"]
    assert set(two["contrasts"]) == {"sigma_0", "lambda_TF"}                       # 只列和塌缩臂有关的对比
    assert plain(two["estimates"]) == wtwo["estimates"] and two["credit"] == wtwo["credit"] and two["credit"]["formal"] is False
    assert all(v["dropped_seed_positions"] == [1704] for k, v in two["estimates"].items() if k in jd.CONTRASTS)       # 四个臂一起去
    assert got["judged"]["A1 − A3"]["direct"]["seeds"] == list(SEEDS)              # 原始版不动


def test_sensitivity_with_fewer_than_two_positions_only_lists_values():
    got = jd.judge(marked(make_data(), collapsed={(DW, "A3", 1703), (PEND, "A3", 1704)}), draws=100)
    r = got["collapse"]["sensitivity"]["judged"]["A1 − A3"]["direct"]
    assert r["verdict"] == "不判" and "不足两个" in r["reason"] and r["seeds"] == [1705] and r["dropped_seed_positions"] == [1703, 1704]
    assert len(r["per_seed"]) == 1 and not {"p_ahead", "p_behind", "ci95", "merged", "holm_threshold"} & set(r)
    one = jd.judge(make_data(seeds=(1705,)), draws=100)["judged"]["A1 − A3"]["direct"]
    assert r["per_seed"] == one["per_seed"]
    two = got["collapse"]["sensitivity"]["two_by_two"]["direct"]
    assert "credit" not in two and "estimates" not in two and "不足两个" in two["reason"]
    assert "不足两个" in jd.markdown(got)
    none = jd.judge(marked(make_data(), collapsed={(DW, "A3", 1703), (PEND, "A3", 1704), (BB, "A3", 1705)}), draws=100)
    r = none["collapse"]["sensitivity"]["judged"]["A1 − A3"]["direct"]
    assert r["verdict"] == "不出" and "一个不剩" in r["reason"]


def test_sensitivity_two_by_two_drops_for_all_four_arms():
    got = jd.judge(marked(make_data(), collapsed={(DW, "A3", 1704), (BB, "A4", 1705)}), draws=100)
    two = got["collapse"]["sensitivity"]["two_by_two"]["direct"]
    assert two["contrasts"]["sigma_L"]["seeds"] == [1703, 1704] and two["contrasts"]["sigma_0"]["seeds"] == [1703, 1705]   # 各自一对
    assert two["contrasts"]["lambda_TF"]["verdict"] == "不判" and "不足两个" in two["reason"] and "credit" not in two  # 四个臂一起去：只剩 1703
    assert "lambda_LF" not in two["contrasts"]


def _relabel(data, arm, scene, seeds):
    """把（臂，场景）的第 i 位换成 seeds[i] 那条运行（手工做按位配对）。"""
    jobs_ = [data.cells[(scene, arm, sd)] for sd in seeds]
    for k in [k for k in data.cells if k[0] == scene and k[1] == arm]:
        del data.cells[k]
    for label, job in zip(SEEDS, jobs_):
        data.cells[(scene, arm, label)] = job
    return data


def test_conditional_version_takes_the_first_three_uncollapsed_and_pairs_by_position():
    reserve = {(DW, "A3", 1706): (.9, OKM), (PEND, "A3", 1706): (.5, BADM), (PEND, "A3", 1707): (.7, OKM)}
    collapsed = {(DW, "A3", 1704), (PEND, "A3", 1703)}
    got = jd.judge(marked(make_data(), collapsed, reserve))
    cond = got["collapse"]["conditional"]
    assert cond["label"] == "验证集筛选的未塌缩种子条件分析" and "不顶替原始版" in cond["reading"]
    assert cond["seeds"][f"A3/{DW}"]["seeds"] == [1703, 1705, 1706] and cond["seeds"][f"A3/{PEND}"]["seeds"] == [1704, 1705, 1707]
    assert cond["seeds"][f"A3/{BB}"]["seeds"] == [1703, 1704, 1705] and cond["seeds"][f"A4/{DW}"]["seeds"] == [1703, 1704, 1705]
    # 手工按位换好的数据，用原始算法算，应当逐位相同
    hand = marked(make_data(), (), reserve)
    _relabel(hand, "A3", DW, (1703, 1705, 1706)); _relabel(hand, "A3", PEND, (1704, 1705, 1707))
    want = jd.judge(hand)
    for name in ("A1 − A3", "A1 − A6", "A1 − A5"):
        for column, r in cond["judged"][name].items():
            assert {k: r[k] for k in NUMBERS if k in r} == {k: want["judged"][name][column][k] for k in NUMBERS if k in r}, (name, column)
    r = cond["judged"]["A1 − A3"]["direct"]
    assert r["analysis"] == cond["label"] and r["seeds"] == list(SEEDS) and r["formal"] is True
    assert r["pairing"]["A3"] == {DW: [1703, 1705, 1706], PEND: [1704, 1705, 1707], BB: [1703, 1704, 1705]}      # 不同场景同一位的种子可以不同
    assert r["pairing"]["A1"] == {s: list(SEEDS) for s in SCENES}                  # 我方臂用原始三条
    assert plain(cond["two_by_two"]["direct"]["estimates"]) == want["two_by_two"]["direct"]["estimates"]
    assert cond["two_by_two"]["direct"]["credit"] == {k: v for k, v in want["two_by_two"]["direct"]["credit"].items() if k != "precondition_8_2_3"}
    assert numbers(cond["judged"]["A1 − A6"]) == numbers(got["judged"]["A1 − A6"]) and not cond["problems"]   # 没塌缩的对照：条件版 = 原始版
    assert got["judged"]["A1 − A3"]["direct"]["per_seed"] != r["per_seed"]
    assert "未塌缩条件版" in jd.markdown(got) and "[1704, 1705, 1707]" in jd.markdown(got)


def test_conditional_version_refuses_when_three_cannot_be_filled():
    collapsed = {(DW, "A3", 1704)}
    waiting = jd.judge(marked(make_data(), collapsed), draws=100)["collapse"]["conditional"]      # 替补还没跑
    assert waiting["seeds"][f"A3/{DW}"]["seeds"] is None
    r = waiting["judged"]["A1 − A3"]["direct"]
    assert r["verdict"] == "不出" and "凑不满三条" in r["reason"] and f"A3/{DW}" in r["reason"]
    assert waiting["judged"]["A1 − A6"]["direct"]["verdict"] == "胜出" and "credit" not in waiting["two_by_two"]["direct"]
    both = {(DW, "A3", 1706): (.8, BADM), (DW, "A3", 1707): (.8, BADM)}
    gone = jd.judge(marked(make_data(), collapsed, both), draws=100)["collapse"]
    assert gone["conditional"]["judged"]["A1 − A3"]["rollout"]["verdict"] == "不出"
    assert gone["both_hold"]["A1 − A3"] == dict(control="A3", control_state="collapsed", columns=dict(direct=False, rollout=False))
    three = jd.judge(marked(make_data(), {(DW, "A3", sd) for sd in SEEDS}), draws=100)["collapse"]      # 三条全塌缩：不补，条件版不出
    assert three["conditional"]["seeds"][f"A3/{DW}"]["seeds"] is None and three["sensitivity"]["judged"]["A1 − A3"]["direct"]["verdict"] == "不出"
    # 替补的分数缺（训练了、判了未塌缩，但没有评测行）：条件版这一对不出
    data = marked(make_data(), collapsed, {(DW, "A3", 1706): (.8, OKM)})
    del data.cells[(DW, "A3", 1706)]
    r = jd.judge(data, draws=100)["collapse"]["conditional"]["judged"]["A1 − A3"]["direct"]
    assert r["verdict"] == "不出" and "seed1706" in r["reason"]


def test_cross_seed_pairs_allow_only_the_seed_keys(monkeypatch):
    calls = []
    monkeypatch.setattr(sl, "split_pair_problems", lambda a, b, **kw: calls.append(kw) or [])
    jd.judge(marked(make_data(), {(DW, "A3", 1704)}, {(DW, "A3", 1706): (.8, OKM)}), draws=50)
    cross = [kw for kw in calls if "allowed_keys" in kw]
    assert cross and all(kw["allowed_keys"] == ("model_seed", "query_sequence_sha256") == jd.CROSS_SEED_KEYS for kw in cross)
    assert len(cross) < len(calls)                           # 同号配对不放宽
    calls.clear()
    jd.judge(marked(make_data()), draws=50)
    assert calls and not any("allowed_keys" in kw for kw in calls)
    # 不可比的跨种子配对：条件版这一对不出
    monkeypatch.setattr(sl, "split_pair_problems", lambda a, b, **kw: ["预登记不同：updates"] if "allowed_keys" in kw else [])
    got = jd.judge(marked(make_data(), {(DW, "A3", 1704)}, {(DW, "A3", 1706): (.8, OKM)}), draws=50)
    r = got["collapse"]["conditional"]["judged"]["A1 − A3"]["direct"]
    assert r["verdict"] == "不出" and "训练不可比" in r["reason"] and "↔" in r["reason"]
    assert got["judged"]["A1 − A3"]["direct"]["verdict"] == "胜出"


def test_compatibility_allowed_keys(tmp_path):
    """summarize_v7.compatibility 的 allowed_keys：预登记顶层只许这几项不同；默认空时和以前一样判不可比。"""
    import json
    import summarize_v7 as v7

    def job(name, seed, updates=20000):
        folder = tmp_path/name
        (folder/"evaluation"/"c").mkdir(parents=True, exist_ok=True)
        (folder/"preregistration.json").write_text(json.dumps(dict(model_seed=seed, query_sequence_sha256=f"q{seed}", updates=updates, dataset="d")))
        (folder/"evaluation"/"c"/"registration.json").write_text(json.dumps(dict(queries=[1, 2], sources={})))
        rows = {("point", 0): dict(source=dict(actual_manifest_sha256="m"), donor=dict(manifest_sha256="n"))}
        return dict(folder=str(folder), job=dict(condition="c"), rows=rows,
                    report=dict(registration_sha256=name, preflight=dict(cache_identity=dict(x=1))))
    a, b, c = job("a", 1703), job("b", 1706), job("c", 1706, updates=10000)
    assert v7.compatibility(a, b)["status"] == "incompatible" and "model_seed" in v7.compatibility(a, b)["reasons"][0]
    assert v7.compatibility(a, b, (), jd.CROSS_SEED_KEYS)["status"] == "compatible"
    assert v7.compatibility(a, b, (), ("model_seed",))["status"] == "incompatible"
    bad = v7.compatibility(a, c, (), jd.CROSS_SEED_KEYS)
    assert bad["status"] == "incompatible" and bad["reasons"] == ["预登记不同：updates"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("sl_real", TOOLS/"summarize_ladder.py")       # 本文件的自动桩换掉了 sl 里的那个
    real = importlib.util.module_from_spec(spec); spec.loader.exec_module(real)
    assert real.split_pair_problems(a, b, check_init=False, allowed_keys=jd.CROSS_SEED_KEYS) == []
    assert real.split_pair_problems(a, b, check_init=False) and real.split_pair_problems(a, c, check_init=False, allowed_keys=jd.CROSS_SEED_KEYS)


def test_a5_gate_follows_8_2_3():
    gate = lambda data, **kw: jd.judge(data, draws=400, **kw)["collapse"]["a5_gate"]      # noqa: E731
    one = {(DW, "A5", 1704)}
    assert gate(marked(make_data(), one))["conclusion"] == "没能排除（A5 有塌缩运行）"          # 替补没跑：条件版凑不满
    g = gate(marked(make_data(), one, {(DW, "A5", 1706): (.86, OKM)}))
    assert g["conclusion"] == f"这个优势不是见过 8×8 带来的（A5 在 {DW} 的 1 / 3 条运行动作通路塌缩；原始版和未塌缩条件版两份分析都成立）"
    assert g["conditional_a1_a5"] == "胜出" == g["conditional_a1_a3"] and g["a5_state"] == "collapsed" and g["formal"]
    g = gate(marked(make_data(), one, {(DW, "A5", 1706): (.30, OKM)}))                    # 没塌缩的 A5 比 A1 好：条件版不成立
    assert g["conclusion"] == "没能排除（A5 有塌缩运行）" and g["conditional_a1_a5"] != "胜出" and g["a1_a5_rollout"] == "胜出"
    # 条件版里 A1 对 A3 也要按同一规则成立
    g = gate(marked(make_data(), one | {(DW, "A3", 1703), (PEND, "A3", 1703), (BB, "A3", 1703)},
                    {(DW, "A5", 1706): (.86, OKM), (DW, "A3", 1706): (.30, OKM), (PEND, "A3", 1706): (.30, OKM), (BB, "A3", 1706): (.30, OKM)}))
    assert g["conditional_a1_a5"] == "胜出" and g["conditional_a1_a3"] != "胜出" and g["conclusion"] == "没能排除（A5 有塌缩运行）"
    assert gate(marked(make_data(), unchecked={(DW, "A5", 1705)}))["conclusion"] == "没能排除（A5 的塌缩检查不全）"
    tie = dict(FACTORS, A5={1703: .55, 1704: .56})
    assert gate(marked(make_data(tie)))["conclusion"] == "在 DW 上，加了 8×8 监督的 TF 在这一项追平（或领先）"
    lose = dict(FACTORS, A3={1703: .50, 1704: .52})
    assert "闸门不适用" in gate(marked(make_data(lose), one))["conclusion"]
    g = gate(marked(make_data(seeds=(1703, 1704))))                   # 补注二 (4)：两个种子只报数，句子不写
    assert g["conclusion"].startswith("两个种子，探索性") and "不写" in g["conclusion"] and not g["formal"] and g["a1_a5_rollout"] == "胜出"
    assert "写不了" in gate(marked(make_data(skip={(DW, "A5", 1703)})))["conclusion"]
    # 别的场景上别的臂塌缩，不影响 A5 闸门
    assert gate(marked(make_data(), {(BB, "A4", 1703)}))["conclusion"] == "这个优势不是见过 8×8 带来的"


def test_credit_sentence_needs_both_analyses_when_a3_or_a4_collapsed(out):
    assert out["two_by_two"]["direct"]["credit"]["structure_credited"] and "不能只用一致性损失解释" in out["two_by_two"]["direct"]["writing"]
    one = {(BB, "A4", 1703)}
    got = jd.judge(marked(make_data(), one))                                         # 替补没跑
    e = got["two_by_two"]["direct"]
    assert e["credit"]["structure_credited"] and e["credit"]["precondition_8_2_3"]["sentence_allowed"] is False     # 判定不变，句子不写
    assert e["writing"].startswith("σ_L、σ_0 的分维度判定照写") and "不写“不能只用一致性损失解释”这句" in e["writing"]
    assert e["writing_v10"] == out["two_by_two"]["direct"]["writing"]
    assert e["credit"]["precondition_8_2_3"]["states"] == dict(A3="clear", A4="collapsed")
    got = jd.judge(marked(make_data(), one, {(BB, "A4", 1706): (.66, OKM)}))          # 替补未塌缩，条件版也归结构
    e = got["two_by_two"]["direct"]
    assert e["credit"]["precondition_8_2_3"] == dict(states=dict(A3="clear", A4="collapsed"), conditional_structure_credited=True,
                                                    sentence_allowed=True, why=None, a1_a3_holds=True)
    assert e["writing"].startswith(out["two_by_two"]["direct"]["writing"]) and "两份分析都成立" in e["writing"] and "writing_v10" not in e
    got = jd.judge(marked(make_data(), one, {(BB, "A4", 1706): (.30, OKM)}))          # 没塌缩的 A4 比 A1 好：条件版不归结构
    e = got["two_by_two"]["direct"]
    assert e["credit"]["precondition_8_2_3"]["conditional_structure_credited"] is False and "不写" in e["writing"]
    got = jd.judge(marked(make_data(), unchecked={(PEND, "A3", 1704)}))
    e = got["two_by_two"]["direct"]
    assert e["credit"]["precondition_8_2_3"]["why"] == "A3、A4 的塌缩检查不全" and "不写" in e["writing"]


def test_incomplete_collapse_check_is_loud():
    got = jd.judge(marked(make_data(), unchecked={(PEND, "A2", 1704)}), draws=100)
    c = got["collapse"]
    assert not c["complete"] and not c["usable_for_formal_report"] and c["unjudged"] == [f"A2/{PEND}/seed1704"]
    assert c["table"][f"A2/{PEND}/seed1704"] == dict(status=jd.cs.UNCHECKED, r_col=None)
    assert c["annotations"] == {} and c["sensitivity"] is None        # 没判不等于塌缩：不标、不去种子位
    assert any("塌缩检查不全" in x and "seed1704" in x for x in got["problems"]) and "不能用于正式报告" in jd.markdown(got)
    assert got["judged"]["A1 − A3"]["direct"]["verdict"] == "胜出"                   # 照算
    data = marked(make_data())
    data.collapse[(DW, "A6", 1703)] = dict(status=jd.cs.UNDEFINED, r_col=None)
    assert jd.judge(data, draws=100)["collapse"]["both_hold"]["A1 − A6"] == dict(control="A6", control_state="unknown",
                                                                                 columns=dict(direct=None, rollout=None))
    # 失败（没有评测行）的运行也要有标记
    data = marked(make_data(skip={(DW, "A4", 1704)}))
    data.failed[(DW, "A4", 1704)] = dict(error_type="ValueError", message="nonfinite")
    assert jd.judge(data, draws=100)["collapse"]["unjudged"] == [f"A4/{DW}/seed1704"]


def test_collapse_in_the_min_version():
    data = marked(make_data(), {(DW, "A6", 1704), (BB, "A3", 1703), (PEND, "A6", 1703)}, {(DW, "A6", 1706): (.75, OKM)})
    got = jd.judge(data, version="min", draws=200)
    c = got["collapse"]
    assert set(c["annotations"]) == {"A1 − A6"} and c["annotations"]["A1 − A6"] == [f"A6 在 {DW} 的 1 / 3 条运行动作通路塌缩"]   # 弹球、单摆上的不进最小版
    assert not any(BB in k or k.startswith("A7") or k.startswith(f"A6/{PEND}") for k in c["table"]) and len(c["table"]) == 4*2*3+3+3
    assert c["reserve_table"] == {f"A6/{DW}/seed1706": OKM}
    assert c["conditional"]["seeds"][f"A6/{DW}"]["seeds"] == [1703, 1705, 1706] and set(c["conditional"]["seeds"]) == {
        f"A3/{DW}", f"A3/{PEND}", f"A4/{DW}", f"A4/{PEND}", f"A5/{DW}", f"A6/{DW}"}
    r = c["conditional"]["judged"]["A1 − A6"]["direct"]
    assert r["scope"] == "在双井上" and r["pairing"]["A6"] == {DW: [1703, 1705, 1706]} and r["verdict"] == "胜出"
    assert c["both_hold"]["A1 − A6"]["columns"] == dict(direct=True, rollout=True) and c["both_hold"]["A1 − A6"]["control_state"] == "collapsed"
    assert c["sensitivity"]["judged"]["A1 − A6"]["direct"]["seeds"] == [1703, 1705]
    assert got["reserve_runs_not_used"] == [f"A6/{DW}/seed1706"]


def test_load_reads_the_r_col_file_the_collapse_tool_writes(tmp_path, monkeypatch):
    """两份判分工具读同一个文件：collapse_stage1.py 写的 r_col.json（考卷相对判分 PEXAM6 也读它）。"""
    import json
    import summarize_stage1 as ss
    root = tmp_path/jd.jobs.root_dir("", "3m", "method").strip("/").rpartition("/")[2]
    scene = "double_well~encoder=vjepa21,prand=train"
    for seed, r in ((1703, .3), (1704, .001), (1705, None), (1706, .01)):
        (root/scene/f"seed{seed}"/"matched_transformer").mkdir(parents=True)
        if r is not None:
            path = root/"action-check"/scene/f"seed{seed}"/"matched_transformer.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(kind="action_check", dataset=f"{scene}-2000", split="validation", limit=None, seed=seed,
                                            condition="matched_transformer", job_dir=str(root/scene/f"seed{seed}"/"matched_transformer"),
                                            overall={"relative_shift:swap": r})))
    assert jd.cs.main(["--results", str(root), "--version", "min", "--reference-correction-done", "测试", "--output", str(tmp_path/"collapse")]) == 0
    monkeypatch.setattr(ss, "summarize", lambda roots: dict(results=[], problems=[]))
    data, _ = jd.load([root], tmp_path/"collapse"/"r_col.json")
    assert data.collapse == {(scene, "A3", 1703): dict(status=jd.cs.OK, r_col=.3), (scene, "A3", 1704): dict(status=jd.cs.COLLAPSED, r_col=.001),
                             (scene, "A3", 1705): dict(status=jd.cs.UNCHECKED, r_col=None), (scene, "A3", 1706): dict(status=jd.cs.OK, r_col=.01)}


def test_r_col_file_values_and_scene_keys(tmp_path):
    import json
    path = tmp_path/"r_col.json"
    path.write_text(json.dumps({"double_well": {"A3": {"1703": 0.0099, "1704": 0.01, "1705": None, "1706": "x", "1707": -1.}},
                                PEND: {"A1": {"1703": float("inf")}}}))
    marks = jd.read_r_col(path)
    assert [marks[("double_well", "A3", sd)]["status"] for sd in (1703, 1704, 1705, 1706, 1707)] == [
        jd.cs.COLLAPSED, jd.cs.OK, jd.cs.UNCHECKED, jd.cs.UNCHECKED, jd.cs.UNCHECKED]          # 严格小于 0.01；不是有限非负数 = 未知
    assert marks[(PEND, "A1", 1703)] == dict(status=jd.cs.UNCHECKED, r_col=None)
    for bad in ({"double_well": {"B9": {"1703": .1}}}, {"double_well": [1]}, [1], {"double_well": {"A3": .2}}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            jd.read_r_col(path)
    # 场景键是基本名（double_well）时也对得上数据里的场景目录名
    data = make_data()
    data.collapse = {(jd._base(s), arm, sd): dict(BADM if (s, arm, sd) == (DW, "A3", 1704) else OKM) for (s, arm, sd) in data.cells}
    c = jd.judge(data, draws=50)["collapse"]
    assert c["complete"] and c["annotations"]["A1 − A3"] == [f"A3 在 {DW} 的 1 / 3 条运行动作通路塌缩"]


def test_unknown_runs_block_sensitivity_and_conditional():
    """补注二 (6)：r_col 未知既不算塌缩也不算未塌缩；这项比较里有未知的运行时敏感性表不做，对照的原始运行有未知时不出条件版。"""
    data = marked(make_data(), {(DW, "A3", 1704), (DW, "A4", 1703)}, {(DW, "A3", 1706): (.8, OKM), (DW, "A4", 1706): (.66, OKM)},
                  unchecked={(PEND, "A3", 1705)})
    c = jd.judge(data, draws=100)["collapse"]
    r = c["sensitivity"]["judged"]["A1 − A3"]["direct"]
    assert r["verdict"] == "不出" and "未知" in r["reason"] and "补算" in r["reason"]
    assert c["sensitivity"]["described"]["A1 − A4"]["direct"]["seeds"] == [1704, 1705]          # 不涉及未知运行的比较照做
    assert c["conditional"]["seeds"][f"A3/{PEND}"]["seeds"] is None and c["conditional"]["seeds"][f"A3/{DW}"]["seeds"] == [1703, 1705, 1706]
    assert c["conditional"]["judged"]["A1 − A3"]["direct"]["verdict"] == "不出"                 # 整臂不出条件版
    assert c["both_hold"]["A1 − A3"]["control_state"] == "unknown" and c["both_hold"]["A1 − A3"]["columns"] == dict(direct=None, rollout=None)
    assert c["observation_reserve"] == dict(runs=2, collapsed=0) and "替补运行：2 条里塌缩 0 条" in jd.markdown(jd.judge(data, draws=100))
    # 只在双井上做的比较不看别的场景的运行（补注二 (5)）：单摆上 A5 没有运行，A3 在单摆的未知也不影响 A1 对 A5
    assert c["a5_gate"]["a5_state"] == "clear" and "A1 − A5" not in c["annotations"]


# ---- 训练发散、没有选中检查点的运行（预登记 §7 补注四第 20、21 条，16:31 UTC）：塌缩状态“不适用”，照“未知”办，只是没有可补算的 ----

LOST = dict(status=jd.cs.DIVERGED, r_col=None)


def lost_run(data, key, message="updated parameter is nonfinite"):
    data.cells.pop(key, None)
    data.failed[key] = dict(error_type="ValueError", message=message)
    data.collapse[key] = dict(LOST)
    return data


def test_diverged_file_next_to_r_col(tmp_path):
    import json
    path = tmp_path/"r_col.json"
    path.write_text(json.dumps({DW: {"A3": {"1703": .2, "1704": None, "1705": None}}}))
    (tmp_path/"diverged.json").write_text(json.dumps([["A3", DW, 1704]]))
    marks = jd.read_r_col(path)
    assert marks[(DW, "A3", 1704)] == LOST and marks[(DW, "A3", 1705)] == dict(status=jd.cs.UNCHECKED, r_col=None)   # null 且不在表里 = 未知
    assert marks[(DW, "A3", 1703)]["status"] == jd.cs.OK
    (tmp_path/"stopped_early.json").write_text(json.dumps([["A3", DW, 1705]]))                # 提前检查停止：另一份文件，标签单列
    marks = jd.read_r_col(path)
    assert marks[(DW, "A3", 1705)] == dict(status=jd.cs.STOPPED, r_col=None) and marks[(DW, "A3", 1704)] == LOST
    for name in ("diverged.json", "stopped_early.json"):
        keep = (tmp_path/name).read_text()
        for bad in ([["A3", DW, 1703]], [["A3", DW, 1707]], [["A3", DW]], {"A3": 1}, ["A3"]):   # 有 r_col 却记发散；不在 r_col.json 里；格式不对
            (tmp_path/name).write_text(json.dumps(bad))
            with pytest.raises(ValueError):
                jd.read_r_col(path)
        (tmp_path/name).write_text(keep)
    (tmp_path/"stopped_early.json").write_text(json.dumps([["A3", DW, 1704]]))                # 两份都列了同一条
    with pytest.raises(ValueError):
        jd.read_r_col(path)
    (tmp_path/"stopped_early.json").unlink()
    (tmp_path/"diverged.json").write_text("[]")
    assert jd.read_r_col(path)[(DW, "A3", 1704)]["status"] == jd.cs.UNCHECKED


def test_diverged_run_is_settled_but_read_like_unknown():
    data = lost_run(marked(make_data(), {(DW, "A4", 1703)}, {(DW, "A4", 1706): (.66, OKM), (PEND, "A3", 1706): (.8, OKM)}), (PEND, "A3", 1705))
    got = jd.judge(data, draws=100, code=SAME_CODE)
    c = got["collapse"]
    assert c["complete"] and c["usable_for_formal_report"] and c["unjudged"] == []          # 没有可补算的：不算检查不全
    assert not any("塌缩检查不全" in x for x in got["problems"])
    assert c["table"][f"A3/{PEND}/seed1705"] == LOST
    assert "A1 − A3" not in c["annotations"]                                                 # 不适用不算塌缩：不标
    assert c["both_hold"]["A1 − A3"]["control_state"] == "unknown" and c["both_hold"]["A1 − A3"]["columns"] == dict(direct=None, rollout=None)
    r = c["sensitivity"]["two_by_two"]["direct"]["contrasts"]["lambda_TF"]                   # A4 − A3：A3 有发散的运行，敏感性表不做
    assert r["verdict"] == "不出" and "补注四 (20)" in r["reason"]
    assert c["sensitivity"]["described"]["A1 − A4"]["direct"]["seeds"] == [1704, 1705]      # 不涉及发散运行的比较照做
    assert got["judged"]["A1 − A3"]["direct"]["verdict"] == "不出" and "训练发散" in got["judged"]["A1 − A3"]["direct"]["reason"]   # v1.0：缺一条不出
    seeds = c["conditional"]["seeds"]
    assert seeds[f"A3/{PEND}"]["seeds"] is None and "不出条件版" in seeds[f"A3/{PEND}"]["note"]   # 有替补 1706 也不用：这个对照不出条件版
    assert seeds[f"A4/{DW}"]["seeds"] == [1704, 1705, 1706]
    assert c["conditional"]["judged"]["A1 − A3"]["direct"]["verdict"] == "不出"
    assert "credit" not in got["two_by_two"]["direct"] and "不出功劳归属" in got["two_by_two"]["direct"]["writing"]
    assert c["observation"]["TF（A3、A4、A5）"]["runs"] == 9+9+3-1                              # 观察句只数判过的
    text = jd.markdown(got)
    assert f"发散的运行（训练发散、没有选中的检查点：r_col 记无，塌缩状态不适用；补注四 (20)）：A3/{PEND}/seed1705" in text
    assert "不能用于正式报告" not in text


def test_diverged_and_unchecked_together_is_still_incomplete():
    data = lost_run(marked(make_data(), unchecked={(DW, "A3", 1703)}), (PEND, "A3", 1705))
    c = jd.judge(data, draws=50)["collapse"]
    assert not c["complete"] and c["unjudged"] == [f"A3/{DW}/seed1703"]


def test_a5_gate_and_credit_wording_with_a_diverged_run():
    def gate(data):
        return jd.judge(data, draws=300)["collapse"]["a5_gate"]
    g = gate(lost_run(marked(make_data()), (DW, "A5", 1705)))                                # A5 缺一条：A1 对 A5 照 v1.0 不出，肯定句写不了
    assert g["a5_state"] == "unknown" and "写不了" in g["conclusion"] and "训练发散" in g["conclusion"] and g["a1_a5_rollout"] == "不出"
    data = marked(make_data())                                                              # 标记说发散、可分数还在（不该出现）：也不写肯定句
    data.collapse[(DW, "A5", 1705)] = dict(LOST)
    assert gate(data)["conclusion"] == "没能排除（A5 有训练发散的运行，塌缩状态不适用）"
    data.collapse[(DW, "A5", 1704)] = dict(status=jd.cs.UNCHECKED, r_col=None)              # 还有没判的：是检查不全
    assert gate(data)["conclusion"] == "没能排除（A5 的塌缩检查不全）"
    data = marked(make_data())
    data.collapse[(PEND, "A4", 1703)] = dict(LOST)
    pre = jd.judge(data, draws=300)["two_by_two"]["direct"]["credit"]["precondition_8_2_3"]
    assert pre["sentence_allowed"] is False and pre["why"] == "A3、A4 有训练发散的运行，塌缩状态不适用"


def test_a4_marked_diverged_counts_even_when_the_message_is_not_recognised():
    """补注四 (21)：任一条 A4 运行训练发散都按 §4.3 办；塌缩表记了“训练发散”的 A4 运行也算（和考卷判分读同一份 diverged.json）。"""
    data = lost_run(marked(make_data()), (PEND, "A4", 1704), message="training stopped")
    got = jd.judge(data, draws=100)["two_by_two"]
    assert all(got[c]["a4_dragged"] and f"{PEND}/seed1704" in got[c]["a4_dragged_reason"] for c in ("direct", "rollout"))
    data = marked(make_data())                                                              # 没有这个标记、失败原因也认不出：不算
    del data.cells[(PEND, "A4", 1704)]
    data.failed[(PEND, "A4", 1704)] = dict(error_type="ValueError", message="training stopped")
    assert not jd.judge(data, draws=100)["two_by_two"]["direct"]["a4_dragged"]
    data = lost_run(marked(make_data()), (PEND, "A4", 1704), message="training stopped")     # 场景键是基本名也认
    data.collapse = {(jd._base(s), a, sd): v for (s, a, sd), v in data.collapse.items()}
    got = jd.judge(data, draws=100)
    assert got["two_by_two"]["direct"]["a4_dragged"] and got["a4_report"]["diverged_runs"] == [f"{PEND}/seed1704"]
    got = jd.judge(lost_run(marked(make_data()), (BB, "A4", 1704)), version="min", draws=100)   # 最小版不看第三个场景的运行
    assert not got["two_by_two"]["direct"]["a4_dragged"]


def test_early_check_stop_is_treated_like_a_diverged_run_but_is_not_a4_divergence():
    """补注五第 27 条 (b)：ConsistencyTooWeak 的运行各处照发散的运行办（不适用、算已判、所在的对不出判定），标签单列，不算 A4 训练发散。"""
    data = lost_run(marked(make_data()), (PEND, "A4", 1704), message="一致性太弱")
    data.collapse[(PEND, "A4", 1704)] = dict(status=jd.cs.STOPPED, r_col=None)
    got = jd.judge(data, draws=100)
    c = got["collapse"]
    assert c["complete"] and c["unjudged"] == [] and c["table"][f"A4/{PEND}/seed1704"]["status"] == jd.cs.STOPPED
    assert not got["two_by_two"]["direct"]["a4_dragged"] and got["a4_report"]["diverged_runs"] == []
    assert got["a4_report"]["failed"][f"{PEND}/seed1704"] == dict(error_type="ValueError", message="一致性太弱", diverged=False, stopped_early=True)
    assert "提前检查停止" in got["described"]["A1 − A4"]["direct"]["reason"] and "per_seed" not in got["described"]["A1 − A4"]["direct"]
    assert c["both_hold"]["A1 − A3"]["control_state"] == "clear"
    text = jd.markdown(got)
    assert f"提前检查停止的运行（一致性项太弱" in text and f"A4/{PEND}/seed1704" in text and "要报“合并思考”线程和 Jerry" in text
    data = marked(make_data())                                                              # 措辞：两种都有时都写出来
    data.collapse[(PEND, "A4", 1703)] = dict(status=jd.cs.STOPPED, r_col=None)
    data.collapse[(DW, "A3", 1703)] = dict(LOST)
    pre = jd.judge(data, draws=100)["two_by_two"]["direct"]["credit"]["precondition_8_2_3"]
    assert pre["why"] == "A3、A4 有训练发散、提前检查停止的运行，塌缩状态不适用" and pre["sentence_allowed"] is False


# ---- 预登记补注六第 29 条（16:59 UTC）：整帧一半照考卷判分的从严读法 ----

def test_full_version_needs_the_bound_scenes_given_explicitly():
    data = make_data()                                             # 双井、单摆、弹球
    jd.check_scenes(data, "full", "bouncing_balls")
    jd.check_scenes(data, "min")                                   # 最小版只看双井、单摆在不在
    for version, third in (("full", "push"), ("full", None), ("min", "bouncing_balls"), ("full", "double_well")):
        with pytest.raises(ValueError):
            jd.check_scenes(data, version, third)
    with pytest.raises(ValueError):
        jd.judge(data, draws=20, version="full", third="push")
    with pytest.raises(ValueError):
        jd.judge(data, draws=20, version="full", check=True)       # 命令行入口：完整版不给第三个场景不出
    assert jd.judge(data, draws=20, version="full", third="bouncing_balls", check=True)["version"] == "full"
    gone = jd.Data({k: v for k, v in data.cells.items() if k[0] != PEND}, {k: v for k, v in data.identity.items() if k[0] != PEND})
    for version, third in (("min", None), ("full", "bouncing_balls")):
        with pytest.raises(ValueError):
            jd.check_scenes(gone, version, third)


def test_cli_refuses_a_wrong_third_scene_flag():
    for argv in (["--results", "x", "--output", "o", "--version", "full"], ["--results", "x", "--output", "o", "--version", "min", "--third", "push"]):
        with pytest.raises(SystemExit):
            jd.main(argv)


def test_credit_sentence_also_needs_a1_to_beat_a3_in_that_column():
    """(6)：§4.3 第一行的归因句另要 A1 对 A3 在这一项正式胜出；A3 有塌缩运行时未塌缩条件版里也要胜出。"""
    # 一个种子上 A3 比 A1、A4 都好，另两个种子反过来：σ_L、σ_0 都过，A4 对 A3 不落后，但 A1 对 A3 三个种子不同号
    odd = dict(FACTORS, A1={1703: .74, 1704: .70, 1705: .70}, A2={1703: .60, 1704: .61}, A3={1703: .70, 1704: .80, 1705: .80},
               A4={1703: .80, 1704: .78, 1705: .78})
    got = jd.judge(marked(make_data(odd)), draws=300)
    e = got["two_by_two"]["direct"]
    assert e["credit"]["structure_credited"] and got["judged"]["A1 − A3"]["direct"]["verdict"] != "胜出"    # 判据 A 过，可 A1 没胜 A3
    pre = e["credit"]["precondition_8_2_3"]
    assert pre["a1_a3_holds"] is False and pre["sentence_allowed"] is False and "A1 对 A3 在这一列没有正式胜出" in pre["why"]
    assert "不写“不能只用一致性损失解释”这句" in e["writing"] and "不能只用一致性损失解释" in e["writing_v10"]
    got = jd.judge(marked(make_data(seeds=(1703, 1704))), draws=300)                       # 两个种子：不是正式胜出
    cr = got["two_by_two"]["direct"].get("credit")
    assert cr is None or cr["precondition_8_2_3"]["a1_a3_holds"] is False
    # A3 有塌缩运行，替补比 A1 还好：条件版里 A1 对 A3 不胜
    hit = {(s, "A3", 1703) for s in SCENES}
    got = jd.judge(marked(make_data(), hit, {(s, "A3", 1706): (.30, OKM) for s in SCENES}), draws=300)
    pre = got["two_by_two"]["direct"]["credit"]["precondition_8_2_3"]
    assert pre["a1_a3_holds"] is False and pre["sentence_allowed"] is False
    got = jd.judge(marked(make_data(), hit, {(s, "A3", 1706): (.80, OKM) for s in SCENES}), draws=300)   # 替补和原来差不多：两份都成立
    pre = got["two_by_two"]["direct"]["credit"]["precondition_8_2_3"]
    assert pre["a1_a3_holds"] is True and pre["sentence_allowed"] is True


# ---- 同一个判定里的运行必须出自同一份代码（预登记 v1.2 补注七第 30 条） ----

M1, M2, M3 = (c*64 for c in "abc")
FILES = {"run.py": "1", "src/po_jepa/model.py": "2", "configs/train/v7.yaml": "3", "tools/judge_stage1.py": "4", "docs/a.md": "5"}


def _run(root, name, manifest=M1, consumer=None, sources=None, prereg=True, evaluation=True):
    import json
    folder = root/name
    (folder/"evaluation"/"c").mkdir(parents=True, exist_ok=True)
    (folder/"job.json").write_text(json.dumps(dict(condition="c")))
    if prereg:
        (folder/"preregistration.json").write_text(json.dumps(dict(
            delivery_manifest_sha256=manifest, consumer_sha256=consumer or {"src/po_jepa/model.py": "m"}, seed=1703)))
    if evaluation:
        (folder/"evaluation"/"c"/"registration.json").write_text(json.dumps(dict(queries=[], sources=sources or dict(
            training_consumer_sha256={"src/po_jepa/model.py": "m"}, evaluation_source_sha256={"src/po_jepa/runtime/evaluation.py": "e"}))))
    return folder


def _copies(root, **versions):
    """<root>/<sha256>.json：每份是 dict(files_sha256=…)；返回 {名字: sha256}。"""
    import hashlib
    import json
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, files in versions.items():
        raw = json.dumps(dict(files_sha256=files)).encode()
        out[name] = hashlib.sha256(raw).hexdigest()
        (root/f"{out[name]}.json").write_bytes(raw)
    return out


def test_same_manifest_and_consumer_is_the_same_code(tmp_path):
    runs = {f"A{i}/dw/seed1703": _run(tmp_path, f"r{i}") for i in (1, 2, 3)}
    got = jd.code_consistency(runs, {"A4 标定/dw": M1})
    assert got["consistent"] and got["status"] == "同一份代码" and got["runs"] == 4 and got["reasons"] == []
    assert got["manifests"] == {M1: [*sorted(runs), "A4 标定/dw"]} and got["consumer"] is None and got["evaluation"] is None
    assert got["differing_sources"] == got["differing_outside_sources"] == got["missing_manifests"] == got["unreadable"] == []


def test_consumer_difference_is_a_mismatch_even_with_one_manifest(tmp_path):
    runs = {"A1/dw/seed1703": _run(tmp_path, "a"), "A3/dw/seed1703": _run(tmp_path, "b"),
            "A3/dw/seed1704": _run(tmp_path, "c", consumer={"src/po_jepa/model.py": "other", "src/po_jepa/spectral_backends.py": "new"})}
    got = jd.code_consistency(runs)
    assert not got["consistent"] and got["status"] == "代码不一致"
    assert got["consumer"] == dict(files=["src/po_jepa/model.py", "src/po_jepa/spectral_backends.py"],
                                   groups=[["A1/dw/seed1703", "A3/dw/seed1703"], ["A3/dw/seed1704"]])
    assert "consumer_sha256 不全相同" in got["reasons"][0] and "A3/dw/seed1704" in got["reasons"][0] and "A1/dw" not in got["reasons"][0]


def test_different_manifests_are_compared_file_by_file(tmp_path):
    """MANIFEST 摘要不同：逐文件比，差异全在 R 之外才算相同并列出；R 里有一个文件不同就是不一致；取不到副本按不同处理。"""
    shas = _copies(tmp_path/"manifests", base=FILES, tools=dict(FILES, **{"tools/judge_stage1.py": "x", "tests/t.py": "new"}),
                   src=dict(FILES, **{"src/po_jepa/model.py": "x"}), config=dict(FILES, **{"configs/train/v7.yaml": "x"}),
                   entry=dict(FILES, **{"run.py": "x"}), more={**FILES, "src/po_jepa/new.py": "n"})
    def check(other, manifests=tmp_path/"manifests"):
        runs = {"A1/dw/seed1703": _run(tmp_path, f"a-{other}", shas["base"]), "A3/dw/seed1703": _run(tmp_path, f"b-{other}", shas["base"]),
                "A3/dw/seed1706": _run(tmp_path, f"c-{other}", shas[other])}
        return jd.code_consistency(runs, None, manifests)
    got = check("tools")
    assert got["consistent"] and got["differing_outside_sources"] == ["tests/t.py", "tools/judge_stage1.py"] and got["differing_sources"] == []
    assert len(got["manifests"]) == 2
    for other, name in (("src", "src/po_jepa/model.py"), ("config", "configs/train/v7.yaml"), ("entry", "run.py"), ("more", "src/po_jepa/new.py")):
        got = check(other)
        assert not got["consistent"] and got["differing_sources"] == [name], other
        assert f"结果相关源码不同（文件：{name}；和多数不同的运行：A3/dw/seed1706）" in got["reasons"]
    for manifests in (None, tmp_path/"nowhere"):                      # 没给目录、目录里没有
        got = check("tools", manifests)
        assert not got["consistent"] and sorted(got["missing_manifests"]) == sorted([shas["base"], shas["tools"]])
    # 副本的内容和文件名（sha256）对不上：不算取到。放的是另一份合法的 MANIFEST，不核文件名的话会被当成“只差 R 之外”
    (tmp_path/"manifests"/f"{shas['tools']}.json").write_bytes((tmp_path/"manifests"/f"{shas['base']}.json").read_bytes())
    got = check("tools")
    assert not got["consistent"] and got["missing_manifests"] == [shas["tools"]] and "按不同处理" in got["reasons"][0]


def test_unreadable_registration_counts_as_different(tmp_path):
    ok = {"A1/dw/seed1703": _run(tmp_path, "a"), "A3/dw/seed1703": _run(tmp_path, "b")}
    for name, kwargs, lacking in (("noreg", dict(prereg=False), "manifest、consumer"), ("noeval", dict(evaluation=False), "evaluation"),
                                  ("badsha", dict(manifest="d"), "manifest")):
        got = jd.code_consistency(dict(ok, **{"A3/dw/seed1704": _run(tmp_path, name, **kwargs)}))
        assert not got["consistent"] and got["unreadable"] == [f"A3/dw/seed1704（缺 {lacking}）"], name
    got = jd.code_consistency(dict(ok, **{"A3/dw/seed1704": tmp_path/"does-not-exist"}))
    assert not got["consistent"] and "A3/dw/seed1704" in got["unreadable"][0]
    got = jd.code_consistency(ok, {"A4 标定/dw": None})                # 标定没有登记 MANIFEST 摘要
    assert not got["consistent"] and got["unreadable"] == ["A4 标定/dw（缺 manifest_sha256）"]


def test_calibration_and_evaluation_code_are_part_of_the_check(tmp_path):
    shas = _copies(tmp_path/"manifests", base=FILES, src=dict(FILES, **{"src/po_jepa/model.py": "x"}), docs=dict(FILES, **{"docs/a.md": "x"}))
    runs = {"A1/dw/seed1703": _run(tmp_path, "a", shas["base"]), "A4/dw/seed1703": _run(tmp_path, "b", shas["base"])}
    got = jd.code_consistency(runs, {"A4 标定/dw": shas["src"]}, tmp_path/"manifests")       # 标定用的代码和训练不同
    assert not got["consistent"] and "A4 标定/dw" in got["reasons"][0] and got["differing_sources"] == ["src/po_jepa/model.py"]
    assert jd.code_consistency(runs, {"A4 标定/dw": shas["docs"]}, tmp_path/"manifests")["consistent"]
    other = dict(training_consumer_sha256={"src/po_jepa/model.py": "m"}, evaluation_source_sha256={"src/po_jepa/runtime/evaluation.py": "fixed"})
    got = jd.code_consistency(dict(runs, **{"A3/dw/seed1703": _run(tmp_path, "c", shas["base"], sources=other)}))
    assert not got["consistent"] and got["evaluation"]["files"] == ["evaluation_source_sha256:src/po_jepa/runtime/evaluation.py"]
    assert "测试评测登记的源码摘要" in got["reasons"][0] and "A3/dw/seed1703" in got["reasons"][0]


def _with_folders(data, root, special=None):
    """给合成格子配上运行目录；special = {(场景, 臂, 种子): _run 的参数}。"""
    for i, (key, job) in enumerate(sorted(data.cells.items())):
        job["folder"] = str(_run(root, f"cell{i}", **(special or {}).get(key, {})))
    for i, (key, job) in enumerate(sorted(data.identity.items())):
        job = dict(job)
        job["folder"] = str(_run(root, f"identity{i}"))
        data.identity[key] = job
    return data


WIRED = jd.CodeCheck(unregistered=())        # 核代码，评测输出的摘要当作都登记了


def test_code_check_covers_original_runs_identity_and_calibration_per_version(tmp_path):
    data = _with_folders(marked(make_data(), reserve={(DW, "A3", 1706): (.9, OKM)}), tmp_path)
    data.calibration_code = {DW: M1, PEND: M1, BB: M1}
    got = jd.judge(data, code=WIRED)
    code = got["code"]
    assert code["checked"] and code["primary"]["consistent"] and code["conditional"] == code["primary"]     # 没有顶上去的替补
    assert code["primary"]["runs"] == len(make_data().cells)+len(data.identity)+3 and code["conditional_reserve_runs"] == []
    assert code["unused_reserve_runs_differ"] == [] and code["unregistered"] == []
    assert not any("第 30 条" in x for x in got["problems"]) and got["collapse"]["usable_for_formal_report"]
    small = jd.judge(data, version="min", code=WIRED)["code"]         # 最小版只核它用到的场景和臂
    used = jd.restrict(data, "min")
    assert small["primary"]["runs"] == len(used.cells)+len(used.identity)+2 < code["primary"]["runs"]
    assert not any(BB in label for labels in small["primary"]["manifests"].values() for label in labels)
    plain_out = jd.judge(marked(make_data(), reserve={(DW, "A3", 1706): (.9, OKM)}))       # 不给 code：没核，写明不能用于正式报告
    assert plain_out["code"] == dict(checked=False) and any("没有核" in x and "不能用于正式报告" in x for x in plain_out["problems"])
    assert plain_out["judged"] == got["judged"]


def test_mismatch_among_original_runs_gives_no_judgement(tmp_path):
    for key, kwargs in (((PEND, "A3", 1704), dict(consumer={"src/po_jepa/model.py": "other"})), ((DW, "A1", 1703), dict(manifest=M2)),
                        ((BB, "A6", 1705), dict(prereg=False))):
        data = _with_folders(marked(make_data()), tmp_path/"-".join(map(str, key[1:])), {key: kwargs})
        with pytest.raises(jd.CodeMismatch) as error:
            jd.judge(data, code=WIRED)
        assert not error.value.report["consistent"] and "代码不一致" in str(error.value) and f"{key[1]}/{key[0]}/seed{key[2]}" in str(error.value)
    data = _with_folders(marked(make_data()), tmp_path/"calibration")       # A4 的标定用了另一份代码
    data.calibration_code = {DW: M2}
    with pytest.raises(jd.CodeMismatch, match="A4 标定"):
        jd.judge(data, code=WIRED)
    data = _with_folders(marked(make_data()), tmp_path/"bb", {(BB, "A3", 1704): dict(manifest=M2)})   # 最小版不用弹球：最小版照出
    assert jd.judge(data, version="min", code=WIRED)["judged"]
    with pytest.raises(jd.CodeMismatch):
        jd.judge(data, code=WIRED)


RESERVE = {(DW, "A3", 1706): (.9, OKM), (PEND, "A3", 1706): (.5, BADM), (PEND, "A3", 1707): (.7, OKM)}
COLLAPSED = {(DW, "A3", 1704), (PEND, "A3", 1703)}


def test_only_the_reserve_runs_a_judgement_uses_are_checked(tmp_path):
    """条件版只核实际顶上去的替补运行（双井 1706、单摆 1707）；没顶上去的（单摆 1706，自己也塌缩）代码不同只提示。"""
    same = _with_folders(marked(make_data(), COLLAPSED, RESERVE), tmp_path/"same")
    want = jd.judge(same, code=WIRED)
    assert want["code"]["conditional_reserve_runs"] == [f"A3/{DW}/seed1706", f"A3/{PEND}/seed1707"]
    assert want["code"]["conditional"]["runs"] == want["code"]["primary"]["runs"]+2 and want["code"]["unused_reserve_runs_differ"] == []
    assert want["collapse"]["conditional"]["judged"]["A1 − A3"]["direct"]["verdict"] != "不出"
    data = _with_folders(marked(make_data(), COLLAPSED, RESERVE), tmp_path/"unused", {(PEND, "A3", 1706): dict(manifest=M3)})
    got = jd.judge(data, code=WIRED)
    assert got["code"]["conditional"]["consistent"] and f"A3/{PEND}/seed1706" in got["code"]["unused_reserve_runs_differ"][0]
    assert got["collapse"]["conditional"] == want["collapse"]["conditional"] and got["judged"] == want["judged"]
    assert not any("代码不一致" in x for x in got["problems"]) and got["reserve_runs_not_used"] == want["reserve_runs_not_used"]


def test_mismatch_in_a_used_reserve_run_keeps_the_primary_and_drops_the_conditional(tmp_path):
    same = _with_folders(marked(make_data(), COLLAPSED, RESERVE), tmp_path/"same")
    want = jd.judge(same, code=WIRED)
    plain_want = jd.judge(marked(make_data(), COLLAPSED))            # 没有任何替补运行时的输出：写作表应当和它一样
    data = _with_folders(marked(make_data(), COLLAPSED, RESERVE), tmp_path/"differ", {(PEND, "A3", 1707): dict(manifest=M3)})
    got = jd.judge(data, code=WIRED)
    assert got["code"]["primary"]["consistent"] and not got["code"]["conditional"]["consistent"]
    assert got["judged"] == want["judged"] and got["two_by_two"]["direct"]["contrasts"] == want["two_by_two"]["direct"]["contrasts"]
    assert got["two_by_two"]["direct"].get("writing") == plain_want["two_by_two"]["direct"].get("writing")   # 重算从没改过的写作表开始
    cond = got["collapse"]["conditional"]
    assert cond is None or all(r["verdict"] == "不出" for r in cond["judged"]["A1 − A3"].values())      # 替补运行整批不用
    assert got["reserve_runs_not_used"] == [] and any("代码不一致" in x and "未塌缩条件版不出" in x and f"A3/{PEND}/seed1707" in x for x in got["problems"])
    assert "代码不一致" in jd.markdown(got)


def test_outputs_without_registered_code_are_not_formal(tmp_path):
    """第 30 条 (c)(d)：动作检查的输出现在不登记摘要，用到它的结论不是正式判定；没读塌缩表时不涉及。"""
    assert jd.UNREGISTERED == ("动作检查",) and jd.CodeCheck().unregistered == jd.UNREGISTERED
    data = _with_folders(marked(make_data()), tmp_path/"a")
    got = jd.judge(data, code=jd.CodeCheck())
    assert got["code"]["unregistered"] == ["动作检查"] and not got["collapse"]["usable_for_formal_report"]
    assert any("这一类输出没有登记摘要" in x and "动作检查" in x and "不是正式判定" in x for x in got["problems"])
    assert got["judged"] == jd.judge(data, code=WIRED)["judged"]
    bare = _with_folders(make_data(), tmp_path/"b")                   # 没有塌缩表
    assert jd.judge(bare, code=jd.CodeCheck())["code"]["unregistered"] == []


def test_load_reads_the_calibration_manifest(tmp_path, monkeypatch):
    import json
    import summarize_stage1 as ss
    method = tmp_path/jd.jobs.root_dir("", "3m", "method").strip("/").rpartition("/")[2]
    for scene, complete in ((DW, dict(command="calibrate-addon", manifest_sha256=M2)), (PEND, dict(command="check-addon", manifest_sha256=M1)),
                            (BB, None)):
        (method/"calibrate-addon"/scene/"tasks").mkdir(parents=True)
        (method/"calibrate-addon"/scene/"tasks"/"calibration-transformer_consistency.json").write_text(json.dumps(dict(time_weight=.3)))
        if complete:
            (method/"calibrate-addon"/scene/"COMPLETE.json").write_text(json.dumps(complete))
    (method/"calibrate-addon"/"COMPLETE.json").write_text(json.dumps(dict(command="calibrate-addon", manifest_sha256=M3)))   # 场景目录之外的不认
    monkeypatch.setattr(ss, "summarize", lambda roots: dict(results=[], problems=[], missing=[]))
    data, _ = jd.load([method])
    assert data.calibration_code == {DW: M2, PEND: None, BB: None}
    assert jd.restrict(data, "min").calibration_code == {DW: M2, PEND: None}


def test_command_line_writes_only_the_mismatch_report(tmp_path, monkeypatch, capsys):
    import json
    data = _with_folders(marked(make_data()), tmp_path/"runs", {(DW, "A3", 1704): dict(consumer={"src/po_jepa/model.py": "other"})})
    monkeypatch.setattr(jd, "load", lambda roots, r_col=None: (data, None))
    monkeypatch.setattr(jd, "check_scenes", lambda *a, **k: None)
    out_dir = tmp_path/"judgement"
    out_dir.mkdir()
    (out_dir/"stage1_judgement.json").write_text("{}")               # 上一次留下的旧判定
    assert jd.main(["--results", str(tmp_path/"x"), "--output", str(out_dir), "--version", "full", "--third", "bouncing_balls"]) == 1
    err = capsys.readouterr().err
    assert "stage 1 judgement NOT written" in err and "代码不一致" in err and "STALE" in err and "stage1_judgement.json" in err
    report = json.loads((out_dir/"stage1_code_mismatch.json").read_text(encoding="utf-8"))
    assert report["status"] == "代码不一致" and report["code"]["consumer"]["files"] == ["src/po_jepa/model.py"]
    assert set(report) == {"stage", "status", "version", "code"}     # 没有任何判定内容
    text = (out_dir/"STAGE1_CODE_MISMATCH.md").read_text(encoding="utf-8")
    assert "不出正式判定" in text and f"A3/{DW}/seed1704" in text and not (out_dir/"STAGE1_JUDGEMENT.md").exists()
    assert (out_dir/"stage1_judgement.json").read_text() == "{}"     # 旧文件不动，只在报错里点名
    clean = _with_folders(marked(make_data()), tmp_path/"clean")     # 一致：照常写判定，输出里带核对记录
    monkeypatch.setattr(jd, "load", lambda roots, r_col=None: (clean, None))
    assert jd.main(["--results", str(tmp_path/"x"), "--output", str(tmp_path/"ok"), "--version", "full", "--third", "bouncing_balls"]) == 0
    written = json.loads((tmp_path/"ok"/"stage1_judgement.json").read_text(encoding="utf-8"))
    assert written["code"]["primary"]["consistent"] and written["code"]["checked"] and not (tmp_path/"ok"/"stage1_code_mismatch.json").exists()
    assert written["code"]["unregistered"] == ["动作检查"]            # 命令行用 UNREGISTERED

"""PEXAM6：物理考卷的 Stage 1 相对比较（规格 §14；预登记 unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.0）。"""
import math

import numpy as np
import pytest

from po_jepa import physics_exam_relative as R

DWS = "double_well~prand=train:2000"
ADS = "advection_diffusion~prand=train:2000"
PES = "pendulum~prand=train:2000"
SEEDS = (1703, 1704, 1705)
N = 20
CELLS = [("accuracy", "fine_main", 1, "y"), ("accuracy", "fine_main", 2, "y"), ("causal", "fine_cf", 1, "y"),
         ("spatial", "coarse_main", 1, "y"), ("spatial", "native12_main", 1, "y"), ("temporal", "stepwise", 2, "y")]


def make(estar, scenes=(DWS, ADS, PES), seeds=SEEDS, missing=(), cells=CELLS, admitted=None, diverged=(), noise=0.):
    """estar(scene, arm, seed, cell) → 目标 e*；每条轨迹 2 个窗口，floor 每窗口 1，static 每窗口 11 → e = 1 + 10 e*。"""
    rng = np.random.default_rng(0)
    answers, refs = {}, {}
    ids = np.arange(1800, 1800+N)
    for s in scenes:
        refs[s] = dict(ids=ids, cells={k: dict(floor=np.full(N, 2.), static=np.full(N, 22.), cnt=np.full(N, 2.)) for k in cells})
        for arm in ("A1", "A2", "A3", "A4", "A5", "A6"):
            if arm == "A5" and s != DWS:
                continue
            for sd in seeds:
                cs = {}
                for k in cells:
                    if (s, arm, k) in missing:
                        continue
                    e = estar(s, arm, sd, k)
                    jitter = noise*rng.standard_normal(N)
                    cs[k] = (2*(1+10*e)+jitter-jitter.mean(), np.full(N, 2.))
                answers[(s, arm, sd)] = dict(ids=ids, cells=cs)
    return R.Table("ID", answers, refs, admitted or {s: set(cells) for s in scenes}, diverged)


GOOD = {"A1": .1, "A2": .2, "A3": .4, "A4": .3, "A5": .5, "A6": .6}


def test_shared_stream_golden():
    """§2.2：与 tools/judge_stage1.scene_draws 逐位相同（12-16 在 164b541 上核过，金值来自那次）。"""
    w = R.scene_draws({DWS: 200, ADS: 200, PES: 200})
    assert w[ADS][0].tolist() == [1.]*200
    assert w[ADS][1, :8].tolist() == [4., 1., 0., 1., 1., 1., 2., 1.]
    assert w[DWS][2000, -5:].tolist() == [0., 1., 1., 1., 0.]
    assert all(np.allclose(v[1:].sum(1), 200) for v in w.values())
    w2 = R.scene_draws({DWS: 200, ADS: 0, PES: 200})        # n = 0 的场景不占子流
    assert ADS not in w2 and not np.array_equal(w2[DWS], w[DWS])


def test_cell_estar_weighted_and_capped():
    w = np.array([[1., 1., 1.], [2., 0., 1.]])
    err = np.array([4., 6., 8.]); cnt = np.array([2., 2., 2.])
    ref = dict(floor=np.array([2., 2., 2.]), static=np.array([6., 6., 6.]))
    e = R.cell_estar(w, err, cnt, ref)
    assert np.allclose(e, [(18/6-1)/(3-1), (16/6-1)/(3-1)])            # ē 是加权窗口平均
    big = R.cell_estar(w, err*10, cnt, ref)
    assert np.all(big == 2.)


def test_win_lose_tie_and_values():
    t = make(lambda s, a, sd, k: GOOD[a])
    r = R.compare(t, "A1", "A3")
    for d in ("accuracy", "causal", "spatial", "temporal"):
        assert math.isclose(r[d]["merged"], .3, abs_tol=1e-12) and r[d]["verdict"] == "win" and r[d]["formal"]
        assert r[d]["same_direction_scenes"] == "3/3" and r[d]["dw_same_direction"]
    assert "mechanism" not in r                                         # 没有准入格子 → 不进族
    r2 = R.compare(t, "A3", "A1")
    assert all(v["verdict"] == "lose" for v in r2.values())
    t3 = make(lambda s, a, sd, k: GOOD[a]+(.5 if (a == "A1" and sd == 1705) else 0))
    assert R.compare(t3, "A1", "A3")["accuracy"]["verdict"] == "tie"   # 一个种子反向 → 分不出
    t4 = make(lambda s, a, sd, k: .2)
    assert R.compare(t4, "A1", "A3")["accuracy"]["verdict"] == "tie"   # Δ 恰为 0 不算同号


def test_holm_family_and_noise():
    """有噪声时 p 来自抽样；族 = 有格子的维度。"""
    t = make(lambda s, a, sd, k: GOOD[a]+(.295 if a == "A1" and k[0] == "spatial" else 0), noise=3.)
    r = R.compare(t, "A1", "A3")
    assert r["accuracy"]["verdict"] == "win" and r["spatial"]["verdict"] != "win"
    assert 0 < r["spatial"]["p_ahead"] < 1


def test_dimension_score_grouping():
    """同 T 下各读数等权，再各 T 等权：spatial 两个读数只有 T=1 → 平均；accuracy 两个 T → 平均。"""
    def e(s, a, sd, k):
        if a != "A1":
            return 1.
        return {("spatial", "coarse_main"): .2, ("spatial", "native12_main"): .6}.get(k[:2], .5 if k[2] == 1 else .1)
    r = R.compare(make(e), "A1", "A3")
    assert math.isclose(r["spatial"]["merged"], 1-.4, abs_tol=1e-12)
    assert math.isclose(r["accuracy"]["merged"], 1-.3, abs_tol=1e-12)


def test_two_seeds_are_exploratory():
    r = R.compare(make(lambda s, a, sd, k: GOOD[a], seeds=(1703, 1704)), "A1", "A3")
    assert r["accuracy"]["verdict"] == "win" and not r["accuracy"]["formal"]


def test_cells_are_the_admitted_set_for_every_arm():
    """§14：比较格子 = 各臂共同的中档准入集合（与模型无关）；两臂比较和 2×2 用同一组。应交没交的 → 那项比较不能判（Codex PEXAM6 #2）。"""
    cell = ("temporal", "stepwise", 2, "y")
    t = make(lambda s, a, sd, k: GOOD[a]+(1. if a == "A1" and k[0] == "temporal" else 0),
             missing={(s, "A4", cell) for s in (DWS, ADS, PES)})
    assert R.compare(t, "A1", "A3")["temporal"]["verdict"] == "lose"   # A1、A3 都交齐
    assert "reason" in R.two_by_two(t) and "reason" in R.compare(t, "A1", "A4")
    t2 = make(lambda s, a, sd, k: GOOD[a], admitted={s: set(CELLS)-{cell} for s in (DWS, ADS, PES)},
              missing={(s, "A4", cell) for s in (DWS, ADS, PES)})
    tb = R.two_by_two(t2)                                               # 这个格子没准入 → 谁也不用交，temporal 不进族
    assert "temporal" not in tb["credit"] and "accuracy" in tb["credit"]


def test_credit_A_passes_and_writing():
    tb = R.two_by_two(make(lambda s, a, sd, k: GOOD[a]))
    c = tb["credit"]["accuracy"]
    assert c["passed"] and c["usable"] and c["sign_rule"] and c["formal"]
    est = tb["estimates"]["accuracy"]
    assert math.isclose(est["sigma_L"]["merged"], .2) and math.isclose(est["sigma_0"]["merged"], .2)
    assert math.isclose(est["structure"]["merged"], .2) and math.isclose(est["loss"]["merged"], .1)
    assert "结构有独立优势，一致性损失也有贡献" in tb["writing"]["accuracy"]["text"]


def test_credit_A_needs_both():
    """σ_0 ≤ 0（A2 不胜 A3）→ 不过；σ_L 过、σ_0 不过 → 写交互。"""
    g = dict(GOOD, A2=.45)
    tb = R.two_by_two(make(lambda s, a, sd, k: g[a]))
    assert not tb["credit"]["accuracy"]["passed"]
    assert "交互" in tb["writing"]["accuracy"]["text"]
    g2 = dict(GOOD, A4=.05)                                              # A4 胜 A1 → σ_L < 0，σ_0 > 0
    tb2 = R.two_by_two(make(lambda s, a, sd, k: g2[a]))
    assert not tb2["credit"]["accuracy"]["passed"] and "被损失替代" in tb2["writing"]["accuracy"]["text"]


def test_a4_dragged_down():
    """A4 对 A3 落后（λ_TF 显著为负）或 A4 发散 → 该项 A 不算数，只写 σ_0。"""
    g = dict(GOOD, A4=.7)                                                # A4 比 A3 差
    tb = R.two_by_two(make(lambda s, a, sd, k: g[a]))
    c = tb["credit"]["accuracy"]
    assert c["passed"] and tb["dragged"]["accuracy"]["dragged"] and not c["usable"]
    assert tb["writing"]["accuracy"]["text"].startswith("A4 在这一项被一致性正则拖差")
    tb2 = R.two_by_two(make(lambda s, a, sd, k: GOOD[a], diverged={"A4"}))
    assert tb2["dragged"]["accuracy"]["A4_diverged"] and not tb2["credit"]["accuracy"]["usable"]


def test_a5_gate_dw_only():
    t = make(lambda s, a, sd, k: GOOD[a])
    out = R.judge({"ID": t})["ID"]
    assert out["A1-A5"]["spatial"]["scenes"] == [DWS] and set(out["A1-A5"]) == {"spatial", "temporal"}
    assert out["A5_gate"]["spatial"]["gate_passed"]
    g = dict(GOOD, A5=.05)                                               # A5 在 DW 上领先 → 闸门不过
    out2 = R.judge({"ID": make(lambda s, a, sd, k: g[a])})["ID"]
    assert not out2["A5_gate"]["spatial"]["gate_passed"] and "追平" in out2["A5_gate"]["spatial"]["text"]


def test_paper_level():
    out = R.judge({"ID": make(lambda s, a, sd, k: GOOD[a])})["ID"]["paper_level"]
    assert out["A1-A3"]["better_dynamics"] and out["A1-A3"]["formal"] and out["not_only_consistency_loss"]["holds"]
    # 因果响应不胜 → 不写“更好的动力学”
    g = lambda s, a, sd, k: (GOOD[a] if k[0] != "causal" else .3)       # noqa: E731
    out2 = R.judge({"ID": make(g)})["ID"]["paper_level"]
    assert not out2["A1-A3"]["better_dynamics"] and not out2["not_only_consistency_loss"]["holds"]
    # 被拖垮 → 第二句不成立，第一句照成立
    g3 = dict(GOOD, A4=.7)
    out3 = R.judge({"ID": make(lambda s, a, sd, k: g3[a])})["ID"]["paper_level"]
    assert out3["A1-A3"]["better_dynamics"] and not out3["not_only_consistency_loss"]["holds"]


def test_missing_and_invalid():
    t = make(lambda s, a, sd, k: GOOD[a], seeds=(1703, 1704, 1705))
    t.answers = {k: v for k, v in t.answers.items() if not (k[1] == "A6" and k[2] == 1705)}
    assert "reason" in R.compare(t, "A1", "A6")
    bad = make(lambda s, a, sd, k: GOOD[a])
    bad.refs[DWS]["cells"][CELLS[0]]["static"] = np.full(N, 2.)          # 参照无量程 → e* 无效 → 报错，不判
    with pytest.raises(ValueError):
        R.compare(bad, "A1", "A3")


def test_grouping_unbalanced_readouts():
    """读数 × T 不齐时：先同 T 读数等权，再 T 等权（coarse 有 T=1、2，native12 只有 T=1）。"""
    cells = CELLS+[("spatial", "coarse_main", 2, "y")]
    e = lambda s, a, sd, k: (1. if a != "A1" else {(1, "coarse_main"): .2, (1, "native12_main"): .6, (2, "coarse_main"): .9}.get((k[2], k[1]), .5))  # noqa: E731
    r = R.compare(make(e, cells=cells), "A1", "A3")
    assert math.isclose(r["spatial"]["merged"], 1-(.4+.9)/2, abs_tol=1e-12)


def test_zero_seed_delta_is_not_a_win():
    r = R.compare(make(lambda s, a, sd, k: .4 if (a == "A3" or (a == "A1" and sd == 1705)) else .1), "A1", "A3")
    assert r["accuracy"]["per_seed"][2] == 0 and r["accuracy"]["p_ahead"] == 0 and r["accuracy"]["verdict"] == "tie"


def test_holm_steps():
    assert R.holm({"a": .03, "b": .04}) == {"a": False, "b": False}
    assert R.holm({"a": .02, "b": .03}) == {"a": True, "b": True}


def test_credit_A_takes_the_larger_p():
    """σ_0 同号但很弱（p 大）→ 交并检验 p 取较大者，不过。"""
    g = dict(GOOD, A2=.395)
    tb = R.two_by_two(make(lambda s, a, sd, k: g[a], noise=3.))
    c = tb["credit"]["accuracy"]
    assert c["sign_rule"] and c["p"] > .05 and not c["passed"]


def test_a5_gate_tie_does_not_pass():
    g = dict(GOOD, A5=GOOD["A1"])
    out = R.judge({"ID": make(lambda s, a, sd, k: g[a])})["ID"]
    assert out["A1-A5"]["spatial"]["verdict"] == "tie" and not out["A5_gate"]["spatial"]["gate_passed"]

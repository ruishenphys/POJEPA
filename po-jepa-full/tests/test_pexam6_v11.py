"""PEXAM6：预登记 v1.1 §8（过绝对线的写法规则、动作通路塌缩、结构 × 时长、最小版的 A6）。"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from po_jepa import physics_exam_relative as R
from test_pexam6_relative import ADS, CELLS, DWS, GOOD, N, PES, make

ALL5 = (1703, 1704, 1705, 1706, 1707)
TS = (1, 2, 4, 8)
CELLS_T = CELLS+[("causal", "fine_cf", T, "y") for T in TS[1:]]
ROOT = Path(__file__).resolve().parents[1]


def rc(t, over=None, default=.5):
    out = {k: default for k in t.answers}
    out.update(over or {})
    return out


ITEM = {"pass": dict(p=0., n_cells=1, all_cells_pass=True), "fail": dict(p=1., n_cells=1, all_cells_pass=False),
        "not_judgeable": dict(p=None, n_cells=0, all_cells_pass=None)}


def ab(t, f=lambda arm, s, dim: "pass"):
    """每条运行每一项的原料（含替补，五个维度、三档）。f(arm, s, dim) 或 f(arm, s, dim, seed) → 中档结论，或 dict(light, medium, heavy)。"""
    import inspect
    per_seed = len(inspect.signature(f).parameters) == 4
    out = {}
    for arm in ("A1", "A2", "A3", "A4", "A5", "A6"):
        for s in t.scenes:
            for sd in ALL5:
                for dim in R.DIMENSIONS:
                    v = f(arm, s, dim, sd) if per_seed else f(arm, s, dim)
                    v = v if isinstance(v, dict) else dict(light="fail", medium=v, heavy="pass")
                    out.setdefault(arm, {}).setdefault(s, {}).setdefault(sd, {})[dim] = {
                        k: dict(ITEM[x], verdict=x if sd in R.FORMAL_SEEDS else None) for k, x in v.items()}
    return out


def adm_of(data):
    """与模型无关的准入表（各档各维度的格子名），从 A1 / 1703 的 n_cells 取。"""
    return {s: {k: {dim: ["c"]*runs[1703][dim][k]["n_cells"] for dim in R.DIMENSIONS} for k in R.TIER_NAMES} for s, runs in data["A1"].items()}


def A_(t, data, **kw):
    if "admission" not in kw:
        kw["admission"] = adm_of(data)
    return R.Absolute(data, lambda arm: [DWS] if arm == "A5" else t.scenes, **kw)


def add_trend(t, e, strata=("all",), bins=8, per=2., ref=None):
    """e(scene, arm, seed, T, 箱) → 这个箱的归一化误差；每条轨迹每箱 per 个窗口，floor 每窗口 1，static 每窗口 11。
    ref(scene, T) → dict(cnt=[n, 箱], static_per=[箱]) 可改某些箱。"""
    for s in t.scenes:
        t.refs[s]["trend"] = {}
        for st in strata:
            for T in TS:
                r = (ref(s, T) if ref else None) or {}
                cnt = r.get("cnt", np.full((N, bins), per)); sp = r.get("static_per", np.full(bins, 11.))
                t.refs[s]["trend"][(st, T, "y")] = dict(floor=cnt*1., static=cnt*sp, cnt=cnt)
        for (sc, arm, sd), a in t.answers.items():
            if sc != s:
                continue
            a["trend"] = {}
            for st in strata:
                for T in TS:
                    rr = t.refs[s]["trend"][(st, T, "y")]
                    sp = rr["static"].sum(0)/np.maximum(rr["cnt"].sum(0), 1)
                    ee = np.array([e(s, arm, sd, T, b) for b in range(bins)])
                    a["trend"][(st, T, "y")] = (rr["cnt"]*(1+(sp-1)*ee), rr["cnt"])
    return t


# —— §8.2 ——

def test_collapse_threshold_and_annotation():
    t = make(lambda s, a, sd, k: GOOD[a])
    st = R.run_status(t, rc(t, {(DWS, "A3", 1703): .00999, (DWS, "A3", 1704): .01, (PES, "A4", 1705): float("nan")}))
    assert st[(DWS, "A3", 1703)] is True and st[(DWS, "A3", 1704)] is False and st[(PES, "A4", 1705)] is None
    an = R.annotation(st, ("A1", "A3"), t.scenes)
    assert an["marks"] == {"A3": {DWS: "1/3"}} and "A3 在双井的 1/3 条运行动作通路塌缩" in an["text"]
    assert R.gate(st, {"A3": [DWS]})["state"] == "both" and R.gate(st, {"A3": [PES]})["state"] == "clean"
    assert R.gate(st, {"A4": [PES]})["state"] == "blocked"                 # 缺 r_col → 不写
    assert R.gate(R.run_status(t, None), {"A3": [DWS]})["state"] == "blocked"
    rep = R.collapse_report(rc(t, {(DWS, "A3", 1703): 0., (DWS, "A1", 1703): 0., (DWS, "A1", 1704): 0.}))
    assert "TF（A3、A4、A5）的动作通路在 21 条原始运行里塌缩 1 条，LF（A1、A2）在 18 条里塌缩 2 条" in rep["observation"]
    t5 = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5)                      # 观察句只数原始种子位，替补另起一句
    rep5 = R.collapse_report(rc(t5, {(DWS, "A3", 1703): 0., (DWS, "A3", 1706): 0., (DWS, "A1", 1707): 0.}))
    assert "在 21 条原始运行里塌缩 1 条，LF（A1、A2）在 18 条里塌缩 0 条" in rep5["observation"] and rep5["replacements"] == "替补运行 20 条，其中塌缩 1 条。"
    assert len(rep5["runs"]) == len(t5.answers)


def test_conditional_view_selection_and_pairing():
    """1703 塌缩 → 取 1704、1705、1706，按编号排成第 1、2、3 位，和我方臂的 1703、1704、1705 按位配对。"""
    e = lambda s, a, sd, k: GOOD[a]+(sd-1703)*.01*(a == "A3")              # noqa: E731
    t = make(e, seeds=ALL5)
    r = rc(t, {(DWS, "A3", 1703): 0.})
    v, info, dropped = R.conditional_view(t, r)
    assert not dropped and info == {("A3", DWS): dict(selected=[1704, 1705, 1706], complete=True, reason=None)}
    assert v.answers[(DWS, "A3", 1703)] is t.answers[(DWS, "A3", 1704)] and v.answers[(DWS, "A3", 1705)] is t.answers[(DWS, "A3", 1706)]
    assert v.answers[(PES, "A3", 1703)] is t.answers[(PES, "A3", 1703)]    # 没有塌缩的（臂，场景）就是原始三条
    assert v.seeds("A1") == [1703, 1704, 1705] and v.seeds("A3") == [1703, 1704, 1705]
    assert v.weights is t.weights                                          # 同一组抽样
    d = R.compare(v, "A1", "A3", only="double_well")["accuracy"]
    assert np.allclose(d["per_seed"], [.31, .32, .33])
    # 我方臂塌缩不替补
    v2, info2, _ = R.conditional_view(t, rc(t, {(DWS, "A1", 1703): 0.}))
    assert info2 == {} and v2.answers[(DWS, "A1", 1703)] is t.answers[(DWS, "A1", 1703)]
    # 替补也塌缩 → 再往后取
    _, info3, _ = R.conditional_view(t, rc(t, {(DWS, "A3", 1703): 0., (DWS, "A3", 1706): 0.}))
    assert info3[("A3", DWS)]["selected"] == [1704, 1705, 1707]


def test_conditional_view_incomplete():
    t = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5)
    # 三条全塌缩：两条替补也不够 → 凑不满，整臂不进条件版
    v, info, dropped = R.conditional_view(t, rc(t, {(DWS, "A4", sd): 0. for sd in (1703, 1704, 1705)}))
    assert dropped == {"A4"} and not info[("A4", DWS)]["complete"] and not any(k[1] == "A4" for k in v.answers)
    assert "reason" in R.two_by_two(v) and "reason" not in R.compare(v, "A1", "A3")
    # 未塌缩的替补没有答卷：不许跳过去取下一条
    t2 = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5)
    r2 = rc(t2, {(DWS, "A3", 1703): 0.})
    del t2.answers[(DWS, "A3", 1706)]
    assert "1706 未塌缩但缺答卷" in R.conditional_view(t2, r2)[1][("A3", DWS)]["reason"]
    # 替补没跑（没有 r_col 也没有答卷）
    t3 = make(lambda s, a, sd, k: GOOD[a])
    assert "种子 1706 缺 r_col" in R.conditional_view(t3, rc(t3, {(DWS, "A3", 1703): 0.}))[1][("A3", DWS)]["reason"]
    # Codex PEXAM6 #4：1706 没跑（没有答卷也没有 r_col）时不许跳到 1707
    t4 = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5)
    r4 = rc(t4, {(DWS, "A3", 1703): 0.})
    del t4.answers[(DWS, "A3", 1706)], r4[(DWS, "A3", 1706)]
    v4, i4, d4 = R.conditional_view(t4, r4)
    assert not i4[("A3", DWS)]["complete"] and d4 == {"A3"} and "1706" in i4[("A3", DWS)]["reason"]
    # Codex PEXAM6 #3：替补答卷没有覆盖本表的测试轨迹 → 进不了条件版；原始版的轨迹和抽样不受替补影响
    t5 = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5)
    a5 = t5.answers[(DWS, "A3", 1706)]
    short = dict(ids=a5["ids"][1:], cells={k: (e[1:], c[1:]) for k, (e, c) in a5["cells"].items()})
    t5b = R.Table("ID", {**t5.answers, (DWS, "A3", 1706): short}, t5.refs, t5.admitted)
    assert len(t5b.ids[DWS]) == N and not t5b.problems and np.array_equal(t5b.weights[DWS], t5.weights[DWS])
    assert "没有覆盖" in R.conditional_view(t5b, rc(t5b, {(DWS, "A3", 1703): 0.}))[1][("A3", DWS)]["reason"]
    # 替补运行的发散记录不进原始版；条件版只带实际选中的运行的
    t6 = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5, diverged={("A4", DWS, 1706)})
    assert not R.two_by_two(t6.original())["dragged"]["accuracy"]["A4_diverged"]
    assert not R.two_by_two(R.conditional_view(t6, rc(t6, {(DWS, "A3", 1703): 0.}))[0])["dragged"]["accuracy"]["A4_diverged"]


def test_original_analysis_ignores_replacements():
    """原始三个种子的分析照 v1.0：答卷里有替补种子时结果不变。"""
    e = lambda s, a, sd, k: GOOD[a]+(.9 if sd > 1705 else 0)*(a == "A1")   # noqa: E731
    a = R.judge({"ID": make(e, seeds=ALL5)})["ID"]
    b = R.judge({"ID": make(e)})["ID"]
    assert a["A1-A3"] == b["A1-A3"] and a["two_by_two"] == b["two_by_two"] and a["A1-A3"]["accuracy"]["formal"]


def test_sensitivity_drops_seed_position():
    e = lambda s, a, sd, k: GOOD[a]+(.5 if sd == 1704 and a == "A3" else 0)   # noqa: E731
    t = make(e)
    st = R.run_status(t, rc(t, {(PES, "A3", 1704): 0.}))
    s1 = R.sensitivity(t, st, "A1", "A3")
    assert s1["dropped_seeds"] == [1704] and s1["seeds_left"] == [1703, 1705] and s1["note"] == "两个种子，探索性"
    r = s1["result"]["accuracy"]
    assert math.isclose(r["merged"], .3, abs_tol=1e-12) and r["verdict"] == "win" and not r["formal"]
    assert R.sensitivity(t, st, "A1", "A6") is None                        # 没有塌缩运行的比较不出
    assert R.sensitivity(t, st, "A1", "A5", only="double_well") is None    # A3 不在这个比较里
    st2 = R.run_status(t, rc(t, {(PES, "A3", 1704): 0., (DWS, "A1", 1703): 0.}))
    s2 = R.sensitivity(t, st2, "A1", "A3")
    assert s2["seeds_left"] == [1705] and "result" not in s2 and "不足两个" in s2["note"] and len(s2["values"]["accuracy"]["per_seed"]) == 1
    s3 = R.sensitivity(t, st, "A1", "A3", cell_arms=("A1", "A2", "A3", "A4"), fn=R.two_by_two)
    assert "credit" in s3["result"]


# —— §8.0、§8.1 ——

def test_beats_static():
    t = make(lambda s, a, sd, k: {"A1": .9, "A2": 1.}.get(a, 1.1) + (.2 if (a, sd) == ("A6", 1705) else 0))
    assert R.beats_static(t, "A1", DWS, "accuracy")["holds"] and R.beats_static(t, "A1", DWS, "accuracy")["p"] == 0
    assert not R.beats_static(t, "A2", DWS, "accuracy")["holds"]           # 恰为 1 不算小于 1
    assert not R.beats_static(t, "A3", DWS, "accuracy")["holds"]
    assert not R.beats_static(t, "A1", DWS, "mechanism")["holds"]          # 没有准入格子
    t2 = make(lambda s, a, sd, k: .9 + (.2 if sd == 1705 else 0))          # 一个种子 ≥ 1
    assert not R.beats_static(t2, "A1", DWS, "accuracy")["holds"]
    t5 = make(lambda s, a, sd, k: 1. if sd == 1705 else .5)                # 一个种子恰为 1（合并后的抽样都 < 1）→ 不成立
    b5 = R.beats_static(t5, "A1", DWS, "accuracy")
    assert b5["per_seed"][2] == 1. and b5["p"] == 0 and not b5["holds"]
    t3 = make(lambda s, a, sd, k: .9, seeds=(1703, 1704))
    assert not R.beats_static(t3, "A1", DWS, "accuracy")["holds"]
    t4 = make(lambda s, a, sd, k: .99, noise=8.)                           # 三个种子都 < 1，但抽样里常 ≥ 1 → p 不过
    b = R.beats_static(t4, "A1", DWS, "accuracy")
    assert all(x < 1 for x in b["per_seed"]) and b["p"] >= .05 and not b["holds"]


def _sent(t, absolute, r=None, name="ID", **kw):
    return R.judge({name: t}, rc(t) if r is None else r, {name: absolute},
                   admission={name: adm_of(absolute)} if absolute else None, **kw)[name]


def test_case_a_and_scope():
    t = make(lambda s, a, sd, k: GOOD[a])
    out = _sent(t, ab(t))
    b = out["sentences"]["better_dynamics"]["A3"]
    assert b["case"] == "a" and b["named"] == t.scenes and b["sentence"].startswith("LF（A1）学到了比参数匹配的 Transformer")
    assert "A1 物理准确性过中档 3/3" in b["sentence"] and "A3 因果响应过中档 3/3" in b["sentence"]   # 同报
    assert out["sentences"]["not_only_consistency_loss"]["sentence"] == "这份优势不能只用一致性损失解释。"
    # 最小版：A6 只用双井，句子带“在双井上”
    tm = make(lambda s, a, sd, k: GOOD[a], scenes=(DWS, PES))
    om = _sent(tm, ab(tm), a6_dw_only=True)
    assert om["A1-A6"]["accuracy"]["scenes"] == [DWS] and om["summary"]["A6"]["scenes"] == [DWS]
    b6 = om["sentences"]["better_dynamics"]["A6"]
    assert b6["case"] == "a" and b6["sentence"].startswith("在双井上，LF（A1）学到了比JEPA-WM 配方的参数匹配版")
    assert om["sentences"]["better_dynamics"]["A3"]["sentence"].startswith("LF（A1）")
    # 完整版：A6 用全部场景
    assert out["A1-A6"]["accuracy"]["scenes"] == sorted([DWS, ADS, PES])


def test_case_b_names_scenes():
    t = make(lambda s, a, sd, k: GOOD[a])
    f = lambda arm, s, dim: "fail" if (arm, s, dim) == ("A1", ADS, "causal") else "pass"   # noqa: E731
    b = _sent(t, ab(t, f))["sentences"]["better_dynamics"]["A3"]
    assert b["case"] == "b" and b["named"] == sorted([DWS, PES])
    assert b["sentence"].startswith("在双井、单摆上，") and "在advection_diffusion上A1 的因果响应没有过线（只过重档）" in b["sentence"]
    # 物理准确性没有显著好于“不动”也不达标
    e = lambda s, a, sd, k: (GOOD[a] if not (s == PES and k[0] == "accuracy") else {"A1": 1.2}.get(a, 1.6))   # noqa: E731
    t2 = make(e)
    b2 = _sent(t2, ab(t2))["sentences"]["better_dynamics"]["A3"]
    assert b2["case"] == "b" and PES not in b2["named"] and "在单摆上A1 的物理准确性没有显著好于“不动”" in b2["sentence"]


def test_case_b_scene_test_and_fallback_to_c():
    """合并胜出，但单摆上一个种子反向 → 单摆过不了逐场景检验，不能点名；能点名的一个都没有 → 按情形 c 写。"""
    e = lambda s, a, sd, k: GOOD[a]+(.4 if (s, a, sd, k[0]) == (PES, "A1", 1705, "causal") else 0)   # noqa: E731
    t = make(e)
    f = lambda arm, s, dim: "fail" if (arm, s, dim) == ("A1", ADS, "causal") else "pass"   # noqa: E731
    out = _sent(t, ab(t, f))
    assert out["A1-A3"]["causal"]["verdict"] == "win"
    su = out["summary"]["A3"]
    assert su["case"] == "b" and su["named"] == [DWS] and not su["scene_tests"][PES]["causal"]["win"] and su["scene_tests"][PES]["accuracy"]["win"]
    assert "在单摆上A1 达标，但逐场景检验没有通过（因果响应）" in out["sentences"]["better_dynamics"]["A3"]["sentence"]
    g = lambda arm, s, dim: "pass" if (arm, s) == ("A1", PES) or arm != "A1" else "fail"   # noqa: E731
    out2 = _sent(t, ab(t, g))
    b2 = out2["sentences"]["better_dynamics"]["A3"]
    assert out2["summary"]["A3"]["case"] == "b" and out2["summary"]["A3"]["named"] == [] and b2["case"] == "b"
    # 补注二第 8 条：没有能点名的场景 → 不写概括句（也不借用情形 c 的“都没有达标”），逐场景照实写原因
    assert b2["sentence"] is None and "A1 的因果响应没有过线（只过重档）" in b2["per_scene_text"] and "在单摆上A1 达标，但逐场景检验没有通过（因果响应）" in b2["per_scene_text"]
    assert not out2["sentences"]["not_only_consistency_loss"]["sentence"]


def test_scene_tests_family():
    """族 = 2 × |S_C|：没有格子的（维度，场景）占着位置。"""
    t = make(lambda s, a, sd, k: GOOD[a], noise=3.)
    ds, _ = R.delta(t, "A1", "A3")
    st = R.scene_tests(ds, t.scenes)
    assert len(st) == 3 and all(set(v) == set(R.CORE) for v in st.values())
    del ds["causal"]["rows_by_scene"][PES]
    st2 = R.scene_tests(ds, t.scenes)
    assert st2[PES]["causal"]["p"] == 1. and not st2[PES]["causal"]["win"]


def test_case_c_and_d():
    t = make(lambda s, a, sd, k: GOOD[a])
    f = lambda arm, s, dim: dict(light="fail", medium="fail", heavy="fail" if s == DWS else "pass") if arm == "A1" else "pass"   # noqa: E731
    b = _sent(t, ab(t, f))["sentences"]["better_dynamics"]["A3"]
    assert b["case"] == "c" and b["sentence"].startswith("A1 的误差比 A3 小，但 A1 在这些场景都没有达标")
    assert "在双井上A1 的因果响应没有过线（一档都没过）" in b["sentence"] and "只过重档" in b["sentence"]
    assert _sent(t, None)["sentences"]["better_dynamics"]["A3"]["case"] == "c"        # 没有绝对表 → 写不成概括句
    t2 = make(lambda s, a, sd, k: GOOD[a] if k[0] != "causal" else .3)                 # 因果响应不胜 → d
    b2 = _sent(t2, ab(t2))["sentences"]["better_dynamics"]["A3"]
    assert b2["case"] == "d" and b2["sentence"] is None
    t3 = make(lambda s, a, sd, k: GOOD[a], seeds=(1703, 1704))                         # 两个种子 → 不写
    assert _sent(t3, ab(t3))["sentences"]["better_dynamics"]["A3"]["case"] == "d"


def test_no_action_evidence_note():
    e = lambda s, a, sd, k: (GOOD[a] if not (s == PES and k[0] == "causal") else {"A1": 1.05}.get(a, 1.4))   # noqa: E731
    t = make(e)
    f = lambda arm, s, dim: "fail" if (s, dim) == (PES, "causal") else "pass"   # noqa: E731
    out = _sent(t, ab(t, f))
    assert out["summary"]["A3"]["per_scene"][PES]["no_action_evidence"] and not out["summary"]["A3"]["per_scene"][DWS]["no_action_evidence"]
    assert any("在单摆，没有证据表明两种模型用上了动作输入" in n for n in out["sentences"]["better_dynamics"]["A3"]["notes"])


def test_credit_sentence_needs_A2():
    t = make(lambda s, a, sd, k: GOOD[a])
    f = lambda arm, s, dim: "fail" if (arm, s) == ("A2", PES) else "pass"   # noqa: E731
    out = _sent(t, ab(t, f))
    c = out["sentences"]["not_only_consistency_loss"]
    assert out["paper_level"]["not_only_consistency_loss"]["holds"] and c["sentence"] is None
    assert c["add"] == "不加一致性损失的 A2 没有达标，达标的是带损失的 A1"
    # 场景限定跟着对 A3 的概括句走
    g = lambda arm, s, dim: "fail" if (arm, s) == ("A1", ADS) else "pass"   # noqa: E731
    c2 = _sent(t, ab(t, g))["sentences"]["not_only_consistency_loss"]
    assert c2["sentence"].startswith("在双井、单摆上，这份优势不能只用一致性损失解释")


def test_absolute_per_run_and_conditional_co_report():
    """补注二第 12 条：三条合成按版本取。A3 的 1703 塌缩且没过中档，替补 1706 过了 → 原始三条“没过”，未塌缩三条“过”，各报一份。"""
    t = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5)
    f = lambda arm, s, dim, sd: "fail" if (arm, s, dim, sd) == ("A3", DWS, "causal", 1703) else "pass"   # noqa: E731
    A = A_(t, ab(t, f))
    assert R.tier(A, "A3", DWS, "causal") == "fail" and R.tier(A.select({("A3", DWS): [1704, 1705, 1706]}), "A3", DWS, "causal") == "pass"
    assert R.tier(A, "A3", PES, "causal") == "pass" and R.tier(A, "A7", DWS, "causal") is None and R.tier(None, "A3", DWS, "causal") is None
    g = lambda arm, s, dim, sd: "not_judgeable" if dim == "mechanism" else "pass"   # noqa: E731
    assert R.tier(A_(t, ab(t, g)), "A1", DWS, "mechanism") == "not_judgeable" and R.tier(A_(t, ab(t, g)), "A1", DWS, "causal") == "pass"
    assert R.tier_label(A_(t, ab(t, g)), "A1", DWS, "mechanism") == "不能判"
    out = _sent(t, ab(t, f), rc(t, {(DWS, "A3", 1703): 0.}))
    b = out["sentences"]["better_dynamics"]["A3"]
    assert "A3 因果响应过中档 2/3（双井只过重档）" in b["sentence"] and "A3（未塌缩三条） 因果响应过中档 3/3" in b["sentence"]
    assert b["co_report_conditional"]["causal"]["passed_medium"] == "3/3"
    data = ab(t)
    del data["A1"][DWS][1705]                                               # 一个场景缺条目 → 这个种子位的整张表“缺” → 各场景都没有结论
    assert R.tier(A_(t, data), "A1", DWS, "causal") is None and R.tier(A_(t, data), "A1", PES, "causal") is None
    assert _sent(t, data)["sentences"]["better_dynamics"]["A3"]["named"] == []
    d2 = ab(t)
    del d2["A1"][PES][1703]["mechanism"]                                    # 五个维度都要有
    assert R.tier(A_(t, d2, admission=adm_of(ab(t))), "A1", DWS, "causal") is None
    assert R.tier(R.Absolute(ab(t), lambda arm: t.scenes), "A1", DWS, "causal") is None        # 没有准入表 → 族锁不住 → 表“缺”


def nv(data):
    for arm in data.values():
        for runs in arm.values():
            for run in runs.values():
                for dim in run.values():
                    for it in dim.values():
                        it["verdict"] = None
    return data


def test_absolute_holm_family_per_seed_position():
    """补注三第 17–19 条：族 =（臂，种子位）这张表在这一档有准入格子的全部（维度，场景）项，五个维度都算；Holm 在判分工具里做。"""
    t = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5)
    Q = dict(require_verdict=False)
    data = nv(ab(t))
    for s in t.scenes:
        for dim in R.DIMENSIONS:
            data["A1"][s][1703][dim]["medium"]["p"] = .02                   # 15 项都是 0.02 > 0.05/15 → 一项都不过
    assert R.tier(A_(t, data, **Q), "A1", DWS, "causal") == "fail"
    d2 = nv(ab(t))
    d2["A1"][DWS][1703]["causal"]["medium"]["p"] = .003                     # 其余 14 项 p = 0：0.003 ≤ 0.05/1 → 过
    assert R.tier(A_(t, d2, **Q), "A1", DWS, "causal") == "pass"
    d2["A1"][DWS][1703]["causal"]["medium"]["all_cells_pass"] = False       # 过 Holm 但有格子上界 > 0 → 不过
    assert R.tier(A_(t, d2, **Q), "A1", DWS, "causal") == "fail"
    # 没有准入格子的项（与模型无关）不进族
    d3 = nv(ab(t, lambda arm, s, dim: "pass" if dim in R.CORE else "not_judgeable"))
    for dim in R.CORE:
        d3["A5"][DWS][1703][dim]["medium"]["p"] = .02                      # A5 只双井：族 = 2 项，0.02 ≤ 0.025 → 过
        d3["A1"][DWS][1703][dim]["medium"]["p"] = .02
    assert R.tier(A_(t, d3, **Q), "A5", DWS, "causal") == "pass" and R.tier(A_(t, d3, **Q), "A5", DWS, "spatial") == "not_judgeable"
    assert R.tier(A_(t, d3, **Q), "A1", DWS, "causal") == "pass"            # A1：6 项里 4 项 p = 0，剩两项 0.02 ≤ 0.05/2
    # Codex PEXAM6 #5：族由准入表锁定。运行把有准入格子的项报成 n_cells = 0 来缩族 → 报错
    d3b = nv(ab(t))
    for dim in ("accuracy", "temporal", "spatial", "mechanism"):
        for s in t.scenes:
            d3b["A2"][s][1703][dim]["medium"] = dict(ITEM["not_judgeable"])
    with pytest.raises(ValueError):
        A_(t, d3b, admission=adm_of(ab(t)), **Q)
    # 条件版按位组表：第 1 位 = 双井的 1704 + 其余场景的 1703
    d4 = nv(ab(t))
    d4["A3"][DWS][1704]["causal"]["medium"].update(p=.004)
    for dim in R.DIMENSIONS:
        d4["A3"][PES][1703][dim]["medium"].update(p=.004)                   # 第 1 位的表里 6 项 0.004：0.004 ≤ 0.05/6 → 都过
        d4["A3"][PES][1704][dim]["medium"].update(p=.012)                   # 原始第 2 位的表：双井因果 0.004 过，单摆 5 项 0.012 > 0.01 → 不过
    A4 = A_(t, d4, **Q)
    assert R.tier(A4, "A3", PES, "causal") == "fail" and A4.table("A3", 1, "medium")[("causal", DWS)] == "pass"
    C4 = A4.select({("A3", DWS): [1704, 1705, 1706]})
    assert C4.table("A3", 0, "medium")[("causal", DWS)] == "pass" and C4.table("A3", 0, "medium")[("causal", PES)] == "pass"
    # 自查：上游给的 verdict 和这里组族的结论对不上 → 报错；原始种子没给 verdict → 自查做不了，这张表记“缺”（Codex PEXAM6 #8）
    d5 = ab(t)
    A_(t, d5)
    d5["A1"][DWS][1703]["causal"]["medium"]["verdict"] = "fail"
    with pytest.raises(ValueError):
        A_(t, d5)
    d5["A1"][DWS][1703]["causal"]["medium"]["verdict"] = None
    assert R.tier(A_(t, d5), "A1", DWS, "causal") is None and R.tier(A_(t, d5), "A2", DWS, "causal") == "pass"
    cond = A_(t, ab(t, lambda arm, s, dim, sd: "fail" if (arm, sd) == ("A3", 1706) else "pass"))    # 条件版的表不和原始种子的 verdict 对
    assert R.tier(cond.select({("A3", DWS): [1704, 1705, 1706]}), "A3", DWS, "causal") == "fail"
    # 发散（补注三第 19(a) 条）：上游不出条目，按与模型无关的准入表占位，p = 1，按不过计，标出来；没发散又缺条目 → 表“缺”
    d6 = ab(t)
    del d6["A3"][DWS][1705]
    adm = adm_of(ab(t))
    assert R.tier(A_(t, d6, admission=adm), "A3", DWS, "causal") is None and R.tier(A_(t, d6, admission=adm), "A3", PES, "causal") is None
    A6 = A_(t, d6, admission=adm, diverged={("A3", DWS, 1705)})
    assert R.tier(A6, "A3", DWS, "causal") == "fail"
    assert R.tier(A6, "A3", PES, "causal") == "pass" and R.tier_label(A6, "A3", DWS, "causal") == "一档都没过（有运行发散，按不过计）"
    assert R.tier(A_(t, d6, admission=adm, diverged={"A3"}), "A3", DWS, "causal") == "fail"
    d7 = ab(t)                                                              # Codex PEXAM6 #6：发散优先，残留的条目不算数
    A7 = A_(t, d7, diverged={("A1", DWS, 1703)})
    assert R.tier(A7, "A1", DWS, "causal") == "fail" and R.tier(A7, "A1", PES, "causal") == "pass"
    tb = R.two_by_two(make(lambda s, a, sd, k: GOOD[a], diverged={("A4", DWS, 1703)}))                # 任一条 A4 运行发散 → A4 被拖垮
    assert tb["dragged"]["accuracy"]["A4_diverged"] and not tb["credit"]["accuracy"]["usable"]


def test_attribution_sentence_gated():
    """补注三第 14、18(a) 条：写法表第一行那句也过 8.2.3，按 A3、A4 进入这一项比较的运行看。"""
    t = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5)
    first = "这一项上 LF 的优势在有、无一致性损失时都存在"
    o = _sent(t, ab(t))
    assert o["sentences"]["attribution"]["accuracy"]["sentence"].startswith(first) and o["two_by_two"]["writing"]["accuracy"]["first_row"]
    o2 = _sent(t, ab(t), rc(t, {(PES, "A4", 1704): 0.}))                    # 有塌缩、条件版也在第一行 → 写，带说明
    a2 = o2["sentences"]["attribution"]["accuracy"]
    assert a2["sentence"].startswith(first) and "A4 的 9 条原始运行里 1 条动作通路塌缩；原始版和未塌缩条件版都成立" in a2["sentence"]
    assert a2["first_row_conditional"] is True
    t3 = make(lambda s, a, sd, k: GOOD[a])                                  # 没有替补 → 条件版出不了 → 不写，判定照出
    o3 = _sent(t3, ab(t3), rc(t3, {(PES, "A4", 1704): 0.}))
    a3 = o3["sentences"]["attribution"]["accuracy"]
    assert a3["sentence"].startswith("不写（§8.2.3 的前提不满足") and "条件版出不了" in a3["sentence"] and a3["first_row_original"]
    assert o3["two_by_two"]["writing"]["accuracy"]["text"] == a3["sentence"] and o3["two_by_two"]["credit"]["accuracy"]["usable"]
    e4 = lambda s, a, sd, k: GOOD[a]-(.25 if (a, sd) == ("A4", 1706) else 0)   # 条件版里替补的 A4 比 A1 好 → σ_L 不同号 → 不在第一行  # noqa: E731
    t4 = make(e4, seeds=ALL5)
    a4 = _sent(t4, ab(t4), rc(t4, {(sc, "A4", 1704): 0. for sc in t4.scenes}))["sentences"]["attribution"]["accuracy"]
    assert a4["first_row_original"] and a4["first_row_conditional"] is False and "条件版里这一项不在第一行" in a4["sentence"]
    a5 = R.judge({"ID": t3}, None, {"ID": ab(t3)}, admission={"ID": adm_of(ab(t3))})["ID"]["sentences"]["attribution"]["accuracy"]      # 缺 r_col → 不写
    assert a5["sentence"].startswith("不写") and "缺 r_col" in a5["sentence"]
    g = dict(GOOD, A2=.45)                                                  # 不在第一行的其余三行照 v1.0 写，不受前提影响
    t6 = make(lambda s, a, sd, k: g[a])
    a6 = _sent(t6, ab(t6), rc(t6, {(PES, "A4", 1704): 0.}))["sentences"]["attribution"]["accuracy"]
    assert "交互" in a6["sentence"] and "gate" not in a6


# —— §8.2.3 ——

def test_gate_requires_both_versions():
    """A3 有一条塌缩：原始版和未塌缩条件版都成立才写，句子写明塌缩了几条。"""
    e = lambda s, a, sd, k: GOOD[a]                                        # noqa: E731
    t = make(e, seeds=ALL5)
    r = rc(t, {(DWS, "A3", 1703): 0.})
    out = _sent(t, ab(t), r)
    b = out["sentences"]["better_dynamics"]["A3"]
    assert b["case"] == "a" and "A3 的 9 条原始运行里 1 条动作通路塌缩；原始版和未塌缩条件版都成立" in b["sentence"]
    assert out["conditional"]["selection"][f"A3/{DWS}"]["selected"] == [1704, 1705, 1706]
    assert "验证集筛选的未塌缩种子条件分析" in out["conditional"]["label"]
    assert out["collapse"]["sensitivity"]["A1-A3"]["dropped_seeds"] == [1703] and "A1-A6" not in out["collapse"]["sensitivity"]
    assert "原始版和未塌缩条件版都成立" in out["sentences"]["not_only_consistency_loss"]["sentence"]
    assert out["sentences"]["better_dynamics"]["A6"]["case"] == "a" and "塌缩" not in out["sentences"]["better_dynamics"]["A6"]["sentence"]
    # 条件版里不成立（替补 1706 的 A3 很强）→ 不写
    e2 = lambda s, a, sd, k: GOOD[a]-(.39 if (a, sd) == ("A3", 1706) else 0)   # noqa: E731
    t2 = make(e2, seeds=ALL5)
    out2 = _sent(t2, ab(t2), rc(t2, {(sc, "A3", 1703): 0. for sc in (DWS, ADS, PES)}))
    assert out2["conditional"]["A1-A3"]["accuracy"]["verdict"] == "tie"
    assert out2["A1-A3"]["accuracy"]["verdict"] == "win" and out2["paper_level"]["A1-A3"]["better_dynamics"]   # 原始版照 v1.0
    b2 = out2["sentences"]["better_dynamics"]["A3"]
    assert b2["sentence"] is None and "未塌缩条件版里不成立" in b2["per_scene_text"] and out2["sentences"]["not_only_consistency_loss"]["sentence"] is None
    # 没有替补 → 凑不满 → 不写
    t3 = make(e)
    out3 = _sent(t3, ab(t3), rc(t3, {(DWS, "A3", 1703): 0.}))
    assert out3["sentences"]["better_dynamics"]["A3"]["sentence"] is None and out3["conditional"]["arms_not_in"] == ["A3"]
    # 没有 r_col → 不写
    out4 = R.judge({"ID": t3}, None, {"ID": ab(t3)}, admission={"ID": adm_of(ab(t3))})["ID"]
    assert out4["sentences"]["better_dynamics"]["A3"]["sentence"] is None and len(out4["collapse"]["missing_r_col"]) == len(t3.answers)
    # A4 塌缩不挡“更好的动力学（对 A3）”，但挡功劳归属句
    out5 = _sent(t3, ab(t3), rc(t3, {(PES, "A4", 1705): 0.}))
    assert out5["sentences"]["better_dynamics"]["A3"]["case"] == "a" and out5["sentences"]["not_only_consistency_loss"]["sentence"] is None


def test_a5_gate_with_collapse():
    t = make(lambda s, a, sd, k: GOOD[a])
    out = _sent(t, ab(t))
    assert out["sentences"]["A5_gate"]["spatial"]["gate_passed"]
    out2 = _sent(t, ab(t), rc(t, {(DWS, "A5", 1704): 0.}))
    g = out2["sentences"]["A5_gate"]["spatial"]
    assert out2["A5_gate"]["spatial"]["gate_passed"] and not g["gate_passed"] and g["text"] == "没能排除（A5 有塌缩运行）"
    g0 = R.judge({"ID": t}, None, {"ID": ab(t)}, admission={"ID": adm_of(ab(t))})["ID"]["sentences"]["A5_gate"]["spatial"]      # 缺 r_col 照实写
    assert not g0["gate_passed"] and g0["text"] == "没能排除（A5 的原始运行不齐或缺 r_col）"
    t3 = make(lambda s, a, sd, k: GOOD[a], seeds=ALL5)
    out3 = _sent(t3, ab(t3), rc(t3, {(DWS, "A5", 1704): 0.}))
    assert out3["sentences"]["A5_gate"]["spatial"]["gate_passed"] and "A5 的 3 条原始运行里 1 条" in out3["sentences"]["A5_gate"]["spatial"]["note"]


# —— §8.3 ——

def lin(slope, x0=.1):
    """A1、A2 的箱内误差 x0；对照 = x0 + .2 + slope·log₂T。"""
    return lambda s, a, sd, T, b: x0 + (0 if a in ("A1", "A2") else .2+slope.get(a, 0)*math.log2(T))


def tt(e, **kw):
    return add_trend(make(lambda s, a, sd, k: GOOD[a], cells=CELLS_T), e, **kw)


def test_trend_values_and_verdict():
    t = tt(lin({"A3": .1, "A4": -.05, "A6": 0.}))
    r = R.trend(t)
    f = r["family"]["A1-A3"]
    assert f["scenes"] == t.scenes and f["per_scene"][DWS]["Ts"] == [1, 2, 4, 8] and f["per_scene"][DWS]["support"] == {"y": list(range(8))}
    assert np.allclose(f["tau_m"]["per_seed"], .1) and f["verdict_tau_m"] == "widen" and r["family"]["A2-A3"]["verdict_tau_m"] == "widen"
    assert math.isclose(f["tau_raw"]["merged"], 0, abs_tol=1e-12) and f["verdict_tau_raw"] == "unclear"   # 普通格子的 e* 不随 T 变
    assert math.isclose(r["descriptive"]["A1-A4"]["tau_m"]["merged"], -.05) and "verdict_tau_m" not in r["descriptive"]["A1-A4"]
    assert f["control_uses_action_at_shortest_T"][DWS]["holds"] and math.isclose(f["control_uses_action_at_shortest_T"][DWS]["per_seed"][0], .3)
    assert math.isclose(f["per_scene"][DWS]["diag"]["range_left"][1], 10/11) and f["per_scene"][DWS]["diag"]["windows_used"][8] == 1.
    r2 = R.trend(tt(lin({"A3": -.1})))
    assert r2["family"]["A1-A3"]["verdict_tau_m"] == "narrow"
    e3 = lambda s, a, sd, T, b: lin({"A3": .1})(s, a, sd, T, b) - (.25*math.log2(T) if (a, sd) == ("A3", 1705) else 0)   # noqa: E731
    r3 = R.trend(tt(e3))
    assert r3["family"]["A1-A3"]["verdict_tau_m"] == "unclear" and r3["family"]["A1-A3"]["tau_m"]["per_seed"][2] < 0
    r4 = R.trend(add_trend(make(lambda s, a, sd, k: GOOD[a], cells=CELLS_T, seeds=(1703, 1704)), lin({"A3": .1})))
    assert r4["family"]["A1-A3"]["verdict_tau_m"] == "unclear"             # 两个种子不判扩大


def test_trend_slope_is_least_squares():
    b = {1: .0, 2: .3, 4: .1, 8: .5}
    t = tt(lambda s, a, sd, T, bn: .1 + (0 if a in ("A1", "A2") else b[T]))
    want = np.polyfit([0, 1, 2, 3], [b[T] for T in TS], 1)[0]
    assert math.isclose(R.trend(t)["family"]["A1-A3"]["tau_m"]["merged"], want, rel_tol=1e-12)


def test_trend_support_bins():
    """窗口不足 20 的箱、量程不足 0.5 的箱不进；它们里面再离谱的误差也不影响 τ。"""
    def ref(s, T):
        cnt = np.full((N, 8), 2.); sp = np.full(8, 11.)
        if T == 4:
            cnt[:, 0] = 0; cnt[:19, 0] = 1                              # 箱 0 在 T=4 只有 19 个窗口
        sp[1] = 1.9                                                     # 箱 1 量程 (1.9 − 1)/1.9 < 0.5
        return dict(cnt=cnt, static_per=sp)
    e = lambda s, a, sd, T, b: (5.*T if b in (0, 1) and a == "A3" else lin({"A3": .1})(s, a, sd, T, b))   # noqa: E731
    f = R.trend(tt(e, ref=ref))["family"]["A1-A3"]
    assert f["per_scene"][DWS]["support"] == {"y": [2, 3, 4, 5, 6, 7]} and np.allclose(f["tau_m"]["per_seed"], .1)
    assert math.isclose(f["per_scene"][DWS]["diag"]["windows_used"][4], 6*40/(7*40+19))

    def ref20(s, T):
        cnt = np.full((N, 8), 2.); cnt[:, 0] = 1                        # 正好 20 个窗口：算支撑箱
        sp = np.full(8, 11.); sp[1] = 2.                                # 量程正好 0.5：算
        return dict(cnt=cnt, static_per=sp)
    assert R.trend(tt(lin({"A3": .1}), ref=ref20))["family"]["A1-A3"]["per_scene"][DWS]["support"] == {"y": list(range(8))}

    def ref1(s, T):
        cnt = np.full((N, 8), 2.); cnt[:, 1:] = 0
        return dict(cnt=cnt)
    def ref_unstable(s, T):                                             # 箱 0 的 40 个窗口全在一条轨迹上：有的抽样里是空箱 → 不算支撑箱
        cnt = np.full((N, 8), 2.); cnt[:, 0] = 0; cnt[3, 0] = 40
        return dict(cnt=cnt)
    e2 = lambda s, a, sd, T, b: (5.*T if b == 0 and a == "A3" else lin({"A3": .1})(s, a, sd, T, b))   # noqa: E731
    fu = R.trend(tt(e2, ref=ref_unstable))["family"]["A1-A3"]
    assert fu["per_scene"][DWS]["support"] == {"y": [1, 2, 3, 4, 5, 6, 7]} and np.allclose(fu["tau_m"]["per_seed"], .1) and fu["judgeable"]
    f1 = R.trend(tt(lin({"A3": .1}), ref=ref1))["family"]["A1-A3"]
    assert not f1["judgeable"] and "支撑箱只有 1 个" in f1["per_scene"][DWS]["reason"] and f1["verdict_tau_m"] == "not_judgeable"


def test_trend_binned_estar_weights_bins_equally():
    """每箱用箱内窗口平均：窗口多的箱不多占权重。"""
    w = np.ones((1, 2)); cnt = np.array([[1., 9.], [1., 9.]])
    floor = cnt*1.; static = cnt*11.
    err = cnt*np.array([1+10*.2, 1+10*.8])
    e = R._binned_estar(w, err, cnt, floor, static, np.array([True, True]))
    assert np.allclose(e, .5)
    assert np.isnan(R._binned_estar(np.array([[1., 0.]]), err, np.array([[0., 9.], [1., 9.]]), floor, static, np.array([True, True]))).all()


def test_trend_needs_three_admitted_horizons():
    t = make(lambda s, a, sd, k: GOOD[a], cells=CELLS_T, admitted={s: set(CELLS_T)-{("causal", "fine_cf", 8, "y")} - ({("causal", "fine_cf", 4, "y")} if s == DWS else set())
                                                                      for s in (DWS, ADS, PES)})
    f = R.trend(add_trend(t, lin({"A3": .1})))["family"]["A1-A3"]
    assert f["scenes"] == sorted([ADS, PES]) and f["per_scene"][PES]["Ts"] == [1, 2, 4] and not f["per_scene"][DWS]["judgeable"]
    assert np.allclose(f["tau_m"]["per_seed"], .1)
    nt = make(lambda s, a, sd, k: GOOD[a], cells=CELLS_T)                    # 没有幅度箱数据
    assert "缺幅度箱数据" in R.trend(nt)["family"]["A1-A3"]["per_scene"][DWS]["reason"]


def test_trend_sentences_and_mechanism_preconditions():
    t = tt(lin({"A3": .1}))
    s = _sent(t, ab(t))["sentences"]["trend"]
    assert "假说一致" in s["A1-A3"]["text"] and "不加一致性损失时同样存在" in s["A1-A3"]["text"] and s["A1-A3"]["mechanism_preconditions"]
    # A1 在单摆没达标 → 只报趋势
    f = lambda arm, sc, dim: "fail" if (arm, sc) == ("A1", PES) else "pass"   # noqa: E731
    s2 = _sent(t, ab(t, f))["sentences"]["trend"]
    assert "只报趋势，不写机制句：A1 在单摆没有达标" in s2["A1-A3"]["text"] and "假说一致" in s2["A2-A3"]["text"]
    # 对照在最短时长上没用上动作（e*_m ≥ 1）
    t3 = tt(lambda sc, a, sd, T, b: .1 if a in ("A1", "A2") else 1.+.1*math.log2(T))
    s3 = _sent(t3, ab(t3))["sentences"]["trend"]
    assert "A3 在双井最短的准入时长上没有显示用上了动作" in s3["A1-A3"]["text"]
    # 对照有塌缩运行、没有替补 → 不写机制句
    s4 = _sent(t, ab(t), rc(t, {(DWS, "A3", 1703): 0.}))["sentences"]["trend"]
    assert "A3 在双井不满足 §8.2.3" in s4["A1-A3"]["text"]
    # 只有 A1 对 A3 扩大
    t5 = tt(lambda sc, a, sd, T, b: (.1 if a == "A1" else .1+(.1+.02*(sd-1704))*math.log2(T) if a == "A2" else .3+.1*math.log2(T)))
    s5 = _sent(t5, ab(t5))["sentences"]["trend"]
    assert "趋势在不加损失时分不出" in s5["A1-A3"]["text"] and s5["A2-A3"]["text"] == "进入检验的场景：advection_diffusion、双井、单摆（全部）。没有看到优势随时长变化的证据"
    assert R.trend_text(("A1", "A3"), dict(verdict_tau_m="unclear", verdict_tau_raw="widen"), True, "").startswith("原始分数上优势随时长扩大，配平后分不出")
    assert R.trend_text(("A1", "A3"), dict(verdict_tau_m="narrow", verdict_tau_raw="widen"), True, "").startswith("LF 的优势随时长缩小")


def test_trend_strata_are_descriptive():
    t = tt(lin({"A3": .1}), strata=("all", "onset0"))
    r = R.trend(t)
    assert set(r["strata"]) == {"onset0"} and math.isclose(r["strata"]["onset0"]["A1-A3"]["tau_m"]["merged"], .1)
    assert "verdict_tau_m" not in r["strata"]["onset0"]["A1-A3"]


# —— 命令行 ——

def test_cli_min_version_roundtrip(tmp_path):
    t = tt(lin({"A3": .1}))
    root = tmp_path / "in"
    K = lambda k: "|".join(map(str, k))                                     # noqa: E731
    for s in t.scenes:
        d = root / "ID" / s
        d.mkdir(parents=True)
        ref = {"ids": t.refs[s]["ids"]}
        for k, v in t.refs[s]["cells"].items():
            ref.update({f"{K(k)}.{n}": v[n] for n in ("floor", "static", "cnt")})
        for k, v in t.refs[s]["trend"].items():
            ref.update({f"trend|{K(k)}.{n}": v[n] for n in ("floor", "static", "cnt")})
        np.savez(d / "reference.npz", **ref)
        (d / "admitted.json").write_text(json.dumps([K(k) for k in t.admitted[s]]))
        (d / "admission_tiers.json").write_text(json.dumps(adm_of(ab(t))[s]))
        for (sc, arm, sd), a in t.answers.items():
            if sc != s or (arm == "A6" and s != DWS):
                continue
            z = {"ids": a["ids"]}
            for k, (e, c) in a["cells"].items():
                z.update({f"{K(k)}.err": e, f"{K(k)}.cnt": c})
            for k, (e, c) in a["trend"].items():
                z.update({f"trend|{K(k)}.err": e, f"trend|{K(k)}.cnt": c})
            np.savez(d / f"{arm}_seed{sd}.npz", **z)
    rcol = {}
    for (s, arm, sd) in t.answers:
        rcol.setdefault(R.base(s), {}).setdefault(arm, {})[str(sd)] = .5
    (tmp_path / "rc.json").write_text(json.dumps(rcol))
    one = dict(evaluation_source_sha256="e", tool_sha256="t", train_delivery_manifest_sha256="m", eval_delivery_manifest_sha256="m", train_consumer_sha256="c")
    (root / "ID" / "provenance.json").write_text(json.dumps(dict(
        runs={f"{arm}/{s}/seed{sd}": one for (s, arm, sd) in t.answers}, score_inputs=dict(tool_sha256="x"),
        reference={s: one for s in t.scenes}, law_subset={s: one for s in t.scenes})))
    (root / "ID" / "absolute.json").write_text(json.dumps({arm: {R.base(s): {str(sd): x for sd, x in v.items()} for s, v in d.items()} for arm, d in ab(t).items()}))
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "tools/physics_exam_dwad/pexam6_judge.py"), "--root", str(root), "--output", str(out), "--version", "min", "--r-col", str(tmp_path / "rc.json")]
    subprocess.run(cmd, check=True, capture_output=True)
    j = json.loads((out / "exam_relative_judgement.json").read_text(encoding="utf-8"))
    r = j["tables"]["ID"]
    assert j["bound_scenes"] == sorted([DWS, PES]) and len(j["collapse"]["runs"]) == len(t.answers) and r["collapse"]["missing_r_col"] == [] and j["inputs"] == dict(r_col=True, absolute=["ID"])
    assert r["A1-A6"]["accuracy"]["scenes"] == [DWS] and r["A1-A6"]["accuracy"]["verdict"] == "win" and "在双井上" in r["A1-A6"]["accuracy"]["scope_note"]
    assert r["sentences"]["better_dynamics"]["A6"]["sentence"].startswith("在双井上，") and "scope_note" in r["sentences"]["better_dynamics"]["A6"]
    assert r["sentences"]["better_dynamics"]["A3"]["case"] == "a" and r["trend"]["family"]["A1-A3"]["verdict_tau_m"] == "widen"
    assert r["trend"]["descriptive"]["A1-A6"]["scenes"] == [DWS]
    mem = R.judge({"ID": R.Table("ID", {k: v for k, v in t.answers.items() if k[0] != ADS and not (k[1] == "A6" and k[0] != DWS)},
                                 {s: v for s, v in t.refs.items() if s != ADS}, t.admitted)},
                  {k: .5 for k in t.answers}, {"ID": ab(t)}, a6_dw_only=True, admission={"ID": adm_of(ab(t))})["ID"]
    assert mem["A1-A3"]["causal"]["merged"] == r["A1-A3"]["causal"]["merged"] and mem["trend"]["family"]["A1-A3"]["tau_m"] == r["trend"]["family"]["A1-A3"]["tau_m"]
    # Codex PEXAM6 #1：绑定场景不看目录到没到。最小版缺单摆 → 退出，不出“正式结论”
    import shutil
    shutil.rmtree(root / "ID" / PES)
    bad = subprocess.run(cmd, capture_output=True, text=True)
    assert bad.returncode != 0 and "bound scenes" in bad.stderr
    full = subprocess.run(cmd[:cmd.index("min")]+["full"], capture_output=True, text=True)             # 完整版必须给 --scenes
    assert full.returncode != 0 and "--scenes" in full.stderr


def test_missing_answers_do_not_shrink_the_comparison():
    """Codex PEXAM6 #2：缺答卷、缺格子不能当成合法交集。"""
    bad = lambda s, a, sd, k: (1.5 if (a, k) == ("A1", CELLS[0]) else GOOD[a])   # A1 在一个准入的 accuracy 格子上很差  # noqa: E731
    t = make(bad)
    assert R.compare(t, "A1", "A3")["accuracy"]["verdict"] == "lose"
    t2 = make(bad, missing={(s, "A1", CELLS[0]) for s in (DWS, ADS, PES)})     # 不交这个格子 → 不能判，而不是“胜出”
    r = R.compare(t2, "A1", "A3")
    assert "答卷不齐" in r["reason"] and "reason" in R.two_by_two(t2) and "reason" not in R.compare(t2, "A3", "A6")
    assert not R.beats_static(t2, "A1", DWS, "accuracy")["holds"]
    worse = lambda s, a, sd, k: GOOD[a]+(1.2 if (s, a) == (PES, "A1") else 0)   # noqa: E731
    t3 = make(worse)
    assert R.compare(t3, "A1", "A3")["accuracy"]["verdict"] != "win"
    for sd in (1703, 1704, 1705):                                              # 删掉单摆上 A3 的答卷 → 不能判，不是只用剩下的场景
        del t3.answers[(PES, "A3", sd)]
    assert "缺 A3" in R.compare(t3, "A1", "A3")["reason"]
    t4 = make(lambda s, a, sd, k: GOOD[a], admitted={s: set(CELLS)-{CELLS[0]} for s in (DWS, ADS, PES)},
              missing={(s, "A1", CELLS[0]) for s in (DWS, ADS, PES)})          # 验卷没准入的格子不交没关系
    assert R.compare(t4, "A1", "A3")["accuracy"]["verdict"] == "win"


def test_attribution_needs_main_win():
    """Codex PEXAM6 #7，预登记 §4.3 末条：A1 对 A3 在这一项没有胜出时不写“这一项的优势”，这一行照报。"""
    rng = np.random.default_rng(5)
    t = make(lambda s, a, sd, k: {"A1": .60, "A4": .63, "A2": .50, "A3": .62, "A5": .7, "A6": .7}[a])
    for (s, a, sd), ans in t.answers.items():                                 # A1、A4 共享很大的逐轨迹扰动 → σ_L 稳，A1 对 A3 分不出
        if a in ("A1", "A4"):
            for k, (e, c) in list(ans["cells"].items()):
                j = np.random.default_rng([abs(hash((s, k))) % 2**31, 0]).standard_normal(N)*20
                ans["cells"][k] = (e+j-j.mean(), c)
    o = _sent(t, ab(t))
    assert o["A1-A3"]["accuracy"]["verdict"] == "tie" and o["two_by_two"]["credit"]["accuracy"]["usable"]
    a = o["sentences"]["attribution"]["accuracy"]
    assert a["first_row_original"] and a["sentence"].startswith("不写（A1 对 A3 在这一项没有胜出") and o["two_by_two"]["writing"]["accuracy"]["text"] == a["sentence"]


def test_range_left_uses_bin_means_and_per_seed_effects():
    """Codex PEXAM6 #9、#10。"""
    def ref(s, T):
        cnt = np.zeros((N, 8)); cnt[:, 0] = 1; cnt[:, 1] = 9
        sp = np.full(8, 11.); sp[0] = 2.
        return dict(cnt=cnt, static_per=sp)
    f = R.trend(tt(lin({"A3": .1}), ref=ref))["family"]["A1-A3"]
    assert f["per_scene"][DWS]["support"] == {"y": [0, 1]} and math.isclose(f["per_scene"][DWS]["diag"]["range_left"][1], 11/13)
    est = R.two_by_two(make(lambda s, a, sd, k: GOOD[a]+(.01*(sd-1703) if a == "A3" else 0)))["estimates"]["accuracy"]
    assert np.allclose(est["structure"]["per_seed"], [.2, .205, .21]) and np.allclose(est["interaction"]["per_seed"], [0, -.01, -.02])
    assert "只作描述" in est["note"]

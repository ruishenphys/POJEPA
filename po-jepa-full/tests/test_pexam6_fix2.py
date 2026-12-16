"""PEXAM6-fix2：Codex PEXAM6-fix1 的 F1、F2、F4–F7，预登记补注五第 27(b) 条（提前检查停止）、补注六第 28 条（同报）、§9（全集参照没到的场景、
去掉低量程格子的描述性另报）。"""
import json
import math
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pytest

from po_jepa import physics_exam_relative as R
from test_pexam6_relative import ADS, CELLS, DWS, GOOD, PES, make
from test_pexam6_v11 import CELLS_T, ROOT, _sent, ab, adm_of, add_trend, lin, rc, tt

K = lambda k: "|".join(map(str, k))                                         # noqa: E731


# —— F1：趋势的场景集合只由参照和准入定 ——
def _mixed():
    """双井、AD 上对照的劣势随时长扩大，单摆上缩小得更快：三个场景合并是缩小；拿掉单摆就成了扩大。"""
    return tt(lambda s, a, sd, T, b: .1 if a in ("A1", "A2") else .5+(-.3 if s == PES else .1)*math.log2(T))


def test_trend_missing_model_material_does_not_shrink_the_scene_set():
    full = R.trend(_mixed())["family"]["A1-A3"]
    assert full["judgeable"] and full["verdict_tau_m"] == "narrow" and math.isclose(full["tau_m"]["merged"], -.1/3)
    t1 = _mixed(); del t1.answers[(PES, "A3", 1703)]                         # 缺答卷
    t2 = _mixed(); del t2.answers[(PES, "A3", 1703)]["cells"][CELLS_T[-1]]   # 缺一个准入格子
    t3 = _mixed(); del t3.answers[(PES, "A3", 1703)]["trend"][("all", 4, "y")]   # 缺一份幅度箱数据
    t4 = _mixed(); del t4.refs[PES]["trend"][("all", 4, "y")]                # 主分析的参照缺幅度箱数据
    for t in (t1, t2, t3, t4):
        r = R.trend(t)["family"]
        assert not r["A1-A3"]["judgeable"] and r["A1-A3"]["verdict_tau_m"] == "not_judgeable" and r["A1-A3"]["scenes"] == []
        assert "材料不齐" in r["A1-A3"]["reason"] and "单摆" in r["A1-A3"]["reason"] and r["A1-A3"]["per_scene"][PES]["incomplete"]
        assert "tau_m" not in r["A1-A3"]
        assert R.trend_text(("A1", "A3"), r["A1-A3"], True, "").startswith("不能判（材料不齐")
    s = _sent(t1, ab(t1))["sentences"]["trend"]["A1-A3"]
    assert "不能判" in s["text"] and "假说" not in s["text"]
    # 设计上就不进的场景（准入的时长不够）照旧只是不进，其余场景照判：这是参照和准入定的，和模型无关
    t5 = _mixed(); t5.admitted[PES] = set(CELLS_T)-set(CELLS_T[-2:])
    r5 = R.trend(t5)["family"]["A1-A3"]
    assert r5["judgeable"] and r5["scenes"] == [ADS, DWS] and r5["verdict_tau_m"] == "widen" and "incomplete" not in r5["per_scene"][PES]
    del t5.answers[(PES, "A3", 1703)]["trend"][("all", 4, "y")]              # 不进的场景缺材料不碍事
    assert R.trend(t5)["family"]["A1-A3"]["verdict_tau_m"] == "widen"
    # 分层诊断：层在参照里没有 → 这个场景不进这一层（描述）；答卷缺 → 这一层整项不出
    t6 = tt(lin({"A3": .1}), strata=("all", "onset0")); del t6.refs[PES]["trend"][("onset0", 4, "y")]
    assert R.trend(t6)["strata"]["onset0"]["A1-A3"]["scenes"] == [ADS, DWS]
    t7 = tt(lin({"A3": .1}), strata=("all", "onset0")); del t7.answers[(PES, "A3", 1703)]["trend"][("onset0", 4, "y")]
    assert not R.trend(t7)["strata"]["onset0"]["A1-A3"]["judgeable"] and R.trend(t7)["family"]["A1-A3"]["judgeable"]


def test_range_left_has_no_divide_warning_on_empty_bins():
    def ref(s, T):
        cnt = np.full((40, 8), 2.); cnt[:, 0] = 0
        return dict(cnt=cnt)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = R.trend(tt(lin({"A3": .1}), ref=ref))["family"]["A1-A3"]
    assert r["per_scene"][DWS]["support"] == {"y": list(range(1, 8))}


# —— F4：输入里的 verdict 不能冒充发散占位 ——
def test_upstream_verdict_must_be_a_verdict():
    t = make(lambda s, a, sd, k: GOOD[a])
    data = ab(t)
    data["A1"][DWS][1703]["causal"]["medium"]["verdict"] = "diverged"
    with pytest.raises(ValueError, match="verdict"):
        R.Absolute(data, lambda arm: [DWS] if arm == "A5" else t.scenes, admission=adm_of(ab(t)))
    data2 = ab(t)
    data2["A1"][DWS][1703]["causal"]["medium"]["verdict"] = "fail"           # 和重组结果不一致 → 自查不过
    with pytest.raises(ValueError, match="自查"):
        R.Absolute(data2, lambda arm: [DWS] if arm == "A5" else t.scenes, admission=adm_of(ab(t)))
    a = R.Absolute(ab(t), lambda arm: [DWS] if arm == "A5" else t.scenes, admission=adm_of(ab(t)), diverged={("A3", DWS, 1703)})
    assert R.tier(a, "A3", DWS, "causal") == "fail"                          # 真发散的运行照旧占位、不自查


# —— 补注五第 27(b) 条：提前检查停止 ——
def test_stopped_early_is_not_a4_divergence():
    f = lambda s, a, sd, k: GOOD[a]                                           # noqa: E731
    run = ("A4", DWS, 1703)
    div = make(f, diverged=[run])
    early = R.Table("ID", div.answers, div.refs, div.admitted, stopped=[run])
    assert run in early.diverged and early.original().stopped == {run}
    assert R.two_by_two(div)["dragged"]["accuracy"]["A4_diverged"] and not R.two_by_two(early)["dragged"]["accuracy"]["A4_diverged"]
    assert R.two_by_two(early)["credit"]["accuracy"]["usable"] and not R.two_by_two(div)["credit"]["accuracy"]["usable"]
    data = ab(div)
    mk = lambda t: R.Absolute(data, lambda arm: [DWS] if arm == "A5" else t.scenes, admission=adm_of(data), diverged=t.diverged, stopped=t.stopped)   # noqa: E731
    assert R.tier_label(mk(early), "A4", DWS, "causal") == "一档都没过（有运行提前检查停止（一致性项太弱），按不过计）"
    assert R.tier_label(mk(div), "A4", DWS, "causal") == "一档都没过（有运行发散，按不过计）"
    assert R.tier_label(mk(early).select({}), "A4", DWS, "causal").endswith("提前检查停止（一致性项太弱），按不过计）")
    rows = R.collapse_report({(DWS, "A4", 1703): None, (DWS, "A4", 1704): None, (DWS, "A3", 1703): None},
                             {run, ("A4", DWS, 1704)}, {run})["runs"]
    assert [x["state"] for x in rows] == ["未知（要补算）", "提前检查停止（一致性项太弱；不适用）", "发散（不适用）"]


# —— 补注六第 28 条：胜出、落后的维度同报合并差、区间和两臂档位 ——
def test_co_report_on_win_and_lose():
    t = make(lambda s, a, sd, k: GOOD[a])
    o = _sent(t, ab(t))
    co = o["A1-A3"]["accuracy"]["co_report"]
    assert o["A1-A3"]["accuracy"]["verdict"] == "win" and co["merged"] == o["A1-A3"]["accuracy"]["merged"] and co["ci95"] == o["A1-A3"]["accuracy"]["ci95"]
    assert co["tiers"] == {a: {s: "过中档" for s in t.scenes} for a in ("A1", "A3")} and co["same_standard"]
    assert "两者满足的绝对标准相同" in co["text"] and "双侧 95% 区间" in co["text"] and "定律子集" in co["text"] and "tiers_conditional" not in co
    assert set(o["A1-A5"]["spatial"]["co_report"]["tiers"]["A5"]) == {DWS}
    f = lambda arm, s, dim: "fail" if (arm, s, dim) == ("A3", PES, "accuracy") else "pass"   # noqa: E731
    o2 = _sent(t, ab(t, f))
    co2 = o2["A1-A3"]["accuracy"]["co_report"]
    assert not co2["same_standard"] and co2["tiers"]["A3"][PES] == "只过重档" and "绝对标准相同" not in co2["text"] and "单摆只过重档" in co2["text"]
    assert o2["A1-A3"]["causal"]["co_report"]["same_standard"]
    o3 = R.judge({"ID": t}, rc(t))["ID"]                                      # 没有绝对表：照实写缺，不说相同
    co3 = o3["A1-A3"]["accuracy"]["co_report"]
    assert not co3["same_standard"] and set(co3["tiers"]["A1"].values()) == {"缺绝对表"} and "绝对标准相同" not in co3["text"]
    tie = make(lambda s, a, sd, k: .3)
    assert "co_report" not in _sent(tie, ab(tie))["A1-A3"]["accuracy"]         # 分不出的不加
    lose = make(lambda s, a, sd, k: {"A1": .5}.get(a, .2))
    assert _sent(lose, ab(lose))["A1-A3"]["accuracy"]["co_report"]["merged"] < 0


def test_co_report_gives_both_versions_when_a_conditional_exists():
    t = make(lambda s, a, sd, k: GOOD[a], seeds=(1703, 1704, 1705, 1706, 1707))
    f = lambda arm, s, dim, sd: "fail" if (arm, s, sd) == ("A3", DWS, 1703) else "pass"   # 塌缩的那条不过；替补都过  # noqa: E731
    o = _sent(t, ab(t, f), rc(t, {(DWS, "A3", 1703): 0.}))
    co = o["A1-A3"]["accuracy"]["co_report"]
    assert co["tiers"]["A3"][DWS] == "只过重档" and not co["same_standard"]
    assert co["tiers_conditional"]["A3"][DWS] == "过中档" and co["same_standard_tiers_conditional"]
    assert "（未塌缩三条）" in co["text"] and co["text"].count("两者满足的绝对标准相同") == 1
    assert o["conditional"]["A1-A3"]["accuracy"]["co_report"]["tiers"]["A3"][DWS] == "过中档"


# —— §9.3：全集参照没到的场景；§9.2 (ii)：低量程格子另报 ——
def test_pending_scene_blocks_relative_but_not_tiers():
    t = make(lambda s, a, sd, k: GOOD[a])
    data = ab(t)
    part = R.Table("ID", {k: v for k, v in t.answers.items() if k[0] != PES}, {s: v for s, v in t.refs.items() if s != PES},
                   {s: v for s, v in t.admitted.items() if s != PES})
    o = R.judge({"ID": part}, rc(part), {"ID": data}, admission={"ID": adm_of(data)}, pending={"ID": [PES]})["ID"]
    assert set(o) == {"not_issued", "pending_scenes", "absolute_tiers"} and "单摆" in o["not_issued"] and o["pending_scenes"] == [PES]
    at = o["absolute_tiers"]
    assert "定律子集" in at["basis"] and at["arms"]["A1"][PES]["causal"] == dict(label="过中档", light="fail", medium="pass", heavy="pass")
    assert set(at["arms"]["A5"]) == {DWS} and set(at["arms"]["A3"]) == set(t.scenes)
    full = _sent(t, ab(t))
    assert full["absolute_tiers"]["arms"]["A1"][PES]["causal"]["label"] == "过中档" and "not_issued" not in full


def test_descriptive_result_without_low_range_cells():
    bad = lambda s, a, sd, k: (1.5 if (a, k) == ("A1", CELLS[0]) else GOOD[a])   # A1 只在一个准入格子上很差  # noqa: E731
    t = make(bad)
    ok = {s: set(CELLS)-{CELLS[0]} for s in t.scenes}
    o = R.judge({"ID": t}, rc(t), range_ok={"ID": ok})["ID"]
    d = o["descriptive_range_ok"]
    assert o["A1-A3"]["accuracy"]["verdict"] == "lose" and d["A1-A3"]["accuracy"]["verdict"] == "win"   # 正式结论不变，另报只作描述
    assert "只作描述" in d["label"] and d["removed"][DWS] == [K(CELLS[0])] and "co_report" not in d["A1-A3"]["accuracy"]
    assert "sentences" not in d and "paper_level" not in d and t.admitted[DWS] == set(CELLS)
    assert "descriptive_range_ok" not in R.judge({"ID": t}, rc(t), range_ok={"ID": {}})["ID"]
    assert "descriptive_range_ok" not in R.judge({"ID": t}, rc(t), range_ok={"ID": {s: set(CELLS) for s in t.scenes}})["ID"]


# —— 命令行 ——
ONE = dict(evaluation_source_sha256="e", tool_sha256={"tool.py": "t"}, train_delivery_manifest_sha256="m", eval_delivery_manifest_sha256="m", train_consumer_sha256="c")


def prov(t, skip_ref=()):
    return dict(runs={f"{arm}/{s}/seed{sd}": dict(ONE) for (s, arm, sd) in t.answers}, score_inputs=dict(tool_sha256={"a.py": "x"}),
                reference={s: dict(ONE) for s in t.scenes if s not in skip_ref}, law_subset={s: dict(ONE) for s in t.scenes})


def write_root(root, t, tables=("ID",), skip_ref=()):
    data = ab(t)
    for name in tables:
        (root / name).mkdir(parents=True)
        (root / name / "provenance.json").write_text(json.dumps(prov(t, {s for (n, s) in skip_ref if n == name})))
        for s in t.scenes:
            d = root / name / s
            d.mkdir(parents=True)
            (d / "admission_tiers.json").write_text(json.dumps(adm_of(data)[s]))
            if (name, s) in skip_ref:
                continue
            ref = {"ids": t.refs[s]["ids"]}
            for k, v in t.refs[s]["cells"].items():
                ref.update({f"{K(k)}.{n}": v[n] for n in ("floor", "static", "cnt")})
            for k, v in t.refs[s].get("trend", {}).items():
                ref.update({f"trend|{K(k)}.{n}": v[n] for n in ("floor", "static", "cnt")})
            np.savez(d / "reference.npz", **ref)
            (d / "admitted.json").write_text(json.dumps([K(k) for k in t.admitted[s]]))
            for (sc, arm, sd), a in t.answers.items():
                if sc != s or (arm == "A5" and name != "ID"):
                    continue
                z = {"ids": a["ids"]}
                for k, (e, c) in a["cells"].items():
                    z.update({f"{K(k)}.err": e, f"{K(k)}.cnt": c})
                for k, (e, c) in a.get("trend", {}).items():
                    z.update({f"trend|{K(k)}.err": e, f"trend|{K(k)}.cnt": c})
                np.savez(d / f"{arm}_seed{sd}.npz", **z)
        (root / name / "absolute.json").write_text(json.dumps({arm: {R.base(s): {str(sd): x for sd, x in v.items()} for s, v in d.items()} for arm, d in data.items()}))
    rcol = {}
    for (s, arm, sd) in t.answers:
        rcol.setdefault(R.base(s), {}).setdefault(arm, {})[str(sd)] = .5
    (root / "r_col.json").write_text(json.dumps(rcol))
    return rcol


def two():
    return add_trend(make(lambda s, a, sd, k: GOOD[a], cells=CELLS_T, scenes=(DWS, PES)), lin({"A3": .1}))


def run(root, out, *extra):
    cmd = [sys.executable, str(ROOT / "tools/physics_exam_dwad/pexam6_judge.py"), "--root", str(root), "--output", str(out), "--version", "min", *extra]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p, (json.loads((out / "exam_relative_judgement.json").read_text(encoding="utf-8")) if p.returncode == 0 else None)


def test_cli_every_table_needs_every_bound_scene(tmp_path):
    t = two()
    root = tmp_path / "in"
    write_root(root, t, tables=("ID", "combo", "extrap"))
    p, j = run(root, tmp_path / "o1")
    assert p.returncode == 0 and j["tables"]["combo"]["A1-A3"]["accuracy"]["scenes"] == sorted([DWS, PES])
    assert "定律子集" in j["windows"]["tiers"] and "全集" in j["windows"]["relative"]
    shutil.rmtree(root / "combo" / PES)                                       # Codex PEXAM6-fix1 F2
    p, _ = run(root, tmp_path / "o2")
    assert p.returncode != 0 and "combo table scenes" in p.stderr and "bound scenes" in p.stderr


def test_cli_pending_scene_folder(tmp_path):
    """§9.3：全集参照没到的场景只有 admission_tiers.json 和 absolute.json 的条目。这张表的相对比较不出，过档照出；别的表照判。"""
    t = two()
    root = tmp_path / "in"
    write_root(root, t, tables=("ID", "extrap"), skip_ref={("extrap", PES)})
    p, j = run(root, tmp_path / "o")
    assert p.returncode == 0, p.stderr
    e = j["tables"]["extrap"]
    assert set(e) == {"not_issued", "pending_scenes", "absolute_tiers", "code"} and e["pending_scenes"] == [PES] and e["code"]["consistent"]
    assert e["absolute_tiers"]["arms"]["A1"][PES]["causal"]["label"] == "过中档" and "A1-A3" in j["tables"]["ID"]
    (root / "extrap" / PES / "windows").mkdir()                              # 判分输入阶段放场景文件的子文件夹不碍事
    c = K(CELLS[0])
    det = dict(runs={f"A1/{DWS}/seed1703": dict(estar_law_subset={c: .12}, estar_full_set={c: .1}, cells=dict(medium={CELLS[0][0]: [dict(cell=c, estar=.12, theta=.3)]})),
                     f"A1/{PES}/seed1703": dict(estar_law_subset={c: .2}, cells={})})
    (root / "extrap" / "absolute_detail.json").write_text(json.dumps(det))
    p, j = run(root, tmp_path / "o1")
    sb = j["tables"]["extrap"]["estar_side_by_side"]
    assert p.returncode == 0 and "只作描述" in sb["note"] and "estar_side_by_side" not in j["tables"]["ID"]
    assert sb["runs"][f"A1/{DWS}/seed1703"][c] == dict(estar_full_set=.1, estar_law_subset=.12, theta_medium_law_subset=.3 if CELLS[0][0] in R.CORE else None)
    assert sb["runs"][f"A1/{PES}/seed1703"][c]["estar_full_set"] is None and "note" in sb["runs"][f"A1/{PES}/seed1703"]
    (root / "extrap" / PES / "admitted.json").write_text("[]")                # 有准入表却没参照：不是“还没到”，是坏了
    p, _ = run(root, tmp_path / "o2")
    assert p.returncode != 0 and "without reference.npz" in p.stderr


def test_cli_explicit_files_and_scene_keys(tmp_path):
    t = two()
    root = tmp_path / "in"
    rcol = write_root(root, t)
    p, _ = run(root, tmp_path / "o0", "--diverged", str(tmp_path / "MISSING.json"))   # F5
    assert p.returncode != 0 and "does not exist" in p.stderr
    p, _ = run(root, tmp_path / "o0", "--stopped-early", str(tmp_path / "MISSING.json"))
    assert p.returncode != 0 and "does not exist" in p.stderr
    # F6：r_col 和发散记录都用场景基名；逐运行的表要标“发散（不适用）”，不是“未知（要补算）”
    rcol[R.base(DWS)]["A3"]["1703"] = None; rcol[R.base(PES)]["A4"]["1704"] = None; rcol[R.base(PES)]["A6"] = {"1703": None}
    (root / "r_col.json").write_text(json.dumps(rcol))
    (tmp_path / "div.json").write_text(json.dumps([["A3", R.base(DWS), 1703]]))
    (tmp_path / "early.json").write_text(json.dumps([["A4", R.base(PES), 1704]]))
    for f in (root / "ID" / DWS / "A3_seed1703.npz", root / "ID" / PES / "A4_seed1704.npz"):
        f.unlink()
    p, j = run(root, tmp_path / "o1", "--diverged", str(tmp_path / "div.json"), "--stopped-early", str(tmp_path / "early.json"))
    assert p.returncode == 0, p.stderr
    state = {(x["scene"], x["arm"], x["seed"]): x["state"] for x in j["collapse"]["runs"]}
    assert state[(DWS, "A3", 1703)] == "发散（不适用）" and state[(PES, "A4", 1704)] == "提前检查停止（一致性项太弱；不适用）"
    assert state[(PES, "A6", 1703)] == "未知（要补算）" and state[(DWS, "A1", 1703)] == "未塌缩"
    r = j["tables"]["ID"]
    assert "答卷不齐" in r["A1-A3"]["reason"] and "答卷不齐" in r["two_by_two"]["reason"]
    lab = r["absolute_tiers"]["arms"]
    assert lab["A3"][DWS]["causal"]["label"].endswith("（有运行发散，按不过计）") and "提前检查停止" in lab["A4"][PES]["causal"]["label"]


def test_cli_full_set_cells(tmp_path):
    bad = lambda s, a, sd, k: (1.5 if (a, k) == ("A1", CELLS[0]) else GOOD[a])   # noqa: E731
    t = make(bad, scenes=(DWS, PES))
    root = tmp_path / "in"
    write_root(root, t)
    fs = lambda low: dict(cells=[K(k) for k in CELLS], excluded=[], low_range=[K(k) for k in low], cells_range_ok=[K(k) for k in CELLS if k not in low])   # noqa: E731
    for s in t.scenes:
        (root / "ID" / s / "full_set_cells.json").write_text(json.dumps(fs([])))
    p, j = run(root, tmp_path / "o1")
    assert p.returncode == 0 and "descriptive_range_ok" not in j["tables"]["ID"]         # low_range 为空：不另报
    (root / "ID" / DWS / "full_set_cells.json").write_text(json.dumps(fs([CELLS[0]])))
    p, j = run(root, tmp_path / "o2")
    d = j["tables"]["ID"]["descriptive_range_ok"]
    assert d["removed"] == {DWS: [K(CELLS[0])]} and "只作描述" in d["label"]
    assert d["A1-A3"]["accuracy"]["merged"] > j["tables"]["ID"]["A1-A3"]["accuracy"]["merged"]
    x = fs([CELLS[0]]); x["cells"] = x["cells"][1:]
    (root / "ID" / DWS / "full_set_cells.json").write_text(json.dumps(x))
    p, _ = run(root, tmp_path / "o3")
    assert p.returncode != 0 and "differ from admitted.json" in p.stderr


# —— 补注七第 30 条：同一个判定里的答卷和判分输入必须出自同一份代码 ——
def test_code_check():
    t = make(lambda s, a, sd, k: GOOD[a], seeds=(1703, 1704, 1705, 1706, 1707))
    runs = set(t.original().answers)
    ok = R.code_check(prov(t), runs, t.scenes, t.scenes)
    assert ok["consistent"] and ok["problems"] == [] and ok["digests"]["tool_sha256"] == {"tool.py": "t"}
    assert not R.code_check(None, runs, t.scenes, t.scenes)["consistent"] and not R.code_check({}, runs, t.scenes, t.scenes)["consistent"]

    def broken(f):
        p = prov(t); f(p)
        return R.code_check(p, runs, t.scenes, t.scenes)
    name = f"A3/{PES}/seed1704"
    for field in R.RUN_FIELDS:
        r = broken(lambda p: p["runs"][name].update({field: None}))               # 拿不到按不同处理
        assert not r["consistent"] and name in r["problems"][0] and field in r["problems"][0]
    for field in ("evaluation_source_sha256", "tool_sha256", "train_consumer_sha256"):
        r = broken(lambda p: p["runs"][name].update({field: "other"}))
        assert not r["consistent"] and any(field in x and name in x for x in r["problems"]) and r["digests"][field] is None
    r = broken(lambda p: p["runs"][name].update(train_delivery_manifest_sha256="m2", eval_delivery_manifest_sha256="m2"))
    assert not r["consistent"] and "train_delivery_manifest_sha256" in r["problems"][0]
    # 全部运行交卷时的代码都和训练时不同
    r = broken(lambda p: [e.update(eval_delivery_manifest_sha256="m2") for e in p["runs"].values()])
    assert not r["consistent"] and len(r["problems"]) == len(runs) and "训练时的代码不同" in r["problems"][0]
    assert not broken(lambda p: p["runs"].pop(name))["consistent"]
    assert not broken(lambda p: p["reference"][PES].update(tool_sha256="z"))["consistent"]
    assert not broken(lambda p: p["law_subset"].pop(DWS))["consistent"]
    assert not broken(lambda p: p.pop("score_inputs"))["consistent"]
    # 原始版没用到的替补运行出处不同：不碍事；被条件版选中就要核
    assert broken(lambda p: p["runs"][f"A3/{DWS}/seed1706"].update(tool_sha256="other"))["consistent"]
    p = prov(t); p["runs"][f"A3/{DWS}/seed1706"]["tool_sha256"] = "other"
    kw = dict(admission={"ID": adm_of(ab(t))}, provenance={"ID": p})
    assert "A1-A3" in R.judge({"ID": t}, rc(t), {"ID": ab(t)}, **kw)["ID"]
    r1 = rc(t, {(DWS, "A3", 1703): 0.})
    o = R.judge({"ID": t}, r1, {"ID": ab(t)}, **kw)["ID"]                      # 替补不一致只挡条件版和靠它的句子，原始版照出
    c = o["conditional"]
    assert o["code"]["consistent"] and o["A1-A3"]["accuracy"]["verdict"] == "win" and "tiers_conditional" not in o["A1-A3"]["accuracy"]["co_report"]
    assert set(c) == {"not_issued", "code", "selection"} and "代码不一致" in c["not_issued"] and "seed1706" in c["code"]["problems"][0]
    assert c["selection"][f"A3/{DWS}"]["selected"] == [1704, 1705, 1706]
    fine = R.judge({"ID": t}, r1, {"ID": ab(t)}, admission=kw["admission"], provenance={"ID": prov(t)})["ID"]
    assert fine["conditional"]["code"]["consistent"] and "A1-A3" in fine["conditional"]
    assert fine["sentences"]["better_dynamics"]["A3"]["named"] and not o["sentences"]["better_dynamics"]["A3"]["named"]
    assert fine["sentences"]["not_only_consistency_loss"]["sentence"] and o["sentences"]["not_only_consistency_loss"]["sentence"] is None
    p2 = prov(t); p2["runs"][f"A3/{DWS}/seed1704"]["tool_sha256"] = "other"      # 原始运行不一致：整张表不出
    o2 = R.judge({"ID": t}, r1, {"ID": ab(t)}, admission=kw["admission"], provenance={"ID": p2})["ID"]
    assert set(o2) == {"not_issued", "code"} and "代码不一致" in o2["not_issued"]
    good = R.judge({"ID": t}, rc(t), {"ID": ab(t)}, admission={"ID": adm_of(ab(t))}, provenance={"ID": prov(t)})["ID"]
    assert good["code"]["consistent"] and "A1-A3" in good and "absolute_tiers" in good
    two_tables = R.judge({"ID": t, "combo": t}, rc(t), provenance={"ID": prov(t), "combo": dict(prov(t), score_inputs=dict(tool_sha256="y"))})
    assert all(set(v) == {"not_issued", "code"} for v in two_tables.values())


def test_cli_code_mismatch_is_not_issued(tmp_path):
    t = two()
    root = tmp_path / "in"
    write_root(root, t, tables=("ID", "combo"))
    (root / "combo" / "absolute_detail.json").write_text(json.dumps(dict(runs={})))
    p, j = run(root, tmp_path / "o1")
    assert p.returncode == 0 and j["tables"]["ID"]["code"]["consistent"] and "estar_side_by_side" in j["tables"]["combo"]
    (root / "combo" / "provenance.json").unlink()
    p, j = run(root, tmp_path / "o2")
    assert p.returncode == 0 and set(j["tables"]["combo"]) == {"not_issued", "code"} and "A1-A3" in j["tables"]["ID"]

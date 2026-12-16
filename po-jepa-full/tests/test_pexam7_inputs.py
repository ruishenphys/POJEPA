"""PEXAM7：窗口级答卷 → Stage 1 判分工具的输入（规格 §12.1、§12.2、§12.5；预登记 v1.1 §8.3、§7 补注二第 12 条）。"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from po_jepa import physics_exam_inputs as X
from po_jepa import physics_exam_relative as R
from po_jepa import physics_exam_tiers as pt

ROOT = Path(__file__).resolve().parents[1]
TIMES = (1, 2, 4, 8)
DOSES = (.05, .15, .30, .50)
J = 16
A = 2.                                   # 方向定律 (j, p) 的 e* = A·p·(1 + 0.5·(j % 3))，D = p·(1 + j % 2)
DWS, PES = "double_well~prand=train:2000", "pendulum~prand=train:2000"


def theta_exact(r):
    return float(np.median([(r/(1+j % 2))*A*(1+.5*(j % 3)) for j in range(J)]))


TH = {k: theta_exact(r) for k, r in pt.TIERS}


def synth_pack(n=12, qs=("y",), seed=0, adm=None, noise=0., readouts=("fine_main", "fine_cf", "coarse_main"), first_diff=None, starts=2,
               start=False):
    """每条轨迹 starts 个窗口。floor f_w、static s_w、幅度 m_w 随机；方向定律误差 = f + e*_jp (s − f)，d = D_jp m：任何抽样里
    e*、D 都精确（noise > 0 时再乘随机因子，用来对照独立实现）。adm(ro, q) → [NT, 3] bool，缺省全准入。"""
    rng = np.random.default_rng(seed)
    wins = np.array([(1800+i, 3+5*s) for i in range(n) for s in range(starts)])
    W, NT, P = len(wins), len(TIMES), len(DOSES)
    es = np.array([[A*p*(1+.5*(j % 3)) for p in DOSES] for j in range(J)])           # [J, P]
    Dk = np.array([[p*(1+j % 2) for p in DOSES] for j in range(J)])
    ref, truth = {}, {}
    for q in qs:
        truth[q] = rng.normal(size=(W, 2, NT, 2))*5
    ystart = {q: truth[q][:, 0].mean(1)+rng.normal(size=(W, 2))+np.array([30., 0.]) for q in qs}     # start=True：起点读数（“不动”）
    for ro in readouts:
        for q in qs:
            f = rng.uniform(.5, 1.5, (W, NT)); s = f+rng.uniform(2, 6, (W, NT)); m = rng.uniform(.2, 3., (W, NT))
            if start and ro.endswith("_main"):
                s = np.linalg.norm(ystart[q][:, None]-truth[q][:, 0], axis=-1)
            jit = (1+noise*rng.uniform(-1, 1, (J, P, W, NT)))
            ref[(ro, q)] = dict(floor=f, static=s, m=m, dir=(f+es[:, :, None, None]*(s-f))*jit, d=Dk[:, :, None, None]*m*jit,
                                adm=np.ones((NT, 3), bool) if adm is None else np.asarray(adm(ro, q), bool),
                                theta=np.tile([TH[k] for k in X.TIER_NAMES], (NT, 1)))
    fd = np.zeros(W, int) if first_diff is None else np.asarray(first_diff)
    meta = dict(answers_sha256="aa", **{f"reader_sha256|{g}|{q}": f"b{g}{q}" for g in ("fine", "coarse", "native12") for q in qs})
    pack = X.ScenePack(wins, TIMES, DOSES, ref, truth, fd, meta, donors=wins[:, 0]+5, params=(("drive", "k"), np.repeat(rng.uniform(1, 2, (n, 2)), starts, 0)))
    pack.ystart = ystart
    return pack


def split(pack, k):
    """一个带定律的“全世界” pack → (定律子集：前 k 条轨迹, 全集：全部轨迹、只有真定律参照, 子集窗口在全集里的行号)。"""
    rows = np.flatnonzero(pack.inv < k)
    ref = {key: {n: (v[..., rows, :] if n in ("dir", "d") else v[rows] if n in ("floor", "static", "m") else v) for n, v in r.items()} for key, r in pack.ref.items()}
    sub = X.ScenePack(pack.wins[rows], pack.times, pack.doses, ref, {q: v[rows] for q, v in pack.truth.items()}, pack.first_diff[rows], pack.meta,
                      donors=pack.donors[rows], params=(pack.params[0], pack.params[1][rows]))
    full = X.reference_only(sub, pack.wins, pack.ref, pack.truth, pack.first_diff, dict(pack.meta, answers_sha256="ff"), pack.donors, pack.params)
    return sub, full, rows


def synth_pred(pack, estar, seed=1, grids=("fine", "coarse"), stepwise=True):
    """estar(模型读数, 量, T) → 目标 e*（每个窗口的误差 = f + e*(s − f)，任何抽样里 e* 都精确）。返回 {(网格, 量): pred}。"""
    rng = np.random.default_rng(seed)
    unit = lambda shp: (lambda v: v/np.linalg.norm(v, axis=-1, keepdims=True))(rng.normal(size=shp+(2,)))   # noqa: E731
    W, NT = len(pack.wins), len(pack.times)
    out = {}

    def err(ro, ref_ro, q):
        r = pack.ref[(ref_ro, q)]
        return r["floor"]+np.array([estar(ro, q, T) for T in pack.times])[None]*(r["static"]-r["floor"])
    for q, tr in pack.truth.items():
        for g in grids:
            p = np.zeros((W, 2, NT, 2))
            p[:, 0] = tr[:, 0]+err(f"{g}_main", f"{g}_main", q)[..., None]*unit((W, NT))
            cf = f"{g}_cf"
            e_cf = err(cf, cf, q) if (cf, q) in pack.ref else np.ones((W, NT))
            p[:, 1] = p[:, 0]+(tr[:, 1]-tr[:, 0])+e_cf[..., None]*unit((W, NT))
            out[(g, q)] = p
        if stepwise:
            out[("stepwise", q)] = tr[:, 0]+err("stepwise", "fine_main", q)[..., None]*unit((W, NT))
    return out


def answers(pack, estar, **kw):
    return X.ModelAnswers(pack, pack.wins, pack.times, synth_pred(pack, estar, **kw))


# —— 窗口误差 ——

def test_window_errors_formulas():
    truth = np.zeros((1, 2, 1, 2)); truth[0, 0, 0] = [1, 2]; truth[0, 1, 0] = [4, 6]            # Δ = (3, 4)
    pred = np.zeros((1, 2, 1, 2)); pred[0, 0, 0] = [1, 5]; pred[0, 1, 0] = [1, 5]               # 不看动作：Δ̂ = 0
    assert X.window_errors(pred, truth, "main")[0, 0] == 3.                                    # ‖R(ẑ(u)) − y(u)‖，不碰 u′
    assert X.window_errors(pred, truth, "cf")[0, 0] == 5.                                      # ‖Δ̂ − Δ‖ = ‖Δ‖
    pred[0, 1, 0] = [4, 9]                                                                     # Δ̂ = Δ，哪怕两份都偏了 3
    assert X.window_errors(pred, truth, "cf")[0, 0] == 0. and X.window_errors(pred, truth, "main")[0, 0] == 3.
    assert X.window_errors(pred[:, 1], truth, "step")[0, 0] == math.hypot(3, 7)               # 分步读数和 u 的真值比
    with pytest.raises(ValueError):
        X.window_errors(pred[:, :1], truth, "main")
    with pytest.raises(ValueError):
        X.window_errors(pred, truth, "step")


def test_model_answers_align_and_refuse():
    pack = synth_pack()
    pred = synth_pred(pack, lambda ro, q, T: .3)
    perm = np.random.default_rng(5).permutation(len(pack.wins))
    a = X.ModelAnswers(pack, pack.wins, pack.times, pred)
    b = X.ModelAnswers(pack, pack.wins[perm], pack.times, {k: v[perm] for k, v in pred.items()})
    assert all(np.array_equal(a.e[k], b.e[k]) for k in a.e) and set(a.e) == {(ro, "y") for ro in ("fine_main", "fine_cf", "coarse_main", "stepwise")}
    with pytest.raises(ValueError, match="窗口"):
        X.ModelAnswers(pack, pack.wins[:-1], pack.times, {k: v[:-1] for k, v in pred.items()})
    w2 = pack.wins.copy(); w2[0, 1] += 1
    with pytest.raises(ValueError, match="窗口集合"):
        X.ModelAnswers(pack, w2, pack.times, pred)
    w3 = pack.wins.copy(); w3[1] = w3[0]
    with pytest.raises(ValueError, match="窗口集合"):
        X.ModelAnswers(pack, w3, pack.times, pred)
    bad = dict(pred); bad[("fine", "y")] = pred[("fine", "y")].copy(); bad[("fine", "y")][3, 1, 2, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        X.ModelAnswers(pack, pack.wins, pack.times, bad)
    with pytest.raises(ValueError, match="times"):
        X.ModelAnswers(pack, pack.wins, (1, 2, 4), pred)


# —— 重采样 ——

def boots(groups, reps, seed=X.SEED):
    """tools/physics_exam_dwad/pexam3_score.boots 的原样拷贝（独立对照）。"""
    groups = np.asarray(groups); ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(reps)]


def test_cluster_counts_are_the_validation_bootstrap():
    pack = synth_pack(n=9)
    w = X.cluster_counts(pack.n, 30)
    assert w.shape == (31, 9) and w[0].tolist() == [1.]*9 and np.allclose(w.sum(1), 9)
    for r, b in enumerate(boots(pack.wins[:, 0], 30)):
        assert np.array_equal(w[r+1], np.bincount(pack.inv[b], minlength=9)/2)                 # 每条轨迹 2 个窗口
    assert X.cluster_counts(200, 1)[1, :8].tolist() == np.bincount(np.random.default_rng(20261215).integers(0, 200, 200), minlength=200)[:8].tolist()
    assert not np.array_equal(X.cluster_counts(9, 3, seed=1), w[:4])


def test_cell_statistics_match_index_bootstrap():
    """带噪声的数据上，逐轨迹计数的写法 = 按窗口下标重抽的独立写法（pexam4_tiers.tiers_for 的算法）。"""
    pack = synth_pack(n=10, noise=.3, seed=3)
    model = answers(pack, lambda ro, q, T: .4)
    e = model.e[("fine_cf", "y")]*np.random.default_rng(8).uniform(.5, 1.5, (len(pack.wins), 4))
    w = X.cluster_counts(pack.n, 40); r = pack.ref[("fine_cf", "y")]; t = 2
    st = X.cell_statistics(w, pack, "fine_cf", "y", t, e[:, t])
    idx = [np.arange(len(pack.wins))]+boots(pack.wins[:, 0], 40)
    for i, b in enumerate(idx):
        f, s = r["floor"][b, t].mean(), r["static"][b, t].mean()
        assert math.isclose(st["estar"][i], (e[b, t].mean()-f)/(s-f), rel_tol=1e-10)
        D = pt.relative_consequence(np.moveaxis(r["d"][:, :, :, t], 2, 0), r["m"][:, t], b)        # [J, P]
        E = (np.moveaxis(r["dir"][:, :, :, t], 2, 0)[b].mean(0)-f)/(s-f)
        for name, rk in pt.TIERS:
            th, reach = pt.tier_theta(D, E, rk)
            assert math.isclose(st["theta"][name][i], float(th), rel_tol=1e-10) and st["reach"][name][i] == reach


def test_theta_exact_and_reach():
    pack = synth_pack()
    st = X.cell_statistics(X.cluster_counts(pack.n, 20), pack, "fine_main", "y", 1)
    for name, r in pt.TIERS:
        assert np.allclose(st["theta"][name], TH[name], rtol=1e-12) and (st["reach"][name] == 16).all()
    assert TH["light"] < TH["medium"] < TH["heavy"]
    X.check_theta(pack)
    pack.ref[("fine_cf", "y")]["theta"][2, 1] *= 1.001
    with pytest.raises(ValueError, match="对不上"):
        X.check_theta(pack)
    pack.ref[("fine_cf", "y")]["adm"][2, 1] = False                                              # 没准入的档不核
    X.check_theta(pack)
    pack.ref[("coarse_main", "y")]["theta"][0, 0] = np.nan
    with pytest.raises(ValueError, match="对不上"):
        X.check_theta(pack)


def test_zero_denominator_is_nan_not_a_pass():
    pack = synth_pack(n=4)
    r = pack.ref[("fine_main", "y")]
    r["static"][:, 0] = r["floor"][:, 0]                                                         # 没有量程
    model = answers(pack, lambda ro, q, T: 0.)
    st = X.cell_statistics(np.ones((1, 4)), pack, "fine_main", "y", 0, model.e[("fine_main", "y")][:, 0])
    assert np.isnan(st["estar"][0]) and np.isnan(st["theta"]["medium"][0])
    res = X.run_cells(pack, model, X.cluster_counts(4, 20))
    c = [x for x in res["medium"]["accuracy"] if x["cell"] == "accuracy|fine_main|1|y"][0]
    assert c["valid"] is False and c["pass_"] is False and c["p"] == 1.


# —— 过档 ——

def test_run_cells_pass_iff_below_theta_and_only_admitted():
    def adm(ro, q):
        a = np.ones((4, 3), bool)
        if ro == "fine_cf":
            a[0] = False; a[1] = [False, True, True]
        return a
    pack = synth_pack(adm=adm)
    w = X.cluster_counts(pack.n, 50)
    good = X.run_cells(pack, answers(pack, lambda ro, q, T: TH["medium"]-1e-6), w)
    assert all(c["pass_"] and c["valid"] and c["p"] == 0. for d in good["medium"].values() for c in d)
    assert [c["cell"] for c in good["medium"]["causal"]] == ["causal|fine_cf|2|y", "causal|fine_cf|4|y", "causal|fine_cf|8|y"]
    assert [c["cell"] for c in good["light"]["causal"]] == ["causal|fine_cf|4|y", "causal|fine_cf|8|y"]
    assert [c["cell"] for c in good["medium"]["temporal"]] == [f"temporal|stepwise|{T}|y" for T in (2, 4, 8)]      # T ≥ 2，用 fine_main 的准入
    assert not any(c["pass_"] for d in good["light"].values() for c in d) and all(c["pass_"] for d in good["heavy"].values() for c in d)
    c = good["medium"]["accuracy"][0]
    assert math.isclose(c["estar"], TH["medium"]-1e-6, rel_tol=1e-9) and math.isclose(c["theta"], TH["medium"], rel_tol=1e-9)
    assert math.isclose(c["diff"], -1e-6, rel_tol=1e-3) and math.isclose(c["upper"], -1e-6, rel_tol=1e-3)
    edge = X.run_cells(pack, answers(pack, lambda ro, q, T: TH["medium"]+1e-6), w)
    assert not any(c["pass_"] for d in edge["medium"].values() for c in d) and all(c["p"] == 1. for d in edge["medium"].values() for c in d)
    # 每个读数只看自己的误差：只有 Q-cf 差的模型，物理准确性照过
    mixed = X.run_cells(pack, answers(pack, lambda ro, q, T: 1. if ro == "fine_cf" else 0.), w)
    assert all(c["pass_"] for c in mixed["medium"]["accuracy"]) and not any(c["pass_"] for c in mixed["medium"]["causal"])
    assert all(c["pass_"] for c in mixed["medium"]["spatial"]+mixed["medium"]["temporal"])


def test_run_cells_refuses_missing_admitted_readout():
    pack = synth_pack()
    m = X.ModelAnswers(pack, pack.wins, pack.times, synth_pred(pack, lambda ro, q, T: .1, stepwise=False))
    with pytest.raises(ValueError, match="stepwise"):
        X.run_cells(pack, m, X.cluster_counts(pack.n, 5))
    none = synth_pack(adm=lambda ro, q: np.zeros((4, 3), bool))
    m2 = X.ModelAnswers(none, none.wins, none.times, synth_pred(none, lambda ro, q, T: .1, stepwise=False))
    res = X.run_cells(none, m2, X.cluster_counts(none.n, 5))                                     # 没有准入的格子：不要求读数
    assert all(v == [] for d in res.values() for v in d.values())


def test_pass_uses_paired_theta_draws():
    """θ_k 在每次抽样里和 e* 一起重算：e* 点估计低于 θ 但差值的 95% 上界 > 0 时不过。"""
    pack = synth_pack(n=10, noise=.6, seed=4)
    w = X.cluster_counts(pack.n, 400)
    st = X.cell_statistics(w, pack, "fine_main", "y", 0)
    th = st["theta"]["medium"]
    assert np.std(th[1:]) > 0
    model = answers(pack, lambda ro, q, T: float(th[0])*.995)
    c = [x for x in X.run_cells(pack, model, w)["medium"]["accuracy"] if x["cell"].endswith("|1|y")][0]
    assert c["diff"] < 0 and c["upper"] > 0 and not c["pass_"] and 0 < c["p"] < 1
    es = X.cell_statistics(w, pack, "fine_main", "y", 0, model.e[("fine_main", "y")][:, 0])["estar"]
    assert math.isclose(c["p"], float(np.mean(es[1:]-th[1:] >= 0))) and math.isclose(c["upper"], float(np.percentile(es[1:]-th[1:], 95)))


def cells(*ps):
    return [dict(cell=f"c{i}", p=p, pass_=p < .05, valid=True) for i, p in enumerate(ps)]


def run(acc, cau, tier_same=True):
    return {k: dict(accuracy=cells(*acc), causal=cells(*cau), temporal=[], spatial=[]) for k in X.TIER_NAMES}


def exp(runs):
    """任务清单：每个臂在这张表要跑的场景（这里取各种子出现过的场景的并集）。"""
    out = {}
    for arm, scene, _ in runs:
        out.setdefault(arm, set()).add(scene)
    return out


FAM = "原始版的族：同一（臂，种子）在本表全部场景、这一档有准入格子的（维度，场景）项"


def test_absolute_table_family_and_ingredients():
    runs = {("A1", DWS, 1703): run([.001, .012], [.02]), ("A1", PES, 1703): run([.001], [.04]),
            ("A1", DWS, 1704): run([.03], [.04]), ("A1", PES, 1704): run([.001], [.001])}
    a = X.absolute_table(runs, exp(runs))
    e = a["A1"][DWS]["1703"]
    assert e["accuracy"]["medium"] == dict(p=.012, n_cells=2, all_cells_pass=True, verdict="pass", holm=True, family=FAM)        # p = 最大值
    # 族 = (A1, 1703) 的四项：.001、.012、.02、.04 → .04 ≤ .05/1、.02 ≤ .05/2、.012 ≤ .05/3 = .0167，都过
    assert e["causal"]["medium"]["verdict"] == "pass" and a["A1"][PES]["1703"]["causal"]["medium"]["verdict"] == "pass"
    for dim in ("temporal", "spatial", "mechanism"):                                    # 五个维度都留条目
        assert e[dim]["medium"] == dict(p=None, n_cells=0, all_cells_pass=None, verdict="not_judgeable", holm=None, family=FAM)
    assert set(e) == set(pt.DIMENSIONS) and all(set(v) == set(X.TIER_NAMES) for v in e.values())
    # 族跨场景：1704 的四项 .001、.001、.03、.04 → .03 > .05/2，双井两项都不过，单摆两项过；只在本场景内组族的话 .03、.04 也不过，
    # 而单看 (A1, 1703) 双井的 .02：四项里排第 3，.02 ≤ .05/2 过
    assert [a["A1"][DWS]["1704"][d]["medium"]["verdict"] for d in ("accuracy", "causal")] == ["fail", "fail"]
    assert a["A1"][DWS]["1704"]["accuracy"]["medium"]["all_cells_pass"] is True and a["A1"][DWS]["1704"]["accuracy"]["medium"]["holm"] is False
    runs2 = {("A1", DWS, 1703): run([.02], [.001]), ("A1", PES, 1703): run([.02], [.02])}
    a2 = X.absolute_table(runs2, exp(runs2))
    assert a2["A1"][DWS]["1703"]["accuracy"]["medium"]["verdict"] == "fail"        # 四项里 .02 排第 2：.02 > .05/3（只看本场景两项就会过）
    assert a2["A1"][DWS]["1703"]["causal"]["medium"]["verdict"] == "pass"
    # 一格没过，整项不过，哪怕 p 最大值经得起 Holm
    bad = run([.001], [.001]); bad["medium"]["accuracy"][0]["pass_"] = False
    assert X.absolute_table({("A3", DWS, 1703): bad}, {"A3": [DWS]})["A3"][DWS]["1703"]["accuracy"]["medium"]["verdict"] == "fail"
    inv = run([.001], [.001]); inv["medium"]["causal"][0].update(valid=False)
    r = X.absolute_table({("A3", DWS, 1703): inv}, {"A3": [DWS]})["A3"][DWS]["1703"]["causal"]["medium"]
    assert r["verdict"] == "fail" and r["p"] == 1.


def test_absolute_table_withholds_verdicts():
    """补注三：替补运行不给 verdict；原始种子缺场景时不组小族出结论；只在一个场景跑的臂的族就是那个场景。原料一律照给。"""
    runs = {("A3", DWS, 1703): run([.001], [.001]), ("A3", PES, 1703): run([.001], [.001]),
            ("A3", DWS, 1704): run([.001], [.001]),                                  # 1704 缺单摆
            ("A3", DWS, 1706): run([.001], [.001]),                                  # 替补只在双井
            ("A5", DWS, 1703): run([.001], [.03]), ("A5", DWS, 1704): run([.03], [.04])}   # A5 只跑双井
    a = X.absolute_table(runs, exp(runs))
    assert a["A3"][DWS]["1703"]["causal"]["medium"]["verdict"] == "pass"
    for sd, word in (("1704", "没有答卷"), ("1706", "替补种子")):
        e = a["A3"][DWS][sd]["causal"]["medium"]
        assert (e["verdict"], e["holm"], e["p"], e["n_cells"], e["all_cells_pass"]) == (None, None, .001, 1, True) and word in e["family"]
        assert a["A3"][DWS][sd]["mechanism"]["heavy"]["verdict"] is None and a["A3"][DWS][sd]["mechanism"]["heavy"]["n_cells"] == 0
    assert PES in a["A3"][DWS]["1704"]["accuracy"]["light"]["family"]
    assert [a["A5"][DWS]["1703"][d]["medium"]["verdict"] for d in ("accuracy", "causal")] == ["pass", "pass"]      # 族两项：.001 ≤ .025、.03 ≤ .05
    assert [a["A5"][DWS]["1704"][d]["medium"]["verdict"] for d in ("accuracy", "causal")] == ["fail", "fail"]      # .03 > .05/2
    # 清单里的场景一份答卷都没到（任何种子都没有）：也不组小族；清单不是从答卷反推的
    one = {("A3", DWS, 1703): run([.001], [.001])}
    assert X.absolute_table(one, {"A3": [DWS]})["A3"][DWS]["1703"]["causal"]["medium"]["verdict"] == "pass"
    e = X.absolute_table(one, {"A3": [DWS, PES]})["A3"][DWS]["1703"]["causal"]["medium"]
    assert (e["verdict"], e["holm"], e["p"], e["all_cells_pass"]) == (None, None, .001, True) and PES in e["family"]
    for bad in ({"A3": [PES]}, {"A1": [DWS]}, {}):                                   # 答卷不在清单里
        with pytest.raises(ValueError, match="任务清单"):
            X.absolute_table(one, bad)


# —— 判分工具的格子 ——

def test_cells_are_trajectory_sums():
    pack = synth_pack(n=6, qs=("pos", "vel"), readouts=("fine_main", "fine_cf", "coarse_main", "native12_main"), starts=3)
    m = X.ModelAnswers(pack, pack.wins, pack.times, synth_pred(pack, lambda ro, q, T: .25, grids=("fine", "coarse", "native12")))
    ref, ans = X.reference_cells(pack), X.answer_cells(pack, m)
    assert pack.ids.tolist() == list(range(1800, 1806)) and ref["causal|fine_cf|4|vel.cnt"].tolist() == [3.]*6
    r = pack.ref[("fine_cf", "vel")]
    for i, tid in enumerate(pack.ids):
        sel = pack.wins[:, 0] == tid
        assert math.isclose(ref["causal|fine_cf|4|vel.floor"][i], r["floor"][sel, 2].sum()) and math.isclose(ref["causal|fine_cf|4|vel.static"][i], r["static"][sel, 2].sum())
        assert math.isclose(ans["causal|fine_cf|4|vel.err"][i], m.e[("fine_cf", "vel")][sel, 2].sum())
        assert math.isclose(ref["temporal|stepwise|8|pos.static"][i], pack.ref[("fine_main", "pos")]["static"][sel, 3].sum())   # 分步用 fine_main 的参照
        assert math.isclose(ans["temporal|stepwise|8|pos.err"][i], m.e[("stepwise", "pos")][sel, 3].sum())
    names = {k.rsplit(".", 1)[0] for k in ref}
    assert "temporal|stepwise|1|pos" not in names and "spatial|native12_main|1|vel" in names and "accuracy|fine_main|1|pos" in names
    assert len(names) == 2*(4+4+3+4+4) and {k.rsplit(".", 1)[0] for k in ans} == names and not any(k.startswith("mechanism") for k in names)
    # 判分工具从这些和里算出的 e* = 目标值
    w = np.ones((1, 6))
    e = R.cell_estar(w, ans["spatial|native12_main|2|pos.err"], ans["spatial|native12_main|2|pos.cnt"],
                     dict(floor=ref["spatial|native12_main|2|pos.floor"], static=ref["spatial|native12_main|2|pos.static"]))
    assert math.isclose(e[0], .25, rel_tol=1e-9)


def test_admitted_cells_are_medium():
    def adm(ro, q):
        a = np.zeros((4, 3), bool)
        a[1:, 1] = True
        a[0] = [False, False, True]                           # T = 1 只有重档准入
        if ro == "coarse_main":
            a[:] = False; a[3] = [True, False, True]          # 轻、重准入而中档没准入：不进
        return a
    pack = synth_pack(adm=adm)
    assert X.admitted_cells(pack) == sorted([f"accuracy|fine_main|{T}|y" for T in (2, 4, 8)]+[f"causal|fine_cf|{T}|y" for T in (2, 4, 8)]
                                            + [f"temporal|stepwise|{T}|y" for T in (2, 4, 8)])
    assert X.dimension_scores(pack, answers(pack, lambda ro, q, T: 3. if T == 2 else .5)) == pytest.approx(
        dict(accuracy=(2+.5+.5)/3, causal=(2+.5+.5)/3, temporal=(2+.5+.5)/3, spatial=None))              # 截到 2；没有中档准入 → None


# —— 幅度箱 ——

def test_trend_horizons_need_every_quantity_admitted():
    def adm(ro, q):
        a = np.ones((4, 3), bool)
        if ro == "fine_cf" and q == "vel":
            a[0, 1] = False                                   # 速度在 T = 1 中档没准入
        if ro == "fine_cf" and q == "pos":
            a[3] = [True, True, True]; a[1, 0] = False        # 轻档没准入不影响
        return a
    plan = X.TrendPlan(synth_pack(qs=("pos", "vel"), adm=adm))
    assert plan.Ts == [2, 4, 8] and plan.written and plan.qs == ["pos", "vel"]

    def adm2(ro, q):
        a = adm(ro, q)
        if ro == "fine_cf" and q == "pos":
            a[2, 1] = False
        return a
    p2 = X.TrendPlan(synth_pack(qs=("pos", "vel"), adm=adm2))
    assert p2.Ts == [2, 8] and not p2.written and p2.reference() == {} and p2.keys() == [] and "不出幅度箱" in p2.notes[0]
    assert not X.TrendPlan(synth_pack(readouts=("fine_main", "coarse_main"))).written              # 没有动作输入的场景


def test_trend_edges_bins_and_sums():
    pack = synth_pack(n=40, adm=lambda ro, q: np.array([[1, 0, 1]]+[[1, 1, 1]]*3, bool))
    plan = X.TrendPlan(pack)
    r = pack.ref[("fine_cf", "y")]
    assert plan.Ts == [2, 4, 8]
    pooled = r["m"][:, 1:].ravel()                                                               # 只合准入的时长，T = 1 不进
    assert np.allclose(plan.edges["y"], np.quantile(pooled, np.arange(1, 8)/8)) and len(plan.edges["y"]) == 7
    b = plan.bins["y"]
    assert b.shape == (80, 3) and b.min() == 0 and b.max() == 7 and np.bincount(b.ravel(), minlength=8).tolist() == [30]*8
    assert ((b == 0) == (r["m"][:, 1:] < plan.edges["y"][0])).all() and ((b == 7) == (r["m"][:, 1:] >= plan.edges["y"][6])).all()
    model = answers(pack, lambda ro, q, T: .3)
    ref, ans = plan.reference(), plan.answer(model)
    cellref, cellans = X.reference_cells(pack), X.answer_cells(pack, model)
    for T in (2, 4, 8):
        k = f"trend|all|{T}|y"
        assert ref[f"{k}.floor"].shape == (40, 8) and np.array_equal(ref[f"{k}.cnt"], ans[f"{k}.cnt"])
        for n in ("floor", "static", "cnt"):                                                       # 各箱加起来 = 整格
            assert np.allclose(ref[f"{k}.{n}"].sum(1), cellref[f"causal|fine_cf|{T}|y.{n}"])
        assert np.allclose(ans[f"{k}.err"].sum(1), cellans[f"causal|fine_cf|{T}|y.err"])
        t = pack.times.index(T); j = plan.Ts.index(T)
        sel = (pack.inv == 7) & (b[:, j] == 5)
        assert math.isclose(ref[f"{k}.static"][7, 5], r["static"][sel, t].sum()) and ref[f"{k}.cnt"][7, 5] == sel.sum()
        assert math.isclose(ans[f"{k}.err"][7, 5], model.e[("fine_cf", "y")][sel, t].sum())
    assert "trend|all|1|y.floor" not in ref
    # 每个箱里 e* 仍是目标值（箱内 Σ(e − f)/Σ(s − f)）
    k = "trend|all|4|y"
    assert np.allclose((ans[f"{k}.err"].sum(0)-ref[f"{k}.floor"].sum(0))/(ref[f"{k}.static"].sum(0)-ref[f"{k}.floor"].sum(0)), .3)


def test_trend_tie_goes_to_upper_bin():
    assert X.upper_bin(np.array([0., 1., 1.5, 2., 9.]), [1., 2.]).tolist() == [0, 1, 1, 2, 2]
    pack = synth_pack(n=8)
    m = pack.ref[("fine_cf", "y")]["m"]
    m[:] = np.tile(np.arange(16.)[:, None], (1, 4))                                                # 每个时长 16 个窗口，值 0..15，各 4 个时长
    plan = X.TrendPlan(pack)
    assert plan.edges["y"].tolist() == [1.875*k for k in range(1, 8)]
    m[:] = np.tile((np.arange(16.)//2)[:, None], (1, 4))                                           # 值 0..7 各两个：边界 .875k 不落在值上
    m[:] = np.where(m >= 4, 4., m)                                                                 # 一半窗口都是 4：边界 4 上的归上一箱
    p2 = X.TrendPlan(pack)
    assert p2.edges["y"][4:].tolist() == [4.]*3 and p2.edges["y"][3] == 3.5 and set(p2.bins["y"][m == 4].tolist()) == {7} and (p2.bins["y"] == 4).sum() == 0


def test_trend_strata():
    fd = np.array([0, 3]*20)                                                                      # 每条轨迹第二个窗口从第 3 tick 才不同
    pack = synth_pack(n=20, first_diff=fd)
    plan = X.TrendPlan(pack)
    assert list(plan.strata) == ["all", "from_start", "nat1", "nat2", "nat3"]
    ref = plan.reference()
    assert np.array_equal(ref["trend|from_start|4|y.cnt"].sum(1), np.ones(20)) and ref["trend|all|4|y.cnt"].sum() == 40
    r = pack.ref[("fine_cf", "y")]; b = plan.bins["y"]
    for i in range(20):                                                                           # from_start 只含每条轨迹的第一个窗口，箱号沿用 all 的
        assert ref["trend|from_start|4|y.cnt"][i, b[2*i, 2]] == 1 and math.isclose(ref["trend|from_start|4|y.floor"][i].sum(), r["floor"][2*i, 2])
    nat = pack.ref[("fine_main", "y")]["m"]
    lo_e, hi_e = np.quantile(nat.ravel(), [1/3, 2/3])                                             # 补注四第 22 条：全部时长的窗口合在一起定一次
    assert plan.nat_edges["y"].tolist() == [lo_e, hi_e] and plan.report()["nat_edges"] == {"y": [lo_e, hi_e]}
    per_T = []
    for j, T in enumerate(TIMES):                                                                 # 三层合起来 = all
        tot = sum(ref[f"trend|nat{i}|{T}|y.cnt"] for i in (1, 2, 3))
        assert np.array_equal(tot, ref[f"trend|all|{T}|y.cnt"])
        n1 = ref[f"trend|nat1|{T}|y.cnt"].sum(); n3 = ref[f"trend|nat3|{T}|y.cnt"].sum()
        assert n1 == np.sum(nat[:, j] < lo_e) and n3 == np.sum(nat[:, j] >= hi_e)
        per_T.append(n1 == np.sum(nat[:, j] < np.quantile(nat[:, j], 1/3)))
    assert sum(int(ref[f"trend|nat1|{T}|y.cnt"].sum()) for T in TIMES) in (53, 54) and not all(per_T)     # 160 个 (窗口, 时长) 的三分之一；不是逐时长分
    edge = pack.ref[("fine_main", "y")]["m"]; edge[:] = np.tile([1., 2., 3., 4.], (40, 1))        # 边界恰是数据值：归上一层
    p3 = X.TrendPlan(pack)
    assert p3.nat_edges["y"].tolist() == [2., 3.] and [int(p3.strata[f"nat{i}"]["y"].sum()) for i in (1, 2, 3)] == [40, 40, 80]
    lo = plan.strata["nat1"]["y"][:, 3]
    assert math.isclose(ref["trend|nat1|8|y.static"].sum(), r["static"][lo, 3].sum())
    assert list(X.TrendPlan(synth_pack(n=20)).strata) == ["all", "nat1", "nat2", "nat3"]          # 全部从起点就不同：不另出 from_start
    assert list(X.TrendPlan(synth_pack(n=20, readouts=("fine_cf",))).strata) == ["all"]
    with pytest.raises(ValueError, match="fine_cf"):
        plan.answer(X.ModelAnswers(pack, pack.wins, pack.times, {("coarse", "y"): synth_pred(pack, lambda *a: .1)[("coarse", "y")]}))


def test_first_difference_distribution():
    fd = np.array([0, 0, 0, 1, 1, 3, 6, -1, 8, 20])
    pack = synth_pack(n=5, first_diff=fd)
    d = X.first_difference(pack)
    assert d["1"] == dict(windows=10, counts={"0": 3}, never=7, from_start_fraction=.3)
    assert d["4"]["counts"] == {"0": 3, "1": 2, "2": 0, "3": 1} and d["4"]["never"] == 4
    assert d["8"]["counts"]["6"] == 1 and d["8"]["never"] == 3 and sum(d["8"]["counts"].values())+d["8"]["never"] == 10
    rep = X.TrendPlan(pack).report()
    assert rep["first_difference"] == d and rep["Ts"] == [1, 2, 4, 8] and rep["windows"]["all"]["y"]["2"] == np.bincount(X.TrendPlan(pack).bins["y"][:, 1], minlength=8).tolist()


def test_first_difference_tick():
    u = np.array([[0., 1.], [2., 3.], [4., 5.], [6., 7.]])
    assert X.first_difference_tick(u, u) == -1 and X.first_difference_tick(u, u+1) == 0
    v = u.copy(); v[2, 1] = 9.                                                    # 只有一个分量在第 2 tick 不同
    assert X.first_difference_tick(u, v) == 2 and X.first_difference_tick(u[:, 0], v[:, 0]) == -1
    v[3] = 0.
    assert X.first_difference_tick(u, v) == 2 and X.first_difference_tick(u[:, 0], v[:, 0]) == 3
    with pytest.raises(ValueError):
        X.first_difference_tick(u, u[:3])


def test_feature_check_against_floor_and_static():
    """预登记 §9.3 末条：同一个读卷器读模型所用缓存里的真实未来特征、起点特征，窗口平均误差和场景文件的感知底、“不动”
    相差多少个归一化分母 s̄ − f̄（每个时长取最大）。"""
    pack = synth_pack(n=6, start=True)
    pred = synth_pred(pack, lambda ro, q, T: .2)
    r = pack.ref[("fine_main", "y")]; fl = r["floor"]; tr = pack.truth["y"][:, 0]
    den = r["static"].mean(0)-fl.mean(0)
    unit = np.zeros(tr.shape); unit[..., 1] = 1.
    perm = np.random.default_rng(3).permutation(len(pack.wins))
    ok = X.ModelAnswers(pack, pack.wins[perm], pack.times, {k: v[perm] for k, v in pred.items()}, real={("fine", "y"): (tr+fl[..., None]*unit)[perm]},
                        start={("fine", "y"): pack.ystart["y"][perm]})
    assert ok.real_gap == {("fine", "y"): pytest.approx(0., abs=1e-12)} and ok.start_gap == {("fine", "y"): pytest.approx(0., abs=1e-12)}
    off = fl.copy(); off[:, 2] *= 1.1                                             # 一个时长上感知底偏 10%：差 = 0.1 f̄ / (s̄ − f̄)，取各时长的最大值
    m = X.ModelAnswers(pack, pack.wins, pack.times, pred, real={("fine", "y"): tr+off[..., None]*unit})
    assert m.real_gap[("fine", "y")] == pytest.approx(.1*fl[:, 2].mean()/den[2]) and m.start_gap == {}
    # 平均相同、逐窗口不同也算过（§9.3 (c) 比的是格子平均）
    sw = fl[::-1].copy()
    assert X.ModelAnswers(pack, pack.wins, pack.times, pred, real={("fine", "y"): tr+sw[..., None]*unit}).real_gap[("fine", "y")] == pytest.approx(0., abs=1e-12)
    far = pack.ystart["y"]+np.array([1., 0.])                                      # 起点读数偏 1：约 1/(s̄ − f̄)
    g = X.ModelAnswers(pack, pack.wins, pack.times, pred, start={("fine", "y"): far}).start_gap[("fine", "y")]
    want = max(abs(np.linalg.norm(far[:, None]-tr, axis=-1).mean(0)-r["static"].mean(0))/den)
    assert g == pytest.approx(want) and .01 < g < .1
    assert X.ModelAnswers(pack, pack.wins, pack.times, pred).real_gap == {}
    for bad in (dict(real={("native12", "y"): tr}), dict(real={("fine", "y"): tr[:, :2]}), dict(start={("fine", "y"): tr}), dict(start={("fine", "z"): far})):
        with pytest.raises(ValueError, match="real|start"):
            X.ModelAnswers(pack, pack.wins, pack.times, pred, **bad)
    r["static"][:, 1] = fl[:, 1]                                                  # 某个时长分母为 0：差也为 0 记 0，否则 inf（不出 nan）
    assert X.ModelAnswers(pack, pack.wins, pack.times, pred, real={("fine", "y"): tr+fl[..., None]*unit}).real_gap[("fine", "y")] == pytest.approx(0., abs=1e-12)
    bump = fl.copy(); bump[0, 1] += 1e-3
    assert X.ModelAnswers(pack, pack.wins, pack.times, pred, real={("fine", "y"): tr+bump[..., None]*unit}).real_gap[("fine", "y")] == math.inf


# —— 两批窗口（预登记 v1.2 §9）——

def test_reference_only_pack_and_superset_answers():
    world = synth_pack(n=20, qs=("pos", "vel"), seed=3)
    sub, full, rows = split(world, 6)
    assert sub.laws and not full.laws and sub.n == 6 and full.n == 20 and rows.tolist() == list(range(12))
    assert all(np.array_equal(full.ref[k]["adm"], sub.ref[k]["adm"]) for k in sub.ref)
    for fn in (lambda: X.run_cells(full, None, None), lambda: X.check_theta(full)):         # 过档、θ_k 只在定律子集上
        with pytest.raises(ValueError, match="定律子集"):
            fn()
    pred = synth_pred(world, lambda ro, q, T: .3)
    perm = np.random.default_rng(0).permutation(len(world.wins))
    shuffled = {k: v[perm] for k, v in pred.items()}
    with pytest.raises(ValueError, match="窗口"):
        X.ModelAnswers(sub, world.wins[perm], world.times, shuffled)                              # 不说 superset 就要求窗口集合相同
    m_sub = X.ModelAnswers(sub, world.wins[perm], world.times, shuffled, superset=True)
    m_full = X.ModelAnswers(full, world.wins[perm], world.times, shuffled)
    for k in m_full.e:
        assert np.array_equal(m_sub.e[k], m_full.e[k][rows])
    with pytest.raises(ValueError, match="窗口"):
        X.ModelAnswers(sub, world.wins[2:], world.times, {k: v[2:] for k, v in pred.items()}, superset=True)     # 定律子集的窗口缺了
    # 全集的格子和、幅度箱照出；e* 有，θ_k 没有
    st = X.cell_statistics(np.ones((1, 20)), full, "fine_cf", "pos", 1, m_full.e[("fine_cf", "pos")][:, 1])
    assert st["theta"] == {} and st["estar"][0] == pytest.approx(.3)
    assert X.reference_cells(full)["causal|fine_cf|2|pos.floor"].shape == (20,) and X.TrendPlan(full).written
    assert X.cell_estars(full, m_full)["causal|fine_cf|8|vel"] == pytest.approx(.3) and set(X.dimension_scores(full, m_full)) == set(X.DIMENSION_READOUTS)
    r = {k: dict(v) for k, v in world.ref.items()}; del r[("fine_cf", "pos")]
    with pytest.raises(ValueError, match="参照读数或量不同"):
        X.reference_only(sub, world.wins, r, world.truth)
    mixed = {k: dict(v) for k, v in sub.ref.items()}; del mixed[("fine_cf", "pos")]["dir"]
    with pytest.raises(ValueError, match="方向定律"):
        X.ScenePack(sub.wins, sub.times, sub.doses, mixed, sub.truth)


def test_check_overlap():
    """§9.3：定律子集的窗口在两份文件里，定义、真值、感知底和“不动”的格子平均要对得上。"""
    world = synth_pack(n=20, seed=3)
    sub, full, rows = split(world, 6)
    got, rep = X.check_overlap(sub, full)
    assert got.tolist() == rows.tolist() and rep["windows"] == 12 and rep["truth_max"] == 0. and len(rep["cells"]) == 12
    assert all(v == dict(floor=0., static=0.) for v in rep["cells"].values())
    perm = np.random.default_rng(1).permutation(40)                                       # 全集的行序任意

    def shuffled(**change):
        base = dict(wins=world.wins[perm], ref={k: {n: v[perm] for n, v in r.items() if n in ("floor", "static", "m")} for k, r in world.ref.items()},
                    truth={q: v[perm] for q, v in world.truth.items()}, first_diff=world.first_diff[perm], donors=world.donors[perm])
        base.update(change)
        return X.reference_only(sub, **base)
    assert np.array_equal(world.wins[perm][X.check_overlap(sub, shuffled())[0]], sub.wins)
    den = sub.ref[("fine_cf", "y")]["static"].mean(0)-sub.ref[("fine_cf", "y")]["floor"].mean(0)

    def bumped(name, t, frac):                                                              # 全集那份的某个格子在子集窗口上平均偏 frac·(s̄ − f̄)
        ref = {k: {n: v.copy() for n, v in r.items() if n in ("floor", "static", "m")} for k, r in world.ref.items()}
        ref[("fine_cf", "y")][name][rows, t] += frac*den[t]
        return X.reference_only(sub, world.wins, ref, world.truth, world.first_diff, donors=world.donors)
    assert X.check_overlap(sub, bumped("floor", 2, .009))[1]["cells"]["fine_cf|y|4"]["floor"] == pytest.approx(.009)
    for name, word in (("floor", "感知底"), ("static", "不动")):
        with pytest.raises(ValueError, match=word):
            X.check_overlap(sub, bumped(name, 2, .011))
    X.check_overlap(sub, bumped("static", 0, .04), tol=.05)
    t2 = {q: v.copy() for q, v in world.truth.items()}; t2["y"][3, 1, 2, 0] += 1e-8
    with pytest.raises(ValueError, match="真值"):
        X.check_overlap(sub, shuffled(wins=world.wins, ref=world.ref, truth=t2, first_diff=world.first_diff, donors=world.donors))
    t2["y"][3, 1, 2, 0] -= 1e-8; t2["y"][3, 1, 2, 0] += 5e-10
    X.check_overlap(sub, X.reference_only(sub, world.wins, world.ref, t2, world.first_diff, donors=world.donors))
    m2 = {k: {n: v.copy() for n, v in r.items()} for k, r in world.ref.items()}; m2[("fine_cf", "y")]["m"][0, 0] += 1e-6
    with pytest.raises(ValueError, match="运动幅度"):
        X.check_overlap(sub, X.reference_only(sub, world.wins, m2, world.truth))
    d2 = world.donors.copy(); d2[5] += 1
    with pytest.raises(ValueError, match="donors"):
        X.check_overlap(sub, X.reference_only(sub, world.wins, world.ref, world.truth, world.first_diff, donors=d2))
    f2 = world.first_diff.copy(); f2[5] = 3
    with pytest.raises(ValueError, match="first_diff"):
        X.check_overlap(sub, X.reference_only(sub, world.wins, world.ref, world.truth, f2))
    X.check_overlap(sub, X.reference_only(sub, world.wins, world.ref, world.truth))        # 全集没带 donor、first_diff：不比
    keep = np.arange(40) != 4                                                               # 全集少一个子集的窗口
    with pytest.raises(ValueError, match="不在全集里"):
        X.check_overlap(sub, X.reference_only(sub, world.wins[keep], {k: {n: v[keep] for n, v in r.items() if n in ("floor", "static", "m")} for k, r in world.ref.items()},
                                              {q: v[keep] for q, v in world.truth.items()}))
    zero = synth_pack(n=20, seed=3); zr = zero.ref[("fine_cf", "y")]; zr["static"][:, 1] = zr["floor"][:, 1]      # 分母为 0 的格子：平均相同才过
    zs, zf, _ = split(zero, 6)
    X.check_overlap(zs, zf)
    zf.ref[("fine_cf", "y")]["floor"][0, 1] += 1e-6
    with pytest.raises(ValueError, match="感知底"):
        X.check_overlap(zs, zf)


def test_full_set_cells_and_representativeness():
    """§9.2 (i)(ii)、§9.4：准入由定律子集定；全集上分母不是正数的格子不进分析，量程低的照用照列。"""
    adm = lambda ro, q: np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1]], bool)     # noqa: E731  T=2 中档不准入
    world = synth_pack(n=40, seed=8, adm=adm)
    sub, full, rows = split(world, 10)
    w = R.scene_draws({"s": 40})["s"]
    fs = X.full_set_cells(full, w)
    names = sorted(X.cell_name(d, m, T, q) for d, m, r, t, T, q in full.admitted())
    assert fs == dict(cells=names, excluded=[], low_range=[], cells_range_ok=names) and len(names) == 3*3+2 and "accuracy|fine_main|2|y" not in names
    r = full.ref[("fine_cf", "y")]
    r["static"][:, 3] = 1.5*r["floor"][:, 3]                                               # 量程 1/3：(ii)
    one = full.inv == 7                                                                    # 一条轨迹上 s < f，其余 s = f：只抽到它时分母才 < 0…
    r["static"][:, 0] = r["floor"][:, 0]; r["static"][one, 0] += .5                        # …全集上分母 > 0，但抽不到第 7 条的抽样里分母 = 0：(i)
    fs = X.full_set_cells(full, w)
    assert fs["excluded"] == ["causal|fine_cf|1|y"] and fs["low_range"] == ["causal|fine_cf|8|y"]
    assert fs["cells"] == [c for c in names if c != "causal|fine_cf|1|y"] and fs["cells_range_ok"] == [c for c in fs["cells"] if c != "causal|fine_cf|8|y"]
    assert X.full_set_cells(full, np.ones((1, 40)))["excluded"] == []                      # 只看全集时它没问题：必须看登记的每一次抽样
    plan = X.TrendPlan(full, set(fs["cells"]))
    assert plan.Ts == [4, 8] and not plan.written and X.TrendPlan(full).Ts == [1, 4, 8]    # (i) 的时长不进 8.3
    rep = X.representativeness(sub, full, rows)
    assert rep["trajectories"] == dict(full=40, subset=10) and rep["windows"] == dict(full=80, subset=20) and len(rep["cells"]) == 9
    c = rep["cells"]["fine_cf|y|8"]
    assert c["full"]["range"] == pytest.approx(1/3) and c["subset"]["range"] > .5           # 定律子集那份没动
    assert c["subset"]["floor"] == pytest.approx(sub.ref[("fine_cf", "y")]["floor"][:, 3].mean()) and "fine_main|y|2" not in rep["cells"]
    assert rep["m_cf"]["y|4"] == dict(full=float(np.median(r["m"][:, 2])), subset=float(np.median(sub.ref[("fine_cf", "y")]["m"][:, 2])))
    per = world.params[1][::2]
    assert rep["params"] == {"drive": dict(full=pytest.approx(per[:, 0].mean()), subset=pytest.approx(per[:10, 0].mean())),
                             "k": dict(full=pytest.approx(per[:, 1].mean()), subset=pytest.approx(per[:10, 1].mean()))}


def test_scene_pack_validation():
    p = synth_pack(n=3)
    kw = dict(wins=p.wins, times=p.times, doses=p.doses, ref=p.ref, truth=p.truth, first_diff=p.first_diff)
    for bad in (dict(wins=np.vstack([p.wins[:-1], p.wins[:1]])), dict(doses=(.15, .05, .3, .5)), dict(times=(2, 1, 4, 8)),
                dict(first_diff=np.zeros(3, int)), dict(truth={"y": p.truth["y"][:, :1]})):
        with pytest.raises(ValueError):
            X.ScenePack(**{**kw, **bad})
    r = {k: dict(v) for k, v in p.ref.items()}; r[("fine_cf", "y")]["dir"] = r[("fine_cf", "y")]["dir"][:, :, :-1]
    with pytest.raises(ValueError, match="形状"):
        X.ScenePack(**{**kw, "ref": r})
    r = {k: dict(v) for k, v in p.ref.items()}; r[("fine_cf", "y")]["m"] = r[("fine_cf", "y")]["m"].copy(); r[("fine_cf", "y")]["m"][0, 0] = np.inf
    with pytest.raises(ValueError, match="无效"):
        X.ScenePack(**{**kw, "ref": r})
    for bad in (np.nan, 2., -1):                                                  # 准入不能是 NaN（astype(bool) 会当成 True）或 0/1 以外的数
        r = {k: dict(v) for k, v in p.ref.items()}; a = r[("fine_cf", "y")]["adm"].astype(np.float64); a[1, 1] = bad; r[("fine_cf", "y")]["adm"] = a
        with pytest.raises(ValueError, match="adm"):
            X.ScenePack(**{**kw, "ref": r})
    r = {k: dict(v) for k, v in p.ref.items()}; a = np.ones((4, 3)); a[1, 1] = 0; r[("fine_cf", "y")]["adm"] = a
    got = X.ScenePack(**{**kw, "ref": r}).ref[("fine_cf", "y")]["adm"]
    assert got.dtype == bool and not got[1, 1] and got.sum() == 11
    r = {k: dict(v) for k, v in p.ref.items()}; r[("fine_cf", "y")]["theta_ci"] = np.zeros((4, 3))
    with pytest.raises(ValueError, match="theta_ci"):
        X.ScenePack(**{**kw, "ref": r})


def with_ci(pack, w):
    """照验卷报告的写法补上 θ_k 的全集值和重采样的 2.5、97.5 分位。"""
    for (ro, q), r in pack.ref.items():
        ci = np.full((len(pack.times), 3, 2), np.nan); r["theta"] = r["theta"].copy()
        for t in range(len(pack.times)):
            st = X.cell_statistics(w, pack, ro, q, t)
            for k, name in enumerate(X.TIER_NAMES):
                ci[t, k] = np.nanpercentile(st["theta"][name][1:], [2.5, 97.5]); r["theta"][t, k] = st["theta"][name][0]
        r["theta_ci"] = ci
    return pack


def test_check_theta_point_and_interval():
    """全集的 θ_k 只看总和；窗口错位但总和不变时要靠重采样区间发现（Codex PEXAM7 P2-3）。"""
    pack = synth_pack(n=30, noise=.3, seed=5)
    w = X.cluster_counts(pack.n, 200)
    assert X.check_theta(with_ci(pack, w)) == 0                                   # 不给抽样计数：只核全集
    n_adm = sum(int(r["adm"].sum()) for r in pack.ref.values())
    assert X.check_theta(pack, w) == n_adm == 36
    r = pack.ref[("fine_cf", "y")]
    keep = {n: r[n].copy() for n in ("dir", "d")}
    perm = np.random.default_rng(0).permutation(len(pack.wins))
    r["dir"] = r["dir"][:, :, perm]                                               # 定律误差在窗口间错位：每格的总和不变
    X.check_theta(pack)
    with pytest.raises(ValueError, match="重采样区间"):
        X.check_theta(pack, w)
    r["dir"] = keep["dir"]
    with pytest.raises(ValueError, match="重采样区间"):                             # 抽样次数和报告不同
        X.check_theta(pack, X.cluster_counts(pack.n, 150))
    r["theta"] = r["theta"]*1.01
    with pytest.raises(ValueError, match="重算的 θ ="):
        X.check_theta(pack)
    r["theta"] = r["theta"]/1.01
    r["adm"][2, 0] = False; r["theta_ci"][2, 0] = np.nan                          # 不准入的档不核
    assert X.check_theta(pack, w) == 35


def test_trend_counts_table():
    """补注四第 24 条：与模型无关的计数表。"""
    fd = np.array([0, 3]*40)
    pack = synth_pack(n=40, first_diff=fd, starts=2, seed=4)
    plan = X.TrendPlan(pack)
    w = R.scene_draws({"s": pack.n})["s"]
    c = plan.counts(w)["y"]
    assert set(c) == {"strata", "support", "amplitude", "natural"} and set(c["strata"]) == {"all", "from_start", "nat1", "nat2", "nat3"}
    r = pack.ref[("fine_cf", "y")]; b = plan.bins["y"]
    for j, T in enumerate(TIMES):
        e = c["strata"]["all"][str(T)]
        assert e["windows"] == np.bincount(b[:, j], minlength=8).tolist() and sum(e["windows"]) == 80
        assert e["trajectories"] == [len(set(pack.wins[b[:, j] == i, 0].tolist())) for i in range(8)]
        assert c["strata"]["from_start"][str(T)]["windows"] == np.bincount(b[::2, j], minlength=8).tolist()
        assert c["strata"]["from_start"][str(T)]["trajectories"] == c["strata"]["from_start"][str(T)]["windows"]      # 每条轨迹一个窗口
        assert c["amplitude"][str(T)] == {str(p): float(np.percentile(r["m"][:, j], p)) for p in (10, 25, 50, 75, 90)}
        assert c["natural"][str(T)]["50"] == float(np.median(pack.ref[("fine_main", "y")]["m"][:, j]))
    assert any(t < n for T in TIMES for t, n in zip(c["strata"]["all"][str(T)]["trajectories"], c["strata"]["all"][str(T)]["windows"]))
    # 支撑箱：80 个窗口分 8 箱，每箱每个时长约 10 个 < 20 → 没有；量程 (s − f)/s 都 ≥ 0.5
    assert c["support"]["all"] == dict(full_set=[], stable=[], judgeable=False)
    big = synth_pack(n=400, first_diff=np.array([0, 3]*400), seed=6)
    pb = X.TrendPlan(big); wb = R.scene_draws({"s": big.n})["s"]
    cb = pb.counts(wb)["y"]
    cnt = np.array([np.bincount(pb.bins["y"][:, j], minlength=8) for j in range(4)])
    want = np.flatnonzero((cnt >= 20).all(0)).tolist()
    assert cb["support"]["all"]["full_set"] == want and len(want) >= 6 and cb["support"]["all"]["stable"] == want and cb["support"]["all"]["judgeable"] is True
    assert pb.counts()["y"]["support"]["all"] == dict(full_set=want, stable=None, judgeable=None)
    # 量程不够的箱不算：把最低一箱的“不看动作”压到感知底的 1.5 倍（量程 1/3）
    rb = big.ref[("fine_cf", "y")]
    low = pb.bins["y"] == want[0]
    rb["static"][:, :][low] = 1.5*rb["floor"][low]
    assert X.TrendPlan(big).counts(wb)["y"]["support"]["all"]["full_set"] == want[1:]
    # 稳定性条件（补注二第 2 条）：最高一箱每个时长 60 个窗口，但只落在 3 条轨迹上，登记的抽样里有抽不到这 3 条的 → 全集够数，稳定性不过
    few = synth_pack(n=24, starts=20, seed=7)
    m = few.ref[("fine_cf", "y")]["m"]; m[:] = np.random.default_rng(1).uniform(.2, 1., m.shape); m[few.inv < 3] = 50.
    pf = X.TrendPlan(few); wf = R.scene_draws({"s": 24})["s"]
    sf = pf.counts(wf)["y"]["support"]["all"]
    assert pf.counts(wf)["y"]["strata"]["all"]["4"]["windows"][7] == 60 and pf.counts(wf)["y"]["strata"]["all"]["4"]["trajectories"][7] == 3
    assert 7 in sf["full_set"] and sf["stable"] == [i for i in sf["full_set"] if i != 7] and len(sf["stable"]) >= 5
    assert X.TrendPlan(synth_pack(readouts=("fine_main", "coarse_main"))).counts() == {}


# —— 命令行：落盘后判分工具能原样读 ——

SUB = 30                                                           # 定律子集：前 30 条轨迹


def _save_scene(path, pack):
    z = dict(wins=pack.wins, times=pack.times, first_diff=pack.first_diff, donors=pack.donors, win_param_names=np.array(pack.params[0]),
             win_params=pack.params[1], **pack.meta)
    if pack.laws:
        z["doses"] = pack.doses
    for (ro, q), r in pack.ref.items():
        z.update({f"{ro}|{q}.{n}": v for n, v in r.items() if pack.laws or n in ("floor", "static", "m")})
    z.update({f"truth|{q}": v for q, v in pack.truth.items()})
    np.savez(path, **z)


def write_scene(folder, world, k=SUB, full=True):
    """world：带定律的“全世界”。写定律子集 scene.npz（前 k 条轨迹）和全集 scene_full.npz。→ (sub, full, rows)。"""
    d = folder / "windows"; d.mkdir(parents=True, exist_ok=True)
    sub, fl, rows = split(world, k)
    _save_scene(d / "scene.npz", sub)
    if full:
        _save_scene(d / "scene_full.npz", fl)
    return sub, fl, rows


def write_run(folder, world, arm, seed, estar, perm=None, real=1., start=0., drop=(), **meta):
    """对全集的全部窗口作答；.real = 真值 + real × 感知底，.start = 起点读数 + start。"""
    pred = synth_pred(world, estar, seed=seed)
    perm = np.arange(len(world.wins)) if perm is None else perm
    z = {f"{g}|{q}.pred": v[perm] for (g, q), v in pred.items()}
    for (g, q) in pred:
        if g != "stepwise":
            tr = world.truth[q][:, 0]; unit = np.zeros(tr.shape); unit[..., 1] = 1.
            z[f"{g}|{q}.real"] = (tr+real*world.ref[(f"{g}_main", q)]["floor"][..., None]*unit)[perm]
            z[f"{g}|{q}.start"] = (world.ystart[q]+start)[perm]
    for k in drop:
        del z[k]
    np.savez(folder / "windows" / f"{arm}_seed{seed}.npz", wins=world.wins[perm], times=world.times, **z, **{**world.meta, "answers_sha256": "ff", **meta})


LEVEL = {"A1": .05, "A2": .15, "A3": .5, "A4": .4, "A5": .5, "A6": .6}
TOOL = str(ROOT / "tools/physics_exam_dwad/pexam7_inputs.py")


def test_cli_writes_what_the_judge_reads(tmp_path):
    root = tmp_path / "exam"
    worlds = {DWS: synth_pack(n=100, seed=1, start=True), PES: synth_pack(n=100, qs=("pos", "vel"), seed=2, first_diff=np.array([0, 2]*100), start=True)}
    packs = {}
    for world in worlds.values():                              # 补注七第 30 条 (c)：出处齐全、各方相同，判分才出判定
        world.meta.update(evaluation_source_sha256=json.dumps({"tools/x.py": "e1"}), tool_sha256="v1")
    code = dict(train_delivery_manifest_sha256="m1", eval_delivery_manifest_sha256="m1", train_consumer_sha256=json.dumps({"src/a.py": "c1"}))

    def estar(arm, s):                                         # 对照的 Q-cf 优势差距随时长扩大；A3 在单摆的 Q-cf 过不了中档
        return lambda ro, q, T: (LEVEL[arm]+(.02*math.log2(T) if arm != "A1" and ro == "fine_cf" else 0)
                                 + (.3 if (arm, s, ro) == ("A3", PES, "fine_cf") else 0))
    for s, world in worlds.items():
        packs[s] = write_scene(root / "ID" / s, world)
        for arm in LEVEL:
            if arm in ("A5", "A6") and s != DWS:
                continue
            for seed in (1703, 1704, 1705)+((1706,) if (arm, s) == ("A3", DWS) else ()):
                write_run(root / "ID" / s, world, arm, seed, estar(arm, s), perm=np.random.default_rng(seed).permutation(200), checkpoint=f"ckpt/{arm}/{seed}", **code)
    (root / "ID" / "expected.json").write_text(json.dumps({arm: ["double_well"]+([] if arm in ("A5", "A6") else [PES]) for arm in LEVEL}))
    tool = lambda name: str(ROOT / "tools/physics_exam_dwad" / name)        # noqa: E731
    subprocess.run([sys.executable, "-I", TOOL, "--root", str(root), "--draws", "200"], check=True, capture_output=True)
    # —— 定律子集（30 条）：绝对档位 ——
    ab = json.loads((root / "ID" / "absolute.json").read_text(encoding="utf-8"))
    assert set(ab) == set(LEVEL) and set(ab["A3"][DWS]) == {"1703", "1704", "1705", "1706"} and set(ab["A5"]) == {DWS}
    assert .05 < TH["light"] < .15 < TH["medium"] < .5 < .56 < TH["heavy"] < .8
    assert ab["A1"][DWS]["1703"]["causal"] == {k: dict(p=0., n_cells=4, all_cells_pass=True, verdict="pass", holm=True, family=FAM) for k in X.TIER_NAMES}
    assert [ab["A2"][PES]["1705"]["accuracy"][k]["verdict"] for k in X.TIER_NAMES] == ["fail", "pass", "pass"]
    assert ab["A2"][PES]["1705"]["accuracy"]["medium"]["n_cells"] == 8                                 # 位置、速度各 4 个时长
    assert [ab["A3"][DWS]["1705"]["causal"][k]["verdict"] for k in X.TIER_NAMES] == ["fail", "fail", "pass"]
    assert [(ab["A3"][DWS]["1706"]["causal"][k]["verdict"], ab["A3"][DWS]["1706"]["causal"][k]["p"]) for k in X.TIER_NAMES] == [(None, 1.), (None, 1.), (None, 0.)]
    assert ab["A1"][PES]["1704"]["mechanism"]["medium"]["n_cells"] == 0 and set(ab["A1"][PES]["1704"]) == set(pt.DIMENSIONS)
    at = json.loads((root / "ID" / PES / "admission_tiers.json").read_text())
    assert at == X.admission_by_tier(packs[PES][0]) and len(at["light"]["causal"]) == 8 and at["heavy"]["mechanism"] == []
    assert [ab["A3"][PES]["1703"]["causal"][k]["verdict"] for k in X.TIER_NAMES] == ["fail", "fail", "fail"]
    det = json.loads((root / "ID" / "absolute_detail.json").read_text(encoding="utf-8"))
    assert det["resampling"] == dict(kind="trajectory-cluster bootstrap as pexam3_score.boots", seed=20261215, draws=200) and "law subset" in det["windows"]
    run = det["runs"][f"A1/{DWS}/seed1704"]
    assert run["notes"]["checkpoint"] == "ckpt/A1/1704" and run["trajectories"] == 30 and run["windows"] == 60 and run["judged_on"].startswith("law subset: 30 test")
    assert run["full_set"] == dict(trajectories=100, windows=200) and run["dimension_scores_full_set"]["accuracy"] == pytest.approx(.05)
    assert run["estar_full_set"].keys() == run["estar_law_subset"].keys() and len(run["estar_full_set"]) == 8        # 两项核心指标并排报（§9.4）
    assert run["estar_full_set"]["causal|fine_cf|4|y"] == pytest.approx(.05) == run["estar_law_subset"]["causal|fine_cf|4|y"]
    assert run["feature_check"]["on"] == "full set" and max(list(run["feature_check"]["real"].values())+list(run["feature_check"]["start"].values())) < 1e-9
    assert run["cells"]["medium"]["causal"][0]["theta"] == pytest.approx(TH["medium"])
    # —— 全集（100 条）：逐轨迹和、幅度箱、计数表 ——
    sub, full, rows = packs[PES]
    ref = np.load(root / "ID" / PES / "reference.npz"); a1 = np.load(root / "ID" / PES / "A1_seed1703.npz")
    assert ref["ids"].tolist() == full.ids.tolist() and len(ref["ids"]) == 100 and a1["ids"].tolist() == full.ids.tolist()
    assert np.allclose(ref["causal|fine_cf|4|pos.floor"], full.tsum(full.ref[("fine_cf", "pos")]["floor"][:, 2])) and a1["trend|all|4|pos.err"].shape == (100, 8)
    tb = json.loads((root / "ID" / PES / "trend_bins.json").read_text(encoding="utf-8"))
    assert tb["Ts"] == [1, 2, 4, 8] and tb["first_difference"]["4"]["counts"] == {"0": 100, "1": 0, "2": 100, "3": 0} and "from_start" in tb["windows"]
    assert tb["windows_set"] == "full" and tb["edges"]["pos"] == np.quantile(worlds[PES].ref[("fine_cf", "pos")]["m"].ravel(), np.arange(1, 8)/8).tolist()
    assert json.loads((root / "ID" / DWS / "admitted.json").read_text()) == X.admitted_cells(packs[DWS][1])
    fs = json.loads((root / "ID" / DWS / "full_set_cells.json").read_text())
    assert fs["cells"] == fs["cells_range_ok"] == X.admitted_cells(packs[DWS][1]) and fs["excluded"] == fs["low_range"] == [] and fs["law_subset_trajectories"] == 30
    tc = json.loads((root / "ID" / PES / "trend_counts.json").read_text(encoding="utf-8"))
    jw = R.scene_draws({s: 100 for s in packs})[PES]
    assert tc["quantities"] == json.loads(json.dumps(X.TrendPlan(full).counts(jw))) and tc["Ts"] == [1, 2, 4, 8] and tc["windows"] == 200
    assert tc["thresholds"] == dict(min_windows=20, min_range=.5, min_bins=2, min_horizons=3)
    ov = json.loads((root / "ID" / PES / "overlap_check.json").read_text())
    assert ov["windows"] == 60 and ov["truth_max"] == 0. and len(ov["cells"]) == 6*4
    sr = json.loads((root / "ID" / PES / "subset_representativeness.json").read_text())
    assert sr == json.loads(json.dumps(dict(scene=PES, table="ID", **X.representativeness(sub, full, rows)))) and sr["trajectories"] == dict(full=100, subset=30)
    # —— 判分工具原样读 ——
    (root / "r_col.json").write_text(json.dumps({s: {arm: {str(sd): .5 for sd in v} for arm, v in ab.items() if s in v for v in [ab[arm][s]]} for s in packs}))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-I", tool("pexam6_judge.py"), "--root", str(root), "--output", str(out), "--version", "min"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    j = json.loads((out / "exam_relative_judgement.json").read_text(encoding="utf-8"))
    t = j["tables"]["ID"]
    assert j["inputs"]["r_col"] is True and j["inputs"]["absolute"] == ["ID"] and t["problems"] == [] and t["trajectories"] == {DWS: 100, PES: 100}
    assert t["A1-A3"]["accuracy"]["verdict"] == "win" and t["A1-A3"]["causal"]["verdict"] == "win"
    assert t["A1-A3"]["accuracy"]["merged"] == pytest.approx(.45)                                       # 判分工具从落盘的和里读回目标 e*
    su = t["summary"]["A3"]
    assert su["case"] == "a" and su["co_report"]["A3"]["causal"]["scenes"] == {DWS: "只过重档", PES: "一档都没过"} and su["co_report"]["A1"]["causal"]["passed_medium"] == "2/2"
    f = t["trend"]["family"]["A1-A3"]
    assert f["judgeable"] and f["scenes"] == [DWS, PES] and f["verdict_tau_m"] == "widen" and f["tau_m"]["merged"] == pytest.approx(.02, rel=1e-6)
    assert set(f["per_scene"][PES]["support"]) == {"pos", "vel"} and all(len(v) >= 2 for v in f["per_scene"][PES]["support"].values())
    assert f["per_scene"][PES]["support"] == {q: v["support"]["all"]["stable"] for q, v in tc["quantities"].items()}      # 计数表的支撑箱 = 判分工具用的
    assert set(t["trend"]["strata"]) == {"from_start", "nat1", "nat2", "nat3"}
    # 三分位层每个时长约 67 个窗口，分到 8 箱后不到每箱 20 个：判分工具照规则记不能判（正式 400 个窗口时每层每箱约 17 个，同样不够）
    assert t["trend"]["strata"]["nat2"]["A1-A3"]["judgeable"] is False


def test_cli_two_window_sets(tmp_path):
    """预登记 §9：没有全集参照时只出定律子集的结论；重合窗口对不上、读卷器不同不出任何东西；全集撤掉后旧的全集输出不留。"""
    root = tmp_path / "exam"; sd = root / "ID" / DWS
    world = synth_pack(n=40, seed=1, start=True)
    cmd = [sys.executable, "-I", TOOL, "--root", str(root), "--draws", "50"]
    write_scene(sd, world, k=10, full=False)
    (root / "ID" / "expected.json").write_text(json.dumps({"A1": [DWS]}))
    write_run(sd, world, "A1", 1703, lambda ro, q, T: .05, answers_sha256="aa")            # 没有全集时答卷绑定定律子集那份
    r = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "no scene_full.npz" in r.stdout and not (sd / "reference.npz").exists() and not (sd / "A1_seed1703.npz").exists()
    ab = json.loads((root / "ID" / "absolute.json").read_text(encoding="utf-8"))
    assert ab["A1"][DWS]["1703"]["causal"]["medium"]["verdict"] == "pass" and (sd / "admission_tiers.json").exists()
    det = json.loads((root / "ID" / "absolute_detail.json").read_text(encoding="utf-8"))["runs"][f"A1/{DWS}/seed1703"]
    assert det["feature_check"]["on"] == "law subset" and "estar_full_set" not in det and det["trajectories"] == 10
    sub, full, rows = write_scene(sd, world, k=10)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "answers_sha256" in r.stderr                                  # 有全集时答卷要绑定全集那份
    write_run(sd, world, "A1", 1703, lambda ro, q, T: .05)
    subprocess.run(cmd, check=True, capture_output=True)
    assert np.load(sd / "reference.npz")["ids"].tolist() == full.ids.tolist() and np.load(sd / "A1_seed1703.npz")["accuracy|fine_main|1|y.err"].shape == (40,)
    for f in (sd / "reference.npz", sd / "A1_seed1703.npz", sd / "admitted.json"):
        f.unlink()
    # 重合窗口核对不过：什么都不写
    bad = synth_pack(n=40, seed=1, start=True); bad.ref[("fine_cf", "y")]["floor"][rows, 1] *= 1.2
    _save_scene(sd / "windows" / "scene_full.npz", split(bad, 10)[1]); _save_scene(sd / "windows" / "scene.npz", sub)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "重合窗口核对" in r.stderr and not (sd / "reference.npz").exists()
    assert subprocess.run(cmd+["--tol", "0.5"], capture_output=True).returncode == 0
    full.meta["reader_sha256|fine|y"] = "other"
    _save_scene(sd / "windows" / "scene_full.npz", full)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "other readers" in r.stderr
    (sd / "windows" / "scene_full.npz").unlink()                                              # 全集撤掉：旧的全集输出要清
    write_run(sd, world, "A1", 1703, lambda ro, q, T: .05, answers_sha256="aa")
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "stale outputs" in r.stderr and "reference.npz" in r.stderr
    subprocess.run(cmd+["--prune"], check=True, capture_output=True)
    assert not (sd / "reference.npz").exists() and not (sd / "A1_seed1703.npz").exists() and not (sd / "trend_counts.json").exists() and (sd / "admission_tiers.json").exists()


def test_cli_full_set_cells_exclusion(tmp_path):
    """§9.2 (i)：全集上分母在某次登记抽样里不是正数的准入格子不进 admitted.json、不进 8.3 的时长；(ii) 的格子照用、另列。绝对档位不受影响。"""
    root = tmp_path / "exam"; sd = root / "ID" / DWS
    world = synth_pack(n=40, seed=8, start=True)
    r = world.ref[("fine_cf", "y")]; out = world.inv >= 2      # 只动定律子集（这里 2 条）以外的窗口，重合核对照过；抽不到这 2 条的抽样里分母 = 0
    r["static"][out, 0] = r["floor"][out, 0]
    r["static"][out, 3] = 1.2*r["floor"][out, 3]
    sub, full, _ = write_scene(sd, world, k=2)
    (root / "ID" / "expected.json").write_text(json.dumps({"A1": [DWS]}))
    write_run(sd, world, "A1", 1703, lambda ro, q, T: .05)
    subprocess.run([sys.executable, "-I", TOOL, "--root", str(root), "--draws", "50"], check=True, capture_output=True)
    fs = json.loads((sd / "full_set_cells.json").read_text())
    assert fs["excluded"] == ["causal|fine_cf|1|y"] and fs["low_range"] == ["causal|fine_cf|8|y"] and len(fs["cells"]) == 14 and len(fs["cells_range_ok"]) == 13
    assert json.loads((sd / "admitted.json").read_text()) == fs["cells"]
    tb = json.loads((sd / "trend_bins.json").read_text(encoding="utf-8"))
    assert tb["Ts"] == [2, 4, 8] and "trend|all|1|y.floor" not in np.load(sd / "reference.npz").files
    ab = json.loads((root / "ID" / "absolute.json").read_text(encoding="utf-8"))
    assert ab["A1"][DWS]["1703"]["causal"]["medium"]["n_cells"] == 4 and len(json.loads((sd / "admission_tiers.json").read_text())["medium"]["causal"]) == 4


def test_cli_expected_scenes_and_stale_outputs(tmp_path):
    """Codex PEXAM7 P1-2、P1-3：族按任务清单，不从答卷反推；源答卷没了的旧输出不留给判分工具。"""
    root = tmp_path / "exam"
    worlds = {DWS: synth_pack(n=16, seed=1, start=True), PES: synth_pack(n=16, seed=2, start=True)}
    for s, world in worlds.items():
        write_scene(root / "ID" / s, world, k=8)
    write_run(root / "ID" / DWS, worlds[DWS], "A3", 1703, lambda ro, q, T: .05)
    write_run(root / "ID" / DWS, worlds[DWS], "A5", 1703, lambda ro, q, T: .05)
    cmd = [sys.executable, "-I", TOOL, "--root", str(root), "--draws", "50"]
    r = subprocess.run(cmd, capture_output=True)
    assert r.returncode != 0 and b"expected.json is missing" in r.stderr
    ex = root / "ID" / "expected.json"
    ex.write_text(json.dumps({"A3": ["double_well", "pendulum"], "A5": [DWS]}))
    subprocess.run(cmd, check=True, capture_output=True)
    ab = json.loads((root / "ID" / "absolute.json").read_text(encoding="utf-8"))
    e = ab["A3"][DWS]["1703"]["causal"]["medium"]                              # 单摆整场景没到：不出结论，原料照给
    assert e["verdict"] is None and e["p"] == 0. and e["n_cells"] == 4 and PES in e["family"]
    assert ab["A5"][DWS]["1703"]["causal"]["medium"]["verdict"] == "pass" and (root / "ID" / PES / "reference.npz").exists()
    write_run(root / "ID" / PES, worlds[PES], "A3", 1703, lambda ro, q, T: .05)
    subprocess.run(cmd, check=True, capture_output=True)
    assert json.loads((root / "ID" / "absolute.json").read_text(encoding="utf-8"))["A3"][DWS]["1703"]["causal"]["medium"]["verdict"] == "pass"
    for bad in ({"A3": ["double_well"], "A5": [DWS]}, {"A3": ["double_well", "pendulum"]}, {"A3": ["double_well", "cartpole"], "A5": [DWS]}):
        ex.write_text(json.dumps(bad))                                         # 答卷不在清单里；清单里的场景没有场景文件
        assert subprocess.run(cmd, capture_output=True).returncode != 0
    ex.write_text(json.dumps({"A3": ["double_well", "pendulum"], "A5": [DWS]}))
    (root / "ID" / PES / "windows" / "A3_seed1703.npz").unlink()               # 撤回一份答卷：旧输出还在
    r = subprocess.run(cmd, capture_output=True)
    assert r.returncode != 0 and b"stale outputs" in r.stderr and (root / "ID" / PES / "A3_seed1703.npz").exists()
    subprocess.run(cmd+["--prune"], check=True, capture_output=True)
    assert not (root / "ID" / PES / "A3_seed1703.npz").exists() and (root / "ID" / DWS / "A3_seed1703.npz").exists()
    assert (root / "ID" / PES / "reference.npz").exists()                      # 全集参照还在：与模型无关的输出照留
    assert json.loads((root / "ID" / "absolute.json").read_text(encoding="utf-8"))["A3"][DWS]["1703"]["causal"]["medium"]["verdict"] is None


def test_cli_cross_checks_theta_intervals(tmp_path):
    root = tmp_path / "exam"
    world = synth_pack(n=40, noise=.3, seed=5, start=True)
    sub, full, _ = split(world, 30)
    with_ci(sub, X.cluster_counts(30, 60))
    d = root / "ID" / DWS / "windows"; d.mkdir(parents=True)
    _save_scene(d / "scene.npz", sub); _save_scene(d / "scene_full.npz", full)
    with np.load(d / "scene.npz") as z:
        dd = {k: z[k] for k in z.files}
    np.savez(d / "scene.npz", reps=60, **dd)
    (root / "ID" / "expected.json").write_text(json.dumps({"A1": [DWS]}))
    cmd = [sys.executable, "-I", TOOL, "--root", str(root)]
    r = subprocess.run(cmd+["--draws", "60"], check=True, capture_output=True, text=True)
    assert "theta_k intervals cross-checked 36" in r.stdout
    r = subprocess.run(cmd+["--draws", "50"], check=True, capture_output=True, text=True)
    assert "cross-checked 0" in r.stdout and "not cross-checked" in r.stdout
    dd["fine_cf|y.dir"] = dd["fine_cf|y.dir"][:, :, np.random.default_rng(0).permutation(60)]
    np.savez(d / "scene.npz", reps=60, **dd)
    r = subprocess.run(cmd+["--draws", "60"], capture_output=True)
    assert r.returncode != 0 and "重采样区间".encode() in r.stderr


def test_cli_refuses_other_reader_or_answers(tmp_path):
    root = tmp_path / "exam"; sd = root / "ID" / DWS
    world = synth_pack(n=12, start=True)
    write_scene(sd, world, k=6)
    (root / "ID" / "expected.json").write_text(json.dumps({"A1": [DWS]}))
    cmd = [sys.executable, "-I", TOOL, "--root", str(root), "--draws", "10"]
    for bad in ({"reader_sha256|fine|y": "zz"}, {"answers_sha256": "zz"}, {"answers_sha256": "aa"}, {"reader_sha256|coarse|y": "zz"}):
        write_run(sd, world, "A1", 1703, lambda ro, q, T: .1, **bad)
        r = subprocess.run(cmd, capture_output=True)
        assert r.returncode != 0 and b"another reader" in r.stderr
    # 特征核对（§9.3）：.real、.start 必须交，而且和场景文件的感知底、“不动”对得上（默认容差：分母的 1%）
    for drop in (("fine|y.real",), ("coarse|y.start",)):
        write_run(sd, world, "A1", 1703, lambda ro, q, T: .1, drop=drop)
        r = subprocess.run(cmd, capture_output=True)
        assert r.returncode != 0 and b"feature check" in r.stderr
    for kw in (dict(real=1.3), dict(start=1.)):
        write_run(sd, world, "A1", 1703, lambda ro, q, T: .1, **kw)
        r = subprocess.run(cmd, capture_output=True)
        assert r.returncode != 0 and b"perception floor / static" in r.stderr
        subprocess.run(cmd+["--tol", "0.2"], check=True, capture_output=True)
    write_run(sd, world, "A1", 1703, lambda ro, q, T: .1)
    subprocess.run(cmd, check=True, capture_output=True)
    det = json.loads((root / "ID" / "absolute_detail.json").read_text(encoding="utf-8"))
    fc = det["runs"][f"A1/{DWS}/seed1703"]["feature_check"]
    assert fc["real"] == {"fine|y": pytest.approx(0., abs=1e-9), "coarse|y": pytest.approx(0., abs=1e-9)} and set(fc["start"]) == {"fine|y", "coarse|y"}
    assert subprocess.run(cmd[:3]+["--root", str(tmp_path)], capture_output=True).returncode != 0      # 没有场景文件


def test_export_dwad_synthetic_end_to_end():
    """验卷答卷 → 场景文件 → 落盘：重算的 θ_k、准入和手算一致（tools/physics_exam_dwad/check_export7.py）。"""
    r = subprocess.run([sys.executable, str(ROOT / "tools/physics_exam_dwad/check_export7.py")], capture_output=True, text=True)
    assert r.returncode == 0 and "check_export7 OK" in r.stdout, r.stdout+r.stderr


def test_cli_provenance_is_copied_not_invented(tmp_path):
    """预登记补注七第 30 条 (c)：答卷和场景文件登记的出处原样抄进 provenance.json，没登记的记 null，不替它补。"""
    import hashlib
    root = tmp_path / "exam"; folder = root / "stage1-s0-exam" / DWS
    world = synth_pack(n=100, seed=1, start=True)
    write_scene(folder, world)
    src = json.dumps({"src/po_jepa/runtime/evaluation.py": "ab"})
    write_run(folder, world, "A1", 1703, lambda ro, q, T: .05, evaluation_source_sha256=src, tool_sha256="t1", train_delivery_manifest_sha256="m1",
              eval_delivery_manifest_sha256="m1", train_consumer_sha256=json.dumps({"a.py": "c"}))
    write_run(folder, world, "A6", 1703, lambda ro, q, T: .6)
    (root / "stage1-s0-exam" / "expected.json").write_text(json.dumps({"A1": [DWS], "A6": [DWS]}))
    r = subprocess.run([sys.executable, TOOL, "--root", str(root), "--draws", "200", "--tol", "100"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    p = json.loads((root / "stage1-s0-exam" / "provenance.json").read_text())
    a1 = p["runs"][f"A1/{DWS}/seed1703"]
    assert a1["evaluation_source_sha256"] == json.loads(src) and a1["tool_sha256"] == "t1" and a1["train_consumer_sha256"] == {"a.py": "c"}
    assert a1["train_delivery_manifest_sha256"] == a1["eval_delivery_manifest_sha256"] == "m1"
    assert a1["file_sha256"] == hashlib.sha256((folder / "windows" / "A1_seed1703.npz").read_bytes()).hexdigest()
    a6 = p["runs"][f"A6/{DWS}/seed1703"]
    assert all(a6[k] is None for k in ("evaluation_source_sha256", "tool_sha256", "train_delivery_manifest_sha256",
                                       "eval_delivery_manifest_sha256", "train_consumer_sha256")) and a6["file_sha256"] != a1["file_sha256"]
    assert set(p["reference"]) == set(p["law_subset"]) == {DWS}
    assert p["reference"][DWS]["file_sha256"] == hashlib.sha256((folder / "windows" / "scene_full.npz").read_bytes()).hexdigest()
    assert p["law_subset"][DWS]["file_sha256"] != p["reference"][DWS]["file_sha256"] and p["reference"][DWS]["tool_sha256"] is None
    tool = p["score_inputs"]["tool_sha256"]
    assert tool["tools/physics_exam_dwad/pexam7_inputs.py"] == hashlib.sha256(Path(TOOL).read_bytes()).hexdigest() and len(tool) == 4

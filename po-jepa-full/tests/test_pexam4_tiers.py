"""PEXAM4：物理考卷规格 §12（2026-12-16 第二次更正：及格线按物理后果分档、分项主表）的纯数值部分测试。
规格：unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §12。"""
import math

import numpy as np

from po_jepa import physics_exam_tiers as pt


def test_tier_values_are_the_registered_ones():
    """§12.2：轻 0.05、中 0.15（主及格线）、重 0.30；至少 8 个方向够得着；无定义比例上限 5%。"""
    assert pt.TIERS == (("light", .05), ("medium", .15), ("heavy", .30))
    assert pt.MAIN_TIER == "medium" and pt.MIN_REACH == 8 and pt.MAX_UNDEFINED == .05 and pt.ALPHA == .05
    assert pt.DIMENSIONS == ("accuracy", "causal", "temporal", "spatial", "mechanism")


def test_consequences_main_and_cf():
    """§12.1：Q-main d = ‖y^ℓ − y‖、m = ‖y − y_s‖；Q-cf d = ‖Δ^ℓ − Δ‖、m = ‖Δ‖。"""
    true = np.array([[[3., 4.]]])                          # [W=1, NT=1, 2]
    start = np.array([[0., 0.]])
    law = np.array([[[[3., 4.]], [[6., 8.]]]])             # [W, L=2, NT, 2]
    d, m = pt.consequences(law, true, start, "main")
    assert d.shape == (1, 2, 1) and np.allclose(d[0, :, 0], [0., 5.]) and np.allclose(m, [[5.]])
    t2 = np.array([[[[0., 0.]], [[1., 0.]]]])              # [W, 2, NT, 2]: Δ = (1, 0)
    l2 = np.zeros((1, 2, 2, 1, 2)); l2[0, 1, 1, 0] = [1., 2.]; l2[0, 1, 0, 0] = [1., 0.]
    d, m = pt.consequences(l2, t2, None, "cf")
    assert np.allclose(d[0, :, 0], [0., 2.]) and np.allclose(m, [[1.]])


def test_relative_consequence_is_ratio_of_sums():
    """§12.1：D = Σ d / Σ m，不是逐窗口比值的平均；重采样下标可以重复。"""
    d = np.array([1., 1.]); m = np.array([10., .01])
    assert math.isclose(pt.relative_consequence(d, m), 2/10.01)
    assert math.isclose(pt.relative_consequence(d, m, [0, 0]), .1)
    assert math.isnan(pt.relative_consequence(d, np.zeros(2)))


def test_interpolation_first_crossing_and_unreachable():
    """§12.2：前面补 (0, 0)；第一个 D_a < r ≤ D_b 的点对上线性插值；50% 也到不了 → nan。"""
    D = np.array([.05, .15, .30, .50]); E = 2*D
    assert math.isclose(pt.interpolate_tier(D, E, .15), .30)
    assert math.isclose(pt.interpolate_tier(D, E, .10), .20)
    assert math.isclose(pt.interpolate_tier(np.array([.1, .2]), np.array([.4, .8]), .05), .2)     # 0 → 第一个点之间
    nm = pt.interpolate_tier(np.array([.2, .1, .4]), np.array([1., 9., 9.]), .15)                 # 不单调：取第一个跨点
    assert math.isclose(nm, .75)
    assert math.isclose(pt.interpolate_tier(np.array([.05, .15]), np.array([1., 3.]), .15), 3.)   # 正好到 r 算够得着
    assert math.isnan(pt.interpolate_tier(np.array([.01, .02]), np.array([1., 2.]), .15))
    assert math.isnan(pt.interpolate_tier(np.array([.1, np.nan]), np.array([1., 2.]), .15))


def test_tier_theta_median_and_reach():
    """§12.2：θ_k = 够得着的方向上的中位数；少于 8 个够得着 → nan。"""
    J = 16
    D = np.tile([.05, .15, .30, .50], (J, 1)); E = D*np.arange(1, J+1)[:, None]
    th, n = pt.tier_theta(D, E, .15)
    assert n == 16 and math.isclose(th, np.median(.15*np.arange(1, J+1)))
    D2 = D.copy(); D2[:9] = .01                             # 9 个方向够不着 → 只剩 7 个
    th2, n2 = pt.tier_theta(D2, E, .15)
    assert n2 == 7 and math.isnan(th2)
    D3 = D.copy(); D3[:8] = .01                             # 剩 8 个 → 有定义，中位数只在够得着的上取
    th3, n3 = pt.tier_theta(D3, E, .15)
    assert n3 == 8 and math.isclose(th3, np.median(.15*np.arange(9, J+1)))


def _cell(R=200, scale=1., jitter=.01, seed=0):
    rng = np.random.default_rng(seed)
    D = np.tile([.05, .15, .30, .50], (16, 1)); E = scale*D*(1+.1*np.arange(16))[:, None]
    Db = D[None]+jitter*rng.standard_normal((R, 16, 4))*D[None]
    Eb = E[None]+jitter*rng.standard_normal((R, 16, 4))*E[None]
    return E, Eb, D, Db


def test_cell_tiers_and_undefined_fraction():
    E, Eb, D, Db = _cell()
    t = pt.cell_tiers(E, Eb, D, Db)
    assert set(t) == {"light", "medium", "heavy"}
    assert all(t[k]["defined"] for k in t) and t["light"]["theta"] < t["medium"]["theta"] < t["heavy"]["theta"]
    Db2 = Db.copy(); Db2[:20, :12] = .001                   # 10% 的重采样里只剩 4 个方向够得着 → 不稳定
    t2 = pt.cell_tiers(E, Eb, D, Db2)
    assert not t2["medium"]["defined"] and t2["medium"]["undefined_frac"] > .05
    Db3 = Db.copy(); Db3[:10, :12] = .001                   # 5% 正好在上限上 → 仍有定义
    assert pt.cell_tiers(E, Eb, D, Db3)["medium"]["defined"]


def test_tier_admission_resolved_v3_v9():
    """§12.4：V1 第二条逐档（θ_k 的 95% 下界 > 0），V3 逐档，V9 档位次序。"""
    E, Eb, D, Db = _cell()
    t = pt.cell_tiers(E, Eb, D, Db)
    R = Eb.shape[0]
    good = {"static": np.ones(R), "mean": np.ones(R)*1.2}
    a = pt.tier_admission(t, {k: v[0] for k, v in good.items()}, good)
    assert all(a[k]["resolved"] and a[k]["V3_pass"] and a[k]["V9"] and a[k]["admitted_tier"] for k in a)
    # 一个捷径比重档好 → 重档不能判，轻、中档照判
    bad = dict(good, linex=np.full(R, t["heavy"]["theta"]*.9))
    a = pt.tier_admission(t, {k: v[0] for k, v in bad.items()}, bad)
    assert a["light"]["admitted_tier"] and a["medium"]["admitted_tier"] and not a["heavy"]["admitted_tier"]
    # θ 的区间跨 0 → 分辨不出
    Ez, Ebz, _, _ = _cell(scale=1e-3, jitter=5.)
    tz = pt.cell_tiers(Ez, Ebz, D, Db)
    az = pt.tier_admission(tz, {k: v[0] for k, v in good.items()}, good)
    assert not az["light"]["resolved"] and not az["light"]["admitted_tier"]
    # 档位次序反了 → 全部档位不能判
    tr = {k: dict(v) for k, v in t.items()}; tr["light"]["theta"] = tr["heavy"]["theta"]+1
    ar = pt.tier_admission(tr, {k: v[0] for k, v in good.items()}, good)
    assert not any(ar[k]["V9"] or ar[k]["admitted_tier"] for k in ar)


def test_cell_pass_upper_bound_and_p():
    th_b = np.zeros(1000)
    assert pt.cell_pass(-.1, np.full(1000, -.1), 0., th_b)["pass_"]
    r = pt.cell_pass(.0, np.linspace(-1, 1, 1000), 0., th_b)
    assert not r["pass_"] and math.isclose(r["p"], .5) and math.isclose(r["upper"], np.percentile(np.linspace(-1, 1, 1000), 95))
    assert not pt.cell_pass(-1., np.full(10, -1.), math.nan, np.full(10, np.nan))["pass_"]


def test_holm():
    p = {"a": .01, "b": .04, "c": .03, "d": .2}
    h = pt.holm(p, .05)               # .01 ≤ .05/4 是；.03 ≤ .05/3 否 → 停
    assert h == {"a": True, "c": False, "b": False, "d": False}
    assert pt.holm({"a": .02, "b": .024}) == {"a": True, "b": True}


def test_main_table_iut_holm_and_not_judgeable():
    """§12.5：一项的 p = 准入格子 p 的最大值；Holm 的族 = 有准入格子的项；没有准入格子 → 不能判。"""
    ok = dict(pass_=True, p=.001); weak = dict(pass_=True, p=.04)
    t = pt.main_table({("accuracy", "dw"): [ok, ok], ("causal", "dw"): [ok, weak], ("spatial", "dw"): []})
    assert t[("spatial", "dw")]["verdict"] == "not_judgeable"
    assert t[("accuracy", "dw")]["verdict"] == "pass"
    assert t[("causal", "dw")]["p"] == .04 and t[("causal", "dw")]["verdict"] == "pass"     # 族 2 项：.04 ≤ .05/1
    t2 = pt.main_table({("accuracy", "dw"): [dict(pass_=True, p=.03)], ("causal", "dw"): [dict(pass_=True, p=.04)]})
    assert t2[("accuracy", "dw")]["verdict"] == "fail" and t2[("causal", "dw")]["verdict"] == "fail"   # .03 > .025
    t3 = pt.main_table({("accuracy", "dw"): [dict(pass_=False, p=.0)]})
    assert t3[("accuracy", "dw")]["verdict"] == "fail"


def test_seeds_dimension_score_contrast():
    assert pt.seeds_verdict(["pass"]*3) == "pass" and pt.seeds_verdict(["pass", "fail", "pass"]) == "fail"
    assert pt.seeds_verdict(["pass", "not_judgeable", "pass"]) == "not_judgeable"
    assert math.isclose(pt.dimension_score([.5, 3., math.nan]), 1.25) and math.isnan(pt.dimension_score([]))
    c = pt.contrast({"accuracy": [-.1, -.2, -.1], "causal": [-.1, .1, -.1]},
                    {"accuracy": np.full(100, -.1), "causal": np.full(100, -.1)})
    assert c["accuracy"]["win"] and not c["causal"]["win"] and c["causal"]["holm"]

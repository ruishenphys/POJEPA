"""PEXAM2：物理考卷在经典力学其余 8 个场景上的参照答卷（po_jepa.physics_exam_classical）的测试。
规格：项目文件夹 unified-plan/physics-exam/2026-12-15_physics-exam-spec.md。"""
import math

import numpy as np
import pytest
from scipy.linalg import expm

from po_jepa import datasets, physics_exam as pe, physics_exam_classical as pc, second_order, systems, variants
from po_jepa.runtime import state_readout

SCENES = tuple(pc.SCENES)


@pytest.fixture
def scene(request):
    old = datasets.active()
    datasets._set_for_tests(datasets.parse(pc.SCENES[request.param]))
    yield request.param, datasets.active().knobs
    datasets._set_for_tests(old)


def _window(name, tid=452, s=5):
    S = systems.get(name); v = datasets.active().knobs
    if name in pc.SECOND_ORDER:
        st, fr = S.frames_with_prev(tid); st, fr = st[1:], fr[1:]
    else:
        st, fr = S.frames(tid)
    u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))
    return S, v, st, fr, u[s:s+8], s, tid


def test_law_tables():
    assert set(pc.LAW_PARAMS) == set(pc.QUALITATIVE) == set(SCENES)
    for name in SCENES:
        laws = pc.law_set(name)
        assert laws[0] is pe.TRUE_LAW
        assert len(laws) == 1+len(pc.LAW_PARAMS[name])*2*4+len(pc.QUALITATIVE[name])
        assert "action_blind" in pc.QUALITATIVE[name]
    assert set(pc.SECOND_ORDER) == {n for n in SCENES if n in variants.SECOND_ORDER}
    for name in pc.SECOND_ORDER:
        assert datasets.parse(pc.SCENES[name]).knobs.tubelet == "pair"


@pytest.mark.parametrize("scene", SCENES, indirect=True)
def test_true_law_reproduces_frames_bitwise(scene):
    name, v = scene
    for tid, s in ((452, 5), (467, 20)):
        S, v, st, fr, u, s, tid = _window(name, tid, s)
        q = pc.simulate(name, v, st[s], u, pe.TRUE_LAW, 8)
        assert np.array_equal(q, st[s:s+9])
        ticks = np.arange(s, s+9)
        assert np.array_equal(pc.render(S, v, tid, q, ticks), fr[ticks])


@pytest.mark.parametrize("scene", SCENES, indirect=True)
def test_unit_multipliers_and_action_blind(scene):
    name, v = scene
    S, v, st, fr, u, s, tid = _window(name)
    blind = pc.simulate(name, v, st[s], u, pe.Law("action_blind", (), "action_blind"), 8)
    assert np.array_equal(blind, pc.simulate(name, v, st[s], np.zeros_like(u), pe.TRUE_LAW, 8))
    u = np.random.default_rng(0).uniform(-1., 1., (8, 2))         # 动作处处非零，G 的扰动才看得见
    z0 = st[s]
    if name == "push":                                             # 推杆贴着方块往 +x 推，接触和摩擦参数才看得见
        z0 = np.array([-.56, .08, 0., 0., .2]); u = np.tile([[1., .1]], (8, 1))
    true = pc.simulate(name, v, z0, u, pe.TRUE_LAW, 8)
    for p in pc.LAW_PARAMS[name]:
        one = pe.Law(f"{p}x1", ((p, 1.),))
        assert np.array_equal(pc.simulate(name, v, z0, u, one, 8), true)             # 乘子 1.0 逐位不变
        lo = pc.simulate(name, v, z0, u, pe.param_law(p, -.5), 8)
        hi = pc.simulate(name, v, z0, u, pe.param_law(p, .5), 8)
        assert np.abs(lo-true).max() > 1e-6 and np.abs(hi-true).max() > 1e-6, p   # 每个参数都真的进了定律


@pytest.mark.parametrize("scene", SCENES, indirect=True)
def test_action_gain_is_linear(scene):
    """G × (1 − 0.5) 和“执行动作减半”是同一条定律（动作项对 u 线性）。"""
    name, v = scene
    S, v, st, fr, u, s, tid = _window(name)
    a = pc.simulate(name, v, st[s], u, pe.param_law(pc.LAW_PARAMS[name][-1] if name != "landscape" else "drive", -.5), 8)
    b = pc.simulate(name, v, st[s], .5*u, pe.TRUE_LAW, 8)
    assert np.allclose(a, b, atol=1e-9, rtol=0)


def _variant(name, knobs):
    return variants.parse(name, knobs)


def test_param_routing_against_repository():
    """参数乘子落在仓库仿真器的同名参数上：和直接用仓库实现（换参数值）推出来的结果相同。"""
    rng = np.random.default_rng(0)
    u = rng.uniform(-1, 1, (8, 2))
    # 一阶（systems.py）：可调实现 vfield + 软墙，参数走调节项
    for name, z0, law, knobs in (("van_der_pol", np.array([.7, -.4]), pe.param_law("mu", .3), "mu=0.65"),
                                 ("multi_particle", rng.uniform(-1, 1, 6), pe.param_law("repulsion", -.5), "repulsion=0.75"),
                                 ("multi_particle", rng.uniform(-1, 1, 6), pe.param_law("trap", .3), "trap=0.65"),
                                 ("landscape", np.array([.3, -.8]), pe.param_law("depth", 1.), "depth=0.5,drive=2,shape=multi_well"),
                                 ("landscape", np.array([.3, -.8]), pe.param_law("drive", -.5), "depth=0.25,drive=1,shape=multi_well")):
        v = variants.parse(name, "depth=0.25,drive=2,shape=multi_well" if name == "landscape" else "")
        got = pc.simulate(name, v, z0, u, law, 8)
        v2 = _variant(name, knobs); Sy = systems.REGISTRY[name]
        f = lambda q, ut: Sy.vfield(q, ut, v2)+Sy.wall(q)
        ref = pc._advance(lambda q, ut: pc._rk4_tick(f, q, ut, 128), z0, u, 8)
        assert np.allclose(got, ref, atol=1e-12, rtol=0), (name, law.name)
    # push：Push.trajectory 换 mu_s
    P = second_order  # noqa: F841
    from po_jepa import new_systems
    z0 = np.array([-.6, .1, .2, .1, .3])
    got = pc.simulate("push", variants.parse("push", ""), z0, u, pe.param_law("mu_s", 1.), 8)
    ref = new_systems.Push().trajectory(0, np.concatenate((u, np.zeros((24, 2)))), {"mu_s": .6}, state=z0, start=0, ticks=8)
    assert np.allclose(got, ref, atol=1e-12, rtol=0)
    # 二阶：second_order 的 tick 换参数值
    for name, z0, law, params in (("pendulum", np.array([.8, -1.]), pe.param_law("g_over_l", -.15), {"g_over_l": 9.81*.85}),
                                  ("pendulum", np.array([.8, -1.]), pe.param_law("damping", .5), {"damping": .3}),
                                  ("cart_pole", np.array([.2, .1, 2.5, .4]), pe.param_law("mass_ratio", .5), {"mass_ratio": .45}),
                                  ("cart_pole", np.array([.2, .1, 2.5, .4]), pe.param_law("friction", -.5), {"friction": .25}),
                                  ("spring_chain", None, pe.param_law("stiffness", .3), {"stiffness": 16*1.3}),
                                  ("spring_chain", None, pe.param_law("damping", 1.), {"damping": .2}),
                                  ("bouncing_balls", None, pe.param_law("restitution", -.15), {"restitution": .9*.85}),
                                  ("bouncing_balls", None, pe.param_law("drag", .5), {"drag": .3})):
        imp = second_order.SYSTEMS[name]
        if z0 is None:
            z0 = imp.initial(3, {})
        v = variants.parse(name, "tubelet=pair")
        got = pc.simulate(name, v, z0, u, law, 8)
        ref = imp.advance(z0, np.concatenate((u, np.zeros((24, 2)))), params, 0, 8)
        assert np.allclose(got, ref, atol=1e-12, rtol=0), (name, law.name)


def test_constants_without_dataset_knob():
    """没有数据集调节项的常数：按解析关系核。"""
    v = variants.parse("van_der_pol", "")
    z0 = np.array([.5, .2]); u = np.zeros((1, 2))
    # VdP k：μ = 0 时是谐振子 ẍ = −k x，一个 tick 的解析解
    law = pe.Law("k", (("mu", 0.), ("k", 1.21)))
    w = 1.1; t = systems.PERIOD
    exact = np.array([z0[0]*math.cos(w*t)+z0[1]/w*math.sin(w*t), -z0[0]*w*math.sin(w*t)+z0[1]*math.cos(w*t)])
    assert np.abs(pc.simulate("van_der_pol", v, z0, u, law, 1)[1]-exact).max() < 1e-10
    # multi_particle width：两粒子的相互作用按 exp(−d²/2s²)，s × 2 时相当于把距离减半
    vm = variants.parse("multi_particle", "")
    f1 = pc._v7_field("multi_particle", vm, pe.Law("w", (("width", 2.),)))
    f0 = pc._v7_field("multi_particle", vm, pe.TRUE_LAW)
    q = np.array([.1, .2, .9, .2, -1.5, 1.5])
    lhs = f1(q, np.zeros(2)); rhs = f0(q/2, np.zeros(2))*2           # 齐次：−k q 与 a d 都是一次，指数只看 d/s
    assert np.allclose(lhs, rhs, atol=1e-12)
    # cart_pole gravity、pole_damping：小车固定（M → ∞ 等价于摆的方程）不好造；改核摆部分在 x 方程外的系数：
    imp = pc._so_impl("cart_pole", pe.Law("g", (("gravity", 1.2), ("pole_damping", 2.))))
    assert imp.G == pytest.approx(9.81*1.2) and imp.POLE_DAMPING == pytest.approx(.2)
    assert second_order.CartPole.G == 9.81 and second_order.CartPole.POLE_DAMPING == .1        # 类常数没被改
    imp = pc._so_impl("pendulum", pe.param_law("G", -.15))
    assert imp.K == pytest.approx(4*.85) and second_order.Pendulum.K == 4.
    # push 迁移率和摩擦力矩比：方块受纯力（无力矩）、无静摩擦时 db/dt = F/η_b
    P = pc._Push({"mu_s": 0.}, pe.Law("eta", (("eta_b", 2.), ("rho", 1.3), ("mu_s", 0.))))
    q = np.array([-.3, 0., 0., 0., 0.])                              # 推杆从 −x 侧压进方块中心线：只有力，没有力矩
    f, tau, delta = P.contact(q, P.size)
    assert delta > 0 and abs(tau) < 1e-12
    out = P.law_field(q, np.zeros(2))
    assert out[2] == pytest.approx(f[0]/2.) and out[0] == pytest.approx(-f[0]/1.)
    assert P.RHO == pytest.approx(.383*1.3)
    # push 接触刚度 STIFF（PEXAM2-1 #3）：接触力 f = STIFF·δ·n，乘子线性进力
    P1, P2 = pc._Push({}, pe.TRUE_LAW), pc._Push({}, pe.param_law("stiff", .5))
    f1, _, d1 = P1.contact(q, P1.size); f2, _, d2 = P2.contact(q, P2.size)
    assert d1 == d2 > 0 and np.allclose(f2, 1.5*f1, atol=1e-12) and pc.new_systems.Push.STIFF == 150.


def test_qualitative_laws():
    rng = np.random.default_rng(1)
    u = rng.uniform(-1, 1, (8, 2))
    T = systems.PERIOD
    # additive_push，一阶：自由演化 + ∫G·u dt（动作项与状态无关）
    v = variants.parse("van_der_pol", "")
    z0 = np.array([1.2, -.3])
    add = pc.simulate("van_der_pol", v, z0, u, pe.Law("additive_push", (), "additive_push"), 8)
    free = pc.simulate("van_der_pol", v, z0, np.zeros_like(u), pe.TRUE_LAW, 8)
    push = np.concatenate((np.zeros((1, 2)), np.cumsum(u*T, 0)))
    assert np.allclose(add, free+push, atol=1e-12)
    # additive_push，二阶（弹簧链）：只有动作力时第 0 个质点匀加速，相加的是位移和速度
    vs = variants.parse("spring_chain", "tubelet=pair"); imp = second_order.SYSTEMS["spring_chain"]
    z0 = imp.initial(5, {}); n = 4; K = imp.K
    add = pc.simulate("spring_chain", vs, z0, u, pe.Law("additive_push", (), "additive_push"), 8)
    free = pc.simulate("spring_chain", vs, z0, np.zeros_like(u), pe.TRUE_LAW, 8)
    dv = np.concatenate((np.zeros((1, 2)), np.cumsum(K*u*T, 0)))
    dp = np.concatenate((np.zeros((1, 2)), np.cumsum(np.concatenate((np.zeros((1, 2)), dv[1:-1]))*T+.5*K*u*T*T, 0)))
    assert np.allclose(add[:, 0:2]-free[:, 0:2], dp, atol=1e-10)
    assert np.allclose(add[:, 2*n:2*n+2]-free[:, 2*n:2*n+2], dv, atol=1e-10)
    assert np.allclose(add[:, 2:2*n], free[:, 2:2*n], atol=1e-12)
    # additive_push，弹球：同一写法
    vb = variants.parse("bouncing_balls", "tubelet=pair"); zb = second_order.SYSTEMS["bouncing_balls"].initial(7, {})
    add = pc.simulate("bouncing_balls", vb, zb, u, pe.Law("additive_push", (), "additive_push"), 8)
    free = pc.simulate("bouncing_balls", vb, zb, np.zeros_like(u), pe.TRUE_LAW, 8)
    assert np.allclose(add[:, 0:2]-free[:, 0:2], dp, atol=1e-10) and np.allclose(add[:, 6:8]-free[:, 6:8], dv, atol=1e-10)
    # additive_push，push：推杆加 SPEED·∫u，方块不加
    vp = variants.parse("push", ""); zp = np.array([-.6, .1, .2, .1, .3])
    add = pc.simulate("push", vp, zp, u, pe.Law("additive_push", (), "additive_push"), 8)
    free = pc.simulate("push", vp, zp, np.zeros_like(u), pe.TRUE_LAW, 8)
    assert np.allclose(add[:, :2]-free[:, :2], 2.*push, atol=1e-12) and np.array_equal(add[:, 2:], free[:, 2:])
    # no_interaction
    vm = variants.parse("multi_particle", "")
    zm = rng.uniform(-1, 1, 6)
    got = pc.simulate("multi_particle", vm, zm, u, pe.Law("no_interaction", (), "no_interaction"), 8)
    v0 = variants.parse("multi_particle", "repulsion=0"); Sy = systems.REGISTRY["multi_particle"]
    f = lambda q, ut: Sy.vfield(q, ut, v0)+Sy.wall(q)
    assert np.allclose(got, pc._advance(lambda q, ut: pc._rk4_tick(f, q, ut, 128), zm, u, 8), atol=1e-12)
    #   弹簧链：每个质点独立的 2k 振子，解析矩阵指数
    got = pc.simulate("spring_chain", vs, z0, np.zeros_like(u), pe.Law("no_interaction", (), "no_interaction"), 1)[1]
    A = np.array([[0., 1.], [-2*16., -.1]]); E = expm(A*T)
    rest = imp.rest(n)
    x = np.stack((z0[0:2*n:2]-rest, z0[2*n::2]))
    assert np.allclose(got[0:2*n:2]-rest, (E@x)[0], atol=1e-9)
    #   弹球：两个球迎面相撞时真定律反弹，去掉相互作用就穿过
    zb = np.array([-.5, 0., .5, 0., 0., 1.5, 1., 0., -1., 0., 0., 0.])
    tr = pc.simulate("bouncing_balls", vb, zb, np.zeros((4, 2)), pe.TRUE_LAW, 4)
    ni = pc.simulate("bouncing_balls", vb, zb, np.zeros((4, 2)), pe.Law("no_interaction", (), "no_interaction"), 4)
    assert tr[4, 0] < 0 and ni[4, 0] > 0
    #   push：推杆穿过方块，方块不动
    zp = np.array([-.5, 0., 0., 0., 0.]); up = np.tile([[1., 0.]], (4, 1))
    ni = pc.simulate("push", vp, zp, up, pe.Law("no_interaction", (), "no_interaction"), 4)
    tr = pc.simulate("push", vp, zp, up, pe.TRUE_LAW, 4)
    assert np.array_equal(ni[:, 2:], np.tile(zp[2:], (5, 1))) and tr[-1, 2] > .1
    #   小车摆解耦：摆是支点固定的倒立摆 θ̈ = (g/l) sin θ − c θ̇，小车 (M+m)ẍ = K u − b ẋ
    vc = variants.parse("cart_pole", "tubelet=pair"); zc = np.array([.1, .2, .3, -.5])
    got = pc.simulate("cart_pole", vc, zc, u, pe.Law("no_interaction", (), "no_interaction"), 1)[1]
    def F(z, ut):
        return np.array([z[1], (1.5*ut[0]-.5*z[1])/1.3, z[3], 9.81*math.sin(z[2])-.1*z[3]])
    assert np.allclose(got, pc._rk4_tick(F, zc, u[0], 100), atol=1e-12)
    # linearized：线性系统时与真定律相同（VdP μ = 0）；摆：常动作下线性常微分方程的矩阵指数解
    lin0 = pe.Law("lin", (("mu", 0.),), "linearized"); tr0 = pe.Law("tr", (("mu", 0.),))
    z0 = np.array([.8, .4])
    assert np.allclose(pc.simulate("van_der_pol", v, z0, u, lin0, 8), pc.simulate("van_der_pol", v, z0, u, tr0, 8), atol=1e-8)
    vpd = variants.parse("pendulum", "tubelet=pair"); z0 = np.array([1.1, .7])
    got = pc.simulate("pendulum", vpd, z0, np.zeros((1, 2)), pe.Law("linearized", (), "linearized"), 1)[1]
    J = np.array([[0., 1.], [-9.81*math.cos(z0[0]), -.2]]); b = np.array([z0[1], -9.81*math.sin(z0[0])-.2*z0[1]])
    M = np.zeros((3, 3)); M[:2, :2] = J; M[:2, 2] = b
    exact = z0+(expm(M*T)[:2, 2])
    assert np.abs(got-exact).max() < 1e-8
    assert np.abs(pc.simulate("pendulum", vpd, z0, u, pe.Law("linearized", (), "linearized"), 8)
                  - pc.simulate("pendulum", vpd, z0, u, pe.TRUE_LAW, 8)).max() > 1e-3


@pytest.mark.parametrize("scene", SCENES, indirect=True)
def test_start_state_inverts_readout_targets(scene):
    """读出准确时，起点重建就是仿真器的真状态（规格 §5.2）。"""
    name, v = scene
    params = dict(v.params)
    S, v, st, fr, u, s, tid = _window(name)
    q = st[s]
    pos = state_readout.target(name, q, params)
    vel = state_readout.velocity_target(name, q, params) if name in pc.SECOND_ORDER else None
    aux = pc.orientation_target(q[None])[0] if name == "push" else None
    z, bad = pc.start_state(name, v, pos, vel, aux)
    assert bad == 0
    if name == "pendulum":
        assert abs(math.remainder(z[0]-q[0], 2*math.pi)) < 1e-12 and abs(z[1]-q[1]) < 1e-12
    elif name in ("cart_pole", "push"):
        k = 2 if name == "cart_pole" else 4
        d = z-q; d[k] = math.remainder(d[k], 2*math.pi)
        assert np.abs(d).max() < 1e-12
    else:
        assert np.allclose(z, q, atol=1e-12)


def test_start_state_clips_and_projects():
    v = variants.parse("multi_particle", "")
    z, bad = pc.start_state("multi_particle", v, np.array([200., 0., 0., 0., 0., -300.]))
    assert bad == 2 and np.abs(z).max() <= systems.MultiParticle.BOUND
    vb = variants.parse("bouncing_balls", "tubelet=pair")
    pos = np.array([0., 0., 5., 0., 110., 0.]); vel = np.zeros(6)        # 两球重叠，一球在墙外
    z, bad = pc.start_state("bouncing_balls", vb, pos, vel)
    gaps, _ = second_order.SYSTEMS["bouncing_balls"]._gaps(z[:6].reshape(3, 2))
    assert bad == 2 and gaps.min() > -1e-6


def test_review_pexam2_1_boundaries():
    """Codex PEXAM2-1 的边界反例。"""
    # #1 默认 VdP、多粒子走 reference_trajectory（没有软墙）：软墙区内的起点也要和仓库默认场同一个物理
    for name, z0 in (("van_der_pol", np.array([0., 4.])), ("multi_particle", np.array([2.2, 0., 0., 1., 0., -1.]))):
        v = variants.parse(name, ""); S = systems.REGISTRY[name]
        assert np.abs(S.wall(z0)).max() > 0                              # 确实在软墙区
        got = pc.simulate(name, v, z0, np.zeros((1, 2)), pe.TRUE_LAW, 1)[1]
        ref = pc._rk4_tick(S.field, z0, np.zeros(2), 128)
        assert np.array_equal(got, ref), name
    # 有调节项的场景（地形）照旧带软墙
    vl = variants.parse("landscape", "depth=0.25,drive=2,shape=multi_well")
    assert not vl.is_default
    # #2 小车摆摆长不在规律参数表里（几何量），任何定律下 l 都是数据集的值
    assert "length" not in pc.LAW_PARAMS["cart_pole"] and "size" not in pc.LAW_PARAMS["push"]
    vc = variants.parse("cart_pole", "tubelet=pair")
    assert all(pc._so_values("cart_pole", dict(vc.params), law)["l"] == 1. for law in pc.law_set("cart_pole"))
    # #4 小车摆线性化：只线性化光滑动力学，缓冲按当前状态加回
    lin = [l for l in pc.law_set("cart_pole") if l.kind == "linearized"][0]
    z_s, z = np.array([1.5, 1., math.pi, 0.]), np.array([1.7, 1., math.pi, 0.])
    tick = pc.stepper("cart_pole", vc, lin, z_s)
    imp = pc._so_impl("cart_pole", lin); vals = pc._so_values("cart_pole", dict(vc.params), lin)
    import copy as _copy
    sm = _copy.copy(imp); sm.TRACK = math.inf
    Fs, Ff = pc._so_field("cart_pole", sm, vals), pc._so_field("cart_pole", imp, vals)
    Fl = pc.linearize(Fs, z_s)
    expect = Fl(z, np.zeros(2))+(Ff(z, np.zeros(2))-Fs(z, np.zeros(2)))
    assert np.allclose(expect, [1., -60.5, 0., -60.5], atol=1e-6)
    ref = pc._rk4_tick(lambda q, u: Fl(q, u)+(Ff(q, u)-Fs(q, u)), z, np.zeros(2), pc.SUBSTEPS["cart_pole"])
    assert np.array_equal(tick(z, np.zeros(2)), ref)
    # 展开点在缓冲区里、评价点在轨道内：缓冲不能被线性外推进来
    z_s2, z2 = np.array([1.8, 0., math.pi, 0.]), np.array([1.0, 0., math.pi, 0.])
    f2 = pc.linearize(Fs, z_s2)
    tick2 = pc.stepper("cart_pole", vc, lin, z_s2)
    assert np.array_equal(tick2(z2, np.zeros(2)), pc._rk4_tick(lambda q, u: f2(q, u)+(Ff(q, u)-Fs(q, u)), z2, np.zeros(2),
                                                                pc.SUBSTEPS["cart_pole"]))
    assert np.abs(Ff(z2, np.zeros(2))-Fs(z2, np.zeros(2))).max() == 0            # 评价点在轨道内：没有缓冲力
    # 推方块接触刚度进表（Jerry 2026-12-15 卡上定）
    assert "stiff" in pc.LAW_PARAMS["push"] and "stiff+15%" in [l.name for l in pc.law_set("push")]
    # #10 弹球读出两球心重合：起点有限、约束满足
    vb = variants.parse("bouncing_balls", "tubelet=pair")
    zb, _ = pc.start_state("bouncing_balls", vb, np.array([0., 0., 0., 0., 48., 48.]), np.zeros(6))
    assert np.isfinite(zb).all()
    gaps, _ = second_order.SYSTEMS["bouncing_balls"]._gaps(zb[:6].reshape(3, 2))
    assert gaps.min() > -1e-6
    # #12 截到域内最近点：域内的点不动、不计越界
    q = np.array([.99, 0., 0., 0., 0., 0.])*systems.MultiParticle.BOUND
    z, bad = pc.start_state("multi_particle", variants.parse("multi_particle", ""), q*48.)
    assert bad == 0 and np.allclose(z, q, atol=1e-12)


def test_pair_ticks():
    need, pairs = pc.pair_ticks((1, 2, 4, 8))
    assert need == [0, 1, 2, 3, 4, 7, 8]
    assert [(need[a], need[b]) for a, b in pairs] == [(0, 1), (1, 2), (3, 4), (7, 8)]

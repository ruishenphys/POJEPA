"""PEXAM：物理考卷参照答卷（po_jepa.physics_exam）的测试。规格：unified-plan/physics-exam/2026-12-15_physics-exam-spec.md。"""
import numpy as np
import pytest

from po_jepa import datasets, physics_exam as pe, systems, variants


@pytest.fixture
def dw4():
    old = datasets.active()
    datasets._set_for_tests(datasets.parse("double_well~gain=4:2000"))
    yield datasets.active().knobs
    datasets._set_for_tests(old)


@pytest.fixture
def ad():
    old = datasets.active()
    datasets._set_for_tests(datasets.parse("advection_diffusion:2000"))
    yield datasets.active().knobs
    datasets._set_for_tests(old)


def test_law_set_counts():
    dw = pe.law_set("double_well")
    assert len(dw) == 1+5*2*4+4 and dw[0] is pe.TRUE_LAW
    assert len(pe.law_set("advection_diffusion")) == 1+2*2*4+2
    l = pe.param_law("G", -.15)
    assert l.m("G") == pytest.approx(.85) and l.m("a1") == 1. and l.name == "G-15%"


def test_dw_true_law_reproduces_frames_bitwise(dw4):
    S = systems.get("double_well"); v = dw4
    for tid, s in ((1800, 5), (1813, 20)):
        st, fr = S.frames(tid)
        u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))
        q = pe.simulate_double_well(v, st[s][None], u[s:s+8][None], [pe.TRUE_LAW], 8)[0]
        assert np.array_equal(q, st[s:s+9])
        ticks = np.array([s+1, s+2, s+4, s+8])
        assert np.array_equal(pe.render(S, v, tid, q[[1, 2, 4, 8]], ticks), fr[ticks])


def test_dw_qualitative_laws(dw4):
    v = dw4; tid, s = 1801, 10
    st, _ = systems.get("double_well").frames(tid)
    u = np.array([[.8, -.5], [.8, -.5], [-1.2, .3], [-1.2, .3], [0., 0.], [1., 1.], [1., 1.], [1., 1.]])   # 执行动作，处处非零段为主
    laws = [pe.Law("action_blind", (), "action_blind"), pe.Law("additive_push", (), "additive_push"),
            pe.Law("no_interaction", (), "no_interaction"), pe.Law("linearized", (), "linearized")]
    q = pe.simulate_double_well(v, np.repeat(st[s][None], 4, 0), np.repeat(u[None], 4, 0), laws, 8)
    free = pe.simulate_double_well(v, st[s][None], np.zeros((1, 8, 2)), [pe.TRUE_LAW], 8)[0]
    assert np.allclose(q[0], free, atol=0, rtol=0)                         # 不看动作 = 零动作的真定律
    push = np.concatenate((np.zeros((1, 2)), np.cumsum(u*systems.PERIOD, 0)))
    assert np.allclose(q[1], free+push, atol=1e-12)                        # 可加推力 = 自由演化 + ∫G·u dt（G 已在执行动作里）
    noc = variants.parse("double_well", "gain=4,coupling=0")
    ref = pe.simulate_double_well(noc, st[s][None], u[None], [pe.TRUE_LAW], 8)[0]
    assert np.array_equal(q[2], ref)
    # 线性化：向量场本来就线性时（a₃ = 0）与真定律相同；有立方项时不同
    lin0 = pe.Law("lin_a3_0", (("a3", 0.),), "linearized"); true0 = pe.Law("a3_0", (("a3", 0.),))
    pair = pe.simulate_double_well(v, np.repeat(st[s][None], 2, 0), np.repeat(u[None], 2, 0), [lin0, true0], 8)
    assert np.allclose(pair[0], pair[1], atol=1e-12)
    assert np.abs(q[3]-pe.simulate_double_well(v, st[s][None], u[None], [pe.TRUE_LAW], 8)[0]).max() > 1e-3
    # 线性化（有立方项）：常数动作下是线性常微分方程，解析解 q(t) = q0 + J⁻¹(e^{Jt} − I)(g(q0) + G·u)
    from scipy.linalg import expm
    q0 = np.array([.3, -.4]); c = .25; ua = np.array([.7, -.2])
    J = np.array([[1-3*q0[0]**2, -c], [-c, -1.]])
    b = np.array([q0[0]-q0[0]**3-c*q0[1], -q0[1]-c*q0[0]])+ua
    exact = q0+np.linalg.solve(J, (expm(J*systems.PERIOD)-np.eye(2))@b)
    got = pe.simulate_double_well(v, q0[None], ua[None, None], [laws[3]], 1)[0, 1]
    assert np.abs(got-exact).max() < 1e-9


def test_dw_param_scaling(dw4):
    v = dw4; tid, s = 1802, 0
    st, _ = systems.get("double_well").frames(tid)
    u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))[s:s+4]
    gl = pe.simulate_double_well(v, st[s][None], u[None], [pe.param_law("G", -.5)], 4)[0]
    v2 = variants.parse("double_well", "gain=2")
    u2 = systems.applied_ticks(tid, v2, systems.commanded_controls(tid))[s:s+4]
    ref = pe.simulate_double_well(v2, st[s][None], u2[None], [pe.TRUE_LAW], 4)[0]
    assert np.allclose(gl, ref, atol=1e-12)                                # G×0.5 = 执行增益 4×0.5 = 2
    cl = pe.simulate_double_well(v, st[s][None], u[None], [pe.param_law("coupling", .2)], 4)[0]
    vc = variants.parse("double_well", "gain=4,coupling=0.3")
    assert np.allclose(cl, pe.simulate_double_well(vc, st[s][None], u[None], [pe.TRUE_LAW], 4)[0], atol=1e-12)


def test_ad_true_law_reproduces_frames_bitwise(ad):
    S = systems.get("advection_diffusion"); v = ad
    tid, s = 1805, 15
    st, fr = S.frames(tid); F = S.fields(tid)
    u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))[s:s+8]
    out = pe.simulate_advection_diffusion(v, F[s][None], u[None], [pe.TRUE_LAW], pe.TIMES)[0]
    ticks = np.array([s+T for T in pe.TIMES])
    assert np.abs(out-F[ticks]).max() < 1e-12
    assert np.array_equal(pe.render(S, v, tid, out, ticks), fr[ticks])
    assert np.allclose(pe.pool16(out).reshape(4, -1), st[ticks], atol=1e-12)


def test_ad_laws(ad):
    v = ad; F0 = systems.get("advection_diffusion").fields(1806)[0]
    u = np.tile([[.3, -.2]], (8, 1))
    laws = [pe.Law("action_blind", (), "action_blind"), pe.Law("no_diffusion", (), "no_diffusion"), pe.param_law("flow", .5)]
    out = pe.simulate_advection_diffusion(v, np.repeat(F0[None], 3, 0), np.repeat(u[None], 3, 0), laws, (8,))
    # 不看动作：只扩散，总量不变、范数变小；去掉扩散：纯平移（傅里叶相移），L2 范数不变
    assert np.allclose(out[0, 0].mean(), F0.mean()) and np.isclose(np.linalg.norm(out[1, 0]), np.linalg.norm(F0), rtol=1e-12)
    assert np.linalg.norm(out[0, 0]) < np.linalg.norm(F0)*(1-1e-4)          # 扩散让 L2 范数严格变小
    shift = .4*1.5*np.array([.3, -.2])*8*systems.PERIOD*pe.SIZE      # 像素：列 +x，行 −y
    ref = pe.simulate_advection_diffusion(v, F0[None], (u*1.5)[None], [pe.TRUE_LAW], (8,))[0, 0]
    assert np.allclose(out[2, 0], ref, atol=1e-12) and abs(shift[0]) > 1


def test_reconstruct_preserves_cell_means():
    rng = np.random.default_rng(1)
    p = rng.random((2, 16, 16))
    f = pe.reconstruct_field(p)
    assert f.shape == (2, 256, 256) and np.abs(pe.pool16(f)-p).max() < 1e-12
    # 带限：16×16 以外的频率为 0（只剩 |k| ≤ 8）
    spec = np.abs(np.fft.fft2(f[0]))
    k = np.abs(np.fft.fftfreq(256, d=1/256))
    assert spec[np.ix_(k > 8, np.arange(256))].max() < 1e-8 and spec[np.ix_(np.arange(256), k > 8)].max() < 1e-8
    # 光滑场重建得很好
    x = (np.arange(256)+.5)/256
    smooth = np.exp(-((x[:, None]-.4)**2+(x[None, :]-.6)**2)/(2*.1**2))
    assert np.sqrt(((pe.reconstruct_field(pe.pool16(smooth))-smooth)**2).mean()) < 1e-3


def test_normalized_and_power():
    floor, oracle, static = np.array([1., 1.]), np.array([2., 2.]), np.array([10., 10.])
    assert pe.normalized(oracle, floor, oracle, static) == 0.
    assert pe.normalized(static, floor, oracle, static) == 1.
    assert pe.normalized(np.array([6., 6.]), floor, oracle, static) == pytest.approx(.5)
    assert pe.normalized(np.array([1.5]), np.array([2.]), np.array([1.]), np.array([10.])) == pytest.approx(-.5/8)   # ref = max
    assert pe.power(floor, oracle, static) == pytest.approx(.8)
    assert np.isnan(pe.normalized(oracle, floor, oracle, oracle))


def test_cluster_indices_keep_whole_trajectories():
    groups = np.array([5, 5, 7, 7, 9, 9])
    for idx in pe.cluster_indices(groups, 20, 0):
        assert len(idx) == 6
        for g in np.unique(groups[idx]):
            assert (groups[idx] == g).sum() % 2 == 0

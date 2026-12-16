"""PEXAM3：物理考卷 §11 更正（2026-12-16）在双井、平流扩散、波动上的参照答卷（po_jepa.physics_exam）的测试。
规格：unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §11。"""
import numpy as np
import pytest

from po_jepa import datasets, physics_exam as pe, second_order, systems, variants


@pytest.fixture
def scene(request):
    old = datasets.active()
    datasets._set_for_tests(datasets.parse(request.param))
    yield datasets.active().knobs
    datasets._set_for_tests(old)


def test_random_directions_rule():
    """§11.2：default_rng(20261216) 抽 16 × K 个标准正态数，逐行除以 L2 范数；参数顺序同 LAW_PARAMS。"""
    for name in ("double_well", "advection_diffusion", "wave"):
        k = len(pe.LAW_PARAMS[name])
        g = np.random.default_rng(20261216).standard_normal((16, k))
        u = pe.random_directions(name)
        assert u.shape == (16, k)
        assert np.array_equal(u, g/np.linalg.norm(g, axis=1, keepdims=True))
        assert np.allclose(np.linalg.norm(u, axis=1), 1.)


def test_direction_law_relative_error_is_p():
    u = pe.random_directions("double_well")
    for p in pe.DOSES:
        for j in range(16):
            law = pe.direction_law("double_well", j, p, u)
            rel = np.array([law.m(n)-1. for n in pe.LAW_PARAMS["double_well"]])
            assert np.linalg.norm(rel) == pytest.approx(p)
            assert np.allclose(rel, p*u[j]) and law.direction == j and law.dose == p and not law.kind


def test_corrected_law_set_layout():
    for name, q in (("double_well", 4), ("advection_diffusion", 2), ("wave", 2)):
        laws = pe.corrected_law_set(name)
        k = len(pe.LAW_PARAMS[name])
        assert laws[0] is pe.TRUE_LAW and len(laws) == 1+16*4+k*2*4+q
        assert [l.name for l in laws[1:17]] == [f"dir{j:02d}@5%" for j in range(16)]
        assert len({l.name for l in laws}) == len(laws)
        assert [l.kind for l in laws[-q:]] == list(pe.QUALITATIVE[name])


@pytest.mark.parametrize("scene", ["wave:2000"], indirect=True)
def test_wave_true_law_from_true_start_reproduces_frames(scene):
    S = systems.get("wave"); v = scene
    for tid, s in ((1800, 8), (1817, 24)):
        full = S.variant_trajectory(tid, v); _, fr = S.frames(tid)
        u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))[s:s+8]
        out = pe.simulate_wave(v, full[s][None], u[None], [pe.TRUE_LAW], pe.TIMES)[0]
        ticks = np.array([s+T for T in pe.TIMES])
        assert np.array_equal(out, full[ticks])
        assert np.array_equal(pe.render(S, v, tid, out, ticks), fr[ticks])


@pytest.mark.parametrize("scene", ["wave:2000"], indirect=True)
def test_wave_laws(scene):
    S = systems.get("wave"); v = scene; tid, s = 1800, 8
    full = S.variant_trajectory(tid, v)
    u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))[s:s+8]
    n = second_order.Wave.N**2
    laws = [pe.TRUE_LAW, pe.Law("action_blind", (), "action_blind"), pe.Law("no_damping", (), "no_damping"),
            pe.param_law("G", .5), pe.param_law("speed", .15), pe.param_law("load", -.3)]
    out = pe.simulate_wave(v, np.repeat(full[s][None], len(laws), 0), np.repeat(u[None], len(laws), 0), laws, pe.TIMES)
    p0 = full[s][2*n:]
    assert np.array_equal(out[1][:, 2*n:], np.repeat(p0[None], 4, 0))            # action_blind: the source does not move
    assert np.allclose((out[3][:, 2*n:]-p0+.5) % 1-.5, 1.5*((out[0][:, 2*n:]-p0+.5) % 1-.5))   # G +50 %: source moves 1.5x
    for i in (2, 4, 5):
        assert np.abs(out[i][:, :n]-out[0][:, :n]).max() > 1e-4                   # other laws change the field
    assert pe.wave_values(dict(v.params), pe.Law("no_damping", (), "no_damping"))[1] == 0.
    assert pe.wave_values(dict(v.params), pe.param_law("damping", .3))[1] == pytest.approx(1.3*second_order.param("wave", {}, "damping"))
    assert pe.wave_values(dict(v.params), pe.Law("action_blind", (), "action_blind"))[3] == 0.
    # out of the dataset's range (c = 0.075 < 0.08) still simulates (range checks are bypassed, as PEXAM2)
    low = pe.simulate_wave(v, full[s][None], u[None], [pe.param_law("speed", -.5)], pe.TIMES)
    assert np.isfinite(low).all()


@pytest.mark.parametrize("scene", ["advection_diffusion:2000"], indirect=True)
def test_ad_direction_law_scales_both_constants(scene):
    v = scene; S = systems.get("advection_diffusion"); tid, s = 1800, 5
    c0 = S.fields(tid)[s]
    u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))[s:s+8]
    law = pe.direction_law("advection_diffusion", 3, .5)
    ref = pe.Law("x", (("diffusion", law.m("diffusion")), ("flow", law.m("flow"))))
    a = pe.simulate_advection_diffusion(v, c0[None], u[None], [law], pe.TIMES)
    b = pe.simulate_advection_diffusion(v, c0[None], u[None], [ref], pe.TIMES)
    assert np.array_equal(a, b)
    t = pe.simulate_advection_diffusion(v, c0[None], u[None], [pe.TRUE_LAW], pe.TIMES)
    assert np.abs(t[0]-S.fields(tid)[[s+T for T in pe.TIMES]]).max() < 1e-12      # FFT restart: equal to rounding


def test_normalized_floor_and_power():
    assert pe.normalized_floor([2.], [1.], [3.]) == pytest.approx(.5)
    assert pe.power_floor([1.], [4.]) == pytest.approx(.75)
    assert np.isnan(pe.normalized_floor([2.], [3.], [3.]))

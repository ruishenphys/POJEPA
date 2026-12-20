"""CTX 经典力学联合训练与上下文推断参数（2026-12-15，统一方案 §4.4、§4.6；docs/segments/CTX.md，po_jepa.scene_context 模块说明）。

验收项：开关关时逐位不变（旧测试照旧通过；关时不建模块、不挂属性、torch.cat/index_select 逐位相同）；初值中性（s_G = s_B = 1、
ξ 列为 0、时间列不为 0）；上下文和时间开着时整条输出在 0.25 周期网格切分上 composed = direct（携带 ξ 和挪过的时间原点）；
BE 界在 s_B 顶到上限时仍成立；缺上下文时报错；空间池化一并池化上下文；TF 拿同样的上下文并沿预测携带；参数配平；
双势阱 tilt_drift 阳性对照（A = 0 时和以前同一条路径、带时间时拒绝不带时刻的右端）；混合数据（清单、scoped、抽样、验证、
标定名、σ_z 汇总、预登记、门）；变体、协议、后缀、run.py、任务环境；数据读入时 t0 < K 的帧补零并记无效。
"""
import dataclasses
import json
import math
import os

import numpy as np
import pytest
from pathlib import Path
import torch

from po_jepa import datasets, scene_context as sc
from po_jepa.actions import concatenate_action_segments
from po_jepa.baselines import TF_SCENE_ATTRIBUTE
from po_jepa.dynamics import SCENE_B_CAP_FACTOR, IntegratorConfig, ModalDynamics
from po_jepa.geometry import apply_spatial_transfer, build_spatial_transfer
from po_jepa.losses import partition_predictions
from po_jepa.model import POJEPA, ProjectionConfig, carried_operator
from po_jepa.runtime import checks, comparison, learning, scene_data, training
from po_jepa.spectral import GraphConfig, GraphSpectrum
from po_jepa import protocols, systems, variants

from test_be_bounded_expansion import E, STEP, be_config, make_be, step_bound
from test_inv_readout_inverse import CPU, ENVS, GRID, ROOT, TOOLS, load_module, make_controls, make_z
from test_inv_readout_inverse import durations as times
from test_cnorm_switches import LADDER, MAIN, _run_py, tree, write_cal  # noqa: F401  (fixture)
from test_lf_lifted_flow import paint, relative, split_pair, stress

T = (1., 2., 4., 8.)
SPEC = dict(dim=8, width=16, hidden=32)


def make_ctx(frames=4, time="on", lifted="drive", seed=1703, transport="off"):
    torch.manual_seed(seed)
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E, fixed_modes=True)
    return POJEPA(ProjectionConfig(E, 64, readout="residual", readout_inverse="b"), GraphSpectrum(graph),
                  ModalDynamics(be_config("position", lifted_flow=lifted, scene_modulation="on", action_transport=transport)),
                  IntegratorConfig(**checks.load_protocol()["model"]["integrator"]), scene=dict(frames=frames, time=time, **SPEC))


def scene_obs(b, frames=4, *, seed=3, origin=None, valid=None, tokens=64):
    g = torch.Generator().manual_seed(seed)
    origin = torch.arange(b, dtype=torch.float64)*3+5 if origin is None else origin
    if frames == 0:
        return sc.SceneObservation(None, None, None, origin)
    valid = torch.ones(b, frames, dtype=torch.bool) if valid is None else valid
    return sc.SceneObservation(torch.randn(b, frames, tokens, E, generator=g), torch.rand(b, frames, 2, generator=g)-.5, valid, origin)


def observed(b, frames=4, *, seed=0, **kw):
    z = make_z(b, seed=seed)
    return sc.attach(z, scene_obs(b, frames, **kw))


def paint_scene(model, seed=11, scale=.5):
    """把 ξ 列、增益输出层打开（初值时 ξ 不起作用、s_G = s_B = 1，有些错误看不出来）。"""
    paint(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.scene_modulation.parameters():
            p.add_(torch.randn(p.shape, generator=g)*scale)
    return model.eval()


# ---------- 1. 关时逐位不变、初值中性 ----------

def test_off_builds_and_attaches_nothing():
    model = make_be("position", lifted_flow="drive")
    assert model.scene_encoder is None and model.scene_modulation is None and model.dynamics.config.scene_modulation == "off"
    assert not any("scene" in name for name, _ in model.named_parameters())
    z = make_z(3)
    rows = [z[i:i+1] for i in range(3)]
    joined = sc.cat_observations(rows)
    assert torch.equal(joined, torch.cat(rows)) and sc.observation(joined) is None
    index = torch.tensor([2, 0])
    assert torch.equal(sc.select_rows(z, index), z.index_select(0, index)) and sc.observation(sc.select_rows(z, index)) is None
    with torch.no_grad():
        out = model(z, make_controls([1., 2., 4.]), times(1., 2., 4.), GRID)
    assert carried_operator(out).scene is None
    with pytest.raises(ValueError, match="exactly when"):
        POJEPA(ProjectionConfig(E, 64, readout="residual", readout_inverse="b"), model.spectrum, ModalDynamics(be_config(
            "position", lifted_flow="drive")), model.integrator, scene=dict(frames=4, time="on", **SPEC))
    with pytest.raises(ValueError, match="lifted flow"):
        be_config("position", scene_modulation="on")


@pytest.mark.parametrize("frames,time", [(4, "off"), (8, "on"), (0, "on")])
def test_neutral_init(frames, time):
    model = make_ctx(frames, time)
    base = make_be("position", lifted_flow="drive")
    shared = {k: v for k, v in model.state_dict().items() if not k.startswith(("scene_encoder", "scene_modulation"))}
    assert shared.keys() == base.state_dict().keys() and all(torch.equal(v, base.state_dict()[k]) for k, v in shared.items())
    module = model.scene_modulation
    weight = module.condition.weight
    dim = 8 if frames else 0
    assert torch.equal(weight[:, :dim], torch.zeros_like(weight[:, :dim]))
    assert (weight[:, dim:].abs().sum() > 0) == (time == "on")
    z = observed(2, frames)
    schedule = model.scene_schedule(z, None)
    terms = schedule.terms(None)
    assert torch.equal(terms.action_gain, torch.ones(2)) and torch.equal(terms.b_scale, torch.ones(2))
    if time == "off":
        assert torch.equal(terms.g, torch.zeros_like(terms.g))        # 只开上下文：初值时 ξ 完全不起作用
    else:
        assert terms.g.abs().sum() > 0                                 # 时间列 Xavier：初值中性（不偏向“规律不随时间变”）
    caps = model.dynamics.bounded_maps()[1]
    base_caps = base.dynamics.bounded_maps()[1]
    assert caps[-2:] == pytest.approx(tuple(c*SCENE_B_CAP_FACTOR for c in base_caps[-2:]))
    assert caps[:-2] == base_caps[:-2]


def test_only_context_at_init_differs_from_base_only_by_the_b_cap():
    """只开上下文、初值：和不开时同一组权重，输出只差 B 上限除以 √2 的那一点（相对运动量 < 1e-3）。"""
    base = make_be("position", lifted_flow="drive").eval()
    model = make_ctx(4, "off").eval()
    z = make_z(4)
    with torch.no_grad():
        a = base(z, make_controls(list(T)), times(*T), GRID)
        b = model(sc.attach(z.clone(), scene_obs(4)), make_controls(list(T)), times(*T), GRID)
    assert relative(a, b, a-z) < 1e-3


# ---------- 2. 分段 = 直接、携带 ----------

@pytest.mark.parametrize("frames,time,lifted", [(4, "on", "drive"), (8, "off", "drive"), (0, "on", "on"), (4, "on", "on")])
def test_composed_equals_direct_with_context_and_time(frames, time, lifted):
    model = paint_scene(make_ctx(frames, time, lifted))
    z, controls, total = observed(4, frames), make_controls(list(T)), times(*T)
    with torch.no_grad():
        for fraction in (.5, .25, .75):
            pair, tau, sigma = split_pair(controls, total, fraction)
            direct = model(z, concatenate_action_segments(pair.first, pair.second), total, GRID)
            first = model(z, pair.first, tau, GRID)
            schedule = carried_operator(first).scene
            assert torch.equal(schedule.time_origin, sc.observation(z).time_origin+tau)      # 时间原点挪到这一段的终点
            composed = model(first, pair.second, sigma, GRID)
            assert relative(composed, direct, direct-z) < 1e-5, fraction
        for k in (1, 2, 3):
            rows = [i for i, t in enumerate(T) if t/2**k >= STEP]
            index = torch.tensor(rows)
            part = partition_predictions(model, sc.select_rows(z, index), make_controls([T[i] for i in rows]), total[index]/2,
                                         total[index]/2, torch.full((len(rows),), k), GRID)
            assert relative(part.composed, part.direct, part.direct-z[index]) < 1e-5, k


def test_wrong_time_breaks_the_identity_and_time_matters():
    """对照：时间开着时，接着预测用错的时间原点（不挪到 t0 + τ）缺陷明显；时间原点、上下文帧都真的改变输出。"""
    model = paint_scene(make_ctx(4, "on"))
    z, controls, total = observed(4), make_controls(list(T)), times(*T)
    with torch.no_grad():
        pair, tau, sigma = split_pair(controls, total, .5)
        direct = model(z, controls, total, GRID)
        first = model(z, pair.first, tau, GRID)
        operator = carried_operator(first)
        stale = dataclasses.replace(operator, scene=dataclasses.replace(operator.scene, time_origin=sc.observation(z).time_origin))
        wrong = model(first.detach().clone(), pair.second, sigma, GRID, operator=stale)
        assert relative(wrong, direct, direct-z) > 1e-4
        later = model(sc.attach(z.clone(), dataclasses.replace(sc.observation(z), time_origin=sc.observation(z).time_origin+3)),
                      controls, total, GRID)
        other = model(sc.attach(z.clone(), scene_obs(4, seed=99, origin=sc.observation(z).time_origin)), controls, total, GRID)
        assert relative(later, direct, direct-z) > 1e-4 and relative(other, direct, direct-z) > 1e-4


def test_missing_or_mismatched_context_is_refused():
    model = paint_scene(make_ctx(4, "on"))
    controls, total = make_controls([1., 2.]), times(1., 2.)
    with torch.no_grad():
        with pytest.raises(ValueError, match="carries no context"):
            model(make_z(2), controls, total, GRID)
        with pytest.raises(ValueError, match="context frames"):
            model(observed(2, 8), controls, total, GRID)
        first = model(observed(2), controls, total, GRID)
        stranger = paint_scene(make_ctx(4, "on"))
        with pytest.raises(ValueError, match="scene schedule of this model"):
            stranger(first, controls, total, GRID)
    with pytest.raises(ValueError, match="batch"):
        sc.attach(make_z(3), scene_obs(2))
    with pytest.raises(ValueError, match="time_origin"):
        sc.SceneObservation(None, None, None, torch.tensor([-1.], dtype=torch.float64))
    with pytest.raises(ValueError, match="some rows"):
        sc.cat_observations([observed(1), make_z(1)])
    with pytest.raises(ValueError, match="different shapes"):
        sc.cat_observations([observed(1, 4), observed(1, 8)])


def test_cat_select_and_spatial_transfer_carry_the_context():
    a, b = observed(2, seed=1), observed(3, seed=2, origin=torch.tensor([1., 2., 3.], dtype=torch.float64))
    joined = sc.cat_observations([a, b])
    value = sc.observation(joined)
    assert torch.equal(value.frames, torch.cat((sc.observation(a).frames, sc.observation(b).frames)))
    assert value.time_origin.tolist() == sc.observation(a).time_origin.tolist()+[1., 2., 3.]
    picked = sc.observation(sc.select_rows(joined, torch.tensor([4, 0])))
    assert torch.equal(picked.frames[0], value.frames[4]) and torch.equal(picked.actions[1], value.actions[0])
    assert picked.time_origin.tolist() == [3., value.time_origin[0].item()]
    transfer = build_spatial_transfer(GRID, target_height=4, target_width=4)
    pooled = apply_spatial_transfer(a, transfer)
    carried = sc.observation(pooled)
    assert carried.frames.shape == (2, 4, 16, E)
    assert torch.equal(carried.frames, apply_spatial_transfer(sc.observation(a).frames, transfer))
    assert torch.equal(carried.time_origin, sc.observation(a).time_origin) and torch.equal(carried.valid, sc.observation(a).valid)
    assert sc.observation(apply_spatial_transfer(make_z(2), transfer)) is None


def test_scene_encoder_ignores_invalid_transitions():
    """t0 < K：无效的转移不进平均（把无效槽的帧和动作换掉，ξ 逐位不变）；全无效时只剩静态槽（只看起点帧）。"""
    model = paint_scene(make_ctx(4, "off"))
    valid = torch.tensor([[False, False, True, True], [False]*4])
    z = make_z(2)
    value = scene_obs(2, valid=valid)
    frames, actions = value.frames.clone(), value.actions.clone()
    frames[0, 0] = 7.; actions[0, :1] = 3.                 # 槽 0 无效：帧 0 只进槽 0（槽 1 也无效：帧 1 只进槽 0、1）
    frames[0, 1] = -2.; actions[0, 1] = -3.
    frames[1] = 5.; actions[1] = 1.
    encoder = model.scene_encoder
    with torch.no_grad():
        xi = encoder(z, value)
        changed = encoder(z, dataclasses.replace(value, frames=frames, actions=actions))
        static = encoder(z[1:], sc.SceneObservation(torch.zeros(1, 4, 64, E), torch.zeros(1, 4, 2), torch.zeros(1, 4, dtype=torch.bool),
                                                    value.time_origin[1:]))
    assert torch.equal(xi, changed) and torch.allclose(xi[1:], static, rtol=0, atol=1e-6)   # 后者只差 batch 大小带来的舍入


def test_scales_multiply_exactly_the_b_and_drive_paths():
    """s_B → 0 等于把 B 网络输出层置零；s_G → 0 等于把模态驱动输出层置零（两个尺度只乘在各自那一条路径上）。"""
    model = paint_scene(make_ctx(4, "off"))
    z, controls, total = observed(2), make_controls([1., 2.]), times(1., 2.)
    for column, net in ((1, "token_b_net"), (0, "modal_drive_net")):
        scaled, zeroed = make_ctx(4, "off"), make_ctx(4, "off")
        scaled.load_state_dict(model.state_dict()); zeroed.load_state_dict(model.state_dict())
        with torch.no_grad():
            scaled.scene_modulation.gain[2].weight.zero_()
            scaled.scene_modulation.gain[2].bias.zero_()
            scaled.scene_modulation.gain[2].bias[column] = -60.          # 另一个尺度两边都是 1
            zeroed.scene_modulation.gain[2].weight.zero_()
            zeroed.scene_modulation.gain[2].bias.zero_()
            getattr(zeroed.dynamics, net)[2].weight.zero_(); getattr(zeroed.dynamics, net)[2].bias.zero_()
            a = scaled.eval()(z, controls, total, GRID)
            b = zeroed.eval()(z, controls, total, GRID)
            full = model(z, controls, total, GRID)
        assert relative(a, b, full-z) < 1e-6, net
        assert relative(full, b, full-z) > 1e-4, net


@pytest.mark.parametrize("boundary", ["periodic", "zero"])
def test_action_gain_scales_the_transport_velocity(boundary):
    """动作搬运（TRN）开着时 s_G 也乘搬运速度 v = s_G·G a：lf（没有模态驱动）上 s_G → 0 等于把 G 置零；
    搬运一步里增益 c 等于把动作乘 c（v 对 a 线性，和实现无关的对照）。"""
    def build():
        model = make_ctx(4, "on", lifted="on", transport=boundary)
        with torch.no_grad():
            model.dynamics.transport.gain.copy_(torch.tensor([[.6, -.3], [.2, .5]]))
        return model
    model = paint_scene(build())
    with torch.no_grad():
        model.dynamics.transport.gain.copy_(torch.tensor([[.6, -.3], [.2, .5]]))
    z, controls, total = observed(2), make_controls([1., 2.]), times(1., 2.)
    scaled, zeroed = build(), build()
    scaled.load_state_dict(model.state_dict()); zeroed.load_state_dict(model.state_dict())
    with torch.no_grad():
        for m in (scaled, zeroed):
            m.scene_modulation.gain[2].weight.zero_(); m.scene_modulation.gain[2].bias.zero_()
        scaled.scene_modulation.gain[2].bias[0] = -60.                                 # s_G ≈ 0，s_B = 1
        zeroed.dynamics.transport.gain.zero_()                                         # s_G = s_B = 1，G = 0
        a, b, full = scaled.eval()(z, controls, total, GRID), zeroed.eval()(z, controls, total, GRID), model(z, controls, total, GRID)
    assert relative(a, b, full-z) < 1e-6
    assert relative(full, b, full-z) > 1e-4
    with torch.no_grad():
        query = model.prepare_query(z, GRID)
        context, state = query.dynamics, query.initial_coefficients
        action, delta = torch.tensor([[.7, -.4], [.3, .9]]), torch.full((2,), .25, dtype=torch.float64)
        gain = torch.tensor([1.7, .4])
        one = dataclasses.replace(context, scene_terms=dataclasses.replace(context.scene_terms, action_gain=torch.ones(2)))
        some = dataclasses.replace(context, scene_terms=dataclasses.replace(context.scene_terms, action_gain=gain))
        lhs = model.dynamics.apply_transport(state, action, some, delta)
        rhs = model.dynamics.apply_transport(state, gain[:, None]*action, one, delta)
    assert torch.allclose(lhs, rhs, rtol=1e-5, atol=1e-6) and not torch.allclose(lhs, model.dynamics.apply_transport(state, action, one, delta))


def test_scene_encoder_matches_an_independent_formula():
    model = paint_scene(make_ctx(4, "off"))
    encoder = model.scene_encoder
    z = make_z(2)
    value = scene_obs(2, valid=torch.tensor([[False, True, True, True], [True]*4]))
    silu = torch.nn.functional.silu
    with torch.no_grad():
        xi = encoder(z, value)
        for b in range(2):
            frames = [value.frames[b, j] for j in range(4)]+[z[b]]
            h = [encoder.project(f) for f in frames]
            slots = []
            for j in range(4):
                if value.valid[b, j]:
                    a = value.actions[b, j].expand(64, 2)
                    slots.append(silu(encoder.transition(torch.cat((h[j+1], h[j+1]-h[j], a), -1))).mean(0))
            slots.append(silu(encoder.transition(torch.cat((h[4], torch.zeros_like(h[4]), torch.zeros(64, 2)), -1))).mean(0))
            reference = encoder.head(torch.stack(slots).mean(0))
            assert torch.allclose(xi[b], reference, rtol=0, atol=1e-5)


# ---------- 3. BE 界 ----------

@pytest.mark.parametrize("seed", [0, 1])
def test_be_bound_holds_with_the_b_scale_at_its_cap(seed):
    """s_B 顶到 2（增益输出偏置 +20），B 网络权重放大到上限：三段携带滚动的潜在映射增益 ≤ Π(1 + h L_tot)。"""
    model = stress(paint_scene(make_ctx(4, "on")), seed)
    with torch.no_grad():
        model.scene_modulation.gain[2].bias.copy_(torch.tensor([1., 20.]))
    dynamics = model.dynamics
    z, controls, total = observed(2, seed=seed), make_controls([1., 2.], seed=seed), times(1., 2.)
    first_pair, tau1, rest = split_pair(controls, total, .25)
    second_pair, tau2, tau3 = split_pair(first_pair.second, rest, 1/3)
    pieces = ((first_pair.first, tau1), (second_pair.first, tau2), (second_pair.second, tau3))
    query = model.prepare_query(z, GRID)
    spectrum, schedule0 = query.spectrum, query.dynamics.scene
    assert torch.allclose(schedule0.terms(None).b_scale, torch.full((2,), 2.))
    from po_jepa.spectral import modal_analysis, modal_synthesis

    def flow(x):
        schedule = schedule0
        for piece, duration in pieces:
            initial = modal_analysis(x, spectrum.basis, model.dynamic_dim)
            initial = torch.cat((initial, x-modal_synthesis(initial, spectrum.basis, model.dynamic_dim)), dim=1)
            context = dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, GRID.coords, spectrum.complement_eigenvalue,
                                               model.cutoff_eigenvalue(spectrum), scene=schedule)
            x = model.synthesize(dynamics.integrate_segments(initial, piece, context, duration=duration, config=model.integrator).final, query)
            schedule = schedule.shifted(duration)
        return x
    x0 = query.projected.detach()
    with torch.no_grad():
        rollout = z
        for piece, duration in pieces:
            rollout = model(rollout, piece, duration, GRID)
        reached = flow(x0)
        assert relative(model.project_in(rollout), reached, reached-x0) < 1e-4
    details = {}
    gain, _ = comparison._jacobian_lanczos(flow, x0, 400, details)
    bounds = [step_bound(dynamics.expansion_rate, t) for t in (1., 2.)]
    assert details["converged"]
    assert all(g <= b*(1+1e-5) for g, b in zip(gain.tolist(), bounds)), (gain.tolist(), bounds)


def test_context_validation_bounds():
    model = paint_scene(make_ctx(4, "on"))
    query = model.prepare_query(observed(2), GRID)
    context = query.dynamics
    bad = dataclasses.replace(context, scene_terms=dataclasses.replace(context.scene_terms, b_scale=torch.full((2,), 2.5)))
    with pytest.raises(ValueError, match="s_B"):
        model.dynamics._validate_context(bad)
    with pytest.raises(ValueError, match="exactly when"):
        model.dynamics._validate_context(dataclasses.replace(context, scene=None))
    with pytest.raises(ValueError, match="exactly when"):
        model.dynamics.prepare_context(query.projected, query.spectrum.eigenvalues, query.spectrum.basis, GRID.coords,
                                       query.spectrum.complement_eigenvalue, model.cutoff_eigenvalue(query.spectrum))

    # CTX1 P3-6：inf、错精度、错设备类型的调制量和起点时间都拒绝（以前 inf 能过 ≥ 0 的检查）
    terms = context.scene_terms
    for name, value in (("action_gain", torch.full((2,), math.inf)), ("g", terms.g.double()), ("b_scale", torch.full((2,), math.nan)),
                        ("g", torch.full_like(terms.g, -math.inf))):
        with pytest.raises(ValueError, match="scene "+name):
            model.dynamics._validate_context(dataclasses.replace(context, scene_terms=dataclasses.replace(terms, **{name: value})))
    with pytest.raises(ValueError, match="condition_eigenvalues"):
        model.dynamics._validate_context(dataclasses.replace(
            context, condition_eigenvalues=torch.full_like(context.condition_eigenvalues, math.inf)))
    module, xi, origin = context.scene.module, context.scene.scene, context.scene.time_origin
    for bad_origin in (origin.float(), torch.tensor([5., math.inf], dtype=torch.float64), origin[None], origin[:0],
                       origin.clone().requires_grad_(True)):
        with pytest.raises(ValueError, match="time origin"):
            sc.SceneSchedule(xi, bad_origin, module)
    for bad_xi in (None, xi.double(), xi[:1], torch.full_like(xi, math.nan), xi[:, :-1]):
        with pytest.raises(ValueError, match="xi"):
            sc.SceneSchedule(bad_xi, origin, module)
    with pytest.raises(TypeError):
        sc.SceneSchedule(xi, origin, model.dynamics)
    only_time = paint_scene(make_ctx(0, "on")).prepare_query(observed(2, 0), GRID).dynamics.scene
    with pytest.raises(ValueError, match="xi"):
        sc.SceneSchedule(xi, only_time.time_origin, only_time.module)
    sc.SceneSchedule(xi, origin, module)                                             # 好的照样能建


# ---------- 4. TF ----------

def tf(frames=4, time="on"):
    from po_jepa.baselines import TokenTransformer, TransformerSpec
    torch.manual_seed(1703)
    spec = TransformerSpec(encoder_dim=E, action_dim=2, width=32, layers=1, heads=2, feedforward=64, residual=True)
    model = TokenTransformer(spec, scene=dict(frames=frames, time=time, **SPEC) if frames or time == "on" else None).eval()
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():                                                            # 残差读出零初始化：挪开，否则输出恒为 Z
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g)*.1)
    return model


def test_transformer_off_parameters_unchanged():
    from po_jepa.baselines import TokenTransformer, TransformerSpec
    spec = TransformerSpec(encoder_dim=E, action_dim=2, width=32, layers=1, heads=2, feedforward=64, residual=True)
    torch.manual_seed(1703)
    plain = TokenTransformer(spec)
    torch.manual_seed(1703)
    model = TokenTransformer(spec, scene=dict(frames=8, time="on", **SPEC))
    assert all(torch.equal(p, model.state_dict()[k]) for k, p in plain.state_dict().items())   # 原有参数初值不变
    assert {k.split(".")[0] for k in set(model.state_dict())-set(plain.state_dict())} == {"scene_encoder", "scene_embed", "time_embed"}


def test_transformer_reads_the_same_context_and_carries_it():
    plain, model = tf(0, "off"), tf(4, "on")
    assert set(plain.state_dict()) < set(model.state_dict())
    assert plain.scene_encoder is None and model.scene_encoder is not None and model.time_embed is not None
    z, controls, total = observed(2), make_controls([1., 2.]), times(1., 2.)
    with torch.no_grad():
        out = model(z, controls, total, GRID)
        xi, origin, owner = getattr(out, TF_SCENE_ATTRIBUTE)
        assert owner is model and torch.equal(origin, sc.observation(z).time_origin+total)
        again = model(out, controls, total, GRID)                                   # 接着预测：沿用 ξ 和终点时刻
        assert torch.equal(getattr(again, TF_SCENE_ATTRIBUTE)[1], origin+total)
        shifted = model(sc.attach(z.clone(), dataclasses.replace(sc.observation(z), time_origin=origin)), controls, total, GRID)
        assert not torch.equal(shifted, out)
        with pytest.raises(ValueError, match="carries no context"):
            model(make_z(2), controls, total, GRID)
        assert not hasattr(plain(make_z(2), controls, total, GRID), TF_SCENE_ATTRIBUTE)


@pytest.mark.parametrize("frames,time", [(4, "on"), (0, "on"), (8, "off")])
def test_bounded_expansion_snapshot_uses_the_scene_schedule(frames, time):
    """CTX1 P2-5：稳定性快照的潜在映射带主预测同一份调制日程（以前漏传，latent 一项整段报错）；g 列开着时不算不起作用的参数。"""
    model = paint_scene(make_ctx(frames, time))
    z = observed(2, frames)
    record = comparison.bounded_expansion_snapshot(model, z, make_controls([1., 2.]), times(1., 2.), GRID)
    assert not any(k.endswith("_error") for k in record), {k: v for k, v in record.items() if k.endswith("_error")}
    assert record["latent_bound_exceeded"] is False and not any("condition_trunk" in k for k in record["inactive_parameters"])
    flow, x = comparison.latent_flow(model, z, make_controls([1., 2.]), times(1., 2.), GRID)
    other = sc.attach(z.clone(), dataclasses.replace(sc.observation(z), time_origin=sc.observation(z).time_origin+7.))
    if frames:
        other = sc.attach(z.clone(), dataclasses.replace(scene_obs(2, frames, seed=9), time_origin=sc.observation(z).time_origin))
    moved, _ = comparison.latent_flow(model, other, make_controls([1., 2.]), times(1., 2.), GRID)
    with torch.no_grad():
        assert not torch.allclose(flow(x), moved(x))                                  # 日程确实进了潜在映射
    plain = comparison.bounded_expansion_snapshot(paint(make_be(lifted_flow="drive")), make_z(2), make_controls([1., 2.]),
                                                  times(1., 2.), GRID)
    assert "dynamics.condition_trunk.0.weight[:, 1:]" in plain["inactive_parameters"]   # 关时照旧计 g 的列
    # CTX1-fix1 复审 P2：graph_response 固定 ξ（只让图谱重建）；带 ξ 时另记重新推断 ξ 的 scene_graph_response；关时没有这些键
    assert not {"graph_response_scene", "scene_graph_response", "latent_fd_scene"} & set(plain)
    assert "scene_schedule" not in vars(model) and record["graph_response_scene"].startswith("xi and start time fixed")
    assert ("scene_graph_response" in record) == ("latent_fd_scene" in record) == (frames > 0)
    if frames:
        assert record["scene_graph_response"] != record["graph_response"]               # ξ 的反馈确实被分开了
        with torch.no_grad():
            model.scene_encoder.head.weight.zero_()                                      # ξ 恒为偏置：两种量法逐位相同
        constant = comparison.bounded_expansion_snapshot(model, z, make_controls([1., 2.]), times(1., 2.), GRID)
        assert constant["scene_graph_response"] == constant["graph_response"]


def test_checkpoint_snapshot_off_unchanged_and_scene_spec_recorded():
    """CTX1 P1-1：关时 model_config 逐键和以前相同（没有 scene_modulation、projection.scene）；开时写完整规格，
    ctx4/ctx8、时间开/关互相读不进来（ctx4 和 ctx8 参数形状相同，只靠这个键区分）。"""
    plain = training._model_config(make_be(lifted_flow="drive"))
    assert "scene_modulation" not in plain["dynamics"] and "scene" not in plain["projection"]
    snapshots = {(k, t): training._model_config(make_ctx(k, t)) for k, t in ((4, "on"), (8, "on"), (4, "off"), (0, "on"))}
    for (k, t), snap in snapshots.items():
        assert snap["dynamics"]["scene_modulation"] == "on" and snap["projection"]["scene"] == dict(frames=k, time=t, **SPEC)
        stripped = dict(snap, dynamics={n: v for n, v in snap["dynamics"].items() if n != "scene_modulation"},
                        projection={n: v for n, v in snap["projection"].items() if n != "scene"})
        assert stripped == plain                                                     # 只多这两个键
    keys = list(snapshots)
    assert all(not training._same_native(snapshots[a], snapshots[b]) for a in keys for b in keys if a != b)


def test_transformer_checkpoint_records_the_scene_spec(monkeypatch, tmp_path):
    """CTX1 P1-1：TF 检查点关时没有 scene 键；开时写规格，规格不同的检查点读不进来。"""
    import sys
    from test_training import e06_case, e06_config, v4_loss_fields
    monkeypatch.setitem(sys.modules, "e06_training_script", training)
    _, batch = e06_case()
    config = e06_config(time_weight=0., space_weight=0., **v4_loss_fields())
    state = dict(kind="explicit_prepared_batches", next_batch_index=0,
                 query_generator_state=torch.Generator().manual_seed(2703).get_state())
    saved = {}
    for spec in ((4, "on"), (8, "on"), (0, "off")):
        model = tf(*spec)
        path = tmp_path/f"tf{spec[0]}{spec[1]}.pt"
        saved[spec] = path, comparison.save_checkpoint("matched_transformer", path, model, comparison.make_optimizer(model),
                                                       config, 0, state, batch.provenance)
    assert "scene" not in torch.load(saved[(0, "off")][0], weights_only=True)
    assert torch.load(saved[(4, "on")][0], weights_only=True)["scene"] == dict(frames=4, time="on", **SPEC)
    for source, target in (((4, "on"), (8, "on")), ((8, "on"), (4, "on")), ((0, "off"), (4, "on")), ((4, "on"), (0, "off"))):
        model = tf(*target)
        with pytest.raises(ValueError, match="configuration/source/runtime mismatch"):
            comparison.load_transformer_checkpoint(*saved[source], model, comparison.make_optimizer(model), batch.provenance)
    model = tf(4, "on")
    assert comparison.load_transformer_checkpoint(*saved[(4, "on")], model, comparison.make_optimizer(model),
                                                  batch.provenance).completed_steps == 0


# ---------- 5. 双势阱 tilt_drift 阳性对照 ----------

def test_tilt_drift_positive_control():
    system = systems.get("double_well")
    base, drift = variants.parse("double_well", "tilt=0.1"), variants.parse("double_well", "tilt=0.1,tilt_drift=0.2")
    q, u = np.array([.3, -.2]), np.array([.1, 0.])
    assert not system.time_dependent(base) and system.time_dependent(drift)
    assert np.array_equal(system.vfield_at(q, u, base, 1.234), system.vfield(q, u, base))
    with pytest.raises(ValueError, match="time dependent"):
        system.vfield(q, u, drift)
    t = 1.7
    expected = system.vfield(q, u, variants.parse("double_well", f"tilt={.1+.2*math.sin(2*math.pi*t/system.DRIFT_PERIOD)!r}"))
    assert np.allclose(system.vfield_at(q, u, drift, t), expected, rtol=0, atol=1e-12)
    assert system.DRIFT_PERIOD == pytest.approx(8.)
    assert system.time_dependent(variants.parse("double_well", "tilt_drift=0.01"))        # 任何非零幅度都随时间变


def test_tilt_drift_with_per_trajectory_parameters():
    """合并 PRAND 后：prand 和 tilt_drift 一起开时，轨迹用这条轨迹抽到的方程系数（variants.resolve），倾斜照样随时间变。"""
    system = systems.get("double_well")
    v = variants.parse("double_well", "prand=train,tilt_drift=0.2")
    old = datasets._set_for_tests(datasets.parse("double_well~prand=train,tilt_drift=0.2:2000"))
    try:
        got = system.variant_trajectory(7, v, ticks=3)
        resolved = variants.resolve("double_well", v, 7)
        assert resolved.prand is None and dict(resolved.params)["tilt_drift"] == .2 and dict(resolved.params)["a1"] != 1.
        assert np.array_equal(got, system.variant_trajectory(7, resolved, ticks=3))
        no_drift = variants.replace(resolved, params=tuple((k, 0. if k == "tilt_drift" else x) for k, x in resolved.params))
        assert not np.array_equal(got, system.variant_trajectory(7, no_drift, ticks=3))
    finally:
        datasets._set_for_tests(old)


def test_tilt_drift_trajectory_uses_the_stage_times():
    """一 tick 的 RK4（128 子步）对照独立写法：四个阶段的时刻 t、t + h/2、t + h/2、t + h。"""
    system = systems.get("double_well")
    v = variants.parse("double_well", "tilt=0.1,tilt_drift=0.3")
    old = datasets._set_for_tests(datasets.parse("double_well~tilt=0.1,tilt_drift=0.3:200"))
    try:
        q0 = np.array([.4, -.3])
        got = system.variant_trajectory(3, v, start=5, state=q0, ticks=1)[-1]
    finally:
        datasets._set_for_tests(old)
    from po_jepa.systems import PERIOD, applied_ticks, commanded_controls
    old = datasets._set_for_tests(datasets.parse("double_well~tilt=0.1,tilt_drift=0.3:200"))
    try:
        u = applied_ticks(3, v, commanded_controls(3))[5]
    finally:
        datasets._set_for_tests(old)
    f = lambda x, t: system.vfield_at(x, u, v, t)+system.wall(x)
    q, h = q0.copy(), PERIOD/128
    for sub in range(128):
        t = (5+sub/128)*PERIOD
        k1 = f(q, t); k2 = f(q+h*k1/2, t+h/2); k3 = f(q+h*k2/2, t+h/2); k4 = f(q+h*k3, t+h)
        q = q+h*(k1+2*k2+2*k3+k4)/6
    assert np.array_equal(got, q)


# ---------- 6. 混合数据 ----------

@pytest.fixture
def mixture(monkeypatch):
    components = (datasets.DatasetSpec("double_well", 500), datasets.parse("pendulum~tubelet=pair:500"))
    old_active = datasets._set_for_tests(components[0])
    old = datasets._set_mixture_for_tests(datasets.Mixture("unit", components))
    yield datasets.mixture()
    datasets._set_mixture_for_tests(old)
    datasets._set_for_tests(old_active)


def test_mixture_config_and_scoped(mixture):
    whole = datasets.load_mixture("classical9")
    assert whole.tag == "mix-classical9" and len(whole.components) == 9 and whole.components[0].tag == "double_well~prand=train-2000"
    assert len({c.system for c in whole.components}) == 9 and all((c.count, c.id_space) == (2000, None) for c in whole.components)
    assert mixture.component("pendulum~tubelet=pair-500") is mixture.components[1]
    with datasets.scoped(mixture.components[1]):
        assert datasets.active() is mixture.components[1]
    assert datasets.active() is mixture.components[0]
    with pytest.raises(RuntimeError):
        with datasets.scoped(mixture.components[1]):
            raise RuntimeError("boom")
    assert datasets.active() is mixture.components[0]
    with pytest.raises(ValueError, match="mixture"):
        with datasets.scoped(datasets.DatasetSpec("wave", 500)):
            pass
    with pytest.raises(ValueError, match="unknown mixture"):
        datasets.load_mixture("nope")


def test_classical9_uses_the_protocol_scene_strings():
    """排查报告 D1、D2、D5、E8，Jerry 2026-12-16 02:23 定 9 × 2000 条：每个场景一个数据集，物理参数逐轨迹随机（prand=train），
    非物理调节项是 protocols 的正式写法（推方块 policy=goal、二阶场景 tubelet=pair），2000 条的测试段 1800–1999。"""
    official = {datasets.parse(s+":500").system: datasets.parse(s+":500").knobs for s in protocols.DEFAULT_SCENES}
    whole = datasets.load_mixture("classical9")
    assert sorted(c.system for c in whole.components) == sorted(variants.PRAND) and len(whole.components) == 9
    for c in whole.components:
        assert c.count == 2000 and c.id_space is None and c.knobs.prand == "train" and c.knobs.params == (), c.tag
        assert dataclasses.replace(c.knobs, prand=None) == dataclasses.replace(official[c.system], params=()), c.tag
        assert c.split_range("test") == range(1800, 2000) and c.split_range("train") == range(0, 1600)
    # 双井的 drive 训练区间覆盖考卷验过的 gain=4 跨阱（E8），弹簧链的 drive 覆盖 drive=3（D1）
    assert variants.PRAND["double_well"]["drive"].hi >= 4. and variants.PRAND["spring_chain"]["drive"].lo <= 3. <= variants.PRAND["spring_chain"]["drive"].hi
    readout = comparison.FALSE_DAMPING_READOUT
    low = [t for t in readout["datasets"] if t in {c.tag for c in whole.components}]
    assert low == ["spring_chain~prand=train,tubelet=pair-2000", "wave~prand=train,tubelet=pair-2000", "pendulum~prand=train,tubelet=pair-2000"]
    for system in ("spring_chain", "wave", "pendulum"):
        assert f"{system} {variants.PARAMS[system]['damping'][0]:g}" in readout["selection"]


SUBSET = "pendulum~tubelet=pair:500of2000"


def test_subset_ids_sit_in_the_2000_splits():
    """排查报告 D5：500of2000 的训练段取 2000 条训练段的开头，验证、测试段取 2000 条验证、测试段的开头（测试编号 ≥ 1800）。"""
    sub, full, plain = datasets.parse(SUBSET), datasets.parse("pendulum~tubelet=pair:2000"), datasets.parse("pendulum~tubelet=pair:500")
    assert sub.tag == "pendulum~tubelet=pair-500of2000" and sub.size == "500of2000" and plain.size == "500" and sub != plain
    assert (sub.train, sub.validation, sub.test) == (plain.train, plain.validation, plain.test) == (400, 50, 50)
    assert sub.split_range("train") == range(0, 400)
    assert sub.split_range("validation") == range(1600, 1650) and sub.split_range("test") == range(1800, 1850)
    for name in ("train", "validation", "test"):
        assert set(sub.split_range(name)) <= set(full.split_range(name))
        assert all(sub.split_for(t) == name == full.split_for(t) for t in sub.split_range(name))
    assert list(sub.ids) == [*range(400), *range(1600, 1650), *range(1800, 1850)] and len(sub.ids) == 500
    assert [sub.train_id(i) for i in (0, 399)] == [0, 399]
    for bad in (400, 1599, 1650, 1799, 1850, 2000, -1, True, 1800.):
        with pytest.raises(ValueError):
            sub.check_id(bad)
        with pytest.raises(ValueError):
            sub.split_for(bad)
    for t in (0, 399, 1600, 1649, 1800, 1849):
        sub.check_id(t)
    # 测试起点、donor 和 2000 条数据集的同编号相同（轮换从测试段开头数，两边都从 1800 起）
    assert all(datasets.test_start_ticks(t, sub) == datasets.test_start_ticks(t, full) for t in sub.split_range("test"))
    assert all(datasets.donor_id(t, sub) in sub.split_range("test") for t in sub.split_range("test"))
    assert all(datasets.donor_id(t, sub) == datasets.donor_id(t, full) for t in range(1800, 1845))
    # 例外（Codex CTX2 P2-2）：最后 5 条在子集里回绕到段首（2000 条版是 1850–1854，不在子集里），起点仍相同
    assert [datasets.donor_id(t, sub) for t in range(1845, 1850)] == list(range(1800, 1805))
    assert [datasets.donor_id(t, full) for t in range(1845, 1850)] == list(range(1850, 1855))
    assert all(datasets.test_start_ticks(datasets.donor_id(t, sub), sub) == datasets.test_start_ticks(t, sub) for t in range(1845, 1850))
    assert datasets.validation_ids(sub) == [1600+int(i*2.5) for i in range(20)]
    assert datasets.parse(f"{sub.scene}:{sub.size}") == sub and datasets.parse("pendulum~tubelet=pair:500").id_space is None
    # 普通数据集的 hash 和加 id_space 以前相同（(system, count, variant) 三元组的 hash，Codex CTX2 P2-1）
    for count in datasets.COUNTS:
        spec = datasets.DatasetSpec("pendulum", count, "tubelet=pair")
        assert hash(spec) == hash(("pendulum", count, "tubelet=pair")) and spec == datasets.DatasetSpec("pendulum", count, "tubelet=pair", None)
    assert hash(sub) == hash(plain) and sub != plain and len({sub, plain}) == 2
    for text in ("pendulum:200of2000", "pendulum:500of8000", "pendulum:500of", "pendulum:2000of2000"):
        with pytest.raises(ValueError):
            datasets.parse(text)


def test_subset_trajectories_equal_the_2000_dataset():
    """子集的轨迹和 2000 条数据集的同编号逐位相同（随机流只由系统和编号决定），测试段的状态也对得上。"""
    from po_jepa import systems
    sub, full = datasets.parse("double_well~gain=4:500of2000"), datasets.parse("double_well~gain=4:2000")
    system = systems.get("double_well")
    paths = {}
    for spec in (sub, full):
        old = datasets._set_for_tests(spec)
        try:
            paths[spec.size] = [np.asarray(system.variant_trajectory(t, spec.knobs, ticks=4)) for t in (3, 1601, 1849)]
            if spec is sub:
                with pytest.raises(ValueError):
                    system.variant_trajectory(450, spec.knobs, ticks=4)
        finally:
            datasets._set_for_tests(old)
    assert all(np.array_equal(a, b) for a, b in zip(paths["500of2000"], paths["2000"]))


def test_subset_cache_identity_is_checked(tmp_path):
    """v7 缓存的报告和逐条 manifest 都记 id_space：普通 500 条的缓存不能冒充 500of2000（反过来也不行）。"""
    from po_jepa.runtime import data
    sub, plain = datasets.parse(SUBSET), datasets.parse("pendulum~tubelet=pair:500")

    def write(spec, root):
        root.mkdir()
        report = dict(mode="encode_v7", status="passed", system=spec.system, dataset_count=spec.count, variant=spec.variant,
                      **({"id_space": spec.id_space} if spec.id_space is not None else {}),
                      records=[dict(trajectory_id=t, manifest_sha256="0"*64) for t in spec.ids])
        (root/"report.json").write_text(json.dumps(report))
        (root/"COMPLETE.json").write_text(json.dumps(dict(report_sha256=data.cache.file_sha(root/"report.json"))))
    write(sub, tmp_path/"sub"); write(plain, tmp_path/"plain")
    for spec, own, other in ((sub, "sub", "plain"), (plain, "plain", "sub")):
        old = datasets._set_for_tests(spec)
        try:
            meta = data._v7_cache_metadata(tmp_path/own)
            assert set(meta["manifest_sha256_by_id"]) == set(spec.ids) and meta.get("id_space") == spec.id_space
            with pytest.raises(ValueError):
                data._v7_cache_metadata(tmp_path/other)
        finally:
            datasets._set_for_tests(old)


def test_subset_manifest_readers_check_id_space():
    """时间采样、长时程、空间采样三个 manifest 读取器核 id_space，encode_v7 写 manifest、报告时记它。cache.py 源码锁定（S18a 钉了
    SHA）不改：33 帧的逐条读取靠报告级的编号清单核对（_v7_cache_metadata）和 split 核对挡住，普通 500 条的缓存在子集下只有
    0–399 能读，那是同一批轨迹。"""
    from po_jepa.runtime import cache
    sub = datasets.parse(SUBSET)
    old = datasets._set_for_tests(sub)
    try:
        assert cache.split_for(1800) == "test" and cache.split_for(399) == "train"
        with pytest.raises(ValueError):
            cache.split_for(450)
    finally:
        datasets._set_for_tests(old)
    for path in ("src/po_jepa/runtime/timing_cache.py", "src/po_jepa/runtime/long_cache.py", "src/po_jepa/runtime/space_cache.py"):
        text = (ROOT/path).read_text(encoding="utf-8").replace(" ", "")
        assert 'm.get("id_space")!=spec.id_space' in text, path
    encode = (ROOT/"tools/encode_v7.py").read_text(encoding="utf-8")
    assert encode.count('**({"id_space": spec.id_space} if spec.id_space is not None else {}),') == 2
    # P2: encode_v7 lists the ids by spec.trajectory_ids() (D5 subsets: the three segments of the id space, as spec.ids)
    assert 'for t in spec.trajectory_ids() if t % total == index' in encode
    assert 'for tid in (t for t in spec.trajectory_ids() if spec.split_for(t) in splits)' in encode


def test_mixture_queries_validation_and_roots(mixture, tmp_path):
    from po_jepa.runtime import data
    rows = data.validation_queries()
    assert len(rows) == 2*10*20 and {q.dataset for q in rows} == {c.tag for c in mixture.components}
    for q in rows:
        with datasets.scoped(mixture.component(q.dataset)):
            assert q.trajectory_id in datasets.validation_ids()
    assert data.features_root(tmp_path, mixture.components[1]) == tmp_path/"pendulum~tubelet=pair-500"
    assert data.query_dataset(data.WindowQuery(0, 0, 1.)) is mixture.components[0]
    assert data.query_dataset(rows[-1]) is mixture.components[1]
    with pytest.raises(ValueError):
        data.MixtureWindowQuery(10_000, 0, 1., dataset="double_well-500")


def test_mixture_load_windows_dispatch(mixture, monkeypatch, tmp_path):
    from po_jepa.runtime import data
    seen = []
    monkeypatch.setattr(data, "_load_windows", lambda root, rows, **kw: seen.append((root, datasets.active().tag, list(rows)))
                        or [f"{datasets.active().tag}:{q.trajectory_id}" for q in rows])
    p = data.MixtureWindowQuery(datasets.validation_ids(mixture.components[1])[0], 0, 1., dataset=mixture.components[1].tag)
    d = data.MixtureWindowQuery(datasets.validation_ids()[0], 0, 1., dataset=mixture.components[0].tag)
    out = data.load_windows(tmp_path, [p, d, p], split="validation", device="cpu")
    assert out == [f"{mixture.components[1].tag}:{p.trajectory_id}", f"{mixture.components[0].tag}:{d.trajectory_id}",
                   f"{mixture.components[1].tag}:{p.trajectory_id}"]
    assert {(root.name, tag) for root, tag, _ in seen} == {(c.tag, c.tag) for c in mixture.components}


def test_mixture_cache_identity_and_job_key(mixture, monkeypatch, tmp_path):
    """CTX1 P1-2、P2-4：混合数据的缓存核验逐个数据集在 scoped 里读 <root>/<tag>；在外面把根目录当一个缓存核直接拒绝；
    job.json 写 mixture 键，plan_v7._job_env 读回。"""
    from po_jepa.runtime import data, v7jobs
    seen = []
    real = data.approved_cache_metadata
    monkeypatch.setattr(data, "_v7_cache_metadata", lambda root, splits: seen.append((root, datasets.active().tag, splits))
                        or dict(root=str(root)))
    identity = data.cache_identity(tmp_path, splits=("test",))
    assert identity == dict(mixture="unit", components={c.tag: dict(root=str(tmp_path/c.tag)) for c in mixture.components})
    assert seen == [(tmp_path/c.tag, c.tag, ("test",)) for c in mixture.components]
    with pytest.raises(ValueError, match="scoped"):
        real(tmp_path)
    job = v7jobs.with_variant(dict(condition="po_jepa_full", dataset=mixture.components[0].tag, seed=1703, updates=10))
    assert job["mixture"] == "unit"
    datasets._set_mixture_for_tests(None)
    try:
        assert "mixture" not in v7jobs.with_variant(dict(condition="po_jepa_full"))
    finally:
        datasets._set_mixture_for_tests(mixture)
    with pytest.raises(ValueError, match="transfer evaluation is not defined"):
        v7jobs.transfer_job(tmp_path, tmp_path/"out", torch.device("cpu"), "po_jepa_full", training_run=None, test_variant="g=2")


def test_mixture_evaluation_index_dispatch_and_donors(mixture, monkeypatch, tmp_path):
    """CTX1 P1-3：混合数据的测试索引逐个数据集取（带 dataset），窗口从 <root>/<tag> 在 scoped 里读，donor 在同一个数据集里，
    键、分组按数据集分开；普通查询在混合数据下拒绝。"""
    from po_jepa.runtime import evaluation
    seed = checks.model_seed()
    monkeypatch.setattr(checks, "model_seed", lambda: seed)                          # 每个键都重读协议，太慢
    index = evaluation.build_index()
    per = {}
    for spec in mixture.components:
        datasets._set_mixture_for_tests(None)
        old = datasets._set_for_tests(spec)
        try:
            per[spec.tag] = [(q.trajectory_id, q.start_tick, q.duration_cycles, q.grid_size, q.kind) for q in evaluation.build_index()]
        finally:
            datasets._set_for_tests(old)
            datasets._set_mixture_for_tests(mixture)
    assert all(isinstance(q, evaluation.MixtureEvaluationQuery) for q in index)
    for spec in mixture.components:
        assert [(q.trajectory_id, q.start_tick, q.duration_cycles, q.grid_size, q.kind) for q in index if q.dataset == spec.tag] == per[spec.tag]
    assert len({q.key("identity") for q in index}) == len(index) == sum(len(v) for v in per.values())
    q = next(q for q in index if q.dataset == mixture.components[1].tag and q.kind == "point")
    assert evaluation.query_from_dict(dataclasses.asdict(q)) == q
    assert "dataset" not in dataclasses.asdict(evaluation.EvaluationQuery(q.trajectory_id, q.start_tick, q.duration_cycles, 16, "point"))
    with datasets.scoped(mixture.components[1]):
        assert evaluation.donor_query(q) == dataclasses.replace(q, trajectory_id=datasets.donor_id(q.trajectory_id))
    seen = []
    monkeypatch.setattr(evaluation, "_load_test_window", lambda root, query, device: seen.append((root, datasets.active().tag, query)) or "w")
    assert evaluation.load_test_window(tmp_path, q, "cpu") == "w"
    assert seen == [(tmp_path/q.dataset, q.dataset, q)] and datasets.active() is mixture.components[0]
    with pytest.raises(ValueError, match="name their dataset"):
        evaluation.load_test_window(tmp_path, evaluation.EvaluationQuery(q.trajectory_id, q.start_tick, q.duration_cycles, 16, "point"), "cpu")
    with pytest.raises(ValueError):
        evaluation.MixtureEvaluationQuery(q.trajectory_id, q.start_tick, q.duration_cycles, 16, "point", dataset="wave-500")


def test_mixture_evaluation_run_writes_per_dataset_results(mixture, monkeypatch, tmp_path):
    """CTX1 P1-3：评测编排在混合数据下逐行按数据集读、记 dataset，分组和逐轨迹文件按数据集分开。"""
    from po_jepa.baselines import IdentityPredictor
    from po_jepa.runtime import evaluation
    seed = checks.model_seed()
    monkeypatch.setattr(checks, "model_seed", lambda: seed)                          # 每个键都重读协议，太慢
    index = evaluation.build_index()
    tid = index[0].trajectory_id
    queries = [q for q in index if q.trajectory_id == tid and q.start_tick == index[0].start_tick and q.duration_cycles == 1.
               and q.grid_size in (16, 8)]
    assert {q.dataset for q in queries} == {c.tag for c in mixture.components} and {q.kind for q in queries} == {"point", "pair"}
    loads = []
    def fake_load(features, query, device):
        loads.append((query.dataset, query.trajectory_id))
        return dataclasses.make_dataclass("W", ["inputs", "provenance"])(
            dataclasses.make_dataclass("I", ["trajectory_id"])(query.trajectory_id), dict(actual_manifest_sha256="m", query=query.dataset))
    monkeypatch.setattr(evaluation, "load_test_window", fake_load)
    monkeypatch.setattr(evaluation, "point_metrics", lambda model, w, donor, query, config: (
        {n: float(len(query.dataset)) for n in evaluation.metric_units("point", query.grid_size)}, {}))
    monkeypatch.setattr(evaluation, "pair_metrics", lambda model, w, query: (
        {n: float(len(query.dataset)) for n in evaluation.metric_units("pair", query.grid_size)}, {}))
    report = evaluation.run_prepared_evaluation(IdentityPredictor(E), "identity", tmp_path, tmp_path/"eval", None,
                                                queries=queries, device="cpu")
    assert report["counts"]["valid"] == len(queries)
    donors = {(d, t) for d, t in loads} - {(q.dataset, q.trajectory_id) for q in queries}
    for spec in mixture.components:
        with datasets.scoped(spec):
            assert (spec.tag, datasets.donor_id(tid)) in donors
    assert {g["dataset"] for g in report["groups"]} == {c.tag for c in mixture.components}
    for g in report["groups"]:
        assert g["window_weighted_mean"] == float(len(g["dataset"]))                # 不同数据集不混池
    for spec in mixture.components:
        record = json.loads((tmp_path/"eval/trajectories"/spec.tag/f"{tid:04d}.json").read_text())
        assert {r["query"]["dataset"] for r in record["records"]} == {spec.tag}


def test_mixture_sequence_and_off_path(mixture, monkeypatch):
    protocol = dict(randomness=dict(window_seed=2703), training=dict(updates_per_condition=50, microbatch=4),
                    queries=dict(jepa_duration_cycles=[1., 2., 4., 8.]))
    monkeypatch.setattr(learning.check, "load_protocol", lambda: protocol)
    sequence, _ = learning.make_query_sequence(protocol)
    rows = [q for batch in sequence for q in batch]
    tags = [q.dataset for q in rows]
    assert set(tags) == {c.tag for c in mixture.components} and 60 < tags.count(mixture.components[0].tag) < 140
    for q in rows:
        with datasets.scoped(mixture.component(q.dataset)):
            assert q.trajectory_id in datasets.active().split_range("train")
    old = datasets._set_mixture_for_tests(None)
    try:
        plain, _ = learning.make_query_sequence(protocol)
    finally:
        datasets._set_mixture_for_tests(old)
    generator = torch.Generator().manual_seed(2703)                                  # 关时：和原来的写法逐个相同
    expected = []
    for _ in range(50):
        for _ in range(4):
            tid = int(torch.randint(datasets.active().train, (), generator=generator))
            start = int(torch.randint(21, (), generator=generator))
            duration = [1., 2., 4., 8.][int(torch.randint(4, (), generator=generator))]
            expected.append((tid, start, duration))
    assert [(q.trajectory_id, q.start_tick, q.duration_cycles) for b in plain for q in b] == expected
    assert all(type(q).__name__ == "WindowQuery" for b in plain for q in b)


def test_mixture_calibration_name_gate_and_preregistration_key(tree, mixture, monkeypatch):
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf-drive")
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "4")
    assert checks.v7_calibration_path().name.startswith("mix-unit-u20000") and checks.v7_calibration_path().name.endswith("~lfd~ctx4.yaml")
    checks.require_structure_allowed("matched_transformer")
    monkeypatch.delenv(checks.SCENE_CONTEXT_ENV)
    checks.require_structure_allowed("matched_transformer")                         # 只开混合数据时 TF 也在同一份数据上训练
    monkeypatch.setenv(checks.STRUCTURE_ENV, "be")
    with pytest.raises(ValueError, match="混合数据"):
        checks.require_structure_allowed("po_jepa_full")


def test_sigma_z_pools_over_the_mixture(mixture, monkeypatch, tmp_path):
    from po_jepa.runtime import data, workflow
    reads = []

    def read_window(path, *, start_tick, duration_cycles, expected_split, device):
        reads.append((path.parent.name, path.name, datasets.active().tag))
        g = torch.Generator().manual_seed(len(reads))
        from types import SimpleNamespace
        return SimpleNamespace(inputs=SimpleNamespace(raw_z=torch.randn(1, 256, 1408, generator=g)))
    monkeypatch.setattr(data.cache, "read_window", read_window)
    config = dict(calibration=dict(sigma_z_ids=8, sigma_z_ticks=[0, 10]), model=dict(graph=dict(q_seed=1703, q_dim=16)))
    out = workflow.calibrate_sigma_z(tmp_path, config)
    assert len(reads) == 2*4*2 and {(r[0], r[2]) for r in reads} == {(c.tag, c.tag) for c in mixture.components}
    assert len(out["sigma_z_ids"]) == 8 and out["sigma_z"] > 0


# ---------- 7. 变体、协议、参数配平、入口 ----------

@pytest.mark.parametrize("frames,time,suffix", [("4", None, "~ctx4"), ("8", "on", "~ctx8~tin"), (None, "on", "~tin")])
def test_variant_protocol_and_models(tree, monkeypatch, frames, time, suffix):
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf-drive")
    if frames:
        monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, frames)
    if time:
        monkeypatch.setenv(checks.TIME_INPUT_ENV, time)
    variant = checks.v7_variant()
    assert checks.variant_suffix(variant).endswith("~lfd"+suffix) and checks.scene_on(variant)
    write_cal(tree, f"{LADDER}~lfd{suffix}.yaml", time_weight=0., space_weight=3.)
    protocol = checks.load_protocol()
    assert protocol["model"]["dynamics"]["scene_modulation"] == "on"
    assert protocol["model"]["scene"] == dict(frames=int(frames or 0), time=time or "off", **SPEC)
    model, _ = comparison.build_condition("po_jepa_full", CPU)
    assert (model.scene_encoder is not None) == bool(frames) and model.scene_modulation.time == (time == "on")
    assert training._model_config(model)["dynamics"]["scene_modulation"] == "on"
    transformer, _ = comparison.build_condition("matched_transformer", CPU)
    assert transformer.scene_spec == protocol["model"]["scene"]
    choice = comparison.choose_architecture()
    assert choice["matched"]
    for condition in ("po_jepa_time_only", "identity"):
        with pytest.raises(ValueError):
            checks.require_variant_allowed(condition)


def test_defaults_add_no_key_and_bad_values(tree, monkeypatch):
    write_cal(tree, f"{LADDER}.yaml")
    base_variant, base = checks.v7_variant(), checks.load_protocol()
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "0")
    monkeypatch.setenv(checks.TIME_INPUT_ENV, "off")
    assert checks.v7_variant() == base_variant and checks.load_protocol() == base
    assert "scene" not in base["model"] and "scene_modulation" not in base["model"]["dynamics"]
    for env, message in ((dict(PO_JEPA_SCENE_CONTEXT="4"), "lifted-flow"), (dict(PO_JEPA_SCENE_CONTEXT="6"), "must be one of"),
                         (dict(PO_JEPA_STRUCTURE="lf", PO_JEPA_TIME_INPUT="yes"), "must be one of")):
        with monkeypatch.context() as m:
            for k, v in env.items():
                m.setenv(k, v)
            with pytest.raises(ValueError, match=message):
                checks.v7_variant()


def test_run_py_passes_and_refuses(monkeypatch, tmp_path):
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "matched_transformer", *MAIN, "--structure", "lf-drive",
                         "--scene-context", "8", "--time-input", "on")
    assert code == 0 and (seen[-1]["PO_JEPA_SCENE_CONTEXT"], seen[-1]["PO_JEPA_TIME_INPUT"]) == ("8", "on")
    code, seen = _run_py(monkeypatch, tmp_path, "calibrate", *MAIN, "--structure", "lf", "--mixture", "classical9")
    assert code == 0 and seen[-1]["PO_JEPA_MIXTURE"] == "classical9"
    code, seen = _run_py(monkeypatch, tmp_path, "calibrate", *MAIN)
    assert code == 0 and not {"PO_JEPA_SCENE_CONTEXT", "PO_JEPA_TIME_INPUT", "PO_JEPA_MIXTURE"} & set(seen[-1])
    assert seen[-1]["PO_JEPA_DATASET"] == "double_well:2000"
    code, seen = _run_py(monkeypatch, tmp_path, "calibrate", *MAIN, "--structure", "lf", "--mixture", "classical9",
                         "--variant", "gain=4", "--trajectories", "500", "--id-space", "2000")     # D5：子集写法
    assert code == 0 and seen[-1]["PO_JEPA_DATASET"] == "double_well~gain=4:500of2000"
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "calibrate", *MAIN, "--id-space", "2000")                    # 2000 条不能再取子集
    for extra, env in ((("run", "--condition", "po_jepa_full", "--scene-context", "4"), None),             # 没开整体流结构
                       (("run", "--condition", "matched_transformer", "--structure", "lf"), None),           # 不开 CTX 时 TF 不收
                       (("run", "--condition", "po_jepa_full", "--structure", "lf"), dict(PO_JEPA_SCENE_CONTEXT="4")),   # 继承
                       (("equal-step", "--structure", "lf", "--scene-context", "4"), None)):
        with pytest.raises(SystemExit):
            _run_py(monkeypatch, tmp_path, *extra, *MAIN, env=env)


def test_job_env(tmp_path, monkeypatch):
    plan = load_module(TOOLS/"plan_v7.py", "plan_v7_ctx")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    job = dict(dataset="double_well-500", seed=1703, updates=20000)
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(job))
    plan._job_env(tmp_path/"a")
    assert (os.environ["PO_JEPA_SCENE_CONTEXT"], os.environ["PO_JEPA_TIME_INPUT"], os.environ["PO_JEPA_MIXTURE"]) == ("0", "off", "")
    (tmp_path/"b").mkdir()
    (tmp_path/"b/job.json").write_text(json.dumps(dict(job, mixture="classical9",
                                                       variant=dict(structure="lf-drive", scene_context="8", time_input="on"))))
    plan._job_env(tmp_path/"b")
    assert (os.environ["PO_JEPA_SCENE_CONTEXT"], os.environ["PO_JEPA_TIME_INPUT"], os.environ["PO_JEPA_MIXTURE"]) == ("8", "on", "classical9")


# ---------- 8. 数据读入 ----------

def test_observation_for_masks_the_frames_before_the_start(monkeypatch, tmp_path):
    raw = np.arange(33*4*3, dtype=np.float16).reshape(33, 4, 3)
    manifest = dict(controls=dict(starts_ticks=[0, 2, 5], ends_ticks=[2, 5, 32], values=[[.1, .2], [.3, .4], [.5, -.5]]))
    monkeypatch.setattr(scene_data.cache, "_read_complete_cache", lambda path: (raw, manifest, None))
    value = scene_data.observation_for(tmp_path, 2, 4, device="cpu")
    assert value.valid.tolist() == [[False, False, True, True]] and value.time_origin.tolist() == [2.]
    assert torch.equal(value.frames[0, :2], torch.zeros(2, 4, 3))
    assert torch.equal(value.frames[0, 2:], torch.from_numpy(raw[:2].astype(np.float32)))
    assert np.allclose(value.actions[0].numpy(), [[0, 0], [0, 0], [.1, .2], [.1, .2]])
    late = scene_data.observation_for(tmp_path, 7, 4, device="cpu")
    assert late.valid.all() and np.allclose(late.actions[0].numpy(), [[.3, .4], [.3, .4], [.5, -.5], [.5, -.5]])
    assert torch.equal(late.frames[0], torch.from_numpy(raw[3:7].astype(np.float32)))
    only_time = scene_data.observation_for(tmp_path, 7, 0, device="cpu")
    assert only_time.frames is None and only_time.time_origin.tolist() == [7.]
    with pytest.raises(ValueError, match="tile"):
        scene_data.tick_actions(dict(controls=dict(starts_ticks=[0, 3], ends_ticks=[2, 32], values=[[0, 0], [0, 0]])))


# ---------- 9. BE 预算 L 的仿真器规则（Jerry 2026-12-15 定） ----------

def rule_table_rate(scene):
    import yaml
    return float(yaml.safe_load(checks.EXPANSION_BUDGET_RATES.read_text(encoding="utf-8"))["rates"][scene])


def test_rate_table_matches_the_simulator_measurements():
    import yaml
    table = yaml.safe_load(checks.EXPANSION_BUDGET_RATES.read_text(encoding="utf-8"))
    measured, finite = {}, set(table["finite_perturbation"]["scenes"])
    exact = table["exact_sigma_max"]["scenes"]
    assert exact == {"wave~prand=train,tubelet=pair": "std"}       # 口径：完整状态（源位置随动作移动、画在帧上，Codex CTX4 P2-1）
    assert table["rates"]["wave~prand=train,tubelet=pair"] == 1.0546 and "wave~prand=train,tubelet=pair" not in table["power_iterations"]
    assert table["finite_perturbation"]["delta"] == .01 and finite == {s for s in table["rates"] if s.startswith(("bouncing_balls", "push"))}
    for name, digest in table["sources"].items():
        path = checks.EXPANSION_BUDGET_RATES.parent/name
        assert checks.data.cache.file_sha(path) == digest
        record = json.loads(path.read_text(encoding="utf-8"))
        for row in record["rows"]:
            scene = datasets.parse(row["dataset"].rsplit("-", 1)[0]+":"+row["dataset"].rsplit("-", 1)[1]).scene
            # 高维场第一轮跳过（在 other_scenes 里用块幂迭代量了）；接触场景只取有限扰动那份（中心差分那份不算）
            if "skipped" in row or (scene in finite) != ("delta" in record):
                continue
            # 精确 σ_max 的场景只取那份源文件、按登记的键读（只看场）；别的源文件里同场景的幂迭代下界不算（Codex CTX3 P2-1）
            if (scene in exact) != (name == table["exact_sigma_max"]["source"]):
                continue
            assert "delta" not in record or row["delta"] == .01
            measured[scene] = round(row[exact.get(scene, "std")]["T8"]["max"], 4)
    iterations = {}
    for name in table["sources"]:
        for row in json.loads((checks.EXPANSION_BUDGET_RATES.parent/name).read_text(encoding="utf-8"))["rows"]:
            if "iterations" in row and datasets.parse(row["dataset"].rsplit("-", 1)[0]+":"+row["dataset"].rsplit("-", 1)[1]).scene not in exact:
                iterations[datasets.parse(row["dataset"].rsplit("-", 1)[0]+":"+row["dataset"].rsplit("-", 1)[1]).scene] = \
                    row["iterations"]["max"]
    assert table["power_iterations"] == iterations and {"gray_scott", "wave~tubelet=pair"} <= set(iterations)
    analytic = set(table["analytic"])
    # 别处量的场景（MuJoCo 桌面沙盒）：核源文件 SHA，按登记的键从源文件读出发散率（不写死）
    external = {}
    for scene, entry in table["external"].items():
        path = checks.EXPANSION_BUDGET_RATES.parent/entry["source"]
        assert checks.data.cache.file_sha(path) == entry["sha256"] and entry["delta"] == .01
        value = json.loads(path.read_text(encoding="utf-8"))
        for part in entry["key"]:
            value = value[part]
        external[scene] = round(value, 4)
    assert set(external) == {"tabletop~tubelet=pair"}
    assert set(table["rates"]) == set(measured) | analytic | set(external) and not (analytic | set(external)) & set(measured)
    assert all(table["rates"][k] == v for k, v in {**measured, **external}.items()) and all(table["rates"][k] == 0. for k in analytic)
    assert {datasets.parse(s+":500").system for s in table["rates"]} == set(datasets.SYSTEMS)-set(getattr(datasets, "LAW_SYSTEMS", ()))     # 13 个场景都有；规律审计系统（DSET1/2）没量发散率，--expansion-budget sim 在它们上直接报错
    assert all(c.scene in table["rates"] for c in datasets.load_mixture("classical9").components)


@pytest.mark.parametrize("scene,expected", [("double_well:2000", .4), ("pendulum~tubelet=pair:2000", .77),
                                            ("cart_pole~tubelet=pair:2000", .51)])
def test_budget_rule_variant_protocol_and_preregistration(tree, monkeypatch, scene, expected):
    old = datasets._set_for_tests(datasets.parse(scene))
    try:
        write_cal(tree, checks.v7_calibration_path().name)
        base = checks.load_protocol()
        monkeypatch.setenv(checks.EXPANSION_BUDGET_RULE_ENV, "fixed")
        assert checks.load_protocol() == base and "expansion_budget_rule" not in checks.v7_variant()
        monkeypatch.setenv(checks.EXPANSION_BUDGET_RULE_ENV, "sim")
        write_cal(tree, checks.v7_calibration_path().name)
        variant = checks.v7_variant()
        assert variant["expansion_budget_rule"] == "sim" and checks.variant_suffix(variant).endswith("~Lsim")
        assert checks.v7_calibration_path().name.endswith("~Lsim.yaml")
        rule = checks.simulator_expansion_budget()
        assert rule["expansion_budget"] == expected
        assert rule["per_dataset_budget"]["pendulum~tubelet=pair"] == .77 and rule["per_dataset_budget"]["double_well"] == .4
        assert rule["per_dataset_budget"]["gray_scott"] == .4 and rule["power_iterations"]["gray_scott"] == 11
        assert rule["per_dataset_budget"]["bouncing_balls~restitution=0.7,tubelet=pair"] == .75
        assert rule["finite_perturbation"]["delta"] == .01 and "push" in rule["finite_perturbation"]["scenes"]
        top = rule["external"]["tabletop~tubelet=pair"]                              # 桌面沙盒：L 按同一规则从它的发散率算
        assert top["directions"] == 6 and top["tick_seconds"] == .125 and rule["per_dataset_budget"]["tabletop~tubelet=pair"] == \
            math.ceil(round(max(.4, 1.2*rule_table_rate("tabletop~tubelet=pair"))*100, 9))/100 == .99   # TT3：0.824 → 0.99
        protocol = checks.load_protocol()
        assert protocol["model"]["dynamics"]["expansion_budget"] == expected
        strip = lambda c: {**c, "model": {**c["model"], "dynamics": {k: v for k, v in c["model"]["dynamics"].items()
                                                                    if k != "expansion_budget"}}}
        assert strip(protocol) == strip(base)                                    # 只差 L 这一个键
        model, _ = comparison.build_condition("po_jepa_full", CPU)
        assert model.dynamics.config.expansion_budget == expected
    finally:
        datasets._set_for_tests(old)


def test_budget_rule_over_the_mixture_and_gates(tree, mixture, monkeypatch):
    monkeypatch.setenv(checks.EXPANSION_BUDGET_RULE_ENV, "sim")
    rule = checks.simulator_expansion_budget()
    assert set(rule["rates"]) == {"double_well", "pendulum~tubelet=pair"} and rule["expansion_budget"] == .77
    datasets._set_mixture_for_tests(datasets.load_mixture("classical9"))
    assert checks.simulator_expansion_budget()["expansion_budget"] == 1.27     # PRAND 后由波动精确 σ_max 1.0546 决定（以前 0.78；幂迭代下界时 0.86）
    datasets._set_mixture_for_tests(datasets.Mixture("x", (datasets.parse("double_well:500"), datasets.parse("double_well~tilt=0.3:500"))))
    with pytest.raises(ValueError, match="no simulator divergence rate"):
        checks.simulator_expansion_budget()
    monkeypatch.setenv(checks.BOUNDED_EXPANSION_ENV, "bec")
    with pytest.raises(ValueError):
        checks.v7_variant()


def test_run_py_budget_rule(monkeypatch, tmp_path):
    code, seen = _run_py(monkeypatch, tmp_path, "calibrate", *MAIN, "--expansion-budget-rule", "sim")
    assert code == 0 and seen[-1]["PO_JEPA_EXPANSION_BUDGET_RULE"] == "sim"
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN)
    assert code == 0 and "PO_JEPA_EXPANSION_BUDGET_RULE" not in seen[-1]
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, env=dict(PO_JEPA_EXPANSION_BUDGET_RULE="sim"))
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "equal-step", *MAIN, "--expansion-budget-rule", "sim")
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "calibrate", "--temporal-partition", "dyadic", "--expansion-budget-rule", "sim")


def test_wave_field_operator_matches_the_simulator_and_its_transpose():
    """CTX3（Codex P2-1）：波动 σ_max 的精确算法。场的 8 tick 线性流映射 A（按傅里叶模的 2×2）和模拟器的差分逐位一致（线性，
    相对误差 < 1e-10），Aᵀ 满足 ⟨Ax, y⟩ = ⟨x, Aᵀy⟩；源位置不受场扰动影响。"""
    from po_jepa import second_order
    budget = load_module(TOOLS/"lyapunov_budget.py", "lyapunov_budget_ctx")
    spec = datasets.parse("wave~prand=train,tubelet=pair:2000")
    old = datasets._set_for_tests(spec)
    try:
        system, v, wave = systems.get("wave"), spec.knobs, second_order.SYSTEMS["wave"]
        n2 = wave.N**2
        tid = 50
        path = np.asarray(system.variant_trajectory(tid, v, ticks=10), dtype=np.float64)
        A, At = budget.wave_field_operator(wave, variants.trajectory_params("wave", v, tid))
        rng = np.random.default_rng(0)
        x, y = rng.standard_normal(2*n2), rng.standard_normal(2*n2)
        e = np.concatenate((x, np.zeros(2))); h = 1e-4
        fd = (system.variant_trajectory(tid, v, start=2, state=path[2]+h*e, ticks=8)[-1]
              - system.variant_trajectory(tid, v, start=2, state=path[2]-h*e, ticks=8)[-1])/(2*h)
        assert np.linalg.norm(fd[:2*n2]-A(x)) < 1e-10*np.linalg.norm(fd[:2*n2]) and np.abs(fd[2*n2:]).max() == 0.
        assert abs(A(x)@y-x@At(y)) < 1e-12*abs(A(x)@y)
    finally:
        datasets._set_for_tests(old)


def test_wave_rate_is_not_the_power_iteration_lower_bound():
    """回归：两条轨迹上精确 σ_max 远高于旧幂迭代的下界（0.017）：只看场约 0.46，连源位置约 0.92（Codex CTX3 P2-1 的反例量级）。"""
    budget = load_module(TOOLS/"lyapunov_budget.py", "lyapunov_budget_ctx2")
    row = budget.measure(datasets.parse("wave~prand=train,tubelet=pair:2000"), 2, 64)
    assert row["std"]["T8"]["max"] > .85 and .4 < row["std_field_only"]["T8"]["max"] < row["std"]["T8"]["max"]
    # 数值钉住（轨迹 0、800；标准化尺度来自这两条）：改尺度、改窗口、丢源位置列都会动这两个数
    assert row["std"]["T8"]["max"] == pytest.approx(.9173468, abs=1e-5)
    assert row["std_field_only"]["T8"]["max"] == pytest.approx(.4640541, abs=1e-5)
    assert row["std"]["T8"]["windows"] == row["std_field_only"]["T8"]["windows"] == 50


@pytest.mark.parametrize("frames,time", [(4, "on"), (4, "off"), (32, "off"), (0, "on")])
def test_calibration_parameter_lock_accepts_the_scene_context(frames, time):
    """2026-12-20 vast learning-curve smoke: run.py calibrate with --scene-context 32 stopped in training._parameters
    ("complete predictor parameter names/order must remain unchanged and unique") because the scene modules were not
    listed. The lock now lists them last, in the model's own order; without a scene the list is unchanged."""
    from po_jepa.runtime import training
    model = make_ctx(frames, time)
    names = [n for n, _ in training._parameters(model)]
    assert names == [n for n, _ in model.named_parameters()]
    assert any(n.startswith("scene_modulation.") for n in names)
    assert any(n.startswith("scene_encoder.") for n in names) == (frames > 0)
    tail = [n for n in names if n.startswith("scene_")]
    assert names[-len(tail):] == tail                      # built after every other parameter


@pytest.mark.parametrize("frames,time", [(32, "off"), (4, "on"), (0, "on")])
def test_every_scene_parameter_has_a_monitoring_group(frames, time):
    """Codex P2-fix3 P1: after calibration passed _parameters, ctx32 training stopped at the first consistency_interval
    because monitors.group_of had no group for the scene modules. Every parameter of a scene model now has a group, and
    the scene groups appear exactly when the modules exist."""
    from po_jepa.runtime import monitors
    model = make_ctx(frames, time)
    groups = {monitors.group_of(n) for n, _ in model.named_parameters()}
    assert "scene_modulation" in groups
    assert ("scene_encoder" in groups) == (frames > 0)


def test_snapshot_origin_follows_the_registered_context(monkeypatch):
    """Stage 1 LC smoke 2026-12-20: the BE / INV / LF-4 snapshots hard-coded start tick 0, which is outside [32, 56] on a registered-context
    dataset, so LF-4 stopped ctx32 training at the first validation point (BE / INV only recorded an error). They now share one origin."""
    import re
    from po_jepa.runtime import data
    monkeypatch.setattr(data.datasets, "validation_ids", lambda: (7, 8, 9))
    monkeypatch.setattr(data.datasets, "registered_context", lambda: False)
    assert comparison._snapshot_origin() == (7, 0)                                  # other datasets: unchanged
    monkeypatch.setattr(data.datasets, "registered_context", lambda: True)

    def earliest(trajectory_id):
        if trajectory_id == 7:
            raise ValueError("no usable prediction start")
        return {8: 41, 9: 32}[trajectory_id]
    monkeypatch.setattr(data.datasets, "earliest_start", earliest)
    assert comparison._snapshot_origin() == (8, 41)                                 # first trajectory with a usable start
    monkeypatch.setattr(data.datasets, "earliest_start", lambda i: (_ for _ in ()).throw(ValueError("none")))
    with pytest.raises(ValueError, match="no validation trajectory has a usable start"):
        comparison._snapshot_origin()
    source = Path(comparison.__file__).read_text(encoding="utf-8")
    assert not re.search(r"WindowQuery\([^)]*validation_ids\(\)\[0\],\s*0,", source)
    assert source.count("WindowQuery(*_snapshot_origin(), duration)") == 3

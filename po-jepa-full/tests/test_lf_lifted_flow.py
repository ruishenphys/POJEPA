"""LF 整体流结构（2026-12-14，Jerry 卡上定全套；方案 unified-plan/formal-method/2026-12-14_formal-method-proposal.md，docs/segments/LF.md）。

验收项（协调者转述的 Jerry 要求）：整条输出在 0.25 周期网格切分上 composed = direct（float32，二等分和 2^k 等分）、零时长恒等、
重启精确、BE 界沿携带算子的多段滚动成立、参数量和 TF 配平。另核：流读出对照独立写法、B(Y_t) 每步按当前状态重算、上下文不存 X_0、
模态驱动 Ψβ(λ)a 初始为 0 且落在 span(Ψ)、B1 互斥、携带算子的网格/batch 核对、变体/标定名/协议/λ_t = 0、训练只算三次 Φ、
标定只标 λ_s、监测只看空间项、验证点自检通过和失败、run.py、任务表、汇总标签、工具拒绝。
默认关时逐位不变：旧测试（test_be_bounded_expansion、test_dynamics、test_model、test_inv_readout_inverse 等）照旧通过；
和基底 45f3df5 的单线程逐位对照（前向、零时长、两步训练、全部参数、随机数状态）在交接里记。
"""
import dataclasses
import json
import math
import os

import pytest
import torch
from torch.nn import functional

from po_jepa.actions import concatenate_action_segments, split_action_segments
from po_jepa.dynamics import LF_RESIDUAL_Y_CAP, LIFTED_BOUNDED_MAPS, DynamicsConfig, bounded_map_names
from po_jepa.geometry import regular_grid
from po_jepa.losses import LossConfig, partition_predictions
from po_jepa.model import (CARRIED_OPERATOR_ATTRIBUTE, PAINTER_SPEC, POJEPA, CarriedOperator, ProjectionConfig, carried_operator,
                           lifted_flow_feedforward, lifted_flow_parameter_change, painter_parameter_names, position_features)
from po_jepa.runtime import checks, comparison, learning, training

import test_inv_readout_inverse as inv
from test_be_bounded_expansion import STEP, be_config, make_be, step_bound
from test_inv_readout_inverse import (CPU, ENVS, GRID, ROOT, TOOLS, config, durations, fake_windows, load_module, make_batch,
                                      make_controls, make_z, perturb, restart_errors, v7)  # noqa: F401  (fixture)
from test_cnorm_switches import LADDER, MAIN, _run_py, tree, write_cal  # noqa: F401  (fixture)
from test_scale import EXPECTED, main_structure, v20000  # noqa: F401  (fixture)

T = (1., 2., 4., 8.)


def make_lf(lifted="on", seed=1703, **changes):
    return make_be("position", seed=seed, lifted_flow=lifted, **changes)


def paint(model, seed=7, scale=.3):
    """扰动（perturb）之外，再把零初始化的 G 头、模态驱动输出层和残差输出层打开，擦除率调大：读出和驱动都不平凡。"""
    perturb(model)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.painter.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator)*scale)
        model.painter.erase_rate.fill_(.4)
        for name, parameter in model.dynamics.named_parameters():
            if name.startswith(("modal_drive_net.2", "token_residual_net.2", "token_b_net.2", "token_residual_net.0.bias")):
                parameter.add_(torch.randn(parameter.shape, generator=generator)*.3)
    return model.eval()


def relative(a, b, scale):
    return ((a-b).flatten(1).norm(dim=1)/scale.flatten(1).norm(dim=1)).max().item()


# ---------- 1. 配置 ----------

def test_config_contract():
    assert DynamicsConfig.__dataclass_fields__["lifted_flow"].default == "off"
    for bad in ("drive_on", "", None, 1):
        with pytest.raises(ValueError):
            be_config(lifted_flow=bad)
    for bounded in ("off", "content"):
        with pytest.raises(ValueError, match="position"):
            be_config(bounded, lifted_flow="on")
    assert be_config(lifted_flow="drive").lifted_flow == "drive"
    base = dict(jepa_exponent=1., layer_norm_epsilon=1e-5, time_epsilon=1e-8, space_epsilon=1e-8, time_weight=0., space_weight=.25,
                consistency_metric="input_scale", temporal_partition="dyadic")
    assert LossConfig(**base).time_consistency == "loss" and LossConfig(**base, time_consistency="structure")
    for change in (dict(time_weight=.5), dict(segment_truth_weight=1.)):
        with pytest.raises(ValueError, match="structure"):
            LossConfig(**{**base, **change}, time_consistency="structure")
    with pytest.raises(ValueError, match="time_consistency"):
        LossConfig(**base, time_consistency="none")


def test_off_builds_nothing_new():
    model = make_be()
    d, m = model.dynamic_dim, model.dynamics.config.action_dim
    assert model.lifted_flow == "off" and not model.dynamics.lifted_mode and not hasattr(model.dynamics, "modal_drive_net")
    assert model.dynamics.token_residual_net[0].in_features == 2*d+m and model.painter.latent.in_features == 2*d
    assert hasattr(model.painter, "paint_rate") and hasattr(model.painter, "duration") and not model.painter.flow
    with torch.no_grad():
        out = model(make_z(2), make_controls([1., 2.]), durations(1., 2.), GRID)
    assert not hasattr(out, CARRIED_OPERATOR_ATTRIBUTE) and carried_operator(out) is None
    query = model.prepare_query(make_z(2), GRID)
    with pytest.raises(ValueError, match="lifted-flow"):
        model(make_z(2), make_controls([1., 2.]), durations(1., 2.), GRID, operator=CarriedOperator(query.spectrum, GRID))
    assert bounded_map_names(d) != LIFTED_BOUNDED_MAPS and bounded_map_names(d, lifted=True) == LIFTED_BOUNDED_MAPS


@pytest.mark.parametrize("lifted", ["on", "drive"])
def test_lifted_parameters_and_names(lifted):
    model = make_lf(lifted)
    d, m, w = model.dynamic_dim, model.dynamics.config.action_dim, model.painter_spec["width"]
    assert model.dynamics.token_residual_net[0].in_features == d+m
    assert model.painter.flow and model.painter.latent.in_features == d
    assert not hasattr(model.painter, "paint_rate") and not hasattr(model.painter, "duration")
    names = [n for n, _ in model.painter.named_parameters()]
    assert names == painter_parameter_names(model.painter_spec["layers"], flow=True)
    assert (lifted == "drive") == hasattr(model.dynamics, "modal_drive_net")
    if lifted == "drive":
        net = model.dynamics.modal_drive_net
        assert (net[0].in_features, net[0].out_features, net[2].out_features) == (1, model.dynamics.config.spectral_bias_width, d*m)
        assert not net[2].weight.any() and not net[2].bias.any() and not net[0].bias.any()
        assert list(dict(model.dynamics.named_parameters()))[-4:] == ["modal_drive_net.0.weight", "modal_drive_net.0.bias",
                                                                      "modal_drive_net.2.weight", "modal_drive_net.2.bias"]
    training._parameters(model)                                                  # 参数锁定表接受（顺序、名字）
    with pytest.raises(ValueError, match="paint gate"):
        model.painter.gates(durations(1.))
    with pytest.raises(ValueError, match="flow_field"):
        model.painter(make_z(1), torch.zeros(1, 64, d), torch.zeros(1, 64, d), GRID, durations(1.))
    # 参数变化量对照独立计数：残差第一层少 h_a·d，G 的 latent 少 d·w、少时长 w 和画图门 1；drive 多 β 两层
    off = make_be()
    count = lambda mod: sum(p.numel() for p in mod.parameters())
    change = lifted_flow_parameter_change(model.painter_spec, dataclasses.asdict(model.dynamics.config), lifted)
    assert count(off.dynamics)-count(model.dynamics)+count(off.painter)-count(model.painter) == change
    assert change == d*w+w+1+model.dynamics.config.action_hidden_width*d-(
        0 if lifted == "on" else 2*model.dynamics.config.spectral_bias_width*(1)+model.dynamics.config.spectral_bias_width*d*m+d*m)


def test_b1_is_refused():
    with pytest.raises(ValueError, match="B1"):
        POJEPA(ProjectionConfig(inv.E, 64, readout="residual", readout_inverse="b"), make_be().spectrum,
               make_lf().dynamics, make_be().integrator, painter_spec=dict(PAINTER_SPEC, action_response="on"))
    with pytest.raises(ValueError):
        painter_parameter_names(1, action_response=True, flow=True)


# ---------- 2. 时间一致性：携带算子时整条输出 Φ_{τ+σ} = Φ_σ∘Φ_τ ----------

def split_pair(controls, total, fraction):
    tau = total*fraction
    return split_action_segments(controls, tau=tau, sigma=total-tau), tau, total-tau


@pytest.mark.parametrize("lifted", ["on", "drive"])
def test_composed_equals_direct_on_the_grid(lifted):
    """float32；切点都在 0.25 周期网格上（二等分、四分之一、四分之三，和 2^k 等分 k = 1..3）。缺陷相对运动量 ‖direct − Z‖。"""
    model = paint(make_lf(lifted))
    z, controls, total = make_z(4), make_controls(list(T)), durations(*T)
    with torch.no_grad():
        for fraction in (.5, .25, .75):
            pair, tau, sigma = split_pair(controls, total, fraction)
            direct = model(z, concatenate_action_segments(pair.first, pair.second), total, GRID)
            first = model(z, pair.first, tau, GRID)
            composed = model(first, pair.second, sigma, GRID)
            assert carried_operator(composed) is carried_operator(first)                     # 同一个算子往下传
            assert relative(composed, direct, direct-z) < 1e-5, fraction
            explicit = model(first.detach().clone(), pair.second, sigma, GRID, operator=carried_operator(first))
            assert torch.equal(explicit, composed)                                           # 显式给和挂在预测上是同一件事
        for k in (1, 2, 3):
            rows = [i for i, t in enumerate(T) if t/2**k >= STEP]
            index = torch.tensor(rows)
            part = partition_predictions(model, z[index], make_controls([T[i] for i in rows]), total[index]/2, total[index]/2,
                                         torch.full((len(rows),), k), GRID)
            assert relative(part.composed, part.direct, part.direct-z[index]) < 1e-5, k
        # 三段：τ₁ = T/4、τ₂ = T/4、τ₃ = T/2
        first_pair, tau1, rest = split_pair(controls, total, .25)
        second_pair, tau2, tau3 = split_pair(first_pair.second, rest, 1/3)
        chained = model(model(model(z, first_pair.first, tau1, GRID), second_pair.first, tau2, GRID), second_pair.second, tau3, GRID)
        direct = model(z, controls, total, GRID)
        assert relative(chained, direct, direct-z) < 1e-5


def test_current_structure_and_reanchoring_break_the_identity():
    """对照：现结构（BE）从预测帧接着预测时缺陷是 1e-2 以上；LF 下丢掉携带的算子（副本按观测重建图谱）缺陷也明显变大。"""
    z, controls, total = make_z(4), make_controls(list(T)), durations(*T)
    gaps = {}
    for name, model in (("be", paint(make_be())), ("lf", paint(make_lf()))):
        with torch.no_grad():
            pair, tau, sigma = split_pair(controls, total, .5)
            direct = model(z, concatenate_action_segments(pair.first, pair.second), total, GRID)
            first = model(z, pair.first, tau, GRID)
            gaps[name] = relative(model(first, pair.second, sigma, GRID), direct, direct-z)
            gaps[name+"_reanchor"] = relative(model(first.detach().clone(), pair.second, sigma, GRID), direct, direct-z)
    assert gaps["be"] > 1e-2 and gaps["lf"] < 1e-5 and gaps["lf_reanchor"] > 100*gaps["lf"], gaps


@pytest.mark.parametrize("lifted", ["on", "drive"])
def test_zero_duration_is_the_identity(lifted):
    model = paint(make_lf(lifted))
    z = make_z(4)
    with torch.no_grad():
        out = model(z, make_controls(list(T)), torch.zeros(4, dtype=torch.float64), GRID)
    assert torch.equal(out, z)


@pytest.mark.parametrize("lifted", ["on", "drive"])
def test_restart_is_exact(lifted):
    """互逆 b 下 P_in(Ẑ_τ) = X_0 + Y_τ − Y_0（流读出的 G 项和擦除项都在 Π 里，W_in Π = 0）。"""
    model = paint(make_lf(lifted))
    with torch.no_grad():
        exact, to_end, motion = restart_errors(model)
    assert (motion > 0).all() and exact.max() < 1e-5 and to_end.max() < 1e-5


# ---------- 3. 流读出、动力学的逐项核对 ----------

def test_flow_readout_matches_the_independent_formula():
    model = paint(make_lf())
    z, controls, total = make_z(4), make_controls(list(T)), durations(*T)
    painter = model.painter
    with torch.no_grad():
        trace = model.trace_forward(z, controls, total, GRID)
        query = trace.query
        y0, yt = model.synthesize(query.initial_coefficients, query), trace.synthesized
        weight = query.projection[1]
        coords = position_features(GRID.coords, painter.frequencies).to(z)
        def g(y):   # 独立写法：G(Y) = R·head(body(W_l Y + b_l + W_p φ(坐标))) + c
            tokens = y@painter.latent.weight.T+painter.latent.bias+coords@painter.position.weight.T
            return (painter.body(tokens)@painter.head.weight.T+painter.head.bias)@painter.read.T+painter.offset
        rate = functional.softplus(painter.erase_rate.double())
        erase = (1-torch.exp(-rate*total)).float()[:, None, None]
        stroke = g(yt)-g(y0)-erase*(z-g(y0))
        u = query.readout_basis
        expected = z+model.project_out(yt, weight)-model.project_out(y0, weight)+stroke-stroke@u@u.T
    assert relative(trace.raw_prediction, expected, z) < 1e-5
    assert (g(yt)-g(y0)).abs().max() > 1e-3                                                 # G 项不平凡
    for tau, sigma in ((.25, .75), (1., 3.), (2.5, 5.5)):                                  # (1 − ρ(τ))(1 − ρ(σ)) = 1 − ρ(τ + σ)
        keep = lambda t: torch.exp(-rate*t).item()                                          # float64 独立写法
        assert keep(tau)*keep(sigma) == pytest.approx(keep(tau+sigma), rel=1e-12)
        assert painter.erase_gate(durations(tau)).item() == pytest.approx(1-keep(tau), abs=1e-6)
    assert torch.equal(painter.erase_gate(durations(0.)), torch.zeros(1))


def test_context_carries_no_segment_start_and_the_rhs_is_autonomous():
    """上下文不存 X_0 和 B 场；给定算子，两个不同的 X_0 建出来的上下文给同一个右端（现结构不同）。"""
    for lifted in ("off", "on"):
        model = paint(make_lf(lifted) if lifted != "off" else make_be())
        dynamics = model.dynamics
        query = model.prepare_query(make_z(2), GRID)
        spectrum = query.spectrum
        x1, x2 = query.projected, query.projected.flip(0)
        state, action = query.initial_coefficients, torch.tensor([[.3, -.2], [-.1, .4]])
        with torch.no_grad():
            rhs = [dynamics.rhs(state, action, dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, GRID.coords,
                                                                         spectrum.complement_eigenvalue, model.cutoff_eigenvalue(spectrum)))
                   for x in (x1, x2)]
        context = dynamics.prepare_context(x1, spectrum.eigenvalues, spectrum.basis, GRID.coords, spectrum.complement_eigenvalue,
                                           model.cutoff_eigenvalue(spectrum))
        if lifted == "off":
            assert context.token_x is not None and context.b_field is not None
            assert not torch.equal(rhs[0].derivative, rhs[1].derivative)
        else:
            assert context.token_x is None and context.b_field is None and context.modal_drive is None
            assert torch.equal(rhs[0].derivative, rhs[1].derivative)
            with pytest.raises(ValueError, match="X_t or B field"):
                dynamics.rhs(state, action, dataclasses.replace(context, token_x=x1))


def test_b_is_recomputed_from_the_current_state_every_step(monkeypatch):
    model = paint(make_lf())
    dynamics, seen = model.dynamics, []
    original = dynamics.bounded_b_field
    monkeypatch.setattr(dynamics, "bounded_b_field", lambda source, bounded: seen.append(source.detach().clone()) or original(source, bounded))
    with torch.no_grad():
        trace = model.trace_forward(make_z(1), make_controls([2.]), durations(2.), GRID)
    steps = trace.integration.steps
    assert len(steps) == 8 and len(seen) == len(steps)                              # 每步一次，建上下文时不算
    for source, step in zip(seen, steps):
        assert torch.equal(source, dynamics.token_field(step.before, trace.query.dynamics))
    assert not torch.equal(seen[0], seen[-1])
    # 独立写法：B(Y) = W₂ silu(W₁ Y + b₁) + b₂，两层各按上限缩过
    bounded = trace.query.dynamics.bounded
    first, second = dynamics.token_b_net[0], dynamics.token_b_net[2]
    expected = (functional.silu(seen[3]@bounded.b_first.T+first.bias)@bounded.b_second.T+second.bias).reshape(1, 64, 64, 2)
    assert torch.allclose(original(seen[3], bounded), expected, atol=1e-6)


def test_token_residual_reads_only_the_state_and_the_action():
    """T_res(Y; a) = W̄₂ silu(W̄_y y_i + W_a a + b₁) + b₂（独立写法，权重取上限后的），不读 X_0。"""
    model = paint(make_lf())
    dynamics = model.dynamics
    query = model.prepare_query(make_z(2), GRID)
    state, action = query.initial_coefficients*1.3, torch.tensor([[.3, -.2], [-.1, .4]])
    with torch.no_grad():
        result = dynamics.rhs(state, action, query.dynamics).interaction
        bounded = query.dynamics.bounded
        y = dynamics.token_field(state, query.dynamics)
        first, second = dynamics.token_residual_net[0], dynamics.token_residual_net[2]
        hidden = functional.silu(y@bounded.residual_y.T+(action@first.weight[:, model.dynamic_dim:].T+first.bias)[:, None])
        expected = hidden@bounded.residual_out.T+second.bias
    assert torch.allclose(result.action_residual, expected, atol=1e-6) and expected.abs().max() > 1e-3


def test_bounded_maps_and_caps():
    model = make_lf()
    dynamics = model.dynamics
    maps, caps = dynamics.bounded_maps()
    d = model.dynamic_dim
    assert len(maps) == 5 and maps[1].shape == (dynamics.config.action_hidden_width, d) and caps[1] == LF_RESIDUAL_Y_CAP == 1.
    weights = dynamics._bounded_weights()
    assert weights.residual_x is None and weights.query is None
    assert 1.1*caps[2]*caps[1] == pytest.approx(1.)                                   # 1.1·‖W̄₂‖·‖W̄_y‖ ≤ 1，常数不变
    with torch.no_grad():
        for weight in maps:
            weight.mul_(30)
    capped = dynamics._bounded_weights()
    for weight, cap in ((capped.value, caps[0]), (capped.residual_y, caps[1]), (capped.residual_out, caps[2])):
        assert torch.linalg.matrix_norm(weight.double(), ord=2).item() <= cap*(1+1e-5)
    assert torch.linalg.matrix_norm(capped.residual_y.double(), ord=2).item() == pytest.approx(LF_RESIDUAL_Y_CAP, rel=1e-5)   # 放大 30 倍后正好压在上限


def test_modal_drive_is_zero_at_init_and_lies_in_the_span_of_psi():
    on, drive = make_lf("on"), make_lf("drive")
    drive.load_state_dict({**drive.state_dict(), **on.state_dict()}, strict=True)
    z, controls, total = make_z(4), make_controls(list(T)), durations(*T)
    with torch.no_grad():
        assert torch.equal(on(z, controls, total, GRID), drive(z, controls, total, GRID))   # 输出层零初始化：初始时恰为 lf
    paint(drive)
    query = drive.prepare_query(z, GRID)
    context, eigenvalues = query.dynamics, query.spectrum.eigenvalues
    net = drive.dynamics.modal_drive_net
    beta = (functional.silu(eigenvalues[..., None]@net[0].weight.T+net[0].bias)@net[2].weight.T+net[2].bias)
    beta = beta.reshape(*eigenvalues.shape, drive.dynamic_dim, 2)
    assert torch.allclose(context.modal_drive, beta, atol=1e-6) and beta.abs().max() > 1e-2
    state, action = query.initial_coefficients, torch.tensor([[.3, -.2], [-.1, .4], [.2, .2], [0., -.5]])
    with torch.no_grad():
        with_drive = drive.dynamics.rhs(state, action, context).derivative
        without = drive.dynamics.rhs(state, action, dataclasses.replace(context, modal_drive=torch.zeros_like(beta))).derivative
    k = eigenvalues.shape[1]
    difference = with_drive-without
    assert torch.allclose(difference[:, :k], torch.einsum("bkcd,bd->bkc", beta, action), atol=1e-5)
    assert torch.equal(difference[:, k:], torch.zeros_like(difference[:, k:]))       # 补空间行：Ψβa 投到补空间为 0
    with pytest.raises(ValueError, match="modal drive"):
        drive.dynamics.rhs(state, action, dataclasses.replace(context, modal_drive=None))


# ---------- 4. BE 界沿携带算子的多段滚动 ----------

def stress(model, seed):
    dynamics = model.dynamics
    generator = torch.Generator().manual_seed(100+seed)
    with torch.no_grad():
        for weight in dynamics.bounded_maps()[0]:
            weight.mul_(30)
        for module in (dynamics.token_bias_net, dynamics.gamma_head, dynamics.omega_head):
            for parameter in module.parameters():
                parameter.add_(torch.randn(parameter.shape, generator=generator)*3)
        dynamics.token_residual_net[2].bias.add_(torch.randn(64, generator=generator))
        dynamics.be.mix_raw.fill_(float(torch.randn(1, generator=generator))*3)
        dynamics.be.gamma0_raw.fill_(-8.)
    return model


@pytest.mark.parametrize("lifted,seed", [("on", 0), ("on", 1), ("drive", 2)])
def test_be_bound_holds_along_a_carried_rollout(lifted, seed):
    """三段滚动（T/4、T/4、T/2），每段从上一段的预测接着（携带同一个算子）：潜在映射 X_0 ↦ Y_end 的增益 ≤ Π(1 + h L_tot)。
    这个映射就是真实滚动的潜在状态：P_in(Ẑ_end) 对照它（互逆、补空间保留时 Y_0 = X_0，重启 X_k = Y_k）。"""
    model = stress(paint(make_lf(lifted), seed=seed), seed)
    dynamics = model.dynamics
    z, controls, total = make_z(2, seed=seed), make_controls([1., 2.], seed=seed), durations(1., 2.)
    first_pair, tau1, rest = split_pair(controls, total, .25)
    second_pair, tau2, tau3 = split_pair(first_pair.second, rest, 1/3)
    pieces = ((first_pair.first, tau1), (second_pair.first, tau2), (second_pair.second, tau3))
    query = model.prepare_query(z, GRID)
    spectrum = query.spectrum
    from po_jepa.spectral import modal_analysis, modal_synthesis
    def flow(x):
        for piece, duration in pieces:
            initial = modal_analysis(x, spectrum.basis, model.dynamic_dim)
            initial = torch.cat((initial, x-modal_synthesis(initial, spectrum.basis, model.dynamic_dim)), dim=1)
            context = dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, GRID.coords, spectrum.complement_eigenvalue,
                                               model.cutoff_eigenvalue(spectrum))
            x = model.synthesize(dynamics.integrate_segments(initial, piece, context, duration=duration, config=model.integrator).final, query)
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
    assert details["converged"] and gain.max().item() > 1.
    assert all(g <= b*(1+1e-5) <= math.exp(dynamics.expansion_rate*t)*(1+1e-5)
               for g, b, t in zip(gain.tolist(), bounds, (1., 2.))), (gain.tolist(), bounds)


# ---------- 5. 携带算子的核对 ----------

def test_carried_operator_checks():
    model = paint(make_lf())
    z, controls, total = make_z(2), make_controls([1., 2.]), durations(1., 2.)
    with torch.no_grad():
        first = model(z, controls, total, GRID)
        operator = carried_operator(first)
        assert isinstance(operator, CarriedOperator) and operator.grid is GRID
        other = regular_grid(4, 16)
        with pytest.raises(ValueError, match="another grid"):
            model(first, controls, total, other)
        with pytest.raises(ValueError, match="batch"):
            model(first[:1], controls, total, GRID, operator=operator)
        sliced = model(first[:1], make_controls([1.]), durations(1.), GRID)               # 切片不带属性：按观测重建
        assert carried_operator(sliced) is not operator
        with pytest.raises(TypeError):
            model(z, controls, total, GRID, operator=object())
        # 直接预测（观测起点）和不携带时逐位相同：算子本来就取自起点帧
        direct = model(z, controls, total, GRID)
        assert torch.equal(direct, model(z.clone(), controls, total, GRID))


# ---------- 6. 训练、标定、监测、验证点自检 ----------

def structure_config(**changes):
    return config(time_weight=0., time_consistency="structure", **changes)


def test_loss_snapshot_and_labels():
    native = training._loss_config(structure_config(), "full")
    assert native["time_consistency"] == "structure" and native["time_weight"] == 0.
    assert "time_consistency" not in training._loss_config(config(), "full")
    assert training._loss_config(structure_config(space_weight=0.), "no_consistency")["time_consistency"] == "structure"
    for condition in ("time_only", "space_only", "rollout_sup"):
        with pytest.raises(ValueError):
            training._loss_config(structure_config(), condition)
    with pytest.raises(ValueError, match="positive space weight"):
        training._loss_config(structure_config(space_weight=0.), "full")


def test_train_step_runs_three_phi_and_skips_the_time_branch(monkeypatch):
    model = paint(make_lf("drive"))
    model.train()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    calls = []
    original = model._predict_raw_with_trace
    monkeypatch.setattr(model, "_predict_raw_with_trace", lambda *a, **k: calls.append(1) or original(*a, **k))
    optimizer = training.make_optimizer(model)
    result = training.train_step(model, optimizer, make_batch(list(T)), loss_config=structure_config(), completed_steps=3)
    assert len(calls) == 3                                                             # 长支一次 + 空间两次
    values = result.loss_values
    assert set(values) == learning.LOSS_NAMES and values["time"] is None and values["space"] > 0
    assert all(math.isfinite(v) for v in values.values() if v is not None)
    after = dict(model.named_parameters())
    for name in ("painter.latent.weight", "painter.erase_rate", "dynamics.modal_drive_net.2.weight", "dynamics.token_b_net.0.weight"):
        assert not torch.equal(after[name], before[name]), name


def test_consistency_gradients_report_no_time_branch():
    model = paint(make_lf())
    result, names, gradients = training.consistency_gradients(model, make_batch([1., 2.]), loss_config=structure_config())
    assert result["time"] == 0. and result["grad_time"] == 0. and all(g is None for g in gradients["time"])
    assert result["grad_space"] > 0 and result["grad_jepa"] > 0 and len(names) == len(gradients["space"])
    assert comparison.monitored_consistency_terms("po_jepa_full", structure_config()) == ("space",)


def test_calibration_sets_only_the_space_weight(monkeypatch, tmp_path):
    """标定在整体流结构下只标 λ_s（ρ·median|∇JEPA| / median|∇L_space|），λ_t 记 0（grad_time 恒为 0 不当分母），结果记 time_consistency。
    和 tests/test_v4.py 的标定测试同一套替身。"""
    import yaml
    from types import SimpleNamespace
    from po_jepa.runtime import workflow as w
    rows = [dict(jepa=1., time=0., space=1., grad_jepa=g, grad_time=0., grad_space=4.) for g in (10., 10., 10000.)]
    feed = iter(rows*2)
    monkeypatch.setattr(w.comparison, "build_condition", lambda c, d: (torch.nn.Linear(1, 1), structure_config(space_weight=0.)))
    monkeypatch.setattr(w.comparison, "make_optimizer", lambda m: None)
    monkeypatch.setattr(w.comparison.learning, "make_query_sequence", lambda c: ([[i] for i in range(10)], None))
    monkeypatch.setattr(w.data, "load_training_batch", lambda f, q, **k: q)
    monkeypatch.setattr(w.training, "consistency_gradient_norms", lambda *a, **k: next(feed))
    monkeypatch.setattr(w.training, "train_step", lambda model, optimizer, batch, *, loss_config, completed_steps, condition:
                        SimpleNamespace(completed_steps=completed_steps+1, grad_norm=1., loss_values=dict(jepa=.5)))
    real = w.checks.load_protocol
    monkeypatch.setattr(w.checks, "load_protocol", lambda: {**real(), "calibration": dict(rho=.05, batches=3, pretrain_updates=2)})
    overlay = tmp_path/"v4.yaml"; overlay.write_bytes(w.OVERLAY.read_bytes())
    monkeypatch.setattr(w, "OVERLAY", overlay)
    result = w.calibrate_weights(None, tmp_path/"cal", torch.device("cpu"))
    assert result["time_weight"] == 0. and result["space_weight"] == pytest.approx(.05*10/4)
    assert result["initial_state"]["time_weight"] == 0. and result["time_consistency"] == "structure"
    written = yaml.safe_load(overlay.read_text(encoding="utf-8"))["loss"]
    assert written["time_weight"] == 0. and written["space_weight"] == result["space_weight"]


def test_validation_self_check_passes_and_fails(v7, monkeypatch, tmp_path):
    model = paint(make_lf())
    model.train()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    fake_windows(monkeypatch, comparison)
    identity, rng = checks._parameter_identity(model), torch.get_rng_state().clone()
    record = comparison.lifted_flow_snapshot(model, tmp_path, CPU)
    assert checks._parameter_identity(model) == identity and torch.equal(rng, torch.get_rng_state()) and model.training
    assert record["passed"] and record["max_defect"] < 1e-5 and set(record["carried"]) == {"bisection", "dyadic_k1", "dyadic_k2", "dyadic_k3"}
    assert record["carried"]["dyadic_k3"]["rows"] == [1, 2, 3] and "reanchor" in record
    json.dumps(record, allow_nan=False)
    comparison.require_lifted_flow(record)
    # 坏掉的实现：擦除门不再满足半群（常数门），自检失败
    monkeypatch.setattr(model.painter, "erase_gate", lambda duration: torch.full((duration.shape[0],), .5))
    broken = comparison.lifted_flow_snapshot(model, tmp_path, CPU)
    assert not broken["passed"] and broken["max_defect"] > comparison.LIFTED_FLOW_TOLERANCE
    with pytest.raises(ValueError, match=comparison.LIFTED_FLOW_MARK):
        comparison.require_lifted_flow(broken)
    assert comparison.lifted_flow_on(model) and not comparison.lifted_flow_on(make_be())


def test_bounded_expansion_snapshot_records_the_erase_gate_and_the_lifted_maps():
    model = paint(make_lf())
    record = comparison.bounded_expansion_snapshot(model, make_z(2), make_controls([1., 2.]), durations(1., 2.), GRID)
    assert "painter_erase_gate" in record and "painter_paint_gate" not in record
    assert record["painter_erase_gate"] == pytest.approx((1-torch.exp(-functional.softplus(model.painter.erase_rate.double())
                                                                      *durations(1., 2.))).tolist(), abs=1e-6)
    assert list(LIFTED_BOUNDED_MAPS) == record["maps"]
    json.dumps(record, allow_nan=False)


# ---------- 7. 变体、协议、标定、入口 ----------

def lf_env(monkeypatch, structure="lf"):
    monkeypatch.setenv(checks.STRUCTURE_ENV, structure)


@pytest.mark.parametrize("structure,lifted,suffix", [("lf", "on", "~lf"), ("lf-drive", "drive", "~lfd")])
def test_variant_calibration_name_and_protocol(tree, monkeypatch, structure, lifted, suffix):
    write_cal(tree, f"{LADDER}.yaml")
    ladder = checks.load_protocol()
    lf_env(monkeypatch, structure)
    variant = checks.v7_variant()
    assert variant["structure"] == structure and checks.structure_suffix(variant) == suffix
    assert checks.v7_calibration_path().name == f"{LADDER}{suffix}.yaml"
    uncalibrated = checks.load_protocol()
    assert uncalibrated.get("v7_uncalibrated") is True                                       # 阶梯的标定不被读到
    assert uncalibrated["loss"]["time_weight"] == 0. and uncalibrated["loss"]["time_consistency"] == "structure"   # 占位值也换成 0
    write_cal(tree, f"{LADDER}{suffix}.yaml", time_weight=.5)
    with pytest.raises(ValueError, match="time_weight"):
        checks.load_protocol()
    write_cal(tree, f"{LADDER}{suffix}.yaml", time_weight=0., space_weight=3.)
    protocol = checks.load_protocol()
    assert protocol["model"]["dynamics"]["lifted_flow"] == lifted
    assert protocol["loss"]["time_consistency"] == "structure" and protocol["loss"]["time_weight"] == 0.
    feedforward = lifted_flow_feedforward(PAINTER_SPEC, protocol["model"]["dynamics"], lifted)
    assert protocol["model"]["painter"]["feedforward"] == feedforward != PAINTER_SPEC["feedforward"]
    strip = lambda c: {**c, "model": {**c["model"], "dynamics": {k: v for k, v in c["model"]["dynamics"].items() if k != "lifted_flow"},
                                      "painter": None},
                       "loss": {k: v for k, v in c["loss"].items() if k not in ("time_weight", "space_weight", "time_consistency")}}
    assert strip(protocol) == strip(ladder)                                                  # 和阶梯只差这几个键
    for condition in ("po_jepa_full", "po_jepa_no_consistency"):
        model, loss = comparison.build_condition(condition, CPU)
        assert model.lifted_flow == lifted and loss.time_consistency == "structure" and loss.time_weight == 0.
        assert (loss.space_weight > 0) == (condition == "po_jepa_full")
        training._parameters(model)
        snapshot = training._model_config(model)
        assert snapshot["dynamics"]["lifted_flow"] == lifted
    for condition in ("po_jepa_time_only", "po_jepa_space_only", "po_jepa_rollout_sup"):     # BE 放行、LF 拒绝
        with pytest.raises(ValueError, match="整体流结构"):
            checks.require_variant_allowed(condition)
    for condition in ("matched_transformer", "painter_only", "identity", "koopman"):           # BE 已经拒绝
        with pytest.raises(ValueError):
            checks.require_variant_allowed(condition)
    checks.require_variant_allowed(None)
    with pytest.raises(ValueError, match="整体流结构"):
        checks.require_consistency_switches_allowed(None, "equal-step", builds_other_conditions=True)


def test_default_adds_no_key(tree, monkeypatch):
    write_cal(tree, f"{LADDER}.yaml")
    base_variant, base = checks.v7_variant(), checks.load_protocol()
    lf_env(monkeypatch, "be")
    assert checks.v7_variant() == base_variant and checks.load_protocol() == base
    assert "lifted_flow" not in base["model"]["dynamics"] and "time_consistency" not in base["loss"]
    model = checks.build_full_model(base, CPU)
    assert "lifted_flow" not in training._model_config(model)["dynamics"]


@pytest.mark.parametrize("env,message", [
    (dict(PO_JEPA_STRUCTURE="LF"), "must be one of"),
    (dict(PO_JEPA_STRUCTURE="lf", PO_JEPA_BOUNDED_EXPANSION="bec"), "main structure"),
    (dict(PO_JEPA_STRUCTURE="lf", PO_JEPA_ACTION_RESPONSE="on"), "ACTION_RESPONSE"),
    (dict(PO_JEPA_STRUCTURE="lf", PO_JEPA_SEGMENT_TRUTH="1"), "SEGMENT_TRUTH"),
    (dict(PO_JEPA_STRUCTURE="lf-drive", PO_JEPA_COARSE_STATE="0.1"), "COARSE_STATE"),
    (dict(PO_JEPA_STRUCTURE="lf", PO_JEPA_PAINTER_CONSISTENCY="stop"), "PAINTER_CONSISTENCY"),
    (dict(PO_JEPA_STRUCTURE="lf", PO_JEPA_TIME_WEIGHT_SCALE="0.5"), "TIME_WEIGHT_SCALE"),
])
def test_bad_variants_refused(tree, monkeypatch, env, message):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match=message):
        checks.v7_variant()


@pytest.mark.parametrize("structure,counts", [
    ("lf", {"1m": 1_037_332, "3m": 3_143_566, "10m": 10_031_513, "30m": 30_455_802}),
    ("lf-drive", {"1m": 1_037_764, "3m": 3_143_234, "10m": 10_032_901, "30m": 30_457_538})])
def test_parameter_parity_with_the_same_transformer(v20000, monkeypatch, tmp_path, structure, counts):
    """每档：LF 的总参数和现结构差在 0.1% 内，仍配同一个 TF（同前馈、同参数数，1% 规则）。"""
    from po_jepa.runtime import workflow
    for scale, expected in counts.items():
        main_structure(monkeypatch, scale)
        lf_env(monkeypatch, structure)
        checks.v7_calibration_path().unlink(missing_ok=True)   # the writer never rewrites a finished file (prereg 31(a)(iv))
        workflow.write_v7_calibration(dict(sigma_z=1.0, time_weight=0., space_weight=4.0, rho=1.0), "test")
        total, feedforward, tf_total = EXPECTED[scale]
        choice = comparison.choose_architecture()
        assert choice["po_parameters"] == expected and abs(expected-total)/total < 1e-3
        assert choice["matched"] and choice["selected"]["feedforward"] == feedforward and choice["transformer_parameters"] == tf_total
    monkeypatch.delenv(checks.SCALE_ENV)
    checks.v7_calibration_path().unlink(missing_ok=True)   # the writer never rewrites a finished file (prereg 31(a)(iv))
    workflow.write_v7_calibration(dict(sigma_z=1.0, time_weight=0., space_weight=4.0, rho=1.0), "test")
    choice = comparison.choose_architecture()
    assert choice["po_parameters"] == {"lf": 228_228, "lf-drive": 228_096}[structure] and choice["selected"]["feedforward"] == 224


def test_run_py_passes_and_refuses(monkeypatch, tmp_path):
    for structure in ("lf", "lf-drive"):
        for extra in (("run", "--condition", "po_jepa_full"), ("run", "--condition", "po_jepa_no_consistency"), ("calibrate",)):
            code, seen = _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--structure", structure)
            assert code == 0 and seen[-1]["PO_JEPA_STRUCTURE"] == structure
    code, seen = _run_py(monkeypatch, tmp_path, "calibrate", *MAIN)
    assert code == 0 and "PO_JEPA_STRUCTURE" not in seen[-1]
    for extra in (("run", "--condition", "matched_transformer"), ("run", "--condition", "po_jepa_time_only"), ("calibrate-addon",),
                  ("equal-step",), ("check-addon",)):
        with pytest.raises(SystemExit):
            _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--structure", "lf")
    with pytest.raises(SystemExit):                                                          # 继承的环境变量、没写参数
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, env=dict(PO_JEPA_STRUCTURE="lf"))
    with pytest.raises(SystemExit):                                                          # 和参数不一致
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--structure", "lf-drive",
                env=dict(PO_JEPA_STRUCTURE="lf"))


# ---------- 8. 任务环境、汇总标签、任务表、工具 ----------

def test_job_env_labels_and_job_lines(tmp_path, monkeypatch):
    plan = load_module(TOOLS/"plan_v7.py", "plan_v7_lf")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    job = dict(dataset="double_well-2000", seed=1703, updates=20000)
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(dict(job, variant=dict(scale="1m"))))
    plan._job_env(tmp_path/"a")
    assert os.environ["PO_JEPA_STRUCTURE"] == "be"
    (tmp_path/"b").mkdir(); (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=dict(scale="1m", structure="lf-drive"))))
    plan._job_env(tmp_path/"b")
    assert os.environ["PO_JEPA_STRUCTURE"] == "lf-drive"
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_lf")
    small = load_module(TOOLS/"summarize_small_validation.py", "small_lf")
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_lf")
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                   bounded_expansion="be", painter="on", scale="1m", structure="lf")
    assert summary._variant_suffix(dict(variant=variant)) == "~dyadic~K16c~invb~be~paint~s1m~lf" == checks.variant_suffix(variant)
    assert small.variant_label(variant) == "dyadic-invb-K16c-be-paint-s1m-lf"
    assert jobs.scale_method_root("1m", "lf").endswith(small.variant_label(variant))
    assert jobs.scale_method_root("1m", "lfd").endswith(small.variant_label(dict(variant, structure="lf-drive")))
    lines = jobs.job_lines("scale-method", scales=("1m",), method="lfd", scenes=("double_well",))
    runs = [l for l in lines if l.startswith("python run.py")]
    assert [l.split()[2] for l in runs] == ["calibrate", "run"]
    assert all(l.count("--structure") == 1 and "--structure lf-drive" in l and "--complement-eigenvalue mean" in l for l in runs)
    other = jobs.job_lines("scale-method", scales=("1m",), method="perp1", scenes=("double_well",))
    assert all("--structure be" in l for l in other if l.startswith("python run.py"))


def test_tools_refuse_the_lifted_flow():
    ablation = load_module(TOOLS/"state_ablation.py", "state_ablation_lf")
    with pytest.raises(SystemExit, match="lifted-flow"):
        ablation.require_painter(make_lf(), "po_jepa_full")
    ablation.require_painter(make_be(), "po_jepa_full")
    scale_table = load_module(TOOLS/"scale_table.py", "scale_table_lf")
    assert checks.STRUCTURE_ENV in scale_table.OTHER_SWITCHES and checks.STRUCTURE_ENV in ENVS

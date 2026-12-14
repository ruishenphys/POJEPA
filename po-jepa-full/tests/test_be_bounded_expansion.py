"""BE（2026-11-30，统一方案第二阶段“限放大结构”，设计 unified-plan/2026-11-30_bounded-expansion-design.md）。

数值核对用独立写法：上限后的谱范数用 float64 的 matrix_norm 重算；上限的梯度对照解析式 c/σ·(G − ⟨G, u vᵀ⟩ u vᵀ)；
引理 A 用稠密矩阵的谱范数；最坏情形对照 (1 + h L)^(τ/h)；潜在增益用和实现同一个收敛的估计器（Golub-Kahan-Lanczos），
估计器本身另对照已知谱的线性映射（含最大奇异值和后面几个挨得很近、幂迭代会提前停的情形）。默认关的时候逐位不变另由
tests/test_dynamics.py、test_inv_readout_inverse.py 的旧用例和交接里的逐位对照脚本覆盖；这里只核关时不建任何新东西。
"""
import copy
import json
import math
import os
import shlex
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from po_jepa import datasets
from po_jepa.actions import model_action_norm_bound
from po_jepa.dynamics import (BE_GAMMA0_INITIAL, BOUNDED_CONTENT_MAPS, BOUNDED_MAPS, DynamicsConfig, IntegratorConfig,
                              ModalDynamics)
from po_jepa.model import POJEPA, ProjectionConfig
from po_jepa.runtime import checks, comparison, learning, training
from po_jepa.spectral import GraphConfig, GraphSpectrum

from test_inv_readout_inverse import (CPU, E, ENVS, GRID, POLLUTION, ROOT, SWITCHES, TOOLS, arg, config, durations, load_module,
                                      make_batch, make_controls, make_z, perturb, restart_errors, v7, write)  # noqa: F401

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402

BOUND = math.sqrt(.5)        # 仿真场景模型侧动作 [−0.5, 0.5]² 的欧氏模长上界
STEP = .25                   # 协议的 max_step（每周期 4 步）


def be_config(mode="position", **changes):
    values = {**checks.load_protocol()["model"]["dynamics"], "forcing_space": "token", "complement": "shared",
              "bounded_expansion": mode, "action_norm_bound": BOUND}
    values.update(changes)
    return DynamicsConfig(**values)


def make_be(mode="position", inverse="b", seed=1703, **changes):
    torch.manual_seed(seed)
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E, fixed_modes=True)
    return POJEPA(ProjectionConfig(E, 64, readout="residual", readout_inverse=inverse), GraphSpectrum(graph),
                  ModalDynamics(be_config(mode, **changes)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]))


def latent_gain(model, z, controls, duration, iterations=comparison.STABILITY_POWER_ITERATIONS):
    flow, x = comparison.latent_flow(model, z, controls, duration, GRID)
    details = {}
    gain, _ = comparison._jacobian_lanczos(flow, x, iterations, details)
    return gain, details


def step_bound(rate, duration):
    """命题 2 的离散界 Π_k (1 + h_k L_tot)（时长是步长的整数倍时 = (1 + h L_tot)^(τ/h)）。"""
    return (1+STEP*rate)**round(duration/STEP)


# ---------- 1. 配置 ----------

def test_config_contract():
    for mode in ("position", "content"):
        config_ = be_config(mode)
        assert (config_.expansion_budget, config_.action_path_budget, config_.beta_max) == (.4, .05, 2.)
    plain = {**checks.load_protocol()["model"]["dynamics"], "forcing_space": "token", "complement": "shared"}
    assert DynamicsConfig(**plain).bounded_expansion == "off"
    bad = [dict(bounded_expansion="be"), dict(bounded_expansion=True), dict(expansion_budget=.5), dict(action_norm_bound=.7),
           dict(beta_max=1.), dict(bounded_expansion="position"),                     # 打开但 action_norm_bound = 0
           dict(bounded_expansion="position", action_norm_bound=BOUND, complement="none"),
           dict(bounded_expansion="position", action_norm_bound=BOUND, spectral_cap=1.),
           dict(bounded_expansion="position", action_norm_bound=BOUND, damping_floor=.05),
           dict(bounded_expansion="position", action_norm_bound=BOUND, expansion_budget=float("nan")),
           dict(bounded_expansion="position", action_norm_bound=BOUND, expansion_budget=1)]
    for change in bad:
        with pytest.raises(ValueError):
            DynamicsConfig(**{**plain, **change})
    for readout, inverse in (("residual", "off"), ("direct", "off")):
        torch.manual_seed(0)
        graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E, fixed_modes=True)
        with pytest.raises(ValueError, match="readout inverse"):
            POJEPA(ProjectionConfig(E, 64, readout=readout, readout_inverse=inverse), GraphSpectrum(graph),
                   ModalDynamics(be_config()), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]))
    assert model_action_norm_bound(checks.simulation_control_spec()) == pytest.approx(BOUND, abs=1e-15)


def test_simulation_control_spec_is_the_one_cache_uses():
    """checks.simulation_control_spec 逐参数等于 cache._window_controls 里建的那一个（cache.py 被锁定，不能直接引用）。"""
    import ast
    import inspect
    from po_jepa.actions import ControlSpec
    from po_jepa.runtime import cache
    tree = ast.parse(inspect.getsource(cache._window_controls))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ControlSpec"]
    assert len(calls) == 1
    built = eval(compile(ast.Expression(calls[0]), "cache", "eval"), {"ControlSpec": ControlSpec})
    assert built == checks.simulation_control_spec()


def test_off_builds_nothing_new():
    from test_inv_readout_inverse import make_model
    model = make_model("b")
    assert not hasattr(model.dynamics, "be") and model.dynamics.bounded_weights() is None
    assert not any("be." in name for name, _ in model.named_parameters())
    with torch.no_grad():
        query = model.prepare_query(make_z(2), GRID)
    assert query.dynamics.bounded is None
    snapshot = training._model_config(model)["dynamics"]
    assert not {"bounded_expansion", "expansion_budget", "action_path_budget", "action_norm_bound", "beta_max"} & set(snapshot)


@pytest.mark.parametrize("mode", ["position", "content"])
def test_parameters_init_and_rng(mode):
    """三个标量是常数初始化，不消耗随机数：其余参数和同种子的关着的模型逐个相同。
    PAINT：BE 固定带画图部分（在最后构造，前面各参数的初值不变），不建自由读出 G。"""
    from test_inv_readout_inverse import make_model
    from po_jepa.model import PAINTER_SPEC, painter_parameter_names
    model, plain = make_be(mode), make_model("b")
    names = [n for n, _ in model.named_parameters()]
    extra = ["dynamics.be.gamma0_raw", "dynamics.be.mix_raw"]+(["dynamics.be.beta_raw"] if mode == "content" else [])
    painter = ["painter."+n for n in painter_parameter_names(PAINTER_SPEC["layers"])]
    assert [n for n in names if n not in dict(plain.named_parameters())] == extra+painter
    assert [n for n in dict(plain.named_parameters()) if n not in names] == ["p_out.free"]
    assert all(torch.equal(p, dict(model.named_parameters())[n]) for n, p in plain.named_parameters() if n != "p_out.free")
    weights = model.dynamics.bounded_weights()
    assert weights.gamma0.item() == pytest.approx(BE_GAMMA0_INITIAL, rel=1e-6) and weights.theta.item() == .5
    assert (weights.beta is None) == (mode == "position") and (mode == "position" or weights.beta.item() == 1.)
    training._parameters(model)
    snapshot = training._model_config(model)["dynamics"]
    assert snapshot["bounded_expansion"] == mode and snapshot["action_norm_bound"] == BOUND


# ---------- 2. 上限 ----------

@pytest.mark.parametrize("mode", ["position", "content"])
def test_caps_hold_exactly_and_leave_small_maps_alone(mode):
    model = make_be(mode)
    dynamics = model.dynamics
    with torch.no_grad():
        dynamics.token_residual_net[2].weight.mul_(30)                         # 原来 σ ≈ 0.016 < 1/1.1；放大后超上限
        dynamics.token_v.weight.mul_(.2)                                       # 原来 σ ≈ 1.9 > 1；缩小后在上限内
    weights = dynamics.bounded_weights()
    maps, caps = dynamics.bounded_maps()
    effective = [weights.value, weights.residual_y, weights.residual_x, weights.residual_out, weights.b_first, weights.b_second]
    if mode == "content":
        effective += [weights.query, weights.key]
    names = list(BOUNDED_MAPS)+(list(BOUNDED_CONTENT_MAPS) if mode == "content" else [])
    assert len(effective) == len(maps) == len(caps) == len(names) == weights.sigma.numel()
    for name, raw, used, cap, sigma in zip(names, maps, effective, caps, weights.sigma.tolist()):
        exact = torch.linalg.matrix_norm(raw.detach().double(), 2).item()
        assert sigma == pytest.approx(exact, rel=1e-9), name
        assert torch.linalg.matrix_norm(used.detach().double(), 2).item() <= cap*(1+1e-6), name
        if exact <= cap:
            assert torch.equal(used, raw), name                                 # 缩放恰为 1.0，逐位不变
        else:
            assert torch.allclose(used.double(), raw.detach().double()*cap/exact, rtol=1e-6, atol=0), name
    c_b = math.sqrt(.05/BOUND/1.1)
    assert caps == (1., .7, .3, 1/1.1, c_b, c_b)+((1., 1.) if mode == "content" else ())
    # 每个矩阵都放到上限之上（Codex BEcode1：残差输出原来 σ ≈ 0.016，乘 30 还在上限内，没走到缩放那一支）
    with torch.no_grad():
        for raw, cap in zip(dynamics.bounded_maps()[0], caps):
            raw.mul_(3*cap/torch.linalg.matrix_norm(raw.detach().double(), 2).item())
    weights = dynamics.bounded_weights()
    assert all(s > 2.9*c for s, c in zip(weights.sigma.tolist(), caps))
    effective = [weights.value, weights.residual_y, weights.residual_x, weights.residual_out, weights.b_first, weights.b_second]
    effective += [weights.query, weights.key] if mode == "content" else []
    for used, cap in zip(effective, caps):
        assert torch.linalg.matrix_norm(used.detach().double(), 2).item() == pytest.approx(cap, rel=1e-6)
    assert 1.1*caps[3]*(caps[1]+caps[2]) == pytest.approx(1.)                  # 残差网络对 (y, x) 的 Lipschitz 常数 ≤ 1
    assert 1.1*c_b*c_b*BOUND == pytest.approx(.05)                             # B 通路 c_B·|a|_max = action_path_budget


def test_cap_gradient_is_the_analytic_projection():
    """σ > c 时 W̄ = c W/σ，d⟨G, W̄⟩/dW = c/σ·(G − ⟨G, W⟩/σ · u vᵀ)；σ ≤ c 时就是 G。"""
    model = make_be()
    dynamics = model.dynamics
    generator = torch.Generator().manual_seed(3)
    weights = dynamics.bounded_weights()
    effective = [weights.value, weights.residual_y, weights.residual_x, weights.residual_out, weights.b_first, weights.b_second]
    probes = [torch.randn(w.shape, generator=generator) for w in effective]
    total = sum((w*g).sum() for w, g in zip(effective, probes))
    maps, caps = dynamics.bounded_maps()
    first = dynamics.token_residual_net[0].weight                              # 残差第一层两块是同一个参数的切片
    parameters = [dynamics.token_v.weight, first, dynamics.token_residual_net[2].weight, dynamics.token_b_net[0].weight,
                  dynamics.token_b_net[2].weight]
    value, first_grad, out, b_first, b_second = torch.autograd.grad(total, parameters)
    grads = [value, first_grad[:, :64], first_grad[:, 64:128], out, b_first, b_second]
    assert torch.equal(first_grad[:, 128:], torch.zeros_like(first_grad[:, 128:]))   # 探针只经上限后的块：动作列没有梯度
    for raw, probe, cap, grad in zip(maps, probes, caps, grads):
        w, g = raw.detach().double(), probe.double()
        u, s, vh = torch.linalg.svd(w)
        sigma = s[0].item()
        if sigma <= cap:
            expected = g
        else:
            outer = torch.outer(u[:, 0], vh[0])
            expected = cap/sigma*(g-(g*w).sum()/sigma*outer)
        assert torch.allclose(grad.double(), expected, rtol=1e-4, atol=1e-6)


# ---------- 3. 连接 ----------

def dense(routing, tokens):
    batch = routing.used.shape[0]
    matrix = torch.zeros((batch, tokens, tokens), dtype=torch.float64)
    matrix.scatter_add_(2, routing.neighbor_index.cpu(), routing.used.detach().double().cpu())
    return matrix


@pytest.mark.parametrize("top_r", [1, 4, 16, 64])
@pytest.mark.parametrize("mode", ["position", "content"])
def test_lemma_a_normalized_attention_is_nonexpansive(mode, top_r):
    model = perturb(make_be(mode, top_r=top_r))
    with torch.no_grad():
        dynamics = model.dynamics
        for module in (dynamics.token_bias_net, ):
            for parameter in module.parameters():
                parameter.mul_(25)                                              # 尖的相对位置偏置：列和很不均匀
        query = model.prepare_query(make_z(3), GRID)
        field = dynamics.token_field(query.initial_coefficients, query.dynamics)
        _, _, _, _, routing = dynamics.bounded_routing(field, query.dynamics)
    matrix = dense(routing, field.shape[1])
    rows = routing.weights.double()
    assert torch.allclose(rows.sum(-1), torch.ones_like(rows.sum(-1)), atol=1e-6) and (rows >= 0).all()
    column = torch.zeros_like(routing.column, dtype=torch.float64).scatter_add_(1, routing.neighbor_index.flatten(1), rows.flatten(1))
    assert torch.allclose(column, routing.column.double(), atol=1e-6)
    independent = rows/torch.sqrt(torch.clamp(column, min=1.)).gather(1, routing.neighbor_index.flatten(1)).reshape(rows.shape)
    assert torch.allclose(routing.used.double(), independent, atol=1e-7)
    assert torch.linalg.matrix_norm(matrix, 2).max().item() <= 1+1e-6
    assert routing.column.max().item() > 1.5                                   # 列归一真的起了作用（不是平凡情形）


def test_position_routing_does_not_depend_on_the_input():
    model = perturb(make_be("position"))
    dynamics = model.dynamics
    with torch.no_grad():
        results = []
        for seed in (0, 7):
            query = model.prepare_query(make_z(2, seed=seed), GRID)
            field = dynamics.token_field(query.initial_coefficients, query.dynamics)
            results.append(dynamics.bounded_routing(field, query.dynamics)[4])
            results.append(dynamics.bounded_routing(field*3+1, query.dynamics)[4])
    for other in results[1:]:
        assert torch.equal(other.neighbor_index, results[0].neighbor_index) and torch.equal(other.used, results[0].used)


def test_content_scores_are_scale_invariant_and_bounded():
    model = perturb(make_be("content"))
    dynamics = model.dynamics
    with torch.no_grad():
        query = model.prepare_query(make_z(2), GRID)
        context = query.dynamics
        field = dynamics.token_field(query.initial_coefficients, context)
        base = dynamics.bounded_routing(field, context)
        for scale in (1e-3, 7.):
            scaled = replace(context, token_x=context.token_x*scale)
            other = dynamics.bounded_routing(field*scale, scaled)
            assert torch.allclose(other[2], base[2], atol=1e-5) and torch.equal(other[4].neighbor_index, base[4].neighbor_index)
        beta = context.bounded.beta.item()
        assert base[2].abs().max().item() <= beta*(1+1e-6)                     # |⟨Q̄û, K̄û⟩| ≤ ‖û‖² ≤ 1
        assert base[2].abs().max().item() > 1e-3


@pytest.mark.parametrize("mode", ["position", "content"])
def test_zero_input_is_finite_forward_and_backward(mode):
    model = make_be(mode)
    z = torch.zeros((2, 64, E))
    controls = make_controls([1., 2.])
    out = model(z, controls, durations(1., 2.), GRID)
    out.square().sum().backward()
    assert torch.isfinite(out).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


# ---------- 4. 阻尼、动作 ----------

@pytest.mark.parametrize("mode", ["position", "content"])
def test_every_damping_is_at_least_gamma0_and_a_ignores_the_input_mean(mode):
    model = perturb(make_be(mode))
    with torch.no_grad():
        model.dynamics.gamma_head.bias.fill_(-40.)                              # softplus 部分几乎为 0
        model.dynamics.be.gamma0_raw.fill_(math.log(math.expm1(.07)))
        query = model.prepare_query(make_z(2, seed=1), GRID)
        spectrum, x = query.spectrum, query.projected
        build = lambda value: model.dynamics.prepare_context(value, spectrum.eigenvalues, spectrum.basis, GRID.coords,
                                                             spectrum.complement_eigenvalue)
        first, second = build(x), build(x+5.)                                  # 图谱固定，只改输入的均值
    gamma = first.coefficients.gamma
    assert gamma.min().item() >= .07*(1-1e-6) and gamma.max().item() < .07*(1+1e-5)
    assert torch.equal(first.pooled, torch.zeros_like(first.pooled))
    for name in ("gamma", "omega", "a_blocks"):
        assert torch.equal(getattr(first.coefficients, name), getattr(second.coefficients, name)), name


def test_action_norm_guard():
    model = make_be()
    with torch.no_grad():
        query = model.prepare_query(make_z(2), GRID)
        coefficients = query.initial_coefficients
        model.dynamics.token_forcing(coefficients, torch.tensor([[.5, -.5], [0., .7]]), query.dynamics)    # 正好在界上
        with pytest.raises(ValueError, match="action_norm_bound"):
            model.dynamics.token_forcing(coefficients, torch.tensor([[.5, .5001], [0., 0.]]), query.dynamics)
        # BE-fix1（Codex BEcode1 P3）：完整积分路径也拦（以前用了不存在的字段名，这一段从没执行）
        # 仿真协议的逐通道范围 [−0.5, 0.5] 本来就让 |a| ≤ √0.5；这里换一个更宽的协议（±1），让超界的动作通过动作段的校验、
        # 真正走到积分里的这道检查
        from po_jepa.actions import ControlSpec
        wide = ControlSpec(2, .25, ("u_x", "u_y"), ("p/s", "p/s"), (-1., -1.), (1., 1.), (1., 1.), (0., 0.), "BE test")
        controls = make_controls([1., 2.])
        finite = torch.isfinite(controls.u_values)
        inside = replace(controls, control_spec=wide,
                         u_values=torch.where(finite, torch.full_like(controls.u_values, .5), controls.u_values))
        model(make_z(2), inside, durations(1., 2.), GRID)                     # |a| = √0.5，正好在界上
        outside = replace(controls, control_spec=wide,
                          u_values=torch.where(finite, torch.full_like(controls.u_values, .6), controls.u_values))
        with pytest.raises(ValueError, match="action_norm_bound"):
            model(make_z(2), outside, durations(1., 2.), GRID)


# ---------- 5. 潜在增益（命题 1、2） ----------

def worst_case(model):
    """top_r = 1 且每行只连自己、V = I、θ → 1、γ₀ 和阻尼 → 0、ω = 0、B 不读 X：F = L·Y，指数欧拉每步恰好放大 1 + hL。"""
    dynamics = model.dynamics
    with torch.no_grad():
        for head in (dynamics.gamma_head, dynamics.omega_head):
            head.weight.zero_()
        dynamics.gamma_head.bias.fill_(-60.)
        dynamics.omega_head.bias.zero_()
        dynamics.be.gamma0_raw.fill_(-60.)
        dynamics.be.mix_raw.fill_(60.)
        dynamics.token_v.weight.copy_(torch.eye(64))
        dynamics.token_b_net[0].weight.zero_()
    coords = GRID.coords.to(torch.float32)
    distance = (coords[:, None]-coords[None]).norm(dim=-1)
    dynamics._token_pair_bias = lambda _: -100*distance                        # 每行最高分是自己
    return model


def test_worst_case_reaches_the_discrete_bound():
    model = worst_case(make_be("position", top_r=1))
    z, controls = make_z(2), make_controls([1., 2.])
    gain, details = latent_gain(model, z, controls, durations(1., 2.))
    expected = [1.1**4, 1.1**8]                                                 # 1.4641、2.1436
    assert gain.tolist() == pytest.approx(expected, rel=1e-5) and details["converged"]
    assert all(g <= step_bound(.45, t)*(1+1e-6) <= math.exp(.45*t) for g, t in zip(gain.tolist(), (1., 2.)))
    assert details["top_singular_values"][0] == pytest.approx([expected[0]]*3, rel=1e-5)    # F = L·Y：所有方向一样


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_stressed_weights_stay_inside_the_bound_with_a_fixed_graph(seed):
    """所有被限矩阵放大 30 倍、相对位置偏置变尖、θ、γ₀、阻尼和 ω 头随机：图谱固定时潜在增益仍 ≤ Π(1 + h L_tot)。"""
    model = perturb(make_be("position"), seed=seed)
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
        dynamics.be.gamma0_raw.fill_(-8.)                                       # γ₀ ≈ 3e-4：衰减几乎不帮忙
    z, controls = make_z(2, seed=seed), make_controls([1., 2.], seed=seed)
    gain, details = latent_gain(model, z, controls, durations(1., 2.), iterations=400)   # 最大奇异值附近一整簇：多给步数
    assert details["converged"]
    bounds = [step_bound(dynamics.expansion_rate, t) for t in (1., 2.)]
    assert all(g <= b*(1+1e-5) for g, b in zip(gain.tolist(), bounds)), (gain.tolist(), bounds)
    assert gain.max().item() > 1.                                               # 不是平凡地收缩


@pytest.mark.parametrize("mode", ["position", "content"])
def test_restart_is_lossless(mode):
    """互逆下重启 X_1 = Y_τ（S 非标量、G ≠ 0）：BE 不改读入读出。"""
    model = perturb(make_be(mode))
    with torch.no_grad():
        exact, to_end, motion = restart_errors(model)
    assert (motion > 0).all() and exact.max() < 1e-5 and to_end.max() < 1e-5


# ---------- 6. 估计器（稳定化线程、设计线程 2026-11-30 的核对） ----------

def linear_map(singular_values, n=512, seed=3, tail=None):
    """已知谱的线性映射：给定的前几个奇异值，其余都是 1（tail 给出时换成 tail[0] 到 tail[1] 的等差数列）。"""
    generator = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(n, n, generator=generator, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(n, n, generator=generator, dtype=torch.float64))
    rest = (torch.ones(n-len(singular_values), dtype=torch.float64) if tail is None
            else torch.linspace(*tail, n-len(singular_values), dtype=torch.float64))
    s = torch.cat((torch.tensor(singular_values, dtype=torch.float64), rest))
    return ((u*s)@v.T).float()


@pytest.mark.parametrize("spectrum", [[1.2], [1.0554, 1.0396, 1.0342], [2.09, 1.46, 1.42]])
def test_lanczos_converges_where_power_iteration_stalls(spectrum):
    """最大奇异值 1.2、其余都是 1（稳定化线程要的用例），和训练后 BE 小模型那种前三个挨得很近的谱：Lanczos 收敛到真值；
    同样的谱上幂迭代 10 次差 1% 以上（以前的写法在那里按容差就停了）。"""
    matrix = linear_map(spectrum)
    function = lambda x: (x.reshape(x.shape[0], -1)@matrix.T).reshape(x.shape)
    base = torch.zeros(2, 16, 32)
    details = {}
    gain, vector = comparison._jacobian_lanczos(function, base, comparison.STABILITY_POWER_ITERATIONS, details)
    assert gain.tolist() == pytest.approx([spectrum[0]]*2, rel=1e-5) and details["converged"]
    assert details["method"] == "golub_kahan_lanczos" and details["products"] <= 2*details["iterations"]
    top = (spectrum+[1., 1.])[:3]
    assert details["top_singular_values"][0] == pytest.approx(top, rel=1e-4)
    assert (vector.flatten(1).norm(dim=1)-1).abs().max() < 1e-5
    assert torch.allclose(function(vector).flatten(1).norm(dim=1).double(), gain, rtol=1e-5)
    jacobian = comparison.jacobian_gain(lambda x, *_: function(x), base, None, None, None)
    assert jacobian.tolist() == pytest.approx([spectrum[0]]*2, rel=1e-5)
    if len(spectrum) > 1 and spectrum[0]-spectrum[1] < .05:
        x = torch.randn(512, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        dense = matrix.double()
        for _ in range(10):
            x = dense.T@(dense@x); x = x/x.norm()
        assert (dense@x).norm().item() < spectrum[0]*.99


def test_lanczos_contract():
    function = lambda x: 2*x
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError):
            comparison._jacobian_lanczos(function, torch.ones(1, 4), bad)
    details = {}
    gain, _ = comparison._jacobian_lanczos(function, torch.ones(2, 4), 50, details)   # 子空间满了也停
    assert gain.tolist() == pytest.approx([2., 2.]) and details["converged"] and details["iterations"] <= 4
    with pytest.raises(ValueError, match="nonfinite"):
        comparison._jacobian_lanczos(lambda x: x*float("inf"), torch.ones(1, 4), 5)


# ---------- 7. 训练、检查点 ----------

@pytest.mark.parametrize("mode", ["position", "content"])
def test_training_step_leaves_the_inactive_parameters_untouched(mode):
    model = perturb(make_be(mode))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.train()
    optimizer = training.make_optimizer(model)
    result = training.train_step(model, optimizer, make_batch([1., 2., 4., 8.]), loss_config=config(), completed_steps=3)
    assert set(result.loss_values) == learning.LOSS_NAMES and all(math.isfinite(v) for v in result.loss_values.values())
    after = dict(model.named_parameters())
    trunk = after["dynamics.condition_trunk.0.weight"]
    assert torch.equal(trunk[:, 1:], before["dynamics.condition_trunk.0.weight"][:, 1:])      # g 的 64 列：梯度恒为 0
    assert not torch.equal(trunk[:, :1], before["dynamics.condition_trunk.0.weight"][:, :1])
    for name in ("dynamics.token_q.weight", "dynamics.token_k.weight"):
        assert torch.equal(after[name], before[name]) == (mode == "position"), name
    for name in ("dynamics.be.gamma0_raw", "dynamics.be.mix_raw", "dynamics.token_v.weight", "dynamics.token_b_net.0.weight",
                 "p_in.log_scale")+(("dynamics.be.beta_raw",) if mode == "content" else ()):
        assert not torch.equal(after[name], before[name]), name


def test_checkpoint_round_trip_and_mismatch(tmp_path):
    from test_inv_readout_inverse import make_model
    from test_training import e06_provenance
    cfg = config()
    def saved(model, name):
        path = tmp_path/name
        digest = training.save_training_checkpoint(path, model=model, optimizer=training.make_optimizer(model), loss_config=cfg,
            condition="full", completed_steps=0, sampling_state=dict(kind="explicit_prepared_batches", next_batch_index=0,
                query_generator_state=torch.Generator().manual_seed(2703).get_state()), provenance=e06_provenance())
        return path, digest
    def load(path, digest, model):
        return training.load_training_checkpoint(path, expected_sha256=digest, model=model, optimizer=training.make_optimizer(model),
            loss_config=cfg, condition="full", expected_provenance=e06_provenance())
    source = perturb(make_be())
    with torch.no_grad():
        source.dynamics.be.mix_raw.fill_(.3)
    path, digest = saved(source, "be.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["model_config"]["dynamics"]["bounded_expansion"] == "position"
    target = make_be(seed=4)
    assert load(path, digest, target).completed_steps == 0
    assert all(torch.equal(p, dict(source.named_parameters())[n]) for n, p in target.named_parameters())
    for other in (make_model("b"), make_be("content")):
        with pytest.raises((ValueError, RuntimeError)):
            load(path, digest, other)
    for a, b in ((make_model("b"), make_be()), (make_be(), make_model("b")), (make_be(), make_be("content"))):
        with pytest.raises(RuntimeError):
            b.load_state_dict(a.state_dict(), strict=True)
    plain, plain_digest = saved(make_model("b"), "off.pt")
    with pytest.raises((ValueError, RuntimeError)):
        load(plain, plain_digest, make_be())


# ---------- 8. 协议、变体、入口 ----------

def be_structure(monkeypatch, bounded="be", inverse="b", cap=None):
    monkeypatch.setenv(checks.PARTITION_ENV, "dyadic")
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "shared")
    monkeypatch.setenv(checks.READOUT_INVERSE_ENV, inverse)
    monkeypatch.setenv(checks.BOUNDED_EXPANSION_ENV, bounded)
    if cap is not None:
        monkeypatch.setenv(checks.SPECTRAL_CAP_ENV, cap)


@pytest.mark.parametrize("bounded,structure,count", [("be", "position", 228_165), ("bec", "content", 228_166)])
def test_variant_protocol_calibration_and_model(v7, monkeypatch, bounded, structure, count):
    from po_jepa.runtime import v7jobs
    be_structure(monkeypatch, bounded)
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                   bounded_expansion=bounded, painter="on")
    assert checks.v7_variant() == variant and v7jobs.with_variant(dict(condition="po_jepa_full"))["variant"] == variant
    assert checks.v7_calibration_path().name == f"double_well-2000-u10000~dyadic~K16c~invb~{bounded}~paint.yaml"
    dynamics = checks.load_protocol()["model"]["dynamics"]
    assert dynamics["bounded_expansion"] == structure and dynamics["action_norm_bound"] == pytest.approx(BOUND, abs=1e-15)
    assert checks.BOUNDED_EXPANSION_CONDITIONS == ("po_jepa_full", "po_jepa_no_consistency", "po_jepa_time_only",
                                                   "po_jepa_space_only")
    for condition in checks.BOUNDED_EXPANSION_CONDITIONS:
        model, _ = comparison.build_condition(condition, CPU)
        assert model.dynamics.config.bounded_expansion == structure and comparison.bounded_expansion_on(model)
        assert sum(p.numel() for p in model.parameters()) == count
        training._parameters(model)
    # 容量对齐（1% 容差）照旧：同宽 TF 228,064；不参与计算的参数单独记（BE：Q、K 和 g 的 64 列 12,288；BE-c：4,096）
    # PAINT：G（90,112）换成画图部分（90,594），预登记的三个 TF 候选里仍选前馈 224（228,064）
    assert abs(228_064-count)/count < .01
    choice = comparison.choose_architecture()
    assert choice["matched"] and choice["selected"]["feedforward"] == 224 and choice["po_parameters"] == count
    # BE-fix1（Codex BEcode1 P2）原来在这里也拒绝 rollout_sup；MS（2026-12-13）起补跑标定在 BE 下只标它的 λ_r，放行
    # （建出来和 full 相同、λ_r 读补跑标定，见 tests/test_ms_rollout_sup_main_structure.py），其余照旧拒绝
    checks.require_variant_allowed("po_jepa_rollout_sup")
    for condition in ("transformer_consistency", "matched_transformer", "koopman", "fixed_fourier"):
        with pytest.raises(ValueError, match="限放大结构"):
            comparison.build_condition(condition, CPU)
    checks.require_variant_allowed(None, "calibrate")
    assert checks.variant_suffix(variant) == f"~dyadic~K16c~invb~{bounded}~paint"


def test_variant_env_contract(v7, monkeypatch):
    for setup, message in ((dict(bounded="BE"), checks.BOUNDED_EXPANSION_ENV), (dict(bounded="be", inverse="off"), "inverse"),
                           (dict(bounded="be", cap="1"), "none")):
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        be_structure(monkeypatch, **setup)
        with pytest.raises(ValueError, match=message):
            checks.v7_variant()
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    be_structure(monkeypatch)
    monkeypatch.setenv(checks.DAMPING_FLOOR_ENV, "0.05")
    with pytest.raises(ValueError):
        checks.v7_variant()
    monkeypatch.delenv(checks.DAMPING_FLOOR_ENV)
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "none")
    with pytest.raises(ValueError, match="shared"):
        checks.v7_variant()
    monkeypatch.delenv(checks.PROTOCOL_ENV)
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "shared")
    with pytest.raises(ValueError, match="v7"):
        checks.load_protocol()


def test_labels_agree_between_runtime_summaries_and_job_table():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_be")
    small = load_module(TOOLS/"summarize_small_validation.py", "summarize_sv_be")
    base = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b")
    for bounded, variant_ in (("be", jobs.SUPP_BE), ("bec", jobs.SUPP_BEC)):
        variant = dict(base, bounded_expansion=bounded)
        assert summary._variant_suffix(dict(variant=variant)) == f"~dyadic~K16c~invb~{bounded}"
        assert small.variant_label(variant) == f"dyadic-invb-K16c-{bounded}"
        assert jobs.supp_root(*variant_).rsplit("/", 1)[1] == small.variant_label(variant)
        assert summary._variant_suffix(dict(variant=dict(variant, segment_truth="1"))) == f"~dyadic~K16c~invb~{bounded}~st1"
        assert small.variant_label(dict(variant, segment_truth="1")) == f"dyadic-invb-K16c-{bounded}-st1"


def test_job_env_restores_the_switch(tmp_path, monkeypatch):
    module = load_module(TOOLS/"plan_v7.py", "plan_v7_be")
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_BOUNDED_EXPANSION="bec"))
    job = dict(seed=1703, updates=10000, dataset="double_well-2000", condition="po_jepa_full")
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(job))
    module._job_env(tmp_path/"a")
    assert os.environ["PO_JEPA_BOUNDED_EXPANSION"] == "off"
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b", bounded_expansion="be")
    (tmp_path/"b").mkdir(); (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=variant)))
    module._job_env(tmp_path/"b")
    assert (os.environ["PO_JEPA_BOUNDED_EXPANSION"], os.environ["PO_JEPA_READOUT_INVERSE"]) == ("be", "b")


def test_run_py_passes_and_checks_the_flag(monkeypatch, tmp_path):
    import subprocess
    run = load_module(ROOT/"run.py", "run_be")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "10000",
              "--device", "cpu"]
    structure = ["--complement", "shared", "--readout-inverse", "b"]
    assert run.main(["calibrate", *common, *structure, "--bounded-expansion", "be", "--output", str(tmp_path/"o1")]) == 0
    assert seen[-1]["PO_JEPA_BOUNDED_EXPANSION"] == "be"
    assert run.main(["run", *common, *structure, "--bounded-expansion", "bec", "--condition", "po_jepa_space_only", "--seed", "1703",
                     "--output", str(tmp_path/"o2")]) == 0
    assert seen[-1]["PO_JEPA_BOUNDED_EXPANSION"] == "bec"
    assert run.main(["calibrate", *common, "--output", str(tmp_path/"o3")]) == 0
    assert "PO_JEPA_BOUNDED_EXPANSION" not in seen[-1]
    # MS（2026-12-13）：补跑标定、check-addon 在 BE 下只标、只查能建的条件；rollout_sup 放行
    for i, argv in enumerate((["calibrate-addon", *common, *structure, "--bounded-expansion", "be"],
                              ["run", *common, *structure, "--bounded-expansion", "bec", "--condition", "po_jepa_rollout_sup", "--seed", "1703"])):
        assert run.main([*argv, "--output", str(tmp_path/f"ms{i}")]) == 0
    n = len(seen)
    for argv in (["run", *common, *structure, "--bounded-expansion", "be", "--condition", "transformer_consistency", "--seed", "1703"],
                 ["run", *common, *structure, "--bounded-expansion", "bec", "--condition", "koopman", "--seed", "1703"],
                 ["calibrate", *common, *structure, "--bounded-expansion", "on"]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(tmp_path/"bad")])
    monkeypatch.setenv("PO_JEPA_BOUNDED_EXPANSION", "bec")                     # 继承的环境变量和参数不同：拦
    with pytest.raises(SystemExit):
        run.main(["calibrate", *common, *structure, "--bounded-expansion", "be", "--output", str(tmp_path/"bad")])
    assert len(seen) == n


# ---------- 9. 验证点的只读观测 ----------

@pytest.mark.parametrize("mode", ["position", "content"])
def test_snapshot_is_read_only_and_records_the_three_gains(mode):
    model = perturb(make_be(mode))
    model.train()
    for p in model.parameters():
        p.grad = torch.full_like(p, .5)
    before = {n: (p.detach().clone(), p.grad.clone()) for n, p in model.named_parameters()}
    state = torch.random.get_rng_state()
    z, controls, duration = make_z(2), make_controls([1., 2.]), durations(1., 2.)
    record = comparison.bounded_expansion_snapshot(model, z, controls, duration, GRID)
    assert torch.equal(torch.random.get_rng_state(), state)
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n][0]) and torch.equal(p.grad, before[n][1]), n
    assert not any(k.endswith("_error") for k in record), record
    assert record["structure"] == mode and record["expansion_rate"] == pytest.approx(.45)
    assert record["latent_bound"] == pytest.approx([math.exp(.45), math.exp(.9)])
    assert record["latent_gain_converged"] and record["latent_gain_method"] == "golub_kahan_lanczos"
    assert record["latent_gain_stop_reason"] in ("residual", "plateau")
    assert len(record["latent_gain_top_singular_values"][0]) == 3 and record["latent_gain_products"] >= 2
    assert not record["latent_bound_exceeded"] and all(0 < r < 1 for r in record["latent_gain_ratio"])
    assert record["inactive_parameter_count"] == (12_288 if mode == "position" else 4_096)
    assert record["normalized_attention_operator_norm"] <= 1+1e-6
    if mode == "position":       # 连接不随状态变：有限差分（含图谱那一项，很小）和自动微分只差二阶项；content 的 top-r 会变，不比
        assert record["latent_fd_gain"] == pytest.approx(record["latent_gain"], rel=2e-2)
    # PAINT：BE 没有 G，推论 1 的界不含画图部分，不记；记两个门（ρ(τ) = 1 − exp(−rτ)，τ = 1、2）和画图部分的响应
    assert "corollary1_bound" not in record and record["scale_condition"] > 1
    assert record["free_perpendicular_spectral"] == 0 and not record["graph_flagged"]
    paint, erase = record["painter_paint_gate"], record["painter_erase_gate"]
    assert paint[1] == pytest.approx(1-(1-paint[0])**2, rel=1e-5) and erase[1] == pytest.approx(1-(1-erase[0])**2, rel=1e-4)
    assert len(record["painter_response"]) == 2 and all(math.isfinite(v) for v in record["painter_response"])
    flow, x = comparison.latent_flow(model, z, controls, duration, GRID)
    frozen, _ = comparison.frozen_routing(model, flow, x)
    gain = comparison._jacobian_lanczos(frozen, x, comparison.STABILITY_POWER_ITERATIONS, {})[0]
    assert record["latent_gain"] == pytest.approx(gain.tolist(), rel=1e-6)
    assert record["latent_gain_routing"] == "frozen_on_reference_trajectory"
    if mode == "content":                    # 连接随状态变的那一个另记，不和界比
        feedback = comparison._jacobian_lanczos(flow, x, comparison.STABILITY_POWER_ITERATIONS, {})[0]
        assert record["latent_gain_content_feedback"] == pytest.approx(feedback.tolist(), rel=1e-6)
    else:
        assert "latent_gain_content_feedback" not in record
    assert all(m.training for m in model.modules())


# ---------- 10. 任务表 c3-supp 的 WB / WBc ----------

OUT = "../../results-small-validation/c3-supp"
BE_ROOT, BEC_ROOT, CONTROL, TF = f"{OUT}/dyadic-invb-K16c-be", f"{OUT}/dyadic-invb-K16c-bec", f"{OUT}/dyadic-invb-K16c-sn1", \
    f"{OUT}/dyadic-zero-tf"
SCENES = ("advection_diffusion", "double_well", "van_der_pol")


def runs_of(lines):
    return [shlex.split(l) for l in lines if l.startswith("python run.py run ")]


def test_wb_and_wbc_tables(tmp_path):
    supp = lambda batches, caps: jobs.job_lines("c3-supp", supp_batches=batches, supp_caps=caps)
    wb, wbc, w = supp(("WB",), ("1",)), supp(("WBc",), None), supp(("W",), ("1",))
    cells = lambda lines: [(arg(a, "--output").rsplit("/", 3)[0], arg(a, "--system"), arg(a, "--seed"), arg(a, "--condition"))
                           for a in runs_of(lines)]
    assert cells(wb) == ([(BE_ROOT, s, "1703", "po_jepa_full") for s in SCENES]+[(CONTROL, s, "1703", "po_jepa_full") for s in SCENES]
                         +[c for c in cells(w) if c[0] == TF])
    assert cells(wbc) == [(BEC_ROOT, s, "1703", "po_jepa_full") for s in SCENES]
    # 对照和 TF 的命令（含标定）和第一波 W 的逐字相同：跑过的会跳过
    shared = [l for l in wb if l.startswith("python run.py") and (CONTROL+"/" in l or TF+"/" in l)]
    assert shared and set(shared) <= set(w)
    for lines, root, bounded in ((wb, BE_ROOT, "be"), (wbc, BEC_ROOT, "bec")):
        python = [shlex.split(l) for l in lines if l.startswith("python run.py")]
        mine = [a for a in python if arg(a, "--output").startswith(root+"/")]
        assert sum(a[2] == "calibrate" for a in mine) == 3 and sum(a[2] == "run" for a in mine) == 3
        for a in python:
            assert all(a.count(flag) == 1 for flag in SWITCHES), a
            here = arg(a, "--output").startswith(root+"/")
            assert arg(a, "--bounded-expansion") == (bounded if here else "off")
            if here:
                assert (arg(a, "--readout-inverse"), arg(a, "--spectral-cap"), arg(a, "--damping-floor"), arg(a, "--complement"),
                        arg(a, "--modes"), arg(a, "--segment-truth")) == ("b", "none", "0", "shared", "16", "0")
    assert [s["name"] for s in write(tmp_path, wb, "wb.txt")] and [s["name"] for s in write(tmp_path, wbc, "wbc.txt")]
    for batches, caps in ((("WB",), ("0.5",)), (("WB",), ("1", "0.5")), (("WBc",), ("1",)), (("WB", "1"), ("1",)), (("WBc", "W"), ("1",))):
        with pytest.raises(ValueError):
            supp(batches, caps)


def test_wb_and_wbc_lines_are_accepted_and_refuse_a_polluted_environment(tmp_path, monkeypatch):
    entry = load_module(ROOT/"run.py", "c3supp_run_py_be")
    seen = []
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    lines = jobs.job_lines("c3-supp", supp_batches=("WB",), supp_caps=("1",))+jobs.job_lines("c3-supp", supp_batches=("WBc",), supp_caps=None)
    argvs = [shlex.split(l) for l in lines if l.startswith("python run.py")]
    for argv in argvs:
        for name in (*ENVS, "PO_JEPA_BOUNDED_EXPANSION"):
            monkeypatch.delenv(name, raising=False)
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, argv
        assert seen[-1].get("PO_JEPA_BOUNDED_EXPANSION", "off") == arg(argv, "--bounded-expansion")
        flipped = "off" if arg(argv, "--bounded-expansion") != "off" else "bec"
        monkeypatch.setenv("PO_JEPA_BOUNDED_EXPANSION", flipped)
        with pytest.raises(SystemExit) as error:
            entry.main(argv[2:])
        assert error.value.code == 2
    assert {arg(a, "--bounded-expansion") for a in argvs} == {"be", "bec", "off"}


def test_lanczos_residual_matches_the_independent_one():
    """记录的相对残差 = |Jᵀx − σ̂y|/σ̂（y 是返回的右 Ritz 向量，x = Jy/σ̂），对照独立算出的；步数不够时报 limit、不算收敛。"""
    matrix = linear_map([1.0554, 1.0396, 1.0342], tail=(1.03, .3))     # 尾部连续：Krylov 子空间不会几步就满
    function = lambda x: (x.reshape(x.shape[0], -1)@matrix.T).reshape(x.shape)
    base = torch.zeros(2, 16, 32)
    for steps in (6, 12):
        details = {}
        gain, vector = comparison._jacobian_lanczos(function, base, steps, details)
        y = vector.reshape(2, -1).double()
        x = y@matrix.double().T/gain[:, None]
        independent = (x@matrix.double()-gain[:, None]*y).norm(dim=1)/gain
        assert details["relative_residual"] == pytest.approx(independent.tolist(), rel=1e-3, abs=1e-7)
        assert min(details["relative_residual"]) > 1e-4 and details["stop_reason"] == "limit" and not details["converged"]
        assert details["iterations"] == steps and gain.max().item() < 1.0554



# ---------- 11. BE-fix1（Codex BEcode1）：content 的潜在增益要固定连接；零输入的快照 ----------

def content_counterexample():
    """Codex BEcode1 P1 的反例（NumPy 独立实现，这里用模型复现）：只用 2 个通道，4 个 token 向量各重复 16 次，
    Q̄ = K̄ 读 y、x 的这两个通道各 1/√2，V̄ = I，θ → 1，β → 2，阻尼 → 0，B 和残差输出为 0，位置偏置为 0，r = N。"""
    model = make_be("content", top_r=64)
    d = model.dynamics
    with torch.no_grad():
        for head in (d.gamma_head, d.omega_head):
            head.weight.zero_()
        d.gamma_head.bias.fill_(-60.)
        d.omega_head.bias.zero_()
        d.be.gamma0_raw.fill_(-60.)
        d.be.mix_raw.fill_(20.)
        d.be.beta_raw.fill_(20.)
        d.token_v.weight.copy_(torch.eye(64))
        q = torch.zeros(32, 128)
        q[0, 0] = q[1, 1] = q[0, 64] = q[1, 65] = 2**-.5
        d.token_q.weight.copy_(q)
        d.token_k.weight.copy_(q)
        for layer in (d.token_b_net[2], d.token_residual_net[2]):
            layer.weight.zero_()
            layer.bias.zero_()
    d._token_pair_bias = lambda _: torch.zeros(64, 64)
    tokens = torch.tensor([[.1257302211, -.1321048633], [.6404226504, .1049001172], [-.5356693732, .3615950549],
                           [1.3040000451, .9470809631]])
    x = torch.zeros(1, 64, 64)
    x[0, :, :2] = tokens.repeat_interleave(16, 0)
    controls = make_controls([1.])
    controls = replace(controls, u_values=torch.where(torch.isfinite(controls.u_values), torch.zeros_like(controls.u_values),
                                                      controls.u_values))
    return model, x, controls


def test_content_latent_gain_freezes_the_connection():
    model, x, controls = content_counterexample()
    flow, _ = comparison.latent_flow(model, make_z(1), controls, durations(1.), GRID)
    frozen, evaluations = comparison.frozen_routing(model, flow, x)
    assert evaluations == 4                                                     # 4 步指数欧拉，每步一次 F
    fixed, details = comparison._jacobian_lanczos(frozen, x, 300, {}), None
    feedback = comparison._jacobian_lanczos(flow, x, 300, {})[0]
    assert fixed[0].item() == pytest.approx(1.4491706, rel=1e-5)               # Codex 的 NumPy 读数 1.4491706427
    assert feedback.item() == pytest.approx(2.3265388, rel=1e-5)               # 2.3265387788
    assert fixed[0].item() <= step_bound(.45, 1.) < math.exp(.45) < feedback.item()
    with torch.no_grad():
        assert torch.equal(frozen(x), flow(x))                                  # 参考点上前向相同，只是雅可比不含 dW̃
    assert "_routing_tape" not in model.dynamics.__dict__


def test_frozen_routing_is_a_no_op_for_position_and_checks_the_evaluation_count():
    model = perturb(make_be("position"))
    z, controls, duration = make_z(2), make_controls([1., 2.]), durations(1., 2.)
    flow, x = comparison.latent_flow(model, z, controls, duration, GRID)
    frozen, evaluations = comparison.frozen_routing(model, flow, x)
    assert evaluations > 0
    a = comparison._jacobian_lanczos(frozen, x, 60, {})[0]
    b = comparison._jacobian_lanczos(flow, x, 60, {})[0]
    assert torch.allclose(a, b, rtol=1e-6)
    short, _ = comparison.latent_flow(model, z, controls, durations(.5, 1.), GRID)
    for record_flow, run_flow in ((short, flow), (flow, short)):              # 调度不同：形状对不上或条数对不上，都报错
        with pytest.raises(ValueError, match="frozen routing"):
            _replay_with(model, record_flow, run_flow, x)
    assert "_routing_tape" not in model.dynamics.__dict__


def _replay_with(model, record_flow, run_flow, x):
    """用 record_flow 记连接，再用 run_flow 回放（步数不同时必须报错）。"""
    tape = dict(mode="record", entries=[], position=0)
    model.dynamics._routing_tape = tape
    try:
        with torch.no_grad():
            record_flow(x)
        tape["mode"] = "replay"
        with torch.no_grad():
            run_flow(x)
        if tape["position"] != len(tape["entries"]):
            raise ValueError("frozen routing: fewer right-hand-side evaluations than recorded")
    finally:
        del model.dynamics._routing_tape


@pytest.mark.parametrize("mode", ["position", "content"])
def test_zero_input_snapshot_is_strict_json(mode, tmp_path):
    """Codex BEcode1 P2：零输入时有限差分是 0/0。现在记成 *_error，整份记录能按 allow_nan=False 写盘。"""
    from po_jepa.runtime import data
    model = make_be(mode)
    z = torch.zeros((2, 64, E))
    record = comparison.bounded_expansion_snapshot(model, z, make_controls([1., 2.]), durations(1., 2.), GRID)
    data.cache._write_json(tmp_path/"stability.json", dict(bounded_expansion=record))
    assert "not measurable" in record["finite_difference_error"]
    assert "latent_fd_gain" not in record and "graph_response" not in record
    if mode == "content":
        assert "latent_gain_content_feedback" in record or "latent_gain_content_feedback_error" in record
    nested = dict(a=float("nan"), b=[1., float("inf")], c=dict(d=[float("nan")], e=2.), f="x")
    comparison._drop_nonfinite(nested)
    assert set(nested) == {"a_error", "b_error", "c", "f"} and set(nested["c"]) == {"d_error", "e"}

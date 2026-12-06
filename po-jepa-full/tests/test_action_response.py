"""B1 动作响应通道（2026-12-06，默认关；model.py、dynamics.py 模块说明，docs/segments/B1.md）。

S_{n+1} = E_n S_n + H_n f_n，f_n = [Ψᵀ B(X_0) a_n; P_⊥ B(X_0) a_n]，S_0 = 0；画图部分 token 多一项 Linear_S(κ·S_τ)，κ = 1/预算。
对照 noprop：S⁰ = ∫₀^τ B(X_0) a(s) ds。

数值核对用独立写法：响应态用 float64 的增广矩阵指数 exp([[A, f], [0, 0]]·L) 对每段动作整段积分（实现是 max_step 小步 + 闭式
E、H），投影用 Ψᵀ 和 G − ΨΨᵀG 直接写；noprop 直接 Σ 段长 × f；token 输入直接拼 κ·S·W_Sᵀ。关时逐位不变由三处覆盖：这里核
关时不建任何新东西、调用和以前相同；旧测试（test_painter、test_be_bounded_expansion、test_scale…）照旧通过；交接里的一次性脚本
对照底座 2328b8f 两步训练逐位相同。
"""
import hashlib
import math
import shlex
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from po_jepa.dynamics import IntegratorConfig, ModalDynamics
from po_jepa.model import (ACTION_RESPONSES, PAINTER_SPEC, POJEPA, Painter, ProjectionConfig, action_response_feedforward,
                           painter_parameter_names)
from po_jepa.runtime import checks, comparison, learning, training
from po_jepa.spectral import GraphConfig, GraphSpectrum

from test_be_bounded_expansion import be_config
from test_inv_readout_inverse import (CPU, E, ENVS, GRID, ROOT, TOOLS, arg, config, durations, load_module, make_batch, make_z,
                                      perturb)
from test_painter import paint
from test_s28b_dyadic_zero_init import make_controls
from test_scale import main_structure, v20000  # noqa: F401  (fixture)

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402


def build(response=None, *, mode="position", seed=1703, spec=None):
    """test_be_bounded_expansion.make_be 的写法（K16c、互逆 b、BE 带画图部分，E = 96、8×8 网格），画图部分规格可加 action_response。"""
    torch.manual_seed(seed)
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E, fixed_modes=True)
    painter = dict(PAINTER_SPEC if spec is None else spec, **({} if response is None else dict(action_response=response)))
    return POJEPA(ProjectionConfig(E, 64, readout="residual", readout_inverse="b"), GraphSpectrum(graph),
                  ModalDynamics(be_config(mode)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]),
                  painter_spec=painter)


def grow_b(model, seed=11, scale=.4):
    """把 B 网络挪离初值（初始时 B(X)a 很小，S 只有 1e-3 量级，很多错误看不出来）；上限照样起作用。"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.dynamics.token_b_net.parameters():
            p.add_(torch.randn(p.shape, generator=g)*scale)
    return model


def make(response="on", **kwargs):
    model = grow_b(perturb(build(response, **kwargs)))
    paint(model)
    if response is not None:
        with torch.no_grad():
            model.painter.response.weight.mul_(3.)
    return model


def scaled(controls, factor):
    return replace(controls, u_values=controls.u_values*factor)


# ---------- 1. 默认关：不建任何新东西 ----------

def test_off_builds_nothing_and_on_only_adds_the_last_painter_parameter():
    off, on = build(), build("on")
    assert off.action_response == "off" and off.painter.action_response == "off" and not hasattr(off.painter, "response")
    assert [n for n, _ in off.painter.named_parameters()] == painter_parameter_names(PAINTER_SPEC["layers"])
    assert [n for n, _ in on.painter.named_parameters()] == painter_parameter_names(PAINTER_SPEC["layers"], True)
    assert painter_parameter_names(4, True)[-1] == "response.weight" and painter_parameter_names(4)[-1] == "head.bias"
    # Linear_S 建在最后：同一画图部分规格下其余参数的初值逐位不变（正式协议另削减前馈宽度，那时不保证）；不带偏置；d×w
    shared = dict(off.named_parameters())
    for name, p in on.named_parameters():
        if name != "painter.response.weight":
            assert torch.equal(p, shared[name]), name
    assert on.painter.response.bias is None and on.painter.response.weight.shape == (PAINTER_SPEC["width"], 64)
    assert on.painter.response_scale == 20. == 1/.05
    training._parameters(on)
    training._parameters(off)
    # 初始时 head 为 0：开不开同一个预测（通道从“什么都不做”开始）
    z, tau = make_z(2), durations(1., 4.)
    controls = make_controls(tau.tolist(), seed=2)
    with torch.no_grad():
        assert torch.equal(on(z, controls, tau, GRID), off(z, controls, tau, GRID))
    # 关时 trace 没有响应态，integrate_segments 不给 response 时 response_propagation 只能是默认值
    with torch.no_grad():
        trace = off.trace_forward(z, controls, tau, GRID)
    assert trace.response is None and trace.integration.response is None
    query = off.prepare_query(z, GRID)
    with pytest.raises(ValueError, match="response_propagation"):
        off.dynamics.integrate_segments(query.initial_coefficients, controls, query.dynamics, duration=tau,
                                        config=off.integrator, response_propagation=False)


def test_spec_and_call_contracts():
    with pytest.raises(ValueError, match="action_response"):
        build("off")                                   # 关就是不写这个键（快照不多出一个键）
    with pytest.raises(ValueError, match="action_response"):
        build("yes")
    with pytest.raises(ValueError, match="painter_spec"):
        build(spec=dict(PAINTER_SPEC, extra=1))
    with pytest.raises(ValueError, match="response_scale"):
        Painter(E, 64, PAINTER_SPEC, 20.)
    with pytest.raises(ValueError, match="response_scale"):
        Painter(E, 64, dict(PAINTER_SPEC, action_response="on"), None)
    assert ACTION_RESPONSES == ("on", "noprop") and checks.ACTION_RESPONSES == ("off", "on", "noprop")
    on, off = make("on"), make(None)
    z, tau = make_z(1), durations(2.)
    controls = make_controls(tau.tolist())
    with torch.no_grad():
        trace = on.trace_forward(z, controls, tau, GRID)
        start = on.synthesize(trace.query.initial_coefficients, trace.query)
        with pytest.raises(ValueError, match="response"):
            on.read_out(z, start, trace.synthesized, trace.query, tau)            # 开着时必须给 S_τ
        with pytest.raises(ValueError, match="response"):
            off.read_out(z, start, trace.synthesized, trace.query, tau, response=trace.response)
        with pytest.raises(ValueError, match="response"):
            on.integrate_internal_continuation(trace.query, trace.query.initial_coefficients, controls, tau)
        with pytest.raises(ValueError, match="response"):
            on.painter(z, trace.synthesized, start, GRID, tau, response=trace.response[:, :8])


# ---------- 2. 响应态的数学 ----------

def reference_response(model, z, controls, tau, *, propagate=True):
    """独立写法（float64）：每段动作常值，exp([[A, f], [0, 0]]·L) 一次积完一段；f = [Ψᵀ G; G − ΨΨᵀ G]，G = B(X_0)a。"""
    from po_jepa.actions import clip_action_segments
    with torch.no_grad():
        query = model.prepare_query(z, GRID)
        context = query.dynamics
        blocks = context.coefficients.a_blocks.double()                     # [B, K+N, 32, 2, 2]
        basis = context.basis.double()
        clipped = clip_action_segments(controls, start=torch.zeros_like(tau), end=tau)
        out = []
        for b in range(z.shape[0]):
            s = torch.zeros(blocks.shape[1], 64, dtype=torch.float64)
            for j in range(int(clipped.n_segments[b])):
                length = float(clipped.ends[b, j]-clipped.starts[b, j])
                g = torch.einsum("ncd,d->nc", context.b_field[b].double(), clipped.u_values[b, j].double())
                modal = basis[b].T@g
                f = torch.cat((modal, g-basis[b]@modal), dim=0)
                if not propagate:
                    s = s+length*f
                    continue
                aug = torch.zeros(blocks.shape[1], 32, 3, 3, dtype=torch.float64)
                aug[..., :2, :2] = blocks[b]
                aug[..., :2, 2] = f.reshape(-1, 32, 2)
                step = torch.linalg.matrix_exp(aug*length)
                pairs = s.reshape(-1, 32, 2)
                s = (torch.einsum("rpij,rpj->rpi", step[..., :2, :2], pairs)+step[..., :2, 2]).reshape(-1, 64)
            out.append(s)
        return torch.stack(out), query


@pytest.mark.parametrize("response", ["on", "noprop"])
def test_response_matches_the_exact_integral(response):
    model = make(response)
    z, tau = make_z(3, seed=1), durations(1., 2.5, 8.)
    controls = make_controls(tau.tolist(), seed=4)
    want, query = reference_response(model, z, controls, tau, propagate=response == "on")
    with torch.no_grad():
        trace = model.trace_forward(z, controls, tau, GRID)
    got = trace.integration.response.double()
    assert want.shape == got.shape == (3, 8+64, 64)               # K = 8 个模态 + 64 个 token
    rel = ((got-want).flatten(1).norm(dim=1)/want.flatten(1).norm(dim=1)).max().item()
    assert rel < 2e-6, rel
    # token 场 S_τ = Ψ S[:K] + S[K:]（和状态同一种合成）
    field = query.dynamics.basis.double()@want[:, :8]+want[:, 8:]
    assert torch.allclose(trace.response.double(), field, rtol=0, atol=2e-6*field.abs().max().item())
    # 两种写法确实不同（传播算子起作用）
    if response == "on":
        flat, _ = reference_response(model, z, controls, tau, propagate=False)
        assert ((flat-want).norm()/want.norm()).item() > 1e-3


def test_response_is_linear_in_the_actions_and_exactly_zero_without_them():
    model = make("on")
    z, tau = make_z(2, seed=3), durations(2., 8.)
    a, b = make_controls(tau.tolist(), seed=5), make_controls(tau.tolist(), seed=6)
    with torch.no_grad():
        run = lambda c: model.trace_forward(z, c, tau, GRID).integration.response
        s_a, s_b = run(a), run(b)
        # 乘 1/2（2 的幂）在浮点里精确，B(X)(a/2) = B(X)a/2 逐位，E、H 不读动作：S 逐位减半
        assert torch.equal(run(scaled(a, .5)), s_a*.5)
        mixed = replace(a, u_values=(a.u_values+b.u_values)*.5)
        assert torch.allclose(run(mixed), (s_a+s_b)*.5, rtol=0, atol=1e-6*s_a.abs().max().item())
        zero = run(scaled(a, 0.))
        assert torch.equal(zero, torch.zeros_like(zero)) and s_a.abs().max() > 0
        # 零动作时多出来的 token 项恰好为 0：预测和把这一项拿掉逐位相同
        trace = model.trace_forward(z, scaled(a, 0.), tau, GRID)
        start = model.synthesize(trace.query.initial_coefficients, trace.query)
        with_term = model.painter(z, trace.synthesized, start, GRID, tau, response=trace.response)
        model.painter.action_response = "off"
        try:
            without = model.painter(z, trace.synthesized, start, GRID, tau)
        finally:
            model.painter.action_response = "on"
    assert torch.equal(with_term, without)


def test_response_does_not_feed_back_and_obeys_the_bound():
    """S 不反馈进状态（终点状态和不算 S 时逐位相同）；BE 下 ‖S_τ‖ ≤ max‖B(X_0)a‖·(1 − e^{−γ_min τ})/γ_min。"""
    model = make("on")
    z, tau = make_z(3, seed=7), durations(1., 4., 8.)
    controls = make_controls(tau.tolist(), seed=8)
    with torch.no_grad():
        query = model.prepare_query(z, GRID)
        plain = model.dynamics.integrate_segments(query.initial_coefficients, controls, query.dynamics, duration=tau,
                                                  config=model.integrator)
        both = model.dynamics.integrate_segments(query.initial_coefficients, controls, query.dynamics, duration=tau,
                                                 config=model.integrator, response=torch.zeros_like(query.initial_coefficients))
        assert torch.equal(plain.final, both.final) and torch.equal(plain.n_steps, both.n_steps)
        gamma = query.dynamics.coefficients.gamma.double()
        for b in range(3):
            g = gamma[b].min().item()
            valid = controls.u_values[b, :int(controls.n_segments[b])].double()
            drive = max(torch.einsum("ncd,d->nc", query.dynamics.b_field[b].double(), u).norm().item() for u in valid)
            bound = drive*(1-math.exp(-g*float(tau[b])))/g
            norm = both.response[b].double().norm().item()
            assert 0 < norm <= bound*(1+1e-5), (norm, bound)
            assert g >= model.dynamics.bounded_weights().gamma0.item()*(1-1e-6)


def test_gradient_reaches_b_and_a_through_the_response():
    model = make("on")
    z, tau = make_z(2, seed=9), durations(2., 4.)
    controls = make_controls(tau.tolist(), seed=10)
    response = model.trace_forward(z, controls, tau, GRID).integration.response
    first = model.dynamics.token_b_net[0].weight
    gamma = [p for n, p in model.dynamics.named_parameters() if n.startswith("condition_trunk")][0]
    grads = torch.autograd.grad(response.square().sum(), (first, gamma), allow_unused=True)
    assert all(g is not None and g.abs().max() > 0 and torch.isfinite(g).all() for g in grads)


def test_token_input_adds_kappa_s_through_the_bias_free_map():
    model = make("on")
    painter = model.painter
    z, tau = make_z(2), durations(1., 4.)
    end, start, s = torch.randn(2, 64, 64), torch.randn(2, 64, 64), torch.randn(2, 64, 64)*.05
    seen = []
    handle = painter.body.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    try:
        with torch.no_grad():
            painter(z, end, start, GRID, tau, response=s)
            painter(z, end, start, GRID, tau, response=torch.zeros_like(s))
    finally:
        handle.remove()
    expected = 20.*s@painter.response.weight.detach().T
    assert torch.allclose(seen[0]-seen[1], expected, rtol=1e-5, atol=1e-5) and expected.abs().max() > 1e-2
    # κ 跟着动作预算：预算 0.2 时 κ = 5
    torch.manual_seed(0)
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E, fixed_modes=True)
    wide = POJEPA(ProjectionConfig(E, 64, readout="residual", readout_inverse="b"), GraphSpectrum(graph),
                  ModalDynamics(be_config(action_path_budget=.2)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]),
                  painter_spec=dict(PAINTER_SPEC, action_response="on"))
    assert wide.painter.response_scale == 5.


# ---------- 3. 训练、检查点、工具 ----------

@pytest.mark.parametrize("response", ["on", "noprop"])
def test_training_step_moves_the_channel_and_b(response):
    model = paint(build(response))
    model.train()
    optimizer = training.make_optimizer(model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for step in range(2):
        result = training.train_step(model, optimizer, make_batch([1., 2., 4., 8.], seed=step), loss_config=config(),
                                     completed_steps=3+step)
        assert set(result.loss_values) == learning.LOSS_NAMES and all(math.isfinite(v) for v in result.loss_values.values())
    after = dict(model.named_parameters())
    for name in ("painter.response.weight", "dynamics.token_b_net.0.weight"):
        assert not torch.equal(after[name], before[name]), name


def test_checkpoint_round_trip_and_cross_refusal(tmp_path):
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
    source = make("on")
    path, digest = saved(source, "on.pt")
    assert torch.load(path, map_location="cpu", weights_only=True)["model_config"]["projection"]["painter"]["action_response"] == "on"
    target = build("on", seed=4)
    load(path, digest, target)
    assert all(torch.equal(p, dict(source.named_parameters())[n]) for n, p in target.named_parameters())
    for other in (build(), build("noprop")):                      # 关、对照臂的模型读不进来
        with pytest.raises(ValueError, match="mismatch"):
            load(path, digest, other)
    off_path, off_digest = saved(make(None), "off.pt")
    assert "action_response" not in torch.load(off_path, map_location="cpu", weights_only=True)["model_config"]["projection"]["painter"]
    with pytest.raises(ValueError, match="mismatch"):
        load(off_path, off_digest, build("on"))


def _prefixes(controls, block, n):
    from po_jepa.actions import clip_action_segments
    return [clip_action_segments(controls, start=torch.zeros(1, dtype=torch.float64),
                                 end=torch.tensor([block*(i+1)], dtype=torch.float64)) for i in range(n)]


@pytest.mark.parametrize("response", ["on", "noprop"])
def test_segment_restart_check_carries_the_response(response):
    """tools/segment_restart_check.py：frozen 链（状态和响应态一起接着积分）等于直接预测；raw、carry 链（每段新查询，S 从 0 开始）
    彼此相同（重启无损）。"""
    restart = load_module(TOOLS/"segment_restart_check.py", "segment_restart_check_b1")
    model = make(response)
    block, n = 2., 3
    z, controls = make_z(1, seed=4), make_controls([block*n], seed=4)
    with torch.no_grad():
        raw = restart.raw_chain(model, z, controls, block, n, GRID)
        carry = restart.carry_chain(model, z, controls, block, n, GRID, context="state")
        carryz = restart.carry_chain(model, z, controls, block, n, GRID, context="decoded")
        frozen = restart.frozen_chain(model, z, controls, block, n, GRID)
        direct = [model(z, piece, torch.tensor([block*(i+1)], dtype=torch.float64), GRID)
                  for i, piece in enumerate(_prefixes(controls, block, n))]
        ratio = restart.restart_state_ratio(model, z, controls, block, GRID)
    for chain in (carryz, carry):
        assert max(((r-c).norm()/(r-z).norm()).item() for r, c in zip(raw, chain)) < 1e-4
    assert max(((f-d).norm()/(d-z).norm()).item() for f, d in zip(frozen, direct)) < 1e-5
    assert ratio < 1e-5


def test_state_ablation_reports_the_response_variant():
    tool = load_module(TOOLS/"state_ablation.py", "state_ablation_b1")
    model = make("on")
    model.eval()
    z, tau = make_z(1), durations(4.)
    controls = make_controls(tau.tolist())
    window = SimpleNamespace(inputs=SimpleNamespace(raw_z=z, duration=tau, grid=GRID, controls=controls))
    with torch.no_grad():
        got, direct = tool.variant_predictions(model, window, controls)
        trace = model.trace_forward(z, controls, tau, GRID)
        start = model.synthesize(trace.query.initial_coefficients, trace.query)
        zero = torch.zeros_like(trace.response)
        no_response = model.read_out(z, start, trace.synthesized, trace.query, tau, response=zero)
        static = model.read_out(z, start, start, trace.query, tau, response=zero)
    assert set(got) == {*tool.VARIANTS, tool.RESPONSE_VARIANT} and torch.equal(got["full"], direct)
    assert torch.equal(got[tool.RESPONSE_VARIANT], no_response) and torch.equal(got["no_dynamics"], static)
    assert (got["full"]-got[tool.RESPONSE_VARIANT]).abs().max() > 0
    rows = [dict(trajectory_id=t, values={"identity": 2., **{f"error:{v}": 1.+.1*i for i, v in enumerate(got)}}) for t in (0, 1)]
    summary = tool.summarize(rows)
    assert f"value:{tool.RESPONSE_VARIANT}" in summary and tool.RESPONSE_VARIANT in tool.table(dict(by_duration={}, overall=summary))
    plain = [dict(r, values={k: v for k, v in r["values"].items() if tool.RESPONSE_VARIANT not in k}) for r in rows]
    assert tool.variant_names(plain) == tool.VARIANTS and "no_response" not in tool.table(dict(by_duration={}, overall=tool.summarize(plain)))


# ---------- 4. 协议、标定、参数对齐、条件 ----------

def test_default_protocol_is_untouched(v20000, monkeypatch):
    main_structure(monkeypatch)
    protocol = checks.load_protocol()
    assert "painter" not in protocol["model"] and "action_response" not in checks.v7_variant()
    assert checks.action_response_suffix(checks.v7_variant()) == "" and not checks.v7_calibration_path().name.endswith("~ar.yaml")
    model, _ = comparison.build_condition("po_jepa_full", CPU)
    assert model.action_response == "off"


@pytest.mark.parametrize("scale", ["base", "1m", "3m", "10m", "30m"])
def test_feedforward_is_cut_back_and_the_same_transformer_is_chosen(v20000, monkeypatch, scale):
    main_structure(monkeypatch, None if scale == "base" else scale)
    off = comparison.choose_architecture()
    off_protocol = checks.load_protocol()
    painter = checks._painter_spec(off_protocol["model"].get("painter")) or dict(PAINTER_SPEC)
    d = off_protocol["model"]["projection"]["dynamic_dim"]
    for response in ("on", "noprop"):
        monkeypatch.setenv(checks.ACTION_RESPONSE_ENV, response)
        protocol = checks.load_protocol()
        assert protocol["model"]["painter"]["action_response"] == response
        cut = painter["feedforward"]-protocol["model"]["painter"]["feedforward"]
        per_unit = painter["layers"]*(2*painter["width"]+1)
        assert cut == round(d*painter["width"]/per_unit) == painter["feedforward"]-action_response_feedforward(painter, d)
        on = comparison.choose_architecture()
        assert on["selected"] == off["selected"] and on["matched"] and on["transformer_parameters"] == off["transformer_parameters"]
        extra = d*painter["width"]-cut*per_unit
        assert on["po_parameters"]-off["po_parameters"] == extra and abs(extra) <= .001*off["po_parameters"]
        # 去掉扣回就会换 TF（1m 换到前馈 488，base 换到 240）：所以必须扣
        if scale in ("base", "1m"):
            assert abs(off["po_parameters"]+d*painter["width"]-off["transformer_parameters"]) > per_unit
        monkeypatch.delenv(checks.ACTION_RESPONSE_ENV)


def test_switch_sets_variant_calibration_model_and_conditions(v20000, monkeypatch):
    main_structure(monkeypatch, "1m")
    ladder = checks.v7_variant_suffix()                                # v20000 把 v7_calibration_path 换成了临时文件，看后缀
    assert ladder.endswith("~be~paint~s1m")
    for response, suffix in (("on", "~ar"), ("noprop", "~arnp")):
        monkeypatch.setenv(checks.ACTION_RESPONSE_ENV, response)
        variant = checks.v7_variant()
        assert variant["action_response"] == response and checks.action_response_suffix(variant) == suffix
        assert checks.v7_variant_suffix() == ladder+suffix              # 标定文件名 …-u20000{后缀}.yaml，各变体各一份
        for condition in checks.ACTION_RESPONSE_CONDITIONS:
            model, _ = comparison.build_condition(condition, CPU)
            assert model.action_response == response and model.painter.response.weight.shape == (120, 64)
            training._parameters(model)
        for condition in ("matched_transformer", "painter_only", "identity"):
            with pytest.raises(ValueError, match="动作响应通道"):
                comparison.build_condition(condition, CPU)
        with pytest.raises(ValueError, match="动作响应通道"):              # 档位下 time_only 先被规模检查拦下，这里直接核
            checks.require_action_response_allowed("po_jepa_time_only", "build")
        checks.require_variant_allowed(None, "calibrate")              # 改前向：标定放行（要按新结构重新标定）
        registration, _, _ = comparison.preregister()
        assert registration["variant"]["action_response"] == response
    for bad in ("1", "On", "true"):
        monkeypatch.setenv(checks.ACTION_RESPONSE_ENV, bad)
        with pytest.raises(ValueError, match=checks.ACTION_RESPONSE_ENV):
            checks.v7_variant()
    monkeypatch.setenv(checks.ACTION_RESPONSE_ENV, "on")
    monkeypatch.delenv(checks.BOUNDED_EXPANSION_ENV)
    monkeypatch.delenv(checks.SCALE_ENV)
    with pytest.raises(ValueError, match="painter"):
        checks.v7_variant()


def test_labels_agree_between_runtime_summaries_and_job_table():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_b1")
    small = load_module(TOOLS/"summarize_small_validation.py", "summarize_sv_b1")
    base = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                bounded_expansion="be", painter="on", scale="1m")
    for response, tag in (("on", "ar"), ("noprop", "arnp")):
        variant = dict(base, action_response=response)
        assert checks.variant_suffix(variant) == f"~dyadic~K16c~invb~be~paint~s1m~{tag}"
        assert summary._variant_suffix(dict(variant=variant)) == f"~dyadic~K16c~invb~be~paint~s1m~{tag}"
        assert small.variant_label(variant) == f"dyadic-invb-K16c-be-paint-s1m-{tag}"
        assert jobs.scale_action_response_root("1m", response).rsplit("/", 1)[1] == small.variant_label(variant)
        with_st = dict(variant, segment_truth="1")
        assert summary._variant_suffix(dict(variant=with_st)) == f"~dyadic~K16c~invb~be~paint~s1m~{tag}~st1"


def test_job_env_restores_the_switch(tmp_path, monkeypatch):
    import json
    import os
    module = load_module(TOOLS/"plan_v7.py", "plan_v7_b1")
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_ACTION_RESPONSE="on"))
    job = dict(seed=1703, updates=20000, dataset="double_well-2000", condition="po_jepa_full")
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(job))
    module._job_env(tmp_path/"a")
    assert os.environ["PO_JEPA_ACTION_RESPONSE"] == "off"
    (tmp_path/"b").mkdir(); (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=dict(action_response="noprop"))))
    module._job_env(tmp_path/"b")
    assert os.environ["PO_JEPA_ACTION_RESPONSE"] == "noprop"


# ---------- 5. 入口、任务表 ----------

def test_run_py_passes_and_checks_the_flag(monkeypatch, tmp_path):
    import subprocess
    run = load_module(ROOT/"run.py", "run_b1")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "20000",
              "--device", "cpu", "--temporal-partition", "dyadic", "--complement", "shared", "--readout-inverse", "b",
              "--bounded-expansion", "be", "--scale", "1m"]
    out = iter(tmp_path/f"o{i}" for i in range(100))
    assert run.main(["calibrate", *common, "--action-response", "on", "--output", str(next(out))]) == 0
    assert seen[-1]["PO_JEPA_ACTION_RESPONSE"] == "on"
    for condition in ("po_jepa_full", "po_jepa_no_consistency"):
        assert run.main(["run", *common, "--condition", condition, "--action-response", "noprop", "--output", str(next(out))]) == 0
    assert run.main(["run", *common, "--condition", "matched_transformer", "--output", str(next(out))]) == 0
    assert "PO_JEPA_ACTION_RESPONSE" not in seen[-1]
    for argv in (["run", *common, "--condition", "matched_transformer", "--action-response", "on"],
                 ["run", *common, "--condition", "painter_only", "--action-response", "on"],
                 ["run", *common, "--condition", "identity", "--action-response", "on"],
                 ["calibrate-addon", *common, "--action-response", "on"]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(next(out))])
    # 残留的环境变量：没写 --action-response 的旧任务行不收；写了不同的值报错
    monkeypatch.setenv("PO_JEPA_ACTION_RESPONSE", "on")
    for argv in (["run", *common, "--condition", "po_jepa_full"], ["run", *common, "--condition", "po_jepa_full", "--action-response", "off"]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(next(out))])
    assert run.main(["run", *common, "--condition", "po_jepa_full", "--action-response", "on", "--output", str(next(out))]) == 0


def runs_of(lines):
    return [shlex.split(l) for l in lines if l.startswith("python run.py ")]


def test_job_file_adds_only_the_switch_to_the_ladder_lines(tmp_path):
    for tier in jobs.SCALE_TIERS:
        lines = jobs.job_lines("scale-action-response", scales=(tier,))
        ladder = {(a[2], arg(a, "--system")): a for a in runs_of(jobs.job_lines("scale-ladder", scales=(tier,)))
                  if a[2] == "calibrate" or arg(a, "--condition") == "po_jepa_full"}
        python = runs_of(lines)
        assert [(a[2], arg(a, "--action-response"), arg(a, "--system")) for a in python] == [
            (cmd, r, s) for r in ("on", "noprop") for cmd in ("calibrate", "run") for s in ("van_der_pol", "double_well")]
        pinned = {name: value for name, value in jobs.METHOD_DEFAULT_FLAGS}
        for a in python:              # 和同场景阶梯行只差 --action-response、写成默认值的方法开关（Codex METHOD1b P2 的做法）和输出目录
            base = ladder[(a[2], arg(a, "--system"))]
            strip = lambda argv: [x for i, x in enumerate(argv) if i == 0 or argv[i-1] != "--output"]
            assert {name: arg(a, name) for name in pinned} == pinned
            drop = {"--action-response", *pinned}
            stripped = [x for i, x in enumerate(strip(a)) if x not in drop and strip(a)[i-1] not in drop]
            assert stripped == strip(base)
            root = jobs.scale_action_response_root(tier, arg(a, "--action-response"))
            assert arg(a, "--output").startswith(root+"/") and arg(a, "--scale") == tier
        sections = [l.split()[2] for l in lines if l.startswith("# =====")]
        assert sections == [f"S{tier}-AC", f"S{tier}-A", f"S{tier}-ACnp", f"S{tier}-Anp", f"S{tier}-AE"]
    one = jobs.job_lines("scale-action-response", scales=("3m",), scenes=("double_well",), responses=("on",))
    assert len(runs_of(one)) == 2 and all(arg(a, "--action-response") == "on" for a in runs_of(one))
    for kwargs in (dict(scales=("1g",)), dict(scales=()), dict(scales=("3m",), scenes=("advection_diffusion",)),
                   dict(scales=("3m",), responses=("off",)), dict(scales=("3m",), conditions=("po_jepa_full",)),
                   dict(scales=("3m",), betas=("1",))):
        with pytest.raises(ValueError):
            jobs.job_lines("scale-action-response", **kwargs)
    with pytest.raises(ValueError, match="--responses"):
        jobs.job_lines("scale-ladder", scales=("1m",), responses=("on",))
    path = tmp_path/"jobs.txt"
    path.write_text("\n".join(jobs.job_lines("scale-action-response", scales=("1m",)))+"\n", encoding="utf-8")
    run_jobs = load_module(TOOLS/"run_jobs.py", "run_jobs_b1")
    assert [s["name"] for s in run_jobs.parse_sections(path)] == ["S1m-AC", "S1m-A", "S1m-ACnp", "S1m-Anp", "S1m-AE"]


def test_job_lines_are_accepted_by_run_py(tmp_path, monkeypatch):
    entry = load_module(ROOT/"run.py", "b1_run_py")
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: Namespace(returncode=0))
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    for argv in runs_of(jobs.job_lines("scale-action-response", scales=jobs.SCALE_TIERS)):
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, argv

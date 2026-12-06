"""PAINT（2026-12-04，Jerry 决策卡定“直接加入、不做开关”）：限放大结构（BE）读出里固定带的跨 token 画图部分。

  Ẑ = Z + W_out(Y_τ − Y_0) + Π[ρ_p(τ)·D − ρ_e(τ)·Z]，Π = I − UUᵀ，ρ(τ) = 1 − exp(−softplus(a)·τ)，
  D = Painter(Z, Y_τ, Y_τ − Y_0, 坐标, τ)（不看动作），BE 下不建自由读出 G。

数值核对用独立写法：U 用 Cholesky（AᵀA = LLᵀ，U = A L⁻ᵀ）而不是 QR；门直接按 1 − exp(−log(1 + e^a)·τ) 写；读出整式在测试里
从 trace 的各分量重新拼。方案 `unified-plan/painter/2026-12-04_painter-plan.md`。
"""
import math

import pytest
import torch

from po_jepa.model import (PAINTER_LEGACY_MARK, PAINTER_SPEC, Painter, painter_parameter_names, position_features)
from po_jepa.runtime import comparison, learning, training

from test_be_bounded_expansion import make_be
from test_inv_readout_inverse import (E, GRID, TOOLS, cholesky_u, config, durations, load_module, make_batch, make_model,
                                      make_z, perturb)
from test_s28b_dyadic_zero_init import make_controls


def paint(model, seed=7, scale=.3):
    """把画图部分挪离初值（初始时 head、offset 为 0，画图项恒为 0，很多错误看不出来），擦除门也调大。"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.painter.parameters():
            p.add_(torch.randn(p.shape, generator=g)*scale)
        model.painter.erase_rate.fill_(.4)
    return model


def make(mode="position", *, painted=True):
    model = perturb(make_be(mode))
    return paint(model) if painted else model


def gates(model, tau):
    """独立写的 ρ(τ) = 1 − exp(−log(1 + e^a)·τ)。"""
    out = []
    for a in (model.painter.paint_rate, model.painter.erase_rate):
        rate = math.log1p(math.exp(float(a)))
        out.append(torch.tensor([1-math.exp(-rate*t) for t in tau.tolist()], dtype=torch.float32))
    return out


# ---------- 1. 结构、参数、规格 ----------

def test_structure_parameters_and_spec():
    model = make_be()
    assert isinstance(model.painter, Painter) and model.p_out.free is None
    names = [n for n, _ in model.painter.named_parameters()]
    assert names == painter_parameter_names(PAINTER_SPEC["layers"])
    assert len(model.painter.body.layers) == PAINTER_SPEC["layers"] and model.painter.read.shape == (E, PAINTER_SPEC["width"])
    for layer in model.painter.body.layers:
        assert layer.self_attn.num_heads == PAINTER_SPEC["heads"] and layer.linear1.out_features == PAINTER_SPEC["feedforward"]
        assert not layer.norm_first and layer.dropout.p == 0.
    # 初始时 head 和 offset 为 0：画图项 D 恒为 0
    assert not model.painter.head.weight.any() and not model.painter.head.bias.any() and not model.painter.offset.any()
    z = make_z(2)
    d = model.painter(z, torch.randn(2, 64, 64), torch.randn(2, 64, 64), GRID, durations(1., 8.))
    assert d.shape == z.shape and not d.any()
    # 门的初值：ρ_p(1) = 1/2，ρ_e(1) = 0.01
    rp, re = model.painter.gates(durations(1.))
    assert rp.item() == pytest.approx(.5, rel=1e-6) and re.item() == pytest.approx(.01, rel=1e-5)
    # 不带 BE 的模型没有画图部分（旧变体和它们的检查点不受影响）
    assert make_model("b").painter is None and make_model("b").p_out.free is not None
    training._parameters(model)


def test_painter_parameter_count_at_production_width():
    """生产 E = 1408 时画图部分 90,594 个参数，BE（K16c + 互逆 b、去掉 G）合计 228,165，预登记的 TF 候选里仍选 228,064。"""
    painter = Painter(1408, 64, PAINTER_SPEC)
    w, f, n = PAINTER_SPEC["width"], PAINTER_SPEC["feedforward"], 2+4*len(PAINTER_SPEC["frequencies"])
    layer = 3*w*w+3*w+w*w+w+w*f+f+f*w+w+4*w
    expected = 1408*w+1408+2+(128*w+w)+n*w+w+PAINTER_SPEC["layers"]*layer+w*w+w
    assert sum(p.numel() for p in painter.parameters()) == expected == 90_594
    assert 227_683-90_112+90_594 == 228_165
    candidates = (226_000, 228_064, 230_128)       # 前馈 208、224、240（comparison.choose_architecture）
    assert min(candidates, key=lambda c: abs(c-228_165)) == 228_064 and abs(228_064-228_165)*100 <= 228_165


def test_token_inputs_are_z_read_state_motion_position_and_duration():
    """画图部分自注意力层的输入逐 token 等于 Z R + Linear([Y_τ, Y_τ − Y_0]) + Linear(坐标特征) + Linear(τ)（独立拼一遍对照）。"""
    model = make()
    painter = model.painter
    z, tau = make_z(2), durations(1., 4.)
    end, start = torch.randn(2, 64, 64), torch.randn(2, 64, 64)
    seen = []
    handle = painter.body.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    try:
        with torch.no_grad():
            painter(z, end, start, GRID, tau)
    finally:
        handle.remove()
    with torch.no_grad():
        w = painter.latent.weight
        motion = end-start
        coords = GRID.coords.float()
        feats = [coords]+[g(2*math.pi*f*coords) for f in PAINTER_SPEC["frequencies"] for g in (torch.sin, torch.cos)]
        expected = (z@painter.read+end@w[:, :64].T+motion@w[:, 64:].T+painter.latent.bias
                    + (torch.cat(feats, 1)@painter.position.weight.T)[None]+tau.float()[:, None, None]*painter.duration.weight[:, 0])
    assert len(seen) == 1 and torch.allclose(seen[0], expected, atol=1e-5, rtol=1e-5)


def test_position_features_are_grid_free():
    coords = GRID.coords
    f = position_features(coords, (1, 2))
    x, y = coords[:, :1], coords[:, 1:]
    expected = torch.cat([coords, torch.sin(2*math.pi*x), torch.sin(2*math.pi*y), torch.cos(2*math.pi*x), torch.cos(2*math.pi*y),
                          torch.sin(4*math.pi*x), torch.sin(4*math.pi*y), torch.cos(4*math.pi*x), torch.cos(4*math.pi*y)], dim=1)
    assert torch.allclose(f, expected, atol=1e-12)


# ---------- 2. 读出整式 ----------

@pytest.mark.parametrize("mode", ["position", "content"])
def test_readout_matches_the_independent_formula(mode):
    model = make(mode)
    z, tau = make_z(4), durations(.5, 1., 2., 8.)
    with torch.no_grad():
        trace = model.trace_forward(z, make_controls(tau.tolist()), tau, GRID)
        y_0 = model.synthesize(trace.query.initial_coefficients, trace.query).double()
        y_t = trace.synthesized.double()
        u = cholesky_u(model.p_in.basis.detach().double())
        scale = model.p_in.log_scale.detach().double().exp()
        w_out = u/scale[None, :]                                            # G = 0：W_out = U S⁻¹
        d = model.painter(z, trace.synthesized, model.synthesize(trace.query.initial_coefficients, trace.query), GRID, tau).double()
        rp, re = (g.double() for g in gates(model, tau))
        stroke = rp[:, None, None]*d-re[:, None, None]*z.double()
        expected = z.double()+(y_t-y_0)@w_out.T+stroke-(stroke@u)@u.T
    relative = ((trace.raw_prediction.double()-expected).flatten(1).norm(dim=1)/(expected-z.double()).flatten(1).norm(dim=1))
    assert relative.max() < 1e-5
    # 画图项真的非零、而且不全在擦除里
    assert (d.flatten(1).norm(dim=1) > 0).all() and (rp > .2).all()


@pytest.mark.parametrize("mode", ["position", "content"])
def test_restart_stays_lossless_with_the_painter(mode):
    """W_in Π = 0：P_in(Ẑ) = X_0 + (Y_τ − Y_0) = Y_τ，画图部分写的东西重启时读不回状态。"""
    from test_inv_readout_inverse import restart_errors
    model = make(mode)
    with torch.no_grad():
        exact, to_end, motion = restart_errors(model)
        z, tau = make_z(4), durations(1., 2., 4., 8.)
        trace = model.trace_forward(z, make_controls(tau.tolist()), tau, GRID)
        paint_part = trace.raw_prediction-z-model.project_out(trace.synthesized, trace.query.projection[1]) \
            + model.project_out(model.synthesize(trace.query.initial_coefficients, trace.query), trace.query.projection[1])
    assert (motion > 0).all() and exact.max() < 1e-5 and to_end.max() < 1e-5
    # 画图项本身很大（和运动量同量级以上），所以上面的小误差不是因为它小
    assert (paint_part.flatten(1).norm(dim=1) > motion).all()


def test_zero_duration_is_exactly_the_identity():
    """ρ(0) = 0 且 Y_0 − Y_0 = 0：τ = 0 时 Ẑ 逐位等于 Z（半群的单位元）。"""
    model = make()
    z = make_z(3)
    with torch.no_grad():
        assert torch.equal(model(z, make_controls([3., 3., 3.]), durations(0., 0., 0.), GRID), z)


def test_gate_is_the_semigroup_consistent_exponential():
    """(1 − ρ(h))² = 1 − ρ(2h)：分段擦除和一次擦除在这一项上一致。"""
    model = make()
    h = durations(.25, .5, 1., 2.)
    with torch.no_grad():
        for one, two in zip(model.painter.gates(h), model.painter.gates(2*h)):
            assert torch.allclose((1-one)**2, 1-two, rtol=1e-5, atol=1e-6)


def test_painter_does_not_see_the_actions():
    """动作只进动力学：同一组 (Z, Y_τ, Y_0, τ)，画图部分的输出和控制无关（forward 不收控制）；换控制时 D 的变化只经 Y_τ。
    B1（默认关）多一个可选的 response：它是动力学积出来的响应态 S_τ（对动作线性、经 B 和 𝒜），也不是控制本身。"""
    import inspect
    assert list(inspect.signature(Painter.forward).parameters) == ["self", "raw_z", "end", "start", "grid", "duration", "response"]
    response = inspect.signature(Painter.forward).parameters["response"]
    assert response.kind is inspect.Parameter.KEYWORD_ONLY and response.default is None


# ---------- 3. 训练、检查点、工具 ----------

@pytest.mark.parametrize("partition", ["bisection", "dyadic"])
def test_training_step_trains_every_painter_parameter(partition):
    model = make_be()      # 生产初始化：head、offset 为 0，梯度仍要能流到全部画图参数（head 先动，其余下一步）
    model.train()
    optimizer = training.make_optimizer(model)
    before = {n: p.detach().clone() for n, p in model.painter.named_parameters()}
    for step in range(2):
        result = training.train_step(model, optimizer, make_batch([1., 2., 4., 8.], seed=step),
                                     loss_config=config(partition), completed_steps=3+step)
        assert set(result.loss_values) == learning.LOSS_NAMES and all(math.isfinite(v) for v in result.loss_values.values())
    after = dict(model.painter.named_parameters())
    assert all(not torch.equal(after[n], before[n]) for n in before), [n for n in before if torch.equal(after[n], before[n])]


def test_checkpoint_round_trip_and_legacy_be_message(tmp_path):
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
    source = make()
    path, digest = saved(source, "paint.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["model_config"]["projection"]["painter"]["width"] == PAINTER_SPEC["width"]
    target = make_be(seed=4)
    load(path, digest, target)
    assert all(torch.equal(p, dict(source.named_parameters())[n]) for n, p in target.named_parameters())
    # 旧 BE 检查点（不带画图部分）：明确的报错
    payload["model_config"]["projection"].pop("painter")
    old = tmp_path/"old.pt"
    torch.save(payload, old)
    import hashlib
    with pytest.raises(ValueError, match=PAINTER_LEGACY_MARK):
        load(old, hashlib.sha256(old.read_bytes()).hexdigest(), make_be())
    # 不带 BE 的互逆模型照旧能存能读，快照里没有 painter
    plain = perturb(make_model("b"))
    plain_path, plain_digest = saved(plain, "plain.pt")
    assert "painter" not in torch.load(plain_path, map_location="cpu", weights_only=True)["model_config"]["projection"]
    load(plain_path, plain_digest, make_model("b"))


def test_segment_restart_check_chains_with_the_painter():
    """tools/segment_restart_check.py：raw（从解码预测重启）、carryz、carry 三条链仍相同（重启无损）；frozen 链等于直接预测。"""
    restart = load_module(TOOLS/"segment_restart_check.py", "segment_restart_check_paint")
    model = make()
    block, n = 2., 3
    z, controls = make_z(1, seed=4), make_controls([block*n], seed=4)
    with torch.no_grad():
        raw = restart.raw_chain(model, z, controls, block, n, GRID)
        carryz = restart.carry_chain(model, z, controls, block, n, GRID, context="decoded")
        carry = restart.carry_chain(model, z, controls, block, n, GRID, context="state")
        frozen = restart.frozen_chain(model, z, controls, block, n, GRID)
        direct = [model(z, piece, torch.tensor([block*(i+1)], dtype=torch.float64), GRID)
                  for i, piece in enumerate(_prefixes(controls, block, n))]
        ratio = restart.restart_state_ratio(model, z, controls, block, GRID)
    for chain in (carryz, carry):
        assert max(((r-c).norm()/(r-z).norm()).item() for r, c in zip(raw, chain)) < 1e-4
    assert max(((f-d).norm()/(d-z).norm()).item() for f, d in zip(frozen, direct)) < 1e-5
    assert ratio < 1e-5


def _prefixes(controls, block, n):
    from po_jepa.actions import clip_action_segments
    return [clip_action_segments(controls, start=torch.zeros(1, dtype=torch.float64),
                                 end=torch.tensor([block*(i+1)], dtype=torch.float64)) for i in range(n)]


def test_readout_restart_snapshot_reports_the_identity():
    """验证点的 readout_restart 快照（comparison.readout_restart_snapshot 同一个量）：带画图部分时重启误差仍在舍入量级。"""
    model = make()
    with torch.no_grad():
        z, tau = make_z(4), durations(1., 2., 4., 8.)
        trace = model.trace_forward(z, make_controls(tau.tolist()), tau, GRID)
        start = model.synthesize(trace.query.initial_coefficients, trace.query)
        motion = trace.synthesized-start
        error = model.project_in(trace.raw_prediction)-(trace.query.projected+motion)
    assert (error.flatten(1).norm(dim=1)/motion.flatten(1).norm(dim=1)).max() < 1e-5
    assert comparison.readout_inverse_on(model)


# ---------- PAINT1-fix1：完整模型雅可比诊断与注意力路径签名（Codex P2、P3） ----------

def _attention_flags():
    b = torch.backends
    return (b.mha.get_fastpath_enabled(), b.cuda.flash_sdp_enabled(), b.cuda.mem_efficient_sdp_enabled(),
            b.cuda.math_sdp_enabled(), b.cuda.cudnn_sdp_enabled())


def test_full_model_jacobian_gain_runs_through_the_painter():
    """stability_snapshot 的 jacobian_gain 是对完整 Φ 的两次反向 jvp；画图部分非零时也要量得出（融合注意力没有二阶导，
    诊断里切到 MATH 后端）。只读：参数、.grad、train/eval 状态和注意力全局开关都不变；结果不小于随机方向的 |Jv|/|v|。"""
    model = make().train()
    z, tau = make_z(2, seed=5), durations(1., 4.)
    controls = make_controls(tau.tolist(), seed=5)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    flags = _attention_flags()
    details = {}
    gain = comparison.jacobian_gain(model, z, controls, tau, GRID, details=details)
    assert gain.shape == (2,) and torch.isfinite(gain).all() and (gain > 0).all() and details["products"] >= 2
    assert model.training and _attention_flags() == flags
    assert all(p.grad is None and torch.equal(p, before[n]) for n, p in model.named_parameters())
    from torch.nn.attention import SDPBackend, sdpa_kernel
    v = torch.randn(z.shape, generator=torch.Generator().manual_seed(11))
    with sdpa_kernel(SDPBackend.MATH):
        _, jv = torch.autograd.functional.jvp(lambda x: model(x, controls, tau, GRID), z, v)
    ratio = jv.flatten(1).double().norm(dim=1)/v.flatten(1).double().norm(dim=1)
    assert (gain >= .99*ratio).all()


def test_runtime_signature_records_the_attention_policy():
    from po_jepa.runtime import environment
    signature = environment.runtime_signature(torch.device("cpu"))
    assert signature["attention"] == dict(zip(("mha_fastpath", "sdp_flash", "sdp_mem_efficient", "sdp_math", "sdp_cudnn"),
                                              _attention_flags()))
    old = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(not old)
        changed = environment.runtime_signature(torch.device("cpu"))
    finally:
        torch.backends.mha.set_fastpath_enabled(old)
    assert environment.runtime_differences(signature, changed) == ["attention.mha_fastpath"]

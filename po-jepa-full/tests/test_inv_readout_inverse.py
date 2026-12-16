"""INV（2026-11-30，Jerry 定方案一“读入读出互逆”）和 SEG（分段真值监督开关），以及统一补训任务表 c3-supp。

数值核对用独立写法：U 用 Cholesky（AᵀA = LLᵀ，U = A L⁻ᵀ）而不是 QR；重启恒等式直接对照 X_0 + Y_τ − Y_0；
分段真值项对照 rollout_sup（λ_r = 1）的逐步结果。默认关的时候逐位不变。
"""
import copy
import importlib.util
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from po_jepa import datasets, losses
from po_jepa.dynamics import DynamicsConfig, IntegratorConfig, ModalDynamics
from po_jepa.geometry import build_spatial_transfer, regular_grid
from po_jepa.model import (INVERSE_INITIAL_LOG_SCALE, POJEPA, InverseReadIn, InverseReadOut, ProjectionConfig,
                           inverse_projection_weights)
from po_jepa.rollout_supervision import rollout_supervision_loss, segment_truth_term
from po_jepa.runtime import checks, learning, training
from po_jepa.spectral import GraphConfig, GraphSpectrum

from test_s28b_dyadic_zero_init import SPEC, make_controls

E = 96                       # 互逆要 E ≥ 64（W_in 行满秩）；正式 E = 1408
GRID = regular_grid(8, 8)
ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT/"tools"
CPU = torch.device("cpu")


def make_model(inverse="off", *, complement="shared", modes=8, seed=1703):
    """S28b 写法的小模型（残差读出、token 驱动、encoder 建图），E=96；complement="shared" + K=8 对应主结构 K16c，
    complement="none" + modes=64（8×8 网格全部 64 个模态）对应 K 取满。"""
    torch.manual_seed(seed)
    dynamics = {**checks.load_protocol()["model"]["dynamics"], "forcing_space": "token"}
    if complement != "none":
        dynamics["complement"] = complement
    graph = GraphConfig(16, 1703, .125, 4., modes, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E, fixed_modes=True)
    return POJEPA(ProjectionConfig(E, 64, readout="residual", readout_inverse=inverse), GraphSpectrum(graph),
                  ModalDynamics(DynamicsConfig(**dynamics)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]))


def make_z(b, h=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, 1, E, generator=g)*2+torch.randn(b, h*h, E, generator=g)).float()


def make_batch(durations, *, seed=0):
    from test_training import e06_provenance
    z = make_z(len(durations), seed=seed)
    controls = make_controls(durations, seed=seed)
    total = torch.tensor(durations, dtype=torch.float64)
    tau, sigma = total/2, total/2
    observed = controls.source_origin_seconds.clone()
    return training.TrainingBatch(z, torch.roll(z, 1, -1)*.8+.03, controls, total, tau, sigma,
        build_spatial_transfer(GRID, target_height=4, target_width=4), observed,
        observed+total*SPEC.control_period_seconds, tuple(f"inv:{i}:{d}" for i, d in enumerate(durations)), e06_provenance())


def config(partition="dyadic", **changes):
    values = dict(jepa_exponent=1., layer_norm_epsilon=1e-5, time_epsilon=1e-8, space_epsilon=1e-8, time_weight=.5,
                  space_weight=.25, consistency_metric="input_scale", temporal_partition=partition)
    values.update(changes)
    return losses.LossConfig(**values)


def durations(*values):
    return torch.tensor(values, dtype=torch.float64)


def perturb(model, seed=5):
    """把 (b) 的 S、G 和 A 挪离初值（否则 S 各向同性、G = 0，有些错误看不出来）。"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.p_in.basis.add_(torch.randn(model.p_in.basis.shape, generator=g)*.05)
        if model.p_in.log_scale is not None:
            model.p_in.log_scale.add_(torch.randn(64, generator=g)*.3)
        if model.p_out.free is not None:
            model.p_out.free.copy_(torch.randn(model.p_out.free.shape, generator=g)*.1)
        model.p_in.bias.copy_(torch.randn(64, generator=g)*.1)
        model.p_out.bias.copy_(torch.randn(E, generator=g)*.1)
    return model


def cholesky_u(a):
    """独立写法：列正交化 U = A L⁻ᵀ，AᵀA = LLᵀ（L 对角为正，等于 QR 取 R 对角为正时的 Rᵀ）。"""
    a = a.double()
    lower = torch.linalg.cholesky(a.T@a)
    return torch.linalg.solve_triangular(lower, a.T, upper=False).T


# ---------- 1. 有效矩阵 ----------

@pytest.mark.parametrize("oblique,free", [(False, False), (True, False), (True, True)])
def test_effective_weights_are_a_right_inverse_and_match_the_independent_formula(oblique, free):
    g = torch.Generator().manual_seed(3)
    a = torch.randn(E, 64, generator=g, dtype=torch.float64)
    s = torch.randn(64, generator=g, dtype=torch.float64)*.5 if oblique else None
    gfree = torch.randn(E, 64, generator=g, dtype=torch.float64) if free else None
    w_in, w_out = inverse_projection_weights(a, s, gfree)
    assert w_in.shape == (64, E) and w_out.shape == (E, 64) and w_in.dtype == w_out.dtype == torch.float64
    assert torch.allclose(w_in@w_out, torch.eye(64, dtype=torch.float64), atol=1e-12, rtol=0)
    u = cholesky_u(a)
    scale = torch.exp(s) if oblique else torch.ones(64, dtype=torch.float64)
    expected_out = (u+(torch.eye(E, dtype=torch.float64)-u@u.T)@(gfree if free else torch.zeros_like(a)))/scale
    assert torch.allclose(w_in, scale[:, None]*u.T, atol=1e-12) and torch.allclose(w_out, expected_out, atol=1e-11)
    # float32 参数：float64 里算、再转回，M − I 在 float32 舍入量级
    w_in32, w_out32 = inverse_projection_weights(a.float(), None if s is None else s.float(), None if gfree is None else gfree.float())
    assert w_in32.dtype == w_out32.dtype == torch.float32
    assert (w_in32.double()@w_out32.double()-torch.eye(64, dtype=torch.float64)).abs().max() < 2e-6


def test_u_does_not_depend_on_positive_column_scaling_and_g_parallel_part_is_dropped():
    g = torch.Generator().manual_seed(4)
    a = torch.randn(E, 64, generator=g, dtype=torch.float64)
    d = torch.rand(64, generator=g, dtype=torch.float64)*3+.1
    assert torch.allclose(inverse_projection_weights(a*d, None, None)[1], inverse_projection_weights(a, None, None)[1], atol=1e-12)
    u = inverse_projection_weights(a, None, None)[1]
    gfree = torch.randn(E, 64, generator=g, dtype=torch.float64)
    base = inverse_projection_weights(a, None, gfree)[1]
    assert torch.allclose(inverse_projection_weights(a, None, gfree+u@torch.randn(64, 64, generator=g, dtype=torch.float64))[1], base,
                          atol=1e-12)


def test_gradcheck_through_qr_scale_and_free():
    g = torch.Generator().manual_seed(5)
    a = torch.randn(7, 3, generator=g, dtype=torch.float64, requires_grad=True)
    s = (torch.randn(3, generator=g, dtype=torch.float64)*.3).requires_grad_()
    gfree = torch.randn(7, 3, generator=g, dtype=torch.float64, requires_grad=True)
    probe = torch.randn(7, 3, generator=g, dtype=torch.float64)
    fn = lambda a, s, gfree: [w*p for w, p in zip(inverse_projection_weights(a, s, gfree), (probe.T, probe))]
    assert torch.autograd.gradcheck(fn, (a, s, gfree), eps=1e-6, atol=1e-6)


def test_sign_fix_keeps_u_continuous_when_a_householder_pivot_crosses_zero():
    """Householder QR 的 R 对角符号随枢轴元 A[0,0] 的符号翻：A[0,0] 从 +ε 到 −ε 时裸 Q 的第一列整列变号，
    翻正后的 U 只变 O(ε)。"""
    g = torch.Generator().manual_seed(6)
    a = torch.randn(E, 64, generator=g, dtype=torch.float64)
    plus, minus = a.clone(), a.clone()
    plus[0, 0], minus[0, 0] = 1e-7, -1e-7
    raw_plus, raw_minus = torch.linalg.qr(plus)[0], torch.linalg.qr(minus)[0]
    assert (raw_plus-raw_minus).abs().max() > .1          # 裸 QR 不连续（前提成立，测试才有意义）
    u_plus, u_minus = inverse_projection_weights(plus, None, None)[1], inverse_projection_weights(minus, None, None)[1]
    assert (u_plus-u_minus).abs().max() < 1e-5


def test_rank_deficient_basis_is_rejected():
    a = torch.randn(E, 64, dtype=torch.float64)
    a[:, 5] = 0.
    with pytest.raises(ValueError, match="full column rank"):
        inverse_projection_weights(a, None, None)


# ---------- 2. 模型：默认关、参数、初始化、合同 ----------

def test_default_off_keeps_linear_layers_and_the_config_default():
    model = make_model()
    assert ProjectionConfig(E, 64).readout_inverse == "off" and model.readout_inverse == "off"
    assert type(model.p_in) is torch.nn.Linear and type(model.p_out) is torch.nn.Linear
    assert model.projection_weights() is None
    query = model.prepare_query(make_z(2), GRID)
    assert query.projection is None
    with pytest.raises(ValueError, match="only used with the readout inverse"):
        model.project_in(make_z(1), torch.zeros(64, E))
    assert [n for n, _ in model.named_parameters()][-4:] == ["p_in.weight", "p_in.bias", "p_out.weight", "p_out.bias"]


@pytest.mark.parametrize("inverse", ["a", "b"])
def test_inverse_parameters_init_and_rng(inverse):
    off = make_model()
    rng_off = torch.get_rng_state().clone()
    model = make_model(inverse)
    assert torch.equal(torch.get_rng_state(), rng_off)                 # 两次 Xavier 照常抽，随机数消耗相同
    names = [n for n, _ in model.named_parameters()]
    expected = ["p_in.basis", "p_in.bias", "p_out.bias"] if inverse == "a" else \
        ["p_in.basis", "p_in.log_scale", "p_in.bias", "p_out.free", "p_out.bias"]
    assert names[-len(expected):] == expected and names[:-len(expected)] == [n for n, _ in off.named_parameters()][:-4]
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(model) == count(off)+(64 if inverse == "b" else -E*64)
    for (n, p), (m, q) in zip(model.dynamics.named_parameters(), off.dynamics.named_parameters()):
        assert n == m and torch.equal(p, q)
    assert torch.equal(model.p_in.basis, off.p_in.weight.T) and not model.p_in.bias.any() and not model.p_out.bias.any()
    u = cholesky_u(off.p_in.weight.T)
    if inverse == "b":
        scale = math.sqrt(2*E/(E+64))
        assert INVERSE_INITIAL_LOG_SCALE(E, 64) == pytest.approx(math.log(scale)/1)
        assert torch.allclose(model.p_in.log_scale, torch.full((64,), math.log(scale)), atol=1e-7, rtol=0)
        assert model.p_out.free.shape == (E, 64) and not model.p_out.free.any()
        assert INVERSE_INITIAL_LOG_SCALE(1408, 64) == pytest.approx(math.log(1.3830), abs=1e-4)
    else:
        scale = 1.
        assert model.p_in.log_scale is None and model.p_out.free is None
    assert torch.allclose(model.p_in.weight.double(), scale*u.T, atol=1e-6) and torch.allclose(model.p_out.weight.double(), u/scale, atol=1e-6)
    # 有效 W_in 的尺度和关时的 Xavier P_in 同量级（行范数均方根）
    rms = lambda w: w.double().pow(2).sum(1).mean().sqrt().item()
    if inverse == "b":
        assert rms(model.p_in.weight) == pytest.approx(rms(off.p_in.weight), rel=.1)


def test_config_contract():
    for bad in ("c", "B", True, None):
        with pytest.raises(ValueError, match="readout_inverse"):
            ProjectionConfig(E, 64, readout="residual", readout_inverse=bad)
    with pytest.raises(ValueError, match="residual readout"):
        ProjectionConfig(E, 64, readout="direct", readout_inverse="b")
    with pytest.raises(ValueError, match="encoder_dim >= dynamic_dim"):
        ProjectionConfig(32, 64, readout="residual", readout_inverse="b")
    assert ProjectionConfig(64, 64, readout="residual", readout_inverse="a").readout_inverse == "a"


@pytest.mark.parametrize("inverse", ["a", "b"])
def test_modules_weight_property_deepcopy_and_state_dict(inverse):
    model = perturb(make_model(inverse))
    w_in, w_out = model.projection_weights()
    assert isinstance(model.p_in, InverseReadIn) and isinstance(model.p_out, InverseReadOut)
    assert torch.equal(model.p_in.weight, w_in) and torch.equal(model.p_out.weight, w_out)
    assert "p_out._read_in" not in dict(model.named_modules()) and all(not k.startswith("p_out._read_in") for k in model.state_dict())
    clone = copy.deepcopy(model)
    assert clone.p_out._read_in is clone.p_in and clone.p_in is not model.p_in
    with torch.no_grad():
        clone.p_in.basis.add_(1.)
    assert torch.equal(model.p_out.weight, w_out) and not torch.equal(clone.p_out.weight, w_out)
    fresh = make_model(inverse, seed=99)
    fresh.load_state_dict(model.state_dict())
    z = make_z(2, seed=3)
    controls, duration = make_controls([2., 4.], seed=1), durations(2., 4.)
    assert torch.equal(fresh(z, controls, duration, GRID), model(z, controls, duration, GRID))


# ---------- 3. 前向：一次 W_out、两次读出、读入接口 ----------

@pytest.mark.parametrize("inverse", ["a", "b"])
def test_one_w_out_per_phi_shared_by_both_readouts(inverse, monkeypatch):
    from po_jepa import model as model_module
    model = perturb(make_model(inverse))
    calls, readouts = [], []
    original = model_module.inverse_projection_weights
    monkeypatch.setattr(model_module, "inverse_projection_weights", lambda *a: calls.append(1) or original(*a))
    handle = model.p_out.register_forward_hook(lambda module, args, value: readouts.append(args))
    trace = model.trace_forward(make_z(2), make_controls([1., 4.]), durations(1., 4.), GRID)
    handle.remove()
    assert len(calls) == 2                 # project_in 一次（W_in），prepare_query 一次（W_out，存进 QueryContext）
    assert len(readouts) == 2 == checks.readouts_per_phi(model)
    assert all(args[1] is trace.query.projection[1] for args in readouts)
    assert torch.equal(trace.query.projection[0], model.p_in.weight)


def test_project_in_stays_a_plain_single_argument_method():
    """tools/segment_restart_check.py 的 carry/carryz 临时把 model.project_in 换成单参数函数再调 prepare_query：
    互逆开、关都要照常走通，X 就是替换函数的返回值。"""
    for inverse in ("off", "b"):
        model = perturb(make_model(inverse)) if inverse != "off" else make_model()
        z = make_z(2, seed=4)
        replacement = model.project_in(z).detach()*1.5
        model.project_in = lambda raw_z: replacement
        query = model.prepare_query(z, GRID)
        assert torch.equal(query.projected, replacement)
        assert (query.projection is None) == (inverse == "off")


# ---------- 4. 重启恒等式 ----------

def restart_errors(model, *, seed=0):
    z = make_z(4, seed=seed)
    trace = model.trace_forward(z, make_controls([1., 2., 4., 8.], seed=seed), durations(1., 2., 4., 8.), GRID)
    y_tau = trace.synthesized
    y_0 = model.synthesize(trace.query.initial_coefficients, trace.query)
    motion = (y_tau-y_0).flatten(1).norm(dim=1)
    restarted = model.project_in(trace.raw_prediction)
    exact = (restarted-(trace.query.projected+y_tau-y_0)).flatten(1).norm(dim=1)/motion
    to_end = (restarted-y_tau).flatten(1).norm(dim=1)/motion
    return exact, to_end, motion


@pytest.mark.parametrize("structure", [dict(complement="shared", modes=8), dict(complement="none", modes=64)], ids=["K16c", "Kfull"])
@pytest.mark.parametrize("inverse", ["a", "b"])
def test_restart_is_lossless_with_the_inverse(inverse, structure):
    model = perturb(make_model(inverse, **structure))
    with torch.no_grad():
        exact, to_end, motion = restart_errors(model)
    assert (motion > 0).all()
    assert exact.max() < 1e-5 and to_end.max() < 1e-5


@pytest.mark.parametrize("structure", [dict(complement="shared", modes=8), dict(complement="none", modes=64)], ids=["K16c", "Kfull"])
@pytest.mark.parametrize("inverse", ["off", "a", "b"])
def test_segment_restart_check_raw_equals_carryz_only_with_the_inverse(inverse, structure):
    """和 tools/segment_restart_check.py（PR #30）交叉核对：互逆开着、保留补空间或 K 取满时，从解码预测重启（raw）的
    P_in(Ẑ) 就是上一段的 Y，所以 raw、carryz（只传状态）、carry（状态和上下文都从 Y）三条链在浮点误差内相同；
    不开互逆时 raw 和 carryz 明显不同（那就是重启失真）。"""
    restart = load_module(TOOLS/"segment_restart_check.py", "segment_restart_check_inv")
    model = make_model(inverse, **structure) if inverse == "off" else perturb(make_model(inverse, **structure))
    block, n = 2., 3
    z, controls = make_z(1, seed=4), make_controls([block*n], seed=4)
    with torch.no_grad():
        raw = restart.raw_chain(model, z, controls, block, n, GRID)
        carryz = restart.carry_chain(model, z, controls, block, n, GRID, context="decoded")
        carry = restart.carry_chain(model, z, controls, block, n, GRID, context="state")
    for chain in (carryz, carry):     # 第一段都是一次完整调用（读出的加法顺序和 forward 不同，只差舍入）
        assert ((chain[0]-raw[0]).norm()/(raw[0]-z).norm()).item() < 1e-6
    gap = [((r-c).norm()/(r-z).norm()).item() for r, c in zip(raw[1:], carryz[1:])]
    gap_state = [((r-c).norm()/(r-z).norm()).item() for r, c in zip(raw[1:], carry[1:])]
    if inverse == "off":
        assert min(gap) > 1e-2
    else:
        assert max(gap) < 1e-4 and max(gap_state) < 1e-4


@pytest.mark.parametrize("structure", [dict(complement="shared", modes=8), dict(complement="none", modes=64)], ids=["K16c", "Kfull"])
def test_restart_is_not_lossless_without_the_inverse(structure):
    with torch.no_grad():
        exact, to_end, _ = restart_errors(make_model(**structure))
    assert exact.min() > 1e-2 and to_end.min() > 1e-2


@pytest.mark.parametrize("inverse", ["a", "b"])
def test_restart_is_lossless_for_small_motion(inverse):
    """短时长（1/8～1/2 周期）、运动量只有 ‖X_0‖ 的一成多时，相对误差仍在 float32 舍入量级（不是被大运动量摊薄的）。"""
    model = perturb(make_model(inverse))
    with torch.no_grad():
        trace = model.trace_forward(make_z(4), make_controls([.125, .25, .5, .125]), durations(.125, .25, .5, .125), GRID)
        y_0 = model.synthesize(trace.query.initial_coefficients, trace.query)
        motion = (trace.synthesized-y_0).flatten(1).norm(dim=1)
        error = (model.project_in(trace.raw_prediction)-(trace.query.projected+trace.synthesized-y_0)).flatten(1).norm(dim=1)
    assert (motion/trace.query.projected.flatten(1).norm(dim=1)).min() < .2 and (error/motion).max() < 1e-5


@pytest.mark.parametrize("durations_", [[4., 8.], [1., 2.]])
@pytest.mark.parametrize("inverse", ["off", "a", "b"])
def test_frozen_context_continuation_is_the_direct_prediction(inverse, durations_):
    """冻结上下文对照（统一方案 §4.2）：第二段在同一个查询上下文里接着积分（integrate_internal_continuation），读出和直接预测
    在数学上相同；所以互逆之后两支剩下的差只来自上下文重新锚定。时长取积分步长的整数倍（不对齐时积分网格不同）。
    协议默认初始化（head_weight_std 用协议值，不放大）。
    AUDIT1（Codex 问题 23）：两条执行路径（分两段积分、混合时长时活跃子批不同）只在 float32 舍入内相同，逐位相同依赖平台和
    线程数（Windows 多线程上不成立），所以改成相对 Frobenius 差 < 1e-5（实测 2e-7～1.2e-6）。"""
    from po_jepa.actions import split_action_segments
    model = make_model(inverse) if inverse == "off" else perturb(make_model(inverse))
    assert model.dynamics.config.head_weight_std == checks.load_protocol()["model"]["dynamics"]["head_weight_std"]
    z, controls = make_z(len(durations_)), make_controls(durations_)
    total = torch.tensor(durations_, dtype=torch.float64)
    pair = split_action_segments(controls, tau=total/2, sigma=total/2)
    with torch.no_grad():
        first = model._predict_raw_with_trace(z, pair.first, total/2, GRID)
        y_0 = model.synthesize(first.query.initial_coefficients, first.query)
        continued = model.integrate_internal_continuation(first.query, first.integration.final, pair.second, total/2)
        weight = None if first.query.projection is None else first.query.projection[1]
        frozen = z+(model.project_out(model.synthesize(continued.final, first.query), weight)-model.project_out(y_0, weight))
        direct = model(z, controls, total, GRID)
        assert ((frozen-direct).flatten(1).norm(dim=1)/direct.flatten(1).norm(dim=1)).max() < 1e-5


# ---------- 5. 训练、检查点 ----------

@pytest.mark.parametrize("partition", ["bisection", "dyadic"])
@pytest.mark.parametrize("inverse", ["a", "b"])
def test_training_step_updates_the_inverse_parameters_and_keeps_m_identity(inverse, partition):
    model = perturb(make_model(inverse))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.train()
    optimizer = training.make_optimizer(model)
    result = training.train_step(model, optimizer, make_batch([1., 2., 4., 8.]), loss_config=config(partition), completed_steps=3)
    assert set(result.loss_values) == learning.LOSS_NAMES and all(math.isfinite(v) for v in result.loss_values.values())
    after = dict(model.named_parameters())
    for name in ("p_in.basis", "p_in.bias", "p_in.log_scale", "p_out.free"):
        if name in after:
            assert torch.isfinite(after[name]).all() and not torch.equal(after[name], before[name]), name
    assert torch.equal(after["p_out.bias"], before["p_out.bias"])      # 残差读出里两次相消，和关时的 p_out.bias 一样
    w_in, w_out = model.projection_weights()
    assert (w_in.double()@w_out.double()-torch.eye(64, dtype=torch.float64)).abs().max() < 2e-6


def test_checkpoint_keeps_the_inverse_apart(tmp_path):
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
    path, digest = saved(perturb(make_model("b")), "b.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["model_config"]["projection"]["readout_inverse"] == "b"
    target = make_model("b", seed=4)
    assert load(path, digest, target).completed_steps == 0
    assert torch.equal(target.p_out.free, perturb(make_model("b")).p_out.free)
    for other in (make_model(), make_model("a")):
        with pytest.raises(ValueError):
            load(path, digest, other)
    for source, target in ((make_model(), make_model("b")), (make_model("b"), make_model()), (make_model("a"), make_model("b"))):
        with pytest.raises(RuntimeError):            # --cross-version 读取（addon.v7load）同样 strict=True：旧检查点读不进互逆模型
            target.load_state_dict(source.state_dict(), strict=True)
    plain, plain_digest = saved(make_model(), "off.pt")
    assert "readout_inverse" not in torch.load(plain, map_location="cpu", weights_only=True)["model_config"]["projection"]
    with pytest.raises(ValueError):
        load(plain, plain_digest, make_model("b"))


# ---------- 6. 分段真值监督 ----------

def test_loss_config_default_and_contract():
    assert config().segment_truth_weight == 0.
    for bad in (-1., float("nan"), float("inf")):
        with pytest.raises(ValueError):
            config(segment_truth_weight=bad)
    assert learning.loss_names(config()) == learning.LOSS_NAMES
    assert learning.loss_names(config(segment_truth_weight=1.)) == learning.LOSS_NAMES | {"segment_jepa", "weighted_segment"}
    snapshot = training._loss_config(config(), "full")
    assert "segment_truth_weight" not in snapshot
    assert training._loss_config(config(segment_truth_weight=1.), "full")["segment_truth_weight"] == 1.
    assert training._loss_config(config(segment_truth_weight=1., time_weight=0.), "space_only")["segment_truth_weight"] == 1.
    for label, changes in (("no_consistency", dict(time_weight=0., space_weight=0.)), ("time_only", dict(space_weight=0.)),
                           ("rollout_sup", {})):
        with pytest.raises(ValueError, match="segment truth"):
            training._loss_config(config(segment_truth_weight=1., **changes), label)


def test_segment_truth_term_contract_and_weighting():
    model = make_model()
    batch = make_batch([2., 4.])
    cfg = config(segment_truth_weight=1.)
    temporal, _ = losses.time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, GRID, config=cfg, step=2,
                                          sample_ids=batch.sample_ids)
    loss, weighted = segment_truth_term(temporal, batch.raw_target, config=cfg, consistency_scale=.25)
    independent = losses.jepa_distance(temporal.composed, batch.raw_target, config=cfg).per_sample.double().mean()
    assert loss.mean.dtype == torch.float64 and torch.allclose(loss.mean, independent, rtol=1e-12, atol=0)
    assert torch.allclose(weighted, .25*independent, rtol=1e-12, atol=0) and weighted.requires_grad
    for scale in (-.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError):
            segment_truth_term(temporal, batch.raw_target, config=cfg, consistency_scale=scale)
    with pytest.raises(ValueError, match="positive"):
        segment_truth_term(temporal, batch.raw_target, config=config(), consistency_scale=1.)
    same = dict(total=torch.tensor(1.))
    assert training.add_segment_truth(same, temporal, batch.raw_target, config(), 1.) is same


@pytest.mark.parametrize("partition", ["bisection", "dyadic"])
def test_full_step_adds_the_segment_term_to_the_total(partition):
    base = perturb(make_model("b"))
    batch = make_batch([1., 2., 4., 8.])
    warm = dict(consistency_warmup_updates=8)
    runs = {}
    for beta in (0., 1.):
        model = copy.deepcopy(base)
        model.train()
        runs[beta] = training.train_step(model, training.make_optimizer(model), batch,
                                         loss_config=config(partition, segment_truth_weight=beta, **warm), completed_steps=2)
    off, on = runs[0.].loss_values, runs[1.].loss_values
    assert set(off) == learning.LOSS_NAMES and set(on) == learning.loss_names(config(segment_truth_weight=1.))
    for name in learning.LOSS_NAMES-{"total"}:
        assert on[name] == off[name]
    assert on["weighted_segment"] == pytest.approx(2/8*1.*on["segment_jepa"], rel=1e-12)
    assert on["total"] == pytest.approx(off["total"]+on["weighted_segment"], rel=1e-12)
    assert on["segment_jepa"] > 0


@pytest.fixture
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)      # 多线程 CPU 反传的归约顺序不定，逐位比较要单线程
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("partition", ["bisection", "dyadic"])
def test_space_only_with_segment_truth_is_rollout_sup_with_lambda_r_one(partition, one_thread):
    """统一方案的核对：po_jepa_space_only 加 β = 1，和 po_jepa_rollout_sup 取 λ_r = 1（λ_s 相同）是同一个目标式、同一次更新
    （单线程下逐位相同：时间一致性项权重为 0，只多出乘 0 的梯度）。"""
    from po_jepa.runtime.addon import conditions
    base = perturb(make_model("b"))
    batch = make_batch([1., 2., 4., 8.])
    warm = dict(consistency_warmup_updates=8, grad_clip_norm=1.)
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    a.train(); b.train()
    oa, ob = training.make_optimizer(a), training.make_optimizer(b)
    ra = training.train_step(a, oa, batch, loss_config=config(partition, time_weight=0., segment_truth_weight=1., **warm),
                             completed_steps=3, condition="space_only")
    rb = conditions.rollout_sup_step(b, ob, batch, config(partition, time_weight=1., **warm), 3)
    assert ra.loss_values["total"] == pytest.approx(rb.loss_values["total"], rel=1e-12)
    assert ra.loss_values["segment_jepa"] == rb.loss_values["time"] and ra.loss_values["jepa"] == rb.loss_values["jepa"]
    assert ra.loss_values["weighted_segment"] == rb.loss_values["weighted_time"] > 0
    assert ra.loss_values["weighted_time"] == 0. and ra.grad_norm == rb.grad_norm
    for (n, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(p.grad, q.grad) and torch.equal(p, q), n
    torch.testing.assert_close(oa.state_dict(), ob.state_dict(), rtol=0, atol=0)


def test_observed_update_accepts_the_segment_log_keys():
    from po_jepa.runtime import comparison
    from po_jepa.runtime.addon import conditions
    batch = make_batch([1., 2., 4., 8.])
    for condition, changes, observe in (("po_jepa_full", {}, comparison._observed_update),
                                        ("po_jepa_space_only", dict(time_weight=0.), conditions.observed_update)):
        model = perturb(make_model("b"))
        model.train()
        cfg = config(segment_truth_weight=1., **changes)
        result = observe(condition, model, training.make_optimizer(model), batch, cfg, 3)[0]
        assert set(result.loss_values) == learning.loss_names(cfg)


def test_transformer_consistency_takes_the_same_segment_term():
    from test_addon_conditions import transformer
    from test_training import e06_case, e06_config, v4_loss_fields
    from po_jepa.generic_consistency import partition_predictions  # noqa: F401  (generic 路径存在)
    from po_jepa.runtime import comparison
    from po_jepa.runtime.addon import conditions
    _, batch = e06_case()
    base = transformer()
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        base.p_out.weight.copy_(torch.randn(base.p_out.weight.shape, generator=g)*.05)
    results = {}
    for beta in (0., 1.):
        model = copy.deepcopy(base)
        model.train()
        cfg = e06_config(segment_truth_weight=beta, **v4_loss_fields())
        results[beta] = comparison.condition_step("transformer_consistency", model, comparison.make_optimizer(model), batch, cfg, 5)
    off, on = results[0.].loss_values, results[1.].loss_values
    assert set(on) == learning.LOSS_NAMES | learning.SEGMENT_LOSS_NAMES and set(off) == learning.LOSS_NAMES
    scale = training.consistency_warmup_scale(cfg, 5)
    assert 0 < scale <= 1 and on["weighted_segment"] == pytest.approx(scale*on["segment_jepa"], rel=1e-12)
    assert on["total"] == pytest.approx(off["total"]+on["weighted_segment"], rel=1e-12)
    model = copy.deepcopy(base)
    temporal, _ = losses.time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                          config=cfg, step=5, sample_ids=batch.sample_ids, generic=True)
    assert on["segment_jepa"] == pytest.approx(rollout_supervision_loss(temporal, batch.raw_target, config=cfg).mean.item(), rel=1e-9)
    assert conditions  # 同一模块的 transformer_consistency_step 走过


# ---------- 7. 协议、标定文件名、变体记录 ----------

ENVS = (checks.PARTITION_ENV, checks.READOUT_INIT_ENV, checks.MODES_ENV, checks.COMPLEMENT_ENV, checks.SPECTRAL_CAP_ENV,
        checks.DAMPING_FLOOR_ENV, checks.READOUT_INVERSE_ENV, checks.SEGMENT_TRUTH_ENV, checks.TIME_SCALE_ENV, checks.SPACE_SCALE_ENV,
        checks.BOUNDED_EXPANSION_ENV, checks.SCALE_ENV, checks.COARSE_STATE_ENV, checks.PAINTER_CONSISTENCY_ENV,
        checks.ACTION_BUDGET_ENV, checks.DYNAMICS_WIDTH_ENV, checks.CUTOFF_TAPER_ENV,   # METHOD：四个方法开关
        checks.ACTION_RESPONSE_ENV,                                                         # B1
        checks.LR_DIVISOR_ENV,                                                              # LRDIV
        checks.CONSISTENCY_WEIGHTS_FROM_ENV, checks.CONSISTENCY_NORMALIZATION_ENV,          # CNORM
        checks.COMPLEMENT_EIGENVALUE_ENV,                                                   # CNORM 开关三
        checks.STRUCTURE_ENV,                                                               # LF
        checks.ACTION_TRANSPORT_ENV,                                                        # TRN
        checks.MULTIRES_ENV,                                                                # MRES
        checks.SPACE_STRUCTURE_ENV,                                                         # SSTR
        checks.SCENE_CONTEXT_ENV, checks.TIME_INPUT_ENV, "PO_JEPA_MIXTURE",                 # CTX
        checks.EXPANSION_BUDGET_RULE_ENV)


@pytest.fixture
def v7(monkeypatch):
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.UPDATES_ENV, "10000")
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    old = datasets._set_for_tests(datasets.DatasetSpec("double_well", 2000))
    yield
    datasets._set_for_tests(old)


def main_structure(monkeypatch, inverse="b", segment=None):
    monkeypatch.setenv(checks.PARTITION_ENV, "dyadic")
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "shared")
    if inverse is not None:
        monkeypatch.setenv(checks.READOUT_INVERSE_ENV, inverse)
    if segment is not None:
        monkeypatch.setenv(checks.SEGMENT_TRUTH_ENV, segment)


def test_default_protocol_has_neither_switch(v7):
    protocol = checks.load_protocol()
    assert "readout_inverse" not in protocol["model"]["projection"] and protocol["loss"]["segment_truth_weight"] == 0.
    assert checks.v7_variant() == checks.V7_VARIANT_DEFAULT and checks.v7_calibration_path().name == "double_well-2000-u10000.yaml"
    assert checks.readout_inverse_suffix(checks.v7_variant()) == "" and checks.segment_truth_suffix(checks.v7_variant()) == ""


@pytest.mark.parametrize("inverse,count", [("b", 227_681), ("a", 137_505)])
def test_inverse_sets_protocol_calibration_model_and_job_record(v7, monkeypatch, inverse, count):
    from po_jepa.runtime import comparison, v7jobs, workflow
    default_model, _ = comparison.build_condition("po_jepa_full", CPU)
    main_structure(monkeypatch, inverse)
    assert checks.load_protocol()["model"]["projection"]["readout_inverse"] == inverse
    assert checks.v7_calibration_path().name == f"double_well-2000-u10000~dyadic~K16c~inv{inverse}.yaml"
    with pytest.raises(ValueError, match="还没标定"):
        workflow.require_calibrated_weights()
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse=inverse)
    assert checks.v7_variant() == variant
    assert v7jobs.with_variant(dict(condition="po_jepa_full")) == dict(condition="po_jepa_full", variant=variant)
    for condition in ("po_jepa_full", "po_jepa_no_consistency", "po_jepa_space_only"):
        model, _ = comparison.build_condition(condition, CPU)
        assert model.readout_inverse == inverse and comparison.readout_inverse_on(model)
        assert sum(p.numel() for p in model.parameters()) == count
        assert torch.equal(model.p_in.basis, default_model.p_in.weight.T)
        assert all(torch.equal(p, q) for p, q in zip(model.dynamics.parameters(), default_model.dynamics.parameters()))
        training._parameters(model)
    assert sum(p.numel() for p in default_model.parameters()) == 227_617 and not comparison.readout_inverse_on(default_model)
    if inverse == "b":
        registration, _, _ = comparison.preregister()
        assert registration["variant"] == variant


def test_inverse_and_segment_env_contract(v7, monkeypatch):
    for env, bad in ((checks.READOUT_INVERSE_ENV, "c"), (checks.READOUT_INVERSE_ENV, "B"), (checks.SEGMENT_TRUTH_ENV, "3"),
                     (checks.SEGMENT_TRUTH_ENV, "1.0")):   # SEGSUP：0.5、2 现在合法
        monkeypatch.setenv(env, bad)
        with pytest.raises(ValueError, match=env):
            checks.v7_variant()
        monkeypatch.delenv(env)
    monkeypatch.setenv(checks.READOUT_INVERSE_ENV, "b")
    monkeypatch.setenv(checks.READOUT_INIT_ENV, "zero")
    with pytest.raises(ValueError, match="xavier"):
        checks.v7_variant()
    monkeypatch.delenv(checks.READOUT_INIT_ENV)
    monkeypatch.delenv(checks.PROTOCOL_ENV)
    with pytest.raises(ValueError, match="v7"):
        checks.load_protocol()


def test_segment_truth_keeps_the_calibration_and_only_builds_three_conditions(v7, monkeypatch):
    from po_jepa.runtime import comparison
    main_structure(monkeypatch, "b", "1")
    assert checks.v7_calibration_path().name == "double_well-2000-u10000~dyadic~K16c~invb.yaml"
    assert checks.v7_variant()["segment_truth"] == "1" and checks.segment_truth_suffix(checks.v7_variant()) == "~st1"
    assert checks.load_protocol()["loss"]["segment_truth_weight"] == 1.
    for condition in ("po_jepa_full", "po_jepa_space_only"):
        model, loss = comparison.build_condition(condition, CPU)
        assert loss.segment_truth_weight == 1. and model.readout_inverse == "b"
    for condition in ("po_jepa_no_consistency", "po_jepa_time_only", "po_jepa_rollout_sup", "matched_transformer", "koopman",
                      "fixed_fourier"):
        with pytest.raises(ValueError, match="分段真值"):
            comparison.build_condition(condition, CPU)
    for what in ("calibrate", "补跑标定", "equal-step"):
        with pytest.raises(ValueError, match="分段真值"):
            checks.require_variant_allowed(None, what)
    checks.require_variant_allowed("transformer_consistency")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_suffix_and_labels_agree_between_runtime_summaries_and_job_table():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_inv")
    sys.path.insert(0, str(TOOLS))
    small = load_module(TOOLS/"summarize_small_validation.py", "summarize_sv_inv")
    base = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared")
    for extra, suffix, label in ((dict(readout_inverse="b"), "~invb", "dyadic-invb-K16c"),
                                 (dict(readout_inverse="a"), "~inva", "dyadic-inva-K16c"),
                                 (dict(readout_inverse="b", segment_truth="1"), "~invb", "dyadic-invb-K16c-st1"),
                                 (dict(segment_truth="1"), "", "dyadic-xavier-K16c-st1")):
        variant = dict(base, **extra)
        st = "~st1" if "segment_truth" in extra else ""
        assert checks.variant_suffix(variant) == "~dyadic~K16c"+suffix
        assert summary._variant_suffix(dict(variant=variant)) == "~dyadic~K16c"+suffix+st
        assert small.variant_label(variant) == label
    scaled = dict(base, readout_inverse="b", segment_truth="1", time_weight_scale="0.5")
    assert summary._variant_suffix(dict(variant=scaled)) == "~dyadic~K16c~invb~st1~lt0.5"
    assert checks.READOUT_INVERSES == ("off", "a", "b") and checks.SEGMENT_TRUTHS == ("0", "0.5", "1", "2")


def test_job_env_restores_both_switches(tmp_path, monkeypatch):
    module = load_module(TOOLS/"plan_v7.py", "plan_v7_inv")
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_READOUT_INVERSE="a", PO_JEPA_SEGMENT_TRUTH="1"))
    job = dict(seed=1703, updates=10000, dataset="double_well-2000", condition="po_jepa_full")
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(job))
    module._job_env(tmp_path/"a")
    assert (os.environ["PO_JEPA_READOUT_INVERSE"], os.environ["PO_JEPA_SEGMENT_TRUTH"]) == ("off", "0")
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                   segment_truth="1")
    (tmp_path/"b").mkdir(); (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=variant)))
    module._job_env(tmp_path/"b")
    assert (os.environ["PO_JEPA_READOUT_INVERSE"], os.environ["PO_JEPA_SEGMENT_TRUTH"]) == ("b", "1")


def test_run_py_passes_and_checks_the_flags(monkeypatch, tmp_path):
    import subprocess
    run = load_module(ROOT/"run.py", "run_inv")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "10000",
              "--device", "cpu"]
    assert run.main(["calibrate", *common, "--output", str(tmp_path/"o1")]) == 0
    assert "PO_JEPA_READOUT_INVERSE" not in seen[-1] and "PO_JEPA_SEGMENT_TRUTH" not in seen[-1]
    assert run.main(["calibrate", *common, "--output", str(tmp_path/"o2"), "--readout-inverse", "b"]) == 0
    assert seen[-1]["PO_JEPA_READOUT_INVERSE"] == "b"
    assert run.main(["run", *common, "--output", str(tmp_path/"o3"), "--condition", "po_jepa_space_only", "--segment-truth", "1",
                     "--seed", "1703"]) == 0
    assert seen[-1]["PO_JEPA_SEGMENT_TRUTH"] == "1"
    n = len(seen)
    for argv in (["calibrate", *common, "--segment-truth", "1"], ["sweep", *common, "--segment-truth", "1"],
                 ["run", *common, "--condition", "po_jepa_no_consistency", "--segment-truth", "1", "--seed", "1703"],
                 ["run", *common, "--condition", "po_jepa_rollout_sup", "--segment-truth", "1", "--seed", "1703"],
                 ["calibrate", *common, "--readout-inverse", "c"]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(tmp_path/"bad")])
    monkeypatch.setenv("PO_JEPA_SEGMENT_TRUTH", "1")       # 继承的环境变量同样拦
    with pytest.raises(SystemExit):
        run.main(["calibrate", *common, "--output", str(tmp_path/"bad")])
    monkeypatch.setenv("PO_JEPA_READOUT_INVERSE", "a")
    with pytest.raises(SystemExit):
        run.main(["run", *common, "--condition", "po_jepa_full", "--readout-inverse", "b", "--seed", "1703", "--output", str(tmp_path/"bad")])
    assert len(seen) == n


# ---------- 8. 验证点的只读观测 ----------

def fake_windows(monkeypatch, comparison, seen=None):
    def windows(root, rows, *, split, device):
        assert split == "validation"
        if seen is not None:
            seen.extend(rows)
        z = make_z(len(rows), seed=9)
        return [SimpleNamespace(inputs=SimpleNamespace(raw_z=z[i:i+1], controls=make_controls([q.duration_cycles], seed=i),
                                                       duration=durations(q.duration_cycles), grid=GRID))
                for i, q in enumerate(rows)]
    monkeypatch.setattr(comparison.data, "load_windows", windows)


def test_readout_restart_snapshot_is_read_only_and_matches_independent_values(v7, monkeypatch, tmp_path):
    from po_jepa.runtime import comparison
    model = perturb(make_model("b"))
    model.train()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    seen = []
    fake_windows(monkeypatch, comparison, seen)
    identity, modes, rng = checks._parameter_identity(model), [m.training for m in model.modules()], torch.get_rng_state().clone()
    record = comparison.readout_restart_snapshot(model, tmp_path, CPU)
    assert checks._parameter_identity(model) == identity and [m.training for m in model.modules()] == modes
    assert torch.equal(rng, torch.get_rng_state())
    assert "error" not in record and record["schema"] == "readout_restart_snapshot_v1" and record["readout_inverse"] == "b"
    w_in, w_out = (w.detach().double() for w in model.projection_weights())
    assert record["identity_defect_max"] < 2e-6 and record["orthonormality_defect_max"] < 1e-6
    singular = torch.linalg.svdvals(model.p_in.basis.detach().double())
    assert record["basis"] == pytest.approx(dict(sigma_min=singular[-1].item(), sigma_max=singular[0].item(),
        condition=(singular[0]/singular[-1]).item(), frobenius=model.p_in.basis.detach().double().norm().item()), rel=1e-9)
    assert record["sigma_in"] == pytest.approx(torch.linalg.svdvals(w_in)[0].item(), rel=1e-9)
    assert record["sigma_product"] == pytest.approx(record["sigma_in"]*record["sigma_out"])
    scale = model.p_in.log_scale.detach().double().exp()
    assert record["scale"] == pytest.approx(dict(min=scale.min().item(), max=scale.max().item(),
                                                 condition=(scale.max()/scale.min()).item()), rel=1e-12)
    u = cholesky_u(model.p_in.basis.detach())
    free = model.p_out.free.detach().double()
    perpendicular = free-u@(u.T@free)
    assert record["free_perpendicular"]["frobenius"] == pytest.approx(perpendicular.norm().item(), rel=1e-8)
    assert record["free_perpendicular"]["spectral"] == pytest.approx(torch.linalg.svdvals(perpendicular)[0].item(), rel=1e-8)
    assert record["free_parallel_frobenius"] == pytest.approx((u.T@free).norm().item(), rel=1e-6)
    assert [q.duration_cycles for q in seen] == [1., 2., 4., 8.] and {q.start_tick for q in seen} == {0}
    assert len(record["restart_relative_error"]) == 4 and max(record["restart_relative_error"]) < 1e-5
    assert all(m > 0 for m in record["restart_motion"])
    json.dumps(record)
    plain = comparison.readout_restart_snapshot(make_model(), tmp_path, CPU)
    assert "error" not in plain and plain["readout_inverse"] == "off" and not {"scale", "basis", "orthonormality_defect_max"} & set(plain)
    assert plain["identity_defect_max"] > .1 and min(plain["restart_relative_error"]) > 1e-2


def test_float32_identity_degrades_with_heterogeneous_scales_at_production_width():
    """Codex INV1 第 1 条：精确算术里恒等，但转回 float32 的两个有效矩阵，尺度 S 各分量差得越远，合成离 I 越远（按 S_i/S_j 放大）。
    生产宽度 E=1408、d=64，非零 G：log S 在 ±1 内远小于门槛，±7 内超过门槛，±10 时 O(1)。"""
    from po_jepa.model import inverse_projection_weights
    from po_jepa.runtime.comparison import INVERSE_IDENTITY_TOLERANCE
    generator = torch.Generator().manual_seed(1703)
    a, g = torch.randn(1408, 64, generator=generator), torch.randn(1408, 64, generator=generator)*.1
    def defect(width):
        w_in, w_out = inverse_projection_weights(a, torch.linspace(-width, width, 64), g)
        exact = w_in.double()@w_out.double()-torch.eye(64, dtype=torch.float64)
        return torch.linalg.matrix_norm(exact, ord=2).item()
    small, edge, large, broken = defect(1.), defect(4.), defect(7.), defect(10.)
    assert small < 1e-6 and edge < INVERSE_IDENTITY_TOLERANCE < large and broken > .5
    assert small < edge < large < broken


def test_selection_fails_when_the_inverse_leaves_its_float32_domain(v7, monkeypatch, tmp_path):
    """INV-fix1：验证点上 ‖W_in W_out − I‖₂ 超过门槛就让训练失败：快照照写（留证据，identity_valid = false），检查点不存；
    报错文字带 run_jobs 认的确定性失败标记（不自动续训）。门槛内的正常模型照常存检查点。"""
    from po_jepa.runtime import comparison
    sys.path.insert(0, str(TOOLS))
    import run_jobs as runner
    fake_windows(monkeypatch, comparison)
    def validate(model, features, output, device, config):
        output.mkdir(parents=True)
        return dict(metric="future_jepa_distance", mean=1., windows=400)
    saved = []
    monkeypatch.setattr(comparison, "validate_condition", validate)
    monkeypatch.setattr(comparison, "save_checkpoint", lambda *a, **k: saved.append(a[1]) or "0"*64)
    good = perturb(make_model("b"))
    comparison._selection("po_jepa_full", good, None, tmp_path, tmp_path/"good", CPU, config(), 500, None, dict(source="test"), None)
    record = json.loads((tmp_path/"good"/"validations"/"0500"/"readout_restart.json").read_text())
    assert record["identity_valid"] is True and record["identity_tolerance"] == comparison.INVERSE_IDENTITY_TOLERANCE and len(saved) == 1
    assert comparison.require_readout_inverse(good) == pytest.approx(record["identity_defect_spectral"], rel=1e-12)
    bad = perturb(make_model("b"))
    with torch.no_grad():
        bad.p_in.log_scale.copy_(torch.linspace(-12., 12., bad.p_in.log_scale.numel()))
    with pytest.raises(ValueError) as error:
        comparison._selection("po_jepa_full", bad, None, tmp_path, tmp_path/"bad", CPU, config(), 500, None, dict(source="test"), None)
    assert comparison.INVERSE_LOST_MARK in str(error.value) and len(saved) == 1
    record = json.loads((tmp_path/"bad"/"validations"/"0500"/"readout_restart.json").read_text())
    assert record["identity_valid"] is False and record["identity_defect_spectral"] > comparison.INVERSE_IDENTITY_TOLERANCE
    assert any(mark in str(error.value) for mark in runner.DETERMINISTIC_MARKS)
    assert not any(mark in str(error.value) for mark in runner.DIVERGED_MARKS)     # 不算“发散”，状态表里另列
    import po_jepa.model as model_module
    monkeypatch.setattr(model_module, "readout_identity_defect", lambda model: float("nan"))   # 量出来不是有限值也算失效
    with pytest.raises(ValueError, match=comparison.INVERSE_LOST_MARK):
        comparison.require_readout_inverse(good)


def widen_scales(model, width=12.):
    with torch.no_grad():
        model.p_in.log_scale.copy_(torch.linspace(-width, width, model.p_in.log_scale.numel()))
    return model


def test_checkpoint_loaders_refuse_an_inverse_outside_its_float32_domain(tmp_path, monkeypatch):
    """Codex INV1-fix1：读检查点的两条路径也核有效域。同版读（training.load_training_checkpoint：续训、评测）和跨版本读
    （addon.v7load.load_v7_selected，--cross-version）：有效域内照常读入，有限但超域的互逆参数读进来就报错（带确定性失败标记），
    互逆关的模型不核。"""
    from test_training import e06_provenance
    import test_addon_v7load as cross
    from po_jepa.model import INVERSE_LOST_MARK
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
    good, bad = perturb(make_model("b")), widen_scales(perturb(make_model("b")))
    assert load(*saved(good, "good.pt"), make_model("b", seed=4)).completed_steps == 0
    with pytest.raises(ValueError, match=INVERSE_LOST_MARK):
        load(*saved(bad, "bad.pt"), make_model("b", seed=4))
    assert load(*saved(make_model(), "off.pt"), make_model(seed=4)).completed_steps == 0
    # 跨版本：用 test_addon_v7load 的“已完成任务”造法和替身（选点重建、训练批来源），其余核对是真实代码
    stubs = cross.stubs.__wrapped__(monkeypatch)
    for name, trained in (("good", good), ("bad", bad)):
        job = cross.make_job(tmp_path/f"cross-{name}", "po_jepa_full", cross.po_payload(trained, cfg, 4))
        target = make_model("b", seed=4)
        if name == "good":
            cross.load(job, "po_jepa_full", target, cfg)
            assert torch.equal(target.p_in.log_scale, good.p_in.log_scale) and target.training is False
        else:
            with pytest.raises(ValueError, match=INVERSE_LOST_MARK):
                cross.load(job, "po_jepa_full", target, cfg)
    assert len(stubs["selections"]) == 2


def test_readout_restart_snapshot_records_errors(v7, monkeypatch, tmp_path):
    from po_jepa.runtime import comparison
    def broken(root, rows, *, split, device):
        raise ValueError("no cache here")
    monkeypatch.setattr(comparison.data, "load_windows", broken)
    record = comparison.readout_restart_snapshot(make_model("a"), tmp_path, CPU)
    assert record["error"] == "ValueError: no cache here" and "sigma_in" in record and "restart_relative_error" not in record


def test_selection_writes_the_restart_snapshot_only_for_inverse(v7, monkeypatch, tmp_path):
    from po_jepa.runtime import comparison
    fake_windows(monkeypatch, comparison)
    def validate(model, features, output, device, config):
        output.mkdir(parents=True)
        return dict(metric="future_jepa_distance", mean=1., windows=400)
    monkeypatch.setattr(comparison, "validate_condition", validate)
    monkeypatch.setattr(comparison, "save_checkpoint", lambda *a, **k: "0"*64)
    for name, model, files in (("inv", make_model("b"), {"readout_restart.json"}),
                               ("inva", make_model("a"), {"readout_restart.json"}),
                               ("off", make_model(), set())):
        comparison._selection("po_jepa_full", model, None, tmp_path, tmp_path/name, CPU, config(), 500, None, dict(source="test"), None)
        assert {p.name for p in (tmp_path/name/"validations"/"0500").iterdir()} == files, name
    record = json.loads((tmp_path/"inv"/"validations"/"0500"/"readout_restart.json").read_text())
    assert record["readout_inverse"] == "b" and max(record["restart_relative_error"]) < 1e-5


# ---------- 9. 任务表的共用辅助（各段的任务表测试从这里导入）----------
# CLEAN（2026-12-14）：c3-supp 统一补训阶段的任务表已删（Jerry 卡上定），它的测试一起删了。

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402,F401
import run_jobs  # noqa: E402


def write(tmp_path, lines, name="jobs.txt"):
    path = tmp_path/name
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return run_jobs.parse_sections(path)


def arg(a, key):
    return a[a.index(key)+1] if key in a else None


SWITCHES = ("--temporal-partition", "--readout-init", "--modes", "--complement", "--time-weight-scale", "--space-weight-scale",
            "--spectral-cap", "--damping-floor", "--readout-inverse", "--segment-truth", "--bounded-expansion")
# 每个开关一个和任务表里所有取值都不同的值（模拟机器上残留的环境变量；任务行显式写了开关时 run.py 见到两处不同就报错）。
# CLEAN 之后 --modes、--spectral-cap、--damping-floor 只收默认值，这里的 32、2、0.05 是已删的旧取值，照样算残留。
POLLUTION = dict(PO_JEPA_TEMPORAL_PARTITION="bisection", PO_JEPA_MODES="32", PO_JEPA_TIME_WEIGHT_SCALE="0.5",
                 PO_JEPA_SPACE_WEIGHT_SCALE="0.25", PO_JEPA_SPECTRAL_CAP="2", PO_JEPA_DAMPING_FLOOR="0.05", PO_JEPA_READOUT_INVERSE="a",
                 PO_JEPA_BOUNDED_EXPANSION="bec")

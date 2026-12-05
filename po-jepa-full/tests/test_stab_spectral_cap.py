"""STAB（2026-11-30，Jerry 定“最小稳定化”）：F 的谱范数上限和阻尼下限。

数值核对用独立写法（torch.linalg.svdvals / matrix_norm、手写的 F）对照 dynamics.py 的实现；默认关的时候逐位不变。
"""
import copy
import importlib.util
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from po_jepa import datasets
from po_jepa.dynamics import (SILU_LIPSCHITZ, STABILIZED_MAPS, DynamicsConfig, IntegratorConfig, ModalDynamics,
                              StabilizedWeights)
from po_jepa.geometry import regular_grid
from po_jepa.model import POJEPA, ProjectionConfig
from po_jepa.runtime import checks, training
from po_jepa.spectral import GraphConfig, GraphSpectrum

from test_s28b_dyadic_zero_init import E, config, make_batch, make_controls, make_z

GRID = regular_grid(8, 8)
ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT/"tools"


def make_model(*, cap=None, floor=None, complement="shared", head_std=.05, seed=1703, forcing="token"):
    """S28b 的小模型（E=32、K=8、残差读出、token 驱动），默认带补空间（主结构 K16c 的写法）。cap/floor 不给 = 不写这两个键。"""
    torch.manual_seed(seed)
    dynamics = {**checks.load_protocol()["model"]["dynamics"], "forcing_space": forcing, "head_weight_std": head_std}
    if complement != "none":
        dynamics["complement"] = complement
    if cap is not None:
        dynamics["spectral_cap"] = cap
    if floor is not None:
        dynamics["damping_floor"] = floor
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E, fixed_modes=True)
    return POJEPA(ProjectionConfig(E, 64, readout="residual"), GraphSpectrum(graph),
                  ModalDynamics(DynamicsConfig(**dynamics)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]))


def durations(*values):
    return torch.tensor(values, dtype=torch.float64)


def sigma_max(weight) -> float:
    return torch.linalg.svdvals(weight.detach().double())[0].item()


def inflate(model, factors=(3., .2, 2., 1.5, 40.)):
    """把五个映射乘上不同的系数：有的远超上限、有的低于上限（token_k 乘 0.2 后谱范数 < 1）。"""
    d = model.dynamics
    with torch.no_grad():
        d.token_q.weight.mul_(factors[0]); d.token_k.weight.mul_(factors[1]); d.token_v.weight.mul_(factors[2])
        d.token_residual_net[0].weight.mul_(factors[3]); d.token_residual_net[2].weight.mul_(factors[4])
    return model


def manual_capped(model, cap):
    """独立写法：把同一组参数的五个映射直接换成 W·min(1, c/sigma)（svdvals 求 sigma），返回不开上限的模型。"""
    plain = make_model()
    plain.load_state_dict(model.state_dict())
    d = plain.dynamics
    with torch.no_grad():
        for weight in (d.token_q.weight, d.token_k.weight, d.token_v.weight, d.token_residual_net[2].weight):
            weight.mul_(min(1., cap/sigma_max(weight)))
        block = d.token_residual_net[0].weight[:, :128]
        block.mul_(min(1., cap/sigma_max(block)))
    return plain


# ---------- 1. 默认关：逐位不变，不加参数 ----------

def test_default_off_is_bitwise_the_existing_model():
    """不写、写 0.0：参数、随机数消耗、预测逐位相同；model_config 快照里没有这两个键（旧检查点照样能读）。"""
    torch.manual_seed(5)
    a = make_model()
    state = torch.get_rng_state().clone()
    b = make_model(cap=0., floor=0.)
    assert torch.equal(state, torch.get_rng_state())
    assert all(na == nb and torch.equal(pa, pb) for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()))
    z, ctl = make_z(2), make_controls([2., 3.5])
    assert torch.equal(a(z, ctl, durations(2., 3.5), GRID), b(z, ctl, durations(2., 3.5), GRID))
    assert a.dynamics.stabilized_weights() is None
    assert a.prepare_query(z, GRID).dynamics.stabilized is None
    snapshot = training._model_config(a)["dynamics"]
    assert "spectral_cap" not in snapshot and "damping_floor" not in snapshot
    on = training._model_config(make_model(cap=1., floor=.05))["dynamics"]
    assert on["spectral_cap"] == 1. and on["damping_floor"] == .05


PARENT_COMMIT = "5627e02"      # 加稳定化之前的 full-model 头
PARENT_PROBE = r"""
import dataclasses, hashlib, json, pathlib, sys
import torch
sys.path.insert(0, sys.argv[1])            # 这棵树的 src
sys.path.insert(1, sys.argv[2])            # 当前树的 tests（只用里面不依赖新代码的造数函数）
torch.set_num_threads(1)
from po_jepa import datasets
from po_jepa.dynamics import DynamicsConfig, IntegratorConfig, ModalDynamics
from po_jepa.geometry import regular_grid
from po_jepa.model import POJEPA, ProjectionConfig
from po_jepa.runtime import checks, training
from po_jepa.spectral import GraphConfig, GraphSpectrum
from test_s28b_dyadic_zero_init import E, config, make_batch, make_controls, make_z
digest = lambda t: hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
root = pathlib.Path(sys.argv[1]).resolve().parent
def batch():                               # 来源记录里的源码 SHA 要对上被测的那棵树（造数函数按当前树算的）
    made = make_batch([1., 2., 4., 8.])
    sources = {n: hashlib.sha256((root/n).read_bytes()).hexdigest() for n in made.provenance["source_files_sha256"]
               if (root/n).exists()}   # SPEED：父提交没有 update_cache.py
    return dataclasses.replace(made, provenance={**made.provenance, "source_files_sha256": sources})
out = {}
for complement in ("none", "shared"):
    torch.manual_seed(1703)
    dynamics = {**checks.load_protocol()["model"]["dynamics"], "forcing_space": "token", "head_weight_std": .05}
    if complement != "none":
        dynamics["complement"] = complement
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E, fixed_modes=True)
    model = POJEPA(ProjectionConfig(E, 64, readout="residual"), GraphSpectrum(graph), ModalDynamics(DynamicsConfig(**dynamics)),
                   IntegratorConfig(**checks.load_protocol()["model"]["integrator"]))
    record = dict(rng=digest(torch.get_rng_state()), parameters={n: digest(p) for n, p in model.named_parameters()})
    z, controls = make_z(3, seed=4), make_controls([1., 2.5, 8.], seed=4)
    prediction = model(z, controls, torch.tensor([1., 2.5, 8.], dtype=torch.float64), regular_grid(8, 8))
    record["forward"] = digest(prediction)
    prediction.square().sum().backward()
    record["gradients"] = {n: digest(p.grad) for n, p in model.named_parameters()}
    for partition in ("bisection", "dyadic"):       # 一步完整的训练（含时间、空间一致性支路）
        model.zero_grad(set_to_none=True)
        model.train()
        optimizer = training.make_optimizer(model)
        result = training.train_step(model, optimizer, batch(), loss_config=config(partition), completed_steps=3)
        record[partition] = dict(losses=result.loss_values, grad_norm=result.grad_norm,
                                 parameters={n: digest(p) for n, p in model.named_parameters()})
    out[complement] = record
print(json.dumps(out, sort_keys=True))
"""


def test_default_off_matches_the_parent_commit_bitwise(tmp_path):
    """和加稳定化之前的提交逐位比（STAB1 审核 P2）：同一个探针脚本分别在父提交的 src 和当前 src 上跑（各一个子进程、单线程），
    初始化后的随机数状态、参数、整条 Phi 的前向、逐参数梯度、bisection / dyadic 各一步训练后的损失和参数都要相同。
    带和不带补空间各一遍。仓库没有 git 历史（或没有这个提交）时跳过。以后有意改默认数值的段，把 PARENT_COMMIT 换成新的基准。"""
    repo = ROOT.parent
    if shutil.which("git") is None or subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{PARENT_COMMIT}^{{commit}}"],
                                                     capture_output=True).returncode != 0:
        pytest.skip(f"git history with {PARENT_COMMIT} unavailable")
    parent = tmp_path/"parent"
    parent.mkdir()
    archive = subprocess.run(["git", "-C", str(repo), "archive", PARENT_COMMIT, "po-jepa-full/src", "po-jepa-full/configs",
                              "po-jepa-full/reference"],
                             capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(parent)], input=archive, check=True)
    probe = tmp_path/"probe.py"
    probe.write_text(PARENT_PROBE, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PO_JEPA_", "OMP_", "MKL_"))}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    results = []
    for src in (parent/"po-jepa-full"/"src", ROOT/"src"):
        done = subprocess.run([sys.executable, "-B", str(probe), str(src), str(ROOT/"tests")], capture_output=True, text=True, env=env,
                              cwd=tmp_path)
        assert done.returncode == 0, done.stderr[-2000:]
        results.append(json.loads(done.stdout.strip().splitlines()[-1]))
    old, new = results
    assert set(old) == set(new) == {"none", "shared"}
    for complement in old:
        for key in ("rng", "parameters", "forward", "gradients", "bisection", "dyadic"):
            assert old[complement][key] == new[complement][key], (complement, key)
    assert len(old["shared"]["gradients"]) > 20 and old["shared"]["forward"] != old["none"]["forward"]


def test_cap_adds_no_parameters_buffers_or_rng():
    a, b = make_model(), make_model(cap=1., floor=.05)
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    assert [n for n, _ in training._parameters(a)] == [n for n, _ in training._parameters(b)]


def test_cap_that_never_binds_is_bitwise_the_uncapped_model():
    """sigma <= c 时 W_bar = W·1.0：前向和不开上限逐位相同；梯度只差求和次序的舍入（W_bar 在一次 Phi 里被各步共用，
    梯度先在 W_bar 上累加再传给 W），不经过 sigma。"""
    a, b = make_model(), make_model(cap=1e6)
    z, ctl = make_z(2), make_controls([1., 4.])
    out_a, out_b = a(z, ctl, durations(1., 4.), GRID), b(z, ctl, durations(1., 4.), GRID)
    assert torch.equal(out_a, out_b)
    out_a.square().sum().backward(); out_b.square().sum().backward()
    scale = max(p.grad.abs().max().item() for p in a.parameters())
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, rtol=0., atol=1e-5*scale)
    weights = b.dynamics.stabilized_weights()
    assert torch.equal(weights.scale, torch.ones(5, dtype=torch.float64))


# ---------- 2. W_bar 的数值 ----------

@pytest.mark.parametrize("cap", [.5, 1., 2.])
def test_effective_weights_match_the_independent_formula(cap):
    model = inflate(make_model(cap=cap))
    d = model.dynamics
    weights = d.stabilized_weights()
    assert isinstance(weights, StabilizedWeights) and len(STABILIZED_MAPS) == 5
    raw = (d.token_q.weight, d.token_k.weight, d.token_v.weight, d.token_residual_net[0].weight[:, :128], d.token_residual_net[2].weight)
    effective = (weights.query, weights.key, weights.value, weights.residual_in[:, :128], weights.residual_out)
    for index, (w, w_bar) in enumerate(zip(raw, effective)):
        sigma = sigma_max(w)
        assert weights.sigma[index].item() == pytest.approx(sigma, rel=1e-12)
        assert weights.scale[index].item() == pytest.approx(min(1., cap/sigma), rel=1e-12)
        if sigma <= cap:
            assert torch.equal(w_bar, w)                      # 没超上限：逐位不动
        else:
            assert sigma_max(w_bar) == pytest.approx(cap, rel=1e-6)
            assert torch.allclose(w_bar, w*(cap/sigma), rtol=1e-6, atol=0.)
    assert sigma_max(raw[1]) < .5 <= cap                       # token_k 这一个确实低于所有档的上限
    assert sum(sigma_max(w) > cap for w in raw) >= 3           # 其余至少三个确实被缩
    # 残差第一层：动作列和两层的偏置原样
    assert torch.equal(weights.residual_in[:, 128:], d.token_residual_net[0].weight[:, 128:])
    assert weights.residual_in.shape == d.token_residual_net[0].weight.shape


@pytest.mark.parametrize("factors", [(3., .2, 2., 1.5, 40.), (2., 2.5, 1.5, 3., 60.)])   # 第二组五个映射全部超上限
@pytest.mark.parametrize("cap", [.5, 1.])
def test_forward_equals_the_uncapped_model_with_manually_capped_weights(cap, factors):
    """整条 Phi：开上限 = 同一组参数手工换成 W·min(1,c/sigma) 再不开上限。带补空间、混合时长。"""
    model = inflate(make_model(cap=cap), factors)
    plain = manual_capped(model, cap)
    if factors[1] > 1:
        raw_maps = model.dynamics.stabilized_maps()
        assert all(sigma_max(w) > cap for w in raw_maps)
    z, ctl = make_z(3, seed=4), make_controls([1., 2.5, 8.], seed=4)
    with torch.no_grad():
        a, b = model(z, ctl, durations(1., 2.5, 8.), GRID), plain(z, ctl, durations(1., 2.5, 8.), GRID)
        # 不开上限的同一组（放大过的）参数：只比很短的时长（长时长上它会直接溢出，正是要压住的那种放大）
        short = make_controls([.25, .25, .25], seed=4)
        raw = inflate(make_model(), factors)(z, short, durations(.25, .25, .25), GRID)
        capped_short = model(z, short, durations(.25, .25, .25), GRID)
    assert torch.allclose(a, b, rtol=2e-4, atol=2e-4)
    assert (capped_short-raw).abs().max() > 1e-2               # 上限确实改了预测（不是空转）


def test_capped_weights_do_not_depend_on_the_scale_of_an_oversized_matrix():
    """sigma > c 的矩阵整体乘 3，W_bar 不变（差在 float32 舍入内），预测也不变。"""
    a = inflate(make_model(cap=1.))
    b = copy.deepcopy(a)
    with torch.no_grad():
        b.dynamics.token_v.weight.mul_(3.); b.dynamics.token_residual_net[2].weight.mul_(3.)
    wa, wb = a.dynamics.stabilized_weights(), b.dynamics.stabilized_weights()
    assert torch.allclose(wa.value, wb.value, rtol=1e-5, atol=1e-7) and torch.allclose(wa.residual_out, wb.residual_out, rtol=1e-5, atol=1e-7)
    z, ctl = make_z(2), make_controls([2., 4.])
    with torch.no_grad():
        assert torch.allclose(a(z, ctl, durations(2., 4.), GRID), b(z, ctl, durations(2., 4.), GRID), rtol=1e-4, atol=1e-4)


def test_gradient_goes_through_sigma_and_matches_the_exact_formula():
    """d(W·c/sigma) 的梯度：和 float64 里对 W·c/matrix_norm(W,2) 直接自动微分一致；sigma <= c 的矩阵梯度不经过 sigma。"""
    model = inflate(make_model(cap=1.))
    d = model.dynamics
    probe = torch.sin(torch.arange(64*64, dtype=torch.float64)).reshape(64, 64)
    weights = d.stabilized_weights()
    got = torch.autograd.grad((weights.value.double()*probe).sum(), d.token_v.weight)[0].double()
    reference = d.token_v.weight.detach().double().requires_grad_()
    want = torch.autograd.grad((reference/torch.linalg.matrix_norm(reference, 2)*probe).sum(), reference)[0]
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-6)
    naive = probe/sigma_max(d.token_v.weight)                    # 不穿过 sigma 的错误梯度
    assert (got-naive).norm() > 1e-2*naive.norm()
    probe_k = torch.cos(torch.arange(32*128, dtype=torch.float32)).reshape(32, 128)
    weights = d.stabilized_weights()
    grad_k = torch.autograd.grad((weights.key*probe_k).sum(), d.token_k.weight)[0]
    assert torch.equal(grad_k, probe_k)                          # token_k 没超上限：W_bar = W，梯度就是 probe


def test_zero_matrix_gives_no_nan():
    model = make_model(cap=1.)
    with torch.no_grad():
        model.dynamics.token_v.weight.zero_(); model.dynamics.token_residual_net[2].weight.zero_()
    weights = model.dynamics.stabilized_weights()
    assert weights.sigma[2] == 0 and weights.sigma[4] == 0 and weights.scale[2] == 1 and weights.scale[4] == 1
    z, ctl = make_z(2), make_controls([2., 4.])
    out = model(z, ctl, durations(2., 4.), GRID)
    out.square().sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.isfinite(model.dynamics.token_v.weight.grad).all()


def test_per_token_lipschitz_bound_holds():
    """逐 token 的两块上界：|V_bar y| <= c|y|；残差 M 对 (Y,X) 的差商 <= 1.1·c·c（动作固定）。注意力聚合另见下一个测试。"""
    cap = 1.
    model = inflate(make_model(cap=cap))
    d = model.dynamics
    w = d.stabilized_weights()
    g = torch.Generator().manual_seed(0)
    y = torch.randn(200, 64, generator=g)
    assert ((y @ w.value.T).norm(dim=1) <= cap*(1+1e-5)*y.norm(dim=1)).all()
    def residual(state, action):
        hidden = torch.nn.functional.silu(torch.cat((state, action), dim=1) @ w.residual_in.T+d.token_residual_net[0].bias)
        return hidden @ w.residual_out.T+d.token_residual_net[2].bias
    a, b = torch.randn(500, 128, generator=g)*3, torch.randn(500, 128, generator=g)*3
    action = torch.rand(500, 2, generator=g)-.5
    ratio = (residual(a, action)-residual(b, action)).norm(dim=1)/(a-b).norm(dim=1)
    assert ratio.max() <= SILU_LIPSCHITZ*cap*cap and SILU_LIPSCHITZ == 1.1
    # 不开上限时同一组（放大过的）参数远超这个界：这个检查分得出开和没开
    plain = inflate(make_model()).dynamics
    hidden = lambda s: torch.nn.functional.silu(plain.token_residual_net[0](torch.cat((s, action), dim=1)))
    raw_ratio = (plain.token_residual_net[2](hidden(a))-plain.token_residual_net[2](hidden(b))).norm(dim=1)/(a-b).norm(dim=1)
    assert raw_ratio.max() > 2*SILU_LIPSCHITZ


def test_attention_aggregation_is_not_bounded_by_the_cap_in_the_field_norm():
    """STAB1 审核 P1 的反例：行和为 1 的注意力矩阵 P 在整个场的 2-范数下可以放大。所有行都选同样 16 个 token 时
    ||P||_2 = sqrt(N/16)；值支路的增益是 c·||P||_2 而不是 c。attention_operator_norm 量的就是这个 ||P||_2。"""
    from po_jepa.runtime import comparison
    cap = 1.
    model = inflate(make_model(cap=cap))
    d = model.dynamics
    with torch.no_grad():                                        # 内容分数和位置偏置都为零：稳定排序让每一行都选前 16 列
        d.token_q.weight.zero_()
        for parameter in d.token_bias_net.parameters():
            parameter.zero_()
    z = make_z(2, seed=3)
    tokens, r = GRID.coords.shape[0], d.config.top_r
    assert (tokens, r) == (64, 16)
    measured = comparison.attention_operator_norm(model, z, GRID)
    assert measured.dtype == torch.float64 and measured.tolist() == pytest.approx([math.sqrt(tokens/r)]*2, rel=1e-9)
    # 独立写法：稠密 P 的最大奇异值
    query = model.prepare_query(z, GRID)
    attention = d.nonlinear(query.initial_coefficients, torch.zeros(2, 2), query.dynamics).attention
    assert (attention.neighbor_index == torch.arange(r)).all()
    dense = torch.zeros(2, tokens, tokens, dtype=torch.float64)
    for b in range(2):
        for n in range(tokens):
            dense[b, n, attention.neighbor_index[b, n]] = attention.weights[b, n].double()
    assert torch.allclose(dense.sum(dim=2), torch.ones(2, tokens, dtype=torch.float64), atol=1e-6)   # 行和为 1
    assert torch.linalg.svdvals(dense)[:, 0].tolist() == pytest.approx(measured.tolist(), rel=1e-9)
    # 值支路的实际增益：扰动放在被选中的 16 个 token、V_bar 的主右奇异方向上
    w = d.stabilized_weights()
    _, sigma, vh = torch.linalg.svd(w.value.double())
    assert sigma[0].item() == pytest.approx(cap, rel=1e-6)
    delta = torch.zeros(1, tokens, 64)
    delta[0, :r] = vh[0].float()
    aggregate = d.sparse_attention(torch.zeros(1, tokens, tokens), delta @ w.value.T).aggregate
    gain = (aggregate.norm()/delta.norm()).item()
    assert gain == pytest.approx(cap*math.sqrt(tokens/r), rel=1e-5) and gain > 1.9*cap     # 2 倍于“c”
    # 逐 token 取最大的范数下同一个扰动不放大
    assert aggregate.norm(dim=2).max().item() <= cap*delta.norm(dim=2).max().item()*(1+1e-5)
    # 没有动过的初始模型上 ||P||_2 也明显大于 1（不是只在构造的反例里才出现）
    assert comparison.attention_operator_norm(make_model(cap=cap), z, GRID).min().item() > 1.5


# ---------- 3. 上下文合同 ----------

def test_context_carries_stabilized_weights_exactly_when_capped():
    from dataclasses import replace
    capped, plain = make_model(cap=1.), make_model()
    z = make_z(3)
    query = capped.prepare_query(z, GRID)
    context = query.dynamics
    assert isinstance(context.stabilized, StabilizedWeights)
    picked = capped.dynamics.select_context(context, torch.tensor([0, 2]))
    assert picked.stabilized is context.stabilized and picked.token_x.shape[0] == 2
    with pytest.raises(ValueError, match="stabilized weights"):
        capped.dynamics._validate_context(replace(context, stabilized=None))
    plain_context = plain.prepare_query(z, GRID).dynamics
    with pytest.raises(ValueError, match="stabilized weights"):
        plain.dynamics._validate_context(replace(plain_context, stabilized=context.stabilized))


def test_config_contract():
    base = {**checks.load_protocol()["model"]["dynamics"], "forcing_space": "token"}
    for name in ("spectral_cap", "damping_floor"):
        for bad in (-1., float("nan"), float("inf"), True, 1, "1"):
            with pytest.raises(ValueError, match=name):
                DynamicsConfig(**{**base, name: bad})
    with pytest.raises(ValueError, match="token"):
        DynamicsConfig(**{**base, "forcing_space": "modal", "spectral_cap": 1.})
    assert DynamicsConfig(**{**base, "forcing_space": "modal", "damping_floor": .05}).damping_floor == .05
    with pytest.raises(ValueError, match="token mode"):
        make_model(forcing="modal", complement="none").dynamics.stabilized_maps()


# ---------- 4. 阻尼下限 ----------

def test_damping_floor_shifts_gamma_only():
    plain, floored = make_model(), make_model(floor=.05)
    z = make_z(2)
    a, b = plain.prepare_query(z, GRID).dynamics.coefficients, floored.prepare_query(z, GRID).dynamics.coefficients
    assert torch.equal(a.raw_gamma, b.raw_gamma) and torch.equal(a.omega, b.omega)
    assert torch.equal(b.gamma, torch.nn.functional.softplus(a.raw_gamma)+.05)
    assert torch.equal(b.gamma, a.gamma+.05) and b.gamma.min() >= .05
    assert torch.equal(b.a_blocks[..., 0, 0], -b.gamma) and torch.equal(b.a_blocks[..., 1, 1], -b.gamma)
    assert torch.equal(b.a_blocks[..., 0, 1], -b.omega) and torch.equal(b.a_blocks[..., 1, 0], b.omega)
    assert a.gamma.shape[1] == 8+64                              # 补空间的 N 行也在里面（同一个条件网络）
    # 很负的 raw：没有下限时 gamma 可以到 0，有下限时不低于 0.05
    with torch.no_grad():
        for model in (plain, floored):
            model.dynamics.gamma_head.bias.fill_(-200.); model.dynamics.gamma_head.weight.zero_()
    assert plain.prepare_query(z, GRID).dynamics.coefficients.gamma.max() == 0
    assert torch.equal(floored.prepare_query(z, GRID).dynamics.coefficients.gamma, torch.full((2, 72, 32), .05))


# ---------- 5. 训练、检查点 ----------

@pytest.mark.parametrize("partition", ["bisection", "dyadic"])
def test_training_step_updates_all_five_maps(partition):
    model = inflate(make_model(cap=1., floor=.05))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    batch = make_batch([1., 2., 4., 8.])
    model.train()
    optimizer = training.make_optimizer(model)
    result = training.train_step(model, optimizer, batch, loss_config=config(partition), completed_steps=3)
    assert all(math.isfinite(v) for v in result.loss_values.values()) and math.isfinite(result.grad_norm)
    after = dict(model.named_parameters())
    for name in ("dynamics.token_q.weight", "dynamics.token_k.weight", "dynamics.token_v.weight",
                 "dynamics.token_residual_net.0.weight", "dynamics.token_residual_net.2.weight"):
        assert torch.isfinite(after[name]).all() and not torch.equal(after[name], before[name])


def test_stabilized_training_is_deterministic():
    """同一个种子、同一批数据重复三步训练：参数逐位相同（上限里的 eigh 在 CPU 上算，不带随机数、不带状态）。
    固定单线程：CPU 多线程下反向累加的顺序不固定，不开上限时同样会在末位上有差别（STAB1-fix1 实测，cap=0 两线程 24/25 个参数不同），
    那是这台机器 CPU 后端的性质，和稳定化无关。正式训练在 GPU 上，那边的可复现性由任务单里的并行测速（逐步比对）来核。"""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        states = []
        for cap in (1., 1., 0., 0.):
            torch.manual_seed(11)
            model = make_model(cap=cap) if cap else make_model()
            if cap:
                model = inflate(model)
            model.train()
            optimizer = training.make_optimizer(model)
            for step in range(3):
                training.train_step(model, optimizer, make_batch([1., 2., 4., 8.], seed=step), loss_config=config("dyadic"),
                                    completed_steps=step)
            states.append({n: p.detach().clone() for n, p in model.named_parameters()})
    finally:
        torch.set_num_threads(threads)
    assert all(torch.equal(states[0][n], states[1][n]) for n in states[0])
    assert all(torch.equal(states[2][n], states[3][n]) for n in states[2])


def test_checkpoint_keeps_the_stabilization_apart(tmp_path):
    from test_training import e06_provenance
    cfg = config("dyadic")
    def saved(model, name):
        optimizer = training.make_optimizer(model)
        path = tmp_path/name
        digest = training.save_training_checkpoint(path, model=model, optimizer=optimizer, loss_config=cfg, condition="full",
            completed_steps=0, sampling_state=dict(kind="explicit_prepared_batches", next_batch_index=0,
                query_generator_state=torch.Generator().manual_seed(2703).get_state()), provenance=e06_provenance())
        return path, digest
    def load(path, digest, model):
        return training.load_training_checkpoint(path, expected_sha256=digest, model=model, optimizer=training.make_optimizer(model),
            loss_config=cfg, condition="full", expected_provenance=e06_provenance())
    path, digest = saved(make_model(cap=1.), "cap.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["model_config"]["dynamics"]["spectral_cap"] == 1. and "damping_floor" not in payload["model_config"]["dynamics"]
    assert load(path, digest, make_model(cap=1.)).completed_steps == 0
    for other in (make_model(), make_model(cap=2.), make_model(cap=1., floor=.05)):
        with pytest.raises(ValueError):
            load(path, digest, other)
    plain_path, plain_digest = saved(make_model(), "plain.pt")
    assert "spectral_cap" not in torch.load(plain_path, map_location="cpu", weights_only=True)["model_config"]["dynamics"]
    with pytest.raises(ValueError):
        load(plain_path, plain_digest, make_model(cap=1.))


# ---------- 6. 协议、标定文件名、变体记录 ----------

ENVS = (checks.PARTITION_ENV, checks.READOUT_INIT_ENV, checks.MODES_ENV, checks.COMPLEMENT_ENV,
        checks.SPECTRAL_CAP_ENV, checks.DAMPING_FLOOR_ENV)


@pytest.fixture
def v7(monkeypatch):
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.UPDATES_ENV, "10000")
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    old = datasets._set_for_tests(datasets.DatasetSpec("double_well", 2000))
    yield
    datasets._set_for_tests(old)


def main_structure(monkeypatch, cap="1", floor=None):
    monkeypatch.setenv(checks.PARTITION_ENV, "dyadic")
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "shared")
    monkeypatch.setenv(checks.SPECTRAL_CAP_ENV, cap)
    if floor is not None:
        monkeypatch.setenv(checks.DAMPING_FLOOR_ENV, floor)


def test_default_protocol_has_no_stabilization(v7):
    dynamics = checks.load_protocol()["model"]["dynamics"]
    assert "spectral_cap" not in dynamics and "damping_floor" not in dynamics
    assert checks.v7_variant() == checks.V7_VARIANT_DEFAULT and checks.stabilization_suffix(checks.v7_variant()) == ""
    assert checks.v7_calibration_path().name == "double_well-2000-u10000.yaml"
    monkeypatch_none = dict(os.environ, **{checks.SPECTRAL_CAP_ENV: "none", checks.DAMPING_FLOOR_ENV: "0"})
    assert monkeypatch_none[checks.SPECTRAL_CAP_ENV] == "none"   # 默认值的写法（下一条测试用环境变量核）


@pytest.mark.parametrize("cap,floor,suffix", [("1", None, "~sn1"), ("0.5", "0.05", "~sn0.5~gf0.05"), ("2", "0", "~sn2"),
                                               ("none", "0.1", "~gf0.1")])
def test_stabilization_sets_protocol_calibration_and_job_record(v7, monkeypatch, cap, floor, suffix):
    from po_jepa.runtime import comparison, v7jobs, workflow
    default_model, _ = comparison.build_condition("po_jepa_full", torch.device("cpu"))
    main_structure(monkeypatch, cap, floor)
    dynamics = checks.load_protocol()["model"]["dynamics"]
    assert dynamics.get("spectral_cap", 0.) == (0. if cap == "none" else float(cap))
    assert dynamics.get("damping_floor", 0.) == float(floor or "0")
    assert ("spectral_cap" in dynamics) == (cap != "none") and ("damping_floor" in dynamics) == (floor not in (None, "0"))
    assert checks.v7_calibration_path().name == f"double_well-2000-u10000~dyadic~K16c{suffix}.yaml"
    assert checks.load_protocol()["v7_uncalibrated"]
    with pytest.raises(ValueError, match="还没标定"):
        workflow.require_calibrated_weights()
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared",
                   **({"spectral_cap": cap} if cap != "none" else {}), **({"damping_floor": floor} if floor not in (None, "0") else {}))
    assert checks.v7_variant() == variant
    assert v7jobs.with_variant(dict(condition="po_jepa_full")) == dict(condition="po_jepa_full", variant=variant)
    for condition in ("po_jepa_full", "po_jepa_no_consistency"):
        model, _ = comparison.build_condition(condition, torch.device("cpu"))
        assert model.dynamics.config.spectral_cap == (0. if cap == "none" else float(cap))
        assert model.dynamics.config.damping_floor == float(floor or "0") and model.dynamics.config.complement == "shared"
        assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in default_model.parameters()) == 227_617
        assert all(torch.equal(p, q) for p, q in zip(model.parameters(), default_model.parameters()))   # 同一个初始化
        assert comparison.stabilization_on(model)
    registration, _, _ = comparison.preregister()
    assert registration["variant"] == variant
    assert not comparison.stabilization_on(default_model)


def test_stabilization_env_contract(v7, monkeypatch):
    for env, bad in ((checks.SPECTRAL_CAP_ENV, "1.0"), (checks.SPECTRAL_CAP_ENV, "3"), (checks.DAMPING_FLOOR_ENV, "0.5"),
                     (checks.DAMPING_FLOOR_ENV, "none")):
        monkeypatch.setenv(env, bad)
        with pytest.raises(ValueError, match=env):
            checks.v7_variant()
        monkeypatch.delenv(env)
    monkeypatch.setenv(checks.SPECTRAL_CAP_ENV, "1")
    monkeypatch.delenv(checks.PROTOCOL_ENV)
    with pytest.raises(ValueError, match="v7"):
        checks.load_protocol()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_suffix_agrees_between_runtime_summary_and_job_table():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_stab")
    sys.path.insert(0, str(TOOLS))
    small = load_module(TOOLS/"summarize_small_validation.py", "summarize_sv_stab")
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_stab")
    base = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared")
    for extra, suffix in ((dict(spectral_cap="1"), "~sn1"), (dict(spectral_cap="0.5", damping_floor="0.05"), "~sn0.5~gf0.05"),
                          (dict(damping_floor="0.02"), "~gf0.02"), ({}, "")):
        variant = dict(base, **extra)
        assert checks.variant_suffix(variant) == "~dyadic~K16c"+suffix == summary._variant_suffix(dict(variant=variant))
        assert small.variant_label(variant) == "dyadic-xavier-K16c"+suffix.replace("~", "-")
        if "spectral_cap" in extra:
            assert small.variant_label(variant) == "dyadic-xavier-K16c"+jobs.c3s_name(extra["spectral_cap"], extra.get("damping_floor", "0"))
    scaled = dict(base, spectral_cap="1", time_weight_scale="0.5")
    assert summary._variant_suffix(dict(variant=scaled)) == "~dyadic~K16c~sn1~lt0.5"
    assert tuple(c for c in checks.SPECTRAL_CAPS if c != "none") == jobs.C3S_CAPS and checks.DAMPING_FLOORS == jobs.C3S_FLOORS


def test_job_env_restores_the_stabilization(tmp_path, monkeypatch):
    module = load_module(TOOLS/"plan_v7.py", "plan_v7_stab")
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_SPECTRAL_CAP="2", PO_JEPA_DAMPING_FLOOR="0.1"))
    job = dict(seed=1703, updates=10000, dataset="double_well-2000", condition="po_jepa_full")
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(job))
    module._job_env(tmp_path/"a")
    assert (os.environ["PO_JEPA_SPECTRAL_CAP"], os.environ["PO_JEPA_DAMPING_FLOOR"]) == ("none", "0")
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", spectral_cap="1", damping_floor="0.05")
    (tmp_path/"b").mkdir(); (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=variant)))
    module._job_env(tmp_path/"b")
    assert (os.environ["PO_JEPA_SPECTRAL_CAP"], os.environ["PO_JEPA_DAMPING_FLOOR"]) == ("1", "0.05")
    assert (os.environ["PO_JEPA_COMPLEMENT"], os.environ["PO_JEPA_TEMPORAL_PARTITION"]) == ("shared", "dyadic")


def test_run_py_passes_the_flags(monkeypatch, tmp_path):
    import subprocess
    run = load_module(ROOT/"run.py", "run_stab")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["calibrate", "--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000",
              "--updates", "10000", "--device", "cpu"]
    assert run.main([*common, "--output", str(tmp_path/"o1")]) == 0
    assert "PO_JEPA_SPECTRAL_CAP" not in seen[-1] and "PO_JEPA_DAMPING_FLOOR" not in seen[-1]
    assert run.main([*common, "--output", str(tmp_path/"o2"), "--spectral-cap", "1", "--damping-floor", "0.05"]) == 0
    assert (seen[-1]["PO_JEPA_SPECTRAL_CAP"], seen[-1]["PO_JEPA_DAMPING_FLOOR"]) == ("1", "0.05")
    monkeypatch.setenv("PO_JEPA_SPECTRAL_CAP", "2")
    with pytest.raises(SystemExit):
        run.main([*common, "--output", str(tmp_path/"o3"), "--spectral-cap", "1"])
    with pytest.raises(SystemExit):
        run.main([*common, "--output", str(tmp_path/"o4"), "--spectral-cap", "1.5"])


# ---------- 7. 验证点的只读观测 ----------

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


def test_stability_snapshot_is_read_only_and_reports_independent_norms(v7, monkeypatch, tmp_path):
    from po_jepa.runtime import comparison
    model = inflate(make_model(cap=1., floor=.05))
    model.train()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    seen = []
    fake_windows(monkeypatch, comparison, seen)
    identity, modes = checks._parameter_identity(model), [m.training for m in model.modules()]
    rng = torch.get_rng_state().clone()
    record = comparison.stability_snapshot(model, tmp_path, torch.device("cpu"))
    assert checks._parameter_identity(model) == identity and [m.training for m in model.modules()] == modes
    assert torch.equal(rng, torch.get_rng_state())
    assert "error" not in record and record["schema"] == "stability_snapshot_v1"
    assert record["spectral_cap"] == 1. and record["damping_floor"] == .05 and record["maps"] == list(STABILIZED_MAPS)
    d = model.dynamics
    raw = (d.token_q.weight, d.token_k.weight, d.token_v.weight, d.token_residual_net[0].weight[:, :128], d.token_residual_net[2].weight)
    assert record["sigma"] == pytest.approx([sigma_max(w) for w in raw], rel=1e-9)
    assert record["scale"] == pytest.approx([min(1., 1./sigma_max(w)) for w in raw], rel=1e-9)
    assert all(value <= 1+1e-6 for value in record["effective_sigma"]) and record["effective_sigma"][0] == pytest.approx(1., rel=1e-6)
    assert record["bound_per_token_norm"] == pytest.approx(1+1.1) and "frozen_attention_lipschitz_bound" not in record
    norms = record["attention_operator_norm"]
    assert 1-1e-9 <= norms["min"] <= norms["median"] <= norms["max"] <= math.sqrt(64)+1e-9    # 行和为 1：1 <= ||P||_2 <= sqrt(N)
    assert norms["max"] == pytest.approx(comparison.attention_operator_norm(model, make_z(4, seed=9), GRID).max().item(), rel=1e-9)
    assert record["bound_field_norm_at_start"] == pytest.approx(1.*norms["max"]+1.1) and record["bound_field_norm_at_start"] > 2.1
    assert record["unconstrained_sigma"]["p_in"] == pytest.approx(sigma_max(model.p_in.weight), rel=1e-9)
    assert set(record["unconstrained_sigma"]) == {"p_in", "p_out", "token_b_net.0", "token_b_net.2"}
    assert [q.duration_cycles for q in seen] == [1., 2., 4., 8.] and {q.start_tick for q in seen} == {0}
    assert {q.trajectory_id for q in seen} == {datasets.validation_ids()[0]}
    assert record["gamma"]["min"] >= .05 and record["gamma"]["min"] <= record["gamma"]["median"] <= record["gamma"]["max"]
    assert len(record["power_gain"]) == 4 and all(math.isfinite(v) and v > 0 for v in record["power_gain"])
    assert record["power_gain_relative_step"] == 1e-3 and 1 <= record["power_gain_iterations"] <= comparison.STABILITY_FD_ITERATIONS
    assert type(record["power_gain_converged"]) is bool and type(record["jacobian_gain_converged"]) is bool
    assert 1 <= record["jacobian_gain_iterations"] <= comparison.STABILITY_POWER_ITERATIONS
    assert len(record["jacobian_gain"]) == 4 and all(math.isfinite(v) and v > 0 for v in record["jacobian_gain"])
    json.dumps(record)


def test_power_gain_finds_the_top_singular_value_of_a_non_normal_map():
    """STAB1 审核 P3：J 非正规时（特征值全是 1、最大奇异值约 10.1），沿 J 自己迭代只会看到 1 附近；J^T J 的方向能量到最大奇异值。"""
    from po_jepa.runtime import comparison
    matrix = torch.eye(E)
    matrix[0, 1] = 10.
    top = torch.linalg.svdvals(matrix.double())[0].item()
    assert top == pytest.approx(10.099, rel=1e-3) and torch.linalg.eigvals(matrix).abs().max().item() == pytest.approx(1.)
    model = lambda z, controls, duration, grid: z @ matrix.T
    gain = comparison.power_gain(model, make_z(3), None, None, None)
    assert gain.tolist() == pytest.approx([top]*3, rel=5e-3)
    assert (gain <= top*(1+2e-3)).all()                           # 下界：不超过真实的最大奇异值（差分舍入内）


def test_power_gain_on_constant_input_and_unresolved_steps(monkeypatch):
    """常量输入（去均值后范数为 0）也量得出来；扰动小到 float32 分辨不出时报错，而不是报一个 0。"""
    from po_jepa.runtime import comparison
    model = lambda z, controls, duration, grid: 2*z
    constant = torch.ones(2, 64, E)
    assert comparison.power_gain(model, constant, None, None, None).tolist() == pytest.approx([2., 2.], rel=5e-2)
    assert comparison.power_gain(model, torch.zeros(2, 64, E), None, None, None).tolist() == pytest.approx([2., 2.], rel=1e-3)
    monkeypatch.setattr(comparison, "STABILITY_RELATIVE_STEP", 1e-9)
    with pytest.raises(ValueError, match="float32 resolution"):
        comparison.power_gain(model, constant, None, None, None)


def test_power_gain_does_not_touch_parameter_gradients():
    from po_jepa.runtime import comparison
    model = make_model(cap=1.)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 3.)
    identity = checks._parameter_identity(model)
    gain = comparison.power_gain(model, make_z(2), make_controls([1., 2.]), durations(1., 2.), GRID, iterations=3)
    assert checks._parameter_identity(model) == identity and torch.isfinite(gain).all() and (gain > 0).all()
    assert all(torch.equal(parameter.grad, torch.full_like(parameter, 3.)) for parameter in model.parameters())


def test_jacobian_gain_finds_the_top_singular_value_and_is_read_only():
    """自动微分的雅可比放大：非正规的线性映射上收敛到最大奇异值（不是特征值）；在真模型上不动参数和梯度、不动全局随机数。"""
    from po_jepa.runtime import comparison
    matrix = torch.eye(E)
    matrix[0, 1] = 10.
    top = torch.linalg.svdvals(matrix.double())[0].item()
    linear = lambda z, controls, duration, grid: z @ matrix.T
    gain = comparison.jacobian_gain(linear, make_z(3), None, None, None)
    assert gain.shape == (3,) and gain.dtype == torch.float64 and gain.tolist() == pytest.approx([top]*3, rel=1e-4)
    assert (gain <= top*(1+1e-5)).all()                          # 下界
    model = make_model(cap=1.)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 3.)
    identity, rng = checks._parameter_identity(model), torch.get_rng_state().clone()
    with torch.no_grad():                                         # 验证点上是在 no_grad 里调用的
        gain = comparison.jacobian_gain(model, make_z(2), make_controls([1., 2.]), durations(1., 2.), GRID, iterations=3)
    assert checks._parameter_identity(model) == identity and torch.equal(rng, torch.get_rng_state())
    assert torch.isfinite(gain).all() and (gain > 0).all()
    assert all(torch.equal(parameter.grad, torch.full_like(parameter, 3.)) for parameter in model.parameters())


def test_jacobian_gain_sees_what_a_finite_step_misses():
    """两个放大倍数为什么都记：很陡但会饱和的映射（尖的注意力就是这样）上，有限步长的差分远小于梯度看到的放大。
    这里 Phi(z) = tanh(1e5·z)，输入只有一个元素在 0（导数 1e5），其余在 1（导数为 0）。"""
    from po_jepa.runtime import comparison
    z = torch.ones(2, 64, E)
    z[:, 5, 7] = 0.
    steep = lambda point, controls, duration, grid: torch.tanh(1e5*point)
    jacobian = comparison.jacobian_gain(steep, z, None, None, None)
    finite = comparison.power_gain(steep, z, None, None, None)
    assert jacobian.tolist() == pytest.approx([1e5, 1e5], rel=1e-4)
    assert (finite < .02*jacobian).all() and (finite > 0).all()   # 差分步长约 1e-3：差商最多 2/(2e-3) = 1000


def test_power_gain_recovers_a_known_linear_map():
    """Phi(z) = z·M（对最后一维线性、M 对称）时，收敛到 M 的最大奇异值（= 主特征值的模）。"""
    from po_jepa.runtime import comparison
    g = torch.Generator().manual_seed(1)
    q, _ = torch.linalg.qr(torch.randn(E, E, generator=g))
    eigen = torch.linspace(.2, 1., E); eigen[-1] = 2.5
    matrix = (q*eigen) @ q.T
    model = lambda z, controls, duration, grid: z @ matrix
    gain = comparison.power_gain(model, make_z(3), None, None, None, iterations=40)
    assert gain.shape == (3,) and gain.dtype == torch.float64
    assert gain.tolist() == pytest.approx([2.5]*3, rel=2e-3)


def test_snapshot_records_errors_instead_of_failing(v7, monkeypatch, tmp_path):
    from po_jepa.runtime import comparison
    model = make_model(cap=1.)
    def broken(root, rows, *, split, device):
        raise ValueError("no cache here")
    monkeypatch.setattr(comparison.data, "load_windows", broken)
    record = comparison.stability_snapshot(model, tmp_path, torch.device("cpu"))
    assert record["error"] == "ValueError: no cache here" and len(record["sigma"]) == 5 and "power_gain" not in record
    # 只有放大倍数量不出来：其余观测照记，错误单独记
    fake_windows(monkeypatch, comparison)
    def no_gain(*args, **kwargs):
        raise ValueError("nonfinite power-iteration gain")
    monkeypatch.setattr(comparison, "power_gain", no_gain)
    record = comparison.stability_snapshot(model, tmp_path, torch.device("cpu"))
    assert "error" not in record and record["power_gain_error"] == "ValueError: nonfinite power-iteration gain"
    assert "power_gain" not in record and "gamma" in record and "attention_operator_norm" in record
    assert len(record["jacobian_gain"]) == 4 and "jacobian_gain_error" not in record      # 一个量不出来不挡另一个
    def no_jacobian(*args, **kwargs):
        raise RuntimeError("derivative not implemented")
    monkeypatch.setattr(comparison, "jacobian_gain", no_jacobian)
    record = comparison.stability_snapshot(model, tmp_path, torch.device("cpu"))
    assert record["jacobian_gain_error"] == "RuntimeError: derivative not implemented" and "jacobian_gain" not in record


def test_selection_writes_the_snapshot_only_when_stabilized(v7, monkeypatch, tmp_path):
    from po_jepa.runtime import comparison
    fake_windows(monkeypatch, comparison)
    def validate(model, features, output, device, config):
        output.mkdir(parents=True)
        return dict(metric="future_jepa_distance", mean=1., windows=400)
    monkeypatch.setattr(comparison, "validate_condition", validate)
    monkeypatch.setattr(comparison, "save_checkpoint", lambda *a, **k: "0"*64)
    for name, model in (("on", make_model(cap=1.)), ("off", make_model())):
        row, best = comparison._selection("po_jepa_full", model, None, tmp_path, tmp_path/name, torch.device("cpu"), config("dyadic"),
                                          500, None, dict(source="test"), None)
        assert set(row) == {"step", "metric", "mean", "windows", "checkpoint", "checkpoint_sha256", "checkpoint_provenance"} and best is row
        path = tmp_path/name/"validations"/"0500"/"stability.json"
        assert path.exists() == (name == "on")
        assert (tmp_path/name/"validations"/"selection-0500.json").exists()
    record = json.loads((tmp_path/"on"/"validations"/"0500"/"stability.json").read_text())
    assert record["spectral_cap"] == 1. and len(record["power_gain"]) == 4 and len(record["jacobian_gain"]) == 4


# ---------- 8. 任务表（make_small_validation_jobs.py --stage c3-stab）----------

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402
import run_jobs  # noqa: E402

SCENES = ("advection_diffusion", "double_well", "van_der_pol")
STAB_ROOT = "../../results-small-validation/c3/dyadic-xavier-K16c-sn1"
STAB_FLAGS = ("dyadic", "xavier", "16", "shared", "1")
FLAG_NAMES = ("--temporal-partition", "--readout-init", "--modes", "--complement", "--spectral-cap")


def test_c3_stab_sections_and_counts(tmp_path):
    path = tmp_path/"jobs.txt"
    path.write_text("\n".join(jobs.job_lines("c3-stab"))+"\n", encoding="utf-8")
    counts = [len(s["commands"]) for s in run_jobs.parse_sections(path)]
    assert counts == [3, 1, 6, 3, 12, 2, 6, 1]                 # 标定、检查、训练、同步数、R3、R4、G9、汇总
    path.write_text("\n".join(jobs.job_lines("c3-stab", scenes=("double_well", "van_der_pol"), conditions=("po_jepa_full",),
                                             seeds=(1705, 1703)))+"\n", encoding="utf-8")
    assert [len(s["commands"]) for s in run_jobs.parse_sections(path)] == [2, 1, 4, 8, 4, 1]   # 没有 no_cons 就没有同步数，没有线性场景就没有 R4


def test_c3_stab_extra_seed_file_reuses_the_calibration(tmp_path):
    """加种子的第二份任务文件：不排标定和检查，训练、读出、收缩检查、汇总写进同一个结果根，和第一份没有重复的输出。"""
    first = jobs.job_lines("c3-stab")
    extra = jobs.job_lines("c3-stab", conditions=("po_jepa_full",), seeds=(1704, 1705), reuse_calibration=True)
    path = tmp_path/"jobs.txt"
    path.write_text("\n".join(extra)+"\n", encoding="utf-8")
    sections = run_jobs.parse_sections(path)
    assert [s["name"] for s in sections] == ["D", "R3", "R4", "G9", "E"]
    assert [len(s["commands"]) for s in sections] == [6, 12, 2, 6, 1]
    assert not any(l.startswith(("python run.py calibrate", "python run.py check")) for l in extra)
    runs = [shlex.split(l) for l in extra if l.startswith("python run.py run ")]
    assert {(a[a.index("--system")+1], a[a.index("--seed")+1], a[a.index("--condition")+1]) for a in runs} \
        == {(s, seed, "po_jepa_full") for s in SCENES for seed in ("1704", "1705")}
    assert all(tuple(a[a.index(k)+1] for k in FLAG_NAMES) == STAB_FLAGS for a in runs)
    output = lambda l: shlex.split(l)[shlex.split(l).index("--output")+1]
    summary = f"{STAB_ROOT}/summary"                           # 汇总重跑一次，覆盖同一个目录
    mine = {output(l) for l in extra if l.startswith("python ")}
    assert all(o.startswith(STAB_ROOT+"/") for o in mine)
    assert mine & {output(l) for l in first if l.startswith("python ")} == {summary}
    with pytest.raises(ValueError):
        jobs.job_lines("c3-xavier", reuse_calibration=True)
    assert jobs.main(["--stage", "c3-stab", "--seeds", "1704,1705", "--conditions", "po_jepa_full", "--reuse-calibration"]) == 0


def test_c3_stab_training_lines():
    lines = jobs.job_lines("c3-stab", seeds=(1703, 1704))
    runs = [shlex.split(l) for l in lines if l.startswith("python run.py run ")]
    seen = set()
    for a in runs:
        assert tuple(a[a.index(k)+1] for k in FLAG_NAMES) == STAB_FLAGS and "--damping-floor" not in a
        scene, seed, condition = a[a.index("--system")+1], a[a.index("--seed")+1], a[a.index("--condition")+1]
        assert a[a.index("--trajectories")+1] == "2000" and a[a.index("--updates")+1] == "10000"
        assert a[a.index("--output")+1] == f"{STAB_ROOT}/{scene}/seed{seed}/{condition}"
        seen.add((scene, seed, condition))
    assert seen == {(s, seed, c) for s in SCENES for seed in ("1703", "1704") for c in ("po_jepa_full", "po_jepa_no_consistency")}
    assert len(runs) == 12
    # 结果根和以前各批都不重叠
    outputs = {shlex.split(l)[shlex.split(l).index("--output")+1] for l in lines if l.startswith("python ")}
    assert all(o.startswith(STAB_ROOT+"/") for o in outputs)
    old = {shlex.split(l)[shlex.split(l).index("--output")+1] for stage, kw in (("c3-xavier", {}), ("c3", dict(batch=1)))
           for l in jobs.job_lines(stage, **kw) if l.startswith("python ")}
    assert not outputs & old
    floored = [shlex.split(l) for l in jobs.job_lines("c3-stab", spectral_cap="0.5", damping_floor="0.05") if l.startswith("python run.py")]
    assert all(a[a.index("--spectral-cap")+1] == "0.5" and a[a.index("--damping-floor")+1] == "0.05" for a in floored)
    assert all(a[a.index("--output")+1].startswith("../../results-small-validation/c3/dyadic-xavier-K16c-sn0.5-gf0.05/") for a in floored)


def test_c3_stab_run_py_lines_are_accepted_and_set_the_variant(tmp_path, monkeypatch):
    entry = load_module(ROOT/"run.py", "c3s_run_py")
    seen = []
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    keys = ("PO_JEPA_TEMPORAL_PARTITION", "PO_JEPA_READOUT_INIT", "PO_JEPA_MODES", "PO_JEPA_COMPLEMENT", "PO_JEPA_SPECTRAL_CAP")
    for name in (*keys, "PO_JEPA_DAMPING_FLOOR"):
        monkeypatch.delenv(name, raising=False)
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    counted = 0
    for line in jobs.job_lines("c3-stab"):
        if not line.startswith("python run.py"):
            continue
        argv = shlex.split(line)
        Path(argv[argv.index("--features-root")+1]).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, line
        assert tuple(seen[-1][k] for k in keys) == STAB_FLAGS and "PO_JEPA_DAMPING_FLOOR" not in seen[-1]
        counted += 1
    assert counted == 3+1+6+3


def test_c3_stab_tool_lines_read_their_own_jobs():
    tools = [shlex.split(l) for l in jobs.job_lines("c3-stab") if l.startswith("python tools/")]
    assert not any("--cross-version" in a for a in tools)
    assert all(a[a.index("--job")+1].startswith(STAB_ROOT+"/") for a in tools if "--job" in a)
    assert sum("state_readout.py" in a[1] for a in tools) == 12 and sum("shrinkage_check.py" in a[1] for a in tools) == 6
    assert sum("modal_spectrum.py" in a[1] for a in tools) == 2 and sum("summarize_v7.py" in a[1] for a in tools) == 1


def test_c3_stab_options_are_checked(capsys):
    for argv in (["--stage", "c3-stab", "--batch", "1"], ["--stage", "c3-stab", "--readout-init", "zero"],
                 ["--stage", "c3-stab", "--spectral-cap", "none"], ["--stage", "c3-stab", "--scenes", "pendulum"],
                 ["--stage", "c3-stab", "--conditions", "po_jepa_no_consistency"], ["--stage", "c3-stab", "--seeds", "1702"],
                 ["--stage", "c3-stab", "--seeds", "1703,1703"], ["--stage", "c3-stab", "--seeds", "a"],
                 ["--stage", "c3-xavier", "--spectral-cap", "1"], ["--stage", "c3", "--batch", "1", "--seeds", "1703"]):
        with pytest.raises(SystemExit) as error:
            jobs.main(argv)
        assert error.value.code == 2, argv
    capsys.readouterr()
    assert jobs.main(["--stage", "c3-stab", "--seeds", "1703,1704,1705", "--scenes", "double_well,van_der_pol"]) == 0
    out = capsys.readouterr().out
    assert out.count("python run.py run ") == 12 and "advection_diffusion" not in out

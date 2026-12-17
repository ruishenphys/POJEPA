"""METHOD（2026-12-05）：阶梯之后能直接打开的四个方法开关（docs/segments/METHOD.md）。

一 粗尺度状态损失：粗码的池化、拟合、白化；头建在最后、关时模型不变；direct 的状态场是同一次 Φ；损失公式和梯度去向；
   训练一步、检查点。
二 一致性梯度不进画图部分：梯度 = 画图部分只拿预测项的、其余拿全部；数值不变。
三 放宽动作预算、同档加宽动力学：上限和界跟着预算走；加宽后仍配同一个 TF。
四 截断处平滑收拢：收拢公式两端逐位精确；远离截断处逐位不变；截断处恰好重根时换基底预测不变（关时会变）；界和参数不变。
以及：默认值逐位不变、变体和标定文件名、条件和命令行的拒绝、汇总标签、拟合工具。
"""
import copy
import dataclasses
import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch

from po_jepa import losses
from po_jepa.coarse_code import (COARSE_CELLS, COARSE_DIMS, coarse_code, coarse_head_parameters, coarse_state_loss,
                                 fit_coarse_code, pool_cells, read_coarse_code)
from po_jepa.dynamics import IntegratorConfig, ModalDynamics, taper_cutoff_eigenvalues
from po_jepa.model import POJEPA, ProjectionConfig
from po_jepa.runtime import checks, comparison, learning, training
from po_jepa.spectral import GraphConfig, GraphSpectrum

import test_inv_readout_inverse as inv
from test_inv_readout_inverse import ENVS, GRID, ROOT, TOOLS, load_module
from test_be_bounded_expansion import BOUND, be_config, latent_gain, make_be, perturb, step_bound
from test_inv_readout_inverse import durations, make_controls, make_z
from test_scale import E_WIDE, SMALL_PAINTER, WIDE, main_structure, make_wide, perturb_wide, v20000  # noqa: F401  (fixture)

sys.path.insert(0, str(TOOLS))


@pytest.fixture
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def wide_e(monkeypatch):
    monkeypatch.setattr(inv, "E", E_WIDE)


def fitted(batch):
    record = fit_coarse_code([batch.raw_z, batch.raw_target], GRID.height, GRID.width)
    return dict(mean=torch.tensor(record["mean"]).float(), basis=torch.tensor(record["basis"]).float(),
                scale=torch.tensor(record["scale"]).float(), cells=COARSE_CELLS, dims=COARSE_DIMS)


def build(coarse=None, seed=1703):
    """test_scale.make_wide 的同一写法（d = 128、小画图部分），可另带粗尺度损失的头。"""
    torch.manual_seed(seed)
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E_WIDE, fixed_modes=True)
    return POJEPA(ProjectionConfig(E_WIDE, WIDE["dynamic_dim"], readout="residual", readout_inverse="b"), GraphSpectrum(graph),
                  ModalDynamics(be_config("position", **WIDE)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]),
                  painter_spec=SMALL_PAINTER, **({} if coarse is None else dict(coarse_code=coarse)))


def with_head(model, coarse):
    """把一个（扰动过的）不带头的模型的全部参数抄进一个带头的同结构模型。"""
    target = build(coarse)
    missing = target.load_state_dict(model.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"coarse_head.weight", "coarse_head.bias", "coarse_mean", "coarse_basis", "coarse_scale"}
    assert not missing.unexpected_keys
    return target


def loss_dict(model, batch, cfg, step):
    """train_step 里 backward 之前的那一段（同一组调用），给梯度对照用。"""
    extra = dict(keep_direct_latent=True) if cfg.coarse_state_weight > 0 else {}
    temporal, time = losses.time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                             config=cfg, step=step, sample_ids=batch.sample_ids, **extra)
    jepa = losses.jepa_distance(temporal.direct, batch.raw_target, config=cfg)
    spatial = losses.spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer)
    space = losses.spatial_consistency_loss(spatial, config=cfg)
    scale = training.consistency_warmup_scale(cfg, step)
    total = losses.weighted_total_loss(jepa, time, space, config=cfg, consistency_scale=scale)
    out = dict(jepa=jepa.mean, time=time.mean, space=space.mean, weighted_time=total.weighted_time,
               weighted_space=total.weighted_space, total=total.total)
    out = training.add_segment_truth(out, temporal, batch.raw_target, cfg, scale)
    return training.add_coarse_state(out, model, temporal.direct_latent, batch, cfg)


# ---------- 0. 默认值逐位不变 ----------

def test_default_fields_change_nothing(wide_e, one_thread):
    batch = inv.make_batch([1., 2., 4., 8.])
    runs = []
    for cfg in (inv.config(consistency_warmup_updates=8),
                inv.config(consistency_warmup_updates=8, coarse_state_weight=0., painter_consistency="pass")):
        model = perturb_wide(make_wide())
        model.train()
        result = training.train_step(model, training.make_optimizer(model), batch, loss_config=cfg, completed_steps=4)
        runs.append((result.loss_values, {n: p.detach().clone() for n, p in model.named_parameters()}))
    assert runs[0][0] == runs[1][0] and set(runs[0][0]) == learning.LOSS_NAMES
    assert all(torch.equal(runs[0][1][n], runs[1][1][n]) for n in runs[0][1])
    assert training._loss_config(inv.config(coarse_state_weight=0., painter_consistency="pass"), "full") == \
        training._loss_config(inv.config(), "full")                              # 默认值不进检查点快照
    for bad in (dict(coarse_state_weight=-.1), dict(coarse_state_weight=float("nan")), dict(painter_consistency="off"),
                dict(painter_consistency=True)):
        with pytest.raises((ValueError, TypeError)):
            inv.config(**bad)


def test_default_environment_values_are_the_unset_protocol(v20000, monkeypatch):
    main_structure(monkeypatch, scale="1m")
    before = (checks.v7_variant(), checks.load_protocol(), checks.v7_calibration_path())
    for name, value in ((checks.COARSE_STATE_ENV, "0"), (checks.PAINTER_CONSISTENCY_ENV, "pass"),
                        (checks.ACTION_BUDGET_ENV, "0.05"), (checks.DYNAMICS_WIDTH_ENV, "tier"), (checks.CUTOFF_TAPER_ENV, "0")):
        monkeypatch.setenv(name, value)
    assert (checks.v7_variant(), checks.load_protocol(), checks.v7_calibration_path()) == before


# ---------- 1. 粗尺度状态损失 ----------

def test_pool_cells_by_hand():
    g = torch.Generator().manual_seed(0)
    for height, width in ((8, 8), (16, 16), (12, 12)):
        field = torch.randn(2, height*width, 3, generator=g, dtype=torch.float64)
        pooled = pool_cells(field, height, width)
        grid = field.reshape(2, height, width, 3)
        rows, cols = height//4, width//4
        for i in range(4):
            for j in range(4):
                block = grid[:, i*rows:(i+1)*rows, j*cols:(j+1)*cols].mean(dim=(1, 2))
                assert torch.allclose(pooled[:, 4*i+j], block, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        pool_cells(torch.zeros(1, 9, 2), 3, 3)                                  # 网格比 4×4 区块还小
    with pytest.raises(ValueError):
        pool_cells(torch.zeros(1, 10, 2), 3, 3)


def test_fit_is_the_whitened_principal_components(wide_e):
    import numpy as np
    batch = inv.make_batch([1., 2., 4., 8.])
    record = fit_coarse_code([batch.raw_z, batch.raw_target], 8, 8)
    frames = torch.cat([batch.raw_z, batch.raw_target]).double()
    ln = (frames-frames.mean(-1, keepdim=True))/torch.sqrt(frames.var(-1, unbiased=False, keepdim=True)+1e-5)
    cells = ln.reshape(8, 4, 2, 4, 2, E_WIDE).mean(dim=(2, 4)).reshape(-1, E_WIDE).numpy()     # 独立写法：8×8 → 4×4 区块
    values, vectors = np.linalg.eigh(np.cov(cells, rowvar=False))
    values, vectors = values[::-1][:COARSE_DIMS], vectors[:, ::-1][:, :COARSE_DIMS]
    assert record["samples"] == cells.shape[0] == 8*16
    assert np.allclose(record["mean"], cells.mean(0), atol=1e-12)
    assert np.allclose(record["scale"], np.sqrt(values), rtol=1e-8)
    basis = np.array(record["basis"])
    assert np.allclose(np.abs(basis.T@vectors), np.eye(COARSE_DIMS), atol=1e-6)      # 同一组主成分（符号另定）
    assert all(basis[np.abs(basis[:, k]).argmax(), k] > 0 for k in range(COARSE_DIMS))   # 定号：绝对值最大的分量为正
    code = coarse_code(torch.cat([batch.raw_z, batch.raw_target]), 8, 8, *(torch.tensor(record[k]).float()
                                                                          for k in ("mean", "basis", "scale")))
    flat = code.reshape(-1, COARSE_DIMS).double()
    assert torch.allclose(flat.mean(0), torch.zeros(COARSE_DIMS, dtype=torch.float64), atol=1e-4)
    assert torch.allclose(torch.cov(flat.T), torch.eye(COARSE_DIMS, dtype=torch.float64), atol=1e-3)   # 白化
    assert 0 < sum(record["explained_variance_ratio"]) <= 1


def test_head_is_built_last_and_counted(wide_e):
    batch = inv.make_batch([1., 2.])
    plain, headed = build(), build(fitted(batch))
    shared = dict(plain.named_parameters())
    names = [n for n, _ in headed.named_parameters()]
    assert names == list(shared)+["coarse_head.weight", "coarse_head.bias"]          # 建在所有参数之后
    assert all(torch.equal(p, shared[n]) for n, p in headed.named_parameters() if n in shared)   # 前面的初值逐位不变
    assert comparison.parameter_counts(headed)["total"]-comparison.parameter_counts(plain)["total"] == \
        coarse_head_parameters(WIDE["dynamic_dim"]) == 128*8+8
    assert {n for n, _ in headed.named_buffers()} >= {"coarse_mean", "coarse_basis", "coarse_scale"}
    assert not any(n.startswith("coarse") for n, _ in plain.named_buffers()) and plain.coarse_head is None
    training._parameters(headed)
    training._parameters(plain)
    assert "coarse" in training._model_config(headed)["projection"] and "coarse" not in training._model_config(plain)["projection"]
    with pytest.raises(ValueError, match="bounded-expansion"):
        POJEPA(ProjectionConfig(inv.E, 64, readout="residual", readout_inverse="b"),
               GraphSpectrum(GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=inv.E,
                                         fixed_modes=True)),
               ModalDynamics(be_config("position", bounded_expansion="off", action_norm_bound=0.)),
               IntegratorConfig(**checks.load_protocol()["model"]["integrator"]), coarse_code=fitted(batch))


@pytest.mark.parametrize("partition", ["bisection", "dyadic"])
def test_direct_latent_is_the_same_phi(wide_e, one_thread, partition):
    model = perturb_wide(make_wide())
    batch = inv.make_batch([1., 2., 4., 8.])
    cfg = inv.config(partition)
    runs = [losses.time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, GRID, config=cfg, step=3,
                                    sample_ids=batch.sample_ids, **extra) for extra in ({}, dict(keep_direct_latent=True))]
    (off, off_time), (on, on_time) = runs
    assert off.direct_latent is None and on.direct_latent is not None
    assert torch.equal(off.direct, on.direct) and torch.equal(off.composed, on.composed) and torch.equal(off_time.mean, on_time.mean)
    start, end = on.direct_latent
    trace = model.trace_forward(batch.raw_z, batch.controls, batch.duration, GRID)
    assert torch.equal(end, trace.synthesized) and torch.equal(trace.raw_prediction, on.direct)
    assert torch.allclose(start, trace.query.projected, rtol=1e-5, atol=1e-5)   # Y_0 = Ψ C_0 + R_0 = X（舍入内）
    with pytest.raises(ValueError, match="PO-JEPA"):
        losses.time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, GRID, config=cfg, step=3,
                                sample_ids=batch.sample_ids, generic=True, keep_direct_latent=True)


def test_coarse_loss_formula_and_where_its_gradient_goes(wide_e, one_thread):
    batch = inv.make_batch([1., 2., 4., 8.])
    model = with_head(perturb_wide(make_wide()), fitted(batch))
    with torch.no_grad():
        model.coarse_head.weight.normal_(0, .1)
    cfg = inv.config(coarse_state_weight=.1)
    temporal, _ = losses.time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, GRID, config=cfg, step=3,
                                          sample_ids=batch.sample_ids, keep_direct_latent=True)
    start, end = temporal.direct_latent
    loss = coarse_state_loss(model, start, end, batch.raw_z, batch.raw_target, 8, 8)
    # 独立写法：区块平均（8×8 → 2×2 一块）、线性头、LN 后的区块平均减均值投主成分除标准差、L1 均值，终点项加起点项
    def cells(x):
        return x.reshape(x.shape[0], 4, 2, 4, 2, x.shape[-1]).mean(dim=(2, 4)).reshape(x.shape[0], 16, x.shape[-1])
    ln = lambda x: (x-x.mean(-1, keepdim=True))/torch.sqrt(x.var(-1, unbiased=False, keepdim=True)+1e-5)
    head = lambda y: cells(y)@model.coarse_head.weight.T+model.coarse_head.bias
    code = lambda z: (cells(ln(z))-model.coarse_mean)@model.coarse_basis/model.coarse_scale
    expected = (head(end)-code(batch.raw_target)).abs().mean()+(head(start)-code(batch.raw_z)).abs().mean()
    assert torch.allclose(loss, expected, rtol=1e-5, atol=1e-6)
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters()}
    assert all(g is None or not g.abs().any() for n, g in grads.items() if n.startswith("painter.")), "画图部分不产生状态场"
    for name in ("coarse_head.weight", "p_in.basis", "p_in.log_scale", "dynamics.token_v.weight", "dynamics.token_b_net.0.weight"):
        assert grads[name] is not None and grads[name].abs().sum() > 0, name
    assert all(b.grad is None for b in model.buffers())                          # 粗码停梯度


@pytest.mark.parametrize("condition", ["full", "no_consistency"])
def test_train_step_with_the_coarse_loss(wide_e, one_thread, condition):
    """no_consistency（λ_t = λ_s = 0）时 SPEED 跳过时间支路，状态场来自 long_branch_prediction 那一次 Φ。"""
    batch = inv.make_batch([1., 2., 4., 8.])
    base = perturb_wide(make_wide())
    warm = dict(consistency_warmup_updates=8, **({} if condition == "full" else dict(time_weight=0., space_weight=0.)))
    plain, headed = copy.deepcopy(base), with_head(copy.deepcopy(base), fitted(batch))
    runs = {}
    for name, model, cfg in (("off", plain, inv.config(**warm)), ("on", headed, inv.config(coarse_state_weight=.1, **warm))):
        model.train()
        runs[name] = training.train_step(model, training.make_optimizer(model), batch, loss_config=cfg, completed_steps=4,
                                         condition=condition).loss_values
    off, on = runs["off"], runs["on"]
    assert set(on) == learning.loss_names(inv.config(coarse_state_weight=.1)) == learning.LOSS_NAMES | learning.COARSE_LOSS_NAMES
    for key in learning.LOSS_NAMES-{"total"}:
        assert on[key] == off[key]                                               # 同一次前向（JEPA 逐位相同）
    if condition == "no_consistency":
        assert on["time"] is None and on["space"] is None                         # 时间支路确实被跳过
    assert on["weighted_coarse"] == pytest.approx(.1*on["coarse_state"], rel=1e-12)   # 不乘一致性预热
    assert on["total"] == pytest.approx(off["total"]+on["weighted_coarse"], rel=1e-12)
    params = dict(plain.named_parameters())
    assert all(torch.equal(p, params[n]) for n, p in headed.named_parameters() if n.startswith("painter."))   # 画图部分不受影响
    assert any(not torch.equal(p, params[n]) for n, p in headed.named_parameters() if n.startswith("dynamics."))
    with pytest.raises(ValueError, match="coarse head"):                          # 开了权重却没有头
        bare = copy.deepcopy(base).train()
        training.train_step(bare, training.make_optimizer(bare), batch, loss_config=inv.config(coarse_state_weight=.1), completed_steps=0)


def test_checkpoint_keeps_the_code_and_refuses_another(wide_e, tmp_path):
    from test_training import e06_provenance
    batch = inv.make_batch([1., 2.])
    cfg = inv.config(coarse_state_weight=1.)
    code = fitted(batch)
    def saved(model):
        path = tmp_path/"c.pt"
        digest = training.save_training_checkpoint(path, model=model, optimizer=training.make_optimizer(model), loss_config=cfg,
            condition="full", completed_steps=0, sampling_state=dict(kind="explicit_prepared_batches", next_batch_index=0,
                query_generator_state=torch.Generator().manual_seed(2703).get_state()), provenance=e06_provenance())
        return path, digest
    def load(path, digest, model, loss=cfg):
        return training.load_training_checkpoint(path, expected_sha256=digest, model=model, optimizer=training.make_optimizer(model),
            loss_config=loss, condition="full", expected_provenance=e06_provenance())
    source = with_head(perturb_wide(make_wide()), code)
    path, digest = saved(source)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["model_config"]["projection"]["coarse"] == dict(cells=4, dims=8)
    assert payload["loss_config"]["coarse_state_weight"] == 1.
    target = build(code, seed=4)
    assert load(path, digest, target).completed_steps == 0
    assert all(torch.equal(p, dict(source.named_parameters())[n]) for n, p in target.named_parameters())
    other = dict(code, mean=code["mean"]+1e-3)
    with pytest.raises(ValueError, match="buffer"):
        load(path, digest, build(other))                                         # 换了粗码：读不进来
    with pytest.raises((ValueError, RuntimeError)):
        load(path, digest, build(), loss=inv.config())                           # 不带头的模型：读不进来
    with pytest.raises((ValueError, RuntimeError)):
        load(path, digest, build(code), loss=inv.config())                       # 权重不同：快照不符


def test_read_coarse_code_contract(tmp_path, wide_e):
    batch = inv.make_batch([1., 2.])
    record = fit_coarse_code([batch.raw_z], 8, 8)
    path = tmp_path/"code.json"
    path.write_text(json.dumps(record))
    loaded = read_coarse_code(path)
    assert loaded["basis"].shape == (E_WIDE, COARSE_DIMS) and loaded["basis"].dtype == torch.float32
    for change in (dict(dims=4), dict(schema="x"), dict(scale=[0.]*COARSE_DIMS), dict(mean=record["mean"][:-1])):
        path.write_text(json.dumps(dict(record, **change)))
        with pytest.raises(ValueError):
            read_coarse_code(path)
    with pytest.raises(ValueError, match="fit_coarse_code|coarse-code|粗码"):
        read_coarse_code(tmp_path/"missing.json")


def test_fit_tool_writes_once_and_never_overwrites(tmp_path, monkeypatch, wide_e):
    tool = load_module(TOOLS/"fit_coarse_code.py", "fit_coarse_code_tool")
    from po_jepa import datasets
    from po_jepa.runtime import cache, data
    seen = []
    def fake(path, *, start_tick, duration_cycles, expected_split, device):
        assert expected_split == "train" and duration_cycles == 1.
        seen.append((path.name, start_tick))
        g = torch.Generator().manual_seed(int(path.name)*100+start_tick)
        return SimpleNamespace(inputs=SimpleNamespace(raw_z=torch.randn(1, 256, 24, generator=g),
                                                      grid=SimpleNamespace(height=16, width=16)),
                               provenance=dict(actual_manifest_sha256=f"m{int(path.name)}"))
    monkeypatch.setattr(cache, "read_window", fake)
    # TT4-fix2: the tool checks the whole root first (data.approved_cache_metadata) and each window's manifest against it
    monkeypatch.setattr(data, "approved_cache_metadata",
                        lambda root, *, splits: dict(manifest_sha256_by_id={t: f"m{t}" for t in range(200)}))
    old = datasets._set_for_tests(datasets.DatasetSpec("van_der_pol", 200))
    try:
        monkeypatch.setenv("PO_JEPA_DATASET", "van_der_pol:200")
        monkeypatch.setenv("PO_JEPA_PROTOCOL", "v7")                             # 工具会写这两个环境变量：测完复原
        out = tmp_path/"c.json"
        assert tool.main(["--system", "van_der_pol", "--trajectories", "200", "--features-root", str(tmp_path), "--output", str(out)]) == 0
        spec = datasets.active()
        assert len(seen) == 3*spec.train and {t for _, t in seen} == {0, 10, 20}
        assert {int(n) for n, _ in seen} == set(range(spec.train))                 # 只读训练段
        record = json.loads(out.read_text())
        assert record["samples"] == 3*spec.train*16 and record["dataset"] == spec.calibration_tag
        stamp = out.stat().st_mtime_ns
        assert tool.main(["--system", "van_der_pol", "--trajectories", "200", "--features-root", str(tmp_path), "--output", str(out)]) == 0
        assert out.stat().st_mtime_ns == stamp                                    # 同内容：不重写
        record["mean"][0] += 1
        out.write_text(json.dumps(record))
        assert tool.main(["--system", "van_der_pol", "--trajectories", "200", "--features-root", str(tmp_path), "--output", str(out)]) == 1
        assert json.loads(out.read_text())["mean"][0] == record["mean"][0]       # 内容不同：不覆盖
    finally:
        datasets._set_for_tests(old)


# ---------- 2. 一致性梯度不进画图部分 ----------

@pytest.mark.parametrize("extra", [{}, dict(segment_truth_weight=1.), "coarse"])
def test_stop_routes_only_the_prediction_gradient_to_the_painter(wide_e, one_thread, extra):
    batch = inv.make_batch([1., 2., 4., 8.])
    model = perturb_wide(make_wide())
    if extra == "coarse":
        model, extra = with_head(model, fitted(batch)), dict(coarse_state_weight=.1)
    params = [(n, p) for n, p in model.named_parameters()]
    cfg = dict(consistency_warmup_updates=8, **extra)
    # 参照：一次前向，两部分各自对全部参数求梯度
    out = loss_dict(model, batch, inv.config(**cfg), 4)
    rest = out["jepa"].double()+sum(out[k] for k in ("weighted_segment", "weighted_coarse") if k in out)
    consistency = out["weighted_time"]+out["weighted_space"]
    tensors = [p for _, p in params]
    g_rest = torch.autograd.grad(rest, tensors, retain_graph=True, allow_unused=True)
    g_cons = torch.autograd.grad(consistency, tensors, allow_unused=True)
    zero = lambda g, p: torch.zeros_like(p) if g is None else g
    painter_cons = [zero(g, p) for (n, p), g in zip(params, g_cons) if n.startswith("painter.")]
    assert any(g.abs().sum() > 0 for g in painter_cons)                          # 一致性本来确实给画图部分梯度
    scale = max(float(zero(g, p).abs().max()) for (_, p), g in zip(params, g_rest))
    for mode in ("pass", "stop"):
        model.zero_grad(set_to_none=True)
        training.backward_total(loss_dict(model, batch, inv.config(painter_consistency=mode, **cfg), 4), params,
                                inv.config(painter_consistency=mode, **cfg))
        for (name, p), a, b in zip(params, g_rest, g_cons):
            want = zero(a, p) if (mode == "stop" and name.startswith("painter.")) else zero(a, p)+zero(b, p)
            # 两次反传和一次反传只差累加顺序的舍入
            # （整体梯度尺度的 1e-6 以内；只有消去到 1e-10 量级的偏置梯度才会碰到这个下限）
            assert torch.allclose(zero(p.grad, p), want, rtol=1e-4, atol=1e-6*scale), (mode, name)


def test_stop_keeps_every_logged_value(wide_e, one_thread):
    batch = inv.make_batch([1., 2., 4., 8.])
    base = perturb_wide(make_wide())
    runs = {}
    for mode in ("pass", "stop"):
        model = copy.deepcopy(base)
        model.train()
        runs[mode] = (training.train_step(model, training.make_optimizer(model), batch, completed_steps=4,
                                          loss_config=inv.config(painter_consistency=mode, consistency_warmup_updates=8)),
                      dict(model.named_parameters()))
    assert runs["pass"][0].loss_values == runs["stop"][0].loss_values             # 数值（含一致性）不变
    assert any(not torch.equal(p, runs["stop"][1][n]) for n, p in runs["pass"][1].items() if n.startswith("painter."))


def test_stop_and_coarse_labels():
    for condition in ("no_consistency", "space_only", "time_only", "rollout_sup"):
        with pytest.raises(ValueError):
            training._loss_config(inv.config(painter_consistency="stop", time_weight=0., space_weight=0.)
                                  if condition == "no_consistency" else inv.config(painter_consistency="stop"), condition)
    assert training._loss_config(inv.config(painter_consistency="stop"), "full")["painter_consistency"] == "stop"
    assert training._loss_config(inv.config(coarse_state_weight=1., time_weight=0., space_weight=0.),
                                 "no_consistency")["coarse_state_weight"] == 1.
    with pytest.raises(ValueError):
        training._loss_config(inv.config(coarse_state_weight=1.), "space_only")


def test_stop_needs_a_painter(one_thread):
    model = inv.make_model("b")                                                  # 不带画图部分的旧结构
    params = list(model.named_parameters())
    assert not any(n.startswith("painter.") for n, _ in params)
    batch = inv.make_batch([1., 2.])
    cfg = inv.config(painter_consistency="stop")
    with pytest.raises(ValueError, match="painter"):
        training.backward_total(loss_dict(model, batch, cfg, 1), params, cfg)


# ---------- 3. 放宽动作预算、同档加宽动力学 ----------

def test_budget_sets_the_b_caps_and_the_rate():
    for budget in (.05, .2):
        model = make_be(action_path_budget=budget)
        caps = model.dynamics.bounded_maps()[1]
        c_b = math.sqrt(budget/BOUND/1.1)
        assert caps[-2:] == (c_b, c_b) and 1.1*c_b*c_b*BOUND == pytest.approx(budget)
        assert model.dynamics.expansion_rate == pytest.approx(.4+budget)
    assert math.sqrt(.2/BOUND/1.1) == pytest.approx(2*math.sqrt(.05/BOUND/1.1))     # 预算 ×4 → 每层上限 ×2


@pytest.mark.parametrize("seed", [0, 1])
def test_stressed_weights_stay_inside_the_relaxed_bound(seed):
    """test_be_bounded_expansion 的压力用例换成预算 0.2：B 通路的两层也放大到上限之上，界换成 Π(1 + h·0.6)。"""
    model = perturb(make_be("position", action_path_budget=.2), seed=seed)
    dynamics = model.dynamics
    generator = torch.Generator().manual_seed(100+seed)
    with torch.no_grad():
        for weight in dynamics.bounded_maps()[0]:
            weight.mul_(30)
        for module in (dynamics.token_bias_net, dynamics.gamma_head, dynamics.omega_head):
            for parameter in module.parameters():
                parameter.add_(torch.randn(parameter.shape, generator=generator)*3)
        dynamics.be.mix_raw.fill_(float(torch.randn(1, generator=generator))*3)
        dynamics.be.gamma0_raw.fill_(-8.)
    z, controls = make_z(2, seed=seed), make_controls([1., 2.], seed=seed)
    gain, details = latent_gain(model, z, controls, durations(1., 2.), iterations=400)
    assert details["converged"] and dynamics.expansion_rate == pytest.approx(.6)
    assert all(g <= step_bound(.6, t)*(1+1e-5) for g, t in zip(gain.tolist(), (1., 2.)))


def test_variant_protocol_and_calibration(v20000, monkeypatch):
    main_structure(monkeypatch, scale="1m")
    ladder = checks.v7_calibration_path()                                         # 夹具把路径固定了，文件名的后缀另核
    ladder_suffix = checks.v7_variant_suffix()
    # 一、二：不进标定文件名，只接各自的条件
    for env, value, key, label, allowed in (
            (checks.COARSE_STATE_ENV, "0.1", "coarse_state", "~cs0.1", ("po_jepa_full", "po_jepa_no_consistency")),
            (checks.PAINTER_CONSISTENCY_ENV, "stop", "painter_consistency", "~pcstop", ("po_jepa_full",))):
        monkeypatch.setenv(env, value)
        variant = checks.v7_variant()
        assert variant[key] == value and checks.method_objective_suffix(variant) == label
        assert checks.v7_variant_suffix() == ladder_suffix and checks.v7_calibration_path() == ladder
        for condition in allowed:
            checks.require_variant_allowed(condition)
        for condition in ("matched_transformer", "painter_only", *({"po_jepa_no_consistency"} - set(allowed)), None):
            with pytest.raises(ValueError):
                checks.require_variant_allowed(condition, "标定")
        monkeypatch.delenv(env)
    monkeypatch.setenv(checks.PAINTER_CONSISTENCY_ENV, "stop")
    assert checks.load_protocol()["loss"]["painter_consistency"] == "stop"
    monkeypatch.delenv(checks.PAINTER_CONSISTENCY_ENV)
    # 三：进标定文件名，标定放行
    for env, value, suffix in ((checks.ACTION_BUDGET_ENV, "0.2", "~ab0.2"), (checks.DYNAMICS_WIDTH_ENV, "wide", "~dwide"),
                               (checks.CUTOFF_TAPER_ENV, "0.05", "~ct0.05")):
        monkeypatch.setenv(env, value)
        assert checks.v7_variant_suffix() == ladder_suffix+suffix                # 标定文件名带这个后缀（v7_calibration_path 用它）
        checks.require_variant_allowed(None)
        checks.require_variant_allowed("po_jepa_no_consistency")
        for condition in ("matched_transformer", "painter_only", "po_jepa_space_only"):
            with pytest.raises(ValueError):
                checks.require_variant_allowed(condition)
        monkeypatch.delenv(env)
    monkeypatch.setenv(checks.ACTION_BUDGET_ENV, "0.2")
    assert checks.load_protocol()["model"]["dynamics"]["action_path_budget"] == .2
    monkeypatch.setenv(checks.DYNAMICS_WIDTH_ENV, "wide")
    assert checks.v7_variant_suffix() == ladder_suffix+"~ab0.2~dwide"            # 两个一起开：固定顺序
    monkeypatch.setenv(checks.CUTOFF_TAPER_ENV, "0.05")
    assert checks.v7_variant_suffix() == ladder_suffix+"~ab0.2~dwide~ct0.05"
    assert checks.load_protocol()["model"]["dynamics"]["cutoff_taper"] == .05


def test_switches_refuse_other_structures(v20000, monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    for env, value in ((checks.COARSE_STATE_ENV, "1"), (checks.PAINTER_CONSISTENCY_ENV, "stop"), (checks.ACTION_BUDGET_ENV, "0.2"),
                       (checks.DYNAMICS_WIDTH_ENV, "wide"), (checks.CUTOFF_TAPER_ENV, "0.05")):
        monkeypatch.setenv(env, value)
        with pytest.raises(ValueError, match=env):
            checks.v7_variant()                                                  # 不是 BE 主结构（或不在 1m/3m 档）
        monkeypatch.delenv(env)
    main_structure(monkeypatch, scale="10m")
    monkeypatch.setenv(checks.DYNAMICS_WIDTH_ENV, "wide")
    with pytest.raises(ValueError, match="1m"):
        checks.v7_variant()
    for env, bad in ((checks.COARSE_STATE_ENV, "0.5"), (checks.PAINTER_CONSISTENCY_ENV, "on"), (checks.ACTION_BUDGET_ENV, "0.1"),
                     (checks.DYNAMICS_WIDTH_ENV, "narrow"), (checks.CUTOFF_TAPER_ENV, "0.01")):
        main_structure(monkeypatch, scale="1m")
        monkeypatch.setenv(env, bad)
        with pytest.raises(ValueError, match=env):
            checks.v7_variant()
        monkeypatch.delenv(env)


def test_coarse_protocol_reads_the_fitted_file(v20000, monkeypatch, tmp_path, wide_e):
    main_structure(monkeypatch, scale="1m")
    monkeypatch.setenv(checks.COARSE_STATE_ENV, "1")
    path = tmp_path/"coarse.json"
    monkeypatch.setattr(checks, "coarse_code_path", lambda: path)
    protocol = checks.load_protocol()
    assert protocol["loss"]["coarse_state_weight"] == 1. and protocol["model"]["coarse_code_file"] == str(path)
    with pytest.raises(ValueError, match="fit_coarse_code"):
        checks.build_full_model(protocol, inv.CPU)                               # 还没拟合粗码
    g = torch.Generator().manual_seed(0)
    record = fit_coarse_code([torch.randn(3, 256, 1408, generator=g)], 16, 16)
    path.write_text(json.dumps(record))
    model = checks.build_full_model(protocol, inv.CPU)
    monkeypatch.delenv(checks.COARSE_STATE_ENV)
    plain = checks.build_full_model(checks.load_protocol(), inv.CPU)
    shared = dict(plain.named_parameters())
    assert all(torch.equal(p, shared[n]) for n, p in model.named_parameters() if n in shared)
    assert comparison.parameter_counts(model)["total"] == comparison.parameter_counts(plain)["total"]+coarse_head_parameters(64)
    monkeypatch.setenv(checks.COARSE_STATE_ENV, "1")
    choice = comparison.choose_architecture()                                    # 多 520 个参数：仍配同一个 TF
    monkeypatch.delenv(checks.COARSE_STATE_ENV)
    ladder = comparison.choose_architecture()
    assert choice["matched"] and choice["selected"] == ladder["selected"]


@pytest.mark.parametrize("tier", ["1m", "3m"])
def test_wide_dynamics_keeps_the_tier_and_its_transformer(v20000, monkeypatch, tier):
    main_structure(monkeypatch, scale=tier)
    ladder = comparison.choose_architecture()
    ladder_dynamics = checks.load_protocol()["model"]["dynamics"]
    monkeypatch.setenv(checks.DYNAMICS_WIDTH_ENV, "wide")
    protocol = checks.load_protocol()
    choice = comparison.choose_architecture()
    wide = checks.wide_dynamics_tier(tier)
    dynamics = protocol["model"]["dynamics"]
    assert dynamics["dynamic_dim"] == ladder_dynamics["dynamic_dim"] == protocol["model"]["projection"]["dynamic_dim"] == 64
    assert all(dynamics[k] == 2*ladder_dynamics[k] == v for k, v in wide["dynamics"].items())   # 五个内部宽度翻倍
    assert protocol["model"]["painter"]["feedforward"] == wide["painter_feedforward"]
    assert choice["matched"] and choice["selected"] == ladder["selected"]          # 同一个 TF
    assert choice["po_modules"]["dynamics"] > 1.8*ladder["po_modules"]["dynamics"]
    assert abs(choice["po_parameters"]-ladder["transformer_parameters"])/choice["po_parameters"] < .001


# ---------- 3b. 截断处平滑收拢（开关四）----------

def tapered(taper, seed=1703):
    """test_scale.make_wide 的同一结构，cutoff_taper 另给；参数逐个抄自同一个扰动过的模型（开关不加参数）。"""
    torch.manual_seed(seed)
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E_WIDE, fixed_modes=True)
    model = POJEPA(ProjectionConfig(E_WIDE, WIDE["dynamic_dim"], readout="residual", readout_inverse="b"), GraphSpectrum(graph),
                   ModalDynamics(be_config("position", cutoff_taper=taper, **WIDE)),
                   IntegratorConfig(**checks.load_protocol()["model"]["integrator"]), painter_spec=SMALL_PAINTER)
    model.load_state_dict(perturb_wide(make_wide(seed=seed)).state_dict(), strict=True)
    return model.eval()


def test_taper_formula_is_exact_at_both_ends():
    lam = torch.tensor([[.1, .3, .47, .49, .5]])
    cutoff, perp = torch.tensor([.5]), torch.tensor([.8])
    out = taper_cutoff_eigenvalues(lam, cutoff, perp, .05)                       # δ = 0.025：.47 在窗外，.49 在窗内，.5 恰在截断处
    assert torch.equal(out[0, :3], lam[0, :3])                                   # 窗外逐位不变
    assert out[0, 4].item() == perp.item()                                       # 恰好重根：逐位等于 λ_⊥
    s = 1-(.5-.49)/(.05*.5)
    assert out[0, 3].item() == pytest.approx(.49+s*(.8-.49), rel=1e-6)
    lam64 = torch.rand(3, 8, dtype=torch.float64)*.5
    ref = lam64+(1-(.5-lam64)/(.2*.5)).clamp(0, 1)*(.8-lam64)
    got = taper_cutoff_eigenvalues(lam64.float(), torch.full((3,), .5), torch.full((3,), .8), .2)
    assert torch.allclose(got.double(), ref, rtol=1e-6, atol=1e-7)
    for bad in (0., 1., -.1):
        with pytest.raises(ValueError):
            taper_cutoff_eigenvalues(lam, cutoff, perp, bad)
    with pytest.raises(ValueError):
        taper_cutoff_eigenvalues(lam, torch.tensor([0.]), perp, .05)


def test_taper_config_and_context_contract(wide_e):
    for bad in (dict(cutoff_taper=1.), dict(cutoff_taper=-.01), dict(cutoff_taper=float("nan")), dict(cutoff_taper=1)):
        with pytest.raises((ValueError, TypeError)):
            be_config("position", **bad, **WIDE)
    with pytest.raises(ValueError, match="cutoff_taper"):
        inv.make_model("off", complement="none").dynamics.config.__class__(
            **{**dataclasses.asdict(inv.make_model("off", complement="none").dynamics.config), "cutoff_taper": .05})
    model = tapered(.05)
    z = make_z(1, seed=2)
    x = model.project_in(z)
    spectrum = model.spectrum.spectrum_for(z, GRID, k=8, model_device=x.device)
    cutoff = (spectrum.eigenvalues_cpu[:, -1]+spectrum.diagnostics.cutoff_gap).float()
    args = (x, spectrum.eigenvalues, spectrum.basis, GRID.coords, spectrum.complement_eigenvalue)
    model.dynamics.prepare_context(*args, cutoff)
    with pytest.raises(ValueError, match="cutoff_eigenvalue"):
        model.dynamics.prepare_context(*args)                                    # 开着不给 λ_{K+1}：拦
    with pytest.raises(ValueError, match="cutoff_eigenvalue"):
        tapered(0.).dynamics.prepare_context(*args, cutoff)                      # 关着给了：拦
    snapshot = training._model_config(model)["dynamics"]
    assert snapshot["cutoff_taper"] == .05
    assert "cutoff_taper" not in training._model_config(tapered(0.))["dynamics"]   # 默认值不进检查点快照
    assert model.dynamics.expansion_rate == tapered(0.).dynamics.expansion_rate   # 界的常数不变
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in tapered(0.).parameters())


def test_taper_far_from_the_cutoff_is_bitwise_the_switch_off(wide_e, one_thread):
    z, controls, duration = make_z(2, seed=1), make_controls([1., 2.], seed=1), durations(1., 2.)
    off = tapered(0.)(z, controls, duration, GRID)
    tiny = tapered(1e-9)(z, controls, duration, GRID)                           # 窗宽极小：没有模态落在窗里
    assert torch.equal(off, tiny)
    on = tapered(.05)(z, controls, duration, GRID)
    assert torch.isfinite(on).all()


def _forced_root(model, theta):
    """把截断处变成恰好重根（λ_K := λ_{K+1}，间隙 0），第 K 槽换成 cosθ ψ_K + sinθ ψ_{K+1}（重根时这是合法基底）。"""
    original = model.spectrum.lowest_eigenpairs

    def low(laplacian, *, k, model_device):
        res = original(laplacian, k=k, model_device=model_device)
        values, vectors = torch.linalg.eigh(laplacian.detach(), UPLO="L")
        eig = res.eigenvalues_cpu.clone()
        eig[:, k-1] = values[:, k]
        basis = res.basis_cpu.clone()
        basis[:, :, k-1] = math.cos(theta)*res.basis_cpu[:, :, k-1]+math.sin(theta)*vectors[:, :, k]
        diagnostics = dataclasses.replace(res.diagnostics, cutoff_gap=torch.zeros_like(res.diagnostics.cutoff_gap))
        return dataclasses.replace(res, eigenvalues_cpu=eig, eigenvalues=eig.to(res.eigenvalues), basis_cpu=basis,
                                   basis=basis.to(res.basis), diagnostics=diagnostics)
    model.spectrum.lowest_eigenpairs = low
    return model


@pytest.mark.parametrize("theta", [math.pi/2, .7])
def test_taper_makes_a_repeated_cutoff_root_basis_free(wide_e, one_thread, theta):
    z, controls, duration = make_z(2, seed=3), make_controls([2., 4.], seed=3), durations(2., 4.)
    change = {}
    for taper in (0., .05):
        same = _forced_root(tapered(taper), 0.)(z, controls, duration, GRID)
        turned = _forced_root(tapered(taper), theta)(z, controls, duration, GRID)
        change[taper] = float((turned-same).detach().norm()/(same-z).detach().norm())
    assert change[.05] < 1e-5                                                   # 开：换基底预测不变（只剩 float32 舍入）
    assert change[0.] > 100*max(change[.05], 1e-7)                              # 关：同样的换法预测会变（测试有分辨力）


# ---------- 4. 入口和汇总 ----------

def test_run_py_passes_and_refuses(monkeypatch, tmp_path):
    import subprocess
    run = load_module(ROOT/"run.py", "run_method")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "20000",
              "--device", "cpu", "--temporal-partition", "dyadic", "--complement", "shared", "--readout-inverse", "b",
              "--bounded-expansion", "be", "--scale", "1m"]
    full = ["--condition", "po_jepa_full", "--seed", "1703"]
    good = ((["run", *full, "--coarse-state", "0.1"], "PO_JEPA_COARSE_STATE", "0.1"),
            (["run", "--condition", "po_jepa_no_consistency", "--coarse-state", "1"], "PO_JEPA_COARSE_STATE", "1"),
            (["run", *full, "--painter-consistency", "stop"], "PO_JEPA_PAINTER_CONSISTENCY", "stop"),
            (["calibrate", "--action-budget", "0.2"], "PO_JEPA_ACTION_BUDGET", "0.2"),
            (["run", *full, "--dynamics-width", "wide"], "PO_JEPA_DYNAMICS_WIDTH", "wide"),
            (["calibrate", "--cutoff-taper", "0.05"], "PO_JEPA_CUTOFF_TAPER", "0.05"),
            (["run", "--condition", "po_jepa_no_consistency", "--cutoff-taper", "0.05"], "PO_JEPA_CUTOFF_TAPER", "0.05"))
    for i, (argv, name, value) in enumerate(good):
        assert run.main([*argv[:1], *common, *argv[1:], "--output", str(tmp_path/f"o{i}")]) == 0
        assert seen[-1][name] == value
    n = len(seen)
    for argv in (["calibrate", "--coarse-state", "0.1"], ["calibrate", "--painter-consistency", "stop"],
                 ["run", "--condition", "po_jepa_no_consistency", "--painter-consistency", "stop"],
                 ["run", "--condition", "matched_transformer", "--coarse-state", "0.1"],
                 ["run", "--condition", "painter_only", "--action-budget", "0.2"],
                 ["run", "--condition", "matched_transformer", "--dynamics-width", "wide"],
                 ["run", "--condition", "matched_transformer", "--cutoff-taper", "0.05"],
                 ["equal-step", "--cutoff-taper", "0.05"],
                 ["run", *full, "--coarse-state", "0.5"], ["run", *full, "--action-budget", "1"], ["run", *full, "--cutoff-taper", "0.1"]):
        with pytest.raises(SystemExit):
            run.main([*argv[:1], *common, *argv[1:], "--output", str(tmp_path/"bad")])
    monkeypatch.setenv("PO_JEPA_COARSE_STATE", "1")                              # 继承的环境变量和参数不同：拦
    with pytest.raises(SystemExit):
        run.main(["run", *common, *full, "--coarse-state", "0.1", "--output", str(tmp_path/"bad")])
    assert len(seen) == n


def test_labels_agree_between_runtime_summaries_and_job_env(tmp_path, monkeypatch):
    import os
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_method")
    small = load_module(TOOLS/"summarize_small_validation.py", "summarize_sv_method")
    plan = load_module(TOOLS/"plan_v7.py", "plan_v7_method")
    base = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                bounded_expansion="be", painter="on", scale="1m")
    method = dict(action_budget="0.2", dynamics_width="wide", cutoff_taper="0.05", coarse_state="0.1", painter_consistency="stop")
    variant = dict(base, **method)
    assert summary._variant_suffix(dict(variant=variant)) == "~dyadic~K16c~invb~be~paint~s1m~ab0.2~dwide~ct0.05~cs0.1~pcstop"
    assert small.variant_label(variant) == "dyadic-invb-K16c-be-paint-s1m-ab0.2-dwide-ct0.05-cs0.1-pcstop"
    assert summary._variant_suffix(dict(variant=variant)).startswith(checks.variant_suffix(variant))
    assert checks.variant_suffix(variant)+checks.method_objective_suffix(variant) == summary._variant_suffix(dict(variant=variant))
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_COARSE_STATE="1", PO_JEPA_ACTION_BUDGET="0.2", PO_JEPA_CUTOFF_TAPER="0.05"))
    job = dict(seed=1703, updates=20000, dataset="double_well-2000", condition="po_jepa_full")
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(dict(job, variant=base)))
    plan._job_env(tmp_path/"a")
    assert (os.environ["PO_JEPA_COARSE_STATE"], os.environ["PO_JEPA_ACTION_BUDGET"], os.environ["PO_JEPA_CUTOFF_TAPER"]) == ("0", "0.05", "0")
    (tmp_path/"b").mkdir(); (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=variant)))
    plan._job_env(tmp_path/"b")
    assert {k: os.environ[f"PO_JEPA_{k.upper()}"] for k in method} == method


# ---------- 5. 任务文件（Codex METHOD1b P2：一条臂只差一个开关）----------

METHOD_FLAGS = ("--coarse-state", "--painter-consistency", "--action-budget", "--dynamics-width", "--cutoff-taper",
                "--consistency-weights-from", "--consistency-normalization",   # CNORM 的开关也钉成默认值
                "--complement-eigenvalue", "--structure",   # LF：结构开关也钉成默认值
                "--space-structure")   # SSTR：同理


@pytest.mark.parametrize("method", ["coarse0.1", "coarse1", "painterstop", "budget0.2", "widedyn", "taper0.05", "balanced", "lambda3m",
                                    "perp1", "lf", "lfd", "sinv", "snyq", "sinvnyq", "lf-sinvnyq"])
def test_method_job_lines_differ_from_the_ladder_only_in_the_switch(method, monkeypatch, tmp_path):
    import shlex
    import subprocess
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_method")
    from test_segment_truth_arm import arg, runs_of, strip
    tiers = (jobs.WIDE_DYNAMICS_TIERS if method == "widedyn" else tuple(t for t in jobs.SCALE_TIERS if t != "3m") if method == "lambda3m"
             else jobs.SCALE_TIERS)
    flag = jobs.SCALE_METHOD["methods"][method][0].split()
    chosen = dict(zip(flag[::2], flag[1::2]))   # SSTR：lf-sinvnyq 一条臂开两个开关（--structure lf --space-structure inv-nyq）
    for tier in tiers:
        lines = jobs.job_lines("scale-method", scales=(tier,), method=method)
        ladder = {(a[2], arg(a, "--system")): a for a in runs_of(jobs.job_lines("scale-ladder", scales=(tier,)))
                  if a[2] == "calibrate" or arg(a, "--condition") == "po_jepa_full"}
        runs = runs_of(lines)
        assert runs and all(a[2] in ("run", "calibrate") for a in runs)
        for a in runs:
            assert all(arg(a, name) == value for name, value in chosen.items())    # 选中的开关
            for name, value in jobs.METHOD_DEFAULT_FLAGS:                         # 其余开关显式写成默认值
                if name not in chosen:
                    assert arg(a, name) == value
            assert strip(a, (*METHOD_FLAGS, "--output")) == strip(ladder[(a[2], arg(a, "--system"))], (*METHOD_FLAGS, "--output"))
            assert arg(a, "--output").startswith(jobs.scale_method_root(tier, method))
    # 父环境里残留另一个方法开关时，这条命令被 run.py 拦下（不会悄悄变成两个开关的组合）
    run = load_module(ROOT/"run.py", "run_method_pins")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    line = next(a for a in runs if a[2] == "run")
    argv = [x if x != arg(line, "--features-root") else str(tmp_path) for x in line[2:]]
    argv[argv.index("--output")+1] = str(tmp_path/"ok")
    assert run.main(argv) == 0
    other = "PO_JEPA_ACTION_BUDGET" if flag[0] != "--action-budget" else "PO_JEPA_COARSE_STATE"
    monkeypatch.setenv(other, "0.2" if other == "PO_JEPA_ACTION_BUDGET" else "0.1")
    argv[argv.index("--output")+1] = str(tmp_path/"bad")
    with pytest.raises(SystemExit):
        run.main(argv)
    assert len(seen) == 1


# ---------- 6. Codex METHOD1b 的其余几条 ----------

@pytest.mark.parametrize("weights", [{}, dict(time_weight=0., space_weight=0.)])
def test_gradient_monitor_accepts_the_coarse_head(wide_e, one_thread, weights):
    """P1：粗尺度头登记在监测分组里，第一个测量步（completed = 0）不报错，记录里有 coarse_head 这一组。"""
    from po_jepa.runtime import monitors
    batch = inv.make_batch([1., 2., 4., 8.])
    model = with_head(perturb_wide(make_wide()), fitted(batch)).train()
    cfg = inv.config(coarse_state_weight=.1, **weights)
    record = monitors.consistency_record("po_jepa_full", model, batch, cfg, 0, interval=100, fallback=None)
    assert "coarse_head" in record["groups"] and record["groups"]["coarse_head"]["parameters"] == 2
    plain = monitors.consistency_record("po_jepa_full", perturb_wide(make_wide()).train(), batch, inv.config(**weights), 0,
                                        interval=100, fallback=None)
    assert "coarse_head" not in plain["groups"]                                  # 关时记录和以前同样几组


def test_gradient_monitor_reports_the_routed_gradient_under_stop(wide_e, one_thread):
    """P2：stop 时 groups 是实际进训练的梯度（画图部分没有一致性梯度），groups_objective 是原始目标梯度。"""
    from po_jepa.runtime import monitors
    batch = inv.make_batch([1., 2., 4., 8.])
    model = perturb_wide(make_wide()).train()
    passed = monitors.consistency_record("po_jepa_full", model, batch, inv.config(), 0, interval=100, fallback=None)
    stop = monitors.consistency_record("po_jepa_full", model, batch, inv.config(painter_consistency="stop"), 0, interval=100,
                                       fallback=None)
    assert "gradient_routing" not in passed and "groups_objective" not in passed
    assert stop["gradient_routing"] == "painter_consistency_stop"
    assert stop["groups_objective"] == passed["groups"]                          # 原始目标梯度：和 pass 的记录相同
    painter = stop["groups"]["painter"]
    assert painter["grad_norm"]["time"] == 0. and painter["grad_norm"]["space"] == 0. and painter["grad_norm"]["jepa"] > 0
    assert passed["groups"]["painter"]["grad_norm"]["time"] > 0
    for group in ("dynamics", "read_in"):
        assert stop["groups"][group]["grad_norm"] == passed["groups"][group]["grad_norm"]
    assert stop["groups"]["all"]["combined_norm"] != passed["groups"]["all"]["combined_norm"]


def test_taper_reaches_the_fixed_spectrum_diagnostic(wide_e, one_thread):
    """P2：comparison.latent_flow 重建上下文时带上和主预测同一个 λ_{K+1}，开 taper 时照常给出 Y_τ。"""
    z, controls, duration = make_z(2, seed=6), make_controls([1., 2.], seed=6), durations(1., 2.)
    for taper in (0., .05):
        model = tapered(taper)
        flow, x = comparison.latent_flow(model, z, controls, duration, GRID)
        with torch.no_grad():
            got = flow(x)
            trace = model._predict_raw_with_trace(z, controls, duration, GRID, collect_trace=False)
        assert torch.allclose(got, trace.synthesized, rtol=1e-5, atol=1e-6)


def test_default_protocol_has_no_method_loss_keys(v20000, monkeypatch):
    """P2：开关全关时协议的 loss 段不多出方法开关的键（和底座逐键相同）；构造 LossConfig 时缺省取开关关的默认值。"""
    main_structure(monkeypatch, scale="1m")
    loss = checks.load_protocol()["loss"]
    assert not set(losses.OPTIONAL_PROTOCOL_LOSS_FIELDS) & set(loss)
    cfg = losses.loss_config_from_protocol(loss)
    assert cfg.coarse_state_weight == 0. and cfg.painter_consistency == "pass"
    monkeypatch.setenv(checks.PAINTER_CONSISTENCY_ENV, "stop")
    assert losses.loss_config_from_protocol(checks.load_protocol()["loss"]).painter_consistency == "stop"
    bad = dict(loss)
    del bad["time_weight"]
    with pytest.raises(KeyError):
        losses.loss_config_from_protocol(bad)                                     # 其余字段照旧必须在协议里

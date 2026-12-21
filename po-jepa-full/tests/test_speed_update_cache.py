"""SPEED（AUDIT1 #19，2026-12-05）：训练提速的等价性。逐位比较都在单线程 CPU 上做（多线程反传的归约顺序不定）。

两处改动，数学都不变：
  1. 一次更新之内只依赖参数的分解（互逆读入读出的 QR、BE 上限和谱范数上限的最大奇异向量）只算一次、复用（po_jepa.update_cache）；
     前向逐位相同，梯度只差加法顺序带来的舍入。
  2. 权重为 0 的一致性支路不算（runtime.training.SKIP_ZERO_WEIGHT_BRANCHES）：原来这一支以 0·L 进 total，对 total 和梯度的
     贡献恰为 0，所以不开复用时跳不跳逐位相同（参数、梯度、AdamW 状态、损失）。
"""

import contextlib
import copy

import pytest
import torch

from po_jepa import update_cache
from po_jepa.losses import partition_predictions, temporal_predictions, dyadic_levels
from po_jepa.runtime import training

from test_inv_readout_inverse import GRID, config, durations, make_batch, make_model, make_z, one_thread, perturb  # noqa: F401
from test_painter import make
from test_s28b_dyadic_zero_init import make_controls


def models():
    """BE 两种连接（带互逆 b 和画图部分，正式结构）和不带 BE 的互逆 b（谱范数上限 STAB 已删，CLEAN 2026-12-14）。"""
    return dict(position=make("position"), content=make("content"), invb=perturb(make_model("b")))


def no_reuse(monkeypatch):
    monkeypatch.setattr(training.update_cache, "parameter_maps_once", contextlib.nullcontext)


def step(model, batch, loss_config, condition, steps=2):
    model = copy.deepcopy(model)
    model.train()
    optimizer = training.make_optimizer(model)
    results, grads = [], []
    for s in range(steps):
        results.append(training.train_step(model, optimizer, batch, loss_config=loss_config, completed_steps=s, condition=condition))
        grads.append({n: p.grad.clone() for n, p in model.named_parameters()})
    return model, optimizer, results, grads


def labelled(condition):
    return dict(full=dict(), no_consistency=dict(time_weight=0., space_weight=0.),
                time_only=dict(space_weight=0.), space_only=dict(time_weight=0.))[condition]


# ---------- 1. 复用：前向逐位相同，每次更新只算一次 ----------

@pytest.mark.parametrize("name", ["position", "content", "invb"])
def test_forward_is_bitwise_identical_and_decompositions_run_once(name):
    model = models()[name]
    z, controls, tau = make_z(2), make_controls([2., 4.]), durations(2., 4.)
    fresh = [model(z, controls, tau, GRID) for _ in range(3)]
    update_cache.COMPUTED.clear()
    with update_cache.parameter_maps_once():
        shared = [model(z, controls, tau, GRID) for _ in range(3)]
    for a, b in zip(fresh, shared):
        assert torch.equal(a, b)
    expected = {"signed_basis": 1, "inverse_projection": 2}
    if name != "invb":
        expected["bounded_weights"] = 1
    # 互逆 b 不带画图部分（invb）时是 (A,s,None)、(A,s,G) 两种取法；带画图部分时 G 不建，是 (A,s,None) 和 U 的 (A,None,None)
    # PERF1: the graph spectrum of the one observation is solved once for the three forwards (spectral.spectrum_for)
    spectra = {k: v for k, v in update_cache.COMPUTED.items() if k.startswith("graph_spectrum:")}
    assert list(spectra.values()) == [1]
    assert {k: v for k, v in update_cache.COMPUTED.items() if k not in spectra} == expected


def test_outside_the_scope_nothing_is_cached_and_scopes_do_not_nest():
    model = models()["position"]
    update_cache.COMPUTED.clear()
    model(make_z(1), make_controls([1.]), durations(1.), GRID)
    assert update_cache.COMPUTED == {} and not update_cache.active()
    with update_cache.parameter_maps_once():
        with pytest.raises(RuntimeError, match="nested"):
            with update_cache.parameter_maps_once():
                pass
    assert not update_cache.active()


def test_in_place_parameter_change_and_grad_mode_invalidate():
    """参数原地改了（_version 变）就重算；no_grad 下算的值不给要梯度的前向用。"""
    model = models()["position"]
    z, controls, tau = make_z(1), make_controls([2.]), durations(2.)
    update_cache.COMPUTED.clear()
    with update_cache.parameter_maps_once():
        with torch.no_grad():
            model(z, controls, tau, GRID)
        a = model(z, controls, tau, GRID)
        assert a.requires_grad and update_cache.COMPUTED["bounded_weights"] == 2
        with torch.no_grad():
            model.p_in.basis.mul_(1.01)
            model.dynamics.token_v.weight.mul_(3.)
        b = model(z, controls, tau, GRID)
        assert update_cache.COMPUTED["bounded_weights"] == 3 and update_cache.COMPUTED["signed_basis"] == 3
    assert torch.equal(b, model(z, controls, tau, GRID))


# ---------- 2. 训练一步：复用只差舍入 ----------

def assert_close_steps(a, b):
    """第一步：同一组参数上的梯度只差舍入（每个参数按自己的梯度尺度 1e-4 比；梯度本身只有舍入大小的参数按全体最大梯度的 1e-6 比）。
    之后几步只比损失（相对 1e-4）：参数已差了舍入，AdamW 会把只有舍入大小的梯度放大成 lr 量级的一步，逐参数比没有意义。"""
    (_, _, res_a, grads_a), (_, _, res_b, grads_b) = a, b
    for ra, rb in zip(res_a, res_b):
        assert ra.loss_values.keys() == rb.loss_values.keys()
        for key in ra.loss_values:
            if ra.loss_values[key] is None:
                assert rb.loss_values[key] is None, key
            else:
                assert ra.loss_values[key] == pytest.approx(rb.loss_values[key], rel=1e-4, abs=1e-9), key
    ga, gb = grads_a[0], grads_b[0]
    overall = max(g.abs().max().item() for g in ga.values())
    for n in ga:
        scale = ga[n].abs().max().item()
        assert (ga[n]-gb[n]).abs().max().item() <= max(1e-4*scale, 1e-6*overall), n


@pytest.mark.parametrize("name", ["position", "content", "invb"])
@pytest.mark.parametrize("partition", ["dyadic", "bisection"])
def test_reuse_changes_gradients_only_by_rounding(name, partition, monkeypatch, one_thread):
    # 单线程：不带 BE 的互逆 b（invb）初值没有放大上限，多线程反传归约顺序不定带来的噪声在 CPU 负载下能到容差的 2 倍；
    # 单线程时复用和不复用的梯度差只有容差的千分之一量级（CLEAN 2026-12-14 实测）
    model, batch, loss_config = models()[name], make_batch([1., 2., 4., 8.]), config(partition, grad_clip_norm=1.)
    reused = step(model, batch, loss_config, "full")
    no_reuse(monkeypatch)
    fresh = step(model, batch, loss_config, "full")
    # 第一步前向逐位相同，所以第一步的损失逐位相同；第二步起参数差了舍入，损失只在容差内相同
    assert reused[2][0].loss_values == fresh[2][0].loss_values
    assert_close_steps(reused, fresh)


# ---------- 3. 跳过权重为 0 的支路：不开复用时逐位相同 ----------

@pytest.mark.parametrize("partition", ["dyadic", "bisection"])
@pytest.mark.parametrize("condition", ["no_consistency", "time_only", "space_only"])
def test_skipping_zero_weight_branches_is_bitwise_identical(condition, partition, monkeypatch, one_thread):
    model, batch = models()["position"], make_batch([1., 2., 4., 8.])
    loss_config = config(partition, grad_clip_norm=1., consistency_warmup_updates=2, **labelled(condition))
    no_reuse(monkeypatch)
    skipped = step(model, batch, loss_config, condition, steps=3)
    monkeypatch.setattr(training, "SKIP_ZERO_WEIGHT_BRANCHES", False)
    computed = step(model, batch, loss_config, condition, steps=3)
    for rs, rc in zip(skipped[2], computed[2]):
        for key, value in rs.loss_values.items():
            if value is None:   # 没算的那一支日志记 None；全算时是一个有限值
                assert key in ("time", "space") and rc.loss_values[key] is not None
            else:
                assert value == rc.loss_values[key], key
        assert rs.grad_norm == rc.grad_norm and rs.grad_max_abs == rc.grad_max_abs
    for gs, gc in zip(skipped[3], computed[3]):
        for n in gs:
            assert torch.equal(gs[n], gc[n]), n
    for (n, p), (_, q) in zip(skipped[0].named_parameters(), computed[0].named_parameters()):
        assert torch.equal(p, q), n
    state_s, state_c = skipped[1].state_dict()["state"], computed[1].state_dict()["state"]
    for k in state_s:
        for field in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(state_s[k][field], state_c[k][field]), (k, field)
    which = dict(no_consistency=("time", "space"), time_only=("space",), space_only=("time",))[condition]
    assert all(r.loss_values[key] is None for r in skipped[2] for key in which)


def test_full_condition_computes_both_branches_and_logs_floats():
    model, batch = models()["position"], make_batch([2., 4.])
    _, _, results, _ = step(model, batch, config("dyadic"), "full", steps=1)
    assert all(type(v) is float for v in results[0].loss_values.values())


def test_skip_plus_reuse_matches_the_old_path_within_rounding(monkeypatch):
    """两样都开（新默认）对两样都关（旧路径）：no_consistency 三步。"""
    model, batch = models()["content"], make_batch([1., 2., 4., 8.])
    loss_config = config("dyadic", grad_clip_norm=1., **labelled("no_consistency"))
    new = step(model, batch, loss_config, "no_consistency", steps=3)
    no_reuse(monkeypatch)
    monkeypatch.setattr(training, "SKIP_ZERO_WEIGHT_BRANCHES", False)
    old = step(model, batch, loss_config, "no_consistency", steps=3)
    for r in old[2]:
        r.loss_values["time"] = r.loss_values["space"] = None
    assert_close_steps(new, old)


@pytest.mark.parametrize("partition", ["dyadic", "bisection"])
@pytest.mark.parametrize("lengths", [(1., 2., 4., 8.), (.75, 3.)])
def test_long_branch_is_the_consistency_direct_prediction(partition, lengths):
    """T = 0.75 时 τ = 0.375 不在积分步长 0.25 的格点上，切开再拼回会多一个边界（积分步不跨边界），和不切的 Φ(Z, u, T)
    差约 1e-3；长支必须照样切开再拼。"""
    model, batch = models()["position"], make_batch(list(lengths))
    direct = training.long_branch_prediction(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source)
    if partition == "bisection":
        reference = temporal_predictions(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source).direct
    else:
        levels = dyadic_levels(batch.tau+batch.sigma, batch.sample_ids, step=3)
        reference = partition_predictions(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, levels,
                                          batch.transfer.source).direct
    assert torch.equal(direct, reference)


def test_segment_truth_keeps_the_time_branch():
    """β > 0 要用时间支路同一次的预测：space_only + 分段真值时时间支路照算（日志 time 有值）。"""
    assert training.consistency_branches_needed(config(time_weight=0., segment_truth_weight=1.)) == (True, True)
    assert training.consistency_branches_needed(config(time_weight=0., space_weight=0.)) == (False, False)


# ---------- 4. Codex SPEED1：来源登记、跳过路径的输入合同 ----------

def test_update_cache_is_in_every_training_source_fingerprint():
    """update_cache 参与训练前向：仿真的 consumer_sources、DROID 的来源清单、train_step 的必需来源都要有它。"""
    from po_jepa.droid import batches
    from po_jepa.runtime import data
    name = "src/po_jepa/update_cache.py"
    assert name in data.consumer_sources() and name in batches.V7_SOURCES
    provenance = make_batch([1.]).provenance
    trimmed = dict(provenance, source_files_sha256={k: v for k, v in provenance["source_files_sha256"].items() if k != name})
    with pytest.raises(ValueError, match="participating own sources"):
        training._provenance(trimmed)


@pytest.mark.parametrize("partition", ["dyadic", "bisection"])
def test_skip_path_keeps_the_input_contract(partition):
    """跳过时间支路时，常量输入（s² = 0）照样在反传前被拒绝，和全算时一样。"""
    model, batch = models()["position"], make_batch([2., 4.])
    batch = training.TrainingBatch(**{**batch.__dict__, "raw_z": torch.ones_like(batch.raw_z)})
    model = copy.deepcopy(model); model.train()
    with pytest.raises(ValueError, match="input scale must be strictly positive"):
        training.train_step(model, training.make_optimizer(model), batch,
                            loss_config=config(partition, **labelled("no_consistency")), completed_steps=0, condition="no_consistency")

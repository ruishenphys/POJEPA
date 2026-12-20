"""MRES 多分辨率对照臂（2026-12-13，一致性审查 §3.1、§5 第 9 项；docs/segments/MRES.md）。

TF（matched_transformer）和无一致性对照（po_jepa_no_consistency）的总目标多一项 μ·L_JEPA(Φ(RZ), RZ*)：R 是训练批里空间一致性用的
同一个平均池化（transfer），起点和真实未来都用它粗化，距离和 16×16 的 JEPA 项同一个式14（池化真值监督，Jerry 2026-12-13 卡上定）。
这里用独立写法重算（R = 不重叠 2×2 块平均，LN-MAE 手写），核数值、梯度、日志、快照、变体、入口、任务表和两个汇总脚本的跨根配对。
默认 μ = 0 时和底座逐位相同：这里核“不开时不多做前向、日志六格、快照不变”，底座 287589c 的跨树逐位对照在一次性脚本里（交接写了路径）。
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
from torch.nn import functional as F

from po_jepa import losses
from po_jepa.baselines import TokenTransformer, TransformerSpec
from po_jepa.geometry import apply_spatial_transfer
from po_jepa.runtime import checks, comparison, learning, training

from test_action_response import build
from test_inv_readout_inverse import CPU, E, ENVS, ROOT, TOOLS, arg, config, load_module, make_batch
from test_painter import paint
from test_scale import main_structure, v20000  # noqa: F401  (fixture)

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402

NO_CONS = dict(time_weight=0., space_weight=0.)


def po_model(seed=1703):
    return paint(build(None, seed=seed))


def tf_model(seed=1703):
    torch.manual_seed(seed)
    model = TokenTransformer(TransformerSpec(encoder_dim=E, residual=True))
    with torch.no_grad():        # 残差读出零初始化时只有读出层有梯度；挪开读出，让每个参数都有梯度
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(7))*.05)
    return model


def make(condition, seed=1703):
    return tf_model(seed) if condition == "matched_transformer" else po_model(seed)


def cfg(mu=None, **changes):
    values = dict(NO_CONS, **changes)
    if mu is not None:
        values["multires_weight"] = mu
    return config(**values)


@pytest.fixture
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)      # 错误清单 2026-11-30：逐位比较训练结果只在单线程下做
    yield
    torch.set_num_threads(old)


# ---------- 独立写法：R、LN-MAE ----------

def pool2(x):
    """8×8 → 4×4 的不重叠 2×2 块平均（token 按行优先排）：[B, 64, E] → [B, 16, E]。"""
    b, n, e = x.shape
    return x.reshape(b, 4, 2, 4, 2, e).mean(dim=(2, 4)).reshape(b, 16, e)


def ln_mae(p, y):
    def ln(v):
        mu = v.mean(-1, keepdim=True)
        return (v-mu)/torch.sqrt(((v-mu)**2).mean(-1, keepdim=True)+1e-5)
    return (ln(p)-ln(y.detach())).abs().mean(dim=(1, 2))


def test_r_is_the_block_average_of_the_training_batch():
    batch = make_batch([1., 2., 4., 8.])
    assert batch.transfer.method == "average_pool"
    torch.testing.assert_close(apply_spatial_transfer(batch.raw_z, batch.transfer), pool2(batch.raw_z), rtol=0, atol=1e-6)
    torch.testing.assert_close(apply_spatial_transfer(batch.raw_target, batch.transfer), pool2(batch.raw_target), rtol=0, atol=1e-6)


# ---------- 1. 数值：L_8 = LN-MAE(Φ(RZ), RZ*)；主结构上和空间一致性的粗支是同一个预测 ----------

@pytest.mark.parametrize("condition", ["matched_transformer", "po_jepa_no_consistency"])
def test_term_equals_an_independent_computation(condition):
    model = make(condition)
    batch = make_batch([1., 2., 4., 8.], seed=3)
    term = losses.multires_jepa_loss(model, batch.raw_z, batch.raw_target, batch.controls, batch.duration, batch.transfer,
                                     config=cfg(1.))
    with torch.no_grad():
        prediction = model(pool2(batch.raw_z), batch.controls, batch.duration, batch.transfer.target)
        expected = ln_mae(prediction, pool2(batch.raw_target))
    torch.testing.assert_close(term.per_sample.detach(), expected, rtol=1e-5, atol=1e-6)
    assert term.per_sample.shape == (4,) and term.mean.dtype == torch.float32 and term.mean.requires_grad
    # 量级合理：不是 0，也不是把 16×16 的真值拿来比
    assert term.mean.detach().item() > 0
    if condition != "matched_transformer":
        spatial = losses.spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer)
        prediction = losses.multires_prediction(model, batch.raw_z, batch.controls, batch.duration, batch.transfer)
        assert torch.equal(prediction, spatial.coarse_prediction)     # po_jepa_full 空间一致性粗支的同一个 Φ(RZ)


def test_target_is_the_pooled_truth_not_the_pooled_own_prediction():
    """池化真值监督：换掉真实未来，L_8 跟着变；换成自身细网格预测的池化（自蒸馏）时数值不同。"""
    model = tf_model()
    batch = make_batch([1., 2., 4., 8.], seed=3)
    c = cfg(1.)
    base = losses.multires_jepa_loss(model, batch.raw_z, batch.raw_target, batch.controls, batch.duration, batch.transfer, config=c)
    with torch.no_grad():
        fine = model(batch.raw_z, batch.controls, batch.duration, batch.transfer.source)
    distilled = losses.multires_jepa_loss(model, batch.raw_z, fine, batch.controls, batch.duration, batch.transfer, config=c)
    assert not torch.allclose(base.per_sample, distilled.per_sample)
    with pytest.raises(ValueError, match="shape"):
        losses.multires_jepa_loss(model, batch.raw_z, batch.raw_target[:, :16], batch.controls, batch.duration, batch.transfer, config=c)


# ---------- 2. 一步训练：total = L_16 + μ·L_8，梯度是两项之和，日志、读出次数 ----------

def manual_grads(condition, model, batch, mu):
    """独立写法：直接预测（主结构按 τ 切开再拼回的动作，和 long_branch_prediction 一致；TF 用原样动作）+ μ·粗网格项，反传取梯度。"""
    model.zero_grad(set_to_none=True)
    if condition == "matched_transformer":
        direct = model(batch.raw_z, batch.controls, batch.duration, batch.transfer.source)
    else:
        direct = training.long_branch_prediction(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source)
    coarse = model(pool2(batch.raw_z), batch.controls, batch.duration, batch.transfer.target)
    l16 = ln_mae(direct, batch.raw_target).mean()
    l8 = ln_mae(coarse, pool2(batch.raw_target)).mean()
    (l16.double()+mu*l8.double()).backward()
    l16, l8 = l16.detach(), l8.detach()
    return l16.item(), l8.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters()}


@pytest.mark.parametrize("condition", ["matched_transformer", "po_jepa_no_consistency"])
def test_one_step_total_gradient_log_and_readouts(condition):
    batch = make_batch([1., 2., 4., 8.], seed=5)
    model = make(condition)
    reference = copy.deepcopy(model)
    optimizer = comparison.make_optimizer(model)
    c = cfg(1.)
    result, scales = comparison._observed_update(condition, model, optimizer, batch, c, 0)
    values = result.loss_values
    assert set(values) == learning.LOSS_NAMES | learning.MULTIRES_LOSS_NAMES == learning.loss_names(c)
    l16, l8, grads = manual_grads(condition, reference, batch, 1.)
    assert values["jepa"] == pytest.approx(l16, rel=1e-5) and values["multires_jepa"] == pytest.approx(l8, rel=1e-5)
    assert values["weighted_multires"] == values["multires_jepa"]                     # μ = 1
    assert values["total"] == pytest.approx(values["jepa"]+values["weighted_multires"], rel=1e-12)
    assert values["weighted_time"] == values["weighted_space"] == 0. and values["time"] is None and values["space"] is None
    # 梯度：两项之和（AdamW 已 step，但 grad 留着，config 不裁剪）
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, grads[name], rtol=2e-4, atol=1e-7)
    # 粗网格项确实推动了参数：和 μ = 0 的梯度不同
    _, _, plain = manual_grads(condition, copy.deepcopy(reference), batch, 0.)
    assert any(not torch.allclose(grads[n], plain[n]) for n in grads)
    per_phi = 1 if condition == "matched_transformer" else checks.readouts_per_phi(model)
    assert len(scales) == 2*per_phi                                                   # 长支 1 次 + 粗网格 1 次
    assert training.phi_calls_per_update(c, batch.duration, batch.sample_ids, 0) == 2


@pytest.mark.parametrize("condition", ["matched_transformer", "po_jepa_no_consistency"])
def test_mu_zero_is_the_old_step(condition, single_thread):
    """μ = 0（默认，不写这个字段）：日志六格、读出 1 次，和显式写 0 逐位相同；不做粗网格前向。"""
    batch = make_batch([1., 2., 4., 8.], seed=5)
    runs = []
    for c in (cfg(), cfg(0.)):
        model = make(condition)
        optimizer = comparison.make_optimizer(model)
        result, scales = comparison._observed_update(condition, model, optimizer, batch, c, 0)
        assert set(result.loss_values) == learning.LOSS_NAMES and learning.loss_names(c) == learning.LOSS_NAMES
        per_phi = 1 if condition == "matched_transformer" else checks.readouts_per_phi(model)
        assert len(scales) == per_phi
        runs.append((result.loss_values, {n: p.detach().clone() for n, p in model.named_parameters()}))
    assert runs[0][0] == runs[1][0] and all(torch.equal(runs[0][1][n], runs[1][1][n]) for n in runs[0][1])
    called = []
    original = losses.multires_jepa_loss
    try:
        training.multires_jepa_loss = lambda *a, **k: called.append(1) or original(*a, **k)
        model = make(condition)
        comparison.condition_step(condition, model, comparison.make_optimizer(model), batch, cfg(), 0)
    finally:
        training.multires_jepa_loss = original
    assert called == []


def test_mu_scales_the_term_linearly():
    batch = make_batch([1., 2., 4., 8.], seed=5)
    out = {}
    for mu in (1., 2.5):
        model = tf_model()
        result = comparison.condition_step("matched_transformer", model, comparison.make_optimizer(model), batch, cfg(mu), 0)
        out[mu] = result.loss_values
    assert out[1.]["multires_jepa"] == out[2.5]["multires_jepa"]
    assert out[2.5]["weighted_multires"] == pytest.approx(2.5*out[1.]["weighted_multires"], rel=1e-12)


def test_painter_stop_path_keeps_the_term_with_the_rest():
    """backward_total 的 stop 分支把 weighted_multires 算进“一致性以外”的那一半（主结构 full 不收 μ，这里只核求和的写法）。"""
    model = po_model()
    batch = make_batch([1., 2.], seed=2)
    c = cfg(1.)
    losses_ = training.add_multires(dict(jepa=torch.tensor(0., requires_grad=True), weighted_time=torch.zeros((), dtype=torch.float64),
                                         weighted_space=torch.zeros((), dtype=torch.float64),
                                         total=torch.zeros((), dtype=torch.float64)), model, batch, c)
    params = list(model.named_parameters())
    model.zero_grad(set_to_none=True)
    training.backward_total(losses_, params, replace(c, painter_consistency="stop"))
    stop = {n: p.grad.clone() for n, p in params if p.grad is not None}
    model.zero_grad(set_to_none=True)
    losses_["weighted_multires"].backward()
    for n, p in params:
        if p.grad is not None:
            torch.testing.assert_close(stop[n], p.grad)


# ---------- 3. 快照、检查点 ----------

def test_snapshot_and_label_rules():
    assert "multires_weight" not in training._loss_config(cfg(), "no_consistency")
    assert training._loss_config(cfg(1.), "no_consistency")["multires_weight"] == 1.
    with pytest.raises(ValueError, match="multi-resolution"):
        training._loss_config(config(multires_weight=1.), "full")
    for bad in (-1., float("nan"), True):
        with pytest.raises((ValueError, TypeError)):
            cfg(bad)


def test_checkpoints_of_the_arm_and_the_ladder_do_not_mix(tmp_path):
    from test_training import e06_provenance
    sampling = lambda: dict(kind="explicit_prepared_batches", next_batch_index=0,
                            query_generator_state=torch.Generator().manual_seed(2703).get_state())
    saved = {}
    for mu in (0., 1.):
        model = po_model()
        path = tmp_path/f"po{mu}.pt"
        saved[mu] = path, training.save_training_checkpoint(path, model=model, optimizer=training.make_optimizer(model),
            loss_config=cfg(mu), condition="no_consistency", completed_steps=0, sampling_state=sampling(), provenance=e06_provenance())

    def load(mu_saved, mu_now):
        model = po_model(seed=4)
        path, digest = saved[mu_saved]
        return training.load_training_checkpoint(path, expected_sha256=digest, model=model, optimizer=training.make_optimizer(model),
            loss_config=cfg(mu_now), condition="no_consistency", expected_provenance=e06_provenance())
    load(0., 0.), load(1., 1.)
    for a, b in ((0., 1.), (1., 0.)):
        with pytest.raises(ValueError, match="mismatch"):
            load(a, b)


# ---------- 4. 变体、协议、条件 ----------

def test_variant_protocol_registration_and_conditions(v20000, monkeypatch):
    main_structure(monkeypatch, "1m")
    ladder = (checks.v7_variant(), checks.load_protocol(), checks.v7_variant_suffix(), checks.v7_calibration_path())
    registration_0, _, _ = comparison.preregister()
    monkeypatch.setenv(checks.MULTIRES_ENV, "0")                           # 显式 0：一切照旧
    assert (checks.v7_variant(), checks.load_protocol(), checks.v7_variant_suffix(), checks.v7_calibration_path()) == ladder
    assert "multires_weight" not in ladder[1]["loss"]
    monkeypatch.setenv(checks.MULTIRES_ENV, "1")
    variant = checks.v7_variant()
    assert variant == dict(ladder[0], multires_jepa="1") and checks.multires_suffix(variant) == "~mr1"
    assert checks.v7_variant_suffix() == ladder[2] and checks.v7_calibration_path() == ladder[3]   # 读同档阶梯的标定
    protocol = checks.load_protocol()
    assert protocol["loss"]["multires_weight"] == 1.0
    assert {k: v for k, v in protocol["loss"].items() if k != "multires_weight"} == ladder[1]["loss"]
    assert {k: v for k, v in protocol.items() if k != "loss"} == {k: v for k, v in ladder[1].items() if k != "loss"}
    registration_1, _, _ = comparison.preregister()
    assert registration_1["variant"] == dict(registration_0["variant"], multires_jepa="1")
    assert {k: v for k, v in registration_1.items() if k != "variant"} == {k: v for k, v in registration_0.items() if k != "variant"}
    from po_jepa.runtime import v7jobs
    assert v7jobs.with_variant(dict(condition="matched_transformer"))["variant"]["multires_jepa"] == "1"
    for condition in checks.MULTIRES_CONDITIONS:
        model, loss = comparison.build_condition(condition, CPU)
        assert loss.multires_weight == 1. and (loss.time_weight, loss.space_weight) == (0., 0.)
    comparison.build_condition("identity", CPU)
    for condition in ("po_jepa_full", "painter_only"):
        with pytest.raises(ValueError, match="多分辨率对照臂"):
            comparison.build_condition(condition, CPU)
    with pytest.raises(ValueError, match="多分辨率对照臂"):
        checks.require_variant_allowed(None, "calibrate")
    from po_jepa.runtime import workflow
    with pytest.raises(ValueError, match="多分辨率对照臂"):
        workflow.write_v7_calibration(dict(sigma_z=1.0), "test")
    for bad in ("2", "0.5", "1.0", " 1", "true"):
        monkeypatch.setenv(checks.MULTIRES_ENV, bad)
        with pytest.raises(ValueError, match=checks.MULTIRES_ENV):
            checks.v7_variant()
    monkeypatch.setenv(checks.MULTIRES_ENV, "1")
    monkeypatch.delenv(checks.SCALE_ENV)                                   # 只接规模档位
    with pytest.raises(ValueError, match="scale tiers"):
        checks.v7_variant()
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    for structure in ("lf", "lf-drive"):                                    # 只接现结构（臂和同档阶梯配对）
        monkeypatch.setenv(checks.STRUCTURE_ENV, structure)
        with pytest.raises(ValueError, match="current structure"):
            checks.v7_variant()
    monkeypatch.delenv(checks.STRUCTURE_ENV)
    for name, value in ((checks.CONSISTENCY_NORMALIZATION_ENV, "balanced"), (checks.COMPLEMENT_EIGENVALUE_ENV, "unit")):
        monkeypatch.setenv(name, value)                                    # Codex MRES1：臂和阶梯只差 μ
        with pytest.raises(ValueError, match="does not combine"):
            checks.v7_variant()
        monkeypatch.delenv(name)
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v6")                          # 只在 v7 协议下
    with pytest.raises(ValueError, match="v7 protocol"):
        checks.v7_variant()


def test_tf_checkpoint_loss_snapshot_follows_the_protocol(v20000, monkeypatch):
    """TF 检查点的损失快照按当前协议核（load_transformer_checkpoint）：开关开着时快照带 μ，读阶梯 TF 的检查点会被拒绝。"""
    main_structure(monkeypatch, "1m")
    fixed = replace(losses.loss_config_from_protocol(checks.load_protocol()["loss"]), time_weight=0., space_weight=0.)
    ladder = training._loss_config(fixed, "no_consistency")
    monkeypatch.setenv(checks.MULTIRES_ENV, "1")
    arm = training._loss_config(replace(losses.loss_config_from_protocol(checks.load_protocol()["loss"]), time_weight=0., space_weight=0.),
                                "no_consistency")
    assert arm == dict(ladder, multires_weight=1.) and arm != ladder


# ---------- 5. 汇总标签、读任务目录的工具 ----------

LADDER_VARIANT = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                      bounded_expansion="be", painter="on", scale="1m")


def test_labels_agree_between_runtime_summaries_and_job_table():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_mres")
    small = load_module(TOOLS/"summarize_small_validation.py", "summarize_sv_mres")
    variant = dict(LADDER_VARIANT, multires_jepa="1")
    assert checks.variant_suffix(variant) == checks.variant_suffix(LADDER_VARIANT) == "~dyadic~K16c~invb~be~paint~s1m"
    assert summary._variant_suffix(dict(variant=variant)) == "~dyadic~K16c~invb~be~paint~s1m~mr1"
    assert summary._variant_suffix(dict(variant=variant)) == checks.variant_suffix(variant)+checks.multires_suffix(variant)
    assert small.variant_label(variant) == "dyadic-invb-K16c-be-paint-s1m-mr1" == jobs.scale_multires_root("1m").rsplit("/", 1)[1]
    assert small.variant_label(LADDER_VARIANT) == jobs.scale_root("1m").rsplit("/", 1)[1]
    assert summary._base_label(dict(dataset="double_well-2000", variant=variant)) == summary._label(dict(dataset="double_well-2000",
                                                                                                            variant=LADDER_VARIANT))


def test_job_env_restores_the_switch(tmp_path, monkeypatch):
    module = load_module(TOOLS/"plan_v7.py", "plan_v7_mres")
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_MULTIRES_JEPA="1"))
    job = dict(seed=1703, updates=20000, dataset="double_well-2000", condition="matched_transformer")
    (tmp_path/"a/run/job").mkdir(parents=True)
    (tmp_path/"a/run/job/job.json").write_text(json.dumps(dict(job, variant=LADDER_VARIANT)))
    module._job_env(tmp_path/"a")
    assert os.environ["PO_JEPA_MULTIRES_JEPA"] == "0"                     # 阶梯原来的任务：残留的 1 被设回 0
    (tmp_path/"b/run/job").mkdir(parents=True)
    (tmp_path/"b/run/job/job.json").write_text(json.dumps(dict(job, variant=dict(LADDER_VARIANT, multires_jepa="1"))))
    module._job_env(tmp_path/"b")
    assert os.environ["PO_JEPA_MULTIRES_JEPA"] == "1" and os.environ["PO_JEPA_SCALE"] == "1m"


# ---------- 6. summarize_ladder：-mr1 根和阶梯根的跨根配对 ----------

ARM_TF = {1.: .71, 2.: .80, 4.: .92, 8.: .97}         # gain 29/20/8/3 → 15.0 点
ARM_NC = {1.: .75, 2.: .85, 4.: .95, 8.: .99}         # gain 25/15/5/1 → 11.5 点
BASE_NC = {1.: .78, 2.: .88, 4.: .96, 8.: .99}        # gain 22/12/4/1 → 9.75 点


def _with_init(folder, sha, *, variant, prereg_extra=None):
    """补上跨根配对要核的东西（Codex MRES1 P2-2）：预登记摘要、初值摘要、冻结缓存身份和 preregistration.json（变体按任务写）。"""
    job = folder/"run"/"job"
    prereg = dict(query_sequence_sha256="train-A", consumer_sha256=dict(a="x"), delivery_manifest_sha256="d", seed=1703,
                  variant=variant, **(prereg_extra or {}))
    report = json.loads((job/"report.json").read_text())
    report.update(registration_sha256=json.dumps(prereg, sort_keys=True), initial_model_sha256=sha, preflight=dict(cache_identity="C"))
    (job/"report.json").write_text(json.dumps(report))
    (job/"preregistration.json").write_text(json.dumps(prereg))


@pytest.fixture
def small_ladder(monkeypatch):
    import test_ladder_score as t
    monkeypatch.setattr(t.ladder, "LADDER_BUDGET", dict(n=t.N, updates=20000))


def ladder_pair(tmp_path, *, arm_identity=None, init=None, with_base=True, base_nc=True, prereg_extra=None,
                base_suffix="", arm_suffix="", updates=20000, arm_updates=None):
    """SCHED-fix1：base_suffix / arm_suffix 接在阶梯根和 -mr1 根后面（如 -u60000），updates / arm_updates 是两边任务的步数预算。"""
    import test_ladder_score as t
    arm_updates = arm_updates or updates
    base = t.ladder_root(tmp_path, full=t.FULL, tf=t.TF, label=t.LABEL+base_suffix, updates=updates) if with_base else None
    seed = tmp_path/(t.LABEL+base_suffix)/"van_der_pol"/"seed1703"
    if with_base:
        if base_nc:
            t.write_job(seed/"po_jepa_no_consistency", "po_jepa_no_consistency", t.ratio_distance(BASE_NC), updates=updates)
        for c in ("po_jepa_full", "matched_transformer", "po_jepa_no_consistency")[:3 if base_nc else 2]:
            _with_init(seed/c, f"init-{c}", variant=t.VARIANT)
    arm_variant = dict(t.VARIANT, multires_jepa="1")
    arm = tmp_path/(t.LABEL+"-mr1"+arm_suffix)
    aseed = arm/"van_der_pol"/"seed1703"
    t.write_job(aseed/"identity", "identity", arm_identity or t.identity_distance, variant=arm_variant, updates=arm_updates)
    for c, ratios in (("matched_transformer", ARM_TF), ("po_jepa_no_consistency", ARM_NC)):
        t.write_job(aseed/c, c, t.ratio_distance(ratios), variant=arm_variant, updates=arm_updates)
        _with_init(aseed/c, (init or {}).get(c, f"init-{c}"), variant=arm_variant, prereg_extra=(prereg_extra or {}).get(c))
    return t, base, arm


def test_ladder_cross_root_pairs(tmp_path, small_ladder):
    t, base, arm = ladder_pair(tmp_path)
    s = t.ladder.summarize([base, arm])
    assert s["problems"] == [] and s["missing"] == []
    pairs = {(x["a"], x["b"]): x for x in s["arm_comparisons"]}
    assert list(pairs) == [("po_jepa_full", "matched_transformer-mr1"), ("po_jepa_full", "po_jepa_no_consistency-mr1"),
                           ("matched_transformer-mr1", "matched_transformer"), ("po_jepa_no_consistency-mr1", "po_jepa_no_consistency")]
    full, tf = 100*(.30+.20+.10+.05)/4, 100*(.28+.19+.09+.04)/4
    arm_tf, arm_nc, base_nc = 100*(.29+.20+.08+.03)/4, 100*(.25+.15+.05+.01)/4, 100*(.22+.12+.04+.01)/4
    for (a, b), d in ((("po_jepa_full", "matched_transformer-mr1"), full-arm_tf), (("po_jepa_full", "po_jepa_no_consistency-mr1"), full-arm_nc),
                      (("matched_transformer-mr1", "matched_transformer"), arm_tf-tf),
                      (("po_jepa_no_consistency-mr1", "po_jepa_no_consistency"), arm_nc-base_nc)):
        assert pairs[(a, b)]["difference"] == pytest.approx(d, abs=1e-9)
        assert pairs[(a, b)]["rollout_difference"] == pytest.approx(d, abs=1e-9)        # 夹具的滚动距离 = 直接距离
    x = pairs[("po_jepa_full", "po_jepa_no_consistency-mr1")]
    assert x["difference_by_duration"]["1"] == pytest.approx(5.0) and x["call"] == "po_jepa_full higher"
    assert pairs[("po_jepa_full", "matched_transformer-mr1")]["call"] == "not distinguishable"
    assert x["base_root"] == t.LABEL and x["arm_root"] == t.LABEL+"-mr1" and x["scene"] == "van_der_pol" and x["seed"] == 1703
    # -mr1 根自己的分数照出，且根内没有 full，根内比较为空
    arm_res = [r for r in s["results"] if r["label"].endswith("-mr1")][0]
    assert set(arm_res["scenes"]["van_der_pol"]["cells"]["1703"]) == {"matched_transformer", "po_jepa_no_consistency"}
    assert arm_res["scenes"]["van_der_pol"]["comparisons"] == []
    md = t.ladder.markdown(s)
    assert "多分辨率对照臂的跨根配对" in md and "matched_transformer-mr1" in md
    # 没有 -mr1 根时不出这个键（阶梯原来的输出逐键不变）
    assert "arm_comparisons" not in t.ladder.summarize([base])


def test_ladder_cross_root_pairs_refusals(tmp_path, small_ladder):
    import test_ladder_score as t
    t1, base, arm = ladder_pair(tmp_path/"a", arm_identity=lambda q: t.identity_distance(q)*1.001)
    s = t1.ladder.summarize([base, arm])
    assert s["arm_comparisons"] == [] and any("identity 有" in p and "不出跨根配对" in p for p in s["problems"])
    _, base, arm = ladder_pair(tmp_path/"b", init=dict(matched_transformer="other"))
    s = t.ladder.summarize([base, arm])
    assert [(x["a"], x["b"]) for x in s["arm_comparisons"]] == [
        ("po_jepa_full", "matched_transformer-mr1"), ("po_jepa_full", "po_jepa_no_consistency-mr1"),
        ("po_jepa_no_consistency-mr1", "po_jepa_no_consistency")]
    assert any("matched_transformer-mr1 − matched_transformer 不出差值和胜负" in p and "初值和 matched_transformer 不同" in p
               for p in s["problems"])
    # Codex MRES1 P2-2：训练预登记除 multires_jepa 外还有别的不同（这里 TF 臂的早停）：涉及 TF 臂的两对都不出，其余两对照出
    _, base, arm = ladder_pair(tmp_path/"g", prereg_extra=dict(matched_transformer=dict(early_stopping="other")))
    s = t.ladder.summarize([base, arm])
    assert [(x["a"], x["b"]) for x in s["arm_comparisons"]] == [
        ("po_jepa_full", "po_jepa_no_consistency-mr1"), ("po_jepa_no_consistency-mr1", "po_jepa_no_consistency")]
    assert sum("训练不可比" in p and "early_stopping" in p for p in s["problems"]) == 2
    # 同一条件两边初值摘要都缺（空串）：核不了，不出这一对；不同条件的一对不要求初值
    _, base, arm = ladder_pair(tmp_path/"h", init=dict(po_jepa_no_consistency=""))
    s = t.ladder.summarize([base, arm])
    assert ("po_jepa_no_consistency-mr1", "po_jepa_no_consistency") not in {(x["a"], x["b"]) for x in s["arm_comparisons"]}
    assert ("po_jepa_full", "po_jepa_no_consistency-mr1") in {(x["a"], x["b"]) for x in s["arm_comparisons"]}
    assert any("缺初值摘要" in p for p in s["problems"])
    _, _, arm = ladder_pair(tmp_path/"c", with_base=False)
    s = t.ladder.summarize([arm])
    assert s["arm_comparisons"] == [] and any("找不到同档阶梯的结果根" in p for p in s["problems"])
    # 臂的任务放进阶梯根（变体和根名不符）不进主分数
    _, base, _ = ladder_pair(tmp_path/"d")
    t.write_job(tmp_path/"e"/t.LABEL/"van_der_pol"/"seed1703"/"identity", "identity", t.identity_distance,
                variant=dict(t.VARIANT, multires_jepa="1"))
    assert any("和结果根" in p for p in t.ladder.summarize([tmp_path/"e"/t.LABEL])["problems"])
    # 阶梯根没有无一致性对照（3m 档就是这样）：臂 − 阶梯这一对报缺，其余三对照出
    _, base, arm = ladder_pair(tmp_path/"f", base_nc=False)
    s = t.ladder.summarize([base, arm])
    assert [(x["a"], x["b"]) for x in s["arm_comparisons"]] == [
        ("po_jepa_full", "matched_transformer-mr1"), ("po_jepa_full", "po_jepa_no_consistency-mr1"),
        ("matched_transformer-mr1", "matched_transformer")]
    assert any("缺 po_jepa_no_consistency，po_jepa_no_consistency-mr1 − po_jepa_no_consistency 不出" in p for p in s["problems"])


# ---------- 7. summarize_v7：跨组配对（按网格、滚动、兼容性） ----------

GRID_QUERIES = [dict(kind="point", trajectory_id=tr, start_tick=0, duration_cycles=1.0, grid_size=g, stratum=None)
                for tr in range(3) for g in (16, 12, 8)]


def fake_job(root, condition, errors, *, variant, prereg_extra=None, init=None, cache="c0", registration="old", seed=1703):
    """run.py 的任务目录：三条轨迹 × 网格 16/12/8 的单点，16×16 另有滚动。errors[g] = 三条轨迹上的距离。"""
    folder = root/f"seed{seed}"/condition/"run"/"job"
    rows = folder/"evaluation"/condition/"rows"
    rows.mkdir(parents=True)
    job = dict(condition=condition, dataset="double_well-2000", seed=seed, updates=20000, variant=variant)
    prereg = dict(query_sequence_sha256="q", dataset="double_well-2000", variant=variant, consumer_sha256={"a.py": registration},
                  delivery_manifest_sha256=registration, **(prereg_extra or {}))
    (folder/"job.json").write_text(json.dumps(job))
    (folder/"COMPLETE.json").write_text("{}")
    (folder/"preregistration.json").write_text(json.dumps(prereg))
    (folder/"report.json").write_text(json.dumps(dict(
        registration_sha256=f"reg-{json.dumps(prereg, sort_keys=True)}", initial_model_sha256=f"init-{condition}" if init is None else init,
        preflight=dict(cache_identity=dict(encode_report_sha256=cache)), best=dict(step=1), training=dict(completed_updates=10))))
    if init is False:                            # 初值字段整个不写（Codex MRES1-fix1：缺键和空串是两条路径）
        report = json.loads((folder/"report.json").read_text())
        del report["initial_model_sha256"]
        (folder/"report.json").write_text(json.dumps(report))
    (folder/"evaluation"/condition/"registration.json").write_text(json.dumps(dict(queries=GRID_QUERIES, sources={"e.py": registration})))
    for i, q in enumerate(GRID_QUERIES):
        e = errors[q["grid_size"]][q["trajectory_id"]]
        values = dict(future_jepa_distance=e, delta_act=0.0, tcd_normalized=0.0)
        if q["grid_size"] == 16:
            values["rollout_future_jepa_distance"] = 2*e
        (rows/f"{i:05d}.json").write_text(json.dumps(dict(query=q, status="ok", values=values,
            source=dict(actual_manifest_sha256=f"m{q['trajectory_id']}"), donor=dict(manifest_sha256=f"d{i}"))))
    return folder


def errors(a16, a12, a8):
    return {16: [a16]*3, 12: [a12]*3, 8: [a8]*3}


ARM_VARIANT = dict(LADDER_VARIANT, multires_jepa="1")


def v7_tables(tmp_path, monkeypatch, name, *, arm_kw=None, separate=True, base_conditions=None, local_ladder=(), baseline_too=False,
              local_ladder_results=()):
    ladder_root = tmp_path/"results"/"ladder"
    arm_root = (tmp_path/"arm") if separate else (tmp_path/"results"/"arm")
    for c, e, *kw in (base_conditions or (("po_jepa_full", errors(.5, .6, .3)), ("matched_transformer", errors(.6, .9, .9)),
                                          ("po_jepa_no_consistency", errors(.55, .8, .8)))):
        fake_job(ladder_root, c, e, variant=LADDER_VARIANT, **(kw[0] if kw else {}))
    for c, e in local_ladder:                     # --results 里另一份阶梯任务（另一个目录）
        fake_job(arm_root/"ladder-copy", c, e, variant=LADDER_VARIANT)
    for c, e in local_ladder_results:             # 和阶梯同一个 --results 下的另一份阶梯任务（另一个目录）
        fake_job(tmp_path/"results"/"ladder-copy", c, e, variant=LADDER_VARIANT)
    for c, e in (("matched_transformer", errors(.62, .7, .4)), ("po_jepa_no_consistency", errors(.56, .65, .35))):
        fake_job(arm_root, c, e, variant=ARM_VARIANT, registration="new", **(arm_kw or {}).get(c, {}))
    summary = load_module(TOOLS/"summarize_v7.py", name)
    out = tmp_path/"summary"
    argv = ["summarize_v7.py", "--results", str(arm_root if separate else tmp_path/"results"), "--output", str(out)]
    if separate or baseline_too:
        argv += ["--baseline-results", str(ladder_root)]
    monkeypatch.setattr(sys, "argv", argv)
    summary.main()
    return json.loads((out/"summary.json").read_text()), (out/"SUMMARY.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("separate", [True, False])
def test_v7_cross_group_pairs_by_grid(tmp_path, monkeypatch, separate):
    s, md = v7_tables(tmp_path, monkeypatch, f"summarize_v7_mres_{separate}", separate=separate)
    arm = s["multires_arm"]
    across = {r["comparison"]: r for r in arm["across_seeds"]}
    assert set(across) == {"po_jepa_full − matched_transformer~mr1", "po_jepa_full − po_jepa_no_consistency~mr1",
                           "matched_transformer~mr1 − matched_transformer", "po_jepa_no_consistency~mr1 − po_jepa_no_consistency"}
    r = across["po_jepa_full − matched_transformer~mr1"]
    assert r["by_grid"]["16"] == pytest.approx(-.12) and r["by_grid"]["12"] == pytest.approx(-.1) and r["by_grid"]["8"] == pytest.approx(-.1)
    assert r["rollout"] == pytest.approx(2*(.5-.62)) and r["seeds"] == 1 and r["seeds_minuend_better"] == 1
    assert across["matched_transformer~mr1 − matched_transformer"]["by_grid"]["12"] == pytest.approx(-.2)
    assert across["po_jepa_no_consistency~mr1 − po_jepa_no_consistency"]["by_grid"]["8"] == pytest.approx(-.45)
    assert all(c["compatibility"]["status"] == "compatible" and c["complete"] for c in arm["comparisons"])
    assert all(c["dataset"] == "double_well-2000~dyadic~K16c~invb~be~paint~s1m" for c in arm["comparisons"])
    assert "多分辨率对照臂（MRES）" in md and "po_jepa_full − matched_transformer~mr1" in md
    # 臂那组只要求 TF、无一致性对照、identity；不因为没有 full 报缺失
    arm_label = "double_well-2000~dyadic~K16c~invb~be~paint~s1m~mr1"
    assert {m["condition"] for m in s["missing"] if m["dataset"] == arm_label} == {"identity"}
    assert not any("找不到同档阶梯" in p["problem"] for p in s["problems"])
    if separate:      # 阶梯的任务只用来配对，不进主表
        assert {r["dataset"] for r in s["table"]} == {arm_label}


def test_v7_cross_group_refusals(tmp_path, monkeypatch):
    # 预登记里变体多出 multires_jepa 以外的不同、或别的键不同：不进平均
    s, md = v7_tables(tmp_path/"a", monkeypatch, "summarize_v7_mres_bad",
                      arm_kw=dict(matched_transformer=dict(prereg_extra=dict(early_stopping="other"))))
    bad = [c for c in s["multires_arm"]["comparisons"] if "matched_transformer~mr1" in (c["minuend"], c["reference"])]
    assert bad and all(c["compatibility"]["status"] == "incompatible" for c in bad)
    assert any("预登记不同：early_stopping" in r for r in bad[0]["compatibility"]["reasons"])
    assert "po_jepa_full − matched_transformer~mr1" not in {r["comparison"] for r in s["multires_arm"]["across_seeds"]}
    # 同一条件的一对初始权重不同：不进平均
    s, _ = v7_tables(tmp_path/"b", monkeypatch, "summarize_v7_mres_init", arm_kw=dict(po_jepa_no_consistency=dict(init="x")))
    pair = [c for c in s["multires_arm"]["comparisons"] if c["minuend"] == "po_jepa_no_consistency~mr1"][0]
    assert pair["compatibility"]["status"] == "incompatible" and any("初始权重" in r for r in pair["compatibility"]["reasons"])
    full_pair = [c for c in s["multires_arm"]["comparisons"] if c["reference"] == "po_jepa_no_consistency~mr1"][0]
    assert full_pair["compatibility"]["status"] == "compatible"        # full − 臂不要求初始权重相同
    # 冻结缓存不同：不进平均
    s, _ = v7_tables(tmp_path/"c", monkeypatch, "summarize_v7_mres_cache", arm_kw=dict(matched_transformer=dict(cache="c1")))
    assert any("冻结缓存身份不同" in r for c in s["multires_arm"]["comparisons"] for r in c["compatibility"]["reasons"])
    # 没给阶梯：报找不到
    arm_root = tmp_path/"d"/"arm"
    fake_job(arm_root, "matched_transformer", errors(.6, .7, .4), variant=ARM_VARIANT)
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_mres_nobase")
    monkeypatch.setattr(sys, "argv", ["summarize_v7.py", "--results", str(arm_root), "--output", str(tmp_path/"d"/"out")])
    summary.main()
    s = json.loads((tmp_path/"d"/"out"/"summary.json").read_text())
    assert s["multires_arm"]["comparisons"] == [] and any("找不到同档阶梯" in p["problem"] for p in s["problems"])
    # Codex MRES1 P2-1：同一条件两边初值摘要都缺（空串 → 两边都写 None 或空）：不当成相同，判 unverified，不进平均
    s, _ = v7_tables(tmp_path/"f", monkeypatch, "summarize_v7_mres_noinit", arm_kw=dict(matched_transformer=dict(init="")),
                     base_conditions=(("po_jepa_full", errors(.5, .6, .3)), ("matched_transformer", errors(.6, .9, .9), dict(init="")),
                                      ("po_jepa_no_consistency", errors(.55, .8, .8))))
    pair = [c for c in s["multires_arm"]["comparisons"] if c["minuend"] == "matched_transformer~mr1"][0]
    assert pair["compatibility"]["status"] == "unverified" and any("缺初始权重 SHA" in r for r in pair["compatibility"]["reasons"])
    assert "matched_transformer~mr1 − matched_transformer" not in {r["comparison"] for r in s["multires_arm"]["across_seeds"]}
    assert len(s["multires_arm"]["across_seeds"]) == 3
    # Codex MRES1 P2-3：--results 里另有一份只含 TF 的阶梯组，不遮住 --baseline-results 的 full、无一致性；同一条件两份不同任务就报歧义
    s, _ = v7_tables(tmp_path/"g", monkeypatch, "summarize_v7_mres_partial", local_ladder=(("matched_transformer", errors(.6, .9, .9)),))
    assert {r["comparison"] for r in s["multires_arm"]["across_seeds"]} == {
        "po_jepa_full − matched_transformer~mr1", "po_jepa_full − po_jepa_no_consistency~mr1", "po_jepa_no_consistency~mr1 − po_jepa_no_consistency"}
    assert any("同档阶梯的 matched_transformer 有 2 份任务" in p["problem"] for p in s["problems"])
    # 同一个阶梯根既在 --results 又在 --baseline-results：同一个任务只算一次，四对照出
    s, _ = v7_tables(tmp_path/"h", monkeypatch, "summarize_v7_mres_twice", separate=False, baseline_too=True)
    assert len(s["multires_arm"]["across_seeds"]) == 4 and not any("份任务" in p["problem"] for p in s["problems"])
    # Codex MRES1-fix1 P2：阶梯和臂放在同一个 --results 里，同档 TF 有两份不同目录的任务：TF 那两对既不逐种子出、也不进平均，
    # 结果不随目录顺序变
    s, _ = v7_tables(tmp_path/"i", monkeypatch, "summarize_v7_mres_localdup", separate=False,
                     local_ladder_results=(("matched_transformer", errors(.9, .9, .9)),))
    assert {r["comparison"] for r in s["multires_arm"]["across_seeds"]} == {"po_jepa_full − matched_transformer~mr1",
        "po_jepa_full − po_jepa_no_consistency~mr1", "po_jepa_no_consistency~mr1 − po_jepa_no_consistency"}
    assert not [c for c in s["multires_arm"]["comparisons"] if "matched_transformer" in (c["minuend"], c["reference"])]   # 阶梯 TF 不配
    assert any("同档阶梯的 matched_transformer 有 2 份任务" in p["problem"] for p in s["problems"])
    # 混放、两边无一致性的初值字段整个缺：不崩，主流程报“核不了”，跨组那一对判 unverified
    s, _ = v7_tables(tmp_path/"j", monkeypatch, "summarize_v7_mres_nokey", separate=False,
                     arm_kw=dict(po_jepa_no_consistency=dict(init=False)),
                     base_conditions=(("po_jepa_full", errors(.5, .6, .3)), ("matched_transformer", errors(.6, .9, .9)),
                                      ("po_jepa_no_consistency", errors(.55, .8, .8), dict(init=False))))
    pair = [c for c in s["multires_arm"]["comparisons"] if c["minuend"] == "po_jepa_no_consistency~mr1"][0]
    assert pair["compatibility"]["status"] == "unverified"
    assert any("缺初始权重摘要，初值核不了" in p["problem"] for p in s["problems"])
    # 阶梯没有无一致性对照（3m 档）：这一对报缺，其余照出
    s, _ = v7_tables(tmp_path/"e", monkeypatch, "summarize_v7_mres_nonc",
                     base_conditions=(("po_jepa_full", errors(.5, .6, .3)), ("matched_transformer", errors(.6, .9, .9))))
    assert {r["comparison"] for r in s["multires_arm"]["across_seeds"]} == {
        "po_jepa_full − matched_transformer~mr1", "po_jepa_full − po_jepa_no_consistency~mr1", "matched_transformer~mr1 − matched_transformer"}
    assert any("缺 po_jepa_no_consistency，po_jepa_no_consistency~mr1 − po_jepa_no_consistency 不出" in p["problem"] for p in s["problems"])


def test_v7_without_arms_has_no_new_key(tmp_path, monkeypatch):
    root = tmp_path/"results"
    for c, e in (("po_jepa_full", errors(.5, .6, .3)), ("matched_transformer", errors(.6, .9, .9))):
        fake_job(root, c, e, variant=LADDER_VARIANT)
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_mres_none")
    monkeypatch.setattr(sys, "argv", ["summarize_v7.py", "--results", str(root), "--output", str(tmp_path/"out")])
    summary.main()
    s = json.loads((tmp_path/"out"/"summary.json").read_text())
    assert "multires_arm" not in s
    assert summary.compatibility.__defaults__ == ((),)


# ---------- 8. 入口、任务表 ----------

def runs_of(lines):
    return [shlex.split(l) for l in lines if l.startswith("python run.py ")]


def test_run_py_passes_and_checks_the_flag(monkeypatch, tmp_path):
    import subprocess
    run = load_module(ROOT/"run.py", "run_mres")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "20000",
              "--device", "cpu", "--temporal-partition", "dyadic", "--complement", "shared", "--readout-inverse", "b",
              "--bounded-expansion", "be", "--scale", "1m"]
    out = iter(tmp_path/f"o{i}" for i in range(100))
    for condition in ("po_jepa_no_consistency", "matched_transformer", "identity"):
        assert run.main(["run", *common, "--condition", condition, "--multires-jepa", "1", "--output", str(next(out))]) == 0
        assert seen[-1]["PO_JEPA_MULTIRES_JEPA"] == "1"
    for command in (["resume", "--condition", "matched_transformer", "--resume-from", str(tmp_path/"old")],
                    ["evaluate", "--condition", "po_jepa_no_consistency", "--training-run", str(tmp_path/"old")]):
        assert run.main([*command, *common, "--multires-jepa", "1", "--output", str(next(out))]) == 0
    assert run.main(["calibrate", *common, "--multires-jepa", "0", "--output", str(next(out))]) == 0
    assert run.main(["run", *common, "--condition", "po_jepa_full", "--output", str(next(out))]) == 0
    assert "PO_JEPA_MULTIRES_JEPA" not in seen[-1]
    n = len(seen)
    no_scale = [x for x in common if x not in ("--scale", "1m")]
    for argv in (["calibrate", *common, "--multires-jepa", "1"],
                 ["check", *common, "--multires-jepa", "1"],
                 ["calibrate-addon", *common, "--multires-jepa", "1"],
                 ["equal-step", *common, "--condition", "po_jepa_no_consistency", "--training-run", str(tmp_path),
                  "--limit-run", str(tmp_path), "--multires-jepa", "1"],
                 ["run", *common, "--condition", "po_jepa_full", "--multires-jepa", "1"],
                 ["run", *common, "--condition", "painter_only", "--multires-jepa", "1"],
                 ["evaluate", *common, "--condition", "identity", "--training-run", str(tmp_path), "--multires-jepa", "1"],
                 ["run", *no_scale, "--condition", "matched_transformer", "--multires-jepa", "1"],     # 不带 --scale
                 ["run", *common, "--condition", "matched_transformer", "--multires-jepa", "2"],
                 # Codex MRES1 P3：外层和 checks.v7_variant 一样只接现结构，也不和 CNORM 的均衡分母、补空间特征值 unit 同开
                 ["run", *common, "--condition", "po_jepa_no_consistency", "--multires-jepa", "1", "--structure", "lf"],
                 ["run", *common, "--condition", "po_jepa_no_consistency", "--multires-jepa", "1", "--structure", "lf-drive"],
                 ["run", *common, "--condition", "po_jepa_no_consistency", "--multires-jepa", "1", "--consistency-normalization", "balanced"],
                 ["run", *common, "--condition", "po_jepa_no_consistency", "--multires-jepa", "1", "--complement-eigenvalue", "unit"]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(next(out))])
    assert len(seen) == n
    # 残留的环境变量：没写 --multires-jepa 的旧任务行不收；写了不同的值报错
    monkeypatch.setenv("PO_JEPA_MULTIRES_JEPA", "1")
    for argv in (["run", *common, "--condition", "matched_transformer"],
                 ["run", *common, "--condition", "matched_transformer", "--multires-jepa", "0"], ["calibrate", *common]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(next(out))])
    assert run.main(["run", *common, "--condition", "matched_transformer", "--multires-jepa", "1", "--output", str(next(out))]) == 0


def test_job_file_is_the_ladder_plus_the_switch(tmp_path):
    lines = jobs.job_lines("scale-multires", scales=("1m", "3m"))
    python = [l for l in lines if l.startswith("python ")]
    runs = runs_of(lines)
    assert len(python) == 10 and sum(a[2] == "run" and arg(a, "--multires-jepa") == "1" for a in runs) == 6
    assert not any(a[2] in ("calibrate", "check") for a in runs)
    sections = [l.split()[2] for l in lines if l.startswith("# =====")]
    assert sections == ["S3m-MR", "S3m-MRE", "S1m-MR", "S1m-MRE"]
    for tier in ("3m", "1m"):
        ladder = {arg(a, "--condition"): a for a in runs_of(jobs.job_lines("scale-ladder", scales=(tier,), scenes=("double_well",)))
                  if a[2] == "run"}
        mine = [a for a in runs if arg(a, "--scale") == tier]
        assert [arg(a, "--condition") for a in mine] == ["matched_transformer", "po_jepa_no_consistency", "identity"]
        root = jobs.scale_multires_root(tier)
        for a in mine:          # 和同档阶梯行只差末尾的 --multires-jepa 1、输出目录（阶梯根 → -mr1 根）；3m 阶梯没有无一致性对照，拿 TF 行换条件比
            base = ladder.get(arg(a, "--condition")) or [x.replace("matched_transformer", "po_jepa_no_consistency")
                                                          for x in ladder["matched_transformer"]]
            assert a.count("--multires-jepa") == 1 and arg(a, "--multires-jepa") == "1"
            i = a.index("--multires-jepa")
            assert a[i-2:i] == ["--scale", tier]                    # 紧跟在阶梯的开关后面
            assert a[:i]+a[i+2:] == [x.replace(jobs.scale_root(tier)+"/", root+"/") for x in base]
            assert arg(a, "--output").startswith(root+"/") and arg(a, "--features-root") == "../../features-v7/double_well-2000"
        summaries = [l for l in lines if l.startswith("python tools/") and f"-s{tier}-mr1 " in l+" "]
        assert summaries == [
            f"python tools/summarize_v7.py --results {root} --baseline-results {jobs.scale_root(tier)} --output {root}/summary-double_well",
            f"python tools/summarize_ladder.py --results {jobs.scale_root(tier)} --results {root} --output {root}/score-double_well"]
    assert jobs.scale_multires_root("1m") == "../../results-scale-ladder/dyadic-invb-K16c-be-paint-s1m-mr1"
    assert len(runs_of(jobs.job_lines("scale-multires", scales=("1m",), scenes=("van_der_pol", "double_well"), seeds=(1703, 1704)))) == 2*2*2+2
    for kwargs in (dict(scales=("10m",)), dict(scales=()), dict(scales=("1m", "1m")), dict(scales=("1m",), scenes=("pendulum",)),
                   dict(scales=("1m",), betas=("1",)),
                   dict(scales=None)):
        with pytest.raises(ValueError):
            jobs.job_lines("scale-multires", **kwargs)
    path = tmp_path/"jobs.txt"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    run_jobs = load_module(TOOLS/"run_jobs.py", "run_jobs_mres")
    assert [s["name"] for s in run_jobs.parse_sections(path)] == sections
    jobs.main(["--stage", "scale-multires", "--scales", "1m"])


def test_job_lines_are_accepted_by_run_py_and_refuse_a_polluted_environment(tmp_path, monkeypatch):
    entry = load_module(ROOT/"run.py", "mres_run_py")
    seen = []
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    for argv in runs_of(jobs.job_lines("scale-multires", scales=jobs.SCALE_MULTIRES["tiers"], scenes=jobs.SCALE_SCENES)):
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, argv
        assert seen[-1]["PO_JEPA_MULTIRES_JEPA"] == "1" and seen[-1]["PO_JEPA_SCALE"] == arg(argv, "--scale")
        monkeypatch.setenv("PO_JEPA_MULTIRES_JEPA", "0")
        with pytest.raises(SystemExit) as error:
            entry.main(argv[2:])
        assert error.value.code == 2
    for argv in runs_of(jobs.job_lines("scale-ladder", scales=("1m",))):   # 阶梯原来的行：残留的开关拦下
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("PO_JEPA_MULTIRES_JEPA", "1")
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        with pytest.raises(SystemExit):
            entry.main(argv[2:])


def test_droid_loss_config_is_untouched_by_the_switch(monkeypatch):
    """DROID 用自己的 LossConfig（不读 checks.load_protocol），残留的开关不改它的目标式。"""
    from po_jepa.droid.config import load_config
    main_structure(monkeypatch, "1m")
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.MULTIRES_ENV, "1")
    config_ = load_config(ROOT/"configs"/"droid"/"pilot.yaml")
    assert config_.loss_config(time_weight=0., space_weight=0.).multires_weight == 0.


# ---------- SCHED-fix1（Codex SCHED1 P2）：长日程（-u 后缀）的臂只和同预算、同数据量的阶梯根配对 ----------

PAIRS = [("po_jepa_full", "matched_transformer-mr1"), ("po_jepa_full", "po_jepa_no_consistency-mr1"),
         ("matched_transformer-mr1", "matched_transformer"), ("po_jepa_no_consistency-mr1", "po_jepa_no_consistency")]


@pytest.mark.parametrize("updates", [40000, 60000])
def test_ladder_cross_root_pairs_same_long_budget(tmp_path, small_ladder, updates):
    t, base, arm = ladder_pair(tmp_path, base_suffix=f"-u{updates}", arm_suffix=f"-u{updates}", updates=updates)
    other = t.ladder_root(tmp_path, full=t.FULL, tf=t.TF)          # 同档 20000 的阶梯根一起给：不能配到它
    s = t.ladder.summarize([other, base, arm])
    assert s["problems"] == [] and s["missing"] == []
    assert [(x["a"], x["b"]) for x in s["arm_comparisons"]] == PAIRS
    assert {(x["base_root"], x["arm_root"]) for x in s["arm_comparisons"]} == {(t.LABEL+f"-u{updates}", t.LABEL+f"-mr1-u{updates}")}
    full, arm_tf = 100*(.30+.20+.10+.05)/4, 100*(.29+.20+.08+.03)/4
    assert s["arm_comparisons"][0]["difference"] == pytest.approx(full-arm_tf, abs=1e-9)


@pytest.mark.parametrize("base_suffix,updates,arm_suffix,arm_updates", [
    ("", 20000, "-u40000", 40000),            # 臂 40000、阶梯 20000（无后缀）
    ("-u60000", 60000, "-u40000", 40000),     # 两个长预算不同
    ("-u40000", 40000, "", 20000),            # 臂 20000、阶梯 40000
])
def test_ladder_cross_root_pairs_refuse_other_budget(tmp_path, small_ladder, base_suffix, updates, arm_suffix, arm_updates):
    t, base, arm = ladder_pair(tmp_path, base_suffix=base_suffix, arm_suffix=arm_suffix, updates=updates, arm_updates=arm_updates)
    s = t.ladder.summarize([base, arm])
    assert s["arm_comparisons"] == [] and any("找不到同档阶梯的结果根" in p and f"{arm_updates} 步" in p for p in s["problems"])
    assert all(r["scenes"]["van_der_pol"]["cells"] for r in s["results"])        # 两个根各自的分数照出


def test_ladder_cross_root_pairs_refuse_invalid_suffix_and_other_data_amount(tmp_path, small_ladder):
    t, base, arm = ladder_pair(tmp_path/"a", arm_suffix="-u20000")       # 非法后缀：臂整个不出分数，也不配到无后缀的 20000 根
    s = t.ladder.summarize([base, arm])
    assert s["arm_comparisons"] == [] and any("步数后缀 -u20000" in p for p in s["problems"])
    t, base, arm = ladder_pair(tmp_path/"b", base_suffix="-n200-u40000", arm_suffix="-u40000", updates=40000)
    s = t.ladder.summarize([base, arm])                                   # 同预算、数据量不同（-n200 和阶梯条数）：不配对
    assert s["arm_comparisons"] == [] and any("找不到同档阶梯的结果根" in p for p in s["problems"])

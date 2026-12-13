"""CNORM（2026-12-13，docs/segments/CNORM.md）：一致性目标的两个开关。

一 λ 取另一档（--consistency-weights-from）：λ_t、λ_s 读同一变体在另一档的标定文件，σ_z 读本档的；不进标定文件名。
二 均衡分母（--consistency-normalization balanced）：时间项分母 c(Π)² + ε → c₁(Π)² + ε，c₁(Π) = Σ_{i≥2} min(t_{i−1}, τ_i)
   （2^k 等分时 T(1 − 2^{−k})，二等分时 min(τ, σ)）；空间项分母 τ² + ε → 1。分子 δ 不变。进标定文件名 ~cnbal，要重新标定。

关时：变体 dict、协议、标定文件名、损失快照、损失数值都和以前逐位相同。
"""
from dataclasses import replace
from fractions import Fraction
import os
from pathlib import Path
import subprocess

import pytest
import torch
import yaml

from po_jepa import datasets, losses
from po_jepa.geometry import regular_grid
from po_jepa.runtime import checks, training, workflow

from test_inv_readout_inverse import ENVS, ROOT, TOOLS, load_module
from test_s28b_dyadic_zero_init import config, make_batch, make_model


def raw(b, n=16, e=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, n, e, generator=g).float()


def scales(b):
    return torch.linspace(.5, 2., b, dtype=torch.float64)


# ---------- 1. 分母公式 ----------

def temporal(tau, sigma, seed=0):
    b = len(tau)
    direct, intermediate, composed = raw(b, seed=seed), raw(b, seed=seed+1), raw(b, seed=seed+2)
    return losses.TemporalPredictions(direct, intermediate, composed, direct-composed, torch.tensor(tau, dtype=torch.float64),
                                      torch.tensor(sigma, dtype=torch.float64), scales(b))


def numerator(predictions, first, second, cfg):
    d64 = losses._consistency_difference(first, second, predictions.difference, cfg, predictions.input_scale)
    return losses._consistency_reduce(d64, cfg)


def test_bisection_denominator_is_min_of_the_two_halves():
    tau, sigma = [.5, 1., .25, 3.], [.5, 2., 4., 1.]
    p = temporal(tau, sigma)
    lemma, balanced = config(), config(consistency_normalization="balanced")
    num = numerator(p, p.direct, p.composed, lemma)
    t, s = p.tau, p.sigma
    assert torch.equal(losses.temporal_consistency_loss(p, config=lemma).per_sample, num/((t*s).square()+1e-8))
    assert torch.equal(losses.temporal_consistency_loss(p, config=balanced).per_sample, num/(torch.minimum(t, s).square()+1e-8))
    # 分子两种相同：比值就是分母之比
    ratio = losses.temporal_consistency_loss(p, config=balanced).per_sample/losses.temporal_consistency_loss(p, config=lemma).per_sample
    assert torch.allclose(ratio, ((t*s).square()+1e-8)/(torch.minimum(t, s).square()+1e-8), rtol=1e-12)


def brute_force_first_order(total, k):
    """c₁(Π) = Σ_{i≥2} min(t_{i−1}, τ_i)，按 2^k 等分逐项用分数精确求和。"""
    n, h = 2**k, Fraction(total)/2**k
    return sum(min(h*(i-1), h) for i in range(2, n+1))


def brute_force_lemma(total, k):
    n, h = 2**k, Fraction(total)/2**k
    return sum(h*(i-1)*h for i in range(2, n+1))


@pytest.mark.parametrize("total", [1., 2., 4., 8., 12.])
def test_first_order_coefficient_matches_its_definition(total):
    for k in losses.dyadic_level_options(total):
        levels, duration = torch.tensor([k]), torch.tensor([total], dtype=torch.float64)
        assert losses.dyadic_first_order_coefficient(duration, levels).item() == float(brute_force_first_order(total, k))
        assert losses.dyadic_coefficient(duration, levels).item() == float(brute_force_lemma(total, k))
        assert float(brute_force_first_order(total, k)) == total*(1-2.**-k)


def partition(durations, levels, seed=0):
    b = len(durations)
    direct, composed = raw(b, seed=seed), raw(b, seed=seed+5)
    return losses.PartitionPredictions(direct, composed, direct-composed, torch.tensor(durations, dtype=torch.float64),
                                       torch.tensor(levels, dtype=torch.int64), scales(b))


def test_dyadic_denominator_switches_to_the_first_order_coefficient():
    durations, levels = [1., 2., 4., 8., 8., 2.], [1, 3, 2, 1, 3, 2]
    p = partition(durations, levels)
    lemma, balanced = config("dyadic"), config("dyadic", consistency_normalization="balanced")
    num = numerator(p, p.direct, p.composed, lemma)
    c = losses.dyadic_coefficient(p.duration, p.levels)
    c1 = losses.dyadic_first_order_coefficient(p.duration, p.levels)
    assert torch.equal(losses.partition_consistency_loss(p, config=lemma).per_sample, num/(c.square()+1e-8))
    assert torch.equal(losses.partition_consistency_loss(p, config=balanced).per_sample, num/(c1.square()+1e-8))
    # k = 1：等分两半时 c₁ = T/2 = min(τ, σ)，和二等分 balanced 的分母相同
    one = partition([1., 2., 4., 8.], [1, 1, 1, 1])
    assert torch.equal(losses.dyadic_first_order_coefficient(one.duration, one.levels), one.duration/2)


def spatial(durations, seed=0):
    b, grid = len(durations), regular_grid(4, 4)
    restricted, coarse = raw(b, seed=seed), raw(b, seed=seed+9)
    return losses.SpatialPredictions(restricted, coarse, restricted-coarse, torch.tensor(durations, dtype=torch.float64), grid, scales(b))


def test_spatial_denominator_is_one():
    p = spatial([1., 2., 4., 8.])
    lemma, balanced = config(), config(consistency_normalization="balanced")
    num = numerator(p, p.restricted_prediction, p.coarse_prediction, lemma)
    assert torch.equal(losses.spatial_consistency_loss(p, config=lemma).per_sample, num/(p.duration.square()+1e-8))
    assert torch.equal(losses.spatial_consistency_loss(p, config=balanced).per_sample, num)


def test_balanced_moves_weight_to_long_durations():
    """同一个缺陷 δ 在各时长上：lemma 下 T = 8 的权重是 T = 1 的 1/8⁴（时间）、1/8²（空间）；balanced 下时间 1/8²、空间 1。"""
    p = partition([1., 8.], [1, 1])
    same = replace(p, direct=p.direct[:1].expand(2, -1, -1).contiguous(), composed=p.composed[:1].expand(2, -1, -1).contiguous())
    same = replace(same, difference=same.direct-same.composed, input_scale=torch.ones(2, dtype=torch.float64))
    lemma = losses.partition_consistency_loss(same, config=config("dyadic")).per_sample
    balanced = losses.partition_consistency_loss(same, config=config("dyadic", consistency_normalization="balanced")).per_sample
    assert (lemma[1]/lemma[0]).item() == pytest.approx(8.**-4, rel=1e-6)
    assert (balanced[1]/balanced[0]).item() == pytest.approx(8.**-2, rel=1e-6)
    s = spatial([1., 8.])
    s = replace(s, restricted_prediction=s.restricted_prediction[:1].expand(2, -1, -1).contiguous(),
                coarse_prediction=s.coarse_prediction[:1].expand(2, -1, -1).contiguous(), input_scale=torch.ones(2, dtype=torch.float64))
    s = replace(s, difference=s.restricted_prediction-s.coarse_prediction)
    lemma = losses.spatial_consistency_loss(s, config=config()).per_sample
    balanced = losses.spatial_consistency_loss(s, config=config(consistency_normalization="balanced")).per_sample
    assert (lemma[1]/lemma[0]).item() == pytest.approx(8.**-2, rel=1e-6) and torch.equal(balanced[0], balanced[1])


def test_config_validation():
    assert losses.LossConfig.__dataclass_fields__["consistency_normalization"].default == "lemma"
    for bad in ("Balanced", "first_order", True, None):
        with pytest.raises(ValueError):
            config(consistency_normalization=bad)
    # 默认协议里没有这个键：缺省取 lemma
    loss = {k: v for k, v in checks.load_protocol()["loss"].items()}
    assert "consistency_normalization" not in loss
    assert losses.loss_config_from_protocol(loss).consistency_normalization == "lemma"


# ---------- 2. 训练：快照、梯度、标定 ----------

def test_snapshot_carries_balanced_only_when_on():
    lemma, balanced = config("dyadic"), config("dyadic", consistency_normalization="balanced")
    assert "consistency_normalization" not in training._loss_config(lemma, "full")
    assert training._loss_config(balanced, "full")["consistency_normalization"] == "balanced"
    for label in ("no_consistency", "time_only", "space_only"):
        weights = dict(no_consistency=(0., 0.), time_only=(.5, 0.), space_only=(0., .25))[label]
        cfg = replace(balanced, time_weight=weights[0], space_weight=weights[1])
        assert training._loss_config(cfg, label)["consistency_normalization"] == "balanced"
    with pytest.raises(ValueError, match="balanced consistency normalization"):
        training._loss_config(balanced, "rollout_sup")


@pytest.fixture
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _step(cfg, seed=1703):
    model, batch = make_model(seed=seed), make_batch([1., 2., 4., 8.])
    model.train()
    optimizer = training.make_optimizer(model)
    result = training.train_step(model, optimizer, batch, loss_config=cfg, completed_steps=0, condition="full")
    return result.loss_values, torch.cat([p.detach().flatten() for p in model.parameters()])


@pytest.mark.parametrize("partition_name", ["bisection", "dyadic"])
def test_train_step_lemma_is_the_default_and_balanced_changes_only_the_consistency_terms(partition_name, one_thread):
    default = config(partition_name)
    explicit = config(partition_name, consistency_normalization="lemma")
    a, pa = _step(default)
    b, pb = _step(explicit)
    assert a == b and torch.equal(pa, pb)                                   # 显式写 lemma 和默认逐位相同
    c, pc = _step(config(partition_name, consistency_normalization="balanced"))
    assert c["jepa"] == a["jepa"]                                           # JEPA 项不受影响（同一初值、同一批）
    assert c["time"] != a["time"] and c["space"] != a["space"] and not torch.equal(pa, pc)
    # 空间项：T ≥ 1 时 1 ≤ τ² + ε，均衡分母下只会变大（时间项 T = 1 时 c₁ > c，方向不定，不断言）
    assert c["space"] > a["space"]


def test_calibration_gradients_follow_the_normalization(one_thread):
    model, batch = make_model(), make_batch([1., 2., 4., 8.])
    lemma = training.consistency_gradient_norms(model, batch, loss_config=config("dyadic"), step=0)
    balanced = training.consistency_gradient_norms(model, batch, loss_config=config("dyadic", consistency_normalization="balanced"), step=0)
    assert balanced["grad_jepa"] == lemma["grad_jepa"] and balanced["jepa"] == lemma["jepa"]
    assert balanced["grad_time"] != lemma["grad_time"] and balanced["grad_space"] != lemma["grad_space"]


# ---------- 3. 变体、协议、标定文件 ----------

@pytest.fixture
def tree(monkeypatch, tmp_path):
    """configs/train 复制到临时根目录，标定文件写在那里；数据集 DW 2000 条、20000 步、主结构。"""
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.UPDATES_ENV, "20000")
    for name, value in ((checks.PARTITION_ENV, "dyadic"), (checks.COMPLEMENT_ENV, "shared"), (checks.READOUT_INVERSE_ENV, "b"),
                        (checks.BOUNDED_EXPANSION_ENV, "be")):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(checks, "ROOT", tmp_path)
    for path in (ROOT/"configs/train").iterdir():
        (tmp_path/"configs/train").mkdir(parents=True, exist_ok=True)
        (tmp_path/"configs/train"/path.name).write_bytes(path.read_bytes())
    (tmp_path/"configs/calibration").mkdir(parents=True)
    monkeypatch.setattr(checks.data.cache, "verify_fixed_protocol", lambda: None)
    old = datasets._set_for_tests(datasets.DatasetSpec("double_well", 2000))
    yield tmp_path
    datasets._set_for_tests(old)


def write_cal(root, name, sigma_z=0.7, time_weight=1.619, space_weight=6.445):
    text = yaml.safe_dump(dict(sigma_z=sigma_z, time_weight=time_weight, space_weight=space_weight, rho=1.0, source="test"))
    (root/"configs/calibration"/name).write_text(text, encoding="utf-8")


LADDER = "double_well-2000-u20000~dyadic~K16c~invb~be~paint"


def test_defaults_add_no_variant_keys(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    write_cal(tree, f"{LADDER}~s1m.yaml")
    base_variant, base = checks.v7_variant(), checks.load_protocol()
    monkeypatch.setenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV, "own")
    monkeypatch.setenv(checks.CONSISTENCY_NORMALIZATION_ENV, "lemma")
    assert checks.v7_variant() == base_variant and checks.load_protocol() == base
    assert "consistency_weights_source" not in base and "consistency_normalization" not in base["loss"]
    assert checks.v7_calibration_path().name == f"{LADDER}~s1m.yaml" and checks.consistency_weights_path() is None


def test_balanced_enters_the_calibration_name_and_the_protocol(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    monkeypatch.setenv(checks.CONSISTENCY_NORMALIZATION_ENV, "balanced")
    variant = checks.v7_variant()
    assert variant["consistency_normalization"] == "balanced" and checks.consistency_normalization_suffix(variant) == "~cnbal"
    assert checks.v7_calibration_path().name == f"{LADDER}~s1m~cnbal.yaml"
    write_cal(tree, f"{LADDER}~s1m.yaml")                          # 阶梯本档的标定不被读到
    assert checks.load_protocol().get("v7_uncalibrated") is True
    write_cal(tree, f"{LADDER}~s1m~cnbal.yaml", time_weight=.2, space_weight=.3)
    protocol = checks.load_protocol()
    assert protocol["loss"]["consistency_normalization"] == "balanced"
    assert (protocol["loss"]["time_weight"], protocol["loss"]["space_weight"]) == (.2, .3)
    assert losses.loss_config_from_protocol(protocol["loss"]).consistency_normalization == "balanced"


def test_weights_from_reads_lambda_of_the_other_tier(tree, monkeypatch):
    import hashlib
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    write_cal(tree, f"{LADDER}~s1m.yaml", time_weight=1.619, space_weight=6.445)
    own = checks.load_protocol()
    monkeypatch.setenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV, "3m")
    variant = checks.v7_variant()
    assert variant["consistency_weights_from"] == "3m" and checks.consistency_weights_suffix(variant) == "~lw3m"
    assert checks.v7_calibration_path().name == f"{LADDER}~s1m.yaml"          # 不进标定文件名
    assert checks.consistency_weights_path().name == f"{LADDER}~s3m.yaml"
    with pytest.raises(ValueError, match="没有那一档的标定"):
        checks.load_protocol()
    write_cal(tree, f"{LADDER}~s3m.yaml", time_weight=1.101, space_weight=0.956)
    protocol = checks.load_protocol()
    assert (protocol["loss"]["time_weight"], protocol["loss"]["space_weight"]) == (1.101, 0.956)
    assert protocol["model"]["graph"]["sigma_z"] == own["model"]["graph"]["sigma_z"] == .7
    source = tree/"configs/calibration"/f"{LADDER}~s3m.yaml"
    assert protocol["consistency_weights_source"] == dict(tier="3m", file=f"configs/calibration/{LADDER}~s3m.yaml",
                                                          sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    # 只差 λ 和来源记录
    strip = lambda c: {**{k: v for k, v in c.items() if k != "consistency_weights_source"},
                       "loss": {k: v for k, v in c["loss"].items() if k not in ("time_weight", "space_weight")}}
    assert strip(protocol) == strip(own)
    # G14 缩放乘在来源档的 λ 上
    monkeypatch.setenv(checks.TIME_SCALE_ENV, "0.5")
    assert checks.load_protocol()["loss"]["time_weight"] == 1.101*.5
    monkeypatch.delenv(checks.TIME_SCALE_ENV)
    # σ_z 不同：两份不是同一数据集上标定的
    write_cal(tree, f"{LADDER}~s3m.yaml", sigma_z=.71)
    with pytest.raises(ValueError, match="σ_z"):
        checks.load_protocol()


def test_weights_from_with_balanced_reads_the_balanced_file_of_the_other_tier(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "10m")
    monkeypatch.setenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV, "3m")
    monkeypatch.setenv(checks.CONSISTENCY_NORMALIZATION_ENV, "balanced")
    assert checks.v7_calibration_path().name == f"{LADDER}~s10m~cnbal.yaml"
    assert checks.consistency_weights_path().name == f"{LADDER}~s3m~cnbal.yaml"


@pytest.mark.parametrize("env,message", [
    (dict(PO_JEPA_CONSISTENCY_WEIGHTS_FROM="3m"), "needs a scale tier"),
    (dict(PO_JEPA_SCALE="3m", PO_JEPA_CONSISTENCY_WEIGHTS_FROM="3m"), "own tier"),
    (dict(PO_JEPA_SCALE="1m", PO_JEPA_DYNAMICS_WIDTH="wide", PO_JEPA_CONSISTENCY_WEIGHTS_FROM="3m"), "does not combine"),
    (dict(PO_JEPA_CONSISTENCY_WEIGHTS_FROM="2m"), "must be one of"),
    (dict(PO_JEPA_CONSISTENCY_NORMALIZATION="first_order"), "must be one of"),
    (dict(PO_JEPA_BOUNDED_EXPANSION="off", PO_JEPA_CONSISTENCY_NORMALIZATION="balanced"), "main structure"),
])
def test_bad_variants_refused(tree, monkeypatch, env, message):
    if env.get("PO_JEPA_BOUNDED_EXPANSION") == "off":
        monkeypatch.delenv(checks.BOUNDED_EXPANSION_ENV)
        env = {k: v for k, v in env.items() if k != "PO_JEPA_BOUNDED_EXPANSION"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match=message):
        checks.v7_variant()


def test_v6_refuses_the_switches(monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(checks.PROTOCOL_ENV, raising=False)
    monkeypatch.setenv(checks.CONSISTENCY_NORMALIZATION_ENV, "balanced")
    with pytest.raises(ValueError):
        checks.v7_variant()


def test_conditions(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    monkeypatch.setenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV, "3m")
    checks.require_variant_allowed("po_jepa_full")
    for condition in ("po_jepa_no_consistency", "matched_transformer", "painter_only", "identity", None):
        with pytest.raises(ValueError, match="λ 取另一档"):
            checks.require_variant_allowed(condition)
    monkeypatch.delenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV)
    monkeypatch.setenv(checks.CONSISTENCY_NORMALIZATION_ENV, "balanced")
    for condition in ("po_jepa_full", "po_jepa_no_consistency", None):          # None = 标定类命令：要重新标定，放行
        checks.require_variant_allowed(condition)
    for condition in ("matched_transformer", "painter_only", "identity"):
        with pytest.raises(ValueError, match="均衡分母"):
            checks.require_variant_allowed(condition)


def test_calibration_write_refuses_weights_from(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    monkeypatch.setenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV, "3m")
    with pytest.raises(ValueError, match="λ 取另一档"):
        workflow.write_v7_calibration(dict(time_weight=1.), "test")
    monkeypatch.delenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV)
    monkeypatch.setenv(checks.CONSISTENCY_NORMALIZATION_ENV, "balanced")
    path = workflow.write_v7_calibration(dict(sigma_z=.7, time_weight=None, space_weight=None), "test")
    assert path.name == f"{LADDER}~s1m~cnbal.yaml"


# ---------- 3b. CNORM1 Codex 意见 ----------

def test_weights_from_needs_only_sigma_z_of_the_own_tier(tree, monkeypatch):
    """CNORM1 Codex P2：本档标定只有 σ_z（λ 没标）时，照样读来源档的 λ。"""
    monkeypatch.setenv(checks.SCALE_ENV, "10m")
    write_cal(tree, f"{LADDER}~s10m.yaml", time_weight=None, space_weight=None)
    assert checks.load_protocol().get("v7_uncalibrated") is True              # 不开开关：本档没 λ，照旧未标定
    monkeypatch.setenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV, "3m")
    write_cal(tree, f"{LADDER}~s3m.yaml", time_weight=1.101, space_weight=0.956)
    protocol = checks.load_protocol()
    assert "v7_uncalibrated" not in protocol
    assert (protocol["loss"]["time_weight"], protocol["loss"]["space_weight"]) == (1.101, 0.956)
    assert protocol["model"]["graph"]["sigma_z"] == .7 and protocol["consistency_weights_source"]["tier"] == "3m"
    write_cal(tree, f"{LADDER}~s3m.yaml", time_weight=None, space_weight=None)  # 来源档也没 λ：未标定
    assert checks.load_protocol().get("v7_uncalibrated") is True


def test_preregistration_records_the_weights_source(tree, monkeypatch):
    """CNORM1 Codex P1：来源档文件的路径和 SHA 进预登记；换了来源文件，预登记不同。默认时没有这个键。"""
    from po_jepa.runtime import comparison
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    write_cal(tree, f"{LADDER}~s1m.yaml")
    own, _, _ = comparison.preregister()
    assert "consistency_weights_source" not in own
    monkeypatch.setenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV, "3m")
    write_cal(tree, f"{LADDER}~s3m.yaml", time_weight=1.101, space_weight=0.956)
    first, _, _ = comparison.preregister()
    assert first["consistency_weights_source"] == checks.load_protocol()["consistency_weights_source"]
    write_cal(tree, f"{LADDER}~s3m.yaml", time_weight=1.2, space_weight=0.956)
    second, _, _ = comparison.preregister()
    assert second["consistency_weights_source"]["sha256"] != first["consistency_weights_source"]["sha256"]
    assert second != first
    # λ、σ_z 都不变，只有来源文件的字节变了：预登记照样不同（续训按预登记逐键核对，会拒绝）
    path = tree/"configs/calibration"/f"{LADDER}~s3m.yaml"
    path.write_text(path.read_text(encoding="utf-8")+"# re-calibrated\n", encoding="utf-8")
    assert checks.load_protocol()["loss"]["time_weight"] == 1.2
    third, _, _ = comparison.preregister()
    assert third["consistency_weights_source"]["sha256"] != second["consistency_weights_source"]["sha256"] and third != second


def test_inner_commands_refuse_the_switches(tree, monkeypatch, tmp_path):
    """CNORM1 Codex P2：子进程里也拦，不只在 run.py。"""
    from types import SimpleNamespace
    from po_jepa.runtime import v7jobs
    from po_jepa.runtime.addon import calibrate as addon_calibrate, entry as addon_entry
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    monkeypatch.setattr(workflow, "verify_bundle", lambda: pytest.fail("应在核源码包之前拒绝"))
    monkeypatch.setenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV, "3m")
    for command in ("check", "sweep"):
        with pytest.raises(ValueError, match="λ 取另一档"):
            workflow.execute(SimpleNamespace(command=command, device="cpu", output=str(tmp_path/command)))
    monkeypatch.delenv(checks.CONSISTENCY_WEIGHTS_FROM_ENV)
    monkeypatch.setenv(checks.CONSISTENCY_NORMALIZATION_ENV, "balanced")
    with pytest.raises(ValueError, match="均衡分母.*equal-step"):
        v7jobs.equal_step_job(tmp_path, tmp_path/"eq", "cpu", "po_jepa_no_consistency", training_run=None, limit_run=None)
    for module in (addon_entry, addon_calibrate):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "require_consistency_switches_allowed(None" in source and "builds_other_conditions=True" in source
    for what in ("calibrate-addon", "check-addon", "补跑标定"):
        with pytest.raises(ValueError, match="均衡分母"):
            checks.require_consistency_switches_allowed(None, what, builds_other_conditions=True)
    checks.require_consistency_switches_allowed(None, "check")                # check、sweep、calibrate：均衡分母放行


# ---------- 4. run.py、评测工具、汇总、任务表 ----------

def _run_py(monkeypatch, tmp_path, *extra, env=None):
    module = load_module(ROOT/"run.py", "run_cnorm")
    seen = []
    monkeypatch.setattr(module.subprocess, "run", lambda cmd, check, env: seen.append(env) or subprocess.CompletedProcess(cmd, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    (tmp_path/"f").mkdir(exist_ok=True)
    argv = ["--system", "double_well", "--trajectories", "2000", "--updates", "20000", "--features-root", str(tmp_path/"f"),
            "--output", str(tmp_path/f"o{len(list(tmp_path.iterdir()))}"), *extra]
    return module.main(argv), seen


MAIN = ("--temporal-partition", "dyadic", "--complement", "shared", "--readout-inverse", "b", "--bounded-expansion", "be")


def test_run_py_passes_the_flags(monkeypatch, tmp_path):
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m",
                         "--consistency-weights-from", "3m", "--consistency-normalization", "balanced")
    assert code == 0 and (seen[-1]["PO_JEPA_CONSISTENCY_WEIGHTS_FROM"], seen[-1]["PO_JEPA_CONSISTENCY_NORMALIZATION"]) == ("3m", "balanced")
    code, seen = _run_py(monkeypatch, tmp_path, "calibrate", *MAIN, "--scale", "1m", "--consistency-normalization", "balanced")
    assert code == 0 and seen[-1]["PO_JEPA_CONSISTENCY_NORMALIZATION"] == "balanced"
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_no_consistency", *MAIN, "--scale", "1m",
                         "--consistency-normalization", "balanced")
    assert code == 0


@pytest.mark.parametrize("extra", [
    ("calibrate", "--consistency-weights-from", "3m"),
    ("check", "--consistency-weights-from", "3m"),
    ("run", "--condition", "po_jepa_no_consistency", "--consistency-weights-from", "3m"),
    ("run", "--condition", "matched_transformer", "--consistency-weights-from", "3m"),
    ("run", "--condition", "matched_transformer", "--consistency-normalization", "balanced"),
    ("run", "--condition", "identity", "--consistency-normalization", "balanced"),
    ("calibrate-addon", "--consistency-normalization", "balanced"),
    ("run", "--condition", "po_jepa_full", "--consistency-normalization", "balanced",
     "--env", "PO_JEPA_CONSISTENCY_NORMALIZATION=lemma"),
])
def test_run_py_refuses(monkeypatch, tmp_path, extra):
    extra, env = list(extra), {}
    if "--env" in extra:
        k, v = extra[extra.index("--env")+1].split("=")
        env[k] = v
        del extra[extra.index("--env"):extra.index("--env")+2]
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--scale", "1m", env=env)


@pytest.mark.parametrize("name,value", [("PO_JEPA_CONSISTENCY_WEIGHTS_FROM", "3m"), ("PO_JEPA_CONSISTENCY_NORMALIZATION", "balanced")])
def test_run_py_refuses_an_inherited_value_without_the_flag(monkeypatch, tmp_path, name, value):
    """以前的任务行不写这两个开关；残留的环境变量不能把它们悄悄跑成别的目标式。"""
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m", env={name: value})
    flag = "--consistency-weights-from" if name.endswith("FROM") else "--consistency-normalization"
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m", flag, value,
                         env={name: value})
    assert code == 0 and seen[-1][name] == value


def test_job_env_restores_the_switches(tmp_path, monkeypatch):
    import json
    plan = load_module(TOOLS/"plan_v7.py", "plan_v7_cnorm")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    job = dict(dataset="double_well-2000", seed=1703, updates=20000)
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(dict(job, variant=dict(scale="1m"))))
    plan._job_env(tmp_path/"a")
    assert (os.environ["PO_JEPA_CONSISTENCY_WEIGHTS_FROM"], os.environ["PO_JEPA_CONSISTENCY_NORMALIZATION"]) == ("own", "lemma")
    (tmp_path/"b").mkdir()
    (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=dict(scale="1m", consistency_weights_from="3m",
                                                                         consistency_normalization="balanced"))))
    plan._job_env(tmp_path/"b")
    assert (os.environ["PO_JEPA_CONSISTENCY_WEIGHTS_FROM"], os.environ["PO_JEPA_CONSISTENCY_NORMALIZATION"]) == ("3m", "balanced")


def test_summary_labels():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_cnorm")
    small = load_module(TOOLS/"summarize_small_validation.py", "small_cnorm")
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                   bounded_expansion="be", painter="on", scale="1m")
    assert summary._variant_suffix(dict(variant=variant)) == "~dyadic~K16c~invb~be~paint~s1m"
    assert summary._variant_suffix(dict(variant=dict(variant, consistency_normalization="balanced"))) == \
        "~dyadic~K16c~invb~be~paint~s1m~cnbal" == checks.variant_suffix(dict(variant, consistency_normalization="balanced"))
    assert summary._variant_suffix(dict(variant=dict(variant, consistency_weights_from="3m"))) == "~dyadic~K16c~invb~be~paint~s1m~lw3m"
    assert small.variant_label(dict(variant, consistency_normalization="balanced")) == "dyadic-invb-K16c-be-paint-s1m-cnbal"
    assert small.variant_label(dict(variant, consistency_weights_from="3m")) == "dyadic-invb-K16c-be-paint-s1m-lw3m"
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_cnorm")
    assert jobs.scale_method_root("1m", "balanced").endswith(small.variant_label(dict(variant, consistency_normalization="balanced")))
    assert jobs.scale_method_root("1m", "lambda3m").endswith(small.variant_label(dict(variant, consistency_weights_from="3m")))


def test_job_lines():
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_cnorm_lines")
    balanced = jobs.job_lines("scale-method", scales=("1m",), method="balanced", scenes=("double_well",))
    assert sum(l.startswith("python run.py calibrate") for l in balanced) == 1
    assert sum(l.startswith("python run.py run") for l in balanced) == 1
    assert all("--consistency-normalization balanced" in l and "--consistency-weights-from own" in l
               for l in balanced if l.startswith("python run.py"))
    lam = jobs.job_lines("scale-method", scales=("1m", "10m"), method="lambda3m", scenes=("double_well",))
    assert not any(l.startswith("python run.py calibrate") for l in lam)
    assert all("--consistency-weights-from 3m" in l and "--consistency-normalization lemma" in l
               for l in lam if l.startswith("python run.py"))
    with pytest.raises(ValueError):
        jobs.job_lines("scale-method", scales=("3m",), method="lambda3m")

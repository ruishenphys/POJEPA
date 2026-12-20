"""MS（2026-12-13，正式任务表接主结构；docs/segments/MS.md）：有真值滚动对照 po_jepa_rollout_sup 在主结构下能建、能标定、能检查。

主结构 = 多段切分 + K16c + 互逆 b + 限放大结构 BE（带画图部分），基础规模或规模档位。核：
① 补跑标定在主结构变体下只标 rollout_sup（文件只有这一项），默认变体逐键不变；
② 主结构下建出来的 rollout_sup 就是同一变体的 po_jepa_full（初值、配置快照逐位相同），λ_r 读补跑标定、λ_s 是基础标定的；
③ 数学：rollout_sup 的滚动终点和 full 的时间一致性是同一条 2^k 段组合路径（逐位相同），总目标等于
   “full 去掉时间一致性、加 β = λ_r 的分段真值项”（rollout_supervision 两个函数同一个距离）；一步训练读出次数、有限性；
④ check-addon 只查当前变体能建的补跑条件，参照只建用得到的；
⑤ run.py 放行、拒绝。
"""
import math
import subprocess
from dataclasses import replace

import pytest
import torch
import yaml

from po_jepa.geometry import build_spatial_transfer, regular_grid
from po_jepa.losses import time_consistency
from po_jepa.rollout_supervision import rollout_predictions, rollout_supervision_loss
from po_jepa.runtime import cache, checks, comparison, training
from po_jepa.runtime.addon import calibrate, calibration, check_addon
from po_jepa.runtime.addon import conditions as addon_conditions

from test_inv_readout_inverse import CPU, ENVS, ROOT, load_module
from test_s28b_dyadic_zero_init import SPEC, make_controls
from test_scale import main_structure, v20000  # noqa: F401  (fixture)

RS = "po_jepa_rollout_sup"
LAMBDA_R = .75
# v20000 夹具写的基础标定：σ_z = 1、λ_t = 0.03、λ_s = 4.0
BASE = dict(sigma_z=1.0, time_weight=.03, space_weight=4.0)


@pytest.fixture
def addon_file(v20000, monkeypatch, tmp_path):
    """补跑标定写在临时目录（不碰仓库的 configs/calibration/addon/）；write(**entries) 写一份文件，默认只有 rollout_sup 一项。

    TIERB：当前变体也标 transformer_consistency（规模档位）时默认另写一项 TC；传 transformer_consistency=None 去掉它。
    """
    path = tmp_path/"addon.yaml"
    monkeypatch.setattr(calibration, "addon_calibration_path", lambda: path)

    def write(**extra):
        value = {RS: dict(rho=1.0, space_weight=BASE["space_weight"], time_weight=LAMBDA_R, source="fictional",
                          rollout_partition="dyadic"),
                 "sigma_z_used": BASE["sigma_z"], "v7_calibration_sha256": cache.file_sha(checks.v7_calibration_path())}
        if "transformer_consistency" in calibration.calibrated_conditions():
            value["transformer_consistency"] = dict(rho=1.0, space_weight=2., time_weight=1e-3, source="fictional")
        value.update(extra)
        value = {k: v for k, v in value.items() if v is not None}
        path.write_text(yaml.safe_dump(value), encoding="utf-8")
        return path
    return write


def _state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# ---------- 1. 补跑标定标哪几项 ----------

@pytest.mark.parametrize("scale", (None, "1m"))
def test_main_structure_calibrates_only_the_rollout_condition(v20000, monkeypatch, scale):
    """基础规模只标 rollout_sup；TIERB（2026-12-16）起档位下 TF 加一致性（A4）也能建，档位多标 transformer_consistency。"""
    main_structure(monkeypatch, scale)
    assert calibration.main_structure_variant()
    expected = (RS,) if scale is None else ("transformer_consistency", RS)
    assert calibration.calibrated_conditions() == expected
    assert calibration.file_keys() == {*expected, "sigma_z_used", "v7_calibration_sha256"}


def test_default_and_older_variants_keep_three_conditions(v20000, monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    assert not calibration.main_structure_variant()
    assert calibration.calibrated_conditions() == calibration.CALIBRATED_CONDITIONS == (
        "fixed_fourier", "transformer_consistency", RS)
    assert calibration.file_keys() == calibration.FILE_KEYS
    monkeypatch.setenv(checks.PARTITION_ENV, "dyadic")                              # 不带 BE 的变体（K16c + 互逆 b）照旧三项
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "shared")
    monkeypatch.setenv(checks.READOUT_INVERSE_ENV, "b")
    assert calibration.calibrated_conditions() == calibration.CALIBRATED_CONDITIONS
    monkeypatch.setenv(checks.SEGMENT_TRUTH_ENV, "1")                               # 只改目标式、不进文件名的开关不影响
    assert calibration.file_keys() == calibration.FILE_KEYS


@pytest.mark.parametrize("scale", (None, "1m"))
def test_reading_the_main_structure_file(addon_file, monkeypatch, scale):
    """基础规模文件只有 rollout_sup；TIERB 起档位文件另有 transformer_consistency 一项（A4，补跑标定的 λ_t、λ_s）。"""
    main_structure(monkeypatch, scale)
    addon_file()
    assert calibration.load_addon_weights(RS) == dict(time_weight=LAMBDA_R, space_weight=BASE["space_weight"])
    if scale is not None:
        assert calibration.load_addon_weights("transformer_consistency") == dict(time_weight=1e-3, space_weight=2.)
    calibration.require_addon_calibration()
    for other in ("fixed_fourier",) if scale else ("fixed_fourier", "transformer_consistency"):
        with pytest.raises(ValueError, match="main-structure variant"):
            calibration.load_addon_weights(other)
    # 旧格式（三项）放在主结构的文件名下：拒绝，不悄悄只读其中一项
    addon_file(fixed_fourier=dict(rho=1.0, space_weight=.5, time_weight=.25, source="x"),
               transformer_consistency=dict(rho=1.0, space_weight=2., time_weight=1e-3, source="x"))
    keys = "po_jepa_rollout_sup, sigma_z_used" if scale is None else "po_jepa_rollout_sup, sigma_z_used, transformer_consistency"
    with pytest.raises(ValueError, match=f"must contain exactly {keys}, v7_calibration_sha256"):
        calibration.load_addon_weights(RS)
    if scale is not None:                                                          # 档位文件少了 TC 一项也拒绝
        addon_file(transformer_consistency=None)
        with pytest.raises(ValueError, match="must contain exactly"):
            calibration.load_addon_weights(RS)
    # λ_s 必须是基础标定的、切分标记必须是 dyadic（和以前同样的核对）
    addon_file(**{RS: dict(rho=1.0, space_weight=3.0, time_weight=LAMBDA_R, source="x", rollout_partition="dyadic")})
    with pytest.raises(ValueError, match="space_weight differs"):
        calibration.load_addon_weights(RS)
    addon_file(**{RS: dict(rho=1.0, space_weight=4.0, time_weight=LAMBDA_R, source="x")})
    with pytest.raises(ValueError, match="S28d 以前的代码"):
        calibration.load_addon_weights(RS)


def test_calibrate_addon_writes_one_entry_under_the_main_structure(v20000, monkeypatch, tmp_path):
    """calibrate_addon 在主结构下只调一次 calibrate_condition（rollout_sup），文件三个顶层键，写完读回核对通过。"""
    main_structure(monkeypatch, "1m")
    path = tmp_path/"addon"/"cal.yaml"
    monkeypatch.setattr(calibration, "addon_calibration_path", lambda: path)
    monkeypatch.setattr(calibrate, "require_base_calibration", lambda base: cache.file_sha(checks.v7_calibration_path()))
    called = []
    monkeypatch.setattr(calibrate, "calibrate_condition", lambda c, f, d: called.append(c) or dict(
        rho=1.0, time_weight=LAMBDA_R, space_weight=BASE["space_weight"]))
    output = tmp_path/"out"
    output.mkdir()
    payload = calibrate.calibrate_addon(tmp_path, output, CPU, base="local")
    assert called == ["transformer_consistency", RS]                               # TIERB：档位下另标 TF 加一致性（A4）
    written = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert written == payload and set(written) == calibration.file_keys()
    assert written[RS] == dict(rho=1.0, time_weight=LAMBDA_R, space_weight=BASE["space_weight"], rollout_partition="dyadic",
                               source=written[RS]["source"])
    assert "rollout_partition" not in written["transformer_consistency"]
    assert sorted(p.name for p in output.iterdir()) == [f"calibration-{c}.json" for c in ("po_jepa_rollout_sup", "transformer_consistency")]


@pytest.mark.parametrize("scale", (None, "1m"))
def test_jepa_only_model_for_the_rollout_calibration_builds(v20000, monkeypatch, scale):
    """λ_r 标定先只训 JEPA 的模型 = 同一变体的 po_jepa_no_consistency（以前在 BE 下这里建不出来的是 TF 和 fixed_fourier）。"""
    main_structure(monkeypatch, scale)
    model, loss = calibrate._jepa_only(RS, CPU)
    full, _ = comparison.build_condition("po_jepa_full", CPU)
    assert loss.time_weight == loss.space_weight == 0.
    assert all(torch.equal(a, b) for a, b in zip(_state(model).values(), _state(full).values()))


# ---------- 2. 建出来的就是同一变体的 full，只换时间那一项 ----------

@pytest.mark.parametrize("scale", (None, "1m"))
def test_rollout_sup_is_the_full_model_with_lambda_r(addon_file, monkeypatch, scale):
    main_structure(monkeypatch, scale)
    addon_file()
    checks.require_variant_allowed(RS)
    full, full_loss = comparison.build_condition("po_jepa_full", CPU)
    model, loss = comparison.build_condition(RS, CPU)
    assert type(model) is type(full) and training._model_config(model) == training._model_config(full)
    assert _state(model).keys() == _state(full).keys()
    assert all(torch.equal(a, b) for a, b in zip(_state(model).values(), _state(full).values()))   # 初值逐位相同
    assert (full_loss.time_weight, full_loss.space_weight) == (BASE["time_weight"], BASE["space_weight"])
    assert loss == replace(full_loss, time_weight=LAMBDA_R)                               # 只换 λ_r，λ_s 和其余配置相同
    assert loss.temporal_partition == "dyadic"
    training._loss_config(loss, "rollout_sup")
    assert addon_conditions.expected_type(RS, model) is type(full)
    assert comparison.bounded_expansion_on(model)


@pytest.mark.parametrize("env, value", [(checks.SEGMENT_TRUTH_ENV, "1"), (checks.COARSE_STATE_ENV, "0.1"),
                                        (checks.PAINTER_CONSISTENCY_ENV, "stop"), (checks.ACTION_RESPONSE_ENV, "on"),
                                        (checks.COMPLEMENT_EIGENVALUE_ENV, "unit"), (checks.CONSISTENCY_NORMALIZATION_ENV, "balanced")])
def test_other_switches_still_refuse_rollout_sup(v20000, monkeypatch, env, value):
    main_structure(monkeypatch)
    monkeypatch.setenv(env, value)
    with pytest.raises(ValueError):
        checks.require_variant_allowed(RS)


def test_lr_divisor_at_a_tier_still_refuses_rollout_sup(v20000, monkeypatch):
    main_structure(monkeypatch, "10m")
    monkeypatch.setenv(checks.LR_DIVISOR_ENV, "3")
    with pytest.raises(ValueError, match="学习率除数"):
        checks.require_variant_allowed(RS)


def test_other_addon_conditions_still_refused(v20000, monkeypatch):
    for scale in (None, "1m"):
        main_structure(monkeypatch, scale)
        refused = ("fixed_fourier", "koopman") + (("transformer_consistency",) if scale is None else ())   # TIERB：档位下 TC 放行
        for condition in refused:
            assert not checks.condition_allowed(condition)
            with pytest.raises(ValueError, match="限放大结构|规模档位"):
                checks.require_variant_allowed(condition)
        assert checks.condition_allowed(RS)
    main_structure(monkeypatch)
    assert not checks.condition_allowed("matched_transformer") and not checks.condition_allowed("identity")


# ---------- 3. 数学：同一条组合路径、同一个目标 ----------

def _batch(durations, seed=0):
    """编码宽 1408（基础规模和档位都是）、8×8 网格的合成批，写法同 test_scale_split。"""
    from test_training import e06_provenance
    g = torch.Generator().manual_seed(seed)
    z = (torch.randn(1, 1, 1408, generator=g)*2+torch.randn(len(durations), 64, 1408, generator=g)).float()
    controls = make_controls(durations, seed=seed)
    total = torch.tensor(durations, dtype=torch.float64)
    observed = controls.source_origin_seconds.clone()
    return training.TrainingBatch(z, torch.roll(z, 1, -1)*.8+.03, controls, total, total/2, total/2,
        build_spatial_transfer(regular_grid(8, 8), target_height=4, target_width=4), observed,
        observed+total*SPEC.control_period_seconds, tuple(f"ms:{i}:{d}" for i, d in enumerate(durations)), e06_provenance())


@pytest.mark.parametrize("scale", (None, "1m"))
def test_rollout_endpoint_is_the_full_time_consistency_path(addon_file, monkeypatch, scale):
    """主结构（带画图部分）下 rollout_sup 的滚动终点 composed 和 po_jepa_full 时间一致性的 composed 逐位相同（同一步同一串 k、
    同一个 losses.partition_predictions）；L_roll = mean_B mean |LN(composed) − LN(target)|，手算核。"""
    main_structure(monkeypatch, scale)
    addon_file()
    model, loss = comparison.build_condition(RS, CPU)
    batch = _batch([2., 4., 8.])
    training._batch(batch, model)
    for step in (0, 7, 123):
        with torch.no_grad():
            mine = rollout_predictions(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                       config=loss, step=step, sample_ids=batch.sample_ids)
            theirs, _ = time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                         config=loss, step=step, sample_ids=batch.sample_ids)
            assert torch.equal(mine.composed, theirs.composed) and torch.equal(mine.direct, theirs.direct)
            value = rollout_supervision_loss(mine, batch.raw_target, config=loss)
            ln = lambda x: torch.nn.functional.layer_norm(x.double(), x.shape[-1:], eps=1e-5)   # noqa: E731
            hand = (ln(mine.composed)-ln(batch.raw_target)).abs().mean(dim=(1, 2))
            assert torch.allclose(value.per_sample, hand, rtol=1e-5, atol=1e-7)


def test_objective_equals_full_without_time_term_plus_segment_truth(addon_file, monkeypatch):
    """同一批、同一步、同一初值：rollout_sup 的总目标 = po_jepa_full 的 _forward_losses 在 λ_t = 0、β = λ_r 时的总目标
    （JEPA + w·λ_s·L_space + w·λ_r·L_roll；两边只差求和顺序）。这就是“时间一致性项换成有真值滚动”的定义。"""
    main_structure(monkeypatch)
    addon_file()
    batch = _batch([2., 4.])
    step = 3000                                                                            # 预热之后，w(s) = 1
    model, loss = comparison.build_condition(RS, CPU)
    model.train()
    training._batch(batch, model)
    totals = []
    with torch.no_grad():
        temporal = rollout_predictions(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                       config=loss, step=step, sample_ids=batch.sample_ids)
        rollout = rollout_supervision_loss(temporal, batch.raw_target, config=loss)
        from po_jepa.losses import jepa_distance, spatial_consistency_loss, spatial_predictions, weighted_total_loss
        jepa = jepa_distance(temporal.direct, batch.raw_target, config=loss)
        space = spatial_consistency_loss(spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer),
                                         config=loss)
        scale = training.consistency_warmup_scale(loss, step)
        totals.append(weighted_total_loss(jepa, rollout, space, config=loss, consistency_scale=scale).total.item())
        seg = replace(loss, time_weight=0., segment_truth_weight=LAMBDA_R)
        losses, need_time, need_space = training._forward_losses(model, batch, seg, step)
        assert need_time and need_space
        totals.append(losses["total"].item())
    assert scale == 1. and math.isclose(*totals, rel_tol=1e-12)


def test_one_training_step_under_the_main_structure(addon_file, monkeypatch):
    main_structure(monkeypatch)
    addon_file()
    model, loss = comparison.build_condition(RS, CPU)
    model.train()
    optimizer = comparison.make_optimizer(model)
    batch = _batch([1., 2.])
    before = _state(model)
    result, scales = comparison._observed_update(RS, model, optimizer, batch, loss, 0)   # 读出次数、损失名、有限性在里面核
    assert result.completed_steps == 1 and all(v is None or math.isfinite(v) for v in result.loss_values.values())
    assert result.loss_values["time"] > 0 and result.loss_values["space"] > 0
    assert len(scales) == addon_conditions.expected_readouts(RS, model, loss_config=loss, batch=batch, step=0)
    assert any(not torch.equal(p, before[n]) for n, p in model.state_dict().items())


# ---------- 4. check-addon ----------

def _run_check_addon(monkeypatch, tmp_path):
    built = []
    monkeypatch.setattr(check_addon.resources, "isolated_randomness", lambda device: _Null())
    monkeypatch.setattr(check_addon.data, "approved_cache_metadata", lambda features: {})
    monkeypatch.setattr(check_addon.comparison, "preregister", lambda: (dict(parameter_match={}), [], None))
    monkeypatch.setattr(check_addon.comparison, "build_condition", lambda name, device: built.append(name) or (name, None))
    monkeypatch.setattr(check_addon.v7jobs, "_model_hash", lambda model: "h")
    monkeypatch.setattr(check_addon, "_diagnostic", lambda condition, *a: ("h", dict(condition=condition)))
    monkeypatch.setattr(check_addon, "_timed", lambda condition, *a: {})
    output = tmp_path/f"out{len(list(tmp_path.glob('out*')))}"
    output.mkdir()
    report = check_addon.check_addon(tmp_path, output, CPU)
    return report, built


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False


def test_check_addon_only_checks_buildable_conditions(v20000, monkeypatch, tmp_path):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    report, built = _run_check_addon(monkeypatch, tmp_path)                        # 默认变体：6 个、两个参照，和以前相同
    assert list(report["conditions"]) == list(addon_conditions.ADDON_CONDITIONS)
    assert built == ["po_jepa_full", "matched_transformer"]
    assert set(report["reference_initial_model_sha256"]) == {"po_jepa_full", "matched_transformer"}
    main_structure(monkeypatch)                                                       # BE 基础规模：两个单项消融和 rollout_sup
    report, built = _run_check_addon(monkeypatch, tmp_path)
    assert list(report["conditions"]) == ["po_jepa_time_only", "po_jepa_space_only", RS]
    assert built == ["po_jepa_full"] and set(report["reference_initial_model_sha256"]) == {"po_jepa_full"}
    main_structure(monkeypatch, "1m")                                                 # 档位：两个单项消融（SPLIT）、TC（TIERB）和 rollout_sup
    report, built = _run_check_addon(monkeypatch, tmp_path)
    assert list(report["conditions"]) == ["po_jepa_time_only", "po_jepa_space_only", "transformer_consistency", RS]
    assert built == ["po_jepa_full", "matched_transformer"]


def test_initial_relations_on_a_subset():
    hashes = dict(po_jepa_full="a", po_jepa_rollout_sup="a")
    assert check_addon.initial_relations(hashes, (RS,)) == {RS: "po_jepa_full"}
    with pytest.raises(ValueError, match=f"^{RS} 的初始权重和 po_jepa_full 不同"):
        check_addon.initial_relations(dict(hashes, po_jepa_rollout_sup="x"), (RS,))


# ---------- 5. run.py ----------

def test_run_py_takes_rollout_sup_and_the_addon_commands(monkeypatch, tmp_path):
    run = load_module(ROOT/"run.py", "run_ms")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append((argv, env)) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "10000",
              "--device", "cpu"]
    structure = ["--temporal-partition", "dyadic", "--readout-init", "xavier", "--modes", "16", "--complement", "shared",
                 "--readout-inverse", "b", "--bounded-expansion", "be"]
    good = [["calibrate-addon", *common, *structure, "--base-calibration", "local"],
            ["check-addon", *common, *structure, "--base-calibration", "local"],
            ["run", *common, *structure, "--condition", RS, "--seed", "1704"],
            ["calibrate-addon", *common, *structure, "--scale", "1m", "--base-calibration", "local"],
            ["check-addon", *common, *structure, "--scale", "3m", "--base-calibration", "local"],
            ["run", *common, *structure, "--scale", "1m", "--condition", RS, "--seed", "1703"],
            ["transfer", *common, *structure, "--scale", "1m", "--condition", "identity", "--test-variant", "gain=2"],
            ["run", *common, *structure, "--bounded-expansion", "bec", "--condition", RS, "--seed", "1703"]]
    for i, argv in enumerate(good):
        assert run.main([*argv, "--output", str(tmp_path/f"ok{i}")]) == 0
        assert seen[-1][1]["PO_JEPA_BOUNDED_EXPANSION"] in ("be", "bec")
    n = len(seen)
    bad = [["run", *common, *structure, "--condition", "transformer_consistency", "--seed", "1703"],
           ["run", *common, *structure, "--condition", "identity", "--seed", "1703"],                     # 基础规模 BE 下 identity 照旧拒绝
           ["run", *common, *structure, "--scale", "1m", "--condition", "koopman", "--seed", "1703"],
           ["run", *common, *structure, "--scale", "1m", "--condition", "vjepa2_ac_small", "--seed", "1703"],
           ["transfer", *common, *structure, "--scale", "1m", "--condition", "vjepa2_ac", "--test-variant", "gain=2",   # TIERDW 前是 dino_wm_small（现在档位下收）
            "--training-run", str(tmp_path)],
           ["calibrate-addon", *common, *structure, "--scale", "10m", "--lr-divisor", "3", "--base-calibration", "local"],
           ["run", *common, *structure, "--condition", RS, "--seed", "1703", "--segment-truth", "1"]]
    for argv in bad:
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(tmp_path/"bad")])
    assert len(seen) == n
    # 不带结构开关的旧写法逐字照旧
    assert run.main(["calibrate-addon", *common, "--base-calibration", "local", "--output", str(tmp_path/"plain")]) == 0
    assert "PO_JEPA_BOUNDED_EXPANSION" not in seen[-1][1] and "PO_JEPA_SCALE" not in seen[-1][1]

"""TIERB（2026-12-16，Stage 1 方案 §4 P4、P6；docs/segments/TIERB.md）：TF 加一致性（A4）和 JEPA-WM 参数匹配版（A6）在规模档位下配好。

核：
① 放行：档位下（现结构，和正式方法的整体流 + 空间一致性结构根）能建 transformer_consistency、jepa_wm_small；正式方法的档位根另收
   matched_transformer、identity；基础规模和别的 AC 类条件照旧拒绝；
② 补跑标定标哪几项：BE 基础规模只有 rollout_sup，现结构档位两项，正式方法档位根只有 transformer_consistency；
③ A4 = 同档 TF 的模型（初值逐位相同），λ_t、λ_s 读补跑标定，时间一致性走损失（Jerry 12-16 卡上定“时间加空间两项”），
   空间项是和 LF 同一个尺度不变形式；手算尺度不变空间项；一步训练；标定用的只训 JEPA 的模型；梯度范数；
④ A6 = 宽、头、层同档 TF，前馈按参数数在三个候选里选，差 ≤ 1%；建模型、预登记、跨版本读同一个规格；基础规模逐键不变；训练一步；
⑤ run.py 放行、拒绝；check-addon 在正式方法档位根只查 transformer_consistency。
"""
import copy
import json
import math
import subprocess
from dataclasses import replace

import pytest
import torch
import yaml
from torch.nn import functional as F

from po_jepa import ac_baseline
from po_jepa.generic_consistency import spatial_predictions as generic_spatial_predictions
from po_jepa.geometry import apply_spatial_transfer
from po_jepa.losses import spatial_consistency_loss, spatial_invariant_epsilon
from po_jepa.runtime import ac_training, cache, checks, comparison, monitors, training
from po_jepa.runtime.addon import calibrate, calibration, check_addon
from po_jepa.runtime.addon import conditions as addon_conditions

from test_inv_readout_inverse import CPU, ENVS, ROOT, load_module
from test_ms_rollout_sup_main_structure import BASE, _Null, _batch, _run_check_addon, _state, addon_file  # noqa: F401  (fixture)
from test_scale import main_structure, v20000  # noqa: F401  (fixture)

TC = "transformer_consistency"
RS = "po_jepa_rollout_sup"
WM = "jepa_wm_small"
LAMBDA_T, LAMBDA_S = .02, 3.5
# 各档按“参数差最小”应选中的前馈隐层宽（现结构 be 和整体流 lf + inv-nyq 两个根相同；tools/scale_table.py 也打印）
EXPECTED_HIDDEN = {"1m": 120, "3m": 160, "10m": 400, "30m": 688}


def formal(monkeypatch, scale="1m", space="inv-nyq"):
    """Stage 1 正式方法的根：主结构 + 档位 + 整体流结构 + 空间一致性结构（默认 inv-nyq）。"""
    main_structure(monkeypatch, scale)
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf")
    if space is not None:
        monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, space)


@pytest.fixture
def lf_cal(v20000):
    """v20000 的基础标定改写成整体流结构的样子：λ_t 记 0（LF 只标 λ_s），σ_z、λ_s 不变。现结构的根在这些测试里不建 full，不受影响。"""
    from po_jepa.runtime import workflow
    checks.v7_calibration_path().unlink()
    workflow.write_v7_calibration(dict(sigma_z=BASE["sigma_z"], time_weight=0., space_weight=BASE["space_weight"], rho=1.0), "test")


@pytest.fixture
def tc_file(lf_cal, monkeypatch, tmp_path):
    """补跑标定写在临时目录；write(**entries) 写一份只有 transformer_consistency 的文件（正式方法档位根的格式）。"""
    path = tmp_path/"addon.yaml"
    monkeypatch.setattr(calibration, "addon_calibration_path", lambda: path)

    def write(**extra):
        value = {TC: dict(rho=1.0, space_weight=LAMBDA_S, time_weight=LAMBDA_T, source="fictional"),
                 "sigma_z_used": BASE["sigma_z"], "v7_calibration_sha256": cache.file_sha(checks.v7_calibration_path())}
        value.update(extra)
        path.write_text(yaml.safe_dump(value), encoding="utf-8")
        return path
    return write


# ---------- 1. 放行 ----------

@pytest.mark.parametrize("space", ("inv-nyq", "inv-nyq-dg", None))
def test_formal_tier_root_takes_the_baselines_and_identity(lf_cal, monkeypatch, space):
    formal(monkeypatch, "3m", space)
    for condition in ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer", TC, WM, "dino_wm_small", "identity"):   # TIERDW：DINO-WM 也收
        assert checks.condition_allowed(condition), condition
    for condition in (RS, "vjepa2_ac_small", "vjepa2_ac", "painter_only", "po_jepa_time_only", "koopman",
                      "fixed_fourier"):
        assert not checks.condition_allowed(condition), condition
    checks.require_consistency_switches_allowed(None, "补跑标定", builds_other_conditions=True, addon_command=True)   # 补跑标定、check-addon 放行
    with pytest.raises(ValueError, match="整体流结构"):                             # equal-step 不是补跑命令，照旧拒绝
        checks.require_consistency_switches_allowed(None, "equal-step", builds_other_conditions=True)


def test_space_structure_root_without_lifted_flow_also_takes_them(lf_cal, monkeypatch):
    main_structure(monkeypatch, "1m")
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "inv")
    assert all(checks.condition_allowed(c) for c in ("matched_transformer", TC, WM, "identity"))
    checks.require_consistency_switches_allowed(None, "check-addon", builds_other_conditions=True, addon_command=True)
    with pytest.raises(ValueError, match="空间一致性结构开关"):
        checks.require_consistency_switches_allowed(None, "equal-step", builds_other_conditions=True)


def test_current_structure_tier_takes_the_two_baselines(lf_cal, monkeypatch):
    main_structure(monkeypatch, "10m")
    assert checks.condition_allowed(TC) and checks.condition_allowed(WM)
    assert checks.condition_allowed("dino_wm_small") and not checks.condition_allowed("vjepa2_ac_small")   # TIERDW：DINO-WM 也收


def test_base_scale_roots_still_refuse(lf_cal, monkeypatch):
    main_structure(monkeypatch)                                                    # BE 基础规模：TF 类照旧拒绝
    for condition in ("matched_transformer", TC, WM, "identity"):
        assert not checks.condition_allowed(condition), condition
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf")                                 # LF 基础规模：同上，补跑标定照旧拒绝
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "inv-nyq")
    for condition in ("matched_transformer", TC, WM, "identity"):
        assert not checks.condition_allowed(condition), condition
    with pytest.raises(ValueError, match="整体流结构"):
        checks.require_consistency_switches_allowed(None, "补跑标定", builds_other_conditions=True, addon_command=True)


@pytest.mark.parametrize("env, value", [(checks.CONSISTENCY_NORMALIZATION_ENV, "balanced"), (checks.COMPLEMENT_EIGENVALUE_ENV, "unit"),
                                        (checks.LR_DIVISOR_ENV, "3")])
def test_po_only_switches_still_refuse_the_baselines(lf_cal, monkeypatch, env, value):
    main_structure(monkeypatch, "3m")
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf")
    if env != checks.CONSISTENCY_NORMALIZATION_ENV:
        monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "inv-nyq")
    monkeypatch.setenv(env, value)
    assert not checks.condition_allowed(TC) and not checks.condition_allowed(WM)


def test_error_messages_name_the_tier_exception(lf_cal, monkeypatch):
    main_structure(monkeypatch)
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf")
    with pytest.raises(ValueError, match="规模档位下另收 matched_transformer, transformer_consistency, jepa_wm_small, dino_wm_small, identity"):
        checks.require_structure_allowed(TC)


# ---------- 2. 补跑标定标哪几项 ----------

def test_calibrated_conditions_per_variant(lf_cal, monkeypatch):
    main_structure(monkeypatch)
    assert calibration.calibrated_conditions() == (RS,)                            # BE 基础规模：和 MS 相同
    main_structure(monkeypatch, "1m")
    assert calibration.calibrated_conditions() == (TC, RS)                         # 现结构档位：两项
    assert calibration.file_keys() == {TC, RS, "sigma_z_used", "v7_calibration_sha256"}
    for space in ("inv-nyq", "inv-nyq-dg", None):
        formal(monkeypatch, "3m", space)
        assert calibration.calibrated_conditions() == (TC,)                        # 正式方法档位根：只有 TF 加一致性
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    assert calibration.calibrated_conditions() == calibration.CALIBRATED_CONDITIONS   # 默认变体三项，不变


def test_calibrate_addon_writes_the_tf_entry_in_the_formal_root(lf_cal, monkeypatch, tmp_path):
    """TIERB-fix1：基础标定的核对（require_base_calibration("local")）用真的，不打桩：整体流结构的 run.py calibrate 写的
    time_weight 就是 0.0，以前这里要求有限正数，正式根里 A4 的 calibrate-addon 一上来就被拒。"""
    formal(monkeypatch, "1m")
    path = tmp_path/"addon"/"cal.yaml"
    monkeypatch.setattr(calibration, "addon_calibration_path", lambda: path)
    assert calibrate.require_base_calibration("local") == cache.file_sha(checks.v7_calibration_path())
    called = []
    monkeypatch.setattr(calibrate, "calibrate_condition", lambda c, f, d: called.append(c) or dict(
        rho=1.0, time_weight=LAMBDA_T, space_weight=LAMBDA_S))
    output = tmp_path/"out"
    output.mkdir()
    payload = calibrate.calibrate_addon(tmp_path, output, CPU, base="local")
    assert called == [TC]
    written = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert written == payload and set(written) == {TC, "sigma_z_used", "v7_calibration_sha256"}
    assert calibration.load_addon_weights(TC) == dict(time_weight=LAMBDA_T, space_weight=LAMBDA_S)


def test_local_base_calibration_time_weight_follows_the_structure(v20000, monkeypatch):
    """整体流结构的根：基础标定 time_weight 必须恰好是 0；其余根照旧必须是有限正数。"""
    from po_jepa.runtime import workflow
    formal(monkeypatch, "1m")                                                       # v20000 写的是 λ_t = 0.03
    with pytest.raises(ValueError, match="time_weight 必须是 0"):
        calibrate.require_local_calibration()
    checks.v7_calibration_path().unlink()
    workflow.write_v7_calibration(dict(sigma_z=1.0, time_weight=0., space_weight=4.0, rho=1.0), "test")
    assert calibrate.require_local_calibration() == cache.file_sha(checks.v7_calibration_path())
    main_structure(monkeypatch, "1m")                                               # 现结构档位：0 照旧拒绝
    with pytest.raises(ValueError, match="time_weight 必须是有限正数"):
        calibrate.require_local_calibration()
    formal(monkeypatch, "1m")
    for bad in (None, -1., float("nan")):                                           # σ_z、λ_s 在 LF 根里照旧要有限正数
        checks.v7_calibration_path().unlink()
        workflow.write_v7_calibration(dict(sigma_z=1.0, time_weight=0., space_weight=bad, rho=1.0), "test")
        with pytest.raises(ValueError, match="space_weight 必须是有限正数"):
            calibrate.require_local_calibration()


def test_calibrate_addon_end_to_end_in_the_formal_root(lf_cal, monkeypatch, tmp_path):
    """TIERB-fix1：正式根 1m 档整条 calibrate-addon 走一遍，只把预训练步数、批数调小、训练批换成合成批；基础标定的核对、
    只训 JEPA 的 TF、三项梯度范数、λ 的计算、写文件、读回都是真的。"""
    formal(monkeypatch, "1m")
    path = tmp_path/"addon"/"cal.yaml"
    monkeypatch.setattr(calibration, "addon_calibration_path", lambda: path)
    full = checks.load_protocol

    def protocol():
        value = copy.deepcopy(full())
        value["calibration"].update(pretrain_updates=2, batches=2)
        return value
    monkeypatch.setattr(checks, "load_protocol", protocol)
    batches = iter(_batch([1., 2.], seed=i) for i in range(100))
    monkeypatch.setattr(calibrate.data, "load_training_batch", lambda features, queries, device: next(batches))
    output = tmp_path/"out"
    output.mkdir()
    payload = calibrate.calibrate_addon(tmp_path, output, CPU, base="local")
    assert set(payload) == {TC, "sigma_z_used", "v7_calibration_sha256"}
    weights = calibration.load_addon_weights(TC)
    assert weights == dict(time_weight=payload[TC]["time_weight"], space_weight=payload[TC]["space_weight"])
    assert all(math.isfinite(v) and v > 0 for v in weights.values())
    record = json.loads((output/f"calibration-{TC}.json").read_text(encoding="utf-8"))
    median = record["median"]
    assert weights["time_weight"] == pytest.approx(median["grad_jepa"]/median["grad_time"])       # ρ = 1
    assert weights["space_weight"] == pytest.approx(median["grad_jepa"]/median["grad_space"])
    assert 0 <= record["share_combined"] <= 2+1e-9                                                # 两项各按 ρ = 1 标：夹角决定
    model, loss = comparison.build_condition(TC, CPU)                                              # 标完就能建
    assert (loss.time_weight, loss.space_weight, loss.time_consistency) == (weights["time_weight"], weights["space_weight"], "loss")


def test_calibrate_addon_refuses_an_empty_set(lf_cal, monkeypatch, tmp_path):
    formal(monkeypatch, "1m")
    monkeypatch.setattr(calibration, "addon_calibration_path", lambda: tmp_path/"none.yaml")
    monkeypatch.setattr(calibrate, "require_base_calibration", lambda base: "x")
    monkeypatch.setattr(calibration, "calibrated_conditions", lambda: ())
    with pytest.raises(ValueError, match="没有能标定的补跑条件"):
        calibrate.calibrate_addon(tmp_path, tmp_path, CPU, base="local")


# ---------- 2b. TIERB-fix2（Codex TIERB1-r2 P1）：补跑标定文件的条件集合只由标定身份定 ----------

# 各开关单独打开时的环境变量、取值和它在变体 dict 里的键（都在现结构 3m 档上开；TRN 另要整体流结构）
REUSE_SWITCHES = ((checks.TIME_SCALE_ENV, "0.5", "time_weight_scale"), (checks.SPACE_SCALE_ENV, "0.5", "space_weight_scale"),
                  (checks.SEGMENT_TRUTH_ENV, "1", "segment_truth"), (checks.COARSE_STATE_ENV, "0.1", "coarse_state"),
                  (checks.PAINTER_CONSISTENCY_ENV, "stop", "painter_consistency"), (checks.LR_DIVISOR_ENV, "3", "lr_divisor"),
                  (checks.CONSISTENCY_WEIGHTS_FROM_ENV, "1m", "consistency_weights_from"), (checks.MULTIRES_ENV, "1", "multires_jepa"))
NAMED_SWITCHES = ((checks.ACTION_BUDGET_ENV, "0.2", "action_budget"), (checks.DYNAMICS_WIDTH_ENV, "wide", "dynamics_width"),
                  (checks.CUTOFF_TAPER_ENV, "0.05", "cutoff_taper"), (checks.ACTION_RESPONSE_ENV, "on", "action_response"),
                  (checks.CONSISTENCY_NORMALIZATION_ENV, "balanced", "consistency_normalization"),
                  (checks.COMPLEMENT_EIGENVALUE_ENV, "unit", "complement_eigenvalue"), (checks.STRUCTURE_ENV, "lf", "structure"),
                  (checks.SPACE_STRUCTURE_ENV, "inv-nyq", "space_structure"))


def test_calibration_reuse_keys_are_the_switches_outside_the_file_name(v20000, monkeypatch):
    """CALIBRATION_REUSE_KEYS 这张表和 variant_suffix 对得上：表里的开关不改标定文件名，标定身份里没有它；表外的开关改文件名，标定身份里留着。"""
    assert {key for _, _, key in REUSE_SWITCHES} == set(checks.CALIBRATION_REUSE_KEYS)
    main_structure(monkeypatch, "3m")
    base, name = checks.v7_variant(), checks.v7_variant_suffix()
    for env, value, key in (*REUSE_SWITCHES, *NAMED_SWITCHES):
        main_structure(monkeypatch, "3m")
        monkeypatch.setenv(env, value)
        variant = checks.v7_variant()
        assert variant == dict(base, **{key: value})
        with checks.calibration_identity():
            identity = checks.v7_variant()
        assert checks.v7_variant() == variant                                      # 出了块就是完整变体
        if key in checks.CALIBRATION_REUSE_KEYS:
            assert checks.v7_variant_suffix() == name and identity == base, key
        else:
            assert checks.v7_variant_suffix() != name and identity == variant, key
    main_structure(monkeypatch, "3m")                                              # TRN 只接整体流结构，单独核：进文件名
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf")
    lifted = checks.v7_variant_suffix()
    monkeypatch.setenv(checks.ACTION_TRANSPORT_ENV, "periodic")
    assert checks.v7_variant_suffix() != lifted and "action_transport" not in checks.CALIBRATION_REUSE_KEYS
    with checks.calibration_identity():
        assert checks.v7_variant()["action_transport"] == "periodic"


def test_calibration_identity_restores_itself(v20000, monkeypatch):
    main_structure(monkeypatch, "3m")
    monkeypatch.setenv(checks.SEGMENT_TRUTH_ENV, "1")
    with pytest.raises(RuntimeError):
        with checks.calibration_identity():
            with checks.calibration_identity():
                assert "segment_truth" not in checks.v7_variant()
            assert "segment_truth" not in checks.v7_variant()                      # 内层退出后外层还在
            raise RuntimeError("x")
    assert checks.v7_variant()["segment_truth"] == "1"                             # 出错退出也恢复
    with checks.calibration_identity():
        monkeypatch.setenv(checks.SEGMENT_TRUTH_ENV, "7")
        with pytest.raises(ValueError, match=checks.SEGMENT_TRUTH_ENV):           # 环境变量照样核，非法值不会被“去掉”盖住
            checks.v7_variant()


@pytest.mark.parametrize("segment", ("1", "0.5"))
def test_segment_truth_reads_the_file_calibrated_without_it(addon_file, monkeypatch, segment):
    """现结构档位：不开 SEG 标出 TC、rollout_sup 两项；TC 开 SEG 训练时读同一个文件（SEG 不进文件名、也不许重标）。
    以前条件集合按完整变体挑，SEG 拒绝 rollout_sup，于是要求文件只有 TC 一项，这份正常的两项文件被拒读。"""
    main_structure(monkeypatch, "3m")
    assert calibration.calibrated_conditions() == (TC, RS)
    addon_file()                                                                   # 不开 SEG 时的两项文件
    keys, name = calibration.file_keys(), checks.v7_variant_suffix()
    plain = calibration.load_addon_weights(TC)
    monkeypatch.setenv(checks.SEGMENT_TRUTH_ENV, segment)
    assert checks.v7_variant_suffix() == name == "~dyadic~K16c~invb~be~paint~s3m"   # 同一个文件名（后缀；夹具把路径换成了临时文件）
    assert calibration.calibrated_conditions() == (TC, RS) and calibration.file_keys() == keys   # 同一组条件
    assert checks.condition_allowed(TC) and not checks.condition_allowed(RS)       # 能不能建仍按完整变体
    assert checks.calibration_identity_allows(RS)
    assert calibration.load_addon_weights(TC) == plain
    model, loss = comparison.build_condition(TC, CPU)                              # 读同一份文件建出来
    assert (loss.time_weight, loss.space_weight) == (plain["time_weight"], plain["space_weight"])
    assert loss.segment_truth_weight == float(segment)
    with pytest.raises(ValueError, match="分段真值监督"):                          # rollout_sup 在 SEG 下照旧不能建
        comparison.build_condition(RS, CPU)
    with pytest.raises(ValueError, match="分段真值监督"):                          # SEG 下照旧不许重标
        checks.require_variant_allowed(None, "run.py calibrate-addon")
    addon_file(**{RS: None})                                                       # 只有 TC 一项的文件现在反而不对，报错带指引
    with pytest.raises(ValueError, match=f"must contain exactly {RS}, sigma_z_used, {TC}, v7_calibration_sha256；主结构变体下.*改名留作记录"):
        calibration.load_addon_weights(TC)


def test_formal_root_file_is_unchanged_by_the_identity_rule(tc_file, monkeypatch):
    """正式方法的档位根（整体流结构和 SEG 互斥）：条件集合仍只有 TC；学习率除数这类沿用标定的开关也不改它。"""
    formal(monkeypatch, "3m")
    tc_file()
    assert calibration.calibrated_conditions() == (TC,)
    monkeypatch.setenv(checks.LR_DIVISOR_ENV, "3")
    assert calibration.calibrated_conditions() == (TC,) and not checks.condition_allowed(TC)
    with pytest.raises(ValueError, match="学习率除数"):
        comparison.build_condition(TC, CPU)


# ---------- 3. A4：TF 加一致性 ----------

@pytest.mark.parametrize("space", ("inv-nyq", None))
def test_tf_consistency_is_the_tier_tf_with_both_calibrated_terms(tc_file, monkeypatch, space):
    formal(monkeypatch, "1m", space)
    tc_file()
    tf, tf_loss = comparison.build_condition("matched_transformer", CPU)
    model, loss = comparison.build_condition(TC, CPU)
    assert type(model) is type(tf) and model.spec == tf.spec
    assert all(torch.equal(a, b) for a, b in zip(_state(model).values(), _state(tf).values()))   # 初值逐位相同
    protocol = comparison.loss_config_from_protocol(checks.load_protocol()["loss"])
    assert protocol.time_consistency == "structure" and protocol.time_weight == 0.                # LF：PO 的时间一致性靠结构
    assert loss == replace(protocol, time_consistency="loss", time_weight=LAMBDA_T, space_weight=LAMBDA_S)
    assert loss.space_consistency_form == ("invariant" if space else "squared")                  # 和 LF 同一个空间项形式
    assert loss.temporal_partition == "dyadic"
    snapshot = training._loss_config(loss, "full")
    assert "time_consistency" not in snapshot and (snapshot.get("space_consistency_form") == "invariant") == bool(space)


def test_tf_consistency_loss_keeps_older_variants():
    from po_jepa.losses import LossConfig
    loss = comparison.loss_config_from_protocol(checks.load_protocol()["loss"])
    assert isinstance(loss, LossConfig) and addon_conditions.tf_consistency_loss(loss) is loss    # 本来就是 loss：原样返回


def test_jepa_only_model_for_the_tf_calibration(lf_cal, monkeypatch):
    formal(monkeypatch, "1m")
    model, loss = calibrate._jepa_only(TC, CPU)
    tf, _ = comparison.build_condition("matched_transformer", CPU)
    assert all(torch.equal(a, b) for a, b in zip(_state(model).values(), _state(tf).values()))
    assert (loss.time_weight, loss.space_weight, loss.time_consistency) == (0., 0., "loss")
    assert loss.space_consistency_form == "invariant"
    training._loss_config(loss, "no_consistency")


def _perturbed(model, seed=3):
    """TF 的 p_out 零初始化，一致性项初值恰为 0；扰动全部参数后再看梯度。"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g)*.02)
    return model


def test_generic_spatial_predictions_with_raw_target(tc_file, monkeypatch):
    """不给 raw_target 时和以前逐位相同；给了多 coarse_start = RZ、reference_energy = mean((RZ* − RZ)²)；尺度不变空间项和手算一致。"""
    formal(monkeypatch, "1m")
    tc_file()
    model, loss = comparison.build_condition(TC, CPU)
    model = _perturbed(model).eval()
    batch = _batch([2., 4.], seed=5)
    with torch.no_grad():
        plain = generic_spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer)
        rich = generic_spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer,
                                           raw_target=batch.raw_target)
    for name in ("restricted_prediction", "coarse_prediction", "difference"):
        assert torch.equal(getattr(plain, name), getattr(rich, name))
    assert plain.coarse_start is None and plain.reference_energy is None
    rz = apply_spatial_transfer(batch.raw_z, batch.transfer)
    assert torch.equal(rich.coarse_start, rz)
    energy = (apply_spatial_transfer(batch.raw_target, batch.transfer).double()-rz.double()).square().mean(dim=(1, 2))
    torch.testing.assert_close(rich.reference_energy, energy, rtol=0, atol=0)
    got = spatial_consistency_loss(rich, config=loss).per_sample
    a = rich.restricted_prediction.double()-rz.double()
    b = rich.coarse_prediction.double()-rz.double()
    want = (a-b).square().mean(dim=(1, 2))/(a.square().mean(dim=(1, 2))+b.square().mean(dim=(1, 2))+spatial_invariant_epsilon(energy))
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-12)
    with pytest.raises(ValueError, match="raw_target"):                            # 尺度不变形式没有 raw_target 时报错，不悄悄退回
        spatial_consistency_loss(plain, config=loss)


def test_one_tf_consistency_training_step_in_the_formal_root(tc_file, monkeypatch):
    formal(monkeypatch, "1m")
    tc_file()
    model, loss = comparison.build_condition(TC, CPU)
    _perturbed(model).train()
    optimizer = comparison.make_optimizer(model)
    batch = _batch([1., 2.])
    before = _state(model)
    result, scales = comparison._observed_update(TC, model, optimizer, batch, loss, 0)
    assert result.completed_steps == 1 and all(v is None or math.isfinite(v) for v in result.loss_values.values())
    assert result.loss_values["time"] > 0 and result.loss_values["space"] > 0
    assert len(scales) == addon_conditions.expected_readouts(TC, model, loss_config=loss, batch=batch, step=0)
    assert any(not torch.equal(p, before[n]) for n, p in model.state_dict().items())


def test_tf_gradient_norms_for_the_calibration(lf_cal, monkeypatch):
    formal(monkeypatch, "1m")
    model, loss = calibrate._jepa_only(TC, CPU)
    _perturbed(model).train()
    batch = _batch([2., 4.], seed=7)
    norms = calibration.generic_gradient_norms(model, batch, loss_config=loss, step=0)
    assert set(norms) == {"jepa", "time", "space", "grad_jepa", "grad_time", "grad_space"}
    assert all(math.isfinite(v) for v in norms.values()) and norms["grad_time"] > 0 and norms["grad_space"] > 0
    assert 0 <= norms["space"] <= 2                                                 # 尺度不变形式的值域


def test_check_addon_in_the_formal_root(lf_cal, monkeypatch, tmp_path):
    formal(monkeypatch, "1m")
    report, built = _run_check_addon(monkeypatch, tmp_path)
    assert list(report["conditions"]) == [TC] and built == ["matched_transformer"]
    main_structure(monkeypatch, "1m")                                                # 现结构档位：TF 加一致性也进来
    report, built = _run_check_addon(monkeypatch, tmp_path)
    assert list(report["conditions"]) == ["po_jepa_time_only", "po_jepa_space_only", TC, RS]
    assert built == ["po_jepa_full", "matched_transformer"]


# ---------- 3b. share_combined（方案线程 2026-12-16 要的只记录字段，Stage 1 相对判法预登记 §4.3“A4 另报”） ----------

def _flat(gradients):
    return torch.cat([g.double().flatten() for g in gradients if g is not None])


def test_tf_share_combined_is_the_norm_of_the_weighted_sum(tc_file, monkeypatch):
    """TC 的测量记录：share_combined = ‖a_t g_t + a_s g_s‖/‖g_jepa‖（拼成长向量独立算）、余弦同理；其余键和不加字段时
    （generic_gradient_norms + 原公式）逐位相同；不改参数、不写 .grad、不碰随机数。"""
    formal(monkeypatch, "1m")
    tc_file()
    model, loss = comparison.build_condition(TC, CPU)
    _perturbed(model).train()
    batch = _batch([1., 2.], seed=5)
    interval = checks.load_protocol()["monitoring"]["consistency_interval"]
    completed = 2*interval
    before, rng = _state(model), torch.get_rng_state()
    record = addon_conditions.consistency_share(TC, model, batch, loss, completed)
    assert torch.equal(rng, torch.get_rng_state()) and all(p.grad is None for p in model.parameters())
    assert all(torch.equal(p, before[n]) for n, p in model.state_dict().items())
    norms = calibration.generic_gradient_norms(model, batch, loss_config=loss, step=completed-1)
    scale = training.consistency_warmup_scale(loss, completed)
    old = dict(**norms, warmup_scale=scale, share={k: w*scale*norms["grad_"+k]/norms["grad_jepa"]
                                                    for k, w in (("time", loss.time_weight), ("space", loss.space_weight))})
    assert {k: v for k, v in record.items() if k not in ("share_combined", "cosine_time_space")} == old
    _, gradients = calibration.generic_gradients(model, batch, loss_config=loss, step=completed-1)
    g_t, g_s, g_j = (_flat(gradients[k]) for k in ("time", "space", "jepa"))
    a_t, a_s = loss.time_weight*scale, loss.space_weight*scale
    assert a_t > 0 and a_s > 0
    expected = float(torch.linalg.vector_norm(a_t*g_t+a_s*g_s)/torch.linalg.vector_norm(g_j))
    assert record["share_combined"] == pytest.approx(expected, rel=1e-10)
    assert record["cosine_time_space"] == pytest.approx(float(F.cosine_similarity(g_t, g_s, dim=0)), rel=1e-10)
    assert record["share_combined"] <= record["share"]["time"]+record["share"]["space"]+1e-12   # 三角不等式
    # 标定那一行另记内积，Gram 展开和长向量算的一致
    row = calibrate._gradient_norms(TC, model, batch, loss, completed-1)
    assert {k: v for k, v in row.items() if k != "grad_time_space_dot"} == norms
    assert row["grad_time_space_dot"] == pytest.approx(float(g_t@g_s), rel=1e-10)
    assert calibrate.combined_share(row, a_t, a_s) == pytest.approx(expected, rel=1e-8)


def test_tf_training_is_bitwise_the_same_with_the_record(tc_file, monkeypatch):
    """两步 TC 训练，中间量一次 share_combined 和不量的参数、AdamW 状态逐位相同。"""
    formal(monkeypatch, "1m")
    tc_file()
    model, loss = comparison.build_condition(TC, CPU)
    _perturbed(model).train()
    plain = copy.deepcopy(model)
    batches = [_batch([1., 2.], seed=1), _batch([2., 4.], seed=2)]
    interval = checks.load_protocol()["monitoring"]["consistency_interval"]

    def run(m, record):
        optimizer = comparison.make_optimizer(m)
        torch.manual_seed(11)
        for step, batch in enumerate(batches):
            comparison._observed_update(TC, m, optimizer, batch, loss, step)
            if record:
                assert addon_conditions.consistency_share(TC, m, batch, loss, interval)["share_combined"] > 0
        return optimizer

    optimizer, plain_optimizer = run(model, True), run(plain, False)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), plain.state_dict().values()))
    torch.testing.assert_close(optimizer.state_dict(), plain_optimizer.state_dict(), rtol=0, atol=0)


def test_lf_full_share_combined_is_the_space_share(lf_cal, monkeypatch):
    """A1（LF 下 λ_t = 0、时间支路不算）：share_combined 就是 share.space（只差求和舍入），余弦 None。"""
    formal(monkeypatch, "1m")
    model, loss = comparison.build_condition("po_jepa_full", CPU)
    model.train()
    interval = checks.load_protocol()["monitoring"]["consistency_interval"]
    record = monitors.consistency_record("po_jepa_full", model, _batch([1., 2.]), loss, 2*interval, interval=interval,
                                         fallback=comparison.consistency_share)
    assert record["share"]["time"] == 0 and record["cosine_time_space"] is None
    assert record["share_combined"] == pytest.approx(record["share"]["space"], rel=1e-12)


def test_summary_takes_the_median_and_none_when_absent(tmp_path):
    (tmp_path/"updates").mkdir()
    rows = [(1, .9), (400, .3), (500, None), (600, .1), (700, .2)]                  # 第 1 步在预热内；None = 这一点没记
    for step, value in rows:
        record = dict(warmup_scale=1., share=dict(time=.1, space=.1), groups={})
        if value is not None:
            record["share_combined"] = value
        (tmp_path/"updates"/f"{step:04d}.json").write_text(json.dumps(dict(completed_updates=step, losses={},
                                                                           consistency_gradient=record)), encoding="utf-8")
    from types import SimpleNamespace
    loss = SimpleNamespace(consistency_warmup_updates=200)                        # monitor_curves 只读这一项
    summary = monitors.monitor_curves(tmp_path, TC, loss, .05, ("time", "space"))
    assert summary["consistency"]["median_share_combined"] == pytest.approx(.2)
    for path in (tmp_path/"updates").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["consistency_gradient"].pop("share_combined", None)
        path.write_text(json.dumps(row), encoding="utf-8")
    (tmp_path/monitors.CURVES_FILE).unlink()                                        # 曲线文件只写一次，不覆盖
    assert monitors.monitor_curves(tmp_path, "po_jepa_rollout_sup", loss, .05, ("space",))["consistency"]["median_share_combined"] is None


# ---------- 4. A6：JEPA-WM 按档放大 ----------

@pytest.mark.parametrize("scale", ("1m", "3m", "10m", "30m"))
@pytest.mark.parametrize("root", ("current", "formal"))
def test_jepa_wm_matches_each_tier(lf_cal, monkeypatch, scale, root):
    formal(monkeypatch, scale) if root == "formal" else main_structure(monkeypatch, scale)
    state = torch.get_rng_state()
    chosen = comparison.choose_jepa_wm()
    assert torch.equal(state, torch.get_rng_state())                                # 选法不碰全局随机状态
    tf = checks.scale_tier()["transformer"]
    po = comparison.parameter_counts(checks.build_full_model(checks.load_protocol(), CPU))["total"]
    spec = ac_baseline.ACSpec(**chosen["selected"])
    assert (spec.width, spec.heads, spec.depth, spec.conditioning, spec.context_frames) == (
        tf["width"], tf["heads"], tf["layers"], "adaln", 3)
    assert chosen["mlp_hidden"] == EXPECTED_HIDDEN[scale] and int(spec.width*spec.mlp_ratio) == chosen["mlp_hidden"]
    assert chosen["po_parameters"] == po and chosen["matched"] and abs(chosen["transformer_parameters"]-po)*100 <= po
    assert chosen["transformer_parameters"] == min((r["parameters"] for r in chosen["candidates"]), key=lambda n: abs(n-po))
    assert comparison.ac_spec(WM) == spec
    assert comparison.ac_spec("vjepa2_ac_small") == ac_baseline.SMALL             # 别的 AC 类不跟档位走（TIERDW 起 dino_wm_small 也跟档位，另见 test_tierdw）


def test_base_scale_jepa_wm_and_preregistration_unchanged(monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    assert comparison.choose_jepa_wm() is None and comparison.ac_spec(WM) == ac_baseline.JEPA_WM_SMALL
    registration, _, _ = comparison.preregister()
    assert "jepa_wm_scale" not in registration and registration["ac_parameters"][WM] == 228_064
    assert registration["ac_baselines"][WM] == ac_baseline.describe(WM)


def test_tier_preregistration_and_build_agree(lf_cal, monkeypatch):
    formal(monkeypatch, "1m")
    registration, sequence, _ = comparison.preregister()
    chosen = registration["jepa_wm_scale"]
    assert chosen == comparison.choose_jepa_wm() and chosen["mlp_hidden"] == 120
    assert registration["ac_parameters"][WM] == chosen["transformer_parameters"]
    assert registration["wm_parameter_match"][WM] == comparison.parameter_match(chosen["po_parameters"], chosen["transformer_parameters"])
    assert registration["ac_baselines"][WM]["spec"] == chosen["selected"]
    assert chosen["scale_baselines_config_sha256"] == cache.file_sha(ROOT/"configs/train/scale_baselines.yaml")
    model, loss = comparison.build_condition(WM, CPU)
    assert ac_baseline.spec_snapshot(model.spec) == chosen["selected"] and model.ac_info["spec"] == chosen["selected"]
    assert model.ac_info["parameters"] == chosen["transformer_parameters"]
    assert (loss.time_weight, loss.space_weight) == (0., 0.)
    comparison._validate_registration(WM, model, sequence, registration)   # AC 分支：实际计数等于预登记、序列和源码相同


def _tier_clips(width=1408, tokens=64, seed=21):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 4, tokens, width, generator=g), torch.rand(2, 3, 2, generator=g)-.5


@pytest.mark.parametrize("scale", ("1m", "3m"))
def test_tier_jepa_wm_trains_and_rolls_out(lf_cal, monkeypatch, scale):
    """头宽 30（1m）、32（3m）的 3 轴 RoPE 能跑；一步训练（teacher forcing + 2 步滚动）每个参数都动；8×8 网格的前向和滚动一致。"""
    formal(monkeypatch, scale)
    model, info = ac_training.build(WM, CPU)
    optimizer = ac_training.make_optimizer(model, WM)
    clips, actions = _tier_clips()
    loss = comparison.loss_config_from_protocol(checks.load_protocol()["loss"])
    loss = replace(loss, time_weight=0., space_weight=0.)
    before = [p.detach().clone() for p in model.parameters()]
    # 8×8：_wm_losses 按 16×16 写死网格，这里直接核 predict_frames 和前向
    h = F.layer_norm(clips, (1408,))
    z = model.predict_frames(h[:, :3], actions, 8, 8)
    assert z.shape == h[:, 1:].shape and torch.isfinite(z).all()
    clips16, actions16 = _tier_clips(tokens=256)
    result, lr = ac_training.train_step(WM, model, optimizer, clips16, actions16, loss, 0)
    assert result.completed_steps == 1 and lr > 0 and math.isfinite(result.loss_values["total"])
    assert {"ac_teacher_forcing", "ac_rollout"} <= set(result.loss_values)
    assert all(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_scale_baselines_config_is_checked(lf_cal, monkeypatch, tmp_path):
    formal(monkeypatch, "1m")
    good = yaml.safe_load((ROOT/comparison.SCALE_BASELINES_CONFIG).read_text(encoding="utf-8"))
    bad_cases = [dict(good, schema_version=1), dict(good, extra=1),   # TIERDW：schema 1 → 2，旧版本号拒绝
                 dict(good, jepa_wm_small={k: v for k, v in good["jepa_wm_small"].items() if k != "30m"}),
                 dict(good, jepa_wm_small=dict(good["jepa_wm_small"], **{"1m": {"mlp_hidden_candidates": [112, 120]}})),
                 dict(good, jepa_wm_small=dict(good["jepa_wm_small"], **{"1m": {"mlp_hidden_candidates": [112, 112, 120]}})),
                 dict(good, jepa_wm_small=dict(good["jepa_wm_small"], **{"1m": {"mlp_hidden_candidates": [8, 16, 24]}}))]
    root = tmp_path/"root"
    (root/"configs/train").mkdir(parents=True)
    monkeypatch.setattr(comparison, "ROOT", root)
    for i, case in enumerate(bad_cases):
        (root/comparison.SCALE_BASELINES_CONFIG).write_text(yaml.safe_dump(case), encoding="utf-8")
        with pytest.raises(ValueError, match="mlp_hidden_candidates|must be schema_version|配不上"):
            comparison.choose_jepa_wm()


def test_adaln_spec_checks_the_hidden_width():
    spec = ac_baseline.adaln_spec(width=192, heads=6, depth=6, mlp_hidden=160)
    assert spec.mlp_ratio == 160/192 and spec.conditioning == "adaln" and spec.context_frames == 3
    assert ac_baseline.ACPredictor(spec).core.predictor_blocks[0].mlp.fc1.out_features == 160
    lossy = next((w, h) for w in range(2, 400) for h in range(1, 3*w) if int(w*(h/w)) != h)
    with pytest.raises(ValueError, match="is not reproduced"):
        ac_baseline.adaln_spec(width=lossy[0], heads=1, depth=1, mlp_hidden=lossy[1])
    with pytest.raises(ValueError):
        ac_baseline.adaln_spec(width=192, heads=6, depth=0, mlp_hidden=160)


def test_v7load_reads_tier_jepa_wm_with_the_tier_spec(lf_cal, monkeypatch):
    from po_jepa.runtime.addon import v7load
    formal(monkeypatch, "1m")
    model, loss = comparison.build_condition(WM, CPU)
    spec = ac_baseline.spec_snapshot(model.spec)
    assert spec != ac_baseline.spec_snapshot(ac_baseline.JEPA_WM_SMALL)
    record = v7load._payload_family(WM, dict(schema=v7load.AC_SCHEMA, condition=WM, spec=spec), model, loss)
    assert record["spec"] == spec
    with pytest.raises(ValueError, match="spec differs"):                           # 基础档规格的检查点读不进档位任务
        v7load._payload_family(WM, dict(schema=v7load.AC_SCHEMA, condition=WM,
                                        spec=ac_baseline.spec_snapshot(ac_baseline.JEPA_WM_SMALL)), model, loss)


# ---------- 5. run.py ----------

def test_run_py_takes_the_tier_baselines(monkeypatch, tmp_path):
    run = load_module(ROOT/"run.py", "run_tierb")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append((argv, env)) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "20000",
              "--device", "cpu"]
    structure = ["--temporal-partition", "dyadic", "--readout-init", "xavier", "--modes", "16", "--complement", "shared",
                 "--readout-inverse", "b", "--bounded-expansion", "be"]
    lf = [*structure, "--structure", "lf", "--space-structure", "inv-nyq"]
    good = [["calibrate-addon", *common, *lf, "--scale", "3m", "--base-calibration", "local"],
            ["check-addon", *common, *lf, "--scale", "3m", "--base-calibration", "local"],
            *[["run", *common, *lf, "--scale", "3m", "--condition", c, "--seed", "1703"]
              for c in ("matched_transformer", TC, WM, "dino_wm_small", "identity", "po_jepa_full")],   # TIERDW：DINO-WM 也收
            *[["transfer", *common, *lf, "--scale", "3m", "--condition", c, "--test-variant", "gain=2",
               *([] if c == "identity" else ["--training-run", str(tmp_path)])]
              for c in ("matched_transformer", TC, WM, "identity")],
            ["run", *common, *structure, "--structure", "lf", "--space-structure", "inv-nyq-dg", "--scale", "1m",
             "--condition", "identity", "--seed", "1703"],
            ["transfer", *common, *structure, "--structure", "lf", "--space-structure", "inv-nyq-dg", "--scale", "1m",
             "--condition", "identity", "--test-variant", "gain=2"],
            ["run", *common, *structure, "--scale", "1m", "--condition", TC, "--seed", "1703"],
            ["run", *common, *structure, "--scale", "1m", "--condition", WM, "--seed", "1703"]]
    for i, argv in enumerate(good):
        assert run.main([*argv, "--output", str(tmp_path/f"ok{i}")]) == 0, argv
    n = len(seen)
    bad = [["run", *common, *lf, "--condition", TC, "--seed", "1703"],                         # 基础规模的 LF 根照旧拒绝
           ["calibrate-addon", *common, *lf, "--base-calibration", "local"],
           ["run", *common, *lf, "--condition", "identity", "--seed", "1703"],
           ["equal-step", *common, *lf, "--scale", "3m", "--condition", TC],
           ["run", *common, *lf, "--scale", "3m", "--condition", "vjepa2_ac_small", "--seed", "1703"],   # TIERDW 前这里是 dino_wm_small
           ["run", *common, *lf, "--scale", "3m", "--condition", RS, "--seed", "1703"],
           ["run", *common, *structure, "--condition", WM, "--seed", "1703"],                   # BE 基础规模照旧拒绝
           ["check", *common, *lf, "--scale", "3m", "--condition", "identity"]]
    for i, argv in enumerate(bad):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(tmp_path/f"bad{i}")])
    assert len(seen) == n

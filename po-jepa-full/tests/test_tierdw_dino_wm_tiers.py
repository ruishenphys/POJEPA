"""TIERDW（2026-12-20，Jerry 00:49 UTC 定 JEPA-WM、DINO-WM 都做同档位版本、进 Stage 1 必需档；docs/segments/TIERDW.md）：
DINO-WM 参数匹配版（dino_wm_small）在规模档位下按档放大。

核：
① 放行：档位下（现结构根、Stage 1 正式方法的整体流 + 空间一致性结构根）能建 dino_wm_small；基础规模照旧拒绝；
② 选法：宽、头、层取同档 TF，每头维数 = 宽 / 头，动作嵌入 10 维、上下文 3 帧、特征拼接；前馈按参数差最小在三个候选里选，差 ≤ 1%；
   不碰全局随机状态；jepa_wm_small 的选法不变（TIERB 的数）；
③ 建模型、预登记、跨版本读检查点用同一个规格；基础规模逐键不变；
④ 训练一步（只做 teacher forcing，4 帧片段）每个参数都动，8×8 网格能前向；
⑤ 配置文件核对、feature_spec 的输入核对、run.py 放行和拒绝、scale_table 的表。
"""
import math
import os
import subprocess
from dataclasses import replace

import pytest
import torch
import yaml
from torch.nn import functional as F

from po_jepa import ac_baseline
from po_jepa.runtime import ac_training, cache, checks, comparison

from test_inv_readout_inverse import CPU, ENVS, ROOT, load_module
from test_scale import main_structure, v20000  # noqa: F401  (fixture)
from test_tierb_tier_baselines import EXPECTED_HIDDEN as JEPA_WM_HIDDEN
from test_tierb_tier_baselines import formal, lf_cal  # noqa: F401  (fixture)

DW = "dino_wm_small"
# 各档按“参数差最小”应选中的前馈隐层宽（现结构 be 和整体流 lf + inv-nyq 两个根相同；tools/scale_table.py --dino-wm 也打印）
EXPECTED_HIDDEN = {"1m": 424, "3m": 688, "10m": 1496, "30m": 2360}
EXPECTED_PARAMETERS = {"1m": 1_035_114, "3m": 3_152_634, "10m": 10_023_414, "30m": 30_478_782}


def _count(spec):
    with torch.random.fork_rng(devices=[]):
        return ac_baseline.parameter_count(ac_baseline.ACPredictor(spec))


def _analytic_count(width, heads, depth, hidden, encoder=1408, action=2, embed=10):
    """DinoWMCore 按层手算：predictor_embed、action_encoder、每层（LN + qkv 无偏置 + 输出投影 + LN + 前馈）、末尾 LN、predictor_proj。"""
    d, inner = width+embed, width  # 每头维数 = 宽 / 头，所以 heads × head_dim = 宽
    per_layer = 2*d+3*d*inner+(inner*d+d)+2*d+(d*hidden+hidden)+(hidden*d+d)
    return (encoder*width+width)+(action*embed+embed)+depth*per_layer+2*d+(width*encoder+encoder)


# ---------- 1. 放行 ----------

@pytest.mark.parametrize("scale", ("1m", "3m", "10m", "30m"))
@pytest.mark.parametrize("root", ("current", "formal", "formal-dg"))
def test_tiers_take_dino_wm(lf_cal, monkeypatch, scale, root):
    if root == "current":
        main_structure(monkeypatch, scale)
    else:
        formal(monkeypatch, scale, "inv-nyq-dg" if root == "formal-dg" else "inv-nyq")
    assert checks.condition_allowed(DW)
    checks.require_scale_allowed(DW)
    checks.require_bounded_expansion_allowed(DW)
    assert DW in checks.SCALE_BASELINE_CONDITIONS and DW in checks.TIER_ROOT_BASELINE_CONDITIONS


def test_base_scale_still_refuses_dino_wm(lf_cal, monkeypatch):
    main_structure(monkeypatch)                                                    # BE 基础规模
    assert not checks.condition_allowed(DW)
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf")                                 # LF 基础规模
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "inv-nyq")
    assert not checks.condition_allowed(DW)


@pytest.mark.parametrize("env, value", [(checks.COMPLEMENT_EIGENVALUE_ENV, "unit"), (checks.LR_DIVISOR_ENV, "3")])
def test_po_only_switches_still_refuse_dino_wm(lf_cal, monkeypatch, env, value):
    formal(monkeypatch, "3m")
    monkeypatch.setenv(env, value)
    assert not checks.condition_allowed(DW)


# ---------- 2. 选法 ----------

@pytest.mark.parametrize("scale", ("1m", "3m", "10m", "30m"))
@pytest.mark.parametrize("root", ("current", "formal"))
def test_dino_wm_matches_each_tier(lf_cal, monkeypatch, scale, root):
    formal(monkeypatch, scale) if root == "formal" else main_structure(monkeypatch, scale)
    state = torch.get_rng_state()
    chosen = comparison.choose_dino_wm()
    assert torch.equal(state, torch.get_rng_state())                                # 选法不碰全局随机状态
    tf = checks.scale_tier()["transformer"]
    po = comparison.parameter_counts(checks.build_full_model(checks.load_protocol(), CPU))["total"]
    spec = ac_baseline.ACSpec(**chosen["selected"])
    assert (spec.width, spec.heads, spec.depth, spec.head_dim) == (tf["width"], tf["heads"], tf["layers"], tf["width"]//tf["heads"])
    assert (spec.conditioning, spec.action_embed_dim, spec.context_frames, spec.action_dim, spec.state_input) == (
        "feature", 10, 3, 2, "learned_constant")                                    # 配方的其余部分和基础档相同
    assert spec == ac_baseline.feature_spec(width=tf["width"], heads=tf["heads"], depth=tf["layers"], mlp_hidden=chosen["mlp_hidden"])
    assert chosen["mlp_hidden"] == EXPECTED_HIDDEN[scale] == spec.mlp_hidden
    assert chosen["transformer_parameters"] == EXPECTED_PARAMETERS[scale] == _count(spec)
    assert _analytic_count(spec.width, spec.heads, spec.depth, spec.mlp_hidden) == EXPECTED_PARAMETERS[scale]   # 独立手算
    assert chosen["po_parameters"] == po and chosen["matched"] and abs(chosen["transformer_parameters"]-po)*100 <= po
    assert chosen["transformer_parameters"] == min((r["parameters"] for r in chosen["candidates"]), key=lambda n: abs(n-po))
    assert [r["mlp_hidden"] for r in chosen["candidates"]] == sorted(r["mlp_hidden"] for r in chosen["candidates"])
    assert comparison.ac_spec(DW) == spec
    assert comparison.choose_jepa_wm()["mlp_hidden"] == JEPA_WM_HIDDEN[scale]        # JEPA-WM 的选法不变（TIERB 的数）
    assert comparison.ac_spec("vjepa2_ac_small") == ac_baseline.SMALL


def test_base_scale_dino_wm_and_preregistration_unchanged(monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    assert comparison.choose_dino_wm() is None and comparison.ac_spec(DW) == ac_baseline.DINO_WM_SMALL
    registration, _, _ = comparison.preregister()
    assert "dino_wm_scale" not in registration and "jepa_wm_scale" not in registration
    assert registration["ac_parameters"][DW] == 227_486 and registration["ac_baselines"][DW] == ac_baseline.describe(DW)


def test_choose_wm_refuses_other_conditions(lf_cal, monkeypatch):
    formal(monkeypatch, "1m")
    for condition in ("vjepa2_ac_small", "matched_transformer"):
        with pytest.raises(ValueError, match="has no tier configuration"):
            comparison.choose_wm(condition)


# ---------- 3. 预登记、建模型、跨版本读 ----------

def test_tier_preregistration_and_build_agree(lf_cal, monkeypatch):
    formal(monkeypatch, "3m")
    registration, sequence, _ = comparison.preregister()
    chosen = registration["dino_wm_scale"]
    assert chosen == comparison.choose_dino_wm() and chosen["mlp_hidden"] == 688
    assert registration["jepa_wm_scale"] == comparison.choose_jepa_wm() and registration["jepa_wm_scale"]["mlp_hidden"] == 160
    assert registration["ac_parameters"][DW] == chosen["transformer_parameters"] == 3_152_634
    assert registration["wm_parameter_match"][DW] == comparison.parameter_match(chosen["po_parameters"], chosen["transformer_parameters"])
    assert registration["ac_baselines"][DW]["spec"] == chosen["selected"]
    assert registration["ac_baselines"][DW]["upstream_pred_type"] == "dino_wm"
    assert chosen["scale_baselines_config_sha256"] == cache.file_sha(ROOT/"configs/train/scale_baselines.yaml")
    model, loss = comparison.build_condition(DW, CPU)
    assert ac_baseline.spec_snapshot(model.spec) == chosen["selected"] and model.ac_info["spec"] == chosen["selected"]
    assert model.ac_info["parameters"] == chosen["transformer_parameters"]
    assert (loss.time_weight, loss.space_weight) == (0., 0.)
    comparison._validate_registration(DW, model, sequence, registration)   # AC 分支：实际计数等于预登记、序列和源码相同


def test_v7load_reads_tier_dino_wm_with_the_tier_spec(lf_cal, monkeypatch):
    from po_jepa.runtime.addon import v7load
    formal(monkeypatch, "1m")
    model, loss = comparison.build_condition(DW, CPU)
    spec = ac_baseline.spec_snapshot(model.spec)
    assert spec != ac_baseline.spec_snapshot(ac_baseline.DINO_WM_SMALL)
    record = v7load._payload_family(DW, dict(schema=v7load.AC_SCHEMA, condition=DW, spec=spec), model, loss)
    assert record["spec"] == spec
    with pytest.raises(ValueError, match="spec differs"):                           # 基础档规格的检查点读不进档位任务
        v7load._payload_family(DW, dict(schema=v7load.AC_SCHEMA, condition=DW,
                                        spec=ac_baseline.spec_snapshot(ac_baseline.DINO_WM_SMALL)), model, loss)


# ---------- 4. 训练一步 ----------

def _clips(tokens=256, seed=31):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 4, tokens, 1408, generator=g), torch.rand(2, 3, 2, generator=g)-.5


@pytest.mark.parametrize("scale", ("1m", "3m"))
def test_tier_dino_wm_trains_and_predicts(lf_cal, monkeypatch, scale):
    """头宽 30（1m）、32（3m）；一步训练（只做 teacher forcing）每个参数都动；8×8 网格的前向能跑、有限。"""
    formal(monkeypatch, scale)
    model, info = ac_training.build(DW, CPU)
    core = model.core
    assert core.dim == model.spec.width+10 and core.predictor_proj.in_features == model.spec.width
    assert ac_training.clip_frames(DW) == 4 and ac_training.WM_ROLLOUT_STEPS[DW] == 1 and ac_training.PEAK_LR[DW] == 5e-4
    optimizer = ac_training.make_optimizer(model, DW)
    loss = comparison.loss_config_from_protocol(checks.load_protocol()["loss"])
    loss = replace(loss, time_weight=0., space_weight=0.)
    clips, actions = _clips(tokens=64)
    h = F.layer_norm(clips, (1408,))
    z = model.predict_frames(h[:, :3], actions, 8, 8)
    assert z.shape == h[:, 1:].shape and torch.isfinite(z).all()
    before = [p.detach().clone() for p in model.parameters()]
    clips16, actions16 = _clips()
    result, lr = ac_training.train_step(DW, model, optimizer, clips16, actions16, loss, 0)
    assert result.completed_steps == 1 and lr > 0 and math.isfinite(result.loss_values["total"])
    assert "ac_teacher_forcing" in result.loss_values and "ac_rollout" not in result.loss_values
    assert all(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


# ---------- 5. 输入核对、配置、run.py、scale_table ----------

def test_feature_spec_checks_its_inputs():
    spec = ac_baseline.feature_spec(width=192, heads=6, depth=6, mlp_hidden=688)
    assert (spec.head_dim, spec.mlp_hidden, spec.action_embed_dim, spec.context_frames, spec.mlp_ratio) == (32, 688, 10, 3, 4.0)
    core = ac_baseline.ACPredictor(spec).core
    attention, feedforward = core.transformer.layers[0]
    assert len(core.transformer.layers) == 6 and core.dim == 202
    assert attention.to_qkv.out_features == 3*192 and attention.heads == 6 and feedforward.net[1].out_features == 688
    base = ac_baseline.feature_spec(width=64, heads=4, depth=1, mlp_hidden=176)
    assert base == ac_baseline.DINO_WM_SMALL                                         # 基础档就是同一条规则
    with pytest.raises(ValueError, match="not divisible"):
        ac_baseline.feature_spec(width=100, heads=6, depth=1, mlp_hidden=64)
    for bad in (dict(width=192, heads=6, depth=0, mlp_hidden=688), dict(width=192, heads=6, depth=6, mlp_hidden=0),
                dict(width=192., heads=6, depth=6, mlp_hidden=688)):
        with pytest.raises(ValueError):
            ac_baseline.feature_spec(**bad)


def test_scale_baselines_config_checks_the_dino_wm_block(lf_cal, monkeypatch, tmp_path):
    formal(monkeypatch, "1m")
    good = yaml.safe_load((ROOT/comparison.SCALE_BASELINES_CONFIG).read_text(encoding="utf-8"))
    assert good["schema_version"] == 2 and list(good) == ["schema_version", "jepa_wm_small", "dino_wm_small"]
    bad_cases = [{k: v for k, v in good.items() if k != DW},
                 dict(good, dino_wm_small={k: v for k, v in good[DW].items() if k != "10m"}),
                 dict(good, dino_wm_small=dict(good[DW], **{"3m": {"mlp_hidden_candidates": [680, 688]}})),
                 dict(good, dino_wm_small=dict(good[DW], **{"3m": {"mlp_hidden_candidates": [680, 680, 688]}})),
                 dict(good, dino_wm_small=dict(good[DW], **{"30m": {"mlp_hidden_candidates": [2360, 2368, -8]}})),
                 dict(good, dino_wm_small=dict(good[DW], **{"1m": {"mlp_hidden_candidates": [8, 16, 24]}}))]
    root = tmp_path/"root"
    (root/"configs/train").mkdir(parents=True)
    monkeypatch.setattr(comparison, "ROOT", root)
    for case in bad_cases:
        (root/comparison.SCALE_BASELINES_CONFIG).write_text(yaml.safe_dump(case, sort_keys=False), encoding="utf-8")
        for choose in (comparison.choose_dino_wm, comparison.choose_jepa_wm):   # 坏的 DINO-WM 块也让 JEPA-WM 的读取报错（整份文件一起核）
            if choose is comparison.choose_jepa_wm and case is bad_cases[-1]:
                continue                                                          # 候选够不着只是 DINO-WM 自己配不上
            with pytest.raises(ValueError, match="mlp_hidden_candidates|must be schema_version|配不上"):
                choose()


def test_run_py_takes_tier_dino_wm(monkeypatch, tmp_path):
    run = load_module(ROOT/"run.py", "run_tierdw")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append((argv, env)) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "20000",
              "--device", "cpu"]
    structure = ["--temporal-partition", "dyadic", "--readout-init", "xavier", "--modes", "16", "--complement", "shared",
                 "--readout-inverse", "b", "--bounded-expansion", "be"]
    lf = [*structure, "--structure", "lf", "--space-structure", "inv-nyq"]
    good = [*[["run", *common, *lf, "--scale", s, "--condition", DW, "--seed", "1703"] for s in ("1m", "3m", "10m", "30m")],
            ["transfer", *common, *lf, "--scale", "3m", "--condition", DW, "--test-variant", "gain=2", "--training-run", str(tmp_path)],
            ["run", *common, *structure, "--structure", "lf", "--space-structure", "inv-nyq-dg", "--scale", "3m", "--condition", DW,
             "--seed", "1704"],
            ["run", *common, *structure, "--scale", "1m", "--condition", DW, "--seed", "1703"]]
    for i, argv in enumerate(good):
        assert run.main([*argv, "--output", str(tmp_path/f"ok{i}")]) == 0, argv
        assert seen[-1][1]["PO_JEPA_SCALE"] in ("1m", "3m", "10m", "30m")
    n = len(seen)
    bad = [["run", *common, *lf, "--condition", DW, "--seed", "1703"],                         # 基础规模的 LF 根照旧拒绝
           ["run", *common, *structure, "--condition", DW, "--seed", "1703"],                   # BE 基础规模照旧拒绝
           ["equal-step", *common, *lf, "--scale", "3m", "--condition", DW]]
    for i, argv in enumerate(bad):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(tmp_path/f"bad{i}")])
    assert len(seen) == n


def test_scale_table_prints_the_dino_wm_rows(monkeypatch, capsys):
    table = load_module(ROOT/"tools/scale_table.py", "scale_table_tierdw")
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    saved = dict(os.environ)                                                       # jepa_wm_rows 直接改 os.environ（命令行工具），测完原样恢复
    try:
        rows = table.jepa_wm_rows(True, DW)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert [(r["scale"], r["jepa_wm"]["mlp_hidden"], r["jepa_wm_parameters"]) for r in rows] == [
        (s, EXPECTED_HIDDEN[s], EXPECTED_PARAMETERS[s]) for s in ("1m", "3m", "10m", "30m")]
    assert all(r["condition"] == DW and r["root"] == "lf+inv-nyq" and r["matched"] for r in rows)
    assert "DINO-WM 宽×层" in table.jepa_wm_markdown(rows)
    with pytest.raises(SystemExit):
        table.main(["--jepa-wm", "--dino-wm"])

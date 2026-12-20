"""SCALE（2026-12-04，规模阶梯）：宽度去写死、规模档位、2 万步日程、同规模 TF、任务表和入口。

设计：configs/train/scale.yaml 的说明，`unified-plan/painter/2026-12-04_painter-plan.md` §4。第一轮宽度下（不设 --scale）的逐位不变由
原有测试（test_be_bounded_expansion、test_painter、test_inv_readout_inverse、test_dynamics …）覆盖；这里核新增的部分。
"""
import json
import math
import os
import shlex
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from po_jepa import datasets
from po_jepa.dynamics import FIRST_ROUND_WIDTHS, WIDTH_FIELDS, DynamicsConfig, IntegratorConfig, ModalDynamics
from po_jepa.model import DYNAMIC_DIMS, PAINTER_SPEC, POJEPA, ProjectionConfig, painter_parameter_names
from po_jepa.runtime import checks, comparison, learning, training
from po_jepa.spectral import GraphConfig, GraphSpectrum

import test_inv_readout_inverse as inv
from test_be_bounded_expansion import BOUND, be_config
from test_inv_readout_inverse import CPU, ENVS, GRID, ROOT, SWITCHES, TOOLS, arg, durations, load_module

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402

E_WIDE = 160            # 互逆要 E ≥ d；d = 128 的小模型用 E = 160
WIDE = dict(dynamic_dim=128, condition_width=128, query_dim=64, spectral_bias_width=64, spatial_bias_width=64, action_hidden_width=128)
SMALL_PAINTER = dict(PAINTER_SPEC, width=24, layers=2, heads=3, feedforward=40)
# tools/scale_table.py 从代码算出的数（configs/train/scale.yaml 改了，这张表和运行包里的表要一起重生成）
EXPECTED = {"1m": (1_037_661, 480, 1_037_848), "3m": (3_143_973, 736, 3_139_072), "10m": (10_032_069, 1552, 10_020_048),
            "30m": (30_459_525, 2416, 30_454_160),
            "100m": (101_605_989, 4232, 101_569_440)}   # SCHED（2026-12-20）


def make_wide(seed=1703, widths=WIDE, painter=SMALL_PAINTER, encoder=E_WIDE, mode="position"):
    torch.manual_seed(seed)
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=encoder, fixed_modes=True)
    return POJEPA(ProjectionConfig(encoder, widths["dynamic_dim"], readout="residual", readout_inverse="b"), GraphSpectrum(graph),
                  ModalDynamics(be_config(mode, **widths)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]),
                  painter_spec=painter)


def perturb_wide(model, seed=5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.p_in.basis.add_(torch.randn(model.p_in.basis.shape, generator=g)*.05)
        model.p_in.log_scale.add_(torch.randn(model.dynamic_dim, generator=g)*.3)
        model.p_in.bias.copy_(torch.randn(model.dynamic_dim, generator=g)*.1)
        model.painter.head.weight.copy_(torch.randn(model.painter.head.weight.shape, generator=g)*.1)
        for p in model.dynamics.parameters():
            p.add_(torch.randn(p.shape, generator=g)*.02)
    return model


@pytest.fixture
def wide_inputs(monkeypatch):
    monkeypatch.setattr(inv, "E", E_WIDE)


# ---------- 1. 宽度：配置合同 ----------

def test_width_contract():
    base = {**checks.load_protocol()["model"]["dynamics"]}
    assert {k: base[k] for k in WIDTH_FIELDS} == FIRST_ROUND_WIDTHS and DYNAMIC_DIMS == (64, 128, 256, 512)
    DynamicsConfig(**base)                                                        # 第一轮 modal：照旧
    with pytest.raises(ValueError, match="token"):
        DynamicsConfig(**{**base, "condition_width": 96})                         # modal 只收第一轮宽度
    token = {**base, "forcing_space": "token"}
    for widths in (dict(dynamic_dim=96), dict(dynamic_dim=130), dict(query_dim=0), dict(action_hidden_width=True),
                   dict(spatial_bias_width=32.)):
        with pytest.raises(ValueError):
            DynamicsConfig(**{**token, **widths})
    for d in DYNAMIC_DIMS:
        assert DynamicsConfig(**{**token, **dict(WIDE, dynamic_dim=d)}).dynamic_dim == d
    for d in (2, 96, 1024):
        with pytest.raises(ValueError):
            ProjectionConfig(1408, d)
    with pytest.raises(ValueError, match="differs"):                             # 读入读出和动力学的宽度要相同
        POJEPA(ProjectionConfig(E_WIDE, 64, readout="residual", readout_inverse="b"),
               GraphSpectrum(GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E_WIDE,
                                         fixed_modes=True)),
               ModalDynamics(be_config("position", **WIDE)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]))
    with pytest.raises(ValueError, match="painter_spec"):                         # 画图部分规格只给 BE
        POJEPA(ProjectionConfig(E_WIDE, 64), GraphSpectrum(GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8)),
               ModalDynamics(DynamicsConfig(**base)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]),
               painter_spec=SMALL_PAINTER)
    with pytest.raises(ValueError, match="painter_spec"):
        make_wide(painter=dict(SMALL_PAINTER, heads=5))                           # 宽 24 不能被 5 整除
    with pytest.raises(ValueError, match="painter_spec"):
        make_wide(painter={k: v for k, v in SMALL_PAINTER.items() if k != "frequencies"})


def test_wide_shapes_and_parameter_names():
    model = make_wide()
    d, q, h, m = 128, 64, 128, 2
    shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    assert shapes["dynamics.condition_trunk.0.weight"] == (128, d+1)
    assert shapes["dynamics.gamma_head.weight"] == shapes["dynamics.omega_head.weight"] == (d//2, 128)
    assert shapes["dynamics.token_q.weight"] == shapes["dynamics.token_k.weight"] == (q, 2*d)
    assert shapes["dynamics.token_v.weight"] == (d, d)
    assert shapes["dynamics.token_b_net.0.weight"] == (h, d) and shapes["dynamics.token_b_net.2.weight"] == (d*m, h)
    assert shapes["dynamics.token_residual_net.0.weight"] == (h, 2*d+m) and shapes["dynamics.token_residual_net.2.weight"] == (d, h)
    assert shapes["dynamics.token_bias_net.0.weight"] == (64, 5)
    assert shapes["p_in.basis"] == (E_WIDE, d) and shapes["p_in.log_scale"] == (d,) and "p_out.free" not in shapes
    assert shapes["painter.latent.weight"] == (24, 2*d) and shapes["painter.read"] == (E_WIDE, 24)
    assert len(model.painter.body.layers) == 2 and model.painter_spec == SMALL_PAINTER
    training._parameters(model)                                                   # 名单按模型实际的画图部分层数
    maps, caps = model.dynamics.bounded_maps()
    assert [tuple(w.shape) for w in maps] == [(d, d), (h, d), (h, d), (d, h), (h, d), (d*m, h)]
    first = model.dynamics.token_residual_net[0].weight
    assert torch.equal(maps[1], first[:, :d]) and torch.equal(maps[2], first[:, d:2*d])            # Y 列、X 列各自限
    odd = ModalDynamics(be_config("position", **dict(WIDE, query_dim=40)))                 # 查询宽不等于 d/2 时照样按 query_dim
    assert odd.token_q.weight.shape == odd.token_k.weight.shape == (40, 2*d)


# ---------- 2. 宽度：数学性质在 d = 128 上照旧 ----------

def test_wide_restart_is_lossless_and_zero_duration_is_identity(wide_inputs):
    model = perturb_wide(make_wide())
    with torch.no_grad():
        exact, to_end, motion = inv.restart_errors(model)
        z = inv.make_z(2, seed=3)
        zero = model(z, inv.make_controls([1., 1.], seed=3), durations(0., 0.), GRID)
    assert (motion > 0).all() and exact.max() < 1e-5 and to_end.max() < 1e-5
    assert torch.equal(zero, z)


def test_wide_training_step_is_finite_and_reaches_the_new_widths(wide_inputs):
    model = perturb_wide(make_wide())
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.train()
    optimizer = training.make_optimizer(model)
    result = training.train_step(model, optimizer, inv.make_batch([1., 2., 4., 8.]), loss_config=inv.config(), completed_steps=3)
    assert set(result.loss_values) == learning.LOSS_NAMES and all(math.isfinite(v) for v in result.loss_values.values())
    after = dict(model.named_parameters())
    for name in ("dynamics.token_v.weight", "dynamics.token_residual_net.0.weight", "dynamics.gamma_head.weight",
                 "dynamics.token_b_net.2.weight", "p_in.log_scale", "painter.head.weight", "painter.latent.weight"):
        assert not torch.equal(after[name], before[name]), name
    trunk = after["dynamics.condition_trunk.0.weight"]
    assert torch.equal(trunk[:, 1:], before["dynamics.condition_trunk.0.weight"][:, 1:])   # BE：g 的 d 列梯度恒为 0
    for name in ("dynamics.token_q.weight", "dynamics.token_k.weight"):
        assert torch.equal(after[name], before[name]), name                                # position：Q、K 不参与计算


def test_wide_checkpoint_records_the_painter_spec(tmp_path, wide_inputs):
    from test_training import e06_provenance
    cfg = inv.config()
    def save(model, name):
        path = tmp_path/name
        digest = training.save_training_checkpoint(path, model=model, optimizer=training.make_optimizer(model), loss_config=cfg,
            condition="full", completed_steps=0, sampling_state=dict(kind="explicit_prepared_batches", next_batch_index=0,
                query_generator_state=torch.Generator().manual_seed(2703).get_state()), provenance=e06_provenance())
        return path, digest
    def load(path, digest, model):
        return training.load_training_checkpoint(path, expected_sha256=digest, model=model, optimizer=training.make_optimizer(model),
            loss_config=cfg, condition="full", expected_provenance=e06_provenance())
    source = perturb_wide(make_wide())
    path, digest = save(source, "wide.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["model_config"]["projection"]["painter"]["width"] == 24 and payload["model_config"]["projection"]["dynamic_dim"] == 128
    target = make_wide(seed=4)
    load(path, digest, target)
    assert all(torch.equal(p, dict(source.named_parameters())[n]) for n, p in target.named_parameters())
    for other in (make_wide(painter=dict(SMALL_PAINTER, feedforward=48)), make_wide(painter=dict(SMALL_PAINTER, layers=3))):
        with pytest.raises((ValueError, RuntimeError)):
            load(path, digest, other)


# ---------- 3. 规模档位：协议、TF、条件 ----------

def main_structure(monkeypatch, scale=None):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(checks.PARTITION_ENV, "dyadic")
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "shared")
    monkeypatch.setenv(checks.READOUT_INVERSE_ENV, "b")
    monkeypatch.setenv(checks.BOUNDED_EXPANSION_ENV, "be")
    if scale is not None:
        monkeypatch.setenv(checks.SCALE_ENV, scale)


@pytest.fixture
def v20000(monkeypatch, tmp_path):
    from po_jepa.runtime import workflow
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.UPDATES_ENV, "20000")
    old = datasets._set_for_tests(datasets.DatasetSpec("van_der_pol", 2000))
    monkeypatch.setattr(checks, "v7_calibration_path", lambda: tmp_path/"cal.yaml")
    workflow.write_v7_calibration(dict(sigma_z=1.0, time_weight=.03, space_weight=4.0, rho=1.0), "test")
    yield
    datasets._set_for_tests(old)


def test_default_has_no_scale_and_reads_no_scale_file(v20000, monkeypatch):
    main_structure(monkeypatch)
    read_text = Path.read_text
    def guarded(self, *a, **k):
        assert self.name != "scale.yaml", "base must not read the scale file"
        return read_text(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", guarded)
    assert "scale" not in checks.v7_variant() and checks.scale_tier() is None
    protocol = checks.load_protocol()
    assert "painter" not in protocol["model"] and protocol["model"]["projection"]["dynamic_dim"] == 64
    model = checks.build_full_model(protocol, CPU)
    assert model.painter_spec == PAINTER_SPEC and sum(p.numel() for p in model.parameters()) == 228_165
    monkeypatch.setenv(checks.SCALE_ENV, "base")
    assert checks.v7_variant() == dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                                       bounded_expansion="be", painter="on")


@pytest.mark.parametrize("scale", list(EXPECTED))
def test_tier_protocol_counts_and_matched_transformer(v20000, monkeypatch, scale):
    main_structure(monkeypatch, scale)
    variant = checks.v7_variant()
    assert variant["scale"] == scale and checks.variant_suffix(variant) == f"~dyadic~K16c~invb~be~paint~s{scale}"
    tier = yaml.safe_load((ROOT/"configs/train/scale.yaml").read_text(encoding="utf-8"))["tiers"][scale]
    protocol = checks.load_protocol()
    assert {k: protocol["model"]["dynamics"][k] for k in WIDTH_FIELDS} == tier["dynamics"]
    assert protocol["model"]["projection"]["dynamic_dim"] == tier["dynamics"]["dynamic_dim"]
    assert protocol["model"]["painter"] == tier["painter"]
    assert protocol["training"]["microbatch"] == 32 and protocol["training"]["updates_per_condition"] == 20000
    total, feedforward, tf_total = EXPECTED[scale]
    choice = comparison.choose_architecture()
    assert choice["po_parameters"] == total and choice["matched"] and choice["transformer_parameters"] == tf_total
    assert choice["selected"]["feedforward"] == feedforward == tier["transformer"]["feedforward_candidates"][1]
    assert (choice["selected"]["width"], choice["selected"]["heads"], choice["selected"]["layers"]) == (
        tier["transformer"]["width"], tier["transformer"]["heads"], tier["transformer"]["layers"])
    if scale in ("1m", "3m"):        # 大档构造要几秒到几十秒，条件的构造只在两个小档上走一遍（参数数已由 choose_architecture 核过）
        for condition in checks.SCALE_CONDITIONS:
            if condition == "painter_only":     # AUDIT1 #7：只有画图部分的参数数和规格由 test_painter_only 核
                continue
            model, loss = comparison.build_condition(condition, CPU)
            assert sum(p.numel() for p in model.parameters()) == (tf_total if condition == "matched_transformer" else total)
            assert (loss.time_weight > 0) == (condition == "po_jepa_full")
            if condition != "matched_transformer":
                assert model.painter_spec == dict(PAINTER_SPEC, **tier["painter"])
                training._parameters(model)
                snapshot = training._model_config(model)
                assert snapshot["projection"]["painter"]["width"] == tier["painter"]["width"]
        # SPLIT（2026-12-13）：两个单项消融 po_jepa_time_only、po_jepa_space_only 档位下也能建（tests/test_scale_split.py 核）；其余补跑条件照旧拒绝
        for condition in ("transformer_consistency", "koopman"):
            with pytest.raises(ValueError):
                comparison.build_condition(condition, CPU)
        # LSCORE：档位下另放行“不动”（identity，没有参数，阶梯主分数的分母）
        model, _ = comparison.build_condition("identity", CPU)
        assert isinstance(model, comparison.IdentityPredictor) and not list(model.parameters())


def test_scale_needs_the_main_structure(v20000, monkeypatch):
    for change in ({checks.BOUNDED_EXPANSION_ENV: "bec"}, {checks.READOUT_INVERSE_ENV: "a"}, {checks.MODES_ENV: "32"},
                   {checks.BOUNDED_EXPANSION_ENV: "off", checks.SPECTRAL_CAP_ENV: "1"}, {checks.SCALE_ENV: "300m"}):
        main_structure(monkeypatch, "1m")
        for name, value in change.items():
            monkeypatch.setenv(name, value)
        with pytest.raises(ValueError):
            checks.v7_variant()
    main_structure(monkeypatch, "1m")
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v6")
    with pytest.raises(ValueError, match="v7"):
        checks.v7_variant()


def test_scale_file_must_list_every_tier(v20000, monkeypatch, tmp_path):
    main_structure(monkeypatch, "1m")
    (tmp_path/"configs/train").mkdir(parents=True)
    text = (ROOT/"configs/train/scale.yaml").read_text(encoding="utf-8")
    monkeypatch.setattr(checks, "ROOT", tmp_path)
    for broken in (text.replace("  30m:", "  31m:"), text.replace("feedforward: 480}", "feedforward: 480, dropout: 0.1}")):
        (tmp_path/"configs/train/scale.yaml").write_text(broken, encoding="utf-8")
        with pytest.raises(ValueError, match="scale.yaml"):
            checks.scale_tier()


def test_20000_schedule_is_the_10000_one_stretched_twice():
    v7 = yaml.safe_load((ROOT/"configs/train/v7.yaml").read_text(encoding="utf-8"))["schedules"]
    a, b = v7[10000], v7[20000]
    assert checks.V7_UPDATES == (500, 2000, 10000, 20000, 40000, 60000)   # P2: 500 smoke tier; SCHED: 40000 / 60000
    assert b["training"] == dict(updates_per_condition=20000, microbatch=32)
    for block in ("loss", "validation", "early_stopping"):
        assert {k: (2*v if k != "patience_validations" else v) for k, v in a[block].items()} == b[block], block
    assert b["monitoring"] == dict(early_check_updates=2*a["monitoring"]["early_check_updates"],
                                   consistency_interval=2*a["monitoring"]["consistency_interval"])
    assert b["checkpoints"] == a["checkpoints"]


@pytest.mark.parametrize("updates,factor", [(40000, 2), (60000, 3)])
def test_long_schedules_are_the_20000_one_stretched(updates, factor):
    """SCHED（2026-12-20）：40000、60000 是 20000 档按 2、3 倍同比例拉长（微批 32 不变；patience 和检查点规则不变）：
    学习率预热 5%、一致性预热 10%、验证间隔 = 预算/20、早检和一致性间隔同比例。
    SCHED-fix1（Codex SCHED1 P1）：步数探测要跑满预算，所以这两档早停门槛 = 预算（不是预算/2），早停实际上不会触发。"""
    v7 = yaml.safe_load((ROOT/"configs/train/v7.yaml").read_text(encoding="utf-8"))["schedules"]
    a, b = v7[20000], v7[updates]
    assert b["training"] == dict(updates_per_condition=updates, microbatch=32)
    for block in ("loss", "validation"):
        assert {k: factor*v for k, v in a[block].items()} == b[block], block
    assert b["early_stopping"] == dict(min_updates=updates, patience_validations=a["early_stopping"]["patience_validations"])
    assert b["monitoring"] == {k: factor*v for k, v in a["monitoring"].items()}
    assert b["checkpoints"] == a["checkpoints"]
    assert (b["loss"]["lr_warmup_updates"], b["loss"]["consistency_warmup_updates"], b["validation"]["interval_updates"],
            b["early_stopping"]["min_updates"]) == (updates//20, updates//10, updates//20, updates)
    # 平坦的验证序列（第 0 步起每个验证点都不刷新最好值）：20000 档第 10000 步就停；这两档一直到预算用完都不停
    from po_jepa.runtime.comparison import early_stop_decision
    def flat(budget, every):
        return [dict(step=s, mean=1.0) for s in range(0, budget+1, every)]
    rows = flat(updates, b["validation"]["interval_updates"])
    assert not any(early_stop_decision(rows[:k], updates, b["early_stopping"])["stop"] for k in range(1, len(rows)+1))
    rows = flat(20000, a["validation"]["interval_updates"])
    assert [r["step"] for k, r in enumerate(rows) if early_stop_decision(rows[:k+1], 20000, a["early_stopping"])["stop"]][0] == 10000


def test_scale_table_tool_agrees(monkeypatch):
    for name in (*ENVS, checks.PROTOCOL_ENV, checks.UPDATES_ENV, "PO_JEPA_DATASET"):
        monkeypatch.delenv(name, raising=False)
    tool = load_module(TOOLS/"scale_table.py", "scale_table_t")
    monkeypatch.setattr(os, "environ", dict(os.environ))       # 工具在本进程里设环境变量，测完还原
    table = {r["scale"]: r for r in tool.rows()}
    assert table["base"]["po_parameters"] == 228_165 and table["base"]["transformer"]["feedforward"] == 224
    for scale, (total, feedforward, tf_total) in EXPECTED.items():
        assert (table[scale]["po_parameters"], table[scale]["transformer"]["feedforward"], table[scale]["transformer_parameters"]) == (
            total, feedforward, tf_total)
        assert table[scale]["relative_difference"] < .01 and table[scale]["painter_share"] > .85
    assert "| 10m | 10,032,069 |" in tool.markdown(list(table.values()))
    runbook = (ROOT/"SCALE_LADDER_RUNBOOK.md").read_text(encoding="utf-8")                  # 运行包里的表由工具生成，不手抄
    block = runbook.split("<!-- scale_table:begin -->\n")[1].split("\n<!-- scale_table:end -->")[0]
    assert block == tool.markdown(list(table.values()), english=True)


# ---------- 4. 入口、标签、任务表 ----------

def test_labels_and_job_env(tmp_path, monkeypatch):
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_scale")
    small = load_module(TOOLS/"summarize_small_validation.py", "summarize_sv_scale")
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                   bounded_expansion="be", painter="on", scale="10m")
    assert summary._variant_suffix(dict(variant=variant)) == checks.variant_suffix(variant) == "~dyadic~K16c~invb~be~paint~s10m"
    assert small.variant_label(variant) == "dyadic-invb-K16c-be-paint-s10m" == jobs.scale_root("10m").rsplit("/", 1)[1]
    plan = load_module(TOOLS/"plan_v7.py", "plan_v7_scale")
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_SCALE="30m"))
    job = dict(seed=1703, updates=20000, dataset="van_der_pol-2000", condition="po_jepa_full")
    for name, v in (("a", None), ("b", variant)):
        (tmp_path/name).mkdir()
        (tmp_path/name/"job.json").write_text(json.dumps(dict(job, **({"variant": v} if v else {}))))
        plan._job_env(tmp_path/name)
        assert os.environ["PO_JEPA_SCALE"] == ("10m" if v else "base")


def test_run_py_scale_flag(monkeypatch, tmp_path):
    import subprocess
    run = load_module(ROOT/"run.py", "run_scale")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "van_der_pol", "--trajectories", "2000", "--updates", "20000",
              "--device", "cpu"]
    structure = ["--complement", "shared", "--readout-inverse", "b", "--bounded-expansion", "be", "--scale", "3m"]
    for i, condition in enumerate(("po_jepa_full", "po_jepa_no_consistency", "matched_transformer")):
        assert run.main(["run", *common, *structure, "--condition", condition, "--output", str(tmp_path/f"o{i}")]) == 0
        assert (seen[-1]["PO_JEPA_SCALE"], seen[-1]["PO_JEPA_UPDATES"]) == ("3m", "20000")
    assert run.main(["calibrate", *common, *structure, "--output", str(tmp_path/"c")]) == 0
    assert run.main(["run", *common, *structure, "--condition", "identity", "--output", str(tmp_path/"id")]) == 0   # LSCORE
    assert (seen[-1]["PO_JEPA_SCALE"], seen[-1]["PO_JEPA_BOUNDED_EXPANSION"]) == ("3m", "be")
    # MS（2026-12-13）：补跑标定在档位下放行（不建 fixed_fourier；TIERB 起另标 TF 加一致性）
    assert run.main(["calibrate-addon", *common, *structure, "--output", str(tmp_path/"ca")]) == 0
    n = len(seen)
    for argv in (["evaluate", *common, *structure, "--condition", "identity", "--training-run", str(tmp_path)],  # identity 只收 run
                 ["run", *common, *structure, "--condition", "koopman"],   # SPLIT 起 po_jepa_space_only 放行，TIERB 起 TC 放行
                 ["run", *common, "--complement", "shared", "--readout-inverse", "b", "--bounded-expansion", "be",
                  "--condition", "identity"],                                  # 不带 --scale：BE 下照旧不收 identity
                 ["run", *common, "--complement", "shared", "--readout-inverse", "b", "--bounded-expansion", "be",
                  "--condition", "matched_transformer"],                      # 不带 --scale：BE 下照旧不收 TF
                 ["run", *common, *structure[:-1], "1g", "--condition", "po_jepa_full"]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(tmp_path/"bad")])
    monkeypatch.setenv("PO_JEPA_SCALE", "1m")                                 # 残留的档位：没写 --scale 的旧命令拦下
    for argv in (["calibrate", *common, "--complement", "shared", "--readout-inverse", "b", "--bounded-expansion", "be"],
                 ["run", *common, *structure, "--condition", "po_jepa_full"]):  # 写了 --scale 但和环境变量不同：也拦
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(tmp_path/"bad")])
    monkeypatch.setenv("PO_JEPA_SCALE", "base")
    assert run.main(["calibrate", *common, "--output", str(tmp_path/"o9")]) == 0
    assert len(seen) == n+1


def runs_of(lines):
    return [shlex.split(l) for l in lines if l.startswith("python run.py ")]


def test_scale_ladder_job_file(tmp_path):
    lines = jobs.job_lines("scale-ladder", scales=("1m", "30m"))
    python = runs_of(lines)
    sections = [l.split()[2] for l in lines if l.startswith("# =====")]
    assert sections == ["S30m-C", "S30m-C2", "S30m-D", "S30m-E", "S1m-C", "S1m-C2", "S1m-D", "S1m-E"]                 # 大档在前
    for a in python:
        assert all(a.count(flag) == 1 for flag in (*SWITCHES, "--scale")), a
        tier = arg(a, "--scale")
        assert arg(a, "--output").startswith(jobs.scale_root(tier)+"/") and arg(a, "--updates") == "20000"
        assert (arg(a, "--bounded-expansion"), arg(a, "--readout-inverse"), arg(a, "--complement"), arg(a, "--modes"),
                arg(a, "--spectral-cap"), arg(a, "--damping-floor"), arg(a, "--segment-truth")) == ("be", "b", "shared", "16", "none", "0", "0")
        assert arg(a, "--features-root") == f"../../features-v7/{arg(a, '--system')}-2000"
    runs = [(arg(a, "--scale"), arg(a, "--system"), arg(a, "--condition")) for a in python if a[2] == "run"]
    base_runs = lambda t: [(t, s, c) for c in ("po_jepa_full", "matched_transformer") for s in ("van_der_pol", "double_well")]
    # Jerry 12-04 20:06 UTC（排查清单 N1 甲）：只有 1m 档在 VdP、DW 各加 1 条无一致性对照，排在最后
    identity = lambda t: [(t, s, "identity") for s in ("van_der_pol", "double_well")]        # LSCORE：每档每场景一条，排在最后
    assert runs == [*base_runs("30m"), *identity("30m"), *base_runs("1m"), ("1m", "van_der_pol", "po_jepa_no_consistency"),
                    ("1m", "double_well", "po_jepa_no_consistency"), *identity("1m")]
    assert jobs.SCALE_NO_CONSISTENCY == dict(tiers=("1m",), scenes=("van_der_pol", "double_well"))
    assert not any(arg(a, "--condition") == "po_jepa_no_consistency" for t in ("3m", "10m", "30m")
                   for a in runs_of(jobs.job_lines("scale-ladder", scales=(t,))) if a[2] == "run")
    # 多种子时也只加一条（第一个种子）；场景里没有 VdP/DW 的（只补 AD）不加
    two = [a for a in runs_of(jobs.job_lines("scale-ladder", scales=("1m",), seeds=(1703, 1704))) if a[2] == "run"]
    assert [(arg(a, "--system"), arg(a, "--seed")) for a in two if arg(a, "--condition") == "po_jepa_no_consistency"] == [
        ("van_der_pol", "1703"), ("double_well", "1703")]
    assert not any(arg(a, "--condition") == "po_jepa_no_consistency"
                   for a in runs_of(jobs.job_lines("scale-ladder", scales=("1m",), scenes=("advection_diffusion",))))
    assert any("then 2 no-consistency controls" in l for l in lines if l.startswith("# ===== S1m-D"))
    assert sum(a[2] == "calibrate" for a in python) == 4 and sum(a[2] == "check" for a in python) == 2
    ad = jobs.job_lines("scale-ladder", scales=("10m",), scenes=("advection_diffusion",))
    assert {arg(a, "--system") for a in runs_of(ad)} == {"advection_diffusion"}
    assert any("summary-advection_diffusion" in l for l in ad)
    for kwargs in (dict(scales=("1g",)), dict(scales=("1m", "1m")), dict(scales=()), dict(scales=("1m",), scenes=("pendulum",)),
                   dict(scales=("1m",), method="painterstop")):
        with pytest.raises(ValueError):
            jobs.job_lines("scale-ladder", **kwargs)
    with pytest.raises(ValueError):
        jobs.job_lines("c3-stab", scales=("1m",))
    path = tmp_path/"jobs.txt"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    run_jobs = load_module(TOOLS/"run_jobs.py", "run_jobs_scale")
    assert [s["name"] for s in run_jobs.parse_sections(path)] == sections


def test_scale_ladder_lines_are_accepted_and_refuse_a_polluted_environment(tmp_path, monkeypatch):
    entry = load_module(ROOT/"run.py", "scale_run_py")
    seen = []
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    for argv in runs_of(jobs.job_lines("scale-ladder", scales=jobs.SCALE_TIERS)):
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, argv
        assert seen[-1]["PO_JEPA_SCALE"] == arg(argv, "--scale") and seen[-1]["PO_JEPA_BOUNDED_EXPANSION"] == "be"
        monkeypatch.setenv("PO_JEPA_SCALE", "1m" if arg(argv, "--scale") != "1m" else "3m")
        with pytest.raises(SystemExit) as error:
            entry.main(argv[2:])
        assert error.value.code == 2


# ---------- Codex SCALE1 意见 ----------

def test_map_names_follow_the_width_and_keep_the_first_round_labels():
    from po_jepa.dynamics import BOUNDED_MAPS, bounded_map_names
    assert bounded_map_names(64) == BOUNDED_MAPS     # 第一轮记录逐字不变
    assert bounded_map_names(256)[1:3] == ("token_residual_net.0[:, :256]", "token_residual_net.0[:, 256:512]")


def test_wide_learned_modal_blocks(wide_inputs):
    """modal_spectrum.learned_blocks 按模型的潜在宽读 [K, d/2] 的阻尼旋转块（以前写死 64/32，宽模型直接报错）。"""
    from po_jepa.runtime import modal_spectrum
    model = perturb_wide(make_wide()).eval()
    z = inv.make_z(1, seed=4)
    s = modal_spectrum.learned_blocks(model, z, GRID)
    with torch.no_grad():
        q = model.prepare_query(z, GRID)
    k = q.spectrum.basis.shape[2]
    gamma, c = q.dynamics.coefficients.gamma[0, :k], q.initial_coefficients[0, :k]
    e = c[:, 0::2]**2+c[:, 1::2]**2
    assert gamma.shape == (k, 64) and len(s["weight"]) == k*64
    np.testing.assert_allclose(s["decay"], (gamma*4).reshape(-1).double().numpy(), rtol=1e-6)
    np.testing.assert_allclose(s["weight"], (e/e.sum()).reshape(-1).double().numpy(), rtol=1e-5)

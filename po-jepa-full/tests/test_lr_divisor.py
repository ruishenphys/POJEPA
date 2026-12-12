"""LRDIV 学习率除数（2026-12-12，规模阶梯 10m、30m 按运行包 §1b 用 1e-3/3 重跑；docs/segments/LRDIV.md）。

除数 d 作用在整条日程上：第 s 步实际 lr = 原日程(s)/d（预热中、衰减中、地板都一样），优化器登记值 1e-3/d，PO 和同规模 TF 同一个 d。
这里的日程用独立写法（_reference_schedule，直接照 v4.yaml 注释和 losses.LossConfig 的说明写），实际 lr 从 AdamW.step 被调用的那一刻读，
另核第一步 AdamW 的参数增量缩成 1/d（Adam 第一步 Δθ = −lr·g/(|g|+ε)，和 lr 成正比；比较的容差只放 float32 舍入）。默认 d = 1 时逐位不变：这里核默认和
显式 1 的两步训练、优化器状态逐位相同，底座 9e364a3 的跨树逐位对照在交接的一次性脚本里。
"""
import json
import math
import os
import shlex
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from po_jepa.baselines import TokenTransformer, TransformerSpec
from po_jepa.runtime import checks, comparison, training

from test_action_response import build
from test_inv_readout_inverse import CPU, E, ENVS, ROOT, TOOLS, arg, config, load_module, make_batch
from test_painter import paint
from test_scale import main_structure, v20000  # noqa: F401  (fixture)

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402

# 2 万步档的日程（configs/train/v7.yaml schedules[20000]、v4.yaml 的 lr_min）；test_schedule_matches_the_protocol 核对
SCHEDULE = dict(lr_min=1e-4, lr_decay_updates=20000, lr_warmup_updates=1000)
WARMUP, DECAY, FLOOR = 3, 8000, 20000        # 预热中、余弦衰减中、地板各取一步（completed_steps，从 0 计）


def _reference_schedule(s, *, peak=1e-3, floor=1e-4, warmup=1000, total=20000):
    if s < warmup:
        return peak*(s+1)/warmup
    progress = min(s-warmup, total-warmup)/(total-warmup)
    return floor+(peak-floor)*(1+math.cos(math.pi*progress))/2


@pytest.fixture
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)      # 错误清单 2026-11-30：逐位比较训练结果只在单线程下做
    yield
    torch.set_num_threads(old)


def lr_env(monkeypatch, divisor=None, scale="1m"):
    """v7、2 万步、规模档位主结构；divisor=None 表示不设环境变量。"""
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.UPDATES_ENV, "20000")
    main_structure(monkeypatch, scale)
    if divisor is not None:
        monkeypatch.setenv(checks.LR_DIVISOR_ENV, divisor)


def po_model(seed=1703):
    return paint(build(None, seed=seed))


def tf_model(seed=1703):
    torch.manual_seed(seed)
    model = TokenTransformer(TransformerSpec(encoder_dim=E, residual=True))
    with torch.no_grad():        # 残差读出零初始化时第一步只有读出层有梯度；挪开读出，让每个参数都走一步
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(7))*.05)
    return model


def steps(condition, model, steps_at, seed=0):
    """按 comparison.condition_step 走几步；返回每一步 AdamW.step 被调用时 param_groups[0]["lr"] 的值、每步损失和优化器。"""
    model.train()
    optimizer = comparison.make_optimizer(model)
    seen, inner = [], optimizer.step
    optimizer.step = lambda *a, **k: (seen.append(optimizer.param_groups[0]["lr"]), inner(*a, **k))[1]
    po = condition == "po_jepa_full"
    cfg = config(**SCHEDULE) if po else config(time_weight=0., space_weight=0., **SCHEDULE)
    losses = []
    for i, s in enumerate(steps_at):
        result = comparison.condition_step(condition, model, optimizer, make_batch([1., 2., 4., 8.], seed=seed+i), cfg, s)
        losses.append(result.loss_values["total"])
        assert optimizer.param_groups[0]["lr"] == training.registered_lr()      # 步后恢复登记值
    return seen, losses, optimizer


def snapshot(model, optimizer):
    return ({n: p.detach().clone() for n, p in model.named_parameters()},
            {k: {n: v.clone() if torch.is_tensor(v) else v for n, v in st.items()} for k, st in optimizer.state_dict()["state"].items()},
            optimizer.state_dict()["param_groups"])


# ---------- 1. 默认 d = 1：和以前逐位相同 ----------

def test_default_registers_1e3_and_the_old_schedule(monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    assert checks.lr_divisor() == 1 and training.registered_lr() == 1e-3 and training.BASE_LR == 1e-3
    cfg = config(**SCHEDULE)
    for s in (0, 3, 999, 1000, 1001, 8000, 19999, 20000, 25000):
        assert training.scheduled_lr(cfg, s) == training._undivided_lr(cfg, s) == pytest.approx(_reference_schedule(s), rel=1e-15)
    for model in (po_model(), tf_model()):
        optimizer = comparison.make_optimizer(model)
        assert optimizer.defaults["lr"] == optimizer.param_groups[0]["lr"] == 1e-3
    # DROID、v6 等不走 v7 变体的路径：不设环境变量时根本不读其他变体变量（协议不是 v7 也照样返回 1）
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v6")
    assert checks.lr_divisor() == 1


def test_variant_and_protocol_untouched_by_divisor_one(v20000, monkeypatch):
    main_structure(monkeypatch, "1m")
    before = (checks.v7_variant(), checks.load_protocol(), checks.v7_variant_suffix())
    monkeypatch.setenv(checks.LR_DIVISOR_ENV, "1")
    assert (checks.v7_variant(), checks.load_protocol(), checks.v7_variant_suffix()) == before
    assert "lr_divisor" not in checks.v7_variant() and checks.lr_divisor_suffix(checks.v7_variant()) == ""


@pytest.mark.parametrize("condition", ["po_jepa_full", "matched_transformer"])
def test_explicit_one_trains_bit_identically_to_the_default(monkeypatch, single_thread, condition):
    make = po_model if condition == "po_jepa_full" else tf_model
    runs = []
    for divisor in (None, "1"):
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        if divisor is not None:
            lr_env(monkeypatch, divisor)
        model = make()
        seen, losses, optimizer = steps(condition, model, (WARMUP, DECAY))
        runs.append((seen, losses, *snapshot(model, optimizer)))
    (lr0, loss0, p0, s0, g0), (lr1, loss1, p1, s1, g1) = runs
    assert lr0 == lr1 and loss0 == loss1 and g0 == g1
    assert all(torch.equal(p0[n], p1[n]) for n in p0)
    assert all(torch.equal(s0[k][n], s1[k][n]) if torch.is_tensor(s0[k][n]) else s0[k][n] == s1[k][n] for k in s0 for n in s0[k])


# ---------- 2. d = 3：整条日程除以 3，PO 和 TF 一样 ----------

def test_schedule_matches_the_protocol(v20000, monkeypatch):
    main_structure(monkeypatch, "1m")
    loss = checks.load_protocol()["loss"]
    assert {k: loss[k] for k in SCHEDULE} == SCHEDULE


def test_divisor_three_divides_the_whole_schedule(monkeypatch):
    lr_env(monkeypatch, "3")
    assert checks.lr_divisor() == 3 and training.registered_lr() == 1e-3/3
    cfg = config(**SCHEDULE)
    for s in (0, WARMUP, 999, 1000, DECAY, 19999, FLOOR, 25000):
        assert training.scheduled_lr(cfg, s) == pytest.approx(_reference_schedule(s)/3, rel=1e-15)
        assert training.scheduled_lr(cfg, s) == pytest.approx(_reference_schedule(s, peak=1e-3/3, floor=1e-4/3), rel=1e-14)
    assert training.scheduled_lr(cfg, FLOOR) == pytest.approx(1e-4/3, rel=1e-15)          # 地板也除 3
    assert training.scheduled_lr(cfg, 999) == pytest.approx(1e-3/3, rel=1e-15)            # 预热终点 = 新峰值
    constant = config()                                                                    # S = 0：恒定峰值
    assert training.scheduled_lr(constant, 5) == 1e-3/3


@pytest.mark.parametrize("condition", ["po_jepa_full", "matched_transformer"])
def test_actual_step_lr_and_first_adam_step_are_one_third(monkeypatch, single_thread, condition):
    make = po_model if condition == "po_jepa_full" else tf_model
    out = {}
    for divisor in ("1", "3"):
        lr_env(monkeypatch, divisor)
        model = make()
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        seen, losses, optimizer = steps(condition, model, (DECAY,))     # 新优化器的第一步，取衰减中的一步（lr 大，增量远大于舍入）
        delta = {n: p.detach()-before[n] for n, p in model.named_parameters()}
        assert optimizer.defaults["lr"] == optimizer.param_groups[0]["lr"] == 1e-3/int(divisor)
        out[divisor] = (seen, delta, losses)
        # 预热中、衰减中、地板各一步：实际 lr = 原日程 / d
        seen3, _, _ = steps(condition, make(), (WARMUP, DECAY, FLOOR))
        assert seen3 == pytest.approx([_reference_schedule(s)/int(divisor) for s in (WARMUP, DECAY, FLOOR)], rel=1e-15)
    assert out["1"][2] == out["3"][2]                                   # 同一初值、同一批：第一步损失相同
    d1, d3 = out["1"][1], out["3"][1]
    moved = [n for n in d1 if d1[n].abs().max() > 0]
    assert len(moved) >= .9*len(d1)                                     # 初值下个别参数没有梯度（两边都不动）
    assert all(not d3[n].abs().max() > 0 for n in d1 if n not in moved)
    for n in moved:                                                     # Adam 第一步：Δθ ∝ lr
        torch.testing.assert_close(d3[n]*3, d1[n], rtol=1e-3, atol=1e-7)     # atol：float32 参数相减的舍入（|θ| ≲ 1 时几个 ulp）


def test_checkpoint_of_one_divisor_does_not_load_under_another(tmp_path, monkeypatch):
    from test_training import e06_provenance
    cfg = config(**SCHEDULE)
    sampling = lambda: dict(kind="explicit_prepared_batches", next_batch_index=0,
                            query_generator_state=torch.Generator().manual_seed(2703).get_state())

    def saved(divisor, name):
        lr_env(monkeypatch, divisor)
        model = po_model()
        path = tmp_path/name
        digest = training.save_training_checkpoint(path, model=model, optimizer=training.make_optimizer(model), loss_config=cfg,
                                                   condition="full", completed_steps=0, sampling_state=sampling(), provenance=e06_provenance())
        return path, digest

    def load(path, digest, divisor):
        lr_env(monkeypatch, divisor)
        model = po_model(seed=4)
        return training.load_training_checkpoint(path, expected_sha256=digest, model=model, optimizer=training.make_optimizer(model),
                                                 loss_config=cfg, condition="full", expected_provenance=e06_provenance())

    p3, d3 = saved("3", "lr3.pt")
    p1, d1 = saved("1", "lr1.pt")
    assert torch.load(p3, map_location="cpu", weights_only=True)["optimizer_config"]["defaults"]["lr"] == 1e-3/3
    load(p3, d3, "3")
    load(p1, d1, "1")
    for path, digest, other in ((p3, d3, "1"), (p1, d1, "3")):           # 续训、评测读检查点：除数不同拒绝
        with pytest.raises(ValueError, match="mismatch"):
            load(path, digest, other)


def test_optimizer_check_refuses_a_divisor_change_mid_run(monkeypatch):
    lr_env(monkeypatch, "1")
    model = po_model()
    optimizer = training.make_optimizer(model)
    monkeypatch.setenv(checks.LR_DIVISOR_ENV, "3")                       # 登记 1e-3 的优化器不能按 1e-3/3 的日程走
    with pytest.raises(ValueError, match="AdamW configuration"):
        training._optimizer(model, optimizer)
    tf = tf_model()
    monkeypatch.setenv(checks.LR_DIVISOR_ENV, "1")
    tf_optimizer = comparison.make_optimizer(tf)
    monkeypatch.setenv(checks.LR_DIVISOR_ENV, "3")
    with pytest.raises(ValueError, match="Transformer optimizer settings"):
        comparison._tf_optimizer(tf, tf_optimizer)


# ---------- 3. 变体、预登记、条件 ----------

def test_variant_registration_calibration_and_conditions(v20000, monkeypatch):
    main_structure(monkeypatch, "1m")
    ladder_suffix, registration_1, _, _ = checks.v7_variant_suffix(), *comparison.preregister()
    monkeypatch.setenv(checks.LR_DIVISOR_ENV, "3")
    variant = checks.v7_variant()
    assert variant["lr_divisor"] == "3" and checks.lr_divisor_suffix(variant) == "~lr3"
    assert checks.v7_variant_suffix() == ladder_suffix                   # 标定文件名不变：读同档阶梯的标定
    registration_3, _, _ = comparison.preregister()
    assert registration_3["variant"]["lr_divisor"] == "3"
    assert {k: v for k, v in registration_3.items() if k != "variant"} == {k: v for k, v in registration_1.items() if k != "variant"}
    assert registration_3 != registration_1                              # 续训核预登记：除数不同拒绝（v7jobs.run_job）
    from po_jepa.runtime import v7jobs
    assert v7jobs.with_variant(dict(condition="po_jepa_full"))["variant"]["lr_divisor"] == "3"
    for condition in checks.LR_DIVISOR_CONDITIONS:
        model, _ = comparison.build_condition(condition, CPU)
        assert comparison.make_optimizer(model).param_groups[0]["lr"] == 1e-3/3
    comparison.build_condition("identity", CPU)
    with pytest.raises(ValueError, match="学习率除数"):
        comparison.build_condition("painter_only", CPU)
    with pytest.raises(ValueError, match="学习率除数"):
        checks.require_variant_allowed(None, "calibrate")
    from po_jepa.runtime import workflow
    with pytest.raises(ValueError, match="学习率除数"):
        workflow.write_v7_calibration(dict(sigma_z=1.0), "test")
    for bad in ("2", "0.5", "1.0", " 3"):
        monkeypatch.setenv(checks.LR_DIVISOR_ENV, bad)
        with pytest.raises(ValueError, match=checks.LR_DIVISOR_ENV):
            checks.v7_variant()
        with pytest.raises(ValueError, match=checks.LR_DIVISOR_ENV):
            training.registered_lr()
    monkeypatch.setenv(checks.LR_DIVISOR_ENV, "3")
    monkeypatch.delenv(checks.SCALE_ENV)                                 # 只接规模档位
    with pytest.raises(ValueError, match="scale tiers"):
        checks.v7_variant()
    with pytest.raises(ValueError, match="scale tiers"):
        training.registered_lr()
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v6")                        # 只在 v7 协议下
    with pytest.raises(ValueError, match="v7 protocol"):
        training.registered_lr()


# ---------- 4. 汇总标签、读任务目录的工具、主分数 ----------

LADDER_VARIANT = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                      bounded_expansion="be", painter="on", scale="30m")


def test_labels_agree_between_runtime_summaries_and_job_table():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_lrdiv")
    small = load_module(TOOLS/"summarize_small_validation.py", "summarize_sv_lrdiv")
    variant = dict(LADDER_VARIANT, lr_divisor="3")
    assert checks.variant_suffix(variant) == checks.variant_suffix(LADDER_VARIANT) == "~dyadic~K16c~invb~be~paint~s30m"
    assert summary._variant_suffix(dict(variant=variant)) == "~dyadic~K16c~invb~be~paint~s30m~lr3"
    assert summary._variant_suffix(dict(variant=variant)) == checks.variant_suffix(variant)+checks.lr_divisor_suffix(variant)
    assert small.variant_label(variant) == "dyadic-invb-K16c-be-paint-s30m-lr3" == jobs.scale_lr_root("30m").rsplit("/", 1)[1]
    assert small.variant_label(LADDER_VARIANT) == jobs.scale_root("30m").rsplit("/", 1)[1]


def test_job_env_restores_the_divisor(tmp_path, monkeypatch):
    module = load_module(TOOLS/"plan_v7.py", "plan_v7_lrdiv")
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_LR_DIVISOR="3"))
    job = dict(seed=1703, updates=20000, dataset="double_well-2000", condition="po_jepa_full")
    (tmp_path/"a/run/job").mkdir(parents=True)
    (tmp_path/"a/run/job/job.json").write_text(json.dumps(dict(job, variant=LADDER_VARIANT)))
    module._job_env(tmp_path/"a")
    assert os.environ["PO_JEPA_LR_DIVISOR"] == "1"                       # 阶梯原来的任务：残留的 3 被设回 1
    (tmp_path/"b/run/job").mkdir(parents=True)
    (tmp_path/"b/run/job/job.json").write_text(json.dumps(dict(job, variant=dict(LADDER_VARIANT, lr_divisor="3"))))
    module._job_env(tmp_path/"b")
    assert os.environ["PO_JEPA_LR_DIVISOR"] == "3" and os.environ["PO_JEPA_SCALE"] == "30m"


def test_ladder_score_reads_an_lr3_root(tmp_path, monkeypatch):
    import test_ladder_score as t
    monkeypatch.setattr(t.ladder, "LADDER_BUDGET", dict(n=t.N, updates=20000))
    lr3 = dict(t.VARIANT, lr_divisor="3")
    label = t.LABEL+"-lr3"
    seed = tmp_path/label/"van_der_pol"/"seed1703"
    t.write_job(seed/"identity", "identity", t.identity_distance, variant=lr3)
    t.write_job(seed/"po_jepa_full", "po_jepa_full", t.ratio_distance(t.FULL), variant=lr3)
    t.write_job(seed/"matched_transformer", "matched_transformer", t.ratio_distance(t.TF), variant=lr3)
    s = t.ladder.summarize([tmp_path/label])
    assert s["problems"] == [] and s["missing"] == []
    cells = s["results"][0]["scenes"]["van_der_pol"]["cells"]["1703"]
    assert cells["po_jepa_full"]["score"] == pytest.approx(100*(.30+.20+.10+.05)/4, abs=1e-9)
    assert set(cells) == {"po_jepa_full", "matched_transformer"}
    # 阶梯原来的任务（没有除数）放进 -lr3 根、或除 3 的任务放进阶梯原来的根，都不进主分数
    t.write_job(tmp_path/"x"/label/"van_der_pol"/"seed1703"/"identity", "identity", t.identity_distance)
    t.write_job(tmp_path/"y"/t.LABEL/"van_der_pol"/"seed1703"/"identity", "identity", t.identity_distance, variant=lr3)
    for root in (tmp_path/"x"/label, tmp_path/"y"/t.LABEL):
        assert any("和结果根" in p for p in t.ladder.summarize([root])["problems"])


# ---------- 5. 入口、任务表 ----------

def runs_of(lines):
    return [shlex.split(l) for l in lines if l.startswith("python run.py ")]


def test_run_py_passes_and_checks_the_flag(monkeypatch, tmp_path):
    import subprocess
    run = load_module(ROOT/"run.py", "run_lrdiv")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "20000",
              "--device", "cpu", "--temporal-partition", "dyadic", "--complement", "shared", "--readout-inverse", "b",
              "--bounded-expansion", "be", "--scale", "30m"]
    out = iter(tmp_path/f"o{i}" for i in range(100))
    for condition in ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer", "identity"):
        assert run.main(["run", *common, "--condition", condition, "--lr-divisor", "3", "--output", str(next(out))]) == 0
        assert seen[-1]["PO_JEPA_LR_DIVISOR"] == "3"
    for command in (["check"], ["resume", "--condition", "po_jepa_full", "--resume-from", str(tmp_path/"old")],
                    ["evaluate", "--condition", "matched_transformer", "--training-run", str(tmp_path/"old")]):
        assert run.main([*command, *common, "--lr-divisor", "3", "--output", str(next(out))]) == 0
    assert run.main(["calibrate", *common, "--lr-divisor", "1", "--output", str(next(out))]) == 0
    assert run.main(["run", *common, "--condition", "po_jepa_full", "--output", str(next(out))]) == 0
    assert "PO_JEPA_LR_DIVISOR" not in seen[-1]
    n = len(seen)
    no_scale = [x for x in common if x not in ("--scale", "30m")]
    for argv in (["calibrate", *common, "--lr-divisor", "3"],
                 ["calibrate-addon", *common, "--lr-divisor", "3"],
                 ["equal-step", *common, "--condition", "po_jepa_no_consistency", "--training-run", str(tmp_path),
                  "--limit-run", str(tmp_path), "--lr-divisor", "3"],
                 ["run", *common, "--condition", "painter_only", "--lr-divisor", "3"],
                 ["evaluate", *common, "--condition", "identity", "--training-run", str(tmp_path), "--lr-divisor", "3"],
                 ["run", *no_scale, "--condition", "po_jepa_full", "--lr-divisor", "3"],     # 不带 --scale
                 ["run", *common, "--condition", "po_jepa_full", "--lr-divisor", "2"]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(next(out))])
    assert len(seen) == n
    # 残留的环境变量：没写 --lr-divisor 的旧任务行不收；写了不同的值报错
    monkeypatch.setenv("PO_JEPA_LR_DIVISOR", "3")
    for argv in (["run", *common, "--condition", "po_jepa_full"], ["run", *common, "--condition", "po_jepa_full", "--lr-divisor", "1"],
                 ["calibrate", *common]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(next(out))])
    assert run.main(["run", *common, "--condition", "po_jepa_full", "--lr-divisor", "3", "--output", str(next(out))]) == 0


def test_job_file_is_the_ladder_plus_the_divisor(tmp_path):
    lines = jobs.job_lines("scale-lr", scales=("10m", "30m"), scenes=("double_well",))
    python = [l for l in lines if l.startswith("python ")]
    runs = runs_of(lines)
    assert len(python) == 12 and sum(a[2] == "run" and arg(a, "--lr-divisor") == "3" for a in runs) == 6
    assert not any(a[2] == "calibrate" for a in runs)
    sections = [l.split()[2] for l in lines if l.startswith("# =====")]
    assert sections == ["S30m-L2", "S30m-L", "S30m-LE", "S10m-L2", "S10m-L", "S10m-LE"]
    for tier in ("30m", "10m"):
        ladder = {(a[2], arg(a, "--condition") if a[2] == "run" else None): a
                  for a in runs_of(jobs.job_lines("scale-ladder", scales=(tier,), scenes=("double_well",)))}
        mine = [a for a in runs if arg(a, "--scale") == tier]
        assert [(a[2], arg(a, "--condition") if a[2] == "run" else None) for a in mine] == [
            ("check", None), ("run", "po_jepa_full"), ("run", "matched_transformer"), ("run", "identity")]
        root = jobs.scale_lr_root(tier)
        for a in mine:                       # 和同档阶梯行只差末尾的 --lr-divisor 3 和输出目录（阶梯根 → -lr3 根）
            base = ladder[(a[2], arg(a, "--condition") if a[2] == "run" else None)]
            assert a[-2:] != ["--lr-divisor", "3"] and a.count("--lr-divisor") == 1 and arg(a, "--lr-divisor") == "3"
            i = a.index("--lr-divisor")
            assert a[:i]+a[i+2:] == [x.replace(jobs.scale_root(tier)+"/", root+"/") for x in base]
            assert arg(a, "--output").startswith(root+"/")
        summaries = [l for l in lines if l.startswith("python tools/") and f"-s{tier}-lr3" in l]
        assert summaries == [f"python tools/summarize_v7.py --results {root} --output {root}/summary-double_well",
                             f"python tools/summarize_ladder.py --results {root} --output {root}/score-double_well"]
    assert jobs.scale_lr_root("30m") == "../../results-scale-ladder/dyadic-invb-K16c-be-paint-s30m-lr3"
    for kwargs in (dict(scales=("1g",)), dict(scales=()), dict(scales=("10m", "10m")), dict(scales=("10m",), scenes=("pendulum",)),
                   dict(scales=("10m",), conditions=("po_jepa_full",)), dict(scales=("10m",), betas=("1",)),
                   dict(scales=None)):
        with pytest.raises(ValueError):
            jobs.job_lines("scale-lr", **kwargs)
    path = tmp_path/"jobs.txt"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    run_jobs = load_module(TOOLS/"run_jobs.py", "run_jobs_lrdiv")
    assert [s["name"] for s in run_jobs.parse_sections(path)] == sections


def test_job_lines_are_accepted_by_run_py_and_refuse_a_polluted_environment(tmp_path, monkeypatch):
    entry = load_module(ROOT/"run.py", "lrdiv_run_py")
    seen = []
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    for argv in runs_of(jobs.job_lines("scale-lr", scales=jobs.SCALE_TIERS)):
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, argv
        assert seen[-1]["PO_JEPA_LR_DIVISOR"] == "3" and seen[-1]["PO_JEPA_SCALE"] == arg(argv, "--scale")
        monkeypatch.setenv("PO_JEPA_LR_DIVISOR", "1")
        with pytest.raises(SystemExit) as error:
            entry.main(argv[2:])
        assert error.value.code == 2
    for argv in runs_of(jobs.job_lines("scale-ladder", scales=("30m",))):  # 阶梯原来的行：残留的除数拦下
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("PO_JEPA_LR_DIVISOR", "3")
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        with pytest.raises(SystemExit):
            entry.main(argv[2:])


# ---------- 6. Codex LRDIV1 P2：DROID 不收除数，即使继承了一整套合法的阶梯环境 ----------

def test_droid_refuses_an_inherited_ladder_divisor(monkeypatch):
    from po_jepa.droid import conditions as cd
    from po_jepa.droid.config import load_config
    config = load_config(ROOT/"configs"/"droid"/"pilot.yaml")
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    model, _, _ = cd.build("po_jepa_no_consistency", config=config, seed=1703, sigma_z=1.0, device="cpu")
    assert cd.make_optimizer("po_jepa_no_consistency", model).param_groups[0]["lr"] == 1e-3
    lr_env(monkeypatch, "1", scale="30m")                                   # 显式 1：照旧
    cd.build("po_jepa_no_consistency", config=config, seed=1703, sigma_z=1.0, device="cpu")
    lr_env(monkeypatch, "3", scale="30m")                                   # 合法的 30m 阶梯环境 + 除数 3
    assert training.registered_lr() == 1e-3/3                               # 仿真路径放行……
    for condition in ("po_jepa_no_consistency", "po_jepa_full", "matched_transformer"):
        with pytest.raises(ValueError, match="DROID 不收学习率除数"):         # ……DROID 的工厂和优化器都拒绝
            cd.build(condition, config=config, seed=1703, sigma_z=1.0, device="cpu")
        with pytest.raises(ValueError, match="DROID 不收学习率除数"):
            cd.make_optimizer(condition, model)

"""SPLIT（2026-12-13，一致性拆分对照；docs/segments/SPLIT.md）：只开时间一致性（po_jepa_time_only）、只开空间一致性
（po_jepa_space_only）两个单项消融在规模档位下也能建、能训练、能汇总。

核：① 档位下两个条件建出来的模型就是同档 po_jepa_full（参数、初值、配置快照逐位相同），λ 读同档标定、另一项为 0，其余损失配置
和 full 相同；② 阶梯原有条件的构造和损失不变，其他补跑条件照旧拒绝；其余开关（学习率除数、方法开关、动作响应）照旧拒绝这两个条件；
③ 1m 档真宽度上走一步训练：读出次数、损失项、一致性监控看的项；④ run.py 放行、拒绝；⑤ 任务表和同档阶梯 full 行只差条件；
⑥ summarize_v7 出 full − 消融的配对（含跨版本兼容性）、初值核对；summarize_ladder 出 消融 − full。
"""
import json
import math
import shlex
import sys
from argparse import Namespace
from dataclasses import fields, replace
from pathlib import Path

import pytest
import torch

from po_jepa.geometry import build_spatial_transfer, regular_grid
from po_jepa.runtime import checks, comparison, training
from po_jepa.runtime.addon import conditions as addon_conditions

import test_inv_readout_inverse as inv
from test_inv_readout_inverse import CPU, ENVS, ROOT, TOOLS, arg, load_module
from test_s28b_dyadic_zero_init import SPEC, make_controls
from test_scale import main_structure, v20000  # noqa: F401  (fixture)

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402

SPLIT = ("po_jepa_time_only", "po_jepa_space_only")
LABEL = dict(po_jepa_time_only="time_only", po_jepa_space_only="space_only")
# v20000 夹具写的标定：λ_t = 0.03、λ_s = 4.0
CAL = dict(time_weight=.03, space_weight=4.0)


def _state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# ---------- 1. 档位下建出来的就是同档 full，只差另一项 λ ----------

@pytest.mark.parametrize("scale", ("1m", "3m"))
def test_split_conditions_build_the_tier_full_model_with_one_weight_zeroed(v20000, monkeypatch, scale):
    main_structure(monkeypatch, scale)
    assert checks.SCALE_SPLIT_CONDITIONS == SPLIT and not set(SPLIT) & set(checks.SCALE_CONDITIONS)
    full, full_loss = comparison.build_condition("po_jepa_full", CPU)
    assert (full_loss.time_weight, full_loss.space_weight) == (CAL["time_weight"], CAL["space_weight"])
    reference = _state(full)
    snapshot = training._model_config(full)
    for condition in SPLIT:
        checks.require_variant_allowed(condition)
        model, loss = comparison.build_condition(condition, CPU)
        assert type(model) is type(full) and model.painter_spec == full.painter_spec
        assert training._model_config(model) == snapshot                              # 同档宽度、同一份 σ_z
        state = _state(model)
        assert state.keys() == reference.keys() and all(torch.equal(state[k], reference[k]) for k in state)   # 初值逐位相同
        kept = "time_weight" if condition == "po_jepa_time_only" else "space_weight"
        zero = "space_weight" if kept == "time_weight" else "time_weight"
        assert getattr(loss, kept) == CAL[kept] and getattr(loss, zero) == 0.
        assert replace(loss, **{zero: getattr(full_loss, zero)}) == full_loss       # 其余损失配置和 full 相同
        training._loss_config(loss, LABEL[condition])                                 # 训练和检查点的标签核对放行
        with pytest.raises(ValueError):
            training._loss_config(loss, "full")
        assert comparison.monitored_consistency_terms(condition, loss) == (kept.split("_")[0],)
        assert addon_conditions.expected_type(condition, model) is type(full)


def test_ladder_conditions_unchanged_and_other_addons_still_refused(v20000, monkeypatch):
    main_structure(monkeypatch, "1m")
    for condition in checks.SCALE_CONDITIONS:
        if condition == "painter_only":
            continue
        _, loss = comparison.build_condition(condition, CPU)
        assert (loss.time_weight > 0, loss.space_weight > 0) == ((condition == "po_jepa_full",)*2)
    for condition in ("transformer_consistency", "koopman", "fixed_fourier"):
        with pytest.raises(ValueError, match="规模档位"):
            checks.require_scale_allowed(condition)
    checks.require_scale_allowed("po_jepa_rollout_sup")                               # MS（2026-12-13）：档位下放行 rollout_sup
    checks.require_scale_allowed(None)
    monkeypatch.delenv(checks.SCALE_ENV)                                              # 不在档位下：两个条件本来就能建（BE 放行）
    for condition in SPLIT:
        checks.require_variant_allowed(condition)


@pytest.mark.parametrize("env, value", [(checks.LR_DIVISOR_ENV, "3"), (checks.PAINTER_CONSISTENCY_ENV, "stop"),
                                        (checks.COARSE_STATE_ENV, "0.1"), (checks.ACTION_BUDGET_ENV, "0.2"),
                                        (checks.ACTION_RESPONSE_ENV, "on")])
def test_other_switches_still_refuse_the_split_conditions(v20000, monkeypatch, env, value):
    main_structure(monkeypatch, "1m")
    monkeypatch.setenv(env, value)
    for condition in SPLIT:
        with pytest.raises(ValueError):
            checks.require_variant_allowed(condition)


# ---------- 2. 1m 档真宽度上走一步 ----------

def _batch_1408(durations, seed=0):
    """和 test_inv_readout_inverse.make_batch 同一写法，编码宽 1408（档位的真宽度）、8×8 网格。"""
    from test_training import e06_provenance
    g = torch.Generator().manual_seed(seed)
    z = (torch.randn(1, 1, 1408, generator=g)*2+torch.randn(len(durations), 64, 1408, generator=g)).float()
    controls = make_controls(durations, seed=seed)
    total = torch.tensor(durations, dtype=torch.float64)
    observed = controls.source_origin_seconds.clone()
    return training.TrainingBatch(z, torch.roll(z, 1, -1)*.8+.03, controls, total, total/2, total/2,
        build_spatial_transfer(regular_grid(8, 8), target_height=4, target_width=4), observed,
        observed+total*SPEC.control_period_seconds, tuple(f"split:{i}:{d}" for i, d in enumerate(durations)), e06_provenance())


@pytest.mark.parametrize("condition", SPLIT)
def test_one_training_step_at_the_1m_tier(v20000, monkeypatch, condition):
    main_structure(monkeypatch, "1m")
    model, loss = comparison.build_condition(condition, CPU)
    model.train()
    optimizer = comparison.make_optimizer(model)
    batch = _batch_1408([1., 2.])
    before = _state(model)
    result, scales = comparison._observed_update(condition, model, optimizer, batch, loss, 0)   # 读出次数、损失名、有限性在里面核
    values = result.loss_values
    assert result.completed_steps == 1 and all(v is None or math.isfinite(v) for v in values.values())
    if condition == "po_jepa_time_only":
        assert values["weighted_space"] == 0. and values["time"] > 0
    else:
        assert values["weighted_time"] == 0. and values["space"] > 0
    assert any(not torch.equal(p, before[n]) for n, p in model.state_dict().items())
    assert len(scales) == addon_conditions.expected_readouts(condition, model, loss_config=loss, batch=batch, step=0)


# ---------- 3. 入口 ----------

def test_run_py_takes_the_split_conditions_at_a_tier(monkeypatch, tmp_path, capsys):
    import subprocess
    run = load_module(ROOT/"run.py", "run_split")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append((argv, env)) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000", "--updates", "20000",
              "--device", "cpu", "--temporal-partition", "dyadic", "--complement", "shared", "--readout-inverse", "b",
              "--bounded-expansion", "be", "--scale", "1m"]
    out = iter(tmp_path/f"o{i}" for i in range(100))
    for condition in SPLIT:
        for command in (["run"], ["evaluate", "--training-run", str(tmp_path/"old")], ["resume", "--resume-from", str(tmp_path/"old")]):
            assert run.main([*command, *common, "--condition", condition, "--output", str(next(out))]) == 0
            argv, env = seen[-1]
            assert argv[argv.index("--condition")+1] == condition and env["PO_JEPA_SCALE"] == "1m"
    n = len(seen)
    for argv in ([*common, "--condition", "po_jepa_time_only", "--lr-divisor", "3"],
                 [*common, "--condition", "po_jepa_space_only", "--painter-consistency", "stop"],
                 [*common, "--condition", "transformer_consistency"],
                 [*common, "--condition", "koopman"]):
        with pytest.raises(SystemExit):
            run.main(["run", *argv, "--output", str(next(out))])
    assert len(seen) == n
    assert run.main(["calibrate-addon", *common, "--output", str(next(out))]) == 0   # MS：档位下补跑标定只标 rollout_sup，放行
    assert len(seen) == n+1
    n = len(seen)
    capsys.readouterr()
    with pytest.raises(SystemExit):                                                # 档位白名单本身拦下（不是靠后面的 BE 检查）
        run.main(["run", *common, "--condition", "transformer_consistency", "--output", str(next(out))])
    assert "规模档位" in capsys.readouterr().err


# ---------- 4. 任务表 ----------

def runs_of(lines):
    return [shlex.split(l) for l in lines if l.startswith("python run.py ")]


def test_job_file_is_the_ladder_full_line_with_the_condition_changed(tmp_path):
    lines = jobs.job_lines("scale-split", scales=("1m",), scenes=("double_well",))
    python = [l for l in lines if l.startswith("python ")]
    runs = runs_of(lines)
    assert len(python) == 4 and [arg(a, "--condition") for a in runs] == list(SPLIT)
    assert all(a[2] == "run" for a in runs)                                         # 不排标定、检查、identity
    ladder = {arg(a, "--system"): a for a in runs_of(jobs.job_lines("scale-ladder", scales=("1m",), scenes=("double_well",)))
              if a[2] == "run" and arg(a, "--condition") == "po_jepa_full"}
    root = jobs.scale_root("1m")
    for a in runs:
        full = ladder[arg(a, "--system")]
        assert a == [x.replace("po_jepa_full", arg(a, "--condition")) for x in full]  # 只换条件（输出目录的最后一级跟着换）
        assert arg(a, "--output") == f"{root}/double_well/seed1703/{arg(a, '--condition')}"
    sections = [l.split()[2] for l in lines if l.startswith("# =====")]
    assert sections == ["S1m-X", "S1m-XE"]
    assert python[-2:] == [f"python tools/summarize_v7.py --results {root} --output {root}/summary-double_well-split",
                           f"python tools/summarize_ladder.py --results {root} --output {root}/score-double_well-split"]
    both = jobs.job_lines("scale-split", scales=("1m", "10m"))
    assert [l.split()[2] for l in both if l.startswith("# =====")] == ["S10m-X", "S10m-XE", "S1m-X", "S1m-XE"]
    assert [(arg(a, "--scale"), arg(a, "--condition"), arg(a, "--system")) for a in runs_of(both)][:4] == [
        ("10m", c, s) for c in SPLIT for s in ("van_der_pol", "double_well")]
    for kwargs in (dict(scales=("1g",)), dict(scales=()), dict(scales=("1m", "1m")), dict(scales=("1m",), scenes=("advection_diffusion",)),
                   dict(scales=("1m",), conditions=("po_jepa_full",)), dict(scales=("1m",), betas=("1",)), dict(scales=None),
                   dict(scales=("1m",), seeds=(1699,))):
        with pytest.raises(ValueError):
            jobs.job_lines("scale-split", **kwargs)
    with pytest.raises(ValueError):
        jobs.job_lines("scale-split", scales=("1m",), method="painterstop")
    path = tmp_path/"jobs.txt"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    run_jobs = load_module(TOOLS/"run_jobs.py", "run_jobs_split")
    assert [s["name"] for s in run_jobs.parse_sections(path)] == sections
    assert all(run_jobs.priority(" ".join(a)) == 1 for a in runs)
    assert jobs.main(["--stage", "scale-split", "--scales", "1m", "--scenes", "double_well"]) == 0


def test_job_lines_are_accepted_by_run_py_and_refuse_a_polluted_environment(tmp_path, monkeypatch):
    entry = load_module(ROOT/"run.py", "split_run_py")
    seen = []
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    for argv in runs_of(jobs.job_lines("scale-split", scales=jobs.SCALE_TIERS)):
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, argv
        assert seen[-1]["PO_JEPA_SCALE"] == arg(argv, "--scale")
        for name, value in (("PO_JEPA_LR_DIVISOR", "3"), ("PO_JEPA_PAINTER_CONSISTENCY", "stop"), ("PO_JEPA_ACTION_RESPONSE", "on"),
                            ("PO_JEPA_COARSE_STATE", "0.1")):
            monkeypatch.setenv(name, value)                                          # 残留的开关：一条臂不会悄悄多开一个
            with pytest.raises(SystemExit):
                entry.main(argv[2:])
            monkeypatch.delenv(name)


# ---------- 5. 汇总 ----------

def _jobs_for_v7(root, *, new_registration="old"):
    from test_painter_only import _fake_job
    folders = {}
    for c, e in (("po_jepa_full", [0.5, 0.8]), ("po_jepa_no_consistency", [0.6, 0.7]), ("matched_transformer", [0.7, 0.9])):
        folders[c] = _fake_job(root, c, e)
    for c, e in (("po_jepa_time_only", [0.6, 0.6]), ("po_jepa_space_only", [0.4, 0.9])):
        folders[c] = _fake_job(root, c, e, registration=new_registration)
    for c in ("po_jepa_full", "po_jepa_no_consistency", *SPLIT):                      # 同档 full 的初值（summarize_v7 核 08 §1.3）
        report = json.loads((folders[c]/"report.json").read_text())
        (folders[c]/"report.json").write_text(json.dumps(dict(report, initial_model_sha256="full-init")))
    return folders


@pytest.mark.parametrize("registration, status", [("old", "same_registration"), ("new", "compatible")])
def test_summarize_v7_pairs_full_against_each_ablation(tmp_path, monkeypatch, registration, status):
    from test_painter_only import _run_summary
    _jobs_for_v7(tmp_path/"results", new_registration=registration)
    s, md = _run_summary(tmp_path, monkeypatch, f"summarize_v7_split_{registration}")
    for c, mean in (("po_jepa_time_only", ((.5-.6)+(.8-.6))/2), ("po_jepa_space_only", ((.5-.4)+(.8-.9))/2)):
        pair = [x for x in s["comparisons"] if x["minuend"] == "po_jepa_full" and x["reference"] == c]
        assert len(pair) == 1 and pair[0]["compatibility"]["status"] == status and pair[0]["complete"]
        assert math.isclose(pair[0]["future"]["mean"], mean, abs_tol=1e-12)
        assert f"po_jepa_full − {c}" in [r.get("comparison") for r in s["across_seeds"]]
    assert not any("初始权重不同" in p["problem"] for p in s["problems"])
    assert not any(m["condition"] in SPLIT for m in s["missing"])


def test_summarize_v7_flags_an_ablation_whose_initial_weights_differ(tmp_path, monkeypatch):
    from test_painter_only import _run_summary
    folders = _jobs_for_v7(tmp_path/"results")
    report = json.loads((folders["po_jepa_space_only"]/"report.json").read_text())
    (folders["po_jepa_space_only"]/"report.json").write_text(json.dumps(dict(report, initial_model_sha256="other")))
    s, _ = _run_summary(tmp_path, monkeypatch, "summarize_v7_split_init")
    assert [p["problem"] for p in s["problems"] if "初始权重不同" in p["problem"]] == ["po_jepa_space_only 与 po_jepa_full 初始权重不同（08 §1.3）"]


def test_ladder_score_compares_each_ablation_with_full(tmp_path, monkeypatch):
    import test_ladder_score as t
    monkeypatch.setattr(t.ladder, "LADDER_BUDGET", dict(n=t.N, updates=20000))
    seed = tmp_path/t.LABEL/"van_der_pol"/"seed1703"
    t.write_job(seed/"identity", "identity", t.identity_distance)
    t.write_job(seed/"po_jepa_full", "po_jepa_full", t.ratio_distance(t.FULL))
    t.write_job(seed/"matched_transformer", "matched_transformer", t.ratio_distance(t.TF))
    before = t.ladder.summarize([tmp_path/t.LABEL])
    assert [(x["a"], x["b"]) for x in before["results"][0]["scenes"]["van_der_pol"]["comparisons"]] == [
        ("po_jepa_full", "matched_transformer")]                                    # 没有消融：输出和以前一样
    _write_split(t, seed)
    s = t.ladder.summarize([tmp_path/t.LABEL])
    assert s["problems"] == [] and s["missing"] == []
    scene = s["results"][0]["scenes"]["van_der_pol"]
    found = {(x["a"], x["b"]): x for x in scene["comparisons"]}
    assert set(found) == {("po_jepa_full", "matched_transformer"), ("po_jepa_time_only", "po_jepa_full"),
                          ("po_jepa_space_only", "po_jepa_full")}
    expect = lambda f: 100*sum((1-f*r)-(1-r) for r in t.FULL.values())/4
    assert math.isclose(found[("po_jepa_time_only", "po_jepa_full")]["difference"], expect(1.1), abs_tol=1e-9)
    assert math.isclose(found[("po_jepa_space_only", "po_jepa_full")]["difference"], expect(.5), abs_tol=1e-9)
    md = t.ladder.markdown(s)
    assert "po_jepa_time_only − po_jepa_full" in md and "po_jepa_space_only − po_jepa_full" in md


# ---------- 6. SPLIT-fix1（Codex SPLIT1 P2）：单项消融 − full 的配对先核训练可比性和初值 ----------

PREREG = dict(query_sequence_sha256="train-A", consumer_sha256=dict(a="x"), delivery_manifest_sha256="d", seed=1703)


def _stamp(job_root, *, registration="R", init="full-init", prereg=None, cache="C"):
    """给 test_ladder_score 的假任务补上训练配对要核的东西：report 的预登记摘要、初值摘要、冻结缓存身份和 preregistration.json。"""
    job = job_root/"run"/"job"
    report = json.loads((job/"report.json").read_text())
    report.update(registration_sha256=registration, initial_model_sha256=init, preflight=dict(cache_identity=cache))
    (job/"report.json").write_text(json.dumps(report))
    if prereg is not False:                                                         # False：不写，兼容性只能判“核不了”
        (job/"preregistration.json").write_text(json.dumps(prereg or PREREG))


def _write_split(t, seed, **stamps):
    """po_jepa_full 和两条单项消融（time_only 距离多 10%，space_only 少一半）；stamps 按条件覆盖 _stamp 的参数。"""
    time_only = {k: v*1.1 for k, v in t.FULL.items()}                               # 距离多 10%：每个 gain 少 0.1·ratio
    space_only = {k: v*.5 for k, v in t.FULL.items()}
    t.write_job(seed/"po_jepa_time_only", "po_jepa_time_only", t.ratio_distance(time_only))
    t.write_job(seed/"po_jepa_space_only", "po_jepa_space_only", t.ratio_distance(space_only))
    for c in ("po_jepa_full", *SPLIT):
        _stamp(seed/c, **stamps.get(c, {}))


def _split_summary(tmp_path, monkeypatch, **stamps):
    import test_ladder_score as t
    monkeypatch.setattr(t.ladder, "LADDER_BUDGET", dict(n=t.N, updates=20000))
    seed = tmp_path/t.LABEL/"van_der_pol"/"seed1703"
    t.write_job(seed/"identity", "identity", t.identity_distance)
    t.write_job(seed/"po_jepa_full", "po_jepa_full", t.ratio_distance(t.FULL))
    _write_split(t, seed, **stamps)
    s = t.ladder.summarize([tmp_path/t.LABEL])
    scene = s["results"][0]["scenes"]["van_der_pol"]
    return s, {(x["a"], x["b"]) for x in scene["comparisons"]}, scene["cells"]["1703"]


def test_ladder_split_pair_across_versions_is_admitted(tmp_path, monkeypatch):
    other = dict(PREREG, consumer_sha256=dict(a="y"), delivery_manifest_sha256="e")   # 只有允许不同的两个键不同
    s, pairs, _ = _split_summary(tmp_path, monkeypatch, po_jepa_time_only=dict(registration="R2", prereg=other))
    assert s["problems"] == [] and pairs == {("po_jepa_time_only", "po_jepa_full"), ("po_jepa_space_only", "po_jepa_full")}


@pytest.mark.parametrize("stamp, reason", [
    (dict(registration="R2", prereg=dict(PREREG, query_sequence_sha256="train-B")), "预登记不同：query_sequence_sha256"),
    (dict(registration="R2", cache="C2"), "冻结缓存身份不同"),
    (dict(registration="R2", prereg=False), "判 unverified：缺 preregistration.json"),
    (dict(init="other-init"), "初值和 po_jepa_full 不同"),
    (dict(init=None), "缺初值摘要"),
    (dict(registration=None), "缺预登记摘要"),
])
def test_ladder_split_pair_without_training_comparability_gives_no_call(tmp_path, monkeypatch, stamp, reason):
    s, pairs, cells = _split_summary(tmp_path, monkeypatch, po_jepa_space_only=stamp)
    assert pairs == {("po_jepa_time_only", "po_jepa_full")}                         # 只少了这一对的差值和胜负
    assert {"po_jepa_full", *SPLIT} <= set(cells)                                   # 单模型分数照出
    bad = [p for p in s["problems"] if "po_jepa_space_only − po_jepa_full 不出差值和胜负" in p]
    assert len(bad) == 1 and reason in bad[0] and len(s["problems"]) == 1

"""AUDIT1 #7（2026-12-05，Jerry 卡上定）：只有画图部分的训练臂 painter_only。

核：① 结构就是主结构的画图部分去掉潜在输入（逐数和 model.Painter 对照），不做 Π 投影，不看动作，零时长恒等；
② 参数数公式；③ 只在规模档位下能建，规格取同一档位；④ 单步只用 JEPA 损失、读出计一次、全部参数都动；
⑤ 检查点存读（含规格不同、条件不同时拒读）；⑥ 评测和监控的分发；⑦ run.py、任务表、汇总。
"""
import math
import shlex
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from po_jepa.model import PAINTER_SPEC, Painter
from po_jepa.painter_only import (CONDITION, PainterOnlyPredictor, PainterOnlySpec, build_painter_only, parameter_count,
                                  spec_from_painter)
from po_jepa.runtime import checks, comparison, evaluation, learning, training
from po_jepa.runtime import painter_only as runtime_painter_only

import test_inv_readout_inverse as inv
from test_inv_readout_inverse import CPU, ENVS, GRID, ROOT, TOOLS, arg, load_module
from test_scale import main_structure, v20000  # noqa: F401  (fixture)

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402

SMALL = dict(PAINTER_SPEC, width=24, layers=2, heads=3, feedforward=40)


def small_spec(**changes):
    return replace(spec_from_painter(SMALL, encoder_dim=inv.E, action_dim=2), **changes)


def perturbed(seed=1703, spec=None):
    """head 和 c 零初始化时 D = 0，有些错误看不出来：把 head、c 和两个门挪开。"""
    model = build_painter_only(spec or small_spec(), seed, CPU)
    g = torch.Generator().manual_seed(seed+1)
    with torch.no_grad():
        model.p_out.head.weight.copy_(torch.randn(model.p_out.head.weight.shape, generator=g)*.2)
        model.p_out.head.bias.copy_(torch.randn(model.p_out.head.bias.shape, generator=g)*.1)
        model.p_out.offset.copy_(torch.randn(model.p_out.offset.shape, generator=g)*.05)
        model.paint_rate.add_(.3)
        model.erase_rate.add_(1.)
    return model


# ---------- 1. 结构 ----------

def test_equals_the_main_painter_without_its_latent_input_and_without_pi():
    """同一套权重装进主结构的 model.Painter（潜在输入 Linear 置零、Y 给零），Ẑ = Z + ρ_p·D − ρ_e·Z 逐数相同。"""
    model = perturbed().eval()
    painter = Painter(inv.E, 64, SMALL)
    with torch.no_grad():
        painter.read.copy_(model.p_in.weight.t())
        painter.offset.copy_(model.p_out.offset)
        painter.paint_rate.copy_(model.paint_rate)
        painter.erase_rate.copy_(model.erase_rate)
        painter.latent.weight.zero_()
        painter.latent.bias.zero_()
        painter.position.weight.copy_(model.position.weight)
        painter.duration.weight.copy_(model.duration.weight)
        painter.body.load_state_dict(model.body.state_dict())
        painter.head.load_state_dict(model.p_out.head.state_dict())
    painter.eval()
    z = inv.make_z(3, seed=2)
    duration = inv.durations(1., 2.5, 8.)
    controls = inv.make_controls([1., 2.5, 8.], seed=2)
    with torch.no_grad():
        zeros = torch.zeros(3, z.shape[1], 64)
        stroke = painter(z, zeros, zeros, GRID, duration)
        paint, erase = painter.gates(duration)
        expected = z+paint[:, None, None]*stroke-erase[:, None, None]*z
        actual = model(z, controls, duration, GRID)
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-6)
    assert (actual-z).abs().max() > 1e-2


def test_ignores_the_actions_zero_duration_is_identity_and_init_only_erases():
    model = perturbed().eval()
    z = inv.make_z(2, seed=4)
    duration = inv.durations(2., 4.)
    with torch.no_grad():
        a = model(z, inv.make_controls([2., 4.], seed=4), duration, GRID)
        b = model(z, inv.make_controls([2., 4.], seed=9), duration, GRID)
        assert torch.equal(a, b)                                                   # 不看动作
        assert torch.equal(model(z, inv.make_controls([1., 1.], seed=4), inv.durations(0., 0.), GRID), z)   # ρ(0) = 0
        fresh = build_painter_only(small_spec(), 1703, CPU).eval()
        _, erase = fresh.gates(duration)
        torch.testing.assert_close(fresh(z, inv.make_controls([2., 4.], seed=4), duration, GRID), z*(1-erase[:, None, None]),
                                   rtol=0, atol=1e-6)                              # 初始 D = 0：只剩擦除门
        torch.testing.assert_close(erase.double(), 1-.99**duration, rtol=1e-6, atol=0)
    with pytest.raises(ValueError):
        model(z, inv.make_controls([2., 4.], seed=4), duration.float(), GRID)    # 时长合同和主结构相同


def test_parameter_count_formula_and_relation_to_the_main_painter():
    for spec in (small_spec(), spec_from_painter(dict(PAINTER_SPEC, width=120, layers=4, heads=4, feedforward=480),
                                                 encoder_dim=1408, action_dim=2)):
        model = PainterOnlyPredictor(spec)
        assert sum(p.numel() for p in model.parameters()) == parameter_count(spec)
        painter = Painter(spec.encoder_dim, 64, dict(PAINTER_SPEC, width=spec.width, layers=spec.layers, heads=spec.heads,
                                                     feedforward=spec.feedforward))
        assert parameter_count(spec) == sum(p.numel() for p in painter.parameters())-(2*64+1)*spec.width
    with pytest.raises(ValueError):
        small_spec(heads=5)
    with pytest.raises(ValueError):
        spec_from_painter({k: v for k, v in SMALL.items() if k != "frequencies"}, encoder_dim=96, action_dim=2)


# ---------- 2. 只在规模档位下 ----------

def test_built_only_at_a_scale_tier_with_the_tier_painter(v20000, monkeypatch):
    main_structure(monkeypatch, "1m")
    model, loss = comparison.build_condition(CONDITION, CPU)
    tier = checks.scale_tier()["painter"]
    assert type(model) is PainterOnlyPredictor and loss.time_weight == loss.space_weight == 0.
    assert (model.spec.width, model.spec.layers, model.spec.heads, model.spec.feedforward) == (
        tier["width"], tier["layers"], tier["heads"], tier["feedforward"])
    assert model.spec.frequencies == PAINTER_SPEC["frequencies"] and model.spec.encoder_dim == 1408
    full = comparison.build_condition("po_jepa_full", CPU)[0]
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in full.painter.parameters())-(2*64+1)*tier["width"]
    again = comparison.build_condition(CONDITION, CPU)[0]                       # 同一种子，初值逐位相同
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), again.parameters()))
    assert CONDITION in checks.SCALE_CONDITIONS and CONDITION in evaluation.CONDITIONS
    from po_jepa.runtime import v7jobs
    assert CONDITION in v7jobs.JOB_CONDITIONS
    main_structure(monkeypatch)                                                 # 不在档位：建不出来
    with pytest.raises(ValueError):
        comparison.build_condition(CONDITION, CPU)
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="painter_only"):
        comparison.build_condition(CONDITION, CPU)


def test_registration_checks_the_tier_spec_and_formula(v20000, monkeypatch):
    main_structure(monkeypatch, "1m")
    registration, sequence, _ = comparison.preregister()
    model = comparison.build_condition(CONDITION, CPU)[0]
    comparison._validate_registration(CONDITION, model, sequence, registration)
    with pytest.raises(ValueError, match="spec"):
        comparison._validate_registration(CONDITION, PainterOnlyPredictor(replace(model.spec, feedforward=472)), sequence, registration)
    with pytest.raises(ValueError, match="consumer"):
        comparison._validate_registration(CONDITION, model, sequence, dict(registration, consumer_sha256={}))
    with pytest.raises(TypeError):
        comparison._validate_registration(CONDITION, comparison.build_condition("matched_transformer", CPU)[0], sequence, registration)


# ---------- 3. 训练、检查点 ----------

def jepa_only():
    return inv.config(time_weight=0., space_weight=0.)


def test_step_is_jepa_only_counts_one_readout_and_moves_every_parameter():
    model = perturbed()
    model.train()
    optimizer = comparison.make_optimizer(model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    batch = inv.make_batch([1., 2., 4., 8.])
    result, scales = comparison._observed_update(CONDITION, model, optimizer, batch, jepa_only(), 3)
    assert len(scales) == 1 and result.completed_steps == 4
    assert result.loss_values["time"] is None and result.loss_values["space"] is None
    assert set(result.loss_values) == learning.loss_names(jepa_only())
    with torch.no_grad():
        expected = training.jepa_distance(PainterOnlyPredictor.forward(_copy(before, model.spec), batch.raw_z, batch.controls,
                                                                        batch.duration, batch.transfer.source),
                                          batch.raw_target, config=jepa_only()).mean.item()
    assert math.isclose(result.loss_values["jepa"], expected, rel_tol=1e-6)
    for name, p in model.named_parameters():
        assert not torch.equal(p, before[name]), name
    assert comparison.consistency_share(CONDITION, model, batch, jepa_only(), 1000) is None
    assert comparison.monitored_consistency_terms(CONDITION, jepa_only()) is None
    with pytest.raises(ValueError):                                             # 损失标签是 no_consistency：λ 不为 0 拒绝
        comparison.condition_step(CONDITION, model, optimizer, batch, inv.config(), 4)


def _copy(state, spec):
    model = PainterOnlyPredictor(spec)
    model.load_state_dict(state)
    return model.train()


def test_fresh_model_trains_from_the_zero_head():
    """head、c 零初始化时第一步也有梯度（主体的梯度是 0 张量，不是 None），不会被“梯度缺失”拦下。"""
    model = build_painter_only(small_spec(), 1703, CPU).train()
    optimizer = comparison.make_optimizer(model)
    comparison.condition_step(CONDITION, model, optimizer, inv.make_batch([1., 2.]), jepa_only(), 0)
    assert model.p_out.head.weight.abs().max() > 0


def sampling(step):
    return dict(kind="explicit_prepared_batches", next_batch_index=step,
                query_generator_state=torch.Generator().manual_seed(2703).get_state())


def test_checkpoint_round_trip_and_refusals(tmp_path):
    from test_training import e06_provenance
    source = perturbed()
    optimizer = comparison.make_optimizer(source)
    source.train()
    comparison.condition_step(CONDITION, source, optimizer, inv.make_batch([1., 2.]), jepa_only(), 0)
    (tmp_path/"checkpoints").mkdir()
    path = tmp_path/"checkpoints"/"step-0001.pt"
    digest = comparison.save_checkpoint(CONDITION, path, source, optimizer, jepa_only(), 1, sampling(1), e06_provenance())
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["condition"] == CONDITION and payload["model_config"]["width"] == 24
    selected = dict(step=1, mean=.5, checkpoint="checkpoints/step-0001.pt", checkpoint_sha256=digest,
                    checkpoint_provenance=e06_provenance())
    target = build_painter_only(small_spec(), 4, CPU)
    progress = evaluation.load_selected_checkpoint(CONDITION, selected, model=target, optimizer=comparison.make_optimizer(target),
                                                   config=jepa_only(), expected_provenance=e06_provenance(), root=tmp_path)
    assert progress.completed_steps == 1 and not target.training
    assert all(torch.equal(p, dict(source.named_parameters())[n]) for n, p in target.named_parameters())
    other = build_painter_only(small_spec(feedforward=48), 4, CPU)
    with pytest.raises((ValueError, RuntimeError)):
        evaluation.load_selected_checkpoint(CONDITION, selected, model=other, optimizer=comparison.make_optimizer(other),
                                            config=jepa_only(), expected_provenance=e06_provenance(), root=tmp_path)
    with pytest.raises(ValueError):                                             # 条件名不对
        runtime_painter_only.load_checkpoint(path, digest, target, comparison.make_optimizer(target), inv.config(),
                                             e06_provenance())
    import hashlib
    tampered = dict(payload, condition="koopman")                              # 同格式、别的条件：拒读
    other_path = tmp_path/"checkpoints"/"koopman.pt"
    torch.save(tampered, other_path)
    with pytest.raises(ValueError, match="condition"):
        runtime_painter_only.load_checkpoint(other_path, hashlib.sha256(other_path.read_bytes()).hexdigest(), target,
                                             comparison.make_optimizer(target), jepa_only(), e06_provenance())
    with pytest.raises(FileExistsError):
        comparison.save_checkpoint(CONDITION, path, source, optimizer, jepa_only(), 1, sampling(1), e06_provenance())


def test_evaluation_batch_uses_the_generic_two_segment_path():
    model = perturbed().eval()
    batch = inv.make_batch([2., 4.])
    metrics = comparison.evaluate_batch(model, batch.raw_z, batch.controls, batch.duration, batch.transfer, batch.raw_target,
                                        jepa_only())
    assert set(metrics) == {"future_jepa_distance", "tcd_frobenius", "scd_frobenius"}
    assert all(torch.isfinite(m.values).all() for m in metrics.values())


# ---------- 4. 入口、任务表、汇总 ----------

def test_run_py_takes_painter_only_only_at_a_tier(monkeypatch, tmp_path):
    import subprocess
    run = load_module(ROOT/"run.py", "run_painter_only")
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append((argv, env)) or subprocess.CompletedProcess(argv, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    common = ["run", "--features-root", str(tmp_path), "--system", "van_der_pol", "--trajectories", "2000", "--updates", "20000",
              "--device", "cpu", "--condition", CONDITION]
    structure = ["--complement", "shared", "--readout-inverse", "b", "--bounded-expansion", "be"]
    assert run.main([*common, *structure, "--scale", "10m", "--output", str(tmp_path/"o")]) == 0
    assert seen[-1][1]["PO_JEPA_SCALE"] == "10m" and seen[-1][0][seen[-1][0].index("--condition")+1] == CONDITION
    for argv in (common, [*common, *structure], [*common, *structure, "--scale", "base"]):
        with pytest.raises(SystemExit):
            run.main([*argv, "--output", str(tmp_path/"bad")])


def runs_of(lines):
    return [shlex.split(l) for l in lines if l.startswith("python run.py ")]


def test_job_file_puts_the_arm_in_the_ladder_root(tmp_path):
    for tier in jobs.SCALE_TIERS:
        lines = jobs.job_lines("scale-painter-only", scales=(tier,))
        python = runs_of(lines)
        ladder = {(arg(a, "--system"), arg(a, "--condition")): a for a in runs_of(jobs.job_lines("scale-ladder", scales=(tier,)))
                  if a[2] == "run"}
        expected = [(s, CONDITION) for s in ("van_der_pol", "double_well")]
        if tier != "1m":                                                          # 1m 的无一致性对照已在阶梯里
            expected += [(s, "po_jepa_no_consistency") for s in ("van_der_pol", "double_well")]
        assert [(arg(a, "--system"), arg(a, "--condition")) for a in python] == expected
        for a in python:                                                          # 和同场景阶梯 full 只差条件和输出目录
            full = ladder[(arg(a, "--system"), "po_jepa_full")]
            strip = lambda argv: [x for i, x in enumerate(argv) if i == 0 or argv[i-1] not in ("--condition", "--output")]
            assert strip(a) == strip(full)
            assert arg(a, "--output") == f"{jobs.scale_root(tier)}/{arg(a, '--system')}/seed1703/{arg(a, '--condition')}"
            assert arg(a, "--scale") == tier and arg(a, "--bounded-expansion") == "be"
        if tier == "1m":
            assert ladder[("van_der_pol", "po_jepa_no_consistency")]
        sections = [l.split()[2] for l in lines if l.startswith("# =====")]
        assert sections == [f"S{tier}-P", f"S{tier}-PE"]
        assert lines[-2].endswith(f"{jobs.scale_root(tier)}/summary-van_der_pol-double_well-painter-only")
        # LSCORE：同一结果根再出一份阶梯主分数（painter_only 一起打分）
        assert lines[-1] == (f"python tools/summarize_ladder.py --results {jobs.scale_root(tier)} "
                             f"--output {jobs.scale_root(tier)}/score-van_der_pol-double_well-painter-only")
    assert len(runs_of(jobs.job_lines("scale-painter-only", scales=("3m",), scenes=("double_well",)))) == 2
    for kwargs in (dict(scales=("1g",)), dict(scales=()), dict(scales=("3m",), scenes=("advection_diffusion",)),
                   dict(scales=("3m",), conditions=("po_jepa_full",)), dict(scales=("3m",), spectral_cap="1")):
        with pytest.raises(ValueError):
            jobs.job_lines("scale-painter-only", **kwargs)
    path = tmp_path/"jobs.txt"
    path.write_text("\n".join(jobs.job_lines("scale-painter-only", scales=("30m",)))+"\n", encoding="utf-8")
    run_jobs = load_module(TOOLS/"run_jobs.py", "run_jobs_painter_only")
    assert [s["name"] for s in run_jobs.parse_sections(path)] == ["S30m-P", "S30m-PE"]
    assert run_jobs.priority(" --condition painter_only ") == 1


def test_job_lines_are_accepted_by_run_py(tmp_path, monkeypatch):
    entry = load_module(ROOT/"run.py", "painter_only_run_py")
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: Namespace(returncode=0))
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    for argv in runs_of(jobs.job_lines("scale-painter-only", scales=jobs.SCALE_TIERS)):
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, argv


def test_summary_knows_the_arm():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_painter_only")
    assert summary.SCALE_EXTRA_CONDITIONS == (comparison.PAINTER_ONLY,) and CONDITION in summary.REFERENCES
    full = dict(job=dict(condition="po_jepa_full"))
    groups = {("van_der_pol-2000", 20000, 1703): {"po_jepa_full": full, CONDITION: full},
              ("double_well-2000", 20000, 1703): {"po_jepa_full": full}}
    missing = summary.missing_jobs(groups)
    assert dict(dataset="double_well-2000", updates=20000, seed=1703, condition=CONDITION) in missing
    assert not any(m["condition"] == CONDITION for m in summary.missing_jobs({k: v for k, v in groups.items() if CONDITION not in v}))


# PO1 审核（Codex P2-1、P2-2）：no_consistency − painter_only 的直接配对，和跨版本配对的兼容性核对。
def _fake_job(root, condition, errors, *, registration="old", prereg=None, cache="c0", queries=None, manifests=None,
              dataset="van_der_pol-2000", seed=1703):
    import json
    folder = root/condition/"run"/"job"
    rows = folder/"evaluation"/condition/"rows"
    rows.mkdir(parents=True)
    job = dict(condition=condition, dataset=dataset, seed=seed, updates=20000)
    prereg = dict(prereg or dict(query_sequence_sha256="q", dataset=dataset, consumer_sha256={"a.py": registration},
                                 delivery_manifest_sha256=registration))
    (folder/"job.json").write_text(json.dumps(job))
    (folder/"COMPLETE.json").write_text("{}")
    (folder/"preregistration.json").write_text(json.dumps(prereg))
    (folder/"report.json").write_text(json.dumps(dict(
        registration_sha256=f"reg-{json.dumps(prereg, sort_keys=True)}", initial_model_sha256=condition,
        preflight=dict(cache_identity=dict(encode_report_sha256=cache)), best=dict(step=1),
        training=dict(completed_updates=10))))
    queries = queries or [dict(kind="point", trajectory_id=t, start_tick=0, duration_cycles=1.0, grid_size=16, stratum=None)
                          for t in range(len(errors))]
    (folder/"evaluation"/condition/"registration.json").write_text(json.dumps(dict(queries=queries, sources={"e.py": registration})))
    for i, (q, e) in enumerate(zip(queries, errors)):
        (rows/f"{i:05d}.json").write_text(json.dumps(dict(
            query=q, status="ok", values=dict(future_jepa_distance=e, delta_act=0.0, tcd_normalized=0.0),
            source=dict(actual_manifest_sha256=(manifests or {}).get(i, f"m{i}")),
            donor=dict(manifest_sha256=f"d{i}"))))
    return folder


def _run_summary(tmp_path, monkeypatch, name):
    import json
    summary = load_module(TOOLS/"summarize_v7.py", name)
    out = tmp_path/"summary"
    monkeypatch.setattr(sys, "argv", ["summarize_v7.py", "--results", str(tmp_path/"results"), "--output", str(out)])
    summary.main()
    return json.loads((out/"summary.json").read_text()), (out/"SUMMARY.md").read_text(encoding="utf-8")


def test_summary_pairs_no_consistency_against_painter_only(tmp_path, monkeypatch):
    root = tmp_path/"results"
    for c, e in (("po_jepa_full", [0.5, 0.8]), ("po_jepa_no_consistency", [0.6, 0.7]), ("matched_transformer", [0.7, 0.9]),
                 (CONDITION, [0.9, 1.0])):
        _fake_job(root, c, e)
    s, md = _run_summary(tmp_path, monkeypatch, "summarize_v7_po_pairs")
    direct = [c for c in s["comparisons"] if c["minuend"] == "po_jepa_no_consistency" and c["reference"] == CONDITION]
    assert len(direct) == 1
    f = direct[0]["future"]
    assert math.isclose(f["mean"], -0.3) and math.isclose(f["se"], 0.0, abs_tol=1e-12) and f["full_better"] == 2
    assert f["complete"] and direct[0]["compatibility"]["status"] == "same_registration"
    labels = [r["comparison"] for r in s["across_seeds"] if "comparison" in r]
    assert "po_jepa_no_consistency − painter_only" in labels and "po_jepa_full − painter_only" in labels
    assert "po_jepa_no_consistency − painter_only" in md and "前项 − 后项" in md
    assert all(r["seeds"] == 1 for r in s["across_seeds"] if "comparison" in r)   # 前项不同的配对不混进同一行
    assert not any(c["minuend"] == "po_jepa_no_consistency" and c["reference"] != CONDITION for c in s["comparisons"])


@pytest.mark.parametrize("change, status, reason", [
    (dict(), "compatible", None),
    (dict(prereg=dict(query_sequence_sha256="other", dataset="van_der_pol-2000", consumer_sha256={}, delivery_manifest_sha256="n")),
     "incompatible", "预登记不同：query_sequence_sha256"),
    (dict(cache="c1"), "incompatible", "冻结缓存身份不同"),
    (dict(queries=[dict(kind="point", trajectory_id=t, start_tick=1, duration_cycles=1.0, grid_size=16, stratum=None) for t in range(2)]),
     "incompatible", "评测查询列表不同"),
    (dict(manifests={1: "changed"}), "incompatible", "逐窗口历史 manifest 不同：1 个窗口"),
    (dict(errors=[0.9]), "incompatible", "完整窗口集合不同"),
])
def test_summary_checks_cross_version_pairs(tmp_path, monkeypatch, change, status, reason):
    root = tmp_path/"results"
    for c, e in (("po_jepa_full", [0.5, 0.8]), ("po_jepa_no_consistency", [0.6, 0.7]), ("matched_transformer", [0.7, 0.9])):
        _fake_job(root, c, e)
    change = dict(change)
    _fake_job(root, CONDITION, change.pop("errors", [0.9, 1.0]), registration="new", **change)
    s, md = _run_summary(tmp_path, monkeypatch, f"summarize_v7_po_cross_{status}_{abs(hash(str(change)))}")
    pairs = [c for c in s["comparisons"] if c["reference"] == CONDITION]
    assert len(pairs) == 2 and all(c["compatibility"]["status"] == status for c in pairs)
    assert any(p["problem"] == "预登记 SHA 不一致" for p in s["problems"])
    labels = [r["comparison"] for r in s["across_seeds"] if "comparison" in r]
    if status == "compatible":
        assert pairs[0]["compatibility"]["evidence"]["consumer_files_differ"] == ["a.py"]
        assert pairs[0]["compatibility"]["evidence"]["evaluation_sources_differ"] == ["e.py"]
        assert "po_jepa_no_consistency − painter_only" in labels and "可比" in md
    else:
        assert any(reason in r for r in pairs[0]["compatibility"]["reasons"])
        if reason == "完整窗口集合不同":
            assert all(c["future"]["only_full"] == 1 and not c["complete"] for c in pairs)
        assert "po_jepa_full − painter_only" not in labels and "po_jepa_no_consistency − painter_only" not in labels
        assert any("跨版本兼容性不通过" in p["problem"] for p in s["problems"]) and "不通过，不进平均" in md
        assert "po_jepa_full − po_jepa_no_consistency" in labels   # 同版本的配对不受影响


def test_summary_cross_version_without_records_is_unverified(tmp_path, monkeypatch):
    root = tmp_path/"results"
    for c, e in (("po_jepa_full", [0.5, 0.8]), ("po_jepa_no_consistency", [0.6, 0.7]), ("matched_transformer", [0.7, 0.9])):
        _fake_job(root, c, e)
    folder = _fake_job(root, CONDITION, [0.9, 1.0], registration="new")
    (folder/"preregistration.json").unlink()
    s, md = _run_summary(tmp_path, monkeypatch, "summarize_v7_po_unverified")
    pairs = [c for c in s["comparisons"] if c["reference"] == CONDITION]
    assert all(c["compatibility"]["status"] == "unverified" for c in pairs)
    assert any("缺 preregistration.json" in r for r in pairs[0]["compatibility"]["reasons"])
    assert "未核实，不进平均" in md and "po_jepa_full − painter_only" not in [r.get("comparison") for r in s["across_seeds"]]

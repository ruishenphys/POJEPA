"""SEGSUP（2026-12-05，AUDIT1 #9，Jerry 定打开分段真值监督）：规模阶梯之外的分段真值训练臂。

核对三件事：
1. 在主结构（BE + 画图部分 + 互逆 b、多段切分）上，分段真值项就是“分段链终点对真值的 JEPA 距离 × w(s)·β”，分段链用独立写法
   （逐段 split_action_segments 再串起来，和 losses._partition_core 的 _exact_split_slice 不同路径）重算对照；梯度对 β 线性、能到画图部分；
   β = 0 时一步训练和不写这个字段逐位相同。
2. 任务文件：每条训练行和同档阶梯的 po_jepa_full 只差 --segment-truth 和 --output；run.py 收这些行；档位下的变体、标定路径、条件限制。
3. tools/segment_truth_compare.py 的配对统计和拒绝条件（β 登记不符、没有 β = 0、测试窗口不同）。
"""
import copy
import json
import math
import shlex
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from po_jepa import losses
from po_jepa.actions import select_action_rows, split_action_segments
from po_jepa.rollout_supervision import segment_truth_term
from po_jepa.runtime import checks, learning, training

import test_inv_readout_inverse as inv
from test_inv_readout_inverse import CPU, ENVS, GRID, ROOT, TOOLS, arg, load_module
from test_scale import E_WIDE, main_structure, make_wide, perturb_wide, v20000  # noqa: F401  (fixture)

sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402
import segment_truth_compare as compare  # noqa: E402


@pytest.fixture
def wide(monkeypatch):
    monkeypatch.setattr(inv, "E", E_WIDE)
    return perturb_wide(make_wide())


@pytest.fixture
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def independent_chain(model, raw_z, controls, total, levels):
    """逐行：k = levels[b]，h = T/2^k，用 split_action_segments 每次切下长 h 的一段，前一段的 raw 输出作下一段的输入。"""
    out = []
    for b, k in enumerate(levels.tolist()):
        rows = select_action_rows(controls, [b])
        h = total[b:b+1]/2**k
        state, rest = raw_z[b:b+1], rows
        for i in range(2**k-1):
            pair = split_action_segments(rest, tau=h.clone(), sigma=total[b:b+1]-h*(i+1))
            state, rest = model(state, pair.first, h.clone(), GRID), pair.second
        out.append(model(state, rest, h.clone(), GRID))
    return torch.cat(out)


# ---------- 1. 主结构上的这一项 ----------

def test_term_is_the_jepa_distance_of_the_independent_chain_on_the_main_structure(wide):
    batch = inv.make_batch([1., 2., 4., 8.])
    cfg = inv.config(segment_truth_weight=1.)
    step = 5
    temporal, _ = losses.time_consistency(wide, batch.raw_z, batch.controls, batch.tau, batch.sigma, GRID, config=cfg, step=step,
                                          sample_ids=batch.sample_ids)
    levels = losses.dyadic_levels(batch.duration, batch.sample_ids, step=step)
    assert set(levels.tolist()) != {1}                                   # 这批里要有 k > 1，否则只核到二等分
    chain = independent_chain(wide, batch.raw_z, batch.controls, batch.duration, levels)
    assert torch.allclose(temporal.composed, chain, rtol=1e-5, atol=1e-5)
    loss, weighted = segment_truth_term(temporal, batch.raw_target, config=cfg, consistency_scale=.5)
    # 独立写法的 JEPA 距离：两侧沿 E 无 affine LN，p = 1，按 (N, E) 和 batch 取均值，真值停梯度
    ln = lambda x: (x-x.mean(-1, keepdim=True))/torch.sqrt(x.var(-1, unbiased=False, keepdim=True)+1e-5)
    expected = (ln(chain)-ln(batch.raw_target)).abs().mean(dim=(1, 2)).double().mean()
    assert torch.allclose(loss.mean, expected, rtol=1e-5, atol=1e-7)
    assert torch.allclose(weighted, .5*loss.mean, rtol=1e-12, atol=0)


@pytest.mark.parametrize("beta", [0.5, 2.])
def test_gradient_is_linear_in_beta_and_reaches_the_painter_and_dynamics(wide, beta, one_thread):
    batch = inv.make_batch([2., 4., 8.])
    grads = {}
    for b in (1., beta):
        cfg = inv.config(segment_truth_weight=b)
        wide.zero_grad(set_to_none=True)
        temporal, _ = losses.time_consistency(wide, batch.raw_z, batch.controls, batch.tau, batch.sigma, GRID, config=cfg, step=3,
                                              sample_ids=batch.sample_ids)
        segment_truth_term(temporal, batch.raw_target, config=cfg, consistency_scale=1.)[1].backward()
        grads[b] = {n: p.grad.detach().clone() for n, p in wide.named_parameters() if p.grad is not None}
    assert set(grads[1.]) == set(grads[beta])
    for name, g in grads[1.].items():
        assert torch.allclose(grads[beta][name], beta*g, rtol=1e-6, atol=0), name   # 单线程下 β 只是乘在标量上
    for name in ("painter.head.weight", "painter.latent.weight", "p_in.log_scale", "dynamics.token_v.weight"):
        assert grads[1.][name].abs().sum() > 0, name


def test_full_step_with_beta_on_the_main_structure(wide, one_thread):
    batch = inv.make_batch([1., 2., 4., 8.])
    warm = dict(consistency_warmup_updates=8)
    runs = {}
    for name, cfg in (("absent", inv.config(**warm)), ("zero", inv.config(segment_truth_weight=0., **warm)),
                      ("half", inv.config(segment_truth_weight=.5, **warm)), ("two", inv.config(segment_truth_weight=2., **warm))):
        model = copy.deepcopy(wide)
        model.train()
        result = training.train_step(model, training.make_optimizer(model), batch, loss_config=cfg, completed_steps=4)
        runs[name] = (result, {n: p.detach().clone() for n, p in model.named_parameters()})
    # β = 0：和不写这个字段同一次更新，逐位相同（单线程）
    assert runs["absent"][0].loss_values == runs["zero"][0].loss_values
    assert all(torch.equal(runs["absent"][1][n], runs["zero"][1][n]) for n in runs["absent"][1])
    off = runs["absent"][0].loss_values
    for name, beta in (("half", .5), ("two", 2.)):
        on = runs[name][0].loss_values
        assert set(on) == learning.loss_names(inv.config(segment_truth_weight=beta))
        for key in learning.LOSS_NAMES-{"total"}:
            assert on[key] == off[key]                                   # 同一次前向：JEPA、两项一致性都不变
        assert on["weighted_segment"] == pytest.approx(4/8*beta*on["segment_jepa"], rel=1e-12)   # w(s) = 4/8
        assert on["total"] == pytest.approx(off["total"]+on["weighted_segment"], rel=1e-12)
        assert any(not torch.equal(runs[name][1][n], runs["absent"][1][n]) for n in runs["absent"][1])
    assert runs["half"][0].loss_values["segment_jepa"] == runs["two"][0].loss_values["segment_jepa"]


@pytest.mark.parametrize("beta", ["0.5", "1", "2"])
def test_tier_variant_keeps_the_calibration_and_only_takes_full(v20000, monkeypatch, beta):
    main_structure(monkeypatch, scale="1m")
    calibration = checks.v7_calibration_path()
    suffix = checks.v7_variant_suffix()
    monkeypatch.setenv(checks.SEGMENT_TRUTH_ENV, beta)
    assert checks.v7_variant()["segment_truth"] == beta and checks.segment_truth_suffix(checks.v7_variant()) == f"~st{beta}"
    assert checks.v7_variant_suffix() == suffix and checks.v7_calibration_path() == calibration     # 不另标定
    assert checks.load_protocol()["loss"]["segment_truth_weight"] == float(beta)
    checks.require_variant_allowed("po_jepa_full")
    for condition in ("matched_transformer", "po_jepa_no_consistency", "painter_only", None):
        with pytest.raises(ValueError):
            checks.require_variant_allowed(condition, "标定")
    for bad in ("3", "1.0", "0.25"):
        monkeypatch.setenv(checks.SEGMENT_TRUTH_ENV, bad)
        with pytest.raises(ValueError, match=checks.SEGMENT_TRUTH_ENV):
            checks.v7_variant()


def test_run_py_and_checks_list_the_same_betas():
    source = (ROOT/"run.py").read_text(encoding="utf-8")
    assert "'--segment-truth',choices=('0','0.5','1','2')" in source
    assert checks.SEGMENT_TRUTHS == ("0", "0.5", "1", "2") == compare.BETAS
    assert set(jobs.SCALE_SEGMENT_TRUTH["betas"]) == set(checks.SEGMENT_TRUTHS)-{"0"}
    assert jobs.SCALE_SEGMENT_TRUTH["condition"] in checks.SEGMENT_TRUTH_CONDITIONS


# ---------- 2. 任务文件 ----------

def runs_of(lines):
    return [shlex.split(l) for l in lines if l.startswith("python run.py ")]


def strip(argv, flags=("--segment-truth", "--output")):
    return [x for i, x in enumerate(argv) if x not in flags and (i == 0 or argv[i-1] not in flags)]


@pytest.mark.parametrize("tier", jobs.SCALE_TIERS)
def test_job_file_differs_from_the_ladder_only_in_beta_and_output(tier):
    lines = jobs.job_lines("scale-segment-truth", scales=(tier,))
    ladder = {arg(a, "--system"): a for a in runs_of(jobs.job_lines("scale-ladder", scales=(tier,)))
              if a[2] == "run" and arg(a, "--condition") == "po_jepa_full"}
    python = runs_of(lines)
    assert [(arg(a, "--segment-truth"), arg(a, "--system")) for a in python] == [
        (b, s) for b in ("0.5", "1", "2") for s in ("van_der_pol", "double_well")]
    for a in python:
        full = ladder[arg(a, "--system")]
        assert arg(full, "--segment-truth") == "0" and strip(a) == strip(full)
        beta = arg(a, "--segment-truth")
        assert arg(a, "--output") == f"{jobs.scale_root(tier)}-st{beta}/{arg(a, '--system')}/seed1703/po_jepa_full"
        assert arg(a, "--output") != arg(full, "--output")
    sections = [l.split()[2] for l in lines if l.startswith("# =====")]
    assert sections == [f"S{tier}-ST", f"S{tier}-STE"]
    summaries = [l for l in lines if l.startswith("python tools/summarize_v7.py")]
    assert len(summaries) == 3 and all(f"-st{b} " in s for b, s in zip(("0.5", "1", "2"), summaries))
    tool = shlex.split(lines[-1])
    assert tool[:2] == ["python", "tools/segment_truth_compare.py"]
    pairs = [tool[i+1] for i, x in enumerate(tool) if x == "--run"]
    assert pairs[:2] == [f"0={jobs.scale_root(tier)}/{s}/seed1703/po_jepa_full" for s in ("van_der_pol", "double_well")]
    assert pairs[2:] == [f"{arg(a, '--segment-truth')}={arg(a, '--output')}" for a in python]


def test_job_file_options_and_refusals(tmp_path):
    one = runs_of(jobs.job_lines("scale-segment-truth", scales=("30m",), betas=("1",), scenes=("double_well",)))
    assert len(one) == 1 and arg(one[0], "--segment-truth") == "1" and arg(one[0], "--scale") == "30m"
    assert [arg(a, "--segment-truth") for a in runs_of(jobs.job_lines("scale-segment-truth", scales=("1m",), betas=("2", "0.5")))] == \
        ["0.5", "0.5", "2", "2"]
    for kwargs in (dict(scales=("1g",)), dict(scales=()), dict(scales=("1m",), betas=("0",)), dict(scales=("1m",), betas=("1", "1")),
                   dict(scales=("1m",), betas=("3",)), dict(scales=("1m",), scenes=("advection_diffusion",)),
                   dict(scales=("1m",), conditions=("po_jepa_full",)), dict(scales=("1m",), spectral_cap="1")):
        with pytest.raises(ValueError):
            jobs.job_lines("scale-segment-truth", **kwargs)
    with pytest.raises(ValueError, match="--betas"):
        jobs.job_lines("scale-ladder", scales=("1m",), betas=("1",))
    path = tmp_path/"jobs.txt"
    path.write_text("\n".join(jobs.job_lines("scale-segment-truth", scales=("1m",)))+"\n", encoding="utf-8")
    run_jobs = load_module(TOOLS/"run_jobs.py", "run_jobs_segment_truth")
    assert [s["name"] for s in run_jobs.parse_sections(path)] == ["S1m-ST", "S1m-STE"]
    assert jobs.main(["--stage", "scale-segment-truth", "--scales", "1m", "--betas", "1"]) == 0


def test_job_lines_are_accepted_by_run_py(tmp_path, monkeypatch):
    entry = load_module(ROOT/"run.py", "segment_truth_run_py")
    seen = []
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    for argv in runs_of(jobs.job_lines("scale-segment-truth", scales=jobs.SCALE_TIERS)):
        for name in ENVS:
            monkeypatch.delenv(name, raising=False)
        Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, argv
        assert seen[-1]["PO_JEPA_SEGMENT_TRUTH"] == arg(argv, "--segment-truth") and seen[-1]["PO_JEPA_SCALE"] == arg(argv, "--scale")


# ---------- 3. 配对比较工具 ----------

def write_job(root, beta, values, *, seed=1703, dataset="van_der_pol-2000", condition="po_jepa_full", sha="a"):
    """values: {(轨迹, 时长): (直接, 滚动)}；写成 run.py 输出目录的最小形状（summarize_v7.load_job 读得进）。"""
    variant = dict(temporal_partition="dyadic", scale="1m", **({"segment_truth": beta} if beta != "0" else {}))
    (root/"evaluation"/condition/"rows").mkdir(parents=True)
    (root/"job.json").write_text(json.dumps(dict(condition=condition, dataset=dataset, updates=20000, seed=seed, variant=variant)))
    (root/"report.json").write_text(json.dumps(dict(registration_sha256=sha, best=dict(step=100), training={})))
    (root/"COMPLETE.json").write_text("{}")
    for i, ((traj, t), (direct, rolled)) in enumerate(sorted(values.items())):
        query = dict(kind="point", trajectory_id=traj, start_tick=0, duration_cycles=t, grid_size=16, stratum=None)
        row = dict(status="ok", query=query, values=dict(future_jepa_distance=direct, rollout_future_jepa_distance=rolled))
        (root/"evaluation"/condition/"rows"/f"{i:04d}.json").write_text(json.dumps(row))
    return root


BASE = {("a", 1.): (.5, .5), ("a", 2.): (.6, .7), ("a", 4.): (.7, .9), ("b", 2.): (.4, .5), ("b", 4.): (.5, .6)}
ARM = {("a", 1.): (.45, .45), ("a", 2.): (.55, .5), ("a", 4.): (.65, .6), ("b", 2.): (.4, .38), ("b", 4.): (.5, .44)}


def test_compare_statistics_by_hand(tmp_path):
    base = write_job(tmp_path/"b0", "0", BASE)
    arm = write_job(tmp_path/"b1", "1", ARM, sha="b")
    out = tmp_path/"out"
    assert compare.main(["--run", f"0={base}", "--run", f"1={arm}", "--output", str(out)]) == 0
    rows = json.loads((out/"segment_truth_compare.json").read_text())["rows"]
    assert [r["beta"] for r in rows] == ["0", "1"]
    # β = 0 的分步 − 直接（只用 T > 1）：a 轨迹 (0.1 + 0.2)/2 = 0.15，b 轨迹 (0.1 + 0.1)/2 = 0.1
    s0 = rows[0]["stepwise_minus_direct"]["overall"]
    assert s0["mean"] == pytest.approx(.125) and s0["trajectories"] == 2 and s0["negative"] == 0
    assert s0["se"] == pytest.approx(abs(.15-.1)/math.sqrt(2)/math.sqrt(2))
    assert rows[0]["stepwise_minus_direct"]["by_duration"]["1.0"]["mean"] == 0
    # β = 1：a (−0.05 − 0.05)/2 = −0.05，b (−0.02 − 0.06)/2 = −0.04
    s1 = rows[1]["stepwise_minus_direct"]["overall"]
    assert s1["mean"] == pytest.approx(-.045) and s1["negative"] == 2
    # β − β0：直接 a (−.05 −.05 −.05)/3，b (0 + 0)/2；滚动 a (−.05 −.2 −.3)/3，b (−.12 −.16)/2
    d = rows[1]["minus_beta0"]
    assert d["direct"]["mean"] == pytest.approx((-.05+0)/2) and d["direct"]["negative"] == 1
    assert d["stepwise"]["mean"] == pytest.approx((-.55/3-.14)/2) and d["stepwise"]["negative"] == 2
    text = (out/"SUMMARY.md").read_text(encoding="utf-8")
    assert "预登记 SHA 不同" in text and "| van_der_pol-2000 | 1703 | 1 |" in text


def test_compare_refusals(tmp_path):
    base = write_job(tmp_path/"b0", "0", BASE)
    arm = write_job(tmp_path/"b1", "1", ARM)
    short = write_job(tmp_path/"short", "2", {k: v for k, v in ARM.items() if k != ("b", 4.)})
    tf = write_job(tmp_path/"tf", "0", BASE, condition="matched_transformer")
    other = write_job(tmp_path/"other", "1", ARM, seed=1704)
    for argv in ([f"1={arm}"],                                  # 没有 β = 0
                 [f"0={base}", f"2={arm}"],                     # β 和登记不符
                 [f"0={base}", f"1={arm}", f"1={arm}"],         # 同一 β 两次
                 [f"0={base}", f"2={short}"],                   # 测试窗口不同
                 [f"0={tf}", f"1={arm}"],                       # 不是 po_jepa_full
                 [f"0={base}", f"1={other}"],                   # 别的种子没有 β = 0
                 [f"0={base}", f"1={tmp_path/'missing'}"], [f"x={base}"], [f"{base}"]):
        with pytest.raises(SystemExit):
            compare.main([x for r in argv for x in ("--run", r)]+["--output", str(tmp_path/"o")])

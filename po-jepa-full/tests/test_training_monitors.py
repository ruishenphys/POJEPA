"""MON：训练监测（谱截断间隙、分组梯度、一致性占比曲线）只记录、不改训练；数值和独立写法对上。"""

import copy
import json
import math
import random
from dataclasses import asdict

import numpy as np
import pytest
import torch

from po_jepa.runtime import comparison, monitors, training

from test_be_bounded_expansion import make_be
from test_inv_readout_inverse import config, make_batch
from test_painter import paint


@pytest.fixture
def single_thread():
    """逐位比较时固定单线程：CPU 多线程归约的顺序会变，同一份代码跑两次也不逐位相同（和监测无关）。"""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _painted_case(seed=0):
    model = paint(make_be())
    model.train()
    return model, make_batch([1., 2., 4., 8.], seed=seed), config("dyadic", consistency_warmup_updates=4)


# ---------- 1. 谱截断间隙 ----------


def test_observer_is_transparent_and_restores_the_module(single_thread):
    """包住求谱前后训练一步逐位相同（参数、AdamW 状态、损失、全局随机数）；退出后不留实例属性。"""
    model, batch, loss = _painted_case()
    other = copy.deepcopy(model)
    results = []
    for target, observe in ((model, False), (other, True)):
        optimizer = training.make_optimizer(target)
        torch.manual_seed(5); random.seed(5); np.random.seed(5)
        if observe:
            with monitors.spectral_cutoff_observer(target) as spectra:
                result = training.train_step(target, optimizer, batch, loss_config=loss, completed_steps=6)
            assert spectra and "spectrum_for" not in vars(target.spectrum)
        else:
            result = training.train_step(target, optimizer, batch, loss_config=loss, completed_steps=6)
        results.append((result, optimizer, torch.get_rng_state().clone(), random.getstate(), np.random.get_state()[1].copy()))
    assert results[0][0].loss_values == results[1][0].loss_values
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), other.state_dict().values()))
    torch.testing.assert_close(results[0][1].state_dict(), results[1][1].state_dict(), rtol=0, atol=0)
    assert torch.equal(results[0][2], results[1][2]) and results[0][3] == results[1][3]
    assert np.array_equal(results[0][4], results[1][4])


def test_observer_restores_an_existing_instance_attribute_and_skips_models_without_spectrum():
    model, _, _ = _painted_case()
    marker = model.spectrum.spectrum_for
    object.__setattr__(model.spectrum, "spectrum_for", marker)
    with monitors.spectral_cutoff_observer(model) as spectra:
        assert vars(model.spectrum)["spectrum_for"] is not marker
    assert vars(model.spectrum)["spectrum_for"] is marker and spectra == []
    with monitors.spectral_cutoff_observer(torch.nn.Linear(2, 2)) as none:
        assert none is None
    assert monitors.spectral_cutoff_record(None) is None


def test_recorded_gap_matches_an_independent_full_eigendecomposition():
    """观测到的 λ_K 和 cutoff 与独立的整谱 eigh 相同；每次完整 Phi 记一次。"""
    model, batch, loss = _painted_case()
    optimizer = training.make_optimizer(model)
    with monitors.spectral_cutoff_observer(model) as spectra:
        training.train_step(model, optimizer, batch, loss_config=loss, completed_steps=6)
    k = model.spectrum.config.max_modes
    grid = batch.transfer.source
    # 独立算：起点 raw_z 上的整谱（训练里第一次以 raw_z 求谱的就是这一个）
    spectrum = model.spectrum
    laplacian = spectrum.normalized_laplacian(spectrum.affinity(batch.raw_z, grid)).laplacian
    values = torch.linalg.eigvalsh(laplacian.detach().cpu().double())
    expected_cutoff = (values[:, k]-values[:, k-1]).tolist()
    start = [r for r in spectra if (r[0], r[1]) == (grid.height, grid.width)]
    assert any(r[2] == k and r[3] == pytest.approx(values[:, k-1].tolist(), rel=1e-9, abs=1e-12)
               and r[4] == pytest.approx(expected_cutoff, rel=1e-6, abs=1e-12) for r in start)
    record = monitors.spectral_cutoff_record(spectra)
    row = record[f"{grid.height}x{grid.width}"]
    # 多段切分的重启只在部分样本上求谱，样本数按每次实际的行数加
    assert row["phi_calls"] == len(start) and row["samples"] == sum(len(r[3]) for r in start)
    relative = [c/l for r in start for c, l in zip(r[4], r[3])]
    assert row["min_relative_gap"] == min(relative) and row["min_absolute_gap"] == min(c for r in start for c in r[4])
    target = batch.transfer.target
    assert f"{target.height}x{target.width}" in record


def test_cutoff_record_flags_small_gaps_and_handles_full_rank_and_nonpositive_lambda():
    records = [(4, 4, 8, [.5, .25, 0.], [1e-4, .1, .2]), (4, 4, 8, [1.], [.003]), (2, 2, 4, [.7, .8], None)]
    record = monitors.spectral_cutoff_record(records)
    row = record["4x4"]
    assert row["phi_calls"] == 2 and row["samples"] == 4 and row["nonpositive_lambda_k"] == 1
    assert row["min_relative_gap"] == pytest.approx(2e-4) and row["below_flag"] == 1
    assert row["median_relative_gap"] == pytest.approx(.003) and row["min_absolute_gap"] == 1e-4
    assert record["2x2"] == dict(modes=4, phi_calls=1, samples=2, cutoff=None)
    with pytest.raises(ValueError, match="mode count"):
        monitors.spectral_cutoff_record([(4, 4, 8, [1.], [.1]), (4, 4, 6, [1.], [.1])])


# ---------- 2. 分组梯度 ----------


def _independent_groups(names, gradients, a):
    """独立写法：按组把梯度拼成长向量，直接算范数、余弦、贡献和能量。"""
    def flat(term, keep):
        parts = [(g if g is not None else torch.zeros_like(p)).double().flatten()
                 for n, g, p in zip(names, gradients[term], gradients["_shapes"]) if keep(n)]
        return torch.cat(parts)
    out = {}
    prefixes = dict(dynamics="dynamics.", read_in="p_in.", painter="painter.", readout="p_out.", all="")
    total = None
    for group, prefix in prefixes.items():
        keep = lambda n, prefix=prefix: n.startswith(prefix)
        if not any(keep(n) for n in names):
            continue
        v = {k: flat(k, keep) for k in ("jepa", "time", "space")}
        e = sum(a[k]*v[k] for k in v)
        ee, nj, nt = float(e @ e), float(v["jepa"].norm()), float(v["time"].norm())
        out[group] = dict(norm={k: float(v[k].norm()) for k in v},
                          contribution={k: float((a[k]*v[k]) @ e)/ee if ee > 0 else None for k in v},
                          cos_jt=float(v["jepa"] @ v["time"])/(nj*nt) if nj*nt > 0 else None,
                          energy=ee)
    for group in out:
        out[group]["energy_share"] = out[group]["energy"]/out["all"]["energy"]
    return out


def test_grouped_gradients_match_the_independent_concatenation():
    model, batch, loss = _painted_case()
    norms, names, gradients = training.consistency_gradients(model, batch, loss_config=loss, step=6)
    assert set(monitors.group_of(n) for n in names) == {"dynamics", "read_in", "painter", "readout"}
    a = dict(jepa=1., time=.5*.75, space=.25*.75)
    groups = monitors.gradient_groups(names, gradients, a)
    expected = _independent_groups(names, dict(gradients, _shapes=[p for _, p in model.named_parameters()]), a)
    assert set(groups) == set(expected) == {"dynamics", "read_in", "painter", "readout", "all"}
    for group, row in groups.items():
        for k in ("jepa", "time", "space"):
            assert row["grad_norm"][k] == pytest.approx(expected[group]["norm"][k], rel=1e-9)
            assert row["contribution"][k] == pytest.approx(expected[group]["contribution"][k], rel=1e-7, abs=1e-12)
        if row["contribution"]["jepa"] is None:      # 整组梯度为零（见下面的断言）
            assert expected[group]["energy"] == 0. and row["energy_share"] == 0.
            continue
        assert sum(row["contribution"].values()) == pytest.approx(1., abs=1e-9)
        assert row["cosine"]["jepa_time"] == pytest.approx(expected[group]["cos_jt"], rel=1e-7, abs=1e-12)
        assert row["energy_share"] == pytest.approx(expected[group]["energy_share"], rel=1e-7, abs=1e-15)
        assert row["share"]["time"] == pytest.approx(a["time"]*row["grad_norm"]["time"]/row["grad_norm"]["jepa"])
    assert sum(groups[g]["energy_share"] for g in groups if g != "all") == pytest.approx(1., abs=1e-9)
    # 和 v6 的全参数范数同一个数
    for k in ("jepa", "time", "space"):
        assert groups["all"]["grad_norm"][k] == pytest.approx(norms["grad_"+k], rel=1e-12)


def test_unknown_parameter_has_no_group():
    with pytest.raises(ValueError, match="no monitoring group"):
        monitors.group_of("encoder.weight")


def test_po_record_keeps_the_v6_share_and_adds_groups(monkeypatch, single_thread):
    """PO 类的测量记录：去掉 groups 后和 comparison.consistency_share 完全相同；非测量步 None；其他条件交给原函数。"""
    model, batch, loss = _painted_case()
    record = monitors.consistency_record("po_jepa_full", model, batch, loss, 6, interval=3,
                                         fallback=comparison.consistency_share)
    monkeypatch.setattr(comparison.check, "load_protocol", lambda: dict(monitoring=dict(consistency_interval=3)))
    reference = comparison.consistency_share("po_jepa_full", model, batch, loss, 6)
    # TIERB：另有 share_combined、cosine_time_space 两个只记录的键（comparison.consistency_share 不记）
    assert {k: v for k, v in record.items() if k not in ("groups", "share_combined", "cosine_time_space")} == reference
    assert record["cosine_time_space"] == pytest.approx(record["groups"]["all"]["cosine"]["time_space"], rel=1e-12)
    assert record["warmup_scale"] == 1. and set(record["groups"]) == {"dynamics", "read_in", "painter", "readout", "all"}
    assert monitors.consistency_record("po_jepa_full", model, batch, loss, 7, interval=3, fallback=None) is None
    # 预热中（第 2 步、预热 4 步，w = 0.5）：分组里 all 的加权占比和 v6 的 share 是同一个量
    early = monitors.consistency_record("po_jepa_full", model, batch, loss, 2, interval=1, fallback=None)
    assert early["warmup_scale"] == .5
    for k in ("time", "space"):
        assert early["groups"]["all"]["share"][k] == pytest.approx(early["share"][k], rel=1e-12)
    seen = []
    out = monitors.consistency_record("matched_transformer", model, batch, loss, 6, interval=3,
                                      fallback=lambda *a: seen.append(a[0]) or "fallback")
    assert out == "fallback" and seen == ["matched_transformer"]


# ---------- 3. 曲线和摘要 ----------


def _row(step, share=None, groups=None, cutoff=None, total=2., wt=.2, ws=.1):
    return dict(completed_updates=step, losses=dict(total=total, weighted_time=wt, weighted_space=ws),
                consistency_gradient=None if share is None else dict(warmup_scale=1., share=share, groups=groups or {}),
                spectral_cutoff=cutoff)


def test_curves_sort_numerically_read_too_strong_and_write_the_file(tmp_path):
    (tmp_path/"updates").mkdir()
    group = dict(energy_share=.6, share=dict(time=.1, space=.2), cosine=dict(jepa_time=.1, jepa_space=0., time_space=None),
                 contribution=dict(jepa=.9, time=.05, space=.05))
    rows = [_row(1, dict(time=.9, space=.9)),                     # 预热内，不进中位数
            _row(10000, dict(time=.2, space=.1), dict(painter=group)),
            _row(9999, dict(time=.25, space=.12), dict(painter=group),
                 dict(**{"8x8": dict(modes=16, phi_calls=5, samples=10, min_relative_gap=5e-4, below_flag=2)})),
            _row(20000, dict(time=.3, space=.14), dict(painter=group))]
    for row in rows:
        (tmp_path/"updates"/f"{row['completed_updates']:04d}.json").write_text(json.dumps(row), encoding="utf-8")
    loss = config("dyadic", consistency_warmup_updates=4)
    summary = monitors.monitor_curves(tmp_path, "po_jepa_full", loss, .05, ("time", "space"))
    data = json.loads((tmp_path/monitors.CURVES_FILE).read_text(encoding="utf-8"))
    assert [r["step"] for r in data["loss_share"]] == [1, 9999, 10000, 20000]
    assert data["loss_share"][0] == dict(step=1, time=.1, space=.05)
    consistency = summary["consistency"]
    assert consistency["measurements"] == 3 and consistency["median_share"] == dict(time=.25, space=.12)
    assert consistency["too_strong"] == dict(time=True, space=False)      # .25 > 3×.05；.12 超过 ρ 但不到 3ρ
    assert summary["gradient_groups"]["painter"]["median_energy_share"] == .6
    assert summary["spectral_cutoff"] == dict(steps=1, flag_threshold=monitors.GAP_FLAG, min_relative_gap=5e-4,
        median_step_min_relative_gap=5e-4, steps_below_flag=1, samples_below_flag=2, samples=10)
    assert data["summary"] == summary


def test_loop_writes_monitors_without_changing_training(monkeypatch, tmp_path, single_thread):
    """真实小模型跑 3 步：开监测和不开（把三个监测换成空操作）的参数、AdamW 状态逐位相同；记录和报告都写了。"""
    from test_training import e06_case, e06_config
    from po_jepa.runtime import workflow as w
    c = comparison
    base, batch = e06_case()
    loss = e06_config()
    sequence = [[w.data.WindowQuery(0, index, 1.)] for index in range(3)]
    state = torch.Generator().manual_seed(2703).get_state(); count = c.parameter_counts(base)["total"]
    registration = dict(parameter_match=c.parameter_match(count, count), query_sequence_sha256=c.sequence_sha(sequence),
        consumer_sha256=c.consumer_sources(), comparison_config_sha256=c.data.cache.file_sha(c.ROOT/"configs/train/comparison.yaml"))
    monkeypatch.setattr(c.data, "load_training_batch", lambda *a, **k: batch)
    monkeypatch.setattr(c.data, "write_collections", lambda *a, **k: {})
    def validate(model, features, output, *a):
        output.mkdir()
        expected = [dict(trajectory_id=t, start_tick=s, duration_cycles=d) for t in range(160, 180)
                    for s in (0, 5, 10, 15, 20) for d in (1., 2., 4., 8.)]
        for offset in range(0, 400, 4):
            w.cache._write_json(output/f"{offset:04d}.json", dict(queries=expected[offset:offset+4],
                                values={"future_jepa_distance": [1.]*4}))
        return dict(mean=1., windows=400, metric="future_jepa_distance")
    monkeypatch.setattr(c, "validate_condition", validate)
    monkeypatch.setattr(w.checks, "load_protocol", lambda: {"validation": {"interval_updates": 2}, "loss": asdict(loss),
        "monitoring": {"consistency_interval": 1, "early_check_updates": 10**6, "min_share": .005}, "calibration": {"rho": .05}})

    def run(output):
        model = copy.deepcopy(base); optimizer = c.make_optimizer(model)
        report = c.run_prepared_condition("po_jepa_full", model, optimizer, sequence=sequence, generator_state=state,
            registration=registration, features=tmp_path/"absent", output=output, device=torch.device("cpu"),
            loss_config=loss, validation_interval=2)
        return model, optimizer, report

    model, optimizer, report = run(tmp_path/"on")
    row = json.loads((tmp_path/"on/updates/0002.json").read_text(encoding="utf-8"))
    assert set(row["consistency_gradient"]["groups"]) >= {"dynamics", "read_in", "readout", "all"}
    grid = batch.transfer.source
    assert row["spectral_cutoff"][f"{grid.height}x{grid.width}"]["phi_calls"] >= 1
    assert report["training_monitors"]["curves_file"] == monitors.CURVES_FILE
    assert report["training_monitors"]["consistency"]["measurements"] == 3
    assert (tmp_path/"on"/monitors.CURVES_FILE).exists()

    import contextlib
    monkeypatch.setattr(monitors, "spectral_cutoff_observer", lambda m: contextlib.nullcontext(None))
    monkeypatch.setattr(monitors, "consistency_record", lambda *a, **k: None)
    monkeypatch.setattr(monitors, "monitor_curves", lambda *a, **k: None)
    plain, plain_optimizer, _ = run(tmp_path/"off")
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), plain.state_dict().values()))
    torch.testing.assert_close(optimizer.state_dict(), plain_optimizer.state_dict(), rtol=0, atol=0)


def test_strong_cancellation_keeps_a_nonzero_combined_gradient():
    """Codex MON1 P2：g_J = (1, 2^-27)、g_t = (-1, 0)：e = (0, 2^-27) 非零，Gram 展开会舍成 0。"""
    names = ("dynamics.w",)
    gradients = dict(jepa=(torch.tensor([1., 2.**-27]),), time=(torch.tensor([-1., 0.]),), space=(None,))
    row = monitors.gradient_groups(names, gradients, dict(jepa=1., time=1., space=0.))["dynamics"]
    assert row["combined_norm"] == 2.**-27 and row["energy_share"] == 1.
    assert row["contribution"]["jepa"] == pytest.approx(1.) and row["contribution"]["time"] == 0.
    assert sum(row["contribution"].values()) == pytest.approx(1.)


def test_rollout_supervision_is_not_read_as_time_consistency(tmp_path):
    """Codex MON1 P2：po_jepa_rollout_sup 的 time 是 L_roll，不做 N7 读法；space 照读。"""
    (tmp_path/"updates").mkdir()
    for step in (10, 20, 30):
        (tmp_path/"updates"/f"{step:04d}.json").write_text(json.dumps(_row(step, dict(time=.2, space=.2))), encoding="utf-8")
    loss = config("dyadic", consistency_warmup_updates=4)
    summary = monitors.monitor_curves(tmp_path, "po_jepa_rollout_sup", loss, .05, ("time", "space"))
    assert summary["time_term"] == "rollout_supervision"
    assert summary["consistency"]["too_strong"] == dict(space=True)

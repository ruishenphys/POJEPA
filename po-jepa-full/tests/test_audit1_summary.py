"""AUDIT1（Codex 问题 15）：summarize_v7 的配对和失败行要能报出来，不能在不同窗口集合上悄悄给比较数。"""
from collections import defaultdict
import json
import math
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import summarize_v7 as sv  # noqa: E402


def _job(condition, values):
    """values：{(轨迹, 网格): 未来距离}。"""
    rows = {}
    for (tid, g), v in values.items():
        q = dict(kind="point", trajectory_id=tid, start_tick=0, duration_cycles=2., grid_size=g, stratum="id")
        rows[sv._key(q)] = dict(query=q, values=dict(future_jepa_distance=v, delta_act=0.))
    return dict(folder=condition, job=dict(condition=condition), rows=rows)


def test_paired_same_windows_is_complete_and_unchanged():
    full = _job("po_jepa_full", {(1800, 16): .2, (1801, 16): .4})
    tf = _job("matched_transformer", {(1800, 16): .1, (1801, 16): .1})
    r = sv.paired(full, tf)
    assert r["mean"] == pytest.approx(.2) and r["trajectories"] == 2 and r["full_better"] == 0
    assert r["complete"] and r["only_full"] == 0 and r["only_other"] == 0
    assert sv.pair_checks(full, tf, sv.MAIN_PAIR_PARTS) == []


def test_paired_flags_missing_windows_on_either_side():
    full = _job("po_jepa_full", {(1800, 16): -.1})
    tf = _job("matched_transformer", {(1800, 16): 0., (1801, 16): 0.})
    r = sv.paired(full, tf)
    # 均值只在共同窗口上算（和以前一样），但标出 full 少了一个窗口
    assert r["mean"] == pytest.approx(-.1) and r["trajectories"] == 1
    assert not r["complete"] and r["only_full"] == 0 and r["only_other"] == 1
    assert sv.pair_checks(full, tf, sv.MAIN_PAIR_PARTS) == ["未来误差", "delta_act", "16×16"]
    r2 = sv.paired(tf, full)
    assert not r2["complete"] and r2["only_full"] == 1 and r2["only_other"] == 0


def test_paired_grid_filter_only_checks_that_grid():
    full = _job("po_jepa_full", {(1800, 16): .2, (1800, 12): .3})
    tf = _job("matched_transformer", {(1800, 16): .1})
    assert sv.paired(full, tf, grid=16)["complete"]
    assert sv.paired(full, tf, grid=12) is None          # 没有共同窗口
    assert not sv.paired(full, tf)["complete"]           # 不分网格时 12×12 那个窗口只在 full 里


def test_paired_missing_metric_counts_as_missing_window():
    full = _job("po_jepa_full", {(1800, 16): .2, (1801, 16): .2})
    tf = _job("matched_transformer", {(1800, 16): .1, (1801, 16): .1})
    del tf["rows"][next(k for k in tf["rows"] if k[1] == 1801)]["values"]["future_jepa_distance"]
    r = sv.paired(full, tf)
    assert r["trajectories"] == 1 and not r["complete"] and r["only_full"] == 1


def test_window_check_without_common_windows():
    """Codex AUDIT1-fix1 问题 1：没有共同窗口时 paired() 是 None，完整性要另外核出来。"""
    full = _job("po_jepa_full", {(1800, 16): .2})
    tf = _job("matched_transformer", {(1800, 16): .1})
    roll = "rollout_future_jepa_distance"
    # 两边都没有滚动指标：不适用，算完整
    assert sv.paired(full, tf, roll) is None and sv.window_check(full, tf, roll)["complete"]
    # 只有 full 有滚动 / 只有 full 有 delta_act：不完整
    full["rows"][next(iter(full["rows"]))]["values"][roll] = .3
    assert sv.paired(full, tf, roll) is None and sv.window_check(full, tf, roll) == dict(complete=False, only_full=1, only_other=0)
    del tf["rows"][next(iter(tf["rows"]))]["values"]["delta_act"]
    assert sv.pair_checks(full, tf, sv.MAIN_PAIR_PARTS) == ["delta_act", "16×16 多步滚动"]
    # 两边都有但窗口不相交
    a, b = _job("po_jepa_full", {(1800, 16): .2}), _job("matched_transformer", {(1801, 16): .1})
    assert sv.paired(a, b) is None and sv.window_check(a, b) == dict(complete=False, only_full=1, only_other=1)


def _paired_95ccb7c(full, other, metric="future_jepa_distance", grid=None):
    """95ccb7c 的 paired()（AUDIT1 之前），原样抄来对数值。"""
    per_traj = defaultdict(list)
    for k, r in full["rows"].items():
        if k[0] != "point" or k not in other["rows"] or (grid is not None and k[4] != grid):
            continue
        a, b = r["values"].get(metric), other["rows"][k]["values"].get(metric)
        if a is not None and b is not None:
            per_traj[k[1]].append(a-b)
    diffs = [sum(v)/len(v) for v in per_traj.values()]
    if not diffs:
        return None
    se = statistics.stdev(diffs)/math.sqrt(len(diffs)) if len(diffs) > 1 else None
    return dict(mean=sum(diffs)/len(diffs), se=se, trajectories=len(diffs), full_better=sum(d < 0 for d in diffs))


def test_paired_numbers_bitwise_unchanged():
    """Codex AUDIT1-fix1 问题 2：窗口集合相同时数字和 95ccb7c 逐位相同（Codex 给的 1 ULP 反例：累加顺序敏感）。"""
    diffs = [0.5551115123125783, 5.551115123125783e-17, 5.551115123125783e-33, -0.5551115123125783, 5.551115123125783e-33]
    full, tf = _job("po_jepa_full", {}), _job("matched_transformer", {})
    for tick, d in enumerate(diffs):
        q = dict(kind="point", trajectory_id=1800, start_tick=tick, duration_cycles=2., grid_size=16, stratum="id")
        full["rows"][sv._key(q)] = dict(query=q, values=dict(future_jepa_distance=max(d, 0.)))
        tf["rows"][sv._key(q)] = dict(query=q, values=dict(future_jepa_distance=max(-d, 0.)))
    for grid in (None, 16):
        old, new = _paired_95ccb7c(full, tf, grid=grid), sv.paired(full, tf, grid=grid)
        assert {k: new[k] for k in old} == old and new["complete"]
        assert new["mean"] == old["mean"]


def test_load_job_counts_failed_rows(tmp_path):
    folder = tmp_path/"job"
    rows = folder/"evaluation"/"po_jepa_full"/"rows"; rows.mkdir(parents=True)
    (folder/"job.json").write_text(json.dumps(dict(condition="po_jepa_full")))
    (folder/"report.json").write_text("{}")
    q = dict(kind="point", trajectory_id=1800, start_tick=0, duration_cycles=2., grid_size=16, stratum="id")
    (rows/"a.json").write_text(json.dumps(dict(status="ok", query=q, values=dict(future_jepa_distance=.1))))
    (rows/"b.json").write_text(json.dumps(dict(status="failed", query=dict(q, trajectory_id=1801), values={})))
    job = sv.load_job(folder)
    assert len(job["rows"]) == 1 and job["failed_rows"] == 1


def _write_job(root, condition, seed, values, failed=0, sub="", job_extra=None, report_extra=None):
    folder = root/f"s{seed}"/(sub or condition)
    rows = folder/"evaluation"/condition/"rows"; rows.mkdir(parents=True)
    (folder/"COMPLETE.json").write_text("{}")
    (folder/"job.json").write_text(json.dumps({**dict(condition=condition, dataset="van_der_pol-2000", updates=10000, seed=seed),
                                               **(job_extra or {})}))
    (folder/"report.json").write_text(json.dumps(dict(registration_sha256="r", initial_model_sha256="i", best=dict(step=1000),
                                                      training=dict(completed_updates=1000), **(report_extra or {}))))
    for i, ((tid, g), v) in enumerate(values.items()):
        q = dict(kind="point", trajectory_id=tid, start_tick=0, duration_cycles=2., grid_size=g, stratum="id")
        (rows/f"{i}.json").write_text(json.dumps(dict(status="ok", query=q, values=dict(future_jepa_distance=v, delta_act=0.))))
    for i in range(failed):
        q = dict(kind="point", trajectory_id=1900+i, start_tick=0, duration_cycles=2., grid_size=16, stratum="id")
        (rows/f"f{i}.json").write_text(json.dumps(dict(status="failed", query=q, values={})))


def test_main_reports_incomplete_pairs_and_drops_them_from_seed_means(tmp_path, monkeypatch):
    results = tmp_path/"results"
    both = {(1800, 16): .2, (1801, 16): .2}
    _write_job(results, "po_jepa_full", 1703, both)
    _write_job(results, "matched_transformer", 1703, {(1800, 16): .1, (1801, 16): .1})
    _write_job(results, "po_jepa_full", 1704, {(1800, 16): .2}, failed=1)        # 第二个种子 full 少一个窗口
    _write_job(results, "matched_transformer", 1704, {(1800, 16): .1, (1801, 16): .1})
    monkeypatch.setattr(sys, "argv", ["summarize_v7.py", "--results", str(results), "--output", str(tmp_path/"out")])
    sv.main()
    s = json.loads((tmp_path/"out"/"summary.json").read_text())
    text = [p["problem"] for p in s["problems"]]
    assert any("评测窗口不一致" in t for t in text) and any("1 行评测没成功" in t for t in text)
    flags = {c["seed"]: c["complete"] for c in s["comparisons"] if c["reference"] == "matched_transformer"}
    assert flags == {1703: True, 1704: False}
    row = next(r for r in s["across_seeds"] if r.get("comparison") == "po_jepa_full − matched_transformer")
    assert row["seeds"] == 1 and row["mean"] == pytest.approx(.1)
    assert "评测窗口不一致" in (tmp_path/"out"/"SUMMARY.md").read_text(encoding="utf-8")


def test_main_equal_step_and_transfer_report_incomplete_windows(tmp_path, monkeypatch):
    """Codex AUDIT1-fix1 问题 3：同步数对照和分布外评测也要报失败行和窗口不一致。"""
    results = tmp_path/"results"
    both = {(1800, 16): .2, (1801, 16): .2}
    _write_job(results, "po_jepa_full", 1703, both)
    _write_job(results, "matched_transformer", 1703, {(1800, 16): .1, (1801, 16): .1})
    _write_job(results, "matched_transformer", 1703, {(1800, 16): .1}, failed=1, sub="equal",
               job_extra=dict(kind="equal_step"), report_extra=dict(equal_step=dict(limit_updates=1000, selected_step=1000, own_best_step=1500)))
    _write_job(results, "po_jepa_full", 1703, {(1800, 16): .3}, sub="transfer",
               job_extra=dict(kind="transfer", dataset="van_der_pol-2000-mu2", train_dataset="van_der_pol-2000"))
    monkeypatch.setattr(sys, "argv", ["summarize_v7.py", "--results", str(results), "--output", str(tmp_path/"out")])
    sv.main()
    s = json.loads((tmp_path/"out"/"summary.json").read_text())
    text = [p["problem"] for p in s["problems"]]
    assert any("同步数对照 matched_transformer 有 1 行评测没成功" in t for t in text)
    assert any(t.startswith("同步数对照 matched_transformer 和 po_jepa_full 的评测窗口不一致（16×16") for t in text)
    assert any(t.startswith("分布外评测 po_jepa_full 和基础测试集的窗口不一致") for t in text)
    (eq,) = s["equal_step"]
    assert not eq["complete"] and eq["incomplete"] == ["16×16"] and eq["equal_step"]["16"]["only_full"] == 1
    (tr,) = s["transfer"]
    assert not tr["complete"] and tr["only_other"] == 1 and tr["trajectories"] == 1 and tr["change"] == pytest.approx(.1)
    md = (tmp_path/"out"/"SUMMARY.md").read_text(encoding="utf-8")
    assert md.count("⚠窗口不一致") == 2
    # 主比较本身完整
    assert all(c["complete"] for c in s["comparisons"])

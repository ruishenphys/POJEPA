"""AUDIT1（Codex 问题 15）：summarize_v7 的配对和失败行要能报出来，不能在不同窗口集合上悄悄给比较数。"""
import json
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
    assert not sv._incomplete(r) and not sv._incomplete(None)


def test_paired_flags_missing_windows_on_either_side():
    full = _job("po_jepa_full", {(1800, 16): -.1})
    tf = _job("matched_transformer", {(1800, 16): 0., (1801, 16): 0.})
    r = sv.paired(full, tf)
    # 均值只在共同窗口上算（和以前一样），但标出 full 少了一个窗口
    assert r["mean"] == pytest.approx(-.1) and r["trajectories"] == 1
    assert not r["complete"] and r["only_full"] == 0 and r["only_other"] == 1 and sv._incomplete(r)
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


def _write_job(root, condition, seed, values, failed=0):
    folder = root/f"s{seed}"/condition
    rows = folder/"evaluation"/condition/"rows"; rows.mkdir(parents=True)
    (folder/"COMPLETE.json").write_text("{}")
    (folder/"job.json").write_text(json.dumps(dict(condition=condition, dataset="van_der_pol-2000", updates=10000, seed=seed)))
    (folder/"report.json").write_text(json.dumps(dict(registration_sha256="r", initial_model_sha256="i", best=dict(step=1000),
                                                      training=dict(completed_updates=1000))))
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

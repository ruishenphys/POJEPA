"""tools/run_status.py：训练进度小表（只读结果目录，不导入 po_jepa）。"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import run_status  # noqa: E402


def _training(folder, steps, validations, *, complete=False, failed=None, stopped_early=False, grad=lambda s: 0.1):
    (folder/"updates").mkdir(parents=True)
    (folder/"validations").mkdir()
    for step in steps:
        (folder/"updates"/f"{step:04d}.json").write_text(json.dumps(dict(
            completed_updates=step, grad_norm_before_clip=grad(step), update_and_observer_seconds=0.5,
            losses=dict(total=1.0+step, jepa=0.25, time=0.5, space=0.125), learning_rate=1e-3,
            gpu_memory=dict(peak_allocated=2*10**9 + step))))
    for step, mean in validations:
        (folder/"validations"/f"selection-{step:04d}.json").write_text(json.dumps(dict(step=step, mean=mean, seconds=1.0)))
    (folder/"validations"/"0000.json").write_text("{}")             # 验证的逐窗口记录，不是 selection-*，不该被读成验证点
    if complete:
        (folder/"report.json").write_text(json.dumps(dict(early_stopping=dict(stopped_early=stopped_early))))
        (folder/"COMPLETE.json").write_text("{}")
    if failed is not None:
        (folder/"FAILED.json").write_text(json.dumps(failed))
    return folder


@pytest.fixture
def tree(tmp_path):
    base = tmp_path/"results"
    _training(base/"a/seed1/po_jepa_full/run/job/training/po_jepa_full", range(1, 31), [(0, 0.5), (10, 0.25), (20, 0.25), (30, 0.3)],
              complete=True)
    _training(base/"b/seed1/po_jepa_full/run/job/training/po_jepa_full", range(1, 1235), [(0, 0.5), (500, 0.4), (1000, 0.45)],
              failed=dict(completed_updates=1234, error_type="RuntimeError",
                          error="The total norm of order 2.0 for gradients from `parameters` is non-finite, so it cannot be clipped.\nmore"),
              grad=lambda s: 0.1 if s < 1200 else 10.0**(s-1200))
    _training(base/"c/seed1/po_jepa_full/run/job/training/po_jepa_full", range(1, 401), [(0, 0.5)],
              failed=dict(completed_updates=400, error_type="ConsistencyTooWeak", error="一致性太弱：第 400 步"))
    _training(base/"d/seed1/matched_transformer/run/job/training/matched_transformer", range(1, 8), [(0, 0.5)])
    _training(base/"e/seed1/po_jepa_full/run/job/training/po_jepa_full", range(1, 61), [(0, 0.5), (50, 0.4)], complete=True,
              stopped_early=True)
    _training(base/"f/seed1/po_jepa_full/run/job/training/po_jepa_full", range(1, 4), [(0, 0.5)],
              failed=dict(completed_updates=3, error_type="RuntimeError", error="CUDA out of memory"))
    (base/"notes").mkdir()
    return base


def test_finds_trainings_and_classifies_them(tree):
    found = run_status.find_trainings([tree])
    assert [p.relative_to(tree).parts[0] for p in found] == list("abcdef")
    runs = {Path(r["path"]).relative_to(tree).parts[0]: r for r in (run_status.describe(p) for p in found)}
    assert [runs[k]["state"] for k in "abcdef"] == ["完成", "发散", "一致性太弱", "未结束", "早停", "失败"]
    assert runs["a"]["completed_updates"] == 30 and runs["b"]["completed_updates"] == 1234 and runs["d"]["completed_updates"] == 7
    assert runs["a"]["best"] == dict(step=10, mean=0.25)            # 严格更小才换：第 20 步的 0.25 不换
    assert runs["a"]["validations"] == 4 and runs["b"]["best"] == dict(step=500, mean=0.4)
    assert runs["b"]["last"]["step"] == 1234 and runs["b"]["last"]["grad_norm"] == pytest.approx(1e34)
    assert runs["b"]["last"]["total"] == 1235.0 and runs["b"]["last"]["time"] == 0.5
    assert runs["a"]["seconds_per_update"] == pytest.approx(0.5) and runs["a"]["peak_gb"] == pytest.approx(2.00000003)
    assert runs["b"]["note"].startswith("The total norm") and "\n" not in runs["b"]["note"] and len(runs["b"]["note"]) <= run_status.NOTE_CHARS
    assert "trace" not in runs["b"]


def test_trace_only_for_unfinished_runs(tree):
    runs = {Path(p).relative_to(tree).parts[0]: run_status.describe(p, trace=True) for p in run_status.find_trainings([tree])}
    assert "trace" not in runs["a"] and "trace" not in runs["e"]
    steps = [t["step"] for t in runs["b"]["trace"]]
    assert steps == [300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1230, 1231, 1232, 1233, 1234]
    assert runs["b"]["trace"][-1]["grad_norm"] == pytest.approx(1e34) and runs["b"]["trace"][0]["grad_norm"] == 0.1
    assert [t["step"] for t in runs["d"]["trace"]] == [3, 4, 5, 6, 7]


def test_half_written_files_are_skipped(tree):
    folder = tree/"d/seed1/matched_transformer/run/job/training/matched_transformer"
    (folder/"updates/0008.json").write_text('{"completed_updates": 8, "losses": {"tot')     # 正在写的最后一步
    (folder/"validations/selection-0005.json").write_text("")
    (folder/"updates/notes.json").write_text("{}")
    run = run_status.describe(folder, trace=True)
    assert run["completed_updates"] == 7 and run["last"]["step"] == 7 and run["validations"] == 1     # 半个文件不算完成的一步
    assert [t["step"] for t in run["trace"]] == [3, 4, 5, 6, 7]
    (folder/"FAILED.json").write_text("{")                           # 读不出来的 FAILED.json 仍算失败
    assert run_status.describe(folder)["state"] == "失败"


def test_divergence_marks_match_the_runner(tmp_path):
    import run_jobs
    assert run_status.DIVERGED_MARKS == run_jobs.DIVERGED_MARKS
    for name, error, state in (("a", "all six training losses must be finite before backward", "发散"),
                               ("b", "updated parameter is nonfinite; stop without rollback", "发散"),
                               ("c", "partition reduction must remain finite float64", "发散"),
                               ("d", "raw must be finite model-device float32 [B,N,encoder_dim]", "失败"),
                               ("e", "resume preregistration differs from current source/config/query sequence", "失败")):
        folder = _training(tmp_path/name, range(1, 3), [(0, 0.5)], failed=dict(completed_updates=2, error_type="ValueError", error=error))
        assert run_status.classify(folder)[0] == state, error


def test_command_line_writes_the_table(tree, tmp_path):
    out, js = tmp_path/"status.md", tmp_path/"status.json"
    r = subprocess.run([sys.executable, str(ROOT/"tools/run_status.py"), str(tree), "--trace", "--output", str(out), "--json", str(js)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == "", r.stderr
    text = out.read_text(encoding="utf-8")
    assert "共 6 条训练：一致性太弱 1，发散 1，失败 1，完成 1，早停 1，未结束 1" in text
    assert "| `b/seed1/po_jepa_full` | 发散 | 1234 | 500 / 0.4 | 1e+34 | 1.24e+03 / 0.25 / 0.5 | 0.5 | 2 |" in text
    assert "| `d/seed1/matched_transformer` | 未结束 | 7 |" in text
    assert "## `b/seed1/po_jepa_full`（发散，到第 1234 步）" in text and "| 1234 | 1e+34 | 0.25 | 0.5 | 0.125 | 1.24e+03 |" in text
    data = json.loads(js.read_text(encoding="utf-8"))
    assert len(data["runs"]) == 6 and data["runs"][1]["state"] == "发散"
    r = subprocess.run([sys.executable, str(ROOT/"tools/run_status.py"), str(tree)], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0 and "共 6 条训练" in r.stdout and "## `" not in r.stdout
    assert subprocess.run([sys.executable, str(ROOT/"tools/run_status.py"), str(tree/"missing")], capture_output=True).returncode != 0


def test_reads_nothing_but_the_results_tree(tree):
    before = {p: p.stat().st_mtime_ns for p in tree.rglob("*")}
    run_status.main([str(tree), "--trace", "--output", str(tree.parent/"s.md")])
    assert {p: p.stat().st_mtime_ns for p in tree.rglob("*")} == before
    source = (ROOT/"tools/run_status.py").read_text(encoding="utf-8")
    assert "po_jepa" not in source.split('"""', 2)[2] and "import torch" not in source

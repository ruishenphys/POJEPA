"""tools/parallel_test_report.py：并行测速报告（G17 第 0 步）。只读文件，判定规则是“逐位相同 + 每步耗时不超过上限”。"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("parallel_test_report", ROOT/"tools/parallel_test_report.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def write_run(root, *, seconds=0.9, scale=1.0, last=520, nested=("run", "job", "training", "po_jepa_full")):
    directory = Path(root).joinpath(*nested, "updates")
    directory.mkdir(parents=True)
    for step in range(1, last+1):
        value = (0.1+step*1e-3)*scale
        record = dict(completed_updates=step, losses=dict(jepa=value, time=value/3, total=value*1.5),
                      grad_norm_before_clip=value*7, grad_max_abs=value/11, update_and_observer_seconds=seconds+(step % 7)*1e-3,
                      gpu_memory=dict(peak=2.3e9+step))
        (directory/f"{step:04d}.json").write_text(json.dumps(record), encoding="utf-8")
    return Path(root)


def test_identical_copies_within_the_limit_pass(tmp_path, capsys):
    ref = write_run(tmp_path/"ref")
    copies = [write_run(tmp_path/f"copy{i}", seconds=1.7, nested=("jobs",)) for i in (1, 2, 3)]
    lines, ok = tool.report(ref, copies)
    assert ok and len(lines) == 4 and lines[-1] == "RESULT: PARALLEL OK (3 jobs per card)"
    assert all("step 200 IDENTICAL, step 500 IDENTICAL" in l and "1.89 x the original (0.90 s/update)" in l for l in lines[:3])
    assert lines[0].startswith("copy1: ")
    assert tool.main([str(ref), *map(str, copies)]) == 0
    assert capsys.readouterr().out.splitlines() == lines


def test_slow_or_different_copies_fail(tmp_path):
    ref = write_run(tmp_path/"ref")
    slow = write_run(tmp_path/"slow", seconds=1.9)
    lines, ok = tool.report(ref, [slow])
    assert not ok and lines[-1] == "RESULT: ONE JOB PER CARD" and "IDENTICAL, step 500 IDENTICAL" in lines[0]
    assert tool.report(ref, [slow], max_slowdown=2.2)[1]                      # 上限放宽后同一份数据通过
    assert tool.main([str(ref), str(slow)]) == 1
    different = write_run(tmp_path/"different", scale=1.0+1e-15)               # 差一个 ulp 量级也算不同
    lines, ok = tool.report(ref, [different])
    assert not ok and "step 200 DIFFERENT, step 500 DIFFERENT" in lines[0]
    # 只有第 500 步不同
    late = write_run(tmp_path/"late")
    path = next(late.glob("**/updates/0500.json"))
    record = json.loads(path.read_text())
    record["grad_norm_before_clip"] += 1e-12
    path.write_text(json.dumps(record))
    lines, ok = tool.report(ref, [late])
    assert not ok and "step 200 IDENTICAL, step 500 DIFFERENT" in lines[0]
    # 一份好、一份坏：整体不过
    good = write_run(tmp_path/"good")
    assert not tool.report(ref, [good, late])[1] and tool.report(ref, [good])[1]


def test_timing_and_memory_fields_do_not_count_as_differences(tmp_path):
    ref = write_run(tmp_path/"ref")
    copy = write_run(tmp_path/"copy", seconds=1.2)
    for path in copy.glob("**/updates/0[25]00.json"):
        record = json.loads(path.read_text())
        record["gpu_memory"] = dict(peak=1)
        path.write_text(json.dumps(record))
    assert tool.report(ref, [copy])[1]


def test_missing_files_are_reported(tmp_path, capsys):
    ref = write_run(tmp_path/"ref")
    short = write_run(tmp_path/"short", last=480)                            # 没跑到第 500 步
    assert tool.main([str(ref), str(short)]) == 2 and "0500.json" in capsys.readouterr().err
    (tmp_path/"empty").mkdir()
    assert tool.main([str(ref), str(tmp_path/"empty")]) == 2 and "updates" in capsys.readouterr().err
    two = write_run(tmp_path/"two")
    write_run(two, nested=("other",))                                         # 两个 updates 目录：不猜
    assert tool.main([str(ref), str(two)]) == 2
    capsys.readouterr()


def test_the_tool_only_reads(tmp_path):
    ref = write_run(tmp_path/"ref")
    copy = write_run(tmp_path/"copy")
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    tool.report(ref, [copy])
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before
    source = (ROOT/"tools/parallel_test_report.py").read_text(encoding="utf-8")
    assert "po_jepa" not in source.split('"""')[2] and "import torch" not in source

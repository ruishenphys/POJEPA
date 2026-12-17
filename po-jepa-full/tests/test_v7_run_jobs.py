"""tools/run_jobs.py：分段、跳过已完成、中断后续训改写、失败停段。"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import run_jobs  # noqa: E402


def _job(path, done):
    path.mkdir(parents=True)
    (path/"job.json").write_text("{}")
    if done:
        (path/"COMPLETE.json").write_text("{}")


def test_parse_sections(tmp_path):
    f = tmp_path/"jobs.txt"
    f.write_text("# 前提\n# ===== A 编码（GPU）=====\npython a1\npython a2\n# ===== B 汇总 =====\npython b\n")
    s = run_jobs.parse_sections(f)
    assert [x["name"] for x in s] == ["A", "B"] and s[0]["commands"] == ["python a1", "python a2"]


def test_prepare_resume_and_substitute(tmp_path):
    cmd = "python run.py run --condition po_jepa_full --device cuda:0 --output r/x"
    assert run_jobs.prepare(cmd, tmp_path) == (cmd, "")            # 没跑过：原样
    _job(tmp_path/"r/x/run/job", done=False)                       # 中断：改成 resume
    new, note = run_jobs.prepare(cmd, tmp_path)
    assert "run.py resume" in new and "--resume-from r/x" in new and "--output r/x-resume1" in new
    _job(tmp_path/"r/x-resume1/run/job", done=True)                # 续训完成：跳过
    assert run_jobs.prepare(cmd, tmp_path)[0] is None
    later = "python tools/plan_v7.py --job r/x --output p.json"   # 后面段自动改指向
    assert "--job r/x-resume1" in run_jobs.prepare(later, tmp_path)[0]


def test_prepare_broken_before_job(tmp_path):
    (tmp_path/"r/c").mkdir(parents=True)
    cmd = "python run.py calibrate --output r/c"
    assert run_jobs.prepare(cmd, tmp_path)[0] == cmd and (tmp_path/"r/c.broken1").exists()
    (tmp_path/"r/y").mkdir(parents=True)
    run_cmd = "python run.py run --output r/y"
    assert run_jobs.prepare(run_cmd, tmp_path)[0] == run_cmd and (tmp_path/"r/y.broken1").exists()


def test_runner_skips_done_and_stops_on_failure(tmp_path):
    (tmp_path/"run.py").write_text("")
    jobs = tmp_path/"jobs.txt"
    jobs.write_text("# ===== A x =====\n"
                    f"{sys.executable} -c \"open('a1','a').write('1')\"\n"
                    f"{sys.executable} -c \"open('a2','a').write('1')\"\n"
                    "# ===== B y =====\n"
                    f"{sys.executable} -c \"import sys; sys.exit(3)\"\n"
                    "# ===== C z =====\n"
                    f"{sys.executable} -c \"open('c','a').write('1')\"\n")
    run = lambda: subprocess.run([sys.executable, str(ROOT/"tools/run_jobs.py"), str(jobs), "--gpus", "0,1",
                                  "--logs", str(tmp_path/"logs")], cwd=tmp_path, capture_output=True, text=True)
    r = run()
    assert r.returncode == 1 and not (tmp_path/"c").exists()
    r = run()                                                      # 再跑：A 段跳过，B 仍失败
    assert r.returncode == 1 and (tmp_path/"a1").read_text() == "1" and (tmp_path/"a2").read_text() == "1"
    assert not (tmp_path/"logs/RUNNING.pid").exists()


FAKE_RUN = """import json, sys
from pathlib import Path
argv = sys.argv[1:]
out = Path(argv[argv.index('--output')+1])
with open('calls.txt', 'a') as f:
    f.write(' '.join(argv)+chr(10))
job = out/'run/job'
(job/'training/c').mkdir(parents=True)
(job/'job.json').write_text('{}')
if 'flaky' in out.name and argv[0] == 'resume':
    pass
elif 'bad' in out.name or 'flaky' in out.name:
    error = 'CUDA out of memory' if 'oom' in out.name else 'The total norm of order 2.0 for gradients is non-finite, so it cannot be clipped'
    (job/'training/c/FAILED.json').write_text(json.dumps(dict(completed_updates=7, error_type='RuntimeError', error=error)))
    sys.exit(1)
(job/'COMPLETE.json').write_text('{}')
"""
FAKE_DEP = """import sys
from pathlib import Path
argv = sys.argv[1:]
Path(argv[argv.index('--mark')+1]).write_text(argv[argv.index('--job')+1])
"""


def _failed(path, **record):
    folder = path/"run/job/training/c"
    folder.mkdir(parents=True)
    (path/"run/job/job.json").write_text("{}")
    (folder/"FAILED.json").write_text(json.dumps(record))


def test_training_failure_reads_the_record_and_tells_deterministic_ones(tmp_path):
    assert run_jobs.training_failure(tmp_path/"missing") is None
    _job(tmp_path/"ok/run/job", done=True)
    assert run_jobs.training_failure(tmp_path/"ok") is None
    _failed(tmp_path/"div", completed_updates=2358, error_type="RuntimeError",
            error="The total norm of order 2.0 for gradients from `parameters` is non-finite, so it cannot be clipped.")
    f = run_jobs.training_failure(tmp_path/"div")
    assert f["step"] == 2358 and f["deterministic"] and "第 2358 步" in run_jobs.describe_failure(f)
    _failed(tmp_path/"nan", completed_updates=3, error_type="ValueError", error="updated parameter is nonfinite; stop without rollback")
    assert run_jobs.training_failure(tmp_path/"nan")["deterministic"]
    _failed(tmp_path/"weak", completed_updates=400, error_type="ConsistencyTooWeak", error="x")
    assert run_jobs.training_failure(tmp_path/"weak")["deterministic"]
    _failed(tmp_path/"oom", completed_updates=5, error_type="RuntimeError", error="CUDA out of memory")
    assert not run_jobs.training_failure(tmp_path/"oom")["deterministic"]
    for place in ("run", "run/job"):                              # 任务入口、评测阶段写在外层的 FAILED.json 不算训练失败
        (tmp_path/"entry"/place).mkdir(parents=True, exist_ok=True)
        (tmp_path/"entry"/place/"FAILED.json").write_text(json.dumps(dict(stage="evaluation", error_type="RuntimeError", message="boom")))
    assert run_jobs.training_failure(tmp_path/"entry") is None
    _failed(tmp_path/"stale", completed_updates=5, error="gradients non-finite")     # 条件目录已有完成标记：不算失败
    (tmp_path/"stale/run/job/training/c/COMPLETE.json").write_text("{}")
    assert run_jobs.training_failure(tmp_path/"stale") is None


@pytest.mark.parametrize("error,deterministic", [
    ("all six training losses must be finite before backward", True),          # training.py、addon/conditions.py
    ("required predictor gradient nonfinite: p", True), ("required predictor gradient missing: p", True),
    ("required Transformer gradient missing", True), ("AC gradient missing", True),
    ("nonfinite validation future distance", True), ("negative validation future distance", True),
    ("nonfinite JEPA loss", True), ("nonfinite AC loss", True), ("updated AC parameter nonfinite", True),
    ("partition raw float32 difference must remain finite", True),             # losses.py：算出的量
    ("JEPA LayerNorm must produce finite values", True),
    ("raw must be finite model-device float32 [B,N,encoder_dim]", False),      # 输入校验：不算
    ("metadata must contain only finite native values and ordinary containers", False),
    ("resume preregistration differs from current source/config/query sequence", False),
    ("CUDA error: out of memory", False)])
def test_deterministic_marks_follow_the_messages_in_the_sources(tmp_path, error, deterministic):
    _failed(tmp_path/"x", completed_updates=3, error_type="ValueError", error=error)
    assert run_jobs.training_failure(tmp_path/"x")["deterministic"] is deterministic


def test_the_marked_messages_still_exist_in_the_training_sources():
    text = "".join((ROOT/"src/po_jepa"/name).read_text(encoding="utf-8") for name in (
        "runtime/training.py", "runtime/comparison.py", "runtime/ac_training.py", "runtime/addon/conditions.py", "losses.py"))
    for message in ("all six training losses must be finite before backward", "gradient missing", "gradient nonfinite",
                    "negative validation future distance", "nonfinite validation future distance",
                    "updated parameter is nonfinite", "nonfinite JEPA loss", "nonfinite AC loss",
                    "must remain finite", "must produce finite", "error_if_nonfinite=True"):
        assert message in text, message


def test_a_finished_training_whose_evaluation_failed_is_not_blocked(tmp_path):
    job = tmp_path/"x/run/job"                                     # Codex RUN1 第 1 条：训练完成、训练后的评测失败
    (job/"training/po_jepa_full").mkdir(parents=True)
    (job/"job.json").write_text("{}")
    (job/"training/po_jepa_full/COMPLETE.json").write_text("{}")
    (job/"training/po_jepa_full/report.json").write_text("{}")
    (tmp_path/"x/run/FAILED.json").write_text(json.dumps(dict(stage="evaluation", error_type="RuntimeError",
                                                              message="evaluation failed: CUDA out of memory")))
    for reader in ("python run.py evaluate --training-run x --condition po_jepa_full --output eval",
                   "python tools/state_readout.py rollout --job x --output o", "python run.py equal-step --limit-run x --output q"):
        assert run_jobs.blocked(reader, tmp_path) is None
    train = "python run.py run --condition po_jepa_full --output x"
    assert run_jobs.blocked(train, tmp_path) is None and not run_jobs.training_failed(train, tmp_path)
    (tmp_path/"junk/run/job/training/c").mkdir(parents=True)       # 读不出来的 FAILED.json 也算失败，但不算确定性
    (tmp_path/"junk/run/job/training/c/FAILED.json").write_text("{")
    assert run_jobs.training_failure(tmp_path/"junk")["deterministic"] is False


def test_blocked_only_on_recorded_failures(tmp_path):
    train = "python run.py run --condition po_jepa_full --output r/x"
    reader = "python tools/state_readout.py rollout --job r/x --output o"
    assert run_jobs.blocked(train, tmp_path) is None and run_jobs.blocked(reader, tmp_path) is None   # 没跑过
    _job(tmp_path/"r/x/run/job", done=False)                       # 中断、没有 FAILED.json：照旧续训，读它的命令照旧自己跑
    assert run_jobs.blocked(train, tmp_path) is None and run_jobs.blocked(reader, tmp_path) is None
    (tmp_path/"r/x/run/job/training/c").mkdir(parents=True)
    (tmp_path/"r/x/run/job/training/c/FAILED.json").write_text(json.dumps(dict(completed_updates=9, error="CUDA out of memory")))
    assert run_jobs.blocked(train, tmp_path) is None               # 非确定性失败：训练可以重试
    assert "--job 指向的训练没有完成" in run_jobs.blocked(reader, tmp_path)
    (tmp_path/"r/x/run/job/training/c/FAILED.json").write_text(json.dumps(dict(completed_updates=9, error="gradients non-finite")))
    assert "确定性失败" in run_jobs.blocked(train, tmp_path) and run_jobs.blocked(train, tmp_path, retry_failed=True) is None
    assert run_jobs.blocked("python run.py calibrate --output r/x", tmp_path) is None     # 只管训练
    _job(tmp_path/"r/x-resume1/run/job", done=True)                # 续训完成：都放行
    assert run_jobs.blocked(train, tmp_path) is None and run_jobs.blocked(reader, tmp_path) is None
    for name in ("--training-run", "--limit-run"):
        _failed(tmp_path/("t"+name), completed_updates=1, error="x")
        assert name in run_jobs.blocked(f"python run.py d4 {name} t{name} --output q", tmp_path)



def test_every_repeated_training_run_is_checked_and_substituted(tmp_path):
    """encode_v7.py reuse names several --training-run (DATA8K1-fix2, Codex DATA8K1-fix1 #3): each one is blocked on a recorded
    failure and replaced by its finished resume, not only the first."""
    cmd = "python tools/encode_v7.py reuse --from f --output o --training-run r/full --training-run r/tf"
    _job(tmp_path/"r/full/run/job", done=True)
    _job(tmp_path/"r/tf/run/job", done=False)
    _job(tmp_path/"r/tf-resume1/run/job", done=True)
    new, note = run_jobs.prepare(cmd, tmp_path)
    assert new.endswith("--training-run r/full --training-run r/tf-resume1") and "r/tf-resume1" in note
    assert run_jobs.blocked(cmd, tmp_path) is None
    _failed(tmp_path/"r/tf2", completed_updates=1, error="x")
    cmd2 = "python tools/encode_v7.py reuse --from f --output o --training-run r/full --training-run r/tf2"
    assert "--training-run 指向的训练没有完成" in run_jobs.blocked(cmd2, tmp_path)

def _runner(tmp_path, jobs, *extra):
    return subprocess.run([sys.executable, str(ROOT/"tools/run_jobs.py"), str(jobs), "--gpus", "0,1",
                           "--logs", str(tmp_path/"logs"), *extra], cwd=tmp_path, capture_output=True, text=True)


def _training_jobs(tmp_path, bad="bad"):
    (tmp_path/"run.py").write_text(FAKE_RUN)
    (tmp_path/"dep.py").write_text(FAKE_DEP)
    py = sys.executable
    jobs = tmp_path/"jobs.txt"
    jobs.write_text("# ===== D 训练 =====\n"
                    f"{py} run.py run --output r/{bad}\n"
                    f"{py} run.py run --output r/good\n"
                    "# ===== R 读训练 =====\n"
                    f"{py} dep.py --job r/{bad} --mark m-bad\n"
                    f"{py} dep.py --job r/good --mark m-good\n"
                    "# ===== E 汇总 =====\n"
                    f"{py} -c \"open('e','a').write('1')\"\n")
    return jobs


def test_runner_goes_on_after_a_failed_training_and_skips_its_readers(tmp_path):
    jobs = _training_jobs(tmp_path)
    r = _runner(tmp_path, jobs)
    assert r.returncode == 1, r.stdout+r.stderr
    assert (tmp_path/"m-good").read_text() == "r/good" and not (tmp_path/"m-bad").exists() and (tmp_path/"e").read_text() == "1"
    assert "第 7 步失败" in r.stdout and "失败 1，跳过 1" in r.stdout
    summary = json.loads((tmp_path/"logs/summary.json").read_text(encoding="utf-8"))
    status = {c["key"]: (c["status"], c["training_failure"]) for c in summary["commands"]}
    assert status == {"D-000": ("failed", True), "D-001": ("done", False), "R-000": ("blocked", False),
                      "R-001": ("done", False), "E-000": ("done", False)}
    calls = (tmp_path/"calls.txt").read_text().splitlines()
    r = _runner(tmp_path, jobs)                                    # 再跑：发散的训练不重试、不续训，其余都已完成
    assert r.returncode == 1 and "不重试" in r.stdout and "确定性失败" in r.stdout
    assert (tmp_path/"calls.txt").read_text().splitlines() == calls and (tmp_path/"e").read_text() == "1"
    assert not (tmp_path/"r/bad-resume1").exists() and not (tmp_path/"m-bad").exists()
    r = _runner(tmp_path, jobs, "--retry-failed")                  # 要求重试：按原来的规则改成续训
    assert r.returncode == 1 and (tmp_path/"r/bad-resume1").exists()
    assert (tmp_path/"calls.txt").read_text().splitlines()[-1].startswith("resume ")
    assert not (tmp_path/"logs/RUNNING.pid").exists()



def test_stop_if_blocked_stops_after_a_section_with_skipped_readers(tmp_path):
    """DATA8K1-fix4 (Codex DATA8K1-fix3 #1): with --stop-if-blocked a section whose readers were skipped stops the file; without
    it the later sections run as before."""
    jobs = _training_jobs(tmp_path)
    r = _runner(tmp_path, jobs, "--stop-if-blocked")
    assert r.returncode == 1 and "--stop-if-blocked" in r.stdout
    assert (tmp_path/"m-good").exists() and not (tmp_path/"m-bad").exists() and not (tmp_path/"e").exists()
    r = _runner(tmp_path, jobs)
    assert r.returncode == 1 and (tmp_path/"e").exists()

def test_runner_retries_a_training_that_failed_for_another_reason(tmp_path):
    jobs = _training_jobs(tmp_path, bad="bad-oom")
    assert _runner(tmp_path, jobs).returncode == 1 and (tmp_path/"e").exists() and not (tmp_path/"m-bad").exists()
    r = _runner(tmp_path, jobs)                                    # 显存不够这类失败：重跑时照旧自动续训
    assert r.returncode == 1 and (tmp_path/"r/bad-oom-resume1").exists()
    assert "resume" in (tmp_path/"calls.txt").read_text().splitlines()[-1]


def test_summaries_are_rewritten_until_everything_else_is_done(tmp_path):
    (tmp_path/"run.py").write_text(FAKE_RUN)                       # Codex RUN1 第 2 条：补跑成功后汇总要包含新结果
    (tmp_path/"dep.py").write_text(FAKE_DEP)
    (tmp_path/"summarize_fake.py").write_text(
        "from pathlib import Path\n"
        "done = sorted(p.parts[1] for p in Path('r').glob('*/run/job/COMPLETE.json'))\n"
        "Path('summary.txt').write_text(','.join(done) or 'none')\n"
        "open('summary-runs.txt', 'a').write('x')\n")
    py = sys.executable
    jobs = tmp_path/"jobs.txt"
    jobs.write_text("# ===== D 训练 =====\n"
                    f"{py} run.py run --output r/flaky-oom\n"
                    "# ===== R 读训练 =====\n"
                    f"{py} dep.py --job r/flaky-oom --mark m\n"
                    "# ===== E 汇总 =====\n"
                    f"{py} summarize_fake.py\n")
    runs = lambda: (tmp_path/"summary-runs.txt").read_text()
    r = _runner(tmp_path, jobs)
    assert r.returncode == 1 and (tmp_path/"summary.txt").read_text() == "none" and runs() == "x"
    assert "下次运行会重新汇总" in r.stdout and not list((tmp_path/"logs").glob("E-000.*.done"))
    r = _runner(tmp_path, jobs, "--only", "E")                     # 只跑汇总段：别的命令没完成，仍不留标记
    assert r.returncode == 0 and runs() == "xx" and not list((tmp_path/"logs").glob("E-000.*.done"))
    r = _runner(tmp_path, jobs)                                    # 训练续训成功 → 读它的命令和汇总都重新跑
    assert r.returncode == 0, r.stdout+r.stderr
    assert (tmp_path/"summary.txt").read_text() == "flaky-oom-resume1" and runs() == "xxx" and (tmp_path/"m").exists()
    assert len(list((tmp_path/"logs").glob("E-000.*.done"))) == 1
    r = _runner(tmp_path, jobs)                                    # 全部完成后不再重复汇总
    assert r.returncode == 0 and runs() == "xxx"
    assert run_jobs.is_summary("python tools/summarize_small_validation.py --root a") and run_jobs.is_summary(f"{py} summarize_fake.py")
    assert not run_jobs.is_summary("python tools/state_readout.py rollout --job summarize_x.py")
    assert not run_jobs.is_summary("python tools/droid_summary.py x")


def test_runner_strict_stops_and_keep_going_continues(tmp_path):
    jobs = _training_jobs(tmp_path)
    r = _runner(tmp_path, jobs, "--strict")
    assert r.returncode == 1 and not (tmp_path/"m-good").exists() and not (tmp_path/"e").exists() and "已停下" in r.stdout
    other = tmp_path/"other.txt"                                   # 不是训练的失败：默认停，--keep-going 才接着跑
    other.write_text("# ===== B y =====\n"
                     f"{sys.executable} -c \"import sys; sys.exit(3)\"\n"
                     "# ===== C z =====\n"
                     f"{sys.executable} -c \"open('c','a').write('1')\"\n")
    assert _runner(tmp_path, other, "--logs", str(tmp_path/"logs2")).returncode == 1 and not (tmp_path/"c").exists()
    r = _runner(tmp_path, other, "--logs", str(tmp_path/"logs2"), "--keep-going")
    assert r.returncode == 1 and (tmp_path/"c").read_text() == "1"
    assert _runner(tmp_path, other, "--strict", "--keep-going").returncode == 2


def test_per_gpu_runs_several_commands_on_one_card(tmp_path):
    (tmp_path/"run.py").write_text("")
    wait = ("import os, sys, time, pathlib\n"
            "me, other = sys.argv[1], sys.argv[2]\n"
            "pathlib.Path(me+'.gpu').write_text(os.environ['CUDA_VISIBLE_DEVICES'])\n"
            "end = time.time()+20\n"
            "while not pathlib.Path(other+'.gpu').exists():\n"
            "    if time.time() > end: sys.exit(5)\n"
            "    time.sleep(0.05)\n")
    (tmp_path/"wait.py").write_text(wait)
    jobs = tmp_path/"jobs.txt"
    jobs.write_text(f"# ===== A =====\n{sys.executable} wait.py a b\n{sys.executable} wait.py b a\n")
    run = lambda *extra: subprocess.run([sys.executable, str(ROOT/"tools/run_jobs.py"), str(jobs), "--gpus", "3",
                                         "--logs", str(tmp_path/"logs"), *extra], cwd=tmp_path, capture_output=True, text=True)
    r = run("--per-gpu", "2")                                      # 两条互相等对方开始：只有同时跑才都能成功
    assert r.returncode == 0 and "1 张卡，同时 2 条" in r.stdout, r.stdout+r.stderr
    assert (tmp_path/"a.gpu").read_text() == (tmp_path/"b.gpu").read_text() == "3"
    assert run("--per-gpu", "0").returncode != 0


def test_make_jobs_pilot_encodes_double_well():
    out = subprocess.run([sys.executable, str(ROOT/"tools/make_v7_jobs.py"), "--stage", "pilot"],
                         capture_output=True, text=True, check=True).stdout
    assert "encode --system double_well --trajectories 200" in out and "unpacked-v3" not in out

"""tools/parallel_test.py：并行测速（G17 第 2 步；STAB1 审核 P1-2、P2-4 之后重写，STAB1-fix1 复审第 1、3、4 条之后再改）。

两层：build_report 用造出来的 updates 文件和人为设的修改时间测判定规则（不起进程、不靠真实耗时）；run/stop 用一个假的训练脚本测
起进程、等所有副本、提前退出、超时、被打断和收尾（这一层的通过与否不依赖计时）。"""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("parallel_test", ROOT/"tools/parallel_test.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

pytestmark = pytest.mark.skipif(not hasattr(os, "killpg") or not Path("/proc/self/stat").is_file(), reason="needs Linux process groups")


# ---------- 第一层：判定规则 ----------

def write_copy(root, name, *, wall=30., recorded=.09, differ_from=None, last=12, nested=("run", "job", "training", "po_jepa_full")):
    """一份副本的 updates：数值按步数定；wall = 第 4 步到第 12 步两个文件修改时间之差；recorded = 每步记录的更新耗时。"""
    directory = Path(root).joinpath(name, *nested, "updates")
    directory.mkdir(parents=True)
    for step in range(1, last+1):
        value = 0.1+step*1e-3
        if differ_from is not None and step >= differ_from:
            value += 1e-15                                                    # 差一个 ulp 量级也算不同
        record = dict(completed_updates=step, losses=dict(jepa=value, time=value/3, total=value*1.5), grad_norm_before_clip=value*7,
                      grad_max_abs=value/11, update_and_observer_seconds=recorded, gpu_memory=dict(peak_reserved=2.5*2**30+step))
        path = directory/f"{step:04d}.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        os.utime(path, (1e9+step*wall/8, 1e9+step*wall/8))                    # 第 4→12 步相隔 wall 秒
    return Path(root)/name


def make_plan(root, *, per_gpu=3, gpus=("0", "1"), reference=None, min_gain=1.5):
    copies = [dict(name=f"solo{i+1}", phase="solo", gpu=g) for i, g in enumerate(gpus)]
    copies += [dict(name=f"shared{i+1}", phase="shared", gpu=gpus[i//per_gpu]) for i in range(len(gpus)*per_gpu)]
    return dict(command=["python", "run.py", "run", "--output", "x"], directory=str(root), cwd=str(root), gpus=list(gpus),
                per_gpu=per_gpu, copies=copies, stop_step=12, compare_through=10, timed_from=4, min_gain=min_gain, timeout_minutes=1.,
                reference=str(reference) if reference else None, phases={})


def write_all(root, **special):
    plan = make_plan(root)
    for copy in plan["copies"]:
        write_copy(root, copy["name"], **special.get(copy["name"], dict(wall=30. if copy["phase"] == "solo" else 48.)))
    return plan


def test_identical_copies_with_enough_gain_pass(tmp_path):
    plan = write_all(tmp_path)
    lines, code = tool.build_report(plan)
    assert code == tool.OK and lines[-1] == "RESULT: PARALLEL OK -> use --per-gpu 3"
    assert lines[0] == "parallel test: 2 solo copies (1 per card), then 6 shared copies (3 per card)"
    assert lines[1] == "command: python run.py run --output '<copy>'"
    assert lines[2].startswith("solo   gpu 0 solo1: the reference of the comparison | 8 updates in 30.0 s (recorded 0.7 s)")
    assert lines[3].startswith("solo   gpu 1 solo2: updates 1-10 IDENTICAL to solo1 | ")
    assert all("updates 1-10 IDENTICAL to solo1" in l and " = 1.60 x solo | peak memory during updates 2.50 GB" in l for l in lines[4:10])
    assert lines[4].startswith("shared gpu 0 shared1: ") and lines[9].startswith("shared gpu 1 shared6: ")
    # 每步 3 个损失 + 2 个梯度量 = 5 个数，10 步 50 个
    assert lines[10] == "identity: all 8 copies match solo1 bit for bit in losses and gradient norms, updates 1-10 (50 values each)"
    assert lines[11] == ("speed: slowest shared copy 1.60 x the fastest solo copy -> 3 per card does 1.88 x the work of 1 per card "
                         "(needed: 1.50 x)")
    assert len(lines) == 13


def test_the_slowest_copy_and_the_larger_ratio_decide(tmp_path):
    """一份慢就算慢（不用中位数）；墙上时间和记录耗时哪个比值大用哪个；基准是最快的 solo。"""
    one_slow = write_all(tmp_path/"a", shared5=dict(wall=66.))                 # 6 份里只有 1 份慢：2.2 倍
    lines, code = tool.build_report(one_slow)
    assert code == tool.ONE_PER_CARD and lines[-1] == "RESULT: ONE JOB PER CARD -> use --per-gpu 1"
    assert "slowest shared copy 2.20 x the fastest solo copy -> 3 per card does 1.36 x" in lines[-2]
    assert tool.build_report(dict(one_slow, min_gain=1.3))[1] == tool.OK        # 门槛放宽后同一份数据通过
    recorded = write_all(tmp_path/"b", shared2=dict(wall=30., recorded=.2))     # 墙上时间不慢，记录的更新耗时慢 2.22 倍
    lines, code = tool.build_report(recorded)
    assert code == tool.ONE_PER_CARD and "slowest shared copy 2.22 x" in lines[-2]
    fast_solo = write_all(tmp_path/"c", solo2=dict(wall=20.))                   # 另一张卡的 solo 更快：按最快的算，48/20 = 2.4
    lines, code = tool.build_report(fast_solo)
    assert code == tool.ONE_PER_CARD and "slowest shared copy 2.40 x" in lines[-2]
    edge = write_all(tmp_path/"d", shared1=dict(wall=60.))                      # 正好 2 倍 = 增益 1.5：通过
    assert tool.build_report(edge)[1] == tool.OK
    two = make_plan(tmp_path/"e", per_gpu=2)
    for copy in two["copies"]:
        write_copy(tmp_path/"e", copy["name"], wall=30. if copy["phase"] == "solo" else 42.)
    lines, code = tool.build_report(two)                                        # 每卡 2 条：2/1.4 = 1.43 < 1.5
    assert code == tool.ONE_PER_CARD and "2 per card does 1.43 x" in lines[-2] and len(lines) == 2+2+4+1+1+1


def test_every_update_is_compared(tmp_path):
    """只在中间某一步不同也要查出来（旧版只比第 200、500 步）；报第一处不同的步数和字段。"""
    plan = write_all(tmp_path/"a", shared3=dict(wall=48., differ_from=7))
    lines, code = tool.build_report(plan)
    assert code == tool.ONE_PER_CARD
    assert "shared3: DIFFERENT from solo1 at update 7 (losses)" in lines[6]
    assert lines[-2] == "sharing a card changed the numbers (solo copies agree, shared copies do not). Please tell Jerry."
    assert not any(l.startswith("identity:") for l in lines)
    # 只有一个字段、只有一步不同
    plan = write_all(tmp_path/"b")
    path = next((tmp_path/"b"/"shared6").glob("**/updates/0009.json"))
    record = json.loads(path.read_text())
    record["grad_max_abs"] += 1e-12
    stamp = path.stat().st_mtime
    path.write_text(json.dumps(record))
    os.utime(path, (stamp, stamp))
    lines, code = tool.build_report(plan)
    assert code == tool.ONE_PER_CARD and "shared6: DIFFERENT from solo1 at update 9 (grad_max_abs)" in lines[9]
    # 计时字段、显存不参与比对
    plan = write_all(tmp_path/"c", shared1=dict(wall=40., recorded=.1))
    assert tool.build_report(plan)[1] == tool.OK
    # 第 compare_through 步之后的不同不算（只比到那一步）
    plan = write_all(tmp_path/"d", shared1=dict(wall=48., differ_from=11))
    assert tool.build_report(plan)[1] == tool.OK


def test_solo_copies_that_disagree_do_not_block(tmp_path):
    """一卡一条也复现不出来：不是并行造成的，并行与否只看速度，另打一行 NOTE。"""
    plan = write_all(tmp_path/"a", solo2=dict(wall=30., differ_from=3))
    lines, code = tool.build_report(plan)
    assert code == tool.OK and lines[-1] == "RESULT: PARALLEL OK -> use --per-gpu 3"
    assert lines[3].startswith("solo   gpu 1 solo2: DIFFERENT from solo1 at update 3 (losses)")
    assert lines[10].startswith("NOTE: the same command does not reproduce bit for bit even with one job per card. Please tell Jerry")
    slow = write_all(tmp_path/"b", solo2=dict(wall=30., differ_from=3), shared4=dict(wall=90.))
    assert tool.build_report(slow)[1] == tool.ONE_PER_CARD


def test_external_reference_is_reported_but_never_decides(tmp_path):
    """判定的基准永远是 solo1；--reference 只多报一行（Codex STAB1-fix1 第 1 条）。"""
    plan = write_all(tmp_path/"copies")
    reference = write_copy(tmp_path, "finished", nested=("run", "job", "training", "po_jepa_full"))
    lines, code = tool.build_report(dict(plan, reference=str(reference)))
    assert code == tool.OK and "solo1: the reference of the comparison" in lines[2]
    assert lines[10].startswith("identity: all 8 copies match solo1 bit for bit")
    assert lines[11] == "reference run: solo1 matches it bit for bit, updates 1-10" and len(lines) == 14
    other = write_copy(tmp_path, "other", differ_from=4)
    lines, code = tool.build_report(dict(plan, reference=str(other)))            # 副本彼此相同、都和外部基准不同：照样通过，另报一行
    assert code == tool.OK and all("IDENTICAL to solo1" in l for l in lines[3:10]) and lines[10].startswith("identity: all 8 copies")
    assert lines[11].startswith("NOTE: solo1 differs from the reference run at update 4 (losses)")
    assert lines[-1] == "RESULT: PARALLEL OK -> use --per-gpu 3"


def test_reference_cannot_hide_a_change_caused_by_sharing(tmp_path):
    """Codex 的反例：solo 两份彼此一致，shared 六份和 solo 不同，两组又都和外部基准不同。旧版把它判成
    “一卡一条也复现不了”，按速度放行 PARALLEL OK；必须判一卡一条。"""
    special = {f"shared{i}": dict(wall=48., differ_from=2) for i in range(1, 7)}
    plan = write_all(tmp_path/"copies", **special)
    lines, code = tool.build_report(plan)                                        # 不带外部基准
    assert code == tool.ONE_PER_CARD
    other = write_copy(tmp_path, "other", differ_from=1)                         # 外部基准从第 1 步起就和谁都不同
    path = next((tmp_path/"other").glob("**/updates/0001.json"))
    record = json.loads(path.read_text())
    record["losses"]["jepa"] += 1.
    path.write_text(json.dumps(record))
    lines, code = tool.build_report(dict(plan, reference=str(other)))
    assert code == tool.ONE_PER_CARD and lines[-1] == "RESULT: ONE JOB PER CARD -> use --per-gpu 1"
    assert lines[-2] == "sharing a card changed the numbers (solo copies agree, shared copies do not). Please tell Jerry."
    assert "solo2: updates 1-10 IDENTICAL to solo1" in lines[3] and all("DIFFERENT from solo1 at update 2" in l for l in lines[4:10])
    assert any(l.startswith("NOTE: solo1 differs from the reference run at update 1 (losses)") for l in lines)
    assert not any(l.startswith("NOTE: the same command does not reproduce") for l in lines)
    # 只有一份 shared 不同、外部基准和 solo 一致：也是一卡一条
    plan = write_all(tmp_path/"b", shared5=dict(wall=48., differ_from=9))
    same = write_copy(tmp_path, "same")
    lines, code = tool.build_report(dict(plan, reference=str(same)))
    assert code == tool.ONE_PER_CARD and "reference run: solo1 matches it bit for bit, updates 1-10" in lines


def test_stability_snapshots_of_solo1_are_listed(tmp_path):
    """solo1 已写出的 stability.json 每个一行；量不出来的带 NOTE；不参与判定；停的那一步之后的不列。"""
    plan = write_all(tmp_path)
    base = tmp_path/"solo1"/"run"/"job"/"training"/"po_jepa_full"/"validations"
    for step, record in ((0, dict(power_gain=[1.5, 2.25], jacobian_gain=[3.125, 40.5], seconds=6.54)),
                         (10, dict(power_gain=[1.5, 2.], jacobian_gain_error="OutOfMemoryError: CUDA out of memory", seconds=1.)),
                         (500, dict(power_gain=[9.], jacobian_gain=[9.]))):
        (base/f"{step:04d}").mkdir(parents=True)
        (base/f"{step:04d}"/"stability.json").write_text(json.dumps(record))
    (tmp_path/"shared1"/"run"/"job"/"training"/"po_jepa_full"/"validations"/"0000").mkdir(parents=True)   # 别的副本的不列
    (tmp_path/"shared1"/"run"/"job"/"training"/"po_jepa_full"/"validations"/"0000"/"stability.json").write_text("{}")
    lines, code = tool.build_report(plan)
    assert code == tool.OK and len(lines) == 15
    assert lines[11] == "stability snapshot at update 0: power_gain 1.5/2.25; jacobian_gain 3.12/40.5; 6.5 s"
    assert lines[12] == ("NOTE: stability snapshot at update 10: power_gain 1.5/2; jacobian_gain_error: OutOfMemoryError: CUDA out of "
                         "memory; 1.0 s. Part of the snapshot could not be measured; training is not affected. Please send this output.")
    assert lines[13].startswith("speed: ")


def test_missing_files_and_failed_phases(tmp_path):
    plan = write_all(tmp_path/"a")
    next((tmp_path/"a"/"shared2").glob("**/updates/0006.json")).unlink()
    with pytest.raises(tool.ToolError, match="missing .*0006.json"):
        tool.build_report(plan)
    plan = write_all(tmp_path/"b")
    lines, code = tool.build_report(plan, ("solo", "solo2 exited with code 1 at update 3"))
    assert code == tool.FAILED and lines[-1].startswith("RESULT: TEST FAILED -> the command does not run on its own; do not start")
    assert lines[-2] == "solo phase failed: solo2 exited with code 1 at update 3"
    lines, code = tool.build_report(plan, ("shared", "timeout after 40 min; updates reached: shared1 310"))
    assert code == tool.ONE_PER_CARD and lines[-1] == "RESULT: ONE JOB PER CARD -> use --per-gpu 1"
    assert lines[-2].startswith("shared phase failed: timeout") and len(lines) == 2+2+2          # 只列 solo 的两行


def test_pick_command_needs_exactly_one(tmp_path):
    jobs = tmp_path/"jobs.txt"
    jobs.write_text("# ===== D\n# python run.py run --system double_well --condition po_jepa_full --output commented\n"
                    "python run.py run --system double_well --condition po_jepa_full --device cuda:0 --output ../r/dw/full\n"
                    "python run.py run --system double_well --condition po_jepa_no_consistency --device cuda:0 --output ../r/dw/nc\n"
                    "python run.py equal-step --system double_well --condition po_jepa_full --training-run ../r/dw/full\n")
    argv = tool.pick_command(jobs, ["run.py run ", " --system double_well ", " --condition po_jepa_full "])
    assert argv[-2:] == ["--output", "../r/dw/full"]
    assert tool.with_output(argv, "/tmp/x/solo1")[-2:] == ["--output", "/tmp/x/solo1"] and argv[-1] == "../r/dw/full"
    with pytest.raises(tool.ToolError, match="found 2"):
        tool.pick_command(jobs, ["run.py run ", " --system double_well "])
    with pytest.raises(tool.ToolError, match="found 0"):
        tool.pick_command(jobs, ["run.py run ", " --system van_der_pol "])
    with pytest.raises(tool.ToolError, match="exactly one --output"):
        tool.pick_command(jobs, ["equal-step"])


# ---------- 第二层：起进程、等、停 ----------

FAKE = r'''
import json, os, subprocess, sys, time
from pathlib import Path
argv = sys.argv[1:]
out = Path(argv[argv.index("--output")+1])
name = out.name
behavior = json.loads(os.environ.get("FAKE_BEHAVIOR", "{}"))
updates = out/"run"/"job"/"training"/"po_jepa_full"/"updates"
updates.mkdir(parents=True)
(out/"gpu.txt").write_text(os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))
if behavior.get("stubborn"):                   # 不理 SIGTERM：只有 SIGKILL 停得掉
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if behavior.get("grandchild"):                 # 像 run.py 那样再起一层子进程，核对停的是整个进程组
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"],
                             start_new_session=behavior["grandchild"] == "own session")
    (out/"child.txt").write_text(str(child.pid))
delay = behavior.get("delay", {}).get(name, 0.01)
for step in range(1, 100000):
    if behavior.get("crash", {}).get(name) == step:
        print("fake: gradients became non-finite", flush=True)
        sys.exit(3)
    if behavior.get("hang", {}).get(name) == step:
        time.sleep(600)
    value = 0.1+step*1e-3+(1e-12 if behavior.get("differ", {}).get(name, 10**9) <= step else 0.)
    record = dict(completed_updates=step, losses=dict(jepa=value, total=value*1.5), grad_norm_before_clip=value*7, grad_max_abs=value/11,
                  update_and_observer_seconds=0.01, gpu_memory=dict(peak_reserved=2.5*2**30))
    partial = updates/f"{step:04d}.json.partial"
    partial.write_text(json.dumps(record))
    partial.replace(updates/f"{step:04d}.json")
    time.sleep(delay)
'''


def gone(pid):
    """进程不在了，或只剩僵尸。"""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def setup(tmp_path, monkeypatch, **behavior):
    fake = tmp_path/"fake_run.py"
    fake.write_text(FAKE, encoding="utf-8")
    jobs = tmp_path/"jobs.txt"
    jobs.write_text(f"# ===== D\n{shlex.quote(sys.executable)} {shlex.quote(str(fake))} run --system double_well --condition po_jepa_full "
                    f"--device cuda:0 --output ../results/real\n{shlex.quote(sys.executable)} {shlex.quote(str(fake))} run "
                    "--system van_der_pol --condition po_jepa_full --device cuda:0 --output ../results/other\n", encoding="utf-8")
    monkeypatch.setenv("FAKE_BEHAVIOR", json.dumps(behavior))
    monkeypatch.chdir(tmp_path)
    return jobs, ["--match", " --system double_well ", "--stop-step", "12", "--compare-through", "10", "--timed-from", "4",
                  "--poll-seconds", "0.02", "--grace-seconds", "3", "--min-gain", "0.01"]


def group_ids(directory):
    return [c["pid"] for c in json.loads((directory/"plan.json").read_text())["copies"] if "pid" in c]


def test_run_starts_waits_for_all_stops_and_reports(tmp_path, monkeypatch, capsys):
    """整条流程：solo 每卡 1 份、shared 每卡 3 份，卡号分对；等的是所有副本（最慢的那份也到了第 12 步）；停的是整个进程组。"""
    jobs, options = setup(tmp_path, monkeypatch, grandchild=True, delay=dict(shared6=.05, shared1=.002))
    directory = tmp_path/"test"
    code = tool.main(["run", str(jobs), *options, "--dir", str(directory), "--gpus", "0,1", "--per-gpu", "3"])
    out = capsys.readouterr().out.splitlines()
    assert code == tool.OK and out[-1] == "RESULT: PARALLEL OK -> use --per-gpu 3"
    assert out[0].startswith("solo: started 2 copies (solo1 on gpu 0, solo2 on gpu 1)")
    assert any(l.startswith("shared: started 6 copies (shared1 on gpu 0, shared2 on gpu 0, shared3 on gpu 0, shared4 on gpu 1") for l in out)
    cards = {p.parent.name: p.read_text() for p in directory.glob("*/gpu.txt")}
    assert cards == dict(solo1="0", solo2="1", shared1="0", shared2="0", shared3="0", shared4="1", shared5="1", shared6="1")
    assert all(any((directory/name).glob("**/updates/0012.json")) for name in cards)            # 每一份都跑到了停的那一步
    assert not (tmp_path.parent/"results").exists() and not (tmp_path/"results").exists()        # 原来的 --output 没被写
    pids = group_ids(directory)
    assert len(pids) == 8 and not tool.live_groups(pids)                                          # 自己起的进程组都停了
    assert all(gone(int(p.read_text())) for p in directory.glob("*/child.txt")) and len(list(directory.glob("*/child.txt"))) == 8
    report = (directory/"report.txt").read_text().splitlines()
    assert report == out[-len(report):] and report[0].startswith("parallel test: 2 solo copies")
    assert "identity: all 8 copies match solo1 bit for bit" in report[-3]
    assert tool.main(["report", "--dir", str(directory)]) == tool.OK
    assert capsys.readouterr().out.splitlines() == report
    # 同一个目录不能再用（不覆盖上一次的结果），也不会起进程
    assert tool.main(["run", str(jobs), *options, "--dir", str(directory)]) == tool.FAILED
    assert "already exists and is not empty" in capsys.readouterr().out
    # 选不中恰好一条命令时不起进程
    assert tool.main(["run", str(jobs), "--match", "run --system", "--dir", str(tmp_path/"none")]) == tool.FAILED
    assert "found 2" in capsys.readouterr().out and not (tmp_path/"none").exists()


def test_shared_copy_with_other_numbers_means_one_per_card(tmp_path, monkeypatch, capsys):
    jobs, options = setup(tmp_path, monkeypatch, differ=dict(shared4=7))
    code = tool.main(["run", str(jobs), *options, "--dir", str(tmp_path/"test")])
    out = capsys.readouterr().out
    assert code == tool.ONE_PER_CARD and "shared4: DIFFERENT from solo1 at update 7 (losses)" in out
    assert out.splitlines()[-1] == "RESULT: ONE JOB PER CARD -> use --per-gpu 1"


def test_solo_failure_is_a_test_failure(tmp_path, monkeypatch, capsys):
    """命令本身跑不起来：不进 shared 阶段，另一份 solo 也停掉，日志末尾带出来。"""
    jobs, options = setup(tmp_path, monkeypatch, crash=dict(solo2=5))
    directory = tmp_path/"test"
    code = tool.main(["run", str(jobs), *options, "--dir", str(directory)])
    out = capsys.readouterr().out
    assert code == tool.FAILED and "solo phase failed: solo2 exited with code 3 at update 4, before update 12" in out
    assert "| fake: gradients became non-finite" in out
    assert out.splitlines()[-1].startswith("RESULT: TEST FAILED -> the command does not run on its own; do not start the job file")
    assert not (directory/"shared1").exists() and not tool.live_groups(group_ids(directory)) and len(group_ids(directory)) == 2


def test_shared_failure_or_timeout_means_one_per_card(tmp_path, monkeypatch, capsys):
    jobs, options = setup(tmp_path, monkeypatch, crash=dict(shared4=6))
    directory = tmp_path/"crash"
    code = tool.main(["run", str(jobs), *options, "--dir", str(directory)])
    out = capsys.readouterr().out
    assert code == tool.ONE_PER_CARD and "shared phase failed: shared4 exited with code 3 at update 5" in out
    assert out.splitlines()[-1] == "RESULT: ONE JOB PER CARD -> use --per-gpu 1"
    assert len(group_ids(directory)) == 8 and not tool.live_groups(group_ids(directory))
    # 一份卡住不动：到时间就停，不会一直等
    monkeypatch.setenv("FAKE_BEHAVIOR", json.dumps(dict(hang=dict(shared2=6))))
    directory = tmp_path/"hang"
    started = time.monotonic()
    code = tool.main(["run", str(jobs), *options, "--dir", str(directory), "--timeout-minutes", "0.05"])
    out = capsys.readouterr().out
    assert code == tool.ONE_PER_CARD and time.monotonic()-started < 60
    assert "shared phase failed: timeout after 0.05 min; updates reached: " in out and "shared2 5," in out
    assert not tool.live_groups(group_ids(directory))


@pytest.mark.parametrize("sig", (signal.SIGINT, signal.SIGTERM, signal.SIGHUP))
def test_interrupting_the_tool_stops_the_copies(tmp_path, monkeypatch, sig):
    jobs, options = setup(tmp_path, monkeypatch, hang=dict(solo1=6, solo2=6))
    directory = tmp_path/"test"
    process = subprocess.Popen([sys.executable, str(ROOT/"tools/parallel_test.py"), "run", str(jobs), *options, "--dir", str(directory)],
                               stdout=subprocess.PIPE, text=True)
    try:
        wait_for_copies(directory, process)
        pids = group_ids(directory)
        assert len(pids) == 2 and tool.live_groups(pids) == set(pids)
        assert tool.marked_groups(directory.resolve()) == {pids[0]: "solo1", pids[1]: "solo2"}
        process.send_signal(sig)
        out, _ = process.communicate(timeout=30)
    finally:
        if process.poll() is None:
            process.kill()
        tool.stop_groups(group_ids(directory), 1.)
    assert process.returncode == tool.FAILED and f"interrupted ({sig.name}): the copies were stopped" in out
    assert "RESULT: TEST FAILED -> rerun the test with a new --dir" in out
    assert not tool.live_groups(pids) and not (directory/"shared1").exists() and not tool.marked_groups(directory.resolve())


def wait_for_copies(directory, process, count=2):
    deadline = time.monotonic()+30
    while len(list(directory.glob("solo*/**/updates/0005.json"))) < count:
        assert time.monotonic() < deadline and process.poll() is None
        time.sleep(0.05)


def test_second_interrupt_during_cleanup_still_kills_the_copies(tmp_path, monkeypatch):
    """Codex STAB1-fix1 第 3 条：副本不理 SIGTERM，收尾等宽限的时候又来一次中断。旧版第二次中断把收尾打断，SIGKILL 没发出去，
    却照样打印“已经停了”。现在：第二次中断 = 不等宽限、马上 SIGKILL，停完核对过才说停了。"""
    jobs, options = setup(tmp_path, monkeypatch, hang=dict(solo1=6, solo2=6), stubborn=True, grandchild=True)
    directory = tmp_path/"test"
    process = subprocess.Popen([sys.executable, str(ROOT/"tools/parallel_test.py"), "run", str(jobs), *options, "--dir", str(directory),
                                "--grace-seconds", "120"], stdout=subprocess.PIPE, text=True)
    try:
        wait_for_copies(directory, process)
        pids = group_ids(directory)
        process.send_signal(signal.SIGINT)
        time.sleep(1.5)                                                           # 这时工具在等 120 秒的宽限，副本不理 SIGTERM
        assert process.poll() is None and tool.live_groups(pids) == set(pids)
        started = time.monotonic()
        process.send_signal(signal.SIGTERM)                                       # 第二次（换一种信号也一样）
        out, _ = process.communicate(timeout=60)
        assert time.monotonic()-started < 60                                      # 没有等满 120 秒
    finally:
        if process.poll() is None:
            process.kill()
        tool.stop_groups(group_ids(directory), 1.)
    assert process.returncode == tool.FAILED and "interrupted (SIGINT): the copies were stopped" in out
    assert not tool.live_groups(pids) and not tool.marked_groups(directory.resolve())
    assert all(gone(int(p.read_text())) for p in directory.glob("*/child.txt")) and len(list(directory.glob("*/child.txt"))) == 2


def test_copies_that_ignore_sigterm_are_killed_after_the_grace(tmp_path, monkeypatch, capsys):
    """正常收尾（副本跑到了停的那一步）时副本不理 SIGTERM：宽限过后 SIGKILL，结论照出。"""
    jobs, options = setup(tmp_path, monkeypatch, stubborn=True)
    directory = tmp_path/"test"
    code = tool.main(["run", str(jobs), *options, "--dir", str(directory), "--grace-seconds", "0.5"])
    out = capsys.readouterr().out
    assert code == tool.OK and out.splitlines()[-1] == "RESULT: PARALLEL OK -> use --per-gpu 3"
    assert len(group_ids(directory)) == 8 and not tool.live_groups(group_ids(directory)) and not tool.marked_groups(directory.resolve())


def test_descendants_in_their_own_session_are_stopped_too(tmp_path, monkeypatch, capsys):
    """副本的子进程自己另起了会话（不在副本的进程组里）：按进程组杀不到它，按环境变量标记找得到。"""
    jobs, options = setup(tmp_path, monkeypatch, grandchild="own session")
    directory = tmp_path/"test"
    code = tool.main(["run", str(jobs), *options, "--dir", str(directory)])
    out = capsys.readouterr().out
    assert code == tool.OK and out.splitlines()[-1] == "RESULT: PARALLEL OK -> use --per-gpu 3"
    children = [int(p.read_text()) for p in directory.glob("*/child.txt")]
    assert len(children) == 8 and all(gone(pid) for pid in children) and not tool.marked_groups(directory.resolve())


def test_copies_that_cannot_be_stopped_fail_the_test(tmp_path, monkeypatch, capsys):
    """停不掉的副本还占着卡：不能接着测 shared，更不能说“已经停了”。（SIGKILL 都杀不掉的进程造不出来，这里让 stop_groups 谎报。）"""
    jobs, options = setup(tmp_path, monkeypatch)
    directory = tmp_path/"test"
    real = tool.stop_groups
    monkeypatch.setattr(tool, "stop_groups", lambda pids, *rest, **more: real(pids, *rest, **more) | {4194000})
    code = tool.main(["run", str(jobs), *options, "--dir", str(directory)])
    out = capsys.readouterr().out
    assert code == tool.FAILED and "could not stop process group(s) [4194000] of the solo phase" in out
    assert "parallel_test.py stop --dir" in out and not (directory/"shared1").exists()
    assert json.loads((directory/"plan.json").read_text())["unstopped"] == [4194000]


def test_the_ledger_is_replaced_atomically(tmp_path):
    plan = make_plan(tmp_path)
    tool.save_plan(plan)
    plan["copies"][0]["pid"] = 123
    tool.save_plan(plan)
    assert json.loads((tmp_path/"plan.json").read_text())["copies"][0]["pid"] == 123
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plan.json"]            # 临时文件已经改名，没有留下
    source = (ROOT/"tools/parallel_test.py").read_text(encoding="utf-8")
    assert source.count('"plan.json").write_text(') == 0                          # 没有哪里还在原地覆盖台账


def test_stop_finds_copies_by_their_marker_without_the_ledger(tmp_path, monkeypatch, capsys):
    """Codex STAB1-fix1 第 4 条：工具在“进程已经起来、进程号还没记进 plan.json”时被强杀，或者 plan.json 坏了。
    stop 按环境变量标记在 /proc 里找（子进程继承标记），不带标记的进程不碰；有标记的副本还在时不让在同一个目录重新开测。"""
    directory = (tmp_path/"test").resolve()
    directory.mkdir()
    sleeper = [sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; "
               "time.sleep(600)']); time.sleep(600)"]
    orphans = [subprocess.Popen(sleeper, env=dict(os.environ, **{tool.MARK: str(directory/name)}), start_new_session=True)
               for name in ("solo1", "solo2")]
    elsewhere = subprocess.Popen(sleeper, env=dict(os.environ, **{tool.MARK: str(directory)+"-other/solo1"}), start_new_session=True)
    stranger = subprocess.Popen(sleeper, start_new_session=True)
    everyone = [*orphans, elsewhere, stranger]
    try:
        deadline = time.monotonic()+30
        while tool.marked_groups(directory) != {orphans[0].pid: "solo1", orphans[1].pid: "solo2"}:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        # 有标记的副本还活着：同一个目录不让重新开测（目录是空的也不行）
        jobs, options = setup(tmp_path, monkeypatch)
        assert tool.main(["run", str(jobs), *options, "--dir", str(directory)]) == tool.FAILED
        out = capsys.readouterr().out
        assert "copies of an earlier test" in out and "are still running" in out and not any(directory.iterdir())
        # 台账只写了半个 JSON
        (directory/"plan.json").write_text('{"copies": [', encoding="utf-8")
        assert tool.main(["stop", "--dir", str(directory), "--grace-seconds", "3"]) == tool.OK
        out = capsys.readouterr().out
        assert "plan.json is missing or unreadable (JSONDecodeError)" in out
        assert f"solo1: stopping process group {orphans[0].pid}" in out and f"solo2: stopping process group {orphans[1].pid}" in out
        assert out.splitlines()[-1] == "stopped 2 process group(s)"
        for orphan in orphans:
            orphan.wait(timeout=10)
        assert not tool.live_groups([o.pid for o in orphans]) and not tool.marked_groups(directory)
        assert elsewhere.poll() is None and stranger.poll() is None             # 别的目录的测速、不相干的进程都没碰
        # 台账完整、但进程号没记上（copies 里没有 pid）
        plan = make_plan(directory)
        tool.save_plan(plan)
        late = subprocess.Popen(sleeper, env=dict(os.environ, **{tool.MARK: str(directory/"shared3")}), start_new_session=True)
        everyone.append(late)
        deadline = time.monotonic()+30
        while tool.marked_groups(directory) != {late.pid: "shared3"}:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert tool.main(["stop", "--dir", str(directory), "--grace-seconds", "3"]) == tool.OK
        out = capsys.readouterr().out
        assert f"shared3: stopping process group {late.pid}" in out and out.splitlines()[-1] == "stopped 1 process group(s)"
        late.wait(timeout=10)
        assert elsewhere.poll() is None and stranger.poll() is None
    finally:
        tool.stop_groups([p.pid for p in everyone], 1., [p.poll for p in everyone])


def test_stop_only_touches_its_own_leftovers(tmp_path, monkeypatch, capsys):
    """工具被强杀（SIGKILL）后副本还在：stop 按 plan.json 停掉；进程组号已经属于别的程序时不碰。"""
    jobs, options = setup(tmp_path, monkeypatch, hang=dict(solo1=6, solo2=6), grandchild=True)
    directory = tmp_path/"test"
    process = subprocess.Popen([sys.executable, str(ROOT/"tools/parallel_test.py"), "run", str(jobs), *options, "--dir", str(directory)],
                               stdout=subprocess.DEVNULL)
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    try:
        deadline = time.monotonic()+30
        while len(list(directory.glob("solo*/**/updates/0005.json"))) < 2:
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.05)
        process.kill()
        process.wait(timeout=10)
        pids = group_ids(directory)
        assert tool.live_groups(pids) == set(pids)                               # 强杀之后副本确实还在
        plan = json.loads((directory/"plan.json").read_text())
        plan["copies"][2]["pid"] = stranger.pid                                  # 假装 shared1 的进程号被别的程序复用了
        (directory/"plan.json").write_text(json.dumps(plan))
        assert tool.main(["stop", "--dir", str(directory), "--grace-seconds", "3"]) == tool.OK
        out = capsys.readouterr().out
        assert "solo1: stopping process group" in out and "solo2: stopping process group" in out
        assert f"shared1: process group {stranger.pid} now belongs to something else, left alone" in out
        assert out.splitlines()[-1] == "stopped 2 process group(s)"
        assert not tool.live_groups(pids) and stranger.poll() is None
        assert all(gone(int(p.read_text())) for p in directory.glob("*/child.txt"))
        assert tool.main(["stop", "--dir", str(directory)]) == tool.OK            # 再停一次：没有东西可停
        assert "stopped 0 process group(s)" in capsys.readouterr().out
    finally:
        if process.poll() is None:
            process.kill()
        tool.stop_groups([*group_ids(directory), stranger.pid], 1., [stranger.poll])


def test_bad_arguments_start_nothing(tmp_path, monkeypatch, capsys):
    jobs, options = setup(tmp_path, monkeypatch)
    for extra, text in ((["--per-gpu", "1"], "--per-gpu must be at least 2"), (["--gpus", "0,0"], "distinct card numbers"),
                        (["--compare-through", "20"], "--compare-through <= --stop-step"),
                        (["--reference", str(tmp_path/"nowhere")], "not a folder")):
        assert tool.main(["run", str(jobs), *options, "--dir", str(tmp_path/"test"), *extra]) == tool.FAILED
        assert text in capsys.readouterr().out and not (tmp_path/"test").exists()
    assert tool.main(["report", "--dir", str(tmp_path/"test")]) == tool.FAILED


def test_bounded_expansion_snapshot_lines(tmp_path):
    """BE：stability.json 里 bounded_expansion 一节的潜在增益、界、停的原因各占一段；超界或图谱一项超过 10% 时带 NOTE；
    那一节里某项量不出来也带 NOTE。"""
    plan = write_all(tmp_path)
    base = tmp_path/"solo1"/"run"/"job"/"training"/"po_jepa_full"/"validations"
    good = dict(latent_gain=[1.0123, 1.1], latent_bound=[1.568, 2.46], latent_gain_stop_reason="residual", latent_gain_iterations=24,
                latent_bound_exceeded=False, graph_flagged=False, graph_response=[1e-4, 2e-4])
    for step, record in ((0, dict(jacobian_gain=[1.01, 1.2], jacobian_gain_converged=True, bounded_expansion=good, seconds=3.)),
                         (10, dict(jacobian_gain=[1.01], jacobian_gain_converged=False, jacobian_gain_iterations=150,
                                   bounded_expansion=dict(good, latent_bound_exceeded=True, graph_flagged=True, graph_response=[.2]))),
                         (5, dict(bounded_expansion=dict(latent_gain_error="RuntimeError: boom")))):
        (base/f"{step:04d}").mkdir(parents=True)
        (base/f"{step:04d}"/"stability.json").write_text(json.dumps(record))
    lines, code = tool.build_report(plan)
    assert code == tool.OK
    snapshot = [l for l in lines if "stability snapshot" in l]
    assert snapshot[0] == ("stability snapshot at update 0: jacobian_gain 1.01/1.2; latent_gain 1.01/1.1 of bound 1.57/2.46 "
                           "(residual, 24 steps); 3.0 s")
    assert snapshot[2].startswith("NOTE: stability snapshot at update 10: jacobian_gain 1.01; jacobian_gain stopped at the step limit "
                                  "(150 steps); latent_gain") and "LATENT GAIN EXCEEDS THE BOUND" in snapshot[2]
    assert "graph-only response 0.2 above 10%" in snapshot[2] and snapshot[2].endswith("Flagged above; training is not affected. "
                                                                                          "Please send this output.")
    assert snapshot[1] == ("NOTE: stability snapshot at update 5: bounded_expansion.latent_gain_error: RuntimeError: boom. Part of the "
                           "snapshot could not be measured; training is not affected. Please send this output.")

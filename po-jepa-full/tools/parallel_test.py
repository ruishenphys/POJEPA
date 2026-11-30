"""并行测速（只用标准库）：一张卡能不能同时跑几条训练。自己起副本、自己等、自己停、自己出结论，不用手写 shell 循环。

  python tools/parallel_test.py run jobs-sv-c3-stab.txt --match ' --system double_well ' --match ' --condition po_jepa_full ' \
      --dir ../../tmp-parallel-test --gpus 0,1 --per-gpu 3
  python tools/parallel_test.py report --dir ../../tmp-parallel-test      # 只按已有文件重新出一遍报告，不起进程
  python tools/parallel_test.py stop --dir ../../tmp-parallel-test        # 上一次被强行打断时，把它留下的副本进程停掉

做法（在要正式跑的那份代码、那条命令上测，所以谱范数上限这类 CPU 上的开销也算进去了）：
1. 从任务文件里取出**恰好一条**训练命令（每个 --match 的子串都要出现；零条或多条都报错），把 --output 换成副本目录。
2. 第一阶段 solo：每张卡 1 份副本，跑到第 --stop-step 步（默认 520）就停。第二阶段 shared：每张卡 --per-gpu 份，同样跑到那一步停。
   每份副本是一个独立的进程组，日志在 <dir>/<副本名>.log；停的时候只杀自己起的进程组（先 SIGTERM，20 秒后 SIGKILL）。
3. 等的是**所有**副本都写出第 --stop-step 步；有副本提前退出、或一个阶段超过 --timeout-minutes（默认 40）都算失败并说明是哪一份。
   Ctrl-C、SIGTERM、SIGHUP 也会先把副本停掉再退出。
4. 报告：
   - 逐位比对：第 1 到 --compare-through 步（默认 500）**每一步**的 losses、grad_norm_before_clip、grad_max_abs，都和基准相同才算
     IDENTICAL，否则报第一处不同的步数和字段。基准默认是第一份 solo 副本，--reference 可以换成一份已经跑完的同一条命令的任务目录。
     JSON 里的浮点数按 repr 写，读回来相等就是逐位相等。这只说明“损失和梯度范数逐位相同”，不比参数文件。
   - 速度：第 --timed-from 步到第 --stop-step 步（默认 200→520，共 320 步，中间含第 500 步那次验证）的墙上时间（两个 updates
     文件的修改时间之差，含取数据、写文件和验证）和记录的更新耗时之和（update_and_observer_seconds），两种算法都拿最慢的 shared 副本比
     最快的 solo 副本，取大的那个作为变慢倍数。吞吐增益 = per_gpu / 变慢倍数，不低于 --min-gain（默认 1.5）才算快。
     不用中位数：慢的那份拖多久就算多久。测的是训练和验证，不含训练之后的评测。
5. 最后一行（退出码）：
   - `RESULT: PARALLEL OK -> use --per-gpu N`（0）：shared 副本都跑到了、逐位比对没有显示“并行改了数值”、吞吐增益够。
   - `RESULT: ONE JOB PER CARD -> use --per-gpu 1`（1）：shared 阶段有副本失败或超时、太慢，或 solo 之间一致而 shared 不一致。
   - `RESULT: TEST FAILED -> ...`（2）：solo 阶段就失败（这条命令本身跑不起来），或参数、文件不对。这时不要开任务文件，把输出和日志发回。
   solo 副本之间就不一致（同一条命令一卡一条也复现不出来）时，并行与否只按速度定，另打一行 NOTE 请转告 Jerry：这不妨碍训练。

<dir> 必须是不存在或空的目录（不覆盖上一次的结果）。报告同时写进 <dir>/report.txt，计划写进 <dir>/plan.json。
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

KEYS = ("losses", "grad_norm_before_clip", "grad_max_abs")
OK, ONE_PER_CARD, FAILED = 0, 1, 2


class ToolError(Exception):
    """测速本身做不下去（参数、文件、solo 阶段失败）。"""


class Interrupted(Exception):
    pass


# ---------- 任务文件和计划 ----------

def pick_command(job_file, matches):
    lines = [line.strip() for line in Path(job_file).read_text(encoding="utf-8").splitlines()]
    found = [line for line in lines if line and not line.startswith("#") and all(m in line for m in matches)]
    if len(found) != 1:
        raise ToolError(f"{job_file}: need exactly one command containing {list(matches)}, found {len(found)}"
                          + "".join(f"\n    {line[:200]}" for line in found[:5]))
    argv = shlex.split(found[0])
    if argv.count("--output") != 1 or argv.index("--output") == len(argv)-1:
        raise ToolError("the matched command must contain exactly one --output <path>")
    return argv


def with_output(argv, output):
    out = list(argv)
    out[out.index("--output")+1] = str(output)
    return out


def make_plan(argv, directory, gpus, per_gpu, a):
    copies = [dict(name=f"solo{i+1}", phase="solo", gpu=gpu) for i, gpu in enumerate(gpus)]
    copies += [dict(name=f"shared{i+1}", phase="shared", gpu=gpus[i//per_gpu]) for i in range(len(gpus)*per_gpu)]
    return dict(command=argv, directory=str(directory), cwd=str(Path.cwd()), gpus=gpus, per_gpu=per_gpu, copies=copies,
                stop_step=a.stop_step, compare_through=a.compare_through, timed_from=a.timed_from, min_gain=a.min_gain,
                timeout_minutes=a.timeout_minutes, reference=str(a.reference) if a.reference else None, phases={})


# ---------- 读副本 ----------

def updates_dir(root):
    """副本目录下恰好一个 updates 目录（run.py run 写在 <output>/run/job/training/<条件>/updates）；还没出现时返回 None。"""
    found = sorted(p for p in Path(root).glob("**/updates") if p.is_dir())
    if len(found) > 1:
        raise ToolError(f"{root}: more than one updates folder")
    return found[0] if found else None


def step_file(directory, step):
    return directory/f"{step:04d}.json"


def last_step(directory):
    if directory is None:
        return 0
    steps = [int(p.stem) for p in directory.glob("*.json") if p.stem.isdigit()]
    return max(steps, default=0)


def read_update(directory, step):
    path = step_file(directory, step)
    if not path.is_file():
        raise ToolError(f"missing {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    for key in (*KEYS, "update_and_observer_seconds"):
        if key not in record:
            raise ToolError(f"{path}: no field {key}")
    return record


def measure(root, plan):
    """一份副本的全部读数：第 1 到 compare_through 步的比对字段，第 timed_from 到 stop_step 步的墙上时间和记录耗时，显存峰值。"""
    directory = updates_dir(root)
    if directory is None:
        raise ToolError(f"{root}: no updates folder")
    through, start, stop = plan["compare_through"], plan["timed_from"], plan["stop_step"]
    records = {step: read_update(directory, step) for step in range(1, stop+1)}
    wall = step_file(directory, stop).stat().st_mtime-step_file(directory, start).stat().st_mtime
    recorded = sum(records[step]["update_and_observer_seconds"] for step in range(start+1, stop+1))
    peaks = [r["gpu_memory"].get("peak_reserved") for r in records.values() if isinstance(r.get("gpu_memory"), dict)]
    peaks = [p for p in peaks if isinstance(p, (int, float))]
    return dict(values={step: {k: records[step][k] for k in KEYS} for step in range(1, through+1)}, wall=wall, recorded=recorded,
                peak_bytes=max(peaks) if peaks else None)


def first_difference(mine, reference):
    """第一处不同：(步数, 字段)；完全相同返回 None。"""
    for step in sorted(reference):
        for key in KEYS:
            if mine[step][key] != reference[step][key]:
                return step, key
    return None


# ---------- 起进程、等、停 ----------

def live_groups(pids):
    """这些进程组里哪些还有活着的进程。有 /proc 时按 /proc/<n>/stat 数（僵尸不算：父进程没了的僵尸要等 1 号进程收，可能一直挂着）；
    没有 /proc 时退回 killpg(pid, 0)。"""
    wanted, alive = set(pids), set()
    proc = Path("/proc")
    if not (proc/"self"/"stat").is_file():
        for pid in wanted:
            try:
                os.killpg(pid, 0)
            except (ProcessLookupError, PermissionError):
                continue
            alive.add(pid)
        return alive
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry/"stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(fields) > 2 and fields[0] != "Z" and int(fields[2]) in wanted:      # 状态、父进程号、进程组号
            alive.add(int(fields[2]))
    return alive


def stop_groups(pids, grace=20.0, reap=()):
    """只停这几个进程组：先都发 SIGTERM，一起等 grace 秒，还在的再 SIGKILL。reap 里是 Popen.poll（给自己的子进程收尸）。
    组已经不在时什么也不做。"""
    pids = list(pids)
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5.0)):
        for pid in live_groups(pids):
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.monotonic()+wait
        while True:
            for poll in reap:
                poll()
            if not live_groups(pids):
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(0.1)


def log_tail(path, lines=12):
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "".join(f"\n    | {line[:240]}" for line in text[-lines:])


def run_phase(plan, phase, directory, say, poll, grace):
    """起这一阶段的副本，等所有副本写出第 stop_step 步，然后停掉。返回 None（成功）或失败说明。总是把自己起的进程组停掉。"""
    copies = [c for c in plan["copies"] if c["phase"] == phase]
    procs, logs = {}, []
    started = time.monotonic()
    try:
        for copy in copies:
            output = directory/copy["name"]
            log = (directory/f"{copy['name']}.log").open("wb")
            logs.append(log)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(copy["gpu"]), PYTHONUNBUFFERED="1")
            proc = subprocess.Popen(with_output(plan["command"], output), cwd=plan["cwd"], env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            procs[copy["name"]] = proc
            copy["pid"] = proc.pid
            (directory/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        say(f"{phase}: started {len(copies)} copies ({', '.join(c['name']+' on gpu '+str(c['gpu']) for c in copies)})")
        deadline = started+plan["timeout_minutes"]*60
        next_progress = started+60
        while True:
            folders = {c["name"]: updates_dir(directory/c["name"]) for c in copies}
            done = {name: folder is not None and step_file(folder, plan["stop_step"]).is_file() for name, folder in folders.items()}
            if all(done.values()):
                plan["phases"][phase] = dict(seconds=time.monotonic()-started)
                say(f"{phase}: every copy reached update {plan['stop_step']} after {(time.monotonic()-started)/60:.1f} min")
                return None
            for name, proc in procs.items():
                code = proc.poll()
                if code is not None and not done[name]:
                    return (f"{name} exited with code {code} at update {last_step(folders[name])}, before update {plan['stop_step']}; "
                            f"see {directory/(name+'.log')}"+log_tail(directory/f"{name}.log"))
            now = time.monotonic()
            if now > deadline:
                where = ", ".join(f"{name} {last_step(folder)}" for name, folder in folders.items())
                return f"timeout after {plan['timeout_minutes']:g} min; updates reached: {where}"
            if now >= next_progress:
                say(f"{phase}: " + ", ".join(f"{name} {last_step(folder)}" for name, folder in folders.items()))
                next_progress = now+60
            time.sleep(poll)
    finally:
        stop_groups([proc.pid for proc in procs.values()], grace, [proc.poll for proc in procs.values()])
        for log in logs:
            log.close()


# ---------- 报告 ----------

def build_report(plan, failure=None):
    """返回 (逐行文字, 退出码)。failure = (阶段, 说明) 表示那个阶段没跑完。"""
    directory = Path(plan["directory"])
    per_gpu, through, timed = plan["per_gpu"], plan["compare_through"], plan["stop_step"]-plan["timed_from"]
    lines = [f"parallel test: {len(plan['gpus'])} solo copies (1 per card), then {len(plan['gpus'])*per_gpu} shared copies "
             f"({per_gpu} per card)", "command: "+shlex.join(with_output(plan["command"], "<copy>"))]
    if failure and failure[0] == "solo":
        lines += [f"solo phase failed: {failure[1]}",
                  "RESULT: TEST FAILED -> the command does not run on its own; do not start the job file, send this output and the logs"]
        return lines, FAILED
    phases = ("solo",) if failure else ("solo", "shared")
    measured = {c["name"]: measure(directory/c["name"], plan) for c in plan["copies"] if c["phase"] in phases}
    if plan["reference"]:
        reference, label = measure(plan["reference"], plan)["values"], "the reference run"
    else:
        reference, label = measured["solo1"]["values"], "solo1"
    values = sum(len(v) if isinstance(v, dict) else 1 for v in reference[1].values())*through
    different = {name: first_difference(m["values"], reference) for name, m in measured.items()}
    solo = [c["name"] for c in plan["copies"] if c["phase"] == "solo"]
    shared = [c["name"] for c in plan["copies"] if c["phase"] == "shared" and c["name"] in measured]
    fastest = {kind: min(measured[name][kind] for name in solo) for kind in ("wall", "recorded")}
    if min(fastest.values()) <= 0:
        raise ToolError("non-positive solo time; cannot compare speeds")
    slowdown = {}
    for copy in plan["copies"]:
        name = copy["name"]
        if name not in measured:
            continue
        m = measured[name]
        if name == label:
            same = "the reference of the comparison"
        elif different[name] is None:
            same = f"updates 1-{through} IDENTICAL to {label}"
        else:
            same = f"DIFFERENT from {label} at update {different[name][0]} ({different[name][1]})"
        text = f"{copy['phase']:<6} gpu {copy['gpu']} {name}: {same} | {timed} updates in {m['wall']:.1f} s (recorded {m['recorded']:.1f} s)"
        if copy["phase"] == "shared":
            slowdown[name] = max(m["wall"]/fastest["wall"], m["recorded"]/fastest["recorded"])
            text += f" = {slowdown[name]:.2f} x solo"
        if m["peak_bytes"] is not None:
            text += f" | peak memory {m['peak_bytes']/2**30:.2f} GB"
        lines.append(text)
    solo_same = all(different[name] is None for name in solo)
    shared_same = all(different[name] is None for name in shared)
    if solo_same and shared_same and not failure:
        lines.append(f"identity: all {len(measured)} copies match {label} bit for bit in losses and gradient norms, "
                     f"updates 1-{through} ({values} values each)")
    elif not solo_same:
        lines.append("NOTE: the same command does not reproduce bit for bit even with one job per card. Please tell Jerry "
                     "(send this output). It does not block the run: the choice below is made on speed alone.")
    if failure:
        lines += [f"shared phase failed: {failure[1]}", "RESULT: ONE JOB PER CARD -> use --per-gpu 1"]
        return lines, ONE_PER_CARD
    worst = max(slowdown.values())
    gain = per_gpu/worst
    lines.append(f"speed: slowest shared copy {worst:.2f} x the fastest solo copy -> {per_gpu} per card does {gain:.2f} x the work "
                 f"of 1 per card (needed: {plan['min_gain']:.2f} x)")
    if solo_same and not shared_same:
        lines += ["sharing a card changed the numbers (solo copies agree, shared copies do not). Please tell Jerry.",
                  "RESULT: ONE JOB PER CARD -> use --per-gpu 1"]
        return lines, ONE_PER_CARD
    if gain < plan["min_gain"]:
        lines.append("RESULT: ONE JOB PER CARD -> use --per-gpu 1")
        return lines, ONE_PER_CARD
    lines.append(f"RESULT: PARALLEL OK -> use --per-gpu {per_gpu}")
    return lines, OK


def finish(plan, failure, say):
    lines, code = build_report(plan, failure)
    plan["failure"], plan["exit_code"] = failure, code
    directory = Path(plan["directory"])
    (directory/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (directory/"report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    for line in lines:
        say(line)
    return code


# ---------- 三个子命令 ----------

def command_run(a, say):
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ToolError("--gpus: a comma-separated list of distinct card numbers")
    if a.per_gpu < 2:
        raise ToolError("--per-gpu must be at least 2 (1 per card is what the solo phase measures)")
    if not (1 <= a.timed_from < a.stop_step and 1 <= a.compare_through <= a.stop_step):
        raise ToolError("need 1 <= --timed-from < --stop-step and 1 <= --compare-through <= --stop-step")
    if a.min_gain <= 0 or a.timeout_minutes <= 0:
        raise ToolError("--min-gain and --timeout-minutes must be positive")
    argv = pick_command(a.jobs, a.match)
    directory = a.dir.resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ToolError(f"{directory} already exists and is not empty: keep it and pass a new --dir, or remove it first")
    if a.reference and not Path(a.reference).is_dir():
        raise ToolError(f"--reference {a.reference}: not a folder")
    directory.mkdir(parents=True, exist_ok=True)
    plan = make_plan(argv, directory, gpus, a.per_gpu, a)
    (directory/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    def interrupt(signum, frame):
        raise Interrupted(signal.Signals(signum).name)
    # SIGINT 也自己接：从脚本里后台起的进程会继承“忽略 SIGINT”，那样 Ctrl-C 就没人管副本了
    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        failure = None
        for phase in ("solo", "shared"):
            problem = run_phase(plan, phase, directory, say, a.poll_seconds, a.grace_seconds)
            if problem:
                failure = (phase, problem)
                break
        return finish(plan, failure, say)
    except (KeyboardInterrupt, Interrupted) as error:
        say(f"interrupted ({str(error) or 'Ctrl-C'}): the copies were stopped; {directory} is kept. "
            "RESULT: TEST FAILED -> rerun the test with a new --dir")
        return FAILED
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def command_report(a, say):
    plan = json.loads((a.dir/"plan.json").read_text(encoding="utf-8"))
    plan["directory"] = str(a.dir.resolve())
    failure = plan.get("failure")
    lines, code = build_report(plan, tuple(failure) if failure else None)
    for line in lines:
        say(line)
    return code


def group_members(pgid, marker):
    """/proc 里属于这个进程组、而且命令行里带 marker（副本目录）的进程号。只认得出这样的进程才动手，防止进程号被别的程序复用。"""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if os.getpgid(int(entry.name)) != pgid:
                continue
            cmdline = (entry/"cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if marker in cmdline:
            found.append(int(entry.name))
    return found


def command_stop(a, say):
    """上一次没能自己收尾时用：按 plan.json 里记的进程组号去停。先在 /proc 里核对那个组里确实还有命令行带这份副本目录的进程。"""
    plan = json.loads((a.dir/"plan.json").read_text(encoding="utf-8"))
    groups = []
    for copy in plan["copies"]:
        pid = copy.get("pid")
        if pid is None or pid not in live_groups([pid]):
            continue
        if not group_members(pid, str(Path(plan["directory"])/copy["name"])):
            say(f"{copy['name']}: process group {pid} now belongs to something else, left alone")
            continue
        groups.append(pid)
        say(f"{copy['name']}: stopping process group {pid}")
    stop_groups(groups, a.grace_seconds)
    say(f"stopped {len(groups)} process group(s)")
    return OK


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run", help="起副本、等、停、出报告")
    run.add_argument("jobs", type=Path, help="任务文件（make_*_jobs.py 的输出）")
    run.add_argument("--match", action="append", required=True, help="命令里必须出现的子串，可以写几遍；合起来要恰好选中一条命令")
    run.add_argument("--dir", type=Path, required=True, help="放副本的目录（不存在或为空）")
    run.add_argument("--gpus", default="0,1", help="用哪几张卡，逗号分隔（默认 0,1）")
    run.add_argument("--per-gpu", type=int, default=3, help="shared 阶段每张卡几份（默认 3）")
    run.add_argument("--stop-step", type=int, default=520, help="所有副本都写出这一步就停（默认 520）")
    run.add_argument("--compare-through", type=int, default=500, help="逐位比对到这一步（默认 500）")
    run.add_argument("--timed-from", type=int, default=200, help="计时起点（默认 200），终点是 --stop-step")
    run.add_argument("--min-gain", type=float, default=1.5, help="吞吐增益至少多少才并行（默认 1.5）")
    run.add_argument("--timeout-minutes", type=float, default=40., help="每个阶段最多等多久（默认 40 分钟）")
    run.add_argument("--reference", type=Path, help="逐位比对的基准：一份已跑完的同一条命令的任务目录（默认用第一份 solo 副本）")
    run.add_argument("--poll-seconds", type=float, default=5., help=argparse.SUPPRESS)
    run.add_argument("--grace-seconds", type=float, default=20., help=argparse.SUPPRESS)
    for name, text in (("report", "按已有文件重新出报告"), ("stop", "停掉上一次留下的副本进程")):
        other = sub.add_parser(name, help=text)
        other.add_argument("--dir", type=Path, required=True)
        other.add_argument("--grace-seconds", type=float, default=20., help=argparse.SUPPRESS)
    a = p.parse_args(argv)

    def say(text):
        print(text, flush=True)
    try:
        return dict(run=command_run, report=command_report, stop=command_stop)[a.action](a, say)
    except (ToolError, FileNotFoundError, KeyError, ValueError) as error:
        say(f"parallel_test: {error}")
        say("RESULT: TEST FAILED -> send this output; do not rely on it for --per-gpu")
        return FAILED


if __name__ == "__main__":
    raise SystemExit(main())

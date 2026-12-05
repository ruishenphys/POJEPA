"""并行测速（只用标准库）：一张卡能不能同时跑几条训练。自己起副本、自己等、自己停、自己出结论，不用手写 shell 循环。

  python tools/parallel_test.py run jobs-sv-c3-stab.txt --match ' --system double_well ' --match ' --condition po_jepa_full ' \
      --dir ../../tmp-parallel-test --gpus 0,1 --per-gpu 3
  python tools/parallel_test.py report --dir ../../tmp-parallel-test      # 只按已有文件重新出一遍报告，不起进程
  python tools/parallel_test.py stop --dir ../../tmp-parallel-test        # 上一次被强行打断时，把它留下的副本进程停掉

做法（在要正式跑的那份代码、那条命令上测，所以谱范数上限这类 CPU 上的开销也算进去了）：
1. 从任务文件里取出**恰好一条**训练命令（每个 --match 的子串都要出现；零条或多条都报错），把 --output 换成副本目录。
2. 第一阶段 solo：每张卡 1 份副本，跑到第 --stop-step 步（默认 520）就停。第二阶段 shared：每张卡 --per-gpu 份，同样跑到那一步停。
   每份副本是一个独立的进程组，环境变量 PO_JEPA_PARALLEL_TEST=<副本目录> 是它的标记（子进程会继承），日志在 <dir>/<副本名>.log；
   停的时候只杀自己起的进程组（先 SIGTERM，20 秒后 SIGKILL，再最多等 60 秒），停完核对确实没有活的了；停不掉就报 TEST FAILED，不往下测。
3. 等的是**所有**副本都写出第 --stop-step 步；有副本提前退出、或一个阶段超过 --timeout-minutes（默认 40）都算失败并说明是哪一份。
   Ctrl-C、SIGTERM、SIGHUP 只记下来、由主循环在 0.2 秒内响应（信号处理函数里不抛异常，所以起进程、登记、收尾都不会被打断在半截）；
   收尾期间再来一次信号 = 不等宽限、马上 SIGKILL。工具本身被 kill -9 时副本会留下：用 stop 子命令，它按环境变量标记在 /proc 里
   找（不依赖 plan.json 记没记上进程号），plan.json 是先写临时文件再改名，不会留下半个文件。
4. 报告：
   - 逐位比对：第 1 到 --compare-through 步（默认 500）**每一步**的 losses、grad_norm_before_clip、grad_max_abs，都和基准相同才算
     IDENTICAL，否则报第一处不同的步数和字段。基准**永远是第一份 solo 副本**：判定只看“solo 之间一致不一致、shared 和 solo
     一致不一致”。--reference（一份已经跑完的同一条命令的任务目录）只是另外多比一次 solo1 和它，单独报一行，不参与判定。
     JSON 里的浮点数按 repr 写，读回来相等就是逐位相等。这只说明“损失和梯度范数逐位相同”，不比参数文件。
   - 速度：第 --timed-from 步到第 --stop-step 步（默认 200→520，共 320 步，中间含第 500 步那次验证）的墙上时间（两个 updates
     文件的修改时间之差，含取数据、写文件和验证）和记录的更新耗时之和（update_and_observer_seconds），两种算法都拿最慢的 shared 副本比
     最快的 solo 副本，取大的那个作为变慢倍数。吞吐增益 = per_gpu / 变慢倍数，不低于 --min-gain（默认 1.5）才算快。
     不用中位数：慢的那份拖多久就算多久。测的是训练和验证，不含训练之后的评测。墙上时间用的是文件修改时间（系统时钟），
     测速期间不要改系统时间。打印的显存峰值是每步更新里记的（peak memory during updates），不含验证那一下。
   - 稳定性快照：solo1 在第 --stop-step 步之前写出的 validations/<步>/stability.json 逐个列一行（放大倍数，或量不出来的原因）。
     只是把“快照在这台机器上量得出来”提前确认一下，不参与判定。
5. 最后一行（退出码）：
   - `RESULT: PARALLEL OK -> use --per-gpu N`（0）：shared 副本都跑到了、逐位比对没有显示“并行改了数值”、吞吐增益够。
   - `RESULT: ONE JOB PER CARD -> use --per-gpu 1`（1）：shared 阶段有副本失败或超时、太慢，或 solo 之间一致而 shared 不一致。
   - `RESULT: TEST FAILED -> ...`（2）：solo 阶段就失败（这条命令本身跑不起来），有副本停不掉，或参数、文件不对。这时不要开任务文件，
     把输出和日志发回。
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
MARK = "PO_JEPA_PARALLEL_TEST"       # 每份副本的环境变量，值 = 副本目录的绝对路径；stop 靠它在 /proc 里认进程


class ToolError(Exception):
    """测速本身做不下去（参数、文件、solo 阶段失败）。"""


class Interrupted(Exception):
    pass


class StopRequest:
    """信号处理函数：只记数，不抛异常。主循环自己看 count（见 pause），所以 Popen、登记进程号、收尾都不会被异步打断。"""

    def __init__(self):
        self.count, self.name = 0, None

    def __call__(self, signum, frame):
        self.count += 1
        self.name = self.name or signal.Signals(signum).name

    def check(self):
        if self.count:
            raise Interrupted(self.name)


def pause(seconds, stop):
    """睡 seconds 秒，收到停止信号就提前回来（每 0.2 秒看一次；time.sleep 被不抛异常的信号处理函数打断后会接着睡）。"""
    deadline = time.monotonic()+seconds
    while not stop.count:
        left = deadline-time.monotonic()
        if left <= 0:
            return
        time.sleep(min(0.2, left))


def save_plan(plan):
    """先写同目录的临时文件再改名：任何时候被强杀，plan.json 要么是旧的完整版本，要么是新的完整版本。"""
    path = Path(plan["directory"])/"plan.json"
    temporary = path.with_name("plan.json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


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


def stop_groups(pids, grace=20.0, reap=(), hurry=lambda: False):
    """只停这几个进程组：先都发 SIGTERM，一起等 grace 秒，还在的再 SIGKILL，最多再等 60 秒。reap 里是 Popen.poll（给自己的子进程收尸）。
    hurry() 为真（收尾期间又来了停止信号）时不再等宽限，马上 SIGKILL。组已经不在时什么也不做；组一消失就返回，不白等。
    SIGKILL 之后等得久，是因为占着显存的进程被杀后内核还要释放显卡上的东西，这几秒里它在 /proc 里还不是僵尸；等得太短会把
    “正在退出”误报成“停不掉”。返回最后还活着的进程组（正常是空集）：调用的人要看这个返回值，不能默认“已经停了”。"""
    pids = list(pids)
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 60.0)):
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
                return set()
            if time.monotonic() >= deadline or (sig == signal.SIGTERM and hurry()):
                break
            time.sleep(0.1)
    return live_groups(pids)


def marked_groups(directory):
    """环境变量里带着这个测速目录标记的活进程，按进程组归并：{进程组号: 副本名}。不依赖 plan.json。
    读不到环境的进程（别的用户的、正在退出的）和僵尸跳过；自己所在的进程组不算。没有 /proc 时返回空。"""
    prefix = os.fsencode(f"{MARK}={directory}{os.sep}")
    groups = {}
    proc = Path("/proc")
    if not (proc/"self"/"stat").is_file():
        return groups
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry/"stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
            if len(fields) <= 2 or fields[0] == "Z":
                continue
            for item in (entry/"environ").read_bytes().split(b"\0"):
                if item.startswith(prefix):
                    groups[int(fields[2])] = os.fsdecode(item[len(prefix):])
                    break
        except (OSError, IndexError, ValueError):
            continue
    groups.pop(os.getpgrp(), None)
    return groups


def log_tail(path, lines=12):
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "".join(f"\n    | {line[:240]}" for line in text[-lines:])


def run_phase(plan, phase, directory, say, poll, grace, stop):
    """起这一阶段的副本，等所有副本写出第 stop_step 步，然后停掉。返回 None（成功）或失败说明；收到停止信号抛 Interrupted。
    不管怎么出来，都把自己起的进程组停掉；停不掉的记进 plan["unstopped"]（调用的人据此判 TEST FAILED）。"""
    copies = [c for c in plan["copies"] if c["phase"] == phase]
    procs, logs = {}, []
    started = time.monotonic()
    try:
        for copy in copies:
            stop.check()
            output = directory/copy["name"]
            log = (directory/f"{copy['name']}.log").open("wb")
            logs.append(log)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(copy["gpu"]), PYTHONUNBUFFERED="1", **{MARK: str(output)})
            proc = subprocess.Popen(with_output(plan["command"], output), cwd=plan["cwd"], env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            procs[copy["name"]] = proc
            copy["pid"] = proc.pid
            save_plan(plan)
        say(f"{phase}: started {len(copies)} copies ({', '.join(c['name']+' on gpu '+str(c['gpu']) for c in copies)})")
        deadline = started+plan["timeout_minutes"]*60
        next_progress = started+60
        while True:
            stop.check()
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
            pause(poll, stop)
    finally:
        seen = stop.count
        # 记下的进程组，加上按标记找到的（子进程自己另起了会话/进程组时，只杀记下的组杀不到它）。这时别的阶段没有副本在跑
        groups = {proc.pid for proc in procs.values()} | set(marked_groups(directory))
        left = stop_groups(groups, grace, [proc.poll for proc in procs.values()], hurry=lambda: stop.count > seen)
        for log in logs:
            log.close()
        if left:
            plan["unstopped"] = sorted(set(plan.get("unstopped", [])) | left)
            save_plan(plan)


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
    # 判定用的基准永远是 solo1：问的是“solo 之间一致吗、shared 和 solo 一致吗”。外部基准（--reference）只另外报一行，
    # 否则“solo 彼此一致、shared 变了、两边都和外部基准不同”会被当成“一卡一条也复现不了”而放过去（Codex STAB1-fix1 第 1 条）。
    reference, label = measured["solo1"]["values"], "solo1"
    values = sum(len(v) if isinstance(v, dict) else 1 for v in reference[1].values())*through
    different = {name: first_difference(m["values"], reference) for name, m in measured.items()}
    external = first_difference(reference, measure(plan["reference"], plan)["values"]) if plan["reference"] else None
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
            text += f" | peak memory during updates {m['peak_bytes']/2**30:.2f} GB"
        lines.append(text)
    solo_same = all(different[name] is None for name in solo)
    shared_same = all(different[name] is None for name in shared)
    if solo_same and shared_same and not failure:
        lines.append(f"identity: all {len(measured)} copies match {label} bit for bit in losses and gradient norms, "
                     f"updates 1-{through} ({values} values each)")
    elif not solo_same:
        lines.append("NOTE: the same command does not reproduce bit for bit even with one job per card. Please tell Jerry "
                     "(send this output). It does not block the run: the choice below is made on speed alone.")
    if plan["reference"]:
        lines.append(f"reference run: solo1 matches it bit for bit, updates 1-{through}" if external is None else
                     f"NOTE: solo1 differs from the reference run at update {external[0]} ({external[1]}): this machine does not "
                     "reproduce that run bit for bit. Please tell Jerry. It does not change the choice below.")
    lines += stability_lines(directory/"solo1", plan["stop_step"])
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


def stability_lines(root, stop_step):
    """solo1 已经写出的稳定性快照（validations/<步>/stability.json，只有开了稳定化的变体才写），每个一行。只读、不参与判定：
    为的是在正式开跑之前就看到“两个放大倍数在这台机器上量得出来”，量不出来时把原因带回来。"""
    folder = updates_dir(root)
    lines = []
    if folder is None:
        return lines
    # 按步数排（目录名第 10000 步起是五位数，按名字排会乱序；RESUME10K1 Codex P3）
    for path in sorted(folder.parent.glob("validations/*/stability.json"),
                       key=lambda p: (0, int(p.parent.name), "") if p.parent.name.isdigit() else (1, 0, p.parent.name)):
        if not path.parent.name.isdigit() or int(path.parent.name) > stop_step:
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            lines.append(f"stability snapshot at update {int(path.parent.name)}: unreadable ({type(error).__name__})")
            continue
        parts = []
        for key in ("power_gain", "jacobian_gain"):
            if isinstance(record.get(key), list):
                parts.append(f"{key} "+"/".join(f"{v:.3g}" for v in record[key]))
        if record.get("jacobian_gain_converged") is False:
            parts.append(f"jacobian_gain stopped at the step limit ({record.get('jacobian_gain_iterations')} steps)")
        parts += [f"{key}: {str(record[key])[:160]}" for key in ("error", "power_gain_error", "jacobian_gain_error") if record.get(key)]
        problem = any(record.get(key) for key in ("error", "power_gain_error", "jacobian_gain_error"))
        bounded = record.get("bounded_expansion")
        if isinstance(bounded, dict):     # BE：潜在增益对 e^{L_tot τ}、图谱单独一项、各项出错
            if isinstance(bounded.get("latent_gain"), list):
                parts.append("latent_gain "+"/".join(f"{v:.3g}" for v in bounded["latent_gain"])
                             + (" of bound "+"/".join(f"{v:.3g}" for v in bounded["latent_bound"]) if isinstance(bounded.get("latent_bound"), list) else "")
                             + f" ({bounded.get('latent_gain_stop_reason', '?')}, {bounded.get('latent_gain_iterations', '?')} steps)")
            if bounded.get("latent_bound_exceeded"):
                parts.append("LATENT GAIN EXCEEDS THE BOUND (should not happen: implementation or measurement error)")
            if bounded.get("graph_flagged"):
                parts.append("graph-only response "+"/".join(f"{v:.3g}" for v in bounded.get("graph_response", []))+" above 10%")
            errors = [key for key in bounded if key.endswith("_error")]
            parts += [f"bounded_expansion.{key}: {str(bounded[key])[:160]}" for key in errors]
            problem = problem or bool(errors)
            flagged = bool(bounded.get("latent_bound_exceeded")) or bool(bounded.get("graph_flagged"))
        else:
            flagged = False
        if isinstance(record.get("seconds"), (int, float)):
            parts.append(f"{record['seconds']:.1f} s")
        lines.append(("NOTE: " if problem or flagged else "")+f"stability snapshot at update {int(path.parent.name)}: "+"; ".join(parts)
                     + (". Part of the snapshot could not be measured; training is not affected. Please send this output." if problem
                        else ". Flagged above; training is not affected. Please send this output." if flagged else ""))
    return lines


def finish(plan, failure, say):
    lines, code = build_report(plan, failure)
    plan["failure"], plan["exit_code"] = failure, code
    directory = Path(plan["directory"])
    save_plan(plan)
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
    earlier = marked_groups(directory)
    if earlier:
        raise ToolError(f"copies of an earlier test in {directory} are still running (process groups {sorted(earlier)}): "
                        f"run `python tools/parallel_test.py stop --dir {directory}` first")
    directory.mkdir(parents=True, exist_ok=True)
    plan = make_plan(argv, directory, gpus, a.per_gpu, a)
    save_plan(plan)

    def unstopped():
        return sorted(set(plan.get("unstopped", [])) | set(marked_groups(directory)))
    # 三个信号都只记数（StopRequest）。SIGINT 也自己接：从脚本里后台起的进程会继承“忽略 SIGINT”，那样 Ctrl-C 就没人管副本了
    stop = StopRequest()
    previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        failure = None
        for phase in ("solo", "shared"):
            stop.check()
            problem = run_phase(plan, phase, directory, say, a.poll_seconds, a.grace_seconds, stop)
            if unstopped():    # 上一阶段的副本还占着卡：后面的测速和正式训练都会被它拖慢，不能当没事
                raise ToolError(f"could not stop process group(s) {unstopped()} of the {phase} phase. Stop them by hand "
                                f"(`python tools/parallel_test.py stop --dir {directory}`, then check nvidia-smi)")
            stop.check()
            if problem:
                failure = (phase, problem)
                break
        return finish(plan, failure, say)
    except Interrupted as error:
        left = unstopped()
        if left:
            say(f"interrupted ({error}): could NOT stop process group(s) {left}. Run "
                f"`python tools/parallel_test.py stop --dir {directory}` and check nvidia-smi. "
                "RESULT: TEST FAILED -> rerun the test with a new --dir")
        else:
            say(f"interrupted ({error}): the copies were stopped; {directory} is kept. "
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
    """上一次没能自己收尾时用（工具被 kill -9、机器上的终端断了）。两条线索都用：
    1. 环境变量标记（marked_groups）：副本和它的子进程都带着，不依赖 plan.json，进程号没来得及记上也找得到；
    2. plan.json 里记的进程组号：只有那个组里确实还有命令行带这份副本目录的进程才动（进程号可能已经被别的程序复用）。
    停完再按两条线索核对一遍，还有活的就报 TEST FAILED。"""
    directory = a.dir.resolve()
    groups = dict(marked_groups(directory))
    try:
        plan = json.loads((a.dir/"plan.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        plan = None
        say(f"plan.json is missing or unreadable ({type(error).__name__}): going by the environment marker only")
    if plan:
        groups.update({pgid: name for pgid, name in marked_groups(Path(plan["directory"])).items() if pgid not in groups})
        for copy in plan["copies"]:
            pid = copy.get("pid")
            if pid is None or pid in groups or pid not in live_groups([pid]):
                continue
            if not group_members(pid, str(Path(plan["directory"])/copy["name"])):
                say(f"{copy['name']}: process group {pid} now belongs to something else, left alone")
                continue
            groups[pid] = copy["name"]
    for pid, name in sorted(groups.items(), key=lambda item: (item[1], item[0])):
        say(f"{Path(name).name}: stopping process group {pid}")
    left = stop_groups(list(groups), a.grace_seconds) | set(marked_groups(directory))
    if left:
        say(f"could not stop process group(s) {sorted(left)}: stop them by hand (kill -9 -<number>) and check nvidia-smi")
        say("RESULT: TEST FAILED -> leftovers are still running")
        return FAILED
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

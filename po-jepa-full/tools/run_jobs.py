"""在一台多卡机器上自动跑完 make_addon_jobs.py 生成的任务列表（仿真补跑，在 full-model/po-jepa-full 里运行）。

  python tools/run_jobs.py jobs-addon-pilot.txt --gpus 0,1
  python tools/run_jobs.py jobs-addon-full.txt  --gpus 0,1
  python tools/run_jobs.py jobs-addon-variants.txt --gpus 0,1

- 按 “# =====” 分段：一段里的命令分给各张卡同时跑（每张卡同一时间只跑一条），整段完成后才开始下一段。
- 每条命令的输出存到 --logs 下（默认 ../../logs-addon/<任务文件名>/），完成的命令留一个 .done 标记。
- **断了（关机、断电、Ctrl-C、某条报错）直接重新运行同一条命令即可**：
  已完成的跳过；编码会跳过已完成的轨迹；训练任务（run.py run）自动改成从原目录续训（resume，输出到 原目录-resumeN）；
  其他 run.py 任务（calibrate-addon / check-addon / transfer / d4 / spectral-gap 等）把半截的输出目录改名为 原目录.brokenN 后重跑。
  后面段里用 --training-run / --job 指向的训练目录，如果是靠续训完成的，会自动换成续训的新目录。
- 某段有命令失败：同段其他命令照常跑完，然后停下，不进入下一段，并列出失败命令的日志。重新运行会再试失败的那几条。
  例外（2026-11-30）：失败的全是**训练**（run.py run，训练循环在 <输出>/run/job/training/<条件>/ 里留下了 FAILED.json）时不停，
  接着跑后面的段；后面段里用 --training-run / --job / --limit-run 读这些训练的命令标成“跳过”，其余照跑。最后退出码仍是 1，
  并列出失败和跳过的命令。训练已完成、只是训练后的评测失败，不算这种情形（照旧停，读它的命令也不拦）。
  --strict 恢复“任何失败都停”；--keep-going 则任何失败都接着跑后面的段。
- 汇总命令（tools/summarize_*.py）缺结果时也会正常退出，所以只有任务文件里其他命令全部完成后才给它留完成标记；
  在那之前每次运行都重新汇总，补跑成功的训练下次就会进汇总。
- 训练发散（损失、梯度或参数非有限）和“一致性太弱”是确定性的：同一条命令重跑会在同一步再失败。重新运行时这类训练不再自动续训，
  直接标成失败。--retry-failed 只是放开这道拦截、照旧改成续训再试一次：续训要求代码（MANIFEST）和预登记与原来完全相同，
  所以它不能用来“改了代码后重试”；改了代码要重训，请换新的输出目录生成任务，旧的失败目录留作记录。
- 一张卡同时跑几条：--per-gpu 3（等于把每个卡号写 3 遍，--gpus 0,0,0,1,1,1）。小模型（PO-JEPA、Transformer、缩小版基线）每条只用
  2–3 GB 显存，可以并行；官方规模的 vjepa2_ac 不要并行。
- 每段结束后在日志目录写一份 summary.json（各命令的状态：done / failed / blocked）。
- --stop-if-blocked：某段有命令被跳过（blocked）就在该段结束后停下（数据量对照用：前置的 2000 条训练失败时不接着训练）。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shlex
import subprocess
import sys
import threading
import time


def parse_sections(path):
    sections, current = [], None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        m = re.match(r"#\s*=====\s*(\S+)\s*(.*?)\s*=*$", line)
        if m:
            current = dict(name=m.group(1), title=m.group(2), commands=[])
            sections.append(current)
        elif line and not line.startswith("#"):
            if current is None:
                current = dict(name="0", title="", commands=[])
                sections.append(current)
            current["commands"].append(line)
    return [s for s in sections if s["commands"]]


def option(argv, name):
    return argv[argv.index(name)+1] if name in argv else None


def option_slots(argv, name):
    """参数 name 每次出现的 (值的位置, 值)。--training-run 可以写几次（encode_v7.py reuse，DATA8K1-fix2，Codex DATA8K1-fix1 第 3 条）。"""
    return [(i+1, argv[i+1]) for i, item in enumerate(argv[:-1]) if item == name]


def set_option(argv, name, value):
    argv = list(argv)
    if name in argv:
        argv[argv.index(name)+1] = value
    else:
        argv += [name, value]
    return argv


def complete(path):
    path = Path(path)
    return any((path/sub/"COMPLETE.json").exists() for sub in ("", "run/job", "job", "run"))


def has_job(path):
    path = Path(path)
    return any((path/sub/"job.json").exists() for sub in ("", "run/job", "job"))


def attempts(path):
    """原目录和它的续训目录（原目录-resume1、-resume2…），按先后排列。"""
    path = Path(path)
    found = [path] if path.exists() else []
    k = 1
    while Path(f"{path}-resume{k}").exists():
        found.append(Path(f"{path}-resume{k}")); k += 1
    return found


def finished_attempt(path):
    for p in attempts(path):
        if complete(p):
            return p
    return None


def aside(path):
    k = 1
    while Path(f"{path}.broken{k}").exists():
        k += 1
    Path(path).rename(f"{path}.broken{k}")
    return f"{path}.broken{k}"


JOB_PLACES = ("", "run", "run/job", "job")      # 任务目录相对 --output 的几种位置（和 complete()、has_job() 一致）
# 训练步里“算出来的数不是有限值”的报错原文片段：torch 的 clip_grad_norm_（non-finite）；training.py / comparison.py /
# ac_training.py / addon/conditions.py / baselines.py（nonfinite、must be finite before backward）；losses.py 对算出的
# 损失量的检查（must remain finite、must produce finite）。不匹配泛泛的 "finite"：输入校验的报错也有这个词。
# tools/run_status.py 的 DIVERGED_MARKS 必须和这里的前五项相同（tests/test_run_status.py 核对）。
DIVERGED_MARKS = ("non-finite", "nonfinite", "must be finite before backward", "must remain finite", "must produce finite")
DETERMINISTIC_MARKS = DIVERGED_MARKS + ("gradient missing", "negative validation future distance",   # ACTS1-fix2：从“missing or
                                        # nonfinite”“nonfinite/negative”拆出来的结构性失败，照旧不自动续训
                                        "一致性太弱",      # ConsistencyTooWeak 的报错文本
                                        "读入读出互逆精度失效")   # INV-fix1：comparison.INVERSE_LOST_MARK（同一组参数续训会在同一点再失败）


def training_failure(path):
    """训练循环在训练输出目录（--output 指向的那一层）里留下的失败记录；没有返回 None。

    只认 <输出>/{.,run,run/job,job}/training/<条件>/FAILED.json（comparison.run_prepared_condition 写的），
    而且那个条件目录里没有 COMPLETE.json。任务入口或评测阶段写在外层的 FAILED.json 不算：
    训练本身可能已经完成、可以被只评测的命令读（Codex RUN1 第 1 条）。
    返回 dict(path, step, error_type, error, deterministic)。
    """
    path = Path(path)
    found = []
    for sub in JOB_PLACES:
        base = path/sub if sub else path
        found += sorted(item for item in base.glob("training/*/FAILED.json") if not (item.parent/"COMPLETE.json").exists())
    for item in found:
        try:
            record = json.loads(item.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        if not isinstance(record, dict):
            record = {}
        error = str(record.get("error", record.get("message", "")))
        kind = str(record.get("error_type", ""))
        deterministic = kind == "ConsistencyTooWeak" or any(mark in error for mark in DETERMINISTIC_MARKS)
        return dict(path=item, step=record.get("completed_updates"), error_type=kind, error=error, deterministic=deterministic)
    return None


def describe_failure(failure):
    where = f"第 {failure['step']} 步" if failure["step"] is not None else "开始训练前"
    text = failure["error"].splitlines()[0][:120] if failure["error"] else failure["error_type"] or "FAILED.json"
    return f"{where}失败：{text}"


def is_summary(cmd):
    """汇总命令：tools/summarize_*.py。缺结果时也正常退出，所以完成标记另有规则（见 run_section）。"""
    return any(re.fullmatch(r"summarize_\w+\.py", Path(part).name) for part in shlex.split(cmd)[:3])


def is_training(cmd):
    argv = shlex.split(cmd)
    return len(argv) > 2 and argv[1] == "run.py" and argv[2] in ("run", "resume")


def blocked(cmd, workdir, retry_failed=False):
    """这条命令现在不该跑的原因；可以跑返回 None。

    1. 训练本身：最近一次尝试留下确定性失败（发散、一致性太弱），重跑只会在同一步再失败。
    2. 读某条训练的命令（--training-run / --job / --limit-run）：那条训练没有任何一次完成，而且训练循环留下了 FAILED.json。
       没有这种记录的情形（目录不存在、布局不认识、训练完成但评测失败）照旧让命令自己跑、由读取器自己核对。
    """
    argv = shlex.split(cmd)
    for name in ("--training-run", "--job", "--limit-run"):
        for _, target in option_slots(argv, name):     # 每一次出现都查（Codex DATA8K1-fix1 第 3 条）
            if target and not complete(workdir/target) and finished_attempt(workdir/target) is None:
                tried = attempts(workdir/target)
                failure = training_failure(tried[-1]) if tried else None
                if failure is not None:
                    return f"{name} 指向的训练没有完成（{os.path.relpath(tried[-1], workdir)} {describe_failure(failure)}）"
    out = option(argv, "--output")
    if is_training(cmd) and argv[2] == "run" and out and not retry_failed and finished_attempt(workdir/out) is None:
        tried = attempts(workdir/out)
        failure = training_failure(tried[-1]) if tried else None
        if failure is not None and failure["deterministic"]:
            return (f"上次{describe_failure(failure)}（确定性失败，重跑会在同一步再失败；"
                    f"要重试加 --retry-failed），目录 {os.path.relpath(tried[-1], workdir)}")
    return None


def training_failed(cmd, workdir):
    """任务文件里的这条命令是不是“训练，没有一次完成，且留下了 FAILED.json”（这种失败不挡后面的段）。"""
    argv = shlex.split(cmd)
    out = option(argv, "--output")
    if not is_training(cmd) or not out:
        return False
    tried = attempts(workdir/out)
    return bool(tried) and finished_attempt(workdir/out) is None and training_failure(tried[-1]) is not None


def prepare(cmd, workdir):
    """把一条命令改写成“可以接着跑”的形式；返回 (要执行的命令, 说明) 或 (None, 说明) 表示已经完成。"""
    argv = shlex.split(cmd)
    notes = []
    for name in ("--training-run", "--job", "--limit-run"):   # 后面段指向的训练目录：换成实际完成的那一次（每一次出现）
        for slot, target in option_slots(argv, name):
            if target and not complete(workdir/target):
                done = finished_attempt(workdir/target)
                if done is not None:
                    argv = list(argv); argv[slot] = os.path.relpath(done, workdir)
                    notes.append(f"{name} 改用 {os.path.relpath(done, workdir)}")
    script = argv[1] if len(argv) > 1 else ""
    sub = argv[2] if len(argv) > 2 else ""
    out = option(argv, "--output")
    if script == "run.py" and out and (workdir/out).exists():
        out_path = workdir/out
        if sub == "run":
            done = finished_attempt(out_path)
            if done is not None:
                return None, f"已完成（{os.path.relpath(done, workdir)}）"
            tried = [p for p in attempts(out_path) if has_job(p)]
            if tried and option(argv, "--condition") == "identity":
                # LSCORE-fix1（Codex LSCORE1 F2）：identity 不训练，没有可续的状态；中断后在新目录从头再评一次（命令仍是 run，
                # 不带 --resume-from；档位下入口只收 run），旧目录原样留作证据
                k = len(attempts(out_path))
                argv = set_option(argv, "--output", f"{out}-resume{k}")
                notes.append(f"identity 上次没跑完，在 {out}-resume{k} 重新评测（不训练，不续）")
            elif tried:
                source = tried[-1]
                k = len(attempts(out_path))
                argv[2] = "resume"
                argv = set_option(argv, "--resume-from", os.path.relpath(source, workdir))
                argv = set_option(argv, "--output", f"{out}-resume{k}")
                notes.append(f"上次中断，从 {os.path.relpath(source, workdir)} 续训，输出到 {out}-resume{k}")
            else:
                notes.append(f"上次中断在开始训练之前，旧目录改名为 {os.path.relpath(aside(out_path), workdir)}")
        elif sub in ("calibrate", "calibrate-addon", "check", "check-addon", "transfer", "evaluate", "d4", "spectral-gap", "equal-step"):
            if complete(out_path):
                return None, "已完成"
            notes.append(f"上次没跑完，旧目录改名为 {os.path.relpath(aside(out_path), workdir)}")
    return shlex.join(argv), "；".join(notes)


def priority(cmd):
    """长任务先跑，两张卡的总时间更短。"""
    if "--condition vjepa2_ac " in cmd + " ":
        return 0
    if ("--condition po_jepa" in cmd or "--condition matched_transformer" in cmd or "--condition vjepa2_ac_small" in cmd
            or "--condition dino_wm_small" in cmd or "--condition jepa_wm_small" in cmd     # 2026-11-25：参数匹配的 DINO-WM、JEPA-WM
            or "--condition painter_only" in cmd):   # AUDIT1 #7：只有画图部分的训练臂
        return 1
    if "--condition transformer_consistency" in cmd or "--condition fixed_fourier" in cmd:   # 07 §2.8；两个单项消融已含在 po_jepa 里
        return 1
    return 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs", type=Path, help="make_addon_jobs.py 生成的任务文件")
    p.add_argument("--gpus", default="0,1", help="用哪几张卡，逗号分隔（默认 0,1）；同一个卡号写几遍就在那张卡上同时跑几条")
    p.add_argument("--per-gpu", type=int, default=1, help="每张卡同时跑几条（默认 1）；等于把 --gpus 里每个卡号重复这么多遍")
    p.add_argument("--logs", type=Path, help="日志目录（默认 ../../logs-addon/<任务文件名>）")
    p.add_argument("--only", help="只跑这些段，逗号分隔（例如 A,B）")
    p.add_argument("--dry-run", action="store_true", help="只列出将要执行的命令")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true", help="任何命令失败都在该段结束后停下（2026-11-30 之前的行为）")
    mode.add_argument("--keep-going", action="store_true", help="任何命令失败都接着跑后面的段（默认只有训练失败才接着跑）")
    p.add_argument("--stop-if-blocked", action="store_true",
                   help="某段有命令因为它读的训练失败而被跳过（blocked）时，该段结束后停下，不进入下一段（DATA8K1-fix4，"
                        "Codex DATA8K1-fix3 第 1 条：数据量对照的前置训练失败时不要接着训练）；默认照旧接着跑")
    p.add_argument("--retry-failed", action="store_true",
                   help="确定性失败（发散、一致性太弱）的训练也照旧改成续训再试一次（默认不试）；续训要求代码和预登记不变，改了代码请换输出目录重训")
    a = p.parse_args()
    workdir = Path.cwd()
    if not (workdir/"run.py").exists():
        raise SystemExit("请在 full-model/po-jepa-full 目录里运行")
    if a.per_gpu < 1:
        raise SystemExit("--per-gpu 要是正整数")
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip() for _ in range(a.per_gpu)]
    logs = a.logs or workdir.parent.parent/"logs-addon"/a.jobs.stem
    logs.mkdir(parents=True, exist_ok=True)
    lock = logs/"RUNNING.pid"
    if lock.exists() and not a.dry_run:
        try:
            os.kill(int(lock.read_text()), 0)
            raise SystemExit(f"另一个 run_jobs.py 正在用 {logs}（进程 {lock.read_text()}）")
        except (ProcessLookupError, ValueError):
            pass
    if not a.dry_run:
        lock.write_text(str(os.getpid()))
    sections = parse_sections(a.jobs)
    only = set(a.only.split(",")) if a.only else None
    records = []
    others = [it["done"] for section in sections for it in section_items(section, logs) if not is_summary(it["cmd"])]
    try:
        for section in sections:
            if only and section["name"] not in only:
                continue
            ok = run_section(section, gpus, logs, workdir, a.dry_run, a.retry_failed, records, others)
            if not a.dry_run:
                write_summary(logs, a.jobs, records)
            skipped = [r for r in records if r["section"] == section["name"] and r["status"] == "blocked"]
            if a.stop_if_blocked and skipped:
                print(f"\n第 {section['name']} 段有 {len(skipped)} 条命令因为它读的训练没有完成而被跳过（--stop-if-blocked），"
                      f"已停下（没有进入下一段）。", flush=True)
                report(records)
                return 1
            if ok:
                continue
            bad = [r for r in records if r["section"] == section["name"] and r["status"] == "failed"]
            carry_on = not a.strict and (a.keep_going or all(r["training_failure"] for r in bad))
            if not carry_on:
                print(f"\n第 {section['name']} 段有任务失败，已停下（没有进入下一段）。看上面列出的日志；"
                      f"修好后重新运行同一条命令会接着跑。", flush=True)
                report(records)
                return 1
            print(f"\n第 {section['name']} 段有 {len(bad)} 条命令失败，接着跑后面的段；读失败训练的命令会标成跳过。", flush=True)
        failed = report(records)
        if failed:
            return 1
        print("\n全部完成。", flush=True)
        return 0
    finally:
        if not a.dry_run and lock.exists() and lock.read_text() == str(os.getpid()):
            lock.unlink()


def report(records):
    """结尾列出失败和跳过的命令；返回它们的条数。"""
    bad = [r for r in records if r["status"] in ("failed", "blocked")]
    if bad:
        print(f"\n没有完成的命令共 {len(bad)} 条（失败 {sum(r['status'] == 'failed' for r in bad)}，"
              f"跳过 {sum(r['status'] == 'blocked' for r in bad)}）：", flush=True)
        for r in bad:
            print(f"  [{r['key']}] {'失败' if r['status'] == 'failed' else '跳过'}：{r['note'] or r['log']}", flush=True)
    return len(bad)


def write_summary(logs, jobs, records):
    """各命令的状态，供 tools/run_status.py 和回传的人看；写临时文件再替换，中途断电不会留半个文件。"""
    path = Path(logs)/"summary.json"
    temp = path.with_name(path.name+f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(dict(jobs=str(jobs), written=time.strftime("%Y-%m-%d %H:%M:%S"), commands=records),
                               ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, path)


def section_items(section, logs):
    items = []
    for i, cmd in enumerate(section["commands"]):
        key = f"{section['name']}-{i:03d}"
        tag = hashlib.sha256(cmd.encode()).hexdigest()[:12]
        items.append(dict(key=key, cmd=cmd, done=logs/f"{key}.{tag}.done", log=logs/f"{key}.log"))
    return items


def run_section(section, gpus, logs, workdir, dry_run, retry_failed=False, records=None, others=()):
    """others：任务文件里所有非汇总命令的完成标记。汇总命令成功后，只有这些标记都在才留自己的完成标记。"""
    records = [] if records is None else records
    items = section_items(section, logs)
    todo = [it for it in items if not it["done"].exists()]
    print(f"\n===== {section['name']} {section['title']}：共 {len(items)} 条，已完成 {len(items)-len(todo)} 条，"
          f"待跑 {len(todo)} 条（{len(set(gpus))} 张卡，同时 {len(gpus)} 条）", flush=True)
    if dry_run:
        for it in todo:
            reason = blocked(it["cmd"], workdir, retry_failed)
            print(f"  [{it['key']}] {'（会跳过：'+reason+'）' if reason else ''}{it['cmd']}")
        return True
    lock = threading.Lock()

    def record(it, status, note="", minutes=None, training_failure=False):
        with lock:
            records.append(dict(section=section["name"], key=it["key"], status=status, note=note, minutes=minutes,
                                training_failure=training_failure, log=str(it["log"]), command=it["cmd"]))

    for it in items:
        if it["done"].exists():
            record(it, "done")
    q = queue.Queue()
    for it in sorted(todo, key=lambda it: priority(it["cmd"])):
        q.put(it)

    def worker(slot, gpu):
        label = gpu if gpus.count(gpu) == 1 else f"{gpu}#{slot}"
        while True:
            try:
                it = q.get_nowait()
            except queue.Empty:
                return
            with lock:
                reason = blocked(it["cmd"], workdir, retry_failed)
                cmd, note = (None, reason) if reason else prepare(it["cmd"], workdir)
            if reason:
                # 训练自己的确定性失败算“失败”（这条命令没有结果），读它的命令算“跳过”
                own = is_training(it["cmd"])
                record(it, "failed" if own else "blocked", reason, training_failure=own)
                print(f"  [{it['key']}] {'不重试' if own else '跳过'}：{reason}", flush=True)
                continue
            if cmd is None:
                it["done"].write_text(it["cmd"]+"\n"+note+"\n")
                record(it, "done", note)
                print(f"  [{it['key']}] 跳过：{note}", flush=True)
                continue
            start = time.time()
            print(f"  [{it['key']}] 卡 {label} 开始{('（'+note+'）') if note else ''}：{cmd}", flush=True)
            with open(it["log"], "a", encoding="utf-8") as log:
                log.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} 卡 {label}\n### {cmd}\n" + (f"### {note}\n" if note else ""))
                log.flush()
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
                code = subprocess.call(cmd, shell=True, cwd=workdir, env=env, stdout=log, stderr=subprocess.STDOUT)
            minutes = (time.time()-start)/60
            if code == 0:
                final = not is_summary(it["cmd"]) or all(Path(marker).exists() for marker in others)
                if final:
                    it["done"].write_text(it["cmd"]+"\n"+cmd+"\n")
                else:
                    note = (note+"；" if note else "")+"汇总已写，但任务文件里还有命令没完成，下次运行会重新汇总"
                record(it, "done", note, minutes)
                print(f"  [{it['key']}] 卡 {label} 完成，{minutes:.0f} 分钟"+("" if final else "（还有命令没完成，下次运行会重新汇总）"),
                      flush=True)
            else:
                with lock:
                    trained = training_failed(it["cmd"], workdir)
                    failure = training_failure(attempts(workdir/option(shlex.split(it["cmd"]), "--output"))[-1]) if trained else None
                detail = f"退出码 {code}" + (f"，{describe_failure(failure)}" if failure else "")
                record(it, "failed", detail, minutes, training_failure=trained)
                print(f"  [{it['key']}] 卡 {label} 失败（{detail}，{minutes:.0f} 分钟），日志 {it['log']}", flush=True)

    threads = [threading.Thread(target=worker, args=(slot, g)) for slot, g in enumerate(gpus)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    mine = [r for r in records if r["section"] == section["name"] and r["status"] == "failed"]
    for r in mine:
        print(f"  失败：[{r['key']}] {r['command']}\n        日志：{r['log']}", flush=True)
    return not mine


if __name__ == "__main__":
    sys.exit(main())

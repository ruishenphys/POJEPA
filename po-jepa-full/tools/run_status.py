"""训练进度小表（只读，只用标准库，Python >= 3.9）：扫结果目录里的训练，写一张几 KB 的 Markdown 表，可以在训练中途发回。

  python tools/run_status.py ../../results-small-validation/c3
  python tools/run_status.py ../../results-v8/full --output status.md --json status.json
  python tools/run_status.py ../../results-small-validation/c3 --trace          # 另加没完成的训练最后一段的逐步记录

- 只读 run.py run / resume 写下的文件：<训练目录>/updates/NNNN.json（每步的损失、裁剪前梯度范数、耗时、显存）、
  validations/selection-NNNN.json（验证值）、COMPLETE.json、FAILED.json、report.json。不导入 po_jepa、不用 GPU、不改任何文件，
  训练正在写的时候也可以跑（读到半个文件就跳过那一个）。
- 状态：完成 / 早停 / 发散（损失、梯度或参数非有限）/ 一致性太弱（早期检查拦下）/ 失败（其他报错）/ 未结束（正在跑或被中断，两者从文件上分不出来）。
- “已完成步数”是最后一个读得出来的 updates 记录的步数；训练正在写下一步时，它可能比真实进度少一步。
- 默认只读、不写任何文件；--output、--json 会在你指定的路径写报告。
- “最好验证”是到目前为止验证值（future_jepa_distance 的均值，越小越好）最小的那一步，和训练选检查点的规则相同（严格更小才换）。
- 这张表只是给人看进度和发散苗头用的，不是评测结果；正式数字仍以 report.json 和汇总工具为准。
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

# 和 tools/run_jobs.py 的 DIVERGED_MARKS 相同（两个工具都要能单独拷走用，所以各写一份；tests/test_run_status.py 核对）
DIVERGED_MARKS = ("non-finite", "nonfinite", "must be finite before backward", "must remain finite", "must produce finite")
RECENT = 20          # 每步耗时、显存看最近这么多步
TRACE_SPAN = 1000    # --trace：没完成的训练最后这么多步
TRACE_EVERY = 100
TRACE_TAIL = 5
NOTE_CHARS = 80      # 表里的报错只留第一行的前这么多字


def read(path):
    """读一个 JSON；文件不在、正在写、不是对象都返回 None。"""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def find_trainings(roots):
    """roots 下所有同时有 updates/ 和 validations/ 两个子目录的目录（就是一个条件的训练目录），按路径排序。"""
    found = set()
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(root)
        for folder, dirs, _ in os.walk(root):
            dirs.sort()
            if "updates" in dirs and "validations" in dirs:
                found.add(Path(folder))
                dirs[:] = []          # 训练目录里面不用再往下找（updates/ 里有上万个文件）
    return sorted(found)


def numbered(folder, prefix=""):
    """folder 里名字是 <prefix><整数>.json 的文件：{整数: 路径}。"""
    out = {}
    try:
        names = os.listdir(folder)
    except OSError:
        return out
    for name in names:
        stem = name[len(prefix):-5] if name.startswith(prefix) and name.endswith(".json") else ""
        if stem.isdigit():
            out[int(stem)] = Path(folder)/name
    return out


def classify(folder):
    """(状态, 说明)。"""
    failed = read(folder/"FAILED.json")
    if failed is not None or (folder/"FAILED.json").exists():
        failed = failed or {}
        error = str(failed.get("error", ""))
        first = error.splitlines()[0][:NOTE_CHARS] if error else str(failed.get("error_type", ""))
        if failed.get("error_type") == "ConsistencyTooWeak" or "一致性太弱" in error:
            return "一致性太弱", first
        if any(mark in error for mark in DIVERGED_MARKS):
            return "发散", first
        return "失败", first
    if (folder/"COMPLETE.json").exists():
        report = read(folder/"report.json") or {}
        stopping = report.get("early_stopping") or {}
        return ("早停" if stopping.get("stopped_early") else "完成"), ""
    return "未结束", ""


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def update_row(step, record):
    losses = record.get("losses") if isinstance(record.get("losses"), dict) else {}
    memory = record.get("gpu_memory") if isinstance(record.get("gpu_memory"), dict) else {}
    return dict(step=step, grad_norm=number(record.get("grad_norm_before_clip")), total=number(losses.get("total")),
                jepa=number(losses.get("jepa")), time=number(losses.get("time")), space=number(losses.get("space")),
                seconds=number(record.get("update_and_observer_seconds")), peak_bytes=number(memory.get("peak_allocated")),
                learning_rate=number(record.get("learning_rate")))


def describe(folder, trace=False):
    """一条训练的状态（纯数据，可写进 JSON）。"""
    folder = Path(folder)
    state, note = classify(folder)
    updates = numbered(folder/"updates")
    steps = sorted(updates)
    rows = []
    for step in reversed(steps[-RECENT:]):       # 最后一个文件可能正在写，读不出来就往前找
        record = read(updates[step])
        if record is not None:
            rows.append(update_row(step, record))
    rows.reverse()
    last = rows[-1] if rows else None
    seconds = [r["seconds"] for r in rows if r["seconds"] is not None]
    peaks = [r["peak_bytes"] for r in rows if r["peak_bytes"] is not None]
    best, validations = None, 0
    for step, path in sorted(numbered(folder/"validations", "selection-").items()):
        record = read(path)
        mean = number(record.get("mean")) if record else None
        if mean is None:
            continue
        validations += 1
        if best is None or mean < best["mean"]:      # 严格更小才换，和 comparison._selection 一致
            best = dict(step=step, mean=mean)
    out = dict(path=folder.as_posix(), condition=folder.name, state=state, note=note,
               completed_updates=last["step"] if last else 0, validations=validations, best=best, last=last,
               seconds_per_update=statistics.mean(seconds) if seconds else None,
               peak_gb=max(peaks)/1e9 if peaks else None)
    if trace and state not in ("完成", "早停") and last:
        end = last["step"]
        steps = [s for s in steps if s <= end]
        wanted = {s for s in steps if s > end-TRACE_SPAN and s % TRACE_EVERY == 0} | set(steps[-TRACE_TAIL:])
        out["trace"] = [update_row(s, r) for s in sorted(wanted) for r in [read(updates[s])] if r is not None]
    return out


def short(value, digits=3):
    if value is None:
        return "–"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}g}"


def common_prefix(paths):
    parts = [Path(p).parts for p in paths]
    if not parts:
        return 0
    n = 0
    while all(len(p) > n+1 for p in parts) and len({p[n] for p in parts}) == 1:
        n += 1
    return n


def markdown(runs, roots):
    skip = common_prefix([r["path"] for r in runs])
    def name(r):
        parts = list(Path(r["path"]).parts[skip:])
        tail = ["run", "job", "training", r["condition"]]      # 每条训练都一样的后缀不占表宽
        if parts[-4:] == tail and len(parts) > 4:
            parts = parts[:-4]
        return "/".join(parts) or r["path"]

    counts = {}
    for r in runs:
        counts[r["state"]] = counts.get(r["state"], 0)+1
    lines = [f"# 训练状态（{time.strftime('%Y-%m-%d %H:%M')}）", "",
             "目录：" + "、".join(f"`{Path(root).as_posix()}`" for root in roots), "",
             f"共 {len(runs)} 条训练：" + ("，".join(f"{k} {v}" for k, v in sorted(counts.items())) or "无"), "",
             "| 训练 | 状态 | 已完成步数 | 最好验证（步 / 值） | 最后一步：裁剪前梯度范数 | 损失 total / jepa / time | 秒/步 | 峰值显存 GB | 说明 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        last, best = r["last"] or {}, r["best"]
        lines.append("| " + " | ".join([
            f"`{name(r)}`", r["state"], str(r["completed_updates"]),
            f"{best['step']} / {short(best['mean'], 4)}" if best else "–",
            short(last.get("grad_norm")),
            " / ".join(short(last.get(k)) for k in ("total", "jepa", "time")),
            short(r["seconds_per_update"]), short(r["peak_gb"]), r["note"].replace("|", "\\|")]) + " |")
    for r in runs:
        if r.get("trace"):
            lines += ["", f"## `{name(r)}`（{r['state']}，到第 {r['completed_updates']} 步）", "",
                      "| 步 | 裁剪前梯度范数 | jepa | time | space | total |", "|---|---|---|---|---|---|"]
            lines += ["| " + " | ".join([str(t["step"])] + [short(t[k]) for k in ("grad_norm", "jepa", "time", "space", "total")]) + " |"
                      for t in r["trace"]]
    return "\n".join(lines)+"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+", type=Path, help="结果目录（可以写几个），会往下找所有训练目录")
    p.add_argument("--output", type=Path, help="把 Markdown 表写到这个文件（默认打印到屏幕）")
    p.add_argument("--json", type=Path, help="同样的内容另存一份 JSON")
    p.add_argument("--trace", action="store_true",
                   help=f"没完成的训练另列最后 {TRACE_SPAN} 步里每 {TRACE_EVERY} 步和最后 {TRACE_TAIL} 步的逐步记录")
    a = p.parse_args(argv)
    runs = [describe(folder, a.trace) for folder in find_trainings(a.roots)]
    text = markdown(runs, a.roots)
    if a.output:
        a.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if a.json:
        a.json.write_text(json.dumps(dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), runs=runs), ensure_ascii=False, indent=1),
                          encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""并行测速报告（只读，只用标准库，Python >= 3.9）：同一条训练命令的几份并行副本，和原来独占一张卡跑的那一次比。

  python tools/parallel_test_report.py <原训练的任务目录> <副本目录> [<副本目录> ...]

- 每份副本一行：第 200、500 步的损失和梯度范数是否和原训练逐位相同（IDENTICAL / DIFFERENT），第 200–499 步每步耗时的中位数，
  以及它是原训练同一段的多少倍。
- 最后一行 `RESULT: PARALLEL OK`：所有副本都逐位相同，而且每步耗时都不超过原训练的 --max-slowdown 倍（默认 2：一张卡 3 条时
  每小时完成的工作量至少是一卡一条的 1.5 倍）。否则 `RESULT: ONE JOB PER CARD`。退出码 0 / 1；缺文件时报错，退出码 2。
- 只读 run.py run 写下的 `updates/NNNN.json`（在给的目录下面任意深度找，必须恰好一个 updates 目录）；不导入 po_jepa、不用 GPU、
  不改任何文件。副本要跑到第 500 步以后再停（任务说明里等到 0520.json 出现）。
- 比的是 losses、grad_norm_before_clip、grad_max_abs：JSON 里的浮点数是 repr 写的，读回来相等就是逐位相等。
"""
import argparse
import json
from pathlib import Path
import statistics
import sys

KEYS = ("losses", "grad_norm_before_clip", "grad_max_abs")
COMPARE_STEPS = (200, 500)
TIMED_STEPS = range(200, 500)


def updates_dir(root):
    found = sorted({p.parent for p in Path(root).glob("**/updates/0001.json")})
    if len(found) != 1:
        raise FileNotFoundError(f"{root}: 要恰好一个 updates 目录，找到 {len(found)} 个")
    return found[0]


def update(directory, step):
    path = directory/f"{step:04d}.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺 {path}（副本要跑过第 {max(COMPARE_STEPS)} 步再停）")
    return json.loads(path.read_text(encoding="utf-8"))


def seconds(directory):
    return statistics.median(update(directory, step)["update_and_observer_seconds"] for step in TIMED_STEPS)


def report(reference, copies, max_slowdown=2.0):
    """返回 (逐行文字, 是否 PARALLEL OK)。"""
    ref = updates_dir(reference)
    wanted = {step: {k: update(ref, step)[k] for k in KEYS} for step in COMPARE_STEPS}
    base = seconds(ref)
    lines, ok = [], True
    for copy in copies:
        directory = updates_dir(copy)
        same = [{k: update(directory, step)[k] for k in KEYS} == wanted[step] for step in COMPARE_STEPS]
        mine = seconds(directory)
        ok = ok and all(same) and mine <= max_slowdown*base
        lines.append(f"{Path(copy).name}: " + ", ".join(f"step {step} {'IDENTICAL' if s else 'DIFFERENT'}"
                                                        for step, s in zip(COMPARE_STEPS, same))
                     + f", {mine:.2f} s/update = {mine/base:.2f} x the original ({base:.2f} s/update)")
    lines.append("RESULT: " + ("PARALLEL OK (3 jobs per card)" if ok else "ONE JOB PER CARD"))
    return lines, ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", type=Path, help="原训练的任务目录（独占一张卡跑的那一次）")
    p.add_argument("copies", type=Path, nargs="+", help="并行副本的输出目录")
    p.add_argument("--max-slowdown", type=float, default=2.0, help="每步耗时最多是原训练的几倍（默认 2）")
    a = p.parse_args(argv)
    try:
        lines, ok = report(a.reference, a.copies, a.max_slowdown)
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"parallel_test_report: {error}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

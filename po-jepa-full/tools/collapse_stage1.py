"""Stage 1 动作通路塌缩表和替补种子（预登记 unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.1，
2026-12-16 15:26 UTC 冻结，§8.2.1、§8.2.2、§8.2.4；Jerry 15:13 UTC 定：对照的动作通路塌缩时补跑替补种子）。
只读 JSON，不需要 GPU，不导入 torch。

  python tools/collapse_stage1.py --references <…/action-check-s<档>/reference> --output <目录>      # 训练之前：参照预测器的同一个量
  python tools/collapse_stage1.py --references <…> --require-clear --scene <场景目录名> [--scene …]   # collapse 阶段开头的闸门
  python tools/collapse_stage1.py --results <正式方法的根> [--results <带 dg 的根>] [--results <-mr1 根>] --version full|min \
      --references <…/action-check-s<档>/reference> --output <目录>                              # 塌缩表（先过参照表的闸门）
  python tools/collapse_stage1.py --results ... --version full|min --require-complete      # 考卷答卷之前的闸门：有运行没判就退出码 1

读的是任务表 collapse 阶段写的动作检查结果：<根>/action-check/<场景>/seed<种子>/<条件>.json（tools/action_check.py run
--split validation，只用验证段那 400 个选检查点的窗口，测试段不碰）。
- 判定量 r_col = 报告的 overall["relative_shift:swap"]（换另一条轨迹的动作后预测的变化 / “不动”预测的误差，四个时长合在一起）。
  塌缩 ⇔ r_col < 0.01（make_stage1_jobs.COLLAPSE_THRESHOLD，阈值固定，不按结果改）。所有臂都算，我方臂也算。
- 替补（只对照臂 A3–A6，我方臂不替补；只看验证段的 r_col，不看任何分数；发散、分数低都不是理由）：某个（臂，场景）的原始三条
  （1703、1704、1705）里有 1 条或 2 条塌缩时，按 1706、1707 的固定顺序一条一条补。补到未塌缩的满三条，或者已经凑不满
  （剩下的替补全未塌缩也不够）就停；三条全塌缩不补；每个（臂，场景）最多 2 条。本工具只给“下一条该补谁”，补完再跑一遍。
- 额度（§8.2.4）：最小版的替补总数按 Jerry 卡上的 10 条封顶（那个数没算 A6）；超出的是新增算力，要 Jerry 另批，
  先保 A3、A4，再 A5，最后 A6，没批的按凑不满处理。完整版的额度随完整版的算力申请另定，本工具不封顶，只提醒。
- 未塌缩条件版用的种子：每个（臂，场景）按 1703、1704、1705、1706、1707 的顺序取最先未塌缩的三条（判定工具读这张表；
  配对约定是留下的三条按种子编号从小到大排成第 1、2、3 位）。
- 另报（只作描述，不参与筛选）：逐时长的 relative_shift:swap、工具的筛子标记、置零和取反两种换法的同一比值；检查带了
  训练段读出探针时，还有相对仿真器真实反事实变化的 response_amplitude:swap、response_explained:swap。
- 输出目录里另有 r_col.json：{场景目录名: {臂: {种子: r_col}}}，两份判分工具（考卷相对判分 PEXAM6、整帧判分
  judge_stage1.py --r-col）读的都是它。没有判定的运行写 null（“未知”：既不算塌缩也不算未塌缩，不触发替补，要补算）。
- 时点（§8.2.1）：每条运行的塌缩检查必须在它出任何考卷答卷之前算完并落盘。--require-complete 是任务表 exam 阶段的第一行：
  有训练目录但没有塌缩判定（未检查，或 r_col 没有定义）的运行只要有一条，就退出码 1，不许往下出答卷。
- 参照预测器（预登记 §7 的 15:35 UTC 补注，保险做法，不改任何判定）：训练开跑前，每个 Stage 1 场景用
  tools/reference_predictors.py action-check（验证段，同一批 400 个窗口）算同一个量。--references 读
  <目录>/<场景>-validation/<行>.json，列出看动作的线性参照（dmdS_r256、dmdS_r64）和不看动作的参照的总体值、逐时长值。
  某个场景里看动作的线性参照的总体值低于 0.05：固定的 0.01 在那个场景可能偏高，要在看到任何一条 Stage 1 运行的 r_col 之前
  交“合并思考”线程另起一节处理（交 Jerry 定）；本工具只列出来并打印提醒，不改阈值。参照不读任何 Stage 1 模型。
- 硬闸门（预登记 §7 补注三第 16、18(c) 条）：参照表确认之前，任何一条 Stage 1 运行的 r_col 都不能看（看过之后塌缩线就不能
  再改）。所以出塌缩表的那个模式必须带 --references：有运行的每个场景都要有参照表、两档 dmdS 都不低于 0.05、不看动作的
  参照是 0、参照表本身没有问题，有一项不满足就退出码 1，不写任何文件，也不打印任何 r_col。更正走完之后才可以改用
  --reference-correction-done "<更正写在预登记哪一节>"（显式开关，原话记进输出）。--require-clear 是同一个检查，单独一行，
  排在 collapse 阶段的开头。
- 训练发散、没有选中检查点的运行（预登记 §7 补注四第 20 条，16:31 UTC）：r_col 没有所指，记“无”，塌缩状态“不适用”，不另选
  检查点来算。认的是动作检查工具在同一个输出路径写的状态文件（status = "training_diverged"，附失败记录摘要），并且训练目录里
  确实有 FAILED.json；只是没跑完的（没有状态文件）照旧是“未检查”，要续跑。“不适用”算已判：--require-complete 不因它退出；
  r_col.json 里写 null，另写 diverged.json（[[臂, 场景目录名, 种子], …]；null 且在 diverged.json 里 = 发散，null 且不在 = 未知、
  要补算）。它不触发替补；原始运行里有发散的（对照臂，场景）不补替补、不出条件版；替补运行自己发散时也停（发散不是再补的理由，
  预登记 v1.2 补注五第 26 条；发散的替补照样算进额度）。
- 哪些失败算发散（补注五第 27 条，机械判定，本工具照状态文件收并再核一遍失败记录摘要）：(a) 发散 = error_type 是 ValueError、
  error 文字含 finite、completed_updates ≥ 1；(b) 提前检查停止 = error_type 是 ConsistencyTooWeak（status =
  "training_stopped_consistency_too_weak"）：不重跑，各处照发散的运行办（不适用、不触发替补、算已判），但标签单列，不算 A4 训练发散，另写
  stopped_early.json（同样是 [[臂, 场景目录名, 种子], …]），出现时打印 ATTENTION：要报“合并思考”线程和 Jerry；
  (c) 其余失败（显存不够、被杀、超时、还没成功更新过一步的任何报错）= 没跑完，动作检查工具不写状态文件，这里照旧“未检查”。
原始三个种子始终是主分析；替补不顶替。
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import make_stage1_jobs as jobs  # noqa: E402
import summarize_stage1 as ss  # noqa: E402

THRESHOLD = jobs.COLLAPSE_THRESHOLD
ORIGINAL = tuple(jobs.SEEDS["full"])
RESERVE = tuple(jobs.RESERVE_SEEDS)
ORDER = (*ORIGINAL, *RESERVE)
KEY = "relative_shift:swap"
OK, COLLAPSED, UNCHECKED, UNDEFINED = "未塌缩", "塌缩", "未检查", "r_col 没有定义"
DIVERGED = "发散（塌缩状态不适用）"       # 预登记 §7 补注四第 20 条：训练发散、没有选中的检查点；r_col 记无，不另选检查点
DIVERGED_STATUS = "training_diverged"    # 动作检查工具对这种运行写的状态文件里的 status（和线程“适配 Stage 1 动作检查工具”约定）
STOPPED = "提前检查停止（一致性项太弱；塌缩状态不适用）"      # 预登记 v1.2 补注五第 27 条 (b)：ConsistencyTooWeak，不重跑，标签单列
STOPPED_STATUS = "training_stopped_consistency_too_weak"      # 动作检查工具写的 status（适配线程 17:03 UTC 定）
STOPPED_ERROR = "ConsistencyTooWeak"
NOT_APPLICABLE = {DIVERGED_STATUS: DIVERGED, STOPPED_STATUS: STOPPED}     # 状态文件的 status → 塌缩表里的状态
LOST = (DIVERGED, STOPPED)               # 没有选中的检查点：各处照“未知”办，只是没有可补算的
LOST_WORD = {DIVERGED: "训练发散", STOPPED: "提前检查停止"}
JUDGED = (OK, COLLAPSED)                 # 有 r_col 的
SETTLED = (*JUDGED, *LOST)               # 不用再补算的（考卷前的闸门放行）
RESUME = re.compile(r"-resume\d+$")
SEED_DIR = re.compile(r"seed(\d+)")
# 替补额度（§8.2.4）：最小版 Jerry 卡上批的是最多 10 条；完整版随完整版的算力申请另定（None = 本工具不封顶）
RESERVE_BUDGET = dict(min=10, full=None)
RESERVE_PRIORITY = ("A3", "A4", "A5", "A6")       # 额度不够时先保谁
assert set(RESERVE_PRIORITY) == set(jobs.CONTROL_ARMS)


def _base(scene):
    return scene.partition("~")[0]


def read_report(path, arm, scene, seed):
    """一份动作检查报告 → (r_col 或 None, 描述量, 问题)。问题非空时这条运行记“没有定义”，不当成未塌缩。
    训练发散、提前检查停止的状态文件：r_col 是 None，描述量里 lost = DIVERGED / STOPPED 和失败记录摘要。"""
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, {}, [f"读不了（{error}）"]
    bad = []
    if report.get("kind") != "action_check":
        bad.append(f"kind 是 {report.get('kind')}，不是 action_check")
    if report.get("split") != "validation":
        bad.append(f"split 是 {report.get('split')}：塌缩只用验证段判")
    if report.get("limit") is not None:
        bad.append(f"带了 --limit {report.get('limit')}：要全部 400 个验证窗口")
    if report.get("condition") != arm.condition:
        bad.append(f"条件 {report.get('condition')} 不是 {arm.condition}")
    if report.get("seed") != seed:
        bad.append(f"种子 {report.get('seed')} 不是 {seed}")
    if str(report.get("dataset", "")).rpartition("-")[0] != scene:
        bad.append(f"数据集 {report.get('dataset')} 不是场景 {scene}")
    parts = [RESUME.sub("", x) for x in Path(str(report.get("job_dir", ""))).parts]
    want = [scene, f"seed{seed}", arm.condition]      # run.py 的输出目录；job.json 可能在它下面的 run/job 里
    if not any(parts[i:i+3] == want for i in range(max(len(parts)-5, 0), len(parts))):      # 末尾最多多出 run/job 两层
        bad.append(f"job_dir {report.get('job_dir')} 不是 {'/'.join(want)}")
    overall = report.get("overall") or {}
    status = report.get("status")
    if status in NOT_APPLICABLE:           # 没有选中的检查点（训练发散，或提前检查停止）：没有 r_col，只有失败记录的摘要
        failure = report.get("failure")
        if overall.get(KEY) is not None:
            bad.append(f"status 是 {status} 却带了 overall[{KEY!r}]")
        if not isinstance(failure, dict) or not failure.get("error_type"):
            bad.append(f"status 是 {status} 但没有失败记录的摘要（failure.error_type）")
            failure = None
        elif status == DIVERGED_STATUS:    # 补注五第 27 条 (a)：三条同时成立才是发散
            done = failure.get("completed_updates")
            if failure["error_type"] != "ValueError" or "finite" not in str(failure.get("error")) or type(done) is not int or done < 1:
                bad.append(f"status 是 {status}，但失败记录不是发散（要 error_type = ValueError、error 含 finite、completed_updates ≥ 1；"
                           f"现在是 {failure['error_type']}、{str(failure.get('error'))[:80]!r}、{done!r}）：不是发散就是没跑完，要重跑或续跑")
        elif failure["error_type"] != STOPPED_ERROR:      # (b)
            bad.append(f"status 是 {status}，但失败记录的 error_type 是 {failure['error_type']}，不是 {STOPPED_ERROR}")
        return None, dict(lost=NOT_APPLICABLE[status], failure=failure), bad
    if status not in (None, "ok"):
        bad.append(f"status 是 {status!r}：只认没有 status、\"ok\"、{DIVERGED_STATUS!r} 或 {STOPPED_STATUS!r}")
    r = overall.get(KEY)
    if type(r) not in (int, float) or not math.isfinite(r) or r < 0:
        bad.append(f"overall[{KEY!r}] = {r!r} 不是有限非负数")
        r = None
    extra = dict(by_duration={t: (v or {}).get(KEY) for t, v in sorted((report.get("by_duration") or {}).items())},
                 screen=(report.get("screen") or {}).get("flag"), zero=overall.get("relative_shift:zero"),
                 negate=overall.get("relative_shift:negate"), windows=len(report.get("rows") or []) or None,
                 response_amplitude=overall.get("response_amplitude:swap"), response_explained=overall.get("response_explained:swap"),
                 probe=bool(report.get("probe")))
    return (None if bad else float(r)), extra, bad


REFERENCE_FLOOR = jobs.REFERENCE_FLOOR
REFERENCE_LINEAR = ("dmdS_r256", "dmdS_r64")           # 看动作的线性参照；阶梯检查引用的 0.257 是 256 维那一行
REFERENCE_BLIND = ("dmd_noact_r256", "dmd_noact_r64", "mean_frame", "identity", "nn_noact")      # 不看动作：应当恰为 0
REFERENCE_OTHER = ("nn",)                               # 看动作的最近邻参照，照列
SPLIT_SUFFIX = "-validation"


def reference_table(folder):
    """<folder>/<场景>-validation/<行>.json（reference_predictors.py action-check 的输出）→ 每个场景各行的总体和逐时长 r。"""
    folder, problems, scenes = Path(folder), [], {}
    if not folder.is_dir():
        return dict(stage="stage1-reference-shift", scenes={}, low=[], problems=[f"{folder} 不存在"], floor=REFERENCE_FLOOR)
    for scene_dir in sorted(p for p in folder.iterdir() if p.is_dir() and p.name.endswith(SPLIT_SUFFIX)):
        scene = scene_dir.name[:-len(SPLIT_SUFFIX)]
        rows = {}
        for row in (*REFERENCE_LINEAR, *REFERENCE_BLIND, *REFERENCE_OTHER):
            path = scene_dir/f"{row}.json"
            if not path.exists():
                if row in REFERENCE_LINEAR or row in REFERENCE_BLIND[:2]:
                    problems.append(f"{path}：没有这一行的报告")
                continue
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                problems.append(f"{path}：读不了（{error}）")
                continue
            bad = []
            if report.get("kind") != "action_check" or report.get("condition") != f"reference:{row}":
                bad.append(f"不是 reference:{row} 的动作检查报告")
            if report.get("split") != "validation" or report.get("limit") is not None:
                bad.append("要验证段的全部窗口")
            if str(report.get("dataset", "")).rpartition("-")[0] != scene:
                bad.append(f"数据集 {report.get('dataset')} 不是场景 {scene}")
            overall = report.get("overall") or {}
            r = overall.get(KEY)
            if type(r) not in (int, float) or not math.isfinite(r) or r < 0:
                bad.append(f"overall[{KEY!r}] = {r!r} 不是有限非负数")
            if bad:
                problems.append(f"{path}：{'；'.join(bad)}")
                continue
            rows[row] = dict(overall=float(r), by_duration={t: (v or {}).get(KEY) for t, v in sorted((report.get("by_duration") or {}).items())},
                             windows=len(report.get("rows") or []) or None,
                             response_explained=overall.get("response_explained:swap"), gain_main=overall.get("gain:main"))
        for row in REFERENCE_BLIND:
            if row in rows and rows[row]["overall"] != 0:
                problems.append(f"{scene}：不看动作的参照 {row} 的 {KEY} 是 {rows[row]['overall']:g}，应当恰为 0（工具自检）")
        scenes[scene] = rows
    low = [dict(scene=scene, row=row, overall=rows[row]["overall"]) for scene, rows in scenes.items()
           for row in REFERENCE_LINEAR if row in rows and rows[row]["overall"] < REFERENCE_FLOOR]
    if not scenes:
        problems.append(f"{folder} 下没有 <场景>{SPLIT_SUFFIX} 目录")
    return dict(stage="stage1-reference-shift", prereg="unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md §7（v1.1 补注，15:35 UTC）",
                quantity=f"validation overall {KEY}", floor=REFERENCE_FLOOR, primary_row=REFERENCE_LINEAR[0], scenes=scenes, low=low,
                action=("有场景的线性参照低于 0.05：在看到任何一条 Stage 1 运行的塌缩标记之前，把这张表交“合并思考”线程另起一节处理（交 Jerry 定）"
                        if low else "各场景的线性参照都不低于 0.05：塌缩线 0.01 不动" if scenes and not problems
                        else "表不全，先补齐再看"), problems=problems)


def reference_gate(folder, scenes) -> list:
    """参照表的闸门：scenes 里的每个场景都有参照表、两档看动作的线性参照都不低于 0.05、不看动作的参照是 0、参照表没有问题。
    返回不满足的理由（空 = 放行）。不读任何 Stage 1 运行。"""
    table = reference_table(folder)
    reasons = list(table["problems"])
    for scene in sorted(set(scenes)):
        rows = table["scenes"].get(scene)
        if rows is None:
            reasons.append(f"{scene}：没有参照表（先跑 reference 阶段）")
            continue
        for row in REFERENCE_LINEAR:
            if row not in rows:
                reasons.append(f"{scene}：参照表里没有 {row}")
            elif rows[row]["overall"] < REFERENCE_FLOOR:
                reasons.append(f"{scene}：看动作的线性参照 {row} 的总体值 {rows[row]['overall']:.3g} 低于 {REFERENCE_FLOOR:g}：先交“合并思考”线程处理")
    if not scenes:
        reasons.append("没有要核的场景")
    return list(dict.fromkeys(reasons))


def reference_markdown(out) -> str:
    f = lambda x: "" if x is None else f"{x:.3g}"     # noqa: E731
    lines = ["# Stage 1 参照预测器的换动作移动量（训练之前）", "", f"预登记 `{out.get('prereg', '')}`。量：验证段总体 `{KEY}`"
             f"（和塌缩检查同一批窗口、同一个定义）。参照不读任何 Stage 1 模型，不是 Stage 1 结果。看动作的线性参照低于 {out['floor']:g} "
             "的场景要在看任何塌缩标记之前另行处理。", "", f"**{out.get('action', '')}**", "",
             "| 场景 | 参照 | 总体 | T=1 | T=2 | T=4 | T=8 | 响应解释率 |", "|---|---|---|---|---|---|---|---|"]
    for scene, rows in out["scenes"].items():
        for row, v in rows.items():
            by = v["by_duration"]
            mark = "（低于线）" if any(x["scene"] == scene and x["row"] == row for x in out["low"]) else ""
            lines.append(f"| {scene} | {row} | {f(v['overall'])}{mark} | {' | '.join(f(by.get(t)) for t in ('1', '2', '4', '8'))} | {f(v['response_explained'])} |")
    if out["problems"]:
        lines += ["", "## 问题", ""] + [f"- {x}" for x in out["problems"]]
    return "\n".join(lines)+"\n"


def plan(statuses, control):
    """一个（臂，场景）：statuses = {种子: OK / COLLAPSED / UNCHECKED / UNDEFINED / None（没跑）}。
    返回 dict(collapsed_original, next_reserve, why, conditional_seeds, conditional_note)。"""
    original = [statuses.get(s) for s in ORIGINAL]
    c = sum(x == COLLAPSED for x in original)
    kept = lambda: [s for s in ORDER if statuses.get(s) == OK][:3]     # noqa: E731
    out = dict(collapsed_original=c, next_reserve=None, conditional_seeds=None)
    if any(x in LOST for x in original):      # 补注四第 20 条：不适用不触发替补；原始运行里有发散的（对照臂，场景）不补替补、不出条件版
        lost = [s for s, x in zip(ORIGINAL, original) if x in LOST]
        word = "、".join(dict.fromkeys(LOST_WORD[x] for x in original if x in LOST))
        gone = [s for s, x in zip(ORIGINAL, original) if x not in SETTLED]
        out.update(why=f"原始种子 {lost} {word}、没有选中的检查点（塌缩状态不适用）："
                   + ("不补替补，这个对照不出条件版" if control else "我方臂（或消融臂）不替补，照标") + "（预登记 §7 补注四第 20 条）"
                   + (f"；原始种子 {gone} 还没有塌缩判定：先补齐" if gone else ""),
                   conditional_note=f"原始运行有{word}的：不出条件版，涉及这个对照的 8.2.3 句子不写")
        return out
    if any(x not in (OK, COLLAPSED) for x in original):
        gone = [s for s, x in zip(ORIGINAL, original) if x not in (OK, COLLAPSED)]
        out.update(why=f"原始种子 {gone} 还没有塌缩判定（没跑完、没检查或 r_col 没有定义）：先补齐，现在不定替补",
                   conditional_note="原始三条没判全")
        return out
    if c == 0:
        out.update(why="原始三条都未塌缩，不用替补", conditional_seeds=list(ORIGINAL), conditional_note="和原始版相同")
        return out
    if c == 3:
        out.update(why="原始三条全塌缩：不补（预登记 v1.1 §8.2.4）", conditional_note="凑不满三条未塌缩的：8.2.3 的句子不写，观察句照写")
        return out
    if not control:
        out.update(why="我方臂（或消融臂）不替补；塌缩照标", conditional_note="不适用（只有对照臂有条件版）")
        return out
    n = 3-c
    for i, seed in enumerate(RESERVE):
        remaining = len(RESERVE)-i
        if n >= 3 or n+remaining < 3:
            break
        status = statuses.get(seed)
        if status in LOST:          # 替补自己发散：不算未塌缩，也不是再补下一条的理由（补注五第 26 条）；照“未知”办但没有可补算的
            out.update(why=f"原始 {c} 条塌缩，替补 {seed} {LOST_WORD[status]}（塌缩状态不适用）：停，凑不满三条未塌缩的",
                       conditional_note=f"替补运行{LOST_WORD[status]}：不出条件版，8.2.3 的句子不写，观察句照写")
            return out
        if status not in (OK, COLLAPSED):
            out.update(next_reserve=seed, why=f"原始 {c} 条塌缩，未塌缩的现有 {n} 条：补 {seed}"
                       + ("（已有运行但还没有塌缩判定：先跑它的动作检查）" if status in (UNCHECKED, UNDEFINED) else ""),
                       conditional_note="等替补")
            return out
        n += status == OK
    if n >= 3:
        out.update(why=f"原始 {c} 条塌缩，替补后未塌缩的满三条", conditional_seeds=kept(), conditional_note="验证集筛选的未塌缩种子条件分析")
    else:
        out.update(why=f"原始 {c} 条塌缩，替补后未塌缩的只有 {n} 条，已经凑不满：停",
                   conditional_note="凑不满三条未塌缩的：8.2.3 的句子不写，观察句照写")
    return out


def collect(roots, version):
    """各根里训练过的运行和它们的动作检查报告。返回 (runs, problems)。"""
    problems, runs, seen = [], [], set()
    arms = [jobs.ARMS[x] for x in jobs.VERSION_ARMS[version]]
    for root in map(Path, roots):
        kind = ss.root_kind(root.name)
        if kind is None:
            problems.append(f"{root.name}：不是 Stage 1 的结果根")
            continue
        if kind in seen:
            problems.append(f"{root.name}：同一种根给了两个")
            continue
        seen.add(kind)
        if not root.is_dir():
            problems.append(f"{root.name}：结果根 {root} 不存在")
            continue
        for scene_dir in sorted(p for p in root.iterdir() if p.is_dir() and any(SEED_DIR.fullmatch(q.name) for q in p.iterdir() if q.is_dir())):
            scene = scene_dir.name
            if version == "min" and _base(scene) not in jobs.FIXED_SCENES:
                continue
            for arm in arms:
                scenes = jobs.arm_scenes_in(version, arm.name)
                if arm.root != kind or (scenes is not None and _base(scene) not in scenes):
                    continue
                for seed_dir in sorted(p for p in scene_dir.iterdir() if p.is_dir() and SEED_DIR.fullmatch(p.name)):
                    seed = int(seed_dir.name[4:])
                    if not any(RESUME.sub("", p.name) == arm.condition for p in seed_dir.iterdir() if p.is_dir()):
                        continue
                    if seed not in ORDER:
                        problems.append(f"{root.name}/{scene}/seed{seed}/{arm.condition}：种子不是原始的 {ORIGINAL} 也不是替补的 {RESERVE}，不进表")
                        continue
                    if seed in RESERVE and arm.name not in jobs.CONTROL_ARMS:
                        problems.append(f"{root.name}/{scene}/seed{seed}/{arm.condition}：{arm.name} 不是对照臂，不该有替补种子；不进表")
                        continue
                    path = root/"action-check"/scene/f"seed{seed}"/f"{arm.condition}.json"
                    run = dict(arm=arm.name, scene=scene, seed=seed, reserve=seed in RESERVE, file=str(path))
                    if not path.exists():
                        run.update(r_col=None, status=UNCHECKED)
                    else:
                        r, extra, bad = read_report(path, arm, scene, seed)
                        if extra.get("lost") and not bad and not any(
                                q.is_file() for d in seed_dir.iterdir() if d.is_dir() and RESUME.sub("", d.name) == arm.condition
                                for q in d.rglob("FAILED.json")):
                            bad.append(f"状态文件写的是{LOST_WORD[extra['lost']]}，但 {seed_dir}/{arm.condition}* 下面没有 FAILED.json（只认训练留下的失败记录）")
                        if bad:
                            problems.append(f"{path}：{'；'.join(bad)}")
                        run.update(extra, r_col=r, status=(UNDEFINED if bad else extra["lost"]) if extra.get("lost")
                                   else UNDEFINED if r is None else COLLAPSED if r < THRESHOLD else OK)
                    runs.append(run)
    return runs, problems


def summarize(roots, version):
    if version not in jobs.VERSION_ARMS:
        raise ValueError(f"版本只能是 {tuple(jobs.VERSION_ARMS)}")
    runs, problems = collect(roots, version)
    cells = []
    for arm in jobs.VERSION_ARMS[version]:
        for scene in sorted({r["scene"] for r in runs if r["arm"] == arm}):
            statuses = {r["seed"]: r["status"] for r in runs if r["arm"] == arm and r["scene"] == scene}
            p = plan(statuses, arm in jobs.CONTROL_ARMS)
            n = sum(statuses.get(s) in (OK, COLLAPSED) for s in ORIGINAL)
            cells.append(dict(arm=arm, scene=scene, statuses={str(s): statuses.get(s) for s in ORDER if s in statuses},
                              annotation=(f"{arm} 在 {scene} 的 {p['collapsed_original']} / {n} 条运行动作通路塌缩"
                                          if p["collapsed_original"] else None), **p))
    # 额度：已经有训练目录的替补运行算用掉的；新要补的按 A3、A4、A5、A6（再按场景名）的顺序发，发完为止
    limit = RESERVE_BUDGET[version]
    exists = {(r["arm"], r["scene"], r["seed"]) for r in runs if r["reserve"]}
    used = len(exists)
    wanted = sorted((c for c in cells if c["next_reserve"] is not None),
                    key=lambda c: (RESERVE_PRIORITY.index(c["arm"]), c["scene"]))
    reserve, over = [], []
    for c in wanted:
        item = f"{c['arm']}:{_base(c['scene'])}:{c['next_reserve']}"
        if (c["arm"], c["scene"], c["next_reserve"]) in exists:      # 已经在跑或跑完、只差塌缩检查：不再占额度
            reserve.append(item)
        elif limit is None or used < limit:
            reserve.append(item)
            used += 1
        else:
            over.append(item)
            c.update(over_budget=True, why=c["why"]+f"；但最小版的替补额度 {limit} 条已经用完：这一条是新增算力，要 Jerry 另批，"
                     "没批就按凑不满处理", conditional_note="额度外，等 Jerry 批；没批按凑不满处理：8.2.3 的句子不写，观察句照写")
    budget = dict(limit=limit, already_run=len(exists), granted_now=used-len(exists), over_budget=over,
                  note=("最小版最多 10 条（Jerry 12-16 15:13 UTC 的卡；那个数没算 A6）；超出要另批，先保 A3、A4，再 A5，最后 A6"
                        if limit is not None else "完整版的替补额度随完整版的算力申请另定：补跑之前先确认额度"))
    unjudged = [f"{r['arm']}/{r['scene']}/seed{r['seed']}（{r['status']}）" for r in runs if r["status"] not in SETTLED]
    lost = sorted([r["arm"], r["scene"], r["seed"]] for r in runs if r["status"] == DIVERGED)
    stopped = sorted([r["arm"], r["scene"], r["seed"]] for r in runs if r["status"] == STOPPED)

    def count(names):
        mine = [r for r in runs if r["arm"] in names and not r["reserve"] and r["status"] in (OK, COLLAPSED)]
        return dict(runs=len(mine), collapsed=sum(r["status"] == COLLAPSED for r in mine))
    groups = {name: count(arms) for name, arms in (("TF（A3、A4、A5）", ("A3", "A4", "A5")), ("LF（A1、A2）", ("A1", "A2")),
                                                   ("JEPA-WM（A6）", ("A6",)), ("LF + dg（A7）", ("A7",)))}
    return dict(stage="stage1-collapse", prereg="unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md §8.2（v1.1）",
                version=version, threshold=THRESHOLD, quantity=f"validation overall {KEY}", original_seeds=list(ORIGINAL),
                reserve_seeds=list(RESERVE), runs=runs, cells=cells, reserve_argument=",".join(reserve) or None,
                reserve_budget=budget, complete=bool(runs) and not unjudged, unjudged=unjudged, diverged=lost, stopped_early=stopped,
                observation=groups, observation_reserve=dict(runs=sum(r["reserve"] and r["status"] in (OK, COLLAPSED) for r in runs),
                                                             collapsed=sum(r["reserve"] and r["status"] == COLLAPSED for r in runs)),
                problems=problems)


def r_col_file(out) -> dict:
    """考卷相对判分（PEXAM6，pexam6_judge.py）读的格式：{场景目录名: {臂: {种子: r_col}}}，替补种子也在里面；
    没有判定的运行（未检查，或 r_col 没有定义）写 null，不省略。"""
    table = {}
    for r in out["runs"]:
        table.setdefault(r["scene"], {}).setdefault(r["arm"], {})[str(r["seed"])] = r["r_col"]
    return table


def diverged_file(out) -> list:
    """训练发散、塌缩状态不适用的运行：[[臂, 场景目录名, 种子], …]（考卷判分 PEXAM6 的 diverged.json 认这种写法；
    整帧判分读 r_col.json 旁边的这一份）。r_col.json 里是 null 而又不在这张表里的运行 = 未知，要补算。"""
    return [list(x) for x in out["diverged"]]


def stopped_file(out) -> list:
    """提前检查停止（ConsistencyTooWeak，补注五第 27 条 (b)）的运行，格式同 diverged.json。各处照发散的运行办，
    但不算“A4 训练发散”，所以单放一份，不混进 diverged.json。"""
    return [list(x) for x in out["stopped_early"]]


def markdown(out) -> str:
    f = lambda x: "" if x is None else f"{x:.3g}"     # noqa: E731
    lines = ["# Stage 1 动作通路塌缩表", "", f"预登记 `{out['prereg']}`；版本 {out['version']}；判定量：验证段总体 `{KEY}`，小于 {out['threshold']:g} 记塌缩。"
             "只用验证段；每条运行在出任何考卷答卷之前判完。原始三个种子始终是主分析，替补不顶替。"
             "未塌缩不等于用对了动作：r_col 只排除“几乎零响应”。", "",
             ("每条有训练目录的运行都有塌缩判定" + ("，或者没有选中的检查点、记为不适用。" if out["diverged"] or out["stopped_early"] else "。") if out["complete"] else
              "**塌缩检查不全，不许出考卷答卷**：" + ("、".join(out["unjudged"]) or "一条运行都没有")), "",
             "| 臂 | 场景 | 种子 | r_col | 判定 | 逐时长（1/2/4/8） | 筛子 | 置零 | 取反 | 幅度比（探针） | 解释比（探针） |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["runs"]:
        by = r.get("by_duration") or {}
        lines.append(f"| {r['arm']} | {r['scene']} | {r['seed']}{'（替补）' if r['reserve'] else ''} | {f(r['r_col'])} | {r['status']} | "
                     f"{' / '.join(f(by.get(t)) for t in ('1', '2', '4', '8'))} | {r.get('screen') or ''} | {f(r.get('zero'))} | {f(r.get('negate'))} | "
                     f"{f(r.get('response_amplitude'))} | {f(r.get('response_explained'))} |")
    lines += ["", "## 每个（臂，场景）", ""]
    for c in out["cells"]:
        lines.append(f"- {c['arm']} / {c['scene']}：{c['why']}。条件版种子：{c['conditional_seeds'] or '无'}（{c['conditional_note']}）")
    notes = [c["annotation"] for c in out["cells"] if c["annotation"]]
    if out["stopped_early"]:
        lines += ["", "**有运行提前检查停止（一致性项太弱）：标定没有起作用。报“合并思考”线程和 Jerry；不重跑，要不要重新标定由 Jerry 定"
                  "（预登记 v1.2 补注五第 27 条 (b)）。**"]
    if out["diverged"] or out["stopped_early"]:
        lines += ["", "## 训练发散、没有选中检查点的运行（r_col 记无，塌缩状态不适用；不另选检查点，不触发替补）", ""]
        for r in out["runs"]:
            if r["status"] in LOST:
                f_ = r.get("failure") or {}
                lines.append(f"- {r['arm']} / {r['scene']} / seed{r['seed']}：{LOST_WORD[r['status']]}，{f_.get('error_type')}"
                             + (f"，{str(f_.get('error'))[:200]}" if f_.get("error") else "")
                             + (f"（完成 {f_.get('completed_updates')} 步）" if f_.get("completed_updates") is not None else ""))
    lines += ["", "## 标注（和这些臂做的比较都要带上）", ""] + ([f"- {x}" for x in notes] or ["- 没有塌缩运行"])
    lines += ["", "## 观察句（描述，不检验；只数原始种子）", ""] + [f"- {k}：{v['runs']} 条运行里塌缩 {v['collapsed']} 条" for k, v in out["observation"].items() if v["runs"]]
    if out["observation_reserve"]["runs"]:
        lines.append(f"- 替补运行（另起一句）：{out['observation_reserve']['runs']} 条里塌缩 {out['observation_reserve']['collapsed']} 条")
    lines += ["", "## 下一步要补的替补运行", ""]
    if out["reserve_argument"]:
        lines += [f"    --reserve {out['reserve_argument']}", "",
                  "把这一串交给 tools/make_stage1_jobs.py（阶段 train、collapse、heldout、space、exam，版本和档位照原表），跑完再跑本工具。"]
    else:
        lines.append("没有。")
    b = out["reserve_budget"]
    lines += ["", f"额度：{b['note']}。已有替补运行 {b['already_run']} 条，这一轮新发 {b['granted_now']} 条。"]
    if b["over_budget"]:
        lines.append(f"**额度外（要 Jerry 另批，没批按凑不满处理）**：{'、'.join(b['over_budget'])}")
    if out["problems"]:
        lines += ["", "## 问题", ""] + [f"- {x}" for x in out["problems"]]
    return "\n".join(lines)+"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, action="append")
    p.add_argument("--version", choices=tuple(jobs.VERSION_ARMS))
    p.add_argument("--references", type=Path, help="reference_predictors.py action-check 的输出根（<场景>-validation/<行>.json）。"
                   "单独用：训练之前出参照表；和 --results 一起用：出塌缩表之前先过参照表的闸门")
    p.add_argument("--require-clear", action="store_true", help="参照表的闸门（和 --references、--scene 一起用）：不满足就退出码 1")
    p.add_argument("--scene", action="append", help="--require-clear 要核的场景目录名（可以给多个）")
    p.add_argument("--reference-correction-done", metavar="NOTE",
                   help="参照表没过、但更正已经按预登记走完时才用：写明更正记在预登记哪一节；代替 --references 放行出塌缩表")
    p.add_argument("--output", type=Path)
    p.add_argument("--require-complete", action="store_true",
                   help="考卷答卷之前的闸门（预登记 §8.2.1 时点）：有训练目录的运行只要有一条没有塌缩判定，退出码 1；不写文件")
    a = p.parse_args(argv)
    if a.require_clear:
        if a.references is None or not a.scene or a.results or a.version or a.output or a.require_complete or a.reference_correction_done:
            p.error("--require-clear 只和 --references、--scene 一起用")
        reasons = reference_gate(a.references, a.scene)
        if reasons:
            print("stage 1 reference gate FAILED: no run's r_col may be looked at before the reference table is confirmed "
                  "(prereg section 7, notes of 15:35 and 16:03 UTC): " + "; ".join(reasons), file=sys.stderr)
            return 1
        print(f"stage 1 reference gate: {len(set(a.scene))} scenes clear (dmdS >= {REFERENCE_FLOOR:g}, action-blind references 0)")
        return 0
    if a.scene:
        p.error("--scene 只和 --require-clear 一起用")
    if a.references is not None and not a.results:
        if a.version or a.require_complete or a.output is None or a.reference_correction_done:
            p.error("--references 单独用时只和 --output 一起（出参照表）")
        out = reference_table(a.references)
        a.output.mkdir(parents=True, exist_ok=True)
        (a.output/"stage1_reference_shift.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        (a.output/"STAGE1_REFERENCE_SHIFT.md").write_text(reference_markdown(out), encoding="utf-8")
        print(f"stage 1 reference shift: {len(out['scenes'])} scenes, {len(out['low'])} below {REFERENCE_FLOOR:g}, "
              f"{len(out['problems'])} problems -> {a.output/'STAGE1_REFERENCE_SHIFT.md'}")
        if out["low"]:
            print("ATTENTION: " + "; ".join(f"{x['scene']} {x['row']} = {x['overall']:.3g}" for x in out["low"])
                  + f" (< {REFERENCE_FLOOR:g}): hand this table to the prereg thread before any collapse mark is looked at", file=sys.stderr)
        return 0
    if not a.results or a.version is None:
        p.error("要 --results 和 --version（或者用 --references）")
    if len(set(map(str, a.results))) != len(a.results):
        p.error("--results 有重复")
    if a.require_complete == (a.output is not None):
        p.error("--output 和 --require-complete 给一个，且只给一个")
    gate = None
    if not a.require_complete:      # 出塌缩表（会写出 r_col）：先过参照表的闸门
        if (a.references is None) == (a.reference_correction_done is None):
            p.error("出塌缩表要 --references（参照表的闸门），或者更正走完后用 --reference-correction-done，二选一")
        if a.references is not None:
            scenes = sorted({r["scene"] for r in collect(a.results, a.version)[0]})
            reasons = reference_gate(a.references, scenes)
            if reasons:
                print("stage 1 collapse table NOT written: the reference table is not clear, so no run's r_col may be looked at "
                      "(prereg section 7, notes of 15:35 and 16:03 UTC): " + "; ".join(reasons), file=sys.stderr)
                return 1
            gate = dict(references=str(a.references), scenes=scenes, clear=True)
        else:
            gate = dict(overridden=True, note=a.reference_correction_done)
    elif a.references is not None or a.reference_correction_done is not None:
        p.error("--require-complete 不带参照表的参数")
    out = summarize(a.results, a.version)
    out["reference_gate"] = gate
    if a.require_complete:
        if out["complete"] and not out["problems"]:
            print(f"stage 1 collapse gate: all {len(out['runs'])} trained runs have a collapse mark"
                  + (f" ({len(out['diverged'])+len(out['stopped_early'])} of them diverged or stopped early in training: not applicable)"
                     if out["diverged"] or out["stopped_early"] else ""))
            return 0
        print("stage 1 collapse gate FAILED: no exam answer sheet before every run has its collapse mark (prereg 8.2.1): "
              + ("; ".join([*out["unjudged"], *out["problems"]]) or "no trained run found"), file=sys.stderr)
        return 1
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/"stage1_collapse.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.output/"STAGE1_COLLAPSE.md").write_text(markdown(out), encoding="utf-8")
    (a.output/"r_col.json").write_text(json.dumps(r_col_file(out), indent=1, ensure_ascii=False), encoding="utf-8")
    (a.output/"diverged.json").write_text(json.dumps(diverged_file(out), indent=1, ensure_ascii=False), encoding="utf-8")
    (a.output/"stopped_early.json").write_text(json.dumps(stopped_file(out), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"stage 1 collapse: {sum(r['status'] == COLLAPSED for r in out['runs'])} of {len(out['runs'])} runs collapsed, "
          f"{len(out['diverged'])} diverged, {len(out['stopped_early'])} stopped early (not applicable); "
          f"reserve: {out['reserve_argument'] or 'none'}; {len(out['problems'])} problems -> {a.output/'STAGE1_COLLAPSE.md'}")
    if out["stopped_early"]:
        print("ATTENTION: runs stopped by the early consistency check (ConsistencyTooWeak): "
              + ", ".join(f"{a_}/{s_}/seed{d_}" for a_, s_, d_ in out["stopped_early"])
              + ". Do not rerun; report to the prereg thread and to Jerry (prereg v1.2 note five, item 27 b)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

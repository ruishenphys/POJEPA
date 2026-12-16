"""tools/collapse_stage1.py：动作通路塌缩表和替补种子（预登记 v1.1 §8.2，15:26 UTC 冻结；Jerry 12-16 15:13 UTC 定补跑替补种子）。

合成的动作检查报告（不训练、不读特征），核：阈值 0.01（严格小于）、只认验证段全窗口的报告、替补的触发和固定顺序
（1 条塌缩补 1706，不行再补 1707；2 条塌缩补 1706，它未塌缩才补 1707；3 条不补；我方臂不补）、凑不满就停、
条件版取最先未塌缩的三条、原始没判全时不定替补、最小版只看双井单摆且 A6 只双井。"""
import json
from pathlib import Path
import sys

import pytest

TOOLS = Path(__file__).resolve().parents[1]/"tools"
sys.path.insert(0, str(TOOLS))
import collapse_stage1 as cs  # noqa: E402
import make_stage1_jobs as jobs  # noqa: E402

DW = "double_well~encoder=vjepa21,prand=train"
PEND = "pendulum~encoder=vjepa21,prand=train,tubelet=pair"
BB = "bouncing_balls~encoder=vjepa21,prand=train,tubelet=pair"
OK, BAD = .2, 1e-6


def root(tmp, kind):
    return tmp/jobs.root_dir("", "3m", kind).strip("/").rpartition("/")[2]


def put(tmp, arm, scene, seed, r, check=True, over=None, **more):
    """建一条训练目录；check 时再写它的动作检查报告（r = 总体 relative_shift:swap）。"""
    a = jobs.ARMS[arm]
    base = root(tmp, a.root)
    (base/scene/f"seed{seed}"/a.condition).mkdir(parents=True, exist_ok=True)
    if not check:
        return
    report = dict(kind="action_check", dataset=f"{scene}-2000", split="validation", limit=None, condition=a.condition, seed=seed,
                  job_dir=str(base/scene/f"seed{seed}"/a.condition), overall={cs.KEY: r, "relative_shift:zero": 3., "relative_shift:negate": 5.},
                  by_duration={t: {cs.KEY: r} for t in ("1", "2", "4", "8")}, screen=dict(flag="no_shift" if r is not None and r < .05 else "ok"),
                  rows=[{}]*400)
    report.update(over or {}, **more)
    path = base/"action-check"/scene/f"seed{seed}"/f"{a.condition}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")


def full_min(tmp, collapsed=()):
    """最小版的全部原始运行；collapsed 里的（臂，场景，种子）写成塌缩。"""
    for arm in jobs.VERSION_ARMS["min"]:
        scenes = jobs.arm_scenes_in("min", arm)
        for scene in (DW, PEND):
            if scenes is None or scene.partition("~")[0] in scenes:
                for seed in (1703, 1704, 1705):
                    put(tmp, arm, scene, seed, BAD if (arm, scene, seed) in collapsed else OK)
    return [root(tmp, "method"), root(tmp, "mr1")]


def cell(out, arm, scene):
    return next(c for c in out["cells"] if c["arm"] == arm and c["scene"] == scene)


def test_threshold_is_strict_and_fixed(tmp_path):
    assert cs.THRESHOLD == 0.01 == jobs.COLLAPSE_THRESHOLD
    roots = full_min(tmp_path)
    put(tmp_path, "A3", DW, 1703, 0.01)                     # 恰好 0.01：不算塌缩
    put(tmp_path, "A3", DW, 1704, 0.0099)
    out = cs.summarize(roots, "min")
    status = {r["seed"]: r["status"] for r in out["runs"] if r["arm"] == "A3" and r["scene"] == DW}
    assert status == {1703: cs.OK, 1704: cs.COLLAPSED, 1705: cs.OK}
    run = next(r for r in out["runs"] if r["arm"] == "A3" and r["scene"] == DW and r["seed"] == 1704)
    assert run["r_col"] == 0.0099 and run["zero"] == 3. and run["negate"] == 5. and run["by_duration"]["8"] == 0.0099   # 判定只看换轨迹的动作


def test_no_collapse_no_reserve(tmp_path):
    out = cs.summarize(full_min(tmp_path), "min")
    assert len(out["runs"]) == 4*2*3+3+3 and out["reserve_argument"] is None and not out["problems"]
    assert all(c["conditional_seeds"] == [1703, 1704, 1705] and c["annotation"] is None for c in out["cells"])
    assert out["observation"]["TF（A3、A4、A5）"] == dict(runs=15, collapsed=0)
    assert "没有。" in cs.markdown(out)


def test_one_collapsed_calls_1706_then_1707(tmp_path):
    roots = full_min(tmp_path, {("A3", DW, 1704)})
    out = cs.summarize(roots, "min")
    c = cell(out, "A3", DW)
    assert c["collapsed_original"] == 1 and c["next_reserve"] == 1706 and c["conditional_seeds"] is None
    assert c["annotation"] == f"A3 在 {DW} 的 1 / 3 条运行动作通路塌缩"
    assert out["reserve_argument"] == "A3:double_well:1706"
    put(tmp_path, "A3", DW, 1706, OK)                        # 替补未塌缩：满三条，停
    c = cell(cs.summarize(roots, "min"), "A3", DW)
    assert c["next_reserve"] is None and c["conditional_seeds"] == [1703, 1705, 1706]


def test_one_collapsed_and_1706_collapsed_calls_1707(tmp_path):
    roots = full_min(tmp_path, {("A4", PEND, 1703)})
    put(tmp_path, "A4", PEND, 1706, BAD)
    out = cs.summarize(roots, "min")
    assert cell(out, "A4", PEND)["next_reserve"] == 1707 and out["reserve_argument"] == "A4:pendulum:1707"
    put(tmp_path, "A4", PEND, 1707, OK)
    c = cell(cs.summarize(roots, "min"), "A4", PEND)
    assert c["next_reserve"] is None and c["conditional_seeds"] == [1704, 1705, 1707]
    assert c["collapsed_original"] == 1                      # 标注只数原始三条


def test_two_collapsed_needs_both_and_stops_when_impossible(tmp_path):
    roots = full_min(tmp_path, {("A5", DW, 1703), ("A5", DW, 1705)})
    assert cell(cs.summarize(roots, "min"), "A5", DW)["next_reserve"] == 1706
    put(tmp_path, "A5", DW, 1706, BAD)                       # 1706 也塌缩：剩一条替补也凑不满，停
    c = cell(cs.summarize(roots, "min"), "A5", DW)
    assert c["next_reserve"] is None and c["conditional_seeds"] is None and "凑不满" in c["why"]


def test_two_collapsed_both_reserves_fine(tmp_path):
    roots = full_min(tmp_path, {("A6", DW, 1703), ("A6", DW, 1704)})
    put(tmp_path, "A6", DW, 1706, OK)
    c = cell(cs.summarize(roots, "min"), "A6", DW)
    assert c["next_reserve"] == 1707
    put(tmp_path, "A6", DW, 1707, OK)
    c = cell(cs.summarize(roots, "min"), "A6", DW)
    assert c["next_reserve"] is None and c["conditional_seeds"] == [1705, 1706, 1707]
    put(tmp_path, "A3", DW, 1707, BAD)                       # 另一格：没塌缩却有替补运行，不影响（条件版仍是原始三条）
    assert cell(cs.summarize(roots, "min"), "A3", DW)["conditional_seeds"] == [1703, 1704, 1705]


def test_three_collapsed_no_reserve(tmp_path):
    roots = full_min(tmp_path, {("A3", PEND, s) for s in (1703, 1704, 1705)})
    c = cell(cs.summarize(roots, "min"), "A3", PEND)
    assert c["collapsed_original"] == 3 and c["next_reserve"] is None and c["conditional_seeds"] is None and "全塌缩" in c["why"]


def test_our_arms_are_flagged_but_not_supplemented(tmp_path):
    roots = full_min(tmp_path, {("A1", DW, 1704), ("A2", PEND, 1703)})
    out = cs.summarize(roots, "min")
    assert out["reserve_argument"] is None
    assert cell(out, "A1", DW)["annotation"] and cell(out, "A1", DW)["next_reserve"] is None
    assert out["observation"]["LF（A1、A2）"] == dict(runs=12, collapsed=2)
    put(tmp_path, "A1", DW, 1706, OK)                        # 我方臂的替补种子：不进表，记问题
    out = cs.summarize(roots, "min")
    assert any("不是对照臂" in p for p in out["problems"]) and not any(r["arm"] == "A1" and r["seed"] == 1706 for r in out["runs"])


def test_incomplete_originals_block_the_decision(tmp_path):
    roots = full_min(tmp_path, {("A3", DW, 1703)})
    put(tmp_path, "A3", PEND, 1706, OK, check=False)         # 无关
    (root(tmp_path, "method")/"action-check"/DW/"seed1705"/"matched_transformer.json").unlink()
    out = cs.summarize(roots, "min")
    c = cell(out, "A3", DW)
    assert c["statuses"]["1705"] == cs.UNCHECKED and c["next_reserve"] is None and "先补齐" in c["why"]


def test_reserve_run_waiting_for_its_check(tmp_path):
    roots = full_min(tmp_path, {("A3", DW, 1703)})
    put(tmp_path, "A3", DW, 1706, OK, check=False)           # 替补训练了但还没检查：仍指向 1706，不跳到 1707
    c = cell(cs.summarize(roots, "min"), "A3", DW)
    assert c["next_reserve"] == 1706 and "动作检查" in c["why"]


@pytest.mark.parametrize("over, words", [
    (dict(split="test"), "只用验证段"), (dict(limit=5), "--limit"), (dict(condition="po_jepa_full"), "条件"),
    (dict(seed=1704), "种子"), (dict(dataset=f"{PEND}-2000"), "数据集"), (dict(kind="x"), "kind"),
    (dict(job_dir="/elsewhere/seed1703/matched_transformer"), "job_dir"),
    (dict(overall={cs.KEY: None}), "有限非负"), (dict(overall={cs.KEY: float("nan")}), "有限非负"), (dict(overall={cs.KEY: -1.}), "有限非负"),
])
def test_wrong_reports_are_undefined_not_fine(tmp_path, over, words):
    roots = full_min(tmp_path)
    put(tmp_path, "A3", DW, 1703, BAD, over=over)
    out = cs.summarize(roots, "min")
    run = next(r for r in out["runs"] if (r["arm"], r["scene"], r["seed"]) == ("A3", DW, 1703))
    assert run["status"] == cs.UNDEFINED and run["r_col"] is None and any(words in p for p in out["problems"])
    assert cell(out, "A3", DW)["next_reserve"] is None        # 没判全：不定替补


def test_job_dir_may_be_inside_the_output_folder(tmp_path):
    roots = full_min(tmp_path)
    base = root(tmp_path, "method")/DW/"seed1703"/"matched_transformer-resume1"/"run"/"job"
    put(tmp_path, "A3", DW, 1703, OK, job_dir=str(base))
    assert not cs.summarize(roots, "min")["problems"]


def test_min_and_full_versions(tmp_path):
    roots = full_min(tmp_path)
    for seed in (1703, 1704, 1705):
        put(tmp_path, "A3", BB, seed, BAD if seed == 1703 else OK)
        put(tmp_path, "A6", PEND, seed, BAD)                 # 最小版里 A6 只双井
        put(tmp_path, "A7", DW, seed, OK)
    out = cs.summarize([*roots, root(tmp_path, "dg")], "min")
    assert not any(r["scene"] == BB or r["arm"] == "A7" or (r["arm"] == "A6" and r["scene"] == PEND) for r in out["runs"])
    assert out["reserve_argument"] is None
    full = cs.summarize([*roots, root(tmp_path, "dg")], "full")
    assert cell(full, "A3", BB)["next_reserve"] == 1706 and cell(full, "A6", PEND)["collapsed_original"] == 3
    assert full["reserve_argument"] == "A3:bouncing_balls:1706" and any(r["arm"] == "A7" for r in full["runs"])
    with pytest.raises(ValueError):
        cs.summarize(roots, "tiny")


def test_reserve_argument_goes_back_into_the_generator(tmp_path, capsys):
    roots = full_min(tmp_path, {("A3", DW, 1704), ("A6", DW, 1703), ("A5", DW, 1705)})
    out = cs.summarize(roots, "min")
    assert out["reserve_argument"] == "A3:double_well:1706,A5:double_well:1706,A6:double_well:1706"
    jobs.main(["--stage", "train", "--scale", "3m", "--version", "min", "--draft", "--reserve", out["reserve_argument"]])
    lines = [l for l in capsys.readouterr().out.splitlines() if "run.py run" in l]
    assert len(lines) == 3 and all("--seed 1706" in l for l in lines)


def test_min_reserve_budget_is_ten_with_priority(tmp_path):
    """§8.2.4：最小版最多 10 条（Jerry 的卡）；超出的先保 A3、A4，再 A5，最后 A6。"""
    cells = [("A3", DW), ("A3", PEND), ("A4", DW), ("A4", PEND), ("A5", DW), ("A6", DW)]
    roots = full_min(tmp_path, {(arm, scene, 1703) for arm, scene in cells})
    out = cs.summarize(roots, "min")                         # 第一轮：6 条 1706，都在额度内
    assert out["reserve_argument"].count("1706") == 6 and out["reserve_budget"]["granted_now"] == 6 and not out["reserve_budget"]["over_budget"]
    assert out["reserve_budget"]["limit"] == 10 == cs.RESERVE_BUDGET["min"] and cs.RESERVE_PRIORITY == ("A3", "A4", "A5", "A6")
    for arm, scene in cells:
        put(tmp_path, arm, scene, 1706, BAD)                 # 1706 全塌缩：第二轮要 6 条 1707，合计 12，超 2 条
    out = cs.summarize(roots, "min")
    b = out["reserve_budget"]
    assert b["already_run"] == 6 and b["granted_now"] == 4
    assert out["reserve_argument"] == "A3:double_well:1707,A3:pendulum:1707,A4:double_well:1707,A4:pendulum:1707"
    assert b["over_budget"] == ["A5:double_well:1707", "A6:double_well:1707"]
    c = cell(out, "A6", DW)
    assert c["over_budget"] and "另批" in c["why"] and "凑不满" in c["conditional_note"] and c["conditional_seeds"] is None
    assert not cell(out, "A3", DW).get("over_budget")
    text = cs.markdown(out)
    assert "额度外" in text and "A6:double_well:1707" in text and "最多 10 条" in text
    # 已经有训练目录、只差检查的替补不再占一次额度
    for arm, scene in cells[:4]:
        put(tmp_path, arm, scene, 1707, OK, check=False)
    out = cs.summarize(roots, "min")
    b = out["reserve_budget"]
    assert b["already_run"] == 10 and b["granted_now"] == 0 and b["over_budget"] == ["A5:double_well:1707", "A6:double_well:1707"]
    assert out["reserve_argument"] == "A3:double_well:1707,A3:pendulum:1707,A4:double_well:1707,A4:pendulum:1707"


def test_full_version_has_no_fixed_budget(tmp_path):
    cells = [("A3", DW), ("A3", PEND), ("A4", DW), ("A4", PEND), ("A5", DW), ("A6", DW)]
    roots = full_min(tmp_path, {(arm, scene, sd) for arm, scene in cells for sd in (1703, 1704)})
    for arm, scene in cells:
        put(tmp_path, arm, scene, 1706, OK)
    out = cs.summarize(roots, "full")                        # 6 条已跑，再要 6 条 1707：完整版不封顶，只提醒
    b = out["reserve_budget"]
    assert b["limit"] is None and b["already_run"] == 6 and b["granted_now"] == 6 and not b["over_budget"] and "另定" in b["note"]
    assert cs.summarize(roots, "min")["reserve_budget"]["over_budget"] == ["A5:double_well:1707", "A6:double_well:1707"]


def test_probe_quantities_are_reported_not_used(tmp_path):
    roots = full_min(tmp_path)
    put(tmp_path, "A3", DW, 1703, OK, over=dict(overall={cs.KEY: OK, "response_amplitude:swap": 1e-9, "response_explained:swap": -3.},
                                                probe=dict(kind="pool4")))
    out = cs.summarize(roots, "min")
    run = next(r for r in out["runs"] if r["arm"] == "A3" and r["scene"] == DW and r["seed"] == 1703)
    assert run["status"] == cs.OK and run["response_amplitude"] == 1e-9 and run["response_explained"] == -3. and run["probe"] is True
    other = next(r for r in out["runs"] if r["arm"] == "A3" and r["scene"] == DW and r["seed"] == 1704)
    assert other["response_amplitude"] is None and other["probe"] is False


def test_gate_before_exam_sheets(tmp_path, capsys):
    """§8.2.1 时点：有训练目录的运行只要有一条没有塌缩判定，闸门退出码 1。"""
    roots = full_min(tmp_path, {("A3", DW, 1704)})
    args = [x for r in roots for x in ("--results", str(r))]
    assert cs.summarize(roots, "min")["complete"] is True
    assert cs.main([*args, "--version", "min", "--require-complete"]) == 0      # 有塌缩不挡：挡的是没判
    assert "all 30 trained runs" in capsys.readouterr().out and not (tmp_path/"out").exists()
    put(tmp_path, "A3", DW, 1706, OK, check=False)           # 替补训练了但没检查
    out = cs.summarize(roots, "min")
    assert out["complete"] is False and out["unjudged"] == [f"A3/{DW}/seed1706（{cs.UNCHECKED}）"]
    assert cs.main([*args, "--version", "min", "--require-complete"]) == 1
    assert "seed1706" in capsys.readouterr().err
    assert "不许出考卷答卷" in cs.markdown(out)
    put(tmp_path, "A3", DW, 1706, OK, over=dict(split="test"))      # 报告不对 = r_col 没有定义，也挡
    assert cs.main([*args, "--version", "min", "--require-complete"]) == 1
    capsys.readouterr()
    for bad in ([*args, "--version", "min"], [*args, "--version", "min", "--require-complete", "--output", str(tmp_path/"o")]):
        with pytest.raises(SystemExit):
            cs.main(bad)
    empty = tmp_path/"empty"/root(tmp_path, "method").name
    empty.mkdir(parents=True)
    assert cs.main(["--results", str(empty), "--version", "min", "--require-complete"]) == 1      # 一条运行都没有，也不放行


# ---- 训练之前：参照预测器的同一个量（预登记 §7 的 15:35 UTC 补注） ----

def ref(tmp, scene, row, r, **over):
    report = dict(kind="action_check", dataset=f"{scene}-2000", split="validation", limit=None, condition=f"reference:{row}", seed=None,
                  job_dir=None, overall={cs.KEY: r, "response_explained:swap": .9}, by_duration={t: {cs.KEY: r*int(t)} for t in ("1", "2", "4", "8")},
                  rows=[{}]*400)
    report.update(over)
    path = tmp/"reference"/f"{scene}-validation"/f"{row}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")


def references(tmp, linear):
    for scene, (r256, r64) in linear.items():
        ref(tmp, scene, "dmdS_r256", r256); ref(tmp, scene, "dmdS_r64", r64)
        for row in ("dmd_noact_r256", "dmd_noact_r64", "mean_frame", "identity", "nn_noact"):
            ref(tmp, scene, row, 0.)
        ref(tmp, scene, "nn", .4)
    return tmp/"reference"


def test_reference_table_flags_scenes_below_the_floor(tmp_path, capsys):
    assert cs.REFERENCE_FLOOR == 0.05 == jobs.REFERENCE_FLOOR and cs.REFERENCE_LINEAR[0] == "dmdS_r256"
    folder = references(tmp_path, {DW: (.257, .2), PEND: (.05, .06)})          # 恰好 0.05 不算低
    out = cs.reference_table(folder)
    assert not out["low"] and not out["problems"] and "0.01 不动" in out["action"]
    assert out["scenes"][DW]["dmdS_r256"] == dict(overall=.257, by_duration={"1": .257, "2": .514, "4": 1.028, "8": 2.056}, windows=400,
                                                    response_explained=.9, gain_main=None)
    assert out["scenes"][PEND]["dmd_noact_r256"]["overall"] == 0 and out["scenes"][DW]["nn"]["overall"] == .4
    ref(tmp_path, PEND, "dmdS_r256", .049)
    ref(tmp_path, DW, "dmdS_r64", .01)
    out = cs.reference_table(folder)
    assert out["low"] == [dict(scene=DW, row="dmdS_r64", overall=.01), dict(scene=PEND, row="dmdS_r256", overall=.049)]
    assert "合并思考" in out["action"] and "之前" in out["action"]
    assert cs.main(["--references", str(folder), "--output", str(tmp_path/"o")]) == 0
    assert "ATTENTION" in capsys.readouterr().err
    text = (tmp_path/"o"/"STAGE1_REFERENCE_SHIFT.md").read_text(encoding="utf-8")
    assert "0.049（低于线）" in text and "0.257 |" in text and json.loads((tmp_path/"o"/"stage1_reference_shift.json").read_text(encoding="utf-8"))["low"]


@pytest.mark.parametrize("row, over, words", [
    ("dmdS_r256", dict(split="test"), "验证段"), ("dmdS_r256", dict(limit=4), "验证段"), ("dmdS_r64", dict(condition="reference:nn"), "不是 reference:dmdS_r64"),
    ("dmdS_r256", dict(dataset=f"{PEND}-2000"), "数据集"), ("dmdS_r256", dict(overall={cs.KEY: None}), "有限非负"),
    ("dmd_noact_r256", dict(overall={cs.KEY: .001}), "应当恰为 0"),
])
def test_reference_table_refuses_wrong_reports(tmp_path, row, over, words):
    folder = references(tmp_path, {DW: (.3, .3)})
    ref(tmp_path, DW, row, .3, **over)
    out = cs.reference_table(folder)
    assert any(words in x for x in out["problems"]) and "0.01 不动" not in out["action"]
    if row.startswith("dmdS"):
        assert row not in out["scenes"][DW]                  # 读不了的不当成“不低于线”


def test_reference_table_missing_rows_and_cli_modes(tmp_path):
    folder = references(tmp_path, {DW: (.3, .3)})
    (folder/f"{DW}-validation"/"dmdS_r256.json").unlink()
    (folder/f"{DW}-validation"/"nn.json").unlink()            # 最近邻那行可有可无
    out = cs.reference_table(folder)
    assert len(out["problems"]) == 1 and "dmdS_r256" in out["problems"][0] and "先补齐" in out["action"]
    assert cs.reference_table(tmp_path/"nothing")["problems"]
    (tmp_path/"empty").mkdir()
    assert cs.reference_table(tmp_path/"empty")["problems"]
    for bad in (["--references", str(folder)], ["--references", str(folder), "--output", str(tmp_path/"o"), "--version", "min"],
                ["--references", str(folder), "--output", str(tmp_path/"o"), "--require-complete"], ["--output", str(tmp_path/"o")]):
        with pytest.raises(SystemExit):
            cs.main(bad)


def test_collapse_table_is_gated_by_the_reference_table(tmp_path, capsys):
    """预登记 §7 补注三：参照表确认之前任何一条运行的 r_col 都不能看。出塌缩表必须先过参照表的闸门，不过就不写文件、不打印 r_col。"""
    roots = full_min(tmp_path, {("A3", DW, 1704)})
    args = [x for r in roots for x in ("--results", str(r))]
    out = tmp_path/"out"
    with pytest.raises(SystemExit):                          # 两个都不给不行
        cs.main([*args, "--version", "min", "--output", str(out)])
    folder = references(tmp_path, {DW: (.3, .3)})            # 单摆没有参照表
    assert cs.main([*args, "--version", "min", "--references", str(folder), "--output", str(out)]) == 1
    err = capsys.readouterr()
    assert PEND in err.err and "没有参照表" in err.err and not out.exists() and "1e-06" not in err.out+err.err and "collapsed" not in err.out
    assert cs.main(["--references", str(folder), "--require-clear", "--scene", DW, "--scene", PEND]) == 1
    assert cs.main(["--references", str(folder), "--require-clear", "--scene", DW]) == 0
    for low in ((.049, .3), (.3, .049)):                     # 两档 dmdS 任一档低于 0.05 都不放行
        references(tmp_path, {DW: (.3, .3), PEND: low})
        assert cs.reference_gate(folder, [DW, PEND]) and cs.main([*args, "--version", "min", "--references", str(folder), "--output", str(out)]) == 1
    references(tmp_path, {DW: (.3, .3), PEND: (.05, .05)})
    ref(tmp_path, PEND, "dmd_noact_r64", .002)               # 不看动作的参照不是 0：工具自检没过
    assert any("应当恰为 0" in x for x in cs.reference_gate(folder, [DW, PEND]))
    assert cs.main([*args, "--version", "min", "--references", str(folder), "--output", str(out)]) == 1 and not out.exists()
    (folder/f"{PEND}-validation"/"dmdS_r64.json").unlink()
    ref(tmp_path, PEND, "dmd_noact_r64", 0.)
    assert any("dmdS_r64" in x for x in cs.reference_gate(folder, [PEND]))
    capsys.readouterr()
    # 显式的“更正已走完”开关：原话记进输出
    assert cs.main([*args, "--version", "min", "--reference-correction-done", "预登记 §9", "--output", str(out)]) == 0
    assert json.loads((out/"stage1_collapse.json").read_text(encoding="utf-8"))["reference_gate"] == dict(overridden=True, note="预登记 §9")
    references(tmp_path, {DW: (.3, .3), PEND: (.05, .05)})
    assert cs.reference_gate(folder, [DW, PEND]) == [] and cs.reference_gate(folder, []) == ["没有要核的场景"]
    assert cs.main([*args, "--version", "min", "--references", str(folder), "--output", str(out)]) == 0
    assert json.loads((out/"stage1_collapse.json").read_text(encoding="utf-8"))["reference_gate"] == dict(
        references=str(folder), scenes=[DW, PEND], clear=True)
    for bad in ([*args, "--version", "min", "--references", str(folder), "--reference-correction-done", "x", "--output", str(out)],
                [*args, "--version", "min", "--require-complete", "--references", str(folder)],
                ["--references", str(folder), "--require-clear"], ["--references", str(folder), "--scene", DW, "--output", str(out)],
                [*args, "--version", "min", "--references", str(folder), "--require-clear", "--scene", DW]):
        with pytest.raises(SystemExit):
            cs.main(bad)


def test_cli_and_markdown(tmp_path, capsys):
    roots = full_min(tmp_path, {("A3", DW, 1704)})
    args = [x for r in roots for x in ("--results", str(r))]
    args += ["--references", str(references(tmp_path, {DW: (.3, .3), PEND: (.2, .2)}))]
    assert cs.main([*args, "--version", "min", "--output", str(tmp_path/"out")]) == 0
    text = (tmp_path/"out"/"STAGE1_COLLAPSE.md").read_text(encoding="utf-8")
    assert "--reserve A3:double_well:1706" in text and "1 / 3 条运行动作通路塌缩" in text and "只用验证段" in text
    saved = json.loads((tmp_path/"out"/"stage1_collapse.json").read_text(encoding="utf-8"))
    assert saved["threshold"] == 0.01 and saved["version"] == "min" and saved["reserve_seeds"] == [1706, 1707]
    put(tmp_path, "A3", DW, 1706, .5)
    (root(tmp_path, "method")/"action-check"/PEND/"seed1705"/"transformer_consistency.json").unlink()
    assert cs.main([*args, "--version", "min", "--output", str(tmp_path/"out")]) == 0      # 补完再跑：同一个目录，覆盖
    table = json.loads((tmp_path/"out"/"r_col.json").read_text(encoding="utf-8"))          # 考卷相对判分读的格式
    assert set(table) == {DW, PEND} and set(table[DW]) == {"A1", "A2", "A3", "A4", "A5", "A6"} and set(table[PEND]) == {"A1", "A2", "A3", "A4"}
    assert table[DW]["A3"] == {"1703": OK, "1704": BAD, "1705": OK, "1706": .5} and table[PEND]["A4"]["1705"] is None
    with pytest.raises(SystemExit):
        cs.main(["--results", str(roots[0]), "--results", str(roots[0]), "--version", "min", "--reference-correction-done", "x",
                 "--output", str(tmp_path/"o2")])


@pytest.mark.parametrize("statuses, control, want", [
    ({1703: cs.OK, 1704: cs.OK, 1705: cs.OK}, True, (None, [1703, 1704, 1705])),
    ({1703: cs.COLLAPSED, 1704: cs.OK, 1705: cs.OK}, True, (1706, None)),
    ({1703: cs.COLLAPSED, 1704: cs.OK, 1705: cs.OK, 1706: cs.COLLAPSED}, True, (1707, None)),
    ({1703: cs.COLLAPSED, 1704: cs.OK, 1705: cs.OK, 1706: cs.COLLAPSED, 1707: cs.COLLAPSED}, True, (None, None)),
    ({1703: cs.COLLAPSED, 1704: cs.COLLAPSED, 1705: cs.OK, 1706: cs.OK}, True, (1707, None)),
    ({1703: cs.COLLAPSED, 1704: cs.COLLAPSED, 1705: cs.OK, 1706: cs.OK, 1707: cs.COLLAPSED}, True, (None, None)),
    ({1703: cs.COLLAPSED, 1704: cs.COLLAPSED, 1705: cs.OK, 1706: cs.OK, 1707: cs.OK}, True, (None, [1705, 1706, 1707])),
    ({1703: cs.COLLAPSED, 1704: cs.COLLAPSED, 1705: cs.COLLAPSED}, True, (None, None)),
    ({1703: cs.COLLAPSED, 1704: cs.OK, 1705: cs.OK, 1706: cs.OK, 1707: cs.OK}, True, (None, [1704, 1705, 1706])),   # 最先的三条
    ({1703: cs.COLLAPSED, 1704: cs.OK, 1705: cs.OK}, False, (None, None)),
    ({1703: cs.OK, 1704: cs.OK}, True, (None, None)),
    # 补注四第 20 条：训练发散（不适用）不触发替补；原始运行里有发散的不补、不出条件版；替补自己发散也停
    ({1703: cs.DIVERGED, 1704: cs.OK, 1705: cs.OK}, True, (None, None)),
    ({1703: cs.DIVERGED, 1704: cs.COLLAPSED, 1705: cs.OK}, True, (None, None)),
    ({1703: cs.DIVERGED, 1704: cs.COLLAPSED, 1705: cs.OK, 1706: cs.OK, 1707: cs.OK}, True, (None, None)),
    ({1703: cs.DIVERGED, 1704: cs.OK, 1705: cs.OK}, False, (None, None)),
    ({1703: cs.COLLAPSED, 1704: cs.OK, 1705: cs.OK, 1706: cs.DIVERGED}, True, (None, None)),
    ({1703: cs.COLLAPSED, 1704: cs.OK, 1705: cs.OK, 1706: cs.DIVERGED, 1707: cs.OK}, True, (None, None)),
    ({1703: cs.COLLAPSED, 1704: cs.COLLAPSED, 1705: cs.OK, 1706: cs.OK, 1707: cs.DIVERGED}, True, (None, None)),
    ({1703: cs.COLLAPSED, 1704: cs.OK, 1705: cs.OK, 1706: cs.OK, 1707: cs.DIVERGED}, True, (None, [1704, 1705, 1706])),   # 已经凑满，没用到的那条不管
])
def test_plan_table(statuses, control, want):
    got = cs.plan(statuses, control)
    assert (got["next_reserve"], got["conditional_seeds"]) == want


# ---- 训练发散、没有选中检查点的运行（预登记 §7 补注四第 20 条，16:31 UTC） ----

def diverge(tmp, arm, scene, seed, failed=True, over=None):
    """一条训练发散的运行：训练目录里的 FAILED.json（failed）和动作检查工具写的状态文件。"""
    a = jobs.ARMS[arm]
    base = root(tmp, a.root)
    run = base/scene/f"seed{seed}"/a.condition
    (run/"job"/"training").mkdir(parents=True, exist_ok=True)
    if failed:
        (run/"job"/"training"/"FAILED.json").write_text(json.dumps(dict(condition=a.condition, completed_updates=4200, best=None,
                                                                        error_type="ValueError", error="updated parameter is nonfinite")), encoding="utf-8")
    report = dict(kind="action_check", status=cs.DIVERGED_STATUS, dataset=f"{scene}-2000", split="validation", limit=None,
                  condition=a.condition, seed=seed, job_dir=str(run), overall=None,
                  failure=dict(error_type="ValueError", error="updated parameter is nonfinite", completed_updates=4200))
    report.update(over or {})
    path = base/"action-check"/scene/f"seed{seed}"/f"{a.condition}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_diverged_run_is_settled_not_applicable(tmp_path, capsys):
    """(a) 算已判，闸门不因它退出；(b) r_col.json 写 null 并进 diverged.json；(c) 不触发替补，这个对照不出条件版。"""
    roots = full_min(tmp_path, {("A3", DW, 1704)})
    diverge(tmp_path, "A3", DW, 1705)
    diverge(tmp_path, "A1", PEND, 1703)
    out = cs.summarize(roots, "min")
    run = next(r for r in out["runs"] if (r["arm"], r["scene"], r["seed"]) == ("A3", DW, 1705))
    assert run["status"] == cs.DIVERGED and run["r_col"] is None and run["failure"]["completed_updates"] == 4200
    assert out["complete"] is True and out["unjudged"] == [] and not out["problems"]
    assert out["diverged"] == [["A1", PEND, 1703], ["A3", DW, 1705]]
    c = cell(out, "A3", DW)                                  # 一条塌缩、一条发散：不补替补，不出条件版；标注只数判过的
    assert c["next_reserve"] is None and c["conditional_seeds"] is None and "不补替补" in c["why"] and "补注四" in c["why"]
    assert c["annotation"] == f"A3 在 {DW} 的 1 / 2 条运行动作通路塌缩" and out["reserve_argument"] is None
    assert cell(out, "A1", PEND)["annotation"] is None and "不替补" in cell(out, "A1", PEND)["why"]
    assert out["observation"]["TF（A3、A4、A5）"] == dict(runs=14, collapsed=1) and out["observation"]["LF（A1、A2）"] == dict(runs=11, collapsed=0)
    assert cs.r_col_file(out)[DW]["A3"] == {"1703": OK, "1704": BAD, "1705": None}
    assert cs.diverged_file(out) == [["A1", PEND, 1703], ["A3", DW, 1705]]
    text = cs.markdown(out)
    assert "训练发散、没有选中检查点的运行" in text and "updated parameter is nonfinite" in text and "不许出考卷答卷" not in text
    args = [x for r in roots for x in ("--results", str(r))]
    assert cs.main([*args, "--version", "min", "--require-complete"]) == 0
    assert "2 of them diverged" in capsys.readouterr().out
    refs = str(references(tmp_path, {DW: (.3, .3), PEND: (.2, .2)}))
    assert cs.main([*args, "--version", "min", "--references", refs, "--output", str(tmp_path/"out")]) == 0
    assert json.loads((tmp_path/"out"/"diverged.json").read_text(encoding="utf-8")) == [["A1", PEND, 1703], ["A3", DW, 1705]]
    assert json.loads((tmp_path/"out"/"r_col.json").read_text(encoding="utf-8"))[PEND]["A1"]["1703"] is None


def test_no_diverged_run_writes_an_empty_list(tmp_path):
    roots = full_min(tmp_path)
    args = [x for r in roots for x in ("--results", str(r))]
    refs = str(references(tmp_path, {DW: (.3, .3), PEND: (.2, .2)}))
    assert cs.main([*args, "--version", "min", "--references", refs, "--output", str(tmp_path/"out")]) == 0
    assert json.loads((tmp_path/"out"/"diverged.json").read_text(encoding="utf-8")) == []      # null 且不在这张表里 = 未知，要补算


@pytest.mark.parametrize("failed, over, words", [
    (False, {}, "没有 FAILED.json"),                                         # 发散只认训练留下的失败记录
    (True, dict(overall={cs.KEY: .3}), "却带了 overall"),
    (True, dict(failure=None), "没有失败记录的摘要"),
    (True, dict(failure=dict(error="x")), "没有失败记录的摘要"),
    (True, dict(split="test"), "塌缩只用验证段判"),
    (True, dict(seed=1704), "种子 1704 不是 1705"),
    (True, dict(status="training_incomplete"), "只认没有 status"),
    (True, dict(status="training_stopped_early"), "只认没有 status"),            # 别的状态不认：不当成发散，也不当成未塌缩
    # 预登记 v1.2 补注五第 27 条 (a)：三条同时成立才是发散；别的失败是没跑完，要重跑
    (True, dict(failure=dict(error_type="RuntimeError", error="CUDA out of memory; nonfinite", completed_updates=4200)), "不是发散"),
    (True, dict(failure=dict(error_type="ValueError", error="training report changed", completed_updates=4200)), "不是发散"),
    (True, dict(failure=dict(error_type="ValueError", error="nonfinite JEPA loss", completed_updates=0)), "不是发散"),
    (True, dict(failure=dict(error_type="ValueError", error="nonfinite JEPA loss")), "不是发散"),
    (True, dict(failure=dict(error_type="ValueError", error="nonfinite JEPA loss", completed_updates=True)), "不是发散"),
    (True, dict(failure=dict(error_type="ConsistencyTooWeak", error="一致性太弱", completed_updates=1000)), "不是发散"),
    (True, dict(status=cs.STOPPED_STATUS), "不是 ConsistencyTooWeak"),  # (b) 只认 ConsistencyTooWeak
])
def test_wrong_diverged_files_are_undefined_and_block_the_gate(tmp_path, capsys, failed, over, words):
    roots = full_min(tmp_path)
    diverge(tmp_path, "A3", DW, 1705, failed=failed, over=over)
    out = cs.summarize(roots, "min")
    run = next(r for r in out["runs"] if (r["arm"], r["scene"], r["seed"]) == ("A3", DW, 1705))
    assert run["status"] == cs.UNDEFINED and run["r_col"] is None and any(words in p for p in out["problems"]), out["problems"]
    assert out["diverged"] == [] and out["complete"] is False
    assert cs.main([*[x for r in roots for x in ("--results", str(r))], "--version", "min", "--require-complete"]) == 1
    capsys.readouterr()


def test_failure_record_without_the_status_file_is_still_unchecked(tmp_path):
    """(d) 没跑完、或有失败记录但动作检查那一行还没跑：照旧“未检查”，不自己认成发散。"""
    roots = full_min(tmp_path)
    path = diverge(tmp_path, "A4", PEND, 1704)
    path.unlink()
    out = cs.summarize(roots, "min")
    assert out["unjudged"] == [f"A4/{PEND}/seed1704（{cs.UNCHECKED}）"] and out["diverged"] == [] and out["complete"] is False
    assert "先补齐" in cell(out, "A4", PEND)["why"]


def test_status_ok_is_read_like_a_plain_report(tmp_path):
    roots = full_min(tmp_path)
    put(tmp_path, "A3", DW, 1703, BAD, status="ok")
    out = cs.summarize(roots, "min")
    assert next(r for r in out["runs"] if (r["arm"], r["scene"], r["seed"]) == ("A3", DW, 1703))["status"] == cs.COLLAPSED


def test_diverged_original_with_unjudged_others_and_diverged_reserve(tmp_path):
    roots = full_min(tmp_path, {("A3", DW, 1703), ("A6", DW, 1703)})
    diverge(tmp_path, "A3", DW, 1704)
    (root(tmp_path, "method")/"action-check"/DW/"seed1705"/"matched_transformer.json").unlink()
    diverge(tmp_path, "A6", DW, 1706)                        # 替补自己发散：停，不再补 1707
    out = cs.summarize(roots, "min")
    c = cell(out, "A3", DW)
    assert c["next_reserve"] is None and "[1705] 还没有塌缩判定" in c["why"] and out["complete"] is False
    c = cell(out, "A6", DW)
    assert c["next_reserve"] is None and c["conditional_seeds"] is None and "替补 1706 训练发散" in c["why"]
    assert out["reserve_argument"] is None and ["A6", DW, 1706] in out["diverged"]
    assert out["observation_reserve"] == dict(runs=0, collapsed=0)


def test_early_check_stop_is_settled_with_its_own_label(tmp_path, capsys):
    """补注五第 27 条 (b)：ConsistencyTooWeak 不重跑，各处照发散的运行办，标签单列，单写一份 stopped_early.json，并提醒要上报。"""
    roots = full_min(tmp_path, {("A4", DW, 1704)})
    stop = dict(status=cs.STOPPED_STATUS, failure=dict(error_type="ConsistencyTooWeak", error="一致性太弱：第 1000 步", completed_updates=1000))
    diverge(tmp_path, "A4", DW, 1705, over=stop)
    diverge(tmp_path, "A3", PEND, 1703)
    out = cs.summarize(roots, "min")
    run = next(r for r in out["runs"] if (r["arm"], r["scene"], r["seed"]) == ("A4", DW, 1705))
    assert run["status"] == cs.STOPPED and run["r_col"] is None and out["complete"] is True and not out["problems"]
    assert out["stopped_early"] == [["A4", DW, 1705]] and out["diverged"] == [["A3", PEND, 1703]]
    c = cell(out, "A4", DW)
    assert c["next_reserve"] is None and c["conditional_seeds"] is None and "提前检查停止" in c["why"] and "不补替补" in c["why"]
    assert cs.stopped_file(out) == [["A4", DW, 1705]] and cs.diverged_file(out) == [["A3", PEND, 1703]]
    text = cs.markdown(out)
    assert "报“合并思考”线程和 Jerry" in text and "提前检查停止，ConsistencyTooWeak" in text and "训练发散，ValueError" in text
    args = [x for r in roots for x in ("--results", str(r))]
    assert cs.main([*args, "--version", "min", "--require-complete"]) == 0
    capsys.readouterr()
    refs = str(references(tmp_path, {DW: (.3, .3), PEND: (.2, .2)}))
    assert cs.main([*args, "--version", "min", "--references", refs, "--output", str(tmp_path/"out")]) == 0
    io = capsys.readouterr()
    assert "ATTENTION" in io.err and f"A4/{DW}/seed1705" in io.err and "1 diverged, 1 stopped early" in io.out
    assert json.loads((tmp_path/"out"/"stopped_early.json").read_text(encoding="utf-8")) == [["A4", DW, 1705]]
    assert json.loads((tmp_path/"out"/"diverged.json").read_text(encoding="utf-8")) == [["A3", PEND, 1703]]
    # 替补运行提前检查停止：同样停，而且算进额度
    put(tmp_path, "A3", DW, 1703, BAD)
    diverge(tmp_path, "A3", DW, 1706, over=stop)
    out = cs.summarize(roots, "min")
    assert cell(out, "A3", DW)["next_reserve"] is None and "替补 1706 提前检查停止" in cell(out, "A3", DW)["why"]
    assert out["reserve_budget"]["already_run"] == 1

"""Stage 1 正式任务表（P5，docs/segments/STAGE1.md）：tools/make_stage1_jobs.py 和 tools/summarize_stage1.py。

核：① 场景口径（逐轨迹参数、2.1、按系统分 pair / 单帧复制、留出参数段只换 prand）；② 臂、种子、场景的条数和结果目录不撞；
③ 每条 run.py 命令带它那个根的开关（和阶梯方法臂、多分辨率臂逐字相同），根目录名就是 run.py 给的变体标签；
④ 每条 run.py 行都能过 run.py 的参数解析和放行检查（P4/P6 即 TIERB 已合入：A3、A4、A6、identity 在整体流档位根里放行）；
⑤ 不写 --draft 时有未就绪的行就报错；⑥ 汇总的配对、2×2 分解和准入。
"""
import importlib.util
import os
import shlex
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from po_jepa import variants
from po_jepa.runtime import checks

from test_inv_readout_inverse import ENVS

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("encode", "reference", "train", "collapse", "heldout", "space", "exam")


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"s1_{name}", ROOT/"tools"/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT/"tools"))
    spec.loader.exec_module(module)
    return module


jobs = _tool("make_stage1_jobs")


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env.update(PYTHONPATH=str(ROOT/"src"))
    return env


def _jobs(*args, ok=True):
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/make_stage1_jobs.py"), *args], env=_env(), capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stderr
    return r.stdout.splitlines() if ok else r.stderr


def _draft(stage, *extra, scale="3m", third="bouncing_balls"):
    return _jobs("--stage", stage, "--scale", scale, *(("--third", third) if third else ()), "--draft", *extra)


PIN = "python tools/make_stage1_jobs.py --pin-sources "
ANSWER = "python tools/exam_answer.py "


def _commands(lines, pin=False):
    """草稿里的命令（去掉 PENDING 前缀）和它依赖的未就绪项。每个阶段开头钉训练源码的那一行默认不算（另有测试），pin=True 时留着。"""
    out = []
    for line in lines:
        if line.startswith(jobs.DRAFT_PREFIX+"["):
            keys, _, command = line[len(jobs.DRAFT_PREFIX)+1:].partition("] ")
            out.append((command, set(keys.split(","))))
        elif line and not line.startswith("#"):
            out.append((line, set()))
    return out if pin else [(c, k) for c, k in out if not c.startswith(PIN)]


def _encoder_known():
    try:
        variants.parse("double_well", "encoder=vjepa21")
    except ValueError:
        return False
    return True


# ---------- 1. 场景口径 ----------

def test_scene_conventions():
    for system in jobs.SCENES:
        name = jobs.scene_name(system)
        items = dict(i.split("=", 1) for i in name.partition("~")[2].split(","))
        assert items["encoder"] == "vjepa21" and items["prand"] == "train", name
        assert (items.get("tubelet") == "pair") == (system in jobs.PAIR_SYSTEMS), name    # 一帧看不出速度的系统两帧成对
        assert "gain" not in items, name                     # drive 逐轨迹抽，取代 gain=4（PRAND §3）
    assert jobs.scene_name("push").endswith("policy=goal,prand=train")      # 2026-12-05 场景修正：推方块按 goal 策略
    assert set(jobs.FIXED_SCENES) | set(jobs.THIRD_SCENES) == set(jobs.SCENES) and not set(jobs.FIXED_SCENES) & set(jobs.THIRD_SCENES)


@pytest.mark.parametrize("system", tuple(jobs.SCENES))
def test_heldout_only_changes_prand(system):
    base = dict(i.split("=", 1) for i in jobs.scene_name(system).partition("~")[2].split(","))
    for h in jobs.HELDOUT:
        other = dict(i.split("=", 1) for i in jobs.scene_name(system, h).partition("~")[2].split(","))
        assert {k for k in base if base[k] != other.get(k)} == {"prand"} and set(base) == set(other)
        assert other["prand"] in variants.PRAND_MODES and other["prand"] != "train" and system in variants.PRAND


@pytest.mark.parametrize("system", tuple(jobs.SCENES))
def test_canonical_order_matches_variants_once_encoder_is_known(system):
    """ENC21 合入前手工把 encoder 排在最前；合入后必须和 variants.format 一字不差。"""
    if not _encoder_known():
        pytest.skip("ENC21 没合入：variants 还不认 encoder")
    name = jobs.scene_name(system)
    assert name.partition("~")[2] == variants.format(system, variants.parse(system, name.partition("~")[2]))


@pytest.mark.parametrize("version", (("--third", "bouncing_balls"), ("--third", "push"), ("--version", "min")))
def test_every_encoded_dataset_is_valid_once_encoder_is_known(version):
    """编码、留出、空间三段里每个要编码的数据集：variants 认得（parse + validate）、调节项串是规范写法、带 encoder=vjepa21、
    pair / 单帧复制按系统分对、空间采样和留出参数的只编码测试段。ENC21 合入前 variants 不认 encoder，跳过
    （2026-12-16 在 ENC21 6c12fe4 的合并试验树上核过：三种版本共 20 个数据集全部通过）。"""
    if not _encoder_known():
        pytest.skip("ENC21 没合入：variants 还不认 encoder")
    seen = set()
    for stage in ("encode", "heldout", "space"):
        for command, _ in _commands(_jobs("--stage", stage, "--scale", "3m", "--draft", *version)):
            if not command.startswith("python tools/encode_v7.py "):
                continue
            argv = shlex.split(command)
            get = lambda k, d=None: argv[argv.index(k)+1] if k in argv else d     # noqa: E731
            system, text, splits = get("--system"), get("--variant"), get("--splits", "train,validation,test")
            seen.add((system, text))
            v = variants.parse(system, text)
            variants.validate(system, v)
            assert variants.format(system, v) == text, command
            assert v.encoder == "vjepa21" and (v.tubelet == "pair") == (system in jobs.PAIR_SYSTEMS), command
            assert (splits == "test") == (v.prand != "train" or v.changes_space()), command
            assert get("--output").endswith(f"/{system}~{text}-{get('--trajectories')}"), command
    scenes = 2 if version[0] == "--version" else 3
    assert len(seen) == scenes*(1+len(jobs.HELDOUT)+len(jobs.NATIVE))


# ---------- 2. 条数、种子、目录 ----------

@pytest.mark.parametrize("version,seeds", (("full", (1703, 1704, 1705)),))
def test_train_counts(version, seeds):
    lines = _commands(_draft("train", "--version", version))
    runs = [c for c, _ in lines if c.startswith("python run.py run ")]
    trainings = [c for c in runs if "--condition identity" not in c]
    # A1–A4、A6、A7 三个场景，A5 只 DW
    assert len(trainings) == (6*3+1)*len(seeds)
    for name, arm in jobs.ARMS.items():
        mine = [c for c in trainings if f"/{arm.condition} " in c+" " and jobs.root_dir("../results-stage1", "3m", arm.root)+"/" in c]
        assert len(mine) == (1 if arm.scenes else 3)*len(seeds), name
        if arm.scenes:
            assert all("--system double_well " in c for c in mine)
    seen = {int(shlex.split(c)[shlex.split(c).index("--seed")+1]) for c in trainings}
    assert seen == set(seeds)
    identity = [c for c in runs if "--condition identity" in c]
    assert len(identity) == 3+3+1 and all(f"--seed {seeds[0]} " in c for c in identity)     # 两个方法根各 3 个场景，-mr1 根只 DW
    outs = [shlex.split(c)[shlex.split(c).index("--output")+1] for c in runs]
    assert len(outs) == len(set(outs))


def test_min_version_is_two_scenes_a1_to_a6_three_seeds():
    """最小版：双井、单摆 × A1–A4 × 3 + A5（只双井）× 3（12:20 UTC 暂定，27 条）+ A6（只双井）× 3
    （Jerry 12-16 15:13 UTC 卡上定，新增算力已同意）= 30 条训练；不收 --third。"""
    assert jobs.STAGES == STAGES
    lines = _commands(_draft("train", "--version", "min", third=None))
    runs = [c for c, _ in lines if c.startswith("python run.py run ")]
    trainings = [c for c in runs if "--condition identity" not in c]
    assert len(trainings) == 30
    assert not any(s in c for c in runs for s in jobs.THIRD_SCENES)
    conditions = {shlex.split(c)[shlex.split(c).index("--condition")+1] for c in trainings}
    assert conditions == {jobs.ARMS[x].condition for x in ("A1", "A2", "A3", "A4", "A5", "A6")}
    a6 = [c for c in trainings if f"--condition {jobs.ARMS['A6'].condition} " in c]
    assert len(a6) == 3 and all("--system double_well " in c for c in a6)                      # A6 在最小版只双井
    for stage, per_run in (("heldout", len(jobs.HELDOUT)), ("space", len(jobs.NATIVE)), ("collapse", 1), ("exam", 1+len(jobs.HELDOUT))):
        mine = [c for c, _ in _commands(_draft(stage, "--version", "min", third=None))
                if f"/{jobs.ARMS['A6'].condition}" in c and "encode_v7" not in c]
        assert len(mine) == 3*per_run and all("double_well~" in c and "pendulum" not in c for c in mine), stage
    full = [c for c, _ in _commands(_draft("train")) if f"--condition {jobs.ARMS['A6'].condition} " in c]
    assert len(full) == 9                                                                       # 完整版 A6 三个场景
    assert not any(jobs.root_dir("../results-stage1", "3m", "dg") in c for c, _ in lines)        # A7 的根不建
    assert {int(shlex.split(c)[shlex.split(c).index("--seed")+1]) for c in trainings} == {1703, 1704, 1705}
    assert len([c for c in runs if "--condition identity" in c]) == 2+1
    assert not any("judge_stage1.py" in c for c, _ in lines)        # 判定要读塌缩标记：在 collapse 阶段（v1.1 §8.2）
    judge = [c for c, _ in _commands(_draft("collapse", "--version", "min", third=None)) if "judge_stage1.py" in c]
    assert len(judge) == 1 and "--version min" in judge[0] and "--supplement" not in judge[0]     # 只跑最小版：正式结论
    full = [c for c, _ in _commands(_draft("collapse")) if "judge_stage1.py" in c]
    assert sorted(c.split("--version ")[1].split()[0] for c in full) == ["full", "min"]     # 补注 (4)：两份都报
    assert all(("--supplement" in c) == ("--version min" in c) for c in full)                 # 完整版里 min 那份是补充
    tables = {_arg(c, "--version"): _arg(c, "--output") for c, _ in _commands(_draft("collapse"))
              if c.startswith("python tools/collapse_stage1.py ") and "--version" in c}
    for c in full:                                           # 读的就是同版本塌缩表写的那个 r_col.json（考卷判分读同一个）
        assert _arg(c, "--r-col") == f"{tables[_arg(c, '--version')]}/r_col.json"
    for c in full+judge:                                     # 判分工具自己的参数解析器认这些参数
        argv = shlex.split(c)[2:]
        assert "--r-col" in argv and "--output" in argv and argv.count("--results") in (2, 3)


def test_min_version_refuses_a_third_scene_and_full_needs_one():
    assert "不收 --third" in _jobs("--stage", "train", "--scale", "3m", "--version", "min", "--third", "push", "--draft", ok=False)
    assert "要 --third" in _jobs("--stage", "train", "--scale", "3m", "--draft", ok=False)


def test_min_version_builds_explicit_extra_arms():
    lines = _commands(_draft("train", "--version", "min", "--arms", "A1,A6,A7", third=None))
    trainings = [c for c, _ in lines if c.startswith("python run.py run ") and "--condition identity" not in c]
    assert len(trainings) == (2+1+2)*3          # A1、A7 两个场景，A6 只双井


# ---------- 动作通路塌缩检查和替补种子（预登记 v1.1 §8.2，12-16 15:26 UTC 冻结；Jerry 15:13 UTC） ----------

def _arg(command, name):
    argv = shlex.split(command)
    return argv[argv.index(name)+1]


def test_reference_stage_lines():
    """编码之后、训练之前：每个场景一份验证段真值、一个训练段探针、参照预测器的拟合和动作检查、一张汇总表。
    只等 2.1 特征（不等臂定稿）：不读任何 Stage 1 模型。"""
    for version, third, scenes in (("min", None, 2), ("full", "push", 3)):
        lines = _commands(_draft("reference", "--version", version, third=third))
        truth = [c for c, _ in lines if c.startswith("python tools/action_check.py truth ")]
        probe = [c for c, _ in lines if c.startswith("python tools/action_check.py probe ")]
        fit = [c for c, _ in lines if c.startswith("python tools/reference_predictors.py fit ")]
        check = [c for c, _ in lines if c.startswith("python tools/reference_predictors.py action-check ")]
        table = [c for c, _ in lines if c.startswith("python tools/collapse_stage1.py --references ")]
        assert [len(x) for x in (truth, probe, fit, check, table)] == [scenes]*4+[1] and len(lines) == 4*scenes+1
        assert all(k == ({"ENC21"} & set(jobs.PENDING)) for _, k in lines)
        assert all("--split validation" in c and "--split test" not in c and "--limit" not in c for c in truth+check)
        assert not any("--job" in c or "/seed17" in c for c, _ in lines)                      # 不碰任何训练
        for c in check:
            scene = _arg(c, "--features").rsplit("/", 1)[1][:-len("-2000")]
            assert _arg(c, "--truth") in [_arg(x, "--output") for x in truth] and _arg(c, "--truth").endswith(f"/truth/{scene}-validation.json")
            assert _arg(c, "--probe") in [_arg(x, "--output") for x in probe] and _arg(c, "--probe").endswith(f"/probe/{scene}")
            assert _arg(c, "--fit") in [_arg(x, "--output") for x in fit]
            assert _arg(c, "--output-dir") == f"{_arg(table[0], '--references')}/{scene}-validation"      # 汇总工具读的位置
            (made,) = [x for x in fit if _arg(x, "--output") == _arg(c, "--fit")]              # 数据集由拟合带过来
            assert f"--system {scene.partition('~')[0]} --variant {scene.partition('~')[2]} --trajectories 2000" in made
        for c in probe+fit:
            assert "--split" not in c and "--trajectories 2000" in c                          # 探针和拟合用训练段（工具自己定）
    assert "--reserve 不用于 reference" in _jobs("--stage", "reference", "--scale", "3m", "--version", "min", "--draft", "--reserve",
                                              "A3:double_well:1706", ok=False)


@pytest.mark.parametrize("stage", ["reference", "collapse"])
def test_action_tool_lines_parse_with_the_tools_own_parsers(stage):
    """任务表里动作检查、参照预测器的每条命令，用工具自己的参数解析器过一遍（多给、少给、给错参数都会在这里报出来）。"""
    parsers = {"action_check.py": _tool("action_check")._parse, "reference_predictors.py": _tool("reference_predictors")._parse}
    seen = set()
    for c, _ in _commands(_draft(stage)):
        argv = shlex.split(c)
        name = argv[1].rsplit("/", 1)[1]
        if name in parsers:
            a = parsers[name](argv[2:])
            seen.add((name, a.command))
            if a.command in ("run", "truth", "action-check"):
                assert a.split == "validation" and a.limit is None
            if a.command in ("run", "action-check"):
                assert a.probe is not None and a.truth is not None
    assert seen == ({("action_check.py", "truth"), ("action_check.py", "probe"), ("reference_predictors.py", "fit"),
                     ("reference_predictors.py", "action-check")} if stage == "reference" else {("action_check.py", "run")})
def test_collapse_stage_lines():
    lines = _commands(_draft("collapse", "--version", "min", third=None))
    run = [c for c, _ in lines if c.startswith("python tools/action_check.py run ")]
    table = [c for c, _ in lines if c.startswith("python tools/collapse_stage1.py ") and "--version" in c]
    assert len(run) == 30 and len(table) == 1 and "--version min" in table[0] and len(lines) == 33      # 加闸门和判定
    # 硬闸门（预登记 §7 补注三）：第一条命令核参照表；出塌缩表的那条也带参照表（工具里再核一遍，不过就不写、不打印 r_col）
    gate, _ = lines[0]
    reference = next(c for c, _ in _commands(_draft("reference", "--version", "min", third=None)) if "--references" in c)
    assert gate.startswith("python tools/collapse_stage1.py --references ") and "--require-clear" in gate
    assert _arg(gate, "--references") == _arg(reference, "--references") == _arg(table[0], "--references")
    scenes = [x for i, x in enumerate(shlex.split(gate)) if shlex.split(gate)[i-1] == "--scene"]
    assert scenes == sorted({_arg(c, "--features").rsplit("/", 1)[1][:-len("-2000")] for c in run}) and len(scenes) == 2
    assert "--reference-correction-done" not in " ".join(c for c, _ in lines)                # 开关只能人手加
    assert all("--split validation" in c and "--split test" not in c for c in run)      # 只用验证段，测试段不碰
    assert all("--limit" not in c for c in run)
    outs = [_arg(c, "--output") for c in run]
    assert len(outs) == len(set(outs))
    # 真值和探针是 reference 阶段（训练之前）写的那两份
    before = [c for c, _ in _commands(_draft("reference", "--version", "min", third=None))]
    truths = {_arg(c, "--output") for c in before if c.startswith("python tools/action_check.py truth ")}
    probes = {_arg(c, "--output") for c in before if c.startswith("python tools/action_check.py probe ")}
    assert {_arg(c, "--truth") for c in run} == truths and {_arg(c, "--probe") for c in run} == probes
    trained = {shlex.split(c)[shlex.split(c).index("--output")+1] for c, _ in _commands(_draft("train", "--version", "min", third=None))
               if c.startswith("python run.py run ") and "--condition identity" not in c}
    assert {shlex.split(c)[shlex.split(c).index("--job")+1] for c in run} == trained                # 每条训练都查，我方臂也查
    for c in run:
        argv = shlex.split(c)
        job, out = argv[argv.index("--job")+1], argv[argv.index("--output")+1]
        root, scene, seed, condition = job.rsplit("/", 3)
        assert out == f"{root}/action-check/{scene}/{seed}/{condition}.json"                      # collapse_stage1.py 读的位置
        assert argv[argv.index("--truth")+1].endswith(f"/truth/{scene}-validation.json")
        assert argv[argv.index("--probe")+1].endswith(f"/probe/{scene}")
        assert argv[argv.index("--features")+1].endswith(f"/{scene}-2000")
    assert all(("ACTRUN" in k) == ("ACTRUN" in jobs.PENDING and c.startswith("python tools/action_check.py run ")) for c, k in lines)
    assert "PREREG-V11" not in jobs.PENDING                  # v1.1 已冻结（15:26 UTC）
    full = [c for c, _ in _commands(_draft("collapse")) if c.startswith("python tools/collapse_stage1.py ") and "--version" in c]
    assert sorted(c.split("--version ")[1].split()[0] for c in full) == ["full", "min"]


def test_collapse_tool_reads_where_the_table_writes(tmp_path):
    """任务表写的动作检查输出路径，就是 collapse_stage1.py 读的路径（用合成报告走一遍）。"""
    import json
    cs = _tool("collapse_stage1")
    lines = _commands(_jobs("--stage", "collapse", "--scale", "3m", "--version", "min", "--draft", "--results", str(tmp_path)))
    roots = set()
    for c, _ in lines:
        if not c.startswith("python tools/action_check.py run "):
            continue
        argv = shlex.split(c)
        job, out = Path(argv[argv.index("--job")+1]), Path(argv[argv.index("--output")+1])
        job.mkdir(parents=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(kind="action_check", split="validation", limit=None, condition=job.name, seed=int(job.parent.name[4:]),
                                       dataset=f"{job.parent.parent.name}-2000", job_dir=str(job), overall={"relative_shift:swap": .3})), encoding="utf-8")
        roots.add(job.parents[2])
    got = cs.summarize(sorted(roots), "min")
    assert len(got["runs"]) == 30 and not got["problems"] and all(r["status"] == cs.OK for r in got["runs"])


def test_reserve_lines_follow_the_original_runs():
    """替补运行：配置和原运行完全相同，只换种子；不重新标定、不重跑 identity、不重新编码。"""
    def strip(c, seed):
        return c.replace(f"--seed {seed} ", "--seed N ").replace(f"/seed{seed}/", "/seedN/").replace(f"_seed{seed}.npz", "_seedN.npz")
    reserve = "A3:double_well:1706,A6:double_well:1707,A5:double_well:1706"
    for stage in ("train", "collapse", "heldout", "space", "exam"):
        original = [c for c, _ in _commands(_draft(stage, "--version", "min", third=None))]
        extra = [(c, k) for c, k in _commands(_draft(stage, "--version", "min", "--reserve", reserve, third=None))]
        per_run = [c for c, _ in extra if "/seed170" in c]
        assert per_run and all("/seed1706/" in c or "/seed1707/" in c for c in per_run), stage
        assert not any(w in c for c, _ in extra for w in ("calibrate", "run.py check", "--condition identity", "/identity", "encode_v7",
                                                           "action_check.py truth")), stage
        base = {strip(c, 1703) for c in original if "/seed1703/" in c}
        assert {strip(c, 1706 if "/seed1706/" in c else 1707) for c in per_run} <= base, stage
    n = len([c for c, _ in _commands(_draft("train", "--version", "min", "--reserve", reserve, third=None)) if c.startswith("python run.py run ")])
    assert n == 3
    held = [c for c, _ in _commands(_draft("heldout", "--version", "min", "--reserve", reserve, third=None)) if "run.py transfer" in c]
    assert len(held) == 2*len(jobs.HELDOUT) and not any("-mr1/" in c for c in held)           # A5 不进留出段


@pytest.mark.parametrize("reserve, words", [
    ("A1:double_well:1706", "只收对照臂"), ("A2:pendulum:1706", "只收对照臂"), ("A7:double_well:1706", "只收对照臂"),
    ("A3:double_well:1708", "种子只能是"), ("A3:double_well:1703", "种子只能是"), ("A6:pendulum:1706", "不在 pendulum 上跑"),
    ("A5:pendulum:1706", "不在 pendulum 上跑"), ("A3:bouncing_balls:1706", "不在 bouncing_balls 上跑"),
    ("A3:double_well:1706,A3:double_well:1706", "重复"), ("A3:double_well", "读不了"), ("", "是空的"),
])
def test_reserve_refusals(reserve, words):
    err = _jobs("--stage", "train", "--scale", "3m", "--version", "min", "--draft", "--reserve", reserve, ok=False)
    assert words in err
    assert "不用于 encode" in _jobs("--stage", "encode", "--scale", "3m", "--version", "min", "--draft", "--reserve", "A3:double_well:1706", ok=False)


def test_calibration_check_and_addon_lines():
    lines = _commands(_draft("train"))
    cal = [c for c, _ in lines if c.startswith("python run.py calibrate ")]
    assert len(cal) == 3+3+1          # 两个方法根各 3 个场景重新标定，现结构给多分辨率臂标一次 DW
    check = [c for c, _ in lines if c.startswith("python run.py check ")]
    assert len(check) == 3
    addon = [(c, k) for c, k in lines if c.startswith("python run.py calibrate-addon ")]
    assert len(addon) == 3 and "P4P6" not in jobs.PENDING     # TIERB（PR #84）已合入：A4 的补跑标定在档位根里放行
    assert all(" --structure lf --space-structure inv-nyq " in c for c, _ in addon)
    check_addon = [c for c, _ in lines if c.startswith("python run.py check-addon ")]
    assert len(check_addon) == 1 and "--system double_well " in check_addon[0] and "--base-calibration local" in check_addon[0]
    assert _arg(check_addon[0], "--output").endswith("/check-addon") and " --structure lf --space-structure inv-nyq " in check_addon[0]
    assert not any("check-addon" in c or "calibrate-addon" in c for c, _ in _commands(_draft("train", "--arms", "A1,A2,A3")))    # 只有 A4 要


def test_arms_subset_and_refusals():
    lines = _commands(_draft("train", "--arms", "A1,A2"))
    assert not any(jobs.root_dir("../results-stage1", "3m", r) in c for c, _ in lines for r in ("dg", "mr1"))
    assert "--arms" in _jobs("--stage", "train", "--scale", "3m", "--third", "push", "--arms", "A1,A9", "--draft", ok=False)
    assert "invalid choice" in _jobs("--stage", "train", "--scale", "10m", "--third", "push", "--draft", ok=False)
    assert "--third" in _jobs("--stage", "train", "--scale", "3m", "--draft", ok=False)


def test_tiers_and_third_scene_do_not_share_outputs():
    def outs(scale, third):
        return {shlex.split(c)[shlex.split(c).index("--output")+1] for c, _ in _commands(_draft("train", scale=scale, third=third))
                if c.startswith("python run.py run ")}
    assert not outs("1m", "push") & outs("3m", "push")
    push, balls = outs("3m", "push"), outs("3m", "bouncing_balls")
    assert {o for o in push if "push~" in o} and not {o for o in push if "push~" in o} & balls


@pytest.mark.parametrize("stage", STAGES)
def test_segments_parse_and_are_unique(stage):
    run_jobs = _tool("run_jobs")
    lines = _draft(stage)
    heads = [l for l in lines if l.startswith("# =====")]
    assert heads
    import re
    names = [re.match(r"#\s*=====\s*(\S+)\s*(.*?)\s*=*$", h).group(1) for h in heads]
    assert len(names) == len(set(names))
    assert hasattr(run_jobs, "main")


# ---------- 3. 开关、结果根 ----------

def test_root_flags_match_the_ladder_arms():
    msv = jobs.msv
    for tier in jobs.TIERS:
        for root, method in (("method", jobs.METHOD), ("dg", jobs.DG)):
            want = [l for l in msv.scale_method_lines((tier,), ("double_well",), method=method) if l.startswith("python run.py run ")][0]
            assert f" {jobs.root_flags(tier, root)} --features-root " in want
            assert want.split(" --output ")[1].rsplit("/double_well/", 1)[0].rsplit("/", 1)[1] == \
                jobs.root_dir("x", tier, root).rsplit("/", 1)[1]
        mr = [l for l in msv.scale_multires_lines((tier,), ("double_well",)) if l.startswith("python run.py run ")][0]
        assert f" {msv.scale_multires_flags(tier)} " in f" {jobs.root_flags(tier, 'mr1')} "
        assert jobs.root_dir("x", tier, "mr1").rsplit("/", 1)[1] == msv.scale_multires_root(tier).rsplit("/", 1)[1]


def _run_py():
    spec = importlib.util.spec_from_file_location("s1_run_py", ROOT/"run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _argv(command):
    argv = shlex.split(command)
    if not _encoder_known():      # ENC21 合入前 run.py 不认 encoder 调节项：拿掉它只核其余的门
        i = argv.index("--variant")
        argv[i+1] = ",".join(x for x in argv[i+1].split(",") if not x.startswith("encoder="))
    return argv


@pytest.mark.parametrize("stage", ("train", "heldout"))
def test_every_run_py_line_passes_run_py(stage, tmp_path, monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    sv = _tool("summarize_small_validation")
    lines = _commands(_draft(stage, third="push"))      # 先生成：下面把 subprocess.run 换成桩
    run = _run_py()
    seen = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    monkeypatch.chdir(tmp_path)
    passed = 0
    for command, pending in lines:
        if not command.startswith("python run.py "):
            continue
        argv = _argv(command)
        Path(argv[argv.index("--features-root")+1]).mkdir(parents=True, exist_ok=True)
        if "--training-run" in argv:
            Path(argv[argv.index("--training-run")+1]).mkdir(parents=True, exist_ok=True)
        assert pending <= {"M1", "ENC21"}, command
        assert run.main(argv[2:]) == 0, command
        env = seen[-1]
        with monkeypatch.context() as m:
            for k, v in env.items():
                if k.startswith("PO_JEPA_"):
                    m.setenv(k, v)
            label = sv.variant_label(checks.v7_variant())
        out = argv[argv.index("--output")+1]
        root = out.split("/")[2] if out.startswith("../results-stage1/") else None
        if "/calibrate-be/" in out or out.endswith("/check-be"):     # 多分辨率臂读的现结构标定：放在 -mr1 根下，变体是现结构
            root = root.removesuffix("-mr1")
        assert root == label, (label, command)          # summarize_ladder 核“变体和结果根目录名一致”
        passed += 1
    assert passed


# ---------- 5. 未就绪的前置 ----------

@pytest.mark.parametrize("stage", STAGES)
def test_without_draft_pending_lines_are_an_error(stage):
    """写成随 PENDING 变：一项就绪（从 PENDING 删掉）后，只依赖它的行变成真命令；全部就绪的阶段不写 --draft 也能出表。"""
    lines = _draft(stage)
    commands = _commands(lines)
    keys = set().union(*(k for _, k in commands))
    assert keys <= set(jobs.PENDING)
    def base(command):          # 编码行和训练之前的参照行只等 2.1 编码段；其余每行还等臂定稿
        return ({"ENC21"} if command.startswith("python tools/encode_v7.py ") or stage == "reference" else {"M1", "ENC21"}) & set(jobs.PENDING)
    assert all(base(c) <= k for c, k in commands)
    if not keys:
        assert _jobs("--stage", stage, "--scale", "3m", "--third", "bouncing_balls") == lines
        return
    err = _jobs("--stage", stage, "--scale", "3m", "--third", "bouncing_balls", ok=False)
    assert all(k in err for k in keys)
    waiting = [l for l in lines if l.startswith(jobs.DRAFT_PREFIX+"[") and PIN not in l]
    assert len(waiting) == sum(bool(k) for _, k in commands) and waiting
    if all(base(c) for c, _ in commands):
        assert all(k for _, k in commands) and all(l.startswith("#") for l in lines if l)    # run_jobs.py 全当注释


def test_exam_lines_wait_for_the_exam_code():
    commands = _commands(_draft("exam"))
    for command, pending in commands[1:]:
        assert {"PEXAM", "PRAND-EXAM", "M1", "ENC21"} & set(jobs.PENDING) <= pending, command
        assert pending, command


def test_exam_starts_with_the_collapse_gate():
    """预登记 v1.1 §8.2.1 时点：每条运行的塌缩检查在它出任何考卷答卷之前算完。exam 阶段第一条命令是闸门。"""
    for extra, version in ((("--version", "min"), "min"), ((), "full"), (("--version", "min", "--reserve", "A3:double_well:1706"), "min")):
        commands = _commands(_draft("exam", *extra, third=None if version == "min" else "bouncing_balls"))
        gate, _ = commands[0]
        assert gate.startswith("python tools/collapse_stage1.py ") and gate.endswith(f"--version {version} --require-complete")
        assert "--output" not in gate and not any("--require-complete" in c for c, _ in commands[1:])
        table = next(c for c, _ in _commands(_draft("collapse", *extra, third=None if version == "min" else "bouncing_balls"))
                     if c.startswith("python tools/collapse_stage1.py ") and f"--version {version} " in c)
        assert gate.split(" --version")[0] == table.split(" --version")[0]                   # 同一组结果根


def test_exam_heldout_sheets_follow_the_heldout_segment():
    answers = [c for c, _ in _commands(_draft("exam")) if c.startswith(ANSWER)]
    seeds = len(jobs.SEEDS["full"])
    held = [c for c in answers if " --test-variant " in c]
    assert any("-mr1/" in c for c in answers) and not any("-mr1/" in c for c in held)      # 预登记 §3：A5 不进留出段
    transfer = [arm for arm in jobs.ARMS.values() if arm.transfer]
    assert len(held) == len(transfer)*3*seeds*len(jobs.HELDOUT)
    assert len(answers) == (len(transfer)*3+1)*seeds+len(held)


def test_encode_lines():
    lines = [c for c, _ in _commands(_draft("encode"))]
    enc = [c for c in lines if " encode " in c]
    assert len(enc) == 3*(1+len(jobs.HELDOUT))*4
    assert all("--checkpoint ../checkpoints/vjepa2_1_vitg_384.pt" in c for c in enc)
    assert sum("--splits test" in c for c in enc) == 3*len(jobs.HELDOUT)*4
    fin = [c for c in lines if " finalize " in c]
    assert len(fin) == 3*(1+len(jobs.HELDOUT))
    for c in lines:
        argv = shlex.split(c)
        out = argv[argv.index("--output")+1]
        assert out == f"../features-vjepa21/{argv[argv.index('--system')+1]}~{argv[argv.index('--variant')+1]}-2000"


# ---------- 6. 汇总 ----------

summ = _tool("summarize_stage1")


def _cell(score, roll=None):
    g = {t: dict(gain=score/100) for t in (1., 2., 4., 8.)}
    x = dict(score=score, gain_by_duration=g, folder="f")
    if roll is not None:
        x.update(rollout_score=roll)
    return x


def _fake(monkeypatch, cells, identity_differ=()):
    """cells：{(根, 场景, 种子, 条件): 分数}。root_summary、identity_agree、split_pair_problems、load 换成桩。"""
    labels = {r: jobs.root_dir("x", "3m", r).rsplit("/", 1)[1] for r in ("method", "dg", "mr1")}

    def root_summary(root, problems, missing, roll):
        kind = next(k for k, v in labels.items() if v == Path(root).name)
        scenes = {}
        for (r, s, seed, c), v in cells.items():
            if r == kind:
                scenes.setdefault(s, dict(cells={}))["cells"].setdefault(str(seed), {})[c] = _cell(v, v)
        return dict(root=str(root), label=Path(root).name, scenes=scenes, _identity={s: dict(folder=kind) for s in scenes})

    monkeypatch.setattr(summ.sl, "root_summary", root_summary)
    monkeypatch.setattr(summ.sl, "load", lambda folder: (folder, []))
    monkeypatch.setattr(summ.sl, "identity_agree",
                        lambda a, b: ["w"] if {a, b} in [set(x) for x in identity_differ] else [])
    monkeypatch.setattr(summ.sl, "split_pair_problems", lambda a, b, **kw: [])
    return [Path(f"x/{labels[r]}") for r in ("method", "dg", "mr1")]


def test_summary_pairs_and_decomposition(monkeypatch):
    s, seed = "double_well~x", 1703
    cells = {("method", s, seed, "po_jepa_full"): 30., ("method", s, seed, "po_jepa_no_consistency"): 28.,
             ("method", s, seed, "matched_transformer"): 25., ("method", s, seed, "transformer_consistency"): 26.,
             ("method", s, seed, "jepa_wm_small"): 20., ("method", s, seed, "identity"): 0.,
             ("dg", s, seed, "po_jepa_full"): 31., ("mr1", s, seed, "matched_transformer"): 24.}
    out = summ.summarize(_fake(monkeypatch, cells))
    d = {(p["a"], p["b"]): p["difference"] for p in out["pairs"]}
    assert d == {("A1", "A3"): 5., ("A2", "A1"): -2., ("A4", "A3"): 1., ("A1", "A4"): 4., ("A1", "A5"): 6., ("A1", "A6"): 10.,
                 ("A7", "A1"): 1.}
    (dec,) = out["decomposition"]
    # LF+损失 30、LF 28、TF+损失 26、TF 25
    assert dec["structure"] == pytest.approx(((30-26)+(28-25))/2) and dec["loss"] == pytest.approx(((30-28)+(26-25))/2)
    assert dec["interaction"] == pytest.approx((30-28)-(26-25))
    assert not out["problems"] and not out["missing"]


def test_summary_cross_root_pair_needs_equal_identity(monkeypatch):
    s, seed = "double_well~x", 1703
    cells = {("method", s, seed, "po_jepa_full"): 30., ("mr1", s, seed, "matched_transformer"): 24., ("dg", s, seed, "po_jepa_full"): 31.}
    out = summ.summarize(_fake(monkeypatch, cells, identity_differ=[("method", "mr1")]))
    assert {(p["a"], p["b"]) for p in out["pairs"]} == {("A7", "A1")}
    assert any("identity" in x for x in out["problems"])


def test_summary_reports_one_sided_pairs_as_missing(monkeypatch):
    s = "double_well~x"
    cells = {("method", s, 1703, "po_jepa_full"): 30., ("method", s, 1704, "po_jepa_full"): 31.,
             ("method", s, 1703, "matched_transformer"): 25.}
    out = summ.summarize(_fake(monkeypatch, cells))
    assert [(p["a"], p["b"], p["seed"]) for p in out["pairs"]] == [("A1", "A3", 1703)]
    assert any(m["seed"] == 1704 and m["pair"] == "A1 − A3" for m in out["missing"])
    assert out["pair_means"][0]["mean"] == 5.


def test_summary_does_not_pair_reserve_seeds(monkeypatch):
    """替补种子（1706、1707，只有塌缩过的对照臂才有）：单模型分数照出，配对差和分解只用原始种子，也不报成“缺一边”。"""
    s = "double_well~x"
    cells = {("method", s, 1703, "po_jepa_full"): 30., ("method", s, 1703, "matched_transformer"): 25.,
             ("method", s, 1706, "matched_transformer"): 5., ("method", s, 1707, "matched_transformer"): 6.}
    out = summ.summarize(_fake(monkeypatch, cells))
    assert [(p["a"], p["b"], p["seed"]) for p in out["pairs"]] == [("A1", "A3", 1703)]
    assert not any(m.get("seed") in jobs.RESERVE_SEEDS for m in out["missing"])
    assert out["pair_means"][0]["mean"] == 5.
    assert set(out["results"][0]["scenes"][s]["cells"]) == {"1703", "1706", "1707"}        # 单模型分数还在


def test_root_kind():
    for r in ("method", "dg", "mr1"):
        assert summ.root_kind(jobs.root_dir("x", "3m", r).rsplit("/", 1)[1]) == r
    assert summ.root_kind("dyadic-invb-K16c-be-paint-s3m") is None


def test_heldout_and_space_counts():
    seeds = 3
    h = [c for c, _ in _commands(_draft("heldout")) if c.startswith("python run.py transfer ")]
    # A5 不进留出参数段（MRES 不收 transfer）；两个方法根各 3 个场景的 identity
    assert len([c for c in h if "--condition identity" not in c]) == 6*3*seeds*len(jobs.HELDOUT)
    assert len([c for c in h if "--condition identity" in c]) == 2*3*len(jobs.HELDOUT)
    assert not any("-mr1/" in c for c in h)
    for c in h:
        argv = shlex.split(c)
        test = argv[argv.index("--test-variant")+1]
        assert test in jobs.HELDOUT and "encoder" not in test and "tubelet" not in test     # 都从训练数据集继承
        assert argv[argv.index("--features-root")+1].endswith(f"{test}-2000") or f"{test}," in argv[argv.index("--features-root")+1]
    sp = [c for c, _ in _commands(_draft("space")) if c.startswith("python tools/space_eval.py ")]
    assert len(sp) == (6*3+1)*seeds*len(jobs.NATIVE) + (3+3+1)*len(jobs.NATIVE)


# ---- 考卷每张表每个臂按任务清单要跑的场景（预登记 §7 补注三第 19 条；线程“补考卷答卷和绝对判档的判分输入”的必需输入） ----

def test_expected_tables_follow_the_job_table():
    assert jobs.EXAM_TABLES == ("ID", "combo", "extrap")
    two = ["double_well", "pendulum"]
    got = jobs.expected_tables("min")
    assert got["ID"] == dict(A1=two, A2=two, A3=two, A4=two, A5=["double_well"], A6=["double_well"])
    assert got["combo"] == got["extrap"] == dict(A1=two, A2=two, A3=two, A4=two, A6=["double_well"])      # A5 不进留出段
    for third in jobs.THIRD_SCENES:
        got = jobs.expected_tables("full", third)
        three = [*two, third]
        assert got["ID"] == dict({a: three for a in ("A1", "A2", "A3", "A4", "A6", "A7")}, A5=["double_well"])
        assert list(got["ID"]) == list(jobs.ARMS) and got["combo"] == got["extrap"] == {a: three for a in ("A1", "A2", "A3", "A4", "A6", "A7")}
    for bad in (("min", "push"), ("full", None), ("full", "double_well")):
        with pytest.raises(ValueError):
            jobs.expected_tables(*bad)


@pytest.mark.parametrize("extra, third", [(("--version", "min"), None), ((), "bouncing_balls"), ((), "push")])
def test_expected_tables_equal_the_answer_sheets_of_the_exam_stage(extra, third):
    """清单和 exam 阶段实际要交的答卷是同一套（臂 × 场景），按表分。"""
    version = "min" if extra else "full"
    answers = [c for c, _ in _commands(_draft("exam", *extra, third=third)) if c.startswith(ANSWER)]
    seen = {table: {} for table in jobs.EXAM_TABLES}
    for c in answers:
        folder, output = Path(_arg(c, "--job")), Path(_arg(c, "--output"))
        table = output.parts[-4]
        kind = summ.root_kind(folder.parts[-4])
        arm = next(a.name for a in jobs.ARMS.values() if a.root == kind and a.condition == folder.name)
        assert arm == _arg(c, "--arm") and output.name == f"{arm}_seed{folder.parts[-2][4:]}.npz"
        seen[table].setdefault(arm, set()).add(output.parts[-3])
    want = jobs.expected_tables(version, third)
    assert {t: {a: set(s) for a, s in v.items()} for t, v in want.items()} == seen
    assert len(answers) == len(jobs.SEEDS[version])*sum(len(s) for v in want.values() for s in v.values())


def test_expected_file_is_written_first_in_the_train_stage_and_never_overwritten(tmp_path):
    for extra, third in ((("--version", "min"), None), ((), "push")):
        commands = _commands(_draft("train", *extra, third=third))
        line, pending = commands[0]
        assert line.startswith("python tools/make_stage1_jobs.py --write-expected ../results-stage1/stage1-s3m-exam ") and {"ENC21"} & set(jobs.PENDING) <= pending
        assert sum("--write-expected" in c for c, _ in commands) == 1
        root = tmp_path/("full" if third else "min")
        argv = [x if x != "../results-stage1/stage1-s3m-exam" else str(root) for x in shlex.split(line)[2:]]
        jobs.main(argv)                                           # 这一行用生成器自己的入口跑得通
        import json
        for table, by_arm in jobs.expected_tables("full" if third else "min", third).items():
            assert json.loads((root/table/"expected.json").read_text(encoding="utf-8")) == by_arm
        jobs.main(argv)                                           # 内容相同：再跑一次不报错
    with pytest.raises(SystemExit):                               # 内容不同：不覆盖
        jobs.main(["--write-expected", str(tmp_path/"min"), "--scale", "3m", "--third", "push"])
    assert "A7" not in (tmp_path/"min"/"ID"/"expected.json").read_text(encoding="utf-8")
    # 替补运行的表不重写清单；exam 阶段的判分行读同一个根
    assert not any("--write-expected" in c for c, _ in _commands(_draft("train", "--version", "min", "--reserve", "A3:double_well:1706", third=None)))
    assert any(c.startswith("EXAM-SCORE --root ../results-stage1/stage1-s3m-exam ") for c, _ in _commands(_draft("exam")))
    for bad in (("--scale", "3m", "--version", "min"), ("--stage", "train", "--write-expected", "x", "--scale", "3m", "--version", "min"),
                ("--write-expected", "x", "--scale", "3m", "--version", "min", "--arms", "A1"),
                ("--write-expected", "x", "--scale", "3m", "--version", "min", "--reserve", "A3:double_well:1706"),
                ("--write-expected", "x", "--scale", "3m", "--version", "min", "--draft")):
        assert "--write-expected" in _jobs(*bad, ok=False)


def test_judge_line_names_the_third_scene_for_the_full_version():
    """预登记补注六第 29 条 (2)：完整版的整帧判定必须显式给绑定场景；最小版（含完整版里那份补充）不给。"""
    for third in jobs.THIRD_SCENES:
        lines = [c for c, _ in _commands(_draft("collapse", third=third)) if c.startswith("python tools/judge_stage1.py ")]
        full = next(c for c in lines if "--version full" in c)
        low = next(c for c in lines if "--version min" in c)
        assert f"--version full --third {third} --r-col" in full and "--third" not in low and "--supplement" in low
    only = [c for c, _ in _commands(_draft("collapse", "--version", "min", third=None)) if c.startswith("python tools/judge_stage1.py ")]
    assert len(only) == 1 and "--third" not in only[0]


# ---------- 钉结果相关源码（预登记 v1.2 补注七第 30 条） ----------

def _tree(root, files):
    """一棵假的交付目录：files = {相对路径: 内容}，MANIFEST.json 记其中 manifest=True 的。"""
    import hashlib
    listed = {}
    for name, (text, in_manifest) in files.items():
        path = root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if in_manifest:
            listed[name] = hashlib.sha256(text.encode()).hexdigest()
    (root/"MANIFEST.json").write_text(jobs.json.dumps(dict(files_sha256=listed)), encoding="utf-8")
    return root


TREE = {"run.py": ("run", True), "src/po_jepa/model.py": ("model", True), "src/po_jepa/runtime/data.py": ("data", True),
        "configs/train/v7.yaml": ("v7", True), "configs/calibration/double_well-2000-u20000.yaml": ("sigma", False),
        "configs/calibration/addon/x.yaml": ("lambda", False), "configs/coarse/x.json": ("coarse", False),
        "tools/judge.py": ("judge", True), "docs/a.md": ("doc", True), "tests/test_a.py": ("test", True)}
R_OF_TREE = ["configs/train/v7.yaml", "run.py", "src/po_jepa/model.py", "src/po_jepa/runtime/data.py"]


def test_every_stage_after_encode_starts_by_pinning_the_sources():
    """encode 之外每个阶段（替补运行的任务表也是）第一条命令核源码和开跑时钉下的相同；同一个档位全程一个目录。"""
    for extra, third in ((("--version", "min"), None), ((), "push"), (("--version", "min", "--reserve", "A3:double_well:1706"), None)):
        for stage in STAGES:
            if stage in ("encode", "reference") and "--reserve" in extra:
                continue
            commands = _commands(_draft(stage, *extra, third=third), pin=True)
            pins = [(c, k) for c, k in commands if c.startswith(PIN)]
            if stage == "encode":
                assert not pins
                continue
            waits = {"ENC21"} & set(jobs.PENDING) | ({"MANIFEST"} if any(jobs.manifest_gaps()) else set())   # MANIFEST 没覆盖 R 时这一行也等它
            assert pins == [commands[0]] and pins[0] == (PIN+"../results-stage1/stage1-s3m-code", waits)
    line, _ = _commands(_draft("train", "--results", "../r", scale="1m"), pin=True)[0]
    assert line == PIN+"../r/stage1-s1m-code"


def test_result_relevant_sources_are_src_configs_and_run_py_without_calibration_outputs(tmp_path):
    """R（第 30 条 (a)）：src/po_jepa、configs、run.py；docs、tests、tools 不算；标定命令写出的文件不算；.pyc 不算。"""
    root = _tree(tmp_path/"pkg", TREE)
    (root/"src/po_jepa/__pycache__").mkdir()
    (root/"src/po_jepa/__pycache__/model.cpython-313.pyc").write_bytes(b"x")
    assert list(jobs.result_sources(root)) == R_OF_TREE
    assert all(jobs.in_r(n) for n in R_OF_TREE) and not any(jobs.in_r(n) for n in set(TREE) - set(R_OF_TREE))
    assert not jobs.in_r("src/po_jepa_other/a.py") and not jobs.in_r("runx.py") and jobs.in_r("src/po_jepa/droid/poses.py")
    real = jobs.result_sources()                      # 真目录：清单漏的 4 个会进数值的文件都在 R 里
    assert {"run.py", "src/po_jepa/spectral_backends.py", "src/po_jepa/coarse_code.py", "src/po_jepa/runtime/resume.py",
            "src/po_jepa/droid/poses.py", "configs/train/comparison.yaml"} <= set(real)
    assert not any(n.startswith(("configs/calibration/", "tools/", "tests/", "docs/")) for n in real)


def test_pin_sources_writes_once_then_refuses_any_difference(tmp_path):
    import hashlib
    root, pin = _tree(tmp_path/"pkg", TREE), tmp_path/"results"/"code"
    assert jobs.pin_sources(pin, root) == "written"
    saved = (pin/"sources.json").read_bytes()
    assert list(jobs.json.loads(saved)["files_sha256"]) == R_OF_TREE
    first = hashlib.sha256((root/"MANIFEST.json").read_bytes()).hexdigest()
    assert (pin/"manifests"/f"{first}.json").read_bytes() == (root/"MANIFEST.json").read_bytes()
    assert jobs.pin_sources(pin, root) == "same" and (pin/"sources.json").read_bytes() == saved
    # R 之外的改动（工具、文档、测试、标定写出的文件）不拦；MANIFEST 变了就再存一份副本
    outside = dict(TREE, **{"tools/judge.py": ("judge2", True), "tools/new.py": ("new", True),
                            "configs/calibration/pendulum-2000-u20000.yaml": ("sigma2", False)})
    assert jobs.pin_sources(pin, _tree(root, outside)) == "same"
    assert len(list((pin/"manifests").iterdir())) == 2 and (pin/"sources.json").read_bytes() == saved
    for change, named in (({"src/po_jepa/model.py": ("model2", True)}, "src/po_jepa/model.py"),        # 内容变了
                          ({"src/po_jepa/spectral_backends.py": ("new", True)}, "src/po_jepa/spectral_backends.py"),   # 多了文件
                          ({"configs/train/v7.yaml": ("v7b", True)}, "configs/train/v7.yaml"),
                          ({"run.py": ("run2", True)}, "run.py")):
        other = _tree(tmp_path/("pkg-"+named.replace("/", "_")), dict(TREE, **change))
        with pytest.raises(SystemExit) as error:
            jobs.pin_sources(pin, other)
        assert "不同的文件：" + named + "。" in str(error.value) and "第 30 条" in str(error.value)
    less = _tree(tmp_path/"pkg-less", {k: v for k, v in TREE.items() if k != "src/po_jepa/runtime/data.py"})   # 少了文件
    with pytest.raises(SystemExit, match="src/po_jepa/runtime/data.py"):
        jobs.pin_sources(pin, less)
    assert (pin/"sources.json").read_bytes() == saved and len(list((pin/"manifests").iterdir())) == 2


def test_pin_sources_refuses_a_manifest_that_does_not_cover_the_sources(tmp_path):
    """第 30 条按 MANIFEST 逐文件比：R 里有文件不在 MANIFEST、和 MANIFEST 不一样、或 MANIFEST 里有而目录里没有，都不钉。"""
    pin = tmp_path/"code"
    unlisted = _tree(tmp_path/"a", dict(TREE, **{"src/po_jepa/physics_exam.py": ("exam", False)}))
    with pytest.raises(SystemExit, match="不在 MANIFEST 或摘要不同：src/po_jepa/physics_exam.py。"):
        jobs.pin_sources(pin, unlisted)
    edited = _tree(tmp_path/"b", TREE)
    (edited/"src/po_jepa/model.py").write_text("edited", encoding="utf-8")
    with pytest.raises(SystemExit, match="不在 MANIFEST 或摘要不同：src/po_jepa/model.py。"):
        jobs.pin_sources(pin, edited)
    missing = _tree(tmp_path/"c", TREE)
    (missing/"configs/train/v7.yaml").unlink()
    with pytest.raises(SystemExit, match="MANIFEST 里有而目录里没有：configs/train/v7.yaml。"):
        jobs.pin_sources(pin, missing)
    assert not pin.exists()
    assert jobs.manifest_gaps(unlisted) == (["src/po_jepa/physics_exam.py"], []) and jobs.manifest_gaps(edited) == (["src/po_jepa/model.py"], [])
    assert jobs.manifest_gaps(missing) == ([], ["configs/train/v7.yaml"]) and jobs.manifest_gaps(_tree(tmp_path/"ok", TREE)) == ([], [])
    # 有理由不进 MANIFEST 的文件（v4.yaml）：不算没覆盖，但照样钉住；一旦进了 MANIFEST 就要和它一致
    exempt = _tree(tmp_path/"v4", dict(TREE, **{"configs/train/v4.yaml": ("overlay", False)}))
    assert set(jobs.R_NOT_IN_MANIFEST) == {"configs/train/v4.yaml"} and jobs.manifest_gaps(exempt) == ([], [])
    assert jobs.pin_sources(tmp_path/"v4-code", exempt) == "written"
    assert "configs/train/v4.yaml" in jobs.json.loads((tmp_path/"v4-code"/"sources.json").read_text(encoding="utf-8"))["files_sha256"]
    (exempt/"configs/train/v4.yaml").write_text("rewritten", encoding="utf-8")
    with pytest.raises(SystemExit, match="不同的文件：configs/train/v4.yaml。"):
        jobs.pin_sources(tmp_path/"v4-code", exempt)
    listed = _tree(tmp_path/"v4-listed", dict(TREE, **{"configs/train/v4.yaml": ("overlay", True)}))
    (listed/"configs/train/v4.yaml").write_text("edited", encoding="utf-8")
    assert jobs.manifest_gaps(listed) == (["configs/train/v4.yaml"], [])
    with pytest.raises(SystemExit):                    # 空目录
        jobs.pin_sources(pin, _tree(tmp_path/"d", {"docs/a.md": ("doc", True)}))
    good = _tree(tmp_path/"e", TREE)                   # 不是这个工具写的 sources.json：不覆盖，也不当成相同
    pin.mkdir()
    (pin/"sources.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="读不出"):
        jobs.pin_sources(pin, good)
    assert (pin/"sources.json").read_text(encoding="utf-8") == "{}"


def test_judgement_reads_the_manifest_copies_the_pin_line_keeps():
    """判定行的 --code 就是各阶段第一行写的那个目录（判分从它的 manifests/ 取逐文件 MANIFEST）。"""
    for extra, third in ((("--version", "min"), None), ((), "push")):
        commands = _commands(_draft("collapse", *extra, third=third), pin=True)
        directory = commands[0][0][len(PIN):]
        lines = [c for c, _ in commands if c.startswith("python tools/judge_stage1.py ")]
        assert lines and all(f" --code {directory} " in c for c in lines)
    import judge_stage1
    parser_help = subprocess.run([sys.executable, "-B", str(ROOT/"tools/judge_stage1.py"), "--help"], env=_env(), capture_output=True, text=True).stdout
    assert "--code" in parser_help and judge_stage1.jobs.in_r("src/po_jepa/model.py")      # 判分和任务表用同一个 R 的定义


def test_pin_sources_takes_nothing_else():
    for extra in (("--scale", "3m"), ("--third", "push"), ("--arms", "A1"), ("--draft",), ("--stage", "train"),
                  ("--write-expected", "x")):
        assert "--pin-sources" in _jobs("--pin-sources", "x", *extra, ok=False)
    assert "--scale 必填" in _jobs("--stage", "train", "--version", "min", "--draft", ok=False)


# ---------- model answer sheets (EXAMANS, tools/exam_answer.py) ----------

def test_answer_lines_follow_the_answer_tool_command_line():
    """One line per (arm, scene, seed, table): table and scene folder in the output path, readers of the prand=train exam
    directory for the held-out tables, explicit inputs still open for double well (PEXAM8)."""
    commands = [(c, k) for c, k in _commands(_draft("exam", "--exam-work", "../w", third="push")) if c.startswith(ANSWER)]
    assert len({_arg(c, "--output") for c, _ in commands}) == len(commands)          # no two lines write the same sheet
    for c, keys in commands:
        output, job = Path(_arg(c, "--output")), Path(_arg(c, "--job"))
        table, system, arm, seed = output.parts[-4], output.parts[-3], _arg(c, "--arm"), job.parts[-2][4:]
        assert output.parts[-5] == "stage1-s3m-exam" and output.parts[-2] == "windows" and output.name == f"{arm}_seed{seed}.npz"
        assert table in jobs.EXAM_TABLES and system in ("double_well", "pendulum", "push") and c.endswith(" --device cuda:0")
        train = job.parts[-3]                                                         # dataset string of the training run
        assert train.partition("~")[0] == system and "prand=train" in train and job.name == jobs.ARMS[arm].condition
        features = _arg(c, "--features")
        if table == "ID":
            assert " --test-variant " not in c and " --exam-readers " not in c and features.endswith(f"/{train}-2000")
        else:
            assert _arg(c, "--test-variant") == f"prand={table}" and "tubelet" not in _arg(c, "--test-variant")
            assert features.endswith(f"/{train.replace('prand=train', 'prand='+table)}-2000") and jobs.ARMS[arm].transfer
        mode = "train" if table == "ID" else table
        if system == "double_well":
            assert f" {jobs.DW_EXAM_TOKEN}[{mode}] " in c and " --exam-dir " not in c and "PEXAM8" in keys
        else:
            assert _arg(c, "--exam-dir") == f"../w/{system}-prand-{mode}/vjepa21" and jobs.DW_EXAM_TOKEN not in c and "PEXAM8" not in keys
            assert (table == "ID") or _arg(c, "--exam-readers") == f"../w/{system}-prand-train/vjepa21"
        assert {"PEXAM", "PRAND-EXAM"} <= keys
    assert set(jobs.CLASSICAL_EXAM) == set(jobs.FIXED_SCENES+jobs.THIRD_SCENES) - {"double_well"}


def test_answer_lines_parse_with_the_answer_tool_when_it_is_merged():
    tool = ROOT/"tools"/"exam_answer.py"
    if not tool.exists():
        pytest.skip("tools/exam_answer.py (EXAMANS) is not merged yet")
    exam_answer = _tool("exam_answer")
    for c, _ in _commands(_draft("exam", third="push")):
        if c.startswith(ANSWER) and jobs.DW_EXAM_TOKEN not in c:
            a = exam_answer._parse(shlex.split(c)[2:])
            assert a.arm in jobs.ARMS and a.exam_dir is not None and a.windows == "all"


def test_pending_texts_and_draft_tables_are_english_only():
    """Job tables go to external machines: every line of every table, draft head included, is ASCII."""
    assert all(text.isascii() for text in jobs.PENDING.values())
    for extra, third in ((("--version", "min"), None), ((), "bouncing_balls"), (("--version", "min", "--reserve", "A3:double_well:1706"), None)):
        for stage in STAGES:
            if stage in ("encode", "reference") and "--reserve" in extra:
                continue
            assert all(line.isascii() for line in _draft(stage, *extra, third=third)), stage

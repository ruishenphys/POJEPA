"""Stage 1 正式任务表（P5，docs/segments/STAGE1.md）：tools/make_stage1_jobs.py 和 tools/summarize_stage1.py。

核：① 场景口径（逐轨迹参数、2.1、按系统分 pair / 单帧复制、留出参数段只换 prand）；② 臂、种子、场景的条数和结果目录不撞；
③ 每条 run.py 命令带它那个根的开关（和阶梯方法臂、多分辨率臂逐字相同），根目录名就是 run.py 给的变体标签；
④ 依赖已就绪前置的行能过 run.py 的参数解析和放行检查，依赖 P4P6 的行现在确实被拒（P4/P6 合入后这条测试会失败，提醒去掉 PENDING）；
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
STAGES = ("encode", "train", "heldout", "space", "exam")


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


def _commands(lines):
    """草稿里的命令（去掉 PENDING 前缀）和它依赖的未就绪项。"""
    out = []
    for line in lines:
        if line.startswith(jobs.DRAFT_PREFIX+"["):
            keys, _, command = line[len(jobs.DRAFT_PREFIX)+1:].partition("] ")
            out.append((command, set(keys.split(","))))
        elif line and not line.startswith("#"):
            out.append((line, set()))
    return out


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


def test_min_version_is_two_scenes_a1_to_a5_three_seeds():
    """最小版（12:20 UTC 暂定）：双井、单摆 × A1–A4 × 3 + A5（只双井）× 3 = 27 条训练；不收 --third。"""
    lines = _commands(_draft("train", "--version", "min", third=None))
    runs = [c for c, _ in lines if c.startswith("python run.py run ")]
    trainings = [c for c in runs if "--condition identity" not in c]
    assert len(trainings) == 27
    assert not any(s in c for c in runs for s in jobs.THIRD_SCENES)
    conditions = {shlex.split(c)[shlex.split(c).index("--condition")+1] for c in trainings}
    assert conditions == {jobs.ARMS[x].condition for x in ("A1", "A2", "A3", "A4", "A5")}
    assert not any(jobs.root_dir("../results-stage1", "3m", "dg") in c for c, _ in lines)        # A7 的根不建
    assert {int(shlex.split(c)[shlex.split(c).index("--seed")+1]) for c in trainings} == {1703, 1704, 1705}
    assert len([c for c in runs if "--condition identity" in c]) == 2+1
    judge = [c for c, _ in lines if "judge_stage1.py" in c]
    assert len(judge) == 1 and "--version min" in judge[0] and "--supplement" not in judge[0]     # 只跑最小版：正式结论
    full = [c for c, _ in _commands(_draft("train")) if "judge_stage1.py" in c]
    assert sorted(c.split("--version ")[1].split()[0] for c in full) == ["full", "min"]     # 补注 (4)：两份都报
    assert all(("--supplement" in c) == ("--version min" in c) for c in full)                 # 完整版里 min 那份是补充


def test_min_version_refuses_a_third_scene_and_full_needs_one():
    assert "不收 --third" in _jobs("--stage", "train", "--scale", "3m", "--version", "min", "--third", "push", "--draft", ok=False)
    assert "要 --third" in _jobs("--stage", "train", "--scale", "3m", "--draft", ok=False)


def test_min_version_builds_explicit_extra_arms():
    lines = _commands(_draft("train", "--version", "min", "--arms", "A1,A6,A7", third=None))
    trainings = [c for c, _ in lines if c.startswith("python run.py run ") and "--condition identity" not in c]
    assert len(trainings) == 3*2*3


def test_calibration_check_and_addon_lines():
    lines = _commands(_draft("train"))
    cal = [c for c, _ in lines if c.startswith("python run.py calibrate ")]
    assert len(cal) == 3+3+1          # 两个方法根各 3 个场景重新标定，现结构给多分辨率臂标一次 DW
    check = [c for c, _ in lines if c.startswith("python run.py check ")]
    assert len(check) == 3
    addon = [(c, k) for c, k in lines if c.startswith("python run.py calibrate-addon ")]
    assert len(addon) == 3 and all("P4P6" in k for _, k in addon)
    assert all(" --structure lf --space-structure inv-nyq " in c for c, _ in addon)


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
def test_ready_lines_pass_run_py_and_p4p6_lines_are_refused(stage, tmp_path, monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    sv = _tool("summarize_small_validation")
    lines = _commands(_draft(stage, third="push"))      # 先生成：下面把 subprocess.run 换成桩
    run = _run_py()
    seen = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    monkeypatch.chdir(tmp_path)
    passed = refused = 0
    for command, pending in lines:
        if not command.startswith("python run.py "):
            continue
        argv = _argv(command)
        Path(argv[argv.index("--features-root")+1]).mkdir(parents=True, exist_ok=True)
        if "--training-run" in argv:
            Path(argv[argv.index("--training-run")+1]).mkdir(parents=True, exist_ok=True)
        if "P4P6" in pending:
            with pytest.raises(SystemExit):
                run.main(argv[2:])
            refused += 1
            continue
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
    assert passed and refused


# ---------- 5. 未就绪的前置 ----------

@pytest.mark.parametrize("stage", STAGES)
def test_without_draft_pending_lines_are_an_error(stage):
    """写成随 PENDING 变：一项就绪（从 PENDING 删掉）后，只依赖它的行变成真命令；全部就绪的阶段不写 --draft 也能出表。"""
    lines = _draft(stage)
    commands = _commands(lines)
    keys = set().union(*(k for _, k in commands))
    assert keys <= set(jobs.PENDING)
    def base(command):          # 编码行只等 2.1 编码段；其余每行还等臂定稿
        return ({"ENC21"} if command.startswith("python tools/encode_v7.py ") else {"M1", "ENC21"}) & set(jobs.PENDING)
    assert all(base(c) <= k for c, k in commands)
    if not keys:
        assert _jobs("--stage", stage, "--scale", "3m", "--third", "bouncing_balls") == lines
        return
    err = _jobs("--stage", stage, "--scale", "3m", "--third", "bouncing_balls", ok=False)
    assert all(k in err for k in keys)
    waiting = [l for l in lines if l.startswith(jobs.DRAFT_PREFIX+"[")]
    assert len(waiting) == sum(bool(k) for _, k in commands) and waiting
    if all(base(c) for c, _ in commands):
        assert all(k for _, k in commands) and all(l.startswith("#") for l in lines if l)    # run_jobs.py 全当注释


def test_exam_lines_wait_for_the_exam_code():
    for command, pending in _commands(_draft("exam")):
        assert {"PEXAM", "PRAND-EXAM", "M1", "ENC21"} & set(jobs.PENDING) <= pending, command
        assert pending, command


def test_exam_heldout_sheets_follow_the_heldout_segment():
    answers = [c for c, _ in _commands(_draft("exam")) if c.startswith("EXAM-ANSWER")]
    seeds = len(jobs.SEEDS["full"])
    held = [c for c in answers if any(f"{h}" in c.rpartition("--dataset ")[2] for h in jobs.HELDOUT)]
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

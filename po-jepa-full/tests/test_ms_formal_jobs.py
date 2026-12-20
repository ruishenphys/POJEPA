"""MS（2026-12-13）：正式训练任务表 tools/make_v8_jobs.py 改成主结构（docs/segments/MS.md）。

核：① 主结构开关和规模阶梯（make_small_validation_jobs.scale_flags）逐字相同，--scale 必填、只收阶梯档位；
② 每个阶段每条 run.py 命令都带这串开关，其他工具（编码、探针、评测脚本）不带；
③ 档位下能排的条件就是 run.py / checks 放行的条件，其余（参数匹配基线、官方 AC、三个补跑基线）报错，不悄悄漏排；
④ 每个阶段生成的每条 run.py 命令都能过 run.py 的参数解析和放行检查（子进程换成桩）；
⑤ 结果根带档位。
"""
import importlib.util
import shlex
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from po_jepa.runtime import checks
from po_jepa.runtime.addon import conditions as addon_conditions

from test_scale import main_structure, v20000  # noqa: F401  (fixture)
from test_inv_readout_inverse import ENVS

ROOT = Path(__file__).resolve().parents[1]
TIERS = ("1m", "3m", "10m", "30m")
STAGES = ("pilot", "full", "variants", "strength", "long", "timing", "space", "readout", "addon", "addon-pilot")
MAIN = ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer", "identity")
ADDON = ("po_jepa_time_only", "po_jepa_space_only", "po_jepa_rollout_sup")
FLAGS = ("--temporal-partition dyadic --readout-init xavier --modes 16 --complement shared --time-weight-scale 1 "
         "--space-weight-scale 1 --spectral-cap none --damping-floor 0 --readout-inverse b --segment-truth 0 --bounded-expansion be")


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"ms_{name}", ROOT/"tools"/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _env():
    import os
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env.update(PYTHONPATH=str(ROOT/"src"))
    return env


def _jobs(*args, ok=True):
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/make_v8_jobs.py"), *args], env=_env(), capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stderr
    return r.stdout.splitlines() if ok else r.stderr


def _conditions(stage):
    return ",".join(ADDON if stage.startswith("addon") else MAIN)


# ---------- 1. 开关和阶梯逐字相同 ----------

def test_flags_are_the_ladder_main_structure():
    jobs = _tool("make_v8_jobs")
    ladder = _tool("make_small_validation_jobs")
    # SCHED1: the 100m tier exists for the small-validation ladder only, never for the formal v8 jobs (see
    # test_scale_is_required_and_only_takes_ladder_tiers below)
    assert jobs.MAIN_STRUCTURE_FLAGS == FLAGS and jobs.TIERS == TIERS
    assert ladder.SCALE_TIERS == checks.SCALES[1:] and "100m" in ladder.SCALE_TIERS and "100m" not in TIERS
    assert TIERS == tuple(t for t in ladder.SCALE_TIERS if t != "100m")
    for tier in TIERS:
        assert f"{jobs.MAIN_STRUCTURE_FLAGS} --scale {tier}" == ladder.scale_flags(tier)
    assert jobs.TIER_CONDITIONS == MAIN and jobs.TIER_ADDON_CONDITIONS == ADDON


def test_scale_is_required_and_only_takes_ladder_tiers():
    assert "--scale" in _jobs("--stage", "full", "--conditions", "identity", ok=False)
    for bad in ("base", "100m"):
        assert "invalid choice" in _jobs("--stage", "full", "--scale", bad, "--conditions", "identity", ok=False)


# ---------- 2. 条件：和 run.py / checks 的放行一致 ----------

@pytest.mark.parametrize("tier", TIERS)
def test_schedulable_conditions_are_exactly_the_buildable_ones(v20000, monkeypatch, tier):
    jobs = _tool("make_v8_jobs")
    main_structure(monkeypatch, tier)
    # TIERB（2026-12-16）：档位下 checks 另放行 TF 加一致性和 JEPA-WM（Stage 1 的 A4、A6），make_v8_jobs 还不排它们
    # （Stage 1 正式任务表另写），所以这里是“能排的 ⊆ 能建的，差集恰好是这两个”。
    tierb = ("transformer_consistency", "jepa_wm_small")
    for condition in (*jobs.CONDITIONS, *jobs.ADDON_CONDITIONS):
        assert checks.condition_allowed(condition) == (condition in (*MAIN, *ADDON, *tierb)), condition
    assert set(jobs.ADDON_CONDITIONS) == set(addon_conditions.ADDON_CONDITIONS)


@pytest.mark.parametrize("stage", STAGES)
def test_default_conditions_refuse_unconfigured_ones(stage):
    err = _jobs("--stage", stage, "--scale", "1m", ok=False)
    assert "规模档位 1m 下还不能排" in err and "Jerry" in err
    want = ("transformer_consistency", "fixed_fourier", "koopman") if stage.startswith("addon") \
        else ("vjepa2_ac_small", "vjepa2_ac", "dino_wm_small", "jepa_wm_small")
    assert err.split("还不能排 ")[1].split("：")[0] == ", ".join(want)


# ---------- 3. 每条 run.py 命令带开关，其他工具不带；结果根带档位 ----------

@pytest.mark.parametrize("stage", STAGES)
def test_every_run_py_line_carries_the_main_structure(stage):
    lines = _jobs("--stage", stage, "--scale", "3m", "--conditions", _conditions(stage), "--shards", "1")
    commands = [l for l in lines if l.startswith("python ")]
    runs = [l for l in commands if l.startswith("python run.py ")]
    assert all(f" {FLAGS} --scale 3m " in l for l in runs)
    assert not any("--bounded-expansion" in l or "--scale" in l for l in commands if not l.startswith("python run.py "))
    root = f"../results-v8/{'pilot' if 'pilot' in stage else 'full'}-s3m"
    assert any(f"# 主结构（MS）：{FLAGS} --scale 3m；结果根 {root}" == l for l in lines)
    for l in commands:
        for path in shlex.split(l):
            assert not path.startswith("../results-v8/") or path.startswith(root+"/") or path == root, (path, l)
    if stage in ("pilot", "full", "addon", "addon-pilot", "variants", "strength"):
        assert runs


def test_tiers_do_not_share_result_roots():
    one = [l for l in _jobs("--stage", "full", "--scale", "1m", "--conditions", "po_jepa_full") if l.startswith("python run.py run ")]
    three = [l for l in _jobs("--stage", "full", "--scale", "3m", "--conditions", "po_jepa_full") if l.startswith("python run.py run ")]
    out = lambda l: shlex.split(l)[shlex.split(l).index("--output")+1]   # noqa: E731
    assert len(one) == len(three) == 12*3 and not {out(l) for l in one} & {out(l) for l in three}


# ---------- 4. 每条 run.py 命令都能过 run.py ----------

def _run_py():
    spec = importlib.util.spec_from_file_location("ms_run_py", ROOT/"run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("stage", ("pilot", "full", "variants", "addon"))
def test_every_run_py_line_passes_run_py(stage, tmp_path, monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    lines = _jobs("--stage", stage, "--scale", "1m", "--conditions", _conditions(stage), "--scenes",
                  "push~policy=goal,landscape~depth=0.25,drive=2,shape=multi_well,pendulum~tubelet=pair")
    run = _run_py()
    seen = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    monkeypatch.chdir(tmp_path)
    count = 0
    for line in lines:
        if not line.startswith("python run.py"):
            continue
        argv = shlex.split(line)
        Path(argv[argv.index("--features-root")+1]).mkdir(parents=True, exist_ok=True)
        assert run.main(argv[2:]) == 0, line
        env = seen[-1]
        assert (env["PO_JEPA_SCALE"], env["PO_JEPA_BOUNDED_EXPANSION"], env["PO_JEPA_READOUT_INVERSE"], env["PO_JEPA_COMPLEMENT"],
                env["PO_JEPA_TEMPORAL_PARTITION"]) == ("1m", "be", "b", "shared", "dyadic"), line
        count += 1
    assert count > 0

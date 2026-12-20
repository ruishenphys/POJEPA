"""CHECKMB（2026-12-06）：单独的 check 命令里，资源试跑每次更新的窗口数取当前日程的微批。

起因：SCALE 段给 20000 步日程把微批定成 32（configs/train/v7.yaml），checks.make_query_sequence() 跟着出 100×32，
resources.resource_check 却还写死每次更新 4 窗，阶梯四个档位的 `run.py check`（任务表 S<档>-C2）在 GPU 上几秒就报
`resource check requires exactly 100 updates of four windows`。以前只在默认日程下、用替身序列测过 resource_check。这里：

1. 阶梯任务表里每一条 `python run.py check` 行，按 run.py 实际传给子进程的环境变量，走真实的 workflow.preflight、
   load_protocol、make_query_sequence 和 resource_check；只替掉要 GPU 和真实特征的部分（设备信息、读缓存、建模型、
   一次更新、验证），这些部分记下收到的窗口；
2. 每一种日程（v6 默认；v7 的 2000、10000、20000 步）下，资源试跑的 100 次更新和正式训练查询序列
   （learning.make_query_sequence）的前 100 次逐窗相同，报告里的 microbatch 是日程的值；
3. 序列和日程对不上时仍在第一次更新之前拒绝，报错写出两边的数。

只核 check 的编排和窗口数，不碰数值；GPU 上的耗时、显存仍要目标机器上的 check 才算数。
"""
import importlib.util
import json
import os
import shlex
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from po_jepa import datasets
from po_jepa.runtime import checks, learning, resources
from po_jepa.runtime import workflow as w

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
sys.path.insert(0, str(ROOT/"tools"))
import make_small_validation_jobs as jobs  # noqa: E402


def load_run_py():
    spec = importlib.util.spec_from_file_location("checkmb_run_py", ROOT/"run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clear_po_jepa_env(monkeypatch):
    for name in [n for n in os.environ if n.startswith("PO_JEPA_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def dataset_restore():
    old = datasets.active()
    yield lambda spec: datasets._set_for_tests(spec)
    datasets._set_for_tests(old)


def fake_device_side(monkeypatch):
    """替掉要 GPU、真实缓存或真实模型的部分；返回每次读训练批时收到的窗口列表、一次更新的计数。"""
    loaded, updates = [], []
    monkeypatch.setattr(w.checks, "device_metadata", lambda *a: {"fictional": True})
    monkeypatch.setattr(w.data, "approved_cache_metadata", lambda *a, **k: {"fictional": True})
    monkeypatch.setattr(w.comparison, "build_condition", lambda *a: (object(), object()))
    monkeypatch.setattr(w.comparison, "make_optimizer", lambda *a: object())
    monkeypatch.setattr(w.data, "load_training_batch", lambda features, rows, **k: loaded.append(list(rows)) or object())
    monkeypatch.setattr(w.data, "write_collections", lambda *a: None)
    monkeypatch.setattr(w.checks, "diagnostic_step", lambda *a: {"fictional": True})
    monkeypatch.setattr(w.checks, "_memory", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)

    def step(model, optimizer, batch, *, loss_config, completed_steps):
        updates.append(completed_steps)
        return SimpleNamespace(completed_steps=completed_steps+1, loss_values={"jepa": 1., "total": 1.}, grad_norm=1., grad_max_abs=1.)
    monkeypatch.setattr(resources.training, "train_step", step)
    monkeypatch.setattr(resources.comparison, "validate_condition", lambda model, features, output, device, config: dict(
        windows=len(w.data.validation_queries()), mean=1., seconds=.01))
    return loaded, updates


def check_lines():
    """阶梯任务表里的 check 行：四个档位（主场景）各一条，再加只跑 AD 时的那条。"""
    lines = jobs.job_lines("scale-ladder", scales=jobs.SCALE_TIERS)
    lines += jobs.job_lines("scale-ladder", scales=("1m",), scenes=("advection_diffusion",))
    found = [shlex.split(l) for l in lines if l.startswith("python run.py check ")]
    assert len(found) == len(jobs.SCALE_TIERS)+1
    return found


def child_environment(argv, tmp_path, monkeypatch):
    """run.py 对这一行实际传给子进程的环境变量（子进程的 cli 再按 --seed 设 PO_JEPA_SEED）。"""
    entry = load_run_py()
    seen = []
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True, exist_ok=True)
    with monkeypatch.context() as m:        # 只在这一次 run.py 调用里替掉 subprocess.run（预检里 platform.platform() 也要用它）
        m.setattr(entry.subprocess, "run", lambda command, **kw: seen.append((command, kw["env"])) or Namespace(returncode=0))
        m.chdir(work)
        Path(argv[argv.index("--features-root")+1]).mkdir(parents=True, exist_ok=True)
        assert entry.main(argv[2:]) == 0, argv
    command, env = seen[-1]
    child = command[command.index("--")+1:]
    assert child[child.index("po_jepa.runtime.cli")+1] == "check"
    env = {k: v for k, v in env.items() if k.startswith("PO_JEPA_")}
    env[checks.SEED_ENV] = child[child.index("--seed")+1]
    return env


@pytest.mark.parametrize("index", range(len(jobs.SCALE_TIERS)+1))
def test_every_ladder_check_line_passes_the_resource_check(index, tmp_path, monkeypatch, dataset_restore):
    """阶梯任务表的每条 check 行在它自己的日程下走完预检：100 次更新、每次窗口数 = 日程微批（32），报告如实写 32。"""
    argv = check_lines()[index]
    assert argv[argv.index("--updates")+1] == "20000"
    clear_po_jepa_env(monkeypatch)
    env = child_environment(argv, tmp_path, monkeypatch)
    clear_po_jepa_env(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    dataset_restore(datasets.parse(env[datasets.ENV]))
    monkeypatch.setattr(checks, "v7_calibration_path", lambda: tmp_path/"absent-calibration.yaml")
    assert checks.scale_tier() is not None
    protocol = checks.load_protocol()
    assert protocol["training"]["microbatch"] == 32 == resources.schedule_microbatch()
    loaded, updates = fake_device_side(monkeypatch)
    report = w.preflight(None, tmp_path/"check", CPU)
    assert report["resource_gate_completed"] and (tmp_path/"check/COMPLETE.json").exists()
    assert report["resources"]["microbatch"] == 32 and report["resources"]["completed_updates"] == 100
    assert updates == list(range(100))
    diagnostic, timed = loaded[0], loaded[1:]
    assert [q.duration_cycles for q in diagnostic] == [1., 2., 4., 8.]        # 预检的诊断批不随日程变（一种时长一窗）
    assert timed == checks.make_query_sequence() and {len(rows) for rows in timed} == {32}
    record = json.loads((tmp_path/"check/resources/update-0100.json").read_text(encoding="utf-8"))
    assert record["completed_updates"] == 100 and len(record["queries"]) == 32


@pytest.mark.parametrize("schedule,expected", [(None, 4), ("2000", 4), ("10000", 4), ("20000", 32)])
def test_resource_check_times_the_first_updates_of_the_training_sequence(schedule, expected, tmp_path, monkeypatch, dataset_restore):
    """每一种日程下，资源试跑读的正是正式训练查询序列的前 100 次更新（同一微批、同一窗口）。"""
    clear_po_jepa_env(monkeypatch)
    if schedule is not None:
        monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
        monkeypatch.setenv(checks.UPDATES_ENV, schedule)
        dataset_restore(datasets.DatasetSpec("double_well", 2000))
        monkeypatch.setattr(checks, "v7_calibration_path", lambda: tmp_path/"absent-calibration.yaml")
    else:
        dataset_restore(datasets.parse(None))
    protocol = checks.load_protocol()
    assert resources.schedule_microbatch() == resources.schedule_microbatch(protocol) == expected
    loaded, updates = fake_device_side(monkeypatch)
    with resources.isolated_randomness(CPU):
        report = resources.resource_check(None, tmp_path/"resources", CPU)
    training_sequence, _ = learning.make_query_sequence(protocol)
    assert loaded == training_sequence[:100] and {len(rows) for rows in loaded} == {expected}
    assert report["microbatch"] == expected and report["completed_updates"] == 100 and updates == list(range(100))


@pytest.mark.parametrize("bad", [[[None]*4]*100, [[None]*32]*99, [[None]*32]*99+[[None]*31]])
def test_mismatched_sequence_is_refused_before_any_update(bad, tmp_path, monkeypatch, dataset_restore):
    """20000 步日程下拿到不是 100×32 的序列：第一次更新之前就拒绝，报错写出日程要的数和实际的数。"""
    clear_po_jepa_env(monkeypatch)
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.UPDATES_ENV, "20000")
    dataset_restore(datasets.DatasetSpec("double_well", 2000))
    monkeypatch.setattr(checks, "v7_calibration_path", lambda: tmp_path/"absent-calibration.yaml")
    loaded, updates = fake_device_side(monkeypatch)
    monkeypatch.setattr(resources.checks, "make_query_sequence", lambda: bad)
    with pytest.raises(ValueError, match=r"exactly 100 updates of 32 windows .* got \d+ updates of \["):
        resources.resource_check(None, tmp_path/"resources", CPU)
    assert loaded == [] and updates == []


@pytest.mark.parametrize("value", [0, -4, True, 4.0, "32", None])
def test_schedule_microbatch_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="training.microbatch"):
        resources.schedule_microbatch(dict(training=dict(microbatch=value)))
    assert resources.schedule_microbatch(dict(training=dict(microbatch=32))) == 32


@pytest.mark.parametrize("off_by", [0, -1])
def test_resource_check_counts_the_registered_context_validation_windows(off_by, tmp_path, monkeypatch, dataset_restore):
    """Codex STAGE1V3-fix7 P2: the resource acceptance compared the validation count with 4 x 5 x ids (the v6 five starts),
    so a CTX32 `check` (two registered starts per trajectory: 400, a Stage 1 mixture: 384) always failed at the end. It now
    takes the production list (data.validation_queries); a wrong count is still refused."""
    clear_po_jepa_env(monkeypatch)
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.UPDATES_ENV, "2000")
    dataset_restore(datasets.parse("oscillator_net~horizon=64,prand=train,spec=1,tubelet=pair:2000"))
    monkeypatch.setattr(checks, "v7_calibration_path", lambda: tmp_path/"absent-calibration.yaml")
    assert datasets.registered_context()
    expected = len(w.data.validation_queries())
    assert expected != 4*5*len(datasets.validation_ids())
    fake_device_side(monkeypatch)
    monkeypatch.setattr(resources.comparison, "validate_condition", lambda model, features, output, device, config: dict(
        windows=expected+off_by, mean=1., seconds=.01))
    with resources.isolated_randomness(CPU):
        if off_by:
            with pytest.raises(ValueError, match="incomplete resource acceptance"):
                resources.resource_check(None, tmp_path/"resources", CPU)
        else:
            assert resources.resource_check(None, tmp_path/"resources", CPU)["validation"]["windows"] == expected

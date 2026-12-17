"""S28c：run.py 的变体参数、评测工具按任务的变体建模型、读出和模态工具的跨版本读法（--cross-version），
结果根共用读法（tools/summarize_small_validation.py）的评测行完整性和续训目录（docs/segments/S28c.md）。
CLEAN（2026-12-14）：小规模验证任务表（b-v7.1、c1、c2）和 C-1 选型、C-2 验收汇总已删，对应的测试一起删了。"""

import importlib.util
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from po_jepa import datasets
from po_jepa.runtime import checks, v7jobs
from po_jepa.runtime.addon import v7load
from test_s25c_long_horizon import active, real  # noqa: F401
from test_s25f_state_readout import BASE, TEST_IDS, _job, _tool, caches, readout_inputs  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


summary_tool = load_module(ROOT/"tools/summarize_small_validation.py", "s28c_summarize_small_validation")


# —— run.py 的变体参数 ——

def test_run_py_variant_flags(tmp_path, monkeypatch, capsys):
    entry = load_module(ROOT/"run.py", "s28c_run_py_flags")
    seen = []
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: seen.append(kw["env"]) or Namespace(returncode=0))
    (tmp_path/"f").mkdir()
    base = ["run", "--system", "van_der_pol", "--trajectories", "200", "--updates", "2000", "--condition", "po_jepa_full",
            "--features-root", str(tmp_path/"f")]
    monkeypatch.delenv("PO_JEPA_READOUT_INIT", raising=False)
    monkeypatch.setenv("PO_JEPA_TEMPORAL_PARTITION", "dyadic")
    assert entry.main([*base, "--output", str(tmp_path/"a")]) == 0          # 不写参数：沿用环境变量（S28b 写法）
    assert "PO_JEPA_READOUT_INIT" not in seen[-1] and seen[-1]["PO_JEPA_TEMPORAL_PARTITION"] == "dyadic"
    assert entry.main([*base, "--readout-init", "xavier", "--temporal-partition", "dyadic", "--output", str(tmp_path/"b")]) == 0
    assert (seen[-1]["PO_JEPA_TEMPORAL_PARTITION"], seen[-1]["PO_JEPA_READOUT_INIT"]) == ("dyadic", "xavier")
    with pytest.raises(SystemExit) as error:                               # 参数和环境变量打架
        entry.main([*base, "--temporal-partition", "bisection", "--output", str(tmp_path/"c")])
    assert error.value.code == 2 and "PO_JEPA_TEMPORAL_PARTITION=dyadic" in capsys.readouterr().err
    for bad in (["--temporal-partition", "trisection"], ["--readout-init", "zero"]):   # CLEAN：零初始化已删
        with pytest.raises(SystemExit):
            entry.main([*base, *bad, "--output", str(tmp_path/"d")])


def test_job_env_follows_the_job_variant(tmp_path, monkeypatch):
    import plan_v7
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_TEMPORAL_PARTITION="dyadic", PO_JEPA_READOUT_INVERSE="b"))
    plain = tmp_path/"plain"/"run"/"job"; plain.mkdir(parents=True)
    (plain/"job.json").write_text(json.dumps(dict(seed=1704, updates=2000, dataset="double_well-200", condition="po_jepa_full")))
    plan_v7._job_env(tmp_path/"plain")
    assert (os.environ["PO_JEPA_TEMPORAL_PARTITION"], os.environ["PO_JEPA_READOUT_INIT"]) == ("bisection", "xavier")
    assert (os.environ["PO_JEPA_SEED"], os.environ["PO_JEPA_DATASET"]) == ("1704", "double_well:200")
    assert checks.v7_variant() == checks.V7_VARIANT_DEFAULT
    var = tmp_path/"var"; var.mkdir()
    (var/"job.json").write_text(json.dumps(dict(seed=1703, updates=2000, dataset="double_well-200", condition="po_jepa_full",
                                                variant=dict(temporal_partition="dyadic", readout_init="xavier"))))
    plan_v7._job_env(var)
    assert checks.v7_variant() == dict(temporal_partition="dyadic", readout_init="xavier") and checks.v7_variant_suffix() == "~dyadic"


# —— 跨版本读检查点 ——

def _cross(seen):
    def load(job_dir, condition, model, *, loss_config, features, device):
        seen.update(job_dir=Path(job_dir), condition=condition, features=Path(features), model=type(model).__name__)
        return dict(job_dir=str(job_dir), best=None if condition == "identity" else dict(step=7, mean=.1, checkpoint="c.pt", checkpoint_sha256="a"*64),
                    source_files_sha256={"src/x.py": "b"*64})
    return load


def _no_same_version(*args, **kwargs):
    raise AssertionError("--cross-version 不能走 v7jobs.load_for_evaluation")


def test_rollout_and_counterfactual_cross_version(caches, readout_inputs, active, tmp_path, monkeypatch):
    base, long = caches
    probe, truth = readout_inputs
    tool = _tool("state_readout")
    seen = {}
    monkeypatch.setattr(v7load, "load_v7_selected", _cross(seen))
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _no_same_version)
    job = _job(tmp_path/"a")
    common = ["--job", str(job), "--probe", str(probe), "--truth", str(truth), "--device", "cpu", "--cross-version"]
    out = tmp_path/"r.json"
    tool.main(["rollout", *common, "--features", str(long), "--horizon", "64", "--base-features", str(base), "--output", str(out)])
    assert seen["features"] == base and seen["condition"] == "identity" and seen["job_dir"].name == "job"
    r = json.loads(out.read_text())
    assert r["registration_sha256"] is None and r["cross_version"]["source_files_sha256"] == {"src/x.py": "b"*64}
    assert [x["trajectory_id"] for x in r["rows"]] == list(TEST_IDS) and r["best"] is None
    with pytest.raises(SystemExit, match="--base-features"):
        tool.main(["rollout", *common, "--features", str(long), "--horizon", "64", "--output", str(tmp_path/"r2.json")])
    seen.clear()
    out = tmp_path/"c.json"
    tool.main(["counterfactual", *common, "--features", str(base), "--output", str(out)])
    assert seen["features"] == base
    c = json.loads(out.read_text())
    assert c["registration_sha256"] is None and "cross_version" in c and c["overall"]["windows"] == 80
    # 同版本的路径：报告和以前一样（有预登记 SHA，没有 cross_version 键）；--base-features 只能和 --cross-version 一起用
    monkeypatch.setattr(v7jobs, "load_for_evaluation", lambda condition, run, device: (
        __import__("po_jepa.baselines", fromlist=["IdentityPredictor"]).IdentityPredictor(),
        __import__("test_training").e06_config(), None, dict(fake=True)))
    out = tmp_path/"same.json"
    tool.main(["counterfactual", *common[:-1], "--features", str(base), "--output", str(out)])
    s = json.loads(out.read_text())
    assert "cross_version" not in s and len(s["registration_sha256"]) == 64
    with pytest.raises(SystemExit, match="只和 --cross-version"):
        tool.main(["rollout", *common[:-1], "--features", str(long), "--horizon", "64", "--base-features", str(base),
                   "--output", str(tmp_path/"r3.json")])
    assert not (tmp_path/"r2.json").exists() and not (tmp_path/"r3.json").exists()


def test_cross_version_refusal_is_reported(caches, readout_inputs, active, tmp_path, monkeypatch):
    base, _ = caches
    probe, truth = readout_inputs
    tool = _tool("state_readout")

    def refuse(*args, **kwargs):
        raise ValueError("checkpoint data provenance differs from the current features")
    monkeypatch.setattr(v7load, "load_v7_selected", refuse)
    with pytest.raises(SystemExit, match="跨版本读检查点没通过.*data provenance"):
        tool.main(["counterfactual", "--job", str(_job(tmp_path/"a")), "--probe", str(probe), "--truth", str(truth),
                   "--features", str(base), "--device", "cpu", "--cross-version", "--output", str(tmp_path/"x.json")])
    assert not (tmp_path/"x.json").exists()


def test_modal_cross_version(tmp_path_factory, real, active, tmp_path, monkeypatch):
    import subprocess
    from test_s25c_long_horizon import _clean_env
    root = tmp_path_factory.mktemp("s28c_modal")
    args = ["--system", "advection_diffusion", "--trajectories", "40", "--output", str(root/"ad")]
    for mode, extra in (("encode", ["--fake-encoder", "--device", "cpu", "--splits", "test"]), ("finalize", ["--splits", "test"])):
        r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), mode, *args, *extra], env=_clean_env(),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    spec = datasets.parse("advection_diffusion:40")
    active(spec)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    seen = {}
    monkeypatch.setattr(v7load, "load_v7_selected", _cross(seen))
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _no_same_version)
    tool = _tool("modal_spectrum")
    out = tmp_path/"m.json"
    tool.main(["--job", str(_job(tmp_path/"a", "po_jepa_full", spec.tag)), "--features", str(root/"ad"), "--output", str(out),
               "--device", "cpu", "--cross-version"])
    r = json.loads(out.read_text())
    assert seen["features"] == root/"ad" and seen["condition"] == "po_jepa_full" and seen["model"] == "POJEPA"
    assert r["registration_sha256"] is None and r["best"] == dict(step=7, checkpoint_sha256="a"*64) and r["comparison"]["samples"] == 20


# —— 结果根共用读法 ——

TIMES = (1., 2., 3., 4., 8., 12.)
TRAIN = (1., 2., 4., 8.)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def ckpt(condition, dataset, updates, variant=None):
    """合成任务选中检查点的 SHA（读出文件要记同一个）。"""
    return f"sha-{condition}-{dataset}-{updates}-{summary_tool.variant_label(summary_tool.variant_of(dict(variant=variant)))}"


def make_job(folder, condition, dataset, p, *, seed=1703, updates=2000, variant=None, failed=0, kind=None, registered=True):
    """评测行：2 条轨迹 × 每个 (时长, 网格) 1 个单点（8×8 只有训练时长），网格对 8、12 各 1 个。p 给每个量的值。
    registration.json 登记同一组查询（failed 行是登记的查询之一失败了）。"""
    job_dir = folder/"run"/"job"
    job = dict(condition=condition, dataset=dataset, seed=seed, updates=updates)
    if variant:
        job["variant"] = variant
    if kind:
        job["kind"] = kind
    write_json(job_dir/"job.json", job)
    write_json(job_dir/"report.json", dict(training=dict(completed_updates=updates, early_stopping=dict(stopped_early=False)),
                                           best=dict(step=updates, checkpoint_sha256=ckpt(condition, dataset, updates, variant))))
    write_json(job_dir/"COMPLETE.json", dict(report_sha256="x"))
    evaluation = job_dir/"evaluation"/condition
    queries, i = [], 0
    for tid in (0, 1):
        for t in TIMES:
            for g in (16, 12, 8):
                if g == 8 and t not in TRAIN:
                    continue
                v = dict(future_jepa_distance=p[f"f{g}"]+(p.get("bump", 0.) if g == 16 and t in (3., 12.) else 0.)+tid*p.get("spread", 0.),
                         tcd_normalized=p.get("tcd", 1.), delta_act=p.get("delta", .01))
                if g == 16:
                    v["rollout_future_jepa_distance"] = p.get(f"r{t:g}", v["future_jepa_distance"])
                q = dict(kind="point", trajectory_id=tid, start_tick=0, duration_cycles=t, grid_size=g, stratum=None)
                queries.append(q)
                write_json(evaluation/"rows"/f"{i:04d}.json", dict(status="ok", query=q, values=v))
                i += 1
        for g in (8, 12):
            q = dict(kind="pair", trajectory_id=tid, start_tick=0, duration_cycles=1., grid_size=g, stratum=None)
            queries.append(q)
            write_json(evaluation/"rows"/f"{i:04d}.json", dict(status="ok", query=q, values=dict(scd_normalized=p.get("scd", 1.))))
            i += 1
    for k in range(failed):
        q = dict(kind="point", trajectory_id=9, start_tick=k, duration_cycles=1., grid_size=16, stratum=None)
        queries.append(q)
        write_json(evaluation/"rows"/f"f{k}.json", dict(status="failed", query=q, values={}))
    if registered:
        write_json(evaluation/"registration.json", dict(condition=condition, queries=queries))
    return job_dir


P = dict(f16=1., f12=1.2, f8=1.4, bump=.3, tcd=.5, scd=.2, r8=2., r12=3.)


def test_row_problems_flags_duplicates_missing_and_unregistered_rows(tmp_path):
    """Codex S28c P1-1：重复键不能被排序靠后的行静默覆盖；行没覆盖登记的查询、失败行、没登记都报出来。"""
    ok = summary_tool.load_job(make_job(tmp_path/"a", "identity", "x-2000", P))
    assert summary_tool.row_problems(ok) == [] and len(ok["rows"]) == 36
    folder = make_job(tmp_path/"b", "identity", "x-2000", P)
    rows = folder/"evaluation"/"identity"/"rows"
    first = json.loads((rows/"0000.json").read_text())
    write_json(rows/"0000a.json", dict(first, values=dict(first["values"], future_jepa_distance=99.)))   # 同键、不同值，排在正确行之后
    b = summary_tool.load_job(folder)
    assert b["duplicate_rows"] == 1 and b["rows"][summary_tool._key(first["query"])]["values"] == first["values"]
    assert any("重复" in x for x in summary_tool.row_problems(b))
    d = summary_tool.load_job(make_job(tmp_path/"d", "identity", "x-2000", P))
    d["rows"].pop(next(iter(d["rows"])))
    assert any("没有覆盖登记的查询" in x for x in summary_tool.row_problems(d))
    e = summary_tool.load_job(make_job(tmp_path/"e", "identity", "x-2000", P, failed=1))
    assert any("失败" in x for x in summary_tool.row_problems(e))
    u = summary_tool.load_job(make_job(tmp_path/"u", "identity", "x-2000", P, registered=False))
    assert any("没有登记的评测查询" in x for x in summary_tool.row_problems(u))
    n = summary_tool.load_job(make_job(tmp_path/"n", "identity", "x-2000", dict(P, f12=float("nan"))))
    assert "评测值有非有限数" in summary_tool.row_problems(n)


def test_finished_attempt_follows_resume_dirs(tmp_path):
    assert summary_tool.finished_attempt(tmp_path/"job") is None
    (tmp_path/"job"/"run"/"job").mkdir(parents=True)
    (tmp_path/"job"/"run"/"job"/"job.json").write_text("{}")             # 第一次没跑完
    done = make_job(tmp_path/"job-resume1", "po_jepa_full", "x-2000", P)
    assert summary_tool.finished_attempt(tmp_path/"job") == done


# —— Codex S28c P2-3：训练完成、评测中断后续跑（-resume1 只有 resume_from，没有自己的 training/<条件>）——

def _resumed_layout(tmp_path, registration, *, linked_registration=None, linked_condition="po_jepa_full"):
    orig, resumed = tmp_path/"po_jepa_full"/"run"/"job", tmp_path/"po_jepa_full-resume1"/"run"/"job"
    write_json(orig/"job.json", dict(condition=linked_condition, dataset="double_well-2000", seed=1703, resume_from=None, training_run=None))
    write_json(orig/"preregistration.json", linked_registration or registration)
    write_json(orig/"training"/linked_condition/"report.json", dict(best=dict(step=10, checkpoint_provenance="p")))
    write_json(orig/"training"/linked_condition/"COMPLETE.json", {})
    # prereg item 31(a): load_for_evaluation compares the training's calibration record (none read outside v7)
    write_json(orig/"training"/linked_condition/"registration.json", dict(calibration_files_sha256={}, calibration_inputs_required=[]))
    write_json(resumed/"job.json", dict(condition="po_jepa_full", dataset="double_well-2000", seed=1703,
                                        resume_from=str(tmp_path/"po_jepa_full"), training_run=None))
    write_json(resumed/"preregistration.json", registration)
    return orig, tmp_path/"po_jepa_full-resume1"


def test_load_for_evaluation_follows_resume_from(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from po_jepa.runtime import workflow
    registration = dict(source="s", delivery_manifest_sha256="m")
    monkeypatch.setattr(v7jobs.comparison, "preregister", lambda: (dict(source="s"), None, None))
    monkeypatch.setattr(workflow, "verify_bundle", lambda: "m")
    monkeypatch.setattr(workflow, "verify_selection", lambda root, report: None)
    monkeypatch.setattr(v7jobs.data.datasets, "active", lambda: SimpleNamespace(tag="double_well-2000"))
    monkeypatch.setattr(v7jobs.checks, "model_seed", lambda: 1703)
    monkeypatch.setattr(v7jobs.comparison, "build_condition", lambda c, d: ("model", "loss"))
    monkeypatch.setattr(v7jobs.comparison, "make_optimizer", lambda m: None)
    seen = {}
    monkeypatch.setattr(v7jobs.evaluation, "load_selected_checkpoint", lambda c, s, **kw: seen.update(root=kw["root"], selected=s))
    orig, resumed = _resumed_layout(tmp_path, registration)
    _, _, selected, _ = v7jobs.load_for_evaluation("po_jepa_full", resumed, "cpu")
    assert seen["root"] == orig/"training"/"po_jepa_full" and selected["step"] == 10
    read = lambda p: json.loads(Path(p).read_text())             # noqa: E731
    job = v7jobs._job_dir(resumed)
    assert v7jobs._linked_training_root(job, read(job/"job.json"), "po_jepa_full", registration, read) == orig/"training"/"po_jepa_full"
    assert v7load.training_dir(job, read(job/"job.json"), "po_jepa_full") == orig/"training"/"po_jepa_full"   # 两种读法同一个目录
    for kwargs, message in ((dict(linked_registration=dict(source="old", delivery_manifest_sha256="m")), "预登记"),
                            (dict(linked_condition="po_jepa_no_consistency"), "另一个条件")):
        _, resumed = _resumed_layout(tmp_path/message, registration, **kwargs)
        with pytest.raises(ValueError, match=message):
            v7jobs.load_for_evaluation("po_jepa_full", resumed, "cpu")

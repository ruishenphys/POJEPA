"""WMS-b 任务表（tools/make_wms_jobs.py）：每条命令都能被目标入口原样解析，段的顺序和条数对，输出确定。"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shlex

import pytest

from po_jepa.wms import arms
from po_jepa.wms import encode as we
from po_jepa.wms import training as wt

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_wms_jobs", ROOT/"tools"/"make_wms_jobs.py")
mj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mj)

TRAIN = ["--stage", "train", "--out-root", "D:/wms/out", "--run-root", "D:/wms/runs", "--scale", "3m", "--updates", "10000"]
ENCODE = ["--stage", "encode", "--data-root", "D:/wms/data", "--out-root", "D:/wms/out", "--upstream-root", "U",
          "--checkpoint", "C.pt", "--shards", "3"]


def _run(capsys, argv):
    assert mj.main(argv) == 0
    out = capsys.readouterr().out
    sections, current = [], None
    for line in out.splitlines():
        if line.startswith("# ====="):
            current = []
            sections.append((line, current))
        else:
            current.append(shlex.split(line))
    return out, sections


def test_train_table_parses(capsys, monkeypatch):
    out, sections = _run(capsys, TRAIN)
    assert [len(c) for _, c in sections] == [3, 3*3*3]
    calls = []
    monkeypatch.setattr(wt, "calibrate", lambda run_root, out_root, **kw: calls.append(("cal", kw)) or
                        dict(sigma_z=1.0, space_weight=1.0))
    monkeypatch.setattr(wt, "train", lambda run_root, out_root, job, **kw: calls.append(("train", job, kw)) or 0)
    for _, commands in sections:
        for c in commands:
            assert c[:3] == ["python", "-m", "po_jepa.wms.training"]
            assert wt.main(c[3:]) == 0
    cal = [c[1] for c in calls if c[0] == "cal"]
    assert [k["env"] for k in cal] == list(mj.ENVS)
    assert all(k["scale"] == "3m" and k["updates"] == 10000 and k["encoder"] == "vjepa21" for k in cal)
    jobs = [c[1] for c in calls if c[0] == "train"]
    assert {(j.env, j.arm, j.seed) for j in jobs} == {(e, a, s) for e in mj.ENVS for a in arms.ARMS for s in arms.SEEDS}
    assert all(j.action_mechanism == "off" and j.scale == "3m" and j.updates == 10000 for j in jobs)
    capsys.readouterr()
    again, _ = _run(capsys, TRAIN)
    assert again == out                                                     # 两次输出逐字节相同


def test_train_table_subsets_and_refusals(capsys):
    _, sections = _run(capsys, TRAIN + ["--envs", "wall", "--arms", "lf,jepa_wm", "--seeds", "1704"])
    assert [len(c) for _, c in sections] == [1, 2]
    for bad in (["--arms", "lf,ac"], ["--seeds", "1"], ["--envs", "maze"], ["--arms", "lf,lf"]):
        with pytest.raises(SystemExit):
            mj.main(TRAIN + bad)
    for missing in ("--scale", "--updates", "--run-root"):
        i = TRAIN.index(missing)
        with pytest.raises(SystemExit):
            mj.main(TRAIN[:i] + TRAIN[i+2:])
    with pytest.raises(SystemExit):
        mj.main(TRAIN + ["--action-mechanism", "m1"])


def test_encode_table_parses(capsys, monkeypatch):
    _, sections = _run(capsys, ENCODE)
    assert [len(c) for _, c in sections] == [3, 3*len(we.SPLITS)*3, 3*len(we.SPLITS)]
    seen = []
    monkeypatch.setattr(we, "prepare", lambda env, d, o: seen.append(("prepare", env.name)) or
                        dict(env=env.name, sizes={}, splits={}, feature_rows=0, feature_bytes={}))
    monkeypatch.setattr(we, "build_row_encoder", lambda name, **kw: (name, kw))
    monkeypatch.setattr(we, "encode_split", lambda env, **kw: seen.append(("encode", env.name, kw["split"], kw["shard"],
                                                                          kw["encoder"][0])) or dict(count=0))
    monkeypatch.setattr(we, "write_manifest", lambda o, env, **kw: seen.append(("manifest", env.name, kw["split"],
                                                                               kw["shards"])) or dict(count=0))
    for _, commands in sections:
        for c in commands:
            assert c[:3] == ["python", "-m", "po_jepa.wms.encode"]
            assert we.main(c[3:]) == 0
    enc = {s[1:] for s in seen if s[0] == "encode"}
    assert enc == {(e, sp, (k, 3), "vjepa21") for e in mj.ENVS for sp in we.SPLITS for k in range(3)}
    assert {s[1:] for s in seen if s[0] == "manifest"} == {(e, sp, 3) for e in mj.ENVS for sp in we.SPLITS}
    for missing in ("--data-root", "--checkpoint", "--upstream-root"):
        i = ENCODE.index(missing)
        with pytest.raises(SystemExit):
            mj.main(ENCODE[:i] + ENCODE[i+2:])


PLAN = ["--stage", "plan", "--out-root", "D:/wms/out", "--data-root", "D:/wms/data", "--run-root", "D:/wms/runs",
        "--scale", "3m", "--updates", "10000", "--jepa-wms-root", "JW", "--upstream-root", "U", "--checkpoint", "C.pt",
        "--plan-root", "D:/wms/plan"]


def test_plan_table_parses(capsys, monkeypatch, tmp_path):
    """WMS-c 接入（2026-12-20）：plan 段每条命令都能被 planning.main / planning_report.main 原样解析；训练臂读的
    --run-dir 就是 train 段写的目录，规划编码器和 encode 段相同，参照行不读模型，干预只排 A1 的主代价。"""
    from po_jepa.wms import planning as pl
    from po_jepa.wms import planning_report as pr
    argv = PLAN[:-1] + [tmp_path.as_posix()]
    out, sections = _run(capsys, argv)
    E, A, S = len(mj.ENVS), len(arms.ARMS), len(arms.SEEDS)
    assert [len(c) for _, c in sections] == [E*3, E*A*S*2, E*S, 2]
    runs, reports = [], []
    monkeypatch.setattr(pl, "import_upstream", lambda root: None)
    monkeypatch.setattr(pl, "make_env", lambda env: None)
    monkeypatch.setattr(pl, "load_pusht_val", lambda prepared, data: (None, [50]*21, {"val_npz_sha256": "x"}))
    monkeypatch.setattr(pl, "pusht_dset_draws", lambda table, lengths: {e.index: (0, 0) for e in table})
    monkeypatch.setattr(pl, "same_encoder", lambda a, b: True)
    monkeypatch.setattr(wt, "load_for_planning", lambda arm, run_dir, device: (
        None, dict(env=Path(run_dir).parts[-6], arm=arm, seed=int(Path(run_dir).name[4:]), run_dir=str(Path(run_dir).as_posix()))))
    monkeypatch.setattr(we, "build_row_encoder", lambda name, **kw: type("E", (), {"identity": (name, kw["upstream_root"], kw["checkpoint"])})())
    monkeypatch.setattr(pl, "run", lambda env, **kw: runs.append((env.name, kw)) or kw["out_dir"])
    monkeypatch.setattr(pr, "summarize", lambda root, cost: reports.append((str(Path(root).as_posix()), cost)) or {})
    (tmp_path/"vjepa21"/arms.variant_tag("3m", 10000)).mkdir(parents=True)     # 真跑时由前面的规划命令建
    for _, commands in sections:
        for c in commands:
            if c[2] == "po_jepa.wms.planning_report":
                assert pr.main(c[3:]) == 0
            else:
                assert c[:3] == ["python", "-m", "po_jepa.wms.planning"]
                assert pl.main(c[3:]) == 0
    capsys.readouterr()
    root = tmp_path.as_posix() + "/vjepa21/" + arms.variant_tag("3m", 10000)
    refs = [(e, kw["row"]) for e, kw in runs if kw["row"] in pl.REFERENCE_ROWS]
    assert all(kw["model"] is None and kw["encoder"] is None for e, kw in runs if kw["row"] in pl.REFERENCE_ROWS)
    assert sorted(refs) == sorted((e, r) for e in mj.ENVS for r in pl.REFERENCE_ROWS)
    trained = [(e, kw) for e, kw in runs if kw["row"] in pl.ARMS]
    for e, kw in trained:
        ident = kw["identity"]["model"]
        want = wt.job_dir(Path("D:/wms/runs"), wt.Job(env=e, encoder="vjepa21", scale="3m", updates=10000,
                                                      seed=ident["seed"], arm=ident["arm"]))
        assert ident["run_dir"] == want.as_posix()
        assert kw["identity"]["encoder"] == ("vjepa21", Path("U"), Path("C.pt"))
        assert Path(kw["out_dir"]).as_posix().startswith(root + f"/{e}/{ident['arm']}/seed{ident['seed']}/")
    own = {(e, kw["row"], kw["identity"]["train_seed"], kw["cost"]) for e, kw in trained if kw["actions"] == "own"}
    assert own == {(e, a, s, c) for e in mj.ENVS for a in arms.ARMS for s in arms.SEEDS for c in pl.COSTS}
    zero = {(e, kw["row"], kw["identity"]["train_seed"], kw["cost"]) for e, kw in trained if kw["actions"] == "zero"}
    assert zero == {(e, "lf", s, pl.COSTS[0]) for e in mj.ENVS for s in arms.SEEDS}
    assert all((kw["task"] is not None) == (e == "pusht") for e, kw in runs)
    assert reports == [(root, c) for c in pl.COSTS]
    assert all((Path(root)/f"report.{c}.json").read_text() == "{}" for c in pl.COSTS)
    again, _ = _run(capsys, argv)
    assert again == out


def test_plan_table_subsets_and_refusals(capsys):
    _, sections = _run(capsys, PLAN + ["--envs", "wall", "--seeds", "1703", "--costs", "ln_l2", "--actzero-arms", ""])
    assert [len(c) for _, c in sections] == [3, 3, 0, 1]
    assert all("--prepared-root" not in " ".join(sum(c, [])) for _, c in sections)
    for bad in (["--costs", "l2"], ["--actzero-arms", "ac"], ["--arms", "lf", "--actzero-arms", "tf"]):
        with pytest.raises(SystemExit):
            mj.main(PLAN + bad)
    for missing in ("--plan-root", "--jepa-wms-root", "--checkpoint", "--run-root", "--data-root"):
        i = PLAN.index(missing)
        with pytest.raises(SystemExit):
            mj.main(PLAN[:i] + PLAN[i+2:])
    _, sections = _run(capsys, [a for a in PLAN[:PLAN.index("--data-root")] + PLAN[PLAN.index("--data-root")+2:]] +
                       ["--envs", "wall"])                                     # 没有 Push-T 就不要 --data-root
    assert [len(c) for _, c in sections][0] == 3

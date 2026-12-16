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

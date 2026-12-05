"""RESUME10K：第 10000 步起 selection-/updates 文件名变成五位数，续训前缀和画图都要按步数排，不能按文件名字典序。

用虚构账本（不构造模型、不读真实特征或权重）：20000 次更新、每 1000 步验证，和规模阶梯的 --updates 20000 同一节奏。
"""
from dataclasses import asdict
import json
import shutil
import pytest
import torch
from po_jepa.runtime import comparison, plots, resume, workflow

BUDGET, INTERVAL = 20000, 1000


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    comparison.data.cache._write_json(path, value)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """中断在第 12000 步验证之后的训练目录：验证点 0,1000,…,12000，更新记录 1..12000，检查点全留。"""
    root = tmp_path_factory.mktemp("ladder")/"po_jepa_full"
    sequence = [[comparison.data.WindowQuery(n % 160, n % 21, 1.)] for n in range(BUDGET)]
    state = torch.Generator().manual_seed(29).get_state()
    registration = dict(query_sequence_sha256=comparison.sequence_sha(sequence), early_stopping=None,
                        checkpoint_retention=None)
    _write(root/"query-sequence.json", dict(rows=[[asdict(q) for q in rows] for rows in sequence],
        query_sequence_sha256=registration["query_sequence_sha256"], generator_state=state.tolist(),
        generator_state_stage="after_complete_sequence_pre_generation"))
    last = 12000
    for number in range(1, last+1):
        _write(root/"updates"/f"{number:04d}.json", dict(completed_updates=number, next_batch_index=number,
            queries=[asdict(q) for q in sequence[number-1]], losses={"jepa": float(number)}))
    for step in range(0, last+1, INTERVAL):
        checkpoint = root/f"checkpoints/step-{step:04d}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(f"fictional {step}".encode())
        _write(root/"validations"/f"selection-{step:04d}.json", dict(step=step, mean=10.-step/2000.,
            windows=400, metric="future_jepa_distance", checkpoint=f"checkpoints/step-{step:04d}.pt",
            checkpoint_sha256=comparison.data.cache.file_sha(checkpoint)))
    return root, sequence, state, registration


@pytest.fixture
def selected(monkeypatch):
    """verify_selection 读 400 窗验证明细，和排序无关；这里只记下它拿到的选点序列。"""
    seen = []
    monkeypatch.setattr(workflow, "verify_selection", lambda source, report: seen.append(report))
    return seen


def test_resume_prefix_past_10000_is_in_step_order(run_dir, selected):
    """Codex 探针的原反例：最后验证点 ≥ 10000 时旧代码报 'resume validation prefix differs'。"""
    root, sequence, state, registration = run_dir
    step, rows, best = resume._prefix(root, sequence, state, registration, INTERVAL)
    assert step == 12000
    assert [r["step"] for r in rows] == list(range(0, 12001, INTERVAL))
    assert best["step"] == 12000 and selected[0]["completed_updates"] == 12000
    assert [r["step"] for r in selected[0]["validations"]] == list(range(0, 12001, INTERVAL))


def test_selection_paths_sort_by_step(run_dir):
    names = [p.name for p in resume._selection_paths(run_dir[0]/"validations")]
    assert names[8:13] == ["selection-8000.json", "selection-9000.json", "selection-10000.json",
                           "selection-11000.json", "selection-12000.json"]


@pytest.fixture
def damaged(run_dir, tmp_path, monkeypatch):
    """改坏用的副本：只复制验证选点；更新账本 1..12000 在原夹具里已核过，这里不重复读。"""
    root, sequence, state, registration = run_dir
    copy = tmp_path/"po_jepa_full"
    shutil.copytree(root/"validations", copy/"validations")
    shutil.copyfile(root/"query-sequence.json", copy/"query-sequence.json")
    (copy/"checkpoints").symlink_to(root/"checkpoints", target_is_directory=True)
    monkeypatch.setattr(resume, "verify_updates", lambda *a, **k: None)
    return copy, sequence, state, registration


@pytest.mark.parametrize("damage", ["leading_zero", "non_digit", "name_step_differs", "gap_at_10000"])
def test_bad_selection_names_still_refused(damaged, selected, damage):
    """按步数排不能放松核对：名字和步数对不上、写法不规范、缺 10000 都要拒绝。"""
    root, sequence, state, registration = damaged
    folder = root/"validations"
    if damage == "leading_zero":
        (folder/"selection-11000.json").rename(folder/"selection-011000.json")
    elif damage == "non_digit":
        shutil.copyfile(folder/"selection-11000.json", folder/"selection-11000b.json")
    elif damage == "name_step_differs":
        a, b = folder/"selection-10000.json", folder/"selection-11000.json"
        ra, rb = json.loads(a.read_bytes()), json.loads(b.read_bytes())
        a.write_text(json.dumps(rb), encoding="utf-8"); b.write_text(json.dumps(ra), encoding="utf-8")
    elif damage == "gap_at_10000":
        (folder/"selection-10000.json").unlink()
    with pytest.raises(ValueError):
        resume._prefix(root, sequence, state, registration, INTERVAL)


def test_resume_prefix_before_10000_unchanged(damaged, selected):
    """最后验证点在 10000 之前（旧代码本来就能续）的结果不变。"""
    root, sequence, state, registration = damaged
    for step in (10000, 11000, 12000):
        (root/"validations"/f"selection-{step:04d}.json").unlink()
    step, rows, _ = resume._prefix(root, sequence, state, registration, INTERVAL)
    assert step == 9000 and [r["step"] for r in rows] == list(range(0, 9001, INTERVAL))


def test_training_curves_past_10000_in_step_order(run_dir):
    curves = plots.training_curves(run_dir[0])
    assert curves["steps"] == list(range(1, 12001))
    assert curves["losses"]["jepa"] == [float(n) for n in range(1, 12001)]
    assert [r["step"] for r in curves["validation"]] == list(range(0, 12001, INTERVAL))

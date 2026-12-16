"""WMS-b：jepa-wms 三个环境的训练接入（docs/segments/WMS.md §8）。CPU、合成数据、假编码器。"""

import json
import math
import os
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from po_jepa.actions import model_action_norm_bound, split_action_segments
from po_jepa.geometry import regular_grid
from po_jepa.runtime import checks
from po_jepa.wms import arms
from po_jepa.wms import batches as bt
from po_jepa.wms import encode as we
from po_jepa.wms import envs as ev
from po_jepa.wms import training as tr
from po_jepa.wms import windows as wn

import test_wms_data as wa

ROOT = Path(__file__).resolve().parents[1]
SCHED = tr.Schedule(updates=6, microbatch=3, interval=3, early_stopping=None, durations=(1, 2))


@pytest.fixture(autouse=True)
def clean_env():
    """apply_env 直接写 os.environ；每个测试前后恢复。"""
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith("PO_JEPA_")]:
        del os.environ[name]
    yield
    os.environ.clear()
    os.environ.update(saved)


def patch_encoder():
    """token 之间有差别的假编码器（名字 fake → 来源是 development_smoke）：16×16 块的平均颜色和两帧差，固定随机投影。"""
    g = np.random.default_rng(0)
    w = g.standard_normal((6, 1408)).astype(np.float32)
    pos = g.standard_normal((256, 1408)).astype(np.float32)*0.3

    def patches(x):
        x = x.astype(np.float32)/255.
        return x.reshape(x.shape[0], 16, 16, 16, 16, 3).mean((2, 4)).reshape(x.shape[0], 256, 3)

    def encode(prev, cur):
        p = patches(cur)
        q = patches(prev if prev is not None else cur)
        return (np.concatenate([p, p - q], -1) @ w + pos).astype(np.float32)
    return we.RowEncoder(we.FAKE, True, {"name": we.FAKE, "note": "test patch encoder"}, encode)


@pytest.fixture(scope="module")
def maze(tmp_path_factory):
    """PointMaze 合成数据：20 条 × 23 步（每个相位 4–5 行），prepare + 假编码 train、selection 两个划分。"""
    root = tmp_path_factory.mktemp("wmsb")
    wa.make_maze(root, n=20, T=23)
    env = ev.get("pointmaze")
    we.prepare(env, root, root/"out")
    enc = patch_encoder()
    for split in ("train", "selection"):
        we.encode_split(env, data_root=root, out_root=root/"out", split=split, encoder=enc)
        we.write_manifest(root/"out", env, split=split, encoder=we.FAKE, shards=1)
    return root


@pytest.fixture(scope="module")
def trained(maze, tmp_path_factory):
    """标定一次、三臂各训 6 步（不在 fixture 外改环境）。"""
    saved = dict(os.environ)
    runs = tmp_path_factory.mktemp("runs")
    try:
        cal = tr.calibrate(runs, maze/"out", env="pointmaze", encoder=we.FAKE, scale="base", updates=2000, schedule=SCHED,
                           pretrain_updates=2, batches=2)
        codes = {}
        for arm in arms.ARMS:
            for name in [n for n in os.environ if n.startswith("PO_JEPA_")]:
                del os.environ[name]
            codes[arm] = tr.train(runs, maze/"out", tr.Job("pointmaze", we.FAKE, "base", 2000, 1703, arm), schedule=SCHED)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return runs, cal, codes


def data_for(maze, durations=(1, 2)):
    return tr.load_data(maze/"out", ev.get("pointmaze"), we.FAKE, durations)


# ---------------------------------------------------------------- 开关、协议、构造

def test_stage1_flags_match_formal_root():
    """开关集合 = make_v8_jobs.MAIN_STRUCTURE_FLAGS + --structure lf --space-structure inv-nyq（Stage 1 A1 的根）。"""
    sys.path.insert(0, str(ROOT/"tools"))
    import make_v8_jobs
    tokens = shlex.split(make_v8_jobs.MAIN_STRUCTURE_FLAGS + " --structure lf --space-structure inv-nyq")
    pairs = list(zip(tokens[::2], tokens[1::2]))
    assert pairs == [(flag, value) for flag, _, value in arms.STAGE1_FLAGS]
    run_py = (ROOT/"run.py").read_text(encoding="utf-8")
    for flag, name, _ in arms.STAGE1_FLAGS:
        assert f"('{flag}','{name}'," in run_py          # 和 run.py 设的环境变量同名


def test_apply_env_refuses_foreign_and_conflicting():
    with pytest.raises(ValueError, match="PO_JEPA_COARSE_STATE"):
        arms.apply_env("1m", 10000, 1703, environ={"PO_JEPA_COARSE_STATE": "0.1"})
    with pytest.raises(ValueError, match="PO_JEPA_STRUCTURE"):
        arms.apply_env("1m", 10000, 1703, environ={"PO_JEPA_STRUCTURE": "be"})
    with pytest.raises(ValueError, match="PO_JEPA_SCALE"):
        arms.apply_env("base", 10000, 1703, environ={"PO_JEPA_SCALE": "1m"})
    env = {}
    arms.apply_env("3m", 20000, 1705, environ=env)
    assert env["PO_JEPA_SCALE"] == "3m" and env["PO_JEPA_SEED"] == "1705" and env["PO_JEPA_UPDATES"] == "20000"
    assert env["PO_JEPA_STRUCTURE"] == "lf" and env["PO_JEPA_SPACE_STRUCTURE"] == "inv-nyq"


@pytest.mark.parametrize("scale", ["base", "1m"])
def test_protocol_changes_only_the_three_data_numbers(scale):
    arms.apply_env(scale, 10000, 1703)
    env = ev.get("pusht")
    base = checks.load_protocol()
    cfg = arms.protocol(env, dict(sigma_z=3.5, time_weight=0., space_weight=0.25))
    assert cfg["model"]["graph"]["sigma_z"] == 3.5 and cfg["loss"]["space_weight"] == 0.25 and cfg["loss"]["time_weight"] == 0.
    bound = model_action_norm_bound(ev.control_spec(env))
    assert bound == pytest.approx(math.sqrt(2)*ev.ACTION_BOUND_SIGMA, rel=1e-6)
    assert cfg["model"]["dynamics"]["action_norm_bound"] == bound
    stripped = json.loads(json.dumps(cfg))
    reference = json.loads(json.dumps(base))
    reference.pop("v7_uncalibrated", None)
    for c in (stripped, reference):
        c["model"]["graph"].pop("sigma_z"); c["loss"].pop("time_weight"); c["loss"].pop("space_weight")
        c["model"]["dynamics"].pop("action_norm_bound")
    assert stripped == reference
    with pytest.raises(ValueError, match="λ_t"):
        arms.protocol(env, dict(sigma_z=3.5, time_weight=0.1, space_weight=0.2))


def test_build_po_matches_checks_build_full_model():
    arms.apply_env("base", 10000, 1704)
    cfg = checks.load_protocol()
    assert arms.model_hash(arms.build_po(cfg, "cpu")) == arms.model_hash(checks.build_full_model(cfg, torch.device("cpu")))


def test_loss_config_zero_weights_except_full():
    arms.apply_env("base", 10000, 1703)
    cfg = arms.protocol(ev.get("wall"), dict(sigma_z=2., time_weight=0., space_weight=0.3))
    assert arms.loss_config(cfg, "po_jepa_full").space_weight == 0.3
    for condition in ("matched_transformer", "jepa_wm_small", "po_jepa_no_consistency"):
        lc = arms.loss_config(cfg, condition)
        assert lc.time_weight == 0. and lc.space_weight == 0.


def test_jepa_wm_is_10d_and_matched_at_base():
    arms.apply_env("base", 10000, 1703)
    cfg = arms.protocol(ev.get("wall"), dict(sigma_z=2., time_weight=0., space_weight=0.3))
    model, info = arms.build("jepa_wm", cfg, "cpu")
    assert model.ac.core.action_encoder.in_features == 10 and info["spec"]["action_dim"] == 10
    assert info["parameter_match"]["matched"]
    with pytest.raises(ValueError):
        arms.WMSACSpec(**{**arms.asdict(model.spec), "conditioning": "token", "context_frames": 0})


@pytest.mark.parametrize("scale", ["1m", "3m", "10m", "30m"])
def test_jepa_wm_tier_is_reselected_for_10d(scale):
    """档位下 A6：TIERB 的候选和规则，按 10 维模型的参数数重选；选中的是差最小的候选，差 ≤ 1%，构造出的模型就是它。"""
    arms.apply_env(scale, 10000, 1703)
    cfg = arms.protocol(ev.get("wall"), dict(sigma_z=2., time_weight=0., space_weight=0.3))
    po = arms.comparison.parameter_counts(arms.build_po(cfg, torch.device("cpu")))["total"]
    chosen = arms.choose_jepa_wm(po)
    tier = checks.scale_tier()
    hidden = arms.comparison._scale_baselines_tier(scale)["mlp_hidden_candidates"]
    assert [r["mlp_hidden"] for r in chosen["candidates"]] == hidden and chosen["tier"] == scale
    for r in chosen["candidates"]:                                           # 候选的参数数按 10 维模型独立数一遍
        spec = arms.WMSACSpec(**r["spec"])
        assert (spec.action_dim, spec.width, spec.depth, spec.heads) == (10, tier["transformer"]["width"],
                                                                         tier["transformer"]["layers"], tier["transformer"]["heads"])
        assert int(spec.width*spec.mlp_ratio) == r["mlp_hidden"]
        assert r["parameters"] == arms.ac_baseline.parameter_count(arms.ac_baseline.ACPredictor(spec))
        assert r["absolute_difference"] == abs(r["parameters"] - po)
    best = min(chosen["candidates"], key=lambda r: (abs(r["parameters"] - po), r["mlp_hidden"]))
    assert chosen["mlp_hidden"] == best["mlp_hidden"] and chosen["parameters"] == best["parameters"]
    assert chosen["parameter_match"]["matched"] and abs(chosen["parameters"] - po) <= 0.01*po
    two = arms.comparison.choose_jepa_wm()                                   # 仿真的 2 维版本：只差动作嵌入的 8·宽 个参数
    same = next(r for r in chosen["candidates"] if r["mlp_hidden"] == two["mlp_hidden"])
    assert same["parameters"] - two["transformer_parameters"] == 8*tier["transformer"]["width"]
    lo, hi = chosen["candidates"][0], chosen["candidates"][1]               # 同差取隐层宽小的
    if (lo["parameters"] + hi["parameters"]) % 2 == 0:
        assert arms.choose_jepa_wm((lo["parameters"] + hi["parameters"])//2)["mlp_hidden"] == lo["mlp_hidden"]
    else:
        assert scale != "1m"                                                 # 至少 1m 档要真的测到并列
    if scale == "1m":
        model, info = arms.build("jepa_wm", cfg, "cpu")
        assert info["parameters"] == chosen["parameters"] and info["mlp_hidden"] == chosen["mlp_hidden"]
        assert model.ac.core.action_encoder.in_features == 10 and info["spec"]["action_dim"] == 10
        assert info["scale_baselines_config_sha256"] == chosen["scale_baselines_config_sha256"]


def test_jepa_wm_refuses_unmatched(monkeypatch):
    arms.apply_env("1m", 10000, 1703)
    with pytest.raises(ValueError, match="1%"):
        arms.build_jepa_wm("cpu", 2_000_000)


# ---------------------------------------------------------------- 窗口和批

def test_window_space_enumerates_every_window_once(maze):
    data = data_for(maze)
    for span in (1, 2, 3):
        seen = [(it.stem, s) for c in range(data.train.total(span)) for it, s in [data.train.locate(span, c)]]
        expected = [(it.stem, s) for it in data.train.items for s in range(max(it.rows - span, 0))]
        assert seen == expected


def test_training_windows_deterministic_and_train_only(maze):
    data = data_for(maze)
    a = wn.training_windows(data.train, seed=1703, step=5, batch=8, durations=(1, 2))
    b = wn.training_windows(data.train, seed=1703, step=5, batch=8, durations=(1, 2))
    c = wn.training_windows(data.train, seed=1704, step=5, batch=8, durations=(1, 2))
    d = wn.training_windows(data.train, seed=1703, step=6, batch=8, durations=(1, 2))
    assert [w["id"] for w in a] == [w["id"] for w in b] != [w["id"] for w in c]
    assert [w["id"] for w in a] != [w["id"] for w in d]                     # 每步一批新的窗口
    train = {f"{p}-{i:05d}" for p, i in data.store.index["splits"]["train"]}
    assert all(w["item"].stem.rsplit("-p", 1)[0] in train and w["start"] + w["duration"] <= w["item"].rows - 1 for w in a)


def test_selection_windows_frozen_and_disjoint(maze):
    data = data_for(maze)
    again = data_for(maze)
    assert wn.list_sha256(data.selection) == wn.list_sha256(again.selection)
    sel = {f"{p}-{i:05d}" for p, i in data.store.index["splits"]["selection"]}
    planning = {f"{p}-{i:05d}" for p, i in data.store.index["splits"]["planning"]}
    stems = {w["item"].stem.rsplit("-p", 1)[0] for w in data.selection}
    assert stems <= sel and not stems & planning
    assert sorted({w["duration"] for w in data.selection}) == [1, 2]
    with pytest.raises(ValueError):
        bt.FeatureStore(maze/"out", ev.get("pointmaze"), we.FAKE, splits=("planning",))
    space = wn.WindowSpace(wn.items(ev.get("pointmaze"), data.store.index, "selection"))
    every = wn.selection_windows(ev.get("pointmaze"), space, (1, 2), per_duration=10**6)
    for d in (1, 2):                                                         # 候选 = 全部合法 (项, s)，s + d ≤ K − 1
        got = sorted((w["item"].stem, w["start"]) for w in every if w["duration"] == d)
        assert got == sorted((it.stem, s) for it in space.items for s in range(max(it.rows - d, 0)))
        first = [w for w in data.selection if w["duration"] == d]
        assert [w["id"] for w in first] == [w["id"] for w in every if w["duration"] == d][:len(first)]


def test_action_scale_divides_file_actions(maze):
    """文件动作先除 action_scale（Push-T 是 100）再归一化：窗口控制和 AC 片段两条路都核。"""
    from dataclasses import replace
    data = data_for(maze)
    env = replace(ev.get("pointmaze"), action_scale=4.0)
    data.store.env = env
    item = next(it for it in data.train.items if it.rows >= 4)
    w = dict(id=wn.window_id(item, 3, 0), item=item, duration=3, start=0)
    batch = bt.make_batch([w], data.store, data.acts, bt.training_provenance(data.store, "x"*64), "cpu")
    raw = data.acts.actions[item.part][item.index, item.phase:item.phase+15]
    expected = (raw/4.0 - np.array(env.action_mean))/np.array(env.action_std)
    assert np.allclose(batch.controls.u_values[0, :15].double().numpy(), expected, atol=1e-5)
    _, _, clip_actions = bt.load_clips([dict(id=wn.clip_id(item, 0), item=item, start=0, rows=4)], data.store, data.acts)
    assert np.allclose(clip_actions[0].reshape(15, 2).double().numpy(), expected, atol=1e-5)


def test_window_controls_segments_and_actions(maze):
    data = data_for(maze)
    env = ev.get("pointmaze")
    item = next(it for it in data.train.items if it.phase == 3 and it.rows >= 3)
    w = dict(id=wn.window_id(item, 2, 1), item=item, duration=2, start=1)
    batch = bt.make_batch([w], data.store, data.acts, bt.training_provenance(data.store, "x"*64), "cpu")
    c = batch.controls
    assert int(c.n_segments[0]) == 10 and float(c.duration[0]) == 2.0
    assert torch.equal(c.starts[0, :10], torch.arange(10, dtype=torch.float64)/5)
    assert torch.equal(c.ends[0, :10], (torch.arange(10, dtype=torch.float64)+1)/5)
    first = item.phase + ev.FRAMESKIP*1                                       # f_s = p + 5s
    raw = data.acts.actions[item.part][item.index, first:first+10]
    expected = (raw/env.action_scale - np.array(env.action_mean))/np.array(env.action_std)
    assert np.allclose(c.u_values[0, :10].double().numpy(), expected, atol=1e-5)
    z = data.store.rows(item, [1, 3])
    assert torch.equal(batch.raw_z[0], z[0]) and torch.equal(batch.raw_target[0], z[1])
    assert float(batch.target_time_seconds[0] - batch.observed_time_seconds[0]) == pytest.approx(2*env.interval_seconds)
    pair = split_action_segments(c, tau=batch.tau, sigma=batch.sigma)      # 时间一致性在 d/2 处切分
    assert float(pair.first.duration[0]) == 1.0 and float(pair.second.duration[0]) == 1.0
    one = dict(id=wn.window_id(item, 1, 0), item=item, duration=1, start=0)
    b1 = bt.make_batch([one], data.store, data.acts, bt.training_provenance(data.store, "x"*64), "cpu")
    split_action_segments(b1.controls, tau=b1.tau, sigma=b1.sigma)         # d = 1：切在段内部 0.5


def test_clip_actions_match_planning_forward(maze):
    """片段的 10 维动作（训练）和 WMSJepaWM 从控制拼出的 10 维动作（验证、规划）逐位相同，顺序是 [a0x,a0y,…,a4x,a4y]。"""
    data = data_for(maze)
    item = next(it for it in data.train.items if it.rows >= 4)
    clip = dict(id=wn.clip_id(item, 0), item=item, start=0, rows=4)
    _, feats, clip_actions = bt.load_clips([clip], data.store, data.acts)
    w = dict(id=wn.window_id(item, 3, 0), item=item, duration=3, start=0)
    batch = bt.make_batch([w], data.store, data.acts, bt.training_provenance(data.store, "x"*64), "cpu")
    actions, steps = arms.frameskip_actions(batch.controls, batch.duration)
    assert int(steps[0]) == 3 and torch.equal(actions, clip_actions)
    seg = batch.controls.u_values[0, :15].reshape(3, 5, 2)
    assert torch.equal(actions[0, 1, :2], seg[1, 0]) and torch.equal(actions[0, 1, 8:], seg[1, 4])
    assert torch.equal(feats[0, 0], batch.raw_z[0]) and torch.equal(feats[0, 3], batch.raw_target[0])


def test_jepa_wm_forward_is_rollout(maze):
    arms.apply_env("base", 2000, 1703)
    data = data_for(maze)
    cfg = arms.protocol(ev.get("pointmaze"), dict(sigma_z=2., time_weight=0., space_weight=0.3))
    model, _ = arms.build("jepa_wm", cfg, "cpu")
    model.eval()
    items = [it for it in data.train.items if it.rows >= 4][:2]
    ws = [dict(id=wn.window_id(it, d, 0), item=it, duration=d, start=0) for it, d in zip(items, (3, 1))]
    batch = bt.make_batch(ws, data.store, data.acts, bt.training_provenance(data.store, "x"*64), "cpu")
    with torch.no_grad():
        out = model(batch.raw_z, batch.controls, batch.duration, regular_grid(16, 16))
        actions, _ = arms.frameskip_actions(batch.controls, batch.duration)
        z0 = torch.nn.functional.layer_norm(batch.raw_z, (1408,))
        roll = model.ac.rollout(z0, actions, 16, 16)
    assert torch.equal(out[0], roll[0, 2]) and torch.equal(out[1], roll[1, 0])


def test_provenance_fake_is_development_only(maze):
    data = data_for(maze)
    p = bt.training_provenance(data.store, "x"*64)
    assert p["evidence_role"] == bt.SYNTHETIC_ROLE and p["split"] == bt.SYNTHETIC_SPLIT
    assert set(bt.wms_sources()) <= set(p["source_files_sha256"])


def _direct_imports(path: Path) -> set[str]:
    """一个源码文件直接 import 的 po_jepa 模块文件（相对仓库根；包的 __init__ 不算）。按 AST，含函数里的 import。"""
    import ast
    src = ROOT/"src"
    package = path.relative_to(src).with_suffix("").parts[:-1]

    def module_file(module):
        base = src/Path(*module.split("."))
        return base.with_suffix(".py") if base.with_suffix(".py").is_file() else None

    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = list(package)[:len(package) - (node.level - 1)]
                base = ".".join([*parts, base]) if base else ".".join(parts)
            found |= {base, *(f"{base}.{a.name}" for a in node.names)}
    files = {module_file(m) for m in found if m.startswith("po_jepa")} - {None}
    return {f.relative_to(ROOT).as_posix() for f in files}


def test_source_list_is_closed_under_direct_imports():
    """Codex WMS-b-fix1 P2（漏了 spectral_backends.py）：登记的源码清单对直接 import 封闭，
    不在清单里的直接依赖必须在 SOURCES_NOT_ON_PATH 里写明理由。"""
    listed = set(bt.source_hashes())
    assert {"src/po_jepa/spectral_backends.py", "src/po_jepa/spectral.py", "src/po_jepa/wms/arms.py"} <= listed
    assert not listed & set(bt.SOURCES_NOT_ON_PATH)
    assert all((ROOT/name).is_file() and reason for name, reason in bt.SOURCES_NOT_ON_PATH.items())
    assert _direct_imports(ROOT/"src/po_jepa/spectral.py") >= {"src/po_jepa/spectral_backends.py"}   # 探针本身看得见这条依赖
    open_ends = {name: sorted(_direct_imports(ROOT/name) - listed - set(bt.SOURCES_NOT_ON_PATH)) for name in sorted(listed)}
    assert {k: v for k, v in open_ends.items() if v} == {}


def test_wms_sources_exclude_only_planning_files(tmp_path, monkeypatch):
    """训练登记的源码 = wms 目录下全部 *.py，只排除点名的两个规划专用文件；别的新文件默认算进来。"""
    names = [Path(n).name for n in bt.wms_sources()]
    assert {"arms.py", "batches.py", "windows.py", "training.py", "envs.py", "data.py", "encode.py"} <= set(names)
    assert not set(names) & set(bt.PLANNING_ONLY) and bt.PLANNING_ONLY == ("planning.py", "planning_report.py")
    wms = tmp_path/"src"/"po_jepa"/"wms"
    wms.mkdir(parents=True)
    for name in ("arms.py", "planning.py", "planning_report.py", "planning_extra.py"):
        (wms/name).write_text("x")
    monkeypatch.setattr(bt.cache, "ROOT", tmp_path)
    assert bt.wms_sources() == ["src/po_jepa/wms/arms.py", "src/po_jepa/wms/planning_extra.py"]


# ---------------------------------------------------------------- 标定、训练、选点、规划加载

def test_calibration_values(trained):
    _, cal, _ = trained
    assert cal["time_weight"] == 0. and cal["space_weight"] > 0 and cal["sigma_z"] > 0
    m = cal["median"]
    assert cal["space_weight"] == pytest.approx(cal["rho"]*m["grad_jepa"]/m["grad_space"])
    assert cal["evidence_role"] == bt.SYNTHETIC_ROLE


def test_sigma_z_rows_and_value(maze, trained):
    """σ_z：训练集相位 0 的项等距取 sigma_z_ids 条，每条第 0、⌊K/3⌋、⌊2K/3⌋ 行；独立重算一遍。"""
    _, cal, _ = trained
    arms.apply_env("base", 2000, 1703)
    cfg = arms.protocol(ev.get("pointmaze"), None)
    n, qdim, qseed = cfg["calibration"]["sigma_z_ids"], cfg["model"]["graph"]["q_dim"], cfg["model"]["graph"]["q_seed"]
    data = data_for(maze)
    phase0 = [it for it in data.train.items if it.phase == 0]
    chosen = [phase0[int(i*len(phase0)/n)] for i in range(n)]
    assert [r["stem"] for r in cal["sigma"]["sigma_z_rows"]] == [it.stem for it in chosen]
    assert [r["rows"] for r in cal["sigma"]["sigma_z_rows"]] == [sorted({0, it.rows//3, 2*it.rows//3}) for it in chosen]
    u, r = torch.linalg.qr(torch.randn(1408, qdim, generator=torch.Generator().manual_seed(qseed), dtype=torch.float64))
    q = (u*torch.sign(r.diagonal())).T
    sq = []
    for it in chosen:
        for row in sorted({0, it.rows//3, 2*it.rows//3}):
            z = data.store.rows(it, [row])[0].double()@q.T
            dist = torch.cdist(z, z).square()
            sq.append(dist[~torch.eye(256, dtype=torch.bool)])
    assert cal["sigma_z"] == pytest.approx(float(torch.cat(sq).median().sqrt()), rel=1e-6)


def test_three_arms_train_select_and_load(maze, trained):
    runs, _, codes = trained
    assert codes == {arm: 0 for arm in arms.ARMS}
    kinds = dict(lf="POJEPA", tf="TokenTransformer", jepa_wm="WMSJepaWM")
    for arm in arms.ARMS:
        job = tr.Job("pointmaze", we.FAKE, "base", 2000, 1703, arm)
        d = tr.job_dir(runs, job)
        sel = json.loads((d/"selection.json").read_text())
        steps = [v["step"] for v in sel["validations"]]
        assert steps == [0, 3, 6]
        counts = {str(d): sum(w["duration"] == d for w in data_for(maze).selection) for d in (1, 2)}
        for v in sel["validations"]:                                         # 指标 = 全部选择集窗口的均值
            assert v["windows"] == sum(counts.values())
            assert v["mean"] == pytest.approx(sum(v["by_duration"][k]*n for k, n in counts.items())/v["windows"], rel=1e-9)
        best = min(sel["validations"], key=lambda r: (r["mean"], r["step"]))
        assert sel["selected_step"] == best["step"]
        model, ident = tr.load_for_planning(arm, d, "cpu")
        assert type(model).__name__ == kinds[arm] and not model.training
        assert all(not p.requires_grad for p in model.parameters())
        assert ident["selected_step"] == best["step"] and ident["condition"] == arms.CONDITION[arm]
        with pytest.raises(ValueError):
            tr.load_for_planning("tf" if arm != "tf" else "lf", d, "cpu")
    assert not [n for n in os.environ if n.startswith("PO_JEPA_")]          # load_for_planning 不留环境


def test_resume_is_bitwise(maze, trained, tmp_path):
    """中断（存续跑点、退出 75）再接着跑，和不中断逐位相同。单线程（CPU 多线程归约本身不逐位确定，和续跑无关）。"""
    runs, _, _ = trained
    import shutil
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        job = tr.Job("pointmaze", we.FAKE, "base", 2000, 1703, "lf")
        roots = {}
        for name in ("whole", "split"):
            roots[name] = tmp_path/name
            shutil.copytree(tr.variant_root(runs, "pointmaze", we.FAKE, "base", 2000)/"calibration",
                            tr.variant_root(roots[name], "pointmaze", we.FAKE, "base", 2000)/"calibration")
        assert tr.train(roots["whole"], maze/"out", job, schedule=SCHED) == tr.EXIT_DONE
        for n in [n for n in os.environ if n.startswith("PO_JEPA_")]:
            del os.environ[n]
        assert tr.train(roots["split"], maze/"out", job, schedule=SCHED, stop_after=4) == tr.EXIT_REQUEUE
        for n in [n for n in os.environ if n.startswith("PO_JEPA_")]:
            del os.environ[n]
        assert (tr.job_dir(roots["split"], job)/"checkpoints"/"resume.pt").exists()
        assert tr.train(roots["split"], maze/"out", job, schedule=SCHED) == tr.EXIT_DONE
        assert not (tr.job_dir(roots["split"], job)/"checkpoints"/"resume.pt").exists()
    finally:
        torch.set_num_threads(threads)
    a = torch.load(tr.job_dir(roots["whole"], job)/"checkpoints"/"step-000006.pt", weights_only=True)
    b = torch.load(tr.job_dir(roots["split"], job)/"checkpoints"/"step-000006.pt", weights_only=True)
    assert a["validations"] == b["validations"]
    assert all(torch.equal(a["model_state"][k], b["model_state"][k]) for k in a["model_state"])


def test_registration_mismatch(maze, trained, tmp_path):
    runs, _, _ = trained
    import shutil
    other = tmp_path/"runs"
    shutil.copytree(runs, other)
    job = tr.Job("pointmaze", we.FAKE, "base", 2000, 1703, "tf")
    (tr.job_dir(other, job)/"COMPLETE.json").unlink()
    reg = tr.job_dir(other, job)/"registration.json"
    doc = json.loads(reg.read_text()); doc["schedule"]["interval"] = 2
    reg.write_text(json.dumps(doc))
    with pytest.raises(tr.RegistrationMismatch):
        tr.train(other, maze/"out", job, schedule=SCHED)


def _clear_env():
    for name in [n for n in os.environ if n.startswith("PO_JEPA_")]:
        del os.environ[name]


def _train(runs, maze, job, **kw):
    """一个进程里连着跑不同种子的任务：每次先清掉上一个任务设的开关环境（正式运行是一条命令一个进程）。"""
    _clear_env()
    return tr.train(runs, maze/"out", job, **kw)


def _copy_runs(trained, tmp_path):
    import shutil
    other = tmp_path/"runs"
    shutil.copytree(trained[0], other)
    return other


def _edit_calibration(runs, **changes):
    """改标定记录并把 COMPLETE.json 的 SHA 配好（模拟“文件自洽、但不是在当前输入上标的”）。"""
    d = tr.variant_root(runs, "pointmaze", we.FAKE, "base", 2000)/"calibration"
    doc = json.loads((d/"calibration.json").read_text())
    doc.update(changes)
    (d/"calibration.json").write_text(json.dumps(doc))
    (d/"COMPLETE.json").write_text(json.dumps(dict(calibration_sha256=tr.cache.file_sha(d/"calibration.json"))))
    return doc


def test_calibration_provenance_is_checked(maze, trained, tmp_path, monkeypatch):
    """Codex WMS-b-r1 P1-1：标定必须是在当前的档位、步数、数据、编码器、源码、协议上标的；别的种子可以共用。"""
    runs = _copy_runs(trained, tmp_path)
    fresh = tr.Job("pointmaze", we.FAKE, "base", 2000, 1704, "tf")
    assert _train(runs, maze, fresh, schedule=SCHED) == 0            # 种子 1704 共用种子 1703 的标定
    original = _edit_calibration(runs)
    for key, value in (("scale", "30m"), ("updates", 20000), ("seed", 1704), ("train_manifest_sha256", "0"*64),
                       ("index_sha256", "0"*64), ("encoder_identity", {"name": "fake", "note": "other weights"}),
                       ("sources", {**original["sources"], "src/po_jepa/model.py": "0"*64}), ("protocol_sha256", "0"*64),
                       ("be_action_norm_bound", 1.0), ("schedule", {**original["schedule"], "microbatch": 5})):
        _edit_calibration(runs, **{**original, key: value})
        job = tr.Job("pointmaze", we.FAKE, "base", 2000, 1705, "tf")
        with pytest.raises(tr.RegistrationMismatch, match=key):
            _train(runs, maze, job, schedule=SCHED)
        assert not tr.job_dir(runs, job).exists()                            # 拒绝时不留登记
    _edit_calibration(runs, **original)
    assert "src/po_jepa/spectral_backends.py" in original["sources"]
    monkeypatch.setattr(bt, "source_hashes", lambda: {**original["sources"], "src/po_jepa/spectral_backends.py": "1"*64})
    with pytest.raises(tr.RegistrationMismatch, match="sources"):
        _train(runs, maze, tr.Job("pointmaze", we.FAKE, "base", 2000, 1705, "tf"), schedule=SCHED)
    monkeypatch.undo()
    _clear_env()
    data = data_for(maze)
    args = dict(env=ev.get("pointmaze"), scale="base", updates=2000, data=data, schedule=SCHED)
    tr.check_calibration(original, formal=False, **args)
    with pytest.raises(tr.RegistrationMismatch, match="pretrain_updates"):   # 正式运行不收测试用的预训练步数、批数
        tr.check_calibration(original, formal=True, **args)


def test_completed_job_is_reverified(maze, trained, tmp_path, monkeypatch):
    """Codex WMS-b-r1 P2：已完成的任务再跑同一条命令，也要重算登记并核 COMPLETE → selection → 检查点。"""
    runs = _copy_runs(trained, tmp_path)
    job = tr.Job("pointmaze", we.FAKE, "base", 2000, 1703, "tf")
    d = tr.job_dir(runs, job)
    assert _train(runs, maze, job, schedule=SCHED) == 0
    sel = json.loads((d/"selection.json").read_text())
    ck = d/"checkpoints"/sel["checkpoint"]
    saved = ck.read_bytes()
    ck.unlink()
    with pytest.raises(tr.RegistrationMismatch):
        _train(runs, maze, job, schedule=SCHED)
    ck.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
    with pytest.raises(tr.RegistrationMismatch):
        _train(runs, maze, job, schedule=SCHED)
    ck.write_bytes(saved)
    assert _train(runs, maze, job, schedule=SCHED) == 0
    sel_bytes = (d/"selection.json").read_bytes()
    (d/"selection.json").write_text(json.dumps({**sel, "selected_step": 3}))
    with pytest.raises(tr.RegistrationMismatch):
        _train(runs, maze, job, schedule=SCHED)
    (d/"selection.json").write_bytes(sel_bytes)
    assert _train(runs, maze, job, schedule=SCHED) == 0
    reg = json.loads((d/"registration.json").read_text())
    monkeypatch.setattr(bt, "source_hashes", lambda: {**reg["sources"], "src/po_jepa/model.py": "1"*64})
    with pytest.raises(tr.RegistrationMismatch):                             # 完成以后源码变了
        _train(runs, maze, tr.Job("pointmaze", we.FAKE, "base", 2000, 1703, "lf"), schedule=SCHED)
    monkeypatch.undo()
    reg_bytes = (d/"registration.json").read_bytes()                         # 截断的登记（Codex WMS-b-fix1 P3）
    for broken in (b"{", b"[1, 2]", b""):
        (d/"registration.json").write_bytes(broken)
        with pytest.raises(tr.RegistrationMismatch, match="registration.json"):
            _train(runs, maze, job, schedule=SCHED)
    (d/"registration.json").write_bytes(reg_bytes)
    assert _train(runs, maze, job, schedule=SCHED) == 0
    empty = tr.Job("pointmaze", we.FAKE, "base", 2000, 1705, "tf")           # 只有一个空的完成标记
    tr.job_dir(runs, empty).mkdir(parents=True)
    (tr.job_dir(runs, empty)/"COMPLETE.json").write_text("{}")
    with pytest.raises(tr.RegistrationMismatch):
        _train(runs, maze, empty, schedule=SCHED)
    def refuse(*args, **kw):
        raise tr.RegistrationMismatch("x")
    monkeypatch.setattr(tr, "train", refuse)                                 # 命令行把登记对不上报成退出码 2
    assert tr.main(["train", "--env", "pointmaze", "--out-root", "o", "--run-root", "r", "--encoder", we.FAKE,
                    "--scale", "base", "--updates", "2000", "--arm", "tf", "--seed", "1705", "--device", "cpu"]) == tr.EXIT_REGISTRATION


def test_load_for_planning_checks_sources(trained, monkeypatch):
    """Codex WMS-b-r1 P1-2：训练时登记的源码 SHA 和当前不同就不加载（初始权重哈希管不到前向的改动）。"""
    runs, _, _ = trained
    d = tr.job_dir(runs, tr.Job("pointmaze", we.FAKE, "base", 2000, 1703, "jepa_wm"))
    reg = json.loads((d/"registration.json").read_text())
    _, ident = tr.load_for_planning("jepa_wm", d, "cpu")
    assert len(ident["sources_sha256"]) == 64 and ident["calibration_sha256"] == reg["calibration_sha256"]
    assert "src/po_jepa/spectral_backends.py" in reg["sources"]
    for name in ("src/po_jepa/wms/arms.py", "src/po_jepa/spectral_backends.py"):
        monkeypatch.setattr(bt, "source_hashes", lambda name=name: {**reg["sources"], name: "1"*64})
        with pytest.raises(tr.RegistrationMismatch, match=Path(name).name):
            tr.load_for_planning("jepa_wm", d, "cpu")
    with pytest.raises(tr.RegistrationMismatch):
        tr.load_for_planning("jepa_wm", d.parent/"seed9999", "cpu")


def test_cli_refuses_unknown_mechanism():
    with pytest.raises(SystemExit):
        tr.main(["train", "--env", "wall", "--out-root", "o", "--run-root", "r", "--encoder", "fake", "--scale", "base",
                 "--updates", "2000", "--arm", "lf", "--seed", "1703", "--action-mechanism", "m1"])

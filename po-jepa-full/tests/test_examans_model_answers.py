"""EXAMANS：物理考卷的模型答卷（docs/segments/EXAMANS.md；src/po_jepa/runtime/exam_answer.py、tools/exam_answer.py）。

假特征用 tools/encode_v7.py --fake-encoder（子进程，同 S25e），读取时把 synthetic 标记换成 real。数据集是 double_well:40
（测试段 36–39，每条 5 个起点 tick 0、5、10、15、20），留出参数表用 double_well~prand=train / combo:40。

核：
① 读卷器公式（逐 token 无仿射 LN、展平、(x − mx)·w + my）对独立的 numpy 写法；粗化 R 和验卷脚本的 2×2 块平均是同一个；
② 一个窗口的预测：细网格两份只差动作、[0] 就是整帧主分数的 direct；粗网格在 8×8 上从 R z_s 出发；分步 = unit_rollout，T = 1 不另算；
③ answer() 的每个数组对手算；参数、训练模式不变；发散（非有限数）不出答卷；
④ 窗口登记、donor、prand、逐轨迹参数的核对；表名；臂和条件、结果根的核对；
⑤ 经典场景验卷目录的解析；
⑥ 工具端到端：键、形状、sha256、meta；路径、臂、测试调节项的拒绝；留出参数表；Stage 1 四种真实结构（未训练）能出答卷。
"""
import copy
import hashlib
import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from po_jepa import datasets, variants
from po_jepa.geometry import apply_spatial_transfer, build_spatial_transfer
from po_jepa.runtime import cache, checks, comparison, evaluation, exam_answer, state_readout, v7jobs
from po_jepa.runtime.addon import d4
from test_training import e06_config
from test_tierb_tier_baselines import formal, lf_cal, tc_file  # noqa: F401  (fixtures)
from test_scale import v20000  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"src"
BASE = datasets.parse("double_well:40")
TRAIN = datasets.parse("double_well~prand=train:40")
COMBO = datasets.parse("double_well~prand=combo:40")
EXTRAP = datasets.parse("double_well~prand=extrap:40")
TEST_IDS = tuple(range(36, 40))
STARTS = (0, 5, 10, 15, 20)
E = 1408
CPU = torch.device("cpu")


def _clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env.update(PYTHONPATH=str(SRC), OMP_NUM_THREADS="2")
    return env


def _encode(out, variant=""):
    args = ["--system", "double_well", "--trajectories", "40", "--output", str(out)]
    if variant:
        args += ["--variant", variant]
    for mode, extra in (("encode", ["--fake-encoder", "--device", "cpu", "--splits", "test"]), ("finalize", ["--splits", "test"])):
        r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), mode, *args, *extra],
                           env=_clean_env(), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    root = tmp_path_factory.mktemp("examans")
    for name, variant in (("base", ""), ("train", "prand=train"), ("combo", "prand=combo")):
        _encode(root/name, variant)
    return {name: root/name for name in ("base", "train", "combo")}


def _as_real(m):
    m = copy.deepcopy(m); g = m["generation"]
    g.update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=cache.CHECKPOINT_SHA,
             encoder_load_report=dict(sha256=cache.CHECKPOINT_SHA, encoder_key="target_encoder", strict=True,
                                      missing_keys=[], unexpected_keys=[]))
    return m


@pytest.fixture
def real(monkeypatch):
    original = cache._read_v7_cache
    monkeypatch.setattr(cache, "_read_v7_cache", lambda path, m, sha: original(path, _as_real(m), sha))
    monkeypatch.setattr(cache, "_VERIFIED_CACHE", {})


@pytest.fixture
def active():
    old = datasets.active()
    yield lambda spec: datasets._set_for_tests(spec)
    datasets._set_for_tests(old)


def _tool():
    spec = importlib.util.spec_from_file_location("exam_answer_tool_test", ROOT/"tools/exam_answer.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class ActionToy(torch.nn.Module):
    """Φ_T(z) = z + β·T²·q + γ·(∫u_x)·p（逐 token 相同）：读动作和时长，和网格大小无关（同 S25e 的测试模型）。"""
    def __init__(self):
        super().__init__()
        self.calls = []
        self.scale = torch.nn.Parameter(torch.ones(()))

    @staticmethod
    def integral(controls):
        n = int(controls.n_segments[0])
        return float(((controls.ends[0, :n]-controls.starts[0, :n]).double()*controls.u_values[0, :n, 0].double().cpu()).sum())

    def forward(self, raw, controls, duration, grid, **extra):
        t = float(duration[0])
        assert float(controls.duration[0]) == t and raw.shape[1] == grid.height*grid.width and not extra
        self.calls.append((t, grid.height, self.integral(controls), raw.clone()))
        q = torch.zeros(raw.shape[-1], dtype=torch.float64); q[0], q[1] = 1., -1.
        p = torch.zeros(raw.shape[-1], dtype=torch.float64); p[2], p[3] = 1., -1.
        return (raw.double()+.002*t*t*q+.5*self.integral(controls)*p).float()


class Diverged(ActionToy):
    def forward(self, raw, controls, duration, grid, **extra):
        out = super().forward(raw, controls, duration, grid, **extra)
        if float(duration[0]) == 4. and grid.height == 16:
            out[0, 3, 7] = float("nan")
        return out


def _reader_file(path, tokens, outputs, seed):
    g = np.random.default_rng(seed)
    w = (g.standard_normal((tokens*E, outputs))/np.sqrt(tokens*E)).astype(np.float32)
    mx = (.1*g.standard_normal(tokens*E)).astype(np.float32)
    my = g.standard_normal(outputs)
    np.savez(path, w=w, mx=mx, my=my)
    return path


def _numpy_reader(path, z):
    """独立写法：逐 token（最后一维）减均值、除以 sqrt(有偏方差 + eps)，展平，(x − mx)·w + my；全程 float64 的 numpy。"""
    d = np.load(path)
    z = np.asarray(z, dtype=np.float32).astype(np.float64)
    x = (z-z.mean(-1, keepdims=True))/np.sqrt(z.var(-1, keepdims=True)+1e-5)
    return (x.reshape(len(z), -1)-d["mx"].astype(np.float64))@d["w"].astype(np.float64)+d["my"]


@pytest.fixture(scope="module")
def reader_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("readers")
    return {("fine", "pos"): _reader_file(root/"linear100.npz", 256, 2, 1), ("fine", "vel"): _reader_file(root/"linear100_vel.npz", 256, 3, 2),
            ("coarse", "pos"): _reader_file(root/"coarse8_linear100.npz", 64, 2, 3)}


def _readers(reader_files):
    return {k: exam_answer.Reader(p, k[0]) for k, p in reader_files.items()}


def _raw(cache_dir, tid):
    return np.load(cache_dir/f"{tid:04d}"/"raw_z.npy").astype(np.float32)


def _pair(features, tid, s, t):
    q = evaluation.EvaluationQuery(tid, s, float(t), 16, "point")
    w = evaluation.load_test_window(features, q, "cpu")
    donor = evaluation.load_test_window(features, replace(q, trajectory_id=datasets.donor_id(tid)), "cpu")
    return w, donor


# ---------- ① 读卷器、粗化 ----------

def test_times_are_the_exam_durations():
    assert exam_answer.TIMES == (1, 2, 4, 8) == tuple(int(t) for t in evaluation.TRAIN_TIMES)
    assert exam_answer.GRID_SIDE == dict(fine=16, coarse=8)


@pytest.mark.parametrize("grid,tokens", [("fine", 256), ("coarse", 64)])
def test_reader_matches_the_independent_formula(tmp_path, grid, tokens):
    path = _reader_file(tmp_path/"r.npz", tokens, 3, 7)
    r = exam_answer.Reader(path, grid)
    g = torch.Generator().manual_seed(5)
    z = 3.*torch.randn(4, tokens, E, generator=g)+torch.randn(4, tokens, 1, generator=g)
    out = r(z)
    assert out.shape == (4, 3) and out.dtype == np.float64 and r.outputs == 3
    assert np.allclose(out, _numpy_reader(path, z.numpy()), rtol=0, atol=2e-5)
    assert np.abs(out-np.load(path)["my"]).max() > .1                       # 读数确实依赖特征，不只是 my
    # LN：每个 token 的平移和正的缩放不改读数（缩放只经 eps 进来）
    shifted = z*2.5+torch.randn(4, tokens, 1, generator=g)
    assert np.allclose(r(shifted), out, rtol=0, atol=1e-4)
    assert r.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert np.array_equal(r(z.double()), out)                               # 任意精度进来都先转 float32
    with pytest.raises(ValueError, match="个 token"):
        r(z[:, :-1])
    with pytest.raises(ValueError, match="个 token"):
        r(z[:, :, :-1])
    with pytest.raises(ValueError, match="nonfinite"):
        bad = z.clone(); bad[0, 0] = float("inf"); r(bad)


def test_reader_file_checks(tmp_path):
    good = _reader_file(tmp_path/"g.npz", 64, 2, 1)
    d = dict(np.load(good))
    with pytest.raises(ValueError, match="网格"):
        exam_answer.Reader(good, "native12")
    with pytest.raises(ValueError, match="个 token"):                       # 粗网格的权重当细网格读卷器：读的时候拒绝
        exam_answer.Reader(good, "fine")(torch.zeros(1, 256, E))
    with pytest.raises(ValueError, match="个 token"):
        exam_answer.Reader(good, "fine").check_width(E)
    exam_answer.Reader(good, "coarse").check_width(E)
    for name, change in (("w", d["w"][:-1]), ("mx", d["mx"][:-1]), ("my", d["my"][:-1])):
        np.savez(tmp_path/"bad.npz", **{**d, name: change})
        with pytest.raises(ValueError, match="形状"):
            exam_answer.Reader(tmp_path/"bad.npz", "coarse")
    w = d["w"].copy(); w[3, 1] = np.nan
    np.savez(tmp_path/"nan.npz", **{**d, "w": w})
    with pytest.raises(ValueError, match="非有限"):
        exam_answer.Reader(tmp_path/"nan.npz", "coarse")
    np.savez(tmp_path/"knn.npz", x=np.zeros((3, 4)), y=np.zeros((3, 2)), k=1)
    with pytest.raises(ValueError, match="不是线性读卷器"):
        exam_answer.Reader(tmp_path/"knn.npz", "fine")


def test_exam_coarsening_is_the_evaluation_restriction(caches, real, active):
    active(BASE)
    w, _ = _pair(caches["base"], 37, 10, 4)
    raw = w.inputs.raw_z
    mine = exam_answer.exam_coarsen(raw)
    start, target, grid = evaluation.spatial_view(w, 8)
    assert mine.shape == (1, 64, E) and (grid.height, grid.width) == (8, 8)
    assert torch.allclose(mine, start, rtol=0, atol=1e-6)
    assert torch.allclose(exam_answer.exam_coarsen(w.target.raw_z), target, rtol=0, atol=1e-6)
    # 按定义：粗 token (r, c) = 细 token (2r, 2c)、(2r, 2c+1)、(2r+1, 2c)、(2r+1, 2c+1) 的平均（行优先）
    for r, c in ((0, 0), (3, 5), (7, 7)):
        block = torch.stack([raw[0, (2*r+i)*16+2*c+j] for i in range(2) for j in range(2)]).mean(0)
        assert torch.allclose(mine[0, r*8+c], block, rtol=0, atol=1e-6)
    with pytest.raises(ValueError):
        exam_answer.exam_coarsen(torch.zeros(1, 15, 4))


# ---------- ② 一个窗口的预测 ----------

def test_predictions_of_one_window(caches, real, active):
    active(BASE)
    model = ActionToy()
    w, donor = _pair(caches["base"], 38, 10, 4)
    assert not evaluation.identical_controls(w.inputs.controls, donor.inputs.controls, w.inputs.duration)
    p = exam_answer.predictions(model, w, donor)
    calls = list(model.calls); model.calls.clear()
    # 细网格：[0] 就是整帧主分数的 direct（逐位）；[1] 只把动作换成 donor 的
    direct = d4.direct_prediction(model, w)[0]
    as_donor = replace(w, inputs=replace(w.inputs, controls=donor.inputs.controls))
    assert torch.equal(p["fine"][:1], direct) and torch.equal(p["fine"][1:], d4.direct_prediction(model, as_donor)[0])
    assert p["fine"].shape == (2, 256, E) and not torch.equal(p["fine"][0], p["fine"][1])
    # 两次前向：同一个起点、同一个时长和网格，只有动作不同；差 = γ·(∫u′_x − ∫u_x)·p
    (t0, g0, i0, raw0), (t1, g1, i1, raw1) = calls[:2]
    assert (t0, g0) == (t1, g1) == (4., 16) and torch.equal(raw0, raw1) and torch.equal(raw0, w.inputs.raw_z)
    assert i0 == pytest.approx(ActionToy.integral(w.inputs.controls), abs=1e-12)
    assert i1 == pytest.approx(ActionToy.integral(donor.inputs.controls), abs=1e-12) and i0 != i1
    diff = (p["fine"][1]-p["fine"][0]).double()
    assert torch.allclose(diff[:, 2], torch.full((256,), .5*(i1-i0), dtype=torch.float64), rtol=0, atol=1e-5)
    assert torch.allclose(diff[:, 3], -diff[:, 2], rtol=0, atol=1e-5) and float(diff[:, 4:].abs().max()) == 0.
    # donor 只给动作：它的起点和标签没进模型
    assert not torch.equal(donor.inputs.raw_z, w.inputs.raw_z)
    assert all(not torch.equal(c[3], donor.inputs.raw_z) for c in calls)
    # 粗网格：在 8×8 上从 R z_s 出发的同一种调用
    (t2, g2, i2, raw2), (t3, g3, i3, raw3) = calls[2:4]
    transfer = build_spatial_transfer(w.inputs.grid, target_height=8, target_width=8)
    coarse_start = apply_spatial_transfer(w.inputs.raw_z, transfer)
    assert (t2, g2, t3, g3) == (4., 8, 4., 8) and torch.equal(raw2, coarse_start) and torch.equal(raw3, coarse_start)
    assert (i2, i3) == (i0, i1) and p["coarse"].shape == (2, 64, E)
    assert torch.equal(p["coarse_start"], coarse_start) and torch.equal(p["coarse_target"], apply_spatial_transfer(w.target.raw_z, transfer))
    # 这个模型和网格无关，所以粗网格上的预测 = 细网格预测的 R（交换图成立时的样子）
    assert torch.allclose(p["coarse"], apply_spatial_transfer(p["fine"], transfer), rtol=0, atol=1e-5)
    # 分步：4 次时长 1 的调用，从上一步的原始预测出发
    steps = calls[4:]
    assert [(c[0], c[1]) for c in steps] == [(1., 16)]*4 and torch.equal(steps[0][3], w.inputs.raw_z)
    assert all(torch.equal(steps[k][3], model.forward(steps[k-1][3], *_step(w, k-1))) for k in range(1, 4))
    assert torch.equal(p["stepwise"], evaluation.unit_rollout(model, w.inputs.raw_z, w.inputs.controls, w.inputs.duration, w.inputs.grid))
    assert sum(c[2] for c in steps) == pytest.approx(i0, abs=1e-9)          # 四段动作合起来就是 u
    # 直接和分步在这个模型上不同（β·T² 对 4·β）
    assert not torch.allclose(p["stepwise"], p["fine"][:1], rtol=0, atol=1e-4)


def _step(w, k):
    """窗口 w 第 k 个 tick 的动作段和 (时长 1, 网格)。"""
    piece = d4.pieces(w.inputs.controls, (1.,)*int(float(w.inputs.duration[0])))[k]
    return piece, d4._cycles(1.), w.inputs.grid


def test_one_tick_window_has_no_separate_stepwise(caches, real, active):
    active(BASE)
    model = ActionToy()
    w, donor = _pair(caches["base"], 36, 20, 1)
    p = exam_answer.predictions(model, w, donor)
    assert p["stepwise"] is None and len(model.calls) == 4


def test_nonfinite_prediction_is_refused(caches, real, active):
    active(BASE)
    w, donor = _pair(caches["base"], 36, 0, 4)
    with pytest.raises(ValueError, match="发散"):
        exam_answer.predictions(Diverged(), w, donor)
    exam_answer.predictions(Diverged(), *_pair(caches["base"], 36, 0, 2))   # 别的时长照常


# ---------- ③ answer() ----------

def test_answer_arrays_against_manual(caches, real, active, reader_files):
    active(BASE)
    model = ActionToy()
    model.train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    readers = _readers(reader_files)
    wins = exam_answer.check_windows(np.array([(39, 15), (36, 0), (37, 10)]), BASE)
    out = exam_answer.answer(model, caches["base"], wins, readers, CPU)
    assert model.training and all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert set(out) == {"donors", "identical_controls", "stepwise|pos.pred", "stepwise|vel.pred",
                        *(f"{g}|{q}.{k}" for g, q in reader_files for k in ("pred", "real", "start"))}
    shapes = {k: v.shape for k, v in out.items()}
    assert shapes["fine|pos.pred"] == (3, 2, 4, 2) and shapes["fine|vel.pred"] == (3, 2, 4, 3) and shapes["coarse|pos.pred"] == (3, 2, 4, 2)
    assert shapes["fine|vel.real"] == (3, 4, 3) and shapes["coarse|pos.start"] == (3, 2) and shapes["stepwise|vel.pred"] == (3, 4, 3)
    assert out["donors"].tolist() == [36, 37, 38] == [datasets.donor_id(int(t)) for t, _ in wins]
    assert out["identical_controls"].shape == (3, 4) and out["identical_controls"].dtype == bool and not out["identical_controls"].any()
    assert all(v.dtype == np.float64 and np.isfinite(v).all() for k, v in out.items() if "|" in k)
    # 一个窗口的每个读数对独立写法（预测另算一遍，读卷器用 numpy 写法）
    for wi, (tid, s) in enumerate(wins.tolist()):
        raw = _raw(caches["base"], tid)
        for ti, t in enumerate((1, 2, 4, 8)):
            w, donor = _pair(caches["base"], tid, s, t)
            fine = [d4.direct_prediction(model, x)[0] for x in (w, replace(w, inputs=replace(w.inputs, controls=donor.inputs.controls)))]
            step = evaluation.unit_rollout(model, w.inputs.raw_z, w.inputs.controls, w.inputs.duration, w.inputs.grid)
            transfer = build_spatial_transfer(w.inputs.grid, target_height=8, target_width=8)
            half = w.inputs.duration*.5
            coarse = []
            for c in (w.inputs.controls, donor.inputs.controls):
                pair = comparison.split_action_segments(c, tau=half, sigma=half)
                coarse.append(model(apply_spatial_transfer(w.inputs.raw_z, transfer), comparison.concatenate_action_segments(pair.first, pair.second),
                                    w.inputs.duration, transfer.target))
            for q in ("pos", "vel"):
                f = reader_files["fine", q]
                for a in range(2):
                    assert np.allclose(out[f"fine|{q}.pred"][wi, a, ti], _numpy_reader(f, fine[a].numpy())[0], rtol=0, atol=2e-5)
                assert np.allclose(out[f"fine|{q}.real"][wi, ti], _numpy_reader(f, raw[s+t:s+t+1])[0], rtol=0, atol=2e-5)
                assert np.allclose(out[f"fine|{q}.start"][wi], _numpy_reader(f, raw[s:s+1])[0], rtol=0, atol=2e-5)
                assert np.allclose(out[f"stepwise|{q}.pred"][wi, ti], _numpy_reader(f, step.numpy())[0], rtol=0, atol=2e-5)
            f = reader_files["coarse", "pos"]
            pooled = lambda z: z.reshape(1, 8, 2, 8, 2, E).mean((2, 4)).reshape(1, 64, E)       # noqa: E731
            for a in range(2):
                assert np.allclose(out["coarse|pos.pred"][wi, a, ti], _numpy_reader(f, coarse[a].numpy())[0], rtol=0, atol=2e-5)
            assert np.allclose(out["coarse|pos.real"][wi, ti], _numpy_reader(f, pooled(raw[s+t:s+t+1]))[0], rtol=0, atol=2e-5)
            assert np.allclose(out["coarse|pos.start"][wi], _numpy_reader(f, pooled(raw[s:s+1]))[0], rtol=0, atol=2e-5)
    # T = 1：分步那一列就是直接预测的读数（逐位）；T ≥ 2 两者不同
    for q in ("pos", "vel"):
        assert np.array_equal(out[f"stepwise|{q}.pred"][:, 0], out[f"fine|{q}.pred"][:, 0, 0])
        assert not np.allclose(out[f"stepwise|{q}.pred"][:, 2], out[f"fine|{q}.pred"][:, 0, 2], rtol=0, atol=1e-6)
    # 原动作和 donor 动作的读数不同；真实未来、起点、预测三者不同；不同时长不同
    assert np.abs(out["fine|pos.pred"][:, 1]-out["fine|pos.pred"][:, 0]).min() > 1e-6
    assert np.abs(out["fine|pos.real"]-out["fine|pos.pred"][:, 0]).max() > 1e-4
    assert np.abs(out["fine|pos.real"][:, 0]-out["fine|pos.real"][:, 3]).max() > 1e-4
    # 行的顺序就是 wins 的顺序
    alone = exam_answer.answer(model, caches["base"], wins[1:2], readers, CPU)
    assert all(np.array_equal(alone[k][0], out[k][1]) for k in out)


def test_answer_marks_identical_controls(caches, real, active, reader_files, monkeypatch):
    active(BASE)
    seen = []
    original = evaluation.identical_controls

    def fake(executed, alternative, duration):
        seen.append(float(duration[0]))
        return float(duration[0]) == 2.
    monkeypatch.setattr(evaluation, "identical_controls", fake)
    readers = {("fine", "y"): exam_answer.Reader(reader_files["fine", "pos"], "fine")}
    out = exam_answer.answer(ActionToy(), caches["base"], np.array([(36, 5)]), readers, CPU)
    assert seen == [1., 2., 4., 8.] and out["identical_controls"].tolist() == [[False, True, False, False]]
    assert set(out) == {"donors", "identical_controls", "fine|y.pred", "fine|y.real", "fine|y.start", "stepwise|y.pred"}
    assert original is not fake


def test_answer_refusals(caches, real, active, reader_files):
    active(BASE)
    readers = _readers(reader_files)
    wins = np.array([(36, 0)])
    with pytest.raises(ValueError, match="发散"):
        exam_answer.answer(Diverged(), caches["base"], wins, readers, CPU)
    with pytest.raises(ValueError, match="细网格"):
        exam_answer.answer(ActionToy(), caches["base"], wins, {k: r for k, r in readers.items() if k[0] == "coarse"}, CPU)
    with pytest.raises(ValueError, match="细网格"):
        exam_answer.answer(ActionToy(), caches["base"], wins, {}, CPU)

    class Changing(ActionToy):
        def forward(self, raw, controls, duration, grid, **extra):
            with torch.no_grad():
                self.scale.add_(1.)
            return super().forward(raw, controls, duration, grid, **extra)
    with pytest.raises(RuntimeError, match="changed parameters"):
        exam_answer.answer(Changing(), caches["base"], wins, readers, CPU)

    class Mode(ActionToy):
        def forward(self, raw, controls, duration, grid, **extra):
            assert not self.training
            return super().forward(raw, controls, duration, grid, **extra)
    m = Mode(); m.train()
    exam_answer.answer(m, caches["base"], wins, readers, CPU)
    assert m.training
    # 特征目录不是当前数据集的：窗口身份核对拒绝
    active(TRAIN)
    with pytest.raises(ValueError):
        exam_answer.answer(ActionToy(), caches["base"], wins, readers, CPU)


# ---------- ④ 登记、绑定、表、臂 ----------

def test_check_windows():
    wins = exam_answer.check_windows(np.array([(36, 0), (36, 20), (39, 5)], dtype=np.int32), BASE)
    assert wins.dtype == np.int64 and wins.tolist() == [[36, 0], [36, 20], [39, 5]]
    for bad, match in ((np.array([(35, 0)]), "登记的测试窗口"), (np.array([(40, 0)]), "登记的测试窗口"), (np.array([(36, 3)]), "登记的测试窗口"),
                       (np.array([(36, 0), (36, 0)]), "重复"), (np.array([(36., 0.)]), "整数"), (np.array([36, 0]), "整数"),
                       (np.zeros((0, 2), dtype=int), "整数"), (np.array([(36, 0, 1)]), "整数")):
        with pytest.raises(ValueError, match=match):
            exam_answer.check_windows(bad, BASE)
    # 大数据集每条 2 个起点、按编号轮换：别的轨迹的起点不算
    big = datasets.parse("double_well:2000")
    mine = datasets.test_start_ticks(1800, big)
    other = next(s for s in STARTS if s not in mine)
    exam_answer.check_windows(np.array([(1800, mine[0]), (1800, mine[1])]), big)
    with pytest.raises(ValueError, match="登记的测试窗口"):
        exam_answer.check_windows(np.array([(1800, other)]), big)


def test_answers_binding():
    wins = np.array([(36, 0), (38, 10)])
    names = tuple(variants.PRAND["double_well"])
    params = lambda spec: np.array([[variants.trajectory_params("double_well", spec.knobs, int(t))[n] for n in names] for t, _ in wins])   # noqa: E731
    good = dict(donors=np.array([37, 39]), prand=np.array("train"), win_param_names=np.array(names), win_params=params(TRAIN))
    assert exam_answer.check_answers_binding(good, wins, TRAIN) == dict(donors=True, prand=True, win_params=list(names))
    assert exam_answer.check_answers_binding({}, wins, TRAIN) == {}
    assert exam_answer.check_answers_binding(dict(prand=np.array(""), win_param_names=np.array([]), win_params=np.zeros((2, 0))), wins, BASE) \
        == dict(prand=True)
    for change, match in ((dict(donors=np.array([37, 36])), "donors"), (dict(prand=np.array("combo")), "prand"),
                          (dict(win_params=params(COMBO)), "win_params"), (dict(win_params=params(TRAIN)[:1]), "win_params"),
                          (dict(win_params=params(TRAIN)*(1+1e-12)), "win_params")):
        with pytest.raises(ValueError, match=match):
            exam_answer.check_answers_binding({**good, **change}, wins, TRAIN)
    assert not np.array_equal(params(TRAIN), params(COMBO))                 # 留出档的参数确实不同，所以这一项核得出拿错档的答卷
    with pytest.raises(ValueError, match="prand"):
        exam_answer.check_answers_binding(good, wins, COMBO)
    with pytest.raises(ValueError, match="prand"):
        exam_answer.check_answers_binding(good, wins, BASE)


def test_table_of():
    assert exam_answer.table_of(BASE, BASE) == "ID" and exam_answer.table_of(TRAIN, TRAIN) == "ID"
    assert exam_answer.table_of(TRAIN, COMBO) == "combo" and exam_answer.table_of(TRAIN, EXTRAP) == "extrap"
    for train, test in ((COMBO, COMBO), (BASE, COMBO), (COMBO, EXTRAP), (TRAIN, BASE), (BASE, TRAIN),
                        (TRAIN, datasets.parse("double_well~gain=2,prand=combo:40")), (TRAIN, datasets.parse("double_well~prand=combo:2000")),
                        (datasets.parse("double_well~gain=2,prand=train:40"), COMBO)):
        with pytest.raises(ValueError):
            exam_answer.table_of(train, test)


def test_check_arm():
    dg, mr = dict(space_structure="inv-nyq-dg", structure="lf"), dict(multires_jepa="1")
    method = dict(space_structure="inv-nyq", structure="lf")
    assert exam_answer.root_kind(method) == "method" and exam_answer.root_kind({}) == "method"
    assert exam_answer.root_kind(dg) == "dg" and exam_answer.root_kind(mr) == "mr" and exam_answer.root_kind(dict(multires_jepa="0")) == "method"
    good = dict(A1=("po_jepa_full", method), A2=("po_jepa_no_consistency", method), A3=("matched_transformer", method),
                A4=("transformer_consistency", method), A5=("matched_transformer", mr), A6=("jepa_wm_small", method),
                A7=("po_jepa_full", dg))
    assert set(good) == set(exam_answer.ARMS)
    for arm, (condition, variant) in good.items():
        exam_answer.check_arm(arm, condition, variant)
        for other, (c2, v2) in good.items():
            if other != arm:                                               # 任何别的臂的任务目录都被拒绝
                with pytest.raises(ValueError, match=arm):
                    exam_answer.check_arm(arm, c2, v2)
    for bad in ("A0", "A8", "a1", "identity", ""):
        with pytest.raises(ValueError, match="--arm"):
            exam_answer.check_arm(bad, "po_jepa_full", method)
    with pytest.raises(ValueError, match="A1"):
        exam_answer.check_arm("A1", "identity", method)


# ---------- ⑤ 经典场景验卷目录 ----------

def _classical(root, main="linear100", n=100, vel=True, answers=("linear100_from_linear100_reduced_n30.npz",)):
    for d in ("report", "probes", "answers"):
        (root/d).mkdir(parents=True, exist_ok=True)
    (root/"report"/"reader_choice.json").write_text(json.dumps(dict(version=3, n=n, main=main, clean=f"linear{n}")))
    for name in {main, f"linear{n}", f"coarse8_linear{n}", f"knn{n}"}:
        (root/"probes"/f"{name}.npz").write_bytes(b"x")
        if vel and not name.startswith("knn"):
            (root/"probes"/f"{name}_vel.npz").write_bytes(b"x")
    for a in answers:
        (root/"answers"/a).write_bytes(b"x")
    return root


def test_resolve_classical(tmp_path):
    root = _classical(tmp_path/"a")
    for extra in ("linear100_from_linear100_reduced_n30.dphys.npz", "linear100_from_linear100_reduced_n30.old.npz",
                  "knn100_from_linear100_reduced_n30.npz", "coarse8_linear100_from_linear100_reduced_n30.npz",
                  "linear100lo_from_linear100_reduced_n30.npz", "linear100_from_linear100_blue_n30.npz"):
        (root/"answers"/extra).write_bytes(b"x")
    answers, readers = exam_answer.resolve_classical(root)
    assert answers == root/"answers"/"linear100_from_linear100_reduced_n30.npz"
    assert readers == {("fine", "pos"): root/"probes"/"linear100.npz", ("fine", "vel"): root/"probes"/"linear100_vel.npz",
                       ("coarse", "pos"): root/"probes"/"coarse8_linear100.npz", ("coarse", "vel"): root/"probes"/"coarse8_linear100_vel.npz"}
    # V8 没过：主读卷器是 nz 那个，粗网格仍是 coarse8_linear<n>；一阶场景没有 _vel，量名 y；完整集答卷名没有 _reduced
    root = _classical(tmp_path/"b", main="linear200nz", n=200, vel=False, answers=("linear200nz_from_linear200nz_n50.npz", "linear200_from_linear200_n50.npz"))
    answers, readers = exam_answer.resolve_classical(root)
    assert answers.name == "linear200nz_from_linear200nz_n50.npz"
    assert readers == {("fine", "y"): root/"probes"/"linear200nz.npz", ("coarse", "y"): root/"probes"/"coarse8_linear200.npz"}
    # 留出档：答卷在这一档，读卷器在 prand=train 那一档
    held = tmp_path/"c"; (held/"answers").mkdir(parents=True)
    (held/"answers"/"linear200nz_from_linear200nz_n50.npz").write_bytes(b"y")
    answers, readers2 = exam_answer.resolve_classical(held, root)
    assert answers.parent == held/"answers" and readers2 == readers
    with pytest.raises(FileNotFoundError):
        exam_answer.resolve_classical(held)
    for names in ((), ("linear100_from_linear100_reduced_n30.npz", "linear100_from_linear100_n50.npz")):
        with pytest.raises(ValueError, match="恰好一个"):
            exam_answer.resolve_classical(_classical(tmp_path/f"d{len(names)}", answers=names))
    root = _classical(tmp_path/"e")
    (root/"probes"/"coarse8_linear100.npz").unlink()
    with pytest.raises(ValueError, match="没有读卷器"):
        exam_answer.resolve_classical(root)


# ---------- ⑥ 工具 ----------

def _job(tmp_path, dataset, condition="po_jepa_full", seed=1704, variant=None, kind=None):
    job = tmp_path/"job"/"run"/"job"; job.mkdir(parents=True, exist_ok=True)
    record = dict(seed=seed, updates=20000, dataset=dataset, condition=condition)
    if variant:
        record["variant"] = variant
    if kind:
        record["kind"] = kind
    (job/"job.json").write_text(json.dumps(record))
    (job/"preregistration.json").write_text(json.dumps(dict(delivery_manifest_sha256="d"*64, consumer_sha256={"b.py": "2", "a.py": "1"})))
    return tmp_path/"job"


def _answers_file(path, wins, spec, extra=None):
    names = tuple(variants.PRAND.get(spec.system, ())) if spec.knobs.prand else ()
    params = np.array([[variants.trajectory_params(spec.system, spec.knobs, int(t))[n] for n in names] for t, _ in wins],
                      dtype=np.float64).reshape(len(wins), len(names))
    fields = dict(wins=np.array(wins), donors=np.array([datasets.donor_id(int(t), spec) for t, _ in wins]), prand=str(spec.knobs.prand or ""),
                  win_param_names=np.array(names), win_params=params, truth=np.zeros((len(wins), 4, 2)))
    fields.update(extra or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **fields)
    return path


@pytest.fixture
def fake_load(monkeypatch):
    seen = {}

    def load(condition, training_run, device):
        seen.update(condition=condition, training_run=training_run, dataset=datasets.active().tag)
        return seen.setdefault("model", ActionToy()), e06_config(), dict(step=1200, checkpoint_sha256="c"*64), dict(fake=True, delivery_manifest_sha256="e"*64)
    monkeypatch.setattr(v7jobs, "load_for_evaluation", load)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    return seen


def _reader_args(reader_files, windows="answers"):
    return ["--windows", windows]+[x for (g, q), p in reader_files.items() for x in ("--reader", f"{g}|{q}={p}")]


def test_registered_windows_and_rows():
    wins = exam_answer.registered_windows(BASE)
    assert wins.dtype == np.int64 and wins.tolist() == [[t, s] for t in BASE.split_range("test") for s in sorted(datasets.test_start_ticks(t, BASE))]
    assert np.array_equal(exam_answer.check_windows(wins, BASE), wins)
    big = datasets.parse("double_well:2000")
    w = exam_answer.registered_windows(big)
    assert len(w) == 2*big.test and len({t for t, _ in w.tolist()}) == big.test == 200
    assert all(s in datasets.test_start_ticks(t, big) for t, s in w[::37].tolist())
    sub = wins[[7, 2, 11]]
    assert exam_answer.rows_of(sub, wins).tolist() == [7, 2, 11]
    with pytest.raises(ValueError, match="不在答卷的窗口表里"):
        exam_answer.rows_of([(TEST_IDS[0], 999)], wins)


def test_tool_default_answers_every_registered_window(caches, real, active, tmp_path, reader_files, fake_load):
    """默认 --windows all：测试段全部登记窗口都出；验卷答卷只有其中几行（顺序任意），answers_rows 指回去，那几行的数值和只出它们时逐位相同。"""
    active(BASE)
    job = _job(tmp_path, BASE.tag)
    every = exam_answer.registered_windows(BASE)
    sub = [tuple(every[i]) for i in (13, 4, 19)]
    answers = _answers_file(tmp_path/"exam"/"answers.npz", sub, BASE)
    base = ["--job", str(job), "--arm", "A1", "--features", str(caches["base"]), "--answers", str(answers), "--device", "cpu"]
    out = tmp_path/"res"/"ID"/"double_well"/"windows"/"A1_seed1704.npz"
    assert _tool().main(base+_reader_args(reader_files, "all")[2:]+["--output", str(out)]) == 0      # 不写 --windows
    d = np.load(out)
    assert np.array_equal(d["wins"], every) and d["answers_rows"].tolist() == [13, 4, 19] and d["answers_rows"].dtype == np.int64
    assert d["fine|pos.pred"].shape == (len(every), 2, 4, 2)
    meta = json.loads(str(d["meta"]))
    assert meta["windows"] == "all" and meta["counts"] == dict(windows=len(every), trajectories=len(TEST_IDS), answers_windows=3)
    small = tmp_path/"res2"/"ID"/"double_well"/"windows"/"A1_seed1704.npz"
    assert _tool().main(base+_reader_args(reader_files)+["--output", str(small)]) == 0
    e = np.load(small)
    assert e["wins"].tolist() == [list(w) for w in sub] and e["answers_rows"].tolist() == [0, 1, 2]
    for k in e.files:
        if "|" in k and not k.startswith("reader_sha256"):
            assert np.array_equal(d[k][d["answers_rows"]], e[k]), k
    assert np.array_equal(d["donors"][d["answers_rows"]], e["donors"])


def test_tool_writes_the_answer_file(caches, real, active, tmp_path, reader_files, fake_load):
    active(BASE)
    job = _job(tmp_path, BASE.tag)
    wins = [(t, s) for t in TEST_IDS[:2] for s in STARTS]
    answers = _answers_file(tmp_path/"exam"/"answers.npz", wins, BASE)
    out = tmp_path/"res"/"ID"/"double_well"/"windows"/"A1_seed1704.npz"
    args = ["--job", str(job), "--arm", "A1", "--features", str(caches["base"]), "--answers", str(answers), *_reader_args(reader_files),
            "--device", "cpu"]
    assert _tool().main(args+["--output", str(out)]) == 0
    assert fake_load["condition"] == "po_jepa_full" and fake_load["dataset"] == BASE.tag and datasets.active() == BASE
    assert fake_load["training_run"] == (job/"run"/"job").resolve()
    d = np.load(out)
    assert set(d.files) == {"evaluation_source_sha256", "tool_sha256", "train_delivery_manifest_sha256", "eval_delivery_manifest_sha256", "train_consumer_sha256",
                            "wins", "answers_rows", "times", "donors", "identical_controls", "answers_sha256", "meta",
                            "fine|pos.pred", "fine|pos.real", "fine|pos.start", "fine|vel.pred", "fine|vel.real", "fine|vel.start",
                            "coarse|pos.pred", "coarse|pos.real", "coarse|pos.start", "stepwise|pos.pred", "stepwise|vel.pred",
                            "reader_sha256|fine|pos", "reader_sha256|fine|vel", "reader_sha256|coarse|pos"}
    assert d["wins"].tolist() == [list(w) for w in wins] and d["wins"].dtype == np.int64
    assert d["times"].tolist() == [1, 2, 4, 8] and d["times"].dtype == np.int64
    assert d["fine|pos.pred"].shape == (10, 2, 4, 2) and d["fine|vel.pred"].shape == (10, 2, 4, 3) and d["stepwise|vel.pred"].shape == (10, 4, 3)
    assert d["fine|pos.pred"].dtype == np.float64
    assert str(d["answers_sha256"]) == hashlib.sha256(answers.read_bytes()).hexdigest()
    for (g, q), p in reader_files.items():
        assert str(d[f"reader_sha256|{g}|{q}"]) == hashlib.sha256(Path(p).read_bytes()).hexdigest()
    # 数组就是 answer() 的结果
    direct = exam_answer.answer(fake_load["model"], caches["base"], np.array(wins), _readers(reader_files), CPU)
    assert all(np.array_equal(d[k], v) for k, v in direct.items())
    meta = json.loads(str(d["meta"]))
    assert (meta["schema"], meta["arm"], meta["condition"], meta["seed"], meta["updates"]) == ("po_jepa.exam_answer.v1", "A1", "po_jepa_full", 1704, 20000)
    assert (meta["table"], meta["dataset"], meta["train_dataset"], meta["test_variant"]) == ("ID", BASE.tag, BASE.tag, "")
    assert meta["best"] == dict(step=1200, checkpoint_sha256="c"*64) and len(meta["registration_sha256"]) == 64
    assert meta["counts"] == dict(windows=10, trajectories=2, answers_windows=10) and d["answers_rows"].tolist() == list(range(10)) and meta["answers_binding"] == dict(donors=True, prand=True)
    assert meta["readers"]["fine|vel"]["sha256"] == str(d["reader_sha256|fine|vel"]) and meta["readers"]["fine|vel"]["outputs"] == 3
    assert set(meta["cache_identity"]) == {"encode_report_sha256"} and meta["scientific_conclusions_verified"] is False
    # 代码身份：评测侧源码逐文件的 sha256、交卷脚本自己的、训练时（任务目录的预登记）和交卷时的 manifest 摘要
    src = json.loads(str(d["evaluation_source_sha256"]))
    assert tuple(sorted(src)) == tuple(sorted(exam_answer.EVALUATION_SOURCES)) and "tools/exam_answer.py" in src
    assert all(v == hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k, v in src.items())
    assert str(d["tool_sha256"]) == src["tools/exam_answer.py"]
    assert str(d["train_delivery_manifest_sha256"]) == "d"*64 and str(d["eval_delivery_manifest_sha256"]) == "e"*64
    assert json.loads(str(d["train_consumer_sha256"])) == {"a.py": "1", "b.py": "2"}
    assert not list(out.parent.glob("*.partial*"))
    with pytest.raises(SystemExit, match="已存在"):
        _tool().main(args+["--output", str(out)])
    # 路径：表、windows 目录、臂、种子都要对
    for bad in ("res/combo/double_well/windows/A1_seed1704.npz", "res/ID/double_well/A1_seed1704.npz", "res/ID/double_well/windows/A2_seed1704.npz",
                "res/ID/double_well/windows/A1_seed1703.npz", "res/ID/windows/A1_seed1704.npz", "res/ID/double_well/windows/A1_seed1704.json"):
        with pytest.raises(SystemExit, match="--output 必须是"):
            _tool().main(args+["--output", str(tmp_path/"x"/bad)])
    assert not (tmp_path/"x").exists()


def test_tool_refusals(caches, real, active, tmp_path, reader_files, fake_load):
    active(BASE)
    wins = [(36, 0), (36, 5)]
    answers = _answers_file(tmp_path/"exam"/"answers.npz", wins, BASE)
    out = lambda arm="A1", seed=1704, table="ID": str(tmp_path/"r"/table/"dw"/"windows"/f"{arm}_seed{seed}.npz")   # noqa: E731

    def run(job, *extra, arm="A1", output=None, readers=True, answers_path=answers):
        return _tool().main(["--job", str(job), "--arm", arm, "--features", str(caches["base"]), "--device", "cpu",
                             *(("--answers", str(answers_path)) if answers_path else ()), *(_reader_args(reader_files) if readers else ()),
                             "--output", output or out(arm), *extra])
    job = _job(tmp_path, BASE.tag)
    # 臂和条件、结果根对不上
    for arm in ("A2", "A3", "A7", "A5", "A9"):
        with pytest.raises(SystemExit, match="A"):
            run(job, arm=arm)
    with pytest.raises(SystemExit, match="matched_transformer"):
        run(_job(tmp_path/"tf", BASE.tag, condition="matched_transformer"), arm="A1")
    with pytest.raises(SystemExit, match="A1"):
        run(_job(tmp_path/"id", BASE.tag, condition="identity"), arm="A1")
    with pytest.raises(SystemExit, match="transfer 任务"):
        run(_job(tmp_path/"k", BASE.tag, kind="transfer"))
    with pytest.raises(SystemExit, match="horizon"):
        run(_job(tmp_path/"h", "double_well~horizon=128-40"))
    # 测试调节项只能是 prand=combo / extrap，而且训练数据集要是 prand=train
    for bad in ("gain=2", "prand=train", "prand=combo,gain=2", "resolution=192"):
        with pytest.raises(SystemExit, match="--test-variant"):
            run(job, "--test-variant", bad)
    with pytest.raises(SystemExit, match="留出参数表"):
        run(job, "--test-variant", "prand=combo", output=out(table="combo"))
    # 考卷输入
    with pytest.raises(SystemExit, match="考卷一侧"):
        run(job, readers=False)
    with pytest.raises(SystemExit, match="考卷一侧"):
        run(job, answers_path=None)
    with pytest.raises(SystemExit, match="--exam-readers"):
        run(job, "--exam-readers", str(tmp_path))
    for bad in ("fine=x.npz", "native12|y=x.npz", "fine|=x.npz", "fine|y", "fine|y="):
        with pytest.raises(SystemExit, match="--reader"):
            run(job, "--reader", bad)
    fake_load["model"] = ActionToy()
    with pytest.raises(SystemExit, match="个 token"):                       # 细网格的权重当粗网格读卷器：第一次前向之前拒绝
        run(job, "--reader", f"coarse|y={reader_files['fine', 'pos']}")
    assert not fake_load["model"].calls
    with pytest.raises(SystemExit, match="读卷器读不进来"):
        run(job, "--reader", f"fine|y={tmp_path/'missing.npz'}")
    for name, extra, match in (("nowins", None, "wins"), ("badwin", dict(wins=np.array([(35, 0)])), "登记"),
                               ("donor", dict(donors=np.array([39, 39])), "donors"), ("prand", dict(prand="train"), "prand")):
        f = _answers_file(tmp_path/"exam"/f"{name}.npz", wins, BASE, extra)
        if extra is None:
            np.savez(f, truth=np.zeros(3))
        with pytest.raises(SystemExit, match=match):
            run(job, answers_path=f)
    # 发散的运行：不写文件
    fake_load["model"] = Diverged()
    with pytest.raises(SystemExit, match="发散"):
        run(job)
    assert not (tmp_path/"r").exists() and datasets.active() == BASE


def test_tool_held_out_table(caches, real, active, tmp_path, reader_files, fake_load):
    active(TRAIN)                                # 进程里的当前数据集 = 任务目录的训练数据集（真实运行时由 _job_env 在导入前设好）
    job = _job(tmp_path, TRAIN.tag, condition="matched_transformer", seed=1706)
    wins = [(38, 10), (37, 0)]
    exam = dict(ID=_answers_file(tmp_path/"exam"/"id.npz", wins, TRAIN), combo=_answers_file(tmp_path/"exam"/"combo.npz", wins, COMBO))
    readers = ["--reader", f"fine|y={reader_files['fine', 'pos']}", "--reader", f"coarse|y={reader_files['coarse', 'pos']}"]
    common = ["--job", str(job), "--arm", "A3", "--device", "cpu", "--windows", "answers", *readers]
    out = {t: tmp_path/"res"/t/"double_well~prand=train"/"windows"/"A3_seed1706.npz" for t in ("ID", "combo")}
    assert _tool().main(common+["--features", str(caches["train"]), "--answers", str(exam["ID"]), "--output", str(out["ID"])]) == 0
    assert fake_load["dataset"] == TRAIN.tag
    combo = common+["--test-variant", "prand=combo", "--features", str(caches["combo"])]
    assert _tool().main(combo+["--answers", str(exam["combo"]), "--output", str(out["combo"])]) == 0
    assert fake_load["dataset"] == TRAIN.tag and datasets.active() == TRAIN      # 模型按训练数据集建；之后数据集恢复
    a, b = np.load(out["ID"]), np.load(out["combo"])
    ma, mb = json.loads(str(a["meta"])), json.loads(str(b["meta"]))
    assert (ma["table"], ma["dataset"], ma["train_dataset"]) == ("ID", TRAIN.tag, TRAIN.tag)
    assert (mb["table"], mb["dataset"], mb["train_dataset"], mb["test_variant"]) == ("combo", COMBO.tag, TRAIN.tag, "prand=combo")
    assert mb["answers_binding"] == dict(donors=True, prand=True, win_params=list(variants.PRAND["double_well"]))
    assert ma["cache_identity"] != mb["cache_identity"] and ma["arm"] == "A3" and ma["seed"] == 1706
    # 留出档的窗口读的是留出档自己的特征
    raw = _raw(caches["combo"], 38)
    assert np.allclose(b["fine|y.real"][0, 2], _numpy_reader(reader_files["fine", "pos"], raw[14:15])[0], rtol=0, atol=2e-5)
    assert not np.allclose(a["fine|y.real"], b["fine|y.real"], rtol=0, atol=1e-6)
    # 拿错档的验卷答卷、特征或表名都拒绝
    with pytest.raises(SystemExit, match="prand"):
        _tool().main(combo+["--answers", str(exam["ID"]), "--output", str(tmp_path/"r2"/"combo"/"s"/"windows"/"A3_seed1706.npz")])
    with pytest.raises(SystemExit, match="--output 必须是"):
        _tool().main(combo+["--answers", str(exam["combo"]), "--output", str(tmp_path/"r2"/"ID"/"s"/"windows"/"A3_seed1706.npz")])
    with pytest.raises(SystemExit, match="not a complete encode"):                                      # 特征是 prand=train 的，测试数据集是 combo
        _tool().main(common+["--test-variant", "prand=combo", "--features", str(caches["train"]), "--answers", str(exam["combo"]),
                             "--output", str(tmp_path/"r2"/"combo"/"s"/"windows"/"A3_seed1706.npz")])
    assert not (tmp_path/"r2").exists() and datasets.active() == TRAIN


def test_tool_reads_the_classical_exam_folder(caches, real, active, tmp_path, reader_files, fake_load):
    active(BASE)
    job = _job(tmp_path, BASE.tag)
    work = tmp_path/"work"/"pendulum"/"vjepa21"
    for d in ("report", "probes"):
        (work/d).mkdir(parents=True)
    (work/"report"/"reader_choice.json").write_text(json.dumps(dict(version=3, n=100, main="linear100nz")))
    for name, key in (("linear100nz", ("fine", "pos")), ("linear100nz_vel", ("fine", "vel")), ("coarse8_linear100", ("coarse", "pos"))):
        (work/"probes"/f"{name}.npz").write_bytes(Path(reader_files[key]).read_bytes())
    answers = _answers_file(work/"answers"/"linear100nz_from_linear100nz_reduced_n30.npz", [(36, 0)], BASE)
    out = tmp_path/"res"/"ID"/"s"/"windows"/"A1_seed1704.npz"
    assert _tool().main(["--job", str(job), "--arm", "A1", "--features", str(caches["base"]), "--exam-dir", str(work), "--device", "cpu", "--windows", "answers",
                         "--output", str(out)]) == 0
    d = np.load(out)
    assert {k for k in d.files if k.startswith("reader_sha256")} == {"reader_sha256|fine|pos", "reader_sha256|fine|vel", "reader_sha256|coarse|y"}
    assert str(d["answers_sha256"]) == hashlib.sha256(answers.read_bytes()).hexdigest()
    assert str(d["reader_sha256|fine|vel"]) == hashlib.sha256(Path(reader_files["fine", "vel"]).read_bytes()).hexdigest()
    assert d["coarse|y.pred"].shape == (1, 2, 4, 2) and "stepwise|vel.pred" in d.files and "stepwise|y.pred" not in d.files


@pytest.mark.parametrize("arm,condition", [("A1", "po_jepa_full"), ("A2", "po_jepa_no_consistency"), ("A3", "matched_transformer"),
                                          ("A4", "transformer_consistency"), ("A6", "jepa_wm_small")])
def test_stage1_structures_answer(caches, real, tc_file, monkeypatch, reader_files, arm, condition):
    """Stage 1 正式根（整体流 + inv-nyq，1m 档）里各臂的真实结构（未训练）：16×16、8×8、分步都能出预测，读数有限、形状对，
    两段动作的读数不同（模型读动作），参数不被改。只核接口，不看数值。"""
    formal(monkeypatch, "1m")
    tc_file()
    exam_answer.check_arm(arm, condition, checks.v7_variant())
    torch.manual_seed(0)
    model, _ = comparison.build_condition(condition, CPU)
    with torch.no_grad():                                                  # baselines.py 的输出层初始为零，未训练时预测与动作无关；加小扰动代替训练
        for p in model.parameters():
            p.add_(0.02*torch.randn_like(p))
    old = datasets._set_for_tests(BASE)
    try:
        wins = np.array([(37, 10)])
        readers = _readers(reader_files)
        out = exam_answer.answer(model, caches["base"], wins, readers, CPU)
    finally:
        datasets._set_for_tests(old)
    assert out["fine|pos.pred"].shape == (1, 2, 4, 2) and out["coarse|pos.pred"].shape == (1, 2, 4, 2)
    assert all(np.isfinite(v).all() for k, v in out.items() if "|" in k)
    assert np.abs(out["fine|pos.pred"][:, 1]-out["fine|pos.pred"][:, 0]).max() > 0
    assert np.array_equal(out["stepwise|pos.pred"][:, 0], out["fine|pos.pred"][:, 0, 0])


def test_dg_structure_takes_block_moments_on_the_coarse_grid(caches, real, lf_cal, monkeypatch, reader_files):  # noqa: F811
    """A7（空间结构带 dg）：8×8 的起点另带块内一阶矩（evaluation.coarse_kwargs），16×16 和分步不带。"""
    formal(monkeypatch, "1m", "inv-nyq-dg")
    from po_jepa.runtime import workflow
    checks.v7_calibration_path().unlink()
    workflow.write_v7_calibration(dict(sigma_z=1.0, time_weight=0., space_weight=4.0, rho=1.0), "test")
    exam_answer.check_arm("A7", "po_jepa_full", checks.v7_variant())
    model, _ = comparison.build_condition("po_jepa_full", CPU)
    assert model.moment_gain is not None
    seen = []
    original = type(model).forward

    def spy(self, raw, controls, duration, grid, **extra):
        seen.append((grid.height, float(duration[0]), sorted(extra)))
        return original(self, raw, controls, duration, grid, **extra)
    monkeypatch.setattr(type(model), "forward", spy)
    old = datasets._set_for_tests(BASE)
    try:
        w, donor = _pair(caches["base"], 37, 10, 2)
        p = exam_answer.predictions(model, w, donor)
    finally:
        datasets._set_for_tests(old)
    assert seen == [(16, 2., []), (16, 2., []), (8, 2., ["moments"]), (8, 2., ["moments"]), (16, 1., []), (16, 1., [])]
    assert p["coarse"].shape == (2, 64, E) and torch.isfinite(p["coarse"]).all()

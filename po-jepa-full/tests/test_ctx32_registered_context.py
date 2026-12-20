"""CTX32：登记上下文数据集（规律审计系统 horizon=64）的读取链和 32 tick 场景上下文（docs/segments/CTX32.md）。

验收项：登记上下文只认规律审计系统的 horizon=64；起点区间、每条轨迹的两个登记起点、验证条数；别的数据集的起点、验证窗口、
训练抽样序列逐项不变；65 步缓存的窗口读取对照缓存原数组（起点帧、目标帧、动作、越界拒绝）；32 tick 上下文的帧、动作、有效位
对照缓存；评测索引不出轨迹；--scene-context 32 只收登记上下文数据集；K = 32 的模型初值中性、分段 = 直接、TF 读同一段上下文；
编码三段放行只给登记上下文数据集。假特征用 tools/encode_v7.py --fake-encoder（子进程），读取时把 synthetic 标记换成 real。
"""
import copy
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from po_jepa import datasets, scene_context as sc
from po_jepa.actions import concatenate_action_segments
from po_jepa.model import carried_operator
from po_jepa.runtime import ac_training, cache, checks, context_cache, data, evaluation, learning, long_cache, scene_data

from test_ctx_scene_context import make_ctx, observed, paint_scene
from test_inv_readout_inverse import ENVS, GRID, make_controls
from test_inv_readout_inverse import durations as times
from test_lf_lifted_flow import relative, split_pair
from test_cnorm_switches import tree  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"src"
M1 = datasets.parse("oscillator_net~horizon=64,prand=train,spec=1,tubelet=pair:2000")
M1_SHORT = datasets.parse("oscillator_net~prand=train,spec=1,tubelet=pair:2000")
ENCODED = tuple(range(0, 2000, 200))          # --shard 0/200：训练 0…1400，验证 1600，测试 1800
T = (1., 2., 4., 8.)


def _clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env.update(PYTHONPATH=str(SRC), OMP_NUM_THREADS="2")
    return env


def _encode(out, system, variant, count, *extra):
    return subprocess.run([sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), "encode", "--system", system, "--variant", variant,
                           "--trajectories", str(count), "--output", str(out), "--fake-encoder", "--device", "cpu", *extra],
                          env=_clean_env(), capture_output=True, text=True)


@pytest.fixture(scope="module")
def features(tmp_path_factory):
    root = tmp_path_factory.mktemp("ctx32")/"m1"
    r = _encode(root, "oscillator_net", "horizon=64,prand=train,spec=1,tubelet=pair", 2000, "--shard", "0/200")
    assert r.returncode == 0, r.stderr
    return root


@pytest.fixture
def real(monkeypatch):
    """读取时当作真实编码器的缓存（只改内存里的 manifest），并清掉进程内的核验缓存（同 test_s25c_long_horizon）。"""
    original = long_cache.check_manifest

    def as_real(path, m, sha, spec):
        m = copy.deepcopy(m); g = m["generation"]
        g.update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=cache.CHECKPOINT_SHA,
                 encoder_load_report=dict(sha256=cache.CHECKPOINT_SHA, encoder_key="target_encoder", strict=True,
                                          missing_keys=[], unexpected_keys=[]))
        return original(path, m, sha, spec)
    monkeypatch.setattr(long_cache, "check_manifest", as_real)
    monkeypatch.setattr(long_cache, "_VERIFIED", {})


@pytest.fixture
def active():
    old = datasets.active()
    yield lambda spec: datasets._set_for_tests(spec)
    datasets._set_for_tests(old)


def _raw(features, tid):
    return np.load(features/f"{tid:04d}"/"raw_z.npy", mmap_mode="r")


# ---------- 1. 数据集性质 ----------

@pytest.mark.parametrize("system", datasets.LAW_SYSTEMS)
def test_registered_context_is_the_law_systems_at_horizon_64(system):
    from po_jepa.physlaw import core as _law
    # M3 重瞄后是 spec=2（DSET2-fix1）；P2：v1.4 才有的场景只有 spec=4
    version = 2 if system == "unequal_collisions" else min(_law.spec_versions(system))
    long = datasets.parse(f"{system}~horizon=64,prand=train,spec={version},tubelet=pair:2000")
    assert datasets.registered_context(long)
    assert datasets.start_tick_bounds(long) == (32, 56)
    assert datasets.start_ticks(long) == (32, 38, 44, 50, 56) == datasets.REGISTERED_START_TICKS
    assert len(datasets.validation_ids(long)) == 50
    if version != 4:      # spec=4（v1.4）只有 horizon=64 的写法
        short = datasets.parse(f"{system}~prand=train,spec={version},tubelet=pair:2000")
        assert not datasets.registered_context(short)
        # 只认 horizon = 64：128 tick 的长测试集照旧是只测试的长窗口数据集（起点 0…20），不是登记上下文
        assert not datasets.registered_context(datasets.parse(f"{system}~horizon=128,prand=train,spec={version},tubelet=pair:2000"))
        assert datasets.start_tick_bounds(short) == (0, 20) and len(datasets.validation_ids(short)) == 20
    assert set(datasets.validation_ids(long)) <= set(long.split_range("validation"))
    s = datasets.REGISTERED_START_TICKS
    for tid in long.split_range("test"):
        # 第二阶段（预登记 v2.0 §12.2）：测试用全部合法起点（M3 去掉早于最早可用起点的）；验证仍是两个登记起点的轮换
        ticks = datasets.test_start_ticks(tid, long)
        assert ticks == tuple(t for t in s if t >= datasets.earliest_start(tid, long))
        assert set(datasets.registered_start_ticks(tid, long)) <= set(ticks)
        assert datasets.registered_start_ticks(tid, long) == tuple(sorted((s[tid % 5], s[(tid+2) % 5])))
    if system != "unequal_collisions":
        assert all(datasets.test_start_ticks(tid, long) == s for tid in long.split_range("test"))
    # 轮换对所有编号都一样（训练、验证编号也按它），donor 仍能配上
    assert datasets.registered_start_ticks(7, long) == datasets.registered_start_ticks(1802, long)
    assert datasets.test_start_ticks(datasets.donor_id(1803, long), long) == datasets.test_start_ticks(1803, long)
    if version == 4:
        return
    with pytest.raises(ValueError, match="not a registered-context"):
        datasets.registered_start_ticks(0, short)
    # 8 tick 上下文的旧登记起点（DSET1）不变
    if system != "unequal_collisions":   # M3（DSET2-fix1）只有 64 tick 的口径（time_index.PROTOCOLS：K = 32），32 tick 的串没有登记窗口
        assert all(t in (8, 12, 16, 20, 24) for tid in (1800, 1801, 1999) for t in datasets.test_start_ticks(tid, short))


# ---------- 1b. 第二阶段：v1.3 的双井、单摆登记上下文；T = 16、32 的合法起点；考题清单 ----------

class _ScheduleKnobs:
    """variants 还没有 schedule 调节项时（数据集线程 DSET3 加），测试里给一个 horizon=64 主场景挂上 schedule=v13。"""
    def __init__(self, knobs):
        self._knobs = knobs
    schedule = "v13"

    def __getattr__(self, name):
        return getattr(self._knobs, name)


@pytest.fixture
def v13(monkeypatch):
    """v1.3 主场景的 DatasetSpec。variants 认 schedule 时用真串；不认时（DSET3 合入前）把一个 horizon=64 的串标成 v13。"""
    marked = []
    original = datasets.DatasetSpec.knobs

    def make(system, extra=""):
        knobs = ",".join(k for k in ("horizon=64", "prand=train", extra) if k)
        try:
            return datasets.parse(f"{system}~{knobs.replace('prand=train', 'prand=train,schedule=v13')}:2000")
        except ValueError:
            spec = datasets.parse(f"{system}~{knobs}:2000")
            marked.append(spec)
            return spec
    monkeypatch.setattr(datasets.DatasetSpec, "knobs", property(
        lambda self: _ScheduleKnobs(original.fget(self)) if any(self is m for m in marked) else original.fget(self)))
    return make


@pytest.mark.parametrize("system,extra", [("double_well", ""), ("pendulum", "tubelet=pair")])
def test_v13_main_scenes_are_registered_context_datasets(v13, system, extra):
    spec = v13(system, extra)
    assert datasets.registered_context(spec)
    assert datasets.start_tick_bounds(spec) == (32, 56) and datasets.usable_start_bounds(1801, spec) == (32, 56)
    assert len(datasets.validation_ids(spec)) == 50
    assert all(datasets.test_start_ticks(tid, spec) == (32, 38, 44, 50, 56) for tid in spec.split_range("test"))
    # 旧日程的 horizon=64 主场景（长时程测试集）、32 tick 的 v1.3 串、别的主场景都不是
    assert not datasets.registered_context(datasets.parse(f"{system}~horizon=64,prand=train:2000"))
    assert not datasets.registered_context(datasets.parse(f"{system}~prand=train:2000"))
    assert not datasets.registered_context(datasets.parse("bouncing_balls~horizon=64:2000"))


def test_legal_starts_per_duration(v13):
    spec = v13("double_well")
    assert {t: datasets.legal_starts(t, spec) for t in (1, 2, 4, 8, 16, 32)} == {
        1: (32, 38, 44, 50, 56), 2: (32, 38, 44, 50, 56), 4: (32, 38, 44, 50, 56), 8: (32, 38, 44, 50, 56),
        16: (32, 38, 44), 32: (32,)}
    assert datasets.legal_starts(16., spec) == (32, 38, 44) and datasets.legal_starts(16, M1) == (32, 38, 44)
    for bad in (3, 12, 64, "8", True):
        with pytest.raises(ValueError, match="duration"):
            datasets.legal_starts(bad, spec)
    with pytest.raises(ValueError, match="not a registered-context"):
        datasets.legal_starts(8, datasets.parse("double_well:2000"))


def test_registry_matches_the_dataset_schedule():
    """读取链的起点表和数据集线程的 physlaw.schedule 是同一张（v1.3 §3.3）；schedule 模块还没合入时跳过。"""
    schedule = pytest.importorskip("po_jepa.physlaw.schedule")
    assert schedule.STARTS == datasets.REGISTERED_START_TICKS and schedule.CONTEXT == datasets.REGISTERED_CONTEXT_TICKS
    assert schedule.HORIZON == datasets.REGISTERED_CONTEXT_HORIZON
    assert {t: tuple(v) for t, v in schedule.LEGAL_STARTS.items()} == datasets.REGISTERED_LEGAL_STARTS


def test_exam_windows_cover_every_legal_start(v13):
    spec = v13("pendulum", "tubelet=pair")
    rows = datasets.exam_windows(spec)
    per = 4*5+3+1                                                       # T ≤ 8 五个起点，T = 16 三个，T = 32 一个
    assert len(rows) == 200*per == len(set(rows))
    assert rows[:per] == [(1800, s, t) for t in (1, 2, 4, 8) for s in (32, 38, 44, 50, 56)] + \
        [(1800, s, 16) for s in (32, 38, 44)] + [(1800, 32, 32)]
    assert all(s+t <= 64 and s >= 32 for _, s, t in rows)
    assert datasets.exam_windows(spec, durations=(8, 16)) == [r for r in rows if r[2] in (8, 16)]
    # M3：早于最早可用起点的不出题，其余照样全部
    m3 = datasets.exam_windows(M3, durations=(8,))
    assert all(s >= datasets.earliest_start(tid, M3) for tid, s, _ in m3)
    assert len(m3) == sum(len(datasets.test_start_ticks(tid, M3)) for tid in M3.split_range("test")) < 200*5
    with pytest.raises(ValueError, match="not a registered-context"):
        datasets.exam_windows(datasets.parse("double_well:2000"))


def test_other_datasets_keep_their_starts_and_validation_set():
    for text in ("double_well:2000", "double_well~horizon=64:40", "pendulum~tubelet=pair:500"):
        spec = datasets.parse(text)
        assert not datasets.registered_context(spec) and datasets.start_tick_bounds(spec) == (0, 20)
        assert datasets.start_ticks(spec) == datasets.START_TICKS == (0, 5, 10, 15, 20)
    spec = datasets.parse("double_well:2000")
    assert len(datasets.validation_ids(spec)) == 20
    assert datasets.test_start_ticks(1801, spec) == (5, 15)


def test_training_sequence_offsets_the_same_draws(tree, monkeypatch, active):   # noqa: F811
    """登记上下文数据集的训练起点 = 32 + 同一个 randint(25)；普通数据集仍是 randint(21)（随机数的消耗次数相同、取值按区间）。"""
    monkeypatch.setenv(checks.UPDATES_ENV, "2000")
    config = checks.load_protocol()
    base, _ = learning.make_query_sequence(config)
    starts = [q.start_tick for rows in base[:50] for q in rows]
    assert min(starts) >= 0 and max(starts) <= 20 and {0, 20} <= set(q.start_tick for rows in base for q in rows)
    generator = torch.Generator(device="cpu").manual_seed(config["randomness"]["window_seed"])
    durations = config["queries"]["jepa_duration_cycles"]
    for row in base[0][:8]:                                              # 独立写法：三次 randint 的顺序和取值范围
        tid = int(torch.randint(datasets.active().train, (), generator=generator))
        start = int(torch.randint(21, (), generator=generator))
        duration = durations[int(torch.randint(len(durations), (), generator=generator))]
        assert (row.trajectory_id, row.start_tick, row.duration_cycles) == (tid, start, duration)
    active(M1)
    monkeypatch.setattr(checks, "load_protocol", lambda: config)
    long, _ = learning.make_query_sequence(config)
    generator = torch.Generator(device="cpu").manual_seed(config["randomness"]["window_seed"])
    for row in long[0][:8]:
        tid = int(torch.randint(M1.train, (), generator=generator))
        start = 32+int(torch.randint(25, (), generator=generator))
        duration = durations[int(torch.randint(len(durations), (), generator=generator))]
        assert (row.trajectory_id, row.start_tick, row.duration_cycles) == (tid, start, duration)
    starts = {q.start_tick for rows in long for q in rows}
    assert min(starts) == 32 and max(starts) == 56 and len(starts) == 25
    assert all(q.start_tick+q.duration_cycles <= 64 for rows in long for q in rows)


M3 = datasets.parse("unequal_collisions~horizon=64,prand=train,spec=2,tubelet=pair:2000")


def test_m3_drops_windows_before_the_earliest_usable_start(tree, monkeypatch, active):   # noqa: F811
    """规格书 v1.2 §3.8 / I6e：M3 上预测起点早于这条轨迹最早可用起点（physlaw 的 earliest_usable_start）的窗口所有臂都不用；
    M1、M2 不筛。训练抽样在 [最早可用起点, 56] 上均匀（同样三次 randint），登记起点都在它之后，早于它的查询直接报错。"""
    from po_jepa.physlaw import core, time_index
    model = core.model("unequal_collisions")
    assert time_index.scan_starts("unequal_collisions") == datasets.REGISTERED_START_TICKS     # 一张起点表
    for tid in (0, 1, 2, 7, 1800, 1803):
        assert datasets.registered_start_ticks(tid, M3) == time_index.registered_starts(tid, "unequal_collisions")
    earliest = {tid: datasets.earliest_start(tid, M3) for tid in range(0, 2000, 7)}
    assert all(e == max(32, model.earliest_usable_start(tid, None)) for tid, e in earliest.items())
    assert max(earliest.values()) > 32                                   # 真的有被筛的编号
    assert all(datasets.registered_start_ticks(tid, M3)[0] >= e for tid, e in earliest.items())
    assert all(datasets.earliest_start(tid, M1) == 32 for tid in (0, 2, 1801))
    assert datasets.usable_start_bounds(5, M1) == (32, 56) and datasets.usable_start_bounds(5, datasets.parse("double_well:2000")) == (0, 20)
    with pytest.raises(ValueError, match="not a registered-context"):
        datasets.earliest_start(0, datasets.parse("unequal_collisions~prand=train,spec=2,tubelet=pair:2000"))
    monkeypatch.setenv(checks.UPDATES_ENV, "2000")
    config = checks.load_protocol()
    monkeypatch.setattr(checks, "load_protocol", lambda: config)
    active(M3)
    sequence, _ = learning.make_query_sequence(config)
    generator = torch.Generator(device="cpu").manual_seed(config["randomness"]["window_seed"])
    durations = config["queries"]["jepa_duration_cycles"]
    for row in sequence[0][:4]+sequence[1][:4]:
        tid = int(torch.randint(M3.train, (), generator=generator))
        lo = datasets.earliest_start(tid, M3)
        start = lo+int(torch.randint(56-lo+1, (), generator=generator))
        duration = durations[int(torch.randint(len(durations), (), generator=generator))]
        assert (row.trajectory_id, row.start_tick, row.duration_cycles) == (tid, start, duration)
    rows = [q for r in sequence[:300] for q in r]
    assert all(q.start_tick >= datasets.earliest_start(q.trajectory_id, M3) for q in rows)
    late = next(tid for tid in range(M3.train) if datasets.earliest_start(tid, M3) > 32)
    with pytest.raises(ValueError, match="earliest usable start"):
        data.WindowQuery(late, 32, 1.)
    data.WindowQuery(late, datasets.earliest_start(late, M3), 1.)
    assert all(q.start_tick >= datasets.earliest_start(q.trajectory_id, M3) for q in data.validation_queries())
    # 100 步检查的抽样同一规则（checks.make_query_sequence）
    check_rows = [q for r in checks.make_query_sequence() for q in r]
    assert all(datasets.earliest_start(q.trajectory_id, M3) <= q.start_tick <= 56 for q in check_rows)
    assert any(q.start_tick > 32 and datasets.earliest_start(q.trajectory_id, M3) > 32 for q in check_rows)
    # M1 不筛：32 照收
    active(M1)
    data.WindowQuery(late, 32, 1.)


def test_validation_queries(active):
    active(datasets.parse("double_well:2000"))
    old = data.validation_queries()
    assert len(old) == 400 and {q.start_tick for q in old} == {0, 5, 10, 15, 20}
    active(M1)
    rows = data.validation_queries()
    assert len(rows) == 400 and len({q.trajectory_id for q in rows}) == 50
    for q in rows:
        assert q.start_tick in datasets.registered_start_ticks(q.trajectory_id) and q.duration_cycles in T
        assert M1.split_for(q.trajectory_id) == "validation"
    with pytest.raises(ValueError):
        data.WindowQuery(0, 20, 1.)
    with pytest.raises(ValueError):
        data.WindowQuery(0, 57, 1.)
    data.WindowQuery(0, 32, 8.), data.WindowQuery(0, 56, 8.)
    active(datasets.parse("double_well:2000"))
    with pytest.raises(ValueError):
        data.WindowQuery(0, 32, 1.)


# ---------- 2. 65 步缓存的窗口读取 ----------

def test_read_window_matches_the_cache(features, real, active):
    active(M1)
    for tid, split in ((0, "train"), (1600, "validation"), (1800, "test")):
        raw = _raw(features, tid)
        assert raw.shape == (65, 256, 1408)
        _, manifest, _ = context_cache.complete(features/f"{tid:04d}")
        actions = scene_data.tick_actions(manifest)
        assert actions.shape == (64, 2)
        for start, duration in ((32, 1.), (41, 4.), (56, 8.), (50, 12.), (44, 16.), (32, 32.), (40, 16.)):   # 16、32：考试时长
            w = context_cache.window(features/f"{tid:04d}", start_tick=start, duration_cycles=duration, expected_split=split, device="cpu")
            end = int(start+duration)
            assert torch.equal(w.inputs.raw_z[0], torch.from_numpy(np.array(raw[start], dtype=np.float32)))
            assert torch.equal(w.target.raw_z[0], torch.from_numpy(np.array(raw[end], dtype=np.float32)))
            assert float(w.inputs.observed_time_seconds[0]) == start*.25 and float(w.target.target_time_seconds[0]) == end*.25
            assert float(w.inputs.duration[0]) == duration and w.inputs.split == split and w.inputs.trajectory_id == tid
            assert w.inputs.image_sha256 == manifest["frames"][start]["image_sha256"]
            assert w.target.image_sha256 == manifest["frames"][end]["image_sha256"]
            # 动作：裁到 [t0, t0+T) 的分段常值，逐 tick 对照登记的下达动作
            c = w.inputs.controls
            n = int(c.n_segments[0])
            starts, ends = c.starts[0, :n].double(), c.ends[0, :n].double()
            assert float(starts[0]) == 0. and float(ends[-1]) == duration
            for k in range(int(duration)):
                segment = int(((starts <= k) & (k < ends)).nonzero()[0])
                assert np.allclose(c.u_values[0, segment].numpy(), actions[start+k], atol=1e-7)
    with pytest.raises(ValueError, match="cross-split"):
        context_cache.window(features/"0000", start_tick=32, duration_cycles=1., expected_split="test", device="cpu")


@pytest.mark.parametrize("start,duration", [(31, 1.), (57, 1.), (0, 8.), (56, 12.), (53, 12.), (32, 5.), (32.0, 1.), (49, 16.), (33, 32.), (32, 64.), (32, 24.)])   # 53 + 12 = 65、49 + 16、33 + 32：终点刚好出界
def test_read_window_refuses_windows_outside_the_registered_range(features, real, active, start, duration):
    active(M1)
    with pytest.raises(ValueError):
        context_cache.read_window(features/"0000", start_tick=start, duration_cycles=duration, expected_split="train", device="cpu")
    if start+duration > 64 and start in range(32, 57) and duration in context_cache.DURATIONS:    # 终点出界由窗口检查本身拒绝（不靠后面读帧时碰巧出错）
        with pytest.raises(ValueError, match="runs past the horizon"):
            context_cache.check_window(start, duration)


def test_dispatch_keeps_other_datasets_on_cache_read_window(monkeypatch, active):
    active(datasets.parse("double_well:2000"))
    seen = []
    monkeypatch.setattr(cache, "read_window", lambda path, **kw: seen.append((path, kw)) or "window")
    monkeypatch.setattr(cache, "_read_complete_cache", lambda path: seen.append(path) or "complete")
    assert context_cache.window(Path("x"), start_tick=3, duration_cycles=2., expected_split="train", device="cpu") == "window"
    assert seen == [(Path("x"), dict(start_tick=3, duration_cycles=2., expected_split="train", device="cpu"))]
    assert context_cache.complete(Path("y")) == "complete" and seen[-1] == Path("y")
    with pytest.raises(ValueError, match="not a registered-context"):
        context_cache.read_window(Path("x"), start_tick=32, duration_cycles=1., expected_split="train", device="cpu")
    active(M1_SHORT)                                                    # 32 tick 的规律审计数据集也不是登记上下文
    with pytest.raises(ValueError, match="not a registered-context"):
        context_cache.read_window(Path("x"), start_tick=32, duration_cycles=1., expected_split="train", device="cpu")


def test_long_horizon_test_sets_still_refuse_training_windows(active):
    """别的 horizon=64 数据集（长时程测试集）不变：窗口照旧走 cache.read_window，它不收 65 帧。"""
    active(datasets.parse("double_well~horizon=64:40"))
    assert not datasets.registered_context() and context_cache.window.__name__ == "window"
    with pytest.raises(ValueError):
        data.WindowQuery(0, 32, 1.)


# ---------- 3. 32 tick 上下文的读入 ----------

@pytest.fixture
def ctx32(tree, monkeypatch, active):   # noqa: F811
    """变体：主结构 + lf + 场景上下文 32，数据集 M1 horizon=64。"""
    active(M1)
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf")
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "32")
    return tree


def test_action_check_validation_reads_the_registered_windows(features, real, ctx32, monkeypatch):
    """action_check（ACT）的验证窗口：登记上下文数据集按每条的两个登记起点（和 data.validation_queries 同一批），经 context_cache
    读 65 步缓存，开关开着时挂同一段上下文；普通数据集仍是 START_TICKS。"""
    from po_jepa.runtime import action_check
    keys = action_check.window_keys("validation", M1)
    assert keys == [(q.trajectory_id, q.start_tick, q.duration_cycles) for q in data.validation_queries()]
    assert len(keys) == 400 and all(s in datasets.registered_start_ticks(tid, M1) for tid, s, _ in keys)
    assert {s for _, s, _ in action_check.window_keys("validation", datasets.parse("double_well:2000"))} == set(datasets.START_TICKS)
    assert all(s in datasets.test_start_ticks(tid, M1) for tid, s, _ in action_check.window_keys("test", M1))
    tid = 1600
    start = datasets.registered_start_ticks(tid)[1]
    sha = context_cache.complete(features/f"{tid:04d}")[2]       # 分片编码没有整份报告：登记的 manifest SHA 直接取这一条的
    monkeypatch.setattr(data, "approved_cache_metadata", lambda root, splits: dict(manifest_sha256_by_id={tid: sha}))
    original = context_cache.read_window

    def as_real(*args, **kwargs):                                # 假编码器缓存当真实编码器（同 real 夹具）
        w = original(*args, **kwargs)
        w.provenance["generation"] = dict(w.provenance["generation"], evidence_role="real_frozen_encoder")
        return w
    monkeypatch.setattr(context_cache, "read_window", as_real)
    w = action_check.load_window(features, "validation", (tid, start, 8.), "cpu")
    raw = _raw(features, tid)
    assert torch.equal(w.inputs.raw_z[0], torch.from_numpy(np.array(raw[start], dtype=np.float32)))
    assert torch.equal(w.target.raw_z[0], torch.from_numpy(np.array(raw[start+8], dtype=np.float32)))
    value = sc.observation(w.inputs.raw_z)
    assert value is not None and torch.equal(value.frames[0], torch.from_numpy(np.array(raw[start-32:start], dtype=np.float32)))


def test_context_observation_matches_the_cache(features, real, ctx32):
    assert scene_data.scene_settings() == (32, False)
    for tid, start in ((0, 32), (200, 47), (1800, 56)):
        raw = _raw(features, tid)
        _, manifest, _ = context_cache.complete(features/f"{tid:04d}")
        actions = scene_data.tick_actions(manifest)
        value = scene_data.observation_for(features/f"{tid:04d}", start, 32, device="cpu")
        assert value.frames.shape == (1, 32, 256, 1408) and value.actions.shape == (1, 32, 2) and bool(value.valid.all())
        assert torch.equal(value.frames[0], torch.from_numpy(np.array(raw[start-32:start], dtype=np.float32)))
        assert torch.equal(value.actions[0], torch.from_numpy(actions[start-32:start].astype(np.float32)))
        assert float(value.time_origin[0]) == start
        # 连起点帧共 33 个特征步 z_{t0−32}…z_{t0}；不含 t0 之后的帧
        w = context_cache.window(features/f"{tid:04d}", start_tick=start, duration_cycles=8., expected_split=M1.split_for(tid), device="cpu")
        scene_data.attach_window(features/f"{tid:04d}", w, start)
        attached = sc.observation(w.inputs.raw_z)
        assert attached is not None and attached.context_frames == 32 and torch.equal(attached.frames, value.frames)
        joined = torch.cat((attached.frames[0], w.inputs.raw_z), 0)
        assert torch.equal(joined, torch.from_numpy(np.array(raw[start-32:start+1], dtype=np.float32)))
    with pytest.raises(ValueError, match="complete context"):
        scene_data.observation_for(features/"0000", 20, 32, device="cpu")


def test_load_windows_attaches_the_context(features, real, ctx32, monkeypatch):
    queries = [data.WindowQuery(0, 32, 2.), data.WindowQuery(400, 56, 8.), data.WindowQuery(1400, 45, 1.)]
    shas = {tid: cache.file_sha(features/f"{tid:04d}"/"manifest.json") for tid in ENCODED}
    monkeypatch.setattr(data, "approved_cache_metadata", lambda root, **kw: dict(manifest_sha256_by_id=shas))
    windows = data.load_windows(features, queries, split="train", device="cpu")
    for q, w in zip(queries, windows):
        value = sc.observation(w.inputs.raw_z)
        raw = _raw(features, q.trajectory_id)
        assert value.context_frames == 32 and float(value.time_origin[0]) == q.start_tick
        assert torch.equal(value.frames[0, -1], torch.from_numpy(np.array(raw[q.start_tick-1], dtype=np.float32)))
        assert torch.equal(w.target.raw_z[0], torch.from_numpy(np.array(raw[int(q.start_tick+q.duration_cycles)], dtype=np.float32)))
    batch = data.collate_windows(windows)
    value = sc.observation(batch.raw_z)
    assert batch.raw_z.shape == (3, 256, 1408) and value.frames.shape == (3, 32, 256, 1408) and value.actions.shape == (3, 32, 2)
    assert [r["start_tick"] for r in batch.provenance["f03_collections"]["feature_windows"]["rows"]] == [32, 56, 45]


def test_no_context_arm_reads_the_same_windows_without_context(features, real, active, tree, monkeypatch):   # noqa: F811
    """模型开关关着：同一批窗口，观测上不挂任何东西（读不读上下文的臂用同一批窗口）。"""
    active(M1)
    shas = {tid: cache.file_sha(features/f"{tid:04d}"/"manifest.json") for tid in ENCODED}
    monkeypatch.setattr(data, "approved_cache_metadata", lambda root, **kw: dict(manifest_sha256_by_id=shas))
    w = data.load_windows(features, [data.WindowQuery(0, 40, 4.)], split="train", device="cpu")[0]
    assert sc.observation(w.inputs.raw_z) is None
    assert torch.equal(w.inputs.raw_z[0], torch.from_numpy(np.array(_raw(features, 0)[40], dtype=np.float32)))


def test_jepa_wm_clips_read_the_long_cache(features, real, active):
    active(M1)
    clips, actions = ac_training.load_clips(features, [data.WindowQuery(0, 40, 4.), data.WindowQuery(200, 56, 2.)], "cpu",
                                            frames=ac_training.WM_CLIP_FRAMES)
    n = ac_training.WM_CLIP_FRAMES
    assert clips.shape == (2, n, 256, 1408) and actions.shape == (2, n-1, 2)
    for i, (tid, start) in enumerate(((0, 40), (200, 56))):
        _, manifest, _ = context_cache.complete(features/f"{tid:04d}")
        assert torch.equal(clips[i], torch.from_numpy(np.array(_raw(features, tid)[start:start+n], dtype=np.float32)))
        assert torch.equal(actions[i], torch.from_numpy(scene_data.tick_actions(manifest)[start:start+n-1].astype(np.float32)))


# ---------- 4. 评测索引 ----------

def test_evaluation_index_stays_inside_the_trajectory(active):
    active(M1)
    index = evaluation.build_index()
    assert index and all(q.start_tick+q.duration_cycles <= 64 for q in index)
    assert all(q.start_tick in datasets.test_start_ticks(q.trajectory_id) for q in index)
    assert {q.duration_cycles for q in index} == set(evaluation.TIMES)
    assert not any(q.start_tick == 56 and q.duration_cycles == 12. for q in index)
    assert any(q.start_tick == 50 and q.duration_cycles == 12. for q in index) and any(q.start_tick == 56 and q.duration_cycles == 8. for q in index)
    tid = next(t for t in M1.split_range("test") if 56 in datasets.test_start_ticks(t))
    with pytest.raises(ValueError, match="unregistered evaluation duration"):
        evaluation.EvaluationQuery(tid, 56, 12., 16, "point")
    per_window = len([q for q in index if q.trajectory_id == tid and q.start_tick == 56])
    other = next(s for s in datasets.test_start_ticks(tid) if s != 56)
    assert len([q for q in index if q.trajectory_id == tid and q.start_tick == other]) > per_window
    active(datasets.parse("double_well:2000"))                          # 普通数据集每一项都留
    assert evaluation.window_fits(20, 12.) and len(evaluation.build_index()) == 200*2*(len(evaluation.TIMES)*2+4+len(evaluation.TIMES)*2)


# ---------- 5. 开关和门 ----------

def test_switch_needs_a_registered_context_dataset(tree, monkeypatch, active):   # noqa: F811
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf")
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "32")
    with pytest.raises(ValueError, match="registered-context dataset"):
        checks.v7_variant()
    active(M1_SHORT)
    with pytest.raises(ValueError, match="registered-context dataset"):
        checks.v7_variant()
    active(M1)
    variant = checks.v7_variant()
    assert variant["scene_context"] == "32" and checks.scene_suffix(variant) == "~ctx32"
    assert checks.scene_spec(variant) == dict(frames=32, time="off", dim=8, width=16, hidden=32)
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "8")                   # 4、8 帧在登记上下文数据集上也能开（消融用），不受这个门限制
    assert checks.v7_variant()["scene_context"] == "8"
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "16")
    with pytest.raises(ValueError, match="must be one of"):
        checks.v7_variant()
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "0")
    assert "scene_context" not in checks.v7_variant()


def test_encode_all_splits_only_for_registered_context(tmp_path):
    r = _encode(tmp_path/"dw", "double_well", "horizon=64", 40, "--splits", "train,test")
    assert r.returncode != 0 and "--splits test" in r.stderr and not (tmp_path/"dw").exists()


# ---------- 6. K = 32 的模型 ----------

def test_k32_model_is_neutral_at_init_and_reads_33_steps():
    model = make_ctx(32, "off")
    small = make_ctx(4, "off")
    assert {k: v.shape for k, v in model.state_dict().items()} == {k: v.shape for k, v in small.state_dict().items()}
    assert all(torch.equal(v, small.state_dict()[k]) for k, v in model.state_dict().items())    # 参数和初值不随 K 变
    z = observed(2, 32)
    terms = model.scene_schedule(z, None).terms(None)
    assert torch.equal(terms.action_gain, torch.ones(2)) and torch.equal(terms.b_scale, torch.ones(2))
    assert torch.equal(terms.g, torch.zeros_like(terms.g))
    with pytest.raises(ValueError, match="context frames"):
        model.scene_schedule(observed(2, 8), None)
    with pytest.raises(ValueError, match="scene spec"):
        make_ctx(16, "off")
    # ξ 读到 32 个转移里的每一个：改任意一帧或任意一个动作，ξ 都变
    paint_scene(model)
    value = sc.observation(z)
    xi = model.scene_encoder(z, value)
    for j in (0, 13, 31):
        frames = value.frames.clone(); frames[:, j] += 1.
        assert not torch.allclose(model.scene_encoder(z, sc.SceneObservation(frames, value.actions, value.valid, value.time_origin)), xi)
        actions = value.actions.clone(); actions[:, j] += .3
        assert not torch.allclose(model.scene_encoder(z, sc.SceneObservation(value.frames, actions, value.valid, value.time_origin)), xi)


@pytest.mark.parametrize("lifted", ["drive", "on"])
def test_k32_composed_equals_direct(lifted):
    model = paint_scene(make_ctx(32, "off", lifted))
    z, controls, total = observed(4, 32), make_controls(list(T)), times(*T)
    with torch.no_grad():
        for fraction in (.5, .25):
            pair, tau, sigma = split_pair(controls, total, fraction)
            direct = model(z, concatenate_action_segments(pair.first, pair.second), total, GRID)
            first = model(z, pair.first, tau, GRID)
            assert carried_operator(first).scene.scene is not None
            composed = model(first, pair.second, sigma, GRID)
            assert relative(composed, direct, direct-z) < 1e-5
        other = observed(4, 32, seed=0)
        sc.attach(other, sc.SceneObservation(sc.observation(z).frames.flip(1), sc.observation(z).actions, sc.observation(z).valid,
                                             sc.observation(z).time_origin))
        assert relative(model(other, controls, total, GRID), direct, direct-z) > 1e-4          # 上下文的时间次序进了 ξ


# ---------- 7. run.py 的门 ----------

FORMAL = ("--temporal-partition", "dyadic", "--complement", "shared", "--readout-inverse", "b", "--bounded-expansion", "be",
          "--scale", "3m", "--structure", "lf", "--space-structure", "inv-nyq")
M1_VARIANT = "horizon=64,prand=train,spec=1,tubelet=pair"


def _run_py(monkeypatch, tmp_path, *extra, env=None, system="oscillator_net", variant=M1_VARIANT):
    import subprocess as sp
    from test_inv_readout_inverse import load_module
    module = load_module(ROOT/"run.py", "run_ctx32")
    seen = []
    monkeypatch.setattr(module.subprocess, "run", lambda cmd, check, env: seen.append(env) or sp.CompletedProcess(cmd, 0))
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    (tmp_path/"f").mkdir(exist_ok=True)
    argv = ["--system", system, *(("--variant", variant) if variant else ()), "--trajectories", "2000", "--updates", "20000",
            "--features-root", str(tmp_path/"f"), "--output", str(tmp_path/f"o{len(list(tmp_path.iterdir()))}"), *extra]
    return module.main(argv), seen


@pytest.mark.parametrize("command", [("calibrate",), ("calibrate-addon",), ("check-addon",),
                                     ("run", "--condition", "po_jepa_full"), ("run", "--condition", "po_jepa_no_consistency"),
                                     ("run", "--condition", "matched_transformer"), ("run", "--condition", "transformer_consistency"),
                                     ("run", "--condition", "identity"), ("run", "--condition", "jepa_wm_small"),
                                     ("transfer", "--condition", "po_jepa_full", "--test-variant", "prand=extrap", "--training-run", "x"),
                                     ("transfer", "--condition", "transformer_consistency", "--test-variant", "prand=combo", "--training-run", "x")])
def test_run_py_takes_the_stage1_lines_with_the_registered_context(monkeypatch, tmp_path, command):
    """Stage 1 正式根（lf + inv-nyq，规模档位）里 A1–A4 的每种命令带 --scene-context 32 都过 run.py 的放行检查。"""
    code, seen = _run_py(monkeypatch, tmp_path, *command, *FORMAL, "--scene-context", "32")
    assert code == 0 and seen[-1]["PO_JEPA_SCENE_CONTEXT"] == "32"


def test_run_py_dg_root_and_refusals(monkeypatch, tmp_path):
    dg = (*FORMAL[:-1], "inv-nyq-dg")
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *dg, "--scene-context", "32")     # A7
    assert code == 0 and seen[-1]["PO_JEPA_SCENE_CONTEXT"] == "32"
    for extra in (("equal-step",), ("sweep",)):
        with pytest.raises(SystemExit):
            _run_py(monkeypatch, tmp_path, *extra, *FORMAL, "--scene-context", "32")
    with pytest.raises(SystemExit):                                     # 只接整体流结构
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *FORMAL[:10], "--scene-context", "32")
    with pytest.raises(SystemExit):                                     # 基础规模不收补跑标定
        _run_py(monkeypatch, tmp_path, "calibrate-addon", *FORMAL[:8], "--structure", "lf", "--scene-context", "32")
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "calibrate", *FORMAL, "--scene-context", "16")
    # 不带开关：同一条命令照旧放行，子进程环境里是 0（读不读上下文的臂只差这一个开关）
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *FORMAL)
    assert code == 0 and seen[-1].get("PO_JEPA_SCENE_CONTEXT", "0") == "0"


# ---------- 8. A6：JEPA-WM 读同一段上下文（和 TF 一样加 ξ） ----------

from dataclasses import replace as _replace   # noqa: E402

from po_jepa import ac_baseline   # noqa: E402
from po_jepa.geometry import regular_grid   # noqa: E402

WM_E = 48
WM_SCENE = dict(frames=32, time="off", dim=8, width=16, hidden=32)
WM_GRID = regular_grid(16, 16)


def _wm(scene=None, seed=1703):
    torch.manual_seed(seed)
    return ac_baseline.ACPredictor(_replace(ac_baseline.JEPA_WM_SMALL, encoder_dim=WM_E), **({} if scene is None else dict(scene=scene)))


def _wm_obs(b, frames=32, seed=3):
    g = torch.Generator().manual_seed(seed)
    return sc.SceneObservation(torch.randn(b, frames, 256, WM_E, generator=g), torch.rand(b, frames, 2, generator=g)-.5,
                               torch.ones(b, frames, dtype=torch.bool), torch.full((b,), 40., dtype=torch.float64))


def test_jepa_wm_scene_is_built_after_the_core_and_off_is_unchanged():
    off, on = _wm(), _wm(WM_SCENE)
    assert off.scene_spec is None and off.scene_encoder is None and off.scene_embed is None
    assert all(torch.equal(v, on.state_dict()[k]) for k, v in off.state_dict().items())        # 原有参数初值逐位相同
    extra = set(on.state_dict())-set(off.state_dict())
    assert extra == {"scene_encoder.project.weight", "scene_encoder.project.bias", "scene_encoder.transition.weight",
                     "scene_encoder.transition.bias", "scene_encoder.head.weight", "scene_encoder.head.bias", "scene_embed.weight"}
    assert on.scene_embed.weight.shape == (64, 8) and on.scene_spec == WM_SCENE
    # 上下文编码器和 PO-JEPA、TF 的同一个类、同一规格
    assert {k: v.shape for k, v in on.scene_encoder.state_dict().items()} == \
        {k: v.shape for k, v in sc.SceneEncoder(WM_E, 2, dim=8, width=16, hidden=32).state_dict().items()}
    for bad in (dict(WM_SCENE, time="on"), dict(WM_SCENE, frames=16), dict(WM_SCENE, frames=0)):
        with pytest.raises(ValueError, match="scene context"):
            _wm(bad)
    with pytest.raises(ValueError, match="scene context"):                                      # 只给 AdaLN
        ac_baseline.ACPredictor(ac_baseline.DINO_WM_SMALL, scene=WM_SCENE)


def test_jepa_wm_forward_reads_the_context_and_carries_xi():
    model = _wm(WM_SCENE).eval()
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(2, 256, WM_E, generator=g)
    controls, short = make_controls([2., 2.]), make_controls([1., 1.])
    with pytest.raises(ValueError, match="carries no context"):                                 # 漏挂上下文直接报错
        model(raw, controls, times(2., 2.), WM_GRID)
    value = _wm_obs(2)
    with torch.no_grad():
        out = model(sc.attach(raw.clone(), value), controls, times(2., 2.), WM_GRID)
        xi = model.scene_vector(sc.attach(raw.clone(), value))
        # ξ 真的进了预测：换一段上下文，预测变；和手写的“每帧每个 patch 的嵌入加 Linear_ξ(ξ)”一致
        other = model(sc.attach(raw.clone(), _wm_obs(2, seed=9)), controls, times(2., 2.), WM_GRID)
        z0 = torch.nn.functional.layer_norm(raw, (WM_E,))
        actions = ac_baseline.tick_actions(controls, 2).to(raw)
        manual = model.rollout(z0, actions, 16, 16, scene=xi)[:, 1]
    assert not torch.allclose(out, other) and torch.equal(out, manual)
    carried = getattr(out, ac_baseline.AC_SCENE_ATTRIBUTE)
    assert torch.equal(carried[0], xi) and carried[1] is model
    # 接着预测沿用同一个 ξ（不重推，不需要再挂上下文）；别的模型的预测不认
    with torch.no_grad():
        again = model(out, short, times(1., 1.), WM_GRID)
    assert torch.equal(getattr(again, ac_baseline.AC_SCENE_ATTRIBUTE)[0], xi)
    with pytest.raises(ValueError, match="carries no context"):
        _wm(WM_SCENE)(out, short, times(1., 1.), WM_GRID)
    # 漏给 / 多给 ξ 都报错
    with pytest.raises(ValueError, match="exactly when"):
        model.predict_frames(z0[:, None], actions[:, :1], 16, 16)
    with pytest.raises(ValueError, match="exactly when"):
        _wm().predict_frames(z0[:, None], actions[:, :1], 16, 16, scene=xi)
    with pytest.raises(ValueError, match="context frames"):
        model(sc.attach(raw.clone(), _wm_obs(2, frames=8)), controls, times(2., 2.), WM_GRID)


def test_jepa_wm_training_loss_uses_the_clip_start_context(monkeypatch):
    model = _wm(WM_SCENE)
    g = torch.Generator().manual_seed(1)
    clips, actions = torch.randn(2, 4, 256, WM_E, generator=g), torch.rand(2, 3, 2, generator=g)-.5
    value = _wm_obs(2)
    monkeypatch.setattr(checks, "model_seed", lambda: 1703)
    with pytest.raises(ValueError, match="exactly when"):
        ac_training._wm_losses("jepa_wm_small", model, clips, actions, 0)
    with pytest.raises(ValueError, match="exactly when"):
        ac_training._wm_losses("jepa_wm_small", _wm(), clips, actions, 0, value)
    loss, parts = ac_training._wm_losses("jepa_wm_small", model, clips, actions, 0, value)
    loss.backward()
    assert set(parts) == {"ac_teacher_forcing", "ac_rollout", "ac_rollout_prefix"}
    # 编码器和 ξ 嵌入都拿到梯度（跟着预测损失一起训）
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in (*model.scene_encoder.parameters(), model.scene_embed.weight))
    # 手算：ξ 由片段第 0 帧（没做 LN）和起点前的上下文推断
    with torch.no_grad():
        xi = model.scene_encoder(clips[:, 0], value)
        h = torch.nn.functional.layer_norm(clips, (WM_E,))
        tf = torch.nn.functional.mse_loss(model.predict_frames(h[:, :-1], actions, 16, 16, scene=xi), h[:, 1:])
    assert parts["ac_teacher_forcing"] == pytest.approx(float(tf), rel=1e-6)
    with pytest.raises(ValueError, match="only JEPA-WM"):
        ac_training.train_step("vjepa2_ac_small", ac_baseline.ACPredictor(ac_baseline.SMALL), None, clips, actions, None, 0, scene=value)


def test_jepa_wm_clip_scene_reads_the_same_context_as_the_other_arms(features, real, ctx32):
    rows = [data.WindowQuery(0, 40, 4.), data.WindowQuery(200, 56, 2.)]
    value = ac_training.clip_scene(features, rows, "cpu")
    assert value.frames.shape == (2, 32, 256, 1408) and value.actions.shape == (2, 32, 2) and value.time_origin.tolist() == [40., 56.]
    for i, q in enumerate(rows):
        single = scene_data.observation_for(features/f"{q.trajectory_id:04d}", q.start_tick, 32, device="cpu")
        assert torch.equal(value.frames[i], single.frames[0]) and torch.equal(value.actions[i], single.actions[0])
        assert torch.equal(value.frames[i], torch.from_numpy(np.array(_raw(features, q.trajectory_id)[q.start_tick-32:q.start_tick], dtype=np.float32)))


def test_jepa_wm_clip_scene_is_none_when_the_switch_is_off(features, real, active, tree):   # noqa: F811
    active(M1)
    assert ac_training.clip_scene(features, [data.WindowQuery(0, 40, 4.)], "cpu") is None


from test_tierb_tier_baselines import BASE, formal, lf_cal, v20000  # noqa: E402,F401  (fixtures)


@pytest.mark.parametrize("scale", ("1m", "3m"))
def test_jepa_wm_parameter_match_counts_the_scene_modules(lf_cal, monkeypatch, active, scale):   # noqa: F811
    """正式根 + --scene-context 32：JEPA-WM 的参数数含上下文编码器和 ξ 嵌入，和同样带上下文的 PO 仍在 1% 以内；建出来的模型读上下文。"""
    from po_jepa.runtime import comparison, workflow
    formal(monkeypatch, scale)
    plain = comparison.choose_jepa_wm()
    assert comparison.ac_scene("jepa_wm_small") is None
    active(M1)
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "32")
    if not checks.v7_calibration_path().exists():
        workflow.write_v7_calibration(dict(sigma_z=BASE["sigma_z"], time_weight=0., space_weight=BASE["space_weight"], rho=1.0), "test")
    scene = comparison.ac_scene("jepa_wm_small")
    assert scene == dict(frames=32, time="off", dim=8, width=16, hidden=32)
    chosen = comparison.choose_jepa_wm()
    encoder = sum(p.numel() for p in sc.SceneEncoder(1408, 2, dim=8, width=16, hidden=32).parameters())
    width = chosen["selected"]["width"]
    by_hidden = {r["mlp_hidden"]: r["parameters"] for r in plain["candidates"]}
    assert all(r["parameters"] == by_hidden[r["mlp_hidden"]]+encoder+8*width for r in chosen["candidates"])
    assert chosen["matched"] and abs(chosen["transformer_parameters"]-chosen["po_parameters"])*100 <= chosen["po_parameters"]
    assert chosen["po_parameters"] > plain["po_parameters"]                       # PO 那边也含上下文模块
    model, info = ac_training.build("jepa_wm_small", torch.device("cpu"))
    assert model.scene_spec == scene and info["scene"] == scene and info["parameters"] == chosen["transformer_parameters"]
    assert comparison.ac_scene("dino_wm_small") is None
    monkeypatch.setenv(checks.TIME_INPUT_ENV, "on")
    with pytest.raises(ValueError, match="不接显式时间输入"):
        comparison.ac_scene("jepa_wm_small")


# ---------- 9. 第二阶段：A6 的三种接法（xi / xi-history / history，等 Jerry 的卡定） ----------

def _wm_hist(scene=None, seed=1703):
    torch.manual_seed(seed)
    return ac_baseline.ACPredictor(_replace(ac_baseline.JEPA_WM_SMALL, encoder_dim=WM_E), history=True,
                                   **({} if scene is None else dict(scene=scene)))


def _manual_history(model, raw, value, controls, steps, xi=None):
    ln = lambda x: torch.nn.functional.layer_norm(x, (WM_E,))   # noqa: E731
    actions = ac_baseline.tick_actions(controls, steps).to(raw)
    frames = [ln(value.frames[:, -2]), ln(value.frames[:, -1]), ln(raw)]
    acts = torch.cat([value.actions[:, -2:], actions], 1)
    for k in range(2, 2+steps):                                   # 每步只看最近 3 帧和它们的动作（W = 3）
        out = model.predict_frames(torch.stack(frames[k-2:k+1], 1), acts[:, k-2:k+1], 16, 16, scene=xi)
        frames.append(out[:, -1])
    return torch.stack(frames[3:], 1)


def test_jepa_wm_history_start_reads_the_last_two_context_frames():
    model = _wm_hist().eval()
    plain = _wm().eval()
    assert model.history and model.scene_spec is None
    assert all(torch.equal(v, plain.state_dict()[k]) for k, v in model.state_dict().items())   # 不加参数、初值相同
    assert set(model.state_dict()) == set(plain.state_dict())
    g = torch.Generator().manual_seed(4)
    raw = torch.randn(2, 256, WM_E, generator=g)
    controls = make_controls([4., 4.])
    value = _wm_obs(2)
    with torch.no_grad():
        out = model(sc.attach(raw.clone(), value), controls, times(4., 4.), WM_GRID)
        manual = _manual_history(model, raw, value, controls, 4)[:, 3]
        base = plain(raw.clone(), controls, times(4., 4.), WM_GRID)
        # 只读最后 2 帧：改更早的帧不变，改最后一帧、或最后一个动作就变
        early = copy.deepcopy(value); early.frames[:, :-2] += 1.; early.actions[:, :-2] += .1
        # a constant shift of a frame is removed by the layer norm (output moved by ~1e-6, platform rounding decided the old
        # assertion; 2026-12-20 Linux regression); a random change of the last frame must move the prediction
        late = copy.deepcopy(value); late.frames[:, -1] += torch.randn(late.frames[:, -1].shape, generator=g)
        act = copy.deepcopy(value); act.actions[:, -1] += .1
        same = model(sc.attach(raw.clone(), early), controls, times(4., 4.), WM_GRID)
        moved = model(sc.attach(raw.clone(), late), controls, times(4., 4.), WM_GRID)
        acted = model(sc.attach(raw.clone(), act), controls, times(4., 4.), WM_GRID)
    assert torch.equal(out, manual) and torch.equal(out, same)
    assert not torch.allclose(out, base) and not torch.allclose(out, moved) and not torch.allclose(out, acted)
    with pytest.raises(ValueError, match="needs the scene context"):
        model(raw.clone(), controls, times(4., 4.), WM_GRID)
    holes = copy.deepcopy(value); holes.valid[:, -2] = False
    with pytest.raises(ValueError, match="real frames"):
        model(sc.attach(raw.clone(), holes), controls, times(4., 4.), WM_GRID)
    with pytest.raises(ValueError, match="at least 2"):
        model(sc.attach(raw.clone(), _wm_obs(2, frames=1)), controls, times(4., 4.), WM_GRID)
    for bad in (dict(history=1), dict(history="yes")):
        with pytest.raises(ValueError, match="native history"):
            ac_baseline.ACPredictor(_replace(ac_baseline.JEPA_WM_SMALL, encoder_dim=WM_E), **bad)
    with pytest.raises(ValueError, match="native history"):
        ac_baseline.ACPredictor(ac_baseline.DINO_WM_SMALL, history=True)
    with pytest.raises(ValueError, match="native history"):
        ac_baseline.ACPredictor(ac_baseline.SMALL, history=True)


def test_jepa_wm_history_continues_from_its_own_rollout():
    model = _wm_hist().eval()
    g = torch.Generator().manual_seed(5)
    raw = torch.randn(2, 256, WM_E, generator=g)
    value = _wm_obs(2)
    with torch.no_grad():
        whole = model(sc.attach(raw.clone(), value), make_controls([3., 3.]), times(3., 3.), WM_GRID)
        first = model(sc.attach(raw.clone(), value), make_controls([3., 3.]), times(1., 2.), WM_GRID)
        tail = getattr(first, ac_baseline.AC_HISTORY_ATTRIBUTE)
        seq = _manual_history(model, raw, value, make_controls([3., 3.]), 3)
        ln = torch.nn.functional.layer_norm(raw, (WM_E,))
    # 第 k 步输出前面的 2 帧：k = 1 是（历史最后一帧、起点帧），k = 2 是（起点帧、第 1 步预测）
    assert tail[2] is model
    assert torch.equal(tail[0][0], torch.stack([torch.nn.functional.layer_norm(value.frames[0, -1], (WM_E,)), ln[0]]))
    assert torch.equal(tail[0][1], torch.stack([ln[1], seq[1, 0]]))
    assert torch.equal(tail[1][0, 1], ac_baseline.tick_actions(make_controls([3., 3.]), 3)[0, 0].to(raw)) \
        and torch.equal(tail[1][0, 0], value.actions[0, -1])
    # 接着滚（第 0 行再 2 步、第 1 行再 1 步）和一次滚到底 3 步一致（起点帧多做一次 LN，和 history 关时的接着滚同一口径）
    from po_jepa.actions import clip_action_segments
    rest = clip_action_segments(make_controls([3., 3.]), start=times(1., 2.), end=times(3., 3.))   # 同一段动作的后半
    with torch.no_grad():
        again = model(first, rest, times(2., 1.), WM_GRID)
        other = model(first, make_controls([2., 1.], seed=7), times(2., 1.), WM_GRID)
    assert torch.allclose(again, whole, atol=1e-5) and not torch.allclose(other, whole, atol=1e-3)
    with torch.no_grad():
        half = model(sc.attach(raw.clone(), value), make_controls([3., 3.]), times(1.5, 2.), WM_GRID)
    assert getattr(half, ac_baseline.AC_HISTORY_ATTRIBUTE)[0] is None
    with pytest.raises(ValueError, match="half-integer"):
        model(half, make_controls([1., 1.]), times(1., 1.), WM_GRID)
    with pytest.raises(ValueError, match="needs the scene context"):                  # 别的模型的预测不认
        _wm_hist()(first, make_controls([1., 1.]), times(1., 1.), WM_GRID)


def test_jepa_wm_xi_history_uses_both():
    model = _wm_hist(WM_SCENE).eval()
    assert model.history and model.scene_spec == WM_SCENE
    g = torch.Generator().manual_seed(6)
    raw = torch.randn(2, 256, WM_E, generator=g)
    value = _wm_obs(2)
    controls = make_controls([2., 2.])
    with torch.no_grad():
        out = model(sc.attach(raw.clone(), value), controls, times(2., 2.), WM_GRID)
        xi = model.scene_vector(sc.attach(raw.clone(), value))
        manual = _manual_history(model, raw, value, controls, 2, xi=xi)[:, 1]
    assert torch.equal(out, manual)
    assert torch.equal(getattr(out, ac_baseline.AC_SCENE_ATTRIBUTE)[0], xi)


def test_jepa_wm_history_leaves_training_unchanged(monkeypatch):
    g = torch.Generator().manual_seed(1)
    clips, actions = torch.randn(2, 4, 256, WM_E, generator=g), torch.rand(2, 3, 2, generator=g)-.5
    monkeypatch.setattr(checks, "model_seed", lambda: 1703)
    a, pa = ac_training._wm_losses("jepa_wm_small", _wm_hist(), clips, actions, 0)
    b, pb = ac_training._wm_losses("jepa_wm_small", _wm(), clips, actions, 0)
    assert torch.equal(a, b) and pa == pb
    with pytest.raises(ValueError, match="exactly when"):
        ac_training._wm_losses("jepa_wm_small", _wm_hist(), clips, actions, 0, _wm_obs(2))


@pytest.mark.parametrize("scale", ("1m", "3m"))
def test_wm_context_switch_and_parameter_counts(lf_cal, monkeypatch, active, scale):   # noqa: F811
    """--wm-context：xi（默认）建编码器；xi-history 也建、另开历史；history 不建（参数和不读上下文的 A6 相同）。参数匹配照报。"""
    from po_jepa.runtime import comparison, workflow
    monkeypatch.delenv(comparison.WM_CONTEXT_ENV, raising=False)
    formal(monkeypatch, scale)
    plain = comparison.choose_jepa_wm()
    monkeypatch.setenv(comparison.WM_CONTEXT_ENV, "history")
    with pytest.raises(ValueError, match="only for jepa_wm_small with the scene context"):     # 场景上下文关着
        comparison.wm_context("jepa_wm_small")
    active(M1)
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "32")
    if not checks.v7_calibration_path().exists():
        workflow.write_v7_calibration(dict(sigma_z=BASE["sigma_z"], time_weight=0., space_weight=BASE["space_weight"], rho=1.0), "test")
    with pytest.raises(ValueError, match="only for jepa_wm_small"):
        comparison.wm_context("dino_wm_small")
    monkeypatch.setenv(comparison.WM_CONTEXT_ENV, "bogus")
    with pytest.raises(ValueError, match="must be one of"):
        comparison.wm_context("jepa_wm_small")
    seen = {}
    for mode in comparison.WM_CONTEXTS:
        monkeypatch.setenv(comparison.WM_CONTEXT_ENV, mode)
        assert comparison.wm_context("jepa_wm_small") == mode
        assert (comparison.ac_scene("jepa_wm_small") is None) == (mode == "history")
        assert comparison.ac_history("jepa_wm_small") == (mode != "xi")
        try:
            chosen = comparison.choose_jepa_wm()
        except ValueError as error:
            assert mode == "history" and "配不上" in str(error)
            seen[mode] = None
            continue
        model, info = ac_training.build("jepa_wm_small", torch.device("cpu"))
        assert info["wm_context"] == mode and model.history == (mode != "xi")
        assert info["parameters"] == chosen["transformer_parameters"]
        seen[mode] = chosen
    # history 的候选参数和不读上下文的 A6 逐个相同（不加模块）；PO 那边带上下文编码器，差多少照报
    # 实测（2026-12-17）：3m 档 history 差 0.25%，配得上；1m 档差 1.46%，按规则不放宽、直接报错（正式根是 3m）
    assert (seen["history"] is None) == (scale == "1m")
    if seen["history"] is not None:
        assert [r["parameters"] for r in seen["history"]["candidates"]] == [r["parameters"] for r in plain["candidates"]]
    assert seen["xi"]["transformer_parameters"] == seen["xi-history"]["transformer_parameters"]


def test_wm_context_checkpoints_do_not_cross(tmp_path):
    model, other = _wm_hist(), _wm()
    payload = dict(history=True)
    assert payload.get("history", False) != getattr(other, "history", False)
    # 检查点只在原生历史接法时写 history 键（以前的检查点键不变）
    import inspect
    src = inspect.getsource(ac_training.save_checkpoint)+inspect.getsource(ac_training.load_checkpoint)
    assert 'dict(history=True) if getattr(model, "history", False)' in src
    assert 'payload.get("history", False) != getattr(model, "history", False)' in src
    assert model.history and not other.history


def test_run_py_wm_context_gate(monkeypatch, tmp_path):
    monkeypatch.delenv("PO_JEPA_WM_CONTEXT", raising=False)
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "jepa_wm_small", *FORMAL, "--scene-context", "32",
                         "--wm-context", "history")
    assert code == 0 and seen[-1]["PO_JEPA_WM_CONTEXT"] == "history"
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "jepa_wm_small", *FORMAL, "--scene-context", "32",
                         "--wm-context", "xi")
    assert code == 0
    for extra in (("run", "--condition", "matched_transformer", *FORMAL, "--scene-context", "32", "--wm-context", "xi-history"),
                  ("run", "--condition", "jepa_wm_small", *FORMAL, "--wm-context", "history")):
        with pytest.raises(SystemExit):
            _run_py(monkeypatch, tmp_path, *extra)
    with pytest.raises(SystemExit):                                     # 继承的环境变量不写开关不收
        _run_py(monkeypatch, tmp_path, "run", "--condition", "jepa_wm_small", *FORMAL, "--scene-context", "32",
                env={"PO_JEPA_WM_CONTEXT": "history"})
    monkeypatch.delenv("PO_JEPA_WM_CONTEXT", raising=False)


def test_diagnostic_queries_use_legal_starts(active):
    """Codex STAGE1V3-fix6 P2: the resource preflight and check-addon diagnostic batch used start tick 5, which is outside
    [32, 56] on a registered-context dataset. Ordinary datasets keep ids 0..3 at start 5; CTX32 uses each id's earliest
    usable start; the error message names the actual range."""
    active(datasets.parse("double_well:2000"))
    rows = data.diagnostic_queries()
    assert [(q.trajectory_id, q.start_tick, q.duration_cycles) for q in rows] == [(0, 5, 1.), (1, 5, 2.), (2, 5, 4.), (3, 5, 8.)]
    for spec in (M1, M3):
        active(spec)
        rows = data.diagnostic_queries()
        assert [q.duration_cycles for q in rows] == [1., 2., 4., 8.] and len({q.trajectory_id for q in rows}) == 4
        for q in rows:
            assert spec.split_for(q.trajectory_id) == "train"
            assert q.start_tick == datasets.earliest_start(q.trajectory_id) and 32 <= q.start_tick <= 56
            assert q.start_tick+q.duration_cycles <= 64
    active(M1)
    with pytest.raises(ValueError, match=r"\[32,56\]"):
        data.WindowQuery(0, 5, 1.)
    import inspect
    from po_jepa.runtime import workflow
    from po_jepa.runtime.addon import check_addon
    for module in (workflow, check_addon):
        assert "WindowQuery(i" not in inspect.getsource(module) and "diagnostic_queries()" in inspect.getsource(module)

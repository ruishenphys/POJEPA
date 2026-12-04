"""tools/segment_restart_check.py：分段预测和直接预测的对照、重启损失拆分（只评测，2026-11-30）。

核的性质：
- raw 链的每个前缀 = d4.rollout 在同样切分上的结果（逐位）；
- frozen 链（状态和上下文都传）= 直接预测（只差浮点舍入）；
- carry 链第一段 = 一次完整 Φ_b（逐位）；之后各段从上一段的 Y 起步：补空间模型（K16c）上新基底下的起点场等于 Y（无损），
  截断模型上不等（重新截断）；carry 一般既不等于 raw 也不等于 direct；
- project_in 的临时替换用完就撤掉；
- trajectory_values 的键和顺序、基线只有 direct/raw。
"""
import importlib.util
import math
from pathlib import Path

import pytest
import torch

from po_jepa import datasets
from po_jepa.runtime import cache, long_cache
from po_jepa.runtime.addon import d4

from test_c3_mode_ablation import make_model
from test_s28b_dyadic_zero_init import E, config
from test_s25c_long_horizon import ActionToy

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("segment_restart_check", ROOT/"tools"/"segment_restart_check.py")
src = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(src)

GRID = cache.regular_grid(8, 8)
H = 16
LONG = datasets.parse("double_well~horizon=64:40")    # 测试 ID 36–39；长时程动作必须覆盖 [0, 64)


@pytest.fixture(autouse=True)
def long_dataset():
    old = datasets.active()
    datasets._set_for_tests(LONG)
    yield
    datasets._set_for_tests(old)


def manifest(horizon=64, tid=36):
    return dict(trajectory_id=tid, controls=dict(starts_ticks=list(range(horizon)), ends_ticks=list(range(1, horizon+1)),
                                                 values=[[.4*math.sin(.7*k), .3*math.cos(.4*k)] for k in range(horizon)],
                                                 units="simulation_position_per_second"))


def _frames(times, dim, side, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, 1, dim, generator=g)*2+torch.randn(int(max(times))+1, side*side, dim, generator=g)).float()


def _window(frames, m, start, t, side, tid):
    x = cache.WindowInput(frames[start:start+1].clone(), long_cache.window_controls(m, start, t, "cpu"),
                          torch.tensor([t], dtype=torch.float64), cache.regular_grid(side, side),
                          torch.tensor([start*.25], dtype=torch.float64), f"img-{start}", tid, "test")
    end = start+int(t)
    y = cache.WindowTarget(frames[end:end+1].clone(), torch.tensor([end*.25], dtype=torch.float64), f"img-{end}")
    return cache.CacheWindow(x, y, dict(actual_manifest_sha256="m", generation=dict(evidence_role="real_frozen_encoder"),
                                        observation_variant="canonical"))


def windows(times, *, dim=E, side=8, seed=3, tid=36):
    frames, m = _frames(times, dim, side, seed), manifest(64, tid)
    return {t: _window(frames, m, 0, t, side, tid) for t in times}


def segments(times, blocks, *, dim=E, side=8, seed=3, tid=36):
    """Segment windows of the same toy trajectory as windows(times, ...) (true start state at (i-1) b)."""
    frames, m = _frames(times, dim, side, seed), manifest(64, tid)
    return {(b, i): _window(frames, m, start, b, side, tid) for (b, i), start in src.segment_starts(times, blocks).items()}


def model_of(kind):
    m = make_model(complement="shared") if kind == "K16c" else make_model()
    return m.eval()


def test_plan_pairs_and_runs():
    runs, pairs = src.plan((8., 12., 16.), (8., 4., 2.))
    assert pairs == [(8., 16.), (4., 8.), (4., 12.), (4., 16.), (2., 8.), (2., 12.), (2., 16.)]
    assert runs == {8.: 2, 4.: 4, 2.: 8}
    with pytest.raises(ValueError):
        src.plan((12.,), (8.,))          # 8 does not divide 12


def test_parse_checks(tmp_path):
    base = ["--job", str(tmp_path), "--features", str(tmp_path), "--output", str(tmp_path/"o.json")]
    assert src._parse(base).times == src.DEFAULT_TIMES and src._parse(base).blocks == src.DEFAULT_BLOCKS
    for extra in (["--times", "12", "--blocks", "8"], ["--limit", "0"], ["--cross-version"],
                  ["--base-features", str(tmp_path)], ["--times", "8,8"], ["--times", "1.5"], ["--horizon", "64", "--times", "128"]):
        with pytest.raises(SystemExit):
            src._parse(base+extra)


@pytest.mark.parametrize("kind", ["K16", "K16c"])
def test_raw_chain_prefixes_equal_d4_rollout(kind):
    model, w = model_of(kind), windows((H,))[float(H)]
    raw, ctl = w.inputs.raw_z, w.inputs.controls
    with torch.no_grad():
        outs = src.raw_chain(model, raw, ctl, 4., 4, GRID)
        for k in range(1, 5):
            part = d4.pieces(ctl, (4.*k, H-4.*k))[0] if k < 4 else ctl
            assert torch.equal(outs[k-1], d4.rollout(model, raw, part, (4.,)*k, GRID))


@pytest.mark.parametrize("kind", ["K16", "K16c"])
@pytest.mark.parametrize("block", [8., 4., 2., 1.])
def test_frozen_chain_equals_direct(kind, block):
    model, ws = model_of(kind), windows((8., H))
    full = ws[float(H)].inputs
    with torch.no_grad():
        outs = src.frozen_chain(model, full.raw_z, full.controls, block, int(H/block), GRID)
        for t in (8., H):
            direct = d4.direct_prediction(model, ws[t])[0]
            got = outs[int(t/block)-1]
            assert (got-direct).norm()/direct.norm() < 1e-5


@pytest.mark.parametrize("kind", ["K16", "K16c"])
def test_carry_first_segment_is_a_full_call(kind):
    model, w = model_of(kind), windows((H,))[float(H)]
    raw, ctl = w.inputs.raw_z, w.inputs.controls
    with torch.no_grad():
        first = src.carry_chain(model, raw, ctl, 4., 4, GRID)[0]
        assert torch.equal(first, model(raw, d4.pieces(ctl, (4., H-4.))[0], src._cycles(4.), GRID))


def _carried_start(model, z, y):
    with src._carried_projection(model, y):
        q = model.prepare_query(z, GRID)
    return q, model.synthesize(q.initial_coefficients, q)


def test_carry_restart_is_lossless_with_complement_and_lossy_when_truncated():
    """补空间：新基底下 Ψ'C' + R' = Y（无损）；截断 K：只剩 Ψ'Ψ'ᵀY（重新截断）。carry 的起点用传过来的 Y，不经过 P_in。"""
    g = torch.Generator().manual_seed(5)
    z = torch.randn(1, 64, E, generator=g)
    y = torch.randn(1, 64, 64, generator=g)
    with torch.no_grad():
        q, start = _carried_start(model_of("K16c"), z, y)
        assert torch.equal(q.projected, y) and (start-y).norm()/y.norm() < 1e-5
        q, start = _carried_start(model_of("K16"), z, y)
        assert torch.equal(q.projected, y) and (start-y).norm()/y.norm() > .1
        basis = q.spectrum.basis
        assert (start-basis@(basis.transpose(1, 2)@y)).norm()/y.norm() < 1e-5


def test_carried_projection_is_removed_even_after_errors():
    model = model_of("K16")
    y = torch.zeros(1, 64, 64)
    with pytest.raises(RuntimeError, match="boom"):
        with src._carried_projection(model, y):
            assert model.project_in(None) is y
            raise RuntimeError("boom")
    assert "project_in" not in vars(model)
    z = torch.randn(1, 64, E)
    assert torch.equal(model.project_in(z), model.p_in(z))


@pytest.mark.parametrize("kind", ["K16", "K16c"])
def test_carry_differs_from_raw_and_direct(kind):
    """carry 换掉的只有“经 P_out→特征→P_in 读回的起点”，所以和 raw 不同；上下文每段重锚，所以和 direct 也不同。"""
    model, ws = model_of(kind), windows((8., H))
    full = ws[float(H)].inputs
    with torch.no_grad():
        carry = src.carry_chain(model, full.raw_z, full.controls, 4., 4, GRID)[-1]
        raw = src.raw_chain(model, full.raw_z, full.controls, 4., 4, GRID)[-1]
        direct = d4.direct_prediction(model, ws[float(H)])[0]
    for other in (raw, direct):
        assert (carry-other).norm()/other.norm() > 1e-4


def test_carry_with_reused_context_equals_frozen(monkeypatch):
    """把 prepare_query 换成“始终返回起点那次的上下文、只换初始状态”，carry 就退化成状态和上下文都传的 frozen：
    核 carry 的读出逐段累加（Z_{i+1} = Z_i + P_out(Y_end) − P_out(Y_start)）和 frozen 的一次读出一致。"""
    from po_jepa.model import QueryContext
    from po_jepa.spectral import modal_analysis, modal_synthesis
    model, w = model_of("K16c"), windows((H,))[float(H)]
    raw, ctl = w.inputs.raw_z, w.inputs.controls
    with torch.no_grad():
        start = model.prepare_query(raw, GRID)
        original = type(model).prepare_query

        def reused(self, raw_z, grid):
            if "project_in" not in vars(self):
                return start
            y = self.project_in(raw_z)
            c = modal_analysis(y, start.spectrum.basis)
            c = torch.cat((c, y-modal_synthesis(c, start.spectrum.basis)), 1)
            return QueryContext(y, grid, start.spectrum, c, start.dynamics)
        monkeypatch.setattr(type(model), "prepare_query", reused)
        carry = src.carry_chain(model, raw, ctl, 4., 4, GRID)
        monkeypatch.setattr(type(model), "prepare_query", original)
        frozen = src.frozen_chain(model, raw, ctl, 4., 4, GRID)
    for a, b in zip(carry, frozen):
        assert (a-b).norm()/b.norm() < 1e-4      # 逐段累加读出，float32 舍入（小模型输出到 1e5 量级）


def test_trajectory_values_keys_pojepa_and_baseline():
    times, blocks = (8., 12., H), (4., 2.)
    ws = windows(times)
    model = model_of("K16c")
    values = src.trajectory_values(model, ws, config(), times, blocks, segments(times, blocks))
    assert tuple(values) == src.value_names(times, blocks, True)
    assert all(values[k] < 1e-5 for k in values if k.startswith("frozen_gap"))
    for b, t in src.plan(times, blocks)[1]:
        assert abs(values[f"frozen:b={b:g}:T={t:g}"]-values[f"direct:T={t:g}"]) < 1e-4
    # 和 d4 的距离一致
    with torch.no_grad():
        direct = d4.direct_prediction(model, ws[12.])[0]
    assert values["direct:T=12"] == d4._jepa(direct, ws[12.].target.raw_z, config())
    # 基线（ActionToy 不是 POJEPA）：只有 direct 和 raw
    toy_ws = windows(times, dim=1408, side=16)
    toy = ActionToy()
    tv = src.trajectory_values(toy, toy_ws, config(), times, blocks, segments(times, blocks, dim=1408, side=16))
    assert tuple(tv) == src.value_names(times, blocks, False)
    assert not any(k.startswith(("carry", "frozen")) or ":carry" in k for k in tv)
    full = toy_ws[H].inputs
    rolled = d4.rollout(toy, full.raw_z, d4.pieces(full.controls, (12., 4.))[0], (4.,)*3, full.grid)
    assert tv["raw:b=4:T=12"] == d4._jepa(rolled, toy_ws[12.].target.raw_z, config())


@pytest.mark.parametrize("kind", ["K16", "K16c"])
def test_carry_second_segment_by_hand(kind):
    """第二段按定义手算：起点状态 = 传来的 Y 在新谱下的投影（截断模型会丢一部分），读出差用这一段自己的起点场。"""
    model, w = model_of(kind), windows((H,))[float(H)]
    raw, ctl = w.inputs.raw_z, w.inputs.controls
    p1, p2, _ = d4.pieces(ctl, (4., 4., H-8.))
    with torch.no_grad():
        q1 = model.prepare_query(raw, GRID)
        y1 = model.synthesize(model.dynamics.integrate_segments(q1.initial_coefficients, p1, q1.dynamics,
                                                                duration=src._cycles(4.), config=model.integrator).final, q1)
        z1 = raw+(model.project_out(y1)-model.project_out(model.synthesize(q1.initial_coefficients, q1)))
        q2, start2 = _carried_start(model, z1, y1)
        y2 = model.synthesize(model.dynamics.integrate_segments(q2.initial_coefficients, p2, q2.dynamics,
                                                                duration=src._cycles(4.), config=model.integrator).final, q2)
        z2 = z1+(model.project_out(y2)-model.project_out(start2))
        outs = src.carry_chain(model, raw, ctl, 4., 4, GRID)
    assert torch.equal(outs[0], z1) and torch.equal(outs[1], z2)


def test_evaluate_end_to_end_on_a_long_cache(tmp_path_factory, monkeypatch):
    """假编码器的长时程缓存（horizon=64，测试 ID 36–39）：窗口读取（含 T=12 这种不是 8 的倍数的时长）、逐条取值、
    均值、模型状态不被改、训练标志恢复；读窗口和 runtime.long_rollout.load_window 在两者都允许的时长上逐位相同。"""
    import numpy as np
    from po_jepa.runtime import long_rollout
    import test_s25c_long_horizon as s25c
    root = tmp_path_factory.mktemp("segcheck")
    r = s25c._encode(root/"long", "horizon=64")
    assert r.returncode == 0, r.stderr
    _as_real(monkeypatch)
    long = root/"long"
    times, blocks = (8., 12., 16.), (4., 2.)
    model, cfg = ActionToy(), config()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rows, means = src.evaluate(model, long, cfg, 64, times, blocks, torch.device("cpu"))
    assert [row["trajectory_id"] for row in rows] == [36, 37, 38, 39] and model.training
    assert tuple(means) == src.value_names(times, blocks, False)
    raw = np.load(long/"0039"/"raw_z.npy").astype(np.float32)
    w12 = src.load_window(long, 39, 12., "cpu", 64, times)
    assert torch.equal(w12.inputs.raw_z, torch.from_numpy(raw[:1])) and torch.equal(w12.target.raw_z, torch.from_numpy(raw[12:13]))
    w16 = src.load_window(long, 39, 16., "cpu", 64, times)
    ref = long_rollout.load_window(long, 39, 16., "cpu", 64)
    assert torch.equal(w16.inputs.raw_z, ref.inputs.raw_z) and torch.equal(w16.target.raw_z, ref.target.raw_z)
    assert torch.equal(w16.inputs.controls.u_values, ref.inputs.controls.u_values)
    assert rows[-1]["values"]["direct:T=12"] == d4._jepa(d4.direct_prediction(model, w12)[0], w12.target.raw_z, cfg)
    assert means["raw:b=4:T=16"] == pytest.approx(sum(row["values"]["raw:b=4:T=16"] for row in rows)/4, rel=1e-12)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    with pytest.raises(ValueError):
        src.load_window(long, 39, 20., "cpu", 64, times)          # 不在 --times 里的时长
    with pytest.raises(ValueError):
        src.load_window(long, 35, 12., "cpu", 64, times)          # 不是测试轨迹


def _as_real(monkeypatch):
    """同 test_s25c_long_horizon.real：只在内存里把假编码器的 manifest 当成真实编码器读。"""
    import copy
    original_long = long_cache.check_manifest

    def as_real_long(path, m, sha, spec):
        m = copy.deepcopy(m); g = m["generation"]
        g.update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=cache.CHECKPOINT_SHA,
                 encoder_load_report=dict(sha256=cache.CHECKPOINT_SHA, encoder_key="target_encoder", strict=True,
                                          missing_keys=[], unexpected_keys=[]))
        return original_long(path, m, sha, spec)
    monkeypatch.setattr(long_cache, "check_manifest", as_real_long)
    monkeypatch.setattr(cache, "_VERIFIED_CACHE", {})
    monkeypatch.setattr(long_cache, "_VERIFIED", {})


# ---------- carryz：只传状态，上下文仍按 P_in(Ẑ) 算（另一线程建议的 e2） ----------

@pytest.mark.parametrize("kind", ["K16", "K16c"])
def test_carryz_by_hand(kind):
    model, w = model_of(kind), windows((H,))[float(H)]
    raw, ctl = w.inputs.raw_z, w.inputs.controls
    p1, p2, _ = d4.pieces(ctl, (4., 4., H-8.))
    from po_jepa.spectral import modal_analysis, modal_synthesis
    with torch.no_grad():
        outs = src.carry_chain(model, raw, ctl, 4., 4, GRID, context="decoded")
        q1 = model.prepare_query(raw, GRID)
        y1 = model.synthesize(model.dynamics.integrate_segments(q1.initial_coefficients, p1, q1.dynamics,
                                                                duration=src._cycles(4.), config=model.integrator).final, q1)
        z1 = raw+(model.project_out(y1)-model.project_out(model.synthesize(q1.initial_coefficients, q1)))
        q2 = model.prepare_query(z1, GRID)                 # 上下文、图谱照 raw 重启的算法（读 P_in(Ẑ)）
        c = modal_analysis(y1, q2.spectrum.basis)
        if kind == "K16c":
            c = torch.cat((c, y1-modal_synthesis(c, q2.spectrum.basis)), 1)
        y2 = model.synthesize(model.dynamics.integrate_segments(c, p2, q2.dynamics, duration=src._cycles(4.),
                                                                config=model.integrator).final, q2)
        z2 = z1+(model.project_out(y2)-model.project_out(model.synthesize(c, q2)))
        assert torch.equal(outs[0], z1) and torch.equal(outs[1], z2)
        assert torch.equal(q2.projected, model.p_in(z1))
        if kind == "K16c":                                  # 补空间：起点场就是传来的 Y
            assert (model.synthesize(c, q2)-y1).norm()/y1.norm() < 1e-5
        carry = src.carry_chain(model, raw, ctl, 4., 4, GRID)
        rawc = src.raw_chain(model, raw, ctl, 4., 4, GRID)
    for other in (carry[-1], rawc[-1]):
        assert (outs[-1]-other).norm()/other.norm() > 1e-4


def test_carry_context_argument_checked():
    model, w = model_of("K16"), windows((H,))[float(H)]
    with pytest.raises(ValueError):
        src.carry_chain(model, w.inputs.raw_z, w.inputs.controls, 4., 4, GRID, context="other")


def test_trajectory_values_use_the_right_chain_per_key():
    times, blocks = (8., H), (4.,)
    ws, model, cfg = windows(times), model_of("K16c"), config()
    values = src.trajectory_values(model, ws, cfg, times, blocks, segments(times, blocks))
    full = ws[H].inputs
    with torch.no_grad():
        for key, kwargs, fn in (("carry", {}, src.carry_chain), ("carryz", dict(context="decoded"), src.carry_chain),
                                ("raw", {}, src.raw_chain), ("frozen", {}, src.frozen_chain)):
            out = fn(model, full.raw_z, full.controls, 4., 4, GRID, **kwargs)
            for t in times:
                assert values[f"{key}:b=4:T={t:g}"] == d4._jepa(out[int(t/4)-1], ws[t].target.raw_z, cfg)


def test_evaluation_sources_are_the_current_files():
    """Codex SRC1 P2-2：报告记本次执行的评测代码摘要（和检查点里训练时的源码摘要分开）。"""
    import hashlib
    got = src.evaluation_sources()
    assert tuple(got) == src.EVALUATION_SOURCES and "tools/segment_restart_check.py" in got and "MANIFEST.json" in got
    for name, sha in got.items():
        assert sha == hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    import inspect
    assert "evaluation_source_sha256=evaluation_sources()" in inspect.getsource(src.main)


# ---------- 理论范数下的误差、和直接预测的差距、单段误差 η（统一方案 S-b/S-c 和稿子分解要的量） ----------

def _theory(a, b, z0):
    """手算：||a-b||_F / (sqrt(N E) s)，s^2 = Z_0 在 (N, E) 上的总体方差。"""
    a, b, z0 = a.double(), b.double(), z0.double()
    s = (z0-z0.mean()).square().mean().sqrt()
    return float((a-b).norm()/math.sqrt(a[0].numel())/s)


def test_segment_starts():
    assert src.segment_starts((8., 12., 16.), (8., 4.)) == {(8., 1): 0, (8., 2): 8, (4., 1): 0, (4., 2): 4, (4., 3): 8, (4., 4): 12}


def test_theory_distance_by_hand_and_shape_check():
    g = torch.Generator().manual_seed(5)
    a, b, z0 = (torch.randn(1, 6, 4, generator=g) for _ in range(3))
    from po_jepa import losses
    got = src.theory_distance(a, b, float(losses.input_scale(z0)[0]))
    assert got == pytest.approx(_theory(a, b, z0), rel=1e-12)
    assert src.theory_distance(3*a, 3*b, 9*float(losses.input_scale(z0)[0])) == pytest.approx(got, rel=1e-6)
    with pytest.raises(ValueError):
        src.theory_distance(a[0], b[0], 1.)


@pytest.mark.parametrize("kind", ["K16", "K16c", "toy"])
def test_theory_gap_and_eta_by_hand(kind):
    times, blocks = (8., 12., H), (8., 4.)
    if kind == "toy":
        model, ws, segs = ActionToy(), windows(times, dim=1408, side=16), segments(times, blocks, dim=1408, side=16)
    else:
        model, ws, segs = model_of(kind), windows(times), segments(times, blocks)
    cfg = config()
    values = src.trajectory_values(model, ws, cfg, times, blocks, segs)
    assert tuple(values) == src.value_names(times, blocks, kind != "toy")
    full = ws[H].inputs
    z0 = full.raw_z
    modes = ("raw",) if kind == "toy" else ("raw", "carry", "carryz")
    with torch.no_grad():
        direct = {t: d4.direct_prediction(model, ws[t])[0] for t in times}
        for t in times:
            assert values[f"theory:direct:T={t:g}"] == pytest.approx(_theory(direct[t], ws[t].target.raw_z, z0), rel=1e-9)
        for b, t in src.plan(times, blocks)[1]:
            for mode in modes:
                fn = src.raw_chain if mode == "raw" else src.carry_chain
                kw = dict(context="decoded") if mode == "carryz" else {}
                out = fn(model, full.raw_z, full.controls, b, int(H/b), GRID if kind != "toy" else full.grid, **kw)[int(t/b)-1]
                err = values[f"theory:{mode}:b={b:g}:T={t:g}"]
                gap = values[f"gap:{mode}:b={b:g}:T={t:g}"]
                assert err == pytest.approx(_theory(out, ws[t].target.raw_z, z0), rel=1e-9)
                assert gap == pytest.approx(_theory(out, direct[t], z0), rel=1e-9)
                assert values[f"theory:direct:T={t:g}"] <= gap+err+1e-12        # 三角不等式，逐窗口
        for (b, i), w in segs.items():
            assert float(w.inputs.observed_time_seconds[0]) == (i-1)*b*.25
            pred = d4.direct_prediction(model, w)[0]
            assert values[f"eta:b={b:g}:i={i}"] == pytest.approx(_theory(pred, w.target.raw_z, z0), rel=1e-9)
    assert torch.equal(segs[(4., 3)].inputs.raw_z, ws[8.].target.raw_z)     # 第 3 段（b=4）从真值 z*(8) 起步
    # 第一段从同一个真值起点出发，和 theory:direct:T=b 是同一个数
    assert values["eta:b=8:i=1"] == values["theory:direct:T=8"]
    # η 的 s 用整条轨迹的起点，不是这一段的起点
    seg = segs[(4., 3)]
    with torch.no_grad():
        pred = d4.direct_prediction(model, seg)[0]
    assert values["eta:b=4:i=3"] != pytest.approx(_theory(pred, seg.target.raw_z, seg.inputs.raw_z), rel=1e-6)


def test_segments_must_match_the_plan():
    times, blocks = (8., H), (4.,)
    segs = segments(times, blocks)
    segs.pop((4., 4))
    with pytest.raises(ValueError):
        src.trajectory_values(model_of("K16"), windows(times), config(), times, blocks, segs)


def test_segment_windows_true_start_on_a_long_cache(tmp_path_factory, monkeypatch):
    import numpy as np
    import test_s25c_long_horizon as s25c
    root = tmp_path_factory.mktemp("segstart")
    r = s25c._encode(root/"long", "horizon=64")
    assert r.returncode == 0, r.stderr
    _as_real(monkeypatch)
    long = root/"long"
    raw = np.load(long/"0038"/"raw_z.npy").astype(np.float32)
    w = src.load_window(long, 38, 4., "cpu", 64, (4., 8., 16.), start=8)
    assert torch.equal(w.inputs.raw_z, torch.from_numpy(raw[8:9])) and torch.equal(w.target.raw_z, torch.from_numpy(raw[12:13]))
    full = src.load_window(long, 38, 16., "cpu", 64, (4., 8., 16.))
    piece = d4.pieces(full.inputs.controls, (8., 4., 4.))[1]
    assert torch.allclose(w.inputs.controls.u_values, piece.u_values)
    with pytest.raises(ValueError):
        src.load_window(long, 38, 4., "cpu", 64, (4., 8.), start=-1)
    with pytest.raises(ValueError):
        src.load_window(long, 38, 4., "cpu", 64, (4., 8.), start=61)          # 超出缓存的最后一帧
    times, blocks = (8., 16.), (8., 4.)
    rows, means = src.evaluate(ActionToy(), long, config(), 64, times, blocks, torch.device("cpu"), limit=2)
    assert tuple(means) == src.value_names(times, blocks, False) and len(rows) == 2
    w2 = src.load_window(long, 37, 4., "cpu", 64, (4., 8., 16.), start=4)
    z0 = src.load_window(long, 37, 16., "cpu", 64, (4., 8., 16.)).inputs.raw_z
    with torch.no_grad():
        pred = d4.direct_prediction(ActionToy(), w2)[0]
    assert rows[1]["values"]["eta:b=4:i=2"] == pytest.approx(_theory(pred, w2.target.raw_z, z0), rel=1e-9)
    spread = src.quantiles(rows, src.value_names(times, blocks, False))
    v = sorted(r["values"]["eta:b=4:i=2"] for r in rows)
    assert spread["eta:b=4:i=2"]["median"] == pytest.approx((v[0]+v[1])/2) and spread["eta:b=4:i=2"]["p90"] == pytest.approx(v[0]+.9*(v[1]-v[0]))


def test_quantiles():
    rows = [dict(values=dict(a=float(v))) for v in (5, 1, 3, 2, 4)]
    q = src.quantiles(rows, ("a",))
    assert q == dict(a=dict(median=3., p90=pytest.approx(4.6)))
    assert src.quantiles([], ("a",)) == {}


@pytest.mark.parametrize("kind", ["K16", "K16c"])
def test_restart_state_ratio_by_hand(kind):
    """统一方案 UP1 第 3 点：raw 重启读回的状态和潜在终态之差，相对这一段状态走过的距离。"""
    times, blocks = (8., H), (8., 4.)
    model, ws = model_of(kind), windows(times)
    values = src.trajectory_values(model, ws, config(), times, blocks, segments(times, blocks))
    full = ws[H].inputs
    for b in (8., 4.):
        piece = d4.pieces(full.controls, (b,))[0]
        with torch.no_grad():
            q = model.prepare_query(full.raw_z, GRID)
            y0 = model.synthesize(q.initial_coefficients, q)
            y = model.synthesize(model.dynamics.integrate_segments(q.initial_coefficients, piece, q.dynamics,
                                                                   duration=src._cycles(b), config=model.integrator).final, q)
            z1 = src.raw_chain(model, full.raw_z, full.controls, b, 2, GRID)[0]       # raw 链第一段的输出
            x1 = model.project_in(z1)
        want = float((x1-y).double().norm()/(y-y0).double().norm())
        assert values[f"restart_state:b={b:g}"] == pytest.approx(want, rel=1e-5)
        assert values[f"restart_state:b={b:g}"] > 1e-3        # 随机权重下 P_in 不是读出的逆
    # 小模型 E=32 < 64，W_in W_out 不可能是恒等，所以这里不核“互逆时为 0”；互逆实现合入后在它自己的测试里核。


def test_restart_state_ratio_floor_when_state_does_not_move():
    """SRC2 P3：Y_tau = Y_0 时分母取下限 1e-30（比值无定义）：读回也等于 Y_tau 时是 0，否则约 1e30 倍分子。"""
    from types import SimpleNamespace
    w = windows((8.,))[8.]
    raw, ctl = w.inputs.raw_z, w.inputs.controls

    def fake(offset):
        y0 = torch.ones(1, 4, 3)
        query = SimpleNamespace(initial_coefficients=y0, dynamics=None)
        dynamics = SimpleNamespace(integrate_segments=lambda c, piece, d, duration, config: SimpleNamespace(final=c))
        return SimpleNamespace(prepare_query=lambda z, grid: query, dynamics=dynamics, integrator=None,
                               synthesize=lambda state, q: state, project_out=lambda y: torch.zeros_like(raw),
                               project_in=lambda z: y0+offset, readout="residual",
                               read_out=lambda z, start, end, q, duration: z+torch.zeros_like(raw))   # PAINT：残差读出走 read_out
    assert src.restart_state_ratio(fake(0.), raw, ctl, 8., GRID) == 0.
    assert src.restart_state_ratio(fake(.5), raw, ctl, 8., GRID) == pytest.approx(.5*math.sqrt(12)*1e30, rel=1e-6)


@pytest.mark.parametrize("kind", ["K16", "K16c"])
def test_short_times_add_keys_without_changing_existing_values(kind):
    """2026-12-01（图 4(a) 的短时长段）：G16 加 --times 1,2,4 只多出新键（direct、theory:direct 和 T = 2、4 上 b = 1、2 的
    raw/carry/carryz/frozen/gap），原有的键和数值逐位不变（链和 η 的段由 blocks 和最大时长决定，不受短时长影响）。"""
    blocks = (8., 4., 2., 1.)
    model = model_of(kind)
    old_times, new_times = (8., 16.), (1., 2., 4., 8., 16.)
    old = src.trajectory_values(model, windows(old_times), config(), old_times, blocks, segments(old_times, blocks))
    new = src.trajectory_values(model, windows(new_times), config(), new_times, blocks, segments(new_times, blocks))
    assert tuple(new) == src.value_names(new_times, blocks, True)
    assert set(old) < set(new)
    for k, v in old.items():
        assert new[k] == v, k
    added = set(new)-set(old)
    for t in (1, 2, 4):
        assert f"direct:T={t}" in added and f"theory:direct:T={t}" in added
    assert {"raw:b=1:T=2", "raw:b=2:T=4", "raw:b=1:T=4", "gap:carry:b=2:T=4"} <= added
    assert not any(k.startswith(("eta:", "restart_state:")) for k in added)
    assert "raw:b=4:T=4" not in new        # T/b >= 2 才报

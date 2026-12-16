"""SSTR（2026-12-15，docs/segments/SSTR.md）：空间一致性改为结构保证的开关 --space-structure（off / inv / nyq / inv-nyq）。

inv：训练里的空间项换成尺度不变形式
    L_inv = mean(δ²) / (mean(a²) + mean(b²) + ε_inv)，δ = RΦ_h(Z) − Φ_H(RZ)，a = RΦ_h(Z) − RZ，b = Φ_H(RZ) − RZ，
    ε_inv = 1e-3 × median_B mean((RZ* − RZ)²)（停梯度）；均值沿 (N_target, E)。整体缩放运动 α 时 L(α) = α²N/(α²D + ε)。
nyq：画图部分的位置傅里叶特征按网格去混叠，f > n/2 的通道置 0；16×16 不屏蔽（前向逐位不变），8×8、12×12 屏蔽 f = 8。

关时：变体 dict、协议、标定文件名、损失快照、模型快照、损失和前向都和以前逐位相同。
"""
from dataclasses import replace
import json
import math
import os

import pytest
import torch

from po_jepa import losses
from po_jepa.geometry import apply_spatial_transfer, build_spatial_transfer, regular_grid
from po_jepa.model import PAINTER_SPEC, POSITION_BANDS, Painter, position_features
from po_jepa.runtime import checks, training, workflow

import test_inv_readout_inverse as inv
from test_inv_readout_inverse import ENVS, GRID, TOOLS, durations, load_module, make_controls, make_z
from test_scale import E_WIDE, SMALL_PAINTER, make_wide, perturb_wide
from test_s28b_dyadic_zero_init import config, make_batch, make_model
from test_cnorm_switches import LADDER, MAIN, _run_py, tree, write_cal  # noqa: F401  (fixture)


@pytest.fixture
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def wide_e(monkeypatch):
    monkeypatch.setattr(inv, "E", E_WIDE)


def field(b, n=16, e=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, n, e, generator=g).float()


def spatial(alpha=1., *, b=4, seed=0, energy=None):
    """合成的 SpatialPredictions：restricted = RZ + α·a，coarse = RZ + α·b，difference = restricted − coarse。"""
    start, fine, coarse = field(b, seed=seed), field(b, seed=seed+1), field(b, seed=seed+2)
    restricted, predicted = start+alpha*fine, start+alpha*coarse
    reference = (torch.linspace(.5, 2., b, dtype=torch.float64) if energy is None else energy)
    return losses.SpatialPredictions(restricted, predicted, restricted-predicted, torch.linspace(1., 8., b, dtype=torch.float64),
                                     regular_grid(4, 4), torch.ones(b, dtype=torch.float64), start, reference)


def reference_loss(p):
    """独立按定义重算（逐样本 Python 循环、float64；δ 在这里按 float64 的 r − c 算，实现用保存的 float32 difference，差 ~1e-8）。"""
    energy = sorted(float(v) for v in p.reference_energy)
    mid = len(energy)//2
    median = energy[mid] if len(energy) % 2 else (energy[mid-1]+energy[mid])/2
    eps = 1e-3*median
    values = []
    for i in range(p.difference.shape[0]):
        r, c, s = (t[i].double() for t in (p.restricted_prediction, p.coarse_prediction, p.coarse_start))
        n = float(((r-c)**2).mean())
        d = float(((r-s)**2).mean())+float(((c-s)**2).mean())+eps
        values.append(n/d)
    return values


INV = dict(space_consistency_form="invariant")


# ---------- 1. 尺度不变空间项：公式、缩放不变、梯度 ----------

def test_invariant_matches_the_definition():
    for b in (4, 5):                                                                        # 偶数、奇数个样本的中位数
        p = spatial(b=b, seed=b)
        got = losses.spatial_consistency_loss(p, config=config(**INV))
        assert got.per_sample.dtype == torch.float64 and got.mean.dtype == torch.float64
        assert got.per_sample.tolist() == pytest.approx(reference_loss(p), rel=1e-6)
        assert got.mean.item() == pytest.approx(sum(reference_loss(p))/b, rel=1e-6)
        assert float(losses.spatial_invariant_epsilon(p.reference_energy)) == pytest.approx(
            1e-3*float(torch.tensor(sorted(p.reference_energy.tolist())).median() if b % 2 else
                       (sorted(p.reference_energy.tolist())[b//2-1]+sorted(p.reference_energy.tolist())[b//2])/2), rel=1e-12)
        assert bool((got.per_sample >= 0).all()) and bool((got.per_sample <= 2+1e-6).all())


def test_squared_form_is_the_default_and_unchanged():
    p = spatial()
    plain = losses.SpatialPredictions(*[getattr(p, f) for f in ("restricted_prediction", "coarse_prediction", "difference", "duration",
                                                                "target_grid", "input_scale")])
    default = losses.spatial_consistency_loss(plain, config=config())
    explicit = losses.spatial_consistency_loss(p, config=config(space_consistency_form="squared"))
    assert torch.equal(default.per_sample, explicit.per_sample)                             # 多存的两个字段不影响 squared
    assert losses.LossConfig.__dataclass_fields__["space_consistency_form"].default == "squared"


def test_scaling_the_motion_leaves_the_invariant_term_unchanged():
    """L(α) = α²N/(α²D + ε)：α ∈ [0.1, 10] 时和 α = 1 只差 ε/D 量级；squared 形式按 α² 变（命题 2 收缩的来源）。"""
    base = losses.spatial_consistency_loss(spatial(1.), config=config(**INV)).per_sample
    squared = losses.spatial_consistency_loss(spatial(1.), config=config()).per_sample
    for alpha in (.1, .5, 2., 10.):
        p = spatial(alpha)
        got = losses.spatial_consistency_loss(p, config=config(**INV)).per_sample
        assert torch.allclose(got, base, rtol=2e-3*max(1., alpha**-2), atol=0)
        assert got.tolist() == pytest.approx(reference_loss(p), rel=1e-6)
        assert losses.spatial_consistency_loss(p, config=config()).per_sample.tolist() == pytest.approx(
            (alpha**2*squared).tolist(), rel=1e-4)


def test_gradient_along_the_scaling_direction_vanishes():
    """d/dα L_inv 在 α = 1 处 = 2Nε/(D + ε)²（解析），相对 L 只有 2ε/D；squared 形式是 2L。"""
    alpha = torch.tensor(1., dtype=torch.float64, requires_grad=True)
    start, fine, coarse = (field(4, seed=s).double() for s in (0, 1, 2))
    a, b = alpha*fine, alpha*coarse
    n = ((a-b)**2).mean(dim=(1, 2))
    d = (a**2).mean(dim=(1, 2))+(b**2).mean(dim=(1, 2))
    eps = 1e-3*torch.quantile(torch.linspace(.5, 2., 4, dtype=torch.float64), .5)
    p = losses.SpatialPredictions((start+a).float(), (start+b).float(), (start+a).float()-(start+b).float(),
                                  torch.ones(4, dtype=torch.float64), regular_grid(4, 4), torch.ones(4, dtype=torch.float64),
                                  start.float(), torch.linspace(.5, 2., 4, dtype=torch.float64))
    # 走损失函数本身的梯度（float32 字段要叶子张量）：把 α 乘进 float32 字段
    alpha32 = torch.tensor(1., requires_grad=True)
    p32 = replace(p, restricted_prediction=p.coarse_start+alpha32*fine.float(), coarse_prediction=p.coarse_start+alpha32*coarse.float())
    p32 = replace(p32, difference=p32.restricted_prediction-p32.coarse_prediction)
    value = losses.spatial_consistency_loss(p32, config=config(**INV)).mean
    grad, = torch.autograd.grad(value, alpha32, retain_graph=True)
    grad, value = grad.detach(), value.detach()
    expected = (2*n*eps/(d+eps)**2).mean()
    assert float(grad) == pytest.approx(float(expected), rel=1e-3, abs=1e-9)
    assert abs(float(grad)) < 1e-2*float(value)                                             # 相对损失可以忽略
    squared = losses.spatial_consistency_loss(p32, config=config()).mean
    sq_grad, = torch.autograd.grad(squared, alpha32)
    sq_grad, squared = sq_grad.detach(), squared.detach()
    assert float(sq_grad) == pytest.approx(2*float(squared), rel=1e-4)                       # squared：沿缩放方向往 0 拉


def test_metric_does_not_enter_the_ratio():
    p = spatial()
    raw_sum = losses.spatial_consistency_loss(p, config=config(consistency_metric="raw_sum", **INV)).per_sample
    scaled = losses.spatial_consistency_loss(replace(p, input_scale=torch.full((4,), 7., dtype=torch.float64)),
                                             config=config(**INV)).per_sample
    assert torch.equal(raw_sum, losses.spatial_consistency_loss(p, config=config(**INV)).per_sample) and torch.equal(raw_sum, scaled)


def test_config_validation():
    for bad in ("Invariant", "scale", True, None):
        with pytest.raises(ValueError, match="space_consistency_form"):
            config(space_consistency_form=bad)
    with pytest.raises(ValueError, match="raw differences"):
        config(consistency_metric="ln_mean", **INV)
    with pytest.raises(ValueError, match="balanced"):
        config(consistency_normalization="balanced", **INV)
    config(consistency_normalization="balanced")                                            # squared 时照旧可开
    loss = dict(checks.load_protocol()["loss"])
    assert "space_consistency_form" not in loss                                             # 默认协议里没有这个键
    assert losses.loss_config_from_protocol(loss).space_consistency_form == "squared"
    assert "space_consistency_form" in losses.OPTIONAL_PROTOCOL_LOSS_FIELDS


def test_invariant_needs_the_reference_and_nonzero_true_change():
    p = spatial()
    with pytest.raises(ValueError, match="raw_target"):
        losses.spatial_consistency_loss(replace(p, coarse_start=None), config=config(**INV))
    with pytest.raises(ValueError, match="raw_target"):
        losses.spatial_consistency_loss(replace(p, reference_energy=None), config=config(**INV))
    with pytest.raises(ValueError, match="positive batch median"):
        losses.spatial_consistency_loss(replace(p, reference_energy=torch.zeros(4, dtype=torch.float64)), config=config(**INV))
    # Codex SSTR1 F2：契约是“批中位数为正”，不是“批里有变化”：过半样本为 0 也拒绝；恰好一半为 0、单样本为正都收
    mixed = torch.tensor([0., 0., 0., 1.], dtype=torch.float64)
    with pytest.raises(ValueError, match="positive batch median"):
        losses.spatial_invariant_epsilon(mixed)
    half = torch.tensor([0., 0., 1., 1.], dtype=torch.float64)
    assert losses.spatial_invariant_epsilon(half).item() == pytest.approx(losses.SPACE_INVARIANT_EPSILON_FRACTION*.5)
    assert losses.spatial_invariant_epsilon(torch.tensor([2.], dtype=torch.float64)).item() == pytest.approx(2e-3)
    with pytest.raises(ValueError, match="positive batch median"):
        losses.spatial_invariant_epsilon(torch.zeros(1, dtype=torch.float64))
    with pytest.raises(ValueError):
        losses.spatial_invariant_epsilon(torch.ones(4, dtype=torch.float64, requires_grad=True))
    with pytest.raises(ValueError):
        losses.spatial_consistency_loss(replace(p, coarse_start=p.coarse_start[:, :8]), config=config(**INV))


def test_spatial_predictions_reference_fields(one_thread):
    model, batch = make_model(), make_batch([1., 2., 4., 8.])
    model.eval()
    with torch.no_grad():
        plain = losses.spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer)
        full = losses.spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer, raw_target=batch.raw_target)
    for name in ("restricted_prediction", "coarse_prediction", "difference", "input_scale"):
        assert torch.equal(getattr(plain, name), getattr(full, name))                       # 两次 Φ 逐位不变
    assert plain.coarse_start is None and plain.reference_energy is None
    assert torch.equal(full.coarse_start, apply_spatial_transfer(batch.raw_z, batch.transfer))
    change = apply_spatial_transfer(batch.raw_target, batch.transfer).double()-apply_spatial_transfer(batch.raw_z, batch.transfer).double()
    assert torch.allclose(full.reference_energy, change.square().mean(dim=(1, 2)), rtol=1e-12, atol=0)
    assert full.reference_energy.dtype == torch.float64 and not full.reference_energy.requires_grad
    with pytest.raises(ValueError, match="raw_target"):
        losses.spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer, raw_target=batch.raw_target[:2])


# ---------- 2. 训练：快照、梯度、标定 ----------

def _step(cfg, seed=1703):
    model, batch = make_model(seed=seed), make_batch([1., 2., 4., 8.])
    model.train()
    optimizer = training.make_optimizer(model)
    result = training.train_step(model, optimizer, batch, loss_config=cfg, completed_steps=0, condition="full")
    return result.loss_values, torch.cat([p.detach().flatten() for p in model.parameters()])


def test_train_step_squared_is_the_default_and_invariant_changes_only_the_space_term(one_thread):
    a, pa = _step(config())
    b, pb = _step(config(space_consistency_form="squared"))
    assert a == b and torch.equal(pa, pb)                                                   # 显式写 squared 和默认逐位相同
    c, pc = _step(config(**INV))
    assert c["jepa"] == a["jepa"] and c["time"] == a["time"]                                # JEPA、时间项不受影响
    assert c["space"] != a["space"] and not torch.equal(pa, pc)
    # 值按定义：用同一模型、同一批手算
    model, batch = make_model(), make_batch([1., 2., 4., 8.])
    model.train()
    p = losses.spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer, raw_target=batch.raw_target)
    assert c["space"] == pytest.approx(sum(reference_loss(p))/4, rel=1e-9)


def test_calibration_gradients_follow_the_form(one_thread):
    model, batch = make_model(), make_batch([1., 2., 4., 8.])
    squared = training.consistency_gradient_norms(model, batch, loss_config=config(), step=0)
    invariant = training.consistency_gradient_norms(model, batch, loss_config=config(**INV), step=0)
    for key in ("jepa", "grad_jepa", "time", "grad_time"):
        assert invariant[key] == squared[key]
    assert invariant["grad_space"] != squared["grad_space"] and invariant["space"] != squared["space"]


def test_snapshot_carries_invariant_only_when_on():
    assert "space_consistency_form" not in training._loss_config(config(), "full")
    assert training._loss_config(config(**INV), "full")["space_consistency_form"] == "invariant"
    assert training._loss_config(config(time_weight=0., space_weight=0., **INV), "no_consistency")["space_consistency_form"] == "invariant"
    for label, weights in (("space_only", (0., .25)), ("time_only", (.5, 0.)), ("rollout_sup", (.5, .25))):
        with pytest.raises(ValueError, match="scale-invariant spatial"):
            training._loss_config(config(time_weight=weights[0], space_weight=weights[1], **INV), label)


# ---------- 3. 位置特征去混叠 ----------

def channels(features, f_index):
    """position_features 的列：[x, y] 后每个频率 [sin x, sin y, cos x, cos y]。"""
    start = 2+4*f_index
    return features[:, start:start+4]


def test_position_features_band():
    freqs = PAINTER_SPEC["frequencies"]
    assert freqs == (1, 2, 4, 8) and POSITION_BANDS == ("nyquist",)
    g16, g12, g8 = regular_grid(16, 16), regular_grid(12, 12), regular_grid(8, 8)
    assert torch.equal(position_features(g16.coords, freqs, (16, 16)), position_features(g16.coords, freqs))   # 16×16 逐位不变
    for grid, masked in ((g12, {8}), (g8, {8})):
        plain, banded = position_features(grid.coords, freqs), position_features(grid.coords, freqs, (grid.width, grid.height))
        for i, f in enumerate(freqs):
            if f in masked:
                assert torch.equal(channels(banded, i), torch.zeros_like(channels(banded, i)))
            else:
                assert torch.equal(channels(banded, i), channels(plain, i))
        assert torch.equal(banded[:, :2], plain[:, :2])
    # 原来的混叠（这就是要修的缺陷）：8×8 上 f = 8 是常数 sin 0、cos −1；12×12 上 f = 8 的 sin 等于 f = 4 的 sin、cos 反号
    plain8, plain12 = position_features(g8.coords, freqs), position_features(g12.coords, freqs)
    assert torch.allclose(channels(plain8, 3)[:, :2], torch.zeros(64, 2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(channels(plain8, 3)[:, 2:], -torch.ones(64, 2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(channels(plain12, 3)[:, :2], channels(plain12, 2)[:, :2], atol=1e-12)
    assert torch.allclose(channels(plain12, 3)[:, 2:], -channels(plain12, 2)[:, 2:], atol=1e-12)
    # 非方形网格两轴分开：宽 16、高 8 只屏蔽 y 的 f = 8
    g = regular_grid(8, 16)
    banded = position_features(g.coords, freqs, (16, 8))
    assert banded[:, 2+4*3+1].abs().max() == 0 and banded[:, 2+4*3+3].abs().max() == 0       # sin y、cos y
    assert banded[:, 2+4*3].abs().max() > 0 and torch.equal(banded[:, 2+4*3+2], position_features(g.coords, freqs)[:, 2+4*3+2])


def test_band_commutes_with_block_pooling_up_to_the_sinc_factor():
    """16→8 块平均：细网格特征池化后 = 粗网格特征 × cos(πf/16)（两点平均的精确因子）；去混叠后 f = 8 两边都是 0。
    不去混叠时 8×8 的 f = 8 cos 是 −1，池化后的细网格是 0：对不上（这是原来的跨网格错位）。"""
    freqs = PAINTER_SPEC["frequencies"]
    transfer = build_spatial_transfer(regular_grid(16, 16), target_height=8, target_width=8)
    fine = position_features(transfer.source.coords, freqs, (16, 16))
    pooled = apply_spatial_transfer(fine[None], transfer)[0]
    coarse = position_features(transfer.target.coords, freqs, (8, 8))
    factor = torch.tensor([1., 1.]+[math.cos(math.pi*f/16) for f in freqs for _ in range(4)], dtype=torch.float64)
    assert torch.allclose(pooled, coarse*factor, atol=1e-12)
    assert torch.allclose(channels(pooled, 3), torch.zeros(64, 4, dtype=torch.float64), atol=1e-12)   # 池化后 f = 8 为 0
    unbanded = position_features(transfer.target.coords, freqs)
    assert torch.allclose(channels(unbanded, 3)[:, 2:], -torch.ones(64, 2, dtype=torch.float64), atol=1e-12)   # 不去混叠：粗网格给 −1


def _paired(band):
    """同一组参数的两个 BE 小模型（画图部分规格只差 position_band 键）。"""
    off = perturb_wide(make_wide()).eval()
    on = make_wide(painter=dict(SMALL_PAINTER, position_band=band)).eval()
    on.load_state_dict(off.state_dict(), strict=True)
    return off, on


def test_painter_forward_is_unchanged_on_16_and_masked_on_coarser_grids(wide_e, one_thread):
    off, on = _paired("nyquist")
    assert on.painter.position_band == "nyquist" and off.painter.position_band is None
    assert sum(p.numel() for p in on.parameters()) == sum(p.numel() for p in off.parameters())
    controls, duration = make_controls([1., 2.], seed=1), durations(1., 2.)
    g16 = regular_grid(16, 16)
    z16 = make_z(2, h=16, seed=3)
    with torch.no_grad():
        assert torch.equal(on(z16, controls, duration, g16), off(z16, controls, duration, g16))
        z8 = make_z(2, seed=3)
        a, b = on(z8, controls, duration, GRID), off(z8, controls, duration, GRID)
    assert torch.isfinite(a).all() and not torch.equal(a, b)
    # 开着的模型在 8×8 上等于关着的模型喂去混叠后的位置特征
    original = off.painter.position_features
    off.painter.position_features = lambda grid: position_features(grid.coords, off.painter.frequencies, (grid.width, grid.height))
    try:
        with torch.no_grad():
            assert torch.equal(off(z8, controls, duration, GRID), a)
    finally:
        off.painter.position_features = original


def test_flow_painter_uses_the_band_too():
    spec = dict(SMALL_PAINTER, position_band="nyquist")
    for flow in (False, True):
        painter = Painter(32, 16, spec, flow=flow)
        assert torch.equal(painter.position_features(GRID), position_features(GRID.coords, spec["frequencies"], (8, 8)))
        wide = regular_grid(8, 16)                                                           # 宽 16、高 8：只屏蔽 y 轴的 f = 8
        assert torch.equal(painter.position_features(wide), position_features(wide.coords, spec["frequencies"], (16, 8)))
        assert painter.position_features(wide)[:, 2+4*3].abs().max() > 0                     # x 轴的 f = 8 留着
    with pytest.raises(ValueError, match="position_band"):
        Painter(32, 16, dict(SMALL_PAINTER, position_band="cutoff"))


def test_painter_snapshot(wide_e):
    off, on = _paired("nyquist")
    assert training._model_config(on)["projection"]["painter"]["position_band"] == "nyquist"
    assert "position_band" not in training._model_config(off)["projection"]["painter"]     # 默认不进快照
    assert training._model_config(on) != training._model_config(off)


# ---------- 4. 变体、协议、标定文件 ----------

def test_defaults_add_no_variant_keys(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    write_cal(tree, f"{LADDER}~s1m.yaml")
    base_variant, base = checks.v7_variant(), checks.load_protocol()
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "off")
    assert checks.v7_variant() == base_variant and checks.load_protocol() == base
    assert "space_consistency_form" not in base["loss"] and "position_band" not in base["model"]["painter"]
    assert checks.v7_calibration_path().name == f"{LADDER}~s1m.yaml"


@pytest.mark.parametrize("value,suffix", [("inv", "~sinv"), ("nyq", "~snyq"), ("inv-nyq", "~sinvnyq")])
@pytest.mark.parametrize("scale", ["base", "1m"])
def test_switch_enters_the_calibration_name_the_protocol_and_the_model(tree, monkeypatch, value, suffix, scale):
    ladder_name = LADDER+("" if scale == "base" else f"~s{scale}")
    if scale != "base":
        monkeypatch.setenv(checks.SCALE_ENV, scale)
    write_cal(tree, f"{ladder_name}.yaml")
    ladder = checks.load_protocol()
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, value)
    variant = checks.v7_variant()
    assert variant["space_structure"] == value and checks.space_structure_suffix(variant) == suffix
    assert checks.v7_calibration_path().name == f"{ladder_name}{suffix}.yaml"
    assert checks.load_protocol().get("v7_uncalibrated") is True                            # 阶梯的标定不被读到
    write_cal(tree, f"{ladder_name}{suffix}.yaml", time_weight=.2, space_weight=.3)
    protocol = checks.load_protocol()
    invariant, nyquist = checks.space_invariant(value), checks.space_nyquist(value)
    assert (protocol["loss"].get("space_consistency_form") == "invariant") == invariant
    assert (protocol["model"].get("painter", {}).get("position_band") == "nyquist") == nyquist
    assert losses.loss_config_from_protocol(protocol["loss"]).space_consistency_form == ("invariant" if invariant else "squared")

    def strip(c):
        model = dict(c["model"])
        if "painter" in model:
            painter = {k: v for k, v in model["painter"].items() if k != "position_band"}
            model = {**model, "painter": painter} if painter else {k: v for k, v in model.items() if k != "painter"}
        return {**c, "model": model, "loss": {k: v for k, v in c["loss"].items()
                                              if k not in ("time_weight", "space_weight", "space_consistency_form")}}
    assert strip(protocol) == strip(ladder)                                                 # 和阶梯只差这两个键和 λ
    model = checks.build_full_model(protocol, torch.device("cpu"))
    assert model.painter.position_band == ("nyquist" if nyquist else None)


def test_order_with_the_other_suffixes(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "inv-nyq")
    monkeypatch.setenv(checks.STRUCTURE_ENV, "lf")
    monkeypatch.setenv(checks.COMPLEMENT_EIGENVALUE_ENV, "unit")
    assert checks.v7_calibration_path().name == f"{LADDER}~s1m~perp1~lf~sinvnyq.yaml"
    write_cal(tree, f"{LADDER}~s1m~perp1~lf~sinvnyq.yaml", time_weight=0., space_weight=.3)
    protocol = checks.load_protocol()
    assert protocol["model"]["painter"]["position_band"] == "nyquist" and protocol["model"]["dynamics"]["lifted_flow"] == "on"
    model = checks.build_full_model(protocol, torch.device("cpu"))
    assert model.painter.flow and model.painter.position_band == "nyquist"
    # nyq 和均衡分母可以同开（只改画图部分的输入），inv 不行
    monkeypatch.delenv(checks.STRUCTURE_ENV)
    monkeypatch.setenv(checks.CONSISTENCY_NORMALIZATION_ENV, "balanced")
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "nyq")
    assert checks.v7_calibration_path().name == f"{LADDER}~s1m~cnbal~perp1~snyq.yaml"


@pytest.mark.parametrize("env,message", [
    (dict(PO_JEPA_SPACE_STRUCTURE="on"), "must be one of"),
    (dict(PO_JEPA_BOUNDED_EXPANSION="off", PO_JEPA_SPACE_STRUCTURE="inv"), "main structure"),
    (dict(PO_JEPA_SPACE_STRUCTURE="inv", PO_JEPA_CONSISTENCY_NORMALIZATION="balanced"), "does not combine"),
    (dict(PO_JEPA_SPACE_STRUCTURE="inv-nyq", PO_JEPA_CONSISTENCY_NORMALIZATION="balanced"), "does not combine"),
    (dict(PO_JEPA_SCALE="1m", PO_JEPA_SPACE_STRUCTURE="nyq", PO_JEPA_MULTIRES_JEPA="1"), "does not combine"),
])
def test_bad_variants_refused(tree, monkeypatch, env, message):
    if env.get("PO_JEPA_BOUNDED_EXPANSION") == "off":
        monkeypatch.delenv(checks.BOUNDED_EXPANSION_ENV)
        env = {k: v for k, v in env.items() if k != "PO_JEPA_BOUNDED_EXPANSION"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match=message):
        checks.v7_variant()


def test_v6_refuses_the_switch(monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(checks.PROTOCOL_ENV, raising=False)
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "inv")
    with pytest.raises(ValueError):
        checks.v7_variant()


def test_conditions_and_calibration_write(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "inv")
    # None = 标定类命令：要重新标定，放行；TIERB（2026-12-16）：档位根另收 TF、identity（同根的对照和参照）
    for condition in ("po_jepa_full", "po_jepa_no_consistency", None, "matched_transformer", "identity"):
        checks.require_variant_allowed(condition)
    for condition in ("painter_only", "po_jepa_rollout_sup", "po_jepa_space_only"):
        with pytest.raises(ValueError, match="空间一致性结构开关"):
            checks.require_variant_allowed(condition)
    path = workflow.write_v7_calibration(dict(sigma_z=.7, time_weight=None, space_weight=None), "test")
    assert path.name == f"{LADDER}~s1m~sinv.yaml"
    with pytest.raises(ValueError, match="空间一致性结构开关"):
        checks.require_consistency_switches_allowed(None, "equal-step", builds_other_conditions=True)
    checks.require_consistency_switches_allowed(None, "calibrate")


# ---------- 5. run.py、任务环境、汇总、任务表 ----------

def test_run_py_passes_the_flag(monkeypatch, tmp_path):
    for extra in (("run", "--condition", "po_jepa_full"), ("run", "--condition", "po_jepa_no_consistency"), ("calibrate",)):
        for value in ("inv", "nyq", "inv-nyq"):
            code, seen = _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--scale", "1m", "--space-structure", value)
            assert code == 0 and seen[-1]["PO_JEPA_SPACE_STRUCTURE"] == value
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m", "--structure", "lf",
                         "--space-structure", "inv-nyq")
    assert code == 0 and (seen[-1]["PO_JEPA_STRUCTURE"], seen[-1]["PO_JEPA_SPACE_STRUCTURE"]) == ("lf", "inv-nyq")


def test_run_py_takes_the_tier_root_baselines(monkeypatch, tmp_path):
    """TIERB（2026-12-16）：档位根下 TF、identity 能跑，补跑标定、check-addon 能用（以前这四条在下面的拒绝表里）。"""
    for extra in (("run", "--condition", "matched_transformer", "--seed", "1703", "--space-structure", "inv"),
                  ("run", "--condition", "identity", "--seed", "1703", "--space-structure", "nyq"),
                  ("calibrate-addon", "--base-calibration", "local", "--space-structure", "inv"),
                  ("check-addon", "--base-calibration", "local", "--space-structure", "inv")):
        code, seen = _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--scale", "1m")
        assert code == 0 and seen[-1]["PO_JEPA_SPACE_STRUCTURE"] == extra[-1]


@pytest.mark.parametrize("extra", [
    ("run", "--condition", "painter_only", "--space-structure", "inv"),
    ("equal-step", "--space-structure", "inv-nyq"),
    ("run", "--condition", "po_jepa_no_consistency", "--multires-jepa", "1", "--space-structure", "nyq"),
])
def test_run_py_refuses(monkeypatch, tmp_path, extra):
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--scale", "1m")


def test_run_py_refuses_an_inherited_value_without_the_flag(monkeypatch, tmp_path):
    env = dict(PO_JEPA_SPACE_STRUCTURE="inv")
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m", env=env)
    with pytest.raises(SystemExit):                                                          # 和参数不一致
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m", "--space-structure", "nyq", env=env)
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m",
                         "--space-structure", "inv", env=env)
    assert code == 0 and seen[-1]["PO_JEPA_SPACE_STRUCTURE"] == "inv"


def test_job_env_restores_the_switch(tmp_path, monkeypatch):
    plan = load_module(TOOLS/"plan_v7.py", "plan_v7_sstr")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    job = dict(dataset="double_well-2000", seed=1703, updates=20000)
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(dict(job, variant=dict(scale="1m"))))
    plan._job_env(tmp_path/"a")
    assert os.environ["PO_JEPA_SPACE_STRUCTURE"] == "off"
    (tmp_path/"b").mkdir()
    (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=dict(scale="1m", space_structure="inv-nyq"))))
    plan._job_env(tmp_path/"b")
    assert os.environ["PO_JEPA_SPACE_STRUCTURE"] == "inv-nyq"


def test_summary_labels():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_sstr")
    small = load_module(TOOLS/"summarize_small_validation.py", "small_sstr")
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_sstr")
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                   bounded_expansion="be", painter="on", scale="1m")
    for value, suffix, method in (("inv", "sinv", "sinv"), ("nyq", "snyq", "snyq"), ("inv-nyq", "sinvnyq", "sinvnyq")):
        v = dict(variant, space_structure=value)
        assert summary._variant_suffix(dict(variant=v)) == f"~dyadic~K16c~invb~be~paint~s1m~{suffix}" == checks.variant_suffix(v)
        assert small.variant_label(v) == f"dyadic-invb-K16c-be-paint-s1m-{suffix}"
        assert jobs.scale_method_root("1m", method).endswith(small.variant_label(v))
    both = dict(variant, structure="lf", space_structure="inv-nyq")
    assert summary._variant_suffix(dict(variant=both)) == "~dyadic~K16c~invb~be~paint~s1m~lf~sinvnyq" == checks.variant_suffix(both)
    assert jobs.scale_method_root("1m", "lf-sinvnyq").endswith(small.variant_label(both))


@pytest.mark.parametrize("method", ["sinv", "snyq", "sinvnyq", "lf-sinvnyq"])
def test_job_lines(method):
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", f"jobs_sstr_{method}")
    lines = jobs.job_lines("scale-method", scales=("1m",), method=method, scenes=("double_well",))
    runs = [l for l in lines if l.startswith("python run.py")]
    assert sum(l.startswith("python run.py calibrate") for l in runs) == 1 and sum(l.startswith("python run.py run") for l in runs) == 1
    for line in runs:
        assert line.count("--space-structure") == 1 and line.count("--structure ") == 1

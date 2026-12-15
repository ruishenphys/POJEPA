"""TRN 动作搬运（2026-12-15，统一方案 unified-plan/unified-physics-operator/2026-12-15_unified-physics-operator-plan.md §3；
docs/segments/TRN.md）。

验收项：默认关时什么都不建、逐位不变；打开时 G 零初始化、不消耗随机数、建在最后；e^{hS} 是谱导数的指数（周期时正交、成半群、
生成元反对称；补零时范数 ≤ 1）；只动 token 场的前 r 个通道；速度单位是“画面边长/周期”，同一个 G 在不同网格上是同一个物理位移；
每个积分步是 T_{Δ/2} ∘ EE_Δ ∘ T_{Δ/2}；携带算子时“分段 = 直接”照旧成立；BE 界照旧成立；梯度到 G；验证点自检照旧通过。
"""
import dataclasses
import math

import pytest
import torch
from torch.nn import functional

from po_jepa.actions import concatenate_action_segments
from po_jepa.dynamics import (ACTION_TRANSPORTS, DynamicsConfig, fourier_shift, spectral_wavenumbers, transport_channels)
from po_jepa.geometry import regular_grid
from po_jepa.losses import partition_predictions
from po_jepa.model import carried_operator
from po_jepa.runtime import checks, comparison, training

from test_be_bounded_expansion import STEP, be_config, step_bound
from test_inv_readout_inverse import CPU, GRID, durations, fake_windows, make_z, v7  # noqa: F401  (fixture)
from test_lf_lifted_flow import T, make_lf, paint, relative, split_pair, stress
from test_s28b_dyadic_zero_init import make_controls

GAIN = torch.tensor([[.3, -.1], [.05, .25]])


def make_trn(lifted="on", boundary="periodic", seed=1703, gain=GAIN):
    model = paint(make_lf(lifted, seed=seed, action_transport=boundary))
    if gain is not None:
        with torch.no_grad():
            model.dynamics.transport.gain.copy_(gain)
    return model


def smooth_field(b, h, w, c, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, h, w, c, generator=g)


def integer_shift(f, sx, sy):
    """独立写法：整格位移逐轴做，每根轴上 Nyquist 频率以下的部分 roll、Nyquist 频率不动（偶数边长上 D 在那里是 0）。
    两根轴的算子可交换、可分离，所以逐轴做就是二维的 e^{hS}。f [H,W,C]。"""
    for axis, s in ((0, sy), (1, sx)):
        n = f.shape[axis]
        if n % 2 == 0:
            sign = torch.tensor([(-1.)**j for j in range(n)], dtype=f.dtype)
            sign = sign.reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
            nyq = (f*sign).mean(dim=axis, keepdim=True)*sign                         # 这根轴上的 Nyquist 分量
        else:
            nyq = torch.zeros_like(f)
        f = torch.roll(f-nyq, shifts=int(s), dims=axis)+nyq
    return f


def band_limited(b, h, w, c, top, seed=0):
    """只含 |频率| ≤ top 个周期的实场。"""
    g = torch.Generator().manual_seed(seed)
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing="ij")
    out = torch.zeros(b, h, w, c, dtype=torch.float64)
    for ky in range(-top, top+1):
        for kx in range(-top, top+1):
            amp, phase = torch.randn(b, 1, 1, c, generator=g, dtype=torch.float64), torch.rand(b, 1, 1, c, generator=g, dtype=torch.float64)
            out += amp*torch.cos(2*math.pi*(ky*y/h+kx*x/w)[None, :, :, None]+2*math.pi*phase)
    return out


# ---------- 1. 配置和参数 ----------

def test_config_contract():
    assert DynamicsConfig.__dataclass_fields__["action_transport"].default == "off"
    assert ACTION_TRANSPORTS == ("off", "periodic", "zero")
    for bad in ("on", "", None, 1):
        with pytest.raises(ValueError, match="action_transport"):
            be_config(lifted_flow="on", action_transport=bad)
    with pytest.raises(ValueError, match="lifted flow"):
        be_config(action_transport="periodic")
    for lifted in ("on", "drive"):
        for boundary in ("periodic", "zero"):
            assert be_config(lifted_flow=lifted, action_transport=boundary).action_transport == boundary
    assert [transport_channels(d) for d in (64, 128, 256)] == [16, 32, 64]


def test_off_builds_nothing_new():
    off, lf = make_lf("on"), make_lf("on", action_transport="off")
    assert not hasattr(off.dynamics, "transport") and not off.dynamics.transport_mode
    assert list(off.state_dict()) == list(lf.state_dict())
    with pytest.raises(ValueError, match="apply_transport"):
        off.dynamics.apply_transport(None, None, None, None)


@pytest.mark.parametrize("lifted", ["on", "drive"])
def test_gain_is_zero_last_and_consumes_no_random_numbers(lifted):
    torch.manual_seed(5)
    plain = make_lf(lifted)
    state = torch.get_rng_state()
    torch.manual_seed(5)
    model = make_lf(lifted, action_transport="zero")
    assert torch.equal(state, torch.get_rng_state())
    names = list(dict(model.dynamics.named_parameters()))
    assert names[-1] == "transport.gain" and names[:-1] == list(dict(plain.dynamics.named_parameters()))
    assert model.dynamics.transport.gain.shape == (2, model.dynamics.config.action_dim) and not model.dynamics.transport.gain.any()
    for (name, a), (_, b) in zip(plain.named_parameters(), [(n, p) for n, p in model.named_parameters() if n != "dynamics.transport.gain"]):
        assert torch.equal(a, b), name
    training._parameters(model)                                                  # 参数锁定表接受（顺序、名字）


@pytest.mark.parametrize("boundary", ["periodic", "zero"])
def test_zero_gain_matches_the_lifted_flow(boundary):
    """G = 0（初始化）时速度为 0，搬运是一次 FFT 往返：前向和不搬运的 LF 只差舍入。"""
    model, plain = make_trn(boundary=boundary, gain=None), paint(make_lf("on"))
    z, controls, total = make_z(3), make_controls([1., 2., 4.]), durations(1., 2., 4.)
    with torch.no_grad():
        a, b = model(z, controls, total, GRID), plain(z, controls, total, GRID)
    assert relative(a, b, b-z) < 1e-5


# ---------- 2. e^{hS}：谱导数的指数 ----------

def test_wavenumbers_zero_the_nyquist_bin():
    k = spectral_wavenumbers(8, device="cpu", dtype=torch.float64)
    assert k[4] == 0 and torch.allclose(k[:4], torch.arange(4., dtype=torch.float64)*2*math.pi/8) and torch.allclose(k[5:], -k[1:4].flip(0))
    assert torch.allclose(spectral_wavenumbers(5, device="cpu", dtype=torch.float64), torch.fft.fftfreq(5, dtype=torch.float64)*2*math.pi)


@pytest.mark.parametrize("h,w", [(8, 8), (6, 10), (5, 7)])
def test_periodic_shift_is_orthogonal_a_semigroup_and_rolls_integers(h, w):
    """整格位移：Nyquist 以下的部分恰好是 roll，Nyquist 部分不动（偶数边长；奇数边长没有 Nyquist，整个场就是 roll）。"""
    f = smooth_field(3, h, w, 4).double()
    sx, sy = torch.tensor([1., -2., 3.], dtype=torch.float64), torch.tensor([0., 1., -1.], dtype=torch.float64)
    out = fourier_shift(f, sx, sy, "periodic")
    assert torch.allclose(out, torch.stack([integer_shift(f[b], sx[b], sy[b]) for b in range(3)]), atol=1e-12)
    plain_roll = torch.stack([torch.roll(f[b], shifts=(int(sy[b]), int(sx[b])), dims=(0, 1)) for b in range(3)])
    assert torch.allclose(out, plain_roll, atol=1e-12) == (h % 2 == 1 and w % 2 == 1)
    ax, ay = torch.tensor([.3, -.7, 1.4], dtype=torch.float64), torch.tensor([-.45, .2, .9], dtype=torch.float64)
    bx, by = torch.tensor([.55, .1, -2.2], dtype=torch.float64), torch.tensor([.15, -.35, .05], dtype=torch.float64)
    once = fourier_shift(f, ax+bx, ay+by, "periodic")
    twice = fourier_shift(fourier_shift(f, ax, ay, "periodic"), bx, by, "periodic")
    assert torch.allclose(once, twice, atol=1e-12)
    assert torch.allclose(once.flatten(1).norm(dim=1), f.flatten(1).norm(dim=1), rtol=1e-12)
    back = fourier_shift(once, -(ax+bx), -(ay+by), "periodic")
    assert torch.allclose(back, f, atol=1e-12)


def test_generator_is_real_skew_symmetric():
    """S = d/dh e^{hS}|₀ 按列求出来（有限差分、float64），S + Sᵀ = 0：e^{hS} 正交，不改对称部分，所以不占限放大预算。"""
    h, w = 6, 8
    n = h*w
    basis = torch.eye(n, dtype=torch.float64).reshape(n, h, w, 1)
    eps = 1e-6
    for vx, vy in ((1., 0.), (0., 1.), (.6, -.8)):
        sx, sy = torch.full((n,), vx*eps, dtype=torch.float64), torch.full((n,), vy*eps, dtype=torch.float64)
        plus = fourier_shift(basis, sx, sy, "periodic").reshape(n, n)
        minus = fourier_shift(basis, -sx, -sy, "periodic").reshape(n, n)
        generator = ((plus-minus)/(2*eps)).t()                                    # 列 j = S e_j
        assert torch.allclose(generator, -generator.t(), atol=1e-6) and generator.abs().max() > .1


def test_subcell_shift_is_exact_for_band_limited_fields():
    h, w, s = 8, 8, .37
    x = torch.arange(w, dtype=torch.float64)
    field = torch.cos(2*math.pi*2*x/w+.4).expand(h, w).reshape(1, h, w, 1)
    moved = fourier_shift(field, torch.tensor([s], dtype=torch.float64), torch.zeros(1, dtype=torch.float64), "periodic")
    assert torch.allclose(moved[0, :, :, 0], torch.cos(2*math.pi*2*(x-s)/w+.4).expand(h, w), atol=1e-12)


def zero_filled_shift(field, sx, sy):
    """独立写法：整格吸收式补零平移 out(r,c) = field(r − sy, c − sx)，出界丢掉、进来是 0。"""
    h, w = field.shape[1:3]
    out = torch.zeros_like(field)
    for r in range(h):
        for c in range(w):
            if 0 <= r-sy < h and 0 <= c-sx < w:
                out[:, r, c] = field[:, r-sy, c-sx]
    return out


def test_zero_boundary_contracts_and_drops_what_leaves():
    f = smooth_field(2, 8, 8, 3, seed=1).double()
    for sx, sy in ((.4, -1.3), (2.6, .2), (-7.5, 3.), (7.9, -.6)):
        out = fourier_shift(f, torch.full((2,), sx, dtype=torch.float64), torch.full((2,), sy, dtype=torch.float64), "zero")
        assert (out.flatten(1).norm(dim=1) <= f.flatten(1).norm(dim=1)*(1+1e-12)).all()
    with pytest.raises(ValueError, match="boundary"):
        fourier_shift(f, torch.zeros(2), torch.zeros(2), "reflect")


def test_zero_boundary_integer_shifts_are_absorbing_and_never_wrap():
    """TRN1 F1：奇数、偶数格，正负方向，两轴，6×10 非方形，随机（非带限）场；整格位移逐点等于吸收式补零平移；
    |位移| ≥ 边长（含 2H×2W 双倍域的一整圈）全出界为 0，不回流。"""
    f = torch.randn(1, 6, 10, 2, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1), (3, -2), (-5, 5), (9, 0), (0, -5), (10, 0), (0, 6), (16, 0), (20, 0),
                   (-20, 0), (0, 12), (13, -7)):
        out = fourier_shift(f, torch.tensor([float(sx)], dtype=torch.float64), torch.tensor([float(sy)], dtype=torch.float64), "zero")
        assert torch.allclose(out, zero_filled_shift(f, sx, sy), atol=1e-12), (sx, sy)
    pulse = torch.zeros(1, 8, 8, 1, dtype=torch.float64)
    pulse[0, 3, 7, 0] = 1.
    for s in (1., 16.):
        assert fourier_shift(pulse, torch.tensor([s], dtype=torch.float64), torch.zeros(1, dtype=torch.float64), "zero").abs().max() < 1e-12


# ---------- 3. 作用在积分状态上 ----------

def state_and_context(model, z, grid=GRID):
    query = model.prepare_query(z, grid)
    spectrum = query.spectrum
    from po_jepa.spectral import modal_analysis, modal_synthesis
    x = query.projected.detach()
    initial = modal_analysis(x, spectrum.basis, model.dynamic_dim)
    initial = torch.cat((initial, x-modal_synthesis(initial, spectrum.basis, model.dynamic_dim)), dim=1)
    context = model.dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, grid.coords, spectrum.complement_eigenvalue,
                                             model.cutoff_eigenvalue(spectrum))
    return initial, context, x


@pytest.mark.parametrize("height,width", [(8, 8), (16, 16), (6, 10)])
def test_transport_moves_only_the_movable_channels_in_physical_units(height, width):
    """速度单位“画面边长/周期”：v_x·Δ·W = 1 格、v_y·Δ·H = −2 格时可移动通道（Nyquist 以下的部分）恰好整格平移、Nyquist 部分
    不动（周期），其余通道一点不动，积分状态范数不变。非方形网格核 x 用 W、y 用 H。"""
    model = make_trn(gain=None)
    dyn, grid = model.dynamics, regular_grid(height, width)
    z = make_z(2, h=8)[:, :1]+torch.randn(2, height*width, make_z(1).shape[-1], generator=torch.Generator().manual_seed(3))
    initial, context, x = state_and_context(model, z, grid)
    r, d = transport_channels(model.dynamic_dim), model.dynamic_dim
    delta = torch.tensor([.25, .5], dtype=torch.float64)
    with torch.no_grad():
        dyn.transport.gain.copy_(torch.tensor([[1., 0.], [0., 1.]]))
        action = torch.stack((1/(delta*width), -2/(delta*height)), dim=1).float()     # 每行：右移 1 格、上移 2 格
        moved = dyn.apply_transport(initial, action, context, delta)
        before, after = dyn.token_field(initial, context), dyn.token_field(moved, context)
    movable = before.reshape(2, height, width, d)[..., :r].double()
    expected = torch.stack([integer_shift(movable[b], 1, -2) for b in range(2)]).float().reshape(2, height*width, r)
    assert torch.allclose(after[..., :r], expected, atol=1e-5)
    assert torch.allclose(after[..., r:], before[..., r:], atol=1e-5)
    assert torch.allclose(moved.flatten(1).norm(dim=1), initial.flatten(1).norm(dim=1), rtol=1e-5)


def test_same_gain_is_the_same_physical_shift_on_coarser_grids():
    """同一个 G：16×16 上移 2 格再 2×2 平均池化 = 先池化再在 8×8 上移 1 格（周期、整格、场的频率低于粗网格 Nyquist 时精确；
    粗网格 Nyquist 上的内容本来就分不清往哪移，那里不平移）。"""
    f = band_limited(1, 16, 16, 4, top=3, seed=2)
    pooled = lambda g: functional.avg_pool2d(g.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    v = torch.tensor([.125], dtype=torch.float64)                                  # 1/8 画面边长
    fine = fourier_shift(f, v*16, -v*16, "periodic")
    coarse = fourier_shift(pooled(f), v*8, -v*8, "periodic")
    assert torch.allclose(pooled(fine), coarse, atol=1e-12)


def test_irregular_coordinates_are_refused():
    model = make_trn()
    _, context, _ = state_and_context(model, make_z(1))
    shuffled = dataclasses.replace(context, coords=context.coords.flip(0))
    with pytest.raises(ValueError, match="regular grid"):
        model.dynamics.transport_grid(shuffled.coords)
    assert model.dynamics.transport_grid(regular_grid(6, 10).coords.float()) == (6, 10)


@pytest.mark.parametrize("boundary", ["periodic", "zero"])
def test_each_step_is_the_strang_split(boundary, monkeypatch):
    """一步积分 = T_{Δ/2} ∘ EE_Δ ∘ T_{Δ/2}，T 用这一步的动作；独立按公式拼一遍对照。"""
    model = make_trn(boundary=boundary)
    dyn = model.dynamics
    initial, context, _ = state_and_context(model, make_z(2))
    controls, duration = make_controls([.25, .25]), durations(.25, .25)
    with torch.no_grad():
        result = dyn.integrate_segments(initial, controls, context, duration=duration, config=model.integrator, collect_trace=True)
        action = controls.u_values[:, 0].to(initial)
        half = duration/2
        manual = dyn.apply_transport(initial, action, context, half)
        manual = dyn.exponential_euler_step(manual, action, context, delta=duration, config=model.integrator).coefficients
        manual = dyn.apply_transport(manual, action, context, half)
    assert int(result.n_steps.max()) == 1 and torch.allclose(result.final, manual, atol=1e-6)
    assert torch.equal(result.steps[0].before, initial)
    # TRN1 F3：rhs 在 ee_before = T_{Δ/2}(before) 上算，重算 rhs 的诊断用它能对上
    with torch.no_grad():
        moved = dyn.apply_transport(initial, action, context, half)
        assert torch.equal(result.steps[0].ee_before, moved)
        assert torch.allclose(dyn.rhs(result.steps[0].ee_before, action, context).derivative, result.steps[0].result.rhs.derivative,
                              rtol=1e-5, atol=1e-6)
    off = make_lf("on")
    off_initial, off_context, _ = state_and_context(off, make_z(2))
    with torch.no_grad():
        traced = off.dynamics.integrate_segments(off_initial, controls, off_context, duration=duration, config=off.integrator,
                                                 collect_trace=True)
    assert all(step.ee_before is step.before for step in traced.steps)
    # 搬运真的起作用
    plain = dataclasses.replace(dyn.config, action_transport="off")
    assert (result.final-dyn.exponential_euler_step(initial, action, context, delta=duration, config=model.integrator).coefficients).abs().max() > 1e-3
    assert plain.action_transport == "off"


# ---------- 4. 时间一致性：分段 = 直接 ----------

@pytest.mark.parametrize("lifted", ["on", "drive"])
@pytest.mark.parametrize("boundary", ["periodic", "zero"])
def test_composed_equals_direct_on_the_grid(lifted, boundary):
    model = make_trn(lifted, boundary)
    z, controls, total = make_z(4), make_controls(list(T)), durations(*T)
    with torch.no_grad():
        plain = paint(make_lf(lifted))
        effect = relative(model(z, controls, total, GRID), plain(z, controls, total, GRID), plain(z, controls, total, GRID)-z)
        assert effect > .05                                                        # 搬运确实改了预测
        for fraction in (.5, .25, .75):
            pair, tau, sigma = split_pair(controls, total, fraction)
            direct = model(z, concatenate_action_segments(pair.first, pair.second), total, GRID)
            first = model(z, pair.first, tau, GRID)
            composed = model(first, pair.second, sigma, GRID)
            assert carried_operator(composed) is carried_operator(first)
            assert relative(composed, direct, direct-z) < 1e-5, fraction
        for k in (1, 2, 3):
            rows = [i for i, t in enumerate(T) if t/2**k >= STEP]
            index = torch.tensor(rows)
            part = partition_predictions(model, z[index], make_controls([T[i] for i in rows]), total[index]/2, total[index]/2,
                                         torch.full((len(rows),), k), GRID)
            assert relative(part.composed, part.direct, part.direct-z[index]) < 1e-5, k
        first_pair, tau1, rest = split_pair(controls, total, .25)
        second_pair, tau2, tau3 = split_pair(first_pair.second, rest, 1/3)
        chained = model(model(model(z, first_pair.first, tau1, GRID), second_pair.first, tau2, GRID), second_pair.second, tau3, GRID)
        assert relative(chained, model(z, controls, total, GRID), model(z, controls, total, GRID)-z) < 1e-5


def test_validation_self_check_passes(v7, monkeypatch, tmp_path):
    model = make_trn("drive", "zero")
    model.train()
    fake_windows(monkeypatch, comparison)
    identity, rng = checks._parameter_identity(model), torch.get_rng_state().clone()
    record = comparison.lifted_flow_snapshot(model, tmp_path, CPU)
    assert checks._parameter_identity(model) == identity and torch.equal(rng, torch.get_rng_state())
    assert record["passed"] and record["max_defect"] < 1e-5
    comparison.require_lifted_flow(record)


# ---------- 5. BE 界、梯度 ----------

@pytest.mark.parametrize("lifted,boundary,seed", [("on", "periodic", 0), ("on", "zero", 1), ("drive", "periodic", 2)])
def test_be_bound_holds_with_transport(lifted, boundary, seed):
    """搬运正交（周期）或压缩（补零），每步的界 1 + hL_tot 不变：三段携带滚动的潜在映射增益 ≤ Π(1 + hL_tot)。G 取很大。"""
    model = stress(make_trn(lifted, boundary, seed=seed, gain=GAIN*20), seed)
    dynamics = model.dynamics
    z, controls, total = make_z(2, seed=seed), make_controls([1., 2.], seed=seed), durations(1., 2.)
    first_pair, tau1, rest = split_pair(controls, total, .25)
    second_pair, tau2, tau3 = split_pair(first_pair.second, rest, 1/3)
    pieces = ((first_pair.first, tau1), (second_pair.first, tau2), (second_pair.second, tau3))
    query = model.prepare_query(z, GRID)
    spectrum = query.spectrum
    from po_jepa.spectral import modal_analysis, modal_synthesis

    def flow(x):
        for piece, duration in pieces:
            initial = modal_analysis(x, spectrum.basis, model.dynamic_dim)
            initial = torch.cat((initial, x-modal_synthesis(initial, spectrum.basis, model.dynamic_dim)), dim=1)
            context = dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, GRID.coords, spectrum.complement_eigenvalue,
                                               model.cutoff_eigenvalue(spectrum))
            x = model.synthesize(dynamics.integrate_segments(initial, piece, context, duration=duration, config=model.integrator).final, query)
        return x
    x0 = query.projected.detach()
    details = {}
    gain, _ = comparison._jacobian_lanczos(flow, x0, 400, details)
    bounds = [step_bound(dynamics.expansion_rate, t) for t in (1., 2.)]
    assert details["converged"] and gain.max().item() > 1.
    assert all(g <= b*(1+1e-5) for g, b in zip(gain.tolist(), bounds)), (gain.tolist(), bounds)


def test_gradient_reaches_the_gain_and_velocity_is_linear_in_the_action():
    model = make_trn()
    dyn = model.dynamics
    a = torch.tensor([[.2, -.4], [.1, .3]])
    assert torch.allclose(dyn.transport_velocity(2*a), 2*dyn.transport_velocity(a)) and torch.allclose(
        dyn.transport_velocity(a), a@GAIN.t())
    model.zero_grad()
    z, controls, total = make_z(2), make_controls([1., 2.]), durations(1., 2.)
    out = model(z, controls, total, GRID)
    out.square().mean().backward()
    assert dyn.transport.gain.grad is not None and dyn.transport.gain.grad.abs().sum() > 0
    assert torch.isfinite(dyn.transport.gain.grad).all()


def test_snapshot_writes_the_key_only_when_on():
    assert "action_transport" not in training._model_config(paint(make_lf("on")))["dynamics"]
    assert training._model_config(make_trn(boundary="zero"))["dynamics"]["action_transport"] == "zero"


# ---------- 6. 接入：变体、标定文件名、协议、条件、run.py、任务环境、汇总标签 ----------

from test_cnorm_switches import LADDER, MAIN, _run_py, tree, write_cal  # noqa: E402,F401  (fixture)
from test_inv_readout_inverse import ENVS, TOOLS, load_module  # noqa: E402


@pytest.mark.parametrize("structure,boundary,suffix", [("lf", "periodic", "~lf~trp"), ("lf-drive", "zero", "~lfd~trz")])
def test_variant_calibration_name_and_protocol(tree, monkeypatch, structure, boundary, suffix):
    write_cal(tree, f"{LADDER}.yaml")
    monkeypatch.setenv(checks.STRUCTURE_ENV, structure)
    write_cal(tree, f"{LADDER}{suffix.split('~tr')[0]}.yaml", time_weight=0., space_weight=3.)
    lifted_protocol = checks.load_protocol()
    monkeypatch.setenv(checks.ACTION_TRANSPORT_ENV, boundary)
    variant = checks.v7_variant()
    assert variant["action_transport"] == boundary and checks.action_transport_suffix(variant) == suffix[-4:]
    assert checks.v7_calibration_path().name == f"{LADDER}{suffix}.yaml"
    assert checks.load_protocol().get("v7_uncalibrated") is True                 # 整体流结构的标定不被读到（要重新标定）
    write_cal(tree, f"{LADDER}{suffix}.yaml", time_weight=0., space_weight=3.)
    protocol = checks.load_protocol()
    assert protocol["model"]["dynamics"]["action_transport"] == boundary
    drop = lambda c: {**c, "model": {**c["model"], "dynamics": {k: v for k, v in c["model"]["dynamics"].items() if k != "action_transport"}}}
    assert drop(protocol) == drop(lifted_protocol) and "action_transport" not in lifted_protocol["model"]["dynamics"]
    for condition in ("po_jepa_full", "po_jepa_no_consistency"):
        model, loss = comparison.build_condition(condition, CPU)
        assert model.dynamics.config.action_transport == boundary and model.dynamics.transport_mode
        training._parameters(model)
        assert training._model_config(model)["dynamics"]["action_transport"] == boundary
    for condition in ("matched_transformer", "po_jepa_time_only", "identity"):
        with pytest.raises(ValueError):
            checks.require_variant_allowed(condition)


@pytest.mark.parametrize("env,message", [
    (dict(PO_JEPA_ACTION_TRANSPORT="on", PO_JEPA_STRUCTURE="lf"), "must be one of"),
    (dict(PO_JEPA_ACTION_TRANSPORT="periodic"), "lifted-flow"),
    (dict(PO_JEPA_ACTION_TRANSPORT="zero", PO_JEPA_STRUCTURE="be"), "lifted-flow"),
])
def test_bad_variants_refused(tree, monkeypatch, env, message):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match=message):
        checks.v7_variant()


def test_default_adds_no_key(tree, monkeypatch):
    write_cal(tree, f"{LADDER}.yaml")
    base_variant, base = checks.v7_variant(), checks.load_protocol()
    monkeypatch.setenv(checks.ACTION_TRANSPORT_ENV, "off")
    assert checks.v7_variant() == base_variant and checks.load_protocol() == base
    assert checks.ACTION_TRANSPORT_ENV in ENVS


def test_run_py_passes_and_refuses(monkeypatch, tmp_path):
    for structure in ("lf", "lf-drive"):
        for extra in (("run", "--condition", "po_jepa_full"), ("calibrate",)):
            code, seen = _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--structure", structure, "--action-transport", "zero")
            assert code == 0 and seen[-1]["PO_JEPA_ACTION_TRANSPORT"] == "zero" and seen[-1]["PO_JEPA_STRUCTURE"] == structure
    code, seen = _run_py(monkeypatch, tmp_path, "calibrate", *MAIN, "--structure", "lf")
    assert code == 0 and "PO_JEPA_ACTION_TRANSPORT" not in seen[-1]
    for extra, flags in ((("run", "--condition", "po_jepa_full"), ()),                       # 没写 --structure
                         (("run", "--condition", "matched_transformer"), ("--structure", "lf")),
                         (("equal-step",), ("--structure", "lf"))):
        with pytest.raises(SystemExit):
            _run_py(monkeypatch, tmp_path, *extra, *MAIN, *flags, "--action-transport", "periodic")
    with pytest.raises(SystemExit):                                                          # 继承的环境变量、没写参数
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--structure", "lf",
                env=dict(PO_JEPA_ACTION_TRANSPORT="periodic"))


def test_job_env_and_labels(tmp_path, monkeypatch):
    import json
    import os
    plan = load_module(TOOLS/"plan_v7.py", "plan_v7_trn")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    job = dict(dataset="double_well-2000", seed=1703, updates=20000)
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(dict(job, variant=dict(scale="1m", structure="lf"))))
    plan._job_env(tmp_path/"a")
    assert os.environ["PO_JEPA_ACTION_TRANSPORT"] == "off"
    (tmp_path/"b").mkdir(); (tmp_path/"b/job.json").write_text(json.dumps(dict(
        job, variant=dict(scale="1m", structure="lf", action_transport="zero"))))
    plan._job_env(tmp_path/"b")
    assert os.environ["PO_JEPA_ACTION_TRANSPORT"] == "zero"
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_trn")
    small = load_module(TOOLS/"summarize_small_validation.py", "small_trn")
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                   bounded_expansion="be", painter="on", scale="1m", structure="lf", action_transport="periodic")
    assert summary._variant_suffix(dict(variant=variant)) == "~dyadic~K16c~invb~be~paint~s1m~lf~trp" == checks.variant_suffix(variant)
    assert small.variant_label(variant) == "dyadic-invb-K16c-be-paint-s1m-lf-trp"
    scale_table = load_module(TOOLS/"scale_table.py", "scale_table_trn")
    assert checks.ACTION_TRANSPORT_ENV in scale_table.OTHER_SWITCHES


# ---------- 7. 算子层：空间、通道两部分可交换时分裂步 = 精确指数（合并线程 12-15 10:49 要求） ----------

def derivative_matrix(n):
    """独立写法：长度 n 周期网格（格距 1）上的谱导数矩阵（DFT 矩阵直接拼，Nyquist 取 0），float64 [n,n]。"""
    j = torch.arange(n, dtype=torch.float64)
    k = torch.tensor([2*math.pi*(m if m < n/2 else m-n)/n if not (n % 2 == 0 and m == n//2) else 0. for m in range(n)],
                     dtype=torch.float64)
    phase = 2*math.pi*torch.outer(j, torch.arange(n, dtype=torch.float64))/n
    fourier = torch.complex(torch.cos(phase), -torch.sin(phase))                     # F[x, m] = e^{-2πi x m/n}
    return (fourier.conj() @ torch.diag(torch.complex(torch.zeros(n, dtype=torch.float64), k)) @ fourier.t()).real/n


def transport_generator(h, w, vx, vy):
    """−(v_x D_x + v_y D_y)，速度以格/周期计，token 序 p = y·W + x。"""
    return -(vx*torch.kron(torch.eye(h, dtype=torch.float64), derivative_matrix(w))
             + vy*torch.kron(derivative_matrix(h), torch.eye(w, dtype=torch.float64)))


def periodic_laplacian(h, w):
    n = h*w
    lap = torch.zeros(n, n, dtype=torch.float64)
    for y in range(h):
        for x in range(w):
            p = y*w+x
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                lap[p, ((y+dy) % h)*w+(x+dx) % w] -= 1
            lap[p, p] += 4
    return lap


def test_derivative_matrix_matches_the_shift():
    """独立的导数矩阵和 fourier_shift 是同一个算子：expm(s·(−D)) = 平移 s 格。"""
    for n in (6, 7):
        f = torch.randn(1, 1, n, 1, generator=torch.Generator().manual_seed(n), dtype=torch.float64)
        s = .37
        expected = torch.linalg.matrix_exp(-s*derivative_matrix(n)) @ f[0, 0, :, 0]
        got = fourier_shift(f, torch.tensor([s], dtype=torch.float64), torch.zeros(1, dtype=torch.float64), "periodic")[0, 0, :, 0]
        assert torch.allclose(got, expected, atol=1e-12)
        assert torch.allclose(derivative_matrix(n), -derivative_matrix(n).t(), atol=1e-12)


def strang_error(eps):
    """float64、一对通道：A = Σ_k ψ_kψ_kᵀ ⊗ R(λ_k)（周期网格拉普拉斯本征基，阻尼旋转只依赖 λ），S = 空间均匀速度的搬运。
    返回 T_{h/2}∘e^{hA}∘T_{h/2}（T 用 fourier_shift）跑 1 周期和 expm(h(A+S)) 的相对误差，及交换子大小。"""
    h, w, step, vx, vy = 6, 8, .25, 1.3, -.7
    lam, psi = torch.linalg.eigh(periodic_laplacian(h, w))
    n = h*w
    gamma, omega = .1+.3*lam, .5+.2*lam
    blocks = torch.zeros(n, 2, n, 2, dtype=torch.float64)
    for k in range(n):
        rot = torch.tensor([[-gamma[k], -omega[k]], [omega[k], -gamma[k]]], dtype=torch.float64)
        blocks += torch.einsum("i,j,ab->iajb", psi[:, k], psi[:, k], rot)
    a = blocks.reshape(2*n, 2*n)
    x = torch.arange(w, dtype=torch.float64).repeat(h)
    a = a-eps*torch.kron(torch.diag(1+torch.sin(2*math.pi*x/w)), torch.eye(2, dtype=torch.float64))
    s = torch.kron(transport_generator(h, w, vx, vy), torch.eye(2, dtype=torch.float64))
    y0 = torch.randn(2*n, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    shift = lambda v, t: fourier_shift(v.reshape(1, h, w, 2), torch.tensor([vx*t], dtype=torch.float64),
                                       torch.tensor([vy*t], dtype=torch.float64), "periodic").reshape(-1)
    y = y0
    for _ in range(4):                                                           # 4 步 = 1 周期
        y = shift(torch.linalg.matrix_exp(step*a) @ shift(y, step/2), step/2)
    exact = torch.linalg.matrix_exp(4*step*(a+s)) @ y0
    error = ((y-exact).norm()/y0.norm()).item()
    return error, (a@s-s@a).abs().max().item()


def test_strang_equals_the_exact_exponential_when_the_parts_commute():
    """eps = 0 时两者可交换，分裂和精确指数一致到 1e-10；eps > 0 时 A 加一个随位置变的阻尼 eps·m(x)，不再可交换，
    分裂误差随 eps 单调变大。所有 eps 在同一个测试里算、比（TRN1 F2：不靠跨参数例的状态和执行顺序）。"""
    errors = [strang_error(eps) for eps in (0., .1, .3, 1.)]
    assert errors[0][1] < 1e-12 and errors[0][0] < 1e-10, errors[0]
    for (previous, _), (error, _) in zip(errors, errors[1:]):
        assert error > previous and error > 1e-6, errors


def commuting_model_case(basis_kind):
    """模型实际的积分路径：8×8 周期网格拉普拉斯本征基（K = N，无补空间）或随机正交基作上下文，非线性项和 B 全清零，
    积分 0.5 周期（2 步）。返回 (模型给的终点 token 场, 逐通道对的精确 expm 终点) 的相对差。"""
    model = make_trn(gain=None)
    dyn = model.dynamics
    with torch.no_grad():
        for parameter in (dyn.token_b_net[2].weight, dyn.token_b_net[2].bias, dyn.token_residual_net[2].weight,
                          dyn.token_residual_net[2].bias, dyn.token_v.weight):
            parameter.zero_()
        dyn.transport.gain.copy_(GAIN*2)
        generator = torch.Generator().manual_seed(6)
        for module in (dyn.gamma_head, dyn.omega_head):                          # 让 A 明显随 λ 变（否则 A 近似标量，怎样都可交换）
            for parameter in module.parameters():
                parameter.add_(torch.randn(parameter.shape, generator=generator))
    side, d = 8, model.dynamic_dim
    n = side*side
    if basis_kind == "fourier":
        lam, psi = torch.linalg.eigh(periodic_laplacian(side, side))
        lam = lam/8
    else:
        g = torch.Generator().manual_seed(4)
        psi = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))[0]
        lam = torch.rand(n, generator=g, dtype=torch.float64)
    x = make_z(1)[:, :, :d]*0+torch.randn(1, n, d, generator=torch.Generator().manual_seed(2))
    context = dyn.prepare_context(x, lam.float()[None], psi.float()[None], GRID.coords)
    initial = psi.float().t()[None] @ x
    controls, duration = make_controls([.5], seed=3), durations(.5)
    with torch.no_grad():
        final = dyn.integrate_segments(initial, controls, context, duration=duration, config=model.integrator)
        field = dyn.token_field(final.final, context)[0].double()
        rhs = dyn.rhs(initial, controls.u_values[:, 0], context)
        assert (rhs.action_linear+rhs.interaction.nonlinear).abs().max() == 0          # 只剩 A 和搬运
        velocity = dyn.transport_velocity(controls.u_values[:, 0]).double()[0]
    gamma, omega = context.coefficients.gamma[0].detach().double(), context.coefficients.omega[0].detach().double()
    s = transport_generator(side, side, float(velocity[0])*side, float(velocity[1])*side)
    r = transport_channels(d)
    expected = torch.zeros(n, d, dtype=torch.float64)
    for pair in range(d//2):
        blocks = torch.zeros(n, 2, n, 2, dtype=torch.float64)
        for k in range(n):
            rot = torch.tensor([[-gamma[k, pair], -omega[k, pair]], [omega[k, pair], -gamma[k, pair]]], dtype=torch.float64)
            blocks += torch.einsum("i,j,ab->iajb", psi[:, k], psi[:, k], rot)
        generator = blocks.reshape(2*n, 2*n)
        if 2*pair < r:
            generator = generator+torch.kron(s, torch.eye(2, dtype=torch.float64))
        expected[:, 2*pair:2*pair+2] = (torch.linalg.matrix_exp(.5*generator) @ x[0, :, 2*pair:2*pair+2].double().reshape(-1)).reshape(n, 2)
    return ((field-expected).norm()/(expected-x[0].double()).norm()).item()


def test_model_split_step_is_exact_when_the_parts_commute():
    """模型实际代码路径（float32）：可交换（周期网格本征基、A 只依赖 λ、速度均匀）时整段积分等于精确指数；
    换成随机正交基（不可交换）时分裂误差明显变大。"""
    commuting, mixed = commuting_model_case("fourier"), commuting_model_case("random")
    # TRN1 F4：实测 3.1e-7（float32 舍入量级）；门槛 1e-6 ≈ 3 倍余量，不再用 1e-5 宽放
    assert commuting < 1e-6 and mixed > 20*commuting, (commuting, mixed)

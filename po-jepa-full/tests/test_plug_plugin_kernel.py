"""PLUG 可插拔一致性核（2026-12-14；docs/segments/PLUG.md，模块 src/po_jepa/plugin_kernel.py）。

验收项：
1. 配置：E = 1408 时核的五项配置和正式 LF 协议（主结构 + --structure lf/lf-drive，基础档和 1m）逐键相同，建出的参数名和形状和
   checks.build_full_model 逐个相同（核就是正式 LF，不是另写一份）。
2. 任意编码器宽 E、两种接法（自带 G / 宿主 DINO-WM、JEPA-WM 核心当 G）：0.25 周期网格上的切分 composed = direct
   （float32，相对运动 < 5e-5，见 TOL），零时长逐位恒等，重启 P_in(Ẑ_τ) = X_0 + Y_τ − Y_0 精确。
3. 反例：G 偷读时长（或帧）时同一检查报错（检查是灵敏的）；宿主 G 初始为 0、擦除门和 Painter 同一个表达式。
4. 换网格：8×8、12×12、16×16 都能直接跑；携带的算子换网格时报错；换网格缺陷是有限的近似量（不是 0）。
5. 非 JEPA 特征：像素 patch 的 token 顺序和 regular_grid 一致；随机投影固定可复现；σ_z 规则和正式 calibrate_sigma_z 同一个 Q。
6. 隔离：除本测试外没有任何模块导入 plugin_kernel（正式路径一处不变）。
"""
import math
from pathlib import Path

import pytest
import torch

from po_jepa import plugin_kernel as pk
from po_jepa.actions import concatenate_action_segments, split_action_segments
from po_jepa.geometry import build_spatial_transfer, regular_grid
from po_jepa.model import PAINTER_SPEC, Painter, carried_operator
from po_jepa.runtime import checks, workflow
from po_jepa.wm_baselines import AdaLNCore, DinoWMCore

from test_s28b_dyadic_zero_init import make_controls
from test_scale import main_structure, v20000  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]
T = (1., 2., 4., 8.)
STEP = .25
# float32 舍入：实测 E = 96 约 1e-6，E = 200 加模态驱动的三段链约 1.2e-5，E = 400 约 5e-6（随 E 增大，模型强制 float32、没法在 float64
# 下复核）；门槛 5e-5 比现结构（> 1e-2）和下面偷看时长的反例（> 1e-2）小 200 倍以上，也比正式 LF 每个验证点自检的 1e-3
# 小 20 倍。它只是这些合成输入上的回归门槛，不单独证明残差全是舍入（PLUG1 P2-3 之后加了原始控制路径和非网格动作边界两项）
TOL = 5e-5


def durations(*values):
    return torch.tensor(values, dtype=torch.float64)


def make_z(b, e, h=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, 1, e, generator=g)*2+torch.randn(b, h*h, e, generator=g)).float()


def host(kind, e, width=64):
    torch.manual_seed(11)
    if kind == "dino_wm":
        return DinoWMCore(encoder_dim=e, width=width, depth=2, heads=4, head_dim=8, mlp_hidden=64, action_dim=2, action_embed_dim=8)
    return AdaLNCore(encoder_dim=e, width=width, depth=2, heads=4, mlp_ratio=2., action_dim=2)


def kernel(e, mode="replace", lifted="on", kind="adaln", width=64):
    spec = pk.KernelSpec(encoder_dim=e, sigma_z=4., lifted=lifted)
    if mode == "replace":
        return pk.build_kernel(spec)
    return pk.build_kernel(spec, mode=mode, host=host(kind, e, width), host_input_dim=e, host_action_dim=2)


def activate(model, seed=7, scale=.3):
    """把零初始化的 G 输出（Painter 的 head / 宿主的 gain）、模态驱动和残差输出层打开，擦除率调大，读入读出挪离初值：读出、驱动都不平凡。"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.p_in.basis.add_(torch.randn(model.p_in.basis.shape, generator=g)*.05)
        model.p_in.log_scale.add_(torch.randn(model.p_in.log_scale.shape, generator=g)*.3)
        model.p_in.bias.copy_(torch.randn(model.p_in.bias.shape, generator=g)*.1)
        model.p_out.bias.copy_(torch.randn(model.p_out.bias.shape, generator=g)*.1)
        if isinstance(model.painter, pk.HostFlowPainter):
            model.painter.gain.fill_(.7)
            model.painter.lift.weight.add_(torch.randn(model.painter.lift.weight.shape, generator=g)*scale)
        else:
            for parameter in model.painter.parameters():
                parameter.add_(torch.randn(parameter.shape, generator=g)*scale)
        model.painter.erase_rate.fill_(.4)
        for name, parameter in model.dynamics.named_parameters():
            if name.startswith(("modal_drive_net.2", "token_residual_net.2", "token_b_net.2", "token_residual_net.0.bias")):
                parameter.add_(torch.randn(parameter.shape, generator=g)*.3)
    return model.eval()


def relative(a, b, scale):
    return ((a-b).flatten(1).norm(dim=1)/scale.flatten(1).norm(dim=1)).max().item()


def split_pair(controls, total, fraction):
    tau = total*fraction
    return split_action_segments(controls, tau=tau, sigma=total-tau), tau, total-tau


# ---------- 1. 核就是正式 LF ----------

@pytest.mark.parametrize("structure,lifted", [("lf", "on"), ("lf-drive", "drive")])
@pytest.mark.parametrize("tier", [None, "1m"])
def test_config_and_parameters_equal_the_formal_lf(v20000, monkeypatch, structure, lifted, tier):
    main_structure(monkeypatch, tier)
    monkeypatch.setenv(checks.STRUCTURE_ENV, structure)
    checks.v7_calibration_path().unlink(missing_ok=True)   # the writer never rewrites a finished file (prereg 31(a)(iv))
    workflow.write_v7_calibration(dict(sigma_z=1.0, time_weight=0., space_weight=4.0, rho=1.0), "test")
    protocol = checks.load_protocol()
    spec = pk.KernelSpec(encoder_dim=1408, sigma_z=1.0, lifted=lifted, tier=tier)
    ours = pk.kernel_model_config(spec)
    for key in ("projection", "graph", "dynamics", "integrator", "painter"):
        assert ours[key] == protocol["model"][key], key
    formal = checks.build_full_model(protocol, torch.device("cpu"))
    built = pk.build_kernel(spec)
    assert [(n, p.shape) for n, p in built.named_parameters()] == [(n, p.shape) for n, p in formal.named_parameters()]
    assert built.lifted_flow == lifted and built.painter.flow


def test_spec_refuses_bad_values():
    for bad in (dict(encoder_dim=32), dict(encoder_dim=96, tier="10m"), dict(encoder_dim=200, tier="30m"), dict(sigma_z=0.), dict(sigma_z=float("nan")), dict(lifted="off"), dict(tier="2m"),
                dict(action_dim=0), dict(action_norm_bound=1)):
        with pytest.raises(ValueError):
            pk.KernelSpec(**{**dict(encoder_dim=96, sigma_z=1.), **bad})
    with pytest.raises(ValueError, match="host"):
        pk.build_kernel(pk.KernelSpec(encoder_dim=96, sigma_z=1.), host=host("adaln", 96))
    with pytest.raises(ValueError, match="host"):
        pk.build_kernel(pk.KernelSpec(encoder_dim=96, sigma_z=1.), mode="host_painter")


def test_spec_fields_reach_the_model():
    spec = pk.KernelSpec(encoder_dim=200, sigma_z=3.5, lifted="drive", action_dim=3, action_norm_bound=1.25)
    model = pk.build_kernel(spec)
    assert model.encoder_dim == 200 and model.spectrum.config.feature_dim == 200
    assert model.spectrum.config.sigma_z == 3.5 and model.spectrum.sigma_z.item() == 3.5
    assert (model.dynamics.config.action_dim, model.dynamics.config.action_norm_bound) == (3, 1.25)
    assert model.lifted_flow == "drive"


def test_build_does_not_touch_the_global_rng():
    state = torch.random.get_rng_state()
    pk.build_kernel(pk.KernelSpec(encoder_dim=96, sigma_z=1.))
    assert torch.equal(state, torch.random.get_rng_state())
    a = [p.clone() for p in pk.build_kernel(pk.KernelSpec(encoder_dim=96, sigma_z=1.)).parameters()]
    b = list(pk.build_kernel(pk.KernelSpec(encoder_dim=96, sigma_z=1.)).parameters())
    assert all(torch.equal(x, y) for x, y in zip(a, b))


# ---------- 2. 任意 E、两种接法：分两步 = 一步 ----------

CASES = [(96, "replace", "on", None), (200, "replace", "drive", None), (96, "host_painter", "on", "adaln"),
         (200, "host_painter", "drive", "adaln"), (96, "host_painter", "on", "dino_wm")]


@pytest.mark.parametrize("e,mode,lifted,kind", CASES)
def test_composed_equals_direct_for_any_encoder_and_mode(e, mode, lifted, kind):
    model = activate(kernel(e, mode, lifted, kind or "adaln"))
    z, controls, total = make_z(4, e), make_controls(list(T)), durations(*T)
    with torch.no_grad():
        direct = model(z, controls, total, regular_grid(8, 8))
        assert relative(direct, z, z) > 1e-3                                                       # 预测不平凡
        for fraction in (.5, .25, .75):
            pair, tau, sigma = split_pair(controls, total, fraction)
            defect = pk.composition_defect(model, z, pair.first, pair.second,
                                           concatenate_action_segments(pair.first, pair.second), tau, sigma, regular_grid(8, 8))
            assert defect.max().item() < TOL, (fraction, defect)
        # 三段
        first_pair, tau1, rest = split_pair(controls, total, .25)
        second_pair, tau2, tau3 = split_pair(first_pair.second, rest, 1/3)
        grid = regular_grid(8, 8)
        chained = model(model(model(z, first_pair.first, tau1, grid), second_pair.first, tau2, grid), second_pair.second, tau3, grid)
        assert relative(chained, direct, direct-z) < TOL


@pytest.mark.parametrize("e,mode,lifted,kind", CASES)
def test_zero_duration_identity_and_exact_restart(e, mode, lifted, kind):
    model = activate(kernel(e, mode, lifted, kind or "adaln"))
    z, grid = make_z(3, e), regular_grid(8, 8)
    with torch.no_grad():
        zero = durations(0., 0., 0.)
        assert torch.equal(model(z, make_controls([1., 2., 4.]), zero, grid), z)
        controls, total = make_controls([1., 2., 4.]), durations(1., 2., 4.)
        trace = model.trace_forward(z, controls, total, grid)
        query = trace.query
        start = model.synthesize(query.initial_coefficients, query)
        restart = model.project_in(trace.raw_prediction)
        assert relative(restart, query.projected+trace.synthesized-start, trace.synthesized-start) < TOL


def test_host_painter_reads_only_the_state_and_starts_at_zero():
    model = kernel(96, "host_painter")
    painter = model.painter
    assert isinstance(painter, pk.HostFlowPainter) and painter.gain.item() == 0.
    assert not any(n.startswith("body") or n == "read" for n, _ in painter.named_parameters())   # 核自带的 G 不在
    grid = regular_grid(8, 8)
    y = torch.randn(2, 64, 64)
    assert torch.equal(painter.flow_field(y, grid), torch.zeros(2, 64, 96))
    with torch.no_grad():
        painter.gain.fill_(1.)
    g1, g2 = painter.flow_field(y, grid), painter.flow_field(y+.5, grid)
    assert not torch.allclose(g1, g2) and torch.equal(g1, painter.flow_field(y.clone(), grid))   # 随 Y 变、只随 Y 变
    with torch.no_grad():
        painter.gain.zero_()
    # 擦除门：和 Painter 同一个初值、同一个表达式
    reference = Painter(96, 64, PAINTER_SPEC, flow=True)
    d = durations(0., .25, 1., 8.)
    assert torch.equal(painter.erase_gate(d), reference.erase_gate(d))
    with torch.no_grad():
        painter.erase_rate.fill_(.3)
        reference.erase_rate.fill_(.3)
    assert torch.equal(painter.erase_gate(d), reference.erase_gate(d))
    # 宿主的输出形状不对时报错
    with pytest.raises(ValueError, match="host.predict"):
        pk.HostFlowPainter(host("adaln", 80), dynamic_dim=64, host_input_dim=80, host_action_dim=2, encoder_dim=96).flow_field(y, grid)


def test_a_painter_that_reads_the_duration_is_caught():
    """反例：G 偷看“已经走了多久”（用调用次数当时钟），同一个检查就报出 1e-2 以上的缺陷。"""
    model = activate(kernel(96, "host_painter"))
    original = model.painter.flow_field
    calls = {"n": 0}

    def leaky(state, grid):
        calls["n"] += 1
        return original(state, grid)*(1+.2*calls["n"])

    z, controls, total = make_z(2, 96), make_controls([2., 4.]), durations(2., 4.)
    pair, tau, sigma = split_pair(controls, total, .5)
    model.painter.flow_field = leaky
    defect = pk.composition_defect(model, z, pair.first, pair.second, concatenate_action_segments(pair.first, pair.second),
                                   tau, sigma, regular_grid(8, 8))
    assert defect.min().item() > 1e-2


def test_composition_on_the_original_control_path():
    """PLUG1 P2-3：直接路径用原始控制（不是切开再接起来的那份）。动作切换点和切点都在 0.25 网格上时步序相同，只差舍入；
    动作在 0.1 周期处切换、切点 0.25 时步序不同（[.1, .15, ...] 对 [.1, .25 → 切开后 .15, ...]），多出的是积分误差（比网格上大一个数量级，但仍很小）。"""
    from test_s28b_dyadic_zero_init import SPEC
    from po_jepa.actions import from_physical_segments

    def controls_with_switch(switch_cycles, rows=2, seed=3):
        g = torch.Generator().manual_seed(seed)
        starts = torch.tensor([[0., switch_cycles*.25]]*rows, dtype=torch.float64)
        ends = torch.tensor([[switch_cycles*.25, 2.*.25]]*rows, dtype=torch.float64)
        values = (torch.rand(rows, 2, 2, generator=g)-.5).float()
        return from_physical_segments(starts_seconds=starts, ends_seconds=ends, u_values=values,
            n_segments=torch.full((rows,), 2, dtype=torch.int64), segment_valid=torch.ones(rows, 2, dtype=torch.bool),
            origin_seconds=torch.zeros(rows, dtype=torch.float64), control_spec=SPEC, source_ids=tuple(f"sw{i}" for i in range(rows)))

    model = activate(kernel(96, "host_painter"))
    z, total, grid = make_z(2, 96), durations(2., 2.), regular_grid(8, 8)
    gaps = {}
    for switch in (.75, .1):
        controls = controls_with_switch(switch)
        pair, tau, sigma = split_pair(controls, total, .5)
        gaps[switch] = pk.composition_defect(model, z, pair.first, pair.second, controls, tau, sigma, grid).max().item()
    assert gaps[.75] < TOL, gaps
    # 积分误差：实测 6e-6 对网格上 5e-7（约 12 倍）。量级仍在 TOL 之内，所以 TOL 分不出这两种来源，只能靠这一对比较
    assert 3*gaps[.75] < gaps[.1] < 1e-2, gaps


class RecordingHost(torch.nn.Module):
    """记录宿主收到的动作；输出是输入的确定函数。"""
    def __init__(self, e):
        super().__init__()
        self.proj = torch.nn.Linear(e, e)
        self.seen = []

    def predict(self, context, actions, height, width):
        self.seen.append(actions.detach().clone())
        return self.proj(context)


class CountingHost(RecordingHost):
    def predict(self, context, actions, height, width):
        self.seen.append(None)
        return self.proj(context)*len(self.seen)


def test_host_gets_zero_actions_and_must_be_deterministic():
    """PLUG1 P2-2、P2-4：宿主收到的动作恒为 0；带 dropout 或随调用变化的宿主在建核时就被拒绝。"""
    recorder = RecordingHost(96)
    model = activate(pk.build_kernel(pk.KernelSpec(encoder_dim=96, sigma_z=4.), mode="host_painter", host=recorder,
                                     host_input_dim=96, host_action_dim=3))
    recorder.seen.clear()
    with torch.no_grad():
        model(make_z(2, 96), make_controls([1., 2.]), durations(1., 2.), regular_grid(8, 8))
    assert recorder.seen and all(a.shape[1:] == (1, 3) and not a.any() for a in recorder.seen)
    with pytest.raises(ValueError, match="deterministic"):
        pk.build_kernel(pk.KernelSpec(encoder_dim=96, sigma_z=4.), mode="host_painter", host=CountingHost(96),
                        host_input_dim=96, host_action_dim=2)
    dropout = RecordingHost(96)
    dropout.drop = torch.nn.Dropout(.1)
    with pytest.raises(ValueError, match="dropout"):
        pk.build_kernel(pk.KernelSpec(encoder_dim=96, sigma_z=4.), mode="host_painter", host=dropout,
                        host_input_dim=96, host_action_dim=2)


def test_host_kernel_is_refused_by_the_formal_training_entry_and_records_its_identity():
    """PLUG1 P2-1：宿主接法下自带 G 的规格置 None，正式训练入口报错，不会带着错的身份往下走；身份在 plug_record 里。"""
    from po_jepa.runtime import training
    model = kernel(96, "host_painter")
    assert model.painter_spec is None
    with pytest.raises((TypeError, ValueError)):
        training._parameters(model)
    record = pk.plug_record(model)
    assert record["mode"] == "host_painter" and record["painter"]["host"].endswith("AdaLNCore")
    assert record["painter"]["host_input_dim"] == 96 and record["spec"]["encoder_dim"] == 96
    plain = kernel(96)
    assert pk.plug_record(plain) == dict(mode="replace", spec=record["spec"], painter=None)
    training._parameters(plain)                                                      # 自带 G 的核：参数名单和正式 LF 相同
    with pytest.raises(ValueError, match="plugin kernel"):
        pk.plug_record(torch.nn.Linear(2, 2))


# ---------- 4. 换网格 ----------

@pytest.mark.parametrize("mode", ["replace", "host_painter"])
def test_any_grid_runs_and_the_operator_stays_on_its_grid(mode):
    model = activate(kernel(96, mode))
    with torch.no_grad():
        for h in (4*2, 12, 16):
            grid = regular_grid(h, h)
            z = make_z(2, 96, h=h)
            out = model(z, make_controls([1., 2.]), durations(1., 2.), grid)
            assert out.shape == z.shape and torch.isfinite(out).all()
        with pytest.raises(ValueError, match="K"):                                 # K = 16 固定：4×4 只有 16 个 token 以下不行
            model(make_z(1, 96, h=3), make_controls([1.]), durations(1.), regular_grid(3, 3))
        first = model(make_z(2, 96, h=16), make_controls([1., 1.]), durations(1., 1.), regular_grid(16, 16))
        with pytest.raises(ValueError, match="another grid"):
            model(first[:, :144], make_controls([1., 1.]), durations(1., 1.), regular_grid(12, 12),
                  operator=carried_operator(first))
        transfer = build_spatial_transfer(regular_grid(16, 16), target_height=12, target_width=12)
        z = make_z(2, 96, h=16)
        defect = pk.grid_transfer_defect(model, z, make_controls([1., 2.]), durations(1., 2.), transfer)
        assert torch.isfinite(defect).all() and defect.min().item() > 0              # 空间是近似：有限、不是 0


# ---------- 5. 非 JEPA 特征 ----------

def test_pixel_tokens_follow_the_grid_order():
    frames = torch.zeros(1, 2, 3, 64, 64)
    frames[0, :, 1, 16:20, 40:44] = 1.                                               # 第 4 行、第 10 列那个 4×4 格（grid 16、每格 4 像素）
    tokens = pk.pixel_tokens(frames, grid=16, cell=2)
    assert tokens.shape == (1, 256, 2*3*4)
    hot = tokens[0].abs().sum(-1).nonzero().flatten().tolist()
    assert hot == [4*16+10]
    centre = regular_grid(16, 16).coords[hot[0]]
    assert torch.allclose(centre, torch.tensor([(10+.5)/16, (4+.5)/16], dtype=torch.float64))
    with pytest.raises(ValueError):
        pk.pixel_tokens(torch.zeros(1, 1, 3, 60, 64))


def test_random_projection_is_fixed_and_full_width():
    x = torch.randn(2, 256, 24)
    a, b = pk.random_projection_tokens(x), pk.random_projection_tokens(x)
    assert a.shape == (2, 256, 1408) and torch.equal(a, b)
    assert not torch.equal(a, pk.random_projection_tokens(x, seed=1))
    frames = torch.rand(2, 2, 3, 128, 128)
    assert pk.feature_tokens("random_projection", frames).shape == (2, 256, 1408)
    assert torch.equal(pk.feature_tokens("pixel", frames), pk.pixel_tokens(frames))
    with pytest.raises(ValueError):
        pk.feature_tokens("jepa", frames)


def test_sigma_rule_uses_the_graph_q():
    """σ_z 规则用的 Q 和 GraphSpectrum 建图用的 Q 是同一个（任意 E）；E = 1408 时和 workflow.calibrate_sigma_z 的写法逐值相同。"""
    from po_jepa.spectral import GraphConfig, GraphSpectrum
    tokens = torch.randn(3, 64, 200)
    sigma = pk.sigma_z_rule(tokens)
    q = GraphSpectrum(GraphConfig(16, 1703, .125, 1., 16, 1e-10, 1e-8, affinity_source="encoder", feature_dim=200,
                                  fixed_modes=True)).q.double()
    projected = tokens.double()@q.T
    off = ~torch.eye(64, dtype=torch.bool)
    pairs = torch.cat([(p[:, None]-p[None]).square().sum(-1)[off] for p in projected])
    assert math.isclose(sigma, float(pairs.median().sqrt()), rel_tol=1e-6)
    # workflow 的写法（1408 写死）
    g = torch.Generator().manual_seed(1703)
    u, r = torch.linalg.qr(torch.randn(1408, 16, generator=g, dtype=torch.float64))
    q2 = (u*torch.where(r.diagonal() < 0, -1., 1.)).T
    big = torch.randn(2, 32, 1408)
    pairs2 = torch.cat([((p.double()@q2.T)[:, None]-(p.double()@q2.T)[None]).square().sum(-1)[~torch.eye(32, dtype=torch.bool)]
                        for p in big])
    assert pk.sigma_z_rule(big) == float(pairs2.median().sqrt())


# ---------- 6. 隔离 ----------

def test_no_formal_module_imports_the_kernel():
    users = [p for p in (ROOT/"src").rglob("*.py") if "plugin_kernel" in p.read_text(encoding="utf-8") and p.name != "plugin_kernel.py"]
    users += [p for p in (ROOT/"tools").rglob("*.py") if "plugin_kernel" in p.read_text(encoding="utf-8")]
    users += [ROOT/"run.py"] if "plugin_kernel" in (ROOT/"run.py").read_text(encoding="utf-8") else []
    assert users == []

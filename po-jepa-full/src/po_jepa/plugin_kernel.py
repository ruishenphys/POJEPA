"""PLUG：可插拔一致性核（2026-12-14，线程“实现可插拔到其他世界模型的一致性核”；设计 docs/segments/PLUG.md）。

把整体流结构（LF，docs/segments/LF.md）的中间段抽成一个可以接在任意编码器 token 网格上的独立模块，不改任何现有路径：
本文件只被 tests/test_plug_plugin_kernel.py 和以后的演示脚本导入，正式任务表、run.py、标定、训练都不读它。

核 = 一个 lifted_flow 开着的 POJEPA（同一份代码，不复制公式），只把和编码器有关的三样换成参数：
  encoder_dim E（读入读出、图谱特征核的宽度）、σ_z（特征核带宽，按 calibrate_sigma_z 同一条中位数规则在新特征上标）、
  以及画图部分 G 用哪一个网络。别的（K = 16 + 补空间、读入读出互逆 b、限放大 BE、指数欧拉、LF-1～LF-4）和正式 LF 逐项相同，
  configs 的对照在测试里核（E = 1408 时和 checks.load_protocol() 给的正式 LF 协议逐键相同、参数名和形状逐个相同）。

两种接法（PLUG.md §2）：
- "replace"（替换）：宿主的预测器整个不用，核自带的流读出画图部分 G（model.Painter(flow=True)）。
- "host_painter"（并联）：宿主的预测器网络当 G 用，但只喂潜在状态：G(Y) = g·host(Lift(Y))，Lift 是 d → 宿主输入宽的线性层，
  宿主看到的位置由它自己的位置编码按 (H, W) 给，动作输入恒为 0（动作只经核的 B(Y_t)a、Ψβ(λ)a 进来），g 是零初始化的标量
  （初始时 G 的差为 0，和 Painter 的零初始化 head 同一个作用）。宿主不读帧、不读时长、不读动作，所以 G 只依赖 Y，
  LF-3 的伸缩相消照旧成立，“分两步 = 一步”仍按构造精确（测试核）。
  不做的第三种（宿主读当前帧的加性修正）：它让输出依赖不在潜在状态里的量，时间一致只剩近似、要再加时间损失压，
  而且宿主若读起点帧，一致性会变成空话（方案 §4 第 2 条），见 PLUG.md §2.3。

保证在什么条件下成立（PLUG.md §2）：
- 时间：给定观测确定的算子、G 是 Y 的确定函数，两条路径的积分步序相同时（切点和动作切换点都落在 0.25 周期网格上就够：积分步长
  = min(0.25, 剩余时长, 到动作边界)，actions.py），Φ_{τ+σ} = Φ_σ∘Φ_τ 在精确算术下成立，float32 下只差舍入和互逆残差
  （读入读出互逆转回 float32，尺度的条件数会放大残差）；零时长逐位恒等。动作切换点不在网格上时步序不同，多出积分误差（测试量）。
  这是结构性质，和特征好坏无关。
- 空间：任何规则网格都能直接跑（图谱按 token 坐标和特征现建；补空间本征值 λ_⊥ 和正式 LF 一样取默认 "mean"，
  CNORM 开关三的 "unit" 没接进来）；但“换网格只差一组基”只是近似，
  靠空间损失压，不是构造给的。换网格后准不准取决于特征本身像不像一个平滑的场，所以要拿非 JEPA 特征作对照（feature_tokens）。
- 宿主当 G 时的前提：host.predict 必须是输入的确定函数（没有 dropout 等随机层、没有随调用变化的状态、不读外部帧）。接口本身
  保证不了这一点，build_kernel 只能做两项必要检查（eval 模式下无 p > 0 的 Dropout；同一输入调两次逐位相同），并只对仓库里核过的
  DinoWMCore、AdaLNCore 声称成立。
- 本模块只给前向和自检。宿主接法的核不能走正式训练入口（training.make_optimizer 的参数名单只认自带 G，会报错；painter_spec
  在宿主接法下设为 None，身份记在 model.plug 里），演示要自己的优化器和配置记录（plug_record）。
- 只有全局向量、没有 token 网格（N = 1）时图谱退化，只剩时间一致性：build_kernel 拒绝 N < K 的网格（fixed_modes），
  全局向量的接法见 PLUG.md §1.4，本模块不实现。
"""
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional

import yaml

from .actions import ActionSegments
from .dynamics import DynamicsConfig, IntegratorConfig, ModalDynamics
from .geometry import GridSpec, SpatialTransfer, apply_spatial_transfer
from .model import PAINTER_SPEC, POJEPA, ProjectionConfig, _softplus_inverse, carried_operator, lifted_flow_feedforward
from .spectral import GraphConfig, GraphSpectrum

ROOT = Path(__file__).resolve().parents[2]
MODES = ("replace", "host_painter")
LIFTED = ("on", "drive")
TIERS = (None, "1m", "3m", "10m", "30m")
FEATURE_SOURCES = ("pixel", "random_projection")
# 正式 LF（checks.load_protocol() 在主结构 + --structure lf 下）里和编码器无关的固定项；测试逐键对照正式协议
_PROJECTION = dict(dynamic_dim=64, readout="residual", readout_inverse="b")
_GRAPH = dict(q_dim=16, q_seed=1703, sigma_x=.125, max_modes=16, diagnostic_atol=1e-10, diagnostic_rtol=1e-8,
              affinity_source="encoder", fixed_modes=True)
_DYNAMICS = dict(action_dim=2, dynamic_dim=64, condition_width=64, query_dim=32, top_r=16, spectral_bias_width=32,
                 spatial_bias_width=32, action_hidden_width=64, initial_damping=.1, head_weight_std=.001, forcing_space="token",
                 complement="shared", bounded_expansion="position")
_INTEGRATOR = dict(method="exponential_euler", max_step=.25, endpoint_rtol=1e-12, phi1_threshold=1e-4, phi1_order=6)


@dataclass(frozen=True)
class KernelSpec:
    """一个核的全部选择。encoder_dim 是宿主编码器 token 的宽 E（≥ 本档潜在宽，读入读出互逆要 W_in 行满秩）；sigma_z 用 sigma_z_rule 在
    宿主特征上标；lifted 是 "on"（LF）或 "drive"（LF + 模态动作驱动）；tier 是规模档（None = 22.8 万的基础档，"1m" 等读
    configs/train/scale.yaml 同一档的动力学宽度和画图部分规格）；action_dim、action_norm_bound 是宿主数据的动作维和模长上界
    （仿真 2、√0.5）。"""
    encoder_dim: int
    sigma_z: float
    lifted: str = "on"
    tier: str | None = None
    action_dim: int = 2
    action_norm_bound: float = math.sqrt(.5)   # 模型侧动作的欧氏模长上界（仿真 [−0.5, 0.5]²）；BE 的动作项预算按它算

    def __post_init__(self) -> None:
        if type(self.encoder_dim) is not int or self.encoder_dim <= 0:
            raise ValueError("encoder_dim must be a positive integer")
        if type(self.sigma_z) not in (int, float) or not math.isfinite(self.sigma_z) or self.sigma_z <= 0:
            raise ValueError("sigma_z must be a finite positive number (calibrate it with sigma_z_rule on the host features)")
        if self.lifted not in LIFTED:
            raise ValueError(f"lifted must be one of {LIFTED}")
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}")
        if type(self.action_dim) is not int or self.action_dim <= 0:
            raise ValueError("action_dim must be a positive integer")
        if type(self.action_norm_bound) is not float or not math.isfinite(self.action_norm_bound) or self.action_norm_bound <= 0:
            raise ValueError("action_norm_bound must be a finite positive float")
        width = _DYNAMICS["dynamic_dim"]
        if self.tier is not None:
            width = yaml.safe_load((ROOT/"configs/train/scale.yaml").read_text(encoding="utf-8"))["tiers"][self.tier]["dynamics"]["dynamic_dim"]
        if self.encoder_dim < width:
            # 读入读出互逆要 W_in [d, E] 行满秩：E ≥ 本档潜在宽 d（基础档、1m、3m 为 64，10m 为 128，30m 为 256）
            raise ValueError(f"encoder_dim must be >= the tier's dynamic_dim {width} (the readout inverse needs a full-row-rank read-in)")


def kernel_model_config(spec: KernelSpec) -> dict:
    """核的 model 配置（和 checks.load_protocol()["model"] 同样的五个键：projection、graph、dynamics、integrator、painter）。
    E = 1408、σ_z、tier 相同时，前四个逐键等于正式 LF 协议，painter 等于正式协议合并 LF 前馈补偿后的值（测试核）。"""
    if not isinstance(spec, KernelSpec):
        raise TypeError("spec must be a KernelSpec")
    dynamics = dict(_DYNAMICS, action_dim=spec.action_dim, action_norm_bound=spec.action_norm_bound, lifted_flow=spec.lifted)
    painter = {}
    if spec.tier is not None:
        scale = yaml.safe_load((ROOT/"configs/train/scale.yaml").read_text(encoding="utf-8"))
        tier = scale["tiers"][spec.tier]
        dynamics.update(tier["dynamics"])
        painter = dict(tier["painter"])
    full_painter = dict(PAINTER_SPEC, **painter)
    painter["feedforward"] = lifted_flow_feedforward(full_painter, dynamics, spec.lifted)
    return dict(projection=dict(_PROJECTION, encoder_dim=spec.encoder_dim, dynamic_dim=dynamics["dynamic_dim"]),
                graph=dict(_GRAPH, sigma_z=float(spec.sigma_z), feature_dim=spec.encoder_dim),
                dynamics=dynamics, integrator=dict(_INTEGRATOR), painter=painter)


class HostFlowPainter(nn.Module):
    """并联接法的 G：G(Y) = g·host.predict(Lift(Y)[:, None], 0, H, W)[:, 0]，只读潜在状态场 Y [B,N,d] 和网格形状。

    host 是任何有 predict(context [B,T,N,E_in], actions [B,T,m], H, W) → [B,T,N,E] 的宿主预测器核心（wm_baselines 的
    DinoWMCore、AdaLNCore 就是这个接口），E 必须等于核的 encoder_dim。宿主的位置编码按 (H, W) 自己给，所以 8×8、12×12 也能跑。
    动作恒为 0：动作只经核的物理算子进入，到 G 的动作信息全都经过 Y。g 零初始化：初始时 G ≡ 0，读出里 G 的差为 0。
    擦除门 ρ_e 和 Painter.erase_gate 同一个表达式、同一个初值（PAINTER_SPEC 的 erase_rate_init），读出只用这两个方法。"""
    flow = True

    def __init__(self, host: nn.Module, *, dynamic_dim: int, host_input_dim: int, host_action_dim: int, encoder_dim: int) -> None:
        super().__init__()
        if not callable(getattr(host, "predict", None)):
            raise TypeError("host must expose predict(context, actions, height, width)")
        for name, value in (("dynamic_dim", dynamic_dim), ("host_input_dim", host_input_dim),
                            ("host_action_dim", host_action_dim), ("encoder_dim", encoder_dim)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.host = host
        self.encoder_dim = encoder_dim
        self.host_action_dim = host_action_dim
        self.lift = nn.Linear(dynamic_dim, host_input_dim, device="cpu", dtype=torch.float32)
        self.gain = nn.Parameter(torch.zeros((), device="cpu", dtype=torch.float32))
        self.erase_rate = nn.Parameter(torch.tensor(_softplus_inverse(PAINTER_SPEC["erase_rate_init"]), device="cpu", dtype=torch.float32))

    def erase_gate(self, duration: Tensor) -> Tensor:
        """ρ_e(τ) [B] = 1 − exp(−softplus(a_e)·τ)（和 model.Painter.erase_gate 同一个表达式；半群性质见 LF.md）。"""
        time = duration.to(device=self.erase_rate.device, dtype=self.erase_rate.dtype)
        return -torch.expm1(-functional.softplus(self.erase_rate)*time)

    def flow_field(self, state: Tensor, grid: GridSpec) -> Tensor:
        """G(Y) [B,N,E]：只读 Y 和网格形状（H, W），不读帧、时长、动作。"""
        if not isinstance(grid, GridSpec) or state.ndim != 3 or state.shape[1] != grid.height*grid.width:
            raise ValueError("state must be [B, H*W, d] on the given grid")
        lifted = self.lift(state)[:, None]
        actions = lifted.new_zeros(state.shape[0], 1, self.host_action_dim)
        out = self.host.predict(lifted, actions, grid.height, grid.width)
        if out.shape != (state.shape[0], 1, state.shape[1], self.encoder_dim):
            raise ValueError(f"host.predict must return [B, 1, N, {self.encoder_dim}], got {tuple(out.shape)}")
        return self.gain*out[:, 0]


def _require_deterministic_host(painter: "HostFlowPainter", dynamic_dim: int) -> None:
    """宿主当 G 的两项必要检查（不充分，见模块说明）：没有 p > 0 的 Dropout；在 8×8 网格上同一个 Y 调两次逐位相同（gain 临时置 1，
    在 fork_rng 里，不动调用者的随机数和参数）。"""
    for module in painter.host.modules():
        if isinstance(module, nn.modules.dropout._DropoutNd) and module.p > 0:
            raise ValueError("the host must not contain dropout with p > 0 (G has to be a deterministic function of Y)")
    from .geometry import regular_grid
    grid = regular_grid(8, 8)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(0)
        y = torch.randn(2, 64, dynamic_dim)
        gain = painter.gain.detach().clone()
        try:
            painter.gain.fill_(1.)
            first, second = painter.flow_field(y, grid), painter.flow_field(y.clone(), grid)
        finally:
            painter.gain.copy_(gain)
    if not torch.equal(first, second):
        raise ValueError("host.predict is not a deterministic function of its input (two calls on the same Y differ)")


def plug_record(model: POJEPA) -> dict:
    """核的身份记录（演示脚本存进自己的检查点配置）：接法、宿主类型和维度、核规格。"""
    record = getattr(model, "plug", None)
    if not isinstance(record, dict):
        raise ValueError("model is not a plugin kernel built by build_kernel")
    return dict(record)


def build_kernel(spec: KernelSpec, *, mode: str = "replace", host: nn.Module | None = None, host_input_dim: int | None = None,
                 host_action_dim: int | None = None, seed: int = 1703) -> POJEPA:
    """建核。mode="replace"：核自带的流读出 G；mode="host_painter"：把 host 换进去当 G（host_input_dim、host_action_dim 是宿主
    predict 的输入宽和动作维）。初始化在 fork_rng 里用 seed，不动调用者的全局随机数（和 checks.build_full_model 同一做法）。
    返回的就是一个 POJEPA：forward(raw_z, controls, duration, grid)、携带算子、读出、BE 界和正式 LF 完全相同。"""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if (host is not None) != (mode == "host_painter"):
        raise ValueError("host is given exactly in the host_painter mode")
    m = kernel_model_config(spec)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = POJEPA(ProjectionConfig(**m["projection"]), GraphSpectrum(GraphConfig(**m["graph"])),
                       ModalDynamics(DynamicsConfig(**m["dynamics"])), IntegratorConfig(**m["integrator"]),
                       painter_spec=dict(PAINTER_SPEC, **m["painter"]))
        if mode == "host_painter":
            if host_input_dim is None or host_action_dim is None:
                raise ValueError("host_painter needs host_input_dim and host_action_dim")
            # 宿主当 G 时不留核自带的 G（不占参数）；擦除门的初值和自带的相同
            model.painter = HostFlowPainter(host, dynamic_dim=model.dynamic_dim, host_input_dim=host_input_dim,
                                            host_action_dim=host_action_dim, encoder_dim=spec.encoder_dim)
            # 自带 G 的规格不再描述这个模型：置 None，正式训练入口（参数名单、配置快照）会报错而不是用错的身份往下走
            model.painter_spec = None
    if mode == "host_painter":
        _require_deterministic_host(model.painter, model.dynamic_dim)
    model.plug = dict(mode=mode, spec=dict(spec.__dict__), painter=None if mode == "replace" else dict(
        host=type(host).__module__+"."+type(host).__qualname__, host_input_dim=host_input_dim, host_action_dim=host_action_dim))
    return model


def parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# ---------- 宿主特征 ----------

def sigma_z_rule(tokens: Tensor, *, q_seed: int = _GRAPH["q_seed"], q_dim: int = _GRAPH["q_dim"]) -> float:
    """σ_z = sqrt(帧内 token 两两 ‖Q z_i − Q z_j‖² 的中位数)，Q 和 spectral.GraphSpectrum 同一个构造（种子 q_seed 的随机高斯做 QR、
    列按 R 对角线符号翻正）。和 runtime.workflow.calibrate_sigma_z 同一条规则，只是不写死 1408、帧由调用者给：tokens [M,N,E]
    是训练段里取的 M 帧（正式规则取等距 8 条轨迹 × 帧 0/10/20）。"""
    if not isinstance(tokens, Tensor) or tokens.ndim != 3 or tokens.shape[1] < 2:
        raise ValueError("tokens must be [frames, N >= 2, E]")
    generator = torch.Generator(device="cpu").manual_seed(q_seed)
    u, r = torch.linalg.qr(torch.randn(tokens.shape[2], q_dim, generator=generator, dtype=torch.float64))
    q = (u*torch.where(r.diagonal() < 0, -1., 1.)).T
    off = ~torch.eye(tokens.shape[1], dtype=torch.bool)
    pairs = []
    for frame in tokens.detach().to("cpu", torch.float64):
        z = frame@q.T
        pairs.append((z[:, None]-z[None]).square().sum(-1)[off])
    return float(torch.cat(pairs).median().sqrt())


def pixel_tokens(frames: Tensor, *, grid: int = 16, cell: int = 4) -> Tensor:
    """非 JEPA 对照一：像素 patch。frames [B,F,C,H,W]（F 帧一组，同 V-JEPA 的 tubelet；值域任意），H、W 是 grid 的整数倍。
    每个 patch 面积平均到 cell×cell，按 (帧, 通道, 行, 列) 摊平：[B, grid², F·C·cell²]，行优先（p = y·grid + x，和 regular_grid 同序）。"""
    if not isinstance(frames, Tensor) or frames.ndim != 5:
        raise ValueError("frames must be [B, F, C, H, W]")
    b, f, c, h, w = frames.shape
    if h % (grid*cell) or w % (grid*cell):
        raise ValueError("H and W must be multiples of grid*cell")
    x = functional.adaptive_avg_pool2d(frames.reshape(b*f, c, h, w).float(), (grid*cell, grid*cell))
    x = x.reshape(b, f, c, grid, cell, grid, cell).permute(0, 3, 5, 1, 2, 4, 6)
    return x.reshape(b, grid*grid, f*c*cell*cell).contiguous()


def random_projection_tokens(tokens: Tensor, *, out_dim: int = 1408, seed: int = 2711) -> Tensor:
    """非 JEPA 对照二：固定随机投影（不训练）。逐 token z ↦ GELU(z A)·√2，A ~ N(0, 1/E) [E, out_dim]，种子固定。
    宽度和 V-JEPA 2 相同（1408），所以和 JEPA 特征比时核的参数量、读入读出形状都一样；非线性让它不只是像素的线性重排。
    它只控制“维度和尺度”，不带任何学到的东西。"""
    if not isinstance(tokens, Tensor) or tokens.ndim != 3:
        raise ValueError("tokens must be [B, N, E]")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(tokens.shape[2], out_dim, generator=generator, dtype=torch.float32)/math.sqrt(tokens.shape[2])
    return functional.gelu(tokens.float()@a.to(tokens.device))*math.sqrt(2.)


def feature_tokens(source: str, frames: Tensor, *, grid: int = 16, cell: int = 4, out_dim: int = 1408, seed: int = 2711) -> Tensor:
    """FEATURE_SOURCES 两种非 JEPA 特征的统一入口（JEPA 特征照旧读正式特征缓存）。"""
    if source not in FEATURE_SOURCES:
        raise ValueError(f"source must be one of {FEATURE_SOURCES}")
    pixels = pixel_tokens(frames, grid=grid, cell=cell)
    return pixels if source == "pixel" else random_projection_tokens(pixels, out_dim=out_dim, seed=seed)


# ---------- 自检 ----------

def composition_defect(kernel: POJEPA, raw_z: Tensor, first: ActionSegments, second: ActionSegments, whole: ActionSegments,
                       tau: Tensor, sigma: Tensor, grid: GridSpec) -> Tensor:
    """‖Φ_σ(Φ_τ Z) − Φ_{τ+σ} Z‖ / ‖Φ_{τ+σ} Z − Z‖ 逐样本 [B]（float64）。whole 是 first、second 接起来的控制。
    携带算子沿预测往下传（LF-1）。演示每个验证点报这个数；切点在 0.25 周期网格上时应在 float32 舍入内为 0。"""
    with torch.no_grad():
        direct = kernel(raw_z, whole, tau+sigma, grid)
        middle = kernel(raw_z, first, tau, grid)
        if carried_operator(middle) is None:
            raise ValueError("the kernel must carry its operator (lifted flow on)")
        composed = kernel(middle, second, sigma, grid)
    gap = (composed-direct).double().flatten(1).norm(dim=1)
    return gap/(direct-raw_z).double().flatten(1).norm(dim=1).clamp_min(1e-30)


def grid_transfer_defect(kernel: POJEPA, raw_z: Tensor, controls: ActionSegments, duration: Tensor,
                         transfer: SpatialTransfer) -> Tensor:
    """‖R Φ(Z) − Φ(R Z)‖ / ‖R Φ(Z) − R Z‖ 逐样本 [B]（float64）：换网格的缺陷（空间是近似、不是构造，报出来看大小）。"""
    with torch.no_grad():
        fine = apply_spatial_transfer(kernel(raw_z, controls, duration, transfer.source), transfer)
        coarse_z = apply_spatial_transfer(raw_z, transfer)
        coarse = kernel(coarse_z, controls, duration, transfer.target)
    return (fine-coarse).double().flatten(1).norm(dim=1)/(fine-coarse_z).double().flatten(1).norm(dim=1).clamp_min(1e-30)

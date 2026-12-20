"""图1的逐 token 投影与完整 Z→Z 预测器。

P_in/P_out 为 1408↔64 线性投影，采用 Xavier uniform 与零偏置（S28b 的 P_out 零初始化已于 2026-12-14 删除，CLEAN）。
每次完整 Phi 重建图谱和上下文；零时长也经谱投影与读出，不强制恒等。
C3（方案 B，dynamics.complement="shared"）：积分状态是 [C; R]，C0 = Psi^T X、R0 = X - Psi Psi^T X（Y0 = X，不丢信息），
读出合成 Y = Psi C + R；complement="none" 时与以前逐位相同。
INV（2026-11-30，Jerry 决策卡定方案一，`eval-protocol/2026-11-30_lossless-consistency-design.md`）：读入读出互逆开关
readout_inverse。"off"（默认）时 P_in/P_out 仍是两个独立的 nn.Linear，参数、随机数、前向和梯度与以前逐位相同；
"a"/"b" 时读出矩阵按参数化恒为读入矩阵的右逆 W_in W_out = I（硬约束，不是正则）：
  U = qr(A) 的 Q（列按 R 对角线符号翻正，UᵀU = I），S = diag(exp(s))，
  W_in = S Uᵀ，W_out = [U + (I − UUᵀ)G] S⁻¹，于是 W_in W_out = S UᵀU S⁻¹ + S Uᵀ(I − UUᵀ) G S⁻¹ = I。
  (a)：S = I、G = 0，即 W_in = Uᵀ、W_out = U；(b)：S、G 都可学。
残差读出下互逆使 raw 重启 P_in(Φ_τ(Z)) = X_0 + (Y_τ − Y_0) 在 float32 舍入误差内成立（补空间时就是 Y_τ），
被换掉的只有上下文（图谱、A、B、F 的条件）。这只是参数化；它不保证论文假设 5.1 的 Lipschitz 条件。
PAINT（2026-12-04，Jerry 决策卡定“直接加入、不做开关”，`unified-plan/painter/2026-12-04_painter-plan.md`）：限放大结构（BE）
的读出固定带一个跨 token 的非线性画图部分（Painter），没有开关：
  Ẑ = Z + W_out(Y_τ − Y_0) + Π[ρ_p(τ)·D − ρ_e(τ)·Z]，Π = I − UUᵀ（BE 下不建自由读出 G，W_out = U S⁻¹，W_out W_in = UUᵀ），
  D = Painter(Z, Y_τ, Y_τ − Y_0, token 坐标, τ)，ρ(τ) = 1 − exp(−r τ)，r = softplus(可学标量)，画图、擦除各一个。
W_in Π = 0，所以 raw 重启 P_in(Ẑ) = X_0 + (Y_τ − Y_0) 照旧成立（画图部分只写读入看不见的方向）；ρ(0) = 0，零时长仍逐位恒等。
画图部分不看动作。旧 BE 检查点（不带画图部分）由 full-model 5a343d8 读；本版读到会报 PAINTER_LEGACY_MARK。
B1 动作响应通道（2026-12-06，默认关；`unified-plan/audit/2026-12-05_cutoff-and-action-path-alternatives.md` §2.3，
原型 `unified-plan/action-response/2026-12-05_action-response-prototype-results.md`，docs/segments/B1.md）：画图部分规格里
有 action_response 键（"on" 或对照 "noprop"）时，动力学在同一次积分里顺带算响应态 S_τ（dynamics.py 模块说明），画图部分的
token 输入多一项 Linear_S(κ·S_τ)：
  token = Z R + Linear([Y_τ, Y_τ − Y_0]) + Linear_S(κ·S_τ) + Linear(坐标傅里叶特征) + Linear(τ)，
Linear_S 是 d→w、不带偏置（零动作时这一项恰好为 0），κ = 1/action_path_budget（默认预算 0.05 时 κ = 20），固定、不学、
不随数据定。动作仍然只进物理算子 B(X)a：到达画图部分的动作信息只经 Y_τ 和 S_τ 两路，都是 𝒜、B 算出来的；S 不反馈进状态，
命题 1、2 和 0.05 的预算不变；梯度经 S 照常回到 B 和 𝒜（不停梯度）。多出的 d·w 个参数从画图部分的前馈宽度里扣回
（action_response_feedforward），总参数仍配同一个 TF。键不在时（默认）不建 Linear_S、不算 S，参数、随机数、前向和以前逐位相同。
LF 整体流结构（2026-12-14，Jerry 卡上定全套；方案 `unified-plan/formal-method/2026-12-14_formal-method-proposal.md` §2；
默认关：dynamics.config.lifted_flow = "off" 时参数、随机数、前向和以前逐位相同，预测上不挂任何东西）。打开时（"on"/"drive"）：
  LF-1 算子取自观测、沿预测携带：图谱 (Ψ, λ, λ_⊥) 只从真实观测建；返回的预测张量上挂着这次用的算子（CarriedOperator，
    CARRIED_OPERATOR_ATTRIBUTE），把这个预测原样再喂给 forward 时沿用它、不从预测帧重建；也可以 forward(..., operator=…) 显式给。
    直接预测时图谱本来就取自起点帧，所以直接预测和不携带时逐位相同。只携带算子，不携带任何状态（帧、潜在状态、X_0）。
    任何新张量（切片、拼接、clone、池化、搬设备）都不带这个属性，按观测处理（重新建图）——这正是诊断量“重锚缺陷”的接法。
  LF-2 动力学只读当前状态和算子（dynamics.py 模块说明 LF）。
  LF-3 流读出：Ẑ_t = Z + W_out(Y_t − Y_0) + Π[G(Y_t) − G(Y_0)] − ρ_e(t)·Π[Z − G(Y_0)]，Π = I − UUᵀ，
    G = Painter.flow_field：同规格的跨 token Transformer，输入只有潜在状态场 Y 和 token 坐标（不读帧、τ、动作），输出 R·head(h) + c。
    没有画图门 ρ_p；擦除门 ρ_e(t) = 1 − e^{−rt} 满足 (1 − ρ_e(τ))(1 − ρ_e(σ)) = 1 − ρ_e(τ + σ)。检查：t = 0 时 G 项逐位相消、
    ρ_e(0) = 0，Ẑ = Z 逐位成立；W_in Π = 0，重启 P_in(Ẑ_τ) = X_0 + (Y_τ − Y_0) 照旧；从 Ẑ_τ 接着预测时残差
    Π[Ẑ_τ − G(Y_τ)] = (1 − ρ_e(τ))·Π[Z − G(Y_0)]，再乘 (1 − ρ_e(σ)) 正好接上，G 项伸缩相消。所以携带算子、积分步落在同一网格上时
    整条输出满足 Φ_{τ+σ} = Φ_σ∘Φ_τ（float32 下只差舍入；tests/test_lf_lifted_flow.py）。
  B1 动作响应通道和 LF 不相容（响应态 S 不在预测帧里），LF 下拒绝；对应的“大的线性动作响应”由 lifted_flow="drive" 的模态驱动给。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional

from . import update_cache
from .actions import ActionSegments
from .dynamics import DynamicsContext, IntegrationResult, IntegratorConfig, ModalDynamics
from .geometry import GridSpec
from .spectral import GraphSpectrum, SpectralResult, modal_analysis, modal_synthesis


# INV：读入读出互逆的取法。"off" = 原来的两个独立 nn.Linear；"a" = W_in = Uᵀ、W_out = U；"b" = 带尺度 S 和自由读出 G。
READOUT_INVERSES = ("off", "a", "b")


# SCALE：读入读出（和动力学状态）允许的宽度：第一轮 64，规模档位 10m、30m 用 128、256（configs/train/scale.yaml）
DYNAMIC_DIMS = (64, 128, 256, 512)


@dataclass(frozen=True)
class ProjectionConfig:
    """无量纲投影通道配置：编码器宽 E，动力学宽固定 64。

    生产 E=1408；小 E 仅用于合成测试。
    """

    encoder_dim: int
    dynamic_dim: int
    # v4：readout="residual" 时 Z_hat=Z+P_out(Psi C_tau)-P_out(Psi C_0)，零时长严格恒等；
    # "direct" 保持一轮 Z_hat=P_out(Psi C_tau)。
    readout: str = "direct"
    # INV：读入读出互逆（模块说明）。只接残差读出（直接读出下重启多出一个偏置常数项，互逆也恢复不了潜在状态）。
    readout_inverse: str = "off"

    def __post_init__(self) -> None:
        """分配参数前拒绝布尔数、非整数和未约定宽度。"""
        if type(self.readout_inverse) is not str or self.readout_inverse not in READOUT_INVERSES:
            raise ValueError(f"readout_inverse must be one of {READOUT_INVERSES}")
        if self.readout_inverse != "off" and self.readout != "residual":
            raise ValueError("readout_inverse needs the residual readout (with a direct readout the restart keeps a bias offset)")
        if self.readout not in ("direct", "residual"):
            raise ValueError("readout must be 'direct' or 'residual'")
        if type(self.encoder_dim) is not int or self.encoder_dim <= 0:
            raise ValueError("encoder_dim must be a positive integer")
        if type(self.dynamic_dim) is not int or self.dynamic_dim not in DYNAMIC_DIMS:
            # SCALE：第一轮固定 64；规模档位（configs/train/scale.yaml）另用 128、256，POJEPA 构造时核它和动力学的 dynamic_dim 相同
            raise ValueError(f"dynamic_dim must be one of the registered widths {DYNAMIC_DIMS} (64 in the first-round protocol)")
        if self.readout_inverse != "off" and self.encoder_dim < self.dynamic_dim:
            raise ValueError("readout_inverse needs encoder_dim >= dynamic_dim (W_in W_out = I needs a full-row-rank W_in)")


@dataclass(frozen=True)
class QueryContext:
    """单次 Phi 起点的工作量，仅本次查询或内部续算有效。

    X [B,N,64]、C0 [B,K,64]（complement="shared" 时是 [C0; R0] [B,K+N,64]）为模型 float32 并保留梯度；grid 为 CPU
    float64，谱 lambda/Psi 无梯度，g/A/B/两偏置保留图。字段只读，不跨优化步缓存。
    """

    projected: Tensor
    grid: GridSpec
    spectrum: SpectralResult
    initial_coefficients: Tensor
    dynamics: DynamicsContext
    # INV：互逆时本次 Φ 的有效 (W_in [64,E], W_out [E,64])，两次读出共用这里的 W_out；关时为 None
    projection: tuple | None = None
    # PAINT：带画图部分时读入行空间的正交基 U [E,d]（第一轮 d = 64；Π = I − UUᵀ），和 projection 用同一个 basis、同样确定的 QR 重复算出（不是共享一次分解的结果）；不带时为 None
    readout_basis: Tensor | None = None


@dataclass(frozen=True)
class PredictionTrace:
    """同次实际预测和诊断，使用后释放计算图。

    raw_prediction [B,N,E]、synthesized [B,N,64] 为模型 float32；query 与
    integration 保存起点和实际积分量，逐步快照仅 collect_trace 时保留。
    式15重启只接 raw_prediction，不接整个 trace 或隐藏状态。
    """

    raw_prediction: Tensor
    query: QueryContext
    integration: IntegrationResult
    synthesized: Tensor
    # B1：动作响应通道开着时响应态的 token 场 S_τ [B,N,64]（画图部分实际读到的那一个，乘 κ 之前）；关时 None。不设默认值
    response: Tensor | None


# LF：模型把每次预测用的算子挂在返回的预测张量上的属性名（只在整体流结构下挂）。接着预测时 forward 收到的正是这个张量对象，
# 就沿用它的算子；任何新张量（切片、拼接、clone、池化、搬设备）都没有这个属性，按观测处理（重建图谱）。
CARRIED_OPERATOR_ATTRIBUTE = "_po_jepa_carried_operator"


@dataclass(frozen=True)
class CarriedOperator:
    """LF-1：取自一次真实观测的算子（图谱 Ψ、λ、λ_⊥ 及诊断量，SpectralResult，全部无梯度）和它所在的网格。
    沿整条预测携带，直到下一次真实观测；不含任何状态（帧、潜在状态、X_0）。"""

    spectrum: SpectralResult
    grid: GridSpec
    # CTX：沿预测携带的调制日程（scene_context.SceneSchedule：从观测推断的 ξ、这一段终点的绝对时间）；CTX 关时 None
    scene: object | None = None


def carried_operator(raw: Tensor) -> CarriedOperator | None:
    """LF：模型挂在自己的预测上的算子；raw 不是本模型在整体流结构下返回的预测时为 None。"""
    operator = getattr(raw, CARRIED_OPERATOR_ATTRIBUTE, None) if isinstance(raw, Tensor) else None
    return operator if isinstance(operator, CarriedOperator) else None


def _same_grid(first: GridSpec, second: GridSpec) -> bool:
    return (first.height, first.width) == (second.height, second.width) and torch.equal(first.coords, second.coords)


def inverse_projection_weights(basis: Tensor, log_scale: Tensor | None, free: Tensor | None) -> tuple:
    """INV：互逆读入读出的有效矩阵 (W_in [d,E], W_out [E,d])，W_in W_out = I。

    basis A [E,d]（E ≥ d，满列秩）；log_scale s [d] 或 None（S = I）；free G [E,d] 或 None（G = 0）。
    U = A 的薄 QR 的 Q，每列乘 R 对角元的符号（对满秩 A 唯一且光滑，和 A 的列正缩放无关）；S = diag(exp(s))；
    W_in = S Uᵀ，W_out = [U + G − U(UᵀG)] S⁻¹。全程 float64 计算再转回 basis 的精度，梯度经 QR 传回 A、s、G。
    G 平行于 U 的分量不进 W_out（梯度为 0）。
    """
    # SPEED：一次训练更新之内三种取法共用同一个 QR，整个结果也按参数复用（update_cache；不在 train_step 里时照旧每次现算）
    return update_cache.reuse("inverse_projection", (basis, log_scale, free),
                              lambda: _inverse_projection_weights(basis, log_scale, free))


def _signed_basis(basis: Tensor) -> Tensor:
    """U = A 的薄 QR 的 Q，每列乘 R 对角元的符号（float64，带梯度）。"""
    a = basis.double()
    q, r = torch.linalg.qr(a, mode="reduced")
    diagonal = torch.diagonal(r).detach()
    if not torch.isfinite(diagonal).all():                      # ACTS1: a non-finite basis says so in the message
        raise ValueError("readout inverse basis QR is nonfinite")
    if bool((diagonal == 0).any()):
        raise ValueError("readout inverse basis must have full column rank")
    return q*torch.where(diagonal < 0, -torch.ones_like(diagonal), torch.ones_like(diagonal))


def _inverse_projection_weights(basis: Tensor, log_scale: Tensor | None, free: Tensor | None) -> tuple:
    dtype = basis.dtype
    u = update_cache.reuse("signed_basis", (basis,), lambda: _signed_basis(basis))
    w_out = u if free is None else u+(free.double()-u@(u.transpose(0, 1)@free.double()))
    w_in = u.transpose(0, 1)
    if log_scale is not None:
        scale = torch.exp(log_scale.double())
        w_in, w_out = scale[:, None]*w_in, w_out/scale[None, :]
    return w_in.to(dtype), w_out.to(dtype)


# INV-fix1（Codex INV1 第 1 条）：互逆的有效域。精确算术里 W_in W_out = I 恒成立，但前向用的是转回 float32 的两个矩阵，
# 尺度 S 各分量差得越远，舍入误差被放大得越多（约按 S_i/S_j）：log S 分布在 ±4 内时 ‖W_in W_out − I‖₂ ≈ 3e-5，±5 时 2e-4，
# ±10 时 O(1)（E=1408、d=64 实测）。重启失真的相对大小不超过 ‖W_in W_out − I‖₂。三处核这个量，超过门槛就报错：
# 训练的每个验证点（runtime.comparison._selection，存检查点之前；快照 readout_restart.json 留作证据）、同版读检查点
# （runtime.training.load_checkpoint：续训、评测）、跨版本读检查点（runtime.addon.v7load.load_v7_selected，Codex INV1-fix1）。
# 不开互逆时这个量是 0.1～1 的量级。
INVERSE_IDENTITY_TOLERANCE = 1e-4
INVERSE_LOST_MARK = "读入读出互逆精度失效"      # tools/run_jobs.py 的 DETERMINISTIC_MARKS 认这几个字：确定性失败，不自动续训


def readout_identity_defect(model) -> float:
    """实际前向用的 float32 有效矩阵的合成 W_in W_out 离 I 多远：‖W_in W_out − I‖₂，在 CPU 上用 float64 算。只读，不耗随机数。"""
    with torch.no_grad():
        w_in, w_out = (w.detach().to(device="cpu", dtype=torch.float64) for w in model.projection_weights())
        defect = w_in@w_out-torch.eye(w_in.shape[0], dtype=torch.float64)
        return torch.linalg.matrix_norm(defect, 2).item()


def require_readout_inverse(model) -> float:
    """INV-fix1：互逆开时，有效矩阵的合成离 I 超过 INVERSE_IDENTITY_TOLERANCE（或不是有限值）就报错；返回这个量。
    互逆关（或不是 PO-JEPA）时不核，返回 None。"""
    if getattr(model, "readout_inverse", "off") == "off":
        return None
    defect = readout_identity_defect(model)
    if not math.isfinite(defect):                               # ACTS1: a non-finite defect says so in the message
        raise ValueError(f"{INVERSE_LOST_MARK}：float32 有效矩阵的 ‖W_in W_out − I‖₂ is nonfinite ({defect})")
    if defect > INVERSE_IDENTITY_TOLERANCE:
        scale = getattr(model.p_in, "log_scale", None)
        spread = "" if scale is None else f"；log S 的范围 [{scale.min().item():.3g}, {scale.max().item():.3g}]"
        raise ValueError(f"{INVERSE_LOST_MARK}：float32 有效矩阵的 ‖W_in W_out − I‖₂ = {defect:.3e}，超过门槛 "
                         f"{INVERSE_IDENTITY_TOLERANCE:g}{spread}（重启失真不再可忽略）")
    return defect


def INVERSE_INITIAL_LOG_SCALE(encoder_dim: int, dynamic_dim: int) -> float:
    """INV (b)：log S 的初值 ½·log(2E/(E+d))，即 Xavier uniform 行范数的均方根（不看实际抽样，确定的常数）。"""
    return 0.5*math.log(2*encoder_dim/(encoder_dim+dynamic_dim))


class InverseReadIn(nn.Module):
    """INV：互逆时的 P_in 参数容器：basis A [E,64]、(b) log_scale s [64]、bias b_in [64]（注册顺序即参数顺序）。

    weight 属性是有效 W_in = S Uᵀ（每次读都重算，给只读用途：设备、诊断、谱范数）；前向由 POJEPA 传入同次的有效矩阵。
    """

    def __init__(self, encoder_dim: int, dynamic_dim: int, basis: Tensor, oblique: bool) -> None:
        super().__init__()
        self.in_features, self.out_features = encoder_dim, dynamic_dim
        self.basis = nn.Parameter(basis)
        if oblique:
            # S 的初值取 Xavier uniform 行范数平方的期望 E·2/(E+d) 的平方根（E=1408、d=64 时约 1.383），使 X = S UᵀZ 的尺度
            # 和关时 Xavier 的 P_in 同量级（统一方案 2026-11-30）
            self.log_scale = nn.Parameter(torch.full((dynamic_dim,), INVERSE_INITIAL_LOG_SCALE(encoder_dim, dynamic_dim),
                                                     device="cpu", dtype=torch.float32))
        else:
            self.register_parameter("log_scale", None)
        self.bias = nn.Parameter(torch.zeros(dynamic_dim, device="cpu", dtype=torch.float32))

    @property
    def weight(self) -> Tensor:
        return inverse_projection_weights(self.basis, self.log_scale, None)[0]

    def forward(self, x: Tensor, weight: Tensor | None = None) -> Tensor:
        return functional.linear(x, self.weight if weight is None else weight, self.bias)


class InverseReadOut(nn.Module):
    """INV：互逆时的 P_out 参数容器：(b) free G [E,64]、bias b_out [E]（残差读出里两次相消，梯度恒为 0，和原 p_out.bias 相同）。

    W_out 还要用 P_in 的 A、s：只保存对读入模块的普通引用（不注册成子模块，state_dict 里不重复）。
    """

    def __init__(self, encoder_dim: int, dynamic_dim: int, read_in: InverseReadIn, free: Tensor | None) -> None:
        super().__init__()
        self.in_features, self.out_features = dynamic_dim, encoder_dim
        object.__setattr__(self, "_read_in", read_in)
        if free is not None:
            self.free = nn.Parameter(free)
        else:
            self.register_parameter("free", None)
        self.bias = nn.Parameter(torch.zeros(encoder_dim, device="cpu", dtype=torch.float32))

    @property
    def weight(self) -> Tensor:
        return inverse_projection_weights(self._read_in.basis, self._read_in.log_scale, self.free)[1]

    def forward(self, x: Tensor, weight: Tensor | None = None) -> Tensor:
        return functional.linear(x, self.weight if weight is None else weight, self.bias)


# PAINT：画图部分的固定规格（不是协议参数、没有开关；检查点 model_config.projection.painter 原样记下）。
# 宽 32、4 层、4 头、前馈 80：BE（K16c + 互逆 b）去掉 G 后总参数 228,165，和预登记选出的 TF（228,064）差 0.04%，三个候选里仍选它。
PAINTER_SPEC = dict(width=32, layers=4, heads=4, feedforward=80, frequencies=(1, 2, 4, 8),
                    paint_rate_init=math.log(2.), erase_rate_init=-math.log(.99))
PAINTER_LEGACY_MARK = "检查点早于画图部分"   # 旧 BE 检查点读进带画图部分的模型时的报错前缀
# B1：画图部分规格里的可选键 action_response 的取值（不在 = 关）。"on" = 响应态 S（带传播算子）；"noprop" = 对照 S⁰（去掉传播算子，
# 原型的 c0 臂，量“动作经物理传播”这句话能不能写）
ACTION_RESPONSES = ("on", "noprop")
# SSTR（2026-12-15，统一方案 §2.2 (a)、§7；跨网格报告 §0 第 4 条；docs/segments/SSTR.md）：画图部分规格里的可选键 position_band（不在 = 关）。
# "nyquist" = 位置傅里叶特征按网格去混叠：某一轴有 n 个 token 时，频率 f > n/2 的那一轴的 sin、cos 两个通道置 0（position_features）。
# 16×16 上 (1, 2, 4, 8) 都 ≤ 8，一个不屏蔽，前向逐位不变；12×12、8×8 上屏蔽 f = 8（原来 8×8 上是常数 sin 0、cos −1，12×12 上冒充 f = 4、
# cos 反号）。f = n/2 本身保留：在格点中心采样时 cos 恰为 0、sin 是棋盘格，和细网格 16→8 块平均后的值只差 sinc 衰减 cos(π/8)。
# 只改输入特征，不改参数（Linear 的形状和初值不变，被屏蔽的列在粗网格上不起作用）。
POSITION_BANDS = ("nyquist",)
# SSTR2（2026-12-15，统一方案 §2.4；docs/segments/SSTR2.md）：画图部分规格里的可选键 coarse_moments（不在 = 关）。"dipole" = 粗支输入
# 除了块平均再带块内一阶矩（geometry.block_moments，只在 2×2 块平均出来的粗网格上有）：
#   X_0 = P_in(mean) + (m_x W_inᵀ) Λ_x + (m_y W_inᵀ) Λ_y，Λ_x、Λ_y ∈ R^{d×d} 满秩矩阵、零初始化（MomentReadIn，参数 moment_reader.gain
#   [2, d, d]，建在所有参数之后）。
# 同一个 W_in（不带偏置，矩是差分）；Λ = 0 时逐位不变；不给矩（16×16、12×12、原生分辨率）时不做任何运算。
# 用 d×d 而不是逐通道（方案总负责线程 12-15 定）：逐通道系数只能缩放每个通道自己的内容，能不能分出块内正负号取决于 W_in 把位置信号摊在
# 哪些通道上（合成正对照：PCA 读入收回 8%，同一读入旋转通道后 98%）；满秩矩阵吸收读入的任意旋转，和基底无关。
# 读法限制（文档 §2）：重启恒等式在粗支上差一个矩项，LF 下粗网格两步组合不再逐位等于一步，所以粗支只走“从池化观测出发的一步”。
COARSE_MOMENTS = ("dipole",)


class MomentReadIn(nn.Module):
    """SSTR2：块内一阶矩的读入 Σ_k (M_k Wᵀ) Λ_k，Λ = gain [2, d, d] 零初始化（COARSE_MOMENTS 说明）。做成子模块而不是 POJEPA/TF 上的
    直接参数：nn.Module 先列自己的直接参数再列子模块，子模块建在最后，参数名 moment_reader.gain 才排在最后（前面的顺序不变）。
    主结构和 TF 臂共用这一个类（W 分别是有效 W_in、TF 的 P_in 权重，都不带偏置）。"""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(2, width, width, device="cpu", dtype=torch.float32))
        self.grad_calls = 0     # 开着梯度时调用的次数（不是状态）：训练步据此区分“这步没有矩支路”和“调了却断了梯度”（Codex SSTR2 P1-1）

    def forward(self, moments: Tensor, reference: Tensor, weight: Tensor) -> Tensor:
        """moments [B,2,N,E]（和 reference [B,N,E] 同 batch、token、宽、dtype、device，有限），weight [d,E] → [B,N,d]。"""
        if not isinstance(moments, Tensor) or moments.shape != (reference.shape[0], 2, *reference.shape[1:]):
            raise ValueError("moments must be [B, 2, N, E] matching the coarse input")
        if moments.dtype != reference.dtype or moments.device != reference.device or not torch.isfinite(moments).all():
            raise ValueError("moments must be finite and share the coarse input's dtype and device")
        if torch.is_grad_enabled():
            self.grad_calls += 1
        return torch.matmul(torch.matmul(moments, weight.transpose(0, 1)), self.gain[None]).sum(dim=1)


def action_response_feedforward(spec: dict, dynamic_dim: int) -> int:
    """B1：Linear_S 多出 d·w 个参数，从画图部分每层前馈宽度里扣 Δf = floor(d·w / (L·(2w + 1)) + 1/2)（每层前馈每宽 1 有
    2w + 1 个参数：linear1 的 w 个权重和 1 个偏置、linear2 的 w 个权重），返回扣后的前馈宽度。各档的总参数和不开时差在 0.1% 以内，
    仍选中同一个 TF（tests/test_action_response.py 逐档核；tools/scale_table.py --action-response 出表）。"""
    width, layers, feedforward = spec["width"], spec["layers"], spec["feedforward"]
    cut = math.floor(dynamic_dim*width/(layers*(2*width+1))+.5)
    if cut >= feedforward:
        raise ValueError("the action response channel does not fit into the painter's feedforward width")
    return feedforward-cut


def lifted_flow_parameter_change(spec: dict, dynamics: dict, lifted_flow: str) -> int:
    """LF：整体流结构相对现结构少掉的参数数（正数 = 少了）。d = dynamic_dim，w = 画图部分宽，h_a = action_hidden_width：
    流读出 G 的 latent 只读 Y（少 d·w 个权重），没有时长输入（少 w）和画图门（少 1）；动力学残差第一层不读 X_0（少 h_a·d）。
    drive 另加模态驱动 β：1 → h_β → d·m（h_β = spectral_bias_width，多 h_β + h_β + h_β·d·m + d·m）。"""
    d, w, m = dynamics["dynamic_dim"], spec["width"], dynamics["action_dim"]
    removed = d*w+w+1+dynamics["action_hidden_width"]*d
    if lifted_flow == "drive":
        h = dynamics["spectral_bias_width"]
        removed -= 2*h+h*d*m+d*m
    elif lifted_flow != "on":
        raise ValueError("lifted_flow must be 'on' or 'drive' here")
    return removed


def lifted_flow_feedforward(spec: dict, dynamics: dict, lifted_flow: str) -> int:
    """LF：把 lifted_flow_parameter_change 个参数补回画图部分每层的前馈宽度（和 B1 的 action_response_feedforward 同一个换算：每层前馈
    每宽 1 有 2w + 1 个参数），Δf = floor(Δ / (L·(2w + 1)) + 1/2)，返回补后的前馈宽度。各档的总参数和现结构差在 0.1% 以内，仍选中
    同一个 TF（tests/test_lf_lifted_flow.py 逐档核）。"""
    width, layers, feedforward = spec["width"], spec["layers"], spec["feedforward"]
    change = lifted_flow_parameter_change(spec, dynamics, lifted_flow)
    result = feedforward+math.floor(change/(layers*(2*width+1))+.5)
    if result <= 0:
        raise ValueError("the lifted-flow parameter change does not fit into the painter's feedforward width")
    return result


def _softplus_inverse(value: float) -> float:
    """softplus(x) = value 的 x（value > 0），float64 精确到舍入。"""
    return value+math.log(-math.expm1(-value))


def painter_parameter_names(layers: int, action_response: bool = False, flow: bool = False) -> list:
    """PAINT：画图部分的参数名和注册顺序（runtime.training._parameters 锁定用）。B1：开着时 Linear_S 的权重在最后。
    LF：流读出 G 没有画图门 paint_rate 和时长输入 duration（latent 只读 Y，形状不同、名字相同）。"""
    if flow and action_response:
        raise ValueError("the lifted-flow painter has no action response channel")
    names = (["read", "offset", "erase_rate", "latent.weight", "latent.bias", "position.weight"] if flow else
             ["read", "offset", "paint_rate", "erase_rate", "latent.weight", "latent.bias", "position.weight", "duration.weight"])
    for i in range(layers):
        names += [f"body.layers.{i}.{n}" for n in (
            "self_attn.in_proj_weight", "self_attn.in_proj_bias", "self_attn.out_proj.weight", "self_attn.out_proj.bias",
            "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias",
            "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias")]
    return names+["head.weight", "head.bias"]+(["response.weight"] if action_response else [])


def position_features(coords: Tensor, frequencies: tuple, band: tuple | None = None) -> Tensor:
    """token 中心坐标 [N,2]（[0,1]）→ [x, y] 接各频率的 [sin(2πf x), sin(2πf y), cos(2πf x), cos(2πf y)]，[N, 2 + 4·len(f)]。
    连续坐标的函数，任何网格都能用（空间一致性的粗网格分支照样算）。
    SSTR：band = (width, height)（x、y 两轴的 token 数）时按网格去混叠：f > width/2 的 x 通道、f > height/2 的 y 通道置 0
    （POSITION_BANDS）；没有要屏蔽的频率时不做任何运算，和 band=None 逐位相同。"""
    parts = [coords]
    for f in frequencies:
        angle = 2*math.pi*f*coords
        sine, cosine = torch.sin(angle), torch.cos(angle)
        if band is not None:
            keep = [2*f <= n for n in band]
            if not all(keep):
                mask = torch.tensor(keep, dtype=coords.dtype, device=coords.device)
                sine, cosine = sine*mask, cosine*mask
        parts += [sine, cosine]
    return torch.cat(parts, dim=-1)


class Painter(nn.Module):
    """PAINT：跨 token 的非线性画图部分 D = Painter(Z, Y_τ, Y_τ − Y_0, 坐标, τ)，输出 [B,N,E]（POJEPA 再投到 Π 方向、乘门）。

    读写共用一个矩阵 R [E,w]（绑定权重）：输入 Z R，输出 R·head(h) + c。h 由 w 宽、L 层的标准 Transformer 编码层
    （和 TF 基线同一种层：GELU、后归一化、无 dropout）在全部 token 上做自注意力得到；token 输入 =
    ZR + Linear([Y_τ, Y_τ − Y_0]) + Linear(坐标傅里叶特征) + Linear(τ)。不看动作：关于动作和未来的一切只经内部状态 Y_τ。
    head 和 c 零初始化，所以初始时 D = 0。两个门的速率（softplus 前的标量）也存在这里。
    B1：spec 有 action_response 键时另建 Linear_S（d→w，不带偏置，PyTorch 默认初始化，建在最后：规格相同时前面各参数的初值不变；
    正式协议同时削减前馈宽度，那时 linear1、linear2 的形状和初值都和关时不同），
    token 输入多一项 Linear_S(response_scale·S_τ)（模块说明）；没有这个键时不建、forward 不收 response。
    """

    def __init__(self, encoder_dim: int, dynamic_dim: int, spec: dict, response_scale: float | None = None,
                 *, flow: bool = False) -> None:
        super().__init__()
        width, self.frequencies = spec["width"], tuple(spec["frequencies"])
        # SSTR：位置特征按网格去混叠（规格里有 position_band 键时；不在 = 关，和以前逐位相同）
        self.position_band = spec.get("position_band")
        if self.position_band is not None and self.position_band not in POSITION_BANDS:
            raise ValueError(f"painter position_band must be one of {POSITION_BANDS} (leave the key out to switch it off)")
        # LF：flow=True 时是流读出的 G(Y)（模块说明 LF-3）：不建画图门和时长输入，latent 只读 Y（d → w），R 只当写出矩阵
        self.flow = flow
        read = torch.empty(encoder_dim, width, device="cpu", dtype=torch.float32)
        nn.init.xavier_uniform_(read, gain=1.)
        self.read = nn.Parameter(read)
        self.offset = nn.Parameter(torch.zeros(encoder_dim, device="cpu", dtype=torch.float32))
        if not flow:
            self.paint_rate = nn.Parameter(torch.tensor(_softplus_inverse(spec["paint_rate_init"]), device="cpu", dtype=torch.float32))
        self.erase_rate = nn.Parameter(torch.tensor(_softplus_inverse(spec["erase_rate_init"]), device="cpu", dtype=torch.float32))
        self.latent = nn.Linear((1 if flow else 2)*dynamic_dim, width, device="cpu", dtype=torch.float32)
        self.position = nn.Linear(2+4*len(self.frequencies), width, bias=False, device="cpu", dtype=torch.float32)
        if not flow:
            self.duration = nn.Linear(1, width, bias=False, device="cpu", dtype=torch.float32)
        layer = nn.TransformerEncoderLayer(width, spec["heads"], spec["feedforward"], dropout=0., activation="gelu",
                                           batch_first=True, norm_first=False, device="cpu", dtype=torch.float32)
        self.body = nn.TransformerEncoder(layer, spec["layers"], enable_nested_tensor=False)
        self.head = nn.Linear(width, width, device="cpu", dtype=torch.float32)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # B1：动作响应通道（默认规格里没有这个键，不建任何东西；关就是不写这个键，不收 "off"，免得快照多出一个键）
        self.action_response = "off"
        if flow and "action_response" in spec:
            raise ValueError("the lifted-flow painter has no action response channel (B1 does not combine with the lifted flow)")
        if "action_response" not in spec:
            if response_scale is not None:
                raise ValueError("response_scale applies only with the action response channel")
        else:
            if spec["action_response"] not in ACTION_RESPONSES:
                raise ValueError(f"painter action_response must be one of {ACTION_RESPONSES} (leave the key out to switch it off)")
            self.action_response = spec["action_response"]
            if type(response_scale) is float and not math.isfinite(response_scale):   # ACTS1-fix3
                raise ValueError("the action response channel's response_scale is nonfinite")
            if type(response_scale) is not float or response_scale <= 0:
                raise ValueError("the action response channel needs a positive float response_scale")
            self.response_scale = response_scale
            self.response = nn.Linear(dynamic_dim, width, bias=False, device="cpu", dtype=torch.float32)

    def position_features(self, grid: GridSpec) -> Tensor:
        """这一网格的位置傅里叶特征（CPU float64 [N, 2 + 4·len(f)]）。SSTR：position_band = "nyquist" 时按 (width, height) 去混叠。"""
        band = None if self.position_band is None else (grid.width, grid.height)
        return position_features(grid.coords, self.frequencies, band)

    def gates(self, duration: Tensor) -> tuple:
        """(ρ_p, ρ_e) [B]，ρ(τ) = 1 − exp(−softplus(a)·τ)；duration 为 CPU float64 周期，结果是模型精度、模型设备。
        LF：流读出没有画图门，只能用 erase_gate。"""
        if self.flow:
            raise ValueError("the lifted-flow readout has no paint gate (use erase_gate)")
        time = duration.to(device=self.read.device, dtype=self.read.dtype)
        return tuple(-torch.expm1(-functional.softplus(rate)*time) for rate in (self.paint_rate, self.erase_rate))

    def erase_gate(self, duration: Tensor) -> Tensor:
        """ρ_e(τ) [B] = 1 − exp(−softplus(a_e)·τ)，和 gates 的第二个逐位相同（同一个表达式）。满足
        (1 − ρ_e(τ))(1 − ρ_e(σ)) = 1 − ρ_e(τ + σ)（精确算术）。"""
        time = duration.to(device=self.read.device, dtype=self.read.dtype)
        return -torch.expm1(-functional.softplus(self.erase_rate)*time)

    def flow_field(self, state: Tensor, grid: GridSpec) -> Tensor:
        """LF：G(Y) [B,N,E] = R·head(body(Linear(Y) + Linear(坐标傅里叶特征))) + c，只读潜在状态场 Y [B,N,d] 和 token 坐标，
        不读帧、时长和动作。head 零初始化，所以初始时 G ≡ c（读出里的 G(Y_t) − G(Y_0) 为 0）。"""
        if not self.flow:
            raise ValueError("flow_field is the lifted-flow readout G(Y)")
        coords = self.position_features(grid).to(state)
        tokens = self.latent(state)+self.position(coords)[None]
        return self.head(self.body(tokens))@self.read.transpose(0, 1)+self.offset

    def forward(self, raw_z: Tensor, end: Tensor, start: Tensor, grid: GridSpec, duration: Tensor,
                *, response: Tensor | None = None) -> Tensor:
        """raw_z [B,N,E]、end/start = Y_τ/Y_0 [B,N,64]（模型 float32），grid 已知，duration CPU float64 [B]。返回 D [B,N,E]。
        B1：开着时 response 是响应态的 token 场 S_τ [B,N,64]（必须给）；关时必须不给。LF 用 flow_field。"""
        if self.flow:
            raise ValueError("the lifted-flow painter is G(Y): use flow_field")
        coords = self.position_features(grid).to(raw_z)
        time = duration.to(raw_z)[:, None]
        tokens = (raw_z@self.read+self.latent(torch.cat((end, end-start), dim=-1))
                  +self.position(coords)[None]+self.duration(time)[:, None])
        if self.action_response != "off":
            if not isinstance(response, Tensor) or response.shape != end.shape:
                raise ValueError("the action response channel needs the response field S_τ with the shape of Y_τ")
            tokens = tokens+self.response(self.response_scale*response)
        elif response is not None:
            raise ValueError("this painter has no action response channel (response must be None)")
        return self.head(self.body(tokens))@self.read.transpose(0, 1)+self.offset


def _temporal_duration(duration: Tensor, batch: int) -> None:
    """PAINT：画图部分的时长输入是无梯度 CPU float64 [B]、有限、非负（和动力学的 duration 合同相同）。"""
    if (not isinstance(duration, Tensor) or duration.device.type != "cpu" or duration.dtype != torch.float64
            or duration.shape != (batch,) or duration.requires_grad):
        raise ValueError("painter duration must be a CPU float64 [B] without gradient")
    if not torch.isfinite(duration).all():                       # ACTS1-fix3: non-finite and out of range apart
        raise ValueError("painter duration is nonfinite")
    if bool((duration < 0).any()):
        raise ValueError("painter duration must be non-negative")


def require_painter_checkpoint(model_config: dict, model) -> None:
    """PAINT：带画图部分的模型读一个不带画图部分的旧 BE 检查点时，给出明确的报错（指向产生它的代码版本）。"""
    painter = getattr(model, "painter", None)
    stored = model_config.get("projection", {}).get("painter") if isinstance(model_config, dict) else None
    if painter is not None and stored is None:
        raise ValueError(f"{PAINTER_LEGACY_MARK}：这个限放大结构的检查点没有画图部分，是 full-model 5a343d8 及以前的代码存的，"
                         "要用那一版代码读（画图部分是 BE 的固定组成，本版没有不带它的 BE）")


class POJEPA(nn.Module):
    """共享所有网格参数的完整预测器，P_in/P_out 对应 p_in/p_out。

    每次完整预测重建图谱/上下文；内部续算显式复用 query。无跨查询成员
    缓存；forward 返回 raw，trace_forward 额外保留同次中间量而不重跑网络。
    """

    def __init__(self, projection: ProjectionConfig, spectrum: GraphSpectrum,
                 dynamics: ModalDynamics, integrator: IntegratorConfig, *, painter_spec: dict | None = None,
                 coarse_code: dict | None = None, scene: dict | None = None) -> None:
        """构造 E→64 与 64→E 两层线性投影，新增 129E+64 个参数。

        SCALE：painter_spec 是画图部分的规格（只在 BE 下用）；None 时取 PAINTER_SPEC（22.8 万规模），规模档位由
        checks.build_full_model 按 configs/train/scale.yaml 传入。不带 BE 时必须是 None。

        CPU float32 分配，仅消耗调用者 torch RNG；无激活、LN 或残差，不改变
        注入组件和全局默认设备/精度，设备转移由调用者负责。
        """
        super().__init__()
        if not isinstance(projection, ProjectionConfig):
            raise TypeError("projection must be a ProjectionConfig")
        self.encoder_dim = projection.encoder_dim
        self.dynamic_dim = projection.dynamic_dim
        self.readout = projection.readout
        self.readout_inverse = projection.readout_inverse
        if getattr(getattr(dynamics, "config", None), "bounded_expansion", "off") != "off" and (
                projection.readout != "residual" or projection.readout_inverse == "off"):
            # BE（dynamics.py 模块说明）：设计只覆盖残差读出加读入读出互逆（重启 X_1 = Y_τ，推论 1、2）
            raise ValueError("bounded_expansion needs the residual readout with the readout inverse (readout_inverse a or b)")
        dynamics_width = getattr(getattr(dynamics, "config", None), "dynamic_dim", projection.dynamic_dim)
        if dynamics_width != projection.dynamic_dim:
            # SCALE：读入读出的宽度和动力学状态的宽度必须相同（第一轮两边都是 64）
            raise ValueError(f"projection dynamic_dim {projection.dynamic_dim} differs from the dynamics dynamic_dim {dynamics_width}")
        self.spectrum = spectrum
        self.dynamics = dynamics
        self.integrator = integrator
        self.p_in = nn.Linear(self.encoder_dim, self.dynamic_dim, bias=True,
                              device="cpu", dtype=torch.float32)
        self.p_out = nn.Linear(self.dynamic_dim, self.encoder_dim, bias=True,
                               device="cpu", dtype=torch.float32)
        # 仅初始化新投影层，避免递归重置已注入组件。
        for layer in (self.p_in, self.p_out):
            nn.init.xavier_uniform_(layer.weight, gain=1.)
            nn.init.zeros_(layer.bias)
        if self.readout_inverse != "off":
            # INV：两次 Xavier 照常抽（随机数消耗和关时相同），A 取 Xavier 的 W_inᵀ，第二次抽样丢弃；(b) 的 G = 0、
            # S = sqrt(2E/(E+d))·I（W_out = U S⁻¹，X 的尺度和关时同量级）；(a) S = I、G 恒为 0。两个偏置为 0。
            # 替换后的模块占原来的位置，参数顺序仍是 dynamics、p_in、p_out。
            oblique = self.readout_inverse == "b"
            # PAINT：BE 下不建自由读出 G（它往读入行空间之外写的能力由画图部分接管，预算也给画图部分），只留尺度 S
            free = oblique and getattr(getattr(dynamics, "config", None), "bounded_expansion", "off") == "off"
            read_in = InverseReadIn(self.encoder_dim, self.dynamic_dim,
                                    self.p_in.weight.detach().transpose(0, 1).contiguous(), oblique)
            read_out = InverseReadOut(self.encoder_dim, self.dynamic_dim, read_in,
                                      torch.zeros(self.encoder_dim, self.dynamic_dim, device="cpu", dtype=torch.float32)
                                      if free else None)
            self.p_in, self.p_out = read_in, read_out
        # PAINT：限放大结构固定带画图部分（模块说明）；在 p_in、p_out 之后构造，前面各参数的初值和以前的 BE 逐位相同
        self.painter = self.painter_spec = None
        # B1：动作响应通道（模块说明），取画图部分规格里的 action_response 键；不在时 "off"
        self.action_response = "off"
        # LF：整体流结构（模块说明），取动力学配置的 lifted_flow；"off" 时一切和以前相同
        self.lifted_flow = getattr(getattr(dynamics, "config", None), "lifted_flow", "off")
        if getattr(getattr(dynamics, "config", None), "bounded_expansion", "off") != "off":
            self.painter_spec = dict(PAINTER_SPEC if painter_spec is None else painter_spec)
            if (set(self.painter_spec)-{"action_response", "position_band", "coarse_moments"} != set(PAINTER_SPEC)
                    or self.painter_spec["width"] % self.painter_spec["heads"]):
                raise ValueError(f"painter_spec needs exactly the keys {sorted(PAINTER_SPEC)} (plus the optional action_response, "
                                 "position_band, coarse_moments) and a width divisible by heads")
            scale = None
            if "action_response" in self.painter_spec:
                if self.lifted_flow != "off":
                    raise ValueError("the action response channel (B1) does not combine with the lifted flow: its response state "
                                     "is not in the predicted frame (use lifted_flow 'drive' for the modal action drive)")
                self.action_response = self.painter_spec["action_response"]
                scale = 1./float(dynamics.config.action_path_budget)   # κ = 1/预算（默认 0.05 时 20）
            self.painter = Painter(self.encoder_dim, self.dynamic_dim, self.painter_spec, scale,
                                   **({} if self.lifted_flow == "off" else dict(flow=True)))
        elif painter_spec is not None:
            raise ValueError("painter_spec applies only to the bounded-expansion structure (it carries the painter)")
        # METHOD 开关一（coarse_code.py 模块说明）：粗尺度损失的头 h 和固定粗码（μ、V、s 是 buffer，检查点读入时逐值核对）。
        # 只在给了 coarse_code 时建，而且建在所有别的参数之后：前面各参数的初值和关时逐位相同；关时没有这几个张量。
        self.coarse_head = None
        if coarse_code is not None:
            if self.painter is None:
                raise ValueError("the coarse state loss is configured only for the bounded-expansion main structure")
            self.coarse_head = nn.Linear(self.dynamic_dim, coarse_code["dims"], device="cpu", dtype=torch.float32)
            self.register_buffer("coarse_mean", coarse_code["mean"].to(device="cpu", dtype=torch.float32).clone())
            self.register_buffer("coarse_basis", coarse_code["basis"].to(device="cpu", dtype=torch.float32).clone())
            self.register_buffer("coarse_scale", coarse_code["scale"].to(device="cpu", dtype=torch.float32).clone())
            if self.coarse_mean.shape != (self.encoder_dim,) or self.coarse_basis.shape != (self.encoder_dim, coarse_code["dims"]):
                raise ValueError("the coarse code must match the encoder width")
        # SSTR2：块内一阶矩的读入增益（COARSE_MOMENTS 说明）。建在所有参数之后（前面各参数初值和关时逐位相同），零初始化；关时没有这个参数
        self.coarse_moments = "off" if self.painter_spec is None else self.painter_spec.get("coarse_moments", "off")
        self.moment_reader = None
        if self.coarse_moments != "off":
            if self.coarse_moments not in COARSE_MOMENTS:
                raise ValueError(f"painter coarse_moments must be one of {COARSE_MOMENTS} (leave the key out to switch it off)")
            self.moment_reader = MomentReadIn(self.dynamic_dim)
        # CTX（scene_context.py 模块说明）：上下文编码器和调制模块建在所有别的参数之后（前面各参数的初值和关时逐位相同）；
        # 关时（scene 为 None）不建、属性为 None，参数表和以前相同
        self.scene_spec = self.scene_encoder = self.scene_modulation = None
        modulated = getattr(getattr(dynamics, "config", None), "scene_modulation", "off") == "on"
        if (scene is not None) != modulated:
            raise ValueError("the scene spec is given exactly when the dynamics' scene_modulation is 'on'")
        if scene is not None:
            from .scene_context import SCENE_DEFAULTS, SCENE_FRAMES, TIME_INPUTS, SceneEncoder, SceneModulation
            self.scene_spec = dict(scene)
            if (set(self.scene_spec) != {"frames", "time", *SCENE_DEFAULTS} or self.scene_spec["frames"] not in (0, *SCENE_FRAMES)
                    or self.scene_spec["time"] not in TIME_INPUTS or (self.scene_spec["frames"] == 0 and self.scene_spec["time"] == "off")):
                raise ValueError(f"scene spec needs frames in {(0, *SCENE_FRAMES)}, time in {TIME_INPUTS} (not both off) and "
                                 f"the keys {sorted(SCENE_DEFAULTS)}")
            if self.lifted_flow == "off":
                raise ValueError("the scene context applies only to the lifted-flow structure")
            if self.scene_spec["frames"]:
                self.scene_encoder = SceneEncoder(self.encoder_dim, dynamics.config.action_dim, dim=self.scene_spec["dim"],
                                                  width=self.scene_spec["width"], hidden=self.scene_spec["hidden"])
            self.scene_modulation = SceneModulation(scene_dim=self.scene_spec["dim"] if self.scene_spec["frames"] else 0,
                                                    time=self.scene_spec["time"] == "on", dynamic_dim=self.dynamic_dim,
                                                    hidden=self.scene_spec["hidden"])

    def _validate_components(self) -> None:
        """生产预测前核对真实谱、动力学与积分组件。"""
        for name, expected in (("spectrum", GraphSpectrum), ("dynamics", ModalDynamics),
                               ("integrator", IntegratorConfig)):
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"{name} must be a {expected.__name__} for real prediction")

    def forward(self, raw_z: Tensor, controls: ActionSegments,
                duration: Tensor, grid: GridSpec, *, operator: CarriedOperator | None = None,
                moments: Tensor | None = None) -> Tensor:
        """图1、式5—9：已知起点与控制经完整 Phi 得到 raw 预测。

        raw_z/输出为同网格同序的模型 float32 [B,N,E]，N=H*W；grid 已知，
        controls 单位见 ControlSpec；duration 为无梯度 CPU float64 [B] 非负周期。
        依次投影、构图/求谱、分析、A/B/N 积分、合成、读出。仅谱分解停止
        梯度，X/C/g/动作/参数与预测反馈保留允许路径，服从外部 no_grad。
        零时长仍为 P_out(Psi Psi^T P_in(Z))；式15第二段只接 raw 输出完整重建。
        接口不接未来观察或标签，不保存逐步 trace。
        LF：operator 是携带的算子（不给时：raw_z 是本模型的预测就沿用挂在它上面的那个，否则当观测、从 raw_z 建）；返回的预测上
        挂着这次用的算子（CARRIED_OPERATOR_ATTRIBUTE）。关时 operator 必须不给，返回值上不挂任何东西。
        SSTR2：moments 是 raw_z 由细网格 2×2 块平均得来时的块内一阶矩 [B,2,N,E]（geometry.block_moments）；只有 dg 打开的模型收，
        不给 = 只用块平均（和关时同一条路）。
        """
        return self._predict_raw_with_trace(raw_z, controls, duration, grid, collect_trace=False, operator=operator,
                                            moments=moments).raw_prediction

    def trace_forward(self, raw_z: Tensor, controls: ActionSegments,
                      duration: Tensor, grid: GridSpec, *, operator: CarriedOperator | None = None,
                      moments: Tensor | None = None) -> PredictionTrace:
        """与 forward 同次完整 Phi，额外返回 PredictionTrace，不重跑网络。

        输入/输出沿 forward：模型 float32 [B,N,E]，无梯度 CPU float64 [B]
        非负周期与已知控制/网格。K=min(max_modes,N)，仅特征值和基底停梯度。
        零时长无积分步但仍谱投影读出；完整重启只接 raw_prediction，使用后释放 trace。
        LF：operator 同 forward。SSTR2：moments 同 forward。
        """
        return self._predict_raw_with_trace(raw_z, controls, duration, grid, collect_trace=True, operator=operator, moments=moments)

    def resolve_operator(self, raw_z: Tensor, grid: GridSpec, operator: CarriedOperator | None) -> CarriedOperator | None:
        """LF-1：这次预测用哪一个携带的算子。显式给的优先；否则 raw_z 若是本模型的预测（挂着算子）就沿用它的；都没有时 None
        （raw_z 是观测，prepare_query 从它建图谱）。关时：显式给算子报错，挂着的属性不读（关时也不会挂）。
        核对算子和这次的网格、batch、设备一致，不一致直接报错，不静默改成重建。"""
        if self.lifted_flow == "off":
            if operator is not None:
                raise ValueError("a carried operator applies only to the lifted-flow structure (lifted_flow 'on' or 'drive')")
            return None
        if operator is None:
            operator = carried_operator(raw_z)
        if operator is None:
            return None
        if not isinstance(operator, CarriedOperator) or not isinstance(grid, GridSpec):
            raise TypeError("operator must be a CarriedOperator and grid a GridSpec")
        if not _same_grid(operator.grid, grid):
            raise ValueError("the carried operator was observed on another grid (an operator is carried only on its own grid)")
        basis = operator.spectrum.basis
        if not isinstance(raw_z, Tensor) or basis.shape[:2] != raw_z.shape[:2] or basis.device != raw_z.device:
            raise ValueError("the carried operator must match the batch, tokens and device of raw_z")
        return operator

    def prepare_query(self, raw_z: Tensor, grid: GridSpec, *, operator: CarriedOperator | None = None,
                      moments: Tensor | None = None) -> QueryContext:
        """图1：raw Z [B,N,E]→X、最低 K 谱、C0 与完整起点动力学上下文。

        输入有限模型 float32，N=H*W，允许非连续视图及预测反馈梯度。
        P_in→W→L→min(max_modes,N) 特征对→Psi^T X 和 Pool/条件化；仅谱
        分支停梯度。原始 CPU float64 坐标在动力学入口显式转模型 float32。
        错组件/网格/形状/精度/设备报错，不修补或缓存跨查询图。
        LF-1：给了携带的算子（resolve_operator 核过）时不建图、不求谱，图谱取自它；X、C0、动力学上下文照常从 raw_z 算。
        SSTR2：给了块内一阶矩时 X = P_in(raw_z) + moment_read_in(moments)（COARSE_MOMENTS 说明），图谱、C0、上下文都从这个 X 算。
        """
        self._validate_components()
        if not isinstance(raw_z, Tensor) or not isinstance(grid, GridSpec):
            raise TypeError("raw_z must be a tensor and grid must be a GridSpec")
        if raw_z.is_nested or raw_z.layout != torch.strided or raw_z.is_meta:
            raise ValueError("raw_z must use a real dense model device")
        # INV：读入仍只经 self.project_in(raw_z)（单参数的普通方法；tools/segment_restart_check.py 的 carry/carryz 会临时替换它），
        # 互逆时 project_in 自己算 W_in；读出用的 W_out 在这里算一次存进 QueryContext，两次读出共用（同一组参数、同一个确定的
        # QR，和 project_in 里的 W_in 逐位配对）。
        x = self.project_in(raw_z)
        projection = self.projection_weights()
        if moments is not None:
            x = x+self.moment_read_in(moments, raw_z, projection)
        # PAINT：Π 用的正交基 U（同一个 basis 再做一次同样确定的 float64 QR，和 W_in、W_out 用的 U 逐位相同）
        readout_basis = None if self.painter is None else inverse_projection_weights(self.p_in.basis, None, None)[1]
        graph = self.spectrum.config
        if graph.fixed_modes and x.shape[1] < graph.max_modes:
            raise ValueError("fixed_modes requires every grid to have at least K tokens")
        modes = graph.max_modes if graph.fixed_modes else min(graph.max_modes, x.shape[1])
        # 补空间只在 K < N 时存在；K = N（例如 K64c 在 8×8 上）时 Psi 张满 token 空间，不建 R，和同 K 的现模型一样
        complement = self.dynamics.complement_mode and modes < x.shape[1]
        # affinity 内部只取 detach 副本；encoder 模式用编码器输出 Z 建图，不经过可训练 P_in。
        # 07 §2.1：建图、规范化、求谱由 spectrum_for 按 v7 原顺序一次做完，所以 N<K 的检查提到它前面。
        if operator is not None:
            # LF-1：沿用携带的图谱（它和这次查询同网格、同 batch，模态数是建它那次的 K）
            if self.lifted_flow == "off" or not isinstance(operator, CarriedOperator):
                raise ValueError("a carried operator applies only to the lifted-flow structure")
            spectrum = operator.spectrum
            if spectrum.basis.shape[:2] != x.shape[:2] or spectrum.basis.shape[2] != modes:
                raise ValueError("the carried operator does not match this query's tokens or mode count")
        else:
            spectrum = self.spectrum.spectrum_for(raw_z if graph.affinity_source == "encoder" else x, grid,
                                                  k=modes, model_device=x.device)
        scene = self.scene_schedule(raw_z, operator)
        initial = modal_analysis(x, spectrum.basis, self.dynamic_dim)
        if complement:
            if spectrum.complement_eigenvalue is None:
                raise ValueError("complement 'shared' needs lambda_perp from the graph spectrum (fixed Fourier has none)")
            # C3：R0 = P_perp X = X - Psi Psi^T X，接在 C0 后面；Y0 = Psi C0 + R0 = X
            initial = torch.cat((initial, x-modal_synthesis(initial, spectrum.basis, self.dynamic_dim)), dim=1)
            context = self.dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, grid.coords,
                                                    spectrum.complement_eigenvalue, self.cutoff_eigenvalue(spectrum),
                                                    **({} if scene is None else dict(scene=scene)))
        else:
            context = self.dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, grid.coords,
                                                    **({} if scene is None else dict(scene=scene)))
        return QueryContext(x, grid, spectrum, initial, context, projection, readout_basis)

    def scene_schedule(self, raw_z: Tensor, operator: CarriedOperator | None):
        """CTX：这次预测的调制日程。携带的算子里有就沿用（ξ 不重推、时间原点是上一段的终点）；否则 raw_z 必须是挂着上下文的观测
        （scene_context.SceneObservation），从它推断 ξ、取起点时间。关时返回 None（携带的算子也不能带日程）。"""
        if self.scene_modulation is None:
            if operator is not None and operator.scene is not None:
                raise ValueError("a carried scene schedule applies only with the scene context on")
            return None
        from .scene_context import SceneSchedule, observation
        if operator is not None:
            if not isinstance(operator.scene, SceneSchedule) or operator.scene.module is not self.scene_modulation:
                raise ValueError("the carried operator has no scene schedule of this model (it was not made by this model's prediction)")
            if operator.scene.time_origin.shape != raw_z.shape[:1]:
                raise ValueError("the carried scene schedule must match the batch of raw_z")
            return operator.scene
        value = observation(raw_z)
        if value is None:
            raise ValueError("the scene context is on but this observation carries no context (scene_context.SceneObservation): "
                             "load it through the context-aware readers, or pool it with geometry.apply_spatial_transfer")
        if value.batch != raw_z.shape[0]:
            raise ValueError("the scene observation must match the batch of raw_z")
        frames = self.scene_spec["frames"]
        if value.context_frames != frames:
            raise ValueError(f"the observation carries {value.context_frames} context frames, the model reads {frames}")
        xi = None if self.scene_encoder is None else self.scene_encoder(raw_z, value)
        return SceneSchedule(xi, value.time_origin, self.scene_modulation)

    def cutoff_eigenvalue(self, spectrum) -> Tensor | None:
        """METHOD 开关四：截断处平滑收拢要的 λ_{K+1} [B]（模型副本 float32）；开关关着时 None。凡是用补空间建上下文的地方
        （主预测、comparison.latent_flow 的固定图谱诊断）都从这里取，保证同一个谱给同一个 λ_{K+1}。
        λ_{K+1} = λ_K + 截断处间隙（原生 CPU float64 诊断量；恰好重根时间隙为 0，λ_{K+1} 逐位等于 λ_K），再转模型副本。"""
        if not self.dynamics.config.cutoff_taper > 0:
            return None
        gap = spectrum.diagnostics.cutoff_gap
        return (spectrum.eigenvalues_cpu[:, -1]+gap).to(spectrum.complement_eigenvalue)

    def synthesize(self, state: Tensor, query: QueryContext) -> Tensor:
        """积分状态→token 场 [B,N,64]：现模型 Psi C；complement="shared" 时 Psi C + R（R 是状态的后 N 行）。"""
        modes = query.spectrum.basis.shape[2]
        complement = self.dynamics.complement_mode and query.spectrum.basis.shape[1] > modes
        field = modal_synthesis(state[:, :modes] if complement else state, query.spectrum.basis, self.dynamic_dim)
        return field+state[:, modes:] if complement else field

    def integrate_internal_continuation(
        self, query: QueryContext, current_coefficients: Tensor,
        controls: ActionSegments, duration: Tensor, *, response: Tensor | None = None,
    ) -> IntegrationResult:
        """内部诊断：C [B,K,64] 在既有 query 上继续积分，不重建完整 Phi。

        C 为模型 float32；控制已知，duration 为无梯度 CPU float64 [B] 非负
        周期。保持 query/梯度，不投影、求谱、Pool 或读出；不得跨优化步，也
        不能代替式15从 raw 预测重新构建的短支。
        B1：动作响应通道开着时必须给响应态（接着上一段的终点响应态；从 query 起点开始时为 0），结果的 response 是接续后的响应态；
        关着时必须不给。
        """
        self._validate_components()
        if not isinstance(query, QueryContext):
            raise TypeError("query must be a QueryContext")
        if (response is None) != (self.action_response == "off"):
            raise ValueError("the response state is required exactly when the action response channel is on")
        return self.dynamics.integrate_segments(current_coefficients, controls, query.dynamics,
            duration=duration, config=self.integrator, **self._response_arguments(response))

    def _response_arguments(self, response: Tensor | None) -> dict:
        """B1：integrate_segments 的响应态参数；关时为空（调用和以前相同）。"""
        if self.action_response == "off":
            return {}
        return dict(response=response, response_propagation=self.action_response == "on")

    def initial_response(self, query: QueryContext) -> Tensor | None:
        """B1：一次新查询的响应态初值 S_0 = 0（和积分状态同形状，不带梯度）；关时 None。"""
        return None if self.action_response == "off" else torch.zeros_like(query.initial_coefficients)

    def _predict_raw_with_trace(
        self, raw_z: Tensor, controls: ActionSegments, duration: Tensor, grid: GridSpec,
        *, collect_trace: bool = False, operator: CarriedOperator | None = None, moments: Tensor | None = None,
    ) -> PredictionTrace:
        """唯一内核：raw Z→新 query→完整积分→Psi 合成→P_out。

        Z/预测为模型 float32 [B,N,E]，控制已知，duration 为无梯度 CPU
        float64 [B] 非负周期。零时长仍谱投影读出，不补 LN/残差或强制恒等。
        完整第二段仅接 raw_prediction；collect_trace 只保留同次实际步骤。
        """
        operator = self.resolve_operator(raw_z, grid, operator)
        query = self.prepare_query(raw_z, grid, **({} if operator is None else dict(operator=operator)),
                                   **({} if moments is None else dict(moments=moments)))
        integration = self.dynamics.integrate_segments(query.initial_coefficients, controls,
            query.dynamics, duration=duration, config=self.integrator, collect_trace=collect_trace,
            **self._response_arguments(self.initial_response(query)))
        synthesized = self.synthesize(integration.final, query)
        # B1：响应态的 token 场 S_τ = Ψ S[:K] + S[K:]（和状态同一种合成）；关时 None，下面的调用和以前相同
        response = None if integration.response is None else self.synthesize(integration.response, query)
        raw = self.read_out(raw_z, self.synthesize(query.initial_coefficients, query), synthesized, query, duration,
                            **({} if response is None else dict(response=response))) \
            if self.readout == "residual" else self.project_out(synthesized, None if query.projection is None else query.projection[1])
        if self.lifted_flow != "off" and query.dynamics.scene is not None:
            # CTX：携带的算子另带调制日程，时间原点挪到这一段的终点 t0 + τ（ξ 不变），所以每段是新对象
            setattr(raw, CARRIED_OPERATOR_ATTRIBUTE, CarriedOperator(query.spectrum, grid, query.dynamics.scene.shifted(duration)))
        elif self.lifted_flow != "off":
            # LF-1：把这次的算子挂在预测上，接着预测时沿用（观测建的或携带来的，同一个对象往下传）
            setattr(raw, CARRIED_OPERATOR_ATTRIBUTE, operator if operator is not None else CarriedOperator(query.spectrum, grid))
        return PredictionTrace(raw, query, integration, synthesized, response)

    def read_out(self, raw_z: Tensor, start: Tensor, end: Tensor, query: QueryContext, duration: Tensor,
                 *, response: Tensor | None = None) -> Tensor:
        """残差读出：Ẑ = Z + P_out(Y_τ) − P_out(Y_0)（偏置精确相消；Y_τ = Y_0 时差为 0），带画图部分时再加
        Π[ρ_p(τ)·D − ρ_e(τ)·Z]（模块说明）。raw_z [B,N,E] 是这一段的起点特征，start/end = Y_0/Y_τ [B,N,64]，
        query 是这一段的查询（W_out、U 取自它），duration 是 CPU float64 [B] 周期（从这一段起点算起）。
        B1：动作响应通道开着时 response 是这一段的响应态 token 场 S_τ [B,N,64]（必须给）；关时必须不给。
        tools/segment_restart_check.py 的分段读出也走这里。"""
        if self.readout != "residual":
            raise ValueError("read_out is the residual readout")
        if (response is None) != (self.action_response == "off"):
            raise ValueError("read_out needs the response field S_τ exactly when the action response channel is on")
        # INV：互逆时两次读出用 prepare_query 里算好的同一个 W_out
        weight = None if query.projection is None else query.projection[1]
        raw = raw_z+(self.project_out(end, weight)-self.project_out(start, weight))
        if self.painter is None:
            return raw
        if query.readout_basis is None:
            raise ValueError("the painter readout needs the query's read-in basis U")
        _temporal_duration(duration, raw_z.shape[0])
        if self.lifted_flow != "off":
            # LF-3：Ẑ = Z + W_out(Y_t − Y_0) + Π[G(Y_t) − G(Y_0) − ρ_e(t)(Z − G(Y_0))]（模块说明）。G 分两次算（不拼 batch），
            # 零时长时 Y_t 与 Y_0 逐位相同，G 的差逐位为 0，ρ_e(0) = 0，所以 Ẑ = Z 逐位成立
            if response is not None:
                raise ValueError("the lifted-flow readout has no action response channel")
            erase = self.painter.erase_gate(duration)
            anchor = self.painter.flow_field(start, query.grid)
            stroke = (self.painter.flow_field(end, query.grid)-anchor)-erase[:, None, None]*(raw_z-anchor)
        else:
            paint, erase = self.painter.gates(duration)
            stroke = paint[:, None, None]*self.painter(raw_z, end, start, query.grid, duration,
                                                       **({} if response is None else dict(response=response)))-erase[:, None, None]*raw_z
        u = query.readout_basis
        raw = raw+(stroke-(stroke@u)@u.transpose(0, 1))   # Π = I − UUᵀ：W_in Π = S Uᵀ(I − UUᵀ) = 0
        if not torch.isfinite(raw).all():
            raise ValueError("painter readout must be finite")
        return raw

    def moment_read_in(self, moments: Tensor, raw_z: Tensor, projection: tuple | None) -> Tensor:
        """SSTR2：Σ_k (M_k W_inᵀ) Λ_k，[B,N,d]（M_k = moments[:, k]，k = x、y；W_in 和 X 用的是同一个有效矩阵，不带偏置）。
        只有 dg 打开的模型收矩；moments 必须是和 raw_z 同 batch、同 token、同宽、同 dtype/device 的有限 [B,2,N,E]。"""
        if self.moment_reader is None:
            raise ValueError("block moments are read only by a model with coarse_moments on (the dg space-structure value)")
        return self.moment_reader(moments, raw_z, self.p_in.weight if projection is None else projection[0])

    @property
    def moment_gain(self) -> Tensor | None:
        """SSTR2：Λ [2, d, d]（dg 关时 None）；losses.coarse_input 靠它判断模型收不收矩。"""
        return None if self.moment_reader is None else self.moment_reader.gain

    def projection_weights(self) -> tuple | None:
        """INV：互逆时本次的有效 (W_in [64,E], W_out [E,64])（一次 QR，带梯度）；关时为 None。"""
        if self.readout_inverse == "off":
            return None
        return inverse_projection_weights(self.p_in.basis, self.p_in.log_scale, self.p_out.free)

    def project_in(self, raw_z: Tensor, weight: Tensor | None = None) -> Tensor:
        """图1：Z [B,N,E] float32→X [B,N,64]，逐 token 计算 Z W_in^T+b_in。

        同设备无量纲特征；保留当前或预测反馈 Z 的梯度，不 detach 或归一化。
        INV：互逆时 weight 是同次 Φ 的有效 W_in（不给就现算）；关时必须不给。
        """
        return self._project(raw_z, self.p_in, "raw_z", weight)

    def project_out(self, synthesized: Tensor, weight: Tensor | None = None) -> Tensor:
        """图1：X_hat [B,N,64] float32→raw Z_hat [B,N,E]，逐 token 线性读出。

        输入同设备并保留梯度；不做谱合成、LN 或残差。readout_inverse="off" 时不强制与 P_in 互逆；
        互逆时 weight 是同次 Φ 的有效 W_out（不给就现算）。
        """
        return self._project(synthesized, self.p_out, "synthesized", weight)

    @staticmethod
    def _project(x: Tensor, layer: nn.Module, name: str, weight: Tensor | None = None) -> Tensor:
        """两条入口共用边界核对；实际Linear保留全部允许的反向传播路径。"""
        linear = isinstance(layer, nn.Linear)
        if linear and weight is not None:
            raise ValueError("an explicit projection weight is only used with the readout inverse")
        if not isinstance(x, Tensor):
            raise TypeError(f"{name} must be a tensor")
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] != layer.in_features:
            raise ValueError(f"{name} must have shape [positive B, positive N, {layer.in_features}]")
        matrix = layer.weight if linear or weight is None else weight
        if not isinstance(matrix, Tensor) or matrix.shape != (layer.out_features, layer.in_features):
            raise ValueError(f"{name} projection weight must have shape [{layer.out_features}, {layer.in_features}]")
        if x.dtype != torch.float32 or matrix.dtype != torch.float32 or layer.bias.dtype != torch.float32:
            raise ValueError(f"{name} and projection parameters must be float32")
        if x.device != matrix.device or x.device != layer.bias.device:
            raise ValueError(f"{name} and projection parameters must share a device")
        if not torch.isfinite(x).all():
            raise ValueError(f"{name} must contain finite values")
        result = layer(x) if linear else layer(x, matrix)
        if result.dtype != torch.float32 or not torch.isfinite(result).all():
            raise ValueError("projection output must be finite float32")
        return result

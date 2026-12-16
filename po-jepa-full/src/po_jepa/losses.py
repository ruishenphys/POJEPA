"""式14端点距离与式15/16时空一致性。

JEPA 距离局部对两侧 E 轴作无 affine LN，再按固定 p=1 求 MAE；raw 表示
保持不变。时空分支共用完整 Phi 与固定 R，保留两侧及中间预测的梯度。
"""

from dataclasses import dataclass
import hashlib
import math
from numbers import Real

import torch
from torch import Tensor
from torch.nn import functional as F

from .actions import (ActionSegments, split_action_segments, concatenate_action_segments,
                      _exact_split_slice, select_action_rows)
from .scene_context import select_rows
from .geometry import GridSpec, SpatialTransfer, apply_spatial_transfer, block_moments, carries_block_moments
from .model import POJEPA

# S28b（M1，导师 2026-11-11 定方向，Jerry 2026-11-17 定抽法）：时间一致性的切分方式。
# bisection = 原式15 的二等分（τ = σ = T/2）；dyadic = 引理 5.4 的 2^k 等分，每个样本抽一个 k。
TEMPORAL_PARTITIONS = ("bisection", "dyadic")
# METHOD 开关二（2026-12-05）：一致性项的梯度是否进画图部分。"pass"（默认）= 照旧；"stop" = 两项一致性的梯度不更新画图部分的参数
# （画图部分只受 JEPA 等预测项的梯度；一致性的数值、λ 和对其他参数的梯度都不变），见 runtime.training.train_step
PAINTER_CONSISTENCY = ("pass", "stop")
# CNORM 开关二（2026-12-13，一致性审查 §3.2；docs/segments/CNORM.md）：一致性两项的分母。"lemma"（默认）= 照旧：时间项按引理 5.4 的二阶
# 局部缺陷 ε_t·τσ 归一（分母 c(Π)² + ε，c(Π) = Σ_{i≥2} t_{i−1}τ_i），空间项按 ε_s·τ 归一（分母 τ² + ε）。"balanced" = 各时长均衡：
# 时间项按一阶局部缺陷 ε_t·min(τ, σ) 归一（分母 c₁(Π)² + ε，c₁(Π) = Σ_{i≥2} min(t_{i−1}, τ_i)，2^k 等分时 = T(1 − 2^{−k})），
# 空间项按时长一致的缺陷 ε_s 归一（分母 1，不按时长缩放）。分子 δ 两种都相同。改了损失的量级，要重新标定 λ
CONSISTENCY_NORMALIZATIONS = ("lemma", "balanced")
# LF（2026-12-14，整体流结构，model.py 模块说明 LF-4）：时间一致性由谁保证。"loss"（默认）= 照旧，时间损失按 λ_t 进目标；
# "structure" = 由结构保证（携带算子、积分步在 0.25 周期网格上时 Φ_{τ+σ} = Φ_σ∘Φ_τ 只差 float32 舍入），时间损失按构造为 0，不进目标：
# λ_t 必须是 0，不加分段真值监督；每个验证点改做自检（runtime.comparison.lifted_flow_snapshot）。只给整体流结构用
TIME_CONSISTENCY_SOURCES = ("loss", "structure")
# SSTR（2026-12-15，统一方案 §2.3 (d)；Jerry 12-15 10:03 定“时空一致性是表示层要求，按构造保证”；docs/segments/SSTR.md）：训练里空间一致性项的形式。
# "squared"（默认）= 照旧（式16，sum/mean(δ²) 除以 τ² + ε 或 CNORM 的 1）；"invariant" = 尺度不变的缺陷
#   L_inv = mean(δ²) / (mean(a²) + mean(b²) + ε_inv)，δ = RΦ_h(Z) − Φ_H(RZ) = a − b，a = RΦ_h(Z) − RZ，b = Φ_H(RZ) − RZ，
#   均值都沿 (N_target, E)，逐样本算再按批平均；ε_inv = SPACE_INVARIANT_EPSILON_FRACTION × 本批真实变化能量 mean(（RZ* − RZ)²) 的中位数（停梯度）。
# 把预测的运动整体缩放（Φ → I + α(Φ − I)，δ、a、b 都乘 α）时分子分母同乘 α²，沿缩放方向 dL/dα|₁ = 2Nε/(D + ε)²，相对 L 是 2ε/(D + ε)：
# α²D ≫ ε_inv 时近乎为 0 但不是 0（Codex SSTR1 F1），罚项把运动往零收缩的压力从 O(1) 降到 O(ε/D)。ε 取批中位数，自身真实变化远小于
# 批中位数的样本 D 可以和 ε 同量级，那时压力不可忽略（docs/segments/SSTR.md §1 限制）。只罚方向不一致和两网格间的相对幅度不一致，绝对幅度交给 JEPA 项。
# 分子分母都在 raw 空间、同一种 (N,E) 均值上算：input_scale 度量的 1/s² 和 raw_sum 的元素数在比值里相消，两种度量结果相同；
# ln_mean（逐路径 LN）下缩放不变只一阶成立，不收。
SPACE_CONSISTENCY_FORMS = ("squared", "invariant")
SPACE_INVARIANT_EPSILON_FRACTION = 1e-3
DYADIC_LEVELS = (1, 2, 3)
# 段长小于积分器步长 0.25 周期的 k 不抽（Jerry 2026-11-17）；T = 1 只抽 k = 1, 2。
DYADIC_MIN_SEGMENT_CYCLES = 0.25


@dataclass(frozen=True)
class LossConfig:
    """固定 p=1、LN eps=1e-5；时间/空间 epsilon 分别为周期^4/周期^2，均正。

    权重非负；训练条件另核双正或双零，JEPA 距离不使用一致性参数。
    """

    jepa_exponent: float
    layer_norm_epsilon: float
    time_epsilon: float
    space_epsilon: float
    time_weight: float
    space_weight: float
    # v4：consistency_metric="ln_mean" 时两条路径先做与 JEPA 目标相同的逐 token LN，
    # 差的平方按 N*E 取均值；"raw_sum" 保持一轮 raw 平方和。
    # v5：consistency_metric="input_scale" 时 delta=mean_(N,E)(A-B)^2 / s^2，s^2 为输入 Z_t 的方差（停梯度），
    # 两条路径除以同一个数，放大输出只会增大缺陷；d=sqrt(delta) 是真正的度量。
    consistency_metric: str = "raw_sum"
    # v4：前 W 次更新内一致性权重按 min(1, s/W) 线性预热；0 表示不预热。
    consistency_warmup_updates: int = 0
    # v4：全局梯度范数裁剪阈值（在 optimizer.step 前对全部预测参数做 clip_grad_norm_）；0 表示不裁剪。
    grad_clip_norm: float = 0.0
    # v5：学习率余弦衰减，第 s 次更新用 lr_min+(1e-3-lr_min)(1+cos(pi*min(s,S)/S))/2，S=lr_decay_updates；
    # S=0 表示恒定 1e-3（一轮/v4 行为）。只在 step 时临时设置，optimizer 的登记 lr 与状态不变，续训无需保存调度器。
    lr_min: float = 1e-3
    lr_decay_updates: int = 0
    # v5：前 W 次更新学习率从 1e-3/W 线性升到 1e-3（第 s 次用 1e-3*(s+1)/W），之后再做余弦衰减；0 表示不预热。
    lr_warmup_updates: int = 0
    # S28b：时间一致性的切分。"bisection"（默认）= 式15 二等分；"dyadic" = 每样本一个 k 的 2^k 等分，
    # 分母换成引理 5.4 的 c(Π_k)² + ε，c(Π_k) = T²(1 − 2^{−k})/2（见 partition_consistency_loss）。
    temporal_partition: str = "bisection"
    # SEG（2026-11-30 统一方案，Jerry 待定是否进补训）：分段真值监督的权重 β。总目标多一项 w(s)·β·L_JEPA(Φ_Π(Z), Z*)，
    # Φ_Π(Z) 是时间一致性支路已算好的分段终点 composed，度量和 JEPA 项相同（rollout_supervision.rollout_supervision_loss）。
    # 0（默认）= 不加，目标式和以前逐位相同。只接 po_jepa_full、po_jepa_space_only、transformer_consistency（training._loss_config）。
    segment_truth_weight: float = 0.0
    # METHOD 开关一（coarse_code.py 模块说明）：动力学状态的无标签粗尺度损失权重 λ_g；0（默认）= 不加，目标式逐位不变
    coarse_state_weight: float = 0.0
    # METHOD 开关二（PAINTER_CONSISTENCY）：默认 "pass" 时梯度路径逐位不变
    painter_consistency: str = "pass"
    # CNORM 开关二（CONSISTENCY_NORMALIZATIONS）：默认 "lemma" 时两项一致性的分母逐位不变
    consistency_normalization: str = "lemma"
    # LF（TIME_CONSISTENCY_SOURCES）：默认 "loss" 时目标式逐位不变
    time_consistency: str = "loss"
    # MRES（2026-12-13，一致性审查 §3.1、§5 第 9 项；docs/segments/MRES.md）：多分辨率对照臂的粗网格 JEPA 权重 μ。总目标多一项
    # μ·L_JEPA(Φ(RZ), RZ*)：R 是训练批里空间一致性用的同一个 16→8 平均池化（batch.transfer），起点和真值都用它粗化，距离和 JEPA 项
    # 相同（池化真值监督，Jerry 2026-12-13 02:03 UTC 卡上定，不做自蒸馏）。0（默认）= 不加，目标式逐位不变。
    # 只接 matched_transformer、po_jepa_no_consistency（runtime.training.MULTIRES_LABELS，两者的损失标签都是 no_consistency）
    multires_weight: float = 0.0
    # SSTR（SPACE_CONSISTENCY_FORMS）：默认 "squared" 时空间项逐位不变
    space_consistency_form: str = "squared"

    def __post_init__(self) -> None:
        """拒绝非有限值、伪标量及偏离固定 p/LN 选择的配置。"""
        if self.consistency_metric not in ("raw_sum", "ln_mean", "input_scale"):
            raise ValueError("consistency_metric must be 'raw_sum', 'ln_mean' or 'input_scale'")
        if type(self.painter_consistency) is not str or self.painter_consistency not in PAINTER_CONSISTENCY:
            raise ValueError(f"painter_consistency must be one of {PAINTER_CONSISTENCY}")
        if (type(self.consistency_normalization) is not str
                or self.consistency_normalization not in CONSISTENCY_NORMALIZATIONS):
            raise ValueError(f"consistency_normalization must be one of {CONSISTENCY_NORMALIZATIONS}")
        if type(self.time_consistency) is not str or self.time_consistency not in TIME_CONSISTENCY_SOURCES:
            raise ValueError(f"time_consistency must be one of {TIME_CONSISTENCY_SOURCES}")
        if type(self.space_consistency_form) is not str or self.space_consistency_form not in SPACE_CONSISTENCY_FORMS:
            raise ValueError(f"space_consistency_form must be one of {SPACE_CONSISTENCY_FORMS}")
        if self.space_consistency_form == "invariant":
            # SSTR：尺度不变形式只在 raw 空间上严格成立（ln_mean 逐路径 LN 后只一阶）；它整个替换了空间项的分母，
            # 和只改分母的 CNORM 均衡分母同开时，后者对空间项不起作用、只剩时间项，口径含糊，拒绝
            if self.consistency_metric == "ln_mean":
                raise ValueError("space_consistency_form 'invariant' is defined on raw differences: consistency_metric must be "
                                 "'raw_sum' or 'input_scale'")
            if self.consistency_normalization != "lemma":
                raise ValueError("space_consistency_form 'invariant' replaces the spatial denominator: it does not combine with "
                                 "consistency_normalization 'balanced'")
        if type(self.temporal_partition) is not str or self.temporal_partition not in TEMPORAL_PARTITIONS:
            raise ValueError("temporal_partition must be 'bisection' or 'dyadic'")
        if type(self.consistency_warmup_updates) is not int or self.consistency_warmup_updates < 0:
            raise ValueError("consistency_warmup_updates must be a nonnegative integer")
        if type(self.lr_decay_updates) is not int or self.lr_decay_updates < 0:
            raise ValueError("lr_decay_updates must be a nonnegative integer")
        if (type(self.lr_warmup_updates) is not int or self.lr_warmup_updates < 0
                or (self.lr_decay_updates and self.lr_warmup_updates >= self.lr_decay_updates)):
            raise ValueError("lr_warmup_updates must be a nonnegative integer smaller than lr_decay_updates")
        if isinstance(self.lr_min, bool) or not isinstance(self.lr_min, Real) or not 0 < self.lr_min <= 1e-3:
            raise ValueError("lr_min must be a real number in (0, 1e-3]")
        for name in ("jepa_exponent", "layer_norm_epsilon", "time_epsilon",
                     "space_epsilon", "time_weight", "space_weight", "grad_clip_norm", "segment_truth_weight",
                     "coarse_state_weight", "multires_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real scalar, not bool/tensor/array")
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"{name} must be finite")
            if name.endswith("weight") or name == "grad_clip_norm":
                if value < 0:
                    raise ValueError(f"{name} must be nonnegative")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.jepa_exponent != 1.0:
            raise ValueError("jepa_exponent must be the fixed first-round value 1.0")
        if self.layer_norm_epsilon != 1e-5:
            raise ValueError("layer_norm_epsilon must be the fixed first-round value 1e-5")
        if self.time_consistency == "structure" and (self.time_weight != 0 or self.segment_truth_weight != 0):
            raise ValueError("time_consistency 'structure' keeps the time loss out of the objective: time_weight and "
                             "segment_truth_weight must be 0")


@dataclass(frozen=True)
class ReducedLoss:
    """逐样本 per_sample [B] 与零维 mean，不隐含归约或 detach。

    JEPA 为 float32，一致性损失为 float64；同设备并保留预测梯度。
    """

    per_sample: Tensor
    mean: Tensor


# METHOD（Codex METHOD1b P2）：协议里可以没有的 LossConfig 字段。默认协议（configs/train/v4.yaml）不写它们，保持和底座逐键相同；
# 方法开关打开时 checks.load_protocol 才把它们合并进协议
# CNORM：consistency_normalization 同理，开关二打开时才进协议
# MRES：multires_weight 同理，多分辨率对照臂打开时才进协议
# SSTR：space_consistency_form 同理，开关打开（inv）时才进协议
OPTIONAL_PROTOCOL_LOSS_FIELDS = ("coarse_state_weight", "painter_consistency", "consistency_normalization", "time_consistency",
                                 "multires_weight", "space_consistency_form")


def loss_config_from_protocol(loss: dict) -> LossConfig:
    """协议的 loss 段 → LossConfig：每个字段都要在协议里，OPTIONAL_PROTOCOL_LOSS_FIELDS 缺省时取 dataclass 默认值（开关关）。"""
    from dataclasses import fields
    return LossConfig(**{f.name: loss[f.name] for f in fields(LossConfig)
                         if f.name in loss or f.name not in OPTIONAL_PROTOCOL_LOSS_FIELDS})


def jepa_distance(raw_prediction: Tensor, raw_target: Tensor, *, config: LossConfig) -> ReducedLoss:
    """式14：双侧局部 LN 后的逐样本 MAE。

    P/Y 为同形同设备有限 float32 [B,N,E]，允许非连续输入，特征无量纲。
    仅 Y.detach()；LN=(z-mu)/sqrt(var+eps)，总体方差沿 E，返回
    mean_(N,E)|LN(P)-LN(Y)| 及 batch 均值。固定 p=1，LN 不写回 raw。
    保持预测及共享源梯度，服从 no_grad，不广播、转精度或设备。
    标签时空配对由调用者保证；形状/设备/非有限计算错误直接抛出。
    """
    if not isinstance(config, LossConfig):
        raise TypeError("config must be a LossConfig")
    config.__post_init__()
    for name, value in (("raw_prediction", raw_prediction), ("raw_target", raw_target)):
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a tensor")
        if value.is_nested or value.layout != torch.strided or value.is_meta:
            raise ValueError(f"{name} must be a real dense tensor")
        if torch.is_inference(value):
            raise ValueError(f"{name} must not be an inference tensor")
        if value.dtype != torch.float32:
            raise TypeError(f"{name} must be float32; adapt explicitly with E02 first")
        if value.ndim != 3 or any(size <= 0 for size in value.shape):
            raise ValueError(f"{name} must have shape [positive B, positive N, positive E]")
        if value.device.type not in ("cpu", "cuda") or (value.device.type == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"{name} must use a CPU or available CUDA device")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain finite values")
    if raw_prediction.shape != raw_target.shape:
        raise ValueError("prediction and target must have exactly the same shape; no broadcasting")
    if raw_prediction.device != raw_target.device:
        raise ValueError("prediction and target must share the same actual device")
    # 配置允许合法Real子类；仅将固定epsilon交为原生算子所需float，不转换raw。
    epsilon = float(config.layer_norm_epsilon)
    prediction = F.layer_norm(raw_prediction, (raw_prediction.shape[-1],), eps=epsilon)
    target = F.layer_norm(raw_target.detach(), (raw_target.shape[-1],), eps=epsilon)
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("JEPA LayerNorm must produce finite values")
    per_sample = torch.abs(prediction-target).mean(dim=(1, 2))
    mean = per_sample.mean()
    if (per_sample.dtype != torch.float32 or mean.dtype != torch.float32
        or not torch.isfinite(per_sample).all() or not torch.isfinite(mean)):
        raise ValueError("JEPA reduction must produce finite float32 values")
    return ReducedLoss(per_sample, mean)


def input_scale(raw_z: Tensor) -> Tensor:
    """v5：逐样本输入尺度 s^2=mean_(N,E)(Z-mean(Z))^2，float64 [B]，停梯度；一致性缺陷与 TCD/SCD 的归一化分母。"""
    scale = raw_z.detach().to(dtype=torch.float64).var(dim=(1, 2), unbiased=False)
    if not torch.isfinite(scale).all():                          # ACTS1-fix3: non-finite and degenerate apart
        raise ValueError("input scale is nonfinite")
    if torch.any(scale <= 0):
        raise ValueError("input scale must be strictly positive (a constant input sample)")
    return scale


def _consistency_difference(first: Tensor, second: Tensor, difference: Tensor, config: LossConfig,
                            scale: Tensor | None = None) -> Tensor:
    """一致性缺陷的 float64 差：raw_sum 直接用保存的 raw 差；ln_mean 用 LN(first)-LN(second)；
    input_scale 用保存的 raw 差除以输入尺度 s（两条路径共用同一个 s）。

    LN 与 JEPA 目标相同（无 affine、eps=layer_norm_epsilon，沿 E），两侧都保留梯度。
    """
    if config.consistency_metric == "raw_sum":
        return difference.to(dtype=torch.float64)
    if config.consistency_metric == "input_scale":
        if scale is None or scale.shape != difference.shape[:1]:
            raise ValueError("input_scale metric requires a per-sample input scale [B]")
        return difference.to(dtype=torch.float64)/scale.to(device=difference.device).sqrt()[:, None, None]
    eps = float(config.layer_norm_epsilon)
    a = F.layer_norm(first, (first.shape[-1],), eps=eps)
    b = F.layer_norm(second, (second.shape[-1],), eps=eps)
    return (a-b).to(dtype=torch.float64)


def _consistency_reduce(d64: Tensor, config: LossConfig) -> Tensor:
    """raw_sum 沿 (N,E) 求平方和；ln_mean / input_scale 沿 (N,E) 取平方均值，使 lambda 跨网格可比。"""
    if config.consistency_metric == "raw_sum":
        return d64.square().sum(dim=(1, 2))
    return d64.square().mean(dim=(1, 2))


@dataclass(frozen=True)
class TotalLoss:
    """式17：保存三项原归约、两项加权值与总和，保留计算图。

    JEPA 为 float32，时空项和三个合计字段为同设备零维 float64。
    """

    jepa: ReducedLoss
    time: ReducedLoss
    space: ReducedLoss
    weighted_time: Tensor
    weighted_space: Tensor
    total: Tensor


def weighted_total_loss(jepa: ReducedLoss, time: ReducedLoss, space: ReducedLoss,
                        *, config: LossConfig, consistency_scale: float = 1.0) -> TotalLoss:
    """式17：JEPA.mean + lambda_t*time.mean + lambda_s*space.mean。

    各 per_sample 非空一维，mean 零维，均有限非负；三项同设备，JEPA
    为 float32、时空为 float64，允许样本数不同，不重算调用者 mean。
    加权值和 total 为 float64，保持全部梯度。正乘积下溢为 0、乘积或
    总和溢出时报精度不足；显式零权重/零损失合法，输入仍必须有限。
    """
    if not isinstance(config, LossConfig):
        raise TypeError("config must be a LossConfig")
    config.__post_init__()
    device = None
    for name, loss, dtype in (("jepa", jepa, torch.float32), ("time", time, torch.float64),
                              ("space", space, torch.float64)):
        if not isinstance(loss, ReducedLoss):
            raise TypeError(f"{name} must be ReducedLoss")
        for field in ("per_sample", "mean"):
            value = getattr(loss, field)
            if not isinstance(value, Tensor):
                raise TypeError(f"{name}.{field} must be Tensor")
            if value.is_nested or value.layout != torch.strided or value.is_meta or torch.is_inference(value):
                raise ValueError(f"{name}.{field} must be ordinary dense tensor")
            if value.dtype != dtype:
                raise TypeError(f"{name}.{field} has incorrect loss role dtype")
            if (value.device.type not in ("cpu", "cuda")
                or (value.device.type == "cuda" and not torch.cuda.is_available())):
                raise ValueError("losses must use CPU or available CUDA")
            if device is None:
                device = value.device
            if value.device != device:
                raise ValueError("all loss fields must share actual device")
            if not torch.isfinite(value).all():                  # ACTS1-fix3
                raise ValueError("loss fields are nonfinite")
            if torch.any(value < 0):
                raise ValueError("loss fields must be nonnegative")
        if loss.per_sample.ndim != 1 or loss.per_sample.numel() == 0 or loss.mean.ndim != 0:
            raise ValueError("per_sample must be nonempty 1D and mean scalar")
    scale = float(consistency_scale)
    if not isinstance(consistency_scale, bool) and not math.isfinite(scale):   # ACTS1-fix3
        raise ValueError("consistency_scale is nonfinite")
    if isinstance(consistency_scale, bool) or not 0 <= scale <= 1:
        raise ValueError("consistency_scale must be a number in [0,1]")
    weighted = []
    for weight, mean in ((config.time_weight, time.mean), (config.space_weight, space.mean)):
        scalar = float(weight)*scale
        if not math.isfinite(scalar) or (weight > 0 and scale > 0 and scalar == 0):
            raise ValueError("positive loss weight is not representable in float64")
        value = scalar*mean
        if not torch.isfinite(value):                            # ACTS1: an overflow is a non-finite loss
            raise ValueError("weighted positive loss is nonfinite in float64 (overflow)")
        if scalar > 0 and mean > 0 and value == 0:
            raise ValueError("weighted positive loss is not representable in float64 (underflow)")
        weighted.append(value)
    total = jepa.mean.to(dtype=torch.float64)+weighted[0]+weighted[1]
    if not torch.isfinite(total):
        raise ValueError("total loss must remain finite float64")
    return TotalLoss(jepa, time, space, weighted[0], weighted[1], total)


@dataclass(frozen=True)
class TemporalPredictions:
    """式15的 direct/intermediate/composed/difference，保留全部预测图。

    四 raw 字段为模型 float32 [B,N,E]，difference=direct-composed；
    tau/sigma 为无梯度 CPU float64 [B] 正周期。中间反馈不 LN 或 detach。
    """

    direct: Tensor
    intermediate: Tensor
    composed: Tensor
    difference: Tensor
    tau: Tensor
    sigma: Tensor
    # v5：输入 Z_t 的逐样本尺度 s^2（float64 [B]，停梯度）；input_scale 度量需要，其他度量可为 None。
    input_scale: Tensor | None = None
    # METHOD 开关一：direct 那次 Φ 的 (Y_0, Y_T) 状态场 [B,N,d]（只在 keep_direct_latent 时有，带梯度；否则 None）
    direct_latent: tuple | None = None


def _temporal_raw_contract(value: Tensor, name: str) -> None:
    """核有限稠密 float32 [B,N,E] raw 边界，不转换或修改输入。"""
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.is_nested or value.layout != torch.strided or value.is_meta:
        raise ValueError(f"{name} must be a real dense tensor")
    if torch.is_inference(value):
        raise ValueError(f"{name} must not be an inference tensor")
    if value.dtype != torch.float32:
        raise TypeError(f"{name} must be model float32")
    if value.ndim != 3 or any(size <= 0 for size in value.shape):
        raise ValueError(f"{name} must be [positive B, positive N, positive E]")
    if value.device.type not in ("cpu", "cuda") or (value.device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"{name} must use a CPU or available CUDA device")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values")


def _temporal_time_contract(value: Tensor, name: str, batch: int) -> None:
    """核无梯度 CPU float64 [B] 正控制周期，不广播。"""
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor")
    if (value.is_nested or value.layout != torch.strided or value.device.type != "cpu"
        or value.dtype != torch.float64 or value.shape != (batch,) or value.requires_grad):
        raise ValueError(f"{name} must be CPU float64 [B] without gradient")
    if not torch.isfinite(value).all():                          # ACTS1-fix3
        raise ValueError(f"{name} is nonfinite")
    if torch.any(value <= 0):
        raise ValueError(f"{name} must be strictly positive")


def _direct_prediction(model, raw_z: Tensor, controls: ActionSegments, duration: Tensor, grid: GridSpec, keep_latent: bool):
    """METHOD 开关一：长支 direct。keep_latent=False 时就是 model(...)（原写法）；True 时走同一个内核 _predict_raw_with_trace
    （forward 本身就是它的 raw_prediction，所以 raw 逐位相同），另把这次 Φ 的起点、终点状态场 (Y_0, Y_T) 带出来，不多算一次 Φ。"""
    if not keep_latent:
        return model(raw_z, controls, duration, grid), None
    trace = model._predict_raw_with_trace(raw_z, controls, duration, grid, collect_trace=False)
    return trace.raw_prediction, (model.synthesize(trace.query.initial_coefficients, trace.query), trace.synthesized)


def temporal_predictions(model: POJEPA, raw_z: Tensor, controls: ActionSegments,
                         tau: Tensor, sigma: Tensor, grid: GridSpec, *, keep_direct_latent: bool = False) -> TemporalPredictions:
    """式15：同一路径切分后，显式调用同一完整 Phi 三次。

    raw_z 为模型 float32 [B,N,E]，grid/controls 在预测前已知；tau/sigma
    为无梯度 CPU float64 [B] 正周期，切分保留幅值、来源和精确时长。
    direct=Phi(Z,u1⊕u2,tau+sigma)，intermediate=Phi(Z,u1,tau)，
    composed=Phi(intermediate,u2,sigma)。第三次重建投影、图谱、上下文和动力学，
    仅接 raw 中间预测，不继承隐藏状态、detach、LN 或真实中间观察。
    返回 float32 差与原时长 CPU 副本；欠覆盖和时间精度错误保留。
    """
    if not isinstance(model, POJEPA):
        raise TypeError("model must be a POJEPA")
    if not isinstance(controls, ActionSegments):
        raise TypeError("controls must be ActionSegments")
    if not isinstance(grid, GridSpec):
        raise TypeError("grid must be a GridSpec")
    _temporal_raw_contract(raw_z, "raw_z")
    grid.__post_init__()
    _temporal_time_contract(tau, "tau", raw_z.shape[0])
    _temporal_time_contract(sigma, "sigma", raw_z.shape[0])
    pair = split_action_segments(controls, tau=tau, sigma=sigma)
    long_controls = concatenate_action_segments(pair.first, pair.second)
    total = tau+sigma
    direct, latent = _direct_prediction(model, raw_z, long_controls, total, grid, keep_direct_latent)
    intermediate = model(raw_z, pair.first, tau, grid)
    composed = model(intermediate, pair.second, sigma, grid)
    difference = direct-composed
    if not torch.isfinite(difference).all():
        raise ValueError("temporal raw float32 difference must remain finite")
    return TemporalPredictions(direct, intermediate, composed, difference, tau.clone(), sigma.clone(),
                               input_scale(raw_z), latent)


def temporal_consistency_loss(predictions: TemporalPredictions, *, config: LossConfig) -> ReducedLoss:
    """式15：sum_(N,E)(difference64²)/((tau*sigma)²+time_epsilon)，再 mean_B。

    四 raw 字段同形同设备 float32 [B,N,E]；时间为无梯度 CPU float64 [B]
    正周期，epsilon 单位周期^4。结果 [B]/零维均为同设备 float64，保留
    两支与反馈梯度。直接使用保存的 difference，其来源由生产器保证。
    不除元素数、开方或 LN；分母须有限正，epsilon 转换下溢及非有限结果报错。
    CNORM 开关二 balanced：分母换成 min(τ, σ)² + time_epsilon（一阶局部缺陷）。
    """
    if not isinstance(predictions, TemporalPredictions):
        raise TypeError("predictions must be TemporalPredictions")
    if not isinstance(config, LossConfig):
        raise TypeError("config must be a LossConfig")
    config.__post_init__()
    for name in ("direct", "intermediate", "composed", "difference"):
        value = getattr(predictions, name)
        _temporal_raw_contract(value, name)
        if value.shape != predictions.direct.shape or value.device != predictions.direct.device:
            raise ValueError("temporal raw fields must share the same shape and actual device")
    difference = predictions.difference
    _temporal_time_contract(predictions.tau, "tau", difference.shape[0])
    _temporal_time_contract(predictions.sigma, "sigma", difference.shape[0])
    epsilon = float(config.time_epsilon)
    if not math.isfinite(epsilon):                                # ACTS1-fix3
        raise ValueError("time_epsilon is nonfinite in float64")
    if epsilon <= 0:
        raise ValueError("time_epsilon precision must remain strictly positive in float64")
    d64 = _consistency_difference(predictions.direct, predictions.composed, difference, config, predictions.input_scale)
    tau64 = predictions.tau.to(device=d64.device, dtype=torch.float64)
    sigma64 = predictions.sigma.to(device=d64.device, dtype=torch.float64)
    numerator = _consistency_reduce(d64, config)
    # CNORM 开关二：balanced 时 c₁ = min(τ, σ)（两段的一阶局部缺陷），lemma 时 τσ
    coefficient = torch.minimum(tau64, sigma64) if config.consistency_normalization == "balanced" else tau64*sigma64
    denominator = coefficient.square()+epsilon
    if not torch.isfinite(numerator).all() or not torch.isfinite(denominator).all():   # ACTS1-fix3
        raise ValueError("temporal numerator or denominator is nonfinite in float64")
    if torch.any(denominator <= 0):
        raise ValueError("temporal denominator must remain strictly positive in float64")
    per_sample = numerator/denominator
    mean = per_sample.mean()
    if not torch.isfinite(per_sample).all() or not torch.isfinite(mean):
        raise ValueError("temporal reduction must remain finite float64")
    return ReducedLoss(per_sample, mean)


def dyadic_level_options(duration_cycles: float) -> tuple[int, ...]:
    """S28b：时长 T（控制周期）允许抽的 k：DYADIC_LEVELS 里段长 T/2^k ≥ 0.25 周期的那些（T=1 → (1, 2)，T≥2 → (1, 2, 3)）。"""
    if isinstance(duration_cycles, bool) or not isinstance(duration_cycles, Real):
        raise TypeError("duration_cycles must be a real scalar")
    value = float(duration_cycles)
    if not math.isfinite(value):                                  # ACTS1-fix3
        raise ValueError("duration_cycles is nonfinite")
    if value <= 0:
        raise ValueError("duration_cycles must be strictly positive")
    return tuple(k for k in DYADIC_LEVELS if value/2**k >= DYADIC_MIN_SEGMENT_CYCLES)


def dyadic_levels(duration: Tensor, sample_ids: tuple[str, ...], *, step: int) -> Tensor:
    """S28b：每个样本从允许的 k 里均匀抽一个（Jerry 2026-11-17），返回 CPU int64 [B]。

    抽法是确定的哈希，不读写任何随机状态：k_b = options_b[int(SHA256("po-jepa-dyadic-v1|step|b|id")[:8]) mod |options_b|]。
    同一步、同一批（各条件共用同一查询序列）抽到的 k 相同；续训从 completed_steps 接上同一串 k，检查点不用另存状态。
    duration 是 CPU float64 [B] 正周期（训练批里等于 τ+σ），sample_ids 每行一个非空字符串，step 是非负 int。
    """
    if type(step) is not int or step < 0:
        raise ValueError("step must be a nonnegative native int")
    if type(sample_ids) is not tuple or not sample_ids or any(type(s) is not str or not s.strip() for s in sample_ids):
        raise ValueError("sample_ids must be a nonempty tuple of nonempty strings")
    _temporal_time_contract(duration, "duration", len(sample_ids))
    levels = []
    for row, (value, sample) in enumerate(zip(duration.tolist(), sample_ids)):
        options = dyadic_level_options(value)
        if not options:
            raise ValueError(f"duration {value} has no dyadic level with segments of at least {DYADIC_MIN_SEGMENT_CYCLES} cycles")
        digest = hashlib.sha256(f"po-jepa-dyadic-v1|{step}|{row}|{sample}".encode("utf-8")).digest()
        levels.append(options[int.from_bytes(digest[:8], "big") % len(options)])
    return torch.tensor(levels, dtype=torch.int64)


def dyadic_first_order_coefficient(duration: Tensor, levels: Tensor) -> Tensor:
    """CNORM 开关二：一阶局部缺陷下引理 5.4 的系数 c₁(Π_k) = Σ_{i≥2} min(t_{i−1}, τ_i)；CPU float64 [B]。

    2^k 等分时每段 h = T/2^k，t_{i−1} = (i−1)h ≥ h，所以 c₁ = (2^k − 1)h = T(1 − 2^{−k})。k = 1 时 = T/2 = min(τ, σ)，
    和二等分 balanced 分母里的 min(τ, σ) 相同。
    """
    factor = torch.tensor([1.-2.**-int(k) for k in levels.tolist()], dtype=torch.float64)
    return duration*factor


def dyadic_coefficient(duration: Tensor, levels: Tensor) -> Tensor:
    """引理 5.4 的 c(Π_k) = Σ_{i≥2} t_{i−1}τ_i，2^k 等分时 = T²(1 − 2^{−k})/2；CPU float64 [B]。

    k = 1 时 = T²/4，和二等分分母里的 τσ = (T/2)(T/2) 逐位相同（只差 2 的幂次缩放）。
    """
    factor = torch.tensor([(1.-2.**-int(k))/2. for k in levels.tolist()], dtype=torch.float64)
    return duration.square()*factor


@dataclass(frozen=True)
class PartitionPredictions:
    """S28b：引理 5.4 左边的两支，direct = Φ_T(Z; u1⊕u2)（和二等分同一次长支，JEPA 项照旧用它），
    composed = Φ_{Π_k}(Z; u)（2^k 段逐段完整 Φ，每段输入是上一段的 raw 预测），difference = direct − composed。

    三个 raw 字段为模型 float32 [B,N,E]，保留两支梯度；duration 是 CPU float64 [B] 的 T，levels 是 CPU int64 [B] 的 k。
    """

    direct: Tensor
    composed: Tensor
    difference: Tensor
    duration: Tensor
    levels: Tensor
    input_scale: Tensor | None = None
    direct_latent: tuple | None = None   # METHOD 开关一，同 TemporalPredictions.direct_latent


def _levels_contract(levels: Tensor, duration: Tensor) -> None:
    """levels 是 CPU int64 [B]、无梯度，每行的 k 在 dyadic_level_options(T) 里。"""
    if (not isinstance(levels, Tensor) or levels.is_nested or levels.layout != torch.strided
            or levels.device.type != "cpu" or levels.dtype != torch.int64 or levels.shape != duration.shape
            or levels.requires_grad):
        raise ValueError("levels must be CPU int64 [B] without gradient")
    for k, value in zip(levels.tolist(), duration.tolist()):
        if k not in dyadic_level_options(value):
            raise ValueError(f"level k={k} is not allowed for duration {value}")


def _partition_core(model, raw_z: Tensor, controls: ActionSegments, tau: Tensor, sigma: Tensor,
                    levels: Tensor, grid: GridSpec, *, keep_direct_latent: bool = False) -> PartitionPredictions:
    """POJEPA 与通用模型共用的引理 5.4 两支（调用者先核模型类型）。

    direct 和 temporal_predictions 的长支逐行相同（同样把 u 在 τ 处切开再拼成 u1⊕u2）。composed 按 k 分组：
    第 g 组 2^k 段，第 i 段的动作是原控制 [i·h, (i+1)·h) 的精确交集（h = T/2^k，与 split_action_segments 同一切法），
    输入是上一段的 raw 输出，不 LN、不 detach、不读真实中间帧。整批同一个 k 时不分组，所以全是 k = 1 时和二等分逐位相同。
    """
    if not isinstance(controls, ActionSegments):
        raise TypeError("controls must be ActionSegments")
    if not isinstance(grid, GridSpec):
        raise TypeError("grid must be a GridSpec")
    _temporal_raw_contract(raw_z, "raw_z")
    grid.__post_init__()
    batch = raw_z.shape[0]
    _temporal_time_contract(tau, "tau", batch)
    _temporal_time_contract(sigma, "sigma", batch)
    if not torch.equal(tau, sigma):
        raise ValueError("dyadic partition requires the equal-halves query tau == sigma == T/2")
    total = tau+sigma
    _levels_contract(levels, total)
    pair = split_action_segments(controls, tau=tau, sigma=sigma)
    long_controls = concatenate_action_segments(pair.first, pair.second)
    direct, latent = _direct_prediction(model, raw_z, long_controls, total, grid, keep_direct_latent)
    composed = None
    for k in sorted(set(levels.tolist())):
        rows = [b for b, level in enumerate(levels.tolist()) if level == k]
        whole = len(rows) == batch
        index = torch.tensor(rows, dtype=torch.int64)
        state = raw_z if whole else select_rows(raw_z, index)   # CTX：观测挂着上下文时一并取行（没挂时就是 index_select）
        path = controls if whole else select_action_rows(controls, rows)
        length = (total if whole else total.index_select(0, index))/2**k
        for i in range(2**k):
            segment = _exact_split_slice(path, start=length*i, duration=length)
            state = model(state, segment, length.clone(), grid)
        if whole:
            composed = state
        else:
            base = torch.zeros_like(direct) if composed is None else composed
            composed = base.index_copy(0, index.to(raw_z.device), state)
    difference = direct-composed
    if not torch.isfinite(difference).all():
        raise ValueError("partition raw float32 difference must remain finite")
    return PartitionPredictions(direct, composed, difference, total.clone(), levels.clone(), input_scale(raw_z), latent)


def partition_predictions(model: POJEPA, raw_z: Tensor, controls: ActionSegments, tau: Tensor, sigma: Tensor,
                          levels: Tensor, grid: GridSpec, *, keep_direct_latent: bool = False) -> PartitionPredictions:
    """S28b：引理 5.4 / 式 (partition_rollout) 的 Φ_T(Z) 与 Φ_{Π_k}(Z)，每次更新 1 + Σ_{不同 k} 2^k 次完整 Φ。"""
    if not isinstance(model, POJEPA):
        raise TypeError("model must be a POJEPA")
    return _partition_core(model, raw_z, controls, tau, sigma, levels, grid, keep_direct_latent=keep_direct_latent)


def partition_consistency_loss(predictions: PartitionPredictions, *, config: LossConfig) -> ReducedLoss:
    """S28b：L_time = mean_B[ δ(Φ_T(Z), Φ_{Π_k}(Z)) / (c(Π_k)² + ε) ]，c(Π_k) = T²(1 − 2^{−k})/2。

    分子和 temporal_consistency_loss 同一个 δ（_consistency_difference + _consistency_reduce，input_scale 度量下是
    mean_(N,E)(D/s)²），只把分母 (τσ)² + ε 换成 c(Π_k)² + ε；k = 1 时两者逐位相同。结果 [B]/零维为同设备 float64。
    CNORM 开关二 balanced：分母换成 c₁(Π_k)² + ε，c₁(Π_k) = T(1 − 2^{−k})（dyadic_first_order_coefficient）。
    """
    if not isinstance(predictions, PartitionPredictions):
        raise TypeError("predictions must be PartitionPredictions")
    if not isinstance(config, LossConfig):
        raise TypeError("config must be a LossConfig")
    config.__post_init__()
    for name in ("direct", "composed", "difference"):
        value = getattr(predictions, name)
        _temporal_raw_contract(value, name)
        if value.shape != predictions.direct.shape or value.device != predictions.direct.device:
            raise ValueError("partition raw fields must share the same shape and actual device")
    difference = predictions.difference
    _temporal_time_contract(predictions.duration, "duration", difference.shape[0])
    _levels_contract(predictions.levels, predictions.duration)
    epsilon = float(config.time_epsilon)
    if not math.isfinite(epsilon):                                # ACTS1-fix3
        raise ValueError("time_epsilon is nonfinite in float64")
    if epsilon <= 0:
        raise ValueError("time_epsilon precision must remain strictly positive in float64")
    d64 = _consistency_difference(predictions.direct, predictions.composed, difference, config, predictions.input_scale)
    numerator = _consistency_reduce(d64, config)
    # CNORM 开关二：balanced 时换成一阶系数 c₁(Π_k) = T(1 − 2^{−k})
    coefficient = (dyadic_first_order_coefficient if config.consistency_normalization == "balanced"
                   else dyadic_coefficient)(predictions.duration, predictions.levels).to(device=d64.device)
    denominator = coefficient.square()+epsilon
    if not torch.isfinite(numerator).all() or not torch.isfinite(denominator).all():   # ACTS1-fix3
        raise ValueError("partition numerator or denominator is nonfinite in float64")
    if torch.any(denominator <= 0):
        raise ValueError("partition denominator must remain strictly positive in float64")
    per_sample = numerator/denominator
    mean = per_sample.mean()
    if not torch.isfinite(per_sample).all() or not torch.isfinite(mean):
        raise ValueError("partition reduction must remain finite float64")
    return ReducedLoss(per_sample, mean)


def temporal_phi_calls(config: LossConfig, duration: Tensor, sample_ids: tuple[str, ...], step: int | None) -> int:
    """S28b：time_consistency 一次调用的完整 Φ 次数（读出计数核对用）。

    二等分 3（direct、intermediate、composed）；多段切分 1 + Σ_{这批抽到的不同 k} 2^k（direct 一次，每组 2^k 段）。
    """
    if not isinstance(config, LossConfig):
        raise TypeError("config must be a LossConfig")
    if config.temporal_partition == "bisection":
        return 3
    if step is None:
        raise ValueError("dyadic temporal partition needs the explicit update index step")
    return 1+sum(2**k for k in set(dyadic_levels(duration, sample_ids, step=step).tolist()))


def time_consistency(model, raw_z: Tensor, controls: ActionSegments, tau: Tensor, sigma: Tensor, grid: GridSpec,
                     *, config: LossConfig, step: int | None, sample_ids: tuple[str, ...], generic: bool = False,
                     keep_direct_latent: bool = False):
    """S28b：按 config.temporal_partition 选时间一致性，返回 (predictions, ReducedLoss)；predictions.direct 是 JEPA 项的长支。

    bisection：temporal_predictions + temporal_consistency_loss（原式15，3 次 Φ，step 不用）。
    dyadic：dyadic_levels(τ+σ, sample_ids, step) 抽 k，partition_predictions + partition_consistency_loss。
    generic=True 时用 generic_consistency 的同名函数（transformer_consistency，只把 POJEPA 类型检查换成通用合同）。
    """
    if not isinstance(config, LossConfig):
        raise TypeError("config must be a LossConfig")
    config.__post_init__()
    if generic:
        from . import generic_consistency as owner
    else:
        import sys
        owner = sys.modules[__name__]
    # METHOD 开关一：要 direct 的状态场时才传这个关键字（通用模型 generic_consistency 没有状态场，也不收它）
    extra = dict(keep_direct_latent=True) if keep_direct_latent else {}
    if keep_direct_latent and generic:
        raise ValueError("keep_direct_latent needs a PO-JEPA model (the generic models have no latent state field)")
    if config.temporal_partition == "bisection":
        predictions = owner.temporal_predictions(model, raw_z, controls, tau, sigma, grid, **extra)
        return predictions, temporal_consistency_loss(predictions, config=config)
    if step is None:
        raise ValueError("dyadic temporal partition needs the explicit update index step")
    levels = dyadic_levels(tau+sigma, sample_ids, step=step)
    predictions = owner.partition_predictions(model, raw_z, controls, tau, sigma, levels, grid, **extra)
    return predictions, partition_consistency_loss(predictions, config=config)


@dataclass(frozen=True)
class SpatialPredictions:
    """式16：restricted_prediction=R Phi(Z)、coarse_prediction=Phi(RZ) 及其差。

    三 raw 字段为同设备 float32 [B,N_target,E]，保留两支梯度。duration
    为无梯度 CPU float64 [B] 正周期，target_grid 为同一 R 转移后的真实坐标。
    """

    restricted_prediction: Tensor
    coarse_prediction: Tensor
    difference: Tensor
    duration: Tensor
    target_grid: GridSpec
    # v5：细网格输入 Z_t^h 的逐样本尺度 s^2，粗细两侧共用。
    input_scale: Tensor | None = None
    # SSTR：尺度不变空间项要的两个量（只在 spatial_predictions 收到 raw_target 时有，否则 None）：
    # coarse_start = RZ（模型 float32 [B,N_target,E]，和 coarse 支的起点是同一个张量）；
    # reference_energy = mean_(N,E)((RZ* − RZ)²)，float64 [B]，停梯度（真实未来经同一个 R 粗化，定 ε_inv 的尺度）。
    coarse_start: Tensor | None = None
    reference_energy: Tensor | None = None


def coarse_input(model, raw_z: Tensor, transfer: SpatialTransfer, *, moments: bool = True) -> tuple[Tensor, dict]:
    """SSTR2：粗支的输入 (RZ, 前向的额外参数)。模型带块内一阶矩读入（moment_gain 不是 None，dg 打开）且 R 是 2×2 块平均时，额外参数是
    dict(moments=block_moments(Z))；否则是空 dict（12×12 的双线性 R、dg 关的模型、identity 等，和以前同一个调用）。moments=False 给
    “只用块平均”的口径（SCD 两种口径都报）。凡是用池化粗输入的地方都经这里，保证同一种粗化。"""
    coarse_z = apply_spatial_transfer(raw_z, transfer)
    if moments and getattr(model, "moment_gain", None) is not None and carries_block_moments(transfer):
        return coarse_z, dict(moments=block_moments(raw_z, transfer))
    return coarse_z, {}


def spatial_predictions(model: POJEPA, raw_z: Tensor, controls: ActionSegments,
                        duration: Tensor, transfer: SpatialTransfer, *, raw_target: Tensor | None = None,
                        moments: bool = True) -> SpatialPredictions:
    """式16：比较同一完整 Phi 的 R Phi(Z) 与 Phi(RZ)。

    raw_z 为模型 float32 [B,N_source,E]，允许非连续输入及源梯度；控制
    预测前已知，duration 为无梯度 CPU float64 [B] 正周期，两支原样共用。
    fine=Phi(Z,source)，restricted=R(fine)，coarse=Phi(RZ,target)；
    粗支重建自身图谱、Pool 和完整动力学，不剪细模态或继承 query。
    R 保留梯度，target 坐标直接沿用 transfer.target，不 LN、detach 或重编码。
    SSTR：给 raw_target（真实未来 Z*，[B,N_source,E]，和 raw_z 同形）时另存 coarse_start = RZ 和
    reference_energy = mean_(N,E)((RZ* − RZ)²)（停梯度，float64），供尺度不变空间项用；两次 Φ 的调用和不给时逐位相同。
    SSTR2：粗支的输入经 coarse_input（dg 打开时带块内一阶矩；moments=False 时只用块平均，给 SCD 的另一种口径）。
    """
    if not isinstance(model, POJEPA):
        raise TypeError("model must be a POJEPA")
    if not isinstance(controls, ActionSegments):
        raise TypeError("controls must be ActionSegments")
    if not isinstance(transfer, SpatialTransfer):
        raise TypeError("transfer must be a SpatialTransfer")
    transfer.__post_init__()
    _temporal_raw_contract(raw_z, "raw_z")
    if (raw_z.shape[1] != transfer.source.height*transfer.source.width
        or raw_z.shape[2] != model.encoder_dim):
        raise ValueError("raw_z N/E must match transfer.source and model.encoder_dim")
    _temporal_time_contract(duration, "duration", raw_z.shape[0])
    fine_prediction = model(raw_z, controls, duration, transfer.source)
    restricted_prediction = apply_spatial_transfer(fine_prediction, transfer)
    _temporal_raw_contract(restricted_prediction, "restricted_prediction")
    coarse_z, coarse_kwargs = coarse_input(model, raw_z, transfer, moments=moments)
    _temporal_raw_contract(coarse_z, "coarse_z")
    coarse_prediction = model(coarse_z, controls, duration, transfer.target, **coarse_kwargs)
    difference = restricted_prediction-coarse_prediction
    if not torch.isfinite(difference).all():
        raise ValueError("spatial raw float32 difference must remain finite")
    extra = {} if raw_target is None else dict(coarse_start=coarse_z,
                                               reference_energy=spatial_reference_energy(raw_z, raw_target, coarse_z, transfer))
    return SpatialPredictions(restricted_prediction, coarse_prediction, difference,
                              duration.clone(), transfer.target, input_scale(raw_z), **extra)


def spatial_reference_energy(raw_z: Tensor, raw_target: Tensor, coarse_z: Tensor, transfer: SpatialTransfer) -> Tensor:
    """SSTR：reference_energy = mean_(N,E)((RZ* − RZ)²)，float64 [B]，停梯度（真实未来经同一个 R 粗化，定 ε_inv 的尺度）。
    TIERB：从 spatial_predictions 里原样提出来，generic_consistency.spatial_predictions（TF 加一致性）用同一个函数。"""
    if not isinstance(raw_target, Tensor) or raw_target.shape != raw_z.shape or raw_target.device != raw_z.device:
        raise ValueError("raw_target must match raw_z in shape and device")
    _temporal_raw_contract(raw_target, "raw_target")
    with torch.no_grad():
        change = apply_spatial_transfer(raw_target.detach(), transfer).to(torch.float64)-coarse_z.detach().to(torch.float64)
        energy = change.square().mean(dim=(1, 2))
    if not torch.isfinite(energy).all():
        raise ValueError("spatial reference change energy must be finite")
    return energy


def spatial_invariant_epsilon(reference_energy: Tensor) -> Tensor:
    """SSTR：ε_inv = SPACE_INVARIANT_EPSILON_FRACTION × median_B(reference_energy)（float64 零维，停梯度）。中位数取 torch.quantile 0.5
    （偶数个样本时是中间两个的平均）。中位数不为正的批拒绝（过半样本粗化后的真实变化为 0 就会这样，不只是全批为 0；粗化可能消掉
    细网格上的变化）：ε_inv = 0 时分母可以为 0，比值无定义。不加下限：那会改目标式（Codex SSTR1 F2）。"""
    if (not isinstance(reference_energy, Tensor) or reference_energy.dtype != torch.float64 or reference_energy.ndim != 1
            or reference_energy.numel() == 0 or reference_energy.requires_grad):
        raise ValueError("reference_energy must be a nonempty float64 [B] without gradient")
    epsilon = SPACE_INVARIANT_EPSILON_FRACTION*torch.quantile(reference_energy, 0.5)
    if not torch.isfinite(epsilon):                               # ACTS1-fix3: non-finite and degenerate apart
        raise ValueError("the scale-invariant spatial epsilon is nonfinite")
    if not epsilon > 0:
        raise ValueError("the scale-invariant spatial term needs a positive batch median of the coarse true-change energy "
                         "(epsilon must be positive)")
    return epsilon


def spatial_consistency_loss(predictions: SpatialPredictions, *, config: LossConfig) -> ReducedLoss:
    """式16：sum_(N_target,E)(difference64²)/(duration²+space_epsilon)，再 mean_B。

    三 raw 字段为同形同设备 float32 [B,N_target,E]，N 匹配 target_grid；
    duration 为无梯度 CPU float64 [B] 正周期，epsilon 为有限正周期²。
    结果 [B]/零维均为同设备 float64，保留两支梯度；直接使用保存 difference。
    不除元素数、开方或 LN；epsilon 下溢、分母非正/溢出和非有限结果报错。
    这是训练平方损失，与评价 SCD 的范数定义不同。
    CNORM 开关二 balanced：分母恒为 1（不按时长缩放，不加 epsilon）。
    """
    if not isinstance(predictions, SpatialPredictions):
        raise TypeError("predictions must be SpatialPredictions")
    if not isinstance(config, LossConfig):
        raise TypeError("config must be a LossConfig")
    config.__post_init__()
    if not isinstance(predictions.target_grid, GridSpec):
        raise TypeError("target_grid must be a GridSpec")
    predictions.target_grid.__post_init__()
    target_n = predictions.target_grid.height*predictions.target_grid.width
    for name in ("restricted_prediction", "coarse_prediction", "difference"):
        value = getattr(predictions, name)
        _temporal_raw_contract(value, name)
        if (value.shape != predictions.restricted_prediction.shape
            or value.device != predictions.restricted_prediction.device or value.shape[1] != target_n):
            raise ValueError("spatial raw fields must share shape/device and N must match target_grid")
    difference = predictions.difference
    _temporal_time_contract(predictions.duration, "duration", difference.shape[0])
    if config.space_consistency_form == "invariant":
        return _spatial_invariant_loss(predictions)
    epsilon = float(config.space_epsilon)
    if not math.isfinite(epsilon):                                # ACTS1-fix3
        raise ValueError("space_epsilon is nonfinite in float64")
    if epsilon <= 0:
        raise ValueError("space_epsilon precision must remain strictly positive in float64")
    d64 = _consistency_difference(predictions.restricted_prediction, predictions.coarse_prediction, difference, config,
                                  predictions.input_scale)
    t64 = predictions.duration.to(device=d64.device, dtype=torch.float64)
    numerator = _consistency_reduce(d64, config)
    # CNORM 开关二：balanced 时分母恒为 1（空间缺陷不按时长缩放）；lemma 时 τ² + ε
    denominator = torch.ones_like(t64) if config.consistency_normalization == "balanced" else t64.square()+epsilon
    if not torch.isfinite(numerator).all() or not torch.isfinite(denominator).all():   # ACTS1-fix3
        raise ValueError("spatial numerator or denominator is nonfinite in float64")
    if torch.any(denominator <= 0):
        raise ValueError("spatial denominator must remain strictly positive in float64")
    per_sample = numerator/denominator
    mean = per_sample.mean()
    if not torch.isfinite(per_sample).all() or not torch.isfinite(mean):
        raise ValueError("spatial reduction must remain finite float64")
    return ReducedLoss(per_sample, mean)


def _spatial_invariant_loss(predictions: SpatialPredictions) -> ReducedLoss:
    """SSTR：尺度不变空间项（SPACE_CONSISTENCY_FORMS 的说明）。per_sample_b = mean(δ_b²) / (mean(a_b²) + mean(b_b²) + ε_inv)，
    均值沿 (N_target, E)，全在 float64；a = restricted − RZ、b = coarse − RZ 带梯度（分母不停梯度，缩放不变靠它），ε_inv 停梯度。
    δ 直接用保存的 difference（和 squared 形式同一个分子），所以 δ = a − b 只差 float32 舍入。结果 [B]/零维 float64，值在 [0, 2] 内
    （mean(δ²) ≤ 2(mean(a²) + mean(b²))）。"""
    start, energy = predictions.coarse_start, predictions.reference_energy
    if start is None or energy is None:
        raise ValueError("the scale-invariant spatial term needs spatial_predictions(..., raw_target=...) "
                         "(coarse_start and reference_energy)")
    _temporal_raw_contract(start, "coarse_start")
    if start.shape != predictions.restricted_prediction.shape or start.device != predictions.restricted_prediction.device:
        raise ValueError("coarse_start must match the spatial predictions")
    if energy.shape != start.shape[:1] or energy.device != start.device:
        raise ValueError("reference_energy must be [B] on the predictions' device")
    epsilon = spatial_invariant_epsilon(energy)
    d64 = predictions.difference.to(dtype=torch.float64)
    start64 = start.to(dtype=torch.float64)
    fine_change = predictions.restricted_prediction.to(dtype=torch.float64)-start64
    coarse_change = predictions.coarse_prediction.to(dtype=torch.float64)-start64
    numerator = d64.square().mean(dim=(1, 2))
    denominator = fine_change.square().mean(dim=(1, 2))+coarse_change.square().mean(dim=(1, 2))+epsilon
    if not torch.isfinite(numerator).all() or not torch.isfinite(denominator).all():   # ACTS1-fix3
        raise ValueError("scale-invariant spatial numerator or denominator is nonfinite in float64")
    if torch.any(denominator <= 0):
        raise ValueError("scale-invariant spatial denominator must remain strictly positive in float64")
    per_sample = numerator/denominator
    mean = per_sample.mean()
    if not torch.isfinite(per_sample).all() or not torch.isfinite(mean):
        raise ValueError("spatial reduction must remain finite float64")
    return ReducedLoss(per_sample, mean)


def multires_prediction(model, raw_z: Tensor, controls: ActionSegments, duration: Tensor, transfer: SpatialTransfer) -> Tensor:
    """MRES：粗网格上的直接预测 Φ(RZ)：起点先用训练批的 R（transfer，16→8 平均池化）粗化，再在 transfer.target 网格上做一次完整
    前向。和 spatial_predictions 的 coarse_prediction 同一个调用（同一组参数、同一份动作和时长，不切动作），逐位相同；
    model 可以是主结构（POJEPA）或同规模 TF（TokenTransformer），两者的 forward 签名相同。R 不带参数，起点冻结，梯度只经模型参数。
    SSTR2：起点经 coarse_input（dg 打开时两边都带块内一阶矩）。"""
    if not isinstance(transfer, SpatialTransfer):
        raise TypeError("transfer must be a SpatialTransfer")
    transfer.__post_init__()
    _temporal_raw_contract(raw_z, "raw_z")
    if raw_z.shape[1] != transfer.source.height*transfer.source.width:
        raise ValueError("raw_z N must match transfer.source")
    _temporal_time_contract(duration, "duration", raw_z.shape[0])
    coarse_z, coarse_kwargs = coarse_input(model, raw_z, transfer)
    _temporal_raw_contract(coarse_z, "coarse_z")
    return model(coarse_z, controls, duration, transfer.target, **coarse_kwargs)


def multires_jepa_loss(model, raw_z: Tensor, raw_target: Tensor, controls: ActionSegments, duration: Tensor,
                       transfer: SpatialTransfer, *, config: LossConfig) -> ReducedLoss:
    """MRES：L_JEPA^{8×8} = jepa_distance(Φ(RZ), RZ*)：粗网格预测对“池化后的真值”（同一个 R 作用在真实未来上，停梯度）的 JEPA 距离，
    和 16×16 的 JEPA 项同一个式14（双侧逐 token LN 后的 MAE，按 N_target·E 取均值、再按批平均）。
    池化真值监督（Jerry 2026-12-13 卡上定）：监督信号来自真值，不来自自身细网格预测的池化（那是 po_jepa_full 的空间一致性）。
    评测和验证里 8×8 格子的误差（evaluation.spatial_view、comparison.coarse_future）是同一个量。"""
    if raw_target.shape != raw_z.shape:
        raise ValueError("raw target must match the input shape")
    prediction = multires_prediction(model, raw_z, controls, duration, transfer)
    target = apply_spatial_transfer(raw_target.detach(), transfer)
    return jepa_distance(prediction, target, config=config)

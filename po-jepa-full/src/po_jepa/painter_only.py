"""AUDIT1 #7（2026-12-05，Jerry 卡上定加“只有画图部分”的训练臂）：画图部分单独当预测器。

    Ẑ = Z + ρ_p(τ)·D(Z, 坐标, τ) − ρ_e(τ)·Z，ρ(τ) = 1 − exp(−softplus(a)·τ)，画图、擦除各一个门。

D 和主结构的画图部分（model.Painter）是同一个网络，只去掉潜在输入 Linear([Y_τ, Y_τ − Y_0])：
token 输入 = Z R + Linear(坐标傅里叶特征) + Linear(τ)，w 宽、L 层的标准 Transformer 编码层（GELU、后归一化、无 dropout），
输出 R·head(h) + c（读写共用 R，head 和 c 零初始化，初始时 D = 0）。宽、层、头、前馈、频率、两个门的初值取同一档位的
画图部分规格（checks._painter_spec），所以参数数 = 同档画图部分 − (2·d + 1)·w（d 是潜在宽）。

和主结构的差别（这一臂要回答的就是这些东西加起来值多少）：没有读入读出、图谱、动力学，不看动作（动作只核合同、不进前向）；
也没有 Π = I − UUᵀ 投影：主结构里读入行空间的方向由动力学经 W_out 写，这里没有动力学，画图部分往所有方向都能写。
训练只用 JEPA 损失（Jerry 2026-12-05 13:56 UTC 卡上选“只用 JEPA，同档补无一致性”），和 matched_transformer 相同。

模块名沿用 TokenTransformer 的写法：p_in 是读矩阵 R（nn.Linear(E, w, bias=False)，weight = Rᵀ），p_out 是写出（head + c，
用 p_in.weight 当 Rᵀ），这样训练时按 p_out 计读出次数、按 p_in 取设备的共用代码不用改。
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional

from .actions import ActionSegments
from .baselines import validate_inputs
from .geometry import GridSpec
from .model import _softplus_inverse, _temporal_duration, position_features

CONDITION = "painter_only"


@dataclass(frozen=True)
class PainterOnlySpec:
    """完整构型；检查点 model_config 存它的快照。宽等取档位的画图部分规格（checks._painter_spec）。"""
    width: int
    layers: int
    heads: int
    feedforward: int
    frequencies: tuple
    paint_rate_init: float
    erase_rate_init: float
    encoder_dim: int = 1408
    action_dim: int = 2

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in
               (self.width, self.layers, self.heads, self.feedforward, self.encoder_dim, self.action_dim)):
            raise ValueError("positive integer dimensions required")
        if self.width % self.heads:
            raise ValueError("painter width must be divisible by heads")
        if self.action_dim not in (2, 7):
            raise ValueError("two (v7) or seven (DROID) control channels")
        if (type(self.frequencies) is not tuple or not self.frequencies
                or any(type(f) is not int or f <= 0 for f in self.frequencies)):
            raise ValueError("frequencies must be a nonempty tuple of positive ints")
        for name in ("paint_rate_init", "erase_rate_init"):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive float")


def spec_from_painter(painter: dict, *, encoder_dim: int, action_dim: int) -> PainterOnlySpec:
    """主结构的画图部分规格（model.PAINTER_SPEC 的键）→ PainterOnlySpec；频率转成 tuple。"""
    keys = {"width", "layers", "heads", "feedforward", "frequencies", "paint_rate_init", "erase_rate_init"}
    if type(painter) is not dict or set(painter) != keys:
        raise ValueError(f"painter spec needs exactly the keys {sorted(keys)}")
    return PainterOnlySpec(**{k: tuple(v) if k == "frequencies" else v for k, v in painter.items()},
                           encoder_dim=encoder_dim, action_dim=action_dim)


def parameter_count(spec: PainterOnlySpec) -> int:
    """R (E·w) + 两个门 (2) + 坐标 ((2 + 4F)·w) + 时长 (w) + L 层编码层 + head (w² + w) + c (E)。
    一层编码层：注意力 4w² + 4w，前馈 2·w·f + w + f，两个 LayerNorm 4w。"""
    if not isinstance(spec, PainterOnlySpec):
        raise TypeError("spec must be a PainterOnlySpec")
    e, w, f, n = spec.encoder_dim, spec.width, spec.feedforward, len(spec.frequencies)
    layer = 4*w*w+4*w+2*w*f+w+f+4*w
    return e*w+2+(2+4*n)*w+w+spec.layers*layer+w*w+w+e


class PainterWrite(nn.Module):
    """写出 D = head(h) Rᵀ + c（R 由调用者传入 p_in.weight，即 Rᵀ [w,E]）。head、c 零初始化。"""

    def __init__(self, width: int, encoder_dim: int) -> None:
        super().__init__()
        self.head = nn.Linear(width, width, device="cpu", dtype=torch.float32)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.offset = nn.Parameter(torch.zeros(encoder_dim, device="cpu", dtype=torch.float32))

    def forward(self, hidden: Tensor, read_transposed: Tensor) -> Tensor:
        return self.head(hidden)@read_transposed+self.offset


class PainterOnlyPredictor(nn.Module):
    """只有画图部分的预测器（模块说明）。forward 的输入输出合同和 TokenTransformer.forward 相同。"""

    def __init__(self, spec: PainterOnlySpec) -> None:
        """调用者控制初始化 RNG（build 在 fork_rng 里设种子）。R 用 Xavier（gain 1，和 model.Painter 的 read 同一分布）。"""
        super().__init__()
        spec.__post_init__()
        self.spec, self.encoder_dim = spec, spec.encoder_dim
        width = spec.width
        self.p_in = nn.Linear(spec.encoder_dim, width, bias=False, device="cpu", dtype=torch.float32)
        nn.init.xavier_uniform_(self.p_in.weight, gain=1.)
        self.paint_rate = nn.Parameter(torch.tensor(_softplus_inverse(spec.paint_rate_init), device="cpu", dtype=torch.float32))
        self.erase_rate = nn.Parameter(torch.tensor(_softplus_inverse(spec.erase_rate_init), device="cpu", dtype=torch.float32))
        self.position = nn.Linear(2+4*len(spec.frequencies), width, bias=False, device="cpu", dtype=torch.float32)
        self.duration = nn.Linear(1, width, bias=False, device="cpu", dtype=torch.float32)
        layer = nn.TransformerEncoderLayer(width, spec.heads, spec.feedforward, dropout=0., activation="gelu",
                                           batch_first=True, norm_first=False, device="cpu", dtype=torch.float32)
        self.body = nn.TransformerEncoder(layer, spec.layers, enable_nested_tensor=False)
        self.p_out = PainterWrite(width, spec.encoder_dim)

    def gates(self, duration: Tensor) -> tuple:
        """(ρ_p, ρ_e) [B]，ρ(τ) = 1 − exp(−softplus(a)·τ)；和 model.Painter.gates 同式。"""
        time = duration.to(device=self.p_in.weight.device, dtype=self.p_in.weight.dtype)
        return tuple(-torch.expm1(-functional.softplus(rate)*time) for rate in (self.paint_rate, self.erase_rate))

    def forward(self, raw: Tensor, controls: ActionSegments, duration: Tensor, grid: GridSpec) -> Tensor:
        """raw [B,N,E] 模型 float32 → 同形预测；duration 是无梯度 CPU float64 [B] 周期，grid 已知。
        动作照常核合同（和其他预测器同一入口），但不进前向。"""
        validate_inputs(raw, controls, duration, grid, self.encoder_dim, self.p_in.weight.device,
                        action_dim=self.spec.action_dim)
        _temporal_duration(duration, raw.shape[0])
        time = duration.to(raw)
        if not torch.isfinite(time).all() or torch.any((duration > 0) & (time.detach().cpu().double() == 0)):
            raise ValueError("query time not representable at model precision")
        coords = position_features(grid.coords, self.spec.frequencies).to(raw)
        tokens = self.p_in(raw)+self.position(coords)[None]+self.duration(time[:, None])[:, None]
        stroke = self.p_out(self.body(tokens), self.p_in.weight)
        paint, erase = self.gates(duration)
        output = raw+paint[:, None, None]*stroke-erase[:, None, None]*raw
        if not torch.isfinite(output).all():
            raise ValueError("nonfinite painter-only raw prediction")
        return output


def build_painter_only(spec: PainterOnlySpec, seed: int, device: torch.device) -> PainterOnlyPredictor:
    """fork_rng 里用 seed 设种子后构造（和 comparison._make_transformer、koopman.build_koopman 相同），再转到 device。"""
    if type(seed) is not int:
        raise TypeError("seed must be an int")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = PainterOnlyPredictor(spec)
    return model.to(device)

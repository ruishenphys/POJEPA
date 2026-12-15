"""附录普通 Transformer 与未训练 identity 参照。

Transformer 结构为固定 baseline 实现选择；只用当前 raw Z、已知控制、
查询时长和坐标。raw 输出不额外归一化，JEPA 距离由共同损失定义。
S08b（09 §6.1）：动作维 m 允许 2（v7）或 7（DROID），动作 token = Linear(m+2, 宽)；m = 2 时构造和随机数消耗不变。
"""
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .actions import ActionSegments, clip_action_segments, validate_action_segments
from .geometry import GridSpec
from .model import MomentReadIn


@dataclass(frozen=True)
class TransformerSpec:
    """完整构型；生产E=1408，小E只用于明确虚构的CPU测试。"""
    encoder_dim: int = 1408
    action_dim: int = 2
    width: int = 64
    heads: int = 4
    layers: int = 1
    feedforward: int = 128
    dropout: float = 0.
    layer_norm_epsilon: float = 1e-5
    # v7：残差读出 output = Z + P_out(·)，P_out 零初始化（起点恰为 identity）。与 PO-JEPA 的残差读出对等；
    # v6 的非残差版本要从 64 维瓶颈重建全部 1408 维特征，连 identity 都追不上（v6 测试 0.249 vs identity 0.213）。
    residual: bool = False

    def __post_init__(self):
        """分配前拒绝非法整数/精度设置；不提供AMP或隐式结构降配。"""
        if any(type(v) is not int or v <= 0 for v in
               (self.encoder_dim, self.action_dim, self.width, self.heads, self.layers, self.feedforward)):
            raise ValueError("positive integer dimensions required")
        if type(self.residual) is not bool:
            raise ValueError("residual must be bool")
        if self.action_dim not in (2, 7) or self.width % self.heads or self.dropout != 0. or self.layer_norm_epsilon != 1e-5:
            raise ValueError("F05 requires two (v7) or seven (DROID) actions, divisible heads, zero dropout and fixed LayerNorm epsilon")


def validate_inputs(raw: Tensor, controls: ActionSegments, duration: Tensor,
                    grid: GridSpec, encoder_dim: int, device, *, action_dim: int = 2) -> None:
    """核有限 FP32 [B,N,E]、实际网格与时间/控制，padding 不作有效命令；控制通道数必须等于 action_dim（默认 2，v7）。"""
    if (not isinstance(raw, Tensor) or raw.layout != torch.strided or raw.is_nested or raw.is_meta
        or raw.dtype != torch.float32 or raw.ndim != 3 or min(raw.shape) <= 0
        or raw.shape[-1] != encoder_dim or raw.device != device or not torch.isfinite(raw).all()):
        raise ValueError("raw must be finite model-device float32 [B,N,encoder_dim]")
    if not isinstance(grid, GridSpec):
        raise TypeError("grid must be GridSpec")
    grid.__post_init__()
    if raw.shape[1] != grid.height*grid.width:
        raise ValueError("raw N must match actual grid")
    validate_action_segments(controls, query_duration=duration)
    if controls.u_values.shape[0] != raw.shape[0] or controls.u_values.device != device:
        raise ValueError("control B/device must match raw")
    if controls.control_spec.action_dim != action_dim:
        raise ValueError("F05 requires two control channels" if action_dim == 2
                         else f"control channels must equal action_dim = {action_dim}")


class TokenTransformer(nn.Module):
    """普通单图token Transformer：空间token和逐段动作token共同做标准自注意力。

    空间token=P_in(Z)+Linear(x,y)+Linear(T)，动作token=Linear(u_x,u_y,start,end)。
    这些是已登记的baseline编码选择；不是原稿动力学公式。无dropout、额外历史、
    hidden q或时间压缩。仅空间token经P_out读出raw Z；所有参数真正参与前向。
    """
    def __init__(self, spec: TransformerSpec, *, coarse_moments: str = "off", scene: dict | None = None):
        """调用者控制初始化RNG；生产工厂另以固定1703局部隔离构造。

        SSTR2：coarse_moments="dipole" 时另建块内一阶矩的读入矩阵 moment_reader.gain [2, 宽, 宽]（model.MomentReadIn，零初始化、建在最后，
        前面各参数初值不变；
        和 PO-JEPA 的 model.COARSE_MOMENTS 同一种接法：spatial += Σ_k (M_k P_inᵀ) Λ_k，同一个 P_in 不带偏置）。只给多分辨率对照臂用
        （dg 打开时 8×8 上和 PO-JEPA 拿同样的信息）。不进 TransformerSpec：规格快照和以前逐字节相同，开关的身份靠 state_dict 里有没有这个参数。

        CTX（po_jepa.scene_context）：scene 是协议的 model.scene（帧数 K、时间开关、ξ 和编码器宽度），给了就在所有原有模块（含 SSTR2 的
        矩读入）之后建同规格的上下文编码器和两个无偏置的线性层：空间 token 再加 Linear_ξ(ξ) + Linear_t(φ(t0))（原有参数的初值和关时逐位相同）。
        TF 拿到的上下文和 PO-JEPA 完全相同（同样的帧、动作、时间）。不给时（默认）不建任何新模块，参数、前向和以前相同。
        """
        super().__init__()
        spec.__post_init__()
        self.spec, self.encoder_dim = spec, spec.encoder_dim
        self.p_in = nn.Linear(spec.encoder_dim, spec.width)
        self.grid_embed = nn.Linear(2, spec.width, bias=False)
        self.duration_embed = nn.Linear(1, spec.width, bias=False)
        self.action_embed = nn.Linear(spec.action_dim+2, spec.width)   # m = 2 时就是 v7 的 Linear(4, 宽)
        layer = nn.TransformerEncoderLayer(spec.width, spec.heads, spec.feedforward,
            dropout=spec.dropout, activation="gelu", layer_norm_eps=spec.layer_norm_epsilon,
            batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, spec.layers, enable_nested_tensor=False)
        self.p_out = nn.Linear(spec.width, spec.encoder_dim)
        if spec.residual:   # 先按原样构造（随机数消耗不变）再置零
            nn.init.zeros_(self.p_out.weight); nn.init.zeros_(self.p_out.bias)
        if coarse_moments not in ("off", "dipole"):
            raise ValueError("coarse_moments must be 'off' or 'dipole'")
        self.coarse_moments = coarse_moments
        self.moment_reader = None if coarse_moments == "off" else MomentReadIn(spec.width)
        self.scene_spec = self.scene_encoder = self.scene_embed = self.time_embed = None
        if scene is not None:
            from .scene_context import SCENE_DEFAULTS, SCENE_FRAMES, TIME_FEATURES, TIME_INPUTS, SceneEncoder
            self.scene_spec = dict(scene)
            if (set(self.scene_spec) != {"frames", "time", *SCENE_DEFAULTS} or self.scene_spec["frames"] not in (0, *SCENE_FRAMES)
                    or self.scene_spec["time"] not in TIME_INPUTS or (self.scene_spec["frames"] == 0 and self.scene_spec["time"] == "off")):
                raise ValueError("invalid scene spec for the Transformer")
            if self.scene_spec["frames"]:
                self.scene_encoder = SceneEncoder(spec.encoder_dim, spec.action_dim, dim=self.scene_spec["dim"],
                                                  width=self.scene_spec["width"], hidden=self.scene_spec["hidden"])
                self.scene_embed = nn.Linear(self.scene_spec["dim"], spec.width, bias=False)
            if self.scene_spec["time"] == "on":
                self.time_embed = nn.Linear(TIME_FEATURES, spec.width, bias=False)

    @property
    def moment_gain(self) -> Tensor | None:
        """SSTR2：Λ [2, 宽, 宽]（不带矩时 None）。"""
        return None if self.moment_reader is None else self.moment_reader.gain

    def action_tokens(self, controls: ActionSegments, duration: Tensor) -> tuple[Tensor, Tensor]:
        """只取查询前缀，保留逐段值/起止周期；先where清padding，再投影，绝不NaN乘零。"""
        validate_action_segments(controls, query_duration=duration)
        clipped = clip_action_segments(controls, start=torch.zeros_like(duration), end=duration)
        mask = clipped.segment_valid.to(clipped.u_values.device)
        values = torch.where(mask[..., None], clipped.u_values, torch.zeros_like(clipped.u_values))
        times = torch.stack([torch.where(clipped.segment_valid, t, torch.zeros_like(t))
                             for t in (clipped.starts, clipped.ends)], -1).to(values)
        if not torch.isfinite(times).all() or torch.any(times[mask][:,1] <= times[mask][:,0]):
            raise ValueError("positive control interval not representable as model float32")
        return torch.cat((values, times), -1), mask

    def forward(self, raw: Tensor, controls: ActionSegments, duration: Tensor, grid: GridSpec, *,
                moments: Tensor | None = None) -> Tensor:
        """输入[B,N,E]→同形raw；CPU64时长为控制周期，坐标为已知CPU64[N,2]。SSTR2：moments 同 POJEPA.forward（只有 dg 臂收）。"""
        validate_inputs(raw, controls, duration, grid, self.encoder_dim, self.p_in.weight.device,
                        action_dim=self.spec.action_dim)
        actions, valid = self.action_tokens(controls, duration)
        time = duration.to(raw)
        if not torch.isfinite(time).all() or torch.any((duration > 0) & (time.detach().cpu().double() == 0)):
            raise ValueError("query time not representable at model precision")
        spatial = self.p_in(raw)+self.grid_embed(grid.coords.to(raw))[None]+self.duration_embed(time[:, None])[:, None]
        if moments is not None:
            if self.moment_reader is None:
                raise ValueError("block moments are read only by a Transformer built with coarse_moments 'dipole'")
            spatial = spatial+self.moment_reader(moments, raw, self.p_in.weight)
        carried = None
        if self.scene_spec is not None:
            spatial, carried = self._scene_tokens(raw, spatial, duration)
        tokens = torch.cat((spatial, self.action_embed(actions)), 1)
        padding = torch.cat((torch.zeros(raw.shape[:2], dtype=torch.bool, device=raw.device), ~valid), 1)
        output = self.p_out(self.encoder(tokens, src_key_padding_mask=padding)[:, :raw.shape[1]])
        if self.spec.residual:
            output = raw+output
        if not torch.isfinite(output).all():
            raise ValueError("nonfinite Transformer raw prediction")
        if carried is not None:
            setattr(output, TF_SCENE_ATTRIBUTE, carried)
        return output

    def _scene_tokens(self, raw: Tensor, spatial: Tensor, duration: Tensor) -> tuple:
        """CTX：raw 是观测（挂着 SceneObservation）时推断 ξ、取 t0；是本模型的预测时沿用挂在它上面的 (ξ, 终点时刻)（和 PO-JEPA 的携带
        同一口径，接着预测不重推 ξ）。返回加了 ξ、时间嵌入的空间 token 和要挂到输出上的 (ξ, t0 + τ)。"""
        from .scene_context import observation, time_features
        carried = getattr(raw, TF_SCENE_ATTRIBUTE, None)
        if carried is not None and carried[2] is self:
            xi, origin = carried[0], carried[1]
        else:
            value = observation(raw)
            if value is None:
                raise ValueError("the scene context is on but this observation carries no context (scene_context.SceneObservation)")
            if value.batch != raw.shape[0] or value.context_frames != self.scene_spec["frames"]:
                raise ValueError("the scene observation must match the batch and the context frames of this Transformer")
            xi = None if self.scene_encoder is None else self.scene_encoder(raw, value)
            origin = value.time_origin
        if xi is not None:
            spatial = spatial+self.scene_embed(xi)[:, None]
        if self.time_embed is not None:
            spatial = spatial+self.time_embed(time_features(origin).to(spatial))[:, None]
        return spatial, (xi, origin+duration.to(torch.float64), self)


# CTX：TF 挂在自己预测上的 (ξ, 终点绝对时刻, 模型本身)；只在场景上下文打开时挂
TF_SCENE_ATTRIBUTE = "_po_jepa_tf_scene"


class IdentityPredictor(nn.Module):
    """不训练的当前特征参照；忽略合法控制不代表对未来预测正确。"""
    def __init__(self, encoder_dim: int = 1408, action_dim: int = 2):
        """不创建任何参数或优化器；E 和动作维只用于核验输入（DROID 传 action_dim=7，09 §6.1）。"""
        super().__init__()
        if action_dim not in (2, 7):
            raise ValueError("identity takes two (v7) or seven (DROID) control channels")
        self.encoder_dim, self.action_dim = encoder_dim, action_dim

    def forward(self, raw, controls, duration, grid):
        """返回同一个当前raw对象；仍核可见输入合同，不读取任何目标。"""
        if not isinstance(raw, Tensor):
            raise TypeError("raw must be a Tensor")
        validate_inputs(raw, controls, duration, grid, self.encoder_dim, raw.device, action_dim=self.action_dim)
        return raw

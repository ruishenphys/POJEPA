"""CTX：从上下文推断场景参数 ξ、显式时间输入（统一方案 §4.4、§4.6；docs/segments/CTX.md）。

默认全关：模型不建这里的任何模块，观测上不挂任何东西，前向、参数、随机数和以前逐位相同。只接 LF 整体流结构（lifted_flow 打开）。

一 场景上下文 ξ（scene_context，frames = K > 0）
  观测除了起点帧 Z_{t0}，另带起点前 K 帧 Z_{t0−K}…Z_{t0−1} 和这 K 个 tick 的下达动作 a_{t0−K}…a_{t0−1}（SceneObservation）。
  起点前不够 K 帧（t0 < K）时缺的帧补零、valid 记 False，不进编码器的平均。编码器（SceneEncoder）：
    h_j = W_p Z_j（逐 token，E → w）；第 j 个转移（j = 0…K−1，帧 j → 帧 j+1，帧 K 就是起点帧）的逐 token 特征
    e_j = SiLU(W_e [h_{j+1}, h_{j+1} − h_j, a_j] + b_e)，在 token 上取均值；再加一个恒有效的“静态”槽 e_s = SiLU(W_e [h_K, 0, 0] + b_e)
    （只看起点帧；t0 = 0 时 ξ 只由它定）；在有效槽上取均值 ē，ξ = W_ξ ē + b_ξ（scene_dim 维，默认 8）。
  只读观测到的帧和下达的动作，不读任何仿真真值（参数真值只用来事后核对 ξ，统一方案 §5.3 L6）。
二 显式时间输入（time_input = "on"）
  观测带绝对时间 t0（从轨迹起点算的控制周期数，= 起点 tick）。时间特征 φ(t) = [t/32, sin(2πt/P), cos(2πt/P)，P ∈ (8,16,32,64)]
  （9 维，按倍频程取，不专门对准阳性对照的周期）。
三 ξ 和时间怎样进动力学（只调物理上有含义的量，不调整个网络；SceneModulation）
  c(t) = [ξ, φ(t)]（只开一个时就只有那一段），
  - 𝒜 的 ω、γ：g(t) = W_g c(t) 接进条件网络原来恒为 0 的 g 入口（BE 下 A 本来只读 λ），γ = γ₀ + softplus(·) 照旧 ≥ γ₀，
    ω 照旧有符号。W_g 的 ξ 列零初始化（初始时 ξ 不起作用）；时间列按 Xavier 初始化，不置零（方案 §4.6：可学开关初值中性，
    不偏向“规律不随时间变”）。
  - 动作增益 s_G = exp(u_G)：乘在 lf-drive 的模态驱动 β(λ)a 上；动作搬运（TRN）开着时也乘在搬运速度 v = G a 上（只读本征值、
    搬运范数 ≤ 1，都不占 BE 预算，所以不设上限）。
  - B 的尺度 s_B = 2·sigmoid(u_B) ∈ (0, 2)：乘在 B(Y_t)a 上；同时 B 网络两层的上限各除以 √2
    （dynamics.SCENE_B_CAP_FACTOR），所以 s_B·B 对状态的 Lipschitz 常数 ≤ 2·1.1·(c/√2)² = 1.1·c²，BE 预算 action_path_budget 不变。
  (u_G, u_B) = W_2 SiLU(W_1 c + b_1) + b_2，输出层零初始化：初始时 s_G = s_B = 1。
  时间开着时 c(t) 在每个积分子步的起点取值（t = t0 + 子步起点），𝒜、s_G、s_B 按子步分段常值，和 B(Y_t) 每步重算同一阶。
四 携带（LF-1 的延伸）
  ξ 从观测推断一次，和图谱一起挂在携带算子上沿预测往下传；预测上挂的算子的时间原点是这一段的终点时刻 t0 + τ。所以接着预测时
  用的是同一个 ξ、正确的绝对时间，积分子步落在同一网格上时“分段 = 直接”照旧按构造成立（非自治流照样满足演化族的组合）。
五 观测怎样带上下文
  数据读入时把 SceneObservation 挂在起点帧张量上（属性 SCENE_OBSERVATION_ATTRIBUTE），和 LF 的携带算子同一种接法。
  cat_observations 沿 batch 拼接时一并拼；geometry.apply_spatial_transfer 池化起点帧时一并池化上下文帧（同一个 R），
  所以空间支路的粗网格观测带着池化后的上下文。别的新张量都不带这个属性：开关打开时模型收到不带上下文的观测直接报错，
  不静默当成“没有历史”。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import torch
from torch import Tensor, nn

SCENE_OBSERVATION_ATTRIBUTE = "_po_jepa_scene_observation"
# 时间特征：t/TIME_REFERENCE 加四个倍频程周期的正余弦（单位：控制周期）
TIME_REFERENCE = 32.
TIME_PERIODS = (8., 16., 32., 64.)
TIME_FEATURES = 1+2*len(TIME_PERIODS)
# 场景上下文的固定规格（configs/train/default.yaml 不改；打开时由 checks 写进协议的 model.scene）
# CTX32：32 = 登记上下文（datasets.REGISTERED_CONTEXT_TICKS：起点前 32 个转移，连起点共 33 个特征步），只用于登记上下文数据集
# （每个窗口的上下文都完整，valid 全真）；编码器、调制和 4 / 8 帧时是同一套模块，参数形状不随 K 变
SCENE_FRAMES = (4, 8, 32)
SCENE_DEFAULTS = dict(dim=8, width=16, hidden=32)
TIME_INPUTS = ("off", "on")


@dataclass(frozen=True)
class SceneObservation:
    """一次观测带的上下文（只在 CTX 打开时有）。

    frames [B,K,N,E] 模型 float32：起点前 K 帧（帧 j 是 tick t0−K+j），缺的帧为 0；actions [B,K,m] 模型 float32：tick t0−K+j 的下达动作；
    valid [B,K] bool（模型设备）：第 j 个转移（帧 j → 帧 j+1）两端都是真实帧；time_origin [B] CPU float64：起点的绝对时间（控制周期）。
    只开时间时 frames、actions、valid 为 None；只开上下文时 time_origin 仍给（不用）。全部冻结、不带梯度。"""

    frames: Tensor | None
    actions: Tensor | None
    valid: Tensor | None
    time_origin: Tensor

    def __post_init__(self) -> None:
        t = self.time_origin
        # structural, non-finite and out-of-range values are separate errors: only a non-finite value says "finite"
        # (test_no_finite_worded_error_for_a_degenerate_finite_value, action_check.failure_status)
        if (not isinstance(t, Tensor) or t.dtype != torch.float64 or t.device.type != "cpu" or t.ndim != 1 or t.numel() < 1
                or t.requires_grad):
            raise ValueError("time_origin must be a CPU float64 [B] tensor without gradients")
        if not torch.isfinite(t).all():
            raise ValueError("time_origin must be finite")
        if (t < 0).any():
            raise ValueError("time_origin must be nonnegative")
        parts = (self.frames, self.actions, self.valid)
        if any(p is None for p in parts) != all(p is None for p in parts):
            raise ValueError("frames, actions and valid are given together or not at all")
        if self.frames is None:
            return
        f, a, v = parts
        if (not isinstance(f, Tensor) or f.ndim != 4 or f.dtype != torch.float32 or f.shape[0] != t.shape[0]
                or f.requires_grad or not torch.isfinite(f).all()):
            raise ValueError("context frames must be finite float32 [B,K,N,E] without gradients")
        if (not isinstance(a, Tensor) or a.ndim != 3 or a.dtype != torch.float32 or a.shape[:2] != f.shape[:2]
                or a.device != f.device or a.requires_grad or not torch.isfinite(a).all()):
            raise ValueError("context actions must be finite float32 [B,K,m] on the frames' device")
        if not isinstance(v, Tensor) or v.dtype != torch.bool or v.shape != f.shape[:2] or v.device != f.device:
            raise ValueError("context validity must be bool [B,K] on the frames' device")

    @property
    def batch(self) -> int:
        return self.time_origin.shape[0]

    @property
    def context_frames(self) -> int:
        return 0 if self.frames is None else self.frames.shape[1]


def observation(raw: Tensor) -> SceneObservation | None:
    """挂在观测张量上的上下文；没有时 None。"""
    value = getattr(raw, SCENE_OBSERVATION_ATTRIBUTE, None) if isinstance(raw, Tensor) else None
    return value if isinstance(value, SceneObservation) else None


def attach(raw: Tensor, value: SceneObservation) -> Tensor:
    """把上下文挂在观测张量上（原地设属性，返回同一个对象）。核 batch 和设备。"""
    if not isinstance(value, SceneObservation):
        raise TypeError("value must be a SceneObservation")
    if not isinstance(raw, Tensor) or raw.ndim != 3 or raw.shape[0] != value.batch:
        raise ValueError("the scene observation must match the batch of the observed frame")
    if value.frames is not None and (value.frames.shape[2:] != raw.shape[1:] or value.frames.device != raw.device):
        raise ValueError("context frames must match the tokens, width and device of the observed frame")
    setattr(raw, SCENE_OBSERVATION_ATTRIBUTE, value)
    return raw


def cat_observations(rows: list) -> Tensor:
    """沿 batch 拼接观测；每行都挂着上下文时一并拼接并挂到结果上，都没挂时就是 torch.cat（逐位相同），混着时报错。"""
    result = torch.cat(rows)
    values = [observation(r) for r in rows]
    if all(v is None for v in values):
        return result
    if any(v is None for v in values):
        raise ValueError("some rows carry a scene observation and some do not")
    first = values[0]
    if any((v.frames is None) != (first.frames is None) or v.context_frames != first.context_frames for v in values):
        raise ValueError("rows carry scene observations of different shapes")
    time = torch.cat([v.time_origin for v in values])
    if first.frames is None:
        return attach(result, SceneObservation(None, None, None, time))
    return attach(result, SceneObservation(torch.cat([v.frames for v in values]), torch.cat([v.actions for v in values]),
                                           torch.cat([v.valid for v in values]), time))


def transfer_observation(source: Tensor, result: Tensor, transfer) -> Tensor:
    """geometry.apply_spatial_transfer 用：source 挂着上下文时，用同一个 R 池化上下文帧，挂到池化结果上；没挂时原样返回。"""
    value = observation(source)
    if value is None:
        return result
    if value.frames is None:
        return attach(result, value)
    from .geometry import apply_spatial_transfer
    return attach(result, replace(value, frames=apply_spatial_transfer(value.frames, transfer).detach()))


def time_features(time: Tensor) -> Tensor:
    """φ(t)：t [B]（控制周期，任意浮点）→ [B, TIME_FEATURES] float64（模块说明）。"""
    t = time.to(torch.float64)
    columns = [t/TIME_REFERENCE]
    for period in TIME_PERIODS:
        angle = (2*math.pi/period)*t
        columns += [torch.sin(angle), torch.cos(angle)]
    return torch.stack(columns, dim=-1)


class SceneEncoder(nn.Module):
    """上下文帧 + 下达动作 → ξ（模块说明一）。隐藏层、输出层 Xavier uniform，偏置 0。"""

    def __init__(self, encoder_dim: int, action_dim: int, *, dim: int, width: int, hidden: int) -> None:
        super().__init__()
        for name, value in (("encoder_dim", encoder_dim), ("action_dim", action_dim), ("dim", dim), ("width", width),
                            ("hidden", hidden)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.action_dim = action_dim
        self.project = nn.Linear(encoder_dim, width, device="cpu", dtype=torch.float32)
        self.transition = nn.Linear(2*width+action_dim, hidden, device="cpu", dtype=torch.float32)
        self.head = nn.Linear(hidden, dim, device="cpu", dtype=torch.float32)
        for layer in (self.project, self.transition, self.head):
            nn.init.xavier_uniform_(layer.weight, gain=1.)
            nn.init.zeros_(layer.bias)

    def forward(self, start: Tensor, value: SceneObservation) -> Tensor:
        """start [B,N,E]（起点帧，可带梯度）、value 的 frames [B,K,N,E] → ξ [B,dim]。"""
        if value.frames is None:
            raise ValueError("the scene encoder needs the context frames")
        frames, actions, valid = value.frames, value.actions, value.valid
        if frames.shape[0] != start.shape[0] or frames.shape[2:] != start.shape[1:] or actions.shape[2] != self.action_dim:
            raise ValueError("context frames/actions do not match the observed frame or the action dimension")
        h = self.project(torch.cat((frames, start.unsqueeze(1)), dim=1))          # [B,K+1,N,w]
        later, earlier = h[:, 1:], h[:, :-1]
        tokens = h.shape[2]
        moving = torch.cat((later, later-earlier, actions.unsqueeze(2).expand(-1, -1, tokens, -1)), dim=-1)
        static = torch.cat((h[:, -1:], torch.zeros_like(h[:, -1:]),
                            h.new_zeros((h.shape[0], 1, tokens, self.action_dim))), dim=-1)
        slots = torch.nn.functional.silu(self.transition(torch.cat((moving, static), dim=1))).mean(dim=2)   # [B,K+1,hidden]
        weight = torch.cat((valid, torch.ones_like(valid[:, :1])), dim=1).to(slots.dtype)                 # 静态槽恒有效
        pooled = (slots*weight.unsqueeze(-1)).sum(dim=1)/weight.sum(dim=1, keepdim=True)
        xi = self.head(pooled)
        if not torch.isfinite(xi).all():
            raise ValueError("the scene vector must be finite")
        return xi


@dataclass(frozen=True)
class SceneTerms:
    """一个时刻的调制量：g [B,d]（条件网络的 g 入口）、action_gain s_G [B]、b_scale s_B [B]，模型 float32，带梯度。"""

    g: Tensor
    action_gain: Tensor
    b_scale: Tensor


class SceneModulation(nn.Module):
    """c(t) = [ξ, φ(t)] → (g, s_G, s_B)（模块说明三）。scene_dim = 0 时不读 ξ，time = False 时不读 φ(t)。"""

    def __init__(self, *, scene_dim: int, time: bool, dynamic_dim: int, hidden: int) -> None:
        super().__init__()
        if type(scene_dim) is not int or scene_dim < 0 or type(time) is not bool or (scene_dim == 0 and not time):
            raise ValueError("the scene modulation needs scene_dim > 0 or the time input")
        self.scene_dim, self.time = scene_dim, time
        width = scene_dim+(TIME_FEATURES if time else 0)
        self.condition = nn.Linear(width, dynamic_dim, bias=False, device="cpu", dtype=torch.float32)
        nn.init.xavier_uniform_(self.condition.weight, gain=1.)
        with torch.no_grad():
            self.condition.weight[:, :scene_dim].zero_()          # ξ 列零初始化；时间列保留 Xavier（初值中性）
        self.gain = nn.Sequential(nn.Linear(width, hidden, device="cpu", dtype=torch.float32), nn.SiLU(),
                                  nn.Linear(hidden, 2, device="cpu", dtype=torch.float32))
        nn.init.xavier_uniform_(self.gain[0].weight, gain=1.)
        nn.init.zeros_(self.gain[0].bias)
        nn.init.zeros_(self.gain[2].weight)
        nn.init.zeros_(self.gain[2].bias)

    def inputs(self, scene: Tensor | None, time: Tensor | None, batch: int, device) -> Tensor:
        parts = []
        if self.scene_dim:
            if scene is None or scene.shape != (batch, self.scene_dim):
                raise ValueError("the scene modulation needs xi [B, scene_dim]")
            parts.append(scene)
        elif scene is not None:
            raise ValueError("this scene modulation takes no xi")
        if self.time:
            if time is None or time.shape != (batch,) or time.dtype != torch.float64 or time.device.type != "cpu":
                raise ValueError("the time input needs the absolute time as CPU float64 [B]")
            parts.append(time_features(time).to(device=device, dtype=torch.float32))
        elif time is not None:
            raise ValueError("this scene modulation takes no time")
        return torch.cat(parts, dim=-1)

    def forward(self, scene: Tensor | None, time: Tensor | None, batch: int, device) -> SceneTerms:
        c = self.inputs(scene, time, batch, device)
        raw = self.gain(c)
        terms = SceneTerms(self.condition(c), torch.exp(raw[:, 0]), 2*torch.sigmoid(raw[:, 1]))
        if any(not torch.isfinite(t).all() for t in (terms.g, terms.action_gain, terms.b_scale)):
            raise ValueError("scene modulation terms must be finite")
        return terms


@dataclass(frozen=True)
class SceneSchedule:
    """动力学上下文里的调制日程：ξ [B,scene_dim]（或 None）、起点绝对时间 time_origin [B] CPU float64、算调制量的模块。
    time 关时 terms 在建上下文时算一次（integrate 不再重算）；开时每个积分子步按 t0 + 子步起点重算。"""

    scene: Tensor | None
    time_origin: Tensor
    module: SceneModulation

    def __post_init__(self):
        """CTX1-fix1（Codex P3-6）：构造时就核——模块是 SceneModulation；起点时间是有限、无梯度的 CPU float64 [B]；ξ 恰在
        模块读 ξ（scene_dim > 0）时给出，是模块设备上的有限 float32 [B,scene_dim]（可带梯度）。"""
        if not isinstance(self.module, SceneModulation):
            raise TypeError("the scene schedule needs this model's SceneModulation")
        origin = self.time_origin
        if (not isinstance(origin, Tensor) or origin.ndim != 1 or origin.shape[0] < 1 or origin.dtype != torch.float64
                or origin.device.type != "cpu" or origin.requires_grad or not bool(torch.isfinite(origin).all())):
            raise ValueError("the scene time origin must be a finite CPU float64 [B] without gradients")
        if (self.scene is None) != (self.module.scene_dim == 0):
            raise ValueError("xi is given exactly when the scene modulation reads it (scene_dim > 0)")
        if self.scene is not None:
            xi = self.scene
            if (not isinstance(xi, Tensor) or xi.dtype != torch.float32 or xi.shape != (origin.shape[0], self.module.scene_dim)
                    or xi.device != self.module.condition.weight.device or not bool(torch.isfinite(xi).all())):
                raise ValueError("xi must be a finite float32 [B, scene_dim] on the modulation's device")

    def terms(self, local_time: Tensor | None, index: Tensor | None = None) -> SceneTerms:
        """local_time：子步起点（从这一段起点算的周期，CPU float64 [B']），index：这些样本在上下文 batch 里的下标（CPU int64）；
        时间关时两者都不给。"""
        scene, origin = self.scene, self.time_origin
        if index is not None:
            origin = origin.index_select(0, index)
            scene = None if scene is None else scene.index_select(0, index.to(scene.device))
        if not self.module.time:
            if local_time is not None:
                raise ValueError("no time input: the scene terms do not depend on time")
            time = None
        else:
            time = origin if local_time is None else origin+local_time
        batch = origin.shape[0]
        device = self.module.condition.weight.device
        return self.module(scene, time, batch, device)

    def select(self, index: Tensor) -> "SceneSchedule":
        cpu = index.to("cpu")
        return SceneSchedule(None if self.scene is None else self.scene.index_select(0, index.to(self.scene.device)),
                             self.time_origin.index_select(0, cpu), self.module)

    def shifted(self, duration: Tensor) -> "SceneSchedule":
        """沿预测携带：时间原点挪到这一段的终点 t0 + τ（ξ 不变）。"""
        return SceneSchedule(self.scene, self.time_origin+duration.to(torch.float64), self.module)


def select_rows(raw: Tensor, index: Tensor) -> Tensor:
    """raw.index_select(0, index)，raw 挂着上下文时一并取出这些行挂到结果上；没挂时就是 index_select（逐位相同）。"""
    result = raw.index_select(0, index.to(raw.device))
    value = observation(raw)
    if value is None:
        return result
    cpu = index.to("cpu")
    if value.frames is None:
        return attach(result, SceneObservation(None, None, None, value.time_origin.index_select(0, cpu)))
    device = value.frames.device
    pick = lambda t: t.index_select(0, index.to(device))
    return attach(result, SceneObservation(pick(value.frames), pick(value.actions), pick(value.valid),
                                           value.time_origin.index_select(0, cpu)))

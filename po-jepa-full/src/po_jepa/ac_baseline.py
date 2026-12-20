"""v7 外部基线：V-JEPA 2-AC 动作条件预测器（facebookresearch/vjepa2，提交 204698b）。

两个版本，结构都来自官方 VisionTransformerPredictorAC（third_party/vjepa2_ac.py 原样拷贝）：
- vjepa2_ac：官方规模（24 层、宽 1024、16 头，约 3.05 亿参数），从官方权重 vjepa2-ac-vitg.pt 初始化后在本数据上微调。
- vjepa2_ac_small：同一结构缩到与 PO-JEPA 参数量相差 ≤1%（1 层、宽 64、4 头、MLP 224；token 写法 PO 为 227617 参数），从头训练。

与官方相比的适配（都写在这里，不改官方代码）：
- 动作维 7→2：action_encoder 换成新的 Linear(2, 宽)，随机初始化；
- 没有本体感受状态：官方的 state token 换成一个可学习常向量（官方规模用权重里 state_encoder 的偏置初始化）；
  extrinsics_encoder 本来就不用（use_extrinsics=False），删除；
- 每个控制 tick（0.25 s，正好是官方 4 fps 的帧间隔）一个动作 token，取该 tick 内分段常数控制的时间平均；
- 预测 Δt 个控制周期 = 逐帧自回归滚动 Δt 步（块因果注意力，上下文是起点帧 + 之前的预测帧）；
- 官方没有连续时间接口：半整数时长（只出现在时间一致性 TCD 的半程查询里）取相邻两步预测的平均，
  不进入未来误差（future 时长都是整数）；
- 8×8 / 12×12 网格：官方 RoPE 按 grid_size/H 把位置缩放到 16×16 网格上，直接用；和 Transformer 基线一样是 latent 插值。
- 输入输出与官方 normalize_reps 一致：上下文先做无仿射 LayerNorm，预测再做一次 LayerNorm。

训练（runtime/ac_training.py）照官方 app/vjepa_droid/train.py：9 帧片段（8 次转移）teacher forcing + 2 步自回归，L1。

DROID（S08b，docs/design/09-droid-training.md §6.2）另有 7 维动作和“官方输入”模式，v7 的 2 维替换模式逐位不变：
- action_dim = 7：保留官方的 action_encoder（Linear(7, 宽)，官方规模从权重载入），动作 token 吃官方物理单位
  （每个 tick 的时间平均 × control_spec.scale + offset，01 §5.4）；
- state_input = "true_state"（要求 7 维）：保留官方的 state_encoder，状态 token = state_encoder(真实本体状态)；
  前向时起点状态由调用者给（[B, 7] 物理单位），第 k+1 帧的状态 = compute_new_pose(第 k 帧, 第 k 个物理动作)，
  CPU float64 上算、转模型精度送入；"learned_constant" 是 v7 的可学习常向量；
- 7 维时时长放宽到任意正数：非整数 t 取相邻两步的线性插值 (1 − r)·ẑ_⌊t⌋ + r·ẑ_⌊t⌋+1（半整数就是 v7 的平均）。

DINO-WM、JEPA-WM 参数匹配版（Jerry 2026-11-25 定两个都加；报告 baseline-eval-jepa-wm/2026-11-25_jepa-wm-dino-wm-assessment.md）
是同一个包装的另外两种条件方式（ACSpec.conditioning），核心在 wm_baselines.py，上游代码 third_party/jepa_wms.py（CC BY-NC 4.0）：
- dino_wm_small：conditioning = "feature"（动作嵌入拼到每个 patch 通道 + sincos），jepa-wms pred_type=dino_wm；
- jepa_wm_small：conditioning = "adaln"（动作经 AdaLN 调制每层 + RoPE），jepa-wms pred_type=AdaLN，no-prop；
- 两者都没有状态 token；输入输出的 LayerNorm、动作 token（tick_actions）、半整数时长取平均、8×8/12×12 的位置缩放和 AC 相同；
- 上下文窗口 context_frames = 3（两者上游 num_hist = 3）：滚动时每一步只把最近 3 帧（和它们的动作）送进预测器，
  AC 的 context_frames = 0 表示看全部历史帧（原样不变）。
"""
from dataclasses import asdict, dataclass, replace as dataclass_replace
from functools import partial
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .actions import ActionSegments, validate_action_segments
from .geometry import GridSpec
from .third_party import vjepa2_ac

AC_CONDITIONS = ("vjepa2_ac", "vjepa2_ac_small", "dino_wm_small", "jepa_wm_small")
WM_CONDITIONS = ("dino_wm_small", "jepa_wm_small")   # 2026-11-25：DINO-WM、JEPA-WM 参数匹配版（只走仿真路径，DROID 另开一段）
STATE_INPUTS = ("learned_constant", "true_state")
CONDITIONINGS = ("token", "feature", "adaln")    # V-JEPA 2-AC / DINO-WM / JEPA-WM
SCALE_FIELDS = ("encoder_dim", "width", "depth", "heads", "mlp_ratio")
# ACSpec 后加的字段：取默认值时不进 spec_snapshot，AC 两个条件的规格快照与加字段之前逐字节相同
NEW_FIELD_DEFAULTS = dict(conditioning="token", action_embed_dim=0, head_dim=0, mlp_hidden=0, context_frames=0)
JEPA_WMS_SOURCE = "facebookresearch/jepa-wms@13cf1d9 (CC BY-NC 4.0)"
OFFICIAL_CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt"


@dataclass(frozen=True)
class ACSpec:
    encoder_dim: int = 1408
    width: int = 1024
    depth: int = 24
    heads: int = 16
    mlp_ratio: float = 4.0
    action_dim: int = 2
    state_input: str = "learned_constant"    # S08b：取默认值时不进 spec_snapshot，v7 快照逐字节不变
    conditioning: str = "token"              # 2026-11-25：token（AC）/ feature（DINO-WM）/ adaln（JEPA-WM）
    action_embed_dim: int = 0                # feature：拼到每个 patch 上的动作嵌入维（上游 DINO-WM action_emb_dim 20，这里 10 以对齐参数）
    head_dim: int = 0                        # feature：每头维数（上游 DINO-WM dim_head）
    mlp_hidden: int = 0                      # feature：前馈隐层宽（上游 DINO-WM mlp_dim，绝对值）
    context_frames: int = 0                  # 滚动时送进预测器的最近帧数；0 = 全部历史（AC）

    def __post_init__(self):
        if self.width % self.heads or (self.width//self.heads)//3//2 < 1:
            raise ValueError("head_dim too small for 3-axis RoPE")
        if self.action_dim not in (2, 7):
            raise ValueError("AC takes two (v7) or seven (DROID) control channels")
        if self.state_input not in STATE_INPUTS:
            raise ValueError(f"state_input must be one of {STATE_INPUTS}")
        if self.state_input == "true_state" and self.action_dim != 7:
            raise ValueError("state_input true_state needs the 7-dimensional DROID actions")
        if self.conditioning not in CONDITIONINGS:
            raise ValueError(f"conditioning must be one of {CONDITIONINGS}")
        if any(type(getattr(self, k)) is not int or getattr(self, k) < 0
               for k in ("action_embed_dim", "head_dim", "mlp_hidden", "context_frames")):
            raise ValueError("action_embed_dim, head_dim, mlp_hidden and context_frames are non-negative integers")
        feature = self.conditioning == "feature"
        if feature != (self.action_embed_dim > 0) or feature != (self.head_dim > 0) or feature != (self.mlp_hidden > 0):
            raise ValueError("action_embed_dim, head_dim and mlp_hidden are set exactly for feature conditioning")
        if self.conditioning != "token" and (self.state_input != "learned_constant" or self.context_frames < 1):
            raise ValueError("DINO-WM / JEPA-WM take no state token and need a finite context window")


def spec_snapshot(spec: ACSpec) -> dict:
    """asdict(spec) 去掉取默认值的 state_input（09 §6.2）：v7 的规格快照和加字段之前逐字节相同。"""
    out = asdict(spec)
    if out["state_input"] == "learned_constant":
        del out["state_input"]
    for key, default in NEW_FIELD_DEFAULTS.items():   # 2026-11-25：同理，AC 的快照不变
        if out[key] == default:
            del out[key]
    return out


def is_official_scale(spec: ACSpec) -> bool:
    """官方规模 = token 条件方式且结构字段（SCALE_FIELDS）等于 OFFICIAL 的；动作维和状态输入不算结构（v7 时两者相同，结果与 spec == OFFICIAL 一致）。"""
    return spec.conditioning == "token" and all(getattr(spec, k) == getattr(OFFICIAL, k) for k in SCALE_FIELDS)

OFFICIAL = ACSpec()
SMALL = ACSpec(width=64, depth=1, heads=4, mlp_ratio=3.5)   # 2026-11-08：MLP 224，对齐 token 写法 PO 参数 227617（原 2.0 对齐模态写法）
# 2026-11-25：宽 64、1 层、4 头和 AC-small、TF 相同（1408→64 的瓶颈一致），只调前馈宽对齐 PO 的 227617（≤1%，测试核对）。
# DINO-WM：token 维 64 + 10（上游 action_emb_dim 20，这里缩到 10 以对齐参数），每头 16 维，前馈 176 → 227486；
# JEPA-WM：AdaLN 调制层 Linear(64, 384) 占 24960，前馈只剩 32（mlp_ratio 0.5）→ 228064。
DINO_WM_SMALL = ACSpec(width=64, depth=1, heads=4, mlp_ratio=4.0, conditioning="feature", action_embed_dim=10, head_dim=16,
                       mlp_hidden=176, context_frames=3)
JEPA_WM_SMALL = ACSpec(width=64, depth=1, heads=4, mlp_ratio=0.5, conditioning="adaln", context_frames=3)


def adaln_spec(*, width: int, heads: int, depth: int, mlp_hidden: int) -> ACSpec:
    """TIERB：JEPA-WM（AdaLN 配方）按档放大的规格。除宽、头、层和前馈隐层宽外都和 JEPA_WM_SMALL 相同（context_frames 3、no-prop）。
    上游 FWAdaLNBlock 的前馈隐层宽是 int(宽 × mlp_ratio)，这里 mlp_ratio = mlp_hidden / 宽，并核 int(宽 × mlp_ratio) 恰好等于 mlp_hidden
    （浮点舍入要是让它少 1 就报错，不悄悄少一列）。"""
    if any(type(v) is not int or v <= 0 for v in (width, heads, depth, mlp_hidden)):
        raise ValueError("width, heads, depth and mlp_hidden must be positive integers")
    ratio = mlp_hidden/width
    if int(width*ratio) != mlp_hidden:
        raise ValueError(f"mlp_hidden {mlp_hidden} is not reproduced by int(width × mlp_ratio) at width {width}")
    return dataclass_replace(JEPA_WM_SMALL, width=width, heads=heads, depth=depth, mlp_ratio=ratio)


def feature_spec(*, width: int, heads: int, depth: int, mlp_hidden: int) -> ACSpec:
    """TIERDW：DINO-WM（特征拼接配方）按档放大的规格。宽、头、层和前馈隐层宽之外都和 DINO_WM_SMALL 相同（动作嵌入 10 维拼到每个
    patch 通道、sincos 位置、context_frames 3、no-prop）；每头维数 = 宽 / 头（DINO_WM_SMALL 本来就是 64 / 4 = 16），要求整除。
    mlp_ratio 不进 DinoWMCore（它读 mlp_hidden），沿用 DINO_WM_SMALL 的 4.0，规格快照里这个键因此和基础档相同。"""
    if any(type(v) is not int or v <= 0 for v in (width, heads, depth, mlp_hidden)):
        raise ValueError("width, heads, depth and mlp_hidden must be positive integers")
    if width % heads:
        raise ValueError(f"width {width} is not divisible by heads {heads}: DINO-WM head_dim = width / heads")
    return dataclass_replace(DINO_WM_SMALL, width=width, heads=heads, depth=depth, head_dim=width//heads, mlp_hidden=mlp_hidden)


def spec_for(condition: str) -> ACSpec:
    return {"vjepa2_ac": OFFICIAL, "vjepa2_ac_small": SMALL, "dino_wm_small": DINO_WM_SMALL,
            "jepa_wm_small": JEPA_WM_SMALL}[condition]


class ACPredictor(nn.Module):
    """V-JEPA 2-AC 预测器的 PO-JEPA 接口包装：model(raw[B,N,E], controls, duration[B], grid) → raw[B,N,E]。"""

    def __init__(self, spec: ACSpec, *, scene: dict | None = None, history: bool = False):
        """CTX32：scene 是协议的 model.scene（帧数 K、ξ 和编码器宽度；po_jepa.scene_context），只给 AdaLN（JEPA-WM）用：在核心之后建和
        PO-JEPA、TF 同规格的上下文编码器和一个无偏置线性层 Linear_ξ(ξ)（ξ 维 → 宽，PyTorch 默认初始化，和 TF 的 ξ 嵌入同一写法），
        加在每帧每个 patch 的嵌入上。读的上下文和 PO-JEPA、TF 完全相同（同样的帧、动作）。不给时（默认）不建任何新模块，参数、前向、
        随机数消耗和以前相同。显式时间输入不接（JEPA-WM 没有时间条件）。
        CTX32 第二阶段（A6 接法待 Jerry 的卡定，做成可配置，comparison.wm_context）：history=True 时推断从“起点前 W−1 帧真实历史 +
        起点帧”开始滚动（W = context_frames = 3，和训练用的 4 帧片段同一个原生窗口），历史帧和它们的动作取自挂在起点帧上的场景观测
        （和别的臂读到的是同一份上下文的最后 W−1 帧）。不建任何模块、不改参数和训练；只接 2 维动作的 AdaLN（JEPA-WM）。
        TIERDW-CTX（2026-12-20）：两样都同样接到特征拼接的 DINO-WM（dino_wm_small）上，规则和 JEPA-WM 相同：Linear_ξ(ξ)（ξ 维 → 宽）
        加在每帧每个 patch 的视觉嵌入上（拼动作通道之前，和 JEPA-WM 加在 predictor_embed 输出上是同一个位置），history 同样只改推断。"""
        super().__init__()
        spec.__post_init__()
        self.spec = spec
        self.encoder_dim = spec.encoder_dim
        wm = spec.conditioning in ("feature", "adaln")   # TIERDW-CTX：DINO-WM、JEPA-WM
        if type(history) is not bool or (history and (not wm or spec.action_dim != 2 or spec.context_frames < 2)):
            raise ValueError("the native history start goes only into the 2-dimensional DINO-WM / JEPA-WM predictors")
        self.history = history
        self.scene_spec = self.scene_encoder = self.scene_embed = None
        if scene is not None:
            from .scene_context import SCENE_DEFAULTS, SCENE_FRAMES
            if (not wm or set(scene) != {"frames", "time", *SCENE_DEFAULTS} or scene["frames"] not in SCENE_FRAMES
                    or scene["time"] != "off"):
                raise ValueError("the scene context goes only into the DINO-WM / JEPA-WM predictors, with context frames and without the time input")
        if spec.conditioning != "token":   # DINO-WM / JEPA-WM：核心在 wm_baselines.py，没有状态 token
            from . import wm_baselines
            if spec.conditioning == "feature":
                self.core = wm_baselines.DinoWMCore(encoder_dim=spec.encoder_dim, width=spec.width, depth=spec.depth,
                    heads=spec.heads, head_dim=spec.head_dim, mlp_hidden=spec.mlp_hidden, action_dim=spec.action_dim,
                    action_embed_dim=spec.action_embed_dim)
            else:
                self.core = wm_baselines.AdaLNCore(encoder_dim=spec.encoder_dim, width=spec.width, depth=spec.depth,
                    heads=spec.heads, mlp_ratio=spec.mlp_ratio, action_dim=spec.action_dim)
            if scene is not None:   # 建在原有模块之后：原有参数的初值和关时逐位相同
                from .scene_context import SceneEncoder
                self.scene_spec = dict(scene)
                self.scene_encoder = SceneEncoder(spec.encoder_dim, spec.action_dim, dim=scene["dim"], width=scene["width"],
                                                  hidden=scene["hidden"])
                self.scene_embed = nn.Linear(scene["dim"], spec.width, bias=False)
            return
        # 与官方 vit_ac_predictor 相同的构造参数（qkv_bias、LayerNorm eps=1e-6）；mlp_ratio 由 spec 给出（官方 4）
        core = vjepa2_ac.VisionTransformerPredictorAC(
            img_size=256, patch_size=16, num_frames=2, tubelet_size=2, embed_dim=spec.encoder_dim,
            predictor_embed_dim=spec.width, depth=spec.depth, num_heads=spec.heads, mlp_ratio=spec.mlp_ratio,
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
            is_frame_causal=False, use_rope=True, action_embed_dim=7, use_silu=False, wide_silu=True)
        del core.extrinsics_encoder
        if spec.state_input == "learned_constant":
            del core.state_encoder
        if spec.action_dim == 2:   # v7：换成新的 Linear(2, 宽)，构造顺序与随机数消耗不变
            core.action_encoder = nn.Linear(spec.action_dim, spec.width)
            vjepa2_ac.trunc_normal_(core.action_encoder.weight, std=core.init_std)
            nn.init.zeros_(core.action_encoder.bias)
        core.attn_mask = None
        self.core = core
        if spec.state_input == "learned_constant":
            self.state_token = nn.Parameter(torch.zeros(spec.width))

    @property
    def true_state(self) -> bool:
        return self.spec.state_input == "true_state"

    def replaced_encoders(self) -> tuple[str, ...]:
        """官方权重里不载入的编码器（09 §6.2）：extrinsics 总是；2 维时 action_encoder；learned_constant 时 state_encoder。"""
        return tuple(name for name, swapped in (("action_encoder", self.spec.action_dim == 2),
                                                ("state_encoder", not self.true_state), ("extrinsics_encoder", True)) if swapped)

    # ---- 官方权重 ----
    def load_official(self, state: dict) -> dict:
        """从 vjepa2-ac-vitg.pt 的 predictor 状态载入；除被替换的编码器（replaced_encoders）外，键必须一一对应、形状相同。"""
        if not is_official_scale(self.spec):
            raise ValueError("only the official-scale spec can load official weights")
        cleaned = {}
        for key, value in state.items():
            for prefix in ("module.", "backbone."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            cleaned[key] = value
        swapped = self.replaced_encoders()
        replaced = {k for k in cleaned if k.split(".")[0] in swapped}
        own = self.core.state_dict()
        fresh = {k for k in own if k.split(".")[0] in swapped}   # 2 维时新建的 action_encoder
        missing = sorted(set(own)-set(cleaned)-fresh)
        unexpected = sorted(set(cleaned)-set(own)-replaced)
        if missing or unexpected:
            raise RuntimeError(f"official AC checkpoint key mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        bad = [k for k in own if k in cleaned and k not in replaced and own[k].shape != cleaned[k].shape]
        if bad:
            raise RuntimeError(f"official AC checkpoint shape mismatch: {bad[:5]}")
        self.core.load_state_dict({k: v for k, v in cleaned.items() if k not in replaced}, strict=False)
        if not self.true_state:
            with torch.no_grad():
                self.state_token.copy_(cleaned["state_encoder.bias"].to(self.state_token))
        if self.spec.action_dim == 2:
            note = "action_encoder 7→2 随机初始化；state token 用官方 state_encoder.bias 初始化"   # v7 原文
        elif self.true_state:
            note = "action_encoder、state_encoder 载入官方权重（7 维官方输入）；extrinsics_encoder 不用"
        else:
            note = "action_encoder 载入官方权重（7 维）；state token 用官方 state_encoder.bias 初始化"
        return dict(loaded=len(cleaned)-len(replaced), replaced=sorted(replaced), note=note)

    # ---- 前向 ----
    def predict_frames(self, context: Tensor, actions: Tensor, height: int, width: int, states: Tensor | None = None, *,
                       scene: Tensor | None = None) -> Tensor:
        """context [B,T,N,E]（已 LN）、actions [B,T,m] → 每个位置的下一帧预测 [B,T,N,E]（已 LN）。
        true_state 时 states [B,T,7]（模型精度，物理单位）给每帧的状态 token；learned_constant 时 states 必须为 None。
        CTX32：建了上下文编码器的模型必须给 scene（ξ [B, ξ 维]，scene_vector 推断）；没建的不能给。漏给直接报错，不悄悄当成没有上下文。"""
        core = self.core
        b, t, n, e = context.shape
        if (self.scene_spec is None) != (scene is None):
            raise ValueError("the scene vector is given exactly when the predictor was built with a scene context")
        if self.spec.conditioning != "token":
            if states is not None:
                raise ValueError("DINO-WM / JEPA-WM take no states")
            if actions.shape[:2] != (b, t):
                raise ValueError("one action per context frame")
            if scene is None:
                return F.layer_norm(core.predict(context, actions, height, width), (e,))
            if scene.shape != (b, self.scene_spec["dim"]):
                raise ValueError("the scene vector must be [B, scene dim]")
            return F.layer_norm(core.predict(context, actions, height, width, self.scene_embed(scene)), (e,))
        x = core.predictor_embed(context)
        a = core.action_encoder(actions)[:, :, None]
        if self.true_state:
            if states is None or states.shape != (b, t, 7):
                raise ValueError("true_state AC needs states [B, T, 7] matching the context frames")
            s = core.state_encoder(states)[:, :, None]
        else:
            if states is not None:
                raise ValueError("learned_constant AC takes no states")
            s = self.state_token.to(x.dtype).expand(b, t, 1, -1)
        x = torch.cat([a, s, x], dim=2).flatten(1, 2)
        mask = vjepa2_ac.build_action_block_causal_attention_mask(t, height, width, add_tokens=2).to(x.device)
        for block in core.predictor_blocks:
            x = block(x, mask=None, attn_mask=mask, T=t, H=height, W=width, action_tokens=2)
        x = x.view(b, t, 2+height*width, -1)[:, :, 2:]
        x = core.predictor_proj(core.predictor_norm(x))
        return F.layer_norm(x, (e,))

    def scene_vector(self, raw: Tensor, value=None) -> Tensor | None:
        """CTX32：这条观测的 ξ [B, ξ 维]；没建上下文编码器时 None。raw [B,N,E] 是没做 LN 的起点帧（和 PO-JEPA、TF 的编码器输入相同）。
        value 不给时从 raw 上取：raw 是本模型的预测时沿用挂在它上面的 ξ（接着预测不重推，和 TF 同一口径），否则读挂着的
        SceneObservation；都没有就报错。"""
        if self.scene_spec is None:
            return None
        from .scene_context import observation
        carried = getattr(raw, AC_SCENE_ATTRIBUTE, None)
        if value is None and carried is not None and carried[1] is self:
            return carried[0]
        value = observation(raw) if value is None else value
        if value is None:
            raise ValueError("the scene context is on but this observation carries no context (scene_context.SceneObservation)")
        if value.batch != raw.shape[0] or value.context_frames != self.scene_spec["frames"]:
            raise ValueError("the scene observation must match the batch and the context frames of this predictor")
        return self.scene_encoder(raw, value)

    def rollout(self, z0: Tensor, actions: Tensor, height: int, width: int, states: Tensor | None = None, *,
                scene: Tensor | None = None, history: tuple[Tensor, Tensor] | None = None) -> Tensor:
        """z0 [B,N,E]（已 LN），actions [B,K,m] → K 步自回归预测 [B,K,N,E]。true_state 时 states [B,K,7] 是第 0…K−1 帧的状态。
        context_frames = W > 0（DINO-WM、JEPA-WM）时第 k 步只看最近 W 帧 frames[k+1−W … k] 和它们的动作；0 时看全部（AC）。
        CTX32：history = (起点前 h 帧 [B,h,N,E]（已 LN），它们的动作 [B,h,m]) 时把它们排在 z0 前面一起滚（下标整体后移 h）；
        不给时和以前逐位相同。"""
        h = 0
        if history is not None:
            past, past_actions = history
            h = past.shape[1]
            if (states is not None or past.shape[0] != z0.shape[0] or past.shape[2:] != z0.shape[1:]
                    or past_actions.shape != (z0.shape[0], h, actions.shape[2])):
                raise ValueError("history must be [B,h,N,E] frames and [B,h,m] actions matching the start frame")
            actions = torch.cat([past_actions.to(actions), actions], 1)
        frames = ([] if history is None else list(past.unbind(1)))+[z0]
        window = self.spec.context_frames
        for k in range(h, actions.shape[1]):
            lo = max(0, k+1-window) if window else 0
            out = self.predict_frames(torch.stack(frames[lo:], 1), actions[:, lo:k+1], height, width,
                                      None if states is None else states[:, lo:k+1], scene=scene)
            frames.append(out[:, -1])
        return torch.stack(frames[h+1:], 1)

    def history_window(self, raw: Tensor) -> tuple[Tensor, Tensor] | None:
        """CTX32：history=True 时起点前 W−1 帧（已 LN）和它们的动作 [B,W−1,m]；关时 None。raw 是本模型的整数时长预测时，沿用
        forward 挂在它上面的那段（预测序列里它前面的 W−1 帧和动作；接着滚和一次滚到底只差起点帧多做的一次 LN，和 history 关时接着滚的口径相同）；否则取挂着的场景观测的最后 W−1 帧，
        这几帧都必须是真实帧。半整数时长的预测上不能接着滚（它不是滚动序列里的一帧）。"""
        if not self.history:
            return None
        h = self.spec.context_frames-1
        carried = getattr(raw, AC_HISTORY_ATTRIBUTE, None)
        if carried is not None and carried[-1] is self:
            if carried[0] is None:
                raise ValueError("a half-integer JEPA-WM prediction is not a rollout frame: the native history cannot continue from it")
            return carried[0], carried[1]
        from .scene_context import observation
        value = observation(raw)
        if value is None or value.frames is None:
            raise ValueError("the native history start needs the scene context (scene_context.SceneObservation with frames)")
        if value.batch != raw.shape[0] or value.context_frames < h:
            raise ValueError(f"the scene observation must match the batch and carry at least {h} context frames")
        if not bool(value.valid[:, -h:].all()):
            raise ValueError("the native history start needs real frames right before the start")
        return F.layer_norm(value.frames[:, -h:].to(raw), (self.encoder_dim,)), value.actions[:, -h:].to(raw)

    def _autocast(self, raw: Tensor):
        # 官方规模在 GPU 上用 bf16（与官方训练 dtype 一致）；输出转回 float32 交给共同的 JEPA 距离
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=raw.device.type == "cuda" and is_official_scale(self.spec))

    def _check_start_state(self, start_state, batch: int) -> Tensor | None:
        if not self.true_state:
            if start_state is not None:
                raise ValueError("learned_constant AC takes no start_state")
            return None
        if (not isinstance(start_state, Tensor) or start_state.shape != (batch, 7) or start_state.dtype != torch.float64
                or start_state.device.type != "cpu" or not torch.isfinite(start_state).all()):
            raise ValueError("true_state AC needs start_state as finite CPU float64 [B, 7] (physical units)")
        return start_state

    def forward(self, raw: Tensor, controls: ActionSegments, duration: Tensor, grid: GridSpec, *,
                start_state: Tensor | None = None) -> Tensor:
        if raw.ndim != 3 or raw.shape[1] != grid.height*grid.width or raw.shape[2] != self.encoder_dim:
            raise ValueError("raw must be [B, grid tokens, encoder_dim]")
        validate_action_segments(controls, query_duration=duration)
        if controls.u_values.shape[0] != raw.shape[0] or duration.shape != (raw.shape[0],):
            raise ValueError("controls/duration batch must match raw")
        if controls.control_spec.action_dim != self.spec.action_dim:
            raise ValueError("control channels must match the AC action_dim")
        state0 = self._check_start_state(start_state, raw.shape[0])
        d = duration.detach().cpu().double()
        if not torch.isfinite(d).all():
            raise ValueError("V-JEPA 2-AC rollout control cycles are nonfinite")
        if torch.any(d <= 0):
            raise ValueError("V-JEPA 2-AC rollout needs positive control cycles")
        if self.spec.action_dim == 2 and torch.any((d*2) != (d*2).round()):
            raise ValueError("V-JEPA 2-AC rollout needs positive integer or half-integer control cycles")
        steps = int(math.ceil(float(d.max())))
        if self.spec.action_dim == 2:
            actions, states = tick_actions(controls, steps).to(raw), None
        else:
            physical = physical_tick_actions(controls, steps)                          # CPU float64 [B,K,7]
            actions = physical.to(raw)
            states = None if state0 is None else integrate_states(state0, physical[:, :-1]).to(raw)
        z0 = F.layer_norm(raw, (self.encoder_dim,))
        xi = self.scene_vector(raw)
        past = self.history_window(raw)   # CTX32：history 关时 None，前向和以前逐位相同
        with self._autocast(raw):
            preds = self.rollout(z0, actions, grid.height, grid.width, states, scene=xi, history=past).float()
        rows = []
        for i, value in enumerate(d.tolist()):
            k = int(math.floor(value))
            if value == k:
                rows.append(preds[i, k-1])
                continue
            lower = z0[i] if k == 0 else preds[i, k-1]
            if self.spec.action_dim == 2:   # 半整数：相邻两步平均（只用于 TCD 的半程查询）
                rows.append(.5*(lower+preds[i, k]))
            else:                           # 7 维：线性插值，r = t − ⌊t⌋（半整数时就是 v7 的平均）
                r = value-k
                rows.append((1-r)*lower+r*preds[i, k])
        output = torch.stack(rows)
        if xi is not None:
            setattr(output, AC_SCENE_ATTRIBUTE, (xi, self))
        if past is not None:
            # 每行输出（第 k 步）前面的 W−1 帧和动作：滚动序列 [历史, z0, 预测] 里下标 k … k+h−1（h = W−1）
            h = past[0].shape[1]
            seq = torch.cat([past[0], z0[:, None], preds.to(z0)], 1)
            acts = torch.cat([past[1], actions], 1)
            ks = [int(v) for v in d.tolist()]
            whole = all(float(k) == v for k, v in zip(ks, d.tolist()))
            tail = (torch.stack([seq[i, k:k+h] for i, k in enumerate(ks)]), torch.stack([acts[i, k:k+h] for i, k in enumerate(ks)])) \
                if whole else (None, None)
            setattr(output, AC_HISTORY_ATTRIBUTE, (*tail, self))
        return output

    def small_steps(self, raw: Tensor, actions: Tensor, start_state: Tensor | None, grid: GridSpec) -> Tensor:
        """原始帧率评测的小步前向（10 §8.4，S11b 的 ac_steps）：raw [B,N,E]，actions 物理单位 CPU float64 [B,n,7]
        （每个小步的位姿差，不除以 δ），start_state 是这次调用起点的状态 CPU float64 [B,7]（learned_constant 时 None）。
        连续 n 个小步自回归，状态按 compute_new_pose 积分；返回第 n 步的预测 [B,N,E] float32（已 LN）。"""
        if self.spec.action_dim != 7:
            raise ValueError("small steps are a DROID (7-dimensional) forward")
        if raw.ndim != 3 or raw.shape[1] != grid.height*grid.width or raw.shape[2] != self.encoder_dim:
            raise ValueError("raw must be [B, grid tokens, encoder_dim]")
        b = raw.shape[0]
        if (not isinstance(actions, Tensor) or actions.dtype != torch.float64 or actions.device.type != "cpu"
                or actions.ndim != 3 or actions.shape[0] != b or actions.shape[1] < 1 or actions.shape[2] != 7
                or not torch.isfinite(actions).all()):
            raise ValueError("small-step actions must be finite CPU float64 [B, n>=1, 7] (physical units)")
        state0 = self._check_start_state(start_state, b)
        states = None if state0 is None else integrate_states(state0, actions[:, :-1]).to(raw)
        z0 = F.layer_norm(raw, (self.encoder_dim,))
        with self._autocast(raw):
            preds = self.rollout(z0, actions.to(raw), grid.height, grid.width, states).float()   # 7 维（DROID）不接场景上下文
        return preds[:, -1]


# CTX32：JEPA-WM 挂在自己预测上的 (ξ, 模型本身)；只在场景上下文打开时挂（和 baselines.TF_SCENE_ATTRIBUTE 同一种接法）
AC_SCENE_ATTRIBUTE = "_po_jepa_ac_scene"
# CTX32 第二阶段：history=True 的 JEPA-WM 挂在自己预测上的 (前 W−1 帧, 它们的动作, 模型本身)；半整数时长时前两项是 None
AC_HISTORY_ATTRIBUTE = "_po_jepa_ac_history"


def tick_actions(controls: ActionSegments, steps: int) -> Tensor:
    """每个控制 tick [j, j+1) 内分段常数控制的时间平均 → [B, steps, 2]；超出查询时长的部分记 0。"""
    starts, ends = controls.starts.double(), controls.ends.double()            # CPU [B,J]
    valid = controls.segment_valid
    lo = torch.arange(steps, dtype=torch.float64)[None, :, None]               # [1,K,1]
    end = torch.minimum(ends, controls.duration.double()[:, None])[:, None, :]  # [B,1,J]
    overlap = (torch.minimum(end, lo+1)-torch.maximum(starts[:, None, :], lo)).clamp(min=0)
    overlap = overlap*valid[:, None, :]
    weight = overlap/overlap.sum(-1, keepdim=True).clamp(min=1e-12)            # [B,K,J]
    u = torch.where(valid[..., None].to(controls.u_values.device), controls.u_values,
                    torch.zeros_like(controls.u_values))
    return torch.einsum("bkj,bjm->bkm", weight.to(u), u)


def physical_tick_actions(controls: ActionSegments, steps: int) -> Tensor:
    """7 维的动作 token（01 §5.4）：每个 tick 的时间平均 × scale + offset → 官方物理单位，CPU float64 [B, steps, m]。"""
    spec = controls.control_spec
    u = tick_actions(controls, steps).detach().to("cpu", torch.float64)
    scale = torch.tensor(spec.scale, dtype=torch.float64)
    offset = torch.tensor(spec.offset, dtype=torch.float64)
    return u*scale+offset


def integrate_states(start_state: Tensor, actions: Tensor) -> Tensor:
    """第 0…n 帧的状态（09 §6.2）：s_0 = start_state，s_{k+1} = compute_new_pose(s_k, a_k)；CPU float64。
    start_state [B,7]，actions [B,n,7]（物理单位）→ [B, n+1, 7]。"""
    from .droid.poses import compute_new_pose
    state = start_state.to("cpu", torch.float64)[:, None]
    out = [state]
    for k in range(actions.shape[1]):
        state = compute_new_pose(state, actions[:, k:k+1].to("cpu", torch.float64))
        out.append(state)
    return torch.cat(out, 1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def describe(condition: str, spec: ACSpec | None = None) -> dict:
    """spec 不给时是 spec_for(condition)（以前的写法）；TIERB：规模档位下 jepa_wm_small 给按档放大的规格（comparison.ac_spec）；
    TIERDW：dino_wm_small 同理。"""
    spec = spec_for(condition) if spec is None else spec
    out = dict(condition=condition, spec=spec_snapshot(spec), init="official_checkpoint" if condition == "vjepa2_ac" else "scratch",
               checkpoint_url=OFFICIAL_CHECKPOINT_URL if condition == "vjepa2_ac" else None)
    if condition in WM_CONDITIONS:   # AC 两个条件的描述逐键不变
        out.update(source=JEPA_WMS_SOURCE, upstream_pred_type="dino_wm" if spec.conditioning == "feature" else "AdaLN")
    return out

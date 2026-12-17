"""WMS-b：jepa-wms 三个环境上的三条训练臂（docs/segments/WMS.md §8）。

三条臂和 Stage 1 同一套构造，只换数据相关的三个数：
  - lf      = A1：po_jepa_full，开关和 Stage 1 正式方法的根逐字相同（make_v8_jobs.MAIN_STRUCTURE_FLAGS + --scale <档>
              + --structure lf --space-structure inv-nyq，见 STAGE1_FLAGS），模型照 checks.build_full_model 的构造顺序建；
  - tf      = A3：matched_transformer，comparison.choose_architecture() 按同档 PO 的参数数选（只按参数数、1% 以内），
              comparison._make_transformer 构造；
  - jepa_wm = A6：jepa_wm_small，AdaLN 核（ac_baseline.ACPredictor），动作照上游 frameskip 把一个模型步里 5 个环境步的
              2 维动作按 "t (f d)" 拼成 10 维（WMSACSpec）；规模档位下按 TIERB 的规则和候选（scale_baselines.yaml）用
              10 维模型的参数数重选前馈隐层宽（choose_jepa_wm），参数数和同档 PO 差 1% 以内才放行。
数据相关的三个数（WMS.md §8.3）：σ_z、λ_s（LF 下 λ_t 由结构给、记 0）由 wms.training 的 calibrate 在本环境训练集上标；
限放大结构的 |a|_max 由本环境的 ControlSpec（envs.control_spec，±ACTION_BOUND_SIGMA σ）按 actions.model_action_norm_bound 算。
其余协议键（日程、微批、损失、积分器、图）都来自 checks.load_protocol()，和仿真里同档 A1 逐键相同（测试核对）。

动作机制开关 ACTION_MECHANISMS（WMS.md §8.6）：现在只有 "off"。动作验证线程（M1“动作信息引导的特征加权”）有结论后在
这里加选项，训练步在 wms.training._step 里按它分支；登记、检查点、规划加载都已经带着这个键。
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from po_jepa import ac_baseline
from po_jepa.actions import ActionSegments, model_action_norm_bound, validate_action_segments
from po_jepa.baselines import TransformerSpec
from po_jepa.dynamics import DynamicsConfig, ModalDynamics
from po_jepa.geometry import GridSpec
from po_jepa.losses import LossConfig, loss_config_from_protocol
from po_jepa.model import POJEPA, IntegratorConfig, ProjectionConfig
from po_jepa.runtime import cache, checks, comparison, training
from po_jepa.spectral import GraphConfig, GraphSpectrum
from po_jepa.wms import envs as ev

ARMS = ("lf", "tf", "jepa_wm")
CONDITION = dict(lf="po_jepa_full", tf="matched_transformer", jepa_wm="jepa_wm_small")
CALIBRATION_CONDITION = "po_jepa_no_consistency"      # λ 标定时预训练的条件（和仿真 calibrate 相同）
SEEDS = (1703, 1704, 1705)
UPDATES = (2000, 10000, 20000)
SCALES = ("base", "1m", "3m", "10m", "30m")
ACTION_MECHANISMS = ("off",)                         # M1 留位（WMS.md §8.6）
WM_ACTION_DIM = 2*ev.FRAMESKIP                       # 10：上游 frameskip 5 × 2 维动作
# Stage 1 正式方法的根（make_v8_jobs.MAIN_STRUCTURE_FLAGS + --structure lf --space-structure inv-nyq；--scale 另给）。
# 键是 run.py 设的环境变量，值是它们的取值；测试核对和 make_v8_jobs 的字符串逐项相同。
STAGE1_FLAGS = (
    ("--temporal-partition", "PO_JEPA_TEMPORAL_PARTITION", "dyadic"),
    ("--readout-init", "PO_JEPA_READOUT_INIT", "xavier"),
    ("--modes", "PO_JEPA_MODES", "16"),
    ("--complement", "PO_JEPA_COMPLEMENT", "shared"),
    ("--time-weight-scale", "PO_JEPA_TIME_WEIGHT_SCALE", "1"),
    ("--space-weight-scale", "PO_JEPA_SPACE_WEIGHT_SCALE", "1"),
    ("--spectral-cap", "PO_JEPA_SPECTRAL_CAP", "none"),
    ("--damping-floor", "PO_JEPA_DAMPING_FLOOR", "0"),
    ("--readout-inverse", "PO_JEPA_READOUT_INVERSE", "b"),
    ("--segment-truth", "PO_JEPA_SEGMENT_TRUTH", "0"),
    ("--bounded-expansion", "PO_JEPA_BOUNDED_EXPANSION", "be"),
    ("--structure", "PO_JEPA_STRUCTURE", "lf"),
    ("--space-structure", "PO_JEPA_SPACE_STRUCTURE", "inv-nyq"),
)
# run.py 认识、但 WMS 训练不收的开关（设了就报错，不让机器上残留的环境变量把 WMS 悄悄跑成别的结构）
FOREIGN_ENV = ("PO_JEPA_COARSE_STATE", "PO_JEPA_PAINTER_CONSISTENCY", "PO_JEPA_ACTION_BUDGET", "PO_JEPA_DYNAMICS_WIDTH",
               "PO_JEPA_CUTOFF_TAPER", "PO_JEPA_ACTION_RESPONSE", "PO_JEPA_LR_DIVISOR", "PO_JEPA_CONSISTENCY_WEIGHTS_FROM",
               "PO_JEPA_CONSISTENCY_NORMALIZATION", "PO_JEPA_COMPLEMENT_EIGENVALUE", "PO_JEPA_ACTION_TRANSPORT",
               "PO_JEPA_MULTIRES_JEPA", "PO_JEPA_DATASET")


def variant_tag(scale: str, updates: int) -> str:
    """结果目录名：u<步数>-s<档位>-lf-sinvnyq（开关集合固定，只有档位和步数会变）。"""
    _check_choice(scale, SCALES, "scale")
    _check_choice(updates, UPDATES, "updates")
    return f"u{updates}-s{scale}-lf-sinvnyq"


def _check_choice(value, allowed, name):
    if value not in allowed or type(value) is not type(allowed[0]):
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


def flag_env(scale: str, updates: int, seed: int) -> dict[str, str]:
    """这次运行要设的全部环境变量（v7 协议、步数、种子、Stage 1 开关、档位）。"""
    _check_choice(scale, SCALES, "scale")
    _check_choice(updates, UPDATES, "updates")
    _check_choice(seed, SEEDS, "seed")
    env = {"PO_JEPA_PROTOCOL": "v7", "PO_JEPA_UPDATES": str(updates), "PO_JEPA_SEED": str(seed)}
    env.update({name: value for _, name, value in STAGE1_FLAGS})
    if scale != "base":
        env["PO_JEPA_SCALE"] = scale
    return env


def apply_env(scale: str, updates: int, seed: int, environ=None) -> dict[str, str]:
    """把 flag_env 写进 environ（默认 os.environ）。已有同名变量取值不同、或设了 FOREIGN_ENV 里的变量，都报错。"""
    environ = os.environ if environ is None else environ
    wanted = flag_env(scale, updates, seed)
    for name in FOREIGN_ENV:
        if name in environ:
            raise ValueError(f"WMS 训练不收环境变量 {name}={environ[name]!r}：unset 它（WMS 的开关集合固定为 Stage 1 正式方法）")
    if scale == "base" and environ.get("PO_JEPA_SCALE", "base") != "base":
        raise ValueError(f"环境变量 PO_JEPA_SCALE={environ['PO_JEPA_SCALE']!r} 和 --scale base 不一致")
    for name, value in wanted.items():
        if environ.get(name, value) != value:
            raise ValueError(f"环境变量 {name}={environ[name]!r} 和这次运行要的 {value!r} 不一致：unset 它")
    environ.update(wanted)
    return wanted


def require_env(expected: dict[str, str]) -> None:
    """当前进程的环境必须正好是 expected（规划加载、续训时核对）。"""
    for name, value in expected.items():
        if os.environ.get(name) != value:
            raise ValueError(f"环境变量 {name} = {os.environ.get(name)!r}，这份检查点要 {value!r}（先 apply_env）")
    if "PO_JEPA_SCALE" not in expected and os.environ.get("PO_JEPA_SCALE", "base") != "base":
        raise ValueError("这份检查点是 base 档，环境里却设了 PO_JEPA_SCALE")


# ---------------------------------------------------------------- 协议（WMS.md §8.3）

def be_action_norm_bound(env: ev.EnvSpec) -> float:
    """限放大结构的 |a|_max：本环境模型侧动作的欧氏模长上界（ControlSpec 的界换算到归一化单位）。"""
    return model_action_norm_bound(ev.control_spec(env))


def protocol(env: ev.EnvSpec, calibration: dict | None) -> dict:
    """checks.load_protocol() 换掉数据相关的三个数后的协议。

    calibration：None（只标 σ_z 之前，不能建 PO）、{sigma_z}（标 λ 时）或 {sigma_z, time_weight, space_weight}（训练）。
    LF 下 time_weight 必须是 0（时间一致性由结构给）。没有 calibration 时 σ_z 记 None，建 PO 会报错。"""
    base = checks.load_protocol()
    cfg = copy.deepcopy(base)
    cfg.pop("v7_uncalibrated", None)
    if any(k in cfg["model"] for k in ("coarse_code_file",)) or "consistency_weights_source" in cfg:
        raise ValueError("WMS 训练不接粗尺度状态损失、λ 取另一档这两个开关")
    sigma = None if calibration is None else calibration.get("sigma_z")
    if sigma is not None and (type(sigma) is not float or not math.isfinite(sigma) or sigma <= 0):
        raise ValueError(f"sigma_z must be a positive finite float, got {sigma!r}")
    cfg["model"]["graph"]["sigma_z"] = sigma
    if cfg["loss"].get("time_consistency") != "structure":
        raise ValueError("WMS 的 A1 是整体流结构（--structure lf）：协议里 loss.time_consistency 应为 structure")
    weights = (None, None) if calibration is None else (calibration.get("time_weight"), calibration.get("space_weight"))
    if weights[0] not in (None, 0., 0):
        raise ValueError(f"整体流结构的标定 λ_t 必须是 0，读到 {weights[0]!r}")
    cfg["loss"]["time_weight"] = 0.
    cfg["loss"]["space_weight"] = None if weights[1] is None else float(weights[1])
    if cfg["model"]["dynamics"].get("bounded_expansion") not in (None, "off"):
        cfg["model"]["dynamics"]["action_norm_bound"] = be_action_norm_bound(env)
    return cfg


def protocol_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def loss_config(cfg: dict, condition: str) -> LossConfig:
    """po_jepa_full 用标定后的 λ（λ_t = 0）；其余条件两个权重都为 0（和 comparison.build_condition 同一规则）。"""
    loss = dict(cfg["loss"])
    if condition == "po_jepa_full":
        if loss["space_weight"] is None or not loss["space_weight"] > 0:
            raise ValueError("po_jepa_full 要标定好的 λ_s（先跑 calibrate）")
    else:
        loss.update(time_weight=0., space_weight=0.)
    return loss_config_from_protocol(loss)


# ---------------------------------------------------------------- 三条臂的构造

def build_po(cfg: dict, device) -> POJEPA:
    """和 checks.build_full_model 相同的构造顺序（fork_rng 里 manual_seed(initial_model_seed)），只是协议换成 protocol() 的。"""
    m = cfg["model"]
    if m["graph"]["sigma_z"] is None:
        raise ValueError("σ_z 还没标定，不能建 PO-JEPA")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["training"]["initial_model_seed"])
        model = POJEPA(ProjectionConfig(**m["projection"]), GraphSpectrum(GraphConfig(**m["graph"])),
                       ModalDynamics(DynamicsConfig(**m["dynamics"])), IntegratorConfig(**m["integrator"]),
                       painter_spec=checks._painter_spec(m.get("painter")))
    return model.to(device)


def build_tf(device):
    """comparison.build_condition('matched_transformer') 里的同一段：按同档 PO 的参数数选前馈宽，_make_transformer 构造。"""
    registration = comparison.choose_architecture()
    if not registration["matched"]:
        raise ValueError("matched_transformer 的参数匹配没过（1%），不建")
    return comparison._make_transformer(TransformerSpec(**registration["selected"]), device), registration


@dataclass(frozen=True)
class WMSACSpec(ac_baseline.ACSpec):
    """ACSpec 另收 action_dim = 10（只给 DINO-WM / JEPA-WM 的核，上游 frameskip 5 拼成的 10 维动作）。其余校验不变。"""

    def __post_init__(self):
        if self.action_dim == WM_ACTION_DIM:
            if self.conditioning == "token":
                raise ValueError("10-dimensional frameskip actions are only for the DINO-WM / JEPA-WM cores")
            ac_baseline.ACSpec(**{**asdict(self), "action_dim": 2})      # 其余字段走原校验
            return
        ac_baseline.ACSpec.__post_init__(self)


def choose_jepa_wm(po_parameters: int) -> dict:
    """A6 的规格：本档的 jepa_wm_small，动作维换成 10，按实际的 10 维模型重选前馈隐层宽。

    基础档：ac_baseline.JEPA_WM_SMALL 只换动作维（没有候选可选）。规模档位：和 TIERB 的 comparison.choose_jepa_wm 同一条规则、
    同一份候选（configs/train/scale_baselines.yaml 的三个前馈隐层宽；宽、头、层取同档 TF），只是参数数按 10 维动作的模型数
    （动作嵌入多 8·宽 个参数），所以选出的隐层宽可能和仿真（2 维）差一个候选：取和同档 PO 参数差最小的（同差取小的），差必须
    ≤ 1%，不读任何数据或效果指标。返回 {spec, parameters, parameter_match, tier, 以及档位下的 mlp_hidden、candidates、配置文件 SHA}。"""
    tier = checks.scale_tier()

    def count(spec):
        with torch.random.fork_rng(devices=[]):                             # 只为计数构造，不碰全局随机状态
            return ac_baseline.parameter_count(ac_baseline.ACPredictor(spec))

    if tier is None:
        spec = WMSACSpec(**{**asdict(ac_baseline.spec_for("jepa_wm_small")), "action_dim": WM_ACTION_DIM})
        n = count(spec)
        return dict(spec=spec, parameters=n, parameter_match=comparison.parameter_match(po_parameters, n), tier=None)
    shape = tier["transformer"]
    rows = []
    for hidden in comparison._scale_baselines_tier(tier["name"])["mlp_hidden_candidates"]:
        base = ac_baseline.adaln_spec(width=shape["width"], heads=shape["heads"], depth=shape["layers"], mlp_hidden=hidden)
        spec = WMSACSpec(**{**asdict(base), "action_dim": WM_ACTION_DIM})
        n = count(spec)
        rows.append(dict(mlp_hidden=hidden, spec=spec, parameters=n, **comparison.parameter_match(po_parameters, n)))
    winner = min(rows, key=lambda r: (r["absolute_difference"], r["mlp_hidden"]))
    return dict(spec=winner["spec"], parameters=winner["parameters"],
                parameter_match=comparison.parameter_match(po_parameters, winner["parameters"]), tier=tier["name"],
                mlp_hidden=winner["mlp_hidden"], selection="minimum_absolute_parameter_difference_then_smaller_hidden",
                candidates=[{**{k: v for k, v in r.items() if k != "spec"}, "spec": ac_baseline.spec_snapshot(r["spec"])} for r in rows],
                scale_baselines_config_sha256=cache.file_sha(comparison.ROOT/comparison.SCALE_BASELINES_CONFIG))


class WMSJepaWM(nn.Module):
    """A6 的统一前向：model(raw [B,N,E], controls, duration [B], grid) → [B,N,E]（已 LN，和 ACPredictor 相同）。

    controls 必须是本模块的格式：每个模型步恰好 FRAMESKIP 段、第 j 段覆盖 [j/5, (j+1)/5) 个周期，duration 是正整数；
    第 k 步的 10 维动作 = 该步 5 段的 u_values 按段序拼接 [a0x, a0y, a1x, a1y, …, a4x, a4y]（上游 "t (f d)"）。
    内部自回归 duration 步（只看最近 context_frames 帧），取第 duration 步。"""

    def __init__(self, ac: ac_baseline.ACPredictor):
        super().__init__()
        if ac.spec.action_dim != WM_ACTION_DIM or ac.spec.conditioning != "adaln":
            raise ValueError("WMSJepaWM wraps the 10-dimensional JEPA-WM (AdaLN) core")
        self.ac = ac
        self.spec = ac.spec
        self.encoder_dim = ac.encoder_dim

    def forward(self, raw: Tensor, controls: ActionSegments, duration: Tensor, grid: GridSpec) -> Tensor:
        actions, steps = frameskip_actions(controls, duration)
        if raw.ndim != 3 or raw.shape[0] != actions.shape[0] or raw.shape[-1] != self.encoder_dim:
            raise ValueError("raw must be [B, N, E] matching the controls")
        if raw.shape[1] != grid.height*grid.width:
            raise ValueError("raw tokens must match the grid")
        z0 = F.layer_norm(raw, (raw.shape[-1],))
        frames = self.ac.rollout(z0, actions.to(device=raw.device, dtype=raw.dtype), grid.height, grid.width)
        index = (steps-1).to(raw.device)
        return frames[torch.arange(raw.shape[0], device=raw.device), index]


def frameskip_actions(controls: ActionSegments, duration: Tensor) -> tuple[Tensor, Tensor]:
    """WMS 格式的控制 → (动作 [B, H, 10]（H = 最大步数，短行补 0，因果滚动里用不到），每行步数 int64 [B])。"""
    validate_action_segments(controls, query_duration=duration, require_exact_end=True)
    if controls.control_spec.action_dim != 2:
        raise ValueError("WMS controls have 2 channels")
    steps = duration.round().to(torch.int64)
    if not torch.equal(steps.to(torch.float64), duration) or torch.any(steps < 1):
        raise ValueError("JEPA-WM rolls out whole model steps: duration must be a positive integer")
    if not torch.equal(controls.n_segments, steps*ev.FRAMESKIP):
        raise ValueError(f"each model step must carry exactly {ev.FRAMESKIP} segments")
    width = int(controls.n_segments.max())
    grid = torch.arange(width, dtype=torch.float64)
    for b in range(steps.shape[0]):
        n = int(controls.n_segments[b])
        if (not torch.allclose(controls.starts[b, :n], grid[:n]/ev.FRAMESKIP, rtol=0, atol=1e-9)
                or not torch.allclose(controls.ends[b, :n], (grid[:n]+1)/ev.FRAMESKIP, rtol=0, atol=1e-9)):
            raise ValueError(f"segment boundaries must sit at j/{ev.FRAMESKIP} cycles")
    h = int(steps.max())
    out = controls.u_values.new_zeros(steps.shape[0], h*ev.FRAMESKIP, 2)
    for b in range(steps.shape[0]):
        n = int(controls.n_segments[b])
        out[b, :n] = controls.u_values[b, :n]
    return out.reshape(steps.shape[0], h, WM_ACTION_DIM), steps


def build_jepa_wm(device, po_parameters: int):
    """A6：choose_jepa_wm 选出的 WMSACSpec 构造 ACPredictor（fork_rng 里 manual_seed(model_seed)，和 ac_training.build 相同），
    包成 WMSJepaWM。参数数必须和同档 PO 差 1% 以内（comparison.parameter_match），不放宽。"""
    chosen = choose_jepa_wm(po_parameters)
    match = chosen["parameter_match"]
    if not match["matched"]:
        raise ValueError(f"jepa_wm_small（10 维动作）和同档 PO 的参数差 {match['relative_difference']:.2%} > 1%："
                         f"不放宽，改 {comparison.SCALE_BASELINES_CONFIG} 的候选")
    spec = chosen["spec"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(checks.model_seed())
        ac = ac_baseline.ACPredictor(spec)
    if ac_baseline.parameter_count(ac) != chosen["parameters"]:
        raise ValueError("JEPA-WM parameter count changed between selection and construction")
    info = {k: v for k, v in chosen.items() if k not in ("spec", "parameters")}
    return WMSJepaWM(ac).to(device), dict(spec=ac_baseline.spec_snapshot(spec), **info)


def build(arm: str, cfg: dict, device):
    """→ (模型, 登记信息)。lf 用标定后的 cfg；tf、jepa_wm 的结构和 σ_z、λ 无关（参数匹配按同档 PO 的参数数）。"""
    _check_choice(arm, ARMS, "arm")
    po = build_po(cfg, torch.device("cpu"))
    po_count = comparison.parameter_counts(po)["total"]
    if arm == "lf":
        return po.to(device), dict(parameters=po_count)
    if arm == "tf":
        model, registration = build_tf(device)
        return model, dict(parameters=comparison.parameter_counts(model)["total"],
                           parameter_match=comparison.parameter_match(po_count, comparison.parameter_counts(model)["total"]),
                           selected=registration["selected"])
    model, info = build_jepa_wm(device, po_count)
    return model, dict(parameters=ac_baseline.parameter_count(model.ac), **info)


def make_optimizer(arm: str, model):
    if arm == "jepa_wm":
        from po_jepa.runtime import ac_training
        return ac_training.make_optimizer(model.ac, CONDITION[arm])
    return comparison.make_optimizer(model)


def model_hash(model) -> str:
    """初始权重哈希（state_dict 按键排序，逐张量 dtype、形状、字节）。"""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        t = value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(t.dtype).encode()); h.update(str(list(t.shape)).encode())
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()

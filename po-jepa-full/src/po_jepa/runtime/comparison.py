"""三条件公平对照的查询、更新、验证选点与保存。

完整 PO/双零一致性消融/普通 Transformer 使用共用查询和固定预算；
公式、损失和指标沿共同实现。真实运行由统一工作流先完成资源门槛。
"""

import argparse
import functools

from dataclasses import asdict, fields, replace

import hashlib

import io

import json

from contextlib import contextmanager
import math

import os

from pathlib import Path

import random

import statistics

import tempfile

import time

import numpy as np

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch import Tensor
from torch.nn import functional

import yaml

from . import checks as check
from . import learning as learning
from . import data as data
from . import training as training
from . import monitors as monitors
from po_jepa.actions import split_action_segments, concatenate_action_segments

from po_jepa.baselines import TokenTransformer, TransformerSpec, IdentityPredictor

from po_jepa.geometry import apply_spatial_transfer, build_spatial_transfer
from po_jepa.scene_context import cat_observations, select_rows   # CTX：沿 batch 拼观测时一并拼上下文（没挂时就是 torch.cat）

from po_jepa.koopman import KoopmanPredictor

from po_jepa.losses import (LossConfig, loss_config_from_protocol, input_scale, TemporalPredictions, SpatialPredictions, jepa_distance,
                            temporal_predictions, spatial_predictions, _temporal_time_contract,
                            _temporal_raw_contract, coarse_input)

from po_jepa.metrics import SampleMetric, temporal_composition_defect, spatial_commutation_defect

from po_jepa.model import (POJEPA, InverseReadIn, InverseReadOut, inverse_projection_weights, INVERSE_IDENTITY_TOLERANCE,
                           INVERSE_LOST_MARK, readout_identity_defect, require_readout_inverse)

ROOT = Path(__file__).resolve().parents[3]

CONDITIONS = ("matched_transformer", "po_jepa_no_consistency", "po_jepa_full")
# v7：外部基线 V-JEPA 2-AC 两个版本（官方规模微调 / 参数匹配缩小版）；只在 v7 协议下可用
from po_jepa.ac_baseline import AC_CONDITIONS, ACPredictor
V7_CONDITIONS = (*CONDITIONS, *AC_CONDITIONS)
# 07 §1 第 3、4 条：补跑的 6 个条件定义在 addon.conditions，共享函数开头按名字分发；ALL_CONDITIONS 不含 identity
from .addon import conditions as addon_conditions
ADDON_CONDITIONS = addon_conditions.ADDON_CONDITIONS
# Prereg item 31(a)(i): key in each condition's registration.json (written when training starts) holding {calibration file: sha256}
CALIBRATION_RECORD = "calibration_files_sha256"
CALIBRATION_REQUIRED = "calibration_inputs_required"


def calibration_record(condition):
    """Prereg item 31(a)(i): {calibration_files_sha256, calibration_inputs_required} for registration.json. Refuses a record that
    misses a calibration file the condition must have read (or lists one it should not have)."""
    record, required = check.calibration_inputs(condition), check.calibration_required(condition)
    if sorted(record) != required:
        raise ValueError(f"calibration record of {condition} is incomplete (prereg item 31(a)): read {sorted(record)}, "
                         f"required {required}")
    return {CALIBRATION_RECORD: record, CALIBRATION_REQUIRED: required}


def verify_calibration_record(training_root, condition):
    """Prereg item 31(a): the training run in training_root recorded its calibration files (both keys, of the right types) and
    they equal what this process has read for the condition now. Used on resume, before completion, when a job reuses a
    finished training, and before a job writes its own COMPLETE.json (after it rebuilt the model from the checkpoint)."""
    saved = json.loads((Path(training_root)/"registration.json").read_text(encoding="utf-8"))
    if type(saved.get(CALIBRATION_RECORD)) is not dict or type(saved.get(CALIBRATION_REQUIRED)) is not list:
        raise ValueError(f"training run {training_root} has no calibration record (prereg item 31(a)): it predates the record "
                         "or the record was removed; it cannot be used for a formal run")
    now = calibration_record(condition)
    if {key: saved[key] for key in now} != now:
        raise ValueError(f"calibration files differ from the ones training run {training_root} recorded (prereg item 31(a)): "
                         f"recorded {saved[CALIBRATION_RECORD]}, now {now[CALIBRATION_RECORD]}")
ALL_CONDITIONS = (*V7_CONDITIONS, *ADDON_CONDITIONS)
# AUDIT1 #7（2026-12-05）：只有画图部分的训练臂，只在规模档位下能建；共享函数开头按名字交给 runtime.painter_only（同补跑条件的写法）
from . import painter_only as painter_only_condition
from po_jepa.painter_only import PainterOnlyPredictor
PAINTER_ONLY = painter_only_condition.CONDITION

def is_ac(condition) -> bool:
    return condition in AC_CONDITIONS

def consumer_sources():
    """当前消费者的.py摘要，与冻结编码生成来源及独立YAML摘要分开。"""
    sources = data.consumer_sources()
    names = ["src/po_jepa/runtime/learning.py", "src/po_jepa/baselines.py", "src/po_jepa/runtime/comparison.py",
             "src/po_jepa/runtime/monitors.py",   # MON：训练监测
             "src/po_jepa/runtime/resume.py"]     # SRCLIST（2026-12-16）：续训时接着哪一步、读哪份检查点由它定
    if check.is_v7():   # v7：AC 基线、独立任务入口也进预登记，同一 (数据集, 种子) 的各任务必须用同一份代码
        names += ["src/po_jepa/ac_baseline.py", "src/po_jepa/droid/poses.py",   # SRCLIST：AC 基线的状态积分用 poses.compute_new_pose
                  "src/po_jepa/third_party/vjepa2_ac.py", "src/po_jepa/runtime/ac_training.py",
                  "src/po_jepa/wm_baselines.py", "src/po_jepa/third_party/jepa_wms.py",   # 2026-11-25：DINO-WM、JEPA-WM
                  "src/po_jepa/runtime/v7jobs.py", "src/po_jepa/runtime/plots.py", "src/po_jepa/systems.py",
                  "src/po_jepa/datasets.py"]
        # 07 §2.7：补跑新条件的源码（runtime/addon/ 下全部 .py，后续段加的文件也自动进来）
        names += ["src/po_jepa/fourier.py", "src/po_jepa/koopman.py", "src/po_jepa/generic_consistency.py", "src/po_jepa/ln_metrics.py",
                  "src/po_jepa/rollout_supervision.py",   # 08 §6：po_jepa_rollout_sup 的滚动损失
                  "src/po_jepa/painter_only.py", "src/po_jepa/runtime/painter_only.py",   # AUDIT1 #7：只有画图部分的训练臂
                  *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT/"src/po_jepa/runtime/addon").glob("*.py"))]
    for name in names:
        sources[name] = data.cache.file_sha(ROOT/name)
    return sources

def sequence_sha(sequence) -> str:
    """对实际查询列表做规范JSON摘要；相同seed不能代替这个实际序列身份。"""
    return hashlib.sha256(data.cache._json_bytes([[asdict(q) for q in rows] for rows in sequence])).hexdigest()

def load_comparison_config() -> dict:
    """读取固定三条件、1%参数匹配及有限架构候选预登记，不改研究协议。"""
    config = yaml.safe_load((ROOT/"configs/train/comparison.yaml").read_text(encoding="utf-8"))
    if (config["schema_version"] != 1 or config["conditions"] != list(CONDITIONS)
        or config["parameter_relative_tolerance"] != .01 or config["untrained"] != "identity"
        or config["selection"] != "minimum_absolute_parameter_difference_then_lexicographic_spec"):
        raise ValueError("comparison preregistration differs from approved conditions/matching rule")
    actual = config["transformer"]
    expected = dict(activation="gelu", norm_first=False, grid_embedding="linear_xy_without_bias",
        duration_embedding="linear_cycles_without_bias", action_embedding="linear_ux_uy_start_end_with_bias",
        output="spatial_tokens_linear_to_raw_Z")
    if any(actual[k] != value for k,value in expected.items()):
        raise ValueError("configuration describes a different baseline implementation")
    return config

def parameter_match(po_count: int, transformer_count: int) -> dict:
    """整数交叉相乘核固定1%，分母为完整 PO 可训练预测器。"""
    if any(type(n) is not int or n <= 0 for n in (po_count, transformer_count)):
        raise ValueError("positive actual parameter counts required")
    difference = abs(transformer_count-po_count)
    return dict(po_parameters=po_count, transformer_parameters=transformer_count,
        absolute_difference=difference, relative_difference=difference/po_count,
        denominator="complete_PO_trainable_predictor", tolerance=.01, matched=difference*100 <= po_count)

def parameter_counts(model) -> dict:
    """按实际注册参数去重计数，固定buffer不计；逐顶层模块分解供审查。"""
    groups = {}
    for name, value in model.named_parameters():
        if value.requires_grad:
            key = name.split(".")[0]
            groups[key] = groups.get(key, 0)+value.numel()
    return dict(total=sum(groups.values()), modules=groups)

def _make_transformer(spec, device):
    """CPU局部种子（默认1703，v6 多种子时为当前种子）构造后转指定设备；不消耗全局初始化/采样RNG。"""
    # SSTR2：空间结构开关带 dg 时 TF 也带块内一阶矩的读入（零初始化、建在最后，前面各参数初值不变；参数计数两边各多 2·宽²、2·d²）
    moments = "dipole" if check.space_moments(check.v7_variant().get("space_structure", "off")) else "off"
    # CTX：上下文推断 ξ / 显式时间输入打开时，TF 按协议的 model.scene 建同规格的上下文编码器（建在原有模块之后）；关时不给，逐位不变
    scene = check.load_protocol()["model"].get("scene")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(check.model_seed())
        model = TokenTransformer(spec, **({} if moments == "off" else dict(coarse_moments=moments)),
                                 **({} if scene is None else dict(scene=scene)))
    return model.to(device)

def moment_feedforward_shift(width: int, layers: int, dynamic_dim: int) -> int:
    """SSTR2：dg 打开时两边各多一个块内一阶矩读入矩阵（PO-JEPA 2·d²、TF 2·宽²）。档位里 TF 宽 ≠ d 时两边多出的参数不等，按 LF 补画图部分
    前馈的同一个换算（每层前馈每宽 1 有 2·宽 + 1 个参数）把差额从 TF 的三个前馈候选里扣掉：Δf = floor(2(宽² − d²) / (L(2宽 + 1)) + 1/2)，
    选法（只按参数数、1% 以内）不变。dg 关时、或宽 = d（基础档）时为 0，候选和以前相同。"""
    if not check.space_moments(check.v7_variant().get("space_structure", "off")):
        return 0
    return math.floor(2*(width**2-dynamic_dim**2)/(layers*(2*width+1))+.5)

def choose_architecture() -> dict:
    """仅按预登记3个FFN候选的实际参数差选择，不读取任何数据/效果指标。"""
    config = load_comparison_config()["transformer"]
    po = check.build_full_model(check.load_protocol(), torch.device("cpu"))
    po_counts = parameter_counts(po)
    rows = []
    token = po.dynamics.config.forcing_space == "token"
    candidates = config["feedforward_candidates_token" if token else "feedforward_candidates"]
    tier = check.scale_tier()
    if tier is not None:
        # SCALE：档位下 TF 的宽、头、层和三个前馈候选取 configs/train/scale.yaml（同一条“只按参数数、1% 以内”的规则）；
        # 其余（编码宽、动作维、dropout、LN epsilon、残差读出）和 comparison.yaml 相同
        config = dict(config, width=tier["transformer"]["width"], heads=tier["transformer"]["heads"], layers=tier["transformer"]["layers"])
        candidates = tier["transformer"]["feedforward_candidates"]
    candidates = [width-moment_feedforward_shift(config["width"], config["layers"], po.dynamic_dim) for width in candidates]
    for width in candidates:
        spec = TransformerSpec(encoder_dim=config["encoder_dim"], action_dim=config["action_dim"],
            width=config["width"], heads=config["heads"], layers=config["layers"], feedforward=width,
            dropout=config["dropout"], layer_norm_epsilon=config["layer_norm_epsilon"], residual=check.is_v7())
        counts = parameter_counts(_make_transformer(spec, torch.device("cpu")))
        rows.append(dict(spec=asdict(spec), counts=counts, **parameter_match(po_counts["total"], counts["total"])))
    if not rows:
        raise ValueError("empty preregistered candidate set")
    winner = min(rows, key=lambda r:(r["absolute_difference"], tuple(r["spec"].values())))
    return dict(**parameter_match(po_counts["total"], winner["counts"]["total"]),
        po_modules=po_counts["modules"], transformer_modules=winner["counts"]["modules"],
        selected=winner["spec"], candidates=rows, selection=load_comparison_config()["selection"])

SCALE_BASELINES_CONFIG = "configs/train/scale_baselines.yaml"


SCALE_BASELINE_WM = ("jepa_wm_small", "dino_wm_small")   # TIERB、TIERDW：配置文件里按档放大的两个外部世界模型（顺序 = 配置文件里的键序）
SCALE_BASELINES_SCHEMA = 2                                 # TIERDW：1 → 2（加 dino_wm_small；jepa_wm_small 的候选不变）


def _scale_baselines_tier(tier: str, condition: str = "jepa_wm_small") -> dict:
    """TIERB：configs/train/scale_baselines.yaml 里本档 condition 的配法（只在档位下读）。TIERDW：整份文件一起核（两个条件、四个档位都要齐）。"""
    if condition not in SCALE_BASELINE_WM:
        raise ValueError(f"{condition} has no tier configuration (only {', '.join(SCALE_BASELINE_WM)})")
    config = yaml.safe_load((ROOT/SCALE_BASELINES_CONFIG).read_text(encoding="utf-8"))
    if (type(config) is not dict or config.get("schema_version") != SCALE_BASELINES_SCHEMA
            or set(config) != {"schema_version", *SCALE_BASELINE_WM}
            or any(type(config[c]) is not dict or set(config[c]) != set(check.SCALES[1:]) for c in SCALE_BASELINE_WM)):
        raise ValueError(f"{SCALE_BASELINES_CONFIG} must be schema_version {SCALE_BASELINES_SCHEMA} and give "
                         f"{' and '.join(SCALE_BASELINE_WM)} for exactly the tiers {', '.join(check.SCALES[1:])}")
    for name in SCALE_BASELINE_WM:
        for name_tier, entry in config[name].items():
            candidates = entry.get("mlp_hidden_candidates") if type(entry) is dict else None
            if (type(entry) is not dict or set(entry) != {"mlp_hidden_candidates"} or type(candidates) is not list or len(candidates) != 3
                    or any(type(c) is not int or c <= 0 for c in candidates) or len(set(candidates)) != 3):
                raise ValueError(f"{SCALE_BASELINES_CONFIG} {name} tier {name_tier}: mlp_hidden_candidates must be three distinct positive integers")
    return config[condition][tier]


def _wm_tier_spec(condition: str, shape: dict, hidden: int):
    """档位规格：宽、头、层取同档 TF 的 shape，前馈隐层宽 hidden；jepa_wm_small 走 adaln_spec（TIERB），dino_wm_small 走 feature_spec（TIERDW）。"""
    from po_jepa import ac_baseline
    make = {"jepa_wm_small": ac_baseline.adaln_spec, "dino_wm_small": ac_baseline.feature_spec}[condition]
    return make(width=shape["width"], heads=shape["heads"], depth=shape["layers"], mlp_hidden=hidden)


def choose_wm(condition: str) -> dict | None:
    """TIERB（Stage 1 的 A6）、TIERDW：规模档位下 jepa_wm_small、dino_wm_small 的规格。宽、头、层取同档 TF（scale.yaml 的 transformer 块），
    前馈隐层宽在 scale_baselines.yaml 本条件本档的三个候选里按“和本档 PO 参数差最小（同差取隐层宽小的）”选，差必须 ≤ 1%（和
    choose_architecture 同一条规则、同一个分母：本变体完整 PO 预测器的可训练参数）。不读任何数据或效果指标。基础规模返回 None
    （用 ac_baseline.JEPA_WM_SMALL / DINO_WM_SMALL）。"""
    if condition not in SCALE_BASELINE_WM:
        raise ValueError(f"{condition} has no tier configuration (only {', '.join(SCALE_BASELINE_WM)})")
    tier = check.scale_tier()
    if tier is None:
        return None
    from po_jepa import ac_baseline
    shape = tier["transformer"]
    po_total = parameter_counts(check.build_full_model(check.load_protocol(), torch.device("cpu")))["total"]
    rows = []
    for hidden in _scale_baselines_tier(tier["name"], condition)["mlp_hidden_candidates"]:
        spec = _wm_tier_spec(condition, shape, hidden)
        scene = ac_scene(condition)   # CTX32：建上下文编码器时计数含它和 ξ 嵌入（PO 那边也含）；关时、接法 history 时 None。TIERDW-CTX：DINO-WM 同理
        with torch.random.fork_rng(devices=[]):   # 只为计数构造，不碰全局随机状态（history 不加参数）
            count = ac_baseline.parameter_count(ac_baseline.ACPredictor(spec, **({} if scene is None else dict(scene=scene))))
        rows.append(dict(mlp_hidden=hidden, spec=ac_baseline.spec_snapshot(spec), parameters=count,
                         **parameter_match(po_total, count)))
    winner = min(rows, key=lambda r: (r["absolute_difference"], r["mlp_hidden"]))
    if not winner["matched"]:
        raise ValueError(f"{condition} 在 {tier['name']} 档配不上 PO（{po_total}）：三个候选里最近的差 {winner['relative_difference']:.2%}，"
                         "超过 1%；不放宽，改 configs/train/scale_baselines.yaml 的候选")
    return dict(**parameter_match(po_total, winner["parameters"]), tier=tier["name"], mlp_hidden=winner["mlp_hidden"],
                selected=winner["spec"], candidates=rows, selection="minimum_absolute_parameter_difference_then_smaller_hidden",
                scale_baselines_config_sha256=data.cache.file_sha(ROOT/SCALE_BASELINES_CONFIG))


def choose_jepa_wm() -> dict | None:
    """TIERB：choose_wm("jepa_wm_small")（以前的入口，调用者和测试不变）。"""
    return choose_wm("jepa_wm_small")


def choose_dino_wm() -> dict | None:
    """TIERDW：choose_wm("dino_wm_small")。"""
    return choose_wm("dino_wm_small")


# CTX32 第二阶段：A6（jepa_wm_small）读上下文的三种接法，等 Jerry 的卡定（2026-12-16 卡：0 = 和 TF 一样加 ξ（推荐），1 = ξ 加原生
# 3 帧真实历史，2 = 只给原生 3 帧历史）。run.py --wm-context / 环境变量 PO_JEPA_WM_CONTEXT；不写 = xi。只在场景上下文打开时有意义。
#   xi          上下文编码器推断 ξ，经无偏置线性层加到每个 patch 嵌入上（和 TF 同一接法）
#   xi-history  同上，另外推断从起点前 2 帧真实历史 + 起点帧开始滚（ac_baseline.ACPredictor history=True）
#   history     不建上下文编码器（参数和不读上下文的 A6 相同），只从起点前 2 帧真实历史 + 起点帧开始滚
WM_CONTEXT_ENV = "PO_JEPA_WM_CONTEXT"
WM_CONTEXTS = ("xi", "xi-history", "history")
WM_CONTEXT_CONDITIONS = ("jepa_wm_small", "dino_wm_small")   # TIERDW-CTX：DINO-WM 同样读上下文（2026-12-20）


def wm_context(condition: str) -> str | None:
    """CTX32：A6 的接法（上面的说明）；不是 jepa_wm_small、dino_wm_small 或场景上下文关着时 None。环境变量写了非默认值却用不上时报错。
    TIERDW-CTX（2026-12-20）：dino_wm_small 和 jepa_wm_small 同一个开关、同样三种接法（同一条命令只跑一个条件，两者跟同一个值）。"""
    value = os.environ.get(WM_CONTEXT_ENV, "xi")
    if value not in WM_CONTEXTS:
        raise ValueError(f"{WM_CONTEXT_ENV} must be one of {WM_CONTEXTS}")
    on = condition in WM_CONTEXT_CONDITIONS and check.is_v7() and check.scene_on()
    if not on:
        if value != "xi":
            raise ValueError(f"{WM_CONTEXT_ENV}={value} is only for {' / '.join(WM_CONTEXT_CONDITIONS)} with the scene context (--scene-context)")
        return None
    scene = check.load_protocol()["model"].get("scene")
    if scene is None or scene["time"] != "off" or not scene["frames"]:
        raise ValueError(f"{condition} 只接场景上下文（--scene-context 4/8/32），不接显式时间输入（--time-input）")
    return value


def ac_scene(condition: str) -> dict | None:
    """CTX32（Stage 1 的 A6）：AC 类条件建不建场景上下文编码器（TIERDW-CTX：dino_wm_small 同规则）。只有 jepa_wm_small 在场景上下文打开（frames > 0）、接法是 xi 或
    xi-history 时建，返回协议的 model.scene；别的条件、关着时、接法 history 时 None。开了显式时间输入时 jepa_wm_small 建不出来
    （JEPA-WM 没有时间条件，不悄悄忽略）。"""
    mode = wm_context(condition)
    if mode is None or mode == "history":
        return None
    return dict(check.load_protocol()["model"]["scene"])


def ac_history(condition: str) -> bool:
    """CTX32 第二阶段：jepa_wm_small（TIERDW-CTX：和 dino_wm_small）推断时从原生 3 帧真实历史开始滚（接法 xi-history、history）。"""
    return wm_context(condition) in ("xi-history", "history")


def ac_spec(condition: str):
    """TIERB：当前变体下 AC 类条件的规格。规模档位下 jepa_wm_small（TIERB）、dino_wm_small（TIERDW）是 choose_wm 选出的按档放大版，
    其余（以及基础规模）都是 ac_baseline.spec_for（以前的写法）。建模型（ac_training.build）、预登记、跨版本读检查点（addon.v7load）
    都经这里，保证同一个规格。"""
    from po_jepa import ac_baseline
    if condition in SCALE_BASELINE_WM and check.is_v7() and check.scale_tier() is not None:
        return ac_baseline.ACSpec(**choose_wm(condition)["selected"])
    return ac_baseline.spec_for(condition)


@functools.lru_cache(maxsize=1)
def _ac_parameter_counts():
    """AC 参数量：CPU 上构造一次再计数（官方代码的 drop-path 初始化不支持 meta 设备）；不扰动全局随机状态。"""
    from po_jepa import ac_baseline
    with torch.random.fork_rng(devices=[]):
        return {c: ac_baseline.parameter_count(ac_baseline.ACPredictor(ac_baseline.spec_for(c))) for c in AC_CONDITIONS}


# CTX（合并线程 2026-12-15 one-line-commuting-diagram §2.5 第 3 条）：混合数据下预登记的“假阻尼”读数。没有 ξ 时一个模型拟合一族参数，
# 最优解把参数平均掉、学出不存在的阻尼（玩具 scripts/toy_param_average.py：频率差 ±10% → 每周期衰减 0.11，±20% → 0.44）。
# 在训练前写死：读数、比较的两臂、预言和用到的低阻尼数据集（只取混合数据里有的那几个）；量法由物理考卷（L5）给。
FALSE_DAMPING_READOUT = dict(
    name="false_damping", readout="L5 energy decay rate per cycle on low-damping variants",
    arms=["scene_context=0 (no xi)", "scene_context=4 or 8 (xi)"],
    prediction="the no-xi arm decays clearly faster than the simulator truth; the xi arm is close to the truth",
    datasets=["spring_chain~tubelet=pair-500", "spring_chain~stiffness=12,tubelet=pair-500", "wave~tubelet=pair-500",
              "wave~speed=0.22,tubelet=pair-500", "pendulum~tubelet=pair-500",
              # 2026-12-16 classical9 换成参数逐轨迹随机（PRAND）：低阻尼的是数据集里的一部分轨迹，按下面的 selection 取
              "spring_chain~prand=train,tubelet=pair-2000", "wave~prand=train,tubelet=pair-2000", "pendulum~prand=train,tubelet=pair-2000"],
    selection=("prand datasets: test trajectories whose per-trajectory damping (variants.trajectory_params) is at most the base "
               "scene's default (spring_chain 0.1, wave 0.1, pendulum 0.2, variants.PARAMS); fixed-parameter datasets: all test trajectories"))


# CTX1-fix1（Codex 附注）：场景上下文两臂的初值不对称，训练前写明。PO 的 ξ 进 g 的列和增益输出层零初始化，初值时 ξ 不起作用
# （s_G = s_B = 1，只有 B 网络上限乘 1/√2 的差别）；TF 的 ξ 嵌入（无偏置线性层）按 PyTorch 默认初始化，初值时就加在 token 上。
# 显式时间输入两边都是非零初始化（PO 的时间列 Xavier，TF 的时间嵌入默认初始化）。
SCENE_INIT_NOTE = ("PO: xi columns of W_g and the gain output layer start at zero (xi inactive at init, s_G = s_B = 1; B caps x 1/sqrt 2); "
                   "TF: the bias-free xi embedding uses the default PyTorch init (xi active at init). Time input: nonzero init in both.")


def preregister():
    """只构造CPU模型计数并生成共用查询，不编码、训练或评价；返回登记/序列/末状态。"""
    matching = choose_architecture()
    sequence, state = learning.make_query_sequence(check.load_protocol())
    extra = {}
    if check.is_v7():
        from po_jepa import ac_baseline, datasets
        counts = _ac_parameter_counts()
        jepa_wm = choose_jepa_wm()   # TIERB：档位下 jepa_wm_small 按档放大（基础规模 None，预登记逐键不变）
        dino_wm = choose_dino_wm()   # TIERDW：dino_wm_small 同理
        specs = {c: None for c in AC_CONDITIONS}
        for condition, chosen in (("jepa_wm_small", jepa_wm), ("dino_wm_small", dino_wm)):
            if chosen is not None:
                counts = dict(counts, **{condition: chosen["transformer_parameters"]})
                specs[condition] = ac_baseline.ACSpec(**chosen["selected"])
        extra = dict(protocol="v7", dataset=datasets.active().tag, updates=check.v7_updates(),
                     early_stopping=early_stopping_config(), checkpoint_retention=checkpoint_retention_config(),
                     ac_parameters=counts, ac_baselines={c: ac_baseline.describe(c, specs[c]) for c in AC_CONDITIONS},
                     ac_small_parameter_match=parameter_match(matching["po_parameters"], counts["vjepa2_ac_small"]),
                     wm_parameter_match={c: parameter_match(matching["po_parameters"], counts[c]) for c in ac_baseline.WM_CONDITIONS})
        if check.v7_variant() != check.V7_VARIANT_DEFAULT:   # S28b：非默认变体写进预登记（默认变体的预登记逐键不变）
            extra["variant"] = check.v7_variant()
        source = check.load_protocol().get("consistency_weights_source")
        if source is not None:   # CNORM1 Codex P1：λ 取另一档时，来源档标定文件的路径和 SHA 进预登记（默认时没有这个键）
            extra["consistency_weights_source"] = source
        if check.scale_tier() is not None:   # SCALE：档位的配置文件摘要也进预登记（base 时没有这个键）
            extra["scale_config_sha256"] = data.cache.file_sha(ROOT/"configs/train/scale.yaml")
            extra["jepa_wm_scale"] = jepa_wm   # TIERB：按档放大的 JEPA-WM 的选法、候选和配置文件摘要（base 时没有这个键）
            extra["dino_wm_scale"] = dino_wm   # TIERDW：按档放大的 DINO-WM 的选法、候选和配置文件摘要（base 时没有这个键）
        if check.v7_variant().get("expansion_budget_rule") == "sim":   # CTX：L 的仿真器规则、算出的 L 和各数据集的表（关时没有这个键）
            extra["expansion_budget_rule"] = dict(rule="L = max(floor, margin x max simulator rate over the training datasets)",
                                                  **check.simulator_expansion_budget())
        if check.scene_on():   # CTX1-fix1（Codex 附注）：两臂的初值不对称写进预登记（关时没有这个键）
            extra["scene_context"] = dict(spec=check.scene_spec(), init_note=SCENE_INIT_NOTE)
        if datasets.mixture() is not None:   # CTX：混合数据的名字、各数据集和清单文件摘要进预登记（没开时没有这个键）
            mix = datasets.mixture()
            extra["mixture"] = dict(name=mix.name, tag=mix.tag, datasets=[c.tag for c in mix.components],
                                    config_sha256=data.cache.file_sha(datasets.MIXTURE_DIR/f"{mix.name}.yaml"),
                                    prediction_readouts=[dict(FALSE_DAMPING_READOUT,
                                        datasets=[c.tag for c in mix.components if c.tag in FALSE_DAMPING_READOUT["datasets"]])])
    return dict(**extra, schema="F05_code_preregistration_v1", conditions=list(CONDITIONS), identity_trained=False,
        model_seed=check.model_seed(),
        parameter_match=matching, query_sequence_sha256=sequence_sha(sequence),
        consumer_sha256=consumer_sources(),
        generator_state_stage="after_complete_sequence_pre_generation",
        comparison_config_sha256=data.cache.file_sha(ROOT/"configs/train/comparison.yaml"),
        true_effect_comparison_run=False), sequence, state

def build_condition(condition: str, device):
    """共用固定模型工厂与初始化，仅按条件设置批准的损失权重。"""
    check.require_variant_allowed(condition)   # G14-fix1：缩放只给 λ 来自基础标定的三个条件
    if condition in ADDON_CONDITIONS: return addon_conditions.build(condition, device)   # 07 §2.4
    if condition == PAINTER_ONLY: return painter_only_condition.build(device)   # AUDIT1 #7
    config = check.load_protocol()
    loss = loss_config_from_protocol(config["loss"])
    if condition == "identity":
        return IdentityPredictor().to(device), loss
    if is_ac(condition):
        if not check.is_v7():
            raise ValueError("V-JEPA 2-AC baselines exist only in the v7 protocol")
        from . import ac_training
        model, info = ac_training.build(condition, device)
        model.ac_condition, model.ac_info = condition, info
        return model, replace(loss, time_weight=0., space_weight=0.)
    if condition not in CONDITIONS:
        raise ValueError("unapproved condition")
    if condition == "matched_transformer":
        registration = choose_architecture()
        if not registration["matched"]:
            raise ValueError("parameter matching failed; comparison blocked without relaxing 1%")
        model = _make_transformer(TransformerSpec(**registration["selected"]), device)
    else:
        model = check.build_full_model(config, device)
    if condition != "po_jepa_full":
        loss = replace(loss, time_weight=0., space_weight=0.)
    return model, loss

def _tf_parameters(model) -> list:
    """独立核TF的应训练参数，不绕过PO类型检查或筛掉冻结/额外参数。"""
    if type(model) is not TokenTransformer:
        raise ValueError("expected the registered ordinary Transformer")
    parameters = list(model.named_parameters())
    device = model.p_in.weight.device
    if any(not p.requires_grad or p.dtype != torch.float32 or p.device != device
           or not torch.isfinite(p).all() for _, p in parameters):
        raise ValueError("all Transformer parameters must be finite trainable model-device float32")
    return parameters

def make_optimizer(model):
    """全部预测器参数恰一次进入原AdamW设置；identity没有优化器。"""
    if isinstance(model, KoopmanPredictor): return addon_conditions.make_koopman_optimizer(model)   # 07 §2.4
    if isinstance(model, PainterOnlyPredictor): return painter_only_condition.make_optimizer(model)   # AUDIT1 #7
    if isinstance(model, ACPredictor):
        from . import ac_training
        return ac_training.make_optimizer(model, model.ac_condition)
    if isinstance(model, POJEPA):
        return training.make_optimizer(model)
    parameters = _tf_parameters(model)
    # LRDIV：登记的 lr 和主结构同一个函数（默认 1e-3；学习率除数 d 下 1e-3/d），_tf_optimizer 按它核
    return torch.optim.AdamW([p for _, p in parameters], lr=training.registered_lr(), betas=(.9, .999), eps=1e-8, weight_decay=0.)

def _tf_optimizer(model, optimizer):
    """先核精确覆盖/顺序/超参；不能因为某次梯度为零就移走一部分参数。"""
    parameters = _tf_parameters(model)
    if (type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups) != 1
        or [id(p) for p in optimizer.param_groups[0]["params"]] != [id(p) for _, p in parameters]):
        raise ValueError("Transformer AdamW coverage/order differs")
    expected = make_optimizer(model).state_dict()["param_groups"]
    if not training._same_native(optimizer.state_dict()["param_groups"], expected):
        raise ValueError("Transformer optimizer settings differ from fixed AdamW")
    return parameters

def _tf_batch(batch, model):
    """独立TF训练边界：冻结特征/精确端点/来源；不调用要求PO模型的更新或假装PO。"""
    if not isinstance(batch, training.TrainingBatch):
        raise TypeError("explicit TrainingBatch required")
    from po_jepa.baselines import validate_inputs
    spec = getattr(model, "spec", None) or model.config     # Transformer 的 TransformerSpec；Koopman 的 KoopmanConfig（S08b）
    validate_inputs(batch.raw_z, batch.controls, batch.duration, batch.transfer.source,
                    model.encoder_dim, model.p_in.weight.device, action_dim=spec.action_dim)
    _temporal_raw_contract(batch.raw_target, "raw_target")
    batch.transfer.__post_init__()
    if batch.raw_target.shape != batch.raw_z.shape or batch.raw_target.device != batch.raw_z.device:
        raise ValueError("raw target must match input shape/device")
    if any(x.requires_grad or x.grad_fn is not None for x in (batch.raw_z, batch.raw_target)):
        raise ValueError("prepared raw inputs/targets must be frozen")
    for name in ("duration", "tau", "sigma"):
        _temporal_time_contract(getattr(batch, name), name, batch.raw_z.shape[0])
    if not torch.equal(batch.duration, batch.tau+batch.sigma):
        raise ValueError("duration must equal actual tau+sigma")
    for value in (batch.observed_time_seconds, batch.target_time_seconds):
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float64 or value.device.type != "cpu"
            or value.shape != batch.duration.shape or value.requires_grad or torch.is_inference(value)
            or not torch.isfinite(value).all()):
            raise ValueError("physical endpoint seconds must be finite graph-free CPU float64[B]")
    expected = batch.observed_time_seconds+batch.duration*batch.controls.control_spec.control_period_seconds
    if (not torch.equal(batch.observed_time_seconds, batch.controls.source_origin_seconds)
        or not torch.equal(expected, batch.target_time_seconds) or torch.any(batch.target_time_seconds <= batch.observed_time_seconds)):
        raise ValueError("actual endpoint/control origin mismatch")
    if (type(batch.sample_ids) is not tuple or len(batch.sample_ids) != batch.raw_z.shape[0]
        or any(type(s) is not str or not s.strip() for s in batch.sample_ids)):
        raise ValueError("one explicit sample identity per row required")
    training._provenance(batch.provenance)

def condition_step(condition, model, optimizer, batch, loss_config, completed_steps):
    """成功才计步：PO 五次 Phi 联合更新，Transformer 仅 JEPA 一次反传。"""
    if condition in ADDON_CONDITIONS: return addon_conditions.condition_step(condition, model, optimizer, batch, loss_config, completed_steps)   # 07 §2.4
    if condition == PAINTER_ONLY: return painter_only_condition.condition_step(model, optimizer, batch, loss_config, completed_steps)   # AUDIT1 #7
    if condition in ("po_jepa_full", "po_jepa_no_consistency"):
        label = "full" if condition == "po_jepa_full" else "no_consistency"
        return training.train_step(model, optimizer, batch, loss_config=loss_config,
                                   completed_steps=completed_steps, condition=label)
    if condition != "matched_transformer":
        raise ValueError("identity and unapproved conditions cannot train")
    training._count(completed_steps, "completed_steps")
    training._loss_config(loss_config, "no_consistency")
    parameters = _tf_optimizer(model, optimizer)
    _tf_batch(batch, model)
    if not all(m.training for m in model.modules()) or not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("explicit train mode and enabled gradients required")
    optimizer.zero_grad(set_to_none=True)
    moment_calls = training.moment_reader_calls(model)
    prediction = model(batch.raw_z, batch.controls, batch.duration, batch.transfer.source)
    loss = jepa_distance(prediction, batch.raw_target, config=loss_config).mean
    if not torch.isfinite(loss):
        raise ValueError("nonfinite JEPA loss")
    multires = None
    if loss_config.multires_weight > 0:
        # MRES：多分辨率对照臂，total = L_JEPA^{16×16} + μ·L_JEPA^{8×8}(Φ(RZ), RZ*)（float64，和主结构 weighted_total_loss 同一精度），
        # 一次反传；μ = 0（默认）时走下面原来的 loss.backward()，逐位不变
        term, weighted = training.multires_term(model, batch, loss_config)
        total = loss.to(dtype=torch.float64)+weighted
        if not torch.isfinite(total):
            raise ValueError("nonfinite multi-resolution total loss")
        total.backward()
        multires = dict(multires_jepa=term.mean.detach().item(), weighted_multires=weighted.detach().item(), total=total.detach().item())
    else:
        loss.backward()
    training.unused_moment_gradient(model, moment_calls)   # SSTR2（Codex P1-1）：不带多分辨率项时 Λ 没有梯度，记成 0
    if any(p.grad is None for _, p in parameters):              # ACTS1-fix2: a missing gradient is no divergence
        raise ValueError("required Transformer gradient missing")
    if any(not torch.isfinite(p.grad).all() for _, p in parameters):
        raise ValueError("required Transformer gradient nonfinite")
    maximum = max(p.grad.detach().abs().max().item() for _, p in parameters)
    grad_norm = training.clip_gradients([p for _, p in parameters], loss_config.grad_clip_norm)
    training.scheduled_step(optimizer, loss_config, completed_steps)
    if any(not torch.isfinite(p).all() for _, p in parameters):
        raise ValueError("updated Transformer parameter nonfinite")
    training._optimizer_finite(optimizer)
    values = dict(jepa=loss.detach().item(), time=None, space=None, weighted_time=0., weighted_space=0., total=loss.detach().item())
    if multires is not None:
        values.update(multires)   # MRES：日志多 multires_jepa、weighted_multires 两格，total 换成含 μ·L_8 的值
    return training.TrainingStepResult(completed_steps+1, values, maximum, grad_norm)

@torch.no_grad()
def evaluate_batch(model, raw, controls, duration, transfer, target, loss_config):
    """同一输入计算未来距离/TCD/SCD，沿原范数，不额外训练或归一化。"""
    if model.training:
        raise ValueError("evaluation requires explicit eval mode")
    tau, sigma = duration/2, duration/2
    if isinstance(model, POJEPA):
        temporal = temporal_predictions(model, raw, controls, tau, sigma, transfer.source)
        spatial = spatial_predictions(model, raw, controls, duration, transfer)
    else:
        if not isinstance(model, (TokenTransformer, IdentityPredictor, ACPredictor, KoopmanPredictor, PainterOnlyPredictor)):
            raise TypeError("unregistered evaluation predictor")
        pair = split_action_segments(controls, tau=tau, sigma=sigma)
        direct = model(raw, concatenate_action_segments(pair.first, pair.second), duration, transfer.source)
        first = model(raw, pair.first, tau, transfer.source)
        composed = model(first, pair.second, sigma, transfer.source)
        temporal = TemporalPredictions(direct, first, composed, direct-composed, tau.clone(), sigma.clone())
        fine = apply_spatial_transfer(model(raw, controls, duration, transfer.source), transfer)
        coarse_z, coarse_kwargs = coarse_input(model, raw, transfer)   # SSTR2：dg 臂的 TF 带块内一阶矩
        coarse = model(coarse_z, controls, duration, transfer.target, **coarse_kwargs)
        spatial = SpatialPredictions(fine, coarse, fine-coarse, duration.clone(), transfer.target)
    future = SampleMetric(jepa_distance(temporal.direct, target, config=loss_config).per_sample,
                          "future_jepa_distance", "dimensionless")
    tcd, scd = temporal_composition_defect(temporal), spatial_commutation_defect(spatial)
    return {m.name:m for m in (future, tcd, scd)}

def _provenance(value):
    """分别记录消费者源码与独立配置 SHA，不把 YAML 混入仅允许.py的源码字段。"""
    result = dict(value)
    result["source_files_sha256"] = dict(value["source_files_sha256"])
    for name in ("src/po_jepa/baselines.py", "src/po_jepa/runtime/comparison.py"):
        result["source_files_sha256"][name] = data.cache.file_sha(ROOT/name)
    result["f05_comparison_config_sha256"] = data.cache.file_sha(ROOT/"configs/train/comparison.yaml")
    return training._provenance(result)

def save_checkpoint(condition, path, model, optimizer, config, completed, sampling, provenance):
    """PO 沿共同保存器；Transformer 使用自身原生 schema，原子发布并拒覆盖。"""
    if condition in ADDON_CONDITIONS: return addon_conditions.save_checkpoint(condition, path, model, optimizer, config, completed, sampling, provenance)   # 07 §2.4
    if condition == PAINTER_ONLY: return painter_only_condition.save_checkpoint(path, model, optimizer, config, completed, sampling, provenance)   # AUDIT1 #7
    provenance = _provenance(provenance)
    if condition in ("po_jepa_full", "po_jepa_no_consistency"):
        return training.save_training_checkpoint(path, model=model, optimizer=optimizer, loss_config=config,
            condition="full" if condition == "po_jepa_full" else "no_consistency", completed_steps=completed,
            sampling_state=sampling, provenance=provenance)
    if is_ac(condition):
        from . import ac_training
        training._count(completed, "completed_steps")
        return ac_training.save_checkpoint(condition, path, model, optimizer, completed, sampling, provenance, model.ac_info)
    if condition != "matched_transformer":
        raise ValueError("only trainable registered conditions can checkpoint")
    parameters = _tf_optimizer(model, optimizer)
    training._count(completed, "completed_steps")
    path = Path(path)
    if path.exists(): raise FileExistsError(path)
    payload = dict(schema="F05_transformer_checkpoint_v1", config=asdict(model.spec),
        model_state=training._cpu_tree(dict(model.state_dict())), optimizer_state=training._cpu_tree(optimizer.state_dict()),
        optimizer_param_names=[n for n,_ in parameters], provenance=provenance,
        **({} if getattr(model, "scene_spec", None) is None else dict(scene=dict(model.scene_spec))),   # CTX：关时不写（以前的检查点键不变）
        completed_steps=completed, sampling_state=training._sampling(sampling), model_training=model.training,
        loss_config=training._loss_config(config, "no_consistency"), runtime=training._runtime(parameters[0][1].device),
        rng_state=training._rng_state(parameters[0][1].device))
    if payload["sampling_state"]["next_batch_index"] != completed:
        raise ValueError("checkpoint cursor must equal completed updates")
    training._check_model_state(payload["model_state"], model)
    training._check_optimizer_state(payload["optimizer_state"], optimizer, parameters)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="."+path.name, suffix=".partial", delete=False) as stream:
            temporary = Path(stream.name); torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
        return data.cache.file_sha(path)
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)

def load_transformer_checkpoint(path, expected_sha, model, optimizer, expected_provenance):
    """指定路径/摘要 weights_only 加载，先核原生状态合同再恢复。"""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("checkpoint SHA mismatch before loading")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    parameters = _tf_optimizer(model, optimizer)
    device = parameters[0][1].device
    if (payload["schema"] != "F05_transformer_checkpoint_v1" or payload["config"] != asdict(model.spec)
        or payload.get("scene") != getattr(model, "scene_spec", None)   # CTX：场景规格（帧数、时间开关）不同的检查点互相读不进来
        or not training._same_native(payload["provenance"], _provenance(expected_provenance))
        or payload["optimizer_param_names"] != [n for n,_ in parameters]
        or payload["runtime"] != training._runtime(device) or type(payload["model_training"]) is not bool):
        raise ValueError("Transformer checkpoint configuration/source/runtime mismatch")
    fixed = check.load_protocol()["loss"]
    expected_loss = replace(loss_config_from_protocol(fixed), time_weight=0., space_weight=0.)
    if payload["loss_config"] != training._loss_config(expected_loss, "no_consistency"):
        raise ValueError("Transformer checkpoint loss configuration mismatch")
    training._count(payload["completed_steps"], "completed_steps")
    training._check_model_state(payload["model_state"], model)
    training._check_optimizer_state(payload["optimizer_state"], optimizer, parameters)
    sampling = training._sampling(payload["sampling_state"])
    if sampling["next_batch_index"] != payload["completed_steps"]:
        raise ValueError("checkpoint cursor mismatch")
    legacy = training._check_rng(payload["rng_state"], device)
    model.load_state_dict(payload["model_state"], strict=True); optimizer.load_state_dict(payload["optimizer_state"])
    model.train(payload["model_training"])
    random.setstate(payload["rng_state"]["python"]); np.random.set_state(legacy)
    torch.set_rng_state(payload["rng_state"]["torch_cpu"])
    if device.type == "cuda": torch.cuda.set_rng_state(payload["rng_state"]["cuda"]["state"], device=device)
    return training.CheckpointProgress(payload["completed_steps"], sampling)

GRID_METRICS = {12: "future_jepa_distance_grid12", 8: "future_jepa_distance_grid8"}


@torch.no_grad()
def coarse_future(model, raw, controls, duration, grid, target, config):
    """v7.1：同一验证窗口在 12×12、8×8 上的直接预测误差（与 test 的 spatial_view 同一 R：起点和真实未来都用 R 粗化）。"""
    out = {}
    for size, name in GRID_METRICS.items():
        transfer = build_spatial_transfer(grid, target_height=size, target_width=size)
        coarse_z, coarse_kwargs = coarse_input(model, raw, transfer)   # SSTR2：dg 打开时 8×8 起点带块内一阶矩（12×12 没有）
        prediction = model(coarse_z, controls, duration, transfer.target, **coarse_kwargs)
        out[name] = jepa_distance(prediction, apply_spatial_transfer(target, transfer), config=config).per_sample.detach().cpu().double()
    return out


def validate_condition(model, features, output, device, config):
    """固定20×5×4 validation，三指标同窗；仅future均值用于选点，不读test。

    no-grad/eval下逐批释放图，复用范数，保存逐窗口值/来源与耗时。退出包括
    异常都恢复每个子模块原模式；已有参数/梯度身份检查不被TF适配削弱。
    """
    output.mkdir()
    queries = data.validation_queries()   # CTX：混合数据关时与原来逐项相同
    modes = {m:m.training for m in model.modules()}
    identity = check._parameter_identity(model)
    totals = dict(future_jepa_distance=0., tcd_frobenius=0., scd_frobenius=0.)
    if check.is_v7():   # v7.1：粗网格上的直接预测误差只记录、按网格拆开报，不参与选点
        totals.update({name: 0. for name in GRID_METRICS.values()})
    count = 0
    if device.type == "cuda": torch.cuda.synchronize(device)
    start_time = time.perf_counter()
    try:
        model.eval()
        with torch.no_grad():
            for offset in range(0,len(queries),4):
                rows = queries[offset:offset+4]
                windows = data.load_windows(features, rows, split="validation", device=str(device))
                for window in windows: data._window_boundary(window, windows[0])
                grid = windows[0].inputs.grid
                transfer = build_spatial_transfer(grid, target_height=8, target_width=8)
                metrics = evaluate_batch(model, cat_observations([w.inputs.raw_z for w in windows]),
                    data.stack_controls([w.inputs.controls for w in windows]),
                    torch.cat([w.inputs.duration for w in windows]), transfer,
                    torch.cat([w.target.raw_z for w in windows]), config)
                values = {name:m.values.detach().cpu().double() for name,m in metrics.items()}
                if check.is_v7():
                    values.update(coarse_future(model, cat_observations([w.inputs.raw_z for w in windows]),
                        data.stack_controls([w.inputs.controls for w in windows]),
                        torch.cat([w.inputs.duration for w in windows]), grid,
                        torch.cat([w.target.raw_z for w in windows]), config))
                if any(v.shape != (4,) for v in values.values()):
                    raise ValueError("four values per validation metric required")
                if any(not torch.isfinite(v).all() for v in values.values()):   # ACTS1-fix3: count and finiteness apart
                    raise ValueError("nonfinite validation metric values")
                for name in totals: totals[name] += values[name].sum().item()
                count += 4
                data.cache._write_json(output/f"{offset:04d}.json", dict(queries=[asdict(q) for q in rows],
                    source_rows=[data._row_record(w, getattr(q, "dataset", None)) for q, w in zip(rows, windows)], values={k:v.tolist() for k,v in values.items()}))
    finally:
        for module, mode in modes.items(): module.training = mode
    if device.type == "cuda": torch.cuda.synchronize(device)
    if count != len(queries) or check._parameter_identity(model) != identity:
        raise ValueError("validation count or unchanged parameter/gradient contract failed")
    means = {name:value/count for name,value in totals.items()}
    grid_means = {"16": means["future_jepa_distance"],
                  **{str(size): means[name] for size, name in GRID_METRICS.items() if name in means}}
    return dict(metric="future_jepa_distance", mean=means["future_jepa_distance"], means=means,
        grid_means=grid_means if len(grid_means) > 1 else None,
        windows=count, seconds=time.perf_counter()-start_time, modes_restored=True,
        selection_uses_only="future_jepa_distance mean", includes_loading_and_metric_logging=True)

def early_stopping_config():
    """v7 早停规则（configs/train/v7.yaml 的 early_stopping）；v6 协议没有这一项，返回 None（不早停）。"""
    value = check.load_protocol().get("early_stopping")
    if value is None:
        return None
    if (type(value) is not dict or set(value) != {"min_updates", "patience_validations"}
        or any(type(v) is not int or v <= 0 for v in value.values())):
        raise ValueError("early_stopping needs positive integer min_updates and patience_validations")
    return dict(value)


def checkpoint_retention_config():
    """v7 检查点保留规则；v6 返回 None（每个验证点的检查点都保留）。"""
    value = check.load_protocol().get("checkpoints")
    if value is None:
        return None
    if (type(value) is not dict or set(value) != {"keep_neighbors", "prune_conditions"}
        or type(value["keep_neighbors"]) is not int or value["keep_neighbors"] < 0
        or type(value["prune_conditions"]) is not list or not set(value["prune_conditions"]) <= set(V7_CONDITIONS)):
        raise ValueError("checkpoints needs a nonnegative integer keep_neighbors and registered prune_conditions")
    return dict(keep_neighbors=value["keep_neighbors"], prune_conditions=list(value["prune_conditions"]))


def best_validation(validations):
    """与 _selection 同一规则：均值最小，平局取最早（严格更小才换）。"""
    return min(validations, key=lambda r: (r["mean"], r["step"]))


def early_stop_decision(validations, budget, rule):
    """只看到目前为止的验证序列（纯函数，续训和汇总可复算）：最好点之后已有 patience 次验证没有刷新、
    且当前步数 ≥ min_updates、且预算还没用完时，返回 stop=True。rule=None 时永不早停。"""
    if not validations:
        raise ValueError("early stop decision needs at least one validation")
    last, best = validations[-1]["step"], best_validation(validations)
    since = sum(r["step"] > best["step"] for r in validations)
    stop = (rule is not None and last < budget and last >= rule["min_updates"]
            and since >= rule["patience_validations"])
    return dict(step=last, best_step=best["step"], validations_since_best=since, stop=stop)


def verify_stopping(validations, completed, budget, rule):
    """完成的训练只能是两种：跑满预算且之前没有任何验证点触发早停；或在恰好第一个触发早停的验证点停下。"""
    if not validations or validations[-1]["step"] != completed:
        raise ValueError("training must end on its last validation")
    for k in range(1, len(validations)):
        if early_stop_decision(validations[:k], budget, rule)["stop"]:
            raise ValueError("training continued past an early-stop point")
    final = early_stop_decision(validations, budget, rule)
    if completed != budget and not final["stop"]:
        raise ValueError("training ended before its budget without meeting the early-stop rule")
    return dict(rule=rule, budget=budget, completed_updates=completed, stopped_early=completed != budget,
                best_step=final["best_step"], validations_since_best=final["validations_since_best"])


def kept_checkpoint_steps(validations, retention, condition, final=True):
    """精简的条件：最好验证点前后各 keep_neighbors 个验证点，再加最近的验证点；retention=None 或不在 prune_conditions
    里时全部保留。

    final=True（训练已结束：跑满预算或早停）：最好点 ±k 加最近一个。
    final=False（训练还可能继续）：最好点 ±k 加最近 max(k, 1) 个。以后若出现新的最好点，它前面的 k 个邻居要么是以后的
    验证点，要么是现在最近的 k 个，所以这一步不会把以后要保留的检查点删掉（v7-P2-1：只留最近一个时，best 后移会发现
    前面的邻居早已删掉，续训按保留集逐个核 SHA 就失败）。训练结束时再压缩成 final 的保留集。"""
    steps = [r["step"] for r in validations]
    if retention is None or condition not in retention["prune_conditions"]:
        return set(steps)
    k, b = retention["keep_neighbors"], steps.index(best_validation(validations)["step"])
    recent = 1 if final else max(k, 1)
    return set(steps[max(0, b-k):b+k+1]) | set(steps[-recent:])


def selection_neighbors(validations, retention, width=2):
    """选中点前后各 keep_neighbors（默认 2）个验证点的数值，供核对选中点是不是孤立的单点低谷；不改选点。"""
    k = width if retention is None else retention["keep_neighbors"]
    steps = [r["step"] for r in validations]
    b = steps.index(best_validation(validations)["step"])
    return [dict(step=r["step"], mean=r["mean"], grid_means=r.get("grid_means"), selected=i == b)
            for i, r in enumerate(validations) if b-k <= i <= b+k]


def prune_checkpoints(output, validations, retention, condition, final=False):
    """删掉不在保留集里的检查点文件（选点记录 selection-*.json 和验证明细都不删）。训练中 final=False，
    训练结束写报告前 final=True（见 kept_checkpoint_steps）。"""
    keep = kept_checkpoint_steps(validations, retention, condition, final)
    for row in validations:
        path = Path(output)/row["checkpoint"]
        if row["step"] not in keep and path.exists():
            path.unlink()
    return sorted(keep)


def _validate_ac_spec(condition, model, registration):
    """TIERDW-fix1（Codex 2026-12-20 P2）：AC 类条件的实际规格必须等于预登记里登记的规格。参数量相同的两种注意力划分（例如 1m DINO-WM
    4 头 × 30 维和 6 头 × 20 维）是不同的模型，只核参数量放得过去。核三处：ac_baselines 里的规格；档位下按档放大的 jepa_wm_small、
    dino_wm_small 另核 *_wm_scale.selected 和选中的参数；DINO-WM、JEPA-WM 的 wm_parameter_match 按登记的 PO 参数重算后要一致。"""
    from po_jepa import ac_baseline
    actual = ac_baseline.spec_snapshot(model.spec)
    if registration["ac_baselines"][condition]["spec"] != actual:
        raise ValueError(f"actual {condition} spec differs from the preregistered spec (ac_baselines)")
    scale_key = {"jepa_wm_small": "jepa_wm_scale", "dino_wm_small": "dino_wm_scale"}.get(condition)
    chosen = None if scale_key is None else registration.get(scale_key)
    if chosen is not None and (chosen["selected"] != actual or chosen["transformer_parameters"] != registration["ac_parameters"][condition]):
        raise ValueError(f"actual {condition} spec differs from the preregistered tier selection ({scale_key})")
    if condition in ac_baseline.WM_CONDITIONS:
        recomputed = parameter_match(registration["parameter_match"]["po_parameters"], registration["ac_parameters"][condition])
        if registration["wm_parameter_match"][condition] != recomputed:
            raise ValueError(f"preregistered wm_parameter_match for {condition} does not follow from the registered counts")


def _validate_registration(condition, model, sequence, registration):
    """先核实际模型计数、封存查询/源码/配置；容量不匹配或身份过时则不创建运行目录。"""
    if condition in ADDON_CONDITIONS: return addon_conditions.validate_registration(condition, model, sequence, registration)   # 07 §2.4
    if condition == PAINTER_ONLY: return painter_only_condition.validate_registration(model, sequence, registration)   # AUDIT1 #7
    if condition not in V7_CONDITIONS or not sequence or any(not rows for rows in sequence):
        raise ValueError("registered trainable condition and nonempty sequence required")
    if is_ac(condition):
        expected = registration["ac_parameters"][condition]
        if parameter_counts(model)["total"] != expected:
            raise ValueError("actual AC model count differs from preregistration")
        if check.is_v7():
            _validate_ac_spec(condition, model, registration)   # TIERDW-fix1（Codex P2）：参数相同不等于同一个模型，规格也要核
        if (sequence_sha(sequence) != registration["query_sequence_sha256"]
            or registration["consumer_sha256"] != consumer_sources()):
            raise ValueError("shared queries/consumer source differs")
        return
    match = registration["parameter_match"]
    if not parameter_match(match["po_parameters"], match["transformer_parameters"])["matched"]:
        # INV：读入读出互逆取法 a 少了自由读出 G（PO-JEPA 约少 9 万参数），预登记的 Transformer 候选都配不上，会停在这里
        raise ValueError(f"capacity matching failed; fixed 1% unchanged (PO-JEPA {match['po_parameters']}, "
                         f"Transformer {match['transformer_parameters']}; PO_JEPA_READOUT_INVERSE=a has no matched baseline, "
                         "see docs/segments/INV.md)")
    expected = match["transformer_parameters" if condition == "matched_transformer" else "po_parameters"]
    if parameter_counts(model)["total"] != expected:
        raise ValueError("actual condition model count differs from preregistration")
    if (sequence_sha(sequence) != registration["query_sequence_sha256"]
        or registration["consumer_sha256"] != consumer_sources()
        or registration["comparison_config_sha256"] != data.cache.file_sha(ROOT/"configs/train/comparison.yaml")):
        raise ValueError("shared queries/config/consumer source differs")

STABILITY_POWER_ITERATIONS = 150    # STAB/BE：雅可比最大奇异值（jacobian_gain、潜在增益）的 Golub-Kahan-Lanczos 步数上限（每步 1 个 jvp + 1 个 vjp）
# BE（稳定化线程、设计线程 2026-11-30 的核对）：残差读出下雅可比是“单位阵 + 低秩”，最大奇异值和后面几个挨得很近
# （训练后的 BE 小模型：1.0554、1.0396、1.0342）。幂迭代在这种谱上前 20 次几乎不动，按容差判收敛会在第 10 次停在 0.9885，
# 40 次还低 2%，要 80 次以上。所以雅可比一律用带完全重正交的 Golub-Kahan-Lanczos 双对角化（Krylov 子空间里取最优，
# 收敛速度看奇异值间隔的平方根而不是间隔本身）：至少 STABILITY_LANCZOS_MIN_STEPS 步，满足下面任一条就停，至多 iterations 步：
#   residual：最大 Ritz 值的残差 β_k|p_k| ≤ STABILITY_LANCZOS_TOLERANCE·σ；
#   plateau：最大 Ritz 值在最近 STABILITY_LANCZOS_PLATEAU_WINDOW 步里的相对增量 ≤ STABILITY_LANCZOS_PLATEAU（最大奇异值附近一整簇
#   挨得很近时残差下降很慢，Ritz 值本身早就稳了；30 倍放大的压力用例上 150 步的值和 300 步的只差 2e-5）。
# 记前三个 Ritz 值、步数、乘积次数、残差、停的原因（residual / plateau / subspace / limit）和是否收敛（前三种算收敛）。
# 读数是下界（Ritz 值单调不减、不超过真值），残差给出“离某个真奇异值多远”。
STABILITY_LANCZOS_MIN_STEPS = 20
STABILITY_LANCZOS_TOLERANCE = 1e-4
STABILITY_LANCZOS_PLATEAU = 1e-6
STABILITY_LANCZOS_PLATEAU_WINDOW = 10
STABILITY_LANCZOS_REPORTED = 3      # 记前几个 Ritz 值
# power_gain（有限步长差商）还是幂迭代：差商有 float32 噪声，不适合 Lanczos 的递推；它本来也只是参考读数
STABILITY_FD_ITERATIONS = 20        # power_gain 的次数上限，按 _Convergence 提前停
STABILITY_MIN_ITERATIONS = 10
STABILITY_TOLERANCE = 1e-3
STABILITY_PATIENCE = 3
STABILITY_RELATIVE_STEP = 1e-3      # 中心差分步长：相对于去均值后的输入范数

def bounded_expansion_on(model) -> bool:
    """BE：这个模型开了限放大结构（只有 PO-JEPA 类模型有这一项）。"""
    return isinstance(model, POJEPA) and model.dynamics.config.bounded_expansion != "off"

class _Convergence:
    """power_gain 的停止规则：至少 STABILITY_MIN_ITERATIONS 次，逐样本相对变化连续 STABILITY_PATIENCE 次小于 STABILITY_TOLERANCE 就停。"""

    def __init__(self, iterations: int) -> None:
        if type(iterations) is not int or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        self.iterations, self.minimum = iterations, min(STABILITY_MIN_ITERATIONS, iterations)
        self.previous, self.stable, self.count = None, 0, 0

    def update(self, gain: Tensor) -> bool:
        """记下这一次的逐样本估计，返回要不要停。"""
        self.count += 1
        if self.previous is not None:
            change = ((gain-self.previous).abs()/gain.abs().clamp_min(1e-30)).max().item()
            self.stable = self.stable+1 if change < STABILITY_TOLERANCE else 0
        self.previous = gain
        return self.count >= self.iterations or (self.count >= self.minimum and self.stable >= STABILITY_PATIENCE)

    def details(self) -> dict:
        return dict(iterations=self.count, converged=self.stable >= STABILITY_PATIENCE)

def _spectral_norm(weight) -> float:
    return torch.linalg.matrix_norm(weight.detach().to(device="cpu", dtype=torch.float64), 2).item()

def _keep_scene(raw):
    """CTX1-fix1：返回把 raw 上的场景观测（scene_context.SceneObservation，上下文帧、起点时刻）重新挂到扰动后输入上的函数；
    raw 不带观测（CTX 关）时原样返回。稳定性观测里的扰动输入都是新张量，不挂就被场景上下文拒绝。"""
    from po_jepa.scene_context import attach, observation
    value = observation(raw)
    return (lambda point: point) if value is None else (lambda point: attach(point, value))

@contextmanager
def _fixed_scene(model, schedule):
    """CTX1-fix1 复审 P2：在这个 with 块里模型的前向一律用给定的调制日程（ξ、起点时间），不从输入重新推断；退出时恢复。
    schedule 为 None（场景上下文关）时什么都不换。只给稳定性诊断用。"""
    if schedule is None:
        yield
        return
    model.scene_schedule = lambda raw_z, operator: schedule
    try:
        yield
    finally:
        del model.scene_schedule

def power_gain(model, raw, controls, duration, grid, *, iterations=STABILITY_FD_ITERATIONS, details=None):
    """稳定性观测（BE）：逐样本量一次完整 Phi_tau 在指定有限步长 h 下的最大中心差商
    max_i |Phi(Z + h d_i) - Phi(Z - h d_i)| / (2h)（|d_i| = 1，整个场的 2-范数）。

    差商包含一切前向路径（停了梯度的图谱也在内）。下一个方向取 J^T(差商)（自动微分的 vjp，只用来找方向；
    停梯度的路径不在里面），也就是近似对 J^T J 做幂迭代，J 非正规时也朝最大奇异方向走；vjp 为零时退回差商的方向。
    返回各次迭代量到的最大差商。它是连接两个扰动端点的那条线段上 Lipschitz 常数的下界；它**不是**起点雅可比最大奇异值的
    下界：步长不为零，差商可以比起点的 |J d| 小（注意力很尖时差分饱和，回传检查点上小 3–10 倍），也可以大（x^3 在 0 点
    雅可比为 0，差商为 h^2）。不是上界、不是证书。要起点的雅可比用 jacobian_gain。
    只读：不动参数和 .grad（autograd.grad 只对输入求导），初始方向用独立的 CPU 生成器（不动全局随机数）。返回 CPU float64 [B]。
    步长 = 1e-3·max(去均值输入的范数, 1e-3·输入范数, 1e-6)；扰动在 float32 里分辨不出来时报错（不把 0 当成“强收缩”报出去）。
    iterations 是次数上限，按 _Convergence 的规则提前停；details（dict）给出时写进实际次数和是否收敛。"""
    generator = torch.Generator(device="cpu").manual_seed(0)
    stop = _Convergence(iterations)
    direction = torch.randn(raw.shape, generator=generator, dtype=torch.float32).to(raw.device)
    norm = lambda value: value.flatten(1).norm(dim=1)[:, None, None]
    unit = lambda value: value/norm(value).clamp_min(1e-30)
    direction = unit(direction)
    step = STABILITY_RELATIVE_STEP*torch.maximum(norm(raw-raw.mean(dim=(1, 2), keepdim=True)), 1e-3*norm(raw)).clamp_min(1e-6)
    best = torch.zeros(raw.shape[0], dtype=torch.float64)
    keep = _keep_scene(raw)
    for index in range(iterations):
        plus, minus = keep(raw+step*direction), keep(raw-step*direction)
        if (plus == minus).flatten(1).all(dim=1).any():
            raise ValueError("power-iteration perturbation is below float32 resolution")
        with torch.no_grad():
            difference = (model(plus, controls, duration, grid)-model(minus, controls, duration, grid))/(2*step)
        gain = difference.flatten(1).norm(dim=1).detach().to(device="cpu", dtype=torch.float64)
        if not torch.isfinite(gain).all():
            raise ValueError("nonfinite power-iteration gain")
        best = torch.maximum(best, gain)
        if stop.update(gain):
            break
        with torch.enable_grad():
            point = raw.detach().clone().requires_grad_(True)
            pulled, = torch.autograd.grad(model(keep(point), controls, duration, grid), point, grad_outputs=unit(difference).detach())
        pulled = pulled.detach()
        direction = torch.where(norm(pulled) > 0, unit(pulled), unit(difference))
    if details is not None:
        details.update(stop.details())
    return best

def jacobian_gain(model, raw, controls, duration, grid, *, iterations=STABILITY_POWER_ITERATIONS, details=None):
    """稳定性观测（BE）：逐样本量一次完整 Phi_tau 的自动微分雅可比 J = dPhi/dZ 的最大奇异值的下界，CPU float64 [B]。

    用 Golub-Kahan-Lanczos 双对角化（_jacobian_lanczos）：J v 用 torch.autograd.functional.jvp（两次反向的写法），Jᵀ u 用 vjp。
    这是梯度看到的放大：无穷小扰动，top-r 的选择当常数，停了梯度的图谱不在内；训练里各段梯度连乘的就是这个 J。
    和 power_gain 的区别：power_gain 是有限步长（输入起伏的千分之一）的差分，含停梯度的路径；注意力很尖时差分会饱和，
    明显小于这个数（2026-11-30 在回传的发散前检查点上实测小 3–10 倍）。这个数是起点雅可比最大奇异值的下界（Ritz 值不超过
    真值）；power_gain 是有限步长的差商，和这个数谁大谁小没有保证。都不是上界、不是证书。
    只读：不动参数和 .grad（只对输入求导），初始方向用独立的 CPU 生成器（不动全局随机数）。
    iterations 是步数上限；details（dict）给出时写进步数、乘积次数、是否收敛、残差和前三个 Ritz 值。"""
    keep = _keep_scene(raw)
    function = lambda point: model(keep(point), controls, duration, grid)
    return _jacobian_lanczos(function, raw, iterations, details)[0]

def _jacobian_lanczos(function, base, iterations, details=None):
    """PAINT1-fix1（Codex P2）：整段在 SDPA 的 MATH 后端下跑。jvp 是两次反向的写法，要对注意力的反向再求导；画图部分的
    Transformer 默认走融合注意力（CPU flash、GPU flash/高效），这些后端的反向没有二阶导，会报 derivative not implemented。
    MATH 后端由普通算子拼成，可以任意阶求导；sdpa_kernel 退出时恢复原设置，训练和评测的注意力路径不受影响。"""
    with sdpa_kernel(SDPBackend.MATH):
        return _jacobian_lanczos_body(function, base, iterations, details)

def _jacobian_lanczos_body(function, base, iterations, details=None):
    """对 J = d function/d base（逐样本，batch 在第 0 维，各样本互不相干）做带完全重正交的 Golub-Kahan-Lanczos 双对角化。

    递推：v_1 随机单位；α_1 u_1 = J v_1；β_k v_{k+1} = Jᵀ u_k − α_k v_k；α_{k+1} u_{k+1} = J v_{k+1} − β_k u_k，
    每个新向量对已有基做两遍 Gram-Schmidt（float64）。于是 J V_k = U_k B_k（B_k 上双对角，对角 α、上对角 β），
    B_k = P Σ Qᵀ 的最大奇异值 σ̂ 是 J 最大奇异值的下界，右 Ritz 向量 y = V_k q 满足 J y = σ̂ x，|Jᵀ x − σ̂ y| = β_k|p_k|（残差）。
    某个 α 或 β 掉到 0（找到不变子空间）时换一个和已有基正交的随机向量接着走，对应的 B 元素记 0，递推照样成立。
    停：至少 STABILITY_LANCZOS_MIN_STEPS 步（不超过上限）后，所有样本的残差 ≤ STABILITY_LANCZOS_TOLERANCE·σ̂（residual），或所有
    样本的 σ̂ 在最近 STABILITY_LANCZOS_PLATEAU_WINDOW 步里相对增量 ≤ STABILITY_LANCZOS_PLATEAU（plateau）；至多 iterations 步（limit）。
    返回 (σ̂ 的 CPU float64 [B], 对应的单位右 Ritz 向量 y，和 base 同形状同 dtype)。"""
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    generator = torch.Generator(device="cpu").manual_seed(0)
    base = base.detach()
    batch, shape, dtype = base.shape[0], base.shape, base.dtype
    size = base[0].numel()
    def random(count=1):
        return torch.randn((batch, size), generator=generator, dtype=torch.float64).to(base.device)
    def orthogonalize(vector, basis):
        if basis:
            stack = torch.stack(basis, dim=1)                                   # [B, k, n]
            for _ in range(2):
                vector = vector-torch.einsum("bk,bkn->bn", torch.einsum("bkn,bn->bk", stack, vector), stack)
        return vector
    def normalize(vector, basis, scale):
        """单位化；范数相对 scale 掉到 float32 分辨率以下的样本换成和 basis 正交的随机单位向量，系数记 0。"""
        length = vector.norm(dim=1)
        broken = length <= 1e-6*scale.clamp_min(1e-30)
        if broken.any():
            fresh = orthogonalize(random(), basis)
            fresh = fresh/fresh.norm(dim=1, keepdim=True).clamp_min(1e-300)
            vector = torch.where(broken[:, None], fresh, vector/length.clamp_min(1e-300)[:, None])
            length = torch.where(broken, torch.zeros_like(length), length)
        else:
            vector = vector/length[:, None]
        return vector, length
    def push(vector):    # J v
        _, out = torch.autograd.functional.jvp(function, base, vector.to(dtype).reshape(shape))
        return out.detach().reshape(batch, -1).to(torch.float64)
    def pull(vector, out_shape):    # Jᵀ u
        point = base.clone().requires_grad_(True)
        result, = torch.autograd.grad(function(point), point, grad_outputs=vector.to(dtype).reshape(out_shape))
        return result.detach().reshape(batch, -1).to(torch.float64)
    products = 0
    right, left, alphas, betas = [], [], [], []
    with torch.enable_grad():
        v = random()
        v = v/v.norm(dim=1, keepdim=True)
        right.append(v)
        _, first = torch.autograd.functional.jvp(function, base, v.to(dtype).reshape(shape))
        out_shape = first.shape
        p = first.detach().reshape(batch, -1).to(torch.float64)
        products += 1
        if not torch.isfinite(p).all():
            raise ValueError("nonfinite Jacobian product")
        scale = p.norm(dim=1)
        u, alpha = normalize(orthogonalize(p, left), left, scale)
        left.append(u); alphas.append(alpha)
        steps, top, residual, values, vector, history, reason = 0, None, None, None, None, [], "limit"
        while True:
            steps += 1
            k = len(alphas)
            bidiagonal = torch.zeros((batch, k, k), dtype=torch.float64, device="cpu")
            index = torch.arange(k)
            bidiagonal[:, index, index] = torch.stack(alphas, dim=1).cpu()
            if k > 1:
                bidiagonal[:, index[:-1], index[1:]] = torch.stack(betas, dim=1).cpu()
            P, sigma, Qh = torch.linalg.svd(bidiagonal)
            # 再走一步 Jᵀ u_k 得到 β_k，算残差 β_k|p_k|
            q = pull(left[-1], out_shape)-alphas[-1][:, None]*right[-1]
            products += 1
            if not torch.isfinite(q).all():
                raise ValueError("nonfinite Jacobian product")
            scale = torch.maximum(scale, sigma[:, 0].to(q.device))
            v, beta = normalize(orthogonalize(q, right), right, scale)
            top = sigma[:, 0]
            residual = beta.cpu()*P[:, -1, 0].abs()
            values = sigma[:, :STABILITY_LANCZOS_REPORTED]
            vector = torch.einsum("bk,bkn->bn", Qh[:, 0, :].to(v.device), torch.stack(right, dim=1))
            history.append(top)
            ready = steps >= min(STABILITY_LANCZOS_MIN_STEPS, iterations)
            if bool((residual <= STABILITY_LANCZOS_TOLERANCE*top.clamp_min(1e-30)).all()):
                reason = "residual"
            elif len(history) > STABILITY_LANCZOS_PLATEAU_WINDOW and bool(
                    ((top-history[-1-STABILITY_LANCZOS_PLATEAU_WINDOW])/top.clamp_min(1e-30) <= STABILITY_LANCZOS_PLATEAU).all()):
                reason = "plateau"
            else:
                reason = "limit"
            if ready and reason != "limit":
                break
            if len(right) >= size:   # 子空间已满：B 的奇异值就是 J 的
                reason = "subspace"
                break
            if steps >= iterations:
                reason = "limit"
                break
            right.append(v); betas.append(beta)
            p = push(v)-beta[:, None]*left[-1]
            products += 1
            if not torch.isfinite(p).all():
                raise ValueError("nonfinite Jacobian product")
            u, alpha = normalize(orthogonalize(p, left), left, scale)
            left.append(u); alphas.append(alpha)
    vector = vector/vector.norm(dim=1, keepdim=True).clamp_min(1e-300)
    if details is not None:
        details.update(iterations=steps, products=products, converged=reason != "limit", stop_reason=reason,
                       method="golub_kahan_lanczos",
                       relative_residual=(residual/top.clamp_min(1e-30)).tolist(), top_singular_values=values.tolist())
    return top.clone(), vector.to(dtype).reshape(shape)

def attention_operator_norm(model, raw, grid):
    """稳定性观测（BE）：起点状态（Y_0 = X）上 F 的注意力矩阵 P（[N,N]，每行 top-r 个非负权重、和为 1）的谱范数，CPU float64 [B]。

    冻结注意力时值支路在整个场的 2-范数下的增益是 c·||P||_2；行和为 1 只保证“逐 token 最大范数”下不放大，||P||_2 可以到
    sqrt(N/r) 甚至 sqrt(N)（dynamics.py 模块说明）。只在起点量一次，积分途中注意力会变。只读、无梯度。"""
    dynamics = model.dynamics
    with torch.no_grad():
        query = model.prepare_query(raw, grid)
        action = torch.zeros((raw.shape[0], dynamics.config.action_dim), dtype=torch.float32, device=raw.device)
        attention = dynamics.nonlinear(query.initial_coefficients, action, query.dynamics).attention   # 注意力分数不读动作
        index, weights = attention.neighbor_index.to("cpu"), attention.weights.detach().to(device="cpu", dtype=torch.float64)
        dense = torch.zeros((weights.shape[0], weights.shape[1], weights.shape[1]), dtype=torch.float64)
        dense.scatter_add_(2, index, weights)
        return torch.linalg.matrix_norm(dense, 2)

def stability_snapshot(model, features, device):
    """BE（原 STAB 的写法）：验证点上的只读观测，不参与选点，不改参数、梯度、模式和全局随机数；写进 validations/<步>/stability.json。

    内容：F 里读状态的五个映射（token_q、token_k、token_v、残差第一层读状态的 2d 列、残差第二层）的谱范数 sigma（参数本身，
    不是 BE 上限后的）；P_in、P_out、动作驱动两层的谱范数；第一批验证窗口（同一条轨迹、起点 0、时长 1/2/4/8）上的 gamma、
    |omega| 统计、起点注意力矩阵的谱范数 ||P||_2 和每个时长的 Phi 放大倍数。放大倍数记两个，都不是上界：power_gain（指定有限
    步长下量到的最大中心差商，步长记在 power_gain_relative_step）和 jacobian_gain（自动微分雅可比最大奇异值的下界估计，梯度
    看到的放大）。观测本身出错（例如模型已经跑飞）只记 error / power_gain_error / jacobian_gain_error，不让训练因为观测而失败。
    CLEAN（2026-12-14）：STAB（谱范数上限、阻尼下限）已删；spectral_cap、damping_floor 两个键照写 0.0，文件格式和以前相同。"""
    dynamics = model.dynamics
    started = time.perf_counter()
    record = dict(schema="stability_snapshot_v1", spectral_cap=0.0, damping_floor=0.0)
    modes = {m: m.training for m in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            d = dynamics.config.dynamic_dim
            maps = (("token_q", dynamics.token_q.weight), ("token_k", dynamics.token_k.weight), ("token_v", dynamics.token_v.weight),
                    (f"token_residual_net.0[:, :{2*d}]", dynamics.token_residual_net[0].weight[:, :2*d]),
                    ("token_residual_net.2", dynamics.token_residual_net[2].weight))
            record.update(maps=[name for name, _ in maps], sigma=[_spectral_norm(w) for _, w in maps])
            record["unconstrained_sigma"] = {name: _spectral_norm(layer.weight) for name, layer in (
                ("p_in", model.p_in), ("p_out", model.p_out), ("token_b_net.0", dynamics.token_b_net[0]),
                ("token_b_net.2", dynamics.token_b_net[2])) if isinstance(layer, (torch.nn.Linear, InverseReadIn, InverseReadOut))}
            rows = [data.WindowQuery(data.datasets.validation_ids()[0], 0, duration) for duration in (1., 2., 4., 8.)]
            windows = data.load_windows(features, rows, split="validation", device=str(device))
            raw = cat_observations([w.inputs.raw_z for w in windows])
            controls = data.stack_controls([w.inputs.controls for w in windows])
            duration = torch.cat([w.inputs.duration for w in windows])
            grid = windows[0].inputs.grid
            coefficients = model.prepare_query(raw, grid).dynamics.coefficients
            gamma, omega = coefficients.gamma.detach().cpu().double(), coefficients.omega.detach().cpu().double()
            attention = attention_operator_norm(model, raw, grid)
            record.update(queries=[asdict(q) for q in rows],
                          gamma=dict(min=gamma.min().item(), median=gamma.median().item(), max=gamma.max().item()),
                          omega_abs_max=omega.abs().max().item(),
                          attention_operator_norm=dict(min=attention.min().item(), median=attention.median().item(),
                                                       max=attention.max().item()))
            try:
                details = {}
                record.update(power_gain=power_gain(model, raw, controls, duration, grid, details=details).tolist(),
                              power_gain_iterations=details["iterations"], power_gain_converged=details["converged"],
                              power_gain_relative_step=STABILITY_RELATIVE_STEP)
            except Exception as error:   # 放大倍数量不出来：其余观测照记
                record["power_gain_error"] = f"{type(error).__name__}: {error}"
            try:
                details = {}
                record["jacobian_gain"] = jacobian_gain(model, raw, controls, duration, grid, details=details).tolist()
                record.update(jacobian_gain_iterations=details["iterations"], jacobian_gain_products=details["products"],
                              jacobian_gain_converged=details["converged"], jacobian_gain_stop_reason=details["stop_reason"],
                              jacobian_gain_method=details["method"],
                              jacobian_gain_relative_residual=details["relative_residual"],
                              jacobian_gain_top_singular_values=details["top_singular_values"])
            except Exception as error:   # 两个放大倍数各记各的：一个量不出来不挡另一个
                record["jacobian_gain_error"] = f"{type(error).__name__}: {error}"
            if bounded_expansion_on(model):   # BE：三种增益分开记（设计文档 §6、§7 第 9 条）
                record["bounded_expansion"] = bounded_expansion_snapshot(model, raw, controls, duration, grid)
    except Exception as error:   # 只读观测：出错记下来，训练照常
        record["error"] = f"{type(error).__name__}: {error}"
    finally:
        for module, mode in modes.items(): module.training = mode
    record["seconds"] = time.perf_counter()-started
    _drop_nonfinite(record)
    return record

BE_FD_RELATIVE_STEP = 1e-2         # BE：完整映射有限差分的相对步长（设计文档 §7 第 9 条）
BE_GRAPH_DIRECTIONS = 3             # BE：图谱单独一项量几个读入行空间正交补里的随机方向
BE_FLAG_GRAPH = 0.1                 # BE：图谱单独一项超过扰动的 10% 就标记（设计文档 §6）
BE_BOUND_SLACK = 1e-3               # BE：潜在增益超过 e^{L_tot τ}·(1 + 这个数) 就标记（按命题不该发生，先当实现或量法的错误查）

def latent_flow(model, raw, controls, duration, grid):
    """BE：图谱固定（取自 raw 的那一次重建）时的潜在映射 X ↦ Y_τ，以及起点 X。命题 1、2 限的就是它的雅可比（量法 (1)）。"""
    query = model.prepare_query(raw, grid)
    spectrum, dynamics = query.spectrum, model.dynamics
    complement = query.initial_coefficients.shape[1] > spectrum.basis.shape[2]
    # CTX1-fix1（Codex P2-5）：场景上下文开着时用主预测同一份调制日程（ξ 从 raw 推断一次、和图谱一样固定），关时不传、调用和以前相同
    scene = {} if getattr(query.dynamics, "scene", None) is None else dict(scene=query.dynamics.scene)
    def flow(x):
        from po_jepa.spectral import modal_analysis, modal_synthesis
        initial = modal_analysis(x, spectrum.basis, model.dynamic_dim)
        if complement:
            initial = torch.cat((initial, x-modal_synthesis(initial, spectrum.basis, model.dynamic_dim)), dim=1)
            # METHOD 开关四：和主预测同一个 λ_{K+1}（开关关着时 None，调用和以前相同）
            context = dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, grid.coords, spectrum.complement_eigenvalue,
                                               model.cutoff_eigenvalue(spectrum), **scene)
        else:
            context = dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, grid.coords, **scene)
        final = dynamics.integrate_segments(initial, controls, context, duration=duration, config=model.integrator).final
        return model.synthesize(final, query)
    return flow, query.projected.detach()

def _nonfinite(value) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return any(_nonfinite(item) for item in value)
    return False

def _drop_nonfinite(record: dict) -> None:
    """BE-fix1（Codex BEcode1 P2）：stability.json 用 allow_nan=False 写，任何 NaN/inf 都会让写盘报错、训练停下。观测里出现的
    非有限值逐键换成 <键>_error（嵌套的 dict 逐层处理），观测照记、训练照常。"""
    for key in list(record):
        value = record[key]
        if isinstance(value, dict):
            _drop_nonfinite(value)
        elif _nonfinite(value):
            del record[key]
            record[key+"_error"] = f"nonfinite value {value!r:.200} (not measurable)"

def frozen_routing(model, flow, x):
    """BE-fix1（Codex BEcode1 P1）：连接固定在参考轨迹上的潜在映射。

    先无梯度跑一次 flow(x)，依次记下每次 F 的连接（top-r 下标、行权重、列和、列归一后的 w̃，dynamics.bounded_routing 的 record）；
    返回的函数每次调用都按同样的顺序把连接换成记下的常数（replay），所以它的雅可比不含 dW̃/dY、dW̃/dX，命题 1、2 的
    “连接固定”前提成立。position 的连接本来就和输入无关，replay 前后相同；content 只有这样才能和 e^{L_tot τ} 比。
    每次调用前后都核对用掉的条数和记下的一样（积分调度只看时长，和输入无关）。"""
    dynamics = model.dynamics
    tape = dict(mode="record", entries=[], position=0)
    dynamics._routing_tape = tape
    try:
        with torch.no_grad():
            flow(x)
    finally:
        del dynamics._routing_tape
    tape["mode"] = "replay"
    def frozen(point):
        tape["position"] = 0
        dynamics._routing_tape = tape
        try:
            result = flow(point)
        finally:
            del dynamics._routing_tape
        if tape["position"] != len(tape["entries"]):
            raise ValueError("frozen routing: fewer right-hand-side evaluations than recorded")
        return result
    return frozen, len(tape["entries"])

def bounded_expansion_snapshot(model, raw, controls, duration, grid) -> dict:
    """BE：stability.json 里的 bounded_expansion 一节（只读；各项出错各记各的，不让训练失败）。

    - 结构：γ₀、θ、（β）、L、c_B 和 |a|_max、L_tot、各时长的界 e^{L_tot τ}；被限矩阵上限前的 σ 和上限；不参与计算的参数（BE：Q、K；
      两者：条件网络读 g 的 64 列）；起点（Y_0 = X）上的连接：最大列和、每行最大权重的均值和最大值、列归一后 W̃ 的谱范数。
    - (i) 潜在增益：图谱固定、连接也固定在参考轨迹上（frozen_routing）时 X ↦ Y_τ 的自动微分雅可比最大奇异值（潜在坐标里
      Golub-Kahan-Lanczos，不经原始空间往返；记前三个 Ritz 值、乘积次数、残差），对 e^{L_tot τ}；超过 e^{L_tot τ}·(1 + 1e-3) 记
      latent_bound_exceeded（按命题不该发生）。content 另记连接随状态变的 latent_gain_content_feedback（含 dW̃/dY、dW̃/dX，
      没有理论界，只记录；Codex BEcode1 的反例里固定连接 1.449、随状态变 2.327，界 1.568）。
    - (ii) 原始空间：同一节外的 jacobian_gain；这里记 κ(S)、‖G‖、‖(I − UUᵀ)G‖ 和推论 1 的界 max(1, ρ) + ‖(I − UUᵀ)G‖(1 + ρ)，
      ρ = κ(S)·e^{L_tot τ}。
    - (iii) 完整映射（图谱随输入重建）的有限差分，相对步长 1e-2：沿 (i) 的最大方向 v 扰动原始输入 z ± h·W_out v（读入后 X ± h v），
      在潜在坐标里量 |P_in Φ(z+) − P_in Φ(z−)|/(2h|v|)（互逆下 P_in Φ(z) = Y_τ）；读入行空间正交补里的随机方向 d（|d| = 1e-2|z|，
      读入后的 X 不变）上 |Φ(z + d) − Φ(z) − d|/|d|，只来自图谱，超过 10% 记 graph_flagged。都没有理论界，只记录。
    PAINT（画图部分，model.py 模块说明）：BE 固定带画图部分、没有 G。画图部分读原始 Z，d 也会经它改输出，所以“只来自图谱”的那一项
      改成只量读入行空间里的响应 |UUᵀ(Φ(z + d) − Φ(z))|/|d|（画图部分只写 Π 方向，这个分量只能来自图谱；不带画图部分时它就是
      以前的 |Φ(z + d) − Φ(z) − d|，因为那时响应只在 W_out 的列空间里、而 UUᵀd = 0 且 G = 0 时 W_out 的列空间就是 U 的）；Π 方向里
      超出 (1 − ρ_e)d 的部分记 painter_response（画图部分对读入看不见的扰动的响应，没有界，只记录）。推论 1 的界不含画图部分，
      带画图部分时不记 corollary1_bound，改记两个门 ρ_p、ρ_e 在各时长的值。
      和历史结果比（PAINT1-fix1，Codex 第 6 条）：画图部分之前的 BE-b 建了零初始化的 G，训练后 G ≠ 0 时旧的
      |Φ(z + d) − Φ(z) − d| 含 W_out 里 G 方向的响应，和这里只量 UUᵀ 分量的 graph_response 不等同；只在 G = 0 的前提下可以直接对照。
      painter_response 在精确算术下等于 ρ_p|Π(D(z + d) − D(z))|/|d|，含 d 经潜在状态间接进入画图部分的响应，不是固定潜在输入后对 Z 的直接敏感度。
    CTX（场景上下文，CTX1-fix1 复审 P2）：扰动后的输入重新挂上同一份场景观测（_keep_scene）。ξ 由起点帧推断，读入看不见的 d 也会经
      SceneEncoder 改 ξ，所以 graph_response（及 graph_flagged、painter_response）在开上下文时固定 ξ 和起点时间（用 z 上推断的那一份
      日程，_fixed_scene），只让图谱重建，才仍是“只来自图谱”；ξ 随 z + d 重新推断的同一量另记 scene_graph_response（图谱加场景推断
      的反馈，没有界，只记录）。(iii) 的潜在有限差分 latent_fd_gain 是完整映射，开上下文时含 ξ 的重新推断（latent_fd_scene 记明）。
      只开时间输入时没有 ξ，起点时间固定，两者相同，不另记。关时这些键都没有，输出和以前相同。"""
    dynamics, config = model.dynamics, model.dynamics.config
    started = time.perf_counter()
    record = dict(schema="bounded_expansion_snapshot_v1", structure=config.bounded_expansion,
                  expansion_budget=config.expansion_budget, action_path_budget=config.action_path_budget,
                  action_norm_bound=config.action_norm_bound,
                  action_lipschitz=config.action_path_budget/config.action_norm_bound,
                  expansion_rate=dynamics.expansion_rate, durations=duration.tolist())
    rate = dynamics.expansion_rate
    bound = [math.exp(rate*float(t)) for t in duration.tolist()]
    record["latent_bound"] = bound
    def attempt(name, measure):
        try:
            measure()
        except Exception as error:
            record[name+"_error"] = f"{type(error).__name__}: {error}"
    def structure():
        from po_jepa.dynamics import BOUNDED_CONTENT_MAPS, bounded_map_names
        with torch.no_grad():
            weights = dynamics.bounded_weights()
            record.update(gamma0=weights.gamma0.item(), theta=weights.theta.item(),
                          beta=None if weights.beta is None else weights.beta.item(),
                          maps=list(bounded_map_names(model.dynamics.config.dynamic_dim, model.dynamics.lifted_mode))+(list(BOUNDED_CONTENT_MAPS) if weights.query is not None else []),
                          sigma=weights.sigma.tolist(), cap=weights.cap.tolist())
            # CTX1-fix1（Codex P2-5）：场景上下文开着时 g 入口读 W_g[ξ, φ(t)]，这些列是活的，不计入不起作用的参数
            inactive = {} if config.scene_modulation == "on" else {
                "dynamics.condition_trunk.0.weight[:, 1:]": dynamics.condition_trunk[0].weight[:, 1:].numel()}
            if config.bounded_expansion == "position":
                inactive.update({"dynamics.token_q.weight": dynamics.token_q.weight.numel(),
                                 "dynamics.token_k.weight": dynamics.token_k.weight.numel()})
            record.update(inactive_parameters=inactive, inactive_parameter_count=sum(inactive.values()),
                          registered_parameter_count=parameter_counts(model)["total"])
    def routing():
        with torch.no_grad():
            query = model.prepare_query(raw, grid)
            field = dynamics.token_field(query.initial_coefficients, query.dynamics)
            _, _, _, _, result = dynamics.bounded_routing(field, query.dynamics)
            dense = torch.zeros((raw.shape[0], field.shape[1], field.shape[1]), dtype=torch.float64)
            dense.scatter_add_(2, result.neighbor_index.cpu(), result.used.detach().double().cpu())
            row_max = result.weights.max(dim=-1).values.double().cpu()
            record.update(column_sum_max=result.column.max().item(), row_weight_max_mean=row_max.mean().item(),
                          row_weight_max=row_max.max().item(),
                          normalized_attention_operator_norm=torch.linalg.matrix_norm(dense, 2).max().item())
    direction = {}
    def latent():
        flow, x = latent_flow(model, raw, controls, duration, grid)
        frozen, evaluations = frozen_routing(model, flow, x)
        details = {}
        gain, v = _jacobian_lanczos(frozen, x, STABILITY_POWER_ITERATIONS, details)
        direction["v"] = v
        record.update(latent_gain_routing="frozen_on_reference_trajectory", latent_gain_frozen_evaluations=evaluations)
        record.update(latent_gain=gain.tolist(), latent_gain_iterations=details["iterations"],
                      latent_gain_products=details["products"], latent_gain_converged=details["converged"],
                      latent_gain_stop_reason=details["stop_reason"],
                      latent_gain_method=details["method"], latent_gain_relative_residual=details["relative_residual"],
                      latent_gain_top_singular_values=details["top_singular_values"],
                      latent_gain_ratio=[g/b for g, b in zip(gain.tolist(), bound)],
                      latent_bound_exceeded=any(g > b*(1+BE_BOUND_SLACK) for g, b in zip(gain.tolist(), bound)))
    def content_feedback():
        flow, x = latent_flow(model, raw, controls, duration, grid)
        details = {}
        gain, _ = _jacobian_lanczos(flow, x, STABILITY_POWER_ITERATIONS, details)
        record.update(latent_gain_content_feedback=gain.tolist(), latent_gain_content_feedback_iterations=details["iterations"],
                      latent_gain_content_feedback_stop_reason=details["stop_reason"],
                      latent_gain_content_feedback_top_singular_values=details["top_singular_values"])
    def readout():
        with torch.no_grad():
            u = inverse_projection_weights(model.p_in.basis.detach(), None, None)[1].to(device="cpu", dtype=torch.float64)
            kappa = 1.
            if model.p_in.log_scale is not None:
                scale = model.p_in.log_scale.detach().to(device="cpu", dtype=torch.float64).exp()
                kappa = (scale.max()/scale.min()).item()
            free_norm = perpendicular = 0.
            if model.p_out.free is not None:
                free = model.p_out.free.detach().to(device="cpu", dtype=torch.float64)
                free_norm, perpendicular = _spectral_norm(free), _spectral_norm(free-u@(u.T@free))
            rho = [kappa*b for b in bound]
            record.update(scale_condition=kappa, free_spectral=free_norm, free_perpendicular_spectral=perpendicular)
            if getattr(model, "painter", None) is None:
                record["corollary1_bound"] = [max(1., r)+perpendicular*(1+r) for r in rho]
            elif getattr(model, "lifted_flow", "off") != "off":   # LF：流读出没有画图门，只记擦除门
                erase = model.painter.erase_gate(duration.detach().cpu().double())
                record.update(painter_erase_gate=erase.double().cpu().tolist())
            else:   # PAINT：推论 1 不含画图部分的 Lipschitz 常数，不是界；记两个门
                paint, erase = model.painter.gates(duration.detach().cpu().double())
                record.update(painter_paint_gate=paint.double().cpu().tolist(), painter_erase_gate=erase.double().cpu().tolist())
    flat = lambda value: value.flatten(1).norm(dim=1)
    # CTX1-fix1：扰动后的原始输入重新挂上同一份场景观测（上下文帧、起点时刻）；完整映射里 ξ 随扰动后的起点帧重新推断
    moved = _keep_scene(raw)
    def resolvable(base, perturbation, what):
        """BE-fix1（Codex BEcode1 P2）：扰动范数为 0 或在 float32 里分辨不出来时不量（报错进 *_error），不把 0/0 = NaN 记下来。"""
        if not bool((flat(perturbation) > 0).all()) or bool(((base+perturbation) == base).flatten(1).all(dim=1).any()):
            raise ValueError(f"{what}: the perturbation is zero or below float32 resolution (e.g. a zero input); not measurable")
    def latent_finite_difference():
        if "v" not in direction:
            raise ValueError("no latent direction (the latent gain was not measured)")
        with torch.no_grad():
            _, w_out = model.projection_weights()
            x = model.project_in(raw)
            v = direction["v"]
            step = BE_FD_RELATIVE_STEP*flat(x)[:, None, None]
            delta = functional.linear(v*step, w_out)
            resolvable(raw, delta, "latent finite difference")
            plus = model.project_in(model(moved(raw+delta), controls, duration, grid))
            minus = model.project_in(model(moved(raw-delta), controls, duration, grid))
            record["latent_fd_gain"] = (flat(plus-minus)/(2*flat(v*step))).double().cpu().tolist()
            if getattr(model, "scene_encoder", None) is not None:   # CTX1-fix1 复审 P2：完整映射，含 ξ 的重新推断
                record["latent_fd_scene"] = "full map: xi re-inferred from the perturbed start frame"
    def finite_differences():
        with torch.no_grad():
            u = inverse_projection_weights(model.p_in.basis.detach(), None, None)[1].to(device=raw.device)
            generator = torch.Generator(device="cpu").manual_seed(1)
            base = model(raw, controls, duration, grid)
            worst = torch.zeros(raw.shape[0], dtype=torch.float64)
            # CTX1-fix1 复审 P2：开上下文时 graph_response 固定 ξ（z 上推断的那份日程）；带 ξ 时另记随 z + d 重新推断 ξ 的响应
            schedule = None if getattr(model, "scene_modulation", None) is None else model.scene_schedule(raw, None)
            inferred = schedule is not None and schedule.scene is not None
            scene_worst = torch.zeros(raw.shape[0], dtype=torch.float64)
            painter = getattr(model, "painter", None)
            if painter is not None:
                erase = painter.erase_gate(duration.detach().cpu().double()).to(raw)   # 和 gates 的第二个逐位相同
                painter_worst = torch.zeros(raw.shape[0], dtype=torch.float64)
            for _ in range(BE_GRAPH_DIRECTIONS):
                r = torch.randn(raw.shape, generator=generator, dtype=torch.float32).to(raw.device)
                d = r-(r@u)@u.T
                d = d*(BE_FD_RELATIVE_STEP*flat(raw)/flat(d).clamp_min(1e-30))[:, None, None]
                resolvable(raw, d, "graph-only response")
                with _fixed_scene(model, schedule):
                    change = model(moved(raw+d), controls, duration, grid)-base
                if inferred:
                    full = model(moved(raw+d), controls, duration, grid)-base
                    full = full-d if painter is None else (full@u)@u.T
                    scene_worst = torch.maximum(scene_worst, (flat(full)/flat(d)).double().cpu())
                if painter is None:
                    response = change-d
                else:   # PAINT：读入行空间里的分量只能来自图谱；Π 方向超出 (1 − ρ_e)d 的部分记给画图部分
                    response = (change@u)@u.T
                    stroke = change-response-(1-erase)[:, None, None]*d
                    painter_worst = torch.maximum(painter_worst, (flat(stroke)/flat(d)).double().cpu())
                worst = torch.maximum(worst, (flat(response)/flat(d)).double().cpu())
            record.update(graph_response=worst.tolist(), graph_flagged=bool((worst > BE_FLAG_GRAPH).any()),
                          fd_relative_step=BE_FD_RELATIVE_STEP)
            if schedule is not None:
                record["graph_response_scene"] = "xi and start time fixed at the schedule inferred from z (graph rebuilt only)"
            if inferred:
                record["scene_graph_response"] = scene_worst.tolist()
            if painter is not None:
                record["painter_response"] = painter_worst.tolist()
    measures = [("structure", structure), ("routing", routing), ("latent_gain", latent)]
    if config.bounded_expansion == "content":
        measures.append(("latent_gain_content_feedback", content_feedback))
    for name, measure in measures+[("readout", readout), ("latent_finite_difference", latent_finite_difference),
                                   ("finite_difference", finite_differences)]:
        attempt(name, measure)
    _drop_nonfinite(record)
    record["seconds"] = time.perf_counter()-started
    return record

def readout_inverse_on(model) -> bool:
    """INV：这个模型开了读入读出互逆（只有 PO-JEPA 类模型有这一项）。"""
    return isinstance(model, POJEPA) and getattr(model, "readout_inverse", "off") != "off"

RESTART_DURATIONS = (1., 2., 4., 8.)   # INV：验证点上核一次 raw 重启的时长（第一条验证轨迹，起点 0）
# INV-fix1：互逆的有效域判定在 po_jepa.model（训练选点、同版续训/评测读检查点、跨版本读检查点三处共用）

def readout_restart_snapshot(model, features, device):
    """INV：验证点上的只读观测，不参与选点，不改参数、梯度、模式和全局随机数；写进 validations/<步>/readout_restart.json。

    内容：实际前向用的 float32 有效矩阵的合成 M = W_in W_out 离 I 多远（float64 里算）、W_in 与 W_out 的谱范数及乘积
    （斜分解下原范数换算常数的上界量级）；互逆时还有 basis V 的 σ_min、σ_max、条件数和 F 范数、U 的正交误差、尺度 S 的最小/最大/条件数（b）、自由读出 (I − UUᵀ)G 的
    谱范数和 F 范数（b）；第一条验证轨迹起点 0、时长 1/2/4/8 上一次 raw 重启的相对误差
    |P_in(Φ_τ(Z)) − (X_0 + Y_τ − Y_0)| / |Y_τ − Y_0|（互逆时应在 float32 舍入量级，关时反映 M − I）。
    互逆或稳定化打开时写（互逆关的稳定化补训也写，两条可以直接比）；观测出错只记 error，训练照常。"""
    started = time.perf_counter()
    record = dict(schema="readout_restart_snapshot_v1", readout_inverse=getattr(model, "readout_inverse", "off"))
    modes = {m: m.training for m in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            w_in = model.p_in.weight.detach().to(device="cpu", dtype=torch.float64)
            w_out = model.p_out.weight.detach().to(device="cpu", dtype=torch.float64)
            defect = w_in@w_out-torch.eye(w_in.shape[0], dtype=torch.float64)
            sigma_in, sigma_out = _spectral_norm(w_in), _spectral_norm(w_out)
            record.update(identity_defect_max=defect.abs().max().item(), identity_defect_spectral=_spectral_norm(defect),
                          sigma_in=sigma_in, sigma_out=sigma_out, sigma_product=sigma_in*sigma_out)
            if readout_inverse_on(model):   # INV-fix1：有效域门槛（_selection 按同一个量判定，超过就让训练失败）
                record.update(identity_tolerance=INVERSE_IDENTITY_TOLERANCE,
                              identity_valid=bool(record["identity_defect_spectral"] <= INVERSE_IDENTITY_TOLERANCE))
            if readout_inverse_on(model):
                basis = model.p_in.basis.detach().to(device="cpu", dtype=torch.float64)
                singular = torch.linalg.svdvals(basis)
                # UP1 §4.2 第 7、9 条：符号翻正只在 V 列满秩时连续（σ_min(V)）；V 的整体尺度冗余，Adam 下会漂（‖V‖_F）
                record["basis"] = dict(sigma_min=singular[-1].item(), sigma_max=singular[0].item(),
                                       condition=(singular[0]/singular[-1]).item(), frobenius=torch.linalg.matrix_norm(basis).item())
                u = inverse_projection_weights(model.p_in.basis.detach(), None, None)[1].to(device="cpu", dtype=torch.float64)
                record["orthonormality_defect_max"] = (u.T@u-torch.eye(u.shape[1], dtype=torch.float64)).abs().max().item()
                if model.p_in.log_scale is not None:
                    scale = model.p_in.log_scale.detach().to(device="cpu", dtype=torch.float64).exp()
                    record["scale"] = dict(min=scale.min().item(), max=scale.max().item(), condition=(scale.max()/scale.min()).item())
                if model.p_out.free is not None:
                    free = model.p_out.free.detach().to(device="cpu", dtype=torch.float64)
                    perpendicular = free-u@(u.T@free)
                    record["free_perpendicular"] = dict(spectral=_spectral_norm(perpendicular),
                                                        frobenius=torch.linalg.matrix_norm(perpendicular).item())
                    # Codex INV1：平行分量 UᵀG 不进前向、梯度为 0，但 AdamW 的逐坐标缩放会让它漂；记下大小
                    record["free_parallel_frobenius"] = torch.linalg.matrix_norm(u.T@free).item()
            rows = [data.WindowQuery(data.datasets.validation_ids()[0], 0, duration) for duration in RESTART_DURATIONS]
            windows = data.load_windows(features, rows, split="validation", device=str(device))
            raw = cat_observations([w.inputs.raw_z for w in windows])
            controls = data.stack_controls([w.inputs.controls for w in windows])
            duration = torch.cat([w.inputs.duration for w in windows])
            trace = model.trace_forward(raw, controls, duration, windows[0].inputs.grid)
            start = model.synthesize(trace.query.initial_coefficients, trace.query)
            motion = trace.synthesized-start
            restarted = model.project_in(trace.raw_prediction)
            error = (restarted-(trace.query.projected+motion)).flatten(1).norm(dim=1).double().cpu()
            size = motion.flatten(1).norm(dim=1).double().cpu()
            record.update(queries=[asdict(q) for q in rows], restart_motion=size.tolist(),
                          restart_relative_error=(error/size.clamp_min(1e-30)).tolist())
    except Exception as error:   # 只读观测：出错记下来，训练照常
        record["error"] = f"{type(error).__name__}: {error}"
    finally:
        for module, mode in modes.items(): module.training = mode
    record["seconds"] = time.perf_counter()-started
    return record

def lifted_flow_on(model) -> bool:
    """LF：这个模型是整体流结构（只有 PO-JEPA 类模型有这一项）。"""
    return isinstance(model, POJEPA) and getattr(model, "lifted_flow", "off") != "off"

# LF-4：时间一致性的自检（每个验证点）。携带算子、积分步在 0.25 周期网格上时 Φ_{τ+σ} = Φ_σ∘Φ_τ 只差 float32 舍入，时间损失按构造
# 为 0，不进目标；这里核实现没有坏。门槛按每个样本 ‖composed − direct‖_F / ‖Z‖_F 定：舍入之外，重启还带着读入读出互逆的残差
# ‖W_in W_out − I‖ ≤ INVERSE_IDENTITY_TOLERANCE = 1e-4（训练中会到 3e-5 量级），乘运动占比和 BE 界 e^{L_tot τ}（τ = 8 时约 36）最多
# 到 1e-4 量级，所以取 1e-3；结构性缺陷（现结构、或接着预测时从预测帧重建图谱）在玩具和合成输入上是 1e-2～1e-1 的量级。
LIFTED_FLOW_DURATIONS = (1., 2., 4., 8.)     # 第一条验证轨迹，起点 0
LIFTED_FLOW_TOLERANCE = 1e-3
LIFTED_FLOW_MARK = "整体流结构的时间一致性自检失败"   # 确定性失败：结构保证的恒等式不成立，说明实现坏了

def lifted_flow_snapshot(model, features, device):
    """LF-4：验证点上的时间一致性自检，写进 validations/<步>/lifted_flow.json；不改参数、梯度、模式和全局随机数。

    第一条验证轨迹起点 0、时长 1/2/4/8 上：二等分（τ = σ = T/2）和 2^k 等分（段长 ≥ 0.25 周期的 k）各做一次携带算子的分段
    预测，和直接预测比 defect = ‖composed − direct‖_F / ‖Z‖_F（逐样本）；另记相对运动量 ‖direct − Z‖_F 的同一个差。
    诊断量“重锚缺陷”：二等分的第二段从预测帧的副本（不带算子，按观测重建图谱）接着预测，同样的两个比值；它不参与判定。
    passed = 每个携带的缺陷都有限且 ≤ LIFTED_FLOW_TOLERANCE；不通过时由 _selection 报错停训。"""
    from po_jepa.losses import partition_predictions
    started = time.perf_counter()
    record = dict(schema="lifted_flow_snapshot_v1", lifted_flow=model.lifted_flow, tolerance=LIFTED_FLOW_TOLERANCE,
                  durations=list(LIFTED_FLOW_DURATIONS))
    modes = {m: m.training for m in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            rows = [data.WindowQuery(data.datasets.validation_ids()[0], 0, duration) for duration in LIFTED_FLOW_DURATIONS]
            windows = data.load_windows(features, rows, split="validation", device=str(device))
            raw = cat_observations([w.inputs.raw_z for w in windows])
            controls = data.stack_controls([w.inputs.controls for w in windows])
            duration = torch.cat([w.inputs.duration for w in windows])
            grid = windows[0].inputs.grid
            size = raw.flatten(1).norm(dim=1).double().cpu()
            half = duration/2
            pair = split_action_segments(controls, tau=half, sigma=half)
            direct = model(raw, concatenate_action_segments(pair.first, pair.second), duration, grid)
            motion = (direct-raw).flatten(1).norm(dim=1).double().cpu()
            def ratios(composed):
                gap = (composed-direct).flatten(1).norm(dim=1).double().cpu()
                return (gap/size.clamp_min(1e-30)).tolist(), (gap/motion.clamp_min(1e-30)).tolist()
            first = model(raw, pair.first, half, grid)
            checks = {"bisection": ratios(model(first, pair.second, half, grid))}
            for k in (1, 2, 3):
                usable = [i for i, t in enumerate(LIFTED_FLOW_DURATIONS) if t/2**k >= .25]
                index = torch.tensor(usable, dtype=torch.int64)
                levels = torch.full((len(usable),), k, dtype=torch.int64)
                sub = data.stack_controls([windows[i].inputs.controls for i in usable])
                part = partition_predictions(model, select_rows(raw, index), sub, half.index_select(0, index),
                                             half.index_select(0, index), levels, grid)
                gap = (part.composed-part.direct).flatten(1).norm(dim=1).double().cpu()
                checks[f"dyadic_k{k}"] = ((gap/size.index_select(0, index).clamp_min(1e-30)).tolist(),
                                          (gap/motion.index_select(0, index).clamp_min(1e-30)).tolist(), usable)
            record["carried"] = {name: dict(defect=value[0], defect_over_motion=value[1],
                                            **({} if len(value) < 3 else dict(rows=value[2]))) for name, value in checks.items()}
            worst = max(max(v["defect"]) for v in record["carried"].values())
            record.update(max_defect=worst, motion=motion.tolist(), input_norm=size.tolist(),
                          passed=bool(math.isfinite(worst) and worst <= LIFTED_FLOW_TOLERANCE))
            try:   # 诊断量：不参与判定，出错只记下来
                if getattr(model, "scene_modulation", None) is not None:
                    # CTX1-fix1：重新锚定要预测帧之前 K 帧的真实上下文，这里没有；不量，明确记下原因
                    raise ValueError("re-anchoring needs the real context before the predicted frame (scene context on); not measured")
                reanchor = ratios(model(first.detach().clone(), pair.second, half, grid))
                record["reanchor"] = dict(defect=reanchor[0], defect_over_motion=reanchor[1])
            except Exception as error:
                record["reanchor_error"] = f"{type(error).__name__}: {error}"
    finally:
        for module, mode in modes.items(): module.training = mode
    record["seconds"] = time.perf_counter()-started
    return record

def require_lifted_flow(record) -> None:
    """LF-4：自检不通过就报错（这个检查点不存、不参与选点；快照已写，留作证据）。"""
    if not record.get("passed"):
        raise ValueError(f"{LIFTED_FLOW_MARK}：携带算子的分段预测和直接预测差 {record.get('max_defect')!r}（相对起点 ‖Z‖），"
                         f"超过门槛 {LIFTED_FLOW_TOLERANCE:g}")

def _selection(condition, model, optimizer, features, output, device, config, step, state, provenance, best):
    """每条件独立选checkpoint；严格更小才换最优，time/space指标不能干预选点。"""
    metric = validate_condition(model, features, output/"validations"/f"{step:04d}", device, config)
    if not math.isfinite(metric["mean"]):                        # ACTS1-fix2: a finite negative value is no divergence
        raise ValueError("nonfinite validation future distance")
    if metric["mean"] < 0:
        raise ValueError("negative validation future distance")
    if bounded_expansion_on(model):   # BE：只读观测，和选点无关（默认变体不写这个文件）
        identity = check._parameter_identity(model)
        data.cache._write_json(output/"validations"/f"{step:04d}"/"stability.json", stability_snapshot(model, features, device))
        if check._parameter_identity(model) != identity:
            raise ValueError("stability snapshot changed parameters or gradients")
    if readout_inverse_on(model):   # INV：只读观测，和选点无关（默认变体不写这个文件）
        identity = check._parameter_identity(model)
        data.cache._write_json(output/"validations"/f"{step:04d}"/"readout_restart.json", readout_restart_snapshot(model, features, device))
        if check._parameter_identity(model) != identity:
            raise ValueError("readout restart snapshot changed parameters or gradients")
    if readout_inverse_on(model):   # INV-fix1：超出互逆的有效域就失败，这个检查点不存、不参与选点（快照已写，留作证据）
        require_readout_inverse(model)
    if lifted_flow_on(model):   # LF-4：时间一致性自检（结构保证的恒等式），不通过就失败；快照先写，留作证据
        identity = check._parameter_identity(model)
        record = lifted_flow_snapshot(model, features, device)
        data.cache._write_json(output/"validations"/f"{step:04d}"/"lifted_flow.json", record)
        if check._parameter_identity(model) != identity:
            raise ValueError("lifted flow snapshot changed parameters or gradients")
        require_lifted_flow(record)
    checkpoint = output/"checkpoints"/f"step-{step:04d}.pt"
    digest = save_checkpoint(condition, checkpoint, model, optimizer, config, step,
        dict(kind="explicit_prepared_batches", next_batch_index=step, query_generator_state=state), provenance)
    row = dict(step=step, **metric, checkpoint=checkpoint.relative_to(output).as_posix(),
               checkpoint_sha256=digest, checkpoint_provenance=provenance)
    data.cache._write_json(output/"validations"/f"selection-{step:04d}.json", row)
    return row, row if best is None or row["mean"] < best["mean"] else best

def _observed_update_ac(condition, model, optimizer, features, rows, device, config, completed):
    """v7：V-JEPA 2-AC 一步（官方 teacher forcing + 2 步自回归；DINO-WM、JEPA-WM 见 ac_training 文件头），记录读出尺度与本步学习率。"""
    from . import ac_training
    clips, actions = ac_training.load_clips(features, rows, device, ac_training.clip_frames(condition))
    scene = ac_training.clip_scene(features, rows, device) if getattr(model, "scene_spec", None) is not None else None   # CTX32
    scales = []
    handle = model.core.predictor_proj.register_forward_hook(lambda owner,args,value:scales.append(check.tensor_stats(value.float())))
    try:
        result, lr = ac_training.train_step(condition, model, optimizer, clips, actions, config, completed,
                                            **({} if scene is None else dict(scene=scene)))
    finally:
        handle.remove()
    if not math.isfinite(result.grad_max_abs):                  # ACTS1: non-finite and count mismatch apart
        raise ValueError("nonfinite AC update diagnostics (gradient maximum)")
    if result.completed_steps != completed+1:
        raise ValueError("AC update count mismatch")
    return result, scales, lr

def _observed_update(condition, model, optimizer, batch, config, completed):
    """记录实际raw读出（TF 1次；PO-JEPA 5次Phi，残差读出时每次2次），不加额外前向/backward；TF未算的缺陷为None。"""
    if condition in ADDON_CONDITIONS: return addon_conditions.observed_update(condition, model, optimizer, batch, config, completed)   # 07 §2.4
    if condition == PAINTER_ONLY: return painter_only_condition.observed_update(model, optimizer, batch, config, completed)   # AUDIT1 #7
    scales = []
    handle = model.p_out.register_forward_hook(lambda owner,args,value:scales.append(check.tensor_stats(value)))
    try:
        result = condition_step(condition, model, optimizer, batch, config, completed)
    finally:
        handle.remove()
    # S28b：PO 类 = (时间一致性的 Φ 次数 + 空间 2 次) × 每次 Φ 的读出数；二等分时是 5 × readouts_per_phi
    # SPEED（AUDIT1 #19）：权重为 0 的一致性支路不算，no_consistency 只有长支 1 次 Φ（training.phi_calls_per_update）
    # MRES：多分辨率对照臂 TF 多 1 次读出（粗网格上的直接预测），主结构由 phi_calls_per_update 算进去
    expected = (2 if config.multires_weight > 0 else 1) if condition == "matched_transformer" else (
        training.phi_calls_per_update(config, batch.duration, batch.sample_ids, completed)*check.readouts_per_phi(model))
    # ACTS1 (Codex ACTS1 P1): a non-finite value and a structural mismatch are reported apart, so that the training
    # FAILED.json record says which (tools/action_check.py reads a divergence from "finite" in the message)
    if (not math.isfinite(result.grad_max_abs)
            or any(value is not None and not math.isfinite(value) for value in result.loss_values.values())):
        raise ValueError("nonfinite condition update diagnostics (gradient maximum or loss value)")
    if (result.completed_steps != completed+1 or len(scales) != expected
        or set(result.loss_values) != learning.loss_names(config) or result.grad_max_abs < 0):
        raise ValueError("condition update count/readouts/loss names mismatch")
    return result, scales

def run_prepared_condition(condition, model, optimizer, *, sequence, generator_state, registration,
                           features, output, device, loss_config, validation_interval, resume_from=None,
                           target_rho=None):
    """一次持有一个条件模型，连续计步、验证和保存；调用者须先核资源门槛。

    三条件传同一实际查询序列；旧来源不得重标后复用。各步同步计时，
    仅实际 CUDA 报 GPU 显存，CPU 不伪写为0。
    """
    _validate_registration(condition, model, sequence, registration)
    if type(validation_interval) is not int or validation_interval <= 0:
        raise ValueError("positive validation interval required")
    torch.Generator(device="cpu").set_state(generator_state)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    for name in ("updates","checkpoints","validations"): (output/name).mkdir()
    data.cache._write_json(output/"query-sequence.json",dict(rows=[[asdict(q) for q in rows] for rows in sequence],
        query_sequence_sha256=registration["query_sequence_sha256"], generator_state=generator_state.tolist(),
        generator_state_stage="after_complete_sequence_pre_generation"))
    completed, attempted, best, validations = 0,0,None,[]
    try:
        if resume_from is not None:
            from .resume import prepare_condition
            completed,validations,best,role=prepare_condition(resume_from,output,condition,model,optimizer,
                sequence,generator_state,registration,features,device,loss_config,validation_interval)
            # Prereg item 31(a)(iv): a calibration file a formal run has read must not change under it; the record copied
            # from the interrupted run is checked against the files read now; a run without a record is not resumed
            verify_calibration_record(output, condition)
        rule, retention = early_stopping_config(), checkpoint_retention_config()
        if check.is_v7() and (registration.get("early_stopping") != rule or registration.get("checkpoint_retention") != retention):
            raise ValueError("early-stopping/checkpoint rules differ from preregistration")
        stopped = bool(validations) and early_stop_decision(validations, len(sequence), rule)["stop"]
        if validations:   # 续训：中断前可能还没来得及删的检查点在这里补删
            prune_checkpoints(output, validations, retention, condition)
        model.train()
        for index in range(completed,len(sequence)):
            if stopped:
                break
            rows=sequence[index]
            attempted = index+1
            batch = learning._learning_batch(features, rows, device, output, registration["query_sequence_sha256"])
            provenance = _provenance(batch.provenance)
            batch = replace(batch, provenance=provenance)
            if index == 0 and resume_from is None:
                role = provenance["evidence_role"]
                data.cache._write_json(output/"registration.json",dict(condition=condition,evidence_role=role,
                    preregistration=registration, provenance=provenance, actual_predictor_parameters=parameter_counts(model),
                    **calibration_record(condition)))
                row,best = _selection(condition,model,optimizer,features,output,device,loss_config,0,generator_state,provenance,best)
                validations.append(row)
                prune_checkpoints(output, validations, retention, condition)
            if device.type == "cuda": torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            if is_ac(condition):
                result,scales,ac_lr = _observed_update_ac(condition,model,optimizer,features,rows,device,loss_config,completed)
                cutoff = None
            else:
                # MON：这一步里每次完整 Phi 求出的谱的截断间隙（只读已有诊断，不多求谱）
                with monitors.spectral_cutoff_observer(model) as spectra:
                    result,scales = _observed_update(condition,model,optimizer,batch,loss_config,completed)
                cutoff = monitors.spectral_cutoff_record(spectra)
                ac_lr = None
            completed = result.completed_steps
            if device.type == "cuda": torch.cuda.synchronize(device)
            seconds = time.perf_counter()-started
            # MON：PO 类在 v6 的测量点另记按 dynamics/read_in/painter/readout 分组的梯度（同一次求导）；其余条件不变
            share = None if is_ac(condition) else monitors.consistency_record(condition, model, batch, loss_config, completed,
                interval=check.load_protocol()["monitoring"]["consistency_interval"], fallback=consistency_share)
            data.cache._write_json(output/"updates"/f"{completed:04d}.json",dict(condition=condition,
                completed_updates=completed,next_batch_index=completed,queries=[asdict(q) for q in rows],
                losses=result.loss_values,grad_max_abs=result.grad_max_abs,grad_norm_before_clip=result.grad_norm,
                grad_clip_norm=loss_config.grad_clip_norm,learning_rate=ac_lr if ac_lr is not None else training.scheduled_lr(loss_config,completed-1),
                raw_predictions=scales,
                raw_target=check.tensor_stats(batch.raw_target),phi_calls=None if is_ac(condition) else len(scales)//(1 if condition in ("matched_transformer", PAINTER_ONLY) else check.readouts_per_phi(model)),provenance=provenance,
                update_and_observer_seconds=seconds,consistency_gradient=share,
                spectral_cutoff=cutoff,
                gpu_memory=check._memory(device) if device.type == "cuda" else None))
            del batch
            early_check(output, condition, loss_config, completed, target_rho)
            if completed % validation_interval == 0 or completed == len(sequence):
                row,best = _selection(condition,model,optimizer,features,output,device,loss_config,
                    completed,generator_state,provenance,best)
                validations.append(row)
                prune_checkpoints(output, validations, retention, condition)
                decision = early_stop_decision(validations, len(sequence), rule)
                if decision["stop"]:
                    stopped = True
                    print(f"早停：{condition} 在第 {completed} 步停止（最好验证点第 {decision['best_step']} 步，"
                          f"之后连续 {decision['validations_since_best']} 次验证没有刷新）", flush=True)
        prune_checkpoints(output, validations, retention, condition, final=True)   # 训练结束：压缩成最终保留集
        monitor = consistency_monitor_summary(output, condition, loss_config, target_rho)
        if monitor is not None and not monitor["active"]:
            detail = (f"中位数只有 {monitor['median_share']}，低于门槛 {monitor['threshold']}"
                      if monitor["measurements"] else "一致性预热结束后没有任何测量")
            print(f"警告：{condition} 的加权一致性梯度占 JEPA 梯度的比例{detail}，一致性项可能没有真正参与训练", flush=True)
        from .. import spectral_backends
        # MON：谱截断间隙、分组梯度和一致性占比曲线写 monitor-curves.json，摘要进报告（只记录，不影响选点和早停）
        training_monitors = None if is_ac(condition) else monitors.monitor_curves(output, condition, loss_config,
            check.load_protocol()["calibration"]["rho"] if target_rho is None else target_rho,
            monitored_consistency_terms(condition, loss_config) or ())
        report = dict(status="completed_prepared_condition_only",condition=condition,evidence_role=role,
            consistency_monitor=monitor,training_monitors=training_monitors,
            spectral_fallbacks=spectral_backends.fallback_counts(model),   # FIX1（Codex P3）
            completed_updates=completed,query_sequence_sha256=registration["query_sequence_sha256"],
            preregistration_sha256=hashlib.sha256(data.cache._json_bytes(registration)).hexdigest(),
            best=best,validations=validations,future_error_decreased=best["step"]>0,
            early_stopping=verify_stopping(validations, completed, len(sequence), rule),
            checkpoint_retention=dict(rule=retention, kept_steps=sorted(kept_checkpoint_steps(validations, retention, condition))),
            selection_neighbors=selection_neighbors(validations, retention),
            scientific_reproduction_completed=False)
        # Prereg item 31(a): the calibration files read while training (validation and resume rebuild from them) are the ones
        # recorded when training started
        verify_calibration_record(output, condition)
        data.cache._write_json(output/"report.json",report)
        data.cache._write_json(output/"COMPLETE.json",dict(report_sha256=data.cache.file_sha(output/"report.json")))
        return report
    except Exception as error:
        data.cache._write_json(output/"FAILED.json",dict(condition=condition,completed_updates=completed,
            attempted_update=attempted,query_sequence_sha256=registration["query_sequence_sha256"],best=best,
            error_type=type(error).__name__,error=str(error),retry_performed=False,failed_step_may_have_modified_optimizer=True,
            spectral_fallbacks=_fallback_counts_or_none(model)))
        raise

def _fallback_counts_or_none(model):
    """FIX1：失败报告里的谱求解兜底次数；模型还没建好时为 None。"""
    from .. import spectral_backends
    return None if model is None else spectral_backends.fallback_counts(model)

def consistency_share(condition, model, batch, loss_config, completed):
    """v6：每 monitoring.consistency_interval 次更新，在本步 batch 上分别求三项梯度范数（不改参数/优化器/RNG）。

    share = λ·w(s)·|grad L_c| / |grad L_JEPA|，即加权一致性梯度相对 JEPA 梯度的实际比例；
    标定时按中位数令其等于 rho。无一致性条件只记录梯度范数（share=0），Transformer 不计算。
    """
    if condition in ADDON_CONDITIONS: return addon_conditions.consistency_share(condition, model, batch, loss_config, completed)   # 07 §2.4
    interval = check.load_protocol()["monitoring"]["consistency_interval"]
    if condition in ("matched_transformer", PAINTER_ONLY) or completed % interval:   # AUDIT1 #7：只有画图部分只用 JEPA 损失
        return None
    # S28b：这批是第 completed-1 次更新用的，多段切分按同一步序号抽 k（和训练那一步的 k 相同）
    norms = training.consistency_gradient_norms(model, batch, loss_config=loss_config, step=max(completed-1, 0))
    scale = training.consistency_warmup_scale(loss_config, completed)
    weights = dict(time=loss_config.time_weight, space=loss_config.space_weight)
    return dict(**norms, warmup_scale=scale,
        share={k: w*scale*norms["grad_"+k]/norms["grad_jepa"] if norms["grad_jepa"] > 0 else None for k, w in weights.items()})

def monitored_consistency_terms(condition, loss_config):
    """07 §2.4：一致性监控和提前检查看哪几项。

    po_jepa_full 固定看 ("time", "space")，不读权重（v7 行为）；其余 v7 条件和 identity 不看，返回 None；
    补跑的 6 个条件看权重 > 0 的项（按 time、space 的顺序），一项都没有就返回 None；其他名字报 ValueError（S10）。
    """
    if condition == "po_jepa_full":
        # LF：时间一致性由结构保证（λ_t = 0、时间支路不算），只看空间项
        if isinstance(loss_config, LossConfig) and loss_config.time_consistency == "structure":
            return ("space",)
        return ("time", "space")
    if condition in V7_CONDITIONS or condition in ("identity", PAINTER_ONLY):
        return None
    if condition not in ADDON_CONDITIONS:
        raise ValueError("unknown condition for consistency monitoring")
    if not isinstance(loss_config, LossConfig):
        raise TypeError("loss_config must be a LossConfig")
    terms = tuple(name for name, weight in (("time", loss_config.time_weight), ("space", loss_config.space_weight))
                  if weight > 0)
    return terms or None

def _checked_terms_monitor_summary(output, loss_config, target_rho, terms):
    """07 §2.4：po_jepa_full 以外条件的一致性监控汇总，只看 terms 里的项，另加 checked_terms。

    读记录、预热过滤、门槛、中位数的写法与 consistency_monitor_summary 里 po_jepa_full 的那段逐行相同。
    """
    config = check.load_protocol()
    rho = config["calibration"]["rho"] if target_rho is None else target_rho
    threshold = config["monitoring"]["min_share"]
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(output)/"updates").glob("*.json"))]
    rows = [r for r in rows if r.get("consistency_gradient") and r["completed_updates"] >= loss_config.consistency_warmup_updates]
    if not rows:
        return dict(measurements=0, rho=rho, active=False, median_share=None, threshold=threshold,
                    checked_terms=list(terms))
    median = {k: statistics.median(r["consistency_gradient"]["share"][k] for r in rows) for k in terms}
    return dict(measurements=len(rows), rho=rho, threshold=threshold,
                median_share=median, active=all(v >= threshold for v in median.values()), checked_terms=list(terms))

def consistency_monitor_summary(output, condition, loss_config, target_rho=None):
    """v6：读本条件全部更新记录，取一致性预热结束后各次测量的中位数；任一项低于 monitoring.min_share 判为“没有真正参与”。

    门槛是绝对比例（默认 0.5%，v5 约 0.001%），不随 rho 变：CPU 冒烟里实际占比稳定在 rho 的 1/10–1/5
    （标定点之后一致性梯度相对变小），按 rho 的比例判会误杀正常候选。rho 只作记录，默认取 v4.yaml 的 calibration.rho。
    07 §2.4：po_jepa_full 以外、有权重 > 0 的一致性项的条件交给 _checked_terms_monitor_summary；po_jepa_full 仍走下面 v7 的原文。
    """
    terms = (None if condition == "po_jepa_full" and getattr(loss_config, "time_consistency", "loss") != "structure"
             else monitored_consistency_terms(condition, loss_config))   # LF：po_jepa_full 只看空间项，走带 checked_terms 的汇总
    if terms is not None:
        return _checked_terms_monitor_summary(output, loss_config, target_rho, terms)
    if condition != "po_jepa_full":
        return None
    config = check.load_protocol()
    rho = config["calibration"]["rho"] if target_rho is None else target_rho
    threshold = config["monitoring"]["min_share"]
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(output)/"updates").glob("*.json"))]
    rows = [r for r in rows if r.get("consistency_gradient") and r["completed_updates"] >= loss_config.consistency_warmup_updates]
    if not rows:
        return dict(measurements=0, rho=rho, active=False, median_share=None, threshold=threshold)
    median = {k: statistics.median(r["consistency_gradient"]["share"][k] for r in rows) for k in ("time", "space")}
    return dict(measurements=len(rows), rho=rho, threshold=threshold,
                median_share=median, active=all(v >= threshold for v in median.values()))

class ConsistencyTooWeak(ValueError):
    """v6 提前检查：一致性预热结束后，加权一致性梯度明显小于设定比例，继续训练没有意义。"""

def early_check(output, condition, loss_config, completed, target_rho=None):
    """v6：full 条件在第 monitoring.early_check_updates 次更新后检查一次；占比中位数低于 min_share 立即停止，
    不再花完整训练时间去跑一个“一致性没参与”的模型（v5 的情形约 1e-5）。"""
    step = check.load_protocol()["monitoring"]["early_check_updates"]
    if monitored_consistency_terms(condition, loss_config) is None or completed != step:
        return
    monitor = consistency_monitor_summary(output, condition, loss_config, target_rho)
    data.cache._write_json(Path(output)/"early-check.json", dict(completed_updates=completed, **monitor))
    print(f"一致性提前检查（第 {completed} 步）：占比中位数 {monitor['median_share']}，设定 rho={monitor['rho']}", flush=True)
    if not monitor["active"]:
        raise ConsistencyTooWeak(f"一致性太弱：第 {completed} 步时加权一致性梯度占 JEPA 梯度的中位数为 "
                                 f"{monitor['median_share']}，低于门槛 {monitor['threshold']}，已停止该条件")

def comparison_table(reports, identity, registration):
    """只整理各自验证集选中点，不用TCD/SCD选模型，不将表格自动解释成因果收益。"""
    match = registration["parameter_match"]
    if set(reports) != set(CONDITIONS) or not parameter_match(match["po_parameters"],match["transformer_parameters"])["matched"]:
        raise ValueError("all three registered reports and capacity matching required")
    digest = hashlib.sha256(data.cache._json_bytes(registration)).hexdigest()
    budgets = {r["completed_updates"] for r in reports.values()}
    if (len(budgets) != 1 or min(budgets) <= 0
        or len({r["evidence_role"] for r in reports.values()}) != 1
        or any(r["condition"] != name or r["query_sequence_sha256"] != registration["query_sequence_sha256"]
               or r["preregistration_sha256"] != digest for name,r in reports.items())
        or identity["preregistration_sha256"] != digest):
        raise ValueError("actual budgets, roles, condition or shared query/preregistration identities differ")
    return dict(rows={name:r["best"] for name,r in reports.items()}, identity=identity,
        parameter_match=registration["parameter_match"],heldout_test_evaluation_run=False,
        interpretation="joint consistency and whole-scheme comparison only; no separate spectral/time/space attribution")

def identity_reference(features, output, device, loss_config, registration):
    """同一validation入口记录未训练identity；不建优化器、不分配更新预算。"""
    if registration["consumer_sha256"] != consumer_sources():
        raise ValueError("identity consumer registration differs")
    model = IdentityPredictor().to(device)
    result = validate_condition(model,features,output,device,loss_config)
    return dict(validation=result,completed_updates=0,trainable_parameters=0,
        preregistration_sha256=hashlib.sha256(data.cache._json_bytes(registration)).hexdigest())


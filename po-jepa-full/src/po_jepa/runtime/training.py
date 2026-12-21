"""冻结特征上的五次 Phi/三项损失、单步 AdamW 与原生 checkpoint 保存恢复。

式14—17/算法1的特征与控制由调用者提供；导入不构造模型、读盘或设种子。
"""

from dataclasses import asdict, dataclass

import hashlib

import math

from numbers import Real

from pathlib import Path, PurePosixPath

import io

import os

import platform

import random

import tempfile

import numpy as np

import torch

from torch import Tensor

from po_jepa import update_cache

from po_jepa.actions import (ActionSegments, concatenate_action_segments, split_action_segments,
    validate_action_segments)

from po_jepa.geometry import SpatialTransfer

from po_jepa.losses import (LossConfig, ReducedLoss, _temporal_raw_contract, dyadic_levels, input_scale, _temporal_time_contract,
    jepa_distance, temporal_phi_calls, temporal_predictions, temporal_consistency_loss, time_consistency,
    spatial_predictions, spatial_consistency_loss, weighted_total_loss, multires_jepa_loss)

from po_jepa.model import POJEPA, painter_parameter_names, require_painter_checkpoint, require_readout_inverse

@dataclass(frozen=True)
class TrainingBatch:
    """冻结起点/标签与已知控制，构造仅存字段。

    raw_z/raw_target 为模型 float32 [B,N,E] 无量纲且无上游图。duration/
    tau/sigma 为 CPU float64 [B] 周期，duration 逐位等于原 tau+sigma。
    观测/目标时间为 CPU float64 [B] 秒，仅核端点，不入 Phi；sample_ids/
    provenance 记录逐批来源，真实来源由缓存读取编排核验。
    """
    raw_z: Tensor
    raw_target: Tensor
    controls: ActionSegments
    duration: Tensor
    tau: Tensor
    sigma: Tensor
    transfer: SpatialTransfer
    observed_time_seconds: Tensor
    target_time_seconds: Tensor
    sample_ids: tuple[str, ...]
    provenance: dict

@dataclass(frozen=True)
class TrainingStepResult:
    """成功后步数、六项detached Python浮点日志及梯度最大绝对值，不保存图。"""
    completed_steps: int
    loss_values: dict[str, float | None]   # 没算的一致性支路（和 TF）记 None
    grad_max_abs: float
    # v4：裁剪前的全局梯度 L2 范数（grad_max_abs 同样记裁剪前的值）；None 表示未记录。
    grad_norm: float | None = None

@dataclass(frozen=True)
class CheckpointProgress:
    """恢复完成的步数和显式batch进度；独立generator由调用者按返回状态恢复。"""
    completed_steps: int
    sampling_state: dict

def _count(value: int, name: str) -> None:
    """步数和batch索引须非负原生int，不把bool/浮点数当进度。"""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative native int")

def _plain(value):
    """固定来源只容纳有限原生值/普通容器，拒绝回调、模型和隐藏句柄。"""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) in (tuple, list):
        return type(value)(_plain(item) for item in value)
    if type(value) is dict and all(type(key) is str for key in value):
        return {key: _plain(item) for key, item in value.items()}
    raise ValueError("metadata must contain only finite native values and ordinary containers")

def _sha(value, length=64) -> bool:
    """只核哈希格式；一串SHA本身不能证明真实编码或合法实验来源。"""
    return type(value) is str and len(value) == length and all(c in "0123456789abcdef" for c in value)

def _same_native(actual, expected) -> bool:
    """配置/来源快照比较同时核类型，避免True==1.0或Tensor比较绕过原合同。"""
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(_same_native(actual[k], expected[k]) for k in expected)
    if type(expected) in (tuple, list):
        return len(actual) == len(expected) and all(_same_native(a, b) for a, b in zip(actual, expected))
    return actual == expected

def _provenance(value: dict) -> dict:
    """核给定来源合同与实际源码字节，synthetic 未知工件必须为 None。

    只读取小型自有源码；真实轨迹/划分/encoder 来源由缓存编排保证。
    """
    if type(value) is not dict:
        raise TypeError("provenance must be an ordinary dict")
    _plain(value)
    required = {"evidence_role", "split", "paper_sha256", "upstream_commit", "source_files_sha256",
                "encoder_checkpoint_sha256", "preprocess_sha256", "feature_manifest_sha256", "protocol_sha256"}
    if not required <= value.keys():
        raise ValueError("provenance is missing fixed source fields")
    if any(type(value[n]) is not str or not value[n].strip() for n in ("evidence_role", "split")):
        raise ValueError("evidence role and split must be explicit")
    if (value["paper_sha256"] != "d851778ecf4a1f160da9c681a831b3bc9333dae2b60eaeefa6090c0af44aaff1"
        or value["upstream_commit"] != "204698b45b3712590f06245fbfba32d3be539812"):
        raise ValueError("fixed paper/upstream provenance mismatch")
    unknown = ("encoder_checkpoint_sha256", "preprocess_sha256", "feature_manifest_sha256", "protocol_sha256")
    if value["evidence_role"] == "synthetic_development_only":
        if value["split"] != "development_smoke" or any(value[n] is not None for n in unknown):
            raise ValueError("synthetic development must not claim real feature provenance")
    elif value["split"] != "train" or any(not _sha(value[n]) for n in unknown):
        raise ValueError("real prepared features require explicit train split and artifact hashes")
    sources = value["source_files_sha256"]
    # SPEED（Codex SPEED1 P2）：update_cache 参与训练前向（一次更新内复用分解），也必须登记
    # SRCLIST（2026-12-16）：spectral_backends 是 spectral.py 求谱失败时的后备，数值会进训练，同样必须登记
    names = {f"src/po_jepa/{n}.py" for n in ("actions", "dynamics", "geometry", "losses", "model", "spectral", "update_cache",
                                              "spectral_backends")}
    names.add("src/po_jepa/runtime/training.py")
    if type(sources) is not dict or not names <= sources.keys():
        raise ValueError("source_files_sha256 must record all participating own sources")
    root = Path(__file__).resolve().parents[3]
    for name, expected in sources.items():
        path = PurePosixPath(name)
        if (not _sha(expected) or path.is_absolute() or ".." in path.parts or "\\" in name
            or not name.startswith(("src/po_jepa/", "src/po_jepa/runtime/")) or path.suffix != ".py"):
            raise ValueError("source SHA keys must be portable own-source relative paths")
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"actual source SHA mismatch: {name}")
    return value

def _loss_config(config: LossConfig, condition: str) -> dict:
    """消费合法Real为原生float64快照；full双正、no_consistency双零，单项消融time_only只时间正、space_only只空间正；
    rollout_sup（08 §6，po_jepa_rollout_sup）双正：time_weight 是有真值滚动损失的 λ_r，space_weight 是 λ_s。
    S28d：rollout_sup 也收多段切分（2^k 段有真值滚动），切分照样进快照，两种 rollout_sup 检查点互相读会报 mismatch。"""
    if not isinstance(config, LossConfig):
        raise TypeError("loss_config must be LossConfig")
    config.__post_init__()
    native = {name: value if isinstance(value, str) else float(value) for name, value in asdict(config).items()}
    # S28b：默认的二等分不进快照，旧检查点（v7、v7.1、S28a 及以前）的 loss_config 快照逐键不变、照样能读；
    # 多段切分写进快照（检查点标签），二等分和多段切分的检查点不会互相读错。
    if native["temporal_partition"] == "bisection":
        del native["temporal_partition"]
    # SEG：同理，默认的 0（不加分段真值监督）不进快照；打开时写进去，两种检查点互相读会报 mismatch
    segment = native.pop("segment_truth_weight")
    if segment > 0:
        if condition not in SEGMENT_TRUTH_LABELS:
            raise ValueError(f"segment truth supervision only applies to {SEGMENT_TRUTH_LABELS} (got {condition})")
        native["segment_truth_weight"] = segment
    # METHOD 开关一、二：同理，默认值（0、"pass"）不进快照；打开时写进去，开和关的检查点互相读会报 mismatch
    coarse = native.pop("coarse_state_weight")
    if coarse > 0:
        if condition not in COARSE_STATE_LABELS:
            raise ValueError(f"the coarse state loss only applies to {COARSE_STATE_LABELS} (got {condition})")
        native["coarse_state_weight"] = coarse
    # MRES：多分辨率对照臂的 μ 同理，默认 0 不进快照；打开时写进去，开和关的检查点互相读会报 mismatch
    multires = native.pop("multires_weight")
    if multires > 0:
        if condition not in MULTIRES_LABELS:
            raise ValueError(f"the multi-resolution JEPA term only applies to {MULTIRES_LABELS} (got {condition})")
        native["multires_weight"] = multires
    painter = native.pop("painter_consistency")
    if painter != "pass":
        if condition not in PAINTER_STOP_LABELS:
            raise ValueError(f"stopping the consistency gradient at the painter only applies to {PAINTER_STOP_LABELS} (got {condition})")
        native["painter_consistency"] = painter
    # CNORM 开关二：同理，默认 "lemma" 不进快照；balanced 写进去，开和关的检查点互相读会报 mismatch
    normalization = native.pop("consistency_normalization")
    if normalization != "lemma":
        if condition not in CONSISTENCY_NORMALIZATION_LABELS:
            raise ValueError(f"the balanced consistency normalization only applies to {CONSISTENCY_NORMALIZATION_LABELS} (got {condition})")
        native["consistency_normalization"] = normalization
    # SSTR：同理，默认 "squared" 不进快照；"invariant"（尺度不变空间项）写进去，只接 full、no_consistency，开和关的检查点互相读会报 mismatch
    form = native.pop("space_consistency_form")
    if form != "squared":
        if condition not in SPACE_INVARIANT_LABELS:
            raise ValueError(f"the scale-invariant spatial consistency term only applies to {SPACE_INVARIANT_LABELS} (got {condition})")
        native["space_consistency_form"] = form
    # LF：同理，默认 "loss" 不进快照；"structure"（整体流结构，时间一致性由结构保证、λ_t = 0）写进去，只接 full、no_consistency
    source = native.pop("time_consistency")
    if source != "loss":
        if condition not in TIME_CONSISTENCY_STRUCTURE_LABELS:
            raise ValueError(f"time consistency by structure only applies to {TIME_CONSISTENCY_STRUCTURE_LABELS} (got {condition})")
        native["time_consistency"] = source
    for name, scalar in native.items():
        if isinstance(scalar, str):
            continue
        if not math.isfinite(scalar) or (getattr(config, name) > 0 and scalar == 0):
            raise ValueError(f"{name} is not representable at consumption precision")
    weights = (native["time_weight"], native["space_weight"])
    if source == "structure" and condition == "full":
        # LF：时间一致性由结构保证，时间损失不进目标（LossConfig 已核 λ_t = 0），full 只要求空间权重为正
        if weights[0] == 0. and weights[1] > 0:
            return native
        raise ValueError("condition full with time consistency by structure requires a zero time weight and a positive space weight")
    if (condition == "full" and all(w > 0 for w in weights)) or (condition == "no_consistency" and weights == (0., 0.)):
        return native
    if condition == "time_only":
        if weights[0] > 0 and weights[1] == 0.:
            return native
        raise ValueError("condition time_only requires a positive time weight and a zero space weight")
    if condition == "space_only":
        if weights[0] == 0. and weights[1] > 0:
            return native
        raise ValueError("condition space_only requires a zero time weight and a positive space weight")
    if condition == "rollout_sup":
        if all(w > 0 for w in weights):
            return native
        raise ValueError("condition rollout_sup requires a positive rollout (time slot) weight and a positive space weight")
    raise ValueError("condition must be full with two positive weights or no_consistency with two zero weights")

def _parameters(model: POJEPA) -> list:
    """锁定当前完整结构的27参数与顺序；未训练分支不能靠requires_grad过滤消失。"""
    if not isinstance(model, POJEPA):
        raise TypeError("model must be POJEPA")
    model._validate_components()
    if model.dynamics.config.forcing_space == "token":
        # v7 主模型（导师 2026-11-08）：token 空间动作场 B 与交互 F，共 29 个参数张量
        modules = ("dynamics.condition_trunk.0", "dynamics.gamma_head", "dynamics.omega_head",
            "dynamics.token_b_net.0", "dynamics.token_b_net.2", "dynamics.token_q", "dynamics.token_k", "dynamics.token_v",
            "dynamics.token_bias_net.0", "dynamics.token_bias_net.2", "dynamics.token_residual_net.0",
            "dynamics.token_residual_net.2")
        no_bias = ("token_q", "token_k", "token_v")
    else:
        modules = ("dynamics.condition_trunk.0", "dynamics.gamma_head",
            "dynamics.omega_head", "dynamics.b_head", "dynamics.q_proj", "dynamics.k_proj", "dynamics.v_proj",
            "dynamics.spectral_bias_net.0", "dynamics.spectral_bias_net.2", "dynamics.spatial_bias_net.0",
            "dynamics.spatial_bias_net.2", "dynamics.action_residual_net.0", "dynamics.action_residual_net.2")
        no_bias = ("q_proj", "k_proj", "v_proj")
    expected = [name+"."+field for name in modules for field in (("weight",) if name.endswith(no_bias) else ("weight", "bias"))]
    # BE：限放大结构的全局标量在动力学最后（关时没有这几个参数）
    bounded = getattr(model.dynamics.config, "bounded_expansion", "off")
    if bounded != "off":
        expected += ["dynamics.be.gamma0_raw", "dynamics.be.mix_raw"]+(["dynamics.be.beta_raw"] if bounded == "content" else [])
    # LF：模态动作驱动 β(λ) 的两层在 be 之后（只在 lifted_flow="drive" 时有）
    lifted = getattr(model.dynamics.config, "lifted_flow", "off")
    if lifted == "drive":
        expected += ["dynamics.modal_drive_net.0.weight", "dynamics.modal_drive_net.0.bias",
                     "dynamics.modal_drive_net.2.weight", "dynamics.modal_drive_net.2.bias"]
    # TRN：动作搬运增益 G 在最后（只在 action_transport 打开时有）
    if getattr(model.dynamics.config, "action_transport", "off") != "off":
        expected += ["dynamics.transport.gain"]
    # INV：读入读出互逆时 p_in/p_out 换成参数化容器（model.InverseReadIn/InverseReadOut），参数名跟着取法变
    expected += {"off": ["p_in.weight", "p_in.bias", "p_out.weight", "p_out.bias"],
                 "a": ["p_in.basis", "p_in.bias", "p_out.bias"],
                 "b": ["p_in.basis", "p_in.log_scale", "p_in.bias", "p_out.free", "p_out.bias"]}[getattr(model, "readout_inverse", "off")]
    # PAINT：BE 固定带画图部分，不建自由读出 G；画图部分的参数在最后
    if bounded != "off":
        expected = [n for n in expected if n != "p_out.free"]+["painter."+n for n in painter_parameter_names(
            model.painter_spec["layers"], getattr(model, "action_response", "off") != "off",   # B1：Linear_S 在画图部分最后
            **({} if lifted == "off" else dict(flow=True)))]                                     # LF：流读出 G 没有画图门和时长输入
    # METHOD 开关一：粗尺度损失的头在最后（关时没有）
    if getattr(model, "coarse_head", None) is not None:
        expected += ["coarse_head.weight", "coarse_head.bias"]
    # SSTR2：块内一阶矩的读入矩阵在最后（dg 关时没有）
    if getattr(model, "moment_reader", None) is not None:
        expected += ["moment_reader.gain"]
    # CTX / CTX32：上下文编码器与调制模块建在所有别的参数之后（model.py：关时不建、属性为 None，参数表和以前逐位相同）。
    # 2026-12-20 vast 学习曲线冒烟：此前漏列，ctx32 的 run.py calibrate 在这里报 "parameter names/order" 后退出。
    for name in ("scene_encoder", "scene_modulation"):
        module = getattr(model, name, None)
        if module is not None:
            expected += [f"{name}.{n}" for n, _ in module.named_parameters()]
    parameters = list(model.named_parameters())
    if [n for n, _ in parameters] != expected or len({id(p) for _, p in parameters}) != len(expected):
        raise ValueError("complete predictor parameter names/order must remain unchanged and unique")
    device = parameters[0][1].device
    # PERF1: the finiteness of all parameters is read back once when every parameter passes its metadata checks; any
    # failure goes through the former per-parameter loop, which raises the same error naming the same first parameter
    if not (all(parameter.requires_grad and parameter.dtype == torch.float32 and parameter.device == device
                and parameter.layout == torch.strided and not parameter.is_meta and not torch.is_inference(parameter)
                for _, parameter in parameters) and _all_finite(p for _, p in parameters)):
        for name, parameter in parameters:
            if (not parameter.requires_grad or parameter.dtype != torch.float32 or parameter.device != device
                or parameter.layout != torch.strided or parameter.is_meta or torch.is_inference(parameter)
                or not torch.isfinite(parameter).all()):
                raise ValueError(f"{name} must be an unfrozen finite model float32 parameter")
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("model must use CPU or available CUDA")
    buffers = list(model.buffers())
    if not (all(b.device == device and not b.requires_grad for b in buffers) and _all_finite(buffers)):
        for buffer in buffers:
            if buffer.device != device or buffer.requires_grad or not torch.isfinite(buffer).all():
                raise ValueError("fixed buffers must stay finite, fixed and on model device")
    model.spectrum._working_buffers()
    return parameters

def moment_reader_calls(model) -> int | None:
    """SSTR2：读入 moment_reader 在开着梯度时被调过几次（dg 关时 None）。"""
    reader = getattr(model, "moment_reader", None)
    return None if reader is None else reader.grad_calls

def unused_moment_gradient(model, calls_before: int | None) -> None:
    """SSTR2（Codex P1-1）：这一步一次也没调矩读入（无一致性、标定预训练、TF 不带多分辨率项）时 Λ 没有梯度，记成 0：
    AdamW（weight_decay = 0）下 Λ 逐位不动、状态照常覆盖全部参数，参数名单和检查点不变。调过读入却没拿到梯度的照旧由
    缺失梯度检查报错。"""
    reader = getattr(model, "moment_reader", None)
    if reader is not None and reader.grad_calls == calls_before and reader.gain.grad is None:
        reader.gain.grad = torch.zeros_like(reader.gain)

def make_optimizer(model: POJEPA) -> torch.optim.AdamW:
    """全部完整预测参数使用固定 AdamW，不包含 encoder、buffer 或 raw 特征。
    LRDIV：登记的 lr 是 registered_lr()（默认 1e-3；学习率除数 d 下 1e-3/d），其余超参不变。"""
    parameters = _parameters(model)
    return torch.optim.AdamW([p for _, p in parameters], lr=registered_lr(), betas=(.9, .999), eps=1e-8, weight_decay=0)

def _optimizer(model: POJEPA, optimizer: torch.optim.AdamW) -> list:
    """更新/保存恢复共用覆盖核验：固定标准选项、同一对象顺序和有限已有状态。"""
    parameters = _parameters(model)
    if type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups) != 1:
        raise ValueError("optimizer must be the single-group AdamW from make_optimizer")
    actual = optimizer.param_groups[0]["params"]
    if [id(p) for p in actual] != [id(p) for _, p in parameters]:
        raise ValueError("optimizer must cover all predictor parameters once in original order")
    fixed = dict(lr=registered_lr(), betas=(.9, .999), eps=1e-8, weight_decay=0, amsgrad=False,   # LRDIV：按当前除数核
                 maximize=False, foreach=None, capturable=False, differentiable=False, fused=None)
    if any(optimizer.defaults.get(k) != v or optimizer.param_groups[0].get(k) != v for k, v in fixed.items()):
        raise ValueError("AdamW configuration differs from fixed first-round defaults")
    _optimizer_finite(optimizer)
    return parameters

def _all_finite(tensors) -> bool:
    """PERF1: torch.isfinite(t).all() of every tensor, read back once (one device sync instead of one per tensor)."""
    tensors = list(tensors)
    if not tensors:
        return True
    by_device = {}
    for t in tensors:
        by_device.setdefault(t.device, []).append(torch.isfinite(t).all())
    return all(bool(torch.stack(flags).all()) for flags in by_device.values())


def _checked_grad_max(parameters) -> float:
    """max |grad| over all parameters after the missing / nonfinite gradient checks (PERF1: one device read when every
    gradient is present and finite; otherwise the former per-parameter loop raises the same first error)."""
    grads = [p.grad for _, p in parameters]
    if all(g is not None for g in grads) and _all_finite(grads):
        return max(0., torch.stack([g.detach().abs().max() for g in grads]).max().item())
    grad_max_abs = 0.
    for name, parameter in parameters:
        if parameter.grad is None:                               # ACTS1-fix2: a missing gradient is no divergence
            raise ValueError(f"required predictor gradient missing: {name}")
        if not torch.isfinite(parameter.grad).all():
            raise ValueError(f"required predictor gradient nonfinite: {name}")
        grad_max_abs = max(grad_max_abs, parameter.grad.detach().abs().max().item())
    return grad_max_abs


def _optimizer_finite(optimizer: torch.optim.AdamW) -> None:
    """有限参数/grad不足以保证AdamW二阶矩有限；每次step后显式核查实际state。"""
    if _all_finite(v for state in optimizer.state.values() for v in state.values() if isinstance(v, Tensor)):
        return
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, Tensor) and not torch.isfinite(value).all():
                raise ValueError("AdamW state contains nonfinite values; stop without rollback")

def _batch(batch: TrainingBatch, model: POJEPA) -> None:
    """在zero_grad/Phi前核冻结raw、精确监督查询、端点与固定来源，绝不静默detach。"""
    if not isinstance(batch, TrainingBatch):
        raise TypeError("batch must be TrainingBatch")
    if not isinstance(batch.transfer, SpatialTransfer) or not isinstance(batch.controls, ActionSegments):
        raise TypeError("batch requires SpatialTransfer and ActionSegments")
    batch.transfer.__post_init__()
    device = model.p_in.weight.device
    for name in ("raw_z", "raw_target"):
        raw = getattr(batch, name)
        _temporal_raw_contract(raw, name)
        if raw.requires_grad or raw.grad_fn is not None:
            raise ValueError("prepared raw features must be frozen without upstream graph")
        if raw.device != device or raw.shape != batch.raw_z.shape:
            raise ValueError("raw input/target must share exact shape and model device")
    b, n, e = batch.raw_z.shape
    if n != batch.transfer.source.height*batch.transfer.source.width or e != model.encoder_dim:
        raise ValueError("raw N/E must match source grid/model")
    for name in ("duration", "tau", "sigma"):
        _temporal_time_contract(getattr(batch, name), name, b)
    if not torch.equal(batch.duration, batch.tau+batch.sigma):
        raise ValueError("supervised duration must equal original float64 tau+sigma")
    values = batch.controls.u_values
    if (not isinstance(values, Tensor) or values.device != device or values.is_nested
        or values.layout != torch.strided or torch.is_inference(values)):
        raise ValueError("controls must use ordinary model-device values")
    validate_action_segments(batch.controls, query_duration=batch.duration)
    batch.controls.control_spec.__post_init__()
    split_action_segments(batch.controls, tau=batch.tau, sigma=batch.sigma)
    for name in ("observed_time_seconds", "target_time_seconds"):
        value = getattr(batch, name)
        if (not isinstance(value, Tensor) or value.is_nested or value.layout != torch.strided
            or value.dtype != torch.float64 or value.device.type != "cpu" or value.shape != (b,)
            or value.requires_grad or torch.is_inference(value) or not torch.isfinite(value).all()):
            raise ValueError("observed/target physical seconds must be finite CPU float64[B] without graph")
    endpoint = batch.observed_time_seconds+batch.duration*batch.controls.control_spec.control_period_seconds
    if (not torch.equal(batch.observed_time_seconds, batch.controls.source_origin_seconds)
        or not torch.equal(batch.target_time_seconds, endpoint)
        or torch.any(batch.target_time_seconds <= batch.observed_time_seconds)):
        raise ValueError("prepared endpoint pairing is not exactly representable/consistent")
    if (type(batch.sample_ids) is not tuple or len(batch.sample_ids) != b
        or any(type(s) is not str or not s.strip() for s in batch.sample_ids)):
        raise ValueError("batch needs one nonempty sample ID per row")
    _provenance(batch.provenance)

# SEG：分段真值监督只接这两个损失标签（po_jepa_full、transformer_consistency 用 full，po_jepa_space_only 用 space_only）
SEGMENT_TRUTH_LABELS = ("full", "space_only")
# LF：时间一致性由结构保证（losses.TIME_CONSISTENCY_SOURCES 的 "structure"）只接这两个训练标签
TIME_CONSISTENCY_STRUCTURE_LABELS = ("full", "no_consistency")
# METHOD 开关一：粗尺度损失接 po_jepa_full（full）和 po_jepa_no_consistency（no_consistency）；开关二只接 full（要有一致性项）
COARSE_STATE_LABELS = ("full", "no_consistency")
PAINTER_STOP_LABELS = ("full",)
# CNORM 开关二：均衡分母只接有一致性项的条件；no_consistency 在内是因为标定（calibrate）先用它只训 JEPA，再按同一 LossConfig
# 量两项一致性的梯度（λ = 0，它自己的训练不受影响）
CONSISTENCY_NORMALIZATION_LABELS = ("full", "no_consistency", "time_only", "space_only")
# SSTR：尺度不变空间项只接这两个训练标签（no_consistency 在内是因为标定先用它只训 JEPA，再按同一 LossConfig 量空间项的梯度；
# 它自己的 λ_s = 0，训练不受影响）
SPACE_INVARIANT_LABELS = ("full", "no_consistency")
# MRES：多分辨率对照臂只接 no_consistency 这个损失标签（po_jepa_no_consistency 和 matched_transformer 都用它；
# po_jepa_full 的 8×8 粗支已经由空间一致性训练，不加）
MULTIRES_LABELS = ("no_consistency",)


def add_coarse_state(losses: dict, model, latent, batch: TrainingBatch, config: LossConfig) -> dict:
    """METHOD 开关一：λ_g > 0 时把 λ_g·L_c 加进 total（coarse_code.coarse_state_loss），日志多 coarse_state、weighted_coarse 两格；
    λ_g = 0 时原样返回。latent = JEPA 项那次 direct 的 (Y_0, Y_T)（时间支路的 temporal.direct_latent，或跳过时间支路时
    long_branch_prediction 带出的那一对），不另做前向。"""
    if not config.coarse_state_weight > 0:
        return losses
    if getattr(model, "coarse_head", None) is None or latent is None:
        raise ValueError("the coarse state loss needs a model with the coarse head and the direct branch's latent states")
    from po_jepa.coarse_code import coarse_state_loss
    start, end = latent
    grid = batch.transfer.source
    loss = coarse_state_loss(model, start, end, batch.raw_z, batch.raw_target, grid.height, grid.width)
    weighted = float(config.coarse_state_weight)*loss.to(dtype=torch.float64)
    return dict(losses, coarse_state=loss, weighted_coarse=weighted, total=losses["total"]+weighted)


def multires_term(model, batch: TrainingBatch, config: LossConfig) -> tuple:
    """MRES：(L_8, μ·L_8)。L_8 = losses.multires_jepa_loss（粗网格预测对池化真值的 JEPA 距离，ReducedLoss），
    μ·L_8 为 float64 零维张量。R 取训练批的 batch.transfer（16→8 平均池化，空间一致性用的同一个），动作和时长取 batch.controls、
    batch.duration（和空间一致性的粗支一样不切动作）。主结构和 TF 共用；不乘一致性预热 w(s)（它是真值监督项，不是一致性项）。"""
    term = multires_jepa_loss(model, batch.raw_z, batch.raw_target, batch.controls, batch.duration, batch.transfer, config=config)
    weighted = float(config.multires_weight)*term.mean.to(dtype=torch.float64)
    if not torch.isfinite(weighted):
        raise ValueError("weighted multi-resolution JEPA term must be finite")
    return term, weighted


def add_multires(losses: dict, model, batch: TrainingBatch, config: LossConfig) -> dict:
    """MRES：μ > 0 时把 μ·L_JEPA(Φ(RZ), RZ*) 加进 total，日志多 multires_jepa、weighted_multires 两格；μ = 0 时原样返回（不多做前向）。"""
    if not config.multires_weight > 0:
        return losses
    term, weighted = multires_term(model, batch, config)
    return dict(losses, multires_jepa=term.mean, weighted_multires=weighted, total=losses["total"]+weighted)


def backward_total(losses: dict, parameters: list, config: LossConfig) -> None:
    """总损失反传。METHOD 开关二 painter_consistency="stop" 时分两次：先反传一致性以外的各项（JEPA、分段真值、粗尺度，
    画图部分照常拿梯度），再把加权一致性 λ_t·w·L_time + λ_s·w·L_space 只对画图部分以外的参数求梯度、加上去。
    一致性的数值、λ 和它对动力学、读入的梯度都不变（画图部分在一致性支路里照常前向，只是当常函数，梯度照样穿过它流到 Y）；
    画图部分只受预测项的梯度。默认 "pass" 时就是 losses["total"].backward()。"""
    if config.painter_consistency == "pass":
        losses["total"].backward()
        return
    consistency = losses["weighted_time"]+losses["weighted_space"]
    rest = losses["jepa"].to(dtype=torch.float64)
    for name in ("weighted_segment", "weighted_coarse", "weighted_multires"):
        if name in losses:
            rest = rest+losses[name]
    rest.backward(retain_graph=True)
    others = [p for name, p in parameters if not name.startswith("painter.")]
    if len(others) == len(parameters):
        raise ValueError("painter_consistency 'stop' needs a model with a painter")
    if not consistency.requires_grad:      # SPEED：两支一致性都没算（权重 0）时没有一致性梯度
        return
    for parameter, grad in zip(others, torch.autograd.grad(consistency, others, allow_unused=True)):
        if grad is not None:
            parameter.grad = grad if parameter.grad is None else parameter.grad+grad

def add_segment_truth(losses: dict, temporal, raw_target: Tensor, config: LossConfig, scale: float) -> dict:
    """SEG：β > 0 时把 w(s)·β·L_JEPA(Φ_Π(Z), Z*) 加进 total，日志多 segment_jepa、weighted_segment 两格；β = 0 时原样返回。

    temporal 是时间一致性支路同一次的预测（TemporalPredictions / PartitionPredictions），不另做前向。"""
    if not config.segment_truth_weight > 0:
        return losses
    from po_jepa.rollout_supervision import segment_truth_term
    segment, weighted = segment_truth_term(temporal, raw_target, config=config, consistency_scale=scale)
    return dict(losses, segment_jepa=segment.mean, weighted_segment=weighted, total=losses["total"]+weighted)

def consistency_warmup_scale(config: LossConfig, completed_steps: int) -> float:
    """v4 式17 的 w(s)=min(1,s/W)，s 为本次更新前已完成的步数；W=0 时恒为 1。"""
    warmup = config.consistency_warmup_updates
    return 1.0 if warmup == 0 else min(1.0, completed_steps/warmup)

def train_step(model: POJEPA, optimizer: torch.optim.AdamW, batch: TrainingBatch,
               *, loss_config: LossConfig, completed_steps: int,
               condition: str = "full") -> TrainingStepResult:
    """式14—17/算法1：同模型五次完整 Phi，一次联合 backward 与 AdamW 更新。

    调用者先 train() 并启用梯度；核 batch、双正/双零条件及参数覆盖后
    zero_grad(set_to_none=True)。JEPA 复用时间长支 direct，标签仅入停止
    标签梯度的距离；时空两侧/中间反馈保留图，无跨步缓存。
    loss 或必需梯度非有限/缺失则不 step；step 后参数/AdamW 状态非有限
    立即失败，保留异常状态，不回滚或重试。成功才+1并返回六项 Python 日志。
    不切模式、设种子或训练 encoder；合法零梯度不要求参数必变。
    """
    _count(completed_steps, "completed_steps")
    _loss_config(loss_config, condition)
    parameters = _optimizer(model, optimizer)
    if not all(part.training for part in model.modules()) or not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("caller must explicitly model.train() with gradient mode enabled outside inference")
    _batch(batch, model)
    optimizer.zero_grad(set_to_none=True)
    moment_calls = moment_reader_calls(model)
    # SPEED（AUDIT1 #19）：前向期间只依赖参数的分解（互逆 QR、BE/谱上限的奇异向量）每次更新只算一次（update_cache）
    with update_cache.parameter_maps_once():
        losses, need_time, need_space = _forward_losses(model, batch, loss_config, completed_steps)
    if any(value is not None and not torch.isfinite(value) for value in losses.values()):
        raise ValueError("all six training losses must be finite before backward")
    # METHOD 开关二：一致性的梯度是否进画图部分（默认 "pass"：就是 losses["total"].backward()）
    backward_total(losses, parameters, loss_config)
    unused_moment_gradient(model, moment_calls)
    grad_max_abs = _checked_grad_max(parameters)
    grad_norm = clip_gradients([p for _, p in parameters], loss_config.grad_clip_norm)
    scheduled_step(optimizer, loss_config, completed_steps)
    if not _all_finite([p for _, p in parameters]):
        raise ValueError("updated parameter is nonfinite; stop without rollback")
    _optimizer_finite(optimizer)
    return TrainingStepResult(completed_steps+1, {k: None if value is None else value.detach().item() for k, value in losses.items()},
                              grad_max_abs, grad_norm)

# SPEED（AUDIT1 #19）：权重为 0 的一致性支路不算。为 False 时照旧全算（等价性测试用它对照）。
SKIP_ZERO_WEIGHT_BRANCHES = True

def consistency_branches_needed(loss_config: LossConfig) -> tuple:
    """(要不要算时间一致性支路, 要不要算空间一致性支路)。权重 λ_t、λ_s 为 0 的那一支对 total 和梯度的贡献恰为 0，不算
    （前提：原来那一支的前向和反传都有限；有限时 total、梯度、AdamW 状态相同。原来那一支出现 inf/NaN 时旧代码会报错停下，
    跳过后不再计算、也不再报这个错。输入合同检查照做，见 _forward_losses）；
    分段真值监督（β > 0）要用时间支路同一次的预测，那时时间支路照算。SKIP_ZERO_WEIGHT_BRANCHES 为 False 时两支都算。"""
    if not SKIP_ZERO_WEIGHT_BRANCHES:
        return True, True
    return (loss_config.time_weight > 0 or loss_config.segment_truth_weight > 0), loss_config.space_weight > 0

def phi_calls_per_update(loss_config: LossConfig, duration: Tensor, sample_ids: tuple, step: int) -> int:
    """train_step 一次更新的完整 Φ 次数（读出次数核对用，乘每次 Φ 的读出数）：时间支路算时 temporal_phi_calls
    （二等分 3，多段切分 1 + Σ 2^k），不算时只有长支 1 次；空间支路算时 2 次，不算时 0。"""
    need_time, need_space = consistency_branches_needed(loss_config)
    # MRES：多分辨率对照臂多 1 次（粗网格上的直接预测）
    return ((temporal_phi_calls(loss_config, duration, sample_ids, step) if need_time else 1)+(2 if need_space else 0)
            +(1 if loss_config.multires_weight > 0 else 0))

def long_branch_prediction(model: POJEPA, raw_z: Tensor, controls: ActionSegments, tau: Tensor, sigma: Tensor, grid, *,
                           keep_latent: bool = False):
    """时间一致性支路的长支 direct = Φ(Z, u1⊕u2, τ+σ)，和 temporal_predictions、partition_predictions 里的 direct
    同一套运算（动作在 τ 处切开再拼回去），逐位相同（tests/test_speed_update_cache.py 核）。只算这一次 Φ。
    METHOD 开关一：keep_latent=True 时返回 (direct, (Y_0, Y_T))（losses._direct_prediction，同一个内核，direct 逐位相同）。"""
    _temporal_raw_contract(raw_z, "raw_z")
    _temporal_time_contract(tau, "tau", raw_z.shape[0])
    _temporal_time_contract(sigma, "sigma", raw_z.shape[0])
    pair = split_action_segments(controls, tau=tau, sigma=sigma)
    joined = concatenate_action_segments(pair.first, pair.second)
    if keep_latent:
        from po_jepa.losses import _direct_prediction
        return _direct_prediction(model, raw_z, joined, tau+sigma, grid, True)
    return model(raw_z, joined, tau+sigma, grid)

def _spatial_reference(batch: TrainingBatch, loss_config: LossConfig) -> dict:
    """SSTR：尺度不变空间项要真实未来定 ε_inv 的尺度，这时给 spatial_predictions 传 raw_target；默认 squared 时为空（调用和以前逐字相同）。"""
    return dict(raw_target=batch.raw_target) if loss_config.space_consistency_form == "invariant" else {}

def _forward_losses(model: POJEPA, batch: TrainingBatch, loss_config: LossConfig, completed_steps: int) -> tuple:
    """train_step 的前向：返回 (losses, need_time, need_space)。losses 的六个键不变；没算的一致性支路
    time/space 记 None（和 matched_transformer 的日志相同），weighted_time/weighted_space 记 0。"""
    need_time, need_space = consistency_branches_needed(loss_config)
    temporal = time = space = None
    if need_time:
        # S28b：时间一致性按 loss_config.temporal_partition 选二等分或多段切分（k 由 completed_steps 和样本 ID 定）；JEPA 仍用长支 direct。
        # METHOD 开关一：粗尺度损失要 direct 那次的状态场（不开时不传，调用和以前逐字相同）
        extra = dict(keep_direct_latent=True) if loss_config.coarse_state_weight > 0 else {}
        temporal, time = time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                          config=loss_config, step=completed_steps, sample_ids=batch.sample_ids, **extra)
        direct = temporal.direct
        latent = temporal.direct_latent
    else:
        # Codex SPEED1 P3：被跳过的时间支路原来顺带做的输入合同检查照做（都很便宜）：输入尺度 s² > 0（常量输入拒绝），
        # 多段切分时 τ == σ 且每个时长都有合法的切分层级
        input_scale(batch.raw_z)
        if loss_config.temporal_partition != "bisection":
            if not torch.equal(batch.tau, batch.sigma):
                raise ValueError("dyadic temporal partition requires the equal-halves query tau == sigma == T/2")
            dyadic_levels(batch.tau+batch.sigma, batch.sample_ids, step=completed_steps)
        if loss_config.coarse_state_weight > 0:
            direct, latent = long_branch_prediction(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                                    keep_latent=True)
        else:
            direct, latent = long_branch_prediction(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source), None
    jepa = jepa_distance(direct, batch.raw_target, config=loss_config)
    if need_space:
        spatial = spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer,
                                      **_spatial_reference(batch, loss_config))
        space = spatial_consistency_loss(spatial, config=loss_config)
    scale = consistency_warmup_scale(loss_config, completed_steps)
    if need_time and need_space:
        total = weighted_total_loss(jepa, time, space, config=loss_config, consistency_scale=scale)
        losses = dict(jepa=jepa.mean, time=time.mean, space=space.mean, weighted_time=total.weighted_time,
                      weighted_space=total.weighted_space, total=total.total)
    else:
        # 没算的一支以“权重 0 × 0”占位，交给同一个 weighted_total_loss 做全部核对和求和：
        # 原来是 jepa64 + 0·L_t + 0·L_s，现在是 jepa64 + 0·0 + 0·L_s 之类，值逐位相同，那一支对梯度的贡献本来就恰为 0
        zero = jepa.mean.new_zeros((), dtype=torch.float64)
        placeholder = ReducedLoss(zero.new_zeros(1), zero)
        total = weighted_total_loss(jepa, time if need_time else placeholder, space if need_space else placeholder,
                                    config=loss_config, consistency_scale=scale)
        losses = dict(jepa=jepa.mean, time=time.mean if need_time else None, space=space.mean if need_space else None,
                      weighted_time=total.weighted_time, weighted_space=total.weighted_space, total=total.total)
    # SEG：分段真值监督（默认 β = 0，不动 losses）
    losses = add_segment_truth(losses, temporal, batch.raw_target, loss_config, scale)
    # METHOD 开关一：粗尺度状态损失（默认 λ_g = 0，不动 losses）
    losses = add_coarse_state(losses, model, latent, batch, loss_config)
    # MRES：多分辨率对照臂的粗网格 JEPA 项（默认 μ = 0，不动 losses）
    losses = add_multires(losses, model, batch, loss_config)
    return losses, need_time, need_space

BASE_LR = 1e-3

def lr_divisor() -> int:
    """LRDIV：学习率除数 d（checks.lr_divisor，环境变量 PO_JEPA_LR_DIVISOR，默认 1）。checks 导入本模块，所以在这里才导入它。"""
    from . import checks
    return checks.lr_divisor()

def registered_lr() -> float:
    """LRDIV：优化器登记的学习率 = 日程峰值：默认 BASE_LR（1e-3，和以前逐位相同），除数 d 下 BASE_LR/d。
    make_optimizer、_optimizer 的核验、Transformer 和只有画图部分的优化器都用它，所以两边登记值、核验值永远一致。"""
    divisor = lr_divisor()
    return BASE_LR if divisor == 1 else BASE_LR/divisor

def scheduled_lr(config: LossConfig, completed_steps: int) -> float:
    """v5：第 completed_steps 次更新（从 0 计）使用的学习率。

    前 W=lr_warmup_updates 次线性预热到 1e-3，然后在剩下的 S-W 次内余弦衰减到 lr_min（S=lr_decay_updates），
    之后保持 lr_min；S=0 时（预热后）恒为 1e-3。
    LRDIV：除数 d 不是 1 时整条日程除以 d（峰值 1e-3/d、地板 lr_min/d，预热、衰减步数不变）：先按原式算出这一步的值再除以 d，
    d = 1 时直接返回原式的值（逐位不变）。
    """
    divisor = lr_divisor()
    value = _undivided_lr(config, completed_steps)
    return value if divisor == 1 else value/divisor

def _undivided_lr(config: LossConfig, completed_steps: int) -> float:
    """scheduled_lr 在 d = 1 时的原式（v5 起未改）。"""
    warmup, total = config.lr_warmup_updates, config.lr_decay_updates
    if completed_steps < warmup:
        return BASE_LR*(completed_steps+1)/warmup
    if total == 0:
        return BASE_LR
    progress = min(completed_steps-warmup, total-warmup)/(total-warmup)
    return config.lr_min+(BASE_LR-config.lr_min)*.5*(1+math.cos(math.pi*progress))

def scheduled_step(optimizer: torch.optim.AdamW, config: LossConfig, completed_steps: int) -> None:
    """v5：只在这一次 step 内把 lr 设为调度值，之后恢复登记的 1e-3（LRDIV：恢复登记值 registered_lr()，除数 d 下 1e-3/d）。

    AdamW 的 lr 不进入动量状态，所以调度是"步数的函数"、无额外状态：checkpoint、续训和
    固定超参核验都不受影响，续训从 completed_steps 自动接上同一条曲线。
    """
    group = optimizer.param_groups[0]
    registered = group["lr"]
    group["lr"] = scheduled_lr(config, completed_steps)
    try:
        optimizer.step()
    finally:
        group["lr"] = registered

def clip_gradients(parameters: list, max_norm: float) -> float:
    """v4：返回裁剪前的全局梯度 L2 范数；max_norm>0 时按该阈值整体缩放梯度，0 时只计算不裁剪。"""
    if max_norm > 0:
        return float(torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True))
    return math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in parameters))

def consistency_gradient_norms(model: POJEPA, batch: TrainingBatch, *, loss_config: LossConfig,
                               step: int | None = None) -> dict:
    """v4 式 lambda 标定：同一批次、与 train_step 相同的五次 Phi，分别求三项对全部参数的梯度范数。

    不更新参数、不写 optimizer；仅用于训练前在初始化状态下标定 lambda_t/lambda_s。
    S28b：step 是这批在查询序列里的序号（= train_step 的 completed_steps）；多段切分时必须给，用来抽和训练同一串 k。
    """
    return consistency_gradients(model, batch, loss_config=loss_config, step=step)[0]

def consistency_gradients(model: POJEPA, batch: TrainingBatch, *, loss_config: LossConfig,
                          step: int | None = None) -> tuple[dict, tuple[str, ...], dict]:
    """MON：consistency_gradient_norms 的本体，另把三项各自的逐参数梯度交回，供训练监测按参数分组（runtime/monitors.py）。

    返回 (范数字典, 参数名, {"jepa"/"time"/"space": 与参数名同序的梯度元组，未用到的参数为 None})；
    范数字典和以前逐位相同（同一段代码）。梯度已脱离计算图，不进 .grad、不改参数和优化器。
    """
    named = _parameters(model)
    parameters = [p for _, p in named]
    _batch(batch, model)
    if loss_config.time_consistency == "structure":
        # LF：时间一致性由结构保证，不算时间支路（按构造为 0，梯度只是舍入）：time 记 0、grad_time 记 0、逐参数梯度全为 None。
        # JEPA 用和 train_step 同一个长支 direct
        direct = long_branch_prediction(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source)
        time = None
    else:
        temporal, time = time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                          config=loss_config, step=step, sample_ids=batch.sample_ids)
        time = time.mean
        direct = temporal.direct
    jepa = jepa_distance(direct, batch.raw_target, config=loss_config).mean
    spatial = spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer,
                                  **_spatial_reference(batch, loss_config))
    space = spatial_consistency_loss(spatial, config=loss_config).mean
    result = dict(jepa=jepa.item(), time=0. if time is None else time.item(), space=space.item())
    gradients = {}
    for name, loss in (("jepa", jepa), ("time", time), ("space", space)):
        if loss is None:   # LF：时间支路不算
            result["grad_"+name], gradients[name] = 0., tuple(None for _ in parameters)
            continue
        grads = torch.autograd.grad(loss, parameters, retain_graph=name != "space", allow_unused=True)
        result["grad_"+name] = math.sqrt(sum(float(g.double().square().sum()) for g in grads if g is not None))
        gradients[name] = grads
    return result, tuple(n for n, _ in named), gradients

def _native_config(value):
    """配置持久化为原生快照；合法Real按实际消费float精度转换，不pickle配置类。"""
    if type(value) is dict:
        return {k: _native_config(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_native_config(v) for v in value)
    if isinstance(value, Real) and not isinstance(value, bool) and type(value) is not int:
        converted = float(value)
        if not math.isfinite(converted) or (value > 0 and converted == 0):
            raise ValueError("configuration value is not representable at consumption precision")
        return converted
    return _plain(value)

def _model_config(model: POJEPA) -> dict:
    """保存当前projection/graph/dynamics/integrator原生配置，固定buffer另逐值核查。"""
    from po_jepa.model import ProjectionConfig
    projection = ProjectionConfig(model.encoder_dim, model.dynamic_dim, readout=model.readout,
                                  readout_inverse=getattr(model, "readout_inverse", "off"))
    for config in (model.spectrum.config, model.dynamics.config, model.integrator):
        config.__post_init__()
    snapshot = asdict(projection)
    # S28b 的零初始化写过 readout_init（Xavier 不写）；CLEAN 删掉零初始化后只剩 Xavier，快照照旧没有这个键
    # INV：同理，默认的 off 不进快照；互逆写进去（a、b 和关三种检查点互相读不进来，参数名也不同）
    if snapshot["readout_inverse"] == "off":
        del snapshot["readout_inverse"]
    dynamics = asdict(model.dynamics.config)
    # C3：默认的 complement="none" 不进快照（C-2 及以前的检查点 model_config 逐键不变、照样能读）；方案 B 写进去，两种检查点不会互相读错
    if dynamics.get("complement") == "none":
        del dynamics["complement"]
    # STAB 的 spectral_cap、damping_floor 只在打开时写过快照；CLEAN 删掉 STAB 后配置里没有这两项，快照照旧没有这两个键
    # METHOD 开关四：同理，默认的 0（截断处不收拢）不进快照；打开时写进去，两种检查点不会互相读错
    if dynamics.get("cutoff_taper") == 0:
        del dynamics["cutoff_taper"]
    # CNORM 开关三：同理，默认的 "mean"（补空间用截掉特征值的均值）不进快照；"unit" 写进去，两种检查点不会互相读错
    if dynamics.get("complement_eigenvalue") == "mean":
        del dynamics["complement_eigenvalue"]
    # LF：同理，默认的 "off"（现结构）不进快照；"on"/"drive" 写进去，两种检查点不会互相读错（参数形状也不同）
    if dynamics.get("lifted_flow") == "off":
        del dynamics["lifted_flow"]
    # TRN：同理，默认的 "off"（不搬运）不进快照；"periodic"/"zero" 写进去，两种检查点不会互相读错（多一个参数）
    if dynamics.get("action_transport") == "off":
        del dynamics["action_transport"]
    # CTX：同理，默认的 "off" 不进快照（以前的检查点 model_config 逐键不变）；打开时连同完整的场景规格（帧数 K、时间开关、
    # ξ 维数、编码器宽度）写进 projection.scene——ctx4 和 ctx8 的参数形状相同，只靠这个键才不会互相读错
    if dynamics.get("scene_modulation") == "off":
        del dynamics["scene_modulation"]
    if getattr(model, "scene_spec", None) is not None:
        snapshot["scene"] = dict(model.scene_spec)
    # BE：同理，关时（"off"，四个数必是默认值，DynamicsConfig 核过）不进快照；打开时结构和四个数全写进去
    if dynamics.get("bounded_expansion") == "off":
        from po_jepa.dynamics import BOUNDED_EXPANSION_NUMBERS
        for name in ("bounded_expansion", *BOUNDED_EXPANSION_NUMBERS):
            del dynamics[name]
    # PAINT：画图部分的固定规格写进快照（只有 BE 有；不带画图部分的旧 BE 检查点因此和本版互相读不进来）
    if getattr(model, "painter", None) is not None:
        snapshot["painter"] = dict(model.painter_spec, frequencies=list(model.painter_spec["frequencies"]))   # SCALE：按模型实际的规格
    # METHOD 开关一：带粗尺度损失头的模型写上区块数和码维数（关时没有这个键；粗码本身是 buffer，读入时逐值核对）
    if getattr(model, "coarse_head", None) is not None:
        from po_jepa.coarse_code import COARSE_CELLS
        snapshot["coarse"] = dict(cells=COARSE_CELLS, dims=int(model.coarse_head.out_features))
    return _native_config(dict(projection=snapshot, graph=asdict(model.spectrum.config),
        dynamics=dynamics, integrator=asdict(model.integrator)))

def _optimizer_config(optimizer: torch.optim.AdamW) -> dict:
    """记录实际defaults和组配置；真实参数顺序另存名称，不以数量替代归属。"""
    return _native_config(dict(defaults=optimizer.defaults,
        param_groups=[{k: v for k, v in group.items() if k != "params"} for group in optimizer.param_groups]))

def _cpu_tree(value):
    """只在显式checkpoint保存时取无图CPU快照，不给每个训练步复制整套状态。"""
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if type(value) is dict:
        return {k: _cpu_tree(v) for k, v in value.items()}
    if type(value) in (tuple, list):
        return type(value)(_cpu_tree(v) for v in value)
    return _plain(value)

def _byte_state(state: Tensor, name: str) -> None:
    """RNG状态必须普通CPU ByteTensor，实际长度/内容由隔离generator验证。"""
    if (not isinstance(state, Tensor) or state.is_nested or state.layout != torch.strided
        or state.device.type != "cpu" or state.dtype != torch.uint8 or state.ndim != 1
        or state.numel() == 0 or state.requires_grad or torch.is_inference(state)):
        raise ValueError(f"{name} must be an ordinary CPU ByteTensor vector")

def _sampling(value: dict) -> dict:
    """记录显式 prepared-batch 索引，独立 generator 由调用者按返回状态恢复。"""
    if type(value) is not dict or set(value) != {"kind", "next_batch_index", "query_generator_state"}:
        raise ValueError("sampling_state requires exactly explicit batch fields")
    if value["kind"] != "explicit_prepared_batches":
        raise ValueError("hidden data-loader/sampler state is outside E06")
    _count(value["next_batch_index"], "next_batch_index")
    state = value["query_generator_state"]
    if state is not None:
        _byte_state(state, "query_generator_state")
        torch.Generator(device="cpu").set_state(state)
    return dict(kind=value["kind"], next_batch_index=value["next_batch_index"],
                query_generator_state=None if state is None else state.clone())

def _runtime(device: torch.device) -> dict:
    """记录当前版本与实际单设备恢复环境，不保证跨后端数值一致。"""
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=str(np.__version__), device=str(device))

def _rng_state(device: torch.device) -> dict:
    """保存Python/NumPy legacy/Torch CPU与实际单CUDA状态，CPU任务不初始化GPU。"""
    algorithm, keys, position, has_gauss, cached = np.random.get_state(legacy=True)
    cuda = None
    if device.type == "cuda":
        cuda = dict(device_index=device.index, state=torch.cuda.get_rng_state(device).cpu())
    return dict(python=random.getstate(),
        numpy=dict(algorithm=str(algorithm), keys=[int(n) for n in keys], position=int(position),
                   has_gauss=int(has_gauss), cached_gaussian=float(cached)),
        torch_cpu=torch.get_rng_state(), cuda=cuda)

def _check_rng(rng: dict, device: torch.device) -> tuple:
    """用局部RNG对象预检，不改变全局状态；返回重建的NumPy legacy五元组。"""
    if type(rng) is not dict or set(rng) != {"python", "numpy", "torch_cpu", "cuda"}:
        raise ValueError("invalid RNG fields")
    python = rng["python"]
    if (type(python) is not tuple or len(python) != 3 or type(python[0]) is not int or python[0] != 3
        or type(python[1]) is not tuple or len(python[1]) != 625
        or any(type(n) is not int or not 0 <= n < 2**32 for n in python[1][:-1])
        or type(python[1][-1]) is not int or not 0 <= python[1][-1] <= 624
        or (python[2] is not None and (type(python[2]) is not float or not math.isfinite(python[2])))):
        raise ValueError("invalid Python native RNG state/cache")
    random.Random(0).setstate(python)
    numpy = rng["numpy"]
    if type(numpy) is not dict or set(numpy) != {"algorithm", "keys", "position", "has_gauss", "cached_gaussian"}:
        raise ValueError("invalid NumPy legacy RNG fields")
    if (numpy["algorithm"] != "MT19937" or type(numpy["keys"]) is not list or len(numpy["keys"]) != 624
        or any(type(n) is not int or not 0 <= n < 2**32 for n in numpy["keys"])
        or type(numpy["position"]) is not int or not 0 <= numpy["position"] <= 624
        or type(numpy["has_gauss"]) is not int or numpy["has_gauss"] not in (0, 1)
        or type(numpy["cached_gaussian"]) is not float or not math.isfinite(numpy["cached_gaussian"])):
        raise ValueError("invalid NumPy legacy RNG values/uint32 keys")
    legacy = (numpy["algorithm"], np.asarray(numpy["keys"], dtype=np.uint32), numpy["position"],
              numpy["has_gauss"], numpy["cached_gaussian"])
    np.random.RandomState(0).set_state(legacy)
    _byte_state(rng["torch_cpu"], "torch_cpu")
    torch.Generator(device="cpu").set_state(rng["torch_cpu"])
    cuda = rng["cuda"]
    if device.type == "cpu":
        if cuda is not None:
            raise ValueError("CPU checkpoint must not claim CUDA RNG state")
    else:
        if type(cuda) is not dict or set(cuda) != {"device_index", "state"} or type(cuda["device_index"]) is not int or cuda["device_index"] != device.index:
            raise ValueError("CUDA RNG must name the actual single training device")
        _byte_state(cuda["state"], "cuda RNG")
        torch.Generator(device=device).set_state(cuda["state"])
    return legacy

def _check_model_state(state: dict, model: POJEPA) -> None:
    """加载前严格核全部键/形状/dtype/有限值，固定Q/带宽须与显式构建者逐值一致。"""
    current, buffers = model.state_dict(), dict(model.named_buffers())
    if type(state) is not dict or state.keys() != current.keys():
        raise ValueError("model state keys mismatch")
    for name, value in state.items():
        expected = current[name]
        if (not isinstance(value, Tensor) or value.is_nested or value.layout != torch.strided
            or value.device.type != "cpu" or value.requires_grad or torch.is_inference(value)
            or value.shape != expected.shape or value.dtype != expected.dtype):
            raise ValueError(f"model state shape/dtype mismatch: {name}")
        if not torch.isfinite(value).all():                      # ACTS1-fix3: a checkpoint holding a non-finite value
            raise ValueError(f"model state is nonfinite: {name}")
        if name in buffers and not torch.equal(value, buffers[name].detach().cpu()):
            raise ValueError(f"fixed buffer mismatch: {name}")

def _check_optimizer_state(state: dict, optimizer: torch.optim.AdamW, parameters: list) -> None:
    """预检AdamW实际索引归属和moments；非capturable step仍按原生CPU规则恢复。"""
    if type(state) is not dict or set(state) != {"state", "param_groups"}:
        raise ValueError("invalid AdamW state structure")
    current = optimizer.state_dict()
    if not _same_native(state["param_groups"], current["param_groups"]) or type(state["state"]) is not dict:
        raise ValueError("AdamW parameter IDs/order/group configuration mismatch")
    indices = current["param_groups"][0]["params"]
    states = state["state"]
    if states and (set(states) != set(indices) or any(type(k) is not int for k in states)):
        raise ValueError("AdamW state must cover the actual parameter indices")
    for index, (_, parameter) in zip(indices, parameters):
        if not states:
            break
        item = states[index]
        if type(item) is not dict or set(item) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("AdamW state fields mismatch")
        for name, value in item.items():
            if (not isinstance(value, Tensor) or value.is_nested or value.layout != torch.strided
                or value.device.type != "cpu" or value.requires_grad or torch.is_inference(value)):
                raise ValueError("AdamW state must be ordinary CPU tensors in checkpoint")
            if not torch.isfinite(value).all():                  # ACTS1-fix3
                raise ValueError("AdamW state in checkpoint is nonfinite")
            if name == "step":
                if value.shape != () or value.dtype not in (torch.float32, torch.float64) or value.item() < 0 or not value.item().is_integer():
                    raise ValueError("AdamW step must be a nonnegative integer-valued scalar")   # ACTS1-fix3: finite checked above
            elif value.shape != parameter.shape or value.dtype != parameter.dtype:
                raise ValueError("AdamW moment shape/dtype mismatch")
            if name == "exp_avg_sq" and torch.any(value < 0):
                raise ValueError("AdamW second moment must be nonnegative")

def save_training_checkpoint(path: Path, *, model: POJEPA, optimizer: torch.optim.AdamW,
    loss_config: LossConfig, condition: str, completed_steps: int, sampling_state: dict, provenance: dict) -> str:
    """schema1 原生保存：指定路径，同目录独占临时写完后发布，拒覆盖。

    保存参数/buffer、配置快照、AdamW 归属/状态、条件/来源、成功进度和
    Python/NumPy/CPU/实际单 CUDA RNG。NumPy uint32 键编码整数列表，
    未启用 scheduler/scaler 为 None；不 pickle 配置或模型。返回实际 SHA。
    失败仅清自己的临时文件，不扫描 latest、删除旧目标或回滚训练状态。
    """
    if not isinstance(path, Path):
        raise TypeError("path must be explicit Path")
    if path.exists():
        raise FileExistsError(path)
    _count(completed_steps, "completed_steps")
    parameters = _optimizer(model, optimizer)
    device = parameters[0][1].device
    payload = dict(schema_version=1, completed_steps=completed_steps, condition=condition,
        model_state=_cpu_tree(dict(model.state_dict())), optimizer_state=_cpu_tree(optimizer.state_dict()),
        optimizer_param_names=[[n for n, _ in parameters]], model_config=_model_config(model),
        loss_config=_loss_config(loss_config, condition), optimizer_config=_optimizer_config(optimizer),
        provenance=_plain(_provenance(provenance)), rng_state=_rng_state(device), sampling_state=_sampling(sampling_state),
        model_training=model.training, scheduler_state=None, scaler_state=None, runtime=_runtime(device))
    _check_model_state(payload["model_state"], model)
    _check_optimizer_state(payload["optimizer_state"], optimizer, parameters)
    _check_rng(payload["rng_state"], device)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix="."+path.name+".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        # 同目录硬链接只在目标不存在时发布完整字节；竞争目标存在则原生失败，不覆盖。
        os.link(temporary, path)
        return hashlib.sha256(path.read_bytes()).hexdigest()
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

def load_training_checkpoint(path: Path, *, expected_sha256: str, model: POJEPA,
    optimizer: torch.optim.AdamW, loss_config: LossConfig, condition: str,
    expected_provenance: dict) -> CheckpointProgress:
    """指定 SHA 的 schema1 文件，预检合同后恢复模型、优化器与 RNG。

    摘要绑定同份读入字节；map_location=cpu、weights_only=True，不放宽
    pickle。先核配置/来源、键/shape/dtype/buffer、AdamW 名称归属/状态、
    步数/模式/RNG/采样，再 strict 加载并保持参数身份。最后恢复模式和
    Python/NumPy/CPU/实际单 CUDA RNG，返回进度，不重设 seed 或自动采样。
    预检 RNG 局部隔离；设备异常不承诺事务回滚，同环境也不保证跨硬件逐位一致。
    """
    if not isinstance(path, Path):
        raise TypeError("path must be explicit Path")
    if not _sha(expected_sha256):
        raise ValueError("expected_sha256 must be explicit lowercase SHA256")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("checkpoint SHA256 mismatch")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    parameters = _optimizer(model, optimizer)
    device = parameters[0][1].device
    required = {"schema_version", "completed_steps", "condition", "model_state", "optimizer_state", "optimizer_param_names",
        "model_config", "loss_config", "optimizer_config", "provenance", "rng_state", "sampling_state", "model_training",
        "scheduler_state", "scaler_state", "runtime"}
    if type(payload) is not dict or not required <= payload.keys() or type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("unsupported checkpoint schema/fields")
    _count(payload["completed_steps"], "completed_steps")
    require_painter_checkpoint(payload["model_config"], model)   # PAINT：旧 BE 检查点给出明确的报错
    if (not _same_native(payload["condition"], condition) or not _same_native(payload["loss_config"], _loss_config(loss_config, condition))
        or not _same_native(payload["model_config"], _model_config(model)) or not _same_native(payload["optimizer_config"], _optimizer_config(optimizer))
        or not _same_native(payload["provenance"], _provenance(expected_provenance))
        or not _same_native(payload["optimizer_param_names"], [[n for n, _ in parameters]]) or not _same_native(payload["runtime"], _runtime(device))
        or type(payload["model_training"]) is not bool or payload["scheduler_state"] is not None or payload["scaler_state"] is not None):
        raise ValueError("checkpoint condition/configuration/source/order/runtime/mode mismatch")
    _plain(payload["provenance"])
    _check_model_state(payload["model_state"], model)
    _check_optimizer_state(payload["optimizer_state"], optimizer, parameters)
    sampling = _sampling(payload["sampling_state"])
    legacy = _check_rng(payload["rng_state"], device)
    model.load_state_dict(payload["model_state"], strict=True)
    require_readout_inverse(model)   # INV-fix1：读进来的互逆参数也要在有效域内（互逆关时不核）
    optimizer.load_state_dict(payload["optimizer_state"])
    model.train(payload["model_training"])
    random.setstate(payload["rng_state"]["python"])
    np.random.set_state(legacy)
    torch.set_rng_state(payload["rng_state"]["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(payload["rng_state"]["cuda"]["state"], device=device)
    return CheckpointProgress(payload["completed_steps"], sampling)


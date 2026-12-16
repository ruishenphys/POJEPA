"""08 §3：不限模型类型的式15/16一致性预测（transformer_consistency 用）。

两个函数逐行照抄 losses.temporal_predictions / losses.spatial_predictions，只把
isinstance(model, POJEPA) 换成 _require_predictor：model 是 nn.Module，forward 恰好接受
4 个位置参数 (raw, controls, duration, grid)，并有正整数 encoder_dim。返回 losses 里原有的
TemporalPredictions / SpatialPredictions，交给 losses 里原有的 temporal_consistency_loss、
spatial_consistency_loss、weighted_total_loss。本模块不定义损失，不改 losses.py。
"""

import inspect

import torch
from torch import Tensor, nn

from .actions import ActionSegments, split_action_segments, concatenate_action_segments
from .geometry import GridSpec, SpatialTransfer, apply_spatial_transfer
from .losses import (PartitionPredictions, SpatialPredictions, TemporalPredictions, _partition_core,
                     _temporal_raw_contract, _temporal_time_contract, coarse_input, input_scale, spatial_reference_energy)


def _require_predictor(model) -> None:
    """代替 isinstance(model, POJEPA)：nn.Module、forward(raw, controls, duration, grid)、正整数 encoder_dim。"""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be an nn.Module")
    # LF：POJEPA.forward 多一个只收关键字、有默认值的 operator（携带的算子）；这种可选关键字参数不算进位置参数的合同
    parameters = [p for p in inspect.signature(model.forward).parameters.values()
                  if not (p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is not inspect.Parameter.empty)]
    if (len(parameters) != 4
            or any(p.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                   or p.default is not inspect.Parameter.empty for p in parameters)):
        raise TypeError("model.forward must take exactly four positional arguments (raw, controls, duration, grid)")
    encoder_dim = getattr(model, "encoder_dim", None)
    if type(encoder_dim) is not int or encoder_dim <= 0:
        raise TypeError("model must expose a positive integer encoder_dim")


def temporal_predictions(model: nn.Module, raw_z: Tensor, controls: ActionSegments,
                         tau: Tensor, sigma: Tensor, grid: GridSpec) -> TemporalPredictions:
    """式15，同 losses.temporal_predictions：direct=Phi(Z,u1⊕u2,tau+sigma)，intermediate=Phi(Z,u1,tau)，
    composed=Phi(intermediate,u2,sigma)；三次完整前向，中间反馈不 LN、不 detach。"""
    _require_predictor(model)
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
    direct = model(raw_z, long_controls, total, grid)
    intermediate = model(raw_z, pair.first, tau, grid)
    composed = model(intermediate, pair.second, sigma, grid)
    difference = direct-composed
    if not torch.isfinite(difference).all():
        raise ValueError("temporal raw float32 difference must remain finite")
    return TemporalPredictions(direct, intermediate, composed, difference, tau.clone(), sigma.clone(),
                               input_scale(raw_z))


def partition_predictions(model: nn.Module, raw_z: Tensor, controls: ActionSegments, tau: Tensor, sigma: Tensor,
                          levels: Tensor, grid: GridSpec) -> PartitionPredictions:
    """S28b，同 losses.partition_predictions：引理 5.4 的 Φ_T(Z) 与 Φ_{Π_k}(Z)，只把 POJEPA 类型检查换成 _require_predictor。"""
    _require_predictor(model)
    return _partition_core(model, raw_z, controls, tau, sigma, levels, grid)


def spatial_predictions(model: nn.Module, raw_z: Tensor, controls: ActionSegments,
                        duration: Tensor, transfer: SpatialTransfer, *, raw_target: Tensor | None = None) -> SpatialPredictions:
    """式16，同 losses.spatial_predictions：restricted=R Phi(Z, source)，coarse=Phi(RZ, target)；两次完整前向。
    TIERB（2026-12-16）：和 losses.spatial_predictions 同样收 raw_target（尺度不变空间项要的 coarse_start、reference_energy，
    同一个 losses.spatial_reference_energy 算）；粗支输入经 losses.coarse_input（TF 带 dg 的块内一阶矩读入时同 SSTR2，不带时就是
    apply_spatial_transfer(raw_z) 加空的额外参数，和以前逐位相同）。不给 raw_target 时返回值和以前逐位相同。"""
    _require_predictor(model)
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
    coarse_z, coarse_kwargs = coarse_input(model, raw_z, transfer)
    _temporal_raw_contract(coarse_z, "coarse_z")
    coarse_prediction = model(coarse_z, controls, duration, transfer.target, **coarse_kwargs)
    difference = restricted_prediction-coarse_prediction
    if not torch.isfinite(difference).all():
        raise ValueError("spatial raw float32 difference must remain finite")
    extra = {} if raw_target is None else dict(coarse_start=coarse_z,
                                               reference_energy=spatial_reference_energy(raw_z, raw_target, coarse_z, transfer))
    return SpatialPredictions(restricted_prediction, coarse_prediction, difference,
                              duration.clone(), transfer.target, input_scale(raw_z), **extra)

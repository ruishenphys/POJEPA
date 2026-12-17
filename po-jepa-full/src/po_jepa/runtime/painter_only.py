"""AUDIT1 #7（2026-12-05）：只有画图部分的训练臂 painter_only 的构造、优化器、单步、登记核对、检查点和读回。

模型见 po_jepa.painter_only。只在规模档位（PO_JEPA_SCALE 不是 base）下能建：画图部分的规格取同一档位，结果和同档
po_jepa_full、po_jepa_no_consistency、matched_transformer 写进同一个结果根（同一个变体、同一份标定、同一个查询序列）。
只用 JEPA 损失（λ_t = λ_s = 0，损失标签 no_consistency），单步结构和 matched_transformer、koopman 相同：一次 16×16 前向。
检查点格式和 koopman 相同（schema_version 1 的 16 个字段，training.save_training_checkpoint 的字段集），condition 为
"painter_only"，model_config 是 PainterOnlySpec 的快照。

comparison、evaluation 的共享函数开头各有一行“是 painter_only 就交给本模块”（和补跑条件交给 addon.conditions 同一写法）。
本模块用到 comparison 时在函数里导入（comparison 在模块顶层导入本模块）。
"""

from dataclasses import asdict, fields, replace
import hashlib
import io
import math
from pathlib import Path

import torch

from po_jepa.losses import LossConfig, jepa_distance, loss_config_from_protocol
from po_jepa.painter_only import (CONDITION, PainterOnlyPredictor, PainterOnlySpec, build_painter_only, parameter_count,
                                  spec_from_painter)

from . import checks as check
from . import training
from .addon import conditions as addon_conditions

LOSS_LABEL = "no_consistency"


def spec_for_current_tier() -> PainterOnlySpec:
    """当前协议（档位已合并进 model.painter）的 PainterOnlySpec；不在规模档位时报错。"""
    config = check.load_protocol()
    painter = check._painter_spec(config["model"].get("painter"))
    if painter is None:
        raise ValueError(f"{CONDITION} 只在规模档位（{check.SCALE_ENV} / run.py --scale）下能建：画图部分的规格取同一档位")
    return spec_from_painter(painter, encoder_dim=config["model"]["projection"]["encoder_dim"],
                             action_dim=config["model"]["dynamics"]["action_dim"])


def build(device):
    """comparison.build_condition 的 painter_only 分支：返回 (model, loss)，两个一致性权重为 0。"""
    config = check.load_protocol()
    loss = loss_config_from_protocol(config["loss"])
    model = build_painter_only(spec_for_current_tier(), check.model_seed(), device)
    return model, replace(loss, time_weight=0., space_weight=0.)


def check_model(model) -> None:
    if type(model) is not PainterOnlyPredictor:
        raise TypeError("condition/model type mismatch")


def _parameters(model) -> list:
    """全部参数：有限、可训练、模型设备 float32，不筛掉任何一个（和 Transformer、Koopman 相同）。"""
    check_model(model)
    parameters = list(model.named_parameters())
    device = model.p_in.weight.device
    if any(not p.requires_grad or p.dtype != torch.float32 or p.device != device
           or not torch.isfinite(p).all() for _, p in parameters):
        raise ValueError("all painter-only parameters must be finite trainable model-device float32")
    return parameters


def make_optimizer(model) -> torch.optim.AdamW:
    """AdamW(lr=1e-3, betas=(.9,.999), eps=1e-8, weight_decay=0)，全部参数恰好一次（和主结构、Transformer 相同）。
    LRDIV：lr 取 training.registered_lr()（默认 1e-3）；学习率除数下 painter_only 在建模型时就被拒绝（checks.require_lr_divisor_allowed），
    这里只是让登记值和日程永远出自同一个函数。"""
    parameters = _parameters(model)
    return torch.optim.AdamW([p for _, p in parameters], lr=training.registered_lr(), betas=(.9, .999), eps=1e-8, weight_decay=0.)


def _optimizer(model, optimizer) -> list:
    """和 comparison._tf_optimizer 相同的覆盖、顺序、超参核对。"""
    parameters = _parameters(model)
    if (type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups) != 1
            or [id(p) for p in optimizer.param_groups[0]["params"]] != [id(p) for _, p in parameters]):
        raise ValueError("painter-only AdamW coverage/order differs")
    expected = make_optimizer(model).state_dict()["param_groups"]
    if not training._same_native(optimizer.state_dict()["param_groups"], expected):
        raise ValueError("painter-only optimizer settings differ from fixed AdamW")
    return parameters


def condition_step(model, optimizer, batch, loss_config, completed_steps):
    """和 matched_transformer 的单步结构相同：一次 16×16 前向，只有 JEPA 损失，裁剪、调度、有限性核对同 addon._finish。"""
    from . import comparison
    training._count(completed_steps, "completed_steps")
    training._loss_config(loss_config, LOSS_LABEL)
    parameters = _optimizer(model, optimizer)
    comparison._tf_batch(batch, model)
    addon_conditions._train_mode(model)
    optimizer.zero_grad(set_to_none=True)
    prediction = model(batch.raw_z, batch.controls, batch.duration, batch.transfer.source)
    loss = jepa_distance(prediction, batch.raw_target, config=loss_config).mean
    if not torch.isfinite(loss):
        raise ValueError("nonfinite JEPA loss")
    loss.backward()
    value = loss.detach().item()
    return addon_conditions._finish(parameters, optimizer, loss_config, completed_steps,
                                    dict(jepa=value, time=None, space=None, weighted_time=0., weighted_space=0., total=value),
                                    "painter-only")


def observed_update(model, optimizer, batch, config, completed):
    """comparison._observed_update 的 painter_only 版：每次更新 p_out（写出）恰好被调用 1 次。"""
    from . import comparison, learning
    scales = []
    handle = model.p_out.register_forward_hook(lambda owner, args, value: scales.append(check.tensor_stats(value)))
    try:
        result = comparison.condition_step(CONDITION, model, optimizer, batch, config, completed)
    finally:
        handle.remove()
    if (not math.isfinite(result.grad_max_abs)                      # ACTS1: non-finite and structural apart
            or any(value is not None and not math.isfinite(value) for value in result.loss_values.values())):
        raise ValueError("nonfinite condition update diagnostics (gradient maximum or loss value)")
    if (result.completed_steps != completed+1 or len(scales) != 1
            or set(result.loss_values) != learning.loss_names(config) or result.grad_max_abs < 0):
        raise ValueError("condition update count/readouts/loss names mismatch")
    return result, scales


def validate_registration(model, sequence, registration):
    """实际参数数等于本档位规格的公式值（parameter_count），其余核对和补跑条件（addon.validate_registration）相同：
    PO/TF 的 1% 匹配、查询序列、源码、comparison.yaml。"""
    from . import comparison
    check_model(model)
    if not sequence or any(not rows for rows in sequence):
        raise ValueError("registered trainable condition and nonempty sequence required")
    match = registration["parameter_match"]
    if not comparison.parameter_match(match["po_parameters"], match["transformer_parameters"])["matched"]:
        raise ValueError("capacity matching failed; fixed 1% unchanged")
    if model.spec != spec_for_current_tier():
        raise ValueError("painter-only spec differs from the current tier's painter")
    if comparison.parameter_counts(model)["total"] != parameter_count(model.spec):
        raise ValueError("actual painter-only model count differs from its formula")
    if (comparison.sequence_sha(sequence) != registration["query_sequence_sha256"]
            or registration["consumer_sha256"] != comparison.consumer_sources()
            or registration["comparison_config_sha256"] != comparison.data.cache.file_sha(comparison.ROOT/"configs/train/comparison.yaml")):
        raise ValueError("shared queries/config/consumer source differs")


def model_config(model) -> dict:
    """检查点 model_config：PainterOnlySpec 的原生快照。"""
    model.spec.__post_init__()
    return training._native_config(asdict(model.spec))


def save_checkpoint(path, model, optimizer, config, completed, sampling, provenance) -> str:
    """和 koopman 相同的 16 个字段（addon._save_koopman），condition 为 painter_only。返回文件 SHA256。"""
    from . import comparison
    check_model(model)
    provenance = comparison._provenance(provenance)
    parameters = _optimizer(model, optimizer)
    training._count(completed, "completed_steps")
    path = Path(path)
    if path.exists(): raise FileExistsError(path)
    device = parameters[0][1].device
    payload = dict(schema_version=1, completed_steps=completed, condition=CONDITION,
        model_state=training._cpu_tree(dict(model.state_dict())), optimizer_state=training._cpu_tree(optimizer.state_dict()),
        optimizer_param_names=[[n for n, _ in parameters]], model_config=model_config(model),
        loss_config=training._loss_config(config, LOSS_LABEL), optimizer_config=training._optimizer_config(optimizer),
        provenance=training._plain(training._provenance(provenance)), rng_state=training._rng_state(device),
        sampling_state=training._sampling(sampling), model_training=model.training, scheduler_state=None,
        scaler_state=None, runtime=training._runtime(device))
    if payload["sampling_state"]["next_batch_index"] != completed:
        raise ValueError("checkpoint cursor must equal completed updates")
    training._check_model_state(payload["model_state"], model)
    training._check_optimizer_state(payload["optimizer_state"], optimizer, parameters)
    training._check_rng(payload["rng_state"], device)
    return addon_conditions._publish(path, payload)


def load_checkpoint(path, expected_sha, model, optimizer, config, expected_provenance):
    """核 SHA、16 个字段、condition、loss/model/optimizer 配置快照、来源、参数名、运行环境、模式，model_state 的名字形状精度，
    AdamW 状态，游标和随机状态，再 load_state_dict(strict=True)（和 addon.load_koopman_checkpoint 逐项相同）。"""
    from . import comparison
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("checkpoint SHA mismatch before loading")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    parameters = _optimizer(model, optimizer)
    device = parameters[0][1].device
    if (type(payload) is not dict or set(payload) != addon_conditions.KOOPMAN_FIELDS
            or type(payload["schema_version"]) is not int or payload["schema_version"] != 1):
        raise ValueError("unsupported painter-only checkpoint schema/fields")
    training._count(payload["completed_steps"], "completed_steps")
    if (payload["condition"] != CONDITION
            or not training._same_native(payload["loss_config"], training._loss_config(config, LOSS_LABEL))
            or not training._same_native(payload["model_config"], model_config(model))
            or not training._same_native(payload["optimizer_config"], training._optimizer_config(optimizer))
            or not training._same_native(payload["provenance"], training._provenance(comparison._provenance(expected_provenance)))
            or not training._same_native(payload["optimizer_param_names"], [[n for n, _ in parameters]])
            or not training._same_native(payload["runtime"], training._runtime(device))
            or type(payload["model_training"]) is not bool or payload["scheduler_state"] is not None
            or payload["scaler_state"] is not None):
        raise ValueError("painter-only checkpoint condition/configuration/source/order/runtime/mode mismatch")
    training._check_model_state(payload["model_state"], model)
    training._check_optimizer_state(payload["optimizer_state"], optimizer, parameters)
    sampling = training._sampling(payload["sampling_state"])
    if sampling["next_batch_index"] != payload["completed_steps"]:
        raise ValueError("checkpoint cursor mismatch")
    addon_conditions._restore(payload, model, optimizer, device)
    return training.CheckpointProgress(payload["completed_steps"], sampling)


def load_selected(selected, *, model, optimizer, config, expected_provenance, root):
    """evaluation.load_selected_checkpoint 的 painter_only 版：前面的核对和 addon.load_selected 逐行相同，然后读、model.eval()。"""
    if type(selected.get("step")) is not int or selected["step"] < 0:
        raise ValueError("trained condition and explicit successful validation step required")
    if (type(selected["mean"]) not in (int, float) or not math.isfinite(selected["mean"]) or selected["mean"] < 0
            or selected["checkpoint_provenance"] != expected_provenance):
        raise ValueError("invalid validation future mean or original checkpoint provenance")
    path = (Path(root)/selected["checkpoint"]).resolve()
    if not path.is_relative_to(Path(root).resolve()): raise ValueError("selected checkpoint escaped its run")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != selected["checkpoint_sha256"]:
        raise ValueError("checkpoint SHA mismatch before loading")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if payload["completed_steps"] != selected["step"]:
        raise ValueError("selected successful step differs before any state restore")
    check_model(model)
    progress = load_checkpoint(path, selected["checkpoint_sha256"], model, optimizer, config, expected_provenance)
    if progress.completed_steps != selected["step"]: raise ValueError("selected successful step differs from checkpoint")
    model.eval()
    return progress

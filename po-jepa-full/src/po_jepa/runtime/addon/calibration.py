"""16 §3.2、08 §3、08 §6：补跑标定文件的读取和核对，transformer_consistency、po_jepa_rollout_sup 的三项梯度范数。

本模块只读补跑标定；写文件的 calibrate-addon 在 S17。文件 configs/calibration/addon/<tag>-u<步数>.yaml 的格式（16 §3.2）：

    fixed_fourier: {rho: …, space_weight: …, time_weight: …, source: …}
    po_jepa_rollout_sup: {rho: …, space_weight: …, time_weight: …, source: …}
    transformer_consistency: {rho: …, space_weight: …, time_weight: …, source: …}
    sigma_z_used: …

po_jepa_rollout_sup 的 time_weight 是有真值滚动损失的 λ_r（08 §6，标定）；它的 space_weight 不标定，是基础标定的 λ_s
原样抄过来（读的时候核它等于协议的 loss.space_weight）。
S28d：多段切分变体（文件名带 ~dyadic）里 po_jepa_rollout_sup 这一项另有 rollout_partition: dyadic，表示 λ_r 是对 2^k 段
滚动标的；没有这个键的 ~dyadic 文件是 S28d 以前的代码（两段滚动）标的，读的时候拒绝。二等分变体的文件格式不变。
    v7_calibration_sha256: …
MS（2026-12-13，正式任务表接主结构）：主结构变体（限放大结构 BE，或规模档位；文件名带 ~be~paint、~s1m 等）下补跑标定只有
po_jepa_rollout_sup 一项（calibrated_conditions）：transformer_consistency、fixed_fourier 在这些变体下建不出来（checks 的放行规则），
文件顶层键是 po_jepa_rollout_sup、sigma_z_used、v7_calibration_sha256（file_keys）。λ_r 的标定方法、读取时的核对都和以前相同。
默认变体（以及 S28b/C3/STAB/INV 等不带 BE 的变体）仍是三项，文件格式逐键不变。
TIERB（2026-12-16）：规模档位下 transformer_consistency 也能建，主结构变体的补跑标定改为标当前变体能建的那几项（calibrated_conditions）：
只有 BE 没有档位时仍只有 po_jepa_rollout_sup；现结构的档位是 transformer_consistency、po_jepa_rollout_sup 两项；整体流结构或空间一致性
结构的档位根只有 transformer_consistency。文件顶层键跟着变（file_keys），同一个文件名永远对应同一组条件（这几个开关都进文件名）。
"""

import hashlib
import math

from pathlib import Path

import torch

import yaml

from .. import checks as check
from .. import data
from po_jepa.generic_consistency import spatial_predictions, temporal_predictions
from po_jepa.losses import jepa_distance, spatial_consistency_loss, temporal_consistency_loss
from po_jepa import losses as po_losses
from po_jepa.rollout_supervision import rollout_predictions, rollout_supervision_loss

CALIBRATED_CONDITIONS = ("fixed_fourier", "transformer_consistency", "po_jepa_rollout_sup")
# MS：主结构变体（BE 或规模档位）下只标这一项（见文件头）。TIERB：主结构变体下的候选加上 transformer_consistency（档位下能建），
# 实际标哪几项按标定身份从候选里挑（checks.calibration_identity_allows，TIERB-fix2）（calibrated_conditions），顺序同 CALIBRATED_CONDITIONS
MAIN_STRUCTURE_CALIBRATED_CONDITIONS = ("transformer_consistency", "po_jepa_rollout_sup")
ENTRY_KEYS = frozenset({"rho", "space_weight", "time_weight", "source"})
# S28d：多段切分变体下 po_jepa_rollout_sup 这一项多一个键，值是标定时用的切分（只能是 dyadic）
ROLLOUT_PARTITION_KEY = "rollout_partition"


def entry_keys(condition: str, partition: str) -> frozenset:
    """补跑标定文件里 condition 这一项应有的键：二等分变体都是 ENTRY_KEYS；多段切分变体的 po_jepa_rollout_sup 多 rollout_partition。"""
    if condition == "po_jepa_rollout_sup" and partition != "bisection":
        return ENTRY_KEYS | {ROLLOUT_PARTITION_KEY}
    return ENTRY_KEYS
FILE_KEYS = frozenset({*CALIBRATED_CONDITIONS, "sigma_z_used", "v7_calibration_sha256"})


def main_structure_variant() -> bool:
    """MS：当前变体是不是主结构（变体 dict 里有 bounded_expansion 或 scale）。它们进标定文件名，所以同一个补跑标定文件名
    永远对应同一组条件；只改目标式、不进文件名的开关（G14 缩放、SEG 等）不影响这里。"""
    variant = check.v7_variant() if check.is_v7() else {}
    return "bounded_expansion" in variant or "scale" in variant


def calibrated_conditions() -> tuple:
    """MS：当前变体的补跑标定标哪几个条件：主结构变体只有 po_jepa_rollout_sup，其余变体是 CALIBRATED_CONDITIONS（和以前相同）。
    TIERB：主结构变体下是 MAIN_STRUCTURE_CALIBRATED_CONDITIONS 里当前变体能建的：只有 BE 没有档位时仍只有
    rollout_sup（TF 在 BE 下建不出来）；现结构的规模档位是 transformer_consistency、po_jepa_rollout_sup 两项；整体流结构、空间一致性结构的
    档位根只有 transformer_consistency（rollout_sup 绑着现结构的时间支路，那里建不出来）。
    TIERB-fix2（Codex TIERB1-r2 P1）：“能建”按标定身份判断（checks.calibration_identity_allows，只看进标定文件名的开关），不按完整变体：
    SEG 不进文件名、又拒绝 rollout_sup，按完整变体挑的话，不开 SEG 标出的两项文件在 transformer_consistency 开 SEG 训练时会被要求只有
    一项而拒读（SEG 下又不许重标）。现在同一个文件名对应同一组条件；这个条件在当前完整变体下能不能建，由各入口的 require_variant_allowed 管。"""
    if not main_structure_variant():
        return CALIBRATED_CONDITIONS
    return tuple(c for c in MAIN_STRUCTURE_CALIBRATED_CONDITIONS if check.calibration_identity_allows(c))


def file_keys() -> frozenset:
    """MS：当前变体的补跑标定文件应有的顶层键（默认变体就是 FILE_KEYS）。"""
    return frozenset({*calibrated_conditions(), "sigma_z_used", "v7_calibration_sha256"})


def addon_calibration_path() -> Path:
    """configs/calibration/addon/<tag>-u<步数>.yaml：文件名和 checks.v7_calibration_path() 的相同（16 §3.2）。"""
    return check.ROOT/"configs/calibration/addon"/check.v7_calibration_path().name


def load_addon_weights(condition: str) -> dict:
    """读补跑标定并核对，返回 dict(time_weight=float, space_weight=float)。

    要求：condition 在 calibrated_conditions() 里；文件存在；顶层键恰好是 file_keys()（默认变体即 FILE_KEYS）；这一项的键恰好是
    ENTRY_KEYS；两个 λ 是有限正数（int 或 float，不收 bool）；rho 等于协议的 calibration.rho；sigma_z_used 等于协议的
    model.graph.sigma_z；v7_calibration_sha256 等于 checks.v7_calibration_path() 当前文件的 SHA；po_jepa_rollout_sup 的
    space_weight 等于协议的 loss.space_weight（基础标定的 λ_s，08 §6）。任一不符报 ValueError。
    """
    calibrated, keys = calibrated_conditions(), file_keys()
    if condition not in calibrated:
        raise ValueError(f"only {', '.join(calibrated)} use the add-on calibration"
                         + (" in the main-structure variant (bounded expansion or a scale tier)" if main_structure_variant() else ""))
    path = addon_calibration_path()
    if not path.exists():
        raise ValueError(f"补跑标定文件不存在：{path}；请先运行 python run.py calibrate-addon")
    value = yaml.safe_load(check.read_calibration_bytes(path).decode("utf-8"))
    if type(value) is not dict or set(value) != keys:
        hint = ("；主结构变体下条件集合按标定身份定（TIERB 起现结构的规模档位是 transformer_consistency、po_jepa_rollout_sup 两项，"
                f"整体流、空间一致性结构的档位根只有 transformer_consistency）：以前版本标的 {path.name} 请改名留作记录，"
                "再用当前代码、不开 SEG 等沿用标定的开关重跑 run.py calibrate-addon") if main_structure_variant() else ""
        raise ValueError(f"add-on calibration must contain exactly {', '.join(sorted(keys))}{hint}")
    entry = value[condition]
    protocol = check.load_protocol()
    partition = protocol["loss"].get("temporal_partition", "bisection")
    if type(entry) is not dict or set(entry) != entry_keys(condition, partition):
        if (condition == "po_jepa_rollout_sup" and partition != "bisection" and type(entry) is dict
                and set(entry) == ENTRY_KEYS):
            raise ValueError("补跑标定里 po_jepa_rollout_sup 没有 rollout_partition：这是 S28d 以前的代码（两段滚动）在多段切分变体下"
                             f"标的 λ_r，不能用于 2^k 段滚动；请删掉 {path.name} 后用当前代码重跑 run.py calibrate-addon")
        extra = ", rollout_partition" if ROLLOUT_PARTITION_KEY in entry_keys(condition, partition) else ""
        raise ValueError(f"add-on calibration entry {condition} must contain exactly rho, space_weight, time_weight, source{extra}")
    if ROLLOUT_PARTITION_KEY in entry and entry[ROLLOUT_PARTITION_KEY] != partition:
        raise ValueError(f"add-on calibration po_jepa_rollout_sup.rollout_partition is {entry[ROLLOUT_PARTITION_KEY]!r}, "
                         f"the protocol partition is {partition!r}")
    weights = {}
    for name in ("time_weight", "space_weight"):
        weight = entry[name]
        if type(weight) not in (int, float):
            raise ValueError(f"add-on calibration {condition}.{name} must be a finite positive number")
        if not math.isfinite(weight):
            raise ValueError(f"add-on calibration {condition}.{name} is nonfinite")
        if weight <= 0:
            raise ValueError(f"add-on calibration {condition}.{name} must be a positive number")
        weights[name] = float(weight)
    if type(entry["rho"]) is bool or entry["rho"] != protocol["calibration"]["rho"]:
        raise ValueError("add-on calibration rho differs from the protocol calibration.rho")
    if type(value["sigma_z_used"]) is bool or value["sigma_z_used"] != protocol["model"]["graph"]["sigma_z"]:
        raise ValueError("add-on calibration sigma_z_used differs from the protocol sigma_z")
    if condition == "po_jepa_rollout_sup" and weights["space_weight"] != protocol["loss"]["space_weight"]:
        raise ValueError("add-on calibration po_jepa_rollout_sup.space_weight differs from the protocol (base) space_weight")
    v7 = check.v7_calibration_path()
    if not v7.exists() or value["v7_calibration_sha256"] != hashlib.sha256(check.read_calibration_bytes(v7)).hexdigest():
        raise ValueError("add-on calibration was made against a different v7 calibration file")
    return weights


def require_addon_calibration() -> None:
    """07 §2.6：CALIBRATED_CONDITIONS 的任务开始前，三项补跑标定都要能读出并通过核对。MS：主结构变体下只有 rollout_sup 一项。"""
    for condition in calibrated_conditions():
        load_addon_weights(condition)


def generic_gradient_norms(model, batch, *, loss_config, step=None) -> dict:
    """08 §3、16 §3.2：transformer_consistency 的三项梯度范数，键和 training.consistency_gradient_norms 相同（generic_gradients 的范数部分）。"""
    return generic_gradients(model, batch, loss_config=loss_config, step=step)[0]


def generic_gradients(model, batch, *, loss_config, step=None) -> tuple[dict, dict]:
    """generic_gradient_norms 的本体，另把三项各自的逐参数梯度（与 comparison._tf_parameters 同序、已脱离计算图）交回：
    TIERB 的 share_combined 要时间、空间两项梯度合成后的范数（monitors.combined_consistency），同一次求导，不多做前向或反向。
    范数字典和以前逐位相同（同一段代码）。

    同一批、和 addon.conditions.transformer_consistency_step 相同的 6 次前向（JEPA 1 次、时间 3 次、空间 2 次），
    三项分别用 torch.autograd.grad 对全部 Transformer 参数求导；不写 .grad、不改参数和优化器、不用随机数。
    S28b：时间项走 losses.time_consistency（generic=True），多段切分时 step 必须给（同 training.consistency_gradient_norms）。
    """
    from .. import comparison
    parameters = [p for _, p in comparison._tf_parameters(model)]
    comparison._tf_batch(batch, model)
    prediction = model(batch.raw_z, batch.controls, batch.duration, batch.transfer.source)
    jepa = jepa_distance(prediction, batch.raw_target, config=loss_config).mean
    _, time = po_losses.time_consistency(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                         config=loss_config, step=step, sample_ids=batch.sample_ids, generic=True)
    time = time.mean
    # TIERB：尺度不变空间项要 raw_target（和 addon.conditions.transformer_consistency_step 同一个 training._spatial_reference）
    from .. import training
    spatial = spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer,
                                  **training._spatial_reference(batch, loss_config))
    space = spatial_consistency_loss(spatial, config=loss_config).mean
    result = dict(jepa=jepa.item(), time=time.item(), space=space.item())
    gradients = {}
    for name, loss in (("jepa", jepa), ("time", time), ("space", space)):
        grads = torch.autograd.grad(loss, parameters, retain_graph=name != "space", allow_unused=True)
        result["grad_"+name] = math.sqrt(sum(float(g.double().square().sum()) for g in grads if g is not None))
        gradients[name] = grads
    return result, gradients


def rollout_gradient_norms(model, batch, *, loss_config, step=None) -> dict:
    """08 §6：po_jepa_rollout_sup 的三项梯度范数，键和 training.consistency_gradient_norms 相同，time 一格是 L_roll。

    同一批、和 addon.conditions.rollout_sup_step 相同的 Φ（二等分时间 3 次、空间 2 次；多段切分时间 1 + Σ 2^k 次），JEPA 在
    direct 上，L_roll 是滚动终点 composed 对 raw_target 的 JEPA 距离；三项分别用 torch.autograd.grad 对全部 27/29 个参数
    求导，不写 .grad、不改参数。S28d：多段切分时 step 必须给（这批的更新序号，和训练、标定同一串 k）。
    """
    from .. import training
    parameters = [p for _, p in training._parameters(model)]
    training._batch(batch, model)
    temporal = rollout_predictions(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, batch.transfer.source,
                                   config=loss_config, step=step, sample_ids=batch.sample_ids)
    jepa = jepa_distance(temporal.direct, batch.raw_target, config=loss_config).mean
    rollout = rollout_supervision_loss(temporal, batch.raw_target, config=loss_config).mean
    spatial = po_losses.spatial_predictions(model, batch.raw_z, batch.controls, batch.duration, batch.transfer)
    space = spatial_consistency_loss(spatial, config=loss_config).mean
    result = dict(jepa=jepa.item(), time=rollout.item(), space=space.item())
    for name, loss in (("jepa", jepa), ("time", rollout), ("space", space)):
        grads = torch.autograd.grad(loss, parameters, retain_graph=name != "space", allow_unused=True)
        result["grad_"+name] = math.sqrt(sum(float(g.double().square().sum()) for g in grads if g is not None))
    return result

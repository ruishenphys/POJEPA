"""16 §3.2：run.py calibrate-addon——transformer_consistency、fixed_fourier 各自的一致性权重 λ，po_jepa_rollout_sup 的 λ_r。

方法和 v7 的 workflow.calibrate_weights 相同：种子 1703；σ_z 用导入的 v7 标定（load_protocol 读，不重新标定）；只用 JEPA 的
版本（transformer_consistency 用 matched_transformer 的模型，fixed_fourier 用两个权重为 0 的 fixed_fourier）先在初始状态下量
训练查询序列前 batches 批的三项梯度范数（只记录），再用前 pretrain_updates 批只做 JEPA 训练（学习率调度、裁剪和正式训练
相同），然后在紧接着的 batches 批上量三项梯度范数、取中位数：λ_c = ρ·median|∇L_JEPA| / median|∇L_c|。分母为 0 时报错。
po_jepa_rollout_sup（08 §6）：JEPA 预训练和 v7 的 calibrate 完全相同（po_jepa_no_consistency 的模型和单步），量的是
L_JEPA、L_roll、L_space 三项，只标定 λ_r = ρ·median|∇L_JEPA| / median|∇L_roll|（写在 time_weight 那格）；space_weight
不重标，原样用基础标定的 λ_s（和 po_jepa_full 相同）。
全部条件都完成后才写文件：任务目录里的 calibration-<条件>.json，最后一次性写 configs/calibration/addon/<tag>-u<步数>.yaml
（calibration.load_addon_weights 读）。中途失败不留下这两种文件。
"""

import math

import os

import statistics

from dataclasses import fields, replace

from pathlib import Path

import yaml

from .. import cache, checks as check, comparison, data, training
from ..workflow import OVERLAY, ROOT, read
from . import calibration
from po_jepa.fourier import build_fixed_fourier
from po_jepa.losses import LossConfig, loss_config_from_protocol

IMPORT_RECORD = check.IMPORT_RECORD
# 和 tools/import_v7_calibration.py 的 V7_COMMITS 相同（测试核对）：只接受 token 写法 0ac45fe 导入的 v7 标定
V7_COMMIT = "0ac45fe03bf43b96bf861446b8aa2ada4f4a8987"


def require_imported_v7_calibration() -> str:
    """补跑入口用的 v7 标定必须是 tools/import_v7_calibration.py 导入的那份（16 §3.1）：IMPORTED.json 里有这个文件名的
    记录，记录的 sha256 等于文件当前的 SHA，记录的 v7_commit 是 0ac45fe（旧提交是模态写法，不能混用）。返回这个 SHA。"""
    path = check.v7_calibration_path()
    record = path.parent/IMPORT_RECORD
    if not path.exists():
        raise ValueError(f"缺少 v7 标定 {path}：先运行 python tools/import_v7_calibration.py")
    if not record.exists():
        raise ValueError(f"缺少 {record}：v7 标定必须用 tools/import_v7_calibration.py 导入，不能在本目录里重新标定")
    entry = read(record).get("files", {}).get(path.name)
    digest = cache.file_sha(path)
    if entry is None or entry.get("sha256") != digest:
        raise ValueError(f"{path.name} 和 {IMPORT_RECORD} 的导入记录不符：本目录的 v7 标定被改过或不是导入的")
    if entry.get("v7_commit") != V7_COMMIT:
        raise ValueError(f"{path.name} 的导入记录 v7_commit 是 {entry.get('v7_commit')}，应为 {V7_COMMIT}"
                         "（旧提交是模态写法，请 git pull 到 0ac45fe 后删掉本目录的 v7 标定和 IMPORTED.json 重新导入）")
    return digest


# S26a：补跑标定所依据的基础标定（σ_z、λ）从哪来。v7-import：v7 树（0ac45fe）的标定由 tools/import_v7_calibration.py 导入
# （16 §3.1，补跑在 v7 的 5 个场景上，默认）；local：本目录自己的 run.py calibrate 写的（v8 任务表的 --stage addon：
# 补跑条件和 v8 的 v7 条件用同一份标定，场景含 gray_scott、push 等 v7 没有的）。
BASE_CALIBRATIONS = ("v7-import", "local")
LOCAL_HEADER = "# v7 标定（run.py calibrate 自动写入，勿手改）："   # workflow.write_v7_calibration 的首行前缀


def require_local_calibration() -> str:
    """S26a：local 模式的基础标定是本目录 run.py calibrate 写的那份：首行是 workflow.write_v7_calibration 的表头
    （数据集 tag 和步数都对得上），sigma_z、time_weight、space_weight 是有限正数（整体流结构的根里 time_weight 必须是 0），且不是导入的 v7 标定
    （IMPORTED.json 里有这个文件名的记录就拒绝：同一个文件不能两种来源混用）。返回这个文件的 SHA。"""
    path = check.v7_calibration_path()
    if not path.exists():
        raise ValueError(f"缺少基础标定 {path}：local 模式要先在本目录跑 python run.py calibrate（v8 任务表的 C 段）")
    record = path.parent/IMPORT_RECORD
    if record.exists() and path.name in read(record).get("files", {}):
        raise ValueError(f"{path.name} 是从 v7 导入的（{IMPORT_RECORD} 有记录），不是本目录 run.py calibrate 写的：local 模式不收；"
                         "v7 场景的补跑用 --base-calibration v7-import，v8 的补跑请在另一份工作树里跑")
    text = path.read_text(encoding="utf-8")
    header = f"{LOCAL_HEADER}{data.datasets.active().tag}，{check.v7_updates()} 步"
    if text.split("\n", 1)[0] != header:
        raise ValueError(f"{path.name} 的首行不是 run.py calibrate 写的表头（应为 {header!r}）：local 模式只收本目录 calibrate 的输出")
    value = yaml.safe_load(text)
    if type(value) is not dict:
        raise ValueError(f"{path.name} 不是 YAML 映射")
    # TIERB-fix1：整体流结构的 run.py calibrate 只标 λ_s，time_weight 写 0.0（时间一致性由结构保证，checks.load_protocol 也要求它是 0）；
    # 这种根里 time_weight 必须恰好是 0，其余变体照旧要有限正数
    structural = "structure" in check.v7_variant()
    for name in ("sigma_z", "time_weight", "space_weight"):
        number = value.get(name)
        if name == "time_weight" and structural:
            if type(number) not in (int, float) or number != 0:
                raise ValueError(f"{path.name} 的 time_weight 必须是 0（整体流结构的标定只标 λ_s），现在是 {number!r}")
            continue
        if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
            raise ValueError(f"{path.name} 的 {name} 必须是有限正数，现在是 {number!r}（run.py calibrate 没跑完？）")
    return cache.file_sha(path)


def require_base_calibration(base: str) -> str:
    """S26a：按来源核基础标定，返回它的 SHA。v7-import 就是 require_imported_v7_calibration（行为不变）。"""
    if base == "v7-import":
        return require_imported_v7_calibration()
    if base == "local":
        return require_local_calibration()
    raise ValueError(f"base calibration must be one of {BASE_CALIBRATIONS}, got {base!r}")


def _jepa_only(condition, device):
    """16 §3.2 第 2 步，S10b §4.1：返回 (模型, 两个权重为 0 的损失配置)。"""
    if condition == "fixed_fourier":
        config = check.load_protocol()
        loss = loss_config_from_protocol(config["loss"])
        return build_fixed_fourier(config["model"], check.model_seed(), device), replace(loss, time_weight=0., space_weight=0.)
    if condition == "transformer_consistency":
        # TIERB：时间一致性走损失（整体流结构的协议写 structure，TF 没有这个结构；conditions.tf_consistency_loss），λ 仍都是 0
        from .conditions import tf_consistency_loss
        model, loss = comparison.build_condition("matched_transformer", device)
        return model, tf_consistency_loss(loss)
    if condition == "po_jepa_rollout_sup":   # 08 §6：和 v7 的 workflow.calibrate_weights 相同的模型和零权重
        # S28d：切分跟变体走（S28b 固定二等分已撤），和同一变体的基础标定、rollout_sup 训练同一种切分
        return comparison.build_condition("po_jepa_no_consistency", device)
    raise ValueError(f"only {', '.join(calibration.calibrated_conditions())} use the add-on calibration")


def _gradient_norms(condition, model, batch, loss, step) -> dict:
    """三项梯度范数，键 jepa、time、space、grad_jepa、grad_time、grad_space（16 §3.2 第 5 步）。
    S28b：step 是这批在查询序列里的序号，多段切分按它抽 k。"""
    if condition == "transformer_consistency":
        # TIERB：另记两项梯度的内积 grad_time_space_dot（同一次求导），供标定后算 share_combined；λ 的计算不读它
        norms, gradients = calibration.generic_gradients(model, batch, loss_config=loss, step=step)
        return dict(norms, grad_time_space_dot=_dot(gradients["time"], gradients["space"]))
    if condition == "po_jepa_rollout_sup":   # time 一格是 L_roll（08 §6）；S28d：多段切分按批序号抽 k
        return calibration.rollout_gradient_norms(model, batch, loss_config=loss, step=step)
    return training.consistency_gradient_norms(model, batch, loss_config=loss, step=step)


def _dot(first, second) -> float:
    """两组同序逐参数梯度的内积（float64；None 视为零）。"""
    return sum(float((a.double()*b.double()).sum()) for a, b in zip(first, second, strict=True) if a is not None and b is not None)


def combined_share(row: dict, time_weight: float, space_weight: float):
    """TIERB（A4 另报，只记录）：一批上 ‖λ_t g_t + λ_s g_s‖/‖g_jepa‖（w = 1），由这批的 |g_t|、|g_s|、<g_t, g_s> 按
    Gram 展开算（标定时 λ 要等全部批量完才知道，逐参数梯度不留）；强抵消时有舍入，负值截到 0。g_jepa 为 0 时 None。"""
    square = (time_weight*row["grad_time"])**2+(space_weight*row["grad_space"])**2+2*time_weight*space_weight*row["grad_time_space_dot"]
    return math.sqrt(max(square, 0.))/row["grad_jepa"] if row["grad_jepa"] > 0 else None


def _pretrain_step(condition, model, optimizer, batch, loss, completed):
    """只做 JEPA 的一步：Transformer 走 matched_transformer 的单步，fixed_fourier、po_jepa_rollout_sup 和 v7 的 calibrate
    一样走 no_consistency。"""
    if condition == "transformer_consistency":
        return comparison.condition_step("matched_transformer", model, optimizer, batch, loss, completed)
    return training.train_step(model, optimizer, batch, loss_config=loss, completed_steps=completed, condition="no_consistency")


# 每个条件标定哪几个 λ（键是 _gradient_norms 返回的梯度范数名）；po_jepa_rollout_sup 只标 time 那格的 λ_r（08 §6）
CALIBRATED_TERMS = dict(fixed_fourier=(("time_weight", "grad_time"), ("space_weight", "grad_space")),
                        transformer_consistency=(("time_weight", "grad_time"), ("space_weight", "grad_space")),
                        po_jepa_rollout_sup=(("time_weight", "grad_time"),))


def _summary(rows) -> dict:
    return dict(median={k: statistics.median(r[k] for r in rows) for k in rows[0]},
                mean={k: sum(r[k] for r in rows)/len(rows) for k in rows[0]})


def calibrate_condition(condition, features, device) -> dict:
    """一个条件的标定记录。键是 v7 calibration.json 的键加 condition；v7_calibration_file、v4_overlay_sha256_after 等
    由 calibrate_addon 在全部条件都完成后补上。"""
    config = check.load_protocol()
    cal = config["calibration"]
    pre, count, rho = cal["pretrain_updates"], cal["batches"], cal["rho"]
    sequence, _ = comparison.learning.make_query_sequence(config)
    if pre+count > len(sequence):
        raise ValueError("pretrain_updates+batches exceeds the training sequence")
    model, loss = _jepa_only(condition, device)
    model.train()

    def rows(queries, first_step):
        return [_gradient_norms(condition, model, data.load_training_batch(features, q, device=str(device)), loss, first_step+i)
                for i, q in enumerate(queries)]

    initial = rows(sequence[:count], 0)
    optimizer = comparison.make_optimizer(model)
    history = []
    for step in range(pre):
        batch = data.load_training_batch(features, sequence[step], device=str(device))
        result = _pretrain_step(condition, model, optimizer, batch, loss, step)
        history.append(dict(step=result.completed_steps, grad_norm_before_clip=result.grad_norm, **result.loss_values))
        if result.completed_steps % 50 == 0:
            print(f'calibrate-addon {condition} pretrain {result.completed_steps}/{pre} jepa={result.loss_values["jepa"]:.4f}', flush=True)
    measured = rows(sequence[pre:pre+count], pre)
    after, before = _summary(measured), _summary(initial)
    median = after["median"]
    weights, initial_weights = {}, {}
    if condition == "po_jepa_rollout_sup":   # 08 §6：λ_s 不重标，用基础标定的值（协议 loss.space_weight）
        weights["space_weight"] = config["loss"]["space_weight"]
        if type(weights["space_weight"]) not in (int, float):
            raise ValueError("po_jepa_rollout_sup needs a finite positive base space_weight (run.py calibrate first)")
        if not math.isfinite(weights["space_weight"]):
            raise ValueError("po_jepa_rollout_sup base space_weight is nonfinite (run.py calibrate first)")
        if not weights["space_weight"] > 0:
            raise ValueError("po_jepa_rollout_sup needs a positive base space_weight (run.py calibrate first)")
    for name, key in CALIBRATED_TERMS[condition]:
        if not median[key] > 0:
            raise ValueError(f"{condition}: median {key} = {median[key]!r}; λ 的分母为 0，不能标定（不除出 inf）")
        weights[name] = rho*median["grad_jepa"]/median[key]
        if not math.isfinite(weights[name]):
            raise ValueError(f"calibrated weight is nonfinite: {condition}.{name}")
        if not weights[name] > 0:
            raise ValueError(f"calibrated weight must be positive: {condition}.{name}")
        # 初始状态只记录：transformer_consistency 的 p_out 零初始化，一致性梯度恰为 0，记 None（S10b §9 第 13 条）
        initial_weights[name] = rho*before["median"]["grad_jepa"]/before["median"][key] if before["median"][key] > 0 else None
    graph = config["model"]["graph"]
    extra = {}
    if condition == "transformer_consistency":   # TIERB：标定出的 λ_t、λ_s 下、标定那几批、w = 1 的两项合起来占比，取中位数（同 λ 的统计量）
        values = [combined_share(r, weights["time_weight"], weights["space_weight"]) for r in measured]
        values = [v for v in values if v is not None]
        extra = dict(share_combined=statistics.median(values) if values else None,
                     share_combined_definition="median over calibration batches of |λ_t g_t + λ_s g_s| / |g_jepa| at w = 1")
    return dict(condition=condition, rho=rho, batches=len(measured), statistic="median", method="v6_after_jepa_pretraining",
                pretrain_updates=pre, pretrain_history=history, per_batch=measured, median=median, mean=after["mean"],
                initial_state=dict(per_batch=initial, **before, **initial_weights), **weights,
                graph=dict(sigma_x=graph["sigma_x"], sigma_z=graph["sigma_z"], max_modes=graph["max_modes"]),
                v4_overlay_sha256_before=cache.file_sha(OVERLAY),
                space_weight_source="base_calibration" if condition == "po_jepa_rollout_sup" else "calibrated",
                note="仿真补跑标定；λ 写进 configs/calibration/addon/，三个种子共用"
                     + ("；po_jepa_rollout_sup 的 time 一格是 L_roll，time_weight 即 λ_r" if condition == "po_jepa_rollout_sup" else ""), **extra)


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def _publish(path: Path, text: str) -> None:
    """同目录临时文件写完、fsync，再硬链接发布（目标已存在就失败，不覆盖）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def calibrate_addon(features, output, device, base="v7-import") -> dict:
    """16 §3.2：output 是已建好的空目录。依次标定 calibration.calibrated_conditions()（默认变体是 CALIBRATED_CONDITIONS，主结构只有 rollout_sup），全部完成后写记录和补跑标定文件，返回写入的内容。
    base（S26a）是基础标定的来源（BASE_CALIBRATIONS）；记录里的 v7_calibration_* 指的就是这份基础标定，另记 base_calibration。"""
    check.require_variant_allowed(None, "补跑标定")   # G14-fix1（Codex G14 P1）：直接调用也拦住
    check.require_consistency_switches_allowed(None, "补跑标定", builds_other_conditions=True, addon_command=True)   # CNORM1 Codex P2
    path = calibration.addon_calibration_path()
    if path.exists():
        raise ValueError(f"补跑标定文件已存在：{path}。它可能已被训练任务用过，不覆盖；确实要重标定请先告诉 Jerry")
    v7_file = check.v7_calibration_path()
    v7_sha = require_base_calibration(base)
    # MS：主结构变体（BE 或档位）下只标 po_jepa_rollout_sup（calibration.calibrated_conditions），不建 TF、fixed_fourier
    calibrated = calibration.calibrated_conditions()
    if not calibrated:   # TIERB：当前变体一个补跑条件都建不出来（run.py 和 checks 已经拦了，这里防直接调用）
        raise ValueError("当前变体没有能标定的补跑条件")
    results = {c: calibrate_condition(c, Path(features), device) for c in calibrated}
    if require_base_calibration(base) != v7_sha:
        raise ValueError("v7 calibration file changed during calibrate-addon")
    protocol = check.load_protocol()
    source = (f"calibrate-addon：JEPA 预训练 {protocol['calibration']['pretrain_updates']} 步后，"
              f"{protocol['calibration']['batches']} 批梯度范数的中位数；{output.parent.name}")
    payload = {c: dict(rho=r["rho"], time_weight=r["time_weight"], space_weight=r["space_weight"], source=source)
               for c, r in results.items()}
    partition = protocol["loss"].get("temporal_partition", "bisection")
    if partition != "bisection" and "po_jepa_rollout_sup" in payload:   # S28d：λ_r 是对 2^k 段滚动标的（calibration.entry_keys）；TIERB：正式方法档位根不标它
        payload["po_jepa_rollout_sup"][calibration.ROLLOUT_PARTITION_KEY] = partition
    payload.update(sigma_z_used=protocol["model"]["graph"]["sigma_z"], v7_calibration_sha256=v7_sha)
    header = f"# 仿真补跑标定（run.py calibrate-addon 自动写入，勿手改）：{data.datasets.active().tag}，{check.v7_updates()} 步\n"
    text = header+yaml.safe_dump(payload, allow_unicode=True, sort_keys=True)
    if yaml.safe_load(text) != payload:
        raise ValueError("add-on calibration YAML does not round-trip")
    for c, r in results.items():
        cache._write_json(output/f"calibration-{c}.json", dict(r, v7_calibration_file=_relative(v7_file),
            v7_calibration_sha256=v7_sha, base_calibration=base, addon_calibration_file=_relative(path), v4_overlay_sha256_after=cache.file_sha(OVERLAY)))
    _publish(path, text)
    check.forget_calibration_read(path)   # prereg item 31(a): the file this process just wrote is read fresh by the check below
    try:
        for c in calibrated:      # 训练任务读这个文件时的核对（S10b §4.2）必须通过
            if calibration.load_addon_weights(c) != dict(time_weight=results[c]["time_weight"], space_weight=results[c]["space_weight"]):
                raise ValueError("add-on calibration file reads back different weights")
    except Exception:
        path.unlink()
        raise
    print(yaml.safe_dump(payload, allow_unicode=True, sort_keys=True), flush=True)
    print(f"已写入 {_relative(path)}，可以开始 D 段。", flush=True)
    return payload

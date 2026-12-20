"""固定训练查询编排，复用完整预测器与式14—17更新。

仅安排批次、更新、验证和保存；真实入口由统一工作流检查资源与来源。
"""

import argparse

from dataclasses import asdict, fields, replace

import math

from pathlib import Path

import time

import torch

from . import checks as check

from . import data as data

from . import training as training

from po_jepa.losses import LossConfig

ROOT = Path(__file__).resolve().parents[3]

LOSS_NAMES = {"jepa", "time", "space", "weighted_time", "weighted_space", "total"}
# SEG：分段真值监督打开（LossConfig.segment_truth_weight > 0）时每步日志多这两格：L_seg 和 w(s)·β·L_seg（已计入 total）
SEGMENT_LOSS_NAMES = {"segment_jepa", "weighted_segment"}

# METHOD 开关一：粗尺度状态损失打开（LossConfig.coarse_state_weight > 0）时多这两格：L_c 和 λ_g·L_c（已计入 total）
COARSE_LOSS_NAMES = {"coarse_state", "weighted_coarse"}

# MRES：多分辨率对照臂打开（LossConfig.multires_weight > 0）时多这两格：L_JEPA^{8×8} 和 μ·L_JEPA^{8×8}（已计入 total）
MULTIRES_LOSS_NAMES = {"multires_jepa", "weighted_multires"}

def loss_names(config) -> set:
    """一次更新的日志键：默认六格；分段真值监督打开时再加 SEGMENT_LOSS_NAMES，粗尺度状态损失打开时再加 COARSE_LOSS_NAMES，
    多分辨率对照臂打开时再加 MULTIRES_LOSS_NAMES。"""
    names = LOSS_NAMES | SEGMENT_LOSS_NAMES if getattr(config, "segment_truth_weight", 0.) > 0 else LOSS_NAMES
    names = names | COARSE_LOSS_NAMES if getattr(config, "coarse_state_weight", 0.) > 0 else names
    return names | MULTIRES_LOSS_NAMES if getattr(config, "multires_weight", 0.) > 0 else names

def make_query_sequence(config: dict) -> tuple[list, torch.Tensor]:
    """CPU generator2703 逐行抽轨迹→起点→时长，不消耗模型全局 RNG。

    输出全部 2000×4 查询及预生成完成时的 ByteTensor 状态。训练按序列
    游标读取，不从该末状态再抽下一批；时长为周期，物理秒由数据接口换算。
    """
    if config != check.load_protocol():
        raise ValueError("F04 requires the complete unchanged F01 protocol")
    generator = torch.Generator(device="cpu").manual_seed(config["randomness"]["window_seed"])
    mixture = data.datasets.mixture()
    sequence = []
    for _ in range(config["training"]["updates_per_condition"]):
        rows = []
        for _ in range(config["training"]["microbatch"]):
            while True:
                if mixture is not None:
                    # CTX 混合数据：每行先均匀抽一个数据集，再在它的训练段里照旧抽编号、起点、时长；混合数据关时不走这一支、不多消耗随机数
                    spec = mixture.components[int(torch.randint(len(mixture.components), (), generator=generator))]
                else:
                    spec = data.datasets.active()
                # DATA8K：先抽训练段下标再换成编号；普通数据集 train_id 是恒等，抽样序列和以前逐位相同
                tid = spec.train_id(int(torch.randint(spec.train, (), generator=generator)))
                # CTX32：起点区间由这一行的数据集和编号定（datasets.usable_start_bounds）：登记上下文数据集 [最早可用起点, 56]
                # （M3 从这条轨迹瞄准的第一次接触起，规格书 v1.2 §3.8；其余是 [32, 56]），其余数据集 [0, 20]——
                # 其余数据集仍是 randint(21) 加 0，抽样序列和以前逐位相同
                first, last = data.datasets.usable_start_bounds(tid, spec)
                start = first+int(torch.randint(last-first+1, (), generator=generator))
                durations = config["queries"]["jepa_duration_cycles"]
                duration = durations[int(torch.randint(len(durations), (), generator=generator))]
                # TT8：成对样本分支只取未来跨过第一处不同动作的窗口（t0 + min(T, 3) > d，3 = 各臂读的最短未来，见
                # datasets.DatasetSpec.window_allowed），否则整行重抽（数据集、轨迹、起点、时长一起），
                # 抽到的是“可用窗口”上的均匀分布；不带分支的数据集每行一次就过，抽样序列和以前逐位相同
                if spec.window_allowed(tid, start, duration):
                    break
            rows.append(data.WindowQuery(tid, start, duration) if mixture is None
                        else data.MixtureWindowQuery(tid, start, duration, dataset=spec.tag))
        sequence.append(rows)
    return sequence, generator.get_state().clone()

def _learning_batch(features, rows, device, output, sequence_sha):
    """复用 train-only 真实组批；新增消费者身份，不改冻结 Z 的历史生成来源。"""
    batch = data.load_training_batch(features, rows, device=str(device))
    data.write_collections(batch, output/"source-collections")
    provenance = dict(batch.provenance)
    provenance["source_files_sha256"] = dict(provenance.get("source_files_sha256", {}))
    name = "src/po_jepa/runtime/learning.py"
    provenance["source_files_sha256"][name] = data.cache.file_sha(ROOT/name)
    provenance["f04_query_sequence_sha256"] = sequence_sha
    provenance["f04_generator_state_stage"] = "after_complete_sequence_pre_generation"
    return replace(batch, provenance=provenance)


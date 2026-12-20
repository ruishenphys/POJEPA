"""完整更新诊断与100次更新/400窗口验证成本检查。

五次 Phi、式14—17与 AdamW 共同复用训练实现。显式调用才读缓存或
构造模型，目标设备须符合协议；资源试跑状态不保存为正式 checkpoint。
"""

from contextlib import ExitStack, contextmanager

from dataclasses import asdict, fields

from pathlib import Path

import argparse

import csv

import hashlib

import json
import math

import os

import platform

import shutil

import statistics

import subprocess

import sys

import time

import traceback

from unittest.mock import patch

import torch

import yaml

from po_jepa import datasets
from . import data as data
from . import training as training
from . import environment
from po_jepa.dynamics import DynamicsConfig, IntegratorConfig, ModalDynamics

from po_jepa.losses import LossConfig

from po_jepa.metrics import future_error

from po_jepa.model import POJEPA, ProjectionConfig
from po_jepa.scene_context import cat_observations   # CTX：拼观测时一并拼上下文（没挂时就是 torch.cat）

from po_jepa.spectral import GraphConfig, GraphSpectrum

ROOT = Path(__file__).resolve().parents[3]

PROTOCOL_ENV = "PO_JEPA_PROTOCOL"
UPDATES_ENV = "PO_JEPA_UPDATES"
# SCALE（2026-12-04，Jerry 卡上定规模阶梯用“训练量放大”跑）：20000 = 微批 32、2 万步（configs/train/v7.yaml 的 schedules）
# SCHED（2026-12-20）：40000、60000 = 步数探测的两档更长日程（微批 32，比例同 20000 档）；P2：500 = 端到端冒烟档（不进任何正式结果）
V7_UPDATES = (500, 2000, 10000, 20000, 40000, 60000)

def is_v7() -> bool:
    """run.py 的 v7 命令设置 PO_JEPA_PROTOCOL=v7；未设置时与 v6 完全相同。"""
    value = os.environ.get(PROTOCOL_ENV, "v6")
    if value not in ("v6", "v7"):
        raise ValueError(f"{PROTOCOL_ENV} must be v6 or v7")
    return value == "v7"

def v7_updates() -> int:
    value = os.environ.get(UPDATES_ENV, "10000")
    if not value.isdigit() or int(value) not in V7_UPDATES:
        raise ValueError(f"{UPDATES_ENV} must be one of {V7_UPDATES}")
    return int(value)

# S28b：v7 协议下选时间一致性切分（M1）的变体；不设时就是原来的二等分。P_out 初始化（M2）只剩 Xavier：零初始化在
# Jerry 11-25 改用 dyadic-xavier 后淘汰，2026-12-14 删除（CLEAN）。环境变量和 run.py --readout-init 保留、只收 xavier
# （已发出的任务行都显式写了 --readout-init xavier），变体 dict 照旧带 readout_init="xavier"，job.json、预登记逐键不变。
PARTITION_ENV = "PO_JEPA_TEMPORAL_PARTITION"
READOUT_INIT_ENV = "PO_JEPA_READOUT_INIT"
READOUT_INITS = ("xavier",)
V7_VARIANT_DEFAULT = dict(temporal_partition="bisection", readout_init="xavier")
# C3（方案 2026-11-22 `c3-plan/2026-11-22_mode-ablation-plan.md`）：补空间。K 只剩 16（导师 10-27 的 K=16 固定）：
# K 消融的 32、64、取满在 Jerry 11-30 定主结构 K16c 后淘汰，2026-12-14 删除（CLEAN）；PO_JEPA_MODES 和 run.py --modes 保留、只收 16。
# 不建补空间时变体 dict 里没有 complement 键（C-2 及以前的 job.json、预登记、标定文件名逐键不变）。
MODES_ENV = "PO_JEPA_MODES"
COMPLEMENT_ENV = "PO_JEPA_COMPLEMENT"
MODES = ("16",)
COMPLEMENTS = ("none", "shared")
# G14（2026-11-25，导师 Tomas 建议试更小的一致性系数）：在本变体标定出的 λ_t / λ_s 上再乘一个缩放系数。只有 1、0.5、0.25
# 三档（都是 2 的幂，乘法在 float64 里精确）；默认 1 时变体 dict 里没有这两个键（以前的 job.json、预登记、标定逐键不变）。
# 缩放不改标定文件名：λ 是同一变体的标定值乘系数，不另标定；calibrate 在缩放下拒跑（workflow.write_v7_calibration）。
TIME_SCALE_ENV = "PO_JEPA_TIME_WEIGHT_SCALE"
SPACE_SCALE_ENV = "PO_JEPA_SPACE_WEIGHT_SCALE"
WEIGHT_SCALES = ("1", "0.5", "0.25")
# λ 来自基础标定（而不是补跑标定或恒为 0）的条件，才能缩放；其余条件在建模型时拒绝（G14-fix1，Codex G14 P1：不靠入口参数，
# 只设环境变量也拦得住）
WEIGHT_SCALE_CONDITIONS = ("po_jepa_full", "po_jepa_time_only", "po_jepa_space_only")
# STAB（2026-11-30 的“最小稳定化”：F 的谱范数上限和阻尼下限）在 Jerry 11-30 22:12 改选限放大结构 BE 后淘汰，2026-12-14 删除
# （CLEAN）。环境变量和 run.py --spectral-cap / --damping-floor 保留、只收默认的 none / 0（阶梯等已发出的任务行都显式写了它们）。
SPECTRAL_CAP_ENV = "PO_JEPA_SPECTRAL_CAP"
DAMPING_FLOOR_ENV = "PO_JEPA_DAMPING_FLOOR"
# INV（2026-11-30，Jerry 决策卡定方案一“读入读出互逆”，新口径）：W_in W_out = I 的参数化（model.py 模块说明），
# off（默认）/ a（W_in = Uᵀ、W_out = U）/ b（带尺度 S 和自由读出 G）。默认 off 时变体 dict 里没有这个键，以前的 job.json、预登记、
# 标定文件名、检查点逐键不变。它改模型的前向和参数，所以进标定文件名（~inva / ~invb），要重新标定 λ。只接 Xavier 初始化。
READOUT_INVERSE_ENV = "PO_JEPA_READOUT_INVERSE"
READOUT_INVERSES = ("off", "a", "b")
# SEG（2026-11-30 统一方案；进不进补训等 Jerry 的卡）：分段真值监督 β（LossConfig.segment_truth_weight），0（默认）/ 1。
# 和 G14 的权重缩放同一写法：只改目标式、不改模型前向，所以不进标定文件名（λ 沿用同一变体的标定），汇总分组和结果目录接 ~st1；
# 只有 SEGMENT_TRUTH_CONDITIONS 能建模型，标定、补跑标定、同步数对照一律拒绝。默认 0 时变体 dict 里没有这个键。
SEGMENT_TRUTH_ENV = "PO_JEPA_SEGMENT_TRUTH"
# SEGSUP（2026-12-05，Jerry 定打开分段真值监督支撑“分步预测比直接预测好”，AUDIT1 #9）：加 0.5、2 两档，只给规模阶梯之外的
# 额外训练臂在小档上看 β 的敏感性（make_small_validation_jobs --stage scale-segment-truth）；β 和 JEPA 项同一个距离、同一单位，
# β = 1 是“预热结束后分段终点和直接预测用同一个距离、同一个系数对真值”（共享参数上的梯度不必相等，两条路径的雅可比不同），是主设定。0、1 的含义和以前逐位相同。
SEGMENT_TRUTHS = ("0", "0.5", "1", "2")
SEGMENT_TRUTH_CONDITIONS = ("po_jepa_full", "po_jepa_space_only", "transformer_consistency")
# BE（2026-11-30，统一方案第二阶段，`unified-plan/2026-11-30_bounded-expansion-design.md`；进不进补训等 Jerry 的卡）：限放大结构，
# off（默认）/ be（连接只按相对位置）/ bec（打分加有界的内容项）。默认 off 时变体 dict 里没有这个键，以前的 job.json、预登记、
# 标定文件名、检查点逐键不变。它改模型的前向和参数，所以进标定文件名（~be / ~bec，接在 ~inv<x> 后面），要重新标定 λ。
# 只接 K16c（complement shared）、读入读出互逆 a/b（BE 自带固定上限和 γ₀）。
# 只建 PO-JEPA 动力学的条件能用（BOUNDED_EXPANSION_CONDITIONS）；TF、Koopman、AC、identity、fixed_fourier 不受这个开关影响，
# 开着它建这些条件会报错，免得结果写进名不副实的 ~be 目录。
BOUNDED_EXPANSION_ENV = "PO_JEPA_BOUNDED_EXPANSION"
BOUNDED_EXPANSIONS = ("off", "be", "bec")
BOUNDED_EXPANSION_STRUCTURE = dict(be="position", bec="content")   # 环境变量取值 → DynamicsConfig.bounded_expansion
# BE-fix1（Codex BEcode1 P2）：原来不含 po_jepa_rollout_sup，因为它要补跑标定（calibrate-addon），而补跑标定会建 TF，BE 下被拒绝。
# MS（2026-12-13，正式任务表接主结构）：补跑标定在 BE 下只标 rollout_sup 的 λ_r（addon.calibration.calibrated_conditions），
# 不建 TF、fixed_fourier，所以单列一个元组放行它（不借旧结构的 λ：标定文件名跟变体走，~be~paint 另一份）
BOUNDED_EXPANSION_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "po_jepa_time_only", "po_jepa_space_only")
BOUNDED_EXPANSION_ADDON_CONDITIONS = ("po_jepa_rollout_sup",)
# 仿真场景的控制协议：物理范围 [−0.5, 0.5]²、scale 1、offset 0，和 runtime.cache._window_controls 里那一个逐参数相同
# （cache.py 的源码被锁定，见 tests/test_addon_long_window.py，所以抄在这里，由 tests/test_be_bounded_expansion.py 用 ast 对照）。
# 由它算模型侧动作的欧氏模长上界 |a|_max = √0.5；BE 的 B 通路上限 c_B = action_path_budget / |a|_max；积分时动作超出它直接报错
# （dynamics.token_forcing）
# SCALE（2026-12-04，规模阶梯，configs/train/scale.yaml）：主结构（K16c + 互逆 b + BE 带画图部分）和同规模 TF 的参数规模档位。
# base（默认）= 现在的 22.8 万规模，不读 scale.yaml，变体 dict 里没有这个键，以前的 job.json、预登记、标定文件名、检查点逐键不变。
# 别的档位改模型的宽度，所以进标定文件名（~s1m、~s10m，接在 ~be~paint 后面），每档各自标定 λ。只接 BE 带画图部分的主结构（be；
# bec 没有配法），在这个变体下 matched_transformer 也能建（同规模 TF，形状取本档位的配置，参数数和本档 PO 差在 1% 以内）。
SCALE_ENV = "PO_JEPA_SCALE"
SCALES = ("base", "1m", "3m", "10m", "30m", "100m")
# AUDIT1 #7（2026-12-05，Jerry 卡上定）：只有画图部分的训练臂 painter_only（画图部分单独当预测器，规格取同一档位，
# runtime/painter_only.py）也只在档位下能建，和同档主结构同一个变体、同一个结果根
SCALE_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer", "painter_only")
# SPLIT（2026-12-13，Jerry 看完一致性审查说“已经找到问题就直接改”）：只开时间一致性、只开空间一致性的两个单项消融也能在档位下建，
# 用来拆开 1m 档“去掉一致性反而高”来自哪一项。它们是 addon.conditions.build 的同一个 build_full_model（同档宽度、同一份标定的 σ_z），
# 只把另一项的 λ 置 0（time_only：λ_s = 0；space_only：λ_t = 0），所以和同档 po_jepa_full 同一个变体、同一个结果根、同一份标定，
# 初始权重和 full 逐位相同。单列一个元组，不并进 SCALE_CONDITIONS（阶梯的条件集合和以前的测试、任务表不变）。
SCALE_SPLIT_CONDITIONS = ("po_jepa_time_only", "po_jepa_space_only")
# MS（2026-12-13，正式任务表接主结构）：有真值滚动对照 po_jepa_rollout_sup 也能在档位下建。它是 addon.conditions.build 的同一个
# build_full_model（同档宽度、同一份基础标定的 σ_z 和 λ_s），λ_r 读同档同变体的补跑标定（calibrate-addon 在档位下只标这一项），
# 初始权重和同档 po_jepa_full 逐位相同。单列一个元组，不并进 SCALE_CONDITIONS（阶梯的条件集合和以前的测试、任务表不变）。
SCALE_ADDON_CONDITIONS = ("po_jepa_rollout_sup",)
# LSCORE（2026-12-05，Jerry 卡上定阶梯主统计量，AUDIT1 #14）：档位下另放行 identity（“不动”：预测 = 起点帧）。它没有参数、输出和变体无关，
# 只用来给阶梯主分数当分母（tools/summarize_ladder.py）；不建任何带档位宽度的模型，所以不进 SCALE_CONDITIONS。
SCALE_REFERENCE_CONDITIONS = ("identity",)
# TIERB（2026-12-16，Stage 1 方案 §4 P4、P6；docs/segments/TIERB.md）：两个对照也在档位下配好。
#   transformer_consistency（A4，TF 加一致性；Jerry 12-16 11:36 UTC 卡上定“时间加空间两项”）：模型就是同档 matched_transformer
#     （同一个登记规格、同一个 model_seed，初始权重逐位相同），λ_t、λ_s 由同档同变体的补跑标定在 TF 上按 ρ = 1 标；
#     空间项的形式跟协议（--space-structure 带 inv 时是尺度不变形式，和 LF 同一项）；时间项一律走损失（TF 没有结构上的时间一致性，
#     整体流结构协议里的 time_consistency=structure 对它改回 loss）。
#   jepa_wm_small（A6，JEPA-WM 配方的参数匹配版）：宽、头、层取同档 TF（scale.yaml），前馈隐层宽从 configs/train/scale_baselines.yaml
#     的三个预登记候选里按“和本档 PO 参数差最小、差 ≤ 1%”选（comparison.choose_jepa_wm），训练配方（4 帧片段、teacher forcing + 2 步
#     滚动、学习率、权重衰减）和基础档相同。
# 两者和 SCALE_CONDITIONS 分开列，阶梯的条件集合和以前的测试、任务表不变。DINO-WM、AC-small、官方 AC 在档位下仍没有配法，照旧拒绝。
SCALE_BASELINE_CONDITIONS = ("transformer_consistency", "jepa_wm_small")
# TIERB：正式方法（整体流结构 --structure lf/lf-drive、空间一致性结构 --space-structure）的档位根里也放行这几个对照和 identity，
# Stage 1 的 2×2（LF、TF × 加不加一致性）和 JEPA-WM 臂因此在同一个结果根、同一份标定（σ_z）、同一份预登记里。TF、JEPA-WM 的结构不读
# 这两个开关（TF 只在 dg 打开时多块内一阶矩读入，和 SSTR2 的写法相同），所以和放在现结构根里是同一个模型。只在档位下放行：基础规模的
# LF/SSTR 根照旧只收 PO 两个条件（比较用同档阶梯的那条 TF）。
TIER_ROOT_BASELINE_CONDITIONS = ("matched_transformer", *SCALE_BASELINE_CONDITIONS)
# METHOD（2026-12-05，进步空间分析 §4 第 7 项；Jerry 18:59 UTC 定：数据、步数、参数档位、评测都和对比模型一致时，方法自己加的
# 损失或改动属于方法本身）：阶梯诊断出病因后能直接打开的四个方法开关，默认都关，关时变体 dict 里没有这些键，job.json、预登记、
# 标定文件名、检查点、数值都和以前逐位相同。都只接主结构（BE 带画图部分）；docs/segments/METHOD.md 有推导和用法。
#   一 粗尺度状态损失 coarse_state（λ_g = 0.1 / 1）：只改目标式、多一个 520 参数的头，λ 沿用同一变体的标定（不进标定文件名），
#      汇总分组和结果目录接 ~cs<λ_g>；只给 po_jepa_full、po_jepa_no_consistency，标定类命令拒绝。要先跑 run.py coarse-code。
#   二 一致性梯度不进画图部分 painter_consistency=stop：只改梯度路径，λ 沿用同一变体的标定（不进标定文件名），接 ~pcstop；
#      只给 po_jepa_full，标定类命令拒绝。
#   三 放宽动作通路预算 action_budget（0.2，默认 0.05）、同档加宽动力学 dynamics_width=wide（只在 1m、3m 档）：改模型前向，进标定
#      文件名（~ab0.2、~dwide），要按新结构重新标定 λ；只给 po_jepa_full、po_jepa_no_consistency 和标定。
#   四 截断处平滑收拢 cutoff_taper（δ_rel = 0.05，默认 0；2026-12-05 截断与动作通路替代方案报告第 1 部分）：改喂给 A 的特征值，
#      改前向，进标定文件名（~ct0.05）；只给 po_jepa_full、po_jepa_no_consistency 和标定。
COARSE_STATE_ENV = "PO_JEPA_COARSE_STATE"
COARSE_STATES = ("0", "0.1", "1")
PAINTER_CONSISTENCY_ENV = "PO_JEPA_PAINTER_CONSISTENCY"
PAINTER_CONSISTENCIES = ("pass", "stop")
ACTION_BUDGET_ENV = "PO_JEPA_ACTION_BUDGET"
ACTION_BUDGETS = ("0.05", "0.2")
DYNAMICS_WIDTH_ENV = "PO_JEPA_DYNAMICS_WIDTH"
DYNAMICS_WIDTHS = ("tier", "wide")
WIDE_DYNAMICS_TIERS = ("1m", "3m")
CUTOFF_TAPER_ENV = "PO_JEPA_CUTOFF_TAPER"
CUTOFF_TAPERS = ("0", "0.05")
METHOD_CONDITIONS = dict(coarse_state=("po_jepa_full", "po_jepa_no_consistency"), painter_consistency=("po_jepa_full",),
                         action_budget=("po_jepa_full", "po_jepa_no_consistency"),
                         dynamics_width=("po_jepa_full", "po_jepa_no_consistency"),
                         cutoff_taper=("po_jepa_full", "po_jepa_no_consistency"))
METHOD_CALIBRATED = ("action_budget", "dynamics_width", "cutoff_taper")   # 改前向的三个：标定类命令要按新结构重新标定，所以放行
# B1 动作响应通道（2026-12-06，原型过线后做成默认关的开关；model.py、dynamics.py 模块说明，docs/segments/B1.md）：画图部分多读
# 物理部分对动作的响应 S_τ（on），或去掉传播算子的对照 S⁰（noprop）。默认 off 时变体 dict 里没有这个键，job.json、预登记、标定文件名、
# 检查点、数值都和以前逐位相同。它改模型的前向和参数（画图部分多 d·w 个参数、前馈相应扣回），所以进标定文件名（~ar、~arnp，接在最后），
# 要按新结构重新标定 λ；只接主结构（BE 带画图部分），只给 po_jepa_full、po_jepa_no_consistency 和标定（TF、只有画图部分、identity 等
# 不受影响的条件拒绝，比较用同档阶梯里的那条 TF）。
ACTION_RESPONSE_ENV = "PO_JEPA_ACTION_RESPONSE"
ACTION_RESPONSES = ("off", "on", "noprop")
ACTION_RESPONSE_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency")
# LRDIV（2026-12-12，规模阶梯 10m、30m 发散后按 SCALE_LADDER_RUNBOOK.md §1b 用 1e-3/3 重跑；docs/segments/LRDIV.md）：学习率除数 d，
# 作用在整条日程上（training.registered_lr、training.scheduled_lr：峰值 1e-3 → 1e-3/d，地板 lr_min → lr_min/d，预热、衰减步数不变），
# 优化器登记值和两边的核验值一起改，PO 和同规模 TF 用同一个 d。默认 1 时变体 dict 里没有这个键，job.json、预登记、检查点、数值和以前
# 逐位相同。只改学习率、不改前向和目标式，所以不进标定文件名（读同档阶梯的标定，σ_z、λ 不变）；结果目录、汇总分组接 -lr<d> / ~lr<d>。
# 只接规模档位的主结构，只给 po_jepa_full、po_jepa_no_consistency、matched_transformer（identity 不训练，run 收它、不起作用）；
# 标定类命令（calibrate、补跑标定、同步数对照）拒绝：标定里也有训练步，换学习率会把同一变体的标定写成另一份。
LR_DIVISOR_ENV = "PO_JEPA_LR_DIVISOR"
LR_DIVISORS = ("1", "3")
LR_DIVISOR_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer")
# CNORM（2026-12-13，一致性审查 §2、§3.2、§5 第 6、7 项；Jerry “已经找到问题就直接改”，协调者定先做成默认关的开关，
# docs/segments/CNORM.md）：一致性目标的强度和分母两个开关。默认关时变体 dict 里没有这两个键，job.json、预登记、标定文件名、
# 检查点、数值都和以前逐位相同。都只接主结构（BE 带画图部分）。
#   一 λ 取另一档 consistency_weights_from（1m、3m、10m、30m；默认 own = 本档自己的标定）：λ_t、λ_s 读同一变体在另一档的标定文件，
#      σ_z 仍读本档的（两份的 σ_z 必须相同，同一数据集同一规则）。不改模型、不另标定，所以不进标定文件名，汇总分组和结果目录接 ~lw<档>；
#      只给档位下的 po_jepa_full（λ 只在它身上起作用），标定类命令拒绝。
#   二 均衡分母 consistency_normalization=balanced（losses.CONSISTENCY_NORMALIZATIONS）：时间项分母 c(Π)² → c₁(Π)²，空间项 τ² → 1。
#      改了损失的量级，要按 ρ = 1 重新标定，所以进标定文件名（~cnbal，接在最后）；只给 po_jepa_full、po_jepa_no_consistency 和标定
#      （no_consistency 的 λ = 0，训练不受影响，放行只因为标定要用它先只训 JEPA）。
CONSISTENCY_WEIGHTS_FROM_ENV = "PO_JEPA_CONSISTENCY_WEIGHTS_FROM"
CONSISTENCY_WEIGHTS_FROM = ("own", "1m", "3m", "10m", "30m")
CONSISTENCY_WEIGHTS_FROM_CONDITIONS = ("po_jepa_full",)
CONSISTENCY_NORMALIZATION_ENV = "PO_JEPA_CONSISTENCY_NORMALIZATION"
CONSISTENCY_NORMALIZATIONS = ("lemma", "balanced")
CONSISTENCY_NORMALIZATION_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency")
#   三 补空间特征值与网格无关 complement_eigenvalue=unit（dynamics.COMPLEMENT_EIGENVALUES；默认 mean = 截掉特征值的均值）：A_perp 读的
#      λ_⊥ 换成常数 1（谱中心，与 N、K、输入无关；dynamics.py 模块说明）。改前向，要按 ρ = 1 重新标定，所以进标定文件名（~perp1，
#      接在 ~cnbal 后面）；只给 po_jepa_full、po_jepa_no_consistency 和标定（TF、只有画图部分、identity 不受影响，拒绝）。
COMPLEMENT_EIGENVALUE_ENV = "PO_JEPA_COMPLEMENT_EIGENVALUE"
COMPLEMENT_EIGENVALUES = ("mean", "unit")
COMPLEMENT_EIGENVALUE_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency")
# LF 整体流结构（2026-12-14，Jerry 卡上定全套；方案 unified-plan/formal-method/2026-12-14_formal-method-proposal.md，docs/segments/LF.md）：
# 结构开关 --structure（环境变量 PO_JEPA_STRUCTURE）。be（默认）= 现在的主结构，变体 dict 里没有这个键，job.json、预登记、标定文件名、
# 检查点、数值都和以前逐位相同；lf = 整体流结构（图谱取自观测并沿预测携带、动力学只读当前状态、流读出、时间损失不进目标）；
# lf-drive = 再加模态动作驱动 Ψβ(λ)a。改前向和目标式，要按新结构重新标定 λ_s（λ_t 记 0），进标定文件名（~lf、~lfd，接在最后）；
# 只接主结构（BE 带画图部分），只给 po_jepa_full、po_jepa_no_consistency 和标定（TF、只有画图部分、identity 等不受影响的条件拒绝，
# 比较用同档阶梯里的那条 TF）。和 B1、分段真值、粗尺度损失、一致性梯度不进画图部分、λ 取另一档、时间权重缩放不能同时开
# （这些都绑着现结构的时间支路或响应态，等 Jerry 本机比完再定要不要放开）。
STRUCTURE_ENV = "PO_JEPA_STRUCTURE"
STRUCTURES = ("be", "lf", "lf-drive")
STRUCTURE_LIFTED_FLOW = {"lf": "on", "lf-drive": "drive"}     # 环境变量取值 → DynamicsConfig.lifted_flow
STRUCTURE_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency")
# TRN 动作搬运（2026-12-15，统一方案 unified-plan/unified-physics-operator/2026-12-15_unified-physics-operator-plan.md §3，
# docs/segments/TRN.md）：--action-transport（环境变量 PO_JEPA_ACTION_TRANSPORT）。off（默认）时变体 dict 里没有这个键，一切逐位不变；
# periodic / zero = 每个积分步按 Strang 分裂把可移动通道按 v = G a 整幅搬运（边界周期或补零）。只接整体流结构（--structure lf 或
# lf-drive），条件和标定的限制跟结构开关走；改前向，要按新结构重新标定 λ_s，进标定文件名（~trp、~trz，接在 ~lf / ~lfd 后面）。
ACTION_TRANSPORT_ENV = "PO_JEPA_ACTION_TRANSPORT"
ACTION_TRANSPORTS = ("off", "periodic", "zero")
# MRES（2026-12-13，一致性审查 §3.1、§5 第 9 项；docs/segments/MRES.md）：多分辨率对照臂。po_jepa_full 的空间一致性每步都在 8×8 上跑粗支
# （同一个 16→8 平均池化 R），TF 和无一致性对照从没见过 8×8；这条臂给它们加 μ·L_JEPA(Φ(RZ), RZ*)（池化真值监督，Jerry 2026-12-13
# 02:03 UTC 卡上定；μ = 1 不标定），用来分开“一致性本身”和“训练时见过两种分辨率”。默认 0 时变体 dict 里没有这个键，job.json、预登记、
# 标定文件名、检查点、数值都和以前逐位相同。只改目标式（多一次粗网格前向），λ、σ_z 沿用同档阶梯的标定（不进标定文件名；两个条件的
# λ 本来就是 0）；结果目录、汇总分组接 -mr1 / ~mr1。只接规模档位，只给 matched_transformer、po_jepa_no_consistency（run 另收不训练的
# identity，主分数要它和同根的训练变体一致）；标定类命令拒绝。
# CTX（2026-12-15，统一方案 §4.4、§4.6；docs/segments/CTX.md，po_jepa.scene_context 模块说明）：两个默认关的开关。
#   上下文推断 ξ（--scene-context K，K ∈ {4, 8}）：观测多带起点前 K 帧和这 K 个 tick 的下达动作，编码成 ξ（8 维），只调 𝒜 的 ω、γ、
#   动作增益 s_G 和 B 的尺度 s_B；TF 同样拿到这 K 帧（同规格的上下文编码器，ξ 加到 token 上），参数仍按 1% 配平。
#   显式时间输入（--time-input on）：𝒜、s_G、s_B 读绝对时间（每个积分子步起点取值）；TF 的 token 加时间特征。
#   默认关时变体 dict 里没有这两个键，job.json、预登记、标定文件名、检查点、数值都和以前逐位相同。只接 LF 整体流结构（ξ 和时间原点沿
#   携带算子往下传）；改前向，要按新结构重新标定，进标定文件名（~ctx4 / ~ctx8、~tin，接在 ~lf / ~lfd 后面）。只给 po_jepa_full、
#   po_jepa_no_consistency、matched_transformer（TF 也改了输入，所以和它们同一个变体、同一份标定的 σ_z）和标定。
SCENE_CONTEXT_ENV = "PO_JEPA_SCENE_CONTEXT"
SCENE_CONTEXTS = ("0", "4", "8", "32")   # CTX32：32 = 登记上下文（标签 ~ctx32），只用于登记上下文数据集（datasets.registered_context）
TIME_INPUT_ENV = "PO_JEPA_TIME_INPUT"
TIME_INPUT_VALUES = ("off", "on")
SCENE_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer")
# CTX（合并线程 2026-12-15，one-line-commuting-diagram §2.5 第 2 条）：BE 预算 L 的仿真器规则，默认关（fixed = 协议里的 0.4）。
#   sim：L = max(0.4, 1.2 × 训练数据各数据集的最大发散率)，进位到 0.01；发散率取 configs/expansion_budget/simulator_rates.yaml
#   （tools/lyapunov_budget.py：标准化坐标、8 tick 窗口的 log σ_max/T 的最大值），训练前写死，只读仿真器。混合数据取各数据集的最大值。
#   只接限放大主结构（be）。进变体（expansion_budget_rule）、标定文件名（~Lsim，接在最后）和预登记；关时没有这个键。
#   注意 L 同时是 T_res、T_att 的系数上限：(γ₀ + (1−θ)L)·T_res + θL·T_att，提高 L 也放大非线性项和跨 token 项的上限。
EXPANSION_BUDGET_RULE_ENV = "PO_JEPA_EXPANSION_BUDGET_RULE"
EXPANSION_BUDGET_RULES = ("fixed", "sim")
MULTIRES_ENV = "PO_JEPA_MULTIRES_JEPA"
MULTIRES_VALUES = ("0", "1")
MULTIRES_CONDITIONS = ("po_jepa_no_consistency", "matched_transformer")
# SSTR（2026-12-15，统一方案 §2.2、§2.3；Jerry 12-15 10:03 定“时空一致性是表示层要求，按构造保证，不做自己发现”；docs/segments/SSTR.md）：
# 空间一致性的结构开关 --space-structure（环境变量 PO_JEPA_SPACE_STRUCTURE）。off（默认）时变体 dict 里没有这个键，job.json、预登记、
# 标定文件名、协议、检查点、数值都和以前逐位相同。两个部件可单开、可同开：
#   inv = 训练里的空间项换成尺度不变形式（losses.SPACE_CONSISTENCY_FORMS 的 invariant），对“整体缩小运动”不变，不再往不动收缩；
#   nyq = 画图部分的位置特征按网格去混叠（model.POSITION_BANDS 的 nyquist；16×16 前向逐位不变，8×8、12×12 屏蔽 f = 8）；
#   inv-nyq = 两个都开。
# 都改训练里空间项的梯度（nyq 改粗支的前向），要按 ρ = 1 重新标定，所以进标定文件名（~sinv、~snyq、~sinvnyq，接在最后）。只接主结构
# （BE 带画图部分；现结构 be 和整体流 lf、lf-drive 都收），只给 po_jepa_full、po_jepa_no_consistency 和标定（TF、只有画图部分、identity 等
# 不受影响的条件拒绝，比较用同档阶梯里的那条 TF）。inv 不和 CNORM 的均衡分母同开（尺度不变形式整个替换了空间项的分母），也不和
# 多分辨率对照臂同开（那条臂只配现结构的阶梯）。
# SSTR2（2026-12-15，统一方案 §2.4；docs/segments/SSTR2.md）：第三个部件 dg = 粗支输入除了 2×2 块平均再带块内一阶矩（model.COARSE_MOMENTS
# 的 dipole：零初始化的 d×d 读入矩阵，16×16 前向逐位不变，只在由细网格池化得到的 8×8 粗输入上起作用），可和 inv、nyq 任意组合
# （dg、inv-dg、nyq-dg、inv-nyq-dg；后缀 ~sdg、~sinvdg、~snyqdg、~sinvnyqdg）。凡是用池化粗输入的地方（训练空间项、多分辨率项、验证和
# 测试的 SCD、8×8 直接预测、考卷的粗网格读数）都用同一种粗化（losses.coarse_input）；SCD 另报只用块平均的口径（*_mean_input）。
# 单开 dg 时另收多分辨率对照臂（MULTIRES_ENV ≠ 0）和它的 TF：臂上的 TF 也带同样的矩读入（comparison._make_transformer），8×8 上两边
# 拿同样的信息。进正式方法的门槛（文档 §5）跑数前定好：问题存在且压缩输入确实带位置，并且 TF 臂带矩，三条都满足才打开。
SPACE_STRUCTURE_ENV = "PO_JEPA_SPACE_STRUCTURE"
SPACE_STRUCTURES = ("off", "inv", "nyq", "inv-nyq", "dg", "inv-dg", "nyq-dg", "inv-nyq-dg")
SPACE_STRUCTURE_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency")
# SSTR2：单开 dg 且开着多分辨率对照臂时，臂上的两个条件都收（TF 带矩读入），另收臂根里的 identity（主分数的分母，不受矩影响）
SPACE_MOMENT_ARM_CONDITIONS = ("po_jepa_no_consistency", "matched_transformer", "identity")

def simulation_control_spec():
    from po_jepa.actions import ControlSpec
    return ControlSpec(2, .25, ("u_x", "u_y"), ("simulation_position_per_second",)*2, (-.5, -.5), (.5, .5), (1., 1.), (0., 0.),
                       "reference/protocol.md")

def v7_variant() -> dict:
    """S28b：当前 v7 变体 dict(temporal_partition, readout_init, …)，取自环境变量，不设取默认（二等分、Xavier）。

    只在 v7 协议下生效（v6 设了就报错，免得以为生效了）。"""
    partition = os.environ.get(PARTITION_ENV, "bisection")
    init = os.environ.get(READOUT_INIT_ENV, "xavier")
    if partition not in ("bisection", "dyadic"):
        raise ValueError(f"{PARTITION_ENV} must be bisection or dyadic")
    if init not in READOUT_INITS:
        raise ValueError(f"{READOUT_INIT_ENV} must be xavier (the zero P_out init was removed 2026-12-14)")
    variant = dict(temporal_partition=partition, readout_init=init)
    # C3：补空间，只在非默认时进 dict；K 只剩 16
    modes = os.environ.get(MODES_ENV, "16")
    complement = os.environ.get(COMPLEMENT_ENV, "none")
    if modes not in MODES:
        raise ValueError(f"{MODES_ENV} must be 16 (the K ablation 32/64/full was removed 2026-12-14)")
    if complement not in COMPLEMENTS:
        raise ValueError(f"{COMPLEMENT_ENV} must be one of {COMPLEMENTS}")
    if complement != "none":
        variant["complement"] = complement
    # G14：一致性权重缩放，只在不是 1 时进 dict
    for env, key in ((TIME_SCALE_ENV, "time_weight_scale"), (SPACE_SCALE_ENV, "space_weight_scale")):
        scale = os.environ.get(env, "1")
        if scale not in WEIGHT_SCALES:
            raise ValueError(f"{env} must be one of {WEIGHT_SCALES}")
        if scale != "1":
            variant[key] = scale
    # STAB 已删（CLEAN）：两个环境变量只收默认值
    if os.environ.get(SPECTRAL_CAP_ENV, "none") != "none":
        raise ValueError(f"{SPECTRAL_CAP_ENV} must be none (the spectral cap was removed 2026-12-14)")
    if os.environ.get(DAMPING_FLOOR_ENV, "0") != "0":
        raise ValueError(f"{DAMPING_FLOOR_ENV} must be 0 (the damping floor was removed 2026-12-14)")
    # INV：读入读出互逆，只在不是 off 时进 dict
    inverse = os.environ.get(READOUT_INVERSE_ENV, "off")
    if inverse not in READOUT_INVERSES:
        raise ValueError(f"{READOUT_INVERSE_ENV} must be one of {READOUT_INVERSES}")
    if inverse != "off":
        variant["readout_inverse"] = inverse
    # SEG：分段真值监督，只在不是 0 时进 dict
    segment = os.environ.get(SEGMENT_TRUTH_ENV, "0")
    if segment not in SEGMENT_TRUTHS:
        raise ValueError(f"{SEGMENT_TRUTH_ENV} must be one of {SEGMENT_TRUTHS}")
    if segment != "0":
        variant["segment_truth"] = segment
    # BE：限放大结构，只在不是 off 时进 dict；适用范围在这里就核，免得建模型时才报
    bounded = os.environ.get(BOUNDED_EXPANSION_ENV, "off")
    if bounded not in BOUNDED_EXPANSIONS:
        raise ValueError(f"{BOUNDED_EXPANSION_ENV} must be one of {BOUNDED_EXPANSIONS}")
    if bounded != "off":
        if complement != "shared":
            raise ValueError(f"{BOUNDED_EXPANSION_ENV}={bounded} needs {COMPLEMENT_ENV}=shared (K16c)")
        if inverse == "off":
            raise ValueError(f"{BOUNDED_EXPANSION_ENV}={bounded} needs the readout inverse ({READOUT_INVERSE_ENV}=a or b)")
        variant["bounded_expansion"] = bounded
        # PAINT（2026-12-04，Jerry 定“直接加入、不做开关”）：BE 固定带画图部分（model.py 模块说明）。不是环境变量，由 BE 自动带出，
        # 写进变体只为让 job.json、标定文件名、结果分组和汇总把它和不带画图部分的旧 BE（full-model 5a343d8）分开
        variant["painter"] = "on"
    # SCALE：规模档位，只在不是 base 时进 dict；只接主结构 K16c + 互逆 b + be（带画图部分）
    scale = os.environ.get(SCALE_ENV, "base")
    if scale not in SCALES:
        raise ValueError(f"{SCALE_ENV} must be one of {SCALES}")
    if scale != "base":
        if (bounded, inverse, complement) != ("be", "b", "shared"):
            raise ValueError(f"{SCALE_ENV}={scale} is configured only for the main structure: {BOUNDED_EXPANSION_ENV}=be, "
                             f"{READOUT_INVERSE_ENV}=b, {COMPLEMENT_ENV}=shared")
        variant["scale"] = scale
    # METHOD：四个方法开关，只在不是默认值时进 dict；都只接主结构（BE 带画图部分）
    coarse = os.environ.get(COARSE_STATE_ENV, "0")
    painter = os.environ.get(PAINTER_CONSISTENCY_ENV, "pass")
    budget = os.environ.get(ACTION_BUDGET_ENV, "0.05")
    width = os.environ.get(DYNAMICS_WIDTH_ENV, "tier")
    taper = os.environ.get(CUTOFF_TAPER_ENV, "0")
    for env, value, allowed in ((COARSE_STATE_ENV, coarse, COARSE_STATES), (PAINTER_CONSISTENCY_ENV, painter, PAINTER_CONSISTENCIES),
                                (ACTION_BUDGET_ENV, budget, ACTION_BUDGETS), (DYNAMICS_WIDTH_ENV, width, DYNAMICS_WIDTHS),
                                (CUTOFF_TAPER_ENV, taper, CUTOFF_TAPERS)):
        if value not in allowed:
            raise ValueError(f"{env} must be one of {allowed}")
    if (coarse, painter, budget, taper) != ("0", "pass", "0.05", "0") and bounded != "be":
        raise ValueError(f"{COARSE_STATE_ENV}/{PAINTER_CONSISTENCY_ENV}/{ACTION_BUDGET_ENV}/{CUTOFF_TAPER_ENV} are configured only for "
                         f"the main structure with the painter ({BOUNDED_EXPANSION_ENV}=be)")
    if width != "tier" and scale not in WIDE_DYNAMICS_TIERS:
        raise ValueError(f"{DYNAMICS_WIDTH_ENV}=wide is configured only for the scale tiers {WIDE_DYNAMICS_TIERS} ({SCALE_ENV})")
    if coarse != "0":
        variant["coarse_state"] = coarse
    if painter != "pass":
        variant["painter_consistency"] = painter
    if budget != "0.05":
        variant["action_budget"] = budget
    if width != "tier":
        variant["dynamics_width"] = width
    if taper != "0":
        variant["cutoff_taper"] = taper
    # B1：动作响应通道，只在不是 off 时进 dict；只接主结构（BE 带画图部分）
    response = os.environ.get(ACTION_RESPONSE_ENV, "off")
    if response not in ACTION_RESPONSES:
        raise ValueError(f"{ACTION_RESPONSE_ENV} must be one of {ACTION_RESPONSES}")
    if response != "off":
        if bounded != "be":
            raise ValueError(f"{ACTION_RESPONSE_ENV}={response} is configured only for the main structure with the painter "
                             f"({BOUNDED_EXPANSION_ENV}=be)")
        variant["action_response"] = response
    # LRDIV：学习率除数，只在不是 1 时进 dict；只接规模档位（档位本身只接主结构 K16c + 互逆 b + be）
    divisor = os.environ.get(LR_DIVISOR_ENV, "1")
    if divisor not in LR_DIVISORS:
        raise ValueError(f"{LR_DIVISOR_ENV} must be one of {LR_DIVISORS}")
    if divisor != "1":
        if scale == "base":
            raise ValueError(f"{LR_DIVISOR_ENV}={divisor} is configured only for the scale tiers ({SCALE_ENV} one of {SCALES[1:]})")
        variant["lr_divisor"] = divisor
    # CNORM：两个开关，只在不是默认值时进 dict；都只接主结构（BE 带画图部分），λ 取另一档还要有档位、且不是本档
    weights_from = os.environ.get(CONSISTENCY_WEIGHTS_FROM_ENV, "own")
    normalization = os.environ.get(CONSISTENCY_NORMALIZATION_ENV, "lemma")
    if weights_from not in CONSISTENCY_WEIGHTS_FROM:
        raise ValueError(f"{CONSISTENCY_WEIGHTS_FROM_ENV} must be one of {CONSISTENCY_WEIGHTS_FROM}")
    if normalization not in CONSISTENCY_NORMALIZATIONS:
        raise ValueError(f"{CONSISTENCY_NORMALIZATION_ENV} must be one of {CONSISTENCY_NORMALIZATIONS}")
    if (weights_from, normalization) != ("own", "lemma") and bounded != "be":
        raise ValueError(f"{CONSISTENCY_WEIGHTS_FROM_ENV}/{CONSISTENCY_NORMALIZATION_ENV} are configured only for the main structure "
                         f"with the painter ({BOUNDED_EXPANSION_ENV}=be)")
    if weights_from != "own":
        if scale == "base":
            raise ValueError(f"{CONSISTENCY_WEIGHTS_FROM_ENV}={weights_from} needs a scale tier ({SCALE_ENV})")
        if weights_from == scale:
            raise ValueError(f"{CONSISTENCY_WEIGHTS_FROM_ENV}={weights_from} is this run's own tier: leave it at own")
        if width != "tier":
            raise ValueError(f"{CONSISTENCY_WEIGHTS_FROM_ENV} does not combine with {DYNAMICS_WIDTH_ENV}=wide "
                             "(the widened dynamics is calibrated only on its own tier)")
        variant["consistency_weights_from"] = weights_from
    if normalization != "lemma":
        variant["consistency_normalization"] = normalization
    # CNORM 开关三：只在不是默认值时进 dict；只接主结构（BE 带画图部分，必有补空间 K16c/K32c/K64c）
    perp = os.environ.get(COMPLEMENT_EIGENVALUE_ENV, "mean")
    if perp not in COMPLEMENT_EIGENVALUES:
        raise ValueError(f"{COMPLEMENT_EIGENVALUE_ENV} must be one of {COMPLEMENT_EIGENVALUES}")
    if perp != "mean":
        if bounded != "be":
            raise ValueError(f"{COMPLEMENT_EIGENVALUE_ENV}={perp} is configured only for the main structure with the painter "
                             f"({BOUNDED_EXPANSION_ENV}=be)")
        variant["complement_eigenvalue"] = perp
    # LF：结构开关，只在不是 be 时进 dict；只接主结构（BE position 带画图部分），和绑着现结构时间支路或响应态的开关互斥
    structure = os.environ.get(STRUCTURE_ENV, "be")
    if structure not in STRUCTURES:
        raise ValueError(f"{STRUCTURE_ENV} must be one of {STRUCTURES}")
    if structure != "be":
        if bounded != "be":
            raise ValueError(f"{STRUCTURE_ENV}={structure} is configured only for the main structure with the painter "
                             f"({BOUNDED_EXPANSION_ENV}=be)")
        clashes = [name for name, on in ((ACTION_RESPONSE_ENV, response != "off"), (SEGMENT_TRUTH_ENV, segment != "0"),
                                         (COARSE_STATE_ENV, coarse != "0"), (PAINTER_CONSISTENCY_ENV, painter != "pass"),
                                         (CONSISTENCY_WEIGHTS_FROM_ENV, weights_from != "own"),
                                         (TIME_SCALE_ENV, "time_weight_scale" in variant)) if on]
        if clashes:
            raise ValueError(f"{STRUCTURE_ENV}={structure} does not combine with {', '.join(clashes)} (they act on the time branch "
                             "or the response state of the current structure)")
        variant["structure"] = structure
    # TRN：动作搬运，只在不是 off 时进 dict；只接整体流结构
    transport = os.environ.get(ACTION_TRANSPORT_ENV, "off")
    if transport not in ACTION_TRANSPORTS:
        raise ValueError(f"{ACTION_TRANSPORT_ENV} must be one of {ACTION_TRANSPORTS}")
    if transport != "off":
        if structure == "be":
            raise ValueError(f"{ACTION_TRANSPORT_ENV}={transport} is configured only for the lifted-flow structure "
                             f"({STRUCTURE_ENV}=lf or lf-drive): the split step reads only the current state and the carried operator")
        variant["action_transport"] = transport
    # CTX：上下文推断 ξ、显式时间输入，只在不是默认值时进 dict；只接 LF 整体流结构
    scene_frames = os.environ.get(SCENE_CONTEXT_ENV, "0")
    time_input = os.environ.get(TIME_INPUT_ENV, "off")
    if scene_frames not in SCENE_CONTEXTS:
        raise ValueError(f"{SCENE_CONTEXT_ENV} must be one of {SCENE_CONTEXTS}")
    if time_input not in TIME_INPUT_VALUES:
        raise ValueError(f"{TIME_INPUT_ENV} must be one of {TIME_INPUT_VALUES}")
    if (scene_frames, time_input) != ("0", "off"):
        if structure == "be":
            raise ValueError(f"{SCENE_CONTEXT_ENV}/{TIME_INPUT_ENV} are configured only for the lifted-flow structure "
                             f"({STRUCTURE_ENV}=lf or lf-drive): the scene vector and the time origin travel with the carried operator")
        if int(scene_frames) == datasets.REGISTERED_CONTEXT_TICKS and datasets.mixture() is None and not datasets.registered_context():
            # CTX32：32 tick 上下文只给每个窗口起点前都有完整 32 tick 的数据集；33 步的数据集起点 ≤ 20，上下文必然不全
            raise ValueError(f"{SCENE_CONTEXT_ENV}=32 needs a registered-context dataset (law-audit system with horizon=64, or double_well/pendulum with horizon=64,schedule=v13); "
                             f"{datasets.active().tag} is not one")
        if (int(scene_frames) == datasets.REGISTERED_CONTEXT_TICKS and datasets.mixture() is not None
                and not all(datasets.registered_context(c) for c in datasets.mixture().components)):
            # P2：混合数据（系统级训练）里每个数据集都是登记上下文数据集时才收 32 tick 上下文
            raise ValueError(f"{SCENE_CONTEXT_ENV}=32 needs every dataset of the mixture to be a registered-context dataset")
        if scene_frames != "0":
            variant["scene_context"] = scene_frames
        if time_input != "off":
            variant["time_input"] = time_input
    # CTX：BE 预算 L 的仿真器规则，只在不是默认值时进 dict；只接限放大主结构
    budget_rule = os.environ.get(EXPANSION_BUDGET_RULE_ENV, "fixed")
    if budget_rule not in EXPANSION_BUDGET_RULES:
        raise ValueError(f"{EXPANSION_BUDGET_RULE_ENV} must be one of {EXPANSION_BUDGET_RULES}")
    if budget_rule != "fixed":
        if bounded != "be":
            raise ValueError(f"{EXPANSION_BUDGET_RULE_ENV}={budget_rule} is configured only for the bounded-expansion main structure "
                             f"({BOUNDED_EXPANSION_ENV}=be)")
        variant["expansion_budget_rule"] = budget_rule
    # MRES：多分辨率对照臂，只在不是 0 时进 dict；只接规模档位（档位本身只接主结构 K16c + 互逆 b + be）
    multires = os.environ.get(MULTIRES_ENV, "0")
    if multires not in MULTIRES_VALUES:
        raise ValueError(f"{MULTIRES_ENV} must be one of {MULTIRES_VALUES}")
    if multires != "0":
        if scale == "base":
            raise ValueError(f"{MULTIRES_ENV}={multires} is configured only for the scale tiers ({SCALE_ENV} one of {SCALES[1:]})")
        if structure != "be":
            raise ValueError(f"{MULTIRES_ENV}={multires} is configured only for the current structure ({STRUCTURE_ENV}=be): "
                             "the arm is paired with the tier's ladder, which runs that structure")
        # Codex MRES1：臂和阶梯只许差 μ 这一个因素；CNORM 的均衡分母、补空间特征值 unit 会改协议或前向，同开就不是“只加多分辨率监督”
        clashes = [name for name, on in ((CONSISTENCY_NORMALIZATION_ENV, normalization != "lemma"),
                                         (COMPLEMENT_EIGENVALUE_ENV, perp != "mean")) if on]
        if clashes:
            raise ValueError(f"{MULTIRES_ENV}={multires} does not combine with {', '.join(clashes)} (the arm differs from the tier's "
                             "ladder only by the multi-resolution term)")
        variant["multires_jepa"] = multires
    # SSTR：空间一致性的结构开关，只在不是 off 时进 dict；只接主结构（BE position 带画图部分）
    space = os.environ.get(SPACE_STRUCTURE_ENV, "off")
    if space not in SPACE_STRUCTURES:
        raise ValueError(f"{SPACE_STRUCTURE_ENV} must be one of {SPACE_STRUCTURES}")
    if space != "off":
        if bounded != "be":
            raise ValueError(f"{SPACE_STRUCTURE_ENV}={space} is configured only for the main structure with the painter "
                             f"({BOUNDED_EXPANSION_ENV}=be)")
        # SSTR2：单开 dg 可以和多分辨率对照臂同开（臂的粗输入带矩，TF 也带）；inv、nyq 不行（那条臂只配现结构的阶梯）
        clashes = [name for name, on in ((MULTIRES_ENV, multires != "0" and space != "dg"),
                                         (CONSISTENCY_NORMALIZATION_ENV, normalization != "lemma" and space_invariant(space))) if on]
        if clashes:
            raise ValueError(f"{SPACE_STRUCTURE_ENV}={space} does not combine with {', '.join(clashes)} (the scale-invariant term replaces "
                             "the spatial denominator; the multi-resolution arm is paired with the current-structure ladder and "
                             "takes only the block moments, dg)")
        variant["space_structure"] = space
    if variant != V7_VARIANT_DEFAULT and not is_v7():
        raise ValueError(f"{PARTITION_ENV}/{READOUT_INIT_ENV}/{MODES_ENV}/{COMPLEMENT_ENV}/{TIME_SCALE_ENV}/{SPACE_SCALE_ENV}/"
                         f"{SPECTRAL_CAP_ENV}/{DAMPING_FLOOR_ENV}/{READOUT_INVERSE_ENV}/{SEGMENT_TRUTH_ENV}/{BOUNDED_EXPANSION_ENV}/{SCALE_ENV}/"
                         f"{COARSE_STATE_ENV}/{PAINTER_CONSISTENCY_ENV}/{ACTION_BUDGET_ENV}/{DYNAMICS_WIDTH_ENV}/{CUTOFF_TAPER_ENV}/{ACTION_RESPONSE_ENV}/{LR_DIVISOR_ENV}/"
                         f"{CONSISTENCY_WEIGHTS_FROM_ENV}/{CONSISTENCY_NORMALIZATION_ENV}/{COMPLEMENT_EIGENVALUE_ENV}/{MULTIRES_ENV}/{SPACE_STRUCTURE_ENV}/"
                         f"{ACTION_TRANSPORT_ENV} only apply to the v7 protocol (PO_JEPA_PROTOCOL=v7)")
    if _calibration_identity:   # TIERB-fix2：calibration_identity() 里只看定标定文件名的键（环境变量照样全部核过）
        variant = {key: value for key, value in variant.items() if key not in CALIBRATION_REUSE_KEYS}
    return variant

# TIERB-fix2（Codex TIERB1-r2 P1）：变体 dict 里不进标定文件名的键：这些开关只改目标式、学习率或 λ 的来源，沿用同一变体不开它时的标定
# （各开关的说明见上面 G14、SEG、METHOD 开关一二、LRDIV、CNORM 开关一、MRES）。去掉它们以后 variant_suffix 不变，所以剩下的键就是
# “标定身份”：同一个标定文件名对应同一个标定身份。tests/test_tierb_tier_baselines.py 逐个键核这张表和 variant_suffix 一致。
CALIBRATION_REUSE_KEYS = ("time_weight_scale", "space_weight_scale", "segment_truth", "coarse_state", "painter_consistency",
                          "lr_divisor", "consistency_weights_from", "multires_jepa")
_calibration_identity = False

@contextmanager
def calibration_identity():
    """TIERB-fix2：在这个块里 v7_variant() 返回当前变体的标定身份（去掉 CALIBRATION_REUSE_KEYS）。只给“这份标定文件该有什么”的
    判断用（addon.calibration.calibrated_conditions）：补跑标定文件的条件集合必须只由文件名决定，不能跟着 SEG 这类沿用标定的开关变，
    否则不开 SEG 标出的两项文件，开了 SEG 训练时会被当成该只有一项而拒读。能不能建某个条件、能不能跑某个命令仍用块外的完整变体判断。"""
    global _calibration_identity
    previous, _calibration_identity = _calibration_identity, True
    try:
        yield
    finally:
        _calibration_identity = previous

def variant_suffix(variant: dict) -> str:
    """S28b：变体后缀：默认为空，多段切分加 ~dyadic（零初始化的 ~zeroinit 已随零初始化删除）。
    C3：再接空间部分，补空间加 ~K16c（K 消融的 ~K32、~K64、~Kfull 等已删）。
    G14：一致性权重缩放不进这个后缀（它是标定文件名；缩放沿用同一变体的标定），汇总分组用 weight_scale_suffix。
    STAB 的 ~sn<c>、~gf<gamma_min> 已随谱范数上限、阻尼下限删除。
    INV：读入读出互逆再接 ~inva / ~invb（readout_inverse_suffix）。
    BE：限放大结构再接 ~be / ~bec（bounded_expansion_suffix）。
    SCALE：规模档位再接 ~s1m / ~s3m / ~s10m / ~s30m（scale_suffix）；base 为空。
    B1：动作响应通道再接 ~ar / ~arnp（action_response_suffix）；off 为空。
    CNORM：均衡分母再接 ~cnbal（consistency_normalization_suffix），lemma 为空；补空间特征值取 1 再接 ~perp1
    （complement_eigenvalue_suffix），放在最后，mean 为空。λ 取另一档不进这个后缀。"""
    suffix = ("~dyadic" if variant["temporal_partition"] == "dyadic" else "")
    suffix += "~K16c" if variant.get("complement", "none") == "shared" else ""
    return (suffix+readout_inverse_suffix(variant)+bounded_expansion_suffix(variant)+scale_suffix(variant)
            +method_forward_suffix(variant)+action_response_suffix(variant)+consistency_normalization_suffix(variant)
            +complement_eigenvalue_suffix(variant)+structure_suffix(variant)+space_structure_suffix(variant)
            +action_transport_suffix(variant)+scene_suffix(variant)
            +("~Lsim" if variant.get("expansion_budget_rule") == "sim" else ""))

def space_invariant(value: str) -> bool:
    """SSTR：这个取值开没开尺度不变空间项（inv、inv-nyq、inv-dg、inv-nyq-dg）。"""
    return value in SPACE_STRUCTURES and "inv" in value.split("-")

def space_nyquist(value: str) -> bool:
    """SSTR：这个取值开没开位置特征去混叠（nyq、inv-nyq、nyq-dg、inv-nyq-dg）。"""
    return value in SPACE_STRUCTURES and "nyq" in value.split("-")

def space_moments(value: str) -> bool:
    """SSTR2：这个取值开没开粗支的块内一阶矩（dg、inv-dg、nyq-dg、inv-nyq-dg）。"""
    return value in SPACE_STRUCTURES and "dg" in value.split("-")

def space_structure_suffix(variant: dict) -> str:
    """SSTR：空间一致性结构开关的后缀（标定文件名、汇总分组、结果目录同一写法）：inv → ~sinv，nyq → ~snyq，inv-nyq → ~sinvnyq，
    默认 off 为空。在 LF 的 ~lf / ~lfd 后面、TRN 的 ~trp / ~trz 前面。SSTR2：带 dg 的取值把各部件名连起来：dg → ~sdg，inv-nyq-dg → ~sinvnyqdg。"""
    value = variant.get("space_structure", "off")
    if value not in SPACE_STRUCTURES:
        raise ValueError(f"unknown space structure {value}")
    return "" if value == "off" else "~s"+value.replace("-", "")

def tier_root_baselines() -> bool:
    """TIERB：当前变体是不是档位根（变体 dict 里有 scale）。是的话整体流结构、空间一致性结构开关下另放行 TIER_ROOT_BASELINE_CONDITIONS 和
    identity；补跑标定、check-addon 也不再因为“要建别的条件、共用预登记”被这两个开关拒绝（它们只标、只查 condition_allowed 放行的条件，
    同一个根本来就共用一份预登记；只认 addon_command=True 的调用，equal-step 照旧拒绝）。"""
    return "scale" in v7_variant()

def require_space_structure_allowed(condition: str | None, what: str = "", *, builds_other_conditions: bool = False,
        addon_command: bool = False) -> None:
    """SSTR：空间一致性结构开关开着时只有 SPACE_STRUCTURE_CONDITIONS 能建模型；标定类命令（condition=None）放行（改了空间项的梯度，
    要按新形式重新标定），但自己建别的条件或和别的任务共用预登记的命令（补跑标定、check-addon、equal-step）拒绝。
    TIERB：规模档位下另放行 TIER_ROOT_BASELINE_CONDITIONS 和 identity，补跑标定、check-addon（addon_command=True）也放行（tier_root_baselines）；equal-step 照旧拒绝。"""
    space = v7_variant().get("space_structure")
    if space is None:
        return
    if condition is None and builds_other_conditions and not (addon_command and tier_root_baselines()):
        raise ValueError(f"空间一致性结构开关（{SPACE_STRUCTURE_ENV}={space}）下不能用于{what or '这个命令'}：它要建不受这个开关影响的条件，"
                         "或和别的任务共用同一份预登记")
    if condition is not None and condition not in SPACE_STRUCTURE_CONDITIONS and not (
            space == "dg" and "multires_jepa" in v7_variant() and condition in SPACE_MOMENT_ARM_CONDITIONS) and not (
            tier_root_baselines() and condition in (*TIER_ROOT_BASELINE_CONDITIONS, *SCALE_REFERENCE_CONDITIONS)):
        raise ValueError(f"空间一致性结构开关（{SPACE_STRUCTURE_ENV}={space}）下不能建条件 {condition}：只用于 "
                         f"{', '.join(SPACE_STRUCTURE_CONDITIONS)}（比较用同档阶梯里的那条 TF；单开 dg 加多分辨率对照臂时另收臂上的 TF；"
                         f"规模档位下另收 {', '.join((*TIER_ROOT_BASELINE_CONDITIONS, *SCALE_REFERENCE_CONDITIONS))}）")

def scene_suffix(variant: dict) -> str:
    """CTX：上下文推断 ξ 和显式时间输入的后缀（标定文件名、汇总分组、结果目录同一写法）：~ctx4 / ~ctx8，再接 ~tin；默认为空。
    放在 ~lf / ~lfd、空间一致性 ~s…、动作搬运 ~trp / ~trz 后面，~Lsim 前面。"""
    frames = variant.get("scene_context")
    return (f"~ctx{frames}" if frames else "")+("~tin" if variant.get("time_input") == "on" else "")

def scene_on(variant: dict | None = None) -> bool:
    """CTX：两个开关有没有打开（任一）。"""
    variant = v7_variant() if variant is None else variant
    return "scene_context" in variant or "time_input" in variant

EXPANSION_BUDGET_RATES = ROOT/"configs/expansion_budget/simulator_rates.yaml"


def simulator_expansion_budget() -> dict:
    """CTX：BE 预算的仿真器规则（EXPANSION_BUDGET_RULE_ENV 的说明）。训练数据 = 混合数据的各数据集，没开混合数据时是当前数据集。
    → dict(expansion_budget=L, rates={场景: 发散率}, table_sha256, floor, margin, window_ticks)。表里没有的场景直接报错。"""
    path = EXPANSION_BUDGET_RATES
    table = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (table.get("schema_version") != 1 or table.get("window_ticks") != 8 or table.get("coordinates") != "std"
            or not isinstance(table.get("rates"), dict)):
        raise ValueError(f"{path.name}: needs schema_version 1, window_ticks 8, coordinates std and a rates table")
    specs = datasets.mixture().components if datasets.mixture() is not None else (datasets.active(),)
    missing = [s.scene for s in specs if s.scene not in table["rates"]]
    if missing:
        raise ValueError(f"no simulator divergence rate for {missing}: run tools/lyapunov_budget.py and add them to {path.name}")
    rates = {s.scene: float(table["rates"][s.scene]) for s in specs}
    floor, margin = float(table["floor"]), float(table["margin"])
    rule = lambda rate: math.ceil(round(max(floor, margin*rate)*100, 9))/100
    return dict(expansion_budget=rule(max(rates.values())), rates=rates, floor=floor, margin=margin, window_ticks=8,
                table_sha256=data.cache.file_sha(path),
                # 高维场（块幂迭代、迭代到相邻两轮变化 < 1%）用的轮数，和发散率一起进预登记
                power_iterations=dict(table.get("power_iterations", {})),
                # 精确 σ_max（波动：源位置固定时场的逐 Fourier 模线性传播子 + svds；Codex CTX3 P2-1）：源文件和每个场景读的键
                exact_sigma_max=dict(table.get("exact_sigma_max", {})),
                # 有碰撞、摩擦的场景用 δ = 1e-2 的有限扰动发散率（全项目口径，2026-12-15 11:56）：δ、方向数和用到的场景
                finite_perturbation=dict(table.get("finite_perturbation", {})),
                # 别处量的场景（MuJoCo 桌面沙盒）：源文件、SHA、读的键、δ、方向数、轨迹数
                external={scene: dict(entry) for scene, entry in table.get("external", {}).items()},
                # 预登记的表：表里每个场景单独训练时的 L（同一规则）
                per_dataset_budget={scene: rule(float(rate)) for scene, rate in table["rates"].items()})


def scene_spec(variant: dict | None = None) -> dict | None:
    """CTX：协议里的 model.scene（帧数 K、时间开关和 ξ、编码器宽度）；两个开关都关时 None。"""
    variant = v7_variant() if variant is None else variant
    if not scene_on(variant):
        return None
    from po_jepa.scene_context import SCENE_DEFAULTS
    return dict(frames=int(variant.get("scene_context", "0")), time=variant.get("time_input", "off"), **SCENE_DEFAULTS)

def structure_suffix(variant: dict) -> str:
    """LF：结构开关的后缀（标定文件名、汇总分组、结果目录同一写法）：lf → ~lf，lf-drive → ~lfd，默认 be 为空。放在最后。"""
    return {"be": "", "lf": "~lf", "lf-drive": "~lfd"}[variant.get("structure", "be")]

def action_transport_suffix(variant: dict) -> str:
    """TRN：动作搬运的后缀（标定文件名、汇总分组、结果目录同一写法）：periodic → ~trp，zero → ~trz，默认 off 为空。放在最后（结构后缀、空间一致性后缀之后）。"""
    return {"off": "", "periodic": "~trp", "zero": "~trz"}[variant.get("action_transport", "off")]

def require_structure_allowed(condition: str | None, what: str = "", *, builds_other_conditions: bool = False,
        addon_command: bool = False) -> None:
    """LF：整体流结构下只有 STRUCTURE_CONDITIONS 能建模型；标定类命令（condition=None）放行（改前向和目标式，要按新结构重新标定），
    但自己建别的条件或和别的任务共用预登记的命令（补跑标定、check-addon、equal-step）拒绝。
    TIERB：规模档位下另放行 TIER_ROOT_BASELINE_CONDITIONS 和 identity，补跑标定、check-addon（addon_command=True）也放行（tier_root_baselines）；equal-step 照旧拒绝。"""
    structure = v7_variant().get("structure")
    if datasets.mixture() is not None and structure not in ("lf", "lf-drive"):   # CTX：混合数据只给整体流结构
        raise ValueError(f"混合数据（{datasets.MIXTURE_ENV}）只用于整体流结构 lf / lf-drive（{STRUCTURE_ENV}）")
    if structure is None:
        return
    if condition is None and builds_other_conditions and not (addon_command and tier_root_baselines()):
        raise ValueError(f"整体流结构（{STRUCTURE_ENV}={structure}）下不能用于{what or '这个命令'}：它要建不受这个开关影响的条件，"
                         "或和别的任务共用同一份预登记")
    scene_tf = ("matched_transformer",) if scene_on() or datasets.mixture() is not None else ()   # CTX：TF 拿同样的上下文，同一变体里建
    if condition is not None and condition not in (*STRUCTURE_CONDITIONS, *scene_tf) and not (
            tier_root_baselines() and condition in (*TIER_ROOT_BASELINE_CONDITIONS, *SCALE_REFERENCE_CONDITIONS)):
        raise ValueError(f"整体流结构（{STRUCTURE_ENV}={structure}）下不能建条件 {condition}：只用于 "
                         f"{', '.join((*STRUCTURE_CONDITIONS, *scene_tf))}（基础规模下比较用同档阶梯里的那条 TF；规模档位下另收 "
                         f"{', '.join((*TIER_ROOT_BASELINE_CONDITIONS, *SCALE_REFERENCE_CONDITIONS))}；CTX 打开时 TF 也拿上下文，同一变体里建）")

def consistency_normalization_suffix(variant: dict) -> str:
    """CNORM 开关二：均衡分母的后缀（标定文件名、汇总分组、结果目录同一写法）：balanced → ~cnbal，默认 lemma 为空。"""
    return {"lemma": "", "balanced": "~cnbal"}[variant.get("consistency_normalization", "lemma")]

def complement_eigenvalue_suffix(variant: dict) -> str:
    """CNORM 开关三：补空间特征值的后缀（标定文件名、汇总分组、结果目录同一写法）：unit → ~perp1，默认 mean 为空。"""
    return {"mean": "", "unit": "~perp1"}[variant.get("complement_eigenvalue", "mean")]

def consistency_weights_suffix(variant: dict) -> str:
    """CNORM 开关一：λ 取另一档的标签后缀（汇总分组、结果目录名用，不进标定文件名）：~lw3m 这样，默认 own 为空。"""
    source = variant.get("consistency_weights_from", "own")
    return f"~lw{source}" if source != "own" else ""

def require_consistency_switches_allowed(condition: str | None, what: str = "", *, builds_other_conditions: bool = False,
        addon_command: bool = False) -> None:
    """CNORM：λ 取另一档只给 CONSISTENCY_WEIGHTS_FROM_CONDITIONS，标定类命令（condition=None）拒绝（它不改模型和目标式，λ 不是本档标定的）；
    均衡分母只给 CONSISTENCY_NORMALIZATION_CONDITIONS，标定类命令放行（改了损失的量级，要按新分母重新标定）；
    补空间特征值取 1 只给 COMPLEMENT_EIGENVALUE_CONDITIONS，标定类命令放行（改了前向，要按新结构重新标定）。
    builds_other_conditions=True：命令自己建别的条件或和别的任务共用预登记（补跑标定、check-addon、equal-step），
    condition=None 时均衡分母和补空间特征值取 1 也拒绝（CNORM1 Codex P2：这些拒绝原来只在 run.py 外层）。
    LF：结构开关的同类拒绝也在这里（require_structure_allowed，同一组参数）。
    TIERB：addon_command=True 只由补跑标定、check-addon 传；规模档位下这两个命令不因 LF、SSTR 开关被拒（equal-step 不传，照旧拒绝）。"""
    require_structure_allowed(condition, what, builds_other_conditions=builds_other_conditions, addon_command=addon_command)
    # SSTR：空间一致性结构开关的同类拒绝也在这里（同一组参数）
    require_space_structure_allowed(condition, what, builds_other_conditions=builds_other_conditions, addon_command=addon_command)
    variant = v7_variant()
    source = variant.get("consistency_weights_from")
    if source is not None and condition not in CONSISTENCY_WEIGHTS_FROM_CONDITIONS:
        target = f"条件 {condition}" if condition else (what or "这个命令")
        raise ValueError(f"λ 取另一档（{CONSISTENCY_WEIGHTS_FROM_ENV}={source}）下不能用于{target}：只用于 "
                         f"{', '.join(CONSISTENCY_WEIGHTS_FROM_CONDITIONS)}；标定类命令不收（λ 读 {source} 档的标定，本档不另标定）")
    if "consistency_normalization" in variant and condition is None and builds_other_conditions:
        raise ValueError(f"均衡分母（{CONSISTENCY_NORMALIZATION_ENV}={variant['consistency_normalization']}）下不能用于{what or '这个命令'}："
                         "它要建不受这个开关影响的条件，或和别的任务共用同一份预登记")
    if ("consistency_normalization" in variant and condition is not None
            and condition not in CONSISTENCY_NORMALIZATION_CONDITIONS):
        raise ValueError(f"均衡分母（{CONSISTENCY_NORMALIZATION_ENV}={variant['consistency_normalization']}）下不能建条件 {condition}：只用于 "
                         f"{', '.join(CONSISTENCY_NORMALIZATION_CONDITIONS)}（比较用同档阶梯里的那条 TF）")
    # 开关三和开关二一样：改前向，标定类命令放行（要按新结构重新标定），但自己建别的条件、共用预登记的命令拒绝
    if "complement_eigenvalue" in variant and condition is None and builds_other_conditions:
        raise ValueError(f"补空间特征值取 1（{COMPLEMENT_EIGENVALUE_ENV}={variant['complement_eigenvalue']}）下不能用于{what or '这个命令'}："
                         "它要建不受这个开关影响的条件，或和别的任务共用同一份预登记")
    if ("complement_eigenvalue" in variant and condition is not None
            and condition not in COMPLEMENT_EIGENVALUE_CONDITIONS):
        raise ValueError(f"补空间特征值取 1（{COMPLEMENT_EIGENVALUE_ENV}={variant['complement_eigenvalue']}）下不能建条件 {condition}：只用于 "
                         f"{', '.join(COMPLEMENT_EIGENVALUE_CONDITIONS)}（比较用同档阶梯里的那条 TF）")

def method_forward_suffix(variant: dict) -> str:
    """METHOD 开关三、四：改前向的三个开关的后缀（标定文件名、汇总分组同一写法），接在档位后面：~ab0.2、~dwide、~ct0.05，默认为空。"""
    return ((f"~ab{variant['action_budget']}" if variant.get("action_budget", "0.05") != "0.05" else "")
            +(f"~d{variant['dynamics_width']}" if variant.get("dynamics_width", "tier") != "tier" else "")
            +(f"~ct{variant['cutoff_taper']}" if variant.get("cutoff_taper", "0") != "0" else ""))

def method_objective_suffix(variant: dict) -> str:
    """METHOD 开关一、二：只改目标式或梯度路径的两个开关的标签后缀（汇总分组、结果目录名用，不进标定文件名）：~cs0.1、~pcstop。"""
    return ((f"~cs{variant['coarse_state']}" if variant.get("coarse_state", "0") != "0" else "")
            +(f"~pc{variant['painter_consistency']}" if variant.get("painter_consistency", "pass") != "pass" else ""))

def require_method_allowed(condition: str | None, what: str = "") -> None:
    """METHOD：开着某个方法开关时只有它的 METHOD_CONDITIONS 能建模型（TF、只有画图部分等不受影响的条件拒绝，免得结果写进名不副实的
    目录）；condition=None（标定类命令）只对改前向的三个（METHOD_CALIBRATED）放行，另两个沿用同一变体的标定，拒绝。"""
    variant = v7_variant()
    for key, allowed in METHOD_CONDITIONS.items():
        if key not in variant:
            continue
        if condition is None and key in METHOD_CALIBRATED:
            continue
        if condition not in allowed:
            target = f"条件 {condition}" if condition else (what or "这个命令")
            raise ValueError(f"方法开关 {key}={variant[key]} 下不能用于{target}：只用于 {', '.join(allowed)}"
                             +("" if key in METHOD_CALIBRATED else "；标定类命令不收（λ 沿用同一变体不开这个开关时的标定）"))

def action_response_suffix(variant: dict) -> str:
    """B1：动作响应通道的后缀（标定文件名、汇总分组、结果目录同一写法）：on → ~ar，noprop → ~arnp，默认 off 为空。"""
    return {"off": "", "on": "~ar", "noprop": "~arnp"}[variant.get("action_response", "off")]

def require_action_response_allowed(condition: str | None, what: str = "") -> None:
    """B1：动作响应通道开着时只有 ACTION_RESPONSE_CONDITIONS 能建模型（TF、只有画图部分、identity 等不受影响的条件拒绝，免得结果写进
    名不副实的目录）；condition=None（标定类命令）放行：它改前向，要按新结构重新标定。补跑标定、check-addon、同步数对照由 run.py 拒绝。"""
    variant = v7_variant()
    if "action_response" in variant and condition is not None and condition not in ACTION_RESPONSE_CONDITIONS:
        raise ValueError(f"动作响应通道（{ACTION_RESPONSE_ENV}={variant['action_response']}）下不能建条件 {condition}：只用于 "
                         f"{', '.join(ACTION_RESPONSE_CONDITIONS)}（比较用同档阶梯里不开它的那条 TF）")

def lr_divisor() -> int:
    """LRDIV：当前的学习率除数 d（training.registered_lr、scheduled_lr 用）。不设或 1 时直接返回 1，不读别的环境变量（DROID、v6 等
    不走 v7 变体的路径照旧）；不是 1 时经 v7_variant 全部核一遍（只接 v7 协议下的规模档位），非法值报错。"""
    value = os.environ.get(LR_DIVISOR_ENV, "1")
    if value not in LR_DIVISORS:
        raise ValueError(f"{LR_DIVISOR_ENV} must be one of {LR_DIVISORS}")
    return 1 if value == "1" else int(v7_variant()["lr_divisor"])

def require_default_lr_divisor(what: str) -> None:
    """LRDIV-fix1（Codex LRDIV1 P2）：不走 v7 仿真条件工厂的路径（DROID）不收学习率除数。只看 PO_JEPA_LR_DIVISOR 本身，
    不靠环境里的 v7 变体判断任务身份：进程继承了一整套合法的阶梯环境（v7、主结构、档位、除数 3）时，lr_divisor() 会放行，
    这里照样拒绝。不设或 1 时直接返回（原路径不变）。"""
    value = os.environ.get(LR_DIVISOR_ENV, "1")
    if value != "1":
        raise ValueError(f"{what} 不收学习率除数（{LR_DIVISOR_ENV}={value}）：它只用于仿真规模阶梯的 run.py 任务；unset 它再跑")

def lr_divisor_suffix(variant: dict) -> str:
    """LRDIV：学习率除数的标签后缀（汇总分组、结果目录名用，不进标定文件名）：~lr3，默认 1 为空。"""
    return f"~lr{variant['lr_divisor']}" if variant.get("lr_divisor", "1") != "1" else ""

def require_lr_divisor_allowed(condition: str | None, what: str = "") -> None:
    """LRDIV：除数不是 1 时只有 LR_DIVISOR_CONDITIONS 能建模型（另放行不训练的 identity）；condition=None（标定类命令）一律拒绝：
    标定里也有训练步，标定文件名又不带除数，换学习率标出来的 λ 会被当成同一变体的标定写回。"""
    variant = v7_variant()
    if "lr_divisor" in variant and condition not in (*LR_DIVISOR_CONDITIONS, *SCALE_REFERENCE_CONDITIONS):
        target = f"条件 {condition}" if condition else (what or "这个命令")
        raise ValueError(f"学习率除数（{LR_DIVISOR_ENV}={variant['lr_divisor']}）下不能用于{target}：只用于 "
                         f"{', '.join(LR_DIVISOR_CONDITIONS)}（run 另收 identity）；标定、补跑标定和同步数对照都不收（读同档阶梯不除时的标定）")

def multires_suffix(variant: dict) -> str:
    """MRES：多分辨率对照臂的标签后缀（汇总分组、结果目录名用，不进标定文件名）：~mr1，默认为空。"""
    return f"~mr{variant['multires_jepa']}" if variant.get("multires_jepa", "0") != "0" else ""

def require_multires_allowed(condition: str | None, what: str = "") -> None:
    """MRES：多分辨率对照臂打开时只有 MULTIRES_CONDITIONS 能建模型（另放行不训练的 identity）；condition=None（标定类命令）一律拒绝：
    μ 不标定，λ、σ_z 读同档阶梯不开它时的标定，标定文件名又不带它。"""
    variant = v7_variant()
    if "multires_jepa" in variant and condition not in (*MULTIRES_CONDITIONS, *SCALE_REFERENCE_CONDITIONS):
        target = f"条件 {condition}" if condition else (what or "这个命令")
        raise ValueError(f"多分辨率对照臂（{MULTIRES_ENV}={variant['multires_jepa']}）下不能用于{target}：只用于 "
                         f"{', '.join(MULTIRES_CONDITIONS)}（run 另收 identity）；标定、补跑标定和同步数对照都不收（读同档阶梯的标定）")

def scale_suffix(variant: dict) -> str:
    """SCALE：规模档位的后缀（标定文件名、汇总分组同一写法）：~s1m、~s3m、~s10m、~s30m，默认 base 为空。"""
    scale = variant.get("scale", "base")
    return f"~s{scale}" if scale != "base" else ""

def scale_tier() -> dict | None:
    """SCALE：当前档位在 configs/train/scale.yaml 里的配置（dynamics、painter、transformer）；base 时返回 None（不读文件）。"""
    scale = v7_variant().get("scale", "base") if is_v7() else "base"
    if scale == "base":
        return None
    config = yaml.safe_load((ROOT/"configs/train/scale.yaml").read_text(encoding="utf-8"))
    if config.get("schema_version") != 1 or set(config.get("tiers", {})) != set(SCALES[1:]):
        raise ValueError("configs/train/scale.yaml must list exactly the tiers " + ", ".join(SCALES[1:]))
    tier = config["tiers"][scale]
    from po_jepa.dynamics import WIDTH_FIELDS
    if (set(tier) != {"dynamics", "painter", "transformer"} or set(tier["dynamics"]) != set(WIDTH_FIELDS)
            or set(tier["painter"]) != {"width", "layers", "heads", "feedforward"}
            or set(tier["transformer"]) != {"width", "heads", "layers", "feedforward_candidates"}):
        raise ValueError(f"configs/train/scale.yaml tier {scale} must give exactly dynamics {WIDTH_FIELDS}, painter "
                         "(width, layers, heads, feedforward) and transformer (width, heads, layers, feedforward_candidates)")
    return dict(tier, name=scale)

def require_scale_allowed(condition: str | None) -> None:
    """SCALE：档位下只有 SCALE_CONDITIONS 能建模型（主结构的 full、no_consistency、同规模 TF 和只有画图部分）；condition=None（标定类命令）放行。
    LSCORE：另放行不建模型的参照 SCALE_REFERENCE_CONDITIONS（identity）。SPLIT：另放行两个单项消融 SCALE_SPLIT_CONDITIONS。
    MS：另放行 SCALE_ADDON_CONDITIONS（po_jepa_rollout_sup）。TIERB：另放行 SCALE_BASELINE_CONDITIONS（TF 加一致性、JEPA-WM 按档放大）。"""
    configured = (*SCALE_CONDITIONS, *SCALE_SPLIT_CONDITIONS, *SCALE_ADDON_CONDITIONS, *SCALE_BASELINE_CONDITIONS)
    if condition is not None and "scale" in v7_variant() and condition not in (*configured, *SCALE_REFERENCE_CONDITIONS):
        raise ValueError(f"规模档位（{SCALE_ENV}）下不能建条件 {condition}：档位只给 {', '.join(configured)} "
                         f"配了规模（另有不建模型的参照 {', '.join(SCALE_REFERENCE_CONDITIONS)}）")

def bounded_expansion_suffix(variant: dict) -> str:
    """BE：限放大结构的后缀（标定文件名、汇总分组同一写法）：~be、~bec，默认 off 为空。
    PAINT：带画图部分的 BE 再接 ~paint（~be~paint、~bec~paint）；旧 BE 的变体 dict 没有 painter 键，后缀和以前相同。"""
    bounded = variant.get("bounded_expansion", "off")
    return (f"~{bounded}" if bounded != "off" else "")+("~paint" if variant.get("painter", "off") != "off" else "")

def readout_inverse_suffix(variant: dict) -> str:
    """INV：读入读出互逆的后缀（标定文件名、汇总分组同一写法）：~inva、~invb，默认 off 为空。"""
    inverse = variant.get("readout_inverse", "off")
    return f"~inv{inverse}" if inverse != "off" else ""

def weight_scaled() -> bool:
    """G14-fix1：当前环境是否设了不是 1 的一致性权重缩放（读 v7_variant，非法值照样报错）。"""
    variant = v7_variant()
    return "time_weight_scale" in variant or "space_weight_scale" in variant

def require_weight_scale_allowed(condition: str, what: str = "") -> None:
    """G14-fix1：缩放下只有 WEIGHT_SCALE_CONDITIONS 能建模型；condition=None 表示标定类命令，一律拒绝。"""
    if weight_scaled() and condition not in WEIGHT_SCALE_CONDITIONS:
        target = f"条件 {condition}" if condition else (what or "这个命令")
        raise ValueError(f"一致性权重缩放（{TIME_SCALE_ENV}/{SPACE_SCALE_ENV}）下不能用于{target}：只用于 "
                         f"{', '.join(WEIGHT_SCALE_CONDITIONS)}；标定、补跑标定和同步数对照都不收缩放")

def segment_truth_on() -> bool:
    """SEG：当前环境是否打开了分段真值监督（读 v7_variant，非法值照样报错）。"""
    return "segment_truth" in v7_variant()

def require_segment_truth_allowed(condition: str, what: str = "") -> None:
    """SEG：分段真值监督下只有 SEGMENT_TRUTH_CONDITIONS 能建模型；condition=None 表示标定类命令，一律拒绝。"""
    if segment_truth_on() and condition not in SEGMENT_TRUTH_CONDITIONS:
        target = f"条件 {condition}" if condition else (what or "这个命令")
        raise ValueError(f"分段真值监督（{SEGMENT_TRUTH_ENV}=1）下不能用于{target}：只用于 {', '.join(SEGMENT_TRUTH_CONDITIONS)}；"
                         "标定、补跑标定和同步数对照都不收（λ 沿用同一变体不加这一项时的标定）")

def require_bounded_expansion_allowed(condition: str | None) -> None:
    """BE：限放大结构下只有建 PO-JEPA 动力学的条件（BOUNDED_EXPANSION_CONDITIONS）能建模型；condition=None（标定类命令）由各入口
    自己决定（run.py calibrate 要按新结构重新标定，所以放行；MS 起补跑标定、check-addon 只建 condition_allowed 放行的条件，
    BE 下就是 po_jepa_rollout_sup 和两个单项消融，不再建 TF）。"""
    variant = v7_variant()
    if condition in ("matched_transformer", "painter_only", *SCALE_REFERENCE_CONDITIONS, *SCALE_BASELINE_CONDITIONS) and "scale" in variant:
        return   # SCALE：规模档位下同规模 TF 和主结构同一个变体（TF 的形状由档位决定，见 scale.yaml 的说明）；AUDIT1 #7 的 painter_only、LSCORE 的 identity 同理
                 # TIERB：TF 加一致性（同档 TF 的模型）、按档放大的 JEPA-WM 同理
    if condition == "matched_transformer" and (scene_on(variant) or datasets.mixture() is not None):
        return   # CTX：TF 拿同样的上下文帧、时间和混合数据，和主结构同一个变体（结构门在 require_structure_allowed 另核）
    allowed = (*BOUNDED_EXPANSION_CONDITIONS, *BOUNDED_EXPANSION_ADDON_CONDITIONS)
    if condition is not None and "bounded_expansion" in variant and condition not in allowed:
        raise ValueError(f"限放大结构（{BOUNDED_EXPANSION_ENV}）下不能建条件 {condition}：它不受这个开关影响，结果会写进名不副实的 "
                         f"~be 目录；只用于 {', '.join(allowed)}")

def require_variant_allowed(condition: str, what: str = "") -> None:
    """G14 权重缩放和 SEG 分段真值监督两种“只改目标式、沿用同一变体标定”的开关，一起核条件（各入口只调这一个）；
    BE 限放大结构只核条件（标定类命令放行）。"""
    require_weight_scale_allowed(condition, what)
    require_segment_truth_allowed(condition, what)
    require_bounded_expansion_allowed(condition)
    require_scale_allowed(condition)
    require_method_allowed(condition, what)
    require_action_response_allowed(condition, what)
    require_lr_divisor_allowed(condition, what)
    require_consistency_switches_allowed(condition, what)
    require_multires_allowed(condition, what)

def condition_allowed(condition: str) -> bool:
    """MS：当前变体下能不能建这个条件（require_variant_allowed 不报错）。补跑标定、check-addon 用它挑当前变体能建的补跑条件，
    放行规则只写在 require_variant_allowed 一处。"""
    try:
        require_variant_allowed(condition)
    except ValueError:
        return False
    return True

def calibration_identity_allows(condition: str) -> bool:
    """TIERB-fix2：按当前变体的标定身份（calibration_identity）能不能建这个条件：同一个标定文件名下答案相同，不随 SEG、G14 缩放、
    学习率除数等沿用标定的开关变。补跑标定文件的条件集合用它定。"""
    with calibration_identity():
        return condition_allowed(condition)

def segment_truth_suffix(variant: dict) -> str:
    """SEG：分段真值监督的标签后缀（汇总分组、结果目录名用，不进标定文件名）：~st1，默认为空。"""
    return f"~st{variant['segment_truth']}" if variant.get("segment_truth", "0") != "0" else ""

def weight_scale_suffix(variant: dict) -> str:
    """G14：一致性权重缩放的标签后缀（汇总分组、结果目录名用），默认为空，否则 ~lt0.5、~ls0.25 这样，时间在前。"""
    return "".join(f"~{tag}{variant[key]}" for key, tag in (("time_weight_scale", "lt"), ("space_weight_scale", "ls"))
                   if variant.get(key, "1") != "1")

def v7_variant_suffix() -> str:
    """标定文件名里的变体后缀（variant_suffix(v7_variant())）。"""
    return variant_suffix(v7_variant())

def v7_calibration_path(variant: dict | None = None) -> Path:
    """每个数据集（系统+条数）和训练步数各自一份标定：λ_time、λ_space、σ_z。
    S28b：每个变体也各自一份（文件名加 v7_variant_suffix），多段切分和零初始化都要重新标定 λ，不沿用默认变体的值。
    CNORM：variant 给了就按它的后缀（λ 取另一档时读那一档的文件），不给就是当前变体（和以前相同）。"""
    # DATA8K：扩训练集（8000 条）读基础数据集（2000 条）的标定，不另标定（datasets.DatasetSpec.calibration_tag）
    suffix = v7_variant_suffix() if variant is None else variant_suffix(variant)
    # CTX 混合数据：整份混合数据标定一次，用 mix-<名字> 做标签
    tag = datasets.mixture().tag if datasets.mixture() is not None else datasets.active().calibration_tag
    return ROOT/"configs/calibration"/f"{tag}-u{v7_updates()}{suffix}.yaml"

def consistency_weights_path() -> Path | None:
    """CNORM 开关一：λ 取另一档时，那一档同一变体的标定文件（变体 dict 里档位换成来源档、去掉这个开关键）；没开时 None。"""
    variant = v7_variant()
    source = variant.get("consistency_weights_from")
    if source is None:
        return None
    reference = {key: value for key, value in variant.items() if key != "consistency_weights_from"}
    reference["scale"] = source
    return v7_calibration_path(reference)

# Prereg item 31(a): every calibration-type file (configs/calibration/, its addon/, configs/coarse/, IMPORTED.json) is read through
# read_calibration_bytes, which hashes the very bytes it hands to the parser and keeps, per path, every distinct digest this
# process has read. calibration_inputs refuses a path read with two different contents, so a run cannot use one version and
# record another. Writers in this process (calibrate, calibrate-addon) call forget_calibration_read after writing.
_CALIBRATION_READS: dict = {}

def read_calibration_bytes(path: Path) -> bytes:
    path = Path(path)
    data = path.read_bytes()
    seen = _CALIBRATION_READS.setdefault(_root_relative(path), [])
    digest = hashlib.sha256(data).hexdigest()
    if digest not in seen:
        seen.append(digest)
    return data

def forget_calibration_read(path: Path) -> None:
    """Only for the writers of calibration files (they read, rewrite and read again in one process)."""
    _CALIBRATION_READS.pop(_root_relative(Path(path)), None)

def calibration_reads() -> dict:
    """{root-relative path: [sha256, ...]} of the calibration files read so far in this process (distinct contents, in order)."""
    return {key: list(value) for key, value in _CALIBRATION_READS.items()}

IMPORT_RECORD = "IMPORTED.json"   # tools/import_v7_calibration.py 写的导入记录，和标定文件同目录

def require_import_record_matches(path: Path, data: bytes | None = None) -> None:
    """S26a-fix1：IMPORTED.json 里有这个标定文件名的记录时，文件当前的 SHA 必须等于记录的 SHA。
    导入后又被本目录 run.py calibrate 覆写（v7 补跑与 v8 混用一份工作树）就报错，不让任何读基础标定的路径静默用重算的 λ/σ_z。
    没有记录（v7 树自己标定、v8 local）不受影响。"""
    record = path.parent/IMPORT_RECORD
    if not record.exists():
        return
    entry = json.loads(read_calibration_bytes(record).decode("utf-8")).get("files", {}).get(path.name)
    if entry is None:
        return
    if entry.get("sha256") != hashlib.sha256(read_calibration_bytes(path) if data is None else data).hexdigest():
        raise ValueError(f"{path.name} 和 {IMPORT_RECORD} 的导入记录不符：导入的 v7 标定被改过（同一工作树里 v8 的 calibrate 覆写了它？）。"
                         "v7 补跑与 v8 不能共用一份工作树，请换工作树重新导入")

def load_protocol() -> dict:
    """核原稿与固定协议原字节，缺项或改动报错，不补默认研究参数。"""
    data.cache.verify_fixed_protocol()
    base = yaml.safe_load((ROOT/"configs/train/default.yaml").read_text(encoding="utf-8"))
    overlay = yaml.safe_load((ROOT/"configs/train/v4.yaml").read_text(encoding="utf-8"))
    merged = _merge_v4(base, {k: v for k, v in overlay.items() if k not in ("schema_version", "protocol_id")})
    if is_v7():
        v7 = yaml.safe_load((ROOT/"configs/train/v7.yaml").read_text(encoding="utf-8"))
        merged = _merge_v4(merged, v7["schedules"][v7_updates()])
        merged = _merge_v4(merged, dict(calibration=v7["calibration"]))
        if "model" in v7:   # 2026-11-08 导师：动作驱动与非线性交互改在 token 空间（dynamics.forcing_space: token）
            merged = _merge_v4(merged, dict(model=v7["model"]))
        variant = v7_variant()   # S28b：默认变体不改协议的任何一个值（合并后逐键和以前相同）
        if variant != V7_VARIANT_DEFAULT:
            merged = _merge_v4(merged, dict(loss=dict(temporal_partition=variant["temporal_partition"])))
            if "complement" in variant:
                # C3：只改空间部分；基础协议必须是导师 10-27 的 K=16 固定（v4.yaml P2），否则变体名 K16c 和实际 K 对不上
                graph = merged["model"]["graph"]
                if graph["max_modes"] != 16 or graph["fixed_modes"] is not True:
                    raise ValueError("the K16c variant starts from the fixed K=16 protocol (configs/train/v4.yaml)")
                if merged["model"]["dynamics"].get("forcing_space") != "token":
                    raise ValueError("the complement variant needs the token-space dynamics (configs/train/v7.yaml)")
                merged = _merge_v4(merged, dict(model=dict(dynamics=dict(complement=variant["complement"]))))
            if "readout_inverse" in variant:
                # INV：只加这一个键；基础协议必须是残差读出（v4.yaml P6），否则 ProjectionConfig 会拒绝
                if merged["model"]["projection"].get("readout") != "residual":
                    raise ValueError("the readout inverse needs the residual readout (configs/train/v4.yaml)")
                merged = _merge_v4(merged, dict(model=dict(projection=dict(readout_inverse=variant["readout_inverse"]))))
            if "segment_truth" in variant:
                # SEG：只改损失的这一个键（v4.yaml 里默认 0.0）
                merged = _merge_v4(merged, dict(loss=dict(segment_truth_weight=float(variant["segment_truth"]))))
            if "bounded_expansion" in variant:
                # BE：结构和动作上界两个键（L、c_B·|a|_max、β_max 用 DynamicsConfig 的默认值，检查点快照里写全）
                if merged["model"]["dynamics"].get("forcing_space") != "token" or merged["model"]["dynamics"].get("complement") != "shared":
                    raise ValueError("bounded expansion needs the token-space dynamics with complement 'shared'")
                from po_jepa.actions import model_action_norm_bound
                merged = _merge_v4(merged, dict(model=dict(dynamics=dict(
                    bounded_expansion=BOUNDED_EXPANSION_STRUCTURE[variant["bounded_expansion"]],
                    action_norm_bound=model_action_norm_bound(simulation_control_spec())))))
            tier = scale_tier()
            if tier is not None:
                # SCALE：本档位的六个动力学宽度、读入读出宽度和画图部分规格（model.painter 只在档位下出现；base 时画图部分用 PAINTER_SPEC）
                if merged["model"]["projection"]["encoder_dim"] != 1408:
                    raise ValueError("the scale tiers are configured for encoder_dim 1408")
                merged = _merge_v4(merged, dict(model=dict(projection=dict(dynamic_dim=tier["dynamics"]["dynamic_dim"]),
                                                           dynamics=dict(tier["dynamics"]), painter=dict(tier["painter"]))))
            # METHOD：四个方法开关（默认都不在 variant 里，协议逐键不变）
            if "coarse_state" in variant:
                merged = _merge_v4(merged, dict(loss=dict(coarse_state_weight=float(variant["coarse_state"])),
                                                model=dict(coarse_code_file=_root_relative(coarse_code_path()))))
            if "painter_consistency" in variant:
                merged = _merge_v4(merged, dict(loss=dict(painter_consistency=variant["painter_consistency"])))
            if "multires_jepa" in variant:
                # MRES：只加损失的这一个键（默认协议里没有，LossConfig 默认 0）
                merged = _merge_v4(merged, dict(loss=dict(multires_weight=float(variant["multires_jepa"]))))
            if "action_budget" in variant:
                merged = _merge_v4(merged, dict(model=dict(dynamics=dict(action_path_budget=float(variant["action_budget"])))))
            if "dynamics_width" in variant:
                wide = wide_dynamics_tier(variant["scale"])
                merged = _merge_v4(merged, dict(model=dict(dynamics=dict(wide["dynamics"]),
                                                           painter=dict(feedforward=wide["painter_feedforward"]))))
            if "cutoff_taper" in variant:
                merged = _merge_v4(merged, dict(model=dict(dynamics=dict(cutoff_taper=float(variant["cutoff_taper"])))))
            if "action_response" in variant:
                # B1：画图部分规格加 action_response 键，前馈宽度扣回 Linear_S 的 d·w 个参数（model.action_response_feedforward；base 时
                # 规格是 PAINTER_SPEC，这里才出现 model.painter）。放在所有改宽度的合并之后，按最终的宽度、层数、潜在宽算
                from po_jepa.model import PAINTER_SPEC, action_response_feedforward
                painter = _painter_spec(merged["model"].get("painter")) or dict(PAINTER_SPEC)
                feedforward = action_response_feedforward(painter, merged["model"]["projection"]["dynamic_dim"])
                merged = _merge_v4(merged, dict(model=dict(painter=dict(feedforward=feedforward,
                                                                        action_response=variant["action_response"]))))
            if "complement_eigenvalue" in variant:
                # CNORM 开关三：只改动力学的这一个键（默认协议里没有，DynamicsConfig 缺省取 mean）
                merged = _merge_v4(merged, dict(model=dict(dynamics=dict(complement_eigenvalue=variant["complement_eigenvalue"]))))
            if "consistency_normalization" in variant:
                # CNORM 开关二：只改损失的这一个键（默认协议里没有，loss_config_from_protocol 缺省取 lemma）
                merged = _merge_v4(merged, dict(loss=dict(consistency_normalization=variant["consistency_normalization"])))
            if "space_structure" in variant:
                # SSTR：inv 只改损失的 space_consistency_form 键（默认协议里没有，loss_config_from_protocol 缺省取 squared）；
                # nyq 只给画图部分规格加 position_band 键（base 时规格是 PAINTER_SPEC，这里才出现 model.painter；参数形状不变）
                if space_invariant(variant["space_structure"]):
                    merged = _merge_v4(merged, dict(loss=dict(space_consistency_form="invariant")))
                if space_nyquist(variant["space_structure"]):
                    merged = _merge_v4(merged, dict(model=dict(painter=dict(position_band="nyquist"))))
                # SSTR2：dg 只给画图部分规格加 coarse_moments 键（模型多一个零初始化的 moment_gain [2, d, d]，建在最后）
                if space_moments(variant["space_structure"]):
                    merged = _merge_v4(merged, dict(model=dict(painter=dict(coarse_moments="dipole"))))
            if "structure" in variant:
                # LF：动力学的 lifted_flow 键、损失的 time_consistency = structure 和 λ_t = 0（标定前的占位值也换成 0），画图部分前馈宽度
                # 按少掉（加上）的参数补回（model.lifted_flow_feedforward），放在所有改宽度的合并之后，按最终的宽度、层数、潜在宽算
                from po_jepa.model import PAINTER_SPEC, lifted_flow_feedforward
                lifted = STRUCTURE_LIFTED_FLOW[variant["structure"]]
                painter = _painter_spec(merged["model"].get("painter")) or dict(PAINTER_SPEC)
                feedforward = lifted_flow_feedforward(painter, merged["model"]["dynamics"], lifted)
                merged = _merge_v4(merged, dict(model=dict(dynamics=dict(lifted_flow=lifted), painter=dict(feedforward=feedforward)),
                                                loss=dict(time_consistency="structure", time_weight=0.)))
                if "action_transport" in variant:
                    # TRN：只改动力学的这一个键（多 2m 个参数，不补画图部分宽度：base 档 m = 2 时是 4 个，配平误差不变）
                    merged = _merge_v4(merged, dict(model=dict(dynamics=dict(action_transport=variant["action_transport"]))))
            if scene_on(variant):
                # CTX：动力学的 scene_modulation 键和 model.scene（帧数、时间开关、ξ 和编码器宽度；TF 也按它建上下文编码器）
                merged = _merge_v4(merged, dict(model=dict(dynamics=dict(scene_modulation="on"), scene=scene_spec(variant))))
            if variant.get("expansion_budget_rule") == "sim":
                # CTX：BE 预算 L 换成仿真器规则算出的值（放在所有别的合并之后）
                merged = _merge_v4(merged, dict(model=dict(dynamics=dict(expansion_budget=simulator_expansion_budget()["expansion_budget"]))))
        path = v7_calibration_path()
        if path.exists():
            raw = read_calibration_bytes(path)
            require_import_record_matches(path, raw)
            cal = yaml.safe_load(raw.decode("utf-8"))
            merged = _merge_v4(merged, dict(model=dict(graph=dict(sigma_z=cal["sigma_z"]))))
            weights = cal
            source = consistency_weights_path()
            if source is not None:
                # CNORM 开关一：λ 读来源档同一变体的标定（σ_z 仍是本档的；两份 σ_z 必须相同，同一数据集同一规则），来源文件和 SHA 记进协议
                # 和预登记（comparison.preregister）。本档的标定只需要有 σ_z，λ 有没有都不读（CNORM1 Codex P2）
                if not source.exists():
                    raise ValueError(f"λ 取 {variant['consistency_weights_from']} 档（{CONSISTENCY_WEIGHTS_FROM_ENV}）：没有那一档的标定 "
                                     f"{source.name}；先在这台机器上跑完那一档的 calibrate（同一 --updates 和变体开关）")
                raw_source = read_calibration_bytes(source)
                require_import_record_matches(source, raw_source)
                weights = yaml.safe_load(raw_source.decode("utf-8"))
                if weights.get("sigma_z") != cal["sigma_z"]:
                    raise ValueError(f"{source.name} 的 σ_z（{weights.get('sigma_z')!r}）和本档 {path.name}（{cal['sigma_z']!r}）不同："
                                     "两份不是同一数据集上标定的")
                merged = _merge_v4(merged, dict(consistency_weights_source=dict(
                    tier=variant["consistency_weights_from"], file=_root_relative(source),
                    sha256=hashlib.sha256(raw_source).hexdigest())))
            if "structure" in variant and weights.get("time_weight") not in (None, 0, 0.):
                # LF：整体流结构的标定只标 λ_s，λ_t 记 0；读到正的 λ_t 说明标定文件不是按这个结构标的
                raise ValueError(f"{path.name} 的 time_weight = {weights.get('time_weight')!r}：整体流结构（{STRUCTURE_ENV}）的标定 λ_t 必须是 0")
            if weights.get("time_weight") is not None:
                # G14：缩放乘在本变体标定出的 λ 上（float(1/2^k) 精确）；默认 1 时逐位不变
                scale_t = float(variant.get("time_weight_scale", "1"))
                scale_s = float(variant.get("space_weight_scale", "1"))
                merged = _merge_v4(merged, dict(loss=dict(time_weight=weights["time_weight"]*scale_t if scale_t != 1. else weights["time_weight"],
                                                          space_weight=weights["space_weight"]*scale_s if scale_s != 1. else weights["space_weight"])))
            else:
                merged = _merge_v4(merged, dict(v7_uncalibrated=True))
        else:
            # 未标定：λ 保持 v4.yaml 的占位/旧值，正式命令会被 require_v7_calibration 拒绝
            merged = _merge_v4(merged, dict(v7_uncalibrated=True))
    else:
        v7_variant()   # S28b：v6 下设了变体环境变量直接报错
    return _apply_seed(merged)

SEED_ENV = "PO_JEPA_SEED"
# P2（2026-12-20）：学习曲线的标定臂种子（四系统预登记 §1.3：2703 全部比例、2704 只跑 100%），和确认性种子 1703–1705 不相交；
# 学习曲线的运行和检查点只是探索性的，不进任何确认性结果
LEARNING_CURVE_SEEDS = (2703, 2704)
# P2（2026-12-20）：保留种子，只给 run/resume/evaluate/transfer（和读这些任务的 action_check）；calibrate 仍只用 1703（run.py 拦）
RESERVED_SEEDS = (1706, 1707)

def _apply_seed(config: dict) -> dict:
    """v6 多种子：环境变量 PO_JEPA_SEED 只能取 default.yaml 预登记的 1703 或 later_robustness_seeds。

    同时改模型初始化种子与训练查询序列种子（window_seed 平移同样的量）；验证/测试窗口固定不变。
    未设置时与 v5 完全相同。
    """
    value = os.environ.get(SEED_ENV)
    if value is None:
        return config
    training = config["training"]
    base_seed = training["initial_model_seed"]
    allowed = [base_seed, *training["later_robustness_seeds"], *RESERVED_SEEDS, *LEARNING_CURVE_SEEDS]
    if not value.isdigit() or int(value) not in allowed:
        raise ValueError(f"{SEED_ENV} must be one of the preregistered seeds {allowed}")
    seed = int(value)
    return dict(config, training=dict(training, initial_model_seed=seed),
                randomness=dict(config["randomness"], window_seed=config["randomness"]["window_seed"]+seed-base_seed))

def model_seed() -> int:
    """当前运行的模型初始化种子（默认 1703），写进登记、评价行和汇总。"""
    return load_protocol()["training"]["initial_model_seed"]

def _merge_v4(base: dict, overlay: dict) -> dict:
    """v4 覆盖层深度合并：字典逐键递归，其他值整体替换；不修改输入。"""
    merged = dict(base)
    for key, value in overlay.items():
        merged[key] = _merge_v4(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return merged

def build_full_model(config: dict, device: torch.device) -> POJEPA:
    """固定协议构造 1408→64 完整预测器，CPU 初始化 RNG 局部隔离。"""
    if config != load_protocol():
        raise ValueError("F03 model requires the complete unchanged F01 protocol")
    m = config["model"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["training"]["initial_model_seed"])
        # METHOD 开关一：粗码是拟合好的固定量，从文件读（不耗随机数）；头建在最后，前面各参数的初值和关时逐位相同
        coarse = None
        if "coarse_code_file" in m:
            from po_jepa.coarse_code import read_coarse_code
            coarse_path = ROOT/m["coarse_code_file"]
            coarse = read_coarse_code(coarse_path, read_calibration_bytes(coarse_path) if coarse_path.is_file() else None)
        model = POJEPA(ProjectionConfig(**m["projection"]), GraphSpectrum(GraphConfig(**m["graph"])),
            ModalDynamics(DynamicsConfig(**m["dynamics"])), IntegratorConfig(**m["integrator"]),
            painter_spec=_painter_spec(m.get("painter")), **({} if coarse is None else dict(coarse_code=coarse)),
            **({} if "scene" not in m else dict(scene=m["scene"])))
    return model.to(device)

def _root_relative(path: Path) -> str:
    """代码根下的文件写相对路径（协议、预登记里不带机器路径）；根外（只有测试）写绝对路径，ROOT/绝对路径 仍是它本身。"""
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)

def coarse_code_path() -> Path:
    """METHOD 开关一：本数据集的粗码文件（configs/coarse/<标定标签>.json，和 σ_z 一样每个数据集一份，和步数、种子、变体无关）。"""
    return ROOT/"configs/coarse"/f"{datasets.active().calibration_tag}.json"

def _calibration_candidates(condition: str) -> list:
    """The calibration files this condition's readers can open (see calibration_inputs); [] outside v7."""
    if not is_v7():
        return []
    candidates = [v7_calibration_path()]
    candidates.append(candidates[0].parent/IMPORT_RECORD)
    source = consistency_weights_path()
    if source is not None:
        candidates += [source, source.parent/IMPORT_RECORD]
    if "coarse_state" in v7_variant():
        candidates.append(coarse_code_path())
    from .addon import calibration as addon_calibration
    if condition in addon_calibration.calibrated_conditions():
        candidates.append(addon_calibration.addon_calibration_path())
    return candidates

def calibration_required(condition: str) -> list:
    """Prereg item 31(a)(i): the calibration files this condition must have read, as sorted root-relative paths: its candidates
    that exist on disk. The record (calibration_inputs) must have exactly these keys, so an incomplete record is refused
    by training and can be checked by the Stage 1 judge (registration key calibration_inputs_required)."""
    return sorted(dict.fromkeys(_root_relative(path) for path in _calibration_candidates(condition) if Path(path).is_file()))

def calibration_inputs(condition: str) -> dict:
    """Prereg item 31(a)(i): the calibration files this condition has read in this process, {root-relative path: sha256}, with
    the digests taken from the bytes that were parsed (read_calibration_bytes). Candidates are the files its readers can open:
    the v7 calibration and its IMPORTED.json, the other tier's file under consistency_weights_from, the coarse code under
    coarse_state, and the add-on calibration for the conditions that load it; a candidate is recorded only if it was read.
    Call it after the condition's model and loss are built (they read the files)."""
    reads, record = calibration_reads(), {}
    for key in dict.fromkeys(_root_relative(path) for path in _calibration_candidates(condition)):
        if key in reads:
            if len(reads[key]) != 1:
                raise ValueError(f"calibration file {key} was read with {len(reads[key])} different contents in this process "
                                 f"({', '.join(reads[key])}); prereg item 31(a): a run must use one version of every calibration file")
            record[key] = reads[key][0]
    return record

def wide_dynamics_tier(scale: str) -> dict:
    """METHOD 开关三之二：configs/train/scale_wide_dynamics.yaml 里本档的五个动力学宽度和画图部分前馈宽度。"""
    from po_jepa.dynamics import WIDTH_FIELDS
    config = yaml.safe_load((ROOT/"configs/train/scale_wide_dynamics.yaml").read_text(encoding="utf-8"))
    if config.get("schema_version") != 1 or set(config.get("tiers", {})) != set(WIDE_DYNAMICS_TIERS):
        raise ValueError("configs/train/scale_wide_dynamics.yaml must list exactly the tiers " + ", ".join(WIDE_DYNAMICS_TIERS))
    tier = config["tiers"][scale]
    if (set(tier) != {"dynamics", "painter_feedforward"} or set(tier["dynamics"]) != set(WIDTH_FIELDS)-{"dynamic_dim"}
            or any(type(v) is not int or v <= 0 for v in (*tier["dynamics"].values(), tier["painter_feedforward"]))):
        raise ValueError(f"configs/train/scale_wide_dynamics.yaml tier {scale} must give the five inner dynamics widths "
                         "(not dynamic_dim) and painter_feedforward as positive integers")
    return tier

def _painter_spec(tier_painter: dict | None) -> dict | None:
    """SCALE：档位的画图部分规格（宽、层、头、前馈）接在 PAINTER_SPEC 的频率和门初值上；没有档位时 None（POJEPA 用 PAINTER_SPEC）。
    B1：动作响应通道开着时 model.painter 还有 action_response 键（base 时只有前馈和这个键），原样接上。"""
    if tier_painter is None:
        return None
    from po_jepa.model import PAINTER_SPEC
    return dict(PAINTER_SPEC, **tier_painter)

def make_query_sequence() -> list:
    """固定100×4查询；独立CPU generator2703，逐行抽轨迹→起点→训练时长。"""
    cfg = load_protocol()
    generator = torch.Generator(device="cpu").manual_seed(cfg["randomness"]["window_seed"])
    durations = cfg["queries"]["jepa_duration_cycles"]
    sequence = []
    for _ in range(100):
        rows = []
        for _ in range(cfg["training"]["microbatch"]):
            while True:
                # DATA8K：先抽训练段下标再换成编号；普通数据集 train_id 是恒等，抽样序列和以前逐位相同
                tid = datasets.active().train_id(int(torch.randint(datasets.active().train, (), generator=generator)))
                first, last = datasets.usable_start_bounds(tid)   # CTX32：登记上下文数据集 [最早可用起点, 56]，其余 [0, 20]（randint(21) 加 0，逐位相同）
                start = first+int(torch.randint(last-first+1, (), generator=generator))
                duration = durations[int(torch.randint(len(durations), (), generator=generator))]
                # TT8：成对样本分支只取 t0 + min(T, 3) > d 的窗口，否则整行重抽（同 learning.make_query_sequence）
                if datasets.active().window_allowed(tid, start, duration):
                    break
            rows.append(data.WindowQuery(tid, start, float(duration)))
        sequence.append(rows)
    return sequence

PORTABLE_MIN_GB = 24   # C8：可移植模式下名单外整卡的容量下限（名单里最小的是 RTX 4090 的 24 GB）

def validate_target_device(record: dict) -> int:
    """核设备类别、物理GPU身份和MIG；容量下界用标称十进制GB，原始容量另记。

    这只是硬件身份门槛，不能替代完整训练步的实际峰值显存证明。
    0须显式Disabled；unknown/Enabled/MIG设备不放行，无CPU或小模型回退。
    """
    relaxed = environment.portable()   # 先解析开关：非法值在名单内的卡上也要报错（C8-fix1，Codex P2-1）
    name = record["name"]
    if name == "NVIDIA GeForce RTX 4090":
        capacity = 24
        if record["mig_mode"].lower() not in ("[n/a]", "n/a", "disabled", "not supported"):
            raise ValueError("4090 MIG/partition identity is not resolved")
    elif "RTX PRO 6000 Blackwell" in name:
        # 与一轮实际运行机一致（RTX PRO 6000 Blackwell 96GB）。
        capacity = 96
        if record["mig_mode"].lower() not in ("[n/a]", "n/a", "disabled", "not supported"):
            raise ValueError("RTX PRO 6000 MIG/partition identity is not resolved")
    elif is_v7() and any(label in name for label in ("H100", "H200", "H800", "A800", "L40S")):
        # v7：放开数据中心卡；容量按型号最小规格核（H100/H800/A800 80GB 版、H200 141GB、L40S 48GB）
        capacity = 141 if "H200" in name else 48 if "L40S" in name else 40 if ("A800" in name and "40GB" in name) else 80
        if record["mig_mode"].lower() not in ("[n/a]", "n/a", "disabled", "not supported"):
            raise ValueError("v7 data-center GPU must be a full card with MIG disabled")
    elif "A100" in name and any(label in name for label in ("40GB", "80GB")):
        capacity = 80 if "80GB" in name else 40
        if record["mig_mode"].lower() != "disabled":
            raise ValueError("F03 requires a full A100 with MIG explicitly Disabled")
    elif relaxed:
        # C8：可移植模式放行名单外的整卡（MIG 未开），容量按名单里最小的 24 GB 核；记下是名单外的卡
        capacity = PORTABLE_MIN_GB
        if record["mig_mode"].lower() not in ("[n/a]", "n/a", "disabled", "not supported"):
            raise ValueError("portable mode still requires a full GPU with MIG disabled")
        record["portable_unlisted_gpu"] = True
    else:
        raise ValueError("F03 target requires full RTX4090 or full A100; no smaller-device substitute"
                         f" (on another cluster set {environment.PORTABLE_ENV}=1 to accept any full GPU with >= {PORTABLE_MIN_GB} GB)")
    if (not record["uuid"].startswith("GPU-") or record["memory_total_bytes"] < capacity*10**9
        or record["smi_total_mib"]*1024**2 < capacity*10**9):
        raise ValueError("physical GPU identity/capacity does not match the full target")
    return capacity

def device_metadata(device: torch.device, output: Path) -> dict:
    """按Torch实际UUID匹配nvidia-smi，避免可见GPU重排时把别的卡当目标。"""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("real F03 checks require an explicit available CUDA target")
    executable = shutil.which("nvidia-smi")
    if executable is None:
        raise ValueError("nvidia-smi is required to verify GPU UUID/capacity/MIG")
    args = [executable, "--query-gpu=uuid,name,memory.total,memory.free,mig.mode.current,driver_version", "--format=csv,noheader,nounits"]
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    (output/"gpu-inventory-stdout.txt").write_text(result.stdout, encoding="utf-8")
    (output/"gpu-inventory-stderr.txt").write_text(result.stderr, encoding="utf-8")
    data.cache._write_json(output/"gpu-inventory-command.json", dict(argv=args, exit_code=result.returncode))
    if result.returncode:
        raise RuntimeError("nvidia-smi failed; original streams retained")
    props = torch.cuda.get_device_properties(device)
    uuid = "GPU-"+str(props.uuid).removeprefix("GPU-")
    rows = [[part.strip() for part in row] for row in csv.reader(result.stdout.splitlines())]
    matches = [row for row in rows if len(row) == 6 and row[0] == uuid]
    if len(matches) != 1:
        raise ValueError("CUDA UUID cannot be uniquely matched to a complete physical GPU")
    row = matches[0]
    free, total = torch.cuda.mem_get_info(device)
    record = dict(device=str(device), name=props.name, uuid=uuid, memory_total_bytes=props.total_memory,
        torch_free_bytes=free, torch_total_bytes=total, smi_name=row[1], smi_total_mib=float(row[2]),
        smi_free_mib=float(row[3]), mig_mode=row[4], driver_version=row[5],
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    if record["name"] != record["smi_name"]:
        raise ValueError("Torch/nvidia-smi target names disagree")
    record["nominal_capacity_gb"] = validate_target_device(record)
    return record

def tensor_stats(value: torch.Tensor) -> dict:
    """诊断只留标量/形状；复制到CPU后立即归约，不保留训练图或完整激活。"""
    cpu = value.detach().to("cpu")
    if not torch.isfinite(cpu).all():
        raise ValueError("nonfinite diagnostic tensor; stop without retry")
    numbers = cpu.double()
    return dict(shape=list(value.shape), dtype=str(value.dtype), device=str(value.device),
        requires_grad=value.requires_grad, has_grad_fn=value.grad_fn is not None,
        finite=True, mean=numbers.mean().item(), std=numbers.std(unbiased=False).item(),
        frobenius=numbers.square().sum().sqrt().item())

class TrainingObserver:
    """只用于独立诊断更新的可移除观察器；不改变返回值或增加backward次数。"""
    def __init__(self, model):
        """保存原方法引用；所有记录只含普通数值，不跨更新持有计算图。"""
        self.model = model
        self.original_query = model.prepare_query
        self.original_nonlinear = model.dynamics.nonlinear
        self.stack = ExitStack()
        self.queries, self.predictions, self.loss_routes = [], [], {}
        self.nonlinear_calls = 0
        self.first_nonlinear = None
        self.feedback_gradient = None

    def _query(self, raw, grid):
        """记录真实同次X/C/g/A/B及两偏置；第三次Phi的raw反馈用一次反传hook核对。"""
        q = self.original_query(raw, grid)
        self.queries.append(dict(raw=tensor_stats(raw), projected=tensor_stats(q.projected),
            coefficients=tensor_stats(q.initial_coefficients), context=tensor_stats(q.dynamics.pooled),
            eigenvalues_cpu=tensor_stats(q.spectrum.eigenvalues_cpu), basis=tensor_stats(q.spectrum.basis),
            A=tensor_stats(q.dynamics.coefficients.a_blocks), **self._action_terms(q.dynamics)))
        if len(self.queries) == 3 and raw.requires_grad:
            self.stack.callback(raw.register_hook(self._feedback).remove)
        return q

    @staticmethod
    def _action_terms(dynamics) -> dict:
        """B 和偏置按结构取：只记上下文里真有的张量，不对 None 求统计（LFCHECK，2026-12-19）。

        - 模态（modal）：B [B,K,64,m] + 谱/空间两个偏置。
        - token 模式现结构（be）：B 场 B(X_t) [B,N,64,m] + token 相对位置偏置。
        - token 模式整体流（lf / lf-drive）：B 每个积分步按当前状态 Y_t 重算，上下文里没有（b_field、b_matrix 都是 None），
          只记 token 偏置，B_field 记 None 表示“不在上下文”；lf-drive 另记模态动作驱动 β(λ) [B,K,d,m]。
        """
        if dynamics.token_bias is None:
            return dict(B=tensor_stats(dynamics.coefficients.b_matrix), spectral_bias=tensor_stats(dynamics.spectral_bias),
                        spatial_bias=tensor_stats(dynamics.spatial_bias))
        terms = dict(B_field=None if dynamics.b_field is None else tensor_stats(dynamics.b_field),
                     token_bias=tensor_stats(dynamics.token_bias))
        if dynamics.modal_drive is not None:
            terms["modal_drive"] = tensor_stats(dynamics.modal_drive)
        return terms

    def _feedback(self, gradient):
        """只读取联合backward产生的中间反馈梯度，不累计非叶.grad。"""
        self.feedback_gradient = tensor_stats(gradient)

    def _nonlinear(self, *args, **kwargs):
        """统计N的真实调用；仅第一次保存内容分数、两偏置、M_a和总残差标量。"""
        result = self.original_nonlinear(*args, **kwargs)
        self.nonlinear_calls += 1
        if self.first_nonlinear is None:
            self.first_nonlinear = {name: tensor_stats(value) for name, value in dict(
                content_score=result.content.scores, spectral_bias=result.spectral_scores,
                spatial_bias=result.spatial_scores, M_a=result.action_residual, N=result.nonlinear).items()}
        return result

    def _prediction(self, owner, inputs, output):
        """记录实际raw读出（五次Phi，残差读出时每次两次），不另跑预测，也不保存Tensor。"""
        self.predictions.append(tensor_stats(output))

    def _loss(self, name, original):
        """记录三项mean到总损失的真实梯度；不用额外图、retain_graph或分次反传。"""
        def wrapped(*args, **kwargs):
            """保留原损失对象，只增加不修改梯度的观察hook。"""
            result = original(*args, **kwargs)
            self.loss_routes[name] = dict(requires_grad=result.mean.requires_grad, backward_seen=False)
            if result.mean.requires_grad:
                def observe(gradient):
                    """返回None保留原梯度；只存标量，不累计非叶.grad。"""
                    self.loss_routes[name].update(backward_seen=True, gradient=tensor_stats(gradient))
                self.stack.callback(result.mean.register_hook(observe).remove)
            return result
        return wrapped

    def __enter__(self):
        """只在本次诊断作用域替换观察包装；离开后恢复原方法及全部hooks。"""
        self.stack.enter_context(patch.object(self.model, "prepare_query", self._query))
        self.stack.enter_context(patch.object(self.model.dynamics, "nonlinear", self._nonlinear))
        self.stack.callback(self.model.p_out.register_forward_hook(self._prediction).remove)
        for name, symbol in (("jepa", "jepa_distance"), ("space", "spatial_consistency_loss")):
            self.stack.enter_context(patch.object(training, symbol, self._loss(name, getattr(training, symbol))))
        # S28b：时间项经 losses.time_consistency 在 losses 模块里查名字，二等分、多段切分两种损失都在那里包
        from po_jepa import losses as po_losses
        for symbol in ("temporal_consistency_loss", "partition_consistency_loss"):
            self.stack.enter_context(patch.object(po_losses, symbol, self._loss("time", getattr(po_losses, symbol))))
        return self

    def __exit__(self, *error):
        """无论成功失败都移除观察器；不抑制原异常，不回滚模型或重试。"""
        return self.stack.__exit__(*error)

def readouts_per_phi(model) -> int:
    """v4 残差读出每次Phi调用P_out两次（P_out(ΨC_τ)与P_out(ΨC_0)），直接读出一次。"""
    return 2 if getattr(model, "readout", "direct") == "residual" else 1

def diagnostic_step(model, optimizer, batch, config) -> dict:
    """一次真实联合更新；诊断快照成本不计作正常更新耗时。"""
    before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    buffers = {name: b.detach().cpu().clone() for name, b in model.named_buffers()}
    with TrainingObserver(model) as observer:
        result = training.train_step(model, optimizer, batch, loss_config=config, completed_steps=0)
    # LFCHECK（2026-12-19）：Φ 次数和要见到的损失路线跟 train_step 走同一个判法（training.consistency_branches_needed）。
    # 现结构 po_jepa_full：时间支路 temporal 次（二等分 3，多段切分随 k 变）+ 空间 2 次，三项损失都反传，第三次 Φ 的 raw 反馈要见到；
    # 整体流结构（--structure lf / lf-drive）：λ_t = 0、时间损失不进目标，时间支路不算，只有长支 1 次 + 空间 2 次，
    # 没有时间项和组合支路的 raw 反馈，只核 jepa、space 两条路线。
    need_time, need_space = training.consistency_branches_needed(config)
    if not need_space or config.multires_weight > 0:
        raise ValueError("the preflight diagnostic expects po_jepa_full: the space branch on and no multires arm")
    calls = training.phi_calls_per_update(config, batch.duration, batch.sample_ids, 0)
    if len(observer.queries) != calls or len(observer.predictions) != calls*readouts_per_phi(model) or not observer.nonlinear_calls:
        raise ValueError("complete Phi/N routes of this update were not observed")
    routes = {"jepa", "space"} | ({"time"} if need_time else set())
    if set(observer.loss_routes) != routes or not all(v["backward_seen"] for v in observer.loss_routes.values()):
        raise ValueError("required loss gradient route missing")
    if need_time and observer.feedback_gradient is None:
        raise ValueError("required feedback gradient route missing")
    graph = model.spectrum.config
    fine = graph.max_modes if graph.fixed_modes else min(graph.max_modes, batch.raw_z.shape[1])
    coarse = graph.max_modes if graph.fixed_modes else min(graph.max_modes, batch.transfer.target.height*batch.transfer.target.width)
    if [q["basis"]["shape"][-1] for q in observer.queries] != [fine]*(calls-1)+[coarse]:
        raise ValueError("full fine/coarse spectral modes were not used")
    if any(q["basis"]["requires_grad"] or q["eigenvalues_cpu"]["requires_grad"] for q in observer.queries):
        raise ValueError("entire eig must remain stopped")
    parameters = {name: dict(gradient=tensor_stats(p.grad), update=tensor_stats(p.detach().cpu()-before[name]))
                  for name, p in model.named_parameters()}
    if any(b.requires_grad or b.grad is not None or not torch.equal(b.detach().cpu(), buffers[name])
           for name, b in model.named_buffers()):
        raise ValueError("fixed predictor buffers changed or acquired gradients")
    return dict(evidence_role=batch.provenance["evidence_role"], phi_calls=calls,
        query_records=observer.queries, raw_predictions=observer.predictions,
        raw_start=tensor_stats(batch.raw_z), raw_target=tensor_stats(batch.raw_target),
        first_nonlinear=observer.first_nonlinear, nonlinear_calls=observer.nonlinear_calls,
        feedback_gradient=observer.feedback_gradient, loss_routes=observer.loss_routes,
        parameters=parameters, fixed_buffers_unchanged=True, losses=result.loss_values,
        completed_updates=result.completed_steps, diagnostic_overhead_included=True,
        future_jepa_distance_mean=result.loss_values["jepa"], extra_backward_or_parameter_loss_decomposition=False)

def _memory(device) -> dict:
    """调用前须同步；allocated/reserved峰值都按本次更新重置后的统计报告。"""
    return dict(peak_allocated=torch.cuda.max_memory_allocated(device), peak_reserved=torch.cuda.max_memory_reserved(device),
                allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device))

def _parameter_identity(model) -> dict:
    """validation前后核参数/已有梯度原字节，避免把评价变成隐式更新或清零。"""
    def digest(value):
        """None和零梯度分开记录，内存字节只用于比较，不写参数文件。"""
        return None if value is None else hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return {name: dict(parameter=digest(p), gradient=digest(p.grad)) for name, p in model.named_parameters()}

def validation_cost(model, features, output, device, config) -> dict:
    """eval/no-grad下处理20×5×4=400窗口，只计既定future_jepa_distance和成本。"""
    queries = [data.WindowQuery(tid, start, duration) for tid in datasets.validation_ids()
               for start in (0, 5, 10, 15, 20) for duration in (1., 2., 4., 8.)] if not datasets.registered_context() \
        else data.validation_queries()   # CTX32：登记上下文数据集用它的验证窗口（每条两个登记起点），其余逐字不变
    modes = {module: module.training for module in model.modules()}
    identity = _parameter_identity(model)
    total, count = 0., 0
    (output/"validation").mkdir()
    torch.cuda.synchronize(device)
    start_time = time.perf_counter()
    try:
        model.eval()
        with torch.no_grad():
            for offset in range(0, len(queries), 4):
                rows = queries[offset:offset+4]
                windows = data.load_windows(features, rows, split="validation", device=str(device))
                for window in windows:
                    data._window_boundary(window, windows[0])
                metric = future_error(model, cat_observations([w.inputs.raw_z for w in windows]),
                    data.stack_controls([w.inputs.controls for w in windows]),
                    torch.cat([w.inputs.duration for w in windows]), windows[0].inputs.grid,
                    torch.cat([w.target.raw_z for w in windows]), loss_config=config)
                if metric.name != "future_jepa_distance" or not torch.isfinite(metric.values).all():
                    raise ValueError("invalid validation metric")
                values = metric.values.detach().cpu().double()
                total += values.sum().item()
                count += values.numel()
                data.cache._write_json(output/"validation"/f"{offset:04d}.json",
                    dict(queries=[asdict(q) for q in rows], values=values.tolist(), metric=metric.name))
    finally:
        for module, mode in modes.items():
            module.training = mode
    torch.cuda.synchronize(device)
    if count != len(queries) or _parameter_identity(model) != identity:
        raise ValueError("validation count or unchanged parameter/gradient contract failed")
    return dict(windows=count, batch=4, metric="future_jepa_distance", mean=total/count,
                seconds=time.perf_counter()-start_time, includes_loading_and_validation_logging=True,
                parameters_and_gradients_unchanged=True, modes_restored=True)


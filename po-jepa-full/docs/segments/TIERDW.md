# TIERDW：DINO-WM 参数匹配版接上规模档位

分支 `seg/TIERDW-dino-wm-tiers`，底座 `seg/V14-rotation` 81c071a（含 TIERB）。2026-12-20 Jerry 00:49 UTC 定：外部基线 JEPA-WM 和 DINO-WM 都做成和我们同档位的版本（同编码器、同数据、同参数档、同步数、同评测），进 Stage 1 必需档。JEPA-WM 的同档版 TIERB（PR #84/#87/#88）已经有了，本段只补 DINO-WM。

这段代码会影响正式实验数值（对照模型的结构和参数量），请按数学和实现正确性审。

## 口径

- **规则和 TIERB 的 A6 完全相同**：宽、头、层取同档 TF（`configs/train/scale.yaml` 的 transformer 块）；前馈隐层宽从 `configs/train/scale_baselines.yaml` 里本档三个预登记候选中选离同档完整 PO 参数最近的（平手取小），相对差必须 ≤ 1%（分母是本变体完整 PO 的可训练参数），否则报错。不读任何数据或效果指标。
- **每头维数 = 宽 / 头**（基础档 DINO_WM_SMALL 的 64 / 4 = 16 是同一条规则，`feature_spec(width=64, heads=4, depth=1, mlp_hidden=176) == DINO_WM_SMALL`）。要求整除。上游 DINO-WM 是 dim_head 64、16 头；我们跟同档 TF 的头数，所以注意力内宽 = 宽（自定，理由：和 TIERB 的“形状跟同档 TF”一致，只让前馈吸收参数差）。
- **DINO-WM 配方的其余部分和基础档逐项相同**：动作 Linear(2, 10) 拼到每个 patch 通道（token 维 = 宽 + 10；动作嵌入 10 维沿用基础档，自定不改回上游值）、固定 3 轴 sincos 位置、块因果、上下文 3 帧、4 帧片段、只做 teacher forcing（loss = L_tf / 2）、峰值学习率 5e-4、权重衰减 1e-7、no-prop。
- 基础规模不读配置文件，`dino_wm_small` 仍是 `ac_baseline.DINO_WM_SMALL`（227,486 参数），预登记逐键不变。

## 参数匹配（`python tools/scale_table.py --dino-wm [--formal]`，CPU 上实建模型计数）

| 档位 | 根 | PO 参数 | 宽×层（头） | 选中的前馈 | DINO-WM 参数 | 差 |
|---|---|---|---|---|---|---|
| 1m | be | 1,037,661 | 120×4（4） | 424 | 1,035,114 | 0.25% |
| 3m | be | 3,143,973 | 192×6（6） | 688 | 3,152,634 | 0.28% |
| 10m | be | 10,032,069 | 384×5（12） | 1496 | 10,023,414 | 0.09% |
| 30m | be | 30,459,525 | 576×7（18） | 2360 | 30,478,782 | 0.06% |
| 1m | lf+inv-nyq | 1,037,332 | 120×4（4） | 424 | 1,035,114 | 0.21% |
| 3m | lf+inv-nyq | 3,143,566 | 192×6（6） | 688 | 3,152,634 | 0.29% |
| 10m | lf+inv-nyq | 10,031,513 | 384×5（12） | 1496 | 10,023,414 | 0.08% |
| 30m | lf+inv-nyq | 30,455,802 | 576×7（18） | 2360 | 30,478,782 | 0.08% |

候选（三个 8 的倍数，围绕两个根的理想隐层宽 426 / 684 / 1498 / 2357）：1m [416, 424, 432]，3m [680, 688, 696]，10m [1488, 1496, 1504]，30m [2352, 2360, 2368]。每加 1 个隐层单元多 L·(2(宽+10)+1) 个参数，所以三个候选的最近者最多差约 0.4%。

JEPA-WM（TIERB）的候选和选法一个字没改，表和 TIERB.md 相同（3m：前馈 160，3,141,952，差 0.05%）。

## 改了什么

- `ac_baseline.feature_spec()`：DINO-WM 档位规格。
- `configs/train/scale_baselines.yaml`：schema_version 1 → 2，加 `dino_wm_small` 块。`comparison._scale_baselines_tier(tier, condition="jepa_wm_small")` 整份文件一起核（两个条件、四档都要齐、每档三个不同正整数），默认参数保持旧调用（WMS-b 的 `wms/arms.py` 用 `_scale_baselines_tier(tier)`）不变。
- `comparison.choose_wm(condition)`：TIERB 的 `choose_jepa_wm` 泛化；`choose_jepa_wm()`、新的 `choose_dino_wm()` 是它的两个入口。`ac_spec` 对两个条件都跟档位走；预登记的 `ac_parameters`、`ac_baselines`、`wm_parameter_match` 用档位规格，另多一个键 `dino_wm_scale`（base 时没有）。
- `checks.SCALE_BASELINE_CONDITIONS` 加 `dino_wm_small`（`TIER_ROOT_BASELINE_CONDITIONS` 随之包含）：现结构档位、Stage 1 正式根（lf + inv-nyq、inv-nyq-dg）都能建；基础规模、cnbal / 补空间本征值 / 学习率除数等 PO 专用开关下照旧拒绝。
- `run.py`：档位下的条件白名单和 tier_baseline 加 `dino_wm_small`，报错文字同步。
- `tools/scale_table.py --dino-wm [--formal]`。

## 用法（给任务表）

和 A6 同一个结果根、同一份预登记、同一套命令，只换条件名：

```
python run.py run <公共参数> <主结构开关> --structure lf --space-structure inv-nyq --scale 3m --condition dino_wm_small --seed 1703
python run.py transfer ... --scale 3m --condition dino_wm_small --test-variant <族> --training-run <该条的任务目录>
```

不读标定（AC 类不用 λ），不需要 calibrate-addon。`tools/make_v8_jobs.py` 仍不排 TC、WM（Stage 1 正式任务表另写）。

## 验证（CPU，云端 Python 3.12、torch 2.11.0+cpu）

- 新测试 `tests/test_tierdw_dino_wm_tiers.py`（35 项）：三个根四档放行、基础规模和 PO 专用开关拒绝、四档两根的选法（形状、手算参数数、最近候选、不碰随机状态、JEPA-WM 的选法不变）、基础档逐键不变、预登记和建模型一致（`_validate_registration`）、v7load 用档位规格且拒读基础档检查点、1m/3m 一步训练每个参数都动、8×8 前向、feature_spec 输入核对、配置文件核对、run.py 放行和拒绝、scale_table。
- 因有意改变口径而改的旧断言：`test_tierb_tier_baselines.py`（dino 现在在档位下放行；配置 schema 2）、`test_ms_rollout_sup_main_structure.py`（拒绝用例换成 vjepa2_ac）。都加了 TIERDW 注释。
- 相关测试 `test_tierdw_dino_wm_tiers.py`、`test_tierb_tier_baselines.py`、`test_ms_rollout_sup_main_structure.py`：106 项通过；另见下文其余相关文件。
- 故意改坏 15 处（`mutate.py` 在审核包里），只跑本段测试文件，15/15 被抓到：允许名单去掉 dino、每头维数写死 16、深度写死 1、动作嵌入改 20、选最远候选、dino 读 JEPA-WM 的候选、dino 用 AdaLN 规格、ac_spec 不跟档、预登记不覆盖 dino 参数、去掉 1% 检查、配置核对跳过 dino 块、run.py 两处白名单、配置候选改值、去掉整除检查。
- 没上 GPU 训练整条；目标设备冒烟和测速见下节。

## 目标设备冒烟和测速（vast.ai，2026-12-20）

RTX PRO 6000 Blackwell WS（97.9 GB），Python 3.12.3、torch 2.11.0+cu130；仓库 26ede04 加本段 src/configs 的补丁（和 4a508b9 的这些文件相同）。正式根 lf + inv-nyq，四档各建 dino_wm_small、jepa_wm_small，用真的 `ac_training.train_step` 在合成批（32 × 4 帧 × 256 token × 1408，和 v7 微批同形）上跑 5 步预热 + 40 步计时。全部有限，损失下降，参数数和 CPU 上算的一致。

| 档位 | DINO-WM 秒/步 | 2 万步纯计算 GPU 时 | 显存峰值 GB | JEPA-WM 秒/步 | 2 万步 GPU 时 | 显存峰值 GB |
|---|---|---|---|---|---|---|
| 1m | 0.039 | 0.22 | 3.1 | 0.083 | 0.46 | 6.3 |
| 3m | 0.078 | 0.43 | 6.0 | 0.110 | 0.61 | 7.0 |
| 10m | 0.131 | 0.73 | 10.4 | 0.139 | 0.77 | 10.9 |
| 30m | 0.288 | 1.60 | 20.2 | 0.285 | 1.58 | 21.5 |

只是纯计算，不含读特征、验证和评测；整条训练没跑（要先有编码数据和同根基础标定，留给 P7 端到端冒烟）。脚本和数据在项目文件夹 `cloud-runs/2026-12-20_tierdw-vast/`，花费约 0.3 美元，实例已销毁。

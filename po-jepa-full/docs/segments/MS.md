# MS1：正式任务表接主结构，有真值滚动对照在主结构下能建

分支 `seg/MS-formal-jobs-main-structure`，先基于 full-model 9a61a4c（Codex MS1 送审的是这一版 761774c），后 rebase 到 3a790b8（SPLIT PR #60、#65 合入后）：档位门和 SPLIT 的两个单项消融合并（`checks.require_scale_allowed` 放行 SCALE_CONDITIONS + SCALE_SPLIT_CONDITIONS + SCALE_ADDON_CONDITIONS），两个单项消融进 `TIER_ADDON_CONDITIONS`（用同档基础标定，补跑标定不标它们；档位下 check-addon 查两个单项消融和 rollout_sup）。起因是冗余审计（2026-12-13）发现的两个问题：

1. 正式训练任务表 `tools/make_v8_jobs.py` 生成的 `run.py` 命令一个结构开关都不带，跑出来是已经弃用的 v7.1 结构（二等分、K8、无限放大结构），和规模阶梯定下的主结构对不上；交给导师前必须改。
2. Jerry 2026-11-12 加的有真值滚动对照 `po_jepa_rollout_sup` 在主结构（BE）下建不出来：它要补跑标定的 λ_r，而补跑标定会建 TF、fixed_fourier，BE 下被拒绝（BE-fix1 时只是把它关掉了）。

这段代码会影响正式实验数值（训练结构、条件集合、λ_r 的标定），请按数学和实现正确性审。

## 改了什么

- **rollout_sup 进主结构**：`checks.BOUNDED_EXPANSION_ADDON_CONDITIONS`、`checks.SCALE_ADDON_CONDITIONS` 各放行 `po_jepa_rollout_sup`（单列元组，原来的 BE/SCALE 条件集合不变）；新增 `checks.condition_allowed(c)`。
- **补跑标定按变体选条件**：`addon/calibration.calibrated_conditions()` 在主结构变体（变体 dict 有 `bounded_expansion` 或 `scale`，两者都进标定文件名）下只返回 `po_jepa_rollout_sup`，其余变体仍是三项；`file_keys()` 跟着变；`load_addon_weights`、`require_addon_calibration`、`calibrate_addon` 都改用它们。默认变体的文件格式逐键不变。λ_r 的标定方法（梯度中位数比、ρ = 1）、读取时的核对（σ_z、ρ、λ_s 等于基础标定、v7 SHA、dyadic 切分键）都没改。
- **check-addon 只查能建的**：`check_addon` 用 `condition_allowed` 选补跑条件和参照；`initial_relations` 可只核子集。默认变体下 6 个条件都能建，行为逐位不变。
- **run.py 门**：BE 下不再拒绝 calibrate-addon/check-addon，条件另收 rollout_sup；档位下同理；`transfer` 也收 identity（和 run 一样不建模型）。
- **正式任务表**：`make_v8_jobs.py` 新增必填 `--scale 1m|3m|10m|30m`；每条 `run.py` 命令（calibrate、check、run、transfer、calibrate-addon、check-addon）都带 `MAIN_STRUCTURE_FLAGS + --scale <档>`，和规模阶梯 `make_small_validation_jobs.scale_flags(tier)` 逐字相同（测试核对）；结果根 `full-s<档>`、`pilot-s<档>`，不同档位不共用。档位下没有配法的条件（22.8 万参数匹配的 AC-small、DINO-WM、JEPA-WM，官方 AC，transformer_consistency、fixed_fourier、koopman）直接报错，不悄悄漏排；能排的见 `TIER_CONDITIONS`、`TIER_ADDON_CONDITIONS`。编码、探针等不读结构的工具不加开关；评测工具从 job.json 恢复变体，也不用加。

## 为什么 rollout_sup 的定义没有歧义（不用问 Jerry）

L_roll = mean_B mean |LN(Φ_{Π_k}(Z;u)) − LN(Z_target(T))|。BE + 画图部分下它的合成路径和 po_jepa_full 时间一致性（`losses.partition_predictions`）逐位相同；目标式等于 full 取 λ_t = 0 再加分段真值 β = λ_r。测试核了这两条（合成逐位相等，目标式相对误差 < 1e-12）。

## 要核的（请逐条给结论）

1. 主结构变体下补跑标定只标 rollout_sup：λ_r 的模型（`_jepa_only` 建 po_jepa_no_consistency）和同档 full 同一结构、同一切分？标定文件名跟变体走，不会读到旧结构的 λ？
2. 默认变体（以及 S28b/C3/STAB/INV 等不带 BE 的变体）下标定、读取、check-addon 逐位不变？
3. `main_structure_variant` 只看 `bounded_expansion`、`scale` 两个键对吗？有没有进文件名但条件集合不同的开关被漏掉？
4. rollout_sup 在档位下：初始权重和同档 po_jepa_full 相同；λ_s 取同档基础标定；宽度跟档位？
5. 任务表：每条 run.py 行的开关和阶梯逐字相同；pilot/full、不同档位的结果根不会互相覆盖；不能排的条件确实报错。
6. run.py 门：放开 calibrate-addon/check-addon 后，BE 下还有没有能建出 TF 或旧结构条件的路径？

## 已做的验证（CPU，云端 Python 3.12、torch 2.11.0+cpu）

- 新测试 `tests/test_ms_rollout_sup_main_structure.py` 25 项、`tests/test_ms_formal_jobs.py` 31 项。
- 改了 9 个旧任务表测试（注入 `--scale 1m`，条件数 8→4、补跑 6→1，结果根加档位后缀，WM 基线改为核档位下报错）和 BE、SCALE 测试里"主结构下拒绝 rollout_sup"的旧断言。
- 18 个相关测试文件整体通过；故意改坏 16 处（两个放行元组、档位门、主结构判定、条件选择、文件键、标定循环、check-addon 选择和初始核对、run.py 两处门、任务表开关、BE 写法、rds、未配条件检查、结果根），16/16 被抓到。
- 没上 GPU，没有试跑。

## 已知没做的（不用报）

- 档位下 AC-small、DINO-WM、JEPA-WM 的放大版本（按 Jerry 12-05 的公平比较标准需要，待定）；官方 AC 怎么比。
- 正式任务的步数仍是 10000（阶梯是 20000）；10m/30m 的学习率除数没接；DROID 的 PO 条件也没接主结构。

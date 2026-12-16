# TIERB：TF 加一致性（A4）和参数匹配 JEPA-WM（A6）接上规模档位

分支 `seg/TIERB-tier-baselines`，基于 full-model 4686718（PR #82 合入后）。Stage 1 方案 `unified-plan/stage-plan/2026-12-15_stage1-2-plan-and-compute-request.md` §4 的代码段 P4（A4）和 P6（A6）合在一起做：两个对照都要放进 Stage 1 正式根（`--structure lf --space-structure inv-nyq` 加 `--scale 1m|3m|10m|30m`），以前在这个根里会被 LF/SSTR 门拒绝，档位门也不收。

这段代码会影响正式实验数值（对照的目标式、λ 的标定、对照模型的参数量），请按数学和实现正确性审。

## 口径（Jerry 定的，不用再问）

- **A4 = TF 加时间、空间两项一致性**（Jerry 2026-12-16 11:36 UTC 决策卡）：L = L_JEPA + λ_t·L_time + λ_s·L_space。时间项走 `losses.time_consistency(generic=True)`，切分同协议（dyadic，同一串 k）；空间项用和 LF 同一个尺度不变形式（协议带 inv 时 `space_consistency_form="invariant"`，ε_inv 的尺度由真实未来定，和 PO-JEPA 同一个 `training._spatial_reference`）。λ_t、λ_s 在 TF 上按 ρ = 1 各自标定（`calibrate-addon`，梯度中位数比，方法没改）。
- 整体流结构的协议写 `time_consistency="structure"`、基础标定 λ_t = 0（PO 的时间一致性由结构保证）。TF 没有这个结构，所以 `conditions.tf_consistency_loss` 把 TC 的损失配置改回 `time_consistency="loss"`，λ_t 用补跑标定的值；其余字段照协议。协议本来就是 `loss` 时原样返回，以前的变体逐位不变。
- **A6 = JEPA-WM（AdaLN 配方）按档位放大到和同档完整 PO 参数量匹配**：宽、头、层取同档 TF（`configs/train/scale.yaml`），MLP hidden 从 `configs/train/scale_baselines.yaml` 每档三个预登记候选里选离 PO 参数最近的（平手取小），要求相对差 ≤ 1%（分母是本变体完整 PO 的可训练参数），不满足直接报错。训练配方（4 帧片段、teacher forcing + 2 步滚动、lr 5e-4、wd 1e-7）不变。基础规模的 22.8 万参数配置、预登记逐键不变。

## 改了什么

- **放行**（`checks.py`）：新增 `SCALE_BASELINE_CONDITIONS = (transformer_consistency, jepa_wm_small)`、`TIER_ROOT_BASELINE_CONDITIONS`（再加 matched_transformer）、`tier_root_baselines()`。档位门、BE 档位例外收这两个；LF 门和 SSTR 门在档位根下另收 TF、TC、WM 和 identity。补跑标定、check-addon 只在显式传 `addon_command=True` 时不被 LF/SSTR 拒绝；equal-step 不传，照旧拒绝。基础规模、cnbal、perp1、学习率除数等开关下照旧拒绝。
- **补跑标定**（`addon/calibration.py`、`calibrate.py`）：主结构变体下 `calibrated_conditions()` = (TC, rollout_sup) 里 `condition_allowed` 的那些：BE 基础规模只有 rollout_sup，现结构档位 (TC, rollout_sup)，LF/SSTR 档位根只有 TC。TC 标定时的“只训 JEPA”模型是 matched_transformer。修了一个顺带的 bug：dyadic 切分下 payload 没有 rollout_sup 时写 `rollout_partition` 会 KeyError。
- **TC 训练和梯度范数**（`conditions.py`、`calibration.generic_gradient_norms`）：空间预测传 `training._spatial_reference(batch, loss_config)`。`generic_consistency.spatial_predictions` 收 `raw_target`，粗支输入改经 `losses.coarse_input`，`losses.spatial_reference_energy` 从 `losses.spatial_predictions` 抽出来两边共用（PO 侧逐位不变，有测试）。
- **JEPA-WM 档位规格**：`comparison.choose_jepa_wm()`、`comparison.ac_spec(condition)`；`ac_baseline.adaln_spec()`、`describe(condition, spec)`；`ac_training.build`、`addon/v7load` 改用 `ac_spec`。档位下预登记的 `parameter_counts["jepa_wm_small"]`、`ac_baselines` 用档位规格，另多一个键 `jepa_wm_scale`（选择过程、候选、配置文件 SHA）。
- **run.py**：档位下条件表收 TC、WM；LF/SSTR 门在档位下放行 calibrate-addon、check-addon，run/transfer 等收 TF、TC、WM、identity；equal-step 仍拒绝。
- `tools/scale_table.py --jepa-wm [--formal]` 打印下表；默认输出不变。
- **只记录的 share_combined**（方案线程 2026-12-16 要的，Stage 1 相对判法预登记 v1.0 §4.3“A4 另报”，不进判定、不改训练）：share_combined = ‖a_t·g_t + a_s·g_s‖/‖g_jepa‖，a_k = λ_k·w(s)，和 share 同一次求导、同一批、同一套参数、同一个预热系数；另记 cosine_time_space。记在三处：测量步 `updates/NNNN.json` 的 `consistency_gradient.share_combined`（TC 经 `calibration.generic_gradients` 交回的两项梯度，PO 类经 `monitors.consistency_record` 已有的梯度，`monitors.combined_consistency` 逐参数 float64 合成）；`report.json` 的 `training_monitors.consistency.median_share_combined`（预热后中位数，同一批测量点）；`calibration-transformer_consistency.json` 的 `share_combined`（标定那几批在标定出的 λ、w = 1 下逐批算的中位数，用 `grad_time_space_dot` 按 Gram 展开）。LF 下 A1 的值就是 share.space；rollout_sup、koopman 等不记这个键，汇总为 None。

## 参数匹配（`python tools/scale_table.py --jepa-wm`，CPU 上实建模型计数）

| 档位 | 根 | PO 参数 | 选中的 hidden | WM 参数 | 差 |
|---|---|---|---|---|---|
| 1m | be | 1,037,661 | 120 | 1,038,928 | 0.12% |
| 3m | be | 3,143,973 | 160 | 3,141,952 | 0.06% |
| 10m | be | 10,032,069 | 400 | 10,024,656 | 0.07% |
| 30m | be | 30,459,525 | 688 | 30,464,528 | 0.02% |
| 1m | lf+inv-nyq | 1,037,332 | 120 | 1,038,928 | 0.15% |
| 3m | lf+inv-nyq | 3,143,566 | 160 | 3,141,952 | 0.05% |
| 10m | lf+inv-nyq | 10,031,513 | 400 | 10,024,656 | 0.07% |
| 30m | lf+inv-nyq | 30,455,802 | 688 | 30,464,528 | 0.03% |

WM 形状（宽×层，头）：1m 120×4（4），3m 192×6（6），10m 384×5（12），30m 576×7（18）。

## 要核的（请逐条给结论）

1. A4 的目标式：TC 在 LF 根里时间项确实进目标（time_consistency=loss，λ_t 来自补跑标定而不是基础标定的 0），空间项和 PO 同一个尺度不变形式、同一个参考能量；标定时三项梯度范数用的前向和训练一致。
2. 在不带 inv 的变体（以前的 TC）下，训练、标定、梯度范数逐位不变？`generic_consistency.spatial_predictions` 不给 raw_target、TF 没有 dg 时逐位不变？
3. TF 在 inv-nyq-dg 根（A7）里经 `coarse_input` 带 dg 的块内矩读入，和 SSTR2 多分辨率臂的约定一致；这是不是对照应有的口径？
4. JEPA-WM 选法：候选预登记在配置文件里、选法确定、计数不动全局随机状态；预登记和实际构建一致（`_validate_registration`）；基础规模逐键不变。
5. 放行面：档位根放开后，还有没有路径能在 LF/SSTR 根里建出不该建的条件（rollout_sup、单项消融、painter_only、其他 WM），或者让 equal-step 通过？
6. 现结构档位下补跑标定多标了 TC：MS 的 rollout_sup 标定、读取有没有被影响？
7. share_combined 只记录：确认不改训练数值；PO 类在 painter stop 时按原始目标梯度算（和 share 同口径）对吗？

## 已做的验证（CPU，云端 Python 3.12、torch 2.11.0+cpu）

- 新测试 `tests/test_tierb_tier_baselines.py`（放行和拒绝、标定集合、TC 构建和损失、尺度不变项手算、正式根一步训练、梯度范数、check-addon、四档两根的 WM 匹配、预登记、WM 1m/3m 训练一步、配置文件校验、run.py）。
- 更新 6 个旧测试文件里因有意改变口径而失败的断言（MS、MS 任务表、SSTR、SSTR2、SCALE、SPLIT），都加了 TIERB 注释，保持原测试的意图。
- share_combined：TC 记录和拼成长向量的独立算法一致（相对 1e-10），记录前后参数、`.grad`、随机数状态不变；两步 TC 训练中间量不量，参数和 AdamW 状态逐位相同；LF 下 A1 的值等于 share.space；汇总中位数和缺键时为 None。只记录、不影响数值，按约定不做故意改坏。
- 故意改坏 16 处（脚本见 Codex 审核包的 `mutate.py`），每处只跑 `tests/test_tierb_tier_baselines.py`，16/16 被抓到：

| 编号 | 改坏的地方 | 结果 | 第一个抓到的测试 |
|---|---|---|---|
| M01 | 档位放行元组去掉 jepa_wm_small | 抓到 | `test_formal_tier_root_takes_the_baselines_and_identity[None]` |
| M02 | tier_root_baselines 恒假 | 抓到 | `test_formal_tier_root_takes_the_baselines_and_identity[inv-nyq]` |
| M03 | SSTR 门：equal-step 也放行（去掉 addon_command） | 抓到 | `test_space_structure_root_without_lifted_flow_also_takes_them` |
| M04 | LF 门：条件例外只收 identity | 抓到 | `test_formal_tier_root_takes_the_baselines_and_identity[inv-nyq]` |
| M05 | 标定集合不按 condition_allowed 过滤 | 抓到 | `test_calibrated_conditions_per_variant` |
| M06 | tf_consistency_loss 原样返回（LF 根里 TC 时间项不进目标） | 抓到 | `test_generic_spatial_predictions_with_raw_target` |
| M07 | TC 训练步不传尺度不变项参考 | 抓到 | `test_one_tf_consistency_training_step_in_the_formal_root` |
| M08 | generic 参考能量用起点代替真实未来 | 抓到 | `test_generic_spatial_predictions_with_raw_target` |
| M09 | 梯度范数不传尺度不变项参考 | 抓到 | `test_tf_gradient_norms_for_the_calibration` |
| M10 | JEPA-WM 选差最大的候选 | 抓到 | `test_jepa_wm_matches_each_tier[current-3m]` |
| M11 | 不检查 1% 匹配 | 抓到 | `test_scale_baselines_config_is_checked` |
| M12 | ac_spec 不跟档位 | 抓到 | `test_jepa_wm_matches_each_tier[current-1m]` |
| M13 | 预登记不覆盖 WM 参数数 | 抓到 | `test_tier_preregistration_and_build_agree` |
| M14 | adaln_spec 不核 hidden 复现 | 抓到 | `test_adaln_spec_checks_the_hidden_width` |
| M15 | run.py 档位基线不收 jepa_wm_small | 抓到 | `test_run_py_takes_the_tier_baselines` |
| M16 | 补跑标定 TC 的只训 JEPA 模型不改时间一致性 | 抓到 | `test_jepa_only_model_for_the_tf_calibration` |

- 全量回归（合入前一次，153 个测试文件分 4 批、每批 4 个进程）：5351 通过，5 个失败都和本段无关且是已知的：`test_delivery` 4 个要 CUDA 13.0（云端没有 GPU），`test_leval_ladder_eval::test_cross_version_reads_a_ladder_painter_job` 并行时内存被杀，单独复跑通过（874 秒）。
- 没上 GPU，没有试跑。

## 已知没做的（不用报）

- `tools/make_v8_jobs.py` 还不排 TC、WM（Stage 1 正式任务表另写）。
- jepa-wms 三个环境的动作维度改动（action_dim=10）会改变 WM 参数，届时 `choose_jepa_wm` 按新规格重选，仍要 ≤ 1%。

## TIERB-fix1（2026-12-16，合入后当天）：正式根里 A4 的 calibrate-addon 被基础标定核对拒绝

线程“适配 Stage 1 动作检查工具”在 full-model 8f5004d 上复现：正式根（`--structure lf --space-structure inv-nyq`）里 `run.py calibrate` 写的基础标定 `time_weight = 0.0`（时间一致性由结构保证），而 `calibrate-addon --base-calibration local` 的 `addon/calibrate.require_local_calibration` 要求三个数都是有限正数，报“time_weight 必须是有限正数，现在是 0.0”，A4 的标定行一上来就失败。TIERB 的测试把 `require_base_calibration` 整个打桩了，所以没测到。

- 修：整体流结构的根（变体里有 `structure`）要求 `time_weight` 恰好是 0（和 `checks.load_protocol` 的要求一致，读到正数说明文件不是按这个结构标的）；σ_z、λ_s 照旧要有限正数；其余变体不变。
- 测试：`test_calibrate_addon_writes_the_tf_entry_in_the_formal_root` 改用真的核对；新增 `test_local_base_calibration_time_weight_follows_the_structure`、`test_calibrate_addon_end_to_end_in_the_formal_root`（正式根 1m 档整条 calibrate-addon：真的基础标定核对、只训 JEPA 的 TF、三项梯度范数、λ、写文件、读回、建 TC；只把预训练步数和批数调小、训练批换成合成批）。三项在没修的代码上都失败，修后通过。
- 请 Codex 一并看：LF 根里还有没有别处假定基础标定的 λ_t 是正数（check-addon、TC 的 run/resume、汇总）。

## Codex 审核 TIERB1-r2（2026-12-16）和 TIERB-fix2

Codex 审的是 `git diff 4686718 f7bb5ca`（TIERB 加 fix1），报告在 Jerry 电脑 `codex-review/2026-12-16_TIERB1-r2.md`。第一次用的编号 TIERB1 没跑起来（审核包从浅克隆打出，解不开），重打完整包后换编号重跑。

结论：1 项 P1，已核实属实并修掉；其余 8 条重点静态核对通过。

- A4 目标式、λ 的标定和训练用同一套配置、空间项的参考能量用真实未来：通过。
- 旧变体的算术路径不变：静态通过。
- dg 根下 TF 的粗输入带块内矩：通过。
- A6 的选法和四档参数量（1,038,928 / 3,141,952 / 10,024,656 / 30,464,528，Codex 按 AdaLN 各层的尺寸另算了一遍，和上面的表一致）：通过。
- 放行面（408 次门禁判定、18 个 run.py 用例）：没有被意外扩大，equal-step 照旧拒绝。
- 旧版本的补跑标定文件被明确拒读，不会按新格式误读：通过。
- share_combined 只进记录，不进总损失和优化器：通过。
- fix1 的判据，以及正式根里 A4 整条流程没有别处假定基础标定的 λ_t 是正数：通过。

证据边界：Codex 那边的 Python 是 3.15，没有 torch、pytest，所以它没跑张量测试，以上是读代码加标准库探针的结论。张量数值、逐位不变、训练一步这些，依据仍是上面“验证”一节在云端跑的测试；GPU 上没验过。故意改坏的脚本 `mutate.py` 在审核包里，不在仓库里。

### P1：补跑标定文件的条件集合跟着 SEG 变

- 现象：现结构的规模档位（例如 `--scale 3m`）不开 SEG 时 `calibrate-addon` 标出 `transformer_consistency`、`po_jepa_rollout_sup` 两项。`transformer_consistency --segment-truth 1` 是放行的组合，SEG 不进标定文件名，读的是同一个文件；但 SEG 拒绝 rollout_sup，`calibrated_conditions()` 按完整变体挑条件，于是读取器要求这个文件只有 TC 一项，正常的两项文件被拒读。SEG 下又不许重标，所以这条路径走不通。
- 这是 TIERB 引入的：以前主结构变体下条件集合是写死的 rollout_sup 一项，TIERB 改成按 `condition_allowed` 挑。
- 影响面：只有现结构档位上 TC 加 SEG。正式方法的根（整体流结构）和 SEG 互斥，不受影响；A6 不读补跑标定，不受影响。
- 修：条件集合改按“标定身份”定。`checks.CALIBRATION_REUSE_KEYS` 列出变体 dict 里不进标定文件名的键（G14 缩放、SEG、METHOD 开关一二、学习率除数、λ 取另一档、多分辨率对照臂）；`checks.calibration_identity()` 块里 `v7_variant()` 去掉这些键；`calibrated_conditions()` 用 `checks.calibration_identity_allows`。同一个文件名现在对应同一组条件。某个条件在当前完整变体下能不能建、某个命令能不能跑，仍由 `require_variant_allowed` 按完整变体判断，没有放宽。顶层键仍要求恰好相等。
- 顺带：主结构变体下顶层键不符的报错加了一句指引（旧版本标的文件改名留作记录，再重跑 `calibrate-addon`）。
- 测试（`tests/test_tierb_tier_baselines.py` 新增 5 项）：
  - `test_segment_truth_reads_the_file_calibrated_without_it`（β 取 1、0.5）：不开 SEG 的两项文件，开 SEG 后 TC 读同一份并建出模型；rollout_sup 在 SEG 下照旧不能建，SEG 下照旧不许重标。把修法改回去，这项失败。
  - `test_calibration_reuse_keys_are_the_switches_outside_the_file_name`：16 个开关逐个打开，表里的 8 个不改文件名后缀，表外的 8 个（再加动作搬运）改。
  - `test_calibration_identity_restores_itself`：嵌套、出错退出后恢复；环境变量的非法值照样报错。
  - `test_formal_root_file_is_unchanged_by_the_identity_rule`：正式根仍只有 TC 一项。
- 验证：相关 7 个测试文件 249 项通过，另跑了碰到 SEG、G14 缩放、METHOD、学习率除数、CNORM、多分辨率臂、互逆读出的 9 个测试文件，309 项通过。按约定修 Codex 意见不做故意改坏、不重跑全量回归。


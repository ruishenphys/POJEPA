# LEVAL：阶梯只评测的补充口径（动作取反、canonical 对照、参照预测器、跨版本读档位任务）

2026-12-05 · 任务单 `task-sheets/2026-12-05_ladder-eval-only_for-GPU.md` §4、`unified-plan/audit/2026-12-05_headroom-analysis.md` · 底座 full-model c78e7c9 · 分支 `seg/LEVAL-ladder-eval-extras`

不改任何已有口径：`MODES`、`ALTERNATIVES`、`*_KEYS` 原样保留（state_baseline 照旧用它们）；新模式只加在 `CHECK_MODES` / `READ_MODES` 上。

## 1. action_check 的 `negate`

| 项 | 定义 |
|---|---|
| 动作 | 物理动作 a = u·scale + offset 取反：a' = −a，再换回 u' = (a' − offset)/scale；源 id `negated-action` |
| 物理界 | a' 必须在控制规格的界内，否则 `ValueError`；允许 float32 舍入 `negate_roundoff`（8 个 float32 ε ×（最大 |界| + |offset|）），在这个舍入内的值放到 `validate_action_segments` 的变换后界上（Codex LEVAL1 P2：界上的命令经 float32 编码再取反会越过对面的界几个 ulp）；`truth` 子命令对整张表先查，任一窗口越界就 `SystemExit`，报条数和最大越界量，不写文件；报告记 `negate_bounds` |
| 真值 | 用同一 RK4 仿真器把窗口动作换成 −a 积到窗口终点（`counterfactual_end(..., window_values=-own)`） |
| 分段 | 和 real/swap/zero 一样走主路径（T/2 切开再拼接） |
| 旧真值文件 | 缺 negate 的真值文件被拒，提示重跑 `truth` |

## 2. action_check 的 `canonical`（AUDIT1 #1）

模型读窗口自己的分段（`window.inputs.controls`，训练喂法）；`main` 是 T/2 切开再拼接的主路径。报告给 `relative_shift:canonical`、`gain_delta:canonical = gain:canonical − gain:main`、`gain_delta_se:canonical`（按轨迹聚类的标准误，逐窗口量 (err_main − err_canon)/identity 均值）以及各键的分段数。`relative_shift:canonical` 是 canonical 对 real 的偏移，隔离两种喂法的增益差要读 `gain_delta:canonical`；标准误把 identity 均值当固定量，是同批窗口上的配对描述，不是总体增益比的置信误差。跨版本测试里 PO-JEPA 的 canonical − main 逐窗口在 1e-6 以内（实测为 0）：两种喂法都只调用一次完整模型，多出的 T/2 边界落在 0.25 的积分步端点上，步序列不变；这不是完整 Φ（含查询重建和画图部分）的半群性。别的步长、非二进制端点或别的设备上可能有舍入级差异，不能当成对分段敏感；Transformer 可以不为 0。

## 3. 参照预测器 `tools/reference_predictors.py`

定义见 `src/po_jepa/runtime/reference_predictors.py` 文件头（rc_r1.py 的 mean_frame、dmd_noact_r64/256、dmdS_r64/256 搬到正式窗口、网格 16/12/8 和 `jepa_distance` 上）。`fit` 只用训练轨迹；`evaluate` 覆盖 `evaluation.build_index` 的全部单点查询，`--identity-job` 与 identity 评测行核对到 1e-6；`action-check` 每行写一份 action_check 格式的报告（条件 `reference:<行名>`，job_dir/seed/updates/best 为 null），供 MT 主表并列。网格 12/8 的参照在转移后的训练帧上重拟合，是“线性动力学拟合在该网格能达到什么”的参照，不是外推泛化测试。`--identity-job` 核对不过时命令以非零退出（报告照写）。

## 4. 跨版本

`tests/test_leval_ladder_eval.py::test_cross_version_reads_a_ladder_painter_job`：git archive 95ccb7c，在子进程里用旧代码写一个 `~paint` 档位 1m 任务，新代码 `--cross-version` 读它，主评测 80/80 窗口一致（OK 行；测试要求最大差 ≤ 1e-6，两次实跑是 0 和 1.1e-8，两个进程、两份代码，不保证逐位）。**读梯子任务前必须把梯子 clone 里的 `configs/calibration/<场景>-2000-u20000~dyadic~K16c~invb~be~paint~s<档>.yaml` 复制到新 clone**，否则标定核对不过。

## 5. 验证

新测试 15 项（含跨版本，约 17 分钟）、test_act_action_check、test_act_state_baseline 全过；故意改坏 15 处 15/15 被测出（取反符号、offset 符号、真值仿真、canonical 走主路径、增益差符号、取反不汇总、反事实起点、均值帧范围、dmdS 不标准化、展开重复首个动作、LN 在转移前、目标换成起点帧、周期动作取段号、矩阵缺 T=12、canonical 偏移取 main）。

## 6. Codex LEVAL1（04699b3）

需修改，1 P1、1 P2、1 P3，均已改：参照预测器 rollout 全在 map buffer 的设备上（加 GPU 对 CPU 测试，无 GPU 时跳过）；negate 允许 float32 舍入并放到变换后的界上（界上命令经 float32 编码再取反的情形，加测试）；跨版本测试的复现断言收紧到 1e-6（实跑出现过 1.1e-8，逐位不成立）、canonical 与 main 逐窗口差 ≤ 1e-6。另：identity 核对不过时 `evaluate` 非零退出；参照行说明改为“线性动力学拟合”。修复未再送审。

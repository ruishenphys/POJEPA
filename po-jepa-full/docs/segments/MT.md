# MT 主结果表：物理量指标并列、参照行

2026-12-05。分支 `seg/MT-main-table-physics`，开在 `full-model` `c78e7c9` 上。只加评测和出表，不改模型、训练和主评测；`runtime/data.py::consumer_sources()` 和 `comparison.consumer_sources()` 里的文件一个没动，训练来源的哈希不变。

## 1. 为什么

Jerry 2026-12-05 在线程“判断模型还有多少进步空间”的决策卡上选了“照建议改”（项目文件 `unified-plan/audit/2026-12-05_headroom-analysis.md` §4 留给 Jerry 定的第 5 条）：物理量指标升为并列主指标，主表加平均画面、线性外推两行参照。理由：VdP 上不训练、不看动作的线性外推（秩 256）的主指标是 43.0 / 47.7 / 49.0 / 48.4%，高于原型规模的全部训练模型；平均画面在 T = 8 有 30.5%。主指标分不出“会预测”和“画糊”，要有参照行和一个看物理量的指标并排。

## 2. 改了什么

1. `src/po_jepa/runtime/action_check.py`：多一个键 `readout:main` = ‖R(P_main) − y_real‖，P_main 是主评测那次调用的预测（窗口自己的分段，`error:main` 就是它的 future_jepa_distance）；汇总多 `readout_mean:main`、`readout_rms:main`。原来的 `readout:real` 是公共分段上的预测（换动作检查用），对 Transformer 这种读分段的模型和主评测的预测不是同一个，`relative_shift:main` 就是两者的差。只加不改，其余键逐位不变。
2. `src/po_jepa/runtime/state_baseline.py`：跟着补 `readout:main`（这个参考预测器没有分段，main 就是 real）。
3. `tools/main_table.py`（新）：读 `action_check.py run` 的测试集报告和参照预测器的同格式报告，出 `MAIN_TABLE.md` 和 `main_table.json`。定义在文件头，要点：
   - 主指标：gain_T = 1 − mean d(P_main, z*) / mean d(z, z*)，T = 1、2、4、8，四个取平均（运行手册 §1b 的分数）。
   - 物理量指标：e_T = mean ‖R(P_main) − y‖（场景单位：VdP、DW 是像素）；物理量增益 pgain_T = 1 − e_T / c_T，c_T = mean ‖R(z) − y‖，即“不动”这一行经同一个探针读出的误差，四个取平均。
   - 探针读真实未来帧：mean ‖R(z*) − y‖ 和它的物理量增益。它是参照，不是下界，物理量增益也不是上界（见 §6 第 3 条）。
   - 参照行：`reference:identity`（不动）、`reference:mean_frame`（平均画面）、`reference:dmd_noact_r<秩>`、`reference:dmdS_r<秩>`（线性外推，行名沿用 `rc_r1.py`）。这些报告由“补阶梯评测缺的三项功能”线程（段名 LEVAL）的 `tools/reference_predictors.py` 写，本段只读。没有 `reference:identity` 时物理量增益不算，表里写明。
   - 同一数据集的输入必须同一个真值文件、同一个探针、同一批窗口（逐窗口核 identity 距离到绝对 1e-6、探针读真实未来帧的误差到 1e-9 × max(1, |值|)（小于 1 时是绝对 1e-9）），否则拒绝；测试集以外、`--limit` 试跑、没带探针的报告拒绝。`evaluation_check` 不一致或缺失的行标 ⚠。2026-12-05 以前的报告没有 `readout:main`，退回 `readout:real` 并在行上标“读出来自 real”。
   - 同一 (条件, 变体, 步数) 的多个种子合成一行，主指标的种子间 SD 并列，逐种子数在 JSON。

## 3. 我自己定的（Jerry 只定了“加”，没定细节）

- 物理量增益的分母用“不动”经同一探针读出的误差，不用真值位移 ‖y_real − y_start‖：两边都过同一个探针，0 的含义和主指标相同（不比不动好）。
- 物理量指标读主评测那次预测（`readout:main`），不读换动作检查的公共分段预测。
- 线性外推的秩和带不带动作由 LEVAL 的参照工具出哪几行决定，表里有几行列几行。

## 4. 验证

CPU，Python 3.12、torch 2.11.0+cpu。
- `tests/test_main_table.py` 5 项：手算的分数和分母、多种子合并、`readout:main` 优先于 `readout:real`、12 种拒绝情形、⚠ 标记；一项端到端：在假编码器 van_der_pol:40 缓存上真跑 `action_check.py run`，再用复制起点帧的预测器按同一格式出 `reference:identity`，核物理量分母等于 numpy 算的 ‖R(z) − y‖ 平均。
- `tests/test_act_action_check.py`、`tests/test_act_state_baseline.py` 补 `readout:main` 的手算核对（一个按分段数平移探针通道的预测器，main 和 real 的读出不同）。
- 故意改坏 15 处（`action_check.py` 2 处、`main_table.py` 13 处），15 处都被测出（第一轮有 1 处没测出：合成报告里 error:real 和 error:main 相同，已把它们改成不同再重跑这一处）。

## 5. 没做的、站不住的

- 没在真实缓存和检查点上跑过。阶梯 Part A 的 action_check 是 95ccb7c 上的代码，报告没有 `readout:main`，进表时会退回 `readout:real` 并标出来；要主评测那次预测的读出，得在 Part B 的新克隆上重跑 action_check。
- 物理量指标是一个线性探针读预测特征的结果，预测离开真实特征分布时探针没验证过（`action_check.READOUT_NOTE`）。它是读数，不是对内部状态的测量。
- 参照行的数要等 LEVAL 合入、在正式缓存上跑出来才有。

## 6. Codex MT1（2026-12-05，需修改：1 P1、2 P2、2 P3，全部核实属实，已改，分支 `seg/MT-fix1`）

1. P1 同一种子的两份报告（例如原件和换了路径的归档副本）会被当成两个种子，改变均值和种子数。改：同一行（条件、变体、步数）里种子重复就拒绝并列出文件；参照行没有种子，同名参照只能一份。
2. P2 来源只核“各输入相等”，全缺也能过；探针没要求训练集。改：真值文件 SHA、探针权重 SHA、probe.json SHA 必须是 64 位十六进制，探针 split 必须是 train，否则拒绝。
3. P2 “探针下限”的说法不成立：预测特征可以抵消探针自身的偏差，读出误差比读真实未来帧还小（反例 R(x)=2x，z*=1，y=0，P=0）。改：改叫“探针读真实未来帧（参照，不是下界）”，文件头、表头说明和本文都删掉了“不应低于它”“是上界”的说法；JSON 键名 probe_floor 保留。
4. P3 floor 容差实际是混合的（小于 1 时绝对 1e-9）：照实写进文件头和本文，实现不变。
5. P3 分母为 0 时静默给空。改：对应时长在核对提示里写明，表里显示“0 分母”（和缺 identity 的“—”分开），不加 epsilon；很小但非零的分母照用，“不动”那行的读出误差就是分母，并列可看。
修 Codex 意见按约定不做故意改坏；新增测试 2 项（重复种子、零分母），来源和探针拒绝并进已有的拒绝测试。

# AUDIT1：整体独立审查后不改口径的两项修复

2026-12-04 · 底座 full-model 95ccb7c · 分支 `seg/AUDIT1-fixes`

Jerry 要求用本机 Codex 对主模型做一次整体独立审查（审稿人 + 代码审查者，编号 AUDIT1，报告存在 Jerry 电脑 `codex-review/2026-12-04_AUDIT1.md`，核实结论在项目文件夹 `unified-plan/audit/2026-12-04_codex-whole-model-audit-verification.md`）。23 条意见里，属实又不改数学含义和实验口径的两项在本段修；会改口径的列给 Jerry，不在本段。

## 改了什么

1. `tools/summarize_v7.py`（Codex 问题 15）：
   - `load_job` 记下没成功的评测行数 `failed_rows`；`main()` 有失败行时在“核对未通过”里写一条（这些行本来就不进均值）。
   - `paired()` 的均值照旧只在两边都有的窗口上算，另外返回 `complete`（两边有这个指标的单点窗口集合是否相同）、`only_full`、`only_other`。
   - `main()` 对每个配对比较记 `complete`（未来误差、delta_act、滚动、三个网格任一不完整就是 False）；不完整时写进“核对未通过”，并且**不进跨种子汇总**。窗口集合相同时所有数字和以前逐位相同。
2. `tests/test_inv_readout_inverse.py::test_frozen_context_continuation_is_the_direct_prediction`（Codex 问题 23）：冻结上下文续算和直接预测在数学上相同，但两条执行路径只在 float32 舍入内相同；逐位相同依赖平台和线程数（Jerry 的 Windows 机器上 6 项全失败，云端 Linux 通过）。改成逐样本相对 Frobenius 差 < 1e-5（Codex 实测 2e-7～1.2e-6）。只改测试，模型不动。
3. `MANIFEST.json` 重算（新增 `tests/test_audit1_summary.py`，两个文件的哈希）。

## 验证

- 新测试 `tests/test_audit1_summary.py` 6 项：窗口相同时完整且数值不变、任一边缺窗口被标出、按网格只核本网格、缺指标算缺窗口、失败行计数、`main()` 端到端（问题写进 summary.json 和 SUMMARY.md、不完整的种子不进跨种子均值）。
- 改的是汇总工具和一条测试，按约定不做故意改坏。

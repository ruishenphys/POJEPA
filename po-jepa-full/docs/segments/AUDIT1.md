# AUDIT1：整体独立审查后不改口径的两项修复

2026-12-04 · 底座 full-model 95ccb7c · 分支 `seg/AUDIT1-fixes`

Jerry 要求用本机 Codex 对主模型做一次整体独立审查（审稿人 + 代码审查者，编号 AUDIT1，报告存在 Jerry 电脑 `codex-review/2026-12-04_AUDIT1.md`，核实结论在项目文件夹 `unified-plan/audit/2026-12-04_codex-whole-model-audit-verification.md`）。23 条意见里，属实又不改数学含义和实验口径的两项在本段修；会改口径的列给 Jerry，不在本段。

## 改了什么

1. `tools/summarize_v7.py`（Codex 问题 15）：
   - `load_job` 记下没成功的评测行数 `failed_rows`；`main()` 有失败行时在“核对未通过”里写一条（这些行本来就不进均值）。
   - 新函数 `window_check()`：两边有这个指标的单点窗口集合是否相同（`complete`、`only_full`、`only_other`），和均值分开算，没有共同窗口时也照报；两边都没有这项指标算完整（不适用）。
   - `paired()` 的计算和 95ccb7c 完全一样（同一遍历和累加顺序，窗口集合相同时逐位不变），结果另带 `window_check()` 的三项；没有共同窗口仍返回 None。
   - `main()` 对每个配对比较用 `pair_checks()` 核未来误差、delta_act、16×16 滚动、三个网格，记 `complete` 和不一致的项名 `incomplete`；不完整时写进“核对未通过”，并且**不进跨种子汇总**。
   - 同步数对照（`equal_step_rows`）：报同步数任务自己的失败行，核三个网格和滚动的窗口集合，不一致写进“核对未通过”，行上记 `complete`/`incomplete`，SUMMARY.md 标“⚠窗口不一致”。
   - 分布外评测（`transfer_drops`）：核和基础测试集的窗口集合，不一致写进“核对未通过”，行上记三项，SUMMARY.md 标出。
2. `tests/test_inv_readout_inverse.py::test_frozen_context_continuation_is_the_direct_prediction`（Codex 问题 23）：冻结上下文续算和直接预测在数学上相同，但两条执行路径只在 float32 舍入内相同；逐位相同依赖平台和线程数（Jerry 的 Windows 机器上 6 项全失败，云端 Linux 通过）。改成逐样本相对 Frobenius 差 < 1e-5（Codex 实测 2e-7～1.2e-6）。只改测试，模型不动。
3. `MANIFEST.json` 重算（新增 `tests/test_audit1_summary.py`，两个文件的哈希）。

## Codex 复审

- AUDIT1-fix1（07d43aa）：需修改，3 条 P2，全部属实已改（提交见分支）：没有共同窗口时完整性丢失（只一边有滚动或 delta_act 时漏报）；改成遍历集合后累加顺序变了，有 1 ULP 的反例；同步数对照和分布外评测没传播核对。测试容差那项 Codex 实测 18 组 36 个样本最大 4.61e-6，两类负对照 ≥ 0.357，通过。按约定修 Codex 意见不再送审。

## 验证

- 新测试 `tests/test_audit1_summary.py` 9 项：窗口相同时完整、任一边缺窗口被标出、按网格只核本网格、缺指标算缺窗口、没有共同窗口时的三种情况（两边都没有 / 只一边有 / 不相交）、和 95ccb7c 的 `paired()` 逐位相同（含 Codex 的 1 ULP 反例）、失败行计数、`main()` 端到端（主比较；同步数对照和分布外评测的失败行和窗口不一致）。
- `tests/test_v7_early_stop.py` 里 `test_coarse_future_matches_spatial_view`、`test_run_jobs_substitutes_limit_run` 在 Windows 上 95ccb7c 本身就失败（路径分隔符、合成窗口在两个网格上数值相同），和本段无关。
- 改的是汇总工具和一条测试，按约定不做故意改坏。

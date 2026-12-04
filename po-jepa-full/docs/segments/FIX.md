# FIX：新结构排查清单里不改口径的遗留项（N8、N4、N2、N9）

2026-12-04 · 依据：项目文件夹 `unified-plan/audit/2026-12-04_new-structure-audit.md` §2–§3“阶段 B” · 底座 full-model f6ce7ad（PR #38 之后） · 分支 `seg/FIX-audit-leftovers`

只做清单里标为“不改数学含义、不改实验口径”的四项。会改含义或口径的（N1 对照臂、N3 解绑、N5 长程读法、N6 论文表述、N7 读法）不在这里。

## 1. 改了什么

1. **N8 谱求解失败兜底**（`src/po_jepa/spectral.py`、`spectral_backends.py`）。`GraphSpectrum.lowest_eigenpairs` 的那次 eigh 抛 `torch.linalg.LinAlgError` 时尝试恢复（CPU 上就是 LAPACK 不收敛；旧 C-3 模型在 G16 长拼接链上 10 条崩了 6 条。CUDA 上 cuSOLVER 的 INVALID_VALUE 也映射成这个异常，CUDA 批量失败后整批改在 CPU 上逐样本重算，好样本不再保证和 GPU 结果逐位相同）：每个样本依次试 torch eigh（CPU 同一 syevd）、scipy `evr`（syevr）、scipy `ev`（syev），都只读下三角（与 UPLO='L' 相同）。每个求解器的结果要过数值质量门槛（FIX1，Codex P2）：有限、特征值升序、按下三角对称化后的残差 max_j‖A w_j − v_j w_j‖/max(1,‖A‖_F) ≤ 1e-8、正交误差 ‖WᵀW − I‖_F ≤ 1e-8，不过就换下一个；全部不行报 ValueError，带各求解器的失败原因。之后 `lowest_eigenpairs` 原有的检查照做（那里只查有限和谱范围 [0,2]）。
   - 没抛错的调用一行都不经过兜底，结果逐位不变；兜底里 CPU 好样本也是同一 syevd，测试核了逐位相同（这是本环境的实测，不是跨 LAPACK 构建的保证）。
   - 重根跨过 K 截断边界时，换求解器可能选到另一组同样合法的基，预测可能变；这种任意性原来 syevd 就有。
   - 次数和质量记在 `GraphSpectrum` 的普通属性上（`eigh_fallbacks`、`eigh_fallback_samples`、`eigh_fallback_max_residual`、`eigh_fallback_max_orthogonality`，不进 state_dict），并发 RuntimeWarning。`spectral_backends.fallback_counts(model)` 读它；训练报告（`report.json`、`FAILED.json`，含训练步、验证、一致性观测，不含续训前）和 `tools/beyond_horizon.py`、`tools/segment_restart_check.py` 的报告都有 `spectral_fallbacks`（FIX1，Codex P3）。
   - 其它错误（形状、设备等）不被吞掉。
2. **N4 状态消融评测** `tools/state_ablation.py`（只评测）。同一次 `trace_forward` 上把读出拆成五种：full、latent_only（不要画图项）、painter_frozen（画图部分看 Y_0、ΔY = 0）、no_dynamics（处处 Y_τ := Y_0，只剩 τ）、painter_only（去掉线性潜在项）；窗口和主评测的 point 查询相同（网格 16、T = 1/2/4/8、动作在 T/2 切开）。报各自的增益、相对 full 的差（按轨迹聚类的标准误）和 value = gain:full − gain:<v>。自检：full 和 `model()` 一致、和该任务存的主评测 future_jepa_distance 一致（1e-5）、参数和 buffer 不动。只接带画图部分的模型。
3. **N2 读入子空间监测** `tools/readin_subspace.py`（只评测，CPU 够用）。把排查用的 `audit/scripts/m2_uspan.py` 改成读正式任务目录的工具：测试窗口上真实变化落在 span(U) 里的能量占比、两个正交投影参照增益（Z + ΠΔ、Z + UUᵀΔ；FIX1 按 Codex P2 改名：指标先做逐 token LayerNorm，它们不是上限）、同形随机基作参照；训练集上 span(U) 和特征主成分、变化主方向的重合度（主夹角余弦平方均值，随机期望 d/E）。重合度超过 0.2（排查清单的工作值，没校准）在 `watch` 里列出。
4. **N9** `docs/segments/SCALE.md` 两处旧说法：头 95574ce → 合入头 1b34c13；最早第 14000 步停 → 10000。

## 2. 影响

- `spectral.py` 在训练的源码身份（`runtime/data.consumer_sources`）里：本段合入后预登记的 consumer_sha256 变了，f6ce7ad 上训出来的检查点要 `--cross-version` 读。目前还没有在 f6ce7ad 上训练的正式任务（阶梯暂缓），所以要在阶梯发车前合入。MANIFEST 改了。
- G19/G20 的旧检查点评测钉在 5a343d8，不受影响，也用不到兜底。
- 训练里的谱求解如果原来会崩，现在会继续训练并发警告；从前不崩的训练逐位不变。

## 3. 验证（CPU，Python 3.12，torch 2.11.0）

- 新测试：`tests/test_spectral_fallback.py` 8 项（强制失败：好样本逐位、坏样本特征值和投影与原生一致、驱动顺序、只读下三角、全失败报错、别的错误不吞、完整 BE + 画图部分模型走兜底）；`tests/test_state_ablation.py` 7 项（五种读出对独立写法、汇总手算、端到端含主评测核对、拒绝无画图部分的模型）；`tests/test_readin_subspace.py` 7 项（重合度、主方向、U 就是 Π 用的那个、单窗口手算、训练矩、端到端、拒绝）。
- 故意改坏和全量回归的结果见交接（项目文件夹 `交接/2026-12-04_fix-audit-leftovers.md`）。

## 4. 没核的

- 没有能复现的真实不收敛矩阵（排查线程在本机 LAPACK 上用放大特征也没复现），兜底只用强制失败验证。
- 两个评测工具没读过真实检查点（新结构还没有训练结果）。

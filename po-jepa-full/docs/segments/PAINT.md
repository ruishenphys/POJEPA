# PAINT 跨 token 画图部分：限放大结构（BE）读出的固定组成

2026-12-04 · Jerry 决策卡（13:55）与补充（13:56）：画图部分直接加入正式读出，不做开关 · 开工时 full-model 是 5a343d8，合入前 rebase 到 75c84ed · 分支 `seg/PAINT-cross-token-painter`

方案全文在项目文件 `unified-plan/painter/2026-12-04_painter-plan.md`（§1 复述，§2 设计，§3 验证，§4 规模阶梯）；依据是诊断报告 `unified-plan/root-cause/2026-12-04_root-cause-diagnosis.md` §2.5–2.7、§5 第 1 条。

## 1. 改了什么

BE 结构（`PO_JEPA_BOUNDED_EXPANSION=be/bec`，要求 K16c、读入读出互逆 a/b、残差读出）的读出从 Ẑ = Z + W_out(Y_τ − Y_0) 改成

  Ẑ = Z + W_out(Y_τ − Y_0) + Π[ρ_p(τ)·D − ρ_e(τ)·Z]，Π = I − UUᵀ，ρ(τ) = 1 − exp(−softplus(a)·τ)，
  D = Painter(Z, Y_τ, Y_τ − Y_0, token 坐标, τ)，不看动作。

- BE 下不建自由读出 G：W_in = S Uᵀ，W_out = U S⁻¹，W_out W_in = UUᵀ。
- Painter（`model.Painter`，规格 `model.PAINTER_SPEC`）：读写共用 R [E,32]；token 输入 = Z R + Linear([Y_τ, Y_τ − Y_0]) + Linear(坐标傅里叶特征，频率 1、2、4、8) + Linear(τ)；4 层 `nn.TransformerEncoderLayer`（宽 32、4 头、前馈 80、GELU、后归一化、dropout 0）；输出 R·head(h) + c，head 和 c 零初始化（初始时 D = 0）。门初值 ρ_p(1) = 1/2，ρ_e(1) = 0.01。
- 参数（E = 1408）：Painter 90,594；BE 合计 228,165（原 227,683 − G 90,112 + 90,594）；预登记的 TF 候选里仍选前馈 224（228,064，差 0.044%），已有 TF 结果不用重训。
- 变体 dict 在 BE 下自动带 `painter: "on"`（不是环境变量），结果目录和标定文件名后缀 `~paint`；λ 要在新结构上重新标定。

## 2. 数学上什么不变、什么变了

- 重启恒等（推论 2）精确不变：W_in Π = 0，所以 P_in(Ẑ) = X_0 + (Y_τ − Y_0)。Π 用的 U 是同一个 basis 再做一次同样确定的 float64 QR，和 W_in、W_out 里的 U 逐位相同。
- 零时长：ρ(0) = 0 且 Y_0 − Y_0 = 0，Φ_0(Z) = Z。
- 指数门是唯一满足 (1 − ρ(h))² = 1 − ρ(2h) 的形式：纯擦除算子 E_t = UUᵀ + e^{−rt}Π 满足 E_h² = E_2h。这只说明擦除这一项分段与一次一致，完整 Φ 的半群性仍由一致性损失约束。
- 一致性损失公式不动，比较的仍是完整原始预测，画图部分的输出进时间、空间两项。
- 命题 1、2（潜在空间）不变。推论 1（原始空间一次映射的 Lipschitz 界）带画图部分后不成立，稳定性快照不再记 `corollary1_bound`，改记两个门在各时长的值。画图部分写到读入行空间之外的分量会进下一段的图谱，和旧 G 的反馈同类，只量不证。

## 3. 跟着改的地方

`runtime/training.py`（参数名单、检查点 `model_config.projection.painter`、读检查点时报 `PAINTER_LEGACY_MARK`）、`runtime/addon/v7load.py`（跨版本读同样报错）、`runtime/checks.py`（`painter` 与 `~paint`）、`runtime/comparison.py`（BE 快照：`graph_response` 改量 |UUᵀ(Φ(z+d) − Φ(z))|/|d|，另记 `painter_response`；完整雅可比诊断在 SDPA MATH 后端下算）、`runtime/environment.py`（运行签名新增 `attention`）、`tools/segment_restart_check.py`（读出走 `POJEPA.read_out`，frozen 链用累计时长）、两个汇总工具的分组后缀。

旧 BE 检查点（带 G）在新代码里读会报错，要用产生它们的代码 full-model 5a343d8 读；G19/G20 针对旧检查点的评测任务钉在 5a343d8。

## 4. 验证记录

- 测试：新增 `tests/test_painter.py` 18 项（结构与参数、独立写法核读出整式与门、重启无损、零时长逐位、门的半群性、不看动作、训练覆盖全部画图参数、检查点往返与旧版报错、分段重启三条链、完整模型雅可比诊断只读且可算、运行签名记注意力开关）；`test_be_bounded_expansion.py`、`test_model.py`、`test_segment_restart_check.py` 跟着改。
- 故意改坏 15 处，第一轮漏 1 处（去掉潜在输入），补测试后 15/15 抓到。修 Codex 意见后又核了一处：去掉 MATH 包装，新测试失败。
- Codex 只读审核两轮。PAINT1：10 条数学核对全部成立；P2 完整原始空间雅可比诊断的两次反向落到融合注意力上会失败（本地 torch 2.11 CPU 复现），P3 运行签名没记注意力路径。PAINT1-fix1：可合入，没有新问题。Codex 机器上没有 torch，测试没有在审核机上跑。
- 全量回归（cc6b64c，CPU、Python 3.12、torch 2.11.0+cpu，按文件 4 路并行）：4486 过、148 跳过、4 失败（test_delivery 要 CUDA 的 4 个，同前）。

## 5. 没核的

- 只做了 CPU 验证，没有训练。同总量下画图部分只有约 9 万参数（诊断实验三是 22.4 万、冻结状态单独训），和动力学一起训练能不能补上画图差距，要看小规模验证。
- 评测时 Transformer 在 eval/no_grad 下可能走 PyTorch 的整层快速路径，和训练路径有舍入差；同环境重复评测可复现，切换后端带来的差异幅度没量。雅可比诊断用 MATH 后端算，不等于默认融合路径的逐位结果。

# SSTR：空间一致性改为结构保证（`--space-structure`，默认关）

分支 `seg/SSTR-space-structure`，基于 full-model e5bd5cf。来源：统一方案 `unified-plan/unified-physics-operator/2026-12-15_unified-physics-operator-plan.md` §2.1–2.3、§4.6、§7，跨网格报告 `unified-plan/cross-grid/2026-12-15_cross-grid-information-report.md` §0 第 4 条、§4 的 C。Jerry 12-15 10:03 定：时空一致性不是物理，是表示层的可迁移性要求，按构造保证，不做“自己发现”。这段代码改训练目标和画图部分的输入，会影响正式实验数值。

| 取值 | 改什么 | 标定 | 后缀 |
|---|---|---|---|
| `off`（默认） | 什么都不改 | 照旧 | 无 |
| `inv` | 训练里的空间项换成尺度不变形式（§1） | 重新标定 | `~sinv` |
| `nyq` | 画图部分的位置特征按网格去混叠（§2） | 重新标定 | `~snyq` |
| `inv-nyq` | 两个都开 | 重新标定 | `~sinvnyq` |

**关时逐位不变**：变体 dict 里没有 `space_structure` 键，job.json、预登记、标定文件名、协议、损失快照、模型快照、训练步、标定梯度都和 e5bd5cf 相同（`LossConfig.space_consistency_form` 默认 `squared`，不进协议和快照；画图部分规格里没有 `position_band` 键）。

## 1. inv：尺度不变的空间项

**问题**（方案 §2.1，[推导 + 玩具]）：记 a = RΦ_h(Z) − RZ、b = Φ_H(RZ) − RZ，空间缺陷 δ = a − b（RZ 两边抵消）。把预测的运动整体缩放 Φ → I + α(Φ − I)，δ、a、b 都乘 α，所以平方差罚项 L_space(α) = α²·L_space(1)。预测损失在 α_J 附近近似 c(α − α_J)²，总损失最优点 α* = c·α_J/(c + λS)：罚项像岭回归一样把运动往零收缩。玩具里物体小于一个粗格时，λ = 3 把运动比率从 0.974 压到 0.746。

**定义**（`losses._spatial_invariant_loss`）：逐样本

L_inv = mean(δ²) / (mean(a²) + mean(b²) + ε_inv)，

均值沿 (N_target, E)，全在 float64，再按批平均。ε_inv = 10⁻³ × median_B mean((RZ* − RZ)²)，即本批真实未来经同一个 R 粗化后的变化能量的中位数（`torch.quantile` 0.5，偶数个样本取中间两个的平均），停梯度。δ 用保存的 float32 difference（和 squared 形式同一个分子），所以 δ = a − b 只差 float32 舍入；分母的 a、b 带梯度。

**性质**：
- 缩放不变：L(α) = α²N/(α²D + ε)。沿缩放方向 dL/dα|_{α=1} = 2Nε/(D + ε)²，相对 L 只有 2ε/(D + ε)。测试用解析式核了这个梯度，并核了 squared 形式的 dL/dα = 2L。
- 值域 [0, 2]：mean(δ²) ≤ 2(mean(a²) + mean(b²))。等价写法 L = 1 − [2‖a‖‖b‖/(‖a‖² + ‖b‖²)]·cos(a, b)（ε → 0 时），只罚方向不一致和两网格间的相对幅度不一致，不罚绝对幅度；绝对幅度交给 JEPA 项。
- 度量无关：input_scale 的 1/s² 和 raw_sum 的元素数在比值里相消，两种度量结果逐位相同。ln_mean（逐路径 LN）下缩放不变只一阶成立，`LossConfig` 拒绝。
- 不再按时长加权：每个样本的项都在 [0, 2] 里，原来的 1/(τ² + ε) 权重没有了（和 CNORM 均衡分母一样，各时长压力相当）。所以 inv 不和 `--consistency-normalization balanced` 同开（尺度不变形式整个替换了空间分母，balanced 只剩改时间项，口径含糊）。

**限制**（方案 §2.3）：
- 恒等映射仍是最小点之一（a = b = 0 时 L = 0），只是从会动的解出发，不再有梯度通向它。
- 模型运动远小于真实运动、α²D 接近 ε_inv 时（运动比率约 0.03 以下），损失开始依赖 α。ε 取 10⁻³ 是为了这一段足够窄。
- 有“加一段两个网格都一致的运动来稀释缺陷”的激励。预测损失会压住它；评测里用按位移分档的运动比率 > 1（过冲）监控。
- 真实变化全为 0 的批（ε_inv = 0）报错，不静默。仿真数据不会出现。

**接法**：`spatial_predictions(..., raw_target=Z*)` 另存 `coarse_start = RZ`（和粗支的起点同一个张量）和 `reference_energy`；两次 Φ 的调用和不给时逐位相同。`training._forward_losses`、`training.consistency_gradients`（标定和监测）只在 inv 时传 raw_target。评测指标 SCD、TCD 不改。

## 2. nyq：画图部分的位置特征去混叠

**问题**（跨网格报告 §0 第 4 条，[核对]）：画图部分（现画法和 LF 的流读出 G 都是）读 token 坐标的傅里叶特征，频率 (1, 2, 4, 8)。格点中心 x = (i + 0.5)/n 上，f = 8 在 8×8 是常数（sin 0、cos −1），在 12×12 上 sin(2π·8x) = sin(2π·4x)、cos(2π·8x) = −cos(2π·4x)，冒充 f = 4、cos 反号。

**定义**（`model.position_features(coords, frequencies, band)`）：画图部分规格里有 `position_band: "nyquist"` 时，按 (width, height) 屏蔽：x 轴 f > width/2、y 轴 f > height/2 的 sin、cos 通道置 0。16×16 上 (1, 2, 4, 8) 都 ≤ 8，一个不屏蔽，代码不做任何运算，前向逐位不变；12×12、8×8 屏蔽 f = 8。f = n/2 本身保留：格点中心上 cos 恰为 0、sin 是棋盘格。

**为什么这样定边界**：16→8 块平均是两个相邻细格的平均，细格中心在粗格中心 c ± 1/32，所以池化后的细网格特征 = sin(2πf c)·cos(πf/16)，正好是粗网格特征乘一个常数因子 cos(πf/16)。f = 8 时因子为 0，池化后的细网格特征就是 0，和屏蔽后的粗网格特征一致；不屏蔽时粗网格给的是 −1，对不上。测试逐通道核了“池化后的细网格特征 = 粗网格特征 × cos(πf/16)”（误差 1e-12）。

**不改参数**：`position` 线性层的形状和初值不变，被屏蔽的列在粗网格上不起作用；参数总数和关时相同，仍配同一个 TF。只接画图部分自己（`Painter.position_features`，现画法和流读出都走它）；只有画图部分的对照臂 painter_only、可插拔核 PLUG 不受影响。

**和训练的关系**：nyq 不改 16×16 的 JEPA 项，但改空间一致性粗支（8×8）的前向，所以空间项的梯度变了，按规矩重新标定。12×12 留出网格的评测也变（这正是要修的）。

## 3. 携带图谱：这一段不做

方案 §2.2 (a) 的第三件是“粗网格的图谱由细网格图谱池化后正交化得到，本征值沿用细网格的”。跨网格线程的 P1 随机权重玩具里，它把相对空间缺陷约减半（0.26 → 0.12），没过预登记的 1/3 线。这一段没做，原因：
- 粗支用了细网格的图谱，Φ_H 就不再只是 RZ 的函数，而是 Φ_H(RZ; Ψ(Z))。训练里的空间项、评测里的 SCD 和 8×8 / 12×12 主分数都会变成“看过细网格观测”的预测，换网格检验的含义变了。这是实验口径问题，要 Jerry 定。
- 留出网格（12×12）上没有细网格参照，方案写的是“按格子面积加权建核”，还没有设计和玩具验证。
- 按协调者的交代“赶不上就先不进”。建议冻结后作为可选项设计，先在 P1 玩具上加“面积加权核”一臂。

## 4. 范围与接入

- 只接主结构（`--bounded-expansion be`，带画图部分），现结构 be、整体流 lf、lf-drive 都收；只给 po_jepa_full、po_jepa_no_consistency 和标定（no_consistency 放行只因为标定先用它只训 JEPA；它的 λ_s = 0，inv 不影响它的训练，nyq 只影响它的粗网格评测）。TF、只有画图部分、identity、rollout_sup、只开时间 / 只开空间的消融拒绝。
- `calibrate-addon`、`check-addon`、`equal-step` 拒绝（它们要建不受这个开关影响的条件，或和别的任务共用预登记），run.py 外层和子进程里（`checks.require_space_structure_allowed`，经 `require_consistency_switches_allowed`）两层都拦。
- 只设环境变量 `PO_JEPA_SPACE_STRUCTURE`、命令里没写 `--space-structure` 时 run.py 拒绝。
- 不和多分辨率对照臂同开（那条臂只配现结构的阶梯）；inv 不和均衡分母同开（nyq 可以）。
- 标定文件名接在最后：`…~s1m~perp1~lf~sinvnyq.yaml` 这样（`checks.variant_suffix`，汇总脚本同一写法）。
- 任务表 `--stage scale-method --method sinv | snyq | sinvnyq | lf-sinvnyq`，每条先 S<档>-MC 重新标定再训练；`lf-sinvnyq` 一条臂开两个开关（整体流结构下训练里只剩空间这一项一致性，是正式方法候选）。其余方法开关钉成默认值（含新加的 `--space-structure off`）。

## 5. 验证（CPU，云端 Python 3.12、torch 2.11.0+cpu）

- 新测试 `tests/test_sstr_space_structure.py` 46 项：定义（独立循环重算）、缩放不变、沿缩放方向的梯度（解析式）、度量无关、配置拒绝、真实变化为 0 时拒绝、spatial_predictions 两次 Φ 逐位不变；训练步默认和显式 squared 逐位相同、inv 只改空间项、标定梯度只改空间项、快照；位置特征 16×16 逐位不变、8×8 / 12×12 屏蔽、原混叠复现、非方形网格两轴分开、池化交换到 sinc 因子、模型前向 16×16 逐位不变、流读出同样去混叠、模型快照；变体、协议、标定文件名、条件、run.py、任务环境、汇总标签、任务表。
- 故意改坏 15 处（ε 系数、中位数取法、分母少一项、分母停梯度、分子求和、参考能量符号、开关被忽略、训练不传真值、快照漏写、奈奎斯特取严格不等号、两轴顺序、画图部分不去混叠、协议漏 nyq、均衡分母放行、多分辨率冲突漏拦）：第一轮抓到 14 处，漏的“两轴顺序”补了非方形网格的画图部分测试后抓到，15/15。
- 旧测试的登记表跟着改：`test_addon_loss_labels`、`test_droid_config`（LossConfig 新字段）、`test_inv_readout_inverse` 的 ENVS、`test_method_switches` 的任务表（支持一条臂开两个开关）。

## 6. 论文

方法节的空间一致性项如果改用 inv，要写成“尺度不变的交换缺陷”，并说明它对整体缩放运动不变（上面的 L(α) 和梯度式），不能再写成式 16 的平方差除以 τ²。nyq 是实现细节，附录一句：位置特征只用不超过各网格奈奎斯特频率的分量。

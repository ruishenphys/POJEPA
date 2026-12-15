# SSTR2：粗支输入带块内一阶矩（`--space-structure` 的 dg 部件，默认关）

日期 2026-12-15。来源：统一方案 §2.4（方案总负责线程 12-15 10:49、11:34 UTC 两条意见），玩具 `unified-plan/.../scripts/toy_dg1_lumpability.py`（D：保矩粗化 DG1 同时去掉收缩和丢位置）。SSTR（`docs/segments/SSTR.md`）的第三个部件，和 inv、nyq 任意组合：`dg`、`inv-dg`、`nyq-dg`、`inv-nyq-dg`（标定文件名后缀 `~sdg`、`~sinvdg`、`~snyqdg`、`~sinvnyqdg`，汇总标签 `-sdg` 等）。

**状态：结构已接好，默认关；进不进正式方法看 §5 的门槛，跑数前定好。** 一阶矩能补回块平均丢掉的位置这一点是 **[推断]**：玩具和合成正对照支持，真实编码特征上还没量过（§5 (b) 在量）。

## 1. 定义

细网格 2×2 块，`a[r, c] = z[2i + r, 2j + c]`，第一列/行 `s = −1`、第二列/行 `s = +1`：

    a[r, c] = mean + s_x m_x + s_y m_y + s_x s_y h
    m_x = ((a01 + a11) − (a00 + a10)) / 4     （右列减左列的一半，两行平均）
    m_y = ((a10 + a11) − (a00 + a01)) / 4     （下行减上行的一半）

`geometry.block_moments(values, transfer)` → `[B, 2, N', C]`。只对两轴都是 2 倍的块平均定义（16×16 → 8×8）；12×12 的双线性 R、16→4 等一律报错（`carries_block_moments` 为假时入口不给矩）。h（棋盘项）不带。

读入（`model.COARSE_MOMENTS = ("dipole",)`，画图部分规格里的可选键 `coarse_moments`）：

    X_0 = P_in(mean) + (m_x W_inᵀ) Λ_x + (m_y W_inᵀ) Λ_y,    Λ_x, Λ_y ∈ R^{d×d}

- 同一个有效 W_in（互逆 (b) 时是 `projection_weights()[0]`），不带偏置（矩是差分）。
- Λ 放在子模块 `MomentReadIn`（参数名 `moment_reader.gain`，形状 `[2, d, d]`），零初始化、建在所有参数之后：前面各参数的初值和顺序都不变；Λ = 0 时前向逐位不变；不给矩时不做任何运算。
- 起初是逐通道的 λ ∈ R^d，后来改成 d×d（12-15 11:34 定）。原因是逐通道系数只能缩放每个通道自己的内容，块内位置以乘法方式和内容缠在一起，能不能分出块内正负号要看 W_in 把位置信号摊在哪些通道上。合成正对照里，PCA 读入只收回 8%；同一个读入随机旋转通道后收回 98%。满秩矩阵能吸收读入的任意旋转，和基底无关，合成正对照收回 100%（§5）。
- 参数：每个模型多 2d²（基础档、1m、3m 是 8,192；10m 是 32,768；30m 是 131,072）。

## 2. 读法限制

- 粗支只走“从池化观测出发的一步”。从预测出发的续算没有矩，因为那不是由细网格池化来的。所以在 8×8 上：
  - 重启恒等式差一个矩项；
  - LF 下粗网格的两步组合不再逐位等于一步；
  - 测试 TCD 的第二段不带矩。
- 零时长仍是恒等：残差读出 `Z + W_out(Y_τ) − W_out(Y_0)`，矩只进 Y_0，两项抵消（有测试）。
- 原生分辨率的空间测试集（`tools/space_eval.py`，重新编码的 12、20、24 网格）不带矩：那里没有细网格可以池化。

## 3. 同一种粗化：用到池化粗输入的地方

凡是用到池化粗输入的地方，都经 `losses.coarse_input(model, raw_z, transfer)`（模型带 `moment_gain` 且 R 是 2×2 块平均时给矩）：

| 地方 | 文件 |
|---|---|
| 训练空间项 Φ(RZ)（squared、invariant 两种形式，invariant 的起点仍是 RZ） | `losses.spatial_predictions` |
| 多分辨率项 Φ(RZ)（PO-JEPA 和 TF 都走它） | `losses.multires_prediction` |
| 验证的 SCD（PO 走 spatial_predictions；TF 分支同样带矩）、验证的 8×8 直接预测 | `comparison.evaluate_batch`、`comparison.coarse_future` |
| 测试 point 指标在 8×8 上的直接预测、TCD 第一段、Δ_act | `evaluation.point_metrics`（`evaluation.coarse_kwargs`；`metrics.future_error`、`action_intervention_margin` 加了 `moments=`） |
| 测试 pair 指标 SCD | `evaluation.pair_metrics` |
| 考卷的粗网格读数 | `learned_physics.interp_prediction` |

**SCD 两种口径都报**：在 dg 打开的变体下，pair 指标原来的名字（`scd_frobenius`、`scd_rms`、`scd_per_second`、`scd_rms_per_second`、`scd_normalized`）表示模型自己的粗化，也就是带矩、和训练同一种；另加同样五个名字的 `_mean_input` 版本，只用块平均，和 dg 关的模型可比。键集合由 `evaluation.metric_units` 按变体给出；dg 关时只有原来的一组，键集合和以前相同。

没接的地方（dg 下这些命令本来就拒绝，或者和这条线无关）：`addon/d4`、`droid/*`、`theory_bounds`、`plugin_kernel`、`generic_consistency`、`tools/truncation_check.py` 等，它们继续只用块平均。

## 4. TF 臂和开关

- 方案总负责线程定：TF 多分辨率臂带矩，是 dg 进正式方法的前提，否则 8×8 上我们比 TF 多拿了信息。
  - `TokenTransformer(spec, coarse_moments="dipole")` 用同一个 `MomentReadIn`（宽 × 宽），接在 P_in（不带偏置）后面。不进 `TransformerSpec`，规格快照逐字节不变。开关有没有打开，靠 state_dict 里有没有 `moment_reader.gain`。
  - `comparison._make_transformer` 在变体带 dg 时建这种 TF。
- 参数配平：两边各多 2d² 和 2·宽²。档位里 TF 宽 ≠ d 时（1m：宽 120、d 64），差额按 LF 补画图部分前馈的同一个换算，从 TF 的三个前馈候选里扣掉：`comparison.moment_feedforward_shift`，Δf = floor(2(宽² − d²)/(L(2宽 + 1)) + 1/2)。1% 的规则不变；基础档宽 = d，Δf = 0。
- 开关（`checks`）：
  - 只接 BE 主结构，只给 po_jepa_full、po_jepa_no_consistency 和标定。
  - 单开 `dg` 时另外可以和多分辨率对照臂（`--multires-jepa 1`）同开，这时另收 matched_transformer 和 identity（identity 是臂根里主分数的分母）。inv、nyq 和臂仍然不能同开。
  - 协议合并：给 `model.painter` 加 `coarse_moments: dipole`。
  - 带矩的臂要读本档 `~sdg` 的标定文件（只用 σ_z）。先跑 `scale-method --method sdg` 的标定行，再跑 `--stage scale-multires-dg`（结果根 `...-sdg-mr1`）。
- 没有矩支路的更新（Codex SSTR2 P1-1）：无一致性对照、标定前 300 步的预训练、不带多分辨率项的 TF，这一步一次也不调读入，Λ 没有梯度。`training.unused_moment_gradient` 把这种步的 Λ 梯度记成 0（AdamW 的 weight_decay = 0，Λ 逐位不动，状态照常覆盖全部参数，参数名单和检查点不变）。是不是“一次也没调”看 `MomentReadIn.grad_calls`（开着梯度时的调用次数，不是状态）；调过读入却没拿到梯度的，照旧由缺失梯度检查报错。
- 任务表：
  - 方法：`sdg`、`sinvnyqdg`、`lf-sinvnyqdg`（`make_small_validation_jobs.py --stage scale-method`）；
  - TF 臂：`--stage scale-multires-dg`。汇总和阶梯分数的基线是同档 `--method sdg` 的根（`...-sdg`，同一个 space_structure 变体键），不是不带矩的阶梯（Codex SSTR2 P2-1）。所以只出两条配对：po_jepa_full~sdg 减带矩 TF 臂、减带矩无一致性臂；阶梯里没有带矩的 TF 和无一致性对照，另两条配对不出。

## 5. 进正式方法的门槛（跑数前定，方案总负责线程 12-15 10:56 UTC）

(a) 和 (b) 都满足，并且 TF 臂带矩（§4，已接），才打开；否则保持默认关。12-18 前做不完就不进。

- **(a) 问题存在**：T1 按它预登记的线判出一致性造成的收缩，或者考卷线程的粗网格物理读数显示丢位置。
- **(b) 压缩输入确实带位置**：`tools/dg_position_probe.py`。
  - 数据：DW 特征和状态（“提取特征里符合物理的部分”线程的 stack.npy、_states.npy，按轨迹分组切分）。不给 `--groups` 时只出诊断数，`gate_b_pass` 为 null（逐帧切会把一条轨迹切到两段里，Codex SSTR2 P2-2）；给了就核三段轨迹不相交。PCA 读入的 token 样本在训练帧上均匀抽（原来截前段，偏向前面的帧）。Λ 在验证段上拟合时，验证误差对 dg 不再是独立检验；判读只读测试段，任何一行都不在测试段上拟合。
  - 方法：先 E→64 降维（W_in 用编码器小检验导出的；没到时用 PCA），然后用岭回归读光点位置，比较细网格、块平均、块平均加投影后的矩、压缩后的粗 X_0（Λ 和探针交替拟合）。
  - 判读线：块平均确实丢了位置，err_mean ≥ 1.1·err_fine；并且压缩后至少收回一半，(err_mean − err_dg)/(err_mean − err_fine) ≥ 0.5。
  - 如果块平均本身已经接近细网格，就说明真实特征里位置没丢，dg 保持关。
  - (b) 检验的是“W_in 投影以后的矩还带不带位置”，也就是 W_in 有没有把矩里的位置信号投没了。它说明不了动力学能不能用上这个信号，那要正式训练以后看 T1 和粗网格物理读数。
  - 诊断行 `dg_channel`、`dg_channel_rotated`：逐通道接法在读入基底下和随机旋转后各拟合一次，用来显示逐通道接法依赖基底。
  - 真实读数（12-15，DINOv2 的 DW 特征，200 条轨迹按轨迹切成 3960/1320/1320 个样本，PCA 读入）：测试 RMSE 细网格 0.0042、块平均 0.0035、块平均 + 矩 0.0039。块平均不比细网格差，**(b) 不通过，dg 保持关**。V-JEPA 2（同样切分）：PCA 读入时细网格 0.0092、块平均 0.0094，没丢位置；正式 W_in（编码器小检验“我们”臂种子 1703）时细网格 0.0105、块平均 0.0123，丢了位置，矩本身收回 86%，经 W_in 的 d×d 读入只收回 5.5%，**仍不通过**。方案总负责线程 12-15 17:49 定不加绕开 W_in 的读入，dg 保持关；重开条件见总纲 §2.4（T1 的 LF + inv 臂判出收缩且归到粗支）。结果在 `/mnt/project-files/sstr2-dg/results/`。
  - 合成正对照（`/mnt/project-files/sstr2-dg/`，光点落在 token 内，特征 = 指示 + 块内偏移）：

    | 输入 | 测试 RMSE | 收回块平均到细网格差距的比例 |
    |---|---|---|
    | 细网格 | 0.073 | — |
    | 块平均 | 0.183 | — |
    | 块平均 + 矩 | 0.055 | 116% |
    | dg（d×d） | 0.056 | 115% |
    | 逐通道（PCA 基底） | 0.183 | 0% |
    | 逐通道（旋转后） | 0.061 | 111% |

    超过 100% 是因为细网格探针特征多、过拟合。

## 6. 验证（CPU，云端 Python 3.12、torch 2.11.0+cpu）

- `tests/test_sstr2_dg_moments.py`，覆盖：
  - 矩的定义和块重建；只对 2×2 块平均定义；探针工具用的是同一套矩；
  - 关时和 Λ = 0 时逐位不变；参数顺序和初值；读入公式；零时长恒等；输入错误报错；快照；
  - 粗化入口、训练空间项和多分辨率项带矩、训练步的梯度到 Λ；没有矩支路的更新（无一致性、TF 不带多分辨率项）Λ 不动、调了读入却断梯度仍报错；
  - 带矩臂的任务表和真汇总器在合成任务上配出两条跨组配对；探针不按轨迹切时不出判定；
  - TF 的读入；
  - 开关取值、后缀、协议、模型、各档 TF 配平；臂上的条件；
  - pair 两种口径；run.py、任务表、汇总标签。
- 故意改坏 15 处，全部被 `tests/test_sstr2_dg_moments.py` 抓到（脚本留在 PR 说明里）。改坏的地方：矩的符号和系数、x/y 两片对调、任意倍数的池化都给矩、读入没用有效 W_in、Λ 转置、只读 x 矩、矩没加进 X、入口不给矩、`moments=False` 失效、多分辨率项不带矩、TF 读入带偏置、只用块平均的口径仍带矩、TF 前馈补偿方向反了、臂收 inv-dg。
- 相关测试文件（test_sstr*、model、method_switches、multires_arm、evaluation、baselines、droid_s08b、lf_lifted_flow、scale、cnorm*、addon_loss_labels、droid_config、inv_readout_inverse、be_bounded_expansion）：除了要改的签名测试（`test_model.py` 的三个，按新参数 `moments` 更新），全部通过；`test_lphys_learned_physics.py` 的两个测试在内存不够时被杀，单独重跑的结果见 PR 说明。

## 7. 论文

dg 只有在 §5 满足后才进方法节。进的话写法是：“粗网格输入保留块内一阶矩（DG1 粗化），由零初始化的读入矩阵接入；粗网格只从池化观测出发预测一步”。同时报两种口径的 SCD。

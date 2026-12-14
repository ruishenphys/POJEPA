# LF：整体流结构（结构开关 `--structure lf / lf-drive`）

分支 `seg/LF-lifted-flow`，基于 full-model 45f3df5。方案：`unified-plan/formal-method/2026-12-14_formal-method-proposal.md`（2026-12-14 Jerry 卡上定“正式方法按整体流结构全套改”）。这段代码会影响正式实验数值（前向、训练目标、标定），请按数学和实现两方面审。

| 取值 | 命令行 / 环境变量 | 改什么 | 标定 | 条件 | 标签 |
|---|---|---|---|---|---|
| be（默认） | `--structure be` / `PO_JEPA_STRUCTURE` 不设或 be | 不改：现主结构 | — | — | 空 |
| lf | `--structure lf` | LF-1～LF-4 | 重新标定，只标 λ_s，λ_t 记 0；进文件名 | po_jepa_full、po_jepa_no_consistency、标定 | `~lf` / `-lf` |
| lf-drive | `--structure lf-drive` | lf 再加模态动作驱动 Ψβ(λ)a | 同上 | 同上 | `~lfd` / `-lfd` |

**默认 be 时变体 dict 里没有 `structure` 键，job.json、预登记、标定文件名、协议、检查点快照、前向和训练都和 45f3df5 逐位相同**：一次性脚本在单线程下比了 be、bec 两种模型的前向、零时长、两步训练的损失、全部参数和随机数状态，181 项全同（多线程 CPU 反向的归约顺序不固定，基底和自己比也差 1e-9，所以逐位对照要 `torch.set_num_threads(1)`，见错误清单）。旧测试照旧通过；三处登记测试（DynamicsConfig 字段、DynamicsContext 字段、三个入口的签名）按新增的可选项更新。

## 1. 实现（对照方案 §2）

**LF-1 算子取自观测、沿预测携带**（`model.py`）。
- `CarriedOperator(spectrum, grid)`：一次真实观测建的图谱（SpectralResult：Ψ、λ、λ_⊥ 和诊断量，全部无梯度）和它的网格。不含任何状态。
- 每次预测把用到的算子挂在返回的预测张量上（属性 `_po_jepa_carried_operator`）。把这个张量原样再喂给 `forward` / `trace_forward` 时沿用它，不重建图谱；也可以 `forward(..., operator=…)` 显式给（只收关键字，默认 None；关时给了报错）。
- 任何新张量（切片、拼接、clone、池化、搬设备）都不带这个属性，按观测处理、重新建图。滚动评测（`evaluation.unit_rollout`、`point_metrics`）、时间分段核心（`losses._partition_core`）都是把预测原样往下传，所以不用改就携带；空间支路先池化，按观测处理，和方案一致（携带算子只对同一网格有意义）。
- `resolve_operator` 核对算子和这次的网格（尺寸和坐标逐位相同）、batch、token 数、设备，不一致直接报错，不静默改成重建。
- 直接预测时算子本来就取自起点帧，所以直接预测和不携带时逐位相同。

**LF-2 动力学只读当前状态和算子**（`dynamics.py`，只接 `bounded_expansion="position"`）。
- `B(Y_t)`：和现结构同一个两层网络、同样各限 sqrt(c_B/1.1)（`bounded_b_field`，同一个表达式），输入从段起点 X_0 换成当前状态场 Y_t，每个积分步重算（指数欧拉每步一次）。对状态的 Lipschitz 贡献 ≤ action_path_budget，L_tot 不变。
- `T_res(Y; a)`：第一层只有 [Y, a] 的 d + m 列，‖W̄_y‖₂ ≤ 1.0（`LF_RESIDUAL_Y_CAP`，原来给 W̄_x 的 0.3 还给 W̄_y），1.1·(1/1.1)·1.0 = 1。被限映射换成 `LIFTED_BOUNDED_MAPS` 五个。
- 上下文里 `token_x`、`b_field` 为 None（给了报错）。给定算子后右端是 Y 的自治函数：两个不同的 X_0 建出来的上下文给逐位相同的右端（测试核）。
- `lf-drive`：模态行多一项 β(λ_k)a，β = `modal_drive_net`（1 → spectral_bias_width → d·m，SiLU，隐藏层 Xavier、偏置 0，输出层零初始化，建在 `be` 之后）。只读携带的本征值，不读状态，不占 Lipschitz 预算、不设上限；Ψβa 落在 span(Ψ)，补空间行为 0。初始时 lf-drive 的前向和 lf 逐位相同。

**LF-3 流读出**（`model.py` `read_out`、`Painter.flow_field`）：
Ẑ_t = Z + W_out(Y_t − Y_0) + Π[G(Y_t) − G(Y_0) − ρ_e(t)(Z − G(Y_0))]，Π = I − UUᵀ。
- G(Y) = R·head(body(Linear(Y) + Linear(坐标傅里叶特征))) + c：和画图部分同规格的跨 token Transformer，只读 Y 和坐标，不读帧、τ、动作。没有画图门和时长输入（参数名表 `painter_parameter_names(..., flow=True)`）；head 零初始化，初始时 G 的差为 0。
- G 分两次算（不拼 batch），零时长时 Y_t、Y_0 逐位相同，所以 Ẑ = Z 逐位成立。
- 擦除门 `erase_gate` 和 `gates` 的第二个是同一个表达式（现结构的稳定性快照改用它，数值逐位不变）。
- B1 动作响应通道和 LF 不相容（响应态 S 不在预测帧里），建模型、参数名表、变体三处都拒绝；它想要的“大的线性动作响应”由 lf-drive 给。

**LF-4 训练目标**（`losses.py`、`training.py`、`workflow.py`、`comparison.py`）。
- `LossConfig.time_consistency`：`"loss"`（默认，目标式逐位不变）或 `"structure"`。structure 时 λ_t 和分段真值权重必须是 0。快照只在 structure 时写这个键；只接 full、no_consistency 两个标签；full 在 structure 下要求 (λ_t, λ_s) = (0, 正)。
- `train_step` 本来就在 λ_t = 0 时不算时间支路：每步 3 次完整 Φ（长支 1 + 空间 2），现结构二进切分约 17 次。
- `consistency_gradients`（标定、监测用）在 structure 下不算时间支路，JEPA 用和 `train_step` 同一个长支；time、grad_time 记 0。标定只标 λ_s，λ_t 记 0，结果里记 `time_consistency`。监测只看空间项。
- 验证点自检 `lifted_flow_snapshot`（写 `validations/<步>/lifted_flow.json`）：第一条验证轨迹、起点 0、时长 1/2/4/8 上，二等分和 2^k 等分（k = 1..3，段长 ≥ 0.25 周期）的携带分段预测对直接预测，缺陷 = ‖composed − direct‖_F / ‖Z‖_F 逐样本。门槛 1e-3（舍入之外还有互逆残差 ≤ 1e-4 乘运动占比和 e^{L_tot τ}）。超过门槛就报错停训（快照先写，留作证据）。另记诊断量“重锚缺陷”（第二段从预测帧的副本、按观测重建图谱接着预测），不参与判定。不改参数、梯度、模式和全局随机数。

## 2. 接入

- 变体：`PO_JEPA_STRUCTURE` 只接 `PO_JEPA_BOUNDED_EXPANSION=be`；和 B1、分段真值、粗尺度损失、一致性梯度不进画图部分、λ 取另一档、时间权重缩放互斥（它们都绑着现结构的时间支路或响应态）。和均衡分母、λ_⊥ = 1、规模档位可以一起开，后缀 `~lf` / `~lfd` 接在最后。
- 协议：动力学加 `lifted_flow`（on / drive），损失加 `time_consistency: structure`、`time_weight: 0`，画图部分前馈宽度按少掉（加上）的参数补回（`lifted_flow_feedforward`，在所有改宽度的合并之后算）。标定文件的 λ_t 不是 0（或空）时报错。
- 条件：只给 po_jepa_full、po_jepa_no_consistency 和标定；单项消融、rollout_sup、TF 等拒绝（比较用同档阶梯里的那条 TF）。calibrate-addon、check-addon、equal-step 在 run.py 外层和子进程里都拒绝。只设环境变量、没写参数时 run.py 拒绝。
- 任务表：`--stage scale-method --method lf` / `lfd`（先 S<档>-MC 标定再训练）；其余方法臂把它钉成 `--structure be`。`plan_v7._job_env`、`scale_table` 的开关清单、两份汇总的标签都接上了。
- 通用一致性（`generic_consistency._require_predictor`，补跑条件用）：“forward 恰好四个位置参数”的检查不再把只收关键字、有默认值的参数算进去（POJEPA.forward 多了 `operator`）；只收关键字但没有默认值的仍拒绝。
- 标定结果（calibration.json）只在 structure 时多记 `time_consistency`，默认时逐键不变（全量回归查出来的：第一版无条件写，默认路径会多一个键）。
- 工具：`state_ablation`、`truncation_check`、`segment_restart_check` 对 LF 模型明确拒绝（它们读画图门、固定的 B 场、或每次重启重建图谱）。

## 3. 参数配平（各档仍配同一个 TF）

| 档 | be | lf | lf-drive | TF（不变） |
|---|---|---|---|---|
| base | 228,165 | 228,228 | 228,096 | 228,064 |
| 1m | 1,037,661 | 1,037,332 | 1,037,764 | 1,037,848 |
| 3m | 3,143,973 | 3,143,566 | 3,143,234 | 3,139,072 |
| 10m | 10,032,069 | 10,031,513 | 10,032,901 | 10,020,048 |
| 30m | 30,459,525 | 30,455,802 | 30,457,538 | 30,454,160 |

变化量 = d·w + w + 1 + h_a·d（drive 再减 2h_β + h_β·d·m + d·m），补回前馈宽度 Δf = floor(Δ / (L(2w + 1)) + 1/2)。和现结构差都在 0.1% 内。

## 4. 验证（`tests/test_lf_lifted_flow.py`，42 项）

- 携带算子时整条输出 composed = direct：float32，切点在 0.25 周期网格上（二等分、1/4、3/4、2^k 等分 k = 1..3、三段），相对运动量的缺陷 < 1e-5（实测 5e-7～1e-6）。对照：现结构 > 1e-2；LF 下丢掉算子（副本重建图谱）缺陷大 100 倍以上。
- 零时长逐位恒等；重启 P_in(Ẑ_τ) = X_0 + Y_τ − Y_0 精确；流读出、T_res、B(Y)、β(λ) 各对独立写法；B 每步一次、读的就是这一步的当前状态场；上下文不存 X_0、右端自治。
- BE 界沿携带算子的三段滚动成立：潜在映射 X_0 ↦ Y_end 的增益（Lanczos）≤ Π(1 + hL_tot) ≤ e^{L_tot T}，权重放大 30 倍、头随机；这个映射就是真实滚动的潜在状态（P_in(Ẑ_end) 对照它）。
- 参数配平逐档、协议、标定文件名和 λ_t 检查、条件、run.py、任务环境、汇总标签、任务表、工具拒绝、训练每步 3 次 Φ、标定梯度不算时间支路、验证点自检的通过和失败。
- 故意改坏：见 §5。

## 5. 故意改坏（只跑本测试文件）

15 处，全部被抓到（第一轮 14 处；“T_res 丢掉 b₁”原来只有训练那项抓到、“协议不把 λ_t 占位值换成 0”没抓到，补了两处测试后复跑都抓到）：

| 改坏 | 抓到的测试 |
|---|---|
| W̄_y 上限 1.0 → 0.7 | bounded_maps_and_caps |
| 模态驱动变号 | modal_drive_…span_of_psi |
| 模态驱动输出层不零初始化 | lifted_parameters_and_names[drive]、modal_drive |
| T_res 丢掉 b₁ | token_residual_reads_only…、train_step |
| B 读的不是当前状态场（乘 0.9） | b_is_recomputed… |
| 擦除项乘 Z 而不是 Z − G(Y_0) | flow_readout、composed_equals_direct ×2、reanchoring |
| 锚点用 G(Y_t) | 同上 |
| 擦除门不满足半群（τ → √τ） | 同上 + validation_self_check |
| 预测上不挂算子 | composed_equals_direct、be_bound ×3 等 8 项 |
| 不核网格 | carried_operator_checks |
| prepare_query 不用携带的算子 | composed_equals_direct、be_bound 等 7 项 |
| drive 参数变化少算 d·m | lifted_parameters_and_names[drive]、parameter_parity[lf-drive] |
| 标定梯度仍算时间支路 | consistency_gradients… |
| 自检恒为通过 | validation_self_check… |
| 协议不把 λ_t 占位值换成 0 | variant_calibration_name_and_protocol ×2 |

## 6. 全量回归（合入前一次）

5103 个用例（排除 leval 跨版本那 1 个，单独跑）：5081 通过、22 失败。修掉 16 个和本段有关的：都是旧测试的登记表没跟上新增的可选项（损失字段 `time_consistency` 两处、任务行钉的 `--structure be`、通用一致性的 forward 签名检查、v4 标定替身的 loss 为 None），另查出标定结果默认时多写一个键（已改，见 §2）。其余 6 个：test_delivery 4 个是云端没有 CUDA 13.0（已知），test_droid_s08b 1 个是并行负载下的 TF 哈希（单跑通过，已知）。失败的文件改后重跑 60 项全过。

## 7. 没做的、留给下一步

- 没做表达力的试跑（规则：交出去之前不做一两个小时的试跑）。画图部分不再直接读当前帧和 τ 是方案里写明的主要风险，要在 Jerry 本机和现结构同预算比。
- 基线一处没动（Jerry 定：正式方法定了以后一次性改）。
- `tools/segment_restart_check.py` 等三个工具没有 LF 版本，只拒绝。

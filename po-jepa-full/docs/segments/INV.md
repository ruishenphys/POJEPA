# INV 读入读出互逆（方案一）+ SEG 分段真值监督开关 + 统一补训任务表

2026-11-30 · Jerry 决策卡定方案一“读入读出互逆”，取法 b 为主（a 作对照）；统一修订方案（项目文件 `unified-plan/2026-11-30_unified-fix-plan.md` §4.2、§3、§5，按 Codex UP1 修订过）把分段真值监督开关和一轮补训（Jerry 14:33 选全套）并进同一个分支 · 基于稳定化分支 seg/STAB-spectral-cap 的头 93bb882（STAB1-fix3 8b45b14 加一个文档提交，再并入 full-model 95432b3 = PR #30；STAB 是 PR #31，还没合入 full-model）· 分支 `seg/INV-readout-inverse`

这份文件是本段的说明和验收单，审核 agent 按 §6 逐条核对。设计推导在项目文件 `eval-protocol/2026-11-30_lossless-consistency-design.md`。

## 1. 目标与范围

K16c 残差读出下，一次 Φ 之后把预测的原始特征再读入（下一段的起点）得到 X_1 = P_in(Φ_τ(Z)) = X_0 + (Y_τ − Y_0)Mᵀ，M = W_in W_out。Xavier 初始化的两个独立矩阵 M ≠ I，每次重启都把潜在状态“读歪”一次；一致性损失和多段滚动都要重启，这一项在多段复合里累积。本段做三件事：

1. **互逆开关** `readout_inverse`（默认 off）：用参数化把 W_in W_out = I 变成硬约束，重启在 float32 舍入内无损（K16c 下 X_1 = Y_τ）。被换掉的只有上下文（图谱、A、B、F 的条件）。
2. **分段真值监督开关** `segment_truth_weight` β（默认 0）：总目标多一项 w(s)·β·L_JEPA(Φ_Π(Z), Z*)，Φ_Π(Z) 是时间一致性支路已经算好的分段终点 composed（不另做前向），只接 `po_jepa_full`、`po_jepa_space_only`、`transformer_consistency`。它是待测开关，不进主方法。
3. **统一补训任务表** `--stage c3-supp` 和给合作者的说明 `GPU_TASKS.md` §8l。先出第一波（`--batches W`，单独一份文件）：互逆 b + 上限 1（Jerry 同意加跑时再加上限 0.5）的 full × 3 场景，和上限无关的 TF+一致性 6 条；按统一方案 §4.1 事先写死的规则定下上限 c 后，再用 `--cap c` 出第一批 18、第二批 16 条（和第一波重合的 9 条逐字相同，run_jobs 当已完成跳过）。第一批分两段（统一方案 §4.2、§5）：先跑“只开上限”full × 3 和互逆 no_cons × 3（B1-D、B1-D2，加初判汇总 B1-G），回传后由 Jerry 初判互逆条目还跑不跑，再跑 2×2 剩下的 9 条（B1-D3）；第一波两个上限都失败时，等 Jerry 期间可以单出 `--batches CO`（只开上限 3 条，命令和第一批里的逐字相同）；第三批等 Jerry 二选一：3a 11 条或 3b 3 条。

不做：Lipschitz 假设的保证（互逆加谱上限只是设计目标，不是证明，见 §4.6）；默认变体的任何数值或格式；Transformer 结构；评测口径。

## 2. 定义

| 项 | 定义 |
|---|---|
| 参数化 | U = qr(A) 的 Q，每列乘 R 对角元的符号（U 唯一、随 A 光滑变化，和 A 的列正缩放无关）；S = diag(exp(s))。W_in = S Uᵀ，W_out = [U + (I − UUᵀ)G] S⁻¹，于是 W_in W_out = I |
| 取法 a | S = I、G = 0：W_in = Uᵀ、W_out = U。参数 `p_in.basis`（A [E,64]）、`p_in.bias`、`p_out.bias` |
| 取法 b（补训用） | S、G 都可学。参数 `p_in.basis`、`p_in.log_scale`（s [64]）、`p_in.bias`、`p_out.free`（G [E,64]）、`p_out.bias` |
| 数值 | float64 里做 QR 和合成，再转回 float32；‖W_in W_out − I‖_max 在 2–4e-7。满列秩检查：R 对角有 0 或非有限时报错 |
| 初始化 | 两次 Xavier 照常抽（随机数消耗和 off 相同，动力学参数逐位相同），A = 第一次的 W_inᵀ，第二次丢弃；(b) G = 0、s = ½·log(2E/(E+64))（E=1408 时 S ≈ 1.383，W_in 的行范数和 Xavier 同量级）；两个偏置 0 |
| 一次 Φ 内 | `prepare_query` 先经 `self.project_in(raw_z)`（单参数普通方法，内部现算 W_in）取 X，再算一次 (W_in, W_out) 存进 `QueryContext.projection`，两次读出共用其中的 W_out。每次 Φ 两次 QR，CPU 上约 2.5 ms × 2，相对一次 Φ 约 290 ms |
| 合同 | 只接残差读出（直接读出下重启多一个偏置常数）、Xavier 初始化（零初始化的 P_out 不是右逆）、E ≥ 64 |
| 参数量（E=1408） | off 227,617；b 227,681（+64，和参数匹配 TF 仍在 1% 内）；a 137,505（少了 G，预登记的 TF 候选都配不上，`run` 会在预登记处报 `capacity matching failed`，所以任务表只用 b） |
| 分段真值项 | L_seg = `rollout_supervision_loss(temporal, raw_target)`，temporal 是时间一致性支路同一次的预测（二等分 3 次 Φ、多段切分 1 + Σ 2^k 次 Φ，不变）；加进 total 的是 β·w(s)·L_seg。日志多 `segment_jepa`、`weighted_segment` 两格 |
| 取值 | `PO_JEPA_READOUT_INVERSE` ∈ {off, a, b}，`PO_JEPA_SEGMENT_TRUTH` ∈ {0, 1}；`run.py --readout-inverse / --segment-truth`。只接 v7 协议 |
| 变体记录 | 非默认时变体 dict 多 `readout_inverse` / `segment_truth`（字符串）。互逆改前向，进标定文件名（`~inva` / `~invb`，接在 `~sn..` 后面），要重新标定 λ；分段真值只改目标式，和 G14 的权重缩放同一写法，不进标定文件名（λ 沿用同一变体不加它时的标定），汇总分组接 `~st1`、结果目录名接 `-st1`；`calibrate`、`calibrate-addon`、`check-addon`、`sweep`、`equal-step` 一律拒绝 |
| 检查点 | `model_config.projection.readout_inverse`（off 时不写）、`loss_config.segment_truth_weight`（0 时不写）；三种互逆、加不加真值的检查点互相读不进来 |
| 观测 | 互逆或稳定化打开时，每个验证点写 `validations/<步>/readout_restart.json`（`readout_restart_snapshot_v1`）：实际 float32 有效矩阵的 ‖M − I‖（最大元、谱范数）、σ(W_in)、σ(W_out) 及乘积；互逆时 basis V 的 σ_min、σ_max、条件数、‖V‖_F（UP1 第 7、9 条：符号翻正只在 V 列满秩时连续；V 的整体尺度冗余、Adam 下会漂），U 的正交误差、S 的最小/最大/条件数、(I − UUᵀ)G 的谱范数和 F 范数；第一条验证轨迹起点 0、时长 1/2/4/8 上一次 raw 重启的相对误差 ‖P_in(Φ_τ(Z)) − (X_0 + Y_τ − Y_0)‖/‖Y_τ − Y_0‖。只读，不参与选点；出错只记 `error` |
| 默认 | 两项都关：p_in/p_out 仍是 nn.Linear，前向、梯度、随机数、参数名、检查点键、`job.json` 的变体字段、检查点里的配置快照、标定文件名逐位或逐键不变（和 f69e33f 的训练一步、前向、随机数状态逐位对照过）。不是所有产物都不变：`v4.yaml` 多了 β = 0 字段，协议字典和文件摘要会变；预登记里的源码摘要随任何代码改动都会变，旧结果的严格同版读取、跨版续训照旧要走 `--cross-version` 的配置快照核对 |

## 3. 改动

| 位置 | 改动 |
|---|---|
| `src/po_jepa/model.py` | `READOUT_INVERSES`、`ProjectionConfig.readout_inverse` 和合同；`inverse_projection_weights`、`INVERSE_INITIAL_LOG_SCALE`、`InverseReadIn`、`InverseReadOut`（只读的 `weight` 属性，`forward(x, weight=None)`；读出模块对读入模块只存普通引用，不进 state_dict）；`QueryContext.projection`；`POJEPA.projection_weights()`；两次读出用 `query.projection[1]`；`_project` 对 nn.Linear 路径不变 |
| `src/po_jepa/losses.py` | `LossConfig.segment_truth_weight = 0.0`（非负有限） |
| `src/po_jepa/rollout_supervision.py` | `segment_truth_term` |
| `src/po_jepa/runtime/training.py` | `_parameters` 按取法核参数名；`_model_config`、`_loss_config` 的默认值不进快照；`SEGMENT_TRUTH_LABELS`、`add_segment_truth`；`train_step` 接上 |
| `src/po_jepa/runtime/addon/conditions.py` | `transformer_consistency_step` 接上同一项；`observed_update` 用 `learning.loss_names` |
| `src/po_jepa/runtime/learning.py` | `SEGMENT_LOSS_NAMES`、`loss_names(config)` |
| `src/po_jepa/runtime/checks.py` | 两个环境变量和取值表；`v7_variant`、`variant_suffix`（`readout_inverse_suffix`）、`load_protocol`；`segment_truth_on`、`require_segment_truth_allowed`、`require_variant_allowed`（各入口原来调 `require_weight_scale_allowed` 的地方改调它）、`segment_truth_suffix` |
| `src/po_jepa/runtime/comparison.py` | `readout_inverse_on`、`readout_restart_snapshot`；`_selection` 写 `readout_restart.json` 并核参数和梯度没被改；`stability_snapshot` 的不受限谱范数也收互逆模块；预登记配不上时的报错写出参数量 |
| `workflow.py`、`v7jobs.py`、`addon/calibrate.py`、`addon/entry.py` | 改调 `require_variant_allowed` |
| `configs/train/v4.yaml` | `loss.segment_truth_weight: 0.0` |
| `run.py` | `--readout-inverse`、`--segment-truth`；分段真值下拒绝标定类命令和其他条件 |
| `tools/plan_v7.py` | `_job_env` 还原两个环境变量 |
| `tools/summarize_v7.py`、`tools/summarize_small_validation.py` | 分组后缀 `~inv{x}~st1`；标签第二段 `inv{x}`、接 `-st1` |
| `tools/make_small_validation_jobs.py` | 新阶段 `c3-supp`（必须写 `--batches` 和 `--cap`：`W --cap 1` 或 `W --cap 1,0.5` 单独一份文件；其余 `1,2,3a,3b --cap 1|0.5` 只用一个上限，3a、3b 互斥且都要带第一批），结果根 `results-small-validation/c3-supp/<变体>/`；TF+一致性种子 1703 在 DW、VdP 上用新代码重训，不复用 C-2 检查点（新代码的正式评测入口读不了旧版本检查点；重放 C-2 标定会覆盖克隆里同名的补跑标定） |
| `GPU_TASKS.md` | G18（§8l） |
| 测试 | 新 `tests/test_inv_readout_inverse.py`；`tests/test_model.py` 的 `QueryContext` 字段断言补 `projection` |

## 4. 取舍（审核时请判断）

1. **QR 加符号翻正，而不是极分解 U = A(AᵀA)^{-1/2}**：两者都光滑；QR 便宜、和 Xavier 初值的列空间一致。裸 Householder QR 的列符号随枢轴元符号翻（不连续），翻正后连续（测试里枢轴从 +1e-7 到 −1e-7，裸 Q 变 O(1)，U 变 < 1e-5）。
2. **G 平行于 U 的分量不进 W_out**：前向里它被投影掉，对它的梯度恒为 0；但 Adam 按坐标归一化，更新一般不留在 U 的正交补里，所以平行分量**会漂**（Codex INV1 的反例：首步沿 U 的更新约 2.7e-4）。它不改变精确的 W_out，只在它很大时放大有限精度下的抵消误差，所以验证点记 ‖UᵀG‖_F（`free_parallel_frobenius`），由第 11 条的有效域判定兜底。V 同理：U 只依赖 V 的列空间，V 的整体尺度（和列内的上三角混合）是冗余方向，梯度和它正交，但 Adam 的逐元素缩放会让 ‖V‖ 漂，U 的等效学习率随之变；所以验证点记录 ‖V‖_F 和 σ_min(V)。以后谁加权重衰减，会直接作用在这个冗余尺度上。
3. **每次 Φ 现算两次 QR，不缓存**：没有跨调用的状态，`project_in` 仍是单参数普通方法（`tools/segment_restart_check.py` 的 carry/carryz 会临时替换它）；两次 QR 对同一组参数是同一个确定计算。实测（E=1408、单线程 CPU）：一次有效矩阵前向 3.6 ms，前向加反向 7.4 ms；float32 参数下经 QR 传回 A、s、G 的梯度和全 float64 参考的相对误差 2e-8～4e-8（就是输出转 float32 的舍入）。
4. **`p_out.bias` 在残差读出里两次相消，梯度恒为 0**：和 off 时一样留着，参数名、计数、优化器分组照旧。
5. **取法 a 没有匹配的 TF**：只作对照，任务表不用；要用的话得另做参数匹配。
6. **不保证 Lipschitz 假设**：互逆去掉的是重启时“读歪”这一项；谱上限只压 F 的状态增益。注意力、上下文 g、图谱三条路没有约束，Φ 的放大倍数仍可大于 1。论文里只能写“设计目标”，不能写“满足”。
7. **冻结上下文对照**：第二段在同一个查询上下文里接着积分（`integrate_internal_continuation`），读出和直接预测逐位相同（时长是积分步长整数倍时；不对齐时积分网格不同）。所以互逆之后两支剩下的差只来自上下文重新锚定和积分网格不对齐。
8. **分段真值项复用时间一致性支路的 composed**：不多 Φ 调用，readout 计数不变；space_only 的时间一致性权重是 0，但支路照算（以前就这样），所以 space_only + β = 1 和 `po_jepa_rollout_sup` 取 λ_r = 1 是同一个目标式，单线程下一步更新逐位相同（测试核过）。
9. **分段真值不另标定**：λ_t、λ_s 沿用同一变体不加它时的标定，β 固定 1。所以 `-st1` 的根没有标定段，任务表把对应的不带 `-st1` 的根排在同一批或更早的批里。
10. **补训结果根放在 `c3-supp/` 下**：“只开上限”的根名 `dyadic-xavier-K16c-sn1` 和 `c3-stab` 相同，同放 `c3/` 会混在一起。
11. **互逆的有效域（INV-fix1，Codex INV1 第 1 条）**：精确算术里恒等，但前向用的是转回 float32 的 W_in、W_out，尺度 S 各分量差得越远，合成离 I 越远（E = 1408、d = 64、非零 G 实测：log S 在 ±1 内 ‖W_in W_out − I‖₂ ≈ 2e-7，±4 内 3e-5，±5 内 2e-4，±7 内 7e-3，±10 内 O(1)）。不裁剪 s（那是改参数域，要 Jerry 定），而是三处核这个量（`po_jepa.model.require_readout_inverse`）：每个验证点、同版读检查点（`training.load_training_checkpoint`，续训和评测）、跨版本读检查点（`addon.v7load.load_v7_selected`，Codex INV1-fix1 指出的缺口）。验证点上：超过 1e-4（重启失真的相对上界；不开互逆时这个量是 0.1～1）就让训练失败，这个检查点不存、不参与选点，`readout_restart.json` 照写、带 `identity_valid = false`；报错文字带“读入读出互逆精度失效”，`run_jobs.py` 当作确定性失败、不自动续训。QR 里 `diagonal == 0` 只拦精确秩亏，不是数值秩判定；近秩亏时梯度会很大，验证点记 V 的 σ_min 和条件数。CPU/CUDA 的 QR 列符号可以不同，翻正后对应同一个数学 U，但不保证逐位一致；CUDA 上没有核过（这里和 Codex 那边都没有 GPU）。
12. **任务行写全十个变体开关（INV-fix1，Codex INV1 第 2 条）**：`run.py` 对没写的开关沿用同名环境变量，以前省略关着的开关（off、0、none），机器上残留的 `PO_JEPA_*` 会被继承、写进名不副实的目录。现在关着的也写，环境变量和参数不同时 `run.py` 在启动前报错。

## 5. 对其他部分的影响

- 源码身份（`consumer_sources`）含 `model.py`、`training.py`、`comparison.py`、`checks.py` 等：合入前训练的结果在新代码下评测要加 `--cross-version`。
- `tools/segment_restart_check.py`（PR #30，诊断线程）：carry/carryz 替换 `model.project_in` 再调 `prepare_query` 的路径保留（测试 `test_project_in_stays_a_plain_single_argument_method`）。互逆开时 raw 重启和 carryz（以及 carry）在数学上相等：PR #30 合入后已加交叉核对 `test_segment_restart_check_raw_equals_carryz_only_with_the_inverse`（K16c、K 取满，a、b：相对差 ≤ 4e-6，门槛 1e-4；不开互逆时 0.85～1.95，门槛 > 1e-2）。
- 正式训练任务表 `tools/make_v8_jobs.py`、DROID 不带这两个开关（和 STAB 一样，另报）。
- `fixed_fourier`、`koopman`、`matched_transformer` 不收互逆（它们不是 POJEPA）；分段真值下建这些条件报错。

## 6. 验收单（审核 agent 逐条核）

1. 参数化：W_in W_out = I 在 float64 精确；float32 有效矩阵在尺度 S 相近时（初值处）在 1e-6 内，S 各分量差得远时按 S_i/S_j 放大，超出有效域（‖W_in W_out − I‖₂ > 1e-4）时验证点让训练失败（第 11 条）；U 的符号翻正是否让 U 在枢轴过零时连续；梯度是否经 QR 正确传回 A、s、G（gradcheck）；秩亏时是否报错。
2. 初始化：随机数消耗、动力学参数与 off 逐位相同；A、S、G、偏置的初值；参数名和数量（b = off + 64，a = off − 64E）。
3. 重启：(a)(b) 开时 K16c 与 K 取满下 ‖P_in(Φ_τ(Z)) − Y_τ‖/‖Y_τ − Y_0‖ 在 1e-5 内，关时不为零；一次 Φ 的两次读出用同一个 W_out；读出次数（hook 计数）不变。
4. 默认关闭时：前向、梯度、随机数、参数名、检查点键、`job.json` 的变体字段、配置快照、标定文件名是否与 f69e33f 逐位或逐键相同（协议字典、预登记的源码摘要按设计会变）。
5. 变体管线：环境变量 → `v7_variant` → `load_protocol` → 模型和损失配置 → 检查点快照；后缀和标签在 `checks`、`summarize_v7`、`summarize_small_validation`、任务表四处一致；`_job_env` 还原后评测工具建出的模型带互逆、损失带 β；不同取法、加不加真值的检查点互相读不进来；`resume` 后仍带两项。
6. 分段真值：只在三个条件上可建；标定类命令全部拒绝（`run.py` 和子进程两层）；总目标 = 原 total + w(s)·β·L_seg；日志键；TF 一致性用的是 generic 支路的同一个 composed；space_only + β = 1 与 rollout_sup λ_r = 1 等价。
7. `readout_restart_snapshot` 只读（参数、梯度、模式、全局随机数），值和独立算法一致，出错只记录。
8. `c3-supp` 任务表：训练格子和统一方案 §4.1、§5 一致（第一波 3 或 6 + TF 6；第一批 18、第二批 16、3a 11、3b 3，两个上限各一套，只用定下的那个）；第一波和其余各批重合的命令逐字相同（否则会重训）；第一波后加 0.5 重新生成时上限 1 的命令序号不变；第一批初判关卡那一组（只开上限 full、互逆 no_cons，加第一波的互逆 full）是否排在 2×2 剩下的 9 条之前、自成一段；CO 是否和第一批里的命令逐字相同；每条命令带全结构参数；`-st1` 只出现在训练（和它读的结果）上，不出现在标定、检查、同步数对照；第二、三批是否依赖第一批的标定（第三批不带第一批、3a 和 3b 同出都拒绝）；带上后一批重新生成时前面批次的命令逐字不变；输出路径和以前各批不重叠；TF 根依赖 C-2 克隆里的补跑标定。`GPU_TASKS.md` §8l 的命令能否照抄执行。
9. 文档和注释里有没有把“互逆 + 谱上限”写成满足 Lipschitz 假设，或把互逆写成稳定手段（它只保证重启保真；统一方案线程 11-30 在 7 个没按互逆训练过的旧检查点上把读出换成读入的右逆，局部放大不降，DW 升到 2～9 倍）。

## 7. 验证记录

级别 CPU（没有 GPU 试跑）。新测试 72 个（按收集到的用例计）；故意改坏 15 处的结果、相关旧测试和全量回归见提交说明和交接。默认关闭和 f69e33f 逐位对照（基底后来换成 8b45b14 = STAB1-fix3，src 里只改了注释、可执行语句的语法树不变）：E=32 小模型二等分、多段切分各一步训练的损失、全部参数、随机数状态和前向输出逐位相同。

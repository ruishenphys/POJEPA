# WMS-c：CEM 规划接到预测器上，以及规划评测的预登记

2026-12-16。分支 `seg/WMS-c-cem-planning`，开在 `seg/WMS-a-data-encode` 90c8c2d 上。只新增文件：
`src/po_jepa/wms/planning.py`（规划、上游环境接入、回合表、结果文件）、`src/po_jepa/wms/planning_report.py`（汇总和判定）、
`tests/test_wms_planning.py`、本文件。P9 总方案在项目文件 `unified-plan/stage2-planning/2026-12-16_p9-jepa-wms-plan.md`。

**§4 是预登记，写于任何规划结果出来之前。改它要在结果出来前改，并在 §6 记一笔。**

## 1. 上游协议（facebookresearch/jepa-wms @ 13cf1d9，逐条读代码核过）

| 项 | 值 | 出处 |
|---|---|---|
| 规划器 | CEM：μ₀ = 0、σ₀ = 1；每轮 300 个样本 μ + σ·ε，第 0 个样本换成 μ；取代价最小的 10 个；μ、σ ← 精英的均值、无偏标准差；动量 0；不截断 | `planning/planning/planner.py::CEMPlanner` |
| 轮数、视野 | 30 轮，视野 6 个模型步，执行 6 步 | `configs/evals/simu_env_planning/{pt,wall,mz}/jepa-wm/*.yaml` |
| 搜索空间 | 每个模型步 10 维 = 5 个环境步 × 2 维（上游归一化后的动作），按 `"t (f d) -> (t f) d"` 展开成 30 个环境动作 | `plan_evaluator.unroll_agent` |
| 回合长度 | `max_episode_steps = frameskip × goal_H = 30` 个环境步，一次规划正好走完，相当于开环一次规划 | `envs/init.py::make_env` |
| 代价 | 最后一步预测特征和目标特征差的平方，逐元素取均值；本体感受项 α = 0.1（我们 no-prop，没有这一项） | `planning/planning/objectives.py::ReprTargetDistMPCObjective` |
| 目标 | Push-T：从上游 val 抽一段 31 帧，起点状态下重放 30 个专家动作，终点就是目标。Wall、PointMaze：`sample_random_init_goal_states(ep_seed)`，先 prepare 目标、再 prepare 起点 | `plan_evaluator.set_episode` |
| 成功 | 最后一步的状态：Push-T 推杆和 T 的位置差 < 20 且角差 < π/9；Wall 位置差 < 4.5；PointMaze 位置差 < 0.5 | 各 `*_gym_wrap.eval_state` |
| 回合 | 96 个；seed 1；单机 8 卡，rank r 负责回合 [12r, 12r+12)，`local_seed = 1 + 6000r`，`ep_seed = (ls² + ep·ls) mod (2³² − 2)` | `eval.py`、`planning/utils.py::compute_task_distribution` |

## 2. 实现

- 回合表 `planning.episode_table()` 按上面的公式复刻 96 个 `ep_seed`。Wall、PointMaze 的起点和目标只由 `ep_seed` 决定（`np.random.RandomState(seed)`），所以和上游 8 卡跑出来的 96 个回合逐个相同。Push-T 的 (val 轨迹, 起点) 用 `pusht_dset_draws()` 复刻：每个 rank 一个 CPU 生成器，种子是 local_seed，按回合顺序抽，和上游 `agent.local_generator` 的调用次序相同。
- 环境从钉死在 13cf1d9 的上游 checkout 导入（`import_upstream` 会核提交号），套法和上游 `init.make_env` 相同：`<环境>_gym_wrap.make_env → TensorWrapper → PixelWrapper`，单帧、224。PointMaze 要 MuJoCo 2.1、mujoco-py 和 d4rl；装不上就报错，Push-T、Wall 照常跑。
- 模型只调本仓库统一的接口 `model(raw [B,256,1408], controls, duration, grid)`，和 DROID 规划、其余评测轴相同。一个候选 [H, 10] 就是 5H 段控制，每段 1/5 个周期，duration = H，一次前向得到第 H 步的预测。三臂（A1 LF、A3 TF、A6 JEPA-WM）用同一个 60 维搜索空间、同一串噪声。JEPA-WM 臂由 WMS-b 包装：同一周期的 5 段按 [a0x, a0y, …, a4x, a4y] 拼成 10 维，内部自回归 H 步，不取平均。加载用 WMS-b 的 `po_jepa.wms.training.load_for_planning(arm, run_dir, device)`。
- 观测编码复用 WMS-a 的 `RowEncoder`：224 放大到 256，Push-T 和 PointMaze 用两帧（pair），Wall 用单帧复制。
- 结果文件：`<out>/<env>/<臂>/seed<k>/<代价>/episodes/epNNN.json`，参照行写在 `<out>/<env>/<random|zero>/`。每个回合一个文件，可以断点续跑，也可以按 `--episodes lo:hi` 分片。`run.json` 记身份、CEM 配置和源文件 SHA；身份不一致就拒绝续写。

## 3. 和上游的差别

1. **代价在 LN 空间算（改了方案 §3 第 5 条）。** JEPA-WM 臂的输出已经过 LayerNorm（`ac_baseline.ACPredictor`），在原始特征上算 L2 对它不成立。所以主代价 `ln_l2` = 两侧做无仿射 LN（eps 1e-5，和训练用的 JEPA 距离相同）后，逐元素平方的均值，公式和上游 L2 一样，只是换到三臂都在预测的那个空间里。次代价 `ln_l1` 就是 `losses.jepa_distance` 的逐样本值。
2. **CEM 噪声。** 在 CPU 上按 sha256(环境, 回合) 的种子生成。同一回合上，所有臂、所有训练种子用同一串噪声（共同随机数，配对）。上游是每个 rank 一个 GPU 生成器，逐位复现不了。精英按稳定排序取，上游用 `torch.topk`，只在代价完全相等时才有区别。
3. **截断。** 样本超出 ControlSpec 的界（归一化后 ±12σ）就截到界内并计数。上游不截断；σ₀ = 1 时这种情况实际上不会出现，计数写进结果。
4. **两帧编码的起点和目标。** 起点没有前一帧，用同一帧两份；WMS-a 规定 f < 5 时也是这样，和上游 reset 时重复首帧一致。Push-T 的目标取专家重放的第 25、30 帧，是真实的前一帧；random_state 的目标没有历史，用同一帧两份。上游的编码器只看一帧。
5. **随机数。** 每个回合开始时，把 Python、NumPy、torch 的全局随机数都设成 ep_seed，这样回合可以任意分片，结果和顺序无关。三个环境的单步都不读全局随机数，所以这不改变环境的行为。上游只在开头设一次 seed。
6. **Push-T 的形状。** 上游 val 目录有 `shapes.pkl` 就读它，没有就全部按 "T" 处理。读法和上游 `PushTDataset` 相同，用的是不允许任何全局对象的 unpickler。

## 4. 预登记：规划评测的比较口径

**目的。** 检验第一篇的规划主张：“一致性结构加上我们的方法学到更好的动力学，更好的动力学带来更好的规划”。这一段只回答规划这一半。动力学更好的证据来自 Stage 1（考卷、换步长、换网格），这里另记一个机制读数（§4.6），不作为判定条件。

### 4.1 比较哪些臂

- 训练臂：A1 `lf`（我们的完整方法）、A3 `tf`（同预算 Transformer）、A6 `jepa_wm`（JEPA-WM 配方参数匹配版：AdaLN、2 步滚动、同一编码器重训）。三臂的参数量、训练数据（WMS-a 的 train 划分）、训练步数和检查点选点规则（WMS-a 的 selection 划分）都由 WMS-b 定，并且在看任何规划结果之前定死。
- 参照行（不训练）：`random`，每个回合 30 个 i.i.d. N(0,1) 的归一化动作；`zero`，物理动作全是 0。
- 只引用、不参与判定：上游官方 JEPA-WM、DINO-WM 检查点的论文数字（编码器是 DINOv2-S），单列并注明编码器不同。

### 4.2 回合、配对和种子

- 每个环境 96 个回合，用 §2 的回合表。所有臂、所有训练种子、两个参照行都在同一组回合上评测，起点、目标和 CEM 噪声都相同。**回合是配对单位。**
- 训练种子：完整版每臂 3 个（编号 0、1、2），最小版 2 个（0、1）。种子数在开训前定，不因结果增减。某个种子训练失败（发散或崩溃）要照实报告，用剩下的种子判定；少于 2 个种子的对比不判输赢。
- 规划超参数固定为上游值（§1），不在规划回合上调任何东西，包括 CEM 参数、代价和执行步数。

### 4.3 主指标和主对比

- 主指标：每个环境、每个臂的成功率 p̂ = 所有训练种子和 96 个回合上成功的比例。成功判据用环境自带的 `eval_state`，看最后一步的状态。主代价是 `ln_l2`。
- 主对比族：{A1 − A3，A1 − A6} × 能跑的环境，最多 6 项。如果 PointMaze 装不上，就是 4 项，并照实写明。
- 统计：每项对比的 D = A1 成功率 − 基线成功率，先在种子上平均，再在回合上平均。做配对 bootstrap：有放回地重抽 96 个回合，所有种子用同一组下标，重抽 10000 次，生成器 `default_rng(20261216)`。报 95% 百分位区间，双侧 p = min(1, 2·min(P*(D* ≤ 0), P*(D* ≥ 0)))。全族用 Holm 校正，α = 0.05。
- 每项对比的判法：
  - **赢**：Holm 拒绝，D > 0，并且每个训练种子各自的 D_s 也大于 0（种子按编号配对）。
  - **输**：Holm 拒绝，D < 0，并且每个 D_s 都小于 0。
  - **不定**：其余情况。

### 4.4 有信息的环境

如果所有训练臂都和随机动作分不开，这个环境就测不出规划能力。规定：至少有一个训练臂相对 `random` 行的配对 bootstrap 95% 区间下界大于 0（不做多重校正），这个环境才算**有信息**。不满足的环境照实报，但不计入 §4.5 的赢数。输则在任何环境都算。

### 4.5 总判定（规划这一半的主张）

| 判定 | 条件 |
|---|---|
| 支持 | 有信息的环境至少 2 个；其中至少 2 个环境里，A1 对 A3、对 A6 都赢；任何环境的任何对比都没有输 |
| 部分支持 | 没有输；在有信息的环境里至少赢一项 |
| 不支持 | 既没有赢，也没有输 |
| 反向 | 有输，没有赢 |
| 混合 | 既有赢，又有输 |
| 无法判定 | 有信息的环境少于 2 个，只作描述 |

结果出来后，论文只能用这一档的措辞。“支持”写“在规划任务上更好”；“部分支持”要写明是哪个环境、对哪个基线；其余各档不写规划上更好。

### 4.6 次要读数（报告，不进判定）

1. **终点位置差**：成功判据里的位置分量。Push-T 还报角差。用同样的配对 bootstrap，不做多重校正。
2. **机制读数**：每个回合记三个距离：按计划动作预测的终点到目标、实际到达的终点到目标、预测终点到实际终点。实际终点用同一个编码器编码，两种代价都记。“预测终点到实际终点”就是模型在自己选的动作上的动力学误差。只有当 A1 在同一环境里这一项也显著小于基线（配对 bootstrap 区间不含 0），论文才可以写“A1 的规划优势伴随更准的动力学”。
3. **代价稳健性**：用 `ln_l1` 做代价再跑一遍，套同样的判法，单列报告。算力不够可以不跑，但只要跑了，就不管结果如何都要报。
4. 描述性的：A3 对 A6、各臂对 `zero` 行、每个种子的成功率、Wilson 区间、CEM 每轮的最小代价曲线、截断计数（预期为 0）。

### 4.7 效力

96 个回合 × 2–3 个种子，成功率相差 10 个百分点左右时，配对检验不一定能过 Holm。这是上游协议固定回合数带来的限制；我们不为了效力改回合数，结果按 §4.5 照实判。

## 5. 验证

五级口径：实现完成 ✓；CPU 验证 ✓（Wall、Push-T）；目标设备 ✗；正式实验 ✗；科学结论 ✗。

- `tests/test_wms_planning.py` 21 项全过（有上游仓库时；没有时 14 过 7 跳过）。WMS-a 的 15 项照旧全过。
- 上游金标准（测试里直接从 jepa-wms@13cf1d9 取函数对照）：回合种子公式和任务分配、Push-T dset 抽轨迹和偏移、ReprTargetDistMPCObjective 的 L2、CEMPlanner 逐位一致（同一生成器、同一代价）。
- 真实环境冒烟（CPU、假编码器）：Wall 零动作停在原地、目标顺序对；Push-T 把专家动作当计划执行能到达目标，成功判据返回真。
- 故意改坏 15 处全被抓到：种子公式、种子偏移、生成器共用、偏移范围、段顺序、反归一化、目标不做 LN、不含均值样本、有偏 std、取最差精英、prepare 顺序、Push-T 不回起点、看第一步判成功、Bonferroni 代替 Holm、不要求种子同号。
- 没验证：PointMaze（要 mujoco-py、d4rl、MuJoCo 2.1，这台机器装不上）；真 V-JEPA 2.1 编码；WMS-b 的真实三臂（等 `load_for_planning` 合入）。

## 6. 预登记改动记录

- 2026-12-16 初版（任何规划结果之前）。

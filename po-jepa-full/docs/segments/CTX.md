# CTX：经典力学联合训练与上下文推断参数（`--scene-context`、`--time-input`、`--mixture`）

分支 `seg/CTX-scene-context`，基于 full-model e5bd5cf。方案：`unified-plan/unified-physics-operator/2026-12-15_unified-physics-operator-plan.md` §4.4、§4.6，`2026-12-15_one-line-commuting-diagram.md` §2.5。这段代码会影响正式实验数值（前向、数据、标定），请按数学和实现两方面审。

| 开关 | 命令行 / 环境变量 | 改什么 | 标定 | 条件 | 标签 |
|---|---|---|---|---|---|
| 场景上下文 | `--scene-context {0,4,8}` / `PO_JEPA_SCENE_CONTEXT` | 起点前 K 帧和动作 → ξ，调 ω、γ、动作增益 s_G、B 的尺度 s_B | 重新标定（进文件名） | po_jepa_full、po_jepa_no_consistency、matched_transformer | `~ctx4` / `~ctx8` |
| 时间输入 | `--time-input {off,on}` / `PO_JEPA_TIME_INPUT` | 同一组调制量多读绝对时间 φ(t) | 同上 | 同上 | `~tin` |
| 混合数据 | `--mixture NAME` / `PO_JEPA_MIXTURE` | 训练、验证、σ_z 标定在 `configs/mixture/NAME.yaml` 的各数据集上混着做 | 整份混合数据标一次，文件名用 `mix-NAME` | 同上 | 预登记 `mixture` 键 |

三个开关都只接 `--structure lf / lf-drive`（ξ 和时间原点挂在 LF 的携带算子上往下传）。**默认（0 / off / 不设）时变体 dict、协议、预登记里都没有新键，不建任何新模块，观测上不挂任何属性，`torch.cat`、`index_select`、池化逐位不变**；旧测试照旧通过，两处登记测试（DynamicsConfig、DynamicsContext 的字段清单）按新增的可选项更新。

## 1. 实现（数学写在 `src/po_jepa/scene_context.py` 的模块说明里）

- **ξ（`SceneEncoder`）**：h_j = W_p Z_j；第 j 个转移的槽 e_j = SiLU(W_e[h_{j+1}, h_{j+1} − h_j, a_j])，在 token 上取均值；另加一个恒有效的静态槽（只看起点帧）；在有效槽上平均，ξ = W_ξ ē（8 维）。t0 < K 时缺的帧补零、记无效，不进平均。只读起点及以前的帧和已下达的动作。
- **调制（`SceneModulation`）**：c(t) = [ξ, φ(t)]，φ(t) = [t/32, sin/cos(2πt/P)，P = 8,16,32,64]。g = W_g c 接进条件网络原来恒为 0 的 g 入口（A 的 ω、γ；γ ≥ γ₀ 照旧）。(u_G, u_B) = MLP(c)，s_G = exp(u_G) 乘模态驱动 β(λ)a（动作搬运 TRN 开着时也乘搬运速度 v = G a），s_B = 2·sigmoid(u_B) 乘 B(Y_t)a。
- **初值中性**：W_g 的 ξ 列零初始化，时间列 Xavier（不偏向“规律不随时间变”）；MLP 输出层零初始化，s_G = s_B = 1。
- **BE 预算不变**：s_B < 2，B 两层的上限各乘 1/√2，所以 s_B·B 的 Lipschitz 常数仍 ≤ action_path_budget。代价是初值时 B 的上限比不开时小：上限起作用时输出和不开时有一点差（测试里相对运动量 < 1e-3）。g、s_G 不读状态，不占预算。
- **时间**：开着时在每个积分子步的起点 t0 + 子步起点重算 A、s_G、s_B（`ModalDynamics.at_time`），分段常值，和 B(Y_t) 每步重算同一阶。
- **携带**：ξ 推断一次，和图谱一起挂在 `CarriedOperator.scene` 上（`SceneSchedule`），预测上挂的时间原点挪到 t0 + τ。接着预测时用同一个 ξ 和正确的绝对时间，所以在 0.25 周期网格上“分段 = 直接”照旧按构造成立。
- **观测怎样带上下文**：数据读入时（`runtime/scene_data.py`，另读同一份已核验的缓存，`cache.py` 源码锁定不改）把 `SceneObservation` 挂在起点帧张量上（属性 `_po_jepa_scene_observation`）。`cat_observations`、`select_rows`、`geometry.apply_spatial_transfer` 一并拼接、取行、池化。开关开着而观测没带上下文时直接报错。
- **TF**：同规格的 SceneEncoder，加两个无偏置线性层，把 ξ 和 φ(t0) 加到空间 token 上；预测上挂 (ξ, t0 + τ)，接着预测时沿用。原有参数的初值不变。参数配平：lf-drive 228,096 对 228,064；ctx4 252,890 对 252,504；ctx8+tin 253,754 对 253,080（都在 1% 内）。
- **混合数据**：`configs/mixture/classical9.yaml` 有 9 个数据集（9 个经典力学场景各一个，物理参数逐轨迹随机 `prand=train`），每个 2000 条，测试段 1800–1999（第 6、7 节）。第一个数据集是锚，`--system/--variant/--trajectories` 要写它（`--system double_well --variant prand=train --trajectories 2000`）。特征放在 `<features-root>/<数据集标签>/`。
  - 训练序列每行先均匀抽数据集，再照旧抽编号、起点和时长（`MixtureWindowQuery`）。
  - 验证集每个数据集取 max(1, 20 // 数据集数) 条，起点和时长照旧。
  - σ_z 在各数据集上合在一起取中位数。
  - 预登记写混合数据的名字、数据集、清单 SHA 和“假阻尼”读数。
- **阳性对照**：双势阱 `tilt_drift=A`，tilt(t) = tilt + A·sin(2πt/8 s)，RK4 四个阶段各取自己的时刻。A = 0 时走原路径，逐位不变。带漂移时，不带时刻的右端 `vfield` 直接拒绝。

## 2. 验证
- `tests/test_ctx_scene_context.py` 49 项（最初 41 项，CTX1-fix1 加了检查点、稳定性快照、混合数据预检和评测 8 项，见第 5 节），覆盖：
  - 关时不建也不挂；初值中性；只开上下文时初值和不开只差 B 上限。
  - 分段 = 直接：上下文加时间、lf 和 lf-drive、二等分和 2^k 等分，缺陷 < 1e-5。
  - 用错时间原点、换上下文时输出会变。
  - 缺上下文、帧数不符、换模型时都会报错。
  - 拼接、取行、池化时上下文跟着走。
  - 编码器对照独立写法；无效槽不进平均。
  - BE 界：s_B 顶到 2、权重放大后，三段携带滚动的增益 ≤ Π(1 + hL)。
  - s_B、s_G 只乘各自那一条路径。
  - TF 读上下文并携带。
  - tilt_drift 的右端和 RK4 阶段时刻都对照独立写法。
  - 混合数据：清单、scoped、抽样（关时和原写法逐个相同）、验证、分发、标定名、门、σ_z。
  - 变体、协议、run.py、任务环境；数据读入时 t0 < K 的帧补零。
  - L 规则：表和 json 一致、13 个场景齐全、各场景的 L、混合数据取最大、协议只差 L、预登记、门、run.py。
- 故意改坏 18 处（编码器、调制、携带、时间重算、B 上限、两个尺度、数据读入、混合抽样、漂移、L 规则 3 处），18 处都被抓到。
- 相关旧测试 1458 项通过。

## 3. 没做的、要注意的
- 混合数据下的正式测试评测已按数据集分派（第 5 节）：每个数据集用它自己的完整测试索引，结果按数据集分开。逐场景的物理检验交给物理考卷线程。
  - 还没做：真实混合缓存的贯通验收（现有测试替换了窗口读取和指标计算）；评测范围要不要抽样（口径，要 Jerry 定）。
  - 其余直接调 `approved_cache_metadata` 或构造普通 `EvaluationQuery` 的工具（action_check、long_rollout、space_eval、timing_eval、d4、spectral_gap、state_readout 等）在混合数据下会明确报错，还不支持混合数据。
- 9×2000 的编码约 430 GB（fp16），等编码器定下来再做。
- t0 < K 的起点上下文不全，结果要按起点分开报。
- 混合数据下，BE 的 L 要不小于全族的最大发散率，见第 4 节。

## 4. BE 预算 L 的仿真器规则（`--expansion-budget-rule sim`，Jerry 2026-12-15 11:06 卡上定）
- **规则**：L = max(0.4, 1.2 × r_max)，进位到 0.01。r_max 是训练数据里各数据集发散率的最大值；混合数据取各数据集的最大值，单个数据集就是它自己。规则在训练前写死，只读仿真器，不看任何模型结果。
- **发散率怎么量**（`tools/lyapunov_budget.py`，表头写明了 δ 和方法）：
  - 每个数据集沿训练段等距取 4 条轨迹。在真实状态上用中心差分求一 tick 流映射的雅可比，坐标按每个状态坐标的标准差标准化。
  - 取 8 tick 窗口的 log σ_max(J_{k+7}⋯J_k)/8，所有窗口取最大值。
  - 单 tick 的值强烈依赖坐标：无阻尼弹簧链 1 tick 就到 0.5，那是旋转的剪切，不是发散。所以按 BE 的口径（时长 T 上增益 ≤ e^{LT}）取 8 tick。
  - 可续算状态是高维场的（wave、gray_scott，32770 维）不建整个雅可比，在 8 tick 上做块幂迭代，迭代到相邻两轮的估计变化 < 1%（最多 11 轮），轮数记在表里，也写进预登记。
    - 这只是 σ_max 的下界，而且可能差得很远（CTX1 Codex 附注）：有限差分的仿真器给不出 Jᵀ 乘积，只能迭代 M 本身，收敛到的是主特征值的模，不是最大奇异值。非正规的 M 可以差很多，例如 M = I + 100·e₁e₂ᵀ 迭代得 1，真值 100。
    - Gray–Scott 迭代收敛到 0.226，低于让 L 离开 0.4 的 0.333。但因为是下界，单独训练这些场的 L = 0.4 只是暂定值。要得到真值得写伴随（或把仿真器搬到 torch 上求 vjp）。
    - 波动在 classical9 里，改用精确 σ_max（Codex CTX3 P2-1：幂迭代的 0.017 低估了 25 倍以上）。源位置 p 固定时一步传播对场是线性的，J_T 限在场上就是逐 Fourier 模的 2×2 传播子（取自 `Wave.propagate`），转置也逐模精确；源位置那两列用中心差分。在这个线性算子上用 scipy `svds` 求 σ_max（`tools/lyapunov_budget.py` 的 `wave_rates`，32 条轨迹，`wave_prand_exact_lyapunov.json`）。
      - 口径（Codex CTX4 P2-1，按登记的“完整状态、逐坐标标准化”不变；待 Jerry 卡片确认）：源位置 p 随动作移动、每个子步参与强迫，帧上画成品红圆环，是观测状态的一部分，所以连 p 一起扰动，取 1.0546，混合的 L 变成 **1.27**（由波动决定，不再是弹球）。
      - 固定 p 的轨迹、只扰动场是 0.4224（条件发散率，L 会是 0.86），作为附带结果保留。两个数都记在源文件里（`std_field_only`、`std`），表里 `exact_sigma_max` 登记读哪个键。
      - 固定参数的波动字符串和 Gray–Scott 仍是幂迭代的下界（不在 classical9 里）。
  - advection_diffusion 是线性的傅里叶乘子，|·| ≤ 1，按解析值记 0。
  - 有碰撞、摩擦的场景（弹球、推方块）在接触处流不连续，无穷小意义下的发散率不存在（扰动越小越大）。按全项目口径（2026-12-15 11:56），这些场景改用 δ = 1e-2（标准化单位）的有限扰动发散率。δ 是固定尺度：在 DW 上约半个像素，远小于考卷要分辨的定律误差，又高于仿真器接触处的数值底（不是感知底：干净合成场景的感知底随拟合库变大一直下降，2026-12-15 13:38 改的理由）：每个 8 tick 窗口取 8 个随机方向，取最大放大。
    - 光滑场景两种量法一致：单摆差 +3.7%，小车摆差 −0.2%（小车摆的轨道缓冲是软弹簧，不算硬碰撞，照用中心差分）。
    - 弹球用有限扰动反而比中心差分大（0.48/0.31/0.29 → 0.53/0.62/0.57），因为 1e-6 的扰动跨不过碰撞。
- **表**：`configs/expansion_budget/simulator_rates.yaml`，源数据是同目录的 json，表里记了它们的 SHA。13 个场景都有，测试核对表和 json 一致。
  - 第 13 个场景 MuJoCo 桌面沙盒（`tabletop~tubelet=pair`，合入 full-model df15149 后登记）用沙盒自己量的有限扰动发散率：`tabletop_flow_divergence.json`（项目文件夹 `unified-plan/mujoco-tabletop/flow_divergence.json` 的拷贝）的 `budget_rule` 键，train 族 δ = 1e-2、6 个方向、4 条轨迹。现在按 TT3 的新物理（full-model 61b6704：每 tick 0.125 s、推杆有限力）：8 tick 最大 0.824 → L = 0.99（每 tick，沙盒的 tick 是 0.125 s）。以前 0.927 → 1.12（TT1-fix1，0.25 s tick），再以前 0.877 → 1.06。
  - 表里 `external` 段记源文件、SHA、读的键和设置，测试按键从源文件读值核对，不写死。留出族（ood_*）是测试集，不进表。
- **结果**：单摆 0.77～0.78，小车摆 0.51～0.58，弹球 0.65～0.75，桌面沙盒 0.99，经典力学混合 1.27（PRAND 版，波动决定，第 7 节；以前固定参数版是 0.78），其余场景 0.4。
- **放在哪里**：
  - 进变体键 `expansion_budget_rule`、标定文件名后缀 `~Lsim`（接在最后）和协议的 `model.dynamics.expansion_budget`。
  - 进预登记 `expansion_budget_rule`：规则、算出的 L、各训练数据集的发散率，以及表里每个场景单独训练时的 L。
  - 任务环境（`plan_v7`）。
  - 关时（fixed）变体、协议、预登记都没有这个键，逐位不变。
  - 只接限放大主结构（`--bounded-expansion be`）。
- **注意**：L 同时是 T_res 和 T_att 的系数上限，(γ₀ + (1−θ)L)·T_res + θL·T_att。所以提高 L 不只是允许更快发散，也放大了非线性项和跨 token 项的上限，效果要等正式训练才知道。

## 5. CTX1 审核后的修改（Codex 2026-12-15，结论“需修改”，CTX1-fix1）
- **检查点**：`scene_modulation="off"` 不进 `model_config`（以前的检查点逐键不变）。开时写 `projection.scene`（帧数、时间开关、ξ 和编码器宽度）。ctx4 和 ctx8 的参数形状相同，只靠这个键才不会互相读错。TF 检查点同样：开时写 `scene` 键，读时核对。
- **混合数据的缓存核验**：`data.cache_identity` 逐个数据集在 `scoped` 里核 `<root>/<tag>`，任务预检和完整预检都用它。混合数据下在 `scoped` 外调 `approved_cache_metadata` 直接报错，以前会把混合根目录当成一个数据集去读。
- **混合数据的测试评测**：`build_index` 逐个数据集取完整测试索引，查询类型是 `MixtureEvaluationQuery`，多带一个 dataset。
  - 窗口在 `scoped` 里从 `<root>/<tag>` 读；donor 在同一个数据集里配。
  - 结果键、分组都带数据集，不同数据集的距离不混池；逐轨迹文件写在 `trajectories/<tag>/`。
  - 普通查询在混合数据下直接拒绝；分布外评测（transfer）在混合数据下还没定义，也拒绝。
  - **成本**：完整评测是单数据集的 9 倍（2000 条的数据集每个约 11000 个查询，按测试段 200 条 × 2 起点 × 时长算）。另外 `EvaluationQuery.key` 每次都重读协议（约 0.1 s），光核键就要几个小时。这两件留给任务行生成那一段：评测范围是否抽样属于口径，要 Jerry 定。
- **任务行**：`job.json` 写 `mixture` 键（dataset 仍是锚数据集），`plan_v7._job_env` 读回 `PO_JEPA_MIXTURE`。
- **稳定性观测里的“只来自图谱”**（CTX1-fix1 复审 P2）：开上下文时 `graph_response` 固定 ξ 和起点时间（`_fixed_scene`，用 z 上推断的那份日程），只让图谱重建；ξ 随扰动重新推断的同一量另记 `scene_graph_response`（d 读入看不见，但会经 SceneEncoder 改 ξ）。`latent_fd_gain` 是完整映射，含 ξ 的重新推断，记在 `latent_fd_scene`。关时没有这些键。
- **稳定性观测**：BE 快照的潜在映射带主预测同一份调制日程（ξ 从 raw 推断一次，和图谱一样固定）。以前漏传，latent 一项整段报错。
  - 扰动后的输入重新挂上场景观测，涉及 power_gain、jacobian_gain 和两项有限差分；完整映射里 ξ 随扰动后的起点帧重新推断。
  - 开 CTX 时 g 的列算活参数。
  - LF 快照的重新锚定诊断要预测帧之前的真实上下文，开 CTX 时不量，记下原因。
- **校验**：`SceneSchedule` 构造时就核：起点时间是有限、无梯度的 CPU float64 [B]；ξ 恰在模块读 ξ 时给出，是有限 float32、在模块设备上。上下文里的调制量和喂给 A 的特征值核精度、设备和有限性，以前 inf 能过 ≥ 0 的检查。
- **预登记**：开 CTX 时写 `scene_context`，包括规格和两臂初值不对称的说明。PO 的 ξ 列和增益输出层零初始化，初值时 ξ 不起作用；TF 的 ξ 嵌入按默认初始化，初值时就起作用。
- **其他附注**：
  - composed = direct 只对落在 0.25 周期网格上的切分成立，第 2 节的测试都用网格上的切分。
  - `plan_v7._job_env` 现在会显式设 CTX 的四个环境变量，默认值和关时相同。

## 6. 按数据集与考卷排查报告改清单（2026-12-16，D1、D5、E8）
报告：项目文件夹 `unified-plan/dataset-exam-audit/2026-12-16_classical-dataset-and-exam-audit.md`。
- **D1 场景写法**：推方块用 `push~policy=goal`、弹簧链用 `spring_chain~drive=3,tubelet=pair`（protocols 的正式写法，12-05 场景修正）。两个变体在基础版上只改物理参数。测试核对每个场景的基础版等于 `protocols.DEFAULT_SCENES`，非物理调节项三个都一样。
- **E8 双井**：三个双井都带 `gain=4`，和 DW 考卷验过的数据一致。gain=1 时 200 条里只有 1 条跨阱。
- **发散率重算**：新写法的 9 个数据集用同一工具、同一设置重量，源文件是 `classical9_audit_lyapunov.json`（中心差分）和 `contact_finite_audit_lyapunov.json`（推方块，δ = 1e-2）。8 tick 最大值：双井 0.152/0.227/0.148，推方块 0.269/0.316/0.191，弹簧链 0.052/0.061/0.048。混合的 L 仍是 0.78，由单摆 g/l=6 决定。旧写法的条目留在表里，单场景任务还在用。
- **D5 测试编号 ≥ 1800**：新的数据集写法 `场景:500of2000`（tag `场景-500of2000`，`datasets.SUBSETS`）。500 条从 2000 条的编号空间里取，每段取 2000 条数据集同名段的开头：训练 0–399，验证 1600–1649，测试 1800–1849。
  - 原因：普通 500 条的测试段 450–499 落在同场景 2000 条的训练段里，同编号的轨迹逐位相同。
  - 轨迹和 2000 条数据集同编号逐位相同（测试核对），测试起点也相同，所以测试窗口是 2000 条测试窗口的一部分。donor 在 1800–1844 上相同；最后 5 条（1845–1849）在子集里回绕到 1800–1804（2000 条版是 1850–1854，不在子集里），起点仍相同、仍在测试段内（Codex CTX2 P2-2）。所以用 donor 的比较（delta_act 等）有 10% 的配对和 2000 条版不同，不能说完全沿用。
  - `id_space` 参与相等比较、不参与 hash：普通数据集的 hash 和以前相同（Codex CTX2 P2-1）。
  - `check_id` 只收三段里的编号。仿真、编码（`encode_v7 --id-space 2000`）、缓存都按这三段走。
  - 编码报告和逐条 manifest 记 `id_space`。报告级核对（`_v7_cache_metadata`，预检走它）核 id_space 和编号清单；时间采样、长时程、空间采样三个 manifest 读取器也核。`cache.py` 源码锁定不改：33 帧的逐条读取靠报告级核对和 split 核对，普通 500 条的缓存在子集下只能读到 0–399，而那正是同一批轨迹。普通数据集的 manifest 和报告逐字节不变。
  - `run.py --id-space 2000` 只接 `--trajectories 500`。
  - 从训练集派生测试集的地方（transfer、plan_v7 的 --test-variant、long_rollout、segment_restart_check、space_eval、timing_eval、state_readout）沿用训练集的 `id_space`，子集训练的模型不会被派生成普通 500 条、考到 450–499。
- **还没做**：
  - D2 参数逐轨迹随机化已合入（第 7 节），清单已改；500of2000 这个写法留着，给以后 500 条的数据集用。
  - 按 job 的 dataset 标签取条数的工具（plan_v7、summarize_ladder、action_check 等，`rpartition("-")` 后转 int）遇到 `500of2000` 会报错，不会算错。CTX 正式任务行那一段要处理。
- **故意改坏**：15 处抓到 13 处（其中 1 处改在 cache.py，后来按源码锁定撤回了这处改动）。漏掉的 2 处是等价改动：一处是 split_for 的段顺序和右端（check_id 先拦），一处是报告的 id_space 核对（编号清单核对已经拦住）。
- **Codex CTX2**（2026-12-16，审 336cb26，结论“需修改”，2 个 P2，没发现测试编号落回训练段）：P2-1 普通数据集的 hash 变了 → `id_space` 改成 `hash=False`，测试核对 hash 等于三元组的 hash；P2-2 最后 5 条 donor 不同 → 文档写明例外，测试逐条核对。Codex 的环境没有 pytest，测试在云端 Python 3.12 上跑。

## 7. classical9 换成参数逐轨迹随机（2026-12-16，Jerry 02:23 卡上定 9 × 2000 条）
- **清单**：每个场景一个数据集，`prand=train`（PRAND 段，`variants.PRAND`：方程每一项的系数逐轨迹从训练区间抽），每个 2000 条。非物理调节项照 protocols（推方块 `policy=goal`，二阶场景 `tubelet=pair`）。2000 条的测试段是 1800–1999，D5 直接满足。双井的 drive 训练区间 [1, 4] 覆盖考卷验过的 gain=4 跨阱（E8），弹簧链的 drive [2, 5] 覆盖 drive=3（D1）。考卷用同名的 `prand=extrap` / `prand=combo`，只取测试段，按 `variants.prand_meta` 分层（考卷线程做）。
- **合并 full-model 67ebdaa**：双井的右端同时有 PRAND 的方程系数和 CTX 的 `tilt_drift`。`vfield`、`vfield_at` 共用 `_field`；`variant_trajectory` 用这条轨迹解析后的调节项判断是否随时间变。`tilt_drift` 放在 PARAMS 最后，prand 的抽样顺序按 PRAND 表，不受影响。
- **发散率**：参数每条不同，所以每个数据集沿训练段等距取 32 条轨迹（以前 4 条），最大值是对参数抽样的估计。8 tick 最大：弹球 0.712、推方块 0.664（两者有限扰动 δ = 1e-2）、小车摆 0.644、单摆 0.533、多粒子 0.312、双井 0.274、地形 0.255、弹簧链 0.099、波动 1.055（精确 σ_max，完整状态；只看场是 0.422；第 4 节）。混合的 L = max(0.4, 1.2 × 1.0546) → **1.27**（以前 0.78；波动按幂迭代下界时是 0.86）。源文件 `classical9_prand_lyapunov.json`、`contact_finite_prand_lyapunov.json`、`wave_prand_exact_lyapunov.json`（波动那行以它为准）。
- **“假阻尼”预登记读数**：低阻尼的不再是单独的数据集，改成 PRAND 数据集里逐轨迹阻尼不超过基础场景默认值的测试轨迹（弹簧链 0.1、波动 0.1、单摆 0.2），写在 `FALSE_DAMPING_READOUT.selection`。旧的固定参数数据集标签留着。
- **给任务行那一段**：弹球恢复系数、推方块静摩擦只在发生事件时看得出（PRAND.md §4：8 帧上下文 81% 的窗口有事件，4 帧只有 53–65%），这两个场景宜用 `--scene-context 8`，评测按 `po_jepa.context_events.context_has_event` 分开报。prand 下按数据集级读参数的接口（`Variant.param`）会报错，要改用 `variants.trajectory_params`。

- **故意改坏**：双井合并处 8 处，先抓到 6 处；补了“prand 和 tilt_drift 一起开”和“小幅漂移也算随时间变”两条测试后 8/8。

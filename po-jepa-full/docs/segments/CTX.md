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
- **调制（`SceneModulation`）**：c(t) = [ξ, φ(t)]，φ(t) = [t/32, sin/cos(2πt/P)，P = 8,16,32,64]。g = W_g c 接进条件网络原来恒为 0 的 g 入口（A 的 ω、γ；γ ≥ γ₀ 照旧）。(u_G, u_B) = MLP(c)，s_G = exp(u_G) 乘模态驱动 β(λ)a，s_B = 2·sigmoid(u_B) 乘 B(Y_t)a。
- **初值中性**：W_g 的 ξ 列零初始化，时间列 Xavier（不偏向“规律不随时间变”）；MLP 输出层零初始化，s_G = s_B = 1。
- **BE 预算不变**：s_B < 2，B 两层的上限各乘 1/√2，所以 s_B·B 的 Lipschitz 常数仍 ≤ action_path_budget。代价是初值时 B 的上限比不开时小：上限起作用时输出和不开时有一点差（测试里相对运动量 < 1e-3）。g、s_G 不读状态，不占预算。
- **时间**：开着时在每个积分子步的起点 t0 + 子步起点重算 A、s_G、s_B（`ModalDynamics.at_time`），分段常值，和 B(Y_t) 每步重算同一阶。
- **携带**：ξ 推断一次，和图谱一起挂在 `CarriedOperator.scene` 上（`SceneSchedule`），预测上挂的时间原点挪到 t0 + τ。接着预测时用同一个 ξ 和正确的绝对时间，所以在 0.25 周期网格上“分段 = 直接”照旧按构造成立。
- **观测怎样带上下文**：数据读入时（`runtime/scene_data.py`，另读同一份已核验的缓存，`cache.py` 源码锁定不改）把 `SceneObservation` 挂在起点帧张量上（属性 `_po_jepa_scene_observation`）。`cat_observations`、`select_rows`、`geometry.apply_spatial_transfer` 一并拼接、取行、池化。开关开着而观测没带上下文时直接报错。
- **TF**：同规格的 SceneEncoder，加两个无偏置线性层，把 ξ 和 φ(t0) 加到空间 token 上；预测上挂 (ξ, t0 + τ)，接着预测时沿用。原有参数的初值不变。参数配平：lf-drive 228,096 对 228,064；ctx4 252,890 对 252,504；ctx8+tin 253,754 对 253,080（都在 1% 内）。
- **混合数据**：`configs/mixture/classical9.yaml` 有 27 个数据集（9 个经典力学场景，每个是基础参数加两个参数变体），每个 500 条。第一个数据集是锚，`--system/--variant/--trajectories` 要写它。特征放在 `<features-root>/<数据集标签>/`。
  - 训练序列每行先均匀抽数据集，再照旧抽编号、起点和时长（`MixtureWindowQuery`）。
  - 验证集每个数据集取 max(1, 20 // 数据集数) 条，起点和时长照旧。
  - σ_z 在各数据集上合在一起取中位数。
  - 预登记写混合数据的名字、数据集、清单 SHA 和“假阻尼”读数。
- **阳性对照**：双势阱 `tilt_drift=A`，tilt(t) = tilt + A·sin(2πt/8 s)，RK4 四个阶段各取自己的时刻。A = 0 时走原路径，逐位不变。带漂移时，不带时刻的右端 `vfield` 直接拒绝。

## 2. 验证
- `tests/test_ctx_scene_context.py` 41 项，覆盖：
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
  - L 规则：表和 json 一致、12 个场景齐全、各场景的 L、混合数据取最大、协议只差 L、预登记、门、run.py。
- 故意改坏 18 处（编码器、调制、携带、时间重算、B 上限、两个尺度、数据读入、混合抽样、漂移、L 规则 3 处），18 处都被抓到。
- 相关旧测试 1458 项通过。

## 3. 没做的、要注意的
- 混合数据训练出来的模型，逐场景的测试评测交给物理考卷线程；评测入口在混合数据下没有改。
- 27×500 的编码约 320 GB（fp16），等编码器定下来再做。
- t0 < K 的起点上下文不全，结果要按起点分开报。
- 混合数据下，BE 的 L 要不小于全族的最大发散率，见第 4 节。

## 4. BE 预算 L 的仿真器规则（`--expansion-budget-rule sim`，Jerry 2026-12-15 11:06 卡上定）
- **规则**：L = max(0.4, 1.2 × r_max)，进位到 0.01。r_max 是训练数据里各数据集发散率的最大值；混合数据取各数据集的最大值，单个数据集就是它自己。规则在训练前写死，只读仿真器，不看任何模型结果。
- **发散率怎么量**（`tools/lyapunov_budget.py`）：
  - 每个数据集沿训练段等距取 4 条轨迹。在真实状态上用中心差分求一 tick 流映射的雅可比，坐标按每个状态坐标的标准差标准化。
  - 取 8 tick 窗口的 log σ_max(J_{k+7}⋯J_k)/8，所有窗口取最大值。
  - 单 tick 的值强烈依赖坐标：无阻尼弹簧链 1 tick 就到 0.5，那是旋转的剪切，不是发散。所以按 BE 的口径（时长 T 上增益 ≤ e^{LT}）取 8 tick。
  - 可续算状态是高维场的（wave、gray_scott，32770 维）不建整个雅可比，在 8 tick 上做块幂迭代，迭代到相邻两轮的估计变化 < 1%（最多 11 轮），得到的是 σ_max 的下界。Gray–Scott 收敛后是 0.226，低于让 L 离开 0.4 的 0.333，所以 L = 0.4 是确定的。轮数记在表里，也写进预登记。
  - advection_diffusion 是线性的傅里叶乘子，|·| ≤ 1，按解析值记 0。
- **表**：`configs/expansion_budget/simulator_rates.yaml`，源数据是同目录的两个 json，表里记了它们的 SHA。12 个场景都有，测试核对表和 json 一致。
- **结果**：单摆 0.77～0.78，小车摆 0.51～0.58，弹球 0.58，经典力学混合 0.78，其余场景 0.4。
- **放在哪里**：
  - 进变体键 `expansion_budget_rule`、标定文件名后缀 `~Lsim`（接在最后）和协议的 `model.dynamics.expansion_budget`。
  - 进预登记 `expansion_budget_rule`：规则、算出的 L、各训练数据集的发散率，以及表里每个场景单独训练时的 L。
  - 任务环境（`plan_v7`）。
  - 关时（fixed）变体、协议、预登记都没有这个键，逐位不变。
  - 只接限放大主结构（`--bounded-expansion be`）。
- **注意**：L 同时是 T_res 和 T_att 的系数上限，(γ₀ + (1−θ)L)·T_res + θL·T_att。所以提高 L 不只是允许更快发散，也放大了非线性项和跨 token 项的上限，效果要等正式训练才知道。

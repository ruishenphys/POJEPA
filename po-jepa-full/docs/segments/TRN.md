# TRN：动作搬运（结构开关 `--action-transport periodic / zero`）

分支 `seg/TRN-action-transport`，基于 full-model e5bd5cf。方案：`unified-plan/unified-physics-operator/2026-12-15_unified-physics-operator-plan.md` §3（“搬运生成元”）和 §11（卡方法冻结的第 ③ 条：动作搬运开关，连同 T2、T3 门槛）；动力学线程报告 `unified-plan/dynamics-ideas/2026-12-15_new-dynamics-ideas.md` §7.3、§7.6。这段代码会影响正式实验数值（前向、标定），请按数学和实现两方面审。

| 取值 | 命令行 / 环境变量 | 改什么 | 标定 | 条件 | 标签 |
|---|---|---|---|---|---|
| off（默认） | 不写 / `PO_JEPA_ACTION_TRANSPORT` 不设或 off | 不改 | — | — | 空 |
| periodic | `--action-transport periodic` | 每个积分步加搬运，周期边界 | 重新标定（同 LF，只标 λ_s），进文件名 | 跟 `--structure lf / lf-drive` 走：po_jepa_full、po_jepa_no_consistency、标定 | `~trp` / `-trp` |
| zero | `--action-transport zero` | 同上，补零边界 | 同上 | 同上 | `~trz` / `-trz` |

**只接整体流结构**（`--structure lf` 或 `lf-drive`）。**默认 off 时变体 dict 里没有这个键，不建参数，DynamicsConfig、快照、协议、标定文件名、前向都和 e5bd5cf 相同**（关时的代码路径只多了 `if self.transport_mode` 判断）。和 LF 的其余开关一样，只设环境变量、没写参数时 run.py 拒绝。

## 1. 数学（对照方案 §3.1、§3.2）

生成元多一项：dY/dt = …（LF 右端）+ S(v)·P_M Y，S(v) = −Σ_m v_m D_m，v = G a。

- **M**：潜在通道的前 r = d/4 个（d = 64 时 16），整对阻尼旋转块。读入 W_in 是学出来的，固定取前 r 个通道和学一个 r 维正交子空间只差潜在空间的一个正交换基（方案写“学出来的可移动子空间”，这里由 W_in 承担）。
- **v = G a**：G = `dynamics.transport.gain` [2, m]，零初始化、不消耗随机数、建在最后。单位“画面边长/周期”（列 0 沿 x 向右，列 1 沿 y 向下，和 `geometry.regular_grid` 同向）。同一个 G 在 16×16、8×8、12×12 上是同一个物理位移；G·W 是“每单位动作每周期移动几个 token”，可以直接对仿真器系数（AD 1.6、DW 0.75 token/周期）。
- **只做了方案 §3.2 的“动作部分”**：v 空间均匀、和状态无关。均匀速度下逐点搬运和“整团按中心速度搬运”是同一个算子，所以协调者转述的更正（刚体整团按中心速度搬运，不能逐点）在这里自动满足。力场部分 v = F(q)（状态依赖、要整团搬运、占限放大预算）方案定在冻结后，本段不做。
- **D_m**：谱导数，偶数边长上 Nyquist 频率取 0，所以 D_m 是实反对称矩阵（测试按列求出生成元核 S + Sᵀ = 0）。e^{hS} = 傅里叶相移 out(r,c) = Y(r − v_y h H, c − v_x h W)，对不到一格的位移也精确（限没有 Nyquist 分量的带限场）。代价：Nyquist 频率（相邻 token 正负交替的棋盘纹）不平移，整格位移时也只有 Nyquist 以下的部分恰好是 roll（测试按逐轴写法核）。
- **边界**：periodic 在 H×W 上相移，正交、成半群（AD、Gray–Scott 这类周期域）；zero（TRN1 F1 后）补零到 2H×2W，**保留** Nyquist 的相移取实部、裁回 H×W，|位移| ≥ 边长的样本整幅置 0。整格位移（奇偶、正负、两轴）逐点就是吸收式补零平移：出界的内容丢掉、进来的是 0、超出双倍域也不回流；范数 ≤ 1（酉变换取实部再裁剪、乘 0/1）；亚格位移是带限插值，振铃尾巴在 2H×2W 上周期，会有少量绕回；不成半群（DW、地形等有边界的场景）。TRN1 前的写法在 zero 里也把 Nyquist 取 0，奇数格位移留残留（8×8 脉冲右移 1 格残留范数 0.354），且位移满双倍域整幅回流。
- **不占限放大预算**：两种边界都不增加状态范数，每步的界 1 + hL_tot 不变，所以 G 不设上限。测试把 G 放大 20 倍、权重放大 30 倍，三段携带滚动的潜在映射增益仍 ≤ Π(1 + hL_tot)。
- **作用在积分状态上**：只改 token 场 Y = ΨC + R 的前 r 个通道，ΔY = e^{hS}Y_M − Y_M，状态加 [ΨᵀΔY; P_⊥ΔY]（`project_token_forcing`，正交换基）；其余通道、其余各项不动。
- **和指数欧拉的组合（Strang 分裂）**：每个积分步 Δ 是 T_{Δ/2} ∘ EE_Δ ∘ T_{Δ/2}，T 用这一步的动作（积分步不跨动作边界）。每步只读这一步开头的状态、动作、Δ 和携带的算子，切点在 0.25 周期网格上时分段预测和直接预测走同一串积分步，所以 LF 的“分段 = 直接”照旧成立；验证点自检 `lifted_flow_snapshot` 照样核它，门槛不变。
- **可交换时分裂步就是精确指数**（合并线程 12-15 10:49 要求的算子层测试，见 `2026-12-15_one-line-commuting-diagram.md` §2.3）：A 只依赖 λ、基是周期网格的拉普拉斯本征基、速度均匀时，S 和 A 可交换，分裂没有误差；不均匀时误差随不均匀程度单调变大。

## 2. 实现位置

- `dynamics.py`：`ACTION_TRANSPORTS`、`transport_channels`、`spectral_wavenumbers`、`fourier_shift`（模块级）；`DynamicsConfig.action_transport`（只接 lifted_flow ≠ off）；`_TransportParameters`（放在子模块里，`named_parameters` 里才排在最后）；`ModalDynamics.transport_mode / transport_velocity / transport_grid / apply_transport`；`integrate_segments` 里的分裂步。`transport_grid` 从坐标读 (H, W) 并核对是规则网格、行优先，不是就报错。trace 里 `before` 是搬运前的状态，`result.coefficients` 是整步之后的。
- `runtime/training.py`：参数锁定表末尾加 `dynamics.transport.gain`；快照只在打开时写 `action_transport`。
- `runtime/checks.py`：`ACTION_TRANSPORT_ENV`、变体键、`action_transport_suffix`（放在最后：结构后缀、空间一致性后缀之后，进标定文件名）、协议合并（只加 dynamics 的这一个键；多 2m 个参数，base 档 m = 2 时 4 个，不补画图部分宽度）。条件限制跟结构开关走。
- `run.py`：`--action-transport`；没写 `--structure lf/lf-drive` 时拒绝；继承的环境变量没写参数时拒绝；多分辨率对照臂不收。
- 工具：`plan_v7._job_env`、`scale_table` 开关清单、`summarize_v7` 后缀、`summarize_small_validation` 标签。任务表（`make_small_validation_jobs --stage scale-method`）没加方法臂：过了 T2、T3 门槛再接。

## 3. 验证（`tests/test_trn_action_transport.py`，42 项；TRN1 后）

- 配置契约；关时什么都不建；G 零初始化、建在最后、不消耗随机数、其余参数逐位同 LF；G = 0 时前向和 LF 只差舍入。
- e^{hS}：Nyquist 取 0；周期时整格位移逐轴等于“Nyquist 以下 roll、Nyquist 不动”的独立写法，奇数边长整个就是 roll；成半群、保范、可逆；按列求出的生成元实反对称；带限场的亚格位移精确；补零时范数 ≤ 1，6×10 随机场上 15 组整格位移（奇偶、正负、两轴、满边长、超出双倍域）逐点等于独立写的吸收式补零平移，8×8 脉冲右移 1 格、16 格都全出界；独立拼的 DFT 导数矩阵的 expm 等于 `fourier_shift`。
- 作用在状态上：8×8、16×16、6×10 网格上，v_x·Δ·W = 1 格、v_y·Δ·H = −2 格时可移动通道按独立写法平移，其余通道不动，状态范数不变；同一个 G 在 16×16 上移 2 格再池化 = 池化后在 8×8 上移 1 格；非规则坐标报错。
- 一步就是 T_{Δ/2} ∘ EE_Δ ∘ T_{Δ/2}（两种边界，按公式独立拼）；trace 的 `ee_before` 等于 T_{Δ/2}(before)，在它上面重算的 rhs 等于 trace 里的；搬运关闭时 `ee_before` 就是 `before` 本身。
- **分段 = 直接**：on、drive × periodic、zero，G 非零（搬运使预测变了 5% 以上），二等分、1/4、3/4、2^k 等分 k = 1..3、三段，缺陷 < 1e-5（实测约 1e-6）；验证点自检通过。
- **可交换时 = 精确指数**：float64 算子层（周期网格本征基、A 只依赖 λ、均匀速度）误差 < 1e-10；加随位置变的阻尼 ε·m(x) 后误差随 ε = 0.1、0.3、1 单调变大（1.1e-4、2.8e-4、6.8e-4；四个 ε 在同一个测试里算、比，不靠跨用例状态）。模型实际代码路径（float32，非线性项清零）：可交换时整段积分对逐通道对的精确 expm 相对误差 3.1e-7（门槛 1e-6），换随机正交基（不可交换）时 2.2e-3。
- BE 界沿三段携带滚动成立（G 放大 20 倍）；梯度到 G；速度对动作线性；快照只在打开时写键。
- 接入：变体、标定文件名（`…~lf~trp`、`…~lfd~trz`）、协议只多一个键、两个条件建出来带搬运、TF 等条件拒绝、坏变体拒绝、默认不加键、run.py 放行和拒绝、任务环境、汇总后缀和标签、scale_table 开关清单。
- 相关旧测试（LF、BE、dynamics、CNORM、PLUG）1278 项通过（DynamicsConfig 字段登记表按新增字段更新）。
- **默认关和 e5bd5cf 逐位相同**（一次性脚本，单线程）：be、lf、lf-drive 三种模型，同种子建模型、前向、反向，输出、全部参数、全部梯度、随机数状态 525 项逐位相同。TRN1 修复后重跑，仍 525/525。
- TRN1 修复后相关旧测试（dynamics、truncation_check、LF、model）1247 项通过（IntegrationStep 字段登记表加 `ee_before`）。

## 4. 故意改坏（只跑本测试文件）

15 处，全部被抓到（`-x`，每处列第一个失败的测试）：

| 改坏 | 抓到的测试 |
|---|---|
| Nyquist 不取 0 | wavenumbers_zero_the_nyquist_bin |
| 相移变号 | periodic_shift_…rolls_integers |
| x、y 速度对调 | transport_moves_…physical_units[8-8] |
| x 方向按 H 换算 | transport_moves_…physical_units[6-10] |
| 半步写成整步 | each_step_is_the_strang_split |
| 丢掉后半步 | each_step_is_the_strang_split |
| 所有通道都搬运 | transport_moves_…physical_units |
| 补零后从另一端裁 | zero_boundary_contracts…、zero_gain_matches…[zero] |
| 不加补空间那一份（只加 ΨᵀΔY） | transport_moves_…physical_units ×2 |
| G 不零初始化 | gain_is_zero_last…、zero_gain_matches… |
| 速度读 \|a\| | transport_moves_…physical_units ×2 |
| 快照总写这个键 | snapshot_writes_the_key_only_when_on |
| 标定后缀 ~trp、~trz 对调 | variant_calibration_name_and_protocol ×2 |
| 允许 be 结构开搬运 | bad_variants_refused |
| 协议不加 action_transport | variant_calibration_name_and_protocol ×2 |

### TRN1 修复的故意改坏（只跑本测试文件）

10 处，9 处被抓到；1 处是等价改动：

| 改坏 | 结果 |
|---|---|
| zero 里 Nyquist 仍取 0 | 抓到 |
| 去掉超边长置 0 | 抓到 |
| 置 0 条件只看 x | 抓到 |
| 置 0 条件 W、H 对调 | 抓到 |
| 只往 W 方向补零 | 抓到 |
| 从另一角裁回 | 抓到 |
| 保留 Nyquist 时取 +π | 抓到 |
| 搬运时 ee_before 写成 before | 抓到 |
| periodic 也保留 Nyquist | 抓到 |
| 置 0 条件 `<` 改 `<=` | 没抓到：等价（整格位移恰好等于边长时，相移本身已经全出界） |

## 4b. Codex 审核 TRN1（2026-12-15，结论：需修改）

- F1（P1）zero 不是吸收边界：已改，见 §1 边界。
- F2（P2）可交换测试依赖跨参数例的状态和执行顺序：已并成一个测试。
- F3（P3）trace 的 before 与 rhs 不对应：`IntegrationStep` 加 `ee_before`（指数欧拉起点；关时就是 before），`tools/truncation_check.py` 改用它。该工具对 LF 原有的 `ctx.b_field` 假设不在本段范围。
- F4（P3）模型路径门槛 1e-5 过宽：改为 1e-6（实测 3.1e-7）。
- Codex 那边缺 torch，没跑 PyTorch 测试；上面的数值都在云端 Python 3.13 + torch 上跑。

## 5. T2、T3 门槛（方案 §6）

- **T2 = E1 可搬运性**（动力学报告 §7.6，判读线写死在 `unified-plan/action-transport/scripts/e1_transport.py` 文件头）：在 1408 维特征上学 64 维线性读入 W，使“按真实位移搬运后的 W·Z_t”最能解释 W·Z_{t+T}；通过线 test 上 T = 1、2 解释率 ≥ 0.5 且打乱位移 ≤ 0.2。特征由“提取特征里符合物理的部分”线程在它的容器里重编后跑。
- **T3 原型**只在 T2 过线后做。不过线：开关保持默认关，不进正式方法。
- **结果（2026-12-15 17:22 UTC 齐）：T2 不过线，T3 不做，开关保持默认关，不进正式方法。** 测试段解释率（T = 1 / 2 / 4 / 8；打乱位移在括号里）：
  - V-JEPA 2，AD（判读用）：0.02 / 0.21 / 0.33 / 0.34（−0.32 / −0.30 / −0.20 / −0.10）
  - DINOv2，AD：0.00 / 0.27 / 0.42 / 0.44（−0.74 / −0.57 / −0.35 / −0.19）
  - V-JEPA 2，DW（只报数，补零边界）：0.17 / 0.30 / 0.43 / 0.52（−0.26 / −0.31 / −0.29 / −0.21）
  读法：真实位移始终比打乱的好 0.3 以上，所以特征里有可搬运的成分；但单步几乎解释不了，长时程也只有三到五成，离 0.5 的线远。AD 的目标里还含扩散（搬运本来解释不了），这是 E1 写死时就有的口径，不改判读。数和脚本在项目文件夹 `unified-plan/action-transport/`。

## 6. 没做的

- 力场部分的刚体搬运 F(q̂)、按物体分槽、相空间搬运、图谱跟着搬运（方案定在冻结后）。
- 任务表方法臂（过门槛再接）。
- 没有任何训练或试跑。
- MANIFEST.json、SOURCE_MAP.json 没重算：云端是 Python 3.13，`tools/refresh_manifests.py` 会连没改过的文件的 executable_ast_sha256 一起改掉（AST 表示随 Python 版本变）。合入时在仓库原用的 Python 版本上和 full-model 一起重算。

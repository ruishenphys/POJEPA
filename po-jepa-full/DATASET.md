# PO-JEPA 可调物理基准（v7，v8 扩展中）

一个可生成、可调节的“画面 + 动作 + 真值物理状态”数据集。每条轨迹是 33 帧 256×256 RGB 画面（4 fps，0.25 s 一帧；MuJoCo 桌面沙盒 `tabletop` 例外，8 fps、0.125 s 一帧，见下文）、32 个 tick 的二维动作，以及生成画面用的隐藏物理状态（长时程调节项 `horizon` 可延长到 129 帧；时间采样调节项可以改帧率、帧时间抖动、曝光和控制切换时刻；空间采样调节项可以改输出分辨率、缩小、相机平移和漂移）。仿真数据的价值在于有真值方程和真值状态：可以检验模型学到的是不是正确的物理演化，这一点真实数据做不到。

数据集由三部分决定：**场景 × 调节项 × 条数**。写法是 `系统[~调节项]:条数`，例如：

| 写法 | 含义 |
|---|---|
| `double_well:2000` | v6 的双势阱（基础场景，与 v6 逐位一致） |
| `double_well~axes=x,gain=2:2000` | 控制增益 2，只能推 x 方向（欠驱动） |
| `landscape~shape=ring:2000` | 势能地形族里的环形槽 |
| `van_der_pol~background=checker,color=white,mu=1:2000` | 换物理参数和外观 |
| `pendulum~horizon=128:2000` | 129 帧的长时程轨迹（测试段就是长时程测试集） |
| `double_well~fps=8:2000` | 同一批轨迹按 8 fps 取 65 帧（整 tick 的帧与 4 fps 逐位相同；帧率分布外测试） |
| `push~switch_offset=0.5:2000` | 动作在两帧之间切换（段边界挪半个 tick，取值不变） |

调节项的完整定义和取值范围见 `src/po_jepa/variants.py`。仿真与渲染见 `src/po_jepa/systems.py`；v8 新加的 `gray_scott`、`push` 的物理与渲染在 `src/po_jepa/new_systems.py`（公式和参数范围的依据见 `docs/segments/S20a.md` §2）；五个二阶场景在 `src/po_jepa/second_order.py`（`docs/segments/S23a.md` §3，登记见 `S23b.md`）。

## 场景

前 7 个场景是一阶系统：画面里能看到决定未来的全部状态，因为 v7 的模型只看当前一帧（`occluders` 调节项有意破坏这一点，见下）。

后 5 个是二阶场景（S23a 物理和渲染，S23b 登记）：画面只给位置，速度要由相邻两帧给出。数据集照样是 33 帧（tick 0…32），编码、缓存、训练的入口不变；每条轨迹另外多仿真、多画 t = −1 一帧（初值在 t = −1 抽，零动作预跑一个 tick 到 t = 0），由 `systems.get().frames_with_prev()` 给出 34 帧，给两帧（pair）编码用。S22 两帧 tubelet 探针（`tools/tubelet_probe.py`，定义和判据见 `docs/segments/S22.md`）2026-11-19 的结果是采用两帧输入（单摆角速度的线性读出 R²：pair 0.962，单帧复制 0.003）。两帧编码写成调节项 `tubelet=pair`（S25b，`docs/segments/S25b.md`），例如 `pendulum~tubelet=pair:2000`：每个 tick t 的特征由第 t−1、t 帧按时间顺序组成的 tubelet 编码，物理、动作、画面和随机流与不带时逐位相同，特征目录和结果目录按调节项自动分开，缓存互相读不到。不带 `tubelet=pair` 时仍是单帧复制，模型看不到速度，只适合当对照。

| 场景 | 方程 | 画面 | 隐藏状态维数 |
|---|---|---|---|
| `double_well` | dx/dt = x − x³ − c·y + tilt + u_x，dy/dt = −y − c·x + u_y（c = 0.25） | 一个光点 | 2 |
| `van_der_pol` | dx/dt = v + u_x，dv/dt = μ(1 − x²)v − x + u_y（μ = 0.5） | 相平面上的一个光点 | 2 |
| `multi_particle` | n 个过阻尼粒子，两两软排斥加简谐外势，动作只推第 0 个（n = 3） | n 个彩色光点 | 2n |
| `advection_diffusion` | ∂c/∂t = D∇²c − w·∇c，w = flow·u（周期域，傅里叶精确解） | 浓度热图 | 256（16×16 池化） |
| `landscape` | dq/dt = −depth·∇V(q) + drive·u，V 可选 4 种地形 | 光点和地形底图 | 2 |
| `gray_scott` | Gray–Scott 反应扩散 ∂U/∂t = D_u∇²U − UV² + F(1−U)，∂V/∂t = D_v∇²V + UV² − (F+k)V + a·G(x−p)(1−V)，注入点 dp/dt = 0.4·u（周期域） | U、V 两色叠加的浓度图和注入点圆环 | 514（U、V 各 16×16 池化，加注入点） |
| `push` | 准静态推方块：推杆 dc/dt = 2u − f，方块按椭圆极限面和库仑静摩擦阈值滑动、转动，可加坡面 | 方块（带朝向标记）和推杆光点 | 5 |
| `pendulum` | θ̈ = −(g/L) sin θ − γθ̇ + 4(u_x cos θ + u_y sin θ)（二维力取切向分量） | 支点、摆杆和摆锤光点 | 2（θ, θ̇） |
| `bouncing_balls` | 方盒里 n 个球，dv/dt = −βv + [i = 0]·1.5u，球与墙、球与球按恢复系数碰撞（事件驱动） | 方框和 n 个彩色圆盘 | 4n（位置、速度；n = 3） |
| `wave` | 周期域 u_tt = c²∇²u − γu_t + load·c²∇²B(x − p)，激振源 dp/dt = 0.4·u（傅里叶精确传播子） | 正负两色的位移场和激振源圆环 | 514（u、u_t 各 16×16 池化，加激振源） |
| `cart_pole` | 小车摆（小车加摆）的拉格朗日方程，只受水平推力 F = 1.5u_x（u_y 不起作用），轨道两端有缓冲。没有控制器扶，随机推力下杆多数时间下垂（不是“倒立”摆） | 轨道、小车、摆杆和摆锤光点 | 4（x, ẋ, θ, θ̇） |
| `spring_chain` | 两端固定的线性弹簧链，d̈_i = −k(2d_i − d_{i−1} − d_{i+1}) − γḋ_i + [i = 0]·1.5·drive·u（矩阵指数精确推进） | 墙、弹簧线和 n 个彩色光点 | 4n（位置、速度；n = 4） |
| `tabletop` | MuJoCo 桌面经典力学沙盒（TT1 生成器，TT2 登记）：速度伺服推杆 v_cmd = 0.8 m/s·u 推 2～3 个刚体（方块、圆柱、球），重力、库仑摩擦、滚动阻力、碰撞（恢复系数），可选弹簧、桌面倾斜、堆叠、围边；质量、摩擦、恢复系数等每条轨迹自己抽 | 固定斜俯视相机的 MuJoCo 渲染（桌面纹理和物体颜色每条轨迹抽，和物理参数独立） | 56（4 个物体槽 × 位置 3、四元数 4、速度 3、角速度 3，空槽 NaN；推杆位置、速度 4） |

`tabletop`（第 13 个场景，序号 12，`docs/segments/TT1.md`、`TT2.md`、`TT3.md`）也是二阶的，正式写法是 `tabletop~tubelet=pair`。它的控制 tick 是 0.125 s（8 帧/秒，每条 4 s，TT3），不是其他场景的 0.25 s；帧数、动作个数和其他场景一样（33 帧、32 个 tick）。manifest 和缓存里的 `time_seconds` 是所有场景共用的模型时钟（一个 tick 记 0.25 s），沙盒的物理秒数 = tick × `physical_tick_seconds`（0.125，记在 manifest 和编码报告里）。它的数据集级调节项只有两个：`tubelet`，和场景族 `family`（`ood_pair` 留出部件组合 {弹簧, 倾斜}、{堆叠, 围边}，`ood_count` 4 个物体，`ood_mass` 一个物体质量比 4，`ood_friction` 摩擦系数 0.02～0.06；不写就是 train 族）。其余通用调节项在 MuJoCo 画面和动作上没有实现，写了直接报错。下达动作是生成器的开环“随机 + 找物体”分段（`tabletop.default_segments`，随机流 1），不是 `simulation.sample_controls`。完整真值（接触冲量、推杆做功、环境参数、MuJoCo 积分状态）不进特征缓存，用 `tools/tabletop_generate.py --no-frames` 另导出。

`landscape` 的 4 种地形：

- `multi_well`：四个势阱。
- `ring`：环形槽。
- `periodic`：周期势阱阵列。
- `obstacles`：三个障碍物。

## 调节项

| 类别 | 名字 | 默认 | 范围 | 作用 |
|---|---|---|---|---|
| 物理 | `coupling`、`tilt`、`a1`、`a3`、`k_y`、`drive` | 0.25、0、1、1、1、1 | [0, 0.6]、[−0.3, 0.3]、[0.25, 3]、[0.25, 3]、[0.25, 3]、[0.25, 4] | 双势阱耦合、倾斜，以及 ẋ = a1·x − a3·x³ − coupling·y + tilt + drive·u_x、ẏ = −k_y·y − coupling·x + drive·u_y 里其余各项的系数（PRAND） |
| 物理 | `mu` | 0.5 | [0.1, 1.5] | Van der Pol 非线性强度 |
| 物理 | `n`、`repulsion`、`trap`、`drive` | 3、1.5、0.5、1 | 1–5、[0, 3]、[0.2, 1]、[0.25, 4] | 粒子数、排斥强度、外势强度、动作驱动强度（第 0 个粒子 dq/dt 里 u 的系数，PRAND） |
| 物理 | `diffusion`、`flow`、`blobs` | 2e-4、0.4、3 | [0, 2e-3]、[0.1, 1]、1–5 | 扩散系数、流速比例、初始染料团数 |
| 物理 | `shape`、`depth`、`drive` | —、1、1 | 4 种、[0.05, 3]、[0.25, 4] | 地形形状、地形深度、动作驱动强度（dq/dt 里 u 的系数） |
| 物理 | `feed`、`kill`、`inject` | 0.04、0.06、0.05 | [0.035, 0.05]、[0.0595, 0.063]、[0, 0.2] | Gray–Scott 补给率、消耗率、注入强度 |
| 物理 | `mu_s`、`slope`、`slope_dir`、`size`、`stiffness`、`drive` | 0.3、0、0、0.8、150、1 | [0, 1]、[0, 0.6]、[−180, 180] 度、[0.4, 1.2]、[50, 600]、[0.25, 4] | 推方块的静摩擦系数、坡度、坡向、方块边长、接触刚度、推杆速度系数（乘 2，PRAND） |
| 物理 | `g_over_l`、`damping`、`drive` | 9.81、0.2、1 | [4, 16] s⁻²、[0, 1] s⁻¹、[0.25, 4] | 单摆 g/L、阻尼、动作系数（乘 K = 4 rad/s²，PRAND） |
| 物理 | `n`、`restitution`、`drag`、`drive` | 3、0.9、0.2、1 | 1–5、[0.5, 1]、[0, 1] s⁻¹、[0.25, 4] | 弹球个数、恢复系数、线性阻力、动作系数（乘 K = 1.5，PRAND） |
| 物理 | `speed`、`damping`、`load`、`drive` | 0.15、0.1、0.25、1 | [0.08, 0.3] 域长/秒、[0, 0.5] s⁻¹、[0, 0.4]、[0.25, 2.5] | 波速、阻尼、激振源压下的深度、激振源速度系数（乘 0.4 域长/秒，PRAND） |
| 物理 | `length`、`mass_ratio`、`friction`、`gravity`、`pole_damping`、`drive` | 1、0.3、0.5、9.81、0.1、1 | [0.6, 1.4]、[0.1, 1]、[0, 1]、[2, 20]、[0, 1] s⁻¹、[0.25, 4] | 小车摆杆长、摆锤与小车质量比、小车摩擦、重力加速度、摆杆阻尼率、推力系数（乘 1.5 N，PRAND） |
| 物理 | `n`、`stiffness`、`damping`、`drive` | 4、16、0.1、1 | 2–6、[9, 25] s⁻²、[0, 1] s⁻¹、[0.25, 6] | 弹簧链质点数、劲度、阻尼、动作驱动强度（第 0 个质点加速度里 1.5·drive·u） |
| 控制 | `gain` | 1 | [0.25, 4] | 动作强度（作用在物理上的倍数） |
| 控制 | `axes` | xy | xy / x / y | 只能推一个方向（欠驱动） |
| 控制 | `segments` | 148 | 148 / 1 / 2 / 4 / 8 | 动作切换长度：v6 的 1/4/8 随机，或固定周期 |
| 控制 | `zero` | 0.2 | [0, 0.8] | 零动作段比例 |
| 控制 | `noise` | 0 | [0, 0.5] | 执行噪声（模型看不到） |
| 控制 | `delay` | 0 | 0–4 tick | 执行延迟（模型看不到） |
| 控制 | `saturation` | 无 | [0.05, 2] | 执行动作按分量截断到 [−s, s]，在增益和执行噪声之后（模型看不到） |
| 数据采集 | `policy` | random | random / goal / mixed | 采集策略：random 是 v6 的随机动作；goal 朝目标推（粒子类场景的目标在 [−1.5, 1.5]² 随机，`push` 是穿过方块中心往前 0.6）；mixed 每个非零段一半随机一半朝目标。朝目标是开环推算，不跑仿真 |
| 物理 | `process_noise` | 0 | [0, 0.3] | 过程噪声 σ（状态单位/√秒）：dq = f dt + σ dW，只用于粒子类 ODE 场景 |
| 物理 | `prand` | 无 | train / combo / extrap | 物理参数逐轨迹随机抽（PRAND，只用于经典力学 9 个场景）：train 在训练区间内各参数独立抽、避开组合角；combo 是组合留出；extrap 是某一个参数落在外推区间。区间见 `variants.PRAND`，说明见 `docs/segments/PRAND.md` |
| 观察 | `sigma` | 场景默认 | [3, 16] 像素 | 光点大小（`advection_diffusion`、`gray_scott`、`wave` 没有光点，`bouncing_balls` 的球是有物理半径的圆盘，都不适用） |
| 观察 | `color` | orange | orange / white / green / blue | 受控光点颜色 |
| 观察 | `background` | grid | grid / plain / checker / noise | 背景 |
| 观察 | `distractors` | 0 | 0–6 | 静止干扰光点（`advection_diffusion`、`gray_scott`、`wave` 不适用） |
| 观察 | `movers` | 0 | 0–4 | 会动的灰色干扰光点，绕画面中心以 0.6 rad/s 逆时针转，半径 40–110 像素；只看一帧就能推出下一帧（`advection_diffusion`、`gray_scott`、`wave` 不适用） |
| 观察 | `occluders` | 0 | 0–3 | 静止不透明遮挡块（48×48 像素，每条轨迹位置不同），画在场景之上：被遮住时状态看不到（部分可观测） |
| 观察 | `pixel_noise` | 0 | [0, 40] | 每帧像素噪声 |
| 时间 | `horizon` | 32 | 32 / 64 / 128 | 轨迹长度（控制 tick 数）：32 是原来的 33 帧，64、128 是长时程（65、129 帧，二阶场景另多 t = −1 一帧）。前 33 帧与 32 逐位相同 |
| 时间 | `fps` | 4 | 2 / 4 / 8 / 16 | 帧率：每 4/fps 个 tick 一帧，帧数 = horizon·fps/4 + 1（horizon=32 时 17/33/65/129 帧）。物理不变，整 tick 上的帧与 4 fps 逐位相同 |
| 时间 | `jitter` | 0 | [0, 0.4] | 帧时间抖动：中间各帧的时刻加 jitter·帧间隔·U(−1,1)（随机流 10），首尾两帧不动 |
| 时间 | `exposure` | 0 | [0, 1] | 曝光时间（帧间隔的比例）：画面是 [t−E, t] 内等距 1+⌈8E⌉ 个时刻（E 以 tick 计）的平均，再加像素噪声。只用 t 及以前 |
| 时间 | `switch_offset` | 0 | 0 / 0.25 / 0.5 / 0.75 | 控制在两帧之间切换：下达动作的段边界整体往后挪这么多 tick（取值不变，可与不挪的同编号轨迹配对）。模型看到的动作以 1/4 tick 为单位 |
| 空间 | `resolution` | 256 | 192 / 256 / 320 / 384 | 输出边长（像素），视野不变；V-JEPA 2 的 16 像素 patch 对应 12/16/20/24 网格。原生渲染，不是缩放 256 的画面 |
| 空间 | `zoom` | 1 | [0.5, 1] | 每个世界单位的像素数相对默认的比例（只缩小）：视野边长 256/zoom 画布像素，画布四周露出深色的画布外 |
| 空间 | `pan` | 0 | [0, 1] | 相机中心偏离画布中心的距离 / 缩小留出的余量 (256/zoom − 256)/2；方向每条轨迹随机（随机流 12）。要 zoom < 1，视野始终包含整块画布 |
| 空间 | `drift` | 0 | [0, 0.5] rad/s | 相机缓慢漂移：相机中心绕画布中心逆时针匀速转，半径就是 pan 给的偏移。要 pan > 0；只看一帧（画布在画面上的位置）就能推出下一帧的相机位置 |

规则：

- **8000 条（DATA8K，2026-12-04）不按 80/10/10 重切**：它是 2000 条的数据集（同样的轨迹、验证段 1600–1799、测试段 1800–1999）加上只进训练段的 2000–7999，训练段 1600 → 7600 条，验证、测试窗口和 2000 条完全相同；标定沿用 2000 条的那份。前 2000 条的特征用 `tools/encode_v7.py reuse` 从本机 2000 条的特征硬链接过来（逐条重新仿真渲染核逐位相同），只编新加的 6000 条（`po_jepa/datasets.py` 的 `EXTENDED`，`SCALE_LADDER_RUNBOOK.md` §8）。

- **配对**：调节项不改变初始状态和动作的随机种子；只有改动作抽样的 `axes`、`segments`、`zero`、`policy` 例外。所以同一编号的轨迹在不同调节项下可以逐条配对比较。`policy` 只换非零段的取值，段的边界和零动作段与 random 相同。
- **随机流**：每条轨迹按用途分流，0 初值、1 动作、2 预处理、3 静止干扰光点、4 像素噪声、5 执行噪声、6 过程噪声、7 遮挡块、8 会动的干扰光点、9 采集策略、10 帧时间抖动、11 tick 内部帧的像素噪声、12 相机。加调节项只会用到新的流，不改动已有流。
- **反事实**：过程噪声按“轨迹 + 绝对 tick”预先抽好，从任意 tick 出发的反事实仿真用同一份噪声，只换动作。
- **基础场景不变**：调节项为空时走原实现，与 v6 和 v7 试跑逐位一致，有单元测试保证。只改观察的调节项，隐藏状态也和基础场景逐位相同。
- **软墙**：可调版本在画面边缘有一圈软墙，增益或参数调大时小球也不会跑出画面。基础场景不加软墙。
- **长时程是前缀延长**：`horizon` 不用新的随机流，动作、执行噪声、过程噪声、像素噪声、会动的干扰光点都按 tick 顺序从各自的流接着抽。所以 `horizon=128` 的一条轨迹，前 32 个 tick 的动作和前 33 帧画面与同编号、其余调节项相同的 33 帧轨迹逐位相同，只是跨过第 32 个 tick 的那一段动作不再被截断。基础场景的 v7 场景走原实现、长时程走可调实现，画面同样逐位相同（`advection_diffusion` 的隐藏状态差约 1e-16）。
- **时间采样**（S24b，`src/po_jepa/timing.py`）：物理仍按 tick 推进（主链，与原实现逐位相同）；tick 内部时刻的状态从主链上之前最近的点出发，沿该场景生产用的子步网格推进，最后不足一个子步的一截用同一格式走一个短步（精确解的场景按时长直接推进）。所以 `fps` 只是同一条轨迹的子采样或加密，同一时刻的帧与取了哪些别的时刻无关。整 tick 的帧用随机流 4 那个 tick 的像素噪声；tick 内部的帧用随机流 11 按帧号另起。二阶场景的 `frames_with_prev()` 前一帧在 t = −4/fps tick（预跑的零动作 tick 内部；`fps=2` 时取不到，报错）。
- **空间采样**（S24c，`src/po_jepa/camera.py`）：相机是“画布”（原来 256×256 画面的坐标系）上一个轴对齐的正方形视野，各画图函数在视野的输出像素中心上取值（原生渲染）：光点、线段、圆盘、方块直接求值，抗锯齿过渡宽度取 max(1, 输出像素边长) 个画布像素；背景纹理、遮挡块和画布边按输出像素面积精确平均（网格线 1 个画布像素宽，点采样会整条漏掉）；场（`advection_diffusion`、`gray_scott`、`wave`）在格点之间周期双线性插值；`gray_scott`、`wave` 的 1 像素宽圆环标记在输出像素大于画布像素时按面积平均加宽。只改画面：物理、动作、隐藏状态与不带空间采样的同编号轨迹逐位相同。帧的生成走时间采样的同一条路径，所以能和 `horizon`、`fps`、`exposure` 等组合（曝光窗口里每个时刻用自己的相机位置）。像素噪声按输出分辨率抽（流 4，[R,R,3] 一块）。
- **新场景**：`gray_scott`、`push` 没有 v6 原实现要保持，基础场景和有调节项时走同一套代码。它们的随机流序号是 5、6（追加在 `datasets.SYSTEMS` 末尾），v7 的 5 个场景的随机流不变。二阶场景同样，序号 7–11（`pendulum`、`bouncing_balls`、`wave`、`cart_pole`、`spring_chain`）。

### 覆盖表

每个通用调节项在哪些场景可用，由 `tools/knob_coverage.py` 从 `variants.validate` 的判定生成（测试核对本表与代码一致）。

<!-- coverage:begin（由 tools/knob_coverage.py 生成，不要手改）-->
| 类别 | 调节项 | `double_well` | `van_der_pol` | `multi_particle` | `advection_diffusion` | `landscape` | `gray_scott` | `push` | `pendulum` | `bouncing_balls` | `wave` | `cart_pole` | `spring_chain` | `tabletop` | `oscillator_net` | `forced_bodies` | `unequal_collisions` | `projectile` | `spring_oscillator` | `open_chain` | `tilt_single_puck` | `tilt_many_pucks` | `push_single_puck` | `push_all_pucks` | `push_one_puck_of_many` | `fixed_axis_wheel` | `rolling_incline` | 可用场景数 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 控制 | `gain` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 控制 | `axes` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 控制 | `segments` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 控制 | `zero` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 控制 | `noise` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 控制 | `delay` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 控制 | `saturation` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 数据采集 | `policy` | ✓ | ✓ | ✓ | — | ✓ | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 5 |
| 物理 | `process_noise` | ✓ | ✓ | ✓ | — | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 4 |
| 物理 | `prand` | ✓ | — | ✓ | — | ✓ | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 9 |
| 观察 | `sigma` | ✓ | ✓ | ✓ | — | ✓ | — | ✓ | ✓ | — | — | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 8 |
| 观察 | `color` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 观察 | `background` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 观察 | `distractors` | ✓ | ✓ | ✓ | — | ✓ | — | ✓ | ✓ | ✓ | — | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 9 |
| 观察 | `movers` | ✓ | ✓ | ✓ | — | ✓ | — | ✓ | ✓ | ✓ | — | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 9 |
| 观察 | `occluders` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 观察 | `pixel_noise` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 时间 | `horizon` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 时间 | `fps` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 时间 | `jitter` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 时间 | `exposure` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 时间 | `switch_offset` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 空间 | `resolution` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 空间 | `zoom` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 空间 | `pan` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 空间 | `drift` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 12 |
| 编码 | `tubelet` | — | — | — | — | — | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | 6 |
| 编码 | `encoder` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | — | — | — | — | — | — | 13 |

通用调节项 28 个，“调节项 × 场景”可用格 303 / 728。物理参数（各场景自己的）见上表。
<!-- coverage:end -->

## 任务

| 任务 | 做法 | 命令 |
|---|---|---|
| 前向预测 | 给当前帧、动作和时长，预测未来帧的特征。另在 8×8（空间一致性的训练网格，分布内）、时长留出（3、12 周期）、网格留出（12×12，唯一没训练过的网格）和二者同时留出上评测 | `run.py run` |
| 自洽性 | 时间组合缺陷 TCD、跨网格缺陷 SCD | `run.py run` |
| 动作敏感性 | 换成另一条轨迹的动作后，误差应该变大多少（delta_act），并与“换动作后真实终点特征变多少”（反事实可分性，完整物理状态续算；不是模型的一般上限）对照 | `run.py run`，`tools/probe_actions.py` |
| 分布外泛化 | 在基础场景上训练，在换了物理参数、控制方式或外观的测试集上评测（按下面的评测协议） | `run.py transfer` |
| 规划 | 给目标画面，用模型和 CEM 搜动作，把受控物体推到目标；报成功率，并给不动、随机、真值规划三个参照 | `tools/plan_v7.py` |
| 物理状态读出、有效预测时长 | 在验证段真实画面的特征上拟合冻结线性探针（特征 → 真值状态），读长时程 8 步滚动的预测特征：物理单位误差曲线（到 128 tick）和 VPT（S25f） | `tools/state_readout.py fit/truth/rollout` |
| 反事实预测 | 同一起点换成 donor 的动作，比较探针读出的预测状态变化和重新仿真的真值变化（S25f） | `tools/state_readout.py counterfactual` |
| 模态频率对照（探索性） | PO-JEPA 学到的阻尼旋转块（衰减率、角频率）和线性场景的解析模态对照（S25f） | `tools/modal_spectrum.py` |

12 个场景都能跑动作探针和规划（S21b 接上了 `gray_scott`、`push`，S25a 接上了二阶场景）。规划的“状态误差”按场景取：小球场景是受控小球位置，
`advection_diffusion` 是 16×16 平均浓度场，`gray_scott` 是 U、V 的 16×16 池化场，`push` 是方块位姿（推杆在哪不算）。
`push` 的目标由“朝方块推”的动作生成（随机动作很少碰到方块），真值规划的代价用推杆加方块的完整状态。细节见 `tools/plan_v7.py` 文件头。
二阶场景（S25a，`src/po_jepa/configuration.py`）只比画面上看得到的位置，不比速度：探针的 *_px 列是整个构形（摆锤、小车和摆锤、全部质点或球）的像素距离，
`wave` 是 u 的 16×16 池化场；规划的状态误差是摆锤位置（`pendulum`）、小车和摆锤位置（`cart_pole`）、第 0 个受控质点或球的位置（`spring_chain`、`bouncing_balls`）、
u 的池化场（`wave`，门槛按场的 5%）。`spring_chain` 的弹簧硬，8 个 tick 的随机动作只把受控质点推开约 2 像素，目标门槛取 0.03（其他场景 0.15）。
探针、规划和特征噪声下限（`ac_context_check.py floor`）的在线编码跟数据集的 `tubelet` 走（S25b 第二段，`docs/segments/S25b2.md`）：`tubelet=pair` 时每个特征都是（1 tick 前的画面，这一帧）两帧编码，反事实终点的前一帧取反事实轨迹上一个 tick 的状态，规划目标的前一帧取目标动作序列上一个 tick 的状态，重规划画面的前一帧取实际执行轨迹上一个 tick 的状态；`plan_v7.py --test-variant` 要求训练和测试数据集的 `tubelet` 相同。

S25f 的读出（`src/po_jepa/runtime/state_readout.py`）用和动作探针 *_px 列同一个量当真值状态：小球、推杆方块和二阶场景的位置是像素，
`advection_diffusion`、`gray_scott`、`wave` 是池化场的 L2。探针每个数据集拟合一次（主实验缓存的验证段，和模型无关），
长时程读出用 S25c 的 8 步滚动，每 8 个 tick 一个点，VPT 是归一化误差（÷ 验证段状态总方差）一直不超过 0.05/0.1/0.25 的最长时间，
同时报探针在真实特征上的误差（读出的下限）。模态频率只对 `advection_diffusion`、`spring_chain`、`wave`（有解析的线性模态）、
只对 PO-JEPA 条件；二阶场景（`spring_chain`、`wave`）要用两帧编码（`~tubelet=pair`，任务表默认）的模型才有意义。

## 评测协议

训练只在基础场景上（`protocols.DEFAULT_SCENES`）。2026-12-05 起三个基础场景带调节项，让名字里的物理在默认数据里真的发生（任务单 `unified-plan/scenes/2026-12-05_scene-fixes-spec.md`，项目文件夹）：
`landscape~depth=0.25,drive=2,shape=multi_well`（原来 depth=1 时小球落到阱底就不动，100 条里 0 次越阱，动作几乎改不了终点；现在每条平均约 0.5 次越阱，势能和动作对终点的作用相当）、
`push~policy=goal`（随机策略下方块动的窗口只有 3–12%；goal 策略 29–54%，带 0.1 的探索噪声，模型仍要用动作）、
`spring_chain~drive=3,tubelet=pair`（原来动作对质点只改 1–2 像素）。`drive` 是场景自己的动作驱动强度，不用 `gain`，因为 `gain` 是 P4 那根轴；在相同的下达动作下、没有执行噪声和饱和时 `drive=k` 与 `gain=k` 的轨迹相同（goal、mixed 策略的下达动作按 `drive` 推算，模型看不到的 `gain` 不进推算，所以这两种策略下两者的数据集不同）（地形逐位相同，弹簧链只差矩阵指数的舍入），附加检验场 `double_well~gain=4` 用的是 `gain`，不在协议表里。`spring_chain~drive=3` 在 P4 重档（执行 9 倍）下约 3.5% 的测试轨迹有质点短暂穿过端墙（约 0.1% 的帧；线性弹簧模型允许，画面上像穿墙），不出画面。基础场景已有、协议又要改档的调节项（`landscape` 的 `depth`、`push` 的 `policy`）按新基础重新定档（倍数不变），其余撞名照旧报错。这三个场景的旧结果（v7.1 的地形、12-03 设计稿里推方块和弹簧链的小样本数字）属于旧定义，引用时注明。
测试按协议换调节项，每个协议在基础场景测试段同一批 200 条轨迹上评
（变体测试集的编号与基础场景测试段一一对应，初始随机抽样相同；`gray_scott` 的第 0 帧是按当前物理参数烧入后的状态，换 feed、kill 时第 0 帧的 U、V 也会不同，只有注入点相同），写法参照 CausalWorld：每个协议只动一类变量，P13 把物理、执行、
观察三类叠在一起。P0 是分布内（基础场景测试段本身）。强度分轻、标准、重三档：分布外评测
（`tools/make_v8_jobs.py --stage variants`）只评标准档，强度曲线（`--stage strength`）评轻档和重档。规划只在 P0 上做。

v7 的分布外测试表（`tools/make_v7_jobs.py` 的 `TEST_VARIANTS`，30 个）在 `double_well`、`van_der_pol`、`multi_particle`、`advection_diffusion` 四个场景上正好是这里对应协议的标准档，这四个场景 v7 编码的变体测试集可以复用；`landscape` 的基础场景和 P1、P2 档位 2026-12-05 起都改了，要按新基础重新生成，
v7 的表本身不改（v7 正式实验和仿真补跑都在用）。协议的唯一来源是 `src/po_jepa/protocols.py`，下表由
`tools/protocol_table.py --write` 生成。

<!-- protocols:begin（由 tools/protocol_table.py 生成，不要手改）-->
| 协议 | 类别 | 变什么 | 轻 | 标准 | 重 | 不适用的场景 |
|---|---|---|---|---|---|---|
| P1 物理参数 A | 物理 | 每个场景自己的第一个物理参数调大 | 见下表 | 见下表 | 见下表 | — |
| P2 物理参数 B | 物理 | 第二个物理参数（只有一个参数的场景把它往另一边调） | 见下表 | 见下表 | 见下表 | — |
| P3 过程噪声 | 物理 | dq = f dt + σ dW（只用于粒子类 ODE 场景） | `process_noise=0.05` | `process_noise=0.1` | `process_noise=0.2` | `advection_diffusion`、`gray_scott`、`push`、`pendulum`、`bouncing_balls`、`wave`、`cart_pole`、`spring_chain` |
| P4 执行增益 | 执行 | 执行动作 = 增益 × 下达动作（模型看不到） | `gain=1.5` | `gain=2` | `gain=3` | — |
| P5 执行延迟 | 执行 | 执行动作晚若干 tick（模型看不到） | — | `delay=1` | `delay=2` | — |
| P6 执行饱和 | 执行 | 执行动作按分量截断到 [−s, s]（模型看不到） | `saturation=0.4` | `saturation=0.3` | `saturation=0.15` | — |
| P7 采集策略 | 动作分布 | 测试轨迹的动作换成朝目标（goal）或一半朝目标（mixed）；基础已是 goal 的换成 mixed 或 random（`push`：轻 `policy=mixed`、标准 `policy=random`） | `policy=mixed` | `policy=goal` | — | `advection_diffusion`、`gray_scott`、`pendulum`、`bouncing_balls`、`wave`、`cart_pole`、`spring_chain` |
| P8 外观 | 观察 | 背景和受控物体颜色 | `color=white` | `background=checker,color=white` | `background=noise,color=blue` | — |
| P9 静止干扰光点 | 观察 | 灰色干扰光点，不受控制 | `distractors=1` | `distractors=2` | `distractors=4` | `advection_diffusion`、`gray_scott`、`wave` |
| P10 会动的干扰光点 | 观察 | 绕画面中心匀速转的灰色光点 | `movers=1` | `movers=2` | `movers=4` | `advection_diffusion`、`gray_scott`、`wave` |
| P11 像素噪声 | 观察 | 每帧独立的高斯像素噪声（0–255 刻度） | `pixel_noise=5` | `pixel_noise=10` | `pixel_noise=20` | — |
| P12 遮挡 | 观察 | 48×48 像素的静止遮挡块（部分可观测） | `occluders=1` | `occluders=2` | `occluders=3` | — |
| P13 组合 | 组合 | P1、P4、P8 的同一档叠加 | 见下表 | 见下表 | 见下表 | — |

P1、P2 各场景的档位（P13 用 P1 的同一档）：

| 场景 | P1 轻 | P1 标准 | P1 重 | P2 轻 | P2 标准 | P2 重 |
|---|---|---|---|---|---|---|
| `double_well` | `coupling=0.4` | `coupling=0.5` | `coupling=0.6` | `tilt=0.1` | `tilt=0.2` | `tilt=0.3` |
| `van_der_pol` | `mu=0.8` | `mu=1` | `mu=1.5` | `mu=0.35` | `mu=0.2` | `mu=0.1` |
| `multi_particle` | `repulsion=2` | `repulsion=2.5` | `repulsion=3` | `trap=0.65` | `trap=0.8` | `trap=1` |
| `advection_diffusion` | `diffusion=0.0005` | `diffusion=0.001` | `diffusion=0.002` | `flow=0.6` | `flow=0.8` | `flow=1` |
| `landscape` | `depth=0.375` | `depth=0.5` | `depth=0.75` | `depth=0.1875` | `depth=0.125` | `depth=0.0625` |
| `gray_scott` | `feed=0.043` | `feed=0.046` | `feed=0.05` | `kill=0.061` | `kill=0.062` | `kill=0.063` |
| `push` | `mu_s=0.45` | `mu_s=0.6` | `mu_s=0.9` | `slope=0.1` | `slope=0.2` | `slope=0.25` |
| `pendulum` | `g_over_l=12` | `g_over_l=14` | `g_over_l=16` | `damping=0.4` | `damping=0.6` | `damping=1` |
| `bouncing_balls` | `drag=0.4` | `drag=0.6` | `drag=1` | `restitution=0.8` | `restitution=0.7` | `restitution=0.5` |
| `wave` | `speed=0.2` | `speed=0.25` | `speed=0.3` | `damping=0.2` | `damping=0.3` | `damping=0.5` |
| `cart_pole` | `length=1.15` | `length=1.25` | `length=1.4` | `mass_ratio=0.5` | `mass_ratio=0.7` | `mass_ratio=1` |
| `spring_chain` | `stiffness=19` | `stiffness=21` | `stiffness=25` | `damping=0.2` | `damping=0.3` | `damping=0.5` |

适用的测试格：一阶 7 个场景合计标准档 82 个，轻档 75 个，重档 77 个；二阶 5 个场景合计标准档 53 个，轻档 48 个，重档 53 个。两者都在任务表默认里（S25b4）。二阶场景在任务表里写成 `<场景>~tubelet=pair`（两帧编码，S25b），测试数据集是基础调节项叠上测试项，所以也是两帧的，例如 P1 标准档 `pendulum~g_over_l=14,tubelet=pair`。不带 `tubelet=pair` 的单帧复制对照（标准档 53 个，轻档 48 个，重档 53 个，测试格相同）要显式 `make_v8_jobs.py --scenes` 才排。P0 分布内就是基础场景的测试段，不另编码。
<!-- protocols:end -->

## 生成与划分

- **划分**：按编号连续切，80% 训练、10% 验证、10% 测试，单位是完整轨迹。
- **条数**：可选 40、200、500、2000。
- **变体测试集**：只编码测试段（`encode_v7.py --splits test`），编号和基础场景的测试段一一对应。
- **时间采样测试集**（S24b 生成，S25d 接入）：`<场景>~<测试项>:2000` 的测试段，与主实验测试段同编号、同物理（`switch_offset` 只挪下达动作的段边界）。测试项是 `protocols.TIMING_TESTS`：`fps=2`、`fps=8`、`fps=16`、`jitter=0.4`、`exposure=1`、`switch_offset=0.5`。`encode_v7.py --variant … --splits test` 只编码测试段，帧数 32·fps/4 + 1（17/33/65/129），manifest 记每帧的实际时刻 `time_ticks`，`switch_offset` 的动作记成 1/4 tick 为单位的 `starts_subticks`/`ends_subticks`；读取是 `runtime/timing_cache.py`（`cache.py` 不改，`cache.read_window` 和 `run.py transfer` 都不收这种缓存）。`tools/timing_eval.py` 用 4 fps 基础场景上训练好的模型按帧评测：从主实验的测试起点所在的帧往后预测 n = 1、2、3、4、8、12 帧（时长是两帧的实际时刻差），一次直接预测和逐帧组合预测离真实特征的 JEPA 距离、两者之差；PO-JEPA、Transformer 直接收非整数时长和 tick 内部的切换时刻，V-JEPA 2-AC 按 tick 步进（动作取每个 tick 的平均，非整数时长在相邻两步之间线性插值），另记“一帧算一步、动作取帧间平均”的误差。任务表 `make_v8_jobs.py --stage timing`。时间采样不和 `horizon` ≠ 32 一起接，探针和规划仍拒绝时间采样。二阶场景的两帧编码（`tubelet=pair`，S25b3，`docs/segments/S25b3.md`）也能编时间采样测试集（`--variant tubelet=pair,fps=8` 等）：第 k 帧（时刻 t_k）的特征是（t_k − 1 tick 的画面，第 k 帧）两帧编码，前一帧固定在 0.25 s 前，不是视频里的上一帧（Jerry 2026-11-22 定；`timing.pair_frames` 另画，曝光窗口长度与主帧相同，像素噪声按“同一时刻同一张图”取，既不在整 tick 也不在任何一帧上时用流 13），manifest 的 tubelet 记录逐帧记前一帧的时刻和画面 SHA；fps = 2 也能编。
- **空间采样测试集**（S24c 生成，S25e 接入）：`<场景>~<测试项>:2000` 的测试段，与主实验测试段同编号、同物理、同动作，只有画面不同（分辨率和相机分布外）。测试项是 `protocols.SPACE_TESTS`：`resolution=192`、`resolution=320`、`resolution=384`、`zoom=0.75`、`pan=1,zoom=0.75`、`drift=0.5,pan=1,zoom=0.75`（相机三项都在 zoom=0.75 上叠）。`encode_v7.py --variant … --splits test` 只编码测试段，每条 33 帧，按原生分辨率编码（`po_jepa.native_encoder`：预处理输出 R×R、冻结编码器输入 R×R，不缩放回 256；上游 RoPE 的位置是整数 0…R/16−1），特征网格 R/16（12/16/20/24，384 时 float16 每条约 53 MB）；manifest 的 grid 是 [R/16, R/16]、多一个 `space` 记录，预处理记录和摘要是原生分辨率版，所以 `cache.read_window` 和 `run.py transfer` 都不收这种缓存，读取是 `runtime/space_cache.py`（`cache.py` 不改）。`tools/space_eval.py` 用基础场景上训练好的模型在主实验的测试窗口（起点 s、时长 1、2、3、4、8、12 tick）上直接预测：模型直接吃 R/16 × R/16 的原生特征（PO-JEPA 在这个网格上建图求模态，Transformer 的位置嵌入是归一化坐标的线性函数，V-JEPA 2-AC 用官方 RoPE 按 16/G 缩放位置），记空间采样测试集上的 JEPA 距离、基础测试集同一窗口上的 JEPA 距离、两者之差。任务表 `make_v8_jobs.py --stage space`。空间采样不和 `horizon` ≠ 32、时间采样一起接，探针和规划仍拒绝空间采样。两帧编码（`tubelet=pair`，S25b3）的空间采样测试集：帧都在整 tick 上，前一帧就是 `frames_with_prev` 的上一帧（按各自时刻的相机画），按原生分辨率两帧编码（`native_encoder.NativeClipEncoder`），tubelet 记录与 33 帧主缓存相同。
- **长时程测试集**（S24a）：`<场景>~horizon=128:2000` 的测试段（编号 1800–1999，每类 200 条、129 帧），就是主实验 2000 条测试段的延长。S25c 接上了编码和滚动评测：`encode_v7.py --variant horizon=128 --splits test` 只编码测试段、整条 129 帧都存（float16 每条约 93 MB，每类约 19 GB；按 33 帧一批送进编码器，前 33 帧的特征和主实验缓存相同）；`tools/long_rollout.py` 用基础场景上训练好的模型从 tick 0 滚：T = 16、24、32、48、64 时一次直接预测和每 8 步一段的组合预测离真实特征的 JEPA 距离、两者之差，以及 8 步滚动每隔 8 个 tick 的误差曲线（到 128）；任务表 `make_v8_jobs.py --stage long`。长时程缓存只用来评测（训练、`cache.read_window`、`run.py transfer` 都不收）。动作探针和规划遇到 `horizon` ≠ 32 仍直接报错。
- **桌面沙盒**（TT2）：主数据 `tabletop~tubelet=pair:2000` 三个划分都是 train 族；四个留出族 `tabletop~family=<族>,tubelet=pair:2000` 只编测试段（1800–1999），和主数据测试段同号配对（`ood_mass`、`ood_friction` 同号的布局、外观、动作都和 train 相同，只换物理参数）。画面在编码机器上按种子现生成；命令由 `tools/make_tabletop_jobs.py` 生成，编码器可切换（特征目录按编码器分开）。
- **数据规格 v1.4 的规律审计场景（spec=4，V14-integ，`docs/segments/V14_INTEG_LAW.md`）**：写法 `<场景>~horizon=64,prand=train,spec=4:2000`（prand 可为 train / combo / extrap，另可加 `shape=` 和 `tubelet=pair`；不接 `worlds`）。适用 10 个生成器：M1 `oscillator_net`、M3 `unequal_collisions`，v1.4 新场景 `projectile`、`spring_oscillator`、`open_chain`，以及运动学 / 牛顿五个圆盘场景（`tilt_single_puck`、`tilt_many_pucks`、`push_single_puck`、`push_all_pucks`、`push_one_puck_of_many`）。M1–M3 的旧写法（spec=1/2）不变；新 8 个只有 spec=4。含义：v1.4 模型（M1 阻尼 35% 为 0、其余 U[0, 0.1]），v1.4 排程（`schedule.SYSTEMS_V14`，M1 同盘来回推、A0 从静止开始），每条 65 帧、上下文 32、登记起点 32–56；每条轨迹都过生成后验收（σ = 1.21 px，3σ，推后 16 tick；片尾截断段只计数），不过就整条按重抽随机流重新生成（系数、初值、外观、动作都换，保留第一次的协议类别），第 0 次与不验收的生成逐位相同。manifest 的 `controls.schedule` 记排程、验收记录（第几次通过、被丢各次及原因、截断段数、规则）和教材目录字段；三个划分都按 65 帧编码（spec=4 的 horizon=64 是登记的时间协议，不是长时程测试集）；finalize 核全部生成源码的 SHA 是同一组且是当前代码、每条的验收记录（版本 v14、spec 4、判据、attempt 在 [0, 50)、被丢各次编号连续、计数非负、排程记录与动作段一致），只核记录、不重跑验收；编码报告 `law_v14` 汇总剔除率（超过 1% 报警）。汇总工具 `tools/v14_dataset_acceptance.py`（按系统出剔除率、按类别和推力时长、选择偏差格子、M1 阻尼分箱 {0, (0, 0.05], (0.05, 0.1]}）。2026-12-18 的 id 0–199 训练档：10 个场景 2000 次生成剔除 0 次。双井、单摆、弹球的 `schedule=v14` 不在这一段。 双井、单摆、弹球的 `schedule=v14` 见下一条。
- **数据规格 v1.4 的主场景（schedule=v14，V14-integ-dyn，`docs/segments/V14_INTEG_DYN.md`）**：写法 `double_well~horizon=64,prand=train,schedule=v14:2000`、`pendulum~horizon=64,prand=train,schedule=v14,tubelet=pair:2000`、`bouncing_balls~horizon=64,prand=train,schedule=v14:2000`（prand 必写，可为 train / combo / extrap）。只接 horizon、prand、schedule、tubelet、encoder 和观察项（sigma、color、background、distractors、movers、occluders、pixel_noise）；执行项、动作项、数据集级物理参数和时间/空间采样都不接。含义：单摆换成一维力矩（`second_order.PendulumTorque`，τ = u_x，u_y = 0），弹球 `BouncingBalls.v14()`；逐轨迹系数取 `variants.PRAND_V14`（双井 drive [3, 12]；单摆 g/l [0.5, 1.3]、阻尼 [0, 0.2]、drive [0.2, 0.6]；弹球 drive [1, 2.5]、drag [0, 0.15]、恢复系数 [0.6, 0.95]，外推区间见 `variants._v14_tables`）；v1.4 排程行（`schedule.SYSTEMS_V14`）；每条都过生成后验收（同上一条的判据，生产积分器做反事实；弹球推墙被挡的段标 "wall" 也剔），不过就按重抽流整条重生（系数流 16、初值流 0、动作流 1 都换，保留第 0 次的协议类别和 prand 分层），第 0 次与不验收逐位相同。manifest 的 `controls.schedule` 记排程、验收记录和这一次的系数与分层；编码报告 `main_v14` 汇总剔除率。汇总工具 `tools/v14_scenes_acceptance.py`（另报单 tick 超 48 px 的轨迹数）。旧写法（无 schedule、schedule=v13）逐位不变；单摆 PARAMS 允许范围下限放宽到 g/l 0.5、drive 0.2（默认值不变）。
- **编码**：冻结的 V-JEPA 2 ViT-g/16，权重 SHA 67129f…，上游提交 204698b，和 v3 起一直用的是同一套预处理。特征存 float16，每条约 24 MB。
- **可追溯**：每条轨迹的清单里记录场景、调节项、动作、每帧画面的 SHA、随机种子和生成代码的 SHA。

## 已知局限

- 模型只看单帧；二阶场景已登记，探针、规划、评测协议也接上了（S25a），两帧编码用调节项 `tubelet=pair`（S25b 第一段：`encode_v7` 的 33 帧缓存和长时程缓存；第二段：探针、规划、特征噪声下限的在线两帧编码；S25b3：时间采样、空间采样测试集的两帧编码；S25b4：`make_v8_jobs` 默认按 `<场景>~tubelet=pair` 排五个二阶场景，不带调节项的写法是单帧复制对照）。
- `process_noise` 只用于粒子类 ODE 场景；`policy` 不用于场方程（`advection_diffusion` 的动作是整场流速，`gray_scott` 是注入点速度，没有要推到目标的受控点），也不用于二阶场景（动作是力，`policy=goal` 的开环推算按“动作 ∝ 受控点速度”做，对它们不成立）。
- `cart_pole` 只受水平推力，`axes=y` 等于没有控制，不接受。
- `policy=goal` 是开环推算，不知道执行时的增益、延迟、噪声、饱和和场景的动力学，所以并不总能到目标；它的作用是让动作更多地作用在受控物体上（`push` 上推动方块的轨迹比例明显高于 random，实测见 `docs/segments/S21a.md` §4）。
- `gray_scott`、`push` 在 v8 的任务表（`tools/make_v8_jobs.py`）里，不在 v7 的任务表里。它们的真值规划参照每个 tick 的仿真比粒子类场景贵 10–20 倍，v8 任务表把它们的 `--oracle-samples` 降到 16（`gray_scott`）和 32（`push`）。
- 只画部分帧时（动作探针、规划），像素噪声按 tick 取整条轨迹同一份噪声（S21b 起）；以前单帧重画用的是第 0 帧的噪声。
- `push` 在 v6 的随机动作下，大约三分之一的轨迹真正推动了方块，动作的作用偏弱。
- 动作统一是二维，范围 [−0.5, 0.5]²。
- `tabletop` 的探针、规划、读出口径（`configuration.PX`）、时间和空间采样都没接；续算接口（`variant_trajectory`、`draw`、`hidden`）和读卷目标（`tabletop.planar_target`，物体平面位置和速度，空槽和掉桌的物体排除）TT3 接上了，考卷怎么用由考卷线程定；渲染像素随 MuJoCo 版本和 OpenGL 后端差末位，同一数据集的分片要在同一台机器上编。
- 长时程（`horizon` 64、128）只接了编码和滚动评测（S25c），动作探针和规划没接；时间采样（`fps`、`jitter`、`exposure`、`switch_offset`）只接了测试段的编码和按帧评测（S25d），不进训练、探针和规划，也不和长时程组合。控制周期仍是 0.25 s（`switch_offset` 只挪切换时刻）。空间采样（`resolution`、`zoom`、`pan`、`drift`）只接了测试段的编码和评测（S25e），同样不进训练、探针和规划，也不和长时程、时间采样组合；不同分辨率下 V-JEPA 2 的特征本身不同（不是同一组 token 的重采样），所以空间采样的误差差量的是“冻结编码器 + 模型”整条链的退化。
- 空间采样只缩小、不放大（放大会把画面边缘的物体切掉，违反“画面能看全状态”）；相机只平移、不旋转。光点和细线是点采样（光点 σ ≥ 3 画布像素，最大输出像素 2.7 画布像素）；场是格点之间的双线性插值，所以 `gray_scott`、`wave` 在相机里即使是 256、zoom 1 的视野也不是原来的 2×2 块复制（默认值不经过相机，逐位不变）。
- 曝光是窗口内有限个时刻的平均（间隔 ≤ 1/8 tick），快速运动时能看到分立的残影，不是连续积分；窗口早于轨迹起点的部分取起点。
- 带过程噪声的场景，tick 内部不在子步网格上的那一截短步，噪声取该子步布朗增量的线性插值（布朗桥的条件均值），不另抽随机数。
- 画面是合成的简单图形，和真实视频有差距。真实数据（DROID）放在下一阶段。

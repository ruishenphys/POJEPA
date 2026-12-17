# TT2：MuJoCo 桌面沙盒接进数据管线（第二阶段：登记、留出族、编码命令）

> **TT3 之后（`docs/segments/TT3.md`，2026-12-16）**：tick 改成 0.125 s（8 帧/秒，每条 4 s）、推杆改成有限力（0.2 kg、2 N）、续算接口和读卷目标接上、ood_count 与同号 train 配对（TT1-fix1）、BE 上界 L = 0.99（每 0.125 s tick）。下文里 0.25 s、8 s、“续算没接”、L = 1.06 的说法以 TT3 为准。

来源：统一方案 `unified-plan/unified-physics-operator/2026-12-15_unified-physics-operator-plan.md` §4.3、§4.5，总纲
`2026-12-15_one-line-commuting-diagram.md` §4（项目文件夹）。生成器见 `TT1.md`。基于 full-model b102508。

## 1. 改了什么

| 文件 | 改动 |
|---|---|
| `src/po_jepa/datasets.py` | `SYSTEMS` 末尾追加 `tabletop`（序号 12 = `tabletop.SYSTEM_INDEX`），前 12 个场景的随机流不变 |
| `src/po_jepa/variants.py` | `PARAMS["tabletop"] = {}`；新字段 `family`（只用于 tabletop，取 `TABLETOP_FAMILIES`）；`PAIR_SYSTEMS = SECOND_ORDER + (tabletop,)`，`tubelet=pair` 和 `tubelet_label` 按它判；tabletop 只收 `TABLETOP_KNOBS = (family, tubelet)`，其余调节项报错 |
| `src/po_jepa/systems.py` | `commanded_controls` 遇到 tabletop 走 `tabletop_controls`；新类 `TabletopSystem`（`frames_with_prev` 34 帧、`frames` 33 帧、`reference_trajectory`）；`REGISTRY["tabletop"]` |
| `src/po_jepa/tabletop.py` | `default_actions` 拆成 `default_segments`（分段）+ 展开，结果逐位不变（测试用 b102508 的原实现对照）；`HIDDEN_DIM = 56`、`padded_hidden` |
| `tools/encode_v7.py` | tabletop 时 `generator_source_sha256` 多记 `tabletop.py`，`environment` 多记 MuJoCo 版本、`MUJOCO_GL`、OpenGL 渲染器 |
| `tools/make_tabletop_jobs.py` | 新：生成编码、汇总、（可选）真值导出命令；编码器可切换 |
| `run.py` | `--system` 的选项加 `tabletop` |
| `DATASET.md` | 场景表、桌面沙盒段落、覆盖表（`tools/knob_coverage.py --write` 生成）、局限 |

不改任何已有场景的物理、动作、画面、随机流和缓存格式。`variants.Variant` 多一个默认 None 的字段，已有调节项字符串的解析和规范写法不变。

## 2. 场景、留出族和划分

- 数据集写法：`tabletop[~family=<族>][,tubelet=pair]:<条数>`。不写 `family` 就是 train 族（基础场景）。`family=train` 报错（避免同一份数据两种写法）。
- 族（`tabletop.FAMILIES`，各族只换一个因素；例外：TT4 起 ood_mass 的重物同时换质量和 μ）：`ood_pair`（部件组合含 {spring, tilt} 或 {stack, rim}）、`ood_count`（4 个物体）、`ood_mass`（随机一个物体质量比 4；TT4 起该物体 μ ∈ [0.1, 0.25]，由同号 train 的 μ 仿射映射，见 TT4.md）、`ood_friction`（全部 μ ∈ [0.02, 0.06]）。
- 划分沿用 `datasets` 的 80/10/10 按编号切。主数据 `tabletop~tubelet=pair:2000` 训练 0…1599、验证 1600…1799、ID 测试 1800…1999，都是 train 族。留出族只编测试段 1800…1999，与主数据测试段同号。同号配对的程度：`ood_mass`、`ood_friction` 的布局、外观、部件、动作和 train 逐位相同，只换物理参数（测试核；TT4 起 ood_mass 换的是重物的质量和 μ 两项）；`ood_count` 的前 m 个物体（m = 同号 train 的物体数）、推杆、部件和动作与同号 train 逐位相同，只多摆一个物体（TT1-fix1，随机流 15）；`ood_pair` 改了部件组合，布局和动作随之不同。
- 其余通用调节项（增益、噪声、外观、长时程、时间采样、空间采样、采集策略等）在 MuJoCo 画面和动作上没有实现，`variants.validate` 直接报错，不悄悄忽略。

## 3. 帧、动作、隐藏状态

- 帧约定同二阶场景：生成器每条 34 帧，下标 f = tick f−1；`frames()` 给 tick 0…32 的 33 帧，`frames_with_prev()` 给 34 帧，两帧编码 `tubelet=pair` 用（`encode_v7` 的二阶路径原样适用）。桌面沙盒一帧看不到速度，正式写法是 `tabletop~tubelet=pair`。
- 下达动作：生成器自己的开环“随机 + 找物体”（`tabletop.default_segments`，随机流 1，段长 {1,4,8}、20% 零段，非零段一半瞄向某物体的初始位置），包成 `simulation.TrajectoryControls`。只用初始布局、不读仿真状态，所以缓存读取核动作时只用 numpy（测试核没导入 mujoco）。执行动作 = `applied_ticks`（tabletop 不收控制类调节项，就是下达动作逐 tick 展开）。动作含义：推杆速度指令 v_cmd = 0.8 m/s × u；manifest 里 `units` 沿用全项目的固定字段名。
- 隐藏状态（`states.npy`）定宽 56 维：4 个物体槽 × 13（位置 3、四元数 4、线速度 3、角速度 3，世界系），物体 0…n−1 依次放，空槽 NaN；最后 4 列是推杆位置、速度。定宽是因为同一数据集里 n = 2、3 混着（`ood_count` 是 4）。真值带速度（总纲要求）。
- 完整真值（每 tick 接触冲量矩阵、推杆做功、弹簧冲量、接触开始事件、环境参数、MuJoCo 积分状态）不进特征缓存，用 `tools/tabletop_generate.py --family <族> --ids a:b --no-frames` 另导出（和编码器无关，CPU）。环境参数也可以随时用 `tabletop.sample_env(id, 族)` 只用 numpy 重算。
- 没接：续算接口（`variant_trajectory`、`draw`、`hidden`，反事实探针和规划用）、读出口径 `configuration.PX`、时间和空间采样。调用直接报错。

## 4. 编码命令（编码器可切换）

`python tools/make_tabletop_jobs.py --encoder vjepa2 [--shards 4] [--truth <目录>]` 打印分段命令（格式同 `make_v8_jobs.py`，能直接给 `tools/run_jobs.py`）：

- A 段（GPU）：5 个数据集（主数据三个划分、4 个留出族的测试段）× 分片的 `encode_v7.py encode`；
- B 段（CPU）：5 条 `finalize`；
- C 段（可选，CPU）：真值导出。

特征目录是 `<--features>/<编码器>/<场景>-2000`，换编码器不会和旧特征混。编码器表 `ENCODERS`：现在只有 `vjepa2`（`encode_v7` 钉死的 V-JEPA 2 ViT-g 权重 SHA）能用；`vjepa21`、`dinov2` 登记为“没接”，选它们直接报错。卡 ①（编码器判据）定了换编码器时，那个编码器的编码代码段合入后在 `ENCODERS` 里加一行，任务单其余不变。

画面在编码机器上按种子现生成（MuJoCo 仿真 + 渲染约 0.8～1 秒/条），不拷贝画面文件。渲染像素随 MuJoCo 版本和 OpenGL 后端（NVIDIA EGL、Mesa、Windows WGL）差末位，所以同一数据集的分片要在同一台机器、同一环境上编；manifest 的 `generation.environment` 记 `mujoco`、`mujoco_gl`、`gl_renderer`。

量级【估】：特征 float16 每条约 24 MB，主数据 2000 条约 48 GB，4 个留出族各 200 条共约 19 GB，合计约 67 GB；GPU 时间按 DW gain=4 的经验（每 2000 条约 0.5 GPU 时）约 0.7 GPU 时，加上仿真渲染每条约 1 秒（分片并行）。

## 5. BE 上界 L 和发散率（总纲要求报的量，TT1 已量）

按 Jerry 12-15 11:06 定的规则 L = max(0.4, 1.2 × 训练数据 8 tick 窗口最大发散率)，δ = 1e-2 标准化单位的有限扰动：train 族 0.877 → **L = 1.06**；ood_pair 1.21、ood_count 0.79、ood_mass 0.91、ood_friction 0.89（评测族，只报不定 L）。δ = 1e-4、1e-6 时数一直涨（接触处流不连续），归冻结后的“跳变”前提。数在项目文件夹 `unified-plan/mujoco-tabletop/flow_divergence.json` 的 `budget_rule` 键。CTX 分支的规则表 `configs/expansion_budget/simulator_rates.yaml` 现在只有 12 个场景，合入时补 tabletop。

## 6. 验收和结果（CPU 验证级：云端 Linux、Python 3.12.3、torch 2.11.0+cpu、MuJoCo 4.1.0、Mesa EGL llvmpipe）

`tests/test_tt2_tabletop_register.py`：
- 登记：序号 12、随机流熵 [1703, 1012, id, 流] 与生成器相同（写死），已有场景的熵不变；`state_dim = 56`；`run.py` 收 tabletop。
- 调节项：4 个族加 `tubelet=pair` 规范写法往返；`family=train` 和 16 种其他调节项在 tabletop 上报错；其他场景写 `family` 报错；覆盖表里 tabletop 只有 `tubelet`。
- 动作：5 个族 × 5 个编号，下达动作等于 `default_segments`，展开等于 `default_actions` 和 b102508 原实现；`ood_mass`、`ood_friction` 与 train 同号同布局同动作；子进程核对算动作不导入 mujoco。
- 画面和隐藏状态：4 个族各一条，`frames_with_prev` 与 `tabletop.generate` 逐位相同，`frames`、`reference_trajectory` 是后 33 帧，定宽布局（NaN 槽、推杆列、速度列）。
- 编码：假编码器在 CPU 上两个分片编 `tabletop~family=ood_mass,tubelet=pair:40` 的测试段 4 条 + finalize；核 states.npy、逐帧画面 SHA、tubelet 记录、下达动作、生成代码 SHA 和 MuJoCo 渲染记录。
- 命令生成：5 个数据集、留出族只编测试段、每条调节项规范、分段顺序、真值导出编号区间、没接的编码器报错。

结果和故意改坏见 PR 描述和交接（`交接/2026-12-15_tt2-tabletop-data-pipeline.md`）。

## 7. 局限

- 没有跑真编码器（云端没有 GPU 和 V-JEPA 2 权重）；真编码只在 GPU 机器上跑任务单时验证。
- 训练、标定、评测任务行没写：tabletop 的训练要等方法冻结和编码器定下来，主结构下的任务行由后续线程按 `make_v8_jobs.py` 的写法加。
- 4 fps 下摩擦滑行常在一帧内停下（TT1 §5），没改帧率。

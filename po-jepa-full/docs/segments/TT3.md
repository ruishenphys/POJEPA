# TT3：桌面沙盒修物理、接考卷（排查 2026-12-16 D7、D8、D9、E9）

依据：项目文件夹 `unified-plan/dataset-exam-audit/2026-12-16_classical-dataset-and-exam-audit.md` §2.6、§3 的 D7–D9、E9。
Jerry 2026-12-16 01:14 UTC 卡上定：帧率和推杆“两样都改”。改了生成的数据：按 TT2（49b4d4a）或 TT1-fix1（5818134）生成、编码的沙盒数据都不能用。

## 1. 改了什么

| 项 | 以前 | 现在 | 理由 |
|---|---|---|---|
| D7 控制 tick | 0.25 s（4 帧/秒，每条 8 s），步长 2 ms，125 子步 | **0.125 s（8 帧/秒，每条 4 s）**，步长 **1.25 ms**，100 子步；仍是 32 tick、34 帧（数据集 33 帧），编码量不变 | μ = 0.3、1 m/s 的滑行约 0.34 s 就停，以前在一帧多一点内结束，现在跨约 3 帧；碰撞前后的速度变化也多一帧可看 |
| D7 去抖 | 10 子步（20 ms） | 16 子步（仍是 20 ms） | 时长不变 |
| D7 恢复系数表 | 按 2 ms 标定 | `tools/tabletop_calibrate.py restitution --write` 按 1.25 ms 重标 | 表依赖步长 |
| D8 推杆 | 1 kg、kv 200 N·s/m、力上限 40 N（几乎按运动学推走，质量只在物体互撞时起作用） | **0.2 kg、kv 50、力上限 2 N** | 2 N 约等于训练族最大的滑动摩擦力（0.4 kg × μ 0.5 × g = 1.96 N）：推动受力限制，a = F/m 看得出；kv·DT/m = 0.31 < 1，饱和时一步的速度变化小于线性区宽度 F/kv，不抖（0.1 kg、kv 200 时实测在 ±0.02 m/s 间来回跳） |
| D9 掉桌 | 读出、比较都没管 | `tabletop.planar_target` 的掩码去掉掉桌的物体（中心 z ≤ 0）；配对比较用 `tabletop.paired_mask`（两条轨迹里都在桌上才算） | 默认开矮墙会拆掉留出组合 {stack, rim}，所以不开 |
| E9 续算 | `TabletopSystem.variant_trajectory / draw / hidden` 报 NotImplementedError | 接上，见 §2 | 考卷要参照答卷 |

“两帧编码”的前一帧仍是 1 tick 前，现在是 0.125 s 前。2-D 场景的 tick 仍是 0.25 s，沙盒的 tick 只在 `tabletop.PERIOD` 里。

## 2. 考卷接口（E9）

- `TabletopSystem.variant_trajectory(id, v, controls=None, start=0, state=None, ticks=None)`：返回 MuJoCo 积分状态（`mjSTATE_INTEGRATION`，长度 23 + 31n）[ticks+1, S]。state=None、start=0 时从 tick 0 出发（`tabletop.start_state`：初值 + 零动作预跑），与 `frames()` 用的仿真逐位相同；从任意 tick 的状态续算也逐位相同（测试核）。参数是这条轨迹自己的真参数；controls 换动作（经 `applied_ticks`）。
- `hidden(states)`：积分状态 → 56 维 `padded_hidden`（`tabletop.hidden_from_states`，与 `frames()` 的隐藏状态逐位相同，世界系角速度用与 `_frame_record` 同一个 einsum）。
- `draw(states, id, v, ticks)`：画积分状态，与 `frames()` 同一帧逐位相同（沙盒没有像素噪声，ticks 只核长度）。
- 读卷目标 `tabletop.planar_target(hidden)` → (target [F, 4, 4]，mask [F, 4])：每个物体槽的平面位置和速度 (x, y, vx, vy)（世界系，米、米/秒）；空槽和掉桌的物体 mask = False、target = NaN。高度、朝向、角速度不在目标里。
- 起点重建 `tabletop.with_planar(scene, state, planar [n,4], pusher=None)`：把积分状态里各物体的平面位置、速度换成读出值；高度、朝向、竖直和角速度取真值，推杆默认也取真值（注明）；参数用真参数。某一行全 NaN 时保留真值。换过的状态可能穿插，`advance` 会推开或者报 FloatingPointError。
- 没做：探针（`probe_actions`）、规划（`plan_v7`）、读出口径 `configuration.PX`、时间和空间采样仍没接沙盒；考卷怎么用这些接口由考卷线程定。

## 3. 量出来的数（云端 CPU，`unified-plan/mujoco-tabletop/tt3/`）

- 推杆标定 `tt3/pusher_mass_sweep.py`（id 1800–1999，ood_mass 与同号 train 配对，看加重 4 倍的那个物体）：

| 推杆 | 两条里该物体位置最大差（中位数） | 超过 3 像素的比例 | 路程比 重/轻（中位数） | train 所有物体总路程 |
|---|---|---|---|---|
| TT1 的推杆（1 kg、kv 200、40 N） | 3.7 px | 58% | 0.96 | 0.98 m |
| **TT3（0.2 kg、kv 50、2 N）** | **11.7 px** | **76%** | **0.56** | 0.85 m |

  都在新的 0.125 s tick（4 s 轨迹）上量；“该物体在 train 里动过”的约 170 条里统计。推杆受力限制后，所有物体总路程少约 13%。
- 样本统计（`tools/tabletop_generate.py`，每族 id 0–99，`tt3/results/sample_summary.json`）：掉桌物体比例 train 11.5%（以前 16.7%）、ood_pair 7.2%、ood_count 9.2%、ood_mass 10.5%、ood_friction 37.3%；有物体掉桌的轨迹 train 23%、ood_friction 49%。
- 物理核对（`tabletop_calibrate.py checks`）：滑行距离 0.35%、斜面加速度 1.0%、滚动减速 0.17%、动量 0、弹簧周期 0.02%、推杆速度 0、恢复系数往返 0.2%；两物体相碰的恢复系数 0.467 对 0.490（−4.7%，2 ms 时在 3% 内，测试容差放到 5%）。
- 发散率和 BE 上界（`tabletop_calibrate.budget_rates`，同 TT1-fix1 的规则和方法，`tt3/results/flow_divergence.json`）：train 族 δ = 1e-2 时 8 tick 窗口最大发散率 0.824 → **L = 0.99（每 tick，tick 现在是 0.125 s）**；以前 0.927 → 1.12（每 0.25 s tick）。其他族 0.62–0.84（只报）；δ = 1e-4、1e-6 时 1.2–1.4、1.8（接触处流不连续，同以前）。

## 4. 验收

- `tests/test_tt3_tabletop_physics_exam.py`：时间基、推杆常数和不抖、重物加速慢和摩擦过大推不动、推杆冲量上限、积分状态布局和逐位解码、续算逐位、换动作、坏调用、读卷目标和掩码、掉桌和配对掩码（含 ood_count 多出的物体）、起点重建只换平面状态。
- 改了的旧测试：`test_tabletop.py` 的时间常数、时刻、动量平衡（× PERIOD）、推杆位移、恢复系数（容差和表项）；`test_tt2_tabletop_register.py` 的“续算没接”改成只核 policy 和 steps_per_tick。
- 故意改坏 15 处全抓到（第一轮漏 1 处：配对掩码的 m 偏一位，补了 ood_count 的用例）。

## 5. Codex 审核（TT3-fix1，2026-12-16）

Codex 审 TT2 + TT3（61b6704）：需修改，P1 2、P2 3、P3 2，都核实属实并改了（它的环境没装 MuJoCo，测试没跑，结论靠读代码和内存探针）。

| # | 问题 | 改法 |
|---|---|---|
| P1-1 | 编码 manifest 的帧时刻、两帧编码的前一帧偏移、缓存读出的窗口时刻和动作段都写死 0.25 s，沙盒的 4 s 轨迹被记成 8 s | 见下面 TT3-fix2：`time_seconds` 明确定义为所有 v7 场景共用的模型时钟（一个 tick 记 0.25 s），沙盒的物理时长另记 `physical_tick_seconds = 0.125`（manifest、编码报告；`systems.control_period(system)`），finalize 核它 |
| P1-2 | 同一输出目录里旧版生成器编的轨迹会被跳过、汇总照样通过，新旧物理会混进一个数据集 | tabletop：encode 遇到已完成的轨迹先比 `tabletop.py` 的 SHA，不同就报错退出；finalize 要求所有轨迹同一版 `tabletop.py`，报告记 `tabletop_generator_sha256` |
| P2-3 | 新测试无条件设 `MUJOCO_GL=egl`，Windows 上 MuJoCo 不支持 | 只在无 DISPLAY 的 Linux 上默认 EGL（同 `test_tabletop.py`）；`equal_nan` 只对 tabletop 放开 |
| P2-4 | 接上续算后，规划和动作探针没拒绝 tabletop，会把积分状态的前两列（时间、推杆 x）当状态摘要 | `plan_v7`、`probe_actions` 在建模型、读特征之前拒绝 tabletop |
| P2-5 | `initial_state` 沉降出错时重力不恢复，缓存的 Scene 留着竖直重力 | `try/finally` 恢复 |
| P3-6 | `tabletop~fps=4`、`gain=1` 这类显式写默认值能解析 | `variants.parse` 按名字只收 family、tubelet |
| P3-7 | TT2.md 的 ood_count 配对、systems 里的步长说明、DATASET.md 开头的“4 fps”过时 | 改正 |

Codex 另提、记下不改的：推杆力上限是每轴 2 N，合力最大 2√2 N；kv·DT/m < 1 只对没有接触的单轴情形充分，有接触时不抖没有证明（测试只核了空推杆）；`with_planar` 之后 `_check_sane` 通过不等于穿插已消除，考卷要记录重建是否有效；z ≤ 0 的掉桌判据下，越过桌边但中心还在桌面以上的物体还没被掩掉；两物体相碰恢复系数容差 3% → 5% 是放宽验收，不是精度没变。

TT3-fix2（同日，合入前全量回归发现）：fix1 第一版把 `runtime/cache.py` 的帧时刻核对、`_window_controls` 的 ControlSpec 周期和窗口时刻改成按场景取周期，全量回归里 `test_cache_py_unchanged`（S18a 钉的 SHA）和 `test_simulation_control_spec_is_the_one_cache_uses` 失败。cache.py 在训练的源码身份里、被锁定，评测（`evaluation.py`）也要求 ControlSpec 周期 = 0.25 s，所以那一版会让沙盒缓存进不了评测。改成：cache.py、`ac_context_check.py`、`variants.tubelet_record / check_tubelet_record` 回到 61b6704 原样；manifest 和缓存里的 `time_seconds`（含两帧编码记录里的）是模型时钟，模型看到的控制和时长以 tick 计，与 TT3 前相同；沙盒的物理时长只在 `physical_tick_seconds`（0.125）和 `clock_note` 里。读沙盒数据时，物理秒数 = tick × 0.125，不能直接用 `time_seconds`。


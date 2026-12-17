# TT4：桌面沙盒推杆生成器按甲修改（Jerry 2026-12-17 12:20 UTC）

依据：沙盒验收线程的扫描（项目文件夹 `unified-plan/mujoco-tabletop/acceptance/`，`ttsweep.py`、`sweep_summary.csv`）和 Jerry 12:20 UTC 在卡上选的甲。改了生成的数据：按 TT3（b2e98a9）及以后生成、编码的沙盒数据都不能用（train 族的动作变了，ood_mass 族的重物 μ 变了）。

## 1. 改了什么

| 项 | 以前（TT3） | 现在（TT4） | 谁定的 |
|---|---|---|---|
| `SEEK_PROB`（非零动作段里朝物体冲的比例） | 0.5 | **0.9** | Jerry 甲 |
| ood_mass 里质量 ×4 那个物体的 μ | 和其他物体一样在 [0.1, 0.5] | **[0.1, 0.25]**（`MU_OOD_MASS_HEAVY`），其他物体不变 | Jerry 甲 |
| 推杆力上限 | 每轴 2 N | 不变 | Jerry 甲 |
| 动作段长 | {1, 4, 8} tick | 不变 | Jerry 甲 |

- 重物 μ 的抽法（自定）：不新增随机数。把同一个物体在随机流 13 上原有的 train 抽样 μ_train ∈ [0.1, 0.5] 仿射映到 [0.1, 0.25]：μ = 0.1 + (μ_train − 0.1) × 0.15/0.4（`tabletop._heavy_mu`）。均匀分布映成均匀分布；流 13 其余所有抽样、布局、外观、动作和同号 train 逐位相同；μ 与同号 train 单调对应。
- 物理依据：μ m g ≤ 0.25 × 0.8 kg × 9.81 = 1.96 N < 2 N，重物沿单轴也推得动（以前 μ 到 0.5 时要 3.9 N，超过两轴合力上限 2.83 N）。
- 后果（要知道）：ood_mass 和同号 train 现在对重物差两个因素（质量和 μ），不再是“只换一个因素”。只看质量的配对要用“同一 ood_mass 场景、只把重物质量改回 train 值”的对照（`tt4/scripts/tt4_sweep.py` 的 control）。
- 动作随机流 1 的抽样顺序不变（长度、置零、seek、目标、随机值），只是 seek 的门槛从 0.5 变 0.9。

## 2. 重算的数（云端 CPU，Python 3.13、MuJoCo 4.1.0、numpy 2.4.3；结果在项目文件夹 `unified-plan/mujoco-tabletop/tt4/`）

- 逐段扫描（`ttsweep.py` 的同一套函数，段长 {1,4,8}、seek 0.9、2 N；train 0–99 与验收线程 s90_f2 格逐位相同，自动核过）：

| 量 | TT3 | TT4 |
|---|---|---|
| 训练族被推杆碰到的物体比例 | 58% | 71% |
| 没有任何推杆接触的轨迹 | 17% | 6% |
| 又重又糙（≥ 0.32 kg、μ ≥ 0.37）且被碰到的物体，8 tick 窗口效果 ≥ 3f（6.9 px） | 63% | 82% |
| 非零动作段单段置零后 8 tick 内效果 ≥ 3f | 35% | 39% |
| 其中朝物体冲 1 / 4 / 8 tick | 35 / 49 / 56% | 39 / 47 / 39% |
| 其中随机方向 1 / 4 / 8 tick | 26 / 22 / 18% | 12 / 19 / 21% |
| ood_mass 重物被碰到的比例（1800–1899） | 58% | 66% |
| 重物被碰到时 8 tick 效果 ≥ 3f | 55%（中位 9.2 px） | 77%（中位 21.2 px；1800–1999 为 77%、18.1 px） |
| 按重物 μ 分箱 [0.10,0.15) / [0.15,0.20) / [0.20,0.25) | — | 80% / 94% / 55% |

- 质量对比（同 μ、只差质量，ids 1800–1999，轻物路程 > 1 cm 的 184 条）：重/轻路程比中位 0.76，两条里重物位置最大差中位 12.1 px，> 3 px 的 84%。TT3 的配对路程比 0.39 里含大量推不动（重物 μ 高时比值接近 0），不是同一回事；甲卡上写的“质量对比度 0.39→0.36”是没限 μ 的扫描，限 μ 后实际是 0.76。
- 推杆标定（`tt3/pusher_mass_sweep.py` 的 TT3 推杆，ids 1800–1999，ood_mass 对同号 train；注意现在两边重物 μ 不同）：位置最大差中位 11.7 → 10.8 px，> 3 px 的比例 76% → 89%，路程比中位 0.56 → 0.83，推杆跟不上命令的 tick 比例 3.0% → 2.2%，空推杆速度误差不变，train 全部物体总路程 0.85 → 0.91 m。
- 样本统计（`tools/tabletop_generate.py --no-frames`，每族 0–99）：掉桌物体比例 train 11.2%（TT3 11.5%）、ood_pair 8.8%（7.2%）、ood_count 9.8%（9.2%）、ood_mass 10.7%（10.5%）、ood_friction 36.7%（37.3%）；有物体掉桌的轨迹 train 24%（23%）、ood_friction 48%（49%）；有推杆接触的轨迹 train 94%（83%）。
- 发散率和 L（`tabletop_calibrate.budget_rates`，同 TT3 的规则与方法，每族 4 条）：train 族 δ = 1e-2 时 8 tick 窗口最大发散率 0.740 → **L = 0.89**（TT3 0.824 → 0.99）；其他族 0.72–0.79（只报）。
- 物理核对（`tabletop_calibrate.py checks`）没重跑：只测单物体解析情形，不经过 `sample_env` 和 `default_segments`，本段没改到。

## 3. 验收

- `tests/test_tt4_tabletop_generator.py`：常数与“最重物体在最大新 μ 下滑动摩擦 < 力上限”；重物 μ 的映射（端点、中点、单调、线性）；ood_mass 只有重物的质量和 μ 与同号 train 不同、μ 覆盖 [0.1, 0.25] 且大致均匀；其他族 μ 不受影响；不读 `SEEK_PROB`、按随机流重放把段分成置零 / 随机 / 朝物体，朝物体占非零段 0.87–0.93；0.8 kg、μ 0.25 的方块被单轴推动 > 3 cm，μ 0.5 推不动。
- 改了的旧测试：`test_tabletop.py` 的 `test_family_factors`（ood_mass 重物 μ ∈ [0.1, 0.25]）、`test_single_factor_shift_keeps_the_rest_of_the_environment`（ood_mass 允许重物的质量和 μ 都变，μ 等于映射值）。
- 相关 4 个测试文件 108 项通过（`test_tt4_tabletop_generator.py`、`test_tabletop.py`、`test_tt3_tabletop_physics_exam.py`、`test_tt2_tabletop_register.py`）。故意改坏 15 处全抓到（`tt4/scripts/mutate.py`，`tt4/results/mutations.json`）。
- MANIFEST 用 Python 3.12 的 `tools/refresh_manifests.py` 重算，只改了 tabletop.py、test_tabletop.py 两行并加了新测试一行。

## 4. 没做 / 待定

- 逐段判的口径（按 8 tick 窗口判，还是先跑零动作再瞄准）、随机方向段算不算必须推到物体：Jerry 还没定，本段没动。朝物体冲 8 tick 段的单段效果从 56% 降到 39%：seek 多了以后，后面的段仍瞄物体初位置（开环），物体已被前面的段推走，所以更容易落空；这正是待定口径要处理的问题。
- 新的最弱一角是 ood_mass 重物 μ ∈ [0.20, 0.25)：被碰到时 8 tick 效果 ≥ 3f 只有 55%（1.96 N 摩擦贴着 2 N 力上限）。

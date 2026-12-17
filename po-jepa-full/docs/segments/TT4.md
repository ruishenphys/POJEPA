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
- 物理依据：水平桌面上单独一个重物时，μ m g ≤ 0.25 × 0.8 kg × 9.81 = 1.96 N < 2 N，沿单轴也推得动（以前 μ 到 0.5 时要 3.9 N，超过两轴合力上限 2.83 N）。这只对孤立物体在水平面上成立（Codex TT4 P2-2）：5° 斜面往上推要 m g (μ cos θ + sin θ) ≈ 2.64 N，堆叠的底部还要加上顶上物体的重量，推着别的物体时也更大；这些情形下重物仍可能推不动。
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

- 质量对比（Codex TT4 P2-3 后按同一口径重算，`tt4/scripts/mass_contrast.py`）：ids 1800–1999，每条 ood_mass 场景和“只把重物质量改回 train 值、μ 不变”的同一场景比，动作相同；重物路程只算两端帧在两次运行里都在桌上的步（TT4-fix2 按 Codex TT4-fix1 的提示改成先差分再筛，免得跨过离桌的空档连线；只有 seek 组的数从 0.49、16% 变成 0.48、15%，其余不变），轻物路程 > 1 cm 才计。重/轻路程比中位：TT3 0.56（166 条，其中重物路程 < 1 cm 的推不动 19%）、seek 0.9 但 μ 不限 0.48（181 条，推不动 15%）、TT4 0.75（184 条，推不动 6%）；去掉推不动的：0.68 / 0.66 / 0.76；只看 μ ≤ 0.25 的：三者都是 0.75。即按各版生成器实际 μ 筛出的低摩擦子集，路程比中位数都约 0.75，新的 μ 映射下推不动的占比下降。这不是固定编号、固定实际 μ 的配对比较（TT3 和 seek 组只有 69/200 个编号 μ ≤ 0.25，TT4 是 200/200，而且 TT4 的映射也改了原本就低的 μ），所以不能据此说“同 μ 下质量效应不变”（Codex TT4-fix1 P2 收窄）。首版写的“TT3 0.39”是验收扫描里 ood_mass 对同号 train、不筛桌面帧、只取 1800–1899 的数，口径不同，不能和 0.76 直接比，作废。TT4 两条轨迹里重物位置最大差中位 12.1 px，> 3 px 的 84%（`tt4_sweep.py` 的 control，筛法同上但各自筛桌面帧）。
- 推杆标定（`tt3/pusher_mass_sweep.py` 的 TT3 推杆，ids 1800–1999，ood_mass 对同号 train；注意现在两边重物 μ 不同）：位置最大差中位 11.7 → 10.8 px，> 3 px 的比例 76% → 89%，路程比中位 0.56 → 0.83，推杆跟不上命令的 tick 比例 3.0% → 2.2%，空推杆速度误差不变，train 全部物体总路程 0.85 → 0.91 m。
- 样本统计（`tools/tabletop_generate.py --no-frames`，每族 0–99）：掉桌物体比例 train 11.2%（TT3 11.5%）、ood_pair 8.8%（7.2%）、ood_count 9.8%（9.2%）、ood_mass 10.7%（10.5%）、ood_friction 36.7%（37.3%）；有物体掉桌的轨迹 train 24%（23%）、ood_friction 48%（49%）；有推杆接触的轨迹 train 94%（83%）。
- 发散率和 L（`tabletop_calibrate.budget_rates`，同 TT3 的规则与方法，每族 4 条）：train 族 δ = 1e-2 时 8 tick 窗口最大发散率 0.740 → **L = 0.89**（TT3 0.824 → 0.99）；其他族 0.72–0.79（只报）。
- 物理核对（`tabletop_calibrate.py checks`）没重跑：只测单物体解析情形，不经过 `sample_env` 和 `default_segments`，本段没改到。

## 3. 验收

- `tests/test_tt4_tabletop_generator.py`（11 项：6 个函数 + 5 个族参数化）：常数与“最重物体在最大新 μ 下滑动摩擦 < 力上限”；重物 μ 的映射（端点、中点、单调、线性）；ood_mass 只有重物的质量和 μ 与同号 train 不同、μ 覆盖 [0.1, 0.25] 且大致均匀；其他族 μ 不受影响；不读 `SEEK_PROB`、按随机流重放把段分成置零 / 随机 / 朝物体，朝物体占非零段 0.87–0.93，且每个朝物体段的命令按规格（开环位置、目标初位置外推 0.1 m、段末到达、按轴截断）独立重算、逐个相等（五个族都核）；0.8 kg、μ 0.25 的方块被单轴推动 > 3 cm，μ 0.5 推不动。
- 改了的旧测试：`test_tabletop.py` 的 `test_family_factors`（ood_mass 重物 μ ∈ [0.1, 0.25]）、`test_single_factor_shift_keeps_the_rest_of_the_environment`（ood_mass 允许重物的质量和 μ 都变，μ 等于映射值）。
- 相关 4 个测试文件 113 项通过（fix1 后；首版 108）（`test_tt4_tabletop_generator.py`、`test_tabletop.py`、`test_tt3_tabletop_physics_exam.py`、`test_tt2_tabletop_register.py`）。故意改坏 15 处全抓到（`tt4/scripts/mutate.py`，`tt4/results/mutations.json`；fix1 后只认 pytest 退出码 1 且有 FAILED 行，不带 -x，把“SEEK_PROB 0.8”换成“seek 命令置零”，仍 15/15）。
- MANIFEST 用 Python 3.12 的 `tools/refresh_manifests.py` 重算，只改了 tabletop.py、test_tabletop.py 两行并加了新测试一行。

## 4. 没做 / 待定

- 逐段判的口径（按 8 tick 窗口判，还是先跑零动作再瞄准）、随机方向段算不算必须推到物体：Jerry 还没定，本段没动。朝物体冲 8 tick 段的单段效果从 56% 降到 39%：seek 多了以后，后面的段仍瞄物体初位置（开环），物体已被前面的段推走，所以更容易落空；这正是待定口径要处理的问题。
- 新的最弱一角是 ood_mass 重物 μ ∈ [0.20, 0.25)：被碰到时 8 tick 效果 ≥ 3f 只有 55%（1.96 N 摩擦贴着 2 N 力上限）。

## 5. Codex TT4 审核（2026-12-17 14:00 UTC，@ 8995081）与 TT4-fix1

需修改，1 P1、4 P2、1 P3，都核实属实并改了。Codex 实跑 3500 个环境逐字段比对：train、ood_pair、ood_count、ood_friction 与基线完全相同，ood_mass 只有重物 μ 变；seek 占比 89.9%。

| # | 问题 | 改法 |
|---|---|---|
| P1 | 版本防护只拦同一目录新旧混用；整套旧版或全没记 SHA 的缓存照样被接受（例：1814 号 ood_mass 新旧动作相同，只有重物 μ 0.3095 → 0.1786，核动作发现不了） | `encode_v7.finalize`：tabletop 的生成器 SHA 必须等于当前 `tabletop.py` 的 SHA；`runtime/data._v7_cache_metadata`：读 tabletop 缓存时 report 的 `tabletop_generator_sha256` 必须等于当前文件 SHA（按路径算，不导入 mujoco）。被锁定的 `runtime/cache.py` 不动。测试在 `test_tt2_tabletop_register.py` 的编码用例里加了：改 report 的 SHA 或删掉它都拒读；四条全换成同一个旧 SHA 时 finalize 拒绝 |
| P2-1 | TT2.md、variants.py、make_tabletop_jobs.py 仍说 ood_mass 只改一个因素 | 都注明 TT4 起 ood_mass 的重物同时换质量和 μ；tabletop.py 的常数注释同 |
| P2-2 | “μ m g < 2 N 就推得动”只对水平面孤立物体成立 | 文档和常数注释写明例外：5° 斜面往上约 2.64 N，堆叠底部和推着别的物体更大 |
| P2-3 | 0.39 和 0.76 口径不同 | 按同一口径重算三种生成器，见 §2；0.39 作废 |
| P2-4 | seek 占比测试只识别“不是随机”，seek 命令改成全零也过 | `_classify` 按规格独立重算每个 seek 命令并逐个比；新增五个族的参数化测试；改坏“seek 命令置零”被抓到 |
| P3 | 没 MuJoCo 时纯抽样测试也跳过；mutations.py 把任何非零退出算抓到；提示词写 8 个测试 | MuJoCo 只在推动测试里 importorskip；改坏脚本只认测试失败；测试数改正 |

## 6. Codex TT4-fix1 复审（2026-12-17，@ d718647）与 TT4-fix2

需修改，1 P1、2 P2，都核实属实并改了（TT4-fix2 提交在 TT5 分支上，和 TT5 一起送审）。fix1 的 finalize 和根目录加载检查本身通过。

| # | 问题 | 改法 |
|---|---|---|
| P1 | `tools/fit_coarse_code.py` 直接调 `cache.read_window`，绕过根目录的生成器版本检查，旧版沙盒缓存能拿去拟合粗码（例：ood_mass 训练第 11 条（底层 10）动作逐位相同，只有重物 μ 0.348 → 0.193） | 拟合前先调 `data.approved_cache_metadata(features_root, splits=("train",))`，每个窗口的 manifest SHA 再和已核的整套缓存逐个比；被锁定的 `runtime/cache.py` 不动 |
| P2 | 加载测试只改 report、保留当前版 manifest；“拿 report 和 manifest 比”的错误防护也能过 | `test_tt4_tabletop_generator.py` 新增合成元数据测试：report、逐轨迹 manifest、各级 COMPLETE 全部一致地记旧 SHA 或都不记时，加载器和 `approved_cache_metadata` 都拒绝，期望值是独立算的当前文件 SHA；粗码拟合入口同样拒绝且一个窗口也不读，manifest 不符的单个窗口也拒绝。核过 Codex 说的两种错误防护（拿 manifest 比、拟合入口只核 manifest）都会被抓到 |
| P2 | “同 μ 下质量效应没变”证据不够 | §2 收窄成“按各版实际 μ 筛的低摩擦子集，中位数都约 0.75；新映射下推不动的占比下降”；`mass_contrast.py` 的路程改成先差分、两端都在桌上才计，重跑后只有 seek 组 0.49 → 0.48、16% → 15% |

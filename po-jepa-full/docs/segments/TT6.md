# TT6：沙盒生成后验收（Jerry 2026-12-17 16:03 UTC）

依据：Jerry 16:03 UTC 定的规则（协调者转述细则）：生成后逐段判，段后 16 tick 完整落在片内的段，有它和没它的画面差不到 3σ（σ = 1.21 px，线 3.63 px）就把整条轨迹丢掉、重抽重生成（系数、初值、动作都换，动作仍开环）；沙盒看推杆本身，推杆被挡住推不动也丢；片尾截断段只报数；记录剔除率，超过 1% 报警。V14-core 的公共实现是 `physlaw.learnability.AcceptRule / generate_accepted / retry_entropy`（分支 `seg/V14-core-shared`）；沙盒不走 `learnability.trajectories`，所以在 `tabletop.py` 里按同一约定实现。改了生成的数据：被丢的轨迹换成了新抽样，按 TT5 及以前生成、编码的沙盒数据都要重编。

轨迹编号按协作约定 §10 写段内序号（从 1 数），括号里是底层编号。

## 1. 改了什么

| 项 | 以前（TT5） | 现在（TT6） |
|---|---|---|
| 随机流种子 | `[1703, 1012, id, stream]` | 第 a 次抽样：a = 0 不变；a ≥ 1 加 `[7919, a]`（`retry_entropy`，与 learnability.RETRY_TAG 同） |
| 抽样入口 | `sample_env(id, family)` | `sample_env(id, family, attempt=0)` 是原始抽样；`Env.attempt` 记第几次，`default_segments` 用同一个 attempt 抽动作 |
| 数据集用哪条 | 第一次抽样 | `dataset_env(id, family)` = 验收通过的那一次（`accepted_attempt`）；`generate()` 默认也取它，`generate(..., attempt=k)` 取原始第 k 次 |
| 验收 | 无 | `segment_visibility` 逐段判，`accept` 逐次重抽到通过（最多 50 次重试，再不过报错） |
| 缓存键 | tabletop.py 的 SHA | 不变；验收表 `ACCEPT_RETRIES` 由 `tools/tabletop_accept.py --write` 写在 tabletop.py 里，所以 SHA 已经覆盖它 |
| 编码 manifest | — | 每条加 `tabletop_acceptance`（attempt、各随机流 entropy、判据）；finalize 逐条核它等于当前表；report 加 `tabletop_regenerated_ids` |

判法细节（`segment_visibility`）：从段起点的状态（`states[a+1]`）把这一段置零续算，与原轨迹比较推杆平面位置，窗口是段内加段后 16 tick（tick a … min(b+16, 32)−1 的末态），取最大距离；距离按相机 "main" 把推杆中心投影到 256×256 画面上量（`pusher_pixels`，TT6-fix1；首版用固定 220 px/m，见 §6）。续算与从头重跑逐位相等（测试核）。整窗 = b + 16 ≤ 32。只记原因、不豁免：`range`（推杆碰到行程边）、`blocked`（段内推杆碰到物体）、`weak`（都不是）。

自定（Jerry 没定过的）：
- 每个（族, 编号）各自验收、各自重抽。ood 族与同号 train 的配对在“同号、同 attempt”下成立；attempt 不同的配对见 §2 列表，做配对比较时要剔除。另一种做法是同号所有族共用一个 attempt（任一族不过就一起换），会让 train 的测试轨迹受 ood 变体的筛选影响，没采用。
- 表的覆盖：train 族 0–7999（含 DATA8K 的全部训练号），四个留出族 0–1999（基础条数 40–2000 的全部编号）；表外编号现算并缓存在进程里。
- 投影点取推杆中心（圆柱几何中心），不是画面里推杆露出部分的质心（Jerry 2026-12-17 23:18 UTC 卡上选 A，见 §6）。

## 2. 实测剔除率（TT6-fix1，相机投影读数；云端 CPU，Python 3.12、MuJoCo 4.1.0、numpy 2.4.3；`tools/tabletop_accept.py`，结果在项目文件夹 `unified-plan/mujoco-tabletop/tt6/`）

| 族 | 编号 | 生成 / 丢弃 | 剔除率 | 原因 | 整窗段 | 截断段 < 3σ（只报） | 通过轨迹最小整窗效果 |
|---|---|---|---|---|---|---|---|
| train | 0–7999 | 8015 / 15 | 0.19% | 挡住 12、行程边 2、自由推杆 1 | 22379 | 11 / 28623 | 3.72 px |
| ood_pair | 0–1999 | 2006 / 6 | 0.30% | 挡住 6 | 5617 | 9 / 7080 | 4.09 px |
| ood_count | 0–1999 | 2002 / 2 | 0.10% | 挡住 2 | 5623 | 3 / 7080 | 3.68 px |
| ood_mass | 0–1999 | 2010 / 10 | 0.50% | 挡住 10 | 5614 | 10 / 7078 | 3.94 px |
| ood_friction | 0–1999 | 2000 / 0 | 0% | — | 5629 | 0 / 7079 | 4.39 px |

- 全部族低于 1%，不报警；每条最多重试 1 次。唯一的自由推杆失败是训练第 5402 条（5401）第 4 tick 的 1 tick 段：推杆沿纵深方向走，220 px/m 下 4.66 px、画面上只有 3.60 px。
- 与首版（220 px/m）比：多丢 8 条（train 628、1908、3305、5401、7922，ood_pair 162、969，ood_mass 1932），少丢 3 条（train 508、5652，ood_count 508）。
- 同号配对被打断的（该族与 train 的 attempt 不同）：ood_pair 162、969、1107、1908、1918；ood_count 1908；ood_mass 508、628、661、801、815、1314、1370、1545、1592、1908、1932；ood_friction 269、628、1908。落在测试段（1800–1999）里的：ood_pair 1908、1918，ood_count 1908，ood_mass 1908、1932，ood_friction 1908。

## 3. 验证

- `tests/test_tt6_tabletop_acceptance.py` 15 项（fix1 加了投影与独立针孔模型、与渲染画面推杆顶面质心的对照）（1 项在 V14-core 合入前跳过：核对常数与 learnability 一致；拿 V14-core 的 physlaw 临时放进来跑过，通过）。沙盒相关 6 个测试文件 156 过、1 跳过（fix1 后）。
- 故意改坏 15 处（`tt6/scripts/mutate6.py`）：第一轮 14/15，漏的是“动作流不跟 attempt”（环境变了动作也会变，旧测试看不出），补了“同一环境只改 attempt 字段、分段必须变”的测试后 15/15。
- 第一次就通过的轨迹与 TT5 逐位相同（attempt 0 的 entropy 不变；TT2–TT5 的逐位测试全过）。

## 4. 代价

- 生成前要先算验收：每条约 0.18 s（1 次全程 + 每个非零段一次续算，不渲染），覆盖范围 16000 条在 4 核上 14 分钟。表已写进 tabletop.py，编码时查表，不再多算。
- 改 tabletop.py 里任何影响物理或动作的东西，都要重跑 `python tools/tabletop_accept.py OUT --write` 更新表（test_table_recheck_sample 抽查会报错）。

## 5. 沙盒仿真器包 tabletop-sandbox（SIM2）怎么同步

SIM2（`seg/SIM2-tabletop-sandbox-package` dc2485f）的 `tabletop-sandbox/src/tabletop_sandbox/core.py` 是 `po_jepa/tabletop.py` 的逐字节拷贝（测试核哈希）。TT6 合入后：
1. 把新的 tabletop.py 原样拷成 core.py（验收表随文件一起过去），哈希测试自然对上。
2. “数据集场景”入口改成验收后的抽样：`sim.py:193` 的 `tt.sample_env(int(trajectory_id), family)`、`experiments.py:526`（dataset 实验）、`cli.py:128`（`generate` 命令，成对样本）、`examples/paired_samples.py:5` 都改成 `dataset_env`；否则拿到的是未验收的第一次抽样。`default_actions(tid, env)` 不用改（动作跟 env.attempt 走）。
3. 包测试用的编号（0、7、11 等）都不在重抽表里，“与生成器逐位相同”的期望不变；建议加一条用训练第 270 条（269）的测试，核包的数据集场景等于 `generate(269)`。
4. 包里另外暴露 `accept / segment_visibility`，供在线使用者自己验收（可选）。TT4 合入后让 tabletop.py 改为从包引用的计划不变。

## 6. TT6-fix1：Codex TT6 审核（1 P1、1 P2）

- P1（改判据；Jerry 2026-12-17 23:18 UTC 卡上选 A“按相机投影推杆中心算”）：固定 220 px/m 与画面实际像素的比值在 0.69–1.30 之间（44865 个整窗段，`tt6/scripts/projection_check.py`、图 `tt6/fig_tt6_scale_vs_projection.png`）；Codex 反例 ood_mass 测试第 133 条（1932）第 3–10 tick：220 px/m 下 4.20 px，画面上 3.40 px。改为 `pusher_pixels` 相机投影，重建验收表，数见 §2；首版的图和数移到 `tt6/v1_220px/`、`tt6/results/acc_full_220px/`。
- P2：`tools/tabletop_accept.py` 读写文件指定 UTF-8（CP936 的 Windows 上 `--write` 会失败）。
- Codex 在 Windows 上重算时 train 7740、ood_count 628（首版）以及 ood_pair 162（fix1）的重抽决定与云端不同：都是推杆碰物体的段，云端压线（162 第 1 tick：云端 3.629 px，Windows 5.753 px），接触多的轨迹在不同平台上 MuJoCo 浮点结果会分叉。数据集以写进 tabletop.py 的表为准，各机器用同一套编号与 attempt；表外现算的编号才可能因平台不同而不同。根因（哪一步浮点先分叉）没有查。

## 7. TT6-fix2：Codex TT6-fix1 复审（1 P2）

- P2：`test_table_recheck_sample` 要求本机重算的“第一次通过的 attempt”等于表，在 Windows 上 ood_pair 162 失败（见上）。改为任何平台都只核两件事：`accepted_attempt` 按表返回、表里那个 attempt 在本机满足判据；“第一次通过的 attempt 相同”拆成 `test_table_first_pass_on_the_reference_platform`，只在建表平台（Linux、Python 3.12）跑。3.63 px 线不变。

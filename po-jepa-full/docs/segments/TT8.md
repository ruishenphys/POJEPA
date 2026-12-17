# TT8：把沙盒成对样本接进数据集和训练抽窗口

日期 2026-12-17。线程“把沙盒成对样本接进训练数据”。分支 `seg/TT8-tabletop-paired-dataset`，叠在 TT7 f5ebdd7 上。
依据：Jerry 2026-12-17 TT7 三张卡：19:09 UTC 卡 1 甲（成对样本只放进训练数据，损失不变，所有臂同一份数据，分支只取未来跨过分叉的窗口）；19:10 卡 2 100%（每条训练母轨迹配一条分支）；19:10 卡 3 只重抽分支动作（TT7 代码现值，不改）。

## 1. 做了什么

| 位置 | 改动 |
|---|---|
| `variants.py` | tabletop 新调节项 `pairs`（0/1，默认 0）。只用于 train 族；和 `family` 同写报错；其他系统报错。规范写法 `pairs=1,tubelet=pair` |
| `datasets.py` | `DatasetSpec` 带 `pairs=1` 时：`base_train` = 编号 0…count−1 里的训练条数（2000 条时 1600），`branch_ids` = 每条被配对的训练母轨迹 p 的分支 1,000,000 + p（`tabletop.is_paired`；现值 100%、没有被丢的，即 1000000…1001599），`train` = 1600 + 1600；训练段 `split_range` 是 `IdRanges(0…1599, 1000000…1001599)`；`train_id` 母轨迹在前、分支在后；`check_id`/`split_for` 收本数据集的分支编号；验证段、测试段不变。新方法 `branch_first_diff`（分支第一处与母轨迹下达动作不同的 tick d）、`window_allowed`、`trajectory_ids` |
| `runtime/learning.py`、`runtime/checks.py` | 训练抽窗口（正式训练、资源试跑两处）：抽到分支且 t0 + T ≤ d 时整行重抽（轨迹、起点、时长一起），所以抽样是“可用窗口”上的均匀分布。不带 pairs 的数据集每行一次就过，抽样序列与以前逐位相同（测试核） |
| `tools/encode_v7.py` | encode、finalize 按 `trajectory_ids()` 列轨迹（含分支）；分支目录名就是编号（`1000005/`） |
| `tools/make_tabletop_jobs.py` | 主数据改为 `tabletop~pairs=1,tubelet=pair`（训练段 3200 条，编码 4400 条）；真值导出按连续编号区间写两行 |

**窗口规则（TT8-fix1 起是 t0 + min(T, 3) > d，见 §6）为什么原来是 t0 + T > d**：沙盒仿真是确定的，分支在 tick d 开始前的状态、画面与母轨迹逐位相同（TT7 测试核过）。v7 窗口的输入是第 t0 帧特征、下达动作 u_{t0}…u_{t0+T−1}、目标第 t0+T 帧；t0 + T ≤ d 时三样都与母轨迹同一窗口逐位相同，是重复样本。t0 + T > d 时目标不同（t0 ≤ d 时输入相同，是真正的“同输入不同动作”；t0 > d 时是分支自己的新状态）。

## 2. 自定（Jerry 没定过）

1. 用新调节项 `pairs=1` 开关，不改原 `tabletop~tubelet=pair` 的含义（旧数据集串、旧测试、旧缓存键都不变）；成对样本走新的数据集串和特征目录。
2. 被拒的行整行重抽（不是只重抽起点和时长）：每个可用窗口等概率。结果：正式抽样序列里分支行约占 28%（期望 0.279，正式 window_seed 下实测 0.293，换 5 个种子 0.274–0.282）。若改成“先等概率选轨迹、再在可用窗口里抽”，分支行会到 50%，但同一条分支的少数窗口被反复抽。
3. t0 > d 的分支窗口也保留（它们不是重复样本，规则 t0 + T > d 本身包括它们）。只要“真正同输入”的配对窗口要再加 t0 ≤ d，那是 TT7 `paired_window_starts` 的口径，本段没用它来限训练。
4. 起点范围沿用 v7 抽样器的 t0 ∈ 0…20（不是登记规格的 8…24）；以后换登记上下文抽样时同一个 `window_allowed` 照用。
5. 其他读训练编号的工具（σ_z 标定取样、参照预测器、动作检查等）把分支当普通训练轨迹，不做重复窗口过滤；σ_z 标定按 `train_id` 等距取，会有一半落在分支上。
6. pairs 不接扩训练集（DATA8K 8000 条）。

## 3. 实测（云端 CPU，Python 3.12、numpy 2.4.3、MuJoCo 4.1.0、torch 2.16 CPU）

- d 的分布 8–30（与 TT7 一致：87% 就在分叉拍）。d ≥ 28 的 15 条分支（例：训练第 248 条，底层 247）在 v7 抽样网格（t0 ≤ 20、T ≤ 8）上一个可用窗口都没有，等于没用上（反例图）。
- 抽样网格上可用的分支窗口：T = 1/2/4/8 各 9012 / 10331 / 13199 / 19497 个（母轨迹每个 T 各 33600 个）。按登记网格 t0 ∈ 8…24 算是 14756 / 16175 / 18693 / 22860（母轨迹各 27200）。
- 正式抽样序列（2000 次更新 × 4 行）：2346 行是分支（29.3%），覆盖 1066 条不同分支；全部满足 t0 + T > d。
- 反例：训练第 3 条（底层 2）的分支在 d 之后 8 tick 内物体都没动，只有推杆不同（TT7 已报的“42% 的分支 8 拍内推动了物体”问题，本段不改动作分布）。

图：`unified-plan/mujoco-tabletop/tt8/`（窗口规则图、统计图、母/分支并排帧与差图、动图、两个反例）。

## 4. 验证

- 新测试 `tests/test_tt8_tabletop_paired_dataset.py` 15 项：调节项解析和拒收；划分大小、`IdRanges`、`train_id`、`check_id`/`split_for`（含验证段母轨迹的分支、非 int 编号）；其他数据集不变；d 与动作逐 tick 直接比较一致，窗口规则与“动作前缀相同即重复”逐窗口一致；MuJoCo 状态在 tick d 开始前逐位相同、之后不同；不带 pairs 时两个抽样器与旧代码逐位相同（含生成器末状态）；带 pairs 时只出可用窗口、分支占比在 4σ 内等于可用窗口占比；假编码器编码母轨迹 5 和分支 1000005：特征前 d+1 帧逐位相同、第 d+1 帧不同，manifest 带 TT7 的 branch 记录，finalize 要 64 条（32 母 + 32 分支）。
- 改了两处旧断言：TT2 命令生成测试（主数据带 pairs=1、真值导出两行），S21a 覆盖表测试（pairs 和 family 一样是场景专属项）。
- 相关测试（沙盒 TT2–TT8、tabletop、v7 数据集/调节项/协议、runtime gates、二阶登记等 16 个文件）：367 过、1 跳过、1 失败（`test_scene_fixes` spring_chain，底座同样失败）。`test_delivery` 4 个失败要 CUDA 13.0（底座同样）。
- 故意改坏 15 处全抓到（`segments/TT8/mutate8.py`）。

## 5. 没做 / 下一步

- Codex TT7 的意见还没回（3060 队列），回来后核实、在本段修。
- 编码任务单（`task-sheets/2026-12-15_tabletop-encode_for-GPU.md`）没改，按新 `make_tabletop_jobs.py` 重出时主数据 3600 条，连留出族共 4400 条（原 2800 条），特征约 67 GB → 约 105 GB（按条数折算，估）。
- 训练、评测的沙盒任务行还没接（TT2 起就没有）。

## 6. TT8-fix1（2026-12-17，Codex TT8：2 P1、1 P2，全部属实，已改）

- **P1-1 规则改严：t0 + min(T, 3) > d。** 所有臂读同一行查询（轨迹, t0, T），但 DINO-WM、JEPA-WM 不看 T，固定读从 t0 起 4 帧、3 个动作（`runtime/ac_training.WM_CLIP_FRAMES`），V-JEPA 2-AC 固定读 9 帧。原规则 t0 + T > d 下，2346 个分支行里 421 个让这两个臂读到与母轨迹逐位相同的片段。改成按所有臂里最短的未来（3 tick，常数 `datasets.BRANCH_SHORTEST_FUTURE`，测试核它等于 WM 片段长度 − 1）判，每个臂读到的都不是重复。这是对 Jerry 卡 1“分支只取未来跨过分叉的窗口、所有臂同一份数据”的落实，不是新口径。
  - 代价（重算）：抽样网格上可用的分支窗口 T=1/2/4/8：9012 / 10331 / 11735 / 11735（原 9012/10331/13199/19497）；登记网格 14756 / 16175 / 17469 / 17469。正式序列分支行 2025/8000（25.3%，期望 24.2%），覆盖 937 条分支。d ≥ 23 的 196 条分支（12%）在 t0 ≤ 20 的网格上一行也用不上（原 15 条）。
- **P1-2**：主数据两段编号的真值导出写同一目录、同一个 summary.json，后写覆盖前写。`tabletop_generate.py` 加 `--summary`，任务单在多段时每段写 `summary_<起>-<止>.json`。
- **P2**：`DatasetSpec` 的分支缓存键加上 `tabletop.pair_table_token()`（占比、被丢处理、配对表、train 验收表），同一进程换表能看到。TT7 的 P1 一并修（见 TT7.md §7）。
- 测试：TT8 新增 3 项（臂的最短未来、换表后缓存、两段汇总不覆盖），编码测试加 WM 片段的检查；TT7 测试按新表和新窗口上界改。修 Codex 意见不做故意改坏（约定）；mutate8.py 的字符串已跟着改，另加一处“规则不看最短未来”。

## 7. TT8-fix2（2026-12-17，Codex TT8-fix1 复审：0 P1、1 P2、1 P3，属实已改）

- P2：表外现算的分支结果缓存键原来只有 (母轨迹, 被丢处理)，改分叉范围等生成条件后仍返回旧结果。键改为 (母轨迹, `pair_table_token()`)；测试：表外、同一模式、PAIR_FORK_MIN 改 16，训练第 273 条（底层 272）应从 attempt 2 变为 0。
- P3：`--summary` 在 Windows 上会放过 `C:escape.json`、`a.json:stream.json`。改为只收字母数字开头、只含 `. _ -` 的 `.json` 文件名，测试覆盖这两个例子和路径写法。
- 复审附注“最短未来只比常数”：编码测试加了经 `ac_training.load_clips` 实际读出的 WM 片段（4 帧）和 AC 片段（9 帧）检查。
- 改动小、按约定不再送审（复审已确认原五条修好）。

## 8. 并进 ENC21 集成分支（2026-12-17，分支 `integ/TT-ENC21`）

- TT4…TT8-fix2（f7b0903）合到 full-model 4e4b4f6（含 ENC21）；冲突：`variants.TABLETOP_KNOBS` 合成 (family, pairs, tubelet, encoder)，`encode_v7.finalize` 同时按 `trajectory_ids()` 列轨迹并保留 encoder 记录；MANIFEST/SOURCE_MAP 用 `tools/refresh_manifests.py` 重算。
- 并入 TT6-fix1（feadf84，后补并定稿 9715fa9；相机投影读推杆）。在集成树上重跑 `tabletop_accept.py --write`（与 feadf84 的表逐位相同）和 `tabletop_pairs.py --write`（PAIR_COVERAGE、BRANCH_RETRIES 不变）。
- 训练第 509、629 条（底层 508、628）的母轨迹 attempt 在 A/B 间不同，所以它们的分支也不同（d：508 为 20→11，628 为 15→14）。窗口统计重算：抽样网格可用分支窗口 T=1/2/4/8 为 9022 / 10341 / 11745 / 11745（B：9012/10331/11735/11735）；登记网格 14766 / 16185 / 17479 / 17479；正式序列分支行仍 2025/8000，覆盖 937 条；用不上的分支仍 196 条。
- 并入 TT5 定稿 35e3ba4（TT5-fix1：calibrate 先核整套缓存；冲突在 `workflow._calibrate_weights`，预登记 31(a)(iv) 不覆写检查和 TT5-fix1 的整套缓存核对都保留）。
- 新测试 `tests/test_integ_tabletop_vjepa21.py`：vjepa21 任务行（20/5/6 行、主数据串 `encoder=vjepa21,pairs=1,tubelet=pair`）、假编码器编母 5 和分支 1000005（manifest 同时有 ENC21 源码和 readout `pusher_camera`、branch 记录）、finalize 列出分支、缓存读取只认 2.1 权重的分支窗口。
- Jerry 2026-12-17 23:18 UTC 在 TT6 卡上选 A（相机投影），TT6 定稿头 2e246e6（TT6-fix2：比 feadf84 只多 TT6.md 措辞和测试），已并入；不再保留 B 的回退方案。

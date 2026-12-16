# PEXAM7：把窗口级的考卷答卷落成 Stage 1 判分工具的输入（只评测）

2026-12-16 · 考卷规格 §12（`unified-plan/physics-exam/2026-12-15_physics-exam-spec.md`）· 预登记 `unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md`
v1.1 §8.0、§8.3、§8.5，§7 补注二第 1、2、12 条、补注三第 17–19 条、补注四第 22–24 条 · 底座 PEXAM6 b2fe178 · 分支 `seg/PEXAM7-score-inputs`

不改训练、数据、模型，不改 PEXAM4、PEXAM6 的任何判定。`pexam3_validate.py dphys` 多存一个键 `first_diff`；`pexam4_tiers.py` 的报告多三个字段（`reps`、`answers_sha256`、`dphys_sha256`）。其余输出不变。

## 1. 位置

验卷（答卷、dphys、分档报告）→ **场景文件导出** → `windows/scene.npz`；模型交卷（另一段 EXAMANS）→ `windows/<臂>_seed<种子>.npz`；
任务表 → `<表>/expected.json`（每个臂在这张表要跑的场景）；
**落盘** `pexam7_inputs.py` → `reference.npz`、`<臂>_seed<种子>.npz`、`admitted.json`、`absolute.json`、`trend_counts.json` → 判分 `pexam6_judge.py`。

| 文件 | 内容 |
|---|---|
| `src/po_jepa/physics_exam_inputs.py` | 核心，纯 numpy |
| `tools/physics_exam_dwad/pexam7_inputs.py` | 命令行；两种输入文件的键、形状写在文件头 |
| `tools/physics_exam_dwad/pexam7_export_dwad.py` | 双井、平流扩散、波动：从验卷答卷、dphys、report4 导出场景文件 |
| `tools/physics_exam_dwad/check_export7.py` | 合成端到端核对：验卷答卷 → 场景文件 → 落盘，和手算一致 |
| `tests/test_pexam7_inputs.py`、`tools/physics_exam_dwad/mutate_pexam7.py` | 测试 29 项；故意改坏 28 处 |

## 2. 算什么（公式和出处）

1. **窗口误差**（规格 §4.1、§4.3，和 `pexam3_score.Answers` 同一条）：Q-main e_w = ‖R(ẑ(u)) − y(u)‖；Q-cf e_w = ‖(R(ẑ(u′)) − R(ẑ(u))) − (y(u′) − y(u))‖；
   分步 e_w = ‖R(ẑ_step(u)) − y(u)‖。模型交的是读卷器输出，误差只在这里算一处。
2. **逐轨迹和**：每个格子 `维度|读数|T|量` 交每条轨迹的误差和与窗口数；参照交感知底、不动（Q-cf 是“不看动作”）的误差和。
   维度分组照规格 §12.5：accuracy = fine_main，causal = fine_cf，temporal = stepwise（T ≥ 2，参照、θ_k、准入用 fine_main 的），
   spatial = coarse_main（和 native12_main，有才交）；mechanism 未验卷，没有格子。粗网格 Q-cf 不进任何维度，不交。
3. **过档**（规格 §12.2、§12.5）：每次抽样里 e* = (ē − ē_f)/(ē_s − ē_f)、D(j, p) = Σ d / Σ m、方向定律的 e*_j(p) 一起重算，
   θ_k = `physics_exam_tiers.tier_theta`；一格过第 k 档 ⇔ e* − θ_k 的单侧 95% 上界 ≤ 0（`cell_pass`）；一项的 p = 该档准入格子 p 的最大值。
   抽样 = 验卷的写法：按轨迹整群，`default_rng(20261215).integers(0, n, n)` 连抽 2000 次（和 `pexam3_score.boots` 逐次相同），写成逐轨迹计数；
   不是预登记 §2.2 的相对比较子流（判分线程 16:02 UTC 确认）。
4. **absolute.json**（补注二第 12 条、补注三第 17–19 条）：每条运行（含 1706、1707）、五个维度、三档都有条目 `p、n_cells、all_cells_pass`（与族无关）。
   `verdict` 只给原始种子：一张主表 =（臂，种子），列 = 这个臂在这张表**按任务清单要跑**的全部场景（`<表>/expected.json`，必需，训练前定死，
   不从收到的答卷反推），族 = 这张表这一档有准入格子的全部（维度，场景）项。答卷不在清单里报错。
   替补种子、清单里有场景没到答卷的（臂，种子）`verdict` 为 null：按版本、按位的族和发散占位由 PEXAM6 做。`admission_tiers.json` 给 PEXAM6 占位用。
5. **幅度箱**（预登记 §8.3、补注二第 1 条）：时长集合 = 细网格 Q-cf 每个量都中档准入的 T，少于 3 个不出；每个量把这些时长的全部登记窗口的
   m_w = ‖y_w(u′) − y_w(u)‖ 合起来定八分位边界（`numpy.quantile` 线性插值），值恰在边界上归上一箱；键 `trend|层|T|量`，形状 [轨迹数, 8]。
   支撑箱由 PEXAM6 定，这里不筛。
6. **分层**（只描述）：`all`；`from_start` = 两段逐 tick 执行动作在第 0 tick 就不同的窗口，全部窗口都如此时不另出；
   `nat1/2/3` = 自然运动幅度 ‖y_w(u) − y_s‖ 的三分位：每个量把用到的时长的全部登记窗口**合在一起**定一次边界（补注四第 22 条），
   恰在边界上归上一层。各层沿用 all 的箱边界。
7. **首次分叉时刻分布**（§8.3 分层诊断 (1)）：`trend_bins.json` 的 `first_difference`，每个时长上第一次不同的 tick 的窗口数、窗口内没有不同的窗口数。

8. **计数表** `trend_counts.json`（补注四第 24 条，与模型无关，读答卷之前就写）：每个量，层 × 八分位箱 × 时长的窗口数和不同轨迹数；
   各时长上 m_w 和自然运动幅度的 10/25/50/75/90% 分位数；支撑箱 `full_set`（每个时长箱内 ≥ 20 窗口、量程 ≥ 0.5）和 `stable`
   （再加补注二第 2 条的稳定性条件，用 PEXAM6 登记的逐场景抽样流 `scene_draws`，场景集合 = 这张表有场景文件的文件夹）。层 all 的 `stable` = 主分析的支撑箱。

## 3. 护栏

- `adm` 必须是布尔或 0/1，有 NaN 拒绝。
- 场景文件带 `theta_ci` 且 `--draws` 等于验卷报告的抽样次数时，重算的 θ_k 重采样 2.5、97.5 分位必须等于报告里的（能发现“总和不变的窗口错位”）；
  导出脚本要求 report4 里的 `answers_sha256`、`dphys_sha256` 等于当前文件。
- 输出目录里有源答卷已不在的 `<臂>_seed<种子>.npz`：报错；`--prune` 才删。

- 场景文件重算的 θ_k 必须等于验卷报告里的 θ_k（每个有准入的档，`check_theta`），否则拒绝。
- 模型答卷的 `answers_sha256`、`reader_sha256|<网格>|<量>` 必须等于场景文件的；窗口集合必须相同；有 NaN、inf 拒绝。
- `.real`（同一读卷器读模型所用缓存里的真实未来特征）的窗口误差要等于感知底：各时长 mean|e_real − e_floor| / mean e_floor 的最大值 ≤ `--real-tol`
  （默认 0.02，本段定的护栏值，不进任何判定）。某个时长感知底恰为 0：误差也为 0 记 0，否则记 inf。
- 某档准入的格子缺模型读数：报错，不记成“不能判”。

## 4. Codex 审核（PEXAM7，2026-12-16，结论“需修改”）和处理

| 意见 | 处理 |
|---|---|
| P1 PEXAM6 没按版本组族、没自查上游 verdict | 审的是旧底座；PEXAM6 b2fe178 已做，本分支已 rebase 到它上面 |
| P1 场景集合从收到的答卷反推，整场景缺卷时族变小 | `expected.json` 必需；清单里有场景没答卷就不出 verdict |
| P1 源答卷撤掉后旧输出还会被判分工具读到 | 报错，`--prune` 才删 |
| P2 `adm` 的 NaN 被当成准入 | 拒绝 |
| P2 感知底为 0 时 0/0 | 见 §3 |
| P2 report4 没绑定答卷文件；θ_k 只核全集 | sha256 绑定；θ_k 重采样区间交叉核对 |
| P2 nat 三分位逐时长分，各时长的层不是同一批窗口 | 补注四第 22 条：合起来分 |

修改后未复审。

## 5. 没做

- 补注四第 25 条（“全部窗口 + 有定律答卷的子集”两套窗口）：等 Jerry 在卡上定，现在场景文件只有一套窗口。

- 经典场景（单摆等）的场景文件导出：`pexam2_*` 不在这个底座上，PEXAM 链合并后照 `pexam7_export_dwad.py` 写一份（位置、速度两个量）。
- 双井的验卷脚本目前只收 DINOv2，V-JEPA 2.1 和逐轨迹参数数据上的验卷答卷还没有，所以没有真实数据走过这条链。
- `pexam3_validate.py dphys` 新加的 `first_diff` 只做了语法检查和合成核对，没在真实数据上重跑。

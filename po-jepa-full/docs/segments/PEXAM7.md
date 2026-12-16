# PEXAM7：把窗口级的考卷答卷落成 Stage 1 判分工具的输入（只评测）

2026-12-16 · 考卷规格 §12（`unified-plan/physics-exam/2026-12-15_physics-exam-spec.md`）· 预登记 `unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md`
v1.1 §8.0、§8.3、§8.5，§7 补注二第 1、12 条、补注三第 17–19 条 · 底座 PEXAM6 adf3d1d · 分支 `seg/PEXAM7-score-inputs`

不改训练、数据、模型，不改 PEXAM4、PEXAM6 的任何判定。`pexam3_validate.py dphys` 多存一个键 `first_diff`，其余输出不变。

## 1. 位置

验卷（答卷、dphys、分档报告）→ **场景文件导出** → `windows/scene.npz`；模型交卷（另一段 EXAMANS）→ `windows/<臂>_seed<种子>.npz`；
**落盘** `pexam7_inputs.py` → `reference.npz`、`<臂>_seed<种子>.npz`、`admitted.json`、`absolute.json` → 判分 `pexam6_judge.py`。

| 文件 | 内容 |
|---|---|
| `src/po_jepa/physics_exam_inputs.py` | 核心，纯 numpy |
| `tools/physics_exam_dwad/pexam7_inputs.py` | 命令行；两种输入文件的键、形状写在文件头 |
| `tools/physics_exam_dwad/pexam7_export_dwad.py` | 双井、平流扩散、波动：从验卷答卷、dphys、report4 导出场景文件 |
| `tools/physics_exam_dwad/check_export7.py` | 合成端到端核对：验卷答卷 → 场景文件 → 落盘，和手算一致 |
| `tests/test_pexam7_inputs.py`、`tools/physics_exam_dwad/mutate_pexam7.py` | 测试 24 项；故意改坏 20 处 |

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
   `verdict` 只给原始种子：一张主表 =（臂，种子），列 = 这个臂在这张表跑过的全部场景，族 = 这张表这一档有准入格子的全部（维度，场景）项。
   替补种子、缺场景的（臂，种子）`verdict` 为 null：按版本、按位的族由 PEXAM6 组。`admission_tiers.json` 给 PEXAM6 占位用。
5. **幅度箱**（预登记 §8.3、补注二第 1 条）：时长集合 = 细网格 Q-cf 每个量都中档准入的 T，少于 3 个不出；每个量把这些时长的全部登记窗口的
   m_w = ‖y_w(u′) − y_w(u)‖ 合起来定八分位边界（`numpy.quantile` 线性插值），值恰在边界上归上一箱；键 `trend|层|T|量`，形状 [轨迹数, 8]。
   支撑箱由 PEXAM6 定，这里不筛。
6. **分层**（只描述）：`all`；`from_start` = 两段逐 tick 执行动作在第 0 tick 就不同的窗口，全部窗口都如此时不另出；
   `nat1/2/3` = 自然运动幅度 ‖y_w(u) − y_s‖ 在**每个时长内**的三分位（本段自定的读法，已报预登记负责线程）。各层沿用 all 的箱边界。
7. **首次分叉时刻分布**（§8.3 分层诊断 (1)）：`trend_bins.json` 的 `first_difference`，每个时长上第一次不同的 tick 的窗口数、窗口内没有不同的窗口数。

## 3. 护栏

- 场景文件重算的 θ_k 必须等于验卷报告里的 θ_k（每个有准入的档，`check_theta`），否则拒绝。
- 模型答卷的 `answers_sha256`、`reader_sha256|<网格>|<量>` 必须等于场景文件的；窗口集合必须相同；有 NaN、inf 拒绝。
- `.real`（同一读卷器读模型所用缓存里的真实未来特征）的窗口误差要等于感知底：各时长 mean|e_real − e_floor| / mean e_floor 的最大值 ≤ `--real-tol`
  （默认 0.02，本段定的护栏值，不进任何判定）。
- 某档准入的格子缺模型读数：报错，不记成“不能判”。

## 4. 没做

- 经典场景（单摆等）的场景文件导出：`pexam2_*` 不在这个底座上，PEXAM 链合并后照 `pexam7_export_dwad.py` 写一份（位置、速度两个量）。
- 双井的验卷脚本目前只收 DINOv2，V-JEPA 2.1 和逐轨迹参数数据上的验卷答卷还没有，所以没有真实数据走过这条链。
- `pexam3_validate.py dphys` 新加的 `first_diff` 只做了语法检查和合成核对，没在真实数据上重跑。

# STAGE1：Stage 1 正式任务表（P5，2026-12-16，框架版，等前置就绪后定稿）

分支 `seg/STAGE1-formal-job-table`，基于 full-model 4686718。依据：方案 `unified-plan/stage-plan/2026-12-15_stage1-2-plan-and-compute-request.md` §2、§4（项目文件夹），
状态总览 12-16 的编码器口径（V-JEPA 2.1，按系统分 pair / 单帧复制）、dg 消融臂、考卷 §12。只生成命令和汇总，不改训练、评测代码。

## 1. 文件

- `tools/make_stage1_jobs.py`：五个阶段 `encode`、`train`、`heldout`、`space`、`exam`。必填 `--scale 1m|3m`、`--third bouncing_balls|push`；
  `--version full|min`（3 / 2 个种子）、`--arms` 选子集、`--draft`。
- `tools/summarize_stage1.py`：各结果根的主分数和滚动分数照 `summarize_ladder.root_summary`（同一套准入），再出 Stage 1 的配对差和 2×2 效应分解，只作描述。
- `tests/test_stage1_jobs.py`。

## 2. 口径（任务表写死，改要先改方案）

| 项 | 取值 | 依据 |
|---|---|---|
| 场景 | `double_well~encoder=vjepa21,prand=train`、`pendulum~encoder=vjepa21,prand=train,tubelet=pair`，加 `bouncing_balls~encoder=vjepa21,prand=train,tubelet=pair` 或 `push~encoder=vjepa21,policy=goal,prand=train` | 方案 §2；PRAND §3（双井 drive [1, 4] 取代 gain=4）；状态总览 12-16 10:55（pair / 单帧复制按系统分）；ENC21 线程给的 encoder 调节项和规范顺序 |
| 条数、步数 | 2000 条、20000 步、微批 32 | = 阶梯 `SCALE_TRAINING`，`summarize_ladder.LADDER_BUDGET` 准入 |
| 档位 | 1m、3m（方案推荐 3m） | 10m、30m 的学习率要不要除 3 没定，先不收 |
| 种子 | full 1703/1704/1705，min 1703/1704 | 方案 §2、§5 |
| 留出参数段 | 同名把 `prand=train` 换成 `prand=extrap`、`prand=combo`，只编码测试段，`run.py transfer` 评测 | 方案 §2；PRAND §1（同一编号配对） |
| 原生分辨率 | `resolution=192`（12×12）、`resolution=320`（20×20），`tools/space_eval.py` | 方案 §2；考卷 §11.8 |

## 3. 臂和结果根

| 臂 | 条件 | 结果根（`<--results>/<变体标签>`） | 场景 |
|---|---|---|---|
| A1 LF 全套 | po_jepa_full | `dyadic-invb-K16c-be-paint-s<档>-lf-sinvnyq`（`--structure lf --space-structure inv-nyq`） | 3 个 |
| A2 去掉一致性损失 | po_jepa_no_consistency | 同上 | 3 个 |
| A3 同预算 TF | matched_transformer | 同上（P4/P6 线程定：放进正式方法的根） | 3 个 |
| A4 TF 加同样的一致性损失 | transformer_consistency（同根一行 calibrate-addon） | 同上 | 3 个 |
| A5 TF 多分辨率臂 | matched_transformer + `--multires-jepa 1` | `...-s<档>-mr1`（MRES 只接现结构；读现结构的标定，另排一行现结构 calibrate） | 只 DW |
| A6 JEPA-WM 参数匹配版 | jepa_wm_small | 正式方法的根 | 3 个 |
| A7 LF + inv + dg | po_jepa_full | `...-s<档>-lf-sinvnyqdg` | 3 个 |

- 每个根每个场景一条 identity（第一个种子，只评测），做主分数的分母；`summarize_ladder` 核“变体和根目录名一致”，测试用 run.py 实际给的变体算标签核对。
- 每条 run.py 命令都把其余方法开关钉成默认值（`make_small_validation_jobs.METHOD_DEFAULT_FLAGS`），开关串和阶梯方法臂 `lf-sinvnyq`、`lf-sinvnyqdg`、多分辨率臂逐字相同（测试核）。
- A5 不进留出参数段：MRES 开关只收 run、resume、evaluate，run.py 拒绝 transfer；这条臂要回答的是 12×12 和滚动。
- A7 在 pair 场景上：dg 的局部探针只在 DW 单帧复制特征上量过，任务表里写了提示，开训前在 pair 特征上重跑 `tools/dg_position_probe.py`。
- 条数（full）：训练 (6 × 3 + 1) × 3 = 57 条，identity 7 条；比方案 §5 的 48 条多 A7 的 9 条。

## 4. 还没就绪的前置（`PENDING`）

不写 `--draft` 时，选中的行只要依赖下面任何一项就报错并列出原因；写 `--draft` 时这些行以 `# PENDING[...]` 开头（run_jobs.py 当注释）。

| 键 | 等什么 | 影响的行 |
|---|---|---|
| M1 | 动作机制 Go/No-go（预计 12-17 傍晚 UTC）；M1 进方法的话臂的定义要改 | 除编码外全部 |
| ENC21 | 线程“让正式管线支持 V-JEPA 2.1 编码”合入（encoder 调节项、2.1 原生分辨率编码） | 全部 |
| P4P6 | 线程“给 TF 和 JEPA-WM 对照接上规模档位”合入：A3、A4、A6、identity（run 和 transfer）在 lf / space-structure 根里放行，A4 的 calibrate-addon | A3、A4、A6、方法根和 dg 根的 identity |
| PEXAM | 考卷代码 PEXAM3/PEXAM4 合入 full-model | 考卷阶段 |
| PRAND-EXAM | 线程“让物理考卷支持逐轨迹参数数据”：prand 数据上的验卷和读逐轨迹参数 | 考卷阶段 |

测试 `test_ready_lines_pass_run_py_and_p4p6_lines_are_refused` 核两件事：不依赖 P4P6 的 run.py 行现在能过参数解析和放行检查（ENC21 合入前去掉 encoder 调节项再核），
依赖 P4P6 的行现在确实被 run.py 拒绝。P4/P6 合入后后一半会失败，提醒把 P4P6 从 `PENDING` 删掉。

## 5. 汇总（`summarize_stage1.py`，只作描述）

- 配对（同一场景、同一种子，主分数和滚动分数）：A1 − A3、A2 − A1、A4 − A3、A1 − A4、A1 − A5、A1 − A6、A7 − A1。
- 2×2：结构效应 = ((A1 − A4) + (A2 − A3)) / 2，损失效应 = ((A1 − A2) + (A4 − A3)) / 2，交互 = (A1 − A2) − (A4 − A3)。
- 跨根的一对要两个根的 identity 主分数窗口逐窗口相等，并过 `split_pair_problems`（预登记兼容，只许两根按设计不同的变体键不同；不同条件不核初值）。一边有、一边没有的配对写进 missing。
- 不判胜负、不套阶梯的 2 点线。正式判定是考卷 §12.5 分项主表和预登记的相对判法；Stage 1 的相对判法（方案 §2“配对 bootstrap，两种子同号”）还没有落成可计算的预登记，见 §7。

## 6. 验证

- `tests/test_stage1_jobs.py`：30 项通过，4 项跳过（ENC21 合入前 variants 不认 encoder，规范顺序对照跳过）。云端 CPU，Python 3.13、torch CPU。
- 故意改坏 14 处，13 处被抓到；漏的一处（`root_kind` 的认后缀顺序）是等价改动（两种后缀互不为结尾），不是漏洞。
- 没有 GPU、没有试跑。验证级别：实现完成 + CPU 验证。

## 7. 遗留

- 定稿：P4P6、ENC21 合入、M1 结论出来后去掉对应的 PENDING，补“规范顺序和 variants.format 相同”的测试（现在跳过）。
- 考卷阶段只列出要交的答卷，命令等 PEXAM、PRAND-EXAM。
- Stage 1 的相对判法（配对 bootstrap、两种子同号、哪些配对进主张）要在结果之前写成预登记；本段只出描述性的差。
- MANIFEST.json、SOURCE_MAP.json 没重算，合入时在原 Python 版本上重算（同 PRAND、TRN）。

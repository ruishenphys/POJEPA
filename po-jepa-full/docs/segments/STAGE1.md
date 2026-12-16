# STAGE1：Stage 1 正式任务表（P5，2026-12-16，框架版，等前置就绪后定稿）

分支 `seg/STAGE1-formal-job-table`，基于 full-model 4686718。依据：方案 `unified-plan/stage-plan/2026-12-15_stage1-2-plan-and-compute-request.md` §2、§4（项目文件夹），
状态总览 12-16 的编码器口径（V-JEPA 2.1，按系统分 pair / 单帧复制）、dg 消融臂、考卷 §12。只生成命令和汇总，不改训练、评测代码。

## 1. 文件

- `tools/make_stage1_jobs.py`：五个阶段 `encode`、`train`、`heldout`、`space`、`exam`。必填 `--scale 1m|3m`、`--third bouncing_balls|push`；
  `--version full|min`、`--arms` 选子集、`--draft`。完整版必填 `--third`；最小版不收 `--third`（给了就报错），默认臂 A1–A5，A6、A7 用 `--arms` 显式加时照建。
- `tools/summarize_stage1.py`：各结果根的主分数和滚动分数照 `summarize_ladder.root_summary`（同一套准入），再出 Stage 1 的配对差和 2×2 效应分解，只作描述。
- `tools/judge_stage1.py`：Stage 1 的相对判定，照预登记 `unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md` v1.0（项目文件夹，首版 12:01 UTC、12:14 UTC 冻结，都在任何 Stage 1 结果之前）。
- `tests/test_stage1_jobs.py`、`tests/test_judge_stage1.py`。

## 2. 口径（任务表写死，改要先改方案）

| 项 | 取值 | 依据 |
|---|---|---|
| 场景 | `double_well~encoder=vjepa21,prand=train`、`pendulum~encoder=vjepa21,prand=train,tubelet=pair`，加 `bouncing_balls~encoder=vjepa21,prand=train,tubelet=pair` 或 `push~encoder=vjepa21,policy=goal,prand=train` | 方案 §2；PRAND §3（双井 drive [1, 4] 取代 gain=4）；状态总览 12-16 10:55（pair / 单帧复制按系统分）；ENC21 线程给的 encoder 调节项和规范顺序 |
| 条数、步数 | 2000 条、20000 步、微批 32 | = 阶梯 `SCALE_TRAINING`，`summarize_ladder.LADDER_BUDGET` 准入 |
| 档位 | 1m、3m（方案推荐 3m） | 10m、30m 的学习率要不要除 3 没定，先不收 |
| 种子 | full、min 都是 1703/1704/1705 | 方案 §2；最小版 12:20 UTC 暂定改为三个种子（Jerry 12:00 授权，协调者 12:19 转达，Jerry 回来可以改） |
| 版本 | full：三个场景 × A1–A7（训练 57 条）；min：双井、单摆 × A1–A5（A1–A4 × 2 × 3 + A5 × 3 = 27 条） | 同上；判定预登记 v1.0 补注（12:23 UTC） |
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
- 不判胜负、不套阶梯的 2 点线。判定在 `judge_stage1.py`（下面 §5.1），考卷 §12.5 分项主表另出。

### 5.1 判定（`judge_stage1.py`，预登记 §2–§4）

    python tools/judge_stage1.py --results <正式方法根> --results <dg 根> --results <-mr1 根> --version full|min --output <目录>

- 版本（补注 12:23 UTC）：`min` 只取双井、单摆和 A1–A5，两个场景等权，抽样子流按这两个场景排序分配，写法 (i) 写“同向场景数 / 2”，标明不外推到非光滑动力学；`full` 要一个第三场景。完整版任务表的汇总段两份都出（`-judgement-min`、`-judgement-full`），补注 (4)：两份都报；跑了完整版时三场景那份是主结论，最小版那份加 `--supplement`，输出标“范围受限补充（仅双井、单摆）”，三场景没过时不能拿它写不加限定的主张；只跑最小版时它就是正式结论，不加标签。

- 准入同 `summarize_stage1`（再加两臂训练可比 `split_pair_problems`；三个场景缺一个就不出，不悄悄缩成两场景的表）；分数口径同 LSCORE / LROLL，另有 8×8 直接一列只给 dg 用。
- 重采样：每个场景取所有臂、种子、identity 都有的测试轨迹，`SeedSequence(20261215).spawn(场景数)`、场景按数据集名排序取子流，
  `rng.multinomial(n, 均匀, size=2000)`；同场景所有臂、种子、identity、列、比较共用一组计数。分数按窗口平均之比重算（= 把轨迹按计数复制后的 LSCORE，测试核过）。
- 胜出 ⇔ 每个种子全测试集 Δ > 0 且 p = #{Δ_b ≤ 0}/2000 过 Holm（α = 0.05，族 = 直接、滚动两列）；落后是镜像；其余分不出。
  判定只用单侧界（输出每列的 Holm 阈值）；双侧 95% 区间标“描述”。正式主张要种子 1703、1704、1705；别的组合照算，标“探索性”，功劳归属不归结构。
  判 A1 − A3、A1 − A6（两列），A1 − A5（只 DW、只滚动）；A7 − A1 按 dg 预登记（Δ8 ≥ +2.0 且 Δ16 ≥ −1.0，种子平均）；其余配对只描述。
- 2×2：σ_L、σ_0、λ_LF、λ_TF 各按 2.3 单独判，结构 / 损失主效应、交互只描述，每次抽样核两条恒等式；功劳归属 v1.0 定为 A（σ_L、σ_0 都过，p 取大），B、C 留作备查。
  “A4 被拖垮”（§4.3）：A4 对 A3 某列判落后，或 A4 训练发散（FAILED.json 写的是非有限值），这一列判据 A 不用，只写 σ_0 的结论；写法照 §4.3 的表出。
  A4 另报：calibrate-addon 的 `calibration-transformer_consistency.json`、每条 A4 训练 report.json 里的逐项梯度占比和损失占比中位数、过强标记、验证曲线、失败记录。两项合起来的梯度比读 TIERB 要加的 `share_combined`（updates、report.json 的 `median_share_combined`、标定输出），读不到写“未记录”。
- 写法规则：同向场景数、DW 在不在、是不是一个场景带动，|合并 Δ| < 2 点标出；只标不改判定。
- 输出 `stage1_judgement.json`、`STAGE1_JUDGEMENT.md`。

## 6. 验证

- `tests/test_stage1_jobs.py`：33 项通过，7 项跳过（ENC21 合入前 variants 不认 encoder，规范顺序对照和“每个要编码的数据集都合法”跳过）。云端 CPU，Python 3.13、torch CPU。
- ENC21 合并试验（12-16 15:00 UTC 后，本地，不进分支）：把本分支并到 ENC21 的 6c12fe4（bundle）上，跳过的 7 项全部通过（共 40 项）；完整版（弹球、推方块）和最小版要编码的 20 个数据集串都过 `variants.parse` / `validate`、都是规范写法；试着把 ENC21 从 PENDING 删掉后 40 项仍通过，编码阶段不写 `--draft` 就能出表。所以 ENC21 合入后的定稿只剩：变基、删 PENDING 的 ENC21 一项、改文档。
- 故意改坏 14 处，13 处被抓到；漏的一处（`root_kind` 的认后缀顺序）是等价改动（两种后缀互不为结尾），不是漏洞。
- `tests/test_judge_stage1.py`：47 项通过（合成评测行：抽样流、共享计数、加权分数 = 复制轨迹后的 LSCORE / LROLL、Holm、同号、落后镜像、
  A5 只 DW 只滚动、2×2 恒等式、交并检验、写法 C 等价、dg 两条线含等号、缺格子 / 缺整个场景 / 训练不可比 / identity 不等不出判定；v1.0 加的两种子探索性、单侧界和 Holm 阈值、A4 被拖垮（落后或发散）、§4.3 写法五种情形、A4 另报（含合梯度比的三个键）和读失败记录、最小版两场景五臂）。
- 判定工具故意改坏首版 17 处抓到 16 处，v1.0 补的 8 处、最小版和合梯度比的 4 处全抓到；漏的一处（A1 − A5 去掉“只 DW”）是等价改动：A5 只设计在 DW，共同场景本来就只有 DW。
- 考卷段：A5 只答分布内测试段，不答 extrap / combo（预登记 §3“A5 不进留出段”；原先误列，预登记线程指出后改正）。
- 没有 GPU、没有试跑。验证级别：实现完成 + CPU 验证。

## 7. 遗留

- 定稿：P4P6、ENC21 合入、M1 结论出来后去掉对应的 PENDING，补“规范顺序和 variants.format 相同”的测试（现在跳过）。
- 考卷阶段只列出要交的答卷，命令等 PEXAM、PRAND-EXAM。
- 预登记 §2.5 的另报（换步长、换网格、留出参数段用同一组抽样的区间）还没做。
- A4 两项合起来的梯度比 `share_combined` 由 TIERB（P4/P6）线程在推送前加；它合入后核一次键名。
- MANIFEST.json、SOURCE_MAP.json 没重算，合入时在原 Python 版本上重算（同 PRAND、TRN）。

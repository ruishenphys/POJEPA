# STAGE1：Stage 1 正式任务表（P5，2026-12-16，框架版，等前置就绪后定稿）

分支 `seg/STAGE1-formal-job-table`，基于 full-model 4d6b1e0（TIERB 即 P4/P6 已合入，含 A4 标定的修复 PR #87、#88；考卷验卷整串 PR #86；MANIFEST 补登记考卷文件 PR #89）。依据：方案 `unified-plan/stage-plan/2026-12-15_stage1-2-plan-and-compute-request.md` §2、§4，
判定预登记 `unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md`（v1.0 12:14 UTC 冻结；v1.1 §8 15:26 UTC 冻结；§7 补注 15:35、15:55、16:03–16:10、16:31 UTC；v1.2 的补注五、六和 §9，16:53–16:59 UTC；补注七第 30 条，17:22 UTC），都在项目文件夹，都早于任何 Stage 1 结果。
状态总览 12-16 的编码器口径（V-JEPA 2.1，按系统分 pair / 单帧复制）、dg 消融臂、考卷 §12。只生成命令、汇总和判定；训练、评测代码不改。
共用工具只动了一处：`summarize_v7.compatibility` 和 `summarize_ladder.split_pair_problems` 加了可选参数 `allowed_keys`，默认值下行为不变。

## 1. 文件

- `tools/make_stage1_jobs.py`：七个阶段 `encode`、`reference`、`train`、`collapse`、`heldout`、`space`、`exam`。必填 `--scale 1m|3m`；
  `--version full|min`、`--arms` 选子集、`--reserve 臂:场景:种子,...` 加替补运行、`--draft`。完整版必填 `--third bouncing_balls|push`；最小版不收 `--third`（给了就报错）。
- `tools/collapse_stage1.py`：参照表和它的闸门、每条运行的塌缩标记、替补种子计划、`r_col.json`、考卷前的闸门（§5.2）。
- `tools/judge_stage1.py`：Stage 1 帧表的相对判定（§5.1），读 `r_col.json` 出预登记 §8.2 的条件版和敏感性表。
- `tools/summarize_stage1.py`：各结果根的主分数和滚动分数照 `summarize_ladder.root_summary`，再出配对差和 2×2 效应分解，只作描述；替补种子不进配对。
- `tests/test_stage1_jobs.py`、`tests/test_collapse_stage1.py`、`tests/test_judge_stage1.py`。

## 2. 口径（任务表写死，改要先改方案）

| 项 | 取值 | 依据 |
|---|---|---|
| 场景 | `double_well~encoder=vjepa21,prand=train`、`pendulum~encoder=vjepa21,prand=train,tubelet=pair`，加 `bouncing_balls~encoder=vjepa21,prand=train,tubelet=pair` 或 `push~encoder=vjepa21,policy=goal,prand=train` | 方案 §2；PRAND §3；状态总览 12-16 10:55；ENC21 线程给的 encoder 调节项和规范顺序 |
| 条数、步数 | 2000 条、20000 步、微批 32 | = 阶梯 `SCALE_TRAINING`，`summarize_ladder.LADDER_BUDGET` 准入 |
| 档位 | 1m、3m（方案推荐 3m） | 10m、30m 的学习率要不要除 3 没定，先不收 |
| 种子 | 1703/1704/1705；替补 1706、1707（只给对照臂，见 §5.2） | 方案 §2；预登记 §8.2.2 |
| 版本 | full：三个场景 × A1–A7（训练 57 条）；min：双井、单摆 × A1–A4，加双井上的 A5、A6（8 × 3 + 3 + 3 = 30 条） | 最小版 12:20 UTC 暂定；A6 是 Jerry 12-16 15:13 UTC 定的（“三条都补”，新增算力已同意） |
| 留出参数段 | 同名把 `prand=train` 换成 `prand=extrap`、`prand=combo`，只编码测试段，`run.py transfer` 评测 | 方案 §2；PRAND §1 |
| 原生分辨率 | `resolution=192`（12×12）、`resolution=320`（20×20），`tools/space_eval.py` | 方案 §2；考卷 §11.8 |

## 3. 臂和结果根

| 臂 | 条件 | 结果根（`<--results>/<变体标签>`） | 场景 |
|---|---|---|---|
| A1 LF 全套 | po_jepa_full | `dyadic-invb-K16c-be-paint-s<档>-lf-sinvnyq` | 全部 |
| A2 去掉一致性损失 | po_jepa_no_consistency | 同上 | 全部 |
| A3 同预算 TF | matched_transformer | 同上 | 全部 |
| A4 TF 加同样的一致性损失 | transformer_consistency（每个场景一行 calibrate-addon，第一个场景后一行 check-addon） | 同上 | 全部 |
| A5 TF 多分辨率臂 | matched_transformer + `--multires-jepa 1` | `...-s<档>-mr1`（读现结构的标定，另排一行现结构 calibrate） | 只 DW |
| A6 JEPA-WM 参数匹配版 | jepa_wm_small | 正式方法的根 | full 全部；min 只 DW |
| A7 LF + inv + dg | po_jepa_full | `...-s<档>-lf-sinvnyqdg` | 全部（只 full） |

- 每个根每个场景一条 identity（第一个种子，只评测），做主分数的分母。
- 每条 run.py 命令都把其余方法开关钉成默认值，开关串和阶梯方法臂逐字相同（测试核）。
- A5 不进留出参数段（run.py 拒绝 transfer），考卷只答分布内测试段。
- A7 在 pair 场景上：dg 的局部探针只在 DW 单帧复制特征上量过，开训前在 pair 特征上重跑 `tools/dg_position_probe.py`。

## 4. 阶段顺序和还没就绪的前置

顺序：encode → reference → train → collapse → heldout、space → exam。两条顺序是预登记定的，任务表做成了闸门（§5.2）：
参照表先于任何训练结果回传并得到确认；每条运行的塌缩标记先于它的任何一张考卷答卷。

不写 `--draft` 时，选中的行只要依赖下面任何一项就报错并列出原因；写 `--draft` 时这些行以 `# PENDING[...]` 开头（run_jobs.py 当注释）。

ENC21 一项已去掉（12-16 17:55 UTC）：任务表叠在集成分支 4059405 上（ENC21 6d8a498、EXAMANS f879db7 之后），原来跳过的 8 项测试全部通过。encode、reference、train、heldout、space 五个阶段不写 `--draft` 已能出正式任务表；collapse 等 ACTRUN，exam 等 PEXAM、PEXAM8、PRAND-EXAM。

| 键 | 等什么 | 影响的行 |
|---|---|---|
| ACTRUN | `action_check.py run` 在七条臂真实结构上的适配和测试（线程“适配 Stage 1 动作检查工具”） | collapse 阶段每条运行的检查行 |
| MANIFEST | MANIFEST.json 覆盖全部结果相关源码（出任务表时按当前目录现查，不用手动去掉；4d6b1e0 上已满足） | 每个阶段第一行（钉源码） |
| PEXAM、PRAND-EXAM | 模型交卷（EXAMANS）、判分输入（PEXAM7）、相对判分（PEXAM6）合入；prand 数据上的验卷（答卷行读它的工作目录） | exam 阶段的答卷和判分行 |
| PEXAM8 | 双井在 V-JEPA 2.1 上的验卷合入，答卷行里的 `DW-EXAM-INPUTS` 换成显式的 `--answers`、`--reader` | exam 阶段双井的答卷行 |

M1 一项已去掉（12-16 17:05 UTC）：动作机制的教师闸门四个 T 都没过（预注册 v3 §3，`unified-plan/action-use/stage2/2026-12-16_stage2-teacher-gate-result.md`），M1 不进方法，臂的定义不变。那条线程给 Jerry 发了卡，他如果选另起预注册 v4，这一项要加回来。
P4P6 一项已去掉：测试 `test_every_run_py_line_passes_run_py` 核每一条 run.py 行（含 A3、A4 的 calibrate-addon / check-addon、A6、identity）都过 run.py 的参数解析和放行检查。
这条测试不执行命令。A4 的 calibrate-addon 在 8f5004d 的正式根上会被 `require_local_calibration` 拒绝（基础标定 time_weight = 0.0），TIERB 线程已修（PR #87、#88）；任务表要在 113439e 或更新的提交上跑。修复之后这一行本段没有实跑过。

## 5. 汇总和判定

`summarize_stage1.py`（只作描述）：配对 A1 − A3、A2 − A1、A4 − A3、A1 − A4、A1 − A5、A1 − A6、A7 − A1；2×2 的结构、损失、交互。跨根的一对要两个根的 identity 主分数逐窗口相等。不判胜负。

### 5.1 判定（`judge_stage1.py`，预登记 §2–§4、§8.2）

    python tools/judge_stage1.py --results <正式方法根> [--results <dg 根>] --results <-mr1 根> --version full|min [--third <第三个场景>] [--supplement] --r-col <塌缩表目录>/r_col.json --output <目录>

- 这一行在 collapse 阶段末尾（段 AJ），在塌缩表和它要的替补运行之后。跑了完整版时两份都出，最小版那份加 `--supplement`，标“范围受限补充（仅双井、单摆）”。
- 绑定场景（补注六第 29 条 (2)）：完整版必须给 `--third`，和结果根里读到的场景不一致就以退出码 1 停下、不写文件；最小版要双井、单摆齐全。
- 测试轨迹不取交集（补注六第 29 条 (1)）：场景的轨迹集合是各成员轨迹的并集，谁的轨迹不全谁就不进表，涉及它的比较缺分数、不出；identity 不全时这个根在这个场景的各臂都不进表。
- v1.0 的算法其余没动：`SeedSequence(20261215)` 按场景名排序分子流、2000 次重采样、同场景共用一组计数；胜出 ⇔ 三个种子 Δ 都 > 0 且单侧 p 过 Holm（α = 0.05，族 = 直接、滚动两列）。
  判 A1 − A3、A1 − A6（两列），A1 − A5（只 DW、只滚动）；A7 − A1 按 dg 预登记；2×2 的四个简单效应各自判，功劳归属用判据 A，A4 被拖垮时照 §4.3。
- 跨种子可比：种子同时改模型初值和训练查询序列，验证、测试窗口不随种子变，所以跨种子只许 `model_seed`、`query_sequence_sha256` 两个预登记键不同。
- 给了 `--r-col` 时加出（原始三个种子的那份照出，不删）：
  - 塌缩表、替补表，标注句“[臂] 在 [场景] 的 k / n 条运行动作通路塌缩”；没检查、r_col 没有定义的运行不算塌缩也不算未塌缩，不出标注，也不做条件版和敏感性表。
  - 条件版（标签“验证集筛选的未塌缩种子条件分析”）：对照臂取 1703..1707 里按顺序前三个未塌缩的种子，升序排成位置 1–3，和我们臂的 1703/1704/1705 按位置配对，抽样计数同原始版。
  - 敏感性表：塌缩的种子位置在这次比较的所有场景、两臂上一起去掉；剩两个种子标探索性，剩一个以下不出结论。
  - A5 闸门（§8.2.3）：A5 有塌缩或检查不全时写“没能排除”；肯定句要原始版和条件版都成立，并且要正式的三个种子。
  - 训练发散、没有选中检查点的运行（补注四第 20、21 条）：读 `r_col.json` 旁边的 `diverged.json`，状态“发散（塌缩状态不适用）”，各处照“未知”办，但不算检查不全；
    逐运行的表照列。这种运行没有分数，涉及它的比较照 v1.0 不出。
  - A4 训练发散（§4.3）只认塌缩表记的“训练发散”，不再按失败信息的字样认；只看这份分析用到的 A4 运行，原始版只看原始三个种子，替补的发散不进原始版（补注五第 26 条，16:59 UTC 更正）。没给 `--r-col` 时认不出，有失败的 A4 运行就在 problems 里写明。
  - 提前检查停止（ConsistencyTooWeak，补注五第 27 条 (b)）：读 `stopped_early.json`，各处照发散的运行办，标签单列，不算 A4 训练发散。
  - 功劳句：A3 或 A4 有塌缩时，哪一列条件版不成立，那一列的功劳句换成 §8.2.3 的写法（原句留在 `writing_v10`）；条件版成立指的是写作表第一行，也就是判据 A 通过且 A4 没有被拖后腿。另要 A1 对 A3 在这一列正式胜出，A3 有塌缩运行时条件版里也要胜出（补注六第 29 条 (6)，输出里的 `a1_a3_holds`）。
- 输出 `stage1_judgement.json`（考卷判分用 `--frame-judgement` 读它）、`STAGE1_JUDGEMENT.md`。

### 5.2 参照表、塌缩检查、替补种子、闸门（`collapse_stage1.py`）

- reference 阶段（只等 ENC21，不读任何 Stage 1 模型）：每个场景出验证窗口的真值（AT）、训练段状态读出探针（AP）、参照预测器的拟合（RF）和它们过同一套动作检查的读数（RA），最后一行（RS）出参照表 `stage1-s<档>-reference-shift/`。
  **回传**：RS 跑完就把整个 `stage1-s<档>-reference-shift/` 目录放进回传包，先于任何训练结果；预登记线程确认之前不看任何运行的 r_col。
  任一场景 `dmdS_r256` 或 `dmdS_r64` 的验证集 overall 小于 0.05，RS 在标准错误里打 ATTENTION：塌缩线 0.01 不动，由预登记线程写新一节、Jerry 定。
- collapse 阶段：
  - AG（第一行）：`--references <参照目录> --require-clear --scene …`，参照表缺场景、缺行、看不见动作的参照不恰好是 0、或有 dmdS 低于 0.05，都以退出码 1 停下。
  - AC：每条运行一行 `action_check.py run --split validation`，只用验证集 400 个窗口，读正式评测用的那个检查点，输出 `<根>/action-check/<场景>/seed<种子>/<条件>.json`，不覆盖。
  - AS：塌缩表。r_col = 验证集 overall 的 `relative_shift:swap`，塌缩 ⇔ r_col < 0.01（严格小于）。必须带 `--references`（同 AG 的闸门，不过就什么都不写、不打印 r_col）或 `--reference-correction-done <说明>`（只在新一节定了之后用，说明记进输出的 `reference_gate`）。
    输出每条运行的标记、替补计划、要回填给生成器的 `--reserve` 串、`r_col.json`（`{场景目录名: {臂: {种子: r_col 或 null}}}`，帧表判定和考卷判定读同一份）、
    `diverged.json`（`[[臂, 场景目录名, 种子], …]`，没有就是空表；r_col 是 null 且列在这里 = 训练发散，null 且不在 = 未知、要补算）。
  - 训练发散的运行（补注四第 20 条）：AC 那一行照跑，动作检查工具写一份状态文件（`status = "training_diverged"`，附失败记录摘要，格式和适配线程约定）。
    本工具只认这份状态文件，并核训练目录里确有 FAILED.json；记“发散（塌缩状态不适用）”，算已判，考卷前的闸门放行。只是没跑完的没有状态文件，照旧“未检查”，要续跑。
  - 失败分三类（补注五第 27 条，机械判定，动作检查工具判、本工具按失败记录摘要再核一遍）：(a) 发散 = `error_type` 是 ValueError、`error` 含 finite、`completed_updates` ≥ 1；(b) 提前检查停止 = ConsistencyTooWeak，状态文件 `status = "training_stopped_consistency_too_weak"`，不重跑，照发散的运行办，另写 `stopped_early.json`，并在标准错误里打 ATTENTION（要报预登记线程和 Jerry）；(c) 其余失败 = 没跑完，动作检查工具不写文件（退出码 3、4），这里是“未检查”，要重跑或续跑。
  - 替补规则（§8.2.2）：只给对照臂 A3–A6；原始三个种子里塌缩 1 或 2 条时按 1706、1707 的固定顺序补，凑满三条未塌缩或补完为止；三条全塌缩不补；有没检查的运行时这一格先不出计划。
    最小版替补上限 10 条，超了按 A3、A4、A5、A6 的优先顺序给，表里列出超出的部分，要 Jerry 定。
    原始运行里有训练发散的（对照臂，场景）不补替补、不出条件版。替补运行自己发散时也停，不再补下一条（补注五第 26 条）；发散的替补照样算进额度。
  - AJ：§5.1 的判定。
- 考卷清单（补注三第 19 条；PEXAM7 的必需输入）：train 阶段第一行 E0 `make_stage1_jobs.py --write-expected <results>/stage1-s<档>-exam --version … [--third …]`，
  在任何训练之前写 `<考卷根>/<ID|combo|extrap>/expected.json`（`{臂: [场景基本名]}`）：这个版本每个臂在每张表要跑的全部场景，只由版本和第三个场景决定，和 `--arms`、替补、结果无关；
  A5 只在 ID 表里。已有而内容不同就报错，不覆盖。测试核它和 exam 阶段要交的答卷是同一套。
- exam 阶段第一行 XG：`--require-complete`，任一条训练过的运行还没有塌缩标记就以退出码 1 停下，不出任何答卷。替补运行的答卷名是 `<臂>_seed1706.npz` 这一类（PEXAM6 线程定）。考卷对每张表测试段全部 200 条轨迹作答，及格线在其中 30 条上判（预登记 §9，Jerry 16:34 UTC 定）。

### 5.3 同一个判定里的运行必须出自同一份代码（预登记 v1.2 补注七第 30 条）

起因：谱求解后备文件不在源码清单里的评估（`unified-plan/stage-plan/2026-12-16_source-list-gap-evaluation.md`）核到，判定沿用的可比性检查
（`summarize_v7.compatibility`）总是允许两条运行的 `consumer_sha256` 和 `delivery_manifest_sha256` 不同。预登记线程 17:22 UTC 定为拒判。

- **结果相关源码 R**（`make_stage1_jobs.in_r`）：`src/po_jepa/`、`configs/` 下全部文件和 `run.py`。不含 `configs/calibration/`、`configs/coarse/`：
  那是 Stage 1 自己的标定命令写出来的文件，不在 MANIFEST 里（预登记线程 17:47 UTC 同意，改按“标定产物”管）。
  `configs/train/v4.yaml` 属于 R、照样钉住，但有理由不进 MANIFEST（`R_NOT_IN_MANIFEST`，理由见 ENC21.md §6）。
- **任务表**：encode 之外每个阶段（替补运行的任务表也是）第一行 `python tools/make_stage1_jobs.py --pin-sources <结果根>/stage1-s<档>-code`。
  第一次调用把工作目录里 R 的逐文件 sha256 写进 `sources.json`；之后每次比，不同就报错并列出文件。每次存一份 MANIFEST.json 的副本到
  `manifests/<sha256>.json`。R 里有文件不在 MANIFEST 或和它不一致就拒绝（第 30 条按 MANIFEST 逐文件比，MANIFEST 不全就比不到）。
  这个目录要随结果一起回传。
- **判定**（`judge_stage1.code_consistency`、`CodeCheck`，命令行 `--code <上面那个目录>`）：按 (b) 的顺序，读不到登记按不同处理；
  `consumer_sha256` 全相同；`delivery_manifest_sha256` 全相同，或逐文件比 MANIFEST 副本、差异全在 R 之外（列出）；另核测试评测登记的 `sources` 全相同。
  只核每个判定用到的运行（预登记线程 17:47 UTC）：原始版 = 这个版本原始种子的全部臂、identity、A4 标定（calibrate-addon 的 COMPLETE.json
  登记的 manifest_sha256）；未塌缩条件版 = 再加实际顶上去的替补运行。没被用到的替补运行代码不同只在 `code.unused_reserve_runs_differ` 里提示。
- **不一致时**：原始版的运行里有不一致，不写 `stage1_judgement.json`，只写 `stage1_code_mismatch.json` 和 `STAGE1_CODE_MISMATCH.md`，退出码 1
  （输出目录里上一次留下的旧判定不删，报错里点名）。条件版用到的替补运行不一致：替补运行整批不用，未塌缩条件版不出，原始版照出，问题栏写明。
  函数 `judge()` 不给 `code` 时照出，问题栏写“没有核，不能用于正式报告”。
- **还没登记摘要的评测输出**（`UNREGISTERED = ("动作检查",)`）：动作检查的状态文件不登记产出它的代码摘要，所以读了塌缩表时，
  `collapse.usable_for_formal_report` 记 False，问题栏写“代码不一致（这一类输出没有登记摘要）”，用到它的结论（塌缩标注、敏感性表、条件版、功劳句前提）
  不是正式判定。这是过渡写法（数还在输出里，没有删）：适配线程给状态文件加上摘要、这里接上核对后，把这一项从 `UNREGISTERED` 去掉。
- **没接的**：(c) 里的留出参数段、原生分辨率这两类这个工具不读；考卷答卷和判分输入归考卷判分。标定产物的新规则（预登记线程 17:47 UTC，
  待记进补注八：每条运行开训时登记读到的标定产物摘要，同臂同场景各种子读到的逐字节相同）要训练代码先登记，这里还没有可核的字段。
- **硬约束**（评估第 4 条）：`run.py` 的续训和 transfer 比整份预登记（含 MANIFEST 摘要），训练开跑后 MANIFEST 一变就拒绝旧训练。
  所以训练、留出段、原生分辨率三个阶段必须在同一个 MANIFEST 上跑，Stage 1 用到的段要在开跑前全部合入（状态总览 §3）。

## 6. 验证

- 云端 CPU，Python 3.13、torch CPU。三个测试文件：在集成分支 4059405 上：`test_stage1_jobs.py` 78 项通过（原来跳过的 8 项都跑了）；`test_collapse_stage1.py` 77 项通过；`test_judge_stage1.py` 87 项通过。
  共用可比性检查加了参数后，用到它的现有测试 71 项通过（`test_multires_arm.py` 里钉默认值的那一条随之改成 `((), ())`）。全量回归留到合入前跑一次。
- 任务表生成的每条 `action_check.py`、`reference_predictors.py` 行都用工具自己的参数解析核过（首版把 `--system` 等参数错给了 `reference_predictors.py action-check`，这条测试就是为它加的）。
- 故意改坏：任务表 14 处抓到 13 处（漏的是等价改动）；判定工具 v1.0 部分 29 处抓到 28 处（漏的是等价改动）；判定的塌缩部分 16 处，首轮漏一处（把没检查的运行也算进标注），补了断言后 16 处全抓到；训练发散的处理（塌缩表和判定两个工具）16 处全抓到；补注五、六的改动 16 处抓到 15 处，漏的一处是等价改动（identity 轨迹不全时即使不提前跳过，算分也会因窗口数不同而拒绝，结果相同）。；第 30 条的检查（判定 12 处、任务表 4 处）16 处，首轮漏一处（不核 MANIFEST 副本的内容和文件名是否对得上），补了断言后全抓到
- ENC21 合并试验（本地，不进分支，在 43e50a1 上做的）：并到 ENC21 的 6c12fe4 上，跳过的 7 项全部通过，20 个要编码的数据集串都合法。变基之后没有重做。
- `action_check.py run` 的 CPU 试跑（不是结果：随机初值的真实结构，3m 档，假编码器 40 条轨迹缓存，80 个验证窗口；工具本身没改）：
  A1、A2、A3、A6、A7 × 双井、单摆（pair）、推方块，加 A5 × 双井，16 例从 job.json 走到落盘。A4 三例停在“补跑标定文件不存在”，是试跑没造标定文件，A4 没有验到。弹球没跑。
  A5 随机初值时每个 T 的读数恰好是 0.0，原因没查，已告诉适配线程。
- 没有 GPU、没有试跑。参照阶段的数要 2.1 特征和 GPU，这里出不了。验证级别：实现完成 + CPU 验证；Codex 审核还没做（3060 上的审核要等“在 V-JEPA 2.1 上重验物理考卷”线程放行，12-16 17:13 UTC 起）。

## 7. 遗留

- 定稿：ENC21 合入、适配线程的测试通过后，去掉对应的 PENDING，变基，重做 ENC21 合并后的测试。
- 考卷阶段的答卷行已按 EXAMANS（f879db7a）的 `tools/exam_answer.py` 命令行写：每个（臂、场景、种子、表）一条，输出 `<考卷结果根>/<表>/<系统名>/windows/<臂>_seed<种子>.npz`，经典布局的场景（单摆、推方块、弹球）用 `--exam-dir <--exam-work>/<系统>-prand-<档>/vjepa21`，留出表加 `--exam-readers`（prand=train 那一档）；双井要显式的 `--answers`、`--reader`，等 PEXAM8，行里留了记号 `DW-EXAM-INPUTS[<档>]`，挂在待办 PEXAM8 上。判分行仍是占位。草稿任务单开头的待办说明已改成英文（任务单给外部机器，一律英文）。PEXAM6（头 b15a014）判分入口：`--r-col`、`--diverged`、`--stopped-early` 直接读塌缩表目录里的三份文件，`--frame-judgement` 读整帧判定，完整版必须给 `--scenes`（绑定场景基本名）；占位行已按这些参数写。PEXAM7（头 4890bcd0）落盘读训练前写的 `expected.json`，清单里的场景在那张表下要先有场景文件夹（含 windows/scene.npz）。
- 预登记 §2.5 的另报（换步长、换网格、留出参数段用同一组抽样的区间）还没做。
- `judge_stage1.py` 的命令行入口带 `--r-col` 没有单独的测试（函数层面测了）。
- MANIFEST.json、SOURCE_MAP.json 没重算，合入时在原 Python 版本上重算。

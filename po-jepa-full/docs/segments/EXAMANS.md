# EXAMANS：物理考卷的模型答卷（Stage 1 任务表的 EXAM-ANSWER）

分支 `seg/EXAMANS-model-answers`，基于 full-model 4d6b1e0（PEXAM 合入后）。不依赖还没合入的 PEXAM7、PEXAM8、ENC21、STAGE1：读卷器公式在这里独立实现，和验卷脚本用测试对公式。

这段代码会影响正式实验数值（Stage 1 物理考卷分数的全部模型侧输入），请按数学和实现正确性审。

## 做什么、不做什么

用训练好的模型（`run.py run` 的任务目录）在考卷登记窗口上出预测特征，过考卷验卷时拟合的主读卷器，写窗口级答卷文件。只评测：不训练、不用编码器、不判分。误差、参照答卷、三档判定、相对比较由 PEXAM7（判分输入）、PEXAM4、PEXAM6 读这份文件去算。

规格：项目文件夹 `unified-plan/physics-exam/2026-12-15_physics-exam-spec.md` §2、§4.3、§11.4、§11.8、§12.5、§13.2；预登记 `unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md` v1.1。

## 读数的定义

一个登记窗口 w =（测试轨迹 i，起点 tick s），T ∈ (1, 2, 4, 8) tick。z_s 是正式缓存第 s 帧的特征（16×16 token），u 是这条轨迹从 s 起的下达动作，u′ 是 donor 轨迹（`datasets.donor_id(i)`，同起点、同时长）的下达动作。Φ_T(z; u) = `model(z, u₁⊕u₂, T, 网格)`，u₁、u₂ 是 u 在 T/2 处切开再接上的两段（和整帧主分数的 direct、`d4.direct_prediction` 同一种调用）。

| 读数 | 公式 | 用在 |
|---|---|---|
| fine，轴 1 = 0 / 1 | R(Φ_T(z_s; u))、R(Φ_T(z_s; u′))，16×16 | 物理准确性（Q-main 用 0）；因果响应（Q-cf：1 − 0） |
| coarse，轴 1 = 0 / 1 | R_c(Φ_T(P z_s; u))、R_c(Φ_T(P z_s; u′))，模型在 8×8 上预测；P 是 2×2 块平均（`evaluation.spatial_view`），带 dg 的模型照 `evaluation.coarse_kwargs` 带块内一阶矩 | 空间泛化（粗网格） |
| stepwise | R(每步 1 tick 连推 T 次)，`evaluation.unit_rollout`，动作 u，16×16；T = 1 列等于 fine 的 0 | 时间泛化（分步） |
| real | 同一个读卷器读正式缓存的真实未来特征 z*_{s+T}（粗网格读 P z*） | PEXAM7 用来和验卷答卷的地板对账 |
| start | 同一个读卷器读起点 z_s（粗网格读 P z_s） | 描述用 |

读卷器（线性，权重 npz：`w` [d, o]、`mx` [d]、`my` [o]）：R(z) = (LN(z) 展平 − mx)·w + my，LN 是逐 token 无仿射 LayerNorm，eps = `state_readout.LN_EPS`。细网格读 256 个 token，粗网格读 64 个 token。和验卷脚本 `pexam2_validate.Linear`、`pexam3_validate.Linear` 同一条公式。

**窗口**（预登记 §7 补注四第 25 条，Jerry 2026-12-16 16:34 UTC 决策卡）：默认 `--windows all`，对测试数据集测试段登记的全部窗口出答卷（每条测试轨迹 × `datasets.test_start_ticks`；2000 条的数据集是 200 条 × 2 个起点 = 400 个窗口），胜负比较和时长趋势用它。验卷答卷的窗口（前 30 条轨迹，及格线和准入用）是其中一部分，`answers_rows[k]` 是验卷答卷第 k 个窗口在 `wins` 里的行号。条数不写死，都从数据集登记读。`--windows answers` 只出验卷答卷里的窗口。

模型预测里出现非有限数（发散的运行）时不写文件，直接报错退出；训练发散、没有选中检查点的运行，`v7jobs.load_for_evaluation` 读不到训练报告的 best 就报错，同样不出答卷（判分一侧记“不适用”）。

**没交的读数**：原生 12×12（验卷里没有原生网格的读卷器）、零动作 Q-free、长时程 T ∈ {16, 32}（规格 §11.8、§12.5：验卷过了才加入）。

## 文件

| 文件 | 内容 |
|---|---|
| `src/po_jepa/runtime/exam_answer.py`（新） | `Reader`、`exam_coarsen`、`registered_windows`、`rows_of`、`check_windows`、`check_answers_binding`、`table_of`、`check_arm`、`predictions`、`answer`、`resolve_classical`、`definitions` |
| `tools/exam_answer.py`（新） | 命令行入口 |
| `tests/test_examans_model_answers.py`（新） | 28 项 |

没有改任何已有文件（除 `MANIFEST.json`、`SOURCE_MAP.json` 的登记）。

## 用法

```
python tools/exam_answer.py --job <根>/<场景>/seed1703/po_jepa_full --arm A1 \
    --features ../features-v8/<场景>-2000 \
    --exam-dir <考卷工作目录>/pendulum-prand-train/vjepa21 \
    --output <考卷结果根>/ID/<场景>/windows/A1_seed1703.npz --device cuda:0
```

留出参数表（模型不变，测试数据集只把 prand 换成 combo / extrap；读卷器仍取 prand=train 那一档，规格 §13.2）：

```
python tools/exam_answer.py --job … --arm A1 --test-variant prand=extrap \
    --features ../features-v8/<场景~prand=extrap>-2000 \
    --exam-dir <考卷工作目录>/pendulum-prand-extrap/vjepa21 \
    --exam-readers <考卷工作目录>/pendulum-prand-train/vjepa21 \
    --output <考卷结果根>/extrap/<场景>/windows/A1_seed1703.npz --device cuda:0
```

考卷一侧的输入两种给法：

- `--exam-dir [--exam-readers]`：经典场景验卷的工作目录布局（`tools/physics_exam_classical/run_local.py`）。主读卷器取 `report/reader_choice.json` 的 `main`，粗网格是 `probes/coarse8_linear<n>.npz`；有 `<名>_vel.npz` 时量名是 `pos`、`vel`，没有时是 `y`。验卷答卷是 `answers/<main>_from_<main>[_reduced]_n<条数>.npz`，必须恰好一个。
- `--answers 文件 --reader "网格|量=文件"`（可重复）：逐个显式给，可覆盖 `--exam-dir` 找到的。双井链（`pexam3_validate.py`，读卷器文件名不同）用这种给法。

入口的核对：任务目录是 `run.py run` 的；数据集不带 horizon、时间或空间采样调节项；`--arm` 和任务目录的条件、结果根（method / mr / dg）对得上；`--test-variant` 只能是 `prand=combo` 或 `prand=extrap`，且训练数据集是 `prand=train`；输出路径是 `…/<表>/<场景>/windows/<臂>_seed<种子>.npz`，已存在就拒绝；验卷答卷的 `wins` 每行都是测试数据集登记的测试窗口且不重复；验卷答卷里有 `donors`、`prand`、`win_params` 时和测试数据集逐位核对；读卷器的输入维数 = token 数 × 特征宽度（第一次前向之前核）；缓存是测试数据集的完整正式编码；模型的载入、预登记和检查点核对走 `v7jobs.load_for_evaluation`（和 transfer、space_eval 同一个）。

## 答卷文件（npz，`po_jepa.exam_answer.v1`）

| 键 | 形状 | 含义 |
|---|---|---|
| `wins` | [W, 2] int64 | 轨迹号、起点 tick；`all` 时按轨迹号、起点升序，`answers` 时顺序同验卷答卷 |
| `answers_rows` | [W_a] int64 | 验卷答卷第 k 个窗口在 `wins` 里的行号 |
| `times` | [4] | 1, 2, 4, 8 |
| `<网格>\|<量>.pred` | [W, 2, 4, o] | 轴 1：0 = 原动作 u，1 = donor 动作 u′ |
| `<网格>\|<量>.real` | [W, 4, o] | 真实未来的读数 |
| `<网格>\|<量>.start` | [W, o] | 起点的读数 |
| `stepwise\|<量>.pred` | [W, 4, o] | 分步预测的读数（细网格读卷器） |
| `donors` | [W] | donor 轨迹号 |
| `identical_controls` | [W, 4] bool | 两段动作在 [s, s+T) 内完全相同（Q-cf 的 Δ 恒为 0 的窗口） |
| `answers_sha256`、`reader_sha256\|<网格>\|<量>` | 标量字符串 | 验卷答卷、读卷器权重文件的 SHA-256 |
| `evaluation_source_sha256` | JSON 字符串 | 评测侧源码 {相对路径: sha256}，范围是 `exam_answer.EVALUATION_SOURCES`（交卷脚本、本模块、evaluation、comparison、state_readout、v7jobs、data、cache、datasets） |
| `tool_sha256` | 字符串 | `tools/exam_answer.py` 的 sha256 |
| `train_delivery_manifest_sha256`、`train_consumer_sha256` | 字符串、JSON 字符串 | 任务目录预登记里的两项（没有就不写这个键） |
| `eval_delivery_manifest_sha256` | 字符串 | 交卷时当前代码树 `verify_bundle()` 的值（`load_for_evaluation` 算的） |
| `meta` | JSON 字符串 | 臂、条件、种子、任务目录、变体、表、数据集、选中的检查点、预登记摘要、缓存身份、读卷器路径、定义 |

网格是 `fine` 或 `coarse`。读数是 float64。

## 已知缺口（不在本段范围）

- 双井的 V-JEPA 2.1 读卷器和验卷答卷由 PEXAM8（`seg/PEXAM8-dwad-vjepa21`，未合入）出，文件名是 `probes/linear_fine_300app.npz`、`linear_coarse_300app.npz`（V8 不过时带 `nz`），主读卷器看 `report/report3_300app.json` 的 `V8.<grid>.main_reader`。这套布局 `--exam-dir` 不认，双井用 `--answers` 加 `--reader` 显式给。
- 任务表（`make_stage1_jobs.py`，未合入）里的 `EXAM-ANSWER` 占位行要换成上面的命令行：需要 `--arm`、`--features`、`--exam-dir`（留出表再加 `--exam-readers`、`--test-variant`）、`--output`。

## 验证

- `pytest tests/test_examans_model_answers.py`：28 项通过。覆盖：读卷器对独立 numpy 公式；粗化等于 `evaluation.spatial_view`；单窗口预测对手算（直接、粗网格、分步、donor 动作）；整表数组对手算；`identical_controls`；发散拒绝；各种入口拒绝；工具端到端（ID、combo 表，经典目录布局，全部窗口和只出验卷窗口两种、同一窗口数值逐位相同）；Stage 1 正式根（lf + inv-nyq，1m 档）里 A1、A2、A3、A4、A6 的真实结构和 dg 结构（A7 的粗网格一阶矩）。
- 故意改坏 15 处（读卷器公式、粗化、动作切点、u/u′ 对调、dg 一阶矩、分步、各列取数、表名、臂核对），只跑本测试文件，15 处都被抓到。脚本在审核包 `mutations.py`。

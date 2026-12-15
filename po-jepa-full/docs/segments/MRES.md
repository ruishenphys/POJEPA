# MRES 多分辨率对照臂：TF 和无一致性对照也在 8×8 上训练

2026-12-13 · 协调者按自动推进开的执行线程（CNORM 一致性审计的开关 4）· 基于 full-model 287589c（PR #62 合入后）· 分支 `seg/MRES-tf-multires-arm`

依据：`docs/segments/CNORM.md` §4（在 `seg/CNORM-consistency-switches`，PR #61）；Jerry 12-13 在卡片上选“池化真值监督”，两臂（TF、po_jepa_no_consistency）都加，档位先 1m、3m，场景 DW。要回答的问题：主结构在留出网格（12×12）和 rollout 上的优势，有多少只是因为训练时见过 8×8 粗网格。

## 1. 改了什么

开关 `run.py --multires-jepa {0,1}`（环境变量 `PO_JEPA_MULTIRES_JEPA`，默认 0）。打开后训练损失多一项：

L = L_JEPA^{16×16}(Φ(Z), Z*) + μ·L_JEPA^{8×8}(Φ(RZ), RZ*)，μ = 1。

- R 是主结构空间一致性里那同一个 16→8 平均池化（`apply_spatial_transfer`，2×2 块平均），作用在起点 Z 和真值 Z* 上；Z* 先 detach，和主项一样。L_JEPA 是同一个 LN-MAE（式 14，`jepa_distance`）。粗网格上的预测 Φ(RZ) 就是模型在 8×8 输入、`transfer.target` 网格上的前向，和主结构空间一致性分支里的粗预测逐位相同（测试核对）。
- 这是“池化真值监督”，不是自蒸馏：目标是 RZ*，不是 RΦ(Z)。μ 没有预热，从第 1 步起就是 1。
- 新代码：`losses.multires_prediction`、`losses.multires_jepa_loss`；`LossConfig.multires_weight`（默认 0.0，在 `OPTIONAL_PROTOCOL_LOSS_FIELDS` 里，旧的损失快照不受影响）。
- PO（po_jepa_no_consistency）：`training.add_multires` 在 `_forward_losses` 里加 `multires_jepa`、`weighted_multires`，`total` 加上加权项；画图部分的停梯度路径同样处理；每步 Φ 调用次数加 1。
- TF（matched_transformer）：`comparison` 里 TF 的一步在 μ > 0 时用 `training.multires_term` 算这一项，`total = 主项 + μ·项` 再反传，更新日志多 `multires_jepa`、`weighted_multires`、`total`；训练读出次数核验从 1 改成 2。μ = 0 时走原来的代码，一行不变。
- 记录：变体 dict 多 `multires_jepa: "1"`，进 job.json、预登记；`load_protocol` 把它并成 `loss.multires_weight = 1.0`；损失快照只在 μ > 0 时写这个字段，PO 检查点跨 μ 续训会被拒。
- 范围：只接规模档位（`--scale`）；条件只收 `po_jepa_no_consistency`、`matched_transformer`，run 另收不训练的 `identity`（主分数的分母，要和同根训练变体一致）；`po_jepa_full` 拒绝（它已经有自己的空间一致性）。只接现结构（`--structure be`）：LF 整体流结构（lf、lf-drive）拒绝，因为臂要和同档阶梯配对，阶梯跑的是现结构（2026-12-14 并入 c67d03b 时加）。命令只收 run、resume、evaluate；calibrate、calibrate-addon、equal-step、painter_only 拒绝（run.py 和子进程里 `checks.require_multires_allowed` 两处）。残留 `PO_JEPA_MULTIRES_JEPA` 而命令没写 `--multires-jepa` 时拒绝。`plan_v7._job_env` 按 job.json 设回开关。
- 标定：不重标，读同档阶梯那份标定文件（只加一项损失）。
- 命名：结果根和主分数标签接 `-mr1`，v7 汇总分组接 `~mr1`，都放在最后。

## 2. 汇总怎么配对

- `summarize_v7.py --results <-mr1 根> --baseline-results <同档阶梯根>`：在 summary 里多一节 `multires_arm`，配对 主结构 − TF-mr1、主结构 − 无一致性-mr1、TF-mr1 − TF、无一致性-mr1 − 无一致性；每对按种子给差值，分网格 16/12/8（12×12 是留出网格）和 rollout 分。同条件的跨组配对要求两边初始权重 SHA 相同，否则标不兼容。预登记比较只放行 `multires_jepa` 这一个键的差别。
- `summarize_ladder.py --results <阶梯根> --results <-mr1 根>`：两个根的主分数照旧各算各的；多一节 `arm_comparisons`（只作描述），要求同档阶梯根在场、两根的 identity 主分数窗口一致、同条件两边初始权重 SHA 相同，任何一条不满足就记进 problems，不出这一对。
- 臂有、对面没有（例如 3m 阶梯没有无一致性对照）时，两个汇总都在 problems 里写“缺 …，… 不出”，不悄悄少一对；其余几对照出。
- 没有 -mr1 任务时两个汇总的输出和以前一样（不多键）。

## 3. 任务表

`python tools/make_small_validation_jobs.py --stage scale-multires --scales 1m,3m --scenes double_well > jobs-scale-multires.txt`：每档 `S<档>-MR` 3 条 run（TF、无一致性、identity），`S<档>-MRE` 2 条汇总；两档共 10 条 python 命令。每条 run 和同档阶梯那条逐字相同，只在 `--scale <档>` 后面加 `--multires-jepa 1`，结果根换成 `…-s<档>-mr1`（测试逐条核对）。不排标定和检查。3m 档阶梯原来没有无一致性对照；它的基线由 scale-painter-only 那一段的任务补，这里不重复排，免得两段写同一个结果目录。注释英文（给机哥）。

## 4. 可以推翻的选择

1. μ = 1、不预热（CNORM §4 原文）。
2. 两臂都加；full 不加。
3. 不重新标定。

## 5. 验证（CPU）

- `tests/test_multires_arm.py` 26 个：R 等于 2×2 块平均；这一项等于独立写的 LN-MAE（TF、PO）；PO 粗预测和空间一致性分支逐位相同；池化真值 ≠ 自蒸馏；TF、PO 一步训练的 total、梯度、日志、读出次数和手算一致；μ = 0 是原来那一步；μ 线性；停梯度路径；快照规则和跨 μ 续训拒绝；变体、协议、预登记、条件放行；三个汇总标签一致；`_job_env` 设回；两个汇总的跨根配对和各种拒绝；run.py 参数和污染环境；任务表和阶梯行逐字对照；阶梯缺无一致性对照时报缺；DROID 不受影响。
- 和底座 287589c 跨树对照（不设环境变量）：TF、无一致性、主结构三步训练的损失、读出、参数、Adam 状态、损失快照、1m 协议、变体、标定文件名、去掉源码摘要后的预登记、各条件初始权重，全部逐位相同。
- 故意改坏 15 处，只跑本测试文件，15/15 被抓住（后来补的“报缺”另改坏 2 处，2/2 被抓住）。

没有在 GPU 上跑过。

## 6. Codex MRES1（2026-12-14，需修改：3 个 P2、1 个 P3，全部属实，已改）

- P2-1：`summarize_v7` 同条件配对两边初值摘要都缺时曾当成相同。现在要两边都有且相同；缺就判 unverified、不进平均。
- P2-2：`summarize_ladder` 跨根配对没核训练预登记。现在复用 SPLIT 的 `split_pair_problems`（加 `allowed_variant_keys`、`check_init`）：只许 `multires_jepa` 这一个变体键不同，另核冻结缓存、查询列表、窗口集合、逐窗口 manifest；同条件另核初值。核不过只不出这一对的差值和胜负。
- P2-3：`summarize_v7` 曾按整组选阶梯，`--results` 里一个只有部分条件的阶梯组会遮住 `--baseline-results`。现在按条件合并两边候选，同一任务目录只算一次；同一条件有两份不同任务时报歧义、这个条件不出。
- P3：run.py 外层没拦 LF 结构。现在外层和 `checks.v7_variant` 一样拒绝 `--structure lf/lf-drive`；另按 Codex 的判断，臂也拒绝和 CNORM 的均衡分母（balanced）、补空间特征值 unit 同开（臂和阶梯只差 μ）。
- Codex 本机没有 torch、pytest（Python 3.15），新测试、逐位对照和梯度数值没在它那里跑过；这些在云端跑过（§5）。

# STAB 最小稳定化：F 的谱范数上限（阻尼下限只留开关）

2026-11-30 · Jerry 定主结构 K16c，加“最小稳定化（F 谱归一化 + 阻尼下限，新口径）”，初始化仍是 dyadic-xavier · 开工时 full-model 是 ada58d0 · 分支 `seg/STAB-spectral-cap`

这份文件是本段的说明和验收单，审核 agent 按 §6 逐条核对。排查全文和“查过但没改”的风险清单在项目文件 `stabilization/2026-11-30_stabilization-plan-and-risk-audit.md`。

## 1. 目标与范围

C-3 里 K16c × `po_jepa_full` 在 double_well（约 3,180 步）、van_der_pol（约 5,880 步）发散，换回 Xavier 的 `P_out` 后仍发散（G15）。在回传的检查点上实测：token 空间右端项 F 里读状态的几个线性映射的谱范数一路变大（`token_v` 的 Xavier 初始值就是 1.91；残差 MLP 两层的乘积训练中到 2.3–14），一次 Φ 对输入的放大倍数从约 1 升到 1.7–5，一致性损失里的多段复合把它逐段相乘，梯度随之失控。

本段做的事：

1. 给 F 里读状态的五个线性映射加**谱范数上限**（超过才缩，不超过不动），默认关。
2. 阻尼下限 γ = γ_min + softplus(raw) 只做成默认关的开关（Jerry 的决定里列了它；实测和分析都不支持默认打开，见 §4.3）。
3. 变体记录（环境变量、`run.py` 参数、标定文件名、`job.json`、预登记、检查点）、验证点上的只读观测 `stability.json`、补训任务表 `--stage c3-stab`。

不做：动作驱动 B(X)a、谱系数 A(λ, g)、`P_in`/`P_out`、图谱的任何约束（实测它们不是放大的来源，见 §4.2）；默认变体的任何数值或格式；Transformer、AC、DROID；评测口径。

## 2. 定义（开工时写定）

| 项 | 定义 |
|---|---|
| 被限的映射 | `dynamics.STABILIZED_MAPS`：`token_q`、`token_k`（128→32，输入是 `[Y, X]`）、`token_v`（64→64，输入是 Y）、`token_residual_net.0` 的前 128 列（输入里 `[Y, X]` 那一块）、`token_residual_net.2`（64→64）。残差 MLP 第一层读动作的列、两层的偏置不限 |
| 缩放 | W̄ = W · c / max(σ_max(W), c)。σ_max ≤ c 时比例恰好是 1.0（前向逐位不变）；σ_max > c 时 σ_max(W̄) = c |
| σ_max 的算法 | 每次 `prepare_context`（即每次 Φ）精确算一次，没有幂迭代缓存、没有 buffer、不用随机数：五个矩阵补零成 `[5, 64, 128]` 一叠，搬到 CPU 用 float64 对 Gram 矩阵 `W Wᵀ` 做 `eigh` 取主左奇异向量 u，v = Wᵀu 归一化；u、v 不带梯度，σ = uᵀ W v 在参数所在设备上用 float64 带梯度重算（dσ = uᵀ dW v，是 σ_max 在单重时的精确梯度） |
| 梯度 | 经 W̄ 传回 W，也经 σ 传回（缩放后沿主奇异方向的梯度分量被抵掉，优化器不能再靠放大该方向来增大 σ(W̄)）。参数本身不被投影，W 的 σ_max 可以继续大于 c，只是前向里用的是 W̄ |
| 一次 Φ 内 | W̄ 在 `prepare_context` 里算一次，放进 `DynamicsContext.stabilized`，积分的每一步共用；`select_context`（批内选行）原样传递 |
| 界 | 注意力权重冻结时，F 对 (Y, X) 的 Lipschitz 常数 ≤ c + 1.1·c·c（值映射一项 c；残差 MLP 两层 c·c，SiLU 的 Lipschitz 常数取上界 `SILU_LIPSCHITZ = 1.1`）。只约束 F 这一项放大来源，不是论文 Lipschitz 假设在 Z 空间成立的证明。没被约束的：注意力权重对状态的依赖（top-r 选择在排序边界上不连续）；A(λ, g) 和 B(X)a 经起点上下文 g、X 对输入的依赖；原始特征到图谱 (Ψ, λ) 的敏感度（停梯度不消除前向的敏感度）；`P_in`/`P_out` |
| 阻尼下限 | `damping_floor = γ_min > 0` 时 γ = γ_min + softplus(raw)（默认 0 = 原式） |
| 取值 | `PO_JEPA_SPECTRAL_CAP` ∈ {none, 0.5, 1, 2}，`PO_JEPA_DAMPING_FLOOR` ∈ {0, 0.02, 0.05, 0.1}；`run.py --spectral-cap / --damping-floor`。只接 token 模式（v7 协议） |
| 默认 | 两项都关：没有新参数、新 buffer、新随机数，前向、梯度、检查点键、`job.json`、预登记、标定文件名逐位或逐键不变 |
| 变体记录 | 非默认时变体 dict 多 `spectral_cap` / `damping_floor`（字符串）；标定文件名在空间部分后面接 `~sn<c>`、`~gf<γ_min>`（如 `double_well-2000-u10000~dyadic~K16c~sn1.yaml`），所以要重新标定 λ；检查点的 `model_config.dynamics` 多这两个键（默认 0 时不写），稳定化与不稳定化的检查点互相读不进来 |
| 观测 | 稳定化打开时，每个验证点写 `validations/<步>/stability.json`（`stability_snapshot_v1`）：五个映射原来的 σ、缩放比例、缩放后独立重算的谱范数、冻结注意力的界；不限的 `p_in`、`p_out`、`token_b_net.0/.2` 的谱范数；第一条验证轨迹起点 0、时长 1/2/4/8 上的 γ 最小/中位/最大、\|ω\| 最大、每个时长的 Φ 放大倍数（中心差分 + 8 次幂迭代，独立的 CPU 随机数生成器）。只读，不参与选点；观测出错只记 `error`，训练照常 |

## 3. 改动

| 位置 | 改动 |
|---|---|
| `src/po_jepa/dynamics.py` | `DynamicsConfig.spectral_cap / damping_floor`（必须是 float、有限、≥ 0；上限只接 token 模式）；`StabilizedWeights`、`STABILIZED_MAPS`、`SILU_LIPSCHITZ`；`stabilized_maps()`、`stabilized_weights()`；`DynamicsContext.stabilized`（上限打开时必须有、关闭时必须是 None）；`_token_nonlinear` 在有 `stabilized` 时用 `functional.linear` 走 W̄（偏置、动作列用原参数）；`_free_from_features` 加阻尼下限 |
| `src/po_jepa/runtime/checks.py` | 两个环境变量和取值表；`v7_variant()` 校验并只在非默认时加键；`variant_suffix()` 接 `stabilization_suffix()`；`load_protocol()` 把两项并进 `model.dynamics` |
| `src/po_jepa/runtime/training.py` | `_model_config`：默认的 0 不进检查点快照 |
| `src/po_jepa/runtime/comparison.py` | `stabilization_on`、`power_gain`、`stability_snapshot`；`_selection` 在稳定化打开时写 `stability.json` 并核对参数和梯度没被观测改动 |
| `run.py` | `--spectral-cap`、`--damping-floor`（和已设的环境变量不同时报错） |
| `tools/plan_v7.py` | `_job_env` 按 `job.json` 的变体还原两个环境变量（各评测工具都经这个函数） |
| `tools/summarize_v7.py`、`tools/summarize_small_validation.py` | 分组后缀和标签接 `~sn..~gf..` / `-sn..-gf..` |
| `tools/make_small_validation_jobs.py` | 新阶段 `c3-stab`（K16c × dyadic-xavier × 上限 c；`--spectral-cap --damping-floor --scenes --conditions --seeds`）；结果根 `results-small-validation/c3/dyadic-xavier-K16c-sn<c>[-gf<γ_min>]`；`--reuse-calibration` 出加种子的第二份任务文件（不排标定和检查，写进同一个结果根） |
| `tools/parallel_test_report.py` | 新，只读、只用标准库：一卡多条的测速副本和原训练比第 200、500 步是否逐位相同、每步耗时是原来的几倍，给出 `RESULT: PARALLEL OK / ONE JOB PER CARD`（G17 第 0 步） |
| `GPU_TASKS.md` | G17（§8k）：并行测速、补训、加种子和上限 0.5 备用组、回传 |
| 测试 | 新 `tests/test_stab_spectral_cap.py` 39 个、`tests/test_parallel_test_report.py` 5 个；`tests/test_dynamics.py` 两处结构断言补新字段 |

## 4. 取舍（审核时请判断）

1. **上限（clip）而不是归一化到恰好 c**：σ ≤ c 的矩阵完全不动，不强迫小矩阵放大；c = 1 时初始化里只有本来就超过 1 的映射被缩（Xavier 的 `token_v`、`token_q`、`token_k`、MLP 第一层约 1.9→1）。输出头 `token_residual_net.2` 初始约 0.016，不受影响。
2. **只限 F 的五个映射**：在发散前后的检查点上事后加上限再测一次 Φ 的放大倍数：van_der_pol full 3.0→1.62、no_cons 5.1→1.99，double_well full 1.7→1.05、no_cons 4.2→1.30。把 B 置零后数值不变；剩下的放大约三分之一到一半来自 A(λ, g) 经全局特征 g 对输入的依赖。A 是模型的谱结构本体，限它等于改主方法，所以不动，只在 `stability.json` 里观测。q、k 也要限：只限 V 和 MLP 时 van_der_pol 仍约 2.3。
3. **阻尼下限默认不加**：残差读出下“保持不动”对应 γ ≈ 0，小的下限（0.02–0.1）挡不住 F 的放大，大的下限会改物理（所有模态被强制衰减）。开关留着，Jerry 要加时一条参数即可。
4. **不能从结构上保证不发散**：上限只把 F 的状态增益压到常数，Φ 的放大倍数仍可大于 1（上面的 1.6–2.0）。是否还发散由补训回答；`stability.json` 和逐步梯度记录用来在发散前看到苗头。
5. **每次 Φ 精确重算 σ**（约 1–2 ms，一次设备→CPU 搬运）而不用带 buffer 的幂迭代：`_check_model_state` 不许加 buffer，续训也不用存额外状态；精确值使“σ ≤ c 时逐位不变”成立。
6. **梯度不逐位等于不加上限的模型**（即使上限不起作用）：W̄ 在积分各步共用同一个张量，autograd 累加顺序不同，差在 1e-6 相对量级；前向逐位相同。
7. **两项都进标定文件名**：都改前向，λ 要在同一变体下重新标定。

## 5. 对其他部分的影响

- 源码身份（`consumer_sources`）含 `dynamics.py`、`comparison.py`、`checks.py`、`training.py`：合入后预登记的源码摘要变了，评测合入前训练的结果要加 `--cross-version`；合入前开训的基线和合入后的模型不属于同一份源码。
- 正式训练任务表 `tools/make_v8_jobs.py` 不带任何变体参数（切分、K16c、初始化、稳定化都没有），DROID 的 `droid/conditions.py` 也只读默认配置；`fixed_fourier` 在补空间（complement = shared）下建不出来。这三件不在本段范围，已另报。

## 6. 验收单（审核 agent 逐条核）

1. 被限的是否正好是 §2 的五个映射；`[Y, X]` 两块输入是否都盖住（`token_q`、`token_k`、MLP 第一层前 128 列）；动作列、偏置、`token_b_net`、`gamma_head`/`omega_head`、`p_in`/`p_out` 是否确实没被动。
2. W̄ = W·c/max(σ, c) 是否精确：σ 与独立的 `svdvals` 一致；σ ≤ c 时前向逐位不变；零矩阵不出 NaN；`eigh` 取主向量在重奇异值、接近重的情况下对 σ 的值是否仍然正确。
3. 梯度：经 σ 的梯度是否等于 `matrix_norm(W, 2)` 的 autograd 梯度；一次训练步是否五个映射的参数都更新。
4. 默认关闭时：前向、梯度、随机数消耗、参数名、检查点键、`job.json`、预登记、标定文件名是否与 ada58d0 逐位或逐键相同。
5. 变体管线：环境变量 → `v7_variant` → `load_protocol` → 模型配置 → 检查点快照；标定文件名后缀在 `checks`、`summarize_v7`、`summarize_small_validation` 三处是否同一写法；`_job_env` 还原后评测建出的模型是否带同样的上限；稳定化与不稳定化的检查点是否互相读不进来。
6. `stability_snapshot` 是否只读（参数、梯度、训练/评估模式、全局随机数、选点结果都不变），出错是否只记录不抛；`power_gain` 在已知线性映射上是否给出正确的主奇异值量级。
7. 续训（`resume`）：`validations/<步>/` 整目录复制是否带上 `stability.json`，续训后的模型是否仍带上限。
8. `c3-stab` 任务表：每条命令是否都带全四个结构参数和 `--spectral-cap`（以及非零时的 `--damping-floor`）；结果根、标定文件名是否和不稳定化的 `dyadic-xavier-K16c` 分开；只有 `po_jepa_full` 时不排 D2；`--reuse-calibration` 的第二份任务文件除汇总外和第一份没有重复的输出。`GPU_TASKS.md` §8k 的命令是否能照抄执行；`parallel_test_report.py` 的判定（逐位相同、耗时不超过 2 倍）有没有漏洞。
9. Lipschitz 说法（§2“界”）是否准确，有没有说过头。

## 7. 验证记录

级别 CPU（没有 GPU 试跑）。新测试 39 + 5 个；故意改坏 15 处（缩放公式、漏某个映射、σ 不带梯度、动作列被缩、阻尼下限符号等）全部被 `tests/test_stab_spectral_cap.py` 抓到；CPU 上用假特征把 `calibrate → run → 评测` 走通，`stability.json` 在三个验证点都写出。全量回归结果见提交说明和交接。

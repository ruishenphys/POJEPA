# SPLIT 一致性拆分对照：规模档位下放开只开时间项、只开空间项

2026-12-13 · 协调者按自动推进开的执行线程（Jerry 看完一致性审查后说“已经找到问题就直接改”）· 基于 `seg/LRDIV-lr-divisor` a06c444（PR #59）· 分支 `seg/SPLIT-time-space-scale-arms`

依据：一致性审查 `unified-plan/consistency-audit/2026-12-13_consistency-method-audit.md`（项目文件夹）§3.2、§5 第 5 项。1m 档 DW 上无一致性对照比 po_jepa_full 高 2.44 点，要拆开看是时间一致性、空间一致性，还是一致性梯度进了画图部分。第三项已有方法开关臂（`--stage scale-method --method painterstop`）；前两项要的单项消融 `po_jepa_time_only`、`po_jepa_space_only` 在规模档位下两层都被拒（run.py 的档位白名单、`checks.SCALE_CONDITIONS`），本段放开它们。

## 1. 改了什么

- 放行：`checks.SCALE_SPLIT_CONDITIONS = ("po_jepa_time_only", "po_jepa_space_only")`，`require_scale_allowed` 在档位下另收这两个；`run.py` 的档位白名单同步加上。单列一个元组，不并进 `SCALE_CONDITIONS`，阶梯原有条件集合、以前的测试和任务表不变。其余补跑条件（transformer_consistency、koopman、fixed_fourier、po_jepa_rollout_sup）照旧拒绝；学习率除数、方法开关、动作响应、补跑标定、check-addon 照旧不收这两个条件。
- 模型和损失：没改。两个条件仍由 `addon.conditions.build` 建：`checks.build_full_model(load_protocol())`（同档宽度、同一份标定的 σ_z、同一个初始化种子），损失取协议（同档标定的 λ_t、λ_s），time_only 把 λ_s 置 0，space_only 把 λ_t 置 0。所以每一步的目标式是
  - time_only：L = L_JEPA + w(k)·λ_t·L_time
  - space_only：L = L_JEPA + w(k)·λ_s·L_space

  其中 λ_t、λ_s、w(k)（2000 步线性预热）、L_time（二进切分，δ/(c(Π_k)²+ε)，c(Π_k) = T²(1−2^{−k})/2）、L_space（δ(RΦ^h_τ(Z), Φ^{h'}_τ(RZ))/(τ²+ε)，R = 16→8 平均池化）都和同档 po_jepa_full 相同。训练单步走 `training.train_step`（标签 time_only / space_only，SPEED 起权重为 0 的支路不算），检查点、评测、一致性监控（只看权重 > 0 的那一项）都是补跑条件原有的路径。
- 任务表：`tools/make_small_validation_jobs.py --stage scale-split --scales <档> [--scenes …] [--seeds …]`。每档 `S<档>-X` 训练加评测（time_only、space_only × 场景 × 种子），每条和同档阶梯的 po_jepa_full 那行逐字相同、只换 `--condition`，写进同档阶梯的结果根；`S<档>-XE` 两条汇总（summarize_v7、阶梯主分数，输出名接 `-split`，不覆盖阶梯原来的汇总）。不排标定（读同档阶梯的标定文件，先从阶梯的 clone 复制）、不排 identity（用结果根里已有的）。注释写英文（给机哥）。
- 汇总：`summarize_v7` 本来就认识两个补跑条件：同组配对出 full − time_only、full − space_only（跨版本时先逐项核兼容性），初值核对要求它们和 full 相同（08 §1.3）。`summarize_ladder` 的比较加两行 time_only − full、space_only − full（和 no_consistency − full 同一方向，正数 = 去掉那一项后分数更高）；结果根里没有这两个条件时输出和以前逐字相同。

1m DW 的命令：`python tools/make_small_validation_jobs.py --stage scale-split --scales 1m --scenes double_well`（2 条训练 + 2 条汇总）。

## 2. 验证（CPU）

- `tests/test_scale_split.py` 17 个：1m、3m 档两个条件建出的模型类型、画图部分规格、配置快照、初值和同档 full 逐位相同，λ 一项等于标定值、另一项为 0，其余损失字段和 full 相同，标签核对放行、监控只看那一项；阶梯原有条件的 λ 不变，其余补跑条件照旧拒绝；除数、方法开关、动作响应照旧拒绝；1m 真宽度（编码宽 1408）上走一步 `_observed_update`（读出次数、损失名、有限性，权重为 0 的项加权后为 0，参数动了）；run.py 放行 run/evaluate/resume、拒绝的几种并核拒绝来自档位白名单；任务表和阶梯 full 行只差条件、段名、汇总行、run_jobs 解析和优先级、run.py 收下每一行、残留开关拦下；summarize_v7 的配对（同版本、跨版本兼容）和初值不同时报问题；summarize_ladder 的两行比较和数值。`tests/test_scale.py` 原来断言这两个条件在档位下被拒的两处改成别的补跑条件。
- 跨树对照（一次性脚本，不进仓库）：1m 档主结构、DW 2000、2 万步、同一份假标定下，本分支和底座 a06c444 的协议、变体、去掉源码摘要的预登记、full/无一致性/TF 的初值和损失配置逐位相同；和阶梯训练用的 95ccb7c 比，协议、变体、去掉源码摘要的预登记、三个条件的初值相同（损失配置只多了 METHOD 两个默认字段），time_only、space_only 的初值等于 95ccb7c 的 full。所以汇总时和机哥 95ccb7c 的 full 配对应当是“兼容”，初值核对能过（推断，要真实结果目录才算核实）。
- 故意改坏 15 处（档位白名单漏一个或全放开、run.py 漏一个或多放 TF+一致性、time_only 的 λ_t 被改、space_only 的 λ_s 被改、任务表写到别的根、多一个开关、只出一个条件、汇总覆盖阶梯原来的输出、默认种子改了、主分数比较方向反了或漏了、初值核对漏 space_only、白名单多放 koopman），只跑本测试文件，15/15 被抓住。

没有在 GPU 上跑过。

## 3. Codex SPLIT1 补审和修改（SPLIT-fix1）

Codex SPLIT1（审 `git diff 9a61a4c a4ffc46`，PR #60 合入后补审）：需修改，1 条 P2，没有 P1、P3。训练路径、档位和 BE 整条路径、任务表、其余入口和残留环境变量都没发现问题。

- P2（属实，已改）：`summarize_ladder` 的两行 time_only − full、space_only − full 只要两条都进了 cells 就出差值和胜负，不核两条的训练预登记和初值。查询序列或初值不同的两条也会出“某一边高”。改法：新函数 `split_pair_problems`，这两对出差值前先核三样。一是两边都有 `registration_sha256`。二是 `summarize_v7.compatibility` 判 same_registration 或 compatible（跨版本只许源码摘要、交付清单摘要不同，另核冻结缓存身份、评测查询列表、完整窗口集合、逐窗口历史 manifest）；判 incompatible 或 unverified 都不出。三是两边都有 `initial_model_sha256` 且相同。核不过或核不了时不出这一对的差值和胜负，原因写进 problems，两条的单模型分数照出。原有两对（full − TF、no_consistency − full）不加这道核，输出不变。
- 测试：test_scale_split 加 7 个（跨版本兼容照出；查询序列不同、冻结缓存不同、缺 preregistration.json（unverified）、初值不同、缺初值、缺预登记摘要各自只少这一对，单模型分数照出），原来的阶梯比较测试补上两边的预登记、初值、缓存身份。故意改坏 12 处（漏核、只拦 incompatible 放过 unverified、缺摘要判断用 all、初值比自己、兼容性比自己、少一对等），只跑 test_scale_split 和 test_ladder_score，12/12 被抓住。

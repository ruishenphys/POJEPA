# SCALE1：主结构和同规模 TF 的参数规模档位（规模阶梯 1M / 3M / 10M / 30M）

分支 `seg/SCALE-scale-ladder`，合入头 1b34c13（PR #38，合并提交 f6ce7ad；送审时的头是 95574ce，修 Codex 意见并 rebase 到 7719255 后为 1b34c13），接在画图部分 PAINT1 之后。方案在项目文件夹 `unified-plan/painter/2026-12-04_painter-plan.md` §4。这段代码会影响正式实验数值（宽度、参数匹配、训练日程），请按数学和实现正确性审。

## 改了什么

- `run.py --scale base|1m|3m|10m|30m`（环境变量 `PO_JEPA_SCALE`），配置 `configs/train/scale.yaml`。base（默认）不读这个文件、变体 dict 没有这个键，旧的 job.json、预登记、标定文件名、检查点逐键不变。别的档只接主结构（K16c + 互逆 b + be 带画图部分），后缀 `~s<档>` 进标定文件名。
- 档位改：画图部分规格（宽、层、头、前馈；频率和门初值仍取 PAINTER_SPEC，读写矩阵仍绑定）；10m/30m 把潜在宽 d 从 64 放到 128/256，动力学的五个宽度按 d 同比例（condition_width = action_hidden_width = d，query = 两个 bias 宽 = d/2）。
- 宽度推广：`dynamics.py` 在 token 模式下把写死的 64/32/128 换成 d、d/2、2d（gamma/omega 头、token_b_net、token_q/k/v、token_residual_net、BE 的列切片、STAB 的零填充形状、各处形状检查）；modal 模式仍只收第一轮宽度。`spectral.modal_analysis/modal_synthesis` 加 width 参数（默认 64），model、`comparison.latent_flow`、`tools/segment_restart_check.py` 传 `model.dynamic_dim`。`model.DYNAMIC_DIMS = (64,128,256)`，POJEPA 核读入读出和动力学宽度相同。
- 同规模 TF：档位下 `comparison.choose_architecture` 用本档的 TF 宽、头、层和三个前馈候选，规则不变（参数差最小、必须 < 1%）；预登记多记 `scale_config_sha256`。档位下 matched_transformer 和 po_jepa_full 同一个变体、同一个结果根，`summarize_v7` 直接配对。参数表见 `tools/scale_table.py`（1m 0.02%、3m 0.16%、10m 0.12%、30m 0.02%），BE 不参与计算的参数照算。
- 训练日程 `--updates 20000`：微批 32、2 万步；预热、衰减、验证间隔、早检、一致性间隔、早停全部是 10000 档的 2 倍；**学习率和梯度裁剪不改**（我们的选择，请评估是否合理）。
- 任务表 `make_small_validation_jobs.py --stage scale-ladder --scales ...`：每档 S<档>-C（每场景标定 + 首场景检查）、S<档>-D（po_jepa_full、matched_transformer × 场景）、S<档>-E（汇总），每行写满 11 个变体开关和 `--scale`；`run.py` 遇到环境里残留的 `PO_JEPA_SCALE` 而命令行没给时报错。`plan_v7`、两个汇总工具的分组后缀跟着改。
- 运行包 `SCALE_LADDER_RUNBOOK.md`（给导师的集群）、`GPU_TASKS.md` §8o。

## 要核的数学和实现（请逐条给结论）

1. 第一轮宽度（d = 64 等）下一切逐位不变：我们在 CPU 上核了 BE 和非 BE 两种模型的初始权重、扰动后前向输出和全部梯度与 d9f7e34 逐位相同（单线程、确定性算法）。请从代码上确认没有遗漏的路径（例如 modal 模式、STAB 的 [5,64,128] 填充、BE 列切片 first[:, :d] / [d:2d] / [2d:]）。
2. d = 128/256 时：动力学里所有 reshape/einsum（[B,K,d/2,2,2] 的阻尼旋转块、exponential Euler、forcing 积分、pool_context、条件特征）形状和语义对吗？还有没有写死 64、32、128 的地方会在宽模型上悄悄算错（而不是报错）？请特别看 `src/po_jepa/` 和会读模型的 `tools/`（例如稳定性快照、分段重启检查、截断检查、读出探针）。
3. 重启恒等和零时长恒等在 d = 128 上照旧（测试核了）；STAB 零填充按五个矩阵的最大行列，零填充不改奇异值，对吗？
4. `checks.load_protocol` 里档位合并的顺序（BE 合并之后再合档位）、`build_full_model` 传 `painter_spec`、`training._model_config` 记 `model.painter_spec`、检查点读回时（包括 `runtime/addon/v7load.py`、评测工具）是否按同一档位重建模型；不同档位的检查点会不会被错读成别的档位而不报错？
5. TF 参数匹配：档位下 TF 的宽、头、层取 scale.yaml，其余（编码宽、动作维、dropout、残差读出）取 comparison.yaml；“参数差 < 1%”的判定和预登记记录对吗？base 下 TF 选择逐位不变？
6. 20000 日程：早停 min_updates 10000、patience 4、验证间隔 1000 → 最早第 10000 步停（送审时这里误写成 14000，Codex SCALE1 P2 已核正）；学习率不随微批放大是否会让大档欠训练或不稳定（给意见即可，这是实验口径的选择）。
7. 任务表：标定文件按 (场景, 档位) 一份，TF 读同一份；check 用第一个场景；段顺序、并行（`--per-gpu`）下不同档位的文件同时跑会不会写同一个文件。
8. 运行包里的命令（parallel_test 的 `--stop-step 220 --compare-through 200 --timed-from 100`、pack 的路径、编码命令）能不能照抄运行。

## 已做的验证（CPU，云端 Python 3.12、torch 2.11.0+cpu）

- 新测试 `tests/test_scale.py` 19 项：宽度合同、d = 128 的形状和参数名、重启无损和零时长恒等、STAB 填充、训练一步各新宽度参数都动、检查点记画图部分规格、base 不读 scale.yaml、每档协议和参数数与 TF 匹配、档位只接主结构、scale.yaml 必须列全、20000 = 10000 × 2、参数表工具和运行包里的表逐字相同、汇总标签和任务环境、run.py 的 --scale、任务表的段和开关、污染环境被拒。
- 相关旧测试（BE、画图部分、互逆、模型、动力学、STAB、C3、S28c/S28d 任务表、并行测试、门槛、早停、run_jobs、comparison、run_status、spectral、segment_restart、training、v7 变体和协议、token forcing、可移植模式、pack）约 2000 项通过；test_delivery 只有 4 个已知 CUDA 失败。
- 故意改坏 15 处（BE 列切片、STAB 填充、残差输入列、查询宽、画图规格不传、档位宽度合并、画图规格合并顺序、后缀、主结构限制、TF 候选、TF 层数、20000 衰减、早检、任务环境、任务行开关），补了两条测试后 15/15 被抓到。
- 没上 GPU，没有真实特征上的训练或测速（按约定不做长时间试跑）。

## 已知没做的（不用报）

- 参数匹配版的 AC-small、DINO-WM、JEPA-WM 还没按档放大（这次只做 TF）。
- 同参数量 TF 的层数和宽度只按画图部分取一种，没有搜两三个配置。

# PLUG：可插拔一致性核（`src/po_jepa/plugin_kernel.py`）

分支 `seg/PLUG-plugin-kernel`，基于 full-model c67d03b。设计、演示方案和论文定位：项目文件 `unified-plan/plugin-kernel/2026-12-14_plugin-kernel-design.md`。
**正式路径一处不变**：只新增两个文件（模块、测试）和本文档；run.py、tools、任务表、标定、训练都不导入它（测试核）。MANIFEST 只多登记这两个新文件（tools/refresh_manifests.py 重算，其余 335 项不变）；模块不在 consumer_sources 里，训练快照的源码哈希不变。

## 1. 是什么
- 核 = lifted_flow 开着的 POJEPA（同一个类），把 encoder_dim E、σ_z、画图部分 G 换成参数。`kernel_model_config` 在 E = 1408 时和正式 LF 协议（主结构 + `--structure lf|lf-drive`，基础档和 1m）的 projection、graph、dynamics、integrator、painter 逐键相同，`build_kernel` 的参数名和形状和 `checks.build_full_model` 逐个相同。
- 两种接法：`mode="replace"` 自带 G；`mode="host_painter"` 把宿主预测器核心（`predict(context, actions, H, W)`，如 wm_baselines 的 DinoWMCore、AdaLNCore）当 G：G(Y) = g·host(Lift(Y), 0, H, W)，g 零初始化，只读潜在状态和网格形状。擦除门和 Painter 同一个表达式、同一个初值。
- 非 JEPA 特征：`pixel_tokens`（每格面积平均到 cell×cell，行优先，和 regular_grid 同序）、`random_projection_tokens`（固定随机 GELU 投影到 1408 维）。
- `sigma_z_rule`：和 `workflow.calibrate_sigma_z` 同一条规则、同一个 Q，不写死 1408。
- 自检：`composition_defect`（携带算子的两段对直接）、`grid_transfer_defect`（R·Φ(Z) 对 Φ(R·Z)）。

## 2. 保证（Codex PLUG1 后收紧）
- 时间（整条输出）：给定携带的算子、G 是 Y 的确定函数、两条路径积分步序相同（切点和动作切换点都在 0.25 周期网格上就够；步长 = min(0.25, 剩余时长, 到动作边界)，actions.py）时，Φ_{τ+σ} = Φ_σ∘Φ_τ 在精确算术下成立。float32 下还有舍入和互逆残差（W_in W_out = I 转回 float32，尺度的条件数会放大它）：合成输入上实测 1e-6～1.2e-5（随 E 增大），测试门槛 5e-5 只是这些输入上的回归门槛。动作切换点不在网格上时步序不同，多出积分误差（实测 6e-6，对网格上 5e-7）。零时长逐位恒等；重启 P_in(Ẑ_τ) = X_0 + Y_τ − Y_0 在精确算术下成立。
- 空间：任意规则网格（N ≥ 16）能直接跑；换网格一致是近似，靠空间损失，不保证训练后缺陷一定小。补空间本征值 λ_⊥ 和正式 LF 协议一样取默认 "mean"（CNORM 开关三 "unit" 没接进来，接进来要和正式协议一起改）。
- 宿主当 G 的前提：host.predict 是输入的确定函数（无随机层、无随调用变化的状态、不读外部帧）。接口保证不了，`build_kernel` 只做两项必要检查（无 p > 0 的 Dropout；同一 Y 调两次逐位相同），只对核过的 DinoWMCore、AdaLNCore 声称成立。宿主收到的动作恒为 0（测试用记录宿主核）。
- 只给前向和自检：宿主接法下 `painter_spec` 置 None，正式训练入口（`training._parameters`）报错；身份在 `model.plug` / `plug_record`。演示要自己的优化器和配置记录。
- E 必须 ≥ 本档潜在宽（基础档、1m、3m 为 64，10m 为 128，30m 为 256）。全局向量（N = 1）不支持。

## 3. 验证（`tests/test_plug_plugin_kernel.py`，28 项，约 12 秒）
- 和正式 LF 配置、参数逐项相同（lf / lf-drive × 基础档 / 1m）；spec 各字段进到模型；不动全局随机数。
- E ∈ {96, 200} × {replace, host_painter（AdaLN、DINO-WM）} × {on, drive}：二等分、1/4、3/4、三段链 composed = direct < 5e-5；零时长恒等；重启精确。
- 宿主 G 初始为 0、随 Y 变且只随 Y 变；反例：G 偷看调用次数（当时钟）时缺陷 > 1e-2。
- 8×8、12×12、16×16 都能跑；3×3 报错；携带算子换网格报错；换网格缺陷有限且不为 0。
- 像素 token 顺序、随机投影可复现、σ_z 规则对 GraphSpectrum 的 Q。
- PLUG1 后加：直接路径用原始控制（不重新拼接）的组合检查，和动作在 0.1 周期切换时的积分误差；宿主收到的动作恒为 0、随调用变化或带 dropout 的宿主被拒；宿主接法被正式训练入口拒绝、身份记录；E 小于本档潜在宽时拒绝。
- 隔离：src、tools、run.py 里没有别的文件导入 plugin_kernel。

## 4. 故意改坏（只跑本测试文件）
15 处，14 处抓到（第一轮）。没抓到的是“宿主动作输入 0 → 1”：它保持时间结构性质（G 仍只是 Y 的确定函数），但违反零动作的接口约定，宿主有可学的动作编码器，固定参数时输出和训练轨迹都会变，所以不算等价（Codex PLUG1 P2-4）。已补记录宿主的测试，复跑这一处被 `host_gets_zero_actions_and_must_be_deterministic` 抓到。按约定修 Codex 意见不再做新的故意改坏。

| 改坏 | 抓到的测试 |
|---|---|
| 擦除门 τ → √τ | composed_equals_direct[host_painter] |
| 宿主 gain 不零初始化 | host_painter_reads_only_the_state |
| 宿主 G 不读 Y | 同上 |
| σ_z 没传进图谱 | spec_fields_reach_the_model |
| LF 前馈补偿漏了 | config_and_parameters_equal_the_formal_lf |
| σ_x 和正式不同 | 同上 |
| 规模档画图部分没合并 | 同上[1m] |
| 并联没把宿主换进去 | host_painter_reads_only_the_state |
| σ_z 规则用均值 | sigma_rule_uses_the_graph_q |
| 像素 token 行列对调 | pixel_tokens_follow_the_grid_order |
| 随机投影不认种子 | random_projection_is_fixed |
| 自检第二段丢掉携带算子 | composed_equals_direct[replace] |
| 换网格缺陷拿细网格自己比 | any_grid_runs[replace] |
| 动作模长上界没传 | config_and_parameters_equal_the_formal_lf |
| 宿主动作输入 0 → 1 | host_gets_zero_actions（PLUG1 后补） |

## 5. Codex PLUG1（需修改，5 P2 + 1 P3，全部属实，已改）
P2-1 宿主接法残留自带 G 的规格、不能走正式训练入口 → 规格置 None、正式入口报错、身份记 `plug_record`；P2-2 任意宿主不保证只读 Y → 两项必要检查 + 前提写明；P2-3 保证漏了动作边界和步序 → 改写条件、加两项测试；P2-4 动作 0 → 1 判等价不对 → 改判、加测试；P2-5 文档写 λ_⊥ = 1 与配置不符 → 改文档（配置跟正式 LF，默认 mean）；P3-1 E 下限没随档位 → 按档位校验。Codex 环境没有 torch，测试没在它那边跑，修改未复审。

## 6. 没做的
- 演示训练评测脚本、像素特征渲染、任务单（下一阶段；要用 GPU，先请 Jerry 定）。
- 全量回归：只新增文件、不改任何已有文件，合入前照规矩跑一次。
- 宿主读当前帧的加性修正接法：时间一致退成近似，不做（设计文档 §2.3）。

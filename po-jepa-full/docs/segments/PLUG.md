# PLUG：可插拔一致性核（`src/po_jepa/plugin_kernel.py`）

分支 `seg/PLUG-plugin-kernel`，基于 full-model c67d03b。设计、演示方案和论文定位：项目文件 `unified-plan/plugin-kernel/2026-12-14_plugin-kernel-design.md`。
**正式路径一处不变**：只新增两个文件（模块、测试）和本文档；run.py、tools、任务表、标定、训练都不导入它（测试核）。MANIFEST 只多登记这两个新文件（tools/refresh_manifests.py 重算，其余 335 项不变）；模块不在 consumer_sources 里，训练快照的源码哈希不变。

## 1. 是什么
- 核 = lifted_flow 开着的 POJEPA（同一个类），把 encoder_dim E、σ_z、画图部分 G 换成参数。`kernel_model_config` 在 E = 1408 时和正式 LF 协议（主结构 + `--structure lf|lf-drive`，基础档和 1m）的 projection、graph、dynamics、integrator、painter 逐键相同，`build_kernel` 的参数名和形状和 `checks.build_full_model` 逐个相同。
- 两种接法：`mode="replace"` 自带 G；`mode="host_painter"` 把宿主预测器核心（`predict(context, actions, H, W)`，如 wm_baselines 的 DinoWMCore、AdaLNCore）当 G：G(Y) = g·host(Lift(Y), 0, H, W)，g 零初始化，只读潜在状态和网格形状。擦除门和 Painter 同一个表达式、同一个初值。
- 非 JEPA 特征：`pixel_tokens`（每格面积平均到 cell×cell，行优先，和 regular_grid 同序）、`random_projection_tokens`（固定随机 GELU 投影到 1408 维）。
- `sigma_z_rule`：和 `workflow.calibrate_sigma_z` 同一条规则、同一个 Q，不写死 1408。
- 自检：`composition_defect`（携带算子的两段对直接）、`grid_transfer_defect`（R·Φ(Z) 对 Φ(R·Z)）。

## 2. 保证
时间一致（整条输出）按构造成立：任何 E、两种接法，0.25 周期网格切分 composed = direct，float32 实测 1e-6～1.2e-5（随 E 增大）；零时长逐位恒等；重启精确。空间只保证任意规则网格（N ≥ 16）能直接跑；换网格一致是近似，靠空间损失。全局向量（N = 1）不支持。

## 3. 验证（`tests/test_plug_plugin_kernel.py`，25 项，约 12 秒）
- 和正式 LF 配置、参数逐项相同（lf / lf-drive × 基础档 / 1m）；spec 各字段进到模型；不动全局随机数。
- E ∈ {96, 200} × {replace, host_painter（AdaLN、DINO-WM）} × {on, drive}：二等分、1/4、3/4、三段链 composed = direct < 5e-5；零时长恒等；重启精确。
- 宿主 G 初始为 0、随 Y 变且只随 Y 变；反例：G 偷看调用次数（当时钟）时缺陷 > 1e-2。
- 8×8、12×12、16×16 都能跑；3×3 报错；携带算子换网格报错；换网格缺陷有限且不为 0。
- 像素 token 顺序、随机投影可复现、σ_z 规则对 GraphSpectrum 的 Q。
- 隔离：src、tools、run.py 里没有别的文件导入 plugin_kernel。

## 4. 故意改坏（只跑本测试文件）
15 处，14 处抓到；没抓到的 1 处是等价改动（宿主的常数动作输入 0 → 1，G 仍只依赖 Y，时间一致照样精确，本来就不该报）。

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
| 宿主动作输入 0 → 1（等价） | — |

## 5. 没做的
- 演示训练评测脚本、像素特征渲染、任务单（下一阶段；要用 GPU，先请 Jerry 定）。
- 全量回归：只新增文件、不改任何已有文件，合入前照规矩跑一次。
- 宿主读当前帧的加性修正接法：时间一致退成近似，不做（设计文档 §2.3）。

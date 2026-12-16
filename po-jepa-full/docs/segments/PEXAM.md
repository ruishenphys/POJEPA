# PEXAM：物理考卷的参照答卷和判分（只评测）

2026-12-15 · 规格书（预登记）在项目文件夹 `unified-plan/physics-exam/2026-12-15_physics-exam-spec.md`，验卷结果在同目录 `2026-12-15_physics-exam-validation.md` · 底座 full-model e5bd5cf · 分支 `seg/PEXAM-physics-exam`

不改训练、主评测、主表和任何已有工具。新增 `src/po_jepa/physics_exam.py` 和 `tests/test_pexam_physics_exam.py`。

## 1. 做什么

物理考卷：从模型预测的特征里，用只在真实画面上训练、冻结、所有模型共用的读卷器（`runtime/state_readout` 的岭回归探针）读出物理状态，和仿真器真值比。分数 e* = (ē − ē_ref)/(ē_static − ē_ref)，ē_ref = max(感知底, 感知受限真定律)；及格线 θ = 每次只扰动一个规律参数 ±15% 的真定律的 e* 中位数。本模块只做和模型无关的部分：

| 函数 | 内容 | 规格 |
|---|---|---|
| `LAW_PARAMS`、`law_set`、`param_law` | 规律参数表；真定律、参数错 p 的定律（p ∈ 5/15/30/50%，±）、定性错误（不看动作、线性化、可加推力、去掉相互作用、去掉扩散） | §5.3–§5.5 |
| `simulate_double_well` | 向量化 RK4（每 tick 128 子步，和 `System.variant_trajectory` 逐式相同） | §5.3–§5.4 |
| `simulate_advection_diffusion` | 逐 tick 傅里叶精确推进（和 `variant_fields` 逐式相同） | 同上 |
| `reconstruct_field`、`pool16` | AD：16×16 格子平均 → 256×256 带限场，格子平均精确保持 | §5.2 |
| `render` | 和 `frames()` 同一条渲染路（默认场景走原实现，有调节项走可调实现） | §5 开头 |
| `normalized`、`power`、`cluster_indices` | e*、量程、按轨迹配对重采样 | §5.1、§6.1 |

编码和读卷不在仓库里（编码器是外部的），验卷原型脚本在项目文件夹 `unified-plan/physics-exam/scripts/`。

## 2. 验证

- `tests/test_pexam_physics_exam.py` 9 项：真定律从真起点推演与 `frames()` 的状态逐位相同、画面逐像素相同（DW gain=4、AD）；定性定律各自对得上独立写法（不看动作 = 零动作；可加推力 = 自由演化 + ∫G·u dt；去耦合 = coupling=0 的场景；线性化 = 线性常微分方程的矩阵指数解析解，差 < 1e-9；G×0.5 = gain=2 场景）；AD 重建保持格子平均、带限、光滑场误差 < 1e-3；e* 和量程的定义；重采样整条轨迹进出。
- 故意改坏 15 处，15/15 被测出（耦合符号、立方次数、RK4 权重、子步长、可加推力缺 dt、线性化雅可比符号、不看动作/去耦合失效、AD 扩散系数、AD 流向、重建比例、格子响应相位、ref 取 min、量程不减 ref、重采样少抽一条）。
- 待 Codex 补审（会影响正式评测数值）。

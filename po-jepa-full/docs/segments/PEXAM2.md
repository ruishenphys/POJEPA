# PEXAM2：物理考卷在经典力学其余 8 个场景上的参照答卷（只评测）

2026-12-15 · 规格书 `unified-plan/physics-exam/2026-12-15_physics-exam-spec.md`（不改规格，沿用 V1–V7）· 验卷结果 `unified-plan/physics-exam/classical/2026-12-15_classical-exam-validation.md` · 底座 `seg/PEXAM-physics-exam` ce94e96（接在 full-model e5bd5cf 上）· 分支 `seg/PEXAM2-classical-scenes`

不改训练、主评测、主表、已有场景和 `physics_exam.py`。新增 `src/po_jepa/physics_exam_classical.py` 和 `tests/test_pexam_classical.py`。

## 1. 做什么

8 个场景（单摆、弹球、小车摆、推方块、Van der Pol、多粒子、地形、弹簧链）各用 classical9 基础数据集（Van der Pol 不在 classical9 里，用 `van_der_pol:500`），二阶场景 `tubelet=pair`。

| 名字 | 内容 | 规格 |
|---|---|---|
| `SCENES`、`LAW_PARAMS` | 每个场景的数据集串和规律参数表（只列默认值非零、在方程里独立出现的常数；排除墙、轨道缓冲、球半径、井位置、整数个数等） | §5.5 |
| `QUALITATIVE`、`law_set` | 定性错误：不看动作、线性化（光滑场景）、可加推力、去掉相互作用（多体场景）；剂量 5/15/30/50% × ± | §5.3–§5.4 |
| `simulate` | 用仓库自己的积分器（RK4 子步、弹簧链矩阵指数、弹球碰撞、推方块接触），乘子 1.0 时与 `frames()` 逐位相同；扰动值绕过 `param()` 的范围检查 | 同上 |
| `start_state` | 从读卷器读出的位置（和速度）恢复起点：二阶场景 = 位置探针 + 速度探针；推方块朝向用 (cos θ, sin θ) 探针 | §5.2 |
| `render`、`pair_ticks` | 与 `frames()` 同一条渲染路；两帧编码需要的帧号 | §5 开头 |

编码、读卷、判分在项目文件夹 `unified-plan/physics-exam/classical/scripts/`（`pexam2_validate.py`、`pexam2_score.py`、`encoders.py`、`run_local.py`）。

## 2. 验证

- `tests/test_pexam_classical.py` 38 项：8 个场景真定律从真起点推演和 `frames()` 状态逐位相同、画面逐像素相同；乘子 1.0 逐位不变、±50% 改变轨迹；动作增益线性；参数路由对照仓库；定性定律（不看动作 = 零动作、可加推力 = 自由演化 + 动作响应、去相互作用、线性化）；起点恢复是读卷目标的逆。
- 故意改坏 16 处，16/16 被测出（超出 10–15 的约定 1 处）。
- 待 Codex 补审（会影响物理主表数值）。

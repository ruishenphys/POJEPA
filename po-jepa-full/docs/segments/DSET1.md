# DSET1：物理数据集公共框架 + M1、M2 参考实现（规格书 v1.0 §10 P1）

依据：项目文件夹 `unified-plan/physics-dataset/2026-12-16_physics-learning-dataset-spec.md`（v1.0，§3、§4.1、§8.1、§10、§11）和 `范围冻结-dset1.md`。
默认关：只有显式写 `oscillator_net` / `forced_bodies` 的数据集串才用到新代码；已有 13 个系统的数据逐位不变（`tests/data/dset1_golden.json` 的 58 个 SHA）。

## 1. 加了什么

| 位置 | 内容 |
|---|---|
| `src/po_jepa/physlaw/core.py` | 系统编号（13 oscillator_net … 32 dye_flow，按 §4 顺序）；随机流 [1703, 1000+编号, id, 流(, r)]，0 初值、1 动作、9 策略、14 外观、15 个数、16 参数、17 噪声（带副本 r）、18 违反、19 对称、20 单发（带 r），2–13 留给旧调节项；逐轨迹系数抽样（精确零、组合角 1/4、外推相邻，worlds = K 用 id mod K）；外观（流 14，颜色距离 ≥ 60）；动作（复用 `sample_controls` 的约定）；划分 0–1599/1600–1799/1800–1999 和测试件派生断言；认证阶梯记录；`LawModel` 基类（前史、逐位续算） |
| `physlaw/time_index.py` | 时间索引协议：K = 8 个转移，pair 上下文 K + 2 帧、dup K + 1 帧，t₀ ≥ K、t₀ + T ≤ H，考试起点 {8,12,16,20,24}，带断言 |
| `physlaw/render.py` | 与分辨率无关的绘制（192/224/256/384，网格背景在 256 上与旧系统逐位相同），只画可观测量 |
| `physlaw/mechanics.py` | M1 `OscillatorNet`、M2 `ForcedBodies`：RK4 64 子步，墙、圆盘碰撞事件二分定位，二维摩擦（|a_ext| < μ_k 才停，零点附近子步二分到 2⁻²⁴），收支（做功、耗散）、动量、角动量真值，违反算子 V1–V3，对称和动作清单，适用掩码 |
| `physlaw/certify.py`、`leakage.py` | I0 工具（解析误差、收敛阶、收支、事件匹配、KS + DKW）、按族 bootstrap、I6a/b/c/d 探针 |
| `physlaw/adapter.py` | §8.1 考试适配接口的签名（`ExamAdapter` 协议）和 M1、M2 的实现 |
| `tools/physlaw_scan.py` | 扫描器：I0、I1a（full/obs，按族 5 折，组合/外推，K = 4/16，Fisher）、I1b、I2、I3、I4、I6、I7，写报告和认证记录 |
| `datasets.py`、`variants.py`、`systems.py` | 登记两个系统；数据集串必须带 `prand=train|combo|extrap`、`spec=1`，可选 `tubelet`、`horizon`、`worlds`、`shape`；计数固定 2000 |
| `reference/physlaw/` | 两系统的扫描报告和认证记录（dset1-p1-provisional） |

## 2. 范围冻结（Jerry 12-16 定）

M1 共用一个 k（log U[k_a/2, 4k_a]）和一个阻尼率（U[0, 0.4]，35% 为 0），初始偏移 ≤ 16 像素；M2 共用阻尼率（U[0, 0.4]）、动摩擦（U[0, 0.6]，外推 [0.6, 0.8]）和 μ_s/μ_k，F₀ = 1.75，初速 U[0, 4]。理由和数见 `范围冻结-dset1.md`。

## 3. 量出来的（云端 CPU，800 条）

两系统 I0、I3、I4、I6、I7 过；I2 只报；I1b 各两项过；**I1a-obs 全不过**（R² ≤ 0.27）：8 tick 上下文加 2.3 像素观测噪声里，单个窗口辨识不出系数。按 §3.2 两个系统的系数现在都标“不可辨识”，怎么改口径要 Jerry 定（`范围冻结-dset1.md` §3）。

## 4. 测试

`tests/test_dset1_physlaw.py`（41 项）：登记、数据集串、金标准逐位、随机流、动作与管线一致、取参（角、组合、外推、零比例、worlds）、划分、时间索引、前史与逐位续算、收支、谐振解析、守恒、摩擦停住与静摩擦、碰撞、违反只在 t_v 后、渲染、外观、适配接口、认证阶梯。故意改坏 14 处全被抓到。
沙盒的 3 个渲染测试在没有 EGL 的云容器里本来就不过（67ebdaa 上同样），与本段无关。

## 5. 没做

M3–Q6（P2–P6）、I5 剂量、I8（P7）、考卷接入（P8）、生成正式数据。估计器 θ̂ 只试过，没进仓库。

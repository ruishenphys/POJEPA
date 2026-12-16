# PEXAM2：物理考卷在经典力学其余 8 个场景上的参照答卷（只评测）

2026-12-15 · 规格书 `unified-plan/physics-exam/2026-12-15_physics-exam-spec.md`（不改规格，沿用 V1–V7）· 验卷结果 `unified-plan/physics-exam/classical/2026-12-15_classical-exam-validation.md` · 底座 `seg/PEXAM-physics-exam` ce94e96（接在 full-model e5bd5cf 上）· 分支 `seg/PEXAM2-classical-scenes`

不改训练、主评测、主表、已有场景和 `physics_exam.py`。新增 `src/po_jepa/physics_exam_classical.py` 和 `tests/test_pexam_classical.py`。

## 1. 做什么

8 个场景（单摆、弹球、小车摆、推方块、Van der Pol、多粒子、地形、弹簧链）各用 `protocols` 里的正式场景写法、500 条（推方块 `push~policy=goal`、弹簧链 `spring_chain~drive=3,tubelet=pair`，即 12-05 场景修正后的写法；classical9 当时还是旧写法，排查线程 12-16 发现），二阶场景 `tubelet=pair`。

| 名字 | 内容 | 规格 |
|---|---|---|
| `SCENES`、`LAW_PARAMS` | 每个场景的数据集串和规律参数表（只列默认值非零、在方程里独立出现的常数；排除软墙、轨道缓冲、整数个数；几何量——小车摆摆长、方块边长、弹球半径、井位置——画面里直接可见，不进表；推方块接触刚度 STIFF 进表，Jerry 2026-12-15 卡上定） | §5.5 |
| `QUALITATIVE`、`law_set` | 定性错误：不看动作、线性化（光滑场景）、可加推力、去掉相互作用（多体场景）；剂量 5/15/30/50% × ± | §5.3–§5.4 |
| `simulate` | 用仓库自己的积分器（RK4 子步、弹簧链矩阵指数、弹球碰撞、推方块接触），乘子 1.0 时与 `frames()` 逐位相同；扰动值绕过 `param()` 的范围检查 | 同上 |
| `start_state` | 从读卷器读出的位置（和速度）恢复起点：二阶场景 = 位置探针 + 速度探针；推方块朝向用 (cos θ, sin θ) 探针 | §5.2 |
| `render`、`pair_ticks` | 与 `frames()` 同一条渲染路；两帧编码需要的帧号 | §5 开头 |

编码、读卷、判分脚本在 `tools/physics_exam_classical/`（`pexam2_validate.py`、`pexam2_score.py`、`encoders.py`、`run_local.py`、`extract_encoder.py`；项目文件夹 `unified-plan/physics-exam/classical/scripts/` 是同一份）。一条命令：`python -I tools/physics_exam_classical/run_local.py --tier reduced --work <工作目录> --repo . --ext <含 vjepa2 的目录> --weights <含 A_target_encoder.pt 的目录> --device cuda --chunk 4`。

## 2. 验证

- `tests/test_pexam_classical.py` 38 项：8 个场景真定律从真起点推演和 `frames()` 状态逐位相同、画面逐像素相同；乘子 1.0 逐位不变、±50% 改变轨迹；动作增益线性；参数路由对照仓库；定性定律（不看动作 = 零动作、可加推力 = 自由演化 + 动作响应、去相互作用、线性化）；起点恢复是读卷目标的逆。
- 故意改坏 16 处，16/16 被测出（超出 10–15 的约定 1 处）。
- Codex PEXAM2-1（2026-12-15）：需修改，11 P1、3 P2，逐条核实都成立，已改（提交 PEXAM2-fix1）。本模块里的：默认 VdP、多粒子不加软墙（只有带调节项的数据集走 variant_trajectory 才有）；小车摆线性化只线性化光滑动力学、缓冲按当前状态加回；摆长出表、STIFF 进表；弹球读出球心重合时先沿 +x 挪 1e-6 再投影并核有限；起点截到域内最近点（不留 0.98 余量）。其余（θ 替换后 V3 同步、准入分正式/初步、V6 逐格和全答卷排序、推方块朝向不判分、无量程不除零、均值和最近邻库绑定读卷器的库、V4 用完整定律、V5 位置速度逐 T）在项目文件夹的脚本里。
- 修改后测试 39 项通过；针对修改的故意改坏 11 处，第一轮漏 2 处（展开点在缓冲区、STIFF 进表），补测试后 11/11。修改未复审。

## 2026-12-16：排查补项（E5–E7、D5）和规格 §11/§11.8 新口径

- **D5**：`SCENES` 改用 2000 条切分（测试 1800–1999，拟合库先取验证段 1600–1799）；`check_no_leak(场景, 模型见过的数据集)` 在开考前核对“训练、验证段编号 ∩ 考卷窗口 = ∅”，同一系统不论调节项都算，不满足就拒考。
- **E7**：二阶场景的速度目标改成两帧编码看到的差商 `(x_t − x_{t−1})/Δt`（`secant_velocity`，tick 0 的前一刻是零动作预跑前的状态）；读出起点时用 `start_state_secant` 在真定律下打靶一 tick 补出瞬时速度（读出与真值一致时逐位回到真状态）。探针、答卷带 `vel_target = secant_v1` 标记，旧探针视为过期。
- **E5**：`pexam2_validate.py v8`：在真实未来特征（LN 后）上加各向同性噪声和按拟合库 token 协方差的噪声，量级 = 0.3/0.6/1.0 × 同窗口“不动”捷径的 LN-L1，判定档 0.6，涨幅 < 量程 10%。不过时 `fitnz` 拟合 `linear<N>nz`（λ 在加噪验证特征的期望 SSE 上选），`run_local` 改用它。
- **E6**：`run_local --tier reduced` 拟合库从 100 起、`v5lib` 判 V5 没饱和就翻倍，到 `--lib-cap` 为止，写死在 `report/library_frozen.json`。
- **规格 §11**：参照答卷一律从真状态出发（感知底就是真实未来特征）；θ = 16 个固定随机方向（`directions`，default_rng(20261216)）在 15% 的 e* 中位数，单参数 ±p 只作描述；e* 用感知底归一化；V6 的 τ 只在主读卷器可分辨的对上算；Q-cf（donor 动作，`counterfactual_controls`）是主读数。读出起点的 oracle 只作描述，每个读卷器各读各的起点。
- **规格 §11.8**：粗网格 8×8（`coarse8_linear<N>`，第二读卷器 `knnc8_<N>` = 粗网格 LN 特征 2×2 再池化的 k 近邻）也是主读数，θ、V1–V3、V6 单独做。原生 12×12 这 8 个场景没有数据；分步读数沿用细网格 Q-main 的参照，不另验。
- 测试 `test_audit_*`、`test_spec11_*`；故意改坏 `tools/physics_exam_classical/mutate_audit.py` 22/22。

## 2026-12-16：Codex PEXAM2-2 修改和 ChatGPT 评审第 8 条

- **V8 卡准入**：V8 报告逐（量，T）给 `pass_by_T`；判分时本格 V8 没有或没过，这一读数在这一格两种准入都不进（从严，可撤回）。噪声幅度在固定样本上迭代校准到 1% 内，校准不到位记失败。完整档也走 V8 → `fitnz` → 再 V8。
- **续跑**：拟合库从 `v5_lib.json` 已测的最大库接着翻倍，`compared` 两档的末项必须是冻结的 n；`reader_choice.json` 版本、库大小、λ 网格都对才复用；`--lib-cap` 只收 100/200/400/800；旧版答卷改名 `*.old.npz` 后重做。
- **弹球打靶多解**：最后一 tick 撞墙的球位置被墙定住，t 时刻速度两帧不可辨识（真读出实测约 4 成窗口，位置都精确找回）。`start_state_secant` 改为 4 个起点，一样好的解之间状态不同记 `ambiguous`（下界），答卷记 `shoot_ambiguous` 个数。起点 oracle 只作描述，不影响判卷。
- **λ 网格**：考卷读卷器 λ 从 10^−7…10^2 扩到 10^−12…10^4（`EXAM_LAMBDA_EXPONENTS`，标记 `lambda_grid = exam_v2`，旧探针视为过期）。冒烟（库 4 条）里交叉验证 R² 从 10^−12 到 10^−5 平到 1e−6 以内：选中下界是平台，不是没找到正则。
- **λ 灵敏度（描述）**：主库的岭读卷器另存 `<名>lo`、`<名>hi`，λ 取交叉验证 R² 距最优 < 0.01 的网格点里最小、最大的；它们读同一批答卷（不读起点），报告给每格 θ_used 和核心判定是否变化，另跑 V8。
- **结构化扰动（描述）**：V8 另加三个方向：同窗口捷径答卷（不动、平均特征、线性外推）在 LN 空间的残差，保留方向、幅度同各向同性噪声。读卷器线性时沿“不动”走 f 倍涨幅就该约 f，所以不卡准入，只报涨幅、相对各向同性噪声的倍数、随幅度是否单调。
- **V8 与 PEXAM3 对齐（版本 4）**：噪声量级逐窗口校准（每个窗口 1% 内、最多 50 次；“不动”LN-L1 为 0 的窗口记校准不过）；协方差用读卷器整个拟合库（含换外观帧，`--covn 0`）；报告存窗口列表和读卷器权重 sha256，判分时和答卷窗口、现有权重不一致按 V8 缺失。
- 答卷版本 `spec11_v2`，V8 版本 4。测试加 `test_audit_e7_shooting_flags_wall_bounce_ambiguity`；故意改坏加 3 处（多解标记、多起点、平局优先主起点）。

## 2026-12-16：规格 §12（及格线按物理后果分档、分项主表）接到经典场景

- **缩减集**：方向定律做全部 4 档剂量（5/15/30/50%），不做单参数，定性错误只留“不看动作”；每场景 66 条定律。V2 因此能测。答卷版本 `spec11_v3`。
- **`pexam2_validate.py dphys`**：答卷的每条定律从真起点 st[s] 在执行动作 u 和 donor 动作 u′ 下重放，只算读数目标（不渲染、不编码）：`law_y [W, 2, L, NT, dp]`、`start_y`；二阶场景另存差商速度 `vlaw_y`、`vstart_y`（起点速度 = tick s−1→s 的差商）。定律表、方向表、窗口、donor 与答卷逐项核对，真定律重放与答卷 `truth`、`cf_truth`（及速度）一致到 1e−9，否则报错。
- **`pexam2_tiers.py`**：用 PEXAM4 的 `po_jepa/physics_exam_tiers.py`（与 PEXAM4 7218162 逐字相同）。每个读数（细网格 Q-main、Q-cf、粗网格 8×8 Q-main）、每个量（位置；二阶场景的速度各用各自目标空间的 D）、每个 T：方向定律的 D 与 e* 用同一套按轨迹重采样，插值出轻/中/重三档 θ_k，逐档 V1 第二条、V3（四种捷径）、V9；V6 按 V1 量程、V2 和逐档（可分辨、V3）判定一致 ≥ 90%，τ_d 不变。一格在第 k 档准入 ⇔ V1 量程、V2 测了且过、V8 过（这个读卷器、这个量、这个 T）、该档准入、该档 V6 一致；二阶场景位置和速度都准入才算这个读数准入。分项主表：物理准确性 = 细网格 Q-main，因果响应 = Q-cf，空间泛化 = 粗网格 Q-main，时间泛化 = 分步（细网格 Q-main 在 T ≥ 2 的准入），机制检验未验证。中档是主及格线，θ15 留作诊断（`pexam2_score.py` 的 `in_main_score` 是 §11 口径，只作对照）。输出 `report/report_s12_<主读卷器>_reduced.json`。
- `run_local.py` 每个场景判分后接 dphys 和 `pexam2_tiers.py`；这两步失败只记日志不停考（可以事后便宜地重做）。答卷过期改名时，同名 `.dphys.npz` 一起改名。
- 验证：`tests/test_pexam4_tiers.py` 11 项；`check_tiers2.py` 合成二阶场景端到端（e* 和 D 逐窗口精确已知，速度的 D 按轨迹变化以核重采样，V3 逐档、V6 逐档、V8 逐量各卡一处），θ_k、置信下界、准入、分项主表都和手算一致；故意改坏 `mutate_tiers2.py` 12/12。

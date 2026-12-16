# PEXAM5：物理考卷在逐轨迹参数（prand）数据上考（只评测）

2026-12-16 · 规格书 §13（项目文件夹 `unified-plan/physics-exam/2026-12-15_physics-exam-spec.md`，Jerry 11:41 UTC 卡上定“每档自己按 §12 判档，1.5 倍只描述”）· PRAND 见 `docs/segments/PRAND.md` · 底座：full-model 4686718 + PEXAM2 54a408f（含 §12 经典场景三档、V-JEPA 2.1、Codex PEXAM2-3 修正）+ PEXAM3/PEXAM4 7218162 · 分支 `seg/PEXAM5-prand-exam`

不改训练、数据、主评测。prand 关的数据集逐位不变（已有 PEXAM、PEXAM2、PEXAM3、PEXAM4 测试照过）。

## 1. 改了什么

1. **定律乘在每条轨迹自己的参数上**（规格 §13.1）。`physics_exam.window_variant(system, v, tid)` = `variants.resolve`（prand 关时原样返回 v）；
   `physics_exam.trajectory_params(system, v)` 在 prand 开着、没 resolve 时报错。定律推演一律传 window_variant，渲染仍传数据集的调节项。
2. **PRAND 新加的系数接进考卷的仿真**（以前写死成类常数，prand 数据上真定律会和数据对不上）：

| 场景 | 定律参数 → 数据参数 | 位置 |
|---|---|---|
| double_well | a1、a3、ky → k_y、G → drive（乘执行动作）、coupling | `simulate_double_well` |
| wave | speed、damping、load、G → 源速度 SPEED·drive | `wave_values` |
| multi_particle | trap、repulsion、G → drive | `physics_exam_classical._v7_field` |
| push | G → SPEED·drive（`Push.speed`）、stiff → stiffness（`Push.stiffness`） | `_Push`，可加推力那一支 |
| pendulum、bouncing_balls | G → K·drive（`coeffs` / `gain`） | `_so_impl(name, law, params)`，弹球可加推力那一支 |
| cart_pole | gravity、pole_damping、G → K·drive（`coeffs`） | `_so_impl` |
| landscape、spring_chain | 原来就读参数（depth、drive；stiffness、damping、drive） | — |

   参数表的名字、个数、顺序不变，16 个方向不变（§13.1）。
3. **验卷脚本加 `--prand train|combo|extrap`**（§13.2）：
   - `tools/physics_exam_dwad/`（double_well、wave）：`pexam3_validate.py`、`pexam3_score.py`、`pexam4_tiers.py`、`pexam4_reach.py`；目录约定在 `prand_paths.py`：
     每档的测试特征、答卷、报告在 `<work>/<scene>-prand-<模式>/`，读卷器和拟合库只在 `-prand-train/`；combo、extrap 拒绝拟合读卷器、拒绝编拟合库。
     答卷里加 `prand`、`win_param_names`、`win_params`（每个窗口的轨迹参数）、`win_stratum`（prand_meta 分层：combo:a+b / extrap:a）。
     双井 prand 数据串是 `double_well~prand=<模式>:2000`（drive [1, 4] 覆盖 gain=4，PRAND.md §3）。
   - `tools/physics_exam_classical/`：`pexam2_validate.py`（answers、dphys 都按窗口 `window_variant`）、`pexam2_score.py`（库冻结、读卷器选择读 ID 档；V5 只在 ID 档）同样加 `--prand`；
     数据串 `physics_exam_classical.PRAND_SCENES`（`scene_string`）。`pexam2_tiers.py` 经 `pexam2_score` 自动接收 `--prand`。
   - 设备端一条命令 `run_local.py --prand`：每个场景依次 train（库、读卷器、V5、V8、答卷、判分、dphys、§12 三档，和不加 --prand 时一样）
     → combo → extrap（冻结的库和读卷器；只编自己的测试段，重做主读卷器和粗网格读卷器的 V8、答卷、判分、dphys、§12 三档）。van_der_pol 跳过。
     dphys 自带核对：真定律重放必须与答卷真值一致到 1e−9，若重放没按轨迹取参数会当场报错。
4. **泛化档**（§13.3）：`physics_exam_tiers.tier_contrast`（e*_OOD/e*_ID 和差值，同编号配对重采样，只作描述）、`strata_consequence`（按 prand_meta 分层的 D）；
   `tools/physics_exam_dwad/pexam5_generalization.py` 把三档的 §12 准入并排、按层报 D。
5. **仿真器层验卷** `tools/physics_exam_prand/pexam5_simcheck.py`：9 个 prand 场景 × 三档，真定律从真起点复现数据（状态、画面）、§12 的 D 够不够得着、按层的 D。

## 2. 验证

- `tests/test_pexam5_prand.py`：9 场景 × 三档真定律逐位复现状态和画面；没 resolve 时报错；乘子 0.97 的单参数定律 = 把这条轨迹的那个参数乘 0.97 的真定律（每个逐轨迹参数都核，且确实改变结果）；可加推力对 drive 线性；tier_contrast、strata_consequence；数据串和目录约定。
- 故意改坏 `tools/physics_exam_prand/mutate_pexam5.py` 13 处（各场景的参数接线、守卫、resolve），13/13 抓到。
- 已有测试（PEXAM、PEXAM2、PEXAM3、PEXAM4、PRAND）照过。

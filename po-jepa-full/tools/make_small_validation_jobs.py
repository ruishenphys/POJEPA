"""小规模验证（方案 `full-model-next-trial` §5，2026-11-17）的任务文件：每行一个独立任务，按 “# =====” 分段，格式和
make_v7_jobs.py 相同，在 工作目录/full-model/po-jepa-full 里用 tools/run_jobs.py 跑，路径相对于这个目录。

  python tools/make_small_validation_jobs.py --stage b-v7.1 > jobs-sv-b-v7.1.txt
      # B 层诊断（只评测）：在 v7.1 正式运行的检查点上读物理量（冻结线性探针 + 长时程 VPT）、反事实动作、线性场景模态对照
  python tools/make_small_validation_jobs.py --stage c1 --v6-features "$V6" > jobs-sv-c1.txt
      # C-1 筛选：PO-JEPA 的 2×2（二等分/多段切分 × Xavier/零初始化），3 个场景 × 200 条 × 2000 步，种子 1703，共 12 条训练
  python tools/make_small_validation_jobs.py --stage c2 --temporal-partition <P> --readout-init <I> > jobs-sv-c2.txt
      # C-2 对照：C-1 选定的变体，3 个场景 × 2000 条 × 10000 步，种子 1703；po_jepa_full、po_jepa_no_consistency、
      # transformer_consistency、fixed_fourier、po_jepa_rollout_sup 共 15 条训练，加 3 条 identity（逐位核对，决定能不能复用 v7.1）
  python tools/make_small_validation_jobs.py --stage c3 --batch 1 > jobs-sv-c3-b1.txt
  python tools/make_small_validation_jobs.py --stage c3 --batch 2 > jobs-sv-c3-b2.txt
      # C-3 空间基底数 K 消融 + 方案 B（方案 small-validation-results/c3-plan/2026-11-22_mode-ablation-plan.md §4），
      # 都是 C-2 的 dyadic-zero，只改空间部分。第一批：K16c（K=16 + 补空间）、Kfull（每个网格 K = token 数）各
      # po_jepa_full + po_jepa_no_consistency，共 12 条训练，加 3 条 identity（和 C-2 逐位核对）；
      # 第二批：K32c、K64c（K=32/64 + 补空间）只训 po_jepa_full，共 6 条。四个变体都不丢信息（Jerry 2026-11-22：
      # 只改基底个数，不管 K 取多少都把全部信息存进去）；C-2 的 K16（截断、丢信息）和 transformer_consistency 复用 C-2，不重训。
  python tools/make_small_validation_jobs.py --stage c3-xavier > jobs-sv-c3-xavier.txt
      # C-3 补训（Jerry 2026-11-25 定“少动”修法：多段切分 + P_out Xavier 初始化，dyadic-xavier）：Kfull 和 K16c 各 3 个场景
      # 1 条 po_jepa_full（2000 条 × 10000 步，种子 1703），带标定、检查、R3 读出、R4 模态、G9 收缩检查和汇总。
      # 对照（no_cons、TF+一致性、dyadic-zero 的 Kfull full）都复用 C-3 第一批和 C-2，不重训。
  python tools/make_small_validation_jobs.py --stage c3-stab > jobs-sv-c3-stab.txt
      # 稳定化补训（Jerry 2026-11-30 定：主结构 K16c + 最小稳定化，新口径）：K16c × dyadic-xavier × F 谱范数上限
      # （--spectral-cap，默认 1；--damping-floor 默认 0 = 不加阻尼下限），默认 3 个场景各 po_jepa_full + po_jepa_no_consistency，
      # 种子 1703；--scenes / --conditions / --seeds 可以缩或加（例如 --seeds 1703,1704,1705）。带标定、检查、同步数对照、
      # R3 读出、R4 模态、G9 收缩检查和汇总。验证点另写只读的稳定性观测 validations/<步>/stability.json。
      # 加种子另出一份任务文件时带 --reuse-calibration（不排标定和检查，沿用第一份的标定，写进同一个结果根）：
      #   python tools/make_small_validation_jobs.py --stage c3-stab --seeds 1704,1705 --conditions po_jepa_full \
      #       --reuse-calibration > jobs-sv-c3-stab-seeds.txt
  python tools/make_small_validation_jobs.py --stage c3-supp --batches W --cap 1 > jobs-sv-c3-supp-wave.txt
  python tools/make_small_validation_jobs.py --stage c3-supp --batches 1,2 --cap 1 > jobs-sv-c3-supp.txt
      # 统一补训（Jerry 2026-11-30 定方案一“读入读出互逆”，14:33 决策卡选全套；条件表、分批和定上限的规则见
      # unified-plan/2026-11-30_unified-fix-plan.md §4.1、§5）：全部 K16c、多段切分、10000 步、2000 条、阻尼下限 0。
      # 先出第一波（--batches W，单独一份任务文件）：互逆 b + 谱范数上限的 full × 3 场景（种子 1703），--cap 1 或 1,0.5
      #   （0.5 那 3 条要 Jerry 同意加跑），加上和上限无关的 TF+一致性 6 条（DW、VdP × 种子 1703、1704、1705；种子 1703
      #   用新代码重训，不复用 C-2）。第一波跑完、按统一方案的规则定下上限 c 之后，再用 --cap c 出其余各批：
      # 第一批 18 条：P1 目标 2×2（互逆 b + 上限 c，种子 1703，3 场景：space_only、full、space_only + 分段真值、
      #   full + 分段真值，另加 no_cons）和“只开上限不开互逆”的 full 3 条；第二批 16 条：full（3 场景）、no_cons（DW、VdP）
      #   另 2 个种子，和第一波同样的 TF+一致性 6 条；第三批等通知、二选一：
      #   3a（分段真值有竞争力，11 条）= full、space_only 加分段真值另 2 个种子 × DW、VdP，TF+一致性加分段真值 3 场景种子 1703；
      #   3b（明显更差，3 条）= “只开互逆不开上限”的 full。
      # 第一批的 full × 3、第二批的 TF 6 条、第一批互逆根的标定和第一波里同一上限的命令逐字相同、结果写到同一目录，
      #   run_jobs 会当成已完成跳过（所以第一批实际新跑 15 条、第二批 10 条）。
  python tools/make_small_validation_jobs.py --stage beyond-horizon > jobs-beyond-horizon.txt
      # 超出训练时长的长程比较（2026-12-02，只评测，GPU_TASKS.md §8m）：补训 WB 的 12 个检查点、v7.1 的 AC-small/官方 AC、
      # C-2 的 identity 和对流扩散 TF，从 tick 0 预测到 32 个周期（训练最长 8），每种走法都报，tools/summarize_beyond_horizon.py 汇总。
      # 第一批分两段：先跑“只开上限”full × 3 和互逆 no_cons × 3（B1-D，加同步数对照 B1-D2 和汇总 B1-G），回传后初判互逆留不留，
      #   再跑 2×2 剩下的 9 条（B1-D3）。第一波两个上限都失败时，等 Jerry 期间可以先出 --batches CO --cap c（只开上限 3 条）。
      # c3-supp 必须写 --batches 和 --cap。分段真值（--segment-truth 1）沿用同一变体不加它时的标定，结果根接 -st1。
  python tools/make_small_validation_jobs.py --stage scale-ladder --scales 30m > jobs-scale-30m.txt
      # 规模阶梯（2026-12-04，Jerry 卡上定用“训练量放大”跑；GPU_TASKS.md §8o，给导师的运行包 SCALE_LADDER_RUNBOOK.md）：
      # 主结构（K16c + 读入读出互逆 b + 限放大结构 be 带画图部分）的 po_jepa_full 和同规模 TF（matched_transformer），
      # 档位 1m / 3m / 10m / 30m（configs/train/scale.yaml），2000 条 × 20000 步（微批 32），种子 1703，默认场景 van_der_pol、
      # double_well（--scenes 可加 advection_diffusion，另出一份文件）。每个档位一份任务文件（每档能并行几条不同），
      # 一份文件里：标定 → 检查 → 训练 → 汇总。--scales 可写几个档位（逗号分隔），按档位从大到小排。
      # LSCORE（2026-12-05）：每档每个场景另有一条 identity（“不动”，只评测），汇总段另出阶梯主分数（tools/summarize_ladder.py）。
  python tools/make_small_validation_jobs.py --stage scale-identity --scales 30m,10m --scenes double_well > jobs-scale-identity.txt
      # 已经用不含 identity 的阶梯任务文件开跑的机器补跑这几条 identity 并出主分数（另起 clone，SCALE_LADDER_RUNBOOK.md §5c）。
  python tools/make_small_validation_jobs.py --stage scale-painter-only --scales <最终候选档位> > jobs-painter-only.txt
      # 只有画图部分的训练臂（AUDIT1 #7，Jerry 2026-12-05 卡上定；GPU_TASKS.md §8p）：在阶梯定下的最终候选档位上，VdP、DW 各一条
      # painter_only（同档画图部分单独当预测器，不看动作，只用 JEPA 损失）；这一档如果没有无一致性对照（1m 以外），每个场景再补一条
      # po_jepa_no_consistency。写进同档阶梯的结果根、读同一份标定，所以要在跑过这一档阶梯的那台机器上跑（标定和 full、TF 的结果都在）。
  python tools/make_small_validation_jobs.py --stage scale-segment-truth --scales 1m > jobs-segment-truth-1m.txt
      # 分段真值监督的训练臂（AUDIT1 #9，Jerry 2026-12-05 定；GPU_TASKS.md §8q）：同档阶梯的 po_jepa_full 加分段真值项，
      # 小档默认 β = 0.5、1、2 × VdP、DW，种子 1703；最终候选档位写 --betas 1。读同档阶梯的标定、结果根另起（-st<β>），
      # 要在跑过这一档阶梯的那台机器上跑；最后 tools/segment_truth_compare.py 和阶梯的 full（β = 0）配对比较。
  python tools/make_small_validation_jobs.py --stage scale-method --method coarse0.1 --scales 1m > jobs-method-coarse0.1-1m.txt
      # 方法开关的训练臂（METHOD，docs/segments/METHOD.md）：--method 是 coarse0.1、coarse1、painterstop、budget0.2、widedyn（只 1m、3m）、
      # taper0.05、balanced（CNORM 均衡分母）、lambda3m（CNORM λ 取 3m 档，不出 3m 本档）里的一个，每次只开一个；同档阶梯的
      # po_jepa_full 加这个开关，VdP、DW 各一条。改前向的三个和 balanced 先重新标定。
  python tools/make_small_validation_jobs.py --stage scale-action-response --scales 1m > jobs-action-response-1m.txt
      # 动作响应通道的训练臂（B1，docs/segments/B1.md）：同档阶梯的 po_jepa_full 加 --action-response on（画图部分多读物理部分对动作
      # 的响应）和 noprop（去掉传播算子的对照），VdP、DW 各一条；改前向，每条臂先重新标定。比较用同档阶梯里那条 TF 和 full。
  python tools/make_small_validation_jobs.py --stage scale-lr --scales 30m,10m --scenes double_well > jobs-scale-lr3.txt
      # 学习率三分之一重跑（LRDIV，docs/segments/LRDIV.md；SCALE_LADDER_RUNBOOK.md §1b）：同档阶梯的 po_jepa_full 和同规模 TF 加
      # --lr-divisor 3（整条学习率日程除以 3），其余开关、数据、种子、步数逐字相同；每档另有检查一条、identity 一条和两条汇总。
      # 不排标定：读同档阶梯的标定文件（先从阶梯的 clone 复制）。结果根接 -lr3，不碰阶梯原来的结果根。
  python tools/make_small_validation_jobs.py --stage scale-multires --scales 1m,3m --scenes double_well > jobs-scale-multires.txt
      # 多分辨率对照臂（MRES，docs/segments/MRES.md；一致性审查 §3.1、§5 第 9 项）：同档阶梯的 matched_transformer 和
      # po_jepa_no_consistency 加 --multires-jepa 1（多一项 8×8 池化真值监督 μ·L_JEPA(Φ(RZ), RZ*)，μ = 1），其余开关、数据、种子、
      # 步数逐字相同；每档另有 identity 一条和两条汇总（和阶梯跨根配对）。只 1m、3m，默认只 DW。不排标定、不排检查：读同档阶梯的
      # 标定文件，要在跑过这一档阶梯的 clone 上跑（或先把阶梯的标定文件复制过来）。结果根接 -mr1，不碰阶梯原来的结果根。
C-2 的变体必须显式给：由 C-1 的汇总（tools/summarize_small_validation.py c1）按预先写好的规则推荐，Jerry 可以改。
三个阶段的先后：b-v7.1 和 c1 互不依赖，可以同时排；c2 在 c1 之后，它的 R 段（新检查点的读出）要用 b-v7.1 的探针和真值。

共同的约定：
- 场景 advection_diffusion、double_well、van_der_pol（方案 §5.3：v7.1 里区分力最大的 3 个），种子 1703。
- 特征复用 v7 树编好的 `../../features-v7/<场景>-<条数>`（不重编码）；C-1 的 double_well-200 和 v7 试跑一样读 v6 的特征目录
  （--v6-features，绝对路径；make_addon_jobs.py 的 V6_REQUIRED 说明）。长时程测试集（horizon=128，只编码测试段）是新编的，
  写在 `../../features-small-validation/`。
- 结果写 `../../results-small-validation/`：b-v7.1/、readout/（探针、真值、动作探针：和模型无关，C-2 复用）、c1/<变体>/、c2/<变体>/。
  变体目录名是 <切分>-<初始化>（bisection-xavier、dyadic-zero 等），每个变体一个结果根，summarize_v7 / summarize_addon 不会把两个变体混在一组。
- 变体用 run.py 的 --temporal-partition / --readout-init（S28c），任务行里总是两个都写，不依赖外面的环境变量。
- 每个非默认变体先 run.py calibrate 重新标定 λ（S28b：标定文件按变体分，`<场景>-<条数>-u<步数>~dyadic~zeroinit.yaml`，没标定就拒跑）；
  默认变体（bisection-xavier）用 git 里 v7.1 的标定（configs/calibration/，损失定义没变）。C-2 的补跑条件（transformer_consistency、
  fixed_fourier、po_jepa_rollout_sup）用 run.py calibrate-addon --base-calibration local 在同一变体下标定。
- 这个任务表和 make_addon_jobs.py（v7 场景补跑，导入 v7 标定）不能共用一份工作树（base-calibration 两种来源互斥，S26a）；
  用一份新 clone 的 full-model 跑。
"""
import argparse
import shlex
from pathlib import Path
import sys

SCENES = ("advection_diffusion", "double_well", "van_der_pol")
SEED = 1703
SEEDS_V71 = (1703, 1704, 1705)
PARTITIONS = ("bisection", "dyadic")
INITS = ("xavier", "zero")
DEFAULT_VARIANT = ("bisection", "xavier")
VARIANTS = tuple((p, i) for p in PARTITIONS for i in INITS)
C1 = dict(n=200, updates=2000)
C2 = dict(n=2000, updates=10000)
# v7.1 正式运行的 6 个条件（B 层读它们的检查点）；C-2 训练的 5 个条件（方案 §5.3）和数值自检 identity
V71_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer", "identity", "vjepa2_ac_small", "vjepa2_ac")
C2_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "transformer_consistency", "fixed_fourier", "po_jepa_rollout_sup")
# C-2 不重训、复用 v7.1 种子 1703 的条件（前提：identity 逐位相同，summarize_small_validation.py c2 核）
REUSED_FROM_V71 = ("matched_transformer", "vjepa2_ac_small", "vjepa2_ac")
EQUAL_STEP = ("po_jepa_no_consistency", "transformer_consistency", "fixed_fourier", "po_jepa_rollout_sup")
MODAL_SCENES = ("advection_diffusion",)   # runtime/modal_spectrum.LINEAR_SCENES 里在 SCENES 中的
LONG_HORIZON = 128
CHECK_SCENE = "van_der_pol"
FEATURES, LONG_FEATURES = "../../features-v7", "../../features-small-validation"
RESULTS_V71, OUT = "../../results-v7/full/v7.1", "../../results-small-validation"
# C-3（2026-11-22 方案 §4，Jerry 当天改成全部不丢信息）：变体名 → run.py 的 --modes/--complement；分两批，四个变体都保留补空间或 K 取满
C3_VARIANTS = dict(K16c=("16", "shared"), Kfull=("full", "none"), K32c=("32", "shared"), K64c=("64", "shared"))
C3_BATCHES = {1: ("K16c", "Kfull"), 2: ("K32c", "K64c")}
C3_CONDITIONS = {1: ("po_jepa_full", "po_jepa_no_consistency"), 2: ("po_jepa_full",)}
C3_BASE = ("dyadic", "zero")            # C-2 定下的变体（Jerry 2026-11-19），C-3 只改空间部分
C3_IDENTITY_VARIANT = "K16c"            # 第一批的 3 条 identity 放在这个变体的结果根下（identity 不用模型，和变体无关）
# C-3 补训（Jerry 2026-11-25）：“少动”是 dyadic + 零初始化叠加造成的（G12），改成多段切分 + Xavier，只在 Kfull 上补训 full
C3X_BASE = ("dyadic", "xavier")
C3X_VARIANTS = ("Kfull", "K16c")       # K16c：第一批 dyadic-zero 下 DW、VdP 训练发散，看 Xavier 下还在不在
C3X_CONDITIONS = ("po_jepa_full",)
# 稳定化补训（Jerry 2026-11-30）：主结构 K16c × dyadic-xavier，加 F 的谱范数上限（和可选的阻尼下限）。
# 默认 3 个场景都排：K16c × dyadic-xavier 下 van_der_pol、advection_diffusion 发散过，double_well 在 dyadic-zero 下发散过。
# no_consistency 一起重训：正式训练里所有 PO-JEPA 条件都用稳定化后的结构，验收的“不比 no_cons 差”要同一结构的 no_cons；
# 上一轮 van_der_pol 的 no_cons 评测在滚动里跑飞（求谱失败），也要看稳定化后还在不在。
C3S_BASE = ("dyadic", "xavier")
C3S_VARIANT = "K16c"
C3S_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency")
C3S_CAPS = ("0.5", "1", "2")              # run.py --spectral-cap 里除 none 以外的档
C3S_FLOORS = ("0", "0.02", "0.05", "0.1")  # run.py --damping-floor
ENCODER, AC, UPSTREAM = "../../checkpoints/vjepa2-vitg-fpc64-256.pth", "../../checkpoints/vjepa2-ac-vitg.pt", "../../vjepa2"
V6_REQUIRED = ("c1 必须给 --v6-features：v7 里 200 条的 double_well 读的是 v6 的特征目录（v7 试跑同样），给 v7 试跑用的同一个"
               "绝对路径（v7 交接说明里 V6= 那一行）")


def variant_name(partition, init) -> str:
    return f"{partition}-{init}"


def variant_flags(partition, init) -> str:
    return f"--temporal-partition {partition} --readout-init {init}"


def ds(scene, n) -> str:
    return f"--system {scene} --trajectories {n}"


def long_name(scene) -> str:
    return f"{scene}~horizon={LONG_HORIZON}"


def feats(scene, n, v6_features="") -> str:
    if v6_features and scene == "double_well" and n == 200:
        return shlex.quote(v6_features)
    return f"{FEATURES}/{scene}-{n}"


def long_feats(scene) -> str:
    return f"{LONG_FEATURES}/{long_name(scene)}-{C2['n']}"


def ac_flag(condition) -> str:
    return f" --ac-checkpoint {AC}" if condition == "vjepa2_ac" else ""


def readout_lines(job_root, out, conditions, seeds, *, cross_version, scenes=SCENES):
    """R 段：长时程读出（VPT）和反事实（每个 场景×种子×条件 各 1 条），线性场景加模态对照（只 PO-JEPA 条件）。
    探针和真值在 {OUT}/readout/ 下（b-v7.1 段写，C-2 复用）。cross_version：任务目录是别的代码版本训练的（v7.1）。"""
    n = C2["n"]
    flag = " --cross-version" if cross_version else ""
    lines = [f"# ===== R3 长时程读出、反事实（GPU，{2*len(scenes)*len(seeds)*len(conditions)} 条，互不依赖）====="]
    for s in scenes:
        for seed in seeds:
            for c in conditions:
                common = (f"--job {job_root}/{s}/seed{seed}/{c} --probe {OUT}/readout/probe/{s} "
                          f"--truth {OUT}/readout/truth/{s}.json")
                base = f" --base-features {feats(s, n)}" if cross_version else ""
                lines.append(f"python tools/state_readout.py rollout {common} --features {long_feats(s)} --horizon {LONG_HORIZON}"
                             f"{base}{flag} --output {out}/rollout/{s}/seed{seed}/{c}.json --device cuda:0{ac_flag(c)}")
                lines.append(f"python tools/state_readout.py counterfactual {common} --features {feats(s, n)}{flag} "
                             f"--output {out}/counterfactual/{s}/seed{seed}/{c}.json --device cuda:0{ac_flag(c)}")
    modal = [s for s in scenes if s in MODAL_SCENES]
    po = [c for c in conditions if c.startswith("po_jepa")]
    lines.append(f"# ===== R4 模态频率对照（GPU，{len(modal)*len(seeds)*len(po)} 条；只有线性场景、PO-JEPA 条件；探索性）=====")
    for s in modal:
        for seed in seeds:
            for c in po:
                lines.append(f"python tools/modal_spectrum.py --job {job_root}/{s}/seed{seed}/{c} --features {feats(s, n)}{flag} "
                             f"--output {out}/modal/{s}/seed{seed}/{c}.json --device cuda:0")
    return lines


def b_lines(shards):
    """B 层（方案 §5.2 第 1–3 条）在 v7.1 正式运行的检查点上：只评测，不训练。"""
    n = C2["n"]
    enc = f"--upstream-root {UPSTREAM} --checkpoint {ENCODER}"
    out = f"{OUT}/b-v7.1"
    lines = ["# 前提：v7.1 正式运行（v7 分支）的任务目录在 ../../results-v7/full/v7.1/，检查点还在；特征在 ../../features-v7/。",
             "# 检查点是 v7 分支的代码训练的，读出和模态工具用 --cross-version（addon.v7load，核数据来源和配置快照，不核源码 SHA）。",
             f"# ===== L1 编码长时程测试集（GPU，{len(SCENES)*shards} 条；horizon={LONG_HORIZON}，只编码测试段 200 条 × {LONG_HORIZON+1} 帧）====="]
    for s in SCENES:
        for i in range(shards):
            lines.append(f"python tools/encode_v7.py encode --system {s} --variant horizon={LONG_HORIZON} --trajectories {n} --splits test "
                         f"{enc} --output {long_feats(s)} --device cuda:0 --shard {i}/{shards}")
    lines.append("# ===== L2 汇总编码（CPU）=====")
    for s in SCENES:
        lines.append(f"python tools/encode_v7.py finalize --system {s} --variant horizon={LONG_HORIZON} --trajectories {n} --splits test "
                     f"--output {long_feats(s)}")
    lines.append(f"# ===== R0 动作探针（GPU，{len(SCENES)} 条，每条约 10 分钟）：换动作后真实终点特征和画面变多少（动作信号上限）=====")
    for s in SCENES:
        lines.append(f"python tools/probe_actions.py {ds(s, n)} {enc} --features-root {feats(s, n)} "
                     f"--output {OUT}/readout/probe-actions-{s}.json --device cuda:0")
    lines.append(f"# ===== R1 拟合探针（GPU，{len(SCENES)} 条；主实验缓存的验证段，full 读出约 10 GB 内存）=====")
    for s in SCENES:
        lines.append(f"python tools/state_readout.py fit {ds(s, n)} --features {feats(s, n)} --output {OUT}/readout/probe/{s} --device cuda:0")
    lines.append(f"# ===== R2 真值（CPU，{len(SCENES)} 条；反事实重新仿真）=====")
    for s in SCENES:
        lines.append(f"python tools/state_readout.py truth {ds(s, n)} --features {feats(s, n)} --long-features {long_feats(s)} "
                     f"--horizon {LONG_HORIZON} --output {OUT}/readout/truth/{s}.json")
    lines += readout_lines(RESULTS_V71, out, V71_CONDITIONS, SEEDS_V71, cross_version=True)
    lines += ["# ===== R5 汇总（CPU，1 条）=====",
              f"python tools/summarize_small_validation.py readout --results {out} --actions {OUT}/readout --output {out}/summary"]
    return lines


def c1_lines(v6_features):
    """C-1 筛选（方案 §5.3）：只训 po_jepa_full，4 个变体 × 3 个场景。"""
    n, updates = C1["n"], C1["updates"]
    root = f"{OUT}/c1"
    others = [v for v in VARIANTS if v != DEFAULT_VARIANT]
    lines = ["# 前提：v7 试跑的 200 条特征在 ../../features-v7/<场景>-200（double_well-200 读 --v6-features）。",
             f"# 默认变体 {variant_name(*DEFAULT_VARIANT)} 用 git 里 v7 试跑的标定（configs/calibration/<场景>-200-u2000.yaml），不重标。",
             f"# ===== C 标定（GPU，{len(others)*len(SCENES)} 条；每个非默认变体、每个场景 1 条）====="]
    for v in others:
        for s in SCENES:
            lines.append(f"python run.py calibrate {ds(s, n)} --updates {updates} {variant_flags(*v)} --features-root {feats(s, n, v6_features)} "
                         f"--device cuda:0 --output {root}/calibrate/{variant_name(*v)}/{s}")
    lines.append(f"# ===== C2 检查（GPU，{len(others)} 条；每个非默认变体在 {CHECK_SCENE} 上 1 条：依赖、设备、完整梯度、100 步成本）=====")
    for v in others:
        lines.append(f"python run.py check {ds(CHECK_SCENE, n)} --updates {updates} {variant_flags(*v)} "
                     f"--features-root {feats(CHECK_SCENE, n, v6_features)} --device cuda:0 --output {root}/check/{variant_name(*v)}")
    lines.append(f"# ===== D 训练+评测（GPU，{len(VARIANTS)*len(SCENES)} 条，互不依赖；只训 po_jepa_full）=====")
    for v in VARIANTS:
        for s in SCENES:
            lines.append(f"python run.py run {ds(s, n)} --updates {updates} --seed {SEED} --condition po_jepa_full {variant_flags(*v)} "
                         f"--features-root {feats(s, n, v6_features)} --device cuda:0 --output {root}/{variant_name(*v)}/{s}/seed{SEED}/po_jepa_full")
    lines.append(f"# ===== E 汇总（CPU，{len(VARIANTS)+1} 条）：每个变体一张 v7 汇总表，再出 2×2 对照和 C-2 变体的推荐 =====")
    for v in VARIANTS:
        lines.append(f"python tools/summarize_v7.py --results {root}/{variant_name(*v)} --output {root}/{variant_name(*v)}/summary")
    lines.append(f"python tools/summarize_small_validation.py c1 --results {root} --output {root}/summary")
    return lines


def c2_lines(partition, init):
    """C-2 对照（方案 §5.3）：C-1 定下的变体，5 个条件 + identity，3 个场景。"""
    n, updates = C2["n"], C2["updates"]
    v = (partition, init)
    name = variant_name(*v)
    root = f"{OUT}/c2/{name}"
    flags = variant_flags(*v)
    lines = [f"# 变体 {name}（C-1 汇总推荐，或 Jerry 指定）。前提：b-v7.1 的 R1、R2 已完成（探针和真值），L1–L2 的长时程测试集已编好。",
             f"# matched_transformer、vjepa2_ac_small、vjepa2_ac 不重训，复用 v7.1 种子 {SEED}（E 段先核 identity 和 v7.1 逐位相同）。"]
    if partition == "dyadic":
        lines.append("# 注意：多段切分变体下 po_jepa_rollout_sup 是 2^k 段有真值滚动，和 po_jepa_full 同一串 k（S28d，Jerry 2026-11-17 定）；"
                     "AC 补跑标定的 λ_r 也按 2^k 段标，标定文件里 po_jepa_rollout_sup 一项带 rollout_partition: dyadic，"
                     "没有这个键的旧标定文件会被拒绝。")
    if v != DEFAULT_VARIANT:
        lines.append(f"# ===== C 标定（GPU，{len(SCENES)} 条；本变体的 σ_z、λ_t、λ_s）=====")
        for s in SCENES:
            lines.append(f"python run.py calibrate {ds(s, n)} --updates {updates} {flags} --features-root {feats(s, n)} "
                         f"--device cuda:0 --output {root}/calibrate/{s}")
    else:
        lines.append("# 默认变体：用 git 里 v7.1 的标定（configs/calibration/<场景>-2000-u10000.yaml），不重标。")
    lines.append(f"# ===== AC 补跑标定（GPU，{len(SCENES)} 条；transformer_consistency、fixed_fourier 的 λ，po_jepa_rollout_sup 的 λ_r）=====")
    for s in SCENES:
        lines.append(f"python run.py calibrate-addon {ds(s, n)} --updates {updates} {flags} --features-root {feats(s, n)} "
                     f"--base-calibration local --device cuda:0 --output {root}/calibrate-addon/{s}")
    lines += [f"# ===== C2 检查（GPU，2 条；{CHECK_SCENE}）=====",
              f"python run.py check {ds(CHECK_SCENE, n)} --updates {updates} {flags} --features-root {feats(CHECK_SCENE, n)} "
              f"--device cuda:0 --output {root}/check",
              f"python run.py check-addon {ds(CHECK_SCENE, n)} --updates {updates} {flags} --features-root {feats(CHECK_SCENE, n)} "
              f"--base-calibration local --device cuda:0 --output {root}/check-addon"]
    conditions = (*C2_CONDITIONS, "identity")
    lines.append(f"# ===== D 训练+评测（GPU，{len(SCENES)*len(conditions)} 条，互不依赖；identity 不训练，只作逐位核对）=====")
    for s in SCENES:
        for c in conditions:
            lines.append(f"python run.py run {ds(s, n)} --updates {updates} --seed {SEED} --condition {c} {flags} "
                         f"--features-root {feats(s, n)} --device cuda:0 --output {root}/{s}/seed{SEED}/{c}")
    lines.append(f"# ===== D2 同步数对照（GPU，{len(SCENES)*len(EQUAL_STEP)} 条，只评测）：截到 po_jepa_full 实际训练的步数 =====")
    for s in SCENES:
        for c in EQUAL_STEP:
            lines.append(f"python run.py equal-step {ds(s, n)} --updates {updates} --seed {SEED} --condition {c} {flags} "
                         f"--training-run {root}/{s}/seed{SEED}/{c} --limit-run {root}/{s}/seed{SEED}/po_jepa_full "
                         f"--features-root {feats(s, n)} --device cuda:0 --output {root}/equal-step/{s}/seed{SEED}/{c}")
    lines += readout_lines(root, f"{root}/readout", C2_CONDITIONS, (SEED,), cross_version=False)
    lines += ["# ===== E 汇总（CPU，2 条）：本变体的 v7 汇总表；再和 v7.1（复用的 TF、AC，B 层底数）合起来出方案 §5.4 的验收表 =====",
              f"python tools/summarize_v7.py --results {root} --output {root}/summary --addon-conditions "
              f"{','.join(c for c in C2_CONDITIONS if c not in ('po_jepa_full', 'po_jepa_no_consistency'))}",
              f"python tools/summarize_small_validation.py c2 --results {root} --v7-results {RESULTS_V71} "
              f"--readout {root}/readout --v7-readout {OUT}/b-v7.1 --output {root}/acceptance"]
    return lines


def c3_root(name, base=C3_BASE) -> str:
    return f"{OUT}/c3/{variant_name(*base)}-{name}"


def c3_flags(name, base=C3_BASE) -> str:
    modes, complement = C3_VARIANTS[name]
    return f"{variant_flags(*base)} --modes {modes} --complement {complement}"


def c3_lines(batch):
    """C-3（方案 §4、§6）：每个新变体重标 λ、检查一次，训练 + 评测，第一批另有 identity、同步数对照和 G9 收缩检查。"""
    n, updates = C2["n"], C2["updates"]
    names, conditions = C3_BATCHES[batch], C3_CONDITIONS[batch]
    c2_root = f"{OUT}/c2/{variant_name(*C3_BASE)}"
    lines = [f"# C-3 第 {batch} 批：{', '.join(names)}，都是 C-2 的 {variant_name(*C3_BASE)}（多段切分 + P_out 零初始化），只改空间部分。",
             f"# K16（现模型）和 transformer_consistency 复用 C-2（{c2_root}，不重训）；"
             + ("E 段先核这里的 identity 和 C-2 逐位相同。" if batch == 1 else "复用前提是第一批的 identity 已和 C-2 逐位相同。"),
             "# 前提：b-v7.1 的 R1、R2（探针、真值）和 L1–L2（长时程测试集）已完成；C-2 的任务目录还在。",
             "# 变体：" + "；".join(f"{v} = --modes {C3_VARIANTS[v][0]} --complement {C3_VARIANTS[v][1]}" for v in names),
             f"# ===== C 标定（GPU，{len(names)*len(SCENES)} 条；每个变体每个场景重标 σ_z、λ_t、λ_s）====="]
    for v in names:
        for s in SCENES:
            lines.append(f"python run.py calibrate {ds(s, n)} --updates {updates} {c3_flags(v)} --features-root {feats(s, n)} "
                         f"--device cuda:0 --output {c3_root(v)}/calibrate/{s}")
    lines.append(f"# ===== C2 检查（GPU，{len(names)} 条；每个变体在 {CHECK_SCENE} 上 1 条：依赖、设备、完整梯度、100 步成本）=====")
    for v in names:
        lines.append(f"python run.py check {ds(CHECK_SCENE, n)} --updates {updates} {c3_flags(v)} --features-root {feats(CHECK_SCENE, n)} "
                     f"--device cuda:0 --output {c3_root(v)}/check")
    identity = batch == 1
    count = len(names)*len(SCENES)*len(conditions)+(len(SCENES) if identity else 0)
    lines.append(f"# ===== D 训练+评测（GPU，{count} 条，互不依赖" + ("；identity 不训练，只作和 C-2 的逐位核对" if identity else "") + "）=====")
    for v in names:
        for s in SCENES:
            for c in (*conditions, *(("identity",) if identity and v == C3_IDENTITY_VARIANT else ())):
                lines.append(f"python run.py run {ds(s, n)} --updates {updates} --seed {SEED} --condition {c} {c3_flags(v)} "
                             f"--features-root {feats(s, n)} --device cuda:0 --output {c3_root(v)}/{s}/seed{SEED}/{c}")
    if "po_jepa_no_consistency" in conditions:
        lines.append(f"# ===== D2 同步数对照（GPU，{len(names)*len(SCENES)} 条，只评测）：no_consistency 截到同一变体 po_jepa_full 实际训练的步数 =====")
        for v in names:
            for s in SCENES:
                lines.append(f"python run.py equal-step {ds(s, n)} --updates {updates} --seed {SEED} --condition po_jepa_no_consistency "
                             f"{c3_flags(v)} --training-run {c3_root(v)}/{s}/seed{SEED}/po_jepa_no_consistency "
                             f"--limit-run {c3_root(v)}/{s}/seed{SEED}/po_jepa_full --features-root {feats(s, n)} --device cuda:0 "
                             f"--output {c3_root(v)}/equal-step/{s}/seed{SEED}/po_jepa_no_consistency")
    # R 段：每个变体各自的结果根，两节（R3 读出、R4 模态）合并成一节，各变体的行同时排
    r3, r4 = [], []
    for v in names:
        part = readout_lines(c3_root(v), f"{c3_root(v)}/readout", conditions, (SEED,), cross_version=False)
        split = next(i for i, l in enumerate(part) if l.startswith("# ===== R4"))
        r3 += part[1:split]; r4 += part[split+1:]
    lines.append(f"# ===== R3 长时程读出、反事实（GPU，{len(r3)} 条，互不依赖）=====")
    lines += r3
    lines.append(f"# ===== R4 模态频率对照（GPU，{len(r4)} 条；只有线性场景、PO-JEPA 条件；探索性；方案 B 只对照前 16 个模态）=====")
    lines += r4
    if batch == 1:
        lines.append(f"# ===== G9 收缩检查（GPU，{len(names)*len(SCENES)*len(conditions)} 条，只评测；tools/shrinkage_check.py，和 C-2 的 G9 同一口径）=====")
        for v in names:
            for s in SCENES:
                for c in conditions:
                    lines.append(f"python tools/shrinkage_check.py --job {c3_root(v)}/{s}/seed{SEED}/{c} --probe {OUT}/readout/probe/{s} "
                                 f"--truth {OUT}/readout/truth/{s}.json --features {feats(s, n)} "
                                 f"--output {c3_root(v)}/shrinkage/{s}/seed{SEED}/{c}.json --device cuda:0")
    lines.append(f"# ===== E 汇总（CPU，{len(names)+1} 条）：每个变体一张 v7 汇总表；再和 C-2（K16、TF+一致性）合起来出方案 §5 的判据表 =====")
    for v in names:
        lines.append(f"python tools/summarize_v7.py --results {c3_root(v)} --output {c3_root(v)}/summary")
    lines.append(f"python tools/summarize_small_validation.py c3 --results {OUT}/c3 --c2-results {c2_root} --output {OUT}/c3/summary")
    return lines


def c3x_lines():
    """C-3 补训（Jerry 2026-11-25）：dyadic-xavier 下 Kfull、K16c 各 3 个场景 1 条 po_jepa_full，和 C-3 第一批同一套段（不排 identity、D2）。
    Kfull 确认“少动”修法；K16c 看第一批 dyadic-zero 下 DW、VdP 的训练发散在 Xavier 下是否还在（导师要 K 跨网格相同，K16c 是主候选）。
    结果根 {OUT}/c3/dyadic-xavier-<变体>；变体后缀 ~dyadic~Kfull、~dyadic~K16c，标定文件和第一批的 ~dyadic~zeroinit~* 分开。"""
    n, updates = C2["n"], C2["updates"]
    base, names = C3X_BASE, C3X_VARIANTS
    lines = [f"# C-3 补训：{', '.join(names)} × {variant_name(*base)}（多段切分 + P_out Xavier 初始化，Jerry 2026-11-25 定的“少动”修法），"
             "只训 po_jepa_full。",
             "# 变体：" + "；".join(f"{v} = --modes {C3_VARIANTS[v][0]} --complement {C3_VARIANTS[v][1]}" for v in names),
             f"# 对照复用、不重训：no_cons 和 dyadic-zero 的 full 在 {OUT}/c3/{variant_name(*C3_BASE)}-<变体>（C-3 第一批），"
             f"TF+一致性和 K16 在 {OUT}/c2/{variant_name(*C3_BASE)}（C-2）。",
             "# 前提：b-v7.1 的 R1、R2（探针、真值）和 L1–L2（长时程测试集）已完成。",
             f"# ===== C 标定（GPU，{len(names)*len(SCENES)} 条；每个变体每个场景重标 σ_z、λ_t、λ_s）====="]
    for v in names:
        for s in SCENES:
            lines.append(f"python run.py calibrate {ds(s, n)} --updates {updates} {c3_flags(v, base)} --features-root {feats(s, n)} "
                         f"--device cuda:0 --output {c3_root(v, base)}/calibrate/{s}")
    lines.append(f"# ===== C2 检查（GPU，{len(names)} 条；每个变体在 {CHECK_SCENE} 上 1 条：依赖、设备、完整梯度、100 步成本）=====")
    for v in names:
        lines.append(f"python run.py check {ds(CHECK_SCENE, n)} --updates {updates} {c3_flags(v, base)} "
                     f"--features-root {feats(CHECK_SCENE, n)} --device cuda:0 --output {c3_root(v, base)}/check")
    lines.append(f"# ===== D 训练+评测（GPU，{len(names)*len(SCENES)*len(C3X_CONDITIONS)} 条，互不依赖）=====")
    for v in names:
        for s in SCENES:
            for c in C3X_CONDITIONS:
                lines.append(f"python run.py run {ds(s, n)} --updates {updates} --seed {SEED} --condition {c} {c3_flags(v, base)} "
                             f"--features-root {feats(s, n)} --device cuda:0 --output {c3_root(v, base)}/{s}/seed{SEED}/{c}")
    r3, r4 = [], []
    for v in names:
        part = readout_lines(c3_root(v, base), f"{c3_root(v, base)}/readout", C3X_CONDITIONS, (SEED,), cross_version=False)
        split = next(i for i, l in enumerate(part) if l.startswith("# ===== R4"))
        r3 += part[1:split]; r4 += part[split+1:]
    lines.append(f"# ===== R3 长时程读出、反事实（GPU，{len(r3)} 条，互不依赖）=====")
    lines += r3
    lines.append(f"# ===== R4 模态频率对照（GPU，{len(r4)} 条；只有线性场景、PO-JEPA 条件；探索性）=====")
    lines += r4
    lines.append(f"# ===== G9 收缩检查（GPU，{len(names)*len(SCENES)*len(C3X_CONDITIONS)} 条，只评测；tools/shrinkage_check.py，"
                 "和 C-2、C-3 的 G9 同一口径）=====")
    for v in names:
        root = c3_root(v, base)
        for s in SCENES:
            for c in C3X_CONDITIONS:
                lines.append(f"python tools/shrinkage_check.py --job {root}/{s}/seed{SEED}/{c} --probe {OUT}/readout/probe/{s} "
                             f"--truth {OUT}/readout/truth/{s}.json --features {feats(s, n)} "
                             f"--output {root}/shrinkage/{s}/seed{SEED}/{c}.json --device cuda:0")
    lines.append(f"# ===== E 汇总（CPU，{len(names)} 条）：每个变体一张 v7 汇总表（和第一批、C-2 的对照由回传分析做）=====")
    for v in names:
        lines.append(f"python tools/summarize_v7.py --results {c3_root(v, base)} --output {c3_root(v, base)}/summary")
    return lines


def c3s_name(cap, floor) -> str:
    """稳定化变体的目录名后缀，和 summarize_small_validation.variant_label 同一写法：-sn1、-sn1-gf0.05。"""
    return f"-sn{cap}"+(f"-gf{floor}" if floor != "0" else "")


def c3s_lines(cap="1", floor="0", scenes=SCENES, conditions=C3S_CONDITIONS, seeds=(SEED,), reuse_calibration=False):
    """稳定化补训（Jerry 2026-11-30）：K16c × dyadic-xavier × --spectral-cap <cap>（× --damping-floor <floor>）。
    结果根 {OUT}/c3/dyadic-xavier-K16c-sn<cap>[-gf<floor>]；标定文件后缀 ~dyadic~K16c~sn<cap>[~gf<floor>]，和不稳定化的分开。
    标定只用种子 1703、各条件各种子共用；D 段每个 场景 × 种子 × 条件 1 条；有 no_consistency 时加同步数对照。
    reuse_calibration：加种子用的第二份任务文件，不排 C、C2（沿用同一变体第一份任务文件标好的 λ），其余相同、写进同一个结果根。"""
    if cap not in C3S_CAPS or floor not in C3S_FLOORS:
        raise ValueError(f"--spectral-cap 只能是 {C3S_CAPS}，--damping-floor 只能是 {C3S_FLOORS}")
    if not scenes or not set(scenes) <= set(SCENES) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--scenes 只能是不重复的 {SCENES}")
    if not conditions or not set(conditions) <= set(C3S_CONDITIONS) or len(set(conditions)) != len(conditions):
        raise ValueError(f"--conditions 只能是不重复的 {C3S_CONDITIONS}")
    if "po_jepa_full" not in conditions:
        raise ValueError("--conditions 必须含 po_jepa_full（同步数对照和验收都以它为准）")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的预登记种子 {SEEDS_V71}")
    scenes = tuple(s for s in SCENES if s in scenes)
    conditions = tuple(c for c in C3S_CONDITIONS if c in conditions)
    seeds = tuple(sorted(seeds))
    n, updates = C2["n"], C2["updates"]
    modes, complement = C3_VARIANTS[C3S_VARIANT]
    flags = (f"{variant_flags(*C3S_BASE)} --modes {modes} --complement {complement} --spectral-cap {cap}"
             + (f" --damping-floor {floor}" if floor != "0" else ""))
    root = f"{OUT}/c3/{variant_name(*C3S_BASE)}-{C3S_VARIANT}{c3s_name(cap, floor)}"
    check_scene = CHECK_SCENE if CHECK_SCENE in scenes else scenes[0]
    lines = [f"# 稳定化补训：{C3S_VARIANT} × {variant_name(*C3S_BASE)} × F 谱范数上限 {cap}"
             + (f" × 阻尼下限 {floor}" if floor != "0" else "（不加阻尼下限）") + "；Jerry 2026-11-30 定的主结构，新口径。",
             f"# 场景 {', '.join(scenes)}；条件 {', '.join(conditions)}；种子 {', '.join(map(str, seeds))}。",
             "# 遇到 gradients ... non-finite 就是模型发散，不用查硬件：记下步数，其他任务照跑。",
             "# 前提：b-v7.1 的 R1、R2（探针、真值）和 L1–L2（长时程测试集）已完成。"]
    if reuse_calibration:
        lines.append("# 不排标定和检查：沿用同一变体第一份任务文件（不带 --reuse-calibration 的那份）的 C 段标好的 λ，"
                     "那份的 C 段跑完之后才能跑这一份；没标定时训练会拒跑。")
    else:
        lines.append(f"# ===== C 标定（GPU，{len(scenes)} 条；每个场景重标 σ_z、λ_t、λ_s，各条件各种子共用）=====")
        for s in scenes:
            lines.append(f"python run.py calibrate {ds(s, n)} --updates {updates} {flags} --features-root {feats(s, n)} "
                         f"--device cuda:0 --output {root}/calibrate/{s}")
        lines += [f"# ===== C2 检查（GPU，1 条；{check_scene}：依赖、设备、完整梯度、100 步成本）=====",
                  f"python run.py check {ds(check_scene, n)} --updates {updates} {flags} --features-root {feats(check_scene, n)} "
                  f"--device cuda:0 --output {root}/check"]
    lines.append(f"# ===== D 训练+评测（GPU，{len(scenes)*len(seeds)*len(conditions)} 条，互不依赖）=====")
    for s in scenes:
        for seed in seeds:
            for c in conditions:
                lines.append(f"python run.py run {ds(s, n)} --updates {updates} --seed {seed} --condition {c} {flags} "
                             f"--features-root {feats(s, n)} --device cuda:0 --output {root}/{s}/seed{seed}/{c}")
    if "po_jepa_no_consistency" in conditions:
        lines.append(f"# ===== D2 同步数对照（GPU，{len(scenes)*len(seeds)} 条，只评测）：no_consistency 截到 po_jepa_full 实际训练的步数 =====")
        for s in scenes:
            for seed in seeds:
                lines.append(f"python run.py equal-step {ds(s, n)} --updates {updates} --seed {seed} --condition po_jepa_no_consistency "
                             f"{flags} --training-run {root}/{s}/seed{seed}/po_jepa_no_consistency "
                             f"--limit-run {root}/{s}/seed{seed}/po_jepa_full --features-root {feats(s, n)} --device cuda:0 "
                             f"--output {root}/equal-step/{s}/seed{seed}/po_jepa_no_consistency")
    part = readout_lines(root, f"{root}/readout", conditions, seeds, cross_version=False, scenes=scenes)
    split = next(i for i, l in enumerate(part) if l.startswith("# ===== R4"))
    lines += part[:split]
    if len(part) > split+1:   # 只有排了线性场景（advection_diffusion）才有 R4
        lines += part[split:]
    lines.append(f"# ===== G9 收缩检查（GPU，{len(scenes)*len(seeds)*len(conditions)} 条，只评测；tools/shrinkage_check.py，"
                 "和 C-2、C-3 的 G9 同一口径）=====")
    for s in scenes:
        for seed in seeds:
            for c in conditions:
                lines.append(f"python tools/shrinkage_check.py --job {root}/{s}/seed{seed}/{c} --probe {OUT}/readout/probe/{s} "
                             f"--truth {OUT}/readout/truth/{s}.json --features {feats(s, n)} "
                             f"--output {root}/shrinkage/{s}/seed{seed}/{c}.json --device cuda:0")
    lines += ["# ===== E 汇总（CPU，1 条）：本变体的 v7 汇总表（和不稳定化的 K16c、C-2 的对照由回传分析做）=====",
              f"python tools/summarize_v7.py --results {root} --output {root}/summary"]
    return lines


# ---------- 统一补训 c3-supp（INV + STAB + SEG，2026-11-30）----------
# 批号（统一方案 §4.2、§5）：W = 第一波（单独一份任务文件；2026-11-30 晚起不再用来定上限，是不管结构怎么定都要跑的那一小份）；CO = 第一波两个上限都失败时，等 Jerry 期间先跑的
# “只开上限”full × 3（单独一份文件，命令和第一批里的逐字相同）；1、2 必跑，第一批先跑“只开上限”和互逆 no_cons 6 条（初判关卡），
# 再跑 2×2 剩下的 9 条；第三批看第一批结果二选一：3a = 分段真值有竞争力
# （-st1 加种子、TF + 真值），3b = 明显更差（只在卡空着时跑“只开互逆”）。1、2、3a、3b 的上限按第一波定下的 c 出（--cap c）。
# BE（2026-11-30，统一方案第二阶段，`unified-plan/2026-11-30_bounded-expansion-design.md` §6；用哪一套等 Jerry 的卡）：
# WB = 新第一波：限放大结构 BE（互逆 b + ~be）的 full × 3 场景，加“互逆 + 上限 1、不带 BE”的 full × 3 场景作对照（和 W 的上限 1
# 那 3 条逐字相同），加和结构无关的 TF+一致性 6 条（和 W 的逐字相同）；WBc = 第二波：BE-c（互逆 b + ~bec，β_max = 2）的 full × 3
# 场景，作“连接看不看内容”的消融。两者都单独一份任务文件。第一波之后各批（1、2、3a、3b）的主结构换成 BE 要等第一波按设计文档
# §6 的规则判完，另出（这里还是互逆 + 上限 c 的写法）。
SUPP_BATCHES = ("W", "CO", "WB", "WBc", "1", "2", "3a", "3b")
SUPP_ALONE = ("W", "CO", "WB", "WBc")   # 各自单独一份任务文件：W = 第一波；CO = 第一波两个上限都失败、等 Jerry 时先跑的“只开上限”3 条；
                                        # WB、WBc = 限放大结构的第一波、第二波
SUPP_CAPS = ("1", "0.5")        # 第一波固定有 1，0.5 要 Jerry 同意加跑；其余各批二选一
SUPP_OUT = f"{OUT}/c3-supp"     # 统一补训的结果根都在这个目录下（各变体一个子目录）
SUPP_DW_VDP = ("double_well", "van_der_pol")
SUPP_EXTRA_SEEDS = (1704, 1705)
# TF 对照沿用 C-2 的变体（dyadic-zero、K=16 截断）：TF 的结构和这几个 PO-JEPA 开关无关，λ 是 C-2 在同一个克隆里标的补跑标定
# （configs/calibration/addon/<场景>-2000-u10000~dyadic~zeroinit.yaml，不在 git 里）。种子 1703 的 TF-cons 不直接复用 C-2 的检查点：
# 复用要先过新代码下的等价性核对（统一方案 §5），这里改为在 DW、VdP 上用新代码重训，AD 仍只作参考。
# INV-fix1（Codex INV1 第 2 条）：每条命令把十个变体开关全部写出来，关着的也写（off、0、none）。run.py 对没写的开关沿用
# 同名环境变量，省略就可能被机器上残留的 PO_JEPA_* 改成别的变体、写进名不副实的目录；写全后环境变量和参数不同，run.py 在
# 启动前就报错。TF 对照的结构默认值（K = 16 截断、不保留补空间）也写明。
SUPP_TF_FLAGS = ("--temporal-partition dyadic --readout-init zero --modes 16 --complement none --time-weight-scale 1 "
                 "--space-weight-scale 1 --spectral-cap none --damping-floor 0 --readout-inverse off --bounded-expansion off")
SUPP_INV_ONLY = ("b", "none", False, "off")
# BE：限放大结构的两个变体（互逆 b，不开谱上限：BE 自带固定上限，两者互斥）
SUPP_BE = ("b", "none", False, "be")
SUPP_BEC = ("b", "none", False, "bec")


def supp_main(cap, segment=False):
    """主变体：互逆 b + 上限 cap；segment=True 是同变体加分段真值。变体是 (inverse, cap, segment, bounded)。"""
    return ("b", cap, segment, "off")


def supp_cap_only(cap):
    """“只开上限不开互逆”。"""
    return ("off", cap, False, "off")


def supp_root(inverse, cap, segment, bounded="off") -> str:
    """PO-JEPA 补训的结果根：c3-supp/dyadic-<invb | xavier>-K16c[-sn<c>][-be | -bec][-st1]（目录名和
    summarize_small_validation.variant_label 同一写法；互逆时 P_out 不再是独立的 Xavier 初始化，第二段写 invb）。放在 c3-supp/ 下：
    “只开上限”的根名和 c3-stab 的 c3/dyadic-xavier-K16c-sn1 相同，同放 c3/ 会和 c3-stab 已经写下的目录（标定、第 0 步的测速）混在一起。"""
    return (f"{SUPP_OUT}/dyadic-{'inv'+inverse if inverse != 'off' else 'xavier'}-K16c"
            + (f"-sn{cap}" if cap != "none" else "")+(f"-{bounded}" if bounded != "off" else "")+("-st1" if segment else ""))


def supp_flags(inverse, cap, segment, bounded="off") -> str:
    """同一结果根的 run.py 变体参数，十一个开关全部写出（关着的也写，见 SUPP_TF_FLAGS 上的说明）。互逆时 --readout-init 仍写
    xavier（默认值，不进变体后缀；P_out 由互逆参数化给出，这个开关不起作用）。"""
    return ("--temporal-partition dyadic --readout-init xavier --modes 16 --complement shared --time-weight-scale 1 "
            f"--space-weight-scale 1 --spectral-cap {cap} --damping-floor 0 --readout-inverse {inverse} "
            f"--segment-truth {1 if segment else 0} --bounded-expansion {bounded}")


def supp_cells(batch, caps):
    """一批的 (变体, 条件, 种子, 场景) 列表；变体是 (inverse, cap, segment, bounded) 或 "tf" / "tf-st1"（TF 对照）。
    caps：第一波是一到两个上限（先 1 后 0.5），其余各批是定下的那一个；WB 是对照的上限 1，WBc 不用。
    TF 的命令和上限、结构无关，第一波（W、WB）和第二批逐字相同。"""
    tf = ("tf", "transformer_consistency", (SEED, *SUPP_EXTRA_SEEDS), SUPP_DW_VDP)
    if batch == "W":     # PO-JEPA 排在前面：run_jobs 按段内顺序（同优先级）派卡，2 卡 × 3 时 6 条 PO-JEPA 先占满
        return [(supp_main(c), "po_jepa_full", (SEED,), SCENES) for c in caps]+[tf]
    if batch == "WB":    # BE 排最前，然后是对照（互逆 + 上限 1，和 W 的那 3 条逐字相同），再是 TF
        return [(SUPP_BE, "po_jepa_full", (SEED,), SCENES), (supp_main("1"), "po_jepa_full", (SEED,), SCENES), tf]
    if batch == "WBc":
        return [(SUPP_BEC, "po_jepa_full", (SEED,), SCENES)]
    (cap,) = caps
    main, main_st = supp_main(cap), supp_main(cap, True)
    if batch == "CO":
        return [(supp_cap_only(cap), "po_jepa_full", (SEED,), SCENES)]
    if batch == "1":     # 前 9 条是初判关卡那一组（full × 3 是第一波的，会跳过），后 9 条是 2×2 剩下的格；supp_lines 在第 9 条处分段
        return [(main, "po_jepa_full", (SEED,), SCENES), (supp_cap_only(cap), "po_jepa_full", (SEED,), SCENES),
                (main, "po_jepa_no_consistency", (SEED,), SCENES), (main, "po_jepa_space_only", (SEED,), SCENES),
                (main_st, "po_jepa_space_only", (SEED,), SCENES), (main_st, "po_jepa_full", (SEED,), SCENES)]
    if batch == "2":
        return [(main, "po_jepa_full", SUPP_EXTRA_SEEDS, SCENES), (main, "po_jepa_no_consistency", SUPP_EXTRA_SEEDS, SUPP_DW_VDP), tf]
    if batch == "3a":
        return [(main_st, "po_jepa_full", SUPP_EXTRA_SEEDS, SUPP_DW_VDP), (main_st, "po_jepa_space_only", SUPP_EXTRA_SEEDS, SUPP_DW_VDP),
                ("tf-st1", "transformer_consistency", (SEED,), SCENES)]
    return [(SUPP_INV_ONLY, "po_jepa_full", (SEED,), SCENES)]


def supp_lines(batches, caps):
    """统一补训的任务文件（Jerry 2026-11-30；GPU_TASKS.md §8l）。段名带批号前缀（W-C、B1-C、B1-D …、B3a-D）；run_jobs 按段名、
    序号和命令记完成，带上后一批重新生成同名任务文件时，前面批次已完成的命令会跳过；另一份任务文件里已经跑完的命令
    （第一波和其余各批重合的那些），run_jobs 看到结果目录已完成也会跳过。
    标定：每个不带 -st1 的 PO-JEPA 结果根在第一次出现的那一批标一次（3 个场景）并检查一次；-st1 的根不标定，沿用同名不带 -st1
    根的标定文件（分段真值不进标定文件名），那一份在第一批里已标（第一波标过的互逆根，第一批里会跳过）。TF 两个根用 C-2 克隆里的补跑标定。
    读出（R3）和收缩检查（G9）只覆盖 P1（第一批互逆 b 的 2×2 四格和 no_cons）的 DW、VdP。"""
    batches, caps = tuple(batches), tuple(caps)
    if not batches or not set(batches) <= set(SUPP_BATCHES) or len(set(batches)) != len(batches):
        raise ValueError(f"--batches 只能是不重复的 {', '.join(SUPP_BATCHES)}")
    if set(SUPP_ALONE) & set(batches) and len(batches) != 1:
        raise ValueError("W（第一波）、CO（只开上限 3 条）、WB、WBc（限放大结构的第一、二波）各自单独出一份任务文件，不和其他批号一起写")
    if batches == ("WBc",):
        if caps:
            raise ValueError("WBc（BE-c 的 3 条）不用谱上限：不写 --cap")
    elif not caps or not set(caps) <= set(SUPP_CAPS) or len(set(caps)) != len(caps):
        raise ValueError(f"--cap 只能是 {' 或 '.join(SUPP_CAPS)}（第一波可以写 1,0.5）")
    if batches == ("WBc",):
        pass
    elif batches == ("WB",):
        if caps != ("1",):
            raise ValueError("WB（限放大结构的第一波）的对照是“互逆 + 上限 1、不带 BE”：--cap 1")
    elif "W" in batches:
        if "1" not in caps:
            raise ValueError("第一波必须有上限 1（0.5 是 Jerry 同意加跑的对照）：--cap 1 或 --cap 1,0.5")
        caps = tuple(sorted(caps, key=SUPP_CAPS.index))       # 先 1 后 0.5：后加 0.5 重新生成时，上限 1 的命令序号不变
    elif len(caps) != 1:
        raise ValueError("第一批起只用第一波定下的那一个上限：--cap 1 或 --cap 0.5")
    if {"3a", "3b"} <= set(batches):
        raise ValueError("第三批二选一：3a（分段真值有竞争力）和 3b（只开互逆）不能同时出")
    if {"3a", "3b"} & set(batches) and "1" not in batches:
        raise ValueError("第三批沿用第一批标的 λ：要出第三批也要带第一批（已经跑完的段 run_jobs 会跳过）")
    batches = tuple(sorted(batches, key=SUPP_BATCHES.index))
    n, updates = C2["n"], C2["updates"]
    if batches == ("W",):
        lines = [f"# 统一补训第一波：K16c、多段切分、{n} 条 × {updates} 步、阻尼下限 0；读入读出互逆 b 加 F 谱范数上限 "
                 f"{' 和 '.join(caps)} 的 po_jepa_full × 3 场景（种子 1703），另加和上限无关的 TF+一致性 6 条。",
                 "# 不管 Jerry 最后定哪种结构都要跑（采用限放大结构时它们是对照，否则是主结构的第一批）；跑完等 Jerry 给下一步，不自己往下出。",
                 "# 遇到 gradients ... non-finite 就是模型发散，不用查硬件：记下步数，其他任务照跑。",
                 "# 前提：b-v7.1 的 R1、R2（探针、真值）已完成；TF 要在跑过 C-2 的克隆里跑（用 C-2 的 dyadic-zero 补跑标定）。"]
    elif batches == ("WB",):
        lines = [f"# 统一补训第一波（限放大结构版，设计文档 §6）：K16c、多段切分、{n} 条 × {updates} 步、阻尼下限 0；读入读出互逆 b 加"
                 "限放大结构 BE（注意力只按相对位置连接并列归一、非线性项增益和阻尼绑定、A 不读输入均值）的 po_jepa_full × 3 场景，"
                 "对照是互逆 b 加 F 谱范数上限 1、不带 BE 的 po_jepa_full × 3 场景（种子 1703），另加和结构无关的 TF+一致性 6 条。",
                 "# 遇到 gradients ... non-finite 就是模型发散，不用查硬件：记下步数，其他任务照跑。BE 的 stability.json 里 bounded_expansion 一节"
                 "的 latent_bound_exceeded 是 true 时按命题不该发生，回传时标出来。",
                 "# 前提：b-v7.1 的 R1、R2（探针、真值）已完成；TF 要在跑过 C-2 的克隆里跑（用 C-2 的 dyadic-zero 补跑标定）。"
                 "对照和 TF 的命令和第一波 W 的逐字相同，W 跑过的会跳过。"]
    elif batches == ("WBc",):
        lines = [f"# 统一补训第二波（限放大结构版，设计文档 §6）：BE-c（打分加有界的内容项，β_max = 2）的 po_jepa_full × 3 场景（种子 1703），"
                 f"K16c、多段切分、{n} 条 × {updates} 步、读入读出互逆 b、不开谱上限；作“连接看不看内容”的消融。",
                 "# 遇到 gradients ... non-finite 就是模型发散，不用查硬件：记下步数，其他任务照跑。",
                 "# 前提：b-v7.1 的 R1、R2（探针、真值）已完成。"]
    elif batches == ("CO",):
        lines = [f"# 统一补训：第一波两个上限都失败、等 Jerry 期间先跑的“只开上限不开互逆”po_jepa_full × 3 场景（上限 {caps[0]}，种子 1703）；"
                 f"K16c、多段切分、{n} 条 × {updates} 步、阻尼下限 0。命令和第一批里的逐字相同，之后出第一批时会跳过。",
                 "# 遇到 gradients ... non-finite 就是模型发散，不用查硬件：记下步数，其他任务照跑。",
                 "# 前提：b-v7.1 的 R1、R2（探针、真值）已完成。"]
    else:
        lines = [f"# 统一补训（第 {'、'.join(batches)} 批，上限 {caps[0]}）：K16c、多段切分、{n} 条 × {updates} 步、阻尼下限 0；"
                 f"Jerry 2026-11-30 定的方案一（读入读出互逆 b）加最小稳定化（F 谱范数上限 {caps[0]}，按第一波定下）；"
                 "分段真值监督（-st1）是待测的开关，不进主方法。",
                 "# 遇到 gradients ... non-finite 就是模型发散，不用查硬件：记下步数，其他任务照跑。和第一波重合的命令（结果已完成）会跳过。",
                 "# 前提：b-v7.1 的 R1、R2（探针、真值）已完成；第一波已跑完；第二、三批的 TF 要在跑过 C-2 的克隆里跑（用 C-2 的 dyadic-zero 补跑标定）。"]
    calibrated = set()
    def root_of(variant):
        return f"{SUPP_OUT}/dyadic-zero-tf"+("-st1" if variant == "tf-st1" else "") if isinstance(variant, str) else supp_root(*variant)
    def flags_of(variant):
        return SUPP_TF_FLAGS+(" --segment-truth 1" if variant == "tf-st1" else " --segment-truth 0") if isinstance(variant, str) else supp_flags(*variant)
    for batch in batches:
        part = batch if batch in SUPP_ALONE else f"B{batch}"
        cells = supp_cells(batch, caps)
        bases = list(dict.fromkeys((v[0], v[1], False, v[3]) for v, *_ in cells if not isinstance(v, str)))
        bases = [v for v in bases if v not in calibrated and not (caps and v == supp_main(caps[0]) and batch not in ("W", "WB", "1"))]
        if bases:
            lines.append(f"# ===== {part}-C 标定和检查（GPU，{len(bases)*(len(SCENES)+1)} 条；{len(bases)} 个变体 × 3 场景重标 σ_z、λ_t、λ_s，"
                         "各条件各种子共用，同名 -st1 根也用它）=====")
            for v in bases:
                for sc in SCENES:
                    lines.append(f"python run.py calibrate {ds(sc, n)} --updates {updates} {supp_flags(*v)} --features-root {feats(sc, n)} "
                                 f"--device cuda:0 --output {supp_root(*v)}/calibrate/{sc}")
                lines.append(f"python run.py check {ds(CHECK_SCENE, n)} --updates {updates} {supp_flags(*v)} "
                             f"--features-root {feats(CHECK_SCENE, n)} --device cuda:0 --output {supp_root(*v)}/check")
                calibrated.add(v)
        jobs = [(v, c, seed, sc) for v, c, seeds, scenes in cells for sc in scenes for seed in seeds]
        def run_line(v, c, seed, sc):
            return (f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {flags_of(v)} "
                    f"--features-root {feats(sc, n)} --device cuda:0 --output {root_of(v)}/{sc}/seed{seed}/{c}")
        gate = 9 if batch == "1" else len(jobs)     # 第一批：前 9 条（含第一波已跑的 full × 3）一段，跑完先回传、初判互逆留不留
        if batch == "1":
            lines.append(f"# ===== {part}-D 训练+评测（GPU，{gate} 条，互不依赖）：初判关卡那一组 = 互逆 full × 3（第一波已跑，跳过）、"
                         "只开上限 full × 3、互逆 no_cons × 3；这一段和后面的 D2、G 跑完后先回传状态表和 summary-B1-gate =====")
        else:
            lines.append(f"# ===== {part}-D 训练+评测（GPU，{len(jobs)} 条，互不依赖）=====")
        lines += [run_line(*job) for job in jobs[:gate]]
        trained = {(v, c, seed, sc) for v, c, seed, sc in jobs}
        pairs = [(v, seed, sc) for v, c, seed, sc in jobs if c == "po_jepa_no_consistency" and (v, "po_jepa_full", seed, sc) in trained]
        if pairs:
            lines.append(f"# ===== {part}-D2 同步数对照（GPU，{len(pairs)} 条，只评测）：no_consistency 截到 po_jepa_full 实际训练的步数 =====")
            for v, seed, sc in pairs:
                root = root_of(v)
                lines.append(f"python run.py equal-step {ds(sc, n)} --updates {updates} --seed {seed} --condition po_jepa_no_consistency "
                             f"{flags_of(v)} --training-run {root}/{sc}/seed{seed}/po_jepa_no_consistency "
                             f"--limit-run {root}/{sc}/seed{seed}/po_jepa_full --features-root {feats(sc, n)} --device cuda:0 "
                             f"--output {root}/equal-step/{sc}/seed{seed}/po_jepa_no_consistency")
        if batch == "1":
            gate_roots = list(dict.fromkeys(root_of(v) for v, *_ in jobs[:gate]))
            lines.append(f"# ===== {part}-G 初判关卡的汇总（CPU，{len(gate_roots)} 条）：互逆根和只开上限根各出一份 summary-B1-gate，"
                         "回传后由 Jerry 决定互逆条目还跑不跑（统一方案 §5）=====")
            lines += [f"python tools/summarize_v7.py --results {r} --output {r}/summary-{part}-gate" for r in gate_roots]
            lines.append(f"# ===== {part}-D3 训练+评测（GPU，{len(jobs)-gate} 条，互不依赖）：2×2 剩下的格 = 互逆 space_only、"
                         "space_only + 分段真值、full + 分段真值 =====")
            lines += [run_line(*job) for job in jobs[gate:]]
        p1 = (supp_main(caps[0]), supp_main(caps[0], True)) if caps else ()
        read = [(v, c, seed, sc) for v, c, seed, sc in jobs if batch == "1" and v in p1 and sc in SUPP_DW_VDP]
        if read:   # 读出和收缩检查只覆盖 P1 的 DW、VdP（统一方案 §5）
            lines.append(f"# ===== {part}-R3 长时程读出、反事实（GPU，{2*len(read)} 条，互不依赖）=====")
            for v, c, seed, sc in read:
                root = root_of(v)
                common = f"--job {root}/{sc}/seed{seed}/{c} --probe {OUT}/readout/probe/{sc} --truth {OUT}/readout/truth/{sc}.json"
                lines.append(f"python tools/state_readout.py rollout {common} --features {long_feats(sc)} --horizon {LONG_HORIZON} "
                             f"--output {root}/readout/rollout/{sc}/seed{seed}/{c}.json --device cuda:0")
                lines.append(f"python tools/state_readout.py counterfactual {common} --features {feats(sc, n)} "
                             f"--output {root}/readout/counterfactual/{sc}/seed{seed}/{c}.json --device cuda:0")
            lines.append(f"# ===== {part}-G9 收缩检查（GPU，{len(read)} 条，只评测；tools/shrinkage_check.py，和 C-2、C-3 的 G9 同一口径）=====")
            for v, c, seed, sc in read:
                root = root_of(v)
                lines.append(f"python tools/shrinkage_check.py --job {root}/{sc}/seed{seed}/{c} --probe {OUT}/readout/probe/{sc} "
                             f"--truth {OUT}/readout/truth/{sc}.json --features {feats(sc, n)} "
                             f"--output {root}/shrinkage/{sc}/seed{seed}/{c}.json --device cuda:0")
        roots = list(dict.fromkeys(root_of(v) for v, *_ in cells))
        lines.append(f"# ===== {part}-E 汇总（CPU，{len(roots)} 条）：本批涉及的结果根各重出一份 v7 汇总表（各根之间、和 C-2/C-3 的对照由回传分析做）=====")
        lines += [f"python tools/summarize_v7.py --results {r} --output {r}/summary-{part}" for r in roots]
    return lines


# ---------- 规模阶梯（2026-12-04，SCALE；GPU_TASKS.md §8o，SCALE_LADDER_RUNBOOK.md）----------
# 每档四段：S<档>-C 标定、S<档>-C2 检查（读标定，所以另起一段）、S<档>-D 训练、S<档>-E 汇总。
# Jerry 12-04 14:27 卡上定：100 万 / 300 万 / 1000 万 / 3000 万 × {我们 full、同规模 TF} × 场景（先 VdP、DW，AD 后补）× 1 种子，
# 微批 32、2 万步（--updates 20000），用导师和机哥的卡。档位的宽度和 TF 形状在 configs/train/scale.yaml。
# 同规模 TF 是 matched_transformer（预登记规则选的普通 TF，不带一致性项，不要补跑标定），和 po_jepa_full 同一个变体、同一个结果根，
# summarize_v7 直接出两者的配对比较。每条命令把十一个变体开关和 --scale 全部写出（关着的也写，见 SUPP_TF_FLAGS 上的说明）。
SCALE_TIERS = ("1m", "3m", "10m", "30m")
SCALE_SCENES = ("van_der_pol", "double_well")
SCALE_CONDITIONS = ("po_jepa_full", "matched_transformer")
# Jerry 12-04 20:06 UTC 卡上定（排查清单 N1 甲）：1m 档在 VdP、DW 各加 1 条 po_jepa_no_consistency（同一变体、同一结果根、同一份标定），
# 用来分清阶梯上如果输给 TF，是结构上限低还是一致性拖了画图部分。每个场景只加 1 条：用本次任务文件的第一个种子。其余档位、条目不变。
SCALE_NO_CONSISTENCY = dict(tiers=("1m",), scenes=("van_der_pol", "double_well"))
SCALE_OUT = "../../results-scale-ladder"
SCALE_TRAINING = dict(n=2000, updates=20000)
# LSCORE（Jerry 2026-12-05 13:50 UTC 卡上定，AUDIT1 #14/#17/#21）：阶梯唯一主分数 = 测试集、16×16、直接预测、T = 1/2/4/8 上
# 相对“不动”（identity：预测 = 起点帧）的增益取平均，由 tools/summarize_ladder.py 直接算。分母来自每档每个场景一条 identity
# （不训练、没有参数，只评测；用本次任务文件的第一个种子，评测窗口和种子无关），写进同档的结果根，排在 -D 段最后；-E 段多一条主分数汇总。
SCALE_SCORE_TOOL = "tools/summarize_ladder.py"


def scale_identity_line(root, flags, scene, n, updates, seed) -> str:
    """一条“不动”评测：和同档同场景的训练行同一写法，只是条件换成 identity（不训练）。"""
    return (f"python run.py run {ds(scene, n)} --updates {updates} --seed {seed} --condition identity {flags} "
            f"--features-root {feats(scene, n)} --device cuda:0 --output {root}/{scene}/seed{seed}/identity")


def scale_score_line(roots, tag) -> str:
    """主分数汇总（CPU）：每个结果根各出一份 score-<场景>/（LADDER_SCORE.md、ladder_score.json）。"""
    return (f"python {SCALE_SCORE_TOOL} " + " ".join(f"--results {r}" for r in roots)
            + f" --output {roots[0] if len(roots) == 1 else SCALE_OUT}/score-{tag}")


def scale_root(tier) -> str:
    """结果根：results-scale-ladder/dyadic-invb-K16c-be-paint-s<档位>（和 summarize_small_validation.variant_label 同一写法）。"""
    return f"{SCALE_OUT}/dyadic-invb-K16c-be-paint-s{tier}"


def scale_flags(tier) -> str:
    return ("--temporal-partition dyadic --readout-init xavier --modes 16 --complement shared --time-weight-scale 1 "
            "--space-weight-scale 1 --spectral-cap none --damping-floor 0 --readout-inverse b --segment-truth 0 "
            f"--bounded-expansion be --scale {tier}")


def scale_lines(tiers, scenes, seeds=(SEED,)):
    """规模阶梯的任务文件。段名带档位（S30m-C、S30m-C2、S30m-D、S30m-E），几个档位写进同一份文件时互不冲突；
    同一档位补场景时另出一份文件（命令序号不同）。标定每个 (档位, 场景) 一次，检查每个档位一次（用第一个场景）。"""
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    if not tiers or not set(tiers) <= set(SCALE_TIERS) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--scales 只能是不重复的 {', '.join(SCALE_TIERS)}")
    if not scenes or not set(scenes) <= set(SCENES) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--scenes 只能是不重复的 {', '.join(SCENES)}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    tiers = tuple(sorted(tiers, key=SCALE_TIERS.index, reverse=True))     # 大档在前：最长的先占卡
    n, updates = SCALE_TRAINING["n"], SCALE_TRAINING["updates"]
    # 这份任务文件给导师（Tomas）的集群用，注释写英文
    lines = [f"# Scale ladder (decided 2026-12-04, more training): tiers {', '.join(tiers)}; scenes {', '.join(scenes)}; seeds "
             f"{', '.join(map(str, seeds))}; {n} trajectories x {updates} updates, microbatch 32. Main structure (K16c + read-in/read-out "
             "inverse b + bounded expansion be, with the painter) as po_jepa_full, against the same-scale Transformer "
             "(matched_transformer, parameter counts within 1%).",
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on.",
             f"# Needs the features {FEATURES}/<scene>-{n} (2000 trajectories, all three splits). Measure how many jobs fit on one card "
             "with tools/parallel_test.py first (SCALE_LADDER_RUNBOOK.md step 4)."]
    for tier in tiers:
        root, flags = scale_root(tier), scale_flags(tier)
        lines.append(f"# ===== S{tier}-C calibration (GPU, {len(scenes)} commands): tier {tier} recalibrates sigma_z, "
                     f"lambda_t, lambda_s on {len(scenes)} scenes; the Transformer reads the same calibration file =====")
        for sc in scenes:
            lines.append(f"python run.py calibrate {ds(sc, n)} --updates {updates} {flags} --features-root {feats(sc, n)} "
                         f"--device cuda:0 --output {root}/calibrate/{sc}")
        # Codex SCALE1 P1：check 读第一个场景的标定，同一段里会和标定并行（run_jobs 只在段与段之间等），所以单独一段
        lines.append(f"# ===== S{tier}-C2 check (GPU, 1 command, after the calibration of {scenes[0]}) =====")
        lines.append(f"python run.py check {ds(scenes[0], n)} --updates {updates} {flags} --features-root {feats(scenes[0], n)} "
                     f"--device cuda:0 --output {root}/check-{scenes[0]}")
        jobs = [(sc, seed, c) for c in SCALE_CONDITIONS for sc in scenes for seed in seeds]
        if tier in SCALE_NO_CONSISTENCY["tiers"]:
            jobs += [(sc, seeds[0], "po_jepa_no_consistency") for sc in scenes if sc in SCALE_NO_CONSISTENCY["scenes"]]
        extra = sum(c == "po_jepa_no_consistency" for _, _, c in jobs)
        lines.append(f"# ===== S{tier}-D training + evaluation (GPU, {len(jobs)+len(scenes)} independent commands; po_jepa_full first"
                     + (f"; then {extra} no-consistency control{'s' if extra > 1 else ''} po_jepa_no_consistency, same calibration" if extra else "")
                     + f"; the last {len(scenes)} are 'identity' (prediction = start frame: no training, no parameters, evaluation only, "
                     "minutes), the denominator of the ladder score) =====")
        lines += [f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {flags} "
                  f"--features-root {feats(sc, n)} --device cuda:0 --output {root}/{sc}/seed{seed}/{c}" for sc, seed, c in jobs]
        lines += [scale_identity_line(root, flags, sc, n, updates, seeds[0]) for sc in scenes]
        tag = "-".join(scenes)
        lines.append(f"# ===== S{tier}-E summary (CPU, 2 commands): the v7 tables, and the ladder score (SCALE_LADDER_RUNBOOK.md §1b) =====")
        lines.append(f"python tools/summarize_v7.py --results {root} --output {root}/summary-{tag}")
        lines.append(scale_score_line((root,), tag))
    return lines


# ---------- 只有画图部分的训练臂（2026-12-05，AUDIT1 #7；GPU_TASKS.md §8p）----------
# Jerry 12-05 13:50 UTC 卡上定加“只有画图部分”的训练臂，放最终候选档位，VdP、DW 各一条；13:56 UTC 卡上定只用 JEPA 损失、
# 同档补无一致性（四臂“只有画图部分 → 无一致性 → full”逐步归因，TF 另比）。档位等阶梯结果定，所以 --scales 收任一档位。
# 行和阶梯同一个变体、同一组开关、同一个结果根，painter_only 读同一份标定（只用 σ_z，λ 恒为 0）；无一致性对照已在阶梯里的档位
# （SCALE_NO_CONSISTENCY["tiers"]，1m）不重复排。每个场景只排第一个种子（和阶梯的无一致性对照同一规则）。
SCALE_PAINTER_ONLY = dict(scenes=("van_der_pol", "double_well"), condition="painter_only")


def scale_painter_only_lines(tiers, scenes, seeds=(SEED,)):
    """只有画图部分的训练臂：S<档>-P 训练加评测（painter_only，必要时加 po_jepa_no_consistency），S<档>-PE 汇总（同一结果根，
    另出一份带 painter_only 的汇总，不覆盖阶梯原来的 summary-<场景>）。前提：这一档的阶梯（标定、full、TF）已在本机跑完。"""
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    if not tiers or not set(tiers) <= set(SCALE_TIERS) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--stage scale-painter-only 的 --scales 只能是不重复的 {', '.join(SCALE_TIERS)}")
    if not scenes or not set(scenes) <= set(SCALE_PAINTER_ONLY["scenes"]) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--stage scale-painter-only 的 --scenes 只能是不重复的 {', '.join(SCALE_PAINTER_ONLY['scenes'])}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    tiers = tuple(sorted(tiers, key=SCALE_TIERS.index, reverse=True))
    updates, n, seed = SCALE_TRAINING["updates"], SCALE_TRAINING["n"], seeds[0]
    lines = [f"# Scale ladder, painter-only arm (AUDIT1 #7, decided 2026-12-05): tiers {', '.join(tiers)}; scenes {', '.join(scenes)}; "
             f"seed {seed}; {n} trajectories x {updates} updates, microbatch 32. painter_only = the tier's painter alone as the "
             "predictor (no latent dynamics, no read-in/read-out, does not see the actions), trained with the JEPA loss only.",
             "# Run on the machine that ran this tier of the scale ladder for these scenes, after its trainings finished: the lines read "
             "the tier's calibration file and write into the same result folder, next to po_jepa_full and matched_transformer.",
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on."]
    for tier in tiers:
        root, flags = scale_root(tier), scale_flags(tier)
        jobs = [(sc, SCALE_PAINTER_ONLY["condition"]) for sc in scenes]
        if tier not in SCALE_NO_CONSISTENCY["tiers"]:
            jobs += [(sc, "po_jepa_no_consistency") for sc in scenes]
        extra = len(jobs)-len(scenes)
        lines.append(f"# ===== S{tier}-P training + evaluation (GPU, {len(jobs)} independent commands: painter_only"
                     + (f", then the no-consistency control po_jepa_no_consistency ({extra}), same calibration" if extra else
                        "; this tier's no-consistency control is already in the ladder")
                     + ") =====")
        lines += [f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {flags} "
                  f"--features-root {feats(sc, n)} --device cuda:0 --output {root}/{sc}/seed{seed}/{c}" for sc, c in jobs]
        tag = "-".join(scenes)
        lines.append(f"# ===== S{tier}-PE summary (CPU, 2 commands): all conditions of the tier, including painter_only; and the ladder "
                     "score (LSCORE, runbook §1b), which needs the tier's identity line =====")
        lines.append(f"python tools/summarize_v7.py --results {root} --output {root}/summary-{tag}-painter-only")
        lines.append(scale_score_line((root,), f"{tag}-painter-only"))
    return lines


# ---------- 分段真值监督的训练臂（2026-12-05，SEGSUP，AUDIT1 #9；GPU_TASKS.md §8q，SCALE_LADDER_RUNBOOK.md §10）----------
# Jerry 12-05 18:41 UTC 定打开分段真值监督，用来支撑“分步预测比直接预测好”。阶梯本身不动（--segment-truth 0）；这里在阶梯之外
# 加 po_jepa_full + 分段真值（总目标多 w(s)·β·L_JEPA(分段终点, 真值)），其余开关和同档阶梯逐字相同。
# 先在小档（1m）试权重：β = 0.5、1、2 × VdP、DW × 种子 1703，共 6 条，和同档阶梯的 full（β = 0）、无一致性对照比；
# β = 1 是主设定（预热结束后和 JEPA 项同一个距离、同一个系数；梯度不必相等），0.5、2 只看敏感性，不在测试集上挑 β（验证集选点只看直接预测，
# 没有分步的验证量）。最终候选档位再用 --betas 1 出一份。β 只改目标式、不改模型前向，标定文件名里没有它，所以读同档阶梯的
# 标定文件，要在跑过这一档阶梯的那台机器上跑；结果根另起（-st<β>），不和阶梯的 po_jepa_full 同目录。
SCALE_SEGMENT_TRUTH = dict(scenes=("van_der_pol", "double_well"), betas=("0.5", "1", "2"), condition="po_jepa_full")


def scale_segment_truth_root(tier, beta) -> str:
    """结果根：results-scale-ladder/dyadic-invb-K16c-be-paint-s<档位>-st<β>（和 summarize_small_validation.variant_label 同一写法）。"""
    return f"{scale_root(tier)}-st{beta}"


def scale_segment_truth_flags(tier, beta) -> str:
    """和同档阶梯逐字相同，只把 --segment-truth 0 换成 β。"""
    flags = scale_flags(tier)
    if flags.count("--segment-truth 0 ") != 1:
        raise ValueError("scale_flags must carry exactly one --segment-truth 0")
    return flags.replace("--segment-truth 0 ", f"--segment-truth {beta} ")


def scale_segment_truth_lines(tiers, scenes, seeds=(SEED,), betas=None):
    """分段真值监督臂：S<档>-ST 训练加评测（po_jepa_full × β × 场景），S<档>-STE 每个 β 的结果根各出一份汇总。
    前提：这一档的阶梯（标定、full、TF）已在本机跑完（读同一份标定；比较用的 β = 0 的 full 在阶梯的结果根里）。"""
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    betas = tuple(betas) if betas is not None else SCALE_SEGMENT_TRUTH["betas"]
    if not tiers or not set(tiers) <= set(SCALE_TIERS) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--stage scale-segment-truth 的 --scales 只能是不重复的 {', '.join(SCALE_TIERS)}")
    if not scenes or not set(scenes) <= set(SCALE_SEGMENT_TRUTH["scenes"]) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--stage scale-segment-truth 的 --scenes 只能是不重复的 {', '.join(SCALE_SEGMENT_TRUTH['scenes'])}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    if not betas or not set(betas) <= set(SCALE_SEGMENT_TRUTH["betas"]) or len(set(betas)) != len(betas):
        raise ValueError(f"--betas 只能是不重复的 {', '.join(SCALE_SEGMENT_TRUTH['betas'])}")
    tiers = tuple(sorted(tiers, key=SCALE_TIERS.index, reverse=True))
    betas = tuple(sorted(betas, key=float))
    updates, n, c = SCALE_TRAINING["updates"], SCALE_TRAINING["n"], SCALE_SEGMENT_TRUTH["condition"]
    lines = [f"# Scale ladder, segment-truth arm (AUDIT1 #9, decided 2026-12-05): tiers {', '.join(tiers)}; scenes {', '.join(scenes)}; "
             f"seeds {', '.join(map(str, seeds))}; beta {', '.join(betas)}; {n} trajectories x {updates} updates, microbatch 32. "
             f"{c} with one more loss term, w(s)*beta*L_JEPA(end of the segmented chain, truth); everything else as in the tier's ladder line.",
             "# Run on the machine that ran this tier of the scale ladder for these scenes, after its trainings finished: the lines read "
             "the tier's calibration file (beta is not part of its name) and write into their own result folders (-st<beta>).",
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on."]
    for tier in tiers:
        jobs = [(beta, sc, seed) for beta in betas for sc in scenes for seed in seeds]
        lines.append(f"# ===== S{tier}-ST training + evaluation (GPU, {len(jobs)} independent commands: {c} with the segment-truth "
                     f"term, beta {', '.join(betas)}; same calibration as the tier's ladder) =====")
        lines += [f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {scale_segment_truth_flags(tier, beta)} "
                  f"--features-root {feats(sc, n)} --device cuda:0 --output {scale_segment_truth_root(tier, beta)}/{sc}/seed{seed}/{c}"
                  for beta, sc, seed in jobs]
        # SEGSUP1-fix1（Codex P4）：训练监督的是 2^k 段的分段链，主评测只有每步 1 周期的滚动；另用 tools/segment_chain_eval.py
        # 在同一批测试窗口上量每个 k 的分段链对真值，阶梯的 full（β = 0，95ccb7c 训练，要 --cross-version）和每个 β 各一条
        compare = scale_segment_truth_compare_root(tier)
        evaluated = [("0", sc, seed, f"{scale_root(tier)}/{sc}/seed{seed}/{c}") for sc in scenes for seed in seeds]
        evaluated += [(beta, sc, seed, f"{scale_segment_truth_root(tier, beta)}/{sc}/seed{seed}/{c}") for beta, sc, seed in jobs]
        lines.append(f"# ===== S{tier}-STC segmented chain against the truth (GPU, {len(evaluated)} evaluation-only commands: the ladder's "
                     f"{c} (beta 0, read across versions) and each beta, every k the training draws, same test windows) =====")
        lines += [f"python tools/segment_chain_eval.py --job {job} --features {feats(sc, n)} "
                  f"--output {compare}/segment_chain/{sc}/seed{seed}/st{beta}.json --device cuda:0"
                  + (" --cross-version" if beta == "0" else "") for beta, sc, seed, job in evaluated]
        tag = "-".join(scenes)
        lines.append(f"# ===== S{tier}-STE summary (CPU, {len(betas)+1} commands): one summary per beta, then the paired comparison "
                     "with the ladder's po_jepa_full (beta 0) and the stepwise-versus-direct gap of each =====")
        lines += [f"python tools/summarize_v7.py --results {scale_segment_truth_root(tier, beta)} "
                  f"--output {scale_segment_truth_root(tier, beta)}/summary-{tag}" for beta in betas]
        pairs = " ".join(f"--run {beta}={job} --chain {beta}={compare}/segment_chain/{sc}/seed{seed}/st{beta}.json"
                         for beta, sc, seed, job in evaluated)
        lines.append(f"python tools/segment_truth_compare.py {pairs} --output {compare}/summary-{tag}")
    return lines


def scale_segment_truth_compare_root(tier) -> str:
    return f"{scale_root(tier)}-st-compare"


# ---------- 方法开关的训练臂（2026-12-05，METHOD；docs/segments/METHOD.md，SCALE_LADDER_RUNBOOK.md §11）----------
# 进步空间分析 §4 第 7 项：阶梯诊断出病因后能直接打开的四个方法开关，每次只开一个（时间只够一轮方法改动）。每条行和同档阶梯的
# po_jepa_full 逐字相同，只多一个开关和换 --output；同一个 TF（阶梯里那条）。粗尺度损失、一致性梯度不进画图部分只改目标式，读同档
# 阶梯的标定；放宽动作预算、加宽动力学、截断处平滑收拢改前向，先按新结构重新标定（每个场景一条）。粗尺度损失先在每个场景拟合一次粗码（CPU）。
SCALE_METHOD = dict(scenes=("van_der_pol", "double_well"), condition="po_jepa_full", methods={
    "coarse0.1": ("--coarse-state 0.1", "-cs0.1", False, True), "coarse1": ("--coarse-state 1", "-cs1", False, True),
    "painterstop": ("--painter-consistency stop", "-pcstop", False, False),
    "budget0.2": ("--action-budget 0.2", "-ab0.2", True, False), "widedyn": ("--dynamics-width wide", "-dwide", True, False),
    "taper0.05": ("--cutoff-taper 0.05", "-ct0.05", True, False),
    # CNORM（2026-12-13，一致性审查 §5 第 6、7 项；docs/segments/CNORM.md）：均衡分母改了损失量级，先重新标定；λ 取 3m 档读 3m 的标定
    "balanced": ("--consistency-normalization balanced", "-cnbal", True, False),
    "lambda3m": ("--consistency-weights-from 3m", "-lw3m", False, False)})
WIDE_DYNAMICS_TIERS = ("1m", "3m")   # 和 runtime.checks.WIDE_DYNAMICS_TIERS 相同（测试核对）
# Codex METHOD1b P2：每条行把没选的方法开关显式写成默认值，父环境里残留的 PO_JEPA_* 方法开关和它不同时 run.py 报错，
# 保证一条臂只差一个开关（顺序和 run.py 的参数顺序相同）。CNORM 的两个开关同样钉成默认值
METHOD_DEFAULT_FLAGS = (("--coarse-state", "0"), ("--painter-consistency", "pass"), ("--action-budget", "0.05"),
                        ("--dynamics-width", "tier"), ("--cutoff-taper", "0"), ("--consistency-weights-from", "own"),
                        ("--consistency-normalization", "lemma"))


def scale_method_root(tier, method) -> str:
    """结果根：阶梯的根接方法开关的标签（和 summarize_small_validation.variant_label 同一写法），如 ...-s1m-cs0.1。"""
    return scale_root(tier)+SCALE_METHOD["methods"][method][1]


def scale_method_lines(tiers, scenes, seeds=(SEED,), method=None):
    """方法开关臂：S<档>-M0 拟合粗码（只有粗尺度损失，CPU）或 S<档>-MC 重新标定（只有改前向的三个），S<档>-M 训练加评测
    （po_jepa_full），S<档>-ME 汇总。前提：这一档的阶梯（标定、full、TF）已在本机跑完。"""
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    if method not in SCALE_METHOD["methods"]:
        raise ValueError(f"--stage scale-method 要写 --method（{', '.join(SCALE_METHOD['methods'])} 里的一个）")
    # CNORM：λ 取 3m 档的臂不在 3m 本档上出（那就是阶梯本身）
    allowed = (WIDE_DYNAMICS_TIERS if method == "widedyn" else tuple(t for t in SCALE_TIERS if t != "3m") if method == "lambda3m"
               else SCALE_TIERS)
    if not tiers or not set(tiers) <= set(allowed) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--stage scale-method --method {method} 的 --scales 只能是不重复的 {', '.join(allowed)}")
    if not scenes or not set(scenes) <= set(SCALE_SCENES) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--stage scale-method 的 --scenes 只能是不重复的 {', '.join(SCALE_SCENES)}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    flag, _, calibrate, coarse = SCALE_METHOD["methods"][method]
    tiers = tuple(sorted(tiers, key=SCALE_TIERS.index, reverse=True))
    updates, n, c = SCALE_TRAINING["updates"], SCALE_TRAINING["n"], SCALE_METHOD["condition"]
    source = ("docs/segments/CNORM.md, 2026-12-13" if method in ("balanced", "lambda3m") else
              "docs/segments/METHOD.md, decided 2026-12-05")
    lines = [f"# Scale ladder, method switch {method} ({flag}; {source}): tiers {', '.join(tiers)}; "
             f"scenes {', '.join(scenes)}; seeds {', '.join(map(str, seeds))}; {n} trajectories x {updates} updates, microbatch 32. "
             f"{c} with this one switch; everything else as in the tier's ladder line, compared with the tier's ladder Transformer.",
             "# Run on the machine that ran this tier of the scale ladder for these scenes, after its trainings finished. "
             + ("This switch changes the scale of the consistency losses: it recalibrates lambda on its own (own calibration file "
                "name)." if method == "balanced" else
                "This switch changes the forward pass: it recalibrates lambda on its own (own calibration file name)." if calibrate else
                "This switch reads the calibration file of the 3m tier for lambda (sigma_z from this tier); the 3m tier must have been "
                "calibrated on this machine." if method == "lambda3m" else
                "This switch reads the tier's calibration file (it is not part of its name)."),
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on."]
    if coarse:
        lines.append(f"# ===== S-M0 coarse code (CPU, {len(scenes)} commands, once per scene for every tier): fits the fixed coarse "
                     "code of the coarse state loss on the training split; writes configs/coarse/<scene>-2000.json =====")
        lines += [f"python tools/fit_coarse_code.py --system {sc} --trajectories {n} --features-root {feats(sc, n)}" for sc in scenes]
    for tier in tiers:
        chosen = flag.split()[0]
        pins = " ".join(f"{name} {value}" for name, value in METHOD_DEFAULT_FLAGS if name != chosen)
        root, flags = scale_method_root(tier, method), f"{scale_flags(tier)} {flag} {pins}"
        if calibrate:
            lines.append(f"# ===== S{tier}-MC calibration (GPU, {len(scenes)} commands): sigma_z, lambda_t, lambda_s for the switched structure =====")
            lines += [f"python run.py calibrate {ds(sc, n)} --updates {updates} {flags} --features-root {feats(sc, n)} "
                      f"--device cuda:0 --output {root}/calibrate/{sc}" for sc in scenes]
        jobs = [(sc, seed) for sc in scenes for seed in seeds]
        lines.append(f"# ===== S{tier}-M training + evaluation (GPU, {len(jobs)} independent commands: {c} {flag}) =====")
        lines += [f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {flags} "
                  f"--features-root {feats(sc, n)} --device cuda:0 --output {root}/{sc}/seed{seed}/{c}" for sc, seed in jobs]
        tag = "-".join(scenes)
        lines.append(f"# ===== S{tier}-ME summary (CPU, 1 command) =====")
        lines.append(f"python tools/summarize_v7.py --results {root} --output {root}/summary-{tag}")
    return lines


# ---------- 动作响应通道的训练臂（2026-12-06，B1；docs/segments/B1.md）----------
# 原型对照（unified-plan/action-response/）在 DW 上按预登记补充规则过线：画图部分多读物理部分对动作的响应 S_τ。每条行和同档阶梯的
# po_jepa_full 逐字相同，只多 --action-response 和换 --output；同一个 TF（阶梯里那条，Linear_S 的参数从画图部分前馈里扣回）。
# 它改前向，先按新结构重新标定（每个场景一条，标定文件名带 ~ar / ~arnp）。默认两条臂都出：on（B1 本身）和 noprop（去掉传播算子的
# 对照 S⁰，原型报告要求同时报“去掉传播算子掉多少分”，决定论文能不能写“动作经物理传播到达画图部分”）；--responses 可只出一条。
SCALE_ACTION_RESPONSE = dict(scenes=("van_der_pol", "double_well"), responses=("on", "noprop"), condition="po_jepa_full",
                             labels=dict(on="-ar", noprop="-arnp"))


def scale_action_response_root(tier, response) -> str:
    """结果根：阶梯的根接 -ar / -arnp（和 summarize_small_validation.variant_label 同一写法），如 ...-s1m-ar。"""
    return scale_root(tier)+SCALE_ACTION_RESPONSE["labels"][response]


def scale_action_response_lines(tiers, scenes, seeds=(SEED,), responses=None):
    """动作响应通道臂：S<档>-AC<臂> 重新标定，S<档>-A<臂> 训练加评测（po_jepa_full），S<档>-AE 每条臂的结果根各出一份汇总。
    前提：这一档的阶梯（full、TF）已在本机跑完（比较用阶梯里那条 TF 和不开通道的 full）。"""
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    responses = tuple(responses) if responses is not None else SCALE_ACTION_RESPONSE["responses"]
    if not tiers or not set(tiers) <= set(SCALE_TIERS) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--stage scale-action-response 的 --scales 只能是不重复的 {', '.join(SCALE_TIERS)}")
    if not scenes or not set(scenes) <= set(SCALE_ACTION_RESPONSE["scenes"]) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--stage scale-action-response 的 --scenes 只能是不重复的 {', '.join(SCALE_ACTION_RESPONSE['scenes'])}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    if not responses or not set(responses) <= set(SCALE_ACTION_RESPONSE["responses"]) or len(set(responses)) != len(responses):
        raise ValueError(f"--responses 只能是不重复的 {', '.join(SCALE_ACTION_RESPONSE['responses'])}")
    tiers = tuple(sorted(tiers, key=SCALE_TIERS.index, reverse=True))
    responses = tuple(r for r in SCALE_ACTION_RESPONSE["responses"] if r in responses)
    updates, n, c = SCALE_TRAINING["updates"], SCALE_TRAINING["n"], SCALE_ACTION_RESPONSE["condition"]
    lines = [f"# Scale ladder, action response channel (B1, docs/segments/B1.md, 2026-12-06): tiers {', '.join(tiers)}; scenes "
             f"{', '.join(scenes)}; seeds {', '.join(map(str, seeds))}; arms {', '.join(responses)}; {n} trajectories x {updates} updates, "
             f"microbatch 32. {c} whose painter also reads kappa*S_tau, the response of the physics part to the actions (noprop: the "
             "same without the propagator); everything else as in the tier's ladder line, compared with the tier's ladder Transformer.",
             "# Run on the machine that ran this tier of the scale ladder for these scenes, after its trainings finished. "
             "The switch changes the forward pass: each arm recalibrates lambda on its own (calibration file name ends in ~ar / ~arnp).",
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on."]
    for tier in tiers:
        for response in responses:
            # 和方法开关臂同一做法（Codex METHOD1b P2）：方法开关显式写成默认值，父环境里残留的 PO_JEPA_* 方法开关和它不同时 run.py 报错
            pins = " ".join(f"{name} {value}" for name, value in METHOD_DEFAULT_FLAGS)
            root = scale_action_response_root(tier, response)
            flags = f"{scale_flags(tier)} {pins} --action-response {response}"
            arm = "" if response == "on" else "np"
            lines.append(f"# ===== S{tier}-AC{arm} calibration (GPU, {len(scenes)} commands): sigma_z, lambda_t, lambda_s with "
                         f"--action-response {response} =====")
            lines += [f"python run.py calibrate {ds(sc, n)} --updates {updates} {flags} --features-root {feats(sc, n)} "
                      f"--device cuda:0 --output {root}/calibrate/{sc}" for sc in scenes]
            jobs = [(sc, seed) for sc in scenes for seed in seeds]
            lines.append(f"# ===== S{tier}-A{arm} training + evaluation (GPU, {len(jobs)} independent commands: {c} "
                         f"--action-response {response}) =====")
            lines += [f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {flags} "
                      f"--features-root {feats(sc, n)} --device cuda:0 --output {root}/{sc}/seed{seed}/{c}" for sc, seed in jobs]
        tag = "-".join(scenes)
        lines.append(f"# ===== S{tier}-AE summary (CPU, {len(responses)} commands, one per arm) =====")
        lines += [f"python tools/summarize_v7.py --results {scale_action_response_root(tier, r)} "
                  f"--output {scale_action_response_root(tier, r)}/summary-{tag}" for r in responses]
    return lines


# ---------- 学习率三分之一重跑（2026-12-12，LRDIV；docs/segments/LRDIV.md，SCALE_LADDER_RUNBOOK.md §1b）----------
# 运行包 §1b（2026-12-04 事先写定）：发散或不动的训练算“学习率问题”，用 1e-3/3 重跑一次。机哥 12-09、12-11 回传的 DW 阶梯里 30m 两条、
# 10m 两条都在第 2000～5000 步塌缩，所以出这个阶段。每档：S<档>-L2 检查（读同档阶梯的标定，确认除数下的优化器能建、能走）、
# S<档>-L 训练加评测（po_jepa_full、同规模 TF，最后是 identity，三条都带 --lr-divisor 3，同一个结果根）、S<档>-LE 汇总
# （summarize_v7 + 阶梯主分数）。只改学习率这一个量：开关和同档阶梯逐字相同，只在后面加 --lr-divisor 3；不排标定（标定文件名不带除数，
# 读同档阶梯的那份，σ_z、λ 不变）。阶梯 1m 档的无一致性对照不在这里重跑（§1b 只重跑发散的那几条）。
SCALE_LR = dict(divisor="3", conditions=SCALE_CONDITIONS)


def scale_lr_root(tier) -> str:
    """结果根：阶梯的根接 -lr3（和 summarize_small_validation.variant_label 同一写法），如 ...-s30m-lr3。"""
    return f"{scale_root(tier)}-lr{SCALE_LR['divisor']}"


def scale_lr_flags(tier) -> str:
    """和同档阶梯逐字相同，后面加 --lr-divisor 3。"""
    return f"{scale_flags(tier)} --lr-divisor {SCALE_LR['divisor']}"


def scale_lr_lines(tiers, scenes, seeds=(SEED,)):
    """学习率三分之一重跑：每档 S<档>-L2 检查、S<档>-L 训练加评测（full、TF、identity）、S<档>-LE 汇总。
    前提：这一档阶梯的标定文件已从阶梯的 clone 复制到本 clone 的 configs/calibration/（不重新标定）。"""
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    if not tiers or not set(tiers) <= set(SCALE_TIERS) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--stage scale-lr 的 --scales 只能是不重复的 {', '.join(SCALE_TIERS)}")
    if not scenes or not set(scenes) <= set(SCALE_SCENES) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--stage scale-lr 的 --scenes 只能是不重复的 {', '.join(SCALE_SCENES)}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    tiers = tuple(sorted(tiers, key=SCALE_TIERS.index, reverse=True))     # 大档在前：最长的先占卡
    n, updates, d = SCALE_TRAINING["n"], SCALE_TRAINING["updates"], SCALE_LR["divisor"]
    # 这份任务文件给机哥，注释写英文
    lines = [f"# Scale ladder rerun at one third of the learning rate (LRDIV, runbook §1b: a training that diverges or does not move "
             f"is rerun once at 1e-3/3): tiers {', '.join(tiers)}; scenes {', '.join(scenes)}; seeds {', '.join(map(str, seeds))}; "
             f"{n} trajectories x {updates} updates, microbatch 32. Every line is the tier's ladder line plus --lr-divisor {d}: the whole "
             f"learning-rate schedule divided by {d} (peak 1e-3 -> 1e-3/{d}, floor lr_min -> lr_min/{d}, same warm-up and decay).",
             "# No calibration lines: copy each tier's ladder calibration file into configs/calibration/ first (its name has no divisor; "
             f"sigma_z, lambda_t, lambda_s stay as they are). Results go to new folders ending in -lr{d}; the ladder's folders are not touched.",
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on. "
             "Once only: a rerun that breaks down again is the result, do not rerun it."]
    for tier in tiers:
        root, flags = scale_lr_root(tier), scale_lr_flags(tier)
        lines.append(f"# ===== S{tier}-L2 check (GPU, 1 command): reads the tier's ladder calibration of {scenes[0]}, "
                     f"runs the optimizer at --lr-divisor {d} =====")
        lines.append(f"python run.py check {ds(scenes[0], n)} --updates {updates} {flags} --features-root {feats(scenes[0], n)} "
                     f"--device cuda:0 --output {root}/check-{scenes[0]}")
        jobs = [(sc, seed, c) for c in SCALE_LR["conditions"] for sc in scenes for seed in seeds]
        lines.append(f"# ===== S{tier}-L training + evaluation (GPU, {len(jobs)+len(scenes)} independent commands; po_jepa_full first, "
                     "then the same-scale Transformer; "
                     + ("the last line is 'identity'" if len(scenes) == 1 else f"the last {len(scenes)} are 'identity'")
                     + " (no training, evaluation only, minutes), the denominator of the ladder score, in the same result folder) =====")
        lines += [f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {flags} "
                  f"--features-root {feats(sc, n)} --device cuda:0 --output {root}/{sc}/seed{seed}/{c}" for sc, seed, c in jobs]
        lines += [scale_identity_line(root, flags, sc, n, updates, seeds[0]) for sc in scenes]
        tag = "-".join(scenes)
        lines.append(f"# ===== S{tier}-LE summary (CPU, 2 commands): the v7 tables, and the ladder score (runbook §1b) =====")
        lines.append(f"python tools/summarize_v7.py --results {root} --output {root}/summary-{tag}")
        lines.append(scale_score_line((root,), tag))
    return lines


# ---------- 多分辨率对照臂（2026-12-13，MRES；docs/segments/MRES.md）----------
# 一致性审查 §3.1：po_jepa_full 的空间一致性粗支每步都在 8×8 上跑（同一个 16→8 平均池化 R），TF 和无一致性对照从没见过 8×8，
# 所以 12×12（真留出）和滚动上的优势分不清是“一致性本身”还是“训练时见过两种分辨率”。这条臂给 TF、无一致性对照加
# μ·L_JEPA(Φ(RZ), RZ*)（池化真值监督，Jerry 2026-12-13 02:03 UTC 卡上定；μ = 1 不标定）。CNORM.md §4 定的范围：两条臂都出，
# 档位先 1m、3m，DW。行和同档阶梯逐字相同，只在开关后面加 --multires-jepa 1、结果根换成 -mr1；identity 一条（主分数的分母，
# 和阶梯根里的 identity 逐窗口相同才配对）。没有标定、检查行：读同档阶梯的标定（λ 对这两个条件恒为 0，只用 σ_z）。3m 档阶梯里没有
# 无一致性对照，“臂 − 阶梯”的无一致性那一对要等同档有 po_jepa_no_consistency（例如 scale-painter-only 那一份补的）才出，
# 这里不另排（免得和那份写进同一个目录）。
SCALE_MULTIRES = dict(tiers=("1m", "3m"), scenes=("double_well",), mu="1",
                      conditions=("matched_transformer", "po_jepa_no_consistency"))


def scale_multires_root(tier) -> str:
    """结果根：阶梯的根接 -mr1（和 summarize_small_validation.variant_label 同一写法），如 ...-s1m-mr1。"""
    return f"{scale_root(tier)}-mr{SCALE_MULTIRES['mu']}"


def scale_multires_flags(tier) -> str:
    """和同档阶梯逐字相同，后面加 --multires-jepa 1。"""
    return f"{scale_flags(tier)} --multires-jepa {SCALE_MULTIRES['mu']}"


def scale_multires_lines(tiers, scenes, seeds=(SEED,)):
    """多分辨率对照臂：每档 S<档>-MR 训练加评测（TF、无一致性对照各一条，identity 一条），S<档>-MRE 汇总（summarize_v7 带
    --baseline-results 阶梯根、summarize_ladder 两根一起给，出跨根配对）。前提：这一档阶梯（标定、full、TF）已在本 clone 跑完。"""
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    if not tiers or not set(tiers) <= set(SCALE_MULTIRES["tiers"]) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--stage scale-multires 的 --scales 只能是不重复的 {', '.join(SCALE_MULTIRES['tiers'])}")
    if not scenes or not set(scenes) <= set(SCALE_SCENES) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--stage scale-multires 的 --scenes 只能是不重复的 {', '.join(SCALE_SCENES)}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    tiers = tuple(sorted(tiers, key=SCALE_TIERS.index, reverse=True))     # 大档在前：最长的先占卡
    n, updates, mu = SCALE_TRAINING["n"], SCALE_TRAINING["updates"], SCALE_MULTIRES["mu"]
    # 给 GPU 机器的任务文件，注释写英文
    lines = [f"# Multi-resolution control arm (MRES, decided 2026-12-13): tiers {', '.join(tiers)}; scenes {', '.join(scenes)}; seeds "
             f"{', '.join(map(str, seeds))}; {n} trajectories x {updates} updates, microbatch 32. Every line is the tier's ladder line "
             f"for matched_transformer or po_jepa_no_consistency plus --multires-jepa {mu}: the training loss gets one more JEPA term "
             "on the 8x8 grid (the 16->8 average pooling R applied to both the start and the true future, weight 1).",
             "# Run on the clone that ran this tier of the scale ladder (it reads the tier's calibration file, no calibration or check "
             f"lines here). Results go to new folders ending in -mr{mu}; the ladder's folders are not touched, the summaries read both.",
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on."]
    for tier in tiers:
        root, flags, ladder = scale_multires_root(tier), scale_multires_flags(tier), scale_root(tier)
        jobs = [(sc, seed, c) for c in SCALE_MULTIRES["conditions"] for sc in scenes for seed in seeds]
        lines.append(f"# ===== S{tier}-MR training + evaluation (GPU, {len(jobs)+len(scenes)} independent commands; the same-scale "
                     "Transformer first, then the no-consistency control; "
                     + ("the last line is 'identity'" if len(scenes) == 1 else f"the last {len(scenes)} are 'identity'")
                     + " (no training, evaluation only, minutes), the denominator of the ladder score, in the same result folder) =====")
        lines += [f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {flags} "
                  f"--features-root {feats(sc, n)} --device cuda:0 --output {root}/{sc}/seed{seed}/{c}" for sc, seed, c in jobs]
        lines += [scale_identity_line(root, flags, sc, n, updates, seeds[0]) for sc in scenes]
        tag = "-".join(scenes)
        lines.append(f"# ===== S{tier}-MRE summary (CPU, 2 commands): the v7 tables with the pairs against the tier's ladder (by grid, "
                     "12x12 is the held-out grid), and the ladder score of both folders with the cross-folder pairs =====")
        lines.append(f"python tools/summarize_v7.py --results {root} --baseline-results {ladder} --output {root}/summary-{tag}")
        lines.append(f"python {SCALE_SCORE_TOOL} --results {ladder} --results {root} --output {root}/score-{tag}")
    return lines


# ---------- 规模阶梯的数据量对照（2026-12-04，DATA8K；GPU_TASKS.md §8o，SCALE_LADDER_RUNBOOK.md §8）----------
# Jerry 12-04 22:07 UTC：担心参数放大后每个场景 2000 条不够，同意在阶梯里加一条数据量对照。在 30m 档（最容易背训练集的一档）对
# po_jepa_full 和同规模 TF 各加一条用 8000 条训练的（datasets.EXTENDED：2000 条的数据集加 6000 条只进训练段，验证段、测试段不变，
# 训练段 1600 → 7600 条），和同档 2000 条的两条比。TF 也加：阶梯读的是“我们减 TF”，数据多了可能两边都涨。
# 标定沿用同档 2000 条的那份（checks.v7_calibration_path 按 calibration_tag 读，8000 条不另标定），所以只有训练数据不同。
# 每个场景在跑它那份 2000 条阶梯的机器上跑（同一场景的对照不掺机器差异）。前 2000 条的特征从本机 2000 条的特征复用（硬链接，
# 重新渲染核逐位相同），只编新加的 6000 条。结果根另起（-n8000），不和 2000 条的混在一张汇总表里。
SCALE_DATA = dict(n=8000, tiers=("30m",), conditions=("po_jepa_full", "matched_transformer"), shards=2)


def scale_data_root(tier) -> str:
    return f"{scale_root(tier)}-n{SCALE_DATA['n']}"


def scale_data_lines(tiers, scenes, seeds=(SEED,)):
    """数据量对照的任务文件：特征（复用 + 编码 + 汇总）→ 训练 → 汇总 → 两个只评测的工具。段名 S<档>-N8000-*。"""
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    if not tiers or not set(tiers) <= set(SCALE_DATA["tiers"]) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--stage scale-data 的 --scales 只能是 {', '.join(SCALE_DATA['tiers'])}")
    if not scenes or not set(scenes) <= set(SCALE_SCENES) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--stage scale-data 的 --scenes 只能是不重复的 {', '.join(SCALE_SCENES)}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    n, base, updates, k = SCALE_DATA["n"], SCALE_TRAINING["n"], SCALE_TRAINING["updates"], SCALE_DATA["shards"]
    enc = f"--upstream-root {UPSTREAM} --checkpoint {ENCODER}"
    lines = [f"# Scale ladder, data-amount control (decided 2026-12-04): tier {', '.join(tiers)}; scenes {', '.join(scenes)}; seeds "
             f"{', '.join(map(str, seeds))}; {n} trajectories (the {base}-trajectory dataset plus {n-base} training-only ones: same "
             f"validation and test trajectories, training {SCALE_TRAINING['n']*8//10} -> {n-base//5}) x {updates} updates, microbatch 32; "
             f"{' and '.join(SCALE_DATA['conditions'])}, compared with the same tier trained on {base} trajectories.",
             f"# Needs, in this work folder: {FEATURES}/<scene>-{base} (the features the {base}-trajectory ladder used), the V-JEPA 2 code "
             f"and encoder checkpoint ({UPSTREAM}, {ENCODER}), and the {base}-trajectory calibration file of the tier copied into "
             "configs/calibration/ (SCALE_LADDER_RUNBOOK.md section 8). The 8000-trajectory lines read that calibration; they never calibrate. "
             f"The {base}-trajectory trainings of the tier must have finished: the reuse and encode lines check that the features are the ones they used. "
             "Run this file with run_jobs.py --stop-if-blocked, so that a failed baseline training stops it before anything is trained.",
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on."]
    for tier in tiers:
        root, flags = scale_data_root(tier), scale_flags(tier)
        part = f"S{tier}-N{n}"
        if tier == tiers[0]:
            lines.append(f"# ===== {part}-A features (1 CPU + {k} GPU commands per scene): the first {base} trajectories are linked from "
                         f"{FEATURES}/<scene>-{base} after re-rendering each and checking it is bit-identical; the {n-base} new ones are encoded =====")
            for sc in scenes:
                # DATA8K1-fix1/-fix2（Codex F1、DATA8K1-fix1 第 4 条）：复用前核同档 2000 条的每个种子、每个条件的训练
                # 实际用过的特征就是源特征现在登记的那份
                used = " ".join(f"--training-run {scale_root(tier)}/{sc}/seed{seed}/{c}"
                                for seed in seeds for c in SCALE_DATA["conditions"])
                lines.append(f"python tools/encode_v7.py reuse {ds(sc, n)} --from {feats(sc, base)} --output {feats(sc, n)} {used}")
                # DATA8K1-fix3（Codex DATA8K1-fix2 第 3 条）：编码行也带 --from、--training-run，2000 条训练失败时和 reuse 一起被拦
                lines += [f"python tools/encode_v7.py encode {ds(sc, n)} {enc} --output {feats(sc, n)} --device cuda:0 --shard {i}/{k} "
                          f"--from {feats(sc, base)} {used}" for i in range(k)]
            lines.append(f"# ===== {part}-B features, finalize (CPU, {len(scenes)} commands) =====")
            lines += [f"python tools/encode_v7.py finalize {ds(sc, n)} --output {feats(sc, n)}" for sc in scenes]
        jobs = [(sc, seed, c) for c in SCALE_DATA["conditions"] for sc in scenes for seed in seeds]
        lines.append(f"# ===== {part}-D training + evaluation (GPU, {len(jobs)+len(scenes)} independent commands; po_jepa_full first; "
                     f"the last {len(scenes)} are 'identity' (prediction = start frame, evaluation only), the denominator of the score) =====")
        lines += [f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {flags} "
                  f"--features-root {feats(sc, n)} --device cuda:0 --output {root}/{sc}/seed{seed}/{c}" for sc, seed, c in jobs]
        lines += [scale_identity_line(root, flags, sc, n, updates, seeds[0]) for sc in scenes]
        lines.append(f"# ===== {part}-E summary (CPU, 2 commands): the v7 tables, and the score of SCALE_LADDER_RUNBOOK.md §1b =====")
        lines.append(f"python tools/summarize_v7.py --results {root} --output {root}/summary-{'-'.join(scenes)}")
        lines.append(scale_score_line((root,), "-".join(scenes)))
        full = [(sc, seed) for sc in scenes for seed in seeds]
        lines.append(f"# ===== {part}-F state ablation and read-in subspace of po_jepa_full (evaluation only, {2*len(full)} commands) =====")
        for sc, seed in full:
            job = f"{root}/{sc}/seed{seed}/po_jepa_full"
            lines.append(f"python tools/state_ablation.py --job {job} --features {feats(sc, n)} --split test --device cuda:0 "
                         f"--output {root}/extra-evals/state_ablation/{sc}/seed{seed}/po_jepa_full.json")
            lines.append(f"python tools/readin_subspace.py --job {job} --features {feats(sc, n)} --device cpu "
                         f"--output {root}/extra-evals/readin_subspace/{sc}/seed{seed}/po_jepa_full.json")
    return lines


# ---------- 阶梯补“不动”评测和主分数（LSCORE，2026-12-05；SCALE_LADDER_RUNBOOK.md §5c）----------
# 给已经用不含 identity 的任务文件开跑的机器：在同一工作目录另起一个 clone（阶梯的 clone 不 pull），复制各档的标定文件，
# 只跑每档每个场景一条 identity，再对这些档位出主分数。identity 不读任何训练结果，和训练同时跑也可以。


def scale_identity_lines(tiers, scenes, seeds=(SEED,)):
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    if not tiers or not set(tiers) <= set(SCALE_TIERS) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--scales 只能是不重复的 {', '.join(SCALE_TIERS)}")
    if not scenes or not set(scenes) <= set(SCALE_SCENES) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--stage scale-identity 的 --scenes 只能是不重复的 {', '.join(SCALE_SCENES)}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    tiers = tuple(sorted(tiers, key=SCALE_TIERS.index, reverse=True))
    n, updates = SCALE_TRAINING["n"], SCALE_TRAINING["updates"]
    lines = [f"# Scale ladder add-on (2026-12-05): 'identity' (prediction = start frame) for tiers {', '.join(tiers)}, scenes "
             f"{', '.join(scenes)}, and the ladder score (SCALE_LADDER_RUNBOOK.md §1b, §5c). Evaluation only: no training, no parameters.",
             "# Run it from a second clone in the same work folder (never pull the ladder clone), after copying each tier's calibration "
             "file from the ladder clone's configs/calibration/ (§5c). It reads no training result, so it may run while the ladder trains; "
             "the score section only reports the trainings that have finished."]
    for tier in tiers:
        lines.append(f"# ===== S{tier}-I identity (GPU, {len(scenes)} command{'s' if len(scenes) > 1 else ''}; minutes each) =====")
        lines += [scale_identity_line(scale_root(tier), scale_flags(tier), sc, n, updates, seeds[0]) for sc in scenes]
    lines.append("# ===== SZ ladder score (CPU, 1 command; rerun it after the trainings finish) =====")
    lines.append(scale_score_line(tuple(scale_root(t) for t in tiers), "-".join((*tiers, *scenes))))
    return lines


# ---------- 超出训练时长的长程比较（2026-12-02，只评测；tools/beyond_horizon.py，GPU_TASKS.md §8m）----------
# Jerry 12-02：论文要比的是“我们分步预测，对方按它自己的用法预测，预测时长变长后谁更好”。每个模型从测试轨迹的 tick 0 出发，
# 在训练没见过的时长 16、24、32（和 1–12 的短时长）上评测；PO-JEPA 走分步滚动（直接预测顺带算），TF+一致性直接预测和逐步滚动都算、
# 在验证集上选（Jerry 决策卡），V-JEPA 2-AC 走它自己的自回归滚动（完整上下文和只看最近 8 帧两种，验证集上选），identity 作参照。
# 主实验缓存每条 33 帧（tick 0–32），不用重编码。全部用 v7load 读检查点（--cross-version 的读法），和各任务自己的正式评测逐条核等价。
BH_OUT = f"{OUT}/beyond-horizon"
BH_AC = "../../checkpoints/vjepa2-ac-vitg.pt"


def beyond_cells():
    """(段, 标签, 任务目录, 场景, 种子, 条件, 走法, 划分)。段：BH-1 主比较（c3-supp WB 的 12 条），BH-2 AC-small 和参照，BH-3 官方 AC。"""
    po = "unit,direct"
    cells = []
    for label, variant in (("c3-supp-be", SUPP_BE), ("c3-supp-sn1", supp_main("1"))):
        cells += [("BH-1", label, f"{supp_root(*variant)}/{sc}/seed{SEED}/po_jepa_full", sc, SEED, "po_jepa_full", po, "test")
                  for sc in SCENES]
    cells += [("BH-1", "c3-supp-tf", f"{SUPP_OUT}/dyadic-zero-tf/{sc}/seed{seed}/transformer_consistency", sc, seed,
               "transformer_consistency", "unit,direct", "validation,test") for sc in SUPP_DW_VDP for seed in (SEED, *SUPP_EXTRA_SEEDS)]
    cells += [("BH-2", "v7.1", f"{RESULTS_V71}/{sc}/seed{seed}/vjepa2_ac_small", sc, seed, "vjepa2_ac_small", "direct,window8",
               "validation,test") for sc in SCENES for seed in SEEDS_V71]
    cells += [("BH-2", "c2-dyadic-zero", f"{OUT}/c2/dyadic-zero/{sc}/seed{SEED}/identity", sc, SEED, "identity", "direct", "test")
              for sc in SCENES]
    cells.append(("BH-2", "c2-dyadic-zero", f"{OUT}/c2/dyadic-zero/advection_diffusion/seed{SEED}/transformer_consistency",
                  "advection_diffusion", SEED, "transformer_consistency", "unit,direct", "validation,test"))
    cells += [("BH-3", "v7.1", f"{RESULTS_V71}/{sc}/seed{SEED}/vjepa2_ac", sc, SEED, "vjepa2_ac", "direct,window8", "validation,test")
              for sc in SCENES]
    return cells


def beyond_lines():
    n = C2["n"]
    cells = beyond_cells()
    count = lambda part: sum(c[0] == part for c in cells)
    titles = dict(BH1=f"BH-1 主比较（GPU，{count('BH-1')} 条）：补训 WB 的 BE × 3、互逆 + 上限 1 × 3、TF + 一致性 6 条",
                  BH2=f"BH-2 AC-small（v7.1，3 种子）、identity 参照、对流扩散的 TF（C-2，参照）（GPU，{count('BH-2')} 条）",
                  BH3=f"BH-3 官方 V-JEPA 2-AC（v7.1，种子 {SEED}；最慢）（GPU，{count('BH-3')} 条）")
    lines = ["# 超出训练时长的长程比较（只评测，不训练）：每个模型从 tick 0 出发预测时长 1、2、3、4、8、12、16、24、32（训练最长 8），"
             "16×16，验证段和测试段各 200 条；结果写 beyond-horizon/<标签>/<场景>/seed<种子>/<条件>.json。",
             "# 前提：c3-supp 的 WB 批已跑完（检查点在原处）；v7.1 的 AC 检查点和 C-2 的 identity、TF 任务目录还在；特征是 ../../features-v7/。",
             "# 用 run_jobs.py 的 --keep-going 跑：一条失败（退出码 1）时报告照样写出（原因在报告的 problems 里），其余各条和后面的段照跑。",
             "# 汇总按这张表清点 28 份报告：缺的、自检没过的都列在 summary.md 开头，不进任何均值和比较，汇总退出码为 1。"]
    for i, (part, label, job, sc, seed, c, routes, splits) in enumerate(cells):
        if not i or part != cells[i-1][0]:
            lines.append(f"# ===== {titles[part.replace('-', '')]} =====")
        lines.append(f"python tools/beyond_horizon.py --job {job} --features {feats(sc, n)} --routes {routes} --splits {splits} "
                     f"--output {BH_OUT}/{label}/{sc}/seed{seed}/{c}.json --device cuda:0" + (f" --ac-checkpoint {BH_AC}" if c == "vjepa2_ac" else ""))
    lines += ["# ===== BH-S 汇总（CPU，1 条）=====",
              f"python tools/summarize_beyond_horizon.py --results {BH_OUT} --output {OUT}/beyond-horizon-summary"]
    return lines


def job_lines(stage, *, v6_features="", partition=None, init=None, shards=4, batch=None, spectral_cap=None, damping_floor=None,
              scenes=None, conditions=None, seeds=None, reuse_calibration=False, supp_batches=None, supp_caps=None, scales=None,
              betas=None, method=None, responses=None):
    if stage != "scale-method" and method is not None:
        raise ValueError("--method 只用于 --stage scale-method")
    if stage != "scale-action-response" and responses is not None:
        raise ValueError("--responses 只用于 --stage scale-action-response")
    if stage == "scale-method":
        if scales is None or conditions is not None or reuse_calibration or v6_features or betas is not None or any(
                v is not None for v in (spectral_cap, damping_floor, partition, init, batch, supp_batches, supp_caps)):
            raise ValueError("--stage scale-method 只收而且必须给 --scales、--method，另可给 --scenes、--seeds")
        return scale_method_lines(scales, scenes or SCALE_METHOD["scenes"], seeds or (SEED,), method)
    if stage == "scale-action-response":
        # B1：只收而且必须给 --scales，另可给 --scenes、--seeds、--responses
        if scales is None or conditions is not None or reuse_calibration or v6_features or betas is not None or any(
                v is not None for v in (spectral_cap, damping_floor, partition, init, batch, supp_batches, supp_caps)):
            raise ValueError("--stage scale-action-response 只收而且必须给 --scales，另可给 --scenes、--seeds、--responses")
        return scale_action_response_lines(scales, scenes or SCALE_ACTION_RESPONSE["scenes"], seeds or (SEED,), responses)
    if (stage in ("scale-ladder", "scale-data", "scale-painter-only", "scale-identity", "scale-segment-truth", "scale-lr",
                  "scale-multires")) != (scales is not None):
        raise ValueError("--scales 只用于 --stage scale-ladder、scale-data、scale-painter-only、scale-identity、scale-segment-truth、scale-lr、"
                         "scale-multires，而且这七个阶段必须给（scale-ladder、scale-painter-only、scale-identity、scale-segment-truth、scale-lr："
                         "1m、3m、10m、30m 里的一个或几个；scale-multires：1m、3m；scale-data：30m）")
    if stage != "scale-segment-truth" and betas is not None:
        raise ValueError("--betas 只用于 --stage scale-segment-truth")
    if stage == "scale-segment-truth":
        if conditions is not None or reuse_calibration or v6_features or any(
                v is not None for v in (spectral_cap, damping_floor, partition, init, batch, supp_batches, supp_caps)):
            raise ValueError("--stage scale-segment-truth 只收 --scales、--scenes、--seeds、--betas")
        return scale_segment_truth_lines(scales, scenes or SCALE_SEGMENT_TRUTH["scenes"], seeds or (SEED,), betas)
    if stage == "scale-painter-only":
        if conditions is not None or reuse_calibration or v6_features or any(
                v is not None for v in (spectral_cap, damping_floor, partition, init, batch, supp_batches, supp_caps)):
            raise ValueError("--stage scale-painter-only 只收 --scales、--scenes、--seeds")
        return scale_painter_only_lines(scales, scenes or SCALE_PAINTER_ONLY["scenes"], seeds or (SEED,))
    if stage == "scale-lr":
        # LRDIV：只收 --scales、--scenes、--seeds（除数固定 3，运行包 §1b）
        if conditions is not None or reuse_calibration or v6_features or any(
                v is not None for v in (spectral_cap, damping_floor, partition, init, batch, supp_batches, supp_caps)):
            raise ValueError("--stage scale-lr 只收 --scales、--scenes、--seeds")
        return scale_lr_lines(scales, scenes or SCALE_SCENES, seeds or (SEED,))
    if stage == "scale-multires":
        # MRES：只收 --scales、--scenes、--seeds（μ 固定 1）
        if conditions is not None or reuse_calibration or v6_features or any(
                v is not None for v in (spectral_cap, damping_floor, partition, init, batch, supp_batches, supp_caps)):
            raise ValueError("--stage scale-multires 只收 --scales、--scenes、--seeds")
        return scale_multires_lines(scales, scenes or SCALE_MULTIRES["scenes"], seeds or (SEED,))
    if stage == "scale-identity":
        if conditions is not None or reuse_calibration or v6_features or any(
                v is not None for v in (spectral_cap, damping_floor, partition, init, batch, supp_batches, supp_caps)):
            raise ValueError("--stage scale-identity 只收 --scales、--scenes、--seeds")
        return scale_identity_lines(scales, scenes or SCALE_SCENES, seeds or (SEED,))
    if stage == "scale-data":
        if conditions is not None or reuse_calibration or v6_features or any(
                v is not None for v in (spectral_cap, damping_floor, partition, init, batch, supp_batches, supp_caps)):
            raise ValueError("--stage scale-data 只收 --scales、--scenes、--seeds")
        return scale_data_lines(scales, scenes or SCALE_SCENES, seeds or (SEED,))
    if stage == "scale-ladder":
        if conditions is not None or reuse_calibration or v6_features or any(
                v is not None for v in (spectral_cap, damping_floor, partition, init, batch, supp_batches, supp_caps)):
            raise ValueError("--stage scale-ladder 只收 --scales、--scenes、--seeds")
        return scale_lines(scales, scenes or SCALE_SCENES, seeds or (SEED,))
    if stage != "c1" and v6_features:
        raise ValueError("--v6-features 只用于 --stage c1（只有 C-1 的 double_well 是 200 条）")
    if stage != "c2" and (partition or init):
        raise ValueError("--temporal-partition / --readout-init 只用于 --stage c2（C-1 四个变体都排；C-3 固定用 C-2 定下的 dyadic-zero，"
                         "c3-xavier、c3-stab 固定用 dyadic-xavier）")
    if (stage == "c3") != (batch is not None):
        raise ValueError("--batch 只用于 --stage c3，而且 c3 必须给（1 = K16c、Kfull；2 = K32c、K64c）")
    if stage != "c3-stab" and (reuse_calibration or any(value is not None for value in (spectral_cap, damping_floor, scenes, conditions, seeds))):
        raise ValueError("--spectral-cap / --damping-floor / --scenes / --conditions / --seeds / --reuse-calibration 只用于 --stage c3-stab")
    if stage != "c3-supp" and (supp_batches is not None or supp_caps is not None):
        raise ValueError("--batches / --cap 只用于 --stage c3-supp")
    if stage == "beyond-horizon":
        return beyond_lines()
    if stage == "c3-supp":
        if supp_batches is None or (supp_caps is None and tuple(supp_batches) != ("WBc",)):
            raise ValueError("--stage c3-supp 要写 --batches 和 --cap（先出第一波 --batches W --cap 1，定下上限后再出其余各批，GPU_TASKS.md §8l；"
                             "限放大结构版：--batches WB --cap 1，第二波 --batches WBc 不写 --cap）")
        return supp_lines(supp_batches, supp_caps or ())
    if stage == "c3-stab":
        return c3s_lines(spectral_cap or "1", damping_floor or "0", scenes or SCENES, conditions or C3S_CONDITIONS, seeds or (SEED,),
                         reuse_calibration)
    if stage == "c3-xavier":
        return c3x_lines()
    if stage == "c3":
        if batch not in C3_BATCHES:
            raise ValueError(f"--batch 只能是 {sorted(C3_BATCHES)}")
        return c3_lines(batch)
    if stage == "b-v7.1":
        return b_lines(shards)
    if stage == "c1":
        if not v6_features:
            raise ValueError(V6_REQUIRED)
        if not Path(v6_features).is_absolute():
            raise ValueError(f"--v6-features 要写绝对路径（和 v7 试跑用的相同），不是 {v6_features}")
        return c1_lines(v6_features)
    if partition not in PARTITIONS or init not in INITS:
        raise ValueError("--stage c2 要显式给 --temporal-partition 和 --readout-init（C-1 汇总推荐的变体，或 Jerry 指定的）")
    return c2_lines(partition, init)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("b-v7.1", "c1", "c2", "c3", "c3-xavier", "c3-stab", "c3-supp", "beyond-horizon", "scale-ladder",
                                        "scale-data", "scale-painter-only", "scale-identity", "scale-segment-truth", "scale-method",
                                        "scale-action-response", "scale-lr", "scale-multires"), required=True)
    p.add_argument("--method", choices=tuple(SCALE_METHOD["methods"]), help="scale-method 必须给：打开哪一个方法开关（docs/segments/METHOD.md）")
    p.add_argument("--responses", help="scale-action-response：逗号分隔的臂，on（动作响应通道 B1）、noprop（去掉传播算子的对照），"
                                       f"默认 {','.join(SCALE_ACTION_RESPONSE['responses'])}")
    p.add_argument("--scales", help=f"scale-ladder、scale-painter-only、scale-identity、scale-segment-truth、scale-lr 必须给：逗号分隔的档位（{', '.join(SCALE_TIERS)}）；"
                                    f"scale-multires 必须给 {', '.join(SCALE_MULTIRES['tiers'])} 里的一个或两个；"
                                    f"scale-data（数据量对照）必须给 {', '.join(SCALE_DATA['tiers'])}")
    p.add_argument("--betas", help=f"scale-segment-truth：逗号分隔的分段真值权重 β，默认 {','.join(SCALE_SEGMENT_TRUTH['betas'])}"
                                   "（小档试权重；最终候选档位写 1）")
    p.add_argument("--batches", help="c3-supp 必须给：W（第一波）、CO（只开上限 3 条）、WB（限放大结构的第一波）或 WBc（BE-c 的第二波），各自单独一份文件；或逗号分隔的 1、2、3a、3b（第三批二选一，要带第一批：它用第一批的标定）")
    p.add_argument("--cap", help="c3-supp 必须给（WBc 除外）：F 的谱范数上限。第一波写 1 或 1,0.5；WB 写 1（对照的上限）；其余各批写第一波定下的 1 或 0.5")
    p.add_argument("--v6-features", default="", help="c1 必须给：v7 试跑用的 v6 double_well-200 特征目录（绝对路径）")
    p.add_argument("--temporal-partition", choices=PARTITIONS, help="c2 必须给：C-1 定下的时间一致性切分")
    p.add_argument("--readout-init", choices=INITS, help="c2 必须给：C-1 定下的 P_out 初始化")
    p.add_argument("--shards", type=int, default=4, help="b-v7.1：长时程测试集的编码切成几片（每片一张卡）")
    p.add_argument("--batch", type=int, choices=sorted(C3_BATCHES), help="c3 必须给：1 = K16c、Kfull（各 full + no_cons），2 = K32c、K64c（只 full）")
    p.add_argument("--spectral-cap", choices=C3S_CAPS, help="c3-stab：F 的谱范数上限（默认 1）")
    p.add_argument("--damping-floor", choices=C3S_FLOORS, help="c3-stab：阻尼下限（默认 0 = 不加）")
    p.add_argument("--scenes", help=f"c3-stab、scale-ladder、scale-data、scale-identity：逗号分隔的场景，默认 {','.join(SCENES)}（scale-ladder 默认 {','.join(SCALE_SCENES)}）")
    p.add_argument("--conditions", help=f"c3-stab：逗号分隔的条件，默认 {','.join(C3S_CONDITIONS)}（必须含 po_jepa_full）")
    p.add_argument("--seeds", help=f"c3-stab、scale-ladder、scale-data、scale-identity：逗号分隔的种子，默认 {SEED}（可选 {','.join(map(str, SEEDS_V71))}）")
    p.add_argument("--reuse-calibration", action="store_true",
                   help="c3-stab：加种子的第二份任务文件，不排标定和检查（沿用同一变体第一份任务文件的标定）")
    a = p.parse_args(argv)
    try:
        split = lambda text: None if text is None else tuple(x for x in text.split(",") if x)
        if a.seeds is not None and not all(x.isdigit() for x in split(a.seeds)):
            raise ValueError("--seeds 要写逗号分隔的整数")
        if a.batches is not None and not all(x in SUPP_BATCHES for x in split(a.batches)):
            raise ValueError(f"--batches 要写逗号分隔的批号（{', '.join(SUPP_BATCHES)}）")
        if a.cap is not None and not all(x in SUPP_CAPS for x in split(a.cap)):
            raise ValueError(f"--cap 要写 {' 或 '.join(SUPP_CAPS)}（第一波可以写 1,0.5）")
        lines = job_lines(a.stage, v6_features=a.v6_features, partition=a.temporal_partition, init=a.readout_init, shards=a.shards,
                          batch=a.batch, spectral_cap=a.spectral_cap, damping_floor=a.damping_floor, scenes=split(a.scenes),
                          conditions=split(a.conditions), seeds=None if a.seeds is None else tuple(int(x) for x in split(a.seeds)),
                          reuse_calibration=a.reuse_calibration,
                          supp_batches=None if a.batches is None else split(a.batches), supp_caps=split(a.cap), scales=split(a.scales),
                          betas=split(a.betas), method=a.method, responses=split(a.responses))
    except ValueError as error:
        p.error(str(error))
    sys.stdout.write("\n".join(lines)+"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

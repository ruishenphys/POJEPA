"""小规模验证和规模阶梯的任务文件：每行一个独立任务，按 “# =====” 分段，格式和
make_v7_jobs.py 相同，在 工作目录/full-model/po-jepa-full 里用 tools/run_jobs.py 跑，路径相对于这个目录。

CLEAN（2026-12-14，Jerry 定）：已跑完、结论已定的小规模验证阶段 b-v7.1、c1、c2、c3、c3-xavier、c3-stab 和统一补训 c3-supp
已从这里删掉（它们用的零初始化、K 消融 32/64/full、谱范数上限和阻尼下限也一起删了）。要重新生成那些任务文件，回到
full-model 45f3df5 或以前的提交。超出训练时长的长程比较（beyond-horizon，已跑完）的任务表保留，读的目录名写死。

  python tools/make_small_validation_jobs.py --stage beyond-horizon > jobs-beyond-horizon.txt
      # 超出训练时长的长程比较（2026-12-02，只评测，GPU_TASKS.md §8m）：补训 WB 的 12 个检查点、v7.1 的 AC-small/官方 AC、
      # C-2 的 identity 和对流扩散 TF，从 tick 0 预测到 32 个周期（训练最长 8），每种走法都报，tools/summarize_beyond_horizon.py 汇总。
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
      # taper0.05、balanced（CNORM 均衡分母）、lambda3m（CNORM λ 取 3m 档，不出 3m 本档）、perp1（CNORM 补空间特征值取 1）里的
      # 一个，每次只开一个（SSTR 另有 sinv、snyq、sinvnyq，以及整体流结构加两项的 lf-sinvnyq）；同档阶梯的 po_jepa_full 加这个开关，
      # VdP、DW 各一条。改前向的四个、balanced 和 SSTR 的四个先重新标定。
  python tools/make_small_validation_jobs.py --stage scale-action-response --scales 1m > jobs-action-response-1m.txt
      # 动作响应通道的训练臂（B1，docs/segments/B1.md）：同档阶梯的 po_jepa_full 加 --action-response on（画图部分多读物理部分对动作
      # 的响应）和 noprop（去掉传播算子的对照），VdP、DW 各一条；改前向，每条臂先重新标定。比较用同档阶梯里那条 TF 和 full。
  python tools/make_small_validation_jobs.py --stage scale-split --scales 1m --scenes double_well > jobs-scale-split-1m.txt
      # 一致性拆分对照（SPLIT，docs/segments/SPLIT.md，2026-12-13）：同档阶梯的 po_jepa_full 那行只换 --condition，出只开时间一致性
      # （po_jepa_time_only，λ_s = 0）和只开空间一致性（po_jepa_space_only，λ_t = 0）两条，λ 读同档阶梯的标定，写进同档阶梯的结果根，
      # 和阶梯的 full、无一致性对照、identity 同组配对；不排标定、不排 identity。第三条“一致性梯度不进画图部分”是 --stage scale-method
      # --method painterstop。
  python tools/make_small_validation_jobs.py --stage scale-lr --scales 30m,10m --scenes double_well > jobs-scale-lr3.txt
      # 学习率三分之一重跑（LRDIV，docs/segments/LRDIV.md；SCALE_LADDER_RUNBOOK.md §1b）：同档阶梯的 po_jepa_full 和同规模 TF 加
      # --lr-divisor 3（整条学习率日程除以 3），其余开关、数据、种子、步数逐字相同；每档另有检查一条、identity 一条和两条汇总。
      # 不排标定：读同档阶梯的标定文件（先从阶梯的 clone 复制）。结果根接 -lr3，不碰阶梯原来的结果根。
  python tools/make_small_validation_jobs.py --stage scale-multires --scales 1m,3m --scenes double_well > jobs-scale-multires.txt
      # 多分辨率对照臂（MRES，docs/segments/MRES.md；一致性审查 §3.1、§5 第 9 项）：同档阶梯的 matched_transformer 和
      # po_jepa_no_consistency 加 --multires-jepa 1（多一项 8×8 池化真值监督 μ·L_JEPA(Φ(RZ), RZ*)，μ = 1），其余开关、数据、种子、
      # 步数逐字相同；每档另有 identity 一条和两条汇总（和阶梯跨根配对）。只 1m、3m，默认只 DW。不排标定、不排检查：读同档阶梯的
      # 标定文件，要在跑过这一档阶梯的 clone 上跑（或先把阶梯的标定文件复制过来）。结果根接 -mr1，不碰阶梯原来的结果根。

共同的约定：
- 特征复用 v7 树编好的 `../../features-v7/<场景>-<条数>`（不重编码）；场景 advection_diffusion、double_well、van_der_pol，种子 1703。
- 每条 run.py 命令把变体开关全部写出（关着的也写），不依赖外面的环境变量（见 scale_flags）。
"""
import argparse
import sys

SCENES = ("advection_diffusion", "double_well", "van_der_pol")
SEED = 1703
SEEDS_V71 = (1703, 1704, 1705)
FEATURES = "../../features-v7"
RESULTS_V71, OUT = "../../results-v7/full/v7.1", "../../results-small-validation"
ENCODER, UPSTREAM = "../../checkpoints/vjepa2-vitg-fpc64-256.pth", "../../vjepa2"


def ds(scene, n) -> str:
    return f"--system {scene} --trajectories {n}"


def feats(scene, n) -> str:
    return f"{FEATURES}/{scene}-{n}"


# ---------- 规模阶梯（2026-12-04，SCALE；GPU_TASKS.md §8o，SCALE_LADDER_RUNBOOK.md）----------
# 每档四段：S<档>-C 标定、S<档>-C2 检查（读标定，所以另起一段）、S<档>-D 训练、S<档>-E 汇总。
# Jerry 12-04 14:27 卡上定：100 万 / 300 万 / 1000 万 / 3000 万 × {我们 full、同规模 TF} × 场景（先 VdP、DW，AD 后补）× 1 种子，
# 微批 32、2 万步（--updates 20000），用导师和机哥的卡。档位的宽度和 TF 形状在 configs/train/scale.yaml。
# 同规模 TF 是 matched_transformer（预登记规则选的普通 TF，不带一致性项，不要补跑标定），和 po_jepa_full 同一个变体、同一个结果根，
# summarize_v7 直接出两者的配对比较。每条命令把十一个变体开关和 --scale 全部写出，关着的也写（off、0、none；INV-fix1，Codex INV1
# 第 2 条）：run.py 对没写的开关沿用同名环境变量，省略就可能被机器上残留的 PO_JEPA_* 改成别的变体、写进名不副实的目录；
# 写全后环境变量和参数不同，run.py 在启动前就报错。
SCALE_TIERS = ("1m", "3m", "10m", "30m", "100m")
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
    "lambda3m": ("--consistency-weights-from 3m", "-lw3m", False, False),
    # CNORM 开关三（docs/segments/CNORM.md §3）：补空间特征值取 1，改前向，先重新标定
    "perp1": ("--complement-eigenvalue unit", "-perp1", True, False),
    # LF（2026-12-14，正式方法候选；docs/segments/LF.md）：整体流结构，改前向和目标式（λ_t 记 0），先重新标定；lfd 再加模态动作驱动
    "lf": ("--structure lf", "-lf", True, False), "lfd": ("--structure lf-drive", "-lfd", True, False),
    # SSTR（2026-12-15，统一方案 §2.2、§2.3；docs/segments/SSTR.md）：空间一致性结构开关，改空间项的梯度，先重新标定。sinv = 尺度不变空间项，
    # snyq = 位置特征去混叠，sinvnyq = 两个都开；lf-sinvnyq = 整体流结构再开两个（正式方法候选：LF 下训练里只剩空间这一项一致性）
    "sinv": ("--space-structure inv", "-sinv", True, False), "snyq": ("--space-structure nyq", "-snyq", True, False),
    "sinvnyq": ("--space-structure inv-nyq", "-sinvnyq", True, False),
    "lf-sinvnyq": ("--structure lf --space-structure inv-nyq", "-lf-sinvnyq", True, False),
    # SSTR2（2026-12-15，docs/segments/SSTR2.md）：sdg = 粗输入带块内一阶矩；sinvnyqdg = 三个都开；lf-sinvnyqdg = 整体流结构再开三个。
    # 只在门槛（文档 §5）满足后才排进正式方法；TF 的对应臂是 scale-multires-dg
    "sdg": ("--space-structure dg", "-sdg", True, False), "sinvnyqdg": ("--space-structure inv-nyq-dg", "-sinvnyqdg", True, False),
    "lf-sinvnyqdg": ("--structure lf --space-structure inv-nyq-dg", "-lf-sinvnyqdg", True, False)})
WIDE_DYNAMICS_TIERS = ("1m", "3m")   # 和 runtime.checks.WIDE_DYNAMICS_TIERS 相同（测试核对）
# Codex METHOD1b P2：每条行把没选的方法开关显式写成默认值，父环境里残留的 PO_JEPA_* 方法开关和它不同时 run.py 报错，
# 保证一条臂只差一个开关（顺序和 run.py 的参数顺序相同）。CNORM 的两个开关同样钉成默认值
METHOD_DEFAULT_FLAGS = (("--coarse-state", "0"), ("--painter-consistency", "pass"), ("--action-budget", "0.05"),
                        ("--dynamics-width", "tier"), ("--cutoff-taper", "0"), ("--consistency-weights-from", "own"),
                        ("--consistency-normalization", "lemma"), ("--complement-eigenvalue", "mean"),
                        ("--structure", "be"),   # LF：结构开关同样钉成默认值
                        ("--space-structure", "off"))   # SSTR：同理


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
    source = ("docs/segments/CNORM.md, 2026-12-13" if method in ("balanced", "lambda3m", "perp1") else
              "docs/segments/LF.md, 2026-12-14" if method in ("lf", "lfd") else
              "docs/segments/SSTR.md, 2026-12-15" if method in ("sinv", "snyq", "sinvnyq", "lf-sinvnyq") else
              "docs/segments/SSTR2.md, 2026-12-15" if method in ("sdg", "sinvnyqdg", "lf-sinvnyqdg") else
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
        chosen = {token for token in flag.split() if token.startswith("--")}   # SSTR：lf-sinvnyq 一条臂开两个开关
        pins = " ".join(f"{name} {value}" for name, value in METHOD_DEFAULT_FLAGS if name not in chosen)
        root, flags = scale_method_root(tier, method), f"{scale_flags(tier)} {flag} {pins}"
        if calibrate:
            lines.append(f"# ===== S{tier}-MC calibration (GPU, {len(scenes)} commands): sigma_z, "
                         + ("lambda_s (lambda_t = 0: time consistency by structure)" if method in ("lf", "lfd", "lf-sinvnyq", "lf-sinvnyqdg")
                            else "lambda_t, lambda_s")
                         + " for the switched structure =====")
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


# ---------- 一致性拆分对照（2026-12-13，SPLIT；docs/segments/SPLIT.md）----------
# 一致性审查（项目文件夹 unified-plan/consistency-audit/2026-12-13_consistency-method-audit.md §5 第 5 项）：1m 档“去掉一致性反而高
# 2.44 点”要拆开看是时间项、空间项，还是一致性梯度进了画图部分。后者是方法开关臂 --stage scale-method --method painterstop；
# 前两者是这里的两个单项消融：po_jepa_time_only（λ_s = 0）、po_jepa_space_only（λ_t = 0），λ 取同档阶梯的标定，模型和初值和同档
# po_jepa_full 逐位相同。每条行和同档阶梯的 po_jepa_full 那行逐字相同，只换 --condition；写进同档阶梯的结果根（同一个变体），
# 和阶梯的 full、无一致性对照、TF、identity 同组配对：summarize_v7 出 full − time_only、full − space_only（跨版本时先核兼容性），
# summarize_ladder 出 time_only − full、space_only − full（和 no_consistency − full 同一方向）。不排标定、不排 identity（读同档阶梯的）。
SCALE_SPLIT = dict(scenes=("van_der_pol", "double_well"), conditions=("po_jepa_time_only", "po_jepa_space_only"))


def scale_split_lines(tiers, scenes, seeds=(SEED,)):
    """一致性拆分对照：每档 S<档>-X 训练加评测（time_only、space_only × 场景 × 种子），S<档>-XE 汇总（summarize_v7 和阶梯主分数，
    输出名接 -split，不覆盖阶梯原来的汇总）。前提：这一档阶梯的标定文件已从阶梯的 clone 复制到本 clone 的 configs/calibration/，
    结果根里已有同档阶梯的 po_jepa_full、po_jepa_no_consistency 和 identity（主分数的分母）。"""
    tiers, scenes, seeds = tuple(tiers), tuple(scenes), tuple(seeds)
    if not tiers or not set(tiers) <= set(SCALE_TIERS) or len(set(tiers)) != len(tiers):
        raise ValueError(f"--stage scale-split 的 --scales 只能是不重复的 {', '.join(SCALE_TIERS)}")
    if not scenes or not set(scenes) <= set(SCALE_SPLIT["scenes"]) or len(set(scenes)) != len(scenes):
        raise ValueError(f"--stage scale-split 的 --scenes 只能是不重复的 {', '.join(SCALE_SPLIT['scenes'])}")
    if not seeds or not set(seeds) <= set(SEEDS_V71) or len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds 只能是不重复的 {', '.join(map(str, SEEDS_V71))}")
    tiers = tuple(sorted(tiers, key=SCALE_TIERS.index, reverse=True))
    n, updates = SCALE_TRAINING["n"], SCALE_TRAINING["updates"]
    # 这份任务文件给机哥，注释写英文
    lines = [f"# Scale ladder, consistency split (SPLIT, 2026-12-13): tiers {', '.join(tiers)}; scenes {', '.join(scenes)}; seeds "
             f"{', '.join(map(str, seeds))}; {n} trajectories x {updates} updates, microbatch 32. Two single-term ablations of po_jepa_full: "
             "po_jepa_time_only (temporal consistency only, lambda_s = 0) and po_jepa_space_only (spatial consistency only, lambda_t = 0); "
             "the other lambda is the tier's calibrated value, the model and its initial weights are those of po_jepa_full. "
             "Every line is the tier's ladder po_jepa_full line with only --condition changed.",
             "# Run it from a second clone in the same work folder (never pull the ladder clone), after copying each tier's ladder "
             "calibration file into configs/calibration/ (no calibration lines here). The lines write into the tier's ladder result "
             "folder, next to po_jepa_full, po_jepa_no_consistency and identity, which the summaries pair them with.",
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on."]
    for tier in tiers:
        root, flags = scale_root(tier), scale_flags(tier)
        jobs = [(sc, seed, c) for c in SCALE_SPLIT["conditions"] for sc in scenes for seed in seeds]
        lines.append(f"# ===== S{tier}-X training + evaluation (GPU, {len(jobs)} independent commands: "
                     f"{' and '.join(SCALE_SPLIT['conditions'])}; same calibration as the tier's ladder) =====")
        lines += [f"python run.py run {ds(sc, n)} --updates {updates} --seed {seed} --condition {c} {flags} "
                  f"--features-root {feats(sc, n)} --device cuda:0 --output {root}/{sc}/seed{seed}/{c}" for sc, seed, c in jobs]
        tag = "-".join(scenes)
        lines.append(f"# ===== S{tier}-XE summary (CPU, 2 commands): the v7 tables with po_jepa_full minus each ablation, and the ladder "
                     "score with each ablation minus po_jepa_full (needs the tier's identity line in the same folder) =====")
        lines.append(f"python tools/summarize_v7.py --results {root} --output {root}/summary-{tag}-split")
        lines.append(scale_score_line((root,), f"{tag}-split"))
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


def scale_multires_root(tier, moments=False) -> str:
    """结果根：阶梯的根接 -mr1（和 summarize_small_validation.variant_label 同一写法），如 ...-s1m-mr1；SSTR2 的带矩臂在 -mr1 前面接 -sdg
    （variant_label 里空间结构开关排在多分辨率臂前面），如 ...-s1m-sdg-mr1。"""
    return f"{scale_root(tier)}"+("-sdg" if moments else "")+f"-mr{SCALE_MULTIRES['mu']}"


def scale_multires_flags(tier, moments=False) -> str:
    """和同档阶梯逐字相同，后面加 --multires-jepa 1；SSTR2 的带矩臂再加 --space-structure dg（两边的 8×8 粗输入都带块内一阶矩）。"""
    return f"{scale_flags(tier)} --multires-jepa {SCALE_MULTIRES['mu']}"+(" --space-structure dg" if moments else "")


def scale_multires_lines(tiers, scenes, seeds=(SEED,), moments=False):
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
    head = ("# Block-moment variant of the multi-resolution arm (SSTR2, docs/segments/SSTR2.md): both conditions also read the 2x2 "
            "block first moments of the pooled 8x8 start (--space-structure dg), so on 8x8 the Transformer gets what PO-JEPA with dg gets. "
            "Needs the tier's ~sdg calibration (scale-method --method sdg calibration lines) for sigma_z. The pairs are against the tier's "
            "PO-JEPA with dg (the scale-method --method sdg folder, run it first); the ladder's plain Transformer and no-consistency "
            "control have no dg version, so only the two pairs against po_jepa_full come out.") if moments else None
    lines = [f"# Multi-resolution control arm (MRES, decided 2026-12-13): tiers {', '.join(tiers)}; scenes {', '.join(scenes)}; seeds "
             f"{', '.join(map(str, seeds))}; {n} trajectories x {updates} updates, microbatch 32. Every line is the tier's ladder line "
             f"for matched_transformer or po_jepa_no_consistency plus --multires-jepa {mu}: the training loss gets one more JEPA term "
             "on the 8x8 grid (the 16->8 average pooling R applied to both the start and the true future, weight 1).",
             "# Run on the clone that ran this tier of the scale ladder (it reads the tier's calibration file, no calibration or check "
             f"lines here). Results go to new folders ending in -mr{mu}; the ladder's folders are not touched, the summaries read both.",
             "# 'gradients ... non-finite' means the model diverged, not a hardware fault: note the line and the update, the other jobs go on."]
    if head is not None:
        lines.insert(1, head)
    for tier in tiers:
        # SSTR2（Codex P2-1）：带矩臂配的是同档带矩的主结构（--method sdg 的根，同一个 space_structure 变体键），不是不带矩的阶梯：
        # 汇总按“臂的标签去掉多分辨率键”找基线，阶梯分数工具按“根去掉 -mr1”找，两边都落在 ...-sdg
        root, flags = scale_multires_root(tier, moments), scale_multires_flags(tier, moments)
        ladder = scale_method_root(tier, "sdg") if moments else scale_root(tier)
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
BH_N = 2000                                  # 读的都是 2000 条的检查点（C-2、c3-supp、v7.1）
# c3-supp WB 的结果根（BE、互逆 + 谱上限 1）和 TF + 一致性的根；TF 在 DW、VdP 上各 3 个种子
BH_SUPP_ROOTS = (("c3-supp-be", f"{OUT}/c3-supp/dyadic-invb-K16c-be"), ("c3-supp-sn1", f"{OUT}/c3-supp/dyadic-invb-K16c-sn1"))
BH_TF_ROOT = f"{OUT}/c3-supp/dyadic-zero-tf"
BH_DW_VDP = ("double_well", "van_der_pol")


def beyond_cells():
    """(段, 标签, 任务目录, 场景, 种子, 条件, 走法, 划分)。段：BH-1 主比较（c3-supp WB 的 12 条），BH-2 AC-small 和参照，BH-3 官方 AC。
    CLEAN：c3-supp 阶段已删，这里按它当时的写法把目录名写死（BH_SUPP_ROOTS、BH_TF_ROOT），生成的任务行和 45f3df5 逐字相同。"""
    po = "unit,direct"
    cells = []
    for label, root in BH_SUPP_ROOTS:
        cells += [("BH-1", label, f"{root}/{sc}/seed{SEED}/po_jepa_full", sc, SEED, "po_jepa_full", po, "test") for sc in SCENES]
    cells += [("BH-1", "c3-supp-tf", f"{BH_TF_ROOT}/{sc}/seed{seed}/transformer_consistency", sc, seed,
               "transformer_consistency", "unit,direct", "validation,test") for sc in BH_DW_VDP for seed in SEEDS_V71]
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
    n = BH_N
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


def job_lines(stage, *, scenes=None, seeds=None, scales=None, betas=None, method=None, responses=None):
    if stage != "scale-method" and method is not None:
        raise ValueError("--method 只用于 --stage scale-method")
    if stage != "scale-action-response" and responses is not None:
        raise ValueError("--responses 只用于 --stage scale-action-response")
    if stage != "scale-segment-truth" and betas is not None:
        raise ValueError("--betas 只用于 --stage scale-segment-truth")
    if stage == "beyond-horizon":
        if any(v is not None for v in (scenes, seeds, scales)):
            raise ValueError("--stage beyond-horizon 不收别的参数")
        return beyond_lines()
    if scales is None:
        raise ValueError(f"--stage {stage} 必须给 --scales（1m、3m、10m、30m 里的一个或几个；scale-data：30m）")
    seeds = seeds or (SEED,)
    if stage == "scale-method":
        return scale_method_lines(scales, scenes or SCALE_METHOD["scenes"], seeds, method)
    if stage == "scale-action-response":
        return scale_action_response_lines(scales, scenes or SCALE_ACTION_RESPONSE["scenes"], seeds, responses)
    if stage == "scale-split":
        return scale_split_lines(scales, scenes or SCALE_SPLIT["scenes"], seeds)
    if stage in ("scale-multires", "scale-multires-dg"):
        return scale_multires_lines(scales, scenes or SCALE_MULTIRES["scenes"], seeds, moments=stage == "scale-multires-dg")
    if stage == "scale-segment-truth":
        return scale_segment_truth_lines(scales, scenes or SCALE_SEGMENT_TRUTH["scenes"], seeds, betas)
    if stage == "scale-painter-only":
        return scale_painter_only_lines(scales, scenes or SCALE_PAINTER_ONLY["scenes"], seeds)
    if stage == "scale-lr":
        return scale_lr_lines(scales, scenes or SCALE_SCENES, seeds)
    if stage == "scale-identity":
        return scale_identity_lines(scales, scenes or SCALE_SCENES, seeds)
    if stage == "scale-data":
        return scale_data_lines(scales, scenes or SCALE_SCENES, seeds)
    if stage == "scale-ladder":
        return scale_lines(scales, scenes or SCALE_SCENES, seeds)
    raise ValueError(f"没有阶段 {stage}")


STAGES = ("beyond-horizon", "scale-ladder", "scale-data", "scale-painter-only", "scale-identity", "scale-segment-truth", "scale-method",
          "scale-action-response", "scale-lr", "scale-split", "scale-multires", "scale-multires-dg")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--method", choices=tuple(SCALE_METHOD["methods"]), help="scale-method 必须给：打开哪一个方法开关（docs/segments/METHOD.md）")
    p.add_argument("--responses", help="scale-action-response：逗号分隔的臂，on（动作响应通道 B1）、noprop（去掉传播算子的对照），"
                                       f"默认 {','.join(SCALE_ACTION_RESPONSE['responses'])}")
    p.add_argument("--scales", help=f"scale-* 各阶段必须给：逗号分隔的档位（{', '.join(SCALE_TIERS)}）；"
                                    f"scale-data（数据量对照）必须给 {', '.join(SCALE_DATA['tiers'])}；"
                                    f"scale-multires（多分辨率对照臂）只收 {', '.join(SCALE_MULTIRES['tiers'])}")
    p.add_argument("--betas", help=f"scale-segment-truth：逗号分隔的分段真值权重 β，默认 {','.join(SCALE_SEGMENT_TRUTH['betas'])}"
                                   "（小档试权重；最终候选档位写 1）")
    p.add_argument("--scenes", help=f"scale-* 各阶段：逗号分隔的场景，默认 {','.join(SCALE_SCENES)}（scale-ladder 可加 advection_diffusion）")
    p.add_argument("--seeds", help=f"scale-* 各阶段：逗号分隔的种子，默认 {SEED}（可选 {','.join(map(str, SEEDS_V71))}）")
    a = p.parse_args(argv)
    try:
        split = lambda text: None if text is None else tuple(x for x in text.split(",") if x)
        if a.seeds is not None and not all(x.isdigit() for x in split(a.seeds)):
            raise ValueError("--seeds 要写逗号分隔的整数")
        lines = job_lines(a.stage, scenes=split(a.scenes), seeds=None if a.seeds is None else tuple(int(x) for x in split(a.seeds)),
                          scales=split(a.scales), betas=split(a.betas), method=a.method, responses=split(a.responses))
    except ValueError as error:
        p.error(str(error))
    sys.stdout.write("\n".join(lines)+"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

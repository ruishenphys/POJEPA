"""推荐入口：自动捕获完整输出和真实退出码，结果目录可以直接回传。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ADDON_ENTRY=('calibrate-addon','check-addon')
# TIERDW-fix1（Codex 2026-12-20 P3）：equal-step 的条件白名单，和子进程的 v7jobs.EQUAL_STEP_CONDITIONS 相同（测试核对两者一致），
# 启动器不再放行子进程马上拒绝的任务（例如档位下的 dino_wm_small、jepa_wm_small）
EQUAL_STEP_CONDITIONS=('matched_transformer','po_jepa_no_consistency','po_jepa_time_only','po_jepa_space_only','transformer_consistency',
                       'fixed_fourier','koopman','po_jepa_rollout_sup')
OPEN_FILES=16384   # DATA8K：训练每碰到一条轨迹就内存映射一个特征文件、占一个文件描述符（cache._VERIFIED_CACHE 留着它），8000 条要约 7700 个


def _open_files(parser):
    """DATA8K：把本进程（子进程继承）的打开文件数软上限提到 OPEN_FILES（不超过硬上限）；做不到就在开训前报错，不在训练半路
    以 Too many open files 停下。没有 resource 模块的系统（Windows）不查。"""
    try:
        import resource
    except ImportError:
        return
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    want=OPEN_FILES if hard==resource.RLIM_INFINITY else min(OPEN_FILES,hard)
    if soft!=resource.RLIM_INFINITY and soft<want:
        resource.setrlimit(resource.RLIMIT_NOFILE,(want,hard));soft=want
    if soft!=resource.RLIM_INFINITY and soft<OPEN_FILES:
        parser.error(f'--trajectories 8000 要能同时打开约 7700 个特征文件，本机打开文件数上限只有 {soft}（硬上限 {hard}）：'
                     f'请先 ulimit -n {OPEN_FILES}（或让管理员调高硬上限）再跑')   # 16 §5：补跑子命令交给 po_jepa.runtime.addon.entry，v7 的 cli.py 不动


def _stage1_anchor(system):
    """P2：物理系统的锚数据集串（po_jepa.stage1_systems.SYSTEM_SCENES 的第一个）；在本进程里按源码目录导入，不碰已安装的旧版本。"""
    src=str(Path(__file__).resolve().parent/'src')
    if src not in sys.path:sys.path.insert(0,src)
    from po_jepa import stage1_systems
    return stage1_systems.SYSTEM_SCENES[system][0]


def main(argv=None):
    """只启动当前解释器的唯一运行实现；help没有缓存、权重或GPU访问。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('check','train','evaluate','run','resume','calibrate','sweep','transfer',
                        'calibrate-addon','check-addon','d4','spectral-gap','equal-step'))
    parser.add_argument('--features-root',required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--training-run',type=Path)
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--seed',type=int,choices=(1703,1704,1705,2703,2704),default=1703,help='预登记种子；calibrate 只用 1703；P2：2703、2704 只给学习曲线（探索性）')
    parser.add_argument('--system',choices=('double_well','van_der_pol','multi_particle','advection_diffusion','landscape','gray_scott','push','pendulum','bouncing_balls','wave','cart_pole','spring_chain','tabletop','oscillator_net','forced_bodies','unequal_collisions','projectile','spring_oscillator','open_chain','tilt_single_puck','tilt_many_pucks','push_single_puck','push_all_pucks','push_one_puck_of_many','fixed_axis_wheel','rolling_incline'),
                        help='v7：物理系统')
    parser.add_argument('--variant',default='',help='v7 可调数据集的调节项，例如 gain=2,axes=x；须与编码时相同（见 src/po_jepa/variants.py）')
    parser.add_argument('--trajectories',type=int,choices=(200,500,2000,8000),help='v7：轨迹总条数（划分 80/10/10；8000 = 2000 条的数据集加 6000 条只进训练段，验证段、测试段和标定沿用 2000 条，见 po_jepa/datasets.py）')
    parser.add_argument('--updates',type=int,required=True,choices=(500,2000,10000,20000),help='v7：每个条件的训练步数（2000 试跑，10000 正式；20000 = 规模阶梯的“训练量放大”，微批 32；P2：500 = 端到端冒烟档，微批 32，不进正式结果）')
    # P2（2026-12-20，Stage 1 系统级训练）：按物理系统训练（四系统预登记：每个 (臂, 种子, 系统) 一个模型，系统内各场景合并训练）
    parser.add_argument('--physics-system',choices=('kinematics','newton','collisions','rotation','vibration'),help='P2：按物理系统训练（po_jepa/stage1_systems.py 的 SYSTEM_SCENES，每个训练场景一个 v1.4 数据集串，混合数据名就是系统名，锚数据集自动设）；不再写 --system/--variant/--trajectories/--mixture；--features-root 下每个场景一个子目录 <数据集标签>；设 PO_JEPA_MIXTURE 和 PO_JEPA_DATASET')
    parser.add_argument('--scene-train-counts',help='P2：每场景训练条数 <键>=<n>,…（键 = 生成器名，多场景生成器写 <生成器>/<场景>；训练编号 = physlaw.textbook.train_ids(n)，多场景按编码缓存的场景标签过滤；没写的数据集照旧 1600 条；验证、测试段不变；不进标定名）；设 PO_JEPA_SCENE_TRAIN_COUNTS')
    parser.add_argument('--smoke-eval-count',type=int,help='P2：端到端冒烟档，每个数据集的验证段、测试段只取开头这么多条（1…200）；只和 --updates 500 一起用，不进任何正式结果；设 PO_JEPA_SMOKE_EVAL_COUNT')
    parser.add_argument('--threads',type=int,help='P2：子进程的 CPU 线程数（torch.set_num_threads、OMP/MKL）；同机多进程时按 CPU 核数 ÷ 进程数写；设 PO_JEPA_THREADS')
    parser.add_argument('--condition',choices=('po_jepa_full','po_jepa_no_consistency','matched_transformer','identity',
                        'vjepa2_ac_small','vjepa2_ac','po_jepa_time_only','po_jepa_space_only','transformer_consistency',
                        'fixed_fourier','koopman','po_jepa_rollout_sup','dino_wm_small','jepa_wm_small','painter_only'),help='v7：run/resume/evaluate 每次只跑一个条件，可并行提交（po_jepa_time_only 起 6 个是补跑的新条件，07 §2.6、08 §6；dino_wm_small、jepa_wm_small 是 DINO-WM、JEPA-WM 参数匹配基线，2026-11-25；painter_only 是只有画图部分的训练臂，只在 --scale 档位下，AUDIT1 #7，2026-12-05）')
    parser.add_argument('--ac-checkpoint',type=Path,help='v7：vjepa2_ac 需要的官方权重 vjepa2-ac-vitg.pt')
    parser.add_argument('--id-space',type=int,choices=(2000,),help='D5：子集的编号空间（只接 --trajectories 500 --id-space 2000：500 条从 2000 条的编号里取，训练 0–399、验证 1600–1649、测试 1800–1849，见 po_jepa/datasets.py SUBSETS）；混合数据清单写成 500of2000 时锚数据集要带它')
    parser.add_argument('--test-variant',help='v7 transfer：测试集的调节项（--system/--variant/--trajectories 写训练用的基础数据集）')
    parser.add_argument('--base-calibration',choices=('v7-import','local'),help='S26a，只用于 calibrate-addon/check-addon：基础标定的来源；默认 v7-import（导入的 v7 标定），v8 任务表的补跑用 local（本目录 run.py calibrate 写的）')
    parser.add_argument('--limit-run',type=Path,help='v7.1 equal-step：po_jepa_full 的任务目录；--training-run 的条件截到它实际训练的步数再评测')
    # S28c：S28b 的两个变体开关改成命令行参数（tools/run_jobs.py 按 argv 执行，任务行前面不能加环境变量）；不写时沿用环境变量（S28b 写法），
    # 写了就以参数为准，和已设的环境变量不同时报错，不让两处说法打架
    parser.add_argument('--temporal-partition',choices=('bisection','dyadic'),help='S28b M1：时间一致性切分（默认二等分）；设 PO_JEPA_TEMPORAL_PARTITION')
    # CLEAN（2026-12-14）：--readout-init、--modes、--spectral-cap、--damping-floor 对应的零初始化、K 消融 32/64/full、谱范数上限和
    # 阻尼下限已删；参数保留（已发出的任务行都显式写了默认值），只收默认值
    parser.add_argument('--readout-init',choices=('xavier',),help='S28b M2：P_out 初始化，只剩 Xavier；设 PO_JEPA_READOUT_INIT')
    # C3（2026-11-22 方案 B）：同一写法，参数和已设的环境变量不同时报错
    parser.add_argument('--modes',choices=('16',),help='C3：空间基底数 K，只剩 16 固定；设 PO_JEPA_MODES')
    parser.add_argument('--complement',choices=('none','shared'),help='C3：补空间（默认 none；shared = 方案 B，前 K 个模态照常、补空间整体保留并参与演化）；设 PO_JEPA_COMPLEMENT')
    # G14（2026-11-25，导师建议试更小的一致性系数）：λ_t / λ_s 在本变体标定值上再乘 0.5 或 0.25；同一写法，和已设的环境变量不同时报错
    parser.add_argument('--time-weight-scale',choices=('1','0.5','0.25'),help='G14：λ_t 乘这个系数（默认 1）；设 PO_JEPA_TIME_WEIGHT_SCALE')
    parser.add_argument('--space-weight-scale',choices=('1','0.5','0.25'),help='G14：λ_s 乘这个系数（默认 1）；设 PO_JEPA_SPACE_WEIGHT_SCALE')
    parser.add_argument('--spectral-cap',choices=('none',),help='STAB 已删：只收 none（不限谱范数）；设 PO_JEPA_SPECTRAL_CAP')
    parser.add_argument('--damping-floor',choices=('0',),help='STAB 已删：只收 0（不加阻尼下限）；设 PO_JEPA_DAMPING_FLOOR')
    # INV（2026-11-30，Jerry 定方案一“读入读出互逆”）：同一写法，和已设的环境变量不同时报错
    # SEG（2026-11-30 统一方案）：分段真值监督 β（0 = 不加）；和 G14 缩放一样不另标定
    parser.add_argument('--segment-truth',choices=('0','0.5','1','2'),help='SEG：总目标多一项 w(s)·β·L_JEPA(分段终点, 真值)，β 取这个值（默认 0 = 不加）；只用于 po_jepa_full、po_jepa_space_only、transformer_consistency；设 PO_JEPA_SEGMENT_TRUTH')
    parser.add_argument('--readout-inverse',choices=('off','a','b'),help='INV：读入读出互逆 W_in W_out = I（默认 off；a = W_in = Uᵀ、W_out = U；b = 带尺度 S 和自由读出 G）；设 PO_JEPA_READOUT_INVERSE')
    # BE（2026-11-30 统一方案第二阶段）：限放大结构，同一写法，和已设的环境变量不同时报错
    parser.add_argument('--bounded-expansion',choices=('off','be','bec'),help='BE：限放大结构（默认 off；be = 注意力只按相对位置连接并列归一、非线性项增益和阻尼绑定、A 不读输入均值；bec = 同上但打分加有界的内容项）；只接 --complement shared 加 --readout-inverse a|b，和 --spectral-cap、--damping-floor 互斥；设 PO_JEPA_BOUNDED_EXPANSION')
    # SCALE（2026-12-04 规模阶梯）：同一写法，和已设的环境变量不同时报错
    parser.add_argument('--scale',choices=('base','1m','3m','10m','30m'),help='SCALE：参数规模档位（默认 base = 22.8 万；其余见 configs/train/scale.yaml），只接主结构 --modes 16 --complement shared --readout-inverse b --bounded-expansion be，条件只收 po_jepa_full、po_jepa_no_consistency、matched_transformer、painter_only、单项消融 po_jepa_time_only、po_jepa_space_only 和有真值滚动对照 po_jepa_rollout_sup（run、transfer 另收不建模型的 identity）；设 PO_JEPA_SCALE')
    # METHOD（2026-12-05，进步空间分析 §4 第 7 项）：四个方法开关，默认都关；同一写法，和已设的环境变量不同时报错（docs/segments/METHOD.md）
    parser.add_argument('--coarse-state',choices=('0','0.1','1'),help='METHOD 一：动力学状态的无标签粗尺度损失 λ_g（默认 0 = 不加）；只用于 BE 主结构的 po_jepa_full、po_jepa_no_consistency，λ 沿用同一变体的标定；先跑 tools/fit_coarse_code.py；设 PO_JEPA_COARSE_STATE')
    parser.add_argument('--painter-consistency',choices=('pass','stop'),help='METHOD 二：stop = 两项一致性的梯度不更新画图部分（默认 pass）；只用于 BE 主结构的 po_jepa_full，λ 沿用同一变体的标定；设 PO_JEPA_PAINTER_CONSISTENCY')
    parser.add_argument('--action-budget',choices=('0.05','0.2'),help='METHOD 三：BE 动作通路随状态变部分的预算 c_B·|a|_max（默认 0.05）；改前向，要重新 calibrate；设 PO_JEPA_ACTION_BUDGET')
    parser.add_argument('--dynamics-width',choices=('tier','wide'),help='METHOD 三：wide = 同档加宽动力学（只在 --scale 1m、3m；参数从画图部分前馈里扣，同一个 TF）；改前向，要重新 calibrate；设 PO_JEPA_DYNAMICS_WIDTH')
    parser.add_argument('--cutoff-taper',choices=('0','0.05'),help='METHOD 四：谱截断处特征值平滑收拢的窗宽 δ_rel（默认 0 = 不收拢）；改前向，要重新 calibrate；设 PO_JEPA_CUTOFF_TAPER')
    # B1（2026-12-06）：动作响应通道，默认 off；同一写法，和已设的环境变量不同时报错（docs/segments/B1.md）
    parser.add_argument('--action-response',choices=('off','on','noprop'),help='B1：画图部分多读物理部分对动作的响应 S_τ（on；noprop = 去掉传播算子的对照 S⁰），默认 off；只接主结构 --bounded-expansion be，只用于 po_jepa_full、po_jepa_no_consistency 和 calibrate；改前向，要重新 calibrate；设 PO_JEPA_ACTION_RESPONSE')
    # LRDIV（2026-12-12，阶梯 10m、30m 按运行包 §1b 用 1e-3/3 重跑）：同一写法，和已设的环境变量不同时报错（docs/segments/LRDIV.md）
    parser.add_argument('--lr-divisor',choices=('1','3'),help='LRDIV：学习率整条日程除以这个数（默认 1；3 = 峰值 1e-3/3、地板 lr_min/3，预热和衰减步数不变）；只接 --scale 档位的主结构，只用于 po_jepa_full、po_jepa_no_consistency、matched_transformer（run 另收不训练的 identity）和 check，不另标定（读同档阶梯的标定）；设 PO_JEPA_LR_DIVISOR')
    # CNORM（2026-12-13，一致性审查 §5 第 6、7 项）：一致性目标的两个开关，默认关；同一写法，和已设的环境变量不同时报错（docs/segments/CNORM.md）
    parser.add_argument('--consistency-weights-from',choices=('own','1m','3m','10m','30m'),help='CNORM 一：λ_t、λ_s 读同一变体在这一档的标定（默认 own = 本档自己的；σ_z 仍读本档的）；只接 --scale 档位下 BE 主结构的 po_jepa_full，不另标定，calibrate 不收；设 PO_JEPA_CONSISTENCY_WEIGHTS_FROM')
    parser.add_argument('--consistency-normalization',choices=('lemma','balanced'),help='CNORM 二：一致性两项的分母（默认 lemma = 引理 5.4 的 c(Π)² 和 τ²；balanced = 各时长均衡的 c₁(Π)² = (Σ_{i≥2} min(t_{i−1},τ_i))² 和 1）；只接 BE 主结构的 po_jepa_full、po_jepa_no_consistency 和 calibrate；改了损失量级，要重新 calibrate；设 PO_JEPA_CONSISTENCY_NORMALIZATION')
    # CNORM 开关三（2026-12-13，一致性审查 §5 第 8 项；docs/segments/CNORM.md §3）：补空间特征值与网格无关，默认关；写法同上
    parser.add_argument('--complement-eigenvalue',choices=('mean','unit'),help='CNORM 三：补空间 A_perp 读的特征值 λ_⊥（默认 mean = 被截掉的特征值的均值，随网格变；unit = 常数 1，谱中心，与网格无关）；只接 BE 主结构的 po_jepa_full、po_jepa_no_consistency 和 calibrate；改前向，要重新 calibrate；设 PO_JEPA_COMPLEMENT_EIGENVALUE')
    # LF（2026-12-14，Jerry 卡上定正式方法按整体流结构全套改；docs/segments/LF.md）：结构开关，默认 be（现主结构）；写法同上
    parser.add_argument('--structure',choices=('be','lf','lf-drive'),help='LF：模型结构（默认 be = 现主结构；lf = 整体流结构：图谱取自观测并沿预测携带、动力学只读当前状态、流读出、时间一致性由结构保证不进目标；lf-drive = lf 加模态动作驱动 Ψβ(λ)a）；只接 BE 主结构的 po_jepa_full、po_jepa_no_consistency 和 calibrate；改前向和目标式，要重新 calibrate（只标 λ_s）；设 PO_JEPA_STRUCTURE')
    # SSTR（2026-12-15，统一方案 §2.2、§2.3；Jerry 12-15 10:03 定空间一致性按构造保证；docs/segments/SSTR.md）：空间一致性结构开关，默认 off；写法同上
    parser.add_argument('--space-structure',choices=('off','inv','nyq','inv-nyq','dg','inv-dg','nyq-dg','inv-nyq-dg'),help='SSTR：空间一致性（默认 off = 照旧；inv = 训练里的空间项换成尺度不变形式 ‖δ‖²/(‖RΔ_h‖²+‖Δ_H‖²+ε)，运动能量远大于 ε 时对整体缩小运动近似不变；nyq = 画图部分的位置特征按网格去混叠，f > n/2 的通道置 0，16×16 前向不变；dg = 由 2×2 块平均得来的粗输入再带块内一阶矩（零初始化的 d×d 读入，SSTR2）；可用 - 连起来同开）；只接 BE 主结构（be、lf、lf-drive）的 po_jepa_full、po_jepa_no_consistency 和 calibrate（单开 dg 加 --multires-jepa 时另收 matched_transformer、identity）；改空间项的梯度，要重新 calibrate；inv 不和 --consistency-normalization balanced 同开；设 PO_JEPA_SPACE_STRUCTURE')
    # TRN（2026-12-15，统一方案 §3；docs/segments/TRN.md）：动作搬运，默认 off；写法同上，只接 --structure lf / lf-drive
    parser.add_argument('--action-transport',choices=('off','periodic','zero'),help='TRN：动作搬运（默认 off；periodic / zero = 每个积分步按 Strang 分裂把潜在场的前 d/4 个通道按 v = G a 整幅搬运，G 零初始化、单位画面边长/周期，边界周期或补零）；只接 --structure lf 或 lf-drive 的 po_jepa_full、po_jepa_no_consistency 和 calibrate；改前向，要重新 calibrate；设 PO_JEPA_ACTION_TRANSPORT')
    # MRES（2026-12-13，一致性审查 §3.1、§5 第 9 项）：多分辨率对照臂，默认 0；同一写法，和已设的环境变量不同时报错（docs/segments/MRES.md）
    parser.add_argument('--multires-jepa',choices=('0','1'),help='MRES：TF 和无一致性对照多一项 μ·L_JEPA(Φ(RZ), RZ*)（R = 训练批里 16→8 的平均池化，起点和真值都粗化，池化真值监督；1 = μ 取 1，默认 0 = 不加）；只接 --scale 档位的主结构，只用于 matched_transformer、po_jepa_no_consistency（run 另收不训练的 identity），只用于 run、resume、evaluate，不另标定（读同档阶梯的标定）；设 PO_JEPA_MULTIRES_JEPA')
    # CTX（2026-12-15，统一方案 §4.4、§4.6；docs/segments/CTX.md）：场景上下文、显式时间输入、混合数据，默认都关；写法同上
    parser.add_argument('--scene-context',choices=('0','4','8','32'),help='CTX：从起点前 K 帧（和动作）读出场景量 ξ，只调 ω、γ、动作增益和 B 的幅度（默认 0 = 不读；4 或 8 = K）；只接 --structure lf / lf-drive，只用于 po_jepa_full、po_jepa_no_consistency、matched_transformer（TF 拿同样的上下文帧）和 calibrate；改前向，要重新 calibrate；设 PO_JEPA_SCENE_CONTEXT')
    parser.add_argument('--wm-context',choices=('xi','xi-history','history'),help='CTX32：jepa_wm_small（A6）读上下文的接法，等 Jerry 的卡定（默认 xi = 和 TF 一样把 ξ 加到每个 patch 嵌入；xi-history = 另外从起点前 2 帧真实历史开始滚；history = 不建上下文编码器、只从 2 帧真实历史开始滚）；只接 jepa_wm_small、dino_wm_small（TIERDW-CTX，同一规则）加 --scene-context；设 PO_JEPA_WM_CONTEXT')
    parser.add_argument('--time-input',choices=('off','on'),help='CTX：显式时间输入 φ(t)（默认 off；on = 动力学的调制项和 TF 的 token 多读绝对时间特征，初始化中性）；条件和命令同 --scene-context；设 PO_JEPA_TIME_INPUT')
    parser.add_argument('--expansion-budget-rule',choices=('fixed','sim'),help='CTX：BE 预算 L（默认 fixed = 协议里的 0.4；sim = max(0.4, 1.2 × 训练数据各数据集的仿真器发散率)，表在 configs/expansion_budget/simulator_rates.yaml，Jerry 2026-12-15 定）；只接 --bounded-expansion be；改前向，要重新 calibrate（标定文件名加 ~Lsim）；设 PO_JEPA_EXPANSION_BUDGET_RULE')
    parser.add_argument('--mixture',help='CTX：混合数据清单 configs/mixture/<名字>.yaml（例如 classical9）；--system/--variant/--trajectories 要写清单里第一个数据集（锚）；--features-root 下每个数据集一个子目录 <数据集标签>；只接 --structure lf / lf-drive；标定整份混合数据一次；设 PO_JEPA_MIXTURE')
    args=parser.parse_args(argv)
    if args.physics_system:
        # P2：系统级训练的锚数据集和混合数据由 po_jepa.stage1_systems 定，命令行不另写
        if args.system or args.variant or args.trajectories or args.mixture or args.id_space:
            parser.error('--physics-system 不和 --system/--variant/--trajectories/--mixture/--id-space 一起写：数据集由 po_jepa/stage1_systems.py 定')
        anchor=_stage1_anchor(args.physics_system)
        scene,_,count=anchor.rpartition(':');args.system,_,args.variant=scene.partition('~');args.trajectories=int(count)
        args.mixture=args.physics_system
    elif args.system is None or args.trajectories is None:
        parser.error('要写 --system 和 --trajectories（或者用 --physics-system 按物理系统训练）')
    if args.smoke_eval_count is not None and (args.updates!=500 or not 1<=args.smoke_eval_count<=200):
        parser.error('--smoke-eval-count 只用于端到端冒烟：要和 --updates 500 一起写，取 1…200')
    if args.updates==500 and args.command in ('calibrate-addon','check-addon','equal-step','d4','spectral-gap'):
        parser.error(f'{args.command} 不收冒烟档 --updates 500')
    if args.seed in (2703,2704) and args.command not in ('run','resume','evaluate','check'):
        parser.error('种子 2703、2704 只给学习曲线的 run/resume/evaluate/check')
    if args.threads is not None and args.threads<1:parser.error('--threads 至少是 1')
    # 子进程的工作目录是代码根目录，相对路径须先按调用者当前目录解析成绝对路径。
    if not Path(args.features_root).resolve().is_dir():parser.error(f'--features-root不存在：{Path(args.features_root).resolve()}')
    if args.output.exists():parser.error('--output必须是新目录，不能覆盖旧结果')
    if args.command=='evaluate' and args.training_run is None:parser.error('evaluate需要--training-run')
    if args.command=='resume' and args.resume_from is None:parser.error('resume需要--resume-from')
    if args.command!='resume' and args.resume_from is not None:parser.error('--resume-from仅用于resume')
    if args.command in ('calibrate','sweep') and args.seed!=1703:parser.error('calibrate只用种子1703；三个种子共用同一组λ')
    if args.command in ADDON_ENTRY and (args.seed!=1703 or args.condition or args.training_run or args.test_variant):
        parser.error(f'{args.command} 只用种子 1703，不带 --condition、--training-run、--test-variant（16 §3.2、§5）')
    if args.base_calibration and args.command not in ADDON_ENTRY:parser.error('--base-calibration 只用于 calibrate-addon、check-addon')
    if args.command=='transfer' and (args.condition is None or not args.test_variant):parser.error('transfer 需要 --condition 和 --test-variant')
    if args.command=='transfer' and args.condition!='identity' and args.training_run is None:parser.error('transfer 需要 --training-run（基础场景上的任务目录）')
    if args.command=='equal-step' and (args.condition is None or args.training_run is None or args.limit_run is None):
        parser.error('equal-step 需要 --condition、--training-run（该条件的任务目录）和 --limit-run（po_jepa_full 的任务目录）')
    if args.command=='equal-step' and args.condition not in EQUAL_STEP_CONDITIONS:   # TIERDW-fix1（Codex P3）
        parser.error(f'equal-step 只支持 {", ".join(EQUAL_STEP_CONDITIONS)}（这条是 {args.condition}）')
    if args.command!='equal-step' and args.limit_run is not None:parser.error('--limit-run 仅用于 equal-step')
    if args.command in ('run','resume','evaluate') and args.condition is None:parser.error('v7 的 run/resume/evaluate 需要 --condition')
    if args.command=='train':parser.error('v7 用 run --condition <条件>，每个条件单独提交')
    if args.condition=='vjepa2_ac' and (args.ac_checkpoint is None or not args.ac_checkpoint.resolve().is_file()):
        parser.error('vjepa2_ac 需要 --ac-checkpoint <vjepa2-ac-vitg.pt>')
    if args.command=='sweep':parser.error('v7 不再 sweep：rho 固定为 1.0，只需 calibrate')
    # DATA8K：8000 条是扩训练集，沿用 2000 条的标定（同一组 σ_z、λ，只有训练数据不同），不另标定；补跑标定的表头核 tag，也不接
    if args.id_space is not None and args.trajectories!=500:   # D5：只登记了 500of2000（po_jepa/datasets.py SUBSETS）
        parser.error('--id-space 2000 只接 --trajectories 500（500 条从 2000 条的编号里取）')
    if args.trajectories==8000 and args.command in ('calibrate',*ADDON_ENTRY):
        parser.error(f'{args.command} 不收 --trajectories 8000：8000 条沿用 2000 条的标定，先在 2000 条上 calibrate（同一 --updates 和变体开关）')
    if args.trajectories==8000 and args.command in ('run','resume','evaluate','check','transfer','d4','equal-step'):
        _open_files(parser)
    if args.resume_from and args.output.resolve().is_relative_to(args.resume_from.resolve()):
        parser.error('续训新输出必须位于旧训练目录之外，不能写入原证据')
    # S18（10 §3–§5、16 §5）：d4 读一个已完成任务的选中检查点；spectral-gap 每个场景一次，只在 CPU 上跑
    if args.command=='d4' and (args.condition is None or args.training_run is None):parser.error('d4 需要 --condition 和 --training-run（被读的任务目录）')
    if args.command=='spectral-gap' and (args.condition is not None or args.training_run is not None or args.seed!=1703):
        parser.error('spectral-gap 每个场景只跑一次：不接受 --condition、--training-run，种子只用 1703')
    if args.command=='spectral-gap' and args.device!='cpu':parser.error('spectral-gap 只在 CPU 上跑：--device cpu')
    root=Path(__file__).resolve().parent
    # 子进程固定使用本目录的 src，避免环境里以前 pip install -e 过的旧版本（如 code-v4）被导入。
    env=dict(os.environ)
    env['PYTHONPATH']=os.pathsep.join([str(root/'src'),*filter(None,[os.environ.get('PYTHONPATH')])])
    # v7：协议、数据集与训练步数经环境变量传给子进程（见 po_jepa/datasets.py、runtime/checks.py）
    env['PO_JEPA_PROTOCOL']='v7'
    env['PO_JEPA_DATASET']=f"{args.system}{'~'+args.variant if args.variant else ''}:{args.trajectories}{'of'+str(args.id_space) if args.id_space else ''}"
    env['PO_JEPA_UPDATES']=str(args.updates)
    if args.scene_train_counts:
        env['PO_JEPA_SCENE_TRAIN_COUNTS']=args.scene_train_counts
        env['PO_JEPA_FEATURES_ROOT']=str(Path(args.features_root).resolve())   # P2：多场景生成器按编码缓存的场景标签过滤
    elif env.get('PO_JEPA_SCENE_TRAIN_COUNTS'):
        parser.error('环境变量 PO_JEPA_SCENE_TRAIN_COUNTS 只能和 --scene-train-counts 一起用：unset 它或在命令里写明')
    if args.smoke_eval_count is not None:env['PO_JEPA_SMOKE_EVAL_COUNT']=str(args.smoke_eval_count)
    elif env.get('PO_JEPA_SMOKE_EVAL_COUNT'):parser.error('环境变量 PO_JEPA_SMOKE_EVAL_COUNT 只能和 --smoke-eval-count 一起用')
    if args.threads is not None:
        for name in ('PO_JEPA_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):env[name]=str(args.threads)
    for flag,name,value in (('--temporal-partition','PO_JEPA_TEMPORAL_PARTITION',args.temporal_partition),
                            ('--readout-init','PO_JEPA_READOUT_INIT',args.readout_init),
                            ('--modes','PO_JEPA_MODES',args.modes),('--complement','PO_JEPA_COMPLEMENT',args.complement),
                            ('--time-weight-scale','PO_JEPA_TIME_WEIGHT_SCALE',args.time_weight_scale),
                            ('--space-weight-scale','PO_JEPA_SPACE_WEIGHT_SCALE',args.space_weight_scale),
                            ('--spectral-cap','PO_JEPA_SPECTRAL_CAP',args.spectral_cap),
                            ('--damping-floor','PO_JEPA_DAMPING_FLOOR',args.damping_floor),
                            ('--readout-inverse','PO_JEPA_READOUT_INVERSE',args.readout_inverse),
                            ('--segment-truth','PO_JEPA_SEGMENT_TRUTH',args.segment_truth),
                            ('--bounded-expansion','PO_JEPA_BOUNDED_EXPANSION',args.bounded_expansion),
                            ('--scale','PO_JEPA_SCALE',args.scale),
                            ('--coarse-state','PO_JEPA_COARSE_STATE',args.coarse_state),
                            ('--painter-consistency','PO_JEPA_PAINTER_CONSISTENCY',args.painter_consistency),
                            ('--action-budget','PO_JEPA_ACTION_BUDGET',args.action_budget),
                            ('--dynamics-width','PO_JEPA_DYNAMICS_WIDTH',args.dynamics_width),
                            ('--cutoff-taper','PO_JEPA_CUTOFF_TAPER',args.cutoff_taper),
                            ('--action-response','PO_JEPA_ACTION_RESPONSE',args.action_response),
                            ('--lr-divisor','PO_JEPA_LR_DIVISOR',args.lr_divisor),
                            ('--consistency-weights-from','PO_JEPA_CONSISTENCY_WEIGHTS_FROM',args.consistency_weights_from),
                            ('--consistency-normalization','PO_JEPA_CONSISTENCY_NORMALIZATION',args.consistency_normalization),
                            ('--complement-eigenvalue','PO_JEPA_COMPLEMENT_EIGENVALUE',args.complement_eigenvalue),
                            ('--structure','PO_JEPA_STRUCTURE',args.structure),
                            ('--action-transport','PO_JEPA_ACTION_TRANSPORT',args.action_transport),
                            ('--multires-jepa','PO_JEPA_MULTIRES_JEPA',args.multires_jepa),
                            ('--space-structure','PO_JEPA_SPACE_STRUCTURE',args.space_structure),
                            ('--scene-context','PO_JEPA_SCENE_CONTEXT',args.scene_context),
                            ('--time-input','PO_JEPA_TIME_INPUT',args.time_input),
                            ('--wm-context','PO_JEPA_WM_CONTEXT',args.wm_context),
                            ('--mixture','PO_JEPA_MIXTURE',args.mixture),
                            ('--expansion-budget-rule','PO_JEPA_EXPANSION_BUDGET_RULE',args.expansion_budget_rule)):
        if value is None:continue
        if env.get(name,value)!=value:parser.error(f'{flag} {value} 和环境变量 {name}={env[name]} 不一致：去掉其中一个')
        env[name]=value
    # G14-fix1（Codex G14 P1）：按最终传给子进程的环境判断缩放（参数或继承的环境变量都算），子进程里建模型、标定时还会再拦一次
    scaled=any(env.get(name,'1')!='1' for name in ('PO_JEPA_TIME_WEIGHT_SCALE','PO_JEPA_SPACE_WEIGHT_SCALE'))
    if scaled and args.command in ('calibrate','sweep','calibrate-addon','check-addon','equal-step','check'):
        parser.error(f'{args.command} 不收一致性权重缩放（--time-weight-scale/--space-weight-scale 或同名环境变量）：缩放乘在同一变体的标定值上，不另标定；同步数对照两边用同一份预登记，配不上')
    if scaled and args.condition not in (None,'po_jepa_full','po_jepa_time_only','po_jepa_space_only'):
        parser.error('一致性权重缩放只用于 po_jepa_full、po_jepa_time_only、po_jepa_space_only（其他条件的 λ 不来自基础标定或恒为 0）；检查 --time-weight-scale/--space-weight-scale 和同名环境变量')
    # SEG：按最终传给子进程的环境判断（参数或继承的环境变量都算），子进程里建模型、标定时还会再拦一次
    if env.get('PO_JEPA_SEGMENT_TRUTH','0')!='0':
        if args.command in ('calibrate','sweep','calibrate-addon','check-addon','equal-step'):
            parser.error(f'{args.command} 不收分段真值监督（--segment-truth 或 PO_JEPA_SEGMENT_TRUTH）：λ 沿用同一变体不加这一项时的标定；同步数对照两边用同一份预登记，配不上')
        if args.condition not in (None,'po_jepa_full','po_jepa_space_only','transformer_consistency'):
            parser.error('分段真值监督只用于 po_jepa_full、po_jepa_space_only、transformer_consistency；检查 --segment-truth 和 PO_JEPA_SEGMENT_TRUTH')
    # BE：按最终传给子进程的环境判断；只建 PO-JEPA 动力学的条件，补跑标定和 check-addon 会建 TF（子进程里建模型时还会再拦一次）
    # SCALE：以前的任务行都不写 --scale；机器上残留的 PO_JEPA_SCALE 会把它们悄悄跑成别的规模，所以没写 --scale 时不收继承的档位
    if args.scale is None and env.get('PO_JEPA_SCALE','base')!='base':
        parser.error(f"环境变量 PO_JEPA_SCALE={env['PO_JEPA_SCALE']} 只能和 --scale 一起用（这条命令没写 --scale）：unset 它或在命令里写明 --scale")
    # SCALE：档位下同规模 TF 和主结构同一个变体（子进程里建模型时还会再拦一次）
    scaled_model=env.get('PO_JEPA_SCALE','base')!='base'
    # LSCORE（2026-12-05）：另收 identity（“不动”，阶梯主分数的分母），只用于 run（不训练，只评测）
    # MS（2026-12-13，正式任务表接主结构）：transfer 也收 identity（分布外评测的“不动”参照，同样不建模型）
    scaled_reference=scaled_model and args.condition=='identity' and args.command in ('run','transfer')
    # SPLIT（2026-12-13）：另收两个单项消融 po_jepa_time_only、po_jepa_space_only（同档 full 的模型和标定，另一项 λ 置 0；checks.SCALE_SPLIT_CONDITIONS）
    # MS：另收有真值滚动对照 po_jepa_rollout_sup（同档 full 的模型、同档的补跑标定 λ_r；checks.SCALE_ADDON_CONDITIONS），
    # 补跑标定和 check-addon 在档位下只标、只查当前变体能建的条件（addon.calibration.calibrated_conditions、checks.condition_allowed）
    # TIERB（2026-12-16）：另收 TF 加一致性 transformer_consistency（同档 TF 的模型、同档的补跑标定 λ_t、λ_s）和按档放大的 JEPA-WM
    # jepa_wm_small（checks.SCALE_BASELINE_CONDITIONS）
    # TIERDW（2026-12-20）：另收按档放大的 DINO-WM dino_wm_small（同上，checks.SCALE_BASELINE_CONDITIONS）
    tier_baseline=scaled_model and args.condition in ('matched_transformer','transformer_consistency','jepa_wm_small','dino_wm_small')   # checks.TIER_ROOT_BASELINE_CONDITIONS
    if scaled_model and args.condition not in (None,'po_jepa_full','po_jepa_no_consistency','matched_transformer','painter_only','po_jepa_time_only','po_jepa_space_only','po_jepa_rollout_sup','transformer_consistency','jepa_wm_small','dino_wm_small') and not scaled_reference:
        parser.error('规模档位（--scale 或 PO_JEPA_SCALE）只用于 po_jepa_full、po_jepa_no_consistency、matched_transformer、painter_only、po_jepa_time_only、po_jepa_space_only、po_jepa_rollout_sup、transformer_consistency、jepa_wm_small、dino_wm_small（另外 run、transfer 收 identity）')
    # AUDIT1 #7：painter_only（只有画图部分）的规格取档位，没有档位时建不出来
    if args.condition=='painter_only' and not scaled_model:
        parser.error('painter_only（只有画图部分的训练臂）只用于规模档位：命令里要写 --scale <档位>，规格取同一档位的画图部分')
    # MS（2026-12-13）：补跑标定、check-addon 在限放大结构下只标 po_jepa_rollout_sup、只查能建的补跑条件，不建 TF，所以不再拒绝；
    # 条件另收 po_jepa_rollout_sup（checks.BOUNDED_EXPANSION_ADDON_CONDITIONS）
    # CTX：开场景上下文、时间输入或混合数据时 TF 拿同样的输入，和主结构同一个变体（下面 LF 那段另核结构）
    ctx_tf=args.condition=='matched_transformer' and (env.get('PO_JEPA_SCENE_CONTEXT','0')!='0' or env.get('PO_JEPA_TIME_INPUT','off')!='off'
                                                       or env.get('PO_JEPA_MIXTURE','')!='')
    if env.get('PO_JEPA_BOUNDED_EXPANSION','off')!='off' and not ctx_tf and not (scaled_model and (args.condition=='painter_only' or tier_baseline or scaled_reference)):
        if args.condition not in (None,'po_jepa_full','po_jepa_no_consistency','po_jepa_time_only','po_jepa_space_only','po_jepa_rollout_sup'):
            parser.error('限放大结构只用于 po_jepa_full、po_jepa_no_consistency、po_jepa_time_only、po_jepa_space_only、po_jepa_rollout_sup；检查 --bounded-expansion 和 PO_JEPA_BOUNDED_EXPANSION')
    # METHOD：按最终传给子进程的环境判断（参数或继承的环境变量都算），子进程里建模型、标定时还会再拦一次（checks.require_method_allowed）
    method={key:env.get(name,default) for key,name,default in (('coarse','PO_JEPA_COARSE_STATE','0'),('painter','PO_JEPA_PAINTER_CONSISTENCY','pass'),
            ('budget','PO_JEPA_ACTION_BUDGET','0.05'),('width','PO_JEPA_DYNAMICS_WIDTH','tier'),('taper','PO_JEPA_CUTOFF_TAPER','0'))}
    if method['coarse']!='0' or method['painter']!='pass':
        if args.command in ('calibrate','sweep','calibrate-addon','check-addon','equal-step'):
            parser.error(f'{args.command} 不收 --coarse-state、--painter-consistency（或同名环境变量）：λ 沿用同一变体不开它们时的标定')
        allowed=('po_jepa_full',) if method['painter']!='pass' else ('po_jepa_full','po_jepa_no_consistency')
        if args.condition not in (None,*allowed):
            parser.error(f"--coarse-state 只用于 po_jepa_full、po_jepa_no_consistency，--painter-consistency stop 只用于 po_jepa_full（这条是 {args.condition}）")
    if method['budget']!='0.05' or method['width']!='tier' or method['taper']!='0':
        if args.command in ('calibrate-addon','check-addon','equal-step'):
            parser.error(f'{args.command} 不收 --action-budget、--dynamics-width、--cutoff-taper（或同名环境变量）')
        if args.condition not in (None,'po_jepa_full','po_jepa_no_consistency'):
            parser.error(f'--action-budget、--dynamics-width、--cutoff-taper 只用于 po_jepa_full、po_jepa_no_consistency（这条是 {args.condition}；同规模 TF 用同档阶梯的那条）')
    # B1：以前的任务行都不写 --action-response；机器上残留的 PO_JEPA_ACTION_RESPONSE 会把它们悄悄跑成别的结构，所以没写时不收继承的值
    if args.action_response is None and env.get('PO_JEPA_ACTION_RESPONSE','off')!='off':
        parser.error(f"环境变量 PO_JEPA_ACTION_RESPONSE={env['PO_JEPA_ACTION_RESPONSE']} 只能和 --action-response 一起用（这条命令没写）：unset 它或在命令里写明 --action-response")
    # B1：按最终传给子进程的环境判断，子进程里建模型时还会再拦一次（checks.require_action_response_allowed）
    if env.get('PO_JEPA_ACTION_RESPONSE','off')!='off':
        if args.command in ('calibrate-addon','check-addon','equal-step'):
            parser.error(f'{args.command} 不收 --action-response（或 PO_JEPA_ACTION_RESPONSE）：这几个命令要建 TF 等不受这个开关影响的条件，或两边用同一份预登记')
        if args.condition not in (None,'po_jepa_full','po_jepa_no_consistency'):
            parser.error(f'--action-response 只用于 po_jepa_full、po_jepa_no_consistency（这条是 {args.condition}；同规模 TF 用同档阶梯里不开它的那条）')
    # LRDIV：以前的任务行都不写 --lr-divisor；机器上残留的 PO_JEPA_LR_DIVISOR 会把它们悄悄按别的学习率训练，所以没写时不收继承的值
    if args.lr_divisor is None and env.get('PO_JEPA_LR_DIVISOR','1')!='1':
        parser.error(f"环境变量 PO_JEPA_LR_DIVISOR={env['PO_JEPA_LR_DIVISOR']} 只能和 --lr-divisor 一起用（这条命令没写）：unset 它或在命令里写明 --lr-divisor")
    # LRDIV：按最终传给子进程的环境判断，子进程里建模型、标定时还会再拦一次（checks.require_lr_divisor_allowed、v7_variant）
    if env.get('PO_JEPA_LR_DIVISOR','1')!='1':
        if args.command not in ('run','resume','evaluate','check'):
            parser.error(f'{args.command} 不收学习率除数（--lr-divisor 或 PO_JEPA_LR_DIVISOR）：只用于 run、resume、evaluate、check；标定里也有训练步，λ 和 σ_z 读同档阶梯不除时的标定')
        if not scaled_model:
            parser.error('学习率除数（--lr-divisor 或 PO_JEPA_LR_DIVISOR）只接规模档位：命令里要写 --scale <档位>')
        if args.condition not in (None,'po_jepa_full','po_jepa_no_consistency','matched_transformer') and not scaled_reference:
            parser.error(f'学习率除数只用于 po_jepa_full、po_jepa_no_consistency、matched_transformer（run 另收 identity；这条是 {args.condition}）')
    # CNORM：以前的任务行都不写这三个开关；机器上残留的同名环境变量会把它们悄悄跑成别的目标式，所以没写参数时不收继承的非默认值
    for flag,name,default,value in (('--consistency-weights-from','PO_JEPA_CONSISTENCY_WEIGHTS_FROM','own',args.consistency_weights_from),
                                    ('--consistency-normalization','PO_JEPA_CONSISTENCY_NORMALIZATION','lemma',args.consistency_normalization),
                                    ('--complement-eigenvalue','PO_JEPA_COMPLEMENT_EIGENVALUE','mean',args.complement_eigenvalue),
                                    ('--structure','PO_JEPA_STRUCTURE','be',args.structure),   # LF：同理
                                    ('--action-transport','PO_JEPA_ACTION_TRANSPORT','off',args.action_transport),   # TRN：同理
                                    ('--space-structure','PO_JEPA_SPACE_STRUCTURE','off',args.space_structure),   # SSTR：同理
                                    ('--scene-context','PO_JEPA_SCENE_CONTEXT','0',args.scene_context),   # CTX：同理
                                    ('--time-input','PO_JEPA_TIME_INPUT','off',args.time_input),
                                    ('--wm-context','PO_JEPA_WM_CONTEXT','xi',args.wm_context),   # CTX32：同理
                                    ('--mixture','PO_JEPA_MIXTURE','',args.mixture),
                                    ('--expansion-budget-rule','PO_JEPA_EXPANSION_BUDGET_RULE','fixed',args.expansion_budget_rule)):
        if value is None and env.get(name,default)!=default:
            parser.error(f'环境变量 {name}={env[name]} 只能和 {flag} 一起用（这条命令没写）：unset 它或在命令里写明 {flag}')
    # CNORM：按最终传给子进程的环境判断，子进程里建模型、标定时还会再拦一次（checks.require_consistency_switches_allowed）
    if env.get('PO_JEPA_CONSISTENCY_WEIGHTS_FROM','own')!='own':
        if args.command in ('calibrate','sweep','calibrate-addon','check-addon','equal-step','check'):
            parser.error(f'{args.command} 不收 --consistency-weights-from（或 PO_JEPA_CONSISTENCY_WEIGHTS_FROM）：λ 读另一档的标定，本档不另标定')
        if args.condition not in (None,'po_jepa_full'):
            parser.error(f'--consistency-weights-from 只用于 po_jepa_full（这条是 {args.condition}；其他条件的 λ 恒为 0 或不是一致性权重）')
    if env.get('PO_JEPA_CONSISTENCY_NORMALIZATION','lemma')!='lemma':
        if args.command in ('calibrate-addon','check-addon','equal-step'):
            parser.error(f'{args.command} 不收 --consistency-normalization（或 PO_JEPA_CONSISTENCY_NORMALIZATION）：这几个命令要建 TF 等不受这个开关影响的条件，或两边用同一份预登记')
        if args.condition not in (None,'po_jepa_full','po_jepa_no_consistency'):
            parser.error(f'--consistency-normalization 只用于 po_jepa_full、po_jepa_no_consistency（这条是 {args.condition}；同规模 TF 用同档阶梯的那条）')
    if env.get('PO_JEPA_COMPLEMENT_EIGENVALUE','mean')!='mean':
        if args.command in ('calibrate-addon','check-addon','equal-step'):
            parser.error(f'{args.command} 不收 --complement-eigenvalue（或 PO_JEPA_COMPLEMENT_EIGENVALUE）：这几个命令要建 TF 等不受这个开关影响的条件，或两边用同一份预登记')
        if args.condition not in (None,'po_jepa_full','po_jepa_no_consistency'):
            parser.error(f'--complement-eigenvalue 只用于 po_jepa_full、po_jepa_no_consistency（这条是 {args.condition}；同规模 TF 用同档阶梯的那条）')
    # LF：按最终传给子进程的环境判断，子进程里建模型、标定时还会再拦一次（checks.require_structure_allowed、v7_variant）
    # TIERB：规模档位下另收同一个根里的对照（matched_transformer、transformer_consistency、jepa_wm_small；TIERDW 加 dino_wm_small）和 identity（run、transfer），
    # calibrate-addon、check-addon 也收（只标、只查当前变体能建的 transformer_consistency；checks.tier_root_baselines）；equal-step 照旧不收
    tier_root_commands=('calibrate-addon','check-addon') if scaled_model else ()
    if env.get('PO_JEPA_STRUCTURE','be')!='be':
        if args.command in ('calibrate-addon','check-addon','equal-step') and args.command not in tier_root_commands:
            parser.error(f'{args.command} 不收 --structure（或 PO_JEPA_STRUCTURE）：这几个命令要建 TF 等不受这个开关影响的条件，或两边用同一份预登记'
                         '（规模档位下收 calibrate-addon、check-addon）')
        scene=(env.get('PO_JEPA_SCENE_CONTEXT','0')!='0' or env.get('PO_JEPA_TIME_INPUT','off')!='off'
               or env.get('PO_JEPA_MIXTURE','')!='')
        if args.condition not in (None,'po_jepa_full','po_jepa_no_consistency',*(('matched_transformer',) if scene else ())) and not (tier_baseline or scaled_reference):
            parser.error(f'--structure 只用于 po_jepa_full、po_jepa_no_consistency（这条是 {args.condition}；基础规模下同规模 TF 用同档阶梯的那条；'
                         '规模档位下另收 matched_transformer、transformer_consistency、jepa_wm_small、dino_wm_small，run、transfer 另收 identity；'
                         '开 --scene-context/--time-input/--mixture 时 matched_transformer 也收，TF 拿同样的上下文和数据）')
    # SSTR：按最终传给子进程的环境判断，子进程里建模型、标定时还会再拦一次（checks.require_space_structure_allowed、v7_variant）
    if env.get('PO_JEPA_SPACE_STRUCTURE','off')!='off':
        if args.command in ('calibrate-addon','check-addon','equal-step') and args.command not in tier_root_commands:
            parser.error(f'{args.command} 不收 --space-structure（或 PO_JEPA_SPACE_STRUCTURE）：这几个命令要建 TF 等不受这个开关影响的条件，或两边用同一份预登记'
                         '（规模档位下收 calibrate-addon、check-addon）')
        arm = env['PO_JEPA_SPACE_STRUCTURE']=='dg' and env.get('PO_JEPA_MULTIRES_JEPA','0')!='0'   # SSTR2：多分辨率对照臂的 TF 也带矩
        if args.condition not in (None,'po_jepa_full','po_jepa_no_consistency')+(('matched_transformer','identity') if arm else ()) and not (tier_baseline or scaled_reference):
            parser.error(f'--space-structure 只用于 po_jepa_full、po_jepa_no_consistency（这条是 {args.condition}；同规模 TF 用同档阶梯的那条；'
                         '单开 dg 加 --multires-jepa 时另收 matched_transformer、identity；规模档位下另收 matched_transformer、transformer_consistency、'
                         'jepa_wm_small、dino_wm_small，run、transfer 另收 identity）')
    # TRN：只接整体流结构（条件、命令的限制跟 --structure 走，上面已拦）；子进程里 checks.v7_variant 还会再拦一次
    if env.get('PO_JEPA_ACTION_TRANSPORT','off')!='off' and env.get('PO_JEPA_STRUCTURE','be')=='be':
        parser.error('--action-transport 只接整体流结构：命令里要写 --structure lf 或 lf-drive')
    # CTX：L 的仿真器规则只接限放大主结构；补跑类命令和别的任务共用预登记，不收（子进程里 checks.v7_variant 还会再拦一次）
    if env.get('PO_JEPA_EXPANSION_BUDGET_RULE','fixed')!='fixed':
        if env.get('PO_JEPA_BOUNDED_EXPANSION','off')!='be':
            parser.error('--expansion-budget-rule sim 只接 --bounded-expansion be')
        if args.command in ('calibrate-addon','check-addon','equal-step','sweep','transfer'):
            parser.error(f'{args.command} 不收 --expansion-budget-rule（或 PO_JEPA_EXPANSION_BUDGET_RULE）')
    # CTX：按最终传给子进程的环境判断，子进程里还会再拦一次（checks.v7_variant、require_structure_allowed、datasets）
    ctx_on=env.get('PO_JEPA_SCENE_CONTEXT','0')!='0' or env.get('PO_JEPA_TIME_INPUT','off')!='off' or env.get('PO_JEPA_MIXTURE','')!=''
    if ctx_on:
        if env.get('PO_JEPA_STRUCTURE','be') not in ('lf','lf-drive'):
            parser.error('--scene-context、--time-input、--mixture 只接 --structure lf 或 lf-drive')
        # CTX32：只开场景上下文或时间输入（没开混合数据）时，transfer 照收（测试集同样带上下文，由数据读入挂上）；规模档位下补跑标定、
        # check-addon 也收（TF 加一致性 A4 和主结构同一个根，TF 拿同样的上下文）。混合数据下这三个命令照旧不收，equal-step、sweep 一律不收
        ctx_refused=('equal-step','sweep')+(('calibrate-addon','check-addon','transfer') if env.get('PO_JEPA_MIXTURE','')!='' else
                                           () if scaled_model else ('calibrate-addon','check-addon'))
        if args.command in ctx_refused:
            parser.error(f'{args.command} 不收 --scene-context、--time-input、--mixture（或同名环境变量；只开场景上下文或时间输入时收 transfer，'
                         '规模档位下另收 calibrate-addon、check-addon）')
    # CTX32 第二阶段：A6 的接法只接 jepa_wm_small（TIERDW-CTX：和 dino_wm_small），且要开场景上下文（子进程里 comparison.wm_context 还会再拦一次）
    if env.get('PO_JEPA_WM_CONTEXT','xi')!='xi' and (args.condition not in ('jepa_wm_small','dino_wm_small') or env.get('PO_JEPA_SCENE_CONTEXT','0')=='0'):
        parser.error('--wm-context xi-history/history 只接 --condition jepa_wm_small 或 dino_wm_small 加 --scene-context')
    # MRES：以前的任务行都不写 --multires-jepa；机器上残留的 PO_JEPA_MULTIRES_JEPA 会把它们悄悄跑成多分辨率对照臂，所以没写时不收继承的值
    if args.multires_jepa is None and env.get('PO_JEPA_MULTIRES_JEPA','0')!='0':
        parser.error(f"环境变量 PO_JEPA_MULTIRES_JEPA={env['PO_JEPA_MULTIRES_JEPA']} 只能和 --multires-jepa 一起用（这条命令没写）：unset 它或在命令里写明 --multires-jepa")
    # MRES：按最终传给子进程的环境判断，子进程里建模型、标定时还会再拦一次（checks.require_multires_allowed、v7_variant）
    if env.get('PO_JEPA_MULTIRES_JEPA','0')!='0':
        if args.command not in ('run','resume','evaluate'):
            parser.error(f'{args.command} 不收多分辨率对照臂（--multires-jepa 或 PO_JEPA_MULTIRES_JEPA）：只用于 run、resume、evaluate；μ 不标定，λ 和 σ_z 读同档阶梯不开它时的标定')
        if not scaled_model:
            parser.error('多分辨率对照臂（--multires-jepa 或 PO_JEPA_MULTIRES_JEPA）只接规模档位：命令里要写 --scale <档位>')
        if args.condition not in ('po_jepa_no_consistency','matched_transformer') and not scaled_reference:
            parser.error(f'多分辨率对照臂只用于 matched_transformer、po_jepa_no_consistency（run 另收 identity；这条是 {args.condition}）')
        # Codex MRES1 P3：和子进程里的 checks.v7_variant 同一套：只接现结构，不和 CNORM 的均衡分母、补空间特征值 unit 同开
        for name,default in (('PO_JEPA_STRUCTURE','be'),('PO_JEPA_CONSISTENCY_NORMALIZATION','lemma'),('PO_JEPA_COMPLEMENT_EIGENVALUE','mean'),
                             ('PO_JEPA_ACTION_TRANSPORT','off'),
                             ('PO_JEPA_SPACE_STRUCTURE','off')):   # SSTR：同理
            if env.get(name,default)!=default and not (name=='PO_JEPA_SPACE_STRUCTURE' and env[name]=='dg'):   # SSTR2：带矩的臂另收单开 dg
                parser.error(f'多分辨率对照臂只和同档阶梯差 μ 这一个因素：不能和 {name}={env[name]} 同开（臂和阶梯配对，阶梯跑的是默认值；'
                             '单开 --space-structure dg 是带块内一阶矩的那条臂）')
    if args.ac_checkpoint:env['PO_JEPA_AC_CHECKPOINT']=str(args.ac_checkpoint.resolve())
    child=[sys.executable,'-B','-X','utf8','-m','po_jepa.runtime.addon.entry' if args.command in ADDON_ENTRY else 'po_jepa.runtime.cli',args.command,
        '--features-root',str(Path(args.features_root).resolve()),'--device',args.device,'--output',str(args.output.resolve()/'run')]
    child+=['--seed',str(args.seed)]
    if args.base_calibration:child+=['--base-calibration',args.base_calibration]
    if args.condition:child+=['--condition',args.condition]
    if args.command=='transfer':child+=['--test-variant',args.test_variant]
    if args.training_run:child+=['--training-run',str(args.training_run.resolve())]
    if args.resume_from:child+=['--resume-from',str(args.resume_from.resolve())]
    if args.command in ('d4','spectral-gap'):child[child.index('po_jepa.runtime.cli')]='po_jepa.runtime.addon.eval_cli'   # S18：这两个命令的子进程入口
    if args.limit_run:child+=['--limit-run',str(args.limit_run.resolve())]
    command=[sys.executable,'-B','-X','utf8',str(root/'tools/capture.py'),'--cwd',str(root),
        '--output',str(args.output.resolve()/'console'),'--',*child]
    return subprocess.run(command,check=False,env=env).returncode


if __name__=='__main__':raise SystemExit(main())

"""生成正式训练（文件名里的 v8 是旧代号）要提交的全部命令（每行一个独立任务），格式和 make_v7_jobs.py 相同：按 “# =====” 分段，
段与段之间有依赖，同一段里的命令互不依赖、可以同时跑在不同的卡上；GPU 命令都写 --device cuda:0（排队系统用 CUDA_VISIBLE_DEVICES 分卡）。

MS（2026-12-13）：正式训练用主结构，--scale <档位> 必填。以前的任务表不传任何结构开关，生成的是默认结构（二等分、K16 无补空间、
无互逆、无 BE、无画图部分，即已淘汰的 v7.1 结构）。现在每条 run.py 命令（calibrate、check、run、transfer、calibrate-addon、
check-addon）都带和规模阶梯逐字相同的主结构开关（MAIN_STRUCTURE_FLAGS + --scale <档位>，tools/make_small_validation_jobs.scale_flags，
测试核对）：多段切分、Xavier、K16c、互逆 b、限放大结构 BE（带画图部分）。正式规模由阶梯定档（Jerry 2026-12-04：“跑完按饱和点定
仿真正式规模”），所以档位只收阶梯的 1m、3m、10m、30m。结果根是 <--results>/<pilot|full>-s<档位>，不同档位不混。
评测工具（plan_v7、long_rollout、timing_eval、space_eval、state_readout、modal_spectrum）按 job.json 里的变体建模型，不用另传开关。
档位下能建的条件见 TIER_CONDITIONS、TIER_ADDON_CONDITIONS；其余条件（22.8 万参数匹配的 AC、DINO-WM、JEPA-WM，官方 AC，
transformer_consistency、fixed_fourier、koopman）在档位下还没有配法，排它们（包括不写 --conditions 时的默认全排）直接报错，
不悄悄漏排。它们在档位下怎么比（保持原规模还是跟着放大）等阶梯定档后由 Jerry 定。步数仍是 2000（试跑）/10000（正式），
没有跟阶梯的 20000；学习率除数不接。

  python tools/make_v8_jobs.py --stage pilot --scale 3m --conditions po_jepa_full,po_jepa_no_consistency,matched_transformer,identity > jobs-pilot.txt
  python tools/make_v8_jobs.py --stage full  --scale 3m --conditions <同上> > jobs-full.txt
（下面各阶段的例子都要加 --scale <档位>，档位下要用 --conditions 写明能建的条件。）

  python tools/make_v8_jobs.py --stage pilot    > jobs-v8-pilot.txt      # 试跑：12 个场景各 200 条、2000 步、1 个种子
  python tools/make_v8_jobs.py --stage full     > jobs-v8-full.txt       # 正式：各 2000 条、10000 步、3 个种子
  python tools/make_v8_jobs.py --stage variants > jobs-v8-variants.txt   # 分布外评测（评测协议的标准档）+ 规划（full 之后）
  python tools/make_v8_jobs.py --stage strength > jobs-v8-strength.txt   # 强度曲线（轻档、重档；variants 之后）
  python tools/make_v8_jobs.py --stage long     > jobs-v8-long.txt       # 长时程滚动（16–64 步；full 之后，S25c）
  python tools/make_v8_jobs.py --stage timing   > jobs-v8-timing.txt     # 时间采样按帧评测（帧率、抖动、曝光、切换；full 之后，S25d）
  python tools/make_v8_jobs.py --stage space    > jobs-v8-space.txt      # 空间采样评测（分辨率、缩小、平移、漂移；full 之后，S25e）
  python tools/make_v8_jobs.py --stage readout  > jobs-v8-readout.txt    # 物理状态读出、VPT、反事实、模态频率（full、long 之后，S25f）

和 v7 的区别（S21b）：
- 场景默认是 po_jepa.protocols.DEFAULT_SCENES（S25b4 起 12 个）：一阶 7 个（SCENES：v7 的 5 个加 gray_scott、push）
  加二阶 5 个的两帧编码写法（PAIR_SCENES：<场景>~tubelet=pair）。
  2026-12-05 场景修正：landscape~depth=0.25,drive=2,shape=multi_well、push~policy=goal、spring_chain~drive=3,tubelet=pair
  （名字里的物理在默认数据里真的发生；v7 的 landscape~shape=multi_well 特征不能给 v8 用）。--scenes 按 protocols.split_scenes 切：
  不带 “~” 而带 “=” 的一段接回上一个场景的调节项。
- 分布外测试表来自评测协议 po_jepa.protocols（P1–P13，三档强度；DATASET.md 有协议表），不是 v7 的 TEST_VARIANTS。
  v7 的 TEST_VARIANTS 和 make_v7_jobs.py 一字不改：v7 正式实验和仿真补跑（make_addon_jobs.py）都在用它。
- 正式阶段的动作探针（B2）每个场景都跑，不只 double_well。
- 默认目录是 ../features-v8、../results-v8，和 v7 分开。同一个场景、同一个调节项的数据在 v7 树和 v8 树上逐位相同
  （S20b、S21a、S21b 的跨树对照），想复用 v7 已编码的特征，可以用 --features 指到 v7 的特征目录。

S25a：五个二阶场景（protocols.SECOND_ORDER_SCENES）能排了。不带调节项的写法（pendulum 等）是单帧复制（dup）编码，
特征里看不到速度，只当“看不到速度时有多差”的对照，要显式写 --scenes 才排；排了它们时，输出的第一行注释会写明。
S25b4：二阶场景按两帧编码（<场景>~tubelet=pair，S25b、S25b2、S25b3）并进默认场景。调节项跟着场景名走，所以每个阶段的
编码（--variant 带 tubelet=pair）、特征目录和结果目录（名字带 ~tubelet=pair）、训练、transfer / timing_eval / space_eval
的测试集（它们把 --test-variant 叠到训练数据集的调节项上，--test-variant 里不写 tubelet）都是两帧的；V4 规划只在基础场景
（P0）上规划，不写 --test-variant，数据集从 --job 里读，也是两帧的（plan_v7 的 --test-variant 是整个替换，以后要排分布外
规划时 --test-variant 里必须带 tubelet=pair，plan_v7 会拒绝两边 tubelet 不同）。

S25c：--stage long 排长时程测试集（<场景>~horizon=128 的测试段，每类 200 条 × 129 帧，只编码测试段）的编码、汇总和
tools/long_rollout.py 滚动评测（3 个种子 × 各条件；模型是 full 阶段在基础场景上训练好的，不再训练）。

S25d：--stage timing 排时间采样测试集（<场景>~<po_jepa.protocols.TIMING_TESTS 之一> 的测试段，每类 200 条，只编码测试段）的
编码、汇总和 tools/timing_eval.py 按帧评测（3 个种子 × 各条件；同样只评测）。

S25e：--stage space 排空间采样测试集（<场景>~<po_jepa.protocols.SPACE_TESTS 之一> 的测试段，每类 200 条，只编码测试段，
按原生分辨率编码）的编码、汇总和 tools/space_eval.py 评测（3 个种子 × 各条件；同一组窗口在基础测试集上配对；同样只评测）。
S25f：--stage readout 排 tools/state_readout.py 的探针拟合（每个场景一个，主实验缓存验证段）和真值（CPU）、长时程滚动的
读出和 VPT、反事实预测（3 个种子 × 各条件），以及 tools/modal_spectrum.py 的模态频率对照（只排线性场景
advection_diffusion、spring_chain、wave 里在 --scenes 中的，只排 PO-JEPA 条件）。要用 --stage full 的主实验缓存和模型、
--stage long 的长时程缓存，本文件不编码、不训练。

S26a：ICML 计划的 N1 基线和 N2 消融就是仿真补跑的条件（ADDON_CONDITIONS：po_jepa_time_only、po_jepa_space_only、
transformer_consistency、fixed_fourier、koopman；08-conditions.md），2026-11-12 加了 po_jepa_rollout_sup（有真值两段滚动的对照，
08 §6；Jerry 定 12 个场景都跑）。它们默认不进 v8 任务表（前 5 个 Jerry 2026-11-10 定：可选）：
  python tools/make_v8_jobs.py --stage addon       > jobs-v8-addon.txt        # full 的 A–C 段之后：补跑标定、检查、训练+评测
  python tools/make_v8_jobs.py --stage addon-pilot > jobs-v8-addon-pilot.txt  # 同上，pilot 规模（pilot 的 A–C 段之后）
补跑标定用本目录 run.py calibrate 写的基础标定（--base-calibration local），和 v8 的 v7 条件同一份 σ_z、λ。
addon 阶段可以用 --conditions 只排其中几个（例如只排 po_jepa_rollout_sup：--conditions po_jepa_rollout_sup）；AC 补跑标定
每个场景 1 条，三个要标定的条件（transformer_consistency、fixed_fourier、po_jepa_rollout_sup）总是一起标。
训练好以后，variants、strength、long、timing、space、readout 各阶段用 --conditions 选这些条件即可评测（目录结构和 v7 条件相同）。
2026-11-25：DINO-WM、JEPA-WM 的参数匹配版（dino_wm_small、jepa_wm_small，src/po_jepa/wm_baselines.py）进了默认条件 CONDITIONS，
pilot、full 的 D 段和各评测阶段的默认条件都带上它们（Jerry 定“先都加，做不完再删”；要删时从 CONDITIONS 去掉即可）。
每个条件都是独立的一条命令（python run.py run … --condition <条件>）；pilot、full 也可以用 --conditions 只排几个条件的训练，
例如只跑这两个新基线：python tools/make_v8_jobs.py --stage full --conditions dino_wm_small,jepa_wm_small
注意：v8 和“v7 场景上的仿真补跑”（make_addon_jobs.py，导入 v7 标定）不能在同一份工作树里跑——两者的基础标定文件同名
（configs/calibration/<场景>-<条数>-u<步数>.yaml），补跑标定也同名。local 模式遇到导入的 v7 标定会直接报错。
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa import protocols, variants  # noqa: E402

CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer", "identity", "vjepa2_ac_small", "vjepa2_ac",
              "dino_wm_small", "jepa_wm_small")   # 2026-11-25（Jerry 定）：DINO-WM、JEPA-WM 参数匹配基线进正式训练
# S26a：和 po_jepa.runtime.addon.conditions.ADDON_CONDITIONS 相同（测试核对）；这里不导入 torch
ADDON_CONDITIONS = ("po_jepa_time_only", "po_jepa_space_only", "transformer_consistency", "fixed_fourier", "koopman",
                    "po_jepa_rollout_sup")   # 08 §6：有真值两段滚动的对照（2026-11-12 加）
SEEDS = (1703, 1704, 1705)
# MS：正式训练的主结构，和规模阶梯（make_small_validation_jobs.scale_flags）逐字相同，后面接 --scale <档位>（测试核对）
MAIN_STRUCTURE_FLAGS = ("--temporal-partition dyadic --readout-init xavier --modes 16 --complement shared --time-weight-scale 1 "
                        "--space-weight-scale 1 --spectral-cap none --damping-floor 0 --readout-inverse b --segment-truth 0 "
                        "--bounded-expansion be")
TIERS = ("1m", "3m", "10m", "30m")   # 阶梯的档位（checks.SCALES 去掉 base）
# MS：档位下能建的条件（checks.require_variant_allowed 放行，测试核对）：主结构的 full、no_consistency，同规模 TF，不建模型的 identity
TIER_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer", "identity")
# 补跑条件里档位下能建的：两个单项消融（checks.SCALE_SPLIT_CONDITIONS，SPLIT PR #60；用同档基础标定，另一项 λ 置 0）和
# 有真值滚动对照（checks.SCALE_ADDON_CONDITIONS；补跑标定在档位下只标它的 λ_r）。按 ADDON_CONDITIONS 的顺序
TIER_ADDON_CONDITIONS = ("po_jepa_time_only", "po_jepa_space_only", "po_jepa_rollout_sup")
# 规划的真值参照（oracle）每次 CEM 的样本数：真值仿真在 CPU 上逐个跑，新场景每个 tick 贵得多
# （gray_scott 约 60 ms、push 约 30 ms，粒子类约 3 ms），默认 64 会让 identity 那条规划任务占着 GPU 跑几个小时（S21b 实测）
# S25a：二阶场景每个 tick 本机 CPU 实测 wave 约 12 ms，其余 ≤ 3 ms（pendulum 0.8、bouncing_balls 2.6、cart_pole 2.0、
# spring_chain 0.1；double_well 3.9 作对照），只有 wave 降到 32（docs/segments/S25a.md §4）
ORACLE_SAMPLES = {"gray_scott": 16, "push": 32, "wave": 32}
LONG_HORIZON = 128   # S25c：长时程测试集的 horizon（variants.HORIZONS 的最大值）
MODAL_SCENES = ("advection_diffusion", "spring_chain", "wave")   # S25f：有解析线性模态的场景（runtime/modal_spectrum.LINEAR_SCENES）


def split_scene(scene):
    system, _, knobs = scene.partition("~")
    return system, variants.format(system, variants.parse(system, knobs))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("pilot", "full", "variants", "strength", "long", "timing", "space", "readout", "addon", "addon-pilot"), required=True)
    p.add_argument("--scenes", default=",".join(protocols.DEFAULT_SCENES),
                   help="逗号分隔的场景（系统[~调节项]），默认 12 个（二阶场景带 tubelet=pair）；二阶场景不带调节项是单帧复制对照")
    p.add_argument("--protocols", default="", help="只要这些协议，逗号分隔，例如 P1,P4（默认全部）")
    p.add_argument("--conditions", default=None,
                   help="variants、strength、long、timing、space、readout 评哪些条件（默认 CONDITIONS）；可以加补跑的 6 个（S26a、08 §6，"
                        "要先跑 --stage addon）；addon、addon-pilot 阶段只能写补跑条件，不写时 6 个全排；pilot、full 只排这些主表条件的 "
                        "D 段训练（例如 --conditions dino_wm_small,jepa_wm_small），不写时全排")
    p.add_argument("--scale", choices=TIERS, required=True,
                   help="MS：正式训练的规模档位（主结构，阶梯定档后填；结果根 <--results>/<pilot|full>-s<档位>）")
    p.add_argument("--shards", type=int, default=4, help="每个场景的编码切成几片（每片一张卡）")
    p.add_argument("--features", default="../features-v8")
    p.add_argument("--results", default="../results-v8")
    p.add_argument("--upstream-root", default="../vjepa2")
    p.add_argument("--encoder", default="../checkpoints/vjepa2-vitg-fpc64-256.pth")
    p.add_argument("--ac-checkpoint", default="../checkpoints/vjepa2-ac-vitg.pt")
    p.add_argument("--plan-episodes", type=int, default=100)
    a = p.parse_args()
    try:
        scenes = protocols.split_scenes(a.scenes)    # 2026-12-05：基础场景的调节项里有逗号，不能直接按逗号切
    except ValueError as e:
        raise SystemExit(str(e))
    for s in scenes:
        if s not in protocols.JOB_SCENES:
            raise SystemExit(f"{s} 不是 v8 的基础场景：{protocols.JOB_SCENES}")
    ids = [i for i in a.protocols.split(",") if i] or None
    if ids and not set(ids) <= set(protocols.BY_ID):
        raise SystemExit(f"没有这些协议：{sorted(set(ids)-set(protocols.BY_ID))}")
    # 默认值按阶段定：只有确实没写 --conditions 时才用默认（S27a 审核：不能拿字符串是否等于 v7 列表来判断“没写”）
    addon_stage = a.stage in ("addon", "addon-pilot")
    if a.conditions is None:
        conditions = list(ADDON_CONDITIONS if addon_stage else CONDITIONS)
    else:
        conditions = [c for c in a.conditions.split(",") if c]
    if not set(conditions) <= {*CONDITIONS, *ADDON_CONDITIONS}:
        raise SystemExit(f"没有这些条件：{sorted(set(conditions)-{*CONDITIONS, *ADDON_CONDITIONS})}")
    if a.stage in ("pilot", "full") and a.conditions is not None:
        # 2026-11-25（导师 Tomas 要求按方法分开跑）：pilot、full 也可以只排几个主表条件的 D 段训练；A–C 段（编码、标定、检查）照常列出，
        # 是各条件共用的前提，run_jobs.py 会跳过已完成的
        if not conditions or not set(conditions) <= set(CONDITIONS) or len(set(conditions)) != len(conditions):
            raise SystemExit(f"{a.stage} 的 --conditions 只能是不重复的主表条件：{CONDITIONS}（补跑条件用 --stage addon）")
        conditions = [c for c in CONDITIONS if c in conditions]
    if addon_stage:
        if not conditions or not set(conditions) <= set(ADDON_CONDITIONS) or len(set(conditions)) != len(conditions):
            raise SystemExit(f"{a.stage} 的 --conditions 只能是不重复的补跑条件：{ADDON_CONDITIONS}")
        conditions = [c for c in ADDON_CONDITIONS if c in conditions]   # 按 ADDON_CONDITIONS 的顺序排
    # MS：档位下还没有配法的条件直接报错（包括不写 --conditions 时的默认全排），不悄悄漏排
    unconfigured = [c for c in conditions if c not in (*TIER_CONDITIONS, *TIER_ADDON_CONDITIONS)]
    if unconfigured:
        able = TIER_ADDON_CONDITIONS if addon_stage else TIER_CONDITIONS
        raise SystemExit(f"规模档位 {a.scale} 下还不能排 {', '.join(unconfigured)}：它们在档位下没有配法（AC、DINO-WM、JEPA-WM 的小模型"
                         "按 22.8 万参数匹配，官方 AC、transformer_consistency、fixed_fourier、koopman 不受主结构开关影响）"
                         "，怎么比等阶梯定档后由 Jerry 定；现在用 --conditions 只排 "
                         f"{','.join(able)} 里的条件")
    flags = f"{MAIN_STRUCTURE_FLAGS} --scale {a.scale}"
    pilot = a.stage in ("pilot", "addon-pilot")
    n, updates = (200, 2000) if pilot else (2000, 10000)
    seeds = SEEDS[:1] if pilot else SEEDS
    root = f"{a.results}/{'pilot' if pilot else 'full'}-s{a.scale}"
    second = [s for s in scenes if s in protocols.SECOND_ORDER_SCENES]
    if second:
        print(f"# 注意：二阶场景 {','.join(second)} 按单帧复制（dup）编码，特征里看不到速度，是对照；"
              "两帧编码要写 <场景>~tubelet=pair（默认场景就是这个写法）。")
    print(f"# 主结构（MS）：{flags}；结果根 {root}")
    enc = f"--upstream-root {a.upstream_root} --checkpoint {a.encoder}"

    def name(scene, extra=None):
        system, knobs = split_scene(scene) if extra is None else (split_scene(scene)[0], protocols.merged(scene, extra))
        return system if not knobs else f"{system}~{knobs}"

    def var(scene, extra):
        """测试集的 --variant 参数。2026-12-05：push~policy=goal 叠 P7 标准档 policy=random 后调节项全是默认值，不写 --variant。"""
        knobs = protocols.merged(scene, extra)
        return f" --variant {knobs}" if knobs else ""

    def feats(scene, extra=None):
        return f"{a.features}/{name(scene, extra)}-{n}"

    def ds(scene):
        system, knobs = split_scene(scene)
        return f"--system {system}" + (f" --variant {knobs}" if knobs else "") + f" --trajectories {n}"

    def rds(scene):
        """MS：run.py 命令的数据集参数后面接主结构开关（编码、探针等不读结构的工具仍用 ds）。"""
        return f"{ds(scene)} {flags}"

    if a.stage in ("addon", "addon-pilot"):
        base = "pilot" if pilot else "full"
        print(f"# S26a 补跑条件（N1 基线、N2 消融；08 §6 的有真值滚动对照）：{', '.join(conditions)}。")
        print(f"# 前提：--stage {base} 的 A–C 段已在本工作树完成（特征编好、run.py calibrate 写了基础标定）；"
              "不能和 make_addon_jobs.py（v7 场景的补跑）共用一份工作树。")
        print(f"# ===== AC 补跑标定（GPU，每个场景 1 条，共 {len(scenes)} 条；transformer_consistency、fixed_fourier 的 λ，"
              "po_jepa_rollout_sup 的 λ_r）=====")
        for s in scenes:
            print(f"python run.py calibrate-addon {rds(s)} --updates {updates} --features-root {feats(s)} --base-calibration local "
                  f"--device cuda:0 --output {root}/calibrate-addon-{name(s)}")
        probe = scenes[min(1, len(scenes)-1)]
        print("# ===== AC2 检查（GPU，AC 段完成后跑 1 条；每种 GPU 型号做一次）=====")
        print(f"python run.py check-addon {rds(probe)} --updates {updates} --features-root {feats(probe)} --base-calibration local "
              f"--device cuda:0 --output {root}/check-addon")
        print(f"# ===== AD 训练+评测（GPU，AC 段对应场景完成后；{len(scenes)*len(seeds)*len(conditions)} 条，互不依赖）=====")
        for s in scenes:
            for seed in seeds:
                for c in conditions:
                    print(f"python run.py run {rds(s)} --updates {updates} --seed {seed} --condition {c} "
                          f"--features-root {feats(s)} --device cuda:0 --output {root}/{name(s)}/seed{seed}/{c}")
        print("# ===== AE 汇总（CPU，AD 段完成后；和 v7 条件同一张表，每组都要有本次排的补跑条件）=====")
        print(f"python tools/summarize_v7.py --results {root} --output {root}/summary --addon-conditions {','.join(conditions)}")
        return

    if a.stage == "long":
        long = f"horizon={LONG_HORIZON}"
        print("# 前提：--stage full 的 A–D 段已完成（模型在基础场景上训练好），本文件只做评测，不再训练。")
        print(f"# 长时程测试集：<场景>~{long} 的测试段（每条 {LONG_HORIZON+1} 帧，float16 每条约 93 MB），"
              "前 33 帧和主实验测试段逐位相同；指标见 src/po_jepa/runtime/long_rollout.py。")
        print(f"# ===== L1 编码长时程测试集（GPU，{len(scenes)*a.shards} 条；只编码测试段）=====")
        for s in scenes:
            for i in range(a.shards):
                print(f"python tools/encode_v7.py encode --system {split_scene(s)[0]}{var(s, long)} "
                      f"--trajectories {n} --splits test {enc} --output {feats(s, long)} --device cuda:0 --shard {i}/{a.shards}")
        print("# ===== L2 汇总编码（CPU）=====")
        for s in scenes:
            print(f"python tools/encode_v7.py finalize --system {split_scene(s)[0]}{var(s, long)} "
                  f"--trajectories {n} --splits test --output {feats(s, long)}")
        print(f"# ===== L3 长时程滚动（GPU，{len(scenes)*len(seeds)*len(conditions)} 条，互不依赖）=====")
        for s in scenes:
            for seed in seeds:
                for c in conditions:
                    extra = f" --ac-checkpoint {a.ac_checkpoint}" if c == "vjepa2_ac" else ""
                    print(f"python tools/long_rollout.py --job {root}/{name(s)}/seed{seed}/{c} --features {feats(s, long)} "
                          f"--horizon {LONG_HORIZON} --output {root}/long/{name(s)}/seed{seed}/{c}.json --device cuda:0{extra}")
        print("# ===== L4 汇总（CPU）=====")
        print(f"python tools/summarize_v7.py --results {root} --output {root}/summary")
        return

    if a.stage == "readout":
        long = f"horizon={LONG_HORIZON}"
        out = f"{root}/readout"
        print("# 前提：--stage full 的 A–D 段（主实验缓存和模型）和 --stage long 的 L1–L2（长时程缓存）已完成；本文件不编码、不训练。")
        print("# 指标见 src/po_jepa/runtime/state_readout.py、src/po_jepa/runtime/modal_spectrum.py（模态频率是探索性的）。")
        print(f"# ===== R1 拟合探针（GPU，{len(scenes)} 条；主实验缓存的验证段，full 读出约 10 GB 内存）=====")
        for s in scenes:
            print(f"python tools/state_readout.py fit {ds(s)} --features {feats(s)} --output {out}/probe/{name(s)} --device cuda:0")
        print(f"# ===== R2 真值（CPU，{len(scenes)} 条；反事实重新仿真，gray_scott 最慢）=====")
        for s in scenes:
            print(f"python tools/state_readout.py truth {ds(s)} --features {feats(s)} --long-features {feats(s, long)} "
                  f"--horizon {LONG_HORIZON} --output {out}/truth/{name(s)}.json")
        print(f"# ===== R3 长时程读出、反事实（GPU，{2*len(scenes)*len(seeds)*len(conditions)} 条，互不依赖）=====")
        for s in scenes:
            for seed in seeds:
                for c in conditions:
                    extra = f" --ac-checkpoint {a.ac_checkpoint}" if c == "vjepa2_ac" else ""
                    common = (f"--job {root}/{name(s)}/seed{seed}/{c} --probe {out}/probe/{name(s)} "
                              f"--truth {out}/truth/{name(s)}.json")
                    print(f"python tools/state_readout.py rollout {common} --features {feats(s, long)} --horizon {LONG_HORIZON} "
                          f"--output {out}/rollout/{name(s)}/seed{seed}/{c}.json --device cuda:0{extra}")
                    print(f"python tools/state_readout.py counterfactual {common} --features {feats(s)} "
                          f"--output {out}/counterfactual/{name(s)}/seed{seed}/{c}.json --device cuda:0{extra}")
        modal = [s for s in scenes if split_scene(s)[0] in MODAL_SCENES]
        po = [c for c in conditions if c.startswith("po_jepa")]
        print(f"# ===== R4 模态频率对照（GPU，{len(modal)*len(seeds)*len(po)} 条；只有线性场景、PO-JEPA 条件；探索性）=====")
        for s in modal:
            for seed in seeds:
                for c in po:
                    print(f"python tools/modal_spectrum.py --job {root}/{name(s)}/seed{seed}/{c} --features {feats(s)} "
                          f"--output {out}/modal/{name(s)}/seed{seed}/{c}.json --device cuda:0")
        return

    if a.stage == "timing":
        tests = [(s, t) for s in scenes for t in protocols.TIMING_TESTS]
        print("# 前提：--stage full 的 A–D 段已完成（模型在 4 fps 的基础场景上训练好），本文件只做评测，不再训练。")
        print(f"# 时间采样测试集：{', '.join(protocols.TIMING_TESTS)}；每条帧数 = 32·fps/4 + 1（fps=16 时 129 帧，float16 每条约 93 MB），"
              "整 tick 的帧和主实验测试段逐位相同；指标见 src/po_jepa/runtime/timing_eval.py。")
        print(f"# ===== T1 编码时间采样测试集（GPU，{len(tests)*a.shards} 条；只编码测试段）=====")
        for s, t in tests:
            for i in range(a.shards):
                print(f"python tools/encode_v7.py encode --system {split_scene(s)[0]}{var(s, t)} "
                      f"--trajectories {n} --splits test {enc} --output {feats(s, t)} --device cuda:0 --shard {i}/{a.shards}")
        print("# ===== T2 汇总编码（CPU）=====")
        for s, t in tests:
            print(f"python tools/encode_v7.py finalize --system {split_scene(s)[0]}{var(s, t)} "
                  f"--trajectories {n} --splits test --output {feats(s, t)}")
        print(f"# ===== T3 按帧评测（GPU，{len(tests)*len(seeds)*len(conditions)} 条，互不依赖）=====")
        for s, t in tests:
            for seed in seeds:
                for c in conditions:
                    extra = f" --ac-checkpoint {a.ac_checkpoint}" if c == "vjepa2_ac" else ""
                    print(f"python tools/timing_eval.py --job {root}/{name(s)}/seed{seed}/{c} --test-variant {t} --features {feats(s, t)} "
                          f"--output {root}/timing/{name(s, t)}/seed{seed}/{c}.json --device cuda:0{extra}")
        print("# ===== T4 汇总（CPU）=====")
        print(f"python tools/summarize_v7.py --results {root} --output {root}/summary")
        return

    if a.stage == "space" and "koopman" in conditions:
        # S26a：koopman 的基底是 16×16 的，换网格时要求网格坐标等于 16→G 重采样的目标坐标（koopman.grid_basis）；空间采样的
        # 原生网格 12×12、20×20、24×24 是 regular_grid(G, G)，对不上（20、24 边缘差 0.006–0.010），评测会直接报错。
        # 08 §5.3 给 DROID 原生分辨率写了放宽规则（S11 才实现），仿真空间采样要不要照用另定。
        raise SystemExit("koopman 还不能评空间采样（原生网格和 16×16 基底的重采样坐标对不上，见 08 §5.3），--conditions 里去掉 koopman")
    if a.stage == "space":
        tests = [(s, t) for s in scenes for t in protocols.SPACE_TESTS]
        print("# 前提：--stage full 的 A–D 段已完成（模型在 256、相机不动的基础场景上训练好，基础特征在 --features 下），本文件只做评测，不再训练。")
        print(f"# 空间采样测试集：{', '.join(protocols.SPACE_TESTS)}；每条 33 帧，按原生分辨率编码，特征网格 = resolution/16"
              "（384 时 24×24，float16 每条约 53 MB）；指标见 src/po_jepa/runtime/space_eval.py。")
        print(f"# ===== S1 编码空间采样测试集（GPU，{len(tests)*a.shards} 条；只编码测试段）=====")
        for s, t in tests:
            for i in range(a.shards):
                print(f"python tools/encode_v7.py encode --system {split_scene(s)[0]}{var(s, t)} "
                      f"--trajectories {n} --splits test {enc} --output {feats(s, t)} --device cuda:0 --shard {i}/{a.shards}")
        print("# ===== S2 汇总编码（CPU）=====")
        for s, t in tests:
            print(f"python tools/encode_v7.py finalize --system {split_scene(s)[0]}{var(s, t)} "
                  f"--trajectories {n} --splits test --output {feats(s, t)}")
        print(f"# ===== S3 评测（GPU，{len(tests)*len(seeds)*len(conditions)} 条，互不依赖）=====")
        for s, t in tests:
            for seed in seeds:
                for c in conditions:
                    extra = f" --ac-checkpoint {a.ac_checkpoint}" if c == "vjepa2_ac" else ""
                    print(f"python tools/space_eval.py --job {root}/{name(s)}/seed{seed}/{c} --test-variant {t} --features {feats(s, t)} "
                          f"--base-features {feats(s)} --output {root}/space/{name(s, t)}/seed{seed}/{c}.json --device cuda:0{extra}")
        print("# ===== S4 汇总（CPU）=====")
        print(f"python tools/summarize_v7.py --results {root} --output {root}/summary")
        return

    if a.stage in ("variants", "strength"):
        levels = ("标准",) if a.stage == "variants" else ("轻", "重")
        print("# 前提：--stage full 的 A–D 段已完成（模型在基础场景上训练好）" +
              ("" if a.stage == "variants" else "；强度曲线和标准档共用训练好的模型") + "，本文件只做评测，不再训练。")
        print(f"# 评测协议：po_jepa.protocols（DATASET.md 的协议表），档位 {'、'.join(levels)}"
              + (f"，协议 {','.join(ids)}" if ids else "") + "。")
        tests = [(s, pid, level, t) for s in scenes for pid, level, t in protocols.tests(s, levels, ids)]
        print(f"# ===== V1 编码变体测试集（GPU，{len(tests)*a.shards} 条；只编码测试段 200 条，编号与基础场景测试段一一对应）=====")
        for s, pid, level, t in tests:
            for i in range(a.shards):
                print(f"python tools/encode_v7.py encode --system {split_scene(s)[0]}{var(s, t)} "
                      f"--trajectories {n} --splits test {enc} --output {feats(s, t)} --device cuda:0 --shard {i}/{a.shards}")
        print("# ===== V2 汇总编码（CPU）=====")
        for s, pid, level, t in tests:
            print(f"python tools/encode_v7.py finalize --system {split_scene(s)[0]}{var(s, t)} "
                  f"--trajectories {n} --splits test --output {feats(s, t)}")
        print(f"# ===== V3 分布外评测（GPU，{len(tests)*len(conditions)} 条，种子 1703；只评 16×16 网格单点）=====")
        for s, pid, level, t in tests:
            for c in conditions:
                run = "" if c == "identity" else f" --training-run {root}/{name(s)}/seed1703/{c}"
                extra = f" --ac-checkpoint {a.ac_checkpoint}" if c == "vjepa2_ac" else ""
                print(f"python run.py transfer {rds(s)} --updates {updates} --seed 1703 --condition {c} --test-variant {t}{run} "
                      f"--features-root {feats(s, t)} --device cuda:0 --output {root}/transfer/{name(s, t)}/{c}{extra}")
        if a.stage == "variants":
            print(f"# ===== V4 规划（GPU，{len(scenes)*len(conditions)} 条，种子 1703，每条 {a.plan_episodes} 个回合，基础场景 = P0；"
                  "不动/随机/真值规划三个参照只在 identity 那条里跑）=====")
            for s in scenes:
                for c in conditions:
                    extra = (f" --ac-checkpoint {a.ac_checkpoint} --samples 64" if c == "vjepa2_ac" else "")
                    if c != "identity":
                        extra += " --no-baselines"
                    elif split_scene(s)[0] in ORACLE_SAMPLES:
                        extra += f" --oracle-samples {ORACLE_SAMPLES[split_scene(s)[0]]}"
                    print(f"python tools/plan_v7.py --job {root}/{name(s)}/seed1703/{c} {enc} --episodes {a.plan_episodes} "
                          f"--output {root}/plan/{name(s)}/{c}.json --device cuda:0{extra}")
        print(f"# ===== V5 汇总（CPU）=====")
        print(f"python tools/summarize_v7.py --results {root} --output {root}/summary")
        return

    print(f"# ===== A 编码（GPU，{len(scenes)*a.shards} 条，互不依赖）=====")
    for s in scenes:
        for i in range(a.shards):
            print(f"python tools/encode_v7.py encode {ds(s)} {enc} --output {feats(s)} --device cuda:0 --shard {i}/{a.shards}")
    print("# ===== B 汇总编码（CPU，A 段全部完成后）=====")
    for s in scenes:
        print(f"python tools/encode_v7.py finalize {ds(s)} --output {feats(s)}")
    if a.stage == "full":
        print(f"# ===== B2 动作探针（GPU，{len(scenes)} 条，每条约 10 分钟）：动作在冻结特征里有多强（反事实上限 vs identity）=====")
        for s in scenes:
            system, knobs = split_scene(s)
            print(f"python tools/probe_actions.py --system {system}" + (f" --variant {knobs}" if knobs else "") +
                  f" --trajectories {n} {enc} --output {root}/probe-actions-{name(s)}.json --device cuda:0")
    print("# ===== C 标定（GPU，B 段完成后；每个场景 1 条）=====")
    for s in scenes:
        print(f"python run.py calibrate {rds(s)} --updates {updates} --features-root {feats(s)} --device cuda:0 "
              f"--output {root}/calibrate-{name(s)}")
    probe = scenes[min(1, len(scenes)-1)]
    print("# ===== C2 检查（GPU，C 段完成后跑 1 条：依赖、设备、完整梯度、100 步成本；每种 GPU 型号做一次）=====")
    print(f"python run.py check {rds(probe)} --updates {updates} --features-root {feats(probe)} --device cuda:0 --output {root}/check")
    print(f"# ===== D 训练+评测（GPU，C 段对应场景完成后；{len(scenes)*len(seeds)*len(conditions)} 条，互不依赖）=====")
    for s in scenes:
        for seed in seeds:
            for c in conditions:
                extra = f" --ac-checkpoint {a.ac_checkpoint}" if c == "vjepa2_ac" else ""
                print(f"python run.py run {rds(s)} --updates {updates} --seed {seed} --condition {c} "
                      f"--features-root {feats(s)} --device cuda:0 --output {root}/{name(s)}/seed{seed}/{c}{extra}")
    print("# ===== E 汇总（CPU，D 段完成后；缺的任务会列出来，可以先汇总已完成的）=====")
    print(f"python tools/summarize_v7.py --results {root} --output {root}/summary")


if __name__ == "__main__":
    main()

"""Stage 1 正式任务表（P5，2026-12-16；方案 `unified-plan/stage-plan/2026-12-15_stage1-2-plan-and-compute-request.md` §2、§4，
段文档 docs/segments/STAGE1.md）。只生成命令，不改训练、评测代码。

  python tools/make_stage1_jobs.py --stage train   --scale 3m --third bouncing_balls --draft > jobs-stage1-train.txt
  python tools/make_stage1_jobs.py --stage encode  --scale 3m --third bouncing_balls --draft > jobs-stage1-encode.txt
  python tools/make_stage1_jobs.py --stage heldout --scale 3m --third bouncing_balls --draft > jobs-stage1-heldout.txt
  python tools/make_stage1_jobs.py --stage space   --scale 3m --third bouncing_balls --draft > jobs-stage1-space.txt
  python tools/make_stage1_jobs.py --stage exam    --scale 3m --third bouncing_balls --draft > jobs-stage1-exam.txt

口径（都从方案和状态总览来，改动要先改方案）：
- 场景：双井、单摆，加弹球或推方块之一（--third，方案 §2：“看哪个场景的考卷先过验”）。最小版（--version min，12:20 UTC 暂定）
  只跑双井、单摆，不收 --third，默认臂 A1–A5，三个种子：A1–A4 × 2 场景 × 3 + A5 × 3 = 27 条训练。每个场景 2000 条，物理参数逐轨迹抽
  （PRAND 的 prand=train；双井的 drive [1, 4] 取代 gain=4，见 docs/segments/PRAND.md §3）。
- 编码器 V-JEPA 2.1；按系统分：一帧看不出速度的系统（单摆、弹球）两帧成对 tubelet=pair，一阶系统（双井、推方块）单帧复制
  （状态总览 12-16 10:55 条）。
- 留出参数段（“没见过的场景”）：同名把 prand=train 换成 prand=extrap、prand=combo，只编码测试段，用 run.py transfer 评测。
- 规模一个档位（推荐 3m，阶梯回来再调），20000 步、微批 32（= 阶梯 SCALE_TRAINING、summarize_ladder.LADDER_BUDGET）。
  10m、30m 的学习率要不要除 3 没定，先不收。
- 臂（方案 §2 表，ARMS）：A1 LF 全套；A2 LF 去掉一致性损失；A3 同预算 TF；A4 TF 加同样的一致性损失；A5 TF 多分辨率臂（只 DW）；
  A6 JEPA-WM 配方的参数匹配版；A7 LF + inv + dg（消融表）。A1–A4、A6 在正式方法的结果根里（P4/P6 线程定），A7 在带 dg 的根里，
  A5 在现结构的 -mr1 根里（MRES 只接现结构，读同档现结构的标定）。每个结果根有自己的 identity（主分数的分母）。

还没就绪的前置（PENDING）：生成器知道哪些行依赖哪一项。不写 --draft 时，只要选中的行依赖没就绪的项就报错并列出原因，不悄悄漏排；
写 --draft 时这些行以 “# PENDING[...]” 开头写出来（run_jobs.py 当注释跳过），用来提前核对任务表的样子。就绪一项就从 PENDING 删掉
（tests/test_stage1_jobs.py 核对：标为就绪的行都能过 run.py 的参数解析和放行检查，标为 P4P6 未就绪的行现在确实被 run.py 拒绝）。
"""
import argparse
import importlib.util
from pathlib import Path
import shlex
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent/"src"))
from po_jepa import variants  # noqa: E402


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"stage1_{name}", TOOLS/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


msv = _tool("make_small_validation_jobs")   # 阶梯的开关、方法臂、多分辨率臂写法（不导入 torch）

# ---------- 还没就绪的前置 ----------
PENDING = {
    "M1": "动作机制 Go/No-go 还没出（线程“验证动作引导机制能否用上动作”，预计 12-17 傍晚 UTC）；M1 进方法的话臂的定义要改，任务表等它定稿",
    "ENC21": "V-JEPA 2.1 的编码代码段没合入（线程“让正式管线支持 V-JEPA 2.1 编码”，调节项 encoder=vjepa21）：现在 encode_v7.py "
             "只建 V-JEPA 2，runtime/cache.py 等把编码器 sha 钉在 V-JEPA 2，2.1 的特征读不进来",
    "P4P6": "TF、TF 加一致性损失、JEPA-WM 参数匹配版和 identity 在整体流结构（--structure lf / --space-structure）的档位下还没放行，"
            "A4 的补跑标定也没放行（线程“给 TF 和 JEPA-WM 对照接上规模档位”）",
    "PEXAM": "物理考卷代码（PEXAM3/PEXAM4）还在没推送的分支上，没有合入 full-model，答卷和判分命令写不出来",
    "PRAND-EXAM": "考卷只在固定参数的 double_well~gain=4 等数据上验过卷，逐轨迹参数（prand）数据上的验卷和读逐轨迹参数的代码都还没有",
}
DRAFT_PREFIX = "# PENDING"

# ---------- 规模、步数、种子 ----------
TIERS = ("1m", "3m")                        # 阶梯 1m、3m 用 1e-3 没发散；10m、30m 的学习率口径没定
TRAINING = dict(msv.SCALE_TRAINING)         # n = 2000，updates = 20000（阶梯）
SEEDS = dict(full=(1703, 1704, 1705), min=(1703, 1704, 1705))   # 最小版 12:20 UTC 暂定也是 3 个种子（判定预登记 v1.0 补注）

# ---------- 场景 ----------
# 系统 → 训练数据集的调节项。tubelet=pair 的是一帧看不出速度的系统（状态总览 12-16 10:55）
SCENES = {
    "double_well": "prand=train",
    "pendulum": "prand=train,tubelet=pair",
    "bouncing_balls": "prand=train,tubelet=pair",
    "push": "policy=goal,prand=train",
}
FIXED_SCENES = ("double_well", "pendulum")
THIRD_SCENES = ("bouncing_balls", "push")
PAIR_SYSTEMS = ("pendulum", "bouncing_balls", "cart_pole", "spring_chain", "wave")   # 含一帧看不出的时间导数的系统
HELDOUT = ("prand=extrap", "prand=combo")   # 留出参数段：外推区间、训练区间里没见过的组合角（docs/segments/PRAND.md §1）
NATIVE = ("resolution=192", "resolution=320")   # 原生分辨率输入（方案 §2 评测：原生 192/320；192 是考卷 §11.8 的原生 12×12）

# ---------- 结果根 ----------
# 和 summarize_small_validation.variant_label 同一写法（summarize_ladder 核“变体和结果根目录名一致”）
METHOD = "lf-sinvnyq"          # 正式方法：--structure lf --space-structure inv-nyq（msv.SCALE_METHOD）
DG = "lf-sinvnyqdg"            # A7：再开 dg


class Arm:
    def __init__(self, name, root, condition, what, scenes=None, pending=(), transfer=True):
        self.name, self.root, self.condition, self.what = name, root, condition, what
        self.scenes, self.pending, self.transfer = scenes, tuple(pending), transfer


ARMS = {a.name: a for a in (
    Arm("A1", "method", "po_jepa_full", "LF + inv + nyq（正式方法）"),
    Arm("A2", "method", "po_jepa_no_consistency", "A1 去掉一致性损失"),
    Arm("A3", "method", "matched_transformer", "同预算 TF", pending=("P4P6",)),
    Arm("A4", "method", "transformer_consistency", "TF 加同样的一致性损失（2×2 第四格）", pending=("P4P6",)),
    # A5 不进留出参数段：MRES 的开关只收 run、resume、evaluate（run.py 拒绝 transfer），这条臂要回答的是 12×12 和滚动，不是参数外推
    Arm("A5", "mr1", "matched_transformer", "TF 多分辨率臂（排除“见过 8×8”）", scenes=("double_well",), transfer=False),
    Arm("A6", "method", "jepa_wm_small", "JEPA-WM 配方的参数匹配版（按档放大）", pending=("P4P6",)),
    Arm("A7", "dg", "po_jepa_full", "LF + inv + dg（消融表，dg 正式方法里关）"),
)}
# 结果根 → identity 行是否就绪（整体流结构的根里 identity 现在被 run.py 拒绝）
# 版本的默认臂：最小版 A1–A5（12:20 UTC 暂定；A6、A7 用 --arms 显式加时照建），完整版全部
VERSION_ARMS = dict(full=tuple(ARMS), min=("A1", "A2", "A3", "A4", "A5"))
ROOT_PENDING = dict(method=("P4P6",), dg=("P4P6",), mr1=())
CALIBRATED_ROOTS = ("method", "dg")         # 自己重新标定（改前向和目标式）；mr1 读现结构的标定（另排一行现结构标定）


def root_dir(results, tier, root):
    base = msv.scale_root(tier).rsplit("/", 1)[1]          # dyadic-invb-K16c-be-paint-s<档>
    suffix = dict(method=msv.SCALE_METHOD["methods"][METHOD][1], dg=msv.SCALE_METHOD["methods"][DG][1],
                  mr1=f"-mr{msv.SCALE_MULTIRES['mu']}", be="")[root]
    return f"{results}/{base}{suffix}"


def root_flags(tier, root):
    """每条 run.py 命令的变体开关：阶梯的主结构开关 + 这个根的开关 + 其余方法开关钉成默认值（不依赖外面的环境变量）。"""
    if root in ("method", "dg"):
        flag = msv.SCALE_METHOD["methods"][METHOD if root == "method" else DG][0]
    elif root == "mr1":
        flag = f"--multires-jepa {msv.SCALE_MULTIRES['mu']}"
    elif root == "be":
        flag = ""
    else:
        raise ValueError(root)
    chosen = {token for token in flag.split() if token.startswith("--")}
    pins = " ".join(f"{name} {value}" for name, value in msv.METHOD_DEFAULT_FLAGS if name not in chosen)
    return " ".join(x for x in (msv.scale_flags(tier), flag, pins) if x)


ENCODER = ("encoder", "vjepa21")   # ENC21 的数据集调节项（V-JEPA 2 是默认值，不写进字符串）


def canonical(system, items):
    """规范调节项串（variants.format 按名字排序）。ENC21 合入前 variants 还不认 encoder：其余调节项照常规范化，encoder=vjepa21
    按名字排在最前（e 在 p、t 之前；ENC21 线程给的规范顺序），合入后直接用 variants.format（测试核两者相同）。"""
    items = dict(items)
    encoder = items.pop(ENCODER[0], None)
    try:
        if encoder is not None:
            return variants.format(system, variants.parse(system, ",".join(f"{k}={v}" for k, v in {ENCODER[0]: encoder, **items}.items())))
    except ValueError:
        if "ENC21" not in PENDING:
            raise
    rest = variants.format(system, variants.parse(system, ",".join(f"{k}={v}" for k, v in items.items())))
    if encoder is None:
        return rest
    if any(k < ENCODER[0] for k in items):
        raise ValueError(f"{system}：有调节项排在 encoder 之前，手工规范顺序不成立：{sorted(items)}")
    return ",".join(x for x in (f"{ENCODER[0]}={encoder}", rest) if x)


def scene_name(system, extra=None):
    """<系统>~<规范调节项>，带 encoder=vjepa21；extra 同名覆盖训练调节项（留出参数段 prand=train → prand=extrap，和 run.py transfer
    的叠法相同；encoder 从训练数据集继承）。"""
    items = dict(i.split("=", 1) for i in SCENES[system].split(",") if i)
    items[ENCODER[0]] = ENCODER[1]
    if extra:
        items.update(i.split("=", 1) for i in extra.split(",") if i)
    return f"{system}~{canonical(system, items)}"


def knobs(name):
    return name.partition("~")[2]


class Table:
    """收集任务行；每行带它依赖的未就绪项。"""
    def __init__(self, draft):
        self.lines, self.blocked, self.draft = [], {}, draft

    def comment(self, text):
        self.lines.append(f"# {text}")

    def segment(self, name, text):
        self.lines.append(f"# ===== {name} {text} =====")

    def add(self, command, pending=()):
        pending = sorted(set(pending) & set(PENDING))
        if not pending:
            self.lines.append(command)
            return
        for key in pending:
            self.blocked[key] = self.blocked.get(key, 0)+1
        self.lines.append(f"{DRAFT_PREFIX}[{','.join(pending)}] {command}")

    def finish(self):
        if self.blocked and not self.draft:
            raise SystemExit("这些行依赖还没就绪的前置，正式任务表现在写不出来（加 --draft 可以先看草稿）：\n" + "\n".join(
                f"- {key}（{n} 行）：{PENDING[key]}" for key, n in sorted(self.blocked.items())))
        head = []
        if self.blocked:
            head = ["# DRAFT: lines starting with '# PENDING[...]' wait for these (run_jobs.py skips them as comments):"]
            head += [f"#   {key} ({n} lines): {PENDING[key]}" for key, n in sorted(self.blocked.items())]
        return head+self.lines


def ds(name, n):
    system, _, k = name.partition("~")
    return f"--system {system}" + (f" --variant {k}" if k else "") + f" --trajectories {n}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("encode", "train", "heldout", "space", "exam"), required=True)
    p.add_argument("--scale", choices=TIERS, required=True, help="规模档位（方案推荐 3m；10m、30m 的学习率口径没定，不收）")
    p.add_argument("--third", choices=THIRD_SCENES, help="第三个场景（方案 §2：看哪个场景的考卷先过验）；完整版必填，最小版不收")
    p.add_argument("--version", choices=tuple(SEEDS), default="full",
                   help="full = 三个场景 × A1–A7 × 3 个种子；min = 双井、单摆 × A1–A5 × 3 个种子（12:20 UTC 暂定）")
    p.add_argument("--arms", help=f"逗号分隔；默认完整版 {','.join(VERSION_ARMS['full'])}，最小版 {','.join(VERSION_ARMS['min'])}")
    p.add_argument("--draft", action="store_true", help="依赖没就绪前置的行写成 '# PENDING[...]' 注释，而不是报错")
    p.add_argument("--features", default="../features-vjepa21", help="V-JEPA 2.1 特征根（不和 V-JEPA 2 的特征混放）")
    p.add_argument("--results", default="../results-stage1")
    p.add_argument("--shards", type=int, default=4, help="每个数据集的编码切成几片（每片一张卡）")
    p.add_argument("--upstream-root", default="../vjepa2", help="vjepa2 仓库（ENC21：提交 204698b）")
    p.add_argument("--encoder", default="../checkpoints/vjepa2_1_vitg_384.pt", help="V-JEPA 2.1 ViT-g 检查点（ENC21 核 sha256）")
    a = p.parse_args(argv)
    if a.version == "full" and a.third is None:
        p.error("完整版要 --third（bouncing_balls 或 push）")
    if a.version == "min" and a.third is not None:
        p.error("最小版只跑双井、单摆两个场景，不收 --third（免得以为跑了第三个场景）")
    arms = [x for x in (a.arms if a.arms is not None else ",".join(VERSION_ARMS[a.version])).split(",") if x]
    if not arms or not set(arms) <= set(ARMS) or len(set(arms)) != len(arms):
        raise SystemExit(f"--arms 只能是不重复的 {','.join(ARMS)}")
    arms = [ARMS[x] for x in ARMS if x in arms]
    if a.shards < 1:
        raise SystemExit("--shards 要是正整数")
    systems = (*FIXED_SCENES, *((a.third,) if a.third else ()))
    seeds = SEEDS[a.version]
    n, updates = TRAINING["n"], TRAINING["updates"]
    t = Table(a.draft)
    t.comment(f"Stage 1 formal runs (P5; plan unified-plan/stage-plan/2026-12-15_stage1-2-plan-and-compute-request.md section 2; "
              f"docs/segments/STAGE1.md): tier {a.scale}, scenes {', '.join(scene_name(s) for s in systems)}, seeds "
              f"{', '.join(map(str, seeds))}, {n} trajectories x {updates} updates, encoder V-JEPA 2.1.")

    def feats(name):
        return f"{a.features}/{name}-{n}"

    def arm_scenes(arm):
        return [s for s in systems if arm.scenes is None or s in arm.scenes]

    used_roots = [r for r in ("method", "dg", "mr1") if any(arm.root == r for arm in arms)]

    def job(arm, system, seed):
        return f"{root_dir(a.results, a.scale, arm.root)}/{scene_name(system)}/seed{seed}/{arm.condition}"

    enc = f"--upstream-root {a.upstream_root} --checkpoint {a.encoder}"
    if a.stage == "encode":
        t.comment("V-JEPA 2.1 features of the training datasets (all three splits) and of the held-out parameter test sets "
                  "(test split only). tubelet=pair scenes are encoded as two-frame pairs, the others as single-frame copies.")
        sets = [(scene_name(s), "") for s in systems] + [(scene_name(s, h), " --splits test") for s in systems for h in HELDOUT]
        t.segment("S1-ENC", f"encode (GPU, {len(sets)*a.shards} independent commands)")
        for name, splits in sets:
            for i in range(a.shards):
                t.add(f"python tools/encode_v7.py encode {ds(name, n)}{splits} {enc} --output {feats(name)} --device cuda:0 "
                      f"--shard {i}/{a.shards}", ("ENC21",))
        t.segment("S1-ENCF", f"finalize (CPU, {len(sets)} commands, after S1-ENC)")
        for name, splits in sets:
            t.add(f"python tools/encode_v7.py finalize {ds(name, n)}{splits} --output {feats(name)}", ("ENC21",))
        print("\n".join(t.finish()))
        return

    needs = ("M1", "ENC21")    # 每条训练、评测行都要等臂定稿和 2.1 特征
    if a.stage == "train":
        if "dg" in used_roots and any(s in PAIR_SYSTEMS for s in systems):
            t.comment("A7 (dg) on tubelet=pair scenes: the dg gate was measured on single-frame-copy DW features only; re-run the "
                      "local probe (tools/dg_position_probe.py) on the pair features before these trainings (status 12-16 08:53).")
        t.segment(f"S1-{a.scale}-C", "calibration (GPU): sigma_z and lambda_s (lambda_t = 0, time consistency by structure) for "
                  "the method roots; the current-structure calibration the multi-resolution arm reads (sigma_z)")
        for r in used_roots:
            target = r if r in CALIBRATED_ROOTS else "be"
            for s in (systems if r in CALIBRATED_ROOTS else ARMS["A5"].scenes):
                name = scene_name(s)
                t.add(f"python run.py calibrate {ds(name, n)} --updates {updates} {root_flags(a.scale, target)} "
                      f"--features-root {feats(name)} --device cuda:0 --output {root_dir(a.results, a.scale, r)}/calibrate-{target}/{name}",
                      needs)
        t.segment(f"S1-{a.scale}-C2", "check (GPU, one per calibrated root, on the first scene)")
        for r in used_roots:
            target = r if r in CALIBRATED_ROOTS else "be"
            name = scene_name(systems[0] if r in CALIBRATED_ROOTS else ARMS["A5"].scenes[0])
            t.add(f"python run.py check {ds(name, n)} --updates {updates} {root_flags(a.scale, target)} "
                  f"--features-root {feats(name)} --device cuda:0 --output {root_dir(a.results, a.scale, r)}/check-{target}", needs)
        if any(arm.name == "A4" for arm in arms):
            t.segment(f"S1-{a.scale}-CA", "add-on calibration of transformer_consistency (GPU, one per scene; after the method "
                      "calibration)")
            for s in systems:
                name = scene_name(s)
                t.add(f"python run.py calibrate-addon {ds(name, n)} --updates {updates} {root_flags(a.scale, 'method')} "
                      f"--features-root {feats(name)} --base-calibration local --device cuda:0 "
                      f"--output {root_dir(a.results, a.scale, 'method')}/calibrate-addon/{name}", (*needs, *ARMS["A4"].pending))
        jobs = [(arm, s, seed) for arm in arms for s in arm_scenes(arm) for seed in seeds]
        refs = [(r, s) for r in used_roots for s in systems if r != "mr1" or s in ARMS["A5"].scenes]
        t.segment(f"S1-{a.scale}-D", f"training + evaluation (GPU, {len(jobs)} trainings and {len(refs)} identity evaluations, "
                  "independent; identity = prediction is the start frame, no training, the denominator of the main score)")
        for arm, s, seed in jobs:
            name = scene_name(s)
            t.add(f"python run.py run {ds(name, n)} --updates {updates} --seed {seed} --condition {arm.condition} "
                  f"{root_flags(a.scale, arm.root)} --features-root {feats(name)} --device cuda:0 --output {job(arm, s, seed)}",
                  (*needs, *arm.pending))
        for r, s in refs:
            name = scene_name(s)
            t.add(f"python run.py run {ds(name, n)} --updates {updates} --seed {seeds[0]} --condition identity "
                  f"{root_flags(a.scale, r)} --features-root {feats(name)} --device cuda:0 "
                  f"--output {root_dir(a.results, a.scale, r)}/{name}/seed{seeds[0]}/identity", (*needs, *ROOT_PENDING[r]))
        t.segment(f"S1-{a.scale}-E", "summaries (CPU): the v7 tables of every root (12x12 held-out grid, 8x8, rollout) and the "
                  "main score of every root with the Stage 1 pairs across roots")
        roots = [root_dir(a.results, a.scale, r) for r in used_roots]
        for root in roots:
            t.add(f"python tools/summarize_v7.py --results {root} --output {root}/summary-stage1", needs)
        t.add("python tools/summarize_stage1.py " + " ".join(f"--results {root}" for root in roots)
              + f" --output {a.results}/stage1-s{a.scale}-summary", needs)
        # 相对判定（预登记 unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.0，功劳归属写法 A）。
        # 补注 (4)：先跑最小版、后补完整版时两份结论都报，所以完整版也出一份最小版的判定（只用双井、单摆和 A1–A5）；
        # 跑了完整版时三场景那份是主结论，最小版那份加 --supplement 标“范围受限补充”
        for version in (("min", "full") if a.version == "full" else ("min",)):
            t.add("python tools/judge_stage1.py " + " ".join(f"--results {root}" for root in roots)
                  + f" --version {version}" + (" --supplement" if version == "min" and a.version == "full" else "")
                  + f" --output {a.results}/stage1-s{a.scale}-judgement-{version}", needs)
        print("\n".join(t.finish()))
        return

    if a.stage == "heldout":
        t.comment("Held-out parameter segment ('scenes not seen'): the trained models are evaluated without training on the test "
                  "split of the same scene with prand=extrap (one parameter in its extrapolation range) and prand=combo (a pair of "
                  "parameters in a held-out corner); trajectories are paired with the base test split by index.")
        jobs = [(arm, s, seed, h) for arm in arms if arm.transfer for s in arm_scenes(arm) for seed in seeds for h in HELDOUT]
        roots = [r for r in used_roots if any(arm.transfer and arm.root == r for arm in arms)]
        refs = [(r, s, h) for r in roots for s in systems for h in HELDOUT]
        t.segment(f"S1-{a.scale}-H", f"transfer evaluation (GPU, {len(jobs)} + {len(refs)} identity, independent)")
        for arm, s, seed, h in jobs:
            name = scene_name(s)
            t.add(f"python run.py transfer {ds(name, n)} --updates {updates} --seed {seed} --condition {arm.condition} "
                  f"--test-variant {h} --training-run {job(arm, s, seed)} {root_flags(a.scale, arm.root)} "
                  f"--features-root {feats(scene_name(s, h))} --device cuda:0 "
                  f"--output {root_dir(a.results, a.scale, arm.root)}/transfer/{scene_name(s, h)}/seed{seed}/{arm.condition}",
                  (*needs, *arm.pending))
        for r, s, h in refs:
            name = scene_name(s)
            t.add(f"python run.py transfer {ds(name, n)} --updates {updates} --seed {seeds[0]} --condition identity "
                  f"--test-variant {h} {root_flags(a.scale, r)} --features-root {feats(scene_name(s, h))} --device cuda:0 "
                  f"--output {root_dir(a.results, a.scale, r)}/transfer/{scene_name(s, h)}/seed{seeds[0]}/identity",
                  (*needs, *ROOT_PENDING[r]))
        t.segment(f"S1-{a.scale}-HE", "summaries (CPU): change against the base test split, paired by window")
        for r in roots:
            root = root_dir(a.results, a.scale, r)
            t.add(f"python tools/summarize_v7.py --results {root} --output {root}/summary-stage1-heldout", needs)
        print("\n".join(t.finish()))
        return

    if a.stage == "space":
        t.comment("Native-resolution inputs (12x12 from 192 px, 20x20 from 320 px): encoded natively, evaluated without training "
                  "by tools/space_eval.py, paired with the base 16x16 test windows.")
        sets = [scene_name(s, v) for s in systems for v in NATIVE]
        t.segment("S1-SENC", f"encode the native-resolution test sets (GPU, {len(sets)*a.shards} commands, test split only)")
        for name in sets:
            for i in range(a.shards):
                t.add(f"python tools/encode_v7.py encode {ds(name, n)} --splits test {enc} --output {feats(name)} --device cuda:0 "
                      f"--shard {i}/{a.shards}", ("ENC21",))
        t.segment("S1-SENCF", f"finalize (CPU, {len(sets)} commands)")
        for name in sets:
            t.add(f"python tools/encode_v7.py finalize {ds(name, n)} --splits test --output {feats(name)}", ("ENC21",))
        jobs = [(arm, s, seed, v) for arm in arms for s in arm_scenes(arm) for seed in seeds for v in NATIVE]
        refs = [(r, s, v) for r in used_roots for s in systems if r != "mr1" or s in ARMS["A5"].scenes for v in NATIVE]
        t.segment(f"S1-{a.scale}-S", f"space evaluation (GPU, {len(jobs)} + {len(refs)} identity, independent)")
        for arm, s, seed, v in jobs:
            t.add(f"python tools/space_eval.py --job {job(arm, s, seed)} --test-variant {v} --features {feats(scene_name(s, v))} "
                  f"--base-features {feats(scene_name(s))} --output {root_dir(a.results, a.scale, arm.root)}/space/"
                  f"{scene_name(s, v)}/seed{seed}/{arm.condition}.json --device cuda:0", (*needs, *arm.pending))
        for r, s, v in refs:      # identity 的任务目录是训练段 S1-<档>-D 里那条（只评测）
            root = root_dir(a.results, a.scale, r)
            t.add(f"python tools/space_eval.py --job {root}/{scene_name(s)}/seed{seeds[0]}/identity --test-variant {v} "
                  f"--features {feats(scene_name(s, v))} --base-features {feats(scene_name(s))} "
                  f"--output {root}/space/{scene_name(s, v)}/seed{seeds[0]}/identity.json --device cuda:0", (*needs, *ROOT_PENDING[r]))
        t.segment(f"S1-{a.scale}-SE", "summaries (CPU)")
        for r in used_roots:
            root = root_dir(a.results, a.scale, r)
            t.add(f"python tools/summarize_v7.py --results {root} --output {root}/summary-stage1-space", needs)
        print("\n".join(t.finish()))
        return

    # exam：考卷的答卷和判分命令要等考卷代码合入；先列出要交的答卷（规格书 §2、§11.8、§12.5）
    t.comment("Physics exam (spec unified-plan/physics-exam/2026-12-15_physics-exam-spec.md sections 2, 11.8, 12): one answer "
              "sheet per (arm, scene, seed) with the readings of section 12.5 (fine 16x16 direct Q-main T = 1/2/4/8, Q-cf, "
              "stepwise T >= 2, coarse 8x8, native 12x12, Q-free), on the in-distribution test split and on the held-out "
              "prand=extrap / prand=combo test splits (arms outside the held-out segment, A5, answer the in-distribution split "
              "only); then the tier tables and the per-dimension relative comparison.")
    jobs = [(arm, s, seed) for arm in arms for s in arm_scenes(arm) for seed in seeds]
    sheets = sum(1+len(HELDOUT)*arm.transfer for arm, _, _ in jobs)
    t.segment(f"S1-{a.scale}-X", f"answer sheets (GPU, {sheets} independent)")
    for arm, s, seed in jobs:
        for split in ("", *(HELDOUT if arm.transfer else ())):       # 预登记 §3：A5 不进留出段
            t.add(f"EXAM-ANSWER --job {job(arm, s, seed)} --dataset {scene_name(s, split or None)}", (*needs, *arm.pending, "PEXAM",
                  "PRAND-EXAM"))
    t.segment(f"S1-{a.scale}-XE", "scoring (CPU)")
    t.add(f"EXAM-SCORE --results {a.results} --tier {a.scale}", (*needs, "PEXAM", "PRAND-EXAM"))
    print("\n".join(t.finish()))


if __name__ == "__main__":
    main()

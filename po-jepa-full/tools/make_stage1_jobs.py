"""Stage 1 正式任务表（P5，2026-12-16；方案 `unified-plan/stage-plan/2026-12-15_stage1-2-plan-and-compute-request.md` §2、§4，
段文档 docs/segments/STAGE1.md）。只生成命令，不改训练、评测代码。

  python tools/make_stage1_jobs.py --stage encode    --scale 3m --third bouncing_balls --draft > jobs-stage1-encode.txt
  python tools/make_stage1_jobs.py --stage reference --scale 3m --third bouncing_balls --draft > jobs-stage1-reference.txt
  python tools/make_stage1_jobs.py --stage train     --scale 3m --third bouncing_balls --draft > jobs-stage1-train.txt
  python tools/make_stage1_jobs.py --stage collapse  --scale 3m --third bouncing_balls --draft > jobs-stage1-collapse.txt
  python tools/make_stage1_jobs.py --stage heldout   --scale 3m --third bouncing_balls --draft > jobs-stage1-heldout.txt
  python tools/make_stage1_jobs.py --stage space     --scale 3m --third bouncing_balls --draft > jobs-stage1-space.txt
  python tools/make_stage1_jobs.py --stage exam      --scale 3m --third bouncing_balls --draft > jobs-stage1-exam.txt

顺序（预登记 v1.1 §8.2 和 §7 补注）：encode → reference（参照表先于任何训练结果回传）→ train → collapse（每条运行的动作通路检查
落盘、判分）→ heldout、space → exam（考卷前有闸门：有运行没判过塌缩就不出答卷）。

口径（都从方案和状态总览来，改动要先改方案）：
- 场景：双井、单摆，加弹球或推方块之一（--third，方案 §2：“看哪个场景的考卷先过验”）。最小版（--version min，12:20 UTC 暂定）
  只跑双井、单摆，不收 --third，默认臂 A1–A5 加只在双井上的 A6，三个种子：A1–A4 × 2 场景 × 3 + A5 × 3 + A6 × 3 = 30 条训练。每个场景 2000 条，物理参数逐轨迹抽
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
（tests/test_stage1_jobs.py 核对：每条 run.py 行都能过 run.py 的参数解析和放行检查；P4/P6 即 TIERB，PR #84，已合入）。
"""
import argparse
import importlib.util
import hashlib
import json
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
# The texts below are printed at the head of draft job tables, which go to external machines: English only.
PENDING = {
    "ENC21": "the V-JEPA 2.1 encoding segment (ENC21, dataset key encoder=vjepa21) is not merged yet: encode_v7.py only builds "
             "V-JEPA 2 and runtime/cache.py pins the V-JEPA 2 encoder sha, so V-JEPA 2.1 features cannot be written or read",
    "ACTRUN": "tools/action_check.py run has not been run on the real structure of every Stage 1 arm yet (prereg v1.1 section "
              "8.2.1: it must be made to work on every run, no run may be skipped). The adaptation and its tests belong to the "
              "action-check adaptation thread; remove this key when its tests pass. This segment only did one CPU smoke with "
              "random initial weights (A4 not reached, docs/segments/STAGE1.md section 6)",
    "PEXAM": "the exam validation code is merged (PEXAM to PEXAM4, PR #86), but the pieces Stage 1 needs are not: the model "
             "answer step (EXAMANS, tools/exam_answer.py, written, waiting for integration), the scoring inputs (PEXAM7) and the "
             "relative scoring (PEXAM6). The answer lines below already use the EXAMANS command line; the scoring line is a placeholder",
    "PEXAM8": "the double-well exam on V-JEPA 2.1 (PEXAM8) is not merged. Its reader layout is not the classical work-directory "
              "layout, so tools/exam_answer.py needs explicit --answers and --reader arguments there (main reader name: "
              "report3_300app.json, V8.<grid>.main_reader). The double-well answer lines carry the token DW-EXAM-INPUTS[<mode>] "
              "where those arguments go; replace the token before removing this key",
    "MANIFEST": "MANIFEST.json does not cover every result-relevant source file (src/po_jepa, configs, run.py; prereg v1.2 note "
                "seven, item 30 compares runs file by file through MANIFEST): complete and recompute MANIFEST on the commit "
                "Stage 1 starts from. This key is not removed by hand: it is checked against the working tree each time a "
                "table is written (python tools/make_stage1_jobs.py --pin-sources <dir> names the files)",
    "PRAND-EXAM": "the exam has only been validated on fixed-parameter data (double_well~gain=4 and the like); the validation on "
                  "per-trajectory-parameter (prand) data, which produces the exam work directories the answer lines read, does not exist yet",
}
DRAFT_PREFIX = "# PENDING"
# reference：编码之后、训练之前（动作真值、读出探针、参照预测器的 relative_shift:swap，预登记 §7 的 15:35 UTC 补注）；
# collapse：训练之后、考卷答卷之前（预登记 v1.1 §8.2.1）
STAGES = ("encode", "reference", "train", "collapse", "heldout", "space", "exam")
REFERENCE_FLOOR = 0.05      # 某个场景里看动作的线性参照（dmdS）的总体 relative_shift:swap 低于它：交“合并思考”线程另起一节处理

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
    Arm("A3", "method", "matched_transformer", "同预算 TF"),
    Arm("A4", "method", "transformer_consistency", "TF 加同样的一致性损失（2×2 第四格）"),
    # A5 不进留出参数段：MRES 的开关只收 run、resume、evaluate（run.py 拒绝 transfer），这条臂要回答的是 12×12 和滚动，不是参数外推
    Arm("A5", "mr1", "matched_transformer", "TF 多分辨率臂（排除“见过 8×8”）", scenes=("double_well",), transfer=False),
    Arm("A6", "method", "jepa_wm_small", "JEPA-WM 配方的参数匹配版（按档放大）"),
    Arm("A7", "dg", "po_jepa_full", "LF + inv + dg（消融表，dg 正式方法里关）"),
)}
# 结果根 → identity 行是否就绪（整体流结构的根里 identity 现在被 run.py 拒绝）
# 版本的默认臂：最小版 A1–A5（12:20 UTC 暂定）加 A6 只双井（Jerry 12-16 15:13 UTC 卡上定“三条都补”，新增算力已同意）；
# A7 用 --arms 显式加时照建。完整版全部臂，A6 三个场景都跑。
VERSION_ARMS = dict(full=tuple(ARMS), min=("A1", "A2", "A3", "A4", "A5", "A6"))
VERSION_SCENES = dict(full={}, min={"A6": ("double_well",)})      # 版本里比臂自己的 scenes 更窄的场景限制


def arm_scenes_in(version, name):
    """这个版本里这条臂设计在哪些系统上；None = 这个版本的全部场景。"""
    return VERSION_SCENES[version].get(name, ARMS[name].scenes)


# 动作通路塌缩和替补种子（预登记 v1.1 §8.2，12-16 15:26 UTC 冻结；Jerry 15:13 UTC 定：对照的动作通路塌缩时补跑替补种子）
CONTROL_ARMS = ("A3", "A4", "A5", "A6")     # 对照臂；我方臂 A1、A2（和消融 A7）不替补
RESERVE_SEEDS = (1706, 1707)                # 固定顺序；每个（臂，场景）最多 2 条
COLLAPSE_THRESHOLD = 0.01                   # r_col = 验证段总体 relative_shift:swap；小于它记“动作通路塌缩”
ROOT_PENDING = dict(method=(), dg=(), mr1=())      # P4/P6（TIERB，PR #84；A4 标定的修复 PR #87，full-model 8289121）合入后各根的 identity 都已放行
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


EXAM_TABLES = ("ID", "combo", "extrap")       # 考卷判分根目录下的三张表（pexam6_judge.py / pexam7_inputs.py 的目录名）
assert {f"prand={x}" for x in EXAM_TABLES[1:]} == set(HELDOUT)


# Scenes whose exam uses the classical work-directory layout (tools/physics_exam_classical/run_local.py SCENES): the answer
# tool finds answers and readers from --exam-dir. Double well uses the PEXAM8 layout and needs explicit --answers / --reader.
CLASSICAL_EXAM = ("pendulum", "push", "bouncing_balls")
DW_EXAM_TOKEN = "DW-EXAM-INPUTS"


def answer_line(arm, system, seed, split, job_dir, features, exam_work, root, pending) -> tuple:
    """(command, pending keys) of one model answer sheet. split: "" (table ID) or a HELDOUT item (prand=combo / prand=extrap).
    Output: <root>/<table>/<system>/windows/<arm>_seed<seed>.npz; the scene folder is the base system name, the same name
    expected.json lists. Held-out tables read the readers of the prand=train exam directory (exam spec section 13.2)."""
    mode = split.partition("=")[2] if split else "train"
    table = mode if split else EXAM_TABLES[0]
    assert table in EXAM_TABLES
    here = f"{exam_work}/{system}-prand-{mode}/vjepa21"
    if system in CLASSICAL_EXAM:
        inputs = f"--exam-dir {here}" + (f" --exam-readers {exam_work}/{system}-prand-train/vjepa21" if split else "")
        keys = ("PEXAM", "PRAND-EXAM")
    else:
        inputs = f"{DW_EXAM_TOKEN}[{mode}]"
        keys = ("PEXAM", "PRAND-EXAM", "PEXAM8")
    return (f"python tools/exam_answer.py --job {job_dir} --arm {arm.name}" + (f" --test-variant {split}" if split else "")
            + f" --features {features} {inputs} --output {root}/{table}/{system}/windows/{arm.name}_seed{seed}.npz --device cuda:0",
            (*pending, *keys))


def exam_root(results, tier):
    return f"{results}/stage1-s{tier}-exam"


def expected_tables(version, third=None) -> dict:
    """{表: {臂: [场景基本名]}}：这个版本的任务表里每个臂在每张考卷表要跑的全部场景（预登记 §7 补注三第 19 条：绝对档位结论的
    Holm 族按任务清单定，不随答卷到没到缩小）。只由版本和第三个场景决定，和 --arms、--reserve、任何结果无关。
    ID = 分布内测试段，全部臂；combo、extrap = 留出参数段，只有进留出段的臂（A5 不进，表里就没有它）。"""
    if (version == "full") != (third is not None) or (third is not None and third not in THIRD_SCENES):
        raise ValueError("完整版要第三个场景（bouncing_balls 或 push），最小版没有")
    systems = (*FIXED_SCENES, *((third,) if third else ()))
    out = {table: {} for table in EXAM_TABLES}
    for name in VERSION_ARMS[version]:
        limit = arm_scenes_in(version, name)
        mine = [s for s in systems if limit is None or s in limit]
        for table in EXAM_TABLES:
            if mine and (table == "ID" or ARMS[name].transfer):
                out[table][name] = mine
    return out


def write_expected(root, version, third=None) -> list:
    """<root>/<表>/expected.json。已经有而内容不同就报错：这张清单在训练开跑前定死，要改先改方案和预登记。"""
    written = []
    for table, by_arm in expected_tables(version, third).items():
        path = Path(root)/table/"expected.json"
        text = json.dumps(by_arm, indent=1, ensure_ascii=False)
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != by_arm:
                raise SystemExit(f"{path} 已经有，而且和这份任务表（版本 {version}，第三个场景 {third}）不一样：清单在训练开跑前定死，不覆盖")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        written.append(str(path))
    return written


# ---------- 结果相关源码 R（预登记 v1.2 补注七第 30 条） ----------
R_TOPS = ("src/po_jepa", "configs")           # 这两个目录下的全部文件，加 run.py
R_FILES = ("run.py",)
# 不算进 R：Stage 1 自己的标定命令写出来的文件（run.py calibrate / calibrate-addon，粗码拟合），不在 MANIFEST 里；
# 标定归第 30 条 (b) 的“A4 的标定”那一类。17:40 UTC 已请预登记线程确认这个读法。
R_GENERATED = ("configs/calibration/", "configs/coarse/", "configs/train/v7_calibration.yaml")   # last one: the old path of the same product
# 属于 R、照样钉住，但有理由不在 MANIFEST 里（不算 MANIFEST 没覆盖）：
R_NOT_IN_MANIFEST = {
    "configs/train/v4.yaml": "v6 的 calibrate 会改写它，进 MANIFEST 会坏掉 v6 的复现路径；内容由 check 报告的 v4_overlay_sha256 "
                             "和登记里合并后的配置钉住（ENC21 线程核实，协调者 12-16 17:32 UTC 转）",
}


def in_r(name) -> bool:
    return ((name in R_FILES or any(name.startswith(top+"/") for top in R_TOPS))
            and not any(name.startswith(g) for g in R_GENERATED))


def sources_pin(results, tier):
    return f"{results}/stage1-s{tier}-code"


def result_sources(root=None) -> dict:
    """工作目录里 R 的每个文件的 sha256（不读 MANIFEST；__pycache__ 和 .pyc 不算）。"""
    root = TOOLS.parent if root is None else Path(root)
    names = [x for x in R_FILES if (root/x).is_file()]
    for top in R_TOPS:
        names += [q.relative_to(root).as_posix() for q in (root/top).rglob("*")
                  if q.is_file() and "__pycache__" not in q.parts and q.suffix != ".pyc"]
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sorted(names) if in_r(name)}


def manifest_gaps(root=None) -> tuple:
    """(R 里不在 MANIFEST 或摘要不同的文件, MANIFEST 里有而目录里没有的 R 文件)。两个都空 = MANIFEST 覆盖了 R。"""
    root = TOOLS.parent if root is None else Path(root)
    sources = result_sources(root)
    listed = json.loads((root/"MANIFEST.json").read_bytes())["files_sha256"]
    return (sorted(k for k, v in sources.items() if listed.get(k) != v and not (k in R_NOT_IN_MANIFEST and k not in listed)),
            sorted(k for k in listed if in_r(k) and k not in sources))


def pin_sources(directory, root=None) -> str:
    """Stage 1 的全部正式运行（含替补种子、identity、标定）和评测用同一份结果相关源码（第 30 条 (b)(c)(f)）。
    第一次调用把当前 R 的逐文件摘要写进 <directory>/sources.json；之后每次拿当前的 R 和它比，不同就报错并列出文件。
    每次都把当时的 MANIFEST.json 存一份到 <directory>/manifests/<它的 sha256>.json：运行只登记 delivery_manifest_sha256，
    判分要逐文件比时从这里取（取不到按“代码不一致”处理）。
    R 里有文件不在 MANIFEST，或和 MANIFEST 记的不一样，也报错：第 30 条按 MANIFEST 逐文件比，MANIFEST 不全就比不到。
    只比 R，不比 MANIFEST 摘要本身；但注意 run.py 的续训和 transfer 比整份预登记（含 MANIFEST 摘要），MANIFEST 变了它自己会拒。"""
    root = TOOLS.parent if root is None else Path(root)
    sources = result_sources(root)
    if not sources:
        raise SystemExit(f"{root} 下没有找到结果相关源码（src/po_jepa、configs、run.py），不钉")
    manifest_bytes = (root/"MANIFEST.json").read_bytes()
    loose, gone = manifest_gaps(root)
    if loose or gone:
        raise SystemExit("MANIFEST.json 和工作目录里的结果相关源码对不上，不钉。"
                         + (f"不在 MANIFEST 或摘要不同：{'、'.join(loose)}。" if loose else "")
                         + (f"MANIFEST 里有而目录里没有：{'、'.join(gone)}。" if gone else "")
                         + "先把 MANIFEST 补全、重算（预登记 v1.2 补注七第 30 条按 MANIFEST 逐文件比）")
    directory = Path(directory)
    pin = directory/"sources.json"
    state = "written"
    if pin.exists():
        pinned = json.loads(pin.read_text(encoding="utf-8")).get("files_sha256")
        if type(pinned) is not dict or not pinned:
            raise SystemExit(f"{pin} 读不出 files_sha256：不是这个工具写的文件，先查清楚再跑")
        differ = sorted(k for k in set(pinned) | set(sources) if pinned.get(k) != sources.get(k))
        if differ:
            raise SystemExit(f"结果相关源码和 Stage 1 开跑时钉下的不一样（{pin}），不同的文件：{'、'.join(differ)}。"
                             "同一个判定里的运行必须出自同一份代码（预登记 v1.2 补注七第 30 条）：换回开跑时的提交再跑。"
                             "确实要修代码，只有第 30 条 (e) 的两条路，先报“合并思考”线程和 Jerry，不要自己删这个文件")
        state = "same"
    else:
        directory.mkdir(parents=True, exist_ok=True)
        pin.write_text(json.dumps(dict(files_sha256=sources), indent=1, sort_keys=True), encoding="utf-8")
    copy = directory/"manifests"/f"{hashlib.sha256(manifest_bytes).hexdigest()}.json"
    if not copy.exists():
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(manifest_bytes)
    elif copy.read_bytes() != manifest_bytes:
        raise SystemExit(f"{copy} 的内容和它的文件名（sha256）对不上，先查清楚再跑")
    return state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--pin-sources", metavar="DIR", help="不出任务表：第一次把当前结果相关源码（src/po_jepa、configs、run.py，不含标定"
                   "写出的文件）的逐文件摘要写进 DIR/sources.json，之后每次核当前的和它相同，不同就报错；每次存一份 MANIFEST.json 的"
                   "副本到 DIR/manifests/。encode 之外每个阶段的第一行（预登记 v1.2 补注七第 30 条）")
    p.add_argument("--write-expected", metavar="DIR", help="不出任务表，只写 <DIR>/<ID|combo|extrap>/expected.json：这个版本每个臂在每张考卷表"
                   "要跑的全部场景（只看 --version 和 --third）。训练开跑前跑一次（train 阶段的第一行）；已有而内容不同就报错")
    p.add_argument("--scale", choices=TIERS, help="规模档位（方案推荐 3m；10m、30m 的学习率口径没定，不收）")
    p.add_argument("--third", choices=THIRD_SCENES, help="第三个场景（方案 §2：看哪个场景的考卷先过验）；完整版必填，最小版不收")
    p.add_argument("--version", choices=tuple(SEEDS), default="full",
                   help="full = 三个场景 × A1–A7 × 3 个种子；min = 双井、单摆 × A1–A5 × 3 个种子，加双井上的 A6（12:20 UTC 暂定，15:13 UTC 加 A6）")
    p.add_argument("--arms", help=f"逗号分隔；默认完整版 {','.join(VERSION_ARMS['full'])}，最小版 {','.join(VERSION_ARMS['min'])}")
    p.add_argument("--reserve", help="替补种子的运行，逗号分隔的 臂:系统:种子（例 A3:double_well:1706）。只收对照臂 "
                   f"{','.join(CONTROL_ARMS)} 和种子 {'、'.join(map(str, RESERVE_SEEDS))}；该补哪几条由 tools/collapse_stage1.py 按验证段的 "
                   "r_col 给出（只看塌缩，不看任何分数）。给了它，各阶段只出这几条运行的行")
    p.add_argument("--draft", action="store_true", help="依赖没就绪前置的行写成 '# PENDING[...]' 注释，而不是报错")
    p.add_argument("--features", default="../features-vjepa21", help="V-JEPA 2.1 特征根（不和 V-JEPA 2 的特征混放）")
    p.add_argument("--results", default="../results-stage1")
    p.add_argument("--exam-work", default="../exam-work", help="exam validation work directory on V-JEPA 2.1 prand data: "
                   "<dir>/<system>-prand-<train|combo|extrap>/vjepa21 (read by tools/exam_answer.py in the exam stage)")
    p.add_argument("--shards", type=int, default=4, help="每个数据集的编码切成几片（每片一张卡）")
    p.add_argument("--upstream-root", default="../vjepa2", help="vjepa2 仓库（ENC21：提交 204698b）")
    p.add_argument("--encoder", default="../checkpoints/vjepa2_1_vitg_384.pt", help="V-JEPA 2.1 ViT-g 检查点（ENC21 核 sha256）")
    a = p.parse_args(argv)
    if sum(x is not None for x in (a.stage, a.write_expected, a.pin_sources)) != 1:
        p.error("--stage、--write-expected、--pin-sources 给一个，且只给一个")
    if a.pin_sources is not None:      # 只看当前源码，和档位、版本、场景都无关
        if a.arms is not None or a.reserve is not None or a.draft or a.third is not None or a.scale is not None:
            p.error("--pin-sources 只收目录，不收 --scale、--third、--arms、--reserve、--draft")
        state = pin_sources(a.pin_sources)
        print(f"stage 1 result-relevant sources: {state} ({a.pin_sources})")
        return
    if a.scale is None:
        p.error("--scale 必填")
    if a.version == "full" and a.third is None:
        p.error("完整版要 --third（bouncing_balls 或 push）")
    if a.version == "min" and a.third is not None:
        p.error("最小版只跑双井、单摆两个场景，不收 --third（免得以为跑了第三个场景）")
    if a.write_expected is not None:
        if a.arms is not None or a.reserve is not None or a.draft:
            p.error("--write-expected 只看 --version 和 --third，不收 --arms、--reserve、--draft")
        paths = write_expected(a.write_expected, a.version, a.third)
        print(f"stage 1 expected scenes ({a.version}{', ' + a.third if a.third else ''}): " + ", ".join(paths))
        return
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

    if a.stage != "encode":       # 替补运行的任务表也有这一行：替补种子和原运行用同一份训练源码
        t.segment(f"S1-{a.scale}-P0", "one code version for all of Stage 1 (CPU, FIRST line of every stage after encode; prereg "
                  "v1.2 note seven, item 30): the first call writes the sha256 of every result-relevant source file (src/po_jepa, "
                  "configs, run.py; not the calibration files the calibration commands write) to <dir>/sources.json, every "
                  "later call compares the working tree with it and fails on any difference, naming the files; each call also "
                  "keeps a copy of MANIFEST.json under <dir>/manifests/ for the judgement. Runs trained or evaluated with "
                  "different code get no formal judgement. If it fails: go back to the commit Stage 1 started on; do not "
                  "delete the file. Return <dir> with the results")
        t.add(f"python tools/make_stage1_jobs.py --pin-sources {sources_pin(a.results, a.scale)}",
              ("ENC21", *(("MANIFEST",) if any(manifest_gaps()) else ())))

    def feats(name):
        return f"{a.features}/{name}-{n}"

    def arm_scenes(arm):
        scenes = arm_scenes_in(a.version, arm.name)
        return [s for s in systems if scenes is None or s in scenes]

    # 要跑的（臂，系统，种子）：平时是全表；--reserve 时只有替补运行（配置和原运行完全相同，只换种子）
    reserve = None
    if a.reserve is not None:
        if a.stage == "encode":
            raise SystemExit("--reserve 不用于 encode（替补种子用同一份特征）")
        reserve = []
        for item in [x for x in a.reserve.split(",") if x]:
            parts = item.split(":")
            if len(parts) != 3 or not parts[2].isdigit():
                raise SystemExit(f"--reserve 的每一项是 臂:系统:种子，读不了 {item!r}")
            name, system, seed = parts[0], parts[1], int(parts[2])
            if name not in CONTROL_ARMS:
                raise SystemExit(f"--reserve 只收对照臂 {','.join(CONTROL_ARMS)}（我方臂不替补），不是 {name}")
            if name not in [arm.name for arm in arms] or system not in arm_scenes(ARMS[name]):
                raise SystemExit(f"--reserve {item}：这个版本和 --arms 里，{name} 不在 {system} 上跑")
            if seed not in RESERVE_SEEDS:
                raise SystemExit(f"--reserve 的种子只能是 {'、'.join(map(str, RESERVE_SEEDS))}（固定顺序，每个臂和场景最多 2 条），不是 {seed}")
            if (ARMS[name], system, seed) in reserve:
                raise SystemExit(f"--reserve 里 {item} 重复")
            reserve.append((ARMS[name], system, seed))
        if not reserve:
            raise SystemExit("--reserve 是空的")
        t.comment("RESERVE SEEDS (prereg v1.1 section 8.2.4): control-arm runs whose action path collapsed (validation r_col < "
                  f"{COLLAPSE_THRESHOLD:g}) are supplemented in the fixed order {', '.join(map(str, RESERVE_SEEDS))}; same "
                  "configuration, only the seed differs. Which runs: tools/collapse_stage1.py (validation only, no score). "
                  "Budget: at most 10 reserve runs in the minimal version (Jerry's card); beyond that the tool lists them as "
                  "over budget and they need his approval.")

    def runs():
        return list(reserve) if reserve is not None else [(arm, s, seed) for arm in arms for s in arm_scenes(arm) for seed in seeds]

    used_roots = [r for r in ("method", "dg", "mr1") if any(arm.root == r for arm in arms)]

    def job(arm, system, seed):
        return f"{root_dir(a.results, a.scale, arm.root)}/{scene_name(system)}/seed{seed}/{arm.condition}"

    enc = f"--upstream-root {a.upstream_root} --checkpoint {a.encoder}"
    if a.stage == "encode":
        t.comment("V-JEPA 2.1 features of the training datasets (all three splits) and of the held-out parameter test sets "
                  "(test split only). tubelet=pair scenes are encoded as two-frame pairs, the others as single-frame copies. Loading the "
                  "V-JEPA 2.1 encoder peaks at about 8.1 GB of host memory per process (measured by the ENC21 thread): allow 8-9 GB "
                  "for each encode command that runs at the same time.")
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

    def truth(s):
        return f"{a.results}/action-check-s{a.scale}/truth/{scene_name(s)}-validation.json"

    def probe(s):
        return f"{a.results}/action-check-s{a.scale}/probe/{scene_name(s)}"

    if a.stage == "reference":
        if reserve is not None:
            raise SystemExit("--reserve 不用于 reference（真值、探针、参照预测器每个场景只做一次）")
        t.comment("Before any training (after encoding): per scene, the commanded actions and simulator states of the validation "
                  "windows (truth), the train-split state-readout probe (descriptive quantities only), and the reference "
                  "predictors' relative_shift:swap on the same 400 validation windows the collapse check uses. No Stage 1 model "
                  "is read: these are not Stage 1 results. If the action-aware linear reference (dmdS) is below "
                  f"{REFERENCE_FLOOR:g} overall in a scene, the fixed collapse line 0.01 may be too high there: stop and hand "
                  "the table to the prereg thread BEFORE any run's collapse mark is looked at (prereg section 7, note of 15:35 UTC).")
        t.comment("HOW TO RETURN IT: put the whole directory "
                  f"{a.results}/stage1-s{a.scale}-reference-shift/ into the return pack as soon as segment RS has run, ahead of "
                  "any training result. No Stage 1 run's r_col may be looked at until the prereg thread has confirmed this "
                  "table (once one is seen the collapse line can no longer be changed). The 'collapse' stage enforces it: its "
                  "gate and its table refuse to run unless every scene's reference table is there and clear.")
        t.segment(f"S1-{a.scale}-AT", f"truth of the validation windows (CPU, {len(systems)} commands, once per scene)")
        for s in systems:
            name = scene_name(s)
            t.add(f"python tools/action_check.py truth {ds(name, n)} --features {feats(name)} --split validation "
                  f"--output {truth(s)}", ("ENC21",))
        t.segment(f"S1-{a.scale}-AP", f"train-split state-readout probe (GPU, {len(systems)} commands, once per scene)")
        for s in systems:
            name = scene_name(s)
            t.add(f"python tools/action_check.py probe {ds(name, n)} --features {feats(name)} --output {probe(s)} --device cuda:0",
                  ("ENC21",))
        t.segment(f"S1-{a.scale}-RF", f"reference predictors: fit on the train split (CPU, {len(systems)} commands, about 5 GB of "
                  "memory and under an hour each)")
        ref = f"{a.results}/action-check-s{a.scale}"
        for s in systems:
            name = scene_name(s)
            t.add(f"python tools/reference_predictors.py fit {ds(name, n)} --features {feats(name)} --output {ref}/reference-fit/{name}",
                  ("ENC21",))
        t.segment(f"S1-{a.scale}-RA", f"reference predictors through the action check, validation split (GPU, {len(systems)} "
                  "commands, after AT, AP and RF)")
        for s in systems:
            name = scene_name(s)
            t.add(f"python tools/reference_predictors.py action-check --fit {ref}/reference-fit/{name} --features "
                  f"{feats(name)} --split validation --truth {truth(s)} --probe {probe(s)} --output-dir {ref}/reference/"
                  f"{name}-validation --device cuda:0", ("ENC21",))
        t.segment(f"S1-{a.scale}-RS", "table of the references' relative_shift:swap per scene (CPU); send it to the prereg thread")
        t.add(f"python tools/collapse_stage1.py --references {ref}/reference --output {a.results}/stage1-s{a.scale}-reference-shift",
              ("ENC21",))
        print("\n".join(t.finish()))
        return

    # 每条训练、评测行都要等 2.1 特征。M1 一项已去掉（12-16 17:05 UTC）：动作机制的教师闸门四个 T 都没过（预注册 v3 §3，
    # unified-plan/action-use/stage2/2026-12-16_stage2-teacher-gate-result.md），M1 不进方法，臂的定义不变，run.py 不加 M1 开关。
    # Jerry 如果在那条线程的卡上选另起预注册 v4，要把这一项加回来。
    needs = ("ENC21",)
    if a.stage == "train":
        if "dg" in used_roots and any(s in PAIR_SYSTEMS for s in systems):
            t.comment("A7 (dg) on tubelet=pair scenes: the dg gate was measured on single-frame-copy DW features only; re-run the "
                      "local probe (tools/dg_position_probe.py) on the pair features before these trainings (status 12-16 08:53).")
        fresh_roots = used_roots if reserve is None else []       # 替补运行读原来的标定，不重新标定、不重跑 identity
        if reserve is None:
            t.segment(f"S1-{a.scale}-E0", "planned scenes of every arm in every exam table (CPU, FIRST, before any training): "
                      "<exam root>/<ID|combo|extrap>/expected.json. The Holm families of the exam's absolute verdicts are formed over "
                      "this list, not over the answer sheets that happen to arrive (prereg section 7, note three, item 19). "
                      "Depends on the version and the third scene only; refuses to overwrite a different list")
            t.add(f"python tools/make_stage1_jobs.py --write-expected {exam_root(a.results, a.scale)} --scale {a.scale} "
                  f"--version {a.version}" + (f" --third {a.third}" if a.third else ""), needs)
        if reserve is None:
            t.segment(f"S1-{a.scale}-C", "calibration (GPU): sigma_z and lambda_s (lambda_t = 0, time consistency by structure) for "
                      "the method roots; the current-structure calibration the multi-resolution arm reads (sigma_z)")
        for r in fresh_roots:
            target = r if r in CALIBRATED_ROOTS else "be"
            for s in (systems if r in CALIBRATED_ROOTS else ARMS["A5"].scenes):
                name = scene_name(s)
                t.add(f"python run.py calibrate {ds(name, n)} --updates {updates} {root_flags(a.scale, target)} "
                      f"--features-root {feats(name)} --device cuda:0 --output {root_dir(a.results, a.scale, r)}/calibrate-{target}/{name}",
                      needs)
        if reserve is None:
            t.segment(f"S1-{a.scale}-C2", "check (GPU, one per calibrated root, on the first scene)")
        for r in fresh_roots:
            target = r if r in CALIBRATED_ROOTS else "be"
            name = scene_name(systems[0] if r in CALIBRATED_ROOTS else ARMS["A5"].scenes[0])
            t.add(f"python run.py check {ds(name, n)} --updates {updates} {root_flags(a.scale, target)} "
                  f"--features-root {feats(name)} --device cuda:0 --output {root_dir(a.results, a.scale, r)}/check-{target}", needs)
        if reserve is None and any(arm.name == "A4" for arm in arms):
            t.segment(f"S1-{a.scale}-CA", "add-on calibration of transformer_consistency (GPU, one per scene; after the method "
                      "calibration)")
            for s in systems:
                name = scene_name(s)
                t.add(f"python run.py calibrate-addon {ds(name, n)} --updates {updates} {root_flags(a.scale, 'method')} "
                      f"--features-root {feats(name)} --base-calibration local --device cuda:0 "
                      f"--output {root_dir(a.results, a.scale, 'method')}/calibrate-addon/{name}", (*needs, *ARMS["A4"].pending))
            name = scene_name(systems[0])        # TIERB（PR #84）：补跑标定之后可以排一行 check-addon；和 check 一样只在第一个场景上做
            t.segment(f"S1-{a.scale}-CA2", "check of the add-on calibration (GPU, on the first scene; after CA)")
            t.add(f"python run.py check-addon {ds(name, n)} --updates {updates} {root_flags(a.scale, 'method')} "
                  f"--features-root {feats(name)} --base-calibration local --device cuda:0 "
                  f"--output {root_dir(a.results, a.scale, 'method')}/check-addon", (*needs, *ARMS["A4"].pending))
        jobs = runs()
        refs = [(r, s) for r in fresh_roots for s in systems if r != "mr1" or s in ARMS["A5"].scenes]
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
        t.comment("The relative judgement of the frame table (tools/judge_stage1.py) is in the 'collapse' stage: it reads every "
                  "run's collapse mark (prereg v1.1 section 8.2).")
        print("\n".join(t.finish()))
        return

    if a.stage == "collapse":
        t.comment("Action-path collapse check (prereg v1.1 section 8.2.1), right after each training and before any exam answer "
                  "sheet of that run: tools/action_check.py on the VALIDATION split only (the 400 windows that select the "
                  "checkpoint; the test split is not touched), on the checkpoint the formal evaluation reads. r_col = overall "
                  f"relative_shift:swap; r_col < {COLLAPSE_THRESHOLD:g} = 'action path collapsed'. Every arm is checked, ours "
                  "included; no run may be skipped. Truth and probe files come from the 'reference' stage (before training). "
                  "Not collapsed does not mean the action is used correctly: that is read from the exam only.")
        jobs = runs()
        refs = f"{a.results}/action-check-s{a.scale}/reference"
        scenes = [scene_name(s) for s in systems if any(x == s for _, x, _ in jobs)]
        t.segment(f"S1-{a.scale}-AG", "gate (CPU, FIRST): the reference table of every scene is there and clear (dmdS >= "
                  f"{REFERENCE_FLOOR:g} at both ranks, action-blind references 0). Exit code 1 = STOP: run nothing below and look "
                  "at no run's r_col; hand the reference table to the prereg thread (prereg section 7, notes of 15:35 and 16:03 UTC)")
        t.add(f"python tools/collapse_stage1.py --references {refs} --require-clear " + " ".join(f"--scene {x}" for x in scenes), needs)
        t.segment(f"S1-{a.scale}-AC", f"action check of every run (GPU, {len(jobs)} independent; refuses to overwrite). Run "
                  "the line of a run whose training diverged too: the tool then writes a status file (no selected checkpoint: r_col "
                  "'none', collapse status 'not applicable', prereg section 7 note of 16:31 UTC item 20) which the table below "
                  "counts as settled; a run that merely did not finish is resumed first")
        for arm, s, seed in jobs:
            name = scene_name(s)
            t.add(f"python tools/action_check.py run --job {job(arm, s, seed)} --features {feats(name)} --split validation "
                  f"--truth {truth(s)} --probe {probe(s)} --output {root_dir(a.results, a.scale, arm.root)}/action-check/{name}/"
                  f"seed{seed}/{arm.condition}.json --device cuda:0", (*needs, *arm.pending, "ACTRUN"))
        t.segment(f"S1-{a.scale}-AS", "collapse table and the reserve seeds it calls for (CPU): the '--reserve' list printed "
                  "here (the one of this table's own version) goes back into this generator (stages train, collapse, heldout, "
                  "space, exam), then this segment again. Writes r_col.json and diverged.json (runs whose training diverged: null "
                  "in r_col.json and listed here; they call for no reserve seed) for both judgement tools")
        roots = [root_dir(a.results, a.scale, r) for r in used_roots]
        for version in (("min", "full") if a.version == "full" else ("min",)):
            t.add("python tools/collapse_stage1.py " + " ".join(f"--results {root}" for root in roots)
                  + f" --version {version} --references {refs} --output {a.results}/stage1-s{a.scale}-collapse-{version}", needs)
        # 相对判定（预登记 unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.1，功劳归属写法 A）。
        # 读 AS 写的 r_col.json（考卷相对判分读的是同一个文件）。v1.0 补注 (4)：先跑最小版、后补完整版时两份结论都报，所以完整版
        # 也出一份最小版的判定（只用双井、单摆和最小版的臂）；跑了完整版时三场景那份是主结论，最小版那份加 --supplement
        t.segment(f"S1-{a.scale}-AJ", "relative judgement of the frame table (CPU, after AS and after the reserve runs it asked "
                  "for; reads the same r_col.json as the exam judgement)")
        for version in (("min", "full") if a.version == "full" else ("min",)):
            t.add("python tools/judge_stage1.py " + " ".join(f"--results {root}" for root in roots)
                  + f" --version {version}" + (" --supplement" if version == "min" and a.version == "full" else "")
                  + (f" --third {a.third}" if version == "full" else "")      # 补注六第 29 条 (2)：完整版显式给绑定场景
                  + f" --r-col {a.results}/stage1-s{a.scale}-collapse-{version}/r_col.json"
                  + f" --code {sources_pin(a.results, a.scale)}"              # 补注七第 30 条：代码不一致不出判定
                  + f" --output {a.results}/stage1-s{a.scale}-judgement-{version}", needs)
        print("\n".join(t.finish()))
        return

    if a.stage == "heldout":
        t.comment("Held-out parameter segment ('scenes not seen'): the trained models are evaluated without training on the test "
                  "split of the same scene with prand=extrap (one parameter in its extrapolation range) and prand=combo (a pair of "
                  "parameters in a held-out corner); trajectories are paired with the base test split by index.")
        jobs = [(arm, s, seed, h) for arm, s, seed in runs() if arm.transfer for h in HELDOUT]
        roots = [r for r in used_roots if any(arm.transfer and arm.root == r for arm in arms)]
        refs = [(r, s, h) for r in roots for s in systems for h in HELDOUT] if reserve is None else []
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
        sets = [scene_name(s, v) for s in systems for v in NATIVE] if reserve is None else []
        if sets:
            t.segment("S1-SENC", f"encode the native-resolution test sets (GPU, {len(sets)*a.shards} commands, test split only)")
        for name in sets:
            for i in range(a.shards):
                t.add(f"python tools/encode_v7.py encode {ds(name, n)} --splits test {enc} --output {feats(name)} --device cuda:0 "
                      f"--shard {i}/{a.shards}", ("ENC21",))
        if sets:
            t.segment("S1-SENCF", f"finalize (CPU, {len(sets)} commands)")
        for name in sets:
            t.add(f"python tools/encode_v7.py finalize {ds(name, n)} --splits test --output {feats(name)}", ("ENC21",))
        jobs = [(arm, s, seed, v) for arm, s, seed in runs() for v in NATIVE]
        refs = [(r, s, v) for r in used_roots for s in systems if r != "mr1" or s in ARMS["A5"].scenes for v in NATIVE] \
            if reserve is None else []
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
              "only); then the tier tables and the per-dimension relative comparison. Prereg section 9 (Jerry, 16:34 UTC): every "
              "model answers ALL 200 test trajectories (1800-1999) of each table once; wins, losses and the horizon trend use the "
              "200, the pass lines use the 30 trajectories 1800-1829 that have reference answers. The validation thread's "
              "'true law only' answers on the 200 trajectories of a scene come before any model sheet of that scene is scored.")
    jobs = runs()
    t.segment(f"S1-{a.scale}-XG", "gate (CPU, FIRST): every trained run has its collapse mark (prereg v1.1 section 8.2.1). Exit "
              "code 1 = do not produce any answer sheet below; run the 'collapse' stage for the listed runs first")
    t.add("python tools/collapse_stage1.py " + " ".join(f"--results {root_dir(a.results, a.scale, r)}" for r in used_roots)
          + f" --version {a.version} --require-complete", needs)
    sheets = sum(1+len(HELDOUT)*arm.transfer for arm, _, _ in jobs)
    t.segment(f"S1-{a.scale}-X", f"answer sheets (GPU, {sheets} independent)")
    # One command per (arm, scene, seed, table), tools/exam_answer.py (EXAMANS f879db7a). Table ID = test split of the training
    # dataset; combo / extrap = held-out parameter test sets (prereg section 3: A5 stays out of the held-out segment).
    # The answer file must not exist; a diverged run exits with an error and writes nothing, which must not stop the other lines.
    for arm, s, seed in jobs:
        for split in ("", *(HELDOUT if arm.transfer else ())):
            t.add(*answer_line(arm, s, seed, split, job(arm, s, seed), feats(scene_name(s, split or None)), a.exam_work,
                               exam_root(a.results, a.scale), (*needs, *arm.pending)))
    t.segment(f"S1-{a.scale}-XE", "scoring (CPU)")
    # 占位：等 PEXAM 合入后换成 pexam7_inputs.py（落盘）和 pexam6_judge.py（判分）的真实命令。参数照 PEXAM6 c800215 的入口：
    # --r-col、--diverged、--stopped-early（PEXAM6 b15a014）读塌缩表目录里的三份文件，--frame-judgement 读整帧判定，完整版要 --scenes（绑定场景的基本名）
    collapse = f"{a.results}/stage1-s{a.scale}-collapse-{a.version}"
    t.add(f"EXAM-SCORE --root {exam_root(a.results, a.scale)} --tier {a.scale} --version {a.version} --r-col {collapse}/r_col.json "
          f"--diverged {collapse}/diverged.json --stopped-early {collapse}/stopped_early.json --frame-judgement {a.results}/stage1-s{a.scale}-judgement-{a.version}/stage1_judgement.json"
          + (f" --scenes {' '.join(systems)}" if a.version == "full" else ""), (*needs, "PEXAM", "PRAND-EXAM"))
    print("\n".join(t.finish()))


if __name__ == "__main__":
    main()

"""规模阶梯的唯一主分数（LSCORE，Jerry 2026-12-05 13:50 UTC 卡上定；Codex AUDIT1 #14/#17/#21）。只读，不需要 GPU。

  python tools/summarize_ladder.py --results ../../results-scale-ladder/dyadic-invb-K16c-be-paint-s30m --output <目录>
  （--results 可写几次：几个档位的结果根一起出一张表；数据量对照的 -n8000 结果根同样可以放进来）

主分数（写死，阶梯结果揭开前定；SCALE_LADDER_RUNBOOK.md §1b）：
- 只用测试集上登记的评测行（run.py 写的 evaluation/<条件>/rows），单点（point）、16×16 网格、直接预测 future_jepa_distance；
- 对 T ∈ {1, 2, 4, 8} 个控制周期分别取窗口集合 W_T（登记的 16×16、时长 T 的全部测试窗口；每个窗口权重相同），
  gain_T = 1 − mean_{W_T} d(条件) / mean_{W_T} d(identity)，identity = “不动”（预测 = 起点帧），在同一批窗口、同一份特征上；
- 主分数 = 100 × (gain_1 + gain_2 + gain_4 + gain_8) / 4，单位“点”（百分点）。T = 3、12 和 12×12、8×8 网格、分步滚动都不进主分数。
- 比较：同一结果根、同一场景、同一种子下，“我们 − TF” = 分数(po_jepa_full) − 分数(matched_transformer)；
  |差| < 2.0 点记“分不出”，否则记哪一边高。另报 分数(po_jepa_no_consistency) − 分数(po_jepa_full)（1m 档的无一致性对照），同一规则；
  SPLIT（2026-12-13）：同一结果根里有一致性拆分对照时，另报 分数(po_jepa_time_only) − 分数(po_jepa_full)、
  分数(po_jepa_space_only) − 分数(po_jepa_full)，同一规则；这两对另核训练可比（预登记兼容、冻结缓存、评测查询、窗口 manifest，
  同 summarize_v7.compatibility）和初值相同，核不过或核不了不出差值和胜负，原因写进 problems（SPLIT-fix1，Codex SPLIT1 P2）。
  2.0 点按未四舍五入的值比。
- 定位（AUDIT1 #17）：每档 1 个种子、固定 20000 步，这个分数只用来筛档位（找增益在哪一档停下），不是确认性结论；
  胜负由之后 3 个种子的正式训练定。

准入（任何一项不过，这一格不出分数，原因写进 problems；不拿部分窗口凑分数）：
- 任务完成（job.json、report.json、COMPLETE.json；续训目录 -resume1… 一并找）；不是 equal_step 这类别的任务；
- 任务身份对：job.json 的条件、种子和所在目录一致，registration.json 的条件和每条评测行的条件、种子和任务一致；
  数据集是阶梯的 2000 条（结果根带 -n<条数> 后缀时是那个条数）、步数预算 20000；变体标签和结果根目录名一致；
  所选的完成尝试里没有 FAILED.json（LSCORE-fix1，Codex LSCORE1 F1）；
- 登记的评测查询正好是正式评测的固定查询集（evaluation.build_index 对这个数据集给出的：全部测试轨迹、登记起点、六个时长、
  三种网格和网格对），不是它的子集或别的轨迹（F1）；run.py 写的 query 不带 stratum（它是由时长和网格推出的属性），读入时
  按同一规则补上再比（fill_strata；写了 stratum 但和推出的不同记问题）；
- 评测行完整：行键正好等于登记的查询、没有重复、没有失败行、值全部有限（summarize_small_validation.row_problems）；
- 条件和 identity 登记的评测查询完全相同，每个 W_T 非空；W_T 里每个窗口两边读的是同一份特征（行的 source.actual_manifest_sha256 相同）；
- 主指标每行都在、是有限非负实数，identity 的窗口平均严格大于 0，算出的 gain 和分数有限（F3；不补 epsilon、不跳窗口）；
- identity：每个 (结果根, 场景) 至少一条完成的 identity；有几条（几个种子）时，W_T 上的距离必须逐窗口相等，否则这个场景不出分数。
另核（只报，不挡分数）：同一场景不同结果根的 identity 主分数窗口集合相同、逐窗口距离相等（identity 不依赖档位；不等说明特征或评测
代码变了）。8000 条和 2000 条的特征 manifest 本来就不同（encode_v7.py reuse 重写 manifest），所以跨根只比距离不比 manifest。
只出各结果根的分数和根内比较；数据量对照的 Δ_data = 分数(8000) − 分数(2000) 由读表的人相减（同一表里两行）。
没完成的任务列在 missing（训练还在跑、发散留下 FAILED.json 的都在这里），不算 problems。

多步滚动分数（LROLL，2026-12-13；一致性方法审查 §3.3、§5 第 2 项）：和主分数并排报的并列指标，不替换主分数、不进 2 点筛档规则的
主读法、不改主分数的准入。口径和主分数只差分子换一个已有的评测量：
- 同一批窗口 W_T（测试集、16×16、单点、T ∈ {1, 2, 4, 8}，每个窗口权重 1），同一个分母（identity 的 future_jepa_distance 窗口平均，
  就是主分数的分母）；分子换成条件的 rollout_future_jepa_distance（evaluation.unit_rollout：每步 1 个控制周期、接着自己的预测
  自回归走满 T 步、不看中间真值，主评测本来就算、写在同一条评测行里）；
- rollout_gain_T = 1 − mean_{W_T} d_roll(条件) / mean_{W_T} d(identity)；滚动分数 = 100 × 四个 rollout_gain_T 的平均，单位“点”。
  T = 1 时滚动只走一步、喂原样动作；直接预测喂的是在 T/2 处切开再拼回的动作（point_metrics；LEVAL 的“两种喂法”，AUDIT1 #1）。
  PO-JEPA 按段积分，两者逐位相同；TF 按段出 token，多一个切点，所以 TF 的 rollout_gain_1 和 gain_1 可以差零点几点
  （DW 阶梯回传实测 1m 25.30 对 25.10、3m 36.05 对 35.93），这是喂法差别，不是滚动误差。
- identity 预测 = 起点帧，滚动和直接是同一个预测，所以 identity 的滚动距离按定义等于直接距离；identity 行里有滚动距离时逐窗口
  核对两者相等，不等就这个场景不出滚动分数（说明评测代码变了）。
- 只在主分数已经算出的格子上算（同一套准入）；条件的滚动距离缺失或不是有限非负数时，这一格只缺滚动分数，主分数照出，
  原因写进 rollout_problems（不写进 problems）。比较的两条规则相同（我们 − TF、无一致性 − 我们，|差| < 2.0 点记“分不出”），
  单列，只作描述。

多分辨率对照臂（MRES，2026-12-13；一致性审查 §3.1、§5 第 9 项；docs/segments/MRES.md）：TF 和无一致性对照加一项 8×8 池化真值监督
（run.py --multires-jepa 1），结果根是同档阶梯的根接 -mr1。两种根一起用 --results 给时，另出跨根配对 arm_comparisons（只在有 -mr1 根时
出这个键）：同一场景、同一种子，分数(前项) − 分数(后项)，前后项取自阶梯根（base）或 -mr1 根（arm）：
  阶梯 po_jepa_full − arm matched_transformer、阶梯 po_jepa_full − arm po_jepa_no_consistency、
  arm matched_transformer − 阶梯 matched_transformer、arm po_jepa_no_consistency − 阶梯 po_jepa_no_consistency；
滚动分数同样配一列。两边各用自己根里的 identity 做分母，所以要求两根的 identity 在主分数窗口上逐窗口相等（identity_agree），
同一条件的两份（arm − 阶梯）初始权重 SHA 相同（开关不改初始化）；任何一项不过，这一对不出，原因写进 problems。读法和根内比较同一规则
（|差| < 2.0 点“分不出”），只作描述。这条臂要回答的是 12×12（留出）和滚动上的优势有多少来自“见过 8×8”，12×12 不进主分数，
按网格拆开的配对差看 summarize_v7（--baseline-results）。

输出 <目录>/ladder_score.json 和 LADDER_SCORE.md。退出码 0（汇总不挡后面的命令）；问题数打印在最后一行。
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent/"src"))
import summarize_small_validation as sv  # noqa: E402
from po_jepa import datasets  # noqa: E402   纯 Python（不导入 torch），只用来算正式测试查询集

SCORE_TIMES = (1., 2., 4., 8.)
SCORE_GRID = 16
SCORE_METRIC = "future_jepa_distance"
ROLLOUT_METRIC = "rollout_future_jepa_distance"      # evaluation.point_metrics 在 16×16 单点上写（has_rollout）
LADDER_BUDGET = dict(n=2000, updates=20000)       # 阶梯的数据集条数和步数（make_small_validation_jobs.SCALE_TRAINING，测试核对）
# SCHED（2026-12-20，步数探测）：结果根名末尾写 -u40000 / -u60000 时，这个根的步数预算是那一档（v7.yaml 的更长日程）；不写时仍是 20000。
# 一个根只收一种预算（下面已有的检查），所以不同预算的分数不会混在一起
UPDATES_SUFFIX = re.compile(r"-u(\d+)$")
LONG_UPDATES = (40000, 60000)
# 正式评测矩阵（runtime.evaluation 的 TIMES、TRAIN_TIMES 和 build_index，测试核对两边相同）
EVAL_TIMES = (1., 2., 3., 4., 8., 12.)
EVAL_TRAIN_TIMES = (1., 2., 4., 8.)
TIE_POINTS = 2.0
REFERENCE = "identity"
# SPLIT（2026-12-13）：一致性拆分对照的两个单项消融和无一致性对照同一方向（消融 − full，正数 = 去掉那一项后分数更高）；
# 结果根里没有这两个条件时不出这两行，以前的输出逐字不变
COMPARISONS = (("po_jepa_full", "matched_transformer"), ("po_jepa_no_consistency", "po_jepa_full"),
               ("po_jepa_time_only", "po_jepa_full"), ("po_jepa_space_only", "po_jepa_full"))
# SPLIT-fix1（Codex SPLIT1 P2）：两个单项消融 − full 只差一项 λ，模型、初值、训练查询都该相同，比较前另核训练可比性
# （split_pair_problems）；核不过或核不了只不出这一对的差值和胜负，两条的单模型分数照出。原有两对不变
SPLIT_COMPARISONS = (("po_jepa_time_only", "po_jepa_full"), ("po_jepa_space_only", "po_jepa_full"))
INTERPRETATION = ("screening only: one seed per tier and a fixed number of updates; used to find the tier where the gain stops, "
                  "not a confirmatory result (wins and losses are decided by the 3-seed formal training)")
SCORE_DEFINITION = ("test split, grid 16, direct prediction, future_jepa_distance; for each T in {1, 2, 4, 8} control cycles "
                    "gain_T = 1 - mean_W d(condition) / mean_W d(identity) over the same registered windows W (each window weight 1), "
                    "identity = prediction equals the start frame; score = 100 * mean of the four gain_T, in points; "
                    f"|difference| < {TIE_POINTS} points = not distinguishable")
ROLLOUT_DEFINITION = ("parallel measure, not the main score: same windows W and same denominator as the main score; numerator "
                      "rollout_future_jepa_distance (T steps of one control cycle, each from the model's own prediction, no "
                      "intermediate truth); rollout_gain_T = 1 - mean_W d_roll(condition) / mean_W d(identity); rollout score = "
                      "100 * mean of the four rollout_gain_T; at T = 1 it is one step on the canonical controls (direct prediction feeds "
                      "the controls split at T/2, which only a token model such as TF sees); descriptive only")
RESUME = re.compile(r"-resume\d+$")
DATA_SUFFIX = re.compile(r"-n(\d+)$")
# MRES：多分辨率对照臂的结果根 = 同档阶梯的根接 -mr1（summarize_small_validation.variant_label）；跨根配对（前项, 后项），各是 (条件, 根)
ARM_SUFFIX = re.compile(r"-mr(\d+)$")
ARM_COMPARISONS = ((("po_jepa_full", "base"), ("matched_transformer", "arm")),
                   (("po_jepa_full", "base"), ("po_jepa_no_consistency", "arm")),
                   (("matched_transformer", "arm"), ("matched_transformer", "base")),
                   (("po_jepa_no_consistency", "arm"), ("po_jepa_no_consistency", "base")))


def _fmean(xs):
    return math.fsum(xs)/len(xs)


def _stratum(duration, grid):
    unseen = duration not in EVAL_TRAIN_TIMES
    if grid == 12:
        return "joint_heldout" if unseen else "grid_heldout"
    return "time_heldout" if unseen else "id"


def fill_strata(j) -> list:
    """把读进来的查询键补上 stratum（原地改 j 的 expected_keys 和 rows）。返回问题；空表示一致。

    run.py 写 registration.json 和评测行时 query = dataclasses.asdict(EvaluationQuery)，而 stratum 是由时长和网格推出的属性、
    不是字段，所以真实输出的 query 里没有 stratum，summarize_small_validation._key 读出的键最后一位是 None（95ccb7c 到 477cbcb
    都这样；LSCORE 的测试夹具手写了 stratum，没暴露）。这里按 _stratum（和 EvaluationQuery.stratum 同一规则，测试核对）补上，
    只换标签、不改窗口和数值；已写了 stratum 的键必须和推出的相同，否则记问题；补齐后撞键的评测行记为重复（不静默合并）。"""
    out, wrong = [], set()

    def fill(k):
        kind, tid, start, t, g, s = k
        d = _stratum(t, g)
        if s is not None and s != d:
            wrong.add(k)
        return (kind, tid, start, t, g, d)

    if j["expected_keys"] is not None:
        j["expected_keys"] = [fill(k) for k in j["expected_keys"]]
    rows = {}
    for k, r in j["rows"].items():
        k2 = fill(k)
        if k2 in rows:
            j["duplicate_rows"] += 1; continue
        rows[k2] = r
    j["rows"] = rows
    if wrong:
        out.append(f"{len(wrong)} 个查询写的 stratum 和由时长、网格推出的不同（例 {sorted(wrong, key=str)[0]}）")
    return out


def load(folder):
    """sv.load_job 加 fill_strata。返回 (任务, 问题)。"""
    j = sv.load_job(folder)
    return j, fill_strata(j)


def formal_keys(dataset_tag) -> set:
    """数据集 <场景>-<条数> 的正式评测查询键（和 evaluation.build_index 相同的集合，键格式同 summarize_small_validation._key）。"""
    scene, _, count = dataset_tag.rpartition("-")
    spec = datasets.DatasetSpec(scene, int(count))
    single = [(t, g, "point") for t in EVAL_TIMES for g in (16, 8, 12) if g != 8 or t in EVAL_TRAIN_TIMES]
    pairs = [(t, g, "pair") for t in EVAL_TIMES for g in (8, 12)]
    return {(kind, tid, start, float(t), g, _stratum(t, g)) for tid in spec.split_range("test")
            for start in datasets.test_start_ticks(tid, spec) for t, g, kind in single+pairs}


def identity_problems(j, condition, seed) -> list:
    """registration.json 的条件、每条评测行的条件和种子和任务一致（F1）。"""
    out = []
    folder = Path(j["folder"])
    try:
        reg = json.loads((folder/"evaluation"/condition/"registration.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        reg = {}
    if reg.get("condition") != condition:
        out.append(f"registration.json 的条件 {reg.get('condition')} 不是 {condition}")
    wrong = [k for k, r in j["rows"].items() if r.get("condition") != condition or r.get("seed") != seed]
    if wrong:
        out.append(f"{len(wrong)} 条评测行的条件或种子和任务不同")
    if any(True for _ in folder.rglob("FAILED.json")):
        out.append("所选的完成尝试里有 FAILED.json（完成和失败记录冲突）")
    return out


def _valid_distance(x) -> bool:
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def score_keys(job) -> dict:
    """T -> 登记的 16×16、时长 T 的单点查询键（排好序）。"""
    keys = job["expected_keys"] or []
    return {t: sorted(k for k in keys if k[0] == "point" and k[4] == SCORE_GRID and k[3] == t) for t in SCORE_TIMES}


def _manifest(row):
    return (row.get("source") or {}).get("actual_manifest_sha256")


def gain_problems(job, identity) -> list:
    """条件和 identity 能不能逐窗口配上：登记相同、每个 W_T 非空、两边同一份特征。空表示能算。"""
    out = []
    if set(job["expected_keys"] or ()) != set(identity["expected_keys"] or ()):
        out.append("和 identity 登记的评测查询不同")
        return out
    for t, keys in score_keys(job).items():
        if not keys:
            out.append(f"T={t:g} 没有登记的 16×16 测试窗口"); continue
        differ = [k for k in keys if _manifest(job["rows"][k]) is None or _manifest(job["rows"][k]) != _manifest(identity["rows"][k])]
        if differ:
            out.append(f"T={t:g} 有 {len(differ)} 个窗口和 identity 读的不是同一份特征（source.actual_manifest_sha256）")
        # F3：主指标在、有限、非负；identity 的平均严格大于 0（不补 epsilon、不跳窗口）
        for name, x in (("条件", job), ("identity", identity)):
            bad = [k for k in keys if not _valid_distance(x["rows"][k]["values"].get(SCORE_METRIC))]
            if bad:
                out.append(f"T={t:g} 有 {len(bad)} 个窗口{name}的 {SCORE_METRIC} 缺失或不是有限非负数")
        if not any("缺失或不是" in o for o in out) and not _fmean([identity["rows"][k]["values"][SCORE_METRIC] for k in keys]) > 0:
            out.append(f"T={t:g} identity 的平均距离不大于 0，增益没有定义")
    return out


def gains(job, identity) -> dict:
    """{T: dict(gain, model_mean, identity_mean, windows)}；调用前 gain_problems 必须为空。"""
    out = {}
    for t, keys in score_keys(job).items():
        a = _fmean([job["rows"][k]["values"][SCORE_METRIC] for k in keys])
        b = _fmean([identity["rows"][k]["values"][SCORE_METRIC] for k in keys])
        out[f"{t:g}"] = dict(gain=1-a/b, model_mean=a, identity_mean=b, windows=len(keys))
    return out


def identity_rollout_problems(identity) -> list:
    """identity 的滚动距离（有的话）逐窗口等于直接距离（预测都是起点帧）。空表示一致。"""
    out = []
    for t, keys in score_keys(identity).items():
        differ = [k for k in keys if ROLLOUT_METRIC in identity["rows"][k]["values"]
                  and identity["rows"][k]["values"][ROLLOUT_METRIC] != identity["rows"][k]["values"].get(SCORE_METRIC)]
        if differ:
            out.append(f"T={t:g} 有 {len(differ)} 个窗口 identity 的 {ROLLOUT_METRIC} 和 {SCORE_METRIC} 不同（identity 两者应逐位相同）")
    return out


def rollout_problems(job) -> list:
    """条件的滚动距离在 W_T 每个窗口都在、是有限非负数。调用前 gain_problems 必须为空。空表示能算。"""
    out = []
    for t, keys in score_keys(job).items():
        bad = [k for k in keys if not _valid_distance(job["rows"][k]["values"].get(ROLLOUT_METRIC))]
        if bad:
            out.append(f"T={t:g} 有 {len(bad)} 个窗口的 {ROLLOUT_METRIC} 缺失或不是有限非负数")
    return out


def rollout_gains(job, identity) -> dict:
    """{T: dict(gain, model_mean, identity_mean, windows)}，分母和 gains() 相同（identity 的直接距离）；调用前 rollout_problems 必须为空。"""
    out = {}
    for t, keys in score_keys(job).items():
        a = _fmean([job["rows"][k]["values"][ROLLOUT_METRIC] for k in keys])
        b = _fmean([identity["rows"][k]["values"][SCORE_METRIC] for k in keys])
        out[f"{t:g}"] = dict(gain=1-a/b, model_mean=a, identity_mean=b, windows=len(keys))
    return out


def score(per_time) -> float:
    return 100*_fmean([per_time[f"{t:g}"]["gain"] for t in SCORE_TIMES])


def call(difference, a, b) -> str:
    if abs(difference) < TIE_POINTS:
        return "not distinguishable"
    return f"{a} higher" if difference > 0 else f"{b} higher"


def identity_agree(a, b) -> list:
    """两份 identity 的主分数窗口：键集合不同时，多出或缺少的键都算不等（F5）；相同时逐窗口比较距离。返回不等的键。"""
    ka, kb = set().union(*score_keys(a).values()), set().union(*score_keys(b).values())
    if ka != kb or not ka:
        return sorted(ka ^ kb) or ["no score windows"]
    return sorted(k for k in ka if a["rows"][k]["values"].get(SCORE_METRIC) != b["rows"][k]["values"].get(SCORE_METRIC))


def main_row_problems(j) -> list:
    """sv.row_problems，但不看滚动距离的数值（LROLL-fix1，Codex LROLL1 P1）：滚动距离是 NaN、±Inf 时只缺滚动分数
    （rollout_problems / identity_rollout_problems 会报），不连累主分数。其他指标、行完整性照旧；不改共享的 sv.row_problems。"""
    view = dict(j, rows={k: dict(r, values={m: v for m, v in r["values"].items() if m != ROLLOUT_METRIC})
                         if isinstance(r.get("values"), dict) else r for k, r in j["rows"].items()})
    return sv.row_problems(view)


def split_pair_problems(a, b, *, allowed_variant_keys=(), check_init=True) -> list:
    """单项消融 a 和 po_jepa_full b 能不能配对出胜负（SPLIT-fix1，Codex SPLIT1 P2）。空表示能。
    训练可比：两边都有预登记摘要，且 summarize_v7.compatibility 判 same_registration 或 compatible（跨版本只许源码摘要、
    交付清单摘要不同；另核冻结缓存身份、评测查询列表、完整窗口集合、逐窗口历史 manifest）；
    初值：两边都有 initial_model_sha256 且相同（08 §1.3，summarize_v7.INITIAL_SAME_AS）。"""
    import summarize_v7 as v7                       # 只在有单项消融时才用到；纯 Python，不导入 torch
    out = []
    if any(not j["report"].get("registration_sha256") for j in (a, b)):
        out.append("缺预登记摘要 registration_sha256，训练可比性核不了")
    else:
        compat = v7.compatibility(a, b, allowed_variant_keys)
        if compat["status"] not in v7.COMPARABLE:
            out.append(f"训练不可比（summarize_v7.compatibility 判 {compat['status']}：{'；'.join(compat['reasons'])}）")
    if not check_init:      # MRES 跨根配对里不同条件的一对（full − 臂）：初值本来就不同，只核训练可比
        return out
    ia, ib = (j["report"].get("initial_model_sha256") for j in (a, b))
    if not ia or not ib:
        out.append("缺初值摘要 initial_model_sha256，初值核不了")
    elif ia != ib:
        out.append(f"初值和 {b['job']['condition']} 不同（08 §1.3）")
    return out


def parse_root_label(label) -> dict:
    """SCHED-fix1（Codex SCHED1 P2）：结果根名 = <变体>[-n<条数>][-u<步数>]（-n 在 -u 前面），只在这里解析一次，
    root_summary 和跨根配对都用它。变体末尾可以是 -mr<k>（多分辨率对照臂，arm / base_variant）。
    -u 后面不是 LONG_UPDATES 之一（包括显式 -u20000）时 problem 不为 None，整个根不出分数。"""
    u = UPDATES_SUFFIX.search(label)
    updates = int(u.group(1)) if u else LADDER_BUDGET["updates"]
    problem = (f"{label}：结果根名的步数后缀 -u{updates} 不是 {', '.join(f'-u{x}' for x in LONG_UPDATES)} 之一，整个结果根不出分数"
               if u and updates not in LONG_UPDATES else None)
    data_label = label[:u.start()] if u else label
    d = DATA_SUFFIX.search(data_label)
    variant = data_label[:d.start()] if d else data_label
    arm = ARM_SUFFIX.search(variant)
    return dict(variant=variant, data_suffix=d.group(1) if d else None, n=int(d.group(1)) if d else LADDER_BUDGET["n"],
                updates=updates, arm=arm.group(0) if arm else None, base_variant=variant[:arm.start()] if arm else None,
                problem=problem)


def _conditions(seed_dir):
    """seed 目录下的条件目录名（续训目录 -resume<k> 归到原名下）。"""
    return sorted({RESUME.sub("", p.name) for p in Path(seed_dir).iterdir() if p.is_dir()})


def root_summary(root, problems, missing, roll_problems=None) -> dict:
    """一个结果根（一个档位，或它的 -n<条数> 数据量对照）。roll_problems 收只影响滚动分数的问题。"""
    roll_problems = [] if roll_problems is None else roll_problems
    root = Path(root)
    label = root.name
    if not root.is_dir():
        problems.append(f"{label}：结果根 {root} 不存在")
        return dict(root=str(root), label=label, scenes={})
    parsed = parse_root_label(label)
    if parsed["problem"]:
        problems.append(parsed["problem"])
        return dict(root=str(root), label=label, scenes={})
    expected_updates, expected_variant = parsed["updates"], parsed["variant"]
    loaded, identity_dataset = {}, None
    seed_name = re.compile(r"seed\d+")
    for scene_dir in sorted(p for p in root.iterdir() if p.is_dir() and any(q.is_dir() and seed_name.fullmatch(q.name) for q in p.iterdir())):
        for seed_dir in sorted(p for p in scene_dir.iterdir() if p.is_dir() and seed_name.fullmatch(p.name)):
            for c in _conditions(seed_dir):
                path = seed_dir/c
                folder = sv.finished_attempt(path)
                where = dict(root=label, scene=scene_dir.name, seed=int(seed_dir.name[4:]), condition=c)
                if folder is None:
                    failed = any(any(p.rglob("FAILED.json")) for p in [path, *Path(seed_dir).glob(f"{c}-resume*")] if p.exists())
                    missing.append(dict(where, reason="failed (FAILED.json)" if failed else "not finished"))
                    continue
                j, bad = load(folder)
                bad += main_row_problems(j)
                job = j["job"]
                if job.get("kind"):
                    bad.append(f"是 {job['kind']} 任务，不是阶梯的训练 + 评测")
                if job.get("condition") != c:
                    bad.append(f"job.json 的条件 {job.get('condition')} 和目录名 {c} 不同")
                if job.get("seed") != where["seed"]:
                    bad.append(f"job.json 的种子 {job.get('seed')} 和目录名 {seed_dir.name} 不同")
                if job.get("dataset", "").rpartition("-")[0] != scene_dir.name:
                    bad.append(f"job.json 的数据集 {job.get('dataset')} 不是场景 {scene_dir.name}")
                if sv.variant_label(sv.variant_of(job)) != expected_variant:
                    bad.append(f"变体 {sv.variant_label(sv.variant_of(job))} 和结果根 {label} 不符")
                n = parsed["n"]
                if job.get("dataset") != f"{scene_dir.name}-{n}":
                    bad.append(f"数据集 {job.get('dataset')} 不是阶梯的 {scene_dir.name}-{n}")
                if job.get("updates") != expected_updates:
                    bad.append(f"步数预算 {job.get('updates')} 不是这个结果根的 {expected_updates}")
                if not bad:
                    bad += identity_problems(j, c, where["seed"])
                    try:
                        formal = formal_keys(job["dataset"])
                    except ValueError as error:
                        bad.append(f"数据集 {job['dataset']} 没有正式测试查询集：{error}")
                    else:
                        if set(j["expected_keys"] or ()) != formal:
                            bad.append(f"登记的评测查询不是正式评测的固定查询集（登记 {len(set(j['expected_keys'] or ()))}，"
                                       f"正式 {len(formal)}，不在正式集里的 {len(set(j['expected_keys'] or ()) - formal)}）")
                if bad:
                    problems.append(f"{label}/{scene_dir.name}/{seed_dir.name}/{c}（{folder}）不进主分数：{'；'.join(bad)}")
                    continue
                loaded[(scene_dir.name, where["seed"], c)] = j
    budgets = {(j["job"]["dataset"].rpartition("-")[2], j["job"]["updates"]) for j in loaded.values()}
    if len(budgets) > 1:
        problems.append(f"{label}：同一结果根里数据集条数或步数预算不止一种 {sorted(budgets)}，整个结果根不出分数")
        return dict(root=str(root), label=label, scenes={})
    suffix = parsed["data_suffix"]
    if suffix and budgets and next(iter(budgets))[0] != suffix:
        problems.append(f"{label}：结果根名写的是 {suffix} 条，任务的数据集是 {next(iter(budgets))[0]} 条，整个结果根不出分数")
        return dict(root=str(root), label=label, scenes={})
    scenes = {}
    for scene in sorted({k[0] for k in loaded}):
        refs = {seed: j for (s, seed, c), j in loaded.items() if s == scene and c == REFERENCE}
        entry = dict(identity_seeds=sorted(refs), cells={}, comparisons=[])
        scenes[scene] = entry
        if not refs:
            problems.append(f"{label}/{scene}：没有完成的 identity，这个场景不出分数")
            continue
        seeds = sorted(refs)
        identity = refs[seeds[0]]
        unequal = [s for s in seeds[1:] if set(refs[s]["expected_keys"]) != set(identity["expected_keys"]) or identity_agree(identity, refs[s])]
        if unequal:
            problems.append(f"{label}/{scene}：几个种子的 identity 在主分数窗口上不相等（种子 {seeds[0]} 对 {unequal}），这个场景不出分数")
            continue
        entry["identity"] = dict(folder=identity["folder"], seed=seeds[0])
        # 每个 identity 种子都核（LROLL-fix1，Codex LROLL1 P2）；任一不等只禁这个场景的滚动分数
        id_roll = [f"identity 种子 {seed}：{x}" for seed in seeds for x in identity_rollout_problems(refs[seed])]
        if id_roll:
            roll_problems.append(f"{label}/{scene}：这个场景不出滚动分数：{'；'.join(id_roll)}")
        for (s, seed, c), j in sorted(loaded.items()):
            if s != scene or c == REFERENCE:
                continue
            bad = gain_problems(j, identity)
            if bad:
                problems.append(f"{label}/{scene}/seed{seed}/{c} 不进主分数：{'；'.join(bad)}")
                continue
            per_time = gains(j, identity)
            if not all(math.isfinite(v["gain"]) for v in per_time.values()) or not math.isfinite(score(per_time)):
                problems.append(f"{label}/{scene}/seed{seed}/{c} 不进主分数：增益或分数不是有限数"); continue
            entry["cells"].setdefault(str(seed), {})[c] = cell = dict(
                score=score(per_time), gain_by_duration=per_time, folder=j["folder"],
                completed_updates=(j["report"].get("training") or {}).get("completed_updates"))
            if id_roll:
                continue
            bad = rollout_problems(j)
            if bad:
                roll_problems.append(f"{label}/{scene}/seed{seed}/{c} 不出滚动分数（主分数照出）：{'；'.join(bad)}")
                continue
            rolled = rollout_gains(j, identity)
            if not all(math.isfinite(v["gain"]) for v in rolled.values()) or not math.isfinite(score(rolled)):
                roll_problems.append(f"{label}/{scene}/seed{seed}/{c} 不出滚动分数（主分数照出）：滚动增益或分数不是有限数"); continue
            cell.update(rollout_score=score(rolled), rollout_gain_by_duration=rolled)
        for seed, cells in entry["cells"].items():
            for a, b in COMPARISONS:
                if a in cells and b in cells:
                    if (a, b) in SPLIT_COMPARISONS:
                        bad = split_pair_problems(loaded[(scene, int(seed), a)], loaded[(scene, int(seed), b)])
                        if bad:
                            problems.append(f"{label}/{scene}/seed{seed}：{a} − {b} 不出差值和胜负（两条的单模型分数照出）：{'；'.join(bad)}")
                            continue
                    d = cells[a]["score"]-cells[b]["score"]
                    by_t = {t: 100*(cells[a]["gain_by_duration"][t]["gain"]-cells[b]["gain_by_duration"][t]["gain"])
                            for t in cells[a]["gain_by_duration"]}
                    x = dict(seed=int(seed), a=a, b=b, difference=d, call=call(d, a, b), difference_by_duration=by_t)
                    if "rollout_score" in cells[a] and "rollout_score" in cells[b]:
                        rd = cells[a]["rollout_score"]-cells[b]["rollout_score"]
                        x.update(rollout_difference=rd, rollout_call=call(rd, a, b), rollout_difference_by_duration={
                            t: 100*(cells[a]["rollout_gain_by_duration"][t]["gain"]-cells[b]["rollout_gain_by_duration"][t]["gain"])
                            for t in cells[a]["rollout_gain_by_duration"]})
                    entry["comparisons"].append(x)
    return dict(root=str(root), label=label, dataset_size=next(iter(budgets))[0] if budgets else None,
                updates=next(iter(budgets))[1] if budgets else None, scenes=scenes, _identity={s: e.get("identity") for s, e in scenes.items()})


def summarize(roots) -> dict:
    problems, missing, results, roll_problems = [], [], [], []
    for r in roots:
        results.append(root_summary(r, problems, missing, roll_problems))
    # 另核：同一场景不同结果根的 identity 逐窗口相等（只报）
    checks = []
    by_scene = {}
    identities = [(res, res.pop("_identity", None) or {}) for res in results]   # MRES：跨根配对也要用，先取出来
    for res, refs in identities:
        for scene, ref in refs.items():
            if ref:
                by_scene.setdefault(scene, []).append((res["label"], ref["folder"]))
    for scene, refs in by_scene.items():
        if len(refs) < 2:
            continue
        first = load(refs[0][1])[0]
        for label, folder in refs[1:]:
            other = load(folder)[0]
            differ = identity_agree(first, other)
            checks.append(dict(scene=scene, a=refs[0][0], b=label, equal=not differ, differing_windows=len(differ)))
            if differ:
                problems.append(f"{scene}：{refs[0][0]} 和 {label} 的 identity 有 {len(differ)} 个主分数窗口不同（窗口集合或距离）"
                                "（identity 不依赖档位，应逐窗口相同；查特征和评测代码）")
    out = dict(stage="ladder-score", definition=SCORE_DEFINITION, interpretation=INTERPRETATION, tie_points=TIE_POINTS,
               score_times=list(SCORE_TIMES), grid=SCORE_GRID, results=results, identity_checks=checks,
               problems=problems, missing=missing, rollout_definition=ROLLOUT_DEFINITION, rollout_problems=roll_problems)
    if any(parse_root_label(res["label"])["arm"] for res in results):   # MRES：只在有 -mr1 根时出这个键（阶梯原来的输出逐键不变）
        out["arm_comparisons"] = arm_comparisons(identities, problems)
    return out


def arm_comparisons(identities, problems) -> list:
    """MRES：-mr1 根和同档阶梯根之间的配对（ARM_COMPARISONS）。identities = [(结果根的汇总, {场景: identity 的 folder/seed})]。"""
    # SCHED-fix1（Codex SCHED1 P2）：臂和阶梯根按解析后的变体配对，且只配同一数据量、同一步数预算的根（-u 后缀不再挡住 -mr1）
    parsed = [(parse_root_label(res["label"]), res, refs) for res, refs in identities]
    out = []
    for p, res, refs in parsed:
        if not p["arm"] or p["problem"]:
            continue      # 不是臂；或根名后缀不合法（已在 problems 里）
        bases = [(r, rr) for q, r, rr in parsed if not q["problem"] and q["variant"] == p["base_variant"]
                 and (q["n"], q["updates"]) == (p["n"], p["updates"])]
        if len(bases) != 1:
            why = (f"找不到同档阶梯的结果根 {p['base_variant']}（同 {p['n']} 条、同 {p['updates']} 步；两个根要一起用 --results 给）"
                   if not bases else f"同档、同条数、同步数的阶梯结果根不止一个 {[r['label'] for r, _ in bases]}")
            problems.append(f"{res['label']}：多分辨率对照臂{why}，不出跨根配对")
            continue
        (base, base_refs), base_label = bases[0], bases[0][0]["label"]
        for scene in sorted(set(res["scenes"]) & set(base["scenes"])):
            if not refs.get(scene) or not base_refs.get(scene):
                continue      # 没有 identity 的场景已在 problems 里
            differ = identity_agree(load(refs[scene]["folder"])[0], load(base_refs[scene]["folder"])[0])
            if differ:
                problems.append(f"{res['label']}/{scene}：和 {base_label} 的 identity 有 {len(differ)} 个主分数窗口不同，不出跨根配对")
                continue
            arm_cells, base_cells = res["scenes"][scene]["cells"], base["scenes"][scene]["cells"]
            for seed in sorted(set(arm_cells) & set(base_cells), key=int):
                cells = dict(arm=arm_cells[seed], base=base_cells[seed])
                for (ca, ra), (cb, rb) in ARM_COMPARISONS:
                    name = lambda c, r: c+p["arm"] if r == "arm" else c
                    if ca not in cells[ra] or cb not in cells[rb]:
                        arm_side = (ca, ra) if ra == "arm" else (cb, rb)
                        if arm_side[0] in cells["arm"]:     # 臂有、对面没有：报缺，不悄悄少一对（例如 3m 阶梯没有无一致性对照）
                            gone = [name(c, r) for c, r in ((ca, ra), (cb, rb)) if c not in cells[r]]
                            problems.append(f"{res['label']}/{scene}/seed{seed}：缺 {'、'.join(gone)}，{name(ca, ra)} − {name(cb, rb)} 不出")
                        continue
                    x, y = cells[ra][ca], cells[rb][cb]
                    # Codex MRES1 P2-2：和 SPLIT 同一套核对：训练预登记只许 multires_jepa 这一个变体键不同（另核冻结缓存、
                    # 查询列表、窗口集合和逐窗口 manifest）；同一条件另要两边初值摘要都有且相同
                    bad = split_pair_problems(load(Path(x["folder"]))[0], load(Path(y["folder"]))[0],
                                              allowed_variant_keys=("multires_jepa",), check_init=ca == cb)
                    if bad:
                        problems.append(f"{res['label']}/{scene}/seed{seed}：{name(ca, ra)} − {name(cb, rb)} 不出差值和胜负"
                                        f"（两条的单模型分数照出）：{'；'.join(bad)}")
                        continue
                    d = x["score"]-y["score"]
                    rec = dict(scene=scene, seed=int(seed), base_root=base_label, arm_root=res["label"], a=name(ca, ra), b=name(cb, rb),
                               difference=d, call=call(d, name(ca, ra), name(cb, rb)),
                               difference_by_duration={t: 100*(x["gain_by_duration"][t]["gain"]-y["gain_by_duration"][t]["gain"])
                                                       for t in x["gain_by_duration"]})
                    if "rollout_score" in x and "rollout_score" in y:
                        rd = x["rollout_score"]-y["rollout_score"]
                        rec.update(rollout_difference=rd, rollout_call=call(rd, name(ca, ra), name(cb, rb)), rollout_difference_by_duration={
                            t: 100*(x["rollout_gain_by_duration"][t]["gain"]-y["rollout_gain_by_duration"][t]["gain"])
                            for t in x["rollout_gain_by_duration"]})
                    out.append(rec)
    return out


def _f(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def markdown(summary) -> str:
    lines = ["# 规模阶梯主分数（LSCORE）", "",
             "主分数：测试集、16×16、直接预测；T = 1、2、4、8 各算 gain_T = 1 − 平均距离(条件) / 平均距离(identity = 不动，预测 = 起点帧)"
             "（同一批登记窗口、每个窗口权重相同），四个 gain_T 的算术平均 × 100，单位“点”。"
             f"差的绝对值 < {TIE_POINTS} 点记“分不出”。",
             "", "**只用来筛档位**：每档 1 个种子、固定步数，不是确认性结论；胜负由 3 个种子的正式训练定。", "",
             "多步滚动分数（并列指标，不替换主分数）：同一批窗口、同一个 identity 分母，分子换成每步 1 个控制周期、接着自己的预测"
             "走满 T 步（不看中间真值）的距离 rollout_future_jepa_distance。T = 1 时只走一步：PO-JEPA 和直接预测相同，TF 因为直接预测"
             "喂的是 T/2 处切开的动作，可差零点几点。只作描述。", ""]
    if summary["problems"]:
        lines += ["## 问题（这些格不出分数）", ""] + [f"- {p}" for p in summary["problems"]] + [""]
    if summary.get("rollout_problems"):
        lines += ["## 只影响滚动分数的问题（主分数照出）", ""] + [f"- {p}" for p in summary["rollout_problems"]] + [""]
    for res in summary["results"]:
        lines += [f"## {res['label']}", ""]
        if res.get("dataset_size"):
            lines += [f"数据集 {res['dataset_size']} 条，步数预算 {res['updates']}。", ""]
        for scene, e in res["scenes"].items():
            lines += [f"### {scene}", ""]
            if not e.get("identity"):
                lines += ["没有可用的 identity，不出分数。", ""]; continue
            lines += [f"identity：种子 {e['identity']['seed']}（{e['identity']['folder']}）", "",
                      "| 种子 | 条件 | 主分数（点） | gain T=1 | T=2 | T=4 | T=8 | 多步滚动分数（点） | 窗口数/时长 | 实际步数 |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for seed, cells in sorted(e["cells"].items()):
                for c, x in cells.items():
                    g = x["gain_by_duration"]
                    lines.append(f"| {seed} | {c} | {_f(x['score'])} | " + " | ".join(_f(100*g[f'{t:g}']['gain']) for t in SCORE_TIMES)
                                 + f" | {_f(x.get('rollout_score'))} | {g['1']['windows']} | {x['completed_updates']} |")
            rolled = [(seed, c, x) for seed, cells in sorted(e["cells"].items()) for c, x in cells.items() if "rollout_score" in x]
            if rolled:
                lines += ["", "多步滚动（并列指标）：", "", "| 种子 | 条件 | 滚动分数（点） | 滚动 gain T=1 | T=2 | T=4 | T=8 | 主分数（点） |",
                          "|---|---|---|---|---|---|---|---|"]
                for seed, c, x in rolled:
                    r = x["rollout_gain_by_duration"]
                    lines.append(f"| {seed} | {c} | {_f(x['rollout_score'])} | " + " | ".join(_f(100*r[f'{t:g}']['gain']) for t in SCORE_TIMES)
                                 + f" | {_f(x['score'])} |")
            if e["comparisons"]:
                lines += ["", "| 种子 | 比较 | 差（点） | T=1 | T=2 | T=4 | T=8 | 读法 |", "|---|---|---|---|---|---|---|---|"]
                for x in e["comparisons"]:
                    lines.append(f"| {x['seed']} | {x['a']} − {x['b']} | {_f(x['difference'])} | "
                                 + " | ".join(_f(x['difference_by_duration'][f'{t:g}']) for t in SCORE_TIMES) + f" | {x['call']} |")
                roll = [x for x in e["comparisons"] if "rollout_difference" in x]
                if roll:
                    lines += ["", "| 种子 | 多步滚动比较 | 差（点） | T=1 | T=2 | T=4 | T=8 | 读法（只作描述） |", "|---|---|---|---|---|---|---|---|"]
                    for x in roll:
                        lines.append(f"| {x['seed']} | {x['a']} − {x['b']} | {_f(x['rollout_difference'])} | "
                                     + " | ".join(_f(x['rollout_difference_by_duration'][f'{t:g}']) for t in SCORE_TIMES)
                                     + f" | {x['rollout_call']} |")
            lines.append("")
    if summary["identity_checks"]:
        lines += ["## identity 跨结果根核对（只报）", "", "| 场景 | A | B | 逐窗口相同 |", "|---|---|---|---|"]
        for x in summary["identity_checks"]:
            same = "是" if x["equal"] else f"否（{x['differing_windows']} 个窗口不同）"
            lines.append(f"| {x['scene']} | {x['a']} | {x['b']} | {same} |")
        lines.append("")
    arms = summary.get("arm_comparisons")
    if arms:
        lines += ["## 多分辨率对照臂的跨根配对（MRES，只作描述）", "",
                  "前后项后面带 -mr1 的取自多分辨率对照臂的结果根（TF、无一致性对照加 8×8 池化真值监督），不带的取自同档阶梯的结果根；"
                  "两根的 identity 逐窗口相同。12×12（留出网格）的拆开配对看 summarize_v7 --baseline-results。", "",
                  "| 场景 | 种子 | 比较 | 主分数差（点） | T=1 | T=2 | T=4 | T=8 | 读法 | 滚动分数差（点） | 读法 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in arms:
            lines.append(f"| {x['scene']} | {x['seed']} | {x['a']} − {x['b']} | {_f(x['difference'])} | "
                         + " | ".join(_f(x['difference_by_duration'][f'{t:g}']) for t in SCORE_TIMES)
                         + f" | {x['call']} | {_f(x.get('rollout_difference'))} | {x.get('rollout_call', '—')} |")
        lines.append("")
    if summary["missing"]:
        lines += ["## 还没完成的任务（不进分数）", ""] + [f"- {m['root']}/{m['scene']}/seed{m['seed']}/{m['condition']}：{m['reason']}"
                                                  for m in summary["missing"]] + [""]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, action="append", required=True, help="一个结果根（一个档位）；可写几次")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if len(set(map(str, a.results))) != len(a.results):
        p.error("--results 有重复")
    summary = summarize(a.results)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/"ladder_score.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.output/"LADDER_SCORE.md").write_text(markdown(summary), encoding="utf-8")
    print(f"ladder score: {len(summary['problems'])} problems, {len(summary['rollout_problems'])} rollout-only problems, "
          f"{len(summary['missing'])} not finished -> {a.output/'LADDER_SCORE.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""v7 汇总：把各自独立提交的任务（系统 × 种子 × 条件）合成一张总表、配对比较和收敛图。

用法：
  python tools/summarize_v7.py --results ../results-v7 --output ../results-v7/summary
--results 下任意层级里每个含 job.json + COMPLETE.json 的目录都算一个完成的任务（run.py 的输出是 <dir>/run/job/）。
只读，不需要 GPU。缺的任务会列在 SUMMARY.md 的“缺失任务”里，不会中止。

核对项（不通过就在报告里标红，不静默合并）：
- 同一 (数据集, 种子) 下所有条件的预登记（源码、配置、查询序列）SHA 必须一致；
- po_jepa_full 与 po_jepa_no_consistency 的初始权重 SHA 必须一致（唯一差别是一致性项）。
- S26a：补跑条件的初始权重按 08 §1.3 核（time_only、space_only、fixed_fourier、rollout_sup 等于 po_jepa_full，transformer_consistency 等于 matched_transformer）。

v7.1 起另外报：按网格（16/12/8）拆开的未来误差和配对差（主表的“未来误差”仍是全部单点的平均，与以前同口径）、
16×16 上每步 1 周期的多步滚动误差（与同一批窗口的直接预测并列）、各条件实际训练步数和是否早停。

MRES（2026-12-13，多分辨率对照臂，docs/segments/MRES.md）：变体带 multires_jepa 的任务（TF、无一致性对照加 8×8 池化真值监督，
分组标签接 ~mr1）自成一组，组内不出 full − 对照（组里没有 full）；另出跨组配对 multires_arm：和“去掉 multires_jepa 的同一变体”那组
（同档阶梯；它的结果根用 --baseline-results 给，可写几次，那些任务只用来配对、不进主表；也可以和臂放在同一个 --results 下）逐窗口配对：
  阶梯 po_jepa_full − 臂 matched_transformer~mr1、阶梯 po_jepa_full − 臂 po_jepa_no_consistency~mr1、
  臂 matched_transformer~mr1 − 阶梯 matched_transformer、臂 po_jepa_no_consistency~mr1 − 阶梯 po_jepa_no_consistency；
和主表配对同一套（paired、按网格 16/12/8、16×16 滚动、窗口完整性）；兼容性核对（compatibility）只放行预登记里变体的 multires_jepa
这一个键不同，同一条件的一对另要初始权重 SHA 相同。只在有臂的任务时出 multires_arm 这个键（以前的输出逐键不变）。
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from po_jepa.runtime import plots  # noqa: E402

V7_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer", "identity", "vjepa2_ac_small", "vjepa2_ac")
# S26a：v8 任务表 --stage addon 的补跑条件（N1 基线、N2 消融），和 po_jepa.runtime.addon.conditions.ADDON_CONDITIONS 相同（测试核对）。
# 它们和 v7 条件进同一张表。缺失怎么算（S27a 审核后）：--addon-conditions 写了时，每个 (数据集, 步数, 种子) 都要有 v7 条件加这些
# 补跑条件（任务生成器 make_v8_jobs.py --stage addon 的 AE 行会传本次排的补跑条件）；没写时，只在某组里出现过补跑条件才核，
# 要求的是结果里任何一组出现过的补跑条件（不再要求 6 个全有：只排一部分补跑条件时其余的不算缺失）。
ADDON_CONDITIONS = ("po_jepa_time_only", "po_jepa_space_only", "transformer_consistency", "fixed_fourier", "koopman",
                    "po_jepa_rollout_sup")   # 08 §6：有真值两段滚动的对照（2026-11-12 加）
# 2026-11-25：DINO-WM、JEPA-WM 参数匹配基线（和 po_jepa.ac_baseline.WM_CONDITIONS 相同，测试核对）。v8 任务表默认排，
# 但 v7、小规模验证的结果里没有：只在结果里出现过时才按组核缺失（同补跑条件没写 --addon-conditions 时的规则）。
WM_CONDITIONS = ("dino_wm_small", "jepa_wm_small")
# AUDIT1 #7（2026-12-05）：只有画图部分的训练臂（和 po_jepa.runtime.comparison.PAINTER_ONLY 相同，测试核对）。只在规模阶梯的最终候选
# 档位上跑：缺失的核法和 DINO-WM、JEPA-WM 相同（结果里出现过就每组都要）；配对比较照常出 po_jepa_full − painter_only。
SCALE_EXTRA_CONDITIONS = ("painter_only",)
CONDITIONS = (*V7_CONDITIONS, *WM_CONDITIONS, *ADDON_CONDITIONS, *SCALE_EXTRA_CONDITIONS)
# PO1 审核（Codex P2-2）：除 full − 对照外另出的直接配对（前项 − 后项）。no_consistency − painter_only 是阶梯第一步
# “不加一致性时，加上潜在结构、动作和投影这一组合有没有用”，两个已有平均差相减还原不出它的配对 SE 和胜出轨迹数。
EXTRA_PAIRS = (("po_jepa_no_consistency", "painter_only"),)
# PO1 审核（Codex P2-1）：同组预登记 SHA 不同（例如 painter_only 跑在比阶梯新的代码上）时，配对前逐项核兼容性。
# 预登记里只允许源码摘要和交付清单摘要不同；查询序列、配置、档位、数据集、预算、种子、早停等其余键必须逐键相同；
# 另核冻结缓存身份、评测查询列表、两边完整窗口键集合和逐窗口（含换动作的供体）历史 manifest。核不过或核不了的配对照算，
# 但标出来、不进跨种子平均。
CROSS_VERSION_ALLOWED_KEYS = ("consumer_sha256", "delivery_manifest_sha256")
# S28b（C3，Jerry 2026-11-17）：identity 退出对比，不再当配对比较的对照；它照算，只在单独一节报（数值自检、归一化参照）
REFERENCES = tuple(c for c in CONDITIONS[1:] if c != "identity")
SELF_CHECK = ("identity",)
# 08 §1.3：同一数据集、同一种子下补跑条件的初始权重必须和这个 v7 条件相同（koopman 没有对照）
INITIAL_SAME_AS = dict(po_jepa_time_only="po_jepa_full", po_jepa_space_only="po_jepa_full", fixed_fourier="po_jepa_full",
                       transformer_consistency="matched_transformer", po_jepa_rollout_sup="po_jepa_full")
# MRES：多分辨率对照臂。变体键、臂里的条件、跨组配对（前项, 后项），各是 (条件, "base" 阶梯组 / "arm" 臂组)
MULTIRES_KEY = "multires_jepa"
MULTIRES_ARM_CONDITIONS = ("matched_transformer", "po_jepa_no_consistency", "identity")
MULTIRES_PAIRS = ((("po_jepa_full", "base"), ("matched_transformer", "arm")),
                  (("po_jepa_full", "base"), ("po_jepa_no_consistency", "arm")),
                  (("matched_transformer", "arm"), ("matched_transformer", "base")),
                  (("po_jepa_no_consistency", "arm"), ("po_jepa_no_consistency", "base")))
POINT_METRICS = ("future_jepa_distance", "tcd_normalized", "delta_act")
PAIR_METRICS = ("scd_normalized",)


def find_jobs(root):
    for path in sorted(Path(root).rglob("job.json")):
        folder = path.parent
        if (folder/"COMPLETE.json").exists() and (folder/"report.json").exists():
            yield folder


def _key(q):
    return (q["kind"], q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]), q["grid_size"], q.get("stratum"))


def load_job(folder):
    job = json.loads((folder/"job.json").read_text())
    report = json.loads((folder/"report.json").read_text())
    rows, failed = {}, 0
    for path in sorted((folder/"evaluation"/job["condition"]/"rows").glob("*.json")):
        r = json.loads(path.read_text())
        if r["status"] == "ok":
            rows[_key(r["query"])] = r
        else:
            failed += 1   # AUDIT1（Codex 问题 15）：没成功的行不进均值，但要在“核对未通过”里报出来
    curves = folder/"figures"/"curves.json"
    return dict(folder=str(folder), job=job, report=report, rows=rows, failed_rows=failed,
                curves=json.loads(curves.read_text()) if curves.exists() else None)


def _mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(xs)/len(xs) if xs else None


def condition_means(job):
    out = {}
    points = [r for k, r in job["rows"].items() if k[0] == "point"]
    pairs = [r for k, r in job["rows"].items() if k[0] == "pair"]
    for m in POINT_METRICS:
        out[m] = _mean([r["values"].get(m) for r in points])
    for m in PAIR_METRICS:
        out[m] = _mean([r["values"].get(m) for r in pairs])
    strata = defaultdict(list)
    for r in points:
        strata[r["query"].get("stratum")].append(r["values"]["future_jepa_distance"])
    out["future_by_stratum"] = {str(s): _mean(v) for s, v in sorted(strata.items(), key=lambda kv: str(kv[0]))}
    by_tau = defaultdict(list)
    for r in points:
        by_tau[float(r["query"]["duration_cycles"])].append(r["values"].get("delta_act"))
    out["delta_act_by_duration"] = {str(t): _mean(v) for t, v in sorted(by_tau.items())}
    out["windows"] = dict(point=len(points), pair=len(pairs))
    by_grid = defaultdict(list)
    for r in points:
        by_grid[int(r["query"]["grid_size"])].append(r["values"]["future_jepa_distance"])
    out["future_by_grid"] = {str(g): _mean(v) for g, v in sorted(by_grid.items(), reverse=True)}
    rolled = [r for r in points if "rollout_future_jepa_distance" in r["values"]]
    out["rollout"] = dict(windows=len(rolled), rollout_future=_mean([r["values"]["rollout_future_jepa_distance"] for r in rolled]),
                          direct_future=_mean([r["values"]["future_jepa_distance"] for r in rolled])) if rolled else None
    return out


def _point_keys(job, metric, grid):
    """有这个指标的单点窗口键（grid：只取这个网格）。"""
    return {k for k, r in job["rows"].items()
            if k[0] == "point" and (grid is None or k[4] == grid) and r["values"].get(metric) is not None}


def window_check(full, other, metric="future_jepa_distance", grid=None):
    """AUDIT1（Codex 问题 15）：两边有这个指标的单点窗口集合是否相同。和均值分开算，没有共同窗口时也照报：
    两边都没有 = 完整（这项不适用）；只有一边有、或两边都有但不重合 = 不完整。"""
    a_keys, b_keys = _point_keys(full, metric, grid), _point_keys(other, metric, grid)
    return dict(complete=a_keys == b_keys, only_full=len(a_keys-b_keys), only_other=len(b_keys-a_keys))


def paired(full, other, metric="future_jepa_distance", grid=None):
    """逐窗口配对差（full − 对照），先在每条轨迹内平均，再在轨迹间统计。grid：只取这个网格的单点。

    AUDIT1：均值仍只在两边都有的窗口上算，累加顺序和以前一样（按 full 的行顺序），所以窗口集合相同时数字逐位不变；
    结果另带 window_check() 的三项。没有共同窗口时仍返回 None，完整性由调用方用 window_check() / pair_checks() 核。"""
    per_traj = defaultdict(list)
    for k, r in full["rows"].items():
        if k[0] != "point" or k not in other["rows"] or (grid is not None and k[4] != grid):
            continue
        a, b = r["values"].get(metric), other["rows"][k]["values"].get(metric)
        if a is not None and b is not None:
            per_traj[k[1]].append(a-b)
    diffs = [sum(v)/len(v) for v in per_traj.values()]
    if not diffs:
        return None
    se = statistics.stdev(diffs)/math.sqrt(len(diffs)) if len(diffs) > 1 else None
    return dict(mean=sum(diffs)/len(diffs), se=se, trajectories=len(diffs), full_better=sum(d < 0 for d in diffs),
                **window_check(full, other, metric, grid))


# AUDIT1：主表配对比较核的各项（名字, 指标, 网格）
MAIN_PAIR_PARTS = (("未来误差", "future_jepa_distance", None), ("delta_act", "delta_act", None),
                   ("16×16 多步滚动", "rollout_future_jepa_distance", None),
                   *((f"{g}×{g}", "future_jepa_distance", g) for g in (16, 12, 8)))


def pair_checks(full, other, parts):
    """AUDIT1：parts 里窗口集合不一致的项名（空 = 全部一致）。"""
    return [name for name, metric, grid in parts if not window_check(full, other, metric, grid)["complete"]]


def _failed_rows_problem(key, condition, job):
    """AUDIT1：没成功的评测行（不进均值和配对）写进“核对未通过”。"""
    return dict(dataset=key[0], updates=key[1], seed=key[2],
                problem=f"{condition} 有 {job['failed_rows']} 行评测没成功（不进均值和配对）") if job.get("failed_rows") else None


def _read_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def _without_variant_keys(prereg, keys):
    """MRES：预登记里变体去掉 keys 这几个键（去掉后和默认变体相同也照样留着 variant 键，两边同一写法）。"""
    if not keys or not isinstance(prereg.get("variant"), dict):
        return prereg
    return dict(prereg, variant={k: v for k, v in prereg["variant"].items() if k not in keys})


def compatibility(a, b, allowed_variant_keys=(), allowed_keys=()):
    """两份任务能不能逐窗口配对（PO1 审核 P2-1）。预登记 SHA 相同直接算可比；不同时逐项核，返回
    status：same_registration / compatible / incompatible / unverified，reasons 是核不过或核不了的项，
    evidence 记允许不同的源码文件和评测源码文件。
    MRES：allowed_variant_keys 是预登记的变体里允许不同的键（多分辨率对照臂和阶梯只差 multires_jepa）；默认空，和以前逐位相同。
    STAGE1（预登记 v1.1 §8.2.4 的按位配对）：allowed_keys 是预登记顶层允许不同的键（两边种子不同时的 model_seed、
    query_sequence_sha256）；默认空，和以前逐位相同。"""
    if a["report"]["registration_sha256"] == b["report"]["registration_sha256"]:
        return dict(status="same_registration", reasons=[], evidence={})
    reasons, missing, evidence = [], [], {}
    pa, pb = (_read_json(Path(j["folder"])/"preregistration.json") for j in (a, b))
    if pa is None or pb is None:
        missing.append("缺 preregistration.json")
    else:
        pa, pb = (_without_variant_keys(x, allowed_variant_keys) for x in (pa, pb))
        keys = sorted((set(pa) | set(pb)) - set(CROSS_VERSION_ALLOWED_KEYS) - set(allowed_keys))
        bad = [k for k in keys if pa.get(k) != pb.get(k)]
        if bad:
            reasons.append("预登记不同：" + "、".join(bad))
        ca, cb = pa.get("consumer_sha256") or {}, pb.get("consumer_sha256") or {}
        evidence["consumer_files_differ"] = sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))
    ia, ib = ((j["report"].get("preflight") or {}).get("cache_identity") for j in (a, b))
    if ia is None or ib is None:
        missing.append("缺冻结缓存身份")
    elif ia != ib:
        reasons.append("冻结缓存身份不同")
    ea, eb = (_read_json(Path(j["folder"])/"evaluation"/j["job"]["condition"]/"registration.json") for j in (a, b))
    if ea is None or eb is None:
        missing.append("缺评测 registration.json")
    else:
        if ea.get("queries") != eb.get("queries"):
            reasons.append("评测查询列表不同")
        sa, sb = ea.get("sources") or {}, eb.get("sources") or {}
        evidence["evaluation_sources_differ"] = sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k)) \
            if isinstance(sa, dict) and isinstance(sb, dict) else sa != sb
    if set(a["rows"]) != set(b["rows"]):
        reasons.append(f"完整窗口集合不同（只在一边：{len(set(a['rows']) ^ set(b['rows']))} 个）")
    manifest = lambda r: ((r.get("source") or {}).get("actual_manifest_sha256"), (r.get("donor") or {}).get("manifest_sha256"))
    common = set(a["rows"]) & set(b["rows"])
    if any(manifest(a["rows"][k])[0] is None for k in common) or any(manifest(b["rows"][k])[0] is None for k in common):
        missing.append("窗口缺历史 manifest")
    differ = sum(manifest(a["rows"][k]) != manifest(b["rows"][k]) for k in common)
    if differ:
        reasons.append(f"逐窗口历史 manifest 不同：{differ} 个窗口")
    status = "incompatible" if reasons else "unverified" if missing else "compatible"
    return dict(status=status, reasons=reasons + missing, evidence=evidence)


COMPARABLE = ("same_registration", "compatible")


def _compare(dataset, updates, seed, minuend, a, ref, b, allowed_variant_keys=()):
    return dict(dataset=dataset, updates=updates, seed=seed, minuend=minuend, reference=ref,
                compatibility=compatibility(a, b, allowed_variant_keys),
                future=paired(a, b), delta_act=paired(a, b, "delta_act"),
                future_by_grid={str(g): paired(a, b, grid=g) for g in (16, 12, 8)},
                rollout=paired(a, b, "rollout_future_jepa_distance"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline-results", type=Path, action="append", default=None,
                   help="MRES：同档阶梯的结果根（可写几次）；只用来和 --results 里的多分辨率对照臂（~mr1）跨组配对，不进主表")
    p.add_argument("--addon-conditions", default=None,
                   help="逗号分隔，每组都必须有的补跑条件（不重复）；不写时按结果里出现过的补跑条件核（见文件头）")
    a = p.parse_args()
    expected_addon = None
    if a.addon_conditions is not None:
        expected_addon = [c for c in a.addon_conditions.split(",") if c]
        if not expected_addon or not set(expected_addon) <= set(ADDON_CONDITIONS) or len(set(expected_addon)) != len(expected_addon):
            raise SystemExit(f"--addon-conditions 只能是不重复的补跑条件：{ADDON_CONDITIONS}")
    jobs = [load_job(f) for f in find_jobs(a.results)]
    if not jobs:
        raise SystemExit(f"{a.results} 下没有完成的 v7 任务")
    equal_jobs = [j for j in jobs if j["job"].get("kind") == "equal_step"]
    jobs = [j for j in jobs if j["job"].get("kind") != "equal_step"]
    groups = defaultdict(dict)        # (测试数据集, 步数, 种子) -> condition -> job；分布外评测的测试数据集带调节项
    duplicates = []
    arms = {(_label(j["job"]), j["job"]["updates"], j["job"]["seed"]) for j in jobs if MULTIRES_KEY in (j["job"].get("variant") or {})}
    for j in jobs:
        key = (_label(j["job"]), j["job"]["updates"], j["job"]["seed"])
        c = j["job"]["condition"]
        if c in groups[key]:
            duplicates.append(dict(key=list(key), condition=c, kept=groups[key][c]["folder"], ignored=j["folder"]))
            continue
        groups[key][c] = j

    problems, table, comparisons = [], [], []
    for (dataset, updates, seed), by_c in sorted(groups.items()):
        regs = {c: j["report"]["registration_sha256"] for c, j in by_c.items()}
        if len(set(regs.values())) > 1:
            problems.append(dict(dataset=dataset, updates=updates, seed=seed, problem="预登记 SHA 不一致", detail=regs))
        f, n = by_c.get("po_jepa_full"), by_c.get("po_jepa_no_consistency")
        # Codex MRES1-fix1 P2：初值摘要安全读取，缺了报“核不了”，不在这里崩（以前直接索引，缺键时 KeyError）
        init = lambda j: j["report"].get("initial_model_sha256")
        if f and n:
            if not init(f) or not init(n):
                problems.append(dict(dataset=dataset, updates=updates, seed=seed, problem="full 或 no-consistency 缺初始权重摘要，初值核不了"))
            elif init(f) != init(n):
                problems.append(dict(dataset=dataset, updates=updates, seed=seed, problem="full 与 no-consistency 初始权重不同"))
        for c, ref in INITIAL_SAME_AS.items():
            if c in by_c and ref in by_c:
                if not init(by_c[c]) or not init(by_c[ref]):
                    problems.append(dict(dataset=dataset, updates=updates, seed=seed, problem=f"{c} 或 {ref} 缺初始权重摘要，初值核不了（08 §1.3）"))
                elif init(by_c[c]) != init(by_c[ref]):
                    problems.append(dict(dataset=dataset, updates=updates, seed=seed, problem=f"{c} 与 {ref} 初始权重不同（08 §1.3）"))
        for c, j in by_c.items():
            if (bad := _failed_rows_problem((dataset, updates, seed), c, j)):
                problems.append(bad)
            table.append(dict(dataset=dataset, updates=updates, seed=seed, condition=c, **condition_means(j),
                              best_step=(j["report"].get("best") or {}).get("step"),
                              completed_updates=j["report"]["training"].get("completed_updates"),
                              stopped_early=(j["report"]["training"].get("early_stopping") or {}).get("stopped_early"),
                              consistency_monitor=j["report"]["training"].get("consistency_monitor")))
        pairs = [("po_jepa_full", ref) for ref in REFERENCES] + list(EXTRA_PAIRS)
        for left, ref in pairs:
            if left in by_c and ref in by_c:
                record = _compare(dataset, updates, seed, left, by_c[left], ref, by_c[ref])
                record["incomplete"] = pair_checks(by_c[left], by_c[ref], MAIN_PAIR_PARTS)
                record["complete"] = not record["incomplete"]
                if not record["complete"]:
                    problems.append(dict(dataset=dataset, updates=updates, seed=seed,
                                         problem=f"{left} 和 {ref} 的评测窗口不一致（{'、'.join(record['incomplete'])}；"
                                                 "配对只在共同窗口上算，跨种子汇总不收）"))
                if record["compatibility"]["status"] not in COMPARABLE:
                    problems.append(dict(dataset=dataset, updates=updates, seed=seed,
                                         problem=f"{left} − {ref} 跨版本兼容性{'不通过' if record['compatibility']['status'] == 'incompatible' else '未核实'}"
                                                 f"（{'；'.join(record['compatibility']['reasons'])}），不进跨种子平均"))
                comparisons.append(record)
    missing = missing_jobs(groups, expected_addon, arms)
    multires = multires_rows(groups, arms, a.baseline_results, problems, local_jobs=jobs) if arms or a.baseline_results else None

    # 跨种子
    across = []
    for (dataset, updates) in sorted({(d, u) for d, u, _ in groups}):
        for c in CONDITIONS:
            rows = [r for r in table if r["dataset"] == dataset and r["updates"] == updates and r["condition"] == c]
            if not rows:
                continue
            vals = [r["future_jepa_distance"] for r in rows if r["future_jepa_distance"] is not None]
            across.append(dict(dataset=dataset, updates=updates, condition=c, seeds=len(rows),
                               future_mean=_mean(vals), future_seed_std=statistics.stdev(vals) if len(vals) > 1 else None,
                               delta_act_mean=_mean([r["delta_act"] for r in rows]),
                               tcd_normalized_mean=_mean([r["tcd_normalized"] for r in rows]),
                               scd_normalized_mean=_mean([r["scd_normalized"] for r in rows]),
                               future_by_grid={g: _mean([r["future_by_grid"].get(g) for r in rows]) for g in ("16", "12", "8")},
                               rollout_future_mean=_mean([(r["rollout"] or {}).get("rollout_future") for r in rows]),
                               rollout_direct_mean=_mean([(r["rollout"] or {}).get("direct_future") for r in rows]),
                               completed_updates=[r["completed_updates"] for r in rows],
                               stopped_early=sum(bool(r["stopped_early"]) for r in rows)))
        for left, ref in [("po_jepa_full", ref) for ref in REFERENCES] + list(EXTRA_PAIRS):
            rows = [x for x in comparisons if x["dataset"] == dataset and x["updates"] == updates and x["minuend"] == left
                    and x["reference"] == ref and x["future"] and x["complete"] and x["compatibility"]["status"] in COMPARABLE]
            if rows:
                ms = [x["future"]["mean"] for x in rows]
                across.append(dict(dataset=dataset, updates=updates, comparison=f"{left} − {ref}", seeds=len(rows),
                                   mean=_mean(ms), seed_std=statistics.stdev(ms) if len(ms) > 1 else None,
                                   seeds_full_better=sum(m < 0 for m in ms),
                                   trajectories_full_better=[x["future"]["full_better"] for x in rows],
                                   trajectories=[x["future"]["trajectories"] for x in rows],
                                   by_grid={g: _mean([(x["future_by_grid"].get(g) or {}).get("mean") for x in rows]) for g in ("16", "12", "8")},
                                   rollout=_mean([(x["rollout"] or {}).get("mean") for x in rows])))

    a.output.mkdir(parents=True, exist_ok=True)
    figures = a.output/"figures"; figures.mkdir(exist_ok=True)
    for (dataset, updates) in sorted({(d, u) for d, u, _ in groups}):
        series_v, series_l = [], []
        for c in CONDITIONS:
            curves = [g[c]["curves"] for (d, u, _), g in groups.items() if d == dataset and u == updates and c in g and g[c]["curves"]]
            if not curves:
                continue
            # 早停后各种子的曲线长短不一：取并集，每个步数只平均到达这一步的种子
            steps = sorted(set.union(*[{r["step"] for r in cv["validation"]} for cv in curves]))
            series_v.append((f"{c} ({len(curves)} 种子)", steps,
                             [_mean([r["future_jepa_distance"] for cv in curves for r in cv["validation"] if r["step"] == s]) for s in steps]))
            first = curves[0]
            if "jepa" in first["losses"]:
                window = max(1, min(100, len(first["steps"])//20 or 1))
                series_l.append((c, first["steps"], plots._smooth(first["losses"]["jepa"], window)))
        (figures/f"{dataset}-u{updates}-validation.svg").write_text(plots.line_chart(
            series_v, f"{dataset}（{updates} 步）验证集未来 JEPA 距离，种子平均", "更新步数", "future JEPA distance"))
        (figures/f"{dataset}-u{updates}-train-jepa.svg").write_text(plots.line_chart(
            series_l, f"{dataset}（{updates} 步）训练 JEPA 损失（第一个种子，滑动平均）", "更新步数", "JEPA loss", log_y=True))

    equal = equal_step_rows(groups, equal_jobs, problems)
    summary = dict(jobs=len(jobs), table=table, comparisons=comparisons, across_seeds=across, equal_step=equal,
                   transfer=transfer_drops(groups, problems), planning=planning_reports(a.results), long=long_reports(a.results),
                   timing=timing_reports(a.results), space=space_reports(a.results),
                   problems=problems, missing=missing, duplicates=duplicates, scientific_conclusions_verified=False)
    if multires is not None:      # MRES：只在有多分辨率对照臂时出这个键
        summary["multires_arm"] = multires
    (a.output/"summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (a.output/"SUMMARY.md").write_text(_markdown(summary), encoding="utf-8")
    print(f"{len(jobs)} 个任务；问题 {len(problems)} 个；缺失 {len(missing)} 个 → {a.output/'SUMMARY.md'}")


def missing_jobs(groups, expected_addon=None, arms=()):
    """每组（数据集, 步数, 种子）缺的条件。expected_addon 给了：每组都要 v7 条件 + 这些补跑条件；
    没给：结果里出现过的补跑条件，只在本组出现过补跑条件时要求（补跑是可选的）。
    MRES：多分辨率对照臂的组（arms）只要 MULTIRES_ARM_CONDITIONS；臂的组不算进“出现过就每组都要”的条件。"""
    plain = {k: v for k, v in groups.items() if k not in arms}
    seen = {c for by_c in plain.values() for c in by_c if c in ADDON_CONDITIONS}
    wm = [c for c in (*WM_CONDITIONS, *SCALE_EXTRA_CONDITIONS) if any(c in by_c for by_c in plain.values())]   # 出现过就每组都要
    out = []
    for (d, u, s), by_c in sorted(groups.items()):
        if (d, u, s) in arms:
            out += [dict(dataset=d, updates=u, seed=s, condition=c) for c in MULTIRES_ARM_CONDITIONS if c not in by_c]
            continue
        if expected_addon is not None:
            addon = [c for c in ADDON_CONDITIONS if c in expected_addon]
        else:
            addon = [c for c in ADDON_CONDITIONS if c in seen] if set(by_c) & set(ADDON_CONDITIONS) else []
        out += [dict(dataset=d, updates=u, seed=s, condition=c) for c in (*V7_CONDITIONS, *addon, *wm) if c not in by_c]
    return out


def _base_label(job):
    """MRES：同一任务去掉 multires_jepa 之后的分组标签（臂对应的阶梯那组）。"""
    variant = {k: v for k, v in (job.get("variant") or {}).items() if k != MULTIRES_KEY}
    return _label(dict(job, variant=variant))


def multires_rows(groups, arms, baseline_roots, problems, local_jobs=None):
    """MRES：多分辨率对照臂和同档阶梯的跨组配对（MULTIRES_PAIRS）。阶梯组先在 groups 里找，找不到再到 baseline_roots 里找
    （那些任务只用来配对）。返回 dict(comparisons=[逐种子], across_seeds=[跨种子平均])。"""
    # 阶梯候选按条件收（Codex MRES1 P2-3）：--results 里的同档阶梯组和 --baseline-results 的任务合在一起，同一个任务目录只算一次；
    # 同一条件有两份不同的任务就不选（报出来），不让一边的部分组遮住另一边的条件
    candidates = defaultdict(lambda: defaultdict(dict))
    for root in baseline_roots or ():
        for f in find_jobs(root):
            j = load_job(f)
            if j["job"].get("kind") or MULTIRES_KEY in (j["job"].get("variant") or {}):
                continue        # 同步数对照、分布外评测和别的臂不当阶梯
            key = (_label(j["job"]), j["job"]["updates"], j["job"]["seed"])
            candidates[key][j["job"]["condition"]][str(Path(j["folder"]).resolve())] = j
    # --results 里的阶梯候选从归组前的全部任务收（Codex MRES1-fix1 P2：groups 里同组同条件只留第一份，第二份看不见就配不出歧义）
    local = local_jobs if local_jobs is not None else [j for key, group in groups.items() if key not in arms for j in group.values()]
    for j in local:
        if j["job"].get("kind") or MULTIRES_KEY in (j["job"].get("variant") or {}):
            continue
        key = (_label(j["job"]), j["job"]["updates"], j["job"]["seed"])
        candidates[key][j["job"]["condition"]][str(Path(j["folder"]).resolve())] = j
    records = []
    for key in sorted(arms):
        arm = groups[key]
        dataset, updates, seed = key
        some = next(iter(arm.values()))["job"]
        base_key = (_base_label(some), updates, seed)
        base = {}
        for c, found in sorted(candidates.get(base_key, {}).items()):
            if len(found) > 1:
                problems.append(dict(dataset=dataset, updates=updates, seed=seed,
                                     problem=f"同档阶梯的 {c} 有 {len(found)} 份任务（{'、'.join(sorted(found))}），不知道配哪一份，这个条件不出跨组配对"))
            else:
                base[c] = next(iter(found.values()))
        if not candidates.get(base_key):
            problems.append(dict(dataset=dataset, updates=updates, seed=seed,
                                 problem=f"多分辨率对照臂找不到同档阶梯的任务（{base_key[0]}；用 --baseline-results 给阶梯的结果根），不出跨组配对"))
            continue
        side = dict(arm=arm, base=base)
        for (ca, ra), (cb, rb) in MULTIRES_PAIRS:
            name = lambda c, r: c+dataset[len(base_key[0]):] if r == "arm" else c
            if ca not in side[ra] or cb not in side[rb]:
                arm_side = (ca, ra) if ra == "arm" else (cb, rb)
                if arm_side[0] in side["arm"]:     # 臂有、对面没有：报缺，不悄悄少一对（例如 3m 阶梯没有无一致性对照）
                    gone = [name(c, r) for c, r in ((ca, ra), (cb, rb)) if c not in side[r]]
                    problems.append(dict(dataset=dataset, updates=updates, seed=seed,
                                         problem=f"缺 {'、'.join(gone)}，{name(ca, ra)} − {name(cb, rb)} 不出"))
                continue
            x, y = side[ra][ca], side[rb][cb]
            record = _compare(base_key[0], updates, seed, name(ca, ra), x, name(cb, rb), y, allowed_variant_keys=(MULTIRES_KEY,))
            record["incomplete"] = pair_checks(x, y, MAIN_PAIR_PARTS)
            record["complete"] = not record["incomplete"]
            if ca == cb:      # 同一条件：初值要两边都有、而且相同（Codex MRES1 P2-1：两边都缺不算相同）
                ia, ib = (j["report"].get("initial_model_sha256") for j in (x, y))
                if not ia or not ib:
                    status = "incompatible" if record["compatibility"]["status"] == "incompatible" else "unverified"
                    record["compatibility"] = dict(record["compatibility"], status=status,
                                                   reasons=[*record["compatibility"]["reasons"], "缺初始权重 SHA，初值核不了"])
                elif ia != ib:
                    record["compatibility"] = dict(record["compatibility"], status="incompatible",
                                                   reasons=[*record["compatibility"]["reasons"], "初始权重 SHA 不同（开关不改初始化，应相同）"])
            if not record["complete"]:
                problems.append(dict(dataset=dataset, updates=updates, seed=seed,
                                     problem=f"{record['minuend']} 和 {record['reference']} 的评测窗口不一致（{'、'.join(record['incomplete'])}）"))
            if record["compatibility"]["status"] not in COMPARABLE:
                problems.append(dict(dataset=dataset, updates=updates, seed=seed,
                                     problem=f"{record['minuend']} − {record['reference']} 兼容性"
                                             f"{'不通过' if record['compatibility']['status'] == 'incompatible' else '未核实'}"
                                             f"（{'；'.join(record['compatibility']['reasons'])}），不进跨种子平均"))
            records.append(record)
    across = []
    for dataset, updates, left, ref in sorted({(r["dataset"], r["updates"], r["minuend"], r["reference"]) for r in records}):
        rows = [x for x in records if (x["dataset"], x["updates"], x["minuend"], x["reference"]) == (dataset, updates, left, ref)
                and x["future"] and x["complete"] and x["compatibility"]["status"] in COMPARABLE]
        if rows:
            ms = [x["future"]["mean"] for x in rows]
            across.append(dict(dataset=dataset, updates=updates, comparison=f"{left} − {ref}", seeds=len(rows),
                               mean=_mean(ms), seed_std=statistics.stdev(ms) if len(ms) > 1 else None,
                               seeds_minuend_better=sum(m < 0 for m in ms),
                               by_grid={g: _mean([(x["future_by_grid"].get(g) or {}).get("mean") for x in rows]) for g in ("16", "12", "8")},
                               rollout=_mean([(x["rollout"] or {}).get("mean") for x in rows])))
    return dict(comparisons=records, across_seeds=across)


def equal_step_rows(groups, equal_jobs, problems):
    """同步数对照（补充）：po_jepa_full − 截到 full 步数的对照，按网格配对；与主表的 full − 对照并列。"""
    rows = []
    for j in equal_jobs:
        key = (_label(j["job"]), j["job"]["updates"], j["job"]["seed"])   # S28b：变体后缀和主表分组同一写法
        full = groups.get(key, {}).get("po_jepa_full")
        c = j["job"]["condition"]
        if full is None:
            problems.append(dict(dataset=key[0], updates=key[1], seed=key[2], problem=f"同步数对照 {c} 找不到 po_jepa_full"))
            continue
        if j["report"]["registration_sha256"] != full["report"]["registration_sha256"]:
            problems.append(dict(dataset=key[0], updates=key[1], seed=key[2], problem=f"同步数对照 {c} 预登记 SHA 不一致"))
            continue
        main = groups[key].get(c)
        if (bad := _failed_rows_problem(key, f"同步数对照 {c}", j)):   # AUDIT1：同步数任务不经过主循环，失败行在这里报
            problems.append(bad)
        incomplete = pair_checks(full, j, EQUAL_STEP_PARTS)
        if incomplete:
            problems.append(dict(dataset=key[0], updates=key[1], seed=key[2],
                                 problem=f"同步数对照 {c} 和 po_jepa_full 的评测窗口不一致（{'、'.join(incomplete)}；配对只在共同窗口上算）"))
        rows.append(dict(dataset=key[0], updates=key[1], seed=key[2], condition=c, **j["report"]["equal_step"],
                         equal_step={str(g): paired(full, j, grid=g) for g in (16, 12, 8)},
                         equal_step_rollout=paired(full, j, "rollout_future_jepa_distance"),
                         main={str(g): paired(full, main, grid=g) for g in (16, 12, 8)} if main else None,
                         complete=not incomplete, incomplete=incomplete))
    return rows


# AUDIT1：同步数对照核的各项（只核它报的：三个网格和 16×16 滚动）
EQUAL_STEP_PARTS = (*((f"{g}×{g}", "future_jepa_distance", g) for g in (16, 12, 8)),
                    ("16×16 多步滚动", "rollout_future_jepa_distance", None))


def _variant_suffix(job):
    """S28b：非默认变体（job.json 的 variant：多段切分等）加在数据集名后，和标定文件名同一写法；默认变体为空。
    CLEAN（2026-12-14）：零初始化、K 消融 32/64/full、谱范数上限、阻尼下限已删；带这些键的旧任务不在这里汇总（分组名会对不上），
    直接报错，用 full-model 45f3df5 或以前的 summarize_v7 汇总。"""
    variant = job.get("variant") or {}
    removed = {k: variant[k] for k in ("modes", "spectral_cap", "damping_floor") if k in variant}
    if variant.get("readout_init", "xavier") != "xavier":
        removed["readout_init"] = variant["readout_init"]
    if removed:
        raise ValueError(f"任务的变体 {removed} 已在 2026-12-14 删除（CLEAN）：用 full-model 45f3df5 或以前的 tools/summarize_v7.py 汇总")
    suffix = "~dyadic" if variant.get("temporal_partition") == "dyadic" else ""
    # C3：补空间，和 runtime.checks.variant_suffix 同一写法
    suffix += "~K16c" if variant.get("complement", "none") == "shared" else ""
    # INV：读入读出互逆，和 runtime.checks.readout_inverse_suffix 同一写法
    suffix += f"~inv{variant['readout_inverse']}" if variant.get("readout_inverse", "off") != "off" else ""
    # BE：限放大结构，和 runtime.checks.bounded_expansion_suffix 同一写法
    suffix += f"~{variant['bounded_expansion']}" if variant.get("bounded_expansion", "off") != "off" else ""
    suffix += "~paint" if variant.get("painter", "off") != "off" else ""   # PAINT：带画图部分的 BE，和旧 BE 分组
    suffix += f"~s{variant['scale']}" if variant.get("scale", "base") != "base" else ""   # SCALE：规模档位，和 checks.scale_suffix 同一写法
    # METHOD：改前向的三个开关，和 runtime.checks.method_forward_suffix 同一写法（标定文件名也带）
    suffix += f"~ab{variant['action_budget']}" if variant.get("action_budget", "0.05") != "0.05" else ""
    suffix += f"~d{variant['dynamics_width']}" if variant.get("dynamics_width", "tier") != "tier" else ""
    suffix += f"~ct{variant['cutoff_taper']}" if variant.get("cutoff_taper", "0") != "0" else ""
    # B1：动作响应通道，和 runtime.checks.action_response_suffix 同一写法（标定文件名也带）
    suffix += {"off": "", "on": "~ar", "noprop": "~arnp"}[variant.get("action_response", "off")]
    # CNORM 开关二：均衡分母，和 runtime.checks.consistency_normalization_suffix 同一写法（标定文件名也带）
    suffix += {"lemma": "", "balanced": "~cnbal"}[variant.get("consistency_normalization", "lemma")]
    # CNORM 开关三：补空间特征值取 1，和 runtime.checks.complement_eigenvalue_suffix 同一写法（标定文件名也带）
    suffix += {"mean": "", "unit": "~perp1"}[variant.get("complement_eigenvalue", "mean")]
    # LF：结构开关，和 runtime.checks.structure_suffix 同一写法（标定文件名也带）
    suffix += {"be": "", "lf": "~lf", "lf-drive": "~lfd"}[variant.get("structure", "be")]
    # SSTR：空间一致性结构开关，和 runtime.checks.space_structure_suffix 同一写法（标定文件名也带）
    space = variant.get("space_structure", "off")   # SSTR2：带 dg 的取值同一写法（各部件名连起来）
    suffix += "" if space == "off" else "~s"+space.replace("-", "")
    # TRN：动作搬运，和 runtime.checks.action_transport_suffix 同一写法（标定文件名也带）
    suffix += {"off": "", "periodic": "~trp", "zero": "~trz"}[variant.get("action_transport", "off")]
    # SEG：分段真值监督，和 runtime.checks.segment_truth_suffix 同一写法
    suffix += f"~st{variant['segment_truth']}" if variant.get("segment_truth", "0") != "0" else ""
    # METHOD：只改目标式或梯度路径的两个开关，和 runtime.checks.method_objective_suffix 同一写法
    suffix += f"~cs{variant['coarse_state']}" if variant.get("coarse_state", "0") != "0" else ""
    suffix += f"~pc{variant['painter_consistency']}" if variant.get("painter_consistency", "pass") != "pass" else ""
    # CNORM 开关一：λ 取另一档，和 runtime.checks.consistency_weights_suffix 同一写法（不进标定文件名）
    suffix += f"~lw{variant['consistency_weights_from']}" if variant.get("consistency_weights_from", "own") != "own" else ""
    # G14：一致性权重缩放，和 runtime.checks.weight_scale_suffix 同一写法
    suffix += "".join(f"~{tag}{variant[key]}" for key, tag in (("time_weight_scale", "lt"), ("space_weight_scale", "ls"))
                      if variant.get(key, "1") != "1")
    # LRDIV：学习率除数，和 runtime.checks.lr_divisor_suffix 同一写法，放在最后
    suffix += f"~lr{variant['lr_divisor']}" if variant.get("lr_divisor", "1") != "1" else ""
    # MRES：多分辨率对照臂，和 runtime.checks.multires_suffix 同一写法，放在最后
    suffix += f"~mr{variant['multires_jepa']}" if variant.get("multires_jepa", "0") != "0" else ""
    return suffix


def _label(job):
    """普通任务：数据集；分布外评测：训练数据集 → 测试数据集。S28b：非默认变体两边都带变体后缀，不和默认变体混成一组。"""
    suffix = _variant_suffix(job)
    return job["dataset"]+suffix if job.get("kind") != "transfer" else f"{job['train_dataset']}{suffix} → {job['dataset']}{suffix}"


def transfer_drops(groups, problems=None):
    """分布外评测相对基础测试集的变化（同一条件、同一种子、同编号窗口逐条配对）：正数 = 换了调节项后变差。
    AUDIT1：两边窗口集合不一致时照给共同窗口上的变化，但标 complete=False，并写进 problems（给了时）。"""
    out = []
    for (label, updates, seed), by_c in sorted(groups.items()):
        if " → " not in label:
            continue
        base_label = label.split(" → ")[0]
        base = groups.get((base_label, updates, seed), {})
        for c, j in by_c.items():
            if c in base:
                d = paired(j, base[c])
                check = window_check(j, base[c])
                if not check["complete"] and problems is not None:
                    problems.append(dict(dataset=label, updates=updates, seed=seed,
                                         problem=f"分布外评测 {c} 和基础测试集的窗口不一致（变化只在共同窗口上算）"))
                if d:
                    out.append(dict(transfer=label, updates=updates, seed=seed, condition=c, change=d["mean"], se=d["se"],
                                    trajectories=d["trajectories"], **check))
    return out


def planning_reports(root):
    rows = []
    for path in sorted(Path(root).rglob("*.json")):
        if path.stat().st_size > 50_000_000:
            continue
        try:
            r = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(r, dict) and r.get("kind") == "planning":
            rows.append(dict(file=str(path), dataset=r["dataset"], train_dataset=r["train_dataset"], condition=r["condition"],
                             seed=r["seed"], episodes=len(r["episodes"]), horizon=r["horizon_ticks"],
                             **{f"{k}_success": (r[k] or {}).get("success_rate") for k in ("model", "oracle", "random")},
                             model_error_px=r["model"]["mean_error_px"], zero_error=r["zero"]["mean_error"]))
    return rows


PAIR_REPORT_FIELDS = ("train_dataset", "registration_sha256", "definitions", "cache_identity")


def pairing_problems(mine, other, key_of, row_fields):
    """S25c/S25d 修改（Codex 审核）、S25-fix3 起空间采样也走这里：full 与对照同一种子的两份报告能不能逐行配对。返回 (full 的行, 对照的行, 问题列表)，
    行按 key_of(行) 索引。问题：报告级字段（训练数据集、预登记、评测定义、缓存身份）缺失或不同；某一侧有重复键；
    两侧键集合不同（缺行）；同键的行 manifest_sha256 或 row_fields 不同（不是同一份缓存、同一个窗口）。
    有问题时调用方不出这个比较的平均差（只取交集会让缺行改变甚至反转比较方向）。"""
    problems = []
    for field in PAIR_REPORT_FIELDS:
        if field not in mine or field not in other or mine[field] is None or other[field] is None:
            problems.append(f"报告缺 {field}")
        elif mine[field] != other[field]:
            problems.append(f"{field} 不同")

    def index(report):
        out, dup = {}, 0
        for row in report["rows"]:
            k = key_of(row)
            dup += k in out
            out[k] = row
        return out, dup
    a, da = index(mine); b, db = index(other)
    if da or db:
        problems.append(f"重复的行：full {da} 行、对照 {db} 行")
    only_a, only_b = len(a.keys()-b.keys()), len(b.keys()-a.keys())
    if only_a or only_b:
        problems.append(f"两侧的行不一致：只在 full {only_a} 行、只在对照 {only_b} 行")
    both = a.keys() & b.keys()
    for field in ("manifest_sha256", *row_fields):
        bad = sum(1 for k in both if field not in a[k] or a[k].get(field) != b[k].get(field))
        if bad:
            problems.append(f"{bad} 行的 {field} 缺失或不同")
    return a, b, problems


def _group_steps(group, key):
    """S25-fix1 修改（Codex 复审 P3-1）：一组报告的评测定义（definitions[key]）取第一份有合法定义的报告，
    原来直接索引按文件顺序的第一份，它缺 definitions 时整个汇总 KeyError（第二份缺时才进 incomplete，结果依赖文件顺序）。
    都没有时返回 None，调用方把这组记进 incomplete。缺定义的报告在配对时由 pairing_problems 报出。"""
    for r in group.values():
        d = r.get("definitions")
        if isinstance(d, dict) and isinstance(d.get(key), list) and d[key]:
            return d[key]
    return None


def _no_definitions(dataset, updates, group, key):
    return dict(dataset=dataset, updates=updates, comparison="全部比较",
                per_seed=[dict(seed=seed, problems=[f"报告缺 definitions.{key}"]) for (_, seed) in sorted(group)])


def long_reports(root):
    """S25c tools/long_rollout.py 的结果（kind = long_rollout）：每个 (长时程测试集, 条件) 跨种子平均；
    full − 对照按同编号轨迹配对（先每个种子内逐条相减取平均，再跨种子平均）。配对前用 pairing_problems 核两份报告
    （同训练数据集、预登记、评测定义、缓存身份，轨迹集合相同，每条的起点和缓存 manifest 相同）；任一种子不通过，这个比较
    不出平均差，记进 incomplete。"""
    reports = []
    for path in sorted(Path(root).rglob("*.json")):
        if path.stat().st_size > 50_000_000:
            continue
        try:
            r = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(r, dict) and r.get("kind") == "long_rollout":
            reports.append(dict(r, file=str(path)))
    by = defaultdict(dict)                     # (测试集, 步数) -> (条件, 种子) -> 报告
    duplicates = []
    for r in reports:
        key, sub = (r["dataset"], r["updates"]), (r["condition"], r["seed"])
        if sub in by[key]:
            duplicates.append(r["file"]); continue
        by[key][sub] = r
    rows, comparisons, incomplete = [], [], []
    for (dataset, updates), group in sorted(by.items()):
        times = _group_steps(group, "direct_times")
        if times is None:
            incomplete.append(_no_definitions(dataset, updates, group, "direct_times")); continue
        for c in CONDITIONS:
            seeds = [r for (cc, _), r in sorted(group.items()) if cc == c]
            if seeds:
                rows.append(dict(dataset=dataset, updates=updates, condition=c, seeds=len(seeds), times=times,
                                 direct=[_mean([r["means"][f"long_direct:T={t:g}"] for r in seeds]) for t in times],
                                 composed=[_mean([r["means"][f"long_composed:T={t:g}"] for r in seeds]) for t in times]))
        for ref in REFERENCES:
            diffs, problems = [], []
            for (cc, seed), r in sorted(group.items()):
                other = group.get((ref, seed))
                if cc != "po_jepa_full" or other is None:
                    continue
                mine, theirs, bad = pairing_problems(r, other, lambda row: row["trajectory_id"], ("start_tick",))
                if bad:
                    problems.append(dict(seed=seed, problems=bad)); continue
                t = times[-1]
                d = [mine[k]["values"][f"long_composed:T={t:g}"]-theirs[k]["values"][f"long_composed:T={t:g}"] for k in sorted(mine)]
                if d:
                    diffs.append(dict(seed=seed, mean=sum(d)/len(d), trajectories=len(d), full_better=sum(x < 0 for x in d)))
            if problems:
                incomplete.append(dict(dataset=dataset, updates=updates, comparison=f"po_jepa_full − {ref}", per_seed=problems))
            elif diffs:
                ms = [x["mean"] for x in diffs]
                comparisons.append(dict(dataset=dataset, updates=updates, comparison=f"po_jepa_full − {ref}", T=times[-1],
                                        seeds=len(diffs), mean=_mean(ms), seed_std=statistics.stdev(ms) if len(ms) > 1 else None,
                                        per_seed=diffs))
    return dict(rows=rows, comparisons=comparisons, incomplete=incomplete, duplicates=duplicates)


def timing_reports(root):
    """S25d tools/timing_eval.py 的结果（kind = timing_eval）：每个 (时间采样测试集, 条件) 跨种子平均（按帧数 n）；
    full − 对照按同一窗口（轨迹、起点帧、帧数）配对，比直接预测（先每个种子内逐窗口相减取平均，再跨种子平均）。
    S25d 修改（Codex 审核）：配对前用 pairing_problems 核两份报告（窗口集合相同且不重复、同一缓存 manifest、同起点 tick 和时长
    等），任一种子不通过，这个比较不出平均差，记进 incomplete（原来静默取交集，缺行能让比较方向反转）；
    主表每个指标另给跨种子 SD（*_sd，种子少于 2 个或有种子缺这个键时为 None）。"""
    reports = []
    for path in sorted(Path(root).rglob("*.json")):
        if path.stat().st_size > 50_000_000:
            continue
        try:
            r = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(r, dict) and r.get("kind") == "timing_eval":
            reports.append(dict(r, file=str(path)))
    by = defaultdict(dict)                     # (测试集, 步数) -> (条件, 种子) -> 报告
    duplicates = []
    for r in reports:
        key, sub = (r["dataset"], r["updates"]), (r["condition"], r["seed"])
        if sub in by[key]:
            duplicates.append(r["file"]); continue
        by[key][sub] = r
    rows, comparisons, incomplete = [], [], []

    def mean_of(seeds, key):
        xs = [r["means"][key] for r in seeds if key in r["means"]]
        return _mean(xs) if len(xs) == len(seeds) else None

    def sd_of(seeds, key):
        xs = [r["means"][key] for r in seeds if key in r["means"]]
        return statistics.stdev(xs) if len(xs) == len(seeds) > 1 else None

    for (dataset, updates), group in sorted(by.items()):
        steps = _group_steps(group, "frame_steps")
        if steps is None:
            incomplete.append(_no_definitions(dataset, updates, group, "frame_steps")); continue
        for c in CONDITIONS:
            seeds = [r for (cc, _), r in sorted(group.items()) if cc == c]
            if seeds:
                rows.append(dict(dataset=dataset, updates=updates, condition=c, seeds=len(seeds), frames=steps,
                                 duration=[mean_of(seeds, f"duration_ticks:n={n}") for n in steps],
                                 **{k: [mean_of(seeds, f"{k}:n={n}") for n in steps] for k in ("direct", "composed", "pd_ln", "frame_step")},
                                 **{f"{k}_sd": [sd_of(seeds, f"{k}:n={n}") for n in steps] for k in ("direct", "composed", "frame_step")}))
        key_of = lambda w: (w["trajectory_id"], w["start_frame"], w["frames"])
        for ref in REFERENCES:
            checked, problems = {}, []
            for (cc, seed), r in sorted(group.items()):
                other = group.get((ref, seed))
                if cc != "po_jepa_full" or other is None:
                    continue
                mine, theirs, bad = pairing_problems(r, other, key_of, ("start_tick", "duration_ticks"))
                if bad:
                    problems.append(dict(seed=seed, problems=bad))
                else:
                    checked[seed] = (mine, theirs)
            if problems:
                incomplete.append(dict(dataset=dataset, updates=updates, comparison=f"po_jepa_full − {ref}", per_seed=problems))
                continue
            for n in steps:
                diffs = []
                for seed, (mine, theirs) in sorted(checked.items()):
                    d = [mine[k]["values"][f"direct:n={n}"]-theirs[k]["values"][f"direct:n={n}"] for k in sorted(mine) if k[2] == n]
                    if d:
                        diffs.append(dict(seed=seed, mean=sum(d)/len(d), windows=len(d), full_better=sum(x < 0 for x in d)))
                if diffs:
                    ms = [x["mean"] for x in diffs]
                    comparisons.append(dict(dataset=dataset, updates=updates, comparison=f"po_jepa_full − {ref}", frames=n,
                                            seeds=len(diffs), mean=_mean(ms), seed_std=statistics.stdev(ms) if len(ms) > 1 else None,
                                            per_seed=diffs))
    return dict(rows=rows, comparisons=comparisons, incomplete=incomplete, duplicates=duplicates)


def space_reports(root):
    """S25e tools/space_eval.py 的结果（kind = space_eval）：每个 (空间采样测试集, 条件) 跨种子平均（按时长 T）：
    空间采样测试集上的直接预测、基础测试集同一窗口上的直接预测、两者之差（gap）；
    full − 对照按同一窗口（轨迹、起点、时长）配对，分别比 direct 和 gap（先每个种子内逐窗口相减取平均，再跨种子平均）。
    S25-fix3 修改：配对核对并进 pairing_problems（和长时程、时间采样同一入口）：两份报告同训练数据集、预登记、评测定义、
    缓存身份（空间采样和基础测试集的编码报告），窗口集合相同且不重复，每个窗口的缓存来源（空间采样和基础测试集的 manifest SHA）
    相同；任一种子不通过，这个比较整个不出平均差，记进 incomplete（原来只核窗口和 manifest，记进 mismatched，其余种子照出）。
    定义取组内第一份合法的（_group_steps），都缺时整组记进 incomplete。行里另给跨种子 SD。"""
    reports = []
    for path in sorted(Path(root).rglob("*.json")):
        if path.stat().st_size > 50_000_000:
            continue
        try:
            r = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(r, dict) and r.get("kind") == "space_eval":
            reports.append(dict(r, file=str(path)))
    by = defaultdict(dict)                     # (测试集, 步数) -> (条件, 种子) -> 报告
    duplicates = []
    for r in reports:
        key, sub = (r["dataset"], r["updates"]), (r["condition"], r["seed"])
        if sub in by[key]:
            duplicates.append(r["file"]); continue
        by[key][sub] = r
    rows, comparisons, incomplete = [], [], []

    def mean_of(seeds, key):
        xs = [r["means"][key] for r in seeds if key in r["means"]]
        return _mean(xs) if len(xs) == len(seeds) else None

    def sd_of(seeds, key):
        xs = [r["means"][key] for r in seeds if key in r["means"]]
        return statistics.stdev(xs) if len(xs) == len(seeds) and len(xs) > 1 else None

    key_of = lambda w: (w["trajectory_id"], w["start_tick"], w["duration"])
    for (dataset, updates), group in sorted(by.items()):
        durations = _group_steps(group, "durations")
        if durations is None:
            incomplete.append(_no_definitions(dataset, updates, group, "durations")); continue
        for c in CONDITIONS:
            seeds = [r for (cc, _), r in sorted(group.items()) if cc == c]
            if seeds:
                rows.append(dict(dataset=dataset, updates=updates, condition=c, seeds=len(seeds), durations=durations,
                                 **{k: [mean_of(seeds, f"{k}:T={t}") for t in durations] for k in ("direct", "base_direct", "gap")},
                                 **{f"{k}_sd": [sd_of(seeds, f"{k}:T={t}") for t in durations] for k in ("direct", "gap")}))
        for ref in REFERENCES:
            checked, problems = {}, []
            for (cc, seed), r in sorted(group.items()):
                other = group.get((ref, seed))
                if cc != "po_jepa_full" or other is None:
                    continue
                mine, theirs, bad = pairing_problems(r, other, key_of, ("base_manifest_sha256",))
                if bad:
                    problems.append(dict(seed=seed, problems=bad))
                else:
                    checked[seed] = (mine, theirs)
            if problems:
                incomplete.append(dict(dataset=dataset, updates=updates, comparison=f"po_jepa_full − {ref}", per_seed=problems))
                continue
            for metric in ("direct", "gap"):
                for t in durations:
                    diffs = []
                    for seed, (mine, theirs) in sorted(checked.items()):
                        d = [w["values"][f"{metric}:T={t}"]-theirs[k]["values"][f"{metric}:T={t}"]
                             for k, w in sorted(mine.items()) if w["duration"] == t]
                        if d:
                            diffs.append(dict(seed=seed, mean=sum(d)/len(d), windows=len(d), full_better=sum(x < 0 for x in d)))
                    if diffs:
                        ms = [x["mean"] for x in diffs]
                        comparisons.append(dict(dataset=dataset, updates=updates, comparison=f"po_jepa_full − {ref}", metric=metric,
                                                T=t, seeds=len(diffs), mean=_mean(ms),
                                                seed_std=statistics.stdev(ms) if len(ms) > 1 else None, per_seed=diffs))
    return dict(rows=rows, comparisons=comparisons, incomplete=incomplete, duplicates=duplicates)


def _f(x, digits=5):
    return "—" if x is None else f"{x:.{digits}f}" if abs(x) >= 1e-3 or x == 0 else f"{x:.2e}"


def _incomplete_lines(title, incomplete):
    """配对核对没通过、没出平均差的比较（pairing_problems）。"""
    if not incomplete:
        return []
    return ["", f"⚠ {title}：以下比较的两份报告不能逐行配对，没给平均差：", ""] + [
        f"- {c['dataset']} {c['updates']} 步 {c['comparison']}：" + "；".join(f"种子 {x['seed']}：" + "、".join(x["problems"]) for x in c["per_seed"])
        for c in incomplete]


def _markdown(s):
    lines = ["# v7 汇总", "", f"任务数：{s['jobs']}。未经人工核对，不构成科学结论。", ""]
    if s["problems"]:
        lines += ["## ⚠ 核对未通过", ""] + [f"- {p['dataset']} 种子 {p['seed']}：{p['problem']}" for p in s["problems"]] + [""]
    lines += ["## 各条件（跨种子平均）", "", "| 数据集 | 步数 | 条件 | 种子 | 未来误差 | 种子间 SD | delta_act | TCD_norm | SCD_norm |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in s["across_seeds"]:
        if "condition" in r and r["condition"] not in SELF_CHECK:
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['condition']} | {r['seeds']} | {_f(r['future_mean'])} | "
                         f"{_f(r['future_seed_std'])} | {_f(r['delta_act_mean'])} | {_f(r['tcd_normalized_mean'])} | {_f(r['scd_normalized_mean'])} |")
    lines += ["", "## 按网格拆开（跨种子平均；16×16 有 JEPA 监督，12×12、8×8 没有）", "",
              "| 数据集 | 步数 | 条件 | 16×16 | 12×12 | 8×8 | 16×16 多步滚动 | 同窗口直接预测 | 实际训练步数 | 早停的种子 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["across_seeds"]:
        if "condition" in r and r["condition"] not in SELF_CHECK:
            g = r["future_by_grid"]
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['condition']} | {_f(g['16'])} | {_f(g['12'])} | {_f(g['8'])} | "
                         f"{_f(r['rollout_future_mean'])} | {_f(r['rollout_direct_mean'])} | "
                         f"{', '.join(str(u) for u in r['completed_updates'])} | {r['stopped_early']}/{r['seeds']} |")
    checks = [r for r in s["across_seeds"] if r.get("condition") in SELF_CHECK]
    if checks:   # S28b（C3）：identity 只作数值自检和归一化参照，不进上面两张表和配对比较
        lines += ["", "## 数值自检：identity（不作对比基线，只用来核对数据和归一化）", "",
                  "| 数据集 | 步数 | 种子 | 未来误差 | 16×16 | 12×12 | 8×8 | 16×16 多步滚动 |", "|---|---|---|---|---|---|---|---|"]
        for r in checks:
            g = r["future_by_grid"]
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['seeds']} | {_f(r['future_mean'])} | {_f(g['16'])} | {_f(g['12'])} | "
                         f"{_f(g['8'])} | {_f(r['rollout_future_mean'])} |")
    lines += ["", "## 配对比较按网格（full − 对照，跨种子平均；负数 = full 更好）", "",
              "| 数据集 | 步数 | 比较 | 16×16 | 12×12 | 8×8 | 16×16 多步滚动 |", "|---|---|---|---|---|---|---|"]
    for r in s["across_seeds"]:
        if "comparison" in r:
            g = r["by_grid"]
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['comparison']} | {_f(g['16'])} | {_f(g['12'])} | {_f(g['8'])} | {_f(r['rollout'])} |")
    lines += ["", "## 配对比较（full − 对照，负数 = full 更好）", ""]
    if any(r.get("comparison", "").startswith(tuple(f"{left} −" for left, _ in EXTRA_PAIRS)) for r in s["across_seeds"]):
        lines += ["“po_jepa_no_consistency − painter_only”这类行是前项 − 后项，负数 = 前项更好；“full 更好”两列对这些行指前项。", ""]
    lines += [
              "| 数据集 | 步数 | 比较 | 种子 | 平均差 | 种子间 SD | full 更好的种子 | 每个种子里 full 更好的轨迹 |", "|---|---|---|---|---|---|---|---|"]
    for r in s["across_seeds"]:
        if "comparison" in r:
            traj = ", ".join(f"{w}/{n}" for w, n in zip(r["trajectories_full_better"], r["trajectories"]))
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['comparison']} | {r['seeds']} | {_f(r['mean'])} | "
                         f"{_f(r['seed_std'])} | {r['seeds_full_better']}/{r['seeds']} | {traj} |")
    cross = [c for c in s.get("comparisons") or [] if (c.get("compatibility") or {}).get("status", "same_registration") != "same_registration"]
    if cross:   # PO1 审核 P2-1：预登记不同的配对逐项核过的结果
        lines += ["", "## 跨版本配对的兼容性核对（预登记 SHA 不同的配对）", "",
                  "| 数据集 | 步数 | 种子 | 比较 | 结果 | 原因 | 不同的源码文件 | 不同的评测源码 |", "|---|---|---|---|---|---|---|---|"]
        label = dict(compatible="可比", incompatible="不通过，不进平均", unverified="未核实，不进平均")
        for c in cross:
            e = c["compatibility"]["evidence"]
            lines.append(f"| {c['dataset']} | {c['updates']} | {c['seed']} | {c['minuend']} − {c['reference']} | "
                         f"{label[c['compatibility']['status']]} | {'；'.join(c['compatibility']['reasons']) or '—'} | "
                         f"{', '.join(e.get('consumer_files_differ') or []) or '—'} | {e.get('evaluation_sources_differ') or '—'} |")
    if s.get("multires_arm"):
        m = s["multires_arm"]
        lines += ["", "## 多分辨率对照臂（MRES）：和同档阶梯的跨组配对（前项 − 后项，跨种子平均；负数 = 前项更好）", "",
                  "带 ~mr1 的是 TF、无一致性对照加了 8×8 池化真值监督的臂（它们的 8×8 也有监督了）；不带的取自同档阶梯。"
                  "12×12 是留出网格，这条臂主要看那一列和 16×16 滚动。", "",
                  "| 数据集 | 步数 | 比较 | 种子 | 未来误差 | 16×16 | 12×12 | 8×8 | 16×16 多步滚动 | 前项更好的种子 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in m["across_seeds"]:
            g = r["by_grid"]
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['comparison']} | {r['seeds']} | {_f(r['mean'])} | {_f(g['16'])} | "
                         f"{_f(g['12'])} | {_f(g['8'])} | {_f(r['rollout'])} | {r['seeds_minuend_better']}/{r['seeds']} |")
        skipped = [c for c in m["comparisons"] if not c["complete"] or c["compatibility"]["status"] not in COMPARABLE]
        if skipped:
            lines += ["", "没进平均的配对（原因见“核对未通过”）：" + "；".join(
                f"{c['dataset']} 种子 {c['seed']} {c['minuend']} − {c['reference']}" for c in skipped)]
    if s.get("equal_step"):
        lines += ["", "## 同步数对照（补充）：对照截到 po_jepa_full 实际训练的步数（full − 对照，负数 = full 更好）", "",
                  "| 数据集 | 步数 | 种子 | 对照 | full 步数 | 对照选中步 | 对照各自早停的选中步 | 16×16 | 12×12 | 8×8 | 16×16 滚动 | 主表 16×16 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in s["equal_step"]:
            e = {g: (r["equal_step"][g] or {}).get("mean") for g in ("16", "12", "8")}
            m = (r["main"] or {}).get("16") or {}
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['seed']} | {r['condition']}{'' if r.get('complete', True) else ' ⚠窗口不一致'} | "
                         f"{r['limit_updates']} | {r['selected_step']} | "
                         f"{r['own_best_step']} | {_f(e['16'])} | {_f(e['12'])} | {_f(e['8'])} | "
                         f"{_f((r['equal_step_rollout'] or {}).get('mean'))} | {_f(m.get('mean'))} |")
    if s["transfer"]:
        lines += ["", "## 分布外评测：换调节项后的变化（正数 = 变差；同编号窗口配对）", "",
                  "| 训练 → 测试 | 步数 | 种子 | 条件 | 未来误差变化 | SE | 轨迹数 |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {r['transfer']} | {r['updates']} | {r['seed']} | {r['condition']}{'' if r.get('complete', True) else ' ⚠窗口不一致'} | "
                  f"{_f(r['change'])} | {_f(r['se'])} | {r['trajectories']} |"
                  for r in s["transfer"]]
    if s["planning"]:
        lines += ["", "## 规划：推到目标的成功率（误差 ≤ 0.5 × 不动时的误差）", "",
                  "| 场景 | 训练数据集 | 条件 | 种子 | 回合 | 模型规划 | 真值规划（上界） | 随机 | 模型规划误差（像素） |", "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['dataset']} | {r['train_dataset']} | {r['condition']} | {r['seed']} | {r['episodes']} | {_f(r['model_success'], 2)} | "
                  f"{_f(r['oracle_success'], 2)} | {_f(r['random_success'], 2)} | {_f(r['model_error_px'], 1)} |" for r in s["planning"]]
    if s["long"]["rows"]:
        lines += ["", "## 长时程滚动（起点 tick 0，跨种子平均；直接 = 一次预测，8 步滚动 = 每 8 个 tick 一段）", ""]
        times = s["long"]["rows"][0]["times"]
        lines += ["| 测试集 | 步数 | 条件 | 种子 | " + " | ".join(f"直接 T={t:g}" for t in times) + " | " +
                  " | ".join(f"8 步滚动 T={t:g}" for t in times) + " |", "|---|---|---|---|" + "---|"*(2*len(times))]
        lines += [f"| {r['dataset']} | {r['updates']} | {r['condition']} | {r['seeds']} | " + " | ".join(_f(x) for x in r["direct"]) +
                  " | " + " | ".join(_f(x) for x in r["composed"]) + " |" for r in s["long"]["rows"] if r["times"] == times]
        if s["long"]["comparisons"]:
            lines += ["", "| 测试集 | 步数 | 比较（8 步滚动，最长 T） | T | 种子 | 平均差 | 种子间 SD | 每个种子里 full 更好的轨迹 |",
                      "|---|---|---|---|---|---|---|---|"]
            lines += [f"| {c['dataset']} | {c['updates']} | {c['comparison']} | {c['T']:g} | {c['seeds']} | {_f(c['mean'])} | {_f(c['seed_std'])} | "
                      + ", ".join(f"{x['full_better']}/{x['trajectories']}" for x in c["per_seed"]) + " |" for c in s["long"]["comparisons"]]
    lines += _incomplete_lines("长时程", s["long"].get("incomplete", []))
    timing = s.get("timing") or dict(rows=[], comparisons=[])
    if timing["rows"]:
        lines += ["", "## 时间采样（按帧评测，跨种子平均；n = 往后预测的帧数，T = 平均时长（tick）；直接 / 逐帧组合 / AC 一帧一步）", ""]
        frames = timing["rows"][0]["frames"]
        lines += ["| 测试集 | 步数 | 条件 | 种子 | " + " | ".join(f"n={n}" for n in frames) + " |", "|---|---|---|---|" + "---|"*len(frames)]
        for r in (r for r in timing["rows"] if r["frames"] == frames):
            cells = []
            for i in range(len(frames)):
                if r["direct"][i] is None:
                    cells.append("—"); continue
                text = f"T={r['duration'][i]:.3g}: {_f(r['direct'][i])} / {_f(r['composed'][i])}"
                if r["frame_step"][i] is not None:
                    text += f" / {_f(r['frame_step'][i])}"
                cells.append(text)
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['condition']} | {r['seeds']} | " + " | ".join(cells) + " |")
        lines += ["", "跨种子 SD（直接 / 逐帧组合 / AC 一帧一步；— = 种子少于 2 个或有种子缺这一项）：", "",
                  "| 测试集 | 步数 | 条件 | 种子 | " + " | ".join(f"n={n}" for n in frames) + " |", "|---|---|---|---|" + "---|"*len(frames)]
        for r in (r for r in timing["rows"] if r["frames"] == frames):
            cells = [" / ".join(_f(r[f"{k}_sd"][i]) for k in ("direct", "composed") + (("frame_step",) if r["frame_step"][i] is not None else ()))
                     for i in range(len(frames))]
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['condition']} | {r['seeds']} | " + " | ".join(cells) + " |")
        if timing["comparisons"]:
            lines += ["", "| 测试集 | 步数 | 比较（直接预测） | 帧数 n | 种子 | 平均差 | 种子间 SD | 每个种子里 full 更好的窗口 |",
                      "|---|---|---|---|---|---|---|---|"]
            lines += [f"| {c['dataset']} | {c['updates']} | {c['comparison']} | {c['frames']} | {c['seeds']} | {_f(c['mean'])} | {_f(c['seed_std'])} | "
                      + ", ".join(f"{x['full_better']}/{x['windows']}" for x in c["per_seed"]) + " |" for c in timing["comparisons"]]
    lines += _incomplete_lines("时间采样", timing.get("incomplete", []))
    space = s.get("space") or dict(rows=[], comparisons=[])
    if space["rows"]:
        lines += ["", "## 空间采样（主实验测试窗口，跨种子平均；每格 = 空间采样测试集上的直接预测 / 基础测试集同一窗口 / 两者之差）", ""]
        durations = space["rows"][0]["durations"]
        lines += ["| 测试集 | 步数 | 条件 | 种子 | " + " | ".join(f"T={t}" for t in durations) + " |", "|---|---|---|---|" + "---|"*len(durations)]
        for r in (r for r in space["rows"] if r["durations"] == durations):
            cells = ["—" if r["direct"][i] is None else f"{_f(r['direct'][i])} / {_f(r['base_direct'][i])} / {_f(r['gap'][i])}"
                     for i in range(len(durations))]
            lines.append(f"| {r['dataset']} | {r['updates']} | {r['condition']} | {r['seeds']} | " + " | ".join(cells) + " |")
        if space["comparisons"]:
            lines += ["", "| 测试集 | 步数 | 比较 | 量 | T | 种子 | 平均差 | 种子间 SD | 每个种子里 full 更好的窗口 |",
                      "|---|---|---|---|---|---|---|---|---|"]
            lines += [f"| {c['dataset']} | {c['updates']} | {c['comparison']} | {c['metric']} | {c['T']} | {c['seeds']} | {_f(c['mean'])} | "
                      f"{_f(c['seed_std'])} | " + ", ".join(f"{x['full_better']}/{x['windows']}" for x in c["per_seed"]) + " |"
                      for c in space["comparisons"]]
    lines += _incomplete_lines("空间采样", space.get("incomplete", []))
    if s["missing"]:
        lines += ["", "## 缺失任务", ""] + [f"- {m['dataset']} {m['updates']} 步 种子 {m['seed']}：{m['condition']}" for m in s["missing"]]
    if s["duplicates"]:
        lines += ["", "## 重复任务（只用了第一个）", ""] + [f"- {d['condition']}：用 {d['kept']}，忽略 {d['ignored']}" for d in s["duplicates"]]
    lines += ["", "收敛图在 figures/ 目录。"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    main()

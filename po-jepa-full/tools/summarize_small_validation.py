"""结果根的共用读法：读任务（job.json、report.json、登记的查询和评测行）、核评测行完整、找完成的那次尝试、按变体出结果目录名。
只读，不需要 GPU。tools/summarize_ladder.py（阶梯主分数）和各段的测试按 `import summarize_small_validation as sv` 用它。

CLEAN（2026-12-14，Jerry 定）：原来的 c1、c2、c3、readout 四个汇总子命令（小规模验证 C-1 选型、C-2 验收、C-3 K 消融、
b-v7.1 读出汇总）和它们的判定规则已删：那几个阶段早已跑完、结论已定，任务表也已从 make_small_validation_jobs.py 删掉。
要重出那些汇总，回到 full-model 45f3df5 或以前的提交。文件名保留，免得改动各处的导入。
"""
import json
import math
from pathlib import Path

DEFAULT_VARIANT = dict(temporal_partition="bisection", readout_init="xavier")


# —— 读任务 ——

def _key(q):
    return (q["kind"], q["trajectory_id"], q["start_tick"], float(q["duration_cycles"]), q["grid_size"], q.get("stratum"))


def job_folders(root):
    """root 下任意层级里每个有 job.json、COMPLETE.json、report.json 的目录（run.py 的输出是 <dir>/run/job/）。"""
    for path in sorted(Path(root).rglob("job.json")):
        folder = path.parent
        if (folder/"COMPLETE.json").exists() and (folder/"report.json").exists():
            yield folder


def load_job(folder):
    """job.json、report.json、登记的查询（evaluation/<条件>/registration.json）和全部评测行。
    status 不是 ok 的行单独计数（不进均值）；同一查询键出现第二次记为重复，保留第一行，不静默覆盖。"""
    folder = Path(folder)
    job = json.loads((folder/"job.json").read_text(encoding="utf-8"))
    report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    evaluation = folder/"evaluation"/job["condition"]
    expected = None
    if (evaluation/"registration.json").exists():
        queries = json.loads((evaluation/"registration.json").read_text(encoding="utf-8")).get("queries") or []
        expected = [_key(q) for q in queries]
    rows, failed, duplicates, seen = {}, 0, 0, set()
    for path in sorted((evaluation/"rows").glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        k = _key(r["query"])
        if k in seen:
            duplicates += 1; continue
        seen.add(k)
        if r["status"] == "ok":
            rows[k] = r
        else:
            failed += 1
    return dict(folder=str(folder), job=job, report=report, rows=rows, failed_rows=failed, duplicate_rows=duplicates,
                expected_keys=expected)


def row_problems(j) -> list:
    """评测行的完整性：登记的查询非空、行键正好覆盖它们、没有重复键、没有失败行、值全部有限。空表示完整。"""
    out = []
    expected = j["expected_keys"]
    if not expected:
        out.append("没有登记的评测查询（evaluation/<条件>/registration.json 缺失或为空）")
    elif len(set(expected)) != len(expected):
        out.append("登记的评测查询有重复")
    elif set(j["rows"]) != set(expected) and not j["failed_rows"]:
        out.append(f"评测行没有覆盖登记的查询：登记 {len(set(expected))}，成功 {len(j['rows'])}，"
                   f"缺 {len(set(expected)-set(j['rows']))}，多 {len(set(j['rows'])-set(expected))}")
    if j["duplicate_rows"]:
        out.append(f"{j['duplicate_rows']} 行的查询键重复")
    if j["failed_rows"]:
        out.append(f"{j['failed_rows']} 行评测失败")
    if not all(_finite(r["values"]) for r in j["rows"].values()):
        out.append("评测值有非有限数")
    return out


def finished_attempt(path):
    """一个任务输出目录（run.py 的 --output）或它的续训目录（-resume1、-resume2…，tools/run_jobs.py 的写法）里完成的那个，
    返回含 job.json 的目录；都没完成返回 None。"""
    path = Path(path)
    attempts, k = [path], 1
    while Path(f"{path}-resume{k}").exists():
        attempts.append(Path(f"{path}-resume{k}")); k += 1
    for p in attempts:
        for sub in ("run/job", "job", "run", ""):
            folder = p/sub if sub else p
            if (folder/"job.json").exists() and (folder/"COMPLETE.json").exists() and (folder/"report.json").exists():
                return folder
    return None


def variant_of(job) -> dict:
    """S28b：job.json 的 variant（只在非默认变体时写）；没有就是默认变体。"""
    return dict(DEFAULT_VARIANT, **(job.get("variant") or {}))


def variant_label(variant) -> str:
    """bisection-xavier 这种写法；补空间再接 -K16c（和结果目录名一致）。
    INV：读入读出互逆时第二段换成 inva / invb（P_out 不再是独立的 Xavier 初始化），如 dyadic-invb-K16c。
    BE：限放大结构接 -be / -bec，如 dyadic-invb-K16c-be。"""
    inverse = variant.get("readout_inverse", "off")
    label = f"{variant['temporal_partition']}-{variant['readout_init'] if inverse == 'off' else 'inv'+inverse}"
    modes, complement = variant.get("modes", "16"), variant.get("complement", "none")
    if modes != "16" or complement != "none":
        label += f"-K{modes}"+("c" if complement == "shared" else "")
    # BE：限放大结构再接 -be、-bec（和结果目录名一致）
    label += f"-{variant['bounded_expansion']}" if variant.get("bounded_expansion", "off") != "off" else ""
    label += "-paint" if variant.get("painter", "off") != "off" else ""   # PAINT：带画图部分的 BE，和旧 BE 分组
    label += f"-s{variant['scale']}" if variant.get("scale", "base") != "base" else ""   # SCALE：规模档位再接 -s1m、-s10m
    # SEG：分段真值监督再接 -st1
    label += f"-st{variant['segment_truth']}" if variant.get("segment_truth", "0") != "0" else ""
    # METHOD：四个方法开关再接 -ab0.2、-dwide、-ct0.05、-cs0.1、-pcstop（和 checks 的两个后缀同一顺序）
    label += f"-ab{variant['action_budget']}" if variant.get("action_budget", "0.05") != "0.05" else ""
    label += f"-d{variant['dynamics_width']}" if variant.get("dynamics_width", "tier") != "tier" else ""
    label += f"-ct{variant['cutoff_taper']}" if variant.get("cutoff_taper", "0") != "0" else ""
    # B1：动作响应通道再接 -ar、-arnp（和 checks.action_response_suffix 同一写法；和 checks 一样接在改前向的方法开关后面）
    label += {"off": "", "on": "-ar", "noprop": "-arnp"}[variant.get("action_response", "off")]
    label += f"-cs{variant['coarse_state']}" if variant.get("coarse_state", "0") != "0" else ""
    label += f"-pc{variant['painter_consistency']}" if variant.get("painter_consistency", "pass") != "pass" else ""
    # CNORM：均衡分母接 -cnbal，λ 取另一档接 -lw3m 这样（和 checks 的两个后缀同一写法）
    label += {"lemma": "", "balanced": "-cnbal"}[variant.get("consistency_normalization", "lemma")]
    label += {"mean": "", "unit": "-perp1"}[variant.get("complement_eigenvalue", "mean")]   # CNORM 开关三
    label += {"be": "", "lf": "-lf", "lf-drive": "-lfd"}[variant.get("structure", "be")]   # LF：结构开关
    space = variant.get("space_structure", "off")   # SSTR（SSTR2 的 dg 同一写法：各部件名连起来）
    label += "" if space == "off" else "-s"+space.replace("-", "")
    label += {"off": "", "periodic": "-trp", "zero": "-trz"}[variant.get("action_transport", "off")]   # TRN：动作搬运
    label += f"-lw{variant['consistency_weights_from']}" if variant.get("consistency_weights_from", "own") != "own" else ""
    # LRDIV：学习率除数再接 -lr3，放在最后（和 make_small_validation_jobs.scale_lr_root、checks.lr_divisor_suffix 同一写法）
    label += f"-lr{variant['lr_divisor']}" if variant.get("lr_divisor", "1") != "1" else ""
    # MRES：多分辨率对照臂再接 -mr1，放在最后（和 make_small_validation_jobs.scale_multires_root、checks.multires_suffix 同一写法）
    label += f"-mr{variant['multires_jepa']}" if variant.get("multires_jepa", "0") != "0" else ""
    return label


def scene_of(job) -> str:
    return job["dataset"].rpartition("-")[0]


# —— 值 ——

def _finite(value) -> bool:
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)

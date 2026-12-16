"""EXAMANS 物理考卷的模型答卷（Stage 1 任务表的 EXAM-ANSWER）：用训练好的模型在考卷登记窗口上出预测特征，过考卷的主读卷器，
写窗口级答卷。只评测，不训练、不用编码器、不判分；误差、参照答卷、三档判定和相对比较由 PEXAM7 / PEXAM4 / PEXAM6 读这份文件去算。

读数的定义见 src/po_jepa/runtime/exam_answer.py 文件头：细网格直接预测（原动作 u 和 donor 动作 u′，同时给 Q-main 和 Q-cf）、
粗网格 8×8（模型在 8×8 上预测）、分步（每步 1 tick 连推 T 次），T = 1、2、4、8。

用法（GPU；--job 是 run.py run 的任务目录，条件、训练数据集、种子、变体都从里面读）：
  python tools/exam_answer.py --job <根>/<场景>/seed1703/po_jepa_full --arm A1 --features ../features-v8/<场景>-2000 \\
      --exam-dir <考卷工作目录>/pendulum-prand-train/vjepa21 \\
      --output <考卷结果根>/ID/<场景>/windows/A1_seed1703.npz --device cuda:0
  留出参数表（模型不变，测试数据集只把 prand 换成 combo / extrap；--features 是那个测试集的缓存，读卷器仍取 prand=train 那一档）：
  python tools/exam_answer.py --job … --arm A1 --test-variant prand=extrap --features ../features-v8/<场景~prand=extrap>-2000 \\
      --exam-dir <考卷工作目录>/pendulum-prand-extrap/vjepa21 --exam-readers <考卷工作目录>/pendulum-prand-train/vjepa21 \\
      --output <考卷结果根>/extrap/<场景>/windows/A1_seed1703.npz --device cuda:0
考卷一侧的输入两种给法：
  --exam-dir [--exam-readers]   经典场景验卷的工作目录布局（run_local.py）：主读卷器读 report/reader_choice.json，答卷在 answers/；
  --answers 文件 --reader 网格|量=文件 …   逐个显式给（网格 fine|coarse；量名自定，如 y、pos、vel），可覆盖 --exam-dir 找到的。
窗口：默认出测试数据集测试段登记的全部窗口（--windows all；Stage 1 的胜负比较用全部测试轨迹），验卷答卷的窗口是其中一部分，
答卷里的 answers_rows 记它们在 wins 里的行号；--windows answers 只出验卷答卷里的窗口。
输出路径必须是 <表>/<场景>/windows/<臂>_seed<种子>.npz：表名（ID / combo / extrap）由测试数据集定，臂由 --arm 定、和任务目录的条件
及结果根核对，种子读 job.json。文件已存在就拒绝。模型预测里出非有限数（发散的运行）时不写文件，直接报错退出。
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", type=Path, required=True, help="run.py run 的任务目录（训练数据集上的那条运行）")
    p.add_argument("--arm", required=True, help="Stage 1 的臂 A1–A7（和任务目录的条件、结果根核对）")
    p.add_argument("--test-variant", default="", help="留出参数表：prand=combo 或 prand=extrap；不写就是训练数据集的测试段（ID 表）")
    p.add_argument("--features", type=Path, required=True, help="测试数据集的正式缓存（encode_v7.py）")
    p.add_argument("--exam-dir", type=Path, help="经典场景验卷这一档的工作目录 <work>/<场景>[-prand-<模式>]/<编码器>")
    p.add_argument("--exam-readers", type=Path, help="读卷器所在的验卷目录（prand 时是 -prand-train 那一档）；默认同 --exam-dir")
    p.add_argument("--windows", choices=("all", "answers"), default="all",
                   help="all（默认）：测试数据集测试段登记的全部窗口；answers：只出验卷答卷 wins 里的窗口")
    p.add_argument("--answers", type=Path, help="验卷答卷 npz（给窗口表 wins；它的 sha256 写进答卷）")
    p.add_argument("--reader", action="append", default=[], metavar="网格|量=文件", help="主读卷器权重 npz（w、mx、my），可重复")
    p.add_argument("--output", type=Path, required=True, help="<表>/<场景>/windows/<臂>_seed<种子>.npz（必须不存在）")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args(argv)


def _reader_paths(a, exam_answer):
    answers, paths = None, {}
    if a.exam_dir is not None:
        answers, paths = exam_answer.resolve_classical(a.exam_dir, a.exam_readers)
    elif a.exam_readers is not None:
        raise SystemExit("--exam-readers 要和 --exam-dir 一起给")
    for item in a.reader:
        key, sep, path = item.partition("=")
        grid, bar, quantity = key.partition("|")
        if not sep or not bar or grid not in exam_answer.GRID_SIDE or not quantity or not path:
            raise SystemExit(f"--reader 的写法是 网格|量=文件（网格 {tuple(exam_answer.GRID_SIDE)}）：{item}")
        paths[grid, quantity] = Path(path)
    answers = a.answers if a.answers is not None else answers
    if answers is None or not paths:
        raise SystemExit("要给考卷一侧的输入：--exam-dir，或 --answers 加 --reader")
    return answers, paths


def main(argv=None):
    a = _parse(argv)
    sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tools"))
    import plan_v7
    job_dir, job = plan_v7._job_env(a.job)
    if a.output.exists():
        raise SystemExit(f"{a.output} 已存在，不覆盖")
    import numpy as np
    import torch
    from po_jepa import datasets, systems, variants
    from po_jepa.runtime import cache, checks, data, exam_answer, v7jobs
    import hashlib

    base = datasets.active()
    scene, _, count = job["dataset"].rpartition("-")
    if base.tag != datasets.parse(f"{scene}:{count}").tag:
        raise SystemExit(f"进程里的数据集是 {base.tag}，--job 的数据集是 {job['dataset']}：任务环境没在导入 po_jepa 之前设好")
    if base.knobs.horizon != systems.TICKS or base.knobs.changes_timing() or base.knobs.changes_space():
        raise SystemExit(f"--job 的数据集 {base.tag} 带 horizon、时间或空间采样调节项：考卷的登记窗口在 256、相机不动、33 帧的数据集上")
    if job.get("kind"):
        raise SystemExit(f"--job 是 {job['kind']} 任务，要 run.py run 的任务目录")
    condition = job["condition"]
    try:
        exam_answer.check_arm(a.arm, condition, checks.v7_variant())
    except ValueError as error:
        raise SystemExit(str(error))
    items = [i for i in a.test_variant.split(",") if i]
    if items and (len(items) != 1 or items[0] not in ("prand=combo", "prand=extrap")):
        raise SystemExit(f"--test-variant 只能是 prand=combo 或 prand=extrap：{a.test_variant}")
    test_spec = base
    if items:
        merged = dict(i.split("=", 1) for i in base.variant.split(",") if i)
        merged.update(i.split("=", 1) for i in items)           # 和 run.py transfer 同一种叠法：同名的以测试调节项为准
        test_spec = datasets.DatasetSpec(base.system, base.count, variants.format(
            base.system, variants.parse(base.system, ",".join(f"{k}={v}" for k, v in merged.items()))))
    try:
        table = exam_answer.table_of(base, test_spec)
    except ValueError as error:
        raise SystemExit(str(error))
    name = f"{a.arm}_seed{job['seed']}.npz"
    out = a.output.resolve()
    if out.name != name or out.parent.name != "windows" or out.parents[2].name != table:
        raise SystemExit(f"--output 必须是 …/{table}/<场景>/windows/{name}：{a.output}")
    answers_path, paths = _reader_paths(a, exam_answer)
    try:
        readers = {key: exam_answer.Reader(path, key[0]) for key, path in sorted(paths.items())}
    except (OSError, ValueError) as error:
        raise SystemExit(f"读卷器读不进来（{error}）")
    answers_sha = exam_answer.file_sha(answers_path)
    device = torch.device(a.device)
    started = time.perf_counter()
    with np.load(answers_path) as d:
        fields = {k: d[k] for k in ("wins", "donors", "prand", "win_params", "win_param_names") if k in d.files}
    if "wins" not in fields:
        raise SystemExit(f"{answers_path} 没有窗口表 wins")
    try:                                    # 窗口、donor、逐轨迹参数都按测试数据集核（显式传 spec，不依赖进程里的当前数据集）
        validated = exam_answer.check_windows(fields["wins"], test_spec)
        bound = exam_answer.check_answers_binding(fields, validated, test_spec)
        wins = exam_answer.registered_windows(test_spec) if a.windows == "all" else validated
        rows = exam_answer.rows_of(validated, wins)
    except ValueError as error:
        raise SystemExit(f"{answers_path}：{error}")
    # 模型按训练数据集建、核预登记和检查点（和 transfer、space_eval 同一个载入）；之后才切到测试数据集读窗口
    model, loss, selected, registration = v7jobs.load_for_evaluation(condition, job_dir, device)
    old = datasets._set_for_tests(test_spec)
    try:
        identity = data.approved_cache_metadata(a.features, splits=("test",))
        arrays = exam_answer.answer(model, a.features, wins, readers, device)
    except ValueError as error:
        raise SystemExit(f"{job_dir}：{error}")
    finally:
        datasets._set_for_tests(old)
    meta = dict(schema=exam_answer.SCHEMA, arm=a.arm, condition=condition, seed=job["seed"], updates=job["updates"],
                job_dir=str(job_dir), variant=job.get("variant") or {}, table=table, dataset=test_spec.tag, train_dataset=base.tag,
                test_variant=a.test_variant, tubelet=variants.tubelet_label(base.system, base.knobs),
                best=None if selected is None else dict(step=selected["step"], checkpoint_sha256=selected.get("checkpoint_sha256")),
                registration_sha256=hashlib.sha256(cache._json_bytes(registration)).hexdigest(),
                cache_identity=dict(encode_report_sha256=identity["encode_report_sha256"]), features=str(a.features),
                answers=str(answers_path), answers_binding=bound,
                readers={f"{g}|{q}": dict(path=str(r.path), sha256=r.sha256, outputs=r.outputs) for (g, q), r in readers.items()},
                definitions=exam_answer.definitions(), windows=a.windows,
                counts=dict(windows=int(len(wins)), trajectories=len({int(t) for t, _ in wins}), answers_windows=int(len(validated))),
                device=str(device), seconds=round(time.perf_counter()-started, 1), scientific_conclusions_verified=False)
    # 代码身份（PEXAM7 原样抄进 provenance.json，PEXAM6 据此判“代码不一致”）。训练时的两项读任务目录自己的预登记文件；
    # load_for_evaluation 已核它和当前代码的预登记逐键相同，所以正常情况下 train、eval 两个 manifest 摘要相等。
    trained = job_dir/"preregistration.json"
    trained = json.loads(trained.read_text(encoding="utf-8")) if trained.exists() else {}
    sources = exam_answer.evaluation_sources(ROOT)
    code = dict(evaluation_source_sha256=json.dumps(sources, sort_keys=True), tool_sha256=sources["tools/exam_answer.py"],
                train_delivery_manifest_sha256=trained.get("delivery_manifest_sha256"),
                eval_delivery_manifest_sha256=registration.get("delivery_manifest_sha256"),
                train_consumer_sha256=None if "consumer_sha256" not in trained else json.dumps(trained["consumer_sha256"], sort_keys=True))
    arrays.update({k: np.array(v) for k, v in code.items() if v is not None})
    arrays.update(wins=wins, answers_rows=rows, times=np.array(exam_answer.TIMES, dtype=np.int64), answers_sha256=np.array(answers_sha),
                  meta=np.array(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
                  **{f"reader_sha256|{g}|{q}": np.array(r.sha256) for (g, q), r in readers.items()})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_name(a.output.stem+".partial.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, a.output)
    print(f"{test_spec.tag} {a.arm}（{condition}，种子 {job['seed']}）：{len(wins)} 个窗口（验卷答卷里 {len(validated)} 个）× {len(exam_answer.TIMES)} 个时长，"
          f"读卷器 {', '.join(f'{g}|{q}' for g, q in readers)} → {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

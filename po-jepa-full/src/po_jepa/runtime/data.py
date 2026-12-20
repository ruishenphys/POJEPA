"""冻结特征窗口组批，不改变模型、动作或损失公式。

raw Z/target 为 FP32 [B,256,1408]，控制为模型设备 FP32；duration/
tau/sigma 为 CPU float64 周期，观测/目标端点为物理秒。显式读取才
访问缓存；真实读取入口拒绝 synthetic 替身。
"""

from dataclasses import dataclass

from pathlib import Path

import hashlib

import json

import torch

import torch.nn.functional as F

from . import cache as cache
from . import training as training
from po_jepa.actions import ActionSegments, validate_action_segments

from po_jepa.simulation import split_for
from po_jepa import datasets
from po_jepa.scene_context import cat_observations
from . import scene_data
from . import context_cache

ROOT = Path(__file__).resolve().parents[3]

def consumer_sources() -> dict:
    """当前消费者身份，与 generation 内的历史生成源码分别保存。"""
    names = tuple("src/po_jepa/"+name+".py" for name in
                  ("actions", "dynamics", "geometry", "losses", "model", "spectral", "vjepa", "simulation", "metrics",
                   "update_cache",    # SPEED（Codex SPEED1 P2）：一次更新内复用分解的模块也参与训练前向
                   "encoders",        # ENC21：cache.py 按它核特征是哪套编码器权重编的（读哪份缓存由它定）
                   # SRCLIST（2026-12-16，清单缺口评估）：会进数值、被清单里的文件直接 import 却没登记的两个
                   "spectral_backends",   # spectral.py 求谱失败时的后备求解器
                   "coarse_code"))        # training.py、checks.py 的粗尺度状态损失（--coarse-state > 0 时）
    names += tuple("src/po_jepa/runtime/"+name for name in
                   ("training.py", "cache.py", "data.py", "checks.py"))
    return cache._source_hashes(names)

def cache_identity(root: Path, *, splits=None) -> dict:
    """任务预检记的缓存身份：没开混合数据时就是 approved_cache_metadata(root)（和以前逐项相同）；混合数据下逐个数据集在
    scoped 里核 <root>/<tag>，记 dict(mixture=名字, components={tag: 那个数据集的核验结果})（CTX1-fix1，Codex P1-2）。"""
    mixture = datasets.mixture()
    extra = {} if splits is None else dict(splits=splits)   # 不给 splits 时和以前的调用逐字相同（用 approved_cache_metadata 的默认）
    if mixture is None:
        return approved_cache_metadata(root, **extra)
    components = {}
    for spec in mixture.components:
        with datasets.scoped(spec):
            components[spec.tag] = approved_cache_metadata(features_root(root, spec), **extra)
    return dict(mixture=mixture.name, components=components)


def approved_cache_metadata(root: Path, *, splits=("train", "validation", "test")) -> dict:
    """核已封存的整套冻结缓存摘要，不重新编码或复跑数值门槛。

    v7：splits 是这次要用到的划分；只编码了测试段的“变体测试集”（encode_v7.py --splits test）只能用于评测。
    CTX1-fix1（Codex P1-2）：混合数据下只在 datasets.scoped(数据集) 里对 <root>/<tag> 用；在外面用（把混合数据的根目录
    当成一个数据集的缓存）直接拒绝，整套混合数据的核验用 cache_identity。
    """
    if datasets.mixture() is not None and not datasets.in_scope():
        raise ValueError("mixed data: a single cache check needs datasets.scoped(<dataset>) on <root>/<tag>; "
                         "check the whole mixture with data.cache_identity")
    if not datasets.active().is_v6_default:
        return _v7_cache_metadata(Path(root), splits)
    record_path = ROOT/"reference/cache_asset.json"
    accepted = json.loads(record_path.read_bytes())
    if not accepted["approved"]:
        raise ValueError("F02 must be accepted before F03 cache use")
    report_path = Path(root)/"report.json"
    expected = accepted["encode_report_sha256"]
    if cache.file_sha(report_path) != expected:
        raise ValueError("approved F02 encode report SHA mismatch")
    complete = json.loads((Path(root)/"COMPLETE.json").read_bytes())
    report = json.loads(report_path.read_bytes())
    if complete["report_sha256"] != expected or report["status"] != "passed" or report["mode"] != "encode":
        raise ValueError("approved F02 root completion mismatch")
    records = report["result"]["records"]
    manifests = {row["trajectory_id"]: row["manifest_sha256"] for row in records}
    if len(records) != datasets.active().count or set(manifests) != set(range(datasets.active().count)):
        raise ValueError("approved F02 trajectory manifest inventory incomplete")
    return dict(accepted_record_sha256=cache.file_sha(record_path), encode_report_sha256=expected,
                manifest_sha256_by_id=manifests)

def _v7_cache_metadata(root: Path, splits=("train", "validation", "test")) -> dict:
    """v7：核 tools/encode_v7.py 写出的整套缓存（根目录 report.json + COMPLETE.json），系统与条数须与当前数据集一致。"""
    spec = datasets.active()
    report_path = root/"report.json"
    report = json.loads(report_path.read_bytes())
    complete = json.loads((root/"COMPLETE.json").read_bytes())
    digest = cache.file_sha(report_path)
    if (complete.get("report_sha256") != digest or report.get("status") != "passed"
        or report.get("mode") != "encode_v7" or report.get("system") != spec.system
        or report.get("dataset_count") != spec.count or report.get("variant", "") != spec.variant
        or report.get("id_space") != spec.id_space):
        raise ValueError(f"v7 feature root is not a complete encode of {spec.tag}; run encode/finalize first")
    if spec.system == "tabletop":
        # TT4-fix1（Codex TT4 P1）：沙盒的数据随 tabletop.py 变（TT3 改物理、TT4 改动作和 ood_mass 的 μ），而逐窗口核的下达动作
        # 不一定能发现（ood_mass 的动作可以不变、只有 μ 变）；整套缓存必须由当前的 tabletop.py 生成
        current = cache.file_sha(Path(datasets.__file__).with_name("tabletop.py"))   # by path: no mujoco / MUJOCO_GL side effects
        if report.get("tabletop_generator_sha256") != current:
            raise ValueError(f"{spec.tag} 的特征不是当前 tabletop.py 生成的（report 记的 "
                             f"{str(report.get('tabletop_generator_sha256'))[:12]}，现在 {current[:12]}）；按当前生成器重新编码")
    records = report["records"]
    manifests = {row["trajectory_id"]: row["manifest_sha256"] for row in records}
    encoded = tuple(report.get("splits_encoded", ("train", "validation", "test")))
    if not set(splits) <= set(encoded):
        raise ValueError(f"{spec.tag} 只编码了 {encoded}，不能用于 {tuple(splits)}（变体测试集只能评测）")
    expected = {t for name in encoded for t in spec.split_range(name)}
    if datasets.v14_registered(spec):
        # P2：v1.4 登记数据集（系统级训练）的缓存可以多编（更长的训练前缀 100000…、多场景生成器的其他场景），也可以只编一段前缀
        # （encode_v7 --train-count / --eval-count）；这次运行用到的编号（训练覆盖或默认 1600 条、验证、测试）必须都在
        # P2-fix1：只核这次请求的 splits（--no-test-eval 不需要测试段库存）；多场景生成器的训练库存是生成器顺序的前缀
        # （datasets.train_prefix_length），这里从中挑出本次每场景的确切子集
        expected = {t for name in splits for t in spec.split_range(name)}
        if not expected <= set(manifests):
            hint = ""
            if datasets.multi_scene(spec) and "train" in splits:
                need = datasets.train_prefix_length(spec.system, {
                    s: sum(t in spec.split_range("train") for t in row["train"])
                    for s, row in datasets.scene_table()[spec.system].items()}) if all(
                    any(t in spec.split_range("train") for t in row["train"])
                    for row in datasets.scene_table()[spec.system].values()) else None
                hint = f"; encode_v7 --train-count {need} (generator-order prefix)" if need else ""
            raise ValueError(f"v7 trajectory manifest inventory incomplete: {len(expected-set(manifests))} ids of this run's "
                             f"{spec.tag} are not encoded{hint}")
        manifests = {t: manifests[t] for t in sorted(expected)}
    elif len(records) != len(expected) or set(manifests) != expected:
        raise ValueError("v7 trajectory manifest inventory incomplete")
    return dict(encode_report_sha256=digest, system=spec.system, dataset_count=spec.count,
                **({"variant": spec.variant} if spec.variant else {}),
                **({"id_space": spec.id_space} if spec.id_space is not None else {}), manifest_sha256_by_id=manifests)

@dataclass(frozen=True)
class WindowQuery:
    """显式轨迹/起点/时长；时长是控制周期，不是秒或隐藏系统状态。"""
    trajectory_id: int
    start_tick: int
    duration_cycles: float

    def __post_init__(self):
        """仅允许 train/validation 固定整数查询，不扩展到留出时长。"""
        datasets.active().check_id(self.trajectory_id)
        first, last = datasets.start_tick_bounds()   # CTX32：登记上下文数据集 [32, 56]，其余 [0, 20]
        if type(self.start_tick) is not int or not first <= self.start_tick <= last:
            raise ValueError(f"start tick must be a native integer in [{first},{last}] ({datasets.active().tag})")
        if datasets.registered_context() and self.start_tick < datasets.earliest_start(self.trajectory_id):
            # CTX32 × DSET2：M3 上早于这条轨迹最早可用起点的窗口所有臂都不用（规格书 v1.2 §3.8）
            raise ValueError("start tick precedes the earliest usable start of this trajectory")
        if type(self.duration_cycles) not in (int, float) or self.duration_cycles not in (1., 2., 4., 8.):
            raise ValueError("F03 query duration must be 1/2/4/8 control cycles")

@dataclass(frozen=True)
class MixtureWindowQuery(WindowQuery):
    """CTX 混合数据：WindowQuery 加上它所属的数据集（tag，混合数据里的一个）。轨迹编号、起点、时长按那个数据集核（scoped）。
    混合数据关时不出现；普通 WindowQuery 的字段和 asdict 不变。"""
    dataset: str = ""

    def __post_init__(self):
        mixture = datasets.mixture()
        if mixture is None:
            raise ValueError("mixture queries need the mixed data (PO_JEPA_MIXTURE)")
        with datasets.scoped(mixture.component(self.dataset)):
            WindowQuery.__post_init__(self)


def query_dataset(query: WindowQuery) -> "datasets.DatasetSpec":
    """CTX：查询所属的数据集。混合数据下普通 WindowQuery 属于锚数据集（第一个）；没开混合数据时就是 active()。"""
    mixture = datasets.mixture()
    if mixture is None:
        return datasets.active()
    return mixture.component(query.dataset) if isinstance(query, MixtureWindowQuery) else mixture.components[0]


def features_root(root: Path, spec) -> Path:
    """CTX：数据集 spec 的特征目录。混合数据下是 <root>/<spec.tag>；没开时就是 root。"""
    return Path(root)/spec.tag if datasets.mixture() is not None else Path(root)


DIAGNOSTIC_DURATIONS = (1., 2., 4., 8.)


def diagnostic_queries() -> list:
    """资源预检（workflow._preflight）和 check-addon 的诊断批：四个时长各一行。普通数据集（不混合、不是登记上下文）：训练编号
    0..3、起点 5（和以前逐项相同）。Codex STAGE1V3-fix6 P2：登记上下文数据集（CTX32）的起点区间是 [32, 56]，起点 5 不合法；
    那里每行取训练段里下一个编号在它最早可用的起点（datasets.usable_start_bounds；没有可用起点或 window_allowed 不过就顺延到下一个
    编号）。混合数据按数据集轮流取行，带数据集身份（MixtureWindowQuery）；混合里不是登记上下文的数据集仍用起点 5。"""
    mixture = datasets.mixture()
    if mixture is None and not datasets.registered_context():
        return [WindowQuery(i, 5, d) for i, d in enumerate(DIAGNOSTIC_DURATIONS)]
    specs = [datasets.active()] if mixture is None else list(mixture.components)
    rows, used = [], {}
    for k, duration in enumerate(DIAGNOSTIC_DURATIONS):
        spec = specs[k % len(specs)]
        index = used.get(spec.tag, 0)
        while True:
            if index >= spec.train:
                raise ValueError(f"{spec.tag}: no training trajectory has a usable diagnostic window of {duration} cycles")
            tid = spec.train_id(index)
            index += 1
            try:
                start = datasets.usable_start_bounds(tid, spec)[0] if datasets.registered_context(spec) else 5
            except ValueError:
                continue
            if spec.window_allowed(tid, start, duration):
                break
        used[spec.tag] = index
        rows.append(WindowQuery(tid, start, duration) if mixture is None
                    else MixtureWindowQuery(tid, start, duration, dataset=spec.tag))
    return rows


def validation_queries() -> list:
    """选点用的验证窗口：没开混合数据时是 validation_ids × 起点 (0,5,10,15,20) × 时长 (1,2,4,8)（和以前逐项相同）；
    混合数据下每个数据集取验证段等距的 max(1, 20 // 数据集数) 条，同样的起点和时长（MixtureWindowQuery）。"""
    mixture = datasets.mixture()
    if mixture is None:
        if datasets.registered_context():
            # CTX32：登记上下文数据集每条验证轨迹只用它自己的两个登记起点（datasets.registered_start_ticks，和测试同一个轮换；
            # M3 的碰撞只对着这两个起点瞄，规格书线程 2026-12-16），取 50 条，仍是 50 × 2 × 4 = 400 个窗口
            return [WindowQuery(tid, start, duration) for tid in datasets.validation_ids()
                    for start in datasets.registered_start_ticks(tid) for duration in (1., 2., 4., 8.)]
        return [WindowQuery(tid, start, duration) for tid in datasets.validation_ids()
                for start in (0, 5, 10, 15, 20) for duration in (1., 2., 4., 8.)]
    registered = [datasets.registered_context(spec) for spec in mixture.components]
    if any(registered) and not all(registered):
        raise ValueError("a mixture mixes registered-context datasets with others: validation starts are undefined")
    # P2：登记上下文数据集组成的混合数据（系统级训练）每个数据集取 max(1, 50 // 数据集数) 条、每条两个登记起点，总数仍约 400 窗
    total = datasets.REGISTERED_VALIDATION_TRAJECTORIES if all(registered) else datasets.VALIDATION_TRAJECTORIES
    per = max(1, total//len(mixture.components))
    rows = []
    for spec in mixture.components:
        ids = datasets.validation_ids(spec)
        step = len(ids)/per
        for tid in [ids[int(i*step)] for i in range(per)]:
            starts = datasets.registered_start_ticks(tid, spec) if all(registered) else (0, 5, 10, 15, 20)
            rows += [MixtureWindowQuery(tid, start, duration, dataset=spec.tag)
                     for start in starts for duration in (1., 2., 4., 8.)]
    return rows


def stack_controls(rows: list[ActionSegments]) -> ActionSegments:
    """沿 B 轴补齐变长控制，零 padding 不参与有效控制。

    每行原为 [1,J,2]，仅复制有效段，保留幅值梯度、路径 ID 和物理原点。
    变长组装保留循环，不拼接时间或重新缩放幅值。
    """
    if not rows:
        raise ValueError("control batch cannot be empty")
    for row in rows:
        validate_action_segments(row, query_duration=row.duration, require_exact_end=True)
        if row.duration.shape != (1,) or row.control_spec != rows[0].control_spec:
            raise ValueError("batch rows require one path and identical ControlSpec")
        if row.u_values.device != rows[0].u_values.device or row.u_values.dtype != torch.float32:
            raise ValueError("control rows must share model device and float32 dtype")
    counts = torch.cat([r.n_segments for r in rows])
    width = max(1, int(counts.max()))
    lengths = [int(r.n_segments[0]) for r in rows]
    starts = torch.cat([F.pad(r.starts[:, :n], (0, width-n)) for r, n in zip(rows, lengths)])
    ends = torch.cat([F.pad(r.ends[:, :n], (0, width-n)) for r, n in zip(rows, lengths)])
    values = torch.cat([F.pad(r.u_values[:, :n], (0, 0, 0, width-n)) for r, n in zip(rows, lengths)])
    result = ActionSegments(starts, ends, values, counts,
        torch.arange(width)[None, :] < counts[:, None], torch.cat([r.source_origin_seconds for r in rows]),
        torch.cat([r.duration for r in rows]), rows[0].control_spec, tuple(r.source_ids[0] for r in rows))
    validate_action_segments(result, query_duration=result.duration, require_exact_end=True)
    return result

def _window_boundary(window, first) -> None:
    """在训练前拒绝错网格/非有限/上游图/非精确时间，不自动detach或修端点。"""
    x, y = window.inputs, window.target
    x.grid.__post_init__()
    if (x.grid.height, x.grid.width) != (16, 16) or not torch.equal(x.grid.coords, first.inputs.grid.coords):
        raise ValueError("F03 rows require the identical canonical 16x16 grid")
    for value in (x.raw_z, y.raw_z):
        if (value.shape != (1, 256, 1408) or value.dtype != torch.float32
            or value.device != first.inputs.raw_z.device or torch.is_inference(value)
            or value.requires_grad or value.grad_fn is not None or not torch.isfinite(value).all()):
            raise ValueError("frozen raw rows must be ordinary finite model float32[1,256,1408]")
    for value in (x.duration, x.observed_time_seconds, y.target_time_seconds):
        if (value.shape != (1,) or value.device.type != "cpu" or value.dtype != torch.float64
            or value.requires_grad or torch.is_inference(value) or not torch.isfinite(value).all()):
            raise ValueError("query times must be ordinary finite CPU float64[1]")
    expected = x.observed_time_seconds + x.duration*x.controls.control_spec.control_period_seconds
    if not torch.equal(expected, y.target_time_seconds) or not torch.equal(x.observed_time_seconds, x.controls.source_origin_seconds):
        raise ValueError("physical endpoint/origin must exactly match query cycles")

def _row_record(window, dataset: str | None = None) -> dict:
    """保留逐行真实来源；generation 是历史生成记录，不改写为当前训练源码。"""
    x, y = window.inputs, window.target
    period = x.controls.control_spec.control_period_seconds
    tick = float(x.observed_time_seconds[0])/period
    first, last = datasets.start_tick_bounds(None if dataset is None else datasets.mixture().component(dataset))   # CTX32
    if not tick.is_integer() or not first <= tick <= last:
        raise ValueError("window observation must be an allowed integer tick")
    return dict(**({} if dataset is None else dict(dataset=dataset)),   # CTX：混合数据时记这一行的数据集
        trajectory_id=x.trajectory_id, split=x.split, start_tick=int(tick),
        target_tick=int(tick+float(x.duration[0])), duration_cycles=float(x.duration[0]),
        observed_time_seconds=float(x.observed_time_seconds[0]), target_time_seconds=float(y.target_time_seconds[0]),
        control_source_ids=list(x.controls.source_ids), source_origin_seconds=float(x.controls.source_origin_seconds[0]),
        cache_manifest_sha256=window.provenance["actual_manifest_sha256"],
        preprocess_sha256=window.provenance["preprocess_sha256"],
        start_image_sha256=x.image_sha256, target_image_sha256=y.image_sha256,
        generation=window.provenance["generation"])

def _batch_provenance(windows, fields, tags=None) -> dict:
    """集合哈希引用每行，而非拿第一行冒充整批；synthetic仍不声称真实工件。"""
    provenance = dict(fields[0]["provenance"])
    common = ("evidence_role", "split", "paper_sha256", "upstream_commit", "encoder_checkpoint_sha256",
              "protocol_sha256", "source_files_sha256")
    if any(any(f["provenance"][key] != provenance[key] for key in common) for f in fields):
        raise ValueError("batch common source identities/roles must agree")
    rows = [_row_record(w, None if tags is None else tags[i]) for i, w in enumerate(windows)]
    collections = dict(feature_windows=dict(schema="F03_ordered_window_collection_v1", rows=rows),
        preprocess=dict(schema="F03_ordered_preprocess_collection_v1", rows=[
            {k: r[k] for k in ("trajectory_id", "start_tick", "target_tick", "preprocess_sha256",
                              "start_image_sha256", "target_image_sha256")} for r in rows]))
    training._plain(collections)
    digests = {key: hashlib.sha256(cache._json_bytes(value)).hexdigest() for key, value in collections.items()}
    provenance.update(f03_collections=collections, f03_collection_sha256=digests)
    if provenance["evidence_role"] == "real_frozen_features":
        provenance.update(preprocess_sha256=digests["preprocess"], feature_manifest_sha256=digests["feature_windows"])
    provenance["source_files_sha256"] = consumer_sources()
    training._provenance(provenance)
    return provenance

def collate_windows(windows, tags=None) -> training.TrainingBatch:
    """独立窗口→TrainingBatch；只沿B轴拼接，T=tau+sigma逐位保持。

    此纯组装接口允许明确synthetic的CPU测试替身；真实入口另拒绝synthetic。
    raw、控制、物理端点和逐行来源均保留，目标仅进入标签字段。
    """
    if not windows:
        raise ValueError("window batch cannot be empty")
    fields = []
    for window in windows:
        _window_boundary(window, windows[0])
        fields.append(cache.training_batch_fields(window))
    merged = {key: torch.cat([f[key] for f in fields]) for key in ("raw_target", "duration", "tau", "sigma",
                                                                "observed_time_seconds", "target_time_seconds")}
    # CTX：起点帧挂着上下文时一并拼接（scene_context.cat_observations；都没挂时就是 torch.cat，逐位相同）
    merged["raw_z"] = cat_observations([f["raw_z"] for f in fields])
    # CTX 混合数据：tags 是每行的数据集，样本编号前面加上它（不同数据集的同一编号不是同一条轨迹）；不给时（默认）和以前相同
    if tags is not None and len(tags) != len(windows):
        raise ValueError("one dataset tag per window")
    sample_ids = tuple(s if tags is None else f"{tags[i]}/{s}" for i, f in enumerate(fields) for s in f["sample_ids"])
    return training.TrainingBatch(**merged, controls=stack_controls([f["controls"] for f in fields]),
        transfer=fields[0]["transfer"], sample_ids=sample_ids,
        provenance=_batch_provenance(windows, fields, tags))

def load_windows(root: Path, queries, *, split: str, device: str):
    """只从真实canonical完整缓存读显式窗口；先拒绝跨split，不访问未来作输入。
    CTX 混合数据：按数据集分组，每组在 datasets.scoped(数据集) 里从 <root>/<tag> 读（同一套核验），按原顺序返回。"""
    if split not in ("train", "validation") or not queries:
        raise ValueError("F03 accepts nonempty train/validation queries only")
    if datasets.mixture() is not None:
        if any(not isinstance(q, WindowQuery) for q in queries):
            raise ValueError("cross-split query refused before cache reads")
        windows = [None]*len(queries)
        for spec in datasets.mixture().components:
            index = [i for i, q in enumerate(queries) if query_dataset(q) == spec]
            if not index:
                continue
            with datasets.scoped(spec):
                rows = [WindowQuery(queries[i].trajectory_id, queries[i].start_tick, queries[i].duration_cycles) for i in index]
                for i, w in zip(index, _load_windows(features_root(root, spec), rows, split=split, device=device)):
                    windows[i] = w
        return windows
    return _load_windows(root, queries, split=split, device=device)


def _load_windows(root: Path, queries, *, split: str, device: str):
    if any(not isinstance(q, WindowQuery) or split_for(q.trajectory_id) != split for q in queries):
        raise ValueError("cross-split query refused before cache reads")
    # P2-fix1 (Codex P2-1 P1): a window read checks the cache for its own split only (a --no-test-eval / learning-curve
    # cache without a test split serves the training and validation reads)
    approved = approved_cache_metadata(root, splits=(split,))
    # CTX32：登记上下文数据集（65 步缓存、起点 32…56）走 context_cache.read_window，其余就是 cache.read_window
    windows = [context_cache.window(Path(root)/f"{q.trajectory_id:04d}", start_tick=q.start_tick,
        duration_cycles=q.duration_cycles, expected_split=split, device=device) for q in queries]
    for q, w in zip(queries, windows):
        if (w.provenance["generation"]["evidence_role"] != "real_frozen_encoder"
            or w.provenance["observation_variant"] != "canonical"):
            raise ValueError("real canonical frozen features required; synthetic refused")
        if (w.inputs.trajectory_id != q.trajectory_id or w.inputs.split != split
            or w.provenance["actual_manifest_sha256"] != approved["manifest_sha256_by_id"][q.trajectory_id]
            or float(w.inputs.duration[0]) != q.duration_cycles
            or float(w.inputs.observed_time_seconds[0]) != q.start_tick*.25
            or float(w.target.target_time_seconds[0]) != (q.start_tick+q.duration_cycles)*.25):
            raise ValueError("window identity/endpoint does not match approved F02 query")
        # CTX：开关打开时给起点帧挂上下文（起点前 K 帧、这 K 个 tick 的下达动作、起点时间）；关时什么都不做
        scene_data.attach_window(Path(root)/f"{q.trajectory_id:04d}", w, q.start_tick)
    return windows

def load_training_batch(root: Path, queries, *, device: str) -> training.TrainingBatch:
    """先核完整冻结缓存来源再组批，不接受 synthetic 冒充真实编码。CTX 混合数据时每行记它的数据集。"""
    tags = None if datasets.mixture() is None else [query_dataset(q).tag for q in queries]
    return collate_windows(load_windows(root, queries, split="train", device=device), tags)

def write_collections(batch: training.TrainingBatch, directory: Path) -> dict:
    """写确定JSON原字节并核摘要；同名已存在须完全一致，不能覆盖损坏证据。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind, record in batch.provenance["f03_collections"].items():
        expected = batch.provenance["f03_collection_sha256"][kind]
        if hashlib.sha256(cache._json_bytes(record)).hexdigest() != expected:
            raise ValueError("collection content/hash mismatch")
        path = directory/f"{kind}-{expected}.json"
        if not path.exists():
            cache._write_json(path, record)
        if cache.file_sha(path) != expected:
            raise ValueError("existing collection differs; original file preserved")
        paths[kind] = path
    return paths


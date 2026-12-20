"""WMS-b：窗口 → runtime.training.TrainingBatch，片段 → JEPA-WM 的 (clips, 10 维动作)（docs/segments/WMS.md §8.2）。

特征：WMS-a 写的 <out>/<env>/<编码器>/features/<stem>.npy（float16 [K,256,1408]），先核 MANIFEST.<划分>.json（全部片
编完、index.json 的 SHA 对），每读一行核这一行的 SHA，转 float32。
控制（A1、A3）：窗口 (项, s, d) 的第 i 段（i = 0…5d−1）是环境第 f_s + i 步的动作（f_s = p + 5s），物理值 a_文件/action_scale，
覆盖 [i/5, (i+1)/5) 个周期；用 actions.from_physical_segments 按 envs.control_spec 换成模型单位（上游归一化）。
起点秒 = f_s·env_step_seconds，终点秒 = 起点秒 + d·周期（和 training 的端点核对同一个式子）。τ = σ = d/2。空间迁移 16→8。
JEPA-WM 片段：第 s…s+3 行，3 个 10 维动作，第 k 个 = 第 f_{s+k} … f_{s+k}+4 步的模型单位动作按段序拼接（float32 下
(a/scale − mean)/std，和 from_physical_segments 同一精度、同一式子）。
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from po_jepa.actions import ActionSegments, ControlSpec, from_physical_segments, validate_action_segments
from po_jepa.geometry import build_spatial_transfer, regular_grid
from po_jepa.runtime import cache, training
from po_jepa.wms import encode as we
from po_jepa.wms import envs as ev
from po_jepa.wms import windows as wn

GRID = 16
CONSISTENCY_GRID = 8
SYNTHETIC_ROLE = "synthetic_development_only"
SYNTHETIC_SPLIT = "development_smoke"
TRAINING_ROLE = "wms_training"
PAPER_SHA256 = "d851778ecf4a1f160da9c681a831b3bc9333dae2b60eaeefa6090c0af44aaff1"
# 训练登记、标定复用、规划加载都按这份源码清单核（training.registration_for / check_calibration / load_for_planning）。
# 规则（Codex WMS-b-fix1 P2 之后）：清单对“直接 import”封闭——清单里每个文件直接 import 的 po_jepa 模块，要么也在清单里，
# 要么在 SOURCES_NOT_ON_PATH 里写明为什么不在 WMS 三臂的训练和前向路径上（tests/test_wms_train.py 按 AST 核）。
V7_SOURCES = tuple(f"src/po_jepa/{n}.py" for n in ("actions", "dynamics", "geometry", "losses", "model", "spectral",
                                                    "spectral_backends", "update_cache", "coarse_code", "generic_consistency",
                                                    "rollout_supervision")) + ("src/po_jepa/runtime/training.py",)
SHARED_SOURCES = ("src/po_jepa/ac_baseline.py", "src/po_jepa/runtime/ac_training.py", "src/po_jepa/wm_baselines.py",
                  "src/po_jepa/third_party/jepa_wms.py", "src/po_jepa/third_party/vjepa2_ac.py", "src/po_jepa/baselines.py",
                  "src/po_jepa/runtime/comparison.py", "src/po_jepa/runtime/checks.py", "src/po_jepa/painter_only.py",
                  "src/po_jepa/runtime/cache.py", "src/po_jepa/runtime/learning.py",
                  # WMS-c-on-V14 (2026-12-20)：主线后来加的直接依赖（checks.py 在函数里 import），保守起见进清单
                  "src/po_jepa/runtime/addon/calibration.py")
SOURCES_NOT_ON_PATH = {
    "src/po_jepa/droid/poses.py": "本体状态（prop）输入的换算；WMS 三臂都是 no-prop",
    "src/po_jepa/droid/features.py": "编码侧的存储格式；每条特征的记录自带 wms 源码 SHA 和编码器身份（encode.expected_record）",
    "src/po_jepa/tubelet_probe.py": "编码侧（两帧编码的探针）；同上，由特征记录和 manifest 管",
    "src/po_jepa/encoders.py": "ENC21 编码器登记和加载（cache.py、ac_training.py、wms/encode.py 直接 import）；WMS 特征已冻结在清单里，"
                               "编码器身份由特征记录和 manifest 管，规划侧由 planning.SOURCES 记它的 SHA（WMS-c-on-V14 补）",
    "src/po_jepa/vjepa.py": "编码器加载；特征已经冻结在清单里，训练只读它的 UPSTREAM_COMMIT 常量（写进来源）",
    "src/po_jepa/datasets.py": "仿真数据集登记；WMS 不读仿真数据，它给协议的数由 protocol_sha256 管",
    "src/po_jepa/metrics.py": "仿真评测指标（TCD/SCD）；WMS 的训练、验证、选点不用",
    "src/po_jepa/koopman.py": "别的对照条件（Koopman），不是 WMS 的三臂",
    "src/po_jepa/runtime/addon/conditions.py": "补跑条件的构造，不是 WMS 的三臂",
    "src/po_jepa/runtime/painter_only.py": "只有画图部分的训练臂，不是 WMS 的三臂",
    "src/po_jepa/runtime/data.py": "仿真缓存的读取和窗口；WMS 用 wms/batches.py、wms/windows.py",
    "src/po_jepa/runtime/environment.py": "依赖版本准入，不参与计算",
    "src/po_jepa/runtime/monitors.py": "仿真训练循环里只记录、不改训练的监测；WMS 训练循环不调用",
    "src/po_jepa/runtime/resume.py": "仿真的显式续训；WMS 续跑在 wms/training.py",
    "src/po_jepa/simulation.py": "仿真数据生成（runtime/cache.py 生成缓存时用）；WMS 不生成仿真数据",
    "src/po_jepa/systems.py": "仿真场景登记；同上",
}
SPLITS = ("train", "selection")      # 训练只读这两个划分；planning（上游 val）不读
OPEN_ARRAYS = 256                    # 同时开着的特征文件（mmap 各占一个文件描述符；Push-T 训练集有 1.8 万个文件）


def spatial_transfer():
    return build_spatial_transfer(regular_grid(GRID, GRID), target_height=CONSISTENCY_GRID, target_width=CONSISTENCY_GRID)


PLANNING_ONLY = ("planning.py", "planning_report.py")     # WMS-c 的规划和汇总：不参与训练和模型前向，训练后还会改


def wms_sources() -> list[str]:
    """训练登记的 wms 源码：目录下全部 *.py（新加的文件默认算进来），只排除点名的规划专用文件 PLANNING_ONLY——它们在训练
    之后改动不该让检查点被 load_for_planning 拒绝；规划自己在 run.json 里记这两个文件的 SHA（WMS-c）。"""
    base = cache.ROOT/"src"/"po_jepa"/"wms"
    return [f"src/po_jepa/wms/{p.name}" for p in sorted(base.glob("*.py")) if p.name not in PLANNING_ONLY]


def source_hashes() -> dict:
    return {name: cache.file_sha(cache.ROOT/name) for name in (*V7_SOURCES, *SHARED_SOURCES, *wms_sources())}


# ---------------------------------------------------------------- 特征和动作

class FeatureStore:
    """读一个环境、一个编码器的特征（train、selection 两个划分），逐行核 SHA。"""

    def __init__(self, out_root: Path, env: ev.EnvSpec, encoder: str, splits: Sequence[str] = SPLITS):
        if any(s not in SPLITS for s in splits):
            raise ValueError(f"training reads only the {SPLITS} splits")
        self.env, self.encoder, self.out_root = env, encoder, Path(out_root)
        self.index = we.read_index(out_root, env)
        self.index_sha256 = cache.file_sha(we.prepared_dir(out_root, env)/"index.json")
        self.root = we.features_root(out_root, env, encoder)
        self.manifests, self.manifest_sha256, self.allowed = {}, {}, {}
        for split in splits:
            path = self.root/f"MANIFEST.{split}.json"
            if not path.exists():
                raise ValueError(f"{path} 不存在：{split} 还没编完（先跑 encode 全部分片和 manifest）")
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc.get("schema") != we.MANIFEST_SCHEMA or doc.get("index_sha256") != self.index_sha256 or doc.get("split") != split:
                raise ValueError(f"{path} 不是这份 index.json 下 {split} 的清单")
            expected = {we.feature_stem(p, i, ph) for p, i in self.index["splits"][split] for ph in range(env.phases)}
            if set(doc["records"]) != expected:
                raise ValueError(f"{path} 的条目和 index.json 的 {split} 划分对不上")
            self.manifests[split], self.manifest_sha256[split] = doc, cache.file_sha(path)
            for stem in expected:
                self.allowed[stem] = split
        self._records: dict[str, dict] = {}
        self._arrays: "OrderedDict[str, np.ndarray]" = OrderedDict()     # 最近用过的 OPEN_ARRAYS 个 mmap（LRU）
        self._identity = None

    def record(self, stem: str) -> dict:
        if stem not in self._records:
            split = self.allowed.get(stem)
            if split is None:
                raise ValueError(f"{stem} is not in the train/selection splits")
            path = self.root/"features"/f"{stem}.json"
            if cache.file_sha(path) != self.manifests[split]["records"][stem]:
                raise ValueError(f"{stem}.json does not match its manifest SHA")
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("schema") != we.FEATURE_SCHEMA or record.get("env") != self.env.name:
                raise ValueError(f"{stem}: bad feature record")
            if self._identity is None:
                self._identity = record["encoder"]
            elif record["encoder"] != self._identity:
                raise ValueError("feature files mix encoder identities")
            self._records[stem] = record
        return self._records[stem]

    @property
    def encoder_identity(self) -> dict:
        if self._identity is None:
            first = sorted(self.allowed)[0]
            self.record(first)
        return self._identity

    def rows(self, item: wn.Item, rows: Sequence[int]) -> torch.Tensor:
        """float32 [len(rows), 256, 1408]；每行核 SHA。"""
        record = self.record(item.stem)
        if record["rows"] != item.rows:
            raise ValueError(f"{item.stem}: record has {record['rows']} rows, the index says {item.rows}")
        arr = self._arrays.get(item.stem)
        if arr is None:
            arr = np.load(self.root/"features"/f"{item.stem}.npy", mmap_mode="r", allow_pickle=False)
            if str(arr.dtype) != "float16" or list(arr.shape) != record["shape"]:
                raise ValueError(f"{item.stem}: array does not match its record")
            self._arrays[item.stem] = arr
            while len(self._arrays) > OPEN_ARRAYS:
                self._arrays.popitem(last=False)
        else:
            self._arrays.move_to_end(item.stem)
        out = []
        for r in rows:
            if not 0 <= r < item.rows:
                raise ValueError(f"{item.stem}: row {r} out of range")
            row = np.ascontiguousarray(arr[r])
            if hashlib.sha256(row.tobytes()).hexdigest() != record["row_sha256"][r]:
                raise ValueError(f"{item.stem}: row {r} SHA mismatch")
            out.append(torch.from_numpy(row.astype(np.float32)))
        return torch.stack(out)


class PreparedActions:
    """prepared/<part>.npz 的文件动作（float64 [N,Tmax,2]）和序列长；npz 的 SHA 对 index.json。"""

    def __init__(self, out_root: Path, env: ev.EnvSpec, index: dict):
        self.env = env
        self.actions, self.lengths = {}, {}
        base = we.prepared_dir(out_root, env)
        for part, sha in index["npz_sha256"].items():
            path = base/f"{part}.npz"
            if cache.file_sha(path) != sha:
                raise ValueError(f"{path} does not match index.json")
            with np.load(path, allow_pickle=False) as z:
                self.actions[part] = np.asarray(z["actions_file"], dtype=np.float64)
                self.lengths[part] = np.asarray(z["lengths"], dtype=np.int64)

    def env_steps(self, item: wn.Item, start_row: int, count: int) -> np.ndarray:
        """项的第 start_row 行起 count 个环境步的文件动作 [count, 2]；不超过序列长 − 1（最后一帧之后没有动作）。"""
        first = item.phase + ev.FRAMESKIP*start_row
        length = int(self.lengths[item.part][item.index])
        if first < 0 or first + count > length:
            raise ValueError(f"{item.stem}: env steps {first}…{first+count-1} outside a length-{length} trajectory")
        return self.actions[item.part][item.index, first:first+count]


# ---------------------------------------------------------------- 窗口 → TrainingBatch

@dataclass(frozen=True)
class LoadedWindows:
    sample_ids: tuple[str, ...]
    durations: torch.Tensor          # int64 [B]
    origin_frames: torch.Tensor      # int64 [B]：起点行的环境帧号
    raw_z: torch.Tensor              # float32 [B,256,1408]
    raw_target: torch.Tensor
    actions: torch.Tensor            # float32 [B, 5·max d, 2]，物理值（a/scale），padding NaN


def load_windows(windows: Sequence[dict], store: FeatureStore, acts: PreparedActions) -> LoadedWindows:
    if not windows:
        raise ValueError("no windows")
    env = store.env
    width = ev.FRAMESKIP*max(int(w["duration"]) for w in windows)
    ids, ds, frames, z, y, a = [], [], [], [], [], []
    for w in windows:
        item, d, s = w["item"], int(w["duration"]), int(w["start"])
        if w["id"] != wn.window_id(item, d, s) or d < 1 or s < 0 or s + d > item.rows - 1:
            raise ValueError(f"bad window {w['id']!r}")
        pair = store.rows(item, [s, s + d])
        z.append(pair[0]); y.append(pair[1])
        phys = np.full((width, 2), np.nan, dtype=np.float32)
        phys[:ev.FRAMESKIP*d] = (acts.env_steps(item, s, ev.FRAMESKIP*d)/env.action_scale).astype(np.float32)
        a.append(phys)
        ids.append(w["id"]); ds.append(d); frames.append(item.phase + ev.FRAMESKIP*s)
    return LoadedWindows(tuple(ids), torch.tensor(ds, dtype=torch.int64), torch.tensor(frames, dtype=torch.int64),
                         torch.stack(z), torch.stack(y), torch.from_numpy(np.stack(a)))


def window_controls(durations: torch.Tensor, origin_frames: torch.Tensor, actions: torch.Tensor, env: ev.EnvSpec,
                    control_spec: ControlSpec, sample_ids: tuple[str, ...], device):
    """WMS 格式的控制：第 i 段覆盖 [i/5, (i+1)/5) 个周期。返回 (controls, 起点秒, 终点秒)，时间是 CPU float64。

    动作值的换算（物理 → 模型单位）和界的检查走 from_physical_segments；段的起止周期再直接写成 i/5、(i+1)/5（float64 的
    正确舍入值；末段终点 5d/5 = d 精确），不用“(秒 − 起点秒)/周期”换算——那样末段终点会差一个舍入（例如 0.9999999999999999），
    时间一致性在 d/2 处切分时 actions._exact_split_slice 会因为路径没盖满而报错。起点秒、终点秒只是元数据（不进 Φ），
    终点秒 = 起点秒 + d·周期（和 training 的端点核对同一个式子）。"""
    period = control_spec.control_period_seconds
    if abs(period - ev.FRAMESKIP*env.env_step_seconds) > 1e-9*period:
        raise ValueError("control period must be FRAMESKIP env steps")
    width = actions.shape[1]
    n = durations*ev.FRAMESKIP
    valid = torch.arange(width)[None, :] < n[:, None]
    i = torch.arange(width, dtype=torch.float64)[None, :]
    zero = torch.zeros((), dtype=torch.float64)
    origin = origin_frames.to(torch.float64)*env.env_step_seconds
    starts_c = torch.where(valid, i/ev.FRAMESKIP, zero)
    ends_c = torch.where(valid, (i+1)/ev.FRAMESKIP, zero)
    converted = from_physical_segments(starts_seconds=origin[:, None] + starts_c*period, ends_seconds=origin[:, None] + ends_c*period,
                                       u_values=actions.to(device), n_segments=n.clone(), segment_valid=valid,
                                       origin_seconds=origin, control_spec=control_spec, source_ids=sample_ids)
    controls = ActionSegments(starts_c, ends_c, converted.u_values, n.clone(), valid.clone(), origin.clone(),
                              durations.to(torch.float64), control_spec, sample_ids)
    validate_action_segments(controls, query_duration=controls.duration, require_exact_end=True)
    target = origin + durations.to(torch.float64)*period
    return controls, origin, target


def assemble(loaded: LoadedWindows, env: ev.EnvSpec, provenance: dict, device) -> training.TrainingBatch:
    controls, origin, target = window_controls(loaded.durations, loaded.origin_frames, loaded.actions, env,
                                               ev.control_spec(env), loaded.sample_ids, device)
    d = loaded.durations.to(torch.float64)
    return training.TrainingBatch(raw_z=loaded.raw_z.to(device), raw_target=loaded.raw_target.to(device), controls=controls,
                                  duration=d, tau=d/2, sigma=d/2, transfer=spatial_transfer(),
                                  observed_time_seconds=origin.clone(), target_time_seconds=target,
                                  sample_ids=loaded.sample_ids, provenance=provenance)


def make_batch(windows, store, acts, provenance, device) -> training.TrainingBatch:
    return assemble(load_windows(windows, store, acts), store.env, provenance, device)


# ---------------------------------------------------------------- JEPA-WM 片段

def model_units(env: ev.EnvSpec, file_actions: np.ndarray) -> torch.Tensor:
    """文件动作 → 模型单位 float32（和 from_physical_segments 同一式子、同一精度：float32 的 (a/scale − offset)/scale）。"""
    spec = ev.control_spec(env)
    phys = torch.from_numpy((np.asarray(file_actions, dtype=np.float64)/env.action_scale).astype(np.float32))
    return (phys - phys.new_tensor(spec.offset))/phys.new_tensor(spec.scale)


def load_clips(clips: Sequence[dict], store: FeatureStore, acts: PreparedActions) -> tuple[tuple[str, ...], torch.Tensor, torch.Tensor]:
    """→ (编号, 特征 float32 [C, 4, 256, 1408], 动作 float32 [C, 3, 10])。"""
    if not clips:
        raise ValueError("no clips")
    env = store.env
    ids, feats, acts_out = [], [], []
    for c in clips:
        item, s = c["item"], int(c["start"])
        if c["id"] != wn.clip_id(item, s) or s < 0 or s + wn.CLIP_ROWS > item.rows:
            raise ValueError(f"bad clip {c['id']!r}")
        feats.append(store.rows(item, list(range(s, s + wn.CLIP_ROWS))))
        steps = acts.env_steps(item, s, ev.FRAMESKIP*(wn.CLIP_ROWS - 1))
        acts_out.append(model_units(env, steps).reshape(wn.CLIP_ROWS - 1, 2*ev.FRAMESKIP))
        ids.append(c["id"])
    return tuple(ids), torch.stack(feats), torch.stack(acts_out)


# ---------------------------------------------------------------- 来源

def training_provenance(store: FeatureStore, protocol_sha: str) -> dict:
    """runtime.training._provenance 要的来源字典。假编码器（WMS-a 的 fake）只能是 development_smoke。"""
    from po_jepa import vjepa
    ident = store.encoder_identity
    head = dict(paper_sha256=PAPER_SHA256, upstream_commit=vjepa.UPSTREAM_COMMIT, source_files_sha256=source_hashes())
    if ident.get("name") == we.FAKE:
        value = dict(evidence_role=SYNTHETIC_ROLE, split=SYNTHETIC_SPLIT, **head, encoder_checkpoint_sha256=None,
                     preprocess_sha256=None, feature_manifest_sha256=None, protocol_sha256=None)
    else:
        if ident.get("preprocess_sha256") != cache.v7_preprocess_sha256():
            raise ValueError("WMS features were not made with the v7 preprocessing")
        value = dict(evidence_role=TRAINING_ROLE, split="train", **head,
                     encoder_checkpoint_sha256=ident.get("checkpoint_sha256"), preprocess_sha256=cache.v7_preprocess_sha256(),
                     feature_manifest_sha256=store.manifest_sha256["train"], protocol_sha256=protocol_sha)
    return training._provenance(value)

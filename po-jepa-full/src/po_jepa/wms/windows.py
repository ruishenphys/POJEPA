"""WMS-b：训练窗口、AC 片段和冻结的选择集窗口（docs/segments/WMS.md §8.2）。

一个“项”是一份特征文件 (part, 编号, 相位)，有 K 行（第 k 行是环境第 p + 5k 帧）。窗口 = (项, 起点行 s, 时长 d 个模型步)，
起点是第 s 行、目标是第 s + d 行（同一相位，所以中间恰好 5d 个环境步），要 s + d ≤ K − 1。

训练窗口（stream 0，A1、A3）：每一行先在 durations（协议 queries.jepa_duration_cycles = 1、2、4、8）里均匀抽 d，再在全部合法
(项, s) 里均匀抽一个——等于上游“从全部合法切片里均匀抽”（长轨迹按长度加权），和仿真的“先抽轨迹、再抽起点”不同，因为
这里轨迹长度不一（Push-T 49–246 步）。AC 片段（stream 1，A6）：4 行连续片段，在全部合法 (项, s) 里均匀抽。
随机数只由（种子，步号，流）决定（PCG64(SeedSequence([seed, step, stream]))，和 DROID 06 §2 同一写法），续训逐位相同。

选择集窗口（选检查点）：每个时长 d 在选择集全部合法 (项, s) 里按 sha256("wms-selection-windows-v1|env|d|id") 排序取前
SELECTION_WINDOWS_PER_DURATION 个（不够就全取），共 4 × 100 = 400 个（和仿真验证集 20 条 × 5 起点 × 4 时长同数）。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from po_jepa.wms import data as wd
from po_jepa.wms import envs as ev

TRAIN_STREAM = 0
CLIP_STREAM = 1
SELECTION_SALT = "wms-selection-windows-v1"
SELECTION_WINDOWS_PER_DURATION = 100
CLIP_ROWS = 4                     # JEPA-WM：num_hist 3 + num_pred 1（ac_training.WM_CLIP_FRAMES）


@dataclass(frozen=True)
class Item:
    part: str
    index: int
    phase: int
    rows: int

    @property
    def stem(self) -> str:
        return f"{self.part}-{self.index:05d}-p{self.phase}"


def window_id(item: Item, duration: int, start: int) -> str:
    return f"{item.stem}|d{duration}|s{start}"


def clip_id(item: Item, start: int) -> str:
    return f"{item.stem}|clip{CLIP_ROWS}|s{start}"


def items(env: ev.EnvSpec, index: dict, split: str) -> list[Item]:
    """一个划分的全部特征文件，按 index.json 里划分列表的顺序、相位升序。"""
    out = []
    for part, idx in index["splits"][split]:
        length = int(index["lengths"][part][int(idx)])
        for phase in range(env.phases):
            k = len(wd.row_frames(length, phase))
            out.append(Item(part, int(idx), phase, k))
    return out


class WindowSpace:
    """一组项上、每个跨度 span（窗口 d 或片段 CLIP_ROWS − 1）的合法 (项, s) 的累计计数；均匀抽第 c 个。"""

    def __init__(self, items_: Sequence[Item]):
        if not items_:
            raise ValueError("no feature files")
        self.items = list(items_)
        self.rows = np.array([it.rows for it in self.items], dtype=np.int64)
        self._cum: dict[int, np.ndarray] = {}

    def cumulative(self, span: int) -> np.ndarray:
        if span not in self._cum:
            counts = np.maximum(self.rows - span, 0)
            self._cum[span] = np.cumsum(counts)
        return self._cum[span]

    def total(self, span: int) -> int:
        return int(self.cumulative(span)[-1])

    def locate(self, span: int, c: int) -> tuple[Item, int]:
        cum = self.cumulative(span)
        if not 0 <= c < int(cum[-1]):
            raise ValueError("window ordinal out of range")
        i = int(np.searchsorted(cum, c, side="right"))
        before = int(cum[i-1]) if i else 0
        return self.items[i], c - before


def step_rng(seed: int, step: int, stream: int) -> np.random.Generator:
    for name, value in (("seed", seed), ("step", step), ("stream", stream)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, step, stream])))


def durations_from_protocol(cfg: dict) -> tuple[int, ...]:
    values = cfg["queries"]["jepa_duration_cycles"]
    out = tuple(int(v) for v in values)
    if any(float(v) != float(o) or o < 1 for v, o in zip(values, out)):
        raise ValueError("training durations must be positive whole model steps")
    return out


def training_windows(space: WindowSpace, *, seed: int, step: int, batch: int, durations: Sequence[int]) -> list[dict]:
    rng = step_rng(seed, step, TRAIN_STREAM)
    for d in durations:
        if space.total(d) < 1:
            raise ValueError(f"no training window of {d} model steps")
    out = []
    for _ in range(batch):
        d = int(durations[int(rng.integers(len(durations)))])
        item, s = space.locate(d, int(rng.integers(space.total(d))))
        out.append(dict(id=window_id(item, d, s), item=item, duration=d, start=s))
    return out


def training_clips(space: WindowSpace, *, seed: int, step: int, batch: int) -> list[dict]:
    rng = step_rng(seed, step, CLIP_STREAM)
    span = CLIP_ROWS - 1
    if space.total(span) < 1:
        raise ValueError(f"no {CLIP_ROWS}-row clip")
    out = []
    for _ in range(batch):
        item, s = space.locate(span, int(rng.integers(space.total(span))))
        out.append(dict(id=clip_id(item, s), item=item, start=s, rows=CLIP_ROWS))
    return out


def selection_windows(env: ev.EnvSpec, space: WindowSpace, durations: Sequence[int],
                      per_duration: int = SELECTION_WINDOWS_PER_DURATION) -> list[dict]:
    """冻结的选择集窗口：按时长升序，每个时长内按哈希序（见文件头）。"""
    out = []
    for d in sorted(durations):
        cands = []
        for item in space.items:
            for s in range(max(item.rows - d, 0)):
                wid = window_id(item, d, s)
                cands.append((hashlib.sha256(f"{SELECTION_SALT}|{env.name}|{d}|{wid}".encode()).hexdigest(), wid, item, s))
        cands.sort(key=lambda c: (c[0], c[1]))
        if not cands:
            raise ValueError(f"the selection split has no window of {d} model steps")
        out += [dict(id=wid, item=item, duration=d, start=s) for _, wid, item, s in cands[:per_duration]]
    return out


def list_sha256(windows: Sequence[dict]) -> str:
    return hashlib.sha256("\n".join(w["id"] for w in windows).encode()).hexdigest()

"""CTX：给读出来的观测挂上下文（po_jepa.scene_context 模块说明五）。

cache.py 的源码被锁定（tests/test_addon_long_window.py），所以上下文帧不在 cache.read_window 里读，而在这里另读同一份已核验的缓存
（cache._read_complete_cache：同一组 SHA、形状、来源核对，同进程内复用核验结果）。开关关着时这里的函数什么都不做，读到的窗口和以前
逐位相同。

一条观测（起点 tick t0）的上下文：
  frames  = 缓存特征 raw_z[t0−K … t0−1]（float16 缓存在这里转回 float32，和 cache.read_window 同一种转换），t0 − K + j < 0 的帧补 0；
  actions = 下达动作在 tick t0−K+j 上的取值（manifest 里登记的 controls，单位和模型侧动作相同：仿真场景 scale 1、offset 0）；
  valid   = 第 j 个转移（帧 j → 帧 j+1）两端都是真实帧，即 t0 − K + j ≥ 0；
  time_origin = t0（控制周期 = tick）。
只读起点及以前的帧和已下达的动作，不读未来帧、目标或任何仿真真值。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from po_jepa.scene_context import SceneObservation, attach

from . import cache


def scene_settings() -> tuple[int, bool] | None:
    """当前变体的 (上下文帧数 K, 时间开关)；两个都关时 None。"""
    from . import checks
    variant = checks.v7_variant() if checks.is_v7() else {}
    if not checks.scene_on(variant):
        return None
    return int(variant.get("scene_context", "0")), variant.get("time_input") == "on"


def tick_actions(manifest: dict) -> np.ndarray:
    """manifest 登记的分段常值下达动作 → 逐 tick 的动作 [ticks, m] float64（半开段 [start, end)）。"""
    c = manifest["controls"]
    starts = np.asarray(c["starts_ticks"], dtype=np.int64)
    ends = np.asarray(c["ends_ticks"], dtype=np.int64)
    values = np.asarray(c["values"], dtype=np.float64)
    if (starts.ndim != 1 or starts.shape != ends.shape or values.shape[0] != starts.shape[0] or starts[0] != 0
            or not np.array_equal(starts[1:], ends[:-1]) or (ends <= starts).any()):
        raise ValueError("registered controls must tile [0, horizon) with contiguous half-open segments")
    return np.repeat(values, ends-starts, axis=0)


def observation_for(path: Path, start_tick: int, frames: int, *, device: str) -> SceneObservation:
    """一条观测的上下文（模块说明）。frames = 0 时只有时间原点（只开时间输入）。"""
    if type(start_tick) is not int or start_tick < 0 or type(frames) is not int or frames < 0:
        raise ValueError("start tick and context frames must be nonnegative integers")
    origin = torch.tensor([float(start_tick)], dtype=torch.float64)
    if frames == 0:
        return SceneObservation(None, None, None, origin)
    from . import context_cache
    raw, manifest, _ = context_cache.complete(Path(path))   # CTX32：登记上下文数据集读 65 步缓存，其余和以前相同
    from po_jepa import datasets
    if datasets.registered_context() and start_tick < frames:
        raise ValueError("registered-context windows carry a complete context: the start tick must be at least the context length")
    if start_tick >= raw.shape[0]:
        raise ValueError("start tick outside the cached trajectory")
    actions = tick_actions(manifest)
    first = start_tick-frames
    ticks = np.arange(first, start_tick)
    present = ticks >= 0
    act = np.zeros((frames, actions.shape[1]), dtype=np.float32)
    act[present] = actions[ticks[present]].astype(np.float32)
    with torch.inference_mode(False), torch.no_grad():
        if first >= 0:
            # PERF1: every context frame is cached (always so for registered-context data): one contiguous read of the
            # cached float16 frames, sent to the device as float16 and widened there to float32. float16 -> float32 is
            # exact, so the frames are bit-identical to the former host-side float32 copy, at half the transfer and
            # without the extra device copy
            block = torch.from_numpy(np.array(raw[first:start_tick], copy=True))
            frames_t = block.unsqueeze(0).to(device=device).to(dtype=torch.float32, copy=True)
        else:
            context = np.zeros((frames,)+raw.shape[1:], dtype=np.float32)
            if present.any():
                context[present] = np.array(raw[ticks[present]], dtype=np.float32, copy=True)
            frames_t = torch.from_numpy(context).unsqueeze(0).to(device).clone()
        value = SceneObservation(frames_t,
                                 torch.from_numpy(act).unsqueeze(0).to(device).clone(),
                                 torch.from_numpy(present).unsqueeze(0).to(device).clone(), origin)
    return value


def attach_window(path: Path, window, start_tick: int) -> None:
    """开关打开时给一个 cache.CacheWindow 的起点帧挂上下文（原地设属性）；关时什么都不做。"""
    settings = scene_settings()
    if settings is None:
        return
    raw = window.inputs.raw_z
    attach(raw, observation_for(path, start_tick, settings[0], device=str(raw.device)))

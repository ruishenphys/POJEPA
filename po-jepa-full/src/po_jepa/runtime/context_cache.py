"""CTX32：登记上下文数据集（datasets.registered_context：规律审计系统的 horizon=64 数据集和 v1.3 日程的 horizon=64 双井、单摆，
65 个特征步）的训练、验证、测试窗口读取。

cache.py 的读法一个字不改（S18a 钉了它的 SHA）：它写死 33 帧、起点 0…20。长时程缓存的核验已有 long_cache.read_complete
（核法逐条照抄 cache，只有帧数换成 horizon + 1）和 long_cache.window_controls（下达动作按 systems.LongControls 核）。这里只是
cache.read_window 的登记上下文版，组装同一个 cache.CacheWindow：

- read_window(path, start_tick=t0, duration_cycles=T, expected_split, device)：t0 是 [32, 56] 的整数（datasets.start_tick_bounds），
  T ∈ {1, 2, 3, 4, 8, 12, 16, 32}（前六个和 cache.read_window 相同，16、32 是考试时长），t0 + T ≤ 64。起点帧是特征步 t0，目标是特征步 t0 + T，
  动作裁到 [t0, t0 + T)。只读这两步，不读上下文帧（上下文由 scene_data.attach_window 另挂，模型开关关着时不读）。
- complete(path)：当前数据集的整条已核验缓存 (raw [H+1,N,E] memmap, manifest, manifest_sha)——登记上下文数据集走
  long_cache.read_complete，其余走 cache._read_complete_cache（和以前相同）。
- window(path, ...)：按当前数据集分派 read_window / cache.read_window。训练、验证（data.load_windows）、测试
  （evaluation._load_test_window）和 jepa_wm_small 的片段（ac_training.load_clips）都经这里；别的数据集逐位不变。

时间索引（规格书 §3.8，physlaw.time_index）：帧 I_t 是 tick t 的状态，特征步 z_t 只含 tick ≤ t 的画面，动作 u_t 作用在 [t, t+1)。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from po_jepa import datasets
from po_jepa.geometry import regular_grid

from . import cache, long_cache

DURATIONS = (1., 2., 3., 4., 8., 12., 16., 32.)
# 1…12 和 cache.read_window 相同；16、32 是第二阶段（预登记 v2.0 §12.2）的考试时长，只在登记上下文数据集上有（终点 ≤ 64，
# 所以 T = 16 的起点是 32、38、44，T = 32 的起点只有 32；datasets.legal_starts）


def complete(path: Path):
    """当前数据集的整条已核验缓存（模块说明）。"""
    if datasets.registered_context():
        return long_cache.read_complete(Path(path))
    return cache._read_complete_cache(Path(path))


def check_window(start_tick, duration_cycles) -> int:
    """核登记上下文数据集的窗口，返回终点 tick。"""
    first, last = datasets.start_tick_bounds()
    horizon = datasets.active().knobs.horizon
    if not datasets.registered_context():
        raise ValueError(f"{datasets.active().tag} is not a registered-context dataset: use cache.read_window")
    if type(start_tick) is not int or not first <= start_tick <= last:
        raise ValueError(f"registered-context start must be an integer tick in [{first},{last}] "
                         f"(the {datasets.REGISTERED_CONTEXT_TICKS}-tick context must lie inside the trajectory)")
    if type(duration_cycles) not in (int, float) or duration_cycles not in DURATIONS:
        raise ValueError("supervised endpoint must use an allowed integer duration")
    end = int(start_tick+duration_cycles)
    if end > horizon:
        raise ValueError(f"window [{start_tick},{end}] runs past the horizon {horizon}")
    return end


def read_window(path: Path, *, start_tick: int, duration_cycles: float, expected_split: str, device: str) -> cache.CacheWindow:
    """cache.read_window 的登记上下文版（模块说明）。"""
    end = check_window(start_tick, duration_cycles)
    raw, m, manifest_sha = long_cache.read_complete(Path(path))
    if m["split"] != expected_split:
        raise ValueError("cross-split cache/window request")
    with torch.inference_mode(False), torch.no_grad():
        # 和 cache.read_window 同一种复制和 float16 → float32 转换
        z = torch.from_numpy(np.array(raw[start_tick:start_tick+1], dtype=np.float32, copy=True)).to(device).clone()
        target = torch.from_numpy(np.array(raw[end:end+1], dtype=np.float32, copy=True)).to(device).clone()
        duration = torch.tensor([float(duration_cycles)], dtype=torch.float64, device="cpu")
        observed = torch.tensor([start_tick*.25], dtype=torch.float64, device="cpu")
        controls = long_cache.window_controls(m, start_tick, float(duration_cycles), device)
        inputs = cache.WindowInput(z, controls, duration, regular_grid(16, 16), observed,
                                   m["frames"][start_tick]["image_sha256"], m["trajectory_id"], m["split"])
        label = cache.WindowTarget(target, torch.tensor([end*.25], dtype=torch.float64, device="cpu"),
                                   m["frames"][end]["image_sha256"])
    provenance = dict(actual_manifest_sha256=manifest_sha, generation=m["generation"], preprocess_sha256=m["preprocess_sha256"],
                      observation_variant=m["observation_variant"])
    return cache.CacheWindow(inputs, label, provenance)


def window(path: Path, *, start_tick: int, duration_cycles: float, expected_split: str, device: str) -> cache.CacheWindow:
    """按当前数据集分派：登记上下文数据集 read_window，其余 cache.read_window（参数原样传，逐位不变）。"""
    reader = read_window if datasets.registered_context() else cache.read_window
    return reader(Path(path), start_tick=start_tick, duration_cycles=duration_cycles, expected_split=expected_split, device=device)

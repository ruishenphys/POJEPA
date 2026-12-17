"""jepa-wms 三个环境的原生数据：下载核对、安全解包、读取、上游划分复刻、按模型步切行（docs/segments/WMS.md §3）。

原生格式（DINO-WM 的数据，jepa-wms @ 13cf1d9 原样读取；都在 envs.ENVS 里登记）：
  - Push-T `pusht_noise/{train,val}/`：states.pth [N,Tmax,5]、velocities.pth [N,Tmax,2]、rel_actions.pth [N,Tmax,2]、
    seq_lengths.pkl（numpy int64 标量的列表）、obses/episode_XXX.mp4（224×224，帧数 = 序列长）；
  - Wall `wall_single/`：states.pth [N,50,2]、actions.pth [N,50,2]、obses/episode_XXX.pth float32 [51,3,224,224]；
  - PointMaze `point_maze/`：states.pth [N,100,4]、actions.pth [N,100,2]、seq_lengths.pth [N]、obses/episode_XXX.pth uint8 [100,224,224,3]。
约定和上游相同：第 t 帧对应第 t 个状态，第 t 个动作把状态从 t 推到 t+1；一条序列长 T 时只用第 0…T−1 帧（Wall 多出的第 51 帧不用）。

安全：`.pth` 一律 `torch.load(weights_only=True)`；`seq_lengths.pkl` 用只认 numpy 标量和 dtype 的受限反序列化；
zip 解包拒绝绝对路径、`..` 和符号链接，只解 `<root>/` 下的文件（跳过 `.huggingface/` 缓存）。
"""

from __future__ import annotations

import hashlib
import io
import pickle
import shutil
import stat
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Sequence

import numpy as np
import torch

from po_jepa.wms import envs as ev

CHUNK = 1 << 20


# ---------------------------------------------------------------- 下载、核对、解包

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify_archive(env: ev.EnvSpec, path: Path) -> None:
    """大小和 SHA256 都要等于登记值，否则报错（不解包）。"""
    path = Path(path)
    size = path.stat().st_size
    if size != env.archive_size:
        raise ValueError(f"{path}: size {size} != registered {env.archive_size} for {env.name}")
    sha = file_sha256(path)
    if sha != env.archive_sha256:
        raise ValueError(f"{path}: sha256 {sha} != registered {env.archive_sha256} for {env.name}")


def download(env: ev.EnvSpec, dest_dir: Path, *, opener=urllib.request.urlopen) -> Path:
    """从 OSF 下载 `env.archive` 到 dest_dir（先写 .part，核对通过才改名）；已有且核对通过就不下。"""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir/env.archive
    if final.exists():
        verify_archive(env, final)
        return final
    part = final.with_name(final.name + ".part")
    with opener(env.download_url()) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out, CHUNK)
    try:
        verify_archive(env, part)
    except ValueError:
        part.unlink(missing_ok=True)
        raise
    part.replace(final)
    return final


def _member_target(root: str, name: str) -> PurePosixPath | None:
    """zip 成员名 → 相对路径；不在 `<root>/` 下或在 `.huggingface/` 下的返回 None；不安全的名字报错。"""
    if "\\" in name:
        raise ValueError(f"zip member {name!r} uses backslashes")
    p = PurePosixPath(name)
    # 冒号在任何一级都拒绝：Windows 上 "C:" 或 "C:x" 这样的分量会被当成盘符，把路径带出解压目录
    if p.is_absolute() or ".." in p.parts or any(":" in part for part in p.parts):
        raise ValueError(f"unsafe zip member {name!r}")
    if not p.parts or p.parts[0] != root or ".huggingface" in p.parts:
        return None
    return p


def _checked_output(data_root: Path, root: str, rel: PurePosixPath) -> Path:
    """成员的落盘路径；解析掉已有的符号链接和 junction 后必须还在 data_root/<root>/ 里面，否则报错。"""
    out = Path(data_root).joinpath(*rel.parts)
    base, real = (Path(data_root)/root).resolve(), out.resolve()
    if real != base and base not in real.parents:
        raise ValueError(f"zip member {rel.as_posix()!r} would be written outside {base}")
    return out


def extract(env: ev.EnvSpec, archive: Path, data_root: Path) -> Path:
    """核对后把 `<root>/` 下的文件解到 data_root/<root>/；已解完（有完成标记且标记里的 SHA 对）就跳过。"""
    archive, data_root = Path(archive), Path(data_root)
    verify_archive(env, archive)
    target_root = data_root/env.root
    marker = target_root/".extracted.sha256"
    if marker.exists() and marker.read_text().strip() == env.archive_sha256:
        return target_root
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            rel = _member_target(env.root, info.filename)
            if rel is None:
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"zip member {info.filename!r} is a symlink")
            out = _checked_output(data_root, env.root, rel)
            if info.is_dir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
    marker.write_text(env.archive_sha256 + "\n")
    return target_root


# ---------------------------------------------------------------- 安全读取

class _NumpyScalarUnpickler(pickle.Unpickler):
    """只允许 numpy 标量和 dtype（Push-T 的 seq_lengths.pkl 是 numpy int64 标量的列表）。"""

    ALLOWED = {("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"global {module}.{name} is not allowed in seq_lengths.pkl")
        if name == "dtype":
            return np.dtype
        from numpy._core import multiarray
        return multiarray.scalar


def load_seq_lengths_pkl(path: Path) -> list[int]:
    value = _NumpyScalarUnpickler(io.BytesIO(Path(path).read_bytes())).load()
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected a list of lengths")
    out = []
    for v in value:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{path}: non-integer length {v!r}")
        out.append(int(v))
    return out


def load_tensor(path: Path) -> torch.Tensor:
    t = torch.load(Path(path), weights_only=True, map_location="cpu")
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"{path}: expected one tensor, got {type(t).__name__}")
    return t


# ---------------------------------------------------------------- 一个目录（一组轨迹）的数组

@dataclass(frozen=True)
class Part:
    """一个原生目录里的全部轨迹：states float64 [N,Tmax,S]、actions float64 [N,Tmax,2]（文件里的值，未除尺度、未归一）、
    lengths int [N]、目录（读画面用）。"""

    directory: Path
    states: np.ndarray
    actions: np.ndarray
    lengths: np.ndarray


def load_part(env: ev.EnvSpec, directory: Path) -> Part:
    directory = Path(directory)
    states = load_tensor(directory/"states.pth").double().numpy()
    actions = load_tensor(directory/env.action_file).double().numpy()
    if env.name == "pusht":
        velocities = load_tensor(directory/"velocities.pth").double().numpy()
        states = np.concatenate([states, velocities], -1)          # pusht_dset.py with_velocity=True
        lengths = np.asarray(load_seq_lengths_pkl(directory/"seq_lengths.pkl"), dtype=np.int64)
    elif env.name == "pointmaze":
        lengths = load_tensor(directory/"seq_lengths.pth").long().numpy()
    else:                                                          # wall：get_seq_length = actions.shape[1]
        lengths = np.full(states.shape[0], actions.shape[1], dtype=np.int64)
    n = states.shape[0]
    if states.ndim != 3 or states.shape[-1] != len(env.state_names):
        raise ValueError(f"{directory}: states {states.shape} do not have {len(env.state_names)} channels")
    if actions.shape[:2] != states.shape[:2] or actions.shape[-1] != 2:
        raise ValueError(f"{directory}: actions {actions.shape} do not match states {states.shape}")
    if lengths.shape != (n,) or lengths.min() < 1 or lengths.max() > states.shape[1]:
        raise ValueError(f"{directory}: lengths out of range")
    for i in range(n):
        t = int(lengths[i])
        if not (np.isfinite(states[i, :t]).all() and np.isfinite(actions[i, :t]).all()):
            raise ValueError(f"{directory}: trajectory {i} has non-finite states or actions")
    return Part(directory, states, actions, lengths)


def read_frames(env: ev.EnvSpec, directory: Path, index: int, length: int) -> np.ndarray:
    """第 index 条轨迹的前 length 帧，uint8 [length,224,224,3] RGB。
    Wall 的 float32 0–255（非整数）四舍五入到 uint8（我们的预处理吃 uint8；最大误差 0.5/255，WMS.md §2）。"""
    path = Path(directory)/"obses"/f"episode_{index:03d}.{'mp4' if env.frames == 'mp4' else 'pth'}"
    if env.frames == "mp4":
        import cv2
        cap = cv2.VideoCapture(str(path))
        frames = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        if not frames:
            raise ValueError(f"{path}: no frames decoded")
        out = np.stack(frames)
    elif env.frames == "pth_tchw_float":
        t = load_tensor(path)
        # same rejections as before, reported separately: only a non-finite value says "finite" (ACTS1 message rule)
        if t.ndim != 4 or t.shape[1] != 3:
            raise ValueError(f"{path}: expected float [T,3,H,W]")
        if not torch.isfinite(t).all():
            raise ValueError(f"{path}: frames contain non-finite values")
        if t.min() < 0 or t.max() > 255:
            raise ValueError(f"{path}: expected frame values in [0,255]")
        out = t.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()
    elif env.frames == "pth_thwc_uint8":
        t = load_tensor(path)
        if t.dtype != torch.uint8 or t.ndim != 4 or t.shape[-1] != 3:
            raise ValueError(f"{path}: expected uint8 [T,H,W,3]")
        out = t.numpy()
    else:
        raise ValueError(f"unknown frame format {env.frames!r}")
    if out.shape[0] < length or out.shape[1:] != (ev.FRAME_SIZE, ev.FRAME_SIZE, 3):
        raise ValueError(f"{path}: frames {out.shape} but the trajectory needs {length} frames of "
                         f"{ev.FRAME_SIZE}×{ev.FRAME_SIZE}×3")
    return np.ascontiguousarray(out[:length])


def resize_to_encoder(frames: np.ndarray) -> np.ndarray:
    """uint8 [T,224,224,3] → uint8 [T,256,256,3]：双线性（align_corners=False，antialias）后四舍五入。"""
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must be uint8 [T,H,W,3]")
    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).double()
    y = torch.nn.functional.interpolate(x, size=(ev.ENCODER_SIZE, ev.ENCODER_SIZE), mode="bilinear",
                                        align_corners=False, antialias=True)
    return y.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()


# ---------------------------------------------------------------- 划分

def upstream_random_split(n: int, *, seed: int = ev.UPSTREAM_SPLIT_SEED,
                          ratio: float = ev.UPSTREAM_SPLIT_RATIO) -> tuple[list[int], list[int]]:
    """复刻上游 traj_dset.split_traj_datasets：randperm(n, Generator().manual_seed(seed))，前 int(ratio·n) 个训练、其余验证。"""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    k = int(ratio*n)
    return order[:k], order[k:]


def selection_subset(env: ev.EnvSpec, train: Sequence[int]) -> list[int]:
    """从上游训练集里按 sha256(salt|环境|编号) 排序取前 round(5%·n) 条做选点集（和顺序无关、确定）。"""
    key = lambda i: hashlib.sha256(f"{ev.SELECTION_SALT}|{env.name}|{int(i)}".encode()).hexdigest()
    k = int(round(ev.SELECTION_FRACTION*len(train)))
    return sorted(sorted(train, key=key)[:k])


@dataclass(frozen=True)
class Splits:
    """轨迹编号用 (part, index)：part 是原生目录名（Push-T 'train'/'val'，其余 'all'）。
    train = 上游训练集减选点集；selection = 选点集（只用于选检查点）；planning = 上游验证集（Push-T 抽规划目标）。"""

    train: tuple[tuple[str, int], ...]
    selection: tuple[tuple[str, int], ...]
    planning: tuple[tuple[str, int], ...]


def splits(env: ev.EnvSpec, sizes: dict[str, int]) -> Splits:
    if env.layout == "folders":
        up_train = list(range(sizes["train"]))
        sel = selection_subset(env, up_train)
        chosen = set(sel)
        return Splits(tuple(("train", i) for i in up_train if i not in chosen), tuple(("train", i) for i in sel),
                      tuple(("val", i) for i in range(sizes["val"])))
    up_train, up_val = upstream_random_split(sizes["all"])
    sel = selection_subset(env, up_train)
    chosen = set(sel)
    return Splits(tuple(("all", i) for i in sorted(up_train) if i not in chosen), tuple(("all", i) for i in sel),
                  tuple(("all", i) for i in sorted(up_val)))


def part_dirs(env: ev.EnvSpec, data_root: Path) -> dict[str, Path]:
    base = Path(data_root)/env.root
    return {"train": base/"train", "val": base/"val"} if env.layout == "folders" else {"all": base}


# ---------------------------------------------------------------- 按模型步切行、动作段

def row_frames(length: int, phase: int) -> np.ndarray:
    """相位 p 的行：第 p, p+5, p+10, … 帧（不超过 length−1）。不足一行时返回空。"""
    if not 0 <= phase < ev.FRAMESKIP:
        raise ValueError(f"phase must be in [0, {ev.FRAMESKIP})")
    return np.arange(phase, length, ev.FRAMESKIP, dtype=np.int64)


def previous_frames(frames: np.ndarray) -> np.ndarray:
    """两帧编码的前一帧：f − FRAMESKIP；f < FRAMESKIP 时用 f 本身（没有前一帧，和环境 reset 时重复首帧一致）。"""
    prev = frames - ev.FRAMESKIP
    return np.where(prev >= 0, prev, frames)


def model_actions(env: ev.EnvSpec, actions_file: np.ndarray) -> np.ndarray:
    """文件里的动作 → 模型侧归一化动作 u = (a/scale − mean)/std（float64，形状不变）。"""
    a = np.asarray(actions_file, dtype=np.float64)/env.action_scale
    return (a - np.asarray(env.action_mean))/np.asarray(env.action_std)


def interval_actions(actions_file: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """第 k 行到第 k+1 行之间的 FRAMESKIP 个环境步动作（文件里的值）：[K−1, FRAMESKIP, 2]，第 j 段 = actions[f_k + j]。"""
    frames = np.asarray(frames, dtype=np.int64)
    if frames.size and np.any(np.diff(frames) != ev.FRAMESKIP):
        raise ValueError("rows must be FRAMESKIP env steps apart")
    idx = frames[:-1, None] + np.arange(ev.FRAMESKIP)[None]
    return np.asarray(actions_file)[idx]

"""jepa-wms 三个环境：准备（划分、动作、状态 → 无 pickle 的 npz）和编码（画面 → 特征），docs/segments/WMS.md §3、§4。

目录（<out> 是 --out-root）：
  <out>/<env>/prepared/index.json      登记：环境常数、数据包 SHA、源文件 SHA、三个划分、各目录序列长
  <out>/<env>/prepared/<part>.npz      states float64 [N,Tmax,S]、actions_file float64 [N,Tmax,2]、
                                       actions_model float64 [N,Tmax,2]（上游归一化）、lengths int64 [N]
  <out>/<env>/<编码器>/features/<part>-<编号5位>-p<相位>.npy   float16 [K,256,1408]，第 k 行是第 p+5k 帧
  <out>/<env>/<编码器>/features/<同名>.json                     行数、帧号、前一帧号、文件 SHA、逐行 SHA、画面 SHA、编码器身份
  <out>/<env>/<编码器>/_complete/<划分>-shard<i>of<n>.json      这一片做完的记录（列出每条的 JSON SHA）
  <out>/<env>/<编码器>/MANIFEST.<划分>.json                    全部片做完后 `manifest` 合成

编码器：`--encoder vjepa2|vjepa21`。建编码器走 ENC21 的公共函数 `po_jepa.encoders.load_frozen / frozen_encoder / identity`；
那个模块合入前只有 vjepa2（和 plan_v7 的构建逐字相同）和 `--fake-encoder`（CPU 流程测试）。
两帧（tubelet=pair，Push-T、PointMaze）第 k 行 = tubelet(第 f_k−5 帧, 第 f_k 帧)，f_k < 5 时两张都用第 f_k 帧；
单帧复制（Wall）第 k 行 = 第 f_k 帧复制两份。

  python -m po_jepa.wms.encode prepare  --env pusht --data-root D --out-root O
  python -m po_jepa.wms.encode encode   --env pusht --data-root D --out-root O --split train --encoder vjepa21 \\
      --upstream-root <vjepa2@204698b> --checkpoint <权重> [--shard 0/4] [--device cuda:0]
  python -m po_jepa.wms.encode manifest --env pusht --out-root O --split train --encoder vjepa21 --shards 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from po_jepa.droid import features as dfeat
from po_jepa.runtime import cache
from po_jepa.wms import data as wd
from po_jepa.wms import envs as ev

INDEX_SCHEMA = "wms_prepared_index_v1"
FEATURE_SCHEMA = "wms_features_v1"
COMPLETE_SCHEMA = "wms_encode_complete_v1"
MANIFEST_SCHEMA = "wms_feature_manifest_v1"
SPLITS = ("train", "selection", "planning")
ENCODERS = ("vjepa2", "vjepa21")
FAKE = "fake"
SOURCES = ("src/po_jepa/wms/envs.py", "src/po_jepa/wms/data.py", "src/po_jepa/wms/encode.py")
ROOT = Path(__file__).resolve().parents[3]


def source_hashes() -> dict:
    return {name: cache.file_sha(ROOT/name) for name in SOURCES}


def _json_sha(value: dict) -> str:
    return hashlib.sha256(cache._json_bytes(value)).hexdigest()


def write_json_replace(path: Path, value: dict) -> None:
    """和 cache._write_json 同样的字节（排序键、缩进 2），但允许覆盖（重跑 prepare、续跑后重写完成记录）：先写 .partial 再改名。"""
    path = Path(path)
    temp = path.with_name(path.name + ".partial")
    temp.write_bytes(cache._json_bytes(value))
    temp.replace(path)


# ---------------------------------------------------------------- 准备

def prepared_dir(out_root: Path, env: ev.EnvSpec) -> Path:
    return Path(out_root)/env.name/"prepared"


def prepare(env: ev.EnvSpec, data_root: Path, out_root: Path) -> dict:
    """读原生目录，写 <part>.npz 和 index.json（字节固定）。数据包必须已按登记 SHA 解好（data.extract 的完成标记）。"""
    marker = Path(data_root)/env.root/".extracted.sha256"
    if not marker.exists() or marker.read_text().strip() != env.archive_sha256:
        raise SystemExit(f"{Path(data_root)/env.root} 不是按登记 SHA 解好的 {env.archive}（先跑 data 的 download/extract）")
    out = prepared_dir(out_root, env)
    out.mkdir(parents=True, exist_ok=True)
    parts, sizes, files = {}, {}, {}
    for part, directory in wd.part_dirs(env, data_root).items():
        p = wd.load_part(env, directory)
        parts[part] = p
        sizes[part] = int(p.states.shape[0])
        names = ["states.pth", env.action_file] + (["velocities.pth", "seq_lengths.pkl"] if env.name == "pusht" else
                                                    ["seq_lengths.pth"] if env.name == "pointmaze" else [])
        files[part] = {n: wd.file_sha256(directory/n) for n in names}
        npz = out/f"{part}.npz"
        tmp = npz.with_name(npz.name + ".tmp.npz")
        np.savez(tmp, states=p.states, actions_file=p.actions, actions_model=wd.model_actions(env, p.actions),
                 lengths=p.lengths)
        tmp.replace(npz)
    sp = wd.splits(env, sizes)
    spec = ev.control_spec(env)
    for part, p in parts.items():                     # 数据里的动作都要在 ControlSpec 的界内（±ACTION_BOUND_SIGMA）
        for i in range(p.states.shape[0]):
            a = p.actions[i, :int(p.lengths[i])]/env.action_scale
            if np.any(a < np.asarray(spec.lower_bounds)) or np.any(a > np.asarray(spec.upper_bounds)):
                raise ValueError(f"{env.name} {part}/{i}: action outside the ±{ev.ACTION_BOUND_SIGMA:g}σ control bounds")
    rows = {name: int(sum(len(wd.row_frames(int(parts[part].lengths[i]), ph)) for part, i in getattr(sp, name)
                              for ph in range(env.phases))) for name in SPLITS}
    index = dict(
        schema=INDEX_SCHEMA, env=env.name, upstream_commit=ev.UPSTREAM_COMMIT, archive=env.archive,
        archive_sha256=env.archive_sha256, frameskip=ev.FRAMESKIP, tubelet=env.tubelet, phases=env.phases,
        action_scale=env.action_scale, action_mean=list(env.action_mean), action_std=list(env.action_std),
        state_names=list(env.state_names), interval_seconds=env.interval_seconds, sizes=sizes,
        lengths={part: [int(x) for x in p.lengths] for part, p in parts.items()},
        source_files=files, npz_sha256={part: cache.file_sha(out/f"{part}.npz") for part in parts},
        splits={name: [[part, int(i)] for part, i in getattr(sp, name)] for name in SPLITS},
        split_rule=(f"upstream {'train/val folders' if env.layout == 'folders' else 'randperm seed %d, first int(%g n) train' % (ev.UPSTREAM_SPLIT_SEED, ev.UPSTREAM_SPLIT_RATIO)}; "
                    f"selection = first round({ev.SELECTION_FRACTION} n) upstream-train ids by sha256('{ev.SELECTION_SALT}|env|id'); "
                    f"planning = upstream val"),
        feature_rows=rows, feature_bytes={k: v*dfeat.TOKENS*dfeat.WIDTH*2 for k, v in rows.items()},
        wms_sources=source_hashes())
    write_json_replace(out/"index.json", index)
    return index


def read_index(out_root: Path, env: ev.EnvSpec) -> dict:
    path = prepared_dir(out_root, env)/"index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    if index.get("schema") != INDEX_SCHEMA or index.get("env") != env.name or index.get("archive_sha256") != env.archive_sha256:
        raise ValueError(f"{path}: not a prepared index for {env.name} at the registered archive")
    return index


# ---------------------------------------------------------------- 编码器

@dataclass
class RowEncoder:
    """encode(prev, cur)：两帧时 prev、cur 都是 uint8 [B,256,256,3]；单帧时 prev 是 None。返回 float32 [B,256,1408]。"""

    name: str
    pair: bool
    identity: dict
    encode: Callable[[np.ndarray | None, np.ndarray], np.ndarray]


def _fake_row_encoder(pair: bool) -> RowEncoder:
    from po_jepa import tubelet_probe
    sys.path.insert(0, str(ROOT/"tools"))
    import encode_v7
    tube = tubelet_probe.fake_tubelet_encoder()
    single = encode_v7._fake_encoder(torch)

    def encode(prev, cur):
        x = torch.from_numpy(np.ascontiguousarray(cur)).permute(0, 3, 1, 2).float()/255.
        if pair:
            p = torch.from_numpy(np.ascontiguousarray(prev)).permute(0, 3, 1, 2).float()/255.
            return tube(torch.stack((p, x), 2)).numpy().astype(np.float32)
        return single(x).numpy().astype(np.float32)
    return RowEncoder(FAKE, pair, {"name": FAKE, "note": "CPU flow test only"}, encode)


def _load_frozen(name: str, *, upstream_root: Path, checkpoint: Path, device: torch.device, pair: bool):
    """(冻结编码器, 身份 dict)。优先用 ENC21 的 po_jepa.encoders；没有这个模块时只接 vjepa2（和 plan_v7 的构建逐字相同）。"""
    from po_jepa import vjepa
    try:
        from po_jepa import encoders          # ENC21（线程“让正式管线支持 V-JEPA 2.1 编码”）
    except ImportError:
        encoders = None
    if encoders is not None:
        loaded = encoders.load_frozen(name, upstream_root=upstream_root, checkpoint=checkpoint)
        ident = encoders.identity(name)
        # 身份里不放权重文件的本机路径：同一份权重放在不同机器、不同目录，分片的身份必须相同（续跑和 manifest 都按身份核）
        report = {k: v for k, v in encoders.load_report_record(loaded).items() if k != "path"}
        if loaded.report.sha256 != ident.checkpoint_sha256:          # 和 encode_v7 同一条核对：权重必须是登记的那一份
            raise SystemExit(f"{name} 权重 SHA {loaded.report.sha256} 和登记的 {ident.checkpoint_sha256} 对不上")
        frozen = encoders.frozen_encoder(loaded, device=device, pair=pair)
        identity = dict(name=name, checkpoint_sha256=ident.checkpoint_sha256, publication=ident.publication,
                        description=ident.description, upstream_commit=vjepa.UPSTREAM_COMMIT,
                        preprocess_sha256=cache.v7_preprocess_sha256(), load_report=report)
        return frozen, identity
    if name != "vjepa2":
        raise SystemExit(f"--encoder {name} 要等 ENC21 的 po_jepa/encoders.py 合入；现在只有 vjepa2 和 --fake-encoder")
    from po_jepa import tubelet_probe
    arch = vjepa.EncoderArchitectureSpec(vjepa.UPSTREAM_COMMIT, "configs/train/vitg16/droid-256px-8f.yaml",
                                         "vit_giant_xformers", 256, 16, 2, 512, True, True, False, True, True, True)
    build = vjepa.build_encoder_architecture(upstream_root=upstream_root, architecture=arch, initialization_seed=0)
    loaded = vjepa.load_local_encoder(build, checkpoint=vjepa.LocalCheckpointSpec(
        checkpoint, cache.CHECKPOINT_SHA, cache.PUBLICATION, "target_encoder", ("module.", "backbone."), True, (), ()))
    frozen = (tubelet_probe.FrozenClipEncoder if pair else vjepa.FrozenFrameEncoder)(
        loaded, preprocess=cache.preprocess_spec(), encoder_device=device, autocast_dtype=None)
    identity = dict(name=name, checkpoint_sha256=cache.CHECKPOINT_SHA, publication=cache.PUBLICATION,
                    upstream_commit=vjepa.UPSTREAM_COMMIT, preprocess_sha256=cache.v7_preprocess_sha256())
    return frozen, identity


def build_row_encoder(name: str, *, pair: bool, fake: bool = False, upstream_root: Path | None = None,
                      checkpoint: Path | None = None, device: str = "cuda:0", batch: int = 32) -> RowEncoder:
    if fake:
        return _fake_row_encoder(pair)
    if name not in ENCODERS:
        raise ValueError(f"encoder must be one of {ENCODERS}")
    from po_jepa import vjepa
    frozen, identity = _load_frozen(name, upstream_root=upstream_root, checkpoint=checkpoint,
                                    device=torch.device(device), pair=pair)

    def preprocess(images: np.ndarray) -> torch.Tensor:
        # 和 encode_v7 同一规则：每张图前把同一个 CPU generator 重置到同一状态再单张预处理（256 输入时裁剪退回整帧）
        out = []
        for t in range(images.shape[0]):
            g = torch.Generator(device="cpu").manual_seed(0)
            out.append(vjepa.preprocess_rgb(torch.from_numpy(images[t:t+1]), spec=cache.preprocess_spec(), generator=g))
        return torch.cat(out)

    def encode(prev, cur):
        rows = []
        for s in range(0, cur.shape[0], batch):
            c = preprocess(cur[s:s+batch])
            if pair:
                rows.append(frozen.encode_clip(preprocess(prev[s:s+batch]), c).float().cpu())
            else:
                times = torch.zeros(c.shape[0], dtype=torch.float64)   # 时刻只是元数据，不进特征
                rows.append(frozen.encode_target(c, target_time_seconds=times).raw_z.float().cpu())
        return torch.cat(rows).numpy().astype(np.float32)
    return RowEncoder(name, pair, identity, encode)


# ---------------------------------------------------------------- 编码一条轨迹

def features_root(out_root: Path, env: ev.EnvSpec, encoder: str) -> Path:
    return Path(out_root)/env.name/encoder


def feature_stem(part: str, index: int, phase: int) -> str:
    return f"{part}-{index:05d}-p{phase}"


def frames_sha256(frames: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()


def encode_trajectory(env: ev.EnvSpec, encoder: RowEncoder, frames256: np.ndarray, phase: int) -> tuple[np.ndarray, dict]:
    """frames256：这条轨迹的全部帧（uint8 [T,256,256,3]，已放大）。返回 (float32 [K,256,1408], 帧号信息)。"""
    rows = wd.row_frames(frames256.shape[0], phase)
    if rows.size == 0:
        raise ValueError("trajectory too short for this phase")
    if encoder.pair != (env.tubelet == "pair"):
        raise ValueError(f"{env.name} uses tubelet={env.tubelet}, the encoder was built with pair={encoder.pair}")
    if encoder.pair:
        prev = wd.previous_frames(rows)
        z = encoder.encode(frames256[prev], frames256[rows])
    else:
        prev = rows
        z = encoder.encode(None, frames256[rows])
    if z.shape != (rows.size, dfeat.TOKENS, dfeat.WIDTH) or z.dtype != np.float32:
        raise ValueError(f"encoder returned {z.dtype} {z.shape}, expected float32 {(rows.size, 256, 1408)}")
    return z, {"frames": [int(f) for f in rows], "prev_frames": [int(f) for f in prev]}


RESIZE_NOTE = "bilinear align_corners=False antialias, 224→256, round to uint8"


def expected_record(env: ev.EnvSpec, *, split: str, part: str, idx: int, phase: int, length: int,
                    encoder_identity: dict) -> dict:
    """一条特征的记录里由“当前任务”决定的字段：轨迹身份、长度、帧号、形状、压缩包、编码器、生成源码。
    写记录、续跑时认旧记录、合成 manifest 都用这一份，所以旧产物只有和当前任务逐项相同才会被接受。"""
    rows = wd.row_frames(length, phase)
    prev = wd.previous_frames(rows) if env.tubelet == "pair" else rows
    return dict(schema=FEATURE_SCHEMA, env=env.name, part=part, index=int(idx), phase=int(phase), split=split,
                length=int(length), tubelet=env.tubelet, frameskip=ev.FRAMESKIP, rows=int(rows.size),
                shape=[int(rows.size), dfeat.TOKENS, dfeat.WIDTH], dtype=dfeat.STORAGE_DTYPE,
                frames=[int(f) for f in rows], prev_frames=[int(f) for f in prev],
                archive_sha256=env.archive_sha256, encoder=encoder_identity, resize=RESIZE_NOTE,
                wms_sources=source_hashes())


def record_problem(record: dict, expected: dict, npy: Path, *, obs_sha: str | None = None) -> str | None:
    """已有的一条特征（记录 + npy）和当前任务对不上的第一处；都对上返回 None。
    核：expected 的每个字段、逐行 SHA 的条数、原图文件 SHA（给了才核）、npy 在不在、头里的 dtype 和形状、整份文件的 SHA。"""
    expected = json.loads(cache._json_bytes(expected))          # 和落盘的记录同一种表示（元组变列表、Path 变字符串）
    for key, want in expected.items():
        if record.get(key) != want:
            return f"{key} 是 {record.get(key)!r}，当前任务应为 {want!r}"
    row_sha = record.get("row_sha256")
    if not isinstance(row_sha, list) or len(row_sha) != expected["rows"]:
        return f"row_sha256 应有 {expected['rows']} 条"
    if obs_sha is not None and record.get("obs_file_sha256") != obs_sha:
        return "原图文件的 SHA 和记录不同"
    if not npy.exists():
        return f"缺 {npy.name}"
    try:
        arr = np.load(npy, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        return f"{npy.name} 读不了：{error}"
    if str(arr.dtype) != expected["dtype"] or list(arr.shape) != expected["shape"]:
        return f"{npy.name} 是 {arr.dtype} {list(arr.shape)}，应为 {expected['dtype']} {expected['shape']}"
    del arr
    if cache.file_sha(npy) != record.get("file_sha256"):
        return f"{npy.name} 的文件 SHA 和记录不同"
    return None


def _read_record(js: Path) -> dict | None:
    """读一条记录；没有或不是合法 JSON 对象返回 None（JSON 最后才写，所以这等于“没做完”）。"""
    try:
        record = json.loads(js.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def encode_split(env: ev.EnvSpec, *, data_root: Path, out_root: Path, split: str, encoder: RowEncoder,
                 shard: tuple[int, int] = (0, 1), limit: int | None = None, replace_stale: bool = False) -> dict:
    """编码一个划分（按 (part, 编号) 排好后取第 i::n 条）的所有相位，可续跑。
    已有的一条只有和当前任务逐项相同（record_problem 返回 None，含原图文件 SHA）才跳过；没记录的照常编；
    有记录但对不上的（别的轨迹、旧长度或旧帧号、旧源码、npy 丢了或被改过）默认报错停下，replace_stale=True 时重编覆盖。"""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    index = read_index(out_root, env)
    items = [tuple(x) for x in index["splits"][split]]
    i, n = shard
    if not (0 <= i < n):
        raise ValueError("shard must be i/n with 0 <= i < n")
    mine = items[i::n] if limit is None else items[i::n][:limit]
    dirs = wd.part_dirs(env, data_root)
    root = features_root(out_root, env, encoder.name)
    fdir = root/"features"
    fdir.mkdir(parents=True, exist_ok=True)
    written = {}
    for part, idx in mine:
        length = int(index["lengths"][part][idx])
        obs = dirs[part]/"obses"/f"episode_{idx:03d}.{'mp4' if env.frames == 'mp4' else 'pth'}"
        obs_sha = wd.file_sha256(obs)
        expected = {p: expected_record(env, split=split, part=part, idx=idx, phase=p, length=length,
                                       encoder_identity=encoder.identity) for p in range(env.phases)}
        todo = []
        for p in range(env.phases):
            stem = feature_stem(part, idx, p)
            record = _read_record(fdir/f"{stem}.json")
            if record is None:
                todo.append(p)
                continue
            problem = record_problem(record, expected[p], fdir/f"{stem}.npy", obs_sha=obs_sha)
            if problem is None:
                continue
            if not replace_stale:
                raise SystemExit(f"{stem}：已有的特征和当前任务对不上（{problem}）。不会把它登记到当前 index 下；"
                                 f"确认要重编并覆盖就加 --replace-stale")
            todo.append(p)
        if todo:
            raw = wd.read_frames(env, dirs[part], idx, length)
            big = wd.resize_to_encoder(raw)
        for p in range(env.phases):
            stem = feature_stem(part, idx, p)
            npy, js = fdir/f"{stem}.npy", fdir/f"{stem}.json"
            if p not in todo:
                written[stem] = cache.file_sha(js)
                continue
            z, rows = encode_trajectory(env, encoder, big, p)
            stored, stats = dfeat.to_storage(z)
            used = sorted(set(rows["frames"]) | set(rows["prev_frames"]))
            if rows != {k: expected[p][k] for k in ("frames", "prev_frames")} or list(stored.shape) != expected[p]["shape"]:
                raise RuntimeError(f"{stem}: encoded rows do not match the expected record")

            def record_for(file_sha, stored=stored, stats=stats, used=used, want=expected[p]):
                return dict(**want, file_sha256=file_sha, row_sha256=dfeat.row_sha256(stored),
                            frames256_sha256=frames_sha256(big[used]), obs_file_sha256=obs_sha, storage=stats)
            _, written[stem] = dfeat.write_features(npy, js, stored, record_for)
    complete = dict(schema=COMPLETE_SCHEMA, env=env.name, split=split, encoder=encoder.name, shard=[i, n],
                    count=len(written), records=written, index_sha256=cache.file_sha(prepared_dir(out_root, env)/"index.json"),
                    limited=limit is not None)
    if limit is None:
        cdir = root/"_complete"
        cdir.mkdir(parents=True, exist_ok=True)
        write_json_replace(cdir/f"{split}-shard{i}of{n}.json", complete)
    return complete


def read_features(out_root: Path, env: ev.EnvSpec, encoder: str, part: str, index: int, phase: int,
                  rows: list[int] | None = None) -> np.ndarray:
    """读一条特征（float16 → float32），每读一行核这一行的 SHA。"""
    fdir = features_root(out_root, env, encoder)/"features"
    stem = feature_stem(part, index, phase)
    record = json.loads((fdir/f"{stem}.json").read_text(encoding="utf-8"))
    if record.get("schema") != FEATURE_SCHEMA:
        raise ValueError(f"{stem}: bad schema")
    arr = np.load(fdir/f"{stem}.npy", mmap_mode="r", allow_pickle=False)
    if str(arr.dtype) != dfeat.STORAGE_DTYPE or list(arr.shape) != record["shape"]:
        raise ValueError(f"{stem}: array {arr.dtype} {arr.shape} does not match its record")
    want = range(arr.shape[0]) if rows is None else rows
    out = []
    for r in want:
        row = np.ascontiguousarray(arr[r])
        if hashlib.sha256(row.tobytes()).hexdigest() != record["row_sha256"][r]:
            raise ValueError(f"{stem}: row {r} SHA mismatch")
        out.append(row.astype(np.float32))
    return np.stack(out)


def write_manifest(out_root: Path, env: ev.EnvSpec, *, split: str, encoder: str, shards: int) -> dict:
    """全部片做完后合成 MANIFEST.<划分>.json：每条 (part, 编号, 相位) 的 JSON SHA；缺片或条数不对报错。
    合成前逐条验收：记录和当前 index 下的任务逐项相同、整个划分同一个编码器身份、npy 在、头里的 dtype 和形状对、
    整份文件的 SHA 等于记录（record_problem）。有一条不过就不写 manifest。"""
    root = features_root(out_root, env, encoder)
    index = read_index(out_root, env)
    records = {}
    for i in range(shards):
        path = root/"_complete"/f"{split}-shard{i}of{shards}.json"
        if not path.exists():
            raise SystemExit(f"缺 {path}：这一片还没编完")
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") != COMPLETE_SCHEMA or doc.get("index_sha256") != cache.file_sha(prepared_dir(out_root, env)/"index.json"):
            raise SystemExit(f"{path}：不是这份 index.json 下的完成记录")
        records.update(doc["records"])
    tasks = {feature_stem(part, idx, p): (part, idx, p) for part, idx in index["splits"][split] for p in range(env.phases)}
    if set(records) != set(tasks):
        raise SystemExit(f"{split}：完成记录 {len(records)} 条，应有 {len(tasks)} 条")
    identity = None
    for stem, sha in sorted(records.items()):
        js = root/"features"/f"{stem}.json"
        if not js.exists() or cache.file_sha(js) != sha:
            raise SystemExit(f"{stem}.json 和完成记录里的 SHA 对不上")
        record = _read_record(js)
        if record is None:
            raise SystemExit(f"{stem}.json 读不了")
        if identity is None:                      # 整个划分只能有一个编码器身份，名字要等于命令行给的
            identity = record.get("encoder")
            if not isinstance(identity, dict) or identity.get("name") != encoder:
                raise SystemExit(f"{stem}：记录里的编码器是 {identity!r}，不是 {encoder}")
        part, idx, p = tasks[stem]
        want = expected_record(env, split=split, part=part, idx=idx, phase=p, length=int(index["lengths"][part][idx]),
                               encoder_identity=identity)
        problem = record_problem(record, want, root/"features"/f"{stem}.npy")
        if problem is not None:
            raise SystemExit(f"{stem}：特征和当前 index 对不上（{problem}）")
    manifest = dict(schema=MANIFEST_SCHEMA, env=env.name, split=split, encoder=encoder, encoder_identity=identity,
                    count=len(records), records=dict(sorted(records.items())), wms_sources=source_hashes(),
                    index_sha256=cache.file_sha(prepared_dir(out_root, env)/"index.json"))
    write_json_replace(root/f"MANIFEST.{split}.json", manifest)
    return manifest


# ---------------------------------------------------------------- 命令行

def _shard(text: str) -> tuple[int, int]:
    i, _, n = text.partition("/")
    return int(i), int(n)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("download", "prepare", "encode", "manifest"))
    p.add_argument("--env", required=True, choices=sorted(ev.ENVS))
    p.add_argument("--data-root", type=Path)
    p.add_argument("--out-root", type=Path)
    p.add_argument("--archive-dir", type=Path, help="download：zip 存放目录（默认 <data-root>/_archives）")
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--encoder", choices=ENCODERS)
    p.add_argument("--fake-encoder", action="store_true", help="仅 CPU 流程测试")
    p.add_argument("--upstream-root", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--shard", type=_shard, default=(0, 1))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--limit", type=int, help="只编前几条（试跑；不写完成记录）")
    p.add_argument("--replace-stale", action="store_true",
                   help="encode：已有特征和当前任务对不上时重编覆盖（默认报错停下）")
    a = p.parse_args(argv)
    env = ev.get(a.env)
    if a.command == "download":
        archive_dir = a.archive_dir or a.data_root/"_archives"
        path = wd.download(env, archive_dir)
        print(wd.extract(env, path, a.data_root))
    elif a.command == "prepare":
        index = prepare(env, a.data_root, a.out_root)
        print(json.dumps({k: index[k] for k in ("env", "sizes")}, ensure_ascii=False))
        print({k: len(v) for k, v in index["splits"].items()})
        print("feature rows", index["feature_rows"], "GB (float16)",
              {k: round(v/1e9, 1) for k, v in index["feature_bytes"].items()})
    elif a.command == "encode":
        name = FAKE if a.fake_encoder else a.encoder
        if name is None or a.split is None:
            p.error("encode 要 --split 和 --encoder（或 --fake-encoder）")
        enc = build_row_encoder(name, pair=env.tubelet == "pair", fake=a.fake_encoder, upstream_root=a.upstream_root,
                                checkpoint=a.checkpoint, device=a.device, batch=a.batch)
        done = encode_split(env, data_root=a.data_root, out_root=a.out_root, split=a.split, encoder=enc,
                            shard=a.shard, limit=a.limit, replace_stale=a.replace_stale)
        print(f"{env.name} {a.split} shard {a.shard[0]}/{a.shard[1]}: {done['count']} files")
    else:
        if a.split is None or (a.encoder is None and not a.fake_encoder):
            p.error("manifest 要 --split 和 --encoder")
        m = write_manifest(a.out_root, env, split=a.split, encoder=FAKE if a.fake_encoder else a.encoder, shards=a.shards)
        print(f"{env.name} {a.split}: {m['count']} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

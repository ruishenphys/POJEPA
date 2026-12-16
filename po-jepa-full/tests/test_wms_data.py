"""WMS-a：jepa-wms 三个环境的数据接入和编码入口（docs/segments/WMS.md）。"""

import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from po_jepa.wms import data as wd
from po_jepa.wms import encode as we
from po_jepa.wms import envs as ev


# ---------------------------------------------------------------- 合成的原生数据（和真数据同格式、同 dtype）

def _seq_pkl(lengths):
    return pickle.dumps([np.int64(x) for x in lengths])


def _frame(t, idx, size=224):
    """每帧不同：一个随 (轨迹, 帧号) 移动的方块，背景随轨迹变。"""
    img = np.full((size, size, 3), 40 + 7*idx, np.uint8)
    y, x = 10 + 4*t, 20 + 3*t + idx
    img[y:y+24, x:x+24] = (200, 60 + 5*t, 30)
    return img


def make_pusht(root, n_train=6, n_val=3, lengths=(17, 23, 11, 30, 12, 26, 14, 21, 19)):
    import cv2
    base = root/"pusht_noise"
    k = 0
    for part, n in (("train", n_train), ("val", n_val)):
        d = base/part
        (d/"obses").mkdir(parents=True)
        lens = list(lengths[k:k+n]); k += n
        tmax = max(lens)
        g = torch.Generator().manual_seed(len(part))
        torch.save(torch.rand(n, tmax, 5, generator=g, dtype=torch.float64)*400, d/"states.pth")
        torch.save(torch.randn(n, tmax, 2, generator=g, dtype=torch.float64)*30, d/"velocities.pth")
        torch.save((torch.randn(n, tmax, 2, generator=g)*20).float(), d/"rel_actions.pth")
        torch.save((torch.rand(n, tmax, 2, generator=g)*400).float(), d/"abs_actions.pth")
        (d/"seq_lengths.pkl").write_bytes(_seq_pkl(lens))
        for i, L in enumerate(lens):
            w = cv2.VideoWriter(str(d/"obses"/f"episode_{i:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (224, 224))
            assert w.isOpened()
            for t in range(L):
                w.write(cv2.cvtColor(_frame(t, i), cv2.COLOR_RGB2BGR))
            w.release()
    (base/".extracted.sha256").write_text(ev.ENVS["pusht"].archive_sha256 + "\n")
    return base


def make_wall(root, n=20, T=12):
    base = root/"wall_single"
    (base/"obses").mkdir(parents=True)
    g = torch.Generator().manual_seed(3)
    torch.save(torch.rand(n, T, 2, generator=g)*56 + 4, base/"states.pth")
    torch.save(torch.randn(n, T, 2, generator=g)*0.7, base/"actions.pth")
    for i in range(n):
        frames = np.stack([_frame(t, i) for t in range(T+1)]).astype(np.float32)
        frames += np.where(frames > 0, -0.4, 0.3).astype(np.float32)   # 非整数浮点；x-0.4 直接截断会变成 x-1
        torch.save(torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous(), base/"obses"/f"episode_{i:03d}.pth")
    (base/".extracted.sha256").write_text(ev.ENVS["wall"].archive_sha256 + "\n")
    return base


def make_maze(root, n=20, T=13):
    base = root/"point_maze"
    (base/"obses").mkdir(parents=True)
    g = torch.Generator().manual_seed(4)
    torch.save(torch.rand(n, T, 4, generator=g, dtype=torch.float64), base/"states.pth")
    torch.save(torch.rand(n, T, 2, generator=g, dtype=torch.float64)*2 - 1, base/"actions.pth")
    torch.save(torch.full((n,), T, dtype=torch.int64), base/"seq_lengths.pth")
    for i in range(n):
        torch.save(torch.from_numpy(np.stack([_frame(t, i) for t in range(T)])), base/"obses"/f"episode_{i:03d}.pth")
    (base/".extracted.sha256").write_text(ev.ENVS["pointmaze"].archive_sha256 + "\n")
    return base


# ---------------------------------------------------------------- 登记表

def test_registry_matches_upstream_data_stats():
    # jepa-wms@13cf1d9 app/plan_common/datasets/__init__.py DATA_STATS（Wall、PointMaze 另用真数据重算核过，WMS.md §3）
    assert ev.ENVS["pusht"].action_mean == (-0.008700000122189522, 0.006800000090152025)
    assert ev.ENVS["pusht"].action_std == (0.20190000534057617, 0.20020000636577606)
    assert ev.ENVS["wall"].action_std == (0.752332866191864, 0.7466897964477539)
    assert ev.ENVS["pointmaze"].action_mean == (7.821338658686727e-05, 0.0006003659800626338)
    assert ev.ENVS["pusht"].action_scale == 100.0 and ev.ENVS["wall"].action_scale == 1.0
    assert [len(e.state_names) for e in ev.ENVS.values()] == [7, 2, 4]
    assert {e.name: e.tubelet for e in ev.ENVS.values()} == {"pusht": "pair", "wall": "dup", "pointmaze": "pair"}
    assert {e.name: e.phases for e in ev.ENVS.values()} == {"pusht": 1, "wall": 5, "pointmaze": 5}
    assert ev.FRAMESKIP == 5 and ev.UPSTREAM_SPLIT_SEED == 234 and ev.UPSTREAM_SPLIT_RATIO == 0.9
    assert ev.ENVS["pusht"].interval_seconds == pytest.approx(0.5)
    assert ev.ENVS["pointmaze"].interval_seconds == pytest.approx(0.25)


def test_control_spec_is_upstream_normalization():
    """ControlSpec 的 (a − offset)/scale 就是上游 Preprocessor.normalize_actions（(a/scale − mean)/std）。"""
    from po_jepa.actions import from_physical_segments
    env = ev.ENVS["pusht"]
    spec = ev.control_spec(env)
    raw = np.array([[12.5, -40.0]])                      # 文件里的相对位移（像素）
    expected = (raw/100.0 - np.array(env.action_mean))/np.array(env.action_std)
    assert np.allclose(wd.model_actions(env, raw), expected)
    seg = from_physical_segments(starts_seconds=torch.zeros(1, 1, dtype=torch.float64),
                                 ends_seconds=torch.full((1, 1), .1, dtype=torch.float64),
                                 u_values=torch.tensor(raw[None]/100.0, dtype=torch.float32),
                                 n_segments=torch.ones(1, dtype=torch.int64), segment_valid=torch.ones(1, 1, dtype=torch.bool),
                                 origin_seconds=torch.zeros(1, dtype=torch.float64), control_spec=spec, source_ids=("t",))
    assert np.allclose(seg.u_values[0, 0].double().numpy(), expected[0], atol=1e-5)
    assert spec.control_period_seconds == pytest.approx(0.5)


# ---------------------------------------------------------------- 划分

def test_upstream_random_split_golden():
    # 用上游 traj_dset.split_traj_datasets（13cf1d9）对 n = 1920（Wall）、2000（PointMaze）、种子 234 实算的值
    tr, va = wd.upstream_random_split(1920)
    assert (len(tr), len(va)) == (1728, 192)
    assert va[:8] == [803, 19, 641, 749, 333, 650, 201, 1043] and tr[:5] == [1480, 1427, 974, 395, 427]
    assert sum(va) == 178850
    tr, va = wd.upstream_random_split(2000)
    assert (len(tr), len(va)) == (1800, 200)
    assert va[:8] == [1983, 800, 67, 477, 1265, 492, 5, 1775] and sum(va) == 192508


def test_splits_disjoint_and_selection_fraction():
    for name, sizes in (("wall", {"all": 1920}), ("pointmaze", {"all": 2000}), ("pusht", {"train": 18685, "val": 21})):
        env = ev.ENVS[name]
        s = wd.splits(env, sizes)
        sets = [set(s.train), set(s.selection), set(s.planning)]
        assert all(not (a & b) for i, a in enumerate(sets) for b in sets[i+1:])
        total = sum(sizes.values())
        assert sum(len(x) for x in sets) == total
        up_train = total - len(s.planning)
        assert len(s.selection) == round(0.05*up_train)
        assert s == wd.splits(env, sizes)        # 确定
    s = wd.splits(ev.ENVS["pusht"], {"train": 18685, "val": 21})
    assert all(p == "val" for p, _ in s.planning) and len(s.planning) == 21
    # Wall/PointMaze 的规划集 = 上游验证集
    s = wd.splits(ev.ENVS["wall"], {"all": 1920})
    assert sorted(i for _, i in s.planning) == sorted(wd.upstream_random_split(1920)[1])


# ---------------------------------------------------------------- 行、前一帧、动作段

def test_rows_prev_and_interval_actions():
    assert wd.row_frames(23, 0).tolist() == [0, 5, 10, 15, 20]
    assert wd.row_frames(23, 3).tolist() == [3, 8, 13, 18]
    assert wd.row_frames(3, 4).tolist() == []
    assert wd.previous_frames(np.array([3, 8, 13])).tolist() == [3, 3, 8]
    assert wd.previous_frames(np.array([0, 5])).tolist() == [0, 0]
    a = np.arange(46, dtype=np.float64).reshape(23, 2)
    seg = wd.interval_actions(a, wd.row_frames(23, 3))
    assert seg.shape == (3, 5, 2)
    assert seg[1, :, 0].tolist() == [16, 18, 20, 22, 24]          # 第 8…12 步
    with pytest.raises(ValueError):
        wd.interval_actions(a, np.array([0, 4]))


def test_resize_bilinear_constant_and_shape():
    f = np.full((2, 224, 224, 3), 77, np.uint8)
    out = wd.resize_to_encoder(f)
    assert out.shape == (2, 256, 256, 3) and out.dtype == np.uint8 and (out == 77).all()
    g = np.zeros((1, 224, 224, 3), np.uint8); g[:, :, 112:] = 255
    out = wd.resize_to_encoder(g)
    assert out[0, 0, 0, 0] == 0 and out[0, 0, -1, 0] == 255 and out[0, 0, 127, 0] < out[0, 0, 129, 0]


# ---------------------------------------------------------------- 安全读取

def test_seq_lengths_pickle_restricted(tmp_path):
    p = tmp_path/"seq_lengths.pkl"
    p.write_bytes(_seq_pkl([49, 246, 120]))
    assert wd.load_seq_lengths_pkl(p) == [49, 246, 120]

    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo pwned",))
    p.write_bytes(pickle.dumps([Evil()]))
    with pytest.raises(pickle.UnpicklingError):
        wd.load_seq_lengths_pkl(p)


def _zip_env(tmp_path, members, name="a.zip"):
    z = tmp_path/name
    with zipfile.ZipFile(z, "w") as f:
        for name, data in members:
            f.writestr(name, data)
    data = z.read_bytes()
    env = ev.EnvSpec(**{**ev.ENVS["wall"].__dict__, "archive_size": len(data),
                        "archive_sha256": hashlib.sha256(data).hexdigest()})
    return env, z


def test_extract_safe_and_verified(tmp_path):
    env, z = _zip_env(tmp_path, [("wall_single/states.pth", b"x"), ("wall_single/.huggingface/junk", b"y"),
                                 ("other/file", b"z")])
    root = wd.extract(env, z, tmp_path/"data")
    assert (root/"states.pth").read_bytes() == b"x"
    assert not (root/".huggingface").exists() and not (tmp_path/"data"/"other").exists()
    assert (root/".extracted.sha256").read_text().strip() == env.archive_sha256
    env2, z2 = _zip_env(tmp_path, [("wall_single/../../evil", b"x")], name="b.zip")
    with pytest.raises(ValueError, match="unsafe"):
        wd.extract(env2, z2, tmp_path/"data2")
    bad = ev.EnvSpec(**{**env.__dict__, "archive_sha256": "0"*64})
    with pytest.raises(ValueError, match="sha256"):
        wd.extract(bad, z, tmp_path/"data3")


def test_extract_rejects_drive_letters_and_redirects(tmp_path):
    """Codex WMS-a 第 3 条：Windows 盘符藏在后面的分量里；已有的符号链接把落盘路径带出解压目录。"""
    for name in ("wall_single/C:/escape.pth", "wall_single/C:escape.pth", "wall_single/obses/D:x.pth", "C:/wall_single/a"):
        with pytest.raises(ValueError, match="unsafe"):
            wd._member_target("wall_single", name)
    assert wd._member_target("wall_single", "wall_single/obses/episode_000.pth").parts[-1] == "episode_000.pth"
    env, z = _zip_env(tmp_path, [("wall_single/obses/episode_000.pth", b"x")], name="c.zip")
    outside = tmp_path/"outside"
    outside.mkdir()
    (tmp_path/"data"/"wall_single").mkdir(parents=True)
    (tmp_path/"data"/"wall_single"/"obses").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        wd.extract(env, z, tmp_path/"data")
    assert not list(outside.iterdir())
    assert not (tmp_path/"data"/"wall_single"/".extracted.sha256").exists()


def test_download_verifies_and_removes_bad_part(tmp_path):
    payload = b"hello archive"
    env = ev.EnvSpec(**{**ev.ENVS["wall"].__dict__, "archive_size": len(payload),
                        "archive_sha256": hashlib.sha256(payload).hexdigest()})
    path = wd.download(env, tmp_path, opener=lambda url: io.BytesIO(payload))
    assert path.read_bytes() == payload
    bad = ev.EnvSpec(**{**env.__dict__, "archive": "b.zip", "archive_sha256": "1"*64})
    with pytest.raises(ValueError):
        wd.download(bad, tmp_path, opener=lambda url: io.BytesIO(payload))
    assert not (tmp_path/"b.zip.part").exists() and not (tmp_path/"b.zip").exists()


# ---------------------------------------------------------------- 读三种格式、准备

def test_load_and_frames_three_formats(tmp_path):
    make_pusht(tmp_path); make_wall(tmp_path); make_maze(tmp_path)
    pt = wd.load_part(ev.ENVS["pusht"], tmp_path/"pusht_noise"/"train")
    assert pt.states.shape[-1] == 7 and pt.lengths.tolist() == [17, 23, 11, 30, 12, 26]
    f = wd.read_frames(ev.ENVS["pusht"], tmp_path/"pusht_noise"/"train", 1, 23)
    assert f.shape == (23, 224, 224, 3) and f.dtype == np.uint8
    assert abs(int(f[5, 30, 40, 0]) - 200) < 30                 # mp4 有损，方块红色通道大致对（RGB 顺序）
    wall = wd.read_frames(ev.ENVS["wall"], tmp_path/"wall_single", 2, 12)
    assert wall.shape == (12, 224, 224, 3)
    assert np.array_equal(wall[4], _frame(4, 2))                 # x-0.4 / 0+0.3 四舍五入回整数
    maze = wd.read_frames(ev.ENVS["pointmaze"], tmp_path/"point_maze", 0, 13)
    assert np.array_equal(maze[7], _frame(7, 0))
    with pytest.raises(ValueError):
        wd.read_frames(ev.ENVS["pointmaze"], tmp_path/"point_maze", 0, 14)


def test_prepare_index(tmp_path):
    make_wall(tmp_path)
    env = ev.ENVS["wall"]
    index = we.prepare(env, tmp_path, tmp_path/"out")
    assert index["sizes"] == {"all": 20}
    assert sum(len(v) for v in index["splits"].values()) == 20
    npz = np.load(tmp_path/"out"/"wall"/"prepared"/"all.npz", allow_pickle=False)
    raw = torch.load(tmp_path/"wall_single"/"actions.pth", weights_only=True).double().numpy()
    assert np.allclose(npz["actions_model"], (raw - np.array(env.action_mean))/np.array(env.action_std))
    assert we.read_index(tmp_path/"out", env)["npz_sha256"]["all"] == we.cache.file_sha(tmp_path/"out"/"wall"/"prepared"/"all.npz")
    (tmp_path/"wall_single"/".extracted.sha256").write_text("deadbeef\n")
    with pytest.raises(SystemExit):
        we.prepare(env, tmp_path, tmp_path/"out2")


# ---------------------------------------------------------------- 编码（假编码器，CPU）

def test_encode_pair_rows_use_previous_interval(tmp_path):
    make_maze(tmp_path)
    env = ev.ENVS["pointmaze"]
    we.prepare(env, tmp_path, tmp_path/"out")
    enc = we.build_row_encoder("fake", pair=True, fake=True)
    done = we.encode_split(env, data_root=tmp_path, out_root=tmp_path/"out", split="selection", encoder=enc)
    index = we.read_index(tmp_path/"out", env)
    part, idx = index["splits"]["selection"][0]
    assert done["count"] == len(index["splits"]["selection"])*5
    rec = json.loads((tmp_path/"out"/"pointmaze"/"fake"/"features"/f"{part}-{idx:05d}-p2.json").read_text())
    assert rec["frames"] == [2, 7, 12] and rec["prev_frames"] == [2, 2, 7]
    z = we.read_features(tmp_path/"out", env, "fake", part, idx, 2)
    frames = wd.resize_to_encoder(wd.read_frames(env, tmp_path/"point_maze", idx, 13))
    want = enc.encode(frames[[2, 2, 7]], frames[[2, 7, 12]])
    assert np.allclose(z, want, atol=2e-3*np.abs(want).max())
    # 前一帧换成同一帧（错的口径）会不同
    wrong = enc.encode(frames[[2, 7, 12]], frames[[2, 7, 12]])
    assert not np.allclose(z[1:], wrong[1:], atol=1e-2)


def test_encode_dup_resume_and_manifest(tmp_path):
    make_wall(tmp_path)
    env = ev.ENVS["wall"]
    we.prepare(env, tmp_path, tmp_path/"out")
    enc = we.build_row_encoder("fake", pair=False, fake=True)
    with pytest.raises(ValueError, match="tubelet"):
        we.encode_trajectory(env, we.build_row_encoder("fake", pair=True, fake=True),
                             np.zeros((12, 256, 256, 3), np.uint8), 0)
    a = we.encode_split(env, data_root=tmp_path, out_root=tmp_path/"out", split="planning", encoder=enc, shard=(0, 2))
    b = we.encode_split(env, data_root=tmp_path, out_root=tmp_path/"out", split="planning", encoder=enc, shard=(1, 2))
    fdir = tmp_path/"out"/"wall"/"fake"/"features"
    mtimes = {p.name: p.stat().st_mtime_ns for p in fdir.glob("*.npy")}
    again = we.encode_split(env, data_root=tmp_path, out_root=tmp_path/"out", split="planning", encoder=enc, shard=(0, 2))
    assert again["records"] == a["records"]
    assert {p.name: p.stat().st_mtime_ns for p in fdir.glob("*.npy")} == mtimes     # 续跑不重编
    m = we.write_manifest(tmp_path/"out", env, split="planning", encoder="fake", shards=2)
    n_plan = len(we.read_index(tmp_path/"out", env)["splits"]["planning"])
    assert m["count"] == n_plan*5 == a["count"] + b["count"]
    part, idx = we.read_index(tmp_path/"out", env)["splits"]["planning"][0]
    z = we.read_features(tmp_path/"out", env, "fake", part, idx, 0)
    frames = wd.resize_to_encoder(wd.read_frames(env, tmp_path/"wall_single", idx, 12))
    assert z.shape == (3, 256, 1408)
    assert np.allclose(z, enc.encode(None, frames[[0, 5, 10]]), atol=2e-3)
    # 改坏一行 → 读时报错
    npy = fdir/f"{part}-{idx:05d}-p0.npy"
    arr = np.load(npy); arr[1, 0, 0] += 1; np.save(npy, arr)
    with pytest.raises(ValueError, match="SHA"):
        we.read_features(tmp_path/"out", env, "fake", part, idx, 0)
    with pytest.raises(SystemExit):
        we.write_manifest(tmp_path/"out", env, split="planning", encoder="fake", shards=3)
    # Codex WMS-a 第 2 条：完成之后 npy 被改过或丢了，manifest 必须拒绝（分片数是对的）
    (tmp_path/"out"/"wall"/"fake"/"MANIFEST.planning.json").unlink()
    with pytest.raises(SystemExit, match="SHA"):
        we.write_manifest(tmp_path/"out", env, split="planning", encoder="fake", shards=2)
    npy.unlink()
    with pytest.raises(SystemExit, match="缺"):
        we.write_manifest(tmp_path/"out", env, split="planning", encoder="fake", shards=2)
    assert not (tmp_path/"out"/"wall"/"fake"/"MANIFEST.planning.json").exists()
    # 续跑也不认这条（npy 丢了）；加 replace_stale 重编后 manifest 才过
    with pytest.raises(SystemExit, match="replace-stale"):
        we.encode_split(env, data_root=tmp_path, out_root=tmp_path/"out", split="planning", encoder=enc, shard=(0, 2))
    we.encode_split(env, data_root=tmp_path, out_root=tmp_path/"out", split="planning", encoder=enc, shard=(0, 2), replace_stale=True)
    assert we.write_manifest(tmp_path/"out", env, split="planning", encoder="fake", shards=2)["count"] == n_plan*5
    assert np.allclose(we.read_features(tmp_path/"out", env, "fake", part, idx, 0), z)


def _encoded_wall(tmp_path):
    make_wall(tmp_path)
    env = ev.ENVS["wall"]
    we.prepare(env, tmp_path, tmp_path/"out")
    enc = we.build_row_encoder("fake", pair=False, fake=True)
    kw = dict(data_root=tmp_path, out_root=tmp_path/"out", split="planning", encoder=enc)
    first = we.encode_split(env, **kw)
    return env, enc, kw, first, tmp_path/"out"/"wall"/"fake"/"features"


def test_resume_rejects_features_of_another_task(tmp_path, monkeypatch):
    """Codex WMS-a 第 1 条：续跑只认和当前任务逐项相同的旧特征，否则报错停下，不登记到当前 index 下。"""
    env, enc, kw, first, fdir = _encoded_wall(tmp_path)
    (a, ia), (b, ib) = we.read_index(tmp_path/"out", env)["splits"]["planning"][:2]
    sa, sb = we.feature_stem(a, ia, 0), we.feature_stem(b, ib, 0)
    keep = {ext: (fdir/f"{sb}.{ext}").read_bytes() for ext in ("json", "npy")}
    # 1) 别的轨迹的特征换个文件名放进来：编码器身份相同、npy 的 SHA 也和记录相符，以前会被当成做完了
    for ext in ("json", "npy"):
        (fdir/f"{sb}.{ext}").write_bytes((fdir/f"{sa}.{ext}").read_bytes())
    with pytest.raises(SystemExit, match="index"):
        we.encode_split(env, **kw)
    for ext, data in keep.items():
        (fdir/f"{sb}.{ext}").write_bytes(data)
    assert we.encode_split(env, **kw)["records"] == first["records"]
    # 2) 生成源码变了（比如修过帧选择）：旧特征不再被接受
    real = we.source_hashes()
    monkeypatch.setattr(we, "source_hashes", lambda: {**real, "src/po_jepa/wms/data.py": "0"*64})
    with pytest.raises(SystemExit, match="wms_sources"):
        we.encode_split(env, **kw)
    monkeypatch.undo()
    # 3) 原图文件换了内容
    obs = tmp_path/"wall_single"/"obses"/f"episode_{ia:03d}.pth"
    frames = torch.load(obs, weights_only=True)
    torch.save(frames.flip(0).contiguous(), obs)
    with pytest.raises(SystemExit, match="原图"):
        we.encode_split(env, **kw)
    done = we.encode_split(env, **kw, replace_stale=True)
    assert done["records"][sa] != first["records"][sa] and done["records"][sb] == first["records"][sb]
    assert we.write_manifest(tmp_path/"out", env, split="planning", encoder="fake", shards=1)["count"] == done["count"]


def test_resume_rejects_old_length_and_frames(tmp_path):
    """Codex 的反例：index 里这条轨迹的长度变了，旧记录的帧号是按旧长度选的。续跑要拒绝；重编后行数按新长度。"""
    env, enc, kw, first, fdir = _encoded_wall(tmp_path)
    index_path = we.prepared_dir(tmp_path/"out", env)/"index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    part, idx = index["splits"]["planning"][0]
    assert index["lengths"][part][idx] == 12
    old = json.loads((fdir/f"{we.feature_stem(part, idx, 1)}.json").read_text(encoding="utf-8"))
    assert old["frames"] == [1, 6, 11]
    index["lengths"][part][idx] = 11
    we.write_json_replace(index_path, index)
    with pytest.raises(SystemExit, match="length"):
        we.encode_split(env, **kw)
    with pytest.raises(SystemExit):                              # 旧的完成记录是另一份 index 下的
        we.write_manifest(tmp_path/"out", env, split="planning", encoder="fake", shards=1)
    we.encode_split(env, **kw, replace_stale=True)
    new = json.loads((fdir/f"{we.feature_stem(part, idx, 1)}.json").read_text(encoding="utf-8"))
    assert new["frames"] == [1, 6] and new["length"] == 11 and new["shape"] == [2, 256, 1408]
    assert we.read_features(tmp_path/"out", env, "fake", part, idx, 1).shape == (2, 256, 1408)
    we.write_manifest(tmp_path/"out", env, split="planning", encoder="fake", shards=1)
    # manifest 自己也核帧号：把一条记录改回旧帧号（连同完成记录里的 JSON SHA 一起改），照样被拒
    js = fdir/f"{we.feature_stem(part, idx, 1)}.json"
    we.write_json_replace(js, {**new, "frames": [1, 6, 11]})
    cpath = tmp_path/"out"/"wall"/"fake"/"_complete"/"planning-shard0of1.json"
    doc = json.loads(cpath.read_text(encoding="utf-8"))
    doc["records"][js.stem] = we.cache.file_sha(js)
    we.write_json_replace(cpath, doc)
    with pytest.raises(SystemExit, match="frames"):
        we.write_manifest(tmp_path/"out", env, split="planning", encoder="fake", shards=1)


def test_encode_pusht_mp4_phase0_only(tmp_path):
    make_pusht(tmp_path)
    env = ev.ENVS["pusht"]
    index = we.prepare(env, tmp_path, tmp_path/"out")
    assert index["sizes"] == {"train": 6, "val": 3} and len(index["splits"]["planning"]) == 3
    enc = we.build_row_encoder("fake", pair=True, fake=True)
    done = we.encode_split(env, data_root=tmp_path, out_root=tmp_path/"out", split="planning", encoder=enc)
    assert done["count"] == 3 and all(k.endswith("-p0") for k in done["records"])
    rec = json.loads((tmp_path/"out"/"pusht"/"fake"/"features"/"val-00001-p0.json").read_text())
    assert rec["frames"] == [0, 5, 10, 15, 20] and rec["rows"] == 5 and rec["length"] == 21


def test_vjepa21_requires_enc21(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_encoders(name, *args, **kwargs):
        if name == "po_jepa" and args and args[2] and "encoders" in args[2]:
            raise ImportError("no encoders")
        return real(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_encoders)
    with pytest.raises(SystemExit, match="ENC21"):
        we.build_row_encoder("vjepa21", pair=True, upstream_root=Path("/nope"), checkpoint=Path("/nope"), device="cpu")


def test_enc21_path_uses_encoders_api(monkeypatch):
    """有 po_jepa.encoders 时走它的接口（签名照 ENC21 6c12fe4）：按名字加载、pair 透传、身份字段和权重 SHA 核对。"""
    import sys, types
    from types import SimpleNamespace as NS
    calls = {}
    fake = types.ModuleType("po_jepa.encoders")
    ident = NS(name="vjepa21", checkpoint_sha256="b4"*32, publication="pub", description="desc")
    fake.identity = lambda name: ident

    def load_frozen(name, *, upstream_root, checkpoint):
        calls["load"] = (name, upstream_root, checkpoint)
        return NS(report=NS(sha256=calls.get("sha", "b4"*32)))

    class Clip:
        def encode_clip(self, prev, cur):
            return torch.zeros(cur.shape[0], 256, 1408) + prev.mean() - cur.mean()

    def frozen_encoder(loaded, *, device, pair, resolution=None):
        calls["frozen"] = (str(device), pair, resolution)
        return Clip()
    fake.load_frozen, fake.frozen_encoder = load_frozen, frozen_encoder
    fake.load_report_record = lambda loaded: {"sha256": loaded.report.sha256}
    monkeypatch.setitem(sys.modules, "po_jepa.encoders", fake)
    import po_jepa
    monkeypatch.setattr(po_jepa, "encoders", fake, raising=False)
    enc = we.build_row_encoder("vjepa21", pair=True, upstream_root=Path("/up"), checkpoint=Path("/ckpt"), device="cpu")
    assert calls["load"] == ("vjepa21", Path("/up"), Path("/ckpt")) and calls["frozen"] == ("cpu", True, None)
    assert enc.identity["checkpoint_sha256"] == "b4"*32 and enc.identity["publication"] == "pub"
    assert enc.identity["load_report"] == {"sha256": "b4"*32} and enc.pair and enc.name == "vjepa21"
    from po_jepa import vjepa                                      # 预处理要先绑定上游源码（真加载时由构建做），这里换成等价的占位
    monkeypatch.setattr(vjepa, "preprocess_rgb", lambda x, *, spec, generator: x.permute(0, 3, 1, 2).float()/255)
    prev, cur = np.full((3, 256, 256, 3), 255, np.uint8), np.zeros((3, 256, 256, 3), np.uint8)
    z = enc.encode(prev, cur)
    assert z.shape == (3, 256, 1408) and np.allclose(z, 1.0)        # encode_clip(前一帧, 当前帧) 的顺序
    calls["sha"] = "00"*32                                         # 权重不是登记的那一份 → 拒绝
    with pytest.raises(SystemExit, match="SHA"):
        we.build_row_encoder("vjepa21", pair=True, upstream_root=Path("/up"), checkpoint=Path("/ckpt"), device="cpu")

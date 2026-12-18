"""TT2：MuJoCo 桌面沙盒接进数据管线（datasets / systems / variants 登记、编码、命令生成）。说明 docs/segments/TT2.md。

登记和动作部分只用 numpy（tabletop.sample_env 不导入 mujoco），没装 mujoco 也跑；画面、隐藏状态、编码部分要可选依赖 mujoco
（pip install -e .[tabletop]）和 OpenGL 后端（无头 Linux 用 MUJOCO_GL=egl），没有时跳过。"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")   # headless Linux only; Windows uses its default backend (Codex TT3 #3)

from po_jepa import datasets, simulation, systems, variants  # noqa: E402
from po_jepa import tabletop as tt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import make_tabletop_jobs as jobs  # noqa: E402

FAMILIES = ("train", "ood_pair", "ood_count", "ood_mass", "ood_friction")


def _use(knobs="", count=2000):
    return datasets._set_for_tests(datasets.DatasetSpec("tabletop", count, knobs))


@pytest.fixture
def restore():
    old = datasets.active()
    yield
    datasets._set_for_tests(old)


def _mujoco():
    return pytest.importorskip("mujoco")


def _clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env["PYTHONPATH"] = str(ROOT/"src")
    return env


# —— 登记顺序、随机流 ——

def test_registered_as_system_12_with_the_generator_stream(restore):
    assert datasets.SYSTEMS[12] == "tabletop" == variants.TABLETOP and datasets.SYSTEMS[13:] == datasets.LAW_SYSTEMS  # DSET1 追加在后面
    assert datasets.SYSTEMS.index("tabletop") == tt.SYSTEM_INDEX
    assert isinstance(systems.REGISTRY["tabletop"], systems.TabletopSystem)
    assert systems.REGISTRY["tabletop"].state_dim == tt.HIDDEN_DIM == 56
    assert set(systems.REGISTRY) == set(datasets.SYSTEMS) == set(variants.PARAMS)
    _use()
    for tid, stream in ((0, 0), (7, 1), (1999, 13), (5, 14)):
        assert simulation.seed_entropy(tid, stream) == [1703, 1012, tid, stream]     # 写死，不从 SYSTEMS 推
        assert np.array_equal(simulation._rng(tid, stream).random(4), tt.rng(tid, stream).random(4))
    # 已有场景的熵不变（写死）
    for name, entropy in (("double_well", [1703, 7, 2]), ("van_der_pol", [1703, 1001, 7, 2]),
                          ("spring_chain", [1703, 1011, 7, 2])):
        datasets._set_for_tests(datasets.DatasetSpec(name, 200))
        assert simulation.seed_entropy(7, 2) == entropy


def test_run_py_accepts_tabletop():
    text = (ROOT/"run.py").read_text(encoding="utf-8")
    assert "'spring_chain','tabletop'" in text      # DSET1 appends the law systems after it


# —— 调节项：family、tubelet，其余拒绝 ——

def test_families_match_the_generator():
    assert variants.TABLETOP_FAMILIES == tt.FAMILIES[1:] and tt.FAMILIES[0] == "train"
    assert variants.PARAMS["tabletop"] == {}
    assert variants.PAIR_SYSTEMS == variants.SECOND_ORDER+("tabletop",)
    assert "tabletop" not in variants.SECOND_ORDER        # SECOND_ORDER 的读出、探针、规划分支都没接 tabletop


@pytest.mark.parametrize("family", variants.TABLETOP_FAMILIES)
def test_family_and_pair_parse_canonically(family, restore):
    v = variants.parse("tabletop", f"tubelet=pair,family={family}")
    assert (v.family, v.tubelet) == (family, "pair")
    text = variants.format("tabletop", v)
    assert text == f"family={family},tubelet=pair"
    spec = datasets.parse(f"tabletop~{text}:2000")
    assert spec.knobs == v and spec.tag == f"tabletop~{text}-2000"
    assert variants.tubelet_label("tabletop", v) == "pair"
    assert variants.parse("tabletop", "").family is None and variants.tubelet_label("tabletop", variants.Variant()) == "dup"


@pytest.mark.parametrize("text", ["family=train", "family=ood", "gain=2", "color=white", "horizon=64", "policy=goal",
                                  "fps=8", "resolution=192", "occluders=1", "pixel_noise=5", "noise=0.1", "delay=1",
                                  "background=checker", "segments=4", "family=ood_mass,saturation=0.3", "mu=0.2"])
def test_other_knobs_are_rejected_on_tabletop(text):
    with pytest.raises(ValueError):
        variants.parse("tabletop", text)


@pytest.mark.parametrize("system,text", [("double_well", "family=ood_mass"), ("pendulum", "family=ood_count,tubelet=pair"),
                                         ("landscape", "shape=ring,family=ood_pair")])
def test_family_only_on_tabletop(system, text):
    with pytest.raises(ValueError, match="family 只用于 tabletop"):
        variants.parse(system, text)


def test_coverage_lists_tabletop_only_for_tubelet():
    cov = variants.coverage()
    # ENC21：编码器调节项 encoder 和 tubelet 一样只改编码，tabletop 也接（所有场景都接）
    assert [k for k, v in cov.items() if "tabletop" in v] == ["tubelet", "encoder"]
    assert cov["tubelet"] == variants.PAIR_SYSTEMS


# —— 下达动作：生成器的分段，不跑 MuJoCo ——

def _old_default_actions(trajectory_id, env):
    """TT1（b102508）的 default_actions 原样抄写：TT2 把它拆成 default_segments + 展开，结果必须逐位相同。
    TT1-fix1（Codex TT1 F1）只改一处：seek 目标在与 train 配对的物体里抽（env.m；ood_count 以外 m = n，不变）。
    TT5：非零段的指令幅值放大到 |u| × 段长 ≥ 0.3（方向不变）。"""
    g = tt.rng(trajectory_id, tt.STREAM_ACTIONS)
    u = np.zeros((tt.TICKS, 2)); tick = 0
    p = np.array(env.pusher, dtype=np.float64)
    targets = np.array([o.pos[:2] for o in env.objects])
    while tick < tt.TICKS:
        length = int(g.choice([1, 4, 8]))
        zero = g.random() < .2
        seek = g.random() < tt.SEEK_PROB
        j = int(g.integers(env.m))
        rand = g.uniform(-.5, .5, 2)
        end = min(tick+length, tt.TICKS)
        if zero:
            value = np.zeros(2)
        elif seek:
            d = targets[j]-p
            goal = targets[j]+tt.PUSH_THROUGH*d/max(np.linalg.norm(d), 1e-9)
            value = np.clip((goal-p)/(tt.SPEED*(end-tick)*tt.PERIOD), -.5, .5)
        else:
            value = rand
        if not zero and 0 < np.linalg.norm(value) < .3/(end-tick):
            value = value*(.3/(end-tick)/np.linalg.norm(value))     # TT5：|u| × 段长 ≥ 0.3，方向不变
        u[tick:end] = value
        p = np.clip(p+tt.SPEED*value*(end-tick)*tt.PERIOD, -tt.PUSHER_RANGE, tt.PUSHER_RANGE)
        tick = end
    return u


@pytest.mark.parametrize("family", FAMILIES)
def test_commanded_controls_are_the_generator_segments(family, restore):
    knobs = "" if family == "train" else f"family={family}"
    _use(knobs)
    v = datasets.active().knobs
    for tid in (0, 3, 1601, 1800, 1999):
        env = tt.sample_env(tid, family)
        c = systems.commanded_controls(tid)
        assert isinstance(c, simulation.TrajectoryControls) and c.trajectory_id == tid
        starts, ends, values = tt.default_segments(tid, env)
        assert np.array_equal(c.starts_ticks, starts) and np.array_equal(c.ends_ticks, ends) and np.array_equal(c.values, values)
        u = systems.applied_ticks(tid, v, c)
        assert np.array_equal(u, tt.default_actions(tid, env)) and np.array_equal(u, _old_default_actions(tid, env))
        assert np.array_equal(u, systems.command_ticks(c))
    # tubelet 不改动作
    _use(("" if family == "train" else f"family={family},") + "tubelet=pair")
    assert np.array_equal(systems.commanded_controls(1800).values, tt.default_segments(1800, tt.sample_env(1800, family))[2])


def test_mass_and_friction_families_pair_with_train(restore):
    """ood_mass、ood_friction 和 train 同号同布局、同动作（只换物理参数）；用来做配对比较。"""
    for tid in (1800, 1850, 1999):
        base = tt.sample_env(tid, "train")
        for family in ("ood_mass", "ood_friction"):
            env = tt.sample_env(tid, family)
            assert env.pusher == base.pusher and [o.pos for o in env.objects] == [o.pos for o in base.objects]
            assert env.colors == base.colors and env.switches == base.switches
            _use(f"family={family}")
            a = systems.commanded_controls(tid).values
            _use("")
            assert np.array_equal(a, systems.commanded_controls(tid).values)


def test_controls_do_not_need_mujoco():
    """缓存读取（runtime/cache._read_v7_cache）每个窗口都核下达动作：tabletop 的动作只用 numpy 算，不导入 mujoco。"""
    code = ("import sys; from po_jepa import systems; c = systems.commanded_controls(1800); "
            "assert c.values.shape[1] == 2; assert 'mujoco' not in sys.modules, 'mujoco imported'")
    env = _clean_env(); env["PO_JEPA_DATASET"] = "tabletop~family=ood_count,tubelet=pair:2000"
    subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True)


def test_wrong_dataset_is_rejected(restore):
    datasets._set_for_tests(datasets.DatasetSpec("double_well", 200))
    with pytest.raises(ValueError, match="tabletop"):
        systems.tabletop_controls(0)
    with pytest.raises(ValueError, match="tabletop"):
        systems.REGISTRY["tabletop"].frames(0)


def test_policy_anchor_and_steps_per_tick_are_refused(restore):
    """TT3 wired the continuation interfaces (tests/test_tt3_tabletop_physics_exam.py); policy and substeps stay refused."""
    _use()
    s = systems.REGISTRY["tabletop"]
    with pytest.raises(ValueError):
        s.policy_anchor(0, variants.Variant(), None)
    with pytest.raises(ValueError, match="steps_per_tick"):
        s.reference_trajectory(0, steps_per_tick=10)


# —— 画面和隐藏状态（要 mujoco）——

@pytest.mark.parametrize("family,tid", [("train", 2), ("ood_count", 1801), ("ood_pair", 1802), ("ood_mass", 1803)])
def test_frames_equal_the_generator(family, tid, restore):
    _mujoco()
    _use(("" if family == "train" else f"family={family},") + "tubelet=pair")
    s = systems.get()
    hidden, frames = s.frames_with_prev(tid)
    env, u, states, rec, img = tt.generate(tid, family)
    assert frames.shape == (34, 256, 256, 3) and frames.dtype == np.uint8 and np.array_equal(frames, img)
    assert hidden.shape == (34, 56) and np.array_equal(hidden, tt.padded_hidden(rec), equal_nan=True)
    h33, f33 = s.frames(tid)
    assert np.array_equal(f33, frames[1:]) and np.array_equal(h33, hidden[1:], equal_nan=True)
    assert np.array_equal(s.reference_trajectory(tid), hidden[1:], equal_nan=True)
    # 定宽布局：前 13n 列是各物体，空槽 NaN，最后 4 列是推杆（位置、速度）
    n = env.n
    assert np.isfinite(hidden[:, :13*n]).all() and np.isnan(hidden[:, 13*n:52]).all() and np.isfinite(hidden[:, 52:]).all()
    assert np.array_equal(hidden[:, :13*n], tt.hidden(rec)[:, :13*n])
    assert np.array_equal(hidden[:, 52:54], rec["pusher_pos"]) and np.array_equal(hidden[:, 54:], rec["pusher_vel"])
    assert np.array_equal(hidden[:, 7:10], rec["obj_vel"][:, 0])          # 真值带速度（物体 0 的线速度）
    assert n == (4 if family == "ood_count" else n) and 2 <= n <= 4


def test_padded_hidden_rejects_too_many_objects():
    rec = dict(obj_pos=np.zeros((2, 5, 3)), obj_quat=np.zeros((2, 5, 4)), obj_vel=np.zeros((2, 5, 3)),
               obj_angvel=np.zeros((2, 5, 3)), pusher_pos=np.zeros((2, 2)), pusher_vel=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        tt.padded_hidden(rec)


# —— 编码（假编码器，CPU）——

def test_encode_v7_tabletop_with_fake_encoder(tmp_path, restore):
    _mujoco()
    out = tmp_path/"tabletop~family=ood_mass,tubelet=pair-40"
    base = [sys.executable, "-B", str(ROOT/"tools/encode_v7.py")]
    args = ["--system", "tabletop", "--variant", "family=ood_mass,tubelet=pair", "--trajectories", "40", "--splits", "test",
            "--output", str(out)]
    env = _clean_env()
    if os.environ.get("MUJOCO_GL"):
        env["MUJOCO_GL"] = os.environ["MUJOCO_GL"]
    subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu", "--shard", "1/2"], env=env, check=True,
                   capture_output=True)
    subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu", "--shard", "0/2"], env=env, check=True,
                   capture_output=True)
    subprocess.run(base+["finalize"]+args, env=env, check=True, capture_output=True)
    report = json.loads((out/"report.json").read_text(encoding="utf-8"))
    assert report["system"] == "tabletop" and report["variant"] == "family=ood_mass,tubelet=pair"
    assert [r["trajectory_id"] for r in report["records"]] == [36, 37, 38, 39] and report["tubelet"] == "pair"
    _use("family=ood_mass,tubelet=pair", 40)
    hidden, frames = systems.get().frames_with_prev(37)
    m = json.loads((out/"0037/manifest.json").read_text(encoding="utf-8"))
    assert m["shape"] == [33, 256, 1408] and m["split"] == "test"
    assert np.array_equal(np.load(out/"0037/states.npy"), hidden[1:], equal_nan=True)
    assert [f["image_sha256"] for f in m["frames"]] == [hashlib.sha256(frames[t].tobytes()).hexdigest() for t in range(1, 34)]
    # TT3-fix2（Codex TT3 #1 的改法）：time_seconds 是共用的模型时钟（被锁定的 cache.py 要求 tick × 0.25），物理 tick 另记 0.125 s；
    # 用独立写死的数核，不拿 tubelet_record 当参照
    assert [f["tick"] for f in m["frames"]] == list(range(33))
    assert [f["time_seconds"] for f in m["frames"]] == [t*.25 for t in range(33)] and m["frames"][32]["time_seconds"] == 8.
    assert m["physical_tick_seconds"] == .125 and report["physical_tick_seconds"] == .125
    assert "model clock" in m["clock_note"] and "physical_tick_seconds" in m["clock_note"]
    t = m["tubelet"]
    assert t["prev_offset_ticks"] == -1 and t["prev_offset_seconds"] == -.25
    assert t["first_prev"] == dict(tick=-1, time_seconds=-.25, image_sha256=hashlib.sha256(frames[0].tobytes()).hexdigest())
    variants.check_tubelet_record(m, datasets.active().knobs)
    assert report["tabletop_generator_sha256"] == m["generation"]["generator_source_sha256"]["src/po_jepa/tabletop.py"]
    c = systems.commanded_controls(37)
    assert m["controls"]["values"] == c.values.tolist() and m["controls"]["starts_ticks"] == c.starts_ticks.tolist()
    g = m["generation"]
    assert "src/po_jepa/tabletop.py" in g["generator_source_sha256"]
    assert g["environment"]["mujoco"] == "4.1.0" and "gl_renderer" in g["environment"] and "mujoco_gl" in g["environment"]
    assert m["rng"]["seed_entropy"] == [1703, 1012, 37, 0]
    # TT4-fix1（Codex TT4 P1）：读缓存时整套特征必须是当前 tabletop.py 生成的；report 记的生成器 SHA 一改就拒
    from po_jepa.runtime import data as rdata
    assert rdata._v7_cache_metadata(out, splits=("test",))["system"] == "tabletop"
    good_report = (out/"report.json").read_bytes(); good_complete = (out/"COMPLETE.json").read_bytes()
    for bad in ("0"*64, None):
        rep = json.loads(good_report)
        if bad is None:
            del rep["tabletop_generator_sha256"]
        else:
            rep["tabletop_generator_sha256"] = bad
        (out/"report.json").write_text(json.dumps(rep), encoding="utf-8")
        (out/"COMPLETE.json").write_text(json.dumps(dict(report_sha256=hashlib.sha256((out/"report.json").read_bytes()).hexdigest())),
                                         encoding="utf-8")
        with pytest.raises(ValueError, match="不是当前 tabletop.py"):
            rdata._v7_cache_metadata(out, splits=("test",))
    (out/"report.json").write_bytes(good_report); (out/"COMPLETE.json").write_bytes(good_complete)
    # finalize：整套都是同一个旧版 SHA（不混用）也拒
    keep = {t: ((out/f"{t:04d}/manifest.json").read_bytes(), (out/f"{t:04d}/COMPLETE.json").read_bytes()) for t in (36, 37, 38, 39)}
    for t in keep:
        mt = json.loads(keep[t][0]); mt["generation"]["generator_source_sha256"]["src/po_jepa/tabletop.py"] = "1"*64
        (out/f"{t:04d}/manifest.json").write_text(json.dumps(mt), encoding="utf-8")
        (out/f"{t:04d}/COMPLETE.json").write_text(json.dumps(dict(
            manifest_sha256=hashlib.sha256((out/f"{t:04d}/manifest.json").read_bytes()).hexdigest())), encoding="utf-8")
    r = subprocess.run(base+["finalize"]+args, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "不是当前 tabletop.py" in r.stderr
    for t, (mb, cb) in keep.items():
        (out/f"{t:04d}/manifest.json").write_bytes(mb); (out/f"{t:04d}/COMPLETE.json").write_bytes(cb)
    subprocess.run(base+["finalize"]+args, env=env, check=True, capture_output=True)
    # TT3-fix1（Codex TT3 #2）：同一目录里有另一版 tabletop.py 编的轨迹时，encode 不跳过、finalize 不汇总
    m["generation"]["generator_source_sha256"]["src/po_jepa/tabletop.py"] = "0"*64
    (out/"0037/manifest.json").write_text(json.dumps(m), encoding="utf-8")
    sha = hashlib.sha256((out/"0037/manifest.json").read_bytes()).hexdigest()
    (out/"0037/COMPLETE.json").write_text(json.dumps(dict(manifest_sha256=sha)), encoding="utf-8")
    r = subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu", "--shard", "1/2"], env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "另一版 tabletop.py" in r.stderr
    r = subprocess.run(base+["finalize"]+args, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "2 版不同的 tabletop.py" in r.stderr


# —— 命令生成（编码器可切换）——

def test_job_lines_cover_main_and_held_out_families():
    table = jobs.datasets_table()
    # TT8：主数据带成对样本分支（pairs=1）
    assert [k for k, _, _ in table] == ["pairs=1,tubelet=pair"]+[f"family={f},tubelet=pair" for f in variants.TABLETOP_FAMILIES]
    assert table[0][1] == ("train", "validation", "test") and all(s == ("test",) for _, s, _ in table[1:])
    lines = jobs.lines("vjepa2", "../f", 3, truth="../t")
    enc = [x for x in lines if " encode " in x]
    assert len(enc) == 5*3 and all("--device cuda:0" in x and "--output ../f/vjepa2/tabletop~" in x for x in enc)
    assert sum("--splits test" in x for x in enc) == 4*3
    for x in enc:                   # 每条命令的调节项都是规范写法、能解析
        knobs = x.split("--variant ")[1].split()[0]
        assert variants.format("tabletop", variants.parse("tabletop", knobs)) == knobs
    fin = [x for x in lines if " finalize " in x]
    assert len(fin) == 5 and lines.index(fin[0]) > lines.index(enc[-1])
    truth = [x for x in lines if "tabletop_generate.py" in x]
    # TT8：主数据两段编号（0…1999 和分支 1000000…1001599），各写一行
    assert [x.split("--ids ")[1].split()[0] for x in truth[:2]] == ["0:2000", "1000000:1001600"]
    # TT8-fix1：两段写同一目录，各写自己的汇总文件
    assert [x.split("--summary ")[1].split()[0] for x in truth[:2]] == ["summary_0-2000.json", "summary_1000000-1001600.json"]
    assert all("--ids 1800:2000" in x for x in truth[2:])
    assert [x.split("--family ")[1].split()[0] for x in truth] == ["train"]+list(FAMILIES)
    sections = [x for x in lines if x.startswith("# =====")]
    assert len(sections) == 3


@pytest.mark.parametrize("encoder", ["dinov2", "clip"])
def test_unwired_encoders_are_refused(encoder):
    with pytest.raises(SystemExit):
        jobs.lines(encoder)


def test_vjepa21_jobs_carry_the_encoder_knob():
    """ENC21：vjepa21 的每个数据集都多一项 encoder=vjepa21（规范写法），特征在 <features>/vjepa21/ 下，默认权重是 2.1 的文件。"""
    table = jobs.datasets_table(encoder="vjepa21")
    # integration with TT8: the main dataset carries pairs=1 (canonical order: encoder, pairs, tubelet)
    assert [k for k, _, _ in table] == ["encoder=vjepa21,pairs=1,tubelet=pair"]+[
        f"encoder=vjepa21,family={f},tubelet=pair" for f in variants.TABLETOP_FAMILIES]
    assert all(spec.knobs.encoder == "vjepa21" and spec.knobs.tubelet == "pair" for _, _, spec in table)
    lines = jobs.lines("vjepa21", "../f", 2)
    enc = [x for x in lines if " encode " in x]
    assert len(enc) == 10 and all("--checkpoint ../checkpoints/vjepa2_1_vitg_384.pt" in x and "--output ../f/vjepa21/tabletop~encoder=vjepa21," in x
                                  for x in enc)
    for x in [y for y in lines if "encode_v7.py" in y]:
        knobs = x.split("--variant ")[1].split()[0]
        assert "encoder=vjepa21" in knobs and variants.format("tabletop", variants.parse("tabletop", knobs)) == knobs
    # V-JEPA 2 的任务行和以前逐字相同（不带 encoder，默认权重文件不变）
    assert all("encoder=" not in x for x in jobs.lines("vjepa2", "../f", 2))
    assert all("--checkpoint ../checkpoints/vjepa2-vitg-fpc64-256.pth" in x for x in jobs.lines("vjepa2", "../f", 2) if " encode " in x)


def test_job_script_runs():
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/make_tabletop_jobs.py"), "--shards", "2"],
                       env=_clean_env(), capture_output=True, text=True, check=True)
    assert r.stdout.count("encode_v7.py encode") == 10 and "tabletop_generate" not in r.stdout

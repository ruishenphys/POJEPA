"""PEXAM5（规格 §13）：物理考卷在逐轨迹参数（prand）数据上的参照定律。
- 真定律从真起点、按这条轨迹自己的参数推，与数据集的状态和画面逐位相同（9 个 prand 场景 × 三档）；
- 定律乘子乘在这条轨迹的参数上：乘子 (1 + p) 的定律 = 把这条轨迹的那个参数改成 值·(1 + p) 的真定律（参数表的每一项都核，
  动作系数 G 对应 drive）；
- prand 开着而没按轨迹取参数时直接报错，不静默用默认值；prand 关时逐位不变（由已有的 PEXAM/PEXAM2/PEXAM3 测试核）。"""
import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from po_jepa import datasets, physics_exam as pe, physics_exam_classical as pc, second_order, systems, variants

MODES = ("train", "combo", "extrap")
FIELD_SCENES = {"double_well": "double_well~prand={m}:2000", "wave": "wave~prand={m}:2000"}
ALL = tuple(FIELD_SCENES)+tuple(pc.PRAND_SCENES)
# 定律参数名 → PRAND 的参数名（规格 §13.1：G 是 drive 那一项；没列的同名）
LAW_TO_PARAM = {"double_well": {"ky": "k_y", "G": "drive"}, "wave": {"G": "drive"}, "multi_particle": {"G": "drive"},
                "push": {"G": "drive", "stiff": "stiffness"}, "pendulum": {"G": "drive"}, "cart_pole": {"G": "drive"},
                "bouncing_balls": {"G": "drive"}, "spring_chain": {"G": "drive"}, "landscape": {}}


def dataset(name, m):
    return (FIELD_SCENES[name] if name in FIELD_SCENES else pc.PRAND_SCENES[name]).format(m=m)


@pytest.fixture
def use():
    old = datasets.active()

    def set_(name, m):
        datasets._set_for_tests(datasets.parse(dataset(name, m)))
        return systems.get(name), datasets.active().knobs
    yield set_
    datasets._set_for_tests(old)


def _states(name, S, v, tid):
    if name in pc.SECOND_ORDER:
        st, fr = S.frames_with_prev(tid)
        return st[1:], fr[1:]
    st, fr = S.frames(tid)
    return (st if name != "wave" else S.variant_trajectory(tid, v)), fr


def _sim(name, v, z0, u, law, ticks=8):
    if name == "double_well":
        return pe.simulate_double_well(v, z0[None], u[None], [law], ticks)[0]
    if name == "wave":
        return np.concatenate((z0[None], pe.simulate_wave(v, z0[None], u[None], [law], tuple(range(1, ticks+1)))[0]))
    return pc.simulate(name, v, z0, u, law, ticks)


def _render(name, S, v, tid, states, ticks):
    return pc.render(S, v, tid, states, ticks) if name in pc.PRAND_SCENES else pe.render(S, v, tid, states, ticks)


@pytest.mark.parametrize("m", MODES)
@pytest.mark.parametrize("name", ALL)
def test_true_law_reproduces_prand_data(use, name, m):
    S, v = use(name, m)
    for tid, s in ((1800, 4), (1837, 17)):
        full, fr = _states(name, S, v, tid)
        u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))[s:s+8]
        vr = pe.window_variant(name, v, tid)
        assert vr.prand is None and dict(vr.params) == variants.trajectory_params(name, v, tid)
        q = _sim(name, vr, full[s], u, pe.TRUE_LAW)
        assert np.array_equal(q, full[s:s+9]), (name, m, tid)
        if tid == 1800:
            ticks = np.arange(s, s+9)
            assert np.array_equal(_render(name, S, v, tid, q, ticks), fr[ticks])


@pytest.mark.parametrize("name", ALL)
def test_unresolved_prand_variant_is_refused(use, name):
    S, v = use(name, "train")
    full, _ = _states(name, S, v, 1800)
    u = systems.applied_ticks(1800, v, systems.commanded_controls(1800))[:2]
    with pytest.raises(ValueError):
        _sim(name, v, full[0], u, pe.TRUE_LAW, 2)
    with pytest.raises(ValueError):
        pe.trajectory_params(name, v)


def test_prand_off_variant_is_unchanged():
    v = variants.parse("double_well", "gain=4")
    assert pe.window_variant("double_well", v, 1800) is v
    assert pe.trajectory_params("double_well", v) == dict(v.params)


def _law_params(name):
    return pe.LAW_PARAMS[name] if name in FIELD_SCENES else pc.LAW_PARAMS[name]


def _allowed(name, key):
    table = variants.PARAMS[name] if name in variants.PARAMS else second_order.PARAMS[name]
    return table[key][1]


@pytest.mark.parametrize("name", ALL)
def test_law_multiplier_acts_on_trajectory_parameter(use, name):
    """乘子 0.97 的单参数定律 = 把这条轨迹的那个参数乘 0.97 的真定律（规格 §13.1）。只核 PRAND 表里逐轨迹抽的参数。"""
    S, v = use(name, "train")
    tid, s = 1813, 6
    full, _ = _states(name, S, v, tid)
    u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))[s:s+8]
    if name in pc.PRAND_SCENES:                              # 动作处处非零，动作系数的扰动才看得见
        u = u+np.random.default_rng(0).uniform(-.5, .5, u.shape)
    vr = pe.window_variant(name, v, tid)
    mapping = LAW_TO_PARAM[name]
    checked = 0
    for lp in _law_params(name):
        key = mapping.get(lp, lp)
        if key not in variants.PRAND[name]:
            continue
        val = dict(vr.params)[key]*.97
        lo, hi = _allowed(name, key)
        if not lo <= val <= hi:
            continue
        moved = dataclasses.replace(vr, params=tuple(sorted({**dict(vr.params), key: val}.items())))
        a = _sim(name, vr, full[s], u, pe.Law(f"{lp}x.97", ((lp, .97),)))
        b = _sim(name, moved, full[s], u, pe.TRUE_LAW)
        c = _sim(name, vr, full[s], u, pe.TRUE_LAW)
        assert np.allclose(a, b, rtol=1e-9, atol=1e-11), (name, lp)
        assert np.abs(a-c).max() > 1e-9, (name, lp)        # 这个参数真的进了定律
        checked += 1
    assert checked >= 1, name


def test_scene_strings_and_paths():
    for name in pc.PRAND_SCENES:
        for m in MODES:
            spec = datasets.parse(pc.scene_string(name, m))
            assert spec.knobs.prand == m and spec.count == 2000 and list(spec.split_range("test")) == list(range(1800, 2000))
            if name in pc.SECOND_ORDER:
                assert spec.knobs.tubelet == "pair"
    with pytest.raises(ValueError):
        pc.scene_string("van_der_pol", "train")
    with pytest.raises(ValueError):
        pc.scene_string("pendulum", "ood")
    assert pc.scene_string("pendulum") == pc.SCENES["pendulum"]
    spec = importlib.util.spec_from_file_location("prand_paths", Path(__file__).resolve().parents[1] / "tools/physics_exam_dwad/prand_paths.py")
    pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)
    r, lib = pp.roots("/w", "dw", "dinov2s", "extrap")
    assert r == Path("/w/dw-prand-extrap/dinov2s") and lib == Path("/w/dw-prand-train/dinov2s")
    assert pp.roots("/w", "dw", "dinov2s", None) == (Path("/w/dw/dinov2s"),)*2
    with pytest.raises(ValueError):
        pp.roots("/w", "ad", "dinov2s", "train")
    for k, s in pp.DATASETS.items():
        assert datasets.parse(s.format(m="combo")).knobs.prand == "combo"


@pytest.mark.parametrize("name", [n for n in ALL if n not in FIELD_SCENES and "additive_push" in pc.QUALITATIVE[n]]
                         + ["double_well"])
def test_additive_push_uses_trajectory_drive(use, name):
    """可加推力定律里“动作单独引起的那一份”对 drive 线性：drive × 0.97 时这一份 × 0.97（自由演化不依赖 drive）。"""
    S, v = use(name, "train")
    tid, s = 1813, 6
    full, _ = _states(name, S, v, tid)
    u = systems.applied_ticks(tid, v, systems.commanded_controls(tid))[s:s+8]+np.random.default_rng(1).uniform(-.5, .5, (8, 2))
    vr = pe.window_variant(name, v, tid)
    val = dict(vr.params)["drive"]*.97
    moved = dataclasses.replace(vr, params=tuple(sorted({**dict(vr.params), "drive": val}.items())))
    law = pe.Law("additive_push", (), "additive_push")
    free = _sim(name, vr, full[s], np.zeros_like(u), pe.TRUE_LAW)
    a = _sim(name, vr, full[s], u, law)-free
    b = _sim(name, moved, full[s], u, law)-free
    assert np.abs(a).max() > 1e-6
    if name in ("pendulum", "cart_pole"):        # 动作项随构形变（u·t̂(θ)、cos θ），只有动作的那一份对 drive 不线性：只核它跟着 drive 变
        assert np.abs(b-a).max() > 1e-9, name
        return
    assert np.allclose(b, .97*a, rtol=1e-7, atol=1e-10), name


def test_tier_contrast_and_strata():
    from po_jepa import physics_exam_tiers as pt
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 2)
    base = dict(floor=np.full(60, 1.), static=np.full(60, 3.))
    e_id = dict(base, model=1.+.2*2+rng.normal(0, .01, 60))          # e* ≈ 0.2
    e_ood = dict(base, model=1.+.3*2+rng.normal(0, .01, 60))         # e* ≈ 0.3
    r = pt.tier_contrast(e_id, e_ood, g, g, reps=200)
    assert r["estar_id"] == pytest.approx(.2, abs=.01) and r["estar_ood"] == pytest.approx(.3, abs=.01)
    assert r["ratio"] == pytest.approx(1.5, abs=.1) and r["diff_ci"][0] < r["diff"] < r["diff_ci"][1]
    with pytest.raises(ValueError):
        pt.tier_contrast(e_id, e_ood, g, g+1, reps=10)
    d = np.array([[1., 2.], [3., 4.], [5., 6.]]); m = np.array([10., 10., 20.])
    out = pt.strata_consequence(d, m, ["a", "b", "a"])
    assert out["a"]["windows"] == 2 and np.allclose(out["a"]["D"], [6/30, 8/30]) and np.allclose(out["b"]["D"], [.3, .4])


# ------------------------------------------------------------------ Codex PEXAM5 #1, #2：读卷器选择在 ID 档冻结；run_local 三档调度
def _prand_paths():
    spec = importlib.util.spec_from_file_location("prand_paths", Path(__file__).resolve().parents[1] / "tools/physics_exam_dwad/prand_paths.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_main_reader_is_chosen_on_id_tier_only():
    pp = _prand_paths()
    for prand in (None, "train"):                       # ID 档 / 固定参数：V8 没过且有 nz 答卷才换 nz
        assert pp.main_reader("fine", prand, False, True) == "linear_fine"
        assert pp.main_reader("fine", prand, True, True) == "linear_finenz"
        assert pp.main_reader("coarse", prand, True, False) == "linear_coarse"
        with pytest.raises(ValueError):
            pp.main_reader("fine", prand, True, True, frozen="linear_fine")
    for prand in ("combo", "extrap"):                   # 留出档：只认 ID 档的选择，本档 V8 过不过都不改
        for base_failed in (False, True):
            assert pp.main_reader("fine", prand, base_failed, True, frozen="linear_finenz") == "linear_finenz"   # ID 选 nz、本档 clean 过
            assert pp.main_reader("fine", prand, base_failed, True, frozen="linear_fine") == "linear_fine"       # ID 选 clean、本档 clean 没过
        for bad in (None, "linear_coarse", "knn_fine"):
            with pytest.raises(ValueError):
                pp.main_reader("fine", prand, True, True, frozen=bad)


def _run_local_dry(tmp_path, monkeypatch, tier, train_clean_v8_pass=True, pre=None):
    """run_local.py --prand 的调度（子进程换成记录命令的桩，桩只写驱动要读的报告）。→ [(脚本, 模式, 参数表)]"""
    import json, runpy, subprocess
    calls = []
    rl = Path(__file__).resolve().parents[1] / "tools/physics_exam_classical/run_local.py"

    def fake(argv, env=None, stdout=None, stderr=None, cwd=None):
        a = list(argv[4:]); sc = a[a.index("--scene")+1]; enc = a[a.index("--enc")+1]
        m = a[a.index("--prand")+1] if "--prand" in a else None
        root = tmp_path / (sc if m is None else f"{sc}-prand-{m}") / enc
        (root / "report").mkdir(parents=True, exist_ok=True)
        calls.append((Path(argv[3]).name, m, a))
        if "v8" in a:
            p = a[a.index("--probe")+1]; n = int(a[a.index("--ntest")+1])
            ok = not (m == "train" and not train_clean_v8_pass and p in ("linear100", "linear400"))
            (root / "report" / f"v8_{p}.json").write_text(json.dumps({"pass": ok, "version": 4, "ntest": n}))
        if "v5lib" in a:
            (root / "report" / "v5_lib.json").write_text(json.dumps({"saturated": True, "ntest": 30, "lambda_grid": "exam_v2",
                                                                     "pos": {"curve": {"25": 1, "50": 1, "100": 1}, "compared": [50, 100]}}))
        if "fit" in a:
            (root / "probes").mkdir(exist_ok=True); (root / "probes" / "fit_log.json").write_text("{}")

        class Done:
            returncode = 0
        return Done()
    monkeypatch.setattr(subprocess, "run", fake)
    for rel, obj in (pre or {}).items():                # files left by an earlier run in the same work folder
        f = tmp_path / rel; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(obj))
    monkeypatch.setattr("sys.argv", [str(rl), "--tier", tier, "--scenes", "pendulum,van_der_pol", "--work", str(tmp_path), "--repo", ".",
                                     "--ext", ".", "--weights", ".", "--prand", "--enc", "dinov2s"])
    runpy.run_path(str(rl), run_name="__main__")        # 全新目录；调度出错会 SystemExit
    return calls


@pytest.mark.parametrize("tier,n,ntest", [("reduced", 100, 30), ("full", 400, 50)])
def test_run_local_prand_schedule_from_a_fresh_folder(tmp_path, monkeypatch, tier, n, ntest):
    import json
    calls = _run_local_dry(tmp_path, monkeypatch, tier)
    modes = [m for _, m, _ in calls]
    assert set(modes) == {"train", "combo", "extrap"} and modes == sorted(modes, key=("train", "combo", "extrap").index)   # 三档依次、van_der_pol 跳过
    fr = json.loads((tmp_path / "pendulum-prand-train" / "dinov2s" / "report" / "library_frozen.json").read_text())
    assert fr["n"] == n and fr["tier"] == tier                                   # Codex PEXAM5 #2：完整集也有库冻结记录
    for m in ("combo", "extrap"):
        mine = [(s, a) for s, mm, a in calls if mm == m]
        assert not any(x in a for _, a in mine for x in ("fit", "fitnz", "v5lib"))                      # 留出档不拟合
        assert not any("encode" in a and a[a.index("--split")+1] == "lib" for _, a in mine)             # 不编拟合库
        assert not any("--app" in a for _, a in mine)                                                   # V4 只在 ID 档
        steps = [("encode" if "encode" in a else "v8" if "v8" in a else "answers" if "answers" in a else "dphys" if "dphys" in a else s) for s, a in mine]
        assert steps == ["encode", "v8", "v8", "answers", "pexam2_score.py", "dphys", "pexam2_tiers.py"]
        ans = next(a for _, a in mine if "answers" in a)
        assert ans[ans.index("--probe")+1] == f"linear{n}" and ans[ans.index("--ntest")+1] == str(ntest)
        assert [a[a.index("--probe")+1] for _, a in mine if "v8" in a] == [f"linear{n}", f"coarse8_linear{n}"]
        assert not (tmp_path / f"pendulum-prand-{m}" / "dinov2s" / "report" / "library_frozen.json").exists()


def test_run_local_prand_held_out_tiers_keep_the_id_reader(tmp_path, monkeypatch):
    """ID 档 clean 读卷器 V8 没过 → 主读卷器换 nz；留出档的桩里 clean 的 V8 会过，但仍用 ID 档选的 nz（规格 §13.2）。"""
    calls = _run_local_dry(tmp_path, monkeypatch, "reduced", train_clean_v8_pass=False)
    assert any("fitnz" in a for _, m, a in calls if m == "train")
    for m in ("train", "combo", "extrap"):
        ans = next(a for _, mm, a in calls if mm == m and "answers" in a)
        assert ans[ans.index("--probe")+1] == "linear100nz"
        sc = next(a for s, mm, a in calls if mm == m and s == "pexam2_score.py")
        assert sc[sc.index("--main")+1] == "linear100nz"
    for m in ("combo", "extrap"):
        assert [a[a.index("--probe")+1] for _, mm, a in calls if mm == m and "v8" in a] == ["linear100nz", "coarse8_linear100"]



# ------------------------------------------------------------------ Codex PEXAM5-fix1：读卷器证据链、答卷绑定权重、选择绑定测试规模
def test_reader_fingerprints_must_match_across_tiers():
    pp = _prand_paths()
    fp = lambda r, sha: {g: dict(main_reader=f"linear_{g}{r}", sha256=sha+g, answers_weights_bound=True) for g in ("fine", "coarse")}
    pp.check_same_readers({"train": fp("nz", "a"), "combo": fp("nz", "a"), "extrap": fp("nz", "a")})
    with pytest.raises(ValueError, match="prand=combo"):                     # ID 改选 nz 后，留出档的旧报告还是 clean
        pp.check_same_readers({"train": fp("nz", "a"), "combo": fp("", "a"), "extrap": fp("nz", "a")})
    with pytest.raises(ValueError, match="prand=extrap"):                    # 同名读卷器重拟合过（权重不同）
        pp.check_same_readers({"train": fp("nz", "a"), "combo": fp("nz", "a"), "extrap": fp("nz", "b")})
    with pytest.raises(ValueError, match="fingerprint"):                     # 旧报告没有指纹
        pp.check_same_readers({"train": fp("nz", "a"), "combo": {g: dict(main_reader=f"linear_{g}nz", sha256=None) for g in ("fine", "coarse")}})
    with pytest.raises(ValueError, match="ID"):
        pp.check_same_readers({"combo": fp("nz", "a")})
    rep3 = {"V8": {g: dict(main_reader=f"linear_{g}nz", main_reader_sha256="s"+g, answers_weights_bound=True) for g in ("fine", "coarse")}}
    assert pp.reader_fingerprint(rep3)["coarse"] == dict(main_reader="linear_coarsenz", sha256="scoarse", answers_weights_bound=True)


def test_answers_must_be_read_with_the_weights_on_disk():
    pp = _prand_paths()
    assert pp.check_answers_weights({"linear_fine": "B"}, "linear_fine", "B", "combo", False) is True
    with pytest.raises(ValueError, match="other weights"):                  # 旧权重 A 读的答卷，盘上现在是 B
        pp.check_answers_weights({"linear_fine": "A"}, "linear_fine", "B", "train", False)
    with pytest.raises(ValueError, match="other weights"):                  # 答卷没读过这个读卷器
        pp.check_answers_weights({"linear_coarse": "B"}, "linear_fine", "B", None, False)
    with pytest.raises(ValueError, match="regenerate"):                     # prand 答卷没有指纹：要重做
        pp.check_answers_weights(None, "linear_fine", "B", "extrap", False)
    assert pp.check_answers_weights(None, "linear_fine", "B", "extrap", True) is False   # 显式放行，报告记“未绑定”
    assert pp.check_answers_weights(None, "linear_fine", "B", None, False) is False      # 固定参数的旧答卷照旧能判


def _choice(n, ntest, main):
    c = dict(version=3, lambda_grid="exam_v2", n=n, main=main, clean=f"linear{n}")
    if ntest is not None:
        c["ntest"] = ntest
    return {"pendulum-prand-train/dinov2s/report/reader_choice.json": c}


def test_run_local_reader_choice_is_bound_to_test_size(tmp_path, monkeypatch):
    """缩减集（ntest 30）留下的 n=400 选择，完整集（ntest 50）不能直接复用：要重新做 clean 的 V8、重新选（桩里 clean 会过）。"""
    calls = _run_local_dry(tmp_path, monkeypatch, "full", pre=_choice(400, 30, "linear400nz"))
    tr = [a for _, m, a in calls if m == "train"]
    assert any("v8" in a and a[a.index("--probe")+1] == "linear400" and a[a.index("--ntest")+1] == "50" for a in tr)
    ans = next(a for a in tr if "answers" in a)
    assert ans[ans.index("--probe")+1] == "linear400"
    import json
    assert json.loads((tmp_path / "pendulum-prand-train/dinov2s/report/reader_choice.json").read_text())["ntest"] == 50


@pytest.mark.parametrize("ntest", [50, None])
def test_run_local_resumed_choice_revalidates_its_main_reader(tmp_path, monkeypatch, ntest):
    """同一测试规模（或没有 ntest 的旧文件）续跑：沿用选择，但主读卷器自己的 V8 也要在这一规模上有（桩里没有 → 会跑）。"""
    calls = _run_local_dry(tmp_path, monkeypatch, "full", pre=_choice(400, ntest, "linear400nz"))
    tr = [a for _, m, a in calls if m == "train"]
    assert not any("fitnz" in a for a in tr)
    assert ["linear400nz", "coarse8_linear400", "linear400lo", "linear400hi"] == [a[a.index("--probe")+1] for a in tr if "v8" in a]
    for m in ("train", "combo", "extrap"):
        ans = next(a for _, mm, a in calls if mm == m and "answers" in a)
        assert ans[ans.index("--probe")+1] == "linear400nz"

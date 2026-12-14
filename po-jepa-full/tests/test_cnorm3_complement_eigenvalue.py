"""CNORM 开关三（2026-12-13，docs/segments/CNORM.md §3）：补空间特征值与网格无关。

--complement-eigenvalue unit：补空间 A_perp = A(λ_⊥, g) 读的 λ_⊥ 从“被截掉的特征值的均值”(tr L − Σ_{k≤K} λ_k)/(N − K) 换成常数 1。
均值随网格变（亲和矩阵对角恒为 1，tr L = N − Σ_i 1/d_i），1 是零自环归一化拉普拉斯谱 [0, 2] 的均值，与 N、K、输入无关。
只换 A_perp 的输入（截断处收拢的目标值随之换），R、P_perp、积分、读出不变；不加参数。改前向，进标定文件名 ~perp1，要重新标定。

关时：变体 dict、协议、标定文件名、模型快照、前向都和以前逐位相同。
"""
import dataclasses
import json
import os
import subprocess

import pytest
import torch

from po_jepa.dynamics import COMPLEMENT_EIGENVALUES, taper_cutoff_eigenvalues
from po_jepa.geometry import regular_grid
from po_jepa.model import POJEPA, ProjectionConfig
from po_jepa.dynamics import IntegratorConfig, ModalDynamics
from po_jepa.runtime import checks, training, workflow
from po_jepa.spectral import GraphConfig, GraphSpectrum

import test_inv_readout_inverse as inv
from test_inv_readout_inverse import ENVS, GRID, TOOLS, durations, load_module, make_controls, make_z
from test_be_bounded_expansion import be_config
from test_scale import E_WIDE, SMALL_PAINTER, WIDE, make_wide, perturb_wide
from test_cnorm_switches import LADDER, MAIN, _run_py, tree, write_cal  # noqa: F401  (fixture)


@pytest.fixture
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def wide_e(monkeypatch):
    monkeypatch.setattr(inv, "E", E_WIDE)


def built(perp="mean", taper=0., seed=1703):
    """test_scale.make_wide 的同一结构（BE、互逆 b、小画图部分、K = 8 < N），complement_eigenvalue、cutoff_taper 另给；
    参数逐个抄自同一个扰动过的模型（开关不加参数）。"""
    torch.manual_seed(seed)
    graph = GraphConfig(16, 1703, .125, 4., 8, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E_WIDE, fixed_modes=True)
    model = POJEPA(ProjectionConfig(E_WIDE, WIDE["dynamic_dim"], readout="residual", readout_inverse="b"), GraphSpectrum(graph),
                   ModalDynamics(be_config("position", complement_eigenvalue=perp, cutoff_taper=taper, **WIDE)),
                   IntegratorConfig(**checks.load_protocol()["model"]["integrator"]), painter_spec=SMALL_PAINTER)
    model.load_state_dict(perturb_wide(make_wide(seed=seed)).state_dict(), strict=True)
    return model.eval()


def context_of(model, z, grid, perp_override=None):
    """按 model.query 的同一顺序建上下文；perp_override 给了就替换传进去的 λ_⊥（用来造“关着但手喂 1”的参照）。"""
    x = model.project_in(z)
    spectrum = model.spectrum.spectrum_for(z, grid, k=8, model_device=x.device)
    perp = spectrum.complement_eigenvalue if perp_override is None else perp_override(spectrum.complement_eigenvalue)
    cutoff = model.cutoff_eigenvalue(spectrum)
    return spectrum, model.dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, grid.coords, perp, cutoff)


def coefficients(context):
    c = context.coefficients
    return torch.cat([t.flatten() for t in (c.raw_gamma, c.gamma, c.omega, c.a_blocks)])


# ---------- 1. 动力学：配置、上下文、前向 ----------

def test_config_validation(wide_e):
    assert COMPLEMENT_EIGENVALUES == checks.COMPLEMENT_EIGENVALUES == ("mean", "unit")
    assert be_config("position", **WIDE).complement_eigenvalue == "mean"                      # 默认 = 现模型
    for bad in ("one", "", 1, None):
        with pytest.raises(ValueError, match="complement_eigenvalue"):
            be_config("position", complement_eigenvalue=bad, **WIDE)
    plain = inv.make_model("off", complement="none").dynamics.config
    with pytest.raises(ValueError, match="complement_eigenvalue"):
        plain.__class__(**{**dataclasses.asdict(plain), "complement_eigenvalue": "unit"})      # 没有补空间：拦


def test_unit_feeds_one_to_the_complement_and_nothing_else(wide_e):
    z = make_z(2, seed=2)
    unit = built("unit")
    spectrum, ctx = context_of(unit, z, GRID)
    assert spectrum.complement_eigenvalue is not None and not torch.equal(spectrum.complement_eigenvalue, torch.ones(2))
    assert torch.equal(ctx.complement_eigenvalue, torch.ones(2))                              # context 里存的是 1
    assert ctx.complement_eigenvalue.dtype == torch.float32 and not ctx.complement_eigenvalue.requires_grad
    # 和“关着、手喂 1”逐位相同：开关只换 A_perp 的输入
    _, fed = context_of(built("mean"), z, GRID, perp_override=torch.ones_like)
    assert torch.equal(coefficients(ctx), coefficients(fed))
    _, mean = context_of(built("mean"), z, GRID)
    assert not torch.equal(coefficients(ctx), coefficients(mean))
    # 前 K 行（模态）的 A 不变，只有后 N 行（补空间）变
    k = spectrum.eigenvalues.shape[1]
    assert torch.equal(ctx.coefficients.gamma[:, :k], mean.coefficients.gamma[:, :k])
    assert not torch.equal(ctx.coefficients.gamma[:, k:], mean.coefficients.gamma[:, k:])
    # 传进来的谱均值照样核形状、无梯度
    x = unit.project_in(z)
    with pytest.raises(ValueError):
        unit.dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, GRID.coords, spectrum.complement_eigenvalue[:1].reshape(1, 1))
    with pytest.raises(ValueError, match="lambda_perp"):
        unit.dynamics.prepare_context(x, spectrum.eigenvalues, spectrum.basis, GRID.coords)    # 开着也必须给（K < N）


def test_unit_complement_dynamics_is_grid_independent(wide_e):
    """BE 下条件网络的 g 输入恒为 0，A_perp 只取决于 λ_⊥：unit 时三种网格的补空间阻尼和转速逐位相同，mean 时不同。"""
    torch.manual_seed(0)
    fields = {}
    for n in (16, 12, 8):
        grid = regular_grid(n, n)
        fields[n] = (grid, make_z(1, seed=4)[:, :1].expand(1, n*n, E_WIDE).contiguous())   # 常数场：审查里 0.949 / 0.906 / 0.767 的那种
    rows = {}
    for perp in ("mean", "unit"):
        model = built(perp)
        rows[perp] = {}
        for n, (grid, z) in fields.items():
            spectrum, ctx = context_of(model, z, grid)
            k = spectrum.eigenvalues.shape[1]
            c = ctx.coefficients
            rows[perp][n] = (spectrum.complement_eigenvalue.item(), c.gamma[0, k], c.omega[0, k], c.a_blocks[0, k])
    means = [rows["mean"][n][0] for n in (16, 12, 8)]
    assert means[0] > means[1] > means[2] and means[0]-means[2] > .1                          # 均值随网格变
    for n in (12, 8):
        assert all(torch.equal(a, b) for a, b in zip(rows["unit"][16][1:], rows["unit"][n][1:]))
        assert not torch.equal(rows["mean"][16][1], rows["mean"][n][1])


def test_forward_equals_the_mean_model_with_lambda_perp_set_to_one(wide_e, one_thread, monkeypatch):
    z, controls, duration = make_z(2, seed=1), make_controls([1., 2.], seed=1), durations(1., 2.)
    unit = built("unit")(z, controls, duration, GRID)
    mean_model = built("mean")
    off = mean_model(z, controls, duration, GRID)
    assert torch.isfinite(unit).all() and not torch.equal(unit, off)
    original = mean_model.spectrum.spectrum_for

    def ones(*args, **kwargs):
        res = original(*args, **kwargs)
        return dataclasses.replace(res, complement_eigenvalue=torch.ones_like(res.complement_eigenvalue))
    monkeypatch.setattr(mean_model.spectrum, "spectrum_for", ones)
    assert torch.equal(mean_model(z, controls, duration, GRID), unit)


def test_taper_target_follows_the_switch(wide_e):
    """和截断处平滑收拢一起开：收拢的目标值也是 1（喂给 A 的模态特征值 = taper(λ, λ_{K+1}, 1)）。"""
    z = make_z(2, seed=3)
    spectrum, ctx = context_of(built("unit", taper=.5), z, GRID)
    _, ref = context_of(built("mean", taper=.5), z, GRID, perp_override=torch.ones_like)
    assert torch.equal(coefficients(ctx), coefficients(ref))
    _, mean = context_of(built("mean", taper=.5), z, GRID)
    k = spectrum.eigenvalues.shape[1]
    assert not torch.equal(ctx.coefficients.gamma[:, :k], mean.coefficients.gamma[:, :k])      # 窗宽 0.5：模态行也被拉向不同的目标
    cutoff = built("unit", taper=.5).cutoff_eigenvalue(spectrum)
    fed = taper_cutoff_eigenvalues(spectrum.eigenvalues, cutoff, torch.ones(2), .5)
    assert (fed >= spectrum.eigenvalues).all() and (fed <= 1).all()


def test_snapshot_and_parameters(wide_e):
    unit, mean = built("unit"), built("mean")
    assert training._model_config(unit)["dynamics"]["complement_eigenvalue"] == "unit"
    assert "complement_eigenvalue" not in training._model_config(mean)["dynamics"]            # 默认值不进检查点快照
    assert training._model_config(mean) != training._model_config(unit)                       # 两种检查点互相读会报 mismatch
    assert sum(p.numel() for p in unit.parameters()) == sum(p.numel() for p in mean.parameters())
    assert unit.dynamics.expansion_rate == mean.dynamics.expansion_rate                       # 界的常数不变


# ---------- 2. 变体、协议、标定文件 ----------

def test_defaults_add_no_variant_keys(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    write_cal(tree, f"{LADDER}~s1m.yaml")
    base_variant, base = checks.v7_variant(), checks.load_protocol()
    monkeypatch.setenv(checks.COMPLEMENT_EIGENVALUE_ENV, "mean")
    assert checks.v7_variant() == base_variant and checks.load_protocol() == base
    assert "complement_eigenvalue" not in base["model"]["dynamics"]
    assert checks.v7_calibration_path().name == f"{LADDER}~s1m.yaml"


def test_unit_enters_the_calibration_name_the_protocol_and_the_model(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    write_cal(tree, f"{LADDER}~s1m.yaml")
    ladder = checks.load_protocol()
    monkeypatch.setenv(checks.COMPLEMENT_EIGENVALUE_ENV, "unit")
    variant = checks.v7_variant()
    assert variant["complement_eigenvalue"] == "unit" and checks.complement_eigenvalue_suffix(variant) == "~perp1"
    assert checks.v7_calibration_path().name == f"{LADDER}~s1m~perp1.yaml"
    assert checks.load_protocol().get("v7_uncalibrated") is True                             # 阶梯本档的标定不被读到
    write_cal(tree, f"{LADDER}~s1m~perp1.yaml", time_weight=.2, space_weight=.3)
    protocol = checks.load_protocol()
    assert protocol["model"]["dynamics"]["complement_eigenvalue"] == "unit"
    # 和阶梯只差这一个动力学键和 λ
    strip = lambda c: {**c, "model": {**c["model"], "dynamics": {k: v for k, v in c["model"]["dynamics"].items()
                                                               if k != "complement_eigenvalue"}},
                       "loss": {k: v for k, v in c["loss"].items() if k not in ("time_weight", "space_weight")}}
    assert strip(protocol) == strip(ladder)
    model = checks.build_full_model(protocol, torch.device("cpu"))
    assert model.dynamics.config.complement_eigenvalue == "unit"
    # 和均衡分母一起开：固定顺序 ~cnbal~perp1
    monkeypatch.setenv(checks.CONSISTENCY_NORMALIZATION_ENV, "balanced")
    assert checks.v7_calibration_path().name == f"{LADDER}~s1m~cnbal~perp1.yaml"


@pytest.mark.parametrize("env,message", [
    (dict(PO_JEPA_COMPLEMENT_EIGENVALUE="one"), "must be one of"),
    (dict(PO_JEPA_BOUNDED_EXPANSION="off", PO_JEPA_COMPLEMENT_EIGENVALUE="unit"), "main structure"),
])
def test_bad_variants_refused(tree, monkeypatch, env, message):
    if env.get("PO_JEPA_BOUNDED_EXPANSION") == "off":
        monkeypatch.delenv(checks.BOUNDED_EXPANSION_ENV)
        env = {k: v for k, v in env.items() if k != "PO_JEPA_BOUNDED_EXPANSION"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match=message):
        checks.v7_variant()


def test_v6_refuses_the_switch(monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(checks.PROTOCOL_ENV, raising=False)
    monkeypatch.setenv(checks.COMPLEMENT_EIGENVALUE_ENV, "unit")
    with pytest.raises(ValueError):
        checks.v7_variant()


def test_conditions_and_calibration_write(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    monkeypatch.setenv(checks.COMPLEMENT_EIGENVALUE_ENV, "unit")
    for condition in ("po_jepa_full", "po_jepa_no_consistency", None):                      # None = 标定类命令：要重新标定，放行
        checks.require_variant_allowed(condition)
    for condition in ("matched_transformer", "painter_only", "identity"):
        with pytest.raises(ValueError, match="补空间特征值"):
            checks.require_variant_allowed(condition)
    path = workflow.write_v7_calibration(dict(sigma_z=.7, time_weight=None, space_weight=None), "test")
    assert path.name == f"{LADDER}~s1m~perp1.yaml"
    # 自己建别的条件、和别的任务共用预登记的命令（补跑标定、check-addon、equal-step）在子进程里也拦（同 CNORM1 Codex P2）
    with pytest.raises(ValueError, match="补空间特征值"):
        checks.require_consistency_switches_allowed(None, "equal-step", builds_other_conditions=True)
    checks.require_consistency_switches_allowed(None, "calibrate")


# ---------- 3. run.py、任务环境、汇总、任务表 ----------

def test_run_py_passes_the_flag(monkeypatch, tmp_path):
    for extra in (("run", "--condition", "po_jepa_full"), ("run", "--condition", "po_jepa_no_consistency"), ("calibrate",)):
        code, seen = _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--scale", "1m", "--complement-eigenvalue", "unit")
        assert code == 0 and seen[-1]["PO_JEPA_COMPLEMENT_EIGENVALUE"] == "unit"


@pytest.mark.parametrize("extra", [
    ("run", "--condition", "matched_transformer", "--complement-eigenvalue", "unit"),
    ("run", "--condition", "identity", "--complement-eigenvalue", "unit"),
    ("run", "--condition", "painter_only", "--complement-eigenvalue", "unit"),
    ("calibrate-addon", "--complement-eigenvalue", "unit"),
    ("equal-step", "--complement-eigenvalue", "unit"),
])
def test_run_py_refuses(monkeypatch, tmp_path, extra):
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--scale", "1m")


def test_run_py_refuses_an_inherited_value_without_the_flag(monkeypatch, tmp_path):
    """以前的任务行不写这个开关；残留的环境变量不能把它悄悄跑成别的结构。"""
    env = dict(PO_JEPA_COMPLEMENT_EIGENVALUE="unit")
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m", env=env)
    with pytest.raises(SystemExit):                                                          # 和参数不一致
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m",
                "--complement-eigenvalue", "mean", env=env)
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m",
                         "--complement-eigenvalue", "unit", env=env)
    assert code == 0 and seen[-1]["PO_JEPA_COMPLEMENT_EIGENVALUE"] == "unit"


def test_job_env_restores_the_switch(tmp_path, monkeypatch):
    plan = load_module(TOOLS/"plan_v7.py", "plan_v7_cnorm3")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    job = dict(dataset="double_well-2000", seed=1703, updates=20000)
    (tmp_path/"a").mkdir(); (tmp_path/"a/job.json").write_text(json.dumps(dict(job, variant=dict(scale="1m"))))
    plan._job_env(tmp_path/"a")
    assert os.environ["PO_JEPA_COMPLEMENT_EIGENVALUE"] == "mean"
    (tmp_path/"b").mkdir()
    (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=dict(scale="1m", complement_eigenvalue="unit"))))
    plan._job_env(tmp_path/"b")
    assert os.environ["PO_JEPA_COMPLEMENT_EIGENVALUE"] == "unit"


def test_summary_labels():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_cnorm3")
    small = load_module(TOOLS/"summarize_small_validation.py", "small_cnorm3")
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_cnorm3")
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                   bounded_expansion="be", painter="on", scale="1m", complement_eigenvalue="unit")
    assert summary._variant_suffix(dict(variant=variant)) == "~dyadic~K16c~invb~be~paint~s1m~perp1" == checks.variant_suffix(variant)
    both = dict(variant, consistency_normalization="balanced")
    assert summary._variant_suffix(dict(variant=both)) == "~dyadic~K16c~invb~be~paint~s1m~cnbal~perp1" == checks.variant_suffix(both)
    assert small.variant_label(variant) == "dyadic-invb-K16c-be-paint-s1m-perp1"
    assert jobs.scale_method_root("1m", "perp1").endswith(small.variant_label(variant))


def test_job_lines():
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_cnorm3_lines")
    lines = jobs.job_lines("scale-method", scales=("1m",), method="perp1", scenes=("double_well",))
    runs = [l for l in lines if l.startswith("python run.py")]
    assert sum(l.startswith("python run.py calibrate") for l in runs) == 1 and sum(l.startswith("python run.py run") for l in runs) == 1
    assert all(l.count("--complement-eigenvalue") == 1 and "--complement-eigenvalue unit" in l and "--consistency-normalization lemma" in l
               for l in runs)
    other = jobs.job_lines("scale-method", scales=("1m",), method="balanced", scenes=("double_well",))
    assert all("--complement-eigenvalue mean" in l for l in other if l.startswith("python run.py"))

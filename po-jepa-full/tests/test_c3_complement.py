"""C3：补空间（方案 B，主结构 K16c：前 K 个模态 + 补空间整体保留），以及它和“K 取满”的等价关系（Jerry 2026-11-22）。
CLEAN（2026-12-14）：K 消融的 32/64/full 变体（协议开关、任务表 c3/c3-xavier、汇总 c3）已删，文件从 test_c3_mode_ablation.py
改名；模型层（GraphConfig 的 max_modes、fixed_modes）没动，这里仍用 K 取满、K = 32 的小模型核方案 B 的数学性质。

对照：方案 `small-validation-results/c3-plan/2026-11-22_mode-ablation-plan.md` §1、§3；诊断报告
`small-validation-results/c2/2026-11-22_direct-prediction-diagnosis.md` §5。方案 B：
    Y = Psi C + R,  P_perp = I - Psi Psi^T,  C(0) = Psi^T X,  R(0) = P_perp X,
    dC/dt = A(Lambda,g) C + Psi^T [B(X,a) + F(Y,X,a)],   dR/dt = A(lambda_perp,g) R + P_perp [B(X,a) + F(Y,X,a)],
    Z_hat = Z + P_out(Y_tau) - P_out(Y_0),   lambda_perp = mean(lambda_{K+1..N}).
它等于“K 取满、但把 lambda_{K+1..N} 全换成 lambda_perp”的模型（§1 的 K16 ⊂ B16 ⊂ K 取满）。
"""
import math

import pytest
import torch

from po_jepa import datasets, theory_bounds
from po_jepa.dynamics import DynamicsConfig, IntegratorConfig, ModalDynamics
from po_jepa.geometry import regular_grid
from po_jepa.model import POJEPA, ProjectionConfig
from po_jepa.runtime import checks, training
from po_jepa.spectral import GraphConfig, GraphSpectrum, SpectralResult

from test_s28b_dyadic_zero_init import E, config, make_batch, make_controls, make_z

GRID = regular_grid(8, 8)
N = 64


def make_model(*, modes=8, fixed=True, complement="none", head_std=.05, seed=1703):
    """S28b 的小模型（encoder 建图、残差读出、token 驱动，E=32），头部放大到 0.05 让 B/F 有明显贡献。"""
    torch.manual_seed(seed)
    dynamics = {**checks.load_protocol()["model"]["dynamics"], "forcing_space": "token", "head_weight_std": head_std}
    if complement != "none":
        dynamics["complement"] = complement
    graph = GraphConfig(16, 1703, .125, 4., modes, 1e-10, 1e-8, affinity_source="encoder", feature_dim=E, fixed_modes=fixed)
    return POJEPA(ProjectionConfig(E, 64, readout="residual"), GraphSpectrum(graph),
                  ModalDynamics(DynamicsConfig(**dynamics)), IntegratorConfig(**checks.load_protocol()["model"]["integrator"]))


def durations(*values):
    return torch.tensor(values, dtype=torch.float64)


def patch_spectrum(monkeypatch, model, change):
    """把 spectrum_for 的结果换成 change(result)（同一类型、同一设备精度），用来改特征值或换基底的取法。"""
    original = model.spectrum.spectrum_for
    def wrapped(*args, **kwargs):
        return change(original(*args, **kwargs))
    monkeypatch.setattr(model.spectrum, "spectrum_for", wrapped)


def tail_replaced(result, k):
    """K 取满的谱，把 lambda_{k+1..N} 全换成它们的均值 lambda_perp（float64 先换，再转模型副本）。"""
    values = result.eigenvalues_cpu.clone()
    values[:, k:] = values[:, k:].mean(-1, keepdim=True)
    return SpectralResult(values, result.basis_cpu, values.to(dtype=torch.float32), result.basis, result.diagnostics,
                          result.complement_eigenvalue_cpu, result.complement_eigenvalue)


# ---------- 1. 默认开关逐位不变 ----------

def test_default_complement_is_bitwise_the_existing_model():
    """complement 不写和写 "none"：参数、随机数消耗、预测逐位相同；model_config 快照里没有 complement 键（旧检查点照样能读）。"""
    torch.manual_seed(3)
    a = make_model()
    state_a = torch.get_rng_state().clone()
    b = make_model(complement="none")
    assert torch.equal(state_a, torch.get_rng_state())
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert na == nb and torch.equal(pa, pb)
    z, ctl = make_z(2), make_controls([2., 3.5])
    assert torch.equal(a(z, ctl, durations(2., 3.5), GRID), b(z, ctl, durations(2., 3.5), GRID))
    assert "complement" not in training._model_config(a)["dynamics"]
    assert training._model_config(make_model(complement="shared"))["dynamics"]["complement"] == "shared"


def test_complement_adds_no_parameters_and_same_rng():
    """A_perp 用同一个条件网络：方案 B 不加参数，构造消耗的随机数相同，初始参数逐位相同。"""
    a, b = make_model(), make_model(complement="shared")
    assert [(n, p.shape) for n, p in a.named_parameters()] == [(n, p.shape) for n, p in b.named_parameters()]
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


# ---------- 2. 方案 B = K 取满、尾部特征值换成 lambda_perp ----------

@pytest.mark.parametrize("k", [8, 16])
def test_complement_equals_full_basis_with_tail_eigenvalues_replaced(monkeypatch, k):
    """§1：B16 与“K 取满、lambda_{K+1..N} 全换成 lambda_perp”的预测相同（核 R 的初值、强迫项分配 P_perp、A_perp 和读出）。"""
    b = make_model(modes=k, complement="shared")
    full = make_model(modes=1024, fixed=False)
    full.load_state_dict(b.state_dict())
    patch_spectrum(monkeypatch, full, lambda r: tail_replaced(r, k))
    z, ctl = make_z(3), make_controls([1., 3.5, 6.])
    tau = durations(1., 3.5, 6.)
    out_b, out_full = b(z, ctl, tau, GRID), full(z, ctl, tau, GRID)
    scale = (out_full-z).abs().max()
    assert scale > 1e-3                                      # 确实动了
    gap = (out_b-out_full).abs().max()
    assert gap <= 1e-5*float(out_full.abs().max())          # float32 累积误差量级（两边求和顺序不同）
    # 截断模型（同一组参数）明显不同：补空间确实进了预测
    trunc = make_model(modes=k)
    trunc.load_state_dict(b.state_dict())
    assert (trunc(z, ctl, tau, GRID)-out_b).abs().max() > 1000*gap


def test_complement_initial_state_and_lambda_perp():
    """C0 = Psi^T X、R0 = X - Psi Psi^T X（Y0 = X），R0 与 Psi 正交；lambda_perp = (tr L - Σ_{k≤K} λ_k)/(N - K)。"""
    model = make_model(complement="shared")
    z = make_z(2)
    q = model.prepare_query(z, GRID)
    basis, x = q.spectrum.basis, q.projected
    assert q.initial_coefficients.shape == (2, 8+N, 64)
    c0, r0 = q.initial_coefficients[:, :8], q.initial_coefficients[:, 8:]
    assert torch.allclose(c0, basis.transpose(1, 2)@x, atol=0, rtol=0)
    assert torch.allclose(basis@c0+r0, x, atol=1e-5)
    assert (basis.transpose(1, 2)@r0).abs().max() < 1e-4
    lap = model.spectrum.normalized_laplacian(model.spectrum.affinity(z, GRID)).laplacian
    trace = lap.diagonal(dim1=-2, dim2=-1).sum(-1)
    expected = (trace-q.spectrum.eigenvalues_cpu.sum(-1))/(N-8)
    assert torch.allclose(q.spectrum.complement_eigenvalue_cpu, expected, atol=1e-12, rtol=1e-10)
    assert q.spectrum.complement_eigenvalue_cpu.dtype == torch.float64 and q.spectrum.complement_eigenvalue.dtype == torch.float32
    assert torch.equal(q.dynamics.complement_eigenvalue, q.spectrum.complement_eigenvalue)
    # A 系数：前 K 行是模态的，后 N 行是同一组 A(lambda_perp, g)
    gamma = q.dynamics.coefficients.gamma
    assert gamma.shape == (2, 8+N, 32) and torch.equal(gamma[:, 8:], gamma[:, 8:9].expand(-1, N, -1))
    perp = model.dynamics._condition_free(q.spectrum.complement_eigenvalue[:, None], q.dynamics.pooled)
    assert torch.equal(gamma[:, 8], perp.gamma[:, 0]) and torch.equal(q.dynamics.coefficients.omega[:, 8], perp.omega[:, 0])
    # 截断模型：没有 R，也没有 lambda_perp
    plain = make_model().prepare_query(z, GRID)
    assert plain.initial_coefficients.shape == (2, 8, 64) and plain.dynamics.complement_eigenvalue is None


# ---------- 3. 基底不变性 ----------

def _signs(result, generator):
    signs = torch.where(torch.rand(result.basis_cpu.shape[-1], generator=generator) < .5, -1., 1.).double()
    basis = result.basis_cpu*signs
    return SpectralResult(result.eigenvalues_cpu, basis, result.eigenvalues, basis.float(), result.diagnostics,
                          result.complement_eigenvalue_cpu, result.complement_eigenvalue)


def _rotate_tail(result, k, generator):
    """尾部（特征值都换成 lambda_perp 的那 N-k 列）是一个重根子空间：在里面任意正交旋转。"""
    result = tail_replaced(result, k)
    q = torch.linalg.qr(torch.randn(N-k, N-k, generator=generator, dtype=torch.float64))[0]
    basis = result.basis_cpu.clone()
    basis[:, :, k:] = basis[:, :, k:]@q
    return SpectralResult(result.eigenvalues_cpu, basis, result.eigenvalues, basis.float(), result.diagnostics,
                          result.complement_eigenvalue_cpu, result.complement_eigenvalue)


@pytest.mark.parametrize("variant", ["complement", "full"])
def test_prediction_invariant_to_eigenvector_signs(monkeypatch, variant):
    """翻特征向量符号，B16 和 K 取满的预测不变（A 只看 lambda 和 g，token 式强迫与 Psi -> Psi Q 协变）。"""
    model = make_model(complement="shared") if variant == "complement" else make_model(modes=1024, fixed=False)
    z, ctl, tau = make_z(2), make_controls([2., 5.]), durations(2., 5.)
    before = model(z, ctl, tau, GRID)
    g = torch.Generator().manual_seed(7)
    patch_spectrum(monkeypatch, model, lambda r: _signs(r, g))
    after = model(z, ctl, tau, GRID)
    assert (after-before).abs().max() <= 1e-5*float(before.abs().max())


def test_full_basis_invariant_to_rotation_inside_a_repeated_eigenspace(monkeypatch):
    """K 取满时 Psi A(Lambda) Psi^T 只取决于 L：重根子空间内任意旋转，预测不变（方案 §2.2 的论证）。"""
    model = make_model(modes=1024, fixed=False)
    z, ctl, tau = make_z(2), make_controls([2., 5.]), durations(2., 5.)
    patch_spectrum(monkeypatch, model, lambda r: tail_replaced(r, 8))
    before = model(z, ctl, tau, GRID)
    g = torch.Generator().manual_seed(9)
    monkeypatch.undo()
    patch_spectrum(monkeypatch, model, lambda r: _rotate_tail(r, 8, g))
    after = model(z, ctl, tau, GRID)
    assert (after-before).abs().max() <= 1e-5*float(before.abs().max())


# ---------- 4. 闭式和零时长 ----------

def _silence_forcing(model):
    """B = 0、F = 0：动作场和残差的输出层、注意力 value 清零。"""
    with torch.no_grad():
        for layer in (model.dynamics.token_b_net[2], model.dynamics.token_residual_net[2]):
            layer.weight.zero_(); layer.bias.zero_()
        model.dynamics.token_v.weight.zero_()


def test_free_complement_follows_closed_form():
    """B = F = 0 时 R(tau) = exp(A_perp tau) R(0)、C(tau) = exp(A tau) C(0)（式 11 的闭式）。"""
    model = make_model(complement="shared")
    _silence_forcing(model)
    z, ctl, tau = make_z(2), make_controls([2.5, 6.]), durations(2.5, 6.)
    q = model.prepare_query(z, GRID)
    final = model.dynamics.integrate_segments(q.initial_coefficients, ctl, q.dynamics, duration=tau, config=model.integrator).final
    co = q.dynamics.coefficients
    exact = model.dynamics.free_propagate(q.initial_coefficients, gamma=co.gamma, omega=co.omega, duration=tau)
    assert torch.allclose(final, exact, atol=1e-5, rtol=1e-4)
    assert (final[:, 8:]-exact[:, 8:]).abs().max() <= 1e-5
    assert (q.spectrum.basis.transpose(1, 2)@final[:, 8:]).abs().max() < 1e-4   # R 留在正交补里


@pytest.mark.parametrize("variant", ["complement", "full", "k32"])
def test_zero_duration_is_identity(variant):
    """tau = 0 时 Z_hat 逐位等于 Z。"""
    kwargs = dict(complement="shared") if variant == "complement" else (dict(modes=1024, fixed=False) if variant == "full"
                                                                        else dict(modes=32))
    z, ctl = make_z(2), make_controls([3., 3.])
    assert torch.equal(make_model(**kwargs)(z, ctl, durations(0., 0.), GRID), z)


@pytest.mark.parametrize("modes,fixed", [(64, True), (1024, False)])
def test_complement_is_empty_when_the_basis_is_full(modes, fixed):
    """K = N（K64c 在 8×8 上、或 K 取满）时补空间为空：不建 R，状态 K 行，预测和不加补空间的同 K 模型逐位相同。"""
    z, ctl = make_z(2), make_controls([3., 3.])
    plain, kept = make_model(modes=modes, fixed=fixed), make_model(modes=modes, fixed=fixed, complement="shared")
    kept.load_state_dict(plain.state_dict())
    q = kept.prepare_query(z, GRID)
    assert q.initial_coefficients.shape == (2, N, 64) and q.dynamics.complement_eigenvalue is None
    assert kept.dynamics.state_rows(q.dynamics) == N and not kept.dynamics.has_complement(q.dynamics)
    with torch.no_grad():
        assert torch.equal(kept(z, ctl, durations(3., 3.), GRID), plain(z, ctl, durations(3., 3.), GRID))
    with pytest.raises(ValueError, match="lambda_perp"):
        kept.dynamics.prepare_context(q.projected, q.spectrum.eigenvalues, q.spectrum.basis, GRID.coords,
                                      torch.zeros(2, device=q.projected.device))


def test_complement_on_a_mixed_pair_of_grids():
    """K64c 的 16×16 → 8×8 那种情形（这里 K=16：8×8 有补空间，4×4 的 K = N 没有）：两个网格各自走对的分支。"""
    model = make_model(modes=16, complement="shared")
    fine = model.prepare_query(make_z(1), GRID)
    coarse = model.prepare_query(torch.randn(1, 16, E), regular_grid(4, 4))
    assert fine.initial_coefficients.shape == (1, 16+N, 64) and fine.dynamics.complement_eigenvalue is not None
    assert coarse.initial_coefficients.shape == (1, 16, 64) and coarse.dynamics.complement_eigenvalue is None


def test_complement_with_fourier_or_modal_forcing_is_refused():
    """fixed_fourier 没有 lambda_perp，报错；modal 模式不接补空间。"""
    z = make_z(1)
    with pytest.raises(ValueError, match="forcing_space"):
        DynamicsConfig(**{**checks.load_protocol()["model"]["dynamics"], "forcing_space": "modal", "complement": "shared"})
    with pytest.raises(ValueError, match="complement"):
        DynamicsConfig(**{**checks.load_protocol()["model"]["dynamics"], "forcing_space": "token", "complement": "mean"})
    from po_jepa.fourier import FourierConfig, FourierSpectrum
    model = make_model(complement="shared")
    graph = model.spectrum.config
    model.spectrum = FourierSpectrum(FourierConfig(graph.q_dim, graph.q_seed, graph.sigma_x, graph.sigma_z, graph.max_modes,
        graph.diagnostic_atol, graph.diagnostic_rtol, affinity_source=graph.affinity_source, feature_dim=graph.feature_dim,
        fixed_modes=True))
    with pytest.raises(ValueError, match="lambda_perp"):
        model.prepare_query(z, GRID)


# ---------- 6. 梯度 ----------

def test_spectrum_stays_stopped_and_gradient_reaches_a_perp():
    """谱分支仍停梯度；A_perp 的梯度回到条件网络（只对补空间 R 的读出求导也有梯度）。"""
    model = make_model(complement="shared")
    z = make_z(2).requires_grad_()
    q = model.prepare_query(z, GRID)
    assert not q.spectrum.basis.requires_grad and not q.spectrum.eigenvalues.requires_grad
    assert not q.dynamics.complement_eigenvalue.requires_grad
    final = model.dynamics.integrate_segments(q.initial_coefficients, make_controls([3., 3.]), q.dynamics,
                                              duration=durations(3., 3.), config=model.integrator).final
    final[:, 8:].square().sum().backward()
    trunk = model.dynamics.condition_trunk[0].weight.grad
    assert trunk is not None and trunk.abs().sum() > 0
    assert model.dynamics.gamma_head.weight.grad.abs().sum() > 0 and z.grad.abs().sum() > 0


# ---------- 7. 训练损失、理论界在新变体下能跑通 ----------

# K16c_mixed：K=16 + 补空间，细网格 8×8 有补空间、粗网格 4×4 的 K = N 没有（对应 K64c 的 16×16 → 8×8）
VARIANTS = dict(K16c=dict(complement="shared"), K16c_mixed=dict(modes=16, complement="shared"), K32=dict(modes=32),
                Kfull=dict(modes=1024, fixed=False))


@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("partition", ["bisection", "dyadic"])
def test_training_step_and_bounds_are_finite(name, partition):
    """时间一致性（二等分、多段切分）、空间一致性（8×8 → 4×4）、JEPA 一次更新，和引理 5.3/5.4 的界都有限。"""
    kwargs = dict(VARIANTS[name])
    if name == "K32":
        kwargs["modes"] = 8   # 粗网格 4×4 只有 16 个 token；固定 K 族在这个小网格上用 K=8 代表
    model = make_model(**kwargs)
    batch = make_batch([1., 2., 4., 8.])
    model.train()
    optimizer = training.make_optimizer(model)
    result = training.train_step(model, optimizer, batch, loss_config=config(partition), completed_steps=3)
    assert all(math.isfinite(v) for v in result.loss_values.values()) and result.loss_values["space"] > 0
    model.eval()
    with torch.no_grad():
        z, ctl = batch.raw_z[:1], make_controls([4.])
        bound = theory_bounds.temporal_partition_bound(model, z, ctl, (1., 1., 2.), GRID)
        assert all(math.isfinite(v) for v in bound["lhs"]) and math.isfinite(bound["sharp"])
        space = theory_bounds.spatial_partition_bound(model, z, ctl, (2., 2.), batch.transfer)
        assert all(math.isfinite(v) for v in space["lhs"])


def test_rollout_supervision_runs_with_complement():
    from po_jepa import rollout_supervision
    model = make_model(complement="shared")
    batch = make_batch([2., 4.])
    cfg = config("dyadic")
    predictions = rollout_supervision.rollout_predictions(model, batch.raw_z, batch.controls, batch.tau, batch.sigma, GRID,
                                                          config=cfg, step=0, sample_ids=batch.sample_ids)
    assert torch.isfinite(predictions.direct).all()


# ---------- 协议、标定文件名、变体记录 ----------

@pytest.fixture
def v7(monkeypatch):
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.UPDATES_ENV, "10000")
    for name in (checks.PARTITION_ENV, checks.READOUT_INIT_ENV, checks.MODES_ENV, checks.COMPLEMENT_ENV):
        monkeypatch.delenv(name, raising=False)
    old = datasets._set_for_tests(datasets.DatasetSpec("double_well", 2000))
    yield
    datasets._set_for_tests(old)


def test_default_protocol_is_k16_fixed_and_unchanged(v7):
    config = checks.load_protocol()
    assert config["model"]["graph"]["max_modes"] == 16 and config["model"]["graph"]["fixed_modes"] is True
    assert "complement" not in config["model"]["dynamics"]
    assert checks.v7_variant() == checks.V7_VARIANT_DEFAULT
    assert checks.v7_calibration_path().name == "double_well-2000-u10000.yaml"


def test_complement_variant_sets_protocol_calibration_and_job_record(v7, monkeypatch):
    """K16c 写进协议（dynamics.complement，graph 仍是 K = 16 固定），标定文件、job.json、预登记按变体分开；参数量不变。
    --modes 16 显式写出时（阶梯任务行的写法）和不写相同。"""
    from po_jepa.runtime import comparison, v7jobs, workflow
    default_model, _ = comparison.build_condition("po_jepa_full", torch.device("cpu"))
    monkeypatch.setenv(checks.PARTITION_ENV, "dyadic")
    monkeypatch.setenv(checks.READOUT_INIT_ENV, "xavier")
    monkeypatch.setenv(checks.MODES_ENV, "16")
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "shared")
    config = checks.load_protocol()
    assert config["model"]["graph"]["max_modes"] == 16 and config["model"]["graph"]["fixed_modes"] is True
    assert config["model"]["dynamics"]["complement"] == "shared"
    assert checks.v7_calibration_path().name == "double_well-2000-u10000~dyadic~K16c.yaml"
    assert config["v7_uncalibrated"]
    with pytest.raises(ValueError, match="还没标定"):
        workflow.require_calibrated_weights()
    model, _ = comparison.build_condition("po_jepa_full", torch.device("cpu"))
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in default_model.parameters()) == 227_617
    assert model.spectrum.config.max_modes == 16 and model.dynamics.config.complement == "shared"
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared")
    assert v7jobs.with_variant(dict(condition="po_jepa_full")) == dict(condition="po_jepa_full", variant=variant)


def test_mode_variant_env_contract(v7, monkeypatch):
    """CLEAN：K 只收 16（32、64、full 已删）；补空间只收 none / shared；非 v7 协议下设了补空间报错。"""
    for removed in ("32", "64", "full", "48"):
        monkeypatch.setenv(checks.MODES_ENV, removed)
        with pytest.raises(ValueError, match=checks.MODES_ENV):
            checks.v7_variant()
    monkeypatch.setenv(checks.MODES_ENV, "16")
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "mean")
    with pytest.raises(ValueError, match=checks.COMPLEMENT_ENV):
        checks.v7_variant()
    monkeypatch.setenv(checks.COMPLEMENT_ENV, "shared")
    monkeypatch.delenv(checks.PROTOCOL_ENV)
    with pytest.raises(ValueError, match="v7"):
        checks.load_protocol()


def test_variant_suffix_agrees_between_runtime_and_summary():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("summarize_v7_c3", Path(__file__).resolve().parents[1]/"tools/summarize_v7.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for variant in (dict(temporal_partition="dyadic", readout_init="xavier"),
                    dict(temporal_partition="dyadic", readout_init="xavier", complement="shared"),
                    dict(temporal_partition="bisection", readout_init="xavier", complement="shared")):
        assert module._variant_suffix(dict(variant=variant)) == checks.variant_suffix(variant)
    assert checks.variant_suffix(dict(temporal_partition="dyadic", readout_init="xavier", complement="shared")) == "~dyadic~K16c"
    # 删掉的变体（K 消融、零初始化）的旧任务：汇总直接报错，不悄悄并进别的组
    for old in (dict(temporal_partition="dyadic", readout_init="xavier", modes="32"),
                dict(temporal_partition="dyadic", readout_init="zero", complement="shared")):
        with pytest.raises(ValueError, match="CLEAN"):
            module._variant_suffix(dict(variant=old))


def test_job_env_restores_mode_variant(tmp_path, monkeypatch):
    """评测工具（plan_v7._job_env）按 job.json 的 variant 设回补空间；默认变体显式设回默认，不受残留环境变量影响。"""
    import importlib.util, json, os
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("plan_v7_c3", Path(__file__).resolve().parents[1]/"tools/plan_v7.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(os, "environ", dict(os.environ, PO_JEPA_MODES="full", PO_JEPA_COMPLEMENT="shared"))
    job = dict(seed=1703, updates=10000, dataset="double_well-2000", condition="po_jepa_full")
    (tmp_path/"a").mkdir()
    (tmp_path/"a/job.json").write_text(json.dumps(job))
    module._job_env(tmp_path/"a")
    assert (os.environ["PO_JEPA_MODES"], os.environ["PO_JEPA_COMPLEMENT"]) == ("16", "none")
    (tmp_path/"b").mkdir()
    (tmp_path/"b/job.json").write_text(json.dumps(dict(job, variant=dict(temporal_partition="dyadic", readout_init="xavier",
                                                                         complement="shared"))))
    module._job_env(tmp_path/"b")
    assert (os.environ["PO_JEPA_MODES"], os.environ["PO_JEPA_COMPLEMENT"]) == ("16", "shared")


def test_run_py_passes_mode_flags(monkeypatch, tmp_path):
    """run.py --modes/--complement 转成环境变量；和已设的环境变量不同时报错；--modes 只收 16。"""
    import importlib.util, subprocess
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("run_c3", Path(__file__).resolve().parents[1]/"run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda argv, check, env: seen.append(env) or subprocess.CompletedProcess(argv, 0))
    common = ["calibrate", "--features-root", str(tmp_path), "--system", "double_well", "--trajectories", "2000",
              "--updates", "10000", "--device", "cpu"]
    assert run.main([*common, "--output", str(tmp_path/"o1"), "--modes", "16"]) == 0
    assert seen[-1]["PO_JEPA_MODES"] == "16" and "PO_JEPA_COMPLEMENT" not in seen[-1]
    assert run.main([*common, "--output", str(tmp_path/"o2"), "--complement", "shared"]) == 0
    assert seen[-1]["PO_JEPA_COMPLEMENT"] == "shared"
    for removed in ("32", "full"):
        with pytest.raises(SystemExit):
            run.main([*common, "--output", str(tmp_path/"o3"), "--modes", removed])
    monkeypatch.setenv("PO_JEPA_COMPLEMENT", "none")
    with pytest.raises(SystemExit):
        run.main([*common, "--output", str(tmp_path/"o4"), "--complement", "shared"])


def test_a_perp_gradient_is_isolated_from_the_modal_path():
    """Codex C3 P3-4：关掉 B、F、C（状态只有 R、只看自由项 A R），用分辨旋转的线性读出：gamma_head、omega_head 都有梯度，
    且和直接用条件网络在 lambda_perp 处算的 A(lambda_perp, g) 得到的梯度相同；R 行系数 detach 后梯度为零（测试本身能分辨）。"""
    model = make_model(complement="shared")
    q = model.prepare_query(make_z(2), GRID)
    dyn, K = model.dynamics, q.spectrum.basis.shape[2]
    torch.manual_seed(7)
    state = torch.cat((torch.zeros(2, K, 64), torch.randn(2, N, 64)), dim=1)
    weight = torch.randn(2, N, 64)

    def grads(a_blocks):
        model.zero_grad()
        loss = (weight*dyn.free_rhs(state, a_blocks)[:, K:]).sum()
        if not loss.requires_grad:
            return 0., 0.
        loss.backward(retain_graph=True)
        return (dyn.gamma_head.weight.grad.clone() if dyn.gamma_head.weight.grad is not None else torch.zeros(1),
                dyn.omega_head.weight.grad.clone() if dyn.omega_head.weight.grad is not None else torch.zeros(1))

    g_model, w_model = grads(q.dynamics.coefficients.a_blocks)
    assert g_model.abs().sum() > 0 and w_model.abs().sum() > 0
    reference = dyn._condition_free(q.dynamics.complement_eigenvalue.unsqueeze(1), q.dynamics.pooled).a_blocks
    g_ref, w_ref = grads(torch.cat((q.dynamics.coefficients.a_blocks[:, :K], reference.expand(-1, N, -1, -1, -1)), dim=1))
    assert torch.allclose(g_model, g_ref, rtol=1e-5, atol=1e-6) and torch.allclose(w_model, w_ref, rtol=1e-5, atol=1e-6)
    blocks = q.dynamics.coefficients.a_blocks
    g_cut, w_cut = grads(torch.cat((blocks[:, :K], blocks[:, K:].detach()), dim=1))
    assert float(torch.as_tensor(g_cut).abs().sum()) == 0. and float(torch.as_tensor(w_cut).abs().sum()) == 0.

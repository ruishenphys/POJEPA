"""验证点的只读稳定性观测（runtime.comparison.stability_snapshot、power_gain、jacobian_gain；BE 模型每个验证点写
validations/<步>/stability.json）。

CLEAN（2026-12-14）：这些测试原来在 test_stab_spectral_cap.py（STAB：谱范数上限、阻尼下限）里。STAB 删掉后观测只给 BE 用，
和 STAB 无关的几条搬到这里，改用不开 STAB 的模型；spectral_cap、damping_floor 两个键照写 0.0，文件格式不变。
"""
import json
import math
from types import SimpleNamespace

import pytest
import torch

from po_jepa import datasets
from po_jepa.runtime import checks, comparison

from test_be_bounded_expansion import make_be
from test_inv_readout_inverse import E, GRID, config, durations, make_controls, make_model, make_z, v7  # noqa: F401


def sigma_max(weight) -> float:
    return torch.linalg.svdvals(weight.detach().double())[0].item()


def inflate(model, factors=(3., .2, 2., 1.5, 40.)):
    """把 F 读状态的五个映射乘上不同的系数（快照记的是参数本身的谱范数，和缩放无关地逐个核对）。"""
    d = model.dynamics
    with torch.no_grad():
        d.token_q.weight.mul_(factors[0]); d.token_k.weight.mul_(factors[1]); d.token_v.weight.mul_(factors[2])
        d.token_residual_net[0].weight.mul_(factors[3]); d.token_residual_net[2].weight.mul_(factors[4])
    return model


def fake_windows(monkeypatch, seen=None):
    def windows(root, rows, *, split, device):
        assert split == "validation"
        if seen is not None:
            seen.extend(rows)
        z = make_z(len(rows), seed=9)
        return [SimpleNamespace(inputs=SimpleNamespace(raw_z=z[i:i+1], controls=make_controls([q.duration_cycles], seed=i),
                                                       duration=durations(q.duration_cycles), grid=GRID))
                for i, q in enumerate(rows)]
    monkeypatch.setattr(comparison.data, "load_windows", windows)


@pytest.mark.parametrize("build", ("plain", "be"))
def test_stability_snapshot_is_read_only_and_reports_independent_norms(v7, monkeypatch, tmp_path, build):
    model = inflate(make_model() if build == "plain" else make_be())
    model.train()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    seen = []
    fake_windows(monkeypatch, seen)
    identity, modes = checks._parameter_identity(model), [m.training for m in model.modules()]
    rng = torch.get_rng_state().clone()
    record = comparison.stability_snapshot(model, tmp_path, torch.device("cpu"))
    assert checks._parameter_identity(model) == identity and [m.training for m in model.modules()] == modes
    assert torch.equal(rng, torch.get_rng_state())
    assert "error" not in record and record["schema"] == "stability_snapshot_v1"
    assert record["spectral_cap"] == 0. and record["damping_floor"] == 0.                    # STAB 已删：键照写 0.0
    assert record["maps"] == ["token_q", "token_k", "token_v", "token_residual_net.0[:, :128]", "token_residual_net.2"]
    d = model.dynamics
    raw = (d.token_q.weight, d.token_k.weight, d.token_v.weight, d.token_residual_net[0].weight[:, :128], d.token_residual_net[2].weight)
    assert record["sigma"] == pytest.approx([sigma_max(w) for w in raw], rel=1e-9)
    assert not {"scale", "effective_sigma", "bound_per_token_norm", "bound_field_norm_at_start"} & set(record)
    norms = record["attention_operator_norm"]
    if build == "plain":   # 行和为 1：1 <= ||P||_2 <= sqrt(N)
        assert 1-1e-9 <= norms["min"] <= norms["median"] <= norms["max"] <= math.sqrt(64)+1e-9
    else:                  # BE 的列归一权重（引理 A）：||W̃||_2 <= 1
        assert 0 < norms["min"] <= norms["median"] <= norms["max"] <= 1+1e-9
    assert norms["max"] == pytest.approx(comparison.attention_operator_norm(model, make_z(4, seed=9), GRID).max().item(), rel=1e-9)
    assert record["unconstrained_sigma"]["token_b_net.0"] == pytest.approx(sigma_max(d.token_b_net[0].weight), rel=1e-9)
    if build == "plain":
        assert set(record["unconstrained_sigma"]) == {"p_in", "p_out", "token_b_net.0", "token_b_net.2"}
        assert record["unconstrained_sigma"]["p_in"] == pytest.approx(sigma_max(model.p_in.weight), rel=1e-9)
        assert "bounded_expansion" not in record
    else:
        assert "bounded_expansion" in record
    assert [q.duration_cycles for q in seen] == [1., 2., 4., 8.] and {q.start_tick for q in seen} == {0}
    assert {q.trajectory_id for q in seen} == {datasets.validation_ids()[0]}
    assert 0 <= record["gamma"]["min"] <= record["gamma"]["median"] <= record["gamma"]["max"]
    assert len(record["power_gain"]) == 4 and all(math.isfinite(v) and v > 0 for v in record["power_gain"])
    assert record["power_gain_relative_step"] == 1e-3 and 1 <= record["power_gain_iterations"] <= comparison.STABILITY_FD_ITERATIONS
    assert type(record["power_gain_converged"]) is bool and type(record["jacobian_gain_converged"]) is bool
    assert 1 <= record["jacobian_gain_iterations"] <= comparison.STABILITY_POWER_ITERATIONS
    assert len(record["jacobian_gain"]) == 4 and all(math.isfinite(v) and v > 0 for v in record["jacobian_gain"])
    json.dumps(record)


def test_power_gain_finds_the_top_singular_value_of_a_non_normal_map():
    """STAB1 审核 P3：J 非正规时（特征值全是 1、最大奇异值约 10.1），沿 J 自己迭代只会看到 1 附近；J^T J 的方向能量到最大奇异值。"""
    matrix = torch.eye(E)
    matrix[0, 1] = 10.
    top = torch.linalg.svdvals(matrix.double())[0].item()
    assert top == pytest.approx(10.099, rel=1e-3) and torch.linalg.eigvals(matrix).abs().max().item() == pytest.approx(1.)
    model = lambda z, controls, duration, grid: z @ matrix.T
    gain = comparison.power_gain(model, make_z(3), None, None, None)
    assert gain.tolist() == pytest.approx([top]*3, rel=5e-3)
    assert (gain <= top*(1+2e-3)).all()                           # 下界：不超过真实的最大奇异值（差分舍入内）


def test_power_gain_on_constant_input_and_unresolved_steps(monkeypatch):
    """常量输入（去均值后范数为 0）也量得出来；扰动小到 float32 分辨不出时报错，而不是报一个 0。"""
    model = lambda z, controls, duration, grid: 2*z
    constant = torch.ones(2, 64, E)
    assert comparison.power_gain(model, constant, None, None, None).tolist() == pytest.approx([2., 2.], rel=5e-2)
    assert comparison.power_gain(model, torch.zeros(2, 64, E), None, None, None).tolist() == pytest.approx([2., 2.], rel=1e-3)
    monkeypatch.setattr(comparison, "STABILITY_RELATIVE_STEP", 1e-9)
    with pytest.raises(ValueError, match="float32 resolution"):
        comparison.power_gain(model, constant, None, None, None)


def test_power_gain_does_not_touch_parameter_gradients():
    model = make_model()
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 3.)
    identity = checks._parameter_identity(model)
    gain = comparison.power_gain(model, make_z(2), make_controls([1., 2.]), durations(1., 2.), GRID, iterations=3)
    assert checks._parameter_identity(model) == identity and torch.isfinite(gain).all() and (gain > 0).all()
    assert all(torch.equal(parameter.grad, torch.full_like(parameter, 3.)) for parameter in model.parameters())


def test_jacobian_gain_finds_the_top_singular_value_and_is_read_only():
    """自动微分的雅可比放大：非正规的线性映射上收敛到最大奇异值（不是特征值）；在真模型上不动参数和梯度、不动全局随机数。"""
    matrix = torch.eye(E)
    matrix[0, 1] = 10.
    top = torch.linalg.svdvals(matrix.double())[0].item()
    linear = lambda z, controls, duration, grid: z @ matrix.T
    gain = comparison.jacobian_gain(linear, make_z(3), None, None, None)
    assert gain.shape == (3,) and gain.dtype == torch.float64 and gain.tolist() == pytest.approx([top]*3, rel=1e-4)
    assert (gain <= top*(1+1e-5)).all()                          # 下界
    model = make_model()
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 3.)
    identity, rng = checks._parameter_identity(model), torch.get_rng_state().clone()
    with torch.no_grad():                                         # 验证点上是在 no_grad 里调用的
        gain = comparison.jacobian_gain(model, make_z(2), make_controls([1., 2.]), durations(1., 2.), GRID, iterations=3)
    assert checks._parameter_identity(model) == identity and torch.equal(rng, torch.get_rng_state())
    assert torch.isfinite(gain).all() and (gain > 0).all()
    assert all(torch.equal(parameter.grad, torch.full_like(parameter, 3.)) for parameter in model.parameters())


def test_jacobian_gain_sees_what_a_finite_step_misses():
    """两个放大倍数为什么都记：很陡但会饱和的映射（尖的注意力就是这样）上，有限步长的差分远小于梯度看到的放大。
    这里 Phi(z) = tanh(1e5·z)，输入只有一个元素在 0（导数 1e5），其余在 1（导数为 0）。"""
    z = torch.ones(2, 64, E)
    z[:, 5, 7] = 0.
    steep = lambda point, controls, duration, grid: torch.tanh(1e5*point)
    jacobian = comparison.jacobian_gain(steep, z, None, None, None)
    finite = comparison.power_gain(steep, z, None, None, None)
    assert jacobian.tolist() == pytest.approx([1e5, 1e5], rel=1e-4)
    assert (finite < .02*jacobian).all() and (finite > 0).all()   # 差分步长约 1e-3：差商最多 2/(2e-3) = 1000


def test_power_gain_recovers_a_known_linear_map():
    """Phi(z) = z·M（对最后一维线性、M 对称）时，收敛到 M 的最大奇异值（= 主特征值的模）。"""
    g = torch.Generator().manual_seed(1)
    q, _ = torch.linalg.qr(torch.randn(E, E, generator=g))
    eigen = torch.linspace(.2, 1., E); eigen[-1] = 2.5
    matrix = (q*eigen) @ q.T
    model = lambda z, controls, duration, grid: z @ matrix
    gain = comparison.power_gain(model, make_z(3), None, None, None, iterations=40)
    assert gain.shape == (3,) and gain.dtype == torch.float64
    assert gain.tolist() == pytest.approx([2.5]*3, rel=2e-3)


def test_snapshot_records_errors_instead_of_failing(v7, monkeypatch, tmp_path):
    model = make_model()
    def broken(root, rows, *, split, device):
        raise ValueError("no cache here")
    monkeypatch.setattr(comparison.data, "load_windows", broken)
    record = comparison.stability_snapshot(model, tmp_path, torch.device("cpu"))
    assert record["error"] == "ValueError: no cache here" and len(record["sigma"]) == 5 and "power_gain" not in record
    # 只有放大倍数量不出来：其余观测照记，错误单独记
    fake_windows(monkeypatch)
    def no_gain(*args, **kwargs):
        raise ValueError("nonfinite power-iteration gain")
    monkeypatch.setattr(comparison, "power_gain", no_gain)
    record = comparison.stability_snapshot(model, tmp_path, torch.device("cpu"))
    assert "error" not in record and record["power_gain_error"] == "ValueError: nonfinite power-iteration gain"
    assert "power_gain" not in record and "gamma" in record and "attention_operator_norm" in record
    assert len(record["jacobian_gain"]) == 4 and "jacobian_gain_error" not in record      # 一个量不出来不挡另一个
    def no_jacobian(*args, **kwargs):
        raise RuntimeError("derivative not implemented")
    monkeypatch.setattr(comparison, "jacobian_gain", no_jacobian)
    record = comparison.stability_snapshot(model, tmp_path, torch.device("cpu"))
    assert record["jacobian_gain_error"] == "RuntimeError: derivative not implemented" and "jacobian_gain" not in record


def test_selection_writes_the_snapshot_only_for_bounded_expansion(v7, monkeypatch, tmp_path):
    fake_windows(monkeypatch)
    def validate(model, features, output, device, config):
        output.mkdir(parents=True)
        return dict(metric="future_jepa_distance", mean=1., windows=400)
    monkeypatch.setattr(comparison, "validate_condition", validate)
    monkeypatch.setattr(comparison, "save_checkpoint", lambda *a, **k: "0"*64)
    monkeypatch.setattr(comparison, "require_readout_inverse", lambda model: None)
    monkeypatch.setattr(comparison, "readout_restart_snapshot", lambda model, features, device: dict(stub=True))
    for name, model in (("on", make_be()), ("off", make_model())):
        row, best = comparison._selection("po_jepa_full", model, None, tmp_path, tmp_path/name, torch.device("cpu"), config("dyadic"),
                                          500, None, dict(source="test"), None)
        assert set(row) == {"step", "metric", "mean", "windows", "checkpoint", "checkpoint_sha256", "checkpoint_provenance"} and best is row
        path = tmp_path/name/"validations"/"0500"/"stability.json"
        assert path.exists() == (name == "on")
        assert (tmp_path/name/"validations"/"selection-0500.json").exists()
    record = json.loads((tmp_path/"on"/"validations"/"0500"/"stability.json").read_text())
    assert record["spectral_cap"] == 0. and len(record["power_gain"]) == 4 and len(record["jacobian_gain"]) == 4
    assert "bounded_expansion" in record

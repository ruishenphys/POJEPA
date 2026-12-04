"""FIX（排查清单 N8，2026-12-04）：谱求解不收敛时的兜底（spectral_backends.eigh_fallback，GraphSpectrum.lowest_eigenpairs）。

强制失败：把 torch.linalg.eigh 换成一个对“坏样本”抛 LinAlgError 的包装，核
1. 不抛错时一行都不走兜底，结果和直接 eigh 逐位相同、计数为 0；
2. 整批失败后逐样本重算：好样本逐位等于整批结果，坏样本换 scipy 驱动，特征值、前 k 个投影和原生结果一致，
   之后的检查（残差、正交、[0,2]）照做，计数 +1、发 RuntimeWarning；
3. 所有求解器都失败时报 ValueError（带样本号），不静默；
4. 非 LinAlgError 的错误（形状、设备等）不被兜底吞掉。
"""

import warnings

import numpy as np
import pytest
import torch

from po_jepa import spectral, spectral_backends
from po_jepa.geometry import regular_grid

REAL_EIGH = torch.linalg.eigh


def graph():
    return spectral.GraphSpectrum(spectral.GraphConfig(q_dim=16, q_seed=1703, sigma_x=.25, sigma_z=1., max_modes=128,
                                                       diagnostic_atol=1e-10, diagnostic_rtol=1e-8))


def laplacians(batch=3, side=4, seed=0):
    g = graph()
    x = .2*torch.randn(batch, side*side, 64, generator=torch.Generator().manual_seed(seed))   # 小尺度：图连通、谱间隙不退化
    return g, g.normalized_laplacian(g.affinity(x, regular_grid(side, side))).laplacian


def failing_eigh(bad):
    """torch.linalg.eigh 的替身：输入里含 `bad`（[N,N]）这个矩阵（单个或在批里）就抛 LinAlgError，否则照原样算。"""
    calls = []

    def fake(matrix, UPLO="L"):
        calls.append(tuple(matrix.shape))
        stack = matrix if matrix.ndim == 3 else matrix[None]
        if any(torch.equal(m, bad) for m in stack):
            raise torch.linalg.LinAlgError("linalg.eigh: The algorithm failed to converge (forced by the test)")
        return REAL_EIGH(matrix, UPLO=UPLO)
    return fake, calls


def projector(vectors, k):
    v = vectors[..., :k]
    return v@v.transpose(-1, -2)


def test_no_failure_is_bitwise_the_plain_eigh_and_counts_nothing():
    g, lap = laplacians()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = g.lowest_eigenpairs(lap, k=8, model_device=torch.device("cpu"))
    values, vectors = REAL_EIGH(lap, UPLO="L")
    assert torch.equal(result.eigenvalues_cpu, values[:, :8])
    pivots = vectors[:, :, :8].abs().argmax(dim=1)
    signs = torch.where(vectors[:, :, :8].gather(1, pivots[:, None, :]).squeeze(1) < 0, -1., 1.).to(torch.float64)
    assert torch.equal(result.basis_cpu, vectors[:, :, :8]*signs[:, None, :])
    assert g.eigh_fallbacks == 0 and g.eigh_fallback_samples == 0
    assert "eigh_fallbacks" not in g.state_dict() and "eigh_fallback_samples" not in g.state_dict()


def test_forced_failure_recomputes_per_sample_and_keeps_good_samples_bitwise(monkeypatch):
    g, lap = laplacians(batch=3)
    reference = g.lowest_eigenpairs(lap, k=8, model_device=torch.device("cpu"))
    values_ref, vectors_ref = REAL_EIGH(lap, UPLO="L")
    fake, calls = failing_eigh(lap[1])
    monkeypatch.setattr(torch.linalg, "eigh", fake)
    with pytest.warns(RuntimeWarning, match="recomputed per sample, 1 of 3 with \\['scipy_evr'\\]"):
        result = g.lowest_eigenpairs(lap, k=8, model_device=torch.device("cpu"))
    assert calls[0] == (3, 16, 16) and calls[1:] == [(16, 16)]*3        # 整批一次，之后逐样本
    assert g.eigh_fallbacks == 1 and g.eigh_fallback_samples == 1
    for b in (0, 2):                                                     # 好样本：同一 syevd，逐位相同
        assert torch.equal(result.eigenvalues_cpu[b], reference.eigenvalues_cpu[b])
        assert torch.equal(result.basis_cpu[b], reference.basis_cpu[b])
    # 坏样本走 scipy evr：特征值、前 k 个特征向量张成的投影和原生结果一致（符号、重根旋转之外）
    torch.testing.assert_close(result.eigenvalues_cpu[1], values_ref[1, :8], atol=1e-12, rtol=0)
    gap = float(values_ref[1, 8]-values_ref[1, 7])
    assert gap > 1e-6
    torch.testing.assert_close(projector(result.basis_cpu[1], 8), projector(vectors_ref[1], 8), atol=1e-9, rtol=0)
    torch.testing.assert_close(result.complement_eigenvalue_cpu[1], values_ref[1, 8:].mean(), atol=1e-12, rtol=0)
    assert float(result.diagnostics.residual_norms.max()) < 1e-10
    assert float(result.diagnostics.orthogonality_error.max()) < 1e-10
    # 符号 pivot 照旧：每列最大绝对分量为正
    selected = result.basis_cpu[1]
    assert bool((selected.gather(0, selected.abs().argmax(0)[None]) > 0).all())
    # 计数在同一实例上累加
    with pytest.warns(RuntimeWarning):
        g.lowest_eigenpairs(lap, k=8, model_device=torch.device("cpu"))
    assert g.eigh_fallbacks == 2 and g.eigh_fallback_samples == 2
    assert 0 <= g.eigh_fallback_max_residual < 1e-12 and 0 <= g.eigh_fallback_max_orthogonality < 1e-12


def test_scipy_driver_order_and_ev_after_evr(monkeypatch):
    g, lap = laplacians(batch=2, seed=1)
    fake, _ = failing_eigh(lap[0])
    monkeypatch.setattr(torch.linalg, "eigh", fake)
    import scipy.linalg
    real = scipy.linalg.eigh
    drivers = []

    def scipy_fake(a, lower=True, driver=None, check_finite=True):
        drivers.append(driver)
        if driver == "evr":
            raise np.linalg.LinAlgError("forced evr failure")
        return real(a, lower=lower, driver=driver, check_finite=check_finite)
    monkeypatch.setattr(scipy.linalg, "eigh", scipy_fake)
    values, vectors, solvers, quality = spectral_backends.eigh_fallback(lap, RuntimeError("batched"))
    assert drivers == ["evr", "ev"] and solvers == ["scipy_ev", "torch_syevd"]
    assert quality["max_residual"] < 1e-12 and quality["max_orthogonality"] < 1e-12
    v_ref, w_ref = REAL_EIGH(lap, UPLO="L")
    torch.testing.assert_close(values, v_ref, atol=1e-12, rtol=0)
    torch.testing.assert_close(projector(vectors, 6), projector(w_ref, 6), atol=1e-9, rtol=0)


def test_fallback_reads_only_the_lower_triangle(monkeypatch):
    """UPLO='L' 的约定：兜底也只读下三角（上三角写成垃圾也不影响结果）。"""
    g, lap = laplacians(batch=1, seed=2)
    junk = lap.clone()
    upper = torch.triu(torch.ones(16, 16, dtype=torch.bool), diagonal=1)
    junk[0][upper] = 7.
    fake, _ = failing_eigh(junk[0])
    monkeypatch.setattr(torch.linalg, "eigh", fake)
    values, vectors, solvers, _ = spectral_backends.eigh_fallback(junk, RuntimeError("batched"))
    assert solvers == ["scipy_evr"]
    v_ref, w_ref = REAL_EIGH(lap, UPLO="L")
    torch.testing.assert_close(values, v_ref, atol=1e-12, rtol=0)


def test_every_solver_failing_raises_with_the_sample(monkeypatch):
    g, lap = laplacians(batch=2, seed=3)
    fake, _ = failing_eigh(lap[1])
    monkeypatch.setattr(torch.linalg, "eigh", fake)
    import scipy.linalg

    def scipy_fake(*args, **kwargs):
        raise np.linalg.LinAlgError("forced")
    monkeypatch.setattr(scipy.linalg, "eigh", scipy_fake)
    with pytest.raises(ValueError, match="recovery failed on sample 1 .*torch_syevd: _?LinAlgError; scipy_evr: LinAlgError; scipy_ev: LinAlgError"):
        g.lowest_eigenpairs(lap, k=4, model_device=torch.device("cpu"))
    assert g.eigh_fallbacks == 0


def test_other_errors_are_not_swallowed(monkeypatch):
    g, lap = laplacians(batch=1, seed=4)
    calls = []

    def boom(matrix, UPLO="L"):
        calls.append(tuple(matrix.shape))
        raise RuntimeError("not a convergence failure")
    monkeypatch.setattr(torch.linalg, "eigh", boom)
    with pytest.raises(RuntimeError, match="not a convergence failure"):
        g.lowest_eigenpairs(lap, k=4, model_device=torch.device("cpu"))
    assert calls == [(1, 16, 16)] and g.eigh_fallbacks == 0               # the batched call only: no per-sample retry


def test_fallback_input_contract():
    with pytest.raises(ValueError, match="CPU float64"):
        spectral_backends.eigh_fallback(torch.eye(3)[None], RuntimeError("x"))
    with pytest.raises(ValueError, match="CPU float64"):
        spectral_backends.eigh_fallback(torch.eye(3, dtype=torch.float64), RuntimeError("x"))


def test_fallback_through_the_full_model(monkeypatch):
    """完整 Φ（BE + 画图部分）在兜底后照样给出有限预测，且和不失败时的预测在舍入内一致。"""
    from test_inv_readout_inverse import GRID, durations, make_z
    from test_painter import make
    from test_s28b_dyadic_zero_init import make_controls
    model = make("position")
    z, tau = make_z(3), durations(.5, 2., 8.)
    controls = make_controls(tau.tolist())
    with torch.no_grad():
        expected = model(z, controls, tau, GRID)
        lap = model.spectrum.normalized_laplacian(model.spectrum.affinity(z, GRID)).laplacian
        fake, _ = failing_eigh(lap[0])
        monkeypatch.setattr(torch.linalg, "eigh", fake)
        with pytest.warns(RuntimeWarning):
            got = model(z, controls, tau, GRID)
    assert model.spectrum.eigh_fallbacks == 1 and model.spectrum.eigh_fallback_samples == 1
    counts = spectral_backends.fallback_counts(model)
    assert (counts["calls"], counts["samples"]) == (1, 1) and counts["max_residual"] < 1e-10
    assert spectral_backends.fallback_counts(torch.nn.Linear(2, 2)) is None       # no graph spectrum (TF, AC, identity)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got[1:], expected[1:], atol=0, rtol=0)      # 好样本逐位不变
    torch.testing.assert_close(got[0], expected[0], atol=1e-4, rtol=1e-4)   # 坏样本换求解器，舍入内一致


def test_quality_gate_rejects_a_finite_but_wrong_solution(monkeypatch):
    """FIX1（Codex P2）：一个求解器返回有限但残差大的结果，不能被收下：换下一个；全都这样就报错并给出质量数值。"""
    g, lap = laplacians(batch=2, seed=5)
    fake, _ = failing_eigh(lap[1])
    monkeypatch.setattr(torch.linalg, "eigh", fake)
    import scipy.linalg
    real = scipy.linalg.eigh
    drivers = []

    def wrong_evr(a, lower=True, driver=None, check_finite=True):
        drivers.append(driver)
        values, vectors = real(a, lower=lower, driver=driver, check_finite=check_finite)
        if driver == "evr":
            values = values.copy(); values[-1] += .5             # orthonormal, ascending, finite, residual 0.5
        return values, vectors
    monkeypatch.setattr(scipy.linalg, "eigh", wrong_evr)
    with pytest.warns(RuntimeWarning, match="\\['scipy_ev'\\]"):
        result = g.lowest_eigenpairs(lap, k=8, model_device=torch.device("cpu"))
    assert drivers == ["evr", "ev"] and g.eigh_fallback_max_residual < 1e-12
    v_ref, _ = REAL_EIGH(lap, UPLO="L")
    torch.testing.assert_close(result.eigenvalues_cpu[1], v_ref[1, :8], atol=1e-12, rtol=0)

    def always_wrong(a, lower=True, driver=None, check_finite=True):
        values, vectors = real(a, lower=lower, driver=driver, check_finite=check_finite)
        return values, vectors*np.array([1.]*(len(values)-1)+[1.5])       # one column not unit: orthogonality fails
    monkeypatch.setattr(scipy.linalg, "eigh", always_wrong)
    with pytest.raises(ValueError, match="scipy_evr: residual .*orthogonality .*scipy_ev: residual"):
        g.lowest_eigenpairs(lap, k=8, model_device=torch.device("cpu"))


def test_quality_by_hand():
    a = torch.tensor([[2., 0.], [1., 3.]], dtype=torch.float64)            # lower triangle: [[2, 1], [1, 3]]
    sym = torch.tensor([[2., 1.], [1., 3.]], dtype=torch.float64)
    v, w = REAL_EIGH(sym)
    q = spectral_backends.fallback_quality(a, v, w)
    assert q["ok"] and q["ascending"] and q["residual"] < 1e-14 and q["orthogonality"] < 1e-14
    bad = spectral_backends.fallback_quality(a, v.flip(0), w.flip(1))
    assert not bad["ok"] and not bad["ascending"]
    shifted = spectral_backends.fallback_quality(a, v+torch.tensor([0., .1], dtype=torch.float64), w)
    assert not shifted["ok"] and shifted["residual"] == pytest.approx(.1/max(1., float(sym.norm())), rel=1e-9)
    nan = spectral_backends.fallback_quality(a, v*float("nan"), w)
    assert not nan["ok"] and nan["residual"] == float("inf")

"""求谱后端（docs/design/09-droid-training.md §6.3，S08b）。

`GraphSpectrum.lowest_eigenpairs` 里那一次 `torch.linalg.eigh(L, UPLO="L")` 按 `GraphSpectrum.eig_backend` 分发到这里；
前后的检查、符号 pivot、残差、正交误差、间隙都不变，输入输出都是 CPU float64。

| 后端 | 做法 |
|---|---|
| `cpu_batched` | v7：整批一次 `torch.linalg.eigh(L, UPLO="L")`（默认，走的就是 v7 原来那一行） |
| `cpu_threads` | 按样本切成 `threads` 份，线程池里各自 `eigh`，按原顺序拼回 |
| `cuda_float64` | L 转到模型所在的 GPU（仍 float64）`eigh`，结果拷回 CPU float64 |

后端只影响速度和舍入，不是配置字段、不进 `_model_config` 快照；DROID 的条件工厂从 `model.spectral_backend` 设到
`model.spectrum.eig_backend` 并写进登记（S09）。哪个后端算“一致”由 `check/env` 按 `agreement` 判（09 §6.3）。

FIX（2026-12-04，排查清单 N8）：`eigh_fallback` 只在上面那次求解抛 `torch.linalg.LinAlgError` 时才被
`GraphSpectrum.lowest_eigenpairs` 调用（CPU 上这就是 LAPACK 不收敛；CUDA 上 cuSOLVER 的 INVALID_VALUE 也映射成这个异常，
所以准确说是“对 eigh 的 LinAlgError 尝试恢复”，CUDA 批量失败后整批改在 CPU 上逐样本重算）：每个样本依次试 torch 的 eigh
（CPU 同一 syevd）、scipy 的 evr 驱动（syevr，MRRR）、ev 驱动（syev，QR 迭代），都只读下三角（与 UPLO='L' 相同），
结果要过 `fallback_quality` 的数值质量门槛（FIX1，Codex P2）。没抛错的调用一行都不经过这里，结果逐位不变。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os

import numpy as np
import torch
from torch import Tensor

BACKENDS = ("cpu_batched", "cpu_threads", "cuda_float64")
DEFAULT = "cpu_batched"
EIGENVALUE_ATOL = 1e-9        # 09 §6.3：特征值最大绝对差
PROJECTOR_ATOL = 1e-6         # 前 k 个特征向量张成的投影矩阵之差的 Frobenius 范数
GAP_FLOOR = 1e-6              # 只在截断间隙 ≥ 此值的样本上比投影


def check_backend(name) -> str:
    if name not in BACKENDS:
        raise ValueError(f"eig_backend must be one of {BACKENDS}, got {name!r}")
    return name


def eigh(matrix: Tensor, backend: str = DEFAULT, *, threads: int | None = None,
         device: torch.device | None = None) -> tuple[Tensor, Tensor]:
    """CPU float64 [B,N,N] → (特征值 [B,N]，特征向量 [B,N,N])，CPU float64，升序，UPLO='L'。"""
    check_backend(backend)
    if not isinstance(matrix, Tensor) or matrix.device.type != "cpu" or matrix.dtype != torch.float64 or matrix.ndim != 3:
        raise ValueError("eigh backends take a CPU float64 [B,N,N] tensor")
    if backend == "cpu_batched":
        return torch.linalg.eigh(matrix, UPLO="L")
    if backend == "cpu_threads":
        n = (os.cpu_count() or 1) if threads is None else threads
        if type(n) is not int or n < 1:
            raise ValueError("threads must be a positive int")
        parts = [p for p in torch.tensor_split(matrix, min(n, matrix.shape[0])) if p.shape[0]]
        if len(parts) == 1:
            return torch.linalg.eigh(matrix, UPLO="L")
        with ThreadPoolExecutor(max_workers=len(parts)) as pool:
            results = list(pool.map(lambda p: torch.linalg.eigh(p, UPLO="L"), parts))
        return torch.cat([v for v, _ in results]), torch.cat([w for _, w in results])
    if device is None or device.type != "cuda":
        raise ValueError("cuda_float64 needs the model on a CUDA device")
    values, vectors = torch.linalg.eigh(matrix.to(device), UPLO="L")
    return values.to("cpu", torch.float64), vectors.to("cpu", torch.float64)


FALLBACK_DRIVERS = ("evr", "ev")   # scipy.linalg.eigh 的驱动，按顺序试（eigh_fallback）
# FIX1（Codex P2）：兜底结果的数值质量门槛（只在兜底路径上查；正常路径不经过这里）。L 是规范化拉普拉斯，谱在 [0,2]、‖L‖₂ ≤ 2，
# float64 下 syevd/syevr/syev 的残差和正交误差通常在 1e-13 量级；超过下面的值就当这个求解器失败，换下一个。
FALLBACK_RESIDUAL_TOL = 1e-8      # max_j ‖A w_j − v_j w_j‖₂ / max(1, ‖A‖_F)，A 取下三角对称化后的矩阵
FALLBACK_ORTHOGONALITY_TOL = 1e-8  # ‖WᵀW − I‖_F


def fallback_quality(sample: Tensor, values: Tensor, vectors: Tensor) -> dict:
    """一个样本的兜底特征对质量：按 UPLO='L' 对称化后的残差（相对 max(1, ‖A‖_F)）、正交误差、特征值是否升序且有限。"""
    lower = torch.tril(sample)
    a = lower+torch.tril(sample, -1).transpose(0, 1)
    finite = bool(torch.isfinite(values).all() and torch.isfinite(vectors).all())
    residual = float(torch.linalg.vector_norm(a@vectors-vectors*values[None, :], dim=0).max()/max(1., float(a.norm()))) \
        if finite else math.inf
    orthogonality = float(torch.linalg.matrix_norm(vectors.T@vectors-torch.eye(a.shape[0], dtype=a.dtype))) if finite else math.inf
    ascending = finite and bool((values[1:] >= values[:-1]).all())
    ok = finite and ascending and residual <= FALLBACK_RESIDUAL_TOL and orthogonality <= FALLBACK_ORTHOGONALITY_TOL
    return dict(residual=residual, orthogonality=orthogonality, ascending=ascending, ok=ok)


def _scipy_eigh(sample: Tensor, driver: str) -> tuple[Tensor, Tensor]:
    """一个 CPU float64 [N,N] 样本 → (特征值 [N]，特征向量 [N,N])，只读下三角，升序。"""
    import scipy.linalg
    values, vectors = scipy.linalg.eigh(sample.numpy(), lower=True, driver=driver, check_finite=True)
    return (torch.from_numpy(np.ascontiguousarray(values, dtype=np.float64)),
            torch.from_numpy(np.ascontiguousarray(vectors, dtype=np.float64)))


def eigh_fallback(matrix: Tensor, error: Exception) -> tuple[Tensor, Tensor, list, dict]:
    """整批 eigh 抛 LinAlgError 之后才调用：CPU float64 [B,N,N] → (特征值 [B,N]，特征向量 [B,N,N]，每个样本用的求解器名，
    质量摘要 dict(max_residual, max_orthogonality))。

    逐样本依次试 torch.linalg.eigh（UPLO='L'）和 scipy 的 FALLBACK_DRIVERS；一个求解器抛错，或结果过不了 fallback_quality
    （有限、升序、残差 ≤ FALLBACK_RESIDUAL_TOL、正交误差 ≤ FALLBACK_ORTHOGONALITY_TOL），就试下一个；全都不行报 ValueError，
    带样本号、各求解器的失败原因和原始错误。返回的特征对之后还要过 lowest_eigenpairs 原有的检查（那里只查有限和谱范围）。
    """
    if not isinstance(matrix, Tensor) or matrix.device.type != "cpu" or matrix.dtype != torch.float64 or matrix.ndim != 3:
        raise ValueError("eigh_fallback takes a CPU float64 [B,N,N] tensor")
    values, vectors, solvers, qualities = [], [], [], []
    attempts = (("torch_syevd", lambda a: torch.linalg.eigh(a, UPLO="L"), (torch.linalg.LinAlgError,)),
                *((f"scipy_{d}", lambda a, d=d: _scipy_eigh(a, d), (np.linalg.LinAlgError, ValueError)) for d in FALLBACK_DRIVERS))
    for b in range(matrix.shape[0]):
        sample = matrix[b].contiguous()
        reasons = []
        for name, solve, failures in attempts:
            try:
                v, w = solve(sample)
            except failures as failure:
                reasons.append(f"{name}: {type(failure).__name__}")
                continue
            quality = fallback_quality(sample, v, w)
            if quality["ok"]:
                break
            reasons.append(f"{name}: residual {quality['residual']:.3g}, orthogonality {quality['orthogonality']:.3g}, "
                           f"ascending {quality['ascending']}")
        else:
            raise ValueError(f"eigensolver recovery failed on sample {b} ({'; '.join(reasons)}; first error: {error})") from error
        values.append(v)
        vectors.append(w)
        solvers.append(name)
        qualities.append(quality)
    summary = dict(max_residual=max(q["residual"] for q in qualities),
                   max_orthogonality=max(q["orthogonality"] for q in qualities))
    return torch.stack(values), torch.stack(vectors), solvers, summary


def fallback_counts(model) -> dict | None:
    """报告用：模型的 GraphSpectrum 走过几次求解失败兜底（calls）、其中换了求解器的样本数（samples）、兜底结果的最大残差和
    正交误差（没兜底过为 None）；没有图谱的模型（TF、AC、identity）为 None。计数是这个模型对象从建好起的累计（训练报告里
    包括训练步、验证和一致性观测，不包括续训前的历史），同一模型对象跑多份报告时要自己相减。"""
    spectrum = getattr(model, "spectrum", None)
    if spectrum is None or not hasattr(spectrum, "eigh_fallbacks"):
        return None
    return dict(calls=int(spectrum.eigh_fallbacks), samples=int(spectrum.eigh_fallback_samples),
                max_residual=getattr(spectrum, "eigh_fallback_max_residual", None),
                max_orthogonality=getattr(spectrum, "eigh_fallback_max_orthogonality", None))


def agreement(reference: tuple[Tensor, Tensor], other: tuple[Tensor, Tensor], k: int) -> dict:
    """09 §6.3 的一致标准：特征值最大绝对差 ≤ 1e-9；截断间隙 λ_k − λ_{k−1} ≥ 1e-6 的样本上，前 k 个特征向量
    张成的投影矩阵 VVᵀ 之差的 Frobenius 范数 ≤ 1e-6。`reference` 一般是 cpu_batched 的结果。"""
    (v0, w0), (v1, w1) = reference, other
    if v0.shape != v1.shape or w0.shape != w1.shape or not 1 <= k < v0.shape[1]:
        raise ValueError("eigenpairs must match in shape and 1 <= k < N")
    value_diff = float((v0-v1).abs().max())
    gap = v0[:, k]-v0[:, k-1]
    use = gap >= GAP_FLOOR
    p0 = w0[:, :, :k] @ w0[:, :, :k].transpose(-1, -2)
    p1 = w1[:, :, :k] @ w1[:, :, :k].transpose(-1, -2)
    proj = torch.linalg.matrix_norm(p0-p1, ord="fro", dim=(-2, -1))
    proj_max = float(proj[use].max()) if bool(use.any()) else 0.
    return dict(max_eigenvalue_diff=value_diff, max_projector_diff=proj_max, compared_samples=int(use.sum()),
                samples=int(v0.shape[0]), agree=value_diff <= EIGENVALUE_ATOL and proj_max <= PROJECTOR_ATOL)

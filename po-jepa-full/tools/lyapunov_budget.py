"""CTX：BE 预算 L 和经典力学族的兼容性核对（统一方案 one-line-commuting-diagram §2.5 第 2 条；docs/segments/CTX.md §5）。

BE 要求模型发散不快于物理：expansion_rate L 要不小于全族的最大发散率。这里用仿真器量：对混合数据清单里每个数据集，沿训练段
等距取 --trajectories 条轨迹，在 tick k = 0…31 上取真实状态 q_k，用中心差分求一 tick 流映射 q_k ↦ q_{k+1} 的雅可比 J_k
（同一条轨迹自己的动作和噪声，只扰动状态）。BE 的界是“时长 T 上的增益 ≤ e^{LT}”，所以对 T = 1、2、4、8 tick（查询时长）
和整条 32 tick 报 r = log σ_max(J_{k+T−1}⋯J_k)/T（每 tick）的分布：最大值、95 分位、中位数、超过 L = 0.4 的窗口比例。报两种坐标：
  raw  — 仿真器自己的状态坐标；
  std  — 每个坐标除以它在这些轨迹上的标准差（D J D⁻¹），位置和速度量纲不同时更接近特征看到的尺度。
有限时间的 r 依赖坐标（Lyapunov 指数本身只在长时间极限下与坐标无关；守恒振荡在不匹配的坐标里一 tick 也会显出剪切），
所以两种都报，T = 32 是长时间指数的估计。只读仿真器，不读模型和任何结果。

用法：python tools/lyapunov_budget.py --mixture classical9 --trajectories 4 --output <json>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from po_jepa import datasets, systems  # noqa: E402

BUDGET = 0.4          # 现在的 expansion_rate（每 tick），configs/train 里的 BE 默认
TICKS = 32
DURATIONS = (1, 2, 4, 8, 32)   # 查询时长 1/2/4/8 周期，加整条轨迹（长时间指数的估计）


def one_tick(system, tid, v, tick, state):
    return np.asarray(system.variant_trajectory(tid, v, start=tick, state=state, ticks=1)[-1], dtype=np.float64)


def jacobian(system, tid, v, tick, q, scale):
    """中心差分；每个坐标的步长 = 1e-6 × 该坐标的尺度。"""
    d = q.shape[0]
    J = np.empty((d, d))
    for i in range(d):
        h = 1e-6*scale[i]
        e = np.zeros(d); e[i] = h
        J[:, i] = (one_tick(system, tid, v, tick, q+e)-one_tick(system, tid, v, tick, q-e))/(2*h)
    return J


def power_rates(system, v, spec, paths, scale, vectors=4, window=8, tolerance=.01, max_iterations=40):
    """高维状态（wave、gray_scott 的可续算状态 32770 维）：不建整个雅可比，在标准化坐标里对 M = D⁻¹ J_T D（T = 8 tick）做块幂迭代，
    M v 用中心差分（只扰动状态，推进 T tick）。r = log max‖M v‖/T，v 是迭代后的单位向量：是 σ_max 的下界（幂迭代收敛到主特征方向）。
    迭代到估计值稳定：相邻两轮 max‖M v‖ 的相对变化 < tolerance（1%），最多 max_iterations 轮，记每个窗口用的轮数。
    窗口取 k = 0、8、16、24（不重叠）。"""
    rng = np.random.default_rng(1703)
    rates, used = [], []
    for tid, path in paths.items():
        for k in range(0, min(TICKS, len(path)-1)-window+1, window):
            q = path[k]

            def apply(x):
                h = 1e-6
                plus = system.variant_trajectory(tid, v, start=k, state=q+h*scale*x, ticks=window)[-1]
                minus = system.variant_trajectory(tid, v, start=k, state=q-h*scale*x, ticks=window)[-1]
                return (np.asarray(plus)-np.asarray(minus))/(2*h)/scale
            V = np.linalg.qr(rng.standard_normal((q.shape[0], vectors)))[0]
            previous = None
            for iteration in range(1, max_iterations+1):
                W = np.stack([apply(V[:, i]) for i in range(vectors)], axis=1)
                norms = np.linalg.norm(W, axis=0)
                V = np.linalg.qr(W)[0]
                if previous is not None and abs(norms.max()-previous) < tolerance*previous:
                    break
                previous = norms.max()
            else:
                raise RuntimeError(f"{spec.tag} trajectory {tid} tick {k}: block power iteration did not settle in {max_iterations} rounds")
            rates.append(float(math.log(max(norms.max(), 1e-300))/window)); used.append(iteration)
    a = np.asarray(rates)
    summary = dict(windows=len(a), max=float(a.max()), p95=float(np.quantile(a, .95)), median=float(np.median(a)),
                   fraction_over_budget=float((a > BUDGET).mean()))
    return dict(dataset=spec.tag, state_dim=next(iter(paths.values())).shape[1], trajectories=list(paths),
                method=f"block power iteration on D^-1 J_T D (T = {window} ticks, {vectors} vectors, until the estimate changes "
                       f"< {tolerance:.0%} between rounds; lower bound of sigma_max)",
                iterations=dict(max=max(used), per_window=used), std={f"T{window}": summary})


def wave_rates(system, v, spec, paths, scale, window=8):
    """波动（CTX3，Codex P2-1）：块幂迭代只迭代 M 本身，收敛到主特征值的模，漏掉了瞬态放大（激振源位置 → 场的耦合：轨迹 0、
    tick 8→16 只扰动源位置，8 tick 发散率约 0.97–1.0，幂迭代报 0.005）。这里求 σ_max 的真值，不用下界：
    - 状态 = (场 u、场速度 w，各 N×N；激振源位置 p，2 维)。p 固定时场的 8 tick 流映射是线性的 A（与状态、强迫无关，只看这条轨迹的
      c、γ）：傅里叶空间每个模一个 2×2 矩阵，用 Wave.propagate 本身（f = 0）对单位输入推 8 tick 得到。A 的每一块是实偶符号的
      卷积，所以 Aᵀ 就是每个模的 2×2 转置。p 的 8 tick 映射是恒等（dp/dt 只由动作给）。
    - 场对 p 的响应 b（N²·2 × 2）用中心差分（两列）。完整雅可比 J = [[A, b], [0, I]]，标准化 D⁻¹JD。
    - σ_max 用 scipy svds（Lanczos，带 Jᵀ），不是幂迭代。另报只扰动场（不含 p）的 σ_max：A 的标准化版本。
    - A 和模拟器差分的一致性另在测试里核。"""
    from scipy.sparse.linalg import LinearOperator, svds
    from po_jepa import second_order, variants
    wave = second_order.SYSTEMS["wave"]
    n = wave.N; n2 = n*n
    s_f, s_p = scale[:2*n2], scale[2*n2:]
    full, field_only = [], []
    for tid, path in paths.items():
        A, At = wave_field_operator(wave, variants.trajectory_params("wave", v, tid), window)
        As = lambda x: A(np.ravel(x)*s_f)/s_f            # svds 也会传 [n, 1]：先摊平，免得和 [n] 的尺度广播成 n×n
        Ast = lambda y: At(np.ravel(y)/s_f)*s_f
        op = LinearOperator((2*n2, 2*n2), matvec=As, rmatvec=Ast, dtype=np.float64)
        sigma_field = float(svds(op, k=1, return_singular_vectors=False, random_state=1703)[0])
        field_only += [math.log(sigma_field)/window]*(min(TICKS, len(path)-1)-window+1)
        for k in range(min(TICKS, len(path)-1)-window+1):
            q = path[k]; cols = []
            for i in (2*n2, 2*n2+1):
                h = 1e-6; e = np.zeros_like(q); e[i] = h*scale[i]
                plus = system.variant_trajectory(tid, v, start=k, state=q+e, ticks=window)[-1]
                minus = system.variant_trajectory(tid, v, start=k, state=q-e, ticks=window)[-1]
                cols.append(((np.asarray(plus)-np.asarray(minus))/(2*h))[:2*n2]/s_f)
            b = np.stack(cols, 1)
            J = LinearOperator((2*n2+2, 2*n2+2), dtype=np.float64,
                               matvec=lambda x: np.concatenate((As(np.ravel(x)[:2*n2])+b@np.ravel(x)[2*n2:], np.ravel(x)[2*n2:])),
                               rmatvec=lambda y: np.concatenate((Ast(np.ravel(y)[:2*n2]), b.T@np.ravel(y)[:2*n2]+np.ravel(y)[2*n2:])))
            sigma = float(svds(J, k=1, return_singular_vectors=False, random_state=1703)[0])
            full.append(math.log(sigma)/window)
    summary = lambda a: dict(windows=len(a), max=float(np.max(a)), p95=float(np.quantile(a, .95)), median=float(np.median(a)),
                             fraction_over_budget=float((np.asarray(a) > BUDGET).mean()))
    return dict(dataset=spec.tag, state_dim=next(iter(paths.values())).shape[1], trajectories=list(paths),
                method=(f"exact sigma_max of D^-1 J_T D (T = {window} ticks): linear field propagator per Fourier mode from "
                        "Wave.propagate, its transpose per mode, central-difference columns for the source position, scipy svds (Lanczos)"),
                std={f"T{window}": summary(full)}, std_field_only={f"T{window}": summary(field_only)})


def wave_field_operator(wave, params, window=8):
    """波动场 (u, w) 的 window tick 线性流映射 A 和它的转置 Aᵀ（p 固定、无强迫的部分），作用在拼起来的 [u.ravel, w.ravel] 上。"""
    from po_jepa import second_order
    n = wave.N; n2 = n*n
    c, gamma = (second_order.param("wave", params, x) for x in ("speed", "damping"))
    dt = second_order.PERIOD/wave.SUBSTEPS
    one, zero = np.ones(wave.k2.shape, dtype=complex), np.zeros(wave.k2.shape, dtype=complex)

    def homogeneous(x, y):
        for _ in range(wave.SUBSTEPS*window):
            x, y = wave.propagate(x, y, zero, dt, c, gamma)
        return x, y
    uu, wu = homogeneous(one, zero)          # 输入 u 的模 → (u, w)
    uw, ww = homogeneous(zero, one)          # 输入 w 的模 → (u, w)
    if max(np.abs(m.imag).max() for m in (uu, wu, uw, ww)) > 1e-12:
        raise RuntimeError("wave propagator symbol is not real")
    uu, wu, uw, ww = (m.real for m in (uu, wu, uw, ww))
    shape = (n, n)

    def apply(x, a, b, c_, d):
        U, W = np.fft.rfft2(x[:n2].reshape(shape)), np.fft.rfft2(x[n2:].reshape(shape))
        return np.concatenate((np.fft.irfft2(a*U+b*W, s=shape).ravel(), np.fft.irfft2(c_*U+d*W, s=shape).ravel()))
    return (lambda x: apply(x, uu, uw, wu, ww)), (lambda y: apply(y, uu, wu, uw, ww))


def finite_rates(system, v, spec, paths, scale, delta=1e-2, directions=8, window=8, seed=1703):
    """有碰撞、摩擦的场景（接触处流不连续，无穷小意义下的发散率不存在）：δ = 1e-2（标准化单位）的有限扰动发散率，即固定尺度上的
    有限尺度 Lyapunov 指数（合并线程 2026-12-15 11:56 定的全项目口径，和 MuJoCo 沙盒同一做法；13:38 改理由：δ 在 DW 上约半个像素，
    远小于考卷要分辨的定律误差，又高于仿真器接触处的数值底，不是感知底——干净合成场景的感知底随拟合库变大一直下降）。每个 8 tick 窗口沿 directions 个随机
    单位方向 u 扰动 q + δ·D·u，推进 8 tick，r = log max_u ‖D⁻¹(Φ(q + δDu) − Φ(q))‖/δ / 8。光滑场景里 δ → 0 时就是中心差分的 σ_max 的下界。"""
    rng = np.random.default_rng(seed)
    rates = []
    for tid, path in paths.items():
        for k in range(min(TICKS, len(path)-1)-window+1):
            q = path[k]
            base = np.asarray(system.variant_trajectory(tid, v, start=k, state=q, ticks=window)[-1], dtype=np.float64)
            best = 0.
            for _ in range(directions):
                u = rng.standard_normal(q.shape[0]); u /= np.linalg.norm(u)
                moved = np.asarray(system.variant_trajectory(tid, v, start=k, state=q+delta*scale*u, ticks=window)[-1], dtype=np.float64)
                best = max(best, float(np.linalg.norm((moved-base)/scale))/delta)
            rates.append(math.log(max(best, 1e-300))/window)
    a = np.asarray(rates)
    summary = dict(windows=len(a), max=float(a.max()), p95=float(np.quantile(a, .95)), median=float(np.median(a)),
                   fraction_over_budget=float((a > BUDGET).mean()))
    return dict(dataset=spec.tag, state_dim=next(iter(paths.values())).shape[1], trajectories=list(paths),
                method=f"finite perturbation delta = {delta:g} (standardized units), {directions} random directions per window, "
                       f"T = {window} ticks", delta=delta, directions=directions, std={f"T{window}": summary})


def log_sigma(J):
    return float(math.log(max(np.linalg.svd(J, compute_uv=False)[0], 1e-300)))


def measure(spec, trajectories, max_dim, finite=None):
    old = datasets._set_for_tests(spec)
    try:
        system, v = systems.get(spec.system), spec.knobs
        ids = [spec.train_id(int(i*spec.train/trajectories)) for i in range(trajectories)]
        paths = {tid: np.asarray(system.variant_trajectory(tid, v), dtype=np.float64) for tid in ids}
        d = next(iter(paths.values())).shape[1]
        stacked = np.concatenate(list(paths.values()))
        scale = np.where(stacked.std(0) > 1e-9, stacked.std(0), 1.)
        if finite is not None:
            return finite_rates(system, v, spec, paths, scale, delta=finite)
        if spec.system == "wave":          # CTX3（Codex P2-1）：σ_max 的真值，不用幂迭代的下界
            return wave_rates(system, v, spec, paths, scale)
        if d > max_dim:
            return power_rates(system, v, spec, paths, scale)
        jac = {}                                                       # (tid, k) → (J, D⁻¹JD)
        for tid, path in paths.items():
            for k in range(min(TICKS, len(path)-1)):
                J = jacobian(system, tid, v, k, path[k], scale)
                jac[tid, k] = (J, J*scale[None, :]/scale[:, None])
        out = dict(dataset=spec.tag, state_dim=d, trajectories=ids)
        for c, name in enumerate(("raw", "std")):
            out[name] = {}
            for T in DURATIONS:
                rates = []
                for tid, path in paths.items():
                    n = min(TICKS, len(path)-1)
                    for k in range(n-T+1):
                        product = np.eye(d)
                        for j in range(k, k+T):
                            product = jac[tid, j][c]@product
                        rates.append(log_sigma(product)/T)
                a = np.asarray(rates)
                out[name][f"T{T}"] = dict(windows=len(a), max=float(a.max()), p95=float(np.quantile(a, .95)),
                                          median=float(np.median(a)), fraction_over_budget=float((a > BUDGET).mean()))
        return out
    finally:
        datasets._set_for_tests(old)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mixture", default="classical9")
    parser.add_argument("--trajectories", type=int, default=4)
    parser.add_argument("--max-dim", type=int, default=64, help="状态维数超过它的数据集改用块幂迭代（power_rates）")
    parser.add_argument("--datasets", nargs="*", help="不用混合数据清单，直接量这些数据集（'system~knobs:count'）")
    parser.add_argument("--finite-delta", type=float, help="改用有限扰动发散率（finite_rates），δ 是标准化单位下的扰动大小，口径取 0.01")
    parser.add_argument("--only", nargs="*", help="只量这些数据集标签")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args(argv)
    specs = [datasets.parse(x) for x in a.datasets] if a.datasets else datasets.load_mixture(a.mixture).components
    rows = []
    for spec in specs:
        if a.only and spec.tag not in a.only:
            continue
        start = time.perf_counter()
        row = measure(spec, a.trajectories, a.max_dim, a.finite_delta)
        row["seconds"] = round(time.perf_counter()-start, 1)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    a.output.write_text(json.dumps(dict(mixture=None if a.datasets else a.mixture, datasets=[s.tag for s in specs], budget_per_tick=BUDGET, trajectories=a.trajectories, rows=rows),
                                   indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

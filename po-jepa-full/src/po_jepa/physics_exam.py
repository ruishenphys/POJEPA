"""PEXAM：物理考卷的参照答卷和判分（只评测，不碰训练、主评测和任何模型）。

规格书：项目文件夹 unified-plan/physics-exam/2026-12-15_physics-exam-spec.md（下称“规格”）。本模块只做和模型无关的部分：
1. 规律参数表（规格 §5.5）和参数错 p 的定律、定性错误的定律（§5.3、§5.4）；
2. 从读出的状态重建可仿真的起点（§5.2）：粒子类直接用读出的位置，AD 用保持格子平均的带限上采样；
3. 按定律从起点推演到 s + T（向量化，和仓库 RK4 / 傅里叶推进逐式相同，名义参数时与 frames() 逐位一致，见测试）；
4. 和 frames() 同一条路的渲染（参照答卷与真实画面走同一个渲染器）；
5. 归一化分数 e* 和按轨迹配对的重采样（§5.1、§6.1）。
编码和读出不在这里（编码器是外部的，读出用 runtime/state_readout 的共享探针）。
"""
from dataclasses import dataclass, field
import math

import numpy as np

from . import systems

PERIOD = systems.PERIOD
SUBSTEPS = 128
DOSES = (.05, .15, .30, .50)        # 规格 §5.3：p
THRESHOLD_DOSE = .15                # 规格 §5.3：及格线用 15%
TIMES = (1, 2, 4, 8)                # 规格 §2：主读数的 T（tick）

# 规格 §5.5：规律参数（名义值 1 的乘子；真实值见 LAW_VALUES）。G 是执行动作（已含调节项 gain）的乘子。
LAW_PARAMS = {
    "double_well": ("a1", "a3", "coupling", "ky", "G"),
    "advection_diffusion": ("diffusion", "flow"),
}
# 规格 §5.4：各场景适用的定性错误定律
QUALITATIVE = {
    "double_well": ("action_blind", "linearized", "additive_push", "no_interaction"),
    "advection_diffusion": ("action_blind", "no_diffusion"),
}


@dataclass(frozen=True)
class Law:
    """一条定律：name 用于报表；scale 是规律参数的乘子（缺省 1）；kind 是定性改动（"" = 只改参数）。"""
    name: str
    scale: tuple = ()          # ((参数名, 乘子), ...)
    kind: str = ""
    param: str = ""            # 只改一个参数时：参数名
    dose: float = 0.           # 只改一个参数时：带符号的 p（+0.15 = 乘 1.15）

    def m(self, name: str) -> float:
        return dict(self.scale).get(name, 1.)


TRUE_LAW = Law("true")


def param_law(name: str, p: float) -> Law:
    return Law(f"{name}{'+' if p > 0 else '-'}{abs(p)*100:g}%", ((name, 1.+p),), "", name, p)


def law_set(system: str, doses=DOSES) -> list[Law]:
    """真定律 + 每个参数 × 方向 × p + 定性错误（规格 §5.3、§5.4）。"""
    out = [TRUE_LAW]
    for name in LAW_PARAMS[system]:
        for p in doses:
            out += [param_law(name, p), param_law(name, -p)]
    out += [Law(k, (), k) for k in QUALITATIVE[system]]
    return out


# —— 双井（规格 §5.5 第一行）——

def _dw_field(q, u, a1, a3, c, ky, g, tilt, wall):
    """q [N,2]，u [N,2]（执行动作），参数 [N] 或标量 → [N,2]。名义参数时与 DoubleWell.vfield + wall 逐式相同
    （乘子 1.0 的乘法是精确的）。"""
    x, y = q[:, 0], q[:, 1]
    f = np.stack((a1*x-a3*x**3-c*y+tilt+g*u[:, 0], -ky*y-c*x+g*u[:, 1]), -1)
    return f+wall(q)


def _dw_wall(q):
    W = systems.DoubleWell.WALL
    return -20.*np.sign(q)*np.maximum(np.abs(q)-W, 0.)


def simulate_double_well(v, q0, u, laws, ticks):
    """从起点 q0 [N,2] 按执行动作 u [N,ticks,2]、各自的定律 laws [N] 推 ticks 个 tick，返回 [N,ticks+1,2]。

    每 tick 128 个 RK4 子步，和 System.variant_trajectory 相同（不支持过程噪声：调节项开了就拒绝）。
    linearized：起点处线性化势能和耦合部分 g(q)（动作项和软墙保持原样）；additive_push：零动作自由演化 + ∫G·u dt；
    no_interaction：耦合 c = 0；action_blind：G = 0。"""
    if v.process_noise:
        raise ValueError("physics exam: process noise is not supported")
    S = systems.DoubleWell
    q0 = np.asarray(q0, dtype=np.float64); u = np.asarray(u, dtype=np.float64)
    N = len(laws)
    if q0.shape != (N, 2) or u.shape != (N, ticks, 2):
        raise ValueError("q0 [N,2]、u [N,ticks,2] 与 laws 的条数要相同")
    c0, tilt = v.param("double_well", "coupling"), v.param("double_well", "tilt")
    a1 = np.array([l.m("a1") for l in laws]); a3 = np.array([l.m("a3") for l in laws])
    c = np.array([0. if l.kind == "no_interaction" else c0*l.m("coupling") for l in laws])
    ky = np.array([l.m("ky") for l in laws])
    g = np.array([0. if l.kind == "action_blind" else l.m("G") for l in laws])
    kinds = np.array([l.kind for l in laws])
    lin = kinds == "linearized"; add = kinds == "additive_push"
    x0, y0 = q0[:, 0], q0[:, 1]
    g0 = np.stack((a1*x0-a3*x0**3-c*y0+tilt, -ky*y0-c*x0), -1)
    jac = np.stack((np.stack((a1-3*a3*x0**2, -c), -1), np.stack((-c, -ky), -1)), -2)      # [N,2,2]

    def f(q, ut):
        out = _dw_field(q, np.where(add[:, None], 0., ut), a1, a3, c, ky, g, tilt, _dw_wall)
        if lin.any():
            gl = g0+np.einsum("nij,nj->ni", jac, q-q0)+g[:, None]*ut+_dw_wall(q)
            out = np.where(lin[:, None], gl, out)
        return out

    h = PERIOD/SUBSTEPS
    q = q0.copy(); out = [q.copy()]
    for t in range(ticks):
        ut = u[:, t]
        for _ in range(SUBSTEPS):
            k1 = f(q, ut); k2 = f(q+h*k1/2, ut); k3 = f(q+h*k2/2, ut); k4 = f(q+h*k3, ut)
            q = q+h*(k1+2*k2+2*k3+k4)/6
        out.append(q.copy())
    out = np.stack(out, 1)
    if add.any():                     # 自由演化 + 动作单独引起的位移（纯平移，不经过势能）
        push = np.concatenate((np.zeros((N, 1, 2)), np.cumsum(g[:, None, None]*u*PERIOD, 1)), 1)
        out = np.where(add[:, None, None], out+push, out)
    return out


def clip_state(system: str, q):
    """读出的起点落在仿真器域外时截到域内（规格 §5.2），返回 (截后状态, 被截的个数)。"""
    if system == "double_well":
        b = systems.DoubleWell.BOUND
        q = np.asarray(q, dtype=np.float64)
        bad = (np.abs(q) > b).any(-1)
        return np.clip(q, -b, b), int(bad.sum())
    raise ValueError(system)


# —— 平流扩散（规格 §5.5 第二行）——

SIZE = systems.SIZE
POOL = 16


def pool16(field):
    """[...,256,256] → 16×16 格子平均 [...,16,16]（和 AdvectionDiffusion 的隐藏状态同一个池化）。"""
    f = np.asarray(field)
    return f.reshape(f.shape[:-2]+(POOL, SIZE//POOL, POOL, SIZE//POOL)).mean((-3, -1))


def _box_response():
    """16 像素格子平均在 256 网格频率 k（|k| ≤ 8，单位：每域周期）上的传递函数（含相位：格子中心在 7.5 像素）。"""
    k = np.fft.fftfreq(POOL, d=1./POOL)                          # 0..7, -8..-1
    j = np.arange(SIZE//POOL)
    return np.exp(2j*np.pi*k[:, None]*j[None, :]/SIZE).mean(1)   # [16]，B(k) = mean_j e^{+2πikj/256}


def reconstruct_field(pooled):
    """规格 §5.2：16×16 格子平均 → 256×256 带限场，满足 pool16(重建) = pooled（周期、只用 |k| ≤ 8 的频率）。
    pooled [16,16] 或 [N,16,16]。Nyquist（k = −8）那一行/列按 256 网格上的 −8 放置。"""
    p = np.asarray(pooled, dtype=np.float64)
    spec16 = np.fft.fft2(p)                                       # 16 点 DFT：P(k) = Σ_m p_m e^{-2πikm/16}
    H = _box_response()
    k = np.fft.fftfreq(POOL, d=1./POOL).astype(int)
    # 推导：f = (1/256²) Σ_k F(k) e^{2πik·x/256}（numpy ifft2），格子 m 的平均 = (1/256²) Σ_k F(k) B(k_y)B(k_x) e^{2πik·m/16}，
    # 而 p_m = (1/16²) Σ_k P(k) e^{2πik·m/16}（16 点 ifft2），只用 |k| ≤ 8 时一一对应，所以 F(k) = (256/16)²·P(k)/(B(k_y)B(k_x))。
    # 取实部不改格子平均（池化是实线性的，p 是实数）。
    scale = (SIZE/POOL)**2
    F = np.zeros(p.shape[:-2]+(SIZE, SIZE), dtype=complex)
    ky = k % SIZE
    coef = spec16*scale/(H[:, None]*H[None, :])
    F[..., ky[:, None], ky[None, :]] = coef
    out = np.fft.ifft2(F)
    return out.real


def ad_spectrum_grid():
    k = np.fft.fftfreq(SIZE, d=1./SIZE)*2*np.pi
    return np.meshgrid(k, k, indexing="ij")


def simulate_advection_diffusion(v, c0, u, laws, times):
    """从整场起点 c0 [N,256,256]、执行动作 u [N,ticks,2] 按各自定律推，返回 times 各 tick 的整场 [N,len(times),256,256]。
    逐 tick 乘 exp((−D|k|² − i(k_x w_x − k_y w_y))·PERIOD)，和 AdvectionDiffusion.variant_fields 逐式相同。"""
    ky, kx = ad_spectrum_grid()
    D0, flow0 = v.param("advection_diffusion", "diffusion"), v.param("advection_diffusion", "flow")
    u = np.asarray(u, dtype=np.float64)
    out = np.zeros((len(laws), len(times), SIZE, SIZE))
    for n, law in enumerate(laws):
        D = 0. if law.kind == "no_diffusion" else D0*law.m("diffusion")
        flow = 0. if law.kind == "action_blind" else flow0*law.m("flow")
        spectrum = np.fft.fft2(c0[n])
        for t in range(max(times)):
            wx, wy = flow*u[n, t]
            spectrum = spectrum*np.exp((-D*(kx**2+ky**2)-1j*(kx*wx-ky*wy))*PERIOD)
            if t+1 in times:
                out[n, times.index(t+1)] = np.fft.ifft2(spectrum).real
    return out


# —— 渲染：和 frames() 同一条路 ——

def render(system, v, trajectory_id, states, ticks):
    """states：粒子类 [L,D]；AD 是整场 [L,256,256]。ticks：这几帧对应的 tick（像素噪声等按 tick 取同一份）。"""
    ticks = np.asarray(ticks)
    if system.name == "advection_diffusion":
        if v.is_default:
            return system.render_fields(states)
        return system.draw_fields(states, trajectory_id, v, ticks)
    if v.is_default:
        return system.render(states)
    return system.draw(states, trajectory_id, v, ticks)


# —— 判分（规格 §5.1、§6.1）——

def normalized(e, floor, oracle, static):
    """格子的 e* = (ē − ē_ref)/(ē_static − ē_ref)，ē_ref = max(ē_floor, ē_oracle)；输入是窗口误差 [W]（或已平均的数）。"""
    e, floor, oracle, static = (float(np.mean(x)) for x in (e, floor, oracle, static))
    ref = max(floor, oracle)
    if not static > ref:
        return math.nan
    return (e-ref)/(static-ref)


def power(floor, oracle, static) -> float:
    """规格 §6.1 / V1：(ē_static − ē_ref)/ē_static。"""
    floor, oracle, static = (float(np.mean(x)) for x in (floor, oracle, static))
    return (static-max(floor, oracle))/static


def cluster_indices(groups, reps, seed):
    """按轨迹（groups [W]）重采样的窗口下标列表：每次有放回抽 |轨迹| 条轨迹，取它们全部窗口。"""
    groups = np.asarray(groups)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        pick = rng.integers(0, len(ids), len(ids))
        yield np.concatenate([members[i] for i in pick])


BOOT_REPS = 2000
BOOT_SEED = 20261215

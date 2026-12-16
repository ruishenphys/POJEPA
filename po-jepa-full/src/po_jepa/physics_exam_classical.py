"""PEXAM2：物理考卷在经典力学其余 8 个场景上的参照答卷（只评测，不碰训练、主评测和任何模型）。

规格书：项目文件夹 unified-plan/physics-exam/2026-12-15_physics-exam-spec.md（下称“规格”），本模块不改规格的任何定义，
只按规格 §5.5 末行“随各场景数据就绪补表（规则同上：只列默认值非零、在方程里独立出现的常数）”补 8 个场景的规律参数表，
并按 §5.2、§5.4 给出这些场景的起点重建和定性错误的定律。双井、平流扩散仍在 po_jepa.physics_exam。

场景和验卷数据集（经典力学联合训练线程的 classical9 混合数据里各场景的基础数据集；van_der_pol 不在 classical9，用它的
基础场景）见 SCENES，按 2000 条切分取编号（D5：测试段 1800–1999 不和任何 ≤ 2000 条数据集的训练段重叠）。二阶场景用两帧编码（tubelet=pair），所以起点的速度能从特征读出（规格 §5.2）。

每个场景的定律（规格 §5.3、§5.4）：
- 参数错 p：LAW_PARAMS 里的一个常数乘 (1 ± p)，其余不变。乘子 1.0 时与仓库仿真器逐位相同（测试核）。范围检查只对数据集的
  调节项有意义，定律推演绕开 variants / second_order 的范围检查（例如弹球恢复系数 0.9 × 1.15 > 1 也照推）。
- action_blind：动作系数置 0。
- linearized：在起点 z_s 处把不含动作、不含软墙的向量场 f(z, 0) 线性化：f(z_s, 0) + J(z_s)(z − z_s)，动作项
  f(z, u) − f(z, 0) 和软墙照原样（与 physics_exam.simulate_double_well 同一写法）。J 用中心差分（步长 1e-6）。
  二阶场景在完整状态 (位置, 速度) 上线性化。线性系统（spring_chain）和事件驱动、分段光滑的系统（push 的接触、
  bouncing_balls 的碰撞：起点处的雅可比只看到自由运动，线性化就退化成“没有接触”）不列这一条。
- additive_push：零动作的真定律 + 只有动作力时的响应，两者直接相加。只有动作力的系统：一阶 dz/dt = f(z, u) − f(z, 0)，
  从 z_s 出发；二阶 d(位置)/dt = 速度、d(速度)/dt = 加速度里的动作项，从 (位置_s, 速度 0) 出发；相加的是位移和速度增量。
  弹球的动作只推第 0 个球，动作单独引起的位移是 ∫∫K·u（无阻力、无碰撞）。
- no_interaction：去掉物体之间的相互作用。multi_particle：排斥 a = 0；push：推杆和方块之间没有接触力（推杆穿过方块）；
  spring_chain：去掉相邻质点之间的弹簧（每个质点只剩自己的 2k 回复力，模态频率全变成同一个）；bouncing_balls：球与球不碰撞
  （墙照常）；cart_pole：小车和摆解耦（摆当作支点固定的单摆，小车当作质量 M + m 的滑块）。

起点重建（规格 §5.2）：从读出的位置（和二阶场景读出的速度）反解仿真器的完整状态，见 start_state。push 的状态里还有方块
朝向 θ，位置读出（推杆和方块中心）里没有，所以另用一个朝向探针读 (cos θ, sin θ)（和二阶场景的速度探针同一做法，
拟合在验卷脚本里），由 start_state 的 aux 参数给出。
"""
import copy
import math

import numpy as np
from scipy.linalg import expm

from . import new_systems, physics_exam as pe, second_order, systems

PERIOD = systems.PERIOD

# D5（排查 12-16）：同一编号在 500 条和 2000 条数据集里逐位相同，500 条的测试段 450–499 落在 2000 条的训练段 0–1599 里。
# 考卷改用 2000 条的切分：测试 1800–1999、拟合库先取验证段 1600–1799（再取训练段最小编号）；开考前另用 check_no_leak 核对。
SCENES = {
    "van_der_pol": "van_der_pol:2000",
    "multi_particle": "multi_particle:2000",
    "landscape": "landscape~depth=0.25,drive=2,shape=multi_well:2000",
    "push": "push~policy=goal:2000",                       # protocols.SCENES（12-05 场景修正：朝目标推）
    "pendulum": "pendulum~tubelet=pair:2000",
    "bouncing_balls": "bouncing_balls~tubelet=pair:2000",
    "cart_pole": "cart_pole~tubelet=pair:2000",
    "spring_chain": "spring_chain~drive=3,tubelet=pair:2000",   # protocols.PAIR_SCENES（12-05：drive=3）
}
# PEXAM5（规格 §13）：逐轨迹参数数据的验卷数据集（PRAND.md §3 的混合清单写法；prand 在 {m}，三档 train / combo / extrap 同编号）。
# van_der_pol 没有逐轨迹参数表；landscape、spring_chain 原来固定的 depth、drive 在这里逐轨迹抽（训练区间覆盖原值）。
PRAND_SCENES = {
    "multi_particle": "multi_particle~prand={m}:2000",
    "landscape": "landscape~prand={m},shape=multi_well:2000",
    "push": "push~policy=goal,prand={m}:2000",
    "pendulum": "pendulum~prand={m},tubelet=pair:2000",
    "bouncing_balls": "bouncing_balls~prand={m},tubelet=pair:2000",
    "cart_pole": "cart_pole~prand={m},tubelet=pair:2000",
    "spring_chain": "spring_chain~prand={m},tubelet=pair:2000",
}


def scene_string(name, prand=None):
    """验卷数据集串：prand=None 时是 SCENES（固定参数），否则 PRAND_SCENES 填上模式。"""
    if prand is None:
        return SCENES[name]
    if prand not in ("train", "combo", "extrap"):
        raise ValueError(f"prand 只能是 train、combo、extrap，收到 {prand!r}")
    if name not in PRAND_SCENES:
        raise ValueError(f"{name} 没有逐轨迹参数表（prand 只用于 {tuple(PRAND_SCENES)}）")
    return PRAND_SCENES[name].format(m=prand)


SECOND_ORDER = ("pendulum", "bouncing_balls", "cart_pole", "spring_chain")
FIRST_ORDER_V7 = ("van_der_pol", "multi_particle", "landscape")      # 仿真在 systems.py（每 tick 128 个 RK4 子步）

# 规格 §5.5 的补表：名义值是仓库里的常数或数据集的调节项（括号里是默认值；G 一律是动作项的系数）
LAW_PARAMS = {
    "van_der_pol": ("mu", "k", "G"),                                        # ẋ = v + G·u_x，v̇ = μ(1−x²)v − k·x + G·u_y（0.5，1，1）
    "multi_particle": ("trap", "repulsion", "width", "G"),                 # −k q_i + a Σ (q_i−q_j) e^{−|q_i−q_j|²/2s²} + G·u（0.5，1.5，0.4，1）
    "landscape": ("depth", "drive"),                                       # −depth·∇V + drive·u（0.25，2；drive 就是 G）
    "push": ("mu_s", "G", "eta_p", "eta_b", "rho", "stiff"),               # 静摩擦 0.3、推杆速度 2、两个迁移率 1、摩擦力矩比 0.383、接触刚度 150
    "pendulum": ("g_over_l", "damping", "G"),                              # 9.81，0.2，K = 4
    "cart_pole": ("gravity", "mass_ratio", "friction", "pole_damping", "G"),   # 9.81，0.3，0.5，0.1，K = 1.5
    "spring_chain": ("stiffness", "damping", "G"),                         # 16，0.1，K·drive = 1.5
    "bouncing_balls": ("restitution", "drag", "G"),                        # 0.9，0.2，K = 1.5
}
QUALITATIVE = {
    "van_der_pol": ("action_blind", "linearized", "additive_push"),
    "multi_particle": ("action_blind", "linearized", "additive_push", "no_interaction"),
    "landscape": ("action_blind", "linearized", "additive_push"),
    "push": ("action_blind", "additive_push", "no_interaction"),
    "pendulum": ("action_blind", "linearized", "additive_push"),
    "cart_pole": ("action_blind", "linearized", "additive_push", "no_interaction"),
    "spring_chain": ("action_blind", "additive_push", "no_interaction"),
    "bouncing_balls": ("action_blind", "additive_push", "no_interaction"),
}
# 不列进表的常数（规格 §5.5 的规则，理由写在这里，报告照抄）：软墙、轨道缓冲（渲染域约束，与双井的软墙同类）；
# 几何量——小车摆摆长 length、方块边长 size、弹球半径 R、landscape 的势阱位置：它们在画面里直接看得到，属于状态/外观而不是规律；
# 只扰动动力学会得到画面与动力学不一致的混合系统，连画面一起改则起点画面就不同（测到的是几何不是规律）（PEXAM2-1 #2、#3）；
# push 的坡度（默认 0，乘法扰动无意义）；spring_chain 的质点数、bouncing_balls 的球数（整数）。
# push 的接触刚度 STIFF 在方程里独立出现、默认非零，列入（PEXAM2-1 #3）。

FD_EPS = 1e-6


def law_set(system, doses=pe.DOSES):
    """真定律 + 每个参数 × 方向 × p + 定性错误（规格 §5.3、§5.4；与 physics_exam.law_set 同一顺序）。"""
    out = [pe.TRUE_LAW]
    for name in LAW_PARAMS[system]:
        for p in doses:
            out += [pe.param_law(name, p), pe.param_law(name, -p)]
    out += [pe.Law(k, (), k) for k in QUALITATIVE[system]]
    return out


# ———————————————————————— 规格 §11.2（12-16 更正）：全部参数同时按随机方向错 ————————————————————————
DIRECTIONS = 16
DIRECTION_SEED = 20261216


def directions(system):
    """§11.2：K = len(LAW_PARAMS[system]) 维单位球面上的 16 个固定方向（每个场景 default_rng(20261216) 抽 16 × K 个标准正态数，
    逐行除以 L2 范数）。所有模型、窗口、T 共用，重采样不重抽。→ [16, K]。"""
    g = np.random.default_rng(DIRECTION_SEED).standard_normal((DIRECTIONS, len(LAW_PARAMS[system])))
    return g/np.linalg.norm(g, axis=1, keepdims=True)


def direction_law(system, j, p):
    """§11.2：错 p 的第 j 个方向的定律，第 k 个参数乘 (1 + p·u_jk)（相对误差向量的 L2 范数正好是 p）。名字 dir{j:02d}@{p}%。"""
    u = directions(system)[j]
    return pe.Law(f"dir{j:02d}@{p*100:g}%", tuple((n, 1.+p*float(u[k])) for k, n in enumerate(LAW_PARAMS[system])), "", "", p)


def exam_laws(system, doses=pe.DOSES, single_doses=pe.DOSES, qualitative=None):
    """§11 的参照定律表：真定律、16 个方向 × doses（θ、V2 用）、单参数 ±single_doses（§11.2 降为描述性）、定性错误
    （qualitative=None 时全部，否则只取给出的）。参数错的定律 kind 都是 ""；方向定律 param 为空、dose = p（> 0）。"""
    out = [pe.TRUE_LAW]
    out += [direction_law(system, j, p) for p in doses for j in range(DIRECTIONS)]
    for name in LAW_PARAMS[system]:
        for p in single_doses:
            out += [pe.param_law(name, p), pe.param_law(name, -p)]
    out += [pe.Law(k, (), k) for k in QUALITATIVE[system] if qualitative is None or k in qualitative]
    return out


def counterfactual_controls(tid, v, start, ticks):
    """§4.3 / §11.4 的 Q-cf：donor（datasets.donor_id）在 [start, start+ticks) 的下达动作拼进本轨迹（窗口外仍是本轨迹自己的），
    再按本轨迹的执行链（延迟、增益、执行噪声）得到执行动作 [horizon, 2]，与 tools/probe_actions.counterfactual_end 同一做法。
    → (执行动作, donor 编号)。"""
    from . import datasets
    donor = datasets.donor_id(tid)
    swapped = systems.splice_window(systems.commanded_controls(tid), systems.commanded_controls(donor), start, ticks)
    return systems.applied_ticks(tid, v, swapped), donor


# ———————————————————————— 一阶：van_der_pol、multi_particle、landscape（systems.py）————————————————————————

def _v7_field(name, v, law):
    """→ f(q, u)（不含软墙；名义参数时与 systems.<场景>.vfield 逐式相同）。"""
    S = systems.REGISTRY[name]
    g = 0. if law.kind == "action_blind" else law.m("G")
    if name == "van_der_pol":
        mu = v.param(name, "mu")*law.m("mu"); k = law.m("k")

        def f(q, u):
            x, w = q
            return np.array([w+g*u[0], mu*(1-x*x)*w-k*x+g*u[1]])
        return f
    if name == "multi_particle":
        n = v.param(name, "n")
        a = 0. if law.kind == "no_interaction" else v.param(name, "repulsion")*law.m("repulsion")
        k = v.param(name, "trap")*law.m("trap"); s = S.S*law.m("width")
        g = 0. if law.kind == "action_blind" else v.param(name, "drive")*law.m("G")     # PEXAM5：G 乘这条轨迹的 drive（PRAND）

        def f(q, u):
            p = q.reshape(n, 2)
            d = p[:, None, :]-p[None, :, :]
            w = np.exp(-(d**2).sum(-1)/(2*s**2))
            np.fill_diagonal(w, 0.)
            out = -k*p+a*(w[..., None]*d).sum(1)
            out[0] += g*u
            return out.reshape(-1)
        return f
    if name == "landscape":
        depth = v.param(name, "depth")*law.m("depth")
        drive = 0. if law.kind == "action_blind" else v.param(name, "drive")*law.m("drive")
        shape = v.shape

        def f(q, u):
            return -depth*S.potential_grad(q, shape)+drive*u
        return f
    raise ValueError(name)


# ———————————————————————— push（new_systems.Push，每 tick 256 个 RK4 子步）————————————————————————

class _Push(new_systems.Push):
    """new_systems.Push.field 的逐式副本，常数可乘扰动、接触可关。名义值时与原式逐位相同（测试核）。"""
    RHO = .383
    CONTACT = True

    def __init__(self, params, law):
        self.size = new_systems.param("push", params, "size")
        self.mu = new_systems.param("push", params, "mu_s")*law.m("mu_s")
        self.slope = new_systems.param("push", params, "slope")
        self.phi = math.radians(new_systems.param("push", params, "slope_dir"))
        # PEXAM5（prand）：推杆速度 SPEED·drive、接触刚度 stiffness 取这条轨迹的参数（Push.speed / Push.stiffness；参数缺省时
        # 就是类常数，逐位不变），定律乘子乘在它上面
        self.SPEED = 0. if law.kind == "action_blind" else new_systems.Push.speed(self, params)*law.m("G")
        self.ETA_P = new_systems.Push.ETA_P*law.m("eta_p")
        self.ETA_B = new_systems.Push.ETA_B*law.m("eta_b")
        self.RHO = _Push.RHO*law.m("rho")
        self.STIFF = new_systems.Push.stiffness(self, params)*law.m("stiff")
        self.CONTACT = law.kind != "no_interaction"

    def law_field(self, q, u):
        size, mu, slope, phi = self.size, self.mu, self.slope, self.phi
        if self.CONTACT:
            f, tau, _ = self.contact(q, size)
        else:
            f, tau = np.zeros(2), 0.
        dc = self.SPEED*u-f/self.ETA_P+self._wall(q[:2], self.WALL_P)
        F = f+self.W*slope*np.array([math.cos(phi), math.sin(phi)])+self._wall(q[2:4], self.WALL_B)
        rho = self.RHO*size
        norm = math.sqrt(F[0]**2+F[1]**2+(tau/rho)**2)
        s = max(0., 1.-mu*self.W*math.sqrt(1.-slope**2)/norm) if norm > 0 else 0.
        return np.array([dc[0], dc[1], s*F[0]/self.ETA_B, s*F[1]/self.ETA_B, s*tau/(rho**2*self.ETA_B)])


# ———————————————————————— 二阶（second_order）————————————————————————

def _so_impl(name, law, params=None):
    """second_order 的实例副本，常数按定律乘扰动（K、G、POLE_DAMPING）。PEXAM5（prand）：乘在这条轨迹的参数上——
    单摆、弹球的动作系数 K·drive，小车摆的 gravity、pole_damping、K·drive（second_order 的 coeffs / gain，参数缺省时就是
    类常数，乘 1.0 精确，逐位不变）。spring_chain 的 drive 不进 K（在 _so_values 里单独乘，和仓库 A[n, 2n] = K·drive 同一写法）。"""
    params = {} if params is None else params            # 缺省 = 全部默认参数（drive 1、类常数）
    imp = copy.copy(second_order.SYSTEMS[name])
    S = type(imp)
    if name == "pendulum":
        k0 = S.coeffs(imp, params)[2]
    elif name == "bouncing_balls":
        k0 = S.gain(imp, params)
    elif name == "cart_pole":
        _, _, _, g0, c0, k0 = S.coeffs(imp, params)
        imp.G = g0*law.m("gravity")
        imp.POLE_DAMPING = c0*law.m("pole_damping")
    elif name == "spring_chain":
        k0 = S.K
    if name in ("pendulum", "bouncing_balls", "spring_chain", "cart_pole"):
        imp.K = 0. if law.kind == "action_blind" else k0*law.m("G")
    return imp


def _so_values(name, params, law):
    """second_order 的参数值（绕开范围检查）。"""
    P = second_order.PARAMS[name]
    val = lambda k: params.get(k, P[k][0])
    if name == "pendulum":
        return dict(gl=val("g_over_l")*law.m("g_over_l"), gamma=val("damping")*law.m("damping"))
    if name == "cart_pole":
        return dict(l=val("length"), ratio=val("mass_ratio")*law.m("mass_ratio"), b=val("friction")*law.m("friction"))
    if name == "spring_chain":
        return dict(n=val("n"), k=val("stiffness")*law.m("stiffness"), gamma=val("damping")*law.m("damping"), drive=val("drive"))
    if name == "bouncing_balls":
        return dict(n=val("n"), e=val("restitution")*law.m("restitution"), beta=val("drag")*law.m("drag"))
    raise ValueError(name)


def _so_field(name, imp, vals):
    """二阶场景完整状态上的光滑向量场 F(z, u)（pendulum、cart_pole 用仓库的 field；spring_chain 写成一阶系统）。"""
    if name == "pendulum":
        return lambda z, u: imp.field(z, u, vals["gl"], vals["gamma"])
    if name == "cart_pole":
        return lambda z, u: imp.field(z, u, vals["l"], vals["ratio"]*imp.M, vals["b"])
    if name == "spring_chain":
        n, k, gamma, drive = vals["n"], vals["k"], vals["gamma"], vals["drive"]
        lap = 2*np.eye(n)-np.eye(n, k=1)-np.eye(n, k=-1)
        rest = np.stack((imp.rest(n), np.zeros(n)), -1)

        def F(z, u):
            pos = z[:2*n].reshape(n, 2)-rest; vel = z[2*n:].reshape(n, 2)
            acc = -k*lap@pos-gamma*vel
            acc[0] += imp.K*drive*u
            return np.concatenate((vel.ravel(), acc.ravel()))
        return F
    raise ValueError(name)


def _cart_pole_decoupled(imp, vals):
    """no_interaction：摆 θ̈ = (g/l) sin θ − c_p θ̇（支点固定），小车 (M+m)ẍ = K·u_x − b·ẋ + F_wall。"""
    l, m, b = vals["l"], vals["ratio"]*imp.M, vals["b"]

    def F(z, u):
        x, xd, th, om = z
        wall = 0.
        if abs(x) > imp.TRACK:
            wall = -imp.WALL_K*(abs(x)-imp.TRACK)*math.copysign(1., x)-imp.WALL_C*xd
        return np.array([xd, (imp.K*u[0]-b*xd+wall)/(imp.M+m), om, imp.G/l*math.sin(th)-imp.POLE_DAMPING*om])
    return F


class _NoPairBalls(second_order.BouncingBalls):
    """no_interaction：只保留墙约束（约束编号 0…4n−1 不变，球对全部去掉）。"""

    def _gaps(self, pos):
        g, pairs = super()._gaps(pos)
        return g[:4*len(pos)], pairs

    def _sgaps(self, pos):
        return super()._sgaps(pos)[:4*len(pos)]

    def _curvature(self, pos, vel, acc, beta, T):
        return super()._curvature(pos, vel, acc, beta, T)[:4*len(pos)]


def _balls_tick(imp, vals, q, u):
    """BouncingBalls.tick 的逐式副本（参数值直接给，不过范围检查）。"""
    n, e, beta = vals["n"], vals["e"], vals["beta"]
    pos = q[:2*n].reshape(n, 2).copy(); vel = q[2*n:].reshape(n, 2).copy()
    acc = np.zeros((n, 2)); acc[0] = imp.K*u
    for _ in range(imp.SUBSTEPS):
        imp.substep(pos, vel, acc, beta, e, PERIOD/imp.SUBSTEPS)
    return np.concatenate((pos.ravel(), vel.ravel()))


def _chain_matrices(imp, vals):
    """SpringChain.generator / matrices 的逐式副本（参数值直接给）。"""
    n, k, gamma, drive = vals["n"], vals["k"], vals["gamma"], vals["drive"]
    lap = 2*np.eye(n)-np.eye(n, k=1)-np.eye(n, k=-1)
    A = np.zeros((2*n+1, 2*n+1))
    A[:n, n:2*n] = np.eye(n); A[n:2*n, :n] = -k*lap; A[n:2*n, n:2*n] = -gamma*np.eye(n); A[n, 2*n] = imp.K*drive
    E = expm(A*PERIOD)
    return E[:2*n, :2*n], E[:2*n, 2*n]


def _chain_tick(imp, vals, Phi, Gam, q, u):
    n = vals["n"]
    pos = q[:2*n].reshape(n, 2); vel = q[2*n:].reshape(n, 2)
    rest = np.stack((imp.rest(n), np.zeros(n)), -1)
    z = np.concatenate((pos-rest, vel))
    z = Phi@z+Gam[:, None]*u[None, :]
    return np.concatenate(((z[:n]+rest).ravel(), z[n:].ravel()))


# ———————————————————————— 通用：RK4、线性化、只有动作力的系统 ————————————————————————

def _rk4_tick(F, q, u, n):
    h = PERIOD/n
    for _ in range(n):
        k1 = F(q, u); k2 = F(q+h*k1/2, u); k3 = F(q+h*k2/2, u); k4 = F(q+h*k3, u)
        q = q+h*(k1+2*k2+2*k3+k4)/6
    return q


def jacobian(F, z0, eps=FD_EPS):
    """中心差分雅可比 ∂F(z, 0)/∂z 在 z0 处。"""
    z0 = np.asarray(z0, dtype=np.float64); u0 = np.zeros(2)
    cols = []
    for i in range(len(z0)):
        dz = np.zeros_like(z0); dz[i] = eps
        cols.append((F(z0+dz, u0)-F(z0-dz, u0))/(2*eps))
    return np.stack(cols, -1)


def linearize(F, z0):
    """线性化定律的向量场：f(z_s,0) + J(z − z_s) + [F(z,u) − F(z,0)]。"""
    z0 = np.asarray(z0, dtype=np.float64).copy()
    f0 = F(z0, np.zeros(2)); J = jacobian(F, z0)
    return lambda z, u: f0+J@(z-z0)+(F(z, u)-F(z, np.zeros(2)))


def _positions(name, D):
    """二阶场景完整状态里位置分量和速度分量的下标。"""
    if name == "pendulum":
        return np.array([0]), np.array([1])
    if name == "cart_pole":
        return np.array([0, 2]), np.array([1, 3])
    h = D//2
    return np.arange(h), np.arange(h, D)


def action_only_field(name, F):
    """只有动作力的系统（additive_push 用）。一阶：F(z,u) − F(z,0)；二阶：位置的导数 = 速度，速度的导数 = 加速度里的动作项。"""
    if name not in SECOND_ORDER:
        return lambda z, u: F(z, u)-F(z, np.zeros(2))

    def G(z, u):
        d = F(z, u)-F(z, np.zeros(2))
        out = np.zeros_like(z)
        p, w = _positions(name, len(z))
        out[p] = z[w]; out[w] = d[w]
        return out
    return G


SUBSTEPS = {"van_der_pol": 128, "multi_particle": 128, "landscape": 128, "push": 256, "pendulum": 50, "cart_pole": 100,
            "spring_chain": 64}       # spring_chain 的真定律用矩阵指数；64 只用于定性定律的 RK4（线性系统，误差 < 1e-12）


# ———————————————————————— 一条定律的单 tick 推进 ————————————————————————

def stepper(name, v, law, z0):
    """→ tick(z, u)：按定律推进一个 tick。z0：起点（线性化的展开点）。additive_push 由 simulate 另行组合，这里不处理。"""
    params = pe.trajectory_params(name, v)       # PEXAM5：v 按轨迹 resolve 过（prand 没 resolve 时报错）
    if name in FIRST_ORDER_V7:
        S = systems.REGISTRY[name]
        f = _v7_field(name, v, law)
        if law.kind == "linearized":
            f = linearize(f, z0)
        if v.is_default:                    # 默认数据集走 reference_trajectory：没有软墙（PEXAM2-1 #1）
            F = f
        else:                               # 有调节项的数据集走 variant_trajectory：vfield + wall
            F = lambda q, u: f(q, u)+S.wall(q)
        return lambda z, u: _rk4_tick(F, z, u, SUBSTEPS[name])
    if name == "push":
        P = _Push(params, law)
        F = P.law_field
        return lambda z, u: _rk4_tick(F, z, u, SUBSTEPS[name])
    imp = _so_impl(name, law, params); vals = _so_values(name, params, law)
    if name == "bouncing_balls":
        if law.kind == "no_interaction":
            nb = _NoPairBalls(); nb.K = imp.K
            imp = nb
        return lambda z, u: _balls_tick(imp, vals, z, u)
    if name == "spring_chain":
        if law.kind == "no_interaction":
            n, k, gamma, drive = vals["n"], vals["k"], vals["gamma"], vals["drive"]
            rest = np.stack((imp.rest(n), np.zeros(n)), -1)

            def F(z, u):
                pos = z[:2*n].reshape(n, 2)-rest; vel = z[2*n:].reshape(n, 2)
                acc = -2*k*pos-gamma*vel
                acc[0] += imp.K*drive*u
                return np.concatenate((vel.ravel(), acc.ravel()))
            return lambda z, u: _rk4_tick(F, z, u, SUBSTEPS[name])
        Phi, Gam = _chain_matrices(imp, vals)
        return lambda z, u: _chain_tick(imp, vals, Phi, Gam, z, u)
    if name == "cart_pole" and law.kind == "no_interaction":
        F = _cart_pole_decoupled(imp, vals)
    else:
        F = _so_field(name, imp, vals)
    if law.kind == "linearized":
        if name == "cart_pole":             # 只线性化光滑动力学，轨道缓冲按当前状态原样加回（PEXAM2-1 #4）
            smooth = copy.copy(imp); smooth.TRACK = math.inf
            Fs, Ff = _so_field(name, smooth, vals), F
            Fl = linearize(Fs, z0)
            F = lambda z, u: Fl(z, u)+(Ff(z, u)-Fs(z, u))
        else:
            F = linearize(F, z0)
    return lambda z, u: _rk4_tick(F, z, u, SUBSTEPS[name])


def smooth_field(name, v, law):
    """additive_push 用的光滑向量场（不含软墙）。bouncing_balls 没有（单独处理）。"""
    params = pe.trajectory_params(name, v)       # PEXAM5：v 按轨迹 resolve 过（prand 没 resolve 时报错）
    if name in FIRST_ORDER_V7:
        return _v7_field(name, v, law)
    if name in ("push", "bouncing_balls"):
        raise ValueError(f"{name} 的 additive_push 在 simulate 里单独处理")
    imp = _so_impl(name, law, params); vals = _so_values(name, params, law)
    return _so_field(name, imp, vals)


def _advance(tick, z0, u, ticks):
    z = np.asarray(z0, dtype=np.float64).copy(); out = [z.copy()]
    for t in range(ticks):
        z = tick(z, u[t]); out.append(z.copy())
    return np.stack(out)


def simulate(name, v, z0, u, law, ticks):
    """从起点 z0（仿真器的完整状态）按定律 law、执行动作 u [≥ticks, 2] 推 ticks 个 tick → [ticks+1, D]。"""
    u = np.asarray(u, dtype=np.float64)
    if v.process_noise:
        raise ValueError("physics exam: process noise is not supported")
    if law.kind != "additive_push":
        return _advance(stepper(name, v, law, z0), z0, u, ticks)
    free = _advance(stepper(name, v, pe.TRUE_LAW, z0), z0, np.zeros_like(u), ticks)
    z0 = np.asarray(z0, dtype=np.float64)
    if name == "bouncing_balls":
        n = len(z0)//4; K = second_order.SYSTEMS[name].gain(pe.trajectory_params(name, v))     # K·drive（PEXAM5：这条轨迹的 drive）
        pos = np.zeros((ticks+1, n, 2)); vel = np.zeros((ticks+1, n, 2))
        for t in range(ticks):                 # 只有动作力：第 0 个球匀加速 K·u（无阻力、无碰撞），从静止出发
            a = K*u[t]
            pos[t+1] = pos[t]; vel[t+1] = vel[t]
            pos[t+1, 0] = pos[t, 0]+vel[t, 0]*PERIOD+.5*a*PERIOD**2; vel[t+1, 0] = vel[t, 0]+a*PERIOD
        return free+np.concatenate((pos.reshape(ticks+1, -1), vel.reshape(ticks+1, -1)), 1)
    if name == "push":
        P = _Push(pe.trajectory_params(name, v), pe.TRUE_LAW)          # PEXAM5：推杆速度取这条轨迹的 drive
        push = np.zeros((ticks+1, 5))
        push[1:, :2] = np.cumsum(P.SPEED*u[:ticks]*PERIOD, 0)       # 只有动作力：推杆 dc/dt = SPEED·u，方块不动
        return free+push
    G = action_only_field(name, smooth_field(name, v, pe.TRUE_LAW))
    a0 = z0.copy()
    if name in SECOND_ORDER:
        a0[_positions(name, len(z0))[1]] = 0.
    act = _advance(lambda z, ut: _rk4_tick(G, z, ut, SUBSTEPS[name]), a0, u, ticks)
    return free+(act-a0)


# ———————————————————————— 起点重建（规格 §5.2）————————————————————————

PX = {"van_der_pol": 27., "multi_particle": 48., "landscape": 48., "push": 48., "pendulum": 80., "cart_pole": 36.,
      "spring_chain": 48., "bouncing_balls": 48.}


def start_state(name, v, pos, vel=None, aux=None):
    """读出 → 仿真器的完整状态，和被截到域内的分量数。pos：位置读出（state_readout.target 的单位）；vel：速度读出
    （velocity_target 的单位，二阶场景）；aux：push 的朝向读出 (cos θ, sin θ)。"""
    params = pe.trajectory_params(name, v)       # PEXAM5：v 按轨迹 resolve 过（prand 没 resolve 时报错）
    pos = np.asarray(pos, dtype=np.float64)
    if name in FIRST_ORDER_V7:
        S = systems.REGISTRY[name]
        q = pos/PX[name]; b = S.BOUND                   # 截到域内最近点（PEXAM2-1 #12：不留 0.98 余量）
        bad = int((np.abs(q) > b).sum())
        return np.clip(q, -b, b), bad
    if name == "push":
        c, bb = pos[:2]/48., pos[2:4]/48.
        th = math.atan2(aux[1], aux[0])
        q = np.array([c[0], c[1], bb[0], bb[1], th]); b = new_systems.Push.BOUND
        bad = int((np.abs(q[:4]) > b).sum())
        q[:4] = np.clip(q[:4], -b, b)
        return q, bad
    vel = np.asarray(vel, dtype=np.float64)
    if name == "pendulum":
        x, y = pos/80.
        th = math.atan2(x, -y)
        om = (vel[0]*math.cos(th)+vel[1]*math.sin(th))/80.
        return np.array([th, om]), 0
    if name == "cart_pole":
        l = second_order.param(name, params, "length")
        x, xb, yb = pos/36.; vx, vxb, vyb = vel/36.
        th = math.atan2(xb-x, yb)
        om = ((vxb-vx)*math.cos(th)-vyb*math.sin(th))/l
        b = second_order.CartPole.BOUND
        bad = int(abs(x) > b)
        return np.array([float(np.clip(x, -b, b)), vx, th, om]), bad
    if name == "spring_chain":
        p = pos/48.; w = vel/48.; b = second_order.SpringChain.BOUND
        bad = int((np.abs(p) > b).sum())
        return np.concatenate((np.clip(p, -b, b), w)), bad
    if name == "bouncing_balls":
        imp = second_order.SYSTEMS[name]
        n = len(pos)//2
        p = (pos/48.).reshape(n, 2).copy(); w = (vel/48.).reshape(n, 2).copy()
        gaps, _ = imp._gaps(p)
        bad = int((gaps < 0).sum())
        for i in range(n):                      # 读出的两球心重合时投影的法向无定义（PEXAM2-1 #10）：后一个球沿 +x 挪 1e-6 再投影
            for j in range(i+1, n):
                if np.hypot(*(p[j]-p[i])) < 1e-9:
                    p[j, 0] += 1e-6
        imp._project(p, w)                      # 墙外、重叠的位置推回边界（仓库的投影），去掉法向接近速度
        z = np.concatenate((p.ravel(), w.ravel()))
        if not np.isfinite(z).all():
            raise ValueError("bouncing_balls: start state not finite after projection")
        return z, bad
    raise ValueError(name)


def exam_test_ids(name):
    """考卷的测试轨迹编号（SCENES 里数据集的测试段）。"""
    from . import datasets
    return list(datasets.parse(SCENES[name]).split_range("test"))


def check_no_leak(name, model_datasets, exam_ids=None):
    """D5（排查 12-16）：开考前核对“模型训练、选检查点用过的编号 ∩ 考卷窗口 = ∅”，不满足就拒考（ValueError）。
    model_datasets：模型见过的数据集字符串（如 'pendulum~tubelet=pair:2000'）。同一系统的数据集，不论调节项（同一编号的
    初值、动作随机流相同），训练段和验证段都算见过；别的系统不算。exam_ids：考卷用到的测试编号，None = 整个测试段。
    → 核对过的数据集个数。"""
    from . import datasets
    exam = set(exam_test_ids(name) if exam_ids is None else (int(t) for t in exam_ids))
    system = datasets.parse(SCENES[name]).system
    checked = 0
    for ds in model_datasets:
        spec = datasets.parse(ds)
        if spec.system != system:
            continue
        checked += 1
        seen = [t for t in sorted(exam) if t < spec.count and spec.split_for(t) in ("train", "validation")]
        if seen:
            raise ValueError(f"{name}: exam trajectories {seen[:5]}{'…' if len(seen) > 5 else ''} ({len(seen)} total) "
                             f"are in the train/validation segments of {ds}; refusing the exam (audit D5)")
    return checked


def secant_velocity(name, v, states, prev):
    """E7（排查 12-16）：两帧编码（tick t−1、t）看到的速度 = 位置读出目标的差商 (x_t − x_{t−1})/Δt（velocity_target 的单位
    px/s），不是 t 时刻的瞬时导数。states [n, D] 是 tick 0…n−1 的状态，prev 是 tick −1 的状态（数据集的零动作预跑那一 tick）。"""
    from .runtime import state_readout
    params = dict(v.params)        # 只用于读出目标（几何量、个数，不在 PRAND 表里），prand 开着、没 resolve 也一样（PEXAM5）
    y = state_readout.targets(name, np.concatenate((np.asarray(prev)[None], np.asarray(states))), params)
    return (y[1:]-y[:-1])/PERIOD


def _clip_domain(name, q):
    """单 tick 推进后的完整状态按 start_state 同一规则截回域内（只在读出不准、射出域外时起作用）。"""
    q = np.asarray(q, dtype=np.float64).copy()
    if name == "cart_pole":
        b = second_order.CartPole.BOUND; q[0] = np.clip(q[0], -b, b)
    elif name == "spring_chain":
        n = len(q)//2; b = second_order.SpringChain.BOUND; q[:n] = np.clip(q[:n], -b, b)
    return q


SHOOT_STARTS = 4           # 打靶的起点数：主起点 + 3 个固定扰动（Codex PEXAM2-2 #3：碰撞时解可能不唯一）
SHOOT_SEED = 20261216
SHOOT_TIE = 1e-8           # 两个解的残差平方和相差在 SHOOT_TIE + 1% 以内算“一样好”
SHOOT_DIFF = 1e-3          # 一样好的解里，t 时刻完整状态相差超过它（最大分量差）就记为多解


def start_state_secant(name, v, pos, vbar, u_prev):
    """E7：二阶场景的起点重建，速度读出是差商 vbar（secant_velocity 的单位）。读出只给出 t−1、t 两个时刻的构形
    （pos − Δt·vbar 和 pos），瞬时速度由真定律的一 tick 打靶补出：找 t−1 的完整状态 q₋ 使它的构形 ≈ pos − Δt·vbar、
    按真定律和执行动作 u_prev（数据集里 tick t−1 → t 的动作；t = 0 时是零动作预跑）推一 tick 后的构形 ≈ pos（像素平方
    误差最小，scipy least_squares），起点 = 推一 tick 后的状态。
    解不保证唯一：光滑场景里一 tick 很短，局部唯一，读出与真值一致时回到真状态（测试核）；有碰撞（弹球撞墙/互撞）时
    不同的 q₋ 可以给出同样的两帧构形。弹球实测（12-16，真读出，5 条测试轨迹 × 32 个起点）：最后一 tick 里撞墙的球，
    t 时刻的位置被墙定住，入射速度不同、反弹后速度也不同的 q₋ 都给出同样两帧，t 时刻速度两帧不可辨识（约 4 成窗口；
    别的二阶场景没有这个问题）。所以从 SHOOT_STARTS 个起点各解一次：取残差最小的解，和主起点的解一样好时优先主起点；
    一样好的解之间 t 时刻状态差超过 SHOOT_DIFF 就标记 ambiguous。多起点只能找到一部分多解（标记数是下界）。起点 oracle
    在 §11.1 下只作描述，答卷里记 ambiguous 的个数，不改判卷。
    → (完整状态, 被截到域内的分量数（按 start_state 的规则数 t 时刻的读出）, 打靶是否失败而退回初值, 是否多解)。"""
    from scipy.optimize import least_squares
    from .runtime import state_readout
    params = pe.trajectory_params(name, v)       # PEXAM5：v 按轨迹 resolve 过（prand 没 resolve 时报错）
    pos = np.asarray(pos, dtype=np.float64); vbar = np.asarray(vbar, dtype=np.float64)
    u1 = np.asarray(u_prev, dtype=np.float64).reshape(1, 2)
    target = lambda q: state_readout.target(name, q, params)
    tick = stepper(name, v, pe.TRUE_LAW, None)
    prev_pos = pos-PERIOD*vbar
    q_naive, bad = start_state(name, v, pos, vbar)
    guess, _ = start_state(name, v, prev_pos, vbar)
    guess = np.asarray(guess, dtype=np.float64)

    def resid(q):
        q1 = tick(np.asarray(q, dtype=np.float64), u1[0])
        r = np.concatenate((target(q)-prev_pos, target(q1)-pos))
        return r if np.isfinite(r).all() else np.full(len(r), 1e6)

    rng = np.random.default_rng(SHOOT_SEED)
    starts = [guess]+[guess+.3*(np.abs(guess)+1.)*rng.standard_normal(len(guess)) for _ in range(SHOOT_STARTS-1)]
    sols = []                                  # (残差平方和, t 时刻状态, 是否主起点)
    for k, x0 in enumerate(starts):
        try:
            sol = least_squares(resid, x0, method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200*(len(guess)+1))
            q1 = tick(sol.x, u1[0])
            c = float((resid(sol.x)**2).sum())
        except (ValueError, FloatingPointError):
            continue
        if np.isfinite(q1).all() and np.isfinite(c):
            sols.append((c, q1, k == 0))
    c0 = float((resid(guess)**2).sum())
    sols = [x for x in sols if x[0] <= c0]
    if not sols:
        return q_naive, bad, True, False
    best = min(x[0] for x in sols)
    tied = [x for x in sols if x[0] <= best*1.01+SHOOT_TIE]
    pick = next((x for x in tied if x[2]), tied[0])
    q1 = pick[1]
    def gap(a, b):
        d = np.asarray(a-b, dtype=np.float64)
        if name == "cart_pole":
            d[2] = (d[2]+np.pi) % (2*np.pi)-np.pi            # 摆角差 2π 是同一个状态
        return float(np.max(np.abs(d)))
    ambiguous = any(gap(x[1], q1) > SHOOT_DIFF for x in tied)
    q1 = _clip_domain(name, q1)
    if name == "bouncing_balls":
        imp = second_order.SYSTEMS[name]; n = len(q1)//4
        p, w = q1[:2*n].reshape(n, 2).copy(), q1[2*n:].reshape(n, 2).copy()
        imp._project(p, w); q1 = np.concatenate((p.ravel(), w.ravel()))
    return q1, bad, False, bool(ambiguous)


def orientation_target(states):
    """push 的朝向探针目标 (cos θ, sin θ)（规格 §5.2 的补：位置读出里没有朝向）。"""
    th = np.asarray(states)[:, 4]
    return np.stack((np.cos(th), np.sin(th)), -1)


# ———————————————————————— 渲染：和 frames() 同一条路 ————————————————————————

def render(system, v, trajectory_id, states, ticks):
    """states [L, D]（仿真器的完整状态），ticks [L]（每帧的 tick，−1…32）。"""
    ticks = np.asarray(ticks)
    if isinstance(system, systems.NewSystem):
        return system.draw(states, trajectory_id, v, ticks)
    return pe.render(system, v, trajectory_id, states, ticks)


def pair_ticks(times=pe.TIMES):
    """两帧编码时每个时长 T 要画的相对 tick：(T−1, T)。→ 需要画的相对 tick 列表、每个 T 的 (前一帧下标, 本帧下标)。"""
    need = sorted({t for T in times for t in (T-1, T)})
    return need, [(need.index(T-1), need.index(T)) for T in times]

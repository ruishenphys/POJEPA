"""式8—11：共享条件动力学与分段 exponential-Euler 积分。

起点 g=mean_N(X)，[lambda,g] 经共享 65→64 SiLU 干路生成 A/B。
完整右端为 Ac+Ba+N；N 将内容/谱/空间分数相加后稀疏聚合，再加 M_a。
每次查询固定起点上下文，每步重算当前 C/动作交互，调度不跨控制边界。
网络宽度与初始化是固定实现选择；非线性完整流不继承自由块稳定性保证。

forcing_space="token"（导师 2026-11-08）：动作驱动与非线性交互改在 token 特征空间计算再投影回模态，
    Y = Psi C,   dC/dt = A(Lambda,g) C + Psi^T [ B(X_t, a) + F(Y, X_t, a) ]，
其中 X_t=P_in(Z_t) 为起点 token 特征（每次查询固定），B 为逐 token 动作驱动场（对 a 线性），
F 为 token 间稀疏注意力（内容分数+相对位置偏置）加逐 token 残差 M(Y,X_t,a)。A 仍是阻尼旋转块，只依赖
(lambda_k,g)，与同一特征值子空间内的任意正交变换 Q（含符号翻转）对易，因此 Psi->Psi Q 时 C->Q^T C、
Y 与预测不变。默认 "modal" 为 v7 原式，参数、随机数消耗与数值逐位不变。

complement="shared"（C3 方案 B，Jerry 2026-11-22：前 K 个模态照常，被截掉的补空间整体保留并参与演化，不丢信息）：
状态是模态系数 C [B,K,64] 加补空间场 R [B,N,64]，R 落在 span(Psi) 的正交补里，Y = Psi C + R，P_perp = I - Psi Psi^T，
    dC/dt = A(Lambda,g) C + Psi^T [ B(X_t,a) + F(Y,X_t,a) ],
    dR/dt = A(lambda_perp,g) R + P_perp [ B(X_t,a) + F(Y,X_t,a) ],
lambda_perp = 被截掉的特征值的均值（spectral.SpectralResult.complement_eigenvalue），A_perp 用同一个条件网络、不加参数。
CNORM 开关三 complement_eigenvalue="unit"（默认 "mean" = 上式）：lambda_perp ≡ 1，与网格无关（docs/segments/CNORM.md §3）。
    均值 (tr L − Σ_{k≤K} λ_k)/(N − K) 随网格变，因为亲和矩阵对角恒为 1，tr L = N − Σ_i 1/d_i，粗网格度数小、1/d_i 大
    （常数场上 16×16、12×12、8×8 分别约 0.949、0.906、0.767）。1 是零自环归一化拉普拉斯谱 [0, 2] 的均值 tr/N，即谱中心，
    不依赖 N、K 和输入。换成常数后 A_perp 对 token 轴是常数；在 BE 下（条件网络的 g 输入恒为 0，A_perp 只取决于 λ_⊥）它对网格
    也是常数，补空间的自由流 e^{τA_perp} 与任意线性池化 R 可交换。不在 BE 下时 A_perp 还读 g = mean_N(X)，跨网格的 g 不同，
    这条可交换性不成立（开关只接 BE 主结构）。
    只换 A_perp 的输入（截断处平滑收拢的目标值随之一起换），R 的定义、P_perp、积分和读出都不动；命题 4.1 与 BE 的界只要求
    每个块是阻尼 ≥ γ₀ 的阻尼旋转，不依赖 lambda_perp 的取值。
积分状态把 R 的 N 行接在 C 的 K 行后面，形状 [B,K+N,64]，R 行的阻尼旋转块是 A_perp 广播，所以积分器、指数欧拉步
都不用改，只改右端。A_perp 对 token 轴是常数（只作用在通道对上），与 P_perp 对易，R 每一步都留在正交补里。
complement="none"（默认）完全不建 R：没有 P_perp[B+F]、没有 A_perp，F 只看 Psi C，与以前逐位相同。

STAB（2026-11-30 的“最小稳定化”：F 的谱范数上限 spectral_cap 和阻尼下限 damping_floor）在 Jerry 11-30 22:12 改选限放大结构
BE 后淘汰，2026-12-14 删除（CLEAN）。实现、推导和实测记录在 full-model 45f3df5 及以前的本文件和 docs/segments/STAB.md。

BE（2026-11-30，统一方案第二阶段“限放大结构”，设计 `unified-plan/2026-11-30_bounded-expansion-design.md` §4.1、§7；
默认 bounded_expansion="off"，不建任何新参数或张量，前向、参数、随机数、检查点与以前逐位相同）。打开时只接 token 模式、
complement="shared"（模型另要求残差读出加读入读出互逆，见 model.POJEPA）：
    dY/dt = 𝒜·Y + B(X)·a + (γ₀ + (1 − θ)·L)·T_res(Y; X, a) + θ·L·T_att(Y)
  - 𝒜：每个（模态或补空间，通道对）一个阻尼旋转块，γ = γ₀ + softplus(raw)（initial_damping 是 softplus 部分的初值，总阻尼初值
    γ₀ + initial_damping），A 只读本征值 λ（条件网络的 g 输入恒为 0，那 64 列梯度恒为 0），不读输入的均值；
    γ₀ = softplus(be.gamma0_raw)（初值 0.02）、θ = sigmoid(be.mix_raw)（初值 0.5）是全局标量；L = expansion_budget。
  - T_att,i = Σ_j w̃_ij·V̄·y_j，‖V̄‖₂ ≤ 1；w 是每行 top-r 后 softmax 的行随机权重，w̃_ij = w_ij / sqrt(max(c_j, 1))，
    c_j = Σ_i w_ij（列归一，引理 A：‖W̃‖₂ ≤ 1）。"position"（BE）的打分只有相对位置偏置，连接对输入是常数，token_q/token_k
    不参与前向（它们经一个恒为 0 的项接在相对位置偏置上，梯度恒为 0，AdamW 下数值不变，参数表、优化器、“每个参数都有有限
    梯度”的检查都照旧）；"content"（BE-c）的打分加 β·⟨Q̄û_i, K̄û_j⟩，û = [y; x]/max(‖[y; x]‖, 0.25·√2·ρ̄)，ρ̄ 是 X 的
    逐 token 模长均方根，‖Q̄‖₂、‖K̄‖₂ ≤ 1，β = beta_max·sigmoid(be.beta_raw)（初值 beta_max/2）。打分和状态整体缩放无关。
  - T_res,i = W̄₂·silu(W̄_y y_i + W̄_x x_i + W_a a + b₁) + b₂，‖W̄_y‖₂ ≤ 0.7、‖W̄_x‖₂ ≤ 0.3、‖W̄₂‖₂ ≤ 1/1.1（逐块限，动作列和偏置
    不限），所以 1.1·‖W̄₂‖(‖W̄_y‖ + ‖W̄_x‖) ≤ 1。
  - B(X)_i = W̄₂ᴮ silu(W̄₁ᴮ x_i + b) + b'，两层各 ‖·‖₂ ≤ sqrt(c_B/1.1)，c_B = action_path_budget/action_norm_bound；
    action_norm_bound 是模型侧动作的欧氏模长上界（仿真场景 [−0.5, 0.5]² 时 √0.5），积分时动作超出它直接报错（命题的前提）。
  上限都是 W̄ = W·c/max(σ_max(W), c)，σ_max 每次建上下文用 float64 SVD 精确求一次（梯度 u vᵀ）。
  图谱固定时（Ψ、λ、λ_⊥、网格、动作、时长、积分调度相同）潜在增益 ‖∂Y_τ/∂X‖₂ ≤ Π_k(1 + h_k·L_tot) ≤ e^{L_tot·τ}，
  L_tot = L + action_path_budget（设计文档命题 1、2；每步 ‖E_h‖ ≤ e^{−γ₀h}，‖H_h‖ ≤ (1 − e^{−γ₀h})/γ₀）。图谱随输入重建的
  那一条反馈不在命题内，只在验证点量（runtime.comparison.bounded_expansion_snapshot）。content 的命题只在连接固定时成立。

B1 动作响应通道（2026-12-06，`unified-plan/audit/2026-12-05_cutoff-and-action-path-alternatives.md` §2.3，原型
`unified-plan/action-response/2026-12-05_action-response-prototype-results.md`；默认不算，integrate_segments 不给 response 时
前向、梯度、随机数和以前逐位相同）。给了响应态的初值 S_0（新查询时为 0）就在同一次积分里顺带推进
    S_{n+1} = E_n S_n + H_n f_n，  f_n = [Ψᵀ B(X_0) a_n; P_⊥ B(X_0) a_n]（就是这一步 rhs 的 action_linear），
E_n、H_n 是这一步状态更新用的同一组 exp(𝒜Δ_n)、∫₀^{Δ_n} exp(𝒜s)ds。动作分段常值，所以这就是
S_τ = ∫₀^τ e^{𝒜(τ−s)} B(X_0) a(s) ds 的精确值（不是近似）。S 只读 𝒜、B(X_0) 和动作，不读状态、不反馈进状态，所以状态的
积分、命题 1、2 的常数都不变；S 对动作序列严格线性，零动作时逐位为 0。response_propagation=False 是对照（原型的 c0 臂）：
S⁰_{n+1} = S⁰_n + Δ_n f_n = ∫₀^τ B(X_0) a(s) ds，去掉传播算子。BE 下每步 ‖E‖ ≤ e^{−γ₀Δ}、‖H‖ ≤ (1 − e^{−γ₀Δ})/γ₀，
[Ψᵀ; P_⊥] 保范，所以 ‖S_τ‖ ≤ max_n ‖B(X_0)a_n‖·(1 − e^{−γ₀τ})/γ₀。画图部分怎么用它见 model.py 模块说明。

LF 整体流结构（2026-12-14，Jerry 卡上定；方案 `unified-plan/formal-method/2026-12-14_formal-method-proposal.md` §2 LF-2；
默认 lifted_flow="off"，前向、参数、随机数和以前逐位相同）。只接 BE position。右端只读当前状态和（携带的）算子：
    dY/dt = 𝒜(λ)·Y + B(Y_t)·a + [Ψβ(λ)a] + (γ₀ + (1 − θ)·L)·T_res(Y; a) + θ·L·T_att(Y)
  - B(Y_t)：和现结构同一个两层网络、同样各限 sqrt(c_B/1.1)，输入从段起点 X_0 换成当前状态场 Y_t，每个积分步重算
    （bounded_b_field）。对状态的 Lipschitz 贡献 ≤ c_B·1.1·c_B·|a|_max = action_path_budget，L_tot = L + action_path_budget 不变。
  - T_res(Y; a) = W̄₂·silu(W̄_y y_i + W_a a + b₁) + b₂：第一层只有 [Y, a] 的 d + m 列，‖W̄_y‖₂ ≤ 1.0（原来给 W̄_x 的 0.3 还给
    W̄_y），1.1·‖W̄₂‖·‖W̄_y‖ ≤ 1，常数不变。T_att 本来只读 Y（position 的连接只看坐标）。
  - drive：模态行多一项 β(λ_k)a，β 是 1 → spectral_bias_width → d·m 的小网络（输出层零初始化），只读本征值、不读状态，
    所以不占 Lipschitz 预算、不设上限；Ψβa 落在 span(Ψ) 里，投到补空间为 0。替代 B1（响应态 S 不在预测帧里，和 LF 不相容）。
  - 上下文里不存 X_0 和 B 场（token_x、b_field 为 None），A 只读 λ（BE 本来就不读 g）。所以给定 (Ψ, λ, λ_⊥, 网格) 后右端是 Y
    的自治函数：从 Y_τ 接着积分和一直积下去是同一条轨迹，积分步落在同一网格上时逐步相同；BE 命题 1、2 的“图谱固定”前提在
    携带算子的整条滚动上都成立（model.py 模块说明 LF-1）。

TRN 动作搬运（2026-12-15，统一方案 `unified-plan/unified-physics-operator/2026-12-15_unified-physics-operator-plan.md` §3；
默认 action_transport="off"，参数、随机数、前向和以前逐位相同）。只接 LF（lifted_flow 为 on 或 drive）。生成元多一项
    dY/dt = …（LF 右端）+ S(v)·P_M Y，  S(v) = −Σ_m v_m D_m，  v = G a
  - M：潜在通道的前 r = d/4 个（transport_channels；d = 64 时 r = 16，两两成对，整对阻尼旋转块）。读入 W_in 是学出来的，
    “哪些内容可移动”由读入决定，所以固定取前 r 个通道和学一个 r 维正交子空间只差潜在空间的一个正交换基。
  - v = G a [B,2]：G（transport.gain，[2,m]，零初始化，不消耗随机数）把动作换成整幅画面的速度，单位“画面边长/周期”
    （列 0 沿 x 向右、列 1 沿 y 向下，和 geometry.regular_grid 的坐标同向），所以同一个 G 在 16×16、8×8、12×12 上是同一个物理
    位移；G·W 就是“每单位动作每周期移动几个 token”，可以直接对仿真器系数。v 在空间上均匀，和状态无关：这只是方案 §3.2 的
    “动作部分”。均匀速度下逐点搬运和整团按中心速度搬运是同一个算子；力场部分 v = F(q)（状态依赖、要按刚体整团搬运、占限放大
    预算）不在这一段，留到冻结后。
  - D_m：m 方向的谱导数，Nyquist 频率上取 0，所以 D_m 是实反对称矩阵，e^{hS} 就是傅里叶相移
    out(r,c) = Y(r − v_y h H, c − v_x h W)，对不到一格的位移也精确（限没有 Nyquist 分量的带限场）。边界 "periodic"：在 H×W 网格上做，e^{hS} 正交、成半群；
    "zero"：补零到 2H×2W、保留 Nyquist 相移取实部、裁回 H×W，|位移| ≥ 边长时置 0；范数 ≤ 1 的压缩，整格位移恰好是
    吸收式补零平移（出界的内容丢掉、进来的是 0、不回流），亚格位移有少量振铃绕回，不成半群。两种都不增加任何
    状态范数，所以命题 1、2 的界（每步 ≤ 1 + hL_tot）不变，搬运不占限放大预算、G 不设上限。
  - 只作用在 token 场 Y = ΨC + R 的 M 通道上：ΔY = e^{hS}Y_M − Y_M，再按 [ΨᵀΔY; P_⊥ΔY] 加回积分状态（project_token_forcing，
    正交换基），其余通道和其余项都不动。
  - 和指数欧拉的组合（Strang 分裂）：每个积分步 Δ 是 T_{Δ/2} ∘ EE_Δ ∘ T_{Δ/2}，T 用这一步的动作（积分步不跨动作边界，步内动作
    常值）。每一步只读这一步开头的状态、动作、Δ 和携带的算子，所以“分段 = 直接”照旧成立：切点在 0.25 周期网格上时，分段预测
    和直接预测走的是同一串积分步。验证点自检 lifted_flow_snapshot 照样核它。
"""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from . import update_cache
from .actions import (ActionSegments, _action_at, _bounded_all, _canonical, _next_step_schedule, action_at,
                      clip_action_segments, next_step_schedule, validate_action_segments)


# SCALE：六个宽度的第一轮固定值（default.yaml）；规模档位（runtime.scale）只在 token 模式下换成别的值
WIDTH_FIELDS = ("dynamic_dim", "condition_width", "query_dim", "spectral_bias_width", "spatial_bias_width", "action_hidden_width")
FIRST_ROUND_WIDTHS = dict(dynamic_dim=64, condition_width=64, query_dim=32, spectral_bias_width=32, spatial_bias_width=32,
                          action_hidden_width=64)


def _nonfinite_real(value) -> bool:
    """ACTS1-fix3: a real number (not bool) that is NaN or infinite, or too large for a float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return not math.isfinite(value)
    except OverflowError:
        return True


@dataclass(frozen=True)
class DynamicsConfig:
    """冻结的动力学结构与初始化配置。

    action_dim=m，单位由控制协议声明；dynamic_dim/condition_width=64，
    query_dim/两偏置宽=32，action_hidden_width=64，top_r=16。
    initial_damping=.1/控制周期，head_weight_std=1e-3；其余宽度/特征无量纲。
    """

    action_dim: int
    dynamic_dim: int
    condition_width: int
    query_dim: int
    top_r: int
    spectral_bias_width: int
    spatial_bias_width: int
    action_hidden_width: int
    initial_damping: float
    head_weight_std: float
    # "modal"：v7 原式 Ac+B(lambda,g)a+N(C,a)；"token"：Ac+Psi^T[B(X,a)+F(Psi C,X,a)]（见模块说明）
    forcing_space: str = "modal"
    # C3：补空间。"none"（默认）= 现模型；"shared" = 方案 B，补空间场 R 整体保留，用 A(lambda_perp,g) 演化（见模块说明）。只接 token 模式
    complement: str = "none"
    # BE：限放大结构（模块说明）。"off"（默认）= 现模型；"position" = BE（连接只按相对位置）；"content" = BE-c（打分加有界的内容项）。
    # 下面四个数只在打开时起作用，关时必须是默认值（检查点的配置快照只在打开时写它们）
    bounded_expansion: str = "off"
    expansion_budget: float = 0.4       # L（周期^-1）
    action_path_budget: float = 0.05    # c_B·|a|_max（周期^-1）
    action_norm_bound: float = 0.0      # |a|_max：模型侧动作的欧氏模长上界；打开时必须 > 0
    beta_max: float = 2.0               # 只对 content：β 的上界
    # METHOD 开关四：截断处平滑收拢的窗宽 δ_rel（0 = 关，现模型）。打开时喂给 A 的特征值换成
    # λ̃_k = λ_k + s_k(λ_⊥ − λ_k)，s_k = clamp(1 − (λ_c − λ_k)/(δ_rel λ_c), 0, 1)，λ_c = λ_{K+1}（taper_cutoff_eigenvalues）。
    # 只改 A 的输入；状态、积分、读出、B、F 都不动，命题 1、2 的前提和证明不变。只接 complement="shared"
    cutoff_taper: float = 0.0
    # CNORM 开关三：补空间 A_perp 读的特征值。"mean"（默认，现模型）= 被截掉的特征值的均值；"unit" = 常数 1（与网格无关，
    # 模块说明）。只换 prepare_context 里喂给 A_perp（和截断处收拢的目标值）的 lambda_perp，只接 complement="shared"
    complement_eigenvalue: str = "mean"
    # LF（整体流结构，模块说明）："off"（默认，现结构）；"on"：B 读当前状态 Y_t、逐 token 残差不读 X_0；"drive"：再加模态动作驱动
    # Ψβ(λ)a。只接 bounded_expansion="position"
    lifted_flow: str = "off"
    # TRN（动作搬运，模块说明）："off"（默认）；"periodic"/"zero"：可移动通道按 v = G a 整幅搬运，边界周期或补零。只接 LF
    action_transport: str = "off"
    # CTX（scene_context.py 模块说明）："off"（默认）；"on"：𝒜 的 ω、γ 读上下文推断的 ξ 和/或绝对时间（经条件网络的 g 入口），
    # B(Y_t)a 乘 s_B ∈ (0,2)（B 两层上限各除以 √2，预算不变），模态驱动 β(λ)a 乘 s_G。只接 lifted_flow 打开
    scene_modulation: str = "off"

    def __post_init__(self) -> None:
        """分配参数前验证严格整数/正有限实数，拒绝bool与未登记宽度。"""
        if self.forcing_space not in ("modal", "token"):
            raise ValueError("forcing_space must be 'modal' or 'token'")
        if type(self.complement) is not str or self.complement not in ("none", "shared"):
            raise ValueError("complement must be 'none' or 'shared'")
        if type(self.cutoff_taper) is float and not math.isfinite(self.cutoff_taper):   # ACTS1-fix3
            raise ValueError("cutoff_taper is nonfinite")
        if type(self.cutoff_taper) is not float or not 0 <= self.cutoff_taper < 1:
            raise ValueError("cutoff_taper must be a float in [0, 1) (0 turns it off)")
        if self.cutoff_taper > 0 and self.complement != "shared":
            raise ValueError("cutoff_taper needs complement 'shared' (it pulls the modes near the cutoff onto A(lambda_perp))")
        if type(self.complement_eigenvalue) is not str or self.complement_eigenvalue not in COMPLEMENT_EIGENVALUES:
            raise ValueError(f"complement_eigenvalue must be one of {COMPLEMENT_EIGENVALUES}")
        if self.complement_eigenvalue != "mean" and self.complement != "shared":
            raise ValueError("complement_eigenvalue 'unit' needs complement 'shared' (it sets the eigenvalue of A_perp)")
        if type(self.lifted_flow) is not str or self.lifted_flow not in LIFTED_FLOWS:
            raise ValueError(f"lifted_flow must be one of {LIFTED_FLOWS}")
        if type(self.scene_modulation) is not str or self.scene_modulation not in SCENE_MODULATIONS:
            raise ValueError(f"scene_modulation must be one of {SCENE_MODULATIONS}")
        if self.scene_modulation != "off" and self.lifted_flow == "off":
            raise ValueError("scene_modulation needs the lifted flow (the scene vector is carried with the operator)")
        if self.lifted_flow != "off" and self.bounded_expansion != "position":
            raise ValueError("lifted_flow needs bounded_expansion 'position' (the content scores read the segment start X_0)")
        if type(self.action_transport) is not str or self.action_transport not in ACTION_TRANSPORTS:
            raise ValueError(f"action_transport must be one of {ACTION_TRANSPORTS}")
        if self.action_transport != "off" and self.lifted_flow == "off":
            raise ValueError("action_transport needs the lifted flow (lifted_flow 'on' or 'drive'): the split step reads only "
                             "the current state and the carried operator")
        if self.complement == "shared" and self.forcing_space != "token":
            raise ValueError("complement 'shared' requires forcing_space 'token' (the complement field lives in token space)")
        if type(self.bounded_expansion) is not str or self.bounded_expansion not in BOUNDED_EXPANSIONS:
            raise ValueError(f"bounded_expansion must be one of {BOUNDED_EXPANSIONS}")
        for name in BOUNDED_EXPANSION_NUMBERS:
            value = getattr(self, name)
            if type(value) is float and not math.isfinite(value):   # ACTS1-fix3
                raise ValueError(f"{name} is nonfinite")
            if type(value) is not float or value < 0:
                raise ValueError(f"{name} must be a non-negative float")
        if self.bounded_expansion == "off":
            if any(getattr(self, name) != BOUNDED_EXPANSION_DEFAULTS[name] for name in BOUNDED_EXPANSION_NUMBERS):
                raise ValueError("the bounded-expansion parameters must keep their defaults when bounded_expansion is 'off'")
        else:
            if self.forcing_space != "token" or self.complement != "shared":
                raise ValueError("bounded_expansion needs forcing_space 'token' and complement 'shared'")
            if self.action_norm_bound <= 0:
                raise ValueError("bounded_expansion needs action_norm_bound > 0 (the Euclidean bound of the model-side actions)")
        for name in ("action_dim", "top_r"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        widths = tuple((name, getattr(self, name)) for name in WIDTH_FIELDS)
        if any(type(value) is not int or value <= 0 for _, value in widths):
            raise ValueError(f"the widths {WIDTH_FIELDS} must be positive integers")
        if widths != tuple(FIRST_ROUND_WIDTHS.items()):
            # SCALE：规模档位（runtime.scale）可以放宽这六个宽度，只接 token 模式（modal 原式的形状仍写死第一轮的宽度）；
            # 状态按 (0,1)…(d−2,d−1) 两两成阻尼旋转块，d 必须是偶数。第一轮宽度下这里不走，和以前逐位相同
            if self.forcing_space != "token":
                raise ValueError("widths other than the first-round widths need forcing_space 'token'")
            if self.dynamic_dim not in (64, 128, 256):
                # 和 model.DYNAMIC_DIMS 相同（测试核对）；状态两两成阻尼旋转块，所以都是偶数
                raise ValueError("dynamic_dim must be one of the registered widths (64, 128, 256)")
        for name in ("initial_damping", "head_weight_std"):
            value = getattr(self, name)
            try:
                valid = not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value) and value > 0
            except OverflowError:
                valid = False
            if not valid:                                         # ACTS1-fix3: say nonfinite only for a non-finite value
                raise ValueError(f"{name} is nonfinite" if _nonfinite_real(value) else f"{name} must be a positive real number")


@dataclass(frozen=True)
class IntegratorConfig:
    """固定 exponential_euler 配置，不保存计算图。

    phi1_threshold/order=1e-4/6，max_step=.25 内部周期，endpoint_rtol=1e-12
    无量纲。单步 delta 由调用者显式给定，分段调度负责 max_step 截断。
    """

    method: Literal["exponential_euler"]
    max_step: float
    endpoint_rtol: float
    phi1_threshold: float
    phi1_order: int

    def __post_init__(self) -> None:
        """拒绝bool、非有限时间参数及未登记的phi1阈值/阶数，不静默修补。"""
        if not isinstance(self.method, str) or self.method != "exponential_euler":
            raise ValueError("method must be exponential_euler")
        for name in ("max_step", "endpoint_rtol", "phi1_threshold"):
            value = getattr(self, name)
            try:
                valid = not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value) and value > 0
            except OverflowError:
                valid = False
            if not valid:                                         # ACTS1-fix3: say nonfinite only for a non-finite value
                raise ValueError(f"{name} is nonfinite" if _nonfinite_real(value) else f"{name} must be a positive real number")
        if self.phi1_threshold != 1e-4:
            raise ValueError("phi1_threshold must be the fixed first-round value 1e-4")
        if type(self.phi1_order) is not int or self.phi1_order != 6:
            raise ValueError("phi1_order must be the fixed first-round integer 6")


def _validate_model_tensor(value: Tensor, layer: nn.Linear, name: str) -> None:
    """只核对公共张量边界；不搬设备、不转精度、不改输入或允许的梯度。"""
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.is_nested or value.layout != torch.strided or value.is_meta or layer.weight.is_meta or layer.bias.is_meta:
        raise ValueError(f"{name} and condition parameters must use a real dense device, not meta")
    if value.dtype != torch.float32 or layer.weight.dtype != torch.float32 or layer.bias.dtype != torch.float32:
        raise ValueError(f"{name} and condition parameters must be float32")
    if value.device != layer.weight.device or value.device != layer.bias.device:
        raise ValueError(f"{name} and condition parameters must share a device")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values")


@dataclass(frozen=True)
class _FreeCoefficients:
    """自由块系数：raw_gamma/gamma/omega [B,K,32]，A [B,K,32,2,2]。

    同模型有限 float32；gamma/omega/A 单位为内部周期^-1。通道对
    (2r,2r+1) 属同一模态。保留 g/干路/双头梯度，lambda 为无梯度常量。
    """

    raw_gamma: Tensor
    gamma: Tensor
    omega: Tensor
    a_blocks: Tensor


@dataclass(frozen=True)
class ConditionedCoefficients:
    """同次共享 H 产生 A/B，冻结字段不冻结张量梯度。

    raw_gamma/gamma/omega [B,K,32]，A [B,K,32,2,2]，B [B,K,64,m]，
    均为模型有限 float32。A 单位周期^-1，B 列单位为系数/周期/相应动作单位。
    保留 g/H/三头梯度，lambda 无梯度，不跨查询缓存。
    """

    raw_gamma: Tensor
    gamma: Tensor
    omega: Tensor
    a_blocks: Tensor
    b_matrix: Tensor | None   # token 模式为 None（动作驱动改在 token 空间）


@dataclass(frozen=True)
class ContentTerms:
    """当前内容项：q/key [B,K,32]、value [B,K,64]、scores [B,K,K]。

    同设备有限 float32；q/key/scores 无量纲，value 单位系数/周期。
    保留当前 C 和投影权重梯度，未作稀疏聚合。
    """

    query: Tensor
    key: Tensor
    value: Tensor
    scores: Tensor


@dataclass(frozen=True)
class SpatialDescriptors:
    """固定空间描述：moments [B,K,5]、overlap [B,K,K]、pair_features [B,K,K,16]。

    同模型 float32、无量纲、无梯度。五矩为 Psi² 加权 [x,y,x²,y²,xy]；
    重叠为绝对值乘积之和，不是退化为单位阵的正交内积。张量只读。
    """

    moments: Tensor
    overlap: Tensor
    pair_features: Tensor


@dataclass(frozen=True)
class SparseAttentionResult:
    """稀疏索引/分数/权重 [B,K,r_eff] 与 aggregate [B,K,64]。

    索引为同设备无梯度 int64；其余为有限 float32。分数/权重无量纲，
    aggregate 单位系数/周期。索引离散，仅选中分数和值保留梯度。
    """

    neighbor_index: Tensor
    selected_scores: Tensor
    weights: Tensor
    aggregate: Tensor


@dataclass(frozen=True)
class BoundedWeights:
    """BE：一次查询里实际用的上限后矩阵（保留到参数的梯度）和三个标量。

    value [64,64]、residual_y [64,64]、residual_x [64,64]、residual_out [64,64]、b_first [64,64]、b_second [64m,64]；
    content 时 query/key [32,128]，position 时为 None。gamma0、theta 是 0 维 float32 张量（带梯度），beta 只在 content 时有；
    sigma [n]、cap [n] 是上限前的精确最大奇异值和上限（CPU float64 无梯度，顺序同 BOUNDED_MAPS（+ BOUNDED_CONTENT_MAPS））。
    """

    value: Tensor
    residual_y: Tensor
    residual_x: Tensor
    residual_out: Tensor
    b_first: Tensor
    b_second: Tensor
    query: Tensor | None
    key: Tensor | None
    gamma0: Tensor
    theta: Tensor
    beta: Tensor | None
    sigma: Tensor
    cap: Tensor


@dataclass(frozen=True)
class BoundedRouting:
    """BE：一次 F 的连接：neighbor_index [B,N,r]、行随机权重 weights [B,N,r]、列和 column [B,N]、列归一后的 used [B,N,r]。"""

    neighbor_index: Tensor
    weights: Tensor
    column: Tensor
    used: Tensor


# SiLU 导数的上界（x·sigmoid(x) 的导数最大值 1.0998…）：BE 残差第二层的上限 1/1.1 和诊断里的 Lipschitz 上界用它
SILU_LIPSCHITZ = 1.1

# BE：限放大结构（模块说明）。取值、四个数的默认值、固定上限
BOUNDED_EXPANSIONS = ("off", "position", "content")
# CNORM 开关三：补空间特征值的两种取法（DynamicsConfig.complement_eigenvalue；runtime.checks.COMPLEMENT_EIGENVALUES 同一组）
COMPLEMENT_EIGENVALUES = ("mean", "unit")
BOUNDED_EXPANSION_DEFAULTS = dict(expansion_budget=0.4, action_path_budget=0.05, action_norm_bound=0.0, beta_max=2.0)


def taper_cutoff_eigenvalues(eigenvalues: Tensor, cutoff: Tensor, perp: Tensor, delta_rel: float) -> Tensor:
    """METHOD 开关四：截断处平滑收拢。eigenvalues [B,K]、cutoff = λ_{K+1} [B]、perp = λ_⊥ [B]，同设备 float32 无梯度。

    λ̃_k = λ_k + s_k(λ_⊥ − λ_k)，s_k = clamp(1 − (λ_c − λ_k)/δ, 0, 1)，δ = δ_rel·λ_c。用 lerp 写：s = 0 时恰好是 λ_k，
    s = 1 时恰好是 λ_⊥（两端都逐位精确）；离截断处超过 δ 的模态不变。λ_k = λ_c（截断处恰好重根）时 s = 1，这个模态用的 A
    就是补空间的 A(λ_⊥)，自由算子不依赖重根里选哪个方向放进第 K 槽。δ_rel > 0；λ_c > 0（K < N 时归一化拉普拉斯的 λ_{K+1}）。
    """
    if not 0 < delta_rel < 1:
        raise ValueError("delta_rel must be in (0, 1)")
    if eigenvalues.ndim != 2 or cutoff.shape != eigenvalues.shape[:1] or perp.shape != eigenvalues.shape[:1]:
        raise ValueError("eigenvalues must be [B,K] with cutoff and lambda_perp [B]")
    if not bool((cutoff > 0).all()):
        raise ValueError("the first truncated eigenvalue lambda_{K+1} must be positive")
    lam_c = cutoff.unsqueeze(1)
    weight = (1-(lam_c-eigenvalues)/(delta_rel*lam_c)).clamp(0, 1)
    return torch.lerp(eigenvalues, perp.unsqueeze(1).expand_as(eigenvalues), weight).detach()
BOUNDED_EXPANSION_NUMBERS = tuple(BOUNDED_EXPANSION_DEFAULTS)
BE_VALUE_CAP = 1.0                      # ‖V̄‖₂
BE_RESIDUAL_Y_CAP = 0.7                 # 残差网络第一层读 Y 的 d 列（第一轮 64）
BE_RESIDUAL_X_CAP = 0.3                 # 残差网络第一层读 X 的 d 列（第一轮 64）
BE_RESIDUAL_OUT_CAP = 1/SILU_LIPSCHITZ  # 残差网络第二层；1.1·(1/1.1)·(0.7 + 0.3) = 1
# LF（整体流结构，模块说明）：残差网络不读 X_0，原来给 W̄_x 的 0.3 还给 W̄_y：1.1·(1/1.1)·1.0 = 1，常数不变
LF_RESIDUAL_Y_CAP = 1.0
# LF：DynamicsConfig.lifted_flow 的取值。"off"（默认）= 现结构；"on" = 整体流结构；"drive" = 整体流结构加模态动作驱动 Ψβ(λ)a
LIFTED_FLOWS = ("off", "on", "drive")
# TRN：DynamicsConfig.action_transport 的取值。"off"（默认）= 不搬运；"periodic"/"zero" = 动作搬运，边界周期或补零（模块说明）
ACTION_TRANSPORTS = ("off", "periodic", "zero")


def transport_channels(dynamic_dim: int) -> int:
    """TRN：可移动通道数 r = d/4（d = 64、128、256 时 16、32、64，都是偶数，整对阻尼旋转块）。"""
    return dynamic_dim//4


def spectral_wavenumbers(n: int, *, device, dtype, nyquist: bool = False) -> Tensor:
    """TRN：长度 n 的周期网格（格距 1）上谱导数的波数 2π·fftfreq(n)。偶数 n 的 Nyquist 频率默认取 0（D 实反对称，
    periodic 用）；nyquist=True 时保留 fftfreq 的 −π（zero 用：取实部后整格位移恰好是 roll）。"""
    k = torch.fft.fftfreq(n, d=1., device=device, dtype=dtype)*(2*math.pi)
    if n % 2 == 0 and not nyquist:
        k[n//2] = 0.
    return k


def _phase_shift(field: Tensor, shift_x: Tensor, shift_y: Tensor, nyquist: bool) -> Tensor:
    """TRN：field [B,H,W,r] 在 H×W 周期网格上乘相位 e^{−i(k_y s_y + k_x s_x)} 后取实部。"""
    height, width = field.shape[1:3]
    ky = spectral_wavenumbers(height, device=field.device, dtype=field.dtype, nyquist=nyquist)
    kx = spectral_wavenumbers(width, device=field.device, dtype=field.dtype, nyquist=nyquist)
    angle = -(ky[None, :, None]*shift_y[:, None, None]+kx[None, None, :]*shift_x[:, None, None])     # [B,H,W]
    phase = torch.polar(torch.ones_like(angle), angle).unsqueeze(-1)
    return torch.fft.ifft2(torch.fft.fft2(field, dim=(1, 2))*phase, dim=(1, 2)).real


def fourier_shift(field: Tensor, shift_x: Tensor, shift_y: Tensor, boundary: str) -> Tensor:
    """TRN：e^{hS} 作用在 field [B,H,W,r] 上：out(r,c) = field(r − shift_y, c − shift_x)，shift_* [B] 以格为单位（可以不是整数）。
    periodic：H×W 上的傅里叶相移（Nyquist 不动），正交、成半群。
    zero（TRN1 F1 改）：补零到 2H×2W，保留 Nyquist 相移后取实部、裁回 H×W；|shift_x| ≥ W 或 |shift_y| ≥ H 的样本整幅置 0。
    整格位移恰好是吸收式补零平移（出界丢掉、进来是 0，不回流），范数 ≤ 1（酉变换的实部再裁剪、乘 0/1），不成半群；
    亚格位移是带限插值，振铃尾巴在 2H×2W 上周期，会有少量绕回。保留对 shift 的梯度。"""
    if boundary == "zero":
        height, width = field.shape[1:3]
        padded = functional.pad(field, (0, 0, 0, width, 0, height))
        moved = _phase_shift(padded, shift_x, shift_y, nyquist=True)[:, :height, :width]
        inside = (shift_x.abs() < width) & (shift_y.abs() < height)
        return moved*inside.to(dtype=moved.dtype)[:, None, None, None]
    if boundary != "periodic":
        raise ValueError("boundary must be 'periodic' or 'zero'")
    return _phase_shift(field, shift_x, shift_y, nyquist=False)
# CTX：DynamicsConfig.scene_modulation 的取值；打开时 B 网络两层的上限各乘 1/√2（s_B < 2，2·(1/√2)² = 1，BE 预算不变）
SCENE_MODULATIONS = ("off", "on")
SCENE_B_SCALE_MAX = 2.0
SCENE_B_CAP_FACTOR = 1/math.sqrt(SCENE_B_SCALE_MAX)
BE_CONTENT_CAP = 1.0                    # content：‖Q̄‖₂、‖K̄‖₂
BE_GAMMA0_INITIAL = 0.02                # γ₀ 的初值（周期^-1）
BE_CONTENT_FLOOR = 0.25                 # content：û 的分母下限 0.25·√2·ρ̄
BE_TINY = 1e-30                         # 平方和的绝对下限（全零输入时前向、反向都有限，û = 0）
# 被限的映射（日志、诊断用），顺序固定；content 另加 token_q、token_k
BOUNDED_MAPS = ("token_v", "token_residual_net.0[:, :64]", "token_residual_net.0[:, 64:128]", "token_residual_net.2",
                "token_b_net.0", "token_b_net.2")
BOUNDED_CONTENT_MAPS = ("token_q", "token_k")
# LF：被限的映射（残差网络第一层只剩读 Y 的 d 列和动作列，没有读 X 的那一块）
LIFTED_BOUNDED_MAPS = ("token_v", "token_residual_net.0[:, :64]", "token_residual_net.2", "token_b_net.0", "token_b_net.2")


def bounded_map_names(dynamic_dim: int, lifted: bool = False) -> tuple:
    """SCALE：BOUNDED_MAPS 按实际潜在宽写列范围（d = 64 时逐字等于 BOUNDED_MAPS，第一轮记录不变）。
    LF：lifted=True 时是 LIFTED_BOUNDED_MAPS 的写法（d = 64 时逐字等于它）。"""
    d = dynamic_dim
    if lifted:
        return ("token_v", f"token_residual_net.0[:, :{d}]", "token_residual_net.2", "token_b_net.0", "token_b_net.2")
    return ("token_v", f"token_residual_net.0[:, :{d}]", f"token_residual_net.0[:, {d}:{2*d}]", "token_residual_net.2",
            "token_b_net.0", "token_b_net.2")


@dataclass(frozen=True)
class DynamicsContext:
    """一次完整查询固定的起点上下文，不跨优化步缓存。

    lambda [B,K]、Psi [B,N,K] 与 coords [N,2] 为模型 float32 无梯度常量；
    coords 由 CPU float64 网格在 prepare_context 唯一转换。pooled=g [B,64]，
    同次 A/B 与谱/空间偏置 [B,K,K] 保留图。新起点/网格/优化步须重建；张量只读。
    """

    eigenvalues: Tensor
    basis: Tensor
    coords: Tensor
    pooled: Tensor
    coefficients: ConditionedCoefficients
    spectral_bias: Tensor | None
    spatial_bias: Tensor | None
    # 仅 forcing_space="token"：起点 token 特征 X_t [B,N,64]、动作驱动场 B(X_t) [B,N,64,m]、
    # 相对位置偏置 [N,N]（只依赖网格）。modal 模式均为 None，上面两项模态偏置在 token 模式为 None。
    token_x: Tensor | None = None
    b_field: Tensor | None = None
    token_bias: Tensor | None = None
    # 仅 complement="shared"：lambda_perp [B]，模型 float32 无梯度。有它时积分状态是 [B,K+N,64]（C 行后接 R 行），
    # coefficients 的 gamma/omega/A 也是 K+N 行（后 N 行是 A(lambda_perp,g) 的广播）
    complement_eigenvalue: Tensor | None = None
    # 仅 bounded_expansion 打开：这次查询用的上限后矩阵和 γ₀、θ、β（见 BoundedWeights）；默认 None
    bounded: BoundedWeights | None = None
    # 仅 lifted_flow="drive"：模态动作驱动 β(λ_k) [B,K,d,m]（只读携带的本征值，带到参数的梯度）；默认 None
    modal_drive: Tensor | None = None
    # 仅 scene_modulation="on"（CTX）：调制日程（scene_context.SceneSchedule：ξ、起点绝对时间、调制模块）、这次上下文用的调制量
    # （SceneTerms：g、s_G、s_B；时间开着时是积分子步起点那一刻的值）和喂给 A 的特征值（重算 A 用，[B,K]）；默认 None
    scene: object | None = None
    scene_terms: object | None = None
    condition_eigenvalues: Tensor | None = None


@dataclass(frozen=True)
class NonlinearResult:
    """同次完整交互诊断：content、三项总分、稀疏注意力与动作残差。

    scores 为无量纲 float32 [B,K,K]；action_residual/nonlinear 为
    [B,K,64] 系数/周期，nonlinear=aggregate+M_a(C,a)。保留 C/a/参数梯度。
    """

    content: ContentTerms
    spectral_scores: Tensor
    spatial_scores: Tensor
    total_scores: Tensor
    attention: SparseAttentionResult
    action_residual: Tensor
    nonlinear: Tensor


@dataclass(frozen=True)
class RHSResult:
    """式8：free=Ac、action_linear=Ba、interaction=N，derivative 为三项和。

    各项同模型有限 float32 [B,K,64]，单位系数/周期，保留同次计算图。
    只用当前 C、已知动作及固定起点上下文；不乘时长或加 C。
    """

    free: Tensor
    action_linear: Tensor
    interaction: NonlinearResult
    derivative: Tensor


@dataclass(frozen=True)
class IntegrationCoefficients:
    """E=exp(A delta)、H=积分 exp(A s)ds，形状 [B,K,32,2,2]。

    E 无量纲，H 单位周期；同率 dtype/device，模型 float32，CPU float64
    可作解析诊断。由正 delta 生成，保留 gamma/omega 梯度。
    """

    exponential: Tensor
    forcing_integral: Tensor


@dataclass(frozen=True)
class StepResult:
    """更新后 C [B,K,64]、同次左端 rhs 与 E/H，全部保留计算图。

    C 为模型 float32 无量纲状态；rhs 单位系数/周期，不额外重跑诊断或缓存。
    """

    coefficients: Tensor
    rhs: RHSResult
    propagator: IntegrationCoefficients


@dataclass(frozen=True)
class IntegrationStep:
    """一次实际积分步的快照，仅 collect_trace 时保留。

    batch_index/segment_index 为 CPU int64 [B_active]，start_time/delta
    为 CPU float64 同形状周期；before 为模型 float32 [B_active,K,64]，
    result 为同次 StepResult。保留图并按实际顺序记录，使用后释放。
    TRN（TRN1 F3）：ee_before 是 result.rhs、result.propagator 实际所在的指数欧拉起点；搬运关闭时就是 before 本身
    （同一个张量），开启时是 T_{Δ/2}(before)。重算 rhs 的诊断要用 ee_before。
    """

    batch_index: Tensor
    start_time: Tensor
    delta: Tensor
    segment_index: Tensor
    before: Tensor
    ee_before: Tensor
    result: StepResult


@dataclass(frozen=True)
class IntegrationResult:
    """分段终点 final [B,K,64] 保留图，n_steps 为 CPU int64 [B]。

    计数仅含真实正步；零查询保持 initial。steps 仅 collect_trace=True
    时含实际快照，不代表完整 raw Phi 的零时长恒等。
    """

    final: Tensor
    n_steps: Tensor
    steps: tuple[IntegrationStep, ...]
    # B1：给了响应态初值时的终点响应态（和 final 同形状、保留图）；不给时 None（模块说明）。和其余字段一样不设默认值（D11 契约）
    response: Tensor | None


class _BoundedExpansionParameters(nn.Module):
    """BE：三个全局标量参数 gamma0_raw（softplus 后为 γ₀，初值 0.02）、mix_raw（sigmoid 后为 θ，初值 0.5）、content 时
    beta_raw（β = beta_max·sigmoid(beta_raw)，初值 beta_max/2）。常数初始化，不消耗随机数。"""

    def __init__(self, content: bool) -> None:
        super().__init__()
        self.gamma0_raw = nn.Parameter(torch.tensor(math.log(math.expm1(BE_GAMMA0_INITIAL)), dtype=torch.float32))
        self.mix_raw = nn.Parameter(torch.tensor(0., dtype=torch.float32))
        if content:
            self.beta_raw = nn.Parameter(torch.tensor(0., dtype=torch.float32))
        else:
            self.register_parameter("beta_raw", None)


class _TransportParameters(nn.Module):
    """TRN：搬运增益 gain = G [2,m]（模块说明），零初始化，不消耗随机数。"""

    def __init__(self, action_dim: int) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.zeros((2, action_dim), device="cpu", dtype=torch.float32))


class ModalDynamics(nn.Module):
    """跨样本、网格和模态数共享 A/B、内容、谱/空间偏置与动作残差网络。

    g=pool_context(X)，H 为 [lambda,g] 条件特征。完整 Phi 重建起点量；
    同次积分保持 g/A/B/偏置且不 detach，动作切换不重置 C 或重算 g。
    计算图不存成员；新起点、网格或优化步必须重新准备上下文。
    """

    def __init__(self, config: DynamicsConfig) -> None:
        """按固定注册顺序初始化，保留随机数消耗顺序。

        显式 CPU float32；隐藏层 Xavier uniform(gain=1)、偏置 0，输出头
        Normal(0,head_weight_std)。raw_gamma 偏置以 d+log(-expm1(-d)) 实现
        稳定逆 softplus，omega 偏置 0；非零头权重允许率随条件变化。
        B 按 c*m+d 排列；q/key 宽32、value 宽64，谱 MLP 3→32→1、
        空间 MLP 16→32→1、M_a (64+m)→64→64，隐藏 SiLU。
        M_a 无输出激活或零动作门控；有限正 float32 无法表示的初始化量直接拒绝。
        仅消费调用者 torch RNG，不重设种子、默认精度/设备或既有参数。
        """
        super().__init__()
        if not isinstance(config, DynamicsConfig):
            raise TypeError("config must be a DynamicsConfig")
        self.config = config
        self.condition_trunk = nn.Sequential(
            nn.Linear(config.dynamic_dim+1, config.condition_width, bias=True,
                      device="cpu", dtype=torch.float32),
            nn.SiLU(),
        )
        nn.init.xavier_uniform_(self.condition_trunk[0].weight, gain=1.)
        nn.init.zeros_(self.condition_trunk[0].bias)
        for name in ("initial_damping", "head_weight_std"):
            value = torch.tensor(float(getattr(config, name)), device="cpu", dtype=torch.float32)
            if not torch.isfinite(value):                         # ACTS1-fix3
                raise ValueError(f"{name} is nonfinite as float32 for initialization")
            if value <= 0:
                raise ValueError(f"{name} must be representable as positive float32 for initialization")
        self.gamma_head = nn.Linear(config.condition_width, config.dynamic_dim//2, bias=True, device="cpu", dtype=torch.float32)
        self.omega_head = nn.Linear(config.condition_width, config.dynamic_dim//2, bias=True, device="cpu", dtype=torch.float32)
        nn.init.normal_(self.gamma_head.weight, mean=0., std=config.head_weight_std)
        nn.init.normal_(self.omega_head.weight, mean=0., std=config.head_weight_std)
        damping = float(config.initial_damping)
        nn.init.constant_(self.gamma_head.bias, damping+math.log(-math.expm1(-damping)))
        nn.init.zeros_(self.omega_head.bias)
        if config.forcing_space == "token":
            self._init_token_modules(config)
            if config.bounded_expansion != "off":
                # BE：三个全局标量放在最后注册的子模块里（不消耗随机数；关时不建，state_dict 的键和以前相同）
                self.be = _BoundedExpansionParameters(config.bounded_expansion == "content")
            if config.lifted_flow == "drive":
                # LF：模态动作驱动 β(λ)：1 → spectral_bias_width → d·m，隐藏层 Xavier、输出层零初始化（初始时这一项恰为 0，
                # 和 lifted_flow="on" 的前向相同）。建在最后（be 之后），前面各参数的注册顺序不变
                width, d, m = config.spectral_bias_width, config.dynamic_dim, config.action_dim
                self.modal_drive_net = nn.Sequential(nn.Linear(1, width, bias=True, device="cpu", dtype=torch.float32), nn.SiLU(),
                                                     nn.Linear(width, d*m, bias=True, device="cpu", dtype=torch.float32))
                nn.init.xavier_uniform_(self.modal_drive_net[0].weight, gain=1.)
                nn.init.zeros_(self.modal_drive_net[0].bias)
                nn.init.zeros_(self.modal_drive_net[2].weight)
                nn.init.zeros_(self.modal_drive_net[2].bias)
            if config.action_transport != "off":
                # TRN：搬运增益 G [2,m]，零初始化（初始时速度恒为 0），不消耗随机数；建在最后，前面各参数的注册顺序不变
                # （放在子模块里：模块自己的参数在 named_parameters 里排在子模块前面，子模块才能排在最后）
                self.transport = _TransportParameters(config.action_dim)
            if not all(torch.isfinite(parameter).all() for parameter in self.parameters()):
                raise ValueError("initialized condition parameters must be finite float32")
            return
        self.b_head = nn.Linear(64, 64*config.action_dim, bias=True, device="cpu", dtype=torch.float32)
        nn.init.normal_(self.b_head.weight, mean=0., std=config.head_weight_std)
        nn.init.zeros_(self.b_head.bias)
        self.q_proj = nn.Linear(64, 32, bias=False, device="cpu", dtype=torch.float32)
        self.k_proj = nn.Linear(64, 32, bias=False, device="cpu", dtype=torch.float32)
        self.v_proj = nn.Linear(64, 64, bias=False, device="cpu", dtype=torch.float32)
        for layer in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_uniform_(layer.weight, gain=1.)
        self.spectral_bias_net = nn.Sequential(
            nn.Linear(3, config.spectral_bias_width, bias=True, device="cpu", dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(config.spectral_bias_width, 1, bias=True, device="cpu", dtype=torch.float32),
        )
        nn.init.xavier_uniform_(self.spectral_bias_net[0].weight, gain=1.)
        nn.init.zeros_(self.spectral_bias_net[0].bias)
        nn.init.normal_(self.spectral_bias_net[2].weight, mean=0., std=config.head_weight_std)
        nn.init.zeros_(self.spectral_bias_net[2].bias)
        self.spatial_bias_net = nn.Sequential(
            nn.Linear(16, config.spatial_bias_width, bias=True, device="cpu", dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(config.spatial_bias_width, 1, bias=True, device="cpu", dtype=torch.float32),
        )
        nn.init.xavier_uniform_(self.spatial_bias_net[0].weight, gain=1.)
        nn.init.zeros_(self.spatial_bias_net[0].bias)
        nn.init.normal_(self.spatial_bias_net[2].weight, mean=0., std=config.head_weight_std)
        nn.init.zeros_(self.spatial_bias_net[2].bias)
        self.action_residual_net = nn.Sequential(
            nn.Linear(64+config.action_dim, config.action_hidden_width, bias=True, device="cpu", dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(config.action_hidden_width, 64, bias=True, device="cpu", dtype=torch.float32),
        )
        nn.init.xavier_uniform_(self.action_residual_net[0].weight, gain=1.)
        nn.init.zeros_(self.action_residual_net[0].bias)
        nn.init.normal_(self.action_residual_net[2].weight, mean=0., std=config.head_weight_std)
        nn.init.zeros_(self.action_residual_net[2].bias)
        if not all(torch.isfinite(parameter).all() for parameter in self.parameters()):
            raise ValueError("initialized condition parameters must be finite float32")

    def _init_token_modules(self, config: DynamicsConfig) -> None:
        """token 模式的新分支（在 A 头之后注册）：B 场、注意力 q/k/v、相对位置偏置、逐 token 残差。

        B(X_i)=W2 SiLU(W1 X_i) 还原为 [64,m]，对动作线性；q/k 读 [Y_i,X_i] (128→32)，v 读 Y_i (64→64)；
        相对位置偏置 5→32→1 读 [dx,dy,|dx|,|dy|,dist]（[0,1] 坐标，跨分辨率同义）；残差 (128+m)→64→64。
        输出头 Normal(0,head_weight_std)，隐藏层 Xavier、偏置 0，与 modal 分支同一初始化规则。
        """
        m, std, d = config.action_dim, config.head_weight_std, config.dynamic_dim
        def mlp(n_in, hidden, n_out):
            net = nn.Sequential(nn.Linear(n_in, hidden, bias=True, device="cpu", dtype=torch.float32), nn.SiLU(),
                                nn.Linear(hidden, n_out, bias=True, device="cpu", dtype=torch.float32))
            nn.init.xavier_uniform_(net[0].weight, gain=1.); nn.init.zeros_(net[0].bias)
            nn.init.normal_(net[2].weight, mean=0., std=std); nn.init.zeros_(net[2].bias)
            return net
        self.token_b_net = mlp(d, config.action_hidden_width, d*m)
        self.token_q = nn.Linear(2*d, config.query_dim, bias=False, device="cpu", dtype=torch.float32)
        self.token_k = nn.Linear(2*d, config.query_dim, bias=False, device="cpu", dtype=torch.float32)
        self.token_v = nn.Linear(d, d, bias=False, device="cpu", dtype=torch.float32)
        for layer in (self.token_q, self.token_k, self.token_v):
            nn.init.xavier_uniform_(layer.weight, gain=1.)
        self.token_bias_net = mlp(5, config.spatial_bias_width, 1)
        # LF：逐 token 残差不读 X_0，第一层输入是 [Y, a]（d + m 列）；关时 [Y, X, a]（2d + m 列），和以前逐位相同
        self.token_residual_net = mlp((d if config.lifted_flow != "off" else 2*d)+m, config.action_hidden_width, d)

    @property
    def token_mode(self) -> bool:
        return self.config.forcing_space == "token"

    def _validate_context(self, context: DynamicsContext) -> None:
        """核固定上下文及嵌套 A/B 合同，不重算网络或强迫输出带梯度。"""
        if not isinstance(context, DynamicsContext):
            raise TypeError("context must be DynamicsContext")
        if not isinstance(context.coefficients, ConditionedCoefficients):
            raise TypeError("context coefficients must be ConditionedCoefficients")
        if self.token_mode:
            return self._validate_token_context(context)
        for name in ("eigenvalues", "basis", "coords", "pooled", "spectral_bias", "spatial_bias"):
            _validate_model_tensor(getattr(context, name), self.condition_trunk[0], name)
        for name in ("eigenvalues", "basis", "coords"):
            if getattr(context, name).requires_grad:
                raise ValueError(f"{name} must be constant without gradients")
        eigenvalues, basis = context.eigenvalues, context.basis
        if eigenvalues.ndim != 2 or eigenvalues.shape[0] < 1 or eigenvalues.shape[1] < 1:
            raise ValueError("context eigenvalues must have shape [positive B, positive K]")
        batch, modes = eigenvalues.shape
        if basis.ndim != 3 or basis.shape[0] != batch or basis.shape[2] != modes or basis.shape[1] < modes:
            raise ValueError("context basis must have matching shape [B, N >= K, K]")
        if context.coords.shape != (basis.shape[1], 2) or (context.coords < 0).any() or (context.coords > 1).any():
            raise ValueError("context coords must have matching shape [N,2] and values in [0,1]")
        if context.pooled.shape != (batch, 64):
            raise ValueError("context pooled must have matching shape [B,64]")
        if context.spectral_bias.shape != (batch, modes, modes) or context.spatial_bias.shape != (batch, modes, modes):
            raise ValueError("context biases must have matching shape [B,K,K]")
        shapes = (("raw_gamma", (batch, modes, 32)), ("gamma", (batch, modes, 32)),
                  ("omega", (batch, modes, 32)), ("a_blocks", (batch, modes, 32, 2, 2)),
                  ("b_matrix", (batch, modes, 64, self.config.action_dim)))
        for name, shape in shapes:
            value = getattr(context.coefficients, name)
            _validate_model_tensor(value, self.condition_trunk[0], f"context {name}")
            if value.shape != shape:
                raise ValueError(f"context {name} must have matching shape {shape}")

    def _validate_token_context(self, context: DynamicsContext) -> None:
        """token 模式上下文：谱常量无梯度，X_t/B 场/相对偏置形状匹配，A 系数形状匹配，无模态 B/偏置。
        LF：上下文里没有 X_t 和 B 场（两者都是 None：B 每步按当前状态重算，残差不读 X_t）；drive 时有 β(λ) [B,K,d,m]。"""
        lifted = self.lifted_mode
        for name in ("eigenvalues", "basis", "coords", "pooled", "token_bias")+(() if lifted else ("token_x", "b_field")):
            _validate_model_tensor(getattr(context, name), self.condition_trunk[0], name)
        if lifted and (context.token_x is not None or context.b_field is not None):
            raise ValueError("the lifted flow carries no segment-start X_t or B field in the context (B reads the current state)")
        if (self.config.lifted_flow == "drive") != (context.modal_drive is not None):
            raise ValueError("the context carries the modal drive beta(lambda) exactly when lifted_flow is 'drive'")
        for name in ("eigenvalues", "basis", "coords"):
            if getattr(context, name).requires_grad:
                raise ValueError(f"{name} must be constant without gradients")
        batch, modes = context.eigenvalues.shape
        tokens = context.basis.shape[1]
        if context.basis.shape != (batch, tokens, modes) or tokens < modes:
            raise ValueError("context basis must have matching shape [B, N >= K, K]")
        if self.complement_mode and tokens > modes:
            if context.complement_eigenvalue is None:
                raise ValueError("complement 'shared' needs lambda_perp in the context when K < N")
            _validate_model_tensor(context.complement_eigenvalue, self.condition_trunk[0], "complement_eigenvalue")
            if context.complement_eigenvalue.shape != (batch,) or context.complement_eigenvalue.requires_grad:
                raise ValueError("lambda_perp must be a constant [B] without gradients")
        elif self.complement_mode and context.complement_eigenvalue is not None:
            raise ValueError("complement 'shared' takes no lambda_perp when K = N (the complement is empty)")
        elif context.complement_eigenvalue is not None:
            raise ValueError("complement 'none' takes no lambda_perp")
        rows, d = self.state_rows(context), self.config.dynamic_dim
        if not lifted and (context.token_x.shape != (batch, tokens, d)
                           or context.b_field.shape != (batch, tokens, d, self.config.action_dim)):
            raise ValueError("token context X/B field must have shapes [B,N,d]/[B,N,d,m] (d = dynamic_dim)")
        if context.modal_drive is not None:
            _validate_model_tensor(context.modal_drive, self.condition_trunk[0], "modal_drive")
            if context.modal_drive.shape != (batch, modes, d, self.config.action_dim):
                raise ValueError("the modal drive beta(lambda) must have shape [B,K,d,m]")
        if context.token_bias.shape != (tokens, tokens) or context.coords.shape != (tokens, 2):
            raise ValueError("token bias/coords must have shapes [N,N]/[N,2]")
        if context.coefficients.b_matrix is not None or context.spectral_bias is not None or context.spatial_bias is not None:
            raise ValueError("token mode has no modal B matrix or modal attention biases")
        for name in ("raw_gamma", "gamma", "omega"):
            if getattr(context.coefficients, name).shape != (batch, rows, d//2):
                raise ValueError(f"context {name} must have shape [B,K,d/2] (K+N rows with the complement)")
        if self.bounded_mode != isinstance(context.bounded, BoundedWeights):
            raise ValueError("the context carries bounded-expansion weights exactly when bounded_expansion is on")
        scene_on = self.config.scene_modulation == "on"
        if scene_on != (context.scene is not None) or scene_on != (context.scene_terms is not None) or \
                scene_on != (context.condition_eigenvalues is not None):
            raise ValueError("the context carries the scene schedule, terms and fed eigenvalues exactly when scene_modulation is 'on'")
        if scene_on:
            terms = context.scene_terms
            # CTX1-fix1（Codex P3-6）：调制量和喂给 A 的特征值同精度、同设备、有限（inf 也过得了 ≥ 0 的检查）；起点时间 CPU float64 有限
            for name in ("g", "action_gain", "b_scale"):
                _validate_model_tensor(getattr(terms, name), self.condition_trunk[0], f"scene {name}")
            _validate_model_tensor(context.condition_eigenvalues, self.condition_trunk[0], "condition_eigenvalues")
            origin = context.scene.time_origin
            if (not isinstance(origin, Tensor) or origin.dtype != torch.float64 or origin.device.type != "cpu"
                    or not bool(torch.isfinite(origin).all())):
                raise ValueError("the scene time origin must be a finite CPU float64 tensor")
            if (terms.g.shape != (batch, d) or terms.action_gain.shape != (batch,) or terms.b_scale.shape != (batch,)
                    or context.scene.time_origin.shape != (batch,) or context.condition_eigenvalues.shape != (batch, modes)):
                raise ValueError("scene terms/schedule must match the context batch")
            if not bool(((terms.b_scale >= 0) & (terms.b_scale <= SCENE_B_SCALE_MAX)).all()) or not bool((terms.action_gain >= 0).all()):
                raise ValueError("s_B must lie in [0, 2] and s_G must be nonnegative")

    @property
    def bounded_mode(self) -> bool:
        """BE：限放大结构打开（position 或 content）。"""
        return self.config.bounded_expansion != "off"

    @property
    def lifted_mode(self) -> bool:
        """LF：整体流结构打开（on 或 drive）。"""
        return self.config.lifted_flow != "off"

    @property
    def transport_mode(self) -> bool:
        """TRN：动作搬运打开（periodic 或 zero）。"""
        return self.config.action_transport != "off"

    def transport_velocity(self, action: Tensor) -> Tensor:
        """TRN：v = G a [B,2]，单位“画面边长/周期”（列 0 沿 x、列 1 沿 y），和状态无关、对动作线性。"""
        return action@self.transport.gain.t()

    @staticmethod
    def transport_grid(coords: Tensor) -> tuple:
        """TRN：从 token 坐标 [N,2]（[0,1] 格中心，p = y·W + x，geometry.regular_grid）读出 (H, W)，并核对它就是规则网格。
        搬运要知道每个 token 的行列，非规则网格直接报错，不静默按别的排法算。"""
        first = coords[0].detach().double().cpu()
        width, height = int(round(0.5/float(first[0]))), int(round(0.5/float(first[1])))
        if width < 1 or height < 1 or width*height != coords.shape[0]:
            raise ValueError("action transport needs regular grid cell-center coordinates")
        y, x = torch.meshgrid(torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64), indexing="ij")
        expected = torch.stack(((x+.5)/width, (y+.5)/height), -1).reshape(-1, 2)
        if not torch.allclose(coords.detach().double().cpu(), expected, rtol=0., atol=1e-6):
            raise ValueError("action transport needs regular grid cell-center coordinates in row-major order (p = y*W + x)")
        return height, width

    def apply_transport(self, state: Tensor, action: Tensor, context: DynamicsContext, delta: Tensor) -> Tensor:
        """TRN：T_Δ = e^{ΔS(v)} 作用在积分状态 [B,K(+N),d] 上（模块说明）。只改 token 场 Y = ΨC + R 的前 r 个通道：
        ΔY = shift(Y_M) − Y_M，状态加 [ΨᵀΔY; P_⊥ΔY]。delta 是无梯度的 CPU float64 [B]（周期）。"""
        if not self.transport_mode:
            raise ValueError("apply_transport needs action_transport 'periodic' or 'zero'")
        height, width = self.transport_grid(context.coords)
        field = self.token_field(state, context)                                   # Y [B,N,d]
        batch, tokens, d = field.shape
        r = transport_channels(d)
        velocity = self.transport_velocity(action)                                # [B,2]
        if context.scene_terms is not None:
            # CTX：场景量的动作增益 s_G 也乘在搬运速度上，v = s_G·G a（和 s_G·β(λ)a 同一个“动作增益”；搬运范数 ≤ 1、
            # 不占限放大预算，所以 s_G 照旧不设上限）。时间输入开着时 s_G 是这一子步起点的值，两个半步用同一个
            velocity = context.scene_terms.action_gain[:, None]*velocity
        step = delta.to(device=state.device, dtype=state.dtype)
        movable = field[..., :r].reshape(batch, height, width, r)
        moved = fourier_shift(movable, velocity[:, 0]*step*width, velocity[:, 1]*step*height, self.config.action_transport)
        change = torch.cat((moved.reshape(batch, tokens, r)-field[..., :r], field.new_zeros((batch, tokens, d-r))), dim=-1)
        updated = state+self.project_token_forcing(change, context)
        if updated.dtype != torch.float32 or not torch.isfinite(updated).all():
            raise ValueError("transported state must be finite float32")
        return updated

    @property
    def expansion_rate(self) -> float:
        """BE：命题 2 的 L_tot = L + c_B·|a|_max（周期^-1）。"""
        return self.config.expansion_budget+self.config.action_path_budget

    @property
    def complement_mode(self) -> bool:
        return self.config.complement == "shared"

    def has_complement(self, context: DynamicsContext) -> bool:
        """这个上下文有没有补空间场 R：complement="shared" 且 K < N。K = N（例如 K64c 在 8×8 上）补空间是空的，
        Psi 已经张满整个 token 空间、不丢信息，这时不建 R，和同 K 的现模型完全一样。"""
        return self.complement_mode and context.basis.shape[1] > context.eigenvalues.shape[1]

    def state_rows(self, context: DynamicsContext) -> int:
        """积分状态的行数：K（现模型，或补空间为空）或 K+N（有补空间，C 行后接补空间场 R 的 N 行）。"""
        modes = context.eigenvalues.shape[1]
        return modes+context.basis.shape[1] if self.has_complement(context) else modes

    def token_field(self, state: Tensor, context: DynamicsContext) -> Tensor:
        """积分状态→完整 token 场 Y [B,N,64]：现模型 Y = Psi C；有补空间时 Y = Psi C + R。"""
        modes = context.eigenvalues.shape[1]
        field = torch.bmm(context.basis, state[:, :modes])
        return field+state[:, modes:] if self.has_complement(context) else field

    def project_token_forcing(self, forcing: Tensor, context: DynamicsContext) -> Tensor:
        """token 空间强迫 G [B,N,64]→积分状态的右端：现模型 Psi^T G [B,K,64]；
        有补空间时 [Psi^T G; P_perp G] [B,K+N,64]，P_perp G = G - Psi Psi^T G。"""
        modal = torch.bmm(context.basis.transpose(1, 2), forcing)
        if not self.has_complement(context):
            return modal
        return torch.cat((modal, forcing-torch.bmm(context.basis, modal)), dim=1)

    def _token_pair_bias(self, coords: Tensor) -> Tensor:
        """coords [N,2]→相对位置偏置 [N,N]（接收 i、来源 j；特征 [dx,dy,|dx|,|dy|,dist]，dx=x_j-x_i）。"""
        delta = coords.unsqueeze(0)-coords.unsqueeze(1)
        features = torch.cat((delta, delta.abs(), delta.square().sum(-1, keepdim=True).sqrt()), dim=-1)
        return self.token_bias_net(features).squeeze(-1)

    def select_context(self, context: DynamicsContext, index: Tensor) -> DynamicsContext:
        """按 batch 下标取子上下文（积分时只推进 active 样本）；网格量（coords/相对偏置）不分 batch。"""
        pick = lambda t: None if t is None else t.index_select(0, index)
        fixed = context.coefficients
        return DynamicsContext(
            pick(context.eigenvalues), pick(context.basis), context.coords, pick(context.pooled),
            ConditionedCoefficients(*(pick(getattr(fixed, name)) for name in
                ("raw_gamma", "gamma", "omega", "a_blocks", "b_matrix"))),
            pick(context.spectral_bias), pick(context.spatial_bias),
            pick(context.token_x), pick(context.b_field), context.token_bias, pick(context.complement_eigenvalue),
            context.bounded, pick(context.modal_drive),
            # CTX：日程按下标取（ξ 在模型设备、时间原点在 CPU），调制量逐项取
            None if context.scene is None else context.scene.select(index),
            None if context.scene_terms is None else type(context.scene_terms)(
                *(t.index_select(0, index) for t in (context.scene_terms.g, context.scene_terms.action_gain,
                                                     context.scene_terms.b_scale))),
            pick(context.condition_eigenvalues))

    def token_forcing(self, coefficients: Tensor, action: Tensor, context: DynamicsContext) -> RHSResult:
        """token 模式右端：free=Ac，linear=Psi^T(B(X)a)，interaction=self.nonlinear（Psi^T F(Y,X,a)）。
        complement="shared"：状态 [C;R]，free 的 R 行用 A_perp，linear/interaction 是 [Psi^T G; P_perp G]。"""
        self._validate_context(context)
        if coefficients.shape[:2] != (context.eigenvalues.shape[0], self.state_rows(context)) or coefficients.shape[2] != self.config.dynamic_dim:
            raise ValueError("coefficients must match context batch and modes")
        if action.shape != (coefficients.shape[0], self.config.action_dim):
            raise ValueError("action must have shape [matching B, action_dim]")
        if self.bounded_mode:
            # BE：命题 2 的前提 |a| <= |a|_max（c_B 由它反推）；超出时界不成立，直接报错而不是静默算下去
            bound = self.config.action_norm_bound
            if bool((torch.linalg.vector_norm(action.detach().double(), dim=-1) > bound*(1+1e-6)).any()):
                raise ValueError(f"bounded expansion: an action norm exceeds action_norm_bound {bound:.6g} "
                                 "(the expansion bound assumes |a| <= |a|_max; recompute c_B for this action range)")
        free = self.free_rhs(coefficients, context.coefficients.a_blocks)
        if self.lifted_mode:
            # LF：B 读当前状态 Y_t（每步重算）；drive 时模态行再加 β(λ_k)a（Ψβa 在 span(Ψ) 里：Ψᵀ 后就是 βa，P_⊥ 后为 0）
            b_field = self.bounded_b_field(self.token_field(coefficients, context), context.bounded)
            drive = torch.einsum("bncd,bd->bnc", b_field, action)                # B(Y_t)a [B,N,d]
            if context.scene_terms is not None:
                drive = context.scene_terms.b_scale[:, None, None]*drive          # CTX：s_B·B(Y_t)a
            linear = self.project_token_forcing(drive, context)
            if context.modal_drive is not None:
                modal = torch.einsum("bkcd,bd->bkc", context.modal_drive, action)  # β(λ_k)a [B,K,d]
                if context.scene_terms is not None:
                    modal = context.scene_terms.action_gain[:, None, None]*modal  # CTX：s_G·β(λ_k)a
                linear = linear+torch.cat((modal, modal.new_zeros((modal.shape[0], linear.shape[1]-modal.shape[1], modal.shape[2]))), dim=1)
        else:
            drive = torch.einsum("bncd,bd->bnc", context.b_field, action)        # B(X)a [B,N,64]
            linear = self.project_token_forcing(drive, context)
        interaction = self.nonlinear(coefficients, action, context)
        derivative = free+linear+interaction.nonlinear
        if not torch.isfinite(derivative).all():
            raise ValueError("complete derivative must be finite float32")
        return RHSResult(free, linear, interaction, derivative)

    def _token_nonlinear(self, coefficients: Tensor, action: Tensor, context: DynamicsContext) -> NonlinearResult:
        """F(Y,X,a)=top-r token 注意力（内容分数+相对位置偏置）+逐 token 残差 M(Y,X,a)，返回 Psi^T F。

        content/total_scores/attention 为 token 空间 [B,N,*]；spectral_scores 为零（token 模式无谱偏置），
        spatial_scores 为相对位置偏置；action_residual 为 token 空间 M [B,N,64]；nonlinear 为投影后 [B,K,64]。
        """
        self._validate_context(context)
        if coefficients.shape[:2] != (context.eigenvalues.shape[0], self.state_rows(context)) or coefficients.shape[2] != self.config.dynamic_dim:
            raise ValueError("coefficients must match context batch and modes")
        if action.shape != (coefficients.shape[0], self.config.action_dim):
            raise ValueError("action must have shape [matching B, action_dim]")
        if self.bounded_mode:
            return self._bounded_nonlinear(coefficients, action, context)
        x = context.token_x
        field = self.token_field(coefficients, context)                          # Y [B,N,64]（补空间时含 R）
        joint = torch.cat((field, x), dim=-1)
        query, key, value = self.token_q(joint), self.token_k(joint), self.token_v(field)
        scores = torch.bmm(query, key.transpose(1, 2))/math.sqrt(self.config.query_dim)
        total = scores+context.token_bias
        attention = self.sparse_attention(total, value)
        tokens = field.shape[1]
        residual = self.token_residual_net(torch.cat((joint, action.unsqueeze(1).expand(-1, tokens, -1)), dim=-1))
        nonlinear = self.project_token_forcing(attention.aggregate+residual, context)
        if nonlinear.dtype != torch.float32 or not torch.isfinite(nonlinear).all():
            raise ValueError("nonlinear contribution must be finite float32")
        return NonlinearResult(ContentTerms(query, key, value, scores), torch.zeros_like(scores),
                               context.token_bias.expand_as(scores), total, attention, residual, nonlinear)

    def bounded_routing(self, field: Tensor, context: DynamicsContext) -> tuple:
        """BE：当前 Y [B,N,64] 下的打分 (query, key, scores, total) 和连接 BoundedRouting（模块说明）。

        position：打分只有相对位置偏置（context.token_bias，已含 Q/K 的零项），query/key/scores 记成零；
        content：scores = β·⟨Q̄û_i, K̄û_j⟩，û 的分母 max(‖[y; x]‖, 0.25·√2·ρ̄)，ρ̄ = X 的逐 token 模长均方根（全零输入时 û = 0）。
        每行稳定降序取 top-r，选中槽 softmax 得行随机 w；c_j = Σ_i w_ij，used = w / sqrt(max(c_j, 1))。
        """
        weights = context.bounded
        batch, tokens, _ = field.shape
        if self.config.bounded_expansion == "content":
            joint = torch.cat((field, context.token_x), dim=-1)
            norm = joint.square().sum(dim=-1, keepdim=True).clamp_min(BE_TINY).sqrt()
            rms = context.token_x.square().sum(dim=-1).mean(dim=-1).clamp_min(BE_TINY).sqrt()[:, None, None]
            unit = joint/torch.maximum(norm, BE_CONTENT_FLOOR*math.sqrt(2.)*rms)
            query, key = functional.linear(unit, weights.query), functional.linear(unit, weights.key)
            scores = weights.beta*torch.bmm(query, key.transpose(1, 2))
            total = scores+context.token_bias
        else:
            query = key = field.new_zeros((batch, tokens, self.config.query_dim))
            scores = field.new_zeros((batch, tokens, tokens))
            total = context.token_bias.expand(batch, tokens, tokens)
        index = torch.argsort(total, dim=-1, descending=True, stable=True)[..., :min(self.config.top_r, tokens)]
        rows = torch.softmax(total.gather(-1, index), dim=-1)
        flat = index.reshape(batch, -1)
        column = field.new_zeros((batch, tokens)).scatter_add(1, flat, rows.reshape(batch, -1))
        used = rows*column.clamp_min(1.).rsqrt().gather(1, flat).reshape(rows.shape)
        if any(not torch.isfinite(value).all() for value in (total, rows, used)):
            raise ValueError("bounded-expansion routing must be finite")
        routing = BoundedRouting(index, rows, column, used)
        tape = self.__dict__.get("_routing_tape")
        if tape is not None:
            # BE-fix1（Codex BEcode1 P1）：只给验证点的观测用（runtime.comparison.frozen_routing）。record 依次记下每次 F 的连接
            # （无梯度），replay 按同样的顺序换成记下的常数连接：content 的界只在连接固定时成立，量潜在增益要固定参考轨迹上的连接
            if tape["mode"] == "record":
                tape["entries"].append(BoundedRouting(*(value.detach().clone() for value in (index, rows, column, used))))
            else:
                if tape["position"] >= len(tape["entries"]):
                    raise ValueError("frozen routing: more right-hand-side evaluations than recorded")
                routing = tape["entries"][tape["position"]]
                tape["position"] += 1
                if routing.neighbor_index.shape != index.shape or routing.neighbor_index.device != index.device:
                    raise ValueError("frozen routing: the replayed connection does not match this evaluation")
        return query, key, scores, total, routing

    def _bounded_nonlinear(self, coefficients: Tensor, action: Tensor, context: DynamicsContext) -> NonlinearResult:
        """BE：F = (γ₀ + (1 − θ)L)·T_res + θL·T_att（模块说明），返回 [Psi^T F; P_perp F]。

        NonlinearResult 的 attention.weights 是列归一后实际乘上的 w̃，aggregate 是 T_att，action_residual 是 T_res。
        """
        weights = context.bounded
        x = context.token_x
        field = self.token_field(coefficients, context)
        query, key, scores, total, routing = self.bounded_routing(field, context)
        value = functional.linear(field, weights.value)
        batch_index = torch.arange(field.shape[0], device=field.device, dtype=torch.int64)[:, None, None]
        t_att = (routing.used.unsqueeze(-1)*value[batch_index, routing.neighbor_index]).sum(dim=-2)
        first, second = self.token_residual_net[0], self.token_residual_net[2]
        if self.lifted_mode:
            # LF：T_res(Y; a) 不读 X_0，第一层的动作列从第 d 列开始
            hidden = functional.silu(functional.linear(field, weights.residual_y)
                                     +functional.linear(action, first.weight[:, self.config.dynamic_dim:], first.bias).unsqueeze(1))
        else:
            hidden = functional.silu(functional.linear(field, weights.residual_y)+functional.linear(x, weights.residual_x)
                                     +functional.linear(action, first.weight[:, 2*self.config.dynamic_dim:], first.bias).unsqueeze(1))
        t_res = functional.linear(hidden, weights.residual_out, second.bias)
        budget = self.config.expansion_budget
        forcing = (weights.gamma0+(1-weights.theta)*budget)*t_res+(weights.theta*budget)*t_att
        nonlinear = self.project_token_forcing(forcing, context)
        if nonlinear.dtype != torch.float32 or not torch.isfinite(nonlinear).all():
            raise ValueError("nonlinear contribution must be finite float32")
        attention = SparseAttentionResult(routing.neighbor_index, total.gather(-1, routing.neighbor_index), routing.used, t_att)
        return NonlinearResult(ContentTerms(query, key, value, scores), torch.zeros_like(scores),
                               context.token_bias.expand_as(scores), total, attention, t_res, nonlinear)

    def bounded_maps(self) -> tuple:
        """BE：被限的矩阵（参数的视图）和各自的上限，顺序同 BOUNDED_MAPS（content 再接 BOUNDED_CONTENT_MAPS）。"""
        if not self.bounded_mode:
            raise ValueError("the bounded maps exist only with bounded_expansion on")
        first, d = self.token_residual_net[0].weight, self.config.dynamic_dim
        c_b = math.sqrt(self.config.action_path_budget/self.config.action_norm_bound/SILU_LIPSCHITZ)
        if self.config.scene_modulation == "on":
            c_b = c_b*SCENE_B_CAP_FACTOR      # CTX：s_B < 2，两层各除以 √2，s_B·B 的 Lipschitz 常数仍 ≤ 预算（模块说明）
        if self.lifted_mode:
            # LF：没有读 X 的那一块，W̄_y 的上限是 1.0（顺序同 LIFTED_BOUNDED_MAPS）
            return ((self.token_v.weight, first[:, :d], self.token_residual_net[2].weight, self.token_b_net[0].weight,
                     self.token_b_net[2].weight), (BE_VALUE_CAP, LF_RESIDUAL_Y_CAP, BE_RESIDUAL_OUT_CAP, c_b, c_b))
        maps = [self.token_v.weight, first[:, :d], first[:, d:2*d], self.token_residual_net[2].weight,
                self.token_b_net[0].weight, self.token_b_net[2].weight]
        caps = [BE_VALUE_CAP, BE_RESIDUAL_Y_CAP, BE_RESIDUAL_X_CAP, BE_RESIDUAL_OUT_CAP, c_b, c_b]
        if self.config.bounded_expansion == "content":
            maps += [self.token_q.weight, self.token_k.weight]
            caps += [BE_CONTENT_CAP, BE_CONTENT_CAP]
        return tuple(maps), tuple(caps)

    def bounded_weights(self) -> BoundedWeights | None:
        """BE：这次查询用的 W̄ = W·c/max(σ_max(W), c) 和 γ₀、θ、β；关时返回 None。

        σ_max 的奇异向量 u、v 在 CPU float64 上用 SVD 无梯度求出（各矩阵零填充成同一形状一次搬运，零填充不改奇异值），
        σ = uᵀ W v 在参数设备上按 float64 重算并保留梯度（σ 对 u、v 的一阶变分为 0，梯度就是 u vᵀ）；σ <= c 时缩放恰为 1.0。
        """
        if not self.bounded_mode:
            return None
        # SPEED：一次训练更新之内只算一次（update_cache；依赖本模块全部参数的版本号）
        return update_cache.reuse("bounded_weights", tuple(self.parameters()), self._bounded_weights)

    def _bounded_weights(self) -> BoundedWeights:
        maps, caps = self.bounded_maps()
        device = maps[0].device
        rows, columns = max(w.shape[0] for w in maps), max(w.shape[1] for w in maps)
        with torch.no_grad():
            padded = torch.zeros((len(maps), rows, columns), dtype=torch.float64, device="cpu")
            for index, weight in enumerate(maps):
                if weight.ndim != 2 or weight.dtype != torch.float32:
                    raise ValueError("bounded maps must be float32 matrices")
                padded[index, :weight.shape[0], :weight.shape[1]] = weight.detach().to(device="cpu", dtype=torch.float64)
            if not torch.isfinite(padded).all():
                raise ValueError("bounded maps must be finite")
            left, _, right = torch.linalg.svd(padded, full_matrices=False)
            left, right = left[:, :, 0].to(device), right[:, 0, :].to(device)            # [n,rows]、[n,columns]
        sigmas, effective = [], []
        for index, (weight, cap) in enumerate(zip(maps, caps)):
            sigma = torch.dot(left[index, :weight.shape[0]], weight.to(torch.float64) @ right[index, :weight.shape[1]]).abs()
            sigmas.append(sigma.detach())
            effective.append(weight*(cap/torch.clamp(sigma, min=cap)).to(torch.float32))
        sigma = torch.stack(sigmas).to("cpu")
        if not torch.isfinite(sigma).all() or any(not torch.isfinite(value).all() for value in effective):
            raise ValueError("bounded weights must be finite")
        gamma0 = functional.softplus(self.be.gamma0_raw)
        theta = torch.sigmoid(self.be.mix_raw)
        content = self.config.bounded_expansion == "content"
        beta = self.config.beta_max*torch.sigmoid(self.be.beta_raw) if content else None
        if self.lifted_mode:
            # LF：residual_x 记 None（残差不读 X_0）；lifted_flow 只接 position，没有 query/key/β
            value, residual_y, residual_out, b_first, b_second = effective
            return BoundedWeights(value, residual_y, None, residual_out, b_first, b_second, None, None, gamma0, theta, None,
                                  sigma, torch.tensor(caps, dtype=torch.float64))
        return BoundedWeights(*effective[:6], *(effective[6:8] if content else (None, None)), gamma0, theta, beta,
                              sigma, torch.tensor(caps, dtype=torch.float64))

    def prepare_context(
        self, x: Tensor, eigenvalues: Tensor, basis: Tensor, coords: Tensor,
        complement_eigenvalue: Tensor | None = None, cutoff_eigenvalue: Tensor | None = None,
        *, scene=None,
    ) -> DynamicsContext:
        """起点 X/谱/网格→本次固定 g、A/B 与两项偏置。

        X 为模型 float32 [B,N,64] 并保留梯度；lambda [B,K]/Psi [B,N,K]
        为同设备无梯度 float32 常量，1<=K<=N。coords 为 CPU float64 [N,2]
        有限无梯度 [0,1] 坐标，在此唯一转模型 float32。依次均值 Pool→A/B→
        谱偏置→空间描述/偏置。保留 g/A/B/偏置图，不重求谱或缓存跨查询量。
        complement="shared" 时必须给 lambda_perp [B]（同设备 float32 无梯度），A 系数多出 N 行 A(lambda_perp,g)；
        complement="none" 时必须不给。
        METHOD 开关四：cutoff_taper > 0 且有补空间时必须给 cutoff_eigenvalue = λ_{K+1} [B]（同设备 float32 无梯度），否则必须不给；
        只换喂给 A 的特征值（taper_cutoff_eigenvalues），context 里存的仍是原特征值。
        CTX：scene_modulation="on" 时必须给 scene（scene_context.SceneSchedule），否则必须不给。条件网络的 g 入口从恒 0 换成
        g(t0) = W_g[ξ, φ(t0)]，上下文里存日程、t0 时刻的调制量和喂给 A 的特征值（时间开着时积分每个子步按 at_time 重算）。
        """
        if (self.config.scene_modulation == "on") != (scene is not None):
            raise ValueError("the scene schedule is required exactly when scene_modulation is 'on'")
        needs_perp = self.complement_mode and x.ndim == 3 and eigenvalues.ndim == 2 and eigenvalues.shape[1] < x.shape[1]
        if needs_perp != (complement_eigenvalue is not None):
            raise ValueError("lambda_perp is required with complement 'shared' when K < N and refused otherwise")
        if needs_perp and self.config.complement_eigenvalue == "unit":
            # CNORM 开关三：先按原样核传进来的谱均值（形状、设备、无梯度），再换成同形状的常数 1；context 里存的、A_perp 读的、
            # 截断处收拢的目标值都是这个 1
            _validate_model_tensor(complement_eigenvalue, self.condition_trunk[0], "complement_eigenvalue")
            if complement_eigenvalue.ndim != 1 or complement_eigenvalue.requires_grad:
                raise ValueError("lambda_perp must be a constant [B] without gradients")
            complement_eigenvalue = torch.ones_like(complement_eigenvalue)
        if (needs_perp and self.config.cutoff_taper > 0) != (cutoff_eigenvalue is not None):
            raise ValueError("cutoff_eigenvalue (lambda_{K+1}) is required with cutoff_taper > 0 when K < N and refused otherwise")
        for name, value in (("x", x), ("eigenvalues", eigenvalues), ("basis", basis)):
            _validate_model_tensor(value, self.condition_trunk[0], name)
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] != self.config.dynamic_dim:
            raise ValueError("x must have shape [positive B, positive N, dynamic_dim]")
        if eigenvalues.ndim != 2 or eigenvalues.shape[0] != x.shape[0] or not 1 <= eigenvalues.shape[1] <= x.shape[1]:
            raise ValueError("eigenvalues must have matching shape [B, 1 <= K <= N]")
        if basis.shape != (x.shape[0], x.shape[1], eigenvalues.shape[1]):
            raise ValueError("basis must have matching shape [B,N,K]")
        if eigenvalues.requires_grad or basis.requires_grad:
            raise ValueError("eigenvalues and basis must be constants without gradients from C04")
        if not isinstance(coords, Tensor):
            raise TypeError("coords must be a tensor")
        if coords.is_nested or coords.layout != torch.strided or coords.device.type != "cpu" or coords.dtype != torch.float64:
            raise ValueError("coords must use the original dense CPU float64 grid protocol")
        if coords.shape != (x.shape[1], 2) or coords.requires_grad:
            raise ValueError("coords must have shape [N,2] and no gradients")
        if not torch.isfinite(coords).all():                     # ACTS1-fix3
            raise ValueError("coords are nonfinite")
        if (coords < 0).any() or (coords > 1).any():
            raise ValueError("coords must lie in [0,1]")
        coords_model = coords.to(device=x.device, dtype=torch.float32)
        pooled = self.pool_context(x)
        bounded = self.bounded_weights() if self.token_mode else None
        if bounded is not None:
            # BE：A 不读输入的均值 g（条件网络的 g 输入恒为 0），所有阻尼加 γ₀
            pooled = torch.zeros_like(pooled).detach()
        terms = None
        if scene is not None:
            # CTX：g 入口读 ξ 和起点时刻的时间特征（不读状态；对状态仍是常数，BE 的界不变）
            from .scene_context import SceneSchedule
            if not isinstance(scene, SceneSchedule) or scene.time_origin.shape != (x.shape[0],):
                raise ValueError("scene must be a SceneSchedule over this batch")
            terms = scene.terms(None)
            if terms.g.shape != pooled.shape or terms.g.device != pooled.device:
                raise ValueError("the scene term g must match the pooled condition input [B,d]")
            pooled = terms.g
        if self.token_mode:
            fed = eigenvalues
            if cutoff_eigenvalue is not None:
                # METHOD 开关四：截断处平滑收拢（只改喂给 A 的特征值）
                _validate_model_tensor(cutoff_eigenvalue, self.condition_trunk[0], "cutoff_eigenvalue")
                _validate_model_tensor(complement_eigenvalue, self.condition_trunk[0], "complement_eigenvalue")
                if cutoff_eigenvalue.shape != (x.shape[0],) or cutoff_eigenvalue.requires_grad:
                    raise ValueError("cutoff_eigenvalue must be a constant [B] without gradients")
                fed = taper_cutoff_eigenvalues(eigenvalues, cutoff_eigenvalue, complement_eigenvalue, self.config.cutoff_taper)
            if needs_perp:
                _validate_model_tensor(complement_eigenvalue, self.condition_trunk[0], "complement_eigenvalue")
                if complement_eigenvalue.shape != (x.shape[0],) or complement_eigenvalue.requires_grad:
                    raise ValueError("lambda_perp must be a constant [B] without gradients")
            conditioned = self._token_free_coefficients(fed, pooled, None if bounded is None else bounded.gamma0,
                                                        complement_eigenvalue if needs_perp else None, x.shape[1])
            modal_drive = None
            if bounded is None:
                b_field = self.token_b_net(x).reshape(*x.shape[:2], self.config.dynamic_dim, self.config.action_dim)
                token_bias = self._token_pair_bias(coords_model)
            else:
                # BE：B 网络两层各限 sqrt(c_B/1.1)；position 时 Q/K 不参与前向，经恒为 0 的项接进计算图（梯度恒为 0）
                # LF：B 不在这里算（每步按当前状态 Y_t 重算，bounded_b_field），上下文不存 X_0 和 B 场
                b_field = None if self.lifted_mode else self.bounded_b_field(x, bounded)
                token_bias = self._token_pair_bias(coords_model)
                if self.config.bounded_expansion == "position":
                    token_bias = token_bias+0.*(self.token_q.weight.sum()+self.token_k.weight.sum())
                if self.config.lifted_flow == "drive":
                    # LF：模态动作驱动 β(λ_k)，只读（携带的）本征值，不读状态和 X_0
                    modal_drive = self.modal_drive_net(eigenvalues.unsqueeze(-1)).reshape(
                        *eigenvalues.shape, self.config.dynamic_dim, self.config.action_dim)
            context = DynamicsContext(eigenvalues, basis, coords_model, pooled, conditioned, None, None,
                                      None if self.lifted_mode else x, b_field, token_bias, complement_eigenvalue,
                                      bounded, modal_drive,
                                      **({} if scene is None else dict(scene=scene, scene_terms=terms, condition_eigenvalues=fed)))
            self._validate_context(context)
            return context
        conditioned = self.condition(eigenvalues, pooled)
        spectral = self.spectral_bias(eigenvalues)
        descriptors = self.spatial_descriptors(basis, coords_model)
        spatial = self.spatial_bias(descriptors)
        context = DynamicsContext(eigenvalues, basis, coords_model, pooled, conditioned, spectral, spatial)
        self._validate_context(context)
        return context

    def bounded_b_field(self, source: Tensor, bounded: BoundedWeights) -> Tensor:
        """BE：动作驱动场 B(·) [B,N,d,m]，两层各限 sqrt(c_B/1.1)。现结构 source = 段起点 X_0（建上下文时算一次）；
        LF source = 当前状态场 Y_t（每步重算）。同一个表达式，现结构的数值和以前逐位相同。"""
        first, second = self.token_b_net[0], self.token_b_net[2]
        return functional.linear(functional.silu(functional.linear(source, bounded.b_first, first.bias)),
                                 bounded.b_second, second.bias).reshape(*source.shape[:2], self.config.dynamic_dim, self.config.action_dim)

    def _token_free_coefficients(self, fed: Tensor, pooled: Tensor, gamma0: Tensor | None, complement_eigenvalue: Tensor | None,
                                 tokens: int) -> ConditionedCoefficients:
        """token 模式的 A 系数：模态行 A(λ̃, g)；给了 λ_⊥（有补空间）时再接 N 行 A(λ_⊥, g) 的广播。prepare_context 和 CTX 的
        at_time 共用（同一个表达式，关时的数值和以前逐位相同）。"""
        free = self._condition_free(fed, pooled, gamma0)
        fields = (free.raw_gamma, free.gamma, free.omega, free.a_blocks)
        if complement_eigenvalue is not None:
            # A_perp = A(lambda_perp, g)：同一个条件网络，补空间 N 行共用一组阻尼旋转块（广播，梯度回到条件网络）
            perp = self._condition_free(complement_eigenvalue.unsqueeze(1), pooled, gamma0)
            fields = tuple(torch.cat((modal, shared.expand(-1, tokens, *shared.shape[2:])), dim=1)
                           for modal, shared in zip(fields, (perp.raw_gamma, perp.gamma, perp.omega, perp.a_blocks)))
        return ConditionedCoefficients(*fields, None)

    def at_time(self, context: DynamicsContext, local_time: Tensor) -> DynamicsContext:
        """CTX 时间输入：context 是这一子步的（已按活跃样本取出的）上下文，local_time 是这些样本这一子步的起点（从段起点算的周期，
        CPU float64 [B']）。在 t0 + local_time 重算调制量，换掉 g、A 系数和 s_G、s_B；别的量不动。"""
        if context.scene is None or not context.scene.module.time:
            raise ValueError("at_time needs a scene schedule with the time input")
        terms = context.scene.terms(local_time)
        rows = self.state_rows(context)
        modes = context.eigenvalues.shape[1]
        perp = context.complement_eigenvalue if rows > modes else None
        gamma0 = None if context.bounded is None else context.bounded.gamma0
        conditioned = self._token_free_coefficients(context.condition_eigenvalues, terms.g, gamma0, perp, context.basis.shape[1])
        return DynamicsContext(context.eigenvalues, context.basis, context.coords, terms.g, conditioned, None, None,
                               context.token_x, context.b_field, context.token_bias, context.complement_eigenvalue,
                               context.bounded, context.modal_drive, context.scene, terms, context.condition_eigenvalues)

    def free_rhs(self, coefficients: Tensor, a_blocks: Tensor) -> Tensor:
        """式8/9：C [B,K,64] 与 A [B,K,32,2,2]→Ac [B,K,64]。

        同设备有限 float32，允许非连续输入；A 单位周期^-1，输出系数/周期。
        按 (0,1)…(62,63) 通道对左乘 A，不混模态、转置 A、乘时长或加 C，
        保留 C/A 梯度。
        """
        for name, value in (("coefficients", coefficients), ("a_blocks", a_blocks)):
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} must be a tensor")
            if value.is_nested or value.layout != torch.strided or value.is_meta:
                raise ValueError(f"{name} must use a real dense device, not meta")
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain finite float32 values")
        d = self.config.dynamic_dim
        if coefficients.ndim != 3 or coefficients.shape[0] < 1 or coefficients.shape[1] < 1 or coefficients.shape[2] != d:
            raise ValueError("coefficients must have shape [positive B, positive K, dynamic_dim]")
        batch, modes = coefficients.shape[:2]
        if a_blocks.shape != (batch, modes, d//2, 2, 2) or a_blocks.device != coefficients.device:
            raise ValueError("a_blocks must have matching shape [B,K,d/2,2,2] and share the coefficients device")
        result = torch.einsum("bkrpq,bkrq->bkrp", a_blocks, coefficients.reshape(batch, modes, d//2, 2)).reshape(batch, modes, d)
        if result.dtype != torch.float32 or not torch.isfinite(result).all():
            raise ValueError("free contribution must be finite float32")
        return result

    def nonlinear(self, coefficients: Tensor, action: Tensor, context: DynamicsContext) -> NonlinearResult:
        """附录交互：当前 C/a 重算 N=总分稀疏聚合+M_a(C,a)。

        C [B,K,64]、a [B,m] 与 context 同模型 float32/device、严格匹配 B/K。
        重算 q/k/v 和内容分数，加固定谱/空间偏置后 top-r/softmax 聚合，
        再加当前动作残差。保持 C/a/参数梯度；不重算起点上下文或重置状态。
        输出 [B,K,64] 系数/周期，不含 Ac/Ba/积分；非有限求和报错。
        token 模式改为 Psi^T F(Psi C, X_t, a)，见 _token_nonlinear。
        """
        if self.token_mode:
            return self._token_nonlinear(coefficients, action, context)
        self._validate_context(context)
        content = self.content_terms(coefficients)
        if coefficients.shape[:2] != context.eigenvalues.shape:
            raise ValueError("coefficients must match context batch and modes")
        total = content.scores+context.spectral_bias+context.spatial_bias
        attention = self.sparse_attention(total, content.value)
        residual = self.action_residual(coefficients, action)
        nonlinear = attention.aggregate+residual
        if nonlinear.dtype != torch.float32 or not torch.isfinite(nonlinear).all():
            raise ValueError("nonlinear contribution must be finite float32")
        return NonlinearResult(content, context.spectral_bias, context.spatial_bias, total, attention, residual, nonlinear)

    def rhs(self, coefficients: Tensor, action: Tensor, context: DynamicsContext) -> RHSResult:
        """式8：同次 C/a 返回 Ac、Ba、N 与 dC/dt=Ac+Ba+N。

        C [B,K,64]、a [B,m] 沿同模型有限 float32 合同，允许梯度和非连续输入。
        A/B 起点固定，交互当前重算；不乘时长、更新 C 或重建上下文。
        分支相加溢出直接报错，不裁剪。
        """
        if self.token_mode:
            return self.token_forcing(coefficients, action, context)
        self._validate_context(context)
        free = self.free_rhs(coefficients, context.coefficients.a_blocks)
        linear = self.action_rhs(action, context.coefficients.b_matrix)
        interaction = self.nonlinear(coefficients, action, context)
        derivative = free+linear+interaction.nonlinear
        if derivative.dtype != torch.float32 or not torch.isfinite(derivative).all():
            raise ValueError("complete derivative must be finite float32")
        return RHSResult(free, linear, interaction, derivative)

    def integration_coefficients(
        self, *, gamma: Tensor, omega: Tensor, delta: Tensor, config: IntegratorConfig,
    ) -> IntegrationCoefficients:
        """固定 A=-gamma I+omega J 的 E/H，不求 A 逆或加 epsilon。

        gamma/omega 为同设备 [B,K,32] 有限 float32，或均 CPU float64；
        gamma>=0、率单位周期^-1。delta 为无梯度 CPU float64 [B] 正周期。
        率转 double，z=(-gamma+i omega)delta 用 complex128；|z|<1e-4 时
        phi1 用 0…6 阶 Horner，否则 expm1(z)/z。未选分支先换安全参数，
        避免零点/溢出污染反向；E 用阻尼旋转闭式，H=delta*phi1。
        结果转回率 dtype 并保留率梯度；合法指数下溢为 0，非有限值报错。
        """
        if not isinstance(config, IntegratorConfig):
            raise TypeError("config must be an IntegratorConfig")
        for name, value in (("gamma", gamma), ("omega", omega), ("delta", delta)):
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} must be a tensor")
            if value.is_nested or value.layout != torch.strided or value.is_meta:
                raise ValueError(f"{name} must use a real dense device, not meta")
            if value.dtype not in (torch.float32, torch.float64) or not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain finite real float32 or float64 values")
        if (gamma.ndim != 3 or gamma.shape[0] < 1 or gamma.shape[1] < 1 or gamma.shape[2] != self.config.dynamic_dim//2
                or omega.shape != gamma.shape):
            raise ValueError("gamma and omega must have matching shape [positive B, positive K, dynamic_dim/2]")
        if gamma.dtype != omega.dtype or gamma.device != omega.device:
            raise ValueError("gamma and omega must share dtype and device")
        if gamma.dtype == torch.float64 and gamma.device.type != "cpu":
            raise ValueError("float64 analytic integration coefficients are supported only on CPU")
        if delta.device.type != "cpu" or delta.dtype != torch.float64 or delta.shape != gamma.shape[:1]:
            raise ValueError("delta must be CPU float64 with shape [B]")
        if delta.requires_grad or (delta <= 0).any() or (gamma < 0).any():
            raise ValueError("delta must be positive without gradients and gamma must be nonnegative")
        time = delta.to(device=gamma.device).reshape(-1, 1, 1)
        damping = gamma.to(dtype=torch.float64)*time
        angle = omega.to(dtype=torch.float64)*time
        if not torch.isfinite(damping).all() or not torch.isfinite(angle).all():
            raise ValueError("float64 damping and angle products must be finite")
        z = torch.complex(-damping, angle)
        small = z.abs() < config.phi1_threshold
        # 未选分支也保持定义良好，where本身不能阻止其NaN进入反向。
        ratio_arg = torch.where(small, torch.ones_like(z), z)
        series_arg = torch.where(small, z, torch.zeros_like(z))
        ratio = torch.expm1(ratio_arg)/ratio_arg
        series = torch.full_like(z, 1/math.factorial(config.phi1_order+1))
        for order in range(config.phi1_order-1, -1, -1):
            series = 1/math.factorial(order+1)+series_arg*series
        h = time*torch.where(small, series, ratio)
        decay = torch.exp(-damping)
        real, imaginary = decay*torch.cos(angle), decay*torch.sin(angle)
        exponential = torch.stack((torch.stack((real, -imaginary), dim=-1),
                                   torch.stack((imaginary, real), dim=-1)), dim=-2).to(dtype=gamma.dtype)
        forcing_integral = torch.stack((torch.stack((h.real, -h.imag), dim=-1),
                                        torch.stack((h.imag, h.real), dim=-1)), dim=-2).to(dtype=gamma.dtype)
        if any(not torch.isfinite(value).all() for value in (ratio, series, h, exponential, forcing_integral)):
            raise ValueError("integration coefficients must be finite at working and output precision")
        return IntegrationCoefficients(exponential, forcing_integral)

    def exponential_euler_step(
        self, coefficients: Tensor, action: Tensor, context: DynamicsContext, *,
        delta: Tensor, config: IntegratorConfig,
    ) -> StepResult:
        """C_next=E C+H(Ba+N(C,a))，仅求一次左端 rhs。

        C [B,K,64]、a [B,m] 为模型 float32，context 固定；delta 为
        无梯度 CPU float64 [B] 正周期。64 通道还原为32对，E/H 分别左乘后还原。
        forcing 不含 Ac，避免自由项重复积分；当前 N 每次重算，保留全部梯度。
        不自动截步、查控制区间或更新时钟；这是状态依赖 N 的一阶近似。
        """
        result = self.rhs(coefficients, action, context)
        propagator = self.integration_coefficients(gamma=context.coefficients.gamma,
            omega=context.coefficients.omega, delta=delta, config=config)
        forcing = result.action_linear+result.interaction.nonlinear
        if not torch.isfinite(forcing).all():
            raise ValueError("step forcing must be finite float32")
        batch, modes = coefficients.shape[:2]
        d = self.config.dynamic_dim
        paired = coefficients.reshape(batch, modes, d//2, 2)
        paired_forcing = forcing.reshape(batch, modes, d//2, 2)
        updated = (torch.einsum("bkrpq,bkrq->bkrp", propagator.exponential, paired)
                   +torch.einsum("bkrpq,bkrq->bkrp", propagator.forcing_integral, paired_forcing)).reshape(batch, modes, d)
        if updated.dtype != torch.float32 or not torch.isfinite(updated).all():
            raise ValueError("updated coefficients must be finite float32")
        return StepResult(updated, result, propagator)

    @staticmethod
    def propagate_response(response: Tensor, forcing: Tensor, propagator: IntegrationCoefficients) -> Tensor:
        """B1：S_next = E S + H f（模块说明），和 exponential_euler_step 的状态更新同一种逐通道对左乘写法。
        S、f [B,rows,d] 模型 float32，propagator 是这一步状态更新用的同一组 E、H。"""
        batch, rows, d = response.shape
        if forcing.shape != response.shape:
            raise ValueError("response forcing must match the response state")
        paired = response.reshape(batch, rows, d//2, 2)
        paired_forcing = forcing.reshape(batch, rows, d//2, 2)
        return (torch.einsum("bkrpq,bkrq->bkrp", propagator.exponential, paired)
                +torch.einsum("bkrpq,bkrq->bkrp", propagator.forcing_integral, paired_forcing)).reshape(batch, rows, d)

    def integrate_segments(
        self, initial: Tensor, controls: ActionSegments, context: DynamicsContext, *,
        duration: Tensor, config: IntegratorConfig, collect_trace: bool = False,
        response: Tensor | None = None, response_propagation: bool = True,
    ) -> IntegrationResult:
        """按已知右连续控制及独立查询时长推进 C，不重启完整 Phi。

        initial 为模型有限 float32 [B,K,64]；有效控制同设备 [B,J,m]，padding
        不读。duration 为无梯度 CPU float64 [B] 非负周期，仅用于调度。
        先精确核路径覆盖/原端点，再截取、调度与取当前动作；每轮仅 active
        子 batch 进单步，固定 lambda/Psi/g/A/B/偏置，重算当前 N，不跨动作边界。
        非原地恢复 batch；零查询不取动作，正短区间必须推进。返回 final、
        逐样本步数与可选同次 trace；保留图，trace 使用后释放。
        B1：response 是响应态初值（和 initial 同形状、同设备的有限 float32；新查询时为 0），给了就逐步推进
        S_next = E S + H·action_linear（response_propagation=False 时 S_next = S + Δ·action_linear），终点放进
        IntegrationResult.response；不给时 response_propagation 必须是默认值，前向和以前逐位相同。
        """
        if not isinstance(config, IntegratorConfig):
            raise TypeError("config must be an IntegratorConfig")
        if config.endpoint_rtol != 1e-12:
            raise ValueError("D11 supports only endpoint_rtol=1e-12")
        if type(collect_trace) is not bool:
            raise TypeError("collect_trace must be bool")
        _validate_model_tensor(initial, self.condition_trunk[0], "initial")
        if initial.ndim != 3 or min(initial.shape[:2]) < 1 or initial.shape[2] != self.config.dynamic_dim:
            raise ValueError("initial must have shape [positive B, positive K, dynamic_dim]")
        self._validate_context(context)
        if initial.shape[:2] != (context.eigenvalues.shape[0], self.state_rows(context)):
            raise ValueError("initial must match context batch and modes")
        if not isinstance(controls, ActionSegments):
            raise TypeError("controls must be ActionSegments")
        batch = initial.shape[0]
        for name, value in (("duration", duration), ("control duration", controls.duration)):
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} must be a tensor")
            if (value.is_nested or value.layout != torch.strided or value.is_meta
                    or value.device.type != "cpu" or value.dtype != torch.float64
                    or value.shape != (batch,) or value.requires_grad):
                raise ValueError(f"{name} must be CPU float64 [B] without gradients")
            if not torch.isfinite(value).all():                  # ACTS1-fix3
                raise ValueError(f"{name} is nonfinite")
            if (value < 0).any():
                raise ValueError(f"{name} must be nonnegative")
        # 端点容差不能补足控制路径实际未覆盖的正尾段。
        if (duration > controls.duration).any():
            raise ValueError("control path does not strictly cover requested duration")
        if not isinstance(controls.u_values, Tensor):
            raise TypeError("u_values must be a tensor")
        if (controls.u_values.is_nested or controls.u_values.layout != torch.strided
                or controls.u_values.is_meta or controls.u_values.device != initial.device):
            raise ValueError("control values must use the model's real dense device")
        validate_action_segments(controls, query_duration=duration)
        if controls.control_spec.action_dim != self.config.action_dim:
            raise ValueError("control action dimension must match dynamics")
        for b, count in enumerate(controls.n_segments):
            n = int(count)
            if n and (controls.starts[b, 0] != 0
                      or not torch.equal(controls.starts[b, 1:n], controls.ends[b, :n-1])
                      or controls.ends[b, n-1] != controls.duration[b]):
                raise ValueError("effective raw segments must strictly cover [0,duration) without gap or overlap")
        time = torch.zeros_like(duration)
        clipped = clip_action_segments(controls, start=time, end=duration)
        if not torch.equal(clipped.duration, duration):
            raise ValueError("clipped duration must equal requested duration exactly")
        if type(response_propagation) is not bool:
            raise TypeError("response_propagation must be bool")
        if response is not None:
            if (not isinstance(response, Tensor) or response.shape != initial.shape or response.dtype != initial.dtype
                    or response.device != initial.device or not torch.isfinite(response).all()):
                raise ValueError("response must be a finite tensor with the shape, dtype and device of initial")
        elif not response_propagation:
            raise ValueError("response_propagation applies only when a response state is given")
        current = initial
        n_steps = torch.zeros((batch,), dtype=torch.int64, device="cpu")
        steps = []
        max_step = float(config.max_step)
        # PERF1: the clipped path does not change inside this loop; next_step_schedule / action_at validated and aligned
        # it again on every step. Now once, on the first step, with the same checks in the same order (same errors)
        schedule_path = action_path = None
        while (time < duration).any():
            if schedule_path is None:
                if not math.isfinite(max_step):
                    raise ValueError("max_step is nonfinite")
                if max_step <= 0:
                    raise ValueError("max_step must be positive")
                schedule_path = _canonical(clipped, duration, check_values=False)
                schedule_query = _bounded_all(duration, clipped.duration)
            schedule = _next_step_schedule(clipped, schedule_path, schedule_query, time=time, max_step=max_step)
            if not torch.equal(schedule.time, time) or not torch.equal(schedule.active, time < duration):
                raise ValueError("schedule must preserve the actual clock and remaining positive intervals")
            indices = torch.nonzero(schedule.active).flatten()
            model_indices = indices.to(device=initial.device)
            start = time.index_select(0, indices)
            delta = schedule.delta.index_select(0, indices)
            segment = schedule.segment_index.index_select(0, indices)
            next_time = start+delta
            boundary = torch.minimum(clipped.ends[indices, segment], duration.index_select(0, indices))
            tolerance = config.endpoint_rtol*torch.maximum(torch.ones_like(boundary),
                torch.maximum(duration.index_select(0, indices).abs(), boundary.abs()))
            if ((delta <= 0).any() or (next_time <= start).any()
                    or (next_time > boundary+tolerance).any()):
                raise ValueError("positive integration step must advance without crossing a boundary")
            # 只向下修正已经发生的舍入越界，不向前跳过边界前的正剩余区间。
            next_time = torch.minimum(next_time, boundary)
            if (next_time <= start).any():
                raise ValueError("positive integration interval cannot be represented")
            if action_path is None:
                action_path = _canonical(clipped)
            action = _action_at(clipped, action_path, time=schedule.time, active=schedule.active).index_select(0, model_indices)
            active_context = self.select_context(context, model_indices)
            if context.scene is not None and context.scene.module.time:
                # CTX 时间输入：在这一子步起点的绝对时刻 t0 + start 重算 A 和 s_G、s_B（分段常值，和 B(Y_t) 每步重算同一阶）
                active_context = self.at_time(active_context, start)
            before = current.index_select(0, model_indices)
            if self.transport_mode:
                # TRN：Strang 分裂 T_{Δ/2} ∘ EE_Δ ∘ T_{Δ/2}，同一步的动作（模块说明）；trace 的 before 是搬运前的状态，
                # ee_before 是中间那次指数欧拉的起点，rhs、propagator 在它上面算，result.coefficients 是整步之后的状态
                half = delta/2
                moved = self.apply_transport(before, action, active_context, half)
                ee_before = moved
                result = self.exponential_euler_step(moved, action, active_context, delta=delta, config=config)
                result = StepResult(self.apply_transport(result.coefficients, action, active_context, half), result.rhs,
                                    result.propagator)
            else:
                ee_before = before
                result = self.exponential_euler_step(before, action, active_context, delta=delta, config=config)
            current = current.index_copy(0, model_indices, result.coefficients)
            if response is not None:
                # B1：同一步的 E、H 和 f = action_linear（模块说明）；不读状态，所以对动作严格线性
                forcing = result.rhs.action_linear
                previous = response.index_select(0, model_indices)
                if response_propagation:
                    advanced = self.propagate_response(previous, forcing, result.propagator)
                else:
                    advanced = previous+delta.to(device=forcing.device, dtype=forcing.dtype)[:, None, None]*forcing
                if not torch.isfinite(advanced).all():
                    raise ValueError("action response must stay finite")
                response = response.index_copy(0, model_indices, advanced)
            time = time.index_copy(0, indices, next_time)
            n_steps = n_steps+schedule.active.to(dtype=torch.int64)
            if collect_trace:
                steps.append(IntegrationStep(indices, start, delta, segment, before, ee_before, result))
        if not torch.equal(time, duration):
            raise ValueError("actual integration clock must reach the original requested duration")
        return IntegrationResult(current, n_steps, tuple(steps), response)

    def action_residual(self, coefficients: Tensor, action: Tensor) -> Tensor:
        """M_a：当前 C [B,K,64] 与已知 a [B,m]→[B,K,64] 系数/周期。

        同模型有限 float32，动作单位见控制协议，仅沿 K 共享，不广播 batch。
        [C,a] 经 Linear→SiLU→Linear，保留 C/a/四参数梯度；动作梯度沿 K 累加。
        无输出激活或零动作门控，M_a(C,0) 可非零；不乘时长、加 C/Ba/注意力。
        """
        for layer in (self.action_residual_net[0], self.action_residual_net[2]):
            _validate_model_tensor(coefficients, layer, "coefficients")
            _validate_model_tensor(action, layer, "action")
            for parameter in (layer.weight, layer.bias):
                if parameter.is_nested or parameter.layout != torch.strided or not torch.isfinite(parameter).all():
                    raise ValueError("action residual parameters must be dense finite float32")
        if coefficients.ndim != 3 or coefficients.shape[0] < 1 or coefficients.shape[1] < 1 or coefficients.shape[2] != 64:
            raise ValueError("coefficients must have shape [positive B, positive K, 64]")
        if action.shape != (coefficients.shape[0], self.config.action_dim):
            raise ValueError("action must have shape [matching B, action_dim]")
        features = torch.cat((coefficients, action.unsqueeze(1).expand(-1, coefficients.shape[1], -1)), dim=-1)
        result = self.action_residual_net(features)
        if result.dtype != torch.float32 or not torch.isfinite(result).all():
            raise ValueError("action residual must be finite float32")
        return result

    def sparse_attention(self, total_scores: Tensor, value: Tensor) -> SparseAttentionResult:
        """逐行稳定 top-r→选中槽 softmax→来源 value 加权和。

        scores [B,K,K] 无量纲，value [B,K,64] 为系数/周期，同设备有限
        float32，允许非连续输入。r_eff=min(top_r,K)，稳定降序；完全并列
        时小来源列 j 优先，自身参与候选但不强制。仅从原分数 gather，不再
        除 sqrt(d_q)；Y_k=sum_l alpha_kl V_j，不建立稠密权重。
        索引离散，未选分数梯度为0，r_eff=1 的分数零梯度合法；共享值梯度累加。
        """
        for name, tensor in (("total_scores", total_scores), ("value", value)):
            if not isinstance(tensor, Tensor):
                raise TypeError(f"{name} must be a tensor")
            if tensor.is_nested or tensor.layout != torch.strided or tensor.is_meta:
                raise ValueError(f"{name} must use a real dense device, not meta")
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError(f"{name} must contain finite float32 values")
        if total_scores.ndim != 3 or total_scores.shape[0] < 1 or total_scores.shape[1] < 1 or total_scores.shape[2] != total_scores.shape[1]:
            raise ValueError("total_scores must have shape [positive B, positive K, K]")
        batch, modes, _ = total_scores.shape
        if value.shape != (batch, modes, 64):
            raise ValueError("value must have shape [matching B, matching K, 64]")
        if value.device != total_scores.device:
            raise ValueError("total_scores and value must share a device")
        neighbor_index = torch.argsort(total_scores, dim=-1, descending=True, stable=True)[..., :min(self.config.top_r, modes)]
        selected_scores = total_scores.gather(-1, neighbor_index)
        weights = torch.softmax(selected_scores, dim=-1)
        batch_index = torch.arange(batch, device=value.device, dtype=torch.int64)[:, None, None]
        selected_value = value[batch_index, neighbor_index]
        aggregate = (weights.unsqueeze(-1)*selected_value).sum(dim=-2)
        if any(tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()
               for tensor in (selected_scores, weights, aggregate)):
            raise ValueError("sparse attention outputs must be finite float32")
        return SparseAttentionResult(neighbor_index, selected_scores, weights, aggregate)

    def spatial_descriptors(self, basis: Tensor, coords: Tensor) -> SpatialDescriptors:
        """Psi [B,N,K] 与 coords [N,2]→五矩、绝对重叠和有序16维特征。

        同模型有限 float32 无梯度常量，1<=K<=N；coords 在 [0,1] 并逐 token
        对应 Psi。p=Psi²，mu=sum_i p_i[x,y,x²,y²,xy]，rho=abs(Psi)^T abs(Psi)。
        不物化 [B,N,K,K]，不换成正交内积；按接收 k、候选 j 拼
        [mu_k,mu_j,abs差,rho]。不 QR、加度/面积权或 sqrt(N)；不保证重根旋转不变。
        """
        for name, value in (("basis", basis), ("coords", coords)):
            _validate_model_tensor(value, self.spatial_bias_net[0], name)
            if value.requires_grad:
                raise ValueError(f"{name} must be constant without gradients")
        if basis.ndim != 3 or basis.shape[0] < 1 or basis.shape[1] < 1 or not 1 <= basis.shape[2] <= basis.shape[1]:
            raise ValueError("basis must have shape [positive B, positive N, 1 <= K <= N]")
        if coords.shape != (basis.shape[1], 2) or (coords < 0).any() or (coords > 1).any():
            raise ValueError("coords must have shape [N,2] with values in [0,1]")
        x, y = coords.unbind(dim=-1)
        coordinate_features = torch.stack((x, y, x.square(), y.square(), x*y), dim=-1)
        moments = basis.square().transpose(1, 2)@coordinate_features
        absolute_basis = basis.abs()
        overlap = absolute_basis.transpose(1, 2)@absolute_basis
        modes = basis.shape[2]
        receiver = moments.unsqueeze(2).expand(-1, -1, modes, -1)
        candidate = moments.unsqueeze(1).expand(-1, modes, -1, -1)
        pair_features = torch.cat((receiver, candidate, (receiver-candidate).abs(), overlap.unsqueeze(-1)), dim=-1)
        if any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in (moments, overlap, pair_features)):
            raise ValueError("spatial descriptors must be finite float32")
        return SpatialDescriptors(moments, overlap, pair_features)

    def spatial_bias(self, descriptors: SpatialDescriptors) -> Tensor:
        """固定 pair_features [B,K,K,16] 经共享16→32→1 SiLU 得 b_x [B,K,K]。

        完整描述子为同模型有限 float32 无梯度；有序 mu_k/mu_j 允许非对称、
        负值与非零对角，不归一化。仅移末单通道轴，保留 B=K=1；四参数求导。
        """
        if not isinstance(descriptors, SpatialDescriptors):
            raise TypeError("descriptors must be SpatialDescriptors")
        for layer in (self.spatial_bias_net[0], self.spatial_bias_net[2]):
            for name in ("moments", "overlap", "pair_features"):
                value = getattr(descriptors, name)
                _validate_model_tensor(value, layer, name)
                if value.requires_grad:
                    raise ValueError(f"{name} must be constant without gradients")
            for parameter in (layer.weight, layer.bias):
                if parameter.is_nested or parameter.layout != torch.strided or not torch.isfinite(parameter).all():
                    raise ValueError("spatial bias parameters must be dense finite float32")
        moments, overlap, features = descriptors.moments, descriptors.overlap, descriptors.pair_features
        if moments.ndim != 3 or moments.shape[0] < 1 or moments.shape[1] < 1 or moments.shape[2] != 5:
            raise ValueError("moments must have shape [positive B, positive K, 5]")
        batch, modes = moments.shape[:2]
        if overlap.shape != (batch, modes, modes) or features.shape != (batch, modes, modes, 16):
            raise ValueError("overlap/pair_features must have matching shapes [B,K,K]/[B,K,K,16]")
        bias = self.spatial_bias_net(features).squeeze(-1)
        if bias.dtype != torch.float32 or not torch.isfinite(bias).all():
            raise ValueError("spatial bias must be finite float32")
        return bias

    def spectral_bias(self, eigenvalues: Tensor) -> Tensor:
        """lambda [B,K]→[lambda_k,lambda_j,abs差]→b_lambda [B,K,K]。

        谱为同模型有限无梯度 float32；误传可训练 lambda 直接报错。
        共享3→32→1 SiLU，参数求导，不向 eig/P_in 反传。仅移末单通道轴，
        保留 B=K=1；不排序/裁剪原谱或归一化分数，允许负值、非对称与非零对角。
        """
        for layer in (self.spectral_bias_net[0], self.spectral_bias_net[2]):
            _validate_model_tensor(eigenvalues, layer, "eigenvalues")
            for parameter in (layer.weight, layer.bias):
                if parameter.is_nested or parameter.layout != torch.strided or not torch.isfinite(parameter).all():
                    raise ValueError("spectral bias parameters must be dense finite float32")
        if eigenvalues.ndim != 2 or eigenvalues.shape[0] < 1 or eigenvalues.shape[1] < 1:
            raise ValueError("eigenvalues must have shape [positive B, positive K]")
        if eigenvalues.requires_grad:
            raise ValueError("eigenvalues must be constants without gradients from C04")
        modes = eigenvalues.shape[1]
        receiver = eigenvalues.unsqueeze(2).expand(-1, -1, modes)
        candidate = eigenvalues.unsqueeze(1).expand(-1, modes, -1)
        features = torch.stack((receiver, candidate, (receiver-candidate).abs()), dim=-1)
        bias = self.spectral_bias_net(features).squeeze(-1)
        if bias.dtype != torch.float32 or not torch.isfinite(bias).all():
            raise ValueError("spectral bias must be finite float32")
        return bias

    def content_terms(self, coefficients: Tensor) -> ContentTerms:
        """当前 C [B,K,64]→q/key [B,K,32]、v [B,K,64] 与 q key^T/sqrt(32)。

        同模型有限 float32，允许非连续输入与无梯度推理；保留 C/投影权重梯度。
        分数 [B,K,K] 无量纲，允许负值、非对称、非零对角，不加偏置或 softmax。
        """
        if not isinstance(coefficients, Tensor):
            raise TypeError("coefficients must be a tensor")
        projections = ((self.q_proj, 32), (self.k_proj, 32), (self.v_proj, 64))
        for name, value in (("coefficients", coefficients),
                            *(("content weight", layer.weight) for layer, _ in projections)):
            if value.is_nested or value.layout != torch.strided or value.is_meta:
                raise ValueError(f"{name} must use a real dense device, not meta")
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain finite float32 values")
            if value.device != coefficients.device:
                raise ValueError("coefficients and content weights must share a device")
        if coefficients.ndim != 3 or coefficients.shape[0] < 1 or coefficients.shape[1] < 1 or coefficients.shape[2] != 64:
            raise ValueError("coefficients must have shape [positive B, positive K, 64]")
        if any(layer.weight.shape != (width, 64) or layer.bias is not None for layer, width in projections):
            raise ValueError("content projections must use the registered weight shapes without bias")
        query = self.q_proj(coefficients)
        key = self.k_proj(coefficients)
        value = self.v_proj(coefficients)
        if any(result.dtype != torch.float32 or not torch.isfinite(result).all() for result in (query, key, value)):
            raise ValueError("content projections must be finite float32")
        scores = torch.bmm(query, key.transpose(1, 2))/math.sqrt(self.config.query_dim)
        if scores.dtype != torch.float32 or not torch.isfinite(scores).all():
            raise ValueError("content scores must be finite float32")
        return ContentTerms(query, key, value, scores)

    def pool_context(self, x: Tensor) -> Tensor:
        """X [B,N,64]→g [B,64]，仅沿 token 轴取算术均值。

        X 为同模型有限 float32；当前起点或预测反馈均可，不 detach X/g。
        固定均值反向 dX=J/N；参数跨网格共享不保证空间重采样一致。
        """
        _validate_model_tensor(x, self.condition_trunk[0], "x")
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1 or x.shape[2] != self.config.dynamic_dim:
            raise ValueError("x must have shape [positive B, positive N, dynamic_dim]")
        pooled = x.mean(dim=1)
        if pooled.dtype != torch.float32 or not torch.isfinite(pooled).all():
            raise ValueError("pooled context must be finite float32")
        return pooled

    def _condition_features(self, eigenvalues: Tensor, pooled: Tensor) -> Tensor:
        """lambda [B,K] 与 g [B,64]→H [B,K,64]，H=SiLU(W[lambda,g]+b)。

        同模型有限 float32、严格 B 匹配；lambda 无梯度，g 仅沿 K 展开。
        保留 g/参数梯度，不把 k/K/网格/动作/时长加入条件。
        """
        _validate_model_tensor(eigenvalues, self.condition_trunk[0], "eigenvalues")
        _validate_model_tensor(pooled, self.condition_trunk[0], "pooled")
        if eigenvalues.ndim != 2 or eigenvalues.shape[0] < 1 or eigenvalues.shape[1] < 1:
            raise ValueError("eigenvalues must have shape [positive B, positive K]")
        if pooled.ndim != 2 or pooled.shape != (eigenvalues.shape[0], self.config.dynamic_dim):
            raise ValueError("pooled must have shape [matching B, dynamic_dim]")
        if eigenvalues.requires_grad:
            raise ValueError("eigenvalues must be constants without gradients from C04")
        # 仅沿模态轴复用本样本上下文，不混合batch或引入模态编号。
        inputs = torch.cat((eigenvalues.unsqueeze(-1), pooled.unsqueeze(1).expand(-1, eigenvalues.shape[1], -1)), dim=-1)
        features = self.condition_trunk(inputs)
        if features.dtype != torch.float32 or not torch.isfinite(features).all():
            raise ValueError("condition features must be finite float32")
        return features

    def _condition_free(self, eigenvalues: Tensor, pooled: Tensor, gamma0: Tensor | None = None) -> _FreeCoefficients:
        """式9/10：lambda/g 经共享 H 生成32个同模态阻尼旋转块。

        输入同模型有限 float32，lambda [B,K] 无梯度、g [B,64] 保留梯度。
        gamma=softplus(raw_gamma)>=0，omega 有符号，A=[[-gamma,-omega],
        [omega,-gamma]]，率单位周期^-1。保留干路/双头图，不调用 B 头；
        极负 raw 导致 gamma 下溢为0合法；不加阻尼下限（BE 时另加 γ₀，见 _free_from_features）。
        """
        features = self._condition_features(eigenvalues, pooled)
        return self._free_from_features(features, gamma0)

    def _free_from_features(self, features: Tensor, gamma0: Tensor | None = None) -> _FreeCoefficients:
        """从共享 H [B,K,64] 依次计算 raw_gamma、softplus、omega 与式9/10的 A。

        H 为已验证模型 float32，保留 H/双头梯度；不计算干路或 B。BE：gamma0（0 维张量）给出时 gamma = gamma0 + softplus(raw)。
        """
        _validate_model_tensor(features, self.gamma_head, "gamma head features")
        _validate_model_tensor(features, self.omega_head, "omega head features")
        raw_gamma = self.gamma_head(features)
        gamma = torch.nn.functional.softplus(raw_gamma)
        if gamma0 is not None:              # BE：所有阻尼不小于 γ₀（关时不做这一步）
            gamma = gamma+gamma0
        omega = self.omega_head(features)
        a_blocks = torch.stack((torch.stack((-gamma, -omega), dim=-1),
                                torch.stack((omega, -gamma), dim=-1)), dim=-2)
        if any(value.dtype != torch.float32 or not torch.isfinite(value).all()
               for value in (raw_gamma, gamma, omega, a_blocks)):
            raise ValueError("free coefficients must be finite float32")
        return _FreeCoefficients(raw_gamma, gamma, omega, a_blocks)

    def condition(self, eigenvalues: Tensor, pooled: Tensor) -> ConditionedCoefficients:
        """lambda [B,K]、g [B,64] 经唯一共享 H 生成同次 A/B。

        同模型有限 float32，lambda 无梯度，g 保留梯度；B_flat 按 c*m+d
        还原 [B,K,64,m]，不拼动作、时长或模态编号，不缓存上下文。
        """
        features = self._condition_features(eigenvalues, pooled)
        free = self._free_from_features(features)
        _validate_model_tensor(features, self.b_head, "B head features")
        b_flat = self.b_head(features)
        if b_flat.dtype != torch.float32 or not torch.isfinite(b_flat).all():
            raise ValueError("B coefficients must be finite float32")
        b_matrix = b_flat.reshape(*features.shape[:2], 64, self.config.action_dim)
        return ConditionedCoefficients(free.raw_gamma, free.gamma, free.omega, free.a_blocks, b_matrix)

    def action_rhs(self, action: Tensor, b_matrix: Tensor) -> Tensor:
        """式8：B [B,K,64,m] 与 a [B,m] 仅收缩动作轴，返回 Ba [B,K,64]。

        同设备有限 float32，允许非连续输入；动作仅沿 K 共享，保留 a/B 梯度。
        输出单位系数/周期；不乘时长、加 C、换算秒或缩放动作。
        """
        for name, value in (("action", action), ("b_matrix", b_matrix)):
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} must be a tensor")
            if value.is_nested or value.layout != torch.strided or value.is_meta:
                raise ValueError(f"{name} must use a real dense device, not meta")
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain finite float32 values")
        if action.ndim != 2 or action.shape[0] < 1 or action.shape[1] != self.config.action_dim:
            raise ValueError("action must have shape [positive B, action_dim]")
        if b_matrix.ndim != 4 or b_matrix.shape[:1] != action.shape[:1] or b_matrix.shape[1] < 1 or b_matrix.shape[2:] != (64, self.config.action_dim):
            raise ValueError("b_matrix must have shape [matching B, positive K, 64, action_dim]")
        if action.device != b_matrix.device:
            raise ValueError("action and b_matrix must share a device")
        result = torch.einsum("bkcd,bd->bkc", b_matrix, action)
        if result.dtype != torch.float32 or not torch.isfinite(result).all():
            raise ValueError("linear action contribution must be finite float32")
        return result

    def free_propagate(
        self,
        coefficients: Tensor,
        *,
        gamma: Tensor,
        omega: Tensor,
        duration: Tensor,
    ) -> Tensor:
        """式11：固定 A=-gamma I+omega J 的精确自由解 S_tau C。

        C [B,K,64]、gamma/omega [B,K,32] 同设备 float32，或均 CPU float64。
        gamma>=0，率单位周期^-1；duration 为无梯度 CPU float64 [B] 非负周期。
        率/时长转 double，a=exp(-gamma*tau)cos(omega*tau)、
        b=exp(-gamma*tau)sin(omega*tau)，转回 C 精度后逐对计算
        (c0',c1')=(a*c0-b*c1,b*c0+a*c1)，保留 C/两率梯度。
        零时长沿同闭式恒等；式12半群/式13非扩张仅适用于区间固定同组率，
        不推广为完整 raw Phi(0)=Z 或非线性稳定性。合法指数下溢允许，非有限量报错。
        """
        for name, value in (("coefficients", coefficients), ("gamma", gamma),
                            ("omega", omega), ("duration", duration)):
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} must be a tensor")
            if value.is_nested or value.layout != torch.strided or value.is_meta:
                raise ValueError(f"{name} must use a real dense device, not meta")
            if value.dtype not in (torch.float32, torch.float64):
                raise ValueError(f"{name} must be a real float32 or float64 tensor")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain finite values")
        if coefficients.ndim != 3 or coefficients.shape[0] < 1 or coefficients.shape[1] < 1 or coefficients.shape[2] != 64:
            raise ValueError("coefficients must have shape [positive B, positive K, 64]")
        if gamma.shape != (*coefficients.shape[:2], 32) or omega.shape != gamma.shape:
            raise ValueError("gamma and omega must have matching shape [B, K, 32]")
        if any(value.dtype != coefficients.dtype or value.device != coefficients.device for value in (gamma, omega)):
            raise ValueError("coefficients, gamma and omega must share dtype and device")
        if coefficients.dtype == torch.float64 and coefficients.device.type != "cpu":
            raise ValueError("float64 analytic propagation is supported only on CPU")
        if duration.device.type != "cpu" or duration.dtype != torch.float64 or duration.shape != coefficients.shape[:1]:
            raise ValueError("duration must be CPU float64 with shape [B]")
        if duration.requires_grad or (duration < 0).any() or (gamma < 0).any():
            raise ValueError("duration must be nonnegative without gradients and gamma must be nonnegative")
        time = duration.to(device=gamma.device).reshape(-1, 1, 1)
        damping = gamma.to(dtype=torch.float64)*time
        angle = omega.to(dtype=torch.float64)*time
        if not torch.isfinite(damping).all() or not torch.isfinite(angle).all():
            raise ValueError("float64 damping and angle products must be finite")
        decay = torch.exp(-damping)
        a = (decay*torch.cos(angle)).to(dtype=coefficients.dtype)
        b = (decay*torch.sin(angle)).to(dtype=coefficients.dtype)
        c0, c1 = coefficients[..., 0::2], coefficients[..., 1::2]
        result = torch.stack((a*c0-b*c1, b*c0+a*c1), dim=-1).flatten(start_dim=-2)
        if not torch.isfinite(result).all():
            raise ValueError("propagated coefficients must be finite")
        return result

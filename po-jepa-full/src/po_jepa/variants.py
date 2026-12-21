"""v7 可调数据集：在基础场景上叠加的“调节项”（导师 11/3：数据集作为贡献，能调节的地方更多）。

一个数据集 = 场景（系统）× 调节项 × 条数。调节项写成短字符串，例如
    double_well~gain=2,axes=x:2000      控制增益 2、只能推 x 方向（欠驱动）
    landscape~shape=ring:2000           势能地形族里的环形槽
    van_der_pol~mu=1.5,color=white:200  物理参数留出 + 外观留出
空调节项就是基础场景，与 v6/v7 试跑逐位一致。

调节项分五类：
- 物理参数（每个场景自己的，见 PARAMS）：如双势阱耦合与倾斜、Van der Pol 的 μ、粒子数、扩散系数；
  S21a 加通用的 process_noise 过程噪声（随机微分方程，只用于粒子类 ODE 场景）；
- 小球控制：gain 增益、axes 可推方向、segments 控制切换长度、zero 零动作比例、noise 执行噪声、delay 执行延迟；
  S21a 加 saturation 执行动作饱和；
- 观察：sigma 光点大小、color 颜色、background 背景、distractors 干扰物个数、pixel_noise 画面噪声；
  S21a 加 occluders 遮挡块、movers 会动的干扰光点；
- 数据采集（S21a）：policy 采集策略 random / goal / mixed；
- 场景族本身（landscape 的 shape）；
- 时间（S24a）：horizon 轨迹长度（控制 tick 数），32 = 原来的 33 帧，64、128 是长时程（65、129 帧）。
  S24b 时间采样：fps 帧率、jitter 帧时间抖动、exposure 曝光（运动模糊）、switch_offset 控制在两帧之间切换。
  这四项不改物理（switch_offset 除外，它改的是下达动作的切换时刻），只改在哪些时刻、怎样取画面（po_jepa.timing）。
- 空间（S24c）：resolution 输出分辨率、zoom 缩小、pan 相机平移、drift 相机缓慢漂移（po_jepa.camera）。只改画面，不改物理；
  相机视野始终包含整块画布（画布外是深色的 SURROUND），所以画面仍能看全状态，相机位置也能从一帧看出来。

模型看到的始终是“下达的”动作；执行噪声、延迟和饱和只作用在物理里（模型看不到），用来测鲁棒性。
除 occluders（被遮住时状态看不到，有意做成部分可观测）外，所有调节项都保持一阶、画面能看全状态（模型只看当前一帧）。
S23b 的五个二阶场景（SECOND_ORDER）本身不是一阶：画面只给位置，速度要由相邻两帧给出；调节项不改变这一点。
随机流：调节项不改变初始状态和动作抽样的随机种子（除非调节项本身改的是动作抽样：axes、segments、zero、policy），
因此同一编号的轨迹在不同调节项下可以配对比较。流号：0 初值、1 动作、2 预处理、3 静止干扰光点、4 像素噪声、
5 执行噪声；S21a 新增 6 过程噪声、7 遮挡块、8 会动的干扰光点、9 采集策略（目标点、探索噪声、mixed 的选择）。
S24a horizon 不用新的随机流：每个流按 tick 顺序抽，长轨迹只是接着抽下去，所以前 32 个 tick 的动作、噪声和画面
与 horizon=32（其余调节项相同）逐位相同（前缀一致，见 docs/segments/S24a.md §2）。
S24b 新增流 10 = 帧时间抖动，流 11 = 不在整 tick 上的帧的像素噪声（按帧号另起，见 po_jepa.timing）。
S24c 新增流 12 = 相机（pan 的方向角）。
- 编码（S25b）：tubelet = dup（默认，同一帧复制两份，v7 的编码）或 pair（第 t−1、t 帧按时间顺序组成 V-JEPA 2 的 tubelet，
  特征里带速度）。只改 tools/encode_v7.py 怎样把画面送进冻结编码器，不改物理、动作、画面和任何随机流：同一编号的轨迹
  在 pair 和 dup 下的状态、画面逐位相同。pair 只用于二阶场景（SECOND_ORDER；S22 探针 2026-11-19：单摆 θ̇ 的 R²
  pair 0.962、dup 0.003）。它是调节项而不是二阶场景的默认，是因为缓存读取（runtime/cache.py，SHA 被钉住）按调节项字符串
  核缓存：写成调节项后 pair 与 dup 的特征目录、结果目录自动分开，互相读不到（docs/segments/S25b.md §2）。
  S25b3：pair 可以和时间采样、空间采样一起用，前一帧始终是 0.25 s（1 tick）前的画面（不是视频流里的上一帧）；
  时间采样下前一帧另画（po_jepa.timing.pair_frames），新增流 13 = 前一帧落在既不是整 tick、也不是任何一帧时刻上时的像素噪声。
- 编码器（ENC21，2026-12-16，docs/segments/ENC21.md）：encoder = vjepa2（默认，冻结 V-JEPA 2 ViT-g，runtime/cache.CHECKPOINT_SHA）
  或 vjepa21（冻结 V-JEPA 2.1 ViT-g，po_jepa.encoders）。和 tubelet 一样只改 tools/encode_v7.py 用哪个冻结编码器，不改物理、
  动作、画面和任何随机流；写成调节项是同一个理由：缓存读取按调节项字符串核缓存，2.1 与 V-JEPA 2 的特征目录、结果目录、
  标定自动分开，互相读不到。默认值不写进规范字符串，所以 V-JEPA 2 的数据集串、目录和缓存逐位不变。is_default 不看 encoder
  （它只决定画面走原实现还是可调实现，和编码器无关）。tubelet 规则不变：一阶场景单帧复制，二阶场景写 tubelet=pair。
"""
from dataclasses import dataclass, field, fields, replace
import functools
import math

import numpy as np

from .physlaw import core as _law

# 每个场景可调的物理参数：名字 → (默认值, 允许范围)
PARAMS = {
    # PRAND（2026-12-16）：双井方程 ẋ = a1·x − a3·x³ − coupling·y + tilt + drive·u_x，ẏ = −k_y·y − coupling·x + drive·u_y
    # 每一项的系数都成了参数（默认 1 = 原式，乘 1.0 逐位不变）；drive 是动作驱动强度（场景物理常数，同 landscape），不是执行增益 gain
    # CTX（2026-12-15，统一方案 §4.6 时间开关的阳性对照）：tilt_drift 是倾斜随时间慢变的幅度 A，tilt(t) = tilt + A·sin(2πt/8 s)
    # （t 从轨迹起点算，一整条 32 tick 轨迹正好一个周期），默认 0 = 不变（数值逐位不变，见 systems.DoubleWell.vfield_at）。
    # 放在最后；prand 的抽样顺序按 PRAND 表，不看这里的顺序
    "double_well": {"coupling": (.25, (0., .6)), "tilt": (0., (-.3, .3)), "a1": (1., (.25, 3.)), "a3": (1., (.25, 3.)),
                    "k_y": (1., (.25, 3.)), "drive": (1., (.25, 12.)), "tilt_drift": (0., (0., .3))},
    "van_der_pol": {"mu": (.5, (.1, 1.5))},
    "multi_particle": {"n": (3, (1, 5)), "repulsion": (1.5, (0., 3.)), "trap": (.5, (.2, 1.)), "drive": (1., (.25, 4.))},
    "advection_diffusion": {"diffusion": (2e-4, (0., 2e-3)), "flow": (.4, (.1, 1.)), "blobs": (3, (1, 5))},
    # 2026-12-05 场景修正：depth 下限 0.25 → 0.05（基础场景改成 depth=0.25，P2 要到 0.0625）；drive 是动作驱动强度
    # （dq/dt 里 u 的系数，场景自己的物理常数，和 advection_diffusion 的 flow 同一类；不是 P4 的执行增益 gain），默认 1 = 原式
    "landscape": {"depth": (1., (.05, 3.)), "drive": (1., (.25, 4.))},
    # S20b：v8 新场景（物理与渲染在 po_jepa.new_systems，那里的 PARAMS 就是这两项；范围的依据见 docs/segments/S20a.md §2）
    "gray_scott": {"feed": (.04, (.035, .05)), "kill": (.06, (.0595, .063)), "inject": (.05, (0., .2))},
    # PRAND：push 加 stiffness（接触刚度，原常数 Push.STIFF = 150）和 drive（推杆速度系数，乘原常数 Push.SPEED = 2）
    "push": {"mu_s": (.3, (0., 1.)), "slope": (0., (0., .6)), "slope_dir": (0., (-180., 180.)), "size": (.8, (.4, 1.2)),
             "stiffness": (150., (50., 600.)), "drive": (1., (.25, 4.))},
    # S23b：二阶场景（物理与渲染在 po_jepa.second_order，那里的 PARAMS 就是这五项；范围的依据见 docs/segments/S23a.md §3）
    # PRAND：二阶场景的 drive 乘各自的动作常数 K（单摆 4、小车摆 1.5、弹球 1.5；波动是激振源速度 SPEED = 0.4），默认 1 = 原式；
    # 小车摆另加 gravity（原常数 G = 9.81）和 pole_damping（原常数 POLE_DAMPING = 0.1 s⁻¹）
    # V14-integ-dyn（2026-12-18）：schedule=v14 的慢摆（g/l 0.5–1.3、drive 0.2–0.6，PRAND_V14）落在原允许范围外，允许范围下限放宽到
    # g/l 0.5、drive 0.2（只放宽允许范围，默认值和已有数据集逐位不变）
    "pendulum": {"g_over_l": (9.81, (.5, 16.)), "damping": (.2, (0., 1.)), "drive": (1., (.2, 4.))},
    "bouncing_balls": {"n": (3, (1, 5)), "restitution": (.9, (.5, 1.)), "drag": (.2, (0., 1.)), "drive": (1., (.25, 4.))},
    "wave": {"speed": (.15, (.08, .3)), "damping": (.1, (0., .5)), "load": (.25, (0., .4)), "drive": (1., (.25, 2.5))},
    "cart_pole": {"length": (1., (.6, 1.4)), "mass_ratio": (.3, (.1, 1.)), "friction": (.5, (0., 1.)), "gravity": (9.81, (2., 20.)),
                  "pole_damping": (.1, (0., 1.)), "drive": (1., (.25, 4.))},
    # 2026-12-05：spring_chain 加 drive（第 0 个质点加速度里动作项 K·drive·u），默认 1 = 原式
    # PRAND：damping 上限 0.5 → 1、drive 上限 4 → 6（逐轨迹范围要更宽才看得出；只放宽允许范围，默认值和已有数据集不变）
    "spring_chain": {"n": (4, (2, 6)), "stiffness": (16., (9., 25.)), "damping": (.1, (0., 1.)), "drive": (1., (.25, 6.))},
    # TT2：MuJoCo 桌面沙盒（物理与渲染在 po_jepa.tabletop）。物理参数每条轨迹自己抽（质量、摩擦、恢复系数……），不是数据集级的
    # 调节项；数据集级只有场景族 family、成对样本 pairs、编码 tubelet 和编码器 encoder（见 TABLETOP_KNOBS）
    "tabletop": {},
    # DSET1：规律审计系统（po_jepa.physlaw）。每一项系数都逐轨迹随机抽（physlaw.core.draw_params，流 16），没有数据集级的
    # 物理参数调节项；数据集级只有 LAW_KNOBS
    **{name: {} for name in _law.IMPLEMENTED},
}
SHAPES = ("multi_well", "ring", "periodic", "obstacles")
COLORS = {"orange": (230., 150., 50.), "white": (235., 235., 235.), "green": (80., 200., 90.), "blue": (70., 120., 235.)}
BACKGROUNDS = ("grid", "plain", "checker", "noise")
SEGMENT_SETS = {"148": (1, 4, 8), "1": (1,), "2": (2,), "4": (4,), "8": (8,)}
POLICIES = ("random", "goal", "mixed")
SCHEDULES = ("v13", "v14")     # DSET3：动作协议版本（schedule=v13）；V14-integ-dyn：数据规格 v1.4（schedule=v14，见 po_jepa.v14_scenes）
SCHEDULE_HORIZON = 64           # schedule=v13 / v14 的轨迹长度（r10 §2：64 tick，上下文 32）
# V14-integ-dyn（2026-12-18）：schedule=v14 只用于这三个主场景（v1.4 模型、v1.4 排程行、逐轨迹系数、生成后验收）
V14_SCHEDULE_SYSTEMS = ("double_well", "pendulum", "bouncing_balls")
# schedule=v13 可用的主场景：双井、摆和经典九场景（physics_exam_classical.SCENES）。规律审计系统 M1–M3 不走这个调节项，
# 走 spec=3（physlaw.core.commanded 按规格版本切到 physlaw.schedule）
# DSET3 S8：三张卡片（2026-12-17 预演后）各对应一个开关。Jerry 2026-12-17 10:20 UTC 定 D1 = C、D2 = A、D3 = A；11:25 UTC 按“最小也要学得出来”把 D1 改回 A（力调大，S6 只报，
# 可读上限改由实测定；数据规格 v1.4 另行加大最小推力）。改一个字母就切换，
# 说明见 redesign/dryrun/2026-12-17_S8-decisions.md。
#   D1（双井 drive 与 S6 16 像素线）：A = 双井 [3,12]（Jerry 01:03 定的），S6 降为诊断；B = 双井回 [1,4]；
#       C = S6 保持硬门槛：双井 [1,3.5]，单摆改成慢的小摆（g/l [0.5,1.3]、drive [0.1,0.4]、初角 ±0.6 rad、初角速度 ±0.5 rad/s）
#   D3（push 的朝目标推）：A = push 也用 v1.3 开环协议；B = push 不进 v1.3（保持旧版）
#   D2（判法修订）不改数据，开关在 tools/dset_v13_gates.py
V13_CHOICES = {"D1": "A", "D3": "A"}
_SCHEDULE_SYSTEMS_ALL = ("double_well", "pendulum", "van_der_pol", "multi_particle", "landscape", "push", "bouncing_balls",
                         "cart_pole", "spring_chain")
def _schedule_systems(d3: str) -> tuple:
    assert d3 in ("A", "B")
    return tuple(s for s in _SCHEDULE_SYSTEMS_ALL if not (s == "push" and d3 == "B"))


SCHEDULE_SYSTEMS = _schedule_systems(V13_CHOICES["D3"])
# D1 = C 的慢小摆超出单摆现有的允许范围（g/l ≥ 4、drive ≥ 0.25）；只有选 C 时才就地放宽（g/l 下限 0.4、drive 下限 0.08，默认值不变；
# 就地改内层 dict，second_order.PARAMS 是同一个对象）。选 A、B 时 PARAMS 与原来逐项相同
_PARAMS_V13_WIDEN = {"A": {}, "B": {}, "C": {"pendulum": {"g_over_l": (9.81, (.4, 16.)), "drive": (1., (.08, 4.))}}}
for _system, _ranges in _PARAMS_V13_WIDEN[V13_CHOICES["D1"]].items():
    PARAMS[_system].update(_ranges)
HORIZONS = (32, 64, 128)       # S24a：轨迹的控制 tick 数（帧数 = horizon+1；二阶场景另多 t = −1 一帧）
# S24b 时间采样（docs/segments/S24b.md）
FPS = (2, 4, 8, 16)             # 帧率；4 = 原来的每 tick 一帧。帧数 = horizon·fps/4 + 1
SWITCH_OFFSETS = (0., .25, .5, .75)   # 下达动作的段边界整体往后挪多少 tick（1/4 tick 的整数倍）
JITTER_MAX = .4                 # 帧时间抖动上限（帧间隔的比例；< 0.5 保证帧时间严格递增）
# S24c 空间采样（docs/segments/S24c.md）
RESOLUTIONS = (192, 256, 320, 384)   # 输出边长（像素）；视野不变，V-JEPA 2 的 16 像素 patch 对应 12/16/20/24 网格
ZOOM_MIN = .5                   # zoom ∈ [0.5, 1]：只缩小（视野始终包含整块画布，画面能看全状态）
DRIFT_MAX = .5                  # rad/s：相机绕画布中心转的角速度上限（一圈 ≥ 12.6 s ≈ 50 tick，“缓慢”）
# S21a：只对 ODE 粒子类场景（状态是 RK4 积分的向量、受控点是状态前两维）成立的调节项不适用的场景
FIELD_SYSTEMS = ("advection_diffusion", "gray_scott", "wave")   # 场方程：没有光点（wave 是 S23b 加的）
# S23b：二阶场景（一帧看不到速度；数据集仍是 33 帧，34 帧见 systems.SecondOrderSystem.frames_with_prev）
SECOND_ORDER = ("pendulum", "bouncing_balls", "wave", "cart_pole", "spring_chain")
NOT_ODE = ("advection_diffusion", "gray_scott", "push")+SECOND_ORDER   # 不走 System.variant_trajectory 的 RK4（过程噪声）
NO_SIGMA = ("bouncing_balls",)                                  # S23b：有光点但不是高斯光点（有物理半径的圆盘），sigma 不适用
# S25b 编码：送进 V-JEPA 2 tubelet（两帧一组）的两帧。dup = 同一帧复制两份；pair = (第 t−1 帧, 第 t 帧)，只用于二阶场景
TUBELETS = ("dup", "pair")
# TT2：MuJoCo 桌面沙盒（docs/segments/TT2.md）。它也是二阶的（一帧看不到速度），能用 tubelet=pair，但不放进 SECOND_ORDER：
# SECOND_ORDER 是 S23b 那 5 个场景的名单，读出口径（configuration.PX）、探针、规划、时间采样都按它分支，tabletop 一个都没接。
TABLETOP = "tabletop"
# 场景族（po_jepa.tabletop.FAMILIES 去掉 train；train 就是基础场景，不写 family）。各族只换一个因素（例外：TT4 起 ood_mass 的重物同时换质量和 μ），同一轨迹号其余抽样不变
TABLETOP_FAMILIES = ("ood_pair", "ood_count", "ood_mass", "ood_friction")
TABLETOP_KNOBS = ("family", "pairs", "tubelet", "encoder")   # tabletop 只接这四项；其余调节项在 MuJoCo 画面和动作上没有实现，直接报错
# ENC21：冻结编码器（po_jepa.encoders.REGISTRY 的键）；vjepa2 是默认（不写进规范字符串）
ENCODERS = ("vjepa2", "vjepa21")
PAIR_SYSTEMS = SECOND_ORDER+(TABLETOP,)          # tubelet=pair 可用的场景
# DSET1：规律审计系统只接这几项调节项。spec=1（规格版本，必写）、prand=train/combo/extrap（逐轨迹系数的抽样模式，必写）、
# tubelet（编码方式）、horizon（长时程）、worlds（世界数 K，只用于 L 档的数据量实验）、shape（几何 / 个数留出，见各系统 SHAPES）。
# 与 PAIR_SYSTEMS 分开：PAIR_SYSTEMS 是 S23b/TT2 场景的名单，读出口径、探针、规划按它分支，规律审计系统都还没接
LAW_SYSTEMS = _law.IMPLEMENTED
# P2（2026-12-20）：加 encoder（ENC21 的冻结编码器）：v1.4 的场景用 V-JEPA 2.1 编码（四系统预登记 §1.3 主编码器），默认 vjepa2
# 不写进规范字符串，所以已有的规律审计数据集串、目录、缓存逐位不变
LAW_KNOBS = ("spec", "prand", "tubelet", "horizon", "worlds", "shape", "encoder")


@dataclass(frozen=True)
class Variant:
    # 物理参数覆盖（场景相关），按名字排序存成元组，保证可哈希、可复现
    params: tuple = ()
    shape: str | None = None          # 只用于 landscape
    family: str | None = None         # TT2：只用于 tabletop，留出族（TABLETOP_FAMILIES）；None = train 族（基础场景）
    # TT8：只用于 tabletop 的 train 族。1 = 训练段加上 TT7 的成对样本分支（编号 tabletop.BRANCH_ID_BASE + 母轨迹号，
    # 每条被配对的训练母轨迹一条；Jerry 2026-12-17 19:09 卡 1 甲：只放进数据、损失不变、所有臂同一份数据）。验证段、测试段不变
    pairs: int = 0
    # 小球控制
    gain: float = 1.
    axes: str = "xy"                  # xy / x / y：只能推一个方向 = 欠驱动
    segments: str = "148"             # 控制段长度集合（tick）：148 = v6 的 1/4/8 随机；1/2/4/8 = 固定切换周期
    zero: float = .2                  # 零动作段比例
    noise: float = 0.                 # 执行噪声标准差（与 u 同单位，模型看不到）
    delay: int = 0                    # 执行延迟（tick，模型看不到）
    # 观察
    sigma: float | None = None        # 光点高斯 σ（像素），None = 场景默认
    color: str = "orange"
    background: str = "grid"
    distractors: int = 0              # 静止干扰光点个数（灰色，不受控制）
    pixel_noise: float = 0.           # 每帧独立高斯像素噪声标准差（0–255 刻度）
    # S21a 通用调节项（默认值 = 不起作用，基础场景和已有调节项逐位不变）
    process_noise: float = 0.         # 过程噪声 σ（状态单位/√秒）：dq = f dt + σ dW，随机流 6，只用于 ODE 粒子类场景
    saturation: float | None = None   # 执行动作按分量截断到 [−s, s]（在增益、执行噪声之后；模型看不到），None = 不截断
    occluders: int = 0                # 静止不透明遮挡块个数（48×48 像素，每条轨迹位置不同，随机流 7）
    movers: int = 0                   # 会动的干扰光点个数（绕画面中心匀速转，随机流 8；只看一帧就能推出下一步）
    policy: str = "random"            # 采集策略：random = v6 随机；goal = 朝目标（开环推算）；mixed = 每段各半
    # S24a 时间：轨迹长度（控制 tick 数）。32 = 原来的 33 帧；64、128 是长时程，前 33 帧与 32 逐位相同
    horizon: int = 32
    # S24b 时间采样（默认值 = 不起作用）。fps、jitter、exposure 只改取画面的时刻和方式，不改物理；switch_offset 改下达动作的切换时刻
    fps: int = 4                      # 帧率（帧/秒）：每 4/fps 个 tick 一帧
    jitter: float = 0.                # 帧时间抖动：中间各帧的时刻加 jitter·帧间隔·U(−1,1)（流 10），首尾两帧不动
    exposure: float = 0.              # 曝光时间（帧间隔的比例）：画面是 [t−E, t] 内等距若干时刻画面的平均（只用过去，不看未来）
    switch_offset: float = 0.         # 下达动作的段边界整体往后挪 switch_offset 个 tick（第一段变长、最后一段变短，取值不变）
    # S24c 空间采样（默认值 = 不起作用）。只改画面（po_jepa.camera），不改物理和动作
    resolution: int = 256             # 输出边长（像素），视野不变
    zoom: float = 1.                  # 每个世界单位的像素数相对默认的比例（≤ 1：缩小，画布四周露出 SURROUND）
    pan: float = 0.                   # 相机中心偏离画布中心的距离 / 缩小留出的余量（方向每条轨迹随机，流 12）；要 zoom < 1
    drift: float = 0.                 # 相机中心绕画布中心逆时针转的角速度（rad/s），半径就是 pan 给的偏移；要 pan > 0
    # S25b 编码（默认值 = v7 的单帧复制）。只改编码时送进 tubelet 的两帧，不改物理、动作、画面和随机流
    tubelet: str = "dup"              # dup / pair：pair = 第 t−1、t 帧（相隔 1 tick = 0.25 s）组成 tubelet，只用于二阶场景
    # PRAND（2026-12-16）：物理参数逐轨迹随机抽（见 PRAND 表和 trajectory_params）。None = 关（数据集级参数，与以前逐位相同）；
    # train = 训练分布（各参数在训练区间内独立抽，避开 PRAND_COMBOS 的组合角）；combo = 组合留出（某一对参数落在组合角）；
    # extrap = 区间外推（某一个参数落在外推区间，其余同 train）
    prand: str | None = None
    # ENC21 编码器（默认值 = V-JEPA 2）。只改 encode_v7 用哪个冻结编码器，不改物理、动作、画面和随机流
    encoder: str = "vjepa2"
    # DSET1（规律审计系统）：规格版本和世界数。hash=False：给已登记的 frozen dataclass 加字段时不改旧对象的 hash
    # （错误清单 2026-12-16 CTX2）；默认 None 时 format 不写，旧场景串逐位不变
    spec: int | None = field(default=None, hash=False)
    worlds: int | None = field(default=None, hash=False)
    # DSET3（数据集修订 v1.3，2026-12-17）：动作协议版本。None = 旧的随机分段（逐位不变）；v13 = physlaw.schedule 的六类实验协议
    # （A/A0/B/C/D/E，r10 §3），只用于主场景（SCHEDULE_SYSTEMS），horizon 必须是 64。hash=False 同上
    schedule: str | None = field(default=None, hash=False)

    def param(self, system: str, name: str):
        """数据集级的物理参数。PRAND 开着时逐轨迹抽的参数没有数据集级的值，直接报错（要用 trajectory_params）。"""
        if self.prand is not None and name in PRAND.get(system, {}):
            raise ValueError(f"{system} 的 {name} 是逐轨迹随机参数（prand={self.prand}）：没有数据集级的值，用 "
                             "variants.trajectory_params(system, v, trajectory_id)")
        default = PARAMS[system][name][0]
        return dict(self.params).get(name, default)

    @property
    def is_default(self) -> bool:
        """画面和物理是不是基础场景（走各场景原来的实现）。ENC21：不看 encoder，编码器不改画面和物理。"""
        return replace(self, encoder=Variant.encoder) == Variant()

    def changes_controls(self) -> bool:
        return (self.axes, self.segments, self.zero, self.policy) != ("xy", "148", .2, "random")

    def changes_execution(self) -> bool:
        return self.gain != 1. or self.noise != 0. or self.delay != 0 or self.saturation is not None

    def changes_timing(self) -> bool:
        """S24b：时间采样调节项（帧率、抖动、曝光、两帧之间切换）是否起作用。起作用时画面走 po_jepa.timing。"""
        return (self.fps, self.jitter, self.exposure, self.switch_offset) != (4, 0., 0., 0.)

    def changes_space(self) -> bool:
        """S24c：空间采样调节项（分辨率、缩放、相机平移和漂移）是否起作用。起作用时画面走 po_jepa.timing + po_jepa.camera。"""
        return (self.resolution, self.zoom, self.pan, self.drift) != (256, 1., 0., 0.)

    def resampled(self) -> bool:
        """画面是否走 po_jepa.timing（时间采样或空间采样起作用）。两者都不起作用时走各场景原来的画法（逐位不变）。"""
        return self.changes_timing() or self.changes_space()

    def changes_observation(self) -> bool:
        return ((self.sigma, self.color, self.background, self.distractors, self.pixel_noise, self.occluders, self.movers)
                != (None, "orange", "grid", 0, 0., 0, 0))


# ———————————————————— PRAND：物理参数逐轨迹随机抽（2026-12-16，排查报告 D2/D3） ————————————————————
# 每个场景方程里每一项的系数（几何量和物体个数除外：小车摆摆长、方块边长、弹球半径和个数 n 固定，Jerry 2026-12-15 定
# 几何量不进考卷参数表）在每条轨迹上从连续区间独立抽。随机流 16（熵 [1703, 1000+场景序号, 轨迹编号, 16]，不经过
# simulation.seed_entropy，所以和“当前数据集”无关），不碰初值（流 0）和动作（流 1、9）：同一编号在 prand 开、关和
# 三种模式下的初值、下达动作逐位相同，可以配对比较。
# 区间由 tools/prand_identifiability.py 的仿真器扫描定（docs/segments/PRAND.md §2）：每个参数在训练区间两端之间，
# 4 帧上下文里的位置差远大于感知底（约 2.3 像素），事件参数（恢复系数、静摩擦）除外，见 PRAND.md §4。
PRAND_MODES = ("train", "combo", "extrap")
PRAND_STREAM = 16
COMBO_QUANTILE = .25      # 组合角：两个参数都落在各自训练区间（按抽样刻度）靠指定一侧的 1/4


@dataclass(frozen=True)
class PrandRange:
    """一个参数的逐轨迹分布。训练区间 [lo, hi]；外推区间 [ext_lo, ext_hi] 与训练区间相接、在它的一侧（不重叠）。
    log = True 时按对数均匀抽（正的尺度系数），否则均匀抽（可以取 0 的项：阻尼、倾斜、耦合）。"""
    lo: float
    hi: float
    ext_lo: float | None      # None = 这个参数不做区间外推（例如方向角 slope_dir）
    ext_hi: float | None
    log: bool = True

    def value(self, u: float, extrap: bool = False) -> float:
        a, b = (self.ext_lo, self.ext_hi) if extrap else (self.lo, self.hi)
        if self.log:
            return float(math.exp(math.log(a)+(math.log(b)-math.log(a))*u))
        return float(a+(b-a)*u)


def _R(lo, hi, ext_lo, ext_hi, log=True):
    f = lambda x: None if x is None else float(x)
    return PrandRange(float(lo), float(hi), f(ext_lo), f(ext_hi), log)


# 场景 → {参数: 分布}。数值见 PRAND.md §2 的扫描表（脚本输出原样贴入）；改这里要重跑扫描。
PRAND = {
    "double_well": {"a1": _R(.6, 1.6, 1.6, 2.), "a3": _R(.6, 1.6, 1.6, 2.), "k_y": _R(.4, 2.5, 2.5, 3.),
                    "coupling": _R(0., .4, .4, .5, False), "tilt": _R(-.2, .2, .2, .28, False), "drive": _R(1., 4., .7, 1.)},
    "multi_particle": {"trap": _R(.3, .8, .8, 1.), "repulsion": _R(.5, 2.5, 2.5, 3.), "drive": _R(.7, 2.5, 2.5, 3.2)},
    "landscape": {"depth": _R(.15, .6, .6, .8), "drive": _R(1., 3., 3., 3.8)},
    "push": {"mu_s": _R(.1, .5, .5, .65, False), "slope": _R(0., .3, .3, .4, False), "slope_dir": _R(-180., 180., None, None, False),
             "drive": _R(.6, 1.6, 1.6, 2.)},
    "pendulum": {"g_over_l": _R(5., 13., 13., 16.), "damping": _R(0., .6, .6, .8, False), "drive": _R(.5, 2., 2., 2.6)},
    "cart_pole": {"mass_ratio": _R(.15, .6, .6, .8), "friction": _R(0., .8, .8, 1., False), "gravity": _R(5., 14., 14., 18.),
                  "pole_damping": _R(0., .6, .6, .8, False), "drive": _R(.5, 3., 3., 4.)},
    "bouncing_balls": {"restitution": _R(.6, .95, .5, .6, False), "drag": _R(0., .6, .6, .8, False), "drive": _R(.4, 2.5, 2.5, 3.2)},
    "spring_chain": {"stiffness": _R(9., 20., 20., 25.), "damping": _R(0., .5, .5, .8, False), "drive": _R(2., 5., 5., 6.)},
    "wave": {"speed": _R(.1, .22, .22, .28), "damping": _R(0., .3, .3, .45, False), "load": _R(.1, .3, .3, .38, False),
             "drive": _R(.6, 1.6, 1.6, 2.)},
}
# DSET3：schedule=v13 下替换的逐轨迹参数区间（同一位置、同一个均匀数，只换区间）。双井 drive 整体乘 3：训练 [3,12]、外推 [2.1,3]
# （Jerry 2026-12-17 卡片“整体乘 3，范围 [3, 12]”；外推区间跟着乘 3 是本线程的读法）。对数刻度下同一编号的 drive 正好是旧值的 3 倍
# D1 的三个选项（V13_CHOICES["D1"]）。C 的区间来自 2026-12-17 可行区间扫描（每档 1000 条，S6 0/90、0/45 格超线），见
# redesign/dryrun/2026-12-17_D1C-feasibility.md；外推区间按各自训练区间往外接一段（本线程自定）
_PRAND_V13_OPTIONS = {
    "A": {"double_well": {"drive": _R(3., 12., 2.1, 3.)}},
    "B": {},                                                    # 双井 drive 用 PRAND 原表 [1,4]
    "C": {"double_well": {"drive": _R(1., 3.5, .7, 1.)},
          "pendulum": {"g_over_l": _R(.5, 1.3, 1.3, 1.6), "drive": _R(.1, .4, .4, .52)}},
}
PRAND_V13 = _PRAND_V13_OPTIONS[V13_CHOICES["D1"]]
# schedule=v13 下数据集级固定的初值范围（只有 D1 = C 时有）：单摆初角 θ ~ U(±init_angle)、初角速度 ~ U(±init_rate)。
# 写进逐轨迹参数 dict（second_order.Pendulum.initial 读，缺省 π、3 = 原分布，逐位相同）
_V13_FIXED_OPTIONS = {"A": {}, "B": {}, "C": {"pendulum": {"init_angle": .6, "init_rate": .5}}}
V13_FIXED = _V13_FIXED_OPTIONS[V13_CHOICES["D1"]]
# V14-integ-dyn（2026-12-18）：schedule=v14（数据规格 v1.4）的逐轨迹参数表（整表，不随 V13_CHOICES 变）。
# - 双井：v1.3 决定 1 选 A 的表（drive [3,12]，外推 [2.1,3]；Jerry 2026-12-17 11:25 UTC“决定 1 改回 A，力调大”，规格 v1.4 §0 第 4 条）。
# - 单摆（一维力矩 second_order.PendulumTorque）：g/l [0.5,1.3]、阻尼 [0,0.2]（Jerry 12:42 UTC 卡 A），drive [0.2,0.6]（16:12 UTC 卡乙）。
# - 弹球：drive、drag 的训练区间取 physlaw.schedule.V14_PHYSICS（V14-collide-table，Jerry 13:29 UTC），恢复系数 [0.6,0.95] 照旧。
# 外推区间（本线程自定）：沿用 PRAND 原表各参数的外推方向和相对宽度——对数刻度按原表的倍数往外接（g/l ×1.23 → [1.3,1.6]，
# 与 v1.3 选项 C 相同；drive ×1.3），线性刻度往外接训练区间宽度的 1/3（单摆阻尼 [0.2,0.27]、弹球 drag [0.15,0.2]）；双井照 v1.3 A，
# 弹球恢复系数 [0.5,0.6]、drive [2.5,3.2] 照 PRAND 原表。外推轨迹同样过生成后验收（po_jepa.v14_scenes），剔除率另报。
def _v14_tables() -> dict:
    from .physlaw import schedule as _sched
    bb = _sched.V14_PHYSICS["bouncing_balls"]
    (d_lo, d_hi), (b_lo, b_hi) = bb["drive"], bb["drag"]
    return {
        "double_well": {**PRAND["double_well"], **_PRAND_V13_OPTIONS["A"]["double_well"]},
        "pendulum": {"g_over_l": _R(.5, 1.3, 1.3, 1.6), "damping": _R(0., .2, .2, .27, False), "drive": _R(.2, .6, .6, .78)},
        "bouncing_balls": {"restitution": _R(.6, .95, .5, .6, False), "drag": _R(b_lo, b_hi, b_hi, b_hi+(b_hi-b_lo)/3., False),
                           "drive": _R(d_lo, d_hi, d_hi, 3.2)},
    }


PRAND_V14 = _v14_tables()
# 组合留出：((参数 a, 一侧), (参数 b, 一侧))，一侧 = "hi" / "lo"（训练区间按抽样刻度的上 / 下 1/4）。train 模式拒绝落进任何组合角的
# 抽样（两个参数的联合分布挖掉一个角，边缘分布在角所在那 1/4 里少了 1/4 的密度；其余参数之间完全独立）
PRAND_COMBOS = {
    "double_well": ((("a1", "hi"), ("a3", "lo")), (("coupling", "hi"), ("tilt", "hi"))),
    "multi_particle": ((("trap", "lo"), ("repulsion", "hi")),),
    "landscape": ((("depth", "hi"), ("drive", "lo")),),
    "push": ((("mu_s", "lo"), ("slope", "hi")),),
    "pendulum": ((("g_over_l", "hi"), ("damping", "lo")),),
    "cart_pole": ((("gravity", "hi"), ("mass_ratio", "hi")), (("friction", "lo"), ("drive", "hi"))),
    "bouncing_balls": ((("restitution", "hi"), ("drag", "lo")),),
    "spring_chain": ((("stiffness", "hi"), ("damping", "lo")),),
    "wave": ((("speed", "hi"), ("damping", "lo")),),
}


def _prand_table(system: str, schedule: str | None = None) -> dict:
    """场景的逐轨迹参数表；schedule=v13 时按 PRAND_V13 换掉对应参数的区间（键的顺序不变，抽样消耗不变）；
    V14-integ-dyn：schedule=v14 时是 PRAND_V14 的整表（键的顺序与 PRAND 相同）。"""
    if schedule == "v14":
        if system not in PRAND_V14:
            raise ValueError(f"{system} 没有 schedule=v14 的逐轨迹参数表（只有 {tuple(PRAND_V14)}）")
        return dict(PRAND_V14[system])
    table = dict(PRAND[system])
    if schedule == "v13":
        for name, r in PRAND_V13.get(system, {}).items():
            assert name in table
            table[name] = r
    return table


def _check_prand_table() -> None:
    """导入时核 PRAND 表：参数是该场景 PARAMS 里的非整数参数；训练区间、外推区间都在 PARAMS 的允许范围内、lo < hi；
    外推区间与训练区间相接（ext_lo = hi 或 ext_hi = lo）、不重叠；对数刻度的区间端点为正；组合里的参数在表里、一侧是 hi/lo。
    DSET3：PRAND_V13 换过区间的表同样要过这些检查。"""
    assert V13_CHOICES["D1"] in _PRAND_V13_OPTIONS and set(_PRAND_V13_OPTIONS) == set(_V13_FIXED_OPTIONS)
    tables = [(s, t, {}) for s, t in PRAND.items()]
    for key, option in _PRAND_V13_OPTIONS.items():        # 三个选项的表都核（不只是当前选中的），按该选项放宽后的允许范围
        assert set(option) <= set(PRAND)
        tables += [(s, {**PRAND[s], **option[s]}, _PARAMS_V13_WIDEN[key]) for s in option]
    # V14-integ-dyn：v1.4 表与 PRAND 原表同键同序（抽样消耗相同），按未放宽的 PARAMS 核
    assert set(PRAND_V14) == set(V14_SCHEDULE_SYSTEMS)
    for s, t in PRAND_V14.items():
        assert tuple(t) == tuple(PRAND[s]), s
        tables.append((s, t, {}))
    for system, table, widen in tables:
        for name, r in table.items():
            default, (lo, hi) = widen.get(system, {}).get(name, PARAMS[system][name])
            assert not isinstance(default, int), (system, name)
            assert lo <= r.lo < r.hi <= hi, (system, name)
            if r.ext_lo is not None:
                assert lo <= r.ext_lo < r.ext_hi <= hi and (r.ext_lo == r.hi or r.ext_hi == r.lo), (system, name)
            else:
                assert r.ext_hi is None
            assert not r.log or r.lo > 0. and (r.ext_lo is None or r.ext_lo > 0.), (system, name)
        assert any(r.ext_lo is not None for r in table.values()), system
        assert set(PRAND_COMBOS) == set(PRAND) and PRAND_COMBOS[system], system
        for combo in PRAND_COMBOS[system]:
            assert len(combo) == 2 and combo[0][0] != combo[1][0], (system, combo)
            assert all(n in table and side in ("hi", "lo") for n, side in combo), (system, combo)


def _prand_entropy(system: str, trajectory_id: int) -> list:
    from . import datasets
    return [1703, 1000+datasets.SYSTEMS.index(system), int(trajectory_id), PRAND_STREAM]


def _prand_rng(system: str, trajectory_id: int, attempt: int = 0) -> np.random.Generator:
    """流 16。V14-integ-dyn：attempt ≥ 1 是生成后验收第 attempt 次重抽的流（learnability.retry_entropy：熵后接 [7919, attempt]）；
    attempt = 0 就是原来的流（逐位相同）。"""
    from .physlaw import learnability
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        learnability.retry_entropy(_prand_entropy(system, trajectory_id), attempt))))


def _in_corner(names: tuple, u: np.ndarray, combo) -> bool:
    """u（按抽样刻度的分位）是否落在组合角里：hi 一侧 u ≥ 1 − q，lo 一侧 u < q。"""
    return all((u[names.index(n)] >= 1.-COMBO_QUANTILE) if side == "hi" else (u[names.index(n)] < COMBO_QUANTILE)
               for n, side in combo)


def _prand(system: str, mode: str, trajectory_id: int, schedule: str | None = None, attempt: int = 0,
           stratum: int | None = None) -> tuple[dict, dict]:
    """→ ({参数: 值}, 分层标记)。参数按 PRAND[system] 的顺序；分层标记 train 是 {}，combo 是 {"combo": (a, b)}，
    extrap 是 {"extrap": p}。

    抽法（流 16，按顺序消耗，三种模式的前半段完全相同，所以同一编号的 train 抽样就是 combo、extrap 的“底”）：
    1. 训练抽样：每次抽 P 个 U(0,1)，落进任何组合角就整组重抽（拒绝抽样），直到不在任何角里；
    2. combo：再抽一个整数选组合 j，再抽两个 U(0,1) 把这对参数换成组合角里的值（角内均匀，按抽样刻度）；
       extrap：再抽一个整数选参数 p，再抽一个 U(0,1) 把 p 换成外推区间里的值（其余参数保持训练抽样）。

    V14-integ-dyn（生成后验收的重抽）：attempt ≥ 1 用重抽流（_prand_rng），抽法、消耗完全相同；stratum 给定时（重抽沿用第 0 次的
    分层，本线程自定，同“协议类沿用第 0 次”），选组合 / 外推参数的那个整数照样抽、但结果换成 stratum（组合号 j 或外推参数在
    候选里的序号），所以组合留出和外推的分层比例不受剔除影响。meta 另记 "stratum"（只在 schedule=v14 时）。"""
    if system not in PRAND:
        raise ValueError(f"{system} 没有逐轨迹参数表（prand 只用于 {tuple(PRAND)}）")
    if mode not in PRAND_MODES:
        raise ValueError(f"prand 必须是 {PRAND_MODES}")
    if type(trajectory_id) is not int or trajectory_id < 0:
        raise ValueError("trajectory_id 必须是非负整数")
    table, combos = _prand_table(system, schedule), PRAND_COMBOS[system]
    names = tuple(table)
    if (attempt or stratum is not None) and schedule != "v14":
        raise ValueError("attempt、stratum 只用于 schedule=v14 的生成后验收")
    g = _prand_rng(system, trajectory_id, attempt)
    while True:
        u = g.random(len(names))
        if not any(_in_corner(names, u, c) for c in combos):
            break
    ext, meta = None, {}
    if mode == "combo":
        j = int(g.integers(len(combos))); w = g.random(2)
        j = j if stratum is None else int(stratum)
        for (name, side), x in zip(combos[j], w):
            u[names.index(name)] = 1.-COMBO_QUANTILE*x if side == "hi" else COMBO_QUANTILE*x
        meta = {"combo": tuple(n for n, _ in combos[j])}
        if schedule == "v14":
            meta["stratum"] = j
    elif mode == "extrap":
        candidates = tuple(n for n in names if table[n].ext_lo is not None)
        j = int(g.integers(len(candidates)))
        j = j if stratum is None else int(stratum)
        ext = candidates[j]
        u[names.index(ext)] = g.random()
        meta = {"extrap": ext}
        if schedule == "v14":
            meta["stratum"] = j
    elif stratum is not None:
        raise ValueError("stratum 只用于 combo / extrap")
    return {n: table[n].value(float(x), n == ext) for n, x in zip(names, u)}, meta


def prand_draw(system: str, mode: str, trajectory_id: int, schedule: str | None = None) -> dict:
    """这条轨迹抽到的逐轨迹参数 {参数: 值}（抽法见 _prand）。V14-integ-dyn：schedule=v14 时是生成后验收通过的那一次的抽样
    （po_jepa.v14_scenes.accepted）。"""
    if schedule == "v14":
        from . import v14_scenes
        return dict(v14_scenes.accepted(system, trajectory_id, mode).coefficients)
    return _prand(system, mode, trajectory_id, schedule)[0]


def prand_meta(system: str, mode: str, trajectory_id: int, schedule: str | None = None) -> dict:
    """评测分层用：combo / extrap 模式下这条轨迹换了哪一对 / 哪个参数（train 模式是 {}）。schedule=v14：通过的那一次的分层
    （重抽沿用第 0 次的分层，所以与第 0 次相同）。"""
    if schedule == "v14":
        from . import v14_scenes
        return dict(v14_scenes.accepted(system, trajectory_id, mode).prand_meta)
    return _prand(system, mode, trajectory_id, schedule)[1]


def trajectory_params(system: str, v: "Variant", trajectory_id: int) -> dict:
    """这条轨迹实际用的物理参数 dict（交给物理和画面）。prand 关时就是 dict(v.params)（与以前逐位相同）；
    开时是数据集级的固定覆盖（不能和逐轨迹参数重名，validate 核）加上 prand_draw 的抽样。
    V14-integ-dyn：schedule=v14 时另加 "accept_attempt"（生成后验收通过的是第几次；second_order 和 systems.DoubleWell 按它取
    初值的重抽流，0 = 原来的流 0）。"""
    if v.schedule == "v14":
        from . import v14_scenes
        if v.prand is None:
            raise ValueError("schedule=v14 要写 prand（v1.4 的系数逐轨迹抽）")
        return {**dict(v.params), **v14_scenes.accepted(system, trajectory_id, v.prand).params}
    fixed = V13_FIXED.get(system, {}) if v.schedule == "v13" else {}
    if v.prand is None:
        return {**dict(v.params), **fixed}
    return {**dict(v.params), **fixed, **prand_draw(system, v.prand, trajectory_id, v.schedule)}


def resolve(system: str, v: "Variant", trajectory_id: int) -> "Variant":
    """→ 这条轨迹的“已定参数”调节项：prand 关时原样返回 v（同一个对象）；开时把抽到的参数写进 params、prand 置 None。
    只给物理和画面内部用（vfield、vinitial、spots、policy_anchor）；和当前数据集的调节项比相等、写缓存键时仍用原来的 v。"""
    if v.prand is None:
        return v
    return replace(v, params=tuple(sorted(trajectory_params(system, v, trajectory_id).items())), prand=None)


def require_dataset_params(v: "Variant", where: str) -> None:
    """按数据集级参数读物理参数（dict(v.params)）的工具在 prand 开着时直接报错，免得静默用默认值。"""
    if v.prand is not None:
        raise ValueError(f"{where}：数据集的物理参数逐轨迹随机（prand={v.prand}），这里按数据集级参数读，还没接逐轨迹参数"
                         "（variants.trajectory_params）")


_ALIASES = {f.name for f in fields(Variant)} - {"params"}


def parse(system: str, text: str) -> Variant:
    """"gain=2,axes=x,mu=1.5" → Variant；未知名字、越界值直接报错。

    PERF1: memoized by (system, text). Variant is a frozen dataclass of immutable fields, so the cached value is the same
    result; errors are not cached (raised again on every call). DatasetSpec.knobs called this a few hundred times per update."""
    return _parse(system, text)


@functools.lru_cache(maxsize=4096)
def _parse(system: str, text: str) -> Variant:
    if system not in PARAMS:
        raise ValueError(f"unknown system {system!r}")
    if not text:
        if system in LAW_SYSTEMS:
            raise ValueError(f"{system} 要写 spec ∈ {_law.spec_versions(system)},prand=train/combo/extrap")
        if system == "landscape":
            raise ValueError("landscape 需要 shape=…（" + "/".join(SHAPES) + "）")
        return Variant()
    kw, params = {}, {}
    for item in text.split(","):
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise ValueError(f"调节项格式是 name=value，收到 {item!r}")
        if name in kw or name in params:
            raise ValueError(f"调节项 {name} 重复")
        if system in LAW_SYSTEMS and name not in LAW_KNOBS:
            raise ValueError(f"{system} 是规律审计系统，只接调节项 {LAW_KNOBS}；{name} 不适用")
        if system == TABLETOP and name not in TABLETOP_KNOBS:
            # Codex TT3 #6：validate 只看与默认值不同的字段，fps=4、gain=1 这样显式写默认值会漏过；按名字在这里拒绝
            raise ValueError(f"tabletop 只接调节项 {TABLETOP_KNOBS}；{name} 在 MuJoCo 桌面沙盒上没有实现")
        if name in PARAMS[system]:
            default, (lo, hi) = PARAMS[system][name]
            v = int(value) if isinstance(default, int) else float(value)
            if not lo <= v <= hi:
                raise ValueError(f"{system} 的 {name} 必须在 [{lo},{hi}]")
            params[name] = v
        elif name in _ALIASES:
            kw[name] = value
        else:
            raise ValueError(f"{system} 没有调节项 {name}；可用：{sorted(_ALIASES | set(PARAMS[system]))}")
    v = Variant(params=tuple(sorted(params.items())), **_convert(kw))
    validate(system, v)
    return v


def _convert(kw):
    out = {}
    for name, value in kw.items():
        if name in ("gain", "zero", "noise", "sigma", "pixel_noise", "process_noise", "saturation", "jitter", "exposure",
                    "switch_offset", "zoom", "pan", "drift"):
            out[name] = float(value)
        elif name in ("delay", "distractors", "occluders", "movers", "horizon", "fps", "resolution", "spec", "worlds", "pairs"):
            out[name] = int(value)
        else:
            out[name] = value
    return out


def _validate_law(system: str, v: Variant) -> None:
    """DSET1：规律审计系统的调节项。spec 必须是当前规格版本，prand 必须写（每一项系数都逐轨迹抽），其余只接 LAW_KNOBS。"""
    if v.spec not in _law.spec_versions(system):   # 逐系统：M3 按规格书 v1.2 重新瞄准后是 spec=2（time_index.PROTOCOLS）；
        # V14-integ：v1.4 数据集串是 spec=4（physlaw.core.V14_SPEC），M1、M3 的旧串照收，v1.4 新场景只有 spec=4
        raise ValueError(f"{system} 要写 spec ∈ {_law.spec_versions(system)}（数据集串带规格版本，规格书 §3.8）")
    if v.spec == _law.V14_SPEC:
        from .physlaw import time_index
        if v.horizon != time_index.horizon_of(system, v.spec):
            raise ValueError(f"{system} 的 spec={v.spec}（数据规格 v1.4）要写 horizon={time_index.horizon_of(system, v.spec)}")
        if v.worlds is not None:
            # 自定（V14-integ）：worlds=K 的数据量实验还没按 v1.4 生成后验收核过（换种子时 worlds 的系数熵怎么换没定），先不接
            raise ValueError(f"{system} 的 spec={v.spec} 不接 worlds（v1.4 生成后验收下的数据量实验还没定）")
    if v.prand not in PRAND_MODES:
        raise ValueError(f"{system} 要写 prand ∈ {PRAND_MODES}")
    if v.tubelet not in TUBELETS:
        raise ValueError(f"调节项越界：tubelet ∈ {TUBELETS}")
    if v.encoder not in ENCODERS:
        raise ValueError(f"调节项越界：encoder ∈ {ENCODERS}")
    if type(v.horizon) is not int or v.horizon not in HORIZONS:
        raise ValueError(f"调节项越界：horizon ∈ {HORIZONS}")
    if v.worlds is not None and (type(v.worlds) is not int or v.worlds not in _law.WORLDS):
        raise ValueError(f"调节项越界：worlds ∈ {_law.WORLDS}")
    if v.shape is not None and v.shape not in _law.model(system).SHAPES:
        raise ValueError(f"{system} 的 shape ∈ {_law.model(system).SHAPES}（不写 = 训练分布）")
    extra = sorted(f.name for f in fields(Variant) if f.name not in LAW_KNOBS and getattr(v, f.name) != getattr(Variant(), f.name))
    if extra:
        raise ValueError(f"{system} 是规律审计系统，只接调节项 {LAW_KNOBS}；{extra} 不适用")


def _validate_schedule(system: str, v: Variant) -> None:
    """DSET3 schedule=v13：主场景、horizon 64；动作的分段、零动作、轴向、采集策略和段边界挪动都由协议定，不能再用 v6 的
    动作调节项（segments、zero、axes、policy、switch_offset 必须是默认值）。"""
    if v.schedule not in SCHEDULES:
        raise ValueError(f"调节项越界：schedule ∈ {SCHEDULES}")
    if v.schedule == "v14":
        return _validate_v14(system, v)
    if system not in SCHEDULE_SYSTEMS:
        raise ValueError(f"schedule=v13 只用于主场景 {SCHEDULE_SYSTEMS}（规律审计系统走 spec=3）")
    if v.horizon != SCHEDULE_HORIZON:
        raise ValueError(f"schedule=v13 要写 horizon={SCHEDULE_HORIZON}")
    if v.changes_controls() or v.switch_offset:
        raise ValueError("schedule=v13 的动作由实验协议定：segments、zero、axes、policy、switch_offset 不能改")


# V14-integ-dyn：schedule=v14 数据集串可用的调节项（本线程自定）。v1.4 的最小幅值和生成后验收是按登记物理、下达 = 执行的动作
# 标定和判定的，所以执行项（gain、noise、delay、saturation、process_noise）、动作项、数据集级物理参数（params，弹球 n 固定 3）
# 和时间/空间采样（po_jepa.timing 按 second_order.SYSTEMS 取实现，不认一维力矩单摆）都不接；观察项不改物理，照接
V14_KNOBS = ("horizon", "prand", "schedule", "tubelet", "encoder", "sigma", "color", "background", "distractors", "movers",
             "occluders", "pixel_noise")


def _validate_v14(system: str, v: Variant) -> None:
    if system not in V14_SCHEDULE_SYSTEMS:
        raise ValueError(f"schedule=v14 只用于 {V14_SCHEDULE_SYSTEMS}（规律审计系统走 spec=4）")
    if v.horizon != SCHEDULE_HORIZON:
        raise ValueError(f"schedule=v14 要写 horizon={SCHEDULE_HORIZON}")
    if v.prand is None:
        raise ValueError("schedule=v14 要写 prand=train/combo/extrap（v1.4 的系数逐轨迹抽）")
    extra = sorted(f.name for f in fields(Variant) if f.name not in V14_KNOBS and getattr(v, f.name) != getattr(Variant(), f.name))
    if extra:
        raise ValueError(f"schedule=v14 只接调节项 {V14_KNOBS}；{extra} 不适用（生成后验收按登记物理、下达 = 执行判定）")


def validate(system: str, v: Variant) -> None:
    if system in LAW_SYSTEMS:
        return _validate_law(system, v)
    if v.spec is not None or v.worlds is not None:
        raise ValueError("spec、worlds 只用于规律审计系统 " + "/".join(LAW_SYSTEMS))
    if system == "landscape":
        if v.shape not in SHAPES:
            raise ValueError("landscape 的 shape 必须是 " + "/".join(SHAPES))
    elif v.shape is not None:
        raise ValueError("shape 只用于 landscape")
    if system == TABLETOP:
        if v.family is not None and v.family not in TABLETOP_FAMILIES:
            raise ValueError(f"tabletop 的 family 必须是 {'/'.join(TABLETOP_FAMILIES)}（train 族就是基础场景，不写 family）")
        extra = sorted(f.name for f in fields(Variant) if f.name not in TABLETOP_KNOBS and getattr(v, f.name) != getattr(Variant(), f.name))
        if extra:
            raise ValueError(f"tabletop 只接调节项 {TABLETOP_KNOBS}；{extra} 在 MuJoCo 桌面沙盒上没有实现")
        if v.pairs not in (0, 1):
            raise ValueError("tabletop 的 pairs 只能是 0 或 1（1 = 训练段加成对样本分支）")
        if v.pairs and v.family is not None:
            raise ValueError("pairs=1 只用于 train 族（成对样本只给训练族配，TT7）；留出族是只评测的测试集，不写 pairs")
    elif v.family is not None:
        raise ValueError("family 只用于 tabletop")
    elif v.pairs:
        raise ValueError("pairs 只用于 tabletop")
    checks = [(.25 <= v.gain <= 4., "gain ∈ [0.25,4]"), (v.axes in ("xy", "x", "y"), "axes ∈ xy/x/y"),
              (v.segments in SEGMENT_SETS, f"segments ∈ {list(SEGMENT_SETS)}"), (0. <= v.zero <= .8, "zero ∈ [0,0.8]"),
              (0. <= v.noise <= .5, "noise ∈ [0,0.5]"), (0 <= v.delay <= 4, "delay ∈ 0–4 tick"),
              (v.sigma is None or 3. <= v.sigma <= 16., "sigma ∈ [3,16] 像素"), (v.color in COLORS, f"color ∈ {list(COLORS)}"),
              (v.background in BACKGROUNDS, f"background ∈ {BACKGROUNDS}"), (0 <= v.distractors <= 6, "distractors ∈ 0–6"),
              (0. <= v.pixel_noise <= 40., "pixel_noise ∈ [0,40]"),
              (0. <= v.process_noise <= .3, "process_noise ∈ [0,0.3]"),
              (v.saturation is None or .05 <= v.saturation <= 2., "saturation ∈ [0.05,2]"),
              (0 <= v.occluders <= 3, "occluders ∈ 0–3"), (0 <= v.movers <= 4, "movers ∈ 0–4"),
              (v.policy in POLICIES, f"policy ∈ {POLICIES}"),
              (type(v.horizon) is int and v.horizon in HORIZONS, f"horizon ∈ {HORIZONS}"),
              (type(v.fps) is int and v.fps in FPS, f"fps ∈ {FPS}"),
              (0. <= v.jitter <= JITTER_MAX, f"jitter ∈ [0,{JITTER_MAX}]"), (0. <= v.exposure <= 1., "exposure ∈ [0,1]"),
              (v.switch_offset in SWITCH_OFFSETS, f"switch_offset ∈ {SWITCH_OFFSETS}"),
              (type(v.resolution) is int and v.resolution in RESOLUTIONS, f"resolution ∈ {RESOLUTIONS}"),
              (ZOOM_MIN <= v.zoom <= 1., f"zoom ∈ [{ZOOM_MIN},1]"), (0. <= v.pan <= 1., "pan ∈ [0,1]"),
              (0. <= v.drift <= DRIFT_MAX, f"drift ∈ [0,{DRIFT_MAX}] rad/s")]
    for ok, message in checks:
        if not ok:
            raise ValueError("调节项越界：" + message)
    for x in ((v.gain, v.zero, v.noise, v.pixel_noise, v.process_noise, v.jitter, v.exposure, v.switch_offset, v.zoom, v.pan,
               v.drift) + ((v.sigma,) if v.sigma is not None else ())
              + ((v.saturation,) if v.saturation is not None else ())):
        if not math.isfinite(x):
            raise ValueError("调节项必须是有限数")
    if v.pan and v.zoom == 1.:
        raise ValueError("pan 是在缩小留出的余量里平移：要 zoom < 1（zoom = 1 时视野正好是画布，平移会切掉画面）")
    if v.drift and not v.pan:
        raise ValueError("drift 是相机中心绕画布中心转，半径由 pan 给：要 pan > 0")
    if system in FIELD_SYSTEMS and (v.sigma is not None or v.distractors or v.movers):
        raise ValueError(f"{system} 没有光点：sigma/distractors/movers 不适用")
    if system in FIELD_SYSTEMS and v.policy != "random":
        raise ValueError(f"{system} 的动作是整场的流速或注入点速度，没有要推向目标的受控点：policy 只能是 random")
    if system in NOT_ODE and v.process_noise:
        raise ValueError(f"{system} 不是 RK4 积分的粒子类 ODE：process_noise 不适用")
    if system in NO_SIGMA and v.sigma is not None:
        raise ValueError(f"{system} 的球是有物理半径的圆盘，不是高斯光点：sigma 不适用")
    if system in SECOND_ORDER and v.policy != "random":
        # S21a 的 goal 策略按“下达动作 ∝ 受控点速度”做开环推算（System.policy_anchor 的 K）；二阶场景的动作是力，
        # 这个推算不成立（wave 的激振源是速度控制，但它和 gray_scott 的注入点一样没有要推到目标的受控点）
        raise ValueError(f"{system} 是二阶场景，动作是力：S21a 的开环朝目标推算不适用，policy 只能是 random")
    if v.prand is not None:
        if v.prand not in PRAND_MODES:
            raise ValueError(f"调节项越界：prand ∈ {PRAND_MODES}")
        if system not in PRAND:
            raise ValueError(f"{system} 没有逐轨迹参数表：prand 只用于 {tuple(PRAND)}")
        fixed = sorted(set(dict(v.params)) & set(PRAND[system]))
        if fixed:
            raise ValueError(f"{system} 的 {fixed} 在 prand 下逐轨迹随机，不能同时写成数据集级的固定值")
    if v.encoder not in ENCODERS:
        raise ValueError(f"调节项越界：encoder ∈ {ENCODERS}")
    if v.schedule is not None:
        _validate_schedule(system, v)
    if v.tubelet not in TUBELETS:
        raise ValueError(f"调节项越界：tubelet ∈ {TUBELETS}")
    if v.tubelet == "pair":
        if system not in PAIR_SYSTEMS:
            # 一阶场景一帧就能看全状态，继续用 v7 的单帧复制（与已有缓存逐位一致）
            raise ValueError(f"{system} 是一阶场景：tubelet=pair 只用于二阶场景 {PAIR_SYSTEMS}")
        # S25b3：时间采样、空间采样可以和 pair 一起用。前一帧固定取 0.25 s（1 tick）前的画面，不取视频流里的上一帧
        # （Jerry 2026-11-22 定；时间采样由 timing.pair_frames 另画，空间采样的帧都在整 tick 上，就是 frames_with_prev 的上一帧），
        # 空间采样用原生分辨率的两帧编码器（native_encoder.NativeClipEncoder），docs/segments/S25b3.md
    if system == "cart_pole" and v.axes == "y":
        raise ValueError("cart_pole 只受水平推力（u_y 不起作用）：axes=y 等于没有控制")


# S21a 覆盖表：每个通用调节项取一个非默认的代表值，按 validate 判定在哪些场景可用（DATASET.md 的覆盖表由它生成）
GENERAL_SAMPLES = {"gain": "2", "axes": "x", "segments": "2", "zero": "0.5", "noise": "0.1", "delay": "1",
                   "saturation": "0.3", "policy": "goal", "process_noise": "0.1", "sigma": "4", "color": "white",
                   "background": "checker", "distractors": "2", "movers": "2", "occluders": "2", "pixel_noise": "10",
                   "horizon": "128", "fps": "8", "jitter": "0.2", "exposure": "0.5", "switch_offset": "0.5",
                   "resolution": "384", "zoom": "0.75", "pan": "zoom=0.75,pan=0.5", "drift": "zoom=0.75,pan=0.5,drift=0.25",
                   "tubelet": "pair", "prand": "train", "encoder": "vjepa21"}
KNOB_GROUPS = {"控制": ("gain", "axes", "segments", "zero", "noise", "delay", "saturation"), "数据采集": ("policy",),
               "物理": ("process_noise", "prand"),
               "观察": ("sigma", "color", "background", "distractors", "movers", "occluders", "pixel_noise"),
               "时间": ("horizon", "fps", "jitter", "exposure", "switch_offset"),
               "空间": ("resolution", "zoom", "pan", "drift"), "编码": ("tubelet", "encoder")}


# S25b：两帧编码写进缓存 manifest 的 tubelet 记录（tools/encode_v7.py 写，finalize 和 runtime/long_cache 核）。
PAIR_CLIP = "(tick t-1, tick t) in time order; tick -1 = initial state before the zero-action pre-run tick"
PAIR_PREPROCESS = "each of the two frames preprocessed alone after resetting the same trajectory generator (same crop)"


def tubelet_record(first_prev_image_sha256: str) -> dict:
    """frames[t].image_sha256 是第 t 帧（tubelet 的后一帧）；tick t ≥ 1 的前一帧就是 frames[t−1]，
    tick 0 的前一帧（t = −1）不在 frames 里，它的画面 SHA 记在 first_prev。"""
    return dict(mode="pair", clip=PAIR_CLIP, prev_offset_ticks=-1, prev_offset_seconds=-.25, preprocess=PAIR_PREPROCESS,
                first_prev=dict(tick=-1, time_seconds=-.25, image_sha256=first_prev_image_sha256))


# S25b3：时间采样（fps/jitter/exposure/switch_offset）下第 k 帧在 t_k（timing.frame_times），前一帧在 t_k − 1 tick，
# 一般不是视频流里的任何一帧，所以逐帧记前一帧的时刻和画面 SHA
PAIR_CLIP_TIMED = ("(time t_k - 1 tick, time t_k) in time order; t_k = actual frame time (timing.frame_times); "
                   "the earlier frame is drawn 0.25 s before, not the previous video frame")


def timed_tubelet_record(prev_frames: list) -> dict:
    """时间采样数据集的 tubelet 记录。prev_frames[k] = dict(frame=k, time_ticks=t_k − 1, time_seconds=(t_k − 1)·0.25,
    image_sha256=前一帧画面的 SHA)；frames[k] 仍是 tubelet 的后一帧（第 k 帧）。"""
    return dict(mode="pair", clip=PAIR_CLIP_TIMED, prev_offset_ticks=-1, prev_offset_seconds=-.25, preprocess=PAIR_PREPROCESS,
                prev_frames=prev_frames)


def _is_sha(x) -> bool:
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _check_timed_record(manifest: dict, v: Variant) -> None:
    """S25b3：时间采样数据集的 tubelet 记录逐项等于 timed_tubelet_record，prev_frames 与 manifest 的 frames 一一对应：
    帧数 = horizon·fps/4 + 1，帧号相同，前一帧的时刻 = 这一帧的时刻 − 1 tick（float64 精确比较），秒 = tick·0.25，
    SHA 是 64 位小写十六进制。这一帧的时刻本身由 runtime/timing_cache.check_manifest 和 encode_v7 finalize 对
    timing.frame_times 核。S25b3-fix1（Codex 审核 F1）：原来只要求两个列表一样长，空列表、同步截短都能过。"""
    record, frames = manifest.get("tubelet"), manifest.get("frames")
    bad = ValueError("manifest 的 tubelet 记录与时间采样下 tubelet=pair 的编码定义不一致（variants.timed_tubelet_record）")
    if not isinstance(record, dict) or type(frames) is not list or type(record.get("prev_frames")) is not list:
        raise bad
    prev = record["prev_frames"]
    if len(prev) != len(frames) or len(frames) != v.horizon*v.fps//4+1 or record != timed_tubelet_record(prev):
        raise bad
    if type(record["prev_offset_ticks"]) is not int or type(record["prev_offset_seconds"]) is not float:
        raise bad
    for k, (p, f) in enumerate(zip(prev, frames)):
        if (not isinstance(p, dict) or set(p) != {"frame", "time_ticks", "time_seconds", "image_sha256"}
                or type(p["frame"]) is not int or p["frame"] != k or not isinstance(f, dict) or f.get("frame") != k
                or type(p["time_ticks"]) is not float or type(f.get("time_ticks")) is not float
                or p["time_ticks"] != f["time_ticks"]-1. or type(p["time_seconds"]) is not float
                or p["time_seconds"] != p["time_ticks"]*.25 or not _is_sha(p["image_sha256"])):
            raise bad


def check_tubelet_record(manifest: dict, v: Variant) -> None:
    """manifest 的 tubelet 记录要和调节项一致：tubelet=pair ⇔ 有记录，且记录逐项等于 tubelet_record（时间顺序、
    −1 tick / −0.25 s、预处理规则、first_prev 的 tick 和时刻），first_prev 的画面 SHA 是 64 位小写十六进制。
    S25b 修改（Codex 审核 F3）：原来只核有没有记录和 mode。
    S25b3：带时间采样调节项时记录是 timed_tubelet_record（逐帧的前一帧），由 _check_timed_record 核；空间采样的帧都在
    整 tick 上，仍是 tubelet_record。"""
    if v.tubelet != "pair":
        if "tubelet" in manifest:
            raise ValueError("manifest 有 tubelet 记录，但数据集不是 tubelet=pair")
        return
    if v.changes_timing():
        return _check_timed_record(manifest, v)
    record = manifest.get("tubelet")
    sha = record.get("first_prev", {}).get("image_sha256") if isinstance(record, dict) and isinstance(record.get("first_prev"), dict) else None
    if (type(sha) is not str or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)
            or record != tubelet_record(sha)
            or any(type(record[k]) is not t for k, t in (("prev_offset_ticks", int), ("prev_offset_seconds", float)))
            or type(record["first_prev"]["tick"]) is not int or type(record["first_prev"]["time_seconds"]) is not float):
        raise ValueError("manifest 的 tubelet 记录与 tubelet=pair 的编码定义不一致（variants.tubelet_record）")


def tubelet_label(system: str, v: Variant):
    """报告里的 tubelet 字段：二阶场景写 dup / pair（特征里有没有速度），一阶场景写 None（一帧就能看全状态）。"""
    return v.tubelet if system in PAIR_SYSTEMS or system in LAW_SYSTEMS else None


def coverage() -> dict:
    """{通用调节项: 可用场景元组}，按 datasets.SYSTEMS 的顺序；landscape 加上 shape 再判。"""
    from . import datasets
    out = {}
    for name, value in GENERAL_SAMPLES.items():
        ok = []
        for system in datasets.SYSTEMS:
            text = (f"shape={SHAPES[0]}," if system == "landscape" else "") + (value if "=" in value else f"{name}={value}")
            try:
                parse(system, text)
            except ValueError:
                continue
            ok.append(system)
        out[name] = tuple(ok)
    return out


def format(system: str, v: Variant) -> str:
    """规范字符串（按名字排序，只写与默认不同的项）；parse(format(v)) == v。"""
    base = Variant()
    items = dict(v.params)
    for f in fields(Variant):
        if f.name == "params":
            continue
        value = getattr(v, f.name)
        if value != getattr(base, f.name):
            items[f.name] = value
    def show(x):
        if isinstance(x, float):
            return repr(x).rstrip("0").rstrip(".") if "e" not in repr(x) else repr(x)
        return str(x)
    return ",".join(f"{k}={show(items[k])}" for k in sorted(items))


_check_prand_table()

"""v7 物理系统登记：参考真值与 RGB 渲染（256×256×3 uint8）。

所有系统共用 v6 的控制协议：2 维动作 u∈[-0.5,0.5]²，控制周期 0.25 s，32 个控制 tick、33 帧，
分段长度 1/4/8 tick（simulation.sample_controls）。随机流按系统区分（simulation.seed_entropy）。

模型只看当前一帧，所以每个系统的画面都包含决定未来的全部状态（一阶系统）：
- double_well：v6 原系统，过阻尼双势阱，一个光点（直接调用 simulation.py，逐位不变）。
- van_der_pol：Van der Pol 振子的相平面 (x, v)，光点位置就是全状态；有稳定极限环。
- multi_particle：3 个不同颜色的过阻尼粒子，两两软排斥 + 简谐外势；动作只推第 0 个粒子。
- advection_diffusion：周期域上的染料浓度场，动作是均匀流速；按傅里叶模精确求解（分段常数控制下无积分误差）。
- landscape：势能地形族（只有可调实现）。
- gray_scott、push（S20b 登记，v8 新场景）：反应扩散、准静态推方块，物理与渲染在 po_jepa.new_systems。
- pendulum、bouncing_balls、wave、cart_pole、spring_chain（S23b 登记，v8 二阶场景）：物理与渲染在 po_jepa.second_order。
  它们不是一阶系统（一帧看不到速度）：frames() 仍给数据集的 33 帧（tick 0…32），frames_with_prev() 多给 t = −1 一帧，
  留给两帧（pair）编码，见 SecondOrderSystem。

S24a 长时程（调节项 horizon ∈ {32, 64, 128}）：轨迹有 horizon 个控制 tick、horizon+1 帧（二阶场景另多 t = −1 一帧）。
下达动作、执行噪声、过程噪声、像素噪声、会动的干扰光点都按 tick 顺序从各自的随机流接着抽，所以前 32 个 tick（前 33 帧）
与 horizon=32、其余调节项相同的数据集逐位相同；horizon > 32 的下达动作是 LongControls（不是 v7 的 TrajectoryControls，
v7 的缓存和模型接口只收 32 tick，长时程接入正式流程在第 6 阶段）。

S24b 时间采样（调节项 fps、jitter、exposure、switch_offset）：画面在 tick 内部的时刻取，走 po_jepa.timing（各场景的 frames()
看到 Variant.changes_timing() 就交给它）。switch_offset 让下达动作的段边界落在 tick 内部，下达动作是 SubtickControls
（以 1/4 tick 为单位），物理里的执行动作是 applied_subticks 的 [4·horizon, 2]。默认值时一个字节不变。

S24c 空间采样（调节项 resolution、zoom、pan、drift）：同样走 po_jepa.timing（Variant.resampled()），每帧在
camera_view(view) 里画：画图函数从 pixel_axes()/pixel_grid() 取视野像素中心的画布坐标（默认就是 k + 0.5），
背景纹理、遮挡块、场和抗锯齿宽度按 po_jepa.camera 的规则取值，输出 R×R。默认值时一个字节不变。

隐藏状态只用于生成画面和诊断，不进入模型。
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
import math

import numpy as np

from . import datasets, simulation, variants
from .variants import COLORS

TICKS = simulation.TRAJECTORY_TICKS
PERIOD = simulation.CONTROL_PERIOD_SECONDS
SIZE = 256
BACKGROUND = np.array([24., 28., 32.])
GRID = np.array([36., 40., 44.])


def _background() -> np.ndarray:
    """与 v6 相同的深色背景 + 32 像素网格线。"""
    row, col = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")
    return np.where(((row % 32 == 0) | (col % 32 == 0))[..., None], GRID, BACKGROUND)


def _spots(centers_rc: np.ndarray, colors: np.ndarray, sigma: float) -> np.ndarray:
    """centers_rc:[L,P,2]（行、列，像素）→ [L,256,256,3] uint8，按粒子顺序依次叠加高斯亮斑。"""
    row, col = np.meshgrid(np.arange(SIZE)+.5, np.arange(SIZE)+.5, indexing="ij")
    image = np.broadcast_to(_background(), (centers_rc.shape[0], SIZE, SIZE, 3)).copy()
    for p in range(centers_rc.shape[1]):
        r = centers_rc[:, p, 0, None, None]; c = centers_rc[:, p, 1, None, None]
        w = np.exp(-((col-c)**2+(row-r)**2)/(2*sigma**2))[..., None]
        image = image+(colors[p]-image)*w
    return np.rint(image).astype(np.uint8)


@dataclass(frozen=True)
class LongControls:
    """S24a：horizon > 32 的下达动作。字段和检查与 simulation.TrajectoryControls 相同，只是半开段覆盖 [0, horizon)。

    有意不做 TrajectoryControls 的子类：v7 的缓存、窗口和模型接口（cache.py、actions.py）按 isinstance 收 32 tick 的动作，
    长时程不能被它们静默当成 32 tick 用。horizon = ends_ticks[-1]，必须是 variants.HORIZONS 里大于 32 的值。
    """
    trajectory_id: int
    starts_ticks: np.ndarray
    ends_ticks: np.ndarray
    values: np.ndarray
    # DSET3：schedule=v13 / spec=3 的协议记录（physlaw.schedule.record，写进 manifest 的 controls.schedule）；只是元数据，不参与比较
    schedule: dict | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        datasets.active().check_id(self.trajectory_id)
        for value in (self.starts_ticks, self.ends_ticks):
            if not isinstance(value, np.ndarray) or value.dtype != np.int64 or value.ndim != 1 or not value.size:
                raise ValueError("control ticks must be nonempty int64[S]")
        n = self.starts_ticks.size
        if (self.ends_ticks.shape != (n,) or not isinstance(self.values, np.ndarray) or self.values.dtype != np.float64
                or self.values.shape != (n, 2) or not np.isfinite(self.values).all()):
            raise ValueError("commands must be finite float64[S,2] in physical bounds")
        if np.any(np.abs(self.values) > .5):
            raise ValueError("commands must lie in physical bounds")
        durations = self.ends_ticks-self.starts_ticks
        free = protocol_controls()      # DSET3：v1.3 协议的段长任意（A 推 8–24、D 每 tick 一段……），只要求正、首尾相接
        if (self.starts_ticks[0] != 0 or int(self.ends_ticks[-1]) not in variants.HORIZONS or self.ends_ticks[-1] <= TICKS
                or not np.array_equal(self.ends_ticks[:-1], self.starts_ticks[1:]) or np.any(durations <= 0)
                or (not free and (not np.isin(durations[:-1], [1, 2, 4, 8]).all() or durations[-1] > 8))):
            raise ValueError(f"long-horizon controls must exactly cover [0,horizon) with horizon in {variants.HORIZONS[1:]} "
                             + ("and positive segment lengths" if free else "and segment lengths 1/2/4/8"))

    @property
    def horizon(self) -> int:
        return int(self.ends_ticks[-1])


def protocol_controls() -> bool:
    """当前数据集的动作是不是 v1.3 实验协议（DSET3）：主场景 schedule=v13 / v14（V14-integ-dyn），或规律审计系统 spec ≥ 3。"""
    spec = datasets.active()
    k = spec.knobs
    return k.schedule in ("v13", "v14") or (spec.system in variants.LAW_SYSTEMS and (k.spec or 0) >= 3)


def schedule_controls(trajectory_id: int, horizon: int) -> LongControls:
    """DSET3 schedule=v13：主场景的下达动作 = physlaw.schedule.generate（随机流 1；先抽协议类，再按类抽各段）。
    manifest 另记协议记录（类、各段阶段、自然结束、幅度档、截断标记、D 的驱动参数）。"""
    from .physlaw import schedule
    spec = datasets.active()
    s = schedule.generate(spec.system, simulation._rng(trajectory_id, 1), horizon)
    return LongControls(trajectory_id, *schedule.arrays(s), schedule=schedule.record(s))


SUBTICKS = 4      # S24b：SubtickControls 和 applied_subticks 的时间单位是 1/4 tick（= 16 fps 的帧间隔）


@dataclass(frozen=True)
class SubtickControls:
    """S24b：段边界不在 tick 边界上的下达动作（调节项 switch_offset）。半开段 [starts, ends) 以 1/4 tick 为单位，
    覆盖 [0, 4·horizon)；取值与检查同 TrajectoryControls（有限、|u| ≤ 0.5）。字段名故意不叫 *_ticks：
    按 tick 读段边界的旧代码（applied_ticks、v7 的缓存和模型接口）遇到它会直接报错，不会把 1/4 tick 当成 tick。"""
    trajectory_id: int
    starts_subticks: np.ndarray
    ends_subticks: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        datasets.active().check_id(self.trajectory_id)
        for value in (self.starts_subticks, self.ends_subticks):
            if not isinstance(value, np.ndarray) or value.dtype != np.int64 or value.ndim != 1 or not value.size:
                raise ValueError("control subticks must be nonempty int64[S]")
        n = self.starts_subticks.size
        if (self.ends_subticks.shape != (n,) or not isinstance(self.values, np.ndarray) or self.values.dtype != np.float64
                or self.values.shape != (n, 2) or not np.isfinite(self.values).all()):
            raise ValueError("commands must be finite float64[S,2] in physical bounds")
        if np.any(np.abs(self.values) > .5):
            raise ValueError("commands must lie in physical bounds")
        end = int(self.ends_subticks[-1])
        if (self.starts_subticks[0] != 0 or end % SUBTICKS or end//SUBTICKS not in variants.HORIZONS
                or not np.array_equal(self.ends_subticks[:-1], self.starts_subticks[1:])
                or np.any(self.ends_subticks-self.starts_subticks <= 0)):
            raise ValueError(f"subtick controls must exactly cover [0,{SUBTICKS}·horizon) with horizon in {variants.HORIZONS}")

    @property
    def horizon(self) -> int:
        return int(self.ends_subticks[-1])//SUBTICKS


def horizon_of(controls) -> int:
    """下达动作覆盖的 tick 数：TrajectoryControls 是 32，LongControls 是它的 horizon。
    S24b 的 SubtickControls 不按 tick 分段，这里有意报错（逐 tick 的 applied_ticks 表示不了 tick 内部的切换）。"""
    if isinstance(controls, simulation.TrajectoryControls):
        return TICKS
    if isinstance(controls, LongControls):
        return controls.horizon
    if isinstance(controls, SubtickControls):
        raise ValueError("SubtickControls（switch_offset）的段边界在 tick 内部：用 applied_subticks，不能逐 tick 展开")
    raise ValueError("controls must be simulation.TrajectoryControls or systems.LongControls")


def shift_controls(controls, offset: float) -> SubtickControls:
    """S24b switch_offset：把按 tick 分段的下达动作的内部段边界整体往后挪 offset 个 tick（1/4 tick 的整数倍）。
    取值和段数不变（与 switch_offset=0 的同编号轨迹一一配对）；第一段变长 offset，最后一段变短 offset（段长 ≥ 1 > offset）。"""
    q = int(round(offset*SUBTICKS))
    if q not in (1, 2, 3) or q != offset*SUBTICKS:
        raise ValueError(f"switch_offset 必须是 {variants.SWITCH_OFFSETS[1:]} 之一")
    inner = SUBTICKS*controls.ends_ticks[:-1]+q
    end = SUBTICKS*horizon_of(controls)
    return SubtickControls(controls.trajectory_id, np.concatenate(([0], inner)).astype(np.int64),
                           np.concatenate((inner, [end])).astype(np.int64), controls.values.copy())


POLICY_HORIZON = 1.      # 秒：goal 策略按“1 秒内走到目标”给速度，u = (目标 − 估计位置)/(K·1 s)
POLICY_EXPLORE = .1      # goal 策略的探索噪声标准差（动作单位，随机流 9）


def control_period(system) -> float:
    """TT3-fix1（Codex TT3 #1）：一个控制 tick 的物理秒数。tabletop 是 tabletop.PERIOD = 0.125 s（TT3：8 帧/秒），其余场景都是
    PERIOD = 0.25 s。TT3-fix2：编码 manifest、缓存读出里的 time_seconds 仍是所有 v7 场景共用的模型时钟（一个 tick 记 0.25 s，
    runtime/cache.py 被 S18a 钉了 SHA，不能改），模型看到的控制和时长都以 tick 计、与它无关；tabletop 的物理时长按这里的值
    另记在 manifest 的 physical_tick_seconds 和编码报告里。"""
    if system == variants.TABLETOP:
        from . import tabletop
        return tabletop.PERIOD
    return PERIOD


def commanded_controls(trajectory_id: int):
    """模型看到的（下达的）动作。switch_offset = 0 时见 _commanded_ticks（TrajectoryControls 或 LongControls）；
    S24b switch_offset > 0 时是同一组段、边界往后挪 switch_offset 个 tick 的 SubtickControls。
    TT2：tabletop 的下达动作是生成器自己的“随机 + 找物体”分段（tabletop.default_segments，同一个随机流 1），见 tabletop_controls。"""
    spec = datasets.active()
    if spec.system == variants.TABLETOP:
        return tabletop_controls(trajectory_id)
    if spec.system in variants.LAW_SYSTEMS:
        return law_controls(trajectory_id)
    v = spec.knobs
    controls = _commanded_ticks(trajectory_id, v)
    return controls if not v.switch_offset else shift_controls(controls, v.switch_offset)


def tabletop_controls(trajectory_id: int) -> simulation.TrajectoryControls:
    """TT2：tabletop 的下达动作。环境按当前数据集的场景族抽（family 不写就是 train），动作在随机流 1 上按 tabletop.default_segments
    分段（开环：只用初始布局，不读仿真状态，所以核缓存的动作时不用跑 MuJoCo）。经 applied_ticks 展开后与
    tabletop.default_actions(同一环境) 逐位相同（测试核）。
    TT6（Jerry 2026-12-17 16:03 UTC 生成后验收）：环境和动作取验收通过的那一次抽样（tabletop.dataset_env，attempt 查
    tabletop.py 里的表，表外的编号现算）；第一次就通过的轨迹与 TT5 逐位相同。
    TT7（成对样本）：分支编号（tabletop.BRANCH_ID_BASE + 母轨迹号）取母轨迹的环境、分叉前的动作和分叉后的新抽样
    （tabletop.dataset_segments）。"""
    spec = datasets.active()
    if spec.system != variants.TABLETOP:
        raise ValueError(f"tabletop_controls 需要当前数据集是 tabletop，现在是 {spec.system}")
    from . import tabletop
    # TT6：生成后验收通过的那一次抽样；TT7：分支编号走母轨迹的环境和分支动作
    return simulation.TrajectoryControls(trajectory_id, *tabletop.dataset_segments(trajectory_id, spec.knobs.family or "train"))


def law_controls(trajectory_id: int):
    """DSET1：规律审计系统的下达动作（physlaw.core.commanded：流 1、1/4/8 段长、20% 零动作，只有 random 策略）。熵由
    physlaw 的系统序号给出、不经过当前数据集；登记后与 simulation.sample_controls（horizon 32）、_commanded_ticks（长时程）
    逐位相同（测试核）。horizon 32 是 TrajectoryControls，64、128 是 LongControls。"""
    spec = datasets.active()
    if spec.system not in variants.LAW_SYSTEMS:
        raise ValueError(f"law_controls 需要当前数据集是规律审计系统，现在是 {spec.system}")
    from .physlaw import core as law
    T = spec.knobs.horizon
    if spec.knobs.spec == law.V14_SPEC:
        # V14-integ：spec=4（数据规格 v1.4）的下达动作 = 生成后验收通过的那一次的 v1.4 排程（physlaw.v14_dataset.accepted），
        # manifest 的 controls.schedule 记协议记录、验收记录（第几次、被丢的各次和原因、截断段计数）和教材目录字段
        from .physlaw import schedule, v14_dataset
        acc = v14_dataset.accepted(spec.system, trajectory_id, spec.knobs.prand, spec.knobs.shape)
        return LongControls(trajectory_id, *schedule.arrays(acc.schedule), schedule=v14_dataset.record(acc))
    starts, ends, values = law.commanded(spec.system, trajectory_id, T)
    kind = simulation.TrajectoryControls if T == TICKS else LongControls
    return kind(trajectory_id, starts, ends, values)


def command_ticks(controls) -> np.ndarray:
    """下达动作逐 tick 展开成 [32,2]（不经延迟、增益、噪声、饱和）。只收 32 tick 的 TrajectoryControls：反事实探针和规划
    按 32 tick 的回合（长时程、时间采样它们直接报错）。"""
    if not isinstance(controls, simulation.TrajectoryControls):
        raise ValueError("command_ticks 只收 32 tick 的 simulation.TrajectoryControls")
    u = np.zeros((TICKS, 2))
    for a, b, value in zip(controls.starts_ticks, controls.ends_ticks, controls.values):
        u[a:b] = value
    return u


def tick_controls(trajectory_id: int, values) -> simulation.TrajectoryControls:
    """逐 tick 的下达动作 [32,2] → 每 tick 一段的 TrajectoryControls（经 applied_ticks 展开后与原分段写法逐位相同）。"""
    starts = np.arange(TICKS, dtype=np.int64)
    return simulation.TrajectoryControls(trajectory_id, starts, starts+1, np.array(values, dtype=np.float64))


def splice_window(recipient, donor, start: int, duration: int) -> simulation.TrajectoryControls:
    """反事实的下达动作：recipient 自己的下达动作，只把窗口 [start, start+duration) 换成 donor 的（S25a 修改，Codex 审核）。
    有执行延迟 delay 时，窗口开头几个 tick 执行的是窗口前已经下达的命令，它们必须仍是 recipient 自己的，反事实才只干预
    声明的窗口（模型评测里换的也只是窗口内的动作）。delay = 0 时窗口内的执行动作与直接用 donor 的整条动作逐位相同。"""
    if not (0 <= start and duration > 0 and start+duration <= TICKS):
        raise ValueError(f"窗口 [{start}, {start+duration}) 不在 [0, {TICKS}) 内")
    u = command_ticks(recipient)
    u[start:start+duration] = command_ticks(donor)[start:start+duration]
    return tick_controls(recipient.trajectory_id, u)


def _commanded_ticks(trajectory_id: int, v) -> simulation.TrajectoryControls:
    """模型看到的（下达的）动作。基础场景 = v6 的 sample_controls；调节项改动作抽样时用同一随机流按新规则抽。

    S21a 采集策略 policy：段长、零动作段和随机值照旧从流 1 抽（三种策略消耗流 1 的方式完全相同，所以段的边界和
    零动作段与 random 一一对应）；goal 把非零段的值换成“朝目标”的值，mixed 每个非零段按流 9 掷硬币二选一。
    “朝目标”是开环的：不跑仿真，用初值的受控点位置 p̂ 做航位推算 p̂ ← p̂ + K·u·段长，K 是下达动作到受控点速度的
    名义倍数（System.policy_anchor）。所以缓存核对动作（cache.py）时不用重跑仿真；执行时的增益、延迟、噪声、饱和
    和场景本身的动力学策略都不知道。

    S24a 长时程（horizon > 32）：同一个循环抽到 horizon 个 tick（流 1、流 9 都是接着抽），返回 LongControls。前 32 个 tick
    的逐 tick 动作与 horizon=32 相同；跨过 tick 32 的那一段在 horizon=32 时被截在 32，这里不截。
    """
    T = v.horizon
    if v.schedule == "v13":
        return schedule_controls(trajectory_id, T)
    if v.schedule == "v14":
        # V14-integ-dyn：下达动作 = 生成后验收通过的那一次的 v1.4 排程（po_jepa.v14_scenes.accepted）；manifest 的
        # controls.schedule 记协议记录、验收记录（第几次、被丢的各次和原因、截断段计数）和这一次的系数
        from . import v14_scenes
        acc = v14_scenes.accepted(datasets.active().system, trajectory_id, v.prand)
        from .physlaw import schedule
        return LongControls(trajectory_id, *schedule.arrays(acc.schedule), schedule=v14_scenes.record(acc))
    if not v.changes_controls() and T == TICKS:
        return simulation.sample_controls(trajectory_id)
    g = simulation._rng(trajectory_id, 1); lengths = variants.SEGMENT_SETS[v.segments]
    if v.policy != "random":
        g9 = simulation._rng(trajectory_id, 9)
        system = get()
        estimate, target, kin = system.policy_anchor(trajectory_id, variants.resolve(system.name, v, trajectory_id), g9)
    starts, ends, values, tick = [], [], [], 0
    while tick < T:
        length = int(g.choice(lengths)) if len(lengths) > 1 else lengths[0]
        value = np.zeros(2) if g.random() < v.zero else g.uniform(-.5, .5, 2)
        if v.policy != "random" and value.any():
            coin, explore = g9.random(), g9.normal(0., POLICY_EXPLORE, 2)
            if v.policy == "goal" or coin < .5:
                value = np.clip((target-estimate)/(kin*POLICY_HORIZON)+explore, -.5, .5)
        if v.axes == "x": value[1] = 0.
        if v.axes == "y": value[0] = 0.
        if v.policy != "random":
            estimate = estimate+kin*value*(min(tick+length, T)-tick)*PERIOD
        starts.append(tick); tick = min(tick+length, T); ends.append(tick); values.append(value)
    kind = simulation.TrajectoryControls if T == TICKS else LongControls
    return kind(trajectory_id, np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64),
                np.array(values, dtype=np.float64))


def applied_ticks(trajectory_id, v, controls) -> np.ndarray:
    """物理里实际执行的动作 [horizon,2]：下达动作 → 延迟 delay tick → 乘增益 → 加执行噪声（随机流 5，模型看不到）。
    S24a：长度 = 下达动作覆盖的 tick 数，必须等于 v.horizon（不许把 32 tick 的动作拿到长时程数据集上用，反之亦然）。"""
    T = horizon_of(controls)
    if T != v.horizon:
        raise ValueError(f"下达动作覆盖 {T} 个 tick，调节项的 horizon 是 {v.horizon}")
    u = np.zeros((T, 2))
    for a, b, value in zip(controls.starts_ticks, controls.ends_ticks, controls.values):
        u[a:b] = value
    if v.delay:
        u = np.concatenate((np.zeros((v.delay, 2)), u[:-v.delay]))
    u = v.gain*u
    if v.noise:
        u = u+simulation._rng(trajectory_id, 5).normal(0., v.noise, u.shape)
    if v.saturation is not None:      # S21a：执行器饱和，按分量截断（在增益和执行噪声之后）
        u = np.clip(u, -v.saturation, v.saturation)
    return u


def applied_subticks(trajectory_id, v, controls) -> np.ndarray:
    """S24b：物理里实际执行的动作 [4·horizon, 2]，以 1/4 tick 为单位。步骤和顺序与 applied_ticks 相同：展开 → 延迟 delay
    tick（= 4·delay 个 1/4 tick，前面补零）→ 乘增益 → 加执行噪声（流 5，仍是每个 tick 一个，[horizon,2]，同一 tick 的
    四个 1/4 tick 用同一个）→ 饱和。controls 按 tick 分段时结果就是 applied_ticks 每行重复 4 次（逐位相同）。"""
    if isinstance(controls, SubtickControls):
        T = controls.horizon
        starts, ends = controls.starts_subticks, controls.ends_subticks
    else:
        T = horizon_of(controls)
        starts, ends = SUBTICKS*controls.starts_ticks, SUBTICKS*controls.ends_ticks
    if T != v.horizon:
        raise ValueError(f"下达动作覆盖 {T} 个 tick，调节项的 horizon 是 {v.horizon}")
    u = np.zeros((SUBTICKS*T, 2))
    for a, b, value in zip(starts, ends, controls.values):
        u[a:b] = value
    if v.delay:
        d = SUBTICKS*v.delay
        u = np.concatenate((np.zeros((d, 2)), u[:-d]))
    u = v.gain*u
    if v.noise:
        u = u+np.repeat(simulation._rng(trajectory_id, 5).normal(0., v.noise, (T, 2)), SUBTICKS, axis=0)
    if v.saturation is not None:
        u = np.clip(u, -v.saturation, v.saturation)
    return u


# —— S24c：相机视野。camera_view(view) 里各画图函数在 view 的像素中心（画布坐标）上取值，输出 view.size 边长 ——
_VIEW = [None]


@contextmanager
def camera_view(view):
    """在这个上下文里，各场景的画图函数在 po_jepa.camera.View 的像素中心上画（只在 systems.raw_images() 里用：
    画布外的 SURROUND 和像素噪声由 po_jepa.timing 加）。"""
    old, _VIEW[0] = _VIEW[0], view
    try:
        yield
    finally:
        _VIEW[0] = old


def pixel_axes():
    """→ (行坐标 [R], 列坐标 [R])：输出像素中心在画布上的位置。不在相机里时就是 arange(256)+0.5（两者是同一个数组的值）。"""
    view = _VIEW[0]
    if view is None:
        x = np.arange(SIZE)+.5
        return x, x
    return view.rows(), view.cols()


def pixel_grid():
    """→ (row, col) [R,R]（indexing="ij"）。不在相机里时与 np.meshgrid(np.arange(256)+.5, np.arange(256)+.5, indexing="ij") 相同。"""
    r, c = pixel_axes()
    return np.meshgrid(r, c, indexing="ij")


def edge_width() -> float:
    """抗锯齿边缘的线性过渡宽度（画布像素）：默认 1；相机里是 max(1, 输出像素边长)。"""
    view = _VIEW[0]
    return 1. if view is None else max(1., view.scale)


# —— S24b：画“原始”画面（遮挡块之后、像素噪声和取整之前的 float64），timing 在它上面做曝光平均、加像素噪声 ——
_RAW = [False]


@contextmanager
def raw_images():
    """在这个上下文里，各场景的画图函数（compose、draw_fields、new_systems._finish、second_order._finish）返回
    像素噪声和 clip/取整之前的 float64 画面。timing 用它：同一帧 raw + 像素噪声 → clip → 取整，与原来的画法逐位相同。"""
    old, _RAW[0] = _RAW[0], True
    try:
        yield
    finally:
        _RAW[0] = old


def _noise_coarse() -> np.ndarray:
    """静态噪声纹理的 32×32 粗格（每格 8 像素）[32,32,1]，固定随机流 [1703, 77]。"""
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 77])))
    return g.normal(0., 8., (32, 32, 1))


def _texture(kind: str) -> np.ndarray:
    """背景：grid = v6 网格；plain = 纯色；checker = 32 像素棋盘；noise = 固定的静态噪声纹理（同一数据集所有帧相同）。
    S24c：相机里（camera_view）按视野像素的面积平均（po_jepa.camera.texture），[R,R,3]。"""
    if _VIEW[0] is not None:
        from . import camera
        return camera.texture(kind, _VIEW[0])
    if kind == "grid":
        return _background()
    row, col = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")
    if kind == "plain":
        return np.broadcast_to(BACKGROUND, (SIZE, SIZE, 3)).astype(np.float64)
    if kind == "checker":
        return np.where((((row//32)+(col//32)) % 2 == 0)[..., None], BACKGROUND, BACKGROUND+14.)
    coarse = _noise_coarse()
    return BACKGROUND+np.kron(coarse, np.ones((8, 8, 3)))[:SIZE, :SIZE]


# —— S21a 观察调节项：遮挡块、会动的干扰光点（new_systems 也用这两个函数，随机流由调用方给）——
OCCLUDER_SIZE = 48                          # 像素（= 1 个世界单位）
OCCLUDER_COLOR = np.array([110., 112., 120.])
DISTRACTOR_COLOR = np.array([150., 150., 150.])
MOVER_OMEGA = .6                            # rad/s，逆时针（y 向上）；所有干扰光点同一个角速度
MOVER_RADIUS = (40., 110.)                  # 像素，绕画面中心


def frame_ticks(L, ticks, horizon=TICKS):
    """每帧对应的 tick：整条轨迹（horizon+1 帧，默认 33）默认 0…horizon；单帧或几帧（反事实、规划）必须给出 ticks。"""
    if ticks is None:
        if L != horizon+1:
            raise ValueError("会动的干扰光点和像素噪声需要知道每帧的 tick：只画部分帧时要传 ticks")
        return np.arange(horizon+1)
    ticks = np.asarray(ticks)
    if (ticks.shape != (L,) or not (np.issubdtype(ticks.dtype, np.integer) or np.issubdtype(ticks.dtype, np.floating))
            or not np.isfinite(ticks).all() or ticks.min() < 0 or ticks.max() > horizon):
        raise ValueError(f"ticks 必须是 [L] 个 0…{horizon} 的数（像素噪声另要整数）")
    return ticks


def mover_centers(g, count, ticks) -> np.ndarray:
    """会动的干扰光点中心 [L,count,2]（行、列）：半径 r∈[40,110] 像素、初相 φ0 均匀（随机流 8），
    角度 φ0 + 0.6·t（t = tick·0.25 s）。位置只由当前角度决定、转速固定，所以只看一帧就能推出下一帧（仍是一阶）。"""
    r = g.uniform(*MOVER_RADIUS, count); phi0 = g.uniform(0., 2*np.pi, count)
    a = phi0[None, :]+MOVER_OMEGA*np.asarray(ticks, dtype=np.float64)[:, None]*PERIOD
    return np.stack((SIZE/2-r*np.sin(a), SIZE/2+r*np.cos(a)), -1)


def blend_spots(image, centers, color, sigma):
    """image [L,256,256,3] float；centers [L,K,2]（行、列）；按顺序叠加同一颜色的高斯亮斑。"""
    row, col = pixel_grid()
    for k in range(centers.shape[1]):
        r = centers[:, k, 0, None, None]; c = centers[:, k, 1, None, None]
        w = np.exp(-((col-c)**2+(row-r)**2)/(2*sigma**2))[..., None]
        image = image+(color-image)*w
    return image


def pixel_noise(g, sigma, shape, ticks=None, horizon=TICKS):
    """像素噪声（随机流 4）：整条轨迹一次抽 [horizon+1,256,256,3]（默认 33 帧），第 t 帧用第 t 份。
    画整条 33 帧且不给 ticks 时就是原来的一次抽取（逐位不变）；只画部分帧（反事实、规划，S21b）时按 ticks 取同一份噪声，
    所以单帧重画与整条轨迹的那一帧逐位相同。部分帧不给 ticks 报错（不静默地把第 0 帧的噪声用到别的 tick 上）。
    S24a：长时程按顺序多抽，前 33 帧的噪声与 horizon=32 相同。"""
    if ticks is None and shape[0] == horizon+1:
        return g.normal(0., sigma, shape)
    return g.normal(0., sigma, (horizon+1,)+tuple(shape[1:]))[frame_ticks(shape[0], ticks, horizon)]


def occlude(image, g, count):
    """不透明遮挡块：左上角在 [16, 256−16−48] 均匀取整（随机流 7），整条轨迹静止；画在场景之上、像素噪声之前。
    S24c：相机里按像素被遮挡块（几块的并集，重叠处不重复计）盖住的面积比例混合一次（完全盖住的像素就是遮挡块颜色；
    Codex 复审 S24c：原来逐块混色，两块重叠盖住同一半个像素时按 1 − (1 − ½)² = ¾ 算，偏深）。"""
    image = image.copy()
    corners = g.integers(16, SIZE-16-OCCLUDER_SIZE+1, (count, 2))
    if _VIEW[0] is None:
        for r, c in corners:
            image[:, r:r+OCCLUDER_SIZE, c:c+OCCLUDER_SIZE] = OCCLUDER_COLOR
        return image
    from . import camera
    cover = camera.occluder_cover(_VIEW[0], corners, float(OCCLUDER_SIZE))[..., None]
    return np.where(cover == 1., OCCLUDER_COLOR, image+(OCCLUDER_COLOR-image)*cover)


def compose(rc, colors, sigma, v, trajectory_id, backdrop=None, ticks=None):
    """可调渲染：背景 → （场景底图）→ 静止干扰光点 → 会动的干扰光点 → 场景光点 → 遮挡块 → 像素噪声。
    rc:[L,P,2]（行、列）。ticks：每帧的 tick，会动的干扰光点和像素噪声要用（见 frame_ticks）；
    只画部分帧时不管开没开这两项都必须给、且在 0…horizon 内（Codex 复审 S24a：原来只在两项开着时才核）。"""
    L = rc.shape[0]
    frame_ticks(L, ticks, v.horizon)
    base = _texture(v.background).astype(np.float64)
    if backdrop is not None:
        base = base+backdrop[..., None]*np.array([30., 34., 40.])
    if v.distractors:
        g = simulation._rng(trajectory_id, 3)
        fixed = g.uniform(24., SIZE-24., (v.distractors, 2))
        row, col = pixel_grid()
        for r, c in fixed:
            w = np.exp(-((col-c)**2+(row-r)**2)/(2*sigma**2))[..., None]
            base = base+(np.array([150., 150., 150.])-base)*w
    row, col = pixel_grid()
    image = np.broadcast_to(base, (L,)+base.shape).copy()
    if v.movers:
        centers = mover_centers(simulation._rng(trajectory_id, 8), v.movers, frame_ticks(L, ticks, v.horizon))
        image = blend_spots(image, centers, DISTRACTOR_COLOR, sigma)
    for p in range(rc.shape[1]):
        r = rc[:, p, 0, None, None]; c = rc[:, p, 1, None, None]
        w = np.exp(-((col-c)**2+(row-r)**2)/(2*sigma**2))[..., None]
        image = image+(colors[p]-image)*w
    if v.occluders:
        image = occlude(image, simulation._rng(trajectory_id, 7), v.occluders)
    if _RAW[0]:
        return image
    if v.pixel_noise:
        image = image+pixel_noise(simulation._rng(trajectory_id, 4), v.pixel_noise, image.shape, ticks, v.horizon)
    return np.rint(np.clip(image, 0., 255.)).astype(np.uint8)


def _rk4_trajectory(field, q0: np.ndarray, controls, steps_per_tick: int, check) -> np.ndarray:
    """分段常数控制下的 RK4 参考解；返回 33 个 tick 端点 [33,D] float64。"""
    q = q0.copy(); out = [q.copy()]; h = PERIOD/steps_per_tick; seg = 0
    for tick in range(TICKS):
        while controls.ends_ticks[seg] <= tick: seg += 1
        u = controls.values[seg]
        for _ in range(steps_per_tick):
            k1 = field(q, u); k2 = field(q+h*k1/2, u); k3 = field(q+h*k2/2, u); k4 = field(q+h*k3, u)
            q = q+h*(k1+2*k2+2*k3+k4)/6
        check(q)
        out.append(q.copy())
    return np.stack(out)


def _no_prand_reference(name):
    """双井、多粒子的 reference_trajectory 是 v6 原式（不读调节项）。当前数据集是这个场景且 prand 开着时直接报错，
    免得静默返回基础物理（Codex PRAND1 F1）；逐轨迹参数的轨迹走 frames() / variant_trajectory。"""
    spec = datasets.active()
    if spec.system == name:
        variants.require_dataset_params(spec.knobs, f"{name}.reference_trajectory")


@dataclass(frozen=True)
class System:
    name: str
    state_dim: int
    description: str

    def initial_state(self, trajectory_id: int) -> np.ndarray: raise NotImplementedError
    def reference_trajectory(self, trajectory_id: int, *, steps_per_tick: int = 128) -> np.ndarray: raise NotImplementedError
    def render(self, states: np.ndarray) -> np.ndarray: raise NotImplementedError

    def frames(self, trajectory_id: int) -> tuple[np.ndarray, np.ndarray]:
        """返回 (隐藏状态 [33,D], 画面 [33,256,256,3] uint8)。基础场景走原实现（逐位不变），有调节项时走可调实现。
        S24a：horizon > 32 时是 [horizon+1, …]（horizon 也是调节项，走可调实现）。S24b 时间采样调节项起作用时走 timing。"""
        v = datasets.active().knobs
        if v.resampled():
            from . import timing
            return timing.frames(self, trajectory_id)
        if v.is_default:
            states = self.reference_trajectory(trajectory_id)
            return states, self.render(states)
        states = self.variant_trajectory(trajectory_id, v)
        return states, self.draw(states, trajectory_id, v)

    # —— 可调实现（v7 可调数据集）——
    def variant_trajectory(self, trajectory_id, v, *, controls=None, start=0, state=None, ticks=None):
        """分段常数“执行”动作下的 RK4（每 tick 128 步）；可从任意 tick 的给定状态出发（反事实探针用）。

        S21a 过程噪声：dq = f(q,u) dt + σ dW。漂移每个子步用 RK4，噪声在子步末尾加 σ·√h·ξ（加性噪声的
        Euler–Maruyama）。ξ 是随机流 6 一次抽好的 [horizon,128,D] 标准正态（默认 [32,128,D]），按绝对 tick 取，所以从任意
        tick 出发的反事实仿真用的是同一份噪声（同一起点、同一噪声、只换动作）；长时程的前 32 个 tick 与 horizon=32 相同。
        """
        u = applied_ticks(trajectory_id, v, commanded_controls(trajectory_id) if controls is None else controls)
        T = len(u)
        vr = variants.resolve(self.name, v, trajectory_id)     # PRAND：这条轨迹的参数（prand 关时就是 v 本身）
        q = (self.vinitial(trajectory_id, vr) if state is None else np.asarray(state, dtype=np.float64)).copy()
        xi = simulation._rng(trajectory_id, 6).standard_normal((T, 128, q.shape[0])) if v.process_noise else None
        return self.integrate(q, u, vr, start, T if ticks is None else start+ticks, trajectory_id, v.process_noise, xi)

    def integrate(self, q, u, vr, start, stop, trajectory_id=None, process_noise=0., xi=None):
        """variant_trajectory 的积分循环本身（V14-integ-dyn 从 variant_trajectory 原样拆出，运算顺序不变）：从 tick=start 的状态 q
        按执行动作 u[start:stop] 推进到 tick=stop，每 tick RK4 128 步，vr = 已定参数的调节项（variants.resolve）。
        不读当前数据集，所以 schedule=v14 的生成后验收（po_jepa.v14_scenes）能在定下动作之前调用。→ [stop−start+1, D]。"""
        q = np.asarray(q, dtype=np.float64).copy()
        out = [q.copy()]; h = PERIOD/128
        if self.time_dependent(vr):
            # CTX：右端随绝对时间变（只有 double_well 的 tilt_drift）；RK4 四个阶段各取自己的时刻 t_n、t_n + h/2、t_n + h/2、t_n + h
            g = lambda x, ut, t: self.vfield_at(x, ut, vr, t)+self.wall(x)
        else:
            f = lambda x, ut: self.vfield(x, ut, vr)+self.wall(x)
            g = lambda x, ut, t: f(x, ut)
        if process_noise:
            scale = process_noise*math.sqrt(h)
        for tick in range(start, stop):
            for sub in range(128):
                t = (tick+sub/128)*PERIOD
                k1 = g(q, u[tick], t); k2 = g(q+h*k1/2, u[tick], t+h/2)
                k3 = g(q+h*k2/2, u[tick], t+h/2); k4 = g(q+h*k3, u[tick], t+h)
                q = q+h*(k1+2*k2+2*k3+k4)/6
                if process_noise:
                    q = q+scale*xi[tick, sub]
            if not np.isfinite(q).all() or np.abs(q).max() > self.BOUND:
                raise ValueError(f"{self.name} state left the rendered domain (trajectory {trajectory_id})")
            out.append(q.copy())
        return np.stack(out)

    WALL = None    # 可调版本的外围软墙位置（每个坐标）；None = 无

    def time_dependent(self, v) -> bool:
        """CTX：右端是否随绝对时间变（默认不变；double_well 的 tilt_drift > 0 时变）。"""
        return False

    def vfield_at(self, q, u, v, t):
        """CTX：时刻 t（秒，从轨迹起点算）的右端；不随时间变的场景就是 vfield。"""
        return self.vfield(q, u, v)

    def wall(self, q):
        """软墙：坐标超过 WALL 后受 20·(|q|−WALL) 的回推，大增益/大参数时把小球留在画面里（基础场景不用）。"""
        if self.WALL is None:
            return 0.
        return -20.*np.sign(q)*np.maximum(np.abs(q)-self.WALL, 0.)

    def draw(self, states, trajectory_id, v, ticks=None):
        rc, colors, sigma = self.spots(states, variants.resolve(self.name, v, trajectory_id))
        return compose(rc, colors, v.sigma or sigma, v, trajectory_id, self.backdrop(v), ticks)

    def backdrop(self, v):
        return None

    def hidden(self, states):
        """variant_trajectory 的（可续算）状态 → frames() 返回的隐藏状态。粒子类场景两者相同；gray_scott 要池化（S21b）。"""
        return states

    def policy_anchor(self, trajectory_id, v, g):
        """S21a 采集策略的开环推算起点：(受控点初值 p̂0 [2], 目标 [2], 下达动作到受控点速度的倍数 K)。
        粒子类场景：受控点是状态前两维（多粒子是第 0 个粒子，Van der Pol 是相平面点），dq/dt 里动作的系数是 1；
        目标在 [−1.5,1.5]² 均匀（随机流 9 的前两个数）。"""
        return self.vinitial(trajectory_id, v)[:2].copy(), g.uniform(-1.5, 1.5, 2), 1.


class DoubleWell(System):
    """v6 原系统，直接调用 simulation.py。"""
    def initial_state(self, trajectory_id): return simulation.initial_state(trajectory_id)
    def reference_trajectory(self, trajectory_id, *, steps_per_tick=128):
        _no_prand_reference(self.name)
        return simulation.reference_trajectory(trajectory_id, steps_per_tick=steps_per_tick)
    def render(self, states): return simulation.render_positions(states)

    # —— 可调版本（v6 原式：耦合 0.25、无倾斜）——
    SCALE = 48.
    BOUND = 2.6
    WALL = 2.3

    # CTX：tilt_drift 的周期（秒）：一整条 32 tick 的轨迹
    DRIFT_PERIOD = 32*PERIOD

    def vfield(self, q, u, v):
        tilt = v.param(self.name, "tilt")
        if self.time_dependent(v):
            # 倾斜随时间变：不带时刻的调用（时间采样、学到物理检验里的真定律）会静默用错倾斜，所以直接拒绝
            raise ValueError("double_well with tilt_drift is time dependent: use vfield_at (plain variant trajectories only)")
        return self._field(q, u, v, tilt)

    def time_dependent(self, v) -> bool:
        return v.param(self.name, "tilt_drift") != 0

    def vfield_at(self, q, u, v, t):
        """CTX 阳性对照：tilt(t) = tilt + A·sin(2πt/DRIFT_PERIOD)（模块 variants.PARAMS 的说明）。A = 0 时就是 vfield。"""
        if not self.time_dependent(v):
            return self.vfield(q, u, v)
        tilt = v.param(self.name, "tilt")+v.param(self.name, "tilt_drift")*math.sin(2*math.pi*t/self.DRIFT_PERIOD)
        return self._field(q, u, v, tilt)

    def _field(self, q, u, v, tilt):
        c = v.param(self.name, "coupling")
        a1, a3, ky, drive = (v.param(self.name, n) for n in ("a1", "a3", "k_y", "drive"))
        x, y = q
        # PRAND：每一项的系数都是参数；默认 1.0 时 1.0·x = x、(−1.0)·y = −y 在浮点下精确，与原式 x − x³ − c·y + tilt + u 逐位相同
        return np.array([a1*x-a3*x**3-c*y+tilt+drive*u[0], -ky*y-c*x+drive*u[1]])

    def vinitial(self, trajectory_id, v):
        a = int(dict(v.params).get("accept_attempt", 0))
        if a == 0:
            return simulation.initial_state(trajectory_id)
        # V14-integ-dyn：schedule=v14 生成后验收的第 a 次重抽（variants.trajectory_params 记 accept_attempt）：
        # simulation.initial_state 的同一抽法，流 0 的熵换成 learnability.retry_entropy(熵, a)（v14_scenes.dw_initial）
        from . import v14_scenes
        return v14_scenes.dw_initial(trajectory_id, a)

    def spots(self, states, v):
        rc = np.stack((128-self.SCALE*states[:, 1], 128+self.SCALE*states[:, 0]), -1)[:, None]
        return rc, np.array([COLORS[v.color]]), 8.


class VanDerPol(System):
    """dx/dt = v + u_x，dv/dt = μ(1−x²)v − x + u_y，μ = 0.5；极限环振幅约 2，周期约 6.4 s。

    画面：相平面上一个光点，中心列 = 128 + 27x，中心行 = 128 − 27v；状态域 |x|,|v| ≤ 4.6。
    """
    MU = .5
    SCALE = 27.
    BOUND = 4.6     # 基础场景实测最大 3.68；可调版本（大增益/大 μ）有软墙，留出余量（128±27·4.6 像素仍在画面内）
    WALL = 3.8

    def initial_state(self, trajectory_id):
        g = simulation._rng(trajectory_id, 0)
        return g.uniform(-2.5, 2.5, 2)

    def field(self, q, u):
        x, v = q
        return np.array([v+u[0], self.MU*(1-x*x)*v-x+u[1]])

    def _check(self, q):
        if not np.isfinite(q).all() or np.abs(q).max() > self.BOUND:
            raise ValueError("van_der_pol state left the rendered domain")

    def reference_trajectory(self, trajectory_id, *, steps_per_tick=128):
        c = simulation.sample_controls(trajectory_id)
        return _rk4_trajectory(self.field, self.initial_state(trajectory_id), c, steps_per_tick, self._check)

    def render(self, states):
        rc = np.stack((128-self.SCALE*states[:, 1], 128+self.SCALE*states[:, 0]), -1)[:, None]
        return _spots(rc, np.array([[230., 150., 50.]]), 8.)

    def vfield(self, q, u, v):
        x, w = q
        mu = v.param(self.name, "mu")
        return np.array([w+u[0], mu*(1-x*x)*w-x+u[1]])

    def vinitial(self, trajectory_id, v):
        return self.initial_state(trajectory_id)

    def spots(self, states, v):
        rc = np.stack((128-self.SCALE*states[:, 1], 128+self.SCALE*states[:, 0]), -1)[:, None]
        return rc, np.array([COLORS[v.color]]), 8.


class MultiParticle(System):
    """3 个过阻尼粒子：dq_i/dt = −k q_i + Σ_j a (q_i−q_j) exp(−|q_i−q_j|²/(2s²)) + [i=0]·u。

    k = 0.5，a = 1.5，s = 0.4。动作只直接推第 0 个（橙色）粒子，另两个（青、品红）靠相互作用被带动。
    画面：中心列 = 128 + 48x，中心行 = 128 − 48y（与双势阱同尺度），亮斑 σ = 6 像素；状态域 |x|,|y| ≤ 2.4。
    """
    K, A, S = .5, 1.5, .4
    N = 3
    SCALE = 48.
    BOUND = 2.4
    WALL = 2.1
    COLORS = np.array([[230., 150., 50.], [60., 190., 220.], [210., 80., 180.]])

    def initial_state(self, trajectory_id):
        g = simulation._rng(trajectory_id, 0)
        return g.uniform(-1.5, 1.5, 2*self.N)

    def field(self, q, u):
        p = q.reshape(self.N, 2)
        d = p[:, None, :]-p[None, :, :]
        w = np.exp(-(d**2).sum(-1)/(2*self.S**2))
        np.fill_diagonal(w, 0.)
        f = -self.K*p+self.A*(w[..., None]*d).sum(1)
        f[0] += u
        return f.reshape(-1)

    def _check(self, q):
        if not np.isfinite(q).all() or np.abs(q).max() > self.BOUND:
            raise ValueError("multi_particle state left the rendered domain")

    def reference_trajectory(self, trajectory_id, *, steps_per_tick=128):
        _no_prand_reference(self.name)
        c = simulation.sample_controls(trajectory_id)
        return _rk4_trajectory(self.field, self.initial_state(trajectory_id), c, steps_per_tick, self._check)

    def render(self, states):
        p = states.reshape(states.shape[0], self.N, 2)
        rc = np.stack((128-self.SCALE*p[..., 1], 128+self.SCALE*p[..., 0]), -1)
        return _spots(rc, self.COLORS, 6.)

    EXTRA_COLORS = np.array([[240., 220., 60.], [120., 220., 120.]])     # 第 4、5 个粒子：黄、绿

    def vfield(self, q, u, v):
        n = v.param(self.name, "n"); a = v.param(self.name, "repulsion"); k = v.param(self.name, "trap")
        p = q.reshape(n, 2)
        d = p[:, None, :]-p[None, :, :]
        w = np.exp(-(d**2).sum(-1)/(2*self.S**2))
        np.fill_diagonal(w, 0.)
        f = -k*p+a*(w[..., None]*d).sum(1)
        f[0] += v.param(self.name, "drive")*u          # PRAND：动作系数（默认 1.0·u = u，逐位不变）
        return f.reshape(-1)

    def vinitial(self, trajectory_id, v):
        g = simulation._rng(trajectory_id, 0)
        return g.uniform(-1.5, 1.5, 2*v.param(self.name, "n"))

    def spots(self, states, v):
        n = v.param(self.name, "n")
        p = states.reshape(states.shape[0], n, 2)
        rc = np.stack((128-self.SCALE*p[..., 1], 128+self.SCALE*p[..., 0]), -1)
        colors = np.concatenate((self.COLORS, self.EXTRA_COLORS))[:n].copy()
        colors[0] = COLORS[v.color]
        return rc, colors, 6.


class AdvectionDiffusion(System):
    """周期单位方域上的浓度场：∂c/∂t = D∇²c − w·∇c，w = 0.4·u（域长/秒），D = 2×10⁻⁴。

    初值是 3 个高斯团（中心均匀、σ∈[0.05,0.12]、幅值∈[0.6,1]，周期延拓）。
    分段常数控制下按 256×256 傅里叶模精确推进，没有时间离散误差。
    画面：每个像素就是一个格点，颜色 = 背景 + (橙色 − 背景)·clip(c,0,1)。
    隐藏状态（只供诊断）：16×16 平均池化后的浓度，展平为 256 维。
    """
    D = 2e-4
    FLOW = .4
    BLOBS = 3

    def initial_state(self, trajectory_id):
        g = simulation._rng(trajectory_id, 0)
        centers = g.uniform(0., 1., (self.BLOBS, 2))
        sigmas = g.uniform(.05, .12, self.BLOBS)
        amps = g.uniform(.6, 1., self.BLOBS)
        return np.concatenate((centers.reshape(-1), sigmas, amps))

    def _field0(self, params):
        b = self.BLOBS
        centers = params[:2*b].reshape(b, 2); sigmas = params[2*b:3*b]; amps = params[3*b:]
        x = (np.arange(SIZE)+.5)/SIZE
        c = np.zeros((SIZE, SIZE))
        for (cx, cy), s, a in zip(centers, sigmas, amps):
            dx = np.min(np.abs(x[None, :]-cx+np.array([-1., 0., 1.])[:, None]), 0)
            dy = np.min(np.abs(x[None, :]-cy+np.array([-1., 0., 1.])[:, None]), 0)
            # 行 = y（向下为正，画面坐标），列 = x
            c += a*np.exp(-(dy[:, None]**2+dx[None, :]**2)/(2*s*s))
        return c

    def fields(self, trajectory_id) -> np.ndarray:
        """[33,256,256] float64 浓度场。"""
        c = simulation.sample_controls(trajectory_id)
        k = np.fft.fftfreq(SIZE, d=1./SIZE)*2*np.pi
        ky, kx = np.meshgrid(k, k, indexing="ij")
        spectrum = np.fft.fft2(self._field0(self.initial_state(trajectory_id)))
        out = [np.fft.ifft2(spectrum).real]; seg = 0
        for tick in range(TICKS):
            while c.ends_ticks[seg] <= tick: seg += 1
            wx, wy = self.FLOW*c.values[seg]
            # 画面行向下，物理 y 向上：u_y > 0 让染料向上（行号减小）移动
            factor = np.exp((-self.D*(kx**2+ky**2)-1j*(kx*wx-ky*wy))*PERIOD)
            spectrum = spectrum*factor
            out.append(np.fft.ifft2(spectrum).real)
        return np.stack(out)

    def reference_trajectory(self, trajectory_id, *, steps_per_tick=128):
        f = self.fields(trajectory_id)
        return f.reshape(f.shape[0], 16, 16, 16, 16).mean((2, 4)).reshape(f.shape[0], -1)

    def render(self, states):
        raise ValueError("advection_diffusion renders from full fields; use frames()")

    def render_fields(self, fields):
        w = np.clip(fields, 0., 1.)[..., None]
        bg = _background()[None]
        return np.rint(bg+(np.array([230., 150., 50.])-bg)*w).astype(np.uint8)

    def frames(self, trajectory_id):
        v = datasets.active().knobs
        if v.resampled():
            from . import timing
            return timing.frames(self, trajectory_id)
        if not v.is_default:
            f = self.variant_fields(trajectory_id, v)
            states = f.reshape(f.shape[0], 16, 16, 16, 16).mean((2, 4)).reshape(f.shape[0], -1)
            return states, self.draw_fields(f, trajectory_id, v)
        f = self.fields(trajectory_id)
        states = f.reshape(f.shape[0], 16, 16, 16, 16).mean((2, 4)).reshape(f.shape[0], -1)
        return states, self.render_fields(f)

    def variant_initial(self, trajectory_id, v):
        b = v.param(self.name, "blobs")
        g = simulation._rng(trajectory_id, 0)
        centers = g.uniform(0., 1., (b, 2)); sigmas = g.uniform(.05, .12, b); amps = g.uniform(.6, 1., b)
        x = (np.arange(SIZE)+.5)/SIZE
        c = np.zeros((SIZE, SIZE))
        for (cx, cy), s_, a in zip(centers, sigmas, amps):
            dx = np.min(np.abs(x[None, :]-cx+np.array([-1., 0., 1.])[:, None]), 0)
            dy = np.min(np.abs(x[None, :]-cy+np.array([-1., 0., 1.])[:, None]), 0)
            c += a*np.exp(-(dy[:, None]**2+dx[None, :]**2)/(2*s_*s_))
        return c

    def variant_fields(self, trajectory_id, v, *, controls=None, start=0, field=None, ticks=None):
        """可调版本：扩散系数、流速比例、团数；执行动作经 applied_ticks（增益、延迟、噪声）。"""
        u = applied_ticks(trajectory_id, v, commanded_controls(trajectory_id) if controls is None else controls)
        T = len(u)
        D, flow = v.param(self.name, "diffusion"), v.param(self.name, "flow")
        k = np.fft.fftfreq(SIZE, d=1./SIZE)*2*np.pi
        ky, kx = np.meshgrid(k, k, indexing="ij")
        spectrum = np.fft.fft2(self.variant_initial(trajectory_id, v) if field is None else field)
        out = [np.fft.ifft2(spectrum).real]
        for tick in range(start, T if ticks is None else start+ticks):
            wx, wy = flow*u[tick]
            spectrum = spectrum*np.exp((-D*(kx**2+ky**2)-1j*(kx*wx-ky*wy))*PERIOD)
            out.append(np.fft.ifft2(spectrum).real)
        return np.stack(out)

    def draw_fields(self, fields, trajectory_id, v, ticks=None):
        """ticks：每帧的 tick，只画部分帧且有像素噪声时必须给（见 pixel_noise）。
        S24c：相机里先把 256 格的浓度场在视野像素中心上周期双线性插值（po_jepa.camera.sample_field）。
        只画部分帧时 ticks 无条件必须给、且在 0…horizon 内（Codex 复审 S24a）。"""
        frame_ticks(len(fields), ticks, v.horizon)
        if _VIEW[0] is not None:
            from . import camera
            fields = camera.sample_field(fields, 1.)
        w = np.clip(fields, 0., 1.)[..., None]
        bg = _texture(v.background)[None]
        image = bg+(np.array(COLORS[v.color])-bg)*w
        if v.occluders:
            image = occlude(image, simulation._rng(trajectory_id, 7), v.occluders)
        if _RAW[0]:
            return image
        if v.pixel_noise:
            image = image+pixel_noise(simulation._rng(trajectory_id, 4), v.pixel_noise, image.shape, ticks, v.horizon)
        return np.rint(np.clip(image, 0., 255.)).astype(np.uint8)


class Landscape(System):
    """势能地形族（v7 可调数据集新增）：过阻尼小球 dq/dt = −depth·∇V(q) − ∇V_wall(q) + drive·u。
    drive（2026-12-05 加）是动作驱动强度，场景自己的物理常数（默认 1 = 原式，乘 1.0 逐位不变）；不是 P4 的执行增益 gain。
    v8 基础场景是 `landscape~depth=0.25,drive=2,shape=multi_well`（protocols.SCENES）：depth=1 时弛豫时间只有半个 tick，
    100 条里 0 次越阱，动作几乎改不了终点；depth=0.25、drive=2 时每条平均约 0.5 次越阱，势能和动作对终点的作用相当
    （unified-plan/scenes/2026-12-05_scene-fixes-spec.md）。

    shape 选地形（都是一阶系统，画面上能看到小球位置与地形底图）：
    - multi_well：V = (x²−1)² + (y²−1)²，四个势阱在 (±1, ±1)；
    - ring：V = (x²+y²−1)²，半径 1 的环形槽；
    - periodic：V = 0.5(cos πx + cos πy)，周期排列的势阱；
    - obstacles：三个高斯形障碍物 V = Σ 1.5·exp(−|q−c|²/(2·0.3²))，外加弱中心势 0.1|q|²。
    外围软墙：|x| 或 |y| 超过 2 后有 20·(|q|−2) 的回推（System.wall），保证小球留在画面里。
    画面：中心列 = 128 + 48x，中心行 = 128 − 48y；地形画成暗色底图（静态，每条轨迹相同）。
    """
    SCALE = 48.
    BOUND = 2.6
    WALL = 2.
    OBSTACLES = np.array([[.9, .4], [-.7, .8], [-.2, -1.]])

    def reference_trajectory(self, trajectory_id, *, steps_per_tick=128):
        return self.variant_trajectory(trajectory_id, datasets.active().knobs)

    def render(self, states):
        raise ValueError("landscape 只有可调实现：用 frames()")

    def potential_grad(self, q, shape):
        x, y = q
        if shape == "multi_well":
            g = np.array([4*x*(x*x-1), 4*y*(y*y-1)])
        elif shape == "ring":
            g = 4*(x*x+y*y-1)*np.array([x, y])
        elif shape == "periodic":
            g = -.5*math.pi*np.array([math.sin(math.pi*x), math.sin(math.pi*y)])
        else:
            d = q[None, :]-self.OBSTACLES
            w = 1.5*np.exp(-(d**2).sum(-1)/(2*.3**2))
            g = (-(w[:, None]*d)/.3**2).sum(0)+.2*q
        return g

    def potential(self, x, y, shape):
        if shape == "multi_well":
            return (x*x-1)**2+(y*y-1)**2
        if shape == "ring":
            return (x*x+y*y-1)**2
        if shape == "periodic":
            return .5*(np.cos(np.pi*x)+np.cos(np.pi*y))
        return sum(1.5*np.exp(-((x-a)**2+(y-b)**2)/(2*.3**2)) for a, b in self.OBSTACLES)+.1*(x*x+y*y)

    def vfield(self, q, u, v):
        return -v.param(self.name, "depth")*self.potential_grad(q, v.shape)+v.param(self.name, "drive")*u

    def policy_anchor(self, trajectory_id, v, g):
        """goal 策略的开环推算：同 System.policy_anchor，只是下达动作到小球速度的倍数是 drive（dq/dt 里 u 的系数），
        所以“1 秒内走到目标”的下达动作 = (目标 − 位置)/drive（不计势能）。drive = 1 时与 System.policy_anchor 逐位相同。"""
        p0, target, _ = super().policy_anchor(trajectory_id, v, g)
        return p0, target, float(v.param(self.name, "drive"))

    def vinitial(self, trajectory_id, v):
        return simulation._rng(trajectory_id, 0).uniform(-1.8, 1.8, 2)

    def spots(self, states, v):
        rc = np.stack((128-self.SCALE*states[:, 1], 128+self.SCALE*states[:, 0]), -1)[:, None]
        return rc, np.array([COLORS[v.color]]), 8.

    def backdrop(self, v):
        """地形底图：势能低处亮、高处暗，归一化到 [0,1]（像素 32 网格中心采样）。
        S24c：相机里在视野像素中心上取势能，归一化仍用画布 256×256 像素中心上的最小、最大值（缩放、平移不改变底图亮度）。"""
        c = (np.arange(SIZE)+.5-128)/self.SCALE
        x, y = np.meshgrid(c, -c)
        V = np.minimum(self.potential(x, y, v.shape), 3.)
        lo, hi = V.min(), V.max()
        if _VIEW[0] is not None:
            rows, cols = pixel_axes()
            x, y = np.meshgrid((cols-128)/self.SCALE, -(rows-128)/self.SCALE)
            V = np.minimum(self.potential(x, y, v.shape), 3.)
        return 1.-(V-lo)/(hi-lo+1e-12)


class NewSystem(System):
    """S20b：v8 新场景的登记。物理与渲染在 po_jepa.new_systems（S20a），这里只接三样东西：
    当前数据集的调节项（物理参数 dict(v.params) + 观察项 v）、下达动作 commanded_controls、执行动作 applied_ticks
    （增益、延迟、执行噪声）。新场景没有 v6 原实现要保持逐位不变，基础场景和有调节项时走同一条路径。
    new_systems 在方法里才导入：它自己导入本模块，而且 v7 的 5 个场景不需要加载它。
    """

    def _impl(self, trajectory_id, v=None, controls=None):
        """→ (new_systems 里的实现, 执行动作 [horizon,2]（默认 [32,2]）, 当前数据集的调节项)。controls：下达动作，None = 这条轨迹自己的
        （反事实探针、规划换成别的动作）。v：调用方以为的调节项，必须就是当前数据集的（S21b：探针和规划传进来的 v）。"""
        spec = datasets.active()
        if spec.system != self.name:
            # 动作、随机流和调节项都按当前数据集取，系统不一致会静默拿到别的场景的随机流和参数
            raise ValueError(f"{self.name} 需要当前数据集是 {self.name}，现在是 {spec.system}")
        if v is not None and v != spec.knobs:
            raise ValueError(f"{self.name}：传入的调节项与当前数据集 {spec.tag} 的不一致")
        v = spec.knobs
        c = commanded_controls(trajectory_id) if controls is None else controls
        return self._impl_of(v), applied_ticks(trajectory_id, v, c), v

    def _impl_of(self, v):
        """物理与渲染的实现对象。V14-integ-dyn：二阶场景在 schedule=v14 下按 second_order.impl 取 v1.4 的实现。"""
        return self._module().SYSTEMS[self.name]

    def _module(self):
        """物理与渲染所在的模块（S23b：SecondOrderSystem 换成 second_order）。"""
        from . import new_systems
        return new_systems

    def frames(self, trajectory_id):
        if datasets.active().knobs.resampled():
            from . import timing
            return timing.frames(self, trajectory_id)
        impl, u, v = self._impl(trajectory_id)
        return impl.frames(trajectory_id, u, variants.trajectory_params(self.name, v, trajectory_id), v)

    def render(self, states):
        raise ValueError(f"{self.name} 的画面要用 frames() 生成")

    @staticmethod
    def _window(start, state, ticks, horizon=TICKS):
        """反事实/规划的续算区间检查：start>0 时必须给出 tick=start 的状态。→ 推进的 tick 数。horizon：轨迹的 tick 数（S24a）。"""
        ticks = horizon-start if ticks is None else ticks
        if type(start) is not int or type(ticks) is not int or not (0 <= start and 0 <= ticks and start+ticks <= horizon):
            raise ValueError(f"续算区间必须是整数 0 ≤ start ≤ start+ticks ≤ {horizon}")
        if start > 0 and state is None:
            raise ValueError("从 tick>0 出发要给出那一刻的状态 state")
        return ticks

    def variant_trajectory(self, trajectory_id, v, *, controls=None, start=0, state=None, ticks=None):
        """S21b：反事实探针（tools/probe_actions.py）和规划（tools/plan_v7.py）用的续算接口，参数与 System.variant_trajectory
        相同：从 tick=start 的（可续算）状态 state 出发，用下达动作 controls（经 applied_ticks）推进 ticks 个 tick，
        返回 [ticks+1, …]。state=None、start=0 时从这条轨迹的初值出发，整条结果与 frames() 用的仿真逐位相同。"""
        raise NotImplementedError

    def draw(self, states, trajectory_id, v, ticks=None):
        raise NotImplementedError


class GrayScottSystem(NewSystem):
    """Gray–Scott 反应扩散，动作移动注入点（new_systems.GrayScott）。隐藏状态 514 维：U、V 各 16×16 池化 + 注入点。

    S21b：池化后的隐藏状态不能续算，所以 variant_trajectory 返回的是完整状态（GrayScott.pack：U、V 各 128×128 展平，
    再接注入点 p，共 32770 维）；hidden() 把它池化成 frames() 的 514 维隐藏状态，draw() 从它画画面。"""

    def reference_trajectory(self, trajectory_id, *, steps_per_tick=None):
        """steps_per_tick：每个 tick 的分裂步数，None = 生产步长 DT=0.5（每 tick 40 步）。S20b 审核：以前静默忽略这个参数，
        现在按 dt = UNITS_PER_TICK/steps_per_tick 传下去（烧入用同一个 dt；必须整除，否则 _run 报错）。"""
        impl, u, v = self._impl(trajectory_id)
        dt = None if steps_per_tick is None else impl.UNITS_PER_TICK/steps_per_tick
        return impl.states(*impl.fields(trajectory_id, u, dict(v.params), dt=dt))

    def variant_trajectory(self, trajectory_id, v, *, controls=None, start=0, state=None, ticks=None):
        impl, u, v = self._impl(trajectory_id, v, controls)
        ticks = self._window(start, state, ticks, len(u)); params = dict(v.params)
        if state is None:
            U, V, p = impl.start_state(trajectory_id, params)
        else:
            (U,), (V,), (p,) = impl.unpack(np.asarray(state, dtype=np.float64)[None])
        return impl.pack(*impl.advance(U, V, p, u, params, start, ticks))

    def hidden(self, states):
        from . import new_systems
        impl = new_systems.SYSTEMS[self.name]
        return impl.states(*impl.unpack(states))

    def draw(self, states, trajectory_id, v, ticks=None):
        from . import new_systems
        impl = new_systems.SYSTEMS[self.name]
        if v.sigma is not None or v.distractors or v.movers:
            raise ValueError("gray_scott 没有光点：sigma/distractors/movers 不适用")
        return impl.draw(*impl.unpack(states), trajectory_id, v, ticks)


class PushSystem(NewSystem):
    """准静态推方块（new_systems.Push）。隐藏状态 (c_x, c_y, b_x, b_y, θ)。"""

    def reference_trajectory(self, trajectory_id, *, steps_per_tick=256):
        impl, u, v = self._impl(trajectory_id)
        return impl.trajectory(trajectory_id, u, variants.trajectory_params(self.name, v, trajectory_id), steps_per_tick=steps_per_tick)

    def variant_trajectory(self, trajectory_id, v, *, controls=None, start=0, state=None, ticks=None):
        impl, u, v = self._impl(trajectory_id, v, controls)
        ticks = self._window(start, state, ticks, len(u))
        return impl.trajectory(trajectory_id, u, variants.trajectory_params(self.name, v, trajectory_id), state=state, start=start,
                               ticks=ticks)

    def draw(self, states, trajectory_id, v, ticks=None):
        from . import new_systems
        return new_systems.SYSTEMS[self.name].draw(states, trajectory_id, variants.trajectory_params(self.name, v, trajectory_id), v,
                                                   ticks)

    PUSH_THROUGH = .6       # goal 策略：推杆的目标点在方块中心再往前 0.6（沿推杆→方块方向），让推杆穿过方块中心把它推走

    def policy_anchor(self, trajectory_id, v, g):
        """S21a：push 的“朝目标”是朝方块推：受控点是推杆，目标 = b0 + 0.6·(b0 − c0)/|b0 − c0|，K = Push.SPEED。
        只用初值（不跑仿真），不消耗随机流 9 的目标数。"""
        from . import new_systems
        impl = new_systems.SYSTEMS[self.name]
        params = dict(v.params)          # v 已由 _commanded_ticks 换成这条轨迹的参数（variants.resolve）
        q0 = impl.initial(trajectory_id, params)
        c0, b0 = q0[:2], q0[2:4]
        d = b0-c0
        return c0.copy(), b0+self.PUSH_THROUGH*d/np.linalg.norm(d), impl.speed(params)


class SecondOrderSystem(NewSystem):
    """S23b：二阶场景的登记（物理与渲染在 po_jepa.second_order，S23a）。接线与 NewSystem 相同（_impl：当前数据集的
    调节项、下达动作 commanded_controls、执行动作 applied_ticks），区别在帧数：

    second_order 每条轨迹仿真、画 34 帧，下标 f = tick f−1（t = −1 抽初值、零动作预跑一个 tick 到 t = 0）。
    - frames()：数据集的 33 帧 = 下标 1…33（tick 0…32），与一阶场景同一约定，encode_v7、缓存、训练照旧；
    - frames_with_prev()：全部 34 帧，给两帧（pair）编码用（tick 0 那一帧的前一帧是下标 0）。编码怎么用它等 S22 探针结果。
    续算接口与 GrayScottSystem 相同：variant_trajectory 返回可续算的完整状态（wave 是整场），hidden() 换成 frames() 的
    隐藏状态，draw() 按 tick（0…32；−1 也可以）画，与整条轨迹的那一帧逐位相同。
    """

    def _module(self):
        from . import second_order
        return second_order

    def _impl_of(self, v):
        return self._module().impl(self.name, v.schedule)

    def frames_with_prev(self, trajectory_id):
        """→ (隐藏状态 [34, d], 画面 [34,256,256,3] uint8)，下标 f 对应 tick f−1（S24a 长时程是 horizon+2 帧）。
        S24b 时间采样：第 0 帧是 frames() 第 0 帧往前一个帧间隔（−4/fps tick，取预跑那个 tick 内部的状态；fps=2 时
        前一帧在 −2 tick，预跑只有 1 tick，报错），其余就是 frames()。"""
        if datasets.active().knobs.resampled():
            from . import timing
            return timing.frames(self, trajectory_id, prev=True)
        impl, u, v = self._impl(trajectory_id)
        return impl.frames(trajectory_id, u, variants.trajectory_params(self.name, v, trajectory_id), v)

    def frames(self, trajectory_id):
        """→ (隐藏状态 [33, d], 画面 [33,256,256,3] uint8)，tick 0…32（= frames_with_prev 的下标 1…33；长时程 0…horizon）。"""
        if datasets.active().knobs.resampled():
            from . import timing
            return timing.frames(self, trajectory_id)
        states, frames = self.frames_with_prev(trajectory_id)
        return states[1:], frames[1:]

    def reference_trajectory(self, trajectory_id, *, steps_per_tick=None):
        """隐藏状态 [33, d]（tick 0…32）。steps_per_tick：每个 tick 的子步数，None = 生产值（pendulum 50、cart_pole 100、
        bouncing_balls 32、wave 16，预跑的那个 tick 也用它）；spring_chain 用矩阵指数精确推进、没有子步，给了就报错。"""
        impl, u, v = self._impl(trajectory_id)
        kw = {}
        if steps_per_tick is not None:
            if self.name == "spring_chain":
                raise ValueError("spring_chain 按矩阵指数精确推进，没有子步：steps_per_tick 不适用")
            if type(steps_per_tick) is not int or steps_per_tick < 1:
                raise ValueError("steps_per_tick 必须是正整数")
            kw["substeps"] = steps_per_tick
        params = variants.trajectory_params(self.name, v, trajectory_id)
        return impl.hidden(impl.trajectory(trajectory_id, u, params, **kw)[1:], params)

    def variant_trajectory(self, trajectory_id, v, *, controls=None, start=0, state=None, ticks=None):
        impl, u, v = self._impl(trajectory_id, v, controls)
        ticks = self._window(start, state, ticks, len(u)); params = variants.trajectory_params(self.name, v, trajectory_id)
        if state is None:
            state = impl.start(trajectory_id, params)[1]      # tick 0：初值 + 零动作预跑，与 trajectory() 相同
            impl.check(state, params)
        return impl.advance(state, u, params, start, ticks)

    def hidden(self, states):
        # 不分轨迹：隐藏状态只用到 n（wave 用不到参数），n 不在 PRAND 表里（几何量、个数固定）
        impl = self._impl_of(datasets.active().knobs)
        return impl.hidden(states, dict(datasets.active().knobs.params))

    def draw(self, states, trajectory_id, v, ticks=None):
        """ticks：每帧的 tick。不给时 states 必须是整条 33 帧（tick 0…32）；second_order 的约定是不给 ticks 就当 34 帧
        （tick −1…32），所以这里必须显式换成 0…32，否则 33 帧会被当成错位一帧。"""
        if v != datasets.active().knobs:
            raise ValueError(f"{self.name}：传入的调节项与当前数据集 {datasets.active().tag} 的不一致")
        if ticks is None:
            if len(states) != v.horizon+1:
                raise ValueError("只画部分帧时要传 ticks")
            ticks = np.arange(v.horizon+1)
        return self._impl_of(v).draw(states, trajectory_id, variants.trajectory_params(self.name, v, trajectory_id), v, ticks)

    def policy_anchor(self, trajectory_id, v, g):
        raise ValueError(f"{self.name} 是二阶场景：policy 只能是 random（见 variants.validate）")


class TabletopSystem(NewSystem):
    """TT2：MuJoCo 桌面经典力学沙盒的登记（物理与渲染在 po_jepa.tabletop，TT1；说明 docs/segments/TT2.md）。

    帧数约定和 SecondOrderSystem 相同：生成器每条轨迹 34 帧，下标 f = tick f−1；frames() 给数据集的 33 帧（tick 0…32），
    frames_with_prev() 给全部 34 帧（两帧 tubelet=pair 编码用）。环境（物体、参数、部件开关、外观）每条轨迹按随机流
    13/0/14 抽，场景族是调节项 family；下达动作见 tabletop_controls，执行动作经 applied_ticks（tabletop 只收 family、tubelet，
    所以执行动作就是下达动作）。隐藏状态是 tabletop.padded_hidden 的定宽 56 维（4 个物体槽，空槽 NaN；推杆在最后 4 列）。
    接触冲量、推杆做功、环境参数等完整真值不进特征缓存，用 tools/tabletop_generate.py 另导出。
    TT3（排查 2026-12-16 E9）：续算接口和 SecondOrderSystem 相同。variant_trajectory 返回可续算的 MuJoCo 积分状态
    （mjSTATE_INTEGRATION，长度 23 + 31n），从 tick 0 出发时与 frames() 用的仿真逐位相同；hidden() 把积分状态换成
    padded_hidden 的 56 维（tabletop.hidden_from_states，逐位相同）；draw() 画积分状态（没有像素噪声，与 frames() 的同一帧
    逐位相同）。读卷目标、起点重建见 tabletop.planar_target、tabletop.with_planar。
    """

    _SCENES = {}                      # (trajectory_id, family) -> tabletop.Scene：续算反复调用时不重复编译 MJCF
    _SCENE_CACHE = 8

    def _env_and_actions(self, trajectory_id, v=None, controls=None):
        """→ (tabletop 模块, 环境, 执行动作 [32,2])。v：调用方以为的调节项，必须就是当前数据集的；controls：下达动作，
        None = 这条轨迹自己的（反事实探针、规划换成别的动作）。"""
        spec = datasets.active()
        if spec.system != self.name:
            raise ValueError(f"{self.name} 需要当前数据集是 {self.name}，现在是 {spec.system}")
        if v is not None and v != spec.knobs:
            raise ValueError(f"{self.name}：传入的调节项与当前数据集 {spec.tag} 的不一致")
        from . import tabletop
        v = spec.knobs
        env = tabletop.dataset_env(trajectory_id, v.family or "train")    # TT6：生成后验收通过的那一次抽样（attempt）
        c = commanded_controls(trajectory_id) if controls is None else controls
        return tabletop, env, applied_ticks(trajectory_id, v, c)

    def _scene(self, trajectory_id, env):
        from . import tabletop
        key = (int(trajectory_id), env.family)
        scene = self._SCENES.get(key)
        if scene is None:
            if len(self._SCENES) >= self._SCENE_CACHE:
                self._SCENES.pop(next(iter(self._SCENES)))
            scene = self._SCENES[key] = tabletop.Scene(env)
        return scene

    def frames_with_prev(self, trajectory_id):
        """→ (隐藏状态 [34, 56], 画面 [34,256,256,3] uint8)，下标 f 对应 tick f−1。"""
        tabletop, env, u = self._env_and_actions(trajectory_id)
        scene, states, rec = tabletop.trajectory(env, u)
        r = tabletop.Renderer(scene)
        try:
            frames = r.frames(states)
        finally:
            r.close()
        return tabletop.padded_hidden(rec), frames

    def frames(self, trajectory_id):
        """→ (隐藏状态 [33, 56], 画面 [33,256,256,3] uint8)，tick 0…32。"""
        states, frames = self.frames_with_prev(trajectory_id)
        return states[1:], frames[1:]

    def reference_trajectory(self, trajectory_id, *, steps_per_tick=None):
        """隐藏状态 [33, 56]（tick 0…32），不渲染。步长固定为 tabletop.DT（TT3：1.25 ms，每 tick 100 步），steps_per_tick 不适用。"""
        if steps_per_tick is not None:
            raise ValueError("tabletop 的步长固定（tabletop.DT = 1.25 ms，每 tick 100 步）：steps_per_tick 不适用")
        tabletop, env, u = self._env_and_actions(trajectory_id)
        return tabletop.padded_hidden(tabletop.trajectory(env, u)[2])[1:]

    def variant_trajectory(self, trajectory_id, v, *, controls=None, start=0, state=None, ticks=None):
        """TT3：从 tick=start 的积分状态 state 出发，用下达动作 controls（经 applied_ticks）推进 ticks 个 tick，返回积分状态
        [ticks+1, 23+31n]。state=None、start=0 时从这条轨迹 tick 0 的状态出发（初值 + 零动作预跑，tabletop.start_state），
        与 frames() 用的仿真逐位相同。参数是这条轨迹自己的（真参数）。"""
        tabletop, env, u = self._env_and_actions(trajectory_id, v, controls)
        ticks = self._window(start, state, ticks, len(u))
        scene = self._scene(trajectory_id, env)
        if state is None:
            state = tabletop.start_state(scene)
        elif tabletop.n_objects(len(state)) != env.n:
            raise ValueError("state 不是这条轨迹的积分状态（物体数不同）")
        return tabletop.advance(scene, np.asarray(state, dtype=np.float64), u, start, ticks, record=False)[0]

    def draw(self, states, trajectory_id, v, ticks=None):
        """TT3：积分状态 [F, S] → 画面 [F,256,256,3] uint8。ticks：每帧的 tick（tabletop 没有像素噪声，只核长度）；不给时
        states 必须是整条 33 帧（tick 0…32）。"""
        tabletop, env, _ = self._env_and_actions(trajectory_id, v)
        if ticks is None:
            if len(states) != TICKS+1:
                raise ValueError("只画部分帧时要传 ticks")
        elif len(ticks) != len(states):
            raise ValueError("ticks 与 states 的帧数不同")
        r = tabletop.Renderer(self._scene(trajectory_id, env))
        try:
            return r.frames(states)
        finally:
            r.close()

    def hidden(self, states):
        """TT3：积分状态 [F, S] → padded_hidden 的 56 维（与 frames() 的隐藏状态逐位相同）。"""
        from . import tabletop
        return tabletop.hidden_from_states(states)

    def policy_anchor(self, trajectory_id, v, g):
        raise ValueError("tabletop 的动作是生成器自己的“随机 + 找物体”，不接 policy（见 variants.TABLETOP_KNOBS）")


class LawSystem(NewSystem):
    """DSET1：规律审计系统的登记（物理与渲染在 po_jepa.physlaw，规格书 v1.0；说明 docs/segments/DSET1.md）。

    帧数约定和 SecondOrderSystem 相同（pair 编码的系统）：每条轨迹仿真、画 horizon+2 帧，下标 f = tick f−1（t = −1 抽初值、
    零动作预跑一个 tick，physlaw.core.LawModel.start）；frames() 给数据集的 horizon+1 帧（tick 0…horizon），frames_with_prev()
    给全部帧。系数（流 16）、几何与初值（流 0）、外观（流 14）都按 physlaw.core 的熵，不经过当前数据集。
    续算接口：variant_trajectory 返回可续算的完整状态 [x, v, W, D]，从 tick 0 出发时与 frames() 用的仿真逐位相同；
    hidden() 换成 frames() 的定宽隐藏状态（位置、速度，空槽 NaN）；draw() 画任意 tick 的状态。"""

    def _law(self, trajectory_id, v=None, controls=None):
        spec = datasets.active()
        if spec.system != self.name:
            raise ValueError(f"{self.name} 需要当前数据集是 {self.name}，现在是 {spec.system}")
        if v is not None and v != spec.knobs:
            raise ValueError(f"{self.name}：传入的调节项与当前数据集 {spec.tag} 的不一致")
        from .physlaw import core as law
        v = spec.knobs
        if v.spec == law.V14_SPEC:
            # V14-integ：v1.4 数据集串用 v1.4 模型和生成后验收通过的那一次生成（系数、初值、外观、动作都取那一次的随机流）
            from .physlaw import v14_dataset
            acc = v14_dataset.accepted(self.name, trajectory_id, v.prand, v.shape)
            model, setup = v14_dataset.model(self.name), acc.setup
        else:
            model = law.model(self.name)
            setup = model.setup(trajectory_id, v.prand, v.shape, v.worlds)
        c = commanded_controls(trajectory_id) if controls is None else controls
        return model, setup, applied_ticks(trajectory_id, v, c)

    def frames_with_prev(self, trajectory_id):
        """→ (隐藏状态 [horizon+2, d], 画面 [horizon+2,256,256,3] uint8)，下标 f 对应 tick f−1。"""
        model, setup, u = self._law(trajectory_id)
        if model.encoding != "pair":
            raise ValueError(f"{self.name} 是 dup 编码的系统，没有 t = −1 帧")
        states = model.trajectory(setup, u)
        return model.hidden(states, setup), model.draw(states, setup)

    def frames(self, trajectory_id):
        model, setup, u = self._law(trajectory_id)
        states = model.trajectory(setup, u)
        if model.encoding == "pair":
            states = states[1:]
        return model.hidden(states, setup), model.draw(states, setup)

    def reference_trajectory(self, trajectory_id, *, steps_per_tick=None):
        """隐藏状态 [horizon+1, d]（tick 0…horizon）。steps_per_tick：每 tick 的 RK4 子步数，None = 生产值（physlaw.mechanics.SUBSTEPS）。"""
        model, setup, u = self._law(trajectory_id)
        states = model.trajectory(setup, u, substeps=steps_per_tick)
        return model.hidden(states[1:] if model.encoding == "pair" else states, setup)

    def variant_trajectory(self, trajectory_id, v, *, controls=None, start=0, state=None, ticks=None):
        model, setup, u = self._law(trajectory_id, v, controls)
        ticks = self._window(start, state, ticks, len(u))
        if state is None:
            state = model.start(setup)[1]
        return model.advance(state, u, setup, start, ticks)

    def hidden(self, states):
        from .physlaw import core as law
        return law.model(self.name).hidden(states)

    def draw(self, states, trajectory_id, v, ticks=None):
        model, setup, _ = self._law(trajectory_id, v)
        if ticks is not None and len(ticks) != len(states):
            raise ValueError("ticks 与 states 的帧数不同")
        return model.draw(states, setup)

    def policy_anchor(self, trajectory_id, v, g):
        raise ValueError(f"{self.name} 是规律审计系统：只有 random 采集策略")


REGISTRY = {
    "double_well": DoubleWell("double_well", 2, "v6 过阻尼双势阱"),
    "van_der_pol": VanDerPol("van_der_pol", 2, "Van der Pol 极限环（相平面）"),
    "multi_particle": MultiParticle("multi_particle", 6, "3 粒子过阻尼软排斥"),
    "advection_diffusion": AdvectionDiffusion("advection_diffusion", 256, "平流–扩散浓度场"),
    "landscape": Landscape("landscape", 2, "势能地形族（多势阱、环形槽、周期势、障碍物）"),
    "gray_scott": GrayScottSystem("gray_scott", 514, "Gray–Scott 反应扩散，动作移动注入点"),
    "push": PushSystem("push", 5, "准静态推方块（静摩擦阈值、坡面）"),
    # S23b：二阶场景；state_dim 是默认参数下的（bouncing_balls、spring_chain 随 n 变，与 multi_particle 相同）
    "pendulum": SecondOrderSystem("pendulum", 2, "阻尼单摆，二维力取切向分量"),
    "bouncing_balls": SecondOrderSystem("bouncing_balls", 12, "方盒弹球（碰撞、恢复系数、阻力）"),
    "wave": SecondOrderSystem("wave", 514, "周期域阻尼波动方程，动作移动压膜激振源"),
    "cart_pole": SecondOrderSystem("cart_pole", 4, "小车摆（只推水平方向，欠驱动；随机推力下杆多数时间下垂）"),
    "spring_chain": SecondOrderSystem("spring_chain", 16, "两端固定的线性弹簧链，动作推第 0 个质点"),
    # TT2：MuJoCo 桌面沙盒；state_dim = tabletop.HIDDEN_DIM（4 个物体槽 × 13 + 推杆 4，空槽 NaN）
    "tabletop": TabletopSystem("tabletop", 56, "MuJoCo 桌面经典力学沙盒：推杆推 2～4 个刚体（碰撞、摩擦、滚动、堆叠、弹簧、倾斜）"),
    # DSET1：规律审计系统（序号 13 起）；state_dim = 隐藏状态的定宽（4 × 最多物体数：位置、速度，空槽 NaN）
    "oscillator_net": LawSystem("oscillator_net", 20, "M1 振子网络：自由漂浮的哑铃、三角（外推四边形、五边形），可见弹簧，推第 0 个物体"),
    "forced_bodies": LawSystem("forced_bodies", 16, "M2 受力物体：1–3 个圆盘，推力 / 均匀力 / 类重力（隐藏类别），线性阻力和库仑摩擦"),
    # DSET2：M3 的隐藏状态每个圆盘 6 个数（位置、速度、朝向角、角速度），最多 5 个圆盘，空槽 NaN；动作是桌面倾斜
    "unequal_collisions": LawSystem("unequal_collisions", 30, "M3 不等质量碰撞：两盘、三盘、带切向摩擦和转动的两盘（M3b；外推 4–5 盘），"
                                    "动作倾斜桌面，精确事件驱动"),
    # V14-integ：v1.4 新场景（只有 spec=4 数据集串）；state_dim = 4 × 最多物体数（位置、速度，空槽 NaN）
    "projectile": LawSystem("projectile", 4, "斜抛（运动学）：侧视，重力向下，动作是只能水平或向上的额外推力"),
    "spring_oscillator": LawSystem("spring_oscillator", 4, "弹簧振子（振动）：一个圆盘用零静长弹簧拴在固定桩上"),
    "open_chain": LawSystem("open_chain", 12, "开链（振动）：三个自由圆盘、两根弹簧，推一端的圆盘"),
    "tilt_single_puck": LawSystem("tilt_single_puck", 4, "倾斜桌面上的单个圆盘（运动学）"),
    "tilt_many_pucks": LawSystem("tilt_many_pucks", 16, "倾斜桌面上的 2–3 个圆盘（运动学，加速度与质量无关）"),
    "push_single_puck": LawSystem("push_single_puck", 4, "推单个圆盘（牛顿定律，a = F/m，有摩擦）"),
    "push_all_pucks": LawSystem("push_all_pucks", 16, "同一个力推 2–3 个圆盘（牛顿定律，a ∝ 1/m）"),
    "push_one_puck_of_many": LawSystem("push_one_puck_of_many", 16, "2–3 个圆盘里只推一个（牛顿定律）"),
    # V14-rotation：转动系统（只有 spec=4 数据集串）；state_dim = 隐藏状态的定宽（轮子：标记点位置、展开角、角速度；圆柱：圆心、标记点、s、v、φ、ω）
    "fixed_axis_wheel": LawSystem("fixed_axis_wheel", 4, "定轴轮子（转动）：电机力矩 τ = Iα，轴承阻尼，隐藏 I 和阻尼"),
    "rolling_incline": LawSystem("rolling_incline", 8, "斜面上滚的圆柱（转动）：滚动 v = ωr 与打滑，两端弹性挡块，推力加电机力矩"),
}
assert set(REGISTRY) == set(datasets.SYSTEMS)


def get(name: str | None = None) -> System:
    return REGISTRY[datasets.active().system if name is None else name]

"""PRAND（2026-12-16，排查报告 D3）：“只有发生事件才看得出”的参数，上下文里有没有事件。

弹球的恢复系数 e 只在碰撞时起作用；推方块的静摩擦 μ_s（和坡度）只在推杆碰到方块、或者方块自己滑动时起作用。
上下文窗口里没有这类事件时，这些参数从上下文里原则上推不出来（排查报告 §2.3：恢复系数 65–70% 的窗口差不到 1 像素），
模型只能学成平均值。所以评测按“上下文里有没有事件”分开报（docs/segments/PRAND.md §4）。

event_ticks(trajectory_id) → bool [horizon]：第 t 项 = tick t → t+1 这一段里有没有事件。用当前数据集（datasets.active()）
的仿真重算（逐轨迹参数照样生效），只看仿真真值，不经画面：
- bouncing_balls：碰撞（球–墙、球–球，含静止接触）。判法：这一 tick 的末状态与“没有碰撞”的解析解
  BouncingBalls.flow(位置, 速度, K·drive·u, β, 0.25 s) 差 > TOL（无碰撞时两者只差浮点误差，实测 < 1e-12）。
- push：推杆碰到方块（tick 起点或终点穿透深度 δ > 0），或者方块这一 tick 里动了 ≥ PUSH_MOVE_PX 像素（中心位移，
  或朝向变化 × 半边长）。坡面上自己滑也算。
context_has_event(trajectory_id, start, K)：起点 start 之前 K 个 tick（start − K … start − 1 → start）里有没有事件。
"""
import math

import numpy as np

from . import datasets, systems, variants

EVENT_SYSTEMS = ("bouncing_balls", "push")
TOL = 1e-6
PUSH_MOVE_PX = .5


def event_ticks(trajectory_id: int) -> np.ndarray:
    spec = datasets.active()
    if spec.system not in EVENT_SYSTEMS:
        raise ValueError(f"事件只对 {EVENT_SYSTEMS} 定义，当前数据集是 {spec.system}")
    S = systems.get()
    v = spec.knobs
    states = S.variant_trajectory(trajectory_id, v)                   # tick 0…horizon 的可续算状态
    params = variants.trajectory_params(spec.system, v, trajectory_id)
    u = systems.applied_ticks(trajectory_id, v, systems.commanded_controls(trajectory_id))
    out = np.zeros(len(states)-1, dtype=bool)
    if spec.system == "bouncing_balls":
        from .second_order import PERIOD, SYSTEMS
        impl = SYSTEMS["bouncing_balls"]
        n = int(params.get("n", variants.PARAMS["bouncing_balls"]["n"][0]))
        beta = float(params.get("drag", variants.PARAMS["bouncing_balls"]["drag"][0]))
        for t in range(len(out)):
            pos, vel = states[t][:2*n].reshape(n, 2), states[t][2*n:].reshape(n, 2)
            acc = np.zeros((n, 2)); acc[0] = impl.gain(params)*u[t]
            p1, v1 = impl.flow(pos, vel, acc, beta, PERIOD)
            free = np.concatenate((p1.ravel(), v1.ravel()))
            out[t] = bool(np.abs(states[t+1]-free).max() > TOL)
        return out
    from .new_systems import SYSTEMS
    impl = SYSTEMS["push"]
    size = float(params.get("size", variants.PARAMS["push"]["size"][0]))
    for t in range(len(out)):
        a, b = states[t], states[t+1]
        touch = impl.contact(a, size)[2] > 0. or impl.contact(b, size)[2] > 0.
        move = max(float(np.hypot(*(b[2:4]-a[2:4]))), abs(float(b[4]-a[4]))*size/2)*impl.SCALE
        out[t] = bool(touch or move >= PUSH_MOVE_PX)
    return out


def context_has_event(trajectory_id: int, start: int, K: int, ticks: np.ndarray | None = None) -> bool:
    """起点 start（预测从 start 出发）之前 K 个 tick 的上下文里有没有事件。ticks：event_ticks 的结果（批量时传入免重算）。
    start < K 时只看 0…start（上下文不全，CTX 交接已写：这类起点另报）。"""
    if type(start) is not int or type(K) is not int or K < 1 or start < 0:
        raise ValueError("start ≥ 0、K ≥ 1 的整数")
    ev = event_ticks(trajectory_id) if ticks is None else ticks
    if start > len(ev):
        raise ValueError(f"start 超出轨迹长度 {len(ev)}")
    return bool(ev[max(0, start-K):start].any())

"""jepa-wms 三个环境上的 CEM 规划评测（P9 第三段 WMS-c，docs/segments/WMS-c.md）。

上游 facebookresearch/jepa-wms @ 13cf1d9（只读核对；环境代码运行时从钉死提交的 checkout 导入，不拷进本仓库）：
- CEM：evals/simu_env_planning/planning/planning/planner.py::CEMPlanner。μ₀ = 0、σ₀ = var_scale，每轮
  S 个样本 μ + σ·ε（ε ~ N(0,1)，形状 [H, S, A]），第 0 个样本换成 μ（“mean sample inclusion”），按代价取 K 个精英，
  μ ← 精英均值，σ ← 精英标准差（torch.std，无偏），动量 0，不截断。最后执行 μ 的前 num_act_stepped 步。
- 配置：configs/evals/simu_env_planning/{pt,wall,mz}/jepa-wm/*.yaml：30 轮、300 样本、10 精英、视野 6、执行 6 步、
  var_scale 1、代价 L2（最后一步）、96 回合、seed 1、单机 8 卡（distribute_multitask_eval，seed_shift horizon_1000）。
- 回合长度：envs/init.py::make_env 把 max_episode_steps 设成 frameskip·goal_H = 30 个环境步，所以一次规划执行完 30 步
  就结束（开环一次规划）；成功按最后一步的状态判（env.eval_state）。
- 目标：Push-T goal_source dset（plan_evaluator.sample_traj_segment_from_dset：从上游 val 按 agent.local_generator
  抽轨迹和起点，31 帧一段，从起点状态重放 30 个专家动作，终点是目标）；Wall、PointMaze goal_source random_state
  （env.sample_random_init_goal_states(ep_seed)，先 prepare 目标再 prepare 起点）。
- 回合种子：rank r 的 local_seed = 1 + 6000·r，负责全局回合 [12r, 12r+12)，ep_seed = (ls² + ep·ls) mod (2³² − 2)。

和上游的差别（都写在 WMS-c.md §3）：
1. 模型接口是本仓库统一的 model(raw [B,256,E], controls: ActionSegments, duration CPU float64 [B], grid) → [B,256,E]；
   一个候选的 [H, 10] 动作就是 5H 段、每段 1/5 个周期的分段常数控制（上游 "t (f d) -> (t f) d" 的顺序），duration = H，
   一次前向给第 H 步的预测。三臂共用同一个 60 维搜索空间、同一串噪声。
2. 代价在 LN 空间：两侧无仿射 LayerNorm（eps 取 LossConfig）后逐元素平方的均值（上游 ReprTargetDistMPCObjective 的公式）。
   ACPredictor（JEPA-WM 臂）的输出已经 LN，原始特征上的 L2 对它不成立；次代价 LN-L1 = losses.jepa_distance。没有本体感受项（no-prop）。
3. CEM 噪声在 CPU 上按 (环境, 回合) 的固定种子生成（所有臂、所有训练种子同一串，配对）；上游是每个 rank 一个 GPU 生成器。
   精英按稳定排序取（并列按样本号），上游 torch.topk。超出 ControlSpec 界（归一化后 ±12σ）的样本值截到界内并计数（上游不截；
   σ₀ = 1 时实际上不会发生，计数写进结果）。
4. 观测编码：画面 224 → 256 双线性放大后走 WMS-a 的 RowEncoder。pair 编码（Push-T、PointMaze）的起点没有前一帧，用同一帧两份；
   Push-T 的目标取专家重放的第 25、30 帧（真前一帧），random_state 的目标没有历史，用同一帧两份。Wall 是单帧复制。
5. 每个回合开始把 Python、NumPy、torch 的全局随机数设成 ep_seed（回合可以任意分片、顺序无关；三个环境的单步都不读全局随机数）。
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pickle
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from po_jepa.actions import ActionSegments, ControlSpec, validate_action_segments
from po_jepa.geometry import regular_grid
from po_jepa.runtime import cache
from po_jepa.wms import data as wd
from po_jepa.wms import envs as ev

SCHEMA = "wms_planning_episode_v1"
RUN_SCHEMA = "wms_planning_run_v1"
GRID = 16
GOAL_H = 6                                  # task_specification.goal_H
EPISODES = 96                               # meta.eval_episodes
UPSTREAM_META_SEED = 1                      # meta.seed
UPSTREAM_WORLD_SIZE = 8                     # nodes 1 × tasks_per_node 8
ARMS = ("lf", "tf", "jepa_wm")              # A1 LF、A3 TF、A6 JEPA-WM（WMS-b 的 load_for_planning）
REFERENCE_ROWS = ("random", "zero", "blind")  # 不训练的参照行；blind = 关掉动作的对照（代价对所有候选相同的 CEM）
ACTION_MODES = ("own", "zero")              # 训练臂喂给模型的动作：own 候选自己的；zero 全部置零（动作失效干预，WMS-c.md §4.6）
COSTS = ("ln_l2", "ln_l1")                  # 主代价、次代价（WMS-c.md §2）
LN_EPS = 1e-5                               # = LossConfig.layer_norm_epsilon（项目固定值，jepa_distance 同一个）
CLIP_MARGIN = 1e-3                          # 归一化动作截到 ±(ACTION_BOUND_SIGMA − CLIP_MARGIN)，避免 float32 舍入碰界
NOISE_SALT = "wms-cem-noise-v1"
# 规划时真正执行的源码（进运行指纹）。规则：对 planning.py、encode.py 的直接 import 封闭，再往下到编码器实现
# （vjepa、tubelet_probe 及其 systems、ENC21 的 encoders、假编码器的 tools/encode_v7）。预测器本身不在这里：它的源码由
# WMS-b 的训练登记管（身份里的 sources_sha256，load_for_planning 加载时核），wms/training.py 同理。
# 某个文件在当前分支上不存在（ENC21 合入前的 encoders.py）时记 None，合入后指纹随之变。Codex WMS-c1-fix1 R1。
SOURCES = ("src/po_jepa/wms/envs.py", "src/po_jepa/wms/data.py", "src/po_jepa/wms/encode.py",
           "src/po_jepa/wms/planning.py", "src/po_jepa/actions.py", "src/po_jepa/geometry.py",
           "src/po_jepa/runtime/cache.py", "src/po_jepa/droid/features.py", "src/po_jepa/vjepa.py",
           "src/po_jepa/tubelet_probe.py", "src/po_jepa/systems.py", "src/po_jepa/encoders.py", "tools/encode_v7.py")
ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class CEMConfig:
    """上游 planner 配置（三个环境相同）。action_dim 是一个模型步的搜索维度 = FRAMESKIP × 2。"""

    iterations: int = 30
    samples: int = 300
    elites: int = 10
    horizon: int = 6
    var_scale: float = 1.0
    executed: int = 6                       # num_act_stepped
    action_dim: int = ev.FRAMESKIP*2

    def __post_init__(self):
        for name in ("iterations", "samples", "elites", "horizon", "executed", "action_dim"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive int")
        if not 1 < self.elites <= self.samples:       # eval.py 的两条 assert
            raise ValueError("need 1 < elites <= samples")
        if self.executed > self.horizon:
            raise ValueError("cannot execute more steps than planned")
        if self.action_dim != ev.FRAMESKIP*2:
            raise ValueError("one model step searches FRAMESKIP two-dimensional env actions")
        if not (isinstance(self.var_scale, float) and math.isfinite(self.var_scale) and self.var_scale > 0):
            raise ValueError("var_scale must be a positive float")


UPSTREAM_CEM = CEMConfig()


# ---------------------------------------------------------------- 回合表（上游 eval.py + planning/utils.py）

@dataclass(frozen=True)
class Episode:
    index: int          # 全局回合号 0..95
    rank: int           # 上游负责它的 rank
    local_seed: int     # 上游 cfg.local_seed
    seed: int           # 上游 ep_seed


def episode_table(episodes: int = EPISODES, *, world_size: int = UPSTREAM_WORLD_SIZE, meta_seed: int = UPSTREAM_META_SEED,
                  horizon: int = GOAL_H) -> tuple[Episode, ...]:
    """上游 compute_task_distribution（单任务）+ local_seed + ep_seed。episodes 不被 world_size 整除时上游会补重复回合，这里拒绝。"""
    if episodes % world_size:
        raise ValueError("episodes must be divisible by world_size (upstream pads with duplicates otherwise)")
    per = episodes//world_size
    out = []
    for ep in range(episodes):
        rank = ep//per
        ls = meta_seed + rank*horizon*1000
        out.append(Episode(ep, rank, ls, (ls*ls + ep*ls) % (2**32 - 2)))
    return tuple(out)


def pusht_dset_draws(table: tuple[Episode, ...], seq_lengths, traj_len: int = ev.FRAMESKIP*GOAL_H + 1) -> dict[int, tuple[int, int]]:
    """Push-T 的 (val 轨迹号, 起点)：每个 rank 一个 CPU torch.Generator(manual_seed(local_seed))，按回合顺序依次
    torch.randint 轨迹号（不够长就重抽）、再 torch.randint 起点 ∈ [0, len − traj_len]（plan_evaluator.sample_traj_segment_from_dset）。"""
    lengths = [int(x) for x in seq_lengths]
    if not any(n >= traj_len for n in lengths):
        raise ValueError("No trajectory in the dataset is long enough.")
    out, gens = {}, {}
    for e in table:
        g = gens.setdefault(e.rank, torch.Generator().manual_seed(e.local_seed))
        max_offset = -1
        while max_offset < 0:
            traj = torch.randint(low=0, high=len(lengths), size=(1,), generator=g).item()
            max_offset = lengths[traj] - traj_len
        out[e.index] = (traj, torch.randint(low=0, high=max_offset + 1, size=(1,), generator=g).item())
    return out


def noise_seed(env: str, episode: int) -> int:
    """CEM 噪声种子：所有臂、所有训练种子在同一 (环境, 回合) 上用同一串（配对）。"""
    return int(hashlib.sha256(f"{NOISE_SALT}|{env}|{episode}".encode()).hexdigest()[:15], 16)


# ---------------------------------------------------------------- 候选动作 → 控制

def candidate_controls(u: torch.Tensor, control_spec: ControlSpec, device, ids: tuple[str, ...]) -> ActionSegments:
    """u：模型单位（上游归一化后）的候选 [B, H, FRAMESKIP·2]，第 h 步的 10 维 = [a0x,a0y,…,a4x,a4y]（上游 "t (f d)"）。
    → 5H 段、第 j 段覆盖 [j/5, (j+1)/5) 个周期的 ActionSegments（原点 0，duration H）。"""
    if u.ndim != 3 or u.shape[-1] != ev.FRAMESKIP*control_spec.action_dim or u.dtype != torch.float32:
        raise ValueError("candidates must be float32 [B, H, FRAMESKIP*action_dim]")
    b, h, _ = u.shape
    j = ev.FRAMESKIP*h
    edges = torch.arange(j + 1, dtype=torch.float64)/ev.FRAMESKIP
    starts = edges[:-1].expand(b, j).clone()
    ends = edges[1:].expand(b, j).clone()
    values = u.reshape(b, j, control_spec.action_dim).to(device)
    controls = ActionSegments(starts, ends, values, torch.full((b,), j, dtype=torch.int64), torch.ones(b, j, dtype=torch.bool),
                              torch.zeros(b, dtype=torch.float64), torch.full((b,), float(h), dtype=torch.float64),
                              control_spec, ids)
    validate_action_segments(controls, query_duration=controls.duration, require_exact_end=True)
    return controls


def to_physical(u: torch.Tensor, env: ev.EnvSpec) -> torch.Tensor:
    """[H, 10] 模型单位 → [5H, 2] 物理动作（文件值 / action_scale；环境 step 收的就是它，Push-T 再乘 100），
    float32，和上游 preprocessor.denormalize_actions(rearrange(a, "t (f d) -> (t f) d")) 同算。"""
    a = u.detach().cpu().float().reshape(-1, 2)
    return a*torch.tensor(env.action_std, dtype=torch.float32) + torch.tensor(env.action_mean, dtype=torch.float32)


def zero_plan(env: ev.EnvSpec, horizon: int) -> torch.Tensor:
    """参照行“全零动作”：物理动作 0（Push-T 相对位移 0、Wall/Maze 不推）换到模型单位，[H, 10]。"""
    z = (-torch.tensor(env.action_mean, dtype=torch.float64)/torch.tensor(env.action_std, dtype=torch.float64)).float()
    return z.repeat(horizon, ev.FRAMESKIP)


# ---------------------------------------------------------------- 代价

def planning_cost(pred: torch.Tensor, goal: torch.Tensor, kind: str, *, eps: float = LN_EPS) -> torch.Tensor:
    """pred [B,N,E]、goal [N,E] 或 [B,N,E] → 每个样本的代价 float32 [B]。两侧沿 E 无仿射 LN 后：
    ln_l2 = mean_(N,E) (LN(P) − LN(G))²（上游 L2 公式）；ln_l1 = mean_(N,E) |LN(P) − LN(G)|（= losses.jepa_distance 的逐样本值）。"""
    if kind not in COSTS:
        raise ValueError(f"cost must be one of {COSTS}")
    if pred.ndim != 3 or pred.dtype != torch.float32 or not torch.isfinite(pred).all():
        raise ValueError("prediction must be finite float32 [B,N,E]")
    if goal.ndim == 2:
        goal = goal[None]
    if goal.shape[1:] != pred.shape[1:] or goal.shape[0] not in (1, pred.shape[0]):
        raise ValueError("goal must be [N,E] or [B,N,E] matching the prediction")
    e = pred.shape[-1]
    d = F.layer_norm(pred, (e,), eps=eps) - F.layer_norm(goal.to(pred), (e,), eps=eps)
    return (d.square() if kind == "ln_l2" else d.abs()).mean((1, 2))


Predictor = Callable[..., torch.Tensor]


def make_cost_fn(model: Predictor, z0: torch.Tensor, z_goal: torch.Tensor, control_spec: ControlSpec, *, kind: str, eps: float = LN_EPS,
                 chunk: int, tag: str, actions: str = "own") -> Callable[[torch.Tensor], torch.Tensor]:
    """候选 u [S, H, 10]（CPU float32）→ 代价 [S]（CPU float64）：每 chunk 个一次前向 model(z0, controls, duration=H, grid)。
    actions="zero"（动作失效干预）：模型对每个候选看到的都是全零动作。所有候选的输入逐位相同，所以只前向一次、
    把这一个代价给所有候选（并列是精确的，不受批内浮点差别影响）。"""
    if z0.ndim != 2 or z_goal.shape != z0.shape:
        raise ValueError("start and goal features must both be [N, E]")
    if actions not in ACTION_MODES:
        raise ValueError(f"actions must be one of {ACTION_MODES}")
    grid = regular_grid(GRID, GRID)
    device = z0.device

    def cost(u: torch.Tensor) -> torch.Tensor:
        if actions == "zero":
            return own(torch.zeros_like(u[:1])).expand(u.shape[0]).clone()
        return own(u)

    def own(u: torch.Tensor) -> torch.Tensor:
        out = []
        with torch.no_grad():
            for i in range(0, u.shape[0], chunk):
                part = u[i:i + chunk]
                b, h = part.shape[:2]
                controls = candidate_controls(part, control_spec, device, tuple(f"{tag}#{i + k}" for k in range(b)))
                raw = z0.expand(b, -1, -1).contiguous()
                pred = model(raw, controls, torch.full((b,), float(h), dtype=torch.float64), grid)
                if not isinstance(pred, torch.Tensor) or pred.shape != raw.shape:
                    raise ValueError(f"model output must be a tensor of shape {tuple(raw.shape)}")
                out.append(planning_cost(pred.float(), z_goal, kind, eps=eps).double().cpu())
        c = torch.cat(out)
        if c.shape != (u.shape[0],) or not torch.isfinite(c).all():
            raise ValueError("planning costs must be finite, one per candidate")
        return c
    return cost


# ---------------------------------------------------------------- CEM

def cem(cost_fn: Callable[[torch.Tensor], torch.Tensor], config: CEMConfig, *, seed: int) -> dict:
    """上游 CEMPlanner.plan（momentum 0、无 max_norms），噪声在 CPU 上按 seed 生成。返回最后的 μ [H, A]、每轮记录和截断计数。"""
    config.__post_init__()
    h, s, a = config.horizon, config.samples, config.action_dim
    bound = ev.ACTION_BOUND_SIGMA - CLIP_MARGIN
    g = torch.Generator().manual_seed(seed)
    mean = torch.zeros(h, a, dtype=torch.float32)
    std = config.var_scale*torch.ones(h, a, dtype=torch.float32)
    rounds, clipped = [], 0
    for _ in range(config.iterations):
        actions = mean[:, None] + std[:, None]*torch.randn(h, s, a, generator=g)     # [H, S, A]
        actions[:, 0] = mean                                                           # mean sample inclusion
        clipped += int(((actions < -bound) | (actions > bound)).sum())
        actions = actions.clamp(-bound, bound)
        cost = cost_fn(actions.permute(1, 0, 2).contiguous())                         # [S]
        order = torch.from_numpy(np.argsort(cost.numpy(), kind="stable")[:config.elites])
        elite = actions[:, order]                                                      # [H, K, A]
        mean, std = elite.mean(1), elite.std(1)
        rounds.append({"min_cost": float(cost.min()), "elite_mean": float(cost[order].mean()),
                       "elite_std": float(cost[order].std()), "mean_sample_cost": float(cost[0])})
    return {"plan": mean[:config.executed].clone(), "rounds": rounds, "clipped_values": clipped}


def blind_cost(u: torch.Tensor) -> torch.Tensor:
    """关掉动作的对照：代价和候选无关（任何不看动作的模型都是这样）。CEM 的精英就是稳定排序下的前 K 个样本。"""
    return torch.zeros(u.shape[0], dtype=torch.float64)


# ---------------------------------------------------------------- 上游环境

def upstream_head(root: Path) -> str:
    out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip()


def import_upstream(root: Path, *, verify: bool = True) -> None:
    """把钉死在 13cf1d9 的 jepa-wms checkout 放进 sys.path（只读导入环境代码）。"""
    root = Path(root).resolve()
    if verify and upstream_head(root) != ev.UPSTREAM_COMMIT:
        raise SystemExit(f"{root} is not a jepa-wms checkout at {ev.UPSTREAM_COMMIT}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def env_config(env: ev.EnvSpec):
    """make_env 读到的 cfg 字段（三个 jepa-wm 规划配置的 task_specification；max_episode_steps 按 init.make_env 设成 30）。"""
    from omegaconf import OmegaConf
    steps = ev.FRAMESKIP*GOAL_H
    spec = dict(task=env.upstream_task, obs="rgb_state", obs_concat_channels=False, goal_source=env.goal_source, succ_def="simu",
                done_at_succ=False, goal_H=GOAL_H, num_frames=1, num_proprios=1, img_size=ev.FRAME_SIZE,
                max_episode_steps=steps, env=dict(with_target=True, with_velocity=True, freeze_rand_vec=False))
    if env.goal_source == "dset":
        spec["goal_max_episode_steps"] = steps
    return OmegaConf.create(dict(task_specification=spec, frameskip=ev.FRAMESKIP))


def make_env(env: ev.EnvSpec):
    """上游 init.make_env 的单任务分支：<环境>_gym_wrap.make_env → TensorWrapper → PixelWrapper。PointMaze 要 mujoco-py。"""
    cfg = env_config(env)
    from evals.simu_env_planning.envs.wrappers.pixels import PixelWrapper
    from evals.simu_env_planning.envs.wrappers.tensor import TensorWrapper
    if env.name == "pusht":
        from evals.simu_env_planning.envs.pusht_gym_wrap import make_env as mk
    elif env.name == "wall":
        from evals.simu_env_planning.envs.wall_gym_wrap import make_env as mk
    else:
        try:
            from evals.simu_env_planning.envs.pointmaze_gym_wrap import make_env as mk
        except Exception as error:      # 上游 _lazy_make_env 同样处理
            raise ImportError(f"PointMaze needs MuJoCo 2.1 + mujoco-py + d4rl (jepa-wms README): {error}") from error
    return PixelWrapper(cfg, TensorWrapper(mk(cfg)))


def _frame(obs) -> np.ndarray:
    """PixelWrapper 的观测 uint8 [1,3,224,224] → [224,224,3]。"""
    x = obs if isinstance(obs, torch.Tensor) else torch.as_tensor(obs)
    if x.dtype != torch.uint8 or tuple(x.shape) != (1, 3, ev.FRAME_SIZE, ev.FRAME_SIZE):
        raise ValueError(f"expected one uint8 frame [1,3,224,224], got {x.dtype} {tuple(x.shape)}")
    return x[0].permute(1, 2, 0).contiguous().numpy()


def _state(x) -> np.ndarray:
    return np.asarray(x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x, dtype=np.float64)


@dataclass
class EpisodeSetup:
    """起点和目标：画面对 (前一帧, 当前帧)，uint8 [224,224,3]；状态 float64；Push-T 另有专家段。"""

    init_pair: tuple[np.ndarray, np.ndarray]
    goal_pair: tuple[np.ndarray, np.ndarray]
    init_state: np.ndarray
    goal_state: np.ndarray
    source: dict
    restart: tuple = None          # (送给 prepare 的起点状态, env_info 或 None)：reset_to_init 用它回到同一起点


def pusht_expert_actions(actions_file: np.ndarray) -> torch.Tensor:
    """上游 PushTDataset：rel_actions/100 再按 ACTION_MEAN/STD 归一（float32），规划评测里 denormalize 回来再送进环境。"""
    env = ev.get("pusht")
    a = torch.as_tensor(np.asarray(actions_file), dtype=torch.float32)/env.action_scale
    mean = torch.tensor(env.action_mean, dtype=torch.float32)
    std = torch.tensor(env.action_std, dtype=torch.float32)
    return ((a - mean)/std)*std + mean


def setup_episode(env_handle, env: ev.EnvSpec, ep: Episode, *, pusht_val=None, draws=None) -> EpisodeSetup:
    """plan_evaluator.set_episode 的 random_state 和 dset（replay_expert）两支。环境最后停在起点状态。"""
    if env.goal_source == "random_state":
        init, goal = env_handle.sample_random_init_goal_states(ep.seed)
        g_obs, g_info = env_handle.prepare(ep.seed, goal)              # 顺序要紧：先目标后起点
        i_obs, i_info = env_handle.prepare(ep.seed, init)
        g, i = _frame(g_obs), _frame(i_obs)
        return EpisodeSetup((i, i), (g, g), _state(i_info["state"]), _state(g_info["state"]),
                            {"goal_source": "random_state", "sampled_init": _state(init).tolist(),
                             "sampled_goal": _state(goal).tolist()}, restart=(init, None))
    if env.goal_source != "dset" or pusht_val is None or draws is None:
        raise ValueError("Push-T episodes need the prepared val split and the upstream draws")
    traj, offset = draws[ep.index]
    steps = ev.FRAMESKIP*GOAL_H
    states, actions, lengths, shapes = pusht_val
    if offset + steps + 1 > int(lengths[traj]):
        raise ValueError("drawn segment runs past the trajectory")
    init_state = np.asarray(states[traj, offset], dtype=np.float32)    # 上游 state.numpy()（float32）
    exec_actions = pusht_expert_actions(actions[traj, offset:offset + steps])
    env_handle.update_env({"shape": shapes[traj]})
    env_handle.set_max_steps(steps)
    obs, infos = env_handle.rollout(ep.seed, init_state, exec_actions, {"shape": shapes[traj]})
    if obs.shape[0] != steps + 1:
        raise ValueError("expert replay ended early")
    env_handle.prepare(ep.seed, init_state, env_info={"shape": shapes[traj]})   # 回到起点
    env_handle.set_max_steps(steps)
    frames = [_frame(obs[k]) for k in range(steps + 1)]
    return EpisodeSetup((frames[0], frames[0]), (frames[-1 - ev.FRAMESKIP], frames[-1]), _state(infos[0]["state"]),
                        _state(infos[-1]["state"]),
                        {"goal_source": "dset", "val_trajectory": int(traj), "offset": int(offset), "shape": str(shapes[traj])},
                        restart=(init_state, {"shape": shapes[traj]}))


def reset_to_init(env_handle, env: ev.EnvSpec, ep: Episode, setup: EpisodeSetup) -> None:
    """把环境放回 setup 的起点（和 setup_episode 最后一步同一个调用），并核对状态逐位相同。"""
    state, info = setup.restart
    if info is None:
        _, got = env_handle.prepare(ep.seed, state)
    else:
        _, got = env_handle.prepare(ep.seed, state, env_info=info)
        env_handle.set_max_steps(ev.FRAMESKIP*GOAL_H)
    if not np.array_equal(_state(got["state"]), setup.init_state):
        raise ValueError(f"{env.name}/ep{ep.index}: reset did not return to the episode's start state")


RANDOM_STREAMS = (0x5A5A, 0xA5A5)           # 和 CEM 噪声种子异或：0 = random 行 / 共同动作，1 = 换动作读数的第二串


def random_plan(env: ev.EnvSpec, ep: Episode, config: CEMConfig, stream: int = 0) -> torch.Tensor:
    """随机动作（归一化单位，[executed, action_dim]）。stream 0：random 参照行，也是臂的共同动作；stream 1：换动作读数的
    第二串。两串之间、和 CEM 噪声之间种子都错开。"""
    g = torch.Generator().manual_seed(noise_seed(env.name, ep.index) ^ RANDOM_STREAMS[stream])
    bound = ev.ACTION_BOUND_SIGMA - CLIP_MARGIN
    return torch.randn(config.executed, config.action_dim, generator=g).clamp(-bound, bound)


def swap_difference(pred_a: torch.Tensor, pred_b: torch.Tensor, real_a: torch.Tensor, real_b: torch.Tensor, *,
                    eps: float = LN_EPS) -> dict:
    """换动作差分误差：同一起点、两串动作 a、b。ΔP = LN(P_a) − LN(P_b)，ΔZ = LN(Z_a) − LN(Z_b)，全部 [N, E]。
    每种代价记 error = m(ΔP − ΔZ)、real_diff = m(ΔZ)、pred_diff = m(ΔP)；m 对 ln_l2 是逐元素平方的均值，对 ln_l1 是绝对值的均值。
    两串共有、和动作无关的预测误差在差分里大部分抵消（LN 逐 token 归一，不是精确抵消）；不看动作的模型 ΔP = 0，error = real_diff。"""
    xs = (pred_a, pred_b, real_a, real_b)
    if any(x.ndim != 2 or x.shape != pred_a.shape or x.dtype != torch.float32 for x in xs):
        raise ValueError("swap difference needs four float32 [N, E] tensors of one shape")
    e = pred_a.shape[-1]
    pa, pb, za, zb = (F.layer_norm(x, (e,), eps=eps) for x in xs)
    dp, dz = pa - pb, za - zb
    out = {}
    for kind in COSTS:
        m = (lambda x: float(x.square().mean())) if kind == "ln_l2" else (lambda x: float(x.abs().mean()))
        out[kind] = {"error": m(dp - dz), "real_diff": m(dz), "pred_diff": m(dp)}
    return out


def success_details(env: ev.EnvSpec, goal: np.ndarray, final: np.ndarray, verdict: dict) -> dict:
    """env.eval_state 的结果，加上成功判据里的分量（Push-T 位置差和角差，其余位置差）。"""
    out = {"success": bool(verdict["success"]), "state_dist": float(verdict["state_dist"])}
    if env.name == "pusht":
        out["position_diff"] = float(np.linalg.norm(goal[:4] - final[:4]))
        angle = abs(goal[4] - final[4])
        out["angle_diff"] = float(min(angle, 2*np.pi - angle))
    else:
        out["position_diff"] = float(np.linalg.norm(goal[:2] - final[:2]))
    return out


# ---------------------------------------------------------------- 编码

def encode_pair(encoder, env: ev.EnvSpec, pair: tuple[np.ndarray, np.ndarray], device) -> torch.Tensor:
    """(前一帧, 当前帧) uint8 [224,224,3] → 特征 float32 [256, E]（模型设备），WMS-a 同一预处理：放大到 256，pair 或单帧。"""
    if encoder.pair != (env.tubelet == "pair"):
        raise ValueError(f"{env.name} uses tubelet={env.tubelet}, the encoder was built with pair={encoder.pair}")
    frames = wd.resize_to_encoder(np.stack(pair))
    z = encoder.encode(frames[:1] if encoder.pair else None, frames[1:])
    if z.shape[0] != 1 or z.ndim != 3 or z.shape[1] != GRID*GRID or z.dtype != np.float32:
        raise ValueError(f"encoder returned {z.dtype} {z.shape}")
    return torch.from_numpy(z[0]).to(device)


# ---------------------------------------------------------------- 一个回合

def run_episode(env_handle, env: ev.EnvSpec, ep: Episode, setup: EpisodeSetup, *, row: str, model: Predictor | None = None,
                encoder=None, config: CEMConfig = UPSTREAM_CEM, cost: str = "ln_l2", eps: float = LN_EPS, chunk: int = 100,
                device="cpu", actions: str = "own") -> dict:
    """一条回合：row ∈ ARMS（CEM + 模型）或 REFERENCE_ROWS（不看模型）。执行 executed 个模型步 = 5·executed 个环境步，
    成功按最后一步的状态（env.eval_state）。环境必须停在 setup 的起点状态（setup_episode 保证）。
    actions="zero" 只对训练臂有意义：规划时模型看到的动作全置零（动作失效干预），执行的仍是 CEM 的均值。"""
    if actions not in ACTION_MODES or (actions != "own" and row not in ARMS):
        raise ValueError("actions='zero' is an intervention on a trained arm")
    random.seed(ep.seed); np.random.seed(ep.seed % 2**32); torch.manual_seed(ep.seed)
    started = time.time()
    record = {"schema": SCHEMA, "env": env.name, "row": row, "episode": ep.index, "ep_seed": ep.seed, "rank": ep.rank,
              "local_seed": ep.local_seed, "source": setup.source, "init_state": setup.init_state.tolist(),
              "goal_state": setup.goal_state.tolist(), "cost": cost if row in ARMS else None,
              "actions": actions if row in ARMS else None}
    spec = ev.control_spec(env)
    if row in ARMS:
        if model is None or encoder is None:
            raise ValueError("a trained arm needs a model and an encoder")
        z0 = encode_pair(encoder, env, setup.init_pair, device)
        zg = encode_pair(encoder, env, setup.goal_pair, device)
        fn = make_cost_fn(model, z0, zg, spec, kind=cost, eps=eps, chunk=chunk, tag=f"{env.name}/ep{ep.index}", actions=actions)
        found = cem(fn, config, seed=noise_seed(env.name, ep.index))
        plan = found["plan"]
        record.update(cem_rounds=found["rounds"], clipped_values=found["clipped_values"], noise_seed=noise_seed(env.name, ep.index))
    elif row == "random":
        plan = random_plan(env, ep, config)
    elif row == "zero":
        plan = zero_plan(env, config.executed)
    elif row == "blind":
        found = cem(blind_cost, config, seed=noise_seed(env.name, ep.index))
        plan = found["plan"]
        record.update(clipped_values=found["clipped_values"], noise_seed=noise_seed(env.name, ep.index))
    else:
        raise ValueError(f"row must be one of {ARMS + REFERENCE_ROWS}")
    physical = to_physical(plan, env)
    obs, _, dones, infos = env_handle.step_multiple(physical)
    if len(obs) != physical.shape[0] or not dones[-1]:
        raise ValueError("the plan must run the whole 30-step episode")
    final = _state(infos[-1]["state"])
    verdict = env_handle.eval_state(setup.goal_state, final)
    record.update(plan_model_units=plan.tolist(), executed_physical=physical.tolist(), final_state=final.tolist(),
                  **success_details(env, setup.goal_state, final, verdict))
    if row in ARMS:
        # 机制读数：计划动作下的预测终点、真到的终点、目标三者之间的距离（两种代价都记）
        last = _frame(obs[-1])
        prev = _frame(obs[-1 - ev.FRAMESKIP]) if len(obs) > ev.FRAMESKIP else last
        z_final = encode_pair(encoder, env, (prev, last), device)
        with torch.no_grad():
            controls = candidate_controls(plan[None].contiguous(), spec, device, (f"{env.name}/ep{ep.index}/plan",))
            pred = model(z0[None], controls, torch.tensor([float(plan.shape[0])], dtype=torch.float64),
                         regular_grid(GRID, GRID)).float()
        record["mechanism"] = {k: {"predicted_to_goal": float(planning_cost(pred, zg, k, eps=eps)[0]),
                                   "reached_to_goal": float(planning_cost(z_final[None], zg, k, eps=eps)[0]),
                                   "predicted_to_reached": float(planning_cost(pred, z_final, k, eps=eps)[0])}
                               for k in COSTS}
        # 共同动作读数和换动作读数：所有臂、所有种子都用同两串随机动作（a = random 行那一串，b = 第二串），各从同一起点
        # 真跑一遍。动作不由模型挑，所以不含“规划器专挑模型出错的动作”这一项。主回合已结束，不影响上面的结果。
        def replay(stream: int, name: str):
            u = random_plan(env, ep, config, stream)
            reset_to_init(env_handle, env, ep, setup)
            r_obs, _, r_dones, r_infos = env_handle.step_multiple(to_physical(u, env))
            if len(r_obs) != u.shape[0]*ev.FRAMESKIP or not r_dones[-1]:
                raise ValueError("the fixed-action rollout must run the whole episode")
            r_last = _frame(r_obs[-1])
            r_prev = _frame(r_obs[-1 - ev.FRAMESKIP]) if len(r_obs) > ev.FRAMESKIP else r_last
            z_end = encode_pair(encoder, env, (r_prev, r_last), device)
            with torch.no_grad():
                ctl = candidate_controls(u[None].contiguous(), spec, device, (f"{env.name}/ep{ep.index}/{name}",))
                p_end = model(z0[None], ctl, torch.tensor([float(u.shape[0])], dtype=torch.float64),
                              regular_grid(GRID, GRID)).float()
            return z_end, p_end, _state(r_infos[-1]["state"])
        z_a, p_a, s_a = replay(0, "common")
        z_b, p_b, s_b = replay(1, "swap")
        record["common_action"] = {"final_state": s_a.tolist(),
                                   **{k: {"predicted_to_reached": float(planning_cost(p_a, z_a, k, eps=eps)[0]),
                                          "start_to_reached": float(planning_cost(z0[None], z_a, k, eps=eps)[0])}
                                      for k in COSTS}}
        record["action_swap"] = {"final_state_b": s_b.tolist(),
                                 **swap_difference(p_a[0].cpu(), p_b[0].cpu(), z_a.cpu(), z_b.cpu(), eps=eps)}
    record["seconds"] = time.time() - started
    return record


# ---------------------------------------------------------------- 一次运行（一个环境 × 一行 × 一个训练种子）

def load_pusht_val(out_root: Path, data_root: Path | None):
    """WMS-a prepared/val.npz（按 index 里的 SHA 核对）+ shapes.pkl（有就读，没有就全是 'T'，和上游 PushTDataset 相同）。"""
    from po_jepa.wms import encode as we
    env = ev.get("pusht")
    index = we.read_index(out_root, env)
    path = we.prepared_dir(out_root, env)/"val.npz"
    if cache.file_sha(path) != index["npz_sha256"]["val"]:
        raise ValueError(f"{path}: SHA does not match the prepared index")
    z = np.load(path)
    n = int(z["states"].shape[0])
    shapes, shapes_source = ["T"]*n, "all-T"
    shapes_file = None if data_root is None else Path(data_root)/env.root/"val"/"shapes.pkl"
    if shapes_file is not None and shapes_file.exists():
        loaded = _NoGlobals(shapes_file.open("rb")).load()
        if not isinstance(loaded, list) or len(loaded) < n or not all(isinstance(s, str) for s in loaded):
            raise ValueError(f"{shapes_file}: expected a list of shape names")
        shapes, shapes_source = loaded[:n], cache.file_sha(shapes_file)
    lengths = [int(x) for x in z["lengths"]]
    return (z["states"], z["actions_file"], z["lengths"], shapes), lengths, pusht_task(index["npz_sha256"]["val"], shapes, shapes_source)


def pusht_task(val_npz_sha256: str, shapes: list, shapes_source: str) -> dict:
    """Push-T 回合的数据身份：起点、目标、重放的专家动作都从 val.npz 和形状表来，写进 run.json 的 task。"""
    return {"goal_source": "dset", "val_npz_sha256": val_npz_sha256, "shapes_source": shapes_source,
            "shapes_sha256": hashlib.sha256(json.dumps(list(shapes)).encode()).hexdigest()}


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def table_sha256(table: tuple[Episode, ...] | None = None) -> str:
    """标准回合表（编号、rank、local_seed、ep_seed）的摘要。"""
    rows = [[e.index, e.rank, e.local_seed, e.seed] for e in (table or episode_table())]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


FINGERPRINT_KEYS = ("schema", "env", "row", "cost", "actions", "eps", "cem", "identity", "task", "episode_table_sha256",
                    "upstream_commit", "sources")


def source_hashes() -> dict:
    return {s: (cache.file_sha(ROOT/s) if (ROOT/s).is_file() else None) for s in SOURCES}


def same_encoder(built: dict, registered) -> bool:
    """规划时建的编码器身份和检查点训练时登记的编码器身份（特征文件里的身份）是否相同，按 JSON 表示比。Codex WMS-c1-fix1 R2。"""
    norm = lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False)        # noqa: E731
    return isinstance(registered, dict) and bool(registered) and norm(built) == norm(registered)


def run_fingerprint(head: dict) -> str:
    """run.json 里决定结果的全部字段（FINGERPRINT_KEYS）的 sha256；每个回合文件都带着它。trace（分块、设备、库版本）
    只作追溯，不进指纹：换分块、换机器续跑是允许的。"""
    missing = [k for k in FINGERPRINT_KEYS if k not in head]
    if missing:
        raise ValueError(f"run.json is missing {missing}")
    body = json.dumps({k: head[k] for k in FINGERPRINT_KEYS}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def run(env: ev.EnvSpec, *, row: str, episodes: tuple[Episode, ...], env_handle, out_dir: Path, identity: dict,
        model: Predictor | None = None, encoder=None, config: CEMConfig = UPSTREAM_CEM, cost: str = "ln_l2",
        eps: float = LN_EPS, chunk: int = 100, device="cpu", pusht_val=None, draws=None, actions: str = "own",
        task: dict | None = None) -> Path:
    """逐回合写 <out_dir>/episodes/ep<编号3位>.json（可断点续跑），并写 run.json。run.json 里决定结果的字段算成一个指纹，
    每个回合文件都带着；已有的 run.json 或回合文件指纹不同就拒绝续写。"""
    out_dir = Path(out_dir)
    (out_dir/"episodes").mkdir(parents=True, exist_ok=True)
    arm = row in ARMS
    if env.goal_source == "dset" and not (task and task.get("val_npz_sha256")):
        raise ValueError("Push-T runs must record the identity of the val split they draw episodes from (task)")
    head = {"schema": RUN_SCHEMA, "env": env.name, "row": row, "cost": cost if arm else None,
            "actions": actions if arm else None, "eps": float(eps) if arm else None,
            "cem": dataclasses.asdict(config), "identity": identity,
            "task": task or {"goal_source": env.goal_source}, "episode_table_sha256": table_sha256(),
            "upstream_commit": ev.UPSTREAM_COMMIT, "sources": source_hashes()}
    head = json.loads(json.dumps(head))                       # 和读回来的 JSON 同一种表示再比
    mark = run_fingerprint(head)
    head_file = out_dir/"run.json"
    if head_file.exists():
        old = json.loads(head_file.read_text(encoding="utf-8"))
        if any(k not in old for k in FINGERPRINT_KEYS) or run_fingerprint(old) != mark:
            raise SystemExit(f"{out_dir} holds a different run (identity, config, task data or sources changed)")
    else:
        _write(head_file, {**head, "trace": {"chunk": chunk, "device": str(device), "torch": torch.__version__,
                                             "numpy": np.__version__}})
    table = {e.index: e for e in episode_table()}
    for ep in episodes:
        if table.get(ep.index) != ep:
            raise ValueError(f"episode {ep.index} is not a row of the standard episode table")
        path = out_dir/"episodes"/f"ep{ep.index:03d}.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")).get("run_sha256") != mark:
                raise SystemExit(f"{path} was written by a different run")
            continue
        setup = setup_episode(env_handle, env, ep, pusht_val=pusht_val, draws=draws)
        record = run_episode(env_handle, env, ep, setup, row=row, model=model, encoder=encoder, config=config,
                             cost=cost, eps=eps, chunk=chunk, device=device, actions=actions)
        _write(path, {**record, "run_sha256": mark})
    return out_dir


def _write(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_run(out_dir: Path, episodes: int = EPISODES) -> dict:
    """读一次运行并验收：run.json 的 schema 和指纹；每个回合文件属于这次运行（指纹、环境、行、代价、动作模式），
    并且就是标准回合表的那一行（编号、rank、local_seed、ep_seed）。回合不全报错（汇总只收完整的 96 回合）。"""
    out_dir = Path(out_dir)
    head = json.loads((out_dir/"run.json").read_text(encoding="utf-8"))
    if head.get("schema") != RUN_SCHEMA:
        raise ValueError(f"{out_dir}: run.json schema is {head.get('schema')!r}, expected {RUN_SCHEMA!r}")
    mark = run_fingerprint(head)
    if head["episode_table_sha256"] != table_sha256():
        raise ValueError(f"{out_dir}: written against a different episode table")
    table = episode_table()
    if not 0 < episodes <= len(table):
        raise ValueError("episodes must be within the standard table")
    eps = []
    for i in range(episodes):
        path = out_dir/"episodes"/f"ep{i:03d}.json"
        if not path.exists():
            raise ValueError(f"{out_dir}: episode {i} missing")
        rec = json.loads(path.read_text(encoding="utf-8"))
        e = table[i]
        want = {"schema": SCHEMA, "run_sha256": mark, "env": head["env"], "row": head["row"], "cost": head["cost"],
                "actions": head["actions"], "episode": e.index, "rank": e.rank, "local_seed": e.local_seed, "ep_seed": e.seed}
        wrong = [k for k, v in want.items() if rec.get(k) != v]
        if wrong:
            raise ValueError(f"{path}: does not belong to this run or to the standard episode table ({', '.join(wrong)})")
        # 结果字段的类型：成功率的定义是二值的成功判定，位置差、角差是有限的非负数（Codex WMS-c1-fix2 F2）
        if type(rec.get("success")) is not bool:
            raise ValueError(f"{path}: success must be true or false, got {rec.get('success')!r}")
        for key in ("position_diff",) + (("angle_diff",) if head["env"] == "pusht" else ()):
            v = rec.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{path}: {key} must be a finite non-negative number, got {v!r}")
        eps.append(rec)
    return {"head": head, "episodes": eps, "run_sha256": mark}


# ---------------------------------------------------------------- 命令行

def _slice(text: str) -> tuple[int, int]:
    a, b = text.split(":")
    lo, hi = int(a), int(b)
    if not 0 <= lo < hi <= EPISODES:
        raise argparse.ArgumentTypeError("episodes must be lo:hi within 0:96")
    return lo, hi


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m po_jepa.wms.planning", description=__doc__.split("\n")[0])
    p.add_argument("--env", required=True, choices=sorted(ev.ENVS))
    p.add_argument("--row", required=True, choices=ARMS + REFERENCE_ROWS)
    p.add_argument("--out", required=True, type=Path, help="结果根目录；本次写到 <out>/<env>/<row>[/seed<k>]/<cost>")
    p.add_argument("--jepa-wms-root", required=True, type=Path, help="facebookresearch/jepa-wms checkout @ 13cf1d9")
    p.add_argument("--prepared-root", type=Path, help="WMS-a prepare 的 --out-root（Push-T 规划目标要读 val.npz）")
    p.add_argument("--data-root", type=Path, help="WMS-a 的 --data-root（Push-T 读 shapes.pkl，没有就全是 T）")
    p.add_argument("--run-dir", type=Path, help="训练臂：WMS-b 的训练目录（load_for_planning）")
    p.add_argument("--seed", type=int, help="训练臂的训练种子（可不给；给了就必须等于检查点登记的种子，结果路径用登记的那个）")
    p.add_argument("--cost", default="ln_l2", choices=COSTS)
    p.add_argument("--actions", default="own", choices=ACTION_MODES,
                   help="zero = 动作失效干预：规划时模型看到的动作全置零，结果写到 <cost>-actzero")
    p.add_argument("--episodes", type=_slice, default=(0, EPISODES))
    p.add_argument("--encoder", default="vjepa21", choices=("vjepa2", "vjepa21"))
    p.add_argument("--encoder-upstream-root", type=Path)
    p.add_argument("--encoder-checkpoint", type=Path)
    p.add_argument("--fake-encoder", action="store_true", help="CPU 流程测试")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--chunk", type=int, default=100)
    a = p.parse_args(argv)
    env = ev.get(a.env)
    import_upstream(a.jepa_wms_root)
    table = episode_table()
    pusht_val = draws = task = None
    if env.goal_source == "dset":
        if a.prepared_root is None:
            raise SystemExit("--prepared-root is required for Push-T")
        pusht_val, lengths, task = load_pusht_val(a.prepared_root, a.data_root)
        draws = pusht_dset_draws(table, lengths)
        task["draws_sha256"] = hashlib.sha256(json.dumps([list(draws[e.index]) for e in table]).encode()).hexdigest()
    model = encoder = None
    identity = {"row": a.row}
    if a.row in ARMS:
        if a.run_dir is None:
            raise SystemExit("trained arms need --run-dir")
        from po_jepa.wms import training          # WMS-b
        model, ident = training.load_for_planning(a.row, a.run_dir, torch.device(a.device))
        if ident.get("env") != env.name or ident.get("arm") != a.row:
            raise SystemExit(f"{a.run_dir} is {ident.get('arm')} trained on {ident.get('env')}, not {a.row} on {env.name}")
        if not isinstance(ident.get("seed"), int) or (a.seed is not None and a.seed != ident["seed"]):
            raise SystemExit(f"{a.run_dir} was trained with seed {ident.get('seed')}, --seed says {a.seed}")
        a.seed = ident["seed"]
        from po_jepa.wms import encode as we
        encoder = we.build_row_encoder(a.encoder, pair=env.tubelet == "pair", fake=a.fake_encoder,
                                       upstream_root=a.encoder_upstream_root, checkpoint=a.encoder_checkpoint, device=a.device)
        if not same_encoder(encoder.identity, ident.get("encoder_identity")):     # 预测器只能在它训练时的表征上规划
            raise SystemExit(f"{a.run_dir} was trained on features from encoder {ident.get('encoder_identity')}, "
                             f"but planning built {encoder.identity}")
        identity.update(model=ident, train_seed=a.seed, encoder=encoder.identity)
        out = a.out/env.name/a.row/f"seed{a.seed}"/(a.cost if a.actions == "own" else f"{a.cost}-act{a.actions}")
    else:
        if a.actions != "own":
            raise SystemExit("--actions zero only applies to trained arms")
        out = a.out/env.name/a.row
    run(env, row=a.row, episodes=table[a.episodes[0]:a.episodes[1]], env_handle=make_env(env), out_dir=out,
        identity=identity, model=model, encoder=encoder, cost=a.cost, chunk=a.chunk, device=a.device,
        pusht_val=pusht_val, draws=draws, actions=a.actions, task=task)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

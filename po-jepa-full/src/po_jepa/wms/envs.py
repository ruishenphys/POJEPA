"""三个规划环境的登记表（docs/segments/WMS.md §2）。

每一项都对着上游 facebookresearch/jepa-wms @ 13cf1d9 核过（文件和行在注释里），数据包对着 DINO-WM 的 OSF 项目 bmw48
（和 HF facebook/jepa-wms 上的 zip 逐字节同大小；OSF 不用登录，HF 要登录同意条款）。
本模块只放常数，不读文件、不跑环境。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from po_jepa.actions import ControlSpec

UPSTREAM_REPO = "https://github.com/facebookresearch/jepa-wms"
UPSTREAM_COMMIT = "13cf1d9c7e476f53c17714d2e0f1dc239a883ce0"
OSF_PROJECT = "bmw48"
OSF_VIEW_ONLY = "a56a296ce3b24cceaf408383a175ce28"   # DINO-WM README 给的只读链接
FRAMESKIP = 5             # 上游训练和规划配置 data.custom.frameskip（三个环境相同）
FRAME_SIZE = 224          # 数据里的画面边长（三个环境都是 224×224）
ENCODER_SIZE = 256        # 我们编码器的输入边长（16×16 token）
UPSTREAM_SPLIT_SEED = 234          # 训练配置 data.seed（Wall、PointMaze 的随机划分用它）
UPSTREAM_SPLIT_RATIO = 0.9         # data.custom.split_ratio
SELECTION_FRACTION = 0.05          # 我们的选点集：从上游训练集按哈希留 5%（WMS.md §2 第 3 条）
SELECTION_SALT = "wms-selection-v1"
ACTION_BOUND_SIGMA = 12.0         # ControlSpec 的界：归一化后 ±12σ（真数据最大 |u|：Push-T 10.2、Wall 2.4、PointMaze 1.7）


@dataclass(frozen=True)
class EnvSpec:
    """一个环境的数据和协议常数。

    frames：`mp4`（Push-T，RGB 视频）、`pth_tchw_float`（Wall，float32 [T+1,3,224,224]，0–255，非整数）、
    `pth_thwc_uint8`（PointMaze，uint8 [T,224,224,3]）。
    layout：`folders`（train/、val/ 两个子目录）或 `random`（一个目录，按 randperm(种子 234) 前 90% 训练）。
    动作：模型侧 u = (a_文件 / action_scale − action_mean) / action_std（上游 Preprocessor 的归一化，
    均值方差取上游 app/plan_common/datasets/__init__.py 的 DATA_STATS）。
    tubelet：`pair`（两帧编码，前一帧 = 1 个模型步 = FRAMESKIP 个环境步之前）或 `dup`（单帧复制）。
    phases：编码的相位数（第 p + FRAMESKIP·k 帧，p < phases）；Push-T 只编相位 0（存储，WMS.md §2 第 4 条）。
    """

    name: str
    upstream_task: str
    archive: str
    osf_file: str
    archive_size: int
    archive_sha256: str
    root: str
    layout: str
    action_file: str
    action_scale: float
    action_mean: tuple[float, float]
    action_std: tuple[float, float]
    state_names: tuple[str, ...]
    frames: str
    env_step_seconds: float
    env_step_note: str
    tubelet: str
    phases: int
    goal_source: str
    success_rule: str

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def interval_seconds(self) -> float:
        """模型一步的时长 = FRAMESKIP 个环境步。"""
        return FRAMESKIP*self.env_step_seconds

    def download_url(self) -> str:
        return f"https://osf.io/download/{self.osf_file}/?view_only={OSF_VIEW_ONLY}"


ENVS: dict[str, EnvSpec] = {
    # pusht_dset.py：rel_actions.pth / action_scale 100，ACTION_MEAN/STD 写死；states 5 维 + velocities 2 维 = 7 维；
    # 划分是 train/、val/ 两个目录（load_pusht_slice_train_val）；环境 pusht_env.py：sim_hz 100、control_hz 10 → 一步 0.1 s；
    # 成功判据 pusht_gym_wrap.eval_state；目标来源 configs/evals/simu_env_planning/pt/jepa-wm/*.yaml goal_source: dset
    "pusht": EnvSpec(
        name="pusht", upstream_task="pusht-base", archive="pusht_noise.zip", osf_file="k2d8w",
        archive_size=2785304515,
        archive_sha256="442f5dee246edf670964ed7bdecd248683cd6d00580fa0e4d458abb53f92da08",
        root="pusht_noise", layout="folders", action_file="rel_actions.pth", action_scale=100.0,
        action_mean=(-0.008700000122189522, 0.006800000090152025),
        action_std=(0.20190000534057617, 0.20020000636577606),
        state_names=("agent_x", "agent_y", "block_x", "block_y", "block_angle", "agent_vx", "agent_vy"),
        frames="mp4", env_step_seconds=0.1, env_step_note="pusht_env.py sim_hz 100, control_hz 10",
        tubelet="pair", phases=1, goal_source="dset",
        success_rule="‖(agent_xy, block_xy)_goal − (·)_final‖ < 20 且 |Δangle| < π/9（pusht_gym_wrap.eval_state）"),
    # wall_dset.py：actions.pth / 1，归一化用整份数据的均值方差（= DATA_STATS["wall"]）；states 2 维；
    # obses/episode_XXX.pth 是 float32 [51,3,224,224]（比动作多一帧，上游只用前 50 帧）；随机划分；
    # 环境没有物理时钟（DotWall 一步就是一次位移），env_step_seconds 取名义 1；成功判据 wall_gym_wrap.eval_state
    "wall": EnvSpec(
        name="wall", upstream_task="wall-base", archive="wall_single.zip", osf_file="49rnx",
        archive_size=1668205895,
        archive_sha256="2b4ae4ed0ad03b337efac637f17752e7e7e27f864fec39dc25b51fef490c980d",
        root="wall_single", layout="random", action_file="actions.pth", action_scale=1.0,
        action_mean=(-0.005564616061747074, 0.013197818771004677),
        action_std=(0.752332866191864, 0.7466897964477539),
        state_names=("dot_x", "dot_y"),
        frames="pth_tchw_float", env_step_seconds=1.0, env_step_note="DotWall has no physical clock; nominal 1 per step",
        tubelet="dup", phases=FRAMESKIP, goal_source="random_state",
        success_rule="‖dot_goal − dot_final‖ < 4.5（wall_gym_wrap.eval_state）"),
    # point_maze_dset.py：actions.pth / 1，归一化用数据均值方差（= DATA_STATS["pointmaze"]）；states 4 维；
    # obses 是 uint8 [100,224,224,3]；seq_lengths.pth；随机划分；maze_model.py timestep 0.01 × frame_skip 5 → 一步 0.05 s
    "pointmaze": EnvSpec(
        name="pointmaze", upstream_task="maze-base", archive="point_maze.zip", osf_file="vr5gy",
        archive_size=718363945,
        archive_sha256="6c48ccf22c90b9af8dcf0e2cd70849aec8dd8e214ac5f1f09552bf8bc9494acc",
        root="point_maze", layout="random", action_file="actions.pth", action_scale=1.0,
        action_mean=(7.821338658686727e-05, 0.0006003659800626338),
        action_std=(0.5769129991531372, 0.577587902545929),
        state_names=("x", "y", "vx", "vy"),
        frames="pth_thwc_uint8", env_step_seconds=0.05, env_step_note="maze_model.py timestep 0.01, frame_skip 5",
        tubelet="pair", phases=FRAMESKIP, goal_source="random_state",
        success_rule="‖xy_goal − xy_final‖ < 0.5（pointmaze_gym_wrap.eval_state）"),
}


def get(name: str) -> EnvSpec:
    if name not in ENVS:
        raise ValueError(f"unknown jepa-wms environment {name!r}; choose from {sorted(ENVS)}")
    return ENVS[name]


def control_spec(env: EnvSpec) -> ControlSpec:
    """模型侧动作 u_model = (a_物理 − offset)/scale，物理动作 a_物理 = 文件里的动作 / action_scale（上游 Preprocessor 前的值），
    offset = 均值、scale = 标准差，所以 u_model 就是上游归一化后的动作。一个控制周期 = 一个模型步 = FRAMESKIP 个环境步，
    周期内每个环境步一段分段常数动作（WMS.md §2 第 2 条）。界按归一化后 ±ACTION_BOUND_SIGMA 给（prepare 核数据全在界内）。"""
    bound = tuple(float(m + s*ACTION_BOUND_SIGMA) for m, s in zip(env.action_mean, env.action_std))
    lower = tuple(float(m - s*ACTION_BOUND_SIGMA) for m, s in zip(env.action_mean, env.action_std))
    if any(not math.isfinite(x) for x in (*bound, *lower)):
        raise ValueError("non-finite action bounds")
    return ControlSpec(
        action_dim=2,
        control_period_seconds=env.interval_seconds,
        channel_names=("a_x", "a_y"),
        channel_units=(f"{env.name}_action_unit",)*2,
        lower_bounds=lower,
        upper_bounds=bound,
        scale=tuple(float(s) for s in env.action_std),
        offset=tuple(float(m) for m in env.action_mean),
        definition_source=(f"jepa-wms@{UPSTREAM_COMMIT[:7]} {env.name}: {env.action_file} / {env.action_scale:g}, "
                           f"normalized with DATA_STATS mean/std; {FRAMESKIP} env steps per interval "
                           f"({env.env_step_note})"))

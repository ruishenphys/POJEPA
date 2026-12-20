"""v7 可调数据集的“规划”任务：把小球（或染料）推到目标，报成功率（与真实数据上的“规划成功率”同一类指标）。

每个回合：测试轨迹 tid 的第 start 个 tick 为起点；目标状态渲染并编码成目标特征 z_goal。规划器在模型里搜动作：
  CEM（交叉熵法）在 H 个 tick 的分段常数动作上搜索，代价 = JEPA 距离 d(Φ(z_now, u, 剩余时长), z_goal)；
  MPC：每次只执行前 --replan 个 tick（在真值仿真里执行），重新渲染、编码当前画面再规划剩下的。
目标 = 从起点按一段随机动作（每 2 tick 换一次）走 H 个 tick 后的状态（保证可达，且与“不动”的结果拉开距离）。
20 次重抽都达不到门槛的回合记为目标无效（报告的 goal_valid、goals），不进成功率和误差统计。
同时给出三个参照（同一批回合）：
  zero   ：一直不动；
  random ：随机动作；
  oracle ：同样的 CEM，但代价用真值仿真器里的状态距离（能做到多好的上界）。
成功判据（--success 可改）：最终状态误差 ≤ 0.5 × 不动时的误差（二阶场景另并入速度，见下面 S25b5）；小球场景另报受控小球到目标的平均距离（像素）。
“状态误差”用的状态摘要（报告里的 state_summary）：小球场景是受控小球位置；advection_diffusion 是 16×16 平均浓度场；
S21b 新场景 gray_scott 是 U、V 的 16×16 池化场（512 维，和 advection_diffusion 同一类），push 是方块位姿
(b_x, b_y, size/2·θ)，也就是要把方块推到目标，推杆在哪不算。push 的真值规划（oracle）代价用完整状态
(c_x, c_y, b_x, b_y, size/2·θ) 到目标状态的距离：只看方块时推杆碰到方块之前代价处处相同，CEM 无从下手；模型规划的代价
本来就是到目标画面（推杆也在画面里）的特征距离。push 的目标动作不是纯随机（随机动作很少碰到方块）：
每 2 个 tick 一段，方向 = 起点时推杆指向方块中心的方向 ± 30° 内均匀，幅值 ∈ [0.25, 0.5]，同样要求方块位姿和“不动”差 ≥ 0.15。
S25a 二阶场景（po_jepa.configuration）：状态摘要是画面上看得到的位置——pendulum 摆锤 (sin θ, −cos θ)、cart_pole 小车和摆锤
(x, x + l·sin θ, l·cos θ)、spring_chain 和 bouncing_balls 第 0 个（受控）质点/球的位置、wave 是 u 的 16×16 池化场（256 维，
场，目标门槛按 5%）；S25a 时速度不计入（目标只是一帧画面），S25b5 起成功判据并入速度（见下）。真值规划的代价也用这个摘要（S25b5 起接上 τ·速度）；目标动作与粒子类场景相同（均匀随机，
每 2 tick 一段）。“不动”在二阶场景里不是停住：惯性和振荡照样在走，成功判据的基准仍是“不动时的位置误差”。
spring_chain 的目标门槛是 0.03（GOAL_GAP）：弹簧硬（k = 16），8 个 tick 的随机动作只把受控质点推开约 0.04（≈ 2 像素），
0.15 根本够不着（S25a 实测，docs/segments/S25a.md §3）。
二阶场景的编码跟训练数据集的调节项走，和 encode_v7 写的缓存是同一条规则：不带 tubelet=pair 是单帧复制（dup，特征看不到速度）；
带 tubelet=pair 是两帧编码（S25b，docs/segments/S25b2.md）：每个送进模型的特征都是 Z_t = E([P(I_{t−1}), P(I_t)])，前一帧永远是
1 tick（0.25 s）前的画面：
  起点（tick start）    ：前一帧是测试轨迹自己在 tick start−1 的画面（start = 0 时是 t = −1 那一帧），与缓存里那一行同一个输入；
  目标（tick start+H）  ：前一帧是目标动作序列走到 tick start+H−1 的状态（H = 1 时是起点状态）；
  重规划（执行到 tick t）：前一帧是实际执行轨迹在 tick t−1 的状态（--replan 1 时就是上一次执行后的状态）。
所以目标特征里带着“按目标动作到达时”的速度；模型规划的代价仍是到目标特征的 JEPA 距离。
S25b5（Jerry 2026-11-25 定，新口径）：二阶场景的成功判据并入速度，“到了位置但速度不对”算失败。e_q 是规划摘要（位置）的
误差，e_v 是规划摘要的时间导数（configuration.controlled_velocity，世界单位/秒）的误差，e_q0 是“不动”的位置误差：
  成功 ⇔ max(e_q, τ·e_v) ≤ --success × e_q0，τ = VELOCITY_SECONDS = 1 tick = 0.25 s（两帧编码的间隔）；
也就是两帧间隔内速度误差造成的位移不超过位置的容差。真值规划（oracle）的代价相应是 √(e_q² + τ²·e_v²)（oracle_target
接上 τ·速度），这样它仍是新判据下的上界。目标的抽法和门槛（goal_far_enough）不变，只看位置，所以回合和以前是同一批。
判据属于任务本身，单帧复制（dup，特征看不到速度）的对照也用同一条。报告另给只看位置的旧成功率
（position_only_success_rate，即 e_q ≤ --success × e_q0）和速度误差；二阶场景的 success_rate、oracle 的各项与 S25b5 之前
的结果不可比。一阶场景和 push 的状态里没有速度，判据、代价和报告逐位不变。
--test-variant 是整个替换训练数据集的调节项：训练和测试两边的 tubelet 必须相同，否则两帧特征上训练的模型会读到单帧复制的
特征（或反过来），直接拒绝。

用法（GPU，需要冻结编码器做目标与重规划编码）：
  python tools/plan_v7.py --job ../results-v7/full/double_well/seed1703/po_jepa_full \
      --upstream-root ../vjepa2 --checkpoint ../checkpoints/vjepa2-vitg-fpc64-256.pth \
      --episodes 100 --horizon 8 --output ../results-v7/full/plan/double_well-po_jepa_full-seed1703.json --device cuda:0
--job 是 run.py run 的输出目录（模型、数据集、种子都从里面读，不用再写）。
--test-variant 可选：在换了调节项的场景里规划（分布外规划）。
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def summary(system_name, system, v, state):
    """规划误差用的状态摘要（见文件头）。state 是 variant_trajectory / variant_fields 的一帧。"""
    import numpy as np
    if system_name == "advection_diffusion":
        return state.reshape(16, 16, 16, 16).mean((1, 3)).reshape(-1)
    if system_name == "gray_scott":
        return system.hidden(state[None])[0][:512]               # U、V 池化场；注入点不计入
    if system_name == "push":
        return np.array([state[2], state[3], .5*v.param("push", "size")*state[4]])   # 方块位姿
    from po_jepa import configuration, variants
    if system_name in variants.SECOND_ORDER:                     # S25a：构形里受控的那部分（wave 先池化）
        return configuration.controlled(system_name, system.hidden(np.asarray(state)[None])[0], dict(v.params))
    return state[:2]                                             # 受控小球（多粒子场景是第 0 个）


VELOCITY_SECONDS = .25                  # S25b5：速度误差换成位移用的时间 τ = 1 tick（见文件头）


def summary_velocity(system_name, system, v, state):
    """S25b5：二阶场景规划摘要的时间导数（世界单位/秒；wave 是 u_t 的池化场）；其他场景没有速度，返回 None。"""
    import numpy as np
    from po_jepa import configuration, variants
    if system_name not in variants.SECOND_ORDER:
        return None
    return configuration.controlled_velocity(system_name, system.hidden(np.asarray(state)[None])[0], dict(v.params))


def oracle_target(system_name, system, v, state):
    """真值规划的代价用的状态：push 是完整状态（见文件头）；二阶场景是 [summary, τ·summary_velocity]（S25b5），
    到目标的 L2 就是 √(e_q² + τ²·e_v²)；其他场景就是 summary。"""
    import numpy as np
    if system_name == "push":
        return np.array([state[0], state[1], state[2], state[3], .5*v.param("push", "size")*state[4]])
    q = summary(system_name, system, v, state)
    vel = summary_velocity(system_name, system, v, state)
    return q if vel is None else np.concatenate((q, VELOCITY_SECONDS*vel))


def success(e_q, e_v, e_q0, ratio):
    """S25b5 成功判据（逐回合，数组）：没有速度（e_v 是 None）时 e_q ≤ ratio·e_q0（与以前相同）；
    有速度时 max(e_q, τ·e_v) ≤ ratio·e_q0。e_q0 下限 1e-9（与以前相同）。"""
    import numpy as np
    tol = ratio*np.maximum(np.asarray(e_q0, dtype=np.float64), 1e-9)
    e = np.asarray(e_q, dtype=np.float64)
    if e_v is not None:
        e = np.maximum(e, VELOCITY_SECONDS*np.asarray(e_v, dtype=np.float64))
    return e <= tol


def goal_controls(system_name, state, horizon, goal_rng):
    """目标动作 [H,2]：每 2 个 tick 一段。push 朝方块推（见文件头），其他场景均匀随机（与 S21b 之前逐位相同）。"""
    import numpy as np
    n = (horizon+1)//2
    if system_name == "push":
        d = state[2:4]-state[:2]
        angle = math.atan2(d[1], d[0])+goal_rng.uniform(-math.pi/6, math.pi/6, n)
        size = goal_rng.uniform(.25, .5, n)
        return np.repeat(np.stack((size*np.cos(angle), size*np.sin(angle)), 1), 2, 0)[:horizon]
    return np.repeat(goal_rng.uniform(-.5, .5, (n, 2)), 2, 0)[:horizon]


def episode_commands(history, start, actions):
    """一次续算用的逐 tick 下达动作 [32,2]：tick < start 是这一回合已经下达的命令 history[:start]（回合起点前是测试轨迹
    自己的下达动作，之后是已执行的规划动作），[start, start+k) 是 actions（截到 ±0.5），其余为 0。
    S25a 修改（Codex 审核）：原来每次续算都从全零的命令表起，带执行延迟 delay 时窗口开头执行的“已排队命令”被清零，
    目标、“不动”参照、候选和 MPC 实际执行用的不是同一个执行器状态。delay = 0 时 tick < start 的命令不影响续算（逐位不变）。"""
    import numpy as np
    k = len(actions)
    vals = np.zeros((32, 2))
    vals[:start] = np.asarray(history, dtype=np.float64)[:start]
    vals[start:start+k] = np.clip(actions, -.5, .5)
    return vals


def rollout_path(system, v, field_scene, tid, state, start, actions, history):
    """从 state（tick=start）起执行下达动作 actions[k,2]（窗口前的命令见 episode_commands），返回整段状态 [k+1, …]：
    第 j 个是 tick start+j 的状态，第 0 个就是 state。S25b：两帧编码要用倒数第二个（终点前 1 tick）。"""
    from po_jepa import systems
    c = systems.tick_controls(tid, episode_commands(history, start, actions))
    k = len(actions)
    if field_scene:
        return system.variant_fields(tid, v, controls=c, start=start, field=state, ticks=k)
    return system.variant_trajectory(tid, v, controls=c, start=start, state=state, ticks=k)


def rollout(system, v, field_scene, tid, state, start, actions, history):
    """rollout_path 的终点状态。"""
    return rollout_path(system, v, field_scene, tid, state, start, actions, history)[-1]


def check_same_tubelet(base, test_spec):
    """S25b：--test-variant 整个替换调节项，训练和测试数据集的 tubelet 必须相同（在建模型、读 checkpoint 之前调用）。"""
    if base.knobs.tubelet != test_spec.knobs.tubelet:
        raise SystemExit(f"训练数据集 {base.scene} 是 tubelet={base.knobs.tubelet}，测试数据集 {test_spec.scene} 是 "
                         f"tubelet={test_spec.knobs.tubelet}：两帧和单帧复制的特征不能跨着规划，--test-variant 里要写相同的 tubelet")
    # ENC21：编码器同理（--test-variant 整个替换调节项，不写 encoder 就成了默认的 V-JEPA 2）
    if base.knobs.encoder != test_spec.knobs.encoder:
        raise SystemExit(f"训练数据集 {base.scene} 是 encoder={base.knobs.encoder}，测试数据集 {test_spec.scene} 是 "
                         f"encoder={test_spec.knobs.encoder}：两种编码器的特征不能跨着规划，--test-variant 里要写相同的 encoder")


GOAL_GAP = {"spring_chain": .03}        # S25a：非场场景的绝对门槛，默认 0.15（见文件头）


def goal_far_enough(g, zero_final, relative, absolute=.15):
    """目标门槛：与“不动”的终点差 ≥ 0.05 × 目标范数（场：advection_diffusion、gray_scott、wave）或 ≥ absolute（其他场景，
    默认 0.15；S25a：spring_chain 0.03，见 GOAL_GAP）。"""
    import numpy as np
    gap = np.linalg.norm(g-zero_final)
    return bool(gap >= (.05*np.linalg.norm(g) if relative else absolute))


def _parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--upstream-root", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--ac-checkpoint", type=Path, help="条件是 vjepa2_ac 时需要")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--horizon", type=int, default=8, help="目标在多少个控制 tick（0.25 s）之后")
    p.add_argument("--replan", type=int, default=2, help="每执行几个 tick 重新规划一次")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--elites", type=int, default=24)
    p.add_argument("--oracle-samples", type=int, default=64, help="oracle 每次 CEM 的样本数（真值仿真在 CPU 上逐个跑）")
    p.add_argument("--success", type=float, default=.5)
    p.add_argument("--test-variant", default=None)
    p.add_argument("--no-baselines", action="store_true", help="不跑 zero/random/oracle 参照（它们与模型无关，每个场景只需在一个任务里跑）")
    p.add_argument("--fake-encoder", action="store_true", help="仅 CPU 流程测试")
    return p.parse_args()


def training_root(job_dir, job, condition, base_tag, read):
    """选中 checkpoint 所在的训练目录（在建模型、读 checkpoint 之前调用）。任务目录自己的 training/<条件> 完成了就用它；
    否则跟 job.json 的 training_run 到来源任务。S25b2（Codex 审核 F1）：来源任务的条件、数据集、种子必须和这个任务的
    job.json 一致。数据集名带调节项（含 tubelet），所以声明是两帧、实际指向单帧复制上训练的来源（或反过来）会在这里拒绝；
    原来只读来源的 report.json，不核它是哪个数据集上训练的。"""
    root = job_dir/"training"/condition
    if (root/"COMPLETE.json").exists() or not job.get("training_run"):
        return root
    source = Path(job["training_run"])/"run"/"job"
    if not (source/"job.json").exists():
        raise SystemExit(f"training_run {job['training_run']} 下没有 run/job/job.json：核不了训练来源是哪个数据集")
    record = read(source/"job.json")
    want = dict(condition=condition, dataset=base_tag, seed=job["seed"])
    got = {k: record.get(k) for k in want}
    if got != want:
        raise SystemExit(f"训练来源 {source} 是 {got}，这个任务是 {want}：条件、数据集（含 tubelet）、种子必须相同")
    return source/"training"/condition


def _job_env(job_dir):
    for sub in ("run/job", "job", "run", "."):
        if (job_dir/sub/"job.json").exists():
            job_dir = (job_dir/sub).resolve(); break
    job = json.loads((job_dir/"job.json").read_text())
    os.environ.update(PO_JEPA_PROTOCOL="v7", PO_JEPA_SEED=str(job["seed"]), PO_JEPA_UPDATES=str(job["updates"]))
    # S28c：S28b 的变体（多段切分、零初始化）记在 job.json 的 variant 键里（默认变体没有这个键），评测工具要按训练时的变体
    # 建模型和预登记，否则多段切分/零初始化的任务目录读不进来；默认变体显式设回默认值，不受外面残留的环境变量影响
    variant = job.get("variant") or {}
    os.environ.update(PO_JEPA_TEMPORAL_PARTITION=variant.get("temporal_partition", "bisection"),
                      PO_JEPA_READOUT_INIT=variant.get("readout_init", "xavier"),
                      # C3：空间基底数 K 和补空间（默认 K=16、不建补空间时 job.json 没有这两个键）
                      PO_JEPA_MODES=variant.get("modes", "16"), PO_JEPA_COMPLEMENT=variant.get("complement", "none"),
                      # G14：一致性权重缩放（默认 1 时 job.json 没有这两个键）
                      PO_JEPA_TIME_WEIGHT_SCALE=variant.get("time_weight_scale", "1"),
                      PO_JEPA_SPACE_WEIGHT_SCALE=variant.get("space_weight_scale", "1"),
                      # STAB：谱范数上限、阻尼下限（默认 none / 0 时 job.json 没有这两个键）
                      PO_JEPA_SPECTRAL_CAP=variant.get("spectral_cap", "none"),
                      PO_JEPA_DAMPING_FLOOR=variant.get("damping_floor", "0"),
                      # INV：读入读出互逆（默认 off 时 job.json 没有这个键）
                      PO_JEPA_READOUT_INVERSE=variant.get("readout_inverse", "off"),
                      # SEG：分段真值监督（默认 0 时 job.json 没有这个键）
                      PO_JEPA_SEGMENT_TRUTH=variant.get("segment_truth", "0"),
                      # BE：限放大结构（默认 off 时 job.json 没有这个键）
                      PO_JEPA_BOUNDED_EXPANSION=variant.get("bounded_expansion", "off"),
                      # SCALE：规模档位（默认 base 时 job.json 没有这个键）
                      PO_JEPA_SCALE=variant.get("scale", "base"),
                      # METHOD：四个方法开关（默认值时 job.json 没有这几个键）
                      PO_JEPA_COARSE_STATE=variant.get("coarse_state", "0"),
                      PO_JEPA_PAINTER_CONSISTENCY=variant.get("painter_consistency", "pass"),
                      PO_JEPA_ACTION_BUDGET=variant.get("action_budget", "0.05"),
                      PO_JEPA_DYNAMICS_WIDTH=variant.get("dynamics_width", "tier"),
                      PO_JEPA_CUTOFF_TAPER=variant.get("cutoff_taper", "0"),
                      # B1：动作响应通道（默认 off 时 job.json 没有这个键）
                      PO_JEPA_ACTION_RESPONSE=variant.get("action_response", "off"),
                      # LRDIV：学习率除数（默认 1 时 job.json 没有这个键）；检查点里登记的 lr 要和它对上才读得进来
                      PO_JEPA_LR_DIVISOR=variant.get("lr_divisor", "1"),
                      # CNORM：λ 取另一档、均衡分母（默认 own / lemma 时 job.json 没有这两个键）
                      PO_JEPA_CONSISTENCY_WEIGHTS_FROM=variant.get("consistency_weights_from", "own"),
                      PO_JEPA_CONSISTENCY_NORMALIZATION=variant.get("consistency_normalization", "lemma"),
                      # CNORM 开关三：补空间特征值（默认 mean 时 job.json 没有这个键）
                      PO_JEPA_COMPLEMENT_EIGENVALUE=variant.get("complement_eigenvalue", "mean"),
                      # LF：结构开关（默认 be 时 job.json 没有这个键）
                      PO_JEPA_STRUCTURE=variant.get("structure", "be"),
                      # TRN：动作搬运（默认 off 时 job.json 没有这个键）
                      PO_JEPA_ACTION_TRANSPORT=variant.get("action_transport", "off"),
                      # MRES：多分辨率对照臂（默认 0 时 job.json 没有这个键）；检查点里的损失快照要和它对上才读得进来
                      PO_JEPA_MULTIRES_JEPA=variant.get("multires_jepa", "0"),
                      # SSTR：空间一致性结构开关（默认 off 时 job.json 没有这个键）
                      PO_JEPA_SPACE_STRUCTURE=variant.get("space_structure", "off"),
                      # CTX：场景上下文、显式时间输入（默认 0 / off 时 job.json 没有这两个键）；混合数据记在 job.json 的 mixture 键（锚数据集写在 dataset）
                      PO_JEPA_SCENE_CONTEXT=variant.get("scene_context", "0"),
                      PO_JEPA_TIME_INPUT=variant.get("time_input", "off"),
                      PO_JEPA_MIXTURE=job.get("mixture", ""),
                      # P2：每场景训练条数、冒烟档（没写时 job.json 没有这两个键）
                      PO_JEPA_SCENE_TRAIN_COUNTS=job.get("scene_train_counts", ""),
                      PO_JEPA_SMOKE_EVAL_COUNT=str(job.get("smoke_eval_count", "")),
                      # P2: run --no-test-eval (absent when unset)
                      PO_JEPA_NO_TEST_EVAL="1" if job.get("no_test_eval") else "",
                      # CTX：BE 预算 L 的仿真器规则（默认 fixed 时 job.json 没有这个键）
                      PO_JEPA_EXPANSION_BUDGET_RULE=variant.get("expansion_budget_rule", "fixed"))
    scene, _, count = job["dataset"].rpartition("-")
    os.environ["PO_JEPA_DATASET"] = f"{scene}:{count}"
    return job_dir, job


def _refuse_unsupported(knobs, ticks):
    """规划还没接的数据集直接退出（在建模型、读 checkpoint、编码之前调用）。"""
    if knobs.horizon != ticks:
        # S24a：规划按 32 tick 的回合（start+horizon ≤ 32、TrajectoryControls）；长时程规划在第 6 阶段接
        raise SystemExit("horizon≠32 的长时程数据集：规划还没接（S24a 只做数据生成）")
    if knobs.changes_timing():
        # S24b：规划按每 tick 一帧、逐 tick 的动作；时间采样的规划在第 6 阶段接
        raise SystemExit("带时间采样调节项（fps/jitter/exposure/switch_offset）的数据集：规划还没接（S24b 只做数据生成）")
    if knobs.changes_space():
        # S24c：规划的目标画面按单帧重画（不经过相机）；空间采样的规划在第 6 阶段接
        raise SystemExit("带空间采样调节项（resolution/zoom/pan/drift）的数据集：规划还没接（S24c 只做数据生成）")


def main():
    a = _parse()
    job_dir, job = _job_env(a.job)
    if a.ac_checkpoint:
        os.environ["PO_JEPA_AC_CHECKPOINT"] = str(a.ac_checkpoint.resolve())
    sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"tools"))
    import numpy as np
    import torch
    from torch.nn import functional as F
    from po_jepa import datasets, simulation, systems, variants
    from po_jepa.actions import ControlSpec, from_physical_segments
    from po_jepa.geometry import regular_grid
    from po_jepa.runtime import cache, comparison, evaluation
    from po_jepa.runtime.workflow import read
    import encode_v7

    device = torch.device(a.device)
    condition = job["condition"]
    base = datasets.active()
    if base.system == variants.TABLETOP:
        # Codex TT3 #4：tabletop 的续算状态是 MuJoCo 积分状态（前两列是时间、推杆 x），规划的状态摘要、目标、掩码和单位都没接；
        # 在建模型、读 checkpoint 之前拒绝
        raise SystemExit("tabletop 的规划没接（状态摘要、目标、掩码、单位都没定义），见 docs/segments/TT3.md")
    # 训练数据集和 --test-variant 给出的测试数据集都在建模型、读 checkpoint 之前核（Codex 复审 S24a–c：原来测试变体在模型载入后才拒绝）
    test_spec = base if a.test_variant is None else datasets.DatasetSpec(
        base.system, base.count, variants.format(base.system, variants.parse(base.system, a.test_variant)), **base.subset_kwargs)
    for checked in (base, test_spec):
        _refuse_unsupported(checked.knobs, systems.TICKS)
    check_same_tubelet(base, test_spec)
    paired = base.knobs.tubelet == "pair"            # S25b：两帧编码（variants.validate 保证只有二阶场景）
    # —— 模型：与 transfer 相同，按任务目录里验证集选中的 checkpoint 载入 ——
    root = None if condition == "identity" else training_root(job_dir, job, condition, base.tag, read)   # 先核训练来源，再建模型
    model, loss = comparison.build_condition(condition, device)
    if condition != "identity":
        selected = read(root/"report.json")["best"]
        opt = comparison.make_optimizer(model)
        evaluation.load_selected_checkpoint(condition, selected, model=model, optimizer=opt, config=loss,
                                            expected_provenance=selected["checkpoint_provenance"], root=root)
        del opt
    model.eval()
    if a.test_variant is not None:
        datasets._set_for_tests(test_spec)
    spec = datasets.active(); v = spec.knobs; system = systems.get()
    assert spec == test_spec

    # —— 编码器 ——
    if paired:
        from po_jepa import tubelet_probe
    if a.fake_encoder:
        encoder = tubelet_probe.fake_tubelet_encoder() if paired else encode_v7._fake_encoder(torch)
    else:
        from po_jepa import encoders
        # ENC21：编码器跟数据集的 encoder 调节项走（和 encode_v7 同一个函数；默认 V-JEPA 2 的构建加载逐字不变）
        loaded = encoders.load_frozen(spec.knobs.encoder, upstream_root=a.upstream_root, checkpoint=a.checkpoint)
        # 两帧数据集用 encode_v7 写缓存时的同一个类（tubelet_probe.FrozenClipEncoder）
        encoder = encoders.frozen_encoder(loaded, device=device, pair=paired)

    def encode(frame, tid):
        """dup：frame 是一帧 [256,256,3]。pair：frame 是 [2,256,256,3]，按时间顺序（前一帧 = 1 tick 前，这一帧）。"""
        if paired:
            if frame.shape != (2, 256, 256, 3):
                raise ValueError("两帧编码要 [2,256,256,3]（前一帧，这一帧）")
            z = encode_v7._encode_trajectory(encoder, frame, tid, simulation, cache, torch, np, 1, a.fake_encoder, pair=True)
        else:
            z = encode_v7._encode_trajectory(encoder, frame[None], tid, simulation, cache, torch, np, 1, a.fake_encoder)
        return torch.from_numpy(z).float().to(device)            # [1,256,1408]

    field_scene = spec.system == "advection_diffusion"
    new_scene = spec.system in ("gray_scott", "push")+variants.SECOND_ORDER   # S21b：没有 v6 原实现，基础场景也走可调实现（S25a 加二阶场景）
    relative_gap = field_scene or spec.system in ("gray_scott", "wave")       # 场：目标与“不动”的差按场的范数的 5% 判（S25a 加 wave）

    def simulate(tid, state, start, actions, history, render=True):
        """从 state（tick=start）起执行下达动作 actions[k,2]，返回 (新状态, 新画面)。history：这一回合已下达的命令
        （episode_commands）。render=False 不画（真值规划的代价只看状态）。"""
        path = rollout_path(system, v, field_scene, tid, state, start, actions, history)
        q, end = path[-1], start+len(actions)
        if not render:
            return q, None
        if paired:
            # S25b：终点（tick end）的前一帧 = 同一段续算在 tick end−1 的状态（只走 1 个 tick 时就是 state 本身）
            if len(path) != len(actions)+1 or len(actions) < 1:
                raise ValueError("两帧编码的画面至少要续算 1 个 tick")
            return q, np.stack((picture(path[-2], tid, end-1), picture(q, tid, end)))
        return q, picture(q, tid, end)

    def picture(state, tid, tick):
        """与数据集同一套渲染：基础场景用原渲染函数，有调节项时用可调渲染。tick：这一帧的时刻（会动的干扰光点、像素噪声要用）。"""
        if field_scene:
            return (system.render_fields(state[None]) if v.is_default else system.draw_fields(state[None], tid, v, ticks=[tick]))[0]
        if v.is_default and not new_scene:
            return system.render(state[None])[0]
        return system.draw(state[None], tid, v, ticks=[tick])[0]

    summary_state = lambda state: summary(spec.system, system, v, state)
    velocity_state = lambda state: summary_velocity(spec.system, system, v, state)      # S25b5：一阶场景、push 是 None
    has_velocity = spec.system in variants.SECOND_ORDER
    oracle_state = lambda state: oracle_target(spec.system, system, v, state)
    goal_actions = lambda state: goal_controls(spec.system, state, a.horizon, goal_rng)

    spec_c = ControlSpec(2, .25, ("u_x", "u_y"), ("simulation_position_per_second",)*2,
                         (-.5, -.5), (.5, .5), (1., 1.), (0., 0.), "reference/protocol.md")

    def controls_for(u):                                          # u: [B,k,2] → 每 tick 一段
        B, k, _ = u.shape
        s = torch.arange(k, dtype=torch.float64)[None].repeat(B, 1)*.25
        return from_physical_segments(starts_seconds=s, ends_seconds=s+.25, u_values=u.float().to(device),
                                      n_segments=torch.full((B,), k, dtype=torch.int64),
                                      segment_valid=torch.ones((B, k), dtype=torch.bool), origin_seconds=torch.zeros(B, dtype=torch.float64),
                                      control_spec=spec_c, source_ids=tuple(f"plan-{i}" for i in range(B)))

    grid = regular_grid(16, 16)

    @torch.no_grad()
    def model_cost(z, z_goal, u):
        B, k, _ = u.shape
        out = []
        for i in range(0, B, 64):
            uu = u[i:i+64]
            pred = model(z.expand(uu.shape[0], -1, -1).contiguous(), controls_for(uu),
                         torch.full((uu.shape[0],), float(k), dtype=torch.float64), grid)
            ln = lambda x: F.layer_norm(x, (x.shape[-1],), eps=1e-5)
            out.append((ln(pred)-ln(z_goal)).abs().mean((1, 2)))
        return torch.cat(out).cpu().numpy()

    def oracle_cost(tid, state, start, history, goal_state, u):
        return np.array([np.linalg.norm(oracle_state(simulate(tid, state, start, ui, history, render=False)[0])-goal_state)
                         for ui in u])

    def cem(cost, k, rng, samples):
        mu, sd = np.zeros((k, 2)), np.full((k, 2), .3)
        elites = max(2, a.elites*samples//a.samples)
        for _ in range(a.iterations):
            u = np.clip(mu+sd*rng.standard_normal((samples, k, 2)), -.5, .5)
            elite = u[np.argsort(cost(u))[:elites]]
            mu, sd = elite.mean(0), elite.std(0)+1e-3
        return mu

    test = list(spec.split_range("test"))
    rng = np.random.default_rng(1703)
    goal_rng = np.random.default_rng(1704)      # 目标单独一条随机流：换模型、换规划参数时目标不变
    rows, started = [], time.perf_counter()
    for ep in range(a.episodes):
        tid = test[ep % len(test)]; start = int(datasets.START_TICKS[(ep//len(test)) % 5])
        if start+a.horizon > 32:
            start = 32-a.horizon
        states0 = (system.variant_fields(tid, v) if field_scene else system.variant_trajectory(tid, v))
        s0 = states0[start]
        history0 = systems.command_ticks(systems.commanded_controls(tid))     # 起点前已下达的命令（有延迟时还在排队）
        history0[start:] = 0.
        # 目标：同起点按随机下达动作（每 2 个 tick 换一次）走 H 个 tick；与“不动”的结果差得足够远才用（最多重抽 20 次）
        zero_state = simulate(tid, s0, start, np.zeros((a.horizon, 2)), history0, render=False)[0]
        zero_final = summary_state(zero_state)
        for _ in range(20):
            gu = goal_actions(s0)
            goal_state, goal_frame = simulate(tid, s0, start, gu, history0)
            g = summary_state(goal_state)
            valid = goal_far_enough(g, zero_final, relative_gap, GOAL_GAP.get(spec.system, .15))
            if valid:
                break
        # S21b（Codex 审核）：20 次都没达到门槛的目标记为无效，不进成功率和误差统计（规划照常跑，随机流消耗不变）
        z_goal = encode(goal_frame, tid); g_oracle = oracle_state(goal_state)
        first_frame = picture(s0, tid, start)
        if paired:
            # S25b：起点的前一帧是测试轨迹自己在 tick start−1 的画面。frames_with_prev 的下标 f = tick f−1，
            # 所以 (tick start−1, tick start) = 下标 (start, start+1)；start = 0 时前一帧是 t = −1 那一帧
            clip = system.frames_with_prev(tid)[1]
            if clip.shape[0] != systems.TICKS+2 or not np.array_equal(clip[start+1], first_frame):
                raise SystemExit(f"轨迹 {tid}：frames_with_prev 的第 {start+1} 帧和重画的起点画面不一致")
            first_frame = clip[start:start+2]
        result, velocity = {}, {}
        for planner in ("model",) if a.no_baselines else ("model", "oracle", "random"):
            state, t, frame, history = s0, start, None, history0.copy()
            if planner == "random":
                state = simulate(tid, s0, start, rng.uniform(-.5, .5, (a.horizon, 2)), history, render=False)[0]
            else:
                left = a.horizon
                frame_z = encode(first_frame, tid) if planner == "model" else None
                while left > 0:
                    if planner == "model":
                        plan = cem(lambda u: model_cost(frame_z, z_goal, torch.from_numpy(u)), left, rng, a.samples)
                    else:
                        plan = cem(lambda u: oracle_cost(tid, state, t, history, g_oracle, u), left, rng, a.oracle_samples)
                    step = min(a.replan, left)
                    state, frame = simulate(tid, state, t, plan[:step], history)
                    history[t:t+step] = np.clip(plan[:step], -.5, .5)          # 已下达，后面的续算要排队执行
                    t += step; left -= step
                    if planner == "model" and left > 0:
                        frame_z = encode(frame, tid)
            err = float(np.linalg.norm(summary_state(state)-g))
            result[planner] = err
            if has_velocity:
                velocity[planner] = float(np.linalg.norm(velocity_state(state)-velocity_state(goal_state)))
        zero_err = float(np.linalg.norm(zero_final-g))
        if has_velocity:
            velocity["zero"] = float(np.linalg.norm(velocity_state(zero_state)-velocity_state(goal_state)))
        rows.append(dict(trajectory_id=tid, start_tick=start, goal_valid=bool(valid), zero=zero_err, **result,
                         **({"velocity": velocity} if has_velocity else {})))
        shown = "  ".join(f"{k} {val:.3f}" for k, val in result.items())
        print(f"[{condition} {spec.tag}] 回合 {ep+1}/{a.episodes}：{shown}  zero {zero_err:.3f}" + ("" if valid else "  （目标无效）") +
              f"  {time.perf_counter()-started:.0f}s", flush=True)

    scored = [r for r in rows if r["goal_valid"]]
    if not scored:
        raise SystemExit(f"{a.episodes} 个回合的目标都没达到门槛（与“不动”差得不够远）：时域 --horizon {a.horizon} 太短？")

    from po_jepa import configuration
    scale = 1. if relative_gap else (48. if spec.system in ("double_well", "multi_particle", "landscape", "push") else
                                     configuration.PX.get(spec.system, 27.))       # S25a：二阶场景每单位像素数
    def stats(name):
        e = np.array([r[name] for r in scored]); z = np.array([r["zero"] for r in scored])
        ev = np.array([r["velocity"][name] for r in scored]) if has_velocity else None
        ok = success(e, ev, z, a.success)
        out = dict(success_rate=float(ok.mean()), mean_error=float(e.mean()),
                   mean_error_px=None if relative_gap else float(e.mean()*scale), relative_to_zero=float((e/np.maximum(z, 1e-9)).mean()))
        if has_velocity:           # S25b5：只看位置的旧判据、速度误差（世界单位/秒；乘 PX 是像素/秒，wave 是场的 L2/秒）
            out.update(position_only_success_rate=float(success(e, None, z, a.success).mean()),
                       mean_velocity_error=float(ev.mean()),
                       mean_velocity_error_px_per_s=None if relative_gap else float(ev.mean()*scale))
        return out
    summary_name = {"advection_diffusion": "16×16 平均浓度场", "gray_scott": "U、V 的 16×16 池化场（512 维）",
                    "push": "方块位姿 (b_x, b_y, size/2·θ)", **configuration.SUMMARY_NAME}.get(spec.system, "受控小球位置")
    report = dict(kind="planning", job=str(job_dir), condition=condition, train_dataset=base.tag, dataset=spec.tag,
                  seed=job["seed"], horizon_ticks=a.horizon, replan_ticks=a.replan, state_summary=summary_name,
                  cem=dict(samples=a.samples, oracle_samples=a.oracle_samples, iterations=a.iterations, elites=a.elites),
                  success_rule=(f"max(位置误差, {VELOCITY_SECONDS:g} s × 速度误差) ≤ {a.success} × 不动时的位置误差（S25b5，并入速度）"
                                if has_velocity else f"误差 ≤ {a.success} × 不动时的误差"),
                  model=stats("model"), oracle=None if a.no_baselines else stats("oracle"),
                  random=None if a.no_baselines else stats("random"),
                  zero=dict(mean_error=float(np.mean([r["zero"] for r in scored])),
                            **({"mean_velocity_error": float(np.mean([r["velocity"]["zero"] for r in scored]))} if has_velocity else {})),
                  episodes=rows,
                  **({"success_metric": dict(version="S25b5", velocity_seconds=VELOCITY_SECONDS,
                                             oracle_cost="√(位置误差² + τ²·速度误差²)",
                                             note="二阶场景并入速度的新口径，与 S25b5 之前的 success_rate、oracle 结果不可比；"
                                                  "position_only_success_rate 是只看位置的旧判据")} if has_velocity else {}),
                  goals=dict(valid=len(scored), invalid=len(rows)-len(scored),
                             rule="与“不动”的差 ≥ 0.05 × 目标范数（场）或 ≥ 0.15（其他）；20 次重抽都不够的回合不计分"
                                  + (f"；本场景门槛 {GOAL_GAP[spec.system]}" if spec.system in GOAL_GAP else "")),
                  encoder="fake" if a.fake_encoder else "vjepa2-vitg", scientific_conclusions_verified=False,
                  **({"tubelet": variants.tubelet_label(spec.system, spec.knobs)} if spec.system in variants.SECOND_ORDER else {}),
                  **({"tubelet_prev_frame": "1 tick（0.25 s）前：起点取测试轨迹的上一帧，目标取目标动作序列上一个 tick 的状态，"
                                            "重规划取实际执行轨迹上一个 tick 的状态"} if paired else {}))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("condition", "dataset", "model", "oracle", "random", "zero")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

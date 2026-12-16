"""EXAMANS：物理考卷的模型答卷（Stage 1 任务表的 EXAM-ANSWER 步骤；只评测，不训练、不用编码器、不判分）。

考卷规格书：项目文件夹 unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §2（答卷）、§4.3 与 §11.4（Q-cf）、§11.8（跨网格、
换步长）、§12.5（分项主表的主读数）。窗口级格式由 PEXAM7（docs/segments/PEXAM7.md，判分输入）读；误差、参照、判档都在那边算，
这里只交“读卷器读模型预测特征”的读数。

记号：一个登记窗口 w =（测试轨迹 i，起点 tick s）；时长 T ∈ TIMES = (1, 2, 4, 8) tick；z_s 是正式缓存里第 s 帧的特征（16×16 个 token），
u 是这条轨迹从 s 起的下达动作，u′ 是 donor 轨迹（datasets.donor_id(i)，同起点、同时长）的下达动作，z*_{s+T} 是真实未来特征。
模型 Φ 的一次完整调用写作 Φ_T(z; u) = model(z, u₁⊕u₂, T, 网格)，u₁、u₂ 是 u 在 T/2 处切开的两段再接上
（split_action_segments / concatenate_action_segments；和整帧主分数 future_jepa_distance 的 direct、d4.direct_prediction 逐位相同）。

每个窗口、每个 T 的预测（predictions）：

| 名字 | 公式 | 规格 |
|---|---|---|
| fine[0]、fine[1] | Φ_T(z_s; u)、Φ_T(z_s; u′)：同一个起点、同一种调用，只有动作数值不同 | §12.5 物理准确性（Q-main 用 [0]）、因果响应（Q-cf 用 [1] − [0]） |
| coarse[0]、coarse[1] | Φ_T(R z_s; u)、Φ_T(R z_s; u′) 在 8×8 上：R 是 2×2 块平均（evaluation.spatial_view），带 dg 的模型照 evaluation.coarse_kwargs 带块内一阶矩 | §11.8 粗网格 8×8（空间泛化用 [0]；[1] 只作描述） |
| stepwise | 每步 1 tick 连推 T 次（evaluation.unit_rollout：下一步从上一步的原始预测出发，只看自己那 1 tick 的动作），动作 u，16×16；T = 1 时就是 fine[0]，不另算 | §11.8 分步（时间泛化） |

读卷器 R_q（线性，考卷验卷拟合，权重文件 npz：w [d, o]、mx [d]、my [o]）：R_q(z) = (LN(z) 展平 − mx)·w + my，LN 是逐 token 无仿射
LayerNorm（eps = state_readout.LN_EPS）。细网格读卷器吃 256 个 token，粗网格读卷器吃 64 个 token（验卷时是真实 16×16 特征 2×2 块平均后
逐 token LN；这里模型在 8×8 上的预测已经是 64 个 token，直接逐 token LN）。和验卷脚本 pexam2_validate.Linear、pexam3_validate.Linear 同一条公式。

没做的读数：原生 12×12（验卷里还没有原生网格的读卷器）、零动作 Q-free 和长时程 T ∈ {16, 32}（规格 §11.8、§12.5：验卷过了才加入）。
"""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from . import comparison, evaluation, state_readout

SCHEMA = "po_jepa.exam_answer.v1"
TIMES = (1, 2, 4, 8)                 # 规格 §2 的主读数时长（= physics_exam.TIMES = evaluation.TRAIN_TIMES）
GRID_SIDE = {"fine": 16, "coarse": 8}
TABLES = {None: "ID", "train": "ID", "combo": "combo", "extrap": "extrap"}     # 测试数据集的 prand 模式 → 表（规格 §13.2）
# Stage 1 的臂（任务表 tools/make_stage1_jobs.py 的 ARMS，docs/segments/STAGE1.md）：臂 → (条件, 结果根的类别)。
# 根的类别从任务目录的变体读：带 multires_jepa 是 mr（A5），空间结构带 dg 是 dg（A7），其余是 method。
ARMS = {"A1": ("po_jepa_full", "method"), "A2": ("po_jepa_no_consistency", "method"), "A3": ("matched_transformer", "method"),
        "A4": ("transformer_consistency", "method"), "A5": ("matched_transformer", "mr"), "A6": ("jepa_wm_small", "method"),
        "A7": ("po_jepa_full", "dg")}


# 交卷这一步用到的评测侧源码（相对 po-jepa-full）：交卷脚本、本模块，以及出预测、读窗口、载入模型时直接调用的 po_jepa 评测模块。
# 它们的 sha256 写进答卷的 evaluation_source_sha256（预登记补注七第 30 条 (c)：一个判定用到的答卷必须出自同一版评测代码）。
# 模型、损失、数据集等训练侧源码不在这里：那些由预登记的 delivery_manifest_sha256 / consumer_sha256 管。
EVALUATION_SOURCES = ("tools/exam_answer.py", "src/po_jepa/runtime/exam_answer.py", "src/po_jepa/runtime/evaluation.py",
                      "src/po_jepa/runtime/comparison.py", "src/po_jepa/runtime/state_readout.py", "src/po_jepa/runtime/v7jobs.py",
                      "src/po_jepa/runtime/data.py", "src/po_jepa/runtime/cache.py", "src/po_jepa/datasets.py")


def evaluation_sources(root) -> dict:
    return {name: file_sha(Path(root)/name) for name in EVALUATION_SOURCES}


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def root_kind(variant: dict) -> str:
    """任务目录的变体 → 结果根的类别（mr / dg / method）。"""
    if variant.get("multires_jepa", "0") != "0":
        return "mr"
    return "dg" if comparison.check.space_moments(variant.get("space_structure", "off")) else "method"


def check_arm(arm: str, condition: str, variant: dict) -> None:
    """臂的名字要和任务目录的条件、结果根对得上：答卷文件按臂命名，写错臂就是把一条运行的结果记到另一条臂头上。"""
    if arm not in ARMS:
        raise ValueError(f"--arm 必须是 {tuple(ARMS)} 之一")
    expected = ARMS[arm]
    got = (condition, root_kind(variant))
    if got != expected:
        raise ValueError(f"{arm} 应当是条件 {expected[0]}、根 {expected[1]}，任务目录是条件 {got[0]}、根 {got[1]}")


def table_of(train_spec, test_spec) -> str:
    """测试数据集属于哪张表：训练数据集的测试段是 ID；只把 prand 换成 combo / extrap 的是留出参数表（规格 §13.2）。"""
    if test_spec == train_spec:
        if train_spec.knobs.prand not in (None, "train"):
            raise ValueError(f"训练数据集 {train_spec.tag} 的 prand 不是 train")
        return "ID"
    if train_spec.knobs.prand != "train" or test_spec.knobs.prand not in ("combo", "extrap"):
        raise ValueError("留出参数表只能是 prand=train 上训练、prand=combo 或 prand=extrap 上测试")
    if replace(test_spec.knobs, prand="train") != train_spec.knobs or (test_spec.system, test_spec.count) != (train_spec.system, train_spec.count):
        raise ValueError("测试数据集和训练数据集只能差 prand 这一个调节项")
    return TABLES[test_spec.knobs.prand]


class Reader:
    """R(z) = (LN(z) 展平 − mx)·w + my（文件头）。grid：fine（256 个 token）或 coarse（64 个 token）。"""

    def __init__(self, path, grid: str):
        if grid not in GRID_SIDE:
            raise ValueError(f"读卷器的网格必须是 {tuple(GRID_SIDE)} 之一")
        self.path, self.grid, self.tokens = Path(path), grid, GRID_SIDE[grid]**2
        with np.load(self.path) as d:
            missing = {"w", "mx", "my"}-set(d.files)
            if missing:
                raise ValueError(f"{self.path} 不是线性读卷器（缺 {sorted(missing)}）")
            w, mx, my = d["w"], d["mx"], np.asarray(d["my"], dtype=np.float64)
        if w.ndim != 2 or mx.shape != (w.shape[0],) or my.shape != (w.shape[1],) or w.shape[0] % self.tokens:
            raise ValueError(f"{self.path}：w {w.shape}、mx {mx.shape}、my {my.shape} 的形状不是 {grid} 网格的线性读卷器")
        if not (np.isfinite(w).all() and np.isfinite(mx).all() and np.isfinite(my).all()):
            raise ValueError(f"{self.path} 有非有限数")
        self.w, self.mx, self.my = torch.from_numpy(w).double(), torch.from_numpy(mx).double(), my
        self.outputs = int(w.shape[1])
        self.sha256 = file_sha(self.path)

    def check_width(self, width: int) -> None:
        """权重的输入维数必须是 token 数 × 特征宽度（拿粗网格的权重当细网格读卷器、或别的编码器的权重时在这里拒绝）。"""
        if self.tokens*int(width) != self.w.shape[0]:
            raise ValueError(f"{self.path.name} 读 {self.tokens} 个 token、共 {self.w.shape[0]} 维，特征是 {self.tokens} × {int(width)} 维")

    @torch.no_grad()
    def __call__(self, z) -> np.ndarray:
        """z [n, token 数, E]（任意精度、任意设备）→ 读数 [n, o] float64。"""
        z = torch.as_tensor(z).detach().float().cpu()
        if z.ndim != 3 or z.shape[1] != self.tokens:
            raise ValueError(f"{self.path.name} 读 {self.tokens} 个 token，收到 {tuple(z.shape)}")
        self.check_width(z.shape[2])
        x = F.layer_norm(z, (z.shape[-1],), eps=state_readout.LN_EPS).reshape(z.shape[0], -1).double()
        out = ((x-self.mx)@self.w).numpy()+self.my
        if not np.isfinite(out).all():
            raise ValueError("exam reader produced nonfinite values")
        return out


def exam_coarsen(z: torch.Tensor) -> torch.Tensor:
    """验卷脚本的粗化（pexam2_validate.feats 的 coarse8、pexam3_validate.grid_tokens 的 coarse）：[n, 256, E] 原始特征按行优先的
    16×16 排列做 2×2 块平均 → [n, 64, E]。只用来核 evaluation.spatial_view 给模型的粗起点和它是同一个 R。"""
    n, t, e = z.shape
    g = int(round(t**.5))
    if g*g != t or g % 2:
        raise ValueError("exam coarsening needs an even square grid")
    return z.reshape(n, g//2, 2, g//2, 2, e).mean((2, 4)).reshape(n, -1, e)


def check_windows(wins, spec) -> np.ndarray:
    """验卷答卷的窗口表 [W, 2]（轨迹号，起点 tick）→ int64 数组；每行都必须是这个数据集登记的测试窗口，不能重复。"""
    wins = np.asarray(wins)
    if wins.ndim != 2 or wins.shape[1] != 2 or not len(wins) or not np.issubdtype(wins.dtype, np.integer):
        raise ValueError("wins 必须是非空的整数数组 [W, 2]（轨迹号，起点 tick）")
    wins = wins.astype(np.int64)
    if len({tuple(r) for r in wins.tolist()}) != len(wins):
        raise ValueError("wins 里有重复的窗口")
    test = spec.split_range("test")
    for tid, s in wins.tolist():
        if tid not in test or s not in comparison.data.datasets.test_start_ticks(tid, spec):
            raise ValueError(f"窗口（轨迹 {tid}，起点 {s}）不是 {spec.tag} 登记的测试窗口")
    return wins


def registered_windows(spec) -> np.ndarray:
    """这个数据集测试段登记的全部窗口 [W, 2]（轨迹号，起点 tick），按轨迹号、起点升序：测试段每条轨迹 × datasets.test_start_ticks。
    Stage 1 的模型答卷出在全部窗口上（预登记 §7 补注四第 25 条，Jerry 2026-12-16：胜负比较和时长趋势用测试段全部轨迹，
    及格线和准入用验卷答卷里的那些窗口）。"""
    ds = comparison.data.datasets
    return np.array([(tid, s) for tid in spec.split_range("test") for s in sorted(ds.test_start_ticks(tid, spec))], dtype=np.int64)


def rows_of(sub, wins) -> np.ndarray:
    """sub 的每一行在 wins 里的行号 [len(sub)]；有一行不在就报错。"""
    index = {tuple(r): i for i, r in enumerate(np.asarray(wins).tolist())}
    try:
        return np.array([index[tuple(r)] for r in np.asarray(sub).tolist()], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"窗口 {error.args[0]} 不在答卷的窗口表里")


def check_answers_binding(answers, wins, spec) -> dict:
    """验卷答卷文件里能核的身份（有这个键才核，验卷脚本两条链的键不完全一样）：
    donors [W] = datasets.donor_id；prand = 测试数据集的 prand 模式；win_params [W, K] = 每个窗口这条轨迹自己的参数
    （variants.trajectory_params，逐位相同：证明这份验卷答卷是在同一个逐轨迹参数数据集上出的）。→ 核过的键。"""
    from po_jepa import variants
    ds = comparison.data.datasets
    checked = {}
    if "donors" in answers:
        if [int(x) for x in answers["donors"]] != [ds.donor_id(int(t), spec) for t, _ in wins]:
            raise ValueError("验卷答卷的 donors 和 datasets.donor_id 不一致")
        checked["donors"] = True
    if "prand" in answers:
        if str(answers["prand"]) != (spec.knobs.prand or ""):
            raise ValueError(f"验卷答卷是 prand={str(answers['prand'])!r} 的，测试数据集是 {spec.tag}")
        checked["prand"] = True
    if "win_params" in answers and "win_param_names" in answers and len(answers["win_param_names"]):
        names = [str(n) for n in answers["win_param_names"]]
        mine = np.array([[variants.trajectory_params(spec.system, spec.knobs, int(t))[n] for n in names] for t, _ in wins], dtype=np.float64)
        if mine.shape != np.asarray(answers["win_params"]).shape or not np.array_equal(mine, np.asarray(answers["win_params"], dtype=np.float64)):
            raise ValueError("验卷答卷的逐轨迹参数 win_params 和测试数据集的不一致")
        checked["win_params"] = names
    return checked


def _phi(model, start, controls, duration, grid, extra):
    """Φ_T(start; controls)：动作在 T/2 处切开再接上的一次完整调用（文件头；d4.direct_prediction 的写法）。"""
    tau = duration*.5
    pair = comparison.split_action_segments(controls, tau=tau, sigma=tau)
    return model(start, comparison.concatenate_action_segments(pair.first, pair.second), duration, grid, **extra)


@torch.no_grad()
def predictions(model, window, donor) -> dict:
    """一个登记窗口、一个时长的全部预测（文件头的表）。window、donor：evaluation.load_test_window 读出、调用者已核
    evaluation._aligned_pair 的 recipient 和 donor 窗口；donor 只取它的动作，不用它的起点和标签。
    → dict(fine=[2, 256, E], coarse=[2, 64, E], stepwise=[1, 256, E] 或 None（T = 1），coarse_start=[1, 64, E]，coarse_target=[1, 64, E])。"""
    raw, grid, duration = window.inputs.raw_z, window.inputs.grid, window.inputs.duration
    both = (window.inputs.controls, donor.inputs.controls)
    fine = torch.cat([_phi(model, raw, c, duration, grid, {}) for c in both])
    coarse_start, coarse_target, coarse_grid = evaluation.spatial_view(window, GRID_SIDE["coarse"])
    extra = evaluation.coarse_kwargs(model, window, GRID_SIDE["coarse"])
    coarse = torch.cat([_phi(model, coarse_start, c, duration, coarse_grid, extra) for c in both])
    stepwise = None if float(duration[0]) == 1. else evaluation.unit_rollout(model, raw, window.inputs.controls, duration, grid)
    out = dict(fine=fine, coarse=coarse, stepwise=stepwise, coarse_start=coarse_start, coarse_target=coarse_target)
    for name, x in out.items():
        if x is not None and not torch.isfinite(x).all():
            raise ValueError(f"模型在轨迹 {window.inputs.trajectory_id} 的 {name} 预测里出了非有限数：发散的运行不交答卷")
    return out


def answer(model, features, wins, readers, device) -> dict:
    """全部窗口 × TIMES 的读数。features：测试数据集的正式缓存（当前数据集 = 测试数据集）；wins：check_windows 核过的 [W, 2]；
    readers：{(网格, 量): Reader}，至少有一个细网格读卷器。模型的参数、梯度、缓冲区不许被改。→ 要存进 npz 的数组：
      "<网格>|<量>.pred"  [W, 2, NT, o]  轴 1：0 = 原动作 u，1 = donor 动作 u′
      "<网格>|<量>.real"  [W, NT, o]     同一个读卷器读正式缓存的真实未来特征（粗网格：R z*）
      "<网格>|<量>.start" [W, o]         读起点 z_s（粗网格：R z_s）
      "stepwise|<量>.pred" [W, NT, o]    细网格读卷器读分步预测；T = 1 列 = fine 的 [:, 0, 0]
      donors [W]、identical_controls [W, NT]（两段动作在 [s, s+T) 内完全相同）"""
    ds = comparison.data.datasets
    if not readers or any(g not in GRID_SIDE for g, _ in readers) or not any(g == "fine" for g, _ in readers):
        raise ValueError("readers 的键是 (fine|coarse, 量)，至少要有一个细网格读卷器")
    W, NT = len(wins), len(TIMES)
    out = {}
    for (g, q), r in readers.items():
        out[f"{g}|{q}.pred"] = np.zeros((W, 2, NT, r.outputs))
        out[f"{g}|{q}.real"] = np.zeros((W, NT, r.outputs))
        out[f"{g}|{q}.start"] = np.zeros((W, r.outputs))
        if g == "fine":
            out[f"stepwise|{q}.pred"] = np.zeros((W, NT, r.outputs))
    donors = np.zeros(W, dtype=np.int64)
    identical = np.zeros((W, NT), dtype=bool)
    modes = {m: m.training for m in model.modules()}
    identity = evaluation._state_identity(model)
    try:
        model.eval()
        for w, (tid, s) in enumerate(wins.tolist()):
            donors[w] = ds.donor_id(tid)
            for ti, t in enumerate(TIMES):
                query = evaluation.EvaluationQuery(tid, s, float(t), 16, "point")
                window = evaluation.load_test_window(features, query, device)
                donor = evaluation.load_test_window(features, replace(query, trajectory_id=int(donors[w])), device)
                evaluation._aligned_pair(window, donor, query)
                for r in readers.values():                          # 在第一次前向之前拒绝维数对不上的读卷器
                    r.check_width(window.inputs.raw_z.shape[-1])
                identical[w, ti] = evaluation.identical_controls(window.inputs.controls, donor.inputs.controls, window.inputs.duration)
                p = predictions(model, window, donor)
                raw, target = window.inputs.raw_z, window.target.raw_z
                if not torch.allclose(p["coarse_start"].cpu(), exam_coarsen(raw.cpu()), rtol=0, atol=1e-6):
                    raise RuntimeError("evaluation.spatial_view 的粗起点不是验卷的 2×2 块平均：粗网格读卷器读不了这个网格")
                tokens = {"fine": torch.cat([p["fine"], target]+([] if p["stepwise"] is None else [p["stepwise"]])+([raw] if ti == 0 else [])),
                          "coarse": torch.cat([p["coarse"], p["coarse_target"]]+([p["coarse_start"]] if ti == 0 else []))}
                for (g, q), r in readers.items():
                    y = r(tokens[g])
                    out[f"{g}|{q}.pred"][w, :, ti] = y[:2]
                    out[f"{g}|{q}.real"][w, ti] = y[2]
                    if g == "fine":
                        out[f"stepwise|{q}.pred"][w, ti] = y[0] if p["stepwise"] is None else y[3]
                    if ti == 0:
                        out[f"{g}|{q}.start"][w] = y[-1]
    finally:
        for module, flag in modes.items():
            module.training = flag
    if evaluation._state_identity(model) != identity:
        raise RuntimeError("exam answer changed parameters, gradients or buffers")
    out.update(donors=donors, identical_controls=identical)
    return out


def definitions() -> dict:
    return dict(
        windows="wins: (trajectory, start tick), T in TIMES ticks; --windows all (default) = every registered test window of the test dataset "
                "(test trajectories x datasets.test_start_ticks), --windows answers = the rows of the exam validation answers' wins; "
                "answers_rows[k] = row of wins holding the k-th window of the validation answers",
        fine="reader(Phi_T(z_s; u)) [:, 0] and reader(Phi_T(z_s; u')) [:, 1]; Phi_T = model(z, u split at T/2 and re-joined, T, 16x16) "
             "(d4.direct_prediction); u' = commanded actions of datasets.donor_id, same start and duration",
        coarse="the same two calls on the 8x8 grid from R z_s (2x2 block mean, evaluation.spatial_view; coarse_kwargs for dg models)",
        stepwise="reader(evaluation.unit_rollout: T one-tick calls from the raw previous prediction, actions u, 16x16); T = 1 = fine [:, 0]",
        real="the same reader on the formal cache's real future features (coarse: R z*)",
        start="the same reader on the start features (coarse: R z_s)",
        reader="R(z) = (LN_token(z) flattened - mx) @ w + my, LN without affine, eps = state_readout.LN_EPS",
        not_included="native 12x12, Q-free, T in {16, 32} (no validated readers / not validated yet)")


def resolve_classical(exam_dir, readers_dir=None) -> tuple:
    """经典场景验卷的工作目录布局（tools/physics_exam_classical/run_local.py）→ (验卷答卷路径, {(网格, 量): 读卷器路径})。
    exam_dir：这一档的目录 <work>/<场景>[-prand-<模式>]/<编码器>；readers_dir：读卷器所在的目录（prand 时是 -prand-train 那一档，
    规格 §13.2；默认同 exam_dir）。主读卷器取 readers_dir/report/reader_choice.json 的 main（V8 没过时是 nz 那个），粗网格是
    coarse8_linear<n>；有 <名>_vel.npz 的量名是 pos、vel，没有的是 y。答卷是 answers/<main>_from_<main>[_reduced]_n<条数>.npz，
    必须恰好一个。"""
    exam_dir = Path(exam_dir)
    readers_dir = exam_dir if readers_dir is None else Path(readers_dir)
    choice = json.loads((readers_dir/"report"/"reader_choice.json").read_text(encoding="utf-8"))
    main, n = choice["main"], int(choice["n"])
    probes = readers_dir/"probes"
    readers = {}
    for grid, name in (("fine", main), ("coarse", f"coarse8_linear{n}")):
        pos, vel = probes/f"{name}.npz", probes/f"{name}_vel.npz"
        if not pos.exists():
            raise ValueError(f"没有读卷器 {pos}")
        if vel.exists():
            readers[grid, "pos"], readers[grid, "vel"] = pos, vel
        else:
            readers[grid, "y"] = pos
    pattern = re.compile(rf"{re.escape(main)}_from_{re.escape(main)}(_reduced)?_n\d+\.npz")
    found = sorted(f for f in (exam_dir/"answers").glob("*.npz") if pattern.fullmatch(f.name))
    if len(found) != 1:
        raise ValueError(f"{exam_dir/'answers'} 里主读卷器 {main} 的验卷答卷要恰好一个，找到 {[f.name for f in found]}（用 --answers 指定）")
    return found[0], readers

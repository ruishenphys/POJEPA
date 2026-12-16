"""PEXAM7：把窗口级的考卷答卷落成 Stage 1 判分工具（PEXAM6，tools/physics_exam_dwad/pexam6_judge.py）的输入。只评测，纯数值，不导入 torch。

依据：考卷规格 unified-plan/physics-exam/2026-12-15_physics-exam-spec.md §12（三档及格线、过档检验、分项主表）；预登记
unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md v1.1 §8.0、§8.3、§8.5 和 §7“v1.1 补注二”第 1、12 条。

两批窗口（预登记 v1.2 §9，Jerry 2026-12-16 16:34 UTC 定）：**定律子集**（测试段编号最小的 30 条轨迹，验卷的全部参照答卷只在这里有）
和**全集**（测试段全部 200 条，只有真定律的参照）。θ_k、准入、过档和逐运行的绝对结论（下面第 2 项）只在定律子集上算；逐轨迹误差和、
相对比较的参照、幅度箱、分层、计数表（第 1、3、4、5 项）在全集上出，格子取定律子集判为中档准入的（§9.2）。全集上的 e* 不和 θ_k 比。
两份场景文件各是一个 ScenePack：定律子集那份带方向定律和 θ_k；全集那份只有感知底、“不动”、运动幅度和真值，准入抄定律子集的。

输入（每张表、每个场景）：
- 场景文件 ScenePack（与模型无关，从验卷答卷、dphys 重放和分档报告导出）：登记窗口；每个参照读数 (读数, 量) 的感知底误差、
  “不动 / 不看动作”误差、16 方向定律的误差和物理后果 d、运动幅度 m、三档准入、验卷报告的 θ_k；真值；两段动作第一次不同的 tick。
- 模型答卷 ModelAnswers（每条运行一份）：主读卷器读模型预测特征的输出 pred。窗口误差在这里算，和验卷同一条公式（规格 §4.1、§4.3）：
  Q-main e_w = ‖R(ẑ(u)) − y(u)‖；Q-cf e_w = ‖(R(ẑ(u′)) − R(ẑ(u))) − (y(u′) − y(u))‖。

输出：
1. 每条轨迹的误差和、窗口数（reference.npz、<臂>_seed<种子>.npz 的格子）；admitted.json（中档准入的格子）。
2. absolute：每条运行（含替补种子）、每个维度、三档的过档原料和结论（规格 §12.5）。一格过第 k 档 ⇔ e* − θ_k 的单侧 95% 上界 ≤ 0，
   θ_k 在每次重采样里和 e* 一起重算；一项的 p = 该档准入格子 p 的最大值；Holm 的族见 absolute_table（补注三第 17–19 条）。
   重采样 = PEXAM4 验卷的写法（按轨迹整群，default_rng(20261215).integers，2000 次），不是预登记 §2.2 的相对比较子流。
3. 幅度箱（预登记 §8.3）：细网格 Q-cf 每个量、每个准入时长，按运动幅度 m_w = ‖y_w(u′) − y_w(u)‖ 的八分位分 8 箱的逐轨迹误差和。
   时长集合 = 每个量都中档准入的 T；箱边界每个量在这些时长的全部登记窗口上定一次；各层沿用 all 的边界。
   层：all；from_start（两段动作从窗口起点就不同的窗口，只在不全是这种窗口时出）；nat1/nat2/nat3（自然运动幅度
   ‖y_w(u) − y_s‖ 的三分位：每个量把用到的时长的全部登记窗口合在一起定一次边界，预登记 §7 补注四第 22 条）。
4. 分层诊断第 (1) 项：两段动作第一次不同的时刻在各时长上的分布。
5. 与模型无关的计数表（补注四第 24 条）：层 × 八分位箱 × 时长的窗口数和不同轨迹数，各时长上 m_w 和自然运动幅度的分位数，主分析的支撑箱。
"""
from __future__ import annotations

import math

import numpy as np

from . import physics_exam_tiers as pt
from .physics_exam_relative import FINE_CF, FORMAL_SEEDS, MIN_BINS, MIN_RANGE, MIN_T, MIN_WINDOWS

SEED = 20261215            # 规格 §12.2
DRAWS = 2000
BINS = 8                   # 预登记 §8.3：八分位
ZERO_ATOL = 1e-9           # 归一化分母 ≤ 0 的格子上“两个平均相同”的绝对容差（同仿真器真值的容差）
TIER_NAMES = tuple(k for k, _ in pt.TIERS)                     # light, medium, heavy
MEDIUM = TIER_NAMES.index(pt.MAIN_TIER)
# 规格 §12.5：维度 → (模型读数, 参照读数（感知底、不动、θ_k、准入用它的）, 最小 T)
DIMENSION_READOUTS = {
    "accuracy": (("fine_main", "fine_main", 1),),
    "causal": ((FINE_CF, FINE_CF, 1),),
    "temporal": (("stepwise", "fine_main", 2),),
    "spatial": (("coarse_main", "coarse_main", 1), ("native12_main", "native12_main", 1)),
}
# 模型读数 → (答卷里的网格, 读数类型)
MODEL_READOUTS = {"fine_main": ("fine", "main"), FINE_CF: ("fine", "cf"), "coarse_main": ("coarse", "main"),
                  "native12_main": ("native12", "main"), "stepwise": ("stepwise", "step")}


def cell_name(dim, readout, T, q):
    return f"{dim}|{readout}|{int(T)}|{q}"


# —— 窗口误差（规格 §4.1、§4.3；和 tools/physics_exam_dwad/pexam3_score.Answers 同一条公式）——

def window_errors(pred, truth, kind):
    """pred：模型读数。kind="main"、"cf"：pred [W, 2, NT, y]（轴 1：0 = u，1 = u′）；kind="step"：pred [W, NT, y]（动作 u）。
    truth [W, 2, NT, y] → e [W, NT]。"""
    pred = np.asarray(pred, np.float64); truth = np.asarray(truth, np.float64)
    if kind == "step":
        if pred.shape != truth[:, 0].shape:
            raise ValueError(f"stepwise pred {pred.shape} != truth {truth[:, 0].shape}")
        return np.linalg.norm(pred-truth[:, 0], axis=-1)
    if pred.shape != truth.shape:
        raise ValueError(f"pred {pred.shape} != truth {truth.shape}")
    if kind == "main":
        return np.linalg.norm(pred[:, 0]-truth[:, 0], axis=-1)
    if kind == "cf":
        return np.linalg.norm((pred[:, 1]-pred[:, 0])-(truth[:, 1]-truth[:, 0]), axis=-1)
    raise ValueError(kind)


# —— 数据 ——

class ScenePack:
    """一个场景在一张表上与模型无关的窗口级数据。
    wins [W, 2]（轨迹号，起点 tick）；times [NT]；doses [P]（升序）；
    ref[(读数, 量)] = dict(floor [W, NT], static [W, NT], dir [J, P, W, NT], d [J, P, W, NT], m [W, NT],
                          adm [NT, 3] bool（轻、中、重）, theta [NT, 3]（验卷报告的 θ_k，无定义为 nan）,
                          可选 theta_ci [NT, 3, 2]（验卷报告里 θ_k 重采样的 2.5、97.5 分位）)；
    truth[量] [W, 2, NT, y]；first_diff [W]（u′ 和 u 第一次不同的 tick，相对窗口起点；< 0 = 最长时长内没有不同）；
    meta：原样抄进输出说明的字符串（答卷和读卷器的 sha256 等）。"""

    def __init__(self, wins, times, doses, ref, truth, first_diff=None, meta=None, donors=None, params=None):
        """全集的场景文件没有错误定律：每个参照读数都不带 dir、d、theta（doses 给空），self.laws = False，只能出逐轨迹和、幅度箱。
        donors [W]（动作反事实对的 donor 轨迹号）、params (参数名, [W, P] 每个窗口这条轨迹的参数)：可选，重合窗口核对和代表性表用。"""
        self.wins = np.asarray(wins, np.int64)
        self.times = [int(t) for t in times]
        self.doses = [float(p) for p in doses]
        self.ref, self.truth, self.meta = ref, truth, dict(meta or {})
        self.first_diff = None if first_diff is None else np.asarray(first_diff, np.int64)
        W, NT = len(self.wins), len(self.times)
        if self.wins.ndim != 2 or self.wins.shape[1] != 2 or len(np.unique(self.wins, axis=0)) != W or W == 0:
            raise ValueError("wins 要是 [W, 2] 且没有重复的窗口")
        has = {all(n in r for n in ("dir", "d", "theta")) for r in ref.values()}
        if len(has) != 1 or any(("dir" in r) != ("theta" in r) or ("dir" in r) != ("d" in r) for r in ref.values()):
            raise ValueError("各参照读数要么都带方向定律（dir、d、theta），要么都不带")
        self.laws = has.pop()
        if sorted(self.doses) != self.doses or len(set(self.doses)) != len(self.doses) or (self.laws and not self.doses) or (self.doses and self.doses[0] <= 0):
            raise ValueError("doses 要是升序的正数")
        self.donors = None if donors is None else np.asarray(donors, np.int64)
        self.params = None if params is None else (tuple(str(x) for x in params[0]), np.asarray(params[1], np.float64))
        if sorted(set(self.times)) != self.times:
            raise ValueError("times 要升序且不重复")
        for k, r in ref.items():
            want = dict(floor=(W, NT), static=(W, NT), m=(W, NT), adm=(NT, len(TIER_NAMES)))
            if self.laws:
                J = np.asarray(r["dir"]).shape[0]
                want.update(dir=(J, len(self.doses), W, NT), d=(J, len(self.doses), W, NT), theta=(NT, len(TIER_NAMES)))
            for n, shp in want.items():
                a = np.asarray(r[n])
                if a.shape != shp:
                    raise ValueError(f"{k}.{n}：形状 {a.shape}，要 {shp}")
                if n not in ("adm", "theta") and not np.isfinite(a).all():
                    raise ValueError(f"{k}.{n} 有无效值")
            adm = np.asarray(r["adm"])
            if adm.dtype != bool and not (np.isfinite(adm.astype(np.float64)).all() and np.isin(adm, (0, 1)).all()):
                raise ValueError(f"{k}.adm 要是布尔值（或 0/1），不能有 NaN")
            r["adm"] = adm.astype(bool)
            if "theta_ci" in r and np.asarray(r["theta_ci"]).shape != (NT, len(TIER_NAMES), 2):
                raise ValueError(f"{k}.theta_ci：形状 {np.asarray(r['theta_ci']).shape}，要 {(NT, len(TIER_NAMES), 2)}")
        for q, t in truth.items():
            t = np.asarray(t)
            if t.ndim != 4 or t.shape[:3] != (W, 2, NT) or not np.isfinite(t).all():
                raise ValueError(f"truth|{q}：形状 {t.shape}，要 [W, 2, NT, y] 且有限")
        if self.first_diff is not None and self.first_diff.shape != (W,):
            raise ValueError("first_diff 要是 [W]")
        if self.donors is not None and self.donors.shape != (W,):
            raise ValueError("donors 要是 [W]")
        if self.params is not None and (self.params[1].ndim != 2 or self.params[1].shape != (W, len(self.params[0]))):
            raise ValueError("params 要是 (参数名, [W, P])")
        self.ids, self.inv = np.unique(self.wins[:, 0], return_inverse=True)       # 轨迹编号升序

    @property
    def n(self):
        return len(self.ids)

    def tsum(self, x):
        """x [W, ...] → 每条轨迹的窗口和 [n, ...]。"""
        x = np.asarray(x, np.float64)
        out = np.zeros((self.n,)+x.shape[1:])
        np.add.at(out, self.inv, x)
        return out

    def quantities(self, readout):
        return sorted(q for (ro, q) in self.ref if ro == readout)

    def cells(self):
        """[(维度, 模型读数, 参照读数, t 下标, T, 量)]：参照里有的全部格子（规格 §12.5 的分组）。"""
        out = []
        for dim, readouts in DIMENSION_READOUTS.items():
            for mro, rro, tmin in readouts:
                for q in self.quantities(rro):
                    out += [(dim, mro, rro, t, T, q) for t, T in enumerate(self.times) if T >= tmin]
        return out

    def admitted(self, tier=MEDIUM):
        return [c for c in self.cells() if self.ref[(c[2], c[5])]["adm"][c[3], tier]]


class ModelAnswers:
    """一条运行的答卷，已经对齐到 pack 的窗口顺序并算成窗口误差：e[(模型读数, 量)] [W, NT]。
    pred {(网格, 量): 读数}：网格 fine / coarse / native12 是 [W, 2, NT, y]（一份同时出 Q-main 和 Q-cf），stepwise 是 [W, NT, y]。"""

    def __init__(self, pack, wins, times, pred, meta=None, real=None, start=None, superset=False):
        """superset=True：答卷的窗口可以比 pack 多（模型对全集作答，pack 是定律子集），只取 pack 里的窗口；pack 的每个窗口都要有。
        real {(网格, 量): [W, NT, y]}、start {(网格, 量): [W, y]}：见下面的特征核对。"""
        wins = np.asarray(wins, np.int64)
        if [int(t) for t in times] != pack.times:
            raise ValueError(f"答卷的 times {list(times)} != 场景文件 {pack.times}")
        if wins.ndim != 2 or wins.shape[1:] != (2,) or (not superset and wins.shape != pack.wins.shape):
            raise ValueError(f"答卷窗口数 {wins.shape} != 场景文件 {pack.wins.shape}")
        pos = {(int(a), int(b)): i for i, (a, b) in enumerate(wins)}
        mine = {(int(a), int(b)) for a, b in pack.wins}
        if len(pos) != len(wins) or not (mine <= set(pos) if superset else mine == set(pos)):
            raise ValueError("答卷的窗口集合和场景文件不同（缺、多或重复）")
        order = np.array([pos[(int(a), int(b))] for a, b in pack.wins])
        self.meta = dict(meta or {})
        self.e = {}
        # 特征核对（预登记 §9.3 末条）：训练机上的特征和验卷用的特征是不是同一把尺子。同一个读卷器读模型所用缓存里的
        # 真实未来特征 real[(网格, 量)] [W, NT, y] 和起点特征 start[(网格, 量)] [W, y]，读数误差 ‖·− y(u)‖ 应当等于场景文件的
        # 感知底、“不动”。real_gap / start_gap[(网格, 量)] = 各时长 |窗口平均误差 − 场景文件的窗口平均| / (s̄ − f̄) 的最大值
        # （s̄ − f̄：这个 Q-main 格子的归一化分母，折成 e* 的差）；容差（§9.3：0.01）由调用方定。分母 ≤ 0 的时长：差不超过 ZERO_ATOL 记 0，否则 inf。
        self.real_gap, self.start_gap = {}, {}
        for name, given, gap in (("real", real, self.real_gap), ("start", start, self.start_gap)):
            for (grid, q), x in (given or {}).items():
                ro = f"{grid}_main"
                if (ro, q) not in pack.ref or q not in pack.truth:
                    raise ValueError(f"{grid}|{q}.{name}：场景文件里没有 {ro}|{q}")
                x = np.asarray(x, np.float64)[order]
                y = pack.truth[q][:, 0]
                if x.shape != (y.shape if name == "real" else (y.shape[0], y.shape[2])) or not np.isfinite(x).all():
                    raise ValueError(f"{grid}|{q}.{name}：形状 {x.shape} 或数值无效")
                r = pack.ref[(ro, q)]
                e = np.linalg.norm((x if name == "real" else x[:, None])-y, axis=-1).mean(0)
                num = np.abs(e-r["floor" if name == "real" else "static"].mean(0)); den = r["static"].mean(0)-r["floor"].mean(0)
                gap[(grid, q)] = float(np.max(np.where(den > 0, num/np.where(den > 0, den, 1.), np.where(num <= ZERO_ATOL, 0., np.inf))))
        for (grid, q), p in pred.items():
            p = np.asarray(p, np.float64)[order]
            if not np.isfinite(p).all():
                raise ValueError(f"{grid}|{q}.pred 有 NaN 或 inf（发散的运行不交答卷，写进 diverged.json）")
            if q not in pack.truth:
                raise ValueError(f"{grid}|{q}.pred：场景文件里没有量 {q} 的真值")
            for mro, (g, kind) in MODEL_READOUTS.items():
                if g == grid:
                    self.e[(mro, q)] = window_errors(p, pack.truth[q], kind)


# —— 重采样（和 tools/physics_exam_dwad/pexam3_score.boots、po_jepa.physics_exam.cluster_indices 同一抽样顺序）——

def cluster_counts(n, draws=DRAWS, seed=SEED):
    """[1 + draws, n]：第 0 行全 1（全测试集），其后每行是一次“有放回抽 n 条轨迹”里各轨迹被抽中的次数。
    轨迹按编号升序；第 r 次抽样 = default_rng(seed) 的第 r 次 integers(0, n, n)，与 boots 逐次相同。"""
    rng = np.random.default_rng(seed)
    rows = [np.ones(n)]+[np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64) for _ in range(draws)]
    return np.stack(rows)


# —— 规格 §12.2、§12.5：一格的 e*、θ_k、过档 ——

def reference_only(sub, wins, ref, truth, first_diff=None, meta=None, donors=None, params=None):
    """全集的 ScenePack：ref[(读数, 量)] = dict(floor, static, m)（都是 [W, NT]），准入抄定律子集 sub 的（§9.2：准入由验卷定，
    不在全集上重判）。参照读数、量、时长必须和定律子集的一样。"""
    if set(ref) != set(sub.ref) or set(truth) != set(sub.truth):
        raise ValueError(f"全集和定律子集的参照读数或量不同：{sorted(set(ref) ^ set(sub.ref))} {sorted(set(truth) ^ set(sub.truth))}")
    ref = {k: dict(floor=r["floor"], static=r["static"], m=r["m"], adm=sub.ref[k]["adm"].copy()) for k, r in ref.items()}
    return ScenePack(wins, sub.times, (), ref, truth, first_diff, meta, donors, params)


def check_overlap(sub, full, tol=.01, atol=1e-9):
    """预登记 §9.3 的重合窗口核对，过了才出场景文件。定律子集 sub 的每个窗口都在全集 full 里，而且：
    (a) 窗口定义相同：时长表、donor、两段动作第一次不同的 tick（两份都有的才比；动作本身不在文件里，靠 donor、first_diff 和 (b)）；
    (b) 仿真器真值相同到 atol（u 和 u′ 下每个量每个时长）；运动幅度 m_w 相同到 atol（它只是真值的函数）；
    (c) 感知底、“不动”：每个格子（参照读数，量，时长）在定律子集窗口上的平均，两份相差不超过这个格子归一化分母 s̄ − f̄
        （定律子集那份的）的 tol。分母 ≤ 0 的格子：差为 0 才算过。
    → (rows [W_sub]：定律子集窗口在全集里的行号, report dict(windows, truth_max, cells {读数|量|T: dict(floor, static)}，都是差/分母))。"""
    if sub.times != full.times:
        raise ValueError(f"重合窗口核对：时长表不同 {sub.times}、{full.times}")
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(full.wins)}
    miss = [(int(a), int(b)) for a, b in sub.wins if (int(a), int(b)) not in pos]
    if miss:
        raise ValueError(f"重合窗口核对：定律子集的窗口不在全集里：{miss[:5]}（共 {len(miss)} 个）")
    rows = np.array([pos[(int(a), int(b))] for a, b in sub.wins])
    for name in ("donors", "first_diff"):
        a, b = getattr(sub, name), getattr(full, name)
        if a is not None and b is not None and not np.array_equal(a, b[rows]):
            raise ValueError(f"重合窗口核对：{name} 在两份文件里不同（{int(np.sum(a != b[rows]))} 个窗口）")
    if set(sub.truth) != set(full.truth) or set(sub.ref) != set(full.ref):
        raise ValueError("重合窗口核对：两份文件的量或参照读数不同")
    worst = 0.
    for q in sub.truth:
        if sub.truth[q].shape != full.truth[q][rows].shape:
            raise ValueError(f"重合窗口核对：真值 {q} 的形状不同")
        d = float(np.abs(np.asarray(sub.truth[q], np.float64)-np.asarray(full.truth[q], np.float64)[rows]).max()); worst = max(worst, d)
        if not d <= atol:
            raise ValueError(f"重合窗口核对：仿真器真值 {q} 相差 {d:.3g}（容差 {atol}）")
    cells = {}
    for (ro, q), r in sub.ref.items():
        f = full.ref[(ro, q)]
        dm = float(np.abs(r["m"]-f["m"][rows]).max()); worst = max(worst, dm)
        if not dm <= atol:
            raise ValueError(f"重合窗口核对：{ro}|{q} 的运动幅度相差 {dm:.3g}（容差 {atol}）")
        den = r["static"].mean(0)-r["floor"].mean(0)
        for t, T in enumerate(sub.times):
            c = {}
            for n in ("floor", "static"):
                num = abs(float(r[n][:, t].mean()-f[n][rows, t].mean()))
                c[n] = num/den[t] if den[t] > 0 else (0. if num <= ZERO_ATOL else math.inf)
                if not c[n] <= tol:
                    raise ValueError(f"重合窗口核对：{ro}|{q} T={T} 的{'感知底' if n == 'floor' else '“不动”'}在两份文件里相差分母的 {c[n]:.3g}（容差 {tol}）")
            cells[f"{ro}|{q}|{T}"] = c
    return rows, dict(windows=int(len(rows)), truth_max=worst, tol=tol, atol=atol, cells=cells)


def full_set_cells(full, w):
    """§9.2 的两条和模型无关的补充，对定律子集判为中档准入的每个格子，在全集上看（w [1 + R, n]：判分工具登记的抽样计数，第 0 行全 1）：
    (i) 归一化分母 Σs − Σf 在全测试集或任何一次抽样里不是正数 → 不进全集上的任何分析；(ii) 量程 (s̄ − f̄)/s̄ < 0.5 → 照用、照列。
    → dict(cells [进全集分析的格子名], excluded [(i) 的], low_range [(ii) 的，不含 (i)], cells_range_ok [cells 去掉 (ii)])，都排好序。"""
    cells, excluded, low = [], [], []
    for dim, mro, rro, t, T, q in full.admitted():
        r = full.ref[(rro, q)]; name = cell_name(dim, mro, T, q)
        F = w@full.tsum(r["floor"][:, t]); S = w@full.tsum(r["static"][:, t])
        if not (S-F > 0).all():
            excluded.append(name); continue
        cells.append(name)
        if (S[0]-F[0])/S[0] < MIN_RANGE:
            low.append(name)
    return dict(cells=sorted(cells), excluded=sorted(excluded), low_range=sorted(low), cells_range_ok=sorted(set(cells)-set(low)))


def representativeness(sub, full, rows):
    """§9.4 的“子集代表性”表（与模型无关，只作描述）：每个中档准入的参照格子（读数|量|T），f̄、s̄、量程在全集和定律子集上各是多少；
    Q-cf 的 m_w 在两批窗口上的中位数；逐轨迹参数在两批轨迹上的均值（场景文件带 params 时）。"""
    out = dict(trajectories=dict(full=full.n, subset=sub.n), windows=dict(full=int(len(full.wins)), subset=int(len(sub.wins))), cells={}, m_cf={}, params=None)
    for (ro, q), r in sorted(sub.ref.items()):
        f = full.ref[(ro, q)]
        for t, T in enumerate(sub.times):
            if not r["adm"][t, MEDIUM]:
                continue
            e = {}
            for name, x in (("full", f), ("subset", r)):
                fl, st = float(x["floor"][:, t].mean()), float(x["static"][:, t].mean())
                e[name] = dict(floor=fl, static=st, range=(st-fl)/st if st > 0 else None)
            out["cells"][f"{ro}|{q}|{T}"] = e
            if ro == FINE_CF:
                out["m_cf"][f"{q}|{T}"] = dict(full=float(np.median(f["m"][:, t])), subset=float(np.median(r["m"][:, t])))
    if full.params is not None:
        names, vals = full.params
        per = np.zeros((full.n, len(names))); per[full.inv] = vals                  # 每条轨迹一行（同一轨迹的窗口参数相同）
        ids_sub = np.isin(full.ids, sub.ids)
        out["params"] = {n: dict(full=float(per[:, i].mean()), subset=float(per[ids_sub, i].mean())) for i, n in enumerate(names)}
    return out


def cell_statistics(w, pack, readout, q, t, err=None):
    """一格在每次抽样里的量。w [R, n]。→ dict(theta {档: [R]}, reach {档: [R]}, estar [R]（给了模型窗口误差 err [W] 时）)。
    e* = (ē − ē_f)/(ē_static − ē_f) 不截断；D = Σ d / Σ m；分母 ≤ 0 的抽样为 nan。"""
    r = pack.ref[(readout, q)]
    F = w@pack.tsum(r["floor"][:, t]); S = w@pack.tsum(r["static"][:, t]); M = w@pack.tsum(r["m"][:, t])
    den = np.where(S-F > 0, S-F, np.nan); M = np.where(M > 0, M, np.nan)
    if not pack.laws:                                                               # 全集：没有错误定律，只有 e*（不和 θ_k 比，§9.2）
        return dict(theta={}, reach={}, **({} if err is None else dict(estar=(w@pack.tsum(np.asarray(err, np.float64))-F)/den)))
    E = np.tensordot(w, pack.tsum(np.moveaxis(r["dir"][:, :, :, t], 2, 0)), 1)       # [R, J, P]
    D = np.tensordot(w, pack.tsum(np.moveaxis(r["d"][:, :, :, t], 2, 0)), 1)/M[:, None, None]
    Es = (E-F[:, None, None])/den[:, None, None]
    out = dict(theta={}, reach={})
    for name, rk in pt.TIERS:
        out["theta"][name], out["reach"][name] = pt.tier_theta(D, Es, rk)
    if err is not None:
        out["estar"] = (w@pack.tsum(np.asarray(err, np.float64))-F)/den
    return out


def check_theta(pack, w=None, rtol=1e-6, atol=1e-9):
    """导出的场景文件和验卷报告对得上：每个有任一档准入的参照格子，
    (1) 本模块在全测试集上重算的 θ_k 等于报告里的 θ_k；
    (2) 给了抽样计数 w（[1 + R, n]，和报告同样的抽样次数）且场景文件带 theta_ci 时，重算的 θ_k 重采样 2.5、97.5 分位等于报告里的。
        (1) 只看全集的和，窗口错位但总和不变时发现不了；(2) 看逐轨迹的配对，能发现。
    → 核过 (2) 的格子档数。"""
    if not pack.laws:
        raise ValueError("check_theta 要定律子集的场景文件（带方向定律和 θ_k）")
    w = np.ones((1, pack.n)) if w is None else w
    n_ci = 0
    for (ro, q), r in pack.ref.items():
        for t, T in enumerate(pack.times):
            if not r["adm"][t].any():
                continue
            st = cell_statistics(w, pack, ro, q, t)
            for k, name in enumerate(TIER_NAMES):
                if not r["adm"][t, k]:
                    continue
                mine, theirs = float(st["theta"][name][0]), float(r["theta"][t, k])
                if not (math.isfinite(mine) and math.isfinite(theirs) and math.isclose(mine, theirs, rel_tol=rtol, abs_tol=atol)):
                    raise ValueError(f"{ro}|{q} T={T} {name}：重算的 θ = {mine}，验卷报告 = {theirs}，场景文件和报告对不上")
                if len(w) > 1 and "theta_ci" in r:
                    thb = st["theta"][name][1:]
                    ci = np.nanpercentile(thb, [2.5, 97.5]) if np.isfinite(thb).any() else np.full(2, np.nan)
                    want = np.asarray(r["theta_ci"], np.float64)[t, k]
                    if not (np.isfinite(ci).all() and np.isfinite(want).all() and np.allclose(ci, want, rtol=rtol, atol=atol)):
                        raise ValueError(f"{ro}|{q} T={T} {name}：重算的 θ 重采样区间 {ci.tolist()}，验卷报告 {want.tolist()}，"
                                         "场景文件的窗口和报告对不上（或抽样次数不同）")
                    n_ci += 1
    return n_ci


def run_cells(pack, model, w):
    """一条运行的过档检验。→ {档: {维度: [dict(cell, estar, theta, diff, upper, p, pass_, valid)]}}（只含该档准入的格子）。
    某档准入的格子缺模型读数就报错（先补答卷，规格 §12.5、预登记 §2.1）。"""
    if not pack.laws:
        raise ValueError("过档只在定律子集上判（预登记 §9.2）：run_cells 要带方向定律和 θ_k 的场景文件")
    out = {name: {dim: [] for dim in DIMENSION_READOUTS} for name in TIER_NAMES}
    for dim, mro, rro, t, T, q in pack.cells():
        adm = pack.ref[(rro, q)]["adm"][t]
        if not adm.any():
            continue
        if (mro, q) not in model.e:
            raise ValueError(f"答卷缺读数 {mro}|{q}，而 {cell_name(dim, mro, T, q)} 有准入的档")
        st = cell_statistics(w, pack, rro, q, t, model.e[(mro, q)][:, t])
        for k, name in enumerate(TIER_NAMES):
            if adm[k]:
                c = pt.cell_pass(float(st["estar"][0]), st["estar"][1:], float(st["theta"][name][0]), st["theta"][name][1:])
                out[name][dim].append(dict(cell=cell_name(dim, mro, T, q), estar=float(st["estar"][0]),
                                           theta=float(st["theta"][name][0]), **c))
    return out


def absolute_table(runs, expected):
    """规格 §12.5 的分项主表，逐运行（预登记 §7 补注二第 12 条、补注三第 17–19 条）。runs {(臂, 场景, 种子): run_cells 的结果} →
    {臂: {场景: {种子: {维度: {档: dict(p, n_cells, all_cells_pass, verdict, holm, family)}}}}}。
    expected {臂: 这个臂在这张表按任务清单要跑的全部场景}：训练开跑前定死，不从收到的答卷反推（补注三第 19 条：族不随答卷
    到没到而缩小）。答卷的（臂，场景）不在清单里就报错。
    原料（每条运行、五个维度、三档都有条目，与族无关）：n_cells = 这一项该档准入的格子数（0 = 不能判，p = None）；
    p = 这些格子单侧 p 的最大值（交并）；all_cells_pass = 每个格子的单侧上界都 ≤ 0。
    verdict 只给原始种子（1703–1705）：一张主表 =（臂，种子），列是这个臂在这张表跑的全部场景，族 = 这张表在这一档有准入格子的
    全部（维度，场景）项（“原始版的族”）。这个（臂，种子）在清单里的某个场景没有答卷（缺卷或发散）时不出 verdict：
    发散的占位（p = 1）和“缺”的标记由判分工具按 admission_tiers.json 和 diverged.json 做。
    替补种子（1706、1707）的 verdict 一律是 None：它们按版本、按位组族，Holm 由判分工具（PEXAM6）做。"""
    arm_scenes = {arm: set(v) for arm, v in expected.items()}
    for (arm, scene, seed) in runs:
        if scene not in arm_scenes.get(arm, ()):
            raise ValueError(f"答卷 {arm}/{scene}/seed{seed} 不在任务清单里（清单：{sorted(arm_scenes.get(arm, ()))}）")
    tables = {}
    for (arm, scene, seed) in runs:
        tables.setdefault((arm, seed), []).append((arm, scene, seed))
    out = {}
    for (arm, seed), members in tables.items():
        complete = {m[1] for m in members} == arm_scenes[arm]
        original = seed in FORMAL_SEEDS
        why = (None if original and complete else "替补种子：按版本、按位组族，由判分工具做 Holm" if not original
               else "这个（臂，种子）在任务清单里的场景 " + "、".join(sorted(arm_scenes[arm]-{m[1] for m in members})) + " 没有答卷（缺卷或发散），不组小族出结论")
        for name in TIER_NAMES:
            entries = {(dim, run): [dict(p=c["p"], pass_=c["pass_"], valid=c["valid"]) for c in runs[run][name].get(dim, [])]
                       for run in members for dim in pt.DIMENSIONS}
            tests = {k: pt.entry_test(v) for k, v in entries.items()}
            table = pt.main_table(entries)
            for (dim, (_, scene, _)), t in tests.items():
                r = table[(dim, (arm, scene, seed))]
                e = dict(p=None if t["n_cells"] == 0 else float(t["p"]), n_cells=int(t["n_cells"]),
                         all_cells_pass=None if t["all_cells_pass"] is None else bool(t["all_cells_pass"]),
                         verdict=r["verdict"] if why is None else None, holm=r["holm"] if why is None else None,
                         family="原始版的族：同一（臂，种子）在本表全部场景、这一档有准入格子的（维度，场景）项" if why is None else why)
                out.setdefault(arm, {}).setdefault(scene, {}).setdefault(str(seed), {}).setdefault(dim, {})[name] = e
    return out


def admission_by_tier(pack):
    """与模型无关：{档: {维度: [这一档准入的格子名]}}，五个维度都列（机制检验未验卷，恒为空）。判分工具给缺答卷、发散的运行占位用。"""
    out = {name: {dim: [] for dim in pt.DIMENSIONS} for name in TIER_NAMES}
    for k, name in enumerate(TIER_NAMES):
        for dim, mro, rro, t, T, q in pack.admitted(k):
            out[name][dim].append(cell_name(dim, mro, T, q))
    return out


def cell_estars(pack, model, dims=("accuracy", "causal")):
    """描述（§9.4 的并排报告）：{格子名: 这批窗口上的 e*（不截断；分母 ≤ 0 为 None）}，中档准入的格子。"""
    w0 = np.ones((1, pack.n)); out = {}
    for dim, mro, rro, t, T, q in pack.admitted():
        if dim in dims and (mro, q) in model.e:
            v = float(cell_statistics(w0, pack, rro, q, t, model.e[(mro, q)][:, t])["estar"][0])
            out[cell_name(dim, mro, T, q)] = v if math.isfinite(v) else None
    return out


def dimension_scores(pack, model, only=None):
    """描述：规格 §12.5 的维度分数（中档准入格子的 e* 截到 2 后等权平均，这批窗口的全部轨迹）。{维度: 分数或 None}。
    only：只用这些格子名（全集上是 full_set_cells 的 cells）。"""
    w0 = np.ones((1, pack.n)); by = {dim: [] for dim in DIMENSION_READOUTS}
    for dim, mro, rro, t, T, q in pack.admitted():
        if only is not None and cell_name(dim, mro, T, q) not in only:
            continue
        if (mro, q) in model.e:
            by[dim].append(float(cell_statistics(w0, pack, rro, q, t, model.e[(mro, q)][:, t])["estar"][0]))
    out = {}
    for dim, v in by.items():
        s = pt.dimension_score(v)
        out[dim] = s if math.isfinite(s) else None
    return out


# —— 判分工具的格子：逐轨迹的误差和 ——

def reference_cells(pack):
    """{格子名.floor / .static / .cnt: [n]}：参照里有的全部格子（准入与否都交）。"""
    out = {}
    cnt = pack.tsum(np.ones(len(pack.wins)))
    for dim, mro, rro, t, T, q in pack.cells():
        r = pack.ref[(rro, q)]; k = cell_name(dim, mro, T, q)
        out[f"{k}.floor"] = pack.tsum(r["floor"][:, t]); out[f"{k}.static"] = pack.tsum(r["static"][:, t]); out[f"{k}.cnt"] = cnt
    return out


def answer_cells(pack, model):
    """{格子名.err / .cnt: [n]}：答卷里有的格子。"""
    out = {}
    cnt = pack.tsum(np.ones(len(pack.wins)))
    for dim, mro, rro, t, T, q in pack.cells():
        if (mro, q) in model.e:
            k = cell_name(dim, mro, T, q)
            out[f"{k}.err"] = pack.tsum(model.e[(mro, q)][:, t]); out[f"{k}.cnt"] = cnt
    return out


def admitted_cells(pack):
    """admitted.json：中档准入的格子名（规格 §12.4，与模型无关）。"""
    return sorted(cell_name(dim, mro, T, q) for dim, mro, rro, t, T, q in pack.admitted())


# —— 预登记 §8.3：幅度箱 ——

def upper_bin(values, edges):
    """箱号 = 不超过该值的边界个数：恰在边界上的归上一箱。"""
    return np.searchsorted(np.asarray(edges, np.float64), values, side="right")


class TrendPlan:
    """一个场景的幅度箱方案，只看场景文件，不看任何模型。
    Ts = 细网格 Q-cf 每个量都中档准入的时长；少于 MIN_T 个时 written = False，不出任何 trend 键。
    edges[量] [7]：这些时长的全部登记窗口的 m_w 合在一起的八分位边界（numpy.quantile 线性插值）；
    bins[量] [W, len(Ts)]；strata {层名: {量: [W, len(Ts)] bool}}；
    nat_edges[量] [2]：这些时长的全部登记窗口的自然运动幅度合在一起的三分位边界（全测试集定一次，恰在边界上归上一层）。"""

    def __init__(self, pack, cells=None):
        """cells：进这批窗口分析的格子名（全集上是 full_set_cells 的 cells，§9.2 (i)）；给了的话时长还要每个量的因果响应格子都在里面。"""
        self.pack = pack
        self.qs = pack.quantities(FINE_CF)
        self.Ts = [T for t, T in enumerate(pack.times)
                   if self.qs and all(pack.ref[(FINE_CF, q)]["adm"][t, MEDIUM] for q in self.qs)
                   and (cells is None or all(cell_name("causal", FINE_CF, T, q) in cells for q in self.qs))]
        self.tidx = [pack.times.index(T) for T in self.Ts]
        self.written = len(self.Ts) >= MIN_T
        self.edges, self.bins, self.strata, self.notes, self.nat_edges = {}, {}, {}, [], {}
        if not self.written:
            self.notes.append(f"细网格 Q-cf 每个量都中档准入的时长只有 {len(self.Ts)} 个（要至少 {MIN_T} 个），不出幅度箱")
            return
        W = len(pack.wins)
        for q in self.qs:
            m = pack.ref[(FINE_CF, q)]["m"][:, self.tidx]                       # [W, nT]
            self.edges[q] = np.quantile(m.ravel(), np.arange(1, BINS)/BINS)
            self.bins[q] = upper_bin(m, self.edges[q])
        self.strata["all"] = {q: np.ones((W, len(self.Ts)), bool) for q in self.qs}
        fd = pack.first_diff
        if fd is None:
            self.notes.append("场景文件没有 first_diff，不出 from_start 层")
        elif (fd == 0).all():
            self.notes.append("全部窗口的两段动作都从起点就不同，from_start 层和 all 相同，不另出")
        else:
            self.strata["from_start"] = {q: np.repeat((fd == 0)[:, None], len(self.Ts), 1) for q in self.qs}
        if all(("fine_main", q) in pack.ref for q in self.qs):
            nat = {}
            for q in self.qs:
                mm = pack.ref[("fine_main", q)]["m"][:, self.tidx]                 # [W, nT]
                self.nat_edges[q] = np.quantile(mm.ravel(), [1/3, 2/3])
                nat[q] = upper_bin(mm, self.nat_edges[q])
            for i in range(3):
                self.strata[f"nat{i+1}"] = {q: nat[q] == i for q in self.qs}
        else:
            self.notes.append("场景文件没有 fine_main 的运动幅度，不出 nat 层")

    def sums(self, x, stratum, q):
        """x [W, NT]（窗口量）→ {T: [n, BINS]}：层内每条轨迹、每个箱的和。"""
        out = {}
        for j, (t, T) in enumerate(zip(self.tidx, self.Ts)):
            sel = self.strata[stratum][q][:, j]
            a = np.zeros((self.pack.n, BINS))
            np.add.at(a, (self.pack.inv[sel], self.bins[q][sel, j]), np.asarray(x, np.float64)[sel, t])
            out[T] = a
        return out

    def keys(self):
        return [(st, q) for st in self.strata for q in self.qs] if self.written else []

    def reference(self):
        """{trend|层|T|量.floor / .static / .cnt: [n, 8]}（static = “不看动作”的误差和）。"""
        out = {}
        for st, q in self.keys():
            r = self.pack.ref[(FINE_CF, q)]
            for n, x in (("floor", r["floor"]), ("static", r["static"]), ("cnt", np.ones_like(r["floor"]))):
                for T, a in self.sums(x, st, q).items():
                    out[f"trend|{st}|{T}|{q}.{n}"] = a
        return out

    def answer(self, model):
        """{trend|层|T|量.err / .cnt: [n, 8]}。"""
        out = {}
        for st, q in self.keys():
            if (FINE_CF, q) not in model.e:
                raise ValueError(f"答卷缺读数 {FINE_CF}|{q}，出不了幅度箱")
            e = model.e[(FINE_CF, q)]
            for n, x in (("err", e), ("cnt", np.ones_like(e))):
                for T, a in self.sums(x, st, q).items():
                    out[f"trend|{st}|{T}|{q}.{n}"] = a
        return out

    def report(self):
        """写进 trend_bins.json 的说明：时长、边界、各层各箱的窗口数、第一次不同时刻的分布。"""
        rep = dict(written=self.written, Ts=self.Ts, quantities=self.qs, notes=self.notes, bins=BINS,
                   tie_rule="值恰在边界上归上一箱（层同）；各层沿用 all 的箱边界；nat 层是自然运动幅度的三分位，每个量把用到的时长的全部登记窗口合在一起定一次边界",
                   edges={q: [float(v) for v in e] for q, e in self.edges.items()},
                   nat_edges={q: [float(v) for v in e] for q, e in self.nat_edges.items()},
                   windows={st: {q: {str(T): [int(v) for v in a.sum(0)] for T, a in self.sums(np.ones((len(self.pack.wins), len(self.pack.times))), st, q).items()}
                                 for q in self.qs} for st in self.strata},
                   first_difference=first_difference(self.pack))
        return rep

    def counts(self, w=None):
        """与模型无关的计数表（预登记 §7 补注四第 24 条），任何模型答卷判分之前就能出。→ {量: dict(
        strata {层: {T: dict(windows [8], trajectories [8])}}：各箱的窗口数、有窗口落在这一箱的不同轨迹数；
        amplitude {T: {10, 25, 50, 75, 90: m_w 的分位数}}、natural {T: {...自然运动幅度的分位数}}（numpy.percentile 线性插值，全部登记窗口）；
        support {层: dict(full_set [箱号], stable [箱号] 或 None)})}。
        full_set = 判分工具（physics_exam_relative.trend_scene）在全测试集上的两条：每个用到的时长箱内窗口数 ≥ MIN_WINDOWS、
        量程 (Σ不看动作 − Σ感知底)/Σ不看动作 ≥ MIN_RANGE；stable = 再加补注二第 2 条的稳定性条件（w [1 + R, n]：判分工具登记的
        逐场景抽样计数，由调用方照 physics_exam_relative.scene_draws 给；没给就是 None）。层 all 的就是主分析的支撑箱。"""
        if not self.written:
            return {}
        pcts = (10, 25, 50, 75, 90); out = {}
        for q in self.qs:
            r = self.pack.ref[(FINE_CF, q)]
            o = dict(strata={}, support={},
                     amplitude={str(T): {str(p): float(v) for p, v in zip(pcts, np.percentile(r["m"][:, t], pcts))} for t, T in zip(self.tidx, self.Ts)})
            if ("fine_main", q) in self.pack.ref:
                nm = self.pack.ref[("fine_main", q)]["m"]
                o["natural"] = {str(T): {str(p): float(v) for p, v in zip(pcts, np.percentile(nm[:, t], pcts))} for t, T in zip(self.tidx, self.Ts)}
            for st in self.strata:
                cnt = self.sums(np.ones_like(r["floor"]), st, q); fl = self.sums(r["floor"], st, q); sta = self.sums(r["static"], st, q)
                o["strata"][st] = {str(T): dict(windows=[int(v) for v in cnt[T].sum(0)], trajectories=[int(v) for v in (cnt[T] > 0).sum(0)])
                                   for T in self.Ts}
                c = np.array([cnt[T].sum(0) for T in self.Ts]); f = np.array([fl[T].sum(0) for T in self.Ts]); s = np.array([sta[T].sum(0) for T in self.Ts])
                with np.errstate(invalid="ignore", divide="ignore"):
                    sup = ((c >= MIN_WINDOWS) & ((s-f)/s >= MIN_RANGE)).all(axis=0)
                stable = None
                if w is not None:
                    ok = np.all([((w@cnt[T] > 0) & (w@sta[T]-w@fl[T] > 0)).all(axis=0) for T in self.Ts], axis=0)
                    stable = [int(i) for i in np.flatnonzero(sup & ok)]
                o["support"][st] = dict(full_set=[int(i) for i in np.flatnonzero(sup)], stable=stable,
                                        judgeable=None if stable is None else len(stable) >= MIN_BINS)
            out[q] = o
        return out


def first_difference_tick(u, u2):
    """u、u2 [T, ...]：同一窗口的两段逐 tick 执行动作。→ 第一次不同的 tick（从 0 起）；全程相同 → −1。"""
    u = np.asarray(u); u2 = np.asarray(u2)
    if u.shape != u2.shape:
        raise ValueError(f"两段动作形状不同：{u.shape}、{u2.shape}")
    differ = np.flatnonzero((u.reshape(len(u), -1) != u2.reshape(len(u2), -1)).any(axis=1))
    return int(differ[0]) if len(differ) else -1


def first_difference(pack):
    """预登记 §8.3 分层诊断第 (1) 项：各时长的登记窗口里，两段动作（u、u′）第一次不同的 tick 的分布。
    → {T: dict(windows, counts {tick: 窗口数}（tick 从 0 起，0 = 从窗口起点就不同）, never（窗口内没有不同）, from_start_fraction)}。"""
    if pack.first_diff is None:
        return None
    fd = pack.first_diff; out = {}
    for T in pack.times:
        inside = (fd >= 0) & (fd < T)
        counts = {str(k): int(np.sum(fd == k)) for k in range(T)}
        out[str(T)] = dict(windows=int(len(fd)), counts=counts, never=int(np.sum(~inside)), from_start_fraction=float(np.mean(fd == 0)))
    return out

"""PEXAM6：物理考卷的 Stage 1 相对比较（规格 §12.5、§13、§14；预登记 unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md
v1.0 §2.2、§2.3、§3、§3.1、§4；v1.1 §8 和 §7“v1.1 补注二、补注三”的读法（第 1–19 条）：过绝对线的写法规则、动作通路塌缩检查、结构 × 时长次要分析、最小版的 A6）。只评测，纯数值，不导入 torch。

输入是“已读成窗口误差”的考卷答卷（读卷器读、和真值比之后的东西），按轨迹汇总：
- 每个（表，场景，臂，种子，格子）：每条测试轨迹的误差和 err[n]、窗口数 cnt[n]；
- 每个（表，场景，格子）：参照答卷（感知底 f、不动 static）的误差和，与模型无关；
- 每个（表，场景）：中档准入的格子集合（§12.4，与模型无关）。
格子键 = (维度, 读数, T, 量)：维度 ∈ DIMENSIONS；读数如 fine_main、coarse_main、native12_main、stepwise、fine_cf；量是二阶场景的
pos / vel（一阶场景只有一个量，记 "y"）。

做法（与整帧一半 tools/judge_stage1.py 同一套，预登记 §2.2–§2.3）：
1. 抽样子流：场景按数据集名排序，SeedSequence(20261215).spawn(场景数) 依次取子流，default_rng(子流).multinomial(n, 均匀, 2000)；
   第 0 行全 1 = 全测试集。同一场景所有臂、种子、格子、比较共用一组计数；n 和轨迹顺序（编号升序）要与整帧一半相同。
2. 每次抽样：格子的 ē = Σ w·err / Σ w·cnt，e* = (ē − ē_f)/(ē_static − ē_f)，截到 2；同一 (读数, T) 下各量等权；
   维度分数 = 同一 T 下该维度各读数等权 → 各 T 等权（§12.5“格内等权、场景内等权”）→ 场景等权。
3. “好处”Δ = e*分数(后项) − e*分数(前项)（正数 = 前项更好，与整帧方向一致）；Δ_b = 种子平均。
4. 胜出 ⇔ 每个种子全测试集 Δ > 0，且 p = #{Δ_b ≤ 0}/2000 在本族 Holm（α = 0.05）后通过；落后是镜像；其余分不出；Δ 恰为 0 算不同号。
5. 格子集合：参与比较的各臂都有答卷的、该场景中档准入格子的交集（两臂比较取两臂交集；2×2 取四臂交集）。
"""
from __future__ import annotations

import json
import math

import numpy as np

from .physics_exam_tiers import CAP, DIMENSIONS, TIERS, seeds_verdict
from .physics_exam_tiers import holm as tier_holm

DRAWS = 2000
SEED = 20261215
ALPHA = .05
FORMAL_SEEDS = (1703, 1704, 1705)          # 预登记 §1：正式主张要这三个种子
CORE = ("accuracy", "causal")              # 预登记 §3.1：论文级“更好的动力学”的共同核心
A5_FAMILY = ("spatial", "temporal")        # 预登记 §3：A1 对 A5 只在 DW、族 = {空间泛化, 时间泛化}
DW = "double_well"
# —— 预登记 v1.1 §8 ——
REPLACEMENTS = (1706, 1707)                # §8.2.4：替补种子，固定顺序
R_COL = .01                                # §8.2.1：r_col < 0.01 ⇔ 动作通路塌缩
OURS, CONTROLS = ("A1", "A2"), ("A3", "A4", "A5", "A6")
TF_ARMS, LF_ARMS = ("A3", "A4", "A5"), ("A1", "A2")
FINE_CF = "fine_cf"                        # 细网格 Q-cf 的读数名（§8.3 只用它）
MIN_T, MIN_WINDOWS, MIN_RANGE, MIN_BINS = 3, 20, .5, 2   # §8.3：时长至少 3 个；支撑箱每个时长 ≥ 20 窗口、量程 ≥ 0.5；至少 2 个支撑箱
SCENE_NAMES = {"double_well": "双井", "pendulum": "单摆"}
FULL_NAMES = {"A3": "参数匹配的 Transformer（每段动作一个 token 注入）", "A6": "JEPA-WM 配方的参数匹配版（AdaLN 注入）"}   # §8.4 称呼


def base(scene):
    return scene.partition("~")[0].partition(":")[0]


# —— §2.2 抽样子流（和 tools/judge_stage1.scene_draws 同一写法）——

def scene_draws(sizes, draws=DRAWS, seed=SEED):
    """sizes {场景: n} → {场景: [1 + draws, n] float64}，第 0 行全 1。场景按名字排序依次取 SeedSequence(seed).spawn(场景数)
    的子流；n = 0 的场景不参与 spawn（与 judge_stage1 只给 sizes > 0 的场景抽样一致）。"""
    order = sorted(s for s, n in sizes.items() if n)
    streams = np.random.SeedSequence(seed).spawn(len(order))
    out = {}
    for scene, stream in zip(order, streams):
        n = sizes[scene]
        c = np.random.default_rng(stream).multinomial(n, np.full(n, 1./n), size=draws).astype(np.float64)
        out[scene] = np.vstack([np.ones((1, n)), c])
    return out


def holm(pvalues, alpha=ALPHA):
    """{名字: p} → {名字: 通过}（与 judge_stage1.holm 相同：第 i 个从 0 数和 α/(m − i) 比，第一个不过就停）。"""
    order = sorted(pvalues, key=lambda k: (pvalues[k], str(k)))
    m, out, going = len(order), {}, True
    for i, k in enumerate(order):
        going = going and pvalues[k] <= alpha/(m-i)
        out[k] = going
    return out


# —— 每次抽样的 e* 和维度分数 ——

def cell_estar(w, err, cnt, ref):
    """w [R, n]；err、cnt [n]；ref = dict(floor=[n], static=[n])（同一批窗口的误差和）→ [R] 的 e*（截到 CAP）。
    窗口数为 0 或分母 ≤ 0 的抽样 → nan（调用方会拒绝）。"""
    c = w@cnt
    with np.errstate(invalid="ignore", divide="ignore"):
        e = (w@err)/c; f = (w@ref["floor"])/c; s = (w@ref["static"])/c
        out = (e-f)/(s-f)
    out[~((c > 0) & (s-f > 0))] = np.nan
    return np.minimum(out, CAP)


def dimension_scores(w, cells, arm_data, refs, dims=DIMENSIONS):
    """一个（场景，臂，种子）：cells = 这次比较用的格子键集合；arm_data {格子: (err, cnt)}；refs {格子: ref}。
    → {维度: [R]}（该维度在这个场景没有格子的不出）。同 (读数, T) 下各量等权 → 同 T 下各读数等权 → 各 T 等权。"""
    out = {}
    for dim in dims:
        mine = [k for k in cells if k[0] == dim]
        if not mine:
            continue
        by_T = {}
        for (d, ro, T, q) in mine:
            by_T.setdefault(T, {}).setdefault(ro, []).append(cell_estar(w, *arm_data[(d, ro, T, q)], refs[(d, ro, T, q)]))
        per_T = [np.mean([np.mean(qs, axis=0) for qs in ros.values()], axis=0) for ros in by_T.values()]
        out[dim] = np.mean(per_T, axis=0)
    return out


# —— 数据 ——

class Incomplete(ValueError):
    """应交的答卷没有交齐：相关比较不能判。"""


def zh(scene):
    return SCENE_NAMES.get(base(scene), base(scene))


class Table:
    """一张考卷表（ID、combo 或 extrap）。
    answers[(场景, 臂, 种子)] = dict(ids=[n] 轨迹编号, cells={格子: (err[n], cnt[n])}, trend={(层, T, 量): (err[n, 箱], cnt[n, 箱])})；
    refs[场景] = dict(ids=[n], cells={格子: dict(floor=[n], static=[n], cnt=[n])}, trend={(层, T, 量): dict(floor, static, cnt 各 [n, 箱])})；
    trend 可缺（§8.3 的幅度箱数据：细网格 Q-cf 按 m_w 八分位分箱后的误差和，层 "all" = 全部窗口，其余层名是分层诊断）；
    admitted[场景] = 中档准入的格子集合；
    diverged = {臂, …}（训练发散，预登记 §4.3）。"""

    def __init__(self, name, answers, refs, admitted, diverged=(), stopped=()):
        # stopped：提前检查停止（ConsistencyTooWeak，补注五第 27(b) 条）的运行。各处照发散的运行办（所以也在 diverged 里），
        # 但标签另写，不算第 21 条的“A4 训练发散”
        self.stopped = set(stopped)
        self.name, self.answers, self.refs, self.admitted, self.diverged = name, answers, refs, admitted, set(diverged) | self.stopped
        self.problems = []
        self.scenes = sorted(refs)
        # §2.2：每个场景取所有臂、种子和参照都有的轨迹（升序）。只看原始种子的答卷：替补运行不许改动确认性分析的轨迹集合和
        # 抽样计数（Codex PEXAM6 #3）；替补答卷覆盖不了这批轨迹时，它进不了条件版
        self.ids = {}
        for s in self.scenes:
            sets = [set(map(int, refs[s]["ids"]))]+[set(map(int, a["ids"])) for (sc, _, sd), a in answers.items()
                                                    if sc == s and sd not in REPLACEMENTS]
            common = set.intersection(*sets)
            if any(x != common for x in sets):
                self.problems.append(f"{s}：各臂、种子、参照的测试轨迹不完全相同，只用共同的 {len(common)} 条")
            self.ids[s] = sorted(common)
        self.weights = scene_draws({s: len(v) for s, v in self.ids.items()})

    def view(self, answers, name=None, diverged=None, admitted=None):
        """同一张表换一组答卷（去掉某些种子位、或 §8.2.4 的条件版）：轨迹、抽样计数、参照、准入都不变（“用同一组抽样”）。
        admitted 只给 §9.2 (ii) 的描述性另报用（去掉全集量程低的格子）。"""
        v = object.__new__(Table)
        v.__dict__.update(self.__dict__)
        v.answers, v.name = answers, name or self.name
        if admitted is not None:
            v.admitted = admitted
        if diverged is not None:
            v.diverged = set(diverged)
        return v

    def original(self):
        """原始种子的分析（§8：1703–1705 始终是确认性的主分析；替补种子 1706、1707 不进）。"""
        return self.view({k: a for k, a in self.answers.items() if k[2] not in REPLACEMENTS},
                         diverged={d for d in self.diverged if not (isinstance(d, tuple) and d[2] in REPLACEMENTS)})

    def covers(self, key):
        """这份答卷有没有本表用的全部轨迹。"""
        return set(self.ids[key[0]]) <= set(map(int, self.answers[key]["ids"]))

    def _pick(self, scene, ids, arr):
        idx = {int(t): i for i, t in enumerate(ids)}
        return np.asarray(arr, np.float64)[[idx[t] for t in self.ids[scene]]]

    def seeds(self, arm):
        return sorted({sd for (_, a, sd) in self.answers if a == arm})

    def scenes_of(self, arm):
        return sorted({s for (s, a, _) in self.answers if a == arm})

    def common_cells(self, scene, arms):
        """这个场景的比较格子 = 中档准入的格子（admitted，与模型无关，答卷之前就定死）。参与比较的各臂各种子必须交齐：
        缺答卷、缺格子 → Incomplete（这项比较不能判），不拿“交了的格子”当交集去缩小范围或缩小 Holm 的族（Codex PEXAM6 #2）。"""
        cells = set(self.admitted.get(scene, ()))
        for arm in arms:
            seeds = self.seeds(arm)
            if not seeds:
                raise Incomplete(f"{arm} 没有答卷")
            for sd in seeds:
                a = self.answers.get((scene, arm, sd))
                if a is None:
                    raise Incomplete(f"{zh(scene)} 缺 {arm} seed{sd} 的答卷")
                lack = cells-set(a["cells"])
                if lack:
                    raise Incomplete(f"{zh(scene)} {arm} seed{sd} 缺 {len(lack)} 个准入格子的答卷（如 {sorted(lack)[0]}）")
        return cells

    def scores(self, scene, arm, sd, cells, dims=DIMENSIONS):
        a = self.answers[(scene, arm, sd)]; r = self.refs[scene]
        data = {k: (self._pick(scene, a["ids"], a["cells"][k][0]), self._pick(scene, a["ids"], a["cells"][k][1])) for k in cells}
        refs = {}
        for k in cells:
            rc = r["cells"][k]
            cnt = self._pick(scene, r["ids"], rc["cnt"])
            if not np.array_equal(cnt, data[k][1]):
                raise ValueError(f"{scene}/{arm}/seed{sd} 格子 {k}：窗口数和参照不同")
            refs[k] = dict(floor=self._pick(scene, r["ids"], rc["floor"]), static=self._pick(scene, r["ids"], rc["static"]))
        return dimension_scores(self.weights[scene], cells, data, refs, dims)


# —— 两臂比较（§2.3、§3）——

def delta(table, a, b, dims=DIMENSIONS, only=None, cell_arms=None):
    """“好处”Δ = 后项 e* 分数 − 前项 e* 分数（正数 = a 更好），每个维度：
    dict(seeds, scenes, per_seed [S], draws [R], by_scene {场景: [1 + R]})；缺东西 → (None, 原因)。
    cell_arms：取格子交集用的臂（缺省 = a、b；2×2 传四臂）。"""
    sa, sb = table.seeds(a), table.seeds(b)
    if not sa or sa != sb:
        return {}, f"种子不一致或缺：{a} {sa}，{b} {sb}"
    scenes = [s for s in table.scenes if only is None or base(s) == only]      # 设计上的场景，不看答卷到没到
    if not scenes:
        return {}, "没有场景"
    arms = tuple(cell_arms or (a, b))
    try:
        cells_of = {s: table.common_cells(s, arms) for s in scenes}
    except Incomplete as e:
        return {}, f"答卷不齐，不能判：{e}"
    out = {}
    for dim in dims:
        per_scene = {}
        for s in scenes:
            cells = {k for k in cells_of[s] if k[0] == dim}
            if not cells:
                continue
            rows = []
            for sd in sa:
                xa = table.scores(s, a, sd, cells, (dim,))[dim]; xb = table.scores(s, b, sd, cells, (dim,))[dim]
                rows.append(xb-xa)
            rows = np.array(rows)                                   # [S, 1 + R]
            if not np.isfinite(rows).all():
                raise ValueError(f"{s} {dim} {a}−{b}：e* 有无效值（窗口数为 0 或参照无量程）")
            per_scene[s] = rows
        if not per_scene:
            continue
        stack = np.mean(list(per_scene.values()), axis=0)          # 场景等权 → [S, 1 + R]
        out[dim] = dict(seeds=sa, scenes=sorted(per_scene), per_seed=stack[:, 0], draws=stack[:, 1:].mean(axis=0),
                        by_scene={s: v.mean(axis=0) for s, v in per_scene.items()}, rows_by_scene=per_scene)
    return out, None


def describe(d):
    lo, hi = np.quantile(d["draws"], [.025, .975])
    return dict(seeds=list(d["seeds"]), scenes=d["scenes"], per_seed=[float(x) for x in d["per_seed"]],
                merged=float(np.mean(d["per_seed"])), ci95=[float(lo), float(hi)],
                p_ahead=float(np.mean(d["draws"] <= 0)), p_behind=float(np.mean(d["draws"] >= 0)),
                by_scene={s: dict(delta=float(v[0]), ci95=[float(x) for x in np.quantile(v[1:], [.025, .975])]) for s, v in d["by_scene"].items()})


def formal(seeds):
    return tuple(sorted(seeds)) == FORMAL_SEEDS


def verdicts(ds):
    """ds {维度: delta 结果}（本族 = ds 的全部维度）→ {维度: 描述 + verdict}。胜出 / 落后 / 分不出（§2.3），写法规则 (i)。"""
    rows = {k: describe(v) for k, v in ds.items()}
    ahead = holm({k: r["p_ahead"] for k, r in rows.items()}) if rows else {}
    behind = holm({k: r["p_behind"] for k, r in rows.items()}) if rows else {}
    for k, r in rows.items():
        ps = ds[k]["per_seed"]
        if all(x > 0 for x in ps) and ahead[k]:
            r["verdict"] = "win"
        elif all(x < 0 for x in ps) and behind[k]:
            r["verdict"] = "lose"
        else:
            r["verdict"] = "tie"
        r["formal"] = formal(ds[k]["seeds"])                    # 两个种子：照算，标探索性（预登记 §1）
        sign = {"win": 1, "lose": -1}.get(r["verdict"])
        if sign is not None:                                       # 写法规则 (i)
            same = [s for s, v in r["by_scene"].items() if sign*v["delta"] > 0]
            r["same_direction_scenes"] = f"{len(same)}/{len(r['by_scene'])}"
            r["dw_same_direction"] = any(base(s) == DW for s in same)
            r["driven_by_one_scene"] = len(same) == 1
    return rows


def compare(table, a, b, dims=DIMENSIONS, only=None, cell_arms=None):
    ds, why = delta(table, a, b, dims, only, cell_arms)
    if why:
        return dict(reason=why)
    return verdicts(ds)


# —— §4 2×2 和功劳归属 A ——

def two_by_two(table, dims=DIMENSIONS):
    arms = ("A1", "A2", "A3", "A4")
    parts = {}
    for name, (a, b) in dict(sigma_L=("A1", "A4"), sigma_0=("A2", "A3"), lambda_LF=("A1", "A2"), lambda_TF=("A4", "A3"),
                             A2_vs_A4=("A2", "A4")).items():
        d, why = delta(table, a, b, dims, cell_arms=arms)
        if why:
            return dict(reason=f"{name}：{why}")
        parts[name] = d
    common = set.intersection(*(set(v) for v in parts.values()))
    out = {"estimates": {}, "credit": {}, "dragged": {}, "writing": {}}
    for dim in sorted(common, key=DIMENSIONS.index):
        full = {k: np.concatenate([[np.mean(v[dim]["per_seed"])], v[dim]["draws"]]) for k, v in parts.items()}
        structure, loss = (full["sigma_L"]+full["sigma_0"])/2, (full["lambda_LF"]+full["lambda_TF"])/2
        if not np.allclose(structure-loss, full["A2_vs_A4"], rtol=0, atol=1e-9):
            raise AssertionError("2×2 恒等式 结构主效应 − 损失主效应 = A2 对 A4 不成立")
        if not np.allclose(full["lambda_LF"]-full["lambda_TF"], full["sigma_L"]-full["sigma_0"], rtol=0, atol=1e-9):
            raise AssertionError("2×2 恒等式 λ_LF − λ_TF = σ_L − σ_0 不成立")
        est = {k: describe(v[dim]) for k, v in parts.items()}
        ps = {k: np.asarray(v[dim]["per_seed"]) for k, v in parts.items()}
        seedwise = dict(structure=(ps["sigma_L"]+ps["sigma_0"])/2, loss=(ps["lambda_LF"]+ps["lambda_TF"])/2,
                        interaction=ps["lambda_LF"]-ps["lambda_TF"])
        for name, v in (("structure", structure), ("loss", loss), ("interaction", full["lambda_LF"]-full["lambda_TF"])):
            lo, hi = np.quantile(v[1:], [.025, .975])
            est[name] = dict(merged=float(v[0]), per_seed=[float(x) for x in seedwise[name]], ci95=[float(lo), float(hi)])
        est["note"] = ("结构主效应、损失主效应、交互只作描述，不检验（§4.1）；σ_L 里 A4 的损失含时间项，不是纯结构效应；"
                       "λ_LF 和 λ_TF 不是同一种损失处理（LF 下时间项按构造为 0）")
        out["estimates"][dim] = est
    dims_ok = sorted(common, key=DIMENSIONS.index)
    p = lambda d: float(np.mean(d["draws"] <= 0))            # noqa: E731
    # 功劳归属 A：交并检验，族 = 有格子的维度（§4.2）
    pa = {k: max(p(parts["sigma_L"][k]), p(parts["sigma_0"][k])) for k in dims_ok}
    ha = holm(pa)
    # σ_L、σ_0 各自（写法表 §4.3）、λ_LF（A1 胜 A2）、λ_TF 落后（A4 被拖垮）：都按 §2.3，族 = 本表全部维度
    single = {name: verdicts({k: parts[name][k] for k in dims_ok}) for name in ("sigma_L", "sigma_0", "lambda_LF", "lambda_TF")}
    for k in dims_ok:
        a4_div = any(d == "A4" or (isinstance(d, tuple) and d[0] == "A4") for d in table.diverged-table.stopped)   # 臂名，或 (臂, 场景, 种子)；提前检查停止不算
        sign = all(x > 0 for x in parts["sigma_L"][k]["per_seed"]) and all(x > 0 for x in parts["sigma_0"][k]["per_seed"])
        dragged = single["lambda_TF"][k]["verdict"] == "lose" or a4_div
        passed = bool(sign and ha[k])
        out["dragged"][k] = dict(dragged=bool(dragged), lambda_TF_lose=single["lambda_TF"][k]["verdict"] == "lose",
                                 A4_diverged=a4_div)
        out["credit"][k] = dict(rule="A", p=pa[k], sign_rule=bool(sign), holm=bool(ha[k]), passed=passed,
                                usable=bool(passed and not dragged), formal=formal(parts["sigma_L"][k]["seeds"]))
        sl, s0 = single["sigma_L"][k]["verdict"] == "win", single["sigma_0"][k]["verdict"] == "win"
        if dragged:
            w = "A4 在这一项被一致性正则拖差：σ_L 不作证据，只写 σ_0 —— " + ("不加损失时 LF 胜" if s0 else "不加损失时 LF 不胜")
        elif passed:
            w = "这一项上 LF 的优势在有、无一致性损失时都存在，不能只用一致性损失解释；" + (
                "结构有独立优势，一致性损失也有贡献" if single["lambda_LF"][k]["verdict"] == "win"
                else "结构有独立优势；不能据此说损失的贡献为零")
        else:
            w = {(True, True): "σ_L、σ_0 各自胜出但交并检验未过 Holm：不写结构优势",
                 (True, False): "优势要 LF 和一致性损失一起才出现（交互），不单归结构",
                 (False, True): "不加损失时 LF 胜，但给 TF 加上一致性损失后追平：结构的好处可以被损失替代，不归结构",
                 (False, False): "这一项没有能归给结构的优势"}[(sl, s0)]
        out["writing"][k] = dict(first_row=bool(passed and not dragged), scenes=parts["sigma_L"][k]["scenes"], sigma_L=single["sigma_L"][k]["verdict"], sigma_0=single["sigma_0"][k]["verdict"],
                                 lambda_LF=single["lambda_LF"][k]["verdict"], text=w)
    return out


# —— §3 A5 闸门、§3.1 论文级总体判据 ——

def a5_gate(main_rows, a5_rows):
    """A1 对 A3 在空间、时间泛化（考卷）上胜出时，只有 DW 上 A1 也胜 A5（同一项）才写“不是见过 8×8 带来的”。"""
    out = {}
    for dim in A5_FAMILY:
        r = main_rows.get(dim) if isinstance(main_rows, dict) else None
        if not r or r.get("verdict") != "win":
            continue
        g = a5_rows.get(dim) if isinstance(a5_rows, dict) and "reason" not in a5_rows else None
        ok = bool(g and g.get("verdict") == "win")
        out[dim] = dict(gate_passed=ok, text="这个优势不是见过 8×8 带来的" if ok else
                        ("在 DW 上，加了 8×8 监督的 TF 在这一项追平（或领先）" if g else "A1 对 A5 没出结果：没能排除“见过 8×8”"))
    return out


def paper_level(comparisons, credit):
    """预登记 §3.1：对每个对照 C，“更好的动力学” ⇔ A1 对 C 在物理准确性和因果响应两项都胜出；
    “不能只用一致性损失解释” ⇔ 功劳归属 A 在这两项都过、且都不是 A4 被拖垮的维度。正式主张还要三个种子。"""
    out = {}
    for name, rows in comparisons.items():
        if "reason" in rows:
            out[name] = dict(better_dynamics=False, reason=rows["reason"])
            continue
        core = [rows.get(d) for d in CORE]
        win = all(r is not None and r["verdict"] == "win" for r in core)
        out[name] = dict(better_dynamics=bool(win), formal=bool(win and all(r["formal"] for r in core)),
                         core=[None if r is None else r["verdict"] for r in core])
    cr = credit.get("credit", {}) if isinstance(credit, dict) else {}
    ok = all(d in cr and cr[d]["usable"] for d in CORE)
    out["not_only_consistency_loss"] = dict(holds=bool(ok), formal=bool(ok and all(cr[d]["formal"] for d in CORE)),
                                            core={d: (cr[d]["usable"] if d in cr else None) for d in CORE})
    return out


# ════ 预登记 v1.1 §8：只加写法前提和报告项，上面 §2–§4 的判定一律不变 ════

def zh_list(scenes):
    return "、".join(zh(s) for s in scenes)


# —— §8.2 动作通路塌缩 ——

def run_status(table, r_col):
    """{(场景, 臂, 种子): True 塌缩 / False 未塌缩 / None 没有（或不是有限数的）r_col}，对表里每条有答卷的运行（含替补）。
    r_col {(场景, 臂, 种子): 数}：tools/action_check.py run --split validation 的总体 relative_shift:swap（§8.2.1）。"""
    out = {}
    for k in table.answers:
        r = (r_col or {}).get(k)
        out[k] = None if r is None or not math.isfinite(r) else bool(r < R_COL)
    return out


def collapsed_counts(status, arm, scenes):
    """原始三个种子位上，这个臂在这些场景的运行：条数、塌缩条数、缺 r_col 条数。"""
    runs = [status[(s, arm, sd)] for s in scenes for sd in FORMAL_SEEDS if (s, arm, sd) in status]
    return dict(n=len(runs), collapsed=sum(x is True for x in runs), unknown=sum(x is None for x in runs))


def annotation(status, arms, scenes):
    """§8.2.2 标注：{臂: {场景: "k/n"}}（只列有塌缩运行的）和句子。"""
    marks, text = {}, []
    for arm in arms:
        for s in scenes:
            c = collapsed_counts(status, arm, [s])
            if c["collapsed"]:
                marks.setdefault(arm, {})[s] = f"{c['collapsed']}/{c['n']}"
                text.append(f"{arm} 在{zh(s)}的 {c['collapsed']}/{c['n']} 条运行动作通路塌缩")
    return dict(marks=marks, text="；".join(text))


def gate(status, arm_scenes):
    """§8.2.3 的前提。arm_scenes {对照臂: [场景]} → dict(state, note)：
    clean = 原始运行（每个场景三条）全部未塌缩；both = 有塌缩，要原始版和未塌缩条件版都成立；blocked = 缺运行或缺 r_col，不写。"""
    notes, state = [], "clean"
    for arm, scenes in arm_scenes.items():
        c = collapsed_counts(status, arm, scenes)
        if c["unknown"] or c["n"] != len(FORMAL_SEEDS)*len(scenes) or not scenes:
            return dict(state="blocked", note=f"{arm} 的原始运行不齐或缺 r_col")
        if c["collapsed"]:
            state = "both"
            notes.append(f"{arm} 的 {c['n']} 条原始运行里 {c['collapsed']} 条动作通路塌缩")
    return dict(state=state, note="；".join(notes))


def conditional_view(table, r_col):
    """§8.2.4 未塌缩条件版。每个（对照臂，场景）：原始三条没有塌缩 → 原样；否则按 1703、1704、1705、1706、1707 的顺序取最先未塌缩
    的三条，按种子编号从小到大排成第 1、2、3 位，记到 1703、1704、1705 这三个位上（和我方臂按位配对）。我方臂用原始三条。
    凑不满三条（或缺 r_col、缺答卷）的对照臂整臂不进条件版，和它有关的句子就写不成。
    → (条件版的表, {(臂, 场景): dict(selected, complete, reason)}, 没进的臂)"""
    r_col = r_col or {}

    def known(k):
        r = r_col.get(k)
        return None if r is None or not math.isfinite(r) else r

    answers, info, dropped, picked = {}, {}, set(), {}
    for arm in sorted({a for (_, a, _) in table.answers}):
        for s in table.scenes:
            orig = [sd for sd in FORMAL_SEEDS if (s, arm, sd) in table.answers]
            if not orig:
                continue
            rs = [known((s, arm, sd)) for sd in orig]
            if arm not in CONTROLS or all(r is not None and r >= R_COL for r in rs):
                for sd in orig:
                    answers[(s, arm, sd)] = table.answers[(s, arm, sd)]
                continue
            chosen, why = [], None
            if len(orig) != len(FORMAL_SEEDS):
                why = "原始运行不满三条"
            elif any(r is None for r in rs):
                why = "原始运行缺 r_col"
            else:
                for sd in FORMAL_SEEDS+REPLACEMENTS:
                    if len(chosen) == len(FORMAL_SEEDS):
                        break
                    r, has = known((s, arm, sd)), (s, arm, sd) in table.answers
                    if r is None:                                   # 没跑、缺 r_col 或发散：不许跳过去取更后面的替补（Codex PEXAM6 #4）
                        why = f"种子 {sd} 缺 r_col（没跑、没算或训练发散）"
                        break
                    if r < R_COL:
                        continue
                    if not has:
                        why = f"种子 {sd} 未塌缩但缺答卷"
                        break
                    if not table.covers((s, arm, sd)):
                        why = f"种子 {sd} 的答卷没有覆盖本表的全部测试轨迹"
                        break
                    chosen.append(sd)
                if why is None and len(chosen) < len(FORMAL_SEEDS):
                    why = "未塌缩的运行凑不满三条"
            info[(arm, s)] = dict(selected=chosen, complete=why is None, reason=why)
            if why is None:
                picked[(arm, s)] = set(chosen)
            if why:
                dropped.add(arm)
            else:
                for pos, sd in zip(FORMAL_SEEDS, sorted(chosen)):
                    answers[(s, arm, pos)] = table.answers[(s, arm, sd)]
    answers = {k: v for k, v in answers.items() if k[1] not in dropped}
    # 发散记录按条件版实际用的运行算：没被选中的运行（塌缩的原始种子、没用上的替补）的发散不带进来
    div = {d for d in table.diverged if not isinstance(d, tuple) or d[2] in picked.get((d[0], d[1]), FORMAL_SEEDS)}
    return table.view(answers, table.name+"｜未塌缩条件版", div), info, dropped


def sensitivity(table, status, a, b, dims=DIMENSIONS, only=None, cell_arms=None, fn=None):
    """§8.2.2 敏感性表：去掉塌缩运行所在的种子位（参与比较的各臂这个种子位在比较用到的所有场景的运行一起去掉），同一组抽样。
    剩两个种子照算、标探索性；剩不到两个不判，只列数值。没有塌缩运行 → None。fn(view) 缺省 = compare。"""
    arms = tuple(cell_arms or (a, b))
    scenes = [s for s in table.scenes if only is None or base(s) == only]
    runs = {k: v for k, v in status.items() if k[0] in scenes and k[1] in arms and k[2] in FORMAL_SEEDS}
    bad = sorted({k[2] for k, v in runs.items() if v is True})
    if not bad:
        return None
    out = dict(annotation=annotation(status, arms, scenes), dropped_seeds=bad)
    if any(v is None for v in runs.values()):
        return dict(out, note="有运行缺 r_col，不做敏感性表")
    left = [sd for sd in table.seeds(a) if sd not in bad]
    v = table.view({k: x for k, x in table.answers.items() if k[2] in left})
    out["seeds_left"] = left
    if len(left) < 2:
        out["note"] = "未塌缩的种子位不足两个：不做任何判定，只列剩下运行的数值"
        if left:
            ds, why = delta(v, a, b, dims, only, cell_arms)
            out["values"] = {k: dict(per_seed=[float(x) for x in d["per_seed"]]) for k, d in ds.items()} if not why else dict(reason=why)
        return out
    out["note"] = "两个种子，探索性"
    out["result"] = fn(v) if fn else compare(v, a, b, dims, only, cell_arms)
    return out


def collapse_report(r_col, diverged=(), stopped=()):
    """§8.2.2：每条运行的 r_col 和“塌缩 / 未塌缩”（列全部运行），以及观察句（描述，不检验）。
    补注二第 5 条：观察句只数原始三个种子位的运行，替补运行的塌缩情况另起一句。"""
    rows = [dict(scene=s, arm=a, seed=sd, r_col=r, collapsed=(None if r is None or not math.isfinite(r) else bool(r < R_COL)))
            for (s, a, sd), r in sorted((r_col or {}).items())]
    for x in rows:                                                    # 补注四第 20 条：发散的运行 r_col 记“无”、状态“不适用”，各处照未知办
        gone = x["arm"] in diverged or (x["arm"], x["scene"], x["seed"]) in diverged
        early = x["arm"] in stopped or (x["arm"], x["scene"], x["seed"]) in stopped
        x["state"] = (("塌缩" if x["collapsed"] else "未塌缩") if x["collapsed"] is not None else
                      "提前检查停止（一致性项太弱；不适用）" if early else "发散（不适用）" if gone else "未知（要补算）")

    def count(arms, seeds):
        mine = [x for x in rows if x["arm"] in arms and x["seed"] in seeds and x["collapsed"] is not None]
        return len(mine), sum(x["collapsed"] for x in mine)
    (n, k), (m, j) = count(TF_ARMS, FORMAL_SEEDS), count(LF_ARMS, FORMAL_SEEDS)
    rn, rk = count(CONTROLS, REPLACEMENTS)
    per_arm = {a: "%d/%d" % count((a,), FORMAL_SEEDS)[::-1] for a in sorted({x["arm"] for x in rows})}
    return dict(threshold=R_COL, runs=rows, collapsed_per_arm_original_seeds=per_arm,
                unknown=[f"{x['scene']}/{x['arm']}/seed{x['seed']}" for x in rows if x["collapsed"] is None],
                observation=f"TF（A3、A4、A5）的动作通路在 {n} 条原始运行里塌缩 {k} 条，LF（A1、A2）在 {m} 条里塌缩 {j} 条。",
                replacements=f"替补运行 {rn} 条，其中塌缩 {rk} 条。",
                caution="未塌缩不等于用对了动作：r_col 只排除“几乎零响应”，用得对不对只看考卷的 e*_Δ（§8.2.1）")


# —— §8.0 过线、显著好于“不动”、达标 ——

TIER_NAMES = ("light", "medium", "heavy")
_DIVERGED = object()                 # 发散运行的占位标记：只由这里按权威的发散记录产生，输入里的字符串冒充不了（Codex PEXAM6-fix1 F4）
VERDICTS = ("pass", "fail", "not_judgeable")
SUBSET_NOTE = "档位在 30 条测试轨迹的定律子集上判"


class Absolute:
    """绝对档位结论（补注二第 12 条，补注三第 17–19 条）。绝对判分阶段只给原料，Holm 在这里按版本、按位组族：
    data {臂: {场景: {种子: {维度: {档: dict(p, n_cells, all_cells_pass[, verdict])}}}}}，五个维度、三档、每条运行（含替补）都要有；
      p = 这一项各准入格子单侧 p 的最大值；n_cells = 0 表示没有准入格子（不能判）；原始种子的运行另带 verdict 供自查。
      verdict 是 None（替补运行）时不自查。发散的运行（diverged：臂名，或 (臂, 场景, 种子)）上游不出条目，这里按与模型无关的
      admission {场景: {档: {维度: [准入格子]}}} 给它占位：p = 1、不过、n_cells 照实（补注三第 19(a) 条）。没发散又缺条目 → 表“缺”。
    一张主表 =（臂，种子位），列是这个臂跑的全部场景 arm_scenes[臂]；族 = 这张表在这一档 n_cells > 0 的全部（维度，场景）项。
    原始版里种子位就是种子编号；条件版里 selection {(臂, 场景): [三条运行的种子]} 给出每个位上的运行。
    一项的结论 = all_cells_pass 且过 Holm；三位合成 = seeds_verdict。任何一个场景缺条目 → 这张表“缺”，结论一律 None。"""

    def __init__(self, data, arm_scenes, selection=None, check=True, admission=None, diverged=(), require_verdict=True, stopped=()):
        self.data, self.arm_scenes, self.selection = data or {}, arm_scenes, dict(selection or {})
        self.stopped_runs = set(stopped)
        self.admission, self.diverged_runs, self.require_verdict = admission or {}, set(diverged), require_verdict
        self._tables = {}
        if check:                                                   # 补注三第 18(b) 条：原始种子位上自己组族的结论要和上游逐项相同
            for arm in self.data:
                for i in range(len(FORMAL_SEEDS)):
                    for k in TIER_NAMES:
                        self.table(arm, i, k)

    def select(self, selection):
        return Absolute(self.data, self.arm_scenes, selection, False, self.admission, self.diverged_runs, self.require_verdict, self.stopped_runs)

    def is_diverged(self, arm, scene, sd):
        return arm in self.diverged_runs or (arm, scene, sd) in self.diverged_runs

    def run(self, arm, scene, i):
        return self.selection.get((arm, scene), FORMAL_SEEDS)[i]

    def table(self, arm, i, k):
        """（臂，第 i 个种子位）在第 k 档的主表：{(维度, 场景): 结论}；不完整 → None。"""
        key = (arm, i, k)
        if key in self._tables:
            return self._tables[key]
        items, out = {}, None
        try:
            for s in self.arm_scenes(arm):
                sd = self.run(arm, s, i)
                run = self.data.get(arm, {}).get(s, {}).get(sd)
                for dim in DIMENSIONS:
                    n_adm = len(self.admission[s][k][dim])                 # 族由与模型无关的准入表锁定；没有准入表 → 表“缺”
                    if self.is_diverged(arm, s, sd):                       # 发散优先：占着族里的位置，p = 1，按不过计，不看有没有条目
                        items[(dim, s)] = (n_adm, 1., False, _DIVERGED, sd)
                        continue
                    it = run[dim][k]
                    if int(it["n_cells"]) != n_adm:
                        raise ValueError(f"绝对档位 {arm} {s} seed{sd} {dim} {k} 档：n_cells = {it['n_cells']}，准入表是 {n_adm}")
                    given = it.get("verdict")
                    if given is not None and given not in VERDICTS:
                        raise ValueError(f"绝对档位 {arm} {s} seed{sd} {dim} {k} 档：verdict = {given!r} 不是 {VERDICTS} 之一")
                    if given is None and sd in FORMAL_SEEDS and self.require_verdict:
                        raise KeyError("原始种子的运行没有给 verdict，自查做不了")   # → 这张表记“缺”
                    items[(dim, s)] = (n_adm, it["p"], it["all_cells_pass"], given, sd)
        except (KeyError, TypeError, IndexError):
            items = None
        if items:
            fam = {e: (float(p) if p is not None and math.isfinite(p) else 1.) for e, (n, p, _, _, _) in items.items() if n > 0}
            h = tier_holm(fam)
            out = {e: ("not_judgeable" if n == 0 else "pass" if (ok is True and h[e]) else "fail") for e, (n, _, ok, _, _) in items.items()}
            for e, (_, _, _, given, sd) in items.items():
                same = {self.run(arm, x, i) for x in self.arm_scenes(arm)}   # 这张表正好是某个原始种子的表时才和上游对
                if given is not None and given is not _DIVERGED and len(same) == 1 and sd in FORMAL_SEEDS and given != out[e]:
                    raise ValueError(f"绝对档位自查不过：{arm} seed{sd} {e} {k} 档，上游给 {given}，这里组族得到 {out[e]}")
        self._tables[key] = out
        return out

    def verdict(self, arm, scene, dim, k):
        per = []
        for i in range(len(FORMAL_SEEDS)):
            t = self.table(arm, i, k)
            if t is None or (dim, scene) not in t:
                return None
            per.append(t[(dim, scene)])
        return seeds_verdict(per)

    def diverged(self, arm, scene):
        try:
            return [self.run(arm, scene, i) for i in range(len(FORMAL_SEEDS)) if self.is_diverged(arm, scene, self.run(arm, scene, i))]
        except IndexError:
            return []


def tier(absolute, arm, scene, dim, k="medium"):
    """考卷 §12.5 主表里（臂，场景，维度）在一档的三条运行合成结论；没给或三条不齐 → None。"""
    return absolute.verdict(arm, scene, dim, k) if absolute is not None else None


def tier_label(absolute, arm, scene, dim):
    m = tier(absolute, arm, scene, dim)
    if m is None:
        return "缺绝对表"
    if m == "pass":
        return "过中档"
    if m == "not_judgeable":
        return "不能判"
    lab = "只过重档" if tier(absolute, arm, scene, dim, "heavy") == "pass" else "一档都没过"
    gone = absolute.diverged(arm, scene)
    if not gone:
        return lab
    early = [sd for sd in gone if arm in absolute.stopped_runs or (arm, scene, sd) in absolute.stopped_runs]
    return lab + ("（有运行提前检查停止（一致性项太弱），按不过计）" if len(early) == len(gone) else "（有运行发散，按不过计）")


def tiers_block(absolute, arms, arm_scenes):
    """过档结论单列（预登记 §9.3：全集参照没到时过档照出；§9.4：写明在定律子集上判）。"""
    return dict(basis=SUBSET_NOTE, arms={arm: {s: {dim: dict(label=tier_label(absolute, arm, s, dim), **{k: tier(absolute, arm, s, dim, k) for k in TIER_NAMES})
                                                      for dim in DIMENSIONS} for s in arm_scenes(arm)} for arm in arms})


def add_co_report(rows, absolute, a, b, key="tiers"):
    """补注六第 28 条（考卷一侧写法规则 (ii) 换成同报）：某个维度胜出或落后时，给合并差和双侧 95% 区间，以及两臂在这个维度各场景的
    档位（写法同 8.1 的同报）；两臂在每个场景的档位都相同、且都判得出时写“两者满足的绝对标准相同”；档位缺照实写。只是写法，不改判定。"""
    if not isinstance(rows, dict) or "reason" in rows:
        return
    for dim, r in rows.items():
        if not isinstance(r, dict) or r.get("verdict") not in ("win", "lose"):
            continue
        tiers = {arm: {s: tier_label(absolute, arm, s, dim) for s in r["scenes"]} for arm in (a, b)}
        known = all(v not in ("缺绝对表", "不能判") for t in tiers.values() for v in t.values())
        same = bool(known and tiers[a] == tiers[b])
        co = r.setdefault("co_report", dict(merged=r["merged"], ci95=r["ci95"], basis=SUBSET_NOTE))
        co[key], co["same_standard" if key == "tiers" else "same_standard_"+key] = tiers, same
        lo, hi = r["ci95"]
        txt = f"合并差 {r['merged']:.3f}（双侧 95% 区间 [{lo:.3f}, {hi:.3f}]）"
        for k2, lab in (("tiers", ""), ("tiers_conditional", "（未塌缩三条）")):
            if k2 in co:
                txt += "；" + "；".join(f"{arm}{lab} 这一项各场景的档位：" + "，".join(f"{zh(s)}{v}" for s, v in t.items()) for arm, t in co[k2].items())
                if co.get("same_standard" if k2 == "tiers" else "same_standard_"+k2):
                    txt += "；两者满足的绝对标准相同" + lab
        co["text"] = txt + f"（{SUBSET_NOTE}）"


def beats_static(table, arm, scene, dim):
    """显著好于“不动”（§8.0）：维度分数三个种子都 < 1，且合并种子的单侧 p = #{分数_b ≥ 1}/2000 < 0.05；不做多重校正。
    格子 = 这个臂各种子都有答卷的中档准入格子；没有格子、不是正好三个登记种子 → 不成立。"""
    seeds = table.seeds(arm)
    try:
        cells = {k for k in table.common_cells(scene, (arm,)) if k[0] == dim}
    except Incomplete as e:
        return dict(holds=False, reason=f"答卷不齐：{e}")
    if not formal(seeds) or not cells:
        return dict(holds=False, reason="不是三个登记种子" if not formal(seeds) else "没有中档准入的格子（或缺答卷）")
    rows = np.array([table.scores(scene, arm, sd, cells, (dim,))[dim] for sd in seeds])
    if not np.isfinite(rows).all():
        raise ValueError(f"{scene} {dim} {arm}：e* 有无效值")
    p = float(np.mean(rows[:, 1:].mean(axis=0) >= 1))
    return dict(holds=bool((rows[:, 0] < 1).all() and p < ALPHA), per_seed=[float(x) for x in rows[:, 0]], p=p)


def qualifies(table, absolute, arm, scene):
    """达标（§8.0）：因果响应在这个场景过线（中档写“过”），并且物理准确性显著好于“不动”。"""
    acc = beats_static(table, arm, scene, "accuracy")
    line = tier(absolute, arm, scene, "causal") == "pass"
    return dict(qualifies=bool(line and acc["holds"]), causal_line=tier_label(absolute, arm, scene, "causal"), accuracy_beats_static=acc)


# —— §8.1 四种情形 ——

def scene_tests(ds, scenes):
    """逐场景检验（只给情形 b 用）：族 = {物理准确性, 因果响应} × S_C，共 2 × |S_C| 个；没有格子的占着位置记 p = 1。
    逐场景胜出 ⇔ 只用这个场景的维度分数，三个种子的好处都 > 0，且 p = #{Δ_b ≤ 0}/2000 经 Holm 通过。"""
    p, sign = {}, {}
    for dim in CORE:
        for s in scenes:
            rows = ds.get(dim, {}).get("rows_by_scene", {}).get(s)
            p[(dim, s)] = 1. if rows is None else float(np.mean(rows[:, 1:].mean(axis=0) <= 0))
            sign[(dim, s)] = rows is not None and len(rows) == len(FORMAL_SEEDS) and bool((rows[:, 0] > 0).all())
    h = holm(p)
    return {s: {dim: dict(p=p[(dim, s)], sign_rule=sign[(dim, s)], holm=bool(h[(dim, s)]), win=bool(sign[(dim, s)] and h[(dim, s)]))
                for dim in CORE} for s in scenes}


def summary(table, absolute, control, scenes, scoped, ds, rows):
    """§8.1：对照 C 的“更好的动力学”属于哪种情形。scenes = S_C；scoped = S_C ≠ S；ds、rows = A1 对 C 的 delta 和 verdicts（§3 原样）。
    → dict(case ∈ a / b / c / d, named = 能点名的场景, per_scene, co_report, notes)。句子由 summary_text 出。"""
    out = dict(control=control, scenes=list(scenes), scoped=bool(scoped))
    if not isinstance(rows, dict) or "reason" in rows:
        return dict(out, case="d", relative=False, named=[], reason=(rows or {}).get("reason", "没有比较结果"))
    missing = [s for s in scenes if any((s, arm, sd) not in table.answers for arm in ("A1", control) for sd in FORMAL_SEEDS)]
    core = [rows.get(d) for d in CORE]
    relative = bool(scenes) and not missing and all(r is not None and r["verdict"] == "win" and r["formal"] for r in core)
    out["relative"] = relative
    per, notes = {}, []
    for s in scenes:
        if s in missing:
            per[s] = dict(qualifies=False, causal_line="缺答卷", accuracy_beats_static=dict(holds=False, reason="缺答卷"))
            continue
        q = qualifies(table, absolute, "A1", s)
        ca, cc = beats_static(table, "A1", s, "causal"), beats_static(table, control, s, "causal")
        q.update(A1_causal_beats_static=ca["holds"], control_causal_beats_static=cc["holds"],
                 no_action_evidence=not ca["holds"] and not cc["holds"])
        if q["no_action_evidence"]:
            notes.append(f"在{zh(s)}，没有证据表明两种模型用上了动作输入；这个场景不作任何动力学或规划上的因果解释")
            if q["qualifies"]:
                notes.append(f"{zh(s)}：A1 达标但因果响应没有显著好于“不看动作”，两处对不上，照实写")
        per[s] = q
    out["per_scene"], out["notes"] = per, notes
    co = {}
    for arm in ("A1", control):                                   # 同报：两项核心指标各场景的档位
        co[arm] = {}
        for dim in CORE:
            lab = {s: tier_label(absolute, arm, s, dim) for s in scenes}
            co[arm][dim] = dict(passed_medium=f"{sum(v == '过中档' for v in lab.values())}/{len(scenes)}", scenes=lab)
    out["co_report"] = co
    if not relative:
        return dict(out, case="d", named=[], reason="相对条件不成立（两项核心指标都胜出且三个登记种子）" if not missing else f"{zh_list(missing)}缺答卷")
    ok = [s for s in scenes if per[s]["qualifies"]]
    out["scene_tests"] = scene_tests(ds, scenes)
    if len(ok) == len(scenes):
        return dict(out, case="a", named=list(scenes))
    if ok:
        return dict(out, case="b", named=[s for s in ok if all(out["scene_tests"][s][d]["win"] for d in CORE)])
    return dict(out, case="c", named=[])


def _why_not(q, extra=None):
    r = []
    if q["causal_line"] == "不能判":
        r.append("A1 的因果响应不能判")
    elif q["causal_line"] != "过中档":
        r.append(f"A1 的因果响应没有过线（{q['causal_line']}）")
    if not q["accuracy_beats_static"]["holds"]:
        r.append("A1 的物理准确性没有显著好于“不动”")
    return "，".join(r) if r else (extra or "A1 达标，但逐场景检验没有通过")


def _co_text(su, extra=None):
    """同报。extra = 条件版里对照的档位（补注二第 12 条：对照有塌缩运行时，原始三条和未塌缩三条各报一份）。"""
    parts = []
    both = list(su["co_report"].items())+([(f"{su['control']}（未塌缩三条）", extra)] if extra else [])
    for arm, dims in both:
        for dim, name in zip(CORE, ("物理准确性", "因果响应")):
            d = dims[dim]
            rest = [f"{zh(s)}{v}" for s, v in d["scenes"].items() if v != "过中档"]
            parts.append(f"{arm} {name}过中档 {d['passed_medium']}" + (f"（{'，'.join(rest)}）" if rest else ""))
    return "；".join(parts)


def summary_text(su, named=None, note="", dropped=None, co_extra=None):
    """§8.1 的句子。named 缺省 = su["named"]；8.2.3 用它把两份分析都成立的场景传进来（dropped = 因此去掉的场景和原因）。"""
    c = su["control"]
    who = f"{FULL_NAMES.get(c, c)}（{c}）" if c in FULL_NAMES else c
    if su["case"] == "d":
        return dict(case="d", sentence=None, reason=su.get("reason"), notes=su.get("notes", []))
    named = list(su["named"] if named is None else named)
    per, dropped = su["per_scene"], dropped or {}
    tail = f"（{note}）" if note else ""
    if named and len(named) == len(su["scenes"]):
        head = f"在{zh_list(named)}上，" if su["scoped"] else ""
        return dict(case="a", sentence=f"{head}LF（A1）学到了比{who}更好的动力学{tail}。{_co_text(su, co_extra)}。", named=named, notes=su["notes"])
    rest = [s for s in su["scenes"] if s not in named]
    tests = su.get("scene_tests", {})

    def reason(s):
        if dropped.get(s):
            return dropped[s]
        if per[s]["qualifies"] and su["case"] == "b":
            lost = [n for d, n in zip(CORE, ("物理准确性", "因果响应")) if not tests[s][d]["win"]]
            return "A1 达标，但逐场景检验没有通过（" + "、".join(lost) + "）" if lost else "A1 达标，逐场景检验通过"
        return _why_not(per[s])
    why = "；".join(f"在{zh(s)}上{reason(s)}" for s in rest)
    if named:
        return dict(case="b", sentence=f"在{zh_list(named)}上，LF（A1）学到了比{who}更好的动力学{tail}；{why}。{_co_text(su, co_extra)}。",
                    named=named, notes=su["notes"])
    if su["case"] == "c":                                        # 只在 A1 确实一个场景都没达标时用（补注二第 8 条）
        return dict(case="c", sentence=f"A1 的误差比 {c} 小，但 A1 在这些场景都没有达标：{why}。", named=[], notes=su["notes"])
    # 情形 b 没有能点名的场景、或两份分析的交集是空的、或 8.2.3 的前提不满足：不写概括句，逐场景照实写原因
    return dict(case=su["case"], sentence=None, reason="没有能点名的场景（或 §8.2.3 的前提不满足）：不写概括句", per_scene_text=why, named=[],
                notes=su["notes"])


# —— §8.3 结构 × 时长（因果响应，次要分析）——

def _binned_estar(w, err, cnt, floor, static, sup):
    """配平后的归一化误差：Σ_箱 (ē − f̄)/Σ_箱 (s̄ − f̄)，只对支撑箱，每箱用箱内窗口平均；截到 CAP。空箱或没有量程 → nan。"""
    c = w@cnt[:, sup]
    with np.errstate(invalid="ignore", divide="ignore"):
        num = ((w@err[:, sup]-w@floor[:, sup])/c).sum(axis=1)
        den = ((w@static[:, sup]-w@floor[:, sup])/c).sum(axis=1)
        e = num/den
    e[~((c > 0).all(axis=1) & (den > 0))] = np.nan
    return np.minimum(e, CAP)


def trend_scene(table, scene, x, c, stratum="all"):
    """一个场景里 X 对 C 的趋势。→ dict(judgeable, Ts, tau [S, 1 + R], raw [S, 1 + R]（只有 "all" 层）, shortest [S, 1 + R], diag)。
    时长 = 细网格 Q-cf 每个量都中档准入、两臂都有答卷的 T；每个量各自定支撑箱、各算 e*_m，再等权平均；τ = 好处对 log₂T 的斜率。"""
    # 先只凭参照和准入（都和模型无关）定这个场景进不进趋势分析：时长、幅度箱数据、支撑箱。进的场景缺模型材料 →
    # incomplete：整项趋势比较记不完整，不许把这个场景拿掉接着判（Codex PEXAM6-fix1 F1）
    ref = table.refs[scene]
    fine = [k for k in ref["cells"] if k[0] == "causal" and k[1] == FINE_CF]
    qs = sorted({k[3] for k in fine})
    common = set(table.admitted.get(scene, ()))
    Ts = [T for T in sorted({k[2] for k in fine}) if all(("causal", FINE_CF, T, q) in common for q in qs)]
    if len(Ts) < MIN_T:
        return dict(judgeable=False, reason=f"中档准入的时长只有 {len(Ts)} 个（要至少 {MIN_T} 个）", Ts=Ts)
    w, R_ = table.weights[scene], table.weights[scene].shape[0]
    pick = lambda who, arr: table._pick(scene, who["ids"], arr)          # noqa: E731
    support, design = {}, {}
    for q in qs:
        try:
            rt = {T: {n: pick(ref, ref["trend"][(stratum, T, q)][n]) for n in ("floor", "static", "cnt")} for T in Ts}
        except KeyError:
            # 主分析（"all" 层）的参照缺幅度箱数据是材料没交齐；分层诊断的层参照里可以没有
            return dict(judgeable=False, incomplete=stratum == "all", reason=f"参照缺幅度箱数据（层 {stratum}，量 {q}）", Ts=Ts)
        cnt = np.array([rt[T]["cnt"].sum(axis=0) for T in Ts])
        st = np.array([rt[T]["static"].sum(axis=0) for T in Ts]); fl = np.array([rt[T]["floor"].sum(axis=0) for T in Ts])
        with np.errstate(invalid="ignore", divide="ignore"):
            rng = (st-fl)/st
        sup = ((cnt >= MIN_WINDOWS) & (rng >= MIN_RANGE)).all(axis=0)      # 在全测试集上定一次，重采样时不重算
        # 补注二第 2 条：和模型无关的稳定性条件。登记的每一次重采样里，这个箱在每个用到的时长上都有窗口，且箱内 s̄ − f̄ > 0
        stable = np.all([((w@rt[T]["cnt"] > 0) & (w@rt[T]["static"]-w@rt[T]["floor"] > 0)).all(axis=0) for T in Ts], axis=0)
        sup = sup & stable
        support[q] = [int(i) for i in np.flatnonzero(sup)]
        if sup.sum() < MIN_BINS:
            return dict(judgeable=False, reason=f"支撑箱只有 {int(sup.sum())} 个（量 {q}，要至少 {MIN_BINS} 个）", Ts=Ts, support=support)
        design[q] = (rt, cnt, st, fl, sup)
    seeds = table.seeds(x)
    if not seeds or seeds != table.seeds(c) or any((scene, a, sd) not in table.answers for a in (x, c) for sd in seeds):
        return dict(judgeable=False, incomplete=True, reason="两臂的种子不一致或缺答卷", Ts=Ts, support=support)
    try:
        table.common_cells(scene, (x, c))
    except Incomplete as e:
        return dict(judgeable=False, incomplete=True, reason=f"答卷不齐：{e}", Ts=Ts, support=support)
    b, short, left, used = [], [], [], []
    for q in qs:
        rt, cnt, st, fl, sup = design[q]
        try:
            at = {(a, sd, T): tuple(pick(table.answers[(scene, a, sd)], v) for v in table.answers[(scene, a, sd)]["trend"][(stratum, T, q)])
                  for a in (x, c) for sd in seeds for T in Ts}
        except KeyError:
            return dict(judgeable=False, incomplete=True, reason=f"答卷缺幅度箱数据（层 {stratum}，量 {q}）", Ts=Ts, support=support)
        e = {a: np.empty((len(seeds), R_, len(Ts))) for a in (x, c)}
        for (a, sd, T), (err, n) in at.items():
            if not np.array_equal(n, rt[T]["cnt"]):
                raise ValueError(f"{scene}/{a}/seed{sd} 幅度箱 T={T} {q}：窗口数和参照不同")
            e[a][seeds.index(sd), :, Ts.index(T)] = _binned_estar(w, err, n, rt[T]["floor"], rt[T]["static"], sup)
        if not all(np.isfinite(v).all() for v in e.values()):               # 稳定性条件之后不该再出现
            raise AssertionError(f"{scene} {x}−{c} 量 {q}：支撑箱上的配平误差有无效值")
        b.append(e[c]-e[x]); short.append(e[c][:, :, 0])
        sb, fb = st[:, sup]/cnt[:, sup], fl[:, sup]/cnt[:, sup]                        # 先取箱内窗口平均，再跨箱求和（Codex PEXAM6 #9）
        left.append((sb-fb).sum(axis=1)/sb.sum(axis=1)); used.append(cnt[:, sup].sum(axis=1)/cnt.sum(axis=1))
    lt = np.log2(np.asarray(Ts, np.float64)); lt = lt-lt.mean()
    out = dict(judgeable=True, Ts=Ts, support=support, tau=np.mean(b, axis=0)@lt/(lt@lt), shortest=np.mean(short, axis=0),
               diag=dict(range_left={T: float(v) for T, v in zip(Ts, np.mean(left, axis=0))},
                         windows_used={T: float(v) for T, v in zip(Ts, np.mean(used, axis=0))}))
    if stratum == "all":                                                # 不配平的原始趋势：直接用各格的 e*_Δ
        raw = np.empty((len(seeds), R_, len(Ts)))
        for i, sd in enumerate(seeds):
            for j, T in enumerate(Ts):
                cells = {("causal", FINE_CF, T, q) for q in qs}
                raw[i, :, j] = table.scores(scene, c, sd, cells, ("causal",))["causal"]-table.scores(scene, x, sd, cells, ("causal",))["causal"]
        if not np.isfinite(raw).all():
            raise ValueError(f"{scene} {x}−{c}：细网格 Q-cf 的 e* 有无效值")
        out["raw"] = raw@lt/(lt@lt)
    return out


def _trend_describe(rows):
    draws = rows[:, 1:].mean(axis=0)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(per_seed=[float(v) for v in rows[:, 0]], merged=float(rows[:, 0].mean()), ci95=[float(lo), float(hi)],
                p_widen=float(np.mean(draws <= 0)), p_narrow=float(np.mean(draws >= 0)))


def trend_pair(table, x, c, scenes, stratum="all"):
    """先场景内算 τ，再对能判的场景等权平均（§8.3）。进入分析的场景集合只由参照和准入定；其中任何一个场景缺模型材料 →
    整项不能判（在固定的两项 Holm 族里占位 p = 1），不缩小场景集合。"""
    per = {s: trend_scene(table, s, x, c, stratum) for s in scenes}
    ok = [s for s in scenes if per[s]["judgeable"]]
    lacking = [s for s in scenes if per[s].get("incomplete")]
    out = dict(pair=f"{x}-{c}", seeds=table.seeds(x), scenes=ok,
               per_scene={s: {k: v for k, v in r.items() if k not in ("tau", "raw", "shortest")} for s, r in per.items()})
    if lacking:
        return dict(out, judgeable=False, scenes=[], reason=f"材料不齐，整项趋势不能判（先补）：{zh_list(lacking)}")
    if not ok:
        return dict(out, judgeable=False)
    out.update(judgeable=True, tau_m=_trend_describe(np.mean([per[s]["tau"] for s in ok], axis=0)))
    if stratum == "all":
        out["tau_raw"] = _trend_describe(np.mean([per[s]["raw"] for s in ok], axis=0))
        out["control_uses_action_at_shortest_T"] = {}
        for s in ok:                                                    # 机制句的第三条前提
            sh = per[s]["shortest"]
            p = float(np.mean(sh[:, 1:].mean(axis=0) >= 1))
            out["control_uses_action_at_shortest_T"][s] = dict(per_seed=[float(v) for v in sh[:, 0]], p=p,
                                                               holds=bool(formal(table.seeds(c)) and (sh[:, 0] < 1).all() and p < ALPHA))
    return out


TREND_FAMILY = (("A1", "A3"), ("A2", "A3"))
TREND_DESCRIPTIVE = (("A1", "A4"), ("A1", "A6"))


def _trend_verdicts(results, key):
    """族 = {A1 对 A3, A2 对 A3}，固定；出不了结果的占着位置记 p = 1。扩大 widen / 缩小 narrow / 分不出 unclear / 不能判。"""
    name = lambda p: f"{p[0]}-{p[1]}"                                   # noqa: E731
    up = holm({name(p): (results[name(p)][key]["p_widen"] if results[name(p)]["judgeable"] else 1.) for p in TREND_FAMILY})
    down = holm({name(p): (results[name(p)][key]["p_narrow"] if results[name(p)]["judgeable"] else 1.) for p in TREND_FAMILY})
    out = {}
    for p in TREND_FAMILY:
        r = results[name(p)]
        if not r["judgeable"]:
            out[name(p)] = "not_judgeable"
            continue
        ps = r[key]["per_seed"]
        three = formal(r["seeds"])
        out[name(p)] = ("widen" if three and all(v > 0 for v in ps) and up[name(p)] else
                        "narrow" if three and all(v < 0 for v in ps) and down[name(p)] else "unclear")
    return out


def trend(table, a6_scenes=None):
    """§8.3 全部：族内两对判定，A1 对 A4、A1 对 A6 只描述；分层诊断（答卷里有别的层就各算一个 τ_m，只描述）。"""
    scenes = table.scenes
    res = {f"{x}-{c}": trend_pair(table, x, c, scenes) for x, c in TREND_FAMILY}
    vm, vr = _trend_verdicts(res, "tau_m"), _trend_verdicts(res, "tau_raw")
    for k, r in res.items():
        r["verdict_tau_m"], r["verdict_tau_raw"] = vm[k], vr[k]
    desc = {}
    for x, c in TREND_DESCRIPTIVE:
        sc = a6_scenes if (c == "A6" and a6_scenes is not None) else scenes
        if table.seeds(c):
            desc[f"{x}-{c}"] = dict(trend_pair(table, x, c, sc), note="只作描述，不判")
    strata = sorted({k[0] for s in scenes for k in table.refs[s].get("trend", {})}-{"all"})
    diag = {st: {f"{x}-{c}": trend_pair(table, x, c, scenes, st) for x, c in TREND_FAMILY} for st in strata}
    return dict(family=res, descriptive=desc, strata=diag,
                note="次要分析：不进 §3.1，不影响任何胜出、落后或功劳归属的判定；τ_raw 只作描述，它会被幅度带偏")


def trend_text(pair, r, mech_ok, why, both_widen=None):
    """§8.3 的写法表。mech_ok = 机制句的三条前提在进入合并检验的每个场景都成立。"""
    m, raw = r.get("verdict_tau_m"), r.get("verdict_tau_raw")
    if m == "not_judgeable":
        return "不能判（" + (r.get("reason") or "没有能判的场景") + "）"
    if m == "widen":
        t = "按动作效应幅度配平后，LF 对 TF 的因果响应优势随预测时长扩大"
        if not mech_ok:
            return t+f"（只报趋势，不写机制句：{why}）"
        t += "，与“长时长的动作响应由短时长复合继承”的假说一致（限定：完全不看动作的恒等流同样满足时间复合，复合也会累积误差；通过了不是对机制的证明）"
        if both_widen is True:
            t += "。这个趋势在不加一致性损失时同样存在"
        elif both_widen is False:
            t += "。趋势在不加损失时分不出"
        return t
    if m == "narrow":
        return "LF 的优势随时长缩小，和假说的方向相反"
    if raw == "widen":
        return "原始分数上优势随时长扩大，配平后分不出；可能只是长时长上动作效应更大"
    return "没有看到优势随时长变化的证据"


# —— 汇总 ——

def judge_one(t, name, absolute=None, a6_dw_only=False):
    """一张表、一组种子（原始版或条件版）的全部判定：§3、§4 原样，加 §8.1 的情形和 §8.3 的趋势（只 ID 表）。"""
    res = dict(trajectories={s: len(v) for s, v in t.ids.items()}, problems=t.problems)
    a6_only = DW if a6_dw_only else None
    pairs = {"A1-A3": ("A3", None), "A1-A6": ("A6", a6_only)}
    res["summary"] = {}
    for key, (c, only) in pairs.items():
        ds, why = delta(t, "A1", c, only=only)
        res[key] = dict(reason=why) if why else verdicts(ds)
        sc = [s for s in t.scenes if only is None or base(s) == only]
        res["summary"][c] = summary(t, absolute, c, sc, len(sc) != len(t.scenes), ds, res[key])
        add_co_report(res[key], absolute, "A1", c)
    main = res["A1-A3"]
    if name == "ID":
        a5 = compare(t, "A1", "A5", dims=A5_FAMILY, only=DW)
        res["A1-A5"] = a5
        add_co_report(a5, absolute, "A1", "A5")
        res["A5_gate"] = a5_gate(main, a5)
        res["trend"] = trend(t, [s for s in t.scenes if base(s) == DW] if a6_dw_only else None)
    res["two_by_two"] = two_by_two(t)
    res["paper_level"] = paper_level({"A1-A3": main, "A1-A6": res["A1-A6"]}, res["two_by_two"])
    return res


def _final_summary(c, orig, cond, status):
    su = orig["summary"][c]
    if su["case"] == "d":
        return summary_text(su)
    g = gate(status, {c: su["scenes"]})
    if g["state"] == "clean":
        return summary_text(su)
    if g["state"] == "blocked":
        return dict(summary_text(su, [], dropped={s: g["note"] for s in su["scenes"]}), gate=g)
    cs = (cond or {}).get("summary", {}).get(c)
    both = [s for s in su["named"] if cs and s in cs.get("named", [])]
    dropped = {s: "原始版能点名，未塌缩条件版里不成立（或条件版凑不满三条）" for s in su["named"] if s not in both}
    extra = cs["co_report"][c] if cs and "co_report" in cs else None
    return dict(summary_text(su, both, g["note"]+"；原始版和未塌缩条件版都成立" if both else "", dropped, extra), gate=g,
                co_report_conditional=extra)


def finalize(name, t, orig, cond, status, absolute):
    """§8.1 的句子加上 §8.2.3 的前提：所涉对照的原始运行全部未塌缩，或原始版和未塌缩条件版两份分析都按同一规则成立。"""
    out = {"better_dynamics": {c: _final_summary(c, orig, cond, status) for c in orig["summary"]}}
    # 功劳归属句：§3.1 的条件 + 对 A3 的概括句能写 + A2 在同样的场景达标 + A3、A4 满足 8.2.3
    named = out["better_dynamics"]["A3"].get("named", [])
    pl = orig["paper_level"]["not_only_consistency_loss"]
    g = gate(status, {c: t.scenes for c in ("A3", "A4")})
    a2 = {s: qualifies(t, absolute, "A2", s) for s in named}
    cr = dict(gate=g, A2_qualifies={s: v["qualifies"] for s, v in a2.items()}, sentence=None)
    cond_ok = bool(cond and "paper_level" in cond and cond["paper_level"]["not_only_consistency_loss"]["holds"]
                   and cond["paper_level"]["not_only_consistency_loss"]["formal"])
    if not (pl["holds"] and pl["formal"]):
        cr["reason"] = "§3.1 的条件不成立（功劳归属 A 在两项核心指标都过、都不是 A4 被拖垮、三个登记种子）"
    elif not named:
        cr["reason"] = "对 A3 的概括句不能写"
    elif not all(cr["A2_qualifies"].values()):
        cr["reason"] = "不加一致性损失的 A2 没有达标，达标的是带损失的 A1"
        cr["add"] = cr["reason"]
    elif g["state"] == "blocked" or (g["state"] == "both" and not cond_ok):
        cr["reason"] = "§8.2.3 的前提不满足：" + (g["note"] or "未塌缩条件版里不成立")
    else:
        su = orig["summary"]["A3"]
        head = "" if len(named) == len(su["scenes"]) and not su["scoped"] else f"在{zh_list(named)}上，"
        tail = f"（{g['note']}；原始版和未塌缩条件版都成立）" if g["state"] == "both" else ""
        cr["sentence"] = f"{head}这份优势不能只用一致性损失解释{tail}。"
    out["not_only_consistency_loss"] = cr
    # 补注三第 14、18(a) 条：§4.3 写法表第一行那句逐项的归因句也过 8.2.3，按 A3、A4 进入这一项比较的运行看
    out["attribution"] = {}
    tb, ctb = orig["two_by_two"], (cond or {}).get("two_by_two", {})
    for k, wr in (tb.get("writing") or {}).items():
        cw = (ctb.get("writing") or {}).get(k)
        row = dict(first_row_original=wr["first_row"], first_row_conditional=None if cw is None else cw["first_row"], sentence=wr["text"])
        main_o = orig["A1-A3"].get(k) if "reason" not in orig["A1-A3"] else None
        main_c = (cond or {}).get("A1-A3", {}).get(k)
        won = lambda r: bool(r and r.get("verdict") == "win" and r.get("formal"))   # noqa: E731
        if wr["first_row"] and not won(main_o):                         # §4.3 末条：A1 对 A3 在这一项没有胜出时不写“这一项的优势”
            row["sentence"] = "不写（A1 对 A3 在这一项没有胜出，§4.3 末条）；这一行的判定和数值照报"
            wr["text"] = row["sentence"]
        elif wr["first_row"]:
            gk = gate(status, {c: wr["scenes"] for c in ("A3", "A4")})
            row["gate"] = gk
            if gk["state"] == "both" and cw is not None and cw["first_row"] and won(main_c):
                row["sentence"] = wr["text"] + f"（{gk['note']}；原始版和未塌缩条件版都成立）"
            elif gk["state"] != "clean":
                why_ = gk["note"] if gk["state"] == "blocked" else gk["note"] + "；未塌缩条件版" + ("出不了" if cw is None else "里这一项不在第一行（或 A1 对 A3 没有胜出）")
                row["sentence"] = f"不写（§8.2.3 的前提不满足：{why_}）；判定和数值照出"
            wr["text"] = row["sentence"]                               # 输出里不留没过前提的那句
        out["attribution"][k] = row
    if name != "ID":
        return out
    # A5 闸门的肯定结论
    dws = [s for s in t.scenes if base(s) == DW]
    g5 = gate(status, {"A5": dws})
    out["A5_gate"] = {}
    for dim, r in orig.get("A5_gate", {}).items():
        ok = r["gate_passed"] and (g5["state"] == "clean" or (
            g5["state"] == "both" and bool(cond and cond.get("A5_gate", {}).get(dim, {}).get("gate_passed"))))
        out["A5_gate"][dim] = dict(gate_passed=bool(ok), text=r["text"] if ok or not r["gate_passed"] else
                                   ("没能排除（A5 有塌缩运行）" if g5["state"] == "both" else f"没能排除（{g5['note']}）"),
                                   note=g5["note"])
    # §8.3 的句子
    fam = orig["trend"]["family"]
    out["trend"] = {}
    for x, c in TREND_FAMILY:
        k = f"{x}-{c}"
        r, why = fam[k], []
        if r["judgeable"] and r["verdict_tau_m"] == "widen":
            for s in r["scenes"]:
                if not qualifies(t, absolute, x, s)["qualifies"]:
                    why.append(f"{x} 在{zh(s)}没有达标")
                gs = gate(status, {c: [s]})
                rc = (cond or {}).get("trend", {}).get("family", {}).get(k, {})
                if gs["state"] == "blocked" or (gs["state"] == "both" and not (
                        rc.get("verdict_tau_m") == "widen" and s in rc.get("scenes", [])
                        and rc["control_uses_action_at_shortest_T"][s]["holds"])):
                    why.append(f"{c} 在{zh(s)}不满足 §8.2.3（{gs['note'] or '条件版里不成立'}）")
                if not r["control_uses_action_at_shortest_T"][s]["holds"]:
                    why.append(f"{c} 在{zh(s)}最短的准入时长上没有显示用上了动作")
        both = None
        if k == "A1-A3" and fam["A1-A3"]["verdict_tau_m"] == "widen":
            both = fam["A2-A3"]["verdict_tau_m"] == "widen"
        text = trend_text((x, c), r, not why, "；".join(why), both)
        if r["judgeable"]:                                               # 补注二第 11 条：写明进入合并检验的场景
            out_sc = [s for s in t.scenes if s not in r["scenes"]]
            text = f"进入检验的场景：{zh_list(r['scenes'])}" + ("（全部）" if not out_sc else "；" + "；".join(
                f"{zh(s)}不能判（{r['per_scene'][s].get('reason')}）" for s in out_sc)) + "。" + text
        out["trend"][k] = dict(text=text, scenes=r["scenes"], mechanism_preconditions=not why if r.get("verdict_tau_m") == "widen" else None)
    return out


RUN_FIELDS = ("evaluation_source_sha256", "tool_sha256", "train_delivery_manifest_sha256", "eval_delivery_manifest_sha256", "train_consumer_sha256")
REF_FIELDS = ("evaluation_source_sha256", "tool_sha256")


def code_check(prov, runs, ref_scenes, law_scenes):
    """预登记补注七第 30 条 (c)(d)：一个判定用到的考卷答卷和判分输入必须出自同一版评测代码，这版代码还要和训练时的相同。
    prov = 判分输入阶段抄下来的出处（<表>/provenance.json）；runs = 这个判定用到的 (场景, 臂, 种子)；ref_scenes = 有全集参照的场景；
    law_scenes = 全部场景（定律子集的场景文件）。机械判法（从严）：每条运行五个字段都要有；evaluation_source_sha256、tool_sha256、
    train_consumer_sha256、train_delivery_manifest_sha256 在全部运行里相同；每条运行的 eval_delivery_manifest_sha256 等于它训练时的；
    全集参照、定律子集两类场景文件各自的 evaluation_source_sha256、tool_sha256 相同；落盘工具的摘要要有。拿不到的按不同处理。
    （第 30(b) 条允许“摘要不同但差异全在 R 之外”，那要逐文件的 MANIFEST，这里拿不到，按不同处理：只会少出判定。）
    → dict(consistent, problems, digests)。"""
    if not prov:
        return dict(consistent=False, problems=["没有出处记录（provenance.json）：拿不到按不同处理"], digests={})
    problems, seen = [], {f: {} for f in RUN_FIELDS}
    canon = lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False)        # noqa: E731
    for (s, arm, sd) in sorted(runs):
        name = f"{arm}/{s}/seed{sd}"
        e = (prov.get("runs") or {}).get(name)
        if e is None:
            problems.append(f"{name}：没有出处记录")
            continue
        lack = [f for f in RUN_FIELDS if e.get(f) is None]
        if lack:
            problems.append(f"{name}：缺 {'、'.join(lack)}")
        for f in RUN_FIELDS:
            if e.get(f) is not None:
                seen[f].setdefault(canon(e[f]), []).append(name)
        if e.get("eval_delivery_manifest_sha256") is not None and e.get("train_delivery_manifest_sha256") is not None \
                and canon(e["eval_delivery_manifest_sha256"]) != canon(e["train_delivery_manifest_sha256"]):
            problems.append(f"{name}：交卷时的代码和训练时的代码不同（eval_delivery_manifest_sha256 ≠ train_delivery_manifest_sha256）")
    for f in ("evaluation_source_sha256", "tool_sha256", "train_consumer_sha256", "train_delivery_manifest_sha256"):
        if len(seen[f]) > 1:
            groups = sorted(seen[f].values(), key=len)
            problems.append(f"各运行的 {f} 不全相同，共 {len(groups)} 种；和多数不同的运行：{'、'.join(x for g in groups[:-1] for x in g)}")
    for kind, scenes, zh_kind in (("reference", ref_scenes, "全集参照"), ("law_subset", law_scenes, "定律子集场景文件")):
        vals = {f: {} for f in REF_FIELDS}
        for s in sorted(scenes):
            e = (prov.get(kind) or {}).get(s)
            lack = list(REF_FIELDS) if e is None else [f for f in REF_FIELDS if e.get(f) is None]
            if lack:
                problems.append(f"{zh_kind} {zh(s)}：缺 {'、'.join(lack)}")
            for f in REF_FIELDS:
                if e is not None and e.get(f) is not None:
                    vals[f].setdefault(canon(e[f]), []).append(s)
        for f in REF_FIELDS:
            if len(vals[f]) > 1:
                problems.append(f"{zh_kind}各场景的 {f} 不全相同：" + "；".join("、".join(zh(x) for x in g) for g in vals[f].values()))
    if ((prov.get("score_inputs") or {}).get("tool_sha256")) is None:
        problems.append("判分输入落盘工具没有登记摘要（score_inputs.tool_sha256）")
    return dict(consistent=not problems, problems=problems,
                digests={f: (json.loads(next(iter(v))) if len(v) == 1 else None) for f, v in seen.items()})


def judge(tables, r_col=None, absolute=None, a6_dw_only=False, admission=None, pending=None, range_ok=None, provenance=None):
    """tables {表名: Table}（ID 必有；combo、extrap 可选，各自成表、各自 Holm，A5 不进留出段）。
    r_col {(场景, 臂, 种子): 数}；absolute {表名: Absolute 的 data}（每条运行每一项的原料，含替补）；admission {表名: {场景: {档: {维度: [格子]}}}}（给发散运行占位）；
    表的 diverged 可以是臂名，也可以是 (臂, 场景, 种子)；a6_dw_only = 最小版（A1 对 A6 只用双井，§8.4）。
    每张表：原始三个种子的分析（§2–§4 原样，键和 v1.0 相同）+ collapse（标注、敏感性表）+ conditional（有对照塌缩时的未塌缩条件版）
    + sentences（§8.1、§8.2.3、§8.3 之后能写的句子）。"""
    out = {}
    # 各张表的落盘工具摘要要相同；某张表自己缺记录只挡它自己（code_check 里记），不连累别的表
    score_tools = {json.dumps(v, sort_keys=True) for n in tables
                   for v in [(((provenance or {}).get(n) or {}).get("score_inputs") or {}).get("tool_sha256")] if v is not None}
    for name, t in tables.items():
        # pending {表名: [场景]}：设计上有、但全集参照还没到的场景（预登记 §9.3）。这张表的相对比较、“显著好于‘不动’”和 8.3 都不出
        # （先补；逐场景的抽样子流按全部场景的次序派生，少一个场景别的场景也对不上），定律子集上的过档结论照出
        wait = sorted((pending or {}).get(name, ()))
        design = sorted(set(t.scenes) | set(wait))
        dws = [s for s in design if base(s) == DW]
        scope = lambda arm, dws=dws, design=design: dws if (arm == "A5" or (arm == "A6" and a6_dw_only)) else design   # noqa: E731
        ab = (Absolute(absolute[name], scope, admission=(admission or {}).get(name), diverged=t.diverged, stopped=t.stopped)
              if (absolute or {}).get(name) is not None else None)
        if provenance is not None:
            # 补注七第 30 条：代码不一致不出正式判定，也不降成探索性照出。原始版和条件版各算一个判定（30(b)）：原始版（含逐运行的过档）
            # 只核原始三个种子的运行；条件版另核它选中的运行，不一致只挡条件版和靠它的 8.2.3 句子（补注八，方案负责线程 17:47 UTC）
            code = code_check(provenance.get(name), set(t.original().answers), t.scenes, design)
            if len(score_tools) > 1:
                code["problems"].append("各张表的判分输入落盘工具摘要不同（score_inputs.tool_sha256）"); code["consistent"] = False
            if not code["consistent"]:
                out[name] = dict(not_issued="代码不一致：这张表不出任何判定（预登记补注七第 30 条 (c)(d)）", code=code)
                continue
        tiers = tiers_block(ab, sorted(absolute[name]), scope) if ab is not None else None
        if wait:
            out[name] = dict(not_issued=f"{name} 表{zh_list(wait)}的全集参照还没有：这张表的相对比较、显著好于“不动”和 8.3 都不出，先补参照（预登记 §9.3）；过档结论照出",
                             pending_scenes=wait, absolute_tiers=tiers, **(dict(code=code) if provenance is not None else {}))
            continue
        o = t.original()
        status = run_status(t, r_col)
        res = judge_one(o, name, ab, a6_dw_only)
        arms = sorted({a for (_, a, _) in o.answers})
        res["collapse"] = dict(annotation=annotation(status, arms, t.scenes),
                               missing_r_col=sorted(f"{s}/{a}/seed{sd}" for (s, a, sd), v in status.items() if v is None))
        a6_only = DW if a6_dw_only else None
        sens = {"A1-A3": sensitivity(o, status, "A1", "A3"), "A1-A6": sensitivity(o, status, "A1", "A6", only=a6_only),
                "two_by_two": sensitivity(o, status, "A1", "A3", cell_arms=("A1", "A2", "A3", "A4"), fn=two_by_two)}
        if name == "ID":
            sens["A1-A5"] = sensitivity(o, status, "A1", "A5", dims=A5_FAMILY, only=DW)
        res["collapse"]["sensitivity"] = {k: v for k, v in sens.items() if v is not None}
        cond = None
        if any(v is True and k[1] in CONTROLS and k[2] in FORMAL_SEEDS for k, v in status.items()):
            cv, info, dropped = conditional_view(t, r_col)
            chosen = {k: v["selected"] for k, v in info.items() if v["complete"]}
            selection = {f"{a}/{s}": v for (a, s), v in info.items()}
            ccode = (code_check(provenance.get(name), set(o.answers) | {(s, a, sd) for (a, s), sds in chosen.items() for sd in sds}, t.scenes, design)
                     if provenance is not None else None)
            if ccode is not None and not ccode["consistent"]:                  # cond 留 None：finalize 里靠条件版的句子都写不成
                res["conditional"] = dict(not_issued="代码不一致：未塌缩条件版不出（预登记补注七第 30 条）；原始版照出，靠条件版的 8.2.3 句子不写",
                                          code=ccode, selection=selection)
            else:
                cab = ab.select(chosen) if ab is not None else None
                cond = judge_one(cv, name, cab, a6_dw_only)
                res["conditional"] = dict(cond, label="验证集筛选的未塌缩种子条件分析（不是对所有随机初始化的无条件结论；原始版照常报告，不被它顶替）",
                                          selection=selection, arms_not_in=sorted(dropped), **(dict(code=ccode) if ccode is not None else {}))
                for key, c in (("A1-A3", "A3"), ("A1-A6", "A6"), ("A1-A5", "A5")):   # 补注六第 28 条：有条件版时两份档位各报
                    if c not in dropped and key in res:
                        add_co_report(res[key], cab, "A1", c, key="tiers_conditional")
        res["sentences"] = finalize(name, o, res, cond, status, ab)
        res["absolute_tiers"] = tiers
        if provenance is not None:
            res["code"] = code
        ok_cells = (range_ok or {}).get(name)
        if ok_cells and any(set(ok_cells[s]) != set(t.admitted[s]) for s in ok_cells):   # §9.2 (ii)：去掉全集量程低的格子另报一份
            d = judge_one(o.view(o.answers, admitted={s: set(ok_cells.get(s, t.admitted[s])) for s in t.admitted}), name, None, a6_dw_only)
            res["descriptive_range_ok"] = dict(
                label="去掉全集量程低于 0.5 的准入格子后的同一套比较：只作描述，不作任何正式判定（预登记 §9.2 (ii)）",
                removed={s: sorted("|".join(map(str, k)) for k in set(t.admitted[s])-set(ok_cells[s])) for s in ok_cells},
                **{k: d[k] for k in ("A1-A3", "A1-A6", "A1-A5", "two_by_two") if k in d})
            for k in ("A1-A3", "A1-A6", "A1-A5"):
                for r in (res["descriptive_range_ok"].get(k) or {}).values():
                    if isinstance(r, dict):
                        r.pop("co_report", None)
        if a6_dw_only:
            for b in (res["sentences"]["better_dynamics"].get("A6", {}),):
                b["scope_note"] = "A6 只在双井上跑：结论一律带“在双井上”；最小版在单摆上没有更强动作注入方式的对照（§8.4）"
        out[name] = res
    return out

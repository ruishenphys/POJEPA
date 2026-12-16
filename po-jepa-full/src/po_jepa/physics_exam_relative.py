"""PEXAM6：物理考卷的 Stage 1 相对比较（规格 §12.5、§13、§14；预登记 unified-plan/stage-plan/2026-12-16_stage1-relative-judgement-prereg.md
v1.0 §2.2、§2.3、§3、§3.1、§4）。只评测，纯数值，不导入 torch。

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

import math

import numpy as np

from .physics_exam_tiers import CAP, DIMENSIONS

DRAWS = 2000
SEED = 20261215
ALPHA = .05
FORMAL_SEEDS = (1703, 1704, 1705)          # 预登记 §1：正式主张要这三个种子
CORE = ("accuracy", "causal")              # 预登记 §3.1：论文级“更好的动力学”的共同核心
A5_FAMILY = ("spatial", "temporal")        # 预登记 §3：A1 对 A5 只在 DW、族 = {空间泛化, 时间泛化}
DW = "double_well"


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

class Table:
    """一张考卷表（ID、combo 或 extrap）。
    answers[(场景, 臂, 种子)] = dict(ids=[n] 轨迹编号, cells={格子: (err[n], cnt[n])})；
    refs[场景] = dict(ids=[n], cells={格子: dict(floor=[n], static=[n], cnt=[n])})；admitted[场景] = 中档准入的格子集合；
    diverged = {臂, …}（训练发散，预登记 §4.3）。"""

    def __init__(self, name, answers, refs, admitted, diverged=()):
        self.name, self.answers, self.refs, self.admitted, self.diverged = name, answers, refs, admitted, set(diverged)
        self.problems = []
        self.scenes = sorted(refs)
        # §2.2：每个场景取所有臂、种子和参照都有的轨迹（升序）
        self.ids = {}
        for s in self.scenes:
            sets = [set(map(int, refs[s]["ids"]))]+[set(map(int, a["ids"])) for (sc, _, _), a in answers.items() if sc == s]
            common = set.intersection(*sets)
            if any(x != common for x in sets):
                self.problems.append(f"{s}：各臂、种子、参照的测试轨迹不完全相同，只用共同的 {len(common)} 条")
            self.ids[s] = sorted(common)
        self.weights = scene_draws({s: len(v) for s, v in self.ids.items()})

    def _pick(self, scene, ids, arr):
        idx = {int(t): i for i, t in enumerate(ids)}
        return np.asarray(arr, np.float64)[[idx[t] for t in self.ids[scene]]]

    def seeds(self, arm):
        return sorted({sd for (_, a, sd) in self.answers if a == arm})

    def scenes_of(self, arm):
        return sorted({s for (s, a, _) in self.answers if a == arm})

    def common_cells(self, scene, arms):
        """该场景中档准入、且参与比较的各臂各种子都有答卷的格子（§14：交集）。"""
        cells = set(self.admitted.get(scene, ()))
        for arm in arms:
            for sd in self.seeds(arm):
                a = self.answers.get((scene, arm, sd))
                cells &= set(a["cells"]) if a else set()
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
    scenes = [s for s in table.scenes if s in table.scenes_of(a) and s in table.scenes_of(b) and (only is None or base(s) == only)]
    if not scenes:
        return {}, "没有两臂都在的场景"
    arms = tuple(cell_arms or (a, b))
    out = {}
    for dim in dims:
        per_scene = {}
        for s in scenes:
            cells = {k for k in table.common_cells(s, arms) if k[0] == dim}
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
                        by_scene={s: v.mean(axis=0) for s, v in per_scene.items()})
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
        for name, v in (("structure", structure), ("loss", loss), ("interaction", full["lambda_LF"]-full["lambda_TF"])):
            lo, hi = np.quantile(v[1:], [.025, .975])
            est[name] = dict(merged=float(v[0]), ci95=[float(lo), float(hi)])
        out["estimates"][dim] = est
    dims_ok = sorted(common, key=DIMENSIONS.index)
    p = lambda d: float(np.mean(d["draws"] <= 0))            # noqa: E731
    # 功劳归属 A：交并检验，族 = 有格子的维度（§4.2）
    pa = {k: max(p(parts["sigma_L"][k]), p(parts["sigma_0"][k])) for k in dims_ok}
    ha = holm(pa)
    # σ_L、σ_0 各自（写法表 §4.3）、λ_LF（A1 胜 A2）、λ_TF 落后（A4 被拖垮）：都按 §2.3，族 = 本表全部维度
    single = {name: verdicts({k: parts[name][k] for k in dims_ok}) for name in ("sigma_L", "sigma_0", "lambda_LF", "lambda_TF")}
    for k in dims_ok:
        sign = all(x > 0 for x in parts["sigma_L"][k]["per_seed"]) and all(x > 0 for x in parts["sigma_0"][k]["per_seed"])
        dragged = single["lambda_TF"][k]["verdict"] == "lose" or "A4" in table.diverged
        passed = bool(sign and ha[k])
        out["dragged"][k] = dict(dragged=bool(dragged), lambda_TF_lose=single["lambda_TF"][k]["verdict"] == "lose",
                                 A4_diverged="A4" in table.diverged)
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
        out["writing"][k] = dict(sigma_L=single["sigma_L"][k]["verdict"], sigma_0=single["sigma_0"][k]["verdict"],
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


def judge(tables, a5_dw_only=True):
    """tables {表名: Table}（ID 必有；combo、extrap 可选，各自成表、各自 Holm，A5 不进留出段）。"""
    out = {}
    for name, t in tables.items():
        res = dict(trajectories={s: len(v) for s, v in t.ids.items()}, problems=t.problems)
        main = compare(t, "A1", "A3")
        res["A1-A3"] = main
        res["A1-A6"] = compare(t, "A1", "A6")
        if name == "ID":
            a5 = compare(t, "A1", "A5", dims=A5_FAMILY, only=DW)
            res["A1-A5"] = a5
            res["A5_gate"] = a5_gate(main, a5)
        res["two_by_two"] = two_by_two(t)
        res["paper_level"] = paper_level({"A1-A3": main, "A1-A6": res["A1-A6"]}, res["two_by_two"])
        out[name] = res
    return out

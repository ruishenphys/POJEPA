"""MON：训练中只记录、不改训练的三项监测（headroom 分析 §4 第 3 项；Codex AUDIT1 #4、#18；新结构排查 N7）。

1. 谱截断间隙（#4）：训练那一步里每次完整 Phi 实际求出的谱，在第 K 个和第 K+1 个特征值之间的间隙
   cutoff = λ_{K+1} − λ_K 和相对间隙 cutoff/λ_K。间隙接近 0 时截断可能拆开重根，结果依赖基底。
   取法是在这一步前后临时包住 model.spectrum.spectrum_for，原样转交、只读返回值里已有的 CPU float64 诊断，
   不多求一次谱、不碰随机数、不改返回值。每步都记，写进 updates/NNNN.json 的 spectral_cutoff。
2. 按参数分组的梯度（#18）：在已有的一致性梯度测量点（monitoring.consistency_interval，和 v6 的 share 同一次求导、
   同一批、同一套参数，不多做前向或反向）把三项梯度按 dynamics（动力学）、read_in（读入 p_in）、painter（画图部分）、
   readout（读出 p_out）分组，记各组的范数、两两夹角余弦、加权一致性占比，以及各项对合成梯度的贡献。
   写进 updates/NNNN.json 的 consistency_gradient.groups。
3. 一致性占比曲线：训练结束时把逐步的损失占比（weighted_time/total、weighted_space/total）、各测量点的梯度占比
   和分组量汇成 monitor-curves.json，report.json 里加 training_monitors 摘要；“过强”按 N7 登记的读法
   （预热后中位数超过 3ρ）只标记，不停训练。

口径说明（写进 monitor-curves.json）：
- 梯度测量沿用 v6 的时机：本步更新之后的参数、本步用过的那一批（和 consistency_gradient.share 相同），不是实际的
  AdamW 更新量；裁剪是整体等比缩放，不改占比和夹角。分段真值监督（segment_truth_weight > 0）那一项不在合成梯度里。
- 贡献 c_k = <a_k g_k, e>/|e|²，e = Σ_k a_k g_k，a_jepa = 1，a_time = λ_t·w(s)，a_space = λ_s·w(s)；同一组内三项之和为 1，
  负值表示和合成方向相反（冲突、抵消）。能量占比 = |e_组|²/|e|²，各组之和为 1。
"""

from __future__ import annotations

import json
import math
import statistics
from contextlib import contextmanager
from pathlib import Path

import torch

from po_jepa.runtime import cache, training

# 用 training.consistency_gradient_norms 量一致性梯度的条件（comparison.consistency_share 和 addon 的 else 分支）；
# 其余条件（TF、AC、transformer_consistency、koopman、po_jepa_rollout_sup）的梯度记录不变，不分组。
PO_GRADIENT_CONDITIONS = ("po_jepa_full", "po_jepa_no_consistency", "po_jepa_time_only", "po_jepa_space_only",
                          "fixed_fourier")
# 参数名前缀 → 组名；顺序就是记录里的顺序。不属于任何前缀的参数报错（新加参数时要先定归属）。
GROUPS = (("dynamics", "dynamics."), ("read_in", "p_in."), ("painter", "painter."), ("readout", "p_out."),
          ("coarse_head", "coarse_head."),   # METHOD 开关一的粗尺度头（关时没有这组参数，记录里也没有这一组）
          # CTX / CTX32：场景上下文编码器与调制模块（关时不建，记录里也没有这两组）。2026-12-20 Codex P2-fix3 P1：
          # 漏列时 ctx32 正式训练在第一个 consistency_interval 监测点报 "has no monitoring group" 退出
          ("scene_encoder", "scene_encoder."), ("scene_modulation", "scene_modulation."))
TERMS = ("jepa", "time", "space")
# 相对间隙低于这个值的样本单独计数（Codex 审核核实时用的门槛：真实特征上最小 2.3e-3）；只是描述性标记。
GAP_FLAG = 1e-3
# N7 登记的读法：一致性预热结束后，加权一致性梯度占比的中位数超过 ρ 的 3 倍记“一致性过强”；只记录。
TOO_STRONG_FACTOR = 3.
CURVES_FILE = "monitor-curves.json"
# time 一格记的是滚动监督损失（不是时间一致性）的条件：曲线照记，但不读“一致性过强”
ROLLOUT_TIME_CONDITIONS = ("po_jepa_rollout_sup",)


# ---------------------------------------------------------------- 1. 谱截断间隙

@contextmanager
def spectral_cutoff_observer(model):
    """临时包住 model.spectrum.spectrum_for，收集这段时间里每次求谱的 (网格高, 宽, K, λ_K, cutoff)。

    模型没有谱模块（TF、AC）时给 None。包装函数原样转交参数和返回值；退出时恢复原状（包括原来就有的实例属性）。
    """
    spectrum = getattr(model, "spectrum", None)
    if spectrum is None or not callable(getattr(spectrum, "spectrum_for", None)):
        yield None
        return
    records = []
    had_instance = "spectrum_for" in vars(spectrum)
    previous = vars(spectrum).get("spectrum_for")
    original = spectrum.spectrum_for

    def observed(source, grid, *, k, model_device):
        result = original(source, grid, k=k, model_device=model_device)
        cutoff = result.diagnostics.cutoff_gap
        records.append((grid.height, grid.width, k, result.eigenvalues_cpu[:, k-1].tolist(),
                        None if cutoff is None else cutoff.tolist()))
        return result

    object.__setattr__(spectrum, "spectrum_for", observed)
    try:
        yield records
    finally:
        if had_instance:
            object.__setattr__(spectrum, "spectrum_for", previous)
        else:
            object.__delattr__(spectrum, "spectrum_for")


def spectral_cutoff_record(records):
    """一步里收集到的求谱记录 → 按网格（"HxW"）汇总；没有谱模块时 None。

    每个网格：modes（K）、phi_calls（求谱次数）、samples（样本行数）；K < N 时另有 min/median_relative_gap
    （cutoff/λ_K，λ_K ≤ 0 的样本不进相对间隙、计入 nonpositive_lambda_k）、min_absolute_gap、below_flag
    （相对间隙 < GAP_FLAG 的样本数）；K = N 时没有截断，cutoff 为 None。
    """
    if records is None:
        return None
    grids = {}
    for height, width, k, lambda_k, cutoff in records:
        row = grids.setdefault(f"{height}x{width}", dict(modes=k, phi_calls=0, samples=0, _l=[], _c=[], _none=False))
        if row["modes"] != k:
            raise ValueError("one grid must use one mode count within a step")
        row["phi_calls"] += 1
        row["samples"] += len(lambda_k)
        if cutoff is None:
            row["_none"] = True
        else:
            row["_l"] += lambda_k
            row["_c"] += cutoff
    out = {}
    for key, row in grids.items():
        result = dict(modes=row["modes"], phi_calls=row["phi_calls"], samples=row["samples"])
        if row["_none"]:
            if row["_c"]:
                raise ValueError("cutoff gap present for some and absent for other calls on one grid")
            out[key] = dict(result, cutoff=None)
            continue
        relative = [c/l for c, l in zip(row["_c"], row["_l"]) if l > 0]
        result.update(min_absolute_gap=min(row["_c"]),
                      min_relative_gap=min(relative) if relative else None,
                      median_relative_gap=statistics.median(relative) if relative else None,
                      below_flag=sum(r < GAP_FLAG for r in relative), flag_threshold=GAP_FLAG,
                      nonpositive_lambda_k=len(row["_l"])-len(relative))
        out[key] = result
    return out


# ---------------------------------------------------------------- 2. 分组梯度

def group_of(name: str) -> str:
    for group, prefix in GROUPS:
        if name.startswith(prefix):
            return group
    raise ValueError(f"parameter {name} has no monitoring group")


def _ratio(numerator, denominator):
    return numerator/denominator if denominator > 0 else None


def combined_consistency(gradients: dict, a_time: float, a_space: float, grad_jepa: float) -> dict:
    """TIERB（Stage 1 相对判法预登记 v1.0 §4.3“A4 另报”，只记录、不进判定、不改训练）：两项一致性合起来相对 JEPA 的梯度比
    share_combined = ‖a_t·g_t + a_s·g_s‖ / ‖g_jepa‖（a_t = λ_t·w(s)，a_s = λ_s·w(s)，和 share 同一次求导、同一批、同一套参数、
    同一个预热系数），另记 cosine_time_space = <g_t, g_s>/(‖g_t‖‖g_s‖)（有一项梯度为 0 时 None）。
    gradients["time"]、gradients["space"] 是同序的逐参数梯度元组（None 视为零）；逐参数在 float64 里先合成再求范数（同
    gradient_groups 的 combined，不用 Gram 展开）。只有一项系数非零时 share_combined 就是那一项的 share（只差求和舍入）。
    grad_jepa 为 0 时 share_combined 为 None（和 share 相同）。"""
    energy = dot = time_square = space_square = 0.
    for g_time, g_space in zip(gradients["time"], gradients["space"], strict=True):
        g_time = None if g_time is None else g_time.double()
        g_space = None if g_space is None else g_space.double()
        if g_time is not None:
            time_square += float(g_time.square().sum())
        if g_space is not None:
            space_square += float(g_space.square().sum())
        if g_time is not None and g_space is not None:
            dot += float((g_time*g_space).sum())
        parts = [a*g for a, g in ((a_time, g_time), (a_space, g_space)) if g is not None and a != 0]
        if parts:
            energy += float(sum(parts).square().sum())
    return dict(share_combined=_ratio(math.sqrt(energy), grad_jepa),
                cosine_time_space=_ratio(dot, math.sqrt(time_square)*math.sqrt(space_square)))


def gradient_groups(names, gradients, coefficients) -> dict:
    """按组（及 all）算三项梯度的范数、两两余弦、加权一致性占比、对合成梯度 e 的贡献和 e 的能量占比。

    gradients[term] 与 names 同序，None 视为零；coefficients[term] 是该项在总损失里的系数 a_k（float）。
    全部在 float64 里算点积，结果是 Python float（分母为 0 时 None）。
    """
    members = {group: [] for group, _ in GROUPS}
    for index, name in enumerate(names):
        members[group_of(name)].append(index)
    members = {group: indices for group, indices in members.items() if indices}
    members["all"] = list(range(len(names)))

    def dot(a, b, indices):
        total = 0.
        for i in indices:
            x, y = gradients[a][i], gradients[b][i]
            if x is not None and y is not None:
                total += float((x.double()*y.double()).sum())
        return total

    def combined(indices):
        """Codex MON1 P2：逐参数先合成 e_i = Σ a_k g_{k,i}（float64）再求 ‖e‖² 和 <a_k g_k, e>；
        不用 Gram 展开相减（强抵消时会把非零的 e 舍成 0）。"""
        energy, project = 0., {k: 0. for k in TERMS}
        for i in indices:
            parts = {k: coefficients[k]*gradients[k][i].double() for k in TERMS
                     if gradients[k][i] is not None and coefficients[k] != 0}
            if not parts:
                continue
            e = sum(parts.values())
            energy += float(e.square().sum())
            for k, part in parts.items():
                project[k] += float((part*e).sum())
        return energy, project

    out = {}
    energy_all = None
    for group in [*[g for g, _ in GROUPS if g in members], "all"]:
        indices = members[group]
        gram = {(a, b): dot(a, b, indices) for i, a in enumerate(TERMS) for b in TERMS[i:]}
        g = lambda a, b: gram[(a, b) if (a, b) in gram else (b, a)]
        norm = {k: math.sqrt(max(g(k, k), 0.)) for k in TERMS}
        energy, project = combined(indices)
        row = dict(parameters=len(indices),
                   grad_norm={k: norm[k] for k in TERMS},
                   cosine={f"{a}_{b}": _ratio(g(a, b), norm[a]*norm[b]) for a, b in
                           (("jepa", "time"), ("jepa", "space"), ("time", "space"))},
                   share={k: _ratio(coefficients[k]*norm[k], norm["jepa"]) for k in ("time", "space")},
                   contribution={k: _ratio(project[k], energy) for k in TERMS},
                   combined_norm=math.sqrt(max(energy, 0.)))
        out[group] = row
        if group == "all":
            energy_all = energy
    for group, row in out.items():
        row["energy_share"] = _ratio(row["combined_norm"]**2, energy_all)
    return out


def share_record(norms: dict, loss_config, completed: int) -> dict:
    """和 comparison.consistency_share 相同的记录（同一公式、同键）。"""
    scale = training.consistency_warmup_scale(loss_config, completed)
    weights = dict(time=loss_config.time_weight, space=loss_config.space_weight)
    return dict(**norms, warmup_scale=scale,
        share={k: w*scale*norms["grad_"+k]/norms["grad_jepa"] if norms["grad_jepa"] > 0 else None for k, w in weights.items()})


def consistency_record(condition, model, batch, loss_config, completed, *, interval, fallback):
    """run_prepared_condition 每步调用：PO 类在测量步返回 v6 的 share 记录另加 groups；其余条件原样交给 fallback
    （comparison.consistency_share）。测量步和 v6 相同（completed % interval == 0），非测量步返回 None。"""
    if condition not in PO_GRADIENT_CONDITIONS:
        return fallback(condition, model, batch, loss_config, completed)
    if completed % interval:
        return None
    norms, names, gradients = training.consistency_gradients(model, batch, loss_config=loss_config,
                                                             step=max(completed-1, 0))
    record = share_record(norms, loss_config, completed)
    scale = record["warmup_scale"]
    coefficients = dict(jepa=1., time=float(loss_config.time_weight)*scale, space=float(loss_config.space_weight)*scale)
    # TIERB：两项合起来的占比，按原始目标梯度（和上面的 share 同口径；painter stop 时也不套路由）
    record.update(combined_consistency(gradients, coefficients["time"], coefficients["space"], norms["grad_jepa"]))
    if getattr(loss_config, "painter_consistency", "pass") == "stop":
        # METHOD 开关二（Codex METHOD1b P2）：实际训练里画图部分不拿两项一致性的梯度。groups 记应用这条路由后的有效梯度
        # （画图部分参数的 time、space 梯度置零），groups_objective 另记三项目标的原始梯度；上面的 share 仍是原始目标梯度的范数
        record["gradient_routing"] = "painter_consistency_stop"
        record["groups_objective"] = gradient_groups(names, gradients, coefficients)
        effective = {k: tuple(None if k != "jepa" and name.startswith("painter.") else g for name, g in zip(names, grads))
                     for k, grads in gradients.items()}
        record["groups"] = gradient_groups(names, effective, coefficients)
    else:
        record["groups"] = gradient_groups(names, gradients, coefficients)
    return record


# ---------------------------------------------------------------- 3. 曲线和摘要

def _update_rows(output: Path):
    """updates/*.json 按步数（整数）排序读出（文件名过万变五位，不能按字典序）。"""
    paths = sorted((Path(output)/"updates").glob("*.json"), key=lambda p: int(p.stem))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def monitor_curves(output, condition, loss_config, rho, terms) -> dict:
    """读本条件全部更新记录，写 monitor-curves.json，返回 report.json 里的 training_monitors 摘要。

    terms 是要读“过强”的一致性项（comparison.monitored_consistency_terms，和一致性监控看同几项；没有就是空）。"""
    rows = _update_rows(output)
    loss_share, gradient, spectral = [], [], []
    for row in rows:
        step = row["completed_updates"]
        losses = row.get("losses") or {}
        total = losses.get("total")
        loss_share.append(dict(step=step, **{k: (losses.get("weighted_"+k)/total
            if total and losses.get("weighted_"+k) is not None else None) for k in ("time", "space")}))
        record = row.get("consistency_gradient")
        if record:
            groups = record.get("groups") or {}
            gradient.append(dict(step=step, warmup_scale=record.get("warmup_scale"), share=record.get("share"),
                share_combined=record.get("share_combined"),   # TIERB：没记这个键的条件（算不出）为 None
                groups={g: dict(energy_share=v["energy_share"], share=v["share"], cosine=v["cosine"],
                                contribution=v["contribution"]) for g, v in groups.items()}))
        cutoff = row.get("spectral_cutoff")
        if cutoff:
            gaps = [v["min_relative_gap"] for v in cutoff.values() if v.get("min_relative_gap") is not None]
            spectral.append(dict(step=step, min_relative_gap=min(gaps) if gaps else None,
                                 below_flag=sum(v.get("below_flag", 0) for v in cutoff.values()),
                                 samples=sum(v["samples"] for v in cutoff.values() if "below_flag" in v)))
    warm = [r for r in gradient if r["step"] >= loss_config.consistency_warmup_updates]
    terms = list(terms)
    # Codex MON1 P2：po_jepa_rollout_sup 的 time 一格是有真值的滚动监督 L_roll，不是时间一致性，不做 N7 读法
    time_term = "rollout_supervision" if condition in ROLLOUT_TIME_CONDITIONS else "time_consistency"
    if time_term != "time_consistency":
        terms = [k for k in terms if k != "time"]
    median_share = {k: _median(r["share"][k] for r in warm if r["share"]) for k in terms}
    consistency = dict(measurements=len(warm), rho=rho, too_strong_factor=TOO_STRONG_FACTOR, median_share=median_share,
        median_share_combined=_median(r["share_combined"] for r in warm),   # TIERB：同一批测量点；全是 None 时 None
        too_strong={k: (v > TOO_STRONG_FACTOR*rho if v is not None and rho is not None else None)
                    for k, v in median_share.items()},
        median_loss_share={k: _median(r[k] for r in loss_share if r["step"] >= loss_config.consistency_warmup_updates)
                           for k in ("time", "space")})
    group_names = sorted({g for r in warm for g in r["groups"]})
    groups = {g: dict(median_energy_share=_median(r["groups"][g]["energy_share"] for r in warm if g in r["groups"]),
                      median_share={k: _median(r["groups"][g]["share"][k] for r in warm if g in r["groups"]) for k in terms},
                      median_contribution={k: _median(r["groups"][g]["contribution"][k] for r in warm if g in r["groups"])
                                           for k in TERMS})
              for g in group_names}
    gaps = [r["min_relative_gap"] for r in spectral if r["min_relative_gap"] is not None]
    spectral_summary = None if not spectral else dict(steps=len(spectral), flag_threshold=GAP_FLAG,
        min_relative_gap=min(gaps) if gaps else None, median_step_min_relative_gap=_median(gaps),
        steps_below_flag=sum(r["below_flag"] > 0 for r in spectral),
        samples_below_flag=sum(r["below_flag"] for r in spectral), samples=sum(r["samples"] for r in spectral))
    summary = dict(curves_file=CURVES_FILE, time_term=time_term, consistency=consistency, gradient_groups=groups or None,
                   spectral_cutoff=spectral_summary)
    cache._write_json(Path(output)/CURVES_FILE, dict(condition=condition, summary=summary,
        notes=["gradient measured after the update on the same batch (v6 timing); not the AdamW update",
               "contribution c_k = <a_k g_k, e>/|e|^2 with e = sum_k a_k g_k; segment-truth term excluded",
               "too_strong is the registered N7 reading (median share > 3 rho after warmup); training is not stopped",
               "time_term names what the 'time' slot holds; for rollout_supervision it is the supervised rollout loss "
               "and is excluded from the too_strong reading"],
        loss_share=loss_share, gradient=gradient, spectral_cutoff=spectral))
    return summary

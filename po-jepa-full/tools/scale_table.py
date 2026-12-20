"""规模阶梯的参数表（SCALE，2026-12-04）：按 configs/train/scale.yaml 在 CPU 上真的构造每一档的主结构和同规模 TF，逐模块计数。

  python tools/scale_table.py                 # Markdown 表（运行包、任务单里的参数数都由它生成，不手抄）
  python tools/scale_table.py --json          # 同样的内容，JSON
  python tools/scale_table.py --english       # 英文表头（SCALE_LADDER_RUNBOOK.md 里那张表，测试核对逐字相同）
  python tools/scale_table.py --action-response on   # B1 动作响应通道开着的主结构（画图部分多 Linear_S、前馈按档削减，docs/segments/B1.md）
  python tools/scale_table.py --jepa-wm             # TIERB：各档按档放大的 JEPA-WM（comparison.choose_jepa_wm），现结构的根
  python tools/scale_table.py --jepa-wm --formal    # 同上，Stage 1 正式方法的根（--structure lf --space-structure inv-nyq）
  python tools/scale_table.py --dino-wm [--formal]  # TIERDW：各档按档放大的 DINO-WM（comparison.choose_wm），同上两个根

主结构是 K16c + 读入读出互逆 b + 限放大结构 be（带画图部分）；TF 按 comparison.choose_architecture 的同一条规则（三个预登记前馈候选里
取参数差最小的，必须在 1% 以内）。只构造模型、不读数据、不训练，几秒钟。base 行是现在的 22.8 万规模（不设 --scale 时的协议）。
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

MAIN_STRUCTURE = dict(PO_JEPA_PROTOCOL="v7", PO_JEPA_DATASET="van_der_pol:2000", PO_JEPA_UPDATES="20000",
                      PO_JEPA_TEMPORAL_PARTITION="dyadic", PO_JEPA_READOUT_INIT="xavier", PO_JEPA_MODES="16",
                      PO_JEPA_COMPLEMENT="shared", PO_JEPA_READOUT_INVERSE="b", PO_JEPA_BOUNDED_EXPANSION="be")
OTHER_SWITCHES = ("PO_JEPA_TIME_WEIGHT_SCALE", "PO_JEPA_SPACE_WEIGHT_SCALE", "PO_JEPA_SPECTRAL_CAP", "PO_JEPA_DAMPING_FLOOR",
                  "PO_JEPA_SEGMENT_TRUTH", "PO_JEPA_SEED", "PO_JEPA_ACTION_RESPONSE", "PO_JEPA_LR_DIVISOR",
                  "PO_JEPA_CONSISTENCY_WEIGHTS_FROM", "PO_JEPA_CONSISTENCY_NORMALIZATION", "PO_JEPA_COMPLEMENT_EIGENVALUE",
                  "PO_JEPA_STRUCTURE", "PO_JEPA_ACTION_TRANSPORT",
                  "PO_JEPA_MULTIRES_JEPA", "PO_JEPA_SPACE_STRUCTURE",
                  "PO_JEPA_SCENE_CONTEXT", "PO_JEPA_TIME_INPUT", "PO_JEPA_EXPANSION_BUDGET_RULE")   # CTX（混合数据在 import 时读，工具进程里不设）


def rows(action_response=None):
    """每档一行：档位、PO 总数和逐模块、画图部分规格、动力学宽度、TF 规格和参数数、相对差。只在本进程里设环境变量（工具单独运行）。
    action_response="on"/"noprop"：B1 动作响应通道开着的主结构（不给时和以前逐字相同）。"""
    from po_jepa.runtime import checks, comparison
    out = []
    for scale in checks.SCALES:
        os.environ.update(MAIN_STRUCTURE, PO_JEPA_SCALE=scale)
        for name in OTHER_SWITCHES:
            os.environ.pop(name, None)
        if action_response is not None:
            os.environ["PO_JEPA_ACTION_RESPONSE"] = action_response
        protocol = checks.load_protocol()
        choice = comparison.choose_architecture()
        model = checks.build_full_model(protocol, comparison.torch.device("cpu"))
        modules = choice["po_modules"]
        out.append(dict(scale=scale, po_parameters=choice["po_parameters"], po_modules=modules,
                        painter_share=modules["painter"]/choice["po_parameters"],
                        dynamic_dim=protocol["model"]["dynamics"]["dynamic_dim"],
                        dynamics_widths={k: protocol["model"]["dynamics"][k] for k in ("condition_width", "query_dim",
                                         "spectral_bias_width", "spatial_bias_width", "action_hidden_width")},
                        painter={k: model.painter_spec[k] for k in ("width", "layers", "heads", "feedforward")},
                        transformer={k: choice["selected"][k] for k in ("width", "heads", "layers", "feedforward")},
                        transformer_parameters=choice["transformer_parameters"], relative_difference=choice["relative_difference"],
                        matched=choice["matched"], candidates=[r["spec"]["feedforward"] for r in choice["candidates"]]))
    return out


FORMAL_ROOT = dict(PO_JEPA_STRUCTURE="lf", PO_JEPA_SPACE_STRUCTURE="inv-nyq")   # TIERB：Stage 1 正式方法的根


def jepa_wm_rows(formal=False, condition="jepa_wm_small"):
    """TIERB：每个档位一行：PO 参数数（对应根）、JEPA-WM 选中的宽×层（头）和前馈隐层宽、三个候选的参数数、选中的参数数和相对差。
    规则同 comparison.choose_wm（宽、头、层取同档 TF，前馈按参数差最小，≤ 1%）。基础规模不放大（ac_baseline.JEPA_WM_SMALL），不列。
    TIERDW：condition="dino_wm_small" 时出 DINO-WM 的同一张表（键名 jepa_wm、jepa_wm_parameters 不改，JSON 读者不用变）。"""
    from po_jepa.runtime import checks, comparison
    out = []
    for scale in checks.SCALES[1:]:
        os.environ.update(MAIN_STRUCTURE, PO_JEPA_SCALE=scale)
        for name in OTHER_SWITCHES:
            os.environ.pop(name, None)
        if formal:
            os.environ.update(FORMAL_ROOT)
        chosen = comparison.choose_wm(condition)
        spec = chosen["selected"]
        out.append(dict(scale=scale, root="lf+inv-nyq" if formal else "be", condition=condition, po_parameters=chosen["po_parameters"],
                        jepa_wm=dict(width=spec["width"], layers=spec["depth"], heads=spec["heads"], mlp_hidden=chosen["mlp_hidden"]),
                        candidates={r["mlp_hidden"]: r["parameters"] for r in chosen["candidates"]},
                        jepa_wm_parameters=chosen["transformer_parameters"], relative_difference=chosen["relative_difference"],
                        matched=chosen["matched"]))
    return out


def jepa_wm_markdown(table) -> str:
    name = "DINO-WM" if table and table[0].get("condition") == "dino_wm_small" else "JEPA-WM"
    lines = [f"| 档位 | 根 | 我们（PO）总参数 | {name} 宽×层（头，前馈隐层） | 三个候选的参数数 | {name} 参数 | 差 |",
             "|---|---|---|---|---|---|---|"]
    for r in table:
        w = r["jepa_wm"]
        candidates = "，".join(f"{h}: {n:,}" for h, n in r["candidates"].items())
        lines.append(f"| {r['scale']} | {r['root']} | {r['po_parameters']:,} | {w['width']}×{w['layers']}（{w['heads']}，{w['mlp_hidden']}） "
                     f"| {candidates} | {r['jepa_wm_parameters']:,} | {r['relative_difference']:.2%} |")
    return "\n".join(lines)


def markdown(table, english=False) -> str:
    if english:
        lines = ["| Tier | Ours (PO) total | dynamics / read-in / read-out bias / painter | painter share | latent width "
                 "| painter width×layers (heads, ff) | same-scale TF width×layers (heads, ff) | TF total | difference |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for r in table:
            m, p, t = r["po_modules"], r["painter"], r["transformer"]
            lines.append(f"| {r['scale']} | {r['po_parameters']:,} | {m['dynamics']:,} / {m['p_in']:,} / {m['p_out']:,} / {m['painter']:,} "
                         f"| {r['painter_share']:.1%} | {r['dynamic_dim']} | {p['width']}×{p['layers']} ({p['heads']}, {p['feedforward']}) "
                         f"| {t['width']}×{t['layers']} ({t['heads']}, {t['feedforward']}) | {r['transformer_parameters']:,} "
                         f"| {r['relative_difference']:.2%} |")
        return "\n".join(lines)
    lines = ["| 档位 | 我们（PO）总参数 | 动力学 / 读入 / 读出偏置 / 画图部分 | 画图部分占比 | 潜在宽 | 画图部分 宽×层（头，前馈） "
             "| 同规模 TF 宽×层（头，前馈） | TF 参数 | 差 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        m, p, t = r["po_modules"], r["painter"], r["transformer"]
        lines.append(f"| {r['scale']} | {r['po_parameters']:,} | {m['dynamics']:,} / {m['p_in']:,} / {m['p_out']:,} / {m['painter']:,} "
                     f"| {r['painter_share']:.1%} | {r['dynamic_dim']} | {p['width']}×{p['layers']}（{p['heads']}，{p['feedforward']}） "
                     f"| {t['width']}×{t['layers']}（{t['heads']}，{t['feedforward']}） | {r['transformer_parameters']:,} "
                     f"| {r["relative_difference"]:.2%} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", action="store_true")
    p.add_argument("--english", action="store_true")
    p.add_argument("--action-response", choices=("on", "noprop"), default=None)
    p.add_argument("--jepa-wm", action="store_true", help="TIERB：改出按档放大的 JEPA-WM 表")
    p.add_argument("--dino-wm", action="store_true", help="TIERDW：改出按档放大的 DINO-WM 表")
    p.add_argument("--formal", action="store_true", help="TIERB：和 --jepa-wm 或 --dino-wm 一起用，按 Stage 1 正式方法的根（lf + inv-nyq）算")
    a = p.parse_args(argv)
    if a.jepa_wm and a.dino_wm:
        p.error("--jepa-wm 和 --dino-wm 一次只出一张表")
    if a.formal and not (a.jepa_wm or a.dino_wm):
        p.error("--formal 只和 --jepa-wm 或 --dino-wm 一起用")
    if a.jepa_wm or a.dino_wm:
        if a.action_response or a.english:
            p.error("--jepa-wm、--dino-wm 不和 --action-response、--english 一起用")
        table = jepa_wm_rows(a.formal, "dino_wm_small" if a.dino_wm else "jepa_wm_small")
        sys.stdout.write((json.dumps(table, ensure_ascii=False, indent=1) if a.json else jepa_wm_markdown(table))+"\n")
        return 0 if all(r["matched"] for r in table) else 1
    table = rows(a.action_response)
    sys.stdout.write((json.dumps(table, ensure_ascii=False, indent=1) if a.json else markdown(table, a.english))+"\n")
    return 0 if all(r["matched"] for r in table) else 1


if __name__ == "__main__":
    raise SystemExit(main())

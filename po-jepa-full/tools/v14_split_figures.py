"""V14-split figures and tables from the dry-run outputs (tools/v14_split_weakest_corner.py, tools/v14_split_design_scan.py).
Usage: python tools/v14_split_figures.py RUN_DIR DESIGN_DIR OUT_DIR"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SIGMAS = (1., 2.3, 4.)
SCENES = ("tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks", "push_one_puck_of_many")
SHORT = {"tilt_single_puck": "运动学①单盘", "tilt_many_pucks": "运动学③多盘", "push_single_puck": "牛顿①单盘",
         "push_all_pucks": "牛顿②都推", "push_one_puck_of_many": "牛顿③推一个"}
CLASSES = ("A", "A0", "B", "E")


def segment_table(seg):
    rows = {}
    for sig in SIGMAS:
        d = defaultdict(lambda: [0, 0, 0])
        for r in seg:
            k = (r["scene"], r["cls"])
            if r["static"]:
                d[k][2] += 1
                continue
            d[k][0] += 1; d[k][1] += r["effect"] >= 3*sig
        rows[sig] = {f"{s}|{c}": {"moving": d[(s, c)][0], "pass": d[(s, c)][1]/max(d[(s, c)][0], 1), "static": d[(s, c)][2]}
                     for s in SCENES for c in CLASSES}
    return rows


def exam_table(ex):
    out = {}
    for sig in SIGMAS:
        for s in SCENES:
            for H in (8, 16):
                rr = [r for r in ex if r["scene"] == s and r["H"] == H]
                out[f"{sig}|{s}|{H}"] = {"position": float(np.mean([r["position"] >= 10*sig for r in rr])),
                                          "response": float(np.mean([r["response"] >= 10*sig for r in rr])), "n": len(rr)}
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
    run, design, out = (Path(a) for a in sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True)
    seg = [r for r in json.loads((run/"segments.json").read_text()) if not r.get("timeout")]
    timeouts = [r for r in json.loads((run/"segments.json").read_text()) if r.get("timeout")]
    ex = [r for r in json.loads((run/"exam_windows.json").read_text()) if not r.get("timeout")]
    st, et = segment_table(seg), exam_table(ex)
    (out/"tables.json").write_text(json.dumps({"segments": {str(k): v for k, v in st.items()}, "exam": et,
                                               "segment_timeouts": timeouts}, indent=1, ensure_ascii=False))
    # fig2: segment pass rates at the weakest corner, sigma = 2.3, with static shares
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(SCENES)); w = .2
    for j, c in enumerate(CLASSES):
        axes[0].bar(x+(j-1.5)*w, [st[2.3][f"{s}|{c}"]["pass"] for s in SCENES], w, label=f"{c} 类")
        tot = [st[2.3][f"{s}|{c}"]["moving"]+st[2.3][f"{s}|{c}"]["static"] for s in SCENES]
        axes[1].bar(x+(j-1.5)*w, [st[2.3][f"{s}|{c}"]["static"]/max(t, 1) for s, t in zip(SCENES, tot)], w, label=f"{c} 类")
    axes[0].axhline(.9, color="k", ls="--", lw=1); axes[0].text(4.45, .91, "90% 线", ha="right")
    axes[0].set_title("最弱参数角（现参数）：动作后果 ≥ 3σ 的动作段占比（σ=2.3，只算推得动的段）")
    axes[1].set_title("同一批：推力低于静摩擦门槛、冰球根本不动的动作段占比")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([SHORT[s] for s in SCENES]); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"fig2_corner_segments_now.png", dpi=110); plt.close(fig)
    # fig3: design scan, u_min(L) per configuration, sigma = 2.3, both couplings
    dz = json.loads((design/"design_scan.json").read_text())
    L = dz["lengths"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for k, (label, row) in enumerate(dz["configs"].items()):
        for ax, mode, name in ((axes[0], "gravity", "运动学（倾斜，a = g0·u）"), (axes[1], "push0", "牛顿（推力，a = F0·u/m，m = 2）")):
            um = row[mode]["u_min"]["2.3"]
            ax.plot(L, [np.nan if v is None else v for v in um], "o-", label=label, color=f"C{k}")
            ax.set_title(f"{name}\n最弱角 u_min(L)（σ=2.3，90% 状态 ≥ 3σ）\n缺点 = 0.707 也推不出", fontsize=10)
        axes[2].bar(k, max(v["p95"] for v in row["speed"].values()), color=f"C{k}", label=label)
        axes[2].bar(k, max(v["p99"] for v in row["speed"].values()), color=f"C{k}", alpha=.35)
    for ax in axes[:2]:
        ax.set_xlabel("推力长度 L（tick）"); ax.set_ylabel("|u|"); ax.set_ylim(0, .75); ax.axhline(.707, color="gray", lw=.8)
        ax.legend(fontsize=7)
    axes[2].set_title("普通轨迹每 tick 位移（五个场景里最大的）\n实色 = 95 分位，浅色 = 99 分位（像素）")
    axes[2].set_xticks(range(len(dz["configs"]))); axes[2].set_xticklabels([c.split()[0] for c in dz["configs"]])
    fig.tight_layout(); fig.savefig(out/"fig3_design_scan.png", dpi=110); plt.close(fig)
    # fig4: exam windows reaching 10 sigma (ordinary trajectories, current physics)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, q in zip(axes, ("position", "response")):
        for j, H in enumerate((8, 16)):
            for k, sig in enumerate(SIGMAS):
                ax.bar(x+(j*3+k-2.5)*.13, [et[f"{sig}|{s}|{H}"][q] for s in SCENES], .13,
                       label=f"H={H}, σ={sig}", color=f"C{j}", alpha=(.4, .7, 1.)[k])
        ax.axhline(.9, color="k", ls="--", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([SHORT[s] for s in SCENES]); ax.set_ylim(0, 1.05)
        ax.set_title({"position": "考卷位置题：真实位移 ≥ 10σ 的窗口占比（现参数，普通轨迹）",
                      "response": "考卷响应题：换一段动作后的差 ≥ 10σ 的窗口占比"}[q])
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(out/"fig4_exam_windows_now.png", dpi=110); plt.close(fig)
    # fig5: the calibrated candidates (V14-core tool): corner segments, exam cells, per-tick displacement, sigma = 2.3
    checks = {c: json.loads(p.read_text()) for c in ("C1", "C3", "C4") if (p := design.parent/"v14s_cal"/f"checks_{c}.json").exists()}
    if checks:
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
        cells = ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")
        names = {"C1": "C1 增益×2", "C3": "C3 增益×1.5、耗散减半（推荐）", "C4": "C4 增益×2、耗散减半"}
        for k, (c, r) in enumerate(checks.items()):
            for j, fam in enumerate(("tilt", "push")):
                x2 = r[fam]["2.3"]
                axes[j].bar(np.arange(4)+(k-1)*.27, [x2["exam_train"][cl]["pass"] for cl in cells], .27, label=names[c])
                axes[2].bar(k*2+j, x2["dg6_train"]["p99"], color=f"C{k}", alpha=1. if j == 0 else .5)
        for j, t in enumerate(("运动学（倾斜）", "牛顿（推力）")):
            axes[j].axhline(.9, color="k", ls="--", lw=1); axes[j].set_ylim(0, 1)
            axes[j].set_xticks(range(4)); axes[j].set_xticklabels(["位置 H=8", "位置 H=16", "响应 H=8", "响应 H=16"])
            axes[j].set_title(f"{t}：考卷窗口过 10σ 的占比（σ=2.3，1500 条）"); axes[j].legend(fontsize=8)
        axes[2].axhline(64, color="r", ls="--", lw=1); axes[2].text(5.5, 65, "可读上限提示 64", ha="right", color="r")
        axes[2].set_xticks(range(6)); axes[2].set_xticklabels(["C1 倾斜", "C1 推力", "C3 倾斜", "C3 推力", "C4 倾斜", "C4 推力"])
        axes[2].set_title("单 tick 位移 99 分位（像素）")
        fig.tight_layout(); fig.savefig(out/"fig5_candidates.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()

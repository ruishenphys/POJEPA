"""V14-split report figures (dry run, not formal results).

fig5_candidates.png   calibrated candidates C1 / C3 / C4 / C5 (vectorized one-puck model, sigma = 2.3): exam cells and DG6
fig6_before_after.png production model at the weakest corner: C0 (v1.3 schedule) vs C3 (v1.4 schedule), per scene
fig7_wall_hang.png    the stuck trajectory (tilt_single_puck id 30053 at the corner, C3): per-tick wall time and the path

Usage: PYTHONPATH=src python tools/v14_split_report_figs.py OUT_DIR CAL_DIR RUN_C0 RUN_C3
"""
import json
import signal
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from po_jepa.physlaw import schedule as S, textbook_m2 as T  # noqa: E402

FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
if Path(FONT).exists():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False
SIGMA = 2.3
LINE_SEG, LINE_EXAM = 3*SIGMA, 10*SIGMA
SCENES = ("tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks", "push_one_puck_of_many")
SHORT = {"tilt_single_puck": "倾斜·单盘", "tilt_many_pucks": "倾斜·多盘", "push_single_puck": "推·单盘",
         "push_all_pucks": "推·全部", "push_one_puck_of_many": "推·其一"}


def fig5(out, cal):
    checks = {c: json.loads((cal/f"checks_{c}.json").read_text()) for c in ("C1", "C3", "C4", "C5") if (cal/f"checks_{c}.json").exists()}
    names = {"C1": "C1 增益×2", "C3": "C3 增益×1.5、耗散减半（推荐）", "C4": "C4 增益×2、耗散减半",
             "C5": "C5 增益×2、几乎无耗散、去掉 C 类"}
    cells = ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    w = .2
    for k, (c, r) in enumerate(checks.items()):
        for j, fam in enumerate(("tilt", "push")):
            x2 = r[fam]["2.3"]
            axes[j].bar(np.arange(4)+(k-1.5)*w, [x2["exam_train"][cl]["pass"] for cl in cells], w, label=names[c], color=f"C{k}")
            axes[2].bar(k*2+j, x2["dg6_train"]["p99"], color=f"C{k}", alpha=1. if j == 0 else .5)
    for j, t in enumerate(("运动学（倾斜）", "牛顿（推力）")):
        axes[j].axhline(.9, color="k", ls="--", lw=1); axes[j].set_ylim(0, 1)
        axes[j].set_xticks(range(4)); axes[j].set_xticklabels(["位置 H=8", "位置 H=16", "响应 H=8", "响应 H=16"])
        axes[j].set_title(f"{t}：考卷窗口过 10σ 的占比（σ=2.3）"); axes[j].legend(fontsize=7, loc="lower right")
    axes[2].axhline(64, color="r", ls="--", lw=1); axes[2].text(7.5, 65, "可读上限提示 64", ha="right", color="r")
    axes[2].set_xticks(range(2*len(checks)))
    axes[2].set_xticklabels([f"{c} {f}" for c in checks for f in ("倾斜", "推力")], fontsize=8)
    axes[2].set_title("单 tick 位移 99 分位（像素；深色倾斜、浅色推力）")
    fig.tight_layout(); fig.savefig(out/"fig5_candidates.png", dpi=110); plt.close(fig)


def fig6(out, run0, run3):
    s0 = [r for r in json.loads((run0/"segments.json").read_text()) if "timeout" not in r]
    s3 = [r for r in json.loads((run3/"segments.json").read_text()) if "timeout" not in r]
    e0 = [r for r in json.loads((run0/"exam_windows.json").read_text()) if "H" in r]
    e3 = [r for r in json.loads((run3/"exam_windows.json").read_text()) if "H" in r]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    x = np.arange(len(SCENES))
    for k, (lab, rows, cond) in enumerate((("C0 现状（v1.3 排程，全部段）", s0, lambda r: True),
                                          ("C3（v1.4 排程，全部段）", s3, lambda r: True),
                                          ("C3（v1.4 排程，只算完整窗口）", s3, lambda r: r["full"]))):
        p, st = [], []
        for sc in SCENES:
            rr = [r for r in rows if r["scene"] == sc and cond(r)]
            p.append(np.mean([r["effect"] >= LINE_SEG for r in rr]) if rr else np.nan)
            st.append(np.mean([r["static"] for r in rr]) if rr else np.nan)
        axes[0].bar(x+(k-1)*.27, p, .27, label=lab)
        axes[1].bar(x+(k-1)*.27, st, .27, label=lab)
    axes[0].axhline(.9, color="k", ls="--", lw=1); axes[0].set_ylim(0, 1.05)
    axes[0].set_title("最弱角：推力段反事实效果 ≥ 3σ (6.9 px) 的占比")
    axes[1].set_title("最弱角：推力段推不动（静摩擦顶住）的占比")
    for k, (lab, rows) in enumerate((("C0", e0), ("C3", e3))):
        for j, (q, H) in enumerate((("position", 8), ("position", 16), ("response", 8), ("response", 16))):
            v = [r[q] for r in rows if r["H"] == H and r.get(q) is not None]
            axes[2].bar(j+(k-.5)*.4, np.mean(np.array(v) >= LINE_EXAM), .4, color=f"C{k*2}", label=lab if j == 0 else None)
    axes[2].axhline(.9, color="k", ls="--", lw=1); axes[2].set_ylim(0, 1)
    axes[2].set_xticks(range(4)); axes[2].set_xticklabels(["位置 H=8", "位置 H=16", "响应 H=8", "响应 H=16"])
    axes[2].set_title("训练框：考卷窗口过 10σ (23 px) 的占比，5 个场景合计"); axes[2].legend()
    for a in axes[:2]:
        a.set_xticks(x); a.set_xticklabels([SHORT[s] for s in SCENES]); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out/"fig6_before_after_C0_C3.png", dpi=110); plt.close(fig)


def fig7(out, scene="tilt_single_puck", tid=30053, limit=20):
    import v14_split_weakest_corner as W
    m = T.MODELS[scene]
    st = m.setup(tid, params=W.corner(m))
    u = m.plan(tid).u
    _, x = m.start(st)
    path, secs, stuck = [x[:2].copy()], [], None

    def alarm(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, alarm)
    for t in range(S.HORIZON):
        t0 = time.time(); signal.alarm(limit)
        try:
            x = m.advance(x, u, st, t, 1)[-1]
        except TimeoutError:
            stuck = t+1; secs.append(float(limit)); break
        finally:
            signal.alarm(0)
        secs.append(time.time()-t0); path.append(x[:2].copy())
    path = np.array(path)
    W_, H_ = 256, 256
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    axes[0].semilogy(range(1, len(secs)+1), np.maximum(secs, 1e-4), "o-", ms=3)
    axes[0].axhline(limit, color="r", ls="--", lw=1)
    axes[0].set_yticks([.01, .1, 1, 10]); axes[0].set_yticklabels(["0.01", "0.1", "1", "10"])
    axes[0].set_title(f"每个 tick 的仿真耗时（秒）；tick {stuck} 超过 {limit} 秒被掐断" if stuck else "每个 tick 的仿真耗时（秒）")
    axes[0].set_xlabel("tick")
    axes[1].plot(path[:, 0], path[:, 1], ".-", ms=3); axes[1].plot(*path[-1], "rx", ms=10)
    axes[1].set_title(f"{scene} id {tid}（最弱角，C3）的轨迹，红叉 = 卡住的位置"); axes[1].set_aspect("equal")
    axes[1].set_xlim(0, W_); axes[1].set_ylim(0, H_)
    axes[2].plot(range(len(path)), path[:, 1], ".-"); axes[2].axhline(H_-10, color="r", ls="--", lw=1)
    axes[2].text(1, H_-9, "上墙（y = 256 - 半径 10）", color="r", fontsize=8)
    axes[2].set_title("y 坐标随 tick：被外力压在墙上后不再前进"); axes[2].set_xlabel("tick")
    fig.tight_layout(); fig.savefig(out/"fig7_wall_hang_example.png", dpi=110); plt.close(fig)
    return {"scene": scene, "id": tid, "stuck_tick": stuck, "last_xy": path[-1].tolist(), "seconds": secs}


def main():
    out, cal, run0, run3 = map(Path, sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    fig5(out, cal); fig6(out, run0, run3)
    print(json.dumps(fig7(out), indent=1)[:600])


if __name__ == "__main__":
    main()

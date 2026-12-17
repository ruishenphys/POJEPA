"""V14-split report figures (dry run, not formal results).

fig5_candidates.png   calibrated candidates C1 / C3 / C4 / C5 (vectorized one-puck model, sigma = 2.3): exam cells and DG6
fig6_before_after_C0_C3.png production model at the weakest corner: C0 (v1.3 schedule) vs C3 / C4 (v1.4 schedule), per scene
fig7_wall_hang.png    the stuck trajectory (tilt_single_puck id 30053 at the corner, C3): per-tick wall time and the path

Usage: PYTHONPATH=src python tools/v14_split_report_figs.py OUT_DIR CAL_SIGMA23 CAL_SIGMA12 RUN_C0 RUN_C3 RUN_C4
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


NAMES5 = {"C0": "C0 现状", "C1": "C1 增益×2", "C3": "C3 增益×1.5、耗散减半", "C4": "C4 增益×2、耗散减半",
          "C5": "C5 增益×2、几乎无耗散、去掉 C 类"}


def fig5(out, rows):
    """rows: [(sigma, cal_dir, configs)]: exam cells and DG6 of each calibrated candidate (vectorized one-puck model)."""
    cells = ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")
    fig, axes = plt.subplots(len(rows), 3, figsize=(18, 4.8*len(rows)), squeeze=False)
    for i, (sig, cal, cfgs) in enumerate(rows):
        checks = {c: json.loads((cal/f"checks_{c}.json").read_text()) for c in cfgs if (cal/f"checks_{c}.json").exists()}
        w = .8/len(checks); key = str(sig)
        for k, (c, r) in enumerate(checks.items()):
            col = f"C{('C0', 'C1', 'C3', 'C4', 'C5').index(c)}"
            for j, fam in enumerate(("tilt", "push")):
                x2 = r[fam][key]
                axes[i, j].bar(np.arange(4)+(k-(len(checks)-1)/2)*w, [x2["exam_train"][cl]["pass"] for cl in cells], w,
                               label=NAMES5[c], color=col)
                axes[i, 2].bar(k*2+j, x2["dg6_train"]["p99"], color=col, alpha=1. if j == 0 else .5)
        for j, t in enumerate(("运动学（倾斜）", "牛顿（推力）")):
            axes[i, j].axhline(.9, color="k", ls="--", lw=1); axes[i, j].set_ylim(0, 1.05)
            axes[i, j].set_xticks(range(4)); axes[i, j].set_xticklabels(["位置 H=8", "位置 H=16", "响应 H=8", "响应 H=16"])
            axes[i, j].set_title(f"{t}：考卷窗口过 10σ 的占比（σ={sig}，捐赠门槛 0.40）"); axes[i, j].legend(fontsize=7, loc="lower right")
        axes[i, 2].axhline(64, color="r", ls="--", lw=1); axes[i, 2].text(2*len(checks)-.5, 65, "可读上限提示 64", ha="right", color="r")
        axes[i, 2].set_xticks(range(2*len(checks)))
        axes[i, 2].set_xticklabels([f"{c} {f}" for c in checks for f in ("倾斜", "推力")], fontsize=8)
        axes[i, 2].set_title(f"单 tick 位移 99 分位（像素；深色倾斜、浅色推力；σ={sig}）")
    fig.tight_layout(); fig.savefig(out/"fig5_candidates.png", dpi=110); plt.close(fig)


def fig6(out, run0, run3, run4):
    s0 = [r for r in json.loads((run0/"segments.json").read_text()) if "timeout" not in r]
    s3 = [r for r in json.loads((run3/"segments.json").read_text()) if "timeout" not in r]
    e0 = [r for r in json.loads((run0/"exam_windows.json").read_text()) if "H" in r]
    s4 = [r for r in json.loads((run4/"segments.json").read_text()) if "timeout" not in r]
    e4 = [r for r in json.loads((run4/"exam_windows.json").read_text()) if "H" in r]
    e3 = [r for r in json.loads((run3/"exam_windows.json").read_text()) if "H" in r]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    x = np.arange(len(SCENES))
    for k, (lab, rows, cond) in enumerate((("C0 现状（v1.3 排程，全部段）", s0, lambda r: True),
                                          ("C3（v1.4 排程，完整窗口）", s3, lambda r: r["full"]),
                                          ("C4（v1.4 排程，完整窗口）", s4, lambda r: r["full"]))):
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
    for k, (lab, rows) in enumerate((("C0", e0), ("C3", e3), ("C4", e4))):
        for j, (q, H) in enumerate((("position", 8), ("position", 16), ("response", 8), ("response", 16))):
            v = [r[q] for r in rows if r["H"] == H and r.get(q) is not None]
            axes[2].bar(j+(k-1)*.27, np.mean(np.array(v) >= LINE_EXAM), .27, color=f"C{k}", label=lab if j == 0 else None)
    axes[2].axhline(.9, color="k", ls="--", lw=1); axes[2].set_ylim(0, 1)
    axes[2].set_xticks(range(4)); axes[2].set_xticklabels(["位置 H=8", "位置 H=16", "响应 H=8", "响应 H=16"])
    axes[2].set_title("生产模型：考卷窗口过 10σ (23 px) 占比（捐赠 = 编号+5000 的排程，非正式口径）", fontsize=9); axes[2].legend()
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
    guard = hasattr(signal, "SIGALRM")      # POSIX only (Codex V14-split-fix1 P3): Windows runs without the per-tick limit
    if guard:
        signal.signal(signal.SIGALRM, alarm)
    for t in range(S.HORIZON):
        t0 = time.time()
        if guard:
            signal.alarm(limit)
        try:
            x = m.advance(x, u, st, t, 1)[-1]
        except TimeoutError:
            stuck = t+1; secs.append(float(limit)); break
        finally:
            if guard:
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
    if "--static" in sys.argv:
        out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); fig8(out); return
    if "--wall" in sys.argv:
        out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); fig9(out); return
    out, cal23, cal12, run0, run3, run4 = map(Path, sys.argv[1:7])
    out.mkdir(parents=True, exist_ok=True)
    fig5(out, [(2.3, cal23, ("C1", "C3", "C4", "C5")), (1.2, cal12, ("C0", "C3", "C4"))]); fig6(out, run0, run3, run4)
    if "--hang" in sys.argv:      # needs textbook_m2.ACTIVE = "C3" (the C3 corner reproduces the hang; C4's corner run had none)
        print(json.dumps(fig7(out), indent=1)[:600])



def fig8(out):
    """Every push must move the puck (Jerry 2026-12-17 14:18 UTC): the amplitude band left per config, and the production model's
    8-tick displacement of a puck at rest at the worst static friction against |u| (active config)."""
    import math as _m
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import v14_split_calibrate as C
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    cfgs = ("C0", "C3", "C4")
    for k, c in enumerate(cfgs):
        for j, fam in enumerate(("tilt", "push")):
            lo = C.static_floor(fam, T.CONFIGS[c])
            y = k*3+j
            if lo <= .5:
                axes[0].barh(y, .5-lo, left=lo, color=f"C{j}", alpha=.8)
                axes[0].text(lo-.01, y, f"{lo:.2f}", ha="right", va="center", fontsize=8)
            else:
                axes[0].text(.02, y, f"需要 ≥ {lo:.2f}，超过动作上限 0.5：推不动", va="center", color="r", fontsize=9)
    axes[0].set_yticks([k*3+j for k in range(3) for j in range(2)])
    axes[0].set_yticklabels([f"{c} {f}" for c in cfgs for f in ("倾斜", "推力")])
    axes[0].set_xlim(0, .55); axes[0].axvline(.5, color="k", ls="--", lw=1)
    axes[0].set_title("加“推得动”下限后剩下的推力幅值区间 |u|（含外推，余量 1.2 倍）")
    m = T.MODELS["push_single_puck"]
    for lab, p in (("摩擦外推上限 μ=0.3、质量 2", {"mu": T.MU.ext_hi, "m0": 2.}), ("质量外推上限 3、μ=0.15", {"mu": T.MU.hi, "m0": 3.}),
                   ("训练最弱角 μ=0.15、质量 2", {"mu": T.MU.hi, "m0": 2.})):
        st = m.setup(7, params={"gamma": T.GAMMA.hi, "ratio": T.RATIO.hi, **p}, at_rest=True)
        _, x = m.start(st); x0 = x[:2].copy()
        d = np.array([128., 128.])-x0; d /= np.linalg.norm(d)
        amps = np.linspace(.05, .5, 46); disp = []
        for a in amps:
            u = np.zeros((64, 2)); u[:8] = a*d
            disp.append(float(np.linalg.norm(m.advance(x, u, st, 0, 8)[-1][:2]-x0)))
        axes[1].plot(amps, disp, ".-", label=lab)
    axes[1].axvline(S.PUCK_STATIC_FLOOR["push_pucks"], color="r", ls="--", lw=1)
    axes[1].text(S.PUCK_STATIC_FLOOR["push_pucks"]+.005, 1, f"推力下限 {S.PUCK_STATIC_FLOOR['push_pucks']}", color="r")
    axes[1].set_xlabel("|u|"); axes[1].set_ylabel("推 8 tick 后的位移（像素）")
    axes[1].set_title(f"生产模型：静止的盘被推 8 tick 的位移（推·单盘，{T.ACTIVE}）；0 = 推不动"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"fig8_every_push_moves.png", dpi=110); plt.close(fig)


def fig9(out, cases=(("tilt_single_puck", 30508, 35), ("push_single_puck", 30574, 27), ("push_single_puck", 30577, 30))):
    """Full-window segments that miss 3 sigma at the endpoint corner (production, C4, sigma 1.21): the puck already touches a
    wall and the push points into it. Path with the push (solid) and without it (dashed), from the push start to 16 ticks after."""
    import v14_split_weakest_corner as W
    fig, axes = plt.subplots(1, len(cases), figsize=(5.4*len(cases), 5.2))
    for ax, (sc, tid, start) in zip(axes, cases):
        m = T.MODELS[sc]; st = m.setup(tid, params=W.corner(m)); sch = m.plan(tid); u = sch.u
        seg = [g for g in sch.segments if g.start == start][0]
        X = m.trajectory(st, u); b = min(seg.end+16, S.HORIZON)
        u2 = u.copy(); u2[seg.start:seg.end] = 0.
        Y = m.advance(X[start+1], u2, st, start, b-start)
        P = X[start+1:b+2, :2]; Q = Y[:, :2]
        ax.plot(P[:, 0], P[:, 1], "-o", ms=3, label="有这段推")
        ax.plot(Q[:, 0], Q[:, 1], "--x", ms=3, label="去掉这段推")
        ax.add_patch(plt.Rectangle((10, 10), 236, 236, fill=False, color="r", lw=1))
        d = np.array(seg.value)/np.linalg.norm(seg.value)
        ax.annotate("", xy=P[0]+25*d, xytext=P[0], arrowprops=dict(arrowstyle="->", color="k", lw=2))
        eff = float(np.linalg.norm(P[:len(Q)]-Q, axis=-1).max())
        ax.set_title(f"{sc} {tid}：推 {seg.end-seg.start} tick，|u| {np.hypot(*seg.value):.2f}\n两条路径最多差 {eff:.1f} px（线 3.63）", fontsize=9)
        c = P[0]; ax.set_xlim(c[0]-40, c[0]+40); ax.set_ylim(c[1]-40, c[1]+40); ax.set_aspect("equal"); ax.legend(fontsize=7)
    fig.suptitle("贴墙的盘再往墙里推：墙把推力顶住，画面上看不出差别（红框 = 盘心能到的范围）")
    fig.tight_layout(); fig.savefig(out/"fig9_wall_blocked_pushes.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()

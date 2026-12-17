"""Figures and sample GIFs of the V14-core checks (reads DIR/calibration.json and DIR/checks.json of tools/dset_v14_core.py).

Usage: python tools/dset_v14_figs.py DIR FIGDIR
  fig1_floors.png        u_min(L) per scene and sigma (dropped lengths marked)
  fig2_checks.png        segment line on the weakest corner, exam-window shares (4 cells), per-tick displacement vs the 64 px hint
  fig3_examples.png      v1.4 trajectories: actions, readout position, exam windows passing / failing the 10 sigma line (sigma 2.3)
  <scene>_v14_*.gif      rendered v1.4 sample trajectories (default appearance), with the failing-window example marked in the title
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dset_v14_core as C  # noqa: E402
from po_jepa.physlaw import learnability as LN, schedule as S  # noqa: E402

KEYS = {"double_well": "double well, drive [3,12]", "pendulum_slow": "pendulum slow (proposed)",
        "pendulum_fast": "pendulum fast (Jerry 11:25)"}
COL = {"1.0": "#2a9d8f", "2.3": "#e9c46a", "4.0": "#e76f51"}
CELLS = ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")


def fig_floors(cal, out):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (key, title) in zip(axs, KEYS.items()):
        for off, (sg, col) in zip((.515, .53, .545), COL.items()):
            fl = C.floors(cal[key]["floors"][sg])
            Ls = list(range(1, 33))
            y = [fl.get(L, np.nan) for L in Ls]
            ax.plot(Ls, y, "o-", ms=3, color=col, label=f"sigma {sg} px")
            drop = [L for L in Ls if L not in fl]
            ax.plot(drop, [off]*len(drop), "x", color=col, ms=6)
        ax.axhline(.5, color="k", lw=.6, ls=":")
        ax.set_title(title, fontsize=10); ax.set_xlabel("push length L (ticks)")
        ax.set_ylim(0, .56)
    axs[0].set_ylabel("floor u_min(L) (x = length dropped)")
    axs[0].legend(fontsize=8)
    fig.suptitle("Amplitude floor per push length on the weakest corner (95 % of draws >= 3 sigma)", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def fig_checks(chk, out):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    keys = list(KEYS)
    x = np.arange(len(keys))
    for j, (sg, col) in enumerate(COL.items()):
        v = [chk[k][sg]["segments_corner"]["pass_full"] for k in keys]
        w = [chk[k][sg]["segments_corner"]["worst_cell"]["pass"] for k in keys]
        axs[0].bar(x+(j-1)*.27, v, .25, color=col, label=f"sigma {sg}")
        axs[0].plot(x+(j-1)*.27, w, "kv", ms=5)
    axs[0].axhline(.9, color="r", lw=.8); axs[0].set_xticks(x, [KEYS[k] for k in keys], fontsize=7, rotation=10)
    axs[0].set_ylim(.5, 1.01); axs[0].set_title("every action segment >= 3 sigma (weakest corner)\nbar: all, v: worst class x length", fontsize=9)
    axs[0].legend(fontsize=7)
    xs = np.arange(len(CELLS))
    for k, mk in zip(keys, ("o", "s", "^")):
        for sg, col in COL.items():
            axs[1].plot(xs, [chk[k][sg]["exam_train"][c]["pass"] for c in CELLS], mk+"-", color=col, ms=5, lw=.8,
                        label=f"{KEYS[k].split(',')[0].split(' (')[0]} {sg}")
    axs[1].axhline(.9, color="r", lw=.8); axs[1].set_xticks(xs, CELLS); axs[1].set_ylim(0, 1.01)
    axs[1].set_title("exam windows >= 10 sigma (training distribution)\no double well, s slow, ^ fast pendulum", fontsize=9)
    axs[1].legend(fontsize=6, ncol=3)
    for j, k in enumerate(keys):
        d = chk[k]["2.3"]["dg6_train"]
        axs[2].bar(j-.2, d["p95"], .35, color="#577590"); axs[2].bar(j+.2, d["p99"], .35, color="#90be6d")
        axs[2].text(j, d["p99"]+2, f">{C.READ_CAP_HINT:.0f}px: {100*d['share_over_cap']:.1f}%", ha="center", fontsize=8)
    axs[2].axhline(C.READ_CAP_HINT, color="r", lw=.8, ls="--")
    axs[2].set_xticks(range(len(keys)), [KEYS[k] for k in keys], fontsize=7, rotation=10)
    axs[2].set_title("per-tick displacement p95 (blue) / p99 (green), px\nred: 64 px hint from the encoder measurement", fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


CAL = {}


def _examples(key, n=60, sigma=2.3):
    system, model = C.models()[key]
    c = CAL[key]                                      # the row of this key and sigma (fast pendulum is not registered)
    S.SYSTEMS_V14[system] = C.build_row(system, C.floors(c["floors"][str(sigma)]),
                                        C.settle_range(c["settle"][str(sigma)], C.SETTLE_KEY[system]))
    R = LN.trajectories(model, n, seed=31, schedule_system=system)
    pos = model.positions(R["X"])[:, :, 0]
    m = np.stack([np.linalg.norm(pos[:, s+8]-pos[:, s], axis=-1) for s in S.STARTS], 1)
    return system, model, R, pos, m


def fig_examples(out, sigma=2.3):
    fig, axs = plt.subplots(3, 2, figsize=(13, 9))
    for row, key in enumerate(KEYS):
        system, model, R, pos, m = _examples(key, sigma=sigma)
        allpass = (m >= 10*sigma).all(1)
        good = int(np.argmax(allpass)) if allpass.any() else int(np.argmax((m >= 10*sigma).sum(1)))   # Codex P3: no all-pass
        good_title = "all H=8 windows pass" if allpass.any() else \
            f"no trajectory with all H=8 windows passing; best: {int((m[good] >= 10*sigma).sum())}/{m.shape[1]}"
        bad = int(np.argmin(m.min(1)))
        for col, i in enumerate((good, bad)):
            ax = axs[row, col]
            t = np.arange(65)
            ax.plot(t, pos[i, :, 0], color="#264653", label="x px"); ax.plot(t, pos[i, :, 1], color="#2a9d8f", label="y px")
            u = R["U"][i]
            ax2 = ax.twinx(); ax2.step(np.arange(64), np.hypot(u[:, 0], u[:, 1]), where="post", color="#e76f51", lw=.8)
            ax2.set_ylim(0, 2.5); ax2.set_yticks([0, .5]); ax2.set_ylabel("|u|", color="#e76f51", fontsize=7)
            for j, s in enumerate(S.STARTS):
                ok = m[i, j] >= 10*sigma
                ax.axvspan(s, s+8, ymin=.0, ymax=.06, color="g" if ok else "r", alpha=.7)
                ax.text(s+4, ax.get_ylim()[0], f"{m[i, j]:.0f}", fontsize=6, ha="center", va="bottom")
            ax.set_title(f"{KEYS[key]} | class {R['sched'][i].cls} | " + (good_title if col == 0 else
                         "counter-example: smallest window"), fontsize=8)
            ax.axvline(32, color="k", lw=.5, ls=":")
            if row == 2:
                ax.set_xlabel("tick (bars: H=8 exam windows, green >= 23 px, red < 23 px; number = end-point displacement px)")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def gifs(figdir, sigma=2.3):
    import imageio.v2 as iio
    from po_jepa import second_order, systems, variants
    v = variants.Variant(horizon=64)
    for key in KEYS:
        system, model, R, pos, m = _examples(key, sigma=sigma)
        allpass = (m >= 10*sigma).all(1)
        picks = {"pass" if allpass.any() else "best": int(np.argmax((m >= 10*sigma).sum(1))),     # Codex P3
                 "fail": int(np.argmin(m.min(1)))}
        for tag, i in picks.items():
            if system == "double_well":
                fr = systems.REGISTRY["double_well"].draw(R["X"][i], i, v, ticks=np.arange(65))
            else:
                p = {k: float(R["P"][k][i]) for k in R["P"]}
                fr = second_order.SYSTEMS["pendulum"].draw(R["X"][i], i, p, v, ticks=np.arange(65))
            iio.mimsave(Path(figdir, f"{key}_v14_{tag}.gif"), list(fr), duration=250, loop=0)


if __name__ == "__main__":
    d, f = Path(sys.argv[1]), Path(sys.argv[2]); f.mkdir(parents=True, exist_ok=True)
    CAL.update(json.loads((d/"calibration.json").read_text()))
    fig_floors(CAL, f/"fig1_floors.png")
    fig_checks(json.loads((d/"checks.json").read_text()), f/"fig2_checks.png")
    fig_examples(f/"fig3_examples.png")
    gifs(f)

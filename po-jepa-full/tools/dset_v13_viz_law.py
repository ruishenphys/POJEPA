"""Dataset revision v1.3 dry run, viewing material for M2 (F2 four cells) and M3 (protocol v1.3) (r10 §6 S8).
Usage: python tools/dset_v13_viz_law.py DRYRUN_DIR OUT_DIR

M2: bar chart of the four cells (rest share, share of trajectories at rest more than half the time, bodies travelling < 10 px,
S6 p95, S1 denominator and pass rate under the r10 literal and the refined category); sample GIFs of the same ids under the old and
the new friction range (v1.3 schedule): 2 random ids, the id with the largest rest share under the old range, and one id with a
failed S1 push (refined category). M3: S1 categories, S4 by class, collisions per prediction window.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import dset_v13_m2 as M2  # noqa: E402


def m2_figure(dry, out):
    cells = {}
    for f in ("old", "new"):
        for s in ("v6", "v13"):
            p = (dry/"m2b"/f"m2_friction_{f}__schedule_{s}.json")
            if not p.exists():
                p = dry/"m2"/f"m2_friction_{f}__schedule_{s}.json"
            cells[f"{f} friction\n{s} schedule"] = json.loads(p.read_text())["summary"]
    keys = list(cells)
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    x = np.arange(len(keys))
    for a, (name, label) in zip(ax[:3], (("rest_share_mean", "share of body-ticks at rest"),
                                          ("share_traj_rest_over_half", "trajectories at rest > half the time"),
                                          ("share_bodies_travel_below_10px", "trajectories with a body moving < 10 px"))):
        a.bar(x, [cells[k][name] for k in keys], color=["#bbb", "#3a7", "#bbb", "#3a7"])
        a.set_xticks(x); a.set_xticklabels(keys, fontsize=8); a.set_title(label, fontsize=10); a.set_ylim(0, .6)
    v13 = [k for k in keys if "v13" in k]
    w = .2
    for j, k in enumerate(v13):
        s1, s1r = cells[k]["S1"], cells[k].get("S1_refined", {})
        ax[3].bar(j-1.5*w, s1["denominator_share"], w, color="#9bd", label="denominator share (r10 literal)" if j == 0 else None)
        ax[3].bar(j-.5*w, s1["pass_rate_in_denominator"], w, color="#37a", label="pass rate (r10 literal)" if j == 0 else None)
        if s1r:
            ax[3].bar(j+.5*w, s1r["denominator_share"], w, color="#fc9", label="denominator share (refined)" if j == 0 else None)
            ax[3].bar(j+1.5*w, s1r["pass_rate_in_denominator"], w, color="#d73", label="pass rate (refined)" if j == 0 else None)
    ax[3].axhline(.5, color="k", ls=":"); ax[3].axhline(.8, color="r", ls="--")
    ax[3].set_xticks(range(len(v13))); ax[3].set_xticklabels(v13, fontsize=8); ax[3].set_ylim(0, 1.05)
    ax[3].set_title("S1 (lines: denominator 0.5, pass 0.8)", fontsize=10); ax[3].legend(fontsize=7, loc="lower right")
    fig.suptitle("M2 forced_bodies, F2 four cells (600 dry-run trajectories each)")
    fig.tight_layout(); fig.savefig(out/"fig6_m2_four_cells.png", dpi=110); plt.close(fig)


def m2_gif(i, friction, label, path):
    st, sc = M2.setup_for(i, friction, "v13")
    X = M2.MODEL.trajectory(st, sc.u)
    frames = M2.MODEL.draw(X, st)
    imgs = []
    for f, img in enumerate(frames):
        t = f-1
        im = Image.fromarray(img).resize((384, 384), Image.NEAREST)
        canvas = Image.new("RGB", (384, 430), (255, 255, 255)); canvas.paste(im, (0, 0))
        d = ImageDraw.Draw(canvas)
        ut = sc.u[min(max(t, 0), 63)] if t >= 0 else np.zeros(2)
        d.line((352, 402, 352+40*ut[0], 402-40*ut[1]), fill=(200, 0, 0), width=3)
        d.text((6, 390), f"M2 id {M2.BASE+i} {friction} friction mu={st.params['mu']:.2f} gamma={st.params['gamma']:.2f} "
                         f"{st.params['mode']} class {sc.cls} [{label}]", fill=(0, 0, 0))
        d.text((6, 408), f"tick {t:2d}/64  u=({ut[0]:+.2f},{ut[1]:+.2f})", fill=(0, 0, 0))
        imgs.append(canvas)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=125, loop=0)


def m2_gifs(dry, out):
    rows = {f: {r["i"]: r for r in json.loads((dry/"m2b"/f"m2_friction_{f}__schedule_v13_rows.json").read_text()) if "error" not in r}
            for f in ("old", "new")}
    g = np.random.default_rng(23)
    ids = [int(x) for x in g.choice(sorted(rows["old"]), 2, replace=False)]
    rest = max(rows["old"], key=lambda i: rows["old"][i]["rest_share"])
    fail = next(i for i, r in sorted(rows["new"].items()) if any(x.get("cat2") in ("saturating", "slow_saturating", "non_saturating")
                                                                    and not x.get("ok2") and not x["trunc"] for x in r.get("s1", [])))
    picks = [(i, "random") for i in ids]+[(rest, "most rest (old range)"), (fail, "S1 failed push (refined)")]
    for i, label in picks:
        for f in ("old", "new"):
            m2_gif(i, f, label, out/f"m2_{f}friction_{label.split()[0].replace('(', '')}_{M2.BASE+i}.gif")
    return picks


def m3_figure(dry, out):
    d = json.loads((dry/"m3_v13.json").read_text())
    s, rows = d["summary"], [r for r in d["rows"] if "error" not in r]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    cs = s["S1"]["category_share"]
    ax[0].bar(list(cs), list(cs.values()), color="#37a"); ax[0].axhline(.5, color="k", ls=":")
    ax[0].set_title(f"M3 S1 push segments by category (free-flight pass {s['S1']['pass_rate']:.2f})", fontsize=9)
    bc = s["S4_T8"]["by_class"]
    ax[1].bar(list(bc), list(bc.values()), color="#a73"); ax[1].axhline(.5, color="r", ls="--")
    ax[1].set_title("M3 S4: share of T=8 interventions with effect >= 3f (line 0.5)", fontsize=9); ax[1].set_ylim(0, 1)
    starts = (32, 38, 44, 50, 56)
    scenes = sorted({r["scene"] for r in rows})
    for T, c in ((8, "#3a7"), (16, "#73a")):
        legal = starts if T == 8 else (32, 38, 44)
        vals = [np.mean([any(s0 <= t < s0+T for t in r["collisions"]) for r in rows if r["scene"] == sc for s0 in legal]) for sc in scenes]
        off = -.2 if T == 8 else .2
        ax[2].bar(np.arange(len(scenes))+off, vals, .4, color=c, label=f"T={T}")
    ax[2].set_xticks(range(len(scenes))); ax[2].set_xticklabels(scenes, fontsize=8); ax[2].legend()
    ax[2].set_title("M3: share of prediction windows with a disc-disc collision", fontsize=9)
    fig.tight_layout(); fig.savefig(out/"fig7_m3_v13_gates.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    dry, out = Path(sys.argv[1]), Path(sys.argv[2])
    (out/"figures").mkdir(parents=True, exist_ok=True); (out/"gifs").mkdir(parents=True, exist_ok=True)
    m2_figure(dry, out/"figures")
    m3_figure(dry, out/"figures")
    print(m2_gifs(dry, out/"gifs"))

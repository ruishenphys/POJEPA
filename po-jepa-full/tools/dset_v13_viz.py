"""Dataset revision v1.3 dry run, viewing material (r10 §6 S8): sample GIFs through the formal generator path and summary figures
from the dry-run results. Usage: python tools/dset_v13_viz.py DRYRUN_DIR OUT_DIR

GIFs: for each main scene, the new dataset string (schedule=v13) and the old one (same horizon and prand, no schedule), ids 0..N-1
are simulated through systems.get().frames (the real renderer); picked: 3 random ids (fixed seed), the id with the smallest
motion (weak), the id with the largest per-tick displacement (S6 anomaly). Each GIF shows the frame, the commanded action as an
arrow, the protocol class and the tick. Figures: drive scan, S1 pass rate by push length, old vs new per-tick displacement,
S1 counterfactual examples (pass and fail), protocol timelines.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from po_jepa import datasets, systems  # noqa: E402
import dset_v13_mainscenes as M  # noqa: E402

CONFIGS = {
    "double_well_v13": ("double_well", "double_well~horizon=64,prand=train,schedule=v13:2000"),
    "double_well_old": ("double_well", "double_well~horizon=64,prand=train:2000"),
    "pendulum_v13": ("pendulum", "pendulum~horizon=64,prand=train,schedule=v13,tubelet=pair:2000"),
    "pendulum_old": ("pendulum", "pendulum~horizon=64,prand=train,tubelet=pair:2000"),
}
N_SCAN = 80


def _states(args):
    key, tid = args
    scene, text = CONFIGS[key]
    datasets._set_for_tests(datasets.parse(text))
    S = systems.get()
    v = datasets.active().knobs
    st = S.variant_trajectory(tid, v) if scene == "double_well" else S.frames(tid)[0]
    c = systems.commanded_controls(tid)
    u = systems.applied_ticks(tid, v, c)
    cls = c.schedule["class"] if getattr(c, "schedule", None) else "old"
    return tid, np.asarray(st), u, cls


def _gif(key, tid, label, out):
    scene, text = CONFIGS[key]
    datasets._set_for_tests(datasets.parse(text))
    S = systems.get()
    st, frames = S.frames(tid)
    c = systems.commanded_controls(tid)
    u = systems.applied_ticks(tid, datasets.active().knobs, c)
    cls = c.schedule["class"] if getattr(c, "schedule", None) else "old v6"
    imgs = []
    for t, f in enumerate(frames):
        im = Image.fromarray(f).resize((384, 384), Image.NEAREST)
        canvas = Image.new("RGB", (384, 430), (255, 255, 255)); canvas.paste(im, (0, 0))
        d = ImageDraw.Draw(canvas)
        ut = u[min(t, len(u)-1)]
        cx, cy = 352, 402
        d.ellipse((cx-22, cy-22, cx+22, cy+22), outline=(150, 150, 150))
        d.line((cx, cy, cx+40*ut[0], cy-40*ut[1]), fill=(200, 0, 0), width=3)
        d.text((6, 390), f"{key}  id {tid}  class {cls}  [{label}]", fill=(0, 0, 0))
        d.text((6, 408), f"tick {t:2d}/64   u = ({ut[0]:+.2f}, {ut[1]:+.2f})", fill=(0, 0, 0))
        imgs.append(canvas)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=125, loop=0)


def gifs(out):
    out.mkdir(parents=True, exist_ok=True)
    picks = {}
    with Pool(4) as pool:
        for key, (scene, _) in CONFIGS.items():
            res = pool.map(_states, [(key, i) for i in range(N_SCAN)])
            px = {tid: M.pixels(scene, st[-65:]) for tid, st, _, _ in res}
            step = {tid: np.linalg.norm(np.diff(p, axis=0), axis=-1) for tid, p in px.items()}
            motion = {tid: float(np.median(s)) for tid, s in step.items()}
            g = np.random.default_rng(17)
            rand = [int(x) for x in g.choice(N_SCAN, 3, replace=False)]
            weak = min(motion, key=motion.get)
            anomaly = max(step, key=lambda k: step[k].max())
            picks[key] = {"random": rand, "weak": weak, "anomaly": anomaly,
                          "anomaly_max_step_px": float(step[anomaly].max()), "weak_median_step_px": motion[weak],
                          "classes": {tid: cls for tid, _, _, cls in res}}
            jobs = [(key, t, "random", out/f"{key}_random_{t:04d}.gif") for t in rand]
            jobs += [(key, weak, "weak: smallest motion", out/f"{key}_weak_{weak:04d}.gif"),
                     (key, anomaly, f"S6 anomaly: max step {step[anomaly].max():.0f} px", out/f"{key}_anomaly_{anomaly:04d}.gif")]
            pool.starmap(_gif, jobs)
            print(key, {k: v for k, v in picks[key].items() if k != "classes"}, flush=True)
    (out/"picks.json").write_text(json.dumps(picks, indent=1, default=str))


def figures(dry, out):
    out.mkdir(parents=True, exist_ok=True)
    d = json.loads((dry/"main_scenes_dryrun.json").read_text())
    # 1. drive scan
    scan = d["double_well_drive_scan"]
    keys = list(scan)
    x = np.arange(len(keys))
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    ax[0].plot(x, [scan[k]["S6"]["overall_p95"] for k in keys], "o-"); ax[0].axhline(16, color="r", ls="--", label="S6 line 16 px")
    ax[0].set_title("S6: per-tick displacement p95 (px)"); ax[0].legend()
    ax[1].plot(x, [scan[k]["S6"]["T1_displacement_median_px"] for k in keys], "o-"); ax[1].axhline(2.3, color="gray", ls=":", label="noise f = 2.3 px")
    ax[1].set_title("T=1 displacement median (px)"); ax[1].legend()
    ax[2].plot(x, [scan[k]["crossings"]["T8_trajectories_with_crossing_in_window"] for k in keys], "o-")
    ax[2].axhline(200, color="r", ls="--", label=">= 200 needed"); ax[2].set_title("trajectories with a T=8 window crossing / 2000"); ax[2].legend()
    ax[3].plot(x, [scan[k]["crossings"]["trajectories_in_soft_wall_2.3"] for k in keys], "o-"); ax[3].set_title("trajectories entering the soft wall / 2000")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(keys); a.set_xlabel("drive range")
    fig.suptitle("Double well v1.3 schedule: drive range scan (2000 dry-run trajectories each)")
    fig.tight_layout(); fig.savefig(out/"fig1_dw_drive_scan.png", dpi=110); plt.close(fig)
    # 2. S1 old vs new
    pairs = [("DW [3,12]", "double_well_drive_3_12", "double_well_drive_3_12_v6"), ("DW [1,4]", "double_well_drive_1_4", "double_well_drive_1_4_v6"),
             ("pendulum", "pendulum", "pendulum_v6")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    w = .38
    for j, (lab, new, old) in enumerate(pairs):
        ax[0].bar(j-w/2, d[old]["S1"]["pass_rate_in_denominator"], w, color="#bbb", label="old v6 schedule" if j == 0 else None)
        ax[0].bar(j+w/2, d[new]["S1"]["pass_rate_in_denominator"], w, color="#3a7", label="v1.3 schedule" if j == 0 else None)
    ax[0].axhline(.8, color="r", ls="--"); ax[0].set_xticks(range(3)); ax[0].set_xticklabels([p[0] for p in pairs])
    ax[0].set_ylim(0, 1); ax[0].set_title("S1 push completeness: pass rate (line 0.8)"); ax[0].legend()
    for lab, key, c in (("DW [3,12]", "double_well_drive_3_12", "#37a"), ("pendulum", "pendulum", "#a73")):
        byL = d[key]["S1"]["pass_rate_by_length"]
        Ls = sorted(byL, key=float)
        ax[1].plot([float(k) for k in Ls], [byL[k] if not isinstance(byL[k], dict) else byL[k]["pass"] for k in Ls], "o-", color=c, label=lab)
    ax[1].axhline(.8, color="r", ls="--"); ax[1].set_xlabel("push length (ticks)"); ax[1].set_ylim(0, 1)
    ax[1].set_title("S1 pass rate by push length (v1.3)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out/"fig2_s1_old_vs_new.png", dpi=110); plt.close(fig)
    # 3. per-tick displacement histograms, old vs new
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for a, (scene, new, old) in zip(ax, (("double_well", "dw_drive3_12", "dw_drive3_12_v6"), ("pendulum", "pendulum", "pendulum_v6"))):
        for tag, c in ((old, "#999"), (new, "#3a7")):
            X = np.load(dry/f"{tag}_states.npz")["X"]
            step = np.linalg.norm(np.diff(M.pixels(scene, X), axis=1), axis=-1).ravel()
            a.hist(np.clip(step, 0, 60), bins=60, histtype="step", density=True, color=c, lw=1.6,
                   label=f"{tag}: p95 {np.percentile(step, 95):.1f} px")
        a.axvline(16, color="r", ls="--"); a.axvline(2.3, color="k", ls=":"); a.set_yscale("log"); a.set_xlabel("per-tick displacement (px, clipped at 60)")
        a.set_title(scene); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"fig3_step_hist_old_vs_new.png", dpi=110); plt.close(fig)
    # 4. protocol timelines (u_x over time, 12 trajectories per class) for the double well
    R = np.load(dry/"dw_drive3_12_states.npz")
    cls = R["cls"]; U = R["U"]
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.2), sharey=True)
    for a, c in zip(ax, ("A", "A0", "B", "C", "E")):
        idx = np.flatnonzero(cls == c)[:12]
        for k, i in enumerate(idx):
            a.plot(np.arange(64), np.hypot(*U[i].T)+k*.6, drawstyle="steps-post", lw=1)
        a.axvline(32, color="r", ls=":"); a.set_title(f"class {c}: |u| (offset per trajectory)"); a.set_xlabel("tick")
    fig.tight_layout(); fig.savefig(out/"fig4_dw_protocol_timelines.png", dpi=110); plt.close(fig)
    # 5. S1 counterfactual examples (one pass, one fail) for the double well and the pendulum
    fig, ax = plt.subplots(2, 3, figsize=(14, 6.4))
    for row, (scene, tag, drive) in enumerate((("double_well", "dw_drive3_12", (3., 12.)), ("pendulum", "pendulum", None))):
        R = np.load(dry/f"{tag}_states.npz")
        cat, ok, L, st, tr = R["s1_cat"], R["s1_passed"], R["s1_L"], R["s1_start"], R["s1_traj"]
        sel = [("pass", np.flatnonzero(ok & (cat != "weak") & (L >= 8))), ("fail", np.flatnonzero(~ok & (cat != "weak") & (cat != "crossing") & (L >= 8))),
               ("weak (out of S1)", np.flatnonzero(cat == "weak"))]
        for a, (lab, cand) in zip(ax[row], sel):
            if not len(cand):
                a.set_axis_off(); continue
            j = int(cand[len(cand)//2])
            i, s, l = int(tr[j]), int(st[j]), int(L[j])
            B = M.build(scene, [i], drive=drive)
            P = {k: v[:1] for k, v in B["P"].items()} if isinstance(B["P"], dict) else B["P"]
            U1 = B["U"].copy(); U0 = U1.copy(); U0[:, s:s+l] = 0.
            X1 = M.simulate(scene, B["X"][:, s], U1[:, :s+l], P, s); X0 = M.simulate(scene, B["X"][:, s], U0[:, :s+l], P, s)
            p1, p0 = M.pixels(scene, X1)[0], M.pixels(scene, X0)[0]
            t = np.arange(s, s+l+1)
            comp = 0 if scene == "pendulum" else int(np.argmax(np.abs(p1[-1]-p0[-1])))
            a.plot(t, p1[:, comp], label="with push"); a.plot(t, p0[:, comp], "--", label="push removed")
            a.set_title(f"{scene} id {i}: {lab}, {cat[j]}, L={l}, ratio {R['s1_ratio'][j]:.2f}", fontsize=9)
            a.set_xlabel("tick"); a.set_ylabel("px"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"fig5_s1_counterfactual_examples.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    dry, out = Path(sys.argv[1]), Path(sys.argv[2])
    what = sys.argv[3] if len(sys.argv) > 3 else "all"
    if what in ("all", "figures"):
        figures(dry, out/"figures")
    if what in ("all", "gifs"):
        gifs(out/"gifs")

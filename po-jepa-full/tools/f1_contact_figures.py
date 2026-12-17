"""Figures for the M1 contact fix (dataset v1.3, r10 §5 F1): contact episodes old vs new, and the contact-window shares.

    python tools/f1_contact_figures.py AUDIT_JSON OUT_DIR

AUDIT_JSON: records of physlaw.contact_audit.audit (a list of dicts); OUT_DIR gets
  f1_contact_episodes.gif   old (discs pass through) | new (contact) side by side, 4 frames per tick, around each episode
  f1_min_gap.png            smallest disc-pair gap over time, sampled 8x per tick, old vs new, per episode
  f1_contact_share.png      contact-window shares per topology and parameter bin, with the 20 % / 30 % gate lines
Simulation only (no encoder); old = the same integrator with disc contact switched off (the v1.2 M1).
"""
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from po_jepa.physlaw import contact_audit, core, mechanics  # noqa: E402


class OldM1(mechanics.OscillatorNet):
    """v1.2 M1: no disc-disc contact (discs pass through each other)."""
    COLLIDE = False
    CONTACT = False


NEW, OLD = core.model("oscillator_net"), OldM1()


def fine(model, setup, u, per_tick=8):
    """States at times -1, -1 + 1/per_tick, ..., H (substep chain of tick(), sampled every SUBSTEPS / per_tick substeps)."""
    n_sub = mechanics.SUBSTEPS; h = 1./n_sub; every = n_sub//per_tick
    y = model.initial(setup); out = [y]; times = [-1.]
    for t in range(-1, len(u)):
        ut = np.zeros(2) if t < 0 else u[t]
        for k in range(n_sub):
            y = model.substep(y, ut, h, setup, False, t+k*h, None)
            if (k+1) % every == 0:
                out.append(y); times.append(t+(k+1)*h)
    return np.array(times), np.array(out)


def min_gaps(model, states, n):
    return np.array([model.min_gap(s, n) for s in states])


def episodes(records):
    """(title, setup, u): the training dumbbell and triangle with the most contact ticks, a free pentagon whose non-adjacent discs
    collide, and a hand-built press / pull-apart pair (slow entry, persistent contact, release)."""
    out = []
    for topo in ("dumbbell", "triangle"):
        best = max((r for r in records if r["mode"] == "train" and r["topology"] == topo and not r["error"]),
                   key=lambda r: r["contact_ticks"])
        s, sch, _ = contact_audit.simulate(best["id"])
        out.append((f"{topo} id {best['id']} (class {sch.cls})", s, sch.u))
    s, sch, _ = contact_audit.simulate(6, "train", "pentagon")
    out.append((f"pentagon id 6 (class {sch.cls}, gamma {s.params['gamma']:.2f})", s, sch.u))
    x0 = np.array([[119., 128.], [137.01, 128.]])
    geo = {"topology": "custom", "rest": x0, "edges": ((0, 1),), "lengths": np.array([17.]), "x0": x0,
           "v0": np.array([[.01, 0.], [-.01, 0.]])}
    s = core.Setup("oscillator_net", 0, {"m0": 1., "m1": .8, "k": .02, "gamma": .03}, {}, geo,
                   {"colors": [(220, 90, 70), (70, 150, 220)]})
    u = np.zeros((64, 2)); u[:12] = [.3, .1]; u[12:18] = [-.5, 0.]
    out.append(("hand-built: slow entry, pressed, pulled apart", s, u))
    return out


def gap_figure(eps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(eps), 1, figsize=(9, 2.3*len(eps)), sharex=True)
    for ax, (title, s, u, tn, sn, to, so) in zip(axes, eps):
        n = NEW.n_of(s)
        ax.axhline(0., color="#c0392b", lw=.8)
        ax.axhspan(-40, 0., color="#c0392b", alpha=.06)
        ax.plot(to, min_gaps(OLD, so, n), color="#888888", ls="--", lw=1.1, label="old (v1.2, no contact)")
        ax.plot(tn, min_gaps(NEW, sn, n), color="#1f5fa8", lw=1.4, label="new (v1.3 F1 contact)")
        ax.set_ylim(-20., 20.); ax.set_ylabel("min gap (px)")
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("time (ticks, sampled 8 per tick)")
    fig.suptitle("M1 smallest disc-pair gap: below 0 = discs overlap (red band)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def episode_gif(eps, path, per_tick=4, pad=6):
    from PIL import Image, ImageDraw
    frames = []
    for title, s, u, tn, sn, to, so in eps:
        n = NEW.n_of(s)
        g = min_gaps(NEW, sn, n); go = min_gaps(OLD, so, n)
        hit = np.flatnonzero((g <= mechanics.CONTACT_FLAG_GAP) | (go <= 0.))
        a = max(0, hit[0]-pad*8) if len(hit) else 0
        b = min(len(tn), (hit[-1] if len(hit) else 0)+pad*8)
        b = min(b, a+8*24)                                            # at most 24 ticks per episode
        idx = list(range(a, b, 8//per_tick))
        img_new = NEW.draw(sn[idx], s); img_old = OLD.draw(so[idx], s)
        for f, k in enumerate(idx):
            canvas = Image.new("RGB", (2*256+12, 256+44), (16, 18, 22))
            canvas.paste(Image.fromarray(img_old[f]), (0, 44)); canvas.paste(Image.fromarray(img_new[f]), (268, 44))
            d = ImageDraw.Draw(canvas)
            d.text((4, 2), title[:70], fill=(230, 230, 230))
            d.text((4, 16), f"old (no contact)  min gap {go[k]:+7.3f} px", fill=(250, 120, 110) if go[k] < 0 else (200, 200, 200))
            d.text((272, 16), f"new (F1 contact)  min gap {g[k]:+7.3f} px", fill=(140, 200, 255))
            d.text((4, 30), f"t = {tn[k]:6.2f} tick", fill=(170, 170, 170))
            frames.append(canvas)
        frames.extend([frames[-1]]*6)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=120, loop=0, optimize=True)


def share_figure(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [("training mix\n(dumbbell+triangle)", [r for r in records if r["mode"] == "train" and r["topology"] in ("dumbbell", "triangle")]),
              ("quad (held out)", [r for r in records if r["mode"] == "train" and r["topology"] == "quad"]),
              ("pentagon (held out)", [r for r in records if r["mode"] == "train" and r["topology"] == "pentagon"])]
    cells = ["overall", "k=0", "k=1", "k=2", "gamma=0", "gamma=1", "gamma=2", "m0=0", "m0=1", "m0=2"]
    labels = ["all", "k low", "k mid", "k high", "γ = 0", "γ ≤ .2", "γ > .2", "m0 low", "m0 mid", "m0 high"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    width = .27; colors = ("#1f5fa8", "#e08a2c", "#7a3d9a")
    for gi, (name, recs) in enumerate(groups):
        sh = contact_audit.shares(recs)
        vals = [sh["overall"]["share"]]+[sh["bins"][c]["share"] for c in cells[1:]]
        ns = [sh["overall"]["windows"]]+[sh["bins"][c]["windows"] for c in cells[1:]]
        xs = np.arange(len(cells))+(gi-1)*width
        ax.bar(xs, vals, width, color=colors[gi], label=f"{name} ({sh['trajectories']} traj.)")
        for x, v in zip(xs, vals):
            ax.text(x, v+.01, f"{100*v:.0f}", ha="center", fontsize=6.5)
    ax.axhline(contact_audit.GATE_CELL, color="#c0392b", lw=1, ls="--", label="30 % per topology / bin")
    ax.axhline(contact_audit.GATE_OVERALL, color="#c0392b", lw=1, ls=":", label="20 % overall")
    ax.set_xticks(np.arange(len(cells))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("share of windows with contact"); ax.set_ylim(0, 1.05)
    ax.set_title("M1 contact-window share, v1.3 schedule, prand=train (windows: 32-tick context + T = 8 / 16)", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main(audit_json, out_dir):
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    records = json.loads(pathlib.Path(audit_json).read_text())
    eps = []
    for title, s, u in episodes(records):
        tn, sn = fine(NEW, s, u); to, so = fine(OLD, s, u)
        eps.append((title, s, u, tn, sn, to, so))
        n = NEW.n_of(s)
        print(f"{title}: new min gap {min_gaps(NEW, sn, n).min():+.3e} px, old {min_gaps(OLD, so, n).min():+.3f} px")
    gap_figure(eps, out/"f1_min_gap.png")
    episode_gif(eps, out/"f1_contact_episodes.gif")
    share_figure(records, out/"f1_contact_share.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])

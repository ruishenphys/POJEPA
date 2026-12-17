"""WALLC1 figures: the pressed-disc stall before / after the wall-contact fix, and the bit-identity scan summary.

  python tools/wallc1_figs.py trace SRC_DIR OUT_JSON      run the fig7-type case tick by tick on the tree at SRC_DIR (stops at
                                                           the first tick slower than TICK_LIMIT_S or an integrator error)
  python tools/wallc1_figs.py plot OLD_TRACE NEW_TRACE OLD_SCAN NEW_SCAN OUT_DIR
  python tools/wallc1_figs.py gif SRC_DIR OUT_GIF                 the case rendered by the dataset renderer (WALLC1 tree)

Case (as the V14-split fig7 example, M2 tilt at the C3 weakest corner): forced_bodies gravity mode, one disc of mass 1 at
(128, 240) moving up at 0.3 px/tick, gamma 0.2, mu_k 0.15, mu_s / mu_k 1.5, u = (0.04, 0.5) for 64 ticks (tilt 0.75 px/tick^2
into the top wall, 0.06 along it).
"""
import json
import _thread
import threading
import sys
import time

TICK_LIMIT_S = 20
CASE = {"x0": [128., 240.], "v0": [0., .3], "gamma": .2, "mu": .15, "ratio": 1.5, "u": [.04, .5], "ticks": 64}


def trace(src, out):
    sys.path.insert(0, src)
    import numpy as np
    from po_jepa.physlaw import mechanics as M
    from po_jepa.physlaw.core import Setup
    fb = M.ForcedBodies()
    s = fb.setup(1, params={"gamma": CASE["gamma"], "mu": CASE["mu"], "ratio": CASE["ratio"], "mode": "gravity", "m0": 1.})
    s = Setup(s.system, 1, s.params, s.meta, {"n": 1, "x0": np.array([CASE["x0"]]), "v0": np.array([CASE["v0"]])}, s.appearance)
    y = fb.initial(s)
    rows, rec, stop = [], {}, "completed"

    for t in range(CASE["ticks"]):
        t0 = time.time()
        timer = threading.Timer(TICK_LIMIT_S, _thread.interrupt_main); timer.daemon = True; timer.start()
        try:
            y = fb.tick(y, np.array(CASE["u"]), s, record=rec, tick_index=t)
        except KeyboardInterrupt:
            stop = f"tick {t} still running after {TICK_LIMIT_S} s"; break
        except RuntimeError as e:
            stop = f"tick {t}: RuntimeError: {e}"; break
        finally:
            timer.cancel()
        ev = rec.get("events", [])
        rows.append({"tick": t, "seconds": time.time()-t0, "state": y.tolist(),
                     "walls": sum(e[1] == "wall" for e in ev), "entries": sum(e[1] == "wall_contact" for e in ev)})
    json.dump({"src": src, "case": CASE, "stop": stop, "rows": rows,
               "events": [[float(e[0]), e[1], list(e[2]), bool(e[3])] for e in rec.get("events", [])],
               "wall_contact_ticks": rec.get("wall_contact_ticks", [])}, open(out, "w"))
    print(stop, len(rows))


def plot(old_trace, new_trace, old_scan, new_scan, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path
    O, N = json.load(open(old_trace)), json.load(open(new_trace))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    top = 246.
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for tr, lab, c in ((O, "before (pre-WALLC1, d14f3de)", "#c0392b"), (N, "after (WALLC1)", "#2c7fb8")):
        t = [r["tick"]+1 for r in tr["rows"]]; st = np.array([r["state"] for r in tr["rows"]])
        ax[0, 0].plot([0]+t, [top-CASE["x0"][1]]+list(top-st[:, 1]), "-o", ms=2.5, color=c, label=lab)
        ax[0, 1].semilogy(t, [max(r["walls"], .8) for r in tr["rows"]], "-o", ms=2.5, color=c, label=lab)
        ax[1, 0].plot(t, [r["seconds"] for r in tr["rows"]], "-o", ms=2.5, color=c, label=lab)
    ax[0, 0].set(xlabel="tick", ylabel="gap to top wall  246 - y  (px)", title="Disc pressed into the top wall")
    ax[0, 0].set_ylim(-.05, 6.5)
    ent = [e[0] for e in N["events"] if e[1] == "wall_contact"]; stk = [e[0] for e in N["events"] if e[1] == "stick"]
    for x_, txt in ((ent, "plastic entry"), (stk, "stick")):
        for v in x_:
            ax[0, 0].axvline(v, ls=":", color="k", lw=.8); ax[0, 0].text(v+.5, 5.6 if txt == "stick" else 6.1, txt, fontsize=8)
    ax[0, 0].text(.98, .40, "before: " + O["stop"], color="#c0392b", fontsize=8, ha="right", transform=ax[0, 0].transAxes)
    ax[0, 0].legend(fontsize=8, loc="upper right")
    ax[0, 1].set(xlabel="tick", ylabel="cumulative elastic wall impacts", title="Bounce count (Zeno: grows geometrically; 0 drawn at 0.8)")
    ax[0, 1].legend(fontsize=8)
    if O["stop"] != "completed":
        ax[1, 0].plot([len(O["rows"])+1], [TICK_LIMIT_S], "x", ms=9, mew=2, color="#c0392b")
        ax[1, 0].annotate(O["stop"], (len(O["rows"])+1, TICK_LIMIT_S), (len(O["rows"])+4, TICK_LIMIT_S/3), fontsize=8,
                          color="#c0392b", arrowprops={"arrowstyle": "->", "color": "#c0392b"})
    ax[1, 0].set_yscale("log")
    ax[1, 0].set(xlabel="tick", ylabel="wall-clock seconds for the tick", title="Cost per tick"); ax[1, 0].legend(fontsize=8)
    # bit-identity summary
    A = {(r["block"], r["id"]): r for r in json.load(open(old_scan))["rows"]}
    B = {(r["block"], r["id"]): r for r in json.load(open(new_scan))["rows"]}
    blocks = sorted({k[0] for k in A})
    same = [sum(1 for k in A if k[0] == b and "sha" in A[k] and A[k].get("sha") == B[k].get("sha")
                and A[k].get("events") == B[k].get("events")) for b in blocks]
    tot = [sum(1 for k in A if k[0] == b) for b in blocks]
    y_ = np.arange(len(blocks))
    ax[1, 1].barh(y_, tot, color="#ddd", label="trajectories")
    ax[1, 1].barh(y_, same, color="#2ca25f", label="bit-identical (states + events)")
    for i, (s_, t_) in enumerate(zip(same, tot)):
        ax[1, 1].text(t_+3, i, f"{s_}/{t_}", va="center", fontsize=7)
    ax[1, 1].set_yticks(y_, [b.replace("forced_bodies", "M2").replace("oscillator_net", "M1") for b in blocks], fontsize=7)
    ax[1, 1].set(xlabel="trajectories", title="Registered v1.2 / v1.3 data: old vs new tree"); ax[1, 1].legend(fontsize=7)
    ax[1, 1].set_xlim(0, max(tot)*1.25)
    fig.suptitle("WALLC1: M2 tilt at the C3 weakest corner (gamma 0.2, mu_k 0.15, tilt 0.75 into the wall, 0.06 along it)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(out/"fig1_wall_contact_before_after.png", dpi=130)
    # zoom: last bounces and the contact phase of the new run
    st = np.array([r["state"] for r in N["rows"]]); t = np.array([r["tick"]+1 for r in N["rows"]])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(t, top-st[:, 1], "-o", ms=2.5); ax[0].set(xlabel="tick", ylabel="246 - y (px)", yscale="symlog",
                                                       title="gap (exactly 0 after the entry)")
    ax[1].plot(t, st[:, 2], "-o", ms=2.5, label="v_x (along the wall)"); ax[1].plot(t, st[:, 3], "-o", ms=2.5, label="v_y (normal)")
    ax[1].legend(fontsize=8); ax[1].set(xlabel="tick", ylabel="px/tick", title="velocities: slide, then stick")
    E = .5*(st[:, 2]**2+st[:, 3]**2); E0 = .5*(CASE["v0"][0]**2+CASE["v0"][1]**2)
    res = E-E0-(st[:, 4]-st[:, 5])
    ax[2].plot(t, res, "-o", ms=2.5); ax[2].set(xlabel="tick", ylabel="E - E0 - (W - D)", title="energy budget residual")
    for a in ax:
        for v in ent:
            a.axvline(v, ls=":", color="k", lw=.8)
    fig.tight_layout(); fig.savefig(out/"fig2_after_contact_detail.png", dpi=130)
    print("written", out)


def gif(src, out):
    """python tools/wallc1_figs.py gif SRC_DIR OUT_GIF: render the CASE trajectory (WALLC1 tree) at 4 frames per tick-pair."""
    sys.path.insert(0, src)
    import numpy as np
    from PIL import Image
    from po_jepa.physlaw import mechanics as M
    from po_jepa.physlaw.core import Setup
    fb = M.ForcedBodies()
    s = fb.setup(1, params={"gamma": CASE["gamma"], "mu": CASE["mu"], "ratio": CASE["ratio"], "mode": "gravity", "m0": 1.})
    s = Setup(s.system, 1, s.params, s.meta, {"n": 1, "x0": np.array([CASE["x0"]]), "v0": np.array([CASE["v0"]])}, s.appearance)
    states = fb.trajectory(s, np.tile(CASE["u"], (CASE["ticks"], 1)))
    frames = fb.draw(states, s)
    ims = [Image.fromarray(f).resize((384, 384), Image.NEAREST) for f in frames]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=120, loop=0)
    print("written", out, len(ims))


if __name__ == "__main__":
    if sys.argv[1] == "trace":
        trace(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "gif":
        gif(sys.argv[2], sys.argv[3])
    else:
        plot(*sys.argv[2:7])

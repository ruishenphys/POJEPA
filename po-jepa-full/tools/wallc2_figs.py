"""WALLC2 figures: the pressed-puck-pair stall before / after the disc-contact fix.

  python tools/wallc2_figs.py trace SRC_DIR OUT_JSON      run the reported case tick by tick on the tree at SRC_DIR (stops at the
                                                           first integrator error or a tick slower than TICK_LIMIT_S)
  python tools/wallc2_figs.py push SRC_DIR OUT_JSON       the two push0 cases of the tests (weak: held by static friction;
                                                           strong: both move), full trajectories with gaps and friction terms
  python tools/wallc2_figs.py plot OLD_TRACE NEW_TRACE PUSH_JSON OUT_DIR

Reported case (V14-split C4 endpoint corner, tilt_many_pucks id 30904): state at tick 56, constant tilt u = (0.35, 1.3e-4) with
G0 = 3.0 (1.05 px/tick^2 toward the right wall), gamma 0.2, mu_k 0.15, mu_s 0.225, both masses 2, ticks 56..63. The pre-WALLC2
tree raises "more than 64 events in one substep" at tick 58.
"""
import json
import _thread
import threading
import sys
import time

TICK_LIMIT_S = 120
Y56 = [245.99514902671893, 12.041724527650231, 226.06796119480424, 10.229354154403067, 0.18279127353980812,
       0.09605985424878578, -0.09010638876612842, -0.053217994201374755, 723.0422456909479, 726.107895920026]
U56 = [0.34999997438905234, 0.00013389422209887295]
SUB = 16          # recorded sub-tick resolution of the trace (positions every 1/SUB tick)


def _models(src):
    sys.path.insert(0, src)
    import numpy as np
    from po_jepa.physlaw import mechanics as M
    from po_jepa.physlaw.core import Setup

    class Tilt(M.ForcedBodies):
        G0 = 3.0
    return np, M, Setup, Tilt()


def trace(src, out):
    np, M, Setup, fb = _models(src)
    s = fb.setup(1, params={"gamma": .2, "mu": .15, "ratio": 1.5, "mode": "gravity", "m0": 2., "m1": 2.})
    st = Setup(s.system, 1, s.params, s.meta, {"n": 2, "x0": np.reshape(Y56[:4], (2, 2)), "v0": np.reshape(Y56[4:8], (2, 2))},
               s.appearance)
    y = np.array(Y56); rec = {}
    rows, stop = [{"t": 56., "y": y[:8].tolist()}], "completed"
    cost = []
    for t in range(56, 64):
        t0 = time.time()
        timer = threading.Timer(TICK_LIMIT_S, _thread.interrupt_main); timer.daemon = True; timer.start()
        try:
            for k in range(SUB):          # the tick's 64 substeps in SUB chunks (identical to one tick() call: same substeps)
                pass
            y = fb.tick(y, np.array(U56), st, record=rec, tick_index=t)
        except KeyboardInterrupt:
            stop = f"tick {t} still running after {TICK_LIMIT_S} s"; break
        except RuntimeError as e:
            stop = f"tick {t}: {e}"; cost.append({"tick": t, "seconds": time.time()-t0, "error": True}); break
        finally:
            timer.cancel()
        cost.append({"tick": t, "seconds": time.time()-t0, "error": False})
        rows.append({"t": float(t+1), "y": y[:8].tolist()})
    events = [[float(e[0]), e[1], list(e[2])] for e in rec.get("events", [])]
    json.dump({"src": src, "stop": stop, "rows": rows, "cost": cost, "events": events,
               "disc_contact_ticks": rec.get("disc_contact_ticks", []), "wall_contact_ticks": rec.get("wall_contact_ticks", [])},
              open(out, "w"))
    print(stop, [round(c["seconds"], 2) for c in cost])


def push(src, out):
    np, M, Setup, _ = _models(src)
    fb = M.ForcedBodies()
    res = {}
    for name, amp in (("weak", .3), ("strong", .5)):
        s = fb.setup(1, params={"gamma": 0., "mu": .3, "ratio": 1.5, "mode": "push0", "m0": 1., "m1": 1.})
        st = Setup(s.system, 1, s.params, s.meta, {"n": 2, "x0": np.array([[100., 128.], [120.001, 128.]]),
                                                   "v0": np.zeros((2, 2))}, s.appearance)
        u = np.tile([amp, 0.], (32, 1))
        t0 = time.time()
        tr = fb.truth(st, u)
        X = tr["states"]
        res[name] = {"seconds": time.time()-t0, "x": X[:, [0, 2]].tolist(), "v": X[:, [4, 6]].tolist(),
                     "gap": (np.hypot(X[:, 2]-X[:, 0], X[:, 3]-X[:, 1])-20.).tolist(),
                     "friction": [[f["friction_0"][0], f["friction_1"][0]] for f in tr["terms"]],
                     "action": [f["action_0"][0] for f in tr["terms"]],
                     "events": [[float(e[0]), e[1], list(e[2])] for e in tr["events"]]}
    json.dump(res, open(out, "w"))
    print({k: round(v["seconds"], 2) for k, v in res.items()})


def plot(old, new, pushf, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    A, B, P = json.load(open(old)), json.load(open(new)), json.load(open(pushf))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for d, lab, c in ((A, "before (5b45348)", "tab:red"), (B, "after (WALLC2)", "tab:blue")):
        t = [r["t"] for r in d["rows"]]
        y = np.array([r["y"] for r in d["rows"]])
        ticks = np.arange(56, 64)
        ev = d["events"]
        last = d["cost"][-1]["tick"]
        k = [t_ for t_ in ticks if t_ <= last]
        off = 0. if d is A else .4
        ax[0].bar(np.array(k)+off, [sum(1 for e in ev if int(e[0]) == t_ and e[1] == "collision") for t_ in k], width=.4,
                  color=c, label=f"elastic pair impacts, {lab}")
        ax[0].bar(np.array(k)+off, [sum(1 for e in ev if int(e[0]) == t_ and e[1] in ("wall", "wall_contact")) for t_ in k],
                  width=.4, bottom=[sum(1 for e in ev if int(e[0]) == t_ and e[1] == "collision") for t_ in k], color=c, alpha=.4,
                  label=f"wall impacts, {lab}")
        g = np.hypot(y[:, 2]-y[:, 0], y[:, 3]-y[:, 1])-20.
        ax[1].semilogy(t, np.maximum(np.abs(g), 1e-16), "-o", color=c, label=lab)
        ax[2].bar([cc["tick"]+(0. if d is A else .4) for cc in d["cost"]], [cc["seconds"] for cc in d["cost"]], width=.4,
                  color=c, label=lab)
        for cc in d["cost"]:
            if cc["error"]:
                ax[2].annotate("raises: >64 events\nin one substep", (cc["tick"], cc["seconds"]), color=c, fontsize=8,
                               xytext=(cc["tick"]-1.5, 8), arrowprops={"arrowstyle": "->", "color": c})
    ax[0].set_xlabel("tick"); ax[0].set_ylabel("events in the tick (recorded up to the error)")
    ax[0].set_title("Reported case: two pucks tilted into the right wall")
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("tick"); ax[1].set_ylabel("|gap| between the pucks (px)"); ax[1].set_title("Pair gap at tick ends")
    ax[1].legend(fontsize=8)
    ax[2].set_xlabel("tick"); ax[2].set_ylabel("wall-clock seconds per tick"); ax[2].set_title("Integrator cost per tick")
    ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"fig1_reported_case_before_after.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for col, name in enumerate(("weak", "strong")):
        d = P[name]; t = np.arange(-1, len(d["x"])-1)
        x = np.array(d["x"]); v = np.array(d["v"]); f = np.array(d["friction"])
        ax[0, col].plot(t, x[:, 0], label="disc 0 (pushed)"); ax[0, col].plot(t, x[:, 1], label="disc 1 (struck)")
        ax[0, col].set_ylabel("x (px)"); ax[0, col].legend(fontsize=8)
        ax[0, col].set_title({"weak": "push 0.525 px/tick^2 into a disc at rest: held by static friction",
                              "strong": "push 0.875 px/tick^2: the pair moves as one"}[name], fontsize=10)
        ax[1, col].plot(t, f[:, 0], label="friction on disc 0"); ax[1, col].plot(t, f[:, 1], label="friction on disc 1")
        ax[1, col].plot(t, d["action"], "k:", label="push on disc 0")
        ax[1, col].axhline(-.45, color="gray", lw=.6, ls="--"); ax[1, col].text(t[-1]-12, -.43, "-mu_s m = -0.45", fontsize=8)
        ax[1, col].set_xlabel("tick"); ax[1, col].set_ylabel("force x (mass px/tick^2)"); ax[1, col].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"fig2_push_into_resting_disc.png", dpi=130); plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "trace":
        trace(sys.argv[2], sys.argv[3])
    elif cmd == "push":
        push(sys.argv[2], sys.argv[3])
    else:
        plot(*sys.argv[2:6])

"""Post-generation acceptance (Jerry 2026-12-17 16:03 UTC; learnability.AcceptRule) for the two V14-collide-table rows.

unequal_collisions (M3): the production generator itself, UnequalCollisions("v1.4").accept(id): every full-window segment of
  the id's plan is judged on the true dynamics (zeroed from its start, largest per-disc difference, px); one below 3 sigma
  rejects the id and the whole trajectory (initial values, coefficients, prefix and suffix actions) is redrawn with
  learnability.retry_entropy on every stream, the protocol class of attempt 0 kept. Attempt 0 is bit-identical to v1.4
  without acceptance.
bouncing_balls: learnability.SceneModel on the production tick (second_order.BouncingBalls.v14().tick, per row, with the
  wall check), n = 3, readout 48 px per unit; coefficients from the v1.4 box (drive and drag from schedule.V14_PHYSICS,
  restitution [0.6, 0.95], held-out combination restitution hi & drag lo); initial state = BouncingBalls.initial_from plus
  the zero-action pre-run tick (as SecondOrder.start). generate_accepted on the training box and on the end-point corner
  (drive lo, drag hi, restitution lo). A failing segment whose push drives ball 0 into a wall it touches is labelled
  "wall" (exempt reason; it still rejects, exempt_rejects True, Jerry 16:03).

Usage:
  python tools/v14_collide_accept.py m3 OUT.json FIRST N          ids FIRST .. FIRST+N-1
  python tools/v14_collide_accept.py bb OUT.json SEED N {train,corner}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa import second_order, variants  # noqa: E402
from po_jepa.physlaw import collisions, learnability as LN, schedule as S  # noqa: E402

BB_N = 3
BB_PX = 48.
BB_CORNER = {"drive": "lo", "drag": "hi", "restitution": "lo"}
WALL_GAP = .05          # ball 0 counts as touching a wall when its centre is within this of the reachable limit W - R


def bb_box() -> dict:
    k = S.V14_PHYSICS["bouncing_balls"]
    return {"restitution": (.6, .95, False), "drag": (float(k["drag"][0]), float(k["drag"][1]), False),
            "drive": (float(k["drive"][0]), float(k["drive"][1]), True)}


def bb_model() -> LN.SceneModel:
    B = second_order.BouncingBalls.v14()
    box = bb_box()
    combos = variants.PRAND_COMBOS["bouncing_balls"]

    def row(P, r):
        return {"n": BB_N, **{k: float(v[r]) for k, v in P.items() if k != "n"}}

    def step(q, u, P):
        out = np.empty_like(q)
        for r in range(len(q)):
            p = row(P, r)
            out[r] = B.tick(q[r], u[r], p)
            B.check(out[r], p)
        return out

    def positions(q):
        return BB_PX*q[..., :2*BB_N].reshape(*q.shape[:-1], BB_N, 2)

    def draw(g, corner=None):
        return {**LN.draw_box(box, combos, g, corner), "n": BB_N}

    def initial(g, p):
        p = {**p, "n": BB_N}
        q = B.initial_from(g, p)
        return B.tick(q, np.zeros(2), p)                 # the pre-run tick of SecondOrder.start

    return LN.SceneModel("bouncing_balls", step, positions, draw, initial, dict(BB_CORNER))


def bb_wall(model, P_i, X_i, U_i, a, b):
    """'wall' when, at some tick of the segment, ball 0 touches a wall and the push points into it; else None."""
    lim = second_order.BouncingBalls.W-second_order.BouncingBalls.R-WALL_GAP
    for t in range(a, b):
        x = X_i[t, :2]
        u = U_i[t]
        if any(abs(x[j]) >= lim and u[j]*np.sign(x[j]) > .5*np.hypot(*u) for j in (0, 1)):
            return "wall"
    return None


def bb_rule(**kw) -> LN.AcceptRule:
    return LN.AcceptRule(exempt=bb_wall, **kw)


def run_bb(out, seed, n, box):
    model = bb_model()
    t = time.time()
    R = LN.generate_accepted(model, n, bb_rule(), seed=seed, corner=model.corner if box == "corner" else None,
                             schedule_system="bouncing_balls")
    a = R["acceptance"]
    a["seconds"] = round(time.time()-t)
    Path(out).write_text(json.dumps({"bouncing_balls/"+box: a, "seed": seed}, indent=1))
    print("bb", box, seed, a["rejected"], "/", a["generated"], a["exempt_reasons"], a["seconds"], "s", flush=True)
    return R


def run_m3(out, first, n):
    M = collisions.UnequalCollisions(protocol="v1.4")
    rule = LN.AcceptRule()
    t = time.time()
    rej, gen, cut, by_cls, by_len, ids = 0, 0, 0, {}, {}, []
    for tid in range(first, first+n):
        r = M.accept(tid, rule)
        gen += 1+len(r["rejected"]); rej += len(r["rejected"]); cut += r["cut_fail"]
        if r["rejected"]:
            ids.append(tid)
            M._attempt[tid] = 0
            c = M.plan(tid)["cls"]
            M._attempt[tid] = r["attempt"]
            by_cls[c] = by_cls.get(c, 0)+len(r["rejected"])
            for _, fails in r["rejected"]:
                for a, b, _ in fails:
                    by_len[f"{c}/{b-a}"] = by_len.get(f"{c}/{b-a}", 0)+1
    share = rej/gen
    a = {"n": n, "ids": [first, first+n-1], "generated": gen, "rejected": rej, "reject_share": share,
         "alarm": bool(share > rule.max_reject), "rejected_by_class": by_cls, "failing_by_class_length": by_len,
         "cut_fail_counted_accepted": cut, "first_attempt_rejected_ids": ids, "sigma": rule.sigma,
         "line_px": rule.k*rule.sigma, "seconds": round(time.time()-t)}
    Path(out).write_text(json.dumps({"unequal_collisions/train": a}, indent=1))
    print("m3", rej, "/", gen, by_cls, a["seconds"], "s", flush=True)
    return a


if __name__ == "__main__":
    if sys.argv[1] == "m3":
        run_m3(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        run_bb(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])

"""PEXAM5 (spec §13): simulator-level validation of the physics exam on per-trajectory-parameter (prand) data — no rendering
(except a bitwise frame check on a few windows), no encoder, no reader, no model.

For one scene and one tier (prand = train | combo | extrap), over the test windows (first --ntest test trajectories x their
registered starts):
1. the true law from the simulator's true start, run on this trajectory's own parameters (physics_exam.window_variant),
   reproduces the dataset's states (all windows; max abs difference reported, pass <= 1e-9 as pexam3_validate's assert —
   double well differs by 1 ulp in some windows, the vectorised x**3) and its frames bit for bit (first --frames windows);
2. spec §12.1 relative consequence D of every direction law (16 x 4 doses) and every qualitative law, per readout
   (Q-main position; second-order scenes also the secant velocity; Q-cf position) and T, and how many of the 16 directions
   reach each tier (spec §12.2) — the "can the tiers be reached" table of each tier's own data (spec §13.2);
3. the same D per prand_meta stratum (combo: which pair; extrap: which parameter), descriptive (spec §13.3).
usage: python -I pexam5_simcheck.py --scene double_well|wave|multi_particle|... --prand train|combo|extrap [--ntest 20]
       [--workers 1] [--out DIR]
"""
import argparse, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--prand", required=True, choices=("train", "combo", "extrap"))
ap.add_argument("--ntest", type=int, default=20); ap.add_argument("--frames", type=int, default=4)
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--out", default="/home/user/pexam5work/simcheck")
args = ap.parse_args()

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import numpy as np  # noqa: E402
from po_jepa import datasets, physics_exam as pe, physics_exam_classical as pc, physics_exam_tiers as pt, systems, variants  # noqa: E402
from po_jepa.runtime import state_readout  # noqa: E402

NAME = args.scene
CLASSICAL = NAME in pc.PRAND_SCENES
if CLASSICAL:
    DS = pc.scene_string(NAME, args.prand)
elif NAME == "double_well":
    DS = f"double_well~prand={args.prand}:2000"
elif NAME == "wave":
    DS = f"wave~prand={args.prand}:2000"
else:
    raise SystemExit(f"{NAME}: no per-trajectory parameter table")
datasets._set_for_tests(datasets.parse(DS))
SPEC = datasets.active(); V = SPEC.knobs; S = systems.get(NAME)
SECOND = CLASSICAL and NAME in pc.SECOND_ORDER
TIMES = pe.TIMES; H = max(TIMES); NT = len(TIMES)
PARAMS = dict(V.params)                 # geometry only (readout targets)


def laws():
    if CLASSICAL:
        L = pc.exam_laws(NAME, single_doses=())
    else:
        L = [l for l in pe.corrected_law_set(NAME, single=False)]
    return L


LAWS = laws()


def states_of(tid):
    """(states the law simulators take [33, ...], hidden states [33, d], tick -1 state (classical second order) or None)."""
    if CLASSICAL:
        if SECOND:
            st, _ = S.frames_with_prev(tid)
            return st[1:], st[1:], st[0]
        st, _ = S.frames(tid)
        return st, st, None
    st, _ = S.frames(tid)
    return (st if NAME == "double_well" else S.variant_trajectory(tid, V)), st, None


def sim(v, z0, u, law):
    """-> full states at TIMES [NT, ...] and the tick s+T-1 states (classical second order: secant velocity)."""
    if CLASSICAL:
        traj = pc.simulate(NAME, v, z0, u, law, H)
        return traj
    if NAME == "double_well":
        return pe.simulate_double_well(v, z0[None], u[None], [law], H)[0]
    out = pe.simulate_wave(v, z0[None], u[None], [law], tuple(range(1, H+1)))[0]
    return np.concatenate((z0[None], out))


def hidden(traj):
    return S.hidden(traj) if NAME == "wave" else traj


def ys(traj):
    """trajectory [H+1, ...] (ticks s..s+H) -> {readout: targets [NT, y]}."""
    hdn = hidden(traj)
    out = {"pos": state_readout.targets(NAME, hdn[list(TIMES)], PARAMS)}
    if SECOND:
        out["vel"] = pc.secant_velocity(NAME, V, traj[1:], traj[0])[[T-1 for T in TIMES]]
    return out


def counterfactual(tid, s):
    if CLASSICAL:
        return pc.counterfactual_controls(tid, V, s, H)[0][s:s+H]
    donor = datasets.donor_id(tid, SPEC)
    return systems.applied_ticks(donor, V, systems.commanded_controls(donor))[s:s+H]


def window(job):
    w, tid, s, check_frames = job
    full, hdn, prev = states_of(tid)
    vr = pe.window_variant(NAME, V, tid)
    u = systems.applied_ticks(tid, V, systems.commanded_controls(tid))[s:s+H]
    ucf = counterfactual(tid, s)
    true = sim(vr, full[s], u, pe.TRUE_LAW)
    same = float(np.abs(true-full[s:s+H+1]).max())       # 0 = bit for bit; double well can differ by 1 ulp (vectorised x**3)
    frames_same = None
    if check_frames:
        ticks = np.arange(s, s+H+1)
        fr = S.frames_with_prev(tid)[1][1:] if SECOND else S.frames(tid)[1]
        img = pc.render(S, V, tid, true, ticks) if CLASSICAL else pe.render(S, V, tid, true, ticks)
        frames_same = bool(np.array_equal(img, fr[ticks]))
    start = {"pos": state_readout.targets(NAME, hidden(full[s:s+1]), PARAMS)[0]}
    if SECOND:
        pv = prev if s == 0 else full[s-1]
        start["vel"] = pc.secant_velocity(NAME, V, full[s:s+1], pv)[0]
    y = {a: [] for a in ("u", "cf")}
    for l in LAWS:
        y["u"].append(ys(sim(vr, full[s], u, l)))
        y["cf"].append(ys(sim(vr, full[s], ucf, l)))
    return w, same, frames_same, start, y


def main():
    t0 = time.time()
    wins = [(t, s) for t in list(SPEC.split_range("test"))[:args.ntest] for s in datasets.test_start_ticks(t)]
    jobs = [(w, t, s, w < args.frames) for w, (t, s) in enumerate(wins)]
    if args.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(args.workers) as pool:
            res = sorted(pool.map(window, jobs), key=lambda r: r[0])
    else:
        res = [window(j) for j in jobs]
    names = [l.name for l in LAWS]
    readouts = ["pos"]+(["vel"] if SECOND else [])
    strata = []
    for t, _ in wins:
        m = variants.prand_meta(NAME, args.prand, t)
        strata.append("combo:"+"+".join(m["combo"]) if "combo" in m else "extrap:"+m["extrap"] if "extrap" in m else "all")
    strata = np.array(strata)
    rep = dict(scene=NAME, dataset=DS, prand=args.prand, ntest=args.ntest, windows=len(wins), laws=names,
               true_law_bitwise=all(r[1] == 0 for r in res), true_law_maxabs=max(r[1] for r in res),
               true_law_pass=all(r[1] <= 1e-9 for r in res), frames_bitwise=all(r[2] for r in res if r[2] is not None),
               frames_checked=sum(r[2] is not None for r in res), tiers=dict(pt.TIERS), readouts={})
    dir_idx = {(l.direction, l.dose): i for i, l in enumerate(LAWS) if l.direction >= 0} if not CLASSICAL else \
        {(int(n[3:5]), l.dose): i for i, (n, l) in enumerate(zip(names, LAWS)) if n.startswith("dir")}
    J = sorted({j for j, _ in dir_idx}); doses = sorted({p for _, p in dir_idx})
    for ro in readouts:
        Ly_u = np.array([[r[4]["u"][i][ro] for i in range(len(LAWS))] for r in res])      # [W, L, NT, y]
        Ly_c = np.array([[r[4]["cf"][i][ro] for i in range(len(LAWS))] for r in res])
        y0 = np.array([r[3][ro] for r in res])
        cons = {"main": pt.consequences(Ly_u, Ly_u[:, 0], y0, "main"),
                "cf": pt.consequences(np.stack((Ly_u, Ly_c), 1), np.stack((Ly_u[:, 0], Ly_c[:, 0]), 1), None, "cf")}
        for q, (d, m) in cons.items():
            key = f"{q}_{ro}"; rep["readouts"][key] = {}
            for t, T in enumerate(TIMES):
                def table(rows):
                    D = pt.relative_consequence(d[rows, :, t], m[rows, t])
                    grid = np.array([[D[dir_idx[j, p]] for p in doses] for j in J])
                    return D, grid
                D, grid = table(np.arange(len(res)))
                reach = {k: int(np.isfinite(pt.interpolate_tier(grid, grid, r)).sum()) for k, r in pt.TIERS}
                cell = dict(D_dir_median={f"{p:g}": float(np.median(grid[:, i])) for i, p in enumerate(doses)},
                            reach=reach, admissible_by_reach={k: v >= pt.MIN_REACH for k, v in reach.items()},
                            motion_mean=float(m[:, t].mean()),
                            D_qual={n: float(D[i]) for i, (n, l) in enumerate(zip(names, LAWS)) if l.kind})
                st_rep = {}
                for sname in sorted(set(strata)):
                    rows = np.flatnonzero(strata == sname)
                    Ds, gs = table(rows)
                    st_rep[sname] = dict(windows=int(len(rows)), D_dir_median={f"{p:g}": float(np.median(gs[:, i])) for i, p in enumerate(doses)},
                                         reach={k: int(np.isfinite(pt.interpolate_tier(gs, gs, r)).sum()) for k, r in pt.TIERS})
                cell["strata"] = st_rep
                rep["readouts"][key][T] = cell
                print(NAME, args.prand, key, T, cell["D_dir_median"], reach, flush=True)
    rep["seconds"] = time.time()-t0
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{NAME}_{args.prand}.json").write_text(json.dumps(rep, indent=1, default=float))
    print("saved", out / f"{NAME}_{args.prand}.json", "true law maxabs", rep["true_law_maxabs"], "frames bitwise", rep["frames_bitwise"], f"{rep['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

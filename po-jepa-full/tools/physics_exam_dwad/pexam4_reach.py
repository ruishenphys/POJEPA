"""PEXAM4 (spec §12.2): can the three tiers be reached? Simulator only — no rendering, no encoder, no reader, no model.
For one scene: writes a stub answers file (laws, directions, windows, simulator truth) under <work>/<scene>/reach/answers,
runs `pexam3_validate.py dphys` on it (so the replay path is exercised end to end), and reports per readout and T the
relative consequence D of every direction law (spec §12.1) and how many of the 16 directions reach each tier.
The tier values were fixed in spec §12 before this was run; this only reports (spec §12 header).
usage: python -I pexam4_reach.py --scene dw|ad|wave [--work DIR] [--ntest 60]
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True, choices=("dw", "ad", "wave"))
ap.add_argument("--work", default="/tmp/pexam4_reach"); ap.add_argument("--ntest", type=int, default=60)
ap.add_argument("--prand", default=None, choices=("train", "combo", "extrap"), help="PEXAM5 (spec §13): the tier's data")
a = ap.parse_args()
PR = ["--prand", a.prand] if a.prand else []
HERE = Path(__file__).resolve().parent
work = Path(a.work)
sys.argv = [str(HERE / "pexam3_validate.py"), "--scene", a.scene, "--work", str(work), "--enc", "dinov2s", *PR, "dphys", "--tag", "reach",
            "--ntest", str(a.ntest)]
sys.path.insert(0, str(HERE))
import pexam3_validate as V  # noqa: E402
import numpy as np  # noqa: E402
from po_jepa import physics_exam_tiers as pt  # noqa: E402

laws = V.law_list(False); wins = V.windows(a.ntest); NT = len(V.TIMES)
truth = []
for tid, s in wins:
    st, full = V.full_states(tid)
    donor = V.datasets.donor_id(tid, V.SPEC)
    us = [V.systems.applied_ticks(i, V.V, V.systems.commanded_controls(i))[s:s+V.T8] for i in (tid, donor)]
    truth.append([V.targets(V.hidden_of(V.simulate(full[s], u, [V.pe.TRUE_LAW], tid)[0])) for u in us])
truth = np.array(truth)
out = V.ROOT / "answers"; out.mkdir(parents=True, exist_ok=True)
np.savez(out / f"reach_base_n{a.ntest}.npz", truth=truth, laws=np.array([l.name for l in laws]), law_dose=np.array([l.dose for l in laws]),
         law_dir=np.array([l.direction for l in laws]), law_param=np.array([l.param for l in laws]),
         law_kind=np.array([l.kind for l in laws]), wins=np.array(wins), directions=V.pe.random_directions(V.NAME), **V.window_params(wins))
subprocess.run([sys.executable, "-I", str(HERE / "pexam3_validate.py"), "--scene", a.scene, "--work", str(work), *PR, "dphys", "--tag", "reach",
                "--ntest", str(a.ntest)], check=True, env=dict(os.environ))
q = np.load(out / f"reach_base_n{a.ntest}.dphys.npz")
law_y = q["law_y"]; tr = law_y[:, :, 0]
cons = {"main": pt.consequences(law_y[:, 0], tr[:, 0], q["start_y"], "main"), "cf": pt.consequences(law_y, tr, None, "cf")}
names = [l.name for l in laws]
rep = {}
for ro, (d, m) in cons.items():
    rep[ro] = {}
    for t, T in enumerate(V.TIMES):
        D = pt.relative_consequence(d[:, :, t], m[:, t])
        grid = np.array([[D[names.index(f"dir{j:02d}@{p*100:g}%")] for p in V.pe.DOSES] for j in range(16)])
        reach = {k: int(np.isfinite(pt.interpolate_tier(grid, grid, r)).sum()) for k, r in pt.TIERS}
        rep[ro][T] = dict(D_dir_median={f"{p:g}": float(np.median(grid[:, i])) for i, p in enumerate(V.pe.DOSES)},
                          D_dir_min50=float(grid[:, -1].min()), reach=reach,
                          D_qual={l.name: float(D[i]) for i, l in enumerate(laws) if l.kind})
        print(a.scene, ro, T, rep[ro][T], flush=True)
(V.ROOT / "reach.json").write_text(json.dumps(rep, indent=1))

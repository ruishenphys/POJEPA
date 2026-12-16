"""Synthetic check of pexam3_score.py against hand-computed §11 quantities (exits non-zero on mismatch)."""
import json, os, subprocess, sys
import numpy as np
REPO = os.environ.get("PEXAM_REPO", str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, REPO+"/src")
os.environ["PO_JEPA_DATASET"] = "double_well~gain=4:2000"
from po_jepa import physics_exam as pe
laws = pe.corrected_law_set("double_well"); L = len(laws); W = 40; NT = 4
rng = np.random.default_rng(1)
truth = rng.normal(size=(W, 2, NT, 2))*10
def bias_of(l):
    if l.name == "true": return 0.
    if l.kind: return 15.
    return abs(l.dose)*20*(1+.5*(l.direction % 3)) if l.direction >= 0 else abs(l.dose)*10
d = {}; R = ["linear_fine", "knn_fine", "linear_coarse", "knn_coarse"]
for r in R:
    lr = np.repeat(truth[:, :, None], L, 2).copy()
    for i, l in enumerate(laws):
        lr[:, 1, i, :, 0] += bias_of(l)          # only under u' -> main errors 0 except via cf
        lr[:, 0, i, :, 1] += bias_of(l)+2.       # main error = bias + 2 (floor 2)
    sc = np.zeros((W, 4, NT, 2)); sc[:, 0] = truth[:, 0]+[40, 0]; sc[:, 1] = truth[:, 0]+[50, 0]; sc[:, 2] = truth[:, 0]+[60, 0]
    sc[:, 3] = lr[:, 0, 0]
    d[f"law_{r}"] = lr; d[f"sc_{r}"] = sc; d[f"orc_{r}"] = truth+[3, 0]
wins = np.array([(1800+i//2, 5+i % 2) for i in range(W)])
os.makedirs("/tmp/synth2/dw/dinov2s/answers", exist_ok=True)
np.savez("/tmp/synth2/dw/dinov2s/answers/300app_base_n60.npz", truth=truth, laws=np.array([l.name for l in laws]),
         law_dose=np.array([l.dose for l in laws]), law_dir=np.array([l.direction for l in laws]), law_param=np.array([l.param for l in laws]),
         law_kind=np.array([l.kind for l in laws]), wins=wins, shortcuts=np.array(["static", "mean", "linex", "real"]), readers=np.array(R),
         clipped=0, law_nn=np.ones((W, 2, L, NT)), sc_nn=np.ones((W, 4, NT)), orc_nn=np.ones((W, 2, NT)), oracle_built=True,
         directions=pe.random_directions("double_well"), law_params=np.array(pe.LAW_PARAMS["double_well"]), **d)
subprocess.run([sys.executable, REPO+"/tools/physics_exam_dwad/pexam3_score.py", "--scene", "dw",
                "--work", "/tmp/synth2", "--reps", "100"], check=True, capture_output=True)
rep = json.load(open("/tmp/synth2/dw/dinov2s/report/report3_300app.json"))
c = rep["fine_main"]["cells"]["1"]
# main: floor error 0, static 40 -> e* = bias/40; power 1; theta = median_j bias(15%, j)/40
th = np.median([.15*20*(1+.5*(j % 3)) for j in range(16)])/38
ok = abs(c["power"]-38/40) < 1e-9 and abs(c["theta"]-th) < 1e-9 and c["theta_used"] == c["theta"]
ok &= abs(c["estar"]["linex"]-58/38) < 1e-9 and abs(c["estar"]["action_blind"]-15/38) < 1e-9
ok &= abs(c["oracle_readstart_estar"]-1/38) < 1e-9 and c["V2_pass"] and c["V3_shortcuts_fail"]
ok &= abs(c["single_param"]["a1+"]["estar15"]-1.5/38) < 1e-9
# cf: Delta-hat - Delta = (b, -(b+2)); floor (true law) = (0,-2); static = |Delta|
cf = rep["fine_cf"]["cells"]["1"]
dy = truth[:, 1, 0]-truth[:, 0, 0]; s = np.linalg.norm(dy, axis=-1).mean()
ok &= abs(cf["estar"]["action_blind"]-(np.hypot(15, 17)-2)/(s-2)) < 1e-9 and abs(cf["mean_err"]["static"]-s) < 1e-9
print("check_score3", "OK" if ok else "MISMATCH"); sys.exit(0 if ok else 1)

"""Synthetic check of pexam4_tiers.py against hand-computed spec §12 tiers (exits non-zero on mismatch).
Builds on check_score3.py's synthetic answers (main e* of direction law (j, p) = p*20*(1+.5*(j%3))/38) and adds a synthetic
dphys file whose relative consequence is known exactly: D(j, p) = p*(1+j%2) for Q-main and Q-cf, 0.5 for the qualitative
laws, |p| for the single-parameter laws."""
import json, os, subprocess, sys
import numpy as np
REPO = os.environ.get("PEXAM_REPO", str(__import__("pathlib").Path(__file__).resolve().parents[2]))
HERE = REPO+"/tools/physics_exam_dwad"
subprocess.run([sys.executable, HERE+"/check_score3.py"], check=True, capture_output=True)    # answers + report3 in /tmp/synth2
import json  # noqa: E402
base = "/tmp/synth2/dw/dinov2s"
d = np.load(base+"/answers/300app_base_n60.npz")
laws = [str(x) for x in d["laws"]]; ldir = d["law_dir"]; ldose = d["law_dose"]; lkind = d["law_kind"]
truth = d["truth"]; W, _, NT, Y = truth.shape; L = len(laws)
k = np.array([0. if n == "true" else .5 if str(kd) else abs(p)*(1+j % 2) if j >= 0 else abs(p) for n, j, p, kd in zip(laws, ldir, ldose, lkind)])
start = np.random.default_rng(2).normal(size=(W, Y))*10
law_y = np.zeros((W, 2, L, NT, Y))
dm = truth[:, 0]-start[:, None]                       # y - y_s
dc = truth[:, 1]-truth[:, 0]                          # Delta
law_y[:, 0] = truth[:, 0][:, None]+k[None, :, None, None]*dm[:, None]
law_y[:, 1] = truth[:, 1][:, None]+k[None, :, None, None]*(dc+dm)[:, None]    # law Delta = (1+k) Delta -> d_cf = k |Delta|
r3 = json.load(open(base+"/report/report3_300app.json"))     # pretend V8 passed except fine T = 2 (exercises the gate)
for g in ("fine", "coarse"):
    r3["V8"][g]["pass_by_T"] = {str(T): not (g == "fine" and T == 2) for T in (1, 2, 4, 8)}
json.dump(r3, open(base+"/report/report3_300app.json", "w"))
np.savez(base+"/answers/300app_base_n60.dphys.npz", law_y=law_y, start_y=start, laws=d["laws"], wins=d["wins"], reduced=False)
subprocess.run([sys.executable, HERE+"/pexam4_tiers.py", "--scene", "dw", "--work", "/tmp/synth2", "--reps", "100"], check=True, capture_output=True)
rep = json.load(open(base+"/report/report4_300app.json"))
ok = True
for key in ("fine_main", "fine_cf"):
    c = rep[key]["cells"]["1"]
    for p in (.05, .15, .30, .50):
        ok &= np.allclose(c["D_dir"][f"{p:g}"], [p*(1+j % 2) for j in range(16)], atol=1e-9)
c = rep["fine_main"]["cells"]["1"]
exp = {}
for name, r in (("light", .05), ("medium", .15), ("heavy", .30)):
    exp[name] = float(np.median([(r/(1+j % 2))*20*(1+.5*(j % 3))/38 for j in range(16)]))
    t = c["tiers"][name]
    ok &= abs(t["theta"]-exp[name]) < 1e-9 and t["reach"] == 16 and t["defined"] and abs(t["ci"][0]-exp[name]) < 1e-9
    ab = 15/38                                         # action_blind shortcut e*; static 1, mean 48/38, linex 58/38
    ok &= c["admission"][name]["V3_pass"] == bool(ab > exp[name]) and c["admission"][name]["resolved"]
    ok &= c["admitted"][name] is bool(ab > exp[name])          # V1 power, V2, V8, V6 pass; tier admitted iff V3 passes
    ok &= rep["fine_main"]["cells"]["2"]["admitted"][name] is False     # V8 failed at fine T = 2
ok &= abs(c["D_named"]["action_blind"]-.5) < 1e-9 and c["D_named_tier"]["action_blind"] == "heavy"
ok &= abs(c["D_named"]["a1+15%"]-.15) < 1e-9 and c["D_named_tier"]["a1+15%"] == "medium"
ok &= abs(c["D_named"]["a1-5%"]-.05) < 1e-9 and c["D_named_tier"]["a1-5%"] == "light"
ok &= rep["dimensions"]["accuracy"]["admitted"]["medium"] == [1, 4, 8] and rep["dimensions"]["temporal"]["admitted"]["medium"] == [4, 8]
ok &= rep["dimensions"]["mechanism"]["admitted"] is None and rep["dimensions"]["temporal"]["readouts"][0].startswith("stepwise")
# Codex PEXAM4 #6: a dphys file whose u' replay does not match the answers must be refused
bad = law_y.copy(); bad[:, 1, 0] += 3.
np.savez(base+"/answers/300app_base_n60.dphys.npz", law_y=bad, start_y=start, laws=d["laws"], wins=d["wins"], reduced=False)
r = subprocess.run([sys.executable, HERE+"/pexam4_tiers.py", "--scene", "dw", "--work", "/tmp/synth2", "--reps", "20"], capture_output=True)
ok &= r.returncode != 0 and b"u or u'" in r.stderr
print("check_score4", "OK" if ok else "MISMATCH", exp); sys.exit(0 if ok else 1)

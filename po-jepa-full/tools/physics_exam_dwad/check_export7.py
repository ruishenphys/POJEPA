"""Synthetic check of pexam7_export_dwad.py + pexam7_inputs.py on check_score4.py's answers (exits non-zero on mismatch):
the exported scene file must reproduce report4's theta_k and admission, and a synthetic model's verdicts must be the hand-computed ones.
Main e* of direction law (j, p) = p*20*(1+.5*(j%3))/38 and D(j, p) = p*(1+j%2) (see check_score3.py / check_score4.py)."""
import json, os, subprocess, sys
import numpy as np
REPO = os.environ.get("PEXAM_REPO", str(__import__("pathlib").Path(__file__).resolve().parents[2]))
HERE = REPO+"/tools/physics_exam_dwad"
sys.path.insert(0, REPO+"/src"); sys.path.insert(0, HERE)
subprocess.run([sys.executable, HERE+"/check_score3.py"], check=True, capture_output=True)          # answers + report3 in /tmp/synth2
base = "/tmp/synth2/dw/dinov2s"
d = np.load(base+"/answers/300app_base_n60.npz")
laws = [str(x) for x in d["laws"]]; ldir = d["law_dir"]; ldose = d["law_dose"]; lkind = d["law_kind"]
truth = d["truth"]; W, _, NT, Y = truth.shape; L = len(laws)
k = np.array([0. if n == "true" else .5 if str(kd) else abs(p)*(1+j % 2) if j >= 0 else abs(p) for n, j, p, kd in zip(laws, ldir, ldose, lkind)])
start = np.random.default_rng(2).normal(size=(W, Y))*10
law_y = np.zeros((W, 2, L, NT, Y)); dm = truth[:, 0]-start[:, None]; dc = truth[:, 1]-truth[:, 0]
law_y[:, 0] = truth[:, 0][:, None]+k[None, :, None, None]*dm[:, None]
law_y[:, 1] = truth[:, 1][:, None]+k[None, :, None, None]*(dc+dm)[:, None]
fd = np.arange(W) % 3
fdn = np.where(fd == 2, -1, fd)                                 # -1 = the two action sequences never differ within T8
np.savez(base+"/answers/300app_base_n60.dphys.npz", law_y=law_y, start_y=start, laws=d["laws"], wins=d["wins"], reduced=False, first_diff=fdn)
r3 = json.load(open(base+"/report/report3_300app.json"))     # as check_score4: pretend V8 passed except fine T = 2
for g in ("fine", "coarse"):
    r3["V8"][g]["pass_by_T"] = {str(T): not (g == "fine" and T == 2) for T in (1, 2, 4, 8)}
json.dump(r3, open(base+"/report/report3_300app.json", "w"))
run = lambda *a: subprocess.run([sys.executable, *a], check=True, capture_output=True)                # noqa: E731
run(HERE+"/pexam4_tiers.py", "--scene", "dw", "--work", "/tmp/synth2", "--reps", "100")
root = "/tmp/synth7"; scene = root+"/ID/double_well~gain=4:2000"
subprocess.run(["rm", "-rf", root], check=True)
# the true-law-only pass over the full set (prereg §9.3): the same 40 windows plus 40 more (trajectory + 100), true law only
rng = np.random.default_rng(7); ti = laws.index("true"); full = {}
more = lambda a: np.concatenate((a, a+rng.normal(size=a.shape)*.3))                                   # noqa: E731
for kk in d.files:
    a = d[kk]
    if kk.startswith("law_") and a.ndim >= 4:
        full[kk] = more(a[:, :, [ti]])
    elif kk in ("laws", "law_dose", "law_dir", "law_param", "law_kind"):
        full[kk] = a[[ti]]
    elif kk == "wins":
        full[kk] = np.concatenate((a, a+[100, 0]))
    elif a.ndim and a.shape[0] == W and kk != "truth":
        full[kk] = more(a)
    elif kk != "truth":
        full[kk] = a
full["truth"] = np.concatenate((truth, truth+rng.normal(size=truth.shape)))
for kk in d.files:                                              # true-law readings and shortcut readings keep their window errors on the copies
    if (kk.startswith("law_") or kk.startswith("sc_") or kk.startswith("orc_")) and d[kk].ndim >= 4 and d[kk].shape[-1] == Y:
        shift = (full["truth"][W:]-truth)[:, 0] if kk.startswith("sc_") else (full["truth"][W:]-truth)
        base_a = d[kk][:, :, [ti]] if kk.startswith("law_") else d[kk]
        full[kk] = np.concatenate((base_a, base_a+(shift[:, None] if kk.startswith("sc_") else shift[:, :, None] if kk.startswith("law_") else shift)))
full["cf_first_diff"] = np.where(np.concatenate((fd, fd)) == 2, 8, np.concatenate((fd, fd)))       # 8 = never within T8 (the 2.1 chain's convention)
full["donors"] = full["wins"][:, 0]+5
np.savez(base+"/answers/300app_base_true_n80.npz", **full)
fstart = np.concatenate((start, start+rng.normal(size=start.shape)))
np.savez(base+"/answers/300app_base_true_n80.dphys.npz", law_y=full["truth"][:, :, None], start_y=fstart, laws=full["laws"], wins=full["wins"])
run(HERE+"/pexam7_export_dwad.py", "--scene", "dw", "--work", "/tmp/synth2", "--out", scene+"/windows/scene.npz", "--no-reader-file",
    "--full-ntest", "80", "--full-out", scene+"/windows/scene_full.npz")
import pexam7_inputs as I  # noqa: E402
from po_jepa import physics_exam_inputs as X  # noqa: E402
pack = I.load_pack(scene+"/windows/scene.npz")
fpack = I.load_pack(scene+"/windows/scene_full.npz", pack)
rows, orep = X.check_overlap(pack, fpack)                        # prereg §9.3 overlap check on the exported pair
X.check_theta(pack)                                              # recomputed theta_k == report4's, every admitted tier
rep = json.load(open(base+"/report/report4_300app.json"))
ok = rows.tolist() == list(range(W)) and orep["truth_max"] == 0. and max(max(c.values()) for c in orep["cells"].values()) == 0.
ok &= len(fpack.wins) == 2*W and fpack.n == 2*pack.n and not fpack.laws and fpack.donors.tolist() == full["donors"].tolist()
ok &= fpack.first_diff.tolist() == np.concatenate((fdn, fdn)).tolist()
ok &= np.allclose(fpack.ref[("fine_main", "y")]["floor"], 2.) and np.allclose(fpack.ref[("fine_main", "y")]["static"], 40.)   # window errors kept on the copies
ok &= np.allclose(fpack.ref[("fine_main", "y")]["m"], np.linalg.norm(full["truth"][:, 0]-fstart[:, None], axis=-1))
ok &= np.allclose(fpack.ref[("fine_cf", "y")]["m"], np.linalg.norm(full["truth"][:, 1]-full["truth"][:, 0], axis=-1)) and np.allclose(fpack.ref[("fine_cf", "y")]["static"], fpack.ref[("fine_cf", "y")]["m"])
ok &= pack.doses == [.05, .15, .30, .50] and pack.first_diff.tolist() == fdn.tolist() and sorted(pack.ref) == [("coarse_main", "y"), ("fine_cf", "y"), ("fine_main", "y")]
for key in ("fine_main", "fine_cf", "coarse_main"):
    r = pack.ref[(key, "y")]
    for t, T in enumerate((1, 2, 4, 8)):
        c = rep[key]["cells"][str(T)]
        ok &= [bool(x) for x in r["adm"][t]] == [c["admitted"].get(n, False) for n in ("light", "medium", "heavy")]
    D = r["d"][:, :, :, 0].sum(2)/r["m"][:, 0].sum()
    ok &= np.allclose(D, [[p*(1+j % 2) for p in (.05, .15, .30, .50)] for j in range(16)], atol=1e-9)
r = pack.ref[("fine_main", "y")]
ok &= np.allclose(r["floor"], 2.) and np.allclose(r["static"], 40.) and np.allclose(r["dir"][4, 2], 2+.30*20*(1+.5*(4 % 3)))
ok &= not r["adm"][1].any()                                      # V8 failed at fine T = 2 (check_score4's gate)
ok &= X.admitted_cells(pack) == sorted(f"{dim}|{ro}|{T}|y" for dim, ro, Ts, key in (("accuracy", "fine_main", (1, 4, 8), "fine_main"), ("causal", "fine_cf", (1, 2, 4, 8), "fine_cf"),
                                       ("temporal", "stepwise", (4, 8), "fine_main"), ("spatial", "coarse_main", (1, 2, 4, 8), "coarse_main"))
                                       for T in Ts if rep[key]["cells"][str(T)]["admitted"]["medium"])
# a synthetic model: main error 2 + 38 e, cf error = floor + e (static - floor) with e just below / above the medium theta
th = {n: float(np.median([(rr/(1+j % 2))*20*(1+.5*(j % 3))/38 for j in range(16)])) for n, rr in (("light", .05), ("medium", .15), ("heavy", .30))}
# the model answers ALL windows of the full set; .real = the perception-floor reading (error 2); .start is arbitrary here (the synthetic
# "static" readings are not those of one start vector), so this call runs with a wide --tol; the default tolerance is tested in pytest
meta = {kk: str(v) for kk, v in fpack.meta.items()}
ft = full["truth"]; fdc = ft[:, 1]-ft[:, 0]
for arm, e in (("A1", th["medium"]-1e-3), ("A3", th["medium"]+1e-3)):
    pred = np.zeros((2*W, 2, NT, Y)); pred[:, 0] = ft[:, 0]; pred[:, 0, :, 1] += 2+38*e
    cf = fpack.ref[("fine_cf", "y")]; ecf = cf["floor"]+e*(cf["static"]-cf["floor"])
    u = fdc/np.linalg.norm(fdc, axis=-1, keepdims=True)
    pred[:, 1] = pred[:, 0]+fdc+ecf[..., None]*u
    real = ft[:, 0].copy(); real[..., 1] += 2
    np.savez(scene+f"/windows/{arm}_seed1703.npz", wins=full["wins"], times=np.array([1, 2, 4, 8]),
             **{"fine|y.pred": pred, "coarse|y.pred": pred, "stepwise|y.pred": pred[:, 0], "fine|y.real": real, "coarse|y.real": real,
                "fine|y.start": fstart, "coarse|y.start": fstart}, **meta)
json.dump({"A1": ["double_well"], "A3": ["double_well"]}, open(root+"/ID/expected.json", "w"))
out = subprocess.run([sys.executable, "-I", HERE+"/pexam7_inputs.py", "--root", root, "--draws", "100", "--tol", "100"], check=True, capture_output=True, text=True).stdout
det = json.load(open(root+"/ID/absolute_detail.json"))["runs"]["A1/double_well~gain=4:2000/seed1703"]
ok &= max(det["feature_check"]["real"].values()) < 1e-9 and det["trajectories"] == pack.n and det["full_set"]["trajectories"] == 2*pack.n
ok &= abs(det["estar_full_set"]["accuracy|fine_main|4|y"]-(th["medium"]-1e-3)) < 1e-9 and abs(det["estar_law_subset"]["causal|fine_cf|4|y"]-(th["medium"]-1e-3)) < 1e-9
n_adm = sum(int(r["adm"].sum()) for r in pack.ref.values())
ok &= pack.meta_reps == 100 and n_adm > 0 and f"theta_k intervals cross-checked {n_adm}\n" in out     # report4's resampled theta_k intervals reproduced
ab = json.load(open(root+"/ID/absolute.json"))
s = "double_well~gain=4:2000"
for arm, want in (("A1", "pass"), ("A3", "fail")):
    v = ab[arm][s]["1703"]
    ok &= v["accuracy"]["medium"]["verdict"] == want and v["accuracy"]["heavy"]["verdict"] == "pass" and v["accuracy"]["light"]["verdict"] == "fail"
    ok &= v["accuracy"]["medium"]["n_cells"] == 3 and v["temporal"]["medium"]["n_cells"] == 2 and v["temporal"]["medium"]["verdict"] == want
ok &= json.load(open(scene+"/trend_bins.json"))["first_difference"]["2"]["counts"] == {"0": 2*int((fd == 0).sum()), "1": 2*int((fd == 1).sum())}
ref = np.load(scene+"/reference.npz"); a1 = np.load(scene+"/A1_seed1703.npz")
ok &= ref["ids"].tolist() == sorted(set(full["wins"][:, 0].tolist())) and len(ref["ids"]) == 2*pack.n and np.allclose(ref["accuracy|fine_main|1|y.floor"], 4.) and np.allclose(ref["accuracy|fine_main|1|y.static"], 80.)
ok &= np.allclose(a1["accuracy|fine_main|4|y.err"], 2*(2+38*(th["medium"]-1e-3))) and "trend|all|4|y.err" in a1.files
# the exporter refuses a tier report that is not of exactly these answers / dphys files
r4 = base+"/report/report4_300app.json"; keep = open(r4).read()
for field in ("answers_sha256", "dphys_sha256"):
    json.dump({**rep, field: "0"*64}, open(r4, "w"))
    bad = subprocess.run([sys.executable, HERE+"/pexam7_export_dwad.py", "--scene", "dw", "--work", "/tmp/synth2", "--out", root+"/x.npz", "--no-reader-file"], capture_output=True)
    ok &= bad.returncode != 0 and not __import__("os").path.exists(root+"/x.npz")
open(r4, "w").write(keep)
print("check_export7", "OK" if bool(ok) else "MISMATCH"); sys.exit(0 if ok else 1)

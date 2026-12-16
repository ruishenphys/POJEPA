"""Synthetic end-to-end check of pexam2_tiers.py against hand-computed spec §12 tiers (exits non-zero on mismatch).
Builds answers for a second-order scene (pendulum: position and velocity) whose errors are exact per window, so every e* and
every resample is known: floor error 1, static 39 (range 38), direction law (j, p) error 1 + 20 p (1 + .5 (j mod 3)) so
e* = 20 p (1 + .5 (j mod 3)) / 38, and a dphys file with relative consequence D(j, p) = p (1 + j mod 2) on Q-main and twice that on Q-cf (action-blind 0.5),
velocity scaled per trajectory (see below). Then position theta_k = r_k * 20/38 on Q-main (median of r (20/38)(1 + .5 (j mod 3))
/(1 + j mod 2) over j) and half that on Q-cf.
Gates exercised: action-blind e* = 0.1 on the fine and coarse main readers (V3 passes light and medium, fails heavy), the fine
second reader has action-blind e* = 0.05 at T = 8 (V6 differs at medium there), V8 of the main reader fails velocity at T = 2."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
from po_jepa import physics_exam as pe, physics_exam_classical as pc  # noqa: E402

WORK = Path("/tmp/synth_tiers2"); SCENE = "pendulum"; ENC = "vjepa21"
ROOT = WORK / SCENE / ENC
shutil.rmtree(WORK, ignore_errors=True)
for d in ("answers", "probes", "report"):
    (ROOT / d).mkdir(parents=True)
TIMES = pe.TIMES; NT = len(TIMES); Y = 2
laws = pc.exam_laws(SCENE, doses=pe.DOSES, single_doses=(), qualitative=("action_blind",))
names = [l.name for l in laws]; L = len(names)
cf_laws = [l.name for l in laws if l.name != "true" and not l.param]
wins = np.array([(100+g, s) for g in range(10) for s in (0, 8, 16)]); W = len(wins)
rng = np.random.default_rng(1)
unit = rng.normal(size=(W, Y)); unit /= np.linalg.norm(unit, axis=1, keepdims=True)
U = unit[:, None].repeat(NT, 1)                                       # [W, NT, Y] error direction


def law_err(n, ab):
    if n == "true":
        return 1.
    if n == "action_blind":
        return ab
    j = int(n[3:5]); p = float(n.split("@")[1][:-1])/100
    return 1.+20*p*(1+.5*(j % 3))


BASE = {}
for v in ("", "v"):
    BASE[f"{v}truth"] = rng.normal(size=(W, NT, Y))*5
    dl = rng.normal(size=(W, NT, Y)); BASE[f"cf_{v}truth"] = dl*39/np.linalg.norm(dl, axis=-1, keepdims=True)


def answers(ab):
    """ab: action-blind error per T [NT] (Q-main). All readers read the same windows, so they share the truth."""
    out = dict(BASE)
    for v in ("", "v"):
        truth = BASE[f"{v}truth"]; delta = BASE[f"cf_{v}truth"]
        for k, e in (("floor", 1.), ("static", 39.), ("mean", 49.), ("linex", 59.)):
            out[f"{v}read_{k}"] = truth+e*U
        out[f"{v}law_read"] = np.stack([truth+(ab[None, :, None]*U if n == "action_blind" else law_err(n, 0)*U) for n in names], 1)
        out[f"{v}oracle_read"] = truth+2*U
        out[f"cf_{v}floor"] = delta+U; out[f"cf_{v}oracle"] = delta+2*U
        out[f"cf_{v}law_read"] = np.stack([np.zeros_like(delta) if n == "action_blind" else delta+law_err(n, 0)*U for n in cf_laws], 1)
    return out


files = {}
for reader, ab in (("linear400", [4.8]*NT), ("knn400", [4.8, 4.8, 4.8, 2.9]), ("coarse8_linear400", [4.8]*NT), ("knnc8_400", [4.8]*NT)):
    a = answers(np.array(ab))
    fn = f"{reader}_from_linear400_reduced_n10"
    np.savez(ROOT / "answers" / f"{fn}.npz", protocol="spec11_v3", vel_target="secant_v1", laws=np.array(names),
             law_param=np.array([l.param for l in laws]), law_dose=np.array([l.dose for l in laws]), cf_laws=np.array(cf_laws),
             wins=wins, clipped=0, shoot_fallback=0, shoot_ambiguous=0, main_reader="linear400", reader=reader, **a)
    files[reader] = fn
    (ROOT / "probes" / f"{reader}.npz").write_bytes(reader.encode())
    sha = hashlib.sha256(reader.encode()).hexdigest()
    vel = [True]*NT
    if reader == "linear400":
        vel[TIMES.index(2)] = False
    json.dump(dict(version=4, pass_by_T={"pos": [True]*NT, "vel": vel}, reader_sha256={f"{reader}.npz": sha},
                   window_list=[list(map(int, w)) for w in wins]), open(ROOT / "report" / f"v8_{reader}.json", "w"))
# dphys: Q-main D(j, p) = p (1 + j mod 2), Q-cf D = 2 p (1 + j mod 2) (action-blind 0.5 on both). Velocity scales every law's
# consequence by a per-trajectory factor c_g in {0.9, 1.1}, so its D varies over the resamples: D_b = D * C_b with
# C_b = sum c m / sum m over the resampled windows, and theta_k,b = r_k (20/38) / C_b (checked against the bootstrap below).
k = np.array([0. if n == "true" else .5 if n == "action_blind" else float(n.split("@")[1][:-1])/100*(1+int(n[3:5]) % 2) for n in names])
kc = np.where([n == "action_blind" for n in names], k, 2*k)
cw = np.where(wins[:, 0] % 2 == 0, .9, 1.1)
dph = {}
for v, key in (("", "law_y"), ("v", "vlaw_y")):
    t0 = BASE[f"{v}truth"]; dc = BASE[f"cf_{v}truth"]
    start = rng.normal(size=(W, Y))*10
    dm = t0-start[:, None]
    c_ = cw[:, None, None, None] if v else 1.
    ly = np.zeros((W, 2, L, NT, Y))
    ly[:, 0] = t0[:, None]+c_*k[None, :, None, None]*dm[:, None]
    ly[:, 1] = ly[:, 0]+dc[:, None]+c_*kc[None, :, None, None]*dc[:, None]       # law Delta = (1 + c kc) Delta
    dph[key] = ly; dph[f"{v}start_y"] = start
np.savez(ROOT / "answers" / f"{files['linear400']}.dphys.npz", law_y=dph["law_y"], vlaw_y=dph["vlaw_y"], start_y=dph["start_y"],
         vstart_y=dph["vstart_y"], laws=np.array(names), wins=wins, reduced=True)
mv = np.linalg.norm(BASE["vtruth"][:, 0]-dph["vstart_y"], axis=-1)                # velocity motion at T = 1
boots = list(pe.cluster_indices(wins[:, 0], pe.BOOT_REPS, pe.BOOT_SEED))
C = {"main": (cw*mv).sum()/mv.sum(), "cf": cw.mean()}
Cb = {"main": np.array([(cw[b]*mv[b]).sum()/mv[b].sum() for b in boots]), "cf": np.array([cw[b].mean() for b in boots])}
env = dict(os.environ, PEXAM_WORK=str(WORK))
r = subprocess.run([sys.executable, str(HERE / "pexam2_tiers.py"), "--scene", SCENE, "--enc", ENC, "--main", "linear400", "--knn", "knn400",
                    "--coarse", "coarse8_linear400", "--ntest", "10", "--reduced"], env=env, capture_output=True, text=True)
if r.returncode:
    print(r.stdout[-2000:], r.stderr[-4000:]); sys.exit("pexam2_tiers failed")
rep = json.load(open(ROOT / "report" / "report_s12_linear400_reduced.json"))
ok = True; why = []


def chk(cond, msg):
    global ok
    if not cond:
        ok = False; why.append(msg)


th = {n: r_*20/38 for n, r_ in (("light", .05), ("medium", .15), ("heavy", .30))}
for ro in ("main", "cf", "coarse8"):
    mode = "cf" if ro == "cf" else "main"; f2 = 2 if ro == "cf" else 1
    for q in ("pos", "vel"):
        c = rep["Q"][ro][q]["cells"]["1"]
        cq = C[mode] if q == "vel" else 1.
        for p in pe.DOSES:
            chk(np.allclose(c["D_dir"][f"{p:g}"], [f2*cq*p*(1+j % 2) for j in range(16)], atol=1e-9), f"D {ro} {q} {p}")
        for n, v in th.items():
            t = c["tiers"][n]
            lo = v/f2/cq if q == "pos" else float(np.percentile(v/f2/Cb[mode], 2.5))
            chk(abs(t["theta"]-v/f2/cq) < 1e-9 and t["reach"] == 16 and t["defined"] and abs(t["ci"][0]-lo) < 1e-9,
                f"theta {ro} {q} {n} {t['theta']} {t['ci']}")
        chk(abs(c["D_named"]["action_blind"]-.5*cq) < 1e-9, f"D_named {ro} {q}")
        chk(c["D_named_tier"]["action_blind"] == "heavy", f"D_named tier {ro} {q}")
        chk(abs(c["theta15_diag"]-.15*20*np.median([(1+.5*(j % 3)) for j in range(16)])/38) < 1e-9, f"theta15 {ro} {q}")
# action-blind e* = (4.8-1)/38 = 0.1: V3 passes light, medium, fails heavy on fine and coarse Q-main; cf action-blind e* = 1
c = rep["Q"]["main"]["pos"]["cells"]["1"]
chk([c["admission"][n]["V3_pass"] for n in th] == [True, True, False], "V3 tiers main")
chk(rep["Q"]["cf"]["pos"]["cells"]["1"]["admission"]["heavy"]["V3_pass"] is True, "V3 heavy cf")
adm = rep["readout_admitted"]
exp = {"main": {"light": [1, 4, 8], "medium": [1, 4], "heavy": []},          # vel V8 fails T=2; V6 differs at medium T=8
       "cf": {"light": [1, 4, 8], "medium": [1, 4, 8], "heavy": [1, 4, 8]},
       "coarse8": {"light": [1, 2, 4, 8], "medium": [1, 2, 4, 8], "heavy": []}}
for ro, e in exp.items():
    for n, Ts in e.items():
        chk([int(T) for T in adm[ro] if adm[ro][T][n]] == Ts, f"admitted {ro} {n}: {[T for T in adm[ro] if adm[ro][T][n]]}")
chk(rep["Q"]["main"]["pos"]["cells"]["8"]["admitted"]["medium"] is False and rep["Q"]["main"]["pos"]["cells"]["8"]["admitted"]["light"] is True, "V6 tier cell")
chk(rep["Q"]["main"]["pos"]["cells"]["2"]["admitted"]["medium"] is True and rep["Q"]["main"]["vel"]["cells"]["2"]["admitted"]["medium"] is False, "V8 per quantity")
dims = {k: v["admitted"] for k, v in rep["dimensions"].items()}
chk(dims["accuracy"]["medium"] == [1, 4] and dims["temporal"]["medium"] == [4] and dims["causal"]["heavy"] == [1, 4, 8]
    and dims["spatial"]["medium"] == [1, 2, 4, 8] and dims["mechanism"] is None, f"dimensions {dims}")
print("check_tiers2", "OK" if ok else "MISMATCH", why); sys.exit(0 if ok else 1)

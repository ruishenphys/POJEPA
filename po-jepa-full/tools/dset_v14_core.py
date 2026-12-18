"""Data spec v1.4, main scenes (double well, pendulum): scene models for physlaw.learnability, amplitude-floor calibration,
settle measurement and the v1.4 checks per readout error sigma. Simulation only: no encoding, no training.

The batched integrators are the ones of tools/dset_v13_mainscenes.py (checked against the repository code by its
check_against_repository). Pixels: double well 48 px per unit; pendulum bob = 80 px * (sin th, -cos th).

Pendulum: the models here are the planar-force pendulum (v1.3 action); the registered v1.4 pendulum is the one-dimensional
torque of tools/dset_v14_pendulum.py (Jerry 2026-12-17 15:22 UTC), drive [0.2, 0.6]. Pendulum boxes: PEND_SLOW was the registered pendulum (slow, larger drive, light damping; Jerry 2026-12-17 12:42 UTC card, option A); PEND_FAST is the
fast pendulum of v1.3 decision 1 = A with a larger drive (his 11:25 UTC reading "fast pendulum, stronger drive"). Both are
run; the registered row follows his card.

Usage:
  python tools/dset_v14_core.py calibrate DIR [sigma ...]   floors u_min(L) and settle per scene and sigma -> DIR/calibration.json
  python tools/dset_v14_core.py check DIR [sigma ...]       v1.4 rows per sigma (floors / settle of that sigma) and their checks
                                                            -> DIR/checks.json, DIR/checks.md
  python tools/dset_v14_core.py video DIR                   rendered + H.264-compressed size of v1.4 trajectories -> DIR/video_size.json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dset_v13_mainscenes as M  # noqa: E402
from po_jepa.physlaw import learnability as LN, schedule as S  # noqa: E402

SIGMAS = (1.0, 2.3, 4.0)
READ_CAP_HINT = LN.READ_CAP_PX    # px per tick, DG6 (48 since the encoder measurement, 2026-12-17; 64 was the first hint)

DW_V14 = dict(M.DW_RANGES)                                             # drive [3, 12] (decision 1 = A)
PEND_FAST = {"g_over_l": (5., 13., True), "damping": (0., .2, False), "drive": (2., 5., True)}
PEND_SLOW = {"g_over_l": (.5, 1.3, True), "damping": (0., .2, False), "drive": (.8, 2.4, True)}
PEND_INIT = {"init_angle": math.pi, "init_rate": 3.}                    # v1.3 A initial-value box (unchanged)

# v1.4 rows besides floors and settle (weights A, A0, B, C, D, E; push spec; A0 lengths; threshold grid)
ROW_SHAPE = {
    "double_well": dict(weights=(.45, .10, .15, 0., 0., .30), push=("range", (8, 16)), a0_push=(16, 32), threshold_grid=True),
    "pendulum": dict(weights=(.30, .10, .15, .20, 0., .25), push=("choice", (8, 12, 16)), a0_push=(16, 32),
                     threshold_grid=False),
}
SETTLE_KEY = {"double_well": "t_unfold", "pendulum": "t_first_peak"}   # first order: fully unfolded; oscillator: past 1st peak
LENGTHS = list(range(1, 17))+[24, 32]                                  # 17-32 take the floor measured at 24 / 32 (see floors())


def dw_model(ranges=None) -> LN.SceneModel:
    ranges = ranges or DW_V14
    return LN.SceneModel("double_well", lambda q, u, P: M.dw_tick(q, u, P),
                         lambda q: M.pixels("double_well", q)[..., None, :],
                         lambda g, corner=None: LN.draw_box(ranges, M.DW_COMBOS, g, corner),
                         lambda g, p: M.dw_initial(g),
                         {"drive": "lo", "a1": "hi", "k_y": "hi"})   # least drive, stiffest well (2 a1) and y spring


def pend_model(ranges=None, init_angle=math.pi, init_rate=3.) -> LN.SceneModel:
    ranges = ranges or PEND_SLOW

    def initial(g, p):                           # drawn at t = -1, one zero-action pre-run tick to t = 0 (as the generator)
        q = np.array([[g.uniform(-init_angle, init_angle), g.uniform(-init_rate, init_rate)]])
        return M.pend_tick(q, np.zeros((1, 2)), {k: np.array([v]) for k, v in p.items()})[0]

    return LN.SceneModel("pendulum", lambda q, u, P: M.pend_tick(q, u, P),
                         lambda q: M.pixels("pendulum", q)[..., None, :],
                         lambda g, corner=None: LN.draw_box(ranges, M.PEND_COMBOS, g, corner), initial,
                         {"drive": "lo", "g_over_l": "hi", "damping": "hi"})   # least drive, stiffest gravity, most damping


def models() -> dict:
    """key -> (schedule system, model)."""
    return {"double_well": ("double_well", dw_model()),
            "pendulum_slow": ("pendulum", pend_model(PEND_SLOW, **PEND_INIT)),
            "pendulum_fast": ("pendulum", pend_model(PEND_FAST, **PEND_INIT))}


def floors(cal: dict) -> dict:
    """{L: floor} for L = 1..32 from a calibration table over LENGTHS (17-23 take the max of the 16 and 24 floors, 25-32 the
    max of 24 and 32: conservative). Lengths with no floor (None) are dropped."""
    f = {int(k): v for k, v in cal.items() if not k.startswith("_")}
    out = {L: f[L] for L in range(1, 17)}
    for L in range(17, 33):
        a, b = (16, 24) if L < 24 else (24, 32)
        vals = [f[a], f[b]] if L not in (24, 32) else [f[L]]
        out[L] = None if any(v is None for v in vals) else max(vals)
    return {L: v for L, v in out.items() if v is not None}


def settle_range(st: dict, key: str) -> tuple:
    lo, hi = int(math.ceil(st[key]["75"])), int(math.ceil(st[key]["90"]))
    return max(lo, 1), max(hi, lo, 1)


def build_row(system: str, fl: dict, settle: tuple) -> S.SystemSchedule:
    """The v1.4 row of a sigma. A class whose every push length is dropped (e.g. B pulses 1-4 of the pendulum at large sigma)
    gets weight 0 and its weight goes to A (rule self-chosen; reported in the checks as dropped_classes)."""
    sh = ROW_SHAPE[system]
    w = list(sh["weights"])
    lengths = {"A": S._spec_lengths(sh["push"]), "A0": range(sh["a0_push"][0], sh["a0_push"][1]+1),
               "B": range(S.PULSE[0], S.PULSE[1]+1), "E": range(S.EXPLORE[0], S.EXPLORE[1]+1)}
    for c, Ls in lengths.items():
        if not any(L in fl for L in Ls):
            i = S.CLASSES.index(c)
            w[S.CLASSES.index("A")] += w[i]; w[i] = 0.
    return S.SystemSchedule(tuple(w), sh["push"], settle, sh["a0_push"], threshold_grid=sh["threshold_grid"],
                            settle=settle, gap=settle, amp=S.AmplitudeRule(fl))


def calibrate(out_dir, sigmas=SIGMAS, n=400):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir/"calibration.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for key, (system, model) in models().items():
        t = time.time()
        R = LN.trajectories(model, 600, version="v13", seed=9, schedule_system=system)
        st = {str(s): LN.settle_times(model, R, s, n=800) for s in sigmas}
        cal = LN.calibrate_u_min(model, LENGTHS, sigmas, n=n, schedule_system=system)
        res[key] = {"settle": st, "floors": {str(s): {str(k): v for k, v in c.items()} for s, c in cal.items()}}
        path.write_text(json.dumps(res, indent=1))
        print(key, "calibrated", round(time.time()-t), "s", flush=True)


def check(out_dir, sigmas=SIGMAS, n=2000, n_corner=1000, keys=None, tag=""):
    """keys: subset of models() (None: all); tag: suffix of the output files (parallel runs, merged by merge())."""
    out_dir = Path(out_dir)
    cal = json.loads((out_dir/"calibration.json").read_text())
    res = {}
    for key, (system, model) in models().items():
        if keys and key not in keys:
            continue
        res[key] = {}
        for sg in sigmas:
            t = time.time()
            fl = floors(cal[key]["floors"][str(sg)])
            settle = settle_range(cal[key]["settle"][str(sg)], SETTLE_KEY[system])
            S.SYSTEMS_V14[system] = build_row(system, fl, settle)
            # the registered double-well row is this one; the registered pendulum is the one-dimensional torque model of
            # tools/dset_v14_pendulum.py (the pendulum keys here are the planar-force model, kept for the earlier tables)
            if sg == S.V14_SIGMA and key == "double_well":
                assert S._systems_v14()[system] == S.SYSTEMS_V14[system], f"registered {system} row differs from the calibration"
            bank = LN.action_bank(system)
            train = LN.trajectories(model, n, seed=8, schedule_system=system)
            corner = LN.trajectories(model, n_corner, corner=model.corner, seed=7, schedule_system=system)
            eff = {k: LN.segment_effects(model, R["P"], R["X"], R["U"], LN.segments_of(R["sched"], R["U"]))
                   for k, R in (("train", train), ("corner", corner))}
            dropped = sorted(set(range(1, 33))-set(fl))
            res[key][str(sg)] = {
                "floors": fl, "dropped_lengths": dropped, "settle": settle,
                "dropped_classes": [c for c, w0, w1 in zip(S.CLASSES, ROW_SHAPE[system]["weights"], S.SYSTEMS_V14[system].weights)
                                    if w0 > 0 and w1 == 0],
                "classes": {c: int(sum(s.cls == c for s in train["sched"])) for c in S.CLASSES},
                "segments_corner": LN.segment_check(eff["corner"], sg), "segments_train": LN.segment_check(eff["train"], sg),
                "exam_train": LN.exam_windows(model, train, bank, sg), "exam_corner": LN.exam_windows(model, corner, bank, sg),
                "dg6_train": LN.step_displacement(model, train, READ_CAP_HINT),
                "dg6_corner": LN.step_displacement(model, corner, READ_CAP_HINT)}
            print(key, sg, "checked", round(time.time()-t), "s", flush=True)
    S.SYSTEMS_V14.clear(); S.SYSTEMS_V14.update(S._systems_v14())
    (out_dir/f"checks{tag}.json").write_text(json.dumps(res, indent=1, default=str))
    (out_dir/f"checks{tag}.md").write_text(table(res))


def merge(out_dir, tags):
    out_dir = Path(out_dir)
    res = {}
    for t in tags:
        res.update(json.loads((out_dir/f"checks{t}.json").read_text()))
    (out_dir/"checks.json").write_text(json.dumps(res, indent=1, default=str))
    (out_dir/"checks.md").write_text(table(res))


def table(res) -> str:
    """Markdown verdict table, every number read from the checks (nothing typed in)."""
    cells = ("QA1/H8", "QA1/H16", "QA2/H8", "QA2/H16")
    lines = ["| scene | sigma | dropped L | floor L=1/2/4/>=8 | settle | segments corner (worst cell) | segments train | "
             "exam QA1 H8/H16, QA2 H8/H16 (train) | exam (corner) | step p95 / >64 px |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for key, by in res.items():
        for sg, r in by.items():
            fl = {int(k): v for k, v in r["floors"].items()}
            f = "/".join(f"{fl[L]:.2f}" if L in fl else "drop" for L in (1, 2, 4, 8))
            sc, st = r["segments_corner"], r["segments_train"]
            ex = " / ".join(f"{r['exam_train'][c]['pass']:.2f}" for c in cells)
            exc = " / ".join(f"{r['exam_corner'][c]['pass']:.2f}" for c in cells)
            d = r["dg6_train"]
            lines.append(f"| {key} | {sg} | {','.join(map(str, r['dropped_lengths'])) or 'none'} | {f} | {r['settle'][0]}-"
                         f"{r['settle'][1]} | {sc['pass_full']:.3f} ({sc['worst_cell']['cell']} {sc['worst_cell']['pass']:.2f}) | "
                         f"{st['pass_full']:.3f} | {ex} | {exc} | {d['p95']:.0f} / {d['share_over_cap']:.3f} |")
    return "\n".join(lines)+"\n"


def video(out_dir, n=12):
    """Rendered frames (default appearance, 256 px, 65 frames at 4 fps; the pendulum adds no t = -1 frame here) of n v1.4
    trajectories per scene, compressed with H.264 (libx264, crf 18 and 23, yuv420p) and losslessly (crf 0); bytes per
    trajectory and the extrapolation to 2000 trajectories per scene."""
    import imageio.v2 as iio
    import tempfile
    from po_jepa import second_order, systems, variants
    v = variants.Variant(horizon=64)
    res = {}
    for key, (system, model) in models().items():
        if key == "pendulum_fast":
            continue
        R = LN.trajectories(model, n, seed=21, schedule_system=system)
        sizes = {}
        for crf in (0, 18, 23):
            tot = 0
            for i in range(n):
                if system == "double_well":
                    fr = systems.REGISTRY["double_well"].draw(R["X"][i], i, v, ticks=np.arange(65))
                else:
                    p = {k: float(R["P"][k][i]) for k in R["P"]}
                    fr = second_order.SYSTEMS["pendulum"].draw(R["X"][i], i, p, v, ticks=np.arange(65))
                with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
                    w = iio.get_writer(f.name, fps=4, codec="libx264", quality=None, macro_block_size=16,
                                       pixelformat="yuv420p", ffmpeg_log_level="error",
                                       ffmpeg_params=["-crf", str(crf), "-preset", "slow"])
                    for img in fr:
                        w.append_data(img)
                    w.close()
                    tot += Path(f.name).stat().st_size
            sizes[f"crf{crf}"] = {"bytes_per_trajectory": tot/n, "MB_per_2000": tot/n*2000/1e6}
        sizes["raw_uint8_MB_per_2000"] = 65*256*256*3*2000/1e6
        res[key] = sizes
    Path(out_dir, "video_size.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    sig = tuple(float(x) for x in sys.argv[3:]) or SIGMAS if cmd in ("calibrate", "check") else SIGMAS
    if cmd == "video":
        video(out)
    elif cmd == "check_key":                                  # check_key DIR KEY: one scene key, all sigmas, file suffix _KEY
        check(out, SIGMAS, keys=(sys.argv[3],), tag="_"+sys.argv[3])
    elif cmd == "merge":
        merge(out, ["_"+k for k in sys.argv[3:]])
    else:
        {"calibrate": calibrate, "check": check}[cmd](out, sig)

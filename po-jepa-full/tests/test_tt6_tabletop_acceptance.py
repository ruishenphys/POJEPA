"""TT6: post-generation acceptance of the tabletop sandbox (Jerry 2026-12-17 16:03 UTC). docs/segments/TT6.md.

Every non-zero action segment whose window (start .. end + 16 ticks) lies in the clip must move the pusher by >= 3 sigma
(3.63 px in the 256 x 256 image, camera projection of the pusher centre) against the same trajectory with that segment zeroed; one failing segment rejects the trajectory,
which is drawn again with retry_entropy (attempt + 1) on every stream. Cut segments are counted only."""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from po_jepa import datasets, systems  # noqa: E402
from po_jepa import tabletop as tt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import tabletop_accept  # noqa: E402

FAMILIES = ("train", "ood_pair", "ood_count", "ood_mass", "ood_friction")
BLOCKED_ID = 269                     # train, training no. 270: attempt 0 pushes the bottom of a two-box stack (TT5 audit)


def _mujoco():
    return pytest.importorskip("mujoco")


@pytest.fixture
def restore():
    old = datasets.active()
    yield
    datasets._set_for_tests(old)


# —— retry entropy (no MuJoCo) ——

def test_retry_entropy_convention():
    assert tt.retry_entropy(5, 1) == [1703, 1012, 5, 1]                     # attempt 0 = the TT5 entropy
    assert tt.retry_entropy(5, 1, 0) == [1703, 1012, 5, 1]
    assert tt.retry_entropy(5, 13, 3) == [1703, 1012, 5, 13, 7919, 3]
    assert tt.RETRY_TAG == 7919
    for bad in (-1, 1.0, True, "1"):
        with pytest.raises(ValueError):
            tt.retry_entropy(5, 1, bad)
    with pytest.raises(ValueError):
        tt.sample_env(5, "train", -1)
    a = tt.rng(5, 1).random(4)
    assert np.array_equal(a, np.random.Generator(np.random.PCG64(np.random.SeedSequence([1703, 1012, 5, 1]))).random(4))
    assert not np.array_equal(a, tt.rng(5, 1, 1).random(4))


def test_learnability_constants_mirrored():
    """the tabletop copy of the acceptance constants equals the shared core's (skipped until V14-core is merged)."""
    learn = pytest.importorskip("po_jepa.physlaw.learnability")
    assert tt.RETRY_TAG == learn.RETRY_TAG and tt.ACCEPT_SIGMA_PX == learn.SIGMA_PX and tt.ACCEPT_K == learn.SEG_K
    assert tt.ACCEPT_AFTER == learn.AFTER
    rule = learn.AcceptRule()
    assert tt.ACCEPT_MAX_REJECT == rule.max_reject and tt.ACCEPT_MAX_ATTEMPTS == rule.max_attempts
    assert tt.retry_entropy(7, 1, 2) == learn.retry_entropy([1703, 1012, 7, 1], 2)


def test_attempt_changes_every_stream_and_keeps_attempt_zero():
    for fam in FAMILIES:
        e0, e1 = tt.sample_env(31, fam), tt.sample_env(31, fam, 1)
        assert e0 == tt.sample_env(31, fam, 0) and e0.attempt == 0 and e1.attempt == 1
        assert e0.objects[0].pos != e1.objects[0].pos                      # stream 0 (layout)
        assert e0.objects[0].restitution != e1.objects[0].restitution      # stream 13 (physics)
        assert e0.colors != e1.colors                                       # stream 14 (appearance)
        s0, s1 = tt.default_segments(31, e0), tt.default_segments(31, e1)   # stream 1 (actions, env.attempt)
        assert not (len(s0[0]) == len(s1[0]) and np.array_equal(s0[2], s1[2]))
    # the action stream itself takes the attempt (not only through the environment): same env, attempt field 0 vs 1
    import dataclasses
    differ = 0
    for t in range(10):
        e1 = tt.sample_env(t, "train", 1)
        differ += not np.array_equal(tt.default_segments(t, e1)[0], tt.default_segments(t, dataclasses.replace(e1, attempt=0))[0])
    assert differ >= 5
    g = tt.rng(31, tt.STREAM_ACTIONS, 1)
    assert int(g.choice([1, 4, 8])) == int(tt.default_segments(31, tt.sample_env(31, "train", 1))[1][0])


def test_held_out_families_pair_with_train_at_the_same_attempt():
    for a in (0, 2):
        tr = tt.sample_env(44, "train", a)
        for fam in ("ood_mass", "ood_friction", "ood_count"):
            e = tt.sample_env(44, fam, a)
            assert [o.pos for o in e.objects[:tr.n]] == [o.pos for o in tr.objects]
            assert e.pusher == tr.pusher and e.colors[:tr.n] == tr.colors
            u_tr, u_e = tt.default_actions(44, tr), tt.default_actions(44, e)
            if fam == "ood_count":
                assert np.array_equal(u_tr, u_e)


# —— the per-segment check (MuJoCo) ——

def _project(xy, z=.004+.06):
    """independent pinhole projection from the MJCF constants (camera at elevation 60 deg, distance 1.6 m, fovy 40 deg,
    looking at the table centre; pusher centre height 0.064 m) -> pixels [..., 2]."""
    el = np.radians(60.); f = 128/np.tan(np.radians(20.))
    cam = np.array([0., -1.6*np.cos(el), 1.6*np.sin(el)])
    x_ax = np.array([1., 0., 0.]); y_ax = np.array([0., np.sin(el), np.cos(el)]); z_ax = np.cross(x_ax, y_ax)
    X = np.concatenate([xy, np.full(xy.shape[:-1]+(1,), z)], -1)-cam
    depth = -(X@z_ax)
    return np.stack([128+f*(X@x_ax)/depth, 128-f*(X@y_ax)/depth], -1)


def test_pusher_pixels_match_the_camera_and_the_render():
    _mujoco()
    env = tt.sample_env(3)
    scene = tt.Scene(env)
    xy = np.array([[0., 0.], [.3, -.2], [-.4, .4], [.45, .45]])
    assert np.allclose(tt.pusher_pixels(scene, xy), _project(xy), atol=1e-6)
    # the camera model against the renderer: a pusher alone on the table (objects moved off screen); its lit top face is
    # the only near-white area, and the centroid of those pixels lies at the projection of the top face's centre
    s0 = tt.initial_state(scene)
    r = tt.Renderer(scene)
    try:
        for p in xy[:3]:
            st = s0.copy()
            st[1+scene.pusher_q] = p
            for i in range(env.n):
                st[1+scene.qadr[i]:1+scene.qadr[i]+3] = (5.+i, 5., -3.)
            img = r.frames(st[None])[0].astype(int)
            yy, xx = np.nonzero(img.min(-1) > 190)
            top = _project(p[None], z=.004+.12)[0]
            assert len(xx) > 20 and np.hypot(xx.mean()+.5-top[0], yy.mean()+.5-top[1]) < 1.5
    finally:
        r.close()


def _manual_peaks(env, segs):
    """audit5 bookkeeping with full reruns: peak pusher distance over frames a+2 .. min(b+16, 32)+1, projected with the
    independent pinhole model."""
    starts, ends, values = segs
    u = np.zeros((tt.TICKS, 2))
    for a, b, v in zip(starts, ends, values):
        u[a:b] = v
    _, _, rec = tt.trajectory(env, u)
    out = []
    for a, b, v in zip(starts, ends, values):
        if not np.any(v):
            continue
        u2 = u.copy(); u2[a:b] = 0.
        _, _, r2 = tt.trajectory(env, u2)
        hi = min(b+16, tt.TICKS)+2
        out.append(float(np.linalg.norm(_project(rec["pusher_pos"][a+2:hi, :2])-_project(r2["pusher_pos"][a+2:hi, :2]), axis=1).max()))
    return out


def test_continuation_equals_full_rerun():
    _mujoco()
    for tid, fam in ((3, "train"), (1841, "ood_mass"), (BLOCKED_ID, "train")):
        env = tt.sample_env(tid, fam)
        segs = tt.default_segments(tid, env)
        chk = tt.segment_visibility(env, segs)
        assert [r["peak_px"] for r in chk["segments"]] == pytest.approx(_manual_peaks(env, segs), abs=1e-6)
        nz = int(sum(np.any(v) for v in segs[2]))
        assert len(chk["segments"]) == nz == chk["n_full"]+chk["n_cut"]
        for r in chk["segments"]:
            assert r["full"] == (r["end"]+16 <= 32) and r["passed"] == (r["peak_px"] >= 3*1.21)


def _segments(rows):
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows], dtype=float))


def test_line_full_window_and_cut_segments():
    _mujoco()
    env = tt.sample_env(3)
    # a tiny 1-tick push at tick 0 (full window: 1 + 16 <= 32) fails; a tiny push in the last tick is cut and only counted
    segs = _segments([(0, 1, (.001, 0.)), (1, 31, (0., 0.)), (31, 32, (.001, 0.))])
    chk = tt.segment_visibility(env, segs)
    assert [(r["start"], r["full"], r["passed"]) for r in chk["segments"]] == [(0, True, False), (31, False, False)]
    assert [r["start"] for r in chk["failing"]] == [0] and chk["n_cut_fail"] == 1 and chk["n_full"] == 1
    # the boundary: end + 16 == 32 is full, end + 16 == 33 is cut
    segs = _segments([(0, 15, (0., 0.)), (15, 16, (.001, 0.)), (16, 17, (.001, 0.)), (17, 32, (0., 0.))])
    chk = tt.segment_visibility(env, segs)
    assert [(r["start"], r["full"]) for r in chk["segments"]] == [(15, True), (16, False)]
    # a visible push passes: 0.5 for 4 ticks from rest = 44 px commanded
    segs = _segments([(0, 4, (.5, 0.)), (4, 32, (0., 0.))])
    chk = tt.segment_visibility(env, segs)
    assert not chk["failing"] and chk["segments"][0]["peak_px"] > 3.63


def test_blocked_segment_rejects_and_is_regenerated():
    _mujoco()
    res = tt.accept(BLOCKED_ID)
    first = res["rejected"][0]
    assert first["attempt"] == 0 and res["attempt"] >= 1 and len(res["rejected"]) == res["attempt"]
    (seg,) = first["failing"]
    assert (seg["start"], seg["end"], seg["reason"]) == (1, 9, "blocked") and seg["peak_px"] < 3.63
    env = tt.sample_env(BLOCKED_ID, "train", res["attempt"])
    assert not tt.segment_visibility(env, tt.default_segments(BLOCKED_ID, env))["failing"]
    assert tt.accepted_attempt(BLOCKED_ID) == res["attempt"]
    assert tt.dataset_env(BLOCKED_ID) == env


def test_retry_limit_raises(monkeypatch):
    _mujoco()
    monkeypatch.setattr(tt, "ACCEPT_SIGMA_PX", 1e6)
    monkeypatch.setattr(tt, "ACCEPT_MAX_ATTEMPTS", 1)
    with pytest.raises(RuntimeError, match="rejected 2 times"):
        tt.accept(3, reasons=False)


# —— the table in tabletop.py ——

def test_table_shape_and_coverage():
    assert tt.ACCEPT_COVERAGE == tabletop_accept.COVERAGE
    assert set(tt.ACCEPT_RETRIES) == set(FAMILIES)
    for fam, table in tt.ACCEPT_RETRIES.items():
        lo, hi = tt.ACCEPT_COVERAGE[fam]
        assert all(type(t) is int and lo <= t < hi and type(a) is int and 1 <= a <= tt.ACCEPT_MAX_ATTEMPTS
                   for t, a in table.items())
    assert tt.ACCEPT_RETRIES["train"].get(BLOCKED_ID, 0) >= 1
    # every registered tabletop id is covered: train ids of DATA8K, every id of the base counts for the held-out families
    spec = datasets.DatasetSpec("tabletop", 8000)
    assert max(spec.split_range("train").ranges[-1]) < tt.ACCEPT_COVERAGE["train"][1]
    assert all(tt.ACCEPT_COVERAGE[f][1] >= 2000 for f in FAMILIES)


def test_table_recheck_sample():
    """a sample of the table (up to 2 regenerated ids and 3 fixed first-attempt ids per family), on any platform:
    accepted_attempt returns the table's attempt and that attempt meets the rule here. Contact-rich trajectories differ
    between platforms (MuJoCo floating point; Codex TT6-fix1 on Windows: ood_pair 162 attempt 0 is 3.629 px here and
    5.753 px there), so whether an earlier attempt would also pass is checked only on the reference platform."""
    _mujoco()
    for fam in FAMILIES:
        retries = sorted(tt.ACCEPT_RETRIES[fam].items())[:2]
        zeros = [t for t in (7, 1200, 1999) if t not in tt.ACCEPT_RETRIES[fam]]
        for t, a in retries+[(t, 0) for t in zeros]:
            assert tt.accepted_attempt(t, fam) == a
            env = tt.sample_env(t, fam, a)
            assert not tt.segment_visibility(env, tt.default_segments(t, env))["failing"], (fam, t, a)


@pytest.mark.skipif(not (sys.platform.startswith("linux") and sys.version_info[:2] == (3, 12)),
                    reason="the table was built on Linux, Python 3.12, MuJoCo 4.1.0; first-pass attempts are platform dependent")
def test_table_first_pass_on_the_reference_platform():
    """on the platform that built the table, accept() reproduces it (regenerated ids and first-attempt ids)."""
    _mujoco()
    for fam in FAMILIES:
        retries = sorted(tt.ACCEPT_RETRIES[fam].items())[:2]
        zeros = [t for t in (7, 1200, 1999) if t not in tt.ACCEPT_RETRIES[fam]]
        for t, a in retries+[(t, 0) for t in zeros]:
            assert tt.accept(t, fam, reasons=False)["attempt"] == a, (fam, t)


def test_outside_the_table_is_checked_on_the_fly(monkeypatch):
    _mujoco()
    calls = []
    real = tt.accept
    monkeypatch.setattr(tt, "accept", lambda *a, **k: calls.append(a) or real(*a, **k))
    tt._ACCEPTED.pop((8003, "train"), None)
    a = tt.accepted_attempt(8003)
    assert tt.accepted_attempt(8003) == a and len(calls) == 1               # memoized
    assert tt.accepted_attempt(3) == 0 and len(calls) == 1                   # covered: table only
    with pytest.raises(ValueError):
        tt.accepted_attempt(3, "nope")


def test_generate_and_registered_scene_use_the_accepted_attempt(restore):
    _mujoco()
    a = tt.accepted_attempt(BLOCKED_ID)
    env, u, *_ = tt.generate(BLOCKED_ID, render=False)
    assert env.attempt == a and np.array_equal(u, tt.default_actions(BLOCKED_ID, tt.sample_env(BLOCKED_ID, "train", a)))
    env0, u0, *_ = tt.generate(BLOCKED_ID, render=False, attempt=0)
    assert env0.attempt == 0 and not np.array_equal(u0, u)
    datasets._set_for_tests(datasets.DatasetSpec("tabletop", 2000))
    c = systems.commanded_controls(BLOCKED_ID)
    assert np.array_equal(systems.command_ticks(c), u)
    h = systems.get().reference_trajectory(BLOCKED_ID)
    assert np.array_equal(h, tt.padded_hidden(tt.trajectory(env, u)[2])[1:], equal_nan=True)


def test_encode_record_and_summary_alarm():
    rec_rows = [dict(trajectory_id=t, family="train", attempt=0, rejected=[], n_full=3, n_cut=2, n_cut_fail=0,
                     min_full_peak_px=5.) for t in range(99)]
    rec_rows.append(dict(trajectory_id=99, family="train", attempt=1, n_full=3, n_cut=2, n_cut_fail=1, min_full_peak_px=4.,
                         rejected=[dict(attempt=0, n_cut_fail=0, failing=[dict(length=8, reason="blocked")])]))
    s = tabletop_accept.summarize(rec_rows, {"train": (0, 100)})
    f = s["families"]["train"]
    assert f["rejected"] == 1 and f["generated"] == 101 and not f["alarm"] and f["first_attempt_rejected_ids"] == [99]
    rec_rows[0] = dict(rec_rows[99], trajectory_id=0)
    s = tabletop_accept.summarize(rec_rows, {"train": (0, 100)})
    assert s["families"]["train"]["reject_share"] == pytest.approx(2/102) and s["alarm"]
    text = tabletop_accept.table_text(rec_rows, {"train": (0, 100)})
    ns = {}
    exec(text, ns)
    assert ns["ACCEPT_RETRIES"] == {"train": {0: 1, 99: 1}} and ns["ACCEPT_COVERAGE"] == {"train": (0, 100)}
    import encode_v7
    r = encode_v7._tabletop_acceptance_record(BLOCKED_ID, "train")
    a = tt.ACCEPT_RETRIES["train"][BLOCKED_ID]
    assert r["attempt"] == a and r["from_table"] and r["stream_entropy"]["1"] == [1703, 1012, BLOCKED_ID, 1, 7919, a]
    assert r["line_px"] == pytest.approx(3.63) and r["readout"] == "pusher_camera"
    assert json.loads(json.dumps(r)) == r                                    # stored as is in manifest.json


def test_encode_manifest_records_the_attempt_and_finalize_checks_it(tmp_path):
    """encode_v7 writes tabletop_acceptance into each manifest; finalize refuses a record that differs from the table."""
    _mujoco()
    import hashlib
    import subprocess
    out = tmp_path/"tabletop~family=ood_pair,tubelet=pair-40"
    base = [sys.executable, "-B", str(ROOT/"tools/encode_v7.py")]
    args = ["--system", "tabletop", "--variant", "family=ood_pair,tubelet=pair", "--trajectories", "40", "--splits", "test",
            "--output", str(out)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env["PYTHONPATH"] = str(ROOT/"src")
    subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu"], env=env, check=True, capture_output=True)
    subprocess.run(base+["finalize"]+args, env=env, check=True, capture_output=True)
    report = json.loads((out/"report.json").read_text(encoding="utf-8"))
    assert report["tabletop_regenerated_ids"] == []
    import encode_v7
    for t in (36, 37, 38, 39):
        m = json.loads((out/f"{t:04d}/manifest.json").read_text(encoding="utf-8"))
        assert m["tabletop_acceptance"] == encode_v7._tabletop_acceptance_record(t, "ood_pair")
        assert m["tabletop_acceptance"]["attempt"] == 0 and m["tabletop_acceptance"]["from_table"]
    m["tabletop_acceptance"]["attempt"] = 1
    (out/"0039/manifest.json").write_text(json.dumps(m), encoding="utf-8")
    (out/"0039/COMPLETE.json").write_text(json.dumps(dict(
        manifest_sha256=hashlib.sha256((out/"0039/manifest.json").read_bytes()).hexdigest())), encoding="utf-8")
    r = subprocess.run(base+["finalize"]+args, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "tabletop_acceptance" in r.stderr

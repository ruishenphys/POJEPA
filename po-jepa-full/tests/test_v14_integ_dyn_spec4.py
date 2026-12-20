"""V14-integ-dyn: the v1.4 dataset strings (schedule=v14) of the double well, the pendulum (one-dimensional torque) and the
bouncing balls.

Dataset strings and rejections, the PRAND_V14 tables (training and extrapolation ranges), bit-identity of attempt 0 with
generation without acceptance on every stream, the retry streams (coefficients, initial values, actions; class and PRAND
stratum kept), the dataset path (frames, controls, trajectory params) against the accepted generation, the counterfactual
against a full re-simulation, the bouncing-ball acceptance against the calibration tool's model, the manifest record, the
encode / finalize guards and the unchanged legacy paths.
"""
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from po_jepa import datasets, second_order, simulation, systems, v14_scenes as V, variants
from po_jepa.physlaw import learnability, schedule

KNOBS = "horizon=64,prand=train,schedule=v14"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def active():
    old = datasets.active()
    yield lambda text: datasets._set_for_tests(datasets.parse(text))
    datasets._set_for_tests(old)


def _strict(k=200.):
    """A rule under which nearly every segment fails: drives the retry path (accept(..., rule))."""
    return learnability.AcceptRule(k=k, max_attempts=4)


# ———————————————————— dataset strings ————————————————————
def test_strings_parse_format_and_rejections():
    for name in V.SYSTEMS:
        for mode in variants.PRAND_MODES:
            text = f"horizon=64,prand={mode},schedule=v14"
            v = variants.parse(name, text)
            assert v.schedule == "v14" and variants.parse(name, variants.format(name, v)) == v
    variants.parse("pendulum", KNOBS+",tubelet=pair,color=white,pixel_noise=5")          # observation and encoding knobs
    for name, text, msg in (("double_well", "prand=train,schedule=v14", "horizon=64"),
                            ("double_well", "horizon=64,schedule=v14", "prand"),
                            ("pendulum", KNOBS+",gain=2", "gain"), ("pendulum", KNOBS+",noise=0.1", "noise"),
                            ("pendulum", KNOBS+",process_noise=0.1", "process_noise"), ("double_well", KNOBS+",fps=8", "fps"),
                            ("double_well", KNOBS+",zoom=0.75", "zoom"), ("bouncing_balls", KNOBS+",n=4", "params"),
                            ("double_well", KNOBS+",zero=0.5", "zero"), ("push", KNOBS, "只用于"),
                            ("cart_pole", KNOBS, "只用于"), ("oscillator_net", "horizon=64,prand=train,spec=4,schedule=v14", "schedule")):
        with pytest.raises(ValueError, match=msg):
            variants.parse(name, text)
    v13 = variants.parse("pendulum", "horizon=64,prand=train,schedule=v13")             # v1.3 strings unchanged
    assert v13.schedule == "v13" and variants.format("pendulum", v13) == "horizon=64,prand=train,schedule=v13"


# ———————————————————— coefficient tables ————————————————————
def test_prand_v14_ranges_follow_the_registered_decisions():
    T = variants.PRAND_V14
    bb = schedule.V14_PHYSICS["bouncing_balls"]
    assert (T["bouncing_balls"]["drive"].lo, T["bouncing_balls"]["drive"].hi) == bb["drive"]
    assert (T["bouncing_balls"]["drag"].lo, T["bouncing_balls"]["drag"].hi) == bb["drag"]
    assert (T["bouncing_balls"]["restitution"].lo, T["bouncing_balls"]["restitution"].hi) == (.6, .95)
    assert {k: (r.lo, r.hi, r.log) for k, r in T["pendulum"].items()} == {
        "g_over_l": (.5, 1.3, True), "damping": (0., .2, False), "drive": (.2, .6, True)}
    assert T["double_well"]["drive"] == variants._PRAND_V13_OPTIONS["A"]["double_well"]["drive"]
    assert (T["double_well"]["drive"].lo, T["double_well"]["drive"].hi) == (3., 12.)
    for name, t in T.items():                     # same keys and order as PRAND (same stream consumption)
        assert tuple(t) == tuple(variants.PRAND[name])
        for k, r in t.items():
            assert r.ext_lo is not None and (r.ext_lo == r.hi or r.ext_hi == r.lo)
    variants._check_prand_table()
    lo, hi = variants.PARAMS["pendulum"]["g_over_l"][1]
    assert lo <= .5 and variants.PARAMS["pendulum"]["drive"][1][0] <= .2
    assert variants.PARAMS["pendulum"]["g_over_l"][0] == 9.81 and variants.PARAMS["pendulum"]["drive"][0] == 1.


def test_draws_by_mode_stay_in_their_ranges():
    for name in V.SYSTEMS:
        T = variants.PRAND_V14[name]
        for tid in range(150):
            for mode in variants.PRAND_MODES:
                c, meta = V.coefficients(name, tid, mode)
                ext = meta.get("extrap")
                for k, r in T.items():
                    lo, hi = (r.ext_lo, r.ext_hi) if k == ext else (r.lo, r.hi)
                    assert lo <= c[k] <= hi, (name, tid, mode, k)
                if mode != "train":
                    assert "stratum" in meta


def test_double_well_v14_draw_equals_the_v13_option_a_draw():
    for tid in range(100):
        for mode in variants.PRAND_MODES:
            a = variants._prand("double_well", mode, tid, "v14")[0]
            b = variants._prand_table("double_well", "v14")
            assert set(a) == set(b)
            ref = variants._prand("double_well", mode, tid)[0]          # same uniforms: only drive's interval differs
            assert {k: v for k, v in a.items() if k != "drive"} == {k: v for k, v in ref.items() if k != "drive"}


# ———————————————————— attempt 0 is generation without acceptance ————————————————————
def test_attempt_zero_streams_are_the_plain_streams(active):
    for name in V.SYSTEMS:
        active(f"{name}~{KNOBS}:2000")
        for tid in range(25):
            assert V._entropy(name, tid, 1) == simulation.seed_entropy(tid, 1)
            assert V._entropy(name, tid, 0) == simulation.seed_entropy(tid, 0)
            s0 = V.plan(name, tid, 0)
            ref = schedule.generate(name, simulation._rng(tid, 1), 64, version="v14")
            assert s0.cls == ref.cls and np.array_equal(s0.u, ref.u)
            assert V.coefficients(name, tid, "train") == variants._prand(name, "train", tid, "v14")
            g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(variants._prand_entropy(name, tid))))
            assert np.array_equal(variants._prand_rng(name, tid).random(3), g.random(3))
        if name == "double_well":
            for tid in range(25):
                assert np.array_equal(V.dw_initial(tid, 0), simulation.initial_state(tid))
        else:
            impl = second_order.impl(name, "v14")
            for tid in range(25):
                p = {**V.coefficients(name, tid, "train")[0], "n": 3} if name == "bouncing_balls" else V.coefficients(name, tid, "train")[0]
                assert np.array_equal(impl.initial(tid, {**p, "accept_attempt": 0}), impl.initial(tid, p))
                assert np.array_equal(second_order.initial_rng(name, tid, {}).random(4), second_order.rng(name, tid, 0).random(4))


def test_retry_streams_class_and_stratum():
    for name in V.SYSTEMS:
        for tid in range(10):
            s0 = V.plan(name, tid, 0)
            s2 = V.plan(name, tid, 2)
            assert s2.cls == s0.cls
            g = learnability.rng_retry(2, *V._entropy(name, tid, 1))
            assert np.array_equal(s2.u, schedule.generate(name, g, 64, s0.cls, version="v14").u)
            for mode in ("combo", "extrap"):
                c0, m0 = V.coefficients(name, tid, mode)
                c1, m1 = V.coefficients(name, tid, mode, 1, m0["stratum"])
                assert m1 == m0 and c1 != c0
    for tid in range(5):
        assert not np.array_equal(V.dw_initial(tid, 0), V.dw_initial(tid, 1))
        assert np.sign(V.dw_initial(tid, 3)[0]) == (1 if tid % 2 == 0 else -1)
        q0 = second_order.impl("pendulum", "v14").initial(tid, {"accept_attempt": 0})
        q1 = second_order.impl("pendulum", "v14").initial(tid, {"accept_attempt": 1})
        g = learnability.rng_retry(1, 1703, 1007, tid, 0)
        assert not np.array_equal(q0, q1) and np.array_equal(q1, [g.uniform(-math.pi, math.pi), g.uniform(-3., 3.)])
    with pytest.raises(ValueError):
        variants._prand("pendulum", "train", 0, None, attempt=1)
    with pytest.raises(ValueError):
        variants._prand("pendulum", "train", 0, "v14", stratum=0)


# ———————————————————— models ————————————————————
def test_v14_implementations():
    assert isinstance(second_order.impl("pendulum", "v14"), second_order.PendulumTorque)
    assert type(second_order.impl("pendulum", "v13")) is second_order.Pendulum
    assert second_order.impl("pendulum", None) is second_order.SYSTEMS["pendulum"]
    bb = second_order.impl("bouncing_balls", "v14")
    assert bb.v0_scale == schedule.V14_PHYSICS["bouncing_balls"]["v0_scale"]
    assert second_order.impl("bouncing_balls", None) is second_order.SYSTEMS["bouncing_balls"]
    for tid in range(30):
        s = V.plan("pendulum", tid)
        assert not s.u[:, 1].any()                # one-dimensional torque row


# ———————————————————— dataset path = accepted generation ————————————————————
@pytest.mark.parametrize("name", V.SYSTEMS)
def test_dataset_path_uses_the_accepted_generation(active, name):
    active(f"{name}~horizon=64,prand=extrap,schedule=v14:2000")
    S = systems.get()
    for tid in (0, 3):
        acc = V.accepted(name, tid, "extrap")
        states, frames = S.frames(tid)
        assert states.shape[0] == 65 and frames.shape == (65, 256, 256, 3)
        assert np.array_equal(states, acc.states if name != "double_well" else acc.states)
        c = systems.commanded_controls(tid)
        assert isinstance(c, systems.LongControls) and np.array_equal(systems.applied_ticks(tid, datasets.active().knobs, c),
                                                                       acc.schedule.u)
        assert c.schedule["acceptance"]["attempt"] == acc.attempt and c.schedule["version"] == "v14"
        tp = variants.trajectory_params(name, datasets.active().knobs, tid)
        assert tp == acc.params and variants.prand_meta(name, "extrap", tid, "v14") == acc.prand_meta


RETRIED = {"double_well": (15., 1), "pendulum": (8., 29), "bouncing_balls": (20., 10)}


@pytest.mark.parametrize("name", V.SYSTEMS)
def test_retried_trajectory_in_the_dataset_path(active, name, monkeypatch):
    """A trajectory accepted at attempt >= 1 (forced with a strict rule) is produced by the dataset path from the retry streams:
    frames' states equal the acceptance states, the initial state is the attempt's, the controls are the attempt's schedule."""
    # (line in sigma, id) found by a scan of ids 0-29: the id is rejected at least once and accepted within 12 attempts
    k, tid = RETRIED[name]
    found = V.accept(name, tid, "train", learnability.AcceptRule(k=k, max_attempts=12))
    found = found if found.attempt else None
    assert found is not None, "no retried id under the stricter lines"
    acc, tid = found, found.trajectory_id
    assert acc.report["rejected"] and all(x["attempt"] < acc.attempt for x in acc.report["rejected"])
    monkeypatch.setitem(V._CACHE, (name, tid, "train"), acc)
    active(f"{name}~{KNOBS}:2000")
    states, _ = systems.get().frames(tid)
    assert np.array_equal(states, acc.states)
    assert np.array_equal(systems.commanded_controls(tid).values, schedule.arrays(acc.schedule)[2])
    assert acc.schedule.cls == V.plan(name, tid).cls
    plain = V.simulate(name, tid, {**V.coefficients(name, tid, "train")[0], "accept_attempt": 0}, V.plan(name, tid).u)
    assert not np.array_equal(states, plain)


@pytest.mark.parametrize("name", V.SYSTEMS)
def test_counterfactual_equals_full_resimulation(name):
    """segment_report's continuation from the true state equals a full re-simulation from tick 0 with the segment zeroed."""
    tid = next(t for t in range(50) if len(learnability.segments_of([V.accepted(name, t, "train").schedule],
                                                                     V.accepted(name, t, "train").schedule.u[None])) >= 2)
    acc = V.accepted(name, tid, "train")
    u = acc.schedule.u
    rows = learnability.segments_of([acc.schedule], u[None])
    for k in (3., 12.):                                         # the registered line and a stricter one (some segments fail)
        rule = learnability.AcceptRule(k=k)
        rep = V.segment_report(name, tid, acc.params, acc.schedule, acc.states, rule)
        assert rep["n_full"]+rep["n_cut"] == len(rows) and len(rep["seg"]) == rep["n_full"]
        fails = {f[0]: f[2] for f in rep["fail"]}
        cut = 0
        for _, a, b, *_ in rows:
            uz = u.copy(); uz[a:b] = 0.
            Y = V.simulate(name, tid, acc.params, uz)
            w = min(b+rule.after, len(u))
            peak = np.linalg.norm(V.positions(name, Y[a+1:w+1])-V.positions(name, acc.states[a+1:w+1]), axis=-1).max()
            ok = peak >= rule.k*rule.sigma
            if b+rule.after <= len(u):
                assert ok == (a not in fails)
                if a in fails:
                    assert math.isclose(fails[a], peak, rel_tol=0, abs_tol=1e-9)
            else:
                cut += not ok
        assert cut == rep["cut_fail"]


def test_rejection_rule_full_vs_cut_and_max_attempts():
    acc = V.accepted("pendulum", 2, "train")
    rep = V.segment_report("pendulum", 2, acc.params, acc.schedule, acc.states, _strict())
    assert len(rep["fail"]) == rep["n_full"] and rep["cut_fail"] == rep["n_cut"]   # under 200 sigma nothing passes
    with pytest.raises(RuntimeError, match="rejected 4 times"):
        V.accept("pendulum", 2, "train", _strict())


def test_bouncing_balls_matches_the_calibration_tool_model():
    """Production acceptance of the bouncing balls = learnability.failing_segments on tools/v14_collide_accept.bb_model with the
    same coefficients, states and actions (the tool the floors were set with)."""
    sys.path.insert(0, str(ROOT/"tools"))
    import v14_collide_accept as T
    m = T.bb_model()
    for k in (1.5, 3.):
        rule = learnability.AcceptRule(k=k, exempt=T.bb_wall)
        for tid in range(4):
            acc = V.accepted("bouncing_balls", tid, "train")
            P = {kk: np.array([v]) for kk, v in acc.coefficients.items()}
            R = {"P": P, "X": acc.states[None], "U": acc.schedule.u[None], "sched": [acc.schedule]}
            chk = learnability.failing_segments(m, R, rule)
            mine = V.segment_report("bouncing_balls", tid, acc.params, acc.schedule, acc.states, rule)
            assert [(a, b, w) for a, b, _, w in chk["fail"][0]] == [(a, b, w) for a, b, _, w in mine["fail"]]
            assert np.allclose([p for *_, p, _ in chk["fail"][0]], [p for *_, p, _ in mine["fail"]], rtol=0, atol=1e-9)
            assert chk["n_full"] == mine["n_full"] and int(chk["n_cut_fail"][0]) == mine["cut_fail"]


def test_wall_label():
    X = np.zeros((65, 12)); u = np.zeros((64, 2))
    lim = second_order.BouncingBalls.W-second_order.BouncingBalls.R
    X[10:14, 0] = lim; u[10:14] = (.4, 0.)
    assert V.wall_reason("bouncing_balls", X, u, 10, 14) == "wall"
    u[10:14] = (-.4, 0.)
    assert V.wall_reason("bouncing_balls", X, u, 10, 14) is None
    assert V.wall_reason("pendulum", X, u, 10, 14) is None


# ———————————————————— record and summary ————————————————————
def test_record_and_summary():
    accs = [V.accepted("double_well", t, "combo") for t in range(4)]
    r = V.record(accs[0])
    json.dumps(r)
    assert r["version"] == "v14" and r["acceptance"]["rule"] == V.rule_record("double_well")
    assert r["prand"]["mode"] == "combo" and "combo" in r["prand"] and set(r["coefficients"]) == set(variants.PRAND_V14["double_well"])
    assert V.rule_record("bouncing_balls")["label"] == "wall" and V.rule_record("pendulum")["label"] is None
    s = V.summarize("double_well", accs)
    assert s["n"] == 4 and s["generated"] == 4+s["rejected"] and "cell_alarm" in s


# ———————————————————— legacy paths unchanged ————————————————————
def test_legacy_paths_unchanged(active):
    for tid in range(20):
        g = second_order.rng("pendulum", tid, 0)
        assert np.array_equal(second_order.SYSTEMS["pendulum"].initial(tid, {}), [g.uniform(-math.pi, math.pi), g.uniform(-3., 3.)])
        B = second_order.SYSTEMS["bouncing_balls"]
        assert np.array_equal(B.initial(tid, {}), B.initial_from(second_order.rng("bouncing_balls", tid, 0), {}))
    active("double_well~horizon=64,prand=train,schedule=v13:2000")
    for tid in range(5):
        assert variants.trajectory_params("double_well", datasets.active().knobs, tid) == variants._prand("double_well", "train", tid, "v13")[0]
        s = schedule.generate("double_well", simulation._rng(tid, 1))
        assert np.array_equal(systems.applied_ticks(tid, datasets.active().knobs, systems.commanded_controls(tid)), s.u)
    active("pendulum~horizon=64,prand=train,schedule=v13,tubelet=pair:2000")
    assert type(systems.get()._impl_of(datasets.active().knobs)) is second_order.Pendulum
    # the integrator split out of System.variant_trajectory: same loop (double well with process noise, a legacy knob)
    active("double_well~process_noise=0.1:2000")
    S = systems.get()
    v = datasets.active().knobs
    st = S.variant_trajectory(4, v)
    xi = simulation._rng(4, 6).standard_normal((32, 128, 2))
    ref = S.integrate(S.vinitial(4, v), systems.applied_ticks(4, v, systems.commanded_controls(4)), v, 0, 32, 4, .1, xi)
    assert np.array_equal(st, ref)


# ———————————————————— encode / finalize ————————————————————
def test_encode_records_acceptance_and_finalize_guards(tmp_path):
    out = tmp_path/"pendulum~horizon=64,prand=train,schedule=v14,tubelet=pair-40"
    base = [sys.executable, "-B", str(ROOT/"tools/encode_v7.py")]
    args = ["--system", "pendulum", "--variant", KNOBS+",tubelet=pair", "--trajectories", "40", "--splits", "test", "--output", str(out)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA")}
    env["PYTHONPATH"] = str(ROOT/"src")
    subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu"], env=env, check=True, capture_output=True)
    r = subprocess.run(base+["finalize"]+args, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    folders = sorted(p for p in out.iterdir() if p.is_dir())
    m = json.loads((folders[0]/"manifest.json").read_text(encoding="utf-8"))
    g = m["generation"]
    assert "src/po_jepa/v14_scenes.py" in g["generator_source_sha256"] and "v13_choices" not in g
    acc = m["controls"]["schedule"]["acceptance"]
    assert acc["rule"] == V.rule_record("pendulum") and type(acc["attempt"]) is int
    report = json.loads(next(out.glob("*report*.json")).read_text(encoding="utf-8")) if list(out.glob("*report*.json")) else None
    if report is not None:
        assert "main_v14" in json.dumps(report)
    import hashlib
    mm = json.loads(json.dumps(m)); mm["controls"]["schedule"]["acceptance"]["rule"]["k"] = 2.
    (folders[0]/"manifest.json").write_text(json.dumps(mm), encoding="utf-8")
    sha = hashlib.sha256((folders[0]/"manifest.json").read_bytes()).hexdigest()
    (folders[0]/"COMPLETE.json").write_text(json.dumps(dict(manifest_sha256=sha)), encoding="utf-8")
    r = subprocess.run(base+["finalize"]+args, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "生成后验收" in r.stderr
    mm = json.loads(json.dumps(m)); mm["generation"]["generator_source_sha256"]["src/po_jepa/v14_scenes.py"] = "0"*64
    (folders[0]/"manifest.json").write_text(json.dumps(mm), encoding="utf-8")
    sha = hashlib.sha256((folders[0]/"manifest.json").read_bytes()).hexdigest()
    (folders[0]/"COMPLETE.json").write_text(json.dumps(dict(manifest_sha256=sha)), encoding="utf-8")
    r1 = subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu"], env=env, capture_output=True, text=True)
    r2 = subprocess.run(base+["finalize"]+args, env=env, capture_output=True, text=True)
    assert r1.returncode != 0 and "v1.4" in r1.stderr and r2.returncode != 0
    # Codex V14-integ-dyn P2-1: every manifest consistently missing a configuration source (tubelet=pair -> tubelet_probe.py)
    for f in folders:
        mm = m if f == folders[0] else json.loads((f/"manifest.json").read_text(encoding="utf-8"))
        mm = json.loads(json.dumps(mm)); mm["generation"]["generator_source_sha256"].pop("src/po_jepa/tubelet_probe.py")
        (f/"manifest.json").write_text(json.dumps(mm), encoding="utf-8")
        (f/"COMPLETE.json").write_text(json.dumps(dict(manifest_sha256=hashlib.sha256((f/"manifest.json").read_bytes())
                                                       .hexdigest())), encoding="utf-8")
    r = subprocess.run(base+["finalize"]+args, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "tubelet_probe.py" in r.stderr, r.stderr[-500:]


def test_encode_cli_main_v14_all_splits_and_record_checks(tmp_path):
    """Stage-1 Codex P1 applies to schedule=v14 too: horizon=64 is the registered v1.4 protocol, not a long-horizon test set, so
    train and validation encode (shard 0/100 of 2000 = ids 0, 100, ..., 1900, all three splits, 65 frames). Finalize then runs
    the same per-trajectory record checks as spec=4 (stage-1 P2-4), with the header "knob": "schedule=v14" instead of spec 4."""
    import hashlib
    out = tmp_path/"dw-v14"
    base = [sys.executable, "-B", str(ROOT/"tools/encode_v7.py")]
    args = ["--system", "double_well", "--variant", "horizon=64,prand=train,schedule=v14", "--trajectories", "2000",
            "--output", str(out)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA")}
    env["PYTHONPATH"] = str(ROOT/"src")
    fake = ["--fake-encoder", "--device", "cpu"]
    run = lambda *extra: subprocess.run(base+list(extra[:1])+args+list(extra[1:]), env=env, capture_output=True, text=True)
    r = run("encode", *fake, "--shard", "0/100")
    assert r.returncode == 0, r.stderr[-2000:]
    man = {int(f.name): json.loads((f/"manifest.json").read_text(encoding="utf-8")) for f in out.iterdir() if f.is_dir()}
    assert sorted(man) == list(range(0, 2000, 100)) and {x["split"] for x in man.values()} == {"train", "validation", "test"}
    assert all(x["shape"][0] == 65 for x in man.values())
    r = run("encode", *fake, "--splits", "test")
    assert r.returncode == 0, r.stderr[-2000:]
    r = run("finalize", "--splits", "test")
    assert r.returncode == 0, r.stderr[-2000:]
    tid = 1800
    m = json.loads((out/f"{tid:04d}"/"manifest.json").read_text(encoding="utf-8"))

    def tamper(edit):
        mm = json.loads(json.dumps(m)); edit(mm)
        f = out/f"{tid:04d}"
        (f/"manifest.json").write_text(json.dumps(mm), encoding="utf-8")
        (f/"COMPLETE.json").write_text(json.dumps(dict(manifest_sha256=hashlib.sha256((f/"manifest.json").read_bytes())
                                                       .hexdigest())), encoding="utf-8")
        return run("finalize", "--splits", "test")

    def setk(*path, value):
        def edit(mm):
            d = mm["controls"]
            for k in path[:-1]:
                d = d[k]
            d[path[-1]] = value
        return edit
    for edit in (setk("schedule", "knob", value="spec=4"), setk("schedule", "version", value="v13"),
                 setk("schedule", "acceptance", "attempt", value=-1),
                 setk("schedule", "acceptance", "rejected", value=[{"attempt": 0, "fail": []}]),
                 setk("schedule", "acceptance", "n_full", value=-1),
                 # Codex V14-integ-dyn P2-2: non-negative but contradictory counts
                 lambda mm: mm["controls"]["schedule"]["acceptance"].update(n_full=0, n_cut=0, cut_fail=999),
                 lambda mm: mm["controls"]["schedule"]["acceptance"].update(cut_fail=mm["controls"]["schedule"]["acceptance"]
                                                                            ["n_cut"]+1),
                 lambda mm: mm["controls"]["schedule"]["acceptance"].update(n_full=mm["controls"]["schedule"]["acceptance"]
                                                                            ["n_full"]+1),
                 # Codex V14-integ-dyn P2-3: coefficients / prand records that contradict the string or the replayed draw
                 lambda mm: mm["controls"]["schedule"].update(coefficients={}, prand={"mode": "extrap"}),
                 setk("schedule", "prand", "mode", value="extrap"),
                 lambda mm: mm["controls"]["schedule"]["coefficients"].update(
                     drive=mm["controls"]["schedule"]["coefficients"]["drive"]*(1+1e-12))):
        r = tamper(edit)
        assert r.returncode != 0 and "v1.4" in r.stderr, r.stderr[-500:]
    r = tamper(lambda mm: mm)
    assert r.returncode == 0, r.stderr[-2000:]


GOLDEN_BEFORE_SPLIT = (   # System.variant_trajectory at 17b66b2 (before integrate() was split out); tick 16, tick 32, sum |x|
    ("double_well~process_noise=0.1:2000", 4, [0.819946546312582, -0.07322886596009676],
     [1.1217105482582255, -0.4906354944529848], 40.2677064419496),
    ("double_well:2000", 7, [-0.9186126142226783, 0.47702003890009015], [-1.0546456374486042, -0.06203277500552621],
     45.83342371171602),
    ("van_der_pol:2000", 3, [0.7558463236665292, -0.9192530871685722], [1.2393453259478426, 1.6861775230293572],
     55.111194443962866),
)


@pytest.mark.parametrize("tag,tid,mid,last,total", GOLDEN_BEFORE_SPLIT)
def test_integrate_split_matches_values_before_the_split(active, tag, tid, mid, last, total):
    """Codex V14-integ-dyn (section 4): an independent reference for the integrate() extraction, values computed with the
    pre-split code (17b66b2); rtol 1e-12 leaves room for libm differences across platforms only."""
    active(tag)
    st = systems.get().variant_trajectory(tid, datasets.active().knobs)
    assert np.allclose(st[16], mid, rtol=1e-12, atol=0) and np.allclose(st[-1], last, rtol=1e-12, atol=0)
    assert np.isclose(np.abs(st).sum(), total, rtol=1e-12, atol=0)


@pytest.mark.parametrize("mode", ["extrap", "combo"])
def test_finalize_prand_replay_pins_the_attempt_0_stratum(mode):
    """Codex V14-integ-dyn-fix1 P2: a retried combo / extrap record must carry the stratum of attempt 0 (as accept keeps it);
    a record with another legal stratum or a negative one, and coefficients filled in for it, is refused."""
    import importlib.util
    spec_ = importlib.util.spec_from_file_location("encode_v7_t", ROOT/"tools"/"encode_v7.py")
    enc = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(enc)
    ds = datasets.parse(f"pendulum~horizon=64,prand={mode},schedule=v14:2000")
    tid = 1
    s0 = V.coefficients("pendulum", tid, mode, 0)[1]["stratum"]

    def rec(attempt, stratum):
        coef, meta = V.coefficients("pendulum", tid, mode, attempt, stratum)
        meta = {k: (list(v) if isinstance(v, tuple) else v) for k, v in meta.items()}
        return {"coefficients": {k: float(v) for k, v in coef.items()}, "prand": {"mode": mode, **meta}}
    enc._main_v14_prand_check(tid, ds, rec(0, None), 0)          # attempt 0
    enc._main_v14_prand_check(tid, ds, rec(1, s0), 1)            # a correct retry keeps the attempt-0 stratum
    table = variants.PRAND_V14["pendulum"]
    n = len(variants.PRAND_COMBOS["pendulum"]) if mode == "combo" else sum(r.ext_lo is not None for r in table.values())
    for bad_stratum in [j for j in range(n) if j != s0]+[-1]:
        with pytest.raises(ValueError, match="分层"):
            enc._main_v14_prand_check(tid, ds, rec(1, bad_stratum), 1)

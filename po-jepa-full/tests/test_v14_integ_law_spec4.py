"""V14-integ: the v1.4 dataset strings (spec=4) of the law-audit systems.

Registration (datasets.SYSTEMS positions vs random-stream indices), dataset strings, the v1.4 window protocol, the accepted
generation in the dataset path (systems.LawSystem / law_controls), the generic acceptance against the segments' own checks,
retry streams, the catalog fields, the M1 damping bins and combo corner, the manifest record and the dataset summary.
"""
from dataclasses import replace
import math

import numpy as np
import pytest

from po_jepa import datasets, simulation, systems, variants
from po_jepa.physlaw import contact_audit, core, learnability, schedule, textbook, textbook_scenes, time_index
from po_jepa.physlaw import v14_dataset as V

NEW = ("projectile", "spring_oscillator", "open_chain", "tilt_single_puck", "tilt_many_pucks", "push_single_puck",
       "push_all_pucks", "push_one_puck_of_many")
V14_KNOBS = "horizon=64,prand=train,spec=4"


def _active(system, knobs):
    return datasets._set_for_tests(datasets.DatasetSpec(system, 2000, knobs))


# ———————————————————— registration and random streams ————————————————————
def test_registration_positions_and_stream_indices():
    assert datasets.SYSTEMS[13:16] == core.ORDER[:3]
    assert datasets.SYSTEMS[16:24] == NEW == core.IMPLEMENTED[3:11]          # V14-rotation appends its scenes after these
    assert datasets.LAW_SYSTEMS == core.IMPLEMENTED == variants.LAW_SYSTEMS
    assert set(systems.REGISTRY) == set(datasets.SYSTEMS)
    for name in datasets.LAW_SYSTEMS:          # law systems: entropy index from core.SYSTEM_INDEX (13-15 equal to the position)
        old = _active(name, "prand=train,spec=%d" % core.spec_version(name) if name in core.ORDER[:3] else V14_KNOBS)
        try:
            assert simulation.seed_entropy(7, 1) == core.entropy(name, 7, 1)
        finally:
            datasets._set_for_tests(old)
    assert [datasets.SYSTEMS.index(n) for n in core.ORDER[:3]] == [core.SYSTEM_INDEX[n] for n in core.ORDER[:3]] == [13, 14, 15]
    assert [core.SYSTEM_INDEX[n] for n in NEW] == list(range(33, 41))


def test_state_dims_match_models():
    for name in NEW:
        m = V.model(name)
        assert systems.REGISTRY[name].state_dim == 4*m.NMAX


# ———————————————————— dataset strings ————————————————————
def test_spec_versions_and_strings():
    assert core.spec_versions("oscillator_net") == (1, 4) and core.spec_versions("unequal_collisions") == (2, 4)
    assert core.spec_versions("forced_bodies") == (1,)
    for name in NEW:
        assert core.spec_versions(name) == (4,)
    for name in core.V14_SYSTEMS:
        v = variants.parse(name, V14_KNOBS)
        assert variants.format(name, v) == V14_KNOBS and v.spec == 4
        with pytest.raises(ValueError, match="horizon=64"):
            variants.parse(name, "prand=train,spec=4")
        with pytest.raises(ValueError, match="worlds"):
            variants.parse(name, V14_KNOBS+",worlds=16")
    with pytest.raises(ValueError, match="spec"):
        variants.parse("forced_bodies", V14_KNOBS)
    for name in NEW:
        with pytest.raises(ValueError, match="spec"):
            variants.parse(name, "prand=train,spec=1")
    # legacy strings unchanged
    assert variants.format("oscillator_net", variants.parse("oscillator_net", "prand=train,spec=1")) == "prand=train,spec=1"
    assert variants.format("unequal_collisions", variants.parse("unequal_collisions", "horizon=64,prand=train,spec=2")) == \
        "horizon=64,prand=train,spec=2"


def test_v14_window_protocol():
    for name in core.V14_SYSTEMS:
        assert time_index.protocol_of(name, 4) == time_index.V14_PROTOCOL
        assert time_index.horizon_of(name, 4) == schedule.HORIZON and time_index.context_length(name, 4) == schedule.CONTEXT
        assert time_index.scan_starts(name, 4) == schedule.STARTS
    assert time_index.horizon_of("oscillator_net") == 32 and time_index.context_length("oscillator_net") == 8   # spec 1 kept
    old = _active("oscillator_net", V14_KNOBS)
    try:
        # P2: spec=4 law datasets have horizon 64, so they are registered-context datasets (CTX32 stage 2, prereg v2.0 §12.2):
        # a test trajectory answers at every registered start from its earliest usable start (exam_windows); validation keeps
        # two registered starts per trajectory, the time_index.registered_starts rotation
        ticks = datasets.test_start_ticks(1801)
        assert datasets.registered_context(datasets.active())
        assert ticks == tuple(s for s in schedule.STARTS if s >= datasets.earliest_start(1801)) == schedule.STARTS
        assert datasets.registered_start_ticks(1601) == time_index.registered_starts(1601, "oscillator_net", 4)
    finally:
        datasets._set_for_tests(old)
    old = _active("oscillator_net", "prand=train,spec=1")
    try:
        assert set(datasets.test_start_ticks(1801)) <= set(time_index.SCAN_STARTS)
    finally:
        datasets._set_for_tests(old)


# ———————————————————— the dataset path reads the accepted generation ————————————————————
@pytest.mark.parametrize("name", core.V14_SYSTEMS)
def test_dataset_path_uses_accepted_generation(name):
    tid = 5
    old = _active(name, V14_KNOBS)
    try:
        acc = V.accepted(name, tid)
        c = systems.commanded_controls(tid)
        assert isinstance(c, systems.LongControls) and c.horizon == 64
        assert np.array_equal(systems.applied_ticks(tid, datasets.active().knobs, c), acc.schedule.u)
        rec = c.schedule
        assert rec["version"] == "v14" and rec["spec"] == 4 and rec["class"] == acc.schedule.cls
        assert rec["acceptance"]["attempt"] == acc.attempt and rec["acceptance"]["rule"] == V.rule_record()
        assert rec["catalog"]["physics_system"] == acc.setup.meta["physics_system"]
        m = V.model(name)
        states, frames = systems.get().frames(tid)
        X = m.trajectory(acc.setup, acc.schedule.u)
        assert np.array_equal(states, m.hidden(X[1:], acc.setup), equal_nan=True)
        assert frames.shape == (65, 256, 256, 3)
    finally:
        datasets._set_for_tests(old)


def test_legacy_m1_string_unchanged():
    """spec=1 M1 still uses the v1.3b registry model and the 1/4/8 random actions (core.commanded), not the v1.4 path."""
    old = _active("oscillator_net", "prand=train,spec=1")
    try:
        c = systems.commanded_controls(4)
        s, e, v = core.commanded("oscillator_net", 4, 32)
        assert np.array_equal(c.starts_ticks, s) and np.array_equal(c.values, v)
        m = core.model("oscillator_net")
        st = m.setup(4, "train")
        assert m.COEFS["gamma"].hi == .4 and V.model("oscillator_net").COEFS["gamma"].hi == .1
        states, _ = systems.get().frames(4)
        assert np.array_equal(states, m.hidden(m.trajectory(st, core.expand(s, e, v, 32))[1:], st), equal_nan=True)
    finally:
        datasets._set_for_tests(old)


def test_m1_attempt0_matches_segment_tool_rule():
    """At attempt 0 the accepted M1 trajectory is the V14-m1 tool's: OscillatorNet.v14().setup, schedule.generate on stream 1
    (v14, reverse pairs), A0 at rest (tools/v14_m1_check.py _verify_one)."""
    M = V.model("oscillator_net")
    for tid in range(6):
        acc = V.accepted("oscillator_net", tid)
        if acc.attempt:
            continue
        sc = schedule.generate("oscillator_net", core.rng("oscillator_net", tid, core.STREAM_ACTION), version="v14")
        st = M.setup(tid)
        if sc.cls == "A0":
            st = replace(st, geometry={**st.geometry, "v0": np.zeros_like(st.geometry["v0"])})
        assert np.array_equal(sc.u, acc.schedule.u) and sc.meta.get("reverse_pair") == acc.schedule.meta.get("reverse_pair")
        assert np.array_equal(M.trajectory(st, sc.u), M.trajectory(acc.setup, acc.schedule.u))
        assert acc.setup.params == st.params


@pytest.mark.parametrize("name", ("tilt_single_puck", "push_one_puck_of_many"))
def test_generic_acceptance_equals_puck_acceptance(name):
    """The generic loop (M1, V14-new) applied to a puck scene gives the puck scene's own generate_accepted: same attempt,
    schedule, setup coefficients and states, also when a strict rule forces regenerations."""
    m = V.model(name)
    for rule in (learnability.AcceptRule(), learnability.AcceptRule(sigma=6., max_attempts=6)):
        for tid in range(3):
            try:
                st1, sc1, X1, r1 = m.generate_accepted(tid, rule=rule)
            except RuntimeError:
                with pytest.raises(RuntimeError):
                    V.accept_generic(name, tid, rule=rule)
                continue
            st2, sc2, X2, r2 = V.accept_generic(name, tid, rule=rule)
            assert r1["attempt"] == r2["attempt"] and np.array_equal(sc1.u, sc2.u) and sc1.cls == sc2.cls
            assert st1.params == st2.params and np.array_equal(X1, X2)
            assert [x["attempt"] for x in r1["rejected"]] == [x["attempt"] for x in r2["rejected"]]
            assert [[f[:3] for f in x["fail"]] for x in r1["rejected"]] == [[f[:3] for f in x["fail"]] for x in r2["rejected"]]


def test_retry_streams_follow_the_attempt():
    """Attempt a >= 1: the action stream is the retry entropy of stream 1 (other inputs fixed: same class forced), and the
    coefficients / initial values come from the retry entropy too (errors list 2026-12-17 TT6: the action stream must be checked
    on its own)."""
    name, tid = "open_chain", 11
    s0, s1 = V.plan(name, tid, 0), V.plan(name, tid, 1)
    g = learnability.rng_retry(1, *core.entropy(name, tid, core.STREAM_ACTION))
    direct = schedule.generate(name, g, schedule.HORIZON, s0.cls, version="v14")
    assert s1.cls == s0.cls and np.array_equal(s1.u, direct.u) and not np.array_equal(s1.u, s0.u)
    st0, st1 = V.setup_at(name, tid, "train", None, 0, s0), V.setup_at(name, tid, "train", None, 1, s1)
    assert st0.params != st1.params and st1.meta["accept_attempt"] == 1
    assert not np.array_equal(st0.geometry["x0"], st1.geometry["x0"])
    assert core.rng is not None and core.rng(name, tid, 0).random() == np.random.Generator(np.random.PCG64(
        np.random.SeedSequence(core.entropy(name, tid, 0)))).random()      # the stream patch is undone


def test_a0_rest_start_only_where_the_row_says():
    """M1 (a0_rest_start) A0 trajectories start at rest, other M1 classes keep their drawn velocities; open_chain (no
    a0_rest_start) A0 keeps them too. Mutation I04."""
    name = "oscillator_net"
    a0 = next(t for t in range(200) if V.plan(name, t).cls == "A0")
    other = next(t for t in range(200) if V.plan(name, t).cls != "A0")
    st = V.setup_at(name, a0, "train", None, 0, V.plan(name, a0))
    assert st.meta["at_rest"] and not np.any(st.geometry["v0"])
    raw = V.model(name).setup(a0, "train", None)
    assert np.any(raw.geometry["v0"]) and np.array_equal(st.geometry["x0"], raw.geometry["x0"])
    st2 = V.setup_at(name, other, "train", None, 0, V.plan(name, other))
    assert not st2.meta["at_rest"] and np.any(st2.geometry["v0"])
    assert not schedule.schedule_of("open_chain", "v14").a0_rest_start
    oc = next(t for t in range(200) if V.plan("open_chain", t).cls == "A0")
    st3 = V.setup_at("open_chain", oc, "train", None, 0, V.plan("open_chain", oc))
    assert not st3.meta["at_rest"] and np.any(st3.geometry["v0"])


def test_class_d_drive_is_one_action():
    """A class-D schedule is judged as one action (t0, H) (tools/v14_m1_check.py runs()), not one action per drive tick; no
    v1.4 law row draws class D today (weights), so this pins the rule on a constructed schedule. Mutation I05."""
    H, t0 = schedule.HORIZON, 20
    drive = [schedule.Segment(t, t+1, t+1, "drive", (.3*math.sin(2*math.pi*(t-t0)/8)+.01, 0.)) for t in range(t0, H)]
    segs = [schedule.Segment(0, t0, t0, "free", (0., 0.))] + drive
    sch = schedule.Schedule("D", H, segs, drive={"t0": t0, "period": 8, "phase": 0., "amplitude": .3, "direction": 0.})
    assert V.actions_of(sch) == [(t0, H, "drive")]
    assert len(V.actions_of(schedule.Schedule("A", H, segs))) == H-t0      # the per-segment reading of other classes


def test_strict_rule_regenerates_m1():
    rule = learnability.AcceptRule(sigma=25., max_attempts=12)   # line 75 px: M1 pushes move the net 60-140 px
    seen = 0
    for tid in range(4):
        try:
            st, sc, X, rep = V.accept_generic("oscillator_net", tid, rule=rule)
        except RuntimeError:
            continue
        seen += rep["attempt"] > 0
        assert rep["attempt"] == len(rep["rejected"]) == len(rep["attempts"])-1
        assert all(f[2] < rule.k*rule.sigma for x in rep["rejected"] for f in x.get("fail", []))
        assert sc.cls == V.plan("oscillator_net", tid, 0).cls
        X2 = V.model("oscillator_net").trajectory(st, sc.u)
        assert np.array_equal(X, X2)
    assert seen >= 1


# ———————————————————— catalog ————————————————————
def test_catalog_fields():
    assert textbook_scenes.CATALOG == {n: textbook.catalog_meta(n) for n in ("projectile", "spring_oscillator", "open_chain")}
    assert [s.scene for s in textbook.scenes_of("vibration")] == [None, None, "dumbbell", None, "triangle"]
    assert [s.generator for s in textbook.scenes_of("collisions")] == ["unequal_collisions"]*3+["bouncing_balls",
                                                                                                  "unequal_collisions"]
    assert textbook.catalog_meta("oscillator_net", "triangle") == {"physics_system": "vibration", "system_order": 7,
                                                                   "scene_order": 5}
    assert textbook.catalog_meta("oscillator_net", "quad")["held_out"] is True
    for name in core.V14_SYSTEMS:
        st = V.accepted(name, 2).setup
        scene = st.meta["generator_scene_id"].split("/", 1)[1]
        expect = textbook.catalog_meta(name) if name in textbook.SCENE_OF else textbook.catalog_meta(name, scene)
        assert {k: st.meta[k] for k in expect} == expect
    st = V.accepted("oscillator_net", 2, "train", "pentagon").setup
    assert st.meta["held_out"] is True and st.meta["scene_order"] is None


# ———————————————————— M1 damping bins and the combo corner ————————————————————
def test_m1_gamma_bins_and_combo_corner():
    M = V.model("oscillator_net")
    assert M.COEFS["gamma"].hi == .1 and V.M1_GAMMA_EDGES_V14 == contact_audit.GAMMA_EDGES["v1.4"] == (0., .05)
    assert [V.gamma_bin(g) for g in (0., .01, .05, .0500001, .1)] == [0, 1, 1, 2, 2]
    assert contact_audit.bins_of({"k": 1., "gamma": .06, "m0": 1.}, "v1.4")["gamma"] == 2
    assert contact_audit.bins_of({"k": 1., "gamma": .06, "m0": 1.})["gamma"] == 1      # v1.3 bins unchanged
    k, g = M.COEFS["k"], M.COEFS["gamma"]
    k_lo = math.exp(math.log(k.lo)+(math.log(k.hi)-math.log(k.lo))*core.COMBO_QUANTILE)
    hits = 0
    for tid in range(60):
        p, meta = core.draw_params(M.name, M.COEFS, M.COMBOS, "combo", tid)
        if meta["combo"] == ("k", "gamma"):           # "k low x gamma high": gamma in the top quarter of the v1.4 range
            hits += 1
            assert .075-1e-12 <= p["gamma"] <= .1 and p["k"] <= k_lo+1e-12
        p, _ = core.draw_params(M.name, M.COEFS, M.COMBOS, "train", tid)
        assert 0. <= p["gamma"] <= .1
    assert hits >= 10


# ———————————————————— record and summary ————————————————————
def test_record_and_summary():
    accs = [V.accepted("spring_oscillator", t) for t in range(6)]
    r = V.record(accs[0])
    assert set(r["acceptance"]) == {"attempt", "rejected", "cut_fail", "n_full", "n_cut", "rule"}
    assert r["acceptance"]["n_full"]+r["acceptance"]["n_cut"] == len(V.actions_of(accs[0].schedule))
    s = V.summarize("spring_oscillator", accs)
    assert s["n"] == 6 and s["generated"] == 6+s["rejected"] and s["alarm"] == (s["reject_share"] > .01)
    assert "cells_coef_quartile_x_u_bin" in s and "cell_alarm" in s
    s1 = V.summarize("oscillator_net", [V.accepted("oscillator_net", t) for t in range(4)])
    assert set(s1["gamma_bins"]["cells"]) <= {"gamma_bin0", "gamma_bin1", "gamma_bin2"}


def test_m3_accept_reports_cells():
    m = V.model("unequal_collisions")
    rep = m.accept(3)
    assert rep["attempts"][-1]["rejected"] is False and len(rep["attempts"]) == rep["attempt"]+1
    assert len(rep["attempts"][-1]["seg"]) == rep["n_full"]
    acc = V.accepted("unequal_collisions", 3)
    assert np.array_equal(acc.schedule.u, m.actions(3)) and acc.schedule.meta["t_aim"] == m.plan(3)["t_aim"]


def test_encode_sources_cover_law_v14():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("encode_v7", root/"tools"/"encode_v7.py")
    enc = importlib.util.module_from_spec(spec); spec.loader.exec_module(enc)
    for f in enc.LAW_V14_SOURCES:
        assert (root/f).exists()
    names = {p.name for p in (root/"src/po_jepa/physlaw").glob("*.py")}
    used = {"core.py", "schedule.py", "learnability.py", "v14_dataset.py", "time_index.py", "textbook.py", "mechanics.py",
            "collisions.py", "textbook_m2.py", "textbook_scenes.py", "contact_audit.py", "render.py", "experiments.py",
            "rotation_scenes.py"}                                  # V14-rotation
    assert used <= names and {Path(f).name for f in enc.LAW_V14_SOURCES} == used
    assert enc._law_v14(datasets.DatasetSpec("projectile", 2000, V14_KNOBS), variants)
    assert not enc._law_v14(datasets.DatasetSpec("oscillator_net", 2000, "prand=train,spec=1"), variants)


# ———————————————————— review fix 1 (Codex V14-integ-law: 1 P1, 4 P2, 1 P3) ————————————————————
def _strict_m3():
    from po_jepa.physlaw.collisions import UnequalCollisions
    m = UnequalCollisions("v1.4")
    rule = learnability.AcceptRule(sigma=6.)
    for tid in range(36000, 36040):
        rep = m.accept(tid, rule)
        if rep["attempt"]:
            return m, tid, rep
    raise AssertionError("no M3 id regenerated under sigma 6")


def test_m3_retry_redraws_appearance():
    """Codex P2-1: on an M3 retry the appearance stream 14 follows learnability.retry_entropy like every other stream;
    attempt 0 keeps core.appearance (bit-identical)."""
    from po_jepa.physlaw.collisions import UnequalCollisions
    m, tid, rep = _strict_m3()
    a = rep["attempt"]
    st = m.setup(tid)
    n = st.geometry["n"]
    g = learnability.rng_retry(a, *core.entropy(m.name, tid, core.STREAM_APPEARANCE))
    want = tuple(int(i) for i in g.permutation(len(core.PALETTES["main"]))[:n])
    assert st.appearance["color_index"] == want
    plain = UnequalCollisions("v1.4").setup(tid)
    assert plain.appearance["color_index"] == core.appearance(m.name, tid, plain.geometry["n"], "main")["color_index"]
    assert plain.appearance["color_index"] != want


@pytest.mark.parametrize("where", ["trajectory", "advance"])
def test_m3_integrator_refusal_is_recorded_and_retried(where, monkeypatch):
    """Codex P2-2: an integrator refusal of the trajectory or of a counterfactual rejects the M3 attempt (counted, error
    recorded, next attempt), as for the pucks and the generic systems; the dataset record carries the error."""
    from po_jepa.physlaw.collisions import UnequalCollisions
    m = UnequalCollisions("v1.4")
    tid = next(t for t in range(36000, 36040) if m.segment_failures(t)["n_full"])
    orig = getattr(UnequalCollisions, where)

    def refuse(self, *args, **kw):
        import sys
        direct = where == "trajectory" or sys._getframe(1).f_code.co_name == "segment_failures"   # a counterfactual call
        if self.attempt_of(tid) == 0 and direct:
            raise RuntimeError("synthetic refusal")
        return orig(self, *args, **kw)
    monkeypatch.setattr(UnequalCollisions, where, refuse)
    rep = m.accept(tid)
    assert rep["attempt"] >= 1 and rep["rejected"][0] == (0, []) and rep["attempts"][0]["rejected"] is True
    msg = rep["errors"][0]["error"]
    assert rep["errors"][0]["attempt"] == 0 and "synthetic refusal" in msg
    assert msg.startswith("counterfactual: ") == (where == "advance")
    monkeypatch.setattr(V, "_MODELS", {**V._MODELS, "unequal_collisions": m})
    monkeypatch.setattr(V, "_CACHE", {})
    acc = V.accepted("unequal_collisions", tid)
    r = V.record(acc)["acceptance"]
    assert r["rejected"][0]["attempt"] == 0 and "synthetic refusal" in r["rejected"][0]["error"]
    assert V.summarize("unequal_collisions", [acc])["integrator_refusals"] == 1


def test_generic_refusal_policy_matches_pucks(monkeypatch):
    """Codex P2-2: one exception policy: RuntimeError (integrator refusal) rejects and regenerates, a ValueError (caller error)
    propagates, in accept_generic as in TextbookPucks.generate_accepted."""
    m = V.model("spring_oscillator")
    cls = type(m)
    orig = cls.trajectory
    calls = []

    def refuse(self, st, u, *a, **k):
        calls.append(st.meta["accept_attempt"])
        if st.meta["accept_attempt"] == 0:
            raise RuntimeError("synthetic refusal")
        return orig(self, st, u, *a, **k)
    monkeypatch.setattr(cls, "trajectory", refuse)
    st, sch, X, rep = V.accept_generic("spring_oscillator", 7)
    assert rep["attempt"] >= 1 and rep["rejected"][0]["error"] == "synthetic refusal"
    monkeypatch.setattr(cls, "trajectory", lambda self, st, u, *a, **k: (_ for _ in ()).throw(ValueError("bad call")))
    with pytest.raises(ValueError):
        V.accept_generic("spring_oscillator", 7)


def test_m3_max_attempts_is_the_total(monkeypatch):
    """Codex P3: at most rule.max_attempts generations in all (the first included), as AcceptRule says."""
    from po_jepa.physlaw.collisions import UnequalCollisions
    m = UnequalCollisions("v1.4")
    seen = []
    orig = UnequalCollisions.segment_failures

    def count(self, tid, *a, **k):
        seen.append(self.attempt_of(tid))
        return orig(self, tid, *a, **k)
    monkeypatch.setattr(UnequalCollisions, "segment_failures", count)
    tid = next(t for t in range(36000, 36040) if orig(m, t)["n_full"])
    seen.clear()
    with pytest.raises(RuntimeError, match="rejected 2 times"):
        m.accept(tid, learnability.AcceptRule(sigma=1e4, max_attempts=2))
    assert seen == [0, 1] and m.attempt_of(tid) == 0


def test_encode_cli_spec4_all_splits_and_finalize_guards(tmp_path):
    """Codex P1, P2-3, P2-4 through the real CLI (fake encoder, M3: the fastest acceptance): a spec=4 law string encodes train
    and validation trajectories too (65-frame caches; shard 0/100 = the split-table ids divisible by 100, all three splits); a resumed encode
    refuses a trajectory recorded with another systems.py; finalize (test split, 200 ids) passes, then refuses a trajectory
    recorded with another systems.py, an attempt outside [0, max_attempts), a non-v14 schedule record, a rejected list that
    does not match the attempt, a negative count, and controls that do not cover [0, 64)."""
    import hashlib
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    out = tmp_path/"m3-spec4"
    base = [sys.executable, "-B", str(root/"tools/encode_v7.py")]
    args = ["--system", "unequal_collisions", "--variant", V14_KNOBS, "--trajectories", "2000", "--output", str(out)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA")}
    env["PYTHONPATH"] = str(root/"src")
    fake = ["--fake-encoder", "--device", "cpu"]
    run = lambda *extra: subprocess.run(base+list(extra[:1])+args+list(extra[1:]), env=env, capture_output=True, text=True)
    r = run("encode", *fake, "--shard", "0/100")
    assert r.returncode == 0, r.stderr[-2000:]
    man = {int(f.name): json.loads((f/"manifest.json").read_text(encoding="utf-8")) for f in out.iterdir() if f.is_dir()}
    # P2 (option C): a multi-scene generator encodes the ids of configs/splits/multi_scene_ids.json (spec.trajectory_ids())
    # P2-fix1 (finalize inventory rule): the training inventory is the generator-order prefix train_ids(N) holding every
    # scene's whole table list (datasets.train_prefix_length); validation / test are exactly the per-scene lists
    from po_jepa import datasets
    from po_jepa.physlaw import textbook
    table = json.loads((root/"configs/splits/multi_scene_ids.json").read_text(encoding="utf-8"))["unequal_collisions"]
    every = sorted({*textbook.train_ids(datasets.train_prefix_length("unequal_collisions")),
                    *(t for row in table.values() for split in ("validation", "test") for t in row[split])})
    tests = sorted(t for row in table.values() for t in row["test"])
    assert sorted(man) == [t for t in every if t % 100 == 0] and {x["split"] for x in man.values()} == {"train", "validation", "test"}
    assert all(x["shape"][0] == 65 for x in man.values())

    def write(tid, mm):
        f = out/f"{tid:04d}"
        (f/"manifest.json").write_text(json.dumps(mm), encoding="utf-8")
        sha = hashlib.sha256((f/"manifest.json").read_bytes()).hexdigest()
        (f/"COMPLETE.json").write_text(json.dumps(dict(manifest_sha256=sha)), encoding="utf-8")

    m0 = man[0]
    stale = json.loads(json.dumps(m0)); stale["generation"]["generator_source_sha256"]["src/po_jepa/systems.py"] = "0"*64
    write(0, stale)
    r = run("encode", *fake, "--shard", "0/100")
    assert r.returncode != 0 and "systems.py" in r.stderr
    write(0, m0)

    r = run("encode", *fake, "--splits", "test")
    assert r.returncode == 0, r.stderr[-2000:]
    r = run("finalize", "--splits", "test")
    assert r.returncode == 0, r.stderr[-2000:]
    tid = tests[0]
    m = json.loads((out/f"{tid:04d}"/"manifest.json").read_text(encoding="utf-8"))

    def tamper(edit):
        mm = json.loads(json.dumps(m)); edit(mm); write(tid, mm)
        return run("finalize", "--splits", "test")

    acc = lambda mm: mm["controls"]["schedule"]["acceptance"]
    cases = {
        "systems.py": lambda mm: mm["generation"]["generator_source_sha256"].update({"src/po_jepa/systems.py": "0"*64}),
        "attempt -1": lambda mm: acc(mm).update(attempt=-1),
        "attempt 50": lambda mm: acc(mm).update(attempt=50),
        "v13 record": lambda mm: mm["controls"]["schedule"].update(version="v13", spec=1),
        "rejected list": lambda mm: acc(mm).update(attempt=acc(mm)["attempt"]+1),
        "negative count": lambda mm: acc(mm).update(cut_fail=-1),
        "controls cover": lambda mm: mm["controls"].update(ends_ticks=mm["controls"]["ends_ticks"][:-1]+[63]),
        "controls gap": lambda mm: (mm["controls"].update(ends_ticks=[        # a hole between two segments, records consistent
            e-1 if i == gap else e for i, e in enumerate(mm["controls"]["ends_ticks"])]),
            mm["controls"]["schedule"].update(natural_ends=[
                e-1 if i == gap else e for i, e in enumerate(mm["controls"]["schedule"]["natural_ends"])])),
    }
    c = m["controls"]
    gap = next(i for i in range(len(c["starts_ticks"])-1) if c["ends_ticks"][i]-c["starts_ticks"][i] >= 2)
    for name, edit in cases.items():
        r = tamper(edit)
        assert r.returncode != 0, name
    r = tamper(lambda mm: None)                                                 # the untouched manifest passes again
    assert r.returncode == 0, r.stderr[-2000:]
    # a whole dataset made by another systems.py (one consistent but stale SHA set) is refused too
    for t in tests:
        mm = json.loads((out/f"{t:04d}"/"manifest.json").read_text(encoding="utf-8"))
        mm["generation"]["generator_source_sha256"]["src/po_jepa/systems.py"] = "0"*64
        write(t, mm)
    r = run("finalize", "--splits", "test")
    assert r.returncode != 0 and "systems.py" in r.stderr

"""DSET3: dataset revision v1.3 action schedule, experiment groups, seed table (physlaw.schedule, physlaw.experiments)."""
import math

import numpy as np
import pytest

from po_jepa.physlaw import experiments as E, schedule as S


def _g(*e):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(e))))


@pytest.mark.parametrize("system", tuple(S.SYSTEMS))
def test_schedule_covers_horizon_in_square_and_is_deterministic(system):
    for i in range(300):
        a = S.generate(system, _g(1, i)); b = S.generate(system, _g(1, i))
        u = a.u
        assert u.shape == (64, 2) and np.abs(u).max() <= .5 and np.isfinite(u).all()
        assert np.array_equal(u, b.u) and a.cls == b.cls
        assert a.segments[0].start == 0 and a.segments[-1].end == 64
        assert all(x.end == y.start for x, y in zip(a.segments, a.segments[1:]))
        assert all(s.end - s.start >= 1 and s.natural_end >= s.end for s in a.segments)
        if a.cls != "D":
            for s in a.segments:
                assert (s.end < 64) or s.truncated == (s.natural_end > 64)


@pytest.mark.parametrize("system", tuple(S.SYSTEMS))
def test_class_shares_match_registered_weights(system):
    n = 4000
    cls = [S.generate(system, _g(2, i)).cls for i in range(n)]
    for c, w in zip(S.CLASSES, S.schedule_of(system).weights):
        assert abs(cls.count(c)/n - w) < 4*math.sqrt(w*(1-w)/n)+1e-9, (c, cls.count(c)/n, w)


def test_amplitude_tiers_and_corner_directions():
    rs, tiers = [], []
    for i in range(20000):
        u, t = S.draw_value(_g(3, i))
        rs.append(math.hypot(*u)); tiers.append(t)
        assert np.abs(u).max() <= .5
        lo, hi = S.TIERS[t][1:]
        assert lo - 1e-12 <= math.hypot(*u) <= hi + 1e-12
    tiers = np.array(tiers)
    for t, (w, _, _) in enumerate(S.TIERS):
        assert abs((tiers == t).mean() - w) < .015


def test_threshold_systems_use_fixed_grid():
    vals = set()
    for i in range(3000):
        u, t = S.draw_value(_g(4, i), grid=True)
        vals.add(round(math.hypot(*u), 9))
    allowed = {round(v, 9) for grid in S.TIER_GRIDS for v in grid}
    assert vals <= allowed


def test_class_protocol_shapes():
    for i in range(400):
        a = S.generate("forced_bodies", _g(5, i), cls="A0")
        assert a.segments[0].phase == "a0_push" and a.segments[0].start == 0
        lo, hi = S.SYSTEMS["forced_bodies"].a0_push
        assert lo <= a.segments[0].natural_end <= hi
        c = S.generate("unequal_collisions", _g(5, i), cls="C")
        assert not c.u.any()
        b = S.generate("pendulum", _g(5, i), cls="B")
        for s in b.segments:
            if s.phase == "pulse":
                assert 1 <= s.natural_end - s.start <= 4
            if s.phase == "gap" and s.start > 0:
                assert 4 <= s.natural_end - s.start <= 12
        e = S.generate("unequal_collisions", _g(5, i), cls="E")              # r10 E (no rest rule outside the main scenes)
        assert all(1 <= s.natural_end - s.start <= 16 for s in e.segments)
        for system in ("double_well", "pendulum"):                           # rest rule (Jerry 2026-12-17 11:01 UTC)
            e = S.generate(system, _g(5, i), cls="E")
            lo, hi = S.SETTLE[system]
            for k, s in enumerate(e.segments):
                n = s.natural_end - s.start
                if s.phase == "explore_push":
                    assert 1 <= n <= 16 and any(s.value)
                    if k+1 < len(e.segments):
                        assert e.segments[k+1].phase == "settle"
                else:
                    assert s.phase == "settle" and not any(s.value)
                    assert (0 <= n <= hi) if k == 0 else (lo <= n <= hi)
        d = S.generate("oscillator_net", _g(5, i), cls="D")
        assert d.drive["period"] in S.D_PERIODS and 64 - d.drive["t0"] >= 2*d.drive["period"]


def test_a_class_push_lengths_follow_table():
    for i in range(400):
        a = S.generate("oscillator_net", _g(6, i), cls="A")
        for s in a.segments:
            if s.phase == "push":
                assert s.natural_end - s.start in (8, 12, 16, 24)
            if s.phase == "release" and s.start > 0:
                assert 8 <= s.natural_end - s.start <= 16


def test_d_class_never_reads_the_trajectory():
    """D-class periods come from the fixed grid only: the same stream gives the same drive whatever system parameters exist."""
    p = {S.generate("oscillator_net", _g(7, i), cls="D").drive["period"] for i in range(500)}
    assert p <= set(S.D_PERIODS) and min(S.D_PERIODS) >= 4.


def test_prefix_split_rules():
    for i in range(600):
        sc = S.generate("unequal_collisions", _g(8, i))
        t, how = S.prefix_split(sc)
        if sc.cls == "C":
            assert (t, how) == (16, "free")
        elif how == "boundary":
            assert 16 <= t <= 32 and t in sc.boundaries()
            assert not [b for b in sc.boundaries() if 16 <= b < t]
        elif how == "fallback_early":
            assert 8 <= t < 16 and not [b for b in sc.boundaries() if 16 <= b <= 32]
        else:
            assert (t, how) == (16, "split")


def test_continue_protocol_alternates_and_uses_its_own_stream():
    for i in range(300):
        sc = S.generate("unequal_collisions", _g(9, i), cls="A")
        t, how = S.prefix_split(sc)
        if how != "boundary":
            continue
        prev = next(s for s in sc.segments if s.end == t)
        suf1 = S.continue_protocol("unequal_collisions", "A", prev, _g(10, i))
        suf2 = S.continue_protocol("unequal_collisions", "A", prev, _g(11, i))
        assert suf1[0].start == t and suf1[-1].end == 64
        assert suf1[0].phase == S.NEXT_PHASE[prev.phase]
        assert all(S.NEXT_PHASE[a.phase] == b.phase for a, b in zip(suf1, suf1[1:]))
        assert [s.value for s in suf1] != [s.value for s in suf2] or len(suf1) == 0


def test_index_convention_u_t_only_moves_x_t_plus_1():
    """r10 §3.3 (r4 P0-03): u_t acts on [t, t+1): changing u_t leaves x_0..x_t unchanged and changes x_{t+1}."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import dset_v13_mainscenes as M
    R = M.build("double_well", range(3), drive=(3., 12.))
    t = 20
    U2 = R["U"].copy(); U2[:, t] = np.array([.4, -.3])
    X2 = M.simulate("double_well", R["X"][:, 0], U2, R["P"])
    assert np.array_equal(X2[:, :t+1], R["X"][:, :t+1])
    assert np.all(np.abs(X2[:, t+1] - R["X"][:, t+1]).max(axis=1) > 0)


def test_context_holds_no_action_at_or_after_the_start():
    for s in S.STARTS:
        a, b = S.context_ticks(s)
        assert b == s and a == s - 32
    for T, starts in S.LEGAL_STARTS.items():
        assert all(s + T <= 64 for s in starts)


# ———————————————————— seed table and experiment groups ————————————————————
def test_blocks_pairwise_disjoint():
    names = list(E.BLOCKS)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            assert not set(E.BLOCKS[a]) & set(E.BLOCKS[b]), (a, b)
    assert E.block_of(1799) == "validation" and E.block_of(20599) == "experiment_groups"


RANGES = {"m0": (.5, 2., True, 0.), "m1": (.5, 2., True, 0.), "k": (.068, .55, True, 0.), "gamma": (0., .4, False, .35)}


def test_experiment_members_ids_splits_and_roles():
    ms = E.members("oscillator_net", RANGES)
    assert len(ms) == 600 and len({m.id for m in ms}) == 600
    assert all(m.id in E.BLOCKS["experiment_groups"] for m in ms)
    for g in range(120):
        grp = [m for m in ms if m.group == g]
        assert len({m.split for m in grp}) == 1                      # lineage split
    for kind, n in E.KINDS:
        test_groups = {m.group for m in ms if m.kind == kind and m.split == "test"}
        assert len(test_groups) >= (10 if n >= 10 else 2)
    g1 = [m for m in ms if m.kind == "G1"]
    held = {}
    for m in g1:
        assert set(m.override) == {E.G1_COEFS["oscillator_net"][(m.group) % 4]}
        if m.role != "fit":
            held.setdefault(m.role, 0); held[m.role] += 1
    assert set(held) == {"heldout_middle", "heldout_lowest", "heldout_highest"} and set(held.values()) == {20}
    zero_levels = E.level_values(RANGES["gamma"])
    assert zero_levels[0] == 0. and all(v > 0 for v in zero_levels[1:])


def test_g2_transforms_keep_history_and_stay_in_window():
    ms = E.members("pendulum", {"g_over_l": (5., 13., True, 0.), "damping": (0., .6, False, 0.), "drive": (.5, 2., True, 0.)})
    s = E.PREDICTION_START
    for kind in ("G2a", "G2b", "G2c", "G2d"):
        for g in sorted({m.group for m in ms if m.kind == kind})[:4]:
            grp = [m for m in ms if m.group == g]
            base = S.generate("pendulum", _g(12, g))
            us = [E.member_actions(m, base, _g(13, g)) for m in grp]
            for u in us:
                assert np.array_equal(u[:s], us[0][:s]) and np.abs(u).max() <= .5
            if kind == "G2b":
                r0 = np.hypot(*us[0][s:].T)
                assert all(np.allclose(np.hypot(*u[s:].T), r0) for u in us)
            if kind in ("G2c", "G2d"):
                for u in us:
                    nz = np.nonzero(np.any(u[s:] != 0, axis=1))[0]
                    assert len(nz) and nz.min() >= 0 and nz.max() < 16
            if kind == "G2a":
                assert not us[0][s:].any()


def test_residual_subsets_and_bank():
    fit, check = E.residual_subsets(13)
    assert len(fit) == 200 and len(check) == 100 and not set(fit) & set(check)
    assert set(fit) | set(check) <= set(E.BLOCKS["train"])
    cls = E.bank_classes("double_well")
    assert len(cls) == 1000
    for c, w in zip(S.CLASSES, S.schedule_of("double_well").weights):
        assert abs(cls.count(c) - 1000*w) <= 1
    U, c2, sha = E.action_bank("pendulum", lambda i: _g(14, i))
    U2, _, sha2 = E.action_bank("pendulum", lambda i: _g(14, i))
    assert U.shape == (1000, 64, 2) and sha == sha2 and c2 == E.bank_classes("pendulum")


def test_dw_crossing_flags():
    f = E.dw_crossing_flags([1., .8, -.9, -1.], [1., 1., 1., 1.], 1.)
    assert f == {"own_crosses": True, "intervention_crosses": False, "any_crosses": True, "final_well_changed": True}
    # Codex DSET3 P2-2: a window that starts inside the central band inherits the well from the history
    hist = [-1., .1]
    win = [.1, -.1, -.6]
    assert not E.dw_crossing_flags(win, win, 1., x_history=hist)["own_crosses"]
    assert not E.dw_crossing_flags(win, win, 1., start_label=-1)["own_crosses"]
    assert not E.dw_crossing_flags(win, win, 1.)["own_crosses"]          # unknown start: 0 -> -1 is not a crossing
    back = [.1, .3, -.2, -.7]                                            # into the band and back to the original well
    over = [.1, .3, .6, .9]                                              # through the band into the other well
    assert not E.dw_crossing_flags(back, back, 1., x_history=hist)["own_crosses"]
    f = E.dw_crossing_flags(over, back, 1., x_history=hist)
    assert f["own_crosses"] and not f["intervention_crosses"] and f["final_well_changed"]
    f = E.dw_crossing_flags([.1, .2], [.1, -.7], 1.)                     # own final unknown (never left the band)
    assert not f["final_well_changed"] and f["intervention_crosses"] is False
    with pytest.raises(ValueError):
        E.dw_crossing_flags(win, win, 1., start_label=2)


# ———————————————————— schedule=v13 knob (main scenes) ————————————————————
@pytest.fixture
def active_dataset():
    from po_jepa import datasets
    old = datasets.active()
    yield lambda text: datasets._set_for_tests(datasets.parse(text))
    datasets._set_for_tests(old)


def test_v13_knob_parse_format_and_rejections():
    from po_jepa import datasets, variants
    for text in ("double_well~horizon=64,prand=train,schedule=v13:2000",
                 "pendulum~horizon=64,prand=train,schedule=v13,tubelet=pair:2000"):
        spec = datasets.parse(text)
        assert spec.knobs.schedule == "v13"
        assert variants.parse(spec.system, variants.format(spec.system, spec.knobs)) == spec.knobs
    for bad, msg in (("double_well~schedule=v13:2000", "horizon=64"),
                     ("double_well~horizon=64,schedule=v13,zero=0.5:2000", "实验协议"),
                     ("double_well~horizon=64,schedule=v12:2000", "schedule"),
                     ("gray_scott~horizon=64,schedule=v13:2000", "主场景")):
        with pytest.raises(ValueError, match=msg):
            datasets.parse(bad)
    with pytest.raises(ValueError):
        datasets.parse("forced_bodies~spec=1,prand=train,schedule=v13:2000")
    assert variants.Variant().schedule is None and "schedule" not in variants.format("double_well", variants.Variant())


def test_v13_controls_equal_schedule_generate_and_carry_the_record(active_dataset):
    from po_jepa import simulation, systems
    for text, system in (("double_well~horizon=64,prand=train,schedule=v13:2000", "double_well"),
                         ("pendulum~horizon=64,prand=train,schedule=v13,tubelet=pair:2000", "pendulum")):
        active_dataset(text)
        classes = set()
        for tid in range(60):
            c = systems.commanded_controls(tid)
            s = S.generate(system, simulation._rng(tid, 1))
            assert isinstance(c, systems.LongControls) and c.horizon == 64
            assert np.array_equal(systems.applied_ticks(tid, systems.datasets.active().knobs, c), s.u)
            assert c.schedule["class"] == s.cls and len(c.schedule["phases"]) == len(c.starts_ticks)
            classes.add(s.cls)
        assert classes >= {"A", "B", "C", "E"}


def test_v13_dw_drive_is_three_times_the_old_draw(monkeypatch):
    from po_jepa import variants
    monkeypatch.setattr(variants, "PRAND_V13", variants._PRAND_V13_OPTIONS["A"])      # option A of S8 decision 1
    monkeypatch.setattr(variants, "V13_FIXED", variants._V13_FIXED_OPTIONS["A"])
    for tid in range(200):
        for mode in variants.PRAND_MODES:
            old = variants.prand_draw("double_well", mode, tid)
            new = variants.prand_draw("double_well", mode, tid, "v13")
            assert math.isclose(new["drive"], 3*old["drive"], rel_tol=1e-12)
            assert {k: v for k, v in new.items() if k != "drive"} == {k: v for k, v in old.items() if k != "drive"}
            if mode == "train":
                assert 3. <= new["drive"] <= 12.
    p = variants.prand_draw("pendulum", "train", 5, "v13")
    assert p == variants.prand_draw("pendulum", "train", 5)


def test_long_controls_lengths_relaxed_only_under_protocol(active_dataset):
    from po_jepa import systems
    starts, ends = np.array([0, 13, 40], dtype=np.int64), np.array([13, 40, 64], dtype=np.int64)
    values = np.zeros((3, 2))
    active_dataset("double_well~horizon=64,prand=train,schedule=v13:2000")
    systems.LongControls(0, starts, ends, values)
    active_dataset("double_well~horizon=64:2000")
    with pytest.raises(ValueError, match="1/2/4/8"):
        systems.LongControls(0, starts, ends, values)


def test_s8_switch_defaults_are_jerrys_decisions():
    """Jerry 2026-12-17: decision 3 = A (10:20 UTC); decision 1 back to A at 11:25 UTC (learnability first); decision 2 = A
    lives in tools/dset_v13_gates.py."""
    from po_jepa import variants
    assert variants.V13_CHOICES == {"D1": "A", "D3": "A"}
    assert variants.PRAND_V13 is variants._PRAND_V13_OPTIONS["A"] and variants.V13_FIXED == {}
    assert "push" in variants.SCHEDULE_SYSTEMS
    assert "push" not in variants._schedule_systems("B") and len(variants._schedule_systems("B")) == len(variants.SCHEDULE_SYSTEMS)-1


@pytest.mark.parametrize("option", ["A", "B", "C"])
def test_s8_d1_options_switch_the_ranges(monkeypatch, option):
    from po_jepa import variants
    monkeypatch.setattr(variants, "PRAND_V13", variants._PRAND_V13_OPTIONS[option])
    monkeypatch.setattr(variants, "V13_FIXED", variants._V13_FIXED_OPTIONS[option])
    lo, hi = {"A": (3., 12.), "B": (1., 4.), "C": (1., 3.5)}[option]
    for tid in range(100):
        dw = variants.prand_draw("double_well", "train", tid, "v13")
        assert lo <= dw["drive"] <= hi
        old = variants.prand_draw("double_well", "train", tid)
        assert {k: v for k, v in dw.items() if k != "drive"} == {k: v for k, v in old.items() if k != "drive"}
        p = variants.prand_draw("pendulum", "train", tid, "v13")
        if option == "C":
            assert .5 <= p["g_over_l"] <= 1.3 and .1 <= p["drive"] <= .4
        else:
            assert p == variants.prand_draw("pendulum", "train", tid)
    v = variants.parse("pendulum", "horizon=64,prand=train,schedule=v13,tubelet=pair")
    tp = variants.trajectory_params("pendulum", v, 3)
    assert ({"init_angle": .6, "init_rate": .5}.items() <= tp.items()) == (option == "C")
    v6 = variants.parse("pendulum", "horizon=64,prand=train,tubelet=pair")
    assert "init_angle" not in variants.trajectory_params("pendulum", v6, 3)


def test_s8_pendulum_initial_default_is_bitwise_the_old_draw():
    from po_jepa import second_order
    P = second_order.SYSTEMS["pendulum"]
    for tid in range(50):
        g = second_order.rng("pendulum", tid, 0)
        old = np.array([g.uniform(-math.pi, math.pi), g.uniform(-3., 3.)])
        assert np.array_equal(P.initial(tid, {}), old)
        q = P.initial(tid, {"init_angle": .6, "init_rate": .5})
        assert abs(q[0]) <= .6 and abs(q[1]) <= .5


def test_encode_guards_schedule_version_and_s8_choices(tmp_path):
    """Codex DSET3 P2-1 and DSET3-fix1 P2-1: under schedule=v13 the manifest records the schedule.py hash and the S8 decision
    switches; encode refuses to skip and finalize refuses to collect trajectories made with another version or other choices."""
    import hashlib
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    from po_jepa import variants
    root = Path(__file__).resolve().parents[1]
    out = tmp_path/"double_well~horizon=64,prand=train,schedule=v13-40"
    base = [sys.executable, "-B", str(root/"tools/encode_v7.py")]
    args = ["--system", "double_well", "--variant", "horizon=64,prand=train,schedule=v13", "--trajectories", "40",
            "--splits", "test", "--output", str(out)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA")}
    env["PYTHONPATH"] = str(root/"src")
    subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu"], env=env, check=True, capture_output=True)
    subprocess.run(base+["finalize"]+args, env=env, check=True, capture_output=True)
    folders = sorted(p for p in out.iterdir() if p.is_dir())
    m = json.loads((folders[0]/"manifest.json").read_text(encoding="utf-8"))
    g = m["generation"]
    assert "src/po_jepa/physlaw/schedule.py" in g["generator_source_sha256"] and g["v13_choices"] == variants.V13_CHOICES

    def tamper(edit):
        mm = json.loads(json.dumps(m)); edit(mm["generation"])
        (folders[0]/"manifest.json").write_text(json.dumps(mm), encoding="utf-8")
        sha = hashlib.sha256((folders[0]/"manifest.json").read_bytes()).hexdigest()
        (folders[0]/"COMPLETE.json").write_text(json.dumps(dict(manifest_sha256=sha)), encoding="utf-8")
        r1 = subprocess.run(base+["encode"]+args+["--fake-encoder", "--device", "cpu"], env=env, capture_output=True, text=True)
        r2 = subprocess.run(base+["finalize"]+args, env=env, capture_output=True, text=True)
        return r1, r2

    other = {**variants.V13_CHOICES, "D1": "B"}                  # any option other than the current one
    r1, r2 = tamper(lambda gen: gen.update(v13_choices=other))
    assert r1.returncode != 0 and "S8 决定选项" in r1.stderr and r2.returncode != 0 and "S8 决定选项" in r2.stderr
    r1, r2 = tamper(lambda gen: gen["generator_source_sha256"].update({"src/po_jepa/physlaw/schedule.py": "0"*64}))
    assert r1.returncode != 0 and "physlaw/schedule.py" in r1.stderr and r2.returncode != 0
    r1, r2 = tamper(lambda gen: gen.pop("v13_choices"))
    assert r1.returncode != 0 and r2.returncode != 0


def test_dry_run_drift_reference_is_stable_and_damped():
    """Codex DSET3-fix1 P2-4 / P2-6: the damped constant-push displacement (g L + expm1(-g L)) / g^2 is stable for tiny drag
    and matches L^2 / 2 at g = 0; the M2 expected displacement and the M1 centre-of-mass reference use it."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import dset_v13_m1 as T1
    import dset_v13_m2 as T2
    for mod in (T1, T2):
        assert mod.drift(0., 16) == 128.
        assert abs(mod.drift(1e-12, 16)-128.) < 1e-6 and abs(mod.drift(1e-6, 16)-127.99931733563537) < 1e-9
        assert abs(mod.drift(1., 16)-15.000000112535174) < 1e-12
        assert all(mod.drift(g, 16) > mod.drift(2*g, 16) for g in (1e-9, 1e-5, 1e-3, .1))
    assert abs(T2.expected_dx({"gamma": 1e-9, "L": 16, "ref": 1e9})-128.) < 1e-3
    assert T2.expected_dx({"gamma": 0., "L": 16, "ref": float("nan")}) is None


def test_gate_tool_binds_s5_evidence_to_the_decision_1_option():
    """Codex DSET3-fix2 P2: S5 evidence made with one parameter configuration must not pass the gate for another option."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import dset_v13_gates as G
    import dset_v13_mainscenes as MS

    def entry(cfg, detected=1.):
        r = {k: {"gain_upper95": .001, "crt_p": .5} for k in ("u_x", "u_y", "length")}
        return {**r, "all_starts": True, "positive_control": {"0.05": {"detected_share": detected}}, "config": cfg}
    dw_a, pe_a = MS.config("double_well", (3., 12.)), MS.config("pendulum")
    assert dw_a == G.EXPECTED["A"]["double_well"] and pe_a == G.EXPECTED["A"]["pendulum"]
    assert G.s5_verdict(entry(dw_a), "double_well", "A", True)["verdict"] == "pass"
    assert G.s5_verdict(entry(dw_a), "double_well", "B", True)["verdict"] == "MISSING"
    assert G.s5_verdict(entry(dw_a), "double_well", "C", True)["verdict"] == "MISSING"
    assert G.s5_verdict(entry(pe_a), "pendulum", "B", True)["verdict"] == "pass"       # option B leaves the pendulum as is
    assert G.s5_verdict(entry(pe_a), "pendulum", "C", True)["verdict"] == "MISSING"
    assert G.s5_verdict(entry(MS.config("double_well", (1., 4.))), "double_well", "B", True)["verdict"] == "pass"
    assert G.s5_verdict({k: v for k, v in entry(dw_a).items() if k != "config"}, "double_well", "A", True)["verdict"] == "MISSING"
    assert G.s5_verdict(entry(dw_a, detected=.5), "double_well", "A", True)["verdict"] == "FAIL"
    assert G.s5_verdict(None, "pendulum", "A", False)["verdict"] == "MISSING"


def test_gate_verdicts_use_only_main_scene_entries_whose_config_matches(tmp_path):
    """Codex DSET3-fix3 P2: every main-scene gate row (S1 / S4 / S6, and S5) is read from an entry whose recorded config is the
    one the decision-1 option asks for; an entry under the usual key name but made with another config, or made under the
    old schedule, is never used, and missing files give MISSING rows instead of a crash."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import dset_v13_gates as G
    import dset_v13_mainscenes as MS

    for d1, dw, pend in (("A", (3., 12.), None), ("B", (1., 4.), None), ("C", (1., 3.5), MS.PEND_C)):
        assert MS.config("double_well", dw) == G.EXPECTED[d1]["double_well"]
        assert MS.config("pendulum", None, pend) == G.EXPECTED[d1]["pendulum"]

    def main_entry(scene, cfg, schedule="v13", den=.6, s4=.7, over=0, c=.7):
        return {"scene": scene, "schedule": schedule, "config": cfg,
                "S1": {"denominator_share": den, "pass_rate_in_denominator": .9},
                "S4_T8": {"by_class": {"A": s4, "B": s4, "C": c}},
                "S6_by_param_bin": {"cells": 90, "cells_over_16px": over, "worst_p95": 20. if over else 10.}}

    def s5_entry(cfg):
        r = {k: {"gain_upper95": .001, "crt_p": .5} for k in ("u_x", "u_y", "length")}
        return {**r, "all_starts": True, "positive_control": {"0.05": {"detected_share": 1.}}, "config": cfg}
    dw_b = MS.config("double_well", (1., 4.))
    pe_c = MS.config("pendulum", None, MS.PEND_C)
    main = {
        # the option-A key name, but made with the option-B range: must count for B only
        "double_well_drive_3_12": main_entry("double_well", dw_b, over=1),
        # option-A config under the old schedule: never used
        "double_well_drive_3_12_v6": main_entry("double_well", G.EXPECTED["A"]["double_well"], schedule="v6"),
        # the option-A pendulum key name, made with the option-C configuration
        "pendulum": main_entry("pendulum", pe_c, den=.4, c=.1),
    }
    (tmp_path/"main_scenes_dryrun.json").write_text(json.dumps(main))
    (tmp_path/"s5_main_all_grouped.json").write_text(json.dumps({"double_well": s5_entry(dw_b)}))
    (tmp_path/"s5_main_all_grouped_C.json").write_text(json.dumps({"pendulum": s5_entry(pe_c)}))

    va = G.verdicts(tmp_path, "A", "A")
    for scene in ("double_well", "pendulum"):
        for g in ("S1", "S4", "S5", "S6"):
            assert va[(scene, g)]["verdict"] == "MISSING", (scene, g, va[(scene, g)])
    for sys_ in ("M1", "M2", "M3"):
        assert all(r["verdict"] == "MISSING" for (s, _), r in va.items() if s == sys_)

    vb = G.verdicts(tmp_path, "B", "A")
    assert vb[("double_well", "S1")]["verdict"] == "pass" and vb[("double_well", "S4")]["verdict"] == "pass"
    assert vb[("double_well", "S6")]["verdict"] == "FAIL"           # hard under B, one cell over
    assert vb[("double_well", "S5")]["verdict"] == "pass"
    assert vb[("pendulum", "S1")]["verdict"] == "MISSING"           # option B keeps the option-A pendulum, which is absent

    vc = G.verdicts(tmp_path, "C", "A", "r10")                      # slow-pendulum rule tested separately
    assert vc[("double_well", "S1")]["verdict"] == "MISSING"
    assert vc[("pendulum", "S1")]["verdict"] == "FAIL"              # den 0.4 < 0.5, read from the config-matching entry
    assert vc[("pendulum", "S4")]["verdict"] == "pass"              # class C reported only under D2 = A
    assert vc[("pendulum", "S6")]["verdict"] == "pass" and vc[("pendulum", "S6")]["note"] == "hard"
    assert vc[("pendulum", "S5")]["verdict"] == "pass"
    assert G.verdicts(tmp_path, "C", "C")[("pendulum", "S4")]["verdict"] == "FAIL"   # r10 text keeps class C hard

    main["double_well_copy"] = main_entry("double_well", dw_b)
    (tmp_path/"main_scenes_dryrun.json").write_text(json.dumps(main))
    with pytest.raises(ValueError):
        G.verdicts(tmp_path, "B", "A")


def test_gate_reads_s5_files_of_all_options_together(tmp_path):
    """Codex DSET3-fix4 P3: A, B and C S5 files sit in one directory. Option B's file holds the double well only, its pendulum
    comes from the A file (same config); a duplicate pendulum entry with the A config is refused, never double counted."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import dset_v13_gates as G
    import dset_v13_mainscenes as MS
    import dset_v13_s5 as S5

    src = Path(S5.__file__).read_text()
    assert '"B": (("double_well", (1., 4.), None),),' in src      # the B setup builds the double well only

    def s5_entry(cfg):
        r = {k: {"gain_upper95": .001, "crt_p": .5} for k in ("u_x", "u_y", "length")}
        return {**r, "all_starts": True, "positive_control": {"0.05": {"detected_share": 1.}}, "config": cfg}
    a = {"double_well": s5_entry(MS.config("double_well", (3., 12.))), "pendulum": s5_entry(MS.config("pendulum"))}
    b = {"double_well": s5_entry(MS.config("double_well", (1., 4.)))}
    c = {"double_well": s5_entry(MS.config("double_well", (1., 3.5))),
         "pendulum": s5_entry(MS.config("pendulum", None, MS.PEND_C))}
    for name, f in (("", a), ("_B", b), ("_C", c)):
        (tmp_path/f"s5_main_all_grouped{name}.json").write_text(json.dumps(f))
    for d1 in "ABC":
        v = G.verdicts(tmp_path, d1, "A")
        assert v[("double_well", "S5")]["verdict"] == "pass" and v[("pendulum", "S5")]["verdict"] == "pass", d1
    (tmp_path/"s5_main_all_grouped_B.json").write_text(json.dumps({**b, "pendulum": a["pendulum"]}))
    with pytest.raises(ValueError):
        G.verdicts(tmp_path, "B", "A")


def test_slow_pendulum_rule_switch_changes_only_the_option_c_pendulum_rows():
    """Pendulum card (2026-12-17): under D1 = C and D2 = A the slow-pendulum S1 / S4 rule is one switch; other options and the
    double well are untouched."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    import dset_v13_gates as G

    e = {"S1": {"denominator_share": .76, "pass_rate_in_denominator": .27, "pass_rate_in_denominator_end_3f": .84},
         "S4_T8": {"by_class": {"A": .61, "A0": .60, "B": .48, "C": .50, "E": .65}},
         "S4_T16": {"by_class": {"A": .74, "A0": .68, "B": .55, "C": .45, "E": .73}},
         "S6_by_param_bin": {"cells": 45, "cells_over_16px": 0, "worst_p95": 15.}}
    a = G.main_rows(e, "pendulum", "C", True, "A")
    assert a["S1"]["verdict"] == "pass" and "84.0%" in a["S1"]["value"]
    assert a["S4"]["verdict"] == "FAIL" and "45.0%" in a["S4"]["value"]           # T = 16 and class C hard
    b = G.main_rows(e, "pendulum", "C", True, "B")
    assert b["S1"]["verdict"] == "pass" and b["S4"]["verdict"] == "pass" and "60.0%" in b["S4"]["value"]
    r = G.main_rows(e, "pendulum", "C", True, "r10")
    assert r["S1"]["verdict"] == "FAIL" and r["S4"]["verdict"] == "FAIL" and "48.0%" in r["S4"]["value"]
    for d1, rev in (("A", True), ("C", False)):                                    # rule not applied outside D1 = C, D2 = A
        x = G.main_rows(e, "pendulum", d1, rev, "A")
        assert x["S1"]["verdict"] == "FAIL" and "48.0%" in x["S4"]["value"]
    assert G.main_rows(e, "double_well", "C", True, "A")["S1"]["verdict"] == "FAIL"
    no = {**e, "S1": {k: v for k, v in e["S1"].items() if k != "pass_rate_in_denominator_end_3f"}}
    assert G.main_rows(no, "pendulum", "C", True, "A")["S1"]["verdict"] == "MISSING"


def test_rest_rule_options_and_continuation():
    """REST_RULE: "none" keeps the r10 tables, "EAB" also lengthens the A rests and B gaps of the main scenes; M1–M3 never change.
    The M3-style continuation after an E push goes on with a rest."""
    none, e, eab = S._systems("none"), S._systems("E"), S._systems("EAB")
    for system in ("oscillator_net", "forced_bodies", "unequal_collisions"):
        assert none[system] == e[system] == eab[system] and e[system].settle is None
    for system in ("double_well", "pendulum"):
        assert none[system].settle is None and e[system].settle == eab[system].settle == S.SETTLE[system]
        assert e[system].rest == none[system].rest and eab[system].rest == S.SETTLE[system] == eab[system].gap
        assert e[system].gap == none[system].gap == S.PULSE_GAP
    sc = S.generate("double_well", _g(9, 1), cls="E")
    push = next(s for s in sc.segments if s.phase == "explore_push")
    nxt = S.continue_protocol("double_well", "E", push, _g(9, 2))
    assert nxt and nxt[0].phase == "settle" and S.SETTLE["double_well"][0] <= nxt[0].natural_end-nxt[0].start

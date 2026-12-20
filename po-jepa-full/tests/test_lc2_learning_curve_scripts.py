"""LC2: learning-curve scripts (lc_generate_encode, lc_check_hashes, lc_train_eval) and the per-scene id rules.

Everything here runs on synthetic caches (manifest.json + COMPLETE.json per trajectory); no simulation, encoder or training.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from po_jepa import learning_curve as lc
from po_jepa import learning_curve_io as lio
from po_jepa.physlaw import textbook

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = lc.load_layout(ROOT/"configs"/"learning_curve"/"lc_prerun_layout.json")
SMOKE = lc.load_layout(ROOT/"configs"/"learning_curve"/"lc_smoke_layout.json")
MAIN = ("pendulum", "bouncing_balls")


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/"tools"/f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_dataset(generator, prand="train"):
    knob = "schedule=v14" if generator in MAIN else "spec=4"
    return f"{generator}~horizon=64,prand={prand},{knob},tubelet=pair:2000"


@pytest.fixture(autouse=True)
def table(monkeypatch):
    monkeypatch.setattr(lio, "dataset_string", fake_dataset)


def scene_of(generator, tid):
    """Deterministic synthetic scene draw of a mixed generator (about 1/4 per M3 scene, 1/2 per M1 scene)."""
    scenes = {"unequal_collisions": ("two_disc", "wall_return", "three_disc", "spin_friction"),
              "oscillator_net": ("dumbbell", "triangle")}[generator]
    return scenes[(tid*7919+13) % 97 % len(scenes)]


def write_traj(folder, tid, generator, *, scene=True, frames=None, salt=""):
    d = lio.trajectory_folder(folder, tid)
    d.mkdir(parents=True, exist_ok=True)
    sched = {"version": "v14"}
    if scene and generator in ("unequal_collisions", "oscillator_net"):
        sched["generator_scene_id"] = f"{generator}/{scene_of(generator, tid)}"
    m = dict(trajectory_id=tid, frames=[dict(tick=t, image_sha256=f"{generator}-{tid}-{t}{salt}") for t in range(frames or 3)],
             states_sha256=f"s-{generator}-{tid}", controls={"schedule": sched, "u": [tid, 1]},
             tubelet={"first_prev": {"image_sha256": f"p-{generator}-{tid}"}})
    (d/"manifest.json").write_text(json.dumps(m))
    (d/"COMPLETE.json").write_text("{}")


def fill(root, generator, n_train, *, validation=True):
    folder = lio.dataset_folder(root, generator)
    for tid in textbook.train_ids(n_train):
        write_traj(folder, tid, generator)
    if validation:
        for tid in textbook.VALIDATION:
            write_traj(folder, tid, generator)
    return folder


# ---------------------------------------------------------------- keys and layout ----
def test_keys_and_generators():
    assert lio.split_key("projectile") == ("projectile", None)
    assert lio.split_key("unequal_collisions/two_disc") == ("unequal_collisions", "two_disc")
    for bad in ("", "/x", "a/", "a/b/c"):
        with pytest.raises(ValueError):
            lio.split_key(bad)
    g = lio.generators(LAYOUT.scenes("collisions"))
    assert list(g) == ["unequal_collisions", "bouncing_balls"] and len(g["unequal_collisions"]) == 4
    with pytest.raises(ValueError):
        lio.generators(["oscillator_net", "oscillator_net/dumbbell"])
    with pytest.raises(ValueError):
        lc.Layout(base_train=1600, validation=range(1600, 1800), test=range(1800, 2000), extension_start=100000,
                  systems={"x": ("a/b/c",)})


def test_prerun_layout_one_scene_ids_agree_with_the_dataset_rule():
    # LC1's prefix rule and textbook.train_ids are the same list for every tested size of the pre-run layout
    for count in LAYOUT.allowed_counts():
        assert lc.train_ids(count, LAYOUT) == textbook.train_ids(count)
    assert SMOKE.allowed_counts() == {2: .125, 4: .25, 8: .5, 16: 1., 32: 2., 64: 4.}
    assert SMOKE.systems == LAYOUT.systems


# ---------------------------------------------------------------- id resolution ----
def test_one_scene_generator_takes_the_textbook_prefix():
    out = lio.resolve_train_ids("projectile", {"projectile": 3200}, None, 3200)
    assert out["projectile"] == textbook.train_ids(3200) and out["projectile"][1600] == 100000
    with pytest.raises(ValueError, match="only 100"):
        lio.resolve_train_ids("projectile", {"projectile": 200}, None, 100)
    assert lio.resolve_validation_ids("projectile", ["projectile"], None) == {"projectile": tuple(range(1600, 1800))}


def test_mixed_generator_takes_the_first_n_of_each_scene_and_stays_nested():
    label = lambda t: scene_of("unequal_collisions", t)        # noqa: E731
    keys = LAYOUT.scenes("collisions")[:3]+LAYOUT.scenes("collisions")[4:]
    order = textbook.train_ids(textbook.MAX_TRAIN)
    small = lio.resolve_train_ids("unequal_collisions", {k: 200 for k in keys}, label, 2000)
    large = lio.resolve_train_ids("unequal_collisions", {k: 400 for k in keys}, label, 3000)
    for k in keys:
        scene = k.split("/")[1]
        assert len(small[k]) == 200 and all(label(t) == scene for t in small[k])
        assert large[k][:200] == small[k]                                   # nested
        expected = [t for t in order if label(t) == scene][:400]
        assert list(large[k]) == expected                                    # first n in the generator's id order
        assert not set(large[k]) & set(range(1600, 2000))                    # never validation or test
    assert any(t >= 100000 for k in keys for t in large[k])                 # extension ids after 1599
    with pytest.raises(ValueError, match="too few"):
        lio.resolve_train_ids("unequal_collisions", {k: 400 for k in keys}, label, 1000)


def test_mixed_validation_population_partitions_the_range():
    label = lambda t: scene_of("oscillator_net", t)        # noqa: E731
    pops = lio.resolve_validation_ids("oscillator_net", ["oscillator_net/dumbbell", "oscillator_net/triangle"], label)
    assert sorted(pops["oscillator_net/dumbbell"]+pops["oscillator_net/triangle"]) == list(range(1600, 1800))
    with pytest.raises(ValueError, match="no key"):
        lio.resolve_validation_ids("oscillator_net", ["oscillator_net/dumbbell"], label)


def test_scene_label_comes_from_the_manifest(tmp_path):
    folder = fill(tmp_path, "unequal_collisions", 10, validation=False)
    label = lio.cache_label_of("unequal_collisions", folder)
    assert label(3) == scene_of("unequal_collisions", 3)
    assert lio.encoded_train_prefix(folder) == 10
    with pytest.raises(ValueError):
        lio.scene_label("unequal_collisions", "oscillator_net/dumbbell")
    with pytest.raises(FileNotFoundError):
        label(11)


# ---------------------------------------------------------------- evaluation records with populations ----
def _record(system, counts, values, populations, seed=lc.CURVE_SEED, role="curve"):
    scenes = {}
    for key in counts:
        pop = populations.get(key, list(SMOKE.validation))
        v = values[key]
        scenes[key] = {m: dict(trajectory_ids=list(pop), numerator=[v*(1+.01*(i % 3)) for i in range(len(pop))],
                               denominator=[1.]*len(pop)) for m in lc.REQUIRED_METRICS}
    return dict(schema=lc.EVAL_SCHEMA, system=system, seed=seed, role=role, scene_train_counts=counts, scenes=scenes,
                validation_ids={k: list(v) for k, v in populations.items()})


def _pops():
    return {"oscillator_net/dumbbell": [1600, 1602, 1605, 1607], "oscillator_net/triangle": [1601, 1603, 1604, 1606, 1608, 1609]}


def test_decide_runs_on_the_smoke_layout_with_scene_populations(tmp_path):
    keys = SMOKE.scenes("vibration")
    curve = {.125: .5, .25: .3, .5: .2, 1.: .2}
    for f, v in curve.items():
        counts = lc.curve_counts("vibration", f, SMOKE)
        d = tmp_path/f"f{f}"
        d.mkdir()
        (d/"lc_eval.json").write_text(json.dumps(_record("vibration", counts, {k: v for k in keys}, _pops())))
    runs = lc.load_runs(tmp_path, SMOKE)
    assert runs[0].populations["oscillator_net/dumbbell"] == (1600, 1602, 1605, 1607)
    assert runs[0].populations["pendulum"] == tuple(range(1600, 1610))
    dec = lc.decide(runs, "vibration", SMOKE)
    assert dec["next_runs"][0]["role"] == "confirm"
    assert set(dec["final_counts"]) == set(keys) and dec["final_counts"]["pendulum"] == 8


def test_population_rules_are_enforced(tmp_path):
    keys = SMOKE.scenes("vibration")
    counts = lc.curve_counts("vibration", 1., SMOKE)
    good = _record("vibration", counts, {k: .2 for k in keys}, _pops())
    cases = []
    bad = json.loads(json.dumps(good)); del bad["validation_ids"]["oscillator_net/dumbbell"]; cases.append(bad)  # noqa: E702
    bad = json.loads(json.dumps(good)); bad["validation_ids"]["pendulum"] = [1600]; cases.append(bad)  # noqa: E702
    bad = json.loads(json.dumps(good))          # two scenes of one generator claim the same validation id
    bad["validation_ids"]["oscillator_net/triangle"] = [1600, 1603, 1604, 1606, 1608, 1609]
    for m in lc.REQUIRED_METRICS:
        bad["scenes"]["oscillator_net/triangle"][m]["trajectory_ids"] = [1600, 1603, 1604, 1606, 1608, 1609]
    cases.append(bad)
    bad = json.loads(json.dumps(good)); bad["validation_ids"]["oscillator_net/dumbbell"] = [1600, 1700]; cases.append(bad)  # noqa: E702
    bad = json.loads(json.dumps(good))
    bad["scenes"]["oscillator_net/dumbbell"]["D_pos_T8"]["trajectory_ids"] = [1600, 1602, 1605, 1608]; cases.append(bad)  # noqa: E702
    for i, rec in enumerate(cases):
        p = tmp_path/f"r{i}.json"
        p.write_text(json.dumps(rec))
        with pytest.raises(ValueError):
            lc.load_run(p, SMOKE)
    p = tmp_path/"ok.json"
    p.write_text(json.dumps(good))
    lc.load_run(p, SMOKE)


def test_bootstrap_uses_the_scene_population(monkeypatch, tmp_path):
    keys = SMOKE.scenes("vibration")
    seen = []
    real = lc.bootstrap_se

    def spy(a, b, *, population, key, replicates=lc.BOOTSTRAP_B):
        seen.append((key[1], tuple(population)))
        return real(a, b, population=population, key=key, replicates=replicates)
    monkeypatch.setattr(lc, "bootstrap_se", spy)
    for f in lc.FRACTIONS:
        d = tmp_path/f"f{f}"
        d.mkdir()
        (d/"lc_eval.json").write_text(json.dumps(_record("vibration", lc.curve_counts("vibration", f, SMOKE),
                                                         {k: .2 for k in keys}, _pops())))
    lc.decide(lc.load_runs(tmp_path, SMOKE), "vibration", SMOKE)
    pops = dict(seen)
    assert pops["oscillator_net/dumbbell"] == tuple(_pops()["oscillator_net/dumbbell"])
    assert pops["spring_oscillator"] == tuple(SMOKE.validation)


def test_populations_must_match_across_runs(tmp_path):
    keys = SMOKE.scenes("vibration")
    for f in lc.FRACTIONS:
        pops = _pops()
        if f == .5:
            pops = {"oscillator_net/dumbbell": [1600, 1602, 1605], "oscillator_net/triangle": [1601, 1603, 1604, 1606, 1607, 1608, 1609]}
        d = tmp_path/f"f{f}"
        d.mkdir()
        (d/"lc_eval.json").write_text(json.dumps(_record("vibration", lc.curve_counts("vibration", f, SMOKE),
                                                         {k: .2 for k in keys}, pops)))
    with pytest.raises(ValueError, match="has another validation population"):
        lc.decide(lc.load_runs(tmp_path, SMOKE), "vibration", SMOKE)


# ---------------------------------------------------------------- lc_check_hashes ----
def test_check_hashes_ok_and_mismatch(tmp_path, capsys):
    tool = _tool("lc_check_hashes")
    tool.lio.dataset_string = fake_dataset
    ref_root, run_root = tmp_path/"ref", tmp_path/"run"
    for root in (ref_root, run_root):
        for g in lio.generators(LAYOUT.scenes("kinematics")):
            fill(root, g, 5)
    ref = tmp_path/"ref.json"
    assert tool.main(["make-reference", "--system", "kinematics", "--features-root", str(ref_root), "--out", str(ref)]) == 0
    assert tool.main(["check", "--system", "kinematics", "--features-root", str(run_root), "--reference", str(ref)]) == 0
    assert "OK: 21" in capsys.readouterr().out
    write_traj(lio.dataset_folder(run_root, "projectile"), 3, "projectile", salt="x")          # one frame differs
    assert tool.main(["check", "--system", "kinematics", "--features-root", str(run_root), "--reference", str(ref)]) == 1
    assert "projectile id 3" in capsys.readouterr().out
    import shutil
    shutil.rmtree(lio.trajectory_folder(lio.dataset_folder(run_root, "tilt_many_pucks"), 1601))  # missing trajectory
    assert tool.main(["check", "--system", "kinematics", "--features-root", str(run_root), "--reference", str(ref)]) == 1
    assert tool.main(["check", "--system", "newton", "--features-root", str(run_root), "--reference", str(ref)]) == 1
    assert tool.main(["check", "--system", "kinematics", "--features-root", str(run_root),
                      "--reference", str(tmp_path/"none.json")]) == 2


def test_fingerprint_fields():
    m = dict(frames=[{"image_sha256": "a"}], states_sha256="s", controls={"u": [1]}, tubelet={"first_prev": {"image_sha256": "p"}})
    fp = lio.trajectory_fingerprint(m)
    assert set(fp) == {"frames", "states_sha256", "controls_sha256", "first_prev"}
    for field, value in (("states_sha256", "t"), ("controls", {"u": [2]})):
        assert lio.compare_fingerprints(fp, lio.trajectory_fingerprint({**m, field: value}))
    with pytest.raises(ValueError):
        lio.trajectory_fingerprint({**m, "frames": []})


# ---------------------------------------------------------------- lc_generate_encode ----
def test_generate_encode_grows_a_mixed_generator_until_every_scene_has_its_count(tmp_path, monkeypatch):
    tool = _tool("lc_generate_encode")
    tool.lio.dataset_string = fake_dataset
    calls = []

    def fake_run(cmd, log):
        calls.append(cmd)
        mode = cmd[2]
        if mode == "encode":
            n = int(cmd[cmd.index("--train-count")+1])
            out = Path(cmd[cmd.index("--output")+1])
            assert cmd[cmd.index("--splits")+1] == "train,validation"
            generator = cmd[cmd.index("--system")+1]
            for tid in list(textbook.train_ids(n))+list(textbook.VALIDATION):
                if not lio.is_complete(out, tid):
                    write_traj(out, tid, generator)
        return 0.
    monkeypatch.setattr(tool, "run", fake_run)
    monkeypatch.setattr(tool, "GROWTH", 1.0)
    rc = tool.main(["--system", "collisions", "--features-root", str(tmp_path), "--max-count", "300", "--fake-encoder"])
    assert rc == 0
    rec = json.loads((tmp_path/"lc_encode_collisions.json").read_text())
    m3 = rec["generators"]["unequal_collisions"]
    assert m3["rounds"] >= 1 and m3["train_count"] >= 1200
    for key, row in m3["keys"].items():
        assert row["count"] == 300 and row["validation_ids"]
    assert rec["generators"]["bouncing_balls"]["train_count"] == 300
    enc = [c for c in calls if c[2] == "encode"]
    assert all("--fake-encoder" in c for c in enc)
    assert any(c[2] == "finalize" for c in calls)


def test_generate_encode_never_offers_the_test_split():
    tool = _tool("lc_generate_encode")
    with pytest.raises(SystemExit):
        tool.main(["--system", "kinematics", "--features-root", "/tmp/x", "--splits", "train,validation,test", "--fake-encoder"])


# ---------------------------------------------------------------- lc_train_eval ----
def test_train_eval_refuses_invalid_runs_before_training(tmp_path):
    tool = _tool("lc_train_eval")
    base = ["--system", "kinematics", "--features-root", str(tmp_path), "--updates", "20000", "--out", str(tmp_path/"o")]
    for extra in (["--train-fraction", "0.5", "--seed", "1703"],             # formal seed
                  ["--train-fraction", "0.3", "--seed", "2703"],             # not a curve fraction
                  ["--train-fraction", "0.5", "--seed", "2704"],             # 2704 only at 100 %
                  ["--scene-train-counts", "tilt_single_puck=1600", "--seed", "2703"],   # not every key
                  ["--scene-train-counts", "tilt_single_puck=1000,projectile=1600,tilt_many_pucks=1600", "--seed", "2703"]):  # untested size
        with pytest.raises(SystemExit):
            tool.main(base+extra)
    assert not (tmp_path/"o").exists()


def test_train_eval_roles_and_dry_run(tmp_path, capsys):
    tool = _tool("lc_train_eval")
    tool.lio.dataset_string = fake_dataset
    for g in lio.generators(LAYOUT.scenes("vibration")):
        fill(tmp_path, g, 1600)
    keys = LAYOUT.scenes("vibration")
    args = ["--system", "vibration", "--features-root", str(tmp_path), "--updates", "20000", "--seed", "2703",
            "--out", str(tmp_path/"o"), "--dry-run"]
    counts = ",".join(f"{k}={3200 if k == 'pendulum' else 1600}" for k in keys)
    assert tool.main(args+["--scene-train-counts", counts]) == 2     # 1600 per M1 scene needs more generator ids
    fill(tmp_path, "oscillator_net", 4000)
    assert tool.main(args+["--scene-train-counts", counts]) == 2     # pendulum at 3200 needs extension ids not encoded
    assert "only 1600" in capsys.readouterr().err
    fill(tmp_path, "pendulum", 3200)
    assert tool.main(args+["--scene-train-counts", counts]) == 0
    out = capsys.readouterr().out
    assert "--physics-system vibration" in out and "pendulum=3200" in out and "--structure lf" in out
    assert "--scale 3m" in out and "--seed 2703" in out
    assert tool.main(args+["--train-fraction", "1.0"]) == 0
    ns = type("A", (), {})()
    for text, role in ((counts, "add"), (",".join(f"{k}=800" for k in keys), "confirm")):
        ns.train_fraction, ns.scene_train_counts, ns.free_counts, ns.system = None, text, False, "vibration"
        assert tool.counts_and_role(ns, LAYOUT)[1] == role
    ns.scene_train_counts, ns.free_counts = ",".join(f"{k}=5" for k in keys), True
    assert tool.counts_and_role(ns, LAYOUT) == ({k: 5 for k in keys}, "free")


def test_train_eval_per_trajectory_sums():
    tool = _tool("lc_train_eval")
    assert tool.per_trajectory([1600, 1601, 1602], np.array([1600, 1602, 1600]), [1., 2., 3.]) == [4., 0., 2.]


def test_arm_flags_pin_every_method_switch():
    tool = _tool("lc_train_eval")
    flags = tool.arm_flags("lf_full", "3m")
    names = [f for f in flags if f.startswith("--")]
    assert len(names) == len(set(names))
    assert flags[flags.index("--structure")+1] == "lf" and flags[flags.index("--scale")+1] == "3m"
    with pytest.raises(ValueError):
        tool.arm_flags("tf", "3m")

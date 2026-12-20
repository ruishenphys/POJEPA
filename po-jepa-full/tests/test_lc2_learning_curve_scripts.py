"""LC2: learning-curve scripts (lc_generate_encode, lc_check_hashes, lc_train_eval) and the per-scene id rules.

Everything here runs on synthetic caches (manifest.json + COMPLETE.json per trajectory); no simulation, encoder or training.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from po_jepa import datasets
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


def _make_table(train=1600):
    """A registered scene table built like tools/make_multi_scene_ids.py, from the synthetic scene draw."""
    out = {}
    for g, scenes in (("unequal_collisions", ("two_disc", "wall_return", "three_disc", "spin_friction")),
                      ("oscillator_net", ("dumbbell", "triangle"))):
        out[g] = {s: {} for s in scenes}
        for split, quota in (("train", train), ("validation", 200), ("test", 200)):
            got = {s: [] for s in scenes}
            for t in textbook.split_order(split):
                lab = scene_of(g, t)
                if len(got[lab]) < quota:
                    got[lab].append(int(t))
                if all(len(v) == quota for v in got.values()):
                    break
            for sc in scenes:
                out[g][sc][split] = got[sc]
    return out


TABLE = _make_table()


def _use_table(monkeypatch, path, table):
    """Point P2's table reader (datasets.scene_table, the only loader since LC2-fix3) at a table file."""
    Path(path).write_text(json.dumps(table))
    monkeypatch.setenv(datasets.SCENE_TABLE_ENV, str(path))
    monkeypatch.setattr(datasets, "_SCENE_TABLES", {})


@pytest.fixture(autouse=True)
def scene_table(monkeypatch, tmp_path):
    _use_table(monkeypatch, tmp_path/"multi_scene_ids.json", TABLE)


def write_traj(folder, tid, generator, *, scene=True, frames=None, salt="", label=None):
    d = lio.trajectory_folder(folder, tid)
    d.mkdir(parents=True, exist_ok=True)
    sched = {"version": "v14"}
    if scene and generator in ("unequal_collisions", "oscillator_net"):
        sched["generator_scene_id"] = f"{generator}/{label or scene_of(generator, tid)}"
    m = dict(trajectory_id=tid, frames=[dict(tick=t, image_sha256=f"{generator}-{tid}-{t}{salt}") for t in range(frames or 3)],
             states_sha256=f"s-{generator}-{tid}", controls={"schedule": sched, "u": [tid, 1]},
             tubelet={"first_prev": {"image_sha256": f"p-{generator}-{tid}"}})
    (d/"manifest.json").write_text(json.dumps(m))
    (d/"COMPLETE.json").write_text("{}")


def ids_of(generator, n_train, n_validation=200):
    """What encode_v7 --train-count n --eval-count m encodes for a generator (P2 rule): one-scene prefixes, or every
    scene's first n / m registered ids."""
    if generator not in TABLE:
        return list(textbook.train_ids(n_train))+list(range(1600, 1600+n_validation))
    return [t for sc in TABLE[generator].values() for t in sc["train"][:n_train]+sc["validation"][:n_validation]]


def fill(root, generator, n_train, *, validation=True, n_validation=200):
    folder = lio.dataset_folder(root, generator)
    for tid in ids_of(generator, n_train, n_validation if validation else 0):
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
    out = lio.resolve_train_ids("projectile", {"projectile": 3200})
    assert out["projectile"] == textbook.train_ids(3200) and out["projectile"][1600] == 100000
    assert lio.resolve_validation_ids("projectile", ["projectile"], LAYOUT) == {"projectile": tuple(range(1600, 1800))}
    assert lio.resolve_validation_ids("projectile", ["projectile"], SMOKE) == {"projectile": tuple(range(1600, 1610))}


def test_mixed_generator_takes_the_registered_scene_ids_and_stays_nested():
    keys = LAYOUT.scenes("collisions")[:3]+LAYOUT.scenes("collisions")[4:]
    order = textbook.train_ids(textbook.MAX_TRAIN)
    small = lio.resolve_train_ids("unequal_collisions", {k: 200 for k in keys})
    large = lio.resolve_train_ids("unequal_collisions", {k: 1600 for k in keys})
    for k in keys:
        scene = k.split("/")[1]
        assert len(small[k]) == 200 and all(scene_of("unequal_collisions", t) == scene for t in large[k])
        assert large[k][:200] == small[k]                                   # nested
        assert list(large[k]) == [t for t in order if scene_of("unequal_collisions", t) == scene][:1600]
        assert all(textbook.split_of(t) == "train" for t in large[k])      # never validation or test
    assert any(t >= 100000 for k in keys for t in large[k])                 # extension ids after 1599
    with pytest.raises(ValueError, match="registered scene table holds 1600"):
        lio.resolve_train_ids("unequal_collisions", {keys[0]: 3200, **{k: 1600 for k in keys[1:]}})


def test_mixed_validation_population_is_a_full_population_per_scene():
    keys = ["oscillator_net/dumbbell", "oscillator_net/triangle"]
    full = lio.resolve_validation_ids("oscillator_net", keys, LAYOUT)
    smoke = lio.resolve_validation_ids("oscillator_net", keys, SMOKE)
    for k in keys:
        assert len(full[k]) == 200 and smoke[k] == full[k][:10]            # option 丙: 200 per scene; smoke a prefix
        assert all(scene_of("oscillator_net", t) == k.split("/")[1] for t in full[k])
        assert all(textbook.split_of(t) == "validation" for t in full[k])
    assert not set(full[keys[0]]) & set(full[keys[1]])
    assert any(t >= 200000 for k in keys for t in full[k])                  # validation extension
    assert set(range(1600, 1800)) <= set(full[keys[0]]) | set(full[keys[1]])
    with pytest.raises(ValueError, match="no validation ids"):
        lio.resolve_validation_ids("oscillator_net", ["oscillator_net/ring"], LAYOUT)


def test_scene_labels_of_the_cache_must_match_the_table(tmp_path):
    folder = fill(tmp_path, "unequal_collisions", 10, validation=False)
    tr = lio.resolve_train_ids("unequal_collisions", {k: 10 for k in LAYOUT.scenes("collisions") if "/" in k})
    assert lio.check_scene_labels("unequal_collisions", tr, folder) == 40
    tid = tr["unequal_collisions/two_disc"][3]
    write_traj(folder, tid, "unequal_collisions", label="three_disc")
    with pytest.raises(ValueError, match="encoded as scene 'three_disc'"):
        lio.check_scene_labels("unequal_collisions", tr, folder)
    with pytest.raises(ValueError):
        lio.scene_label("unequal_collisions", "oscillator_net/dumbbell")


def test_scene_table_loader_is_p2s_and_refuses_bad_lists(tmp_path, monkeypatch):
    """LC2-fix3: one loader (P2's datasets.scene_table); it keeps the LC2-fix1 checks (other split, repeats, reorder,
    an id in two scenes)."""
    assert lio.load_scene_table() is datasets.scene_table()
    assert lio.load_scene_table()["oscillator_net"]["dumbbell"]["train"] == tuple(TABLE["oscillator_net"]["dumbbell"]["train"])
    assert not hasattr(lio, "SCENE_TABLE")                      # no second table path / parser in learning_curve_io

    def bad(edit):
        t = json.loads(json.dumps(TABLE))
        edit(t["oscillator_net"])
        _use_table(monkeypatch, tmp_path/f"bad{len(list(tmp_path.iterdir()))}.json", t)
        with pytest.raises(ValueError):
            lio.load_scene_table()
    d = lambda t: t["dumbbell"]                                 # noqa: E731
    bad(lambda t: d(t)["validation"].__setitem__(0, 1800))      # a test id in validation
    bad(lambda t: d(t)["train"].__setitem__(1, d(t)["train"][0]))   # repeated
    bad(lambda t: d(t)["train"].__setitem__(slice(0, 2), d(t)["train"][1::-1]))   # reordered
    bad(lambda t: t["triangle"]["train"].__setitem__(0, d(t)["train"][0]))   # in two scenes


def test_make_multi_scene_ids_extends_the_training_prefix(monkeypatch):
    tool = _tool("make_multi_scene_ids")
    monkeypatch.setattr(tool, "_label", lambda a: scene_of(*a))
    small, _ = tool.walk("oscillator_net", "train", None, 200)
    large, _ = tool.walk("oscillator_net", "train", None, 400)
    assert all(large[s][:200] == small[s] and len(large[s]) == 400 for s in small)


# ---------------------------------------------------------------- evaluation records with populations ----
SMOKE_CONFIG = dict(arm="lf_full", scale="1m", updates=500, smoke_eval_count=10)


def _record(system, counts, values, populations, seed=lc.CURVE_SEED, role="curve"):
    scenes = {}
    for key in counts:
        pop = populations.get(key, list(SMOKE.validation))
        v = values[key]
        scenes[key] = {m: dict(trajectory_ids=list(pop), numerator=[v*(1+.01*(i % 3)) for i in range(len(pop))],
                               denominator=[1.]*len(pop)) for m in lc.REQUIRED_METRICS}
    return dict(schema=lc.EVAL_SCHEMA, system=system, seed=seed, role=role, scene_train_counts=counts, scenes=scenes,
                validation_ids={k: list(v) for k, v in populations.items()}, **SMOKE_CONFIG)


def _pops():
    return {k: list(v) for k, v in lio.resolve_validation_ids(
        "oscillator_net", ["oscillator_net/dumbbell", "oscillator_net/triangle"], SMOKE).items()}


def _with_pop(rec, key, ids):
    rec["validation_ids"][key] = ids
    for m in rec["scenes"][key].values():
        m["trajectory_ids"] = ids
        m["numerator"], m["denominator"] = m["numerator"][:1]*len(ids), m["denominator"][:1]*len(ids)
    return rec


def test_decide_runs_on_the_smoke_layout_with_scene_populations(tmp_path):
    keys = SMOKE.scenes("vibration")
    curve = {.125: .5, .25: .3, .5: .2, 1.: .2}
    for f, v in curve.items():
        counts = lc.curve_counts("vibration", f, SMOKE)
        d = tmp_path/f"f{f}"
        d.mkdir()
        (d/"lc_eval.json").write_text(json.dumps(_record("vibration", counts, {k: v for k in keys}, _pops())))
    runs = lc.load_runs(tmp_path, SMOKE)
    assert runs[0].populations["oscillator_net/dumbbell"] == tuple(_pops()["oscillator_net/dumbbell"])
    assert len(runs[0].populations["oscillator_net/dumbbell"]) == 10
    assert runs[0].populations["pendulum"] == tuple(range(1600, 1610))
    dec = lc.decide(runs, "vibration", SMOKE)
    assert dec["next_runs"][0]["role"] == "confirm"
    assert set(dec["final_counts"]) == set(keys) and dec["final_counts"]["pendulum"] == 8


def test_population_and_run_config_rules_are_enforced(tmp_path):
    keys = SMOKE.scenes("vibration")
    counts = lc.curve_counts("vibration", 1., SMOKE)
    good = _record("vibration", counts, {k: .2 for k in keys}, _pops())
    dumb, tri = _pops()["oscillator_net/dumbbell"], _pops()["oscillator_net/triangle"]
    cases = {}
    bad = json.loads(json.dumps(good)); del bad["validation_ids"]["oscillator_net/dumbbell"]; cases["missing"] = bad  # noqa: E702
    bad = json.loads(json.dumps(good)); bad["validation_ids"]["pendulum"] = [1600]; cases["one-scene"] = bad  # noqa: E702
    cases["shared id"] = _with_pop(json.loads(json.dumps(good)), "oscillator_net/triangle", sorted(tri[:9]+[dumb[0]]))
    cases["short"] = _with_pop(json.loads(json.dumps(good)), "oscillator_net/dumbbell", dumb[:9])
    cases["test id"] = _with_pop(json.loads(json.dumps(good)), "oscillator_net/dumbbell", sorted(dumb[:9]+[1900]))
    bad = json.loads(json.dumps(good))
    bad["scenes"]["oscillator_net/dumbbell"]["D_pos_T8"]["trajectory_ids"] = sorted(dumb[:9]+[tri[0]]); cases["metric ids"] = bad  # noqa: E702
    for field, value in (("scale", "3m"), ("updates", 20000), ("arm", None), ("smoke_eval_count", None)):
        bad = json.loads(json.dumps(good)); bad[field] = value; cases[f"config {field}"] = bad  # noqa: E702
    for name, rec in cases.items():
        p = tmp_path/f"{name}.json"
        p.write_text(json.dumps(rec))
        with pytest.raises(ValueError):
            lc.load_run(p, SMOKE)
    p = tmp_path/"ok.json"
    p.write_text(json.dumps(good))
    lc.load_run(p, SMOKE)


def test_layout_blocks_and_run_config():
    assert LAYOUT.run_config == dict(arm="lf_full", scale="3m", updates=20000)     # task sheet section 4
    assert LAYOUT.mixed_blocks() == (range(1600, 1800), range(200000, 210000)) == SMOKE.mixed_blocks()
    kw = dict(base_train=1600, validation=range(1600, 1800), test=range(1800, 2000), extension_start=100000,
              systems={"x": ("a",)})
    for bad in ((range(1700, 1800),), (range(1600, 1800), range(1700, 1900)), ()):
        with pytest.raises(ValueError):
            lc.Layout(**kw, mixed_validation=bad)
    with pytest.raises(ValueError):
        lc.Layout(**kw, run_config={"arm": "lf_full"})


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
        rec = _record("vibration", lc.curve_counts("vibration", f, SMOKE), {k: .2 for k in keys}, _pops())
        if f == .5:
            dumb = _pops()["oscillator_net/dumbbell"]
            other = TABLE["oscillator_net"]["dumbbell"]["validation"][10]
            rec = _with_pop(rec, "oscillator_net/dumbbell", dumb[:9]+[other])
        d = tmp_path/f"f{f}"
        d.mkdir()
        (d/"lc_eval.json").write_text(json.dumps(rec))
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
    assert tool.main(["make-reference", "--system", "kinematics", "--features-root", str(ref_root), "--out", str(ref),
                      "--validation-ids", "1600-1601"]) == 0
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


def test_check_hashes_never_reads_test_ids(tmp_path, capsys):
    tool = _tool("lc_check_hashes")
    root = tmp_path/"r"
    for g in lio.generators(LAYOUT.scenes("kinematics")):
        folder = fill(root, g, 5)
        write_traj(folder, 1800, g)                                         # a test trajectory exists on disk
    ref = tmp_path/"ref.json"
    base = ["make-reference", "--system", "kinematics", "--features-root", str(root), "--out", str(ref)]
    assert tool.main(base+["--train-ids", "1800"]) == 2
    assert tool.main(base+["--train-ids", "0-4", "--validation-ids", "1799-1800"]) == 2
    assert tool.main(base+["--train-ids", "1600"]) == 2                    # a validation id is not a training id
    assert not ref.exists()
    assert tool.main(base) == 0
    rec = json.loads(ref.read_text())
    for entry in rec["datasets"].values():
        entry["trajectories"]["1800"] = entry["trajectories"]["0"]
    ref.write_text(json.dumps(rec))
    assert tool.main(["check", "--system", "kinematics", "--features-root", str(root), "--reference", str(ref)]) == 2
    assert "test id" in capsys.readouterr().err


def test_fingerprint_fields():
    m = dict(frames=[{"image_sha256": "a"}], states_sha256="s", controls={"u": [1]}, tubelet={"first_prev": {"image_sha256": "p"}})
    fp = lio.trajectory_fingerprint(m)
    assert set(fp) == {"frames", "states_sha256", "controls_sha256", "first_prev"}
    for field, value in (("states_sha256", "t"), ("controls", {"u": [2]})):
        assert lio.compare_fingerprints(fp, lio.trajectory_fingerprint({**m, field: value}))
    with pytest.raises(ValueError):
        lio.trajectory_fingerprint({**m, "frames": []})


# ---------------------------------------------------------------- lc_generate_encode ----
def encoded_by(generator, n, m):
    """What encode_v7 --train-count n --eval-count m --splits train,validation encodes (P2 finalize inventory rule):
    the generator-order prefix train_ids(n) and the validation lists (first m per scene for a multi-scene generator)."""
    if generator not in TABLE:
        return list(textbook.train_ids(n))+list(range(1600, 1600+m))
    return list(textbook.train_ids(n))+[t for sc in TABLE[generator].values() for t in sc["validation"][:m]]


def _fake_encode(calls):
    def fake_run(cmd, log):
        calls.append(cmd)
        if cmd[2] == "encode":
            n = int(cmd[cmd.index("--train-count")+1])
            m = int(cmd[cmd.index("--eval-count")+1])
            out = Path(cmd[cmd.index("--output")+1])
            assert cmd[cmd.index("--splits")+1] == "train,validation"
            generator = cmd[cmd.index("--system")+1]
            for tid in encoded_by(generator, n, m):
                if not lio.is_complete(out, tid):
                    write_traj(out, tid, generator)
        return 0.
    return fake_run


def test_generate_encode_encodes_every_scene_from_the_registered_table(tmp_path, monkeypatch):
    tool = _tool("lc_generate_encode")
    calls = []
    monkeypatch.setattr(tool, "run", _fake_encode(calls))
    rc = tool.main(["--system", "collisions", "--features-root", str(tmp_path), "--max-count", "300", "--fake-encoder"])
    assert rc == 0
    rec = json.loads((tmp_path/"lc_encode_collisions.json").read_text())
    m3 = rec["generators"]["unequal_collisions"]
    n3 = datasets.train_prefix_length("unequal_collisions", {s: 300 for s in TABLE["unequal_collisions"]})
    assert m3["train_count"] == n3 > 4*300 and m3["eval_count"] == 200 and m3["labels_checked"] == 4*(300+200)
    assert m3["inventory"]["ids_sha256"] == lio.ids_sha256(textbook.train_ids(n3))
    for key, row in m3["keys"].items():
        assert row["count"] == 300 and len(row["validation_ids"]) == 200
        assert row["ids_sha256"] == lio.ids_sha256(TABLE["unequal_collisions"][key.split("/")[1]]["train"][:300])
    assert rec["generators"]["bouncing_balls"]["train_count"] == 300
    enc = [c for c in calls if c[2] == "encode"]
    assert len(enc) == 2 and all("--fake-encoder" in c for c in enc)
    assert sum(c[2] == "finalize" for c in calls) == 2
    # smoke layout: 10 validation ids per scene
    calls.clear()
    rc = tool.main(["--system", "collisions", "--features-root", str(tmp_path/"s"), "--max-count", "16", "--fake-encoder",
                    "--layout", str(ROOT/"configs"/"learning_curve"/"lc_smoke_layout.json")])
    assert rc == 0 and all(c[c.index("--eval-count")+1] == "10" for c in calls)


def test_generate_encode_refuses_counts_the_table_cannot_serve_and_wrong_labels(tmp_path, monkeypatch):
    tool = _tool("lc_generate_encode")
    calls = []
    monkeypatch.setattr(tool, "run", _fake_encode(calls))
    assert tool.main(["--system", "collisions", "--features-root", str(tmp_path), "--fake-encoder",
                      "--counts", "unequal_collisions/two_disc=3200"]) == 2
    assert not calls

    def mislabel(cmd, log):
        _fake_encode(calls)(cmd, log)
        out = Path(cmd[cmd.index("--output")+1])
        if cmd[2] == "encode" and "unequal_collisions" in cmd:
            write_traj(out, TABLE["unequal_collisions"]["two_disc"]["train"][0], "unequal_collisions", label="wall_return")
        return 0.
    monkeypatch.setattr(tool, "run", mislabel)
    assert tool.main(["--system", "collisions", "--features-root", str(tmp_path/"m"), "--max-count", "20",
                      "--fake-encoder"]) == 2


def test_generate_encode_never_offers_the_test_split():
    tool = _tool("lc_generate_encode")
    with pytest.raises(SystemExit):
        tool.main(["--system", "kinematics", "--features-root", "/tmp/x", "--splits", "train,validation,test", "--fake-encoder"])


# ---------------------------------------------------------------- lc_train_eval ----
def test_train_eval_refuses_invalid_runs_before_training(tmp_path):
    tool = _tool("lc_train_eval")
    base = ["--system", "kinematics", "--features-root", str(tmp_path), "--out", str(tmp_path/"o")]
    full = "tilt_single_puck=3200,projectile=1600,tilt_many_pucks=1600"
    for extra in (["--train-fraction", "0.5", "--seed", "1703"],             # formal seed
                  ["--train-fraction", "0.3", "--seed", "2703"],             # not a curve fraction
                  ["--train-fraction", "0.5", "--seed", "2704"],             # 2704 only at 100 %
                  ["--scene-train-counts", "tilt_single_puck=1600", "--seed", "2703", "--role", "confirm"],  # not every key
                  ["--scene-train-counts", "tilt_single_puck=1000,projectile=1600,tilt_many_pucks=1600", "--seed", "2703",
                   "--role", "confirm"],                                     # untested size
                  ["--scene-train-counts", full, "--seed", "2703"],          # no role
                  ["--scene-train-counts", full, "--seed", "2703", "--role", "add", "--free-counts"],
                  ["--train-fraction", "0.5", "--seed", "2703", "--role", "add"],
                  ["--train-fraction", "0.5", "--seed", "2703", "--scale", "1m"],      # not the layout's run_config
                  ["--train-fraction", "0.5", "--seed", "2703", "--updates", "500"],
                  ["--scene-train-counts", full, "--seed", "2703", "--role", "add", "--updates", "2000"]):
        with pytest.raises(SystemExit):
            tool.main(base+extra)
    assert not (tmp_path/"o").exists()


def test_train_eval_roles_and_dry_run(tmp_path, capsys):
    tool = _tool("lc_train_eval")
    for g in lio.generators(LAYOUT.scenes("vibration")):
        fill(tmp_path, g, 1600)
    keys = LAYOUT.scenes("vibration")
    args = ["--system", "vibration", "--features-root", str(tmp_path), "--seed", "2703", "--out", str(tmp_path/"o"),
            "--dry-run"]
    counts = ",".join(f"{k}={3200 if k == 'pendulum' else 1600}" for k in keys)
    assert tool.main(args+["--scene-train-counts", counts, "--role", "add"]) == 2   # pendulum at 3200: extension not encoded
    assert "not encoded" in capsys.readouterr().err
    fill(tmp_path, "pendulum", 3200)
    assert tool.main(args+["--scene-train-counts", counts, "--role", "add"]) == 0
    out = capsys.readouterr().out
    assert "--physics-system vibration" in out and "pendulum=3200" in out and "--structure lf" in out
    assert "--scale 3m" in out and "--seed 2703" in out and "--updates 20000" in out and "--no-test-eval" in out
    assert "--space-structure off" in out and "--smoke-eval-count" not in out
    assert tool.main(args+["--train-fraction", "1.0"]) == 0
    capsys.readouterr()
    # the role is what the caller says (lc_decide next_runs), never inferred from the counts (Codex LC2 P2)
    ns = type("A", (), {})()
    ns.train_fraction, ns.system, ns.free_counts = None, "vibration", False
    confirm = ",".join(f"{k}={3200 if k == 'pendulum' else 1600}" for k in keys)    # a partial confirmation
    for role in ("add", "confirm"):
        ns.scene_train_counts, ns.role = confirm, role
        assert tool.counts_and_role(ns, LAYOUT)[1] == role
    ns.scene_train_counts, ns.role, ns.free_counts = ",".join(f"{k}=5" for k in keys), None, True
    assert tool.counts_and_role(ns, LAYOUT) == ({k: 5 for k in keys}, "free")
    # a free run may change the configuration; its record is lc_eval_free.json
    assert tool.main(args+["--scene-train-counts", ",".join(f"{k}=5" for k in keys), "--free-counts", "--scale", "1m",
                           "--updates", "500"]) == 0
    assert "--scale 1m" in capsys.readouterr().out


def test_train_eval_smoke_layout_passes_the_smoke_tier(tmp_path, capsys):
    tool = _tool("lc_train_eval")
    for g in lio.generators(SMOKE.scenes("vibration")):
        fill(tmp_path, g, 16, n_validation=10)
    rc = tool.main(["--system", "vibration", "--features-root", str(tmp_path), "--seed", "2703", "--out",
                    str(tmp_path/"o"), "--dry-run", "--train-fraction", "1.0",
                    "--layout", str(ROOT/"configs"/"learning_curve"/"lc_smoke_layout.json")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--scale 1m" in out and "--updates 500" in out and "--smoke-eval-count 10" in out
    assert '"validation": 10' in out


def _rescore(tool, tmp_path, monkeypatch, *, identity_change=None, job=None):
    for g in lio.generators(SMOKE.scenes("vibration")):
        fill(tmp_path/"f", g, 16, n_validation=10)
    smoke = str(ROOT/"configs"/"learning_curve"/"lc_smoke_layout.json")
    args = ["--system", "vibration", "--features-root", str(tmp_path/"f"), "--seed", "2703", "--train-fraction", "1.0",
            "--layout", smoke]
    prev = tmp_path/"prev"
    (prev/"train").mkdir(parents=True)
    layout = lc.load_layout(smoke)
    counts = lc.curve_counts("vibration", 1.0, layout)
    train = {}
    for g, keys in lio.generators(layout.scenes("vibration")).items():
        train.update(lio.resolve_train_ids(g, {k: counts[k] for k in keys}))
    subset = dict(scenes={k: dict(ids_sha256=lio.ids_sha256(v)) for k, v in train.items()})
    ns = type("A", (), dict(system="vibration", seed=2703))()
    ident = tool.run_identity(ns, "curve", counts, layout.run_config, subset, layout)
    ident.update(identity_change or {})
    (prev/"lc_run.json").write_text(json.dumps(ident))
    if job is not False:     # LC2-fix4 (Codex LC2-fix3 P2 #3): the real run.py layout, <out>/train/run/job/job.json
        (prev/"train"/"run"/"job").mkdir(parents=True)
        (prev/"train"/"run"/"job"/"job.json").write_text(json.dumps(job if job is not None else dict(
            seed=2703, updates=500, no_test_eval=True)))
    seen = []

    def run_scoring(spec_path, log_path):        # the scoring process (its real run: test_lc2_fix4_scoring_process_*)
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        seen.append(spec)

        def m(pop):
            return dict(trajectory_ids=pop, numerator=[.1]*len(pop), denominator=[1.]*len(pop))
        res = dict(scenes={k: {"D_pos_T8": m(v), "D_pos_T16": m(v)} for k, v in spec["validation"].items()},
                   examples={k: None for k in spec["keys"]}, scoring={k: {} for k in spec["keys"]},
                   checkpoint={"checkpoint": spec["training_run"]}, environment={})
        Path(spec["result"]).write_text(json.dumps(res), encoding="utf-8")
        return 0
    monkeypatch.setattr(tool, "run_scoring", run_scoring)
    rc = tool.main(args+["--out", str(tmp_path/"o"), "--training-run", str(prev)])
    if rc == 0:
        assert len(seen) == 1 and seen[0]["training_run"] == str((prev/"train").resolve())
        assert seen[0]["keys"] == list(SMOKE.scenes("vibration")) and seen[0]["device"] == "cuda:0"
    return rc


def test_rescore_needs_the_same_run_identity(tmp_path, monkeypatch):
    tool = _tool("lc_train_eval")
    assert _rescore(tool, tmp_path, monkeypatch) == 0
    rec = lc.load_run(tmp_path/"o"/"lc_eval.json", SMOKE)
    assert rec.role == "curve" and json.loads((tmp_path/"o"/"lc_eval.json").read_text())["smoke_eval_count"] == 10
    for i, (change, job) in enumerate(((dict(seed=1703), None), (dict(scale="3m"), None), (dict(updates=20000), None),
                                       ({"scene_train_counts": {}}, None), (dict(role="confirm"), None),
                                       (None, dict(seed=1703, updates=500, no_test_eval=True)),
                                       (None, dict(seed=2703, updates=500)), (None, dict(no_test_eval=True)),
                                       (None, dict(seed=2703, no_test_eval=True)), (None, False))):
        sub = tmp_path/f"c{i}"
        assert _rescore(tool, sub, monkeypatch, identity_change=change, job=job) == 2
        assert not (sub/"o").exists()


def test_arm_flags_pin_every_method_switch():
    tool = _tool("lc_train_eval")
    flags = tool.arm_flags("lf_full", "3m")
    names = [f for f in flags if f.startswith("--")]
    assert len(names) == len(set(names))
    assert flags[flags.index("--structure")+1] == "lf" and flags[flags.index("--scale")+1] == "3m"
    assert flags[flags.index("--scene-context")+1] == "32"
    assert flags[flags.index("--space-structure")+1] == "off"      # Jerry 2026-12-20 01:27 UTC: inv-nyq only as ablation
    with pytest.raises(ValueError):
        tool.arm_flags("tf", "3m")


# ---------------------------------------------------------------- lc_train_eval scoring (E2/E3 replaced by fakes) ----
class _Table:
    COLS = ("trajectory_id", "code", "group", "n_bodies", "start", "horizon", "y_start", "y_end", "den_qa1", "den_qa2",
            "keep_qa1", "keep_qa2")

    def __init__(self, **cols):
        for k in self.COLS:
            setattr(self, k, np.asarray(cols[k]))

    def select(self, m):
        return _Table(**{k: getattr(self, k)[np.asarray(m)] for k in self.COLS})

    def rows(self, quantity, horizon):
        return (self.horizon == horizon) & (self.keep_qa1 if quantity == "QA1" else self.keep_qa2)

    def sha256(self):
        return "t"


def _fake_e2_e3(monkeypatch, *, qa2=True, hole=False):
    import sys
    import types
    pop = [1600, 1601, 1602]
    rows = []
    for t in pop:
        for T in (8, 16):
            for s in (32, 38):
                rows.append((t, T, s))
    n = len(rows)
    tid = np.array([r[0] for r in rows]); hor = np.array([r[1] for r in rows]); st = np.array([r[2] for r in rows])
    keep1 = ~((tid == 1602) & (st == 38))                      # one QA1 window filtered out
    keep2 = (tid == 1600) if qa2 else np.zeros(n, bool)       # QA2 only on trajectory 1600
    table = _Table(trajectory_id=tid, code=np.array(["K2"]*n), group=np.array(["K2/n1"]*n), n_bodies=np.ones(n, int),
                   start=st, horizon=hor, y_start=np.zeros((n, 1, 2)), y_end=np.ones((n, 1, 2)),
                   den_qa1=np.full(n, 2.), den_qa2=np.full(n, 4.), keep_qa1=keep1, keep_qa2=keep2)
    err1 = np.where(hor == 8, 1., 3.)+(tid-1600)*.1
    if hole:
        err1 = err1.copy(); err1[0] = np.nan
    mods = {}
    import po_jepa.physics_exam_v2  # noqa: F401  (the parent package; its attributes are patched too)

    def mod(name, **attrs):
        m = types.ModuleType(name); m.__dict__.update(attrs); mods[name] = m
        monkeypatch.setitem(sys.modules, name, m)
        # LC2-fix4: with E2/E3 merged the real submodules may already be attributes of the parent package, which
        # `from package import name` prefers over sys.modules
        parent, _, child = name.rpartition(".")
        monkeypatch.setattr(sys.modules[parent], child, m, raising=False)
        return m
    reader = types.SimpleNamespace(sigma_px=.5, record={"r": 1})
    mod("po_jepa.physics_exam_v2.e2", __path__=[])
    mod("po_jepa.physics_exam_v2.e2.scenes", code_of=lambda g, s: "K2",
        generator=lambda g: types.SimpleNamespace(traj=lambda t: types.SimpleNamespace(u=np.zeros((64, 2)), group="K2/n1")))
    mod("po_jepa.physics_exam_v2.e2.bank", build=lambda g, grp: "bank")
    seen = {}
    mod("po_jepa.physics_exam_v2.e2.windows", build=lambda *a, **k: seen.setdefault("build", (a, k)) and table,
        apply_filter=lambda t, sig: seen.setdefault("sigma", sig), counts=lambda t: {"rows": len(t.trajectory_id)})

    def per_trajectory(values, wt, ids, mask):
        out = np.zeros(len(ids)); pos = {int(t): i for i, t in enumerate(ids)}
        for v, t, m in zip(values, wt, mask):
            if m:
                out[pos[int(t)]] += v
        return out
    mod("po_jepa.physics_exam_v2.e2.errors", per_trajectory=per_trajectory)
    sheet = types.SimpleNamespace(y_r1=np.full((n, 1, 2), 7.), key_index=lambda: {("K2", int(a), int(b), int(c)): i
                                  for i, (a, b, c) in enumerate(zip(tid, st, hor))})
    mod("po_jepa.physics_exam_v2.answers", answer_table=lambda *a, **k: sheet, concat=lambda s: s[0])
    mod("po_jepa.physics_exam_v2.scoring",
        window_errors=lambda t, sh, q: err1 if q == "QA1" else np.where(hor == 8, 2., 1.))
    return pop, table, reader, seen


def test_score_key_assembles_lc_eval_metrics(monkeypatch, tmp_path):
    tool = _tool("lc_train_eval")
    tool.lio.dataset_string = fake_dataset
    pop, table, reader, seen = _fake_e2_e3(monkeypatch)
    monkeypatch.setattr(tool, "fit_readers", lambda folder, gen, population: {"K2/n1": reader})
    args = type("A", (), dict(features_root=tmp_path, batch=4))()
    metrics, example, extra = tool.score_key(args, "projectile", pop, None, {})
    assert set(metrics) == {"D_pos_T8", "D_pos_T16", "D_resp_T8", "D_resp_T16"}
    m = metrics["D_pos_T8"]
    assert m["trajectory_ids"] == pop
    assert m["numerator"] == pytest.approx([2., 2.2, 1.2])        # 1602 lost its s=38 window to the filter
    assert m["denominator"] == pytest.approx([4., 4., 2.])
    assert metrics["D_pos_T16"]["numerator"] == pytest.approx([6., 6.2, 3.2])
    assert metrics["D_resp_T8"]["trajectory_ids"] == pop                # whole population, 0 / 0 without QA2 windows
    assert metrics["D_resp_T8"]["denominator"] == [8., 0., 0.] and metrics["D_resp_T8"]["numerator"] == [4., 0., 0.]
    assert seen["sigma"] == {"K2": .5} and seen["build"][1]["codes"] == {"K2"} and seen["build"][1]["horizons"] == (8, 16)
    assert example["horizon"] == 8 and example["y_pred"] == [[7., 7.]]


def test_score_key_drops_resp_without_qa2_windows_and_refuses_holes(monkeypatch, tmp_path):
    tool = _tool("lc_train_eval")
    tool.lio.dataset_string = fake_dataset
    pop, table, reader, _ = _fake_e2_e3(monkeypatch, qa2=False)
    monkeypatch.setattr(tool, "fit_readers", lambda folder, gen, population: {"K2/n1": reader})
    args = type("A", (), dict(features_root=tmp_path, batch=4))()
    metrics, _, _ = tool.score_key(args, "projectile", pop, None, {})
    assert set(metrics) == {"D_pos_T8", "D_pos_T16"}
    pop, table, reader, _ = _fake_e2_e3(monkeypatch, hole=True)
    with pytest.raises(ValueError, match="unanswered"):
        tool.score_key(args, "projectile", pop, None, {})


# ---------------------------------------------------------------- LC2-fix3: Codex LC2-fix2 findings ----
def _encode_args(**kw):
    import argparse
    return argparse.Namespace(**{**dict(splits="train,validation", device="cpu", shard="0/1", batch=33, fake_encoder=True,
                                        upstream_root=None, checkpoint=None), **kw})


def _union(part):
    return set().union(*map(set, part.values()))


@pytest.mark.parametrize("layout", [LAYOUT, SMOKE], ids=["full", "smoke"])
def test_lc2_fix2_f1_encode_commands_parse_in_the_real_encode_v7_and_select_the_lc_population(monkeypatch, tmp_path,
                                                                                              layout):
    """Codex LC2-fix2 P2 #1: the argv lc_generate_encode builds must parse in the real tools/encode_v7.py (encode and
    finalize), with --train-count = the P2 generator-order prefix, and P2's encode spec must hold exactly LC's ids."""
    from po_jepa import stage1_systems
    tool, enc = _tool("lc_generate_encode"), _tool("encode_v7")
    m = len(layout.validation)
    for generator, keys in lio.generators(layout.scenes("collisions")).items():
        counts = {k: 16 if layout is SMOKE else 300 for k in keys}
        n = lio.encode_train_count(generator, counts)
        train, validation = lio.resolve_train_ids(generator, counts), lio.resolve_validation_ids(generator, keys, layout)
        dataset = stage1_systems.dataset_of(generator, prand="train")       # the real registered dataset string
        for mode in ("encode", "finalize"):
            cmd = tool.encode_command(_encode_args(), dataset, tmp_path/"f", n, m, mode)
            monkeypatch.setattr("sys.argv", ["encode_v7.py", *cmd[2:]])
            a = enc._parse()                                     # LC2-fix2: SystemExit(2) "unrecognized arguments"
            assert (a.mode, a.train_count, a.eval_count, a.splits) == (mode, n, m, "train,validation")
        # the spec encode_v7.main builds (P2: PO_JEPA_SMOKE_EVAL_COUNT=m at import, then apply_encode_prefix(n))
        spec = datasets.parse(dataset)
        if generator in textbook.MULTI_SCENE:
            old = datasets._set_for_tests(datasets._startup_spec(spec, {}, m))
            try:
                spec = datasets.apply_encode_prefix(n)
            finally:
                datasets._set_for_tests(old)
            assert n > max(counts.values())                      # a prefix length, not a per-scene count
            assert not _union(train) <= set(textbook.train_ids(n-1))    # the shortest such prefix
        else:
            spec = datasets._startup_spec(spec, {generator: n}, m)
        assert set(spec.split_range("train")) == set(textbook.train_ids(n)) >= _union(train)
        assert set(spec.split_range("validation")) == _union(validation)


def _p2_cache(root, spec, ids):
    from po_jepa.runtime import cache
    root.mkdir(parents=True)
    report = dict(mode="encode_v7", status="passed", system=spec.system, dataset_count=spec.count, variant=spec.variant,
                  records=[dict(trajectory_id=t, manifest_sha256=f"{t:064d}") for t in sorted(ids)],
                  splits_encoded=["train", "validation"])
    (root/"report.json").write_text(json.dumps(report))
    (root/"COMPLETE.json").write_text(json.dumps(dict(report_sha256=cache.file_sha(root/"report.json"))))


@pytest.mark.parametrize("generator", ["oscillator_net", "unequal_collisions"])
def test_lc2_fix2_f2_lc_inventory_feeds_the_real_p2_cache_check(tmp_path, generator):
    """Codex LC2-fix2 P2 #2: LC's encoded inventory (prefix train_ids(N)) passes P2's real training-side cache check
    (runtime.data._v7_cache_metadata), which keys the run by exactly LC's per-scene ids; a sparse per-scene cache (the
    review case) is refused by LC's post-finalize check, and a missing id names the --train-count LC passes."""
    from po_jepa import stage1_systems
    from po_jepa.runtime import data
    train_eval = _tool("lc_train_eval")
    dataset = stage1_systems.dataset_of(generator, prand="train")
    spec = datasets.parse(dataset)
    keys = [f"{generator}/{s}" for s in TABLE[generator]]
    counts = {k: 1600 for k in keys}
    train, validation = lio.resolve_train_ids(generator, counts), lio.resolve_validation_ids(generator, keys, LAYOUT)
    n = lio.encode_train_count(generator, counts)
    inventory = set(lio.train_inventory(generator, counts))
    assert inventory > _union(train)                           # holes exist: the sparse cache of the review
    train_eval.check_p2_subset(dataset, counts, train)         # LC subset == the subset P2's run.py trains on
    with pytest.raises(ValueError, match="differ from P2"):
        train_eval.check_p2_subset(dataset, counts, {**train, keys[0]: train[keys[0]][:-1]})
    old = datasets._set_for_tests(datasets._startup_spec(spec, counts, None))
    try:
        _p2_cache(tmp_path/"inv", spec, inventory | _union(validation))
        got = data._v7_cache_metadata(tmp_path/"inv", splits=("train", "validation"))["manifest_sha256_by_id"]
        assert set(got) == _union(train) | _union(validation)
        short = inventory - {train[keys[-1]][-1]}
        _p2_cache(tmp_path/"short", spec, short | _union(validation))
        with pytest.raises(ValueError, match=f"encode_v7 --train-count {n} "):
            data._v7_cache_metadata(tmp_path/"short", splits=("train", "validation"))
    finally:
        datasets._set_for_tests(old)
    # LC's producer check: a cache holding only the per-scene ids (small counts: few files) is not the P2 inventory
    tool = _tool("lc_generate_encode")
    small = {k: 40 for k in keys}
    tr, folder = lio.resolve_train_ids(generator, small), tmp_path/"sparse"
    for tid in _union(tr):
        write_traj(folder, tid, generator)
    missing = tool.missing_after_encode(folder, lio.train_inventory(generator, small), {})
    assert missing and not set(missing) & _union(tr)
    for tid in missing:
        write_traj(folder, tid, generator)
    assert tool.missing_after_encode(folder, lio.train_inventory(generator, small), {}) == []


def test_make_multi_scene_ids_main_writes_a_p2_table_with_its_prefix_length(tmp_path, monkeypatch):
    """make_multi_scene_ids re-reads its output with P2's datasets.scene_table and records P2's train_prefix_length;
    a larger --train-quota nests the training lists and keeps validation / test."""
    import contextlib
    tool = _tool("make_multi_scene_ids")
    monkeypatch.setattr(tool, "_label", lambda a: scene_of(*a))

    class Serial(contextlib.nullcontext):
        def map(self, fn, items):
            return map(fn, items)
    monkeypatch.setattr(tool, "ProcessPoolExecutor", lambda workers: Serial())
    tables = {}
    for quota in (1600, 3200):
        out = tmp_path/f"t{quota}.json"
        assert tool.main(["--out", str(out), "--train-quota", str(quota)]) == 0
        tables[quota] = json.loads(out.read_text())
        meta = json.loads((tmp_path/f"t{quota}.meta.json").read_text())
        _use_table(monkeypatch, tmp_path/f"check{quota}.json", tables[quota])
        assert meta["train_prefix_length"] == {g: datasets.train_prefix_length(g) for g in textbook.MULTI_SCENE}
    assert tables[1600] == TABLE
    for g, scenes in tables[3200].items():
        for s, row in scenes.items():
            assert row["train"][:1600] == TABLE[g][s]["train"] and len(row["train"]) == 3200
            assert (row["validation"], row["test"]) == (TABLE[g][s]["validation"], TABLE[g][s]["test"])

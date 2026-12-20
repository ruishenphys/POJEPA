"""P2 (Stage 1 readiness, training side): physics-system mixtures, per-scene training counts, the smoke tier, the
v1.4 registered context and the 32-tick prediction entry point (src/po_jepa/stage1_systems.py,
src/po_jepa/runtime/context_predict.py)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from po_jepa import datasets, scene_context as sc, stage1_systems as s1
from po_jepa.physlaw import textbook
from po_jepa.runtime import context_predict, evaluation, long_cache
from po_jepa.geometry import regular_grid

from test_ctx32_registered_context import active, ctx32  # noqa: F401  (fixtures)
from test_cnorm_switches import tree  # noqa: F401  (fixture)
from test_ctx_scene_context import make_ctx, paint_scene

ROOT = Path(__file__).resolve().parents[1]


# ---------- 1. the physics systems ----------

def test_system_table_covers_the_five_units_and_v14_strings():
    assert s1.UNITS == ("kinematics", "newton", "collisions", "rotation", "vibration")
    seen = []
    for unit in s1.UNITS:
        mix = s1.mixture(unit)
        assert mix.name == unit and mix.components[0].tag == datasets.parse(s1.SYSTEM_SCENES[unit][0]).tag
        for spec in mix.components:
            assert spec.count == 2000 and datasets.v14_registered(spec) and datasets.registered_context(spec)
            assert spec.knobs.horizon == 64 and spec.knobs.encoder == "vjepa21" and spec.knobs.tubelet == "pair"
            assert s1.system_of(spec.system) == unit
            seen.append(spec.system)
    assert len(seen) == len(set(seen)) == 14
    assert "double_well" not in seen and s1.ADDITIONAL_UNITS == ("double_well",)
    dw = datasets.parse(s1.dataset_of("double_well"))
    assert datasets.v14_registered(dw) and dw.knobs.tubelet != "pair"
    with pytest.raises(ValueError):
        s1.mixture("double_well")


def test_law_knobs_accept_only_known_encoders():
    datasets.parse("projectile~encoder=vjepa21,horizon=64,prand=train,spec=4,tubelet=pair:2000")
    with pytest.raises(ValueError):
        datasets.parse("projectile~encoder=nonsense,horizon=64,prand=train,spec=4,tubelet=pair:2000")


# ---------- 2. per-scene training counts ----------

PENDULUM = datasets.parse(s1.dataset_of("pendulum"))


def test_train_override_moves_only_the_training_split():
    from dataclasses import replace
    ids = textbook.train_ids(1700)
    spec = replace(PENDULUM, train_override=ids)
    assert spec.tag == PENDULUM.tag and spec == spec and spec != PENDULUM
    assert spec.train == 1700 and list(spec.split_range("train")) == list(ids)
    assert ids[:1600] == tuple(range(1600)) and ids[1600:] == tuple(range(100000, 100100))
    assert list(spec.split_range("validation")) == list(PENDULUM.split_range("validation")) == list(range(1600, 1800))
    assert list(spec.split_range("test")) == list(range(1800, 2000))
    assert spec.split_for(100050) == "train" and spec.split_for(1610) == "validation" and spec.split_for(1999) == "test"
    assert spec.train_id(1650) == 100050
    small = replace(PENDULUM, train_override=textbook.train_ids(50))
    assert small.train == 50 and list(small.split_range("train")) == list(range(50))
    for call in (small.check_id, small.split_for):
        with pytest.raises(ValueError, match="not a training id"):
            call(60)
    for bad in ((5, 3), (1610,), (2000,), (1800,)):
        with pytest.raises(ValueError):
            replace(PENDULUM, train_override=bad)
    with pytest.raises(ValueError):                         # not a v1.4 registered dataset
        replace(datasets.parse("double_well:2000"), train_override=(0, 1))


def test_smoke_eval_count_takes_the_first_ids():
    from dataclasses import replace
    spec = replace(PENDULUM, eval_count=10)
    assert spec.tag == PENDULUM.tag and spec.validation == spec.test == 10
    assert list(spec.split_range("validation")) == list(range(1600, 1610))
    assert list(spec.split_range("test")) == list(range(1800, 1810))
    for bad in (0, 201):
        with pytest.raises(ValueError):
            replace(PENDULUM, eval_count=bad)


def test_parse_train_counts():
    assert datasets.parse_train_counts(None) == {}
    counts = datasets.parse_train_counts("pendulum=400,unequal_collisions/two_disc=100")
    assert counts == {"pendulum": 400, "unequal_collisions/two_disc": 100}
    assert datasets.parse_train_counts(datasets.format_train_counts(counts)) == counts
    for bad in ("pendulum", "pendulum=0", "pendulum=x", "pendulum=1,pendulum=2"):
        with pytest.raises(ValueError):
            datasets.parse_train_counts(bad)


def _label(scenes):
    return lambda t: scenes[(t*7+t//5) % len(scenes)]


def fake_table():
    """A small stand-in for configs/splits/multi_scene_ids.json: every catalog scene of both multi-scene generators gets the
    1600 / 200 / 200 ids textbook.scene_ids picks under a fake labelling (cached; the real table is generated elsewhere)."""
    if not _FAKE:
        for gen in textbook.MULTI_SCENE:
            scenes = sorted(s.scene for s in textbook.SCENES if s.generator == gen and s.scene is not None)
            _FAKE[gen] = {s: {split: list(textbook.scene_ids(gen, s, split, label_of=_label(scenes)))
                              for split in ("train", "validation", "test")} for s in scenes}
    return _FAKE


_FAKE = {}


@pytest.fixture
def table(tmp_path, monkeypatch):
    path = tmp_path/"multi_scene_ids.json"
    path.write_text(json.dumps(fake_table()))
    monkeypatch.setenv(datasets.SCENE_TABLE_ENV, str(path))
    return path


def test_the_committed_split_table_has_1600_200_200_disjoint_sorted_ids_per_scene(monkeypatch):
    """configs/splits/multi_scene_ids.json (tools/make_multi_scene_ids.py, seg/LC2-learning-curve-scripts 24138d1): every
    catalog scene of both multi-scene generators has 1600 / 200 / 200 sorted distinct ids from its split block, no id is in
    two scenes or two splits of a generator, and the checked reader returns the same table."""
    monkeypatch.delenv(datasets.SCENE_TABLE_ENV, raising=False)
    raw = json.loads(datasets.SCENE_TABLE.read_text(encoding="utf-8"))
    assert set(raw) == set(textbook.MULTI_SCENE)
    for gen, scenes in raw.items():
        assert set(scenes) == {s.scene for s in textbook.SCENES if s.generator == gen and s.scene is not None}
        owner = {}
        for scene, splits in scenes.items():
            assert set(splits) == {"train", "validation", "test"}
            for split, n in (("train", 1600), ("validation", 200), ("test", 200)):
                ids = splits[split]
                assert len(ids) == n and ids == sorted(set(ids)) and all(type(t) is int for t in ids), (gen, scene, split)
                assert all(textbook.split_of(t) == split for t in ids), (gen, scene, split)
                clash = [t for t in ids if t in owner]
                assert not clash, (gen, scene, split, clash[:5], [owner[t] for t in clash[:5]])
                owner.update((t, (scene, split)) for t in ids)
        assert len(owner) == 2000*len(scenes)
    table = datasets.scene_table()
    assert {g: {s: {k: list(v) for k, v in row.items()} for s, row in sc_.items()} for g, sc_ in table.items()} == raw


def test_per_scene_counts_come_from_the_split_table(table):
    spec = datasets.parse(s1.dataset_of("unequal_collisions"))
    raw = fake_table()[spec.system]
    scenes = sorted(raw)
    assert len(scenes) == 4 and datasets.multi_scene(spec) and not datasets.multi_scene(PENDULUM)
    wanted = {f"{spec.system}/{s}": 3 for s in scenes}
    picked = datasets.resolve_train_ids(spec, wanted)
    assert list(picked) == sorted(picked) and len(picked) == 12
    for s in scenes:                                         # the first 3 training ids of each scene's list
        assert [t for t in picked if t in raw[s]["train"]] == raw[s]["train"][:3]
    train, val, test = datasets.multi_scene_ids(spec, {}, 5)
    assert len(train) == 6400 and train == tuple(sorted(t for s in scenes for t in raw[s]["train"]))
    assert len(val) == len(test) == 20 and val == tuple(sorted(t for s in scenes for t in raw[s]["validation"][:5]))
    assert test == tuple(sorted(t for s in scenes for t in raw[s]["test"][:5]))
    full = datasets.multi_scene_ids(spec, {})
    assert len(full[1]) == len(full[2]) == 800 and max(full[1]) >= 200000 and max(full[2]) >= 210000
    with pytest.raises(ValueError, match="every training scene"):
        datasets.resolve_train_ids(spec, {f"{spec.system}/{scenes[0]}": 3})
    with pytest.raises(ValueError, match="per-scene counts"):      # a bare generator count of a multi-scene generator
        datasets.resolve_train_ids(spec, {spec.system: 5})
    with pytest.raises(ValueError, match="split table has"):
        datasets.resolve_train_ids(spec, {k: 99999 for k in wanted})
    with pytest.raises(ValueError, match="not a multi-scene"):
        datasets.resolve_train_ids(PENDULUM, {"pendulum/x": 4})
    assert datasets.resolve_train_ids(PENDULUM, {"other": 4}) is None
    assert datasets.resolve_train_ids(PENDULUM, {"pendulum": 4}) == (0, 1, 2, 3)


def test_split_table_is_checked_and_its_absence_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv(datasets.SCENE_TABLE_ENV, str(tmp_path/"absent.json"))
    with pytest.raises(FileNotFoundError, match="multi_scene_ids.json"):
        datasets.scene_table()
    good = fake_table()
    gen = textbook.MULTI_SCENE[0]
    scene = sorted(good[gen])[0]
    for i, broken in enumerate((
            {gen: good[gen]},                                                     # a generator missing
            {**good, gen: {k: v for k, v in good[gen].items() if k != scene}},     # a scene missing
            {**good, gen: {**good[gen], scene: {**good[gen][scene], "test": good[gen][scene]["test"][:-1]}}},  # 199 test ids
            {**good, gen: {**good[gen], scene: {**good[gen][scene], "validation": good[gen][scene]["test"]}}},  # wrong block
            {**good, gen: {**good[gen], scene: {**good[gen][scene], "train": good[gen][sorted(good[gen])[1]]["train"]}}})):
        path = tmp_path/f"bad{i}.json"
        path.write_text(json.dumps(broken))
        monkeypatch.setenv(datasets.SCENE_TABLE_ENV, str(path))
        with pytest.raises(ValueError):
            datasets.scene_table()


def test_eval_override_moves_validation_and_test(table):
    from dataclasses import replace
    spec = datasets.parse(s1.dataset_of("oscillator_net"))
    train, val, test = datasets.multi_scene_ids(spec, {}, 3)
    custom = replace(spec, train_override=train, eval_override=(val, test), eval_count=3)
    assert custom.tag == spec.tag and custom != spec and hash(custom) == hash(spec)
    assert custom.validation == len(val) == 6 and custom.test == len(test) == 6
    assert tuple(custom.split_range("validation")) == val and tuple(custom.split_range("test")) == test
    assert custom.trajectory_ids() == [*train, *val, *test]
    for t in val:
        assert custom.split_for(t) == "validation"
    for t in test:
        assert custom.split_for(t) == "test"
    assert custom.split_for(train[-1]) == "train"
    unused = next(t for t in textbook.split_order("test") if t not in test)
    with pytest.raises(ValueError, match="not a training id"):
        custom.check_id(unused)
    assert datasets.donor_id(test[0], custom) in test
    for bad in ((val,), (test, val), (val, ()), (tuple(reversed(val)), test)):
        with pytest.raises(ValueError):
            replace(spec, eval_override=bad)
    with pytest.raises(ValueError):
        replace(PENDULUM, eval_override=(val, test)) if not datasets.v14_registered(PENDULUM) else \
            replace(datasets.parse("double_well:2000"), eval_override=(val, test))


def _env_run(env, code):
    import subprocess
    import sys
    base = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    base.update(PYTHONPATH=str(ROOT/"src"), **env)
    return subprocess.run([sys.executable, "-B", "-c", code], env=base, capture_output=True, text=True)


def test_environment_applies_counts_and_smoke_to_every_mixture_dataset(table):
    anchor = s1.dataset_of("spring_oscillator")
    code = ("from po_jepa import datasets as d\n"
            "m=d.mixture()\n"
            "print(m.name,*[c.train for c in m.components],*[c.test for c in m.components],d.active()==m.components[0])")
    tab = dict(PO_JEPA_MULTI_SCENE_TABLE=str(table))
    r = _env_run(dict(tab, PO_JEPA_MIXTURE="vibration", PO_JEPA_DATASET=anchor,
                      PO_JEPA_SCENE_TRAIN_COUNTS="pendulum=1700,spring_oscillator=100", PO_JEPA_SMOKE_EVAL_COUNT="5"), code)
    assert r.returncode == 0, r.stderr
    systems = [c.system for c in s1.mixture("vibration").components]
    scenes = {g: len(v) for g, v in fake_table().items()}
    train = [{"spring_oscillator": 100, "pendulum": 1700}.get(g, 1600*scenes.get(g, 1)) for g in systems]
    test = [5*scenes.get(g, 1) for g in systems]
    assert "oscillator_net" in systems
    assert r.stdout.split() == ["vibration", *map(str, train), *map(str, test), "True"]
    r = _env_run(dict(tab, PO_JEPA_MIXTURE="vibration", PO_JEPA_DATASET=anchor, PO_JEPA_SCENE_TRAIN_COUNTS="projectile=10"), code)
    assert r.returncode != 0 and "projectile" in r.stderr     # a key that names no dataset of the run


def test_startup_applies_the_split_table_to_the_multi_scene_datasets(table):
    anchor = s1.dataset_of("unequal_collisions")
    code = ("from po_jepa import datasets as d\n"
            "m=d.mixture()\n"
            "u=[c for c in m.components if c.system=='unequal_collisions'][0]\n"
            "print(u.train,u.validation,u.test,max(u.split_range('test')),[c.eval_override is None for c in m.components])")
    env = dict(PO_JEPA_MIXTURE="collisions", PO_JEPA_DATASET=anchor, PO_JEPA_MULTI_SCENE_TABLE=str(table))
    assert s1.mixture("collisions").components[0].system == "unequal_collisions"
    r = _env_run(env, code)
    assert r.returncode == 0, r.stderr
    out = r.stdout.split()
    assert out[:3] == ["6400", "800", "800"] and int(out[3]) >= 210000 and out[4] == "[False,"
    counts = ",".join(f"unequal_collisions/{s}=7" for s in fake_table()["unequal_collisions"])
    r = _env_run(dict(env, PO_JEPA_SCENE_TRAIN_COUNTS=counts, PO_JEPA_SMOKE_EVAL_COUNT="2"), code)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[:3] == ["28", "8", "8"]
    r = _env_run(dict(env, PO_JEPA_SCENE_TRAIN_COUNTS="unequal_collisions=100"), code)
    assert r.returncode != 0 and "per-scene counts" in r.stderr
    r = _env_run(dict(env, PO_JEPA_MULTI_SCENE_TABLE=str(table.parent/"absent.json")), code)
    assert r.returncode != 0 and "multi_scene_ids.json" in r.stderr and "FileNotFoundError" in r.stderr


# ---------- 2b. run --no-test-eval, reserved seeds ----------

def test_no_test_eval_job_skips_the_held_out_evaluation(tmp_path, monkeypatch):
    import sys
    from po_jepa.runtime import checks, comparison, data, environment, v7jobs, workflow
    seen = {}
    monkeypatch.setenv(v7jobs.NO_TEST_EVAL_ENV, "1")
    monkeypatch.setattr(data, "cache_identity", lambda root, splits=None: seen.setdefault("splits", splits) or {})
    monkeypatch.setattr(checks, "load_protocol", lambda: dict(loss={}))
    monkeypatch.setattr(checks, "model_seed", lambda: 1706)
    monkeypatch.setattr(checks, "v7_updates", lambda: 500)
    monkeypatch.setattr(checks, "v7_variant", lambda: checks.V7_VARIANT_DEFAULT)
    monkeypatch.setattr(comparison, "preregister", lambda: ({}, [], None))
    monkeypatch.setattr(comparison, "loss_config_from_protocol", lambda c: None)
    monkeypatch.setattr(comparison, "build_condition", lambda c, d: (None, None))
    monkeypatch.setattr(comparison, "identity_reference", lambda *a: {})
    monkeypatch.setattr(workflow, "verify_bundle", lambda: "sha")
    monkeypatch.setattr(environment, "runtime_signature", lambda d: {})
    monkeypatch.setattr(evaluation, "run_prepared_evaluation", lambda *a, **k: pytest.fail("touched the test split"))
    report = v7jobs.run_job(tmp_path/"f", tmp_path/"out", torch.device("cpu"), "identity")
    job = json.loads((tmp_path/"out"/"job.json").read_text())
    assert seen["splits"] == ("train", "validation") and job["no_test_eval"] is True and job["seed"] == 1706
    assert report["evaluation"]["status"] == "skipped_no_test_eval" and (tmp_path/"out"/"COMPLETE.json").is_file()
    assert not (tmp_path/"out"/"evaluation").exists()
    with pytest.raises(ValueError, match="only for run / resume"):
        v7jobs.run_job(tmp_path/"f", tmp_path/"out2", torch.device("cpu"), "identity", training_run=tmp_path/"out")
    monkeypatch.setenv(v7jobs.NO_TEST_EVAL_ENV, "yes")
    with pytest.raises(ValueError, match="must be 1"):
        v7jobs.no_test_eval()
    # plan_v7._job_env restores the switch (and clears it for an ordinary job)
    sys.path.insert(0, str(ROOT/"tools"))
    import plan_v7
    job_dir = tmp_path/"j"
    job_dir.mkdir()
    before = dict(os.environ)
    try:
        (job_dir/"job.json").write_text(json.dumps(dict(job, dataset=PENDULUM.tag)))
        plan_v7._job_env(job_dir)
        assert os.environ["PO_JEPA_NO_TEST_EVAL"] == "1" and os.environ["PO_JEPA_SEED"] == "1706"
        (job_dir/"job.json").write_text(json.dumps(dict({k: v for k, v in job.items() if k != "no_test_eval"},
                                                        dataset=PENDULUM.tag)))
        plan_v7._job_env(job_dir)
        assert os.environ["PO_JEPA_NO_TEST_EVAL"] == ""
    finally:
        os.environ.clear()
        os.environ.update(before)


def test_run_py_no_test_eval_and_reserved_seeds(monkeypatch, tmp_path):
    from po_jepa.runtime import checks
    base = ("--physics-system", "rotation", "--updates", "20000", *FORMAL, "--scene-context", "32")
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", "--no-test-eval", "--seed", "1706", *base)
    assert code == 0 and seen[-1]["PO_JEPA_NO_TEST_EVAL"] == "1"
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *base)
    assert code == 0 and "PO_JEPA_NO_TEST_EVAL" not in seen[-1]
    for seed in ("1706", "1707"):
        for command in ("run", "evaluate", "transfer"):
            extra = {"evaluate": ("--training-run", str(tmp_path), *base),
                     "transfer": ("--training-run", str(tmp_path), "--test-variant", "gain=2", "--system", "double_well",
                                  "--trajectories", "2000", "--updates", "20000")}.get(command, base)
            code, seen = _run_py(monkeypatch, tmp_path, command, "--condition", "po_jepa_full", "--seed", seed, *extra)
            cmd = seen[-1]["_cmd"]
            assert code == 0 and cmd[cmd.index("--seed")+1] == seed
    for argv in (("calibrate", "--seed", "1706"), ("check", "--seed", "1707"),
                 ("evaluate", "--condition", "po_jepa_full", "--training-run", str(tmp_path), "--no-test-eval"),
                 ("check", "--no-test-eval")):
        with pytest.raises(SystemExit):
            _run_py(monkeypatch, tmp_path, *argv, *base)
    monkeypatch.setenv("PO_JEPA_NO_TEST_EVAL", "1")                # a leftover switch without the flag
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *base)
    monkeypatch.delenv("PO_JEPA_NO_TEST_EVAL")
    config = dict(training=dict(initial_model_seed=1703, later_robustness_seeds=[1704, 1705]), randomness=dict(window_seed=10))
    for seed in (1706, 1707):
        monkeypatch.setenv(checks.SEED_ENV, str(seed))
        out = checks._apply_seed(config)
        assert out["training"]["initial_model_seed"] == seed and out["randomness"]["window_seed"] == 10+seed-1703
    monkeypatch.setenv(checks.SEED_ENV, "1708")
    with pytest.raises(ValueError, match="preregistered seeds"):
        checks._apply_seed(config)


# ---------- 3. run.py ----------

def _run_py(monkeypatch, tmp_path, *argv):
    import subprocess as sp
    from test_inv_readout_inverse import ENVS, load_module
    module = load_module(ROOT/"run.py", "run_p2")
    seen = []
    monkeypatch.setattr(module.subprocess, "run", lambda cmd, check, env: seen.append(dict(env, _cmd=cmd)) or sp.CompletedProcess(cmd, 0))
    for name in (*ENVS, "PO_JEPA_SCENE_TRAIN_COUNTS", "PO_JEPA_SMOKE_EVAL_COUNT", "PO_JEPA_THREADS", "PO_JEPA_FEATURES_ROOT"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path/"f").mkdir(exist_ok=True)
    args = ["--features-root", str(tmp_path/"f"), "--output", str(tmp_path/f"o{len(list(tmp_path.iterdir()))}"), *argv]
    return module.main(args), seen


FORMAL = ("--temporal-partition", "dyadic", "--complement", "shared", "--readout-inverse", "b", "--bounded-expansion", "be",
          "--scale", "3m", "--structure", "lf", "--space-structure", "inv-nyq")


@pytest.mark.parametrize("unit", s1.UNITS)
def test_run_py_physics_system_sets_the_mixture_and_anchor(monkeypatch, tmp_path, unit):
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", "--physics-system", unit, "--updates", "20000",
                         *FORMAL, "--scene-context", "32")
    env = seen[-1]
    assert code == 0 and env["PO_JEPA_MIXTURE"] == unit
    assert datasets.parse(env["PO_JEPA_DATASET"]).tag == s1.mixture(unit).components[0].tag


def test_run_py_smoke_counts_threads_and_refusals(monkeypatch, tmp_path):
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", "--physics-system", "vibration",
                         "--updates", "500", "--smoke-eval-count", "4", "--threads", "3",
                         "--scene-train-counts", "pendulum=100", *FORMAL, "--scene-context", "32")
    env = seen[-1]
    assert code == 0 and env["PO_JEPA_SMOKE_EVAL_COUNT"] == "4" and env["PO_JEPA_THREADS"] == "3"
    assert env["PO_JEPA_SCENE_TRAIN_COUNTS"] == "pendulum=100" and env["PO_JEPA_UPDATES"] == "500"
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", "--physics-system", "rotation",
                         "--seed", "2703", "--updates", "20000", *FORMAL, "--scene-context", "32")
    cmd = seen[-1]["_cmd"]
    assert code == 0 and cmd[cmd.index("--seed")+1] == "2703"
    for argv in (("--physics-system", "rotation", "--system", "projectile", "--trajectories", "2000"),   # dataset given twice
                 ("--physics-system", "rotation", "--smoke-eval-count", "4", "--updates", "20000"),     # smoke count needs 500
                 ("--physics-system", "rotation", "--threads", "0", "--updates", "20000"),
                 ("--updates", "20000",),                                                                 # no dataset at all
                 ("--physics-system", "double_well", "--updates", "20000")):
        with pytest.raises(SystemExit):
            _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *argv, *FORMAL, "--scene-context", "32")
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, "calibrate", "--physics-system", "rotation", "--seed", "2703", "--updates", "20000",
                *FORMAL, "--scene-context", "32")


# ---------- 4. the 32-tick prediction entry point ----------

def _context(batch, e, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(batch, 33, 256, e, generator=g)
    u = (torch.rand(batch, 32, 2, generator=g)-.5).repeat_interleave(2, dim=1)   # 2-tick segments (registered controls)
    return z, u


def _reference(model, z, u, start, duration):
    """The main evaluation's call for one window: the registered-window controls (long_cache.window_controls) and the scene
    context attached as scene_data.observation_for does, then evaluation.unit_rollout."""
    m = dict(trajectory_id=7, controls=dict(starts_ticks=list(range(0, 64, 2)), ends_ticks=list(range(2, 65, 2)),
                                            values=u[::2].double().numpy().tolist(), units="simulation_position_per_second"))
    controls = long_cache.window_controls(m, start, float(duration), "cpu")
    raw = z[32][None].clone()
    sc.attach(raw, sc.SceneObservation(z[None, :32].clone(), u[None, start-32:start].float().clone(),
                                       torch.ones(1, 32, dtype=torch.bool), torch.tensor([float(start)], dtype=torch.float64)))
    return evaluation.unit_rollout(model, raw, controls, torch.tensor([float(duration)], dtype=torch.float64), regular_grid(16, 16))[0]


def test_predict_windows_is_the_main_evaluation_rollout(ctx32):  # noqa: F811
    from test_be_bounded_expansion import E
    model = paint_scene(make_ctx(32, "off"))
    predictor = context_predict.Predictor(model, "po_jepa_full", {}, Path("."), torch.device("cpu"), None)
    z, u = _context(2, E)
    starts = [32, 40]
    out = context_predict.predict_windows(predictor, z, torch.stack([u[0, 0:32], u[1, 8:40]]),
                                          torch.stack([u[0, 32:40], u[1, 40:48]]), starts)
    assert out.shape == (2, 8, 256, E) and out.dtype == torch.float32
    for b, s in enumerate(starts):
        for h in (1, 2, 4, 8):
            ref = _reference(model, z[b], u[b], s, h)
            assert (out[b, h-1]-ref).abs().max() <= 1e-4*ref.abs().max(), (b, s, h, float((out[b, h-1]-ref).abs().max()))
    one = context_predict.predict_window(predictor, z[0], u[0, 0:32], u[0, 32:33], start_tick=32)
    assert (one[0]-out[0, 0]).abs().max() <= 1e-4*out[0, 0].abs().max()
    # the context is read: changing a context frame or a context action changes the prediction
    z2 = z.clone(); z2[0, 5] += 1.
    assert not torch.allclose(context_predict.predict_windows(predictor, z2[:1], u[:1, 0:32], u[:1, 32:40], [32])[0], out[0])
    u2 = u[:1, 0:32].clone(); u2[0, 31] += .2
    assert not torch.allclose(context_predict.predict_windows(predictor, z[:1], u2, u[:1, 32:40], [32])[0], out[0])


def test_predict_windows_refuses_bad_windows(ctx32):  # noqa: F811
    from test_be_bounded_expansion import E
    predictor = context_predict.Predictor(make_ctx(32, "off").eval(), "po_jepa_full", {}, Path("."), torch.device("cpu"), None)
    z, u = _context(1, E)
    ok = (z, u[:, :32], u[:, 32:40])
    for args, starts in (((z, u[:, :32], u[:, 32:35]), [32]),          # H = 3
                         (ok, [31]),                                     # before the context is complete
                         (ok, [57]),                                     # past tick 64
                         ((z[:, :32], u[:, :32], u[:, 32:40]), [32]),   # 32 frames instead of 33
                         ((z, u[:, :31], u[:, 32:40]), [32]),
                         (ok, [32, 33])):
        with pytest.raises(ValueError):
            context_predict.predict_windows(predictor, *args, starts)
    bad = z.clone(); bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        context_predict.predict_windows(predictor, bad, u[:, :32], u[:, 32:40], [32])
    predictor.model.train()
    with pytest.raises(ValueError, match="eval mode"):
        context_predict.predict_windows(predictor, *ok, [32])


# ---------- 4. mutation-check additions ----------

def test_aligned_identical_compares_every_alternative_with_real():
    """tools/action_check.aligned_identical: {mode: its aligned values equal real's}, per alternative (not one flag)."""
    from types import SimpleNamespace
    from po_jepa.runtime import action_check as ac
    from test_act_action_check import _tool
    tool = _tool("action_check")
    real = torch.tensor([[.5, -1.], [2., 0.]], dtype=torch.float64)
    alts = [m for m in ac.CHECK_ALTERNATIVES if m != "real"]
    aligned = {"real": SimpleNamespace(u_values=real)}
    aligned.update((m, SimpleNamespace(u_values=real.clone() if i == 0 else real+i)) for i, m in enumerate(alts))
    assert tool.aligned_identical(aligned) == {m: m == "real" or m == alts[0] for m in ac.CHECK_ALTERNATIVES}
    aligned[alts[0]] = SimpleNamespace(u_values=-real)
    assert not any(v for m, v in tool.aligned_identical(aligned).items() if m != "real")


@pytest.mark.parametrize("registered", [True, False])
def test_mixture_validation_queries_take_total_over_n_per_dataset(monkeypatch, registered):
    """data.validation_queries on a mixture: every dataset gives max(1, total // n) evenly spaced validation trajectories
    (total 50 registered-context, 20 otherwise), each with its starts x durations (1, 2, 4, 8)."""
    from types import SimpleNamespace
    from po_jepa.runtime import data
    specs = tuple(SimpleNamespace(tag=f"d{i}") for i in range(3))
    import contextlib
    mixture = SimpleNamespace(components=specs, component=lambda tag: next(s for s in specs if s.tag == tag))
    monkeypatch.setattr(datasets, "mixture", lambda: mixture)
    monkeypatch.setattr(datasets, "scoped", lambda spec: contextlib.nullcontext())      # the query checks are not under test
    monkeypatch.setattr(datasets, "active", lambda: SimpleNamespace(check_id=lambda tid: None))
    monkeypatch.setattr(datasets, "start_tick_bounds", lambda spec=None: (0, 56))
    monkeypatch.setattr(datasets, "earliest_start", lambda tid, spec=None: 0)
    monkeypatch.setattr(datasets, "registered_context", lambda spec=None: registered)
    monkeypatch.setattr(datasets, "validation_ids", lambda spec=None: list(range(1600, 1800)))
    monkeypatch.setattr(datasets, "registered_start_ticks", lambda tid, spec=None: (32, 44))
    rows = data.validation_queries()
    total = datasets.REGISTERED_VALIDATION_TRAJECTORIES if registered else datasets.VALIDATION_TRAJECTORIES
    per, starts = max(1, total//3), ((32, 44) if registered else (0, 5, 10, 15, 20))
    for spec in specs:
        mine = [q for q in rows if q.dataset == spec.tag]
        assert sorted({q.trajectory_id for q in mine}) == [1600+int(i*200/per) for i in range(per)]
        assert len(mine) == per*len(starts)*4 and {q.start_tick for q in mine} == set(starts)
    assert len(rows) == 3*per*len(starts)*4

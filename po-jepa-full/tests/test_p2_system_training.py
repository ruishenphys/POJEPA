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


def _fake_manifests(root, spec, labels):
    for tid, scene in labels.items():
        folder = root/f"{tid:04d}"
        folder.mkdir(parents=True)
        (folder/"manifest.json").write_text(json.dumps(dict(
            system=spec.system, variant=spec.variant, trajectory_id=tid,
            controls=dict(schedule=dict(generator_scene_id=f"{spec.system}/{scene}")))))


def test_per_scene_counts_read_the_encoded_scene_labels(tmp_path):
    spec = datasets.parse(s1.dataset_of("unequal_collisions"))
    scenes = sorted(s.scene for s in textbook.SCENES if s.generator == spec.system and s.scene is not None)
    assert len(scenes) == 4
    ids = textbook.train_ids(textbook.MAX_TRAIN)[:40]
    labels = {tid: scenes[(tid*7+tid//5) % 4] for tid in ids}
    _fake_manifests(tmp_path, spec, labels)
    wanted = {f"{spec.system}/{s}": 3 for s in scenes}
    picked = datasets.resolve_train_ids(spec, wanted, tmp_path)
    assert list(picked) == sorted(picked) and len(picked) == 12
    for s in scenes:                                         # the first 3 training ids of each scene, in id order
        assert [t for t in picked if labels[t] == s] == [t for t in ids if labels[t] == s][:3]
    with pytest.raises(ValueError, match="every training scene"):
        datasets.resolve_train_ids(spec, {f"{spec.system}/{scenes[0]}": 3}, tmp_path)
    with pytest.raises(ValueError, match="not both"):
        datasets.resolve_train_ids(spec, {**wanted, spec.system: 5}, tmp_path)
    with pytest.raises(ValueError, match="not encoded"):     # asks for more than the encoded prefix holds
        datasets.resolve_train_ids(spec, {k: 30 for k in wanted}, tmp_path)
    with pytest.raises(ValueError, match="PO_JEPA_FEATURES_ROOT"):
        datasets.resolve_train_ids(spec, wanted, None)
    assert datasets.resolve_train_ids(spec, {"pendulum": 4}, tmp_path) is None
    assert datasets.resolve_train_ids(PENDULUM, {"pendulum": 4}, None) == (0, 1, 2, 3)
    other = tmp_path/"other"
    _fake_manifests(other, PENDULUM, {0: "x"})
    with pytest.raises(ValueError, match="manifest is not"):
        datasets._scene_label(other, spec, 0)


def _env_run(env, code):
    import subprocess
    import sys
    base = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    base.update(PYTHONPATH=str(ROOT/"src"), **env)
    return subprocess.run([sys.executable, "-B", "-c", code], env=base, capture_output=True, text=True)


def test_environment_applies_counts_and_smoke_to_every_mixture_dataset():
    anchor = s1.dataset_of("spring_oscillator")
    code = ("from po_jepa import datasets as d\n"
            "m=d.mixture()\n"
            "print(m.name,[c.train for c in m.components],[c.test for c in m.components],d.active()==m.components[0])")
    r = _env_run(dict(PO_JEPA_MIXTURE="vibration", PO_JEPA_DATASET=anchor,
                      PO_JEPA_SCENE_TRAIN_COUNTS="pendulum=1700,spring_oscillator=100", PO_JEPA_SMOKE_EVAL_COUNT="5"), code)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["vibration", "[100,", "1700,", "1600,", "1600]", "[5,", "5,", "5,", "5]", "True"]
    r = _env_run(dict(PO_JEPA_MIXTURE="vibration", PO_JEPA_DATASET=anchor, PO_JEPA_SCENE_TRAIN_COUNTS="projectile=10"), code)
    assert r.returncode != 0 and "projectile" in r.stderr     # a key that names no dataset of the run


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
